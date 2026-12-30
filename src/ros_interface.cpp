// SPDX-License-Identifier: GPL-3.0
// Copyright (C) 2025-2026 Luo1imasi

#include "inference_node.hpp"
#include "utils/robot_status.hpp"

#include <functional>
#include <limits>
#include <cstring>
#include <utility>

using namespace std::chrono_literals;
using roboparty_inference::msg::PolicyCatalog;
using roboparty_inference::msg::RobotEvent;
using roboparty_inference::msg::RobotStatus;
using robot_status::Error;
using robot_status::failure;

namespace {
constexpr auto reset_joints = "reset_joints";
constexpr auto play_selected = "play_selected";
constexpr auto return_to_initial = "return_to_initial";
constexpr auto select_policy = "select_policy";

float playback_progress(const Playback::Entry* active, float time, float policy_dt) {
    size_t frames = 0;
    float fps = 0.0f;
    if (active && active->motion) {
        frames = active->motion->get_num_frames();
        fps = active->motion->get_fps();
    } else if (active && active->latent) {
        frames = active->latent->get_num_frames();
        fps = 1.0f / policy_dt;
    } else {
        return 0.0f;
    }
    if (frames <= 1 || !(fps > 0.0f)) return 1.0f;
    return std::clamp(time * fps / static_cast<float>(frames - 1), 0.0f, 1.0f);
}
}  // namespace

void InferenceNode::setup_topics(const std::string& perception_topic, const std::string& live_topic) {
    using std::placeholders::_1;
    const auto qos = rclcpp::QoS(rclcpp::KeepLast(1)).best_effort().durability_volatile();
    if (!live_topic.empty()) {
        live_reference_subscription_ = create_subscription<std_msgs::msg::Float32MultiArray>(
            live_topic, qos, std::bind(&InferenceNode::subs_live_reference_callback, this, _1));
    }
    joy_subscription_ = create_subscription<sensor_msgs::msg::Joy>(
        "/joy", qos, std::bind(&InferenceNode::subs_joy_callback, this, _1));
    cmd_subscription_ = create_subscription<geometry_msgs::msg::Twist>(
        "/cmd_vel", qos, std::bind(&InferenceNode::subs_cmd_callback, this, _1));
    if (perception_obs_num_ > 0) {
        perception_subscription_ = create_subscription<std_msgs::msg::Float32MultiArray>(
            perception_topic, qos, std::bind(&InferenceNode::subs_perception_callback, this, _1));
    }
    if (std::any_of(policies_.begin(), policies_.end(),
                    [](const PolicyRuntime& policy) { return policy.spec.use_depth; })) {
        clear_depth_history_client_ = create_client<std_srvs::srv::Trigger>("clear_depth_history");
    }
    if (!interrupt_q_.empty()) {
        joint_ref_subscription_ = create_subscription<sensor_msgs::msg::JointState>(
            "/joint_ref_states", qos, std::bind(&InferenceNode::subs_joint_ref_callback, this, _1));
    }
    action_publisher_ = create_publisher<sensor_msgs::msg::JointState>("/action", qos);
    imu_publisher_ = create_publisher<sensor_msgs::msg::Imu>("/imu", qos);
    joint_state_publisher_ = create_publisher<sensor_msgs::msg::JointState>("/joint_states", qos);

    const auto snapshot = rclcpp::QoS(1).reliable().transient_local();
    status_publisher_ = create_publisher<RobotStatus>("robot_status", snapshot);
    catalog_publisher_ = create_publisher<PolicyCatalog>("policy_catalog", snapshot);
    event_publisher_ = create_publisher<RobotEvent>("robot_events", rclcpp::QoS(32).reliable().transient_local());

    publish_policy_catalog();
    publish_status();

    // The default callback group serializes reset joins, selection, services and Joy.
    result_timer_ = create_wall_timer(20ms, [this] { finish_async(); });
    // Keep the heartbeat and timeout notifications alive during blocking driver calls.
    status_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    status_timer_ = create_wall_timer(200ms, [this] {
        try {
            if (robot_->is_init_ && !reset_thread_running_) robot_->check_motor_faults();
            last_motor_fault_.clear();
        } catch (const Error& e) {
            if (last_motor_fault_ != e.what()) {
                last_motor_fault_ = e.what();
                publish_event("motor_feedback", failure(e));
            }
        }
        publish_status();
    }, status_group_);
}

void InferenceNode::setup_services() {
    using Trigger = std_srvs::srv::Trigger;
    using roboparty_inference::srv::SelectPolicy;
    select_service_ = create_service<SelectPolicy>(select_policy,
        [this](std::shared_ptr<SelectPolicy::Request> request, std::shared_ptr<SelectPolicy::Response> response) {
            const auto result = run_command(Command::SelectPolicy, [this, request] {
                try {
                    return select_entry(playback_.entry_index(request->name));
                } catch (const std::runtime_error& e) {
                    throw Error(RobotEvent::INVALID_SELECTION, e.what());
                }
            });
            response->code = result.code;
            response->success = result.code == RobotEvent::OK;
            response->message = result.message;
            response->selected_entry = playback_.selection_name(selected_entry_idx_);
        });
    const auto bind = [this](Command command, const char* name) {
        services_.push_back(create_service<Trigger>(name,
            [this, command](std::shared_ptr<Trigger::Request>, std::shared_ptr<Trigger::Response> response) {
                const auto result = run_command(command);
                response->success = result.code == RobotEvent::OK;
                response->message = result.message;
            }));
    };
    bind(Command::InitMotors, "init_motors");
    bind(Command::DeinitMotors, "deinit_motors");
    bind(Command::ResetJoints, reset_joints);
    bind(Command::StartInference, "start_inference");
    bind(Command::StopInference, "stop_inference");
    bind(Command::PlaySelected, play_selected);
    bind(Command::ReturnToInitial, return_to_initial);
    bind(Command::SetZeros, "set_zeros");
    bind(Command::ClearErrors, "clear_errors");
    bind(Command::RefreshJoints, "refresh_joints");
    bind(Command::ReadJoints, "read_joints");
    bind(Command::ReadImu, "read_imu");
}

void InferenceNode::subs_joy_callback(const std::shared_ptr<sensor_msgs::msg::Joy> msg) {
    const auto events = joy_mapper_.process_actions(msg->axes, msg->buttons);
    if (events[JoyAction::ToggleJoyControl]) {
        use_joy_velocity_ = !use_joy_velocity_;
        {
            std::lock_guard<std::mutex> lock(cmd_mutex_);
            cmd_vel_.fill(0.0f);
        }
        RCLCPP_INFO(get_logger(), "Controlled by %s", use_joy_velocity_ ? "joy" : "/cmd_vel");
    } else if (use_joy_velocity_) {
        std::lock_guard<std::mutex> lock(cmd_mutex_);
        cmd_vel_ = joy_mapper_.compute_cmd_vel(msg->axes, active_clip_cmd_);
    }
    if (events[JoyAction::ToggleMotors]) {
        run_command(robot_->is_init_ ? Command::DeinitMotors : Command::InitMotors);
    }
    if (events[JoyAction::ResetJoints]) run_command(Command::ResetJoints);
    if (events[JoyAction::ToggleInference]) {
        run_command(is_running_ ? Command::StopInference : Command::StartInference);
    }
    const auto count = playback_.size();
    const size_t current = selected_entry_idx_;
    auto selection = events.selected_entry;
    if (!selection && count && events[JoyAction::SelectPrev]) {
        selection = current == Playback::initial || current == 0 ? count - 1 : current - 1;
    } else if (!selection && count && events[JoyAction::SelectNext]) {
        selection = current == Playback::initial ? 0 : (current + 1) % count;
    }
    if (selection) run_command(Command::SelectPolicy, [this, selection] {
        return select_entry(*selection);
    });
    if (events[JoyAction::Return]) run_command(Command::ReturnToInitial);
    else if (events[JoyAction::Play]) run_command(Command::PlaySelected);
}

// [root xyz, root quat wxyz, joints in policy order], root pose in the publisher's world.
void InferenceNode::subs_live_reference_callback(const std::shared_ptr<std_msgs::msg::Float32MultiArray> msg) {
    const auto& data = msg->data;
    const size_t size = static_cast<size_t>(joint_num_) + 7;
    if (data.size() != size ||
        !std::all_of(data.begin(), data.end(), [](float value) { return std::isfinite(value); }) ||
        std::abs(Eigen::Vector4f(data[3], data[4], data[5], data[6]).norm() - 1.0f) > 1e-2f) {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                             "Rejected live reference: expected %zu finite values with a unit quaternion, got %zu",
                             size, data.size());
        return;
    }
    std::lock_guard<std::mutex> lock(live_reference_.mutex);
    auto& pose = live_reference_.pose;
    pose.root_pos = Eigen::Vector3f(data[0], data[1], data[2]);
    pose.root_quat = Eigen::Quaternionf(data[3], data[4], data[5], data[6]).normalized();
    pose.joint_pos.assign(data.begin() + 7, data.end());
    live_reference_.stamp = std::chrono::steady_clock::now();
}

void InferenceNode::subs_cmd_callback(const std::shared_ptr<geometry_msgs::msg::Twist> msg) {
    if (!use_joy_velocity_) {
        std::unique_lock<std::mutex> lock(cmd_mutex_);
        cmd_vel_[0] = static_cast<float>(std::clamp(msg->linear.x, active_clip_cmd_[0], active_clip_cmd_[1]));
        cmd_vel_[1] = static_cast<float>(std::clamp(msg->linear.y, active_clip_cmd_[2], active_clip_cmd_[3]));
        cmd_vel_[2] = static_cast<float>(std::clamp(msg->angular.z, active_clip_cmd_[4], active_clip_cmd_[5]));
    }
}

void InferenceNode::subs_perception_callback(const std::shared_ptr<std_msgs::msg::Float32MultiArray> msg) {
    std::lock_guard<std::mutex> lock(perception_mutex_);
    if (msg->data.size() < perception_obs_buffer_.size()) {
        RCLCPP_WARN(get_logger(), "Perception obs message too small: got %zu, expected %zu",
                    msg->data.size(), perception_obs_buffer_.size());
        std::fill(perception_obs_buffer_.begin(), perception_obs_buffer_.end(), 0.0f);
        return;
    }
    std::copy_n(msg->data.begin(), perception_obs_buffer_.size(), perception_obs_buffer_.begin());
}

void InferenceNode::subs_joint_ref_callback(const std::shared_ptr<sensor_msgs::msg::JointState> msg) {
    std::lock_guard<std::mutex> lock(interrupt_mutex_);
    if (!playback_.interrupting()) return;
    const size_t n = interrupt_q_.size();
    if (msg->position.size() < n ||
        !std::all_of(msg->position.begin(), msg->position.begin() + n,
                     [](double x) { return std::abs(x) <= std::numeric_limits<float>::max(); })) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
                             "Rejected interrupt target: expected at least %zu finite float positions", n);
        return;
    }
    std::copy_n(msg->position.begin(), n, interrupt_q_.begin());
    has_interrupt_target_ = true;
}

RobotEvent InferenceNode::run_command(Command command) {
    switch (command) {
        case Command::InitMotors: return run_command(command, [this] { return std::string(init_motors()); });
        case Command::DeinitMotors: return run_command(command, [this] { return std::string(deinit_motors()); });
        case Command::ResetJoints: return run_command(command, [this] { return std::string(start_joint_reset()); });
        case Command::StartInference: return run_command(command, [this] { return std::string(start_inference()); });
        case Command::StopInference: return run_command(command, [this] { return std::string(stop_inference()); });
        case Command::PlaySelected: return run_command(command, [this] { return request_switch(SwitchRequestType::Play); });
        case Command::ReturnToInitial: return run_command(command, [this] { return request_switch(SwitchRequestType::Return); });
        case Command::SetZeros: return run_command(command, [this] {
            if (!robot_->is_init_ || is_running_ || reset_thread_running_) {
                throw Error(RobotEvent::INVALID_STATE, "Set zeros requires enabled motors and idle control");
            }
            robot_->ready_state_.store(RobotInterface::ReadyState::None);
            robot_->set_zeros();
            deinit_motors();
            return std::string("Zero commands sent; power-cycle the motors before use");
        });
        case Command::ClearErrors: return run_command(command, [this] {
            if (reset_thread_running_) throw Error(RobotEvent::BUSY, "Joint reset is in progress");
            robot_->clear_errors();
            return std::string("Clear-error commands sent");
        });
        case Command::RefreshJoints: return run_command(command, [this] {
            if (reset_thread_running_) throw Error(RobotEvent::INVALID_STATE, "Joint reset is in progress");
            robot_->refresh_joints();
            return std::string("Motors refreshed successfully");
        });
        case Command::ReadJoints: return run_command(command, [this] {
            RobotInterface::JointState state;
            sensor_msgs::msg::JointState msg;
            msg.name = joint_state_msg_.name;
            robot_->read_joints();
            robot_->copy_joints(state);
            publish_joint_states(state, msg);
            return std::string("Joints read successfully");
        });
        case Command::ReadImu: return run_command(command, [this] {
            RobotInterface::ImuState state;
            robot_->sample_imu(state);
            publish_imu(state);
            return std::string("IMU read successfully");
        });
        case Command::SelectPolicy:
            throw Error(RobotEvent::INVALID_STATE, "SelectPolicy requires a policy name");
    }
    throw Error(RobotEvent::INTERNAL_ERROR, "Unknown command");
}

RobotEvent InferenceNode::run_command(Command command, std::function<std::string()> action) {
    const char* name = nullptr;
    auto timeout = 3s;
    bool asynchronous = false;
    switch (command) {
        case Command::InitMotors: name = "init_motors"; break;
        case Command::DeinitMotors: name = "deinit_motors"; break;
        case Command::ResetJoints: name = reset_joints; asynchronous = true; timeout = 0s; break;
        case Command::StartInference: name = "start_inference"; break;
        case Command::StopInference: name = "stop_inference"; break;
        case Command::SelectPolicy: name = select_policy; break;
        case Command::PlaySelected: name = play_selected; asynchronous = true; timeout = 0s; break;
        case Command::ReturnToInitial: name = return_to_initial; asynchronous = true; timeout = 0s; break;
        case Command::SetZeros: name = "set_zeros"; timeout = 15s; break;
        case Command::ClearErrors: name = "clear_errors"; break;
        case Command::RefreshJoints: name = "refresh_joints"; break;
        case Command::ReadJoints: name = "read_joints"; break;
        case Command::ReadImu: name = "read_imu"; break;
    }
    finish_async();
    if (timeout > 0s) {
        std::lock_guard<std::mutex> lock(status_mutex_);
        command_deadline_ = {name, std::chrono::steady_clock::now() + timeout};
    }
    RobotEvent result;
    try {
        if (fatal_exit_code_) throw Error(RobotEvent::INVALID_STATE, "Node shutting down after a fatal error");
        result.message = action();
        result.outcome = asynchronous ? "started" : "succeeded";
    } catch (const std::exception& e) {
        result = failure(e);
    }
    // A synchronous command has a final result even when it fails. An
    // asynchronous command only remains pending when it was accepted.
    result.final_result = asynchronous ? (result.code != RobotEvent::OK) : true;
    publish_event(name, result);
    return result;
}

void InferenceNode::finish_reset() {
    if (!reset_thread_.joinable()) return;
    reset_thread_.join();
    publish_event(reset_joints, std::move(reset_result_));
}

void InferenceNode::finish_async() {
    if (!reset_thread_running_) finish_reset();
    finish_switch(false);
}

const char* InferenceNode::init_motors() {
    // Reject a duplicate enable before the driver waits on the active reset.
    if (robot_->is_init_) throw Error(RobotEvent::INVALID_STATE, "Motors are already initialized");
    finish_reset();
    robot_->init_motors();
    return "Motors initialized successfully";
}

const char* InferenceNode::deinit_motors() {
    if (!robot_->is_init_) throw Error(RobotEvent::INVALID_STATE, "Motors are already deinitialized");
    finish_reset();
    reset_runtime_state();
    robot_->deinit_motors();
    return "Motors deinitialized successfully";
}

const char* InferenceNode::start_joint_reset() {
    if (reset_thread_running_) throw Error(RobotEvent::BUSY, "Joint reset is already in progress");
    if (!robot_->is_init_) throw Error(RobotEvent::INVALID_STATE, "Motors are not initialized");
    finish_reset();
    reset_runtime_state(true);
    const size_t policy_index = static_cast<size_t>(playback_.policy_index());
    const PolicySpec* spec = &policies_[policy_index].spec;
    {
        std::lock_guard<std::mutex> lock(status_mutex_);
        reset_deadline_ = {reset_joints, std::chrono::steady_clock::now() + RobotInterface::reset_timeout};
        reset_thread_running_ = true;
    }
    try {
        reset_thread_ = std::thread([this, spec]() {
            RobotEvent result;
            try {
                if (spec->require_reset) {
                    robot_->reset_joints(spec->joint_default_angle, spec->kp, spec->kd);
                } else {
                    robot_->sync_joints();
                }
                result.outcome = "succeeded";
                result.message = spec->require_reset ? "Motors reset" : "Joints synchronized";
            } catch (const std::exception& e) {
                result = failure(e);
            } catch (...) {
                result = failure(RobotEvent::INTERNAL_ERROR, "Unknown reset error");
            }
            if (!robot_->is_init_) {
                result = failure(RobotEvent::CANCELLED, "Reset interrupted by deinitialization");
            }
            std::lock_guard<std::mutex> lock(status_mutex_);
            reset_result_ = std::move(result);
            reset_thread_running_ = false;
        });
    } catch (...) {
        reset_thread_running_ = false;
        throw;
    }
    return "Joint reset started";
}

std::string InferenceNode::select_entry(size_t index) {
    selected_entry_idx_ = index;
    return "Selected " + playback_.selection_name(index);
}

std::string InferenceNode::request_switch(SwitchRequestType type) {
    if (reset_thread_running_) throw Error(RobotEvent::BUSY, "Joint reset is in progress");
    const bool running = is_running_.load();
    std::lock_guard<std::mutex> mode_lock(mode_mutex_);
    const size_t index = type == SwitchRequestType::Play ? selected_entry_idx_.load() : Playback::initial;
    const auto* target = index == Playback::initial ? nullptr : &playback_.entry(index);
    const auto& name = playback_.selection_name(index);
    {
        std::lock_guard<std::mutex> lock(pending_switch_mutex_);
        if (pending_switch_.type != SwitchRequestType::None) {
            throw Error(RobotEvent::BUSY, "Another switch is pending");
        }
        if (!robot_status::can_switch(switch_graph_, playback_.active(), target)) {
            throw Error(RobotEvent::SWITCH_DENIED, "Cannot switch from " + active_policy().spec.name + " to " + name);
        }
        if (running && playback_.policy_index() != (target ? target->policy : 0)) {
            try {
                sample_robot_state(policies_[target ? target->policy : 0].spec);
            } catch (const std::exception& e) {
                throw Error(RobotEvent::SWITCH_DENIED, "Cannot switch to " + name + ": " + e.what());
            }
        }
        pending_switch_ = {type, index, std::chrono::steady_clock::now() + 1s};
    }
    if (!running) process_switch();
    return "Queued " + name;
}

void InferenceNode::finish_switch(bool cancel) {
    SwitchRequest req;
    {
        std::lock_guard<std::mutex> lock(pending_switch_mutex_);
        if (pending_switch_.type == SwitchRequestType::None) return;
        if (!cancel && !pending_switch_.completed && std::chrono::steady_clock::now() < pending_switch_.deadline) return;
        req = std::exchange(pending_switch_, {});
    }
    const auto& name = playback_.selection_name(req.entry_idx);
    RobotEvent result;
    if (req.completed) {
        result.outcome = "succeeded";
        result.message = "Switched to " + name;
    } else if (cancel) {
        result = failure(RobotEvent::CANCELLED, "Inference stopped before switching to " + name);
    } else {
        result = failure(RobotEvent::TIMEOUT, "Timed out waiting 1 s to switch to " + name);
    }
    publish_event(req.type == SwitchRequestType::Play ? play_selected : return_to_initial, std::move(result));
}

void InferenceNode::report_fatal(const char* operation, const std::exception& error) {
    is_running_ = false;
    int expected = 0;
    if (!fatal_exit_code_.compare_exchange_strong(expected, robot_status::process_exit_code(error))) return;
    RCLCPP_FATAL(get_logger(), "Exception in %s thread: %s", operation, error.what());
    try {
        if (robot_->is_init_) robot_->deinit_motors();
    } catch (const std::exception& e) {
        RCLCPP_ERROR(get_logger(), "Emergency deinitialization failed: %s", e.what());
    }
    try {
        publish_event(operation, failure(error));
        finish_switch(true);
    } catch (const std::exception& e) {
        RCLCPP_ERROR(get_logger(), "Unable to publish fatal error: %s", e.what());
    }
    rclcpp::shutdown();
}

void InferenceNode::publish_policy_catalog() {
    PolicyCatalog catalog;
    catalog.initial_policy = policies_.front().spec.name;
    for (size_t i = 0; i < policies_.size(); ++i) {
        auto& info = catalog.policies.emplace_back();
        info.name = policies_[i].spec.name;
        info.model = policies_[i].spec.model;
        info.clip_cmd.assign(policies_[i].spec.clip_cmd.begin(), policies_[i].spec.clip_cmd.end());
        for (size_t j = 0; j < policies_.size(); ++j) {
            if (switch_graph_[i][j]) info.transitions.push_back(policies_[j].spec.name);
        }
    }
    const auto shortcuts = joy_mapper_.shortcuts();
    const auto add_entry = [&](size_t index, int policy, const char* kind) {
        auto& info = catalog.entries.emplace_back();
        info.name = playback_.selection_name(index);
        info.policy = policies_[policy].spec.name;
        info.kind = kind;
        for (const auto& [keys, target] : shortcuts) {
            if (target == index) info.shortcuts.push_back(keys);
        }
    };
    for (size_t i = 0; i < playback_.size(); ++i) {
        const auto& entry = playback_.entry(i);
        add_entry(i, entry.policy, robot_status::kind(entry));
    }
    if (playback_.has_return_entry()) add_entry(Playback::initial, 0, "return");
    catalog_publisher_->publish(catalog);
}

RobotStatus InferenceNode::make_status_locked() {
    RobotStatus status;
    status.stamp = now();
    const bool enabled = robot_->is_init_;
    status.resetting = enabled && reset_thread_running_;
    const bool reset = robot_->ready_state_.load() == RobotInterface::ReadyState::Reset;
    status.state = robot_status::state(enabled, status.resetting, reset, is_running_);
    {
        std::lock_guard<std::mutex> pending(pending_switch_mutex_);
        status.switch_pending = pending_switch_.type != SwitchRequestType::None && !pending_switch_.completed;
        std::lock_guard<std::mutex> guard(interrupt_mutex_);
        const auto* active = playback_.active();
        const auto& policy = active_policy();
        status.active_policy = policy.spec.name;
        float time = playback_.time();
        if (active && active->motion && policy.reference_generator) {
            // advance() already points to the next inference step.
            time -= policy_dt_ + policy.reference_generator->motion_delay();
        }
        status.playback_progress = playback_progress(active, time, policy_dt_);
        robot_status::fill_playback(status, playback_, switch_graph_, active, selected_entry_idx_);
    }
    return status;
}

void InferenceNode::publish_event(const char* operation, RobotEvent event) {
    std::lock_guard<std::mutex> lock(status_mutex_);
    auto status = make_status_locked();
    event.operation = operation;
    event.stamp = status.stamp;
    event.state = status.state;
    if (command_deadline_.operation &&
        std::strcmp(command_deadline_.operation, operation) == 0) {
        command_deadline_ = {};
    }
    if (event.code == RobotEvent::OK) RCLCPP_INFO(get_logger(), "%s: %s", operation, event.message.c_str());
    else RCLCPP_WARN(get_logger(), "%s: %s", operation, event.message.c_str());
    event_publisher_->publish(event);
    status_publisher_->publish(status);
}

void InferenceNode::publish_status() {
    std::lock_guard<std::mutex> lock(status_mutex_);
    auto status = make_status_locked();
    const auto time = std::chrono::steady_clock::now();
    const auto emit_warning = [&](const char* operation, const char* message) {
        auto event = failure(RobotEvent::TIMEOUT, message);
        event.final_result = false;
        event.operation = operation;
        event.stamp = status.stamp;
        event.state = status.state;
        event_publisher_->publish(event);
        RCLCPP_WARN(get_logger(), "%s: %s", operation, message);
    };
    if (command_deadline_.operation && time >= command_deadline_.at) {
        emit_warning(command_deadline_.operation, "Operation deadline exceeded, result pending");
        command_deadline_.operation = nullptr;
    }
    if (reset_thread_running_ && reset_deadline_.operation &&
        time >= reset_deadline_.at) {
        emit_warning(reset_deadline_.operation, "Reset still pending after 8 s");
        reset_deadline_.operation = nullptr;
    }
    status_publisher_->publish(status);
}

void InferenceNode::publish_joint_states(const RobotInterface::JointState& state, sensor_msgs::msg::JointState& msg) {
    msg.header.stamp = this->now();
    msg.position.assign(state.position.begin(), state.position.end());
    msg.velocity.assign(state.velocity.begin(), state.velocity.end());
    msg.effort.assign(state.effort.begin(), state.effort.end());
    joint_state_publisher_->publish(msg);
}

void InferenceNode::publish_action() {
    action_msg_.header.stamp = this->now();
    action_publisher_->publish(action_msg_);
}

void InferenceNode::publish_imu(const RobotInterface::ImuState& state) {
    const auto& quat = state.quat;
    const auto& ang_vel = state.ang_vel;
    auto msg = sensor_msgs::msg::Imu();
    msg.header.stamp = this->now();
    msg.orientation.w = quat[0];
    msg.orientation.x = quat[1];
    msg.orientation.y = quat[2];
    msg.orientation.z = quat[3];
    msg.angular_velocity.x = ang_vel[0];
    msg.angular_velocity.y = ang_vel[1];
    msg.angular_velocity.z = ang_vel[2];
    imu_publisher_->publish(msg);
}
