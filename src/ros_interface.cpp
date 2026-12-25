// SPDX-License-Identifier: GPL-3.0
// Copyright (C) 2025-2026 Luo1imasi

#include "inference_node.hpp"

#include <functional>
#include <limits>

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
    const auto run = [this](auto action) {
        try {
            const char* message = (this->*action)();
            RCLCPP_INFO(get_logger(), "%s", message);
        } catch (const std::exception& e) {
            RCLCPP_WARN(get_logger(), "%s", e.what());
        }
    };
    if (events[JoyAction::ToggleMotors]) {
        run(robot_->is_init_ ? &InferenceNode::deinit_motors : &InferenceNode::init_motors);
    }
    if (events[JoyAction::ResetJoints]) run(&InferenceNode::start_joint_reset);
    if (events[JoyAction::ToggleInference]) {
        run(is_running_ ? &InferenceNode::stop_inference : &InferenceNode::start_inference);
    }
    const auto count = playback_.size();
    if (events.selected_entry) select_entry(*events.selected_entry);
    else if (events[JoyAction::SelectPrev]) select_entry((selected_entry_idx_ + count - 1) % count);
    else if (events[JoyAction::SelectNext]) select_entry((selected_entry_idx_ + 1) % count);

    if (count > 0 && (events[JoyAction::Return] || events[JoyAction::Play]) &&
        !request_switch(events[JoyAction::Return] ? SwitchRequestType::Return : SwitchRequestType::Play)) {
        RCLCPP_WARN(get_logger(), "Wait for joint reset to finish before switching");
    }
}

void InferenceNode::select_entry(size_t index) {
    selected_entry_idx_ = index;
    RCLCPP_INFO(get_logger(), "Selected %s", playback_.entry(index).name.c_str());
}

bool InferenceNode::request_switch(SwitchRequestType type) {
    if (playback_.size() == 0 || reset_thread_running_) return false;
    std::lock_guard<std::mutex> lock(mode_mutex_);
    set_pending_switch({type, type == SwitchRequestType::Play ? selected_entry_idx_ : 0});
    if (!is_running_) process_switch();
    return true;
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

const char* InferenceNode::init_motors() {
    if (robot_->is_init_) throw std::runtime_error("Motors are already initialized");
    if (reset_thread_.joinable()) reset_thread_.join();
    robot_->init_motors();
    return "Motors initialized successfully";
}

const char* InferenceNode::deinit_motors() {
    reset_runtime_state();
    robot_->deinit_motors();
    return "Motors deinitialized successfully";
}

const char* InferenceNode::start_joint_reset() {
    if (reset_thread_running_) throw std::runtime_error("Joint reset is already in progress");
    if (!robot_->is_init_) throw std::runtime_error("Motors are not initialized");
    reset_runtime_state(true);
    if (reset_thread_.joinable()) reset_thread_.join();
    const PolicySpec* spec = nullptr;
    {
        std::lock_guard<std::mutex> lock(mode_mutex_);
        spec = &active_policy().spec;
    }
    reset_thread_running_ = true;
    try {
        reset_thread_ = std::thread([this, spec]() {
            const char* op = spec->require_reset ? "Motor reset" : "Sensor sync";
            try {
                if (spec->require_reset) {
                    robot_->reset_joints(spec->joint_default_angle, spec->kp, spec->kd);
                } else {
                    robot_->sync_joints();
                }
                RCLCPP_INFO(get_logger(), "%s %s", op, robot_->is_init_ ? "completed" : "interrupted");
            } catch (const std::exception& e) {
                RCLCPP_WARN(get_logger(), "%s failed: %s", op, e.what());
            } catch (...) {
                RCLCPP_ERROR(get_logger(), "%s failed with an unknown exception", op);
            }
            reset_thread_running_ = false;
        });
    } catch (...) {
        reset_thread_running_ = false;
        throw;
    }
    return spec->require_reset ? "Joint reset started" : "Sensor sync started";
}

void InferenceNode::setup_services() {
    using Trigger = std_srvs::srv::Trigger;
    const auto bind = [this](const char* name, auto action) {
        services_.push_back(create_service<Trigger>(name,
            [action](std::shared_ptr<Trigger::Request>, std::shared_ptr<Trigger::Response> response) {
                try {
                    response->message = action();
                    response->success = true;
                } catch (const std::exception& e) {
                    response->success = false;
                    response->message = e.what();
                }
            }));
    };
    bind("init_motors", [this] { return init_motors(); });
    bind("deinit_motors", [this] { return deinit_motors(); });
    bind("reset_joints", [this] { return start_joint_reset(); });
    bind("start_inference", [this] { return start_inference(); });
    bind("stop_inference", [this] { return stop_inference(); });
    bind("set_zeros", [this] {
        if (is_running_) throw std::runtime_error("Inference is running, cannot set zeros");
        robot_->set_zeros();
        return "Zero commands sent; power-cycle the motors before use";
    });
    bind("clear_errors", [this] {
        robot_->clear_errors();
        return "Errors cleared successfully";
    });
    bind("refresh_joints", [this] {
        robot_->refresh_joints();
        return "Motors refreshed successfully";
    });
    bind("read_joints", [this] {
        RobotInterface::JointState state;
        sensor_msgs::msg::JointState msg;
        msg.name = joint_state_msg_.name;
        robot_->read_joints();
        robot_->copy_joints(state);
        publish_joint_states(state, msg);
        return "Joints read successfully";
    });
    bind("read_imu", [this] {
        RobotInterface::ImuState state;
        robot_->sample_imu(state);
        publish_imu(state);
        return "IMU read successfully";
    });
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
