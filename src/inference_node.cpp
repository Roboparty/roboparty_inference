// SPDX-License-Identifier: GPL-3.0
// Copyright (C) 2025-2026 Luo1imasi

#include "inference_node.hpp"
#include "utils/robot_status.hpp"

#include <sys/mman.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace {
std::string asset_path(const std::string& dir, const std::string& file) {
    return (std::filesystem::path(dir) / file).lexically_normal().string();
}

std::chrono::microseconds loop_period(float dt) {
    using namespace std::chrono;
    const float us = dt * 1'000'000.0f;
    if (!(us >= 1 && us < duration_cast<microseconds>(steady_clock::duration::max()).count())) {
        throw std::runtime_error("Loop period must be representable and at least one microsecond");
    }
    return microseconds(static_cast<long long>(us));
}

void wait_for_next_period(std::chrono::steady_clock::time_point& next, std::chrono::microseconds period,
                          std::chrono::steady_clock::time_point now) {
    if (now > next) {
        next += period * ((now - next) / period);
        if (next < now) next += period;
    }
    std::this_thread::sleep_until(next);
}
}  // namespace

InferenceNode::InferenceNode() : Node("inference_node") {
    const auto robot_name = declare_parameter<std::string>("robot_name", "rpo");
    const auto robot_dir = std::string(ROOT_DIR) + "robots/" + robot_name;
    const auto robot_config = declare_parameter<std::string>("robot_config", robot_dir + "/robot.yaml");
    const auto policy_config = declare_parameter<std::string>("policy_config", robot_dir + "/configs/default.yaml");
    const auto joy_config =
        declare_parameter<std::string>("joy_config", std::string(ROOT_DIR) + "configs/joy/xbox_xinput.yaml");
    const auto model_dir = declare_parameter<std::string>("model_dir", robot_dir + "/models");
    const auto motion_dir = declare_parameter<std::string>("motion_dir", robot_dir + "/motions");
    const auto latent_dir = declare_parameter<std::string>("latent_dir", robot_dir + "/latents");

    auto config = load_policy_config(policy_config);
    joint_num_ = config.joint_num;
    dt_ = config.dt;
    policy_dt_ = dt_ * config.decimation;
    const auto control_period = loop_period(dt_);
    const auto inference_period = loop_period(policy_dt_);
    policy_transition_duration_ = config.transition_duration;
    switch_graph_ = std::move(config.switch_graph);

    std::string live_topic;
    policies_.resize(config.policies.size());
    for (size_t i = 0; i < policies_.size(); ++i) {
        policies_[i].spec = std::move(config.policies[i]);
        setup_policy(static_cast<int>(i), motion_dir, latent_dir, live_topic);
    }

    joy_mapper_.load_file(joy_config, playback_);
    rcl_interfaces::msg::ParameterDescriptor descriptor;
    descriptor.read_only = true;
    declare_parameter<std::string>("joy_controls", joy_mapper_.controls(playback_), descriptor, true);

    robot_ = std::make_unique<RobotInterface>(robot_config, dt_);
    if (robot_->joint_count() != static_cast<size_t>(joint_num_)) {
        throw std::runtime_error("Robot and policy joint counts differ");
    }

    Ort::ThreadingOptions thread_opts;
    if (config.intra_threads > 0) thread_opts.SetGlobalIntraOpNumThreads(config.intra_threads);
    env_ = std::make_unique<Ort::Env>(thread_opts, ORT_LOGGING_LEVEL_WARNING, "ONNXRuntimeInference");
    for (auto& policy : policies_) {
        setup_model(policy.ctx, asset_path(model_dir, policy.spec.model), policy.obs_dim);
    }
    initialize_runtime_state();
    reset_runtime_state();
    setup_topics(config.perception_obs_topic.value_or("elevation_data"), live_topic);
    setup_services();
    RCLCPP_INFO(get_logger(), "Robot %s, config %s, initial policy %s, %zu entries",
                robot_name.c_str(), policy_config.c_str(), policies_.front().spec.name.c_str(), playback_.size());
    try {
        inference_thread_ = std::thread(&InferenceNode::inference, this, inference_period);
        control_thread_ = std::thread(&InferenceNode::control, this, control_period);
    } catch (...) {
        shutdown();
        throw;
    }
}

InferenceNode::~InferenceNode() {
    shutdown();
}

int InferenceNode::shutdown() {
    is_running_.store(false);
    if (reset_thread_.joinable()) finish_reset();
    rclcpp::shutdown();
    if (robot_->is_init_.load()) {
        try {
            robot_->deinit_motors();
        } catch (const std::exception& e) {
            int expected = 0;
            fatal_exit_code_.compare_exchange_strong(expected, robot_status::process_exit_code(e));
            RCLCPP_ERROR(get_logger(), "Failed to deinitialize motors during shutdown: %s", e.what());
        }
    }
    if (inference_thread_.joinable()) inference_thread_.join();
    if (control_thread_.joinable()) control_thread_.join();
    return fatal_exit_code_.load();
}

void InferenceNode::setup_policy(int index, const std::string& motion_dir, const std::string& latent_dir,
                                 std::string& live_topic) {
    auto& policy = policies_[index];
    const auto& spec = policy.spec;
    const std::string layout_name = "obs_layout (" + spec.name + ")";
    const auto inputs = build_obs_plan(policy, layout_name);
    const size_t first_entry = playback_.size();
    if (inputs.interrupt) {
        constexpr int arm_joints = 10;
        if (joint_num_ < arm_joints) throw std::runtime_error("interrupt requires at least 10 joints");
        interrupt_q_.resize(arm_joints);
        playback_.add({spec.name + "/interrupt", index, nullptr, nullptr, true});
    }
    if (policy.reference_generator && !spec.live_reference_topic.empty()) {
        if (!live_topic.empty() && live_topic != spec.live_reference_topic) {
            throw std::runtime_error("Conflicting live_reference_topic across policies: '" +
                                     live_topic + "' vs '" + spec.live_reference_topic + "'");
        }
        live_topic = spec.live_reference_topic;
        playback_.add({spec.name + "/live", index, nullptr, nullptr, false, true});
    }
    if (inputs.motion) {
        if (spec.motions.empty() && !policy.reference_generator) {
            throw std::runtime_error(layout_name + " requires at least one motion");
        }
        for (const auto& file : spec.motions) {
            auto motion = std::make_shared<const MotionLoader>(asset_path(motion_dir, file), *inputs.motion);
            if (motion->get_num_joints() != static_cast<size_t>(joint_num_)) {
                throw std::runtime_error("Motion " + file + " needs joint_num joints");
            }
            playback_.add({spec.name + "/motion/" + motion->get_name(), index, std::move(motion), nullptr});
        }
    }
    if (inputs.latent_dim) {
        if (spec.latents.empty()) throw std::runtime_error(layout_name + " latent needs latents");
        for (const auto& file : spec.latents) {
            auto latent = std::make_shared<const LatentLoader>(asset_path(latent_dir, file),
                                                              spec.gamma, spec.window_size);
            if (latent->get_dim() != static_cast<size_t>(inputs.latent_dim)) {
                throw std::runtime_error(layout_name + " latent dimension mismatch for " + file);
            }
            const auto name = spec.name + "/latent/" + std::filesystem::path(file).stem().string();
            playback_.add({name, index, nullptr, std::move(latent)});
        }
    }
    if (index > 0 && playback_.size() == first_entry) {
        playback_.add({spec.name, index, nullptr, nullptr});
    }
    playback_.add_policy(spec.name, first_entry);
}

void InferenceNode::setup_model(ModelContext& ctx, const std::string& model_path, int input_size) {
    Ort::SessionOptions session_options;
    session_options.DisablePerSessionThreads();
    session_options.EnableCpuMemArena();
    session_options.EnableMemPattern();
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    ctx.session = Ort::Session(*env_, model_path.c_str(), session_options);
    if (ctx.session.GetInputCount() != 1 || ctx.session.GetOutputCount() != 1) {
        throw std::runtime_error("ONNX model must have one input and one action output: " + model_path);
    }

    const auto tensor_shape = [&](const Ort::TypeInfo& type, int size, bool output) {
        const auto info = type.GetTensorTypeAndShapeInfo();
        auto shape = info.GetShape();
        if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || shape.empty()) {
            throw std::runtime_error("ONNX input and action output must be non-scalar float32 tensors: " + model_path);
        }
        if (shape[0] == -1) shape[0] = 1;
        if (output && shape.size() > 1 && shape[1] == -1) shape[1] = size;
        int elements = 1;
        for (const auto dim : shape) {
            // Bounding the product by the buffer size also prevents multiplication overflow.
            if (dim <= 0 || dim > size / elements) {
                throw std::runtime_error("Invalid ONNX tensor shape: " + model_path);
            }
            elements *= static_cast<int>(dim);
        }
        if (elements != size) {
            throw std::runtime_error(std::string("ONNX ") + (output ? "output" : "input") +
                                     " shape must contain " + std::to_string(size) + " elements: " + model_path);
        }
        return shape;
    };
    const auto input_shape = tensor_shape(ctx.session.GetInputTypeInfo(0), input_size, false);
    const auto output_shape = tensor_shape(ctx.session.GetOutputTypeInfo(0), joint_num_, true);
    Ort::AllocatorWithDefaultOptions allocator;
    ctx.input_name = ctx.session.GetInputNameAllocated(0, allocator).get();
    ctx.output_name = ctx.session.GetOutputNameAllocated(0, allocator).get();
    ctx.input_buffer.resize(input_size);
    ctx.output_buffer.resize(joint_num_);
    const auto memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
    ctx.input_tensor = Ort::Value::CreateTensor<float>(
        memory_info, ctx.input_buffer.data(), ctx.input_buffer.size(), input_shape.data(), input_shape.size());
    ctx.output_tensor = Ort::Value::CreateTensor<float>(
        memory_info, ctx.output_buffer.data(), ctx.output_buffer.size(), output_shape.data(), output_shape.size());

    // Warm up once so switching to this policy does not incur a cold-start latency spike.
    ctx.run();
}

void InferenceNode::reset_runtime_state(bool keep_active_entry) {
    is_running_.store(false);
    finish_switch(true);
    std::unique_lock<std::mutex> mode_lock(mode_mutex_);
    std::unique_lock<std::mutex> control_lock(control_mutex_);
    const size_t preserved_entry = playback_.active() ? selected_entry_idx_.load() : Playback::initial;
    {
        std::lock_guard<std::mutex> lock(interrupt_mutex_);
        if (keep_active_entry && playback_.active()) playback_.rewind();
        else playback_.stop();
    }
    const PolicySpec& base = active_policy().spec;
    {
        std::lock_guard<std::mutex> lock(interrupt_mutex_);
        has_interrupt_target_ = false;
        const auto& angles = base.joint_default_angle;
        std::copy(angles.end() - interrupt_q_.size(), angles.end(), interrupt_q_.begin());
    }
    {
        std::unique_lock<std::mutex> lock(cmd_mutex_);
        cmd_vel_.fill(0.0f);
        active_clip_cmd_ = base.clip_cmd;
    }
    {
        std::unique_lock<std::mutex> lock(perception_mutex_);
        std::fill(perception_obs_buffer_.begin(), perception_obs_buffer_.end(), 0.0f);
    }
    {
        std::unique_lock<std::mutex> lock(target_mutex_);
        policy_transition_elapsed_ = policy_transition_duration_;
        control_spec_ = &base;
        active_kp_ = base.kp;
        active_kd_ = base.kd;
        for (int i = 0; i < joint_num_; i++) {
            const float q0 = static_cast<float>(base.joint_default_angle[i]);
            target_q_[i] = q0;
            filtered_q_[i] = q0;
            policy_target_q_[i] = q0;
        }
    }
    // Other policies reset their reference when activated.
    if (auto& generator = active_policy().reference_generator) generator->reset();
    clear_obs_history();
    if (!keep_active_entry) {
        selected_entry_idx_ = playback_.size() ? 0 : Playback::initial;
        // Back to each policy's first motion and latent: earlier entries are applied last.
        for (size_t i = playback_.size(); i-- > 0;) {
            use_entry_files(playback_.entry(i));
        }
    } else if (preserved_entry != Playback::initial) {
        selected_entry_idx_ = preserved_entry;
    }
    request_depth_history_reset();
}

const char* InferenceNode::start_inference() {
    if (is_running_) throw robot_status::Error(RobotEvent::INVALID_STATE, "Inference is already running");
    if (!robot_->is_init_) throw robot_status::Error(RobotEvent::INVALID_STATE, "Motors are not initialized, cannot start inference");
    std::lock_guard<std::mutex> lock(mode_mutex_);
    const auto& spec = active_policy().spec;
    const auto ready = robot_->ready_state_.load();
    if (spec.require_reset && (reset_thread_running_ || ready != RobotInterface::ReadyState::Reset)) {
        throw robot_status::Error(RobotEvent::INVALID_STATE, "Complete motor reset before starting inference");
    }
    if (reset_thread_running_ || ready == RobotInterface::ReadyState::None) {
        throw robot_status::Error(RobotEvent::INVALID_STATE, "Sync sensors with reset_joints before starting inference");
    }
    sample_robot_state(spec);
    {
        std::lock_guard<std::mutex> target_lock(target_mutex_);
        target_q_ = joints_.position;
        filtered_q_ = joints_.position;
        if (!spec.require_reset) policy_target_q_ = joints_.position;
    }
    // The robot may have turned while paused. Realign on the next reference step.
    if (auto& generator = active_policy().reference_generator) generator->realign();
    is_running_.store(true);
    return "Inference started";
}

const char* InferenceNode::stop_inference() {
    if (!is_running_.exchange(false)) throw robot_status::Error(RobotEvent::INVALID_STATE, "Inference is already stopped");
    finish_switch(true);
    return "Inference stopped";
}

void InferenceNode::use_entry_files(const Playback::Entry& entry) {
    PolicyRuntime& policy = policies_[entry.policy];
    if (entry.motion) policy.motion_loader = entry.motion;
    if (entry.latent) policy.latent_loader = entry.latent;
}

void InferenceNode::request_depth_history_reset() {
    if (!clear_depth_history_client_ || !clear_depth_history_client_->service_is_ready()) {
        return;
    }
    auto request = std::make_shared<std_srvs::srv::Trigger::Request>();
    clear_depth_history_client_->async_send_request(request);
}

InferenceNode::PolicyRuntime& InferenceNode::active_policy() {
    return policies_[playback_.policy_index()];
}

// Caller holds mode_mutex_.
void InferenceNode::process_switch() {
    // The executor validates and reports switches. Only this thread applies them.
    std::lock_guard<std::mutex> switch_lock(pending_switch_mutex_);
    auto& req = pending_switch_;
    if (req.type == SwitchRequestType::None || req.completed ||
        std::chrono::steady_clock::now() >= req.deadline) return;
    const auto* entry = req.entry_idx == Playback::initial ? nullptr : &playback_.entry(req.entry_idx);
    const bool policy_changed = playback_.policy_index() != (entry ? entry->policy : 0);
    {
        std::lock_guard<std::mutex> lock(interrupt_mutex_);
        has_interrupt_target_ = false;
        if (entry) playback_.start(req.entry_idx);
        else playback_.stop();
    }
    if (entry) use_entry_files(*entry);
    clear_obs_history(is_running_.load());
    if (policy_changed) {
        apply_policy_settings();
        if (is_running_.load() && policies_[entry ? entry->policy : 0].spec.require_reset) {
            robot_->mark_reset_completed();
        }
    }
    req.completed = true;
}

// Caller holds mode_mutex_. Only policy changes update controller settings.
void InferenceNode::apply_policy_settings() {
    const auto& policy = active_policy();
    const PolicySpec& spec = policy.spec;
    if (policy.reference_generator) {
        policy.reference_generator->reset();
    }
    if (spec.use_depth) {
        request_depth_history_reset();
    }
    {
        std::unique_lock<std::mutex> cmd_lock(cmd_mutex_);
        active_clip_cmd_ = spec.clip_cmd;
        for (size_t i = 0; i < 3; ++i) {
            cmd_vel_[i] = std::clamp(cmd_vel_[i],
                                     static_cast<float>(active_clip_cmd_[i * 2]),
                                     static_cast<float>(active_clip_cmd_[i * 2 + 1]));
        }
    }
    {
        std::unique_lock<std::mutex> target_lock(target_mutex_);
        target_q_ = filtered_q_;
        control_spec_ = &spec;
        if (policy_transition_duration_ > 0.0f && is_running_.load()) {
            transition_start_kp_ = active_kp_;
            transition_start_kd_ = active_kd_;
            policy_transition_elapsed_ = 0.0f;
        } else {
            active_kp_ = spec.kp;
            active_kd_ = spec.kd;
            policy_transition_elapsed_ = policy_transition_duration_;
        }
    }
}

void InferenceNode::initialize_runtime_state() {
    joint_state_msg_.name.resize(joint_num_);
    joint_state_msg_.position.resize(joint_num_);
    joint_state_msg_.velocity.resize(joint_num_);
    joint_state_msg_.effort.resize(joint_num_);
    action_msg_.name.resize(joint_num_);
    action_msg_.position.resize(joint_num_);
    for (int i = 0; i < joint_num_; i++) {
        joint_state_msg_.name[i] = "joint_" + std::to_string(i + 1);
        action_msg_.name[i] = "action_" + std::to_string(i + 1);
    }

    transition_start_kp_.resize(joint_num_);
    transition_start_kd_.resize(joint_num_);
    target_q_.resize(joint_num_);
    filtered_q_.resize(joint_num_);
    policy_target_q_.resize(joint_num_);
    joints_.position.resize(joint_num_);
    joints_.velocity.resize(joint_num_);
    joints_.effort.resize(joint_num_);
    perception_obs_buffer_.resize(perception_obs_num_);
}

void InferenceNode::sample_robot_state(const PolicySpec& spec) {
    robot_->sample_imu(imu_);
    robot_->copy_joints(joints_);
    const auto& q = imu_.quat;
    gravity_b_ = Eigen::Quaternionf(q[0], q[1], q[2], q[3]).inverse() * -Eigen::Vector3f::UnitZ();
    if (gravity_b_.z() > spec.gravity_z_upper) {
        throw robot_status::Error(RobotEvent::FALL, "Robot fell down, gravity_z=" + std::to_string(gravity_b_.z()));
    }
    const auto& limits = spec.joint_limits;
    for (size_t i = 0; i < limits.size() / 2; ++i) {
        if (joints_.position[i] < limits[i * 2] || joints_.position[i] > limits[i * 2 + 1]) {
            const auto& name = joint_state_msg_.name[i];
            throw robot_status::Error(RobotEvent::JOINT_LIMIT,
                             name + " position " + std::to_string(joints_.position[i]) + " outside [" +
                             std::to_string(limits[i * 2]) + ", " + std::to_string(limits[i * 2 + 1]) + "]", {name});
        }
    }
}

void InferenceNode::apply_interrupt() {
    std::lock_guard<std::mutex> lock(interrupt_mutex_);
    const size_t offset = target_q_.size() - interrupt_q_.size();
    // Hold the measured pose until the first reference after each enable.
    if (!has_interrupt_target_) {
        for (size_t i = 0; i < interrupt_q_.size(); ++i) {
            const float feedback = joints_.position[offset + i];
            if (std::abs(feedback - interrupt_q_[i]) > interrupt_feedback_deadband_) {
                interrupt_q_[i] = feedback;
            }
        }
    }
    std::copy(interrupt_q_.begin(), interrupt_q_.end(), target_q_.begin() + offset);
}

void InferenceNode::apply_action() {
    std::unique_lock<std::mutex> control_lock(control_mutex_);
    if (!is_running_.load()) {
        return;
    }
    std::unique_lock<std::mutex> lock(target_mutex_);
    const auto& spec = *control_spec_;
    float alpha = spec.act_alpha;
    if (policy_transition_elapsed_ < policy_transition_duration_) {
        const float progress = policy_transition_elapsed_ / policy_transition_duration_;
        const float weight = progress * progress * (3.0f - 2.0f * progress);
        const float initial_alpha = std::min(spec.act_alpha, 0.02f);
        alpha = initial_alpha + weight * (spec.act_alpha - initial_alpha);
        for (size_t i = 0; i < active_kp_.size(); i++) {
            active_kp_[i] = transition_start_kp_[i] + weight * (spec.kp[i] - transition_start_kp_[i]);
            active_kd_[i] = transition_start_kd_[i] + weight * (spec.kd[i] - transition_start_kd_[i]);
        }
        policy_transition_elapsed_ = std::min(
            policy_transition_elapsed_ + dt_, policy_transition_duration_);
        if (policy_transition_elapsed_ >= policy_transition_duration_) {
            active_kp_ = spec.kp;
            active_kd_ = spec.kd;
        }
    }
    for (size_t i = 0; i < target_q_.size(); i++) {
        filtered_q_[i] = alpha * target_q_[i] + (1.0f - alpha) * filtered_q_[i];
    }
    lock.unlock();
    // The control thread owns the blended gains. With transitions off, use the immutable policy.
    const bool blend = policy_transition_duration_ > 0.0f;
    robot_->apply_action(filtered_q_, {}, blend ? active_kp_ : spec.kp, blend ? active_kd_ : spec.kd);
}

bool InferenceNode::setup_thread(const char* name, const char* cpu_env, int cpu, int priority) {
    pthread_setname_np(pthread_self(), name);
    if (const char* value = std::getenv(cpu_env)) {
        char* end = nullptr;
        const long parsed = std::strtol(value, &end, 10);
        if (*value >= '0' && *value <= '9' && *end == '\0' && parsed < CPU_SETSIZE) {
            cpu = static_cast<int>(parsed);
        } else {
            RCLCPP_WARN(get_logger(), "Invalid %s='%s'; using CPU%d", cpu_env, value, cpu);
        }
    }
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu, &cpuset);
    int error = pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
    std::string message;
    if (error != 0) {
        message = std::string(cpu_env) + " CPU" + std::to_string(cpu) + " affinity failed: " + std::strerror(error);
    } else {
        sched_param sp{};
        sp.sched_priority = priority;
        error = pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp);
        if (error == 0) return true;
        message = std::string("Failed to set realtime priority for ") + name + ": " + std::strerror(error);
    }
    report_fatal(name, std::runtime_error(message));
    return false;
}

void InferenceNode::control(std::chrono::microseconds period) {
    if (!setup_thread("control", "ROBOT_CONTROL_CPU", 5, 45)) return;
    auto next_release = std::chrono::steady_clock::now();
    while (rclcpp::ok()) {
        next_release += period;
        try {
            apply_action();
        } catch (const std::exception& e) {
            report_fatal("control", e);
            return;
        }
        wait_for_next_period(next_release, period, std::chrono::steady_clock::now());
    }
}

void InferenceNode::inference(std::chrono::microseconds period) {
    if (!setup_thread("inference", "ROBOT_INFERENCE_CPU", 4, 35)) return;
    auto next_release = std::chrono::steady_clock::now();

    while (rclcpp::ok()) {
        next_release += period;
        const auto loop_start = std::chrono::steady_clock::now();

        try {
            infer_once();
        } catch (const std::exception& e) {
            report_fatal("inference", e);
            return;
        }

        const auto loop_end = std::chrono::steady_clock::now();
        if (loop_end > next_release && is_running_) {
            const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(loop_end - loop_start);
            RCLCPP_WARN(get_logger(), "Inference loop overran! Took %lld us, but period is %lld us.",
                        static_cast<long long>(elapsed.count()), static_cast<long long>(period.count()));
        }
        wait_for_next_period(next_release, period, loop_end);
    }
}

void InferenceNode::infer_once() {
    std::lock_guard<std::mutex> mode_lock(mode_mutex_);
    if (!is_running_) return;
    process_switch();
    auto& policy = active_policy();
    const PolicySpec& spec = policy.spec;
    sample_robot_state(spec);
    update_obs_history(policy);
    publish_imu(imu_);
    publish_joint_states(joints_, joint_state_msg_);
    gather_obs_history(policy, policy.ctx.input_buffer);
    playback_.advance(policy_dt_);

    policy.ctx.run();
    const auto& actions = policy.ctx.output_buffer;
    for (size_t i = 0; i < actions.size(); ++i) {
        if (!std::isfinite(actions[i])) {
            const auto& name = joint_state_msg_.name[spec.usd2urdf[i]];
            throw robot_status::Error(RobotEvent::INVALID_ACTION, spec.name + " produced a non-finite action for " + name,
                             {name});
        }
    }

    {
        std::lock_guard<std::mutex> lock(target_mutex_);
        for (size_t i = 0; i < actions.size(); ++i) {
            const float action = spec.action_rescale * std::clamp(actions[i], -spec.clip_actions, spec.clip_actions);
            const auto joint_idx = spec.usd2urdf[i];
            const float target_q = action * spec.action_scale[joint_idx] +
                                   static_cast<float>(spec.joint_default_angle[joint_idx]);
            policy_target_q_[joint_idx] = target_q;
            target_q_[joint_idx] = target_q;
        }
        if (playback_.interrupting()) apply_interrupt();
        std::copy(target_q_.begin(), target_q_.end(), action_msg_.position.begin());
    }
    publish_action();
}

int main(int argc, char **argv) {
    std::shared_ptr<InferenceNode> node;
    int exit_code = 0;
    try {
        rclcpp::init(argc, argv);
        if (mlockall(MCL_CURRENT | MCL_FUTURE) == -1) {
            RCLCPP_WARN(rclcpp::get_logger("main"), "mlockall failed.");
        }
        pthread_setname_np(pthread_self(), "main");
        node = std::make_shared<InferenceNode>();
        rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), 2);
        executor.add_node(node);
        executor.spin();
    } catch (const std::exception &e) {
        exit_code = robot_status::process_exit_code(e);
        std::fprintf(stderr, "inference_node: %s\n", e.what());
    }
    if (node) {
        const int node_exit_code = node->shutdown();
        if (node_exit_code) exit_code = node_exit_code;
    } else {
        rclcpp::shutdown();
    }
    node.reset();
    return exit_code;
}
