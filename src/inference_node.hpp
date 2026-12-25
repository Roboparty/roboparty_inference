// SPDX-License-Identifier: GPL-3.0
// Copyright (C) 2025-2026 Luo1imasi

#pragma once

#include <onnxruntime_cxx_api.h>
#include <string>
#include <string_view>
#include <vector>
#include <mutex>
#include <atomic>
#include <algorithm>
#include <array>
#include <memory>
#include <optional>
#include <stdexcept>
#include <Eigen/Geometry>
#include <cmath>
#include <chrono>
#include <filesystem>
#include <thread>
#include <functional>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <sensor_msgs/msg/joy.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <roboparty_inference/msg/policy_catalog.hpp>
#include <roboparty_inference/msg/robot_event.hpp>
#include <roboparty_inference/msg/robot_status.hpp>
#include <roboparty_inference/srv/select_policy.hpp>
#include "utils/motion_loader.hpp"
#include "utils/latent_loader.hpp"
#include "utils/playback.hpp"
#include "utils/joy_mapper.hpp"
#include "utils/policy_config.hpp"
#include "utils/reference_generator.hpp"
#include "robot_interface.hpp"

class InferenceNode;

struct ObsSource {
    std::string_view name;
    size_t dim;  // Zero for variable-width inputs.
    void (InferenceNode::*get)(std::vector<float>& segment);
    void (*project)(const PolicySpec&, const float*, float*, size_t) = nullptr;
    bool policy_scoped = false;
    std::optional<MotionLoader::Format> motion = std::nullopt;

    void write(const PolicySpec& spec, const float* raw, float* out) const {
        if (project) project(spec, raw, out, dim);
        else std::copy_n(raw, dim, out);
    }
};

struct ObsIndex {
    size_t channel = 0;
    size_t lag = 0;
};

struct ObsChannel {
    ObsSource source;
    std::vector<std::vector<float>> frames;
    size_t head = 0;
    size_t valid_count = 0;

    const float* latest() const { return frames[head].data(); }
    void clear() {
        head = 0;
        valid_count = 0;
    }
};

class InferenceNode : public rclcpp::Node {
   public:
    struct ModelContext {
        Ort::Session session{nullptr};
        std::string input_name, output_name;
        std::vector<float> input_buffer, output_buffer;
        Ort::Value input_tensor{nullptr}, output_tensor{nullptr};

        void run() {
            const char* input = input_name.c_str();
            const char* output = output_name.c_str();
            session.Run(Ort::RunOptions{nullptr}, &input, &input_tensor, 1, &output, &output_tensor, 1);
        }
    };

    struct PolicyRuntime {
        PolicySpec spec;
        std::vector<size_t> scoped_obs_channels;
        std::vector<size_t> proprio_channels;
        std::vector<ObsIndex> obs_indices;
        int obs_dim = 0;
        ModelContext ctx;
        // Current motion and latent: the first listed file, or the one LB last switched to.
        std::shared_ptr<const MotionLoader> motion_loader;
        std::shared_ptr<const LatentLoader> latent_loader;
        std::unique_ptr<ReferenceGenerator> reference_generator;
    };

    InferenceNode();
    ~InferenceNode() override;
    int shutdown();

   private:
    using RobotEvent = roboparty_inference::msg::RobotEvent;
    using RobotStatus = roboparty_inference::msg::RobotStatus;

    enum class Command {
        InitMotors,
        DeinitMotors,
        ResetJoints,
        StartInference,
        StopInference,
        SelectPolicy,
        PlaySelected,
        ReturnToInitial,
        SetZeros,
        ClearErrors,
        RefreshJoints,
        ReadJoints,
        ReadImu,
    };

    void setup_topics(const std::string& perception_topic, const std::string& live_topic);
    void setup_services();
    RobotEvent run_command(Command command);
    RobotEvent run_command(Command command, std::function<std::string()> action);
    void finish_reset();
    void finish_async();
    void finish_switch(bool cancel);
    void report_fatal(const char* operation, const std::exception& error);
    RobotStatus make_status_locked();
    std::mutex status_mutex_;
    struct Deadline {
        const char* operation = nullptr;
        std::chrono::steady_clock::time_point at{};
    } command_deadline_, reset_deadline_;
    std::atomic<int> fatal_exit_code_{0};
    std::string last_motor_fault_;

    std::unique_ptr<RobotInterface> robot_;
    std::atomic<bool> is_running_{false};
    bool use_joy_velocity_ = true;  // ROS callbacks share the mutually exclusive callback group.
    bool has_interrupt_target_ = false;
    static constexpr float interrupt_feedback_deadband_ = 0.02f;
    float policy_dt_ = 0.0f;
    Playback playback_;  // Changing the active entry also takes interrupt_mutex_.
    LiveReference live_reference_;
    std::optional<Eigen::Quaternionf> reference_yaw_offset_;
    std::atomic<size_t> selected_entry_idx_{Playback::initial};
    JoyMapper joy_mapper_;
    int perception_obs_num_ = 0, joint_num_ = 23;
    std::unique_ptr<Ort::Env> env_;

    rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr live_reference_subscription_;
    rclcpp::Subscription<sensor_msgs::msg::Joy>::SharedPtr joy_subscription_;
    rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr cmd_subscription_;
    rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr perception_subscription_;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_ref_subscription_;
    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr action_publisher_;
    rclcpp::Publisher<sensor_msgs::msg::Imu>::SharedPtr imu_publisher_;
    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_state_publisher_;
    rclcpp::Publisher<roboparty_inference::msg::RobotStatus>::SharedPtr status_publisher_;
    rclcpp::Publisher<RobotEvent>::SharedPtr event_publisher_;
    rclcpp::Publisher<roboparty_inference::msg::PolicyCatalog>::SharedPtr catalog_publisher_;
    std::vector<rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr> services_;
    rclcpp::Service<roboparty_inference::srv::SelectPolicy>::SharedPtr select_service_;
    rclcpp::TimerBase::SharedPtr result_timer_, status_timer_;
    rclcpp::CallbackGroup::SharedPtr status_group_;
    rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr clear_depth_history_client_;

    std::thread inference_thread_;
    std::thread control_thread_;
    std::thread reset_thread_;
    std::atomic<bool> reset_thread_running_{false};
    RobotEvent reset_result_;  // Read only after joining the reset worker.
    float policy_transition_duration_ = 0.25f;
    float policy_transition_elapsed_ = 0.25f;
    float dt_ = 0.001f;
    std::vector<PolicyRuntime> policies_;
    SwitchGraph switch_graph_;
    enum class SwitchRequestType { None, Play, Return };
    struct SwitchRequest {
        SwitchRequestType type = SwitchRequestType::None;
        size_t entry_idx = Playback::initial;
        std::chrono::steady_clock::time_point deadline;
        bool completed = false;
    };
    std::mutex pending_switch_mutex_;
    SwitchRequest pending_switch_{};

    std::mutex target_mutex_, perception_mutex_, interrupt_mutex_, cmd_mutex_, mode_mutex_, control_mutex_;
    std::vector<float> policy_target_q_, target_q_, filtered_q_, interrupt_q_;
    std::vector<float> perception_obs_buffer_;
    const PolicySpec* control_spec_ = nullptr;  // Guarded by target_mutex_; specs are stable after loading.
    std::vector<float> active_kp_, active_kd_, transition_start_kp_, transition_start_kd_;
    std::array<double, 6> active_clip_cmd_;
    std::array<float, 3> cmd_vel_{};
    RobotInterface::JointState joints_;
    RobotInterface::ImuState imu_;
    Eigen::Vector3f gravity_b_;
    std::vector<size_t> shared_obs_channels_;
    std::vector<ObsChannel> obs_channels_;
    sensor_msgs::msg::JointState joint_state_msg_, action_msg_;

    void subs_joy_callback(const std::shared_ptr<sensor_msgs::msg::Joy> msg);
    void subs_cmd_callback(const std::shared_ptr<geometry_msgs::msg::Twist> msg);
    void subs_perception_callback(const std::shared_ptr<std_msgs::msg::Float32MultiArray> msg);
    void subs_joint_ref_callback(const std::shared_ptr<sensor_msgs::msg::JointState> msg);
    void subs_live_reference_callback(const std::shared_ptr<std_msgs::msg::Float32MultiArray> msg);
    void inference(std::chrono::microseconds period);
    void infer_once();
    void control(std::chrono::microseconds period);
    bool setup_thread(const char* name, const char* cpu_env, int cpu, int priority);
    void apply_action();
    void sample_robot_state(const PolicySpec& spec);
    void apply_interrupt();
    const char* init_motors();
    const char* deinit_motors();
    const char* start_joint_reset();
    PolicyRuntime& active_policy();
    void apply_policy_settings();
    std::string select_entry(size_t index);
    std::string request_switch(SwitchRequestType type);
    void process_switch();

    struct PlaybackInputs {
        std::optional<MotionLoader::Format> motion;
        bool interrupt = false;
        int latent_dim = 0;
    };
    void setup_policy(int index, const std::string& motion_dir, const std::string& latent_dir, std::string& live_topic);
    PlaybackInputs build_obs_plan(PolicyRuntime& policy, const std::string& layout_name);
    void setup_model(ModelContext& ctx, const std::string& model_path, int input_size);

    void initialize_runtime_state();
    void reset_runtime_state(bool keep_active_entry = false);
    void request_depth_history_reset();
    const char* start_inference();
    const char* stop_inference();
    void use_entry_files(const Playback::Entry& entry);

    size_t register_obs_channel(ObsSource source, size_t capacity);
    void update_obs_history(const PolicyRuntime& policy);
    void gather_obs_history(const PolicyRuntime& policy, std::vector<float>& output) const;
    void clear_obs_history(bool policy_scoped_only = false);

    // Observation getters (store raw / physical values for shared channels).
    void get_cmd_vel_obs(std::vector<float>& segment);
    void get_ang_vel_obs(std::vector<float>& segment);
    void get_gravity_b_obs(std::vector<float>& segment);
    void get_dof_pos_obs(std::vector<float>& segment);
    void get_dof_vel_obs(std::vector<float>& segment);
    void get_policy_target_q_obs(std::vector<float>& segment);
    void get_raw_action_obs(std::vector<float>& segment);
    void get_interrupt_obs(std::vector<float>& segment);
    void get_perception_obs(std::vector<float>& segment);
    void get_joint_reference_obs(std::vector<float>& segment);
    void get_reference_window_obs(std::vector<float>& segment);
    void get_proprio_obs(std::vector<float>& segment);
    void get_aligned_quat_obs(std::vector<float>& segment);
    void get_pose_window_obs(std::vector<float>& segment);
    void get_root_quat_obs(std::vector<float>& segment);
    void get_latent_obs(std::vector<float>& segment);

    void publish_policy_catalog();
    void publish_status();
    void publish_event(const char* operation, RobotEvent event);
    void publish_joint_states(const RobotInterface::JointState& state, sensor_msgs::msg::JointState& msg);
    void publish_action();
    void publish_imu(const RobotInterface::ImuState& state);
};
