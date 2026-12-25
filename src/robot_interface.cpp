// SPDX-License-Identifier: GPL-3.0
// Copyright (C) 2025-2026 Luo1imasi

#include "robot_interface.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <thread>
#include <yaml-cpp/yaml.h>

static constexpr float kTwoPi = 2.0f * static_cast<float>(M_PI);

static float wrap_joint(float position) {
    float wrapped = std::remainder(position, kTwoPi);
    return wrapped >= static_cast<float>(M_PI) ? wrapped - kTwoPi : wrapped;
}

RobotInterface::RobotInterface(const std::string& config_file, double control_dt) {
    if (!std::isfinite(control_dt) || control_dt <= 0 || 0.1 / control_dt > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("Invalid control_dt");
    }
    offline_threshold_cycles_ = std::max(1, static_cast<int>(std::ceil(0.1 / control_dt)));
    const auto config = YAML::LoadFile(config_file);
    const auto motors = config["motors"];
    const auto robot = config["robot"];
    if (!motors.IsMap() || !robot.IsMap()) {
        throw std::runtime_error("Expected motors and robot mappings in " + config_file);
    }

    motor_id_ = motors["motor_id"].as<std::vector<int>>();
    const auto interface_types = motors["motor_interface_type"].as<std::vector<std::string>>();
    const auto interfaces = motors["motor_interface"].as<std::vector<std::string>>();
    const auto types = motors["motor_type"].as<std::vector<std::string>>();
    const auto models = motors["motor_model"].as<std::vector<int>>();
    const auto offsets = motors["motor_zero_offset"].as<std::vector<double>>();
    const auto motor_num = motors["motor_num"].as<std::vector<int>>();
    const int master_offset = motors["master_id_offset"] ? motors["master_id_offset"].as<int>() : 0;
    const size_t count = motor_id_.size();
    const size_t buses = interfaces.size();
    if (!count || models.size() != count || offsets.size() != count) {
        throw std::runtime_error("Expected a motor_id, motor_model and motor_zero_offset for each motor");
    }
    if (interface_types.size() != buses || types.size() != buses || motor_num.size() != buses) {
        throw std::runtime_error("Expected motor_interface_type, motor_type and motor_num for each bus");
    }
    motor_bus_offsets_.push_back(0);
    for (int n : motor_num) {
        if (n <= 0 || static_cast<size_t>(n) > count - motor_bus_offsets_.back()) {
            throw std::runtime_error("Invalid motor_num for bus");
        }
        motor_bus_offsets_.push_back(motor_bus_offsets_.back() + n);
    }
    if (motor_bus_offsets_.back() != count) throw std::runtime_error("motor_num must sum to the motor count");

    canfd_slot_.assign(count, -1);
    for (size_t bus = 0; bus < buses; ++bus) {
        if (interface_types[bus] != "canfd") continue;
        // Match the batch drivers' motor_index_: XYN uses the low seven ID bits.
        const bool xyn = types[bus] == "XYN";
        const int max_id = (xyn || types[bus] == "RP") ? 7 : 8;
        std::array<bool, 8> used{};
        for (size_t i = motor_bus_offsets_[bus]; i < motor_bus_offsets_[bus + 1]; ++i) {
            const int raw_id = motor_id_[i];
            const int id = xyn ? (raw_id & 0x7f) : raw_id;
            if (raw_id < 0 || raw_id > std::numeric_limits<uint16_t>::max() ||
                id < 1 || id > max_id || used[id - 1]) {
                throw std::runtime_error("Invalid or repeated CAN-FD slot on " + interfaces[bus] +
                                         " for " + types[bus] + " motor ID " + std::to_string(raw_id));
            }
            used[id - 1] = true;
            canfd_slot_[i] = id - 1;
        }
    }

    motor_sign_ = robot["motor_sign"].as<std::vector<int>>();
    const auto urdf2motor = robot["urdf2motor"].as<std::vector<int>>();
    if (motor_sign_.size() != count || urdf2motor.size() != count) {
        throw std::runtime_error("Expected one motor_sign and urdf2motor index per motor");
    }
    for (int sign : motor_sign_) {
        if (sign != 1 && sign != -1) throw std::runtime_error("motor_sign must be 1 or -1");
    }
    motor2urdf_.assign(count, -1);
    for (size_t joint = 0; joint < count; ++joint) {
        const size_t motor = urdf2motor[joint];
        if (motor >= count || motor2urdf_[motor] != -1) {
            throw std::runtime_error("urdf2motor must be a permutation of the motor indices");
        }
        motor2urdf_[motor] = static_cast<int>(joint);
    }
    if (robot["close_chain_motor_idx"]) {
        close_chain_motor_idx_ = robot["close_chain_motor_idx"].as<std::vector<int>>();
    }
    const auto& ankles = close_chain_motor_idx_;
    if (!ankles.empty() && ankles.size() != 4) throw std::runtime_error("Expected four closed-chain motor indices");
    for (int motor : ankles) {
        if (static_cast<size_t>(motor) >= count || std::count(ankles.begin(), ankles.end(), motor) != 1) {
            throw std::runtime_error("Invalid or repeated closed-chain motor index");
        }
        close_chain_joint_idx_.push_back(motor2urdf_[motor]);
    }
    if (robot["type"]) ankle_decouple_ = Decouple::create(robot["type"].as<std::string>());
    if (robot["extrinsic_R"]) {
        const auto rotation = robot["extrinsic_R"].as<std::array<double, 9>>();
        extrinsic_R_mat_ = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(rotation.data()).cast<float>();
        extrinsic_q_inv_ = Eigen::Quaternionf(extrinsic_R_mat_).inverse();
    }

    if (const auto imu = config["imu"]) {
        const int id = imu["imu_id"] ? imu["imu_id"].as<int>() : 0;
        const int baudrate = imu["baudrate"] ? imu["baudrate"].as<int>() : 0;
        imu_ = IMUDriver::create_imu(id, imu["imu_interface_type"].as<std::string>(),
                                     imu["imu_interface"].as<std::string>(), imu["imu_type"].as<std::string>(), baudrate);
    }
    motors_.reserve(count);
    for (size_t bus = 0; bus < buses; ++bus) {
        for (size_t i = motor_bus_offsets_[bus]; i < motor_bus_offsets_[bus + 1]; ++i) {
            motors_.push_back(MotorDriver::create_motor(motor_id_[i], interface_types[bus], interfaces[bus],
                                                        types[bus], models[i], master_offset, offsets[i]));
        }
    }
    thread_pool_ = std::make_unique<ThreadPool>(buses, 46);
    joint_q_.resize(count);
    joint_vel_.resize(count);
    joint_tau_.resize(count);
    motor_pos_target_.resize(count);
    motor_vel_target_.resize(count);
    motor_kp_target_.resize(count);
    motor_kd_target_.resize(count);
    motor_tau_target_.resize(count);
    joint_turn_.resize(count);
}

RobotInterface::~RobotInterface() {
    if (!is_init_.load()) return;
    try {
        deinit_motors();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Motor shutdown error: %s\n", e.what());
    } catch (...) {
        std::fprintf(stderr, "Unknown motor shutdown error\n");
    }
}

void RobotInterface::forward_close_chain() {
    Eigen::Vector2d q, vel, tau;
    for (size_t pair = 0; pair < 2; ++pair) {
        const bool left = (pair == 0);
        int idx1 = close_chain_joint_idx_[pair * 2];
        int idx2 = close_chain_joint_idx_[pair * 2 + 1];
        q << joint_q_[idx1], joint_q_[idx2];
        vel << joint_vel_[idx1], joint_vel_[idx2];
        tau << joint_tau_[idx1], joint_tau_[idx2];
        ankle_decouple_->get_forwardQVT(q, vel, tau, left);
        joint_q_[idx1]   = q[0];
        joint_q_[idx2]   = q[1];
        joint_vel_[idx1] = vel[0];
        joint_vel_[idx2] = vel[1];
        joint_tau_[idx1] = tau[0];
        joint_tau_[idx2] = tau[1];
    }
}

// Caller holds joint_mutex_. Closed-chain control also needs the raw motor values.
void RobotInterface::read_motor_feedback_locked() {
    {
        std::lock_guard<std::mutex> lock(motors_mutex_);
        for (size_t i = 0; i < motors_.size(); ++i) {
            const auto& motor = motors_[i];
            const auto joint = motor2urdf_[i];
            const float sign = static_cast<float>(motor_sign_[i]);
            joint_q_[joint] = motor->get_motor_pos() * sign - joint_turn_[i];
            joint_vel_[joint] = motor->get_motor_spd() * sign;
            joint_tau_[joint] = motor->get_motor_current() * sign;
        }
    }
    check_motor_feedback(offline_threshold_cycles_, false);
}

void RobotInterface::read_joints() {
    if (!is_init_.load()) {
        throw Error(Error::INVALID_STATE, "Motors are not initialized");
    }
    std::lock_guard<std::mutex> lock(joint_mutex_);
    read_motor_feedback_locked();
    if (!close_chain_joint_idx_.empty() && ankle_decouple_) {
        forward_close_chain();
    }
}

void RobotInterface::sample_imu(ImuState& out) {
    if (!imu_) {
        throw std::runtime_error("IMU is not initialized");
    }

    std::unique_lock<std::mutex> lock(imu_mutex_);
    const auto raw_quat = imu_->get_quat();          // w, x, y, z
    const auto raw_ang_vel = imu_->get_ang_vel();  // in IMU frame
    Eigen::Quaternionf q_body =
        Eigen::Quaternionf(raw_quat[0], raw_quat[1], raw_quat[2], raw_quat[3]) * extrinsic_q_inv_;
    q_body.normalize();
    Eigen::Map<const Eigen::Vector3f> omega_imu(raw_ang_vel.data());
    const Eigen::Vector3f omega_body = extrinsic_R_mat_ * omega_imu;

    out.quat = {q_body.w(), q_body.x(), q_body.y(), q_body.z()};
    out.ang_vel = {omega_body.x(), omega_body.y(), omega_body.z()};
}

static void validate_gains(const std::vector<float>& kp, const std::vector<float>& kd, size_t count) {
    if (kp.size() != count || kd.size() != count ||
        !std::all_of(kp.begin(), kp.end(), [](float x) { return std::isfinite(x) && x > 0; }) ||
        !std::all_of(kd.begin(), kd.end(), [](float x) { return std::isfinite(x) && x >= 0; })) {
        throw std::invalid_argument("Supply one finite positive kp and non-negative kd per joint");
    }
}

void RobotInterface::apply_action(const std::vector<float>& p,
                                  const std::vector<float>& v,
                                  const std::vector<float>& kp,
                                  const std::vector<float>& kd,
                                  const std::vector<float>& tau) {
    std::unique_lock<std::mutex> command_lock(command_mutex_);
    if (!is_init_.load()) return;
    const auto valid = [count = motors_.size()](const std::vector<float>& values) {
        return values.size() == count &&
               std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); });
    };
    if (!valid(p) || (!v.empty() && !valid(v)) || (!tau.empty() && !valid(tau))) {
        throw std::invalid_argument("Supply one finite value per joint for p, v and tau; v and tau may be empty");
    }
    validate_gains(kp, kd, motors_.size());
    const bool use_close_chain_position = !close_chain_joint_idx_.empty() && ankle_decouple_;
    std::array<float, 4> ankle_target{};
    control_started_ = true;

    {
        std::lock_guard<std::mutex> lock(joint_mutex_);
        read_motor_feedback_locked();

        if (use_close_chain_position) {
            std::array<double, 4> motor_pos{}, motor_vel{};
            for (size_t i = 0; i < motor_pos.size(); ++i) {
                const int joint_idx = close_chain_joint_idx_[i];
                motor_pos[i] = joint_q_[joint_idx];
                motor_vel[i] = joint_vel_[joint_idx];
            }

            forward_close_chain();

            Eigen::Vector2d q, vel, tau_cc;
            for (size_t pair = 0; pair < 2; ++pair) {
                const bool left = (pair == 0);
                const size_t off = pair * 2;
                for (size_t j = 0; j < 2; ++j) {
                    const int joint = close_chain_joint_idx_[off + j];
                    q[j] = joint_q_[joint];
                    vel[j] = joint_vel_[joint];
                    const double target_vel = v.empty() ? 0.0 : v[joint];
                    const double feedforward = tau.empty() ? 0.0 : tau[joint];
                    tau_cc[j] = kp[joint] * (p[joint] - q[j]) + kd[joint] * (target_vel - vel[j]) + feedforward;
                }
                ankle_decouple_->get_decoupleQVT(q, vel, tau_cc, left);
                for (size_t j = 0; j < 2; ++j) {
                    const size_t i = off + j;
                    const int joint = close_chain_joint_idx_[i];
                    ankle_target[i] = static_cast<float>(motor_pos[i] + (tau_cc[j] + kd[joint] * motor_vel[i]) / kp[joint]);
                }
            }
        }
    }

    {
        std::unique_lock<std::mutex> lock(motors_mutex_);
        for (size_t i = 0; i < motor_pos_target_.size(); i++){
            const size_t ji = motor2urdf_[i];
            motor_pos_target_[i] = p[ji];
            motor_vel_target_[i] = v.empty() ? 0.0f : v[ji];
            motor_kp_target_[i]  = kp[ji];
            motor_kd_target_[i]  = kd[ji];
            motor_tau_target_[i] = tau.empty() ? 0.0f : tau[ji];
        }
        if (use_close_chain_position) {
            for (size_t ankle_idx = 0; ankle_idx < ankle_target.size(); ++ankle_idx) {
                const size_t motor_idx = close_chain_motor_idx_[ankle_idx];
                motor_pos_target_[motor_idx] = ankle_target[ankle_idx];
                motor_vel_target_[motor_idx] = 0.0f;
                motor_tau_target_[motor_idx] = 0.0f;
            }
        }
    }

    motors_mit_cmd();
}

void RobotInterface::reset_joints(std::vector<double> joint_default_angle,
                                  const std::vector<float>& kp, const std::vector<float>& kd) {
    std::unique_lock<std::mutex> reset_lock(reset_mutex_, std::try_to_lock);
    if (!reset_lock.owns_lock()) {
        throw std::runtime_error("Joint reset is already in progress");
    }
    ready_state_.store(ReadyState::None);
    // Allow for the optional 1 s feedback refresh and the 4 s trajectory.
    const auto deadline = std::chrono::steady_clock::now() + reset_timeout;
    std::unique_lock<std::mutex> command_lock(command_mutex_);
    validate_gains(kp, kd, motors_.size());
    if (joint_default_angle.size() != motors_.size() ||
        !std::all_of(joint_default_angle.begin(), joint_default_angle.end(),
                     [](double value) { return std::abs(value) <= std::numeric_limits<float>::max(); })) {
        throw std::invalid_argument("Reset targets must contain one finite angle per motor");
    }

    constexpr int reset_duration_ms = 4000;
    constexpr int reset_period_ms = 20;
    constexpr int reset_steps = reset_duration_ms / reset_period_ms;
    const auto reset_period = std::chrono::milliseconds(reset_period_ms);

    const auto check_reset = [this, deadline] {
        if (!is_init_.load()) throw std::runtime_error("Joint reset interrupted by deinitialization");
        if (std::chrono::steady_clock::now() >= deadline) {
            throw Error(Error::TIMEOUT, "Joint reset timed out after 8000 ms");
        }
        // The reset trajectory runs at 50 Hz, independently of control_dt.
        check_motor_feedback(100 / reset_period_ms, true);
    };
    if (!control_started_) {
        refresh_joints_impl();
    } else {
        read_joints();
    }
    const std::vector<float> start_joint_q = get_joint_q();
    control_started_ = true;
    auto next_frame = std::chrono::steady_clock::now();
    std::vector<double> joint_target(joint_default_angle.size());

    for (int step = 0; step <= reset_steps; ++step) {
        check_reset();
        const double phase = static_cast<double>(step) / reset_steps;
        const double blend = phase * phase * (3.0 - 2.0 * phase);
        for (size_t i = 0; i < joint_target.size(); ++i) {
            joint_target[i] = start_joint_q[i] +
                              blend * (joint_default_angle[i] - start_joint_q[i]);
        }

        if (!close_chain_joint_idx_.empty() && ankle_decouple_) {
            Eigen::Vector2d q, vel = Eigen::Vector2d::Zero(), tau = Eigen::Vector2d::Zero();
            for (size_t pair = 0; pair < 2; ++pair) {
                const bool left = (pair == 0);
                int idx1 = close_chain_joint_idx_[pair * 2];
                int idx2 = close_chain_joint_idx_[pair * 2 + 1];
                q << joint_target[idx1], joint_target[idx2];
                ankle_decouple_->get_decoupleQVT(q, vel, tau, left);
                joint_target[idx1] = q[0];
                joint_target[idx2] = q[1];
            }
        }

        {
            std::unique_lock<std::mutex> lock(motors_mutex_);
            for (size_t i = 0; i < motor_pos_target_.size(); ++i) {
                const auto joint = motor2urdf_[i];
                motor_pos_target_[i] = static_cast<float>(joint_target[joint]);
                motor_vel_target_[i] = 0.0f;
                motor_kp_target_[i]  = kp[joint] * (1.0f / 2.5f);
                motor_kd_target_[i]  = kd[joint];
                motor_tau_target_[i] = 0.0f;
            }
        }

        motors_mit_cmd();
        if (step < reset_steps) {
            next_frame += reset_period;
            std::this_thread::sleep_until(next_frame);
        }
    }

    {
        std::unique_lock<std::mutex> lock(motors_mutex_);
        for (size_t i = 0; i < motor_kp_target_.size(); i++){
            motor_kp_target_[i] = kp[motor2urdf_[i]];
        }
    }
    check_reset();
    motors_mit_cmd();
    read_joints();
    std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
    check_reset();
    ready_state_.store(ReadyState::Reset);
}

void RobotInterface::sync_joints() {
    std::unique_lock<std::mutex> reset_lock(reset_mutex_, std::try_to_lock);
    if (!reset_lock.owns_lock()) {
        throw Error(Error::INVALID_STATE, "Joint reset is already in progress");
    }
    std::unique_lock<std::mutex> command_lock(command_mutex_);
    if (!control_started_) {
        refresh_joints_impl();
    } else {
        read_joints();
    }
    std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
    if (is_init_.load() && ready_state_.load() == ReadyState::None) {
        ready_state_.store(ReadyState::Synced);
    }
}

void RobotInterface::mark_reset_completed() {
    std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
    if (is_init_.load()) ready_state_.store(ReadyState::Reset);
}

void RobotInterface::refresh_joints() {
    std::unique_lock<std::mutex> command_lock(command_mutex_, std::try_to_lock);
    if (!command_lock.owns_lock() || control_started_) {
        throw Error(Error::INVALID_STATE, "Motor refresh is only allowed before control starts");
    }
    refresh_joints_impl();
    std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
    if (is_init_.load() && ready_state_.load() == ReadyState::None) {
        ready_state_.store(ReadyState::Synced);
    }
}

void RobotInterface::refresh_joints_impl() {
    if (!is_init_.load()) {
        throw Error(Error::INVALID_STATE, "Motors are not initialized");
    }
    exec_motors_parallel([this](std::shared_ptr<MotorDriver>& motor, int) {
        // RP refresh can enable a motor, so cancellation must also gate refresh sends.
        if (is_init_.load()) {
            motor->refresh_motor_status();
        }
    });
    for (int step = 0; step < 50; ++step) {
        if (!is_init_.load()) {
            throw std::runtime_error("Motor refresh interrupted by deinitialization");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    {
        std::unique_lock<std::mutex> motor_lock(motors_mutex_);
        for (size_t idx = 0; idx < motors_.size(); ++idx) {
            const float sign = static_cast<float>(motor_sign_[idx]);
            const float position = motors_[idx]->get_motor_pos() * sign;
            joint_turn_[idx] = position - wrap_joint(position);
        }
    }
    read_joints();
}

void RobotInterface::set_zeros() {
    std::unique_lock<std::mutex> command_lock(command_mutex_);
    if (!is_init_.load()) {
        throw Error(Error::INVALID_STATE, "Motors are not initialized");
    }
    exec_motors_parallel([](std::shared_ptr<MotorDriver>& motor, int) {
        motor->set_motor_zero();
    });
}

void RobotInterface::clear_errors() {
    std::unique_lock<std::mutex> command_lock(command_mutex_);
    exec_motors_parallel([](std::shared_ptr<MotorDriver>& motor, int) {
        motor->clear_motor_error();
    });
}

void RobotInterface::init_motors() {
    std::unique_lock<std::mutex> reset_lock(reset_mutex_);
    std::unique_lock<std::mutex> command_lock(command_mutex_);
    std::unique_lock<std::mutex> lifecycle_lock(lifecycle_mutex_);
    if (is_init_.load()) {
        throw Error(Error::INVALID_STATE, "Motors are already initialized");
    }
    ready_state_.store(ReadyState::None);
    try {
        exec_motors_parallel([](std::shared_ptr<MotorDriver>& motor, int) {
            const auto error = motor->init_motor();
            if (error) throw std::runtime_error("Motor init error_id=" + std::to_string(error));
        });
        // Each current driver sends at least three commands, ending with a
        // refresh. Allow delayed replies and a send racing with a reply.
        constexpr int init_threshold = 3;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
        while (std::chrono::steady_clock::now() < deadline &&
               std::any_of(motors_.begin(), motors_.end(), [](const auto& motor) {
                   return motor->get_response_count() >= init_threshold;
               })) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        check_motor_feedback(init_threshold, true);
    } catch (const std::exception& init_error) {
        // A failure on any bus may leave motors already enabled on other buses.
        try {
            disable_all_motors();
        } catch (const Error& cleanup_error) {
            auto joints = cleanup_error.joints;
            const auto* motor = dynamic_cast<const Error*>(&init_error);
            if (motor) {
                for (const auto& joint : motor->joints) {
                    if (std::find(joints.begin(), joints.end(), joint) == joints.end()) joints.push_back(joint);
                }
            }
            const auto message = std::string(init_error.what()) + "; rollback: " + cleanup_error.what();
            throw Error(motor ? motor->code : cleanup_error.code, message, std::move(joints));
        }
        throw;
    }
    control_started_ = false;
    is_init_.store(true);
}

void RobotInterface::deinit_motors() {
    std::unique_lock<std::mutex> lifecycle_lock(lifecycle_mutex_);
    if (!is_init_.exchange(false)) {
        throw Error(Error::INVALID_STATE, "Motors are already deinitialized");
    }
    ready_state_.store(ReadyState::None);
    disable_all_motors();
}

void RobotInterface::disable_all_motors() {
    // A failure must not prevent subsequent motors on the same bus from stopping.
    std::vector<std::string> errors(motors_.size());
    exec_motors_parallel([&errors](std::shared_ptr<MotorDriver>& motor, int idx) {
        try {
            motor->deinit_motor();
        } catch (const std::exception& e) {
            errors[idx] = e.what();
        } catch (...) {
            errors[idx] = "Unknown driver error";
        }
    });
    std::vector<std::string> joints;
    std::string details;
    for (size_t i = 0; i < errors.size(); ++i) {
        if (errors[i].empty()) continue;
        joints.push_back(joint_name(i));
        details += " " + motor_label(i) + ": " + errors[i];
    }
    if (!joints.empty()) throw Error(Error::MOTOR_FAULT, "Failed to disable motors:" + details, std::move(joints));
}

void RobotInterface::motors_mit_cmd() {
    std::unique_lock<std::mutex> lock(motors_mutex_);
    if (!is_init_.load()) {
        return;
    }
    for (size_t bus = 0; bus + 1 < motor_bus_offsets_.size(); ++bus) {
        const size_t start_count = motor_bus_offsets_[bus];
        const size_t end_count = motor_bus_offsets_[bus + 1];
        if (canfd_slot_[start_count] >= 0) {
            float pos[8] = {}, vel[8] = {}, kp[8] = {}, kd[8] = {}, tau[8] = {};
            for (size_t idx = start_count; idx < end_count; ++idx) {
                const int slot = canfd_slot_[idx];
                const float sign = static_cast<float>(motor_sign_[idx]);
                pos[slot] = (motor_pos_target_[idx] + joint_turn_[idx]) * sign;
                vel[slot] = motor_vel_target_[idx] * sign;
                kp[slot]  = motor_kp_target_[idx];
                kd[slot]  = motor_kd_target_[idx];
                tau[slot] = motor_tau_target_[idx] * sign;
            }
            motors_[start_count]->motor_mit_cmd(pos, vel, kp, kd, tau);
        } else {
            for (size_t idx = start_count; idx < end_count; ++idx) {
                const float sign = static_cast<float>(motor_sign_[idx]);
                const float motor_target = (motor_pos_target_[idx] + joint_turn_[idx]) * sign;
                motors_[idx]->motor_mit_cmd(motor_target,
                                             motor_vel_target_[idx] * sign,
                                             motor_kp_target_[idx],
                                             motor_kd_target_[idx],
                                             motor_tau_target_[idx] * sign);
            }
        }
    }
}

std::string RobotInterface::joint_name(size_t idx) const {
    return "joint_" + std::to_string(motor2urdf_[idx] + 1);
}

std::string RobotInterface::motor_label(size_t idx) const {
    return joint_name(idx) + " " + motors_[idx]->get_can_name() + "/id=" + std::to_string(motor_id_[idx]);
}

void RobotInterface::check_motor_feedback(int offline_threshold, bool check_faults) const {
    // Do not allocate or format diagnostics on a healthy control cycle.
    std::string details;
    std::vector<std::string> joints;
    bool offline = false;
    for (size_t idx = 0; idx < motors_.size(); ++idx) {
        const int count = offline_threshold > 0 ? motors_[idx]->get_response_count() : 0;
        const int error = check_faults ? motors_[idx]->get_error_id() : 0;
        const bool missing = offline_threshold > 0 && count >= offline_threshold;
        if (!missing && !error) continue;
        joints.push_back(joint_name(idx));
        if (!details.empty()) details += ", ";
        details += motor_label(idx);
        if (missing) {
            offline = true;
            details += " (count=" + std::to_string(count) + ")";
        }
        if (error) details += " (error_id=" + std::to_string(error) + ")";
    }
    if (offline) throw Error(Error::MOTOR_OFFLINE, "Motors offline: " + details, std::move(joints));
    if (!joints.empty()) throw Error(Error::MOTOR_FAULT, "Motor fault: " + details, std::move(joints));
}

void RobotInterface::check_motor_faults() const {
    // Only inspect the last error bytes; idle motors need not produce periodic feedback.
    check_motor_feedback(0, true);
}
