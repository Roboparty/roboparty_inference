// SPDX-License-Identifier: GPL-3.0
// Copyright (C) 2025-2026 Luo1imasi

#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <Eigen/Geometry>
#include "utils/close_chain_mapping.hpp"
#include "utils/thread_pool.hpp"
#include "motor_driver.hpp"
#include "imu_driver.hpp"

class RobotInterface {
   public:
    // Hardware errors also reach the Python SDK, so keep this independent of ROS.
    struct Error : std::runtime_error {
        static constexpr uint16_t INVALID_STATE = 1, TIMEOUT = 6, MOTOR_OFFLINE = 10, MOTOR_FAULT = 11;
        Error(uint16_t code, const std::string& message, std::vector<std::string> joints = {})
            : std::runtime_error(message), code(code), joints(std::move(joints)) {}
        uint16_t code;
        std::vector<std::string> joints;  // One-based URDF names, as in /joint_states.
    };
    static constexpr auto reset_timeout = std::chrono::seconds(8);
    enum class ReadyState { None, Synced, Reset };

    RobotInterface(const std::string& config_file, double control_dt = 0.001);
    ~RobotInterface();

    void apply_action(const std::vector<float>& p,
                      const std::vector<float>& v,
                      const std::vector<float>& kp,
                      const std::vector<float>& kd,
                      const std::vector<float>& tau = {});
    void init_motors();
    void deinit_motors();
    void reset_joints(std::vector<double> joint_default_angle,
                      const std::vector<float>& kp, const std::vector<float>& kd);
    // Refresh feedback without moving the joints. Used by policies that can start in place.
    void sync_joints();
    void mark_reset_completed();
    void set_zeros();
    void clear_errors();
    void check_motor_faults() const;
    struct JointState {
        std::vector<float> position, velocity, effort;
    };
    struct ImuState {
        std::vector<float> quat{0.f, 0.f, 0.f, 0.f};
        std::vector<float> ang_vel{0.f, 0.f, 0.f};
    };
    void read_joints();
    size_t joint_count() const { return joint_q_.size(); }
    void copy_joints(JointState& out) {
        std::lock_guard<std::mutex> lock(joint_mutex_);
        out.position = joint_q_;
        out.velocity = joint_vel_;
        out.effort = joint_tau_;
    }
    void sample_imu(ImuState& out);
    void read_imu() { sample_imu(imu_state_); }
    void refresh_joints();
    std::vector<float> get_joint_q() {
        if (!is_init_.load()) {
            throw Error(Error::INVALID_STATE, "Motors are not initialized");
        }
        std::unique_lock<std::mutex> lock(joint_mutex_);
        return joint_q_;
    }
    std::vector<float> get_joint_vel() {
        if (!is_init_.load()) {
            throw Error(Error::INVALID_STATE, "Motors are not initialized");
        }
        std::unique_lock<std::mutex> lock(joint_mutex_);
        return joint_vel_;
    }
    std::vector<float> get_joint_tau() {
        if (!is_init_.load()) {
            throw Error(Error::INVALID_STATE, "Motors are not initialized");
        }
        std::unique_lock<std::mutex> lock(joint_mutex_);
        return joint_tau_;
    }
    std::vector<float> get_quat() {
        if (!imu_) {
            throw std::runtime_error("IMU is not initialized");
        }
        std::unique_lock<std::mutex> lock(imu_mutex_);
        return imu_state_.quat;
    }
    std::vector<float> get_ang_vel() {
        if (!imu_) {
            throw std::runtime_error("IMU is not initialized");
        }
        std::unique_lock<std::mutex> lock(imu_mutex_);
        return imu_state_.ang_vel;
    }

    std::atomic<bool> is_init_{false};
    std::atomic<ReadyState> ready_state_{ReadyState::None};

   private:
    std::vector<int> motor_id_, motor_sign_, close_chain_motor_idx_;
    std::vector<int> canfd_slot_;  // Per motor, -1 for buses using individual commands.
    // A motor is offline only after 100 ms without a feedback frame.
    int offline_threshold_cycles_ = 100;
    std::shared_ptr<IMUDriver> imu_;
    std::shared_ptr<Decouple> ankle_decouple_;
    Eigen::Matrix3f extrinsic_R_mat_ = Eigen::Matrix3f::Identity();
    Eigen::Quaternionf extrinsic_q_inv_ = Eigen::Quaternionf::Identity();
    ImuState imu_state_;
    std::vector<std::shared_ptr<MotorDriver>> motors_;
    std::unique_ptr<ThreadPool> thread_pool_;
    std::vector<size_t> motor_bus_offsets_;

    std::mutex reset_mutex_, lifecycle_mutex_, command_mutex_, motors_mutex_, joint_mutex_, imu_mutex_;
    std::vector<float> joint_q_, joint_vel_, joint_tau_;
    std::vector<float> motor_pos_target_, motor_vel_target_, motor_kp_target_, motor_kd_target_, motor_tau_target_;
    // Protected by command_mutex_; refresh may send a zero MIT command.
    bool control_started_ = false;
    std::vector<int> close_chain_joint_idx_, motor2urdf_;
    // Protected by motors_mutex_. Feedback is multi-turn after power-on init into [-pi, pi),
    // so the 2*pi turn per motor is resolved once by refresh_joints_impl() after each enable.
    std::vector<float> joint_turn_;

    void refresh_joints_impl();

    template <typename F>
    void exec_motors_parallel(F&& cmd_func) {
        std::unique_lock<std::mutex> lock(motors_mutex_);
        thread_pool_->run_parallel(motor_bus_offsets_.size() - 1,
            [this, &cmd_func](size_t bus) {
                for (size_t idx = motor_bus_offsets_[bus];
                     idx < motor_bus_offsets_[bus + 1]; ++idx) {
                    try {
                        cmd_func(motors_[idx], static_cast<int>(idx));
                    } catch (const std::exception& error) {
                        throw Error(Error::MOTOR_FAULT, motor_label(idx) + ": " + error.what(), {joint_name(idx)});
                    } catch (...) {
                        throw Error(Error::MOTOR_FAULT, motor_label(idx) + ": unknown driver error", {joint_name(idx)});
                    }
                }
            });
    }
    void read_motor_feedback_locked();
    std::string joint_name(size_t idx) const;
    std::string motor_label(size_t idx) const;
    void check_motor_feedback(int offline_threshold, bool check_faults) const;
    void disable_all_motors();
    void motors_mit_cmd();
    void forward_close_chain();
};
