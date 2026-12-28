// SPDX-License-Identifier: GPL-3.0
// Copyright (C) 2025-2026 Luo1imasi

#pragma once

#include "motion_loader.hpp"
#include "playback.hpp"

#include <chrono>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

// Joint positions and root poses, in the motion world frame. An idle player holds frame zero.
void write_pose_window(const MotionLoader& motion, size_t frame, std::vector<float>& out, bool playing);
Eigen::Quaternionf reference_yaw_offset(const Eigen::Quaternionf& target, const Eigen::Quaternionf& source);

// One topic feeds all policies. Each generator applies its own timeout.
struct LiveReference {
    mutable std::mutex mutex;
    MotionPose pose;
    std::optional<std::chrono::steady_clock::time_point> stamp;
};

// Builds a reference window from the stand pose, the live reference or the active motion.
// Source switches blend from the latest pose, aligned to its XY and yaw.
class ReferenceGenerator {
public:
    ReferenceGenerator(std::vector<int> reference_steps, float policy_dt, float stand_height,
                       std::vector<float> stand_joint_pos, int transition_steps, double live_timeout);

    void reset() { history_.clear(); }
    // On the next step the reference turns to the robot's yaw, keeping its progress.
    void realign() { realign_ = true; }
    // The current frame trails the playback clock by the blend and the window lookahead.
    float motion_delay() const { return transition_steps_ * policy_dt_ + future_steps_ * policy_dt_; }
    // robot_quat is the measured wxyz orientation. Returns the new source's name when it changed.
    std::string step(const std::vector<float>& robot_quat, const Playback& playback,
                     const LiveReference& live, std::vector<float>& window);

private:
    enum class Source { Stand, Live, Motion };
    void switch_source(Source source, const MotionPose& input, const Eigen::Quaternionf& robot);

    std::vector<int> reference_steps_;
    size_t past_steps_ = 0;
    int future_steps_ = 0;
    float policy_dt_;
    int transition_steps_;
    std::chrono::duration<double> live_timeout_;
    bool realign_ = false;
    std::deque<MotionPose> history_;
    Source source_ = Source::Stand;
    std::uint64_t motion_generation_ = 0;
    int transition_step_ = 0;
    MotionPose stand_pose_, transition_start_;
    Eigen::Quaternionf alignment_yaw_ = Eigen::Quaternionf::Identity();
    Eigen::Vector3f alignment_offset_ = Eigen::Vector3f::Zero();
};
