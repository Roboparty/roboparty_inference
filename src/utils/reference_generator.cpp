// SPDX-License-Identifier: GPL-3.0
// Copyright (C) 2025-2026 Luo1imasi

#include "reference_generator.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace {
Eigen::Quaternionf yaw_to_quat(float yaw) {
    return Eigen::Quaternionf(Eigen::AngleAxisf(yaw, Eigen::Vector3f::UnitZ()));
}

float quat_to_yaw(const Eigen::Quaternionf& quat) {
    const Eigen::Quaternionf q = quat.normalized();
    // Keep only the twist around world Z. Euler yaw flips when pitch crosses 90
    // degrees, while the Z twist remains stable during a deep bend.
    if (!q.coeffs().allFinite()) return 0.0f;
    const float twist_norm = std::hypot(q.w(), q.z());
    if (!(twist_norm > 1.0e-6f)) return 0.0f;
    return 2.0f * std::atan2(q.z(), q.w());
}
}  // namespace

Eigen::Quaternionf reference_yaw_offset(const Eigen::Quaternionf& reference, const Eigen::Quaternionf& robot) {
    const auto heading = [](const Eigen::Quaternionf& q) {
        Eigen::Vector3f axis = q * Eigen::Vector3f::UnitX();
        if (axis.head<2>().norm() <= 0.1f) {
            axis = (axis.z() < 0.0f ? 1.0f : -1.0f) * (q * Eigen::Vector3f::UnitZ());
        }
        return yaw_to_quat(std::atan2(axis.y(), axis.x()));
    };
    return heading(reference) * heading(robot).conjugate();
}

void write_pose_window(const MotionLoader& motion, size_t frame, std::vector<float>& out, bool playing) {
    // All joint frames first, then world xyz + wxyz. The two endpoints support central differences.
    const size_t joints = motion.get_num_joints();
    const size_t frames = out.size() / (joints + 7);
    float* root = out.data() + frames * joints;
    for (size_t i = 0; i < frames; ++i, root += 7) {
        const auto& pose = motion.pose(playing ? std::min(frame + i, motion.get_num_frames() - 1) : 0);
        std::copy(pose.joint_pos.begin(), pose.joint_pos.end(), out.begin() + i * joints);
        std::copy_n(pose.root_pos.data(), 3, root);
        root[3] = pose.root_quat.w();
        std::copy_n(pose.root_quat.vec().data(), 3, root + 4);
    }
}

ReferenceGenerator::ReferenceGenerator(std::vector<int> reference_steps, float policy_dt, float stand_height,
                                       std::vector<float> stand_joint_pos, int transition_steps, double live_timeout)
    : reference_steps_(std::move(reference_steps)), policy_dt_(policy_dt), stand_height_(stand_height),
      stand_joint_pos_(std::move(stand_joint_pos)), transition_steps_(transition_steps),
      live_timeout_(live_timeout) {
    const auto [first, last] = std::minmax_element(reference_steps_.begin(), reference_steps_.end());
    past_steps_ = static_cast<size_t>(std::max(0, -*first));
    history_size_ = past_steps_ + static_cast<size_t>(std::max(0, *last)) + 1;
}

std::string ReferenceGenerator::step(const std::vector<float>& robot_quat, const Playback& playback,
                                     const LiveReference& live, std::vector<float>& window) {
    const float robot_yaw = quat_to_yaw(Eigen::Quaternionf(robot_quat[0], robot_quat[1], robot_quat[2], robot_quat[3]));
    if (std::exchange(realign_, false) && !history_.empty()) {
        // Turning everything rigidly keeps the window positions and changes only the rotations.
        const MotionPose& current = history_[past_steps_];
        const Eigen::Quaternionf turn = yaw_to_quat(robot_yaw - quat_to_yaw(current.root_quat));
        const Eigen::Vector3f pivot(current.root_pos.x(), current.root_pos.y(), 0.0f);
        const auto rotate = [&](MotionPose& pose) {
            pose.root_pos = turn * (pose.root_pos - pivot) + pivot;
            pose.root_quat = (turn * pose.root_quat).normalized();
        };
        std::for_each(history_.begin(), history_.end(), rotate);
        rotate(stand_pose_);
        rotate(transition_start_);
        alignment_yaw_ = turn * alignment_yaw_;
        alignment_offset_ = turn * (alignment_offset_ - pivot) + pivot;
    }
    if (history_.empty()) {
        stand_pose_ = make_stand_pose(Eigen::Vector3f::Zero(), robot_yaw);
        history_.assign(history_size_, stand_pose_);
        source_ = Source::Stand;
        transition_step_ = transition_steps_;
    }
    MotionPose pose;
    const Playback::Entry* active = playback.active();
    const MotionLoader* motion = active ? active->motion.get() : nullptr;
    Source source = Source::Stand;
    if (motion) {
        // Sampling one transition behind the playback clock holds the first frame while blending in.
        pose = motion->get_pose(playback.time() - transition_steps_ * policy_dt_);
        source = Source::Motion;
    } else if (active && active->live) {
        std::lock_guard<std::mutex> lock(live.mutex);
        if (live.stamp && std::chrono::steady_clock::now() - *live.stamp < live_timeout_) {
            pose = live.pose;
            source = Source::Live;
        }
    }
    std::string switched;
    if (source != source_ || (source == Source::Motion && motion_generation_ != playback.generation())) {
        switch_source(source, pose, robot_yaw);
        motion_generation_ = playback.generation();
        switched = source == Source::Motion ? "motion " + motion->get_name() : source == Source::Live ? "live" : "stand";
    }
    if (source == Source::Stand) {
        pose = stand_pose_;
    } else {
        pose.root_pos = alignment_yaw_ * pose.root_pos + alignment_offset_;
        pose.root_quat = (alignment_yaw_ * pose.root_quat).normalized();
    }
    if (transition_step_ < transition_steps_) {
        ++transition_step_;
        pose = interpolate_pose(transition_start_, pose, static_cast<float>(transition_step_) / transition_steps_);
    }
    history_.pop_front();
    history_.push_back(std::move(pose));

    // [root positions in the current root's yaw frame, row-major root rotations, joint positions].
    const size_t steps = reference_steps_.size();
    const size_t joints = stand_joint_pos_.size();
    const MotionPose& current = history_[past_steps_];
    const Eigen::Vector3f origin(current.root_pos.x(), current.root_pos.y(), 0.0f);
    const Eigen::Matrix3f to_local = yaw_to_quat(quat_to_yaw(current.root_quat)).toRotationMatrix().transpose();
    window.resize(steps * (12 + joints));
    for (size_t k = 0; k < steps; ++k) {
        const MotionPose& frame = history_[past_steps_ + reference_steps_[k]];
        Eigen::Map<Eigen::Vector3f>(window.data() + 3 * k) = to_local * (frame.root_pos - origin);
        Eigen::Map<Eigen::Matrix<float, 3, 3, Eigen::RowMajor>>(window.data() + 3 * steps + 9 * k) =
            frame.root_quat.toRotationMatrix();
        std::copy(frame.joint_pos.begin(), frame.joint_pos.end(), window.begin() + 12 * steps + joints * k);
    }
    return switched;
}

MotionPose ReferenceGenerator::make_stand_pose(const Eigen::Vector3f& pos, float yaw) const {
    return {Eigen::Vector3f(pos.x(), pos.y(), stand_height_), yaw_to_quat(yaw), stand_joint_pos_};
}

void ReferenceGenerator::switch_source(Source source, const MotionPose& input, float robot_yaw) {
    source_ = source;
    transition_start_ = history_.back();
    transition_step_ = 0;
    const MotionPose& start = transition_start_;
    if (source == Source::Stand) {
        stand_pose_ = make_stand_pose(start.root_pos, robot_yaw);
        return;
    }
    // Align the input's XY and yaw with the latest pose; keep its height.
    alignment_yaw_ = yaw_to_quat(quat_to_yaw(start.root_quat) - quat_to_yaw(input.root_quat));
    alignment_offset_ = start.root_pos - alignment_yaw_ * input.root_pos;
    alignment_offset_.z() = 0.0f;
}
