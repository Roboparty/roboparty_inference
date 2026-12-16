// SPDX-License-Identifier: GPL-3.0
// Copyright (C) 2025-2026 Luo1imasi

#pragma once

#include <Eigen/Geometry>

#include <cstddef>
#include <string>
#include <vector>

// Root pose and joint positions of one motion frame, joints in policy action order.
struct MotionPose {
    Eigen::Vector3f root_pos = Eigen::Vector3f::Zero();
    Eigen::Quaternionf root_quat = Eigen::Quaternionf::Identity();
    std::vector<float> joint_pos;
};

MotionPose interpolate_pose(const MotionPose& from, const MotionPose& to, float t);

// Joint states need velocities. Pose references need a root pose instead.
class MotionLoader {
public:
    enum class Format { JointState, Reference, PoseWindow };
    explicit MotionLoader(const std::string& motion_file, Format format);

    const std::string& get_name() const { return name_; }
    float get_fps() const { return fps_; }
    size_t get_num_frames() const { return poses_.size(); }
    size_t get_num_joints() const { return num_joints_; }

    const MotionPose& pose(size_t frame) const { return poses_[frame]; }
    const std::vector<float>& get_vel(size_t frame) const { return joint_vel_.at(frame); }
    // Pose at a time in seconds, interpolated between frames and held outside the motion.
    MotionPose get_pose(float time) const;

private:
    std::string name_;
    float fps_ = 0.0f;
    size_t num_joints_ = 0;
    std::vector<MotionPose> poses_;
    std::vector<std::vector<float>> joint_vel_;
};
