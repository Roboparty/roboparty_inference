// SPDX-License-Identifier: GPL-3.0
// Copyright (C) 2025-2026 Luo1imasi

#pragma once


#include <cstddef>
#include <string>
#include <vector>

class MotionLoader {
public:
    explicit MotionLoader(const std::string& motion_file);

    const std::string& get_name() const { return name_; }
    float get_fps() const { return fps_; }
    size_t get_num_frames() const { return joint_pos_.size(); }
    size_t get_num_joints() const { return num_joints_; }

    const std::vector<float>& get_pos(size_t frame) const { return joint_pos_.at(frame); }
    const std::vector<float>& get_vel(size_t frame) const { return joint_vel_.at(frame); }

private:
    std::string name_;
    float fps_ = 0.0f;
    size_t num_joints_ = 0;
    std::vector<std::vector<float>> joint_pos_;
    std::vector<std::vector<float>> joint_vel_;
};
