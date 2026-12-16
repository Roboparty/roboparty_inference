// SPDX-License-Identifier: GPL-3.0
// Copyright (C) 2025-2026 Luo1imasi

#include "motion_loader.hpp"
#include "npz_loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <stdexcept>

namespace {
// Read [T,D] or just body 0 of [T,B,D] in frame order, without copying the other bodies.
std::vector<float> read_frames(const NpzArray& array, const std::string& name) {
    const bool wide = array.dtype == "f8";
    if (!wide && array.dtype != "f4") throw std::runtime_error(name + " must be float32 or float64");
    const size_t frames = array.shape.front(), width = array.shape.back();
    const size_t bodies = array.shape.size() == 3 ? array.shape[1] : 1;
    std::vector<float> values(frames * width);
    for (size_t t = 0; t < frames; ++t) {
        for (size_t j = 0; j < width; ++j) {
            const size_t i = array.fortran_order ? j * frames * bodies + t : t * bodies * width + j;
            const float x = wide ? static_cast<float>(array.data<double>()[i]) : array.data<float>()[i];
            if (!std::isfinite(x)) throw std::runtime_error(name + " must be finite");
            values[t * width + j] = x;
        }
    }
    return values;
}

float read_fps(const NpzArray& array) {
    if (array.num_vals != 1) throw std::runtime_error("fps must be a single value");
    double fps;
    if (array.dtype == "f4") fps = *array.data<float>();
    else if (array.dtype == "f8") fps = *array.data<double>();
    else if (array.dtype == "i4") fps = *array.data<int32_t>();
    else if (array.dtype == "i8") fps = *array.data<int64_t>();
    else if (array.dtype == "u4") fps = *array.data<uint32_t>();
    else if (array.dtype == "u8") fps = *array.data<uint64_t>();
    else throw std::runtime_error("fps must be a 32- or 64-bit integer or float");
    if (!(fps >= 1.0 && fps <= 10000.0)) throw std::runtime_error("fps must be in [1, 10000]");
    return static_cast<float>(fps);
}

void read_root_poses(const NpzArrays& npz, std::vector<MotionPose>& poses, bool from_body) {
    const auto& pos = npz.at(from_body ? "body_pos_w" : "root_pos");
    const auto& quat = npz.at(from_body ? "body_quat_w" : "root_quat");
    const size_t frames = poses.size();
    if (from_body) {
        const size_t bodies = pos.shape.size() == 3 ? pos.shape[1] : 0;
        if (!bodies || pos.shape != std::vector<size_t>{frames, bodies, 3} ||
            quat.shape != std::vector<size_t>{frames, bodies, 4}) {
            throw std::runtime_error("expected body_pos_w [T,B,3] and body_quat_w [T,B,4]");
        }
    } else if (pos.shape != std::vector<size_t>{frames, 3} || quat.shape != std::vector<size_t>{frames, 4}) {
        throw std::runtime_error("expected root_pos [T,3] and root_quat [T,4]");
    }
    const auto positions = read_frames(pos, "root position");
    const auto quaternions = read_frames(quat, "root quaternion");
    for (size_t t = 0; t < frames; ++t) {
        const float* q = quaternions.data() + t * 4;
        auto& pose = poses[t];
        pose.root_pos = Eigen::Map<const Eigen::Vector3f>(positions.data() + t * 3);
        pose.root_quat = Eigen::Quaternionf(q[0], q[1], q[2], q[3]);
        if (pose.root_quat.squaredNorm() < 1e-12f) throw std::runtime_error("zero root quaternion");
        pose.root_quat.normalize();
    }
}
}  // namespace

MotionPose interpolate_pose(const MotionPose& from, const MotionPose& to, float t) {
    MotionPose pose{from.root_pos + t * (to.root_pos - from.root_pos),
                    from.root_quat.slerp(t, to.root_quat).normalized(), from.joint_pos};
    for (size_t i = 0; i < pose.joint_pos.size(); ++i) {
        pose.joint_pos[i] += t * (to.joint_pos[i] - from.joint_pos[i]);
    }
    return pose;
}

MotionLoader::MotionLoader(const std::string& motion_file, Format format)
    : name_(std::filesystem::path(motion_file).stem().string()) {
    try {
        // Load arrays by name: cnpy cannot parse string arrays such as joint_names.
        std::vector<std::string> keys{"fps", "joint_pos"};
        if (format == Format::JointState) keys.push_back("joint_vel");
        else keys.insert(keys.end(), {"root_pos", "root_quat", "body_pos_w", "body_quat_w"});
        const auto npz = load_npz(motion_file, keys);
        if (!npz.count("fps") || !npz.count("joint_pos")) throw std::runtime_error("expected fps and joint_pos");
        fps_ = read_fps(npz.at("fps"));
        const auto& joint_array = npz.at("joint_pos");
        if (joint_array.shape.size() != 2 || joint_array.shape[0] == 0 || joint_array.shape[1] == 0) {
            throw std::runtime_error("joint_pos must be a nonempty [T,J] array");
        }
        const size_t frames = joint_array.shape[0];
        num_joints_ = joint_array.shape[1];
        const auto joint_pos = read_frames(joint_array, "joint_pos");
        poses_.resize(frames);
        for (size_t t = 0; t < frames; ++t) {
            const auto start = joint_pos.begin() + t * num_joints_;
            poses_[t].joint_pos.assign(start, start + num_joints_);
        }
        if (format == Format::JointState) {
            if (!npz.count("joint_vel")) throw std::runtime_error("expected joint_vel");
            const auto& vel = npz.at("joint_vel");
            if (vel.shape != joint_array.shape) throw std::runtime_error("joint_vel must match joint_pos shape");
            const auto values = read_frames(vel, "joint_vel");
            joint_vel_.reserve(frames);
            for (size_t t = 0; t < frames; ++t) {
                const auto start = values.begin() + t * num_joints_;
                joint_vel_.emplace_back(start, start + num_joints_);
            }
        } else {
            const bool root = npz.count("root_pos") && npz.count("root_quat");
            if (!root && !(npz.count("body_pos_w") && npz.count("body_quat_w"))) {
                throw std::runtime_error("expected root_pos/root_quat or body_pos_w/body_quat_w");
            }
            read_root_poses(npz, poses_, !root);
        }

        // Window frames use the exporter's fixed sampling interval.
        constexpr float window_fps = 50.0f;
        if (format == Format::PoseWindow && fps_ != window_fps) {
            const size_t count = static_cast<size_t>((frames - 1) * static_cast<double>(window_fps) / fps_) + 1;
            std::vector<MotionPose> samples;
            samples.reserve(count);
            for (size_t i = 0; i < count; ++i) samples.push_back(get_pose(i * (1.0f / window_fps)));
            poses_ = std::move(samples);
            fps_ = window_fps;
        }
    } catch (const std::exception& e) {
        throw std::runtime_error("Failed to load motion file " + motion_file + ": " + e.what());
    }
}

MotionPose MotionLoader::get_pose(float time) const {
    const float frame = std::clamp(time * fps_, 0.0f, static_cast<float>(poses_.size() - 1));
    const size_t index = static_cast<size_t>(frame);
    return interpolate_pose(poses_[index], poses_[std::min(index + 1, poses_.size() - 1)], frame - index);
}
