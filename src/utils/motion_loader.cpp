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
// Read [T, D] in frame order.
std::vector<float> read_frames(const NpzArray& array, const std::string& name) {
    const bool wide = array.dtype == "f8";
    if (!wide && array.dtype != "f4") throw std::runtime_error(name + " must be float32 or float64");
    const size_t frames = array.shape.front(), width = array.shape.back();
    std::vector<float> values(frames * width);
    for (size_t t = 0; t < frames; ++t) {
        for (size_t j = 0; j < width; ++j) {
            const size_t i = array.fortran_order ? j * frames + t : t * width + j;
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

}  // namespace

MotionLoader::MotionLoader(const std::string& motion_file)
    : name_(std::filesystem::path(motion_file).stem().string()) {
    try {
        // Load arrays by name: cnpy cannot parse string arrays such as joint_names.
        const auto npz = load_npz(motion_file, {"fps", "joint_pos", "joint_vel"});
        if (!npz.count("fps") || !npz.count("joint_pos")) throw std::runtime_error("expected fps and joint_pos");
        fps_ = read_fps(npz.at("fps"));
        const auto& joint_array = npz.at("joint_pos");
        if (joint_array.shape.size() != 2 || joint_array.shape[0] == 0 || joint_array.shape[1] == 0) {
            throw std::runtime_error("joint_pos must be a nonempty [T,J] array");
        }
        const size_t frames = joint_array.shape[0];
        num_joints_ = joint_array.shape[1];
        const auto joint_pos = read_frames(joint_array, "joint_pos");
        if (!npz.count("joint_vel")) throw std::runtime_error("expected joint_vel");
        const auto& vel = npz.at("joint_vel");
        if (vel.shape != joint_array.shape) throw std::runtime_error("joint_vel must match joint_pos shape");
        const auto values = read_frames(vel, "joint_vel");
        joint_pos_.reserve(frames);
        joint_vel_.reserve(frames);
        for (size_t t = 0; t < frames; ++t) {
            const auto pos = joint_pos.begin() + t * num_joints_;
            const auto speed = values.begin() + t * num_joints_;
            joint_pos_.emplace_back(pos, pos + num_joints_);
            joint_vel_.emplace_back(speed, speed + num_joints_);
        }
    } catch (const std::exception& e) {
        throw std::runtime_error("Failed to load motion file " + motion_file + ": " + e.what());
    }
}
