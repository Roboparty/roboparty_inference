// SPDX-License-Identifier: GPL-3.0
// Copyright (C) 2025-2026 Luo1imasi

#include "inference_node.hpp"

#include <charconv>
#include <cctype>
#include <cmath>
#include <limits>
#include <string_view>
#include <utility>

namespace {
std::string trim_copy(const std::string& value) {
    const auto first = std::find_if_not(value.begin(), value.end(), [](unsigned char c) { return std::isspace(c) != 0; });
    const auto last = std::find_if_not(value.rbegin(), value.rend(), [](unsigned char c) { return std::isspace(c) != 0; }).base();
    if (first >= last) {
        return "";
    }
    return std::string(first, last);
}

std::vector<std::string> split(const std::string& text, char delimiter) {
    std::vector<std::string> tokens;
    size_t start = 0;
    while (true) {
        const auto end = text.find(delimiter, start);
        tokens.push_back(trim_copy(text.substr(start, end - start)));
        if (end == std::string::npos) return tokens;
        start = end + 1;
    }
}

int parse_decimal_integer(const std::string& text, int minimum_value,
                          const std::string& error_message) {
    int value = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc() || result.ptr != text.data() + text.size() ||
        value < minimum_value) {
        throw std::runtime_error(error_message);
    }
    return value;
}

std::vector<int> parse_history_taps(const std::string& taps_spec,
                                    const std::string& layout_name,
                                    const std::string& raw_spec) {
    const std::string error_message =
        layout_name + " history taps must be non-negative integers separated by '|': " + raw_spec;
    std::vector<int> taps;
    for (const auto& tap_text : split(taps_spec, '|')) {
        const int tap = parse_decimal_integer(tap_text, 0, error_message);
        if (std::find(taps.begin(), taps.end(), tap) != taps.end()) {
            throw std::runtime_error(
                layout_name + " history taps must not contain duplicates: " + raw_spec);
        }
        taps.push_back(tap);
    }
    return taps;
}

void project_ang_vel(const PolicySpec& spec, const float* raw, float* out, size_t dim) {
    for (size_t i = 0; i < dim; ++i) {
        out[i] = raw[i] * spec.obs_scales_ang_vel;
    }
}

void project_gravity_b(const PolicySpec& spec, const float* raw, float* out, size_t dim) {
    for (size_t i = 0; i < dim; ++i) {
        out[i] = raw[i] * spec.obs_scales_gravity_b;
    }
}

void project_cmd_vel(const PolicySpec& spec, const float* raw, float* out, size_t) {
    out[0] = raw[0] * spec.obs_scales_lin_vel;
    out[1] = raw[1] * spec.obs_scales_lin_vel;
    out[2] = raw[2] * spec.obs_scales_ang_vel;
}

void project_dof_pos(const PolicySpec& spec, const float* raw, float* out, size_t dim) {
    for (size_t i = 0; i < dim; ++i) {
        const size_t j = static_cast<size_t>(spec.usd2urdf[i]);
        out[i] = (raw[j] - static_cast<float>(spec.joint_default_angle[j])) * spec.obs_scales_dof_pos;
    }
}

void project_dof_vel(const PolicySpec& spec, const float* raw, float* out, size_t dim) {
    for (size_t i = 0; i < dim; ++i) {
        const size_t j = static_cast<size_t>(spec.usd2urdf[i]);
        out[i] = raw[j] * spec.obs_scales_dof_vel;
    }
}

void project_last_action(const PolicySpec& spec, const float* raw, float* out, size_t dim) {
    const float max_action = std::isfinite(spec.clip_actions)
                                 ? std::abs(spec.action_rescale) * spec.clip_actions
                                 : std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < dim; ++i) {
        const size_t j = static_cast<size_t>(spec.usd2urdf[i]);
        const float scale = spec.action_scale[j];
        float val = 0.0f;
        if (std::abs(scale) > 1e-8f) {
            val = (raw[j] - static_cast<float>(spec.joint_default_angle[j])) / scale;
            val = std::clamp(val, -max_action, max_action);
        }
        out[i] = val;
    }
}

struct ObsField {
    std::string name;
    int size;
    std::vector<int> taps;
};

std::vector<ObsField> parse_obs_layout(const std::string& layout_spec, const std::string& layout_name) {
    std::vector<ObsField> layout;
    for (const auto& entry : split(layout_spec, ',')) {
        if (entry.empty()) continue;
        const size_t separator = entry.find(':');
        if (separator == std::string::npos) {
            throw std::runtime_error(
                layout_name + " entry must use 'name:size' or 'name:size@tap|tap' format: " + entry);
        }

        const std::string name = trim_copy(entry.substr(0, separator));
        const std::string size_and_taps = trim_copy(entry.substr(separator + 1));
        const size_t history_separator = size_and_taps.find('@');
        const std::string size_text = trim_copy(size_and_taps.substr(0, history_separator));
        if (name.empty() || size_text.empty()) {
            throw std::runtime_error(
                layout_name + " entry must use 'name:size' or 'name:size@tap|tap' format: " + entry);
        }
        const int size = parse_decimal_integer(
            size_text, 1, layout_name + " field size must be a positive integer: " + entry);

        std::vector<int> history_taps;
        if (history_separator != std::string::npos) {
            history_taps = parse_history_taps(
                size_and_taps.substr(history_separator + 1), layout_name, entry);
        }

        layout.push_back({name, size, std::move(history_taps)});
    }
    if (layout.empty()) throw std::runtime_error(layout_name + " must be explicitly configured");
    return layout;
}
}  // namespace

InferenceNode::PlaybackInputs InferenceNode::build_obs_plan(PolicyRuntime& policy, const std::string& layout_name) {
    const auto& spec = policy.spec;
    const size_t joints = joint_num_;
    using Format = MotionLoader::Format;
    const size_t window = spec.reference_steps.size() * (12 + joints);
    constexpr std::string_view proprio = "partymimic_proprio";
    const ObsSource sources[] = {
        {"ang_vel", 3, &InferenceNode::get_ang_vel_obs, project_ang_vel},
        {"gravity_b", 3, &InferenceNode::get_gravity_b_obs, project_gravity_b},
        {"cmd_vel", 3, &InferenceNode::get_cmd_vel_obs, project_cmd_vel},
        {"dof_pos", joints, &InferenceNode::get_dof_pos_obs, project_dof_pos},
        {"dof_vel", joints, &InferenceNode::get_dof_vel_obs, project_dof_vel},
        {"last_action", joints, &InferenceNode::get_policy_target_q_obs, project_last_action},
        {"prev_action", joints, &InferenceNode::get_raw_action_obs, nullptr, true},
        {"root_quat", 4, &InferenceNode::get_root_quat_obs},
        {"interrupt", 1, &InferenceNode::get_interrupt_obs},
        {"perception", 0, &InferenceNode::get_perception_obs},
        {"latent", 0, &InferenceNode::get_latent_obs, nullptr, true},
        {"motion_beyondmimic", 2 * joints, &InferenceNode::get_joint_reference_obs, nullptr, true, Format::JointState},
        {"motion_mimiclite", window, &InferenceNode::get_reference_window_obs, nullptr, true, Format::Reference},
        {proprio, 3 * joints + 6, &InferenceNode::get_proprio_obs, nullptr, true},
        {"partymimic_quat", 8, &InferenceNode::get_aligned_quat_obs, nullptr, true, Format::PoseWindow},
        {"motion_partymimic", 0, &InferenceNode::get_pose_window_obs, nullptr, true, Format::PoseWindow},
    };

    PlaybackInputs inputs;
    const auto bind_source = [&](std::string_view name, size_t capacity, size_t dim = 0) {
        const auto it = std::find_if(std::begin(sources), std::end(sources),
                                     [name](const auto& source) { return source.name == name; });
        if (it == std::end(sources)) throw std::runtime_error("Unsupported obs source: " + std::string(name));
        auto source = *it;
        if (!source.dim) source.dim = dim;
        if (dim && dim != source.dim) {
            throw std::runtime_error(layout_name + " '" + std::string(name) + "' size must be " + std::to_string(source.dim));
        }
        if (source.motion) {
            if (inputs.motion && inputs.motion != source.motion) {
                throw std::runtime_error(layout_name + " requires incompatible motion formats");
            }
            inputs.motion = source.motion;
        }
        if (source.motion == Format::PoseWindow && !it->dim && dim % (joints + 7)) {
            throw std::runtime_error(layout_name + " must contain whole reference poses");
        }
        const auto channel = register_obs_channel(source, capacity);
        auto& scoped = policy.scoped_obs_channels;
        if (source.policy_scoped && std::find(scoped.begin(), scoped.end(), channel) == scoped.end()) {
            scoped.push_back(channel);
        }
        return channel;
    };

    const auto layout = parse_obs_layout(spec.obs_layout, layout_name);
    const bool frame_major = spec.obs_stack_order == "frame_major";
    if (!frame_major && spec.obs_stack_order != "obs_major") {
        throw std::runtime_error("Unsupported obs stack order: " + spec.obs_stack_order);
    }
    const auto append = [&](size_t channel, int size, int tap) {
        if (size > std::numeric_limits<int>::max() - policy.obs_dim) {
            throw std::runtime_error(layout_name + " input buffer is too large");
        }
        policy.obs_indices.push_back({channel, static_cast<size_t>(tap)});
        policy.obs_dim += size;
    };
    for (const auto& field : layout) {
        const auto& name = field.name;
        inputs.interrupt |= name == "interrupt";
        if (name == "latent" || name == "perception") {
            int& dim = name == "latent" ? inputs.latent_dim : perception_obs_num_;
            if (dim && dim != field.size) throw std::runtime_error(layout_name + " inconsistent size for " + name);
            dim = field.size;
        }
        if (name == proprio && policy.proprio_channels.empty()) {
            // Sample the components first. Only the packed frame needs a playback-local history.
            for (const auto* part : {"dof_pos", "dof_vel", "ang_vel", "gravity_b", "prev_action"}) {
                policy.proprio_channels.push_back(bind_source(part, 1));
            }
        }
        const auto& taps = field.taps;
        const int max_tap = taps.empty() ? spec.frame_stack - 1 : *std::max_element(taps.begin(), taps.end());
        if (max_tap >= spec.frame_stack) {
            throw std::runtime_error(layout_name + " history tap for '" + name + "' must be below frame_stack");
        }
        if (frame_major && !std::is_sorted(taps.rbegin(), taps.rend())) {
            throw std::runtime_error(layout_name + " history taps must be strictly descending for frame_major");
        }
        const auto channel = bind_source(name, max_tap + 1, field.size);
        if (taps.empty()) {
            for (int lag = max_tap; lag >= 0; --lag) append(channel, field.size, lag);
        } else {
            for (int lag : taps) append(channel, field.size, lag);
        }
    }

    if (inputs.motion == Format::Reference) {
        if (spec.reference_steps.empty() || !spec.stand_height) {
            throw std::runtime_error(layout_name + " requires reference_steps and stand_height");
        }
        std::vector<float> stand;
        stand.reserve(joints);
        for (auto j : spec.usd2urdf) stand.push_back(static_cast<float>(spec.joint_default_angle[j]));
        policy.reference_generator = std::make_unique<ReferenceGenerator>(
            spec.reference_steps, policy_dt_, *spec.stand_height, std::move(stand),
            spec.transition_steps, spec.live_reference_timeout);
    }

    if (frame_major) {
        std::stable_sort(policy.obs_indices.begin(), policy.obs_indices.end(),
                         [](const auto& a, const auto& b) { return a.lag > b.lag; });
    }
    return inputs;
}

size_t InferenceNode::register_obs_channel(ObsSource source, size_t capacity) {
    for (size_t i = 0; i < obs_channels_.size(); ++i) {
        auto& channel = obs_channels_[i];
        if (channel.source.name == source.name && channel.source.dim == source.dim) {
            if (channel.frames.size() < capacity) channel.frames.resize(capacity, std::vector<float>(source.dim));
            return i;
        }
    }
    const size_t index = obs_channels_.size();
    obs_channels_.push_back({source, std::vector<std::vector<float>>(capacity, std::vector<float>(source.dim))});
    if (!source.policy_scoped) shared_obs_channels_.push_back(index);
    return index;
}

void InferenceNode::update_obs_history(const PolicyRuntime& policy) {
    const auto sample = [this](size_t index) {
        auto& channel = obs_channels_[index];
        const size_t capacity = channel.frames.size();
        channel.head = (channel.head + 1) % capacity;
        (this->*channel.source.get)(channel.frames[channel.head]);
        channel.valid_count = std::min(channel.valid_count + 1, capacity);
    };
    for (size_t index : shared_obs_channels_) sample(index);
    for (size_t index : policy.scoped_obs_channels) sample(index);
}

void InferenceNode::gather_obs_history(const PolicyRuntime& policy,
                                       std::vector<float>& output) const {
    float* out = output.data();
    const PolicySpec& spec = policy.spec;
    for (const auto& [channel, lag] : policy.obs_indices) {
        const auto& ch = obs_channels_[channel];
        const size_t dim = ch.source.dim;
        if (lag >= ch.valid_count && spec.obs_history_zero_init) {
            std::fill_n(out, dim, 0.0f);
        } else {
            const size_t effective_lag = std::min(lag, ch.valid_count - 1);
            const size_t slot = (ch.head + ch.frames.size() - effective_lag) % ch.frames.size();
            ch.source.write(spec, ch.frames[slot].data(), out);
        }
        out += dim;
    }
    if (const float clip = spec.clip_observations; std::isfinite(clip)) {
        for (float& value : output) value = std::clamp(value, -clip, clip);
    }
}

void InferenceNode::clear_obs_history(bool policy_scoped_only) {
    reference_yaw_offset_.reset();
    // The first previous action must not come from model warm-up or a previous playback.
    auto& previous_action = active_policy().ctx.output_buffer;
    std::fill(previous_action.begin(), previous_action.end(), 0.0f);
    if (!policy_scoped_only) {
        for (size_t index : shared_obs_channels_) obs_channels_[index].clear();
    }
    for (size_t index : active_policy().scoped_obs_channels) obs_channels_[index].clear();
}

void InferenceNode::get_joint_reference_obs(std::vector<float>& segment) {
    const auto& motion = *active_policy().motion_loader;
    const size_t frame = playback_.frame(motion.get_fps(), motion.get_num_frames());
    const auto& pos = motion.pose(frame).joint_pos;
    const auto& vel = motion.get_vel(frame);
    std::copy(pos.begin(), pos.end(), segment.begin());
    std::copy(vel.begin(), vel.end(), segment.begin() + pos.size());
}

void InferenceNode::get_ang_vel_obs(std::vector<float>& segment) {
    segment = imu_.ang_vel;
}

void InferenceNode::get_reference_window_obs(std::vector<float>& segment) {
    const auto source = active_policy().reference_generator->step(imu_.quat, playback_, live_reference_, segment);
    if (!source.empty()) RCLCPP_INFO(get_logger(), "Reference source: %s", source.c_str());
}

void InferenceNode::get_proprio_obs(std::vector<float>& segment) {
    const auto& policy = active_policy();
    float* out = segment.data();
    for (const auto index : policy.proprio_channels) {
        const auto& part = obs_channels_[index];
        part.source.write(policy.spec, part.latest(), out);
        out += part.source.dim;
    }
}

void InferenceNode::get_aligned_quat_obs(std::vector<float>& segment) {
    const auto& motion = *active_policy().motion_loader;
    const auto& ref = motion.pose(playback_.frame(motion.get_fps(), motion.get_num_frames())).root_quat;
    const auto& quat = imu_.quat;
    const Eigen::Quaternionf robot(quat[0], quat[1], quat[2], quat[3]);
    if (!reference_yaw_offset_) reference_yaw_offset_ = reference_yaw_offset(ref, robot);
    const Eigen::Quaternionf aligned = *reference_yaw_offset_ * robot;
    segment = {aligned.w(), aligned.x(), aligned.y(), aligned.z(), ref.w(), ref.x(), ref.y(), ref.z()};
}

void InferenceNode::get_pose_window_obs(std::vector<float>& segment) {
    const auto& motion = *active_policy().motion_loader;
    const auto frame = playback_.frame(motion.get_fps(), motion.get_num_frames());
    write_pose_window(motion, frame, segment, playback_.active() != nullptr);
}

void InferenceNode::get_root_quat_obs(std::vector<float>& segment) {
    segment = imu_.quat;
}

void InferenceNode::get_gravity_b_obs(std::vector<float>& segment) {
    std::copy_n(gravity_b_.data(), 3, segment.begin());
}

void InferenceNode::get_cmd_vel_obs(std::vector<float>& segment) {
    std::unique_lock<std::mutex> lock(cmd_mutex_);
    std::copy_n(cmd_vel_.begin(), 3, segment.begin());
}

void InferenceNode::get_dof_pos_obs(std::vector<float>& segment) {
    segment = joints_.position;
}

void InferenceNode::get_dof_vel_obs(std::vector<float>& segment) {
    segment = joints_.velocity;
}

void InferenceNode::get_policy_target_q_obs(std::vector<float>& segment) {
    segment = policy_target_q_;
}

void InferenceNode::get_raw_action_obs(std::vector<float>& segment) {
    segment = active_policy().ctx.output_buffer;
}

void InferenceNode::get_interrupt_obs(std::vector<float>& segment) {
    segment[0] = playback_.interrupting() ? 1.0f : 0.0f;
}

void InferenceNode::get_perception_obs(std::vector<float>& segment) {
    std::unique_lock<std::mutex> lock(perception_mutex_);
    segment = perception_obs_buffer_;
}

void InferenceNode::get_latent_obs(std::vector<float>& segment) {
    const LatentLoader& latent = *active_policy().latent_loader;
    latent.sample(playback_.frame(1.0f / policy_dt_, latent.get_num_frames()), segment);
}
