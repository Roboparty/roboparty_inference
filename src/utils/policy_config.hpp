// SPDX-License-Identifier: GPL-3.0
// Copyright (C) 2025-2026 Luo1imasi

#pragma once

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

struct PolicySpec {
    std::string name;
    std::string model;
    std::vector<std::string> motions;
    std::vector<std::string> latents;
    std::string obs_layout;
    int frame_stack = 1;
    std::string obs_stack_order;
    bool obs_history_zero_init = false;

    float act_alpha = 0.9f;
    float obs_scales_lin_vel = 1.0f;
    float obs_scales_ang_vel = 1.0f;
    float obs_scales_dof_pos = 1.0f;
    float obs_scales_dof_vel = 1.0f;
    float obs_scales_gravity_b = 1.0f;
    float clip_observations = std::numeric_limits<float>::infinity();
    float clip_actions = std::numeric_limits<float>::infinity();
    float action_rescale = 1.0f;
    std::vector<float> action_scale;
    std::vector<long int> usd2urdf;
    std::array<double, 6> clip_cmd{-0.4, 0.6, -0.4, 0.4, -0.8, 0.8};
    std::vector<double> joint_default_angle;
    std::vector<float> joint_limits;
    std::vector<float> kp;
    std::vector<float> kd;
    float gravity_z_upper = -0.5f;

    float gamma = 0.8f;
    int window_size = 1;
    bool use_depth = false;
    bool require_reset = true;

    std::vector<int> reference_steps;
    std::optional<float> stand_height;
    int transition_steps = 100;
    std::string live_reference_topic = "/tracking/current_reference";
    double live_reference_timeout = 1.0;
};

// Only transitions between different policies use this graph.
using SwitchGraph = std::vector<std::vector<bool>>;

struct PolicyConfig {
    int joint_num = 23;
    float dt = 0.001f;
    int decimation = 10;
    int intra_threads = -1;
    float transition_duration = 0.25f;
    std::optional<std::string> perception_obs_topic;
    SwitchGraph switch_graph;
    std::vector<PolicySpec> policies;
};

namespace policy_config_detail {

inline YAML::Node load_yaml_map(const std::string& path) {
    YAML::Node root;
    try {
        root = YAML::LoadFile(path);
    } catch (const std::exception& e) {
        throw std::runtime_error("Failed to load policy config '" + path + "': " + e.what());
    }
    if (!root || !root.IsMap()) {
        throw std::runtime_error("Policy config '" + path + "' must be a YAML map");
    }
    return root;
}

inline void validate_policy_name(const std::string& name, const std::string& ctx) {
    if (name.empty() || name == "*" || name.find("->") != std::string::npos) {
        throw std::runtime_error(ctx + ": invalid policy name '" + name + "'");
    }
    for (unsigned char c : name) {
        if (std::isspace(c) != 0) {
            throw std::runtime_error(ctx + ": policy name '" + name + "' must not contain whitespace");
        }
    }
}

inline std::filesystem::path resolve_ref_path(const std::filesystem::path& base_dir, const std::string& ref) {
    namespace fs = std::filesystem;
    if (ref.empty()) throw std::runtime_error("Policy 'ref' must not be empty");
    auto p = base_dir / ref;
    if (p.extension() != ".yaml" && !fs::exists(p) && fs::exists(p.string() + ".yaml")) p += ".yaml";
    p = p.lexically_normal();
    if (!fs::is_regular_file(p)) {
        throw std::runtime_error("Referenced policy config not found: " + p.string());
    }
    return p;
}

inline bool is_known_policy_key(std::string_view key) {
    static const std::unordered_set<std::string_view> kKeys = {
        "model", "motions", "latents",
        "obs_layout", "frame_stack", "obs_stack_order", "obs_history_zero_init",
        "joint_num", "dt", "decimation", "intra_threads", "act_alpha",
        "obs_scales_lin_vel", "obs_scales_ang_vel", "obs_scales_dof_pos",
        "obs_scales_dof_vel", "obs_scales_gravity_b",
        "clip_observations", "clip_actions", "action_rescale", "action_scale",
        "usd2urdf", "clip_cmd", "joint_default_angle", "joint_limits",
        "kp", "kd", "gravity_z_upper",
        "gamma", "window_size", "use_depth", "require_reset", "perception_obs_topic",
        "reference_steps", "stand_height", "transition_steps",
        "live_reference_topic", "live_reference_timeout",
    };
    return kKeys.count(key) > 0;
}

template <typename T>
inline std::optional<T> read_value(const YAML::Node& map, const char* key, const std::string& ctx) {
    const auto node = map[key];
    if (!node || node.IsNull()) return std::nullopt;
    try {
        return node.as<T>();
    } catch (const std::exception& e) {
        throw std::runtime_error(ctx + ": invalid '" + std::string(key) + "': " + e.what());
    }
}

template <typename T>
inline T read_optional(const YAML::Node& map, const char* key, T fallback, const std::string& ctx) {
    return read_value<T>(map, key, ctx).value_or(std::move(fallback));
}

template <typename T>
inline T read_required(const YAML::Node& map, const char* key, const std::string& ctx) {
    auto value = read_value<T>(map, key, ctx);
    if (!value) throw std::runtime_error(ctx + ": missing required key '" + key + "'");
    return std::move(*value);
}

inline void append_policy(PolicyConfig& out, const YAML::Node& params,
                          const std::string& name, const std::string& ctx) {
    for (const auto& kv : params) {
        const std::string key = kv.first.as<std::string>();
        if (!is_known_policy_key(key)) {
            throw std::runtime_error(ctx + ": unsupported parameter '" + key + "'");
        }
    }

    const auto read = [&](const char* key, auto& field) {
        field = read_optional(params, key, field, ctx);
    };
    const PolicyConfig defaults;
    const int joint_num = read_optional(params, "joint_num", defaults.joint_num, ctx);
    const float dt = read_optional(params, "dt", defaults.dt, ctx);
    const int decimation = read_optional(params, "decimation", defaults.decimation, ctx);
    const int threads = read_optional(params, "intra_threads", defaults.intra_threads, ctx);
    if (joint_num <= 0) throw std::runtime_error(ctx + ": joint_num must be > 0");
    if (!std::isfinite(dt) || dt <= 0.0f) throw std::runtime_error(ctx + ": dt must be finite and > 0");
    if (decimation <= 0) throw std::runtime_error(ctx + ": decimation must be > 0");
    if (out.policies.empty()) {
        out.joint_num = joint_num;
        out.dt = dt;
        out.decimation = decimation;
        out.intra_threads = threads;
    } else {
        if (joint_num != out.joint_num) throw std::runtime_error(ctx + ": joint_num must match the first policy");
        if (std::abs(dt - out.dt) > 1e-7f) throw std::runtime_error(ctx + ": dt must match the first policy");
        if (decimation != out.decimation) throw std::runtime_error(ctx + ": decimation must match the first policy");
    }
    const size_t joints = static_cast<size_t>(joint_num);
    PolicySpec& spec = out.policies.emplace_back();
    spec.name = name;
    validate_policy_name(spec.name, ctx);

    spec.model = read_required<std::string>(params, "model", ctx);
    if (spec.model.empty()) throw std::runtime_error(ctx + ": 'model' must not be empty");
    const auto read_files = [&](const char* key, std::vector<std::string>& files) {
        read(key, files);
        for (const auto& file : files) {
            if (file.empty()) throw std::runtime_error(ctx + ": '" + key + "' contains an empty entry");
        }
    };
    read_files("motions", spec.motions);
    read_files("latents", spec.latents);

    spec.obs_layout = read_required<std::string>(params, "obs_layout", ctx);
    spec.frame_stack = read_required<int>(params, "frame_stack", ctx);
    if (spec.frame_stack <= 0) throw std::runtime_error(ctx + ": 'frame_stack' must be a positive 32-bit integer");
    spec.obs_stack_order = read_required<std::string>(params, "obs_stack_order", ctx);
    read("obs_history_zero_init", spec.obs_history_zero_init);

    read("act_alpha", spec.act_alpha);
    read("obs_scales_lin_vel", spec.obs_scales_lin_vel);
    read("obs_scales_ang_vel", spec.obs_scales_ang_vel);
    read("obs_scales_dof_pos", spec.obs_scales_dof_pos);
    read("obs_scales_dof_vel", spec.obs_scales_dof_vel);
    read("obs_scales_gravity_b", spec.obs_scales_gravity_b);
    const auto read_clip = [&](const char* key, float& limit) {
        const auto value = read_value<float>(params, key, ctx);
        if (!value) return;
        if (!std::isfinite(*value) || *value < 0.0f) {
            throw std::runtime_error(ctx + ": " + key + " must be finite and non-negative");
        }
        limit = *value;
    };
    read_clip("clip_observations", spec.clip_observations);
    read_clip("clip_actions", spec.clip_actions);
    read("action_rescale", spec.action_rescale);
    if (!std::isfinite(spec.action_rescale)) {
        throw std::runtime_error(ctx + ": action_rescale must be finite");
    }

    const auto read_joints = [&](const char* key, auto& values) {
        read(key, values);
        if (values.size() != joints) {
            throw std::runtime_error(ctx + ": " + key + " must contain joint_num entries");
        }
    };
    read_joints("usd2urdf", spec.usd2urdf);
    {
        std::vector<bool> seen(joints, false);
        for (long int idx : spec.usd2urdf) {
            if (idx < 0 || idx >= joint_num || seen[static_cast<size_t>(idx)]) {
                throw std::runtime_error(ctx + ": usd2urdf must be a permutation of 0..joint_num-1");
            }
            seen[static_cast<size_t>(idx)] = true;
        }
    }

    spec.action_scale = read_optional<std::vector<float>>(params, "action_scale", {0.3f}, ctx);
    if (spec.action_scale.size() == 1) {
        spec.action_scale.resize(joints, spec.action_scale.front());
    } else if (spec.action_scale.size() != joints) {
        throw std::runtime_error(ctx + ": action_scale must contain 1 or joint_num values");
    }
    for (float v : spec.action_scale) {
        if (!std::isfinite(v)) throw std::runtime_error(ctx + ": action_scale values must be finite");
    }

    read("clip_cmd", spec.clip_cmd);
    for (size_t i = 0; i < spec.clip_cmd.size(); i += 2) {
        const double lo = spec.clip_cmd[i], hi = spec.clip_cmd[i + 1];
        if (!std::isfinite(lo) || !std::isfinite(hi) || lo > hi) {
            throw std::runtime_error(ctx + ": clip_cmd pairs must be finite with min <= max");
        }
    }

    read_joints("joint_default_angle", spec.joint_default_angle);
    read("joint_limits", spec.joint_limits);
    if (!spec.joint_limits.empty() && spec.joint_limits.size() != joints * 2) {
        throw std::runtime_error(ctx + ": joint_limits must be empty or contain 2*joint_num entries");
    }

    read_joints("kp", spec.kp);
    for (float kp : spec.kp) {
        if (!std::isfinite(kp) || kp <= 0.0f) throw std::runtime_error(ctx + ": kp must be finite and positive");
    }
    read_joints("kd", spec.kd);
    for (float kd : spec.kd) {
        if (!std::isfinite(kd) || kd < 0.0f) throw std::runtime_error(ctx + ": kd must be finite and non-negative");
    }

    read("gravity_z_upper", spec.gravity_z_upper);
    read("gamma", spec.gamma);
    read("window_size", spec.window_size);
    read("use_depth", spec.use_depth);
    read("require_reset", spec.require_reset);
    if (auto topic = read_value<std::string>(params, "perception_obs_topic", ctx)) {
        if (out.perception_obs_topic && out.perception_obs_topic != topic) {
            throw std::runtime_error(ctx + ": conflicting perception_obs_topic '" + *topic +
                                     "' vs '" + *out.perception_obs_topic + "'");
        }
        out.perception_obs_topic = std::move(topic);
    }
    read("reference_steps", spec.reference_steps);
    spec.stand_height = read_value<float>(params, "stand_height", ctx);
    read("transition_steps", spec.transition_steps);
    read("live_reference_topic", spec.live_reference_topic);
    read("live_reference_timeout", spec.live_reference_timeout);
}

inline SwitchGraph parse_switch_transitions(const std::vector<std::string>& rules,
                                            const std::vector<PolicySpec>& policies) {
    const size_t count = policies.size();
    SwitchGraph graph(count, std::vector<bool>(count));
    if (rules.empty()) {
        for (size_t i = 1; i < count; ++i) graph[i][0] = graph[0][i] = true;
        return graph;
    }
    const auto trim = [](const std::string& text) {
        const auto first = text.find_first_not_of(" \t\r\n");
        return first == std::string::npos ? "" : text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
    };
    const auto endpoint = [&](const std::string& token, const std::string& rule) -> std::optional<size_t> {
        if (token == "*") return std::nullopt;
        for (size_t i = 0; i < count; ++i) {
            if (policies[i].name == token) return i;
        }
        size_t index;
        const auto [ptr, ec] = std::from_chars(token.data(), token.data() + token.size(), index);
        if (ec != std::errc() || ptr != token.data() + token.size()) {
            throw std::runtime_error("Invalid policy endpoint '" + token + "' in transitions rule '" + rule + "'");
        }
        if (index >= count) {
            throw std::runtime_error("Policy index " + token + " out of range in transitions rule '" + rule +
                                     "' (policy count: " + std::to_string(count) + ")");
        }
        return index;
    };
    for (const auto& raw : rules) {
        const auto rule = trim(raw);
        if (rule.empty()) throw std::runtime_error("transitions contains an empty rule");
        if (rule == "none") {
            if (rules.size() != 1) throw std::runtime_error("transitions: 'none' cannot be combined with other rules");
            return graph;
        }
        auto pos = rule.find("<->");
        const bool bidirectional = pos != std::string::npos;
        if (!bidirectional) pos = rule.find("->");
        if (pos == std::string::npos) {
            throw std::runtime_error("Invalid transitions rule '" + raw +
                                     "' (expected 'from -> to', 'from <-> to', or 'none')");
        }
        const auto from = endpoint(trim(rule.substr(0, pos)), raw);
        const auto to = endpoint(trim(rule.substr(pos + (bidirectional ? 3 : 2))), raw);
        for (size_t i = 0; i < count; ++i) {
            if (from && *from != i) continue;
            for (size_t j = 0; j < count; ++j) {
                if (i == j || (to && *to != j)) continue;
                graph[i][j] = true;
                if (bidirectional) graph[j][i] = true;
            }
        }
    }
    return graph;
}

inline void parse_suite(PolicyConfig& out, const YAML::Node& root, const std::string& path) {
    static const std::unordered_set<std::string_view> kSuiteKeys = {
        "policies", "initial", "transition_duration", "transitions", "intra_threads",
    };
    for (const auto& kv : root) {
        const std::string key = kv.first.as<std::string>();
        if (kSuiteKeys.count(key) == 0) {
            throw std::runtime_error("Suite config '" + path + "': unsupported key '" + key + "'");
        }
    }

    const YAML::Node policies_node = root["policies"];
    if (!policies_node.IsSequence() || policies_node.size() == 0) {
        throw std::runtime_error("Suite config '" + path + "': 'policies' must be a non-empty sequence");
    }

    out.transition_duration = read_optional(root, "transition_duration", out.transition_duration, path);
    if (!std::isfinite(out.transition_duration) || out.transition_duration < 0.0f) {
        throw std::runtime_error("Suite config '" + path + "': transition_duration must be finite and non-negative");
    }

    const std::filesystem::path base_dir = std::filesystem::path(path).parent_path();
    std::unordered_set<std::string> seen_names;

    for (size_t i = 0; i < policies_node.size(); ++i) {
        const YAML::Node item = policies_node[i];
        const std::string item_ctx = path + " policies[" + std::to_string(i) + "]";
        std::string ref, alias;
        if (item.IsScalar()) {
            ref = item.as<std::string>();
        } else if (item.IsMap()) {
            for (const auto& kv : item) {
                const std::string key = kv.first.as<std::string>();
                if (key != "ref" && key != "name" && key != "override") {
                    throw std::runtime_error(item_ctx + ": unsupported key '" + key +
                                             "' (expected 'ref', 'name', or 'override')");
                }
            }
            ref = read_required<std::string>(item, "ref", item_ctx);
            alias = read_optional<std::string>(item, "name", "", item_ctx);
        } else {
            throw std::runtime_error(item_ctx + ": entry must be a policy ref string or map");
        }

        const auto ref_path = resolve_ref_path(base_dir, ref);
        const auto policy_ctx = item_ctx + " (" + ref_path.string() + ")";
        YAML::Node merged = load_yaml_map(ref_path.string());
        if (merged["policies"]) {
            throw std::runtime_error(policy_ctx + ": referenced config cannot be another suite config");
        }
        const auto override_node = item.IsMap() ? item["override"] : YAML::Node{};
        if (override_node && !override_node.IsNull()) {
            if (!override_node.IsMap()) {
                throw std::runtime_error(item_ctx + ": 'override' must be a YAML map");
            }
            for (const auto& kv : override_node) {
                const std::string key = kv.first.as<std::string>();
                merged[key] = YAML::Clone(kv.second);
            }
        }

        const std::string name = alias.empty() ? ref_path.stem().string() : alias;
        if (!seen_names.insert(name).second) {
            throw std::runtime_error("Suite config '" + path + "': duplicate policy name '" + name + "'");
        }
        append_policy(out, merged, name, policy_ctx);
    }

    out.intra_threads = read_optional(root, "intra_threads", out.intra_threads, path);

    if (const auto initial_name = read_value<std::string>(root, "initial", path)) {
        const auto it = std::find_if(out.policies.begin(), out.policies.end(),
                                     [&](const PolicySpec& p) { return p.name == *initial_name; });
        if (it == out.policies.end()) {
            throw std::runtime_error("Suite config '" + path + "': initial policy '" + *initial_name +
                                     "' not found in policies");
        }
        std::rotate(out.policies.begin(), it, it + 1);
    }
}

}  // namespace policy_config_detail

inline PolicyConfig load_policy_config(const std::string& path) {
    if (path.empty()) throw std::runtime_error("policy_config path must not be empty");
    const YAML::Node root = policy_config_detail::load_yaml_map(path);
    PolicyConfig out;
    if (root["policies"]) {
        policy_config_detail::parse_suite(out, root, path);
    } else {
        policy_config_detail::append_policy(out, root, std::filesystem::path(path).stem().string(), path);
    }
    // Numeric endpoints refer to the final order, with the initial policy at index zero.
    const auto rules = policy_config_detail::read_optional<std::vector<std::string>>(root, "transitions", {}, path);
    out.switch_graph = policy_config_detail::parse_switch_transitions(rules, out.policies);
    return out;
}
