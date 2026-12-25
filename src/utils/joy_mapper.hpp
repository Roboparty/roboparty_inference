// SPDX-License-Identifier: GPL-3.0
// Copyright (C) 2025-2026 Luo1imasi

#pragma once

#include "playback.hpp"
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

enum class JoyAction : size_t {
    ToggleMotors = 0,
    ResetJoints,
    ToggleInference,
    ToggleJoyControl,
    Play,  // Playback-only actions start here.
    Return,
    SelectPrev,
    SelectNext,
    Count,
};

struct JoyEvents {
    std::array<bool, static_cast<size_t>(JoyAction::Count)> triggered{};
    std::optional<size_t> selected_entry;
    bool operator[](JoyAction action) const { return triggered[static_cast<size_t>(action)]; }
};

// XInput gamepad mapper with YAML-remappable cmd_vel axes and discrete action bindings.
class JoyMapper {
public:
    void load_file(const std::string& path, const Playback& playback) {
        YAML::Node root;
        try {
            if (!path.empty()) root = YAML::LoadFile(path);
        } catch (const std::exception& e) {
            throw std::runtime_error("Failed to load joy config '" + path + "': " + e.what());
        }
        if (!root.IsNull() && !root.IsMap()) {
            throw std::runtime_error("Joy config '" + path + "' must be a YAML map");
        }
        cmd_vel_ = {{
            {find_index(kAxes, "RY")},
            {find_index(kAxes, "RX")},
            {find_index(kAxes, "LT"), find_index(kAxes, "RT")},
        }};
        std::array<std::string, kActionCount> bindings;
        for (size_t i = 0; i < kActionCount; ++i) bindings[i] = kActions[i].binding;
        std::vector<Binding> shortcuts;
        bool selects_initial = false;
        for (const auto& kv : root) {
            const std::string section = kv.first.as<std::string>();
            if (section != "cmd_vel" && section != "actions" && section != "shortcuts") {
                throw std::runtime_error("Unsupported joy config section '" + section +
                                         "' (expected 'cmd_vel', 'actions' or 'shortcuts')");
            }
            if (!kv.second.IsMap()) throw std::runtime_error("joy config '" + section + "' must be a map");
            for (const auto& item : kv.second) {
                const auto key = item.first.as<std::string>();
                if (section == "cmd_vel") {
                    const int idx = find_index(kCmdKeys, key);
                    if (idx < 0) {
                        throw std::runtime_error("Unsupported joy cmd_vel key '" + key + "' (expected vx, vy, or vyaw)");
                    }
                    cmd_vel_[idx] = parse_cmd_axis(item.second, key);
                } else if (section == "shortcuts") {
                    auto binding = parse_binding(key);
                    if (binding.inputs.empty()) throw std::runtime_error("Empty joy shortcut");
                    binding.entry = playback.entry_index(item.second.as<std::string>());
                    if (binding.entry == Playback::initial) selects_initial = true;
                    shortcuts.push_back(std::move(binding));
                } else {
                    const auto it = std::find_if(kActions.begin(), kActions.end(),
                                                 [&](const auto& action) { return action.name == key; });
                    if (it == kActions.end()) throw std::runtime_error("Unsupported joy action '" + key + "'");
                    bindings[it - kActions.begin()] = item.second.IsNull() ? "" : item.second.as<std::string>();
                }
            }
        }
        // A one-entry catalog needs navigation only to leave an initial-policy shortcut.
        size_t action_count = kActionCount;
        if (playback.size() == 0) action_count = static_cast<size_t>(JoyAction::Play);
        else if (playback.size() == 1 && !selects_initial) action_count = static_cast<size_t>(JoyAction::SelectPrev);
        actions_.clear();
        for (size_t i = 0; i < action_count; ++i) actions_.push_back(parse_binding(bindings[i]));
        for (auto& shortcut : shortcuts) actions_.push_back(std::move(shortcut));
        for (size_t i = 0; i < actions_.size(); ++i) {
            if (actions_[i].inputs.empty()) continue;
            for (size_t j = i + 1; j < actions_.size(); ++j) {
                if (actions_[i].inputs == actions_[j].inputs) {
                    throw std::runtime_error("Conflicting joy binding '" + actions_[i].display + "'");
                }
            }
        }
    }

    std::array<float, 3> compute_cmd_vel(const std::vector<float>& axes,
                                         const std::array<double, 6>& clip_cmd) const {
        std::array<float, 3> out{};
        for (size_t i = 0; i < cmd_vel_.size(); ++i) {
            const auto& cfg = cmd_vel_[i];
            if (cfg.axis < 0) continue;
            const float lo = static_cast<float>(clip_cmd[i * 2]);
            const float hi = static_cast<float>(clip_cmd[i * 2 + 1]);
            const float raw = read_axis(axes, cfg.axis);
            if (cfg.neg_axis < 0) {
                out[i] = std::clamp((std::abs(raw) > cfg.deadzone ? raw * cfg.scale : 0.0f) * hi, lo, hi);
            } else {
                // XInput triggers: unpressed = +1.0, pressed past midpoint = (0, -1.0].
                const float neg = read_axis(axes, cfg.neg_axis);
                if (raw < -cfg.deadzone) out[i] = std::clamp(-raw * cfg.scale * hi, lo, hi);
                else if (neg < -cfg.deadzone) out[i] = std::clamp(neg * cfg.scale * hi, lo, hi);
            }
        }
        return out;
    }

    JoyEvents process_actions(const std::vector<float>& axes, const std::vector<int32_t>& buttons) {
        JoyEvents events;
        for (auto& binding : actions_) {
            const bool pressed = is_active(binding, axes, buttons);
            binding.triggered = pressed && !binding.active;
            binding.active = pressed;
        }
        // A held chord suppresses any shorter binding it contains.
        for (size_t i = 0; i < actions_.size(); ++i) {
            const auto& binding = actions_[i];
            if (!binding.triggered) continue;
            const auto& inputs = binding.inputs;
            if (std::any_of(actions_.begin(), actions_.end(), [&](const Binding& other) {
                    const auto& chord = other.inputs;
                    return other.active && chord.size() > inputs.size() &&
                           std::includes(chord.begin(), chord.end(), inputs.begin(), inputs.end());
                })) continue;
            if (binding.entry) events.selected_entry = binding.entry;
            else events.triggered[i] = true;
        }
        return events;
    }

    std::vector<std::pair<std::string, size_t>> shortcuts() const {
        std::vector<std::pair<std::string, size_t>> result;
        for (const auto& binding : actions_) {
            if (binding.entry) result.emplace_back(binding.display, *binding.entry);
        }
        return result;
    }

    std::string controls(const Playback& playback) const {
        std::string res = "手柄控制说明";
        for (size_t i = 0; i < actions_.size(); ++i) {
            const auto& binding = actions_[i];
            if (binding.display.empty()) continue;
            res += "\n" + binding.display + "  ";
            res += binding.entry ? "预选 " + playback.selection_name(*binding.entry) : kActions[i].description;
        }
        res += "\n速度控制  ";
        for (size_t i = 0; i < cmd_vel_.size(); ++i) {
            if (i > 0) res += ", ";
            res += std::string(kCmdKeys[i]) + "=";
            const auto& cfg = cmd_vel_[i];
            if (cfg.neg_axis >= 0) res += std::string(kAxes[cfg.axis]) + "/" + kAxes[cfg.neg_axis];
            else if (cfg.axis >= 0) res += std::string(cfg.scale < 0 ? "-" : "") + kAxes[cfg.axis];
            else res += "none";
        }
        return res;
    }

private:
    static constexpr size_t kActionCount = static_cast<size_t>(JoyAction::Count);
    static constexpr float kAxisThreshold = 0.5f;
    static constexpr std::array<const char*, 3> kCmdKeys = {"vx", "vy", "vyaw"};

    // Names in XInput message order.
    static constexpr std::array<const char*, 11> kButtons = {
        "A", "B", "X", "Y", "LB", "RB", "BACK", "START", "HOME", "L_STICK", "R_STICK",
    };
    static constexpr std::array<const char*, 8> kAxes = {"LX", "LY", "LT", "RX", "RY", "RT", "DPAD_X", "DPAD_Y"};

    struct ActionSpec {
        const char* name;
        const char* binding;
        const char* description;
    };
    // In JoyAction order.
    static constexpr std::array<ActionSpec, kActionCount> kActions{{
        {"toggle_motors", "X", "使能或失能电机"},
        {"reset_joints", "A", "复位关节"},
        {"toggle_inference", "B", "开始或暂停推理"},
        {"toggle_joy_control", "Y", "切换手柄和 /cmd_vel 速度控制"},
        {"play", "LB", "推理时启动选中项"},
        {"return", "RB", "返回基础策略并停止播放"},
        {"select_prev", "DPAD_X+", "选择上一项"},
        {"select_next", "DPAD_X-", "选择下一项"},
    }};

    struct CmdAxis {
        int axis = -1;      // Single axis or positive trigger, -1 when unbound.
        int neg_axis = -1;  // Only used for a trigger pair.
        float scale = 1.0f, deadzone = 0.0f;
    };
    struct InputRef {
        bool is_axis = false;
        int index = -1;
        int sign = 1;
        auto key() const { return std::tuple(is_axis, index, is_axis ? sign : 0); }
        bool operator==(const InputRef& o) const { return key() == o.key(); }
        bool operator<(const InputRef& o) const { return key() < o.key(); }
    };
    struct Binding {
        std::vector<InputRef> inputs;
        std::string display;
        std::optional<size_t> entry;
        bool active = false;
        bool triggered = false;
    };

    template <size_t N>
    static constexpr int find_index(const std::array<const char*, N>& table, std::string_view name) {
        for (size_t i = 0; i < N; ++i) if (name == table[i]) return static_cast<int>(i);
        return -1;
    }

    static CmdAxis parse_cmd_axis(const YAML::Node& node, const std::string& key) {
        const std::string ctx = "cmd_vel." + key;
        if (!node.IsMap()) throw std::runtime_error("joy config " + ctx + " must be a map");
        CmdAxis cfg;
        if (const YAML::Node s = node["scale"]) {
            cfg.scale = s.as<float>();
            if (!std::isfinite(cfg.scale)) throw std::runtime_error("joy config " + ctx + ".scale must be finite");
        }
        if (const YAML::Node dz = node["deadzone"]) {
            cfg.deadzone = dz.as<float>();
            if (!std::isfinite(cfg.deadzone) || cfg.deadzone < 0.0f || cfg.deadzone >= 1.0f) {
                throw std::runtime_error("joy config " + ctx + ".deadzone must be in [0, 1)");
            }
        }
        const auto axis_idx = [&](const std::string& name) {
            const int idx = find_index(kAxes, name);
            if (idx < 0) throw std::runtime_error("Unknown XInput axis '" + name + "' in " + ctx);
            return idx;
        };
        const bool has_axis = static_cast<bool>(node["axis"]);
        const bool has_pos = static_cast<bool>(node["positive"]);
        const bool has_neg = static_cast<bool>(node["negative"]);
        if (has_axis && (has_pos || has_neg)) {
            throw std::runtime_error("joy config " + ctx + " cannot specify both 'axis' and 'positive'/'negative'");
        }
        if (has_axis) {
            cfg.axis = axis_idx(node["axis"].as<std::string>());
        } else if (has_pos || has_neg) {
            if (!has_pos || !has_neg) {
                throw std::runtime_error("joy config " + ctx + " requires both 'positive' and 'negative'");
            }
            cfg.axis = axis_idx(node["positive"].as<std::string>());
            cfg.neg_axis = axis_idx(node["negative"].as<std::string>());
        }
        return cfg;
    }

    static Binding parse_binding(const std::string& raw) {
        const size_t first = raw.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) return {};
        const std::string spec = raw.substr(first, raw.find_last_not_of(" \t\r\n") - first + 1);
        if (spec == "none") return {};
        Binding out;
        for (size_t pos = 0;;) {
            while (pos < spec.size() && (spec[pos] == ' ' || spec[pos] == '\t')) ++pos;
            const size_t start = pos;
            while (pos < spec.size() && ((spec[pos] >= 'A' && spec[pos] <= 'Z') ||
                                         (spec[pos] >= '0' && spec[pos] <= '9') || spec[pos] == '_')) ++pos;
            if (pos == start) throw std::runtime_error("Invalid joy binding '" + raw + "'");
            const std::string name = spec.substr(start, pos - start);

            InputRef ref;
            std::string label = name;
            if (const int ax = find_index(kAxes, name); ax >= 0) {
                if (pos >= spec.size() || (spec[pos] != '+' && spec[pos] != '-')) {
                    throw std::runtime_error("Axis '" + name + "' in joy binding '" + raw + "' must end with '+' or '-'");
                }
                const char sc = spec[pos++];
                ref = {true, ax, sc == '+' ? 1 : -1};
                label += sc;
            } else if (const int btn = find_index(kButtons, name); btn >= 0) {
                ref = {false, btn, 1};
            } else {
                throw std::runtime_error("Unknown XInput input '" + name + "' in joy binding '" + raw + "'");
            }
            if (std::find(out.inputs.begin(), out.inputs.end(), ref) != out.inputs.end()) {
                throw std::runtime_error("Duplicate input '" + label + "' in joy binding '" + raw + "'");
            }
            if (!out.display.empty()) out.display += "+";
            out.display += label;
            out.inputs.push_back(ref);

            while (pos < spec.size() && (spec[pos] == ' ' || spec[pos] == '\t')) ++pos;
            if (pos == spec.size()) break;
            if (spec[pos++] != '+') {
                throw std::runtime_error("Invalid joy binding '" + raw + "' (expected '+' between chord inputs)");
            }
        }
        std::sort(out.inputs.begin(), out.inputs.end());
        return out;
    }

    static float read_axis(const std::vector<float>& axes, size_t idx) {
        return idx < axes.size() ? axes[idx] : 0.0f;
    }

    static bool is_active(const Binding& b, const std::vector<float>& axes, const std::vector<int32_t>& buttons) {
        for (const InputRef& ref : b.inputs) {
            if (ref.is_axis) {
                const float v = read_axis(axes, ref.index);
                if (ref.sign > 0 ? !(v > kAxisThreshold) : !(v < -kAxisThreshold)) return false;
            } else if (static_cast<size_t>(ref.index) >= buttons.size() ||
                       buttons[static_cast<size_t>(ref.index)] != 1) {
                return false;
            }
        }
        return !b.inputs.empty();
    }

    std::array<CmdAxis, 3> cmd_vel_{};
    std::vector<Binding> actions_;
};
