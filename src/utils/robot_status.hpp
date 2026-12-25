// SPDX-License-Identifier: GPL-3.0
#pragma once

#include <cstdint>
#include <exception>
#include <string>
#include <vector>
#include <roboparty_inference/msg/robot_event.hpp>
#include <roboparty_inference/msg/robot_status.hpp>
#include "robot_interface.hpp"
#include "playback.hpp"
#include "policy_config.hpp"

namespace robot_status {
using roboparty_inference::msg::RobotEvent;
using roboparty_inference::msg::RobotStatus;

using Error = RobotInterface::Error;
static_assert(Error::INVALID_STATE == RobotEvent::INVALID_STATE && Error::TIMEOUT == RobotEvent::TIMEOUT &&
              Error::MOTOR_OFFLINE == RobotEvent::MOTOR_OFFLINE && Error::MOTOR_FAULT == RobotEvent::MOTOR_FAULT);

inline RobotEvent failure(uint16_t code, const std::string& message, const std::vector<std::string>& joints = {}) {
    RobotEvent event;
    event.code = code;
    event.message = message;
    event.joints = joints;
    if (code == RobotEvent::TIMEOUT || code == RobotEvent::MOTOR_OFFLINE) event.outcome = "timeout";
    else event.outcome = code == RobotEvent::CANCELLED ? "cancelled" : "failed";
    return event;
}

inline RobotEvent failure(const std::exception& e) {
    const auto* error = dynamic_cast<const Error*>(&e);
    return error ? failure(error->code, e.what(), error->joints) : failure(RobotEvent::INTERNAL_ERROR, e.what());
}

inline int process_exit_code(const std::exception& e) {
    const auto* error = dynamic_cast<const Error*>(&e);
    if (error && error->code > 0 && error->code <= 255) return static_cast<int>(error->code);
    return RobotEvent::INTERNAL_ERROR;
}

inline const std::string& state(bool enabled, bool resetting, bool reset, bool running) {
    if (!enabled) return RobotStatus::DISABLED;
    if (resetting) return RobotStatus::ENABLED;
    if (running) return RobotStatus::INFERENCE;
    return reset ? RobotStatus::RESET : RobotStatus::ENABLED;
}

// All playback entries and policy specs are immutable after node construction.
inline const char* kind(const Playback::Entry& entry) {
    if (entry.motion) return "motion";
    if (entry.latent) return "latent";
    if (entry.live) return "live";
    if (entry.interrupt) return "interrupt";
    return "policy";
}

inline bool can_switch(const SwitchGraph& graph, const Playback::Entry* active, const Playback::Entry* target) {
    if (target == active) return target && (target->motion || target->latent);
    const int from = active ? active->policy : 0;
    const int to = target ? target->policy : 0;
    return from == to || graph[from][to];
}

inline void fill_playback(RobotStatus& status, const Playback& playback, const SwitchGraph& graph,
                          const Playback::Entry* active, size_t selected) {
    status.selected_entry = playback.selection_name(selected);
    if (active) status.active_entry = active->name;
    if (status.state != RobotStatus::INFERENCE || status.switch_pending) return;
    status.can_return = can_switch(graph, active, nullptr);
    for (size_t i = 0; i < playback.size(); ++i) {
        const auto& entry = playback.entry(i);
        if (can_switch(graph, active, &entry)) status.executable_entries.push_back(entry.name);
    }
    if (status.can_return && playback.has_return_entry()) {
        status.executable_entries.push_back(playback.selection_name(Playback::initial));
    }
}
}  // namespace robot_status
