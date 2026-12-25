// SPDX-License-Identifier: GPL-3.0
// Copyright (C) 2025-2026 Luo1imasi

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

class MotionLoader;
class LatentLoader;

// Gamepad entries and the playback clock. The clock accumulates in double so long motions stay on
// the frame a per-step counter gives.
class Playback {
public:
    struct Entry {
        std::string name;
        int policy;
        std::shared_ptr<const MotionLoader> motion;
        std::shared_ptr<const LatentLoader> latent;
        bool interrupt = false;
        bool live = false;
    };

    // A bare initial policy is a return target, not an entry in the gamepad cycle.
    static constexpr size_t initial = SIZE_MAX;
    // Register each policy after loading its entries, in policy order.
    void add_policy(const std::string& name, size_t first_entry) {
        if (initial_name_.empty()) initial_name_ = name;
        index_name(name, first_entry == size() ? initial : first_entry);
    }
    void add(Entry entry) {
        index_name(entry.name, size());
        entries_.push_back(std::move(entry));
    }
    size_t size() const { return entries_.size(); }
    bool has_return_entry() const { return !entries_.empty() && entries_.front().policy != 0; }
    const Entry& entry(size_t i) const { return entries_[i]; }
    const std::string& selection_name(size_t index) const {
        return index == initial ? initial_name_ : entries_.at(index).name;
    }
    size_t entry_index(const std::string& name) const {
        const auto it = indices_.find(name);
        if (it == indices_.end()) throw std::runtime_error("Unknown playback entry: " + name);
        if (!it->second) throw std::runtime_error("Ambiguous playback entry: " + name);
        return *it->second;
    }
    const Entry* active() const { return active_ < entries_.size() ? &entries_[active_] : nullptr; }
    int policy_index() const {
        const auto* entry = active();
        return entry ? entry->policy : 0;
    }
    bool interrupting() const {
        const auto* entry = active();
        return entry && entry->interrupt;
    }
    void start(size_t index) {
        active_ = index;
        time_ = 0;
        ++generation_;
    }
    void rewind() {
        if (active()) start(active_);
    }
    void stop() { active_ = initial; time_ = 0; }
    void advance(float dt) { if (active()) time_ += dt; }
    float time() const { return static_cast<float>(time_); }
    size_t frame(float fps, size_t frames) const {
        if (time_ <= 0.0) return 0;
        return std::min(static_cast<size_t>(std::lround(time_ * fps)), frames - 1);
    }
    std::uint64_t generation() const { return generation_; }

private:
    void index_name(const std::string& name, size_t index) {
        auto [it, inserted] = indices_.try_emplace(name, index);
        // A standalone policy and its entry share a name and an index.
        if (!inserted && it->second != index) it->second.reset();
    }

    std::string initial_name_;
    std::unordered_map<std::string, std::optional<size_t>> indices_;
    std::vector<Entry> entries_;
    size_t active_ = initial;
    double time_ = 0;
    std::uint64_t generation_ = 0;
};
