// SPDX-License-Identifier: GPL-3.0
// Copyright (C) 2025-2026 Luo1imasi

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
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

    void add(Entry entry) { entries_.push_back(std::move(entry)); }
    size_t size() const { return entries_.size(); }
    const Entry& entry(size_t i) const { return entries_[i]; }
    size_t entry_index(const std::string& name) const {
        size_t index = inactive;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].name != name) continue;
            if (index != inactive) throw std::runtime_error("Ambiguous playback entry: " + name);
            index = i;
        }
        if (index == inactive) throw std::runtime_error("Unknown playback entry: " + name);
        return index;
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
    void stop() { active_ = inactive; time_ = 0; }
    void advance(float dt) { if (active()) time_ += dt; }
    float time() const { return static_cast<float>(time_); }
    size_t frame(float fps, size_t frames) const {
        if (time_ <= 0.0) return 0;
        return std::min(static_cast<size_t>(std::lround(time_ * fps)), frames - 1);
    }
    std::uint64_t generation() const { return generation_; }

private:
    std::vector<Entry> entries_;
    static constexpr size_t inactive = SIZE_MAX;
    size_t active_ = inactive;
    double time_ = 0;
    std::uint64_t generation_ = 0;
};
