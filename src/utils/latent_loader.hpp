// SPDX-License-Identifier: GPL-3.0
// Copyright (C) 2025-2026 Luo1imasi

#pragma once

#include "npz_loader.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Latent z [frames, dim] with one frame per inference step.
class LatentLoader {
public:
    LatentLoader(const std::string& latent_file, float gamma, int window_size)
        : latent_(load_npz(latent_file, "z")), gamma_(gamma) {
        if (latent_.shape.size() != 2 || latent_.shape[0] == 0 || latent_.shape[1] == 0 ||
            latent_.dtype != "f4") {
            throw std::runtime_error("latent z must be a non-empty float32 [frames, dim] array");
        }
        if (window_size <= 0) throw std::runtime_error("window_size must be positive");
        window_size_ = static_cast<size_t>(window_size);
        // Store each frame contiguously for both normalization and sampling.
        if (latent_.fortran_order) {
            cnpy::NpyArray rows(latent_.shape, sizeof(float), false);
            const float* src = latent_.data<float>();
            float* dst = rows.data<float>();
            for (size_t t = 0; t < get_num_frames(); ++t) {
                for (size_t j = 0; j < get_dim(); ++j) {
                    dst[t * get_dim() + j] = src[j * get_num_frames() + t];
                }
            }
            latent_ = {std::move(rows), "f4"};
        }
        const float* first = latent_.data<float>();
        for (size_t j = 0; j < get_dim(); ++j) first_norm_sq_ += first[j] * first[j];
    }

    size_t get_num_frames() const { return latent_.shape[0]; }
    size_t get_dim() const { return latent_.shape[1]; }

    void sample(size_t frame, std::vector<float>& output) const {
        assert(frame < get_num_frames() && output.size() == get_dim());

        std::fill(output.begin(), output.end(), 0.0f);
        const size_t count = std::min(window_size_, get_num_frames() - frame);
        float weight = 1.0f;
        float weight_sum = 0.0f;
        for (size_t i = 0; i < count; ++i) {
            const float* z = latent_.data<float>() + (frame + i) * get_dim();
            weight_sum += weight;
            for (size_t j = 0; j < output.size(); ++j) {
                output[j] += weight * z[j];
            }
            weight *= gamma_;
        }

        float output_norm_sq = 0.0f;
        for (float& value : output) {
            value /= weight_sum;
            output_norm_sq += value * value;
        }
        if (first_norm_sq_ > 0.0f && output_norm_sq > 0.0f) {
            const float scale = std::sqrt(first_norm_sq_ / output_norm_sq);
            for (float& value : output) value *= scale;
        }
    }

private:
    NpzArray latent_;
    float gamma_;
    float first_norm_sq_ = 0.0f;
    size_t window_size_;
};
