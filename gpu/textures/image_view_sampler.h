// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine textures: platform-neutral VkImageView and VkSampler wrappers.
#pragma once

#include <memory>

#include "bine/gpu_resources_abi.h"
#include "vulkan/instance.h"
#include "vulkan/vk_common.h"

namespace BineCore::Textures {

class CoreImageView {
public:
    static std::unique_ptr<CoreImageView> Create(const Vulkan::Instance& instance,
                                                 const BineGpuImageViewConfig& config);
    ~CoreImageView() = default;

    CoreImageView(const CoreImageView&) = delete;
    CoreImageView& operator=(const CoreImageView&) = delete;

    [[nodiscard]] const BineGpuImageViewState& State() const noexcept {
        return state_;
    }

private:
    CoreImageView() noexcept {
        bine_gpu_image_view_state_init(&state_);
    }

    vk::UniqueImageView view_;
    BineGpuImageViewState state_{};
};

class CoreSampler {
public:
    static std::unique_ptr<CoreSampler> Create(const Vulkan::Instance& instance,
                                               const BineGpuSamplerConfig& config);
    ~CoreSampler() = default;

    CoreSampler(const CoreSampler&) = delete;
    CoreSampler& operator=(const CoreSampler&) = delete;

    [[nodiscard]] BineGpuVkSampler Handle() const noexcept {
        return static_cast<BineGpuVkSampler>(static_cast<VkSampler>(*sampler_));
    }

private:
    explicit CoreSampler(vk::UniqueSampler s) noexcept : sampler_{std::move(s)} {}

    vk::UniqueSampler sampler_;
};

} // namespace BineCore::Textures
