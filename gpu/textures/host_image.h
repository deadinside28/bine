// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine textures: platform-neutral VMA HostImage, recycled image pool, background ImageSpares,
// image usage/create-flag planner, and subresource barrier coalescer.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "bine/gpu_resources_abi.h"
#include "vulkan/instance.h"
#include "vulkan/vk_common.h"

struct VmaAllocation_T;
using VmaAllocation = VmaAllocation_T*;

namespace BineCore::Textures {

void SetImagePolicy(const BineGpuImagePolicyConfig& policy) noexcept;
[[nodiscard]] BineGpuImagePolicyConfig GetImagePolicy() noexcept;
void TrimRecycledImages(uint64_t keep_bytes);

int32_t StartImageSpares(vk::Device device, VmaAllocator allocator,
                         const BineGpuImageSparesConfig& config);
void StopImageSpares();
void TrimImageSpares(uint64_t keep_bytes);

void ComputeImageSetup(const BineGpuImageSetupQuery& query, BineGpuImageSetupResult& out_result) noexcept;

class CoreHostImage {
public:
    static std::unique_ptr<CoreHostImage> Create(const Vulkan::Instance* instance,
                                                 const BineGpuHostImageConfig& config);
    ~CoreHostImage();

    CoreHostImage(const CoreHostImage&) = delete;
    CoreHostImage& operator=(const CoreHostImage&) = delete;

    [[nodiscard]] const BineGpuHostImageState& State() const noexcept {
        return state_;
    }

private:
    CoreHostImage(vk::Device device, VmaAllocator allocator) noexcept;

    vk::Device device_{};
    VmaAllocator allocator_{nullptr};
    VmaAllocation allocation_{nullptr};
    vk::ImageCreateInfo create_info_{};
    bool recyclable_{false};
    BineGpuHostImageState state_{};
};

class ImageLayoutTracker {
public:
    struct State {
        vk::ImageLayout layout{vk::ImageLayout::eUndefined};
        vk::PipelineStageFlags2 stage{vk::PipelineStageFlagBits2::eAllCommands};
        vk::AccessFlags2 access{vk::AccessFlagBits2::eNone};

        bool operator==(const State&) const noexcept = default;
    };

    explicit ImageLayoutTracker(const BineGpuImageLayoutConfig& config);
    ImageLayoutTracker(const ImageLayoutTracker&) = default;

    [[nodiscard]] bool WholeInState(vk::ImageLayout layout, vk::AccessFlags2 access,
                                    vk::PipelineStageFlags2 stage) const noexcept;

    uint32_t Transition(vk::Image vk_image, vk::ImageLayout dst_layout, vk::AccessFlags2 dst_access,
                        vk::PipelineStageFlags2 dst_stage,
                        const BineGpuSubresourceRange* optional_range, bool dcc_barrier_fix,
                        BineGpuImageBarrier* out_barriers, uint32_t max_barriers);

private:
    uint32_t mip_levels_{1u};
    uint32_t array_layers_{1u};
    vk::ImageAspectFlags aspect_mask_{vk::ImageAspectFlagBits::eColor};
    State full_state_{};
    std::vector<State> sub_states_{};
    bool settled_{false};
    bool settled_uniform_{false};
    BineGpuSubresourceRange settled_range_{};
    State settled_state_{};
};

} // namespace BineCore::Textures
