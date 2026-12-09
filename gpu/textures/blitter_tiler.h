// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine textures: platform-neutral MSAA/depth ImageBlitter and push-descriptor ComputeTiler.
#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "bine/gpu_resources_abi.h"
#include "vulkan/instance.h"
#include "vulkan/vk_common.h"

namespace BineCore::Textures {

class CoreImageBlitter {
public:
    static std::unique_ptr<CoreImageBlitter> Create(const Vulkan::Instance& instance);
    ~CoreImageBlitter() = default;

    CoreImageBlitter(const CoreImageBlitter&) = delete;
    CoreImageBlitter& operator=(const CoreImageBlitter&) = delete;

    int32_t CreateTempView(vk::Image image, vk::Format format, vk::ImageAspectFlags aspect,
                           vk::ImageUsageFlags usage, BineGpuVkImageView* out_view);
    void DestroyTempView(BineGpuVkImageView view) noexcept;
    int32_t RecordDraw(vk::CommandBuffer cmd, uint32_t blit_kind, uint32_t num_samples,
                       vk::Format target_format, vk::ImageView src_view, uint32_t width,
                       uint32_t height);

private:
    struct CachedPipeline {
        uint32_t kind;
        uint32_t samples;
        vk::Format format;
        vk::UniquePipeline pipeline;
    };

    explicit CoreImageBlitter(vk::Device device) noexcept : device_{device} {}
    vk::Pipeline GetOrBuildPipeline(uint32_t blit_kind, uint32_t num_samples,
                                    vk::Format target_format);

    vk::Device device_{};
    vk::UniqueDescriptorSetLayout set_layout_;
    vk::UniquePipelineLayout pipeline_layout_;
    vk::UniqueShaderModule vs_mod_;
    vk::UniqueShaderModule depth_fs_mod_;
    vk::UniqueShaderModule copy_fs_mod_;
    vk::UniqueShaderModule copy_msaa_fs_mod_;
    std::mutex mutex_;
    std::vector<CachedPipeline> pipelines_;
};

class CoreComputeTiler {
public:
    static std::unique_ptr<CoreComputeTiler> Create(const Vulkan::Instance& instance);
    ~CoreComputeTiler() = default;

    CoreComputeTiler(const CoreComputeTiler&) = delete;
    CoreComputeTiler& operator=(const CoreComputeTiler&) = delete;

    int32_t RecordDispatch(vk::CommandBuffer cmd, const BineGpuComputeTilerDispatch& dispatch);

private:
    explicit CoreComputeTiler(vk::Device device) noexcept : device_{device} {}
    vk::Pipeline GetOrBuildPipeline(const BineGpuComputeTilerDispatch& dispatch);

    vk::Device device_{};
    vk::UniqueDescriptorSetLayout set_layout_;
    vk::UniquePipelineLayout pipeline_layout_;
    std::mutex mutex_;
    std::unordered_map<uint64_t, vk::UniquePipeline> pipelines_;
};

} // namespace BineCore::Textures
