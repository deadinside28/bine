// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "common/types.h"
#include "upscale/owned_vma.h"
#include "upscale/upscale_sync.h"
#include "vulkan/instance.h"
#include "vulkan/vk_common.h"

namespace BineCore::Upscale {

class Smaa {
public:
    Smaa(const Vulkan::Instance& instance, const SyncBridge& sync);
    ~Smaa();

    [[nodiscard]] bool Record(vk::ImageView color_view, vk::ImageLayout color_layout, u32 width,
                              u32 height);
    [[nodiscard]] vk::Image Output() const noexcept {
        return vk::Image(output_image);
    }

private:
    bool EnsureImages(u32 width, u32 height);
    void UploadLookupTextures();

    const Vulkan::Instance& instance;
    SyncBridge sync;
    vk::UniqueSampler linear_sampler, point_sampler;
    vk::UniqueDescriptorSetLayout desc_layout;
    vk::UniquePipelineLayout pipeline_layout;
    vk::UniquePipeline edges_pipeline, weights_pipeline, blend_pipeline;
    OwnedVmaImage area_image, search_image;
    vk::UniqueImageView area_view, search_view;
    bool uploaded = false;
    OwnedVmaImage edges_image, weights_image, output_image;
    vk::UniqueImageView edges_view, weights_view, output_view;
    u32 image_width = 0, image_height = 0;
};

} // namespace BineCore::Upscale
