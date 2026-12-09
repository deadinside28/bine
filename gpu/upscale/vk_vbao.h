// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <bine/gpu_upscale_abi.h>

#include "common/types.h"
#include "upscale/owned_vma.h"
#include "upscale/upscale_sync.h"
#include "vulkan/instance.h"
#include "vulkan/vk_common.h"

namespace BineCore::Upscale {

class Vbao {
public:
    Vbao(const Vulkan::Instance& instance, const SyncBridge& sync);
    ~Vbao();

    void RecordAoPass(const BineVbaoAoPassDesc& desc);
    void RecordDebugView(const BineVbaoDebugViewDesc& desc);

private:
    const Vulkan::Instance& instance;
    SyncBridge sync;
    vk::UniqueDescriptorSetLayout desc_layout;
    vk::UniquePipelineLayout pipeline_layout;
    vk::UniquePipeline pipeline, blur_pipeline, blur_rgba_pipeline, view_pipeline;
    OwnedVmaImage raw_image;
    vk::UniqueImageView raw_view;
    u32 raw_width = 0, raw_height = 0;
    u32 frame = 0;
};

} // namespace BineCore::Upscale
