// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <bine/gpu_upscale_abi.h>

#include <array>

#include "common/types.h"
#include "upscale/owned_vma.h"
#include "upscale/upscale_sync.h"
#include "vulkan/instance.h"
#include "vulkan/vk_common.h"

namespace BineCore::Upscale {

class CameraMotion {
public:
    CameraMotion(const Vulkan::Instance& instance, const SyncBridge& sync);
    ~CameraMotion();

    [[nodiscard]] bool DebugOverlayEnabled() const noexcept {
        return debug_overlay;
    }
    [[nodiscard]] bool Enabled() const noexcept {
        return for_upscaler;
    }

    void RecordMotion(const BineCameraMotionRecordDesc& record_desc,
                      const BineCameraPoseDesc& current_pose,
                      const BineCameraPoseDesc& previous_pose, const float jitter[2],
                      const float prev_jitter[2]);

    void RecordOverlay(const BineCameraOverlayDesc& overlay,
                       const BineCameraPoseDesc& current_pose,
                       const BineCameraPoseDesc& previous_pose, const float jitter[2],
                       const float prev_jitter[2]);

private:
    const Vulkan::Instance& instance;
    SyncBridge sync;
    bool debug_overlay = false;
    bool for_upscaler = false;

    vk::UniqueDescriptorSetLayout motion_desc_layout;
    vk::UniquePipelineLayout motion_pipeline_layout;
    vk::UniquePipeline motion_pipeline;

    vk::UniqueDescriptorSetLayout desc_layout;
    vk::UniquePipelineLayout pipeline_layout;
    vk::UniquePipeline overlay_pipeline;
    std::array<OwnedVmaBuffer, 2> frames{};
    u32 frame_index = 0;
};

} // namespace BineCore::Upscale
