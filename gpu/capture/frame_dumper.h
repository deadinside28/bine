// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Pooled VMA host-staging raw frame & screenshot dumper (`BineCore::Capture::FrameDumper`).
#pragma once

#include <bine/gpu_upscale_abi.h>

#include <span>

#include "common/types.h"
#include "upscale/upscale_sync.h"
#include "vulkan/instance.h"

namespace BineCore::Capture::FrameDumper {

struct DumpItem {
    vk::Image image{};
    u32 width = 0;
    u32 height = 0;
    u32 bytes_per_pixel = 0;
    const char* name = nullptr;
    const char* format_tag = nullptr;
    vk::ImageAspectFlagBits aspect = vk::ImageAspectFlagBits::eColor;
};

[[nodiscard]] int PollTriggerFrame(u64 gpu_frame_number);

void DumpImages(const Vulkan::Instance& instance, const Upscale::SyncBridge& sync,
                vk::CommandBuffer cmdbuf, int frame_index, std::span<const DumpItem> images);

void DumpFinalFrameIfDue(const Vulkan::Instance& instance, const Upscale::SyncBridge& sync,
                         vk::CommandBuffer cmdbuf, vk::Image image, u32 width, u32 height,
                         vk::Format format, u64 gpu_frame_number);

void ReleaseAllocatorPool(VmaAllocator allocator);

} // namespace BineCore::Capture::FrameDumper
