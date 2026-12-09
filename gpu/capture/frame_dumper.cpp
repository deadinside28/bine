// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "capture/frame_dumper.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

#include <vk_mem_alloc.h>

#include "shim/bb_env.h"

namespace BineCore::Capture::FrameDumper {

namespace {

struct DumpBuffer {
    VmaAllocator allocator = nullptr;
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    VmaAllocationInfo info{};
    VkDeviceSize size = 0;
};

std::mutex g_dump_pool_mutex;
std::vector<DumpBuffer> g_dump_pool;

} // namespace

int PollTriggerFrame(u64 gpu_frame_number) {
    static std::mutex trigger_mutex;
    std::scoped_lock lock{trigger_mutex};
    static const char* trigger = bb_env("BB_DUMP_TRIGGER");
    static int remaining = 0;
    static int index = 0;
    static int polls = 0;
    if (!trigger || !trigger[0]) {
        return -1;
    }
    static const bool every = bb_env("BB_DUMP_EVERY") != nullptr;
    if (every) {
        std::error_code ec;
        if (std::filesystem::exists(trigger, ec)) {
            std::printf("Dump frame %d: GPU frame %llu\n", index,
                        static_cast<unsigned long long>(gpu_frame_number));
            return index++;
        }
        return -1;
    }
    if (remaining == 0) {
        if (++polls % 30 != 0 || std::remove(trigger) != 0) {
            return -1;
        }
        const char* frames = bb_env("BB_DUMP_FRAMES");
        remaining = frames ? std::max(1, std::atoi(frames)) : 8;
        index = 0;
    }
    --remaining;
    return index++;
}

void DumpImages(const Vulkan::Instance& instance, const Upscale::SyncBridge& sync,
                vk::CommandBuffer cmdbuf, int frame_index, std::span<const DumpItem> images) {
    if (!cmdbuf || images.empty()) {
        return;
    }
    static const std::string dir = [] {
        const char* env = bb_env("BB_DUMP_DIR");
        return std::string{env && env[0] ? env : "out/dump"};
    }();
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);

    const vk::MemoryBarrier2 before{
        .srcStageMask = vk::PipelineStageFlagBits2::eAllCommands,
        .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eTransfer,
        .dstAccessMask = vk::AccessFlagBits2::eTransferRead,
    };
    cmdbuf.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &before});

    for (const auto& item : images) {
        if (!item.image || item.width == 0 || item.height == 0 || item.bytes_per_pixel == 0) {
            continue;
        }
        const char* safe_name = item.name && item.name[0] ? item.name : "frame";
        const char* safe_fmt = item.format_tag && item.format_tag[0] ? item.format_tag : "raw";
        static const char* only = bb_env("BB_DUMP_ONLY");
        if (only && only[0] && !std::strstr(only, safe_name)) {
            continue;
        }

        const VkDeviceSize size =
            VkDeviceSize(item.width) * VkDeviceSize(item.height) * item.bytes_per_pixel;
        const VkBufferCreateInfo buffer_ci{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = size,
            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        };
        const VmaAllocationCreateInfo alloc_ci{
            .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT |
                     VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT,
            .usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        };

        const VmaAllocator allocator = instance.GetAllocator();
        DumpBuffer pooled{};
        {
            std::scoped_lock lock{g_dump_pool_mutex};
            const auto it = std::find_if(g_dump_pool.begin(), g_dump_pool.end(),
                                         [allocator, size](const DumpBuffer& b) {
                                             return b.allocator == allocator && b.size == size;
                                         });
            if (it != g_dump_pool.end()) {
                pooled = *it;
                g_dump_pool.erase(it);
            }
        }
        if (!pooled.buffer &&
            vmaCreateBuffer(allocator, &buffer_ci, &alloc_ci, &pooled.buffer,
                            &pooled.allocation, &pooled.info) != VK_SUCCESS) {
            std::printf("Dump: no host memory for %s\n", safe_name);
            continue;
        }
        pooled.allocator = allocator;
        pooled.size = size;

        const vk::BufferImageCopy region{
            .imageSubresource = {item.aspect, 0, 0, 1},
            .imageExtent = {item.width, item.height, 1},
        };
        cmdbuf.copyImageToBuffer(item.image, vk::ImageLayout::eGeneral,
                                 vk::Buffer{pooled.buffer}, region);

        char path[512];
        std::snprintf(path, sizeof(path), "%s/f%03d_%s_%ux%u_%s.raw", dir.c_str(), frame_index,
                      safe_name, item.width, item.height, safe_fmt);
        sync.DeferPriorityOperation(
            [allocator = instance.GetAllocator(), pooled, file = std::string{path}] {
                vmaInvalidateAllocation(allocator, pooled.allocation, 0, VK_WHOLE_SIZE);
                if (std::FILE* f = std::fopen(file.c_str(), "wb")) {
                    std::fwrite(pooled.info.pMappedData, 1, pooled.size, f);
                    std::fclose(f);
                }
                std::scoped_lock lock{g_dump_pool_mutex};
                if (g_dump_pool.size() < 64) {
                    g_dump_pool.push_back(pooled);
                } else {
                    vmaDestroyBuffer(allocator, pooled.buffer, pooled.allocation);
                }
            });
    }

    const vk::MemoryBarrier2 after{
        .srcStageMask = vk::PipelineStageFlagBits2::eTransfer,
        .srcAccessMask = vk::AccessFlagBits2::eNone,
        .dstStageMask = vk::PipelineStageFlagBits2::eAllCommands,
        .dstAccessMask = vk::AccessFlagBits2::eNone,
    };
    cmdbuf.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &after});
    std::printf("Dump: frame %d -> %s\n", frame_index, dir.c_str());
}

void ReleaseAllocatorPool(VmaAllocator allocator) {
    if (!allocator) {
        return;
    }
    std::vector<DumpBuffer> to_destroy;
    {
        std::scoped_lock lock{g_dump_pool_mutex};
        for (auto it = g_dump_pool.begin(); it != g_dump_pool.end();) {
            if (it->allocator == allocator) {
                to_destroy.push_back(*it);
                it = g_dump_pool.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (const auto& b : to_destroy) {
        vmaDestroyBuffer(allocator, b.buffer, b.allocation);
    }
}

void DumpFinalFrameIfDue(const Vulkan::Instance& instance, const Upscale::SyncBridge& sync,
                         vk::CommandBuffer cmdbuf, vk::Image image, u32 width, u32 height,
                         vk::Format format, u64 gpu_frame_number) {
    static std::mutex final_mutex;
    std::scoped_lock lock{final_mutex};
    static const char* trigger = bb_env("BB_FINAL_DUMP_TRIGGER");
    static int index = 0;
    if (!trigger || !trigger[0] || std::remove(trigger) != 0) {
        return;
    }
    std::printf("Final dump %d: GPU frame %llu\n", index,
                static_cast<unsigned long long>(gpu_frame_number));
    const bool bgra = format == vk::Format::eB8G8R8A8Unorm || format == vk::Format::eB8G8R8A8Srgb;
    const DumpItem item{
        .image = image,
        .width = width,
        .height = height,
        .bytes_per_pixel = 4u,
        .name = "final",
        .format_tag = bgra ? "bgra" : "rgba",
        .aspect = vk::ImageAspectFlagBits::eColor,
    };
    DumpImages(instance, sync, cmdbuf, index++, std::span<const DumpItem>{&item, 1});
}

} // namespace BineCore::Capture::FrameDumper
