// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <bine/gpu_upscale_abi.h>

#include <array>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include <vk_mem_alloc.h>

#include "common/types.h"
#include "upscale/motion_history.h"
#include "upscale/owned_vma.h"
#include "upscale/upscale_sync.h"
#include "vulkan/instance.h"
#include "vulkan/vk_common.h"

namespace BineCore::Upscale {

class ObjectMotion {
public:
    static constexpr u32 kFlagStore = 1u;
    static constexpr u32 kFlagLoad = 2u;
    static constexpr u32 kFlagInstanceTable = 4u;

    ObjectMotion(const Vulkan::Instance& instance, const SyncBridge& sync,
                 const BineObjectMotionConfig& cfg, u64& out_params_bda, u64& out_positions_bda);
    ~ObjectMotion();

    [[nodiscard]] bool Enabled() const noexcept {
        return enabled;
    }
    [[nodiscard]] bool Tracing() const noexcept {
        return tracing;
    }

    void OnFrameStart(bool active, bool stats_enabled);
    void InvalidateHistory();

    [[nodiscard]] u32 PrepareDraw(const BineObjectMotionDrawDesc& draw, bool disabled_toggle);
    [[nodiscard]] u32 PrepareInstancedDraw(const BineObjectMotionDrawDesc& draw,
                                           std::span<const u64> instance_hashes, bool static_world,
                                           bool disabled_toggle);
    [[nodiscard]] bool Moving(u64 vs_hash, u64 vertex_binding_hash, u32 num_indices,
                              u32 first_instance, u64 palette_hash, bool has_anchor,
                              const float anchor_3[3]);

    [[nodiscard]] bool AcquireAttachment(u32 width, u32 height,
                                         BineObjectMotionTargetOut& out_target);
    void RestoreClear(u32 width, u32 height);
    [[nodiscard]] vk::ImageView PrepareRead(u32 width, u32 height, bool& out_valid);
    [[nodiscard]] vk::ImageView View() const noexcept {
        return read_target && read_target->view ? *read_target->view : vk::ImageView{};
    }
    [[nodiscard]] vk::Image Image(u32 width, u32 height) const noexcept;

private:
    struct Target {
        OwnedVmaImage image;
        vk::UniqueImageView view;
        u32 width = 0, height = 0;
        bool written = false;
        vk::ImageLayout layout = vk::ImageLayout::eUndefined;
        u64 used_frame = 0;
    };

    bool CreateBuffers(vk::DeviceSize params_size, vk::DeviceSize positions_size, void*& mapped,
                       u64& params_address, u64& positions_address);
    Target& GetTarget(u32 width, u32 height);
    [[nodiscard]] const Target* Find(u32 width, u32 height) const noexcept;

    const Vulkan::Instance& instance;
    SyncBridge sync;
    u32 frame_slots = 4;
    u32 params_per_frame = 4096;
    u32 table_entries_per_frame = 65536;
    u32 positions_per_frame = 0;
    u64 table_offset = 0;
    std::string replay_cache_path;

    bool enabled = false;
    bool tracing = false;
    mutable std::mutex mutex;
    Motion::History history;
    Motion::IndexRangeCache index_ranges;
    u64 frame = 0;
    u32 params_used = 0;
    u32 table_used = 0;
    std::vector<u64> params_ticks;
    std::vector<u32> instance_table;

    vk::Buffer params_buffer{};
    VmaAllocation params_allocation = nullptr;
    VkDeviceMemory params_memory = VK_NULL_HANDLE;
    u32* params_mapped = nullptr;

    vk::Buffer positions_buffer{};
    VmaAllocation positions_allocation = nullptr;
    VkDeviceMemory positions_memory = VK_NULL_HANDLE;

    std::array<Target, 6> targets{};
    Target* read_target = nullptr;
};

} // namespace BineCore::Upscale
