// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine vulkan: segmented (16 MiB ring) and dedicated staging memory allocator for GPU uploads and
// readbacks, supporting both built-in VMA buffers and pluggable C99 buffer/tick callbacks.
#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "bine/gpu_vulkan_abi.h"
#include "common/types.h"
#include "vulkan/vk_common.h"

struct VmaAllocation_T;

namespace BineCore::Vulkan {

class Instance;
class Semaphore;

enum class StagingMemoryKind : u32 {
    DeviceLocal = BINE_VK_MEMORY_DEVICE_LOCAL,
    HostUncached = BINE_VK_MEMORY_HOST_UNCACHED,
    HostCached = BINE_VK_MEMORY_HOST_CACHED,
};

struct StagingSlice {
    u8* mapped{};
    void* user_buffer{};
    vk::Buffer vk_buffer{};
    u64 offset{};
    u64 size{};
    StagingMemoryKind type{StagingMemoryKind::HostUncached};
};

class StagingBufferPool {
public:
    StagingBufferPool(const StagingBufferPool&) = delete;
    StagingBufferPool& operator=(const StagingBufferPool&) = delete;
    StagingBufferPool(StagingBufferPool&&) = delete;
    StagingBufferPool& operator=(StagingBufferPool&&) = delete;

    StagingBufferPool(const Instance& vk_instance, const BineVkStagingPoolConfig& config);
    ~StagingBufferPool();

    void TickFrame();
    void FreeDeferred(const StagingSlice& slice);
    [[nodiscard]] StagingSlice Request(u64 byte_size, StagingMemoryKind mem_type,
                                       u64 alignment = 0, bool deferred = false);

    void FlushSlice(const StagingSlice& slice) const noexcept;
    void InvalidateSlice(const StagingSlice& slice) const noexcept;

private:
    static constexpr std::size_t kMemoryTypeSlots = 3;

    struct BackingBuffer {
        void* user_buffer{};
        vk::Buffer vk_buffer{};
        VmaAllocation_T* vma_allocation{};
        u8* mapped{};
        u64 size_bytes{};
    };

    struct RetentionStamp {
        u64 last_tick{};
        u64 last_frame{};
        u64 last_ms{};
    };

    struct Whole {
        BackingBuffer buffer{};
        RetentionStamp stamp{};
        bool held{};
    };

    struct Segment {
        BackingBuffer buffer{};
        u64 used{};
        RetentionStamp stamp{};
    };

    struct Segments {
        std::vector<Segment> list;
        std::size_t current{};
    };

    [[nodiscard]] u64 QueryCurrentTick() const noexcept;
    [[nodiscard]] bool QueryIsFree(u64 tick) const noexcept;
    [[nodiscard]] BackingBuffer AllocateBacking(u64 byte_size, StagingMemoryKind mem_type,
                                                const char* debug_name);
    void DestroyBacking(BackingBuffer& buf) noexcept;
    [[nodiscard]] const BackingBuffer* FindBacking(StagingMemoryKind mem_type,
                                                   void* user_buffer,
                                                   vk::Buffer vk_buffer) const noexcept;

    void TrimIdle(StagingMemoryKind mem_type);
    Segment& NewSegment(Segments& pool, StagingMemoryKind mem_type);
    StagingSlice FromWhole(u64 byte_size, StagingMemoryKind mem_type, bool deferred);
    StagingSlice FromSegments(Segments& pool, u64 byte_size, u64 alignment,
                              StagingMemoryKind mem_type);

    const Instance& instance_;
    Semaphore* timeline_{nullptr};
    bool has_custom_ticks_{false};
    BineVkStagingTickOps tick_ops_{};
    bool has_custom_buffers_{false};
    BineVkStagingBufferOps buffer_ops_{};
    u64 keep_segments_{};
    u64 vram_ms_ttl_{3000ull};
    u64 frame_{};
    std::array<Segments, kMemoryTypeSlots> segments_{};
    std::array<std::vector<Whole>, kMemoryTypeSlots> wholes_{};
};

} // namespace BineCore::Vulkan
