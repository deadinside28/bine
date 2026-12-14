// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "vulkan/staging_pool.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <numeric>

#include <vk_mem_alloc.h>

#include "bine/base.h"
#include "common/alignment.h"
#include "vulkan/instance.h"
#include "vulkan/platform.h"
#include "vulkan/timeline.h"
#include "vulkan/vk_assert.h"

namespace BineCore::Vulkan {

namespace {

constexpr u64 kMiB = 1ull << 20;
constexpr u64 kSegmentBytes = 16ull * kMiB;
constexpr u64 kIdleFrameTTL = 3000ull;
constexpr u64 kDefaultInitialUploadSegments = 8ull;
constexpr u64 kMinSliceAlignment = 256ull;
constexpr u64 kWholeAllocGranule = kMiB;

[[nodiscard]] u64 SteadyNowMs() {
    using namespace std::chrono;
    return duration_cast<duration<u64, std::milli>>(steady_clock::now().time_since_epoch()).count();
}

[[nodiscard]] constexpr bool IsHostVisible(StagingMemoryKind kind) noexcept {
    return kind != StagingMemoryKind::DeviceLocal;
}

template <typename Entry>
void StampEntry(Entry& entry, u64 tick, u64 frame) {
    entry.stamp.last_tick = tick;
    entry.stamp.last_frame = frame;
    entry.stamp.last_ms = SteadyNowMs();
}

} // namespace

StagingBufferPool::StagingBufferPool(const Instance& vk_instance,
                                     const BineVkStagingPoolConfig& config)
    : instance_{vk_instance},
      timeline_{reinterpret_cast<Semaphore*>(config.timeline)} {
    if (config.tick_ops != nullptr && config.tick_ops->struct_size >= 8u &&
        config.tick_ops->abi_version == BINE_GPU_VULKAN_ABI_VERSION &&
        config.tick_ops->current_tick != nullptr && config.tick_ops->is_free != nullptr) {
        has_custom_ticks_ = true;
        bine_vk_staging_tick_ops_init(&tick_ops_);
        std::memcpy(&tick_ops_, config.tick_ops,
                    std::min<std::size_t>(sizeof(tick_ops_), config.tick_ops->struct_size));
        tick_ops_.struct_size = static_cast<uint32_t>(sizeof(tick_ops_));
    }
    if (config.buffer_ops != nullptr && config.buffer_ops->struct_size >= 8u &&
        config.buffer_ops->abi_version == BINE_GPU_VULKAN_ABI_VERSION &&
        config.buffer_ops->alloc != nullptr && config.buffer_ops->free_buf != nullptr) {
        has_custom_buffers_ = true;
        bine_vk_staging_buffer_ops_init(&buffer_ops_);
        std::memcpy(&buffer_ops_, config.buffer_ops,
                    std::min<std::size_t>(sizeof(buffer_ops_), config.buffer_ops->struct_size));
        buffer_ops_.struct_size = static_cast<uint32_t>(sizeof(buffer_ops_));
    }

    const bool vram_trim = bine_env_int(instance_.GetEnvOps(), "BB_VRAM_TRIM", 1ll) != 0;

    u64 keep_bytes = 0ull;
    if (config.keep_upload_bytes == UINT64_MAX) {
        keep_bytes = 0ull;
    } else if (config.keep_upload_bytes != 0ull) {
        keep_bytes = config.keep_upload_bytes;
    } else {
        const s64 default_keep_mb = vram_trim ? 128ll : 512ll;
        const s64 keep_mb =
            bine_env_int(instance_.GetEnvOps(), "BB_STAGING_KEEP_MB", default_keep_mb);
        keep_bytes = static_cast<u64>(std::max<s64>(0ll, keep_mb)) * kMiB;
    }
    keep_segments_ = keep_bytes / kSegmentBytes;

    if (config.vram_idle_ttl_ms >= 0) {
        vram_ms_ttl_ = static_cast<u64>(config.vram_idle_ttl_ms);
    } else {
        const s64 env_ttl = bine_env_int(instance_.GetEnvOps(), "BB_STAGING_VRAM_IDLE_MS", 3000ll);
        vram_ms_ttl_ = static_cast<u64>(std::max<s64>(0ll, env_ttl));
    }

    const u64 default_initial_segments = vram_trim ? 2ull : kDefaultInitialUploadSegments;
    const u64 initial_segments = (config.initial_upload_segments == 0xFFFFFFFFu)
                                     ? 0ull
                                     : (config.initial_upload_segments != 0u
                                            ? static_cast<u64>(config.initial_upload_segments)
                                            : default_initial_segments);
    auto& upload_segments = segments_[static_cast<std::size_t>(StagingMemoryKind::HostUncached)];
    for (u64 i = 0; i < initial_segments; ++i) {
        Segment& seg = NewSegment(upload_segments, StagingMemoryKind::HostUncached);
        if (seg.buffer.mapped != nullptr && seg.buffer.size_bytes != 0ull) {
            std::memset(seg.buffer.mapped, 0, static_cast<std::size_t>(seg.buffer.size_bytes));
        }
    }
}

StagingBufferPool::~StagingBufferPool() {
    for (auto& seg_pool : segments_) {
        for (auto& seg : seg_pool.list) {
            DestroyBacking(seg.buffer);
        }
        seg_pool.list.clear();
    }
    for (auto& whole_pool : wholes_) {
        for (auto& w : whole_pool) {
            DestroyBacking(w.buffer);
        }
        whole_pool.clear();
    }
}

u64 StagingBufferPool::QueryCurrentTick() const noexcept {
    if (has_custom_ticks_) {
        return tick_ops_.current_tick(tick_ops_.user_data);
    }
    return timeline_ != nullptr ? timeline_->CurrentTick() : 1ull;
}

bool StagingBufferPool::QueryIsFree(u64 tick) const noexcept {
    if (has_custom_ticks_) {
        return tick_ops_.is_free(tick_ops_.user_data, tick) != 0;
    }
    return timeline_ == nullptr || timeline_->IsFree(tick);
}

StagingBufferPool::BackingBuffer StagingBufferPool::AllocateBacking(u64 byte_size,
                                                                    StagingMemoryKind mem_type,
                                                                    const char* debug_name) {
    BackingBuffer out{};
    if (has_custom_buffers_) {
        void* user_buf = nullptr;
        BineGpuVkBuffer raw_vk_buf = VK_NULL_HANDLE;
        u8* mapped = nullptr;
        u64 cap = byte_size;
        const int32_t rc =
            buffer_ops_.alloc(buffer_ops_.user_data, byte_size, static_cast<u32>(mem_type),
                              debug_name, &user_buf, &raw_vk_buf, &mapped, &cap);
        BINE_VK_ASSERT_MSG(rc == 0, "staging buffer callback allocation failed ({})", rc);
        out.user_buffer = user_buf;
        out.vk_buffer = vk::Buffer{static_cast<VkBuffer>(raw_vk_buf)};
        out.mapped = mapped;
        out.size_bytes = cap != 0ull ? cap : byte_size;
        return out;
    }

    VmaAllocator alloc = instance_.GetAllocator();
    BINE_VK_ASSERT_MSG(alloc != nullptr, "StagingBufferPool VMA allocator is null");

    VkBufferCreateInfo buf_ci{};
    buf_ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buf_ci.size = byte_size;
    buf_ci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (instance_.SupportsBufferDeviceAddress()) {
        buf_ci.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    }
    buf_ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo alloc_ci{};
    alloc_ci.usage = VMA_MEMORY_USAGE_AUTO;
    if (mem_type == StagingMemoryKind::DeviceLocal) {
        alloc_ci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    } else if (mem_type == StagingMemoryKind::HostUncached) {
        alloc_ci.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT |
                         VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
    } else {
        alloc_ci.flags =
            VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
    }

    VkBuffer raw_buf = VK_NULL_HANDLE;
    VmaAllocation raw_alloc = nullptr;
    VmaAllocationInfo alloc_info{};
    const VkResult res =
        vmaCreateBuffer(alloc, &buf_ci, &alloc_ci, &raw_buf, &raw_alloc, &alloc_info);
    BINE_VK_ASSERT_MSG(res == VK_SUCCESS, "VMA staging buffer creation failed: {}",
                       vk::to_string(static_cast<vk::Result>(res)));

    out.vk_buffer = vk::Buffer{raw_buf};
    out.vma_allocation = raw_alloc;
    out.user_buffer = raw_alloc;
    out.mapped = static_cast<u8*>(alloc_info.pMappedData);
    out.size_bytes = byte_size;
    if (debug_name != nullptr && *debug_name != '\0') {
        SetObjectName(instance_.GetDevice(), out.vk_buffer, std::string_view{debug_name});
    }
    return out;
}

void StagingBufferPool::DestroyBacking(BackingBuffer& buf) noexcept {
    if (has_custom_buffers_) {
        if (buf.user_buffer != nullptr) {
            buffer_ops_.free_buf(buffer_ops_.user_data, buf.user_buffer);
        }
        buf = {};
        return;
    }
    if (buf.vma_allocation != nullptr && instance_.GetAllocator() != nullptr) {
        vmaDestroyBuffer(instance_.GetAllocator(), static_cast<VkBuffer>(buf.vk_buffer),
                         buf.vma_allocation);
    }
    buf = {};
}

const StagingBufferPool::BackingBuffer* StagingBufferPool::FindBacking(
    StagingMemoryKind mem_type, void* user_buffer, vk::Buffer vk_buffer) const noexcept {
    const std::size_t slot = static_cast<std::size_t>(mem_type);
    if (slot >= kMemoryTypeSlots) {
        return nullptr;
    }
    for (const auto& seg : segments_[slot].list) {
        if ((user_buffer != nullptr && seg.buffer.user_buffer == user_buffer) ||
            (vk_buffer && seg.buffer.vk_buffer == vk_buffer)) {
            return &seg.buffer;
        }
    }
    for (const auto& w : wholes_[slot]) {
        if ((user_buffer != nullptr && w.buffer.user_buffer == user_buffer) ||
            (vk_buffer && w.buffer.vk_buffer == vk_buffer)) {
            return &w.buffer;
        }
    }
    return nullptr;
}

void StagingBufferPool::FlushSlice(const StagingSlice& slice) const noexcept {
    if (has_custom_buffers_) {
        if (buffer_ops_.flush != nullptr && slice.user_buffer != nullptr) {
            buffer_ops_.flush(buffer_ops_.user_data, slice.user_buffer, slice.offset, slice.size);
        }
        return;
    }
    if (const auto* backing = FindBacking(slice.type, slice.user_buffer, slice.vk_buffer);
        backing != nullptr && backing->vma_allocation != nullptr &&
        instance_.GetAllocator() != nullptr) {
        (void)vmaFlushAllocation(instance_.GetAllocator(), backing->vma_allocation, slice.offset,
                                 slice.size);
    }
}

void StagingBufferPool::InvalidateSlice(const StagingSlice& slice) const noexcept {
    if (has_custom_buffers_) {
        if (buffer_ops_.invalidate != nullptr && slice.user_buffer != nullptr) {
            buffer_ops_.invalidate(buffer_ops_.user_data, slice.user_buffer, slice.offset,
                                   slice.size);
        }
        return;
    }
    if (const auto* backing = FindBacking(slice.type, slice.user_buffer, slice.vk_buffer);
        backing != nullptr && backing->vma_allocation != nullptr &&
        instance_.GetAllocator() != nullptr) {
        (void)vmaInvalidateAllocation(instance_.GetAllocator(), backing->vma_allocation,
                                      slice.offset, slice.size);
    }
}

StagingSlice StagingBufferPool::Request(u64 byte_size, StagingMemoryKind mem_type, u64 alignment,
                                        bool deferred) {
    const std::size_t idx = static_cast<std::size_t>(mem_type);
    BINE_VK_ASSERT_MSG(idx < kMemoryTypeSlots, "Invalid staging memory kind {}", idx);
    if (!deferred && byte_size <= kSegmentBytes) {
        return FromSegments(segments_[idx], byte_size, alignment, mem_type);
    }
    return FromWhole(byte_size, mem_type, deferred);
}

StagingBufferPool::Segment& StagingBufferPool::NewSegment(Segments& pool,
                                                          StagingMemoryKind mem_type) {
    return pool.list.emplace_back(Segment{
        .buffer = AllocateBacking(kSegmentBytes, mem_type, "StagingBufferPool:Segment"),
        .used = 0ull,
        .stamp = {0ull, frame_, SteadyNowMs()},
    });
}

StagingSlice StagingBufferPool::FromSegments(Segments& pool, u64 byte_size, u64 alignment,
                                             StagingMemoryKind mem_type) {
    u64 slice_align = std::max(alignment, kMinSliceAlignment);
    if (IsHostVisible(mem_type)) {
        const u64 atom = std::max<u64>(instance_.NonCoherentAtomSize(), 1ull);
        byte_size = Common::AlignUp(byte_size, atom);
        slice_align = std::lcm(slice_align, atom);
    }

    const auto fits_in = [byte_size, slice_align](const Segment& seg) noexcept {
        return Common::AlignUp(seg.used, slice_align) + byte_size <= kSegmentBytes;
    };

    Segment* target = pool.list.empty() ? nullptr : &pool.list[pool.current];
    if (target == nullptr || !fits_in(*target)) {
        target = nullptr;
        const std::size_t total = pool.list.size();
        for (std::size_t delta = 1; delta <= total; ++delta) {
            const std::size_t slot = (pool.current + delta) % total;
            Segment& cand = pool.list[slot];
            if (cand.stamp.last_tick != 0ull && !QueryIsFree(cand.stamp.last_tick)) {
                continue;
            }
            cand.used = 0ull;
            pool.current = slot;
            target = &cand;
            break;
        }
        if (target == nullptr) {
            pool.current = pool.list.size();
            target = &NewSegment(pool, mem_type);
        }
    }

    const u64 start_off = Common::AlignUp(target->used, slice_align);
    target->used = start_off + byte_size;
    StampEntry(*target, QueryCurrentTick(), frame_);
    return StagingSlice{
        .mapped = target->buffer.mapped != nullptr ? (target->buffer.mapped + start_off) : nullptr,
        .user_buffer = target->buffer.user_buffer,
        .vk_buffer = target->buffer.vk_buffer,
        .offset = start_off,
        .size = byte_size,
        .type = mem_type,
    };
}

StagingSlice StagingBufferPool::FromWhole(u64 byte_size, StagingMemoryKind mem_type,
                                          bool deferred) {
    auto& pool = wholes_[static_cast<std::size_t>(mem_type)];
    Whole* best = nullptr;
    for (Whole& cand : pool) {
        const u64 cap = cand.buffer.size_bytes;
        if (cand.held || cap < byte_size || cap * 2ull > byte_size * 3ull) {
            continue;
        }
        if (cand.stamp.last_tick != 0ull && !QueryIsFree(cand.stamp.last_tick)) {
            continue;
        }
        if (best == nullptr || cap < best->buffer.size_bytes) {
            best = &cand;
        }
    }
    if (best == nullptr) {
        const u64 alloc_bytes = Common::AlignUp(std::max<u64>(byte_size, 1ull), kWholeAllocGranule);
        best = &pool.emplace_back(Whole{
            .buffer = AllocateBacking(alloc_bytes, mem_type, "StagingBufferPool:Whole"),
        });
    }
    best->held = deferred;
    StampEntry(*best, QueryCurrentTick(), frame_);
    return StagingSlice{
        .mapped = best->buffer.mapped,
        .user_buffer = best->buffer.user_buffer,
        .vk_buffer = best->buffer.vk_buffer,
        .offset = 0ull,
        .size = byte_size,
        .type = mem_type,
    };
}

void StagingBufferPool::FreeDeferred(const StagingSlice& slice) {
    const std::size_t slot = static_cast<std::size_t>(slice.type);
    BINE_VK_ASSERT_MSG(slot < kMemoryTypeSlots, "Invalid staging memory kind {}", slot);
    auto& pool = wholes_[slot];
    const auto it = std::ranges::find_if(pool, [&](const Whole& entry) {
        if (slice.user_buffer != nullptr && entry.buffer.user_buffer == slice.user_buffer) {
            return true;
        }
        return slice.vk_buffer && entry.buffer.vk_buffer == slice.vk_buffer;
    });
    BINE_VK_ASSERT_MSG(it != pool.end() && it->held, "FreeDeferred of memory not held");
    it->held = false;
    StampEntry(*it, QueryCurrentTick(), frame_);
}

void StagingBufferPool::TickFrame() {
    ++frame_;
    for (std::size_t idx = 0; idx < kMemoryTypeSlots; ++idx) {
        TrimIdle(static_cast<StagingMemoryKind>(idx));
    }
}

void StagingBufferPool::TrimIdle(StagingMemoryKind mem_type) {
    const u64 ttl_frames =
        (mem_type == StagingMemoryKind::DeviceLocal) ? (kIdleFrameTTL / 10ull) : kIdleFrameTTL;
    const u64 now_ms = SteadyNowMs();
    const auto stale_and_idle = [this, mem_type, ttl_frames, now_ms](const auto& slot) {
        const bool by_frames = (frame_ - slot.stamp.last_frame) >= ttl_frames;
        const bool by_vram_ms =
            (mem_type == StagingMemoryKind::DeviceLocal && vram_ms_ttl_ != 0ull) &&
            ((now_ms - slot.stamp.last_ms) >= vram_ms_ttl_);
        if (!by_frames && !by_vram_ms) {
            return false;
        }
        return slot.stamp.last_tick == 0ull || QueryIsFree(slot.stamp.last_tick);
    };

    Segments& seg_pool = segments_[static_cast<std::size_t>(mem_type)];
    const std::size_t min_keep = static_cast<std::size_t>(
        (mem_type == StagingMemoryKind::HostUncached) ? keep_segments_ : 0ull);
    for (std::size_t i = seg_pool.list.size(); i > 0 && seg_pool.list.size() > min_keep;) {
        --i;
        if (i == seg_pool.current || !stale_and_idle(seg_pool.list[i])) {
            continue;
        }
        DestroyBacking(seg_pool.list[i].buffer);
        seg_pool.list.erase(seg_pool.list.begin() + static_cast<std::ptrdiff_t>(i));
        if (i < seg_pool.current) {
            --seg_pool.current;
        }
    }

    auto& whole_pool = wholes_[static_cast<std::size_t>(mem_type)];
    for (std::size_t i = whole_pool.size(); i > 0;) {
        --i;
        if (!whole_pool[i].held && stale_and_idle(whole_pool[i])) {
            DestroyBacking(whole_pool[i].buffer);
            whole_pool.erase(whole_pool.begin() + static_cast<std::ptrdiff_t>(i));
        }
    }
}

} // namespace BineCore::Vulkan
