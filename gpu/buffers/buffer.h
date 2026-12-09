// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine buffers: platform-neutral VMA, sparse-arena, external-memory, and 64-section StreamBuffer.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

#include "bine/gpu_resources_abi.h"
#include "vulkan/instance.h"
#include "vulkan/vk_common.h"

struct VmaAllocation_T;
using VmaAllocation = VmaAllocation_T*;

namespace BineCore::Buffers {

void DrainHostWriteCombine() noexcept;

[[nodiscard]] constexpr bool NeedsWriteCombineDrain(bool has_mapping, bool is_coherent,
                                                    bool is_host_cached) noexcept {
    return has_mapping && is_coherent && !is_host_cached;
}

class CoreBuffer {
public:
    static std::unique_ptr<CoreBuffer> Create(const Vulkan::Instance& instance,
                                              const BineGpuBufferConfig& config);
    static std::unique_ptr<CoreBuffer> CreateExternal(const Vulkan::Instance& instance,
                                                      const BineGpuExternalBufferConfig& config);
    ~CoreBuffer();

    CoreBuffer(const CoreBuffer&) = delete;
    CoreBuffer& operator=(const CoreBuffer&) = delete;

    [[nodiscard]] const BineGpuBufferState& State() const noexcept {
        return state_;
    }
    [[nodiscard]] vk::Buffer Handle() const noexcept {
        return vk::Buffer{static_cast<VkBuffer>(state_.vk_buffer)};
    }
    [[nodiscard]] bool Valid() const noexcept {
        return state_.valid != 0u && state_.vk_buffer != nullptr;
    }

    void Flush(uint64_t offset, uint64_t size) noexcept;
    void Invalidate(uint64_t offset, uint64_t size) noexcept;

private:
    CoreBuffer(vk::Device device, VmaAllocator allocator) noexcept;

    vk::Device device_{};
    VmaAllocator allocator_{nullptr};
    VmaAllocation allocation_{nullptr};
    BineGpuBufferState state_{};
};

class CoreStreamBuffer {
public:
    static std::unique_ptr<CoreStreamBuffer> Create(const Vulkan::Instance& instance,
                                                    const BineGpuStreamBufferConfig& config);
    ~CoreStreamBuffer();

    CoreStreamBuffer(const CoreStreamBuffer&) = delete;
    CoreStreamBuffer& operator=(const CoreStreamBuffer&) = delete;

    [[nodiscard]] const BineGpuBufferState& State() const noexcept {
        return backing_->State();
    }
    [[nodiscard]] CoreBuffer& Backing() noexcept {
        return *backing_;
    }

    bool Map(uint64_t size, uint64_t alignment, bool allow_wait, BineGpuStreamMapResult& out_map);
    void Commit() noexcept;
    bool Reserve(uint64_t size, uint64_t alignment, bool allow_wait,
                 BineGpuStreamMapResult& out_map);
    bool Touch(uint64_t offset, uint64_t size, uint64_t expected_lap, uint64_t tick) noexcept;
    void GetCursors(uint64_t* out_last_tick, uint64_t* out_lap) const noexcept;
    void Flush(uint64_t offset, uint64_t size) noexcept;
    void Invalidate(uint64_t offset, uint64_t size) noexcept;

private:
    static constexpr uint32_t kSections = 64u;

    CoreStreamBuffer(std::unique_ptr<CoreBuffer> backing, uint64_t atom_size,
                     const BineGpuTickOps& tick_ops) noexcept;

    [[nodiscard]] uint32_t SectionOf(uint64_t offset) const noexcept {
        return section_shift_ != 0xFFu ? static_cast<uint32_t>(offset >> section_shift_)
                                       : static_cast<uint32_t>(offset / section_bytes_);
    }
    bool PrepareLocked(uint64_t size, uint64_t alignment, bool allow_wait, uint64_t& out_wait_ns,
                       uint32_t& out_waited, uint32_t& out_wrapped);
    void AdvanceLocked();

    std::unique_ptr<CoreBuffer> backing_;
    BineGpuTickOps tick_ops_{};
    uint64_t atom_size_{1};
    uint64_t section_bytes_{1};
    uint8_t section_shift_{0xFFu};
    std::array<uint64_t, kSections> section_ticks_{};
    uint32_t claimed_{0u};
    uint64_t cursor_{0ull};
    uint64_t pending_offset_{0ull};
    uint64_t pending_size_{0ull};
    uint64_t last_tick_{0ull};
    uint64_t lap_{1ull};
    mutable std::recursive_mutex mutex_;
};

} // namespace BineCore::Buffers
