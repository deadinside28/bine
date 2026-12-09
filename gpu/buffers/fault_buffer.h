// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine buffers: platform-neutral GPU BDA page-fault bitset scanner (fault_scan.comp).
#pragma once

#include <array>
#include <cstdint>
#include <memory>

#include "bine/gpu_resources_abi.h"
#include "buffers/buffer.h"
#include "buffers/range_set.h"
#include "vulkan/instance.h"
#include "vulkan/vk_common.h"

namespace BineCore::Buffers {

class CoreFaultBuffer {
public:
    static constexpr uint32_t kMaxPendingReads = 8u;

    static std::unique_ptr<CoreFaultBuffer> Create(const Vulkan::Instance& instance,
                                                   const BineGpuFaultBufferConfig& config);
    ~CoreFaultBuffer() = default;

    CoreFaultBuffer(const CoreFaultBuffer&) = delete;
    CoreFaultBuffer& operator=(const CoreFaultBuffer&) = delete;

    [[nodiscard]] const BineGpuBufferState& BitsState() const noexcept {
        return bits_->State();
    }

    int32_t BeginScan(vk::CommandBuffer cmd, uint64_t current_tick, uint32_t* out_slot,
                      uint64_t* out_prior_tick);
    void CollectSlot(uint32_t slot, BineGpuRangeVisitorFn on_range, void* user_data);

private:
    CoreFaultBuffer(uint64_t page_size, uint64_t num_pages, uint32_t max_faults,
                    std::unique_ptr<CoreBuffer> bits, std::unique_ptr<CoreBuffer> readback) noexcept;

    uint64_t page_size_{4096ull};
    uint64_t num_pages_{0ull};
    uint32_t max_faults_{1024u};
    uint64_t area_bytes_{8192ull};
    uint64_t bits_bytes_{0ull};
    std::unique_ptr<CoreBuffer> bits_;
    std::unique_ptr<CoreBuffer> readback_;
    std::array<uint64_t, kMaxPendingReads> area_ticks_{};
    uint32_t next_area_{0u};
    RangeSet faulted_ranges_;
    vk::UniqueDescriptorSetLayout set_layout_;
    vk::UniquePipelineLayout pipeline_layout_;
    vk::UniquePipeline pipeline_;
};

} // namespace BineCore::Buffers
