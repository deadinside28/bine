// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: one-frame CBV matrix census in descriptor-heap mode.
// Triggered manually by creating `$XDG_RUNTIME_DIR/bine/cbv_census` (deleted on consumption).

#pragma once

#include <atomic>
#include <cstdint>
#include <vector>

#include <vulkan/vulkan.h>

namespace BineShaderMods::DrsCbvCensus {

constexpr uint32_t kMaxCensusUboRefs = 4096;

enum PassFlags : uint32_t {
    kFlagDrs = 1u << 0,
    kFlagScene = 1u << 1,
    kFlagMrt = 1u << 2,
    kFlagDepth = 1u << 3,
    kFlagSwap = 1u << 4,
    kFlagHdr = 1u << 5,
    kFlagUiSplit = 1u << 6,
};

struct UboRefCapture {
    uint32_t set = 0;
    uint32_t binding = 0;
    bool is_heap_push = false;
    uint64_t heap_base = 0;
    uint64_t heap_byte_offset = 0;
    uint64_t push_addr = 0;
};

struct PassCapture {
    bool is_compute = false;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth_z = 1;
    uint32_t flags = 0;
    uint32_t draws = 0;
    uint64_t first_fs_hash = 0;
    std::vector<UboRefCapture> ubo_refs;
};

/// Polls `$XDG_RUNTIME_DIR/bine/cbv_census` (rate-limited to 250 ms) and arms capture for
/// `target_frame` on `device` when found, deleting the trigger file immediately.
void PollTrigger(VkDevice device, uint64_t target_frame);

namespace detail {
extern std::atomic<bool> g_active;
bool IsCapturingSlow(VkDevice device, uint64_t frame);
} // namespace detail

inline bool IsCapturingFast() noexcept {
    return detail::g_active.load(std::memory_order_relaxed);
}

/// Fast check whether `device` and `frame` are currently being captured.
inline bool IsCapturing(VkDevice device, uint64_t frame) {
    return detail::g_active.load(std::memory_order_acquire) &&
           detail::IsCapturingSlow(device, frame);
}

/// Appends a unique UBO reference to `pass` if `total_refs` < kMaxCensusUboRefs.
void AddUniqueUboRef(PassCapture* pass, uint32_t* total_refs, const UboRefCapture& ref);

/// Resolves UBO references in `passes` at `vkQueueSubmit` time and snapshots mapped CPU bytes.
void SubmitCommandBuffer(VkDevice device, uint64_t frame, const std::vector<PassCapture>& passes);

/// Scans snapshotted UBO slices, classifies 4x4 matrices, writes the census report next to the
/// layer log, and prints its path in the log.
void FinishFrameAndDump(VkDevice device, uint64_t presented_frame, uint32_t display_w,
                        uint32_t display_h, uint32_t render_w, uint32_t render_h);

/// Drops any pending capture state for `device` (called on device destruction).
void ForgetDevice(VkDevice device);

} // namespace BineShaderMods::DrsCbvCensus
