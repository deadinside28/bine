// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: stage 6b projection-matrix jitter in descriptor-heap mode.
//
// When `jitter_mode=projection` is active, viewport jitter is disabled and the layer instead
// patches perspective matrices (P, VP, world*VP -- current and previous-frame copies alike) in
// mapped UBO slices at vkQueueSubmit time (after DXVK's descriptor sync, before the driver call).
// Previous-frame copies receive the same current-frame jitter so the sub-pixel offset cancels in
// the game's own motion vectors.

#pragma once

#include <cstdint>
#include <unordered_set>
#include <vector>

#include <vulkan/vulkan.h>

namespace BineShaderMods::DrsProjJitter {

struct DrawUboRef {
    VkPipeline pipeline = VK_NULL_HANDLE;
    uint32_t set = 0;
    uint32_t binding = 0;
    bool is_heap_push = false;
    uint64_t heap_base = 0;
    uint64_t heap_byte_offset = 0;
    uint64_t push_addr = 0;
    uint32_t render_w = 0;
    uint32_t render_h = 0;
    uint32_t display_w = 0;
    bool y_flipped = false;
};

struct SliceKey {
    uint64_t buffer = 0;
    uint64_t offset = 0;

    bool operator==(const SliceKey& o) const { return buffer == o.buffer && offset == o.offset; }
};

struct SliceKeyHash {
    size_t operator()(const SliceKey& k) const noexcept {
        size_t h = std::hash<uint64_t>{}(k.buffer);
        h ^= std::hash<uint64_t>{}(k.offset) + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

struct FramePatchState {
    uint64_t frame = UINT64_MAX;
    std::unordered_set<SliceKey, SliceKeyHash> patched_slices;
};

struct SharedCameraSnapshot {
    bool valid = false;
    bool has_view = false;
    bool has_proj = false;
    uint32_t set = 0;
    uint32_t binding = 0;
    uint64_t buffer = 0;
    uint64_t offset = 0;
    float view[16] = {};
    float proj[16] = {};
    float vp[16] = {};
};

/// Resolves all recorded UBO references for a submitted command buffer, learns per-(pipeline, set,
/// binding) perspective matrix offsets once, re-validates cheaply, and patches each distinct
/// (buffer, offset) slice at most once for `frame` when `apply_patch` is true. When
/// `shared_camera_only` is true (stage 6c), only slices containing a pure projection matrix `P`
/// (the shared camera CBV) are patched. When `out_shared_cam` is non-null, extracts the unjittered
/// column-major camera matrices from the first matching shared camera slice.
void SubmitAndPatch(VkDevice device, uint64_t frame, const std::vector<DrawUboRef>& refs,
                    bool cmd_y_flipped, FramePatchState* frame_state,
                    bool shared_camera_only = false, bool apply_patch = true,
                    SharedCameraSnapshot* out_shared_cam = nullptr);

void ForgetPipeline(VkDevice device, VkPipeline pipeline);
void ForgetDevice(VkDevice device);

} // namespace BineShaderMods::DrsProjJitter
