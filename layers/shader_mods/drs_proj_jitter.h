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
    bool for_object_mv_probe = false;
    uint64_t scene_frame = 0;
};

struct ObjectMvLayout {
    bool valid = false;
    bool use_kinematic_bda = false;
    uint32_t set = 0;
    uint32_t binding = 0;
    uint32_t cur_byte_offset = 0;
    uint32_t prev_byte_offset = 0;
    bool transposed = false;
    bool has_bone_palette = false;
    bool bone_is_buffer_srv = false;
    uint32_t bone_set = 0;
    uint32_t bone_binding = 0;
    uint32_t bone_byte_offset = 0;
    uint32_t bone_stride = 0;
};

struct PipelineSemanticsHint {
    bool has_camera = false;
    uint32_t camera_set = 0;
    uint32_t camera_binding = 0;
    uint32_t camera_byte_offset = 0;
    bool camera_row_major = false;
    bool has_projection = false;
    uint32_t projection_set = 0;
    uint32_t projection_binding = 0;
    uint32_t projection_byte_offset = 0;
    bool has_prev_camera = false;
    uint32_t prev_camera_set = 0;
    uint32_t prev_camera_binding = 0;
    uint32_t prev_camera_byte_offset = 0;
    bool has_bone_palette = false;
    bool bone_is_buffer_srv = false;
    uint32_t bone_set = 0;
    uint32_t bone_binding = 0;
    uint32_t bone_byte_offset = 0;
    uint32_t bone_stride = 0;
    bool is_skybox = false;
    bool is_ui2d = false;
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

/// Identifies the shared camera CBV binding that last yielded a snapshot. In later frames only
/// references with this key are resolved, so the costly heap-descriptor read happens once or twice
/// per frame instead of for every recorded UBO reference.
struct SharedCameraKey {
    uint64_t pipeline = 0;
    uint32_t set = 0;
    uint32_t binding = 0;
    bool valid = false;

    bool operator==(const SharedCameraKey& o) const {
        return pipeline == o.pipeline && set == o.set && binding == o.binding;
    }
};

/// Per-frame camera-discovery budget for camera-only modes (`jitter_mode` off/viewport). The
/// shared camera sits in the first full-screen draws; capping the probe keeps a frame that never
/// exposes it (menus, loading) bounded instead of resolving every recorded reference.
constexpr uint32_t kMaxCameraProbeRefs = 8;

struct FramePatchState {
    uint64_t frame = UINT64_MAX;
    std::unordered_set<SliceKey, SliceKeyHash> patched_slices;
    /// Shared-camera probe bookkeeping for `frame`; `camera_key` survives frame changes.
    SharedCameraKey camera_key;
    uint64_t camera_frame = 0;
    uint32_t camera_probes = 0;
    bool camera_found = false;
};

struct SharedCameraSnapshot {
    bool valid = false;
    bool has_view = false;
    bool has_proj = false;
    uint64_t pipeline = 0;
    uint32_t set = 0;
    uint32_t binding = 0;
    uint64_t buffer = 0;
    uint64_t offset = 0;
    uint64_t scene_frame = 0;
    float view[16] = {};
    float proj[16] = {};
    float vp[16] = {};
};

/// Draw-time view of the probe state, copied into the command buffer once per recording: the
/// recorder only needs to know whether the camera for its frame is already found (stop recording)
/// and which key from a recent frame is usable (filter references without touching global state).
struct CameraProbeHint {
    SharedCameraKey key;
    bool key_fresh = false;
    bool found_this_frame = false;
};

CameraProbeHint MakeCameraProbeHint(const FramePatchState& state, uint64_t frame);

/// Resolves the recorded UBO references for a submitted command buffer, learns per-(pipeline, set,
/// binding) perspective matrix offsets once, re-validates cheaply, and patches each distinct
/// (buffer, offset) slice at most once for `frame` when `apply_patch` is true. When
/// `shared_camera_only` is true (stage 6c), only slices containing a pure projection matrix `P`
/// (the shared camera CBV) are patched. When `out_shared_cam` is non-null, extracts the unjittered
/// column-major camera matrices from the first matching shared camera slice.
///
/// In camera-only mode (`shared_camera_only && !apply_patch`, i.e. `jitter_mode` off/viewport) the
/// probe stops once the snapshot for `frame` is found and resolves at most `kMaxCameraProbeRefs`
/// references per frame while no key is known. Once a camera key is known, only references with
/// that pipeline/set/binding are resolved (one or two descriptors). The probe state lives in
/// `frame_state` and survives frame changes.
void SubmitAndPatch(VkDevice device, uint64_t frame, const std::vector<DrawUboRef>& refs,
                    bool cmd_y_flipped, FramePatchState* frame_state,
                    bool shared_camera_only = false, bool apply_patch = true,
                    SharedCameraSnapshot* out_shared_cam = nullptr);

inline constexpr uint32_t kMaxObjectMvProbeFrames = 8u;

struct PipelineFastObjMvInfo {
    uint64_t epoch = 0;
    bool is_probed = false;
    bool needs_kinematic_feed = false;
    bool has_valid_layout = false;
    ObjectMvLayout layout{};
};

uint64_t StateEpoch() noexcept;
void QueryPipelineFastObjMv(VkDevice device, VkPipeline pipeline, PipelineFastObjMvInfo* out);

bool KinematicHistoryEnabled();
void RegisterPipelineSemantics(VkDevice device, VkPipeline pipeline,
                               const PipelineSemanticsHint& hint);
bool GetObjectMvLayout(VkDevice device, VkPipeline pipeline, ObjectMvLayout* out);
bool IsObjectMvProbed(VkDevice device, VkPipeline pipeline);
bool NeedsKinematicHistoryFeed(VkDevice device, VkPipeline pipeline);

void ForgetPipeline(VkDevice device, VkPipeline pipeline);
void ForgetDevice(VkDevice device);

} // namespace BineShaderMods::DrsProjJitter
