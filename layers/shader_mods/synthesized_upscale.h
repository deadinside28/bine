// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods, Scenario 4 (SYNTHESIZED_LAYER) for a split-resolution game frame:
//
//   render target 960x540 (or 320x180 in the headless test)   <- 3D scene + depth
//   display target 1280x800 / 640x360                        <- native UI and present
//
// The layer cannot change the game, so it does three things a plugin can act on:
//
//   * resolution split: render/display extents are derived from the pass (smallest sampled colour
//     vs. swapchain/write target) and overridable with `render_resolution=WxH` and `display_resolution=WxH`;
//   * insertion point: a full-screen compute pass that reads a render-sized colour and writes a
//     display-sized target is offered to the upscaler role. A graphics pass is never relabelled
//     (contracts inside a render pass must fall back to native). A ui_2d/swapchain/final pass is
//     never offered (`ui_bypass=1` by default), so HUD/text stay native;
//   * Halton(2,3) jitter: phases = max(8, uint32_t(8*(display_w/render_w)^2)). The offset is
//     reported in render pixels (`JITTER_IN_NDC = 0`). The layer cannot modify the game's
//     projection/viewport, so `jitter_mode=viewport` reports a proposed sequence (`ESTIMATED`);
//     with jitter off the contract says `MISSING` instead of pretending a zero jitter is exact.
//
// Camera: `camera_ubo=set:binding:offset` (BINE_CAMERA_UBO) names a uniform buffer written through
// vkMapMemory/vkMapMemory2/vkUnmapMemory/vkCmdUpdateBuffer and bound to the 3D pass. Without the
// key the module scans the bound uniform buffers for a 4x4 projection/view matrix. A per-frame
// discontinuity of the recovered view-projection raises BINE_FRAME_FLAG_CAMERA_CUT so temporal
// history is dropped instead of smearing the previous shot.
//
// Hints: `hints=skinning,cel_shading` (BINE_UPSCALER_HINTS) raises the corresponding contract
// flags; an upscaler uses them to protect skinned characters and cel/outline passes in its
// reactive mask.
//
// The module owns only bookkeeping: no Vulkan object is created, every hook is a no-op when the
// frame capture is off.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

#include "bine/frame_pipeline_sdk.h"
#include "descriptor_buffer_tracker.h"
#include "drs_profile.h"
#include "overlay_model.h"
#include "shader_frames.h"

namespace BineShaderMods::FramePipeline::Synthesized {

enum class ScaleMode {
    kNativeSplit = 0,
    kDrsViewport = 1,
    kSwapchainUpscale = 2,
};

namespace detail {
extern std::atomic<int8_t> g_scale_mode;
extern std::atomic<int8_t> g_configured_by_profile;
extern std::atomic<int8_t> g_configured_jitter_mode;
ScaleMode GetScaleModeSlow();
bool ConfiguredByProfileSlow();
uint8_t ConfiguredJitterModeSlow();
} // namespace detail

/// `scale_mode=native_split|drs_viewport|swapchain_upscale` (BINE_SCALE_MODE); default native_split.
inline ScaleMode GetScaleMode() {
    const int8_t v = detail::g_scale_mode.load(std::memory_order_relaxed);
    return v >= 0 ? static_cast<ScaleMode>(v) : detail::GetScaleModeSlow();
}
const char* ScaleModeName(ScaleMode mode);

/// `render_scale=<float>` in 0.25..1.0 (BINE_RENDER_SCALE); 0.0f when unset.
float RenderScale();

/// `even(round(display_dim * scale))` (at least 2 when `display_dim > 0`).
uint32_t ScaledEven(uint32_t display_dim, float scale);

/// Explicit `render_resolution=WxH` / `display_resolution=WxH` overrides when present.
bool ExplicitRenderResolution(uint32_t* width, uint32_t* height);
bool ExplicitDisplayResolution(uint32_t* width, uint32_t* height);

/// Lightweight DRS telemetry shared between drs_viewport.cpp and frame_contract.cpp so standalone
/// unit tests of frame_contract.cpp + synthesized_upscale.cpp do not need to link drs_viewport.cpp.
void SetDrsPreUiInsertion(bool active);
bool IsDrsPreUiInsertion();
void SetDrsUpscaledInFrame(bool active, uint64_t frame, VkDevice device = VK_NULL_HANDLE);
bool IsDrsUpscaledInFrame(uint64_t frame, VkDevice device = VK_NULL_HANDLE);
void SetDrsPatchedShaders(uint32_t count);
uint32_t DrsPatchedShaders();
void SetDrsPassesInFrame(uint32_t count, VkDevice device = VK_NULL_HANDLE);
uint32_t DrsPassesInFrame(VkDevice device = VK_NULL_HANDLE);

/// A synthesized upscale already replaced a pass in `frame`: later passes of the same command
/// buffer read the upscaled image, not the low-res scene, and must not be offered as another
/// insertion point. The command buffer is part of the key: two physical frames can be recorded
/// before one present and share the frame number.
void NoteUpscaleExecuted(uint64_t frame, VkCommandBuffer command_buffer);
bool UpscaleExecutedInFrame(uint64_t frame, VkCommandBuffer command_buffer);

/// The profile-only part of Active(): scale_mode / upscaler_role / scenario, read once.
inline bool ConfiguredByProfile() {
    const int8_t v = detail::g_configured_by_profile.load(std::memory_order_relaxed);
    return v >= 0 ? (v != 0) : detail::ConfiguredByProfileSlow();
}

/// Whether the Scenario 4 split-resolution handling is on: `upscaler_role=synthesized|layer|on`
/// (BINE_UPSCALER_ROLE), `scenario=synthesized|synthesized_layer`, or a non-default `scale_mode`.
/// Reads only published atomics (menu state) on the per-command path.
inline bool Active() {
    if (Overlay::Enabled()) {
        if (Overlay::Upscaler() != Overlay::UpscalerMode::kOff) {
            return true;
        }
        // The menu starts in "off" for a profile that configured no frame-plugin upscaler. Its
        // scale_mode (drs_viewport/swapchain_upscale) is a layer-owned upscaler and must keep
        // working; only an explicit menu "off" turns the synthesized path off.
        return !Overlay::UpscalerChoiceExplicit() && ConfiguredByProfile();
    }
    return ConfiguredByProfile();
}

/// `ui_bypass=0` (BINE_UPSCALER_UI_BYPASS) lets the upscaler claim a ui_2d/final pass too; the
/// default is 1 (never blur the native UI).
bool UiBypass();

/// True when an external temporal backend (e.g. `upscaler_backend=fsr3`) is active and not
/// overridden to `off` or `spatial` by the Insert menu or profile.
bool TemporalBackendConfigured();

struct Extents {
    uint32_t render_width = 0;
    uint32_t render_height = 0;
    uint32_t display_width = 0;
    uint32_t display_height = 0;
    bool split = false; ///< render is smaller than display (Scenario 4)
};

/// The sub-rectangle of the display target the game's composite actually covers. A 16:9 scene
/// pillarboxed inside a 21:9 frame sets x = (display_width - width) / 2 and leaves the bars
/// outside the upscaler's dispatch. `valid` is false when the region is the whole target.
struct OutputRegion {
    uint32_t x = 0;
    uint32_t y = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    bool valid = false; ///< width/height are set and differ from the target
};

/// Render/display extents of a pass; profile overrides win over the pass heuristics.
Extents ResolveExtents(const Frames::FrameInterceptInput& input);

/// The region of the display target the pass writes: the scissor (or, when the scissor covers the
/// whole target, the viewport) of the composite pass that moves the scene into the output frame.
/// Without usable state the render aspect is fitted into the target instead of stretching it.
OutputRegion ResolveOutputRegion(const Frames::FrameInterceptInput& input, const Extents& extents);

/// Records that a pass was seen in this frame; a ui_2d/swapchain pass at display resolution
/// earlier in the same frame forbids a later synthesized insertion (the native HUD must not be
/// blurred). A ui_2d pass at render resolution is already part of the low-res scene the game will
/// upscale itself and does not veto the insertion.
void NotePass(const Frames::FrameInterceptInput& input);

/// A pass the layer may hand to the upscaler role even though its shader is not classified as an
/// upscaler: full-screen compute, reads a render-sized colour, writes a display-sized target, not
/// UI/final. Graphics passes are excluded (inside a render pass the plugin must fall back).
bool IsInsertionPoint(const Frames::FrameInterceptInput& input);

/// A graphics pass that composites a render-sized scene into the display target (the real
/// Metaphor/Bloodborne-style tonemap). The layer records the plugin's compute commands into a
/// secondary buffer and executes it after the pass; `deferred` tells the contract builder that the
/// commands do not run inside the game's render pass.
bool GraphicsCompositeCandidate(const Frames::FrameInterceptInput& input);

/// Human-readable reason why `input` is not a synthesized insertion point (diagnostics). A
/// candidate that the plugin rejected says "candidate" so the log separates selection from
/// plugin-side fallback.
std::string DescribeCandidate(const Frames::FrameInterceptInput& input, bool allow_deferred);

/// Logs one not_target/skipped line per pass every BINE_UPSCALER_DIAGNOSTICS frames (profile key
/// `diagnostics`; default 60, 0 disables). Returns true when the line was written.
bool LogRejection(const Frames::FrameInterceptInput& input, const char* status);

/// Contract flags contributed by the profile hints (SKINNING_HINT/CEL_SHADING_HINT).
uint32_t HintFlags();

// --- jitter -----------------------------------------------------------------
enum class JitterMode : uint8_t {
    kNone = 0,
    kViewport,
    kProjection,
    kProjectionCpu,
};

inline JitterMode ConfiguredJitterModeFast() {
    const int8_t v = detail::g_configured_jitter_mode.load(std::memory_order_relaxed);
    return v >= 0 ? static_cast<JitterMode>(v)
                  : static_cast<JitterMode>(detail::ConfiguredJitterModeSlow());
}

/// Active jitter mode from `BINE_UPSCALER_JITTER_MODE` / `jitter_mode` (`viewport`, `projection`,
/// or `projection_cpu`), returning `kNone` when disabled or suppressed by runtime `jitter_off`.
inline JitterMode ActiveJitterMode() {
    return DrsProfile::JitterOff() ? JitterMode::kNone : ConfiguredJitterModeFast();
}

/// True when any jitter mode (`viewport`, `projection`, or `projection_cpu`) is active and not
/// suppressed by `jitter_off`. Used by the upscaler contract to pass the Halton sequence.
inline bool JitterInjection() { return ActiveJitterMode() != JitterMode::kNone; }

/// True only when `jitter_mode=viewport` is active (not `projection`, `projection_cpu`, or `off`).
inline bool ViewportJitterInjection() { return ActiveJitterMode() == JitterMode::kViewport; }

/// True when `jitter_mode=projection` (VS + shared CBV) or `jitter_mode=projection_cpu` (6b) is
/// active and not suppressed by `jitter_off`.
inline bool ProjectionJitterInjection() {
    const JitterMode m = ActiveJitterMode();
    return m == JitterMode::kProjection || m == JitterMode::kProjectionCpu;
}

/// True when `jitter_mode=projection` (stage 6c: VS push-data jitter + shared camera CBV) is
/// active and not suppressed by `jitter_off`.
inline bool ProjectionVsJitterInjection() { return ActiveJitterMode() == JitterMode::kProjection; }

/// True when `jitter_mode=projection` is configured (ignoring runtime `jitter_off`).
inline bool ConfiguredProjectionVsJitter() {
    return ConfiguredJitterModeFast() == JitterMode::kProjection;
}

/// True when `jitter_mode=projection_cpu` (stage 6b fallback: all-UBO CPU patching) is active.
inline bool ProjectionCpuJitterInjection() { return ActiveJitterMode() == JitterMode::kProjectionCpu; }

/// Halton(2,3) phase count matching FSR 3.1 SDK: max(8u, uint32_t(8.0f * (display_w/render_w)^2)).
uint32_t JitterPhases(uint32_t render_width, uint32_t display_width);

/// The offset of `frame` in render pixels (x, y), and of the previous frame into `prev`.
void JitterPixels(uint64_t frame, uint32_t phases, float out[2], float prev[2]);

// --- camera -----------------------------------------------------------------
struct Camera {
    bool valid = false;
    uint32_t quality = BINE_CHANNEL_MISSING;
    bool cut = false;
    bool reversed_z = false;
    float view[16] = {0.0f};
    float proj[16] = {0.0f};
    float inv_view_proj[16] = {0.0f};
    float prev_view_proj[16] = {0.0f};
    bool has_current_vp = false;
    float current_vp[16] = {0.0f};
    float near_plane = 0.1f;
    float far_plane = 1000.0f;
};

struct CameraSanity {
    bool valid = false;
    bool has_history = false;
    bool vp_stuck = false;
    bool from_shared = false;
    uint32_t set = 0;
    uint32_t binding = 0;
    uint64_t offset = 0;
    uint64_t buffer = 0;
    float vp_max_delta = 0.0f;
    float pos_delta = 0.0f;
};

/// Recovers the camera of the pass from `input.uniforms` (or from the configured UBO). The first
/// valid frame of a sequence and a large view-projection jump both report cut = true.
Camera CameraFor(const Frames::FrameInterceptInput& input);

/// Snapshot of the latest camera UBO selection and frame-to-frame matrix/position deltas.
CameraSanity LastCameraSanity();

/// Snapshot of the latest valid camera ViewProj matrix (and previous frame ViewProj if known).
bool LastCameraViewProj(float out_vp[16], bool* out_has_prev, float out_prev_vp[16]);

/// Drops the per-frame camera history (device destroyed / process reset).
void Reset();

// --- recording hooks (bine_shader_mods.cpp, shader_frames.cpp) ---------------
/// The device is stored with every record, so a probe device destroyed mid-session does not wipe
/// the live device's camera state.
void NoteBuffer(VkDevice device, VkBuffer buffer, VkDeviceSize size);
void ForgetBuffer(VkBuffer buffer);
void NoteBufferMemory(VkDevice device, VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize offset);
void NoteMemoryAllocation(VkDevice device, VkDeviceMemory memory, uint32_t memory_type_index,
                          VkPhysicalDevice physical = VK_NULL_HANDLE,
                          VkInstance instance = VK_NULL_HANDLE,
                          PFN_vkGetInstanceProcAddr next_gipa = nullptr);
void NoteMemoryHostCached(VkDeviceMemory memory, bool host_cached);
void ForgetMemoryAllocation(VkDeviceMemory memory);
void NoteMemoryMap(VkDevice device, VkDeviceMemory memory, void* pointer, VkDeviceSize offset,
                   VkDeviceSize size);
void ForgetMemoryMap(VkDeviceMemory memory);
/// vkCmdUpdateBuffer: the bytes are copied (bounded), the buffer may be mapped read-only or not at
/// all when the game updates the camera constants through a transfer command.
void NoteCmdUpdateBuffer(VkDevice device, VkBuffer buffer, VkDeviceSize offset, const void* data,
                         VkDeviceSize size);

/// Uniform buffer descriptors written through vkUpdateDescriptorSets / templates, so a pass knows
/// which VkBuffer its camera UBO names.
/// A device enabled VK_EXT/VALVE_mutable_descriptor_type: a binding may change descriptor type,
/// so every write must be checked against stale uniform slots (no lock-free skip).
void SetMutableDescriptorsPossible(bool possible);
void NoteDescriptorWrites(VkDevice device, uint32_t count, const VkWriteDescriptorSet* writes);
void NoteUniformTemplate(VkDevice device, VkDescriptorSet set, uint32_t binding, uint32_t first,
                         uint32_t count, VkDescriptorType type, const void* data, size_t stride);
void NoteUniformTemplateBatch(VkDevice device, VkDescriptorSet set,
                              const Descriptors::UpdateTemplateEntry* entries, size_t entry_count,
                              const void* data);
void RemoveUniformRange(VkDescriptorSet set, uint32_t binding, uint32_t first, uint32_t count);
void CopyUniformSets(VkDevice device, uint32_t count, const VkCopyDescriptorSet* copies);
void ForgetDescriptorSet(VkDescriptorSet set);
/// Number of dynamic descriptors (uniform and storage buffers) recorded for `set`;
/// vkCmdBindDescriptorSets orders its dynamic-offset list by these bindings.
uint32_t DynamicDescriptorCount(VkDescriptorSet set);
/// Appends the uniform ranges bound in `sets` (set index = position in the vector). Dynamic
/// offsets from `dynamic_offsets` (parallel to `sets`, in each set's dynamic-descriptor order) are
/// added to the descriptor offset; a dynamic range without a recorded offset is skipped.
void CollectUniforms(VkDevice device, const std::vector<VkDescriptorSet>& sets,
                     const std::vector<std::vector<uint32_t>>& dynamic_offsets,
                     std::vector<Frames::FrameUniform>* out);

/// Drops every buffer/mapping/set record and the camera history of one VkDevice (device
/// destroyed); records of other live devices survive.
void ForgetDevice(VkDevice device);

} // namespace BineShaderMods::FramePipeline::Synthesized
