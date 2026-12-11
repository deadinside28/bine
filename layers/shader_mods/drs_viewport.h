// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: `scale_mode=drs_viewport` — universal dynamic resolution scaling without
// resizing the game's VkImage allocations.
//
//   1. Pre-UI 3D scene and post-FX passes keep their full-size (display_w x display_h) VkImage
//      targets, while the layer compresses `renderArea`, `VkViewport` and `VkRect2D` scissor into
//      (0, 0, render_w, render_h) and injects Halton(2,3) sub-pixel viewport jitter on the 3D
//      scene pass when `jitter_mode=viewport`.
//   2. Any colour/depth VkImage rendered in a DRS pass is tracked as DRS-scaled. Downstream
//      pre-UI fragment and compute passes bind a DRS pipeline variant whose SPIR-V was rewritten
//      by `drs_spirv.h` to sample the (0..scale_x, 0..scale_y) subregion and scale
//      `OpImageQuerySize*` results; pre-UI screen-sized compute dispatches scale
//      (groupCountX, groupCountY) proportionally.
//   3. At the boundary right before the first `ui_2d` / final / swapchain pass, the layer copies
//      the (0..render_w, 0..render_h) colour and depth subregions into internal render-sized
//      inputs and invokes the frame upscaler plugin (`libbine_upscaler.so`) to reconstruct the
//      full (display_w x display_h) scene in place. Once the upscaler returns EXECUTED, DRS
//      compression turns off for the rest of the frame so `ui_2d` renders at 1:1 native display
//      resolution.

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <vulkan/vulkan.h>

#include "frame_plugin_host.h"
#include "overlay_model.h"
#include "shader_frames.h"
#include "synthesized_upscale.h"

namespace BineShaderMods {
struct DeviceData;
namespace DrsHeap {
struct InlineHeapCmdState;
} // namespace DrsHeap
} // namespace BineShaderMods

namespace BineShaderMods::DrsViewport {

enum DrawFastMode : uint8_t {
    kDrawFastSlow = 0,
    kDrawFastOutsidePass = 1,
    kDrawFastInPass = 2,
    kDrawFastHeapProbe = 3,
};

struct SceneJitterTelemetry {
    uint32_t variants_requested = 0;
    uint32_t position_rewrite_installed = 0;
    uint32_t bound_and_pushed_draws = 0;
    bool applied_in_scene = false;
    float applied_jitter_px[2] = {0.0f, 0.0f};
    float applied_ndc[2] = {0.0f, 0.0f};
    bool applied_y_flipped = false;
};

/// Hot draw state embedded at offset 0 of CommandState for inline CmdDraw* (128B aligned;
/// ApplyInPassFast() fields fit in the first 64B cache line).
struct alignas(64) InlineDrawState {
    uint8_t draw_fast_mode = kDrawFastOutsidePass;
    uint8_t fast_draw_depth_inc = 0;
    uint8_t fast_draw_color_inc = 0;
    uint8_t fast_draw_3d_inc = 0;
    bool fast_draw_transparent = false;
    uint8_t fast_jitter_req_inc = 0;
    uint8_t fast_jitter_inst_inc = 0;
    uint8_t fast_jitter_push_inc = 0;
    bool fast_jitter_apply = false;
    bool fast_jitter_unstamped = false;
    bool fast_jitter_y_flip = false;
    bool current_pass_has_draws = false;
    bool saw_transparent_drs_draws = false;
    bool in_recording = false;
    bool inline_same_pipe_probed = false;
    uint8_t inline_draw_pad[1]{};
    uint32_t current_pass_depth_writes = 0;
    uint32_t current_pass_scene_color_writes = 0;
    uint32_t current_pass_draws = 0;
    SceneJitterTelemetry scene_jitter{};
    float fast_jitter_px[2] = {0.0f, 0.0f};
    float fast_jitter_ndc[2] = {0.0f, 0.0f};
    uint32_t inline_last_probed_seq = UINT32_MAX;

    [[gnu::noinline]] void StampJitterOnce() noexcept {
        fast_jitter_unstamped = false;
        scene_jitter.applied_in_scene = true;
        scene_jitter.applied_jitter_px[0] = fast_jitter_px[0];
        scene_jitter.applied_jitter_px[1] = fast_jitter_px[1];
        scene_jitter.applied_ndc[0] = fast_jitter_ndc[0];
        scene_jitter.applied_ndc[1] = fast_jitter_ndc[1];
        scene_jitter.applied_y_flipped = fast_jitter_y_flip;
    }

    inline void ApplyInPassFast() noexcept {
        current_pass_has_draws = true;
        current_pass_depth_writes += fast_draw_depth_inc;
        current_pass_scene_color_writes += fast_draw_color_inc;
        current_pass_draws += fast_draw_3d_inc;
        saw_transparent_drs_draws |= fast_draw_transparent;
        if (fast_jitter_req_inc != 0) {
            scene_jitter.variants_requested += fast_jitter_req_inc;
            scene_jitter.position_rewrite_installed += fast_jitter_inst_inc;
            scene_jitter.bound_and_pushed_draws += fast_jitter_push_inc;
            if (__builtin_expect(fast_jitter_unstamped, 0)) {
                StampJitterOnce();
            }
        }
    }
};
static_assert(offsetof(InlineDrawState, fast_jitter_px) == 64);

namespace detail {
extern std::atomic<uint64_t> g_active_cache;
extern std::atomic<uint64_t> g_tracking_active_cache;
extern std::atomic<uint8_t> g_skip_draw_state; // 0 = uninit, 1 = off, 2 = on
bool ComputeActiveSlow();
bool ComputeTrackingActiveSlow();
bool SkipDrawSlow(VkCommandBuffer cmd);
} // namespace detail

InlineDrawState* TryBindInlineFastCmd(VkCommandBuffer cmd, uint64_t* out_guard_epoch) noexcept;

/// Whether `scale_mode=drs_viewport` is active.
inline bool Active() {
    const uint32_t ep = Overlay::detail::g_publish_epoch.load(std::memory_order_acquire);
    const uint64_t cached = detail::g_active_cache.load(std::memory_order_relaxed);
    if (static_cast<uint32_t>(cached >> 32) == ep && ep != 0u) {
        return (cached & 1ull) != 0ull;
    }
    return detail::ComputeActiveSlow();
}

/// Whether passive resource/descriptor/pipeline tracking for `scale_mode=drs_viewport` is active
/// (remains true when the user temporarily selects `Upscaler: Off` in the live overlay).
inline bool TrackingActive() {
    const uint32_t ep = Overlay::detail::g_publish_epoch.load(std::memory_order_acquire);
    const uint64_t cached = detail::g_tracking_active_cache.load(std::memory_order_relaxed);
    if (static_cast<uint32_t>(cached >> 32) == ep && ep != 0u) {
        return (cached & 1ull) != 0ull;
    }
    return detail::ComputeTrackingActiveSlow();
}

/// Whether the pre-UI upscaler has already executed in `frame`.
bool UpscaledInFrame(uint64_t frame);

/// True while the layer is inside the synthesized pre-UI upscaler `FramePipeline::Intercept` call.
bool IsPreUiInsertionPass();

/// Number of SPIR-V modules patched by `drs_spirv` so far.
uint32_t PatchedShaderCount();

/// Number of passes/dispatches compressed by DRS in the current frame.
uint32_t DrsPassesInFrame();

/// Adds TRANSFER_SRC / TRANSFER_DST (and STORAGE / SAMPLED on storage-capable colour formats) to
/// 2D single-sample attachment images when `scale_mode=drs_viewport` is active.
void AdjustImageCreateInfo(VkDevice device, VkImageCreateInfo* info);
void NoteImage(VkDevice device, VkImage image, const VkImageCreateInfo* info);
void ForgetImage(VkDevice device, VkImage image);
void ForgetImageView(VkImageView view);

void NoteRenderPass(VkRenderPass pass, const VkRenderPassCreateInfo* info);
void NoteRenderPass2(VkRenderPass pass, const VkRenderPassCreateInfo2* info);
void ForgetRenderPass(VkRenderPass pass);

void NoteShaderModule(VkDevice device, VkShaderModule module, const uint32_t* code, size_t bytes,
                      const void* pnext = nullptr);
void ForgetShaderModule(VkDevice device, VkShaderModule module);

void NoteGraphicsPipelines(VkDevice device, uint32_t count,
                           const VkGraphicsPipelineCreateInfo* infos, const VkPipeline* pipelines);
void NoteComputePipelines(VkDevice device, uint32_t count,
                          const VkComputePipelineCreateInfo* infos, const VkPipeline* pipelines);
void ForgetPipeline(VkDevice device, VkPipeline pipeline);

void BeginCommandBuffer(VkCommandBuffer cmd);
void EndCommandBuffer(VkCommandBuffer cmd);
void ResetCommandBuffer(VkCommandBuffer cmd);
void ForgetCommandBuffer(VkCommandBuffer cmd);
void NoteCommandBuffers(VkCommandPool pool, uint32_t count, const VkCommandBuffer* buffers);
void ReleaseCommandBuffers(VkCommandPool pool, uint32_t count, const VkCommandBuffer* buffers);
void ResetCommandPool(VkCommandPool pool);
void ForgetCommandPool(VkCommandPool pool);

void NotePipelineBarrier(VkCommandBuffer cmd, uint32_t count,
                         const VkImageMemoryBarrier* barriers);
void NotePipelineBarrier2(VkCommandBuffer cmd, const VkDependencyInfo* info);

void BeginRenderPass(VkCommandBuffer cmd, VkRenderPassBeginInfo* info);
void AfterBeginRenderPass(VkCommandBuffer cmd);
void EndRenderPass(VkCommandBuffer cmd);

void BeginRendering(VkCommandBuffer cmd, VkRenderingInfo* info);
void BeginRenderingKnownCmd(VkCommandBuffer cmd, InlineDrawState* known_cs,
                            const DeviceData* known_dev, VkRenderingInfo* info);
void AfterBeginRendering(VkCommandBuffer cmd);
void AfterBeginRenderingKnownCmd(VkCommandBuffer cmd, InlineDrawState* known_cs,
                                 const DeviceData* known_dev);
void EndRendering(VkCommandBuffer cmd);
void EndRenderingKnownCmd(VkCommandBuffer cmd, InlineDrawState* known_cs,
                          const DeviceData* known_dev);

void OnClearAttachments(VkCommandBuffer cmd, uint32_t attachment_count,
                        const VkClearAttachment* attachments, uint32_t rect_count,
                        const VkClearRect* rects, std::vector<VkClearRect>* out_clamped_rects);
void OnClearDepthStencilImage(VkCommandBuffer cmd, VkImage image, uint32_t range_count,
                              const VkImageSubresourceRange* ranges,
                              VkImageLayout image_layout = VK_IMAGE_LAYOUT_UNDEFINED);

VkPipeline OnBindPipeline(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipeline pipeline);
VkPipeline OnBindPipelineFast(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipeline pipeline,
                              bool* out_vp_sc_dirty);
VkPipeline OnBindPipelineKnownCmd(VkCommandBuffer cmd, InlineDrawState* known_cs,
                                  VkPipelineBindPoint point, VkPipeline pipeline,
                                  bool* out_vp_sc_dirty,
                                  const DeviceData* known_dev = nullptr);
void AfterBindPipeline(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipeline app_pipeline);
void OnBindDescriptorSets(VkCommandBuffer cmd, VkPipelineBindPoint point);

void CmdSetViewport(VkCommandBuffer cmd, uint32_t first, uint32_t count,
                    const VkViewport* viewports);
void CmdSetScissor(VkCommandBuffer cmd, uint32_t first, uint32_t count, const VkRect2D* scissors);
void CmdSetViewportWithCount(VkCommandBuffer cmd, uint32_t count, const VkViewport* viewports,
                             bool ext);
void CmdSetScissorWithCount(VkCommandBuffer cmd, uint32_t count, const VkRect2D* scissors,
                            bool ext);

void BeforeDraw(VkCommandBuffer cmd);
bool BeforeDrawAndCheckSkip(VkCommandBuffer cmd);
void ProbeHeapDrawInlineKnownCmd(VkCommandBuffer cmd, InlineDrawState* known_cs,
                                 const DrsHeap::InlineHeapCmdState* known_chs) noexcept;
/// Debug (skip_pass): true when the current pass of cmd must not draw.
bool SkipDraw(VkCommandBuffer cmd);
inline bool SkipDrawFast(VkCommandBuffer cmd) {
    const uint8_t st = detail::g_skip_draw_state.load(std::memory_order_relaxed);
    if (st == 1u) {
        return false;
    }
    return detail::SkipDrawSlow(cmd);
}
bool AdjustDispatch(VkCommandBuffer cmd, uint32_t* group_x, uint32_t* group_y, uint32_t* group_z);
bool AdjustDispatchFast(VkCommandBuffer cmd, uint32_t* group_x, uint32_t* group_y,
                        uint32_t* group_z, bool* out_need_restore);
bool AdjustDispatchKnownCmd(VkCommandBuffer cmd, InlineDrawState* known_cs, uint32_t* group_x,
                            uint32_t* group_y, uint32_t* group_z, bool* out_need_restore,
                            const DeviceData* known_dev = nullptr);
void EnsureAppComputeForIndirect(VkCommandBuffer cmd, InlineDrawState* known_cs,
                                 const DeviceData* known_dev);
void AfterDispatch(VkCommandBuffer cmd, bool was_drs);

void OnQueueSubmit(uint32_t count, const VkSubmitInfo* submits);
void OnQueueSubmit2(uint32_t count, const VkSubmitInfo2* submits);
void OnPresent(VkDevice device);
void NoteSwapchain(VkDevice device, uint32_t width, uint32_t height);

void ForgetDevice(VkDevice device);
void Reset();

/// Rebinds the application's currently chosen graphics/compute pipelines (heap variants as
/// currently selected) and re-applies active viewport/scissor on `cmd`.
void RestoreAppPipelinesAndViewport(VkCommandBuffer cmd);

} // namespace BineShaderMods::DrsViewport
