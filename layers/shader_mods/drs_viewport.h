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

#include <cstddef>
#include <cstdint>
#include <vector>

#include <vulkan/vulkan.h>

#include "overlay_model.h"
#include "shader_frames.h"

#include <atomic>

namespace BineShaderMods::DrsViewport {

namespace detail {
extern std::atomic<uint64_t> g_active_cache;
extern std::atomic<uint8_t> g_skip_draw_state; // 0 = uninit, 1 = off, 2 = on
bool ComputeActiveSlow();
bool SkipDrawSlow(VkCommandBuffer cmd);
} // namespace detail

/// Whether `scale_mode=drs_viewport` is active.
inline bool Active() {
    const uint32_t ep = Overlay::detail::g_publish_epoch.load(std::memory_order_acquire);
    const uint64_t cached = detail::g_active_cache.load(std::memory_order_relaxed);
    if (static_cast<uint32_t>(cached >> 32) == ep && ep != 0u) {
        return (cached & 1ull) != 0ull;
    }
    return detail::ComputeActiveSlow();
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
void AfterBeginRendering(VkCommandBuffer cmd);
void EndRendering(VkCommandBuffer cmd);

void OnClearAttachments(VkCommandBuffer cmd, uint32_t attachment_count,
                        const VkClearAttachment* attachments, uint32_t rect_count,
                        const VkClearRect* rects, std::vector<VkClearRect>* out_clamped_rects);
void OnClearDepthStencilImage(VkCommandBuffer cmd, VkImage image, uint32_t range_count,
                              const VkImageSubresourceRange* ranges);

VkPipeline OnBindPipeline(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipeline pipeline);
VkPipeline OnBindPipelineFast(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipeline pipeline,
                              bool* out_need_after_bind);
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
void BeforeDrawActive(VkCommandBuffer cmd);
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
