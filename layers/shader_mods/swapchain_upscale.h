// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: `scale_mode=swapchain_upscale` — compatible virtual-swapchain upscaling mode.
//
// When `scale_mode=swapchain_upscale` is active with `render_scale < 1.0` or `render_resolution`,
// `vkCreateSwapchainKHR` creates the underlying driver swapchain at the native `display_w x display_h`
// extent while allocating memory-backed virtual `VkImage`s of size `render_w x render_h` that are
// handed to the application by `vkGetSwapchainImagesKHR`. At `vkQueuePresentKHR`, the layer
// transitions and upscales the presented virtual swapchain image (`render_w x render_h`) into the
// real swapchain image (`display_w x display_h`) with clean semaphore and layout synchronization.

#pragma once

#include <cstdint>
#include <vector>

#include <vulkan/vulkan.h>

#include "drs_perf_flags.h"
#include "synthesized_upscale.h"

namespace BineShaderMods::SwapchainUpscale {

namespace detail {
bool ActiveSlow();
} // namespace detail

/// Whether `scale_mode=swapchain_upscale` is active.
inline bool Active() {
    if (DrsPerf::BindPassFastR4()) {
        const int8_t sm =
            FramePipeline::Synthesized::detail::g_scale_mode.load(std::memory_order_relaxed);
        if (__builtin_expect(
                sm >= 0 && sm != static_cast<int8_t>(
                                     FramePipeline::Synthesized::ScaleMode::kSwapchainUpscale),
                1)) {
            return false;
        }
    }
    return detail::ActiveSlow();
}

void NoteQueue(VkQueue queue, uint32_t queue_family);

VkResult CreateSwapchainKHR(VkDevice device, const VkSwapchainCreateInfoKHR* info,
                            const VkAllocationCallbacks* allocator, VkSwapchainKHR* swapchain);
void DestroySwapchainKHR(VkDevice device, VkSwapchainKHR swapchain,
                         const VkAllocationCallbacks* allocator);
VkResult GetSwapchainImagesKHR(VkDevice device, VkSwapchainKHR swapchain, uint32_t* count,
                               VkImage* images);

void NoteImageView(VkImageView view, const VkImageViewCreateInfo* info);
void ForgetImageView(VkImageView view);

bool AdjustRenderPassCreateInfo(VkRenderPassCreateInfo* info,
                                std::vector<VkAttachmentDescription>* attachments,
                                std::vector<VkSubpassDescription>* subpasses,
                                std::vector<std::vector<VkAttachmentReference>>* color_refs,
                                std::vector<std::vector<VkAttachmentReference>>* resolve_refs,
                                std::vector<std::vector<VkAttachmentReference>>* input_refs,
                                std::vector<VkAttachmentReference>* depth_refs);
bool AdjustRenderPassCreateInfo2(VkRenderPassCreateInfo2* info,
                                 std::vector<VkAttachmentDescription2>* attachments,
                                 std::vector<VkSubpassDescription2>* subpasses,
                                 std::vector<std::vector<VkAttachmentReference2>>* color_refs,
                                 std::vector<std::vector<VkAttachmentReference2>>* resolve_refs,
                                 std::vector<std::vector<VkAttachmentReference2>>* input_refs,
                                 std::vector<VkAttachmentReference2>* depth_refs);
void NoteRenderPass(VkRenderPass pass, const VkRenderPassCreateInfo* info);
void NoteRenderPass2(VkRenderPass pass, const VkRenderPassCreateInfo2* info);
void ForgetRenderPass(VkRenderPass pass);

bool AdjustGraphicsPipelineCreateInfos(
    VkDevice device, uint32_t count, VkGraphicsPipelineCreateInfo* infos,
    std::vector<VkPipelineViewportStateCreateInfo>* vp_states,
    std::vector<std::vector<VkViewport>>* scaled_viewports,
    std::vector<std::vector<VkRect2D>>* scaled_scissors);

void AdjustFramebufferCreateInfo(VkDevice device, VkFramebufferCreateInfo* info);
void AdjustRenderPassBeginInfo(VkCommandBuffer cmd, VkRenderPassBeginInfo* info);
void AfterBeginRenderPass(VkCommandBuffer cmd);
void EndRenderPass(VkCommandBuffer cmd);
void AdjustRenderingInfo(VkCommandBuffer cmd, VkRenderingInfo* info);
void AfterBeginRendering(VkCommandBuffer cmd);
void EndRendering(VkCommandBuffer cmd);

void CmdSetViewport(VkCommandBuffer cmd, uint32_t first, uint32_t count,
                    const VkViewport* viewports);
void CmdSetScissor(VkCommandBuffer cmd, uint32_t first, uint32_t count, const VkRect2D* scissors);
void CmdSetViewportWithCount(VkCommandBuffer cmd, uint32_t count, const VkViewport* viewports,
                             bool ext);
void CmdSetScissorWithCount(VkCommandBuffer cmd, uint32_t count, const VkRect2D* scissors,
                            bool ext);

void BeginCommandBuffer(VkCommandBuffer cmd);
void ResetCommandBuffer(VkCommandBuffer cmd);
void ForgetCommandBuffer(VkCommandBuffer cmd);
void NoteCommandBuffers(VkCommandPool pool, uint32_t count, const VkCommandBuffer* buffers);
void ReleaseCommandBuffers(VkCommandPool pool, uint32_t count, const VkCommandBuffer* buffers);
void ResetCommandPool(VkCommandPool pool);
void ForgetCommandPool(VkCommandPool pool);

void NotePipelineBarrier(VkCommandBuffer cmd, uint32_t count, VkImageMemoryBarrier* barriers);
/// Copies `info->pImageMemoryBarriers` into `storage`, rewrites virtual swapchain layouts from
/// PRESENT_SRC_KHR to the layer-tracked layout (and to TRANSFER_SRC_OPTIMAL when transitioning to
/// PRESENT_SRC_KHR), points `info` at `storage` when anything changed, and returns whether the
/// driver must be called with the rewritten info.
bool RewriteDependencyInfo(VkDependencyInfo* info, std::vector<VkImageMemoryBarrier2>* storage);

VkResult QueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* info);

void ForgetDevice(VkDevice device);
void Reset();

} // namespace BineShaderMods::SwapchainUpscale
