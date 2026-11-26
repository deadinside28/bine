// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: the Insert menu's Vulkan pass and the sharpness compute pass
// (overlay_render.h).
//
// The overlay never touches the game's command buffers. In vkQueuePresentKHR the layer records
// its own command buffer, submits it on the device's graphics queue waiting on the game's present
// semaphores, signals a layer-owned semaphore and lets the caller present while waiting on that
// semaphore. The swapchain image is transitioned PRESENT_SRC -> TRANSFER_SRC/COLOR_ATTACHMENT and
// back to PRESENT_SRC; the game's render pass and queue submission are untouched.
//
// Sharpness reads the already-upscaled swapchain image through a storage buffer (the swapchain
// storage-image format is not part of the surface contract), runs an RCAS-like 5-tap compute
// shader and writes the result back. Without COLOR_ATTACHMENT/TRANSFER_SRC/TRANSFER_DST usage or
// for non-32-bit swapchain formats the menu reports "sharpness unavailable" instead of guessing.

#pragma once

#include <cstdint>

#include <vulkan/vulkan.h>

namespace BineShaderMods::Overlay {

/// Records the app-created swapchain (format/extent/usage/images are needed at present time).
void NoteSwapchain(VkDevice device, const VkSwapchainCreateInfoKHR* info,
                   VkSwapchainKHR swapchain);

/// Records which device/family a queue belongs to: vkQueuePresentKHR may be called on a queue other
/// than the one the layer's command pool was created for, and submitting across families is invalid.
void NoteQueue(VkQueue queue, VkDevice device, uint32_t queue_family);
void NoteSwapchainImages(VkSwapchainKHR swapchain, uint32_t count, const VkImage* images);
void ForgetSwapchain(VkDevice device, VkSwapchainKHR swapchain);
void ForgetDevice(VkDevice device);

/// vkQueuePresentKHR for a real game swapchain. Resolves the image from NoteSwapchain/Images,
/// draws the menu and/or applies sharpness when requested, then always calls next_present.
VkResult Present(VkQueue queue, const VkPresentInfoKHR* info, PFN_vkQueuePresentKHR next_present);

/// vkQueuePresentKHR for scale_mode=swapchain_upscale, where the caller already resolved the real
/// (display-sized) image behind the virtual swapchain.
VkResult PresentImage(VkQueue queue, const VkPresentInfoKHR* info, VkImage image, VkFormat format,
                      uint32_t width, uint32_t height, VkImageUsageFlags usage,
                      VkSwapchainKHR swapchain, PFN_vkQueuePresentKHR next_present);

/// Last frame-plugin/evaluate status for the menu's status block (frame_plugin_host.h enum value).
void NotePluginStatus(int status);
/// Last render/display extents observed by synthesized_upscale.cpp.
void NoteExtents(uint32_t render_width, uint32_t render_height, uint32_t display_width,
                 uint32_t display_height);

/// Live DRS state updated once per present when scale_mode=drs_viewport is active.
void NoteDrsStatus(bool active, bool vetoed, uint32_t veto_remaining, const char* veto_reason,
                   uint32_t drs_passes, uint32_t patched_shaders, bool upscaled);

} // namespace BineShaderMods::Overlay
