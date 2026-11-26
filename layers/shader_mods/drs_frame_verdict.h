// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: fail-safe frame verdict for `scale_mode=drs_viewport`.
//
// Tracks unresolved DRS conditions (MRT boundaries without a following single-target resolve,
// ineligible mid-chain color formats, blind descriptor consumers, or pre-UI boundary failures)
// and temporarily vetoes DRS compression on the device so at most one frame can be broken instead
// of rendering a persistently corrupted 3D scene.

#pragma once

#include <cstdint>

#include <vulkan/vulkan.h>

namespace BineShaderMods::DrsViewport::Verdict {

enum class Reason {
    MrtBoundary = 0,
    IneligibleChainBreak = 1,
    BlindConsumer = 2,
    BoundaryFailed = 3,
};

void NoteUnresolved(VkDevice device, Reason reason, uint32_t w, uint32_t h, VkFormat fmt);
bool Vetoed(VkDevice device);
void OnPresent(VkDevice device, bool upscaled, bool had_drs_scene, uint32_t last_w = 0,
               uint32_t last_h = 0, VkFormat last_fmt = VK_FORMAT_UNDEFINED,
               bool passive_3d_scene_returned = false);
void OnSwapchainChanged(VkDevice device, uint32_t width, uint32_t height);
void GetSummary(VkDevice device, bool* out_vetoed, uint32_t* out_veto_remaining,
                uint32_t* out_next_duration, const char** out_reason);
void ClearDevice(VkDevice device);

} // namespace BineShaderMods::DrsViewport::Verdict
