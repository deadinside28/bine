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
void OnPresent(VkDevice device, bool upscaled, bool had_drs_scene);
void ClearDevice(VkDevice device);

} // namespace BineShaderMods::DrsViewport::Verdict
