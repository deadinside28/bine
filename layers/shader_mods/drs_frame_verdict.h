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

#include <atomic>
#include <cstdint>

#include <vulkan/vulkan.h>

#include "drs_profile.h"

namespace BineShaderMods::DrsViewport::Verdict {

namespace detail {
extern std::atomic<uint32_t> g_vetoed_device_count;
bool VetoedSlow(VkDevice device);
} // namespace detail

enum class Reason {
    MrtBoundary = 0,
    IneligibleChainBreak = 1,
    BlindConsumer = 2,
    BoundaryFailed = 3,
    /// Full-resolution and DRS-scaled content met in one frame (see DrsViewport::MixedKind).
    MixedResolution = 4,
    /// Heap mode is active on the device, but a pipeline uses unsupported sampled-image mappings.
    HeapUnsupported = 5,
};

void NoteUnresolved(VkDevice device, Reason reason, uint32_t w, uint32_t h, VkFormat fmt);
void NotePermanentDisable(VkDevice device, Reason reason, uint32_t arg0 = 0, uint32_t arg1 = 0);
inline bool AnyVetoedFast() noexcept {
    return DrsProfile::ForceOff() ||
           detail::g_vetoed_device_count.load(std::memory_order_relaxed) != 0;
}

inline bool Vetoed(VkDevice device) {
    if (DrsProfile::ForceOff()) {
        return device != VK_NULL_HANDLE;
    }
    if (device == VK_NULL_HANDLE ||
        detail::g_vetoed_device_count.load(std::memory_order_acquire) == 0) {
        return false;
    }
    return detail::VetoedSlow(device);
}
/// The active veto is a MixedResolution one (held while persistent full-resolution images are
/// still sampled, see NoteMixedPersistentSeen).
bool VetoedForMixed(VkDevice device);
/// During a MixedResolution veto: this frame sampled a persistent full-resolution scene image.
void NoteMixedPersistentSeen(VkDevice device);
void OnPresent(VkDevice device, bool upscaled, bool had_drs_scene, uint32_t last_w = 0,
               uint32_t last_h = 0, VkFormat last_fmt = VK_FORMAT_UNDEFINED,
               bool passive_3d_scene_returned = false);
void OnSwapchainChanged(VkDevice device, uint32_t width, uint32_t height);
void GetSummary(VkDevice device, bool* out_vetoed, uint32_t* out_veto_remaining,
                uint32_t* out_next_duration, const char** out_reason);
void ClearDevice(VkDevice device);

} // namespace BineShaderMods::DrsViewport::Verdict
