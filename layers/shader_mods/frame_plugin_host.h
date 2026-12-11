// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: the frame plugin host (frame_plugin.h, frame_contract.h). It loads one
// external .so named by BINE_FRAME_PIPELINE_PLUGIN, checks its ABI (struct_size, abi_version) and
// entry point (BineFramePluginGetVtable, with legacy bine_frame_plugin_get_v1 compat fallback),
// calls query_caps/init once, and dispatches the role callback for each intercepted pass.
//
// BINE_FRAME_PLUGIN_MODE=replace|observe|off (default replace when a plugin is named):
//   replace  a BINE_FRAME_EVAL_EXECUTED pass suppresses the game's dispatch/draw
//   observe  the plugin still sees the contract but the game's pass always runs; the layer cannot
//            undo commands an observe plugin records, so it must record none
//   off      the plugin is not loaded; an unknown value is logged and treated as off
// BINE_FRAME_INTERCEPT_ROLES=denoiser,taa,... narrows when the plugin is called; by default the
// roles in its caps decide.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <atomic>

#include "bine/frame_plugin.h"
#include "bine/frame_pipeline_sdk.h"
#include "overlay_model.h"
#include "shader_frames.h"

namespace BineShaderMods::FramePipeline {

namespace detail {
extern std::atomic<int8_t> g_static_plugin_state; ///< -1 uninit, 0 mode=off, 1 no profile path, 2 has profile path
extern std::atomic<bool> g_plugin_failed;
bool RequestedInitSlow();
} // namespace detail

enum class HostStatus {
    kOff,
    kNotLoaded,
    kNotTarget,
    kSkipChannels,
    kObserve,
    kExecuted,
    kFallback,
    kError
};

struct HostResult {
    HostStatus status = HostStatus::kOff;
    bool replace = false;
    std::string plugin; ///< by value: the plugin may be unloaded while the log is being written
};

/// Whether BINE_FRAME_PIPELINE_PLUGIN names a plugin and the mode is not off.
inline bool Requested() {
    if (Overlay::SuppressFramePlugin()) {
        return false;
    }
    const int8_t st = detail::g_static_plugin_state.load(std::memory_order_relaxed);
    if (st < 0) {
        return detail::RequestedInitSlow();
    }
    if (st == 0 || detail::g_plugin_failed.load(std::memory_order_relaxed)) {
        return false;
    }
    if (const char* rt = Overlay::RuntimePluginPath(); rt != nullptr) {
        return rt[0] != '\0';
    }
    return st == 2;
}

/// "replace", "observe" or "off" (BINE_FRAME_PLUGIN_MODE).
const char* ModeName();

/// BINE_FRAME_INTERCEPT_ROLES (or all roles when unset).
bine_frame_role_bits_t InterceptRoles();
bool RoleAllowed(bine_frame_role_bits_t role);

/// Loads the configured plugin library (without init/query_caps) and returns any Vulkan instance
/// extensions requested via query_required_vk_extensions, if the vtable provides it.
void QueryRequiredInstanceExtensions(std::vector<const char*>* out_exts);

/// Loads the configured plugin library (without init/query_caps) and returns any Vulkan device
/// extensions requested via query_required_vk_extensions, if the vtable provides it.
void QueryRequiredDeviceExtensions(VkPhysicalDevice physical, std::vector<const char*>* out_exts);

/// Returns true once per frame if an UPSCALER or TAA plugin executed on `device` with
/// desc.inputs.sharpness > 0.0f, so the Present-stage RCAS pass can skip double sharpening.
bool ConsumeUpscalerSharpnessApplied(VkDevice device);

/// Loads the plugin on first use, applies caps/required-channel checks, calls evaluate().
HostResult Evaluate(const Frames::FrameDeviceInfo& device, VkCommandBuffer command_buffer,
                    const bine_frame_contract_t& contract);

const char* StatusName(HostStatus status);

/// Calls shutdown() and dlclose(); a later use loads the plugin again.
void ResetPlugin();

/// Calls shutdown() when the plugin instance runs on `device` and clears a failed load/init, so
/// shutdown's vkDestroy* calls still see a live VkDevice (Frames::ForgetDevice runs before the
/// driver destroys it) and a later device can try again.
void ForgetDevice(VkDevice device);

/// Updates per-frame diagnostic capture metadata (VS jitter push, jitter mode, camera source)
/// forwarded to an upscaler plugin if it exports `BineUpscalerSetCaptureMeta`.
void SetCaptureMeta(float vs_jitter_ndc_x, float vs_jitter_ndc_y, float vs_jitter_px_x,
                    float vs_jitter_px_y, const char* jitter_mode, const char* camera_source,
                    uint32_t y_flipped);

/// Notifies the loaded upscaler plugin after vkQueuePresentKHR so one-shot captures can flush.
void OnPresent(VkDevice device);

} // namespace BineShaderMods::FramePipeline
