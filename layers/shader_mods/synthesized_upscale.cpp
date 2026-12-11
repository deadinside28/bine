// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: Scenario 4 split-resolution helpers (synthesized_upscale.h).

#include "synthesized_upscale.h"
#include "drs_perf_flags.h"
#include "drs_profile.h"

#include "shader_roles.h"
#include "layer_state.h"
#include "implicit_profile.h"
#include "overlay_model.h"

#include <array>
#include <vector>
#include <unordered_map>
#include <string>
#include <mutex>
#include <shared_mutex>
#include <map>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <atomic>
#include <algorithm>

namespace BineShaderMods::FramePipeline::Synthesized {

namespace {

thread_local bool drs_pre_ui_insertion = false;
std::atomic<uint32_t> drs_patched_shaders{0};

struct DeviceDrsTelemetry {
    bool upscaled_current = false;
    uint64_t upscaled_frame = UINT64_MAX;
    uint32_t passes_in_frame = 0;
};

struct DrsTelemetryRegistry {
    std::shared_mutex mutex;
    std::unordered_map<VkDevice, DeviceDrsTelemetry> per_device;
    DeviceDrsTelemetry fallback;
};

DrsTelemetryRegistry& GetDrsTelemetry() {
    static DrsTelemetryRegistry registry;
    return registry;
}

} // namespace

void SetDrsPreUiInsertion(bool active) { drs_pre_ui_insertion = active; }
bool IsDrsPreUiInsertion() { return drs_pre_ui_insertion; }
namespace {
std::atomic<uint32_t> g_up_seq{0};
std::atomic<VkDevice> g_last_up_dev{VK_NULL_HANDLE};
std::atomic<uint64_t> g_last_up_frame{0};
std::atomic<uint8_t> g_last_up_active{2}; // 2 = invalid sentinel
std::atomic<uint32_t> g_passes_seq{0};
std::atomic<VkDevice> g_last_passes_dev{VK_NULL_HANDLE};
std::atomic<uint64_t> g_last_passes_word{UINT64_MAX};
} // namespace

void SetDrsUpscaledInFrame(bool active, uint64_t frame, VkDevice device) {
    const uint8_t act_val = active ? 1u : 0u;
    if (DrsPerf::BindPassFastR4() && device != VK_NULL_HANDLE) {
        const uint32_t s1 = g_up_seq.load(std::memory_order_acquire);
        if ((s1 & 1u) == 0 && s1 != 0 &&
            g_last_up_dev.load(std::memory_order_relaxed) == device &&
            g_last_up_frame.load(std::memory_order_relaxed) == frame &&
            g_last_up_active.load(std::memory_order_relaxed) == act_val) {
            std::atomic_thread_fence(std::memory_order_acquire);
            if (g_up_seq.load(std::memory_order_relaxed) == s1) {
                return;
            }
        }
    }
    DrsTelemetryRegistry& reg = GetDrsTelemetry();
    std::scoped_lock guard{reg.mutex};
    reg.fallback.upscaled_current = active;
    reg.fallback.upscaled_frame = frame;
    const uint32_t cur_s = g_up_seq.load(std::memory_order_relaxed);
    g_up_seq.store(cur_s + 1u, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    if (device != VK_NULL_HANDLE) {
        DeviceDrsTelemetry& dt = reg.per_device[device];
        dt.upscaled_current = active;
        dt.upscaled_frame = frame;
        g_last_up_dev.store(device, std::memory_order_relaxed);
        g_last_up_frame.store(frame, std::memory_order_relaxed);
        g_last_up_active.store(act_val, std::memory_order_relaxed);
    } else {
        if (!active && frame == UINT64_MAX) {
            for (auto& [dev, dt] : reg.per_device) {
                dt.upscaled_current = false;
                dt.upscaled_frame = UINT64_MAX;
            }
        }
        g_last_up_active.store(2, std::memory_order_relaxed);
        g_last_up_dev.store(VK_NULL_HANDLE, std::memory_order_relaxed);
    }
    uint32_t next_s = cur_s + 2u;
    if (next_s == 0u) next_s = 2u;
    g_up_seq.store(next_s, std::memory_order_release);
}
bool IsDrsUpscaledInFrame(uint64_t frame, VkDevice device) {
    if (DrsPerf::BindPassFastR5() && device != VK_NULL_HANDLE) {
        const uint32_t s1 = g_up_seq.load(std::memory_order_acquire);
        if ((s1 & 1u) == 0 && s1 != 0) {
            const VkDevice cdev = g_last_up_dev.load(std::memory_order_relaxed);
            const uint64_t cframe = g_last_up_frame.load(std::memory_order_relaxed);
            const uint8_t cact = g_last_up_active.load(std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_acquire);
            if (g_up_seq.load(std::memory_order_relaxed) == s1 && cdev == device && cact != 2u) {
                return (cact != 0u) || (cframe == frame);
            }
        }
    }
    DrsTelemetryRegistry& reg = GetDrsTelemetry();
    std::shared_lock guard{reg.mutex};
    if (device != VK_NULL_HANDLE) {
        const auto it = reg.per_device.find(device);
        if (it != reg.per_device.end()) {
            return it->second.upscaled_current || it->second.upscaled_frame == frame;
        }
    }
    return reg.fallback.upscaled_current || reg.fallback.upscaled_frame == frame;
}
void SetDrsPatchedShaders(uint32_t count) {
    drs_patched_shaders.store(count, std::memory_order_relaxed);
}
uint32_t DrsPatchedShaders() { return drs_patched_shaders.load(std::memory_order_relaxed); }
void SetDrsPassesInFrame(uint32_t count, VkDevice device) {
    if (DrsPerf::BindPassFastR4() && device != VK_NULL_HANDLE) {
        const uint32_t s1 = g_passes_seq.load(std::memory_order_acquire);
        if ((s1 & 1u) == 0 && s1 != 0 &&
            g_last_passes_dev.load(std::memory_order_relaxed) == device &&
            g_last_passes_word.load(std::memory_order_relaxed) == count) {
            std::atomic_thread_fence(std::memory_order_acquire);
            if (g_passes_seq.load(std::memory_order_relaxed) == s1) {
                return;
            }
        }
    }
    DrsTelemetryRegistry& reg = GetDrsTelemetry();
    std::scoped_lock guard{reg.mutex};
    reg.fallback.passes_in_frame = count;
    const uint32_t cur_s = g_passes_seq.load(std::memory_order_relaxed);
    g_passes_seq.store(cur_s + 1u, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    if (device != VK_NULL_HANDLE) {
        reg.per_device[device].passes_in_frame = count;
        g_last_passes_dev.store(device, std::memory_order_relaxed);
        g_last_passes_word.store(count, std::memory_order_relaxed);
    } else {
        if (count == 0) {
            for (auto& [dev, dt] : reg.per_device) {
                dt.passes_in_frame = 0;
            }
        }
        g_last_passes_word.store(UINT64_MAX, std::memory_order_relaxed);
        g_last_passes_dev.store(VK_NULL_HANDLE, std::memory_order_relaxed);
    }
    uint32_t next_s = cur_s + 2u;
    if (next_s == 0u) next_s = 2u;
    g_passes_seq.store(next_s, std::memory_order_release);
}
uint32_t DrsPassesInFrame(VkDevice device) {
    if (DrsPerf::BindPassFastR5() && device != VK_NULL_HANDLE) {
        const uint32_t s1 = g_passes_seq.load(std::memory_order_acquire);
        if ((s1 & 1u) == 0 && s1 != 0) {
            const VkDevice cdev = g_last_passes_dev.load(std::memory_order_relaxed);
            const uint64_t cword = g_last_passes_word.load(std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_acquire);
            if (g_passes_seq.load(std::memory_order_relaxed) == s1 && cdev == device &&
                cword != UINT64_MAX) {
                return static_cast<uint32_t>(cword);
            }
        }
    }
    DrsTelemetryRegistry& reg = GetDrsTelemetry();
    std::shared_lock guard{reg.mutex};
    if (device != VK_NULL_HANDLE) {
        const auto it = reg.per_device.find(device);
        if (it != reg.per_device.end()) {
            return it->second.passes_in_frame;
        }
    }
    return reg.fallback.passes_in_frame;
}

namespace {

struct SynthesizedFrameState {
    std::mutex mutex;
    uint64_t upscaled_frame = UINT64_MAX;
    VkCommandBuffer upscaled_buffer = VK_NULL_HANDLE;
};

SynthesizedFrameState& GetSynthesizedFrameState() {
    static SynthesizedFrameState state;
    return state;
}

} // namespace

void NoteUpscaleExecuted(uint64_t frame, VkCommandBuffer command_buffer) {
    SynthesizedFrameState& state = GetSynthesizedFrameState();
    std::scoped_lock guard{state.mutex};
    state.upscaled_frame = frame;
    state.upscaled_buffer = command_buffer;
}

bool UpscaleExecutedInFrame(uint64_t frame, VkCommandBuffer command_buffer) {
    SynthesizedFrameState& state = GetSynthesizedFrameState();
    std::scoped_lock guard{state.mutex};
    return state.upscaled_frame == frame && state.upscaled_buffer == command_buffer;
}

namespace {

using Frames::FrameImage;
using Frames::FrameInterceptInput;
using Frames::FrameUniform;

const char* ProfileOrEnv(const char* env, const char* key) {
    return ImplicitProfile::Lookup(env, key);
}

bool Equals(const char* value, const char* literal) {
    return value != nullptr && std::strcmp(value, literal) == 0;
}

bool ParseResolution(const char* text, uint32_t* width, uint32_t* height) {
    if (text == nullptr || text[0] == '\0') {
        return false;
    }
    unsigned int w = 0;
    unsigned int h = 0;
    if (std::sscanf(text, "%ux%u", &w, &h) != 2 || w == 0 || h == 0) {
        return false;
    }
    *width = w;
    *height = h;
    return true;
}

bool ParseUbo(const char* text, uint32_t* set, uint32_t* binding, uint32_t* offset) {
    if (text == nullptr || text[0] == '\0' || Equals(text, "auto")) {
        return false;
    }
    unsigned int s = 0;
    unsigned int b = 0;
    unsigned int o = 0;
    const int fields = std::sscanf(text, "%u:%u:%u", &s, &b, &o);
    if (fields < 2) {
        return false;
    }
    *set = s;
    *binding = b;
    *offset = fields >= 3 ? o : 0;
    return true;
}

bool IsColorImage(const FrameImage& image) {
    return image.width != 0 && image.height != 0 &&
           !IsDepthFormat(static_cast<uint32_t>(image.format));
}

} // namespace

namespace {

struct PassTracker {
    std::mutex mutex;
    uint64_t frame = UINT64_MAX;
    bool ui_seen = false;         ///< ui_2d at display resolution, or a swapchain target
    bool ui_at_render = false;    ///< ui_2d at render resolution (part of the low-res input)
};

PassTracker& GetPassTracker() {
    static PassTracker tracker;
    return tracker;
}

bool DisplayUiSeen(uint64_t frame) {
    PassTracker& tracker = GetPassTracker();
    std::scoped_lock guard{tracker.mutex};
    return tracker.frame == frame && tracker.ui_seen;
}

bool IsUiRole(const FrameInterceptInput& input) {
    if (input.roles.empty()) {
        return false;
    }
    // Only the primary role matters: a tonemap/composite pass often carries a weak secondary
    // ui_2d guess (the shader samples a texture and writes a full-screen quad) and must stay a
    // candidate, while an actual HUD pass lists ui_2d first.
    return input.roles[0].role == "ui_2d";
}

uint32_t PassWidth(const FrameInterceptInput& input) {
    if (input.width != 0) {
        return input.width;
    }
    uint32_t width = 0;
    for (const FrameImage& image : input.colors) {
        width = std::max(width, image.width);
    }
    return width;
}

uint32_t PassHeight(const FrameInterceptInput& input) {
    if (input.height != 0) {
        return input.height;
    }
    uint32_t height = 0;
    for (const FrameImage& image : input.colors) {
        height = std::max(height, image.height);
    }
    return height;
}

/// A UI pass is native only when it covers (nearly) the display target. A 1920x1080 HUD in a
/// 2560x1080 frame is at the render/scene resolution and the game's own composite scales it; the
/// layer inserting an upscaler there does not make the HUD worse than the game's bilinear scale.
bool UiAtDisplayResolution(const FrameInterceptInput& input) {
    const uint32_t display_w = input.swapchain_width;
    const uint32_t display_h = input.swapchain_height;
    if (display_w == 0 || display_h == 0) {
        return false;
    }
    const uint64_t width = PassWidth(input);
    const uint64_t height = PassHeight(input);
    return width * 8u >= static_cast<uint64_t>(display_w) * 7u &&
           height * 8u >= static_cast<uint64_t>(display_h) * 7u;
}

void NotePassImpl(const FrameInterceptInput& input) {
    PassTracker& tracker = GetPassTracker();
    std::scoped_lock guard{tracker.mutex};
    if (tracker.frame != input.frame) {
        tracker.frame = input.frame;
        tracker.ui_seen = false;
        tracker.ui_at_render = false;
    }
    if (input.swapchain_target) {
        tracker.ui_seen = true;
    }
    if (IsUiRole(input) || input.swapchain_target) {
        if (UiAtDisplayResolution(input) || input.swapchain_target) {
            tracker.ui_seen = true;
        } else if (PassWidth(input) != 0 && PassHeight(input) != 0) {
            tracker.ui_at_render = true;
        }
    }
}

} // namespace

void NotePass(const FrameInterceptInput& input) { NotePassImpl(input); }

namespace detail {
std::atomic<int8_t> g_scale_mode{-1};
std::atomic<int8_t> g_configured_by_profile{-1};
std::atomic<int8_t> g_configured_jitter_mode{-1};

ScaleMode GetScaleModeSlow() {
    const int8_t cur = g_scale_mode.load(std::memory_order_acquire);
    if (cur >= 0) {
        return static_cast<ScaleMode>(cur);
    }
    ScaleMode mode = ScaleMode::kNativeSplit;
    const char* value = ProfileOrEnv("BINE_SCALE_MODE", "scale_mode");
    if (value == nullptr || value[0] == '\0' || Equals(value, "native_split")) {
        mode = ScaleMode::kNativeSplit;
    } else if (Equals(value, "drs_viewport")) {
        mode = ScaleMode::kDrsViewport;
    } else if (Equals(value, "swapchain_upscale")) {
        mode = ScaleMode::kSwapchainUpscale;
    } else {
        Log("bine-shader-mods: unknown scale_mode=%s, falling back to native_split\n", value);
        mode = ScaleMode::kNativeSplit;
    }
    g_scale_mode.store(static_cast<int8_t>(mode), std::memory_order_release);
    return mode;
}

bool ConfiguredByProfileSlow() {
    const int8_t cur = g_configured_by_profile.load(std::memory_order_acquire);
    if (cur >= 0) {
        return cur != 0;
    }
    bool configured = false;
    if (GetScaleMode() != ScaleMode::kNativeSplit) {
        configured = true;
    } else {
        const char* role = ProfileOrEnv("BINE_UPSCALER_ROLE", "upscaler_role");
        if (role != nullptr &&
            (Equals(role, "synthesized") || Equals(role, "layer") || Equals(role, "on") ||
             Equals(role, "1"))) {
            configured = true;
        } else {
            const char* scenario = ProfileOrEnv("BINE_FRAME_SCENARIO_HINT", "scenario");
            configured = scenario != nullptr && (Equals(scenario, "synthesized") ||
                                                 Equals(scenario, "synthesized_layer"));
        }
    }
    g_configured_by_profile.store(configured ? 1 : 0, std::memory_order_release);
    return configured;
}

uint8_t ConfiguredJitterModeSlow() {
    const int8_t cur = g_configured_jitter_mode.load(std::memory_order_acquire);
    if (cur >= 0) {
        return static_cast<uint8_t>(cur);
    }
    JitterMode mode = JitterMode::kNone;
    const char* value = ProfileOrEnv("BINE_UPSCALER_JITTER_MODE", "jitter_mode");
    if (value != nullptr) {
        if (Equals(value, "viewport")) {
            mode = JitterMode::kViewport;
        } else if (Equals(value, "projection")) {
            mode = JitterMode::kProjection;
        } else if (Equals(value, "projection_cpu")) {
            mode = JitterMode::kProjectionCpu;
        }
    }
    g_configured_jitter_mode.store(static_cast<int8_t>(mode), std::memory_order_release);
    return static_cast<uint8_t>(mode);
}
} // namespace detail

const char* ScaleModeName(ScaleMode mode) {
    switch (mode) {
    case ScaleMode::kDrsViewport:
        return "drs_viewport";
    case ScaleMode::kSwapchainUpscale:
        return "swapchain_upscale";
    default:
        return "native_split";
    }
}

float RenderScale() {
    static const float configured = [] {
        const char* value = ProfileOrEnv("BINE_RENDER_SCALE", "render_scale");
        if (value == nullptr || value[0] == '\0') {
            return 0.0f;
        }
        char* end = nullptr;
        const float parsed = std::strtof(value, &end);
        if (end == value || !std::isfinite(parsed) || parsed < 0.25f || parsed > 1.0f) {
            Log("bine-shader-mods: invalid render_scale=%s (expected 0.25..1.0), ignored\n",
                value);
            return 0.0f;
        }
        return parsed;
    }();
    // The Insert menu's preset is a live override; the profile value stays authoritative until the
    // user changes it (overlay=0 or a closed menu keeps the configured value).
    const float runtime = Overlay::RuntimeRenderScale();
    return runtime > 0.0f ? runtime : configured;
}

uint32_t ScaledEven(uint32_t display_dim, float scale) {
    if (display_dim == 0) {
        return 0;
    }
    if (scale <= 0.0f || scale >= 1.0f) {
        return display_dim;
    }
    const long rounded = std::lround(static_cast<double>(display_dim) * static_cast<double>(scale));
    if (rounded <= 2) {
        return 2;
    }
    const uint32_t even = static_cast<uint32_t>(rounded) & ~1u;
    return even >= 2 ? even : 2;
}

bool ExplicitRenderResolution(uint32_t* width, uint32_t* height) {
    struct CachedRes {
        bool valid = false;
        uint32_t w = 0;
        uint32_t h = 0;
    };
    static const CachedRes cached = [] {
        CachedRes r;
        r.valid = ParseResolution(ProfileOrEnv("BINE_RENDER_RESOLUTION", "render_resolution"),
                                  &r.w, &r.h);
        return r;
    }();
    if (!cached.valid) {
        return false;
    }
    if (width != nullptr) *width = cached.w;
    if (height != nullptr) *height = cached.h;
    return true;
}

bool ExplicitDisplayResolution(uint32_t* width, uint32_t* height) {
    struct CachedRes {
        bool valid = false;
        uint32_t w = 0;
        uint32_t h = 0;
    };
    static const CachedRes cached = [] {
        CachedRes r;
        r.valid = ParseResolution(ProfileOrEnv("BINE_DISPLAY_RESOLUTION", "display_resolution"),
                                  &r.w, &r.h);
        return r;
    }();
    if (!cached.valid) {
        return false;
    }
    if (width != nullptr) *width = cached.w;
    if (height != nullptr) *height = cached.h;
    return true;
}



bool UiBypass() {
    static const bool bypass = [] {
        const char* value = ProfileOrEnv("BINE_UPSCALER_UI_BYPASS", "ui_bypass");
        return value == nullptr || value[0] == '\0' || !Equals(value, "0");
    }();
    return bypass;
}

bool TemporalBackendConfigured() {
    if (!Active() || Overlay::SuppressFramePlugin()) {
        return false;
    }
    if (Overlay::Enabled() && Overlay::UpscalerChoiceExplicit() &&
        Overlay::Upscaler() != Overlay::UpscalerMode::kExternal) {
        return false;
    }
    const char* overlay_backend = Overlay::Enabled() ? Overlay::HostBackendPath() : nullptr;
    const char* backend =
        overlay_backend != nullptr ? overlay_backend
                                   : ProfileOrEnv("BINE_UPSCALER_BACKEND", "upscaler_backend");
    if (backend == nullptr || backend[0] == '\0') {
        return Overlay::Enabled() && Overlay::Upscaler() == Overlay::UpscalerMode::kExternal;
    }
    return !Equals(backend, "none") && !Equals(backend, "off") && !Equals(backend, "0") &&
           !Equals(backend, "spatial");
}

Extents ResolveExtents(const FrameInterceptInput& input) {
    Extents extents;
    // The render resolution of a Scenario 4 frame is the size of the low-res colour the upscaler
    // reads, not the size of the display pass that follows it. A composite pass often samples its
    // scene through a bindless descriptor the layer cannot resolve; the previous pass's colour
    // attachment (with depth) is then the exact render-sized scene.
    uint64_t smallest = UINT64_MAX;
    uint32_t sampled_w = 0;
    uint32_t sampled_h = 0;
    for (const FrameImage& image : input.sampled) {
        if (!IsColorImage(image)) {
            continue;
        }
        const uint64_t area = static_cast<uint64_t>(image.width) * image.height;
        if (area < smallest) {
            smallest = area;
            sampled_w = image.width;
            sampled_h = image.height;
        }
    }
    uint32_t render_w = sampled_w;
    uint32_t render_h = sampled_h;
    if (input.has_scene_color && IsColorImage(input.scene_color) && !input.is_dispatch) {
        // A graphics composite consumes the previous scene attachment. Other sampled images of
        // the pass may be LUTs, font atlases or history buffers, so the smallest sample must not
        // define the render resolution here (a 64x64 LUT would turn the whole frame into a
        // "scene" and break the aspect or the plugin's colour/depth size check).
        render_w = input.scene_color.width;
        render_h = input.scene_color.height;
    }
    if (render_w == 0 || render_h == 0) {
        render_w = input.width;
        render_h = input.height;
    }
    uint32_t display_w = input.swapchain_width;
    uint32_t display_h = input.swapchain_height;
    if (display_w == 0 || display_h == 0) {
        uint64_t largest = 0;
        for (const FrameImage& image : input.storage) {
            const uint64_t area = static_cast<uint64_t>(image.width) * image.height;
            if (area > largest) {
                largest = area;
                display_w = image.width;
                display_h = image.height;
            }
        }
        for (const FrameImage& image : input.colors) {
            const uint64_t area = static_cast<uint64_t>(image.width) * image.height;
            if (area > largest) {
                largest = area;
                display_w = image.width;
                display_h = image.height;
            }
        }
        if (display_w == 0 || display_h == 0) {
            display_w = input.width;
            display_h = input.height;
        }
    }
    uint32_t override_w = 0;
    uint32_t override_h = 0;
    if (ExplicitDisplayResolution(&override_w, &override_h)) {
        display_w = override_w;
        display_h = override_h;
    } else if (GetScaleMode() == ScaleMode::kDrsViewport && !IsDrsPreUiInsertion()) {
        const uint32_t att_w = !input.colors.empty()
                                   ? input.colors[0].width
                                   : (input.has_depth ? input.depth.width : 0);
        const uint32_t att_h = !input.colors.empty()
                                   ? input.colors[0].height
                                   : (input.has_depth ? input.depth.height : 0);
        const bool is_depth_only = input.colors.empty() && input.has_depth;
        const bool is_pot_cascade =
            is_depth_only && att_w != 0 && att_h != 0 &&
            (((att_h & (att_h - 1)) == 0 && att_w >= att_h && (att_w % att_h) == 0) ||
             ((att_w & (att_w - 1)) == 0 && att_h >= att_w && (att_h % att_w) == 0));
        if (!is_pot_cascade && att_w >= 640 && att_h >= 360 && att_w != att_h &&
            (att_w < display_w || att_h < display_h) &&
            (att_w == display_w || att_h == display_h)) {
            // Letterboxed/pillarboxed scene target inside a wider/taller swapchain (e.g. 1920x1080
            // 3D scene target inside a 2560x1080 swapchain).
            display_w = att_w;
            display_h = att_h;
        }
    }
    uint32_t oversized_storage_w = 0;
    uint32_t oversized_storage_h = 0;
    if (display_w != 0 && display_h != 0) {
        for (const FrameImage& img : input.storage) {
            if (img.width > display_w || img.height > display_h) {
                oversized_storage_w = img.width;
                oversized_storage_h = img.height;
                break;
            }
        }
    }
    const bool drs_shadow_depth =
        GetScaleMode() == ScaleMode::kDrsViewport && !IsDrsPreUiInsertion() &&
        input.colors.empty() && input.has_depth && input.depth.width != 0 &&
        input.depth.height != 0 &&
        ((input.depth.width == input.depth.height &&
          (input.depth.width & (input.depth.width - 1)) == 0) ||
         (((input.depth.height & (input.depth.height - 1)) == 0 &&
           input.depth.width >= input.depth.height &&
           (input.depth.width % input.depth.height) == 0) ||
          ((input.depth.width & (input.depth.width - 1)) == 0 &&
           input.depth.height >= input.depth.width &&
           (input.depth.height % input.depth.width) == 0)) ||
         (display_w != 0 && display_h != 0 && input.depth.width < display_w &&
          input.depth.height < display_h));
    const bool drs_oversized_target =
        GetScaleMode() == ScaleMode::kDrsViewport && !IsDrsPreUiInsertion() && display_w != 0 &&
        display_h != 0 &&
        ((!input.colors.empty() &&
          (input.colors[0].width > display_w || input.colors[0].height > display_h)) ||
         (input.colors.empty() && input.has_depth &&
          (input.depth.width > display_w || input.depth.height > display_h)) ||
         (oversized_storage_w != 0 && oversized_storage_h != 0));
    const bool drs_post_upscale =
        GetScaleMode() == ScaleMode::kDrsViewport && !IsDrsPreUiInsertion() &&
        (IsDrsUpscaledInFrame(input.frame, input.device.device) || drs_oversized_target ||
         drs_shadow_depth);
    if (drs_post_upscale) {
        // After the DRS upscaler ran in this frame (or for oversized/shadow non-DRS targets),
        // passes run at 1:1 native target resolution.
        if (drs_oversized_target || drs_shadow_depth) {
            uint32_t target_w = display_w;
            uint32_t target_h = display_h;
            if (!input.colors.empty()) {
                target_w = input.colors[0].width;
                target_h = input.colors[0].height;
            } else if (input.has_depth && input.depth.width != 0 && input.depth.height != 0) {
                target_w = input.depth.width;
                target_h = input.depth.height;
            } else if (oversized_storage_w != 0 && oversized_storage_h != 0) {
                target_w = oversized_storage_w;
                target_h = oversized_storage_h;
            }
            display_w = target_w;
            display_h = target_h;
        }
        render_w = display_w;
        render_h = display_h;
    } else if (ExplicitRenderResolution(&override_w, &override_h)) {
        render_w = override_w;
        render_h = override_h;
    } else if (const float scale = RenderScale();
               scale > 0.0f && scale < 1.0f && display_w != 0 && display_h != 0) {
        render_w = ScaledEven(display_w, scale);
        render_h = ScaledEven(display_h, scale);
    }
    if (render_w == 0 || render_h == 0 || display_w == 0 || display_h == 0) {
        return Extents{};
    }
    extents.render_width = render_w;
    extents.render_height = render_h;
    extents.display_width = display_w;
    extents.display_height = display_h;
    extents.split = render_w < display_w || render_h < display_h;
    return extents;
}

namespace {

/// Shared role/UI checks. `primary` is the strongest role of the pass; a real upscaler/TAA/
/// denoiser role means the game already has a pass for it and the synthesized layer must not
/// relabel it.
bool RejectByRole(const FrameInterceptInput& input, std::string* reason) {
    if (IsUiRole(input) && UiBypass()) {
        *reason = "primary role ui_2d";
        return true;
    }
    for (const RoleVerdict& role : input.roles) {
        if (role.role == "upscaler" || role.role == "compute_upscaler" || role.role == "taa" ||
            role.role == "denoiser") {
            *reason = "real upscaler/taa/denoiser role";
            return true;
        }
    }
    return false;
}

bool WritesLargerThan(const FrameInterceptInput& input, const Extents& extents,
                      std::string* reason) {
    for (const FrameImage& image : input.colors) {
        if (image.width > extents.render_width || image.height > extents.render_height) {
            return true;
        }
    }
    for (const FrameImage& image : input.storage) {
        if (image.width > extents.render_width || image.height > extents.render_height) {
            return true;
        }
    }
    *reason = "target is not larger than the render extent";
    return false;
}

/// A sampled colour at (nearly) the render extent: the low-res scene the upscaler must read. A
/// font atlas or LUT is much smaller and does not count.
bool ReadsRenderSizedColor(const FrameInterceptInput& input, const Extents& extents) {
    for (const FrameImage& image : input.sampled) {
        if (IsColorImage(image) && image.width >= extents.render_width * 3u / 4u &&
            image.height >= extents.render_height * 3u / 4u &&
            image.width <= extents.render_width && image.height <= extents.render_height) {
            return true;
        }
    }
    return false;
}

/// A sampled colour at (nearly) the display extent: the pass consumes an already upscaled image
/// (UI/post-FX after the game's own upscaler), not the scene.
bool ReadsDisplaySizedColor(const FrameInterceptInput& input, const Extents& extents) {
    for (const FrameImage& image : input.sampled) {
        if (IsColorImage(image) && image.width >= extents.display_width * 3u / 4u &&
            image.height >= extents.display_height * 3u / 4u) {
            return true;
        }
    }
    return false;
}

} // namespace

bool IsInsertionPoint(const FrameInterceptInput& input) {
    if (!Active() || !input.valid || input.is_ray_tracing) {
        return false;
    }
    if (GetScaleMode() == ScaleMode::kDrsViewport) {
        return IsDrsPreUiInsertion();
    }
    if (UpscaleExecutedInFrame(input.frame, input.owner_command_buffer)) {
        return false;
    }
    // Native display-resolution UI already on screen: a later post-process dispatch must not be
    // relabelled as the upscaler. With ui_bypass=0 the profile asks for the upscaler to run
    // regardless, so the history is ignored.
    if (UiBypass() && (DisplayUiSeen(input.frame) || input.final_pass || input.swapchain_target)) {
        return false;
    }
    std::string reason;
    if (RejectByRole(input, &reason)) {
        return false;
    }
    for (const RoleVerdict& role : input.roles) {
        // ui_bypass=0 only lifts the UI veto; a ui_2d pass still has to pass the dispatch,
        // split-extent and low-res-read/display-write checks below.
        if (role.role == "ui_2d" && UiBypass()) {
            return false;
        }
        // A real game upscaler/TAA/denoiser pass is already handled by its own role; do not
        // relabel it as the layer's synthesized insertion.
        if (role.role == "upscaler" || role.role == "compute_upscaler" || role.role == "taa" ||
            role.role == "denoiser" || role.role == "rt_raygen" || role.role == "rt_trace" ||
            role.role == "rt_hit") {
            return false;
        }
    }
    const Extents extents = ResolveExtents(input);
    if (!extents.split || extents.render_width == 0) {
        return false;
    }
    // The pass must read a render-sized colour and write a display-sized target.
    const bool reads_low_res = ReadsRenderSizedColor(input, extents);
    if (!reads_low_res) {
        return false;
    }
    const auto writes_display = [&](const std::vector<FrameImage>& images) {
        for (const FrameImage& image : images) {
            if (image.width >= extents.display_width * 3u / 4u &&
                image.height >= extents.display_height * 3u / 4u) {
                return true;
            }
        }
        return false;
    };
    if (!input.is_dispatch) {
        // A graphics draw inside a render pass cannot be replaced: the contract sets
        // IN_RENDER_PASS and the plugin must not record a dispatch there. Do not label such a
        // pass as the upscaler; the game's own pass stays authoritative.
        return false;
    }
    return writes_display(input.storage);
}

bool GraphicsCompositeCandidate(const FrameInterceptInput& input) {
    if (!Active() || !input.valid || input.is_dispatch) {
        return false;
    }
    if (GetScaleMode() == ScaleMode::kDrsViewport) {
        // drs_viewport already intercepts the scene/display boundary itself: the compressed scene
        // is upscaled in place at the pre-UI pass (drs_viewport.cpp). Offering every
        // display-sized full-screen draw to the deferred composite path would re-evaluate the
        // same frame up to a dozen times, allocate secondary command buffers for nothing and,
        // worse, could replace the game's own composite with a second upscale of an image that is
        // already display-sized. Only the explicit pre-UI insertion point is valid in this mode.
        return false;
    }
    if (UpscaleExecutedInFrame(input.frame, input.owner_command_buffer)) {
        // This frame already went through a synthesized upscale. A later draw consumes the
        // upscaled image (UI, post-processing), not the low-res scene; offering it again would
        // write a second time into a target that is no longer the scene.
        return false;
    }
    if (UiBypass() && (DisplayUiSeen(input.frame) || input.final_pass || input.swapchain_target)) {
        return false;
    }
    std::string reason;
    if (RejectByRole(input, &reason)) {
        return false;
    }
    // A composite pass is a tiny full-screen draw that writes the display target from the scene
    // colour. A scene pass with many draws or vertex buffers is not a composite.
    if (input.draw_vertices != 0 && input.draw_vertices != 3 && input.draw_vertices != 4) {
        return false;
    }
    if (input.draw_vertices != 0 && input.draw_instances > 1) {
        return false;
    }
    const Extents extents = ResolveExtents(input);
    if (!extents.split || extents.render_width == 0) {
        return false;
    }
    if (!WritesLargerThan(input, extents, &reason)) {
        return false;
    }
    // The pass must consume the scene, not an already upscaled image. A pass that samples only
    // display-sized colour is the post-upscale UI/post-FX stage (a bindless composite may expose
    // no sampled image at all; that case stays a candidate because the previous scene pass is
    // recorded exactly).
    if (ReadsDisplaySizedColor(input, extents) && !ReadsRenderSizedColor(input, extents)) {
        return false;
    }
    // A composite reads colour; a pass that only renders geometry at display resolution (a
    // re-render or ground-truth pass) has no colour input and is not a scene->output transition.
    if (!input.fragment_reads_color && input.sampled.empty()) {
        return false;
    }
    const bool has_depth = input.has_depth || input.has_scene_depth;
    if (!has_depth) {
        return false;
    }
    const bool has_scene = (input.has_scene_color && IsColorImage(input.scene_color)) ||
                           !input.sampled.empty();
    return has_scene;
}

OutputRegion ResolveOutputRegion(const FrameInterceptInput& input, const Extents& extents) {
    OutputRegion region;
    uint32_t target_w = extents.display_width;
    uint32_t target_h = extents.display_height;
    // The contract's OUTPUT_COLOR is attachment 0; the region must be expressed against the same
    // image, otherwise the plugin validates the region against a different target. An MRT
    // composite that writes the display image into attachment 1 is not supported (the plugin
    // then rejects the render-sized target and the game's pass stays authoritative).
    for (const FrameImage& image : input.colors) {
        if (image.width != 0 && image.height != 0) {
            target_w = image.width;
            target_h = image.height;
            break;
        }
    }
    if (target_w == 0 || target_h == 0) {
        return region;
    }
    bool from_state = false;
    const auto take_rect = [&](int64_t x, int64_t y, int64_t width, int64_t height) {
        if (width <= 0 || height <= 0) {
            return false;
        }
        int64_t left = std::max<int64_t>(x, 0);
        int64_t top = std::max<int64_t>(y, 0);
        int64_t right = std::min<int64_t>(x + width, target_w);
        int64_t bottom = std::min<int64_t>(y + height, target_h);
        if (right <= left || bottom <= top) {
            return false;
        }
        region.x = static_cast<uint32_t>(left);
        region.y = static_cast<uint32_t>(top);
        region.width = static_cast<uint32_t>(right - left);
        region.height = static_cast<uint32_t>(bottom - top);
        return true;
    };
    const bool full_state = input.scissor_known &&
                            take_rect(input.scissor_x, input.scissor_y, input.scissor_width,
                                      input.scissor_height) &&
                            region.x == 0 && region.y == 0 && region.width == target_w &&
                            region.height == target_h;
    if (full_state) {
        region = OutputRegion{};
    }
    // A scissor smaller than the target is the game's own statement of the covered area; a
    // full-screen scissor is not (the actual bounds are in the viewport).
    if (!full_state && input.scissor_known &&
        take_rect(input.scissor_x, input.scissor_y, input.scissor_width, input.scissor_height)) {
        from_state = true;
    } else if (input.viewport_known && input.viewport_width > 0.0f &&
               input.viewport_height > 0.0f) {
        const int64_t x = static_cast<int64_t>(std::lround(input.viewport_x));
        const int64_t y = static_cast<int64_t>(std::lround(input.viewport_y));
        const int64_t width = static_cast<int64_t>(std::lround(input.viewport_width));
        const int64_t height = static_cast<int64_t>(std::lround(input.viewport_height));
        from_state = take_rect(x, y, width, height);
    }
    if (from_state) {
        // A full-frame viewport/scissor with a different render aspect means the game encodes the
        // bars in the shader/clear rather than in the viewport (a fullscreen composite that samples
        // a 16:9 scene and blackens the sides). Treat the state as uninformative so the aspect fit
        // below keeps the bars instead of stretching the scene across the 21:9 frame.
        const bool full_frame = region.x == 0 && region.y == 0 && region.width == target_w &&
                                region.height == target_h;
        const bool aspect_differs =
            static_cast<uint64_t>(extents.render_width) * target_h !=
            static_cast<uint64_t>(extents.render_height) * target_w;
        if (full_frame && aspect_differs) {
            from_state = false;
        }
    }
    if (!from_state) {
        // No usable viewport/scissor state: fit the render aspect into the target instead of
        // stretching.
        if (extents.render_width == 0 || extents.render_height == 0) {
            return region;
        }
        uint64_t width = target_w;
        uint64_t height = static_cast<uint64_t>(target_w) * extents.render_height /
                          extents.render_width;
        if (height > target_h) {
            height = target_h;
            width = static_cast<uint64_t>(target_h) * extents.render_width / extents.render_height;
        }
        if (width == 0 || height == 0) {
            return region;
        }
        region.x = static_cast<uint32_t>((target_w - width) / 2u);
        region.y = static_cast<uint32_t>((target_h - height) / 2u);
        region.width = static_cast<uint32_t>(width);
        region.height = static_cast<uint32_t>(height);
    }
    region.valid = region.width != 0 && region.height != 0 &&
                   (region.x != 0 || region.y != 0 || region.width != target_w ||
                    region.height != target_h);
    if (!region.valid) {
        region = OutputRegion{};
    }
    return region;
}

std::string DescribeCandidate(const FrameInterceptInput& input, bool allow_deferred) {
    std::string reasons;
    const auto add = [&](const char* reason) {
        if (!reasons.empty()) {
            reasons += "; ";
        }
        reasons += reason;
    };
    if (!Active()) {
        add("synthesized upscaler off");
    } else if (!input.valid) {
        add("invalid input");
    } else if (UpscaleExecutedInFrame(input.frame, input.owner_command_buffer)) {
        add("a synthesized upscale already ran in this frame");
    } else if (allow_deferred && input.is_dispatch) {
        add("dispatch is not a graphics composite");
    } else if (!allow_deferred && !input.is_dispatch) {
        add("graphics pass is not a compute insertion");
    } else if (UiBypass() && input.swapchain_target) {
        add("swapchain target");
    } else if (UiBypass() && input.final_pass) {
        add("final pass");
    } else if (UiBypass() && DisplayUiSeen(input.frame)) {
        add("native display-resolution ui_2d seen earlier in the frame");
    } else if (RejectByRole(input, &reasons)) {
    } else {
        const Extents extents = ResolveExtents(input);
        if (!extents.split || extents.render_width == 0 || extents.display_width == 0) {
            add("no resolution split");
        } else if (input.draw_vertices != 0 && input.draw_vertices != 3 &&
                   input.draw_vertices != 4) {
            add("first draw is not a full-screen triangle/quad");
        } else if (input.draw_vertices != 0 && input.draw_instances > 1) {
            add("first draw has more than one instance");
        } else if (!WritesLargerThan(input, extents, &reasons)) {
        } else if (allow_deferred && ReadsDisplaySizedColor(input, extents) &&
                   !ReadsRenderSizedColor(input, extents)) {
            add("pass consumes an already upscaled image");
        } else if (allow_deferred && !input.fragment_reads_color && input.sampled.empty()) {
            add("fragment shader reads no colour image");
        } else if (allow_deferred && !input.has_depth && !input.has_scene_depth) {
            add("no depth channel");
        } else if (!(input.has_scene_color && IsColorImage(input.scene_color)) &&
                   input.sampled.empty()) {
            add("no scene colour");
        } else if (allow_deferred) {
            add("candidate");
        } else if (input.is_dispatch) {
            const bool reads_low_res = ReadsRenderSizedColor(input, extents);
            bool writes_display = false;
            for (const FrameImage& image : input.storage) {
                if (image.width >= extents.display_width * 3u / 4u &&
                    image.height >= extents.display_height * 3u / 4u) {
                    writes_display = true;
                    break;
                }
            }
            if (!reads_low_res) {
                add("compute pass does not read a render-sized colour");
            } else if (!writes_display) {
                add("compute pass does not write a display-sized target");
            } else {
                add("candidate");
            }
        }
    }
    if (reasons.empty()) {
        reasons = "candidate";
    }
    std::string out = "pass=" + std::to_string(input.is_dispatch ? input.after_pass : input.pass) +
                      "/" + std::to_string(input.passes) +
                      (input.deferred ? " deferred" : "") + " ext=" +
                      std::to_string(input.width) + "x" + std::to_string(input.height);
    const Extents extents = ResolveExtents(input);
    out += " render=" + std::to_string(extents.render_width) + "x" +
           std::to_string(extents.render_height) + " display=" +
           std::to_string(extents.display_width) + "x" +
           std::to_string(extents.display_height);
    out += " scene=" + std::to_string(input.scene_color.width) + "x" +
           std::to_string(input.scene_color.height);
    out += " depth=" + std::to_string(input.has_depth || input.has_scene_depth ? 1 : 0);
    if (input.viewport_known) {
        out += " viewport=" + std::to_string(static_cast<int>(input.viewport_x)) + "," +
               std::to_string(static_cast<int>(input.viewport_y)) + "," +
               std::to_string(static_cast<int>(input.viewport_width)) + "x" +
               std::to_string(static_cast<int>(input.viewport_height));
    }
    if (input.scissor_known) {
        out += " scissor=" + std::to_string(input.scissor_x) + "," +
               std::to_string(input.scissor_y) + "," +
               std::to_string(input.scissor_width) + "x" +
               std::to_string(input.scissor_height);
    }
    out += " reason=" + reasons;
    return out;
}

bool LogRejection(const FrameInterceptInput& input, const char* status) {
    const char* value = ProfileOrEnv("BINE_UPSCALER_DIAGNOSTICS", "diagnostics");
    // Rejections are the common per-pass path; stay silent unless diagnostics asks for them.
    uint32_t interval = 0;
    if (value != nullptr && value[0] != '\0') {
        interval = static_cast<uint32_t>(std::strtoul(value, nullptr, 10));
    }
    if (interval == 0) {
        return false;
    }
    struct LogState {
        std::mutex mutex;
        std::unordered_map<uint32_t, uint64_t> last_frame;
    };
    static LogState log_state;
    const uint32_t pass = input.is_dispatch ? input.after_pass : input.pass;
    {
        std::scoped_lock guard{log_state.mutex};
        const auto it = log_state.last_frame.find(pass);
        if (it != log_state.last_frame.end() && input.frame >= it->second &&
            input.frame - it->second < interval) {
            return false;
        }
        log_state.last_frame[pass] = input.frame;
    }
    const std::string description = DescribeCandidate(input, !input.is_dispatch);
    Log("bine-shader-mods: upscaler %s: frame %llu %s\n", status != nullptr ? status : "not_target",
        static_cast<unsigned long long>(input.frame), description.c_str());
    return true;
}

uint32_t HintFlags() {
    static const uint32_t flags = [] {
        const char* value = ProfileOrEnv("BINE_UPSCALER_HINTS", "hints");
        if (value == nullptr) {
            return 0u;
        }
        uint32_t result = 0u;
        std::string text = value;
        size_t begin = 0;
        while (begin <= text.size()) {
            const size_t comma = text.find(',', begin);
            std::string name = text.substr(
                begin, comma == std::string::npos ? std::string::npos : comma - begin);
            const size_t first = name.find_first_not_of(" \t");
            const size_t last = name.find_last_not_of(" \t");
            name = first == std::string::npos ? std::string{} : name.substr(first, last - first + 1);
            if (name == "skinning" || name == "skin") {
                result |= BINE_FRAME_FLAG_SKINNING_HINT;
            } else if (name == "cel_shading" || name == "cel" || name == "outline") {
                result |= BINE_FRAME_FLAG_CEL_SHADING_HINT;
            }
            if (comma == std::string::npos) {
                break;
            }
            begin = comma + 1;
        }
        return result;
    }();
    return flags;
}



namespace {

float Halton(uint32_t index, uint32_t base) {
    float result = 0.0f;
    float fraction = 1.0f;
    uint32_t value = index;
    while (value != 0) {
        fraction /= static_cast<float>(base);
        result += fraction * static_cast<float>(value % base);
        value /= base;
    }
    return result;
}

void HaltonOffset(uint64_t frame, uint32_t phases, float out[2]) {
    const uint32_t index = phases != 0 ? static_cast<uint32_t>(frame % phases) + 1u : 1u;
    out[0] = Halton(index, 2u) - 0.5f;
    out[1] = Halton(index, 3u) - 0.5f;
}

} // namespace

uint32_t JitterPhases(uint32_t render_width, uint32_t display_width) {
    if (render_width == 0 || display_width == 0) {
        return 8u;
    }
    const float ratio = static_cast<float>(display_width) / static_cast<float>(render_width);
    if (!(ratio > 0.0f) || !std::isfinite(ratio)) {
        return 8u;
    }
    return std::max(8u, static_cast<uint32_t>(8.0f * ratio * ratio));
}

void JitterPixels(uint64_t frame, uint32_t phases, float out[2], float prev[2]) {
    if (const int32_t jd = DrsProfile::JitterDebug(); jd >= 0) {
        if (jd >= 100) {
            out[0] = out[1] = prev[0] = prev[1] = 0.0f;
        } else {
            HaltonOffset(static_cast<uint64_t>(jd), 1000u, out);
            prev[0] = out[0];
            prev[1] = out[1];
        }
        return;
    }
    HaltonOffset(frame, phases, out);
    if (frame == 0) {
        prev[0] = out[0];
        prev[1] = out[1];
    } else {
        HaltonOffset(frame - 1, phases, prev);
    }
}

// --- camera bookkeeping ------------------------------------------------------

namespace {

constexpr size_t kMaxUniformBytes = 4096;
constexpr size_t kMaxUncachedCameraScanBytes = 512;

struct BufferInfo {
    VkDeviceSize size = 0;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize memory_offset = 0;
    VkDevice device = VK_NULL_HANDLE;
};

struct MemoryMap {
    void* pointer = nullptr;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
    VkDevice device = VK_NULL_HANDLE;
    bool host_cached = true;
};

struct UpdateBytes {
    VkDeviceSize offset = 0;
    std::vector<unsigned char> bytes;
    VkDevice device = VK_NULL_HANDLE;
};

struct UniformBinding {
    uint32_t binding = 0;
    uint32_t element = 0;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize range = 0;
    bool dynamic = false;
    /// A dynamic storage buffer: it consumes a dynamic offset but is not a camera UBO, so it is
    /// counted for offset attribution and skipped when collecting uniforms.
    bool storage = false;
    VkDevice device = VK_NULL_HANDLE;
};

struct Registry {
    std::shared_mutex mutex;
    std::unordered_map<VkBuffer, BufferInfo> buffers;
    std::unordered_map<VkDeviceMemory, MemoryMap> maps;
    std::unordered_map<VkDeviceMemory, bool> memory_host_cached;
    std::unordered_map<VkPhysicalDevice, VkPhysicalDeviceMemoryProperties> phys_mem_props;
    std::unordered_map<VkBuffer, std::vector<UpdateBytes>> updates;
    /// Uniform bindings per descriptor set, sharded by set handle with their own locks: DXVK writes
    /// sets on every draw from its recording thread while its queue thread resets whole pools
    /// (forgetting thousands of sets), and buffers / memory maps are noted from the game's threads.
    /// One shared lock made the recording thread wait on both (12-14 % of dxvk-cs in Metaphor).
    using SetMap = std::unordered_map<VkDescriptorSet, std::vector<UniformBinding>>;
    struct SetShard {
        std::mutex mutex;
        SetMap sets;
    };
    std::array<SetShard, 32> set_shards;
};

Registry& GetRegistry() {
    static Registry registry;
    return registry;
}

Registry::SetShard& ShardOf(Registry& registry, VkDescriptorSet set) {
    uint64_t value = reinterpret_cast<uint64_t>(set);
    value ^= value >> 29;
    value *= 0xbf58476d1ce4e5b9ull;
    value ^= value >> 32;
    return registry.set_shards[value % registry.set_shards.size()];
}

bool UniformLess(const UniformBinding& left, const UniformBinding& right) {
    if (left.binding != right.binding) {
        return left.binding < right.binding;
    }
    return left.element < right.element;
}

void UpsertUniform(std::vector<UniformBinding>* bindings, const UniformBinding& entry) {
    const auto position =
        std::lower_bound(bindings->begin(), bindings->end(), entry, UniformLess);
    if (position != bindings->end() && position->binding == entry.binding &&
        position->element == entry.element) {
        *position = entry;
        return;
    }
    bindings->insert(position, entry);
}

void RemoveUniformRange(std::vector<UniformBinding>* bindings, uint32_t binding, uint32_t first,
                        uint32_t count) {
    if (count == 0) {
        return;
    }
    const UniformBinding low{binding, first, VK_NULL_HANDLE, 0, 0, false, false,
                             VK_NULL_HANDLE};
    auto begin = std::lower_bound(bindings->begin(), bindings->end(), low, UniformLess);
    auto end = begin;
    while (end != bindings->end() && end->binding == binding && end->element - first < count) {
        ++end;
    }
    bindings->erase(begin, end);
}

/// `*value += addend` with a uint64_t overflow check: a hostile or buggy offset must not wrap past
/// the bounds checks below into an out-of-bounds read (same contract as descriptor_buffer_tracker).
bool AddChecked(VkDeviceSize* value, VkDeviceSize addend) {
    if (*value > UINT64_MAX - addend) {
        return false;
    }
    *value += addend;
    return true;
}

/// Fills `out` from the recorded vkCmdUpdateBuffer ranges of `buffer` (newest wins) and returns the
/// length of the prefix of [begin, begin + bytes) they cover without a gap.
size_t AssembleUpdates(const Registry& registry, VkBuffer buffer, VkDeviceSize begin, size_t bytes,
                       unsigned char* out) {
    const auto updates = registry.updates.find(buffer);
    if (updates == registry.updates.end()) {
        return 0;
    }
    VkDeviceSize end = begin;
    if (!AddChecked(&end, bytes)) {
        return 0;
    }
    std::vector<unsigned char> covered(bytes, 0);
    for (auto update = updates->second.rbegin(); update != updates->second.rend(); ++update) {
        VkDeviceSize update_end = update->offset;
        if (!AddChecked(&update_end, update->bytes.size())) {
            continue;
        }
        const VkDeviceSize low = std::max(begin, update->offset);
        const VkDeviceSize high = std::min(end, update_end);
        for (VkDeviceSize at = low; at < high; ++at) {
            const size_t index = static_cast<size_t>(at - begin);
            if (covered[index] == 0) {
                out[index] = update->bytes[static_cast<size_t>(at - update->offset)];
                covered[index] = 1;
            }
        }
    }
    size_t prefix = 0;
    while (prefix < bytes && covered[prefix] != 0) {
        ++prefix;
    }
    return prefix;
}

/// Reads `bytes` at `uniform.offset + relative_offset`. A live host mapping is preferred; the
/// recorded updates are the fallback for device-local memory. With `got`, a gapless update prefix
/// of at least `min_bytes` is also accepted (a game that updates view and projection separately
/// writes less than the descriptor range).
bool ReadRangeLocked(const FrameUniform& uniform, size_t relative_offset, void* out, size_t bytes,
                     size_t min_bytes, size_t* got) {
    if (out == nullptr || bytes == 0) {
        return false;
    }
    Registry& registry = GetRegistry();
    VkDeviceSize begin = uniform.offset;
    VkDeviceSize end = 0;
    if (!AddChecked(&begin, relative_offset)) {
        return false;
    }
    end = begin;
    if (!AddChecked(&end, bytes)) {
        return false;
    }
    const auto buffer = registry.buffers.find(uniform.buffer);
    if (buffer != registry.buffers.end() && buffer->second.size != 0 &&
        end > buffer->second.size) {
        return false;
    }
    // A mapped buffer is the live CPU view (a game that maps its ring each frame keeps writing
    // it); the recorded vkCmdUpdateBuffer shadow is only a fallback for device-local memory.
    if (buffer != registry.buffers.end() && buffer->second.memory != VK_NULL_HANDLE) {
        const auto map = registry.maps.find(buffer->second.memory);
        if (map != registry.maps.end() && map->second.pointer != nullptr &&
            map->second.offset <= buffer->second.memory_offset) {
            VkDeviceSize map_begin = buffer->second.memory_offset - map->second.offset;
            if (AddChecked(&map_begin, begin) && map_begin < map->second.size) {
                const VkDeviceSize avail = map->second.size - map_begin;
                const size_t copy = avail < bytes ? static_cast<size_t>(avail) : bytes;
                if (copy == bytes || (got != nullptr && copy >= min_bytes && copy != 0)) {
                    std::memcpy(out,
                                static_cast<const unsigned char*>(map->second.pointer) +
                                    map_begin,
                                copy);
                    if (got != nullptr) {
                        *got = copy;
                    }
                    return true;
                }
            }
        }
    }
    const size_t prefix =
        AssembleUpdates(registry, uniform.buffer, begin, bytes, static_cast<unsigned char*>(out));
    if (prefix == bytes || (got != nullptr && prefix >= min_bytes && prefix != 0)) {
        if (got != nullptr) {
            *got = prefix;
        }
        return true;
    }
    return false;
}

bool ReadUniform(const FrameUniform& uniform, size_t relative_offset, void* out, size_t bytes,
                 size_t min_bytes = 0, size_t* got = nullptr) {
    Registry& registry = GetRegistry();
    std::scoped_lock guard{registry.mutex};
    return ReadRangeLocked(uniform, relative_offset, out, bytes, min_bytes, got);
}

/// How many bytes of the descriptor can be read from `relative_offset`: the bound range (0 and
/// VK_WHOLE_SIZE mean "to the end of the buffer"), at most kMaxUniformBytes (or
/// kMaxUncachedCameraScanBytes for non-HOST_CACHED ReBAR/WC mappings) and never past the recorded
/// buffer size.
size_t ReadableBytes(const FrameUniform& uniform, size_t relative_offset,
                     bool* out_host_cached = nullptr) {
    bool host_cached = true;
    VkDeviceSize size = kMaxUniformBytes;
    if (uniform.range != 0 && uniform.range != VK_WHOLE_SIZE) {
        if (relative_offset >= uniform.range) {
            if (out_host_cached != nullptr) {
                *out_host_cached = true;
            }
            return 0;
        }
        size = std::min<VkDeviceSize>(size, uniform.range - relative_offset);
    }
    VkDeviceSize begin = uniform.offset;
    if (!AddChecked(&begin, relative_offset)) {
        if (out_host_cached != nullptr) {
            *out_host_cached = true;
        }
        return 0;
    }
    Registry& registry = GetRegistry();
    std::scoped_lock guard{registry.mutex};
    const auto buffer = registry.buffers.find(uniform.buffer);
    if (buffer != registry.buffers.end()) {
        if (buffer->second.size != 0) {
            size = begin < buffer->second.size
                       ? std::min<VkDeviceSize>(size, buffer->second.size - begin)
                       : 0;
        }
        if (buffer->second.memory != VK_NULL_HANDLE) {
            const auto map = registry.maps.find(buffer->second.memory);
            if (map != registry.maps.end()) {
                host_cached = map->second.host_cached;
            } else {
                const auto hc = registry.memory_host_cached.find(buffer->second.memory);
                if (hc != registry.memory_host_cached.end()) {
                    host_cached = hc->second;
                }
            }
        }
    }
    if (!host_cached) {
        size = std::min<VkDeviceSize>(size, kMaxUncachedCameraScanBytes);
    }
    if (out_host_cached != nullptr) {
        *out_host_cached = host_cached;
    }
    return static_cast<size_t>(size);
}

// --- matrix heuristics -------------------------------------------------------

void Identity(float matrix[16]) {
    std::memset(matrix, 0, sizeof(float) * 16);
    matrix[0] = matrix[5] = matrix[10] = matrix[15] = 1.0f;
}

void Transpose(const float in[16], float out[16]) {
    for (uint32_t column = 0; column < 4; ++column) {
        for (uint32_t row = 0; row < 4; ++row) {
            out[column * 4 + row] = in[row * 4 + column];
        }
    }
}

void Multiply(const float a[16], const float b[16], float out[16]) {
    for (uint32_t column = 0; column < 4; ++column) {
        for (uint32_t row = 0; row < 4; ++row) {
            float sum = 0.0f;
            for (uint32_t k = 0; k < 4; ++k) {
                sum += a[k * 4 + row] * b[column * 4 + k];
            }
            out[column * 4 + row] = sum;
        }
    }
}

/// A perspective projection in column-major memory: no projective row term, a unit w column and
/// the usual z row. Both OpenGL/Vulkan (-1) and reversed/D3D (+1) conventions are accepted.
bool LooksProjection(const float m[16]) {
    if (std::fabs(m[15]) > 0.01f) {
        return false;
    }
    // The w column of a projection is exactly -1 (OpenGL/Vulkan) or +1 (D3D/reversed). A loose
    // tolerance accepts a view matrix whose m[11] happens to be ~1 (projection x scale), so keep
    // this tight: a false projection makes the inverse singular and the camera unusable.
    if (std::fabs(std::fabs(m[11]) - 1.0f) > 0.01f) {
        return false;
    }
    if (std::fabs(m[10]) < 1e-6f && std::fabs(m[14]) < 1e-6f) {
        return false;
    }
    if (std::fabs(m[0]) < 1e-6f || std::fabs(m[5]) < 1e-6f) {
        return false;
    }
    if (std::fabs(m[3]) > 0.1f || std::fabs(m[7]) > 0.1f) {
        return false;
    }
    if (std::fabs(m[12]) > 0.5f || std::fabs(m[13]) > 0.5f) {
        return false;
    }
    return std::fabs(m[10]) > 1e-6f || std::fabs(m[14]) > 1e-6f;
}

/// A rigid view matrix: the upper-left 3x3 is (nearly) orthonormal and the bottom row is 0 0 0 1.
bool LooksView(const float m[16]) {
    if (std::fabs(m[3]) > 1e-3f || std::fabs(m[7]) > 1e-3f || std::fabs(m[11]) > 1e-3f ||
        std::fabs(m[15] - 1.0f) > 1e-3f) {
        return false;
    }
    const float columns[3] = {m[0] * m[0] + m[1] * m[1] + m[2] * m[2],
                              m[4] * m[4] + m[5] * m[5] + m[6] * m[6],
                              m[8] * m[8] + m[9] * m[9] + m[10] * m[10]};
    for (const float length : columns) {
        if (std::fabs(length - 1.0f) > 0.05f) {
            return false;
        }
    }
    const float dot01 = m[0] * m[4] + m[1] * m[5] + m[2] * m[6];
    const float dot02 = m[0] * m[8] + m[1] * m[9] + m[2] * m[10];
    const float dot12 = m[4] * m[8] + m[5] * m[9] + m[6] * m[10];
    return std::fabs(dot01) < 0.05f && std::fabs(dot02) < 0.05f && std::fabs(dot12) < 0.05f;
}

bool Invert(const float in[16], float out[16]) {
    double aug[4][8]{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            aug[row][col] = static_cast<double>(in[col * 4 + row]);
        }
        aug[col][col + 4] = 1.0;
    }
    for (int col = 0; col < 4; ++col) {
        int pivot = col;
        double best = std::abs(aug[col][col]);
        for (int row = col + 1; row < 4; ++row) {
            const double val = std::abs(aug[row][col]);
            if (val > best) {
                best = val;
                pivot = row;
            }
        }
        if (best < 1e-12) {
            return false;
        }
        if (pivot != col) {
            for (int k = 0; k < 8; ++k) {
                std::swap(aug[col][k], aug[pivot][k]);
            }
        }
        const double inv_diag = 1.0 / aug[col][col];
        for (int k = 0; k < 8; ++k) {
            aug[col][k] *= inv_diag;
        }
        for (int row = 0; row < 4; ++row) {
            if (row == col) {
                continue;
            }
            const double factor = aug[row][col];
            for (int k = 0; k < 8; ++k) {
                aug[row][k] -= factor * aug[col][k];
            }
        }
    }
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            out[col * 4 + row] = static_cast<float>(aug[row][col + 4]);
        }
    }
    return true;
}

/// A combined perspective ViewProj matrix in column-major memory: row 3 holds +/-1 * view_row2
/// (orthonormal forward axis), rows 0 and 1 hold scaled orthogonal view axes with a plausible
/// aspect ratio, and row 2 is non-degenerate.
bool LooksViewProj(const float m[16]) {
    for (int i = 0; i < 16; ++i) {
        if (!std::isfinite(m[i])) {
            return false;
        }
    }
    const float r3_len2 = m[3] * m[3] + m[7] * m[7] + m[11] * m[11];
    if (std::fabs(r3_len2 - 1.0f) > 0.05f) {
        return false;
    }
    const float r0_len2 = m[0] * m[0] + m[4] * m[4] + m[8] * m[8];
    const float r1_len2 = m[1] * m[1] + m[5] * m[5] + m[9] * m[9];
    const float r2_len2 = m[2] * m[2] + m[6] * m[6] + m[10] * m[10];
    if (r0_len2 < 1e-6f || r1_len2 < 1e-6f ||
        (r2_len2 < 1e-6f && std::fabs(m[14]) < 1e-6f)) {
        return false;
    }
    const float r0_len = std::sqrt(r0_len2);
    const float r1_len = std::sqrt(r1_len2);
    const float aspect_ratio = r0_len / r1_len;
    if (aspect_ratio < 0.2f || aspect_ratio > 5.0f) {
        return false;
    }
    const float r3_len = std::sqrt(r3_len2);
    const float dot01 = (m[0] * m[1] + m[4] * m[5] + m[8] * m[9]) / (r0_len * r1_len);
    const float dot03 = (m[0] * m[3] + m[4] * m[7] + m[8] * m[11]) / (r0_len * r3_len);
    const float dot13 = (m[1] * m[3] + m[5] * m[7] + m[9] * m[11]) / (r1_len * r3_len);
    return std::fabs(dot01) <= 0.1f && std::fabs(dot03) <= 0.15f && std::fabs(dot13) <= 0.15f;
}

enum class CameraLayoutKind : uint8_t {
    kNone = 0,
    kSeparateViewProj = 1,
    kCombinedViewProj = 2,
};

struct CameraSlotCache {
    bool valid = false;
    uint32_t set = 0;
    uint32_t binding = 0;
    CameraLayoutKind kind = CameraLayoutKind::kNone;
    size_t view_offset = 0;
    bool view_transposed = false;
    size_t proj_offset = 0;
    bool proj_transposed = false;
    size_t vp_offset = 0;
    bool vp_transposed = false;
};

struct ScanMatch {
    CameraLayoutKind kind = CameraLayoutKind::kNone;
    size_t view_offset = 0;
    bool view_transposed = false;
    size_t proj_offset = 0;
    bool proj_transposed = false;
    size_t vp_offset = 0;
    bool vp_transposed = false;
    float view[16] = {0.0f};
    float proj[16] = {0.0f};
    float vp[16] = {0.0f};
};

bool HasNonZeroTranslation(const float m[16]) {
    return std::fabs(m[12]) + std::fabs(m[13]) + std::fabs(m[14]) > 1e-3f;
}

bool IsReversedZViewProj(const float vp[16]) {
    const float r2_len = std::sqrt(vp[2] * vp[2] + vp[6] * vp[6] + vp[10] * vp[10]);
    const float r3_len = std::sqrt(vp[3] * vp[3] + vp[7] * vp[7] + vp[11] * vp[11]);
    const float dot23 = vp[2] * vp[3] + vp[6] * vp[7] + vp[10] * vp[11];
    return r3_len > 0.5f && r2_len < 0.05f * r3_len && dot23 <= 1e-4f;
}

void ApplyD3DYFlip(float vp[16]) {
    vp[1] = -vp[1];
    vp[5] = -vp[5];
    vp[9] = -vp[9];
    vp[13] = -vp[13];
}

/// Scans a uniform buffer for a projection, a view and the view-projection they form, or a
/// combined perspective ViewProj matrix. Steps by 4 floats (16-byte vec4/std140 alignment) and
/// returns the column-major VP plus the optional separate matrices and byte offsets.
bool ScanMatrices(const float* source, size_t bytes, ScanMatch* out) {
    const size_t floats = bytes / sizeof(float);
    bool found_proj = false;
    bool found_view = false;
    bool found_vp = false;
    bool found_vp_translated = false;
    size_t proj_off = 0;
    bool proj_trans = false;
    size_t view_off = 0;
    bool view_trans = false;
    size_t vp_off = 0;
    bool vp_trans = false;
    float local_proj[16] = {0.0f};
    float local_view[16] = {0.0f};
    float local_vp[16] = {0.0f};
    for (size_t offset = 0; offset + 16 <= floats; offset += 4) {
        const float* candidate = source + offset;
        float transposed[16];
        Transpose(candidate, transposed);
        const bool cand_proj = LooksProjection(candidate);
        const bool trans_proj = !cand_proj && LooksProjection(transposed);
        if (!found_proj) {
            if (cand_proj) {
                std::memcpy(local_proj, candidate, sizeof(local_proj));
                proj_off = offset * sizeof(float);
                proj_trans = false;
                found_proj = true;
            } else if (trans_proj) {
                std::memcpy(local_proj, transposed, sizeof(local_proj));
                proj_off = offset * sizeof(float);
                proj_trans = true;
                found_proj = true;
            }
        }
        if (!found_view) {
            if (LooksView(candidate)) {
                std::memcpy(local_view, candidate, sizeof(local_view));
                view_off = offset * sizeof(float);
                view_trans = false;
                found_view = true;
            } else if (LooksView(transposed)) {
                std::memcpy(local_view, transposed, sizeof(local_view));
                view_off = offset * sizeof(float);
                view_trans = true;
                found_view = true;
            }
        }
        if (!cand_proj && !trans_proj && !found_vp_translated) {
            const float* matched_vp = nullptr;
            bool matched_trans = false;
            if (LooksViewProj(candidate)) {
                matched_vp = candidate;
                matched_trans = false;
            } else if (LooksViewProj(transposed)) {
                matched_vp = transposed;
                matched_trans = true;
            }
            if (matched_vp != nullptr) {
                const bool has_trans = HasNonZeroTranslation(matched_vp);
                if (!found_vp || has_trans) {
                    std::memcpy(local_vp, matched_vp, sizeof(local_vp));
                    vp_off = offset * sizeof(float);
                    vp_trans = matched_trans;
                    found_vp = true;
                    found_vp_translated = has_trans;
                }
            }
        }
        if (found_view && found_proj) {
            break;
        }
    }
    Identity(out->view);
    Identity(out->proj);
    if (found_view && found_proj) {
        out->kind = CameraLayoutKind::kSeparateViewProj;
        out->view_offset = view_off;
        out->view_transposed = view_trans;
        out->proj_offset = proj_off;
        out->proj_transposed = proj_trans;
        std::memcpy(out->view, local_view, sizeof(local_view));
        std::memcpy(out->proj, local_proj, sizeof(local_proj));
        Multiply(local_proj, local_view, out->vp);
        return true;
    }
    if (found_vp) {
        out->kind = CameraLayoutKind::kCombinedViewProj;
        out->vp_offset = vp_off;
        out->vp_transposed = vp_trans;
        std::memcpy(out->vp, local_vp, sizeof(local_vp));
        return true;
    }
    // Reject proj-only (view = Identity) or view-only: without a view component, camera_mv would
    // report zero motion during camera rotation and smear temporal history.
    return false;
}

bool MatricesDiffer(const float current[16], const float previous[16]) {
    float worst = 0.0f;
    for (uint32_t i = 0; i < 16; ++i) {
        const float delta = std::fabs(current[i] - previous[i]) / (1.0f + std::fabs(previous[i]));
        worst = std::max(worst, delta);
    }
    return worst > 0.15f;
}

void DeriveNearFar(const float proj[16], Camera* camera) {
    const bool rev_z =
        std::fabs(proj[10]) < 0.5f && (proj[10] * proj[11] <= 1e-4f) && proj[14] > 0.0f &&
        std::fabs(proj[11]) > 0.5f;
    camera->reversed_z = rev_z;
    if (rev_z) {
        const float abs_p10 = std::fabs(proj[10]);
        if (abs_p10 < 1e-5f) {
            camera->near_plane = proj[14];
            camera->far_plane = proj[14] * 10000.0f;
        } else {
            const float near_plane = proj[14] / (1.0f + abs_p10);
            const float far_plane = proj[14] / abs_p10;
            if (std::isfinite(near_plane) && std::isfinite(far_plane) && near_plane > 0.0f &&
                far_plane > near_plane) {
                camera->near_plane = near_plane;
                camera->far_plane = far_plane;
            }
        }
    } else if (std::fabs(proj[10]) >= 1.0f - 1e-4f && proj[14] < 0.0f &&
               std::fabs(proj[11]) > 0.5f) {
        const float abs_p10 = std::fabs(proj[10]);
        const float near_plane = std::fabs(proj[14]) / abs_p10;
        const float far_plane = abs_p10 > 1.0f + 1e-5f
                                    ? std::fabs(proj[14]) / (abs_p10 - 1.0f)
                                    : near_plane * 10000.0f;
        if (std::isfinite(near_plane) && std::isfinite(far_plane) && near_plane > 0.0f &&
            far_plane > near_plane) {
            camera->near_plane = near_plane;
            camera->far_plane = far_plane;
        }
    }
}

struct UniformMissKey {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
};

struct CameraUboInfo {
    bool valid = false;
    bool from_shared = false;
    uint32_t set = 0;
    uint32_t binding = 0;
    uint64_t offset = 0;
    uint64_t buffer = 0;
};

struct CameraCache {
    std::mutex mutex;
    VkDevice device = VK_NULL_HANDLE;
    uint64_t frame = 0;
    bool evaluated = false;
    bool has_history = false;
    bool has_prev_pos = false;
    Camera current;
    float previous_vp[16] = {0.0f};
    float prev_pos[3] = {0.0f, 0.0f, 0.0f};
    CameraSanity sanity{};
    CameraSlotCache slot;
    std::vector<UniformMissKey> failed_uniforms;
};

CameraCache& GetCameraCache() {
    static CameraCache cache;
    return cache;
}

bool HasFailedUniform(const std::vector<UniformMissKey>& failed, VkBuffer buffer,
                      VkDeviceSize offset) {
    for (const UniformMissKey& key : failed) {
        if (key.buffer == buffer && key.offset == offset) {
            return true;
        }
    }
    return false;
}

bool FinalizeCameraMatch(const ScanMatch& match, bool viewport_y_flipped, bool explicit_key,
                         Camera* camera) {
    float vp[16];
    std::memcpy(vp, match.vp, sizeof(vp));
    const bool has_proj = match.kind == CameraLayoutKind::kSeparateViewProj;
    if (viewport_y_flipped && (!has_proj || match.proj[5] > 0.0f)) {
        ApplyD3DYFlip(vp);
    }
    if (!Invert(vp, camera->inv_view_proj)) {
        return false;
    }
    std::memcpy(camera->view, match.view, sizeof(match.view));
    std::memcpy(camera->proj, match.proj, sizeof(match.proj));
    if (has_proj) {
        DeriveNearFar(match.proj, camera);
    } else {
        camera->reversed_z = IsReversedZViewProj(match.vp);
    }
    camera->valid = true;
    camera->quality = explicit_key ? BINE_CHANNEL_EXACT : BINE_CHANNEL_ESTIMATED;
    return true;
}

bool ReadSharedCamera(const FrameInterceptInput& input, Camera* camera, CameraUboInfo* ubo) {
    if (!input.shared_camera.valid) {
        return false;
    }
    ScanMatch match;
    if (input.shared_camera.has_view && input.shared_camera.has_proj) {
        match.kind = CameraLayoutKind::kSeparateViewProj;
        std::memcpy(match.view, input.shared_camera.view, sizeof(match.view));
        std::memcpy(match.proj, input.shared_camera.proj, sizeof(match.proj));
        std::memcpy(match.vp, input.shared_camera.vp, sizeof(match.vp));
    } else {
        match.kind = CameraLayoutKind::kCombinedViewProj;
        Identity(match.view);
        Identity(match.proj);
        std::memcpy(match.vp, input.shared_camera.vp, sizeof(match.vp));
    }
    if (!FinalizeCameraMatch(match, input.viewport_y_flipped, false, camera)) {
        return false;
    }
    if (input.shared_camera.has_proj && match.kind == CameraLayoutKind::kCombinedViewProj) {
        std::memcpy(camera->proj, input.shared_camera.proj, sizeof(camera->proj));
        DeriveNearFar(input.shared_camera.proj, camera);
    }
    if (ubo != nullptr) {
        ubo->valid = true;
        ubo->from_shared = true;
        ubo->set = input.shared_camera.set;
        ubo->binding = input.shared_camera.binding;
        ubo->offset = input.shared_camera.offset;
        ubo->buffer = input.shared_camera.buffer;
    }
    return true;
}

void DeriveCameraPosition(const Camera& cam, float out[3]) {
    // kSeparateViewProj populates cam.view; kCombinedViewProj leaves it as identity.
    const bool has_view = cam.view[0] != 1.0f || cam.view[5] != 1.0f || cam.view[10] != 1.0f ||
                          cam.view[12] != 0.0f || cam.view[13] != 0.0f || cam.view[14] != 0.0f;
    if (has_view) {
        const float tx = cam.view[12];
        const float ty = cam.view[13];
        const float tz = cam.view[14];
        out[0] = -(cam.view[0] * tx + cam.view[1] * ty + cam.view[2] * tz);
        out[1] = -(cam.view[4] * tx + cam.view[5] * ty + cam.view[6] * tz);
        out[2] = -(cam.view[8] * tx + cam.view[9] * ty + cam.view[10] * tz);
        return;
    }
    const float z = cam.reversed_z ? 0.99f : 0.01f;
    const float* m = cam.inv_view_proj;
    const float wx = m[8] * z + m[12];
    const float wy = m[9] * z + m[13];
    const float wz = m[10] * z + m[14];
    const float ww = m[11] * z + m[15];
    const float inv_w = std::fabs(ww) > 1e-6f ? (1.0f / ww) : 0.0f;
    out[0] = wx * inv_w;
    out[1] = wy * inv_w;
    out[2] = wz * inv_w;
}

bool TryReadCachedSlot(const FrameInterceptInput& input, const CameraSlotCache& slot,
                       Camera* camera, CameraUboInfo* ubo) {
    if (!slot.valid || slot.kind == CameraLayoutKind::kNone) {
        return false;
    }
    for (const FrameUniform& uniform : input.uniforms) {
        if (uniform.set != slot.set || uniform.binding != slot.binding) {
            continue;
        }
        ScanMatch match;
        match.kind = slot.kind;
        if (slot.kind == CameraLayoutKind::kSeparateViewProj) {
            float raw_view[16];
            float raw_proj[16];
            if (!ReadUniform(uniform, slot.view_offset, raw_view, sizeof(raw_view)) ||
                !ReadUniform(uniform, slot.proj_offset, raw_proj, sizeof(raw_proj))) {
                continue;
            }
            if (slot.view_transposed) {
                Transpose(raw_view, match.view);
            } else {
                std::memcpy(match.view, raw_view, sizeof(raw_view));
            }
            if (slot.proj_transposed) {
                Transpose(raw_proj, match.proj);
            } else {
                std::memcpy(match.proj, raw_proj, sizeof(raw_proj));
            }
            if (!LooksView(match.view) || !LooksProjection(match.proj)) {
                continue;
            }
            Multiply(match.proj, match.view, match.vp);
            if (FinalizeCameraMatch(match, input.viewport_y_flipped, false, camera)) {
                if (ubo != nullptr) {
                    ubo->valid = true;
                    ubo->set = uniform.set;
                    ubo->binding = uniform.binding;
                    ubo->offset = static_cast<uint64_t>(uniform.offset + slot.view_offset);
                    ubo->buffer = (uint64_t)uniform.buffer;
                }
                return true;
            }
        } else if (slot.kind == CameraLayoutKind::kCombinedViewProj) {
            float raw_vp[16];
            if (!ReadUniform(uniform, slot.vp_offset, raw_vp, sizeof(raw_vp))) {
                continue;
            }
            if (slot.vp_transposed) {
                Transpose(raw_vp, match.vp);
            } else {
                std::memcpy(match.vp, raw_vp, sizeof(raw_vp));
            }
            if (LooksProjection(match.vp) || !LooksViewProj(match.vp)) {
                continue;
            }
            Identity(match.view);
            Identity(match.proj);
            if (FinalizeCameraMatch(match, input.viewport_y_flipped, false, camera)) {
                if (ubo != nullptr) {
                    ubo->valid = true;
                    ubo->set = uniform.set;
                    ubo->binding = uniform.binding;
                    ubo->offset = static_cast<uint64_t>(uniform.offset + slot.vp_offset);
                    ubo->buffer = (uint64_t)uniform.buffer;
                }
                return true;
            }
        }
    }
    return false;
}

bool ReadCamera(const FrameInterceptInput& input, Camera* camera,
                std::vector<UniformMissKey>* failed_uniforms, CameraSlotCache* slot,
                CameraUboInfo* ubo) {
    uint32_t key_set = 0;
    uint32_t key_binding = 0;
    uint32_t key_offset = 0;
    const bool explicit_key = ParseUbo(
        ProfileOrEnv("BINE_CAMERA_UBO", "camera_ubo"), &key_set, &key_binding, &key_offset);
    if (!explicit_key && input.has_translator_camera) {
        std::vector<float> tbytes;
        for (const FrameUniform& uniform : input.uniforms) {
            if (uniform.set != input.translator_camera_set ||
                uniform.binding != input.translator_camera_binding) {
                continue;
            }
            const size_t rel = input.translator_camera_offset;
            const size_t tsize = ReadableBytes(uniform, rel) & ~static_cast<size_t>(3);
            if (tsize < 64) {
                continue;
            }
            tbytes.assign(tsize / sizeof(float), 0.0f);
            size_t tgot = 0;
            if (!ReadUniform(uniform, rel, tbytes.data(), tbytes.size() * sizeof(float), 64,
                             &tgot) ||
                (tgot & ~static_cast<size_t>(3)) < 64) {
                continue;
            }
            tbytes.resize((tgot & ~static_cast<size_t>(3)) / sizeof(float));
            ScanMatch tmatch;
            Camera tcam;
            if (ScanMatrices(tbytes.data(), tbytes.size() * sizeof(float), &tmatch) &&
                FinalizeCameraMatch(tmatch, input.viewport_y_flipped, true, &tcam)) {
                *camera = tcam;
                if (ubo != nullptr) {
                    ubo->valid = true;
                    ubo->set = uniform.set;
                    ubo->binding = uniform.binding;
                    ubo->offset = static_cast<uint64_t>(uniform.offset + rel);
                    ubo->buffer = (uint64_t)uniform.buffer;
                }
                return true;
            }
        }
    }
    if (!explicit_key && slot != nullptr && slot->valid) {
        if (TryReadCachedSlot(input, *slot, camera, ubo)) {
            return true;
        }
        slot->valid = false;
    }

    int best_rank = 0;
    ScanMatch best_match;
    uint32_t best_set = 0;
    uint32_t best_binding = 0;
    uint64_t best_offset = 0;
    VkBuffer best_buffer = VK_NULL_HANDLE;
    Camera best_camera;

    std::vector<float> bytes;
    for (const FrameUniform& uniform : input.uniforms) {
        if (explicit_key &&
            (uniform.set != key_set || uniform.binding != key_binding)) {
            continue;
        }
        const size_t relative = explicit_key ? key_offset : 0;
        VkDeviceSize effective_offset = uniform.offset;
        if (!AddChecked(&effective_offset, relative)) {
            continue;
        }
        if (failed_uniforms != nullptr &&
            HasFailedUniform(*failed_uniforms, uniform.buffer, effective_offset)) {
            continue;
        }
        const size_t size = ReadableBytes(uniform, relative) & ~static_cast<size_t>(3);
        if (size < 64) {
            if (failed_uniforms != nullptr) {
                failed_uniforms->push_back(UniformMissKey{uniform.buffer, effective_offset});
            }
            continue;
        }
        bytes.assign(size / sizeof(float), 0.0f);
        size_t got = 0;
        // A projection needs 64 bytes and a view another 64: accept an update history that covers
        // less than the whole descriptor range, as long as it is gapless from the start.
        const bool read_ok = ReadUniform(uniform, relative, bytes.data(),
                                         bytes.size() * sizeof(float), 64, &got);
        got &= ~static_cast<size_t>(3);
        if (!read_ok || got < 64) {
            if (failed_uniforms != nullptr) {
                failed_uniforms->push_back(UniformMissKey{uniform.buffer, effective_offset});
            }
            continue;
        }
        bytes.resize(got / sizeof(float));
        ScanMatch match;
        if (!ScanMatrices(bytes.data(), bytes.size() * sizeof(float), &match)) {
            if (failed_uniforms != nullptr) {
                failed_uniforms->push_back(UniformMissKey{uniform.buffer, effective_offset});
            }
            continue;
        }
        Camera candidate_cam;
        if (!FinalizeCameraMatch(match, input.viewport_y_flipped, explicit_key, &candidate_cam)) {
            if (failed_uniforms != nullptr) {
                failed_uniforms->push_back(UniformMissKey{uniform.buffer, effective_offset});
            }
            continue;
        }
        int rank = 1;
        if (match.kind == CameraLayoutKind::kSeparateViewProj) {
            rank = 3;
        } else if (HasNonZeroTranslation(match.vp)) {
            rank = 2;
        }
        if (rank > best_rank) {
            best_rank = rank;
            best_match = match;
            best_set = uniform.set;
            best_binding = uniform.binding;
            best_offset = static_cast<uint64_t>(effective_offset) +
                          (match.kind == CameraLayoutKind::kSeparateViewProj ? match.view_offset
                                                                             : match.vp_offset);
            best_buffer = uniform.buffer;
            best_camera = candidate_cam;
            if (rank == 3 || explicit_key) {
                break;
            }
        }
    }
    if (best_rank == 0) {
        return false;
    }
    *camera = best_camera;
    if (ubo != nullptr) {
        ubo->valid = true;
        ubo->set = best_set;
        ubo->binding = best_binding;
        ubo->offset = best_offset;
        ubo->buffer = (uint64_t)best_buffer;
    }
    if (!explicit_key && slot != nullptr) {
        slot->valid = true;
        slot->set = best_set;
        slot->binding = best_binding;
        slot->kind = best_match.kind;
        slot->view_offset = best_match.view_offset;
        slot->view_transposed = best_match.view_transposed;
        slot->proj_offset = best_match.proj_offset;
        slot->proj_transposed = best_match.proj_transposed;
        slot->vp_offset = best_match.vp_offset;
        slot->vp_transposed = best_match.vp_transposed;
    }
    return true;
}

} // namespace

Camera CameraFor(const FrameInterceptInput& input) {
    CameraCache& cache = GetCameraCache();
    std::scoped_lock guard{cache.mutex};
    if (cache.device != input.device.device) {
        // A different VkDevice starts with no history: reprojecting across devices would smear
        // one game's shot into another's.
        cache.device = input.device.device;
        cache.frame = 0;
        cache.evaluated = false;
        cache.has_history = false;
        cache.has_prev_pos = false;
        cache.current = Camera{};
        std::memset(cache.previous_vp, 0, sizeof(cache.previous_vp));
        std::memset(cache.prev_pos, 0, sizeof(cache.prev_pos));
        cache.sanity = CameraSanity{};
        cache.slot = CameraSlotCache{};
        cache.failed_uniforms.clear();
    }
    if (cache.evaluated && (cache.frame == input.frame || input.duplicate_scene_frame)) {
        return cache.current;
    }
    if (GetScaleMode() == ScaleMode::kDrsViewport && !IsDrsPreUiInsertion()) {
        // Non-upscaler passes in drs_viewport (e.g. catalog logging on Pass 1/2) use
        // Frames::CurrentFrame() which can differ from DrsViewport's monotonic eff_frame
        // during early next-frame recording or headless multi-submit. Never mutate temporal
        // camera history (cache.frame / previous_vp / slot) outside the pre-UI upscaler pass.
        Camera probe;
        if (!input.uniforms.empty()) {
            ReadCamera(input, &probe, nullptr, nullptr, nullptr);
        }
        return probe;
    }
    if (cache.frame != input.frame) {
        cache.frame = input.frame;
        cache.evaluated = false;
        cache.failed_uniforms.clear();
    }
    if (cache.evaluated) {
        return cache.current;
    }
    if (!input.shared_camera.valid && input.uniforms.empty()) {
        return Camera{};
    }
    Camera camera;
    CameraUboInfo ubo;
    if (!ReadSharedCamera(input, &camera, &ubo) &&
        !ReadCamera(input, &camera, &cache.failed_uniforms, &cache.slot, &ubo)) {
        return camera; // a later pass in the same frame may carry the UBO
    }
    float current_vp[16];
    const bool vp_valid = Invert(camera.inv_view_proj, current_vp);
    if (vp_valid) {
        camera.has_current_vp = true;
        std::memcpy(camera.current_vp, current_vp, sizeof(current_vp));
    }
    float vp_max_delta = 0.0f;
    bool vp_stuck = false;
    if (cache.has_history) {
        std::memcpy(camera.prev_view_proj, cache.previous_vp, sizeof(cache.previous_vp));
        if (vp_valid) {
            for (int i = 0; i < 16; ++i) {
                vp_max_delta = std::max(vp_max_delta, std::fabs(current_vp[i] - cache.previous_vp[i]));
            }
            vp_stuck = (vp_max_delta == 0.0f);
        }
        camera.cut = vp_valid && MatricesDiffer(current_vp, cache.previous_vp);
    } else {
        if (vp_valid) {
            std::memcpy(camera.prev_view_proj, current_vp, sizeof(current_vp));
        } else {
            Identity(camera.prev_view_proj);
        }
        camera.cut = true; // first valid frame: no history to reproject yet
    }
    float cur_pos[3] = {0.0f, 0.0f, 0.0f};
    DeriveCameraPosition(camera, cur_pos);
    float pos_delta = 0.0f;
    if (cache.has_prev_pos) {
        const float dx = cur_pos[0] - cache.prev_pos[0];
        const float dy = cur_pos[1] - cache.prev_pos[1];
        const float dz = cur_pos[2] - cache.prev_pos[2];
        pos_delta = std::sqrt(dx * dx + dy * dy + dz * dz);
    }
    cache.sanity.valid = ubo.valid;
    cache.sanity.has_history = cache.has_history;
    cache.sanity.vp_stuck = vp_stuck;
    cache.sanity.from_shared = ubo.from_shared;
    cache.sanity.set = ubo.set;
    cache.sanity.binding = ubo.binding;
    cache.sanity.offset = ubo.offset;
    cache.sanity.buffer = ubo.buffer;
    cache.sanity.vp_max_delta = vp_max_delta;
    cache.sanity.pos_delta = pos_delta;
    std::memcpy(cache.prev_pos, cur_pos, sizeof(cur_pos));
    cache.has_prev_pos = true;
    cache.current = camera;
    cache.evaluated = true;
    if (vp_valid) {
        std::memcpy(cache.previous_vp, current_vp, sizeof(cache.previous_vp));
        cache.has_history = true;
    }
    return camera;
}

CameraSanity LastCameraSanity() {
    CameraCache& cache = GetCameraCache();
    std::scoped_lock guard{cache.mutex};
    return cache.sanity;
}

bool LastCameraViewProj(float out_vp[16], bool* out_has_prev, float out_prev_vp[16]) {
    CameraCache& cache = GetCameraCache();
    std::scoped_lock guard{cache.mutex};
    if (!cache.has_history) {
        return false;
    }
    if (out_vp != nullptr) {
        std::memcpy(out_vp, cache.previous_vp, sizeof(cache.previous_vp));
    }
    if (out_has_prev != nullptr) {
        *out_has_prev = cache.has_history;
    }
    if (out_prev_vp != nullptr) {
        std::memcpy(out_prev_vp, cache.previous_vp, sizeof(cache.previous_vp));
    }
    return true;
}

void Reset() {
    CameraCache& cache = GetCameraCache();
    std::scoped_lock guard{cache.mutex};
    cache.device = VK_NULL_HANDLE;
    cache.frame = 0;
    cache.evaluated = false;
    cache.has_history = false;
    cache.has_prev_pos = false;
    cache.current = Camera{};
    std::memset(cache.previous_vp, 0, sizeof(cache.previous_vp));
    std::memset(cache.prev_pos, 0, sizeof(cache.prev_pos));
    cache.sanity = CameraSanity{};
    cache.slot = CameraSlotCache{};
    cache.failed_uniforms.clear();
    Registry& registry = GetRegistry();
    std::scoped_lock registry_guard{registry.mutex};
    for (Registry::SetShard& shard : registry.set_shards) {
        std::scoped_lock shard_guard{shard.mutex};
        shard.sets.clear();
    }
    registry.buffers.clear();
    registry.maps.clear();
    registry.memory_host_cached.clear();
    registry.phys_mem_props.clear();
    registry.updates.clear();
    {
        DrsTelemetryRegistry& reg = GetDrsTelemetry();
        std::scoped_lock drs_guard{reg.mutex};
        reg.per_device.clear();
        reg.fallback = DeviceDrsTelemetry{};
    }
    {
        SynthesizedFrameState& state = GetSynthesizedFrameState();
        std::scoped_lock frame_guard{state.mutex};
        state.upscaled_frame = UINT64_MAX;
    }
    detail::g_scale_mode.store(-1, std::memory_order_release);
    detail::g_configured_by_profile.store(-1, std::memory_order_release);
    detail::g_configured_jitter_mode.store(-1, std::memory_order_release);
}

// --- recording hooks ---------------------------------------------------------

void NoteBuffer(VkDevice device, VkBuffer buffer, VkDeviceSize size) {
    if (!Active() || buffer == VK_NULL_HANDLE) {
        return;
    }
    Registry& registry = GetRegistry();
    std::scoped_lock guard{registry.mutex};
    BufferInfo info;
    info.size = size;
    info.device = device;
    registry.buffers[buffer] = info;
}

void ForgetBuffer(VkBuffer buffer) {
    if (!Active()) {
        return;
    }
    Registry& registry = GetRegistry();
    std::scoped_lock guard{registry.mutex};
    registry.buffers.erase(buffer);
    registry.updates.erase(buffer);
}

void NoteBufferMemory(VkDevice device, VkBuffer buffer, VkDeviceMemory memory,
                      VkDeviceSize offset) {
    if (!Active()) {
        return;
    }
    Registry& registry = GetRegistry();
    std::scoped_lock guard{registry.mutex};
    const auto it = registry.buffers.find(buffer);
    if (it != registry.buffers.end()) {
        it->second.memory = memory;
        it->second.memory_offset = offset;
        it->second.device = device;
    }
}

void NoteMemoryAllocation(VkDevice /*device*/, VkDeviceMemory memory, uint32_t memory_type_index,
                          VkPhysicalDevice physical, VkInstance instance,
                          PFN_vkGetInstanceProcAddr next_gipa) {
    if (!Active() || memory == VK_NULL_HANDLE) {
        return;
    }
    Registry& registry = GetRegistry();
    std::scoped_lock guard{registry.mutex};
    bool host_cached = true;
    if (physical != VK_NULL_HANDLE) {
        auto prop_it = registry.phys_mem_props.find(physical);
        if (prop_it == registry.phys_mem_props.end() && instance != VK_NULL_HANDLE &&
            next_gipa != nullptr) {
            const auto get_mem = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
                next_gipa(instance, "vkGetPhysicalDeviceMemoryProperties"));
            if (get_mem != nullptr) {
                VkPhysicalDeviceMemoryProperties props{};
                get_mem(physical, &props);
                prop_it = registry.phys_mem_props.emplace(physical, props).first;
            }
        }
        if (prop_it != registry.phys_mem_props.end() &&
            memory_type_index < prop_it->second.memoryTypeCount) {
            host_cached = (prop_it->second.memoryTypes[memory_type_index].propertyFlags &
                           VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
        }
    }
    registry.memory_host_cached[memory] = host_cached;
    const auto map_it = registry.maps.find(memory);
    if (map_it != registry.maps.end()) {
        map_it->second.host_cached = host_cached;
    }
}

void NoteMemoryHostCached(VkDeviceMemory memory, bool host_cached) {
    if (!Active() || memory == VK_NULL_HANDLE) {
        return;
    }
    Registry& registry = GetRegistry();
    std::scoped_lock guard{registry.mutex};
    registry.memory_host_cached[memory] = host_cached;
    const auto map_it = registry.maps.find(memory);
    if (map_it != registry.maps.end()) {
        map_it->second.host_cached = host_cached;
    }
}

void ForgetMemoryAllocation(VkDeviceMemory memory) {
    if (!Active()) {
        return;
    }
    Registry& registry = GetRegistry();
    std::scoped_lock guard{registry.mutex};
    registry.memory_host_cached.erase(memory);
}

void NoteMemoryMap(VkDevice device, VkDeviceMemory memory, void* pointer, VkDeviceSize offset,
                   VkDeviceSize size) {
    if (!Active() || memory == VK_NULL_HANDLE || pointer == nullptr) {
        return;
    }
    Registry& registry = GetRegistry();
    std::scoped_lock guard{registry.mutex};
    bool host_cached = true;
    const auto hc_it = registry.memory_host_cached.find(memory);
    if (hc_it != registry.memory_host_cached.end()) {
        host_cached = hc_it->second;
    }
    registry.maps[memory] = MemoryMap{pointer, offset, size, device, host_cached};
}

void ForgetMemoryMap(VkDeviceMemory memory) {
    if (!Active()) {
        return;
    }
    Registry& registry = GetRegistry();
    std::scoped_lock guard{registry.mutex};
    registry.maps.erase(memory);
}

void NoteCmdUpdateBuffer(VkDevice device, VkBuffer buffer, VkDeviceSize offset, const void* data,
                         VkDeviceSize size) {
    if (!Active() || buffer == VK_NULL_HANDLE || data == nullptr || size == 0) {
        return;
    }
    Registry& registry = GetRegistry();
    std::scoped_lock guard{registry.mutex};
    UpdateBytes update;
    update.offset = offset;
    update.device = device;
    const size_t copy = static_cast<size_t>(std::min<VkDeviceSize>(size, kMaxUniformBytes));
    update.bytes.resize(copy);
    std::memcpy(update.bytes.data(), data, copy);
    std::vector<UpdateBytes>& updates = registry.updates[buffer];
    // Keep the latest few ranges: engines often update view and projection with separate
    // vkCmdUpdateBuffer calls, and each range must stay readable.
    if (updates.size() >= 8) {
        updates.erase(updates.begin());
    }
    updates.push_back(std::move(update));
}

struct DescriptorKindFlags {
    bool is_uniform = false;
    bool is_storage_dynamic = false;
    bool is_dynamic = false;
};

DescriptorKindFlags ClassifyUniformDescriptor(VkDescriptorType kind) {
    DescriptorKindFlags out;
    out.is_storage_dynamic = (kind == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC);
    out.is_uniform = (kind == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
                      kind == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC);
    out.is_dynamic = out.is_storage_dynamic || (kind == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC);
    return out;
}

void ClearOrDropUniformSlot(Registry::SetMap& sets, VkDescriptorSet set, uint32_t binding,
                            uint32_t first, uint32_t count) {
    const auto it = sets.find(set);
    if (it != sets.end()) {
        RemoveUniformRange(&it->second, binding, first, count);
    }
}

namespace {
std::atomic<bool> g_mutable_descriptors_possible{false};
} // namespace

void SetMutableDescriptorsPossible(bool possible) {
    if (possible) {
        g_mutable_descriptors_possible.store(true, std::memory_order_release);
    }
}

void NoteDescriptorWrites(VkDevice device, uint32_t count, const VkWriteDescriptorSet* writes) {
    if (!Active() || writes == nullptr || count == 0) {
        return;
    }
    // A set layout fixes each binding's descriptor type, so without mutable descriptors an image /
    // sampler / texel write can never replace a uniform slot. Such writes (most of what a game
    // writes per draw) skip the lock entirely.
    const bool mutable_possible = g_mutable_descriptors_possible.load(std::memory_order_acquire);
    bool relevant = mutable_possible;
    for (uint32_t i = 0; i < count && !relevant; ++i) {
        const DescriptorKindFlags flags = ClassifyUniformDescriptor(writes[i].descriptorType);
        relevant = flags.is_uniform || flags.is_storage_dynamic;
    }
    if (!relevant) {
        return;
    }
    Registry& registry = GetRegistry();
    for (uint32_t i = 0; i < count; ++i) {
        const VkWriteDescriptorSet& write = writes[i];
        if (write.dstSet == VK_NULL_HANDLE) {
            continue;
        }
        const DescriptorKindFlags flags = ClassifyUniformDescriptor(write.descriptorType);
        if (!flags.is_uniform && !flags.is_storage_dynamic && !mutable_possible) {
            continue;
        }
        Registry::SetShard& shard = ShardOf(registry, write.dstSet);
        std::scoped_lock guard{shard.mutex};
        if (!flags.is_uniform && !flags.is_storage_dynamic) {
            ClearOrDropUniformSlot(shard.sets, write.dstSet, write.dstBinding,
                                   write.dstArrayElement, write.descriptorCount);
            continue;
        }
        std::vector<UniformBinding>& bindings = shard.sets[write.dstSet];
        RemoveUniformRange(&bindings, write.dstBinding, write.dstArrayElement,
                           write.descriptorCount);
        for (uint32_t element = 0; element < write.descriptorCount; ++element) {
            VkBuffer buf = VK_NULL_HANDLE;
            VkDeviceSize off = 0;
            VkDeviceSize rng = 0;
            if (!flags.is_storage_dynamic && write.pBufferInfo != nullptr) {
                const VkDescriptorBufferInfo& info = write.pBufferInfo[element];
                buf = info.buffer;
                off = info.offset;
                rng = info.range;
            }
            if (buf == VK_NULL_HANDLE && !flags.is_dynamic) {
                continue;
            }
            UpsertUniform(&bindings, UniformBinding{write.dstBinding, write.dstArrayElement + element,
                                                    buf, off, rng, flags.is_dynamic,
                                                    flags.is_storage_dynamic, device});
        }
    }
}

void NoteUniformTemplateLocked(Registry::SetMap& sets, VkDevice device, VkDescriptorSet set,
                               uint32_t binding, uint32_t first, uint32_t count,
                               VkDescriptorType type, const void* data, size_t stride) {
    if (count == 0) {
        return;
    }
    const DescriptorKindFlags flags = ClassifyUniformDescriptor(type);
    if (!flags.is_uniform && !flags.is_storage_dynamic) {
        ClearOrDropUniformSlot(sets, set, binding, first, count);
        return;
    }
    std::vector<UniformBinding>& bindings = sets[set];
    RemoveUniformRange(&bindings, binding, first, count);
    const unsigned char* base = static_cast<const unsigned char*>(data);
    const bool storage_dynamic = flags.is_storage_dynamic;
    const bool dynamic = flags.is_dynamic;
    for (uint32_t element = 0; element < count; ++element) {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
        VkDeviceSize range = 0;
        if (!storage_dynamic && base != nullptr) {
            const auto* info =
                reinterpret_cast<const VkDescriptorBufferInfo*>(base + element * stride);
            buffer = info->buffer;
            offset = info->offset;
            range = info->range;
        }
        if (buffer == VK_NULL_HANDLE && !dynamic) {
            continue;
        }
        UpsertUniform(&bindings,
                      UniformBinding{binding, first + element, buffer, offset, range, dynamic,
                                     storage_dynamic, device});
    }
}

void NoteUniformTemplate(VkDevice device, VkDescriptorSet set, uint32_t binding, uint32_t first,
                         uint32_t count, VkDescriptorType type, const void* data, size_t stride) {
    if (!Active() || set == VK_NULL_HANDLE || count == 0) {
        return;
    }
    Registry::SetShard& shard = ShardOf(GetRegistry(), set);
    std::scoped_lock guard{shard.mutex};
    NoteUniformTemplateLocked(shard.sets, device, set, binding, first, count, type, data, stride);
}

void NoteUniformTemplateBatch(VkDevice device, VkDescriptorSet set,
                              const Descriptors::UpdateTemplateEntry* entries, size_t entry_count,
                              const void* data) {
    if (!Active() || set == VK_NULL_HANDLE || entries == nullptr || entry_count == 0) {
        return;
    }
    Registry::SetShard& shard = ShardOf(GetRegistry(), set);
    std::scoped_lock guard{shard.mutex};
    const unsigned char* base = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < entry_count; ++i) {
        const Descriptors::UpdateTemplateEntry& entry = entries[i];
        const void* entry_data = base != nullptr ? base + entry.offset : nullptr;
        NoteUniformTemplateLocked(shard.sets, device, set, entry.binding, entry.dst_array_element,
                                  entry.count, entry.type, entry_data, entry.stride);
    }
}

void RemoveUniformRange(VkDescriptorSet set, uint32_t binding, uint32_t first, uint32_t count) {
    if (!Active() || set == VK_NULL_HANDLE) {
        return;
    }
    Registry::SetShard& shard = ShardOf(GetRegistry(), set);
    std::scoped_lock guard{shard.mutex};
    const auto it = shard.sets.find(set);
    if (it != shard.sets.end()) {
        RemoveUniformRange(&it->second, binding, first, count);
    }
}

void CopyUniformSets(VkDevice device, uint32_t count, const VkCopyDescriptorSet* copies) {
    if (!Active() || copies == nullptr) {
        return;
    }
    Registry& registry = GetRegistry();
    for (uint32_t i = 0; i < count; ++i) {
        const VkCopyDescriptorSet& copy = copies[i];
        if (copy.srcSet == VK_NULL_HANDLE || copy.dstSet == VK_NULL_HANDLE ||
            copy.descriptorCount == 0) {
            continue;
        }
        std::vector<UniformBinding> source;
        {
            Registry::SetShard& src_shard = ShardOf(registry, copy.srcSet);
            std::scoped_lock src_guard{src_shard.mutex};
            const auto source_it = src_shard.sets.find(copy.srcSet);
            if (source_it != src_shard.sets.end()) {
                for (const UniformBinding& entry : source_it->second) {
                    if (entry.binding != copy.srcBinding ||
                        entry.element < copy.srcArrayElement ||
                        entry.element - copy.srcArrayElement >= copy.descriptorCount) {
                        continue;
                    }
                    source.push_back(entry);
                }
            }
        }
        Registry::SetShard& dst_shard = ShardOf(registry, copy.dstSet);
        std::scoped_lock dst_guard{dst_shard.mutex};
        const auto target_it = dst_shard.sets.find(copy.dstSet);
        if (target_it == dst_shard.sets.end() && source.empty()) {
            continue;
        }
        std::vector<UniformBinding>& target = dst_shard.sets[copy.dstSet];
        // The source was snapshotted above, so a self-copy with overlapping ranges is safe. The
        // destination range is replaced as a whole: copying a non-uniform (or empty) descriptor
        // over a uniform one must drop the old entry.
        RemoveUniformRange(&target, copy.dstBinding, copy.dstArrayElement, copy.descriptorCount);
        for (const UniformBinding& entry : source) {
            UniformBinding moved = entry;
            moved.binding = copy.dstBinding;
            moved.element = copy.dstArrayElement + (entry.element - copy.srcArrayElement);
            moved.device = device;
            UpsertUniform(&target, moved);
        }
    }
}

void ForgetDescriptorSet(VkDescriptorSet set) {
    if (!Active()) {
        return;
    }
    Registry::SetShard& shard = ShardOf(GetRegistry(), set);
    std::scoped_lock guard{shard.mutex};
    shard.sets.erase(set);
}

uint32_t DynamicDescriptorCount(VkDescriptorSet set) {
    if (!Active()) {
        return 0;
    }
    Registry::SetShard& shard = ShardOf(GetRegistry(), set);
    std::scoped_lock guard{shard.mutex};
    const auto it = shard.sets.find(set);
    if (it == shard.sets.end()) {
        return 0;
    }
    uint32_t count = 0;
    for (const UniformBinding& binding : it->second) {
        if (binding.dynamic) {
            ++count;
        }
    }
    return count;
}

void CollectUniforms(VkDevice device, const std::vector<VkDescriptorSet>& sets,
                     const std::vector<std::vector<uint32_t>>& dynamic_offsets,
                     std::vector<FrameUniform>* out) {
    if (!Active() || out == nullptr) {
        return;
    }
    Registry& registry = GetRegistry();
    for (size_t set_index = 0; set_index < sets.size(); ++set_index) {
        Registry::SetShard& shard = ShardOf(registry, sets[set_index]);
        std::scoped_lock guard{shard.mutex};
        const auto it = shard.sets.find(sets[set_index]);
        if (it == shard.sets.end()) {
            continue;
        }
        const std::vector<uint32_t>* offsets =
            set_index < dynamic_offsets.size() ? &dynamic_offsets[set_index] : nullptr;
        size_t offset_index = 0;
        for (const UniformBinding& binding : it->second) {
            if (binding.device != VK_NULL_HANDLE && binding.device != device) {
                continue;
            }
            VkDeviceSize dynamic = 0;
            if (binding.dynamic) {
                // The dynamic-offset list is ordered exactly like the dynamic descriptors of the
                // set. Without a recorded offset the base descriptor slice would be a different
                // UBO, so the range is skipped instead of reporting a bogus camera.
                if (offsets == nullptr || offset_index >= offsets->size()) {
                    ++offset_index;
                    continue;
                }
                dynamic = (*offsets)[offset_index++];
            }
            if (binding.storage || binding.buffer == VK_NULL_HANDLE) {
                continue;
            }
            FrameUniform uniform;
            uniform.set = static_cast<uint32_t>(set_index);
            uniform.binding = binding.binding;
            uniform.buffer = binding.buffer;
            uniform.offset = binding.offset + dynamic;
            uniform.range = binding.range;
            uniform.dynamic = binding.dynamic;
            out->push_back(uniform);
        }
    }
}

void ForgetDevice(VkDevice device) {
    if (device == VK_NULL_HANDLE) {
        return;
    }
    {
        DrsTelemetryRegistry& reg = GetDrsTelemetry();
        std::scoped_lock drs_guard{reg.mutex};
        reg.per_device.erase(device);
    }
    {
        CameraCache& cache = GetCameraCache();
        std::scoped_lock guard{cache.mutex};
        if (cache.device == device) {
            cache.device = VK_NULL_HANDLE;
            cache.frame = 0;
            cache.evaluated = false;
            cache.has_history = false;
            cache.current = Camera{};
            std::memset(cache.previous_vp, 0, sizeof(cache.previous_vp));
            cache.slot = CameraSlotCache{};
            cache.failed_uniforms.clear();
        }
    }
    Registry& registry = GetRegistry();
    std::scoped_lock guard{registry.mutex};
    for (auto it = registry.buffers.begin(); it != registry.buffers.end();) {
        if (it->second.device == device) {
            registry.updates.erase(it->first);
            it = registry.buffers.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = registry.maps.begin(); it != registry.maps.end();) {
        if (it->second.device == device) {
            registry.memory_host_cached.erase(it->first);
            it = registry.maps.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = registry.updates.begin(); it != registry.updates.end();) {
        bool mine = false;
        for (const UpdateBytes& update : it->second) {
            mine = mine || update.device == device;
        }
        if (mine) {
            it = registry.updates.erase(it);
        } else {
            ++it;
        }
    }
    for (Registry::SetShard& shard : registry.set_shards) {
        std::scoped_lock shard_guard{shard.mutex};
        for (auto it = shard.sets.begin(); it != shard.sets.end();) {
            std::vector<UniformBinding>& bindings = it->second;
            bindings.erase(std::remove_if(bindings.begin(), bindings.end(),
                                          [device](const UniformBinding& binding) {
                                              return binding.device == device;
                                          }),
                           bindings.end());
            if (bindings.empty()) {
                it = shard.sets.erase(it);
            } else {
                ++it;
            }
        }
    }
}

} // namespace BineShaderMods::FramePipeline::Synthesized
