// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: the Insert menu's model (overlay_model.h).
//
// The model is deliberately independent of Vulkan and X11: it owns the menu selection, the live
// settings (upscaler, preset/render_scale, sharpness, scale_mode), the control-file commands and
// the profile writer. overlay_input.cpp feeds it keys/commands, overlay_render.cpp draws a
// snapshot and applies sharpness, and the frame pipeline reads the atomic live values.
//
// Initialisation comes from the same per-game profile as the rest of the layer
// (implicit_profile.cpp):
//   overlay=1            menu enabled (default 1 when the layer is active)
//   overlay_key=Insert   X11 keysym name
//   sharpness=0.0        0..1, step 0.05
//   render_scale=0.59    preset (0.67/0.59/0.50/0.33/1.0)
//   scale_mode=...       native_split | drs_viewport | swapchain_upscale (restart-only)
//   overlay_upscaler=off|builtin|external   explicit menu choice (optional)
// The menu writes the same keys back on "save"; existing unrelated profile lines and comments are
// preserved.

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>

namespace BineShaderMods::Overlay {

enum class UpscalerMode : int {
    kOff = 0,
    kBuiltin = 1,
    kExternal = 2,
};

enum class Preset : int {
    kQuality = 0,
    kBalanced = 1,
    kPerformance = 2,
    kUltraPerformance = 3,
    kNative = 4,
    kCount = 5,
};

enum class ScaleMode : int {
    kNativeSplit = 0,
    kDrsViewport = 1,
    kSwapchainUpscale = 2,
    kCount = 3,
};

enum class MenuTab : int {
    kUpscaler = 0,
    kTelemetry = 1,
    kProfile = 2,
    kCount = 3,
};

enum class ReactiveMode : int {
    kAuto = 0,
    kLegacy = 1,
    kOff = 2,
    kCount = 3,
};

constexpr int kMaxMenuItems = 8;
constexpr size_t kMaxMenuItemText = 128;

struct MenuItemSnapshot {
    char label[40] = {};
    char value[kMaxMenuItemText] = {};
    bool selected = false;
    bool enabled = true;
    bool restart = false;
    bool is_slider = false;
    bool is_readonly = false;
    float slider_value = 0.0f;
};

struct MenuSnapshot {
    bool open = false;
    MenuTab tab = MenuTab::kUpscaler;
    int selected = 0;
    int item_count = 0;
    char header_badge[128] = {};
    MenuItemSnapshot items[kMaxMenuItems];
};

/// Reads the profile/environment once (and again after ResetForTest, which the unit test uses).
void Initialize();
void ResetForTest();

namespace detail {
// Hot-path copies of the menu state, defined in overlay_model.cpp. The layer reads them on every
// command (DrsViewport::Active, FramePipeline::Requested, the overlay draw), so they are published
// atomically by PublishLocked() instead of taking g_mutex.
extern std::atomic<bool> g_initialized_atomic;
extern std::atomic<bool> g_enabled_atomic;
extern std::atomic<int> g_upscaler_atomic;
extern std::atomic<bool> g_explicit_upscaler_atomic;
extern std::atomic<const char*> g_plugin_atomic;
extern std::atomic<bool> g_suppress_plugin_atomic;
extern std::atomic<int> g_reactive_mode_atomic;
extern std::atomic<bool> g_mip_bias_atomic;
extern std::atomic<uint32_t> g_publish_epoch;
void BumpPublishEpoch();
} // namespace detail

inline bool Enabled() {
    if (!detail::g_initialized_atomic.load(std::memory_order_acquire)) {
        Initialize();
    }
    return detail::g_enabled_atomic.load(std::memory_order_acquire);
}
bool IsOpen();
void Toggle();
void Close();
void MoveSelection(int delta);
void SwitchTab(int delta);
void SetTab(MenuTab tab);
MenuTab CurrentTab();
void Adjust(int delta);
void Activate();

/// Applies one line of the control file / `bine-mod-ctl overlay`: toggle, open, close, up, down,
/// left, right, enter, escape, save, upscaler=..., preset=..., sharpness=..., render_scale=...,
/// scale_mode=... Returns true when the settings changed.
bool HandleCommand(const char* line);

/// Writes the live settings into the game's profile. SaveProfileTo is the path-only form used by
/// the unit test; SaveProfile uses ImplicitProfile::ProfilePath()/SuggestedProfilePath().
bool SaveProfile();
bool SaveProfileTo(const std::string& path);

MenuSnapshot Snapshot();

// Live values read by overlay_render.cpp and the frame pipeline. Atomics: the game thread may
// evaluate a pass while the present thread changes a menu item.
float Sharpness();
float RuntimeRenderScale(); ///< 0 when the profile's render_scale stays authoritative
inline UpscalerMode Upscaler() {
    if (!detail::g_initialized_atomic.load(std::memory_order_acquire)) {
        Initialize();
    }
    return static_cast<UpscalerMode>(
        detail::g_upscaler_atomic.load(std::memory_order_acquire));
}
bool ExternalAvailable();
const char* KeyName();
const char* PresetLabel(Preset preset);
float PresetScaleValue(Preset preset);
const char* ScaleModeName(ScaleMode mode);

/// The plugin the menu wants the frame host to load. Null when the menu must not override the
/// profile's `plugin=` (off, or no bundled upscaler next to the layer). The returned pointer is
/// stable for the process lifetime.
inline const char* RuntimePluginPath() {
    if (!detail::g_initialized_atomic.load(std::memory_order_acquire)) {
        Initialize();
    }
    return detail::g_plugin_atomic.load(std::memory_order_acquire);
}
/// Backend override for libbine_upscaler's host struct: "none" forces the built-in spatial path,
/// a path or "fsr3" selects the external backend, null leaves the profile/environment value alone.
const char* HostBackendPath();
void NoteActiveUpscalerPath(const char* path);
const char* ActiveUpscalerPath();
void NoteTelemetrySnapshot(const char* backend_text, const char* res_text, const char* drs_text,
                           const char* plugin_text, const char* badge_text);
void NoteCpuTelemetry(uint32_t layer_cpu_us, uint32_t submit_us, uint32_t present_us,
                      uint32_t input_us) noexcept;
void GetCpuTelemetry(uint32_t* out_layer_cpu_us, uint32_t* out_submit_us,
                     uint32_t* out_present_us, uint32_t* out_input_us) noexcept;
inline ReactiveMode ReactiveSetting() {
    if (!detail::g_initialized_atomic.load(std::memory_order_acquire)) {
        Initialize();
    }
    return static_cast<ReactiveMode>(
        detail::g_reactive_mode_atomic.load(std::memory_order_relaxed));
}
inline bool MipBiasEnabled() {
    if (!detail::g_initialized_atomic.load(std::memory_order_acquire)) {
        Initialize();
    }
    return detail::g_mip_bias_atomic.load(std::memory_order_relaxed);
}
inline bool SuppressFramePlugin() { ///< the configured plugin is an upscaler and the menu says off
    if (!detail::g_initialized_atomic.load(std::memory_order_acquire)) {
        Initialize();
    }
    return detail::g_suppress_plugin_atomic.load(std::memory_order_acquire);
}
/// Whether the menu's upscaler value came from overlay_upscaler= or a user action. When it did
/// not, "off" only means "no frame plugin": a profile's scale_mode still drives the layer.
inline bool UpscalerChoiceExplicit() {
    if (!detail::g_initialized_atomic.load(std::memory_order_acquire)) {
        Initialize();
    }
    return detail::g_explicit_upscaler_atomic.load(std::memory_order_acquire);
}
void SetPluginResetHook(void (*hook)());
void RequestPluginReset();

void NoteStatus(const char* text);
const char* StatusText();

const char* ControlPath();
const char* StatusPath();

} // namespace BineShaderMods::Overlay
