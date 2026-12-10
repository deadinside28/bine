// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: the Insert menu's model (overlay_model.h).

#include "overlay_model.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include "implicit_profile.h"
#include "layer_state.h"

namespace BineShaderMods::Overlay {

namespace {

struct MenuState {
    bool initialized = false;
    bool enabled = false;
    bool open = false;
    int selected = 0;
    UpscalerMode upscaler = UpscalerMode::kOff;
    Preset preset = Preset::kNative;
    bool preset_custom = false;
    float profile_scale = 0.0f;        // render_scale= from the profile, 0 when unset
    float render_scale_override = 0.0f; // 0 = the profile value stays authoritative
    float sharpness = 0.0f;
    ScaleMode scale_mode = ScaleMode::kNativeSplit;
    bool scale_mode_changed = false;
    bool external_available = false;
    bool builtin_available = false;
    bool configured_upscaler = false;
    bool configured_role = false;
    bool explicit_upscaler = false; // overlay_upscaler= or an explicit menu choice
    std::string key = "Insert";
    std::string plugin_profile;  // plugin= from the profile (never replaced unless explicit)
    std::string plugin_builtin; // bundled libbine_upscaler.so (or the profile's upscaler plugin)
    std::string backend;        // upscaler_backend= from the profile (default: fsr3 if present)
    std::string empty_backend = "none"; // forces the plugin's built-in spatial path
    std::string ctl_path;
    std::string status_path;
    std::string status_text;
    std::string profile_path;
    bool save_ok = false;
};

std::mutex g_mutex;
MenuState g;

} // namespace

namespace detail {
std::atomic<bool> g_initialized_atomic{false};
std::atomic<bool> g_enabled_atomic{false};
std::atomic<int> g_upscaler_atomic{0};
std::atomic<bool> g_explicit_upscaler_atomic{false};
std::atomic<const char*> g_plugin_atomic{nullptr};
/// SuppressFramePlugin() for the hot path (every command checks DrsViewport::Active()).
std::atomic<bool> g_suppress_plugin_atomic{false};
std::atomic<uint32_t> g_publish_epoch{1};

void BumpPublishEpoch() {
    const uint32_t next = g_publish_epoch.fetch_add(1, std::memory_order_acq_rel) + 1u;
    if (next == 0u) {
        g_publish_epoch.fetch_add(1, std::memory_order_acq_rel);
    }
}
} // namespace detail

namespace {

using detail::g_enabled_atomic;
using detail::g_explicit_upscaler_atomic;
using detail::g_initialized_atomic;
using detail::g_plugin_atomic;
using detail::g_suppress_plugin_atomic;
using detail::g_upscaler_atomic;

std::vector<std::unique_ptr<std::string>> g_stable_strings;
std::atomic<bool> g_open_atomic{false};
std::atomic<float> g_sharpness_atomic{0.0f};
std::atomic<float> g_render_scale_atomic{0.0f};
std::atomic<const char*> g_backend_atomic{nullptr};
void (*g_plugin_reset_hook)() = nullptr;

const char* ProfileOrEnv(const char* env, const char* key) {
    return ImplicitProfile::Lookup(env, key);
}

bool EqualsNoCase(const char* left, const char* right) {
    if (left == nullptr || right == nullptr) {
        return false;
    }
    while (*left != '\0' && *right != '\0') {
        char a = *left++;
        char b = *right++;
        if (a >= 'A' && a <= 'Z') {
            a = static_cast<char>(a - 'A' + 'a');
        }
        if (b >= 'A' && b <= 'Z') {
            b = static_cast<char>(b - 'A' + 'a');
        }
        if (a != b) {
            return false;
        }
    }
    return *left == '\0' && *right == '\0';
}

bool ContainsNoCase(const std::string& haystack, const char* needle) {
    if (needle == nullptr || needle[0] == '\0') {
        return true;
    }
    const size_t length = std::strlen(needle);
    if (haystack.size() < length) {
        return false;
    }
    for (size_t i = 0; i + length <= haystack.size(); ++i) {
        bool equal = true;
        for (size_t j = 0; j < length; ++j) {
            char a = haystack[i + j];
            char b = needle[j];
            if (a >= 'A' && a <= 'Z') {
                a = static_cast<char>(a - 'A' + 'a');
            }
            if (b >= 'A' && b <= 'Z') {
                b = static_cast<char>(b - 'A' + 'a');
            }
            if (a != b) {
                equal = false;
                break;
            }
        }
        if (equal) {
            return true;
        }
    }
    return false;
}

std::string BaseName(const std::string& path) {
    const size_t slash = path.find_last_of("/\\");
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

std::string DirName(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? std::string{"."} : path.substr(0, slash);
}

bool ParseBool(const char* text, bool fallback) {
    if (text == nullptr || text[0] == '\0') {
        return fallback;
    }
    if (EqualsNoCase(text, "0") || EqualsNoCase(text, "false") || EqualsNoCase(text, "no") ||
        EqualsNoCase(text, "off")) {
        return false;
    }
    return true;
}

float ParseFloat(const char* text) {
    if (text == nullptr || text[0] == '\0') {
        return NAN;
    }
    char* end = nullptr;
    const float value = std::strtof(text, &end);
    if (end == text || !std::isfinite(value)) {
        return NAN;
    }
    return value;
}

float QuantizeSharpness(float value) {
    value = std::clamp(value, 0.0f, 1.0f);
    return std::round(value * 20.0f) / 20.0f;
}

Preset PresetFromName(const char* name) {
    if (EqualsNoCase(name, "quality") || EqualsNoCase(name, "качество")) {
        return Preset::kQuality;
    }
    if (EqualsNoCase(name, "balanced") || EqualsNoCase(name, "balance")) {
        return Preset::kBalanced;
    }
    if (EqualsNoCase(name, "performance") || EqualsNoCase(name, "perf")) {
        return Preset::kPerformance;
    }
    if (EqualsNoCase(name, "ultra") || EqualsNoCase(name, "ultra_performance") ||
        EqualsNoCase(name, "ultra-performance")) {
        return Preset::kUltraPerformance;
    }
    if (EqualsNoCase(name, "native") || EqualsNoCase(name, "натив")) {
        return Preset::kNative;
    }
    return Preset::kCount;
}

ScaleMode ScaleModeFromName(const char* name) {
    if (EqualsNoCase(name, "native_split") || EqualsNoCase(name, "native")) {
        return ScaleMode::kNativeSplit;
    }
    if (EqualsNoCase(name, "drs_viewport") || EqualsNoCase(name, "drs")) {
        return ScaleMode::kDrsViewport;
    }
    if (EqualsNoCase(name, "swapchain_upscale") || EqualsNoCase(name, "swapchain")) {
        return ScaleMode::kSwapchainUpscale;
    }
    return ScaleMode::kCount;
}

UpscalerMode UpscalerFromName(const char* name) {
    if (EqualsNoCase(name, "off") || EqualsNoCase(name, "0") || EqualsNoCase(name, "none")) {
        return UpscalerMode::kOff;
    }
    if (EqualsNoCase(name, "builtin") || EqualsNoCase(name, "bine") ||
        EqualsNoCase(name, "spatial") || EqualsNoCase(name, "temporal")) {
        return UpscalerMode::kBuiltin;
    }
    if (EqualsNoCase(name, "external") || EqualsNoCase(name, "backend") ||
        EqualsNoCase(name, "fsr3") || EqualsNoCase(name, "fsr")) {
        return UpscalerMode::kExternal;
    }
    return static_cast<UpscalerMode>(-1);
}

Preset NearestPreset(float scale) {
    Preset best = Preset::kNative;
    float best_distance = 1e9f;
    for (int i = 0; i < static_cast<int>(Preset::kCount); ++i) {
        const Preset preset = static_cast<Preset>(i);
        const float distance = std::fabs(PresetScaleValue(preset) - scale);
        if (distance < best_distance) {
            best_distance = distance;
            best = preset;
        }
    }
    return best;
}

std::string SiblingUpscalerPath() {
    Dl_info info{};
    if (dladdr(reinterpret_cast<void*>(&SiblingUpscalerPath), &info) == 0 ||
        info.dli_fname == nullptr) {
        return {};
    }
    const std::string directory = DirName(info.dli_fname);
    const std::string candidate = directory + "/libbine_upscaler.so";
    return access(candidate.c_str(), R_OK) == 0 ? candidate : std::string{};
}

std::string SiblingFsr3BackendPath() {
    Dl_info info{};
    if (dladdr(reinterpret_cast<void*>(&SiblingFsr3BackendPath), &info) == 0 ||
        info.dli_fname == nullptr) {
        return {};
    }
    const std::string directory = DirName(info.dli_fname);
    const std::string candidate = directory + "/libbine_upscaler_fsr3.so";
    return access(candidate.c_str(), R_OK) == 0 ? candidate : std::string{};
}

std::string RuntimeDirectory() {
    if (const char* value = std::getenv("XDG_RUNTIME_DIR"); value != nullptr && value[0] != '\0') {
        return std::string{value} + "/bine";
    }
    if (const char* value = std::getenv("HOME"); value != nullptr && value[0] != '\0') {
        return std::string{value} + "/.cache/bine";
    }
    return "/tmp/bine-overlay";
}

std::string BuildControlPath() {
    if (const char* value = std::getenv("BINE_OVERLAY_CTL"); value != nullptr && value[0] != '\0') {
        return value;
    }
    return RuntimeDirectory() + "/overlay.ctl";
}

std::string BuildStatusPath() {
    if (const char* value = std::getenv("BINE_OVERLAY_STATUS");
        value != nullptr && value[0] != '\0') {
        return value;
    }
    const std::string ctl = BuildControlPath();
    return DirName(ctl) + "/overlay.status";
}

std::string SuggestedProfilePath() {
    const char* path = ImplicitProfile::SuggestedProfilePath();
    return path != nullptr ? std::string{path} : std::string{};
}

void StoreRuntimeString(std::atomic<const char*>& slot, const std::string* value) {
    if (value == nullptr) {
        slot.store(nullptr, std::memory_order_release);
        return;
    }
    const char* current = slot.load(std::memory_order_acquire);
    if (current != nullptr && std::strcmp(current, value->c_str()) == 0) {
        return;
    }
    auto holder = std::make_unique<std::string>(*value);
    slot.store(holder->c_str(), std::memory_order_release);
    g_stable_strings.push_back(std::move(holder));
}

/// Publishes every value the hot paths read. Called with g_mutex held.
void PublishLocked() {
    g_enabled_atomic.store(g.enabled, std::memory_order_release);
    g_open_atomic.store(g.enabled && g.open, std::memory_order_release);
    g_upscaler_atomic.store(static_cast<int>(g.upscaler), std::memory_order_release);
    g_explicit_upscaler_atomic.store(g.explicit_upscaler, std::memory_order_release);
    g_sharpness_atomic.store(g.sharpness, std::memory_order_release);
    g_render_scale_atomic.store(g.render_scale_override, std::memory_order_release);

    // A profile may select an upscaler explicitly while keeping the Insert menu hidden.
    const bool manage_upscaler = g.enabled || (g.explicit_upscaler && ImplicitProfile::Active());
    const std::string* runtime_plugin = nullptr;
    if (manage_upscaler && g.upscaler != UpscalerMode::kOff) {
        if (g.explicit_upscaler) {
            // The user picked the menu's own upscaler: load it instead of a profile plugin.
            if (!g.plugin_builtin.empty()) {
                runtime_plugin = &g.plugin_builtin;
            }
        } else if (g.configured_upscaler) {
            // The profile configured the upscaler (role or an upscaler-named plugin). Keep its
            // plugin= if there is one; otherwise use the bundled temporal upscaler.
            if (!g.plugin_profile.empty()) {
                runtime_plugin = &g.plugin_profile;
            } else if (!g.plugin_builtin.empty()) {
                runtime_plugin = &g.plugin_builtin;
            }
        }
    }
    StoreRuntimeString(g_plugin_atomic, runtime_plugin);
    // "off" unloads the plugin the menu considers its upscaler. A profile that merely uses a
    // non-upscaler frame plugin (denoiser etc.) or scale_mode without a plugin keeps it.
    g_suppress_plugin_atomic.store(manage_upscaler && g.upscaler == UpscalerMode::kOff &&
                                       g.configured_upscaler && !g.plugin_profile.empty(),
                                   std::memory_order_release);

    const std::string* backend_override = nullptr;
    if (manage_upscaler) {
        if (g.upscaler == UpscalerMode::kBuiltin) {
            backend_override = &g.empty_backend;
        } else if (g.upscaler == UpscalerMode::kExternal) {
            backend_override = &g.backend;
        }
    }
    StoreRuntimeString(g_backend_atomic, backend_override);
    detail::BumpPublishEpoch();
}

void InitializeLocked() {
    if (g.initialized) {
        return;
    }
    g.initialized = true;
    const bool layer_active = ImplicitProfile::Active();
    g.enabled = layer_active &&
                ParseBool(ProfileOrEnv("BINE_OVERLAY", "overlay"), /*fallback=*/true);
    if (const char* key = ProfileOrEnv("BINE_OVERLAY_KEY", "overlay_key");
        key != nullptr && key[0] != '\0') {
        g.key = key;
    }
    if (const float sharpness = ParseFloat(ProfileOrEnv("BINE_SHARPNESS", "sharpness"));
        std::isfinite(sharpness)) {
        g.sharpness = QuantizeSharpness(sharpness);
    }

    const char* scale_mode = ProfileOrEnv("BINE_SCALE_MODE", "scale_mode");
    const ScaleMode parsed_mode = ScaleModeFromName(scale_mode);
    g.scale_mode = parsed_mode != ScaleMode::kCount ? parsed_mode : ScaleMode::kNativeSplit;

    if (const float scale = ParseFloat(ProfileOrEnv("BINE_RENDER_SCALE", "render_scale"));
        std::isfinite(scale) && scale >= 0.25f && scale <= 1.0f) {
        g.profile_scale = scale;
        g.preset = NearestPreset(scale);
        g.preset_custom = std::fabs(PresetScaleValue(g.preset) - scale) > 0.005f;
    } else {
        g.preset = Preset::kNative;
    }

    const char* backend = ProfileOrEnv("BINE_UPSCALER_BACKEND", "upscaler_backend");
    const bool backend_forced_none =
        backend != nullptr &&
        (backend[0] == '\0' || EqualsNoCase(backend, "none") ||
         EqualsNoCase(backend, "off") || EqualsNoCase(backend, "spatial"));
    if (backend != nullptr && !backend_forced_none) {
        g.backend = backend;
    } else if (backend == nullptr && !SiblingFsr3BackendPath().empty()) {
        g.backend = "fsr3";
    }
    const char* plugin = ProfileOrEnv("BINE_FRAME_PIPELINE_PLUGIN", "plugin");
    const std::string configured_plugin = plugin != nullptr ? plugin : std::string{};
    const bool configured_plugin_is_upscaler =
        !configured_plugin.empty() && ContainsNoCase(BaseName(configured_plugin), "upscaler");
    g.plugin_profile = configured_plugin;
    g.plugin_builtin =
        configured_plugin_is_upscaler ? configured_plugin : SiblingUpscalerPath();
    g.builtin_available = !g.plugin_builtin.empty();
    g.external_available = g.builtin_available && !g.backend.empty();

    const char* role = ProfileOrEnv("BINE_UPSCALER_ROLE", "upscaler_role");
    const char* scenario = ProfileOrEnv("BINE_FRAME_SCENARIO_HINT", "scenario");
    g.configured_role =
        (role != nullptr && (EqualsNoCase(role, "synthesized") || EqualsNoCase(role, "layer") ||
                             EqualsNoCase(role, "on") || EqualsNoCase(role, "1"))) ||
        (scenario != nullptr && (EqualsNoCase(scenario, "synthesized") ||
                                 EqualsNoCase(scenario, "synthesized_layer")));
    // scale_mode alone does not make the menu the owner of a frame plugin: without plugin= or
    // upscaler_role the profile keeps working exactly as before (swapchain_upscale's blit needs no
    // plugin) and the menu starts in "off".
    g.configured_upscaler = configured_plugin_is_upscaler || g.configured_role;

    const char* explicit_mode = ProfileOrEnv("BINE_OVERLAY_UPSCALER", "overlay_upscaler");
    const UpscalerMode parsed_upscaler = UpscalerFromName(explicit_mode);
    if (parsed_upscaler != static_cast<UpscalerMode>(-1)) {
        g.upscaler = parsed_upscaler;
        g.explicit_upscaler = true;
    } else if (g.configured_upscaler) {
        if (backend_forced_none) {
            g.upscaler = UpscalerMode::kBuiltin;
        } else {
            g.upscaler = g.external_available ? UpscalerMode::kExternal : UpscalerMode::kBuiltin;
        }
    } else {
        g.upscaler = UpscalerMode::kOff;
    }
    if (g.upscaler == UpscalerMode::kBuiltin && !g.builtin_available) {
        g.upscaler = UpscalerMode::kOff;
    }
    if (g.upscaler == UpscalerMode::kExternal && !g.external_available) {
        g.upscaler = g.builtin_available ? UpscalerMode::kBuiltin : UpscalerMode::kOff;
    }

    g.ctl_path = BuildControlPath();
    g.status_path = BuildStatusPath();
    g.profile_path = SuggestedProfilePath();
    if (g.status_text.empty()) {
        g.status_text = g.enabled ? "ready" : "overlay disabled";
    }
    PublishLocked();
}

bool WriteFileAtomic(const std::string& path, const std::string& content) {
    if (path.empty()) {
        return false;
    }
    std::string parent = DirName(path);
    if (parent != "." && !parent.empty()) {
        std::string current;
        size_t position = parent[0] == '/' ? 1 : 0;
        while (position <= parent.size()) {
            const size_t slash = parent.find('/', position);
            current = parent.substr(0, slash == std::string::npos ? parent.size() : slash);
            if (!current.empty() && mkdir(current.c_str(), 0755) != 0 && errno != EEXIST) {
                return false;
            }
            if (slash == std::string::npos) {
                break;
            }
            position = slash + 1;
        }
    }
    const std::string temporary =
        path + ".tmp." + std::to_string(static_cast<long long>(getpid()));
    const int descriptor =
        open(temporary.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (descriptor < 0) {
        return false;
    }
    size_t written = 0;
    bool ok = true;
    while (written < content.size()) {
        const ssize_t count =
            write(descriptor, content.data() + written, content.size() - written);
        if (count <= 0) {
            ok = false;
            break;
        }
        written += static_cast<size_t>(count);
    }
    if (ok && fsync(descriptor) != 0) {
        ok = false;
    }
    if (close(descriptor) != 0) {
        ok = false;
    }
    if (!ok) {
        unlink(temporary.c_str());
        return false;
    }
    if (rename(temporary.c_str(), path.c_str()) != 0) {
        unlink(temporary.c_str());
        return false;
    }
    return true;
}

struct SaveValues {
    bool enabled = true;
    bool explicit_upscaler = false;
    std::string key;
    float sharpness = 0.0f;
    float render_scale = 1.0f;
    ScaleMode scale_mode = ScaleMode::kNativeSplit;
    UpscalerMode upscaler = UpscalerMode::kOff;
};

SaveValues SnapshotForSaveLocked() {
    SaveValues values;
    values.enabled = g.enabled;
    // Saving an untouched menu must not turn a scale_mode-only profile into an explicit
    // overlay_upscaler=off: that key would disable the profile's scale_mode on the next launch.
    values.explicit_upscaler = g.explicit_upscaler;
    values.key = g.key;
    values.sharpness = g.sharpness;
    values.render_scale = g.render_scale_override > 0.0f
                              ? g.render_scale_override
                              : (g.profile_scale > 0.0f ? g.profile_scale
                                                        : PresetScaleValue(g.preset));
    values.scale_mode = g.scale_mode;
    values.upscaler = g.upscaler;
    return values;
}

std::string UpscalerKeyValue(UpscalerMode mode) {
    switch (mode) {
    case UpscalerMode::kBuiltin:
        return "builtin";
    case UpscalerMode::kExternal:
        return "external";
    default:
        return "off";
    }
}

bool SaveProfileToInternal(const std::string& path, const SaveValues& values) {
    if (path.empty()) {
        return false;
    }
    std::vector<std::string> lines;
    if (std::FILE* file = std::fopen(path.c_str(), "r"); file != nullptr) {
        char buffer[1024];
        std::string pending;
        while (std::fgets(buffer, sizeof(buffer), file) != nullptr) {
            pending += buffer;
            while (true) {
                const size_t newline = pending.find('\n');
                if (newline == std::string::npos) {
                    break;
                }
                std::string line = pending.substr(0, newline);
                if (!line.empty() && line.back() == '\r') {
                    line.pop_back();
                }
                lines.push_back(std::move(line));
                pending.erase(0, newline + 1);
            }
        }
        if (!pending.empty()) {
            if (!pending.empty() && pending.back() == '\r') {
                pending.pop_back();
            }
            lines.push_back(std::move(pending));
        }
        std::fclose(file);
    }

    std::vector<const char*> replaced = {"enabled",     "overlay", "overlay_key", "sharpness",
                                         "render_scale", "scale_mode"};
    if (values.explicit_upscaler) {
        replaced.push_back("overlay_upscaler");
    }
    bool enabled_written = false;
    std::vector<std::string> output;
    output.reserve(lines.size() + 8);
    for (const std::string& line : lines) {
        const size_t first = line.find_first_not_of(" \t");
        if (first == std::string::npos || line[first] == '#') {
            output.push_back(line);
            continue;
        }
        const size_t equals = line.find('=', first);
        if (equals == std::string::npos) {
            output.push_back(line);
            continue;
        }
        std::string key = line.substr(first, equals - first);
        const size_t last = key.find_last_not_of(" \t");
        if (last != std::string::npos) {
            key.resize(last + 1);
        }
        bool replace = false;
        for (const char* candidate : replaced) {
            if (key == candidate) {
                replace = true;
                break;
            }
        }
        if (!replace) {
            output.push_back(line);
            continue;
        }
        if (key == "enabled") {
            output.push_back("enabled=1");
            enabled_written = true;
        }
    }
    if (!enabled_written) {
        output.insert(output.begin(), "enabled=1");
    }
    char scale[32];
    std::snprintf(scale, sizeof(scale), "%.2f", values.render_scale);
    char sharpness[32];
    std::snprintf(sharpness, sizeof(sharpness), "%.2f", values.sharpness);
    output.emplace_back("# bine overlay (written by the Insert menu)");
    output.emplace_back("overlay=1");
    output.emplace_back("overlay_key=" + values.key);
    if (values.explicit_upscaler) {
        output.emplace_back("overlay_upscaler=" + UpscalerKeyValue(values.upscaler));
    }
    output.emplace_back("scale_mode=" + std::string(ScaleModeName(values.scale_mode)));
    output.emplace_back("render_scale=" + std::string(scale));
    output.emplace_back("sharpness=" + std::string(sharpness));
    std::string content;
    for (const std::string& line : output) {
        content += line;
        content += '\n';
    }
    return WriteFileAtomic(path, content);
}

UpscalerMode CycleUpscalerLocked(UpscalerMode current, int delta) {
    std::vector<UpscalerMode> order{UpscalerMode::kOff};
    if (g.builtin_available) {
        order.push_back(UpscalerMode::kBuiltin);
    }
    if (g.external_available) {
        order.push_back(UpscalerMode::kExternal);
    }
    int index = 0;
    for (size_t i = 0; i < order.size(); ++i) {
        if (order[i] == current) {
            index = static_cast<int>(i);
            break;
        }
    }
    const int count = static_cast<int>(order.size());
    index = ((index + delta) % count + count) % count;
    return order[static_cast<size_t>(index)];
}

void SetSharpnessLocked(float value) {
    g.sharpness = QuantizeSharpness(value);
}

void SetRenderScaleLocked(float value, bool custom) {
    if (!std::isfinite(value) || value < 0.25f || value > 1.0f) {
        return;
    }
    g.render_scale_override = value;
    g.preset_custom = custom;
    g.preset = custom ? NearestPreset(value) : g.preset;
}

bool RestartNeededForPresetLocked() {
    return g.scale_mode != ScaleMode::kDrsViewport;
}

} // namespace

float PresetScaleValue(Preset preset) {
    switch (preset) {
    case Preset::kQuality:
        return 0.67f;
    case Preset::kBalanced:
        return 0.59f;
    case Preset::kPerformance:
        return 0.50f;
    case Preset::kUltraPerformance:
        return 0.33f;
    case Preset::kNative:
    default:
        return 1.00f;
    }
}

const char* PresetLabel(Preset preset) {
    switch (preset) {
    case Preset::kQuality:
        return "Quality 0.67";
    case Preset::kBalanced:
        return "Balanced 0.59";
    case Preset::kPerformance:
        return "Performance 0.50";
    case Preset::kUltraPerformance:
        return "Ultra Performance 0.33";
    case Preset::kNative:
    default:
        return "Native 1.00";
    }
}

const char* ScaleModeName(ScaleMode mode) {
    switch (mode) {
    case ScaleMode::kDrsViewport:
        return "drs_viewport";
    case ScaleMode::kSwapchainUpscale:
        return "swapchain_upscale";
    case ScaleMode::kNativeSplit:
    default:
        return "native_split";
    }
}

void Initialize() {
    if (g_initialized_atomic.load(std::memory_order_acquire)) {
        return;
    }
    std::scoped_lock guard{g_mutex};
    InitializeLocked();
    g_initialized_atomic.store(true, std::memory_order_release);
}

void ResetForTest() {
    std::scoped_lock guard{g_mutex};
    g = MenuState{};
    g_initialized_atomic.store(false);
    detail::BumpPublishEpoch();
    g_stable_strings.clear();
    g_plugin_reset_hook = nullptr;
    g_enabled_atomic.store(false);
    g_open_atomic.store(false);
    g_upscaler_atomic.store(0);
    g_explicit_upscaler_atomic.store(false);
    g_sharpness_atomic.store(0.0f);
    g_render_scale_atomic.store(0.0f);
    g_plugin_atomic.store(nullptr);
    g_suppress_plugin_atomic.store(false);
    g_backend_atomic.store(nullptr);
}

bool IsOpen() {
    Initialize();
    return g_enabled_atomic.load(std::memory_order_acquire) &&
           g_open_atomic.load(std::memory_order_acquire);
}

void Toggle() {
    std::scoped_lock guard{g_mutex};
    InitializeLocked();
    if (!g.enabled) {
        return;
    }
    g.open = !g.open;
    PublishLocked();
}

void Close() {
    std::scoped_lock guard{g_mutex};
    InitializeLocked();
    g.open = false;
    PublishLocked();
}

void MoveSelection(int delta) {
    std::scoped_lock guard{g_mutex};
    InitializeLocked();
    if (!g.enabled || delta == 0) {
        return;
    }
    g.selected = ((g.selected + delta) % 6 + 6) % 6;
}

void Adjust(int delta) {
    if (delta == 0) {
        return;
    }
    bool reset_plugin = false;
    {
        std::scoped_lock guard{g_mutex};
        InitializeLocked();
        if (!g.enabled) {
            return;
        }
        switch (g.selected) {
        case 0: {
            const UpscalerMode next = CycleUpscalerLocked(g.upscaler, delta);
            reset_plugin = next != g.upscaler;
            if (reset_plugin) {
                g.explicit_upscaler = true;
            }
            g.upscaler = next;
            break;
        }
        case 1: {
            const int count = static_cast<int>(ScaleMode::kCount);
            int mode = (static_cast<int>(g.scale_mode) + delta) % count;
            mode = (mode + count) % count;
            if (static_cast<ScaleMode>(mode) != g.scale_mode) {
                g.scale_mode = static_cast<ScaleMode>(mode);
                g.scale_mode_changed = true;
            }
            break;
        }
        case 2: {
            if (g.preset_custom) {
                // A custom profile scale starts from the nearest preset; the first change
                // replaces it with the profile preset scale.
                g.preset_custom = false;
                g.render_scale_override = PresetScaleValue(g.preset);
                break;
            }
            int preset = (static_cast<int>(g.preset) + delta) %
                         static_cast<int>(Preset::kCount);
            preset = (preset + static_cast<int>(Preset::kCount)) %
                     static_cast<int>(Preset::kCount);
            g.preset = static_cast<Preset>(preset);
            g.render_scale_override = PresetScaleValue(g.preset);
            break;
        }
        case 3:
            SetSharpnessLocked(g.sharpness + static_cast<float>(delta) * 0.05f);
            break;
        default:
            break;
        }
        PublishLocked();
    }
    if (reset_plugin) {
        RequestPluginReset();
    }
}

void Activate() {
    void (*reset_hook)() = nullptr;
    {
        std::scoped_lock guard{g_mutex};
        InitializeLocked();
        if (!g.enabled) {
            return;
        }
        switch (g.selected) {
        case 0: {
            const UpscalerMode next = CycleUpscalerLocked(g.upscaler, 1);
            if (next != g.upscaler) {
                g.upscaler = next;
                g.explicit_upscaler = true;
                reset_hook = g_plugin_reset_hook;
            }
            PublishLocked();
            break;
        }
        case 1: {
            const int count = static_cast<int>(ScaleMode::kCount);
            g.scale_mode = static_cast<ScaleMode>((static_cast<int>(g.scale_mode) + 1) % count);
            g.scale_mode_changed = true;
            PublishLocked();
            break;
        }
        case 2: {
            const int count = static_cast<int>(Preset::kCount);
            g.preset = static_cast<Preset>((static_cast<int>(g.preset) + 1) % count);
            g.preset_custom = false;
            g.render_scale_override = PresetScaleValue(g.preset);
            PublishLocked();
            break;
        }
        case 3:
            SetSharpnessLocked(g.sharpness + 0.05f);
            PublishLocked();
            break;
        case 4:
            break; // SaveProfile below, outside the lock
        default:
            break;
        }
    }
    if (reset_hook != nullptr) {
        reset_hook();
    }
    bool save = false;
    {
        std::scoped_lock guard{g_mutex};
        save = g.enabled && g.selected == 4;
    }
    if (save) {
        SaveProfile();
    } else {
        std::scoped_lock guard{g_mutex};
        if (g.selected == 5) {
            g.open = false;
            PublishLocked();
        }
    }
}

bool HandleCommand(const char* line) {
    if (line == nullptr) {
        return false;
    }
    std::string command{line};
    const size_t first = command.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return false;
    }
    const size_t last = command.find_last_not_of(" \t\r\n");
    command = command.substr(first, last - first + 1);
    if (command.empty() || command[0] == '#') {
        return false;
    }
    const size_t equals = command.find('=');
    if (equals == std::string::npos) {
        if (command == "toggle") {
            Toggle();
            return true;
        }
        if (command == "open") {
            std::scoped_lock guard{g_mutex};
            InitializeLocked();
            if (g.enabled) {
                g.open = true;
                PublishLocked();
                return true;
            }
            return false;
        }
        if (command == "close") {
            Close();
            return true;
        }
        if (command == "up") {
            MoveSelection(-1);
            return true;
        }
        if (command == "down") {
            MoveSelection(1);
            return true;
        }
        if (command == "left") {
            Adjust(-1);
            return true;
        }
        if (command == "right") {
            Adjust(1);
            return true;
        }
        if (command == "enter") {
            Activate();
            return true;
        }
        if (command == "escape") {
            Close();
            return true;
        }
        if (command == "save") {
            return SaveProfile();
        }
        return false;
    }

    std::string key = command.substr(0, equals);
    std::string value = command.substr(equals + 1);
    const size_t key_last = key.find_last_not_of(" \t");
    key = key_last == std::string::npos ? std::string{} : key.substr(0, key_last + 1);
    const size_t value_first = value.find_first_not_of(" \t");
    const size_t value_last = value.find_last_not_of(" \t");
    value = value_first == std::string::npos
                ? std::string{}
                : value.substr(value_first, value_last - value_first + 1);

    if (key == "preset") {
        const Preset preset = PresetFromName(value.c_str());
        if (preset == Preset::kCount) {
            const float scale = ParseFloat(value.c_str());
            if (!std::isfinite(scale) || scale < 0.25f || scale > 1.0f) {
                return false;
            }
            std::scoped_lock guard{g_mutex};
            InitializeLocked();
            if (!g.enabled) {
                return false;
            }
            SetRenderScaleLocked(scale, /*custom=*/true);
            PublishLocked();
            return true;
        }
        std::scoped_lock guard{g_mutex};
        InitializeLocked();
        if (!g.enabled) {
            return false;
        }
        g.preset = preset;
        g.preset_custom = false;
        g.render_scale_override = PresetScaleValue(preset);
        PublishLocked();
        return true;
    }
    if (key == "sharpness") {
        const float sharpness = ParseFloat(value.c_str());
        if (!std::isfinite(sharpness)) {
            return false;
        }
        std::scoped_lock guard{g_mutex};
        InitializeLocked();
        if (!g.enabled) {
            return false;
        }
        SetSharpnessLocked(sharpness);
        PublishLocked();
        return true;
    }
    if (key == "render_scale") {
        const float scale = ParseFloat(value.c_str());
        if (!std::isfinite(scale) || scale < 0.25f || scale > 1.0f) {
            return false;
        }
        std::scoped_lock guard{g_mutex};
        InitializeLocked();
        if (!g.enabled) {
            return false;
        }
        SetRenderScaleLocked(scale, /*custom=*/true);
        PublishLocked();
        return true;
    }
    if (key == "upscaler") {
        const UpscalerMode mode = UpscalerFromName(value.c_str());
        if (mode == static_cast<UpscalerMode>(-1)) {
            return false;
        }
        bool reset_plugin = false;
        {
            std::scoped_lock guard{g_mutex};
            InitializeLocked();
            if (!g.enabled) {
                return false;
            }
            if (mode == UpscalerMode::kBuiltin && !g.builtin_available) {
                return false;
            }
            if (mode == UpscalerMode::kExternal && !g.external_available) {
                return false;
            }
            reset_plugin = mode != g.upscaler || !g.explicit_upscaler;
            g.upscaler = mode;
            g.explicit_upscaler = true;
            PublishLocked();
        }
        if (reset_plugin) {
            RequestPluginReset();
        }
        return true;
    }
    if (key == "scale_mode") {
        const ScaleMode mode = ScaleModeFromName(value.c_str());
        if (mode == ScaleMode::kCount) {
            return false;
        }
        std::scoped_lock guard{g_mutex};
        InitializeLocked();
        if (!g.enabled) {
            return false;
        }
        g.scale_mode = mode;
        g.scale_mode_changed = true;
        PublishLocked();
        return true;
    }
    return false;
}

bool SaveProfile() {
    std::string path;
    SaveValues values;
    {
        std::scoped_lock guard{g_mutex};
        InitializeLocked();
        path = g.profile_path;
        values = SnapshotForSaveLocked();
    }
    if (path.empty()) {
        NoteStatus("save: no profile path");
        return false;
    }
    const bool ok = SaveProfileToInternal(path, values);
    {
        std::scoped_lock guard{g_mutex};
        g.save_ok = ok;
        g.status_text = ok ? "saved: " + path : "save failed: " + path;
    }
    return ok;
}

bool SaveProfileTo(const std::string& path) {
    SaveValues values;
    {
        std::scoped_lock guard{g_mutex};
        InitializeLocked();
        values = SnapshotForSaveLocked();
    }
    return SaveProfileToInternal(path, values);
}

MenuSnapshot Snapshot() {
    MenuSnapshot snapshot;
    std::scoped_lock guard{g_mutex};
    InitializeLocked();
    snapshot.open = g.enabled && g.open;
    snapshot.selected = g.selected;
    snapshot.item_count = 6;

    auto set_item = [&](int index, const char* label, const std::string& value, bool enabled,
                        bool restart) {
        if (index < 0 || index >= kMaxMenuItems) {
            return;
        }
        MenuItemSnapshot& item = snapshot.items[index];
        std::snprintf(item.label, sizeof(item.label), "%s", label);
        std::snprintf(item.value, sizeof(item.value), "%s", value.c_str());
        item.selected = index == g.selected;
        item.enabled = enabled;
        item.restart = restart;
    };

    const char* upscaler_value = "off";
    if (g.upscaler == UpscalerMode::kBuiltin) {
        upscaler_value = "spatial";
    } else if (g.upscaler == UpscalerMode::kExternal) {
        upscaler_value = (EqualsNoCase(g.backend.c_str(), "fsr3") ||
                          ContainsNoCase(g.backend, "fsr3"))
                             ? "FSR 3.1"
                             : "external backend";
    }
    set_item(0, "Upscaler", upscaler_value, true, false);
    set_item(1, "Scale mode", std::string{ScaleModeName(g.scale_mode)} + " (after restart)",
             true, true);

    std::string preset_value;
    if (g.render_scale_override > 0.0f && g.preset_custom) {
        char text[64];
        std::snprintf(text, sizeof(text), "custom %.2f", g.render_scale_override);
        preset_value = text;
    } else {
        preset_value = PresetLabel(g.preset);
    }
    if (RestartNeededForPresetLocked()) {
        preset_value += " (after restart)";
    }
    set_item(2, "Preset", preset_value, true, RestartNeededForPresetLocked());

    char sharpness[32];
    std::snprintf(sharpness, sizeof(sharpness), "%.2f", g.sharpness);
    set_item(3, "Sharpness", sharpness, true, false);
    set_item(4, "Save profile", g.save_ok ? "saved" : "write settings", true, false);
    set_item(5, "Close", "Esc / Insert", true, false);
    return snapshot;
}

float Sharpness() {
    Initialize();
    return g_sharpness_atomic.load(std::memory_order_acquire);
}

float RuntimeRenderScale() {
    Initialize();
    return g_render_scale_atomic.load(std::memory_order_acquire);
}

bool ExternalAvailable() {
    std::scoped_lock guard{g_mutex};
    InitializeLocked();
    return g.external_available;
}

const char* KeyName() {
    Initialize();
    std::scoped_lock guard{g_mutex};
    return g.key.c_str();
}

const char* HostBackendPath() {
    Initialize();
    return g_backend_atomic.load(std::memory_order_acquire);
}

namespace {
std::mutex g_active_path_mutex;
char g_active_path[96]{};
} // namespace

void NoteActiveUpscalerPath(const char* path) {
    std::scoped_lock guard{g_active_path_mutex};
    if (path == nullptr || path[0] == '\0') {
        g_active_path[0] = '\0';
        return;
    }
    std::snprintf(g_active_path, sizeof(g_active_path), "%s", path);
}

const char* ActiveUpscalerPath() {
    thread_local char copy[96];
    std::scoped_lock guard{g_active_path_mutex};
    if (g_active_path[0] == '\0') {
        return nullptr;
    }
    std::snprintf(copy, sizeof(copy), "%s", g_active_path);
    return copy;
}

void SetPluginResetHook(void (*hook)()) {
    std::scoped_lock guard{g_mutex};
    g_plugin_reset_hook = hook;
}

void RequestPluginReset() {
    void (*hook)() = nullptr;
    {
        std::scoped_lock guard{g_mutex};
        hook = g_plugin_reset_hook;
    }
    if (hook != nullptr) {
        hook();
    }
}

void NoteStatus(const char* text) {
    if (text == nullptr) {
        return;
    }
    std::scoped_lock guard{g_mutex};
    g.status_text = text;
}

const char* StatusText() {
    Initialize();
    thread_local std::string copy;
    {
        std::scoped_lock guard{g_mutex};
        copy = g.status_text;
    }
    return copy.c_str();
}

const char* ControlPath() {
    Initialize();
    std::scoped_lock guard{g_mutex};
    return g.ctl_path.c_str();
}

const char* StatusPath() {
    Initialize();
    std::scoped_lock guard{g_mutex};
    return g.status_path.c_str();
}

} // namespace BineShaderMods::Overlay
