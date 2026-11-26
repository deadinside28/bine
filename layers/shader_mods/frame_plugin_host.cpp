// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: the frame plugin host (frame_plugin_host.h).

#include "frame_plugin_host.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

#include <dlfcn.h>

#include "frame_contract.h"
#include "implicit_profile.h"
#include "layer_state.h"

namespace BineShaderMods::FramePipeline {

namespace {

struct PluginState {
    std::mutex mutex;
    std::atomic<bool> failed{false};
    bool loaded = false;
    void* library = nullptr;
    const bine_frame_plugin_v1_t* plugin = nullptr;
    bine_frame_plugin_caps_t caps{};
    bine_frame_host_v1_t host{};
    void* user_ctx = nullptr;
    VkDevice device = VK_NULL_HANDLE;
    std::string name;
};

PluginState& State() {
    static PluginState state;
    return state;
}

const char* PluginPath() {
    static const std::string path = [] {
        const char* value = ImplicitProfile::Lookup("BINE_FRAME_PIPELINE_PLUGIN", "plugin");
        return value != nullptr ? std::string{value} : std::string{};
    }();
    return path.empty() ? nullptr : path.c_str();
}

const char* Mode() {
    // One typo in BINE_FRAME_PLUGIN_MODE must not silently enable pass replacement, so anything
    // but the three documented values is treated as off (and logged once).
    static const std::string mode = [] {
        const char* value = ImplicitProfile::Lookup("BINE_FRAME_PLUGIN_MODE", "plugin_mode");
        if (value == nullptr || value[0] == '\0') {
            return std::string{"replace"};
        }
        if (std::strcmp(value, "replace") == 0 || std::strcmp(value, "observe") == 0 ||
            std::strcmp(value, "off") == 0) {
            return std::string{value};
        }
        Log("bine-shader-mods: frame plugin: unknown BINE_FRAME_PLUGIN_MODE=%s, treated as off\n",
            value);
        return std::string{"off"};
    }();
    return mode.c_str();
}

void HostLog(void* /*user_data*/, int level, const char* message) {
    Log("bine-shader-mods: frame plugin[%d]: %s\n", level, message != nullptr ? message : "");
}

/// Opens the library and resolves the entry point; no Vulkan calls yet.
bool LoadLibrary(PluginState* state, const char* path) {
    state->library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (state->library == nullptr) {
        const char* error = dlerror();
        Log("bine-shader-mods: frame plugin %s: dlopen failed: %s\n", path,
            error != nullptr ? error : "unknown");
        return false;
    }
    using Getter = bine_frame_plugin_get_v1_fn_t;
    auto get = reinterpret_cast<Getter>(
        reinterpret_cast<void (*)()>(dlsym(state->library, BINE_FRAME_PLUGIN_ENTRY_POINT)));
    if (get == nullptr) {
        Log("bine-shader-mods: frame plugin %s: no %s\n", path, BINE_FRAME_PLUGIN_ENTRY_POINT);
        return false;
    }
    state->plugin = get();
    if (state->plugin == nullptr) {
        Log("bine-shader-mods: frame plugin %s: null interface\n", path);
        return false;
    }
    if (state->plugin->abi_version != BINE_FRAME_PIPELINE_SDK_VERSION) {
        Log("bine-shader-mods: frame plugin %s: abi %u, expected %u\n", path,
            state->plugin->abi_version, BINE_FRAME_PIPELINE_SDK_VERSION);
        return false;
    }
    if (state->plugin->struct_size < sizeof(bine_frame_plugin_v1_t)) {
        Log("bine-shader-mods: frame plugin %s: struct_size %u, expected >= %zu\n", path,
            state->plugin->struct_size, sizeof(bine_frame_plugin_v1_t));
        return false;
    }
    if (state->plugin->query_caps == nullptr || state->plugin->init == nullptr ||
        state->plugin->shutdown == nullptr || state->plugin->evaluate == nullptr) {
        Log("bine-shader-mods: frame plugin %s: incomplete interface\n", path);
        return false;
    }
    state->name = state->plugin->name != nullptr ? state->plugin->name : "unnamed";
    return true;
}

void UnloadLocked(PluginState* state) {
    if (state->loaded && state->plugin != nullptr && state->plugin->shutdown != nullptr) {
        state->plugin->shutdown(state->user_ctx);
    }
    if (state->library != nullptr) {
        dlclose(state->library);
    }
    state->loaded = false;
    state->library = nullptr;
    state->plugin = nullptr;
    state->user_ctx = nullptr;
    state->device = VK_NULL_HANDLE;
    state->caps = bine_frame_plugin_caps_t{};
    state->host = bine_frame_host_v1_t{};
    state->name.clear();
}

bool LoadLocked(PluginState* state, const Frames::FrameDeviceInfo& device) {
    if (state->loaded && state->device == device.device) {
        return true;
    }
    if (state->failed.load()) {
        return false; // one failed load is not retried for every pass; ResetPlugin retries
    }
    UnloadLocked(state); // a different device: shutdown the old instance first
    const char* path = PluginPath();
    if (path == nullptr) {
        return false;
    }
    if (!LoadLibrary(state, path)) {
        UnloadLocked(state);
        state->failed.store(true);
        return false;
    }
    bine_frame_plugin_caps_t caps;
    bine_frame_plugin_caps_init(&caps); // struct_size = capacity, abi_version = this SDK
    const VkResult caps_result = state->plugin->query_caps(&caps);
    const bool caps_ok =
        caps_result == VK_SUCCESS && caps.abi_version == BINE_FRAME_PIPELINE_SDK_VERSION &&
        caps.struct_size >= BINE_FRAME_PLUGIN_CAPS_MIN_V1_SIZE &&
        caps.struct_size <= sizeof(bine_frame_plugin_caps_t) &&
        (caps.required_channels & ~BINE_FRAME_KNOWN_CHANNELS_MASK) == 0u;
    if (!caps_ok) {
        Log("bine-shader-mods: frame plugin %s: bad caps (result %d, abi %u, size %u, "
            "required 0x%llx)\n",
            state->name.c_str(), static_cast<int>(caps_result), caps.abi_version, caps.struct_size,
            static_cast<unsigned long long>(caps.required_channels));
        UnloadLocked(state);
        state->failed.store(true);
        return false;
    }
    state->caps = caps;
    state->host = bine_frame_host_v1_t{};
    state->host.struct_size = static_cast<uint32_t>(sizeof(state->host));
    state->host.abi_version = BINE_FRAME_PIPELINE_SDK_VERSION;
    state->host.instance = device.instance;
    state->host.physical_device = device.physical;
    state->host.device = device.device;
    state->host.queue = device.queue;
    state->host.queue_family_index = device.queue_family;
    state->host.get_instance_proc_addr = device.get_instance_proc_addr;
    state->host.get_device_proc_addr = device.get_device_proc_addr;
    state->host.log_fn = HostLog;
    state->host.user_data = nullptr;
    // Scenario 4 external upscaler: the plugin reads these instead of the layer's profile file.
    state->host.upscaler_backend =
        ImplicitProfile::Lookup("BINE_UPSCALER_BACKEND", "upscaler_backend");
    state->host.upscaler_assets_dir =
        ImplicitProfile::Lookup("BINE_FSR4_ASSETS_DIR", "fsr4_assets_dir");
    void* user_ctx = nullptr;
    const VkResult init_result = state->plugin->init(&state->host, &user_ctx);
    if (init_result != VK_SUCCESS) {
        Log("bine-shader-mods: frame plugin %s: init -> %d\n", state->name.c_str(),
            static_cast<int>(init_result));
        UnloadLocked(state);
        state->failed.store(true);
        return false;
    }
    state->user_ctx = user_ctx;
    state->device = device.device;
    state->loaded = true;
    Log("bine-shader-mods: frame plugin %s loaded (roles 0x%x, mode %s)\n", state->name.c_str(),
        state->caps.roles, Mode());
    return true;
}

} // namespace

bool Requested() {
    if (PluginPath() == nullptr || std::strcmp(Mode(), "off") == 0) {
        return false;
    }
    // A plugin that failed to load or init must not keep the frame hooks and the contract builder
    // on for the rest of the process: without a plugin there is nothing to record for.
    return !State().failed.load();
}

const char* ModeName() { return Mode(); }

bine_frame_role_bits_t InterceptRoles() {
    static const bine_frame_role_bits_t roles = [] {
        const char* value =
            ImplicitProfile::Lookup("BINE_FRAME_INTERCEPT_ROLES", "intercept_roles");
        if (value == nullptr || value[0] == '\0') {
            return ~static_cast<bine_frame_role_bits_t>(0u); // all roles
        }
        bine_frame_role_bits_t mask = BINE_FRAME_ROLE_NONE;
        std::string text = value;
        size_t begin = 0;
        while (begin <= text.size()) {
            const size_t comma = text.find(',', begin);
            std::string name = text.substr(
                begin, comma == std::string::npos ? std::string::npos : comma - begin);
            const size_t first = name.find_first_not_of(" \t");
            const size_t last = name.find_last_not_of(" \t");
            name = first == std::string::npos ? std::string{} : name.substr(first, last - first + 1);
            if (!name.empty()) {
                const bine_frame_role_bits_t bit = RoleBit(name);
                if (bit == BINE_FRAME_ROLE_NONE) {
                    Log("bine-shader-mods: BINE_FRAME_INTERCEPT_ROLES: unknown role '%s'\n",
                        name.c_str());
                }
                mask |= bit;
            }
            if (comma == std::string::npos) {
                break;
            }
            begin = comma + 1;
        }
        return mask;
    }();
    return roles;
}

bool RoleAllowed(bine_frame_role_bits_t role) {
    return role != BINE_FRAME_ROLE_NONE && (InterceptRoles() & role) != 0;
}

HostResult Evaluate(const Frames::FrameDeviceInfo& device, VkCommandBuffer command_buffer,
                    const bine_frame_contract_t& contract) {
    PluginState& state = State();
    std::scoped_lock guard{state.mutex};
    HostResult result;
    result.plugin = state.name.c_str();
    if (!Requested()) {
        result.status = HostStatus::kOff;
        return result;
    }
    if (!LoadLocked(&state, device)) {
        result.status = HostStatus::kNotLoaded;
        return result;
    }
    result.plugin = state.name.c_str();
    if (!RoleAllowed(contract.active_role)) {
        result.status = HostStatus::kNotTarget;
        return result;
    }
    if (!bine_frame_plugin_caps_accept(&state.caps, &contract)) {
        result.status = HostStatus::kSkipChannels;
        return result;
    }
    const bine_frame_eval_status_t status =
        state.plugin->evaluate(state.user_ctx, command_buffer, &contract);
    switch (status) {
    case BINE_FRAME_EVAL_EXECUTED:
        if (std::strcmp(Mode(), "observe") == 0) {
            result.status = HostStatus::kObserve;
            result.replace = false;
        } else {
            result.status = HostStatus::kExecuted;
            result.replace = true;
        }
        break;
    case BINE_FRAME_EVAL_FALLBACK_NATIVE:
        result.status = HostStatus::kFallback;
        break;
    default:
        result.status = HostStatus::kError;
        break;
    }
    return result;
}

const char* StatusName(HostStatus status) {
    switch (status) {
    case HostStatus::kOff:
        return "off";
    case HostStatus::kNotLoaded:
        return "not_loaded";
    case HostStatus::kNotTarget:
        return "not_target";
    case HostStatus::kSkipChannels:
        return "skipped_channels";
    case HostStatus::kObserve:
        return "observe";
    case HostStatus::kExecuted:
        return "executed";
    case HostStatus::kFallback:
        return "fallback";
    default:
        return "error";
    }
}

void ResetPlugin() {
    PluginState& state = State();
    std::scoped_lock guard{state.mutex};
    UnloadLocked(&state);
    state.failed.store(false);
}

void ForgetDevice(VkDevice device) {
    PluginState& state = State();
    std::scoped_lock guard{state.mutex};
    if (state.loaded && state.device == device) {
        UnloadLocked(&state);
    }
    // A failed load/init belongs to no live device: the next device may try again (a successful
    // instance on another live device keeps running untouched).
    state.failed.store(false);
}

} // namespace BineShaderMods::FramePipeline
