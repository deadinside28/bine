// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: the frame plugin host (frame_plugin_host.h).

#include "frame_plugin_host.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include <dlfcn.h>

#include "drs_profile.h"
#include "frame_contract.h"
#include "implicit_profile.h"
#include "layer_state.h"
#include "overlay_model.h"

namespace BineShaderMods::FramePipeline {

namespace {

struct PluginState {
    std::mutex mutex;
    std::atomic<bool> failed{false};
    bool loaded = false;
    void* library = nullptr;
    const BineFramePluginVtable* vtable = nullptr;
    const char* (*active_path_fn)(void*) = nullptr;
    void (*on_present_fn)(void*) = nullptr;
    void (*set_capture_meta_fn)(void*, float, float, float, float, const char*, const char*,
                                uint32_t) = nullptr;
    void (*note_device_caps_fn)(void*, uint32_t) = nullptr;
    const bine_frame_plugin_v1_t* legacy_plugin = nullptr;
    BineFramePluginCaps caps{};
    BineFrameHostInfo host{};
    bine_frame_host_v1_t legacy_host{};
    void* user_ctx = nullptr;
    VkDevice device = VK_NULL_HANDLE;
    std::string name;
    std::string library_path;
    std::vector<std::string> required_instance_ext_names;
    std::vector<std::string> required_device_ext_names;
    std::atomic<VkDevice> upscaler_sharpness_device{VK_NULL_HANDLE};
    float cap_vs_jitter_ndc_x = 0.0f;
    float cap_vs_jitter_ndc_y = 0.0f;
    float cap_vs_jitter_px_x = 0.0f;
    float cap_vs_jitter_px_y = 0.0f;
    uint32_t cap_y_flipped = 0;
    std::string cap_jitter_mode = "off";
    std::string cap_camera_source = "missing";
};

PluginState& State() {
    static PluginState state;
    return state;
}

const char* PluginPath() {
    // The Insert menu can point the host at the bundled libbine_upscaler.so without touching the
    // profile; null means "keep the profile's plugin=".
    if (const char* runtime = Overlay::RuntimePluginPath(); runtime != nullptr) {
        return runtime[0] != '\0' ? runtime : nullptr;
    }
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

BineFrameImage ToFrameImage(const bine_frame_image_slot_t& slot) {
    BineFrameImage image;
    bine_frame_image_init(&image);
    image.image = slot.image;
    image.view = slot.view;
    image.format = static_cast<uint32_t>(slot.format);
    image.width = slot.width;
    image.height = slot.height;
    image.layout_before = static_cast<uint32_t>(slot.layout_before);
    image.layout_after = static_cast<uint32_t>(slot.layout_after);
    image.quality = slot.quality;
    image.slot_flags = slot.slot_flags;
    return image;
}

/// Opens the library and resolves the unified vtable (or legacy v1 fallback); no Vulkan calls yet.
std::string ResolveRelativeToLayerDir(const char* path) {
    if (path == nullptr || path[0] == '\0' || std::strchr(path, '/') != nullptr ||
        std::strchr(path, '\\') != nullptr) {
        return {};
    }
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&ResolveRelativeToLayerDir), &info) == 0 ||
        info.dli_fname == nullptr) {
        return {};
    }
    std::string dir{info.dli_fname};
    const size_t slash = dir.find_last_of("/\\");
    if (slash == std::string::npos) {
        return {};
    }
    return dir.substr(0, slash + 1) + path;
}

bool LoadLibrary(PluginState* state, const char* path) {
    state->library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (state->library == nullptr) {
        const std::string sibling = ResolveRelativeToLayerDir(path);
        if (!sibling.empty()) {
            state->library = dlopen(sibling.c_str(), RTLD_NOW | RTLD_LOCAL);
        }
    }
    if (state->library == nullptr) {
        const char* error = dlerror();
        Log("bine-shader-mods: frame plugin %s: dlopen failed: %s\n", path,
            error != nullptr ? error : "unknown");
        return false;
    }
    auto get_vtable = reinterpret_cast<BineFramePluginGetVtableFn>(
        reinterpret_cast<void (*)()>(dlsym(state->library, BINE_FRAME_PLUGIN_ENTRY_POINT)));
    if (get_vtable != nullptr) {
        state->vtable = get_vtable();
        if (state->vtable == nullptr) {
            Log("bine-shader-mods: frame plugin %s: null vtable\n", path);
            return false;
        }
        if (state->vtable->abi_version != BINE_FRAME_PLUGIN_ABI_VERSION) {
            Log("bine-shader-mods: frame plugin %s: abi %u, expected %u\n", path,
                state->vtable->abi_version, BINE_FRAME_PLUGIN_ABI_VERSION);
            return false;
        }
        if (state->vtable->struct_size < BINE_FRAME_PLUGIN_VTABLE_MIN_V1_SIZE) {
            Log("bine-shader-mods: frame plugin %s: struct_size %u, expected >= %u\n", path,
                state->vtable->struct_size, BINE_FRAME_PLUGIN_VTABLE_MIN_V1_SIZE);
            return false;
        }
        if (state->vtable->query_caps == nullptr || state->vtable->init == nullptr ||
            state->vtable->shutdown == nullptr ||
            (state->vtable->dispatch_upscaler == nullptr &&
             state->vtable->dispatch_denoiser == nullptr &&
             state->vtable->dispatch_frame_gen == nullptr)) {
            Log("bine-shader-mods: frame plugin %s: incomplete vtable\n", path);
            return false;
        }
        state->name = state->vtable->name != nullptr ? state->vtable->name : "unnamed";
        state->library_path = path;
        state->active_path_fn = reinterpret_cast<const char* (*)(void*)>(
            reinterpret_cast<void (*)()>(dlsym(state->library, "BineUpscalerActivePath")));
        state->on_present_fn = reinterpret_cast<void (*)(void*)>(
            reinterpret_cast<void (*)()>(dlsym(state->library, "BineUpscalerOnPresent")));
        state->set_capture_meta_fn =
            reinterpret_cast<void (*)(void*, float, float, float, float, const char*, const char*,
                                      uint32_t)>(reinterpret_cast<void (*)()>(
                dlsym(state->library, "BineUpscalerSetCaptureMeta")));
        state->note_device_caps_fn = reinterpret_cast<void (*)(void*, uint32_t)>(
            reinterpret_cast<void (*)()>(dlsym(state->library, "BineUpscalerNoteDeviceCaps")));
        return true;
    }

    // Legacy v1 compatibility fallback (deprecated).
    auto get_legacy = reinterpret_cast<bine_frame_plugin_get_v1_fn_t>(
        reinterpret_cast<void (*)()>(dlsym(state->library, BINE_FRAME_PLUGIN_V1_ENTRY_POINT)));
    if (get_legacy == nullptr) {
        Log("bine-shader-mods: frame plugin %s: no %s (or legacy %s)\n", path,
            BINE_FRAME_PLUGIN_ENTRY_POINT, BINE_FRAME_PLUGIN_V1_ENTRY_POINT);
        return false;
    }
    state->legacy_plugin = get_legacy();
    if (state->legacy_plugin == nullptr) {
        Log("bine-shader-mods: frame plugin %s: null legacy interface\n", path);
        return false;
    }
    if (state->legacy_plugin->abi_version != BINE_FRAME_PIPELINE_SDK_VERSION) {
        Log("bine-shader-mods: frame plugin %s: legacy abi %u, expected %u\n", path,
            state->legacy_plugin->abi_version, BINE_FRAME_PIPELINE_SDK_VERSION);
        return false;
    }
    if (state->legacy_plugin->struct_size < sizeof(bine_frame_plugin_v1_t)) {
        Log("bine-shader-mods: frame plugin %s: legacy struct_size %u, expected >= %zu\n", path,
            state->legacy_plugin->struct_size, sizeof(bine_frame_plugin_v1_t));
        return false;
    }
    if (state->legacy_plugin->query_caps == nullptr || state->legacy_plugin->init == nullptr ||
        state->legacy_plugin->shutdown == nullptr || state->legacy_plugin->evaluate == nullptr) {
        Log("bine-shader-mods: frame plugin %s: incomplete legacy interface\n", path);
        return false;
    }
    state->name = state->legacy_plugin->name != nullptr ? state->legacy_plugin->name : "unnamed";
    state->library_path = path;
    Log("bine-shader-mods: frame plugin %s uses deprecated %s; migrate to %s\n", path,
        BINE_FRAME_PLUGIN_V1_ENTRY_POINT, BINE_FRAME_PLUGIN_ENTRY_POINT);
    return true;
}

void UnloadLocked(PluginState* state) {
    if (state->loaded) {
        if (state->vtable != nullptr && state->vtable->shutdown != nullptr) {
            state->vtable->shutdown(state->user_ctx);
        } else if (state->legacy_plugin != nullptr && state->legacy_plugin->shutdown != nullptr) {
            state->legacy_plugin->shutdown(state->user_ctx);
        }
    }
    if (state->library != nullptr) {
        dlclose(state->library);
    }
    state->loaded = false;
    state->library = nullptr;
    state->vtable = nullptr;
    state->active_path_fn = nullptr;
    state->on_present_fn = nullptr;
    state->set_capture_meta_fn = nullptr;
    state->note_device_caps_fn = nullptr;
    Overlay::NoteActiveUpscalerPath(nullptr);
    state->legacy_plugin = nullptr;
    state->user_ctx = nullptr;
    state->device = VK_NULL_HANDLE;
    state->caps = BineFramePluginCaps{};
    state->host = BineFrameHostInfo{};
    state->legacy_host = bine_frame_host_v1_t{};
    state->name.clear();
    state->library_path.clear();
    state->required_instance_ext_names.clear();
    state->required_device_ext_names.clear();
    state->upscaler_sharpness_device.store(VK_NULL_HANDLE, std::memory_order_release);
}

/// The plugin's images and buffers may still be in flight when the menu switches the upscaler or
/// the layer moves to another device: wait for that device before shutdown/dlclose.
void WaitIdleLocked(PluginState* state) {
    if (!state->loaded || state->device == VK_NULL_HANDLE) {
        return;
    }
    BineShaderMods::DeviceData& data = BineShaderMods::Device(state->device);
    const auto wait_idle = data.next_gdpa != nullptr
                               ? reinterpret_cast<PFN_vkDeviceWaitIdle>(
                                     data.next_gdpa(state->device, "vkDeviceWaitIdle"))
                               : nullptr;
    if (wait_idle != nullptr) {
        wait_idle(state->device);
    }
}

bool LoadLocked(PluginState* state, const Frames::FrameDeviceInfo& device) {
    if (state->loaded && state->device == device.device) {
        return true;
    }
    if (state->failed.load()) {
        return false; // one failed load is not retried for every pass; ResetPlugin retries
    }
    const char* path = PluginPath();
    if (path == nullptr) {
        WaitIdleLocked(state);
        UnloadLocked(state);
        return false;
    }
    // Reuse the library if QueryRequiredDeviceExtensions already opened the same path before
    // vkCreateDevice; otherwise tear down any previous device instance and load fresh.
    if (state->library == nullptr || state->device != VK_NULL_HANDLE ||
        state->library_path != path) {
        WaitIdleLocked(state); // a different device: the old instance may still have GPU work
        UnloadLocked(state);
        if (!LoadLibrary(state, path)) {
            UnloadLocked(state);
            state->failed.store(true);
            detail::g_plugin_failed.store(true, std::memory_order_relaxed);
            Overlay::detail::BumpPublishEpoch();
            return false;
        }
    }

    BineFramePluginCaps caps;
    bine_frame_plugin_caps_vtable_init(&caps);
    const int32_t caps_result = state->vtable != nullptr
                                    ? state->vtable->query_caps(&caps)
                                    : static_cast<int32_t>(state->legacy_plugin->query_caps(&caps));
    const bool caps_ok =
        caps_result == static_cast<int32_t>(VK_SUCCESS) &&
        caps.abi_version == BINE_FRAME_PLUGIN_ABI_VERSION &&
        caps.struct_size >= BINE_FRAME_PLUGIN_CAPS_MIN_V1_SIZE &&
        caps.struct_size <= sizeof(BineFramePluginCaps) &&
        (caps.required_channels & ~BINE_FRAME_KNOWN_CHANNELS_MASK) == 0u;
    if (!caps_ok) {
        Log("bine-shader-mods: frame plugin %s: bad caps (result %d, abi %u, size %u, "
            "required 0x%llx)\n",
            state->name.c_str(), static_cast<int>(caps_result), caps.abi_version, caps.struct_size,
            static_cast<unsigned long long>(caps.required_channels));
        UnloadLocked(state);
        state->failed.store(true);
        detail::g_plugin_failed.store(true, std::memory_order_relaxed);
        Overlay::detail::BumpPublishEpoch();
        return false;
    }
    state->caps = caps;

    const char* overlay_backend = Overlay::HostBackendPath();
    const char* upscaler_backend =
        overlay_backend != nullptr
            ? overlay_backend
            : ImplicitProfile::Lookup("BINE_UPSCALER_BACKEND", "upscaler_backend");
    const char* upscaler_assets_dir =
        ImplicitProfile::Lookup("BINE_FSR4_ASSETS_DIR", "fsr4_assets_dir");
    void* user_ctx = nullptr;
    int32_t init_result = static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);

    auto fill_common_host = [&](auto& host_struct) {
        host_struct.instance = device.instance;
        host_struct.physical_device = device.physical;
        host_struct.device = device.device;
        host_struct.queue = device.queue;
        host_struct.queue_family_index = device.queue_family;
        host_struct.get_instance_proc_addr = device.get_instance_proc_addr;
        host_struct.get_device_proc_addr = device.get_device_proc_addr;
        host_struct.log_fn = HostLog;
        host_struct.user_data = nullptr;
        host_struct.upscaler_backend = upscaler_backend;
        host_struct.upscaler_assets_dir = upscaler_assets_dir;
    };

    if (state->vtable != nullptr) {
        bine_frame_host_info_init(&state->host);
        fill_common_host(state->host);
        init_result = state->vtable->init(&state->host, &user_ctx);
    } else {
        state->legacy_host = bine_frame_host_v1_t{};
        state->legacy_host.struct_size = static_cast<uint32_t>(sizeof(state->legacy_host));
        state->legacy_host.abi_version = BINE_FRAME_PIPELINE_SDK_VERSION;
        fill_common_host(state->legacy_host);
        init_result = static_cast<int32_t>(
            state->legacy_plugin->init(&state->legacy_host, &user_ctx));
    }
    if (init_result != static_cast<int32_t>(VK_SUCCESS)) {
        Log("bine-shader-mods: frame plugin %s: init -> %d\n", state->name.c_str(),
            static_cast<int>(init_result));
        UnloadLocked(state);
        state->failed.store(true);
        detail::g_plugin_failed.store(true, std::memory_order_relaxed);
        Overlay::detail::BumpPublishEpoch();
        return false;
    }
    state->user_ctx = user_ctx;
    state->device = device.device;
    state->loaded = true;
    if (state->note_device_caps_fn != nullptr && device.device != VK_NULL_HANDLE) {
        const uint32_t dev_caps = BineShaderMods::Device(device.device).upscaler_device_caps;
        if (dev_caps != 0u) {
            state->note_device_caps_fn(user_ctx, dev_caps);
        }
    }
    Log("bine-shader-mods: frame plugin %s loaded (roles 0x%x, mode %s)\n", state->name.c_str(),
        state->caps.roles, Mode());
    return true;
}

BineFrameEvalStatus DispatchVtable(const PluginState& state, VkCommandBuffer command_buffer,
                                   const bine_frame_contract_t& contract) {
    const BineFramePluginVtable* vtable = state.vtable;
    if ((contract.active_role & (BINE_FRAME_ROLE_UPSCALER | BINE_FRAME_ROLE_TAA)) != 0u) {
        if (vtable->dispatch_upscaler == nullptr) {
            return BINE_FRAME_EVAL_FALLBACK_NATIVE;
        }
        BineUpscalerDispatchDesc desc;
        bine_upscaler_dispatch_desc_init(&desc);
        desc.command_buffer = command_buffer;
        desc.tier = contract.scenario;
        desc.frame_index = contract.frame_index;
        desc.dt_seconds = contract.dt_seconds;
        desc.pre_exposure = contract.pre_exposure;
        desc.near_plane = contract.near_plane;
        desc.far_plane = contract.far_plane;
        desc.inputs.colour = ToFrameImage(contract.color_unresolved);
        desc.inputs.depth = ToFrameImage(contract.depth);
        desc.inputs.motion_vectors = ToFrameImage(contract.motion_vectors);
        desc.inputs.reactive_mask = ToFrameImage(contract.reactive_mask);
        desc.inputs.exposure = ToFrameImage(contract.exposure);
        desc.inputs.history_colour = ToFrameImage(contract.history_color);
        desc.transparency_compose_mask = ToFrameImage(contract.transparency_compose_mask);
        desc.inputs.jitter_x = contract.jitter_px[0];
        desc.inputs.jitter_y = contract.jitter_px[1];
        desc.inputs.prev_jitter_x = contract.prev_jitter_px[0];
        desc.inputs.prev_jitter_y = contract.prev_jitter_px[1];
        desc.inputs.mv_scale_x = contract.mv_scale[0];
        desc.inputs.mv_scale_y = contract.mv_scale[1];
        desc.inputs.render_width = contract.render_width;
        desc.inputs.render_height = contract.render_height;
        desc.inputs.display_width = contract.display_width;
        desc.inputs.display_height = contract.display_height;
        desc.inputs.sharpness = Overlay::Sharpness();
        desc.inputs.reset = (contract.flags & BINE_FRAME_DISPATCH_CAMERA_CUT) != 0u ? 1u : 0u;
        desc.inputs.flags = contract.flags;
        desc.inputs.jitter_quality = contract.jitter_quality;
        desc.inputs.camera_quality = contract.camera_quality;
        std::memcpy(desc.inputs.camera_view, contract.camera_view, sizeof(desc.inputs.camera_view));
        std::memcpy(desc.inputs.camera_proj, contract.camera_proj, sizeof(desc.inputs.camera_proj));
        std::memcpy(desc.inputs.inv_view_proj, contract.inv_view_proj,
                    sizeof(desc.inputs.inv_view_proj));
        std::memcpy(desc.inputs.prev_view_proj, contract.prev_view_proj,
                    sizeof(desc.inputs.prev_view_proj));
        desc.output_colour = ToFrameImage(contract.output_color);
        desc.output_region_x = contract.output_region_x;
        desc.output_region_y = contract.output_region_y;
        desc.output_region_width = contract.output_region_width;
        desc.output_region_height = contract.output_region_height;
        return vtable->dispatch_upscaler(state.user_ctx, &desc);
    }
    if ((contract.active_role & BINE_FRAME_ROLE_RT_DENOISER) != 0u) {
        if (vtable->dispatch_denoiser == nullptr) {
            return BINE_FRAME_EVAL_FALLBACK_NATIVE;
        }
        BineRtDenoiserDispatchDesc desc;
        bine_rt_denoiser_dispatch_desc_init(&desc);
        desc.command_buffer = command_buffer;
        desc.tier = contract.scenario;
        desc.frame_index = contract.frame_index;
        desc.dt_seconds = contract.dt_seconds;
        desc.near_plane = contract.near_plane;
        desc.far_plane = contract.far_plane;
        const bine_frame_image_slot_t& noisy =
            bine_frame_contract_has_channel(&contract, BINE_FRAME_CHANNEL_NOISY_DIFFUSE) != 0
                ? contract.noisy_diffuse
                : contract.color_unresolved;
        const bine_frame_image_slot_t& hit_dist =
            bine_frame_contract_has_channel(&contract, BINE_FRAME_CHANNEL_SPECULAR_HIT_DISTANCE) != 0
                ? contract.specular_hit_distance
                : contract.diffuse_hit_distance;
        const bine_frame_image_slot_t& output =
            bine_frame_contract_has_channel(&contract, BINE_FRAME_CHANNEL_DENOISED_OUTPUT) != 0
                ? contract.denoised_output
                : contract.output_color;
        desc.inputs.noisy_signal = ToFrameImage(noisy);
        desc.inputs.noisy_specular = ToFrameImage(contract.noisy_specular);
        desc.inputs.guide_albedo = ToFrameImage(contract.diffuse_albedo);
        desc.inputs.guide_specular_albedo = ToFrameImage(contract.specular_albedo);
        desc.inputs.guide_normal_roughness = ToFrameImage(contract.normals_roughness);
        desc.inputs.depth = ToFrameImage(contract.depth);
        desc.inputs.motion_vectors = ToFrameImage(contract.motion_vectors);
        desc.inputs.hit_distance = ToFrameImage(hit_dist);
        desc.inputs.signal_kind = static_cast<uint32_t>(BINE_RT_SIGNAL_DIFFUSE);
        desc.inputs.width = contract.render_width;
        desc.inputs.height = contract.render_height;
        desc.inputs.reset = (contract.flags & BINE_FRAME_DISPATCH_CAMERA_CUT) != 0u ? 1u : 0u;
        desc.inputs.jitter_x = contract.jitter_px[0];
        desc.inputs.jitter_y = contract.jitter_px[1];
        desc.inputs.mv_scale_x = contract.mv_scale[0];
        desc.inputs.mv_scale_y = contract.mv_scale[1];
        desc.inputs.flags = contract.flags;
        desc.denoised_out = ToFrameImage(output);
        return vtable->dispatch_denoiser(state.user_ctx, &desc);
    }
    if ((contract.active_role & BINE_FRAME_ROLE_FRAME_GEN) != 0u) {
        if (vtable->dispatch_frame_gen == nullptr) {
            return BINE_FRAME_EVAL_FALLBACK_NATIVE;
        }
        BineFrameGenDispatchDesc desc;
        bine_frame_gen_dispatch_desc_init(&desc);
        desc.command_buffer = command_buffer;
        desc.tier = contract.scenario;
        desc.inputs.curr_colour = ToFrameImage(contract.color_unresolved);
        desc.inputs.prev_colour = ToFrameImage(contract.history_color);
        desc.inputs.depth = ToFrameImage(contract.depth);
        desc.inputs.motion_vectors = ToFrameImage(contract.motion_vectors);
        desc.inputs.hudless_colour = ToFrameImage(contract.hudless_color);
        desc.inputs.ui_overlay = ToFrameImage(contract.ui_overlay);
        desc.inputs.optical_flow_hint = ToFrameImage(contract.optical_flow_hint);
        desc.inputs.width = contract.display_width;
        desc.inputs.height = contract.display_height;
        desc.inputs.reset = (contract.flags & BINE_FRAME_DISPATCH_CAMERA_CUT) != 0u ? 1u : 0u;
        desc.inputs.frame_index = contract.frame_index;
        desc.inputs.dt_seconds = contract.dt_seconds;
        desc.inputs.flags = contract.flags;
        desc.inputs.mv_scale_x = contract.mv_scale[0];
        desc.inputs.mv_scale_y = contract.mv_scale[1];
        desc.output_colour = ToFrameImage(
            bine_frame_contract_has_channel(&contract, BINE_FRAME_CHANNEL_FG_OUTPUT) != 0
                ? contract.fg_output
                : contract.output_color);
        desc.interpolated_t = 0.5f;
        return vtable->dispatch_frame_gen(state.user_ctx, &desc);
    }
    return BINE_FRAME_EVAL_FALLBACK_NATIVE;
}

void QueryRequiredExtensionsImpl(bool want_instance, std::vector<const char*>* out_exts) {
    if (out_exts == nullptr) {
        return;
    }
    out_exts->clear();
    if (!Requested()) {
        return;
    }
    PluginState& state = State();
    std::scoped_lock guard{state.mutex};
    if (!Requested()) {
        return;
    }
    const char* path = PluginPath();
    if (path == nullptr) {
        return;
    }
    if (state.library == nullptr || (!state.loaded && state.library_path != path)) {
        if (state.library != nullptr) {
            UnloadLocked(&state);
        }
        if (!LoadLibrary(&state, path)) {
            UnloadLocked(&state);
            state.failed.store(true);
            return;
        }
    }
    const BineFramePluginVtable* vtable = state.vtable;
    if (vtable == nullptr ||
        vtable->struct_size < offsetof(BineFramePluginVtable, query_required_vk_extensions) +
                                  sizeof(vtable->query_required_vk_extensions) ||
        vtable->query_required_vk_extensions == nullptr) {
        return;
    }
    BineFramePluginVkExtensions ext_query;
    bine_frame_plugin_vk_extensions_init(&ext_query);
    const int32_t count_res = vtable->query_required_vk_extensions(&ext_query);
    if (count_res != static_cast<int32_t>(VK_SUCCESS) &&
        count_res != static_cast<int32_t>(VK_INCOMPLETE)) {
        Log("bine-shader-mods: frame plugin %s: query_required_vk_extensions -> %d\n",
            state.name.c_str(), static_cast<int>(count_res));
        return;
    }
    const uint32_t target_count =
        want_instance ? ext_query.instance_extension_count : ext_query.device_extension_count;
    if (target_count == 0) {
        return;
    }
    std::vector<const char*> ptrs(target_count, nullptr);
    bine_frame_plugin_vk_extensions_init(&ext_query);
    if (want_instance) {
        ext_query.instance_extension_count = target_count;
        ext_query.instance_extensions = ptrs.data();
    } else {
        ext_query.device_extension_count = target_count;
        ext_query.device_extensions = ptrs.data();
    }
    const int32_t fill_res = vtable->query_required_vk_extensions(&ext_query);
    if (fill_res != static_cast<int32_t>(VK_SUCCESS) &&
        fill_res != static_cast<int32_t>(VK_INCOMPLETE)) {
        Log("bine-shader-mods: frame plugin %s: query_required_vk_extensions(fill) -> %d\n",
            state.name.c_str(), static_cast<int>(fill_res));
        return;
    }
    const uint32_t returned_count =
        want_instance ? ext_query.instance_extension_count : ext_query.device_extension_count;
    const uint32_t count = std::min<uint32_t>(returned_count, static_cast<uint32_t>(ptrs.size()));
    std::vector<std::string>& stored =
        want_instance ? state.required_instance_ext_names : state.required_device_ext_names;
    stored.clear();
    stored.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        if (ptrs[i] != nullptr && ptrs[i][0] != '\0') {
            stored.emplace_back(ptrs[i]);
        }
    }
    out_exts->reserve(stored.size());
    for (const std::string& name : stored) {
        out_exts->push_back(name.c_str());
    }
}

} // namespace

namespace detail {
std::atomic<int8_t> g_static_plugin_state{-1};
std::atomic<bool> g_plugin_failed{false};

bool RequestedInitSlow() {
    const bool mode_off = std::strcmp(Mode(), "off") == 0;
    const char* prof_val = ImplicitProfile::Lookup("BINE_FRAME_PIPELINE_PLUGIN", "plugin");
    const bool has_prof_path = prof_val != nullptr && prof_val[0] != '\0';
    const int8_t st = mode_off ? 0 : (has_prof_path ? 2 : 1);
    g_static_plugin_state.store(st, std::memory_order_release);
    if (Overlay::SuppressFramePlugin() || st == 0 ||
        g_plugin_failed.load(std::memory_order_relaxed)) {
        return false;
    }
    if (const char* rt = Overlay::RuntimePluginPath(); rt != nullptr) {
        return rt[0] != '\0';
    }
    return st == 2;
}
} // namespace detail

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

void QueryRequiredInstanceExtensions(std::vector<const char*>* out_exts) {
    QueryRequiredExtensionsImpl(true, out_exts);
}

void QueryRequiredDeviceExtensions(VkPhysicalDevice /*physical*/,
                                   std::vector<const char*>* out_exts) {
    QueryRequiredExtensionsImpl(false, out_exts);
}

bool ConsumeUpscalerSharpnessApplied(VkDevice device) {
    if (device == VK_NULL_HANDLE) {
        return false;
    }
    VkDevice expected = device;
    return State().upscaler_sharpness_device.compare_exchange_strong(
        expected, VK_NULL_HANDLE, std::memory_order_acq_rel);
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
    const float sharpness = Overlay::Sharpness();
    if (state.vtable != nullptr && state.set_capture_meta_fn != nullptr &&
        (contract.active_role & (BINE_FRAME_ROLE_UPSCALER | BINE_FRAME_ROLE_TAA)) != 0u) {
        state.set_capture_meta_fn(state.user_ctx, state.cap_vs_jitter_ndc_x,
                                  state.cap_vs_jitter_ndc_y, state.cap_vs_jitter_px_x,
                                  state.cap_vs_jitter_px_y, state.cap_jitter_mode.c_str(),
                                  state.cap_camera_source.c_str(), state.cap_y_flipped);
    }
    const BineFrameEvalStatus status =
        state.vtable != nullptr
            ? DispatchVtable(state, command_buffer, contract)
            : state.legacy_plugin->evaluate(state.user_ctx, command_buffer, &contract);
    if (state.vtable != nullptr && state.active_path_fn != nullptr &&
        (contract.active_role & (BINE_FRAME_ROLE_UPSCALER | BINE_FRAME_ROLE_TAA)) != 0u) {
        Overlay::NoteActiveUpscalerPath(state.active_path_fn(state.user_ctx));
    }
    switch (status) {
    case BINE_FRAME_EVAL_EXECUTED:
        if (std::strcmp(Mode(), "observe") == 0) {
            result.status = HostStatus::kObserve;
            result.replace = false;
        } else {
            result.status = HostStatus::kExecuted;
            result.replace = true;
            if (state.vtable != nullptr &&
                (contract.active_role & (BINE_FRAME_ROLE_UPSCALER | BINE_FRAME_ROLE_TAA)) != 0u &&
                state.vtable->dispatch_upscaler != nullptr && sharpness > 0.0f) {
                state.upscaler_sharpness_device.store(device.device, std::memory_order_release);
            }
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
    // Switching the upscaler from the menu can shut the plugin down while the GPU still reads its
    // images/buffers; wait for the device before shutdown/dlclose.
    WaitIdleLocked(&state);
    UnloadLocked(&state);
    state.failed.store(false);
    detail::g_plugin_failed.store(false, std::memory_order_relaxed);
    detail::g_static_plugin_state.store(-1, std::memory_order_release);
    Overlay::detail::BumpPublishEpoch();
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
    detail::g_plugin_failed.store(false, std::memory_order_relaxed);
    Overlay::detail::BumpPublishEpoch();
}

void SetCaptureMeta(float vs_jitter_ndc_x, float vs_jitter_ndc_y, float vs_jitter_px_x,
                    float vs_jitter_px_y, const char* jitter_mode, const char* camera_source,
                    uint32_t y_flipped) {
    PluginState& state = State();
    std::scoped_lock guard{state.mutex};
    state.cap_vs_jitter_ndc_x = vs_jitter_ndc_x;
    state.cap_vs_jitter_ndc_y = vs_jitter_ndc_y;
    state.cap_vs_jitter_px_x = vs_jitter_px_x;
    state.cap_vs_jitter_px_y = vs_jitter_px_y;
    state.cap_y_flipped = y_flipped;
    state.cap_jitter_mode = jitter_mode != nullptr ? jitter_mode : "off";
    state.cap_camera_source = camera_source != nullptr ? camera_source : "missing";
}

void OnPresent(VkDevice device) {
    PluginState& state = State();
    std::scoped_lock guard{state.mutex};
    if (state.loaded && state.on_present_fn != nullptr &&
        (device == VK_NULL_HANDLE || state.device == device)) {
        state.on_present_fn(state.user_ctx);
    }
}

} // namespace BineShaderMods::FramePipeline
