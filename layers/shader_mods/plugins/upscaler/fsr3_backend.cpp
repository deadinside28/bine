// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: MIT
//
// FSR 3.1.4 external upscaler backend for libbine_upscaler.so (include/bine/upscaler_backend_abi.h).
// Wraps gpu/third_party/fsr-vulkan (FidelityFX SDK 1.1.4 MIT) and routes all Vulkan calls through
// host->get_instance_proc_addr / host->get_device_proc_addr so the backend never links libvulkan
// or re-enters the layer's own hooks.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <sys/stat.h>
#include <unordered_map>
#include <vector>

#include <vulkan/vulkan.h>

#include "bine/upscaler_backend_abi.h"
#include "ffx_vk_portable.h"

#if defined(_WIN32)
#define BINE_BACKEND_EXPORT extern "C" __declspec(dllexport)
#else
#define BINE_BACKEND_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

constexpr uint32_t kFramesInFlight = 4;

struct RetiredContext {
    FfxVkPortableUpscaleContext* context = nullptr;
    uint64_t retire_frame = 0;
};

struct State {
    bine_upscaler_host_v1_t host{};
    bool initialized = false;
    bool supported = false;
    FfxVkPortableDeviceCapabilities caps{};
    FfxVkPortableUpscaleCreateInfo create_info{};
    FfxVkPortableUpscaleContext* context = nullptr;
    bool create_failed = false;
    uint32_t failed_flags = 0;
    FfxVkPortableExtent2D failed_max_render{};
    FfxVkPortableExtent2D failed_max_output{};
    std::vector<RetiredContext> retired;
    uint64_t dispatch_count = 0;
    bool logged_init_timing = false;
};

enum DeviceUpscalerCapBits : uint32_t {
    kDevCapKnown = 1u << 0,
    kDevCapShaderFloat16 = 1u << 3,
    kDevCapSubgroupSizeControl = 1u << 9,
    kDevCapComputeFullSubgroups = 1u << 10,
};

std::mutex g_instances_mutex;
std::mutex g_device_caps_mutex;
std::vector<State*> g_instances;
std::unordered_map<void*, uint32_t> g_device_caps;

uint32_t LookupDeviceCaps(VkDevice device) {
    if (device == VK_NULL_HANDLE) return 0u;
    std::scoped_lock guard{g_device_caps_mutex};
    const auto it = g_device_caps.find(reinterpret_cast<void*>(device));
    return it != g_device_caps.end() ? it->second : 0u;
}
thread_local State* g_tls_active_state = nullptr;
thread_local VkImage g_tls_combined_depth = VK_NULL_HANDLE;

struct ScopedActiveState {
    State* prev;
    VkImage prev_combined_depth;
    explicit ScopedActiveState(State* s, VkImage combined_depth = VK_NULL_HANDLE) noexcept
        : prev(g_tls_active_state), prev_combined_depth(g_tls_combined_depth) {
        g_tls_active_state = s;
        g_tls_combined_depth = combined_depth;
    }
    ~ScopedActiveState() {
        g_tls_active_state = prev;
        g_tls_combined_depth = prev_combined_depth;
    }
};

const State* ActiveStateForDevice(VkDevice dev = VK_NULL_HANDLE,
                                  VkPhysicalDevice phys = VK_NULL_HANDLE) noexcept {
    if (g_tls_active_state != nullptr) {
        return g_tls_active_state;
    }
    std::scoped_lock guard{g_instances_mutex};
    for (const State* s : g_instances) {
        if (s != nullptr && ((dev != VK_NULL_HANDLE && s->host.device == dev) ||
                             (phys != VK_NULL_HANDLE && s->host.physical_device == phys))) {
            return s;
        }
    }
    return g_instances.empty() ? nullptr : g_instances.back();
}

void Log(const State& state, const char* message) {
    if (state.host.log_fn != nullptr) {
        state.host.log_fn(state.host.user_data, 0, message);
    }
}

template <typename T>
T GetInstanceProc(const char* name) {
    const State* s = ActiveStateForDevice();
    if (s == nullptr || s->host.get_instance_proc_addr == nullptr) {
        return nullptr;
    }
    return reinterpret_cast<T>(s->host.get_instance_proc_addr(s->host.instance, name));
}

template <typename T>
T GetDeviceProc(const char* name) {
    const State* s = ActiveStateForDevice();
    if (s == nullptr || s->host.get_device_proc_addr == nullptr) {
        return nullptr;
    }
    return reinterpret_cast<T>(s->host.get_device_proc_addr(s->host.device, name));
}

bool IsDepthFormat(VkFormat format) {
    switch (format) {
    case VK_FORMAT_D16_UNORM:
    case VK_FORMAT_D32_SFLOAT:
    case VK_FORMAT_D16_UNORM_S8_UINT:
    case VK_FORMAT_D24_UNORM_S8_UINT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
        return true;
    default:
        return false;
    }
}

bool IsCombinedDepthStencil(VkFormat format) {
    return format == VK_FORMAT_D16_UNORM_S8_UINT || format == VK_FORMAT_D24_UNORM_S8_UINT ||
           format == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetSdkDeviceProcAddr(VkDevice device, const char* name) {
    if (std::strcmp(name, "vkCmdPipelineBarrier") == 0) {
        return reinterpret_cast<PFN_vkVoidFunction>(vkCmdPipelineBarrier);
    }
    return vkGetDeviceProcAddr(device, name);
}

FfxVkPortableImage MakePortableImage(const bine_upscaler_image_t& img, VkImageUsageFlags usage,
                                     VkImageAspectFlags aspect, FfxVkPortableResourceState state) {
    FfxVkPortableImage out{};
    out.structSize = sizeof(out);
    out.image = img.image;
    out.format = img.format;
    out.extent = {img.width, img.height};
    out.mipCount = 1;
    out.arrayLayers = 1;
    out.usage = usage;
    out.aspect = aspect;
    out.state = state;
    return out;
}

void CollectRetired(State* state) {
    size_t write = 0;
    for (size_t i = 0; i < state->retired.size(); ++i) {
        if (state->dispatch_count >= state->retired[i].retire_frame + kFramesInFlight + 4) {
            ffxVkPortableUpscaleContextDestroy(state->retired[i].context);
        } else {
            if (write != i) {
                state->retired[write] = state->retired[i];
            }
            ++write;
        }
    }
    state->retired.resize(write);
}

float EnvSign(const char* name, float fallback) {
    const char* val = std::getenv(name);
    if (val == nullptr || val[0] == '\0') {
        return fallback;
    }
    return std::strtof(val, nullptr) < 0.0f ? -1.0f : 1.0f;
}

VkResult Init(const bine_upscaler_host_v1_t* host, const char* /*assets_dir*/, void** user_ctx) {
    if (host == nullptr || user_ctx == nullptr ||
        host->abi_version != BINE_UPSCALER_BACKEND_ABI_VERSION ||
        host->struct_size < sizeof(bine_upscaler_host_v1_t) ||
        host->physical_device == VK_NULL_HANDLE || host->device == VK_NULL_HANDLE ||
        host->get_instance_proc_addr == nullptr || host->get_device_proc_addr == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    auto* state_ptr = new (std::nothrow) State{};
    if (state_ptr == nullptr) {
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    State& state = *state_ptr;
    state.host = *host;
    state.initialized = true;
    ScopedActiveState active_guard{state_ptr};

    state.caps.structSize = sizeof(state.caps);
    const bool caps_ok =
        ffxVkPortableQueryDeviceCapabilities(host->physical_device, &state.caps) ==
            FFX_VK_PORTABLE_OK &&
        state.caps.fsr3ComputePrerequisites;
    const bool wave32_or_64 =
        state.caps.subgroupSize == 32u || state.caps.subgroupSize == 64u ||
        (state.caps.subgroupSizeControl && state.caps.minSubgroupSize <= 64u &&
         state.caps.maxSubgroupSize >= 32u);
    if (!caps_ok || !wave32_or_64) {
        Log(state, "bine_upscaler_fsr3: device lacks FSR 3.1 compute/Wave32-64 prerequisites, falling back");
        delete state_ptr;
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    state.supported = true;
    {
        std::scoped_lock guard{g_instances_mutex};
        g_instances.push_back(state_ptr);
    }
    *user_ctx = state_ptr;
    return VK_SUCCESS;
}

void Shutdown(void* user_ctx) {
    if (user_ctx == nullptr) {
        return;
    }
    auto* state_ptr = static_cast<State*>(user_ctx);
    State& state = *state_ptr;
    {
        ScopedActiveState active_guard{state_ptr};
        if (state.context != nullptr) {
            ffxVkPortableUpscaleContextDestroy(state.context);
            state.context = nullptr;
        }
        for (auto& entry : state.retired) {
            ffxVkPortableUpscaleContextDestroy(entry.context);
        }
        state.retired.clear();
    }
    {
        std::scoped_lock guard{g_instances_mutex};
        g_instances.erase(std::remove(g_instances.begin(), g_instances.end(), state_ptr),
                          g_instances.end());
    }
    delete state_ptr;
}

bine_upscaler_result_t Dispatch(void* user_ctx, const bine_upscaler_dispatch_t* dispatch) {
    if (user_ctx == nullptr) {
        return BINE_UPSCALER_RESULT_ERROR;
    }
    auto* state_ptr = static_cast<State*>(user_ctx);
    State& state = *state_ptr;
    if (!state.initialized || !state.supported || dispatch == nullptr ||
        dispatch->abi_version != BINE_UPSCALER_BACKEND_ABI_VERSION ||
        dispatch->struct_size <
            offsetof(bine_upscaler_dispatch_t, frame_index_u64) + sizeof(uint64_t) ||
        dispatch->command_buffer == VK_NULL_HANDLE ||
        !bine_upscaler_image_usable(&dispatch->color) ||
        !bine_upscaler_image_usable(&dispatch->depth) ||
        !bine_upscaler_image_usable(&dispatch->motion) ||
        !bine_upscaler_image_usable(&dispatch->output) ||
        dispatch->render_width == 0 || dispatch->render_height == 0 ||
        dispatch->display_width == 0 || dispatch->display_height == 0) {
        return BINE_UPSCALER_RESULT_FALLBACK;
    }
    ScopedActiveState active_guard{
        state_ptr, IsCombinedDepthStencil(dispatch->depth.format) ? dispatch->depth.image
                                                                  : VK_NULL_HANDLE};

    CollectRetired(&state);

    const bool has_tail =
        dispatch->struct_size >=
        offsetof(bine_upscaler_dispatch_t, reserved2) + sizeof(dispatch->reserved2);
    const bool has_tail_images = dispatch->struct_size >= sizeof(bine_upscaler_dispatch_t);
    const uint32_t backend_flags =
        has_tail ? dispatch->backend_flags
                 : static_cast<uint32_t>(BINE_UPSCALER_BACKEND_FLAG_AUTO_EXPOSURE);
    const float frame_time_ms =
        (has_tail && dispatch->frame_time_ms > 0.0f && std::isfinite(dispatch->frame_time_ms))
            ? dispatch->frame_time_ms
            : 16.6667f;
    const float pre_exposure =
        (has_tail && dispatch->pre_exposure > 0.0f && std::isfinite(dispatch->pre_exposure))
            ? dispatch->pre_exposure
            : 1.0f;
    const float sharpness =
        (has_tail && dispatch->sharpness >= 0.0f && std::isfinite(dispatch->sharpness))
            ? std::clamp(dispatch->sharpness, 0.0f, 1.0f)
            : 0.0f;
    const bool enable_sharpening =
        has_tail ? ((backend_flags & BINE_UPSCALER_BACKEND_FLAG_ENABLE_SHARPENING) != 0u &&
                    sharpness > 0.0f)
                 : false;
    const float camera_near =
        (has_tail && dispatch->camera_near > 0.0f && std::isfinite(dispatch->camera_near))
            ? dispatch->camera_near
            : 0.1f;
    float camera_far =
        (has_tail && dispatch->camera_far > 0.0f && std::isfinite(dispatch->camera_far))
            ? dispatch->camera_far
            : 1000.0f;
    const bool depth_infinite =
        (backend_flags & BINE_UPSCALER_BACKEND_FLAG_DEPTH_INFINITE) != 0u ||
        camera_far <= camera_near;
    if (!depth_infinite && camera_far <= camera_near) {
        camera_far = camera_near + 1000.0f;
    }
    const float camera_fov_v =
        (has_tail && dispatch->camera_fov_v_rad > 0.0f &&
         dispatch->camera_fov_v_rad < 3.14159f && std::isfinite(dispatch->camera_fov_v_rad))
            ? dispatch->camera_fov_v_rad
            : 1.0f;

    uint32_t ffx_flags = FFX_VK_PORTABLE_CONTEXT_DYNAMIC_RESOLUTION;
    if ((dispatch->flags & BINE_UPSCALER_FLAG_HDR) != 0u) {
        ffx_flags |= FFX_VK_PORTABLE_CONTEXT_HDR_COLOR_INPUT;
    }
    if ((dispatch->flags & BINE_UPSCALER_FLAG_REVERSED_Z) != 0u) {
        ffx_flags |= FFX_VK_PORTABLE_CONTEXT_DEPTH_INVERTED;
    }
    if (depth_infinite) {
        ffx_flags |= FFX_VK_PORTABLE_CONTEXT_DEPTH_INFINITE;
    }
    if ((backend_flags & BINE_UPSCALER_BACKEND_FLAG_AUTO_EXPOSURE) != 0u) {
        ffx_flags |= FFX_VK_PORTABLE_CONTEXT_AUTO_EXPOSURE;
    }
    static const bool debug_checking = [] {
        const char* v = std::getenv("BINE_FSR3_DEBUG_CHECKING");
        return v != nullptr && v[0] == '1';
    }();
    if (debug_checking) {
        ffx_flags |= FFX_VK_PORTABLE_CONTEXT_DEBUG_CHECKING;
    }

    const FfxVkPortableExtent2D want_max_render{
        std::max(dispatch->render_width, state.create_info.maxRenderSize.width),
        std::max(dispatch->render_height, state.create_info.maxRenderSize.height),
    };
    const FfxVkPortableExtent2D want_max_output{
        std::max(dispatch->display_width, state.create_info.maxOutputSize.width),
        std::max(dispatch->display_height, state.create_info.maxOutputSize.height),
    };
    if (state.context == nullptr && state.create_failed &&
        state.failed_flags == ffx_flags &&
        want_max_render.width <= state.failed_max_render.width &&
        want_max_render.height <= state.failed_max_render.height &&
        want_max_output.width <= state.failed_max_output.width &&
        want_max_output.height <= state.failed_max_output.height) {
        return BINE_UPSCALER_RESULT_FALLBACK;
    }

    const bool need_new_ctx =
        state.context == nullptr || state.create_info.flags != ffx_flags ||
        dispatch->render_width > state.create_info.maxRenderSize.width ||
        dispatch->render_height > state.create_info.maxRenderSize.height ||
        dispatch->display_width > state.create_info.maxOutputSize.width ||
        dispatch->display_height > state.create_info.maxOutputSize.height;

    if (need_new_ctx) {
        const auto t0 = std::chrono::steady_clock::now();
        FfxVkPortableDeviceInfo dev_info{};
        dev_info.structSize = sizeof(dev_info);
        dev_info.instance = state.host.instance;
        dev_info.physicalDevice = state.host.physical_device;
        dev_info.device = state.host.device;
        dev_info.getDeviceProcAddr = GetSdkDeviceProcAddr;
        dev_info.queue = state.host.queue;
        dev_info.queueFamilyIndex = state.host.queue_family_index;
        dev_info.shaderStorageImageWriteWithoutFormatEnabled = VK_TRUE;
        const uint32_t dcaps = LookupDeviceCaps(state.host.device);
        const bool need_subgrp_ctrl =
            state.caps.subgroupSize != 32u && state.caps.subgroupSize != 64u;
        if ((dcaps & kDevCapKnown) != 0u) {
            dev_info.shaderFloat16Enabled =
                (state.caps.shaderFloat16 && (dcaps & kDevCapShaderFloat16) != 0u) ? VK_TRUE
                                                                                   : VK_FALSE;
            dev_info.subgroupSizeControlEnabled =
                (state.caps.subgroupSizeControl && (dcaps & kDevCapSubgroupSizeControl) != 0u)
                    ? VK_TRUE
                    : VK_FALSE;
            dev_info.computeFullSubgroupsEnabled =
                (state.caps.computeFullSubgroups && (dcaps & kDevCapComputeFullSubgroups) != 0u)
                    ? VK_TRUE
                    : VK_FALSE;
        } else if (need_subgrp_ctrl) {
            dev_info.subgroupSizeControlEnabled = state.caps.subgroupSizeControl;
            dev_info.computeFullSubgroupsEnabled = state.caps.computeFullSubgroups;
        }

        FfxVkPortableUpscaleCreateInfo ci{};
        ci.structSize = sizeof(ci);
        ci.flags = ffx_flags;
        ci.maxRenderSize = {
            std::max(dispatch->render_width, state.create_info.maxRenderSize.width),
            std::max(dispatch->render_height, state.create_info.maxRenderSize.height),
        };
        ci.maxOutputSize = {
            std::max(dispatch->display_width, state.create_info.maxOutputSize.width),
            std::max(dispatch->display_height, state.create_info.maxOutputSize.height),
        };

        FfxVkPortableUpscaleContext* next_ctx = nullptr;
        const FfxVkPortableResult res =
            ffxVkPortableUpscaleContextCreate(&dev_info, &ci, &next_ctx);
        if (res != FFX_VK_PORTABLE_OK || next_ctx == nullptr) {
            state.create_failed = true;
            state.failed_flags = ffx_flags;
            state.failed_max_render = ci.maxRenderSize;
            state.failed_max_output = ci.maxOutputSize;
            char msg[160];
            std::snprintf(msg, sizeof(msg),
                          "bine_upscaler_fsr3: context create failed (%d), falling back",
                          static_cast<int>(res));
            Log(state, msg);
            return BINE_UPSCALER_RESULT_FALLBACK;
        }
        state.create_failed = false;
        if (state.context != nullptr) {
            state.retired.push_back(RetiredContext{state.context, state.dispatch_count});
        }
        state.context = next_ctx;
        state.create_info = ci;
        const auto t1 = std::chrono::steady_clock::now();
        const double ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (!state.logged_init_timing) {
            state.logged_init_timing = true;
            char msg[192];
            std::snprintf(msg, sizeof(msg),
                          "bine_upscaler_fsr3: initialized %ux%u -> %ux%u (flags=0x%x) in %.2f ms",
                          ci.maxRenderSize.width, ci.maxRenderSize.height,
                          ci.maxOutputSize.width, ci.maxOutputSize.height, ffx_flags, ms);
            Log(state, msg);
        }
    }

    FfxVkPortableUpscaleDispatchInfo info{};
    info.structSize = sizeof(info);
    info.commandBuffer = dispatch->command_buffer;
    info.color = MakePortableImage(dispatch->color, VK_IMAGE_USAGE_SAMPLED_BIT,
                                   VK_IMAGE_ASPECT_COLOR_BIT,
                                   FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    info.depth = MakePortableImage(
        dispatch->depth, VK_IMAGE_USAGE_SAMPLED_BIT,
        IsDepthFormat(dispatch->depth.format) ? VK_IMAGE_ASPECT_DEPTH_BIT
                                              : VK_IMAGE_ASPECT_COLOR_BIT,
        FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    info.motionVectors = MakePortableImage(dispatch->motion, VK_IMAGE_USAGE_SAMPLED_BIT,
                                           VK_IMAGE_ASPECT_COLOR_BIT,
                                           FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    info.exposure.structSize = sizeof(info.exposure);
    if (has_tail_images && bine_upscaler_image_usable(&dispatch->exposure)) {
        info.exposure = MakePortableImage(dispatch->exposure, VK_IMAGE_USAGE_SAMPLED_BIT,
                                          VK_IMAGE_ASPECT_COLOR_BIT,
                                          FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    }
    info.reactiveMask.structSize = sizeof(info.reactiveMask);
    const bool has_reactive = bine_upscaler_image_usable(&dispatch->reactive);
    if (has_reactive) {
        info.reactiveMask = MakePortableImage(dispatch->reactive, VK_IMAGE_USAGE_SAMPLED_BIT,
                                              VK_IMAGE_ASPECT_COLOR_BIT,
                                              FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    }
    info.transparencyAndCompositionMask.structSize = sizeof(info.transparencyAndCompositionMask);
    if (has_tail_images && bine_upscaler_image_usable(&dispatch->transparency_compose)) {
        info.transparencyAndCompositionMask = MakePortableImage(
            dispatch->transparency_compose, VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT, FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    }
    info.output = MakePortableImage(dispatch->output,
                                    VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                    VK_IMAGE_ASPECT_COLOR_BIT,
                                    FFX_VK_PORTABLE_RESOURCE_STATE_UNORDERED_ACCESS);

    const float rw = static_cast<float>(dispatch->render_width);
    const float rh = static_cast<float>(dispatch->render_height);
    static const float j_sign = EnvSign("BINE_FSR3_JITTER_SIGN", 1.0f);
    float jx = dispatch->jitter_px[0];
    float jy = dispatch->jitter_px[1];
    if ((dispatch->flags & BINE_UPSCALER_FLAG_JITTER_IN_NDC) != 0u) {
        jx = jx * 0.5f * rw;
        jy = -jy * 0.5f * rh;
    }
    // Debug: $XDG_RUNTIME_DIR/bine/fsr_jitter_scale = "sx sy" multiplies the jitter FSR receives
    // (live A/B of sign/scale/axis without a restart); re-read every 64 dispatches.
    {
        static float dbg_sx = 1.0f, dbg_sy = 1.0f;
        static uint32_t dbg_tick = 0;
        if ((dbg_tick++ & 63u) == 0u) {
            float sx = 1.0f, sy = 1.0f;
            const char* rt = std::getenv("XDG_RUNTIME_DIR");
            if (rt != nullptr) {
                char path[512];
                std::snprintf(path, sizeof(path), "%s/bine/fsr_jitter_scale", rt);
                struct stat jst {};
                if (::stat(path, &jst) == 0)
                if (FILE* f = std::fopen(path, "r"); f != nullptr) {
                    if (std::fscanf(f, "%f %f", &sx, &sy) < 2) {
                        sy = sx;
                    }
                    std::fclose(f);
                }
            }
            dbg_sx = sx;
            dbg_sy = sy;
        }
        jx *= dbg_sx;
        jy *= dbg_sy;
    }
    info.jitterOffset = {j_sign * jx, j_sign * jy};

    static const float mv_sign = EnvSign("BINE_FSR3_MV_SIGN", -1.0f);
    if ((dispatch->flags & BINE_UPSCALER_FLAG_MV_IS_PIXEL_SPACE) != 0u) {
        info.motionVectorScale = {mv_sign * dispatch->mv_scale[0],
                                  mv_sign * dispatch->mv_scale[1]};
    } else {
        info.motionVectorScale = {mv_sign * dispatch->mv_scale[0] * rw,
                                  mv_sign * dispatch->mv_scale[1] * rh};
    }

    info.renderSize = {dispatch->render_width, dispatch->render_height};
    info.outputSize = {dispatch->display_width, dispatch->display_height};
    info.frameTimeMilliseconds = frame_time_ms;
    info.preExposure = pre_exposure;
    info.cameraNear = camera_near;
    info.cameraFar = camera_far;
    info.cameraVerticalFovRadians = camera_fov_v;
    info.viewSpaceToMeters = 1.0f;
    info.sharpness = sharpness;
    info.enableSharpening = enable_sharpening ? VK_TRUE : VK_FALSE;
    info.reset = dispatch->reset != 0u ? VK_TRUE : VK_FALSE;
    info.frameId = bine_upscaler_dispatch_frame_index(dispatch);

    // upscaler_plugin.cpp hands us inputs in VK_IMAGE_LAYOUT_GENERAL (matching
    // FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ), and FFX restores them to GENERIC_READ
    // (GENERAL) before returning, so no extra layout barrier is needed here.
    const FfxVkPortableResult res = ffxVkPortableUpscaleContextRecordDispatch(state.context, &info);
    if (res != FFX_VK_PORTABLE_OK) {
        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      "bine_upscaler_fsr3: dispatch failed (%d), falling back",
                      static_cast<int>(res));
        Log(state, msg);
        return BINE_UPSCALER_RESULT_FALLBACK;
    }

    if ((state.dispatch_count % 600u) == 0u) {
        char msg[320];
        std::snprintf(msg, sizeof(msg),
                      "bine_upscaler_fsr3: dispatch #%llu render=%ux%u out=%ux%u jitter=(%.3f,%.3f) "
                      "mvscale=(%.1f,%.1f) dt=%.2fms near=%.2f far=%.0f fov=%.3f reset=%d preexp=%.3f",
                      static_cast<unsigned long long>(state.dispatch_count), info.renderSize.width,
                      info.renderSize.height, info.outputSize.width, info.outputSize.height,
                      info.jitterOffset.x, info.jitterOffset.y, info.motionVectorScale.x,
                      info.motionVectorScale.y, info.frameTimeMilliseconds, info.cameraNear,
                      info.cameraFar, info.cameraVerticalFovRadians, info.reset ? 1 : 0,
                      info.preExposure);
        Log(state, msg);
    }
    ++state.dispatch_count;
    return BINE_UPSCALER_RESULT_EXECUTED;
}

const bine_upscaler_backend_v1_t kBackend = {
    sizeof(bine_upscaler_backend_v1_t),
    BINE_UPSCALER_BACKEND_ABI_VERSION,
    "fsr3_1_4",
    1,
    BINE_UPSCALER_BACKEND_READY,
    Init,
    Shutdown,
    Dispatch,
};

} // namespace

BINE_BACKEND_EXPORT const bine_upscaler_backend_v1_t* bine_upscaler_backend_get_v1(void) {
    return &kBackend;
}

BINE_BACKEND_EXPORT void bine_upscaler_backend_note_device_caps_v1(VkDevice device, uint32_t caps) {
    if (device == VK_NULL_HANDLE) return;
    std::scoped_lock guard{g_device_caps_mutex};
    if (caps == 0u) {
        g_device_caps.erase(reinterpret_cast<void*>(device));
    } else {
        g_device_caps[reinterpret_cast<void*>(device)] = caps;
    }
}

// Hidden Vulkan entry-point shims for ffx_vk_portable.c / ffx_vk_fsr3_portable.cpp / ffx_vk.cpp.
// Routing through host->get_instance_proc_addr / host->get_device_proc_addr avoids linking
// libvulkan.so.1 and prevents re-entering the bine Vulkan layer.
extern "C" {

VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceProperties(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceProperties* pProperties) {
    if (auto fn = GetInstanceProc<PFN_vkGetPhysicalDeviceProperties>(
            "vkGetPhysicalDeviceProperties")) {
        fn(physicalDevice, pProperties);
    }
}

VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceProperties2(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceProperties2* pProperties) {
    if (auto fn = GetInstanceProc<PFN_vkGetPhysicalDeviceProperties2>(
            "vkGetPhysicalDeviceProperties2")) {
        fn(physicalDevice, pProperties);
    }
}

VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFeatures(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceFeatures* pFeatures) {
    if (auto fn = GetInstanceProc<PFN_vkGetPhysicalDeviceFeatures>(
            "vkGetPhysicalDeviceFeatures")) {
        fn(physicalDevice, pFeatures);
    }
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(
    VkDevice device, const char* pName) {
    const State* s = ActiveStateForDevice(device);
    if (s != nullptr && s->host.get_device_proc_addr != nullptr) {
        return s->host.get_device_proc_addr(device, pName);
    }
    return nullptr;
}

VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFeatures2(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceFeatures2* pFeatures) {
    if (auto fn = GetInstanceProc<PFN_vkGetPhysicalDeviceFeatures2>(
            "vkGetPhysicalDeviceFeatures2")) {
        fn(physicalDevice, pFeatures);
    }
}

VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceQueueFamilyProperties(
    VkPhysicalDevice physicalDevice, uint32_t* pQueueFamilyPropertyCount,
    VkQueueFamilyProperties* pQueueFamilyProperties) {
    if (auto fn = GetInstanceProc<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
            "vkGetPhysicalDeviceQueueFamilyProperties")) {
        fn(physicalDevice, pQueueFamilyPropertyCount, pQueueFamilyProperties);
    }
}

VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFormatProperties(
    VkPhysicalDevice physicalDevice, VkFormat format, VkFormatProperties* pFormatProperties) {
    if (auto fn = GetInstanceProc<PFN_vkGetPhysicalDeviceFormatProperties>(
            "vkGetPhysicalDeviceFormatProperties")) {
        fn(physicalDevice, format, pFormatProperties);
    }
}

VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceMemoryProperties(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceMemoryProperties* pMemoryProperties) {
    if (auto fn = GetInstanceProc<PFN_vkGetPhysicalDeviceMemoryProperties>(
            "vkGetPhysicalDeviceMemoryProperties")) {
        fn(physicalDevice, pMemoryProperties);
    }
}

VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateDeviceExtensionProperties(
    VkPhysicalDevice physicalDevice, const char* pLayerName, uint32_t* pPropertyCount,
    VkExtensionProperties* pProperties) {
    if (auto fn = GetInstanceProc<PFN_vkEnumerateDeviceExtensionProperties>(
            "vkEnumerateDeviceExtensionProperties")) {
        return fn(physicalDevice, pLayerName, pPropertyCount, pProperties);
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR VkResult VKAPI_CALL vkCreateImage(VkDevice device, const VkImageCreateInfo* pCreateInfo,
                                             const VkAllocationCallbacks* pAllocator,
                                             VkImage* pImage) {
    if (auto fn = GetDeviceProc<PFN_vkCreateImage>("vkCreateImage")) {
        return fn(device, pCreateInfo, pAllocator, pImage);
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR void VKAPI_CALL vkDestroyImage(VkDevice device, VkImage image,
                                          const VkAllocationCallbacks* pAllocator) {
    if (auto fn = GetDeviceProc<PFN_vkDestroyImage>("vkDestroyImage")) {
        fn(device, image, pAllocator);
    }
}

VKAPI_ATTR void VKAPI_CALL vkGetImageMemoryRequirements(VkDevice device, VkImage image,
                                                       VkMemoryRequirements* pMemoryRequirements) {
    if (auto fn = GetDeviceProc<PFN_vkGetImageMemoryRequirements>("vkGetImageMemoryRequirements")) {
        fn(device, image, pMemoryRequirements);
    }
}

VKAPI_ATTR VkResult VKAPI_CALL vkAllocateMemory(VkDevice device,
                                                const VkMemoryAllocateInfo* pAllocateInfo,
                                                const VkAllocationCallbacks* pAllocator,
                                                VkDeviceMemory* pMemory) {
    if (auto fn = GetDeviceProc<PFN_vkAllocateMemory>("vkAllocateMemory")) {
        return fn(device, pAllocateInfo, pAllocator, pMemory);
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR void VKAPI_CALL vkFreeMemory(VkDevice device, VkDeviceMemory memory,
                                        const VkAllocationCallbacks* pAllocator) {
    if (auto fn = GetDeviceProc<PFN_vkFreeMemory>("vkFreeMemory")) {
        fn(device, memory, pAllocator);
    }
}

VKAPI_ATTR VkResult VKAPI_CALL vkBindImageMemory(VkDevice device, VkImage image,
                                                 VkDeviceMemory memory, VkDeviceSize memoryOffset) {
    if (auto fn = GetDeviceProc<PFN_vkBindImageMemory>("vkBindImageMemory")) {
        return fn(device, image, memory, memoryOffset);
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR VkResult VKAPI_CALL vkCreateBuffer(VkDevice device,
                                              const VkBufferCreateInfo* pCreateInfo,
                                              const VkAllocationCallbacks* pAllocator,
                                              VkBuffer* pBuffer) {
    if (auto fn = GetDeviceProc<PFN_vkCreateBuffer>("vkCreateBuffer")) {
        return fn(device, pCreateInfo, pAllocator, pBuffer);
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR void VKAPI_CALL vkCmdPipelineBarrier(
    VkCommandBuffer commandBuffer, VkPipelineStageFlags srcStageMask,
    VkPipelineStageFlags dstStageMask, VkDependencyFlags dependencyFlags,
    uint32_t memoryBarrierCount, const VkMemoryBarrier* pMemoryBarriers,
    uint32_t bufferMemoryBarrierCount, const VkBufferMemoryBarrier* pBufferMemoryBarriers,
    uint32_t imageMemoryBarrierCount, const VkImageMemoryBarrier* pImageMemoryBarriers) {
    if (auto fn = GetDeviceProc<PFN_vkCmdPipelineBarrier>("vkCmdPipelineBarrier")) {
        // The FSR 3 SDK samples depth only, but its layout transitions also cover stencil
        // on combined images even when the host device uses legacy depth/stencil layouts.
        if (g_tls_combined_depth != VK_NULL_HANDLE && imageMemoryBarrierCount > 0) {
            const auto needs_stencil = [](const VkImageMemoryBarrier& barrier) {
                return barrier.image == g_tls_combined_depth &&
                       barrier.subresourceRange.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT;
            };
            const auto* end = pImageMemoryBarriers + imageMemoryBarrierCount;
            if (std::any_of(pImageMemoryBarriers, end, needs_stencil)) {
                std::vector<VkImageMemoryBarrier> barriers(pImageMemoryBarriers, end);
                for (auto& barrier : barriers) {
                    if (needs_stencil(barrier)) {
                        barrier.subresourceRange.aspectMask |= VK_IMAGE_ASPECT_STENCIL_BIT;
                    }
                }
                fn(commandBuffer, srcStageMask, dstStageMask, dependencyFlags, memoryBarrierCount,
                   pMemoryBarriers, bufferMemoryBarrierCount, pBufferMemoryBarriers,
                   imageMemoryBarrierCount, barriers.data());
                return;
            }
        }
        fn(commandBuffer, srcStageMask, dstStageMask, dependencyFlags, memoryBarrierCount,
           pMemoryBarriers, bufferMemoryBarrierCount, pBufferMemoryBarriers,
           imageMemoryBarrierCount, pImageMemoryBarriers);
    }
}

VKAPI_ATTR void VKAPI_CALL vkCmdClearColorImage(
    VkCommandBuffer commandBuffer, VkImage image, VkImageLayout imageLayout,
    const VkClearColorValue* pColor, uint32_t rangeCount, const VkImageSubresourceRange* pRanges) {
    if (auto fn = GetDeviceProc<PFN_vkCmdClearColorImage>("vkCmdClearColorImage")) {
        fn(commandBuffer, image, imageLayout, pColor, rangeCount, pRanges);
    }
}

} // extern "C"
