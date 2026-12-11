// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: MIT
//
// FSR 4 (v07 INT8/DOT4) external upscaler backend for libbine_upscaler.so
// (include/bine/upscaler_backend_abi.h).
// Wraps gpu/third_party/fsr-vulkan/src/ffx_vk_fsr4_v07*.c and routes all Vulkan calls through
// host->get_instance_proc_addr / host->get_device_proc_addr so the backend never links libvulkan
// or re-enters the layer's own hooks.
// No proprietary shaders or model weights are embedded; assets are loaded at runtime from the
// user's external directory (BINE_FSR4_ASSETS_DIR or ~/.local/share/bine/fsr4_shaders).

#include <dlfcn.h>
#if !defined(_WIN32)
#include <pwd.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

#include <vulkan/vulkan.h>

#include "bine/upscaler_backend_abi.h"
#include "ffx_vk_fsr4_v07.h"
#include "ffx_vk_fsr4_v07_assets.h"
#include "ffx_vk_fsr4_v07_schedule.h"

#ifndef VK_KHR_compute_shader_derivatives
#define VK_KHR_compute_shader_derivatives 1
#define VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME "VK_KHR_compute_shader_derivatives"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR \
    static_cast<VkStructureType>(1000201000)
typedef struct VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR {
    VkStructureType sType;
    void* pNext;
    VkBool32 computeDerivativeGroupQuads;
    VkBool32 computeDerivativeGroupLinear;
} VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR;
#endif

#ifndef VK_KHR_shader_float16_int8
#define VK_KHR_shader_float16_int8 1
#define VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME "VK_KHR_shader_float16_int8"
#endif

#ifndef VK_KHR_shader_integer_dot_product
#define VK_KHR_shader_integer_dot_product 1
#define VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME "VK_KHR_shader_integer_dot_product"
#endif

#if defined(_WIN32)
#define BINE_BACKEND_EXPORT extern "C" __declspec(dllexport)
#else
#define BINE_BACKEND_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

constexpr uint32_t kFramesInFlight = 4;

// Must match BineShaderMods::DeviceUpscalerCapBits in layer_state.h.
enum DeviceUpscalerCapBits : uint32_t {
    kDevCapKnown = 1u << 0,
    kDevCapComputeShaderDerivativesExt = 1u << 1,
    kDevCapComputeDerivativeGroupLinear = 1u << 2,
    kDevCapShaderFloat16 = 1u << 3,
    kDevCapShaderInt8 = 1u << 4,
    kDevCapShaderIntegerDotProduct = 1u << 5,
    kDevCapShaderInt16 = 1u << 6,
    kDevCapStorageImageExtendedFormats = 1u << 7,
    kDevCapStorageImageWriteWithoutFormat = 1u << 8,
};

// ffx_vk_fsr4_v07.c caps externalImages at MAX_EXTERNAL_IMAGES == 8 and keys entries by
// VkImageView without ever resetting externalImageCount. DRS target pools and swapchains rotate
// dozens of distinct VkImageView handles across frames, which would overflow MAX_EXTERNAL_IMAGES
// after 1-2 frames. Assigning one stable per-slot token handle (7 < 8) per context bundle and
// translating token -> real VkImageView inside our vkUpdateDescriptorSets shim keeps
// externalImageCount bounded for the entire lifetime of the context.
enum ExternalSlot : uint32_t {
    kExtSlotColor = 0,
    kExtSlotDepth = 1,
    kExtSlotMotion = 2,
    kExtSlotOutput = 3,
    kExtSlotExposure = 4,
    kExtSlotReactive = 5,
    kExtSlotTransparency = 6,
    kExtSlotCount = 7,
};

struct Fsr4ContextBundle {
    ffxContext ffx_ctx = nullptr;
    FfxInterface iface{};
    void* scratch = nullptr;
    size_t scratch_size = 0;
    uint32_t max_render_width = 0;
    uint32_t max_render_height = 0;
    uint32_t max_display_width = 0;
    uint32_t max_display_height = 0;
    uint32_t ffx_flags = 0;
    FfxFsr4ModelPreset requested_preset = FFX_FSR4_MODEL_PRESET_NATIVE_AA;
    FfxFsr4ModelPreset loaded_preset = FFX_FSR4_MODEL_PRESET_NATIVE_AA;
    std::string tier;
    uint64_t frame_id = 0;
    uint64_t ext_view_tokens[kExtSlotCount] = {};
    VkImageView ext_real_views[kExtSlotCount] = {};
    VkImage ext_images[kExtSlotCount] = {};
    VkImageAspectFlags ext_aspects[kExtSlotCount] = {};
};

struct RetiredContext {
    Fsr4ContextBundle* bundle = nullptr;
    uint64_t retire_dispatch = 0;
};

struct State {
    bine_upscaler_host_v1_t host{};
    std::string assets_dir;
    bool initialized = false;
    bool supported = false;
    Fsr4ContextBundle* context = nullptr;
    Fsr4ContextBundle* active_dispatch_bundle = nullptr;
    std::vector<RetiredContext> retired;
    uint64_t dispatch_count = 0;
    bool logged_init_timing = false;
    std::string last_error;
};

std::mutex g_instances_mutex;
std::mutex g_provider_create_mutex;
std::mutex g_device_caps_mutex;
std::vector<State*> g_instances;
std::unordered_map<void*, uint32_t> g_device_caps;
thread_local State* g_tls_active_state = nullptr;
thread_local char g_tls_last_init_error[128] = {};

void SetLastInitError(const char* msg) {
    if (msg == nullptr) {
        g_tls_last_init_error[0] = '\0';
        return;
    }
    std::snprintf(g_tls_last_init_error, sizeof(g_tls_last_init_error), "%s", msg);
}

void SetLastDispatchError(State& state, const std::string& msg) {
    state.last_error = msg;
}

uint32_t LookupDeviceCaps(VkDevice device) {
    if (device == VK_NULL_HANDLE) {
        return 0u;
    }
    std::scoped_lock guard{g_device_caps_mutex};
    const auto it = g_device_caps.find(reinterpret_cast<void*>(device));
    return it != g_device_caps.end() ? it->second : 0u;
}

struct ScopedActiveState {
    State* prev = nullptr;
    explicit ScopedActiveState(State* s) noexcept : prev(g_tls_active_state) {
        g_tls_active_state = s;
    }
    ~ScopedActiveState() {
        g_tls_active_state = prev;
    }
};

struct ScopedDispatchBundle {
    State& state;
    Fsr4ContextBundle* prev = nullptr;
    ScopedDispatchBundle(State& s, Fsr4ContextBundle* b) noexcept
        : state(s), prev(s.active_dispatch_bundle) {
        state.active_dispatch_bundle = b;
    }
    ~ScopedDispatchBundle() {
        state.active_dispatch_bundle = prev;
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

VkImageAspectFlags AspectForFormat(VkFormat format) {
    switch (format) {
    case VK_FORMAT_D24_UNORM_S8_UINT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
        return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    case VK_FORMAT_D16_UNORM:
    case VK_FORMAT_D32_SFLOAT:
        return VK_IMAGE_ASPECT_DEPTH_BIT;
    default:
        return VK_IMAGE_ASPECT_COLOR_BIT;
    }
}

VkImageView SlotViewToken(Fsr4ContextBundle* bundle, ExternalSlot slot) {
    return reinterpret_cast<VkImageView>(&bundle->ext_view_tokens[slot]);
}

// Maps external VkFormats to FfxSurfaceFormats accepted by ffx_vk_fsr4_v07.c:toVkFmt().
// External VkImageViews are never recreated by the provider; toVkFmt() only validates that
// in->description.format maps to a known non-UNDEFINED format. Actual sampling/storage capability
// of the underlying VkFormat is checked directly via vkGetPhysicalDeviceFormatProperties.
FfxSurfaceFormat MapVkFormatToFfx(VkFormat format) {
    switch (format) {
    case VK_FORMAT_R32G32B32A32_SFLOAT:
        return FFX_SURFACE_FORMAT_R32G32B32A32_FLOAT;
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
        return FFX_SURFACE_FORMAT_R16G16B16A16_FLOAT;
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
        return FFX_SURFACE_FORMAT_R11G11B10_FLOAT;
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
        return FFX_SURFACE_FORMAT_R8G8B8A8_UNORM;
    case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R32G32_SFLOAT:
    case VK_FORMAT_R16G16_SNORM:
    case VK_FORMAT_R8G8_UNORM:
        return FFX_SURFACE_FORMAT_R16G16_FLOAT;
    case VK_FORMAT_R16G16_UINT:
    case VK_FORMAT_R16G16_SINT:
        return FFX_SURFACE_FORMAT_R16G16_UINT;
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_D32_SFLOAT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
    case VK_FORMAT_D24_UNORM_S8_UINT:
        return FFX_SURFACE_FORMAT_R32_FLOAT;
    case VK_FORMAT_R16_SFLOAT:
    case VK_FORMAT_R16_UNORM:
    case VK_FORMAT_R16_SNORM:
    case VK_FORMAT_D16_UNORM:
        return FFX_SURFACE_FORMAT_R16_FLOAT;
    case VK_FORMAT_R32_UINT:
    case VK_FORMAT_R16_UINT:
    case VK_FORMAT_R32G32B32A32_UINT:
        return FFX_SURFACE_FORMAT_R32_UINT;
    case VK_FORMAT_R8_UINT:
    case VK_FORMAT_R8G8_UINT:
        return FFX_SURFACE_FORMAT_R8_UINT;
    case VK_FORMAT_R8_UNORM:
        return FFX_SURFACE_FORMAT_R8_UNORM;
    default:
        return FFX_SURFACE_FORMAT_UNKNOWN;
    }
}

bool ValidateDispatchFormats(const State& state, const bine_upscaler_dispatch_t& dispatch,
                             std::string* out_err) {
    if (MapVkFormatToFfx(dispatch.color.format) == FFX_SURFACE_FORMAT_UNKNOWN ||
        MapVkFormatToFfx(dispatch.depth.format) == FFX_SURFACE_FORMAT_UNKNOWN ||
        MapVkFormatToFfx(dispatch.motion.format) == FFX_SURFACE_FORMAT_UNKNOWN ||
        MapVkFormatToFfx(dispatch.output.format) == FFX_SURFACE_FORMAT_UNKNOWN) {
        if (out_err != nullptr) {
            *out_err = "unsupported external VkFormat";
        }
        return false;
    }
    auto get_fmt_props = GetInstanceProc<PFN_vkGetPhysicalDeviceFormatProperties>(
        "vkGetPhysicalDeviceFormatProperties");
    if (get_fmt_props == nullptr) {
        return true;
    }
    auto has_optimal_features = [&](VkFormat fmt, VkFormatFeatureFlags req) {
        VkFormatProperties props{};
        get_fmt_props(state.host.physical_device, fmt, &props);
        return (props.optimalTilingFeatures & req) == req;
    };
    constexpr VkFormatFeatureFlags kLinearSampled =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    if (!has_optimal_features(dispatch.output.format, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)) {
        if (out_err != nullptr) {
            *out_err = "output format lacks STORAGE_IMAGE";
        }
        return false;
    }
    if (!has_optimal_features(dispatch.color.format, kLinearSampled)) {
        if (out_err != nullptr) {
            *out_err = "color format lacks linear SAMPLED_IMAGE";
        }
        return false;
    }
    if (!has_optimal_features(dispatch.motion.format, kLinearSampled)) {
        if (out_err != nullptr) {
            *out_err = "motion format lacks linear SAMPLED_IMAGE";
        }
        return false;
    }
    if (!has_optimal_features(dispatch.depth.format, VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) {
        if (out_err != nullptr) {
            *out_err = "depth format lacks SAMPLED_IMAGE";
        }
        return false;
    }
    return true;
}

FfxApiResource MakeFfxResourceSlot(Fsr4ContextBundle* bundle, ExternalSlot slot,
                                   const bine_upscaler_image_t& img, uint32_t state,
                                   uint32_t usage) {
    FfxApiResource res{};
    res.resource = reinterpret_cast<void*>(SlotViewToken(bundle, slot));
    res.description.type = FFX_RESOURCE_TYPE_TEXTURE2D;
    res.description.format = static_cast<uint32_t>(MapVkFormatToFfx(img.format));
    res.description.width = img.width;
    res.description.height = img.height;
    res.description.depth = 1;
    res.description.mipCount = 1;
    res.description.flags = FFX_RESOURCE_FLAGS_NONE;
    res.description.usage = usage;
    res.state = state;
    return res;
}

void DestroyBundle(Fsr4ContextBundle* bundle) {
    if (bundle == nullptr) {
        return;
    }
    if (bundle->ffx_ctx != nullptr) {
        ffxFsr4V07DestroyContext(&bundle->ffx_ctx, nullptr);
        bundle->ffx_ctx = nullptr;
    }
    if (bundle->iface.device != nullptr) {
        ffxFsr4VkDestroyContext(static_cast<FfxFsr4VkContext*>(bundle->iface.device));
        bundle->iface.device = nullptr;
    }
    std::free(bundle->scratch);
    bundle->scratch = nullptr;
    delete bundle;
}

void CollectRetired(State* state) {
    size_t write = 0;
    for (size_t i = 0; i < state->retired.size(); ++i) {
        if (state->dispatch_count >= state->retired[i].retire_dispatch + kFramesInFlight + 4) {
            DestroyBundle(state->retired[i].bundle);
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

bool HasCoreAssetsInDir(const std::filesystem::path& dir) {
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) {
        return false;
    }
    const bool has_rcas = std::filesystem::is_regular_file(dir / "rcas.spv", ec) ||
                          std::filesystem::is_regular_file(dir / "opt" / "rcas.spv", ec);
    const bool has_spd =
        std::filesystem::is_regular_file(dir / "spd_auto_exposure.spv", ec) ||
        std::filesystem::is_regular_file(dir / "opt" / "spd_auto_exposure.spv", ec);
    return has_rcas && has_spd;
}

#if !defined(_WIN32)
bool RunningUnderWineOrProton() {
    const char* vars[] = {
        "STEAM_COMPAT_DATA_PATH",
        "STEAM_COMPAT_CLIENT_INSTALL_PATH",
        "WINEPREFIX",
        "WINELOADER",
        "WINEDLLPATH",
    };
    for (const char* v : vars) {
        const char* val = std::getenv(v);
        if (val != nullptr && val[0] != '\0') {
            return true;
        }
    }
    return false;
}

std::string QueryPasswdHomeDir() {
    long buf_len = sysconf(_SC_GETPW_R_SIZE_MAX);
    if (buf_len <= 0) {
        buf_len = 4096;
    }
    std::vector<char> buf(static_cast<size_t>(buf_len));
    struct passwd pwd{};
    struct passwd* result = nullptr;
    if (getpwuid_r(getuid(), &pwd, buf.data(), buf.size(), &result) == 0 && result != nullptr &&
        result->pw_dir != nullptr && result->pw_dir[0] != '\0') {
        return result->pw_dir;
    }
    return {};
}
#endif

std::string ResolveAssetsDir(const char* host_assets_dir) {
    const char* env_dir = std::getenv("BINE_FSR4_ASSETS_DIR");
    const bool has_host_override = host_assets_dir != nullptr && host_assets_dir[0] != '\0';
    const bool has_env_override = env_dir != nullptr && env_dir[0] != '\0';

    // Explicit overrides from the host struct or BINE_FSR4_ASSETS_DIR stay authoritative so
    // callers and tests pointing at a specific directory never silently pick up another path.
    if (has_host_override || has_env_override) {
        if (has_host_override && HasCoreAssetsInDir(host_assets_dir)) {
            return host_assets_dir;
        }
        if (has_env_override && HasCoreAssetsInDir(env_dir)) {
            return env_dir;
        }
        return {};
    }

    std::vector<std::filesystem::path> candidates;
    if (const char* xdg_data = std::getenv("XDG_DATA_HOME");
        xdg_data != nullptr && xdg_data[0] != '\0') {
        candidates.emplace_back(std::filesystem::path(xdg_data) / "bine" / "fsr4_shaders");
    }
    const char* home = std::getenv("HOME");
    if (home != nullptr && home[0] != '\0') {
        candidates.emplace_back(std::filesystem::path(home) / ".local" / "share" / "bine" /
                                "fsr4_shaders");
    }
#if !defined(_WIN32)
    // Under Wine/Proton or pressure-vessel, HOME may be unset or redirected into the compatdata
    // sandbox while fsr4_shaders lives in the real host user's ~/.local/share/bine/fsr4_shaders.
    if (home == nullptr || home[0] == '\0' || RunningUnderWineOrProton()) {
        const std::string pw_home = QueryPasswdHomeDir();
        if (!pw_home.empty()) {
            candidates.emplace_back(std::filesystem::path(pw_home) / ".local" / "share" / "bine" /
                                    "fsr4_shaders");
        }
    }
    if (const char* steam_client = std::getenv("STEAM_COMPAT_CLIENT_INSTALL_PATH");
        steam_client != nullptr && steam_client[0] != '\0') {
        const std::filesystem::path sc(steam_client);
        candidates.emplace_back(sc.parent_path() / "bine" / "fsr4_shaders");
        candidates.emplace_back(sc.parent_path().parent_path() / "bine" / "fsr4_shaders");
    }
#endif
    Dl_info dl{};
    if (dladdr(reinterpret_cast<const void*>(&ResolveAssetsDir), &dl) != 0 &&
        dl.dli_fname != nullptr) {
        std::filesystem::path so_dir = std::filesystem::path(dl.dli_fname).parent_path();
        if (!so_dir.empty()) {
            candidates.emplace_back(so_dir / "fsr4_shaders");
            const std::filesystem::path parent = so_dir.parent_path();
            if (!parent.empty()) {
                // Standard install layout: ~/.local/share/bine/layers/libbine_upscaler_fsr4.so
                // with assets in ~/.local/share/bine/fsr4_shaders.
                candidates.emplace_back(parent / "fsr4_shaders");
                candidates.emplace_back(parent / "share" / "bine" / "fsr4_shaders");
            }
        }
    }
    if (const char* xdg_dirs = std::getenv("XDG_DATA_DIRS");
        xdg_dirs != nullptr && xdg_dirs[0] != '\0') {
        std::string dirs(xdg_dirs);
        size_t pos = 0;
        while (pos <= dirs.size()) {
            const size_t colon = dirs.find(':', pos);
            const std::string entry =
                dirs.substr(pos, colon == std::string::npos ? std::string::npos : colon - pos);
            if (!entry.empty()) {
                candidates.emplace_back(std::filesystem::path(entry) / "bine" / "fsr4_shaders");
            }
            if (colon == std::string::npos) {
                break;
            }
            pos = colon + 1;
        }
    }
    candidates.emplace_back("/usr/local/share/bine/fsr4_shaders");
    candidates.emplace_back("/usr/share/bine/fsr4_shaders");

    for (const auto& dir : candidates) {
        if (HasCoreAssetsInDir(dir)) {
            return dir.string();
        }
    }
    return {};
}

uint32_t ApiMajorMinor(uint32_t ver) {
    return VK_MAKE_API_VERSION(0, VK_API_VERSION_MAJOR(ver), VK_API_VERSION_MINOR(ver), 0);
}

bool CheckDevicePrerequisites(const State& state, std::string* out_reason,
                              std::string* out_short_reason) {
    auto enum_exts = GetInstanceProc<PFN_vkEnumerateDeviceExtensionProperties>(
        "vkEnumerateDeviceExtensionProperties");
    auto get_features2 = GetInstanceProc<PFN_vkGetPhysicalDeviceFeatures2>(
        "vkGetPhysicalDeviceFeatures2");
    if (get_features2 == nullptr) {
        get_features2 = GetInstanceProc<PFN_vkGetPhysicalDeviceFeatures2>(
            "vkGetPhysicalDeviceFeatures2KHR");
    }
    auto get_props =
        GetInstanceProc<PFN_vkGetPhysicalDeviceProperties>("vkGetPhysicalDeviceProperties");
    if (enum_exts == nullptr || get_features2 == nullptr) {
        if (out_reason != nullptr) {
            *out_reason = "missing Vulkan physical device query entry points";
        }
        if (out_short_reason != nullptr) {
            *out_short_reason = "missing vkGetPhysicalDeviceFeatures2";
        }
        return false;
    }

    uint32_t ext_count = 0;
    if (enum_exts(state.host.physical_device, nullptr, &ext_count, nullptr) != VK_SUCCESS ||
        ext_count == 0) {
        if (out_reason != nullptr) {
            *out_reason = "failed to enumerate device extensions";
        }
        if (out_short_reason != nullptr) {
            *out_short_reason = "device ext query failed";
        }
        return false;
    }
    std::vector<VkExtensionProperties> exts(ext_count);
    if (enum_exts(state.host.physical_device, nullptr, &ext_count, exts.data()) < 0) {
        if (out_reason != nullptr) {
            *out_reason = "failed to read device extensions";
        }
        if (out_short_reason != nullptr) {
            *out_short_reason = "device ext read failed";
        }
        return false;
    }
    auto has_phys_ext = [&](const char* name) {
        for (uint32_t i = 0; i < ext_count; ++i) {
            if (std::strcmp(exts[i].extensionName, name) == 0) {
                return true;
            }
        }
        return false;
    };

    if (!has_phys_ext(VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME)) {
        if (out_reason != nullptr) {
            *out_reason = "GPU driver lacks VK_KHR_compute_shader_derivatives";
        }
        if (out_short_reason != nullptr) {
            *out_short_reason = "no compute_shader_derivatives";
        }
        return false;
    }

    uint32_t phys_api = VK_API_VERSION_1_3;
    if (get_props != nullptr) {
        VkPhysicalDeviceProperties props{};
        get_props(state.host.physical_device, &props);
        phys_api = ApiMajorMinor(props.apiVersion);
    }

    VkPhysicalDeviceFeatures2 features2{};
    features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    void** tail = &features2.pNext;

    VkPhysicalDeviceVulkan12Features features12{};
    VkPhysicalDeviceShaderFloat16Int8Features f16i8{};
    if (phys_api >= VK_API_VERSION_1_2) {
        features12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        *tail = &features12;
        tail = &features12.pNext;
    } else if (has_phys_ext(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME)) {
        f16i8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
        *tail = &f16i8;
        tail = &f16i8.pNext;
    }

    VkPhysicalDeviceVulkan13Features features13{};
    VkPhysicalDeviceShaderIntegerDotProductFeatures idot{};
    if (phys_api >= VK_API_VERSION_1_3) {
        features13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        *tail = &features13;
        tail = &features13.pNext;
    } else if (has_phys_ext(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME)) {
        idot.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
        *tail = &idot;
        tail = &idot.pNext;
    }

    VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR derivatives{};
    derivatives.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR;
    *tail = &derivatives;

    get_features2(state.host.physical_device, &features2);

    const bool fp16 = (phys_api >= VK_API_VERSION_1_2 ? features12.shaderFloat16
                                                      : f16i8.shaderFloat16) == VK_TRUE;
    const bool int8 = (phys_api >= VK_API_VERSION_1_2 ? features12.shaderInt8
                                                      : f16i8.shaderInt8) == VK_TRUE;
    const bool dot4 = (phys_api >= VK_API_VERSION_1_3 ? features13.shaderIntegerDotProduct
                                                      : idot.shaderIntegerDotProduct) == VK_TRUE;
    if (!fp16 || !int8 || !dot4 || !derivatives.computeDerivativeGroupLinear ||
        !features2.features.shaderInt16 ||
        !features2.features.shaderStorageImageExtendedFormats ||
        !features2.features.shaderStorageImageWriteWithoutFormat) {
        if (out_reason != nullptr) {
            *out_reason =
                "GPU lacks required features (fp16, int8, integerDotProduct, computeDerivatives)";
        }
        if (out_short_reason != nullptr) {
            *out_short_reason = !derivatives.computeDerivativeGroupLinear
                                    ? "no computeDerivativeGroupLinear"
                                    : "no fp16/int8/dot4";
        }
        return false;
    }

    // Verify that the features and extensions were actually enabled on VkDevice at vkCreateDevice
    // time when hosted by libbine_shader_mods.so.
    const uint32_t dev_caps = LookupDeviceCaps(state.host.device);
    if ((dev_caps & kDevCapKnown) != 0u) {
        auto fail_dev = [&](const char* full_msg, const char* short_msg) {
            if (out_reason != nullptr) *out_reason = full_msg;
            if (out_short_reason != nullptr) *out_short_reason = short_msg;
            return false;
        };
        if ((dev_caps & kDevCapComputeShaderDerivativesExt) == 0u) {
            return fail_dev("VkDevice created without VK_KHR_compute_shader_derivatives",
                            "VkDevice missing compute_shader_derivatives");
        }
        if ((dev_caps & kDevCapComputeDerivativeGroupLinear) == 0u) {
            return fail_dev("VkDevice created without computeDerivativeGroupLinear",
                            "VkDevice missing computeDerivativeGroupLinear");
        }
        if ((dev_caps & (kDevCapShaderFloat16 | kDevCapShaderInt8)) !=
            (kDevCapShaderFloat16 | kDevCapShaderInt8)) {
            return fail_dev("VkDevice created without shaderFloat16/shaderInt8",
                            "VkDevice missing fp16/int8");
        }
        if ((dev_caps & kDevCapShaderIntegerDotProduct) == 0u) {
            return fail_dev("VkDevice created without shaderIntegerDotProduct",
                            "VkDevice missing shaderIntegerDotProduct");
        }
        if ((dev_caps & (kDevCapShaderInt16 | kDevCapStorageImageExtendedFormats |
                         kDevCapStorageImageWriteWithoutFormat)) !=
            (kDevCapShaderInt16 | kDevCapStorageImageExtendedFormats |
             kDevCapStorageImageWriteWithoutFormat)) {
            return fail_dev("VkDevice created without int16/storageImage features",
                            "VkDevice missing storageImage features");
        }
    }

    return true;
}

FfxFsr4ModelPreset SelectPreset(uint32_t render_width, uint32_t display_width) {
    if (const char* env_preset = std::getenv("BINE_FSR4_PRESET");
        env_preset != nullptr && env_preset[0] != '\0') {
        if (std::strcmp(env_preset, "native") == 0 ||
            std::strcmp(env_preset, "native_aa") == 0) {
            return FFX_FSR4_MODEL_PRESET_NATIVE_AA;
        }
        if (std::strcmp(env_preset, "quality") == 0) {
            return FFX_FSR4_MODEL_PRESET_QUALITY;
        }
        if (std::strcmp(env_preset, "balanced") == 0) {
            return FFX_FSR4_MODEL_PRESET_BALANCED;
        }
        if (std::strcmp(env_preset, "performance") == 0) {
            return FFX_FSR4_MODEL_PRESET_PERFORMANCE;
        }
        if (std::strcmp(env_preset, "ultraperf") == 0 ||
            std::strcmp(env_preset, "ultra_performance") == 0) {
            return FFX_FSR4_MODEL_PRESET_ULTRA_PERFORMANCE;
        }
        if (std::strcmp(env_preset, "drs") == 0) {
            return FFX_FSR4_MODEL_PRESET_DRS;
        }
    }
    if (render_width == 0 || display_width == 0) {
        return FFX_FSR4_MODEL_PRESET_NATIVE_AA;
    }
    const float ratio = static_cast<float>(render_width) / static_cast<float>(display_width);
    if (ratio <= 0.36f) {
        return FFX_FSR4_MODEL_PRESET_ULTRA_PERFORMANCE;
    }
    if (ratio <= 0.53f) {
        return FFX_FSR4_MODEL_PRESET_PERFORMANCE;
    }
    if (ratio <= 0.62f) {
        return FFX_FSR4_MODEL_PRESET_BALANCED;
    }
    if (ratio <= 0.80f) {
        return FFX_FSR4_MODEL_PRESET_QUALITY;
    }
    return FFX_FSR4_MODEL_PRESET_NATIVE_AA;
}

bool ReadBinaryFile(const std::filesystem::path& path, std::vector<uint8_t>* out) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        return false;
    }
    const std::streamsize size = in.tellg();
    if (size <= 0) {
        return false;
    }
    out->resize(static_cast<size_t>(size));
    in.seekg(0, std::ios::beg);
    return static_cast<bool>(in.read(reinterpret_cast<char*>(out->data()), size));
}

bool ReadShaderAssetFile(const std::filesystem::path& base, const char* rel_name,
                         bool prefer_opt, std::vector<uint8_t>* out) {
    if (prefer_opt) {
        const auto opt_path = base / "opt" / rel_name;
        if (ReadBinaryFile(opt_path, out) && (out->size() % sizeof(uint32_t)) == 0) {
            return true;
        }
    }
    const auto std_path = base / rel_name;
    return ReadBinaryFile(std_path, out) && (out->size() % sizeof(uint32_t)) == 0;
}

std::string ExtractSpirvEntryPoint(const std::vector<uint8_t>& bytes) {
    if (bytes.size() < 20 || (bytes.size() % 4) != 0) {
        return "main";
    }
    const auto* words = reinterpret_cast<const uint32_t*>(bytes.data());
    const size_t word_count = bytes.size() / 4;
    if (words[0] != 0x07230203u) {
        return "main";
    }
    size_t i = 5;
    while (i < word_count) {
        const uint32_t op = words[i] & 0xffffu;
        const uint32_t wc = words[i] >> 16;
        if (wc == 0 || i + wc > word_count) {
            break;
        }
        if (op == 15u && wc >= 4u) { // OpEntryPoint
            const char* name = reinterpret_cast<const char*>(&words[i + 3]);
            const size_t max_bytes = (wc - 3u) * 4u;
            const size_t len = strnlen(name, max_bytes);
            if (len > 0 && len < max_bytes) {
                return std::string(name, len);
            }
        }
        i += wc;
    }
    return "main";
}

bool LoadAssetSetFiles(const std::filesystem::path& base, FfxFsr4ModelPreset preset,
                       uint32_t max_dw, uint32_t max_dh, bool prefer_opt,
                       FfxFsr4V07AssetSet* out_set,
                       std::vector<uint8_t> spv_bytes[FFX_FSR4_VK_PASS_COUNT],
                       std::string entry_points[FFX_FSR4_VK_PASS_COUNT],
                       std::vector<uint8_t>* initializer_bytes,
                       std::vector<uint8_t>* pre_weights_bytes, std::string* out_err) {
    if (!ffxFsr4V07BuildAssetSet(preset, max_dw, max_dh, out_set)) {
        if (out_err != nullptr) {
            *out_err = "unsupported FSR4 output size";
        }
        return false;
    }
    const char* rel_paths[FFX_FSR4_VK_PASS_COUNT] = {};
    rel_paths[0] = out_set->pre;
    for (uint32_t i = 0; i < FFX_FSR4_MODEL_PASS_COUNT; ++i) {
        rel_paths[1 + i] = out_set->model[i];
    }
    rel_paths[13] = out_set->post;
    rel_paths[14] = out_set->rcas;
    rel_paths[15] = out_set->spdAutoExposure;

    for (uint32_t i = 0; i < FFX_FSR4_VK_PASS_COUNT; ++i) {
        if (!ReadShaderAssetFile(base, rel_paths[i], prefer_opt, &spv_bytes[i])) {
            if (out_err != nullptr) {
                *out_err = std::string("missing ") + rel_paths[i];
            }
            return false;
        }
        entry_points[i] = ExtractSpirvEntryPoint(spv_bytes[i]);
    }
    if (!ReadBinaryFile(base / out_set->initializer, initializer_bytes)) {
        if (out_err != nullptr) {
            *out_err = std::string("missing ") + out_set->initializer;
        }
        return false;
    }
    if (!ReadBinaryFile(base / out_set->prePassWeights, pre_weights_bytes)) {
        if (out_err != nullptr) {
            *out_err = std::string("missing ") + out_set->prePassWeights;
        }
        return false;
    }
    return true;
}

bool CreateFsr4Bundle(State& state, uint32_t max_rw, uint32_t max_rh, uint32_t max_dw,
                      uint32_t max_dh, uint32_t ffx_flags, FfxFsr4ModelPreset requested_preset,
                      Fsr4ContextBundle** out_bundle, std::string* out_err) {
    *out_bundle = nullptr;
    const std::filesystem::path base(state.assets_dir);
    const char* opt_env = std::getenv("BINE_FSR4_OPT");
    const bool prefer_opt = opt_env == nullptr || std::strcmp(opt_env, "0") != 0;

    FfxFsr4ModelPreset loaded_preset = requested_preset;
    FfxFsr4V07AssetSet asset_set{};
    std::vector<uint8_t> spv_bytes[FFX_FSR4_VK_PASS_COUNT];
    std::string entry_points[FFX_FSR4_VK_PASS_COUNT];
    std::vector<uint8_t> initializer_bytes;
    std::vector<uint8_t> pre_weights_bytes;
    std::string primary_err;

    if (!LoadAssetSetFiles(base, requested_preset, max_dw, max_dh, prefer_opt, &asset_set,
                           spv_bytes, entry_points, &initializer_bytes, &pre_weights_bytes,
                           &primary_err)) {
        // If a specific preset's shaders were not unpacked, fall back to the universal DRS model
        // preset when present in the user's fsr4_shaders directory.
        std::string drs_err;
        if (requested_preset != FFX_FSR4_MODEL_PRESET_DRS &&
            LoadAssetSetFiles(base, FFX_FSR4_MODEL_PRESET_DRS, max_dw, max_dh, prefer_opt,
                              &asset_set, spv_bytes, entry_points, &initializer_bytes,
                              &pre_weights_bytes, &drs_err)) {
            loaded_preset = FFX_FSR4_MODEL_PRESET_DRS;
        } else {
            if (out_err != nullptr) {
                *out_err = primary_err;
            }
            return false;
        }
    }

    auto* bundle = new (std::nothrow) Fsr4ContextBundle{};
    if (bundle == nullptr) {
        if (out_err != nullptr) {
            *out_err = "out of host memory";
        }
        return false;
    }

    bundle->scratch_size = ffxFsr4VkGetScratchMemorySize();
    bundle->scratch = std::malloc(bundle->scratch_size);
    if (bundle->scratch == nullptr) {
        delete bundle;
        if (out_err != nullptr) {
            *out_err = "out of host memory for scratch";
        }
        return false;
    }

    FfxFsr4VkCreateInfo vk_ci{};
    vk_ci.device = state.host.device;
    vk_ci.physicalDevice = state.host.physical_device;
    for (uint32_t i = 0; i < FFX_FSR4_VK_PASS_COUNT; ++i) {
        vk_ci.shaders[i].spirv = reinterpret_cast<const uint32_t*>(spv_bytes[i].data());
        vk_ci.shaders[i].sizeBytes = spv_bytes[i].size();
        vk_ci.shaders[i].entryPoint = entry_points[i].c_str();
    }
    vk_ci.modelInitializer = initializer_bytes.data();
    vk_ci.modelInitializerSize = initializer_bytes.size();
    vk_ci.prePassWeights = pre_weights_bytes.data();
    vk_ci.prePassWeightsSize = pre_weights_bytes.size();
    vk_ci.scratchBuffer = bundle->scratch;
    vk_ci.scratchBufferSize = bundle->scratch_size;

    const VkResult vk_res = ffxFsr4VkCreateContext(&vk_ci, &bundle->iface);
    if (vk_res != VK_SUCCESS) {
        DestroyBundle(bundle);
        if (out_err != nullptr) {
            *out_err = "ffxFsr4VkCreateContext=" + std::to_string(static_cast<int>(vk_res));
        }
        return false;
    }

    ffxCreateContextDescUpscale up_ci{};
    up_ci.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
    up_ci.flags = ffx_flags;
    up_ci.maxRenderSize = {max_rw, max_rh};
    up_ci.maxUpscaleSize = {max_dw, max_dh};

    ffxReturnCode_t ffx_res = FFX_API_RETURN_ERROR;
    {
        std::scoped_lock create_guard{g_provider_create_mutex};
        ffxFsr4V07SetBackendInterface(&bundle->iface);
        ffx_res = ffxFsr4V07CreateContext(&bundle->ffx_ctx, &up_ci.header, nullptr);
        ffxFsr4V07SetBackendInterface(nullptr);
    }
    if (ffx_res != FFX_API_RETURN_OK || bundle->ffx_ctx == nullptr) {
        DestroyBundle(bundle);
        if (out_err != nullptr) {
            *out_err = "ffxFsr4V07CreateContext=" + std::to_string(ffx_res);
        }
        return false;
    }

    bundle->max_render_width = max_rw;
    bundle->max_render_height = max_rh;
    bundle->max_display_width = max_dw;
    bundle->max_display_height = max_dh;
    bundle->ffx_flags = ffx_flags;
    bundle->requested_preset = requested_preset;
    bundle->loaded_preset = loaded_preset;
    bundle->tier = asset_set.tier;
    *out_bundle = bundle;
    return true;
}

bool RegisterExternalSlotImage(Fsr4ContextBundle* bundle, ExternalSlot slot,
                               const bine_upscaler_image_t& img) {
    if (!bine_upscaler_image_usable(&img)) {
        bundle->ext_real_views[slot] = VK_NULL_HANDLE;
        bundle->ext_images[slot] = VK_NULL_HANDLE;
        bundle->ext_aspects[slot] = VK_IMAGE_ASPECT_COLOR_BIT;
        return true;
    }
    bundle->ext_real_views[slot] = img.view;
    bundle->ext_images[slot] = img.image;
    bundle->ext_aspects[slot] = AspectForFormat(img.format);

    const VkImageLayout layout =
        (img.layout != VK_IMAGE_LAYOUT_UNDEFINED && img.layout != VK_IMAGE_LAYOUT_PREINITIALIZED)
            ? img.layout
            : VK_IMAGE_LAYOUT_GENERAL;
    FfxFsr4VkExternalImageState st{};
    st.structSize = sizeof(st);
    st.image = img.image;
    st.view = SlotViewToken(bundle, slot);
    st.layout = img.layout;
    st.stageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT;
    st.accessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    st.restoreLayout = layout;
    st.restoreStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    st.restoreAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    return ffxFsr4VkSetExternalImageState(&bundle->iface, &st) == VK_SUCCESS;
}

VkResult Init(const bine_upscaler_host_v1_t* host, const char* assets_dir, void** user_ctx) {
    SetLastInitError(nullptr);
    if (host == nullptr || user_ctx == nullptr ||
        host->abi_version != BINE_UPSCALER_BACKEND_ABI_VERSION ||
        host->struct_size < sizeof(bine_upscaler_host_v1_t) ||
        host->physical_device == VK_NULL_HANDLE || host->device == VK_NULL_HANDLE ||
        host->get_instance_proc_addr == nullptr || host->get_device_proc_addr == nullptr) {
        SetLastInitError("invalid backend host struct");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    auto* state_ptr = new (std::nothrow) State{};
    if (state_ptr == nullptr) {
        SetLastInitError("out of host memory");
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    State& state = *state_ptr;
    state.host = *host;
    state.initialized = true;
    ScopedActiveState active_guard{state_ptr};

    state.assets_dir = ResolveAssetsDir(assets_dir);
    if (state.assets_dir.empty()) {
        SetLastInitError("missing fsr4_shaders");
        Log(state,
            "bine_upscaler_fsr4: FSR 4 assets directory not found (set BINE_FSR4_ASSETS_DIR or "
            "~/.local/share/bine/fsr4_shaders), falling back");
        delete state_ptr;
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    std::string reason;
    std::string short_reason;
    if (!CheckDevicePrerequisites(state, &reason, &short_reason)) {
        SetLastInitError(short_reason.empty() ? reason.c_str() : short_reason.c_str());
        char msg[256];
        std::snprintf(msg, sizeof(msg), "bine_upscaler_fsr4: %s, falling back", reason.c_str());
        Log(state, msg);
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
        if (state.context != nullptr || !state.retired.empty()) {
            if (auto wait_idle = GetDeviceProc<PFN_vkDeviceWaitIdle>("vkDeviceWaitIdle")) {
                wait_idle(state.host.device);
            }
        }
        if (state.context != nullptr) {
            DestroyBundle(state.context);
            state.context = nullptr;
        }
        for (auto& entry : state.retired) {
            DestroyBundle(entry.bundle);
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

void WaitDeviceOrQueueIdle(const State& state) {
    if (auto queue_wait = GetDeviceProc<PFN_vkQueueWaitIdle>("vkQueueWaitIdle");
        queue_wait != nullptr && state.host.queue != VK_NULL_HANDLE) {
        queue_wait(state.host.queue);
    } else if (auto dev_wait = GetDeviceProc<PFN_vkDeviceWaitIdle>("vkDeviceWaitIdle")) {
        dev_wait(state.host.device);
    }
}

bine_upscaler_result_t Dispatch(void* user_ctx, const bine_upscaler_dispatch_t* dispatch) {
    if (user_ctx == nullptr) {
        return BINE_UPSCALER_RESULT_ERROR;
    }
    auto* state_ptr = static_cast<State*>(user_ctx);
    ScopedActiveState active_guard{state_ptr};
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
        SetLastDispatchError(state, "invalid dispatch inputs");
        return BINE_UPSCALER_RESULT_FALLBACK;
    }

    std::string fmt_err;
    if (!ValidateDispatchFormats(state, *dispatch, &fmt_err)) {
        SetLastDispatchError(state, fmt_err);
        return BINE_UPSCALER_RESULT_FALLBACK;
    }

    CollectRetired(&state);

    if (dispatch->assets_dir != nullptr && dispatch->assets_dir[0] != '\0' &&
        state.assets_dir != dispatch->assets_dir &&
        HasCoreAssetsInDir(dispatch->assets_dir)) {
        state.assets_dir = dispatch->assets_dir;
    }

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

    uint32_t ffx_flags = FFX_UPSCALE_ENABLE_DYNAMIC_RESOLUTION;
    if ((dispatch->flags & BINE_UPSCALER_FLAG_HDR) != 0u) {
        ffx_flags |= FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE;
    }
    if ((dispatch->flags & BINE_UPSCALER_FLAG_REVERSED_Z) != 0u) {
        ffx_flags |= FFX_UPSCALE_ENABLE_DEPTH_INVERTED;
    }
    if (depth_infinite) {
        ffx_flags |= FFX_UPSCALE_ENABLE_DEPTH_INFINITE;
    }
    const bool auto_exposure =
        (backend_flags & BINE_UPSCALER_BACKEND_FLAG_AUTO_EXPOSURE) != 0u;
    if (auto_exposure) {
        ffx_flags |= FFX_UPSCALE_ENABLE_AUTO_EXPOSURE;
    }

    const FfxFsr4ModelPreset preset =
        SelectPreset(dispatch->render_width, dispatch->display_width);
    const uint32_t aligned_dw = (dispatch->display_width + 7u) & ~7u;
    const uint32_t aligned_dh = (dispatch->display_height + 7u) & ~7u;
    const uint32_t target_max_dw =
        state.context != nullptr ? std::max(aligned_dw, state.context->max_display_width)
                                 : aligned_dw;
    const uint32_t target_max_dh =
        state.context != nullptr ? std::max(aligned_dh, state.context->max_display_height)
                                 : aligned_dh;
    const uint32_t target_max_rw =
        std::max({dispatch->render_width, target_max_dw,
                  state.context != nullptr ? state.context->max_render_width : 0u});
    const uint32_t target_max_rh =
        std::max({dispatch->render_height, target_max_dh,
                  state.context != nullptr ? state.context->max_render_height : 0u});

    const char* tier_cstr = ffxFsr4V07SelectAssetTier(target_max_dw, target_max_dh);
    if (tier_cstr == nullptr) {
        SetLastDispatchError(state, "unsupported output resolution");
        return BINE_UPSCALER_RESULT_FALLBACK;
    }

    const bool need_new_ctx =
        state.context == nullptr || state.context->ffx_flags != ffx_flags ||
        state.context->requested_preset != preset || state.context->tier != tier_cstr ||
        dispatch->render_width > state.context->max_render_width ||
        dispatch->render_height > state.context->max_render_height ||
        aligned_dw > state.context->max_display_width ||
        aligned_dh > state.context->max_display_height;

    bool force_reset = dispatch->reset != 0u;
    if (need_new_ctx) {
        const auto t0 = std::chrono::steady_clock::now();
        Fsr4ContextBundle* next_bundle = nullptr;
        std::string err;
        if (!CreateFsr4Bundle(state, target_max_rw, target_max_rh, target_max_dw, target_max_dh,
                              ffx_flags, preset, &next_bundle, &err)) {
            SetLastDispatchError(state, err);
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "bine_upscaler_fsr4: context create failed (%s), falling back",
                          err.c_str());
            Log(state, msg);
            return BINE_UPSCALER_RESULT_FALLBACK;
        }
        if (state.context != nullptr) {
            state.retired.push_back(RetiredContext{state.context, state.dispatch_count});
        }
        state.context = next_bundle;
        force_reset = true;
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (!state.logged_init_timing) {
            state.logged_init_timing = true;
            char msg[240];
            std::snprintf(msg, sizeof(msg),
                          "bine_upscaler_fsr4: initialized preset=%s tier=%s %ux%u -> %ux%u "
                          "(flags=0x%x) in %.2f ms",
                          ffxFsr4ModelPresetName(next_bundle->loaded_preset), tier_cstr,
                          target_max_rw, target_max_rh, target_max_dw, target_max_dh, ffx_flags,
                          ms);
            Log(state, msg);
        }
    }

    Fsr4ContextBundle* bundle = state.context;
    ScopedDispatchBundle bundle_guard{state, bundle};

    if (bundle->frame_id >= 3) {
        ffxFsr4VkRetireFrame(&bundle->iface, bundle->frame_id - 3);
    }
    VkResult begin_res = ffxFsr4VkBeginFrame(&bundle->iface, bundle->frame_id);
    if (begin_res == VK_NOT_READY || begin_res == VK_ERROR_VALIDATION_FAILED_EXT) {
        WaitDeviceOrQueueIdle(state);
        ffxFsr4VkRetireFrame(&bundle->iface, bundle->frame_id);
        begin_res = ffxFsr4VkBeginFrame(&bundle->iface, bundle->frame_id);
    }
    if (begin_res != VK_SUCCESS) {
        SetLastDispatchError(state, "BeginFrame failed (" +
                                        std::to_string(static_cast<int>(begin_res)) + ")");
        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      "bine_upscaler_fsr4: BeginFrame failed (%d), falling back",
                      static_cast<int>(begin_res));
        Log(state, msg);
        return BINE_UPSCALER_RESULT_FALLBACK;
    }

    // Clear all optional slot bindings before populating this frame's views.
    for (uint32_t s = 0; s < kExtSlotCount; ++s) {
        bundle->ext_real_views[s] = VK_NULL_HANDLE;
        bundle->ext_images[s] = VK_NULL_HANDLE;
        bundle->ext_aspects[s] = VK_IMAGE_ASPECT_COLOR_BIT;
    }

    if (!RegisterExternalSlotImage(bundle, kExtSlotColor, dispatch->color) ||
        !RegisterExternalSlotImage(bundle, kExtSlotDepth, dispatch->depth) ||
        !RegisterExternalSlotImage(bundle, kExtSlotMotion, dispatch->motion) ||
        !RegisterExternalSlotImage(bundle, kExtSlotOutput, dispatch->output) ||
        (has_tail_images &&
         !RegisterExternalSlotImage(bundle, kExtSlotExposure, dispatch->exposure)) ||
        !RegisterExternalSlotImage(bundle, kExtSlotReactive, dispatch->reactive) ||
        (has_tail_images && !RegisterExternalSlotImage(bundle, kExtSlotTransparency,
                                                       dispatch->transparency_compose))) {
        ffxFsr4VkRetireFrame(&bundle->iface, bundle->frame_id);
        SetLastDispatchError(state, "external image registration failed");
        Log(state, "bine_upscaler_fsr4: external image registration failed, falling back");
        return BINE_UPSCALER_RESULT_FALLBACK;
    }

    ffxDispatchDescUpscale info{};
    info.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
    info.commandList = reinterpret_cast<void*>(dispatch->command_buffer);
    info.color =
        MakeFfxResourceSlot(bundle, kExtSlotColor, dispatch->color,
                            FFX_API_RESOURCE_STATE_COMPUTE_READ, 0u);
    info.depth =
        MakeFfxResourceSlot(bundle, kExtSlotDepth, dispatch->depth,
                            FFX_API_RESOURCE_STATE_COMPUTE_READ, 0u);
    info.motionVectors =
        MakeFfxResourceSlot(bundle, kExtSlotMotion, dispatch->motion,
                            FFX_API_RESOURCE_STATE_COMPUTE_READ, 0u);
    if (has_tail_images && bine_upscaler_image_usable(&dispatch->exposure)) {
        info.exposure =
            MakeFfxResourceSlot(bundle, kExtSlotExposure, dispatch->exposure,
                                FFX_API_RESOURCE_STATE_COMPUTE_READ, 0u);
    }
    if (bine_upscaler_image_usable(&dispatch->reactive)) {
        info.reactive =
            MakeFfxResourceSlot(bundle, kExtSlotReactive, dispatch->reactive,
                                FFX_API_RESOURCE_STATE_COMPUTE_READ, 0u);
    }
    if (has_tail_images && bine_upscaler_image_usable(&dispatch->transparency_compose)) {
        info.transparencyAndComposition = MakeFfxResourceSlot(
            bundle, kExtSlotTransparency, dispatch->transparency_compose,
            FFX_API_RESOURCE_STATE_COMPUTE_READ, 0u);
    }
    info.output =
        MakeFfxResourceSlot(bundle, kExtSlotOutput, dispatch->output,
                            FFX_API_RESOURCE_STATE_UNORDERED_ACCESS, 0u);

    const float rw = static_cast<float>(dispatch->render_width);
    const float rh = static_cast<float>(dispatch->render_height);
    const float j_sign = EnvSign("BINE_FSR4_JITTER_SIGN", 1.0f);
    float jx = dispatch->jitter_px[0];
    float jy = dispatch->jitter_px[1];
    if ((dispatch->flags & BINE_UPSCALER_FLAG_JITTER_IN_NDC) != 0u) {
        jx = jx * 0.5f * rw;
        jy = -jy * 0.5f * rh;
    }
    info.jitterOffset = {j_sign * jx, j_sign * jy};

    const float mv_sign = EnvSign("BINE_FSR4_MV_SIGN", -1.0f);
    if ((dispatch->flags & BINE_UPSCALER_FLAG_MV_IS_PIXEL_SPACE) != 0u) {
        info.motionVectorScale = {mv_sign * dispatch->mv_scale[0],
                                  mv_sign * dispatch->mv_scale[1]};
    } else {
        info.motionVectorScale = {mv_sign * dispatch->mv_scale[0] * rw,
                                  mv_sign * dispatch->mv_scale[1] * rh};
    }

    info.renderSize = {dispatch->render_width, dispatch->render_height};
    info.upscaleSize = {dispatch->display_width, dispatch->display_height};
    info.enableSharpening = enable_sharpening;
    info.enableAutoExposure = auto_exposure;
    info.sharpness = sharpness;
    info.frameTimeDelta = frame_time_ms;
    info.preExposure = pre_exposure;
    info.reset = force_reset;
    info.cameraNear = camera_near;
    info.cameraFar = camera_far;
    info.cameraFovAngleVertical = camera_fov_v;
    info.viewSpaceToMetersFactor = 1.0f;

    const ffxReturnCode_t res = ffxFsr4V07Dispatch(&bundle->ffx_ctx, &info.header);
    const uint64_t cur_frame = bundle->frame_id++;
    if (res != FFX_API_RETURN_OK) {
        // Retire the aborted recording frame so c->recordingFrame does not stay locked.
        ffxFsr4VkRetireFrame(&bundle->iface, cur_frame);
        SetLastDispatchError(state, "ffxFsr4V07Dispatch=" + std::to_string(res));
        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      "bine_upscaler_fsr4: dispatch failed (%u), falling back", res);
        Log(state, msg);
        return BINE_UPSCALER_RESULT_FALLBACK;
    }

    state.last_error.clear();
    if ((state.dispatch_count % 600u) == 0u) {
        char msg[320];
        std::snprintf(msg, sizeof(msg),
                      "bine_upscaler_fsr4: dispatch #%llu preset=%s render=%ux%u out=%ux%u "
                      "jitter=(%.3f,%.3f) mvscale=(%.1f,%.1f) dt=%.2fms reset=%d",
                      static_cast<unsigned long long>(state.dispatch_count),
                      ffxFsr4ModelPresetName(bundle->loaded_preset), info.renderSize.width,
                      info.renderSize.height, info.upscaleSize.width, info.upscaleSize.height,
                      info.jitterOffset.x, info.jitterOffset.y, info.motionVectorScale.x,
                      info.motionVectorScale.y, info.frameTimeDelta, info.reset ? 1 : 0);
        Log(state, msg);
    }
    ++state.dispatch_count;
    return BINE_UPSCALER_RESULT_EXECUTED;
}

const bine_upscaler_backend_v1_t kBackend = {
    sizeof(bine_upscaler_backend_v1_t),
    BINE_UPSCALER_BACKEND_ABI_VERSION,
    "fsr4_v07",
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
    if (device == VK_NULL_HANDLE) {
        return;
    }
    std::scoped_lock guard{g_device_caps_mutex};
    if (caps == 0u) {
        g_device_caps.erase(reinterpret_cast<void*>(device));
    } else {
        g_device_caps[reinterpret_cast<void*>(device)] = caps;
    }
}

BINE_BACKEND_EXPORT const char* bine_upscaler_backend_last_init_error_v1(void) {
    return g_tls_last_init_error[0] != '\0' ? g_tls_last_init_error : nullptr;
}

BINE_BACKEND_EXPORT const char* bine_upscaler_backend_last_error_v1(void* user_ctx) {
    if (user_ctx == nullptr) {
        return nullptr;
    }
    const State& state = *static_cast<const State*>(user_ctx);
    return state.last_error.empty() ? nullptr : state.last_error.c_str();
}

// Hidden Vulkan entry-point shims for ffx_vk_fsr4_v07.c.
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

VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFeatures2(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceFeatures2* pFeatures) {
    auto fn = GetInstanceProc<PFN_vkGetPhysicalDeviceFeatures2>("vkGetPhysicalDeviceFeatures2");
    if (fn == nullptr) {
        fn = GetInstanceProc<PFN_vkGetPhysicalDeviceFeatures2>("vkGetPhysicalDeviceFeatures2KHR");
    }
    if (fn != nullptr) {
        fn(physicalDevice, pFeatures);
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

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice device, const char* pName) {
    const State* s = ActiveStateForDevice(device);
    if (s != nullptr && s->host.get_device_proc_addr != nullptr) {
        return s->host.get_device_proc_addr(device, pName);
    }
    return nullptr;
}

VKAPI_ATTR VkResult VKAPI_CALL vkDeviceWaitIdle(VkDevice device) {
    if (auto fn = GetDeviceProc<PFN_vkDeviceWaitIdle>("vkDeviceWaitIdle")) {
        return fn(device);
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

VKAPI_ATTR void VKAPI_CALL vkDestroyBuffer(VkDevice device, VkBuffer buffer,
                                           const VkAllocationCallbacks* pAllocator) {
    if (auto fn = GetDeviceProc<PFN_vkDestroyBuffer>("vkDestroyBuffer")) {
        fn(device, buffer, pAllocator);
    }
}

VKAPI_ATTR void VKAPI_CALL vkGetBufferMemoryRequirements(VkDevice device, VkBuffer buffer,
                                                        VkMemoryRequirements* pMemoryRequirements) {
    if (auto fn = GetDeviceProc<PFN_vkGetBufferMemoryRequirements>(
            "vkGetBufferMemoryRequirements")) {
        fn(device, buffer, pMemoryRequirements);
    }
}

VKAPI_ATTR VkResult VKAPI_CALL vkBindBufferMemory(VkDevice device, VkBuffer buffer,
                                                  VkDeviceMemory memory,
                                                  VkDeviceSize memoryOffset) {
    if (auto fn = GetDeviceProc<PFN_vkBindBufferMemory>("vkBindBufferMemory")) {
        return fn(device, buffer, memory, memoryOffset);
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

VKAPI_ATTR VkResult VKAPI_CALL vkBindImageMemory(VkDevice device, VkImage image,
                                                 VkDeviceMemory memory, VkDeviceSize memoryOffset) {
    if (auto fn = GetDeviceProc<PFN_vkBindImageMemory>("vkBindImageMemory")) {
        return fn(device, image, memory, memoryOffset);
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR VkResult VKAPI_CALL vkCreateImageView(VkDevice device,
                                                 const VkImageViewCreateInfo* pCreateInfo,
                                                 const VkAllocationCallbacks* pAllocator,
                                                 VkImageView* pView) {
    if (auto fn = GetDeviceProc<PFN_vkCreateImageView>("vkCreateImageView")) {
        return fn(device, pCreateInfo, pAllocator, pView);
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR void VKAPI_CALL vkDestroyImageView(VkDevice device, VkImageView imageView,
                                              const VkAllocationCallbacks* pAllocator) {
    if (auto fn = GetDeviceProc<PFN_vkDestroyImageView>("vkDestroyImageView")) {
        fn(device, imageView, pAllocator);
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

VKAPI_ATTR VkResult VKAPI_CALL vkMapMemory(VkDevice device, VkDeviceMemory memory,
                                           VkDeviceSize offset, VkDeviceSize size,
                                           VkMemoryMapFlags flags, void** ppData) {
    if (auto fn = GetDeviceProc<PFN_vkMapMemory>("vkMapMemory")) {
        return fn(device, memory, offset, size, flags, ppData);
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR void VKAPI_CALL vkUnmapMemory(VkDevice device, VkDeviceMemory memory) {
    if (auto fn = GetDeviceProc<PFN_vkUnmapMemory>("vkUnmapMemory")) {
        fn(device, memory);
    }
}

VKAPI_ATTR VkResult VKAPI_CALL vkCreateSampler(VkDevice device,
                                               const VkSamplerCreateInfo* pCreateInfo,
                                               const VkAllocationCallbacks* pAllocator,
                                               VkSampler* pSampler) {
    if (auto fn = GetDeviceProc<PFN_vkCreateSampler>("vkCreateSampler")) {
        return fn(device, pCreateInfo, pAllocator, pSampler);
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR void VKAPI_CALL vkDestroySampler(VkDevice device, VkSampler sampler,
                                            const VkAllocationCallbacks* pAllocator) {
    if (auto fn = GetDeviceProc<PFN_vkDestroySampler>("vkDestroySampler")) {
        fn(device, sampler, pAllocator);
    }
}

VKAPI_ATTR VkResult VKAPI_CALL vkCreateShaderModule(VkDevice device,
                                                    const VkShaderModuleCreateInfo* pCreateInfo,
                                                    const VkAllocationCallbacks* pAllocator,
                                                    VkShaderModule* pShaderModule) {
    if (auto fn = GetDeviceProc<PFN_vkCreateShaderModule>("vkCreateShaderModule")) {
        return fn(device, pCreateInfo, pAllocator, pShaderModule);
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR void VKAPI_CALL vkDestroyShaderModule(VkDevice device, VkShaderModule shaderModule,
                                                 const VkAllocationCallbacks* pAllocator) {
    if (auto fn = GetDeviceProc<PFN_vkDestroyShaderModule>("vkDestroyShaderModule")) {
        fn(device, shaderModule, pAllocator);
    }
}

VKAPI_ATTR VkResult VKAPI_CALL vkCreateDescriptorSetLayout(
    VkDevice device, const VkDescriptorSetLayoutCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkDescriptorSetLayout* pSetLayout) {
    if (auto fn = GetDeviceProc<PFN_vkCreateDescriptorSetLayout>("vkCreateDescriptorSetLayout")) {
        return fn(device, pCreateInfo, pAllocator, pSetLayout);
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR void VKAPI_CALL vkDestroyDescriptorSetLayout(VkDevice device,
                                                        VkDescriptorSetLayout descriptorSetLayout,
                                                        const VkAllocationCallbacks* pAllocator) {
    if (auto fn = GetDeviceProc<PFN_vkDestroyDescriptorSetLayout>("vkDestroyDescriptorSetLayout")) {
        fn(device, descriptorSetLayout, pAllocator);
    }
}

VKAPI_ATTR VkResult VKAPI_CALL vkCreatePipelineLayout(VkDevice device,
                                                      const VkPipelineLayoutCreateInfo* pCreateInfo,
                                                      const VkAllocationCallbacks* pAllocator,
                                                      VkPipelineLayout* pPipelineLayout) {
    if (auto fn = GetDeviceProc<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout")) {
        return fn(device, pCreateInfo, pAllocator, pPipelineLayout);
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR void VKAPI_CALL vkDestroyPipelineLayout(VkDevice device, VkPipelineLayout pipelineLayout,
                                                   const VkAllocationCallbacks* pAllocator) {
    if (auto fn = GetDeviceProc<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout")) {
        fn(device, pipelineLayout, pAllocator);
    }
}

VKAPI_ATTR VkResult VKAPI_CALL vkCreateComputePipelines(
    VkDevice device, VkPipelineCache pipelineCache, uint32_t createInfoCount,
    const VkComputePipelineCreateInfo* pCreateInfos, const VkAllocationCallbacks* pAllocator,
    VkPipeline* pPipelines) {
    if (auto fn = GetDeviceProc<PFN_vkCreateComputePipelines>("vkCreateComputePipelines")) {
        return fn(device, pipelineCache, createInfoCount, pCreateInfos, pAllocator, pPipelines);
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR void VKAPI_CALL vkDestroyPipeline(VkDevice device, VkPipeline pipeline,
                                             const VkAllocationCallbacks* pAllocator) {
    if (auto fn = GetDeviceProc<PFN_vkDestroyPipeline>("vkDestroyPipeline")) {
        fn(device, pipeline, pAllocator);
    }
}

VKAPI_ATTR VkResult VKAPI_CALL vkCreateDescriptorPool(VkDevice device,
                                                      const VkDescriptorPoolCreateInfo* pCreateInfo,
                                                      const VkAllocationCallbacks* pAllocator,
                                                      VkDescriptorPool* pDescriptorPool) {
    if (auto fn = GetDeviceProc<PFN_vkCreateDescriptorPool>("vkCreateDescriptorPool")) {
        return fn(device, pCreateInfo, pAllocator, pDescriptorPool);
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR void VKAPI_CALL vkDestroyDescriptorPool(VkDevice device, VkDescriptorPool descriptorPool,
                                                   const VkAllocationCallbacks* pAllocator) {
    if (auto fn = GetDeviceProc<PFN_vkDestroyDescriptorPool>("vkDestroyDescriptorPool")) {
        fn(device, descriptorPool, pAllocator);
    }
}

VKAPI_ATTR VkResult VKAPI_CALL vkResetDescriptorPool(VkDevice device,
                                                     VkDescriptorPool descriptorPool,
                                                     VkDescriptorPoolResetFlags flags) {
    if (auto fn = GetDeviceProc<PFN_vkResetDescriptorPool>("vkResetDescriptorPool")) {
        return fn(device, descriptorPool, flags);
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR VkResult VKAPI_CALL vkAllocateDescriptorSets(
    VkDevice device, const VkDescriptorSetAllocateInfo* pAllocateInfo,
    VkDescriptorSet* pDescriptorSets) {
    if (auto fn = GetDeviceProc<PFN_vkAllocateDescriptorSets>("vkAllocateDescriptorSets")) {
        return fn(device, pAllocateInfo, pDescriptorSets);
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR void VKAPI_CALL vkUpdateDescriptorSets(
    VkDevice device, uint32_t descriptorWriteCount, const VkWriteDescriptorSet* pDescriptorWrites,
    uint32_t descriptorCopyCount, const VkCopyDescriptorSet* pDescriptorCopies) {
    auto fn = GetDeviceProc<PFN_vkUpdateDescriptorSets>("vkUpdateDescriptorSets");
    if (fn == nullptr) {
        return;
    }
    const State* s = ActiveStateForDevice(device);
    Fsr4ContextBundle* b = s != nullptr ? s->active_dispatch_bundle : nullptr;
    if (b != nullptr && descriptorWriteCount > 0 && pDescriptorWrites != nullptr) {
        auto resolve_token = [&](VkImageView v) -> VkImageView {
            for (uint32_t slot = 0; slot < kExtSlotCount; ++slot) {
                if (v == SlotViewToken(b, static_cast<ExternalSlot>(slot))) {
                    return b->ext_real_views[slot];
                }
            }
            return v;
        };
        auto is_image_desc = [](VkDescriptorType t) {
            return t == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
                   t == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                   t == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                   t == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
        };
        bool needs_rewrite = false;
        size_t total_img_infos = 0;
        for (uint32_t i = 0; i < descriptorWriteCount; ++i) {
            const VkWriteDescriptorSet& w = pDescriptorWrites[i];
            if (is_image_desc(w.descriptorType) && w.pImageInfo != nullptr) {
                total_img_infos += w.descriptorCount;
                for (uint32_t j = 0; j < w.descriptorCount; ++j) {
                    if (resolve_token(w.pImageInfo[j].imageView) != w.pImageInfo[j].imageView) {
                        needs_rewrite = true;
                    }
                }
            }
        }
        if (needs_rewrite) {
            std::vector<VkWriteDescriptorSet> writes(pDescriptorWrites,
                                                     pDescriptorWrites + descriptorWriteCount);
            std::vector<VkDescriptorImageInfo> infos;
            infos.reserve(total_img_infos);
            for (uint32_t i = 0; i < descriptorWriteCount; ++i) {
                VkWriteDescriptorSet& w = writes[i];
                if (is_image_desc(w.descriptorType) && w.pImageInfo != nullptr &&
                    w.descriptorCount > 0) {
                    const size_t start = infos.size();
                    for (uint32_t j = 0; j < w.descriptorCount; ++j) {
                        VkDescriptorImageInfo info = w.pImageInfo[j];
                        info.imageView = resolve_token(info.imageView);
                        infos.push_back(info);
                    }
                    w.pImageInfo = &infos[start];
                }
            }
            fn(device, descriptorWriteCount, writes.data(), descriptorCopyCount, pDescriptorCopies);
            return;
        }
    }
    fn(device, descriptorWriteCount, pDescriptorWrites, descriptorCopyCount, pDescriptorCopies);
}

VKAPI_ATTR VkResult VKAPI_CALL vkCreateQueryPool(VkDevice device,
                                                 const VkQueryPoolCreateInfo* pCreateInfo,
                                                 const VkAllocationCallbacks* pAllocator,
                                                 VkQueryPool* pQueryPool) {
    if (auto fn = GetDeviceProc<PFN_vkCreateQueryPool>("vkCreateQueryPool")) {
        return fn(device, pCreateInfo, pAllocator, pQueryPool);
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR void VKAPI_CALL vkDestroyQueryPool(VkDevice device, VkQueryPool queryPool,
                                              const VkAllocationCallbacks* pAllocator) {
    if (auto fn = GetDeviceProc<PFN_vkDestroyQueryPool>("vkDestroyQueryPool")) {
        fn(device, queryPool, pAllocator);
    }
}

VKAPI_ATTR VkResult VKAPI_CALL vkGetQueryPoolResults(VkDevice device, VkQueryPool queryPool,
                                                     uint32_t firstQuery, uint32_t queryCount,
                                                     size_t dataSize, void* pData,
                                                     VkDeviceSize stride,
                                                     VkQueryResultFlags flags) {
    if (auto fn = GetDeviceProc<PFN_vkGetQueryPoolResults>("vkGetQueryPoolResults")) {
        return fn(device, queryPool, firstQuery, queryCount, dataSize, pData, stride, flags);
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR void VKAPI_CALL vkCmdBindPipeline(VkCommandBuffer commandBuffer,
                                             VkPipelineBindPoint pipelineBindPoint,
                                             VkPipeline pipeline) {
    if (auto fn = GetDeviceProc<PFN_vkCmdBindPipeline>("vkCmdBindPipeline")) {
        fn(commandBuffer, pipelineBindPoint, pipeline);
    }
}

VKAPI_ATTR void VKAPI_CALL vkCmdBindDescriptorSets(
    VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint, VkPipelineLayout layout,
    uint32_t firstSet, uint32_t descriptorSetCount, const VkDescriptorSet* pDescriptorSets,
    uint32_t dynamicOffsetCount, const uint32_t* pDynamicOffsets) {
    if (auto fn = GetDeviceProc<PFN_vkCmdBindDescriptorSets>("vkCmdBindDescriptorSets")) {
        fn(commandBuffer, pipelineBindPoint, layout, firstSet, descriptorSetCount, pDescriptorSets,
           dynamicOffsetCount, pDynamicOffsets);
    }
}

VKAPI_ATTR void VKAPI_CALL vkCmdDispatch(VkCommandBuffer commandBuffer, uint32_t groupCountX,
                                         uint32_t groupCountY, uint32_t groupCountZ) {
    if (auto fn = GetDeviceProc<PFN_vkCmdDispatch>("vkCmdDispatch")) {
        fn(commandBuffer, groupCountX, groupCountY, groupCountZ);
    }
}

VKAPI_ATTR void VKAPI_CALL vkCmdPipelineBarrier(
    VkCommandBuffer commandBuffer, VkPipelineStageFlags srcStageMask,
    VkPipelineStageFlags dstStageMask, VkDependencyFlags dependencyFlags,
    uint32_t memoryBarrierCount, const VkMemoryBarrier* pMemoryBarriers,
    uint32_t bufferMemoryBarrierCount, const VkBufferMemoryBarrier* pBufferMemoryBarriers,
    uint32_t imageMemoryBarrierCount, const VkImageMemoryBarrier* pImageMemoryBarriers) {
    auto fn = GetDeviceProc<PFN_vkCmdPipelineBarrier>("vkCmdPipelineBarrier");
    if (fn == nullptr) {
        return;
    }
    const State* s = ActiveStateForDevice();
    Fsr4ContextBundle* b = s != nullptr ? s->active_dispatch_bundle : nullptr;
    if (b != nullptr && imageMemoryBarrierCount > 0 && pImageMemoryBarriers != nullptr) {
        auto aspect_for_image = [&](VkImage img, VkImageAspectFlags cur) -> VkImageAspectFlags {
            if (img == VK_NULL_HANDLE) {
                return cur;
            }
            for (uint32_t slot = 0; slot < kExtSlotCount; ++slot) {
                if (b->ext_images[slot] == img) {
                    return b->ext_aspects[slot];
                }
            }
            return cur;
        };
        bool needs_rewrite = false;
        for (uint32_t i = 0; i < imageMemoryBarrierCount; ++i) {
            const VkImageAspectFlags cur = pImageMemoryBarriers[i].subresourceRange.aspectMask;
            if (aspect_for_image(pImageMemoryBarriers[i].image, cur) != cur) {
                needs_rewrite = true;
                break;
            }
        }
        if (needs_rewrite) {
            std::vector<VkImageMemoryBarrier> fixed(
                pImageMemoryBarriers, pImageMemoryBarriers + imageMemoryBarrierCount);
            for (VkImageMemoryBarrier& bar : fixed) {
                bar.subresourceRange.aspectMask =
                    aspect_for_image(bar.image, bar.subresourceRange.aspectMask);
            }
            fn(commandBuffer, srcStageMask, dstStageMask, dependencyFlags, memoryBarrierCount,
               pMemoryBarriers, bufferMemoryBarrierCount, pBufferMemoryBarriers,
               imageMemoryBarrierCount, fixed.data());
            return;
        }
    }
    fn(commandBuffer, srcStageMask, dstStageMask, dependencyFlags, memoryBarrierCount,
       pMemoryBarriers, bufferMemoryBarrierCount, pBufferMemoryBarriers,
       imageMemoryBarrierCount, pImageMemoryBarriers);
}

VKAPI_ATTR void VKAPI_CALL vkCmdClearColorImage(
    VkCommandBuffer commandBuffer, VkImage image, VkImageLayout imageLayout,
    const VkClearColorValue* pColor, uint32_t rangeCount, const VkImageSubresourceRange* pRanges) {
    if (auto fn = GetDeviceProc<PFN_vkCmdClearColorImage>("vkCmdClearColorImage")) {
        fn(commandBuffer, image, imageLayout, pColor, rangeCount, pRanges);
    }
}

VKAPI_ATTR void VKAPI_CALL vkCmdCopyBuffer(VkCommandBuffer commandBuffer, VkBuffer srcBuffer,
                                           VkBuffer dstBuffer, uint32_t regionCount,
                                           const VkBufferCopy* pRegions) {
    if (auto fn = GetDeviceProc<PFN_vkCmdCopyBuffer>("vkCmdCopyBuffer")) {
        fn(commandBuffer, srcBuffer, dstBuffer, regionCount, pRegions);
    }
}

VKAPI_ATTR void VKAPI_CALL vkCmdFillBuffer(VkCommandBuffer commandBuffer, VkBuffer dstBuffer,
                                           VkDeviceSize dstOffset, VkDeviceSize size,
                                           uint32_t data) {
    if (auto fn = GetDeviceProc<PFN_vkCmdFillBuffer>("vkCmdFillBuffer")) {
        fn(commandBuffer, dstBuffer, dstOffset, size, data);
    }
}

VKAPI_ATTR void VKAPI_CALL vkCmdResetQueryPool(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                                               uint32_t firstQuery, uint32_t queryCount) {
    if (auto fn = GetDeviceProc<PFN_vkCmdResetQueryPool>("vkCmdResetQueryPool")) {
        fn(commandBuffer, queryPool, firstQuery, queryCount);
    }
}

VKAPI_ATTR void VKAPI_CALL vkCmdWriteTimestamp(VkCommandBuffer commandBuffer,
                                               VkPipelineStageFlagBits pipelineStage,
                                               VkQueryPool queryPool, uint32_t query) {
    if (auto fn = GetDeviceProc<PFN_vkCmdWriteTimestamp>("vkCmdWriteTimestamp")) {
        fn(commandBuffer, pipelineStage, queryPool, query);
    }
}

} // extern "C"
