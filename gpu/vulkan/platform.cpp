// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "vulkan/platform.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include <fmt/ranges.h>

namespace BineCore::Vulkan {

namespace {

constexpr const char* ValidationLayer = "VK_LAYER_KHRONOS_validation";

// Self-contained ABI-exact KHR surface creation descriptors resolved dynamically via
// `vkGetInstanceProcAddr` so `libbine_core.so` has zero link-time X11/Wayland library dependencies.
#ifndef _WIN32
constexpr VkStructureType kStypeXlibSurfaceCreateInfoKHR = static_cast<VkStructureType>(1000004000);
constexpr VkStructureType kStypeWaylandSurfaceCreateInfoKHR =
    static_cast<VkStructureType>(1000006000);

struct RawXlibSurfaceCreateInfoKHR {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    void* dpy;
    unsigned long window;
};

struct RawWaylandSurfaceCreateInfoKHR {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    void* display;
    void* surface;
};

using PFN_RawCreateXlibSurfaceKHR = VkResult(VKAPI_PTR*)(
    VkInstance instance, const RawXlibSurfaceCreateInfoKHR* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkSurfaceKHR* pSurface);
using PFN_RawCreateWaylandSurfaceKHR = VkResult(VKAPI_PTR*)(
    VkInstance instance, const RawWaylandSurfaceCreateInfoKHR* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkSurfaceKHR* pSurface);

#ifdef __APPLE__
// VK_EXT_metal_surface: MoltenVK draws to the window's CAMetalLayer.
constexpr VkStructureType kStypeMetalSurfaceCreateInfoEXT =
    static_cast<VkStructureType>(1000217000);

struct RawMetalSurfaceCreateInfoEXT {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    const void* pLayer;
};

using PFN_RawCreateMetalSurfaceEXT = VkResult(VKAPI_PTR*)(
    VkInstance instance, const RawMetalSurfaceCreateInfoEXT* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkSurfaceKHR* pSurface);
#endif
#else
constexpr VkStructureType kStypeWin32SurfaceCreateInfoKHR =
    static_cast<VkStructureType>(1000009000);

struct RawWin32SurfaceCreateInfoKHR {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    void* hinstance;
    void* hwnd;
};

using PFN_RawCreateWin32SurfaceKHR = VkResult(VKAPI_PTR*)(
    VkInstance instance, const RawWin32SurfaceCreateInfoKHR* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkSurfaceKHR* pSurface);
#endif

VKAPI_ATTR VkBool32 VKAPI_CALL OnDebugMessage(vk::DebugUtilsMessageSeverityFlagBitsEXT severity,
                                              vk::DebugUtilsMessageTypeFlagsEXT,
                                              const vk::DebugUtilsMessengerCallbackDataEXT* data,
                                              void* user_data) {
    using Severity = vk::DebugUtilsMessageSeverityFlagBitsEXT;
    const char* msg_id = (data && data->pMessageIdName) ? data->pMessageIdName : "<null>";
    const char* msg = (data && data->pMessage) ? data->pMessage : "<null>";

    if (const auto* sink = static_cast<const BineLogSink*>(user_data);
        sink != nullptr && sink->write != nullptr) {
        const u32 bine_lvl =
            severity == Severity::eError ? BINE_LOG_ERROR
            : (severity == Severity::eInfo || severity == Severity::eVerbose) ? BINE_LOG_DEBUG
                                                                              : BINE_LOG_INFO;
        if (sink->should_log == nullptr || sink->should_log(sink->user_data, bine_lvl) != 0) {
            const std::string formatted = fmt::format("{}: {}", msg_id, msg);
            sink->write(sink->user_data, bine_lvl, "Render.Vulkan", __FILE__, __LINE__,
                        formatted.c_str());
        }
        return VK_FALSE;
    }

    const auto level = severity == Severity::eError ? Common::Log::Level::err
                       : (severity == Severity::eInfo || severity == Severity::eVerbose)
                           ? Common::Log::Level::debug
                           : Common::Log::Level::info;
    LOG_GENERIC(Common::Log::Class::Render_Vulkan, level, "{}: {}", msg_id, msg);
    return VK_FALSE;
}

bool Has(const auto& available, const char* name, auto member) {
    return std::ranges::any_of(available,
                               [&](const auto& p) { return std::strcmp(name, p.*member) == 0; });
}

std::vector<const char*> Layers(bool validation) {
    const auto [result, available] = vk::enumerateInstanceLayerProperties();
    if (result != vk::Result::eSuccess) {
        LOG_ERROR(Render_Vulkan, "Failed to query layer properties: {}", vk::to_string(result));
        return {};
    }
    std::vector<const char*> layers;
    if (!validation) {
        return layers;
    }
    if (Has(available, ValidationLayer, &vk::LayerProperties::layerName)) {
        layers.push_back(ValidationLayer);
    } else {
        LOG_ERROR(Render_Vulkan, "Requested layer {} is not available", ValidationLayer);
    }
    return layers;
}

std::vector<const char*> Extensions(u32 window_type, bool hdr_allowed,
                                    const std::vector<const char*>& layers) {
    const auto [result, available] = vk::enumerateInstanceExtensionProperties();
    if (result != vk::Result::eSuccess) {
        LOG_ERROR(Render_Vulkan, "Failed to query extension properties: {}",
                  vk::to_string(result));
        return {};
    }
    std::vector<const char*> extensions;
#ifdef _WIN32
    if (window_type == BINE_VK_WINDOW_WINDOWS) {
        extensions.push_back("VK_KHR_win32_surface");
    }
#else
    if (window_type == BINE_VK_WINDOW_X11) {
        extensions.push_back("VK_KHR_xlib_surface");
    } else if (window_type == BINE_VK_WINDOW_WAYLAND) {
        extensions.push_back("VK_KHR_wayland_surface");
    }
#ifdef __APPLE__
    if (window_type == BINE_VK_WINDOW_METAL) {
        extensions.push_back("VK_EXT_metal_surface");
    }
    // MoltenVK is a portability driver: the loader lists it only for instances that ask.
    extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
#endif
#endif
    extensions.push_back(VK_KHR_SURFACE_EXTENSION_NAME);
    if (hdr_allowed) {
        extensions.push_back(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);
    }
    extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    std::erase_if(extensions, [&](const char* name) {
        const bool present = Has(available, name, &vk::ExtensionProperties::extensionName);
        if (!present) {
            LOG_INFO(Render_Vulkan, "Candidate instance extension {} is not available", name);
        }
        return !present;
    });
    bool layer_settings = false;
    for (const char* layer : layers) {
        const auto [layer_result, layer_extensions] =
            vk::enumerateInstanceExtensionProperties(std::string(layer));
        (void)layer_result;
        if (Has(layer_extensions, VK_EXT_LAYER_SETTINGS_EXTENSION_NAME,
                &vk::ExtensionProperties::extensionName)) {
            layer_settings = true;
        } else {
            LOG_ERROR(Render_Vulkan, "Settings for layer {} not available.", layer);
        }
    }
    if (layer_settings) {
        extensions.push_back(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
    }
    return extensions;
}

} // namespace

vk::UniqueInstance CreateInstance(const BineVkInstanceConfig& config,
                                  PFN_vkGetInstanceProcAddr* out_get_instance_proc_addr) {
    LOG_INFO(Render_Vulkan, "Creating vulkan instance");
    if (config.on_pre_instance_create != nullptr) {
        config.on_pre_instance_create(config.user_data);
    }

    const bool anti_lag_on = config.anti_lag == BINE_VK_TRISTATE_ON ||
                             (config.anti_lag == BINE_VK_TRISTATE_AUTO &&
                              bine_env_on(config.env_ops, "BB_ANTI_LAG") != 0);
    if (anti_lag_on) {
#ifndef _WIN32
        setenv("ENABLE_LAYER_MESA_ANTI_LAG", "1", 0);
        const char* bundled = config.bundled_vk_layer_path != nullptr
                                  ? config.bundled_vk_layer_path
                                  : bine_env_get(config.env_ops, "BB_BUNDLED_VK_LAYER_PATH");
        if (bundled != nullptr && *bundled != '\0') {
            const char* added = std::getenv("VK_ADD_IMPLICIT_LAYER_PATH");
            const std::string path =
                (added && *added) ? (std::string{bundled} + ":" + added) : std::string{bundled};
            setenv("VK_ADD_IMPLICIT_LAYER_PATH", path.c_str(), 1);
        }
#endif
    }

#ifdef _WIN32
    static vk::detail::DynamicLoader loader;
#elif defined(__APPLE__)
    // macOS: the loader the executable links (libvulkan.1.dylib), which finds MoltenVK.
    static vk::detail::DynamicLoader loader{"libvulkan.1.dylib"};
#else
    static vk::detail::DynamicLoader loader{"libvulkan.so.1"};
#endif
    const auto gipa = loader.getProcAddress<PFN_vkGetInstanceProcAddr>("vkGetInstanceProcAddr");
    BINE_VK_ASSERT_MSG(gipa != nullptr, "Failed to resolve vkGetInstanceProcAddr");
    if (out_get_instance_proc_addr != nullptr) {
        *out_get_instance_proc_addr = gipa;
    }
    VULKAN_HPP_DEFAULT_DISPATCHER.init(gipa);

    const u32 target_version =
        config.target_api_version != 0u ? config.target_api_version : TargetVulkanApiVersion;
    u32 version = VK_API_VERSION_1_0;
    if (VULKAN_HPP_DEFAULT_DISPATCHER.vkEnumerateInstanceVersion) {
        version = Check<"query the Vulkan version">(vk::enumerateInstanceVersion(),
                                                    config.on_device_lost, config.user_data);
    }
    BINE_VK_ASSERT_MSG(
        version >= target_version,
        "Vulkan {}.{} is required, but only {}.{} is supported by instance!",
        VK_VERSION_MAJOR(target_version), VK_VERSION_MINOR(target_version),
        VK_VERSION_MAJOR(version), VK_VERSION_MINOR(version));

    const auto layers = Layers(config.enable_validation != 0u);
    auto extensions = Extensions(config.window_system_type, config.hdr_allowed != 0u, layers);
    if (config.query_extra_instance_extensions != nullptr) {
        std::array<const char*, 64> extra{};
        const u32 count =
            config.query_extra_instance_extensions(config.user_data, extra.data(), extra.size());
        const u32 clamped = std::min<u32>(count, static_cast<u32>(extra.size()));
        for (u32 i = 0; i < clamped; ++i) {
            if (extra[i] != nullptr &&
                std::ranges::none_of(extensions, [&](const char* e) {
                    return std::strcmp(e, extra[i]) == 0;
                })) {
                extensions.push_back(extra[i]);
            }
        }
    }
    LOG_INFO(Render_Vulkan, "Enabled instance extensions: {}", fmt::join(extensions, ", "));
    LOG_INFO(Render_Vulkan, "Enabled instance layers: {}", fmt::join(layers, ", "));

    const vk::Bool32 core = config.validation_core != 0u ? VK_TRUE : VK_FALSE;
    const vk::Bool32 sync = config.validation_sync != 0u ? VK_TRUE : VK_FALSE;
    const auto setting = [](const char* layer, const char* name, const auto* value) {
        return vk::LayerSettingEXT{
            .pLayerName = layer,
            .pSettingName = name,
            .type = std::is_same_v<std::remove_cvref_t<decltype(*value)>, const char*>
                        ? vk::LayerSettingTypeEXT::eString
                        : vk::LayerSettingTypeEXT::eBool32,
            .valueCount = 1,
            .pValues = value,
        };
    };
    const std::array settings = {
        setting(ValidationLayer, "validate_core", &core),
        setting(ValidationLayer, "validate_sync", &sync),
        setting(ValidationLayer, "syncval_submit_time_validation", &sync),
    };
    const vk::ApplicationInfo app{
        .pApplicationName = config.app_name != nullptr ? config.app_name : "bine",
        .applicationVersion = VK_MAKE_VERSION(1, 0, 0),
        .pEngineName = config.engine_name != nullptr ? config.engine_name : "bine",
        .engineVersion = VK_MAKE_VERSION(1, 0, 0),
        .apiVersion = version,
    };
    const vk::StructureChain<vk::InstanceCreateInfo, vk::LayerSettingsCreateInfoEXT> create_info = {
        vk::InstanceCreateInfo{
#ifdef __APPLE__
            .flags = vk::InstanceCreateFlagBits::eEnumeratePortabilityKHR,
#endif
            .pApplicationInfo = &app,
            .enabledLayerCount = u32(layers.size()),
            .ppEnabledLayerNames = layers.data(),
            .enabledExtensionCount = u32(extensions.size()),
            .ppEnabledExtensionNames = extensions.data(),
        },
        vk::LayerSettingsCreateInfoEXT{
            .settingCount = u32(settings.size()),
            .pSettings = settings.data(),
        },
    };
    auto instance = Check<"create the Vulkan instance">(
        vk::createInstanceUnique(create_info.get()), config.on_device_lost, config.user_data);
    VULKAN_HPP_DEFAULT_DISPATCHER.init(*instance);
    return instance;
}

vk::SurfaceKHR CreateSurface(vk::Instance instance, const BineVkWindowSurfaceDesc& surface_desc) {
    VkSurfaceKHR raw_surface = VK_NULL_HANDLE;
    VkResult raw_res = VK_ERROR_INITIALIZATION_FAILED;
    const auto gipa = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr;
    BINE_VK_ASSERT_MSG(gipa != nullptr, "vkGetInstanceProcAddr not initialized");

#ifdef _WIN32
    if (surface_desc.window_system_type == BINE_VK_WINDOW_WINDOWS) {
        const auto fn = reinterpret_cast<PFN_RawCreateWin32SurfaceKHR>(
            gipa(static_cast<VkInstance>(instance), "vkCreateWin32SurfaceKHR"));
        BINE_VK_ASSERT_MSG(fn != nullptr,
                           "vkCreateWin32SurfaceKHR did not load for this instance");
        const RawWin32SurfaceCreateInfoKHR ci{
            .sType = kStypeWin32SurfaceCreateInfoKHR,
            .pNext = nullptr,
            .flags = 0u,
            .hinstance = surface_desc.display_connection,
            .hwnd = surface_desc.render_surface,
        };
        raw_res = fn(static_cast<VkInstance>(instance), &ci, nullptr, &raw_surface);
    }
#else
    if (surface_desc.window_system_type == BINE_VK_WINDOW_X11) {
        const auto fn = reinterpret_cast<PFN_RawCreateXlibSurfaceKHR>(
            gipa(static_cast<VkInstance>(instance), "vkCreateXlibSurfaceKHR"));
        BINE_VK_ASSERT_MSG(fn != nullptr,
                           "vkCreateXlibSurfaceKHR did not load for this instance "
                           "(VK_KHR_xlib_surface absent or two Vulkan loaders in the process?)");
        const RawXlibSurfaceCreateInfoKHR ci{
            .sType = kStypeXlibSurfaceCreateInfoKHR,
            .pNext = nullptr,
            .flags = 0u,
            .dpy = surface_desc.display_connection,
            .window = reinterpret_cast<unsigned long>(surface_desc.render_surface),
        };
        raw_res = fn(static_cast<VkInstance>(instance), &ci, nullptr, &raw_surface);
    } else if (surface_desc.window_system_type == BINE_VK_WINDOW_WAYLAND) {
        const auto fn = reinterpret_cast<PFN_RawCreateWaylandSurfaceKHR>(
            gipa(static_cast<VkInstance>(instance), "vkCreateWaylandSurfaceKHR"));
        BINE_VK_ASSERT_MSG(fn != nullptr,
                           "vkCreateWaylandSurfaceKHR did not load for this instance "
                           "(VK_KHR_wayland_surface absent or two Vulkan loaders in the process?)");
        const RawWaylandSurfaceCreateInfoKHR ci{
            .sType = kStypeWaylandSurfaceCreateInfoKHR,
            .pNext = nullptr,
            .flags = 0u,
            .display = surface_desc.display_connection,
            .surface = surface_desc.render_surface,
        };
        raw_res = fn(static_cast<VkInstance>(instance), &ci, nullptr, &raw_surface);
    }
#ifdef __APPLE__
    if (surface_desc.window_system_type == BINE_VK_WINDOW_METAL) {
        const auto fn = reinterpret_cast<PFN_RawCreateMetalSurfaceEXT>(
            gipa(static_cast<VkInstance>(instance), "vkCreateMetalSurfaceEXT"));
        BINE_VK_ASSERT_MSG(fn != nullptr,
                           "vkCreateMetalSurfaceEXT did not load for this instance");
        const RawMetalSurfaceCreateInfoEXT ci{
            .sType = kStypeMetalSurfaceCreateInfoEXT,
            .pNext = nullptr,
            .flags = 0u,
            .pLayer = surface_desc.render_surface,
        };
        raw_res = fn(static_cast<VkInstance>(instance), &ci, nullptr, &raw_surface);
    }
#endif
#endif

    const vk::Result result = static_cast<vk::Result>(raw_res);
    BINE_VK_ASSERT_MSG(result == vk::Result::eSuccess && raw_surface != VK_NULL_HANDLE,
                       "no window surface ({})", vk::to_string(result));
    return vk::SurfaceKHR{raw_surface};
}

vk::UniqueDebugUtilsMessengerEXT CreateDebugCallback(vk::Instance instance,
                                                     const BineLogSink* log_sink) {
    using Severity = vk::DebugUtilsMessageSeverityFlagBitsEXT;
    using Type = vk::DebugUtilsMessageTypeFlagBitsEXT;
    return Check<"create the debug messenger">(instance.createDebugUtilsMessengerEXTUnique({
        .messageSeverity =
            Severity::eInfo | Severity::eError | Severity::eWarning | Severity::eVerbose,
        .messageType = Type::eGeneral | Type::eValidation | Type::ePerformance,
        .pfnUserCallback = OnDebugMessage,
        .pUserData = const_cast<BineLogSink*>(log_sink),
    }));
}

vk::Result SetObjectNameRaw(vk::Device device, vk::ObjectType object_type, u64 object_handle,
                            const char* name) {
    if (!VULKAN_HPP_DEFAULT_DISPATCHER.vkSetDebugUtilsObjectNameEXT) {
        return vk::Result::eSuccess;
    }
    return device.setDebugUtilsObjectNameEXT({
        .objectType = object_type,
        .objectHandle = object_handle,
        .pObjectName = name != nullptr ? name : "",
    });
}

} // namespace BineCore::Vulkan
