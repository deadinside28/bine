// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine vulkan: platform-neutral Vulkan instance creation, window surface creation (X11, Wayland,
// Win32), debug messenger setup, object debug naming, and checked VkResult helpers.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include <fmt/format.h>

#include "bine/base.h"
#include "bine/gpu_vulkan_abi.h"
#include "common/logging/log.h"
#include "common/string_literal.h"
#include "common/types.h"
#include "vulkan/vk_assert.h"
#include "vulkan/vk_common.h"

namespace BineCore::Vulkan {

constexpr u32 TargetVulkanApiVersion = VK_API_VERSION_1_3;

vk::UniqueInstance CreateInstance(const BineVkInstanceConfig& config,
                                  PFN_vkGetInstanceProcAddr* out_get_instance_proc_addr = nullptr);
vk::SurfaceKHR CreateSurface(vk::Instance instance, const BineVkWindowSurfaceDesc& surface_desc);
vk::UniqueDebugUtilsMessengerEXT CreateDebugCallback(vk::Instance instance,
                                                     const BineLogSink* log_sink = nullptr);

vk::Result SetObjectNameRaw(vk::Device device, vk::ObjectType object_type, u64 object_handle,
                            const char* name);

template <typename T>
concept VulkanHandleType = vk::isVulkanHandleType<T>::value;

template <VulkanHandleType Handle>
void SetObjectName(vk::Device device, const Handle& handle, std::string_view name) {
    const std::string terminated{name};
    const auto native = static_cast<typename Handle::NativeType>(handle);
    u64 raw_handle = 0;
    if constexpr (std::is_pointer_v<decltype(native)>) {
        raw_handle = static_cast<u64>(reinterpret_cast<std::uintptr_t>(native));
    } else {
        raw_handle = static_cast<u64>(native);
    }
    const vk::Result result =
        SetObjectNameRaw(device, Handle::objectType, raw_handle, terminated.c_str());
    if (result != vk::Result::eSuccess) {
        LOG_DEBUG(Render_Vulkan, "Could not set object debug name: {}", vk::to_string(result));
    }
}

template <VulkanHandleType Handle, typename... Args>
void SetObjectName(vk::Device device, const Handle& handle, const char* format,
                   const Args&... args) {
    SetObjectName(device, handle,
                  std::string_view{fmt::vformat(format, fmt::make_format_args(args...))});
}

template <StringLiteral what = "">
void Check(vk::Result result, BineVkDeviceLostFn on_device_lost = nullptr,
           void* user_data = nullptr) {
    if (result == vk::Result::eErrorDeviceLost && on_device_lost != nullptr) {
        on_device_lost(user_data, what.len <= 1 ? "a Vulkan call" : what.value);
    }
    if constexpr (what.len <= 1) {
        BINE_VK_ASSERT_MSG(result == vk::Result::eSuccess, "vk::Result={}", vk::to_string(result));
    } else {
        BINE_VK_ASSERT_MSG(result == vk::Result::eSuccess, "Failed to {}: vk::Result={}",
                           what.value, vk::to_string(result));
    }
}

template <StringLiteral what = "", typename T>
T Check(vk::ResultValue<T> result, BineVkDeviceLostFn on_device_lost = nullptr,
        void* user_data = nullptr) {
    Check<what>(result.result, on_device_lost, user_data);
    return std::move(result.value);
}

} // namespace BineCore::Vulkan
