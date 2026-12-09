// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "capture/renderdoc_capture.h"

#include <cstdint>
#include <mutex>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define BINE_RDOC_CC __cdecl
#else
#include <dlfcn.h>
#define BINE_RDOC_CC
#endif

namespace BineCore::Capture::RenderDoc {

namespace {

// Subset of RenderDoc in-application C ABI v1.1.2 (MIT specification layout).
constexpr int kRenderDocVersion_1_1_2 = 10102;

#ifdef _WIN32
#define BINE_VULKAN_DEVICE_POINTER_FROM_VKINSTANCE(inst) \
    ((inst) ? *reinterpret_cast<void**>(inst) : nullptr)
#else
#define BINE_VULKAN_DEVICE_POINTER_FROM_VKINSTANCE(inst) \
    ((inst) ? *reinterpret_cast<void**>(inst) : nullptr)
#endif

struct RenderDocApi112 {
    void(BINE_RDOC_CC* GetAPIVersion)(int* major, int* minor, int* patch);
    void(BINE_RDOC_CC* SetCaptureOptionU32)(int opt, uint32_t val);
    void(BINE_RDOC_CC* SetCaptureOptionF32)(int opt, float val);
    uint32_t(BINE_RDOC_CC* GetCaptureOptionU32)(int opt);
    float(BINE_RDOC_CC* GetCaptureOptionF32)(int opt);
    void(BINE_RDOC_CC* SetFocusToggleKeys)(void* keys, int num);
    void(BINE_RDOC_CC* SetCaptureKeys)(void* keys, int num);
    uint32_t(BINE_RDOC_CC* GetOverlayBits)();
    void(BINE_RDOC_CC* MaskOverlayBits)(uint32_t and_mask, uint32_t or_mask);
    void(BINE_RDOC_CC* RemoveHooks)();
    void(BINE_RDOC_CC* UnloadCrashHandler)();
    void(BINE_RDOC_CC* SetCaptureFilePathTemplate)(const char* pathtemplate);
    const char*(BINE_RDOC_CC* GetCaptureFilePathTemplate)();
    uint32_t(BINE_RDOC_CC* GetNumCaptures)();
    uint32_t(BINE_RDOC_CC* GetCapture)(uint32_t idx, char* filename, uint32_t* pathlength,
                                       uint64_t* timestamp);
    void(BINE_RDOC_CC* TriggerCapture)();
    uint32_t(BINE_RDOC_CC* IsTargetControlConnected)();
    uint32_t(BINE_RDOC_CC* LaunchReplayUI)(uint32_t connectTargetControl, const char* cmdline);
    void(BINE_RDOC_CC* SetActiveWindow)(void* device, void* wndHandle);
    void(BINE_RDOC_CC* StartFrameCapture)(void* device, void* wndHandle);
    uint32_t(BINE_RDOC_CC* IsFrameCapturing)();
    uint32_t(BINE_RDOC_CC* EndFrameCapture)(void* device, void* wndHandle);
    void(BINE_RDOC_CC* TriggerMultiFrameCapture)(uint32_t numFrames);
    void(BINE_RDOC_CC* SetCaptureFileComments)(const char* filePath, const char* comments);
    uint32_t(BINE_RDOC_CC* DiscardFrameCapture)(void* device, void* wndHandle);
    void(BINE_RDOC_CC* ShowReplayUI)();
    void(BINE_RDOC_CC* SetCaptureTitle)(const char* title);
};

using PfnRenderDocGetApi = int(BINE_RDOC_CC*)(int version, void** outAPIPointers);

const RenderDocApi112* ResolveApi() noexcept {
    static std::mutex init_mutex;
    static const RenderDocApi112* cached_api = nullptr;
    static bool attempted = false;

    std::scoped_lock lock{init_mutex};
    if (attempted) {
        return cached_api;
    }
    attempted = true;

    PfnRenderDocGetApi get_api = nullptr;
#ifdef _WIN32
    if (HMODULE mod = GetModuleHandleA("renderdoc.dll")) {
        get_api = reinterpret_cast<PfnRenderDocGetApi>(GetProcAddress(mod, "RENDERDOC_GetAPI"));
    }
#elif defined(__linux__)
    if (void* mod = dlopen("librenderdoc.so", RTLD_NOW | RTLD_NOLOAD)) {
        get_api = reinterpret_cast<PfnRenderDocGetApi>(dlsym(mod, "RENDERDOC_GetAPI"));
    }
#endif
    if (get_api != nullptr) {
        void* raw = nullptr;
        if (get_api(kRenderDocVersion_1_1_2, &raw) == 1 && raw != nullptr) {
            cached_api = static_cast<const RenderDocApi112*>(raw);
        }
    }
    return cached_api;
}

} // namespace

bool IsAvailable() noexcept {
    return ResolveApi() != nullptr;
}

void TriggerCapture() noexcept {
    if (const auto* api = ResolveApi(); api && api->TriggerCapture) {
        api->TriggerCapture();
    }
}

bool StartFrameCapture(VkInstance vk_instance, void* native_window) noexcept {
    const auto* api = ResolveApi();
    if (!api || !api->StartFrameCapture) {
        return false;
    }
    api->StartFrameCapture(BINE_VULKAN_DEVICE_POINTER_FROM_VKINSTANCE(vk_instance), native_window);
    return true;
}

bool EndFrameCapture(VkInstance vk_instance, void* native_window) noexcept {
    const auto* api = ResolveApi();
    if (!api || !api->EndFrameCapture) {
        return false;
    }
    return api->EndFrameCapture(BINE_VULKAN_DEVICE_POINTER_FROM_VKINSTANCE(vk_instance),
                                native_window) != 0u;
}

bool IsCapturing() noexcept {
    const auto* api = ResolveApi();
    return api && api->IsFrameCapturing && api->IsFrameCapturing() != 0u;
}

void SetCaptureFilePathTemplate(const char* path_template) noexcept {
    if (!path_template) {
        return;
    }
    if (const auto* api = ResolveApi(); api && api->SetCaptureFilePathTemplate) {
        api->SetCaptureFilePathTemplate(path_template);
    }
}

void SetCaptureTitle(const char* title) noexcept {
    if (!title) {
        return;
    }
    if (const auto* api = ResolveApi(); api && api->SetCaptureTitle) {
        api->SetCaptureTitle(title);
    }
}

} // namespace BineCore::Capture::RenderDoc
