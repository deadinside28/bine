// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "upscale/vk_fsr_amd.h"

#ifdef _WIN32

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <thread>
#include <vector>

#include "shim/bb_env.h"
#include "third_party/ffx-api-2.4/api/include/vk/ffx_api_vk.h"
#include "third_party/ffx-api-2.4/framegeneration/include/ffx_framegeneration.h"
#include "third_party/ffx-api-2.4/upscalers/include/ffx_upscale.h"

namespace BineCore::Upscale {

namespace {

constexpr wchar_t LoaderName[] = L"amd_fidelityfx_loader_vk.dll";
constexpr wchar_t UpscalerName[] = L"amd_fidelityfx_upscaler_vk.dll";
constexpr size_t FramesInFlight = 3;

const char* Fsr4ModelNameById(int model) noexcept {
    switch (model) {
    case 1:
        return "fp8";
    case 2:
        return "int8";
    case 3:
        return "int8_rdna2";
    case 4:
        return "int8_lite";
    case 5:
        return "lite_exact";
    case 6:
        return "lite_lossy";
    default:
        return "auto";
    }
}

std::filesystem::path ExecutableDirectory() {
    std::wstring path(MAX_PATH, L'\0');
    const DWORD length = GetModuleFileNameW(nullptr, path.data(), DWORD(path.size()));
    path.resize(length);
    return std::filesystem::path{path}.parent_path();
}

std::filesystem::path FindDirectory() {
    std::vector<std::filesystem::path> dirs;
    if (const char* dir = bb_env("BB_FFX_DIR"); dir && dir[0]) dirs.emplace_back(dir);
    if (const char* user = bb_env("BB_GPU_USER_DIR"); user && user[0]) {
        dirs.push_back(std::filesystem::path{user} / "fsr");
    }
    dirs.push_back(ExecutableDirectory());
    for (const auto& dir : dirs) {
        std::error_code error;
        if (std::filesystem::is_regular_file(dir / LoaderName, error)) return dir;
    }
    return {};
}

void Message(uint32_t type, const wchar_t* message) {
    std::string text;
    for (; message && *message; ++message) {
        text += *message < 128 ? char(*message) : '?';
    }
    std::printf("Upscaler: AMD FSR %s: %s\n",
                type == FFX_API_MESSAGE_TYPE_ERROR ? "error" : "warning", text.c_str());
}

bool IsStencil(vk::Format format) {
    switch (format) {
    case vk::Format::eD32SfloatS8Uint:
    case vk::Format::eD24UnormS8Uint:
    case vk::Format::eD16UnormS8Uint:
        return true;
    default:
        return false;
    }
}

bool IsDepth(vk::Format format) {
    if (IsStencil(format)) {
        return true;
    }
    switch (format) {
    case vk::Format::eD32Sfloat:
    case vk::Format::eD16Unorm:
    case vk::Format::eX8D24UnormPack32:
        return true;
    default:
        return false;
    }
}

constexpr const char* ProviderTypes[] = {
    ".?AVffxProvider_FSR4@@",
    ".?AVffxProvider_FSR4_Int8@@",
    ".?AVffxProvider_FSR4_Int8_Navi2@@",
    ".?AVffxProvider_FSR4Lite_Int8@@",
};
constexpr size_t DeviceCheckSlot = 2;

bool __cdecl CheckYes(void*, void*, void*, void*) {
    return true;
}
bool __cdecl CheckNo(void*, void*, void*, void*) {
    return false;
}

void** DeviceCheck(HMODULE module, const char* type) {
    auto* const base = reinterpret_cast<u8*>(module);
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
    std::vector<std::pair<u8*, size_t>> sections;
    const IMAGE_SECTION_HEADER* section = IMAGE_FIRST_SECTION(nt);
    for (u32 i = 0; i < nt->FileHeader.NumberOfSections; ++i, ++section) {
        sections.emplace_back(base + section->VirtualAddress,
                              std::min<size_t>(section->Misc.VirtualSize, section->SizeOfRawData));
    }
    const size_t length = std::strlen(type) + 1;
    u8* name = nullptr;
    for (const auto& [begin, size] : sections) {
        for (size_t at = 16; !name && at + length <= size; ++at) {
            if (begin[at] == '.' && std::memcmp(begin + at, type, length) == 0) name = begin + at;
        }
    }
    if (!name) return nullptr;
    const u32 descriptor = u32(name - 16 - base);
    for (const auto& [begin, size] : sections) {
        for (size_t at = 12; at + 12 <= size; at += 4) {
            u32 value;
            std::memcpy(&value, begin + at, 4);
            if (value != descriptor) continue;
            u8* const locator = begin + at - 12;
            u32 signature, self;
            std::memcpy(&signature, locator, 4);
            std::memcpy(&self, locator + 20, 4);
            if (signature != 1 || self != u32(locator - base)) continue;
            const u64 pointer = u64(locator);
            for (const auto& [vbegin, vsize] : sections) {
                for (size_t v = 0; v + 8 * (DeviceCheckSlot + 2) <= vsize; v += 8) {
                    u64 entry;
                    std::memcpy(&entry, vbegin + v, 8);
                    if (entry == pointer) {
                        return reinterpret_cast<void**>(vbegin + v + 8) + DeviceCheckSlot;
                    }
                }
            }
        }
    }
    return nullptr;
}

FfxApiResource Resource(const Fsr4Upscaler::Image& image, uint32_t usage, uint32_t state) {
    if (IsDepth(image.format)) {
        usage |= FFX_API_RESOURCE_USAGE_DEPTHTARGET;
    }
    if (IsStencil(image.format)) {
        usage |= FFX_API_RESOURCE_USAGE_STENCILTARGET;
    }
    FfxApiResourceDesc desc{};
    desc.usage = usage;
    desc.flags = FFX_API_RESOURCE_FLAGS_NONE;
    desc.mipCount = 1;
    desc.depth = 1;
    desc.height = image.height;
    desc.width = image.width;
    desc.format = ffxApiGetSurfaceFormatVK(VkFormat(image.format));
    desc.type = FFX_API_RESOURCE_TYPE_TEXTURE2D;
    return FfxApiResource{
        .resource = reinterpret_cast<void*>(VkImage(image.image)),
        .description = desc,
        .state = state,
    };
}

} // namespace

struct FsrAmd::Impl {
    const Vulkan::Instance& instance;
    SyncBridge sync;
    HMODULE module = nullptr;
    PfnFfxCreateContext create = nullptr;
    PfnFfxDestroyContext destroy = nullptr;
    PfnFfxQuery query = nullptr;
    PfnFfxDispatch dispatch = nullptr;
    VkDeviceContext device_context{};
    ffxCreateBackendVKDesc backend{};
    ffxOverrideVersion override_version{};
    bool override_on = false;
    u32 models_mask = 0;
    std::string active_provider;

    struct Check {
        void** slot;
        void* original;
        int provider;
    };
    std::vector<Check> checks;
    std::vector<HMODULE> scanned;

    struct Context {
        ffxContext context = nullptr;
        u32 width = 0, height = 0;
        bool auto_exposure = false;
        int model = 0;
        std::string provider;
        std::string error;
    };
    Context current;
    std::deque<u64> ticks;
    std::unique_ptr<Context> staging;
    std::thread staging_thread;
    std::atomic<bool> staging_done{false};

    Impl(const Vulkan::Instance& instance_, const SyncBridge& sync_)
        : instance{instance_}, sync{sync_} {
        const auto dir = FindDirectory();
        if (dir.empty()) {
            return;
        }
        module = LoadLibraryExW((dir / LoaderName).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!module) {
            return;
        }
        create = reinterpret_cast<PfnFfxCreateContext>(GetProcAddress(module, "ffxCreateContext"));
        destroy = reinterpret_cast<PfnFfxDestroyContext>(GetProcAddress(module, "ffxDestroyContext"));
        query = reinterpret_cast<PfnFfxQuery>(GetProcAddress(module, "ffxQuery"));
        dispatch = reinterpret_cast<PfnFfxDispatch>(GetProcAddress(module, "ffxDispatch"));
        if (!create || !destroy || !query || !dispatch) {
            FreeLibrary(module);
            module = nullptr;
            return;
        }
        device_context.vkDevice = VkDevice(instance.GetDevice());
        device_context.vkPhysicalDevice = VkPhysicalDevice(instance.GetPhysicalDevice());
        device_context.vkDeviceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;
        backend.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK;
        backend.deviceContext = device_context;
        ListVersions(dir);
        FindChecks();
        unsigned models = 0;
        for (const Check& c : checks) {
            if (c.provider != 0 || instance.IsFloat8MatrixSupported()) models |= 2u << c.provider;
        }
        models_mask = models;
    }

    void FindChecks() {
        for (const wchar_t* name : {UpscalerName, L"amdvkffx64.dll"}) {
            const HMODULE m = GetModuleHandleW(name);
            if (!m || std::find(scanned.begin(), scanned.end(), m) != scanned.end()) continue;
            scanned.push_back(m);
            for (int i = 0; i < int(std::size(ProviderTypes)); ++i) {
                if (void** slot = DeviceCheck(m, ProviderTypes[i])) {
                    checks.push_back({slot, *slot, i});
                }
            }
        }
    }

    void ApplyModel(int model) {
        FindChecks();
        for (const Check& c : checks) {
            void* const want = model == 0 ? c.original
                               : c.provider + 1 == model ? reinterpret_cast<void*>(&CheckYes)
                                                         : reinterpret_cast<void*>(&CheckNo);
            if (*c.slot == want) continue;
            DWORD old = 0;
            if (VirtualProtect(c.slot, sizeof(void*), PAGE_READWRITE, &old)) {
                *c.slot = want;
                VirtualProtect(c.slot, sizeof(void*), old, &old);
            }
        }
    }

    ~Impl() {
        if (staging_thread.joinable()) staging_thread.join();
        if (staging && staging->context) destroy(&staging->context, nullptr);
        if (current.context) {
            sync.Finish();
            destroy(&current.context, nullptr);
        }
    }

    void ListVersions(const std::filesystem::path& dir) {
        uint64_t count = 0;
        ffxQueryDescGetVersions versions{};
        versions.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
        versions.createDescType = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
        versions.device = &device_context;
        versions.outputCount = &count;
        if (query(nullptr, &versions.header) != FFX_API_RETURN_OK || count == 0) {
            return;
        }
        std::vector<uint64_t> ids(count);
        std::vector<const char*> names(count);
        versions.versionIds = ids.data();
        versions.versionNames = names.data();
        query(nullptr, &versions.header);
        const char* wanted = bb_env("BB_FFX_VERSION");
        for (uint64_t i = 0; i < count; ++i) {
            const char* name = names[i] ? names[i] : "?";
            if (wanted && wanted[0] && std::strstr(name, wanted) && !override_on) {
                override_version.header.type = FFX_API_DESC_TYPE_OVERRIDE_VERSION;
                override_version.versionId = ids[i];
                override_on = true;
            }
        }
        (void)dir;
    }

    void Create(Context& c) {
        ffxCreateContextDescUpscale up_desc{};
        up_desc.header = {.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE,
                          .pNext = &backend.header};
        up_desc.flags = FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE |
                        (c.auto_exposure ? FFX_UPSCALE_ENABLE_AUTO_EXPOSURE : 0u);
        up_desc.maxRenderSize = {.width = c.width, .height = c.height};
        up_desc.maxUpscaleSize = {.width = c.width, .height = c.height};
        up_desc.fpMessage = Message;
        backend.header.pNext = override_on ? &override_version.header : nullptr;
        if (const auto status = create(&c.context, &up_desc.header, nullptr);
            status != FFX_API_RETURN_OK) {
            c.context = nullptr;
            c.error = "ffxCreateContext failed (" + std::to_string(status) + ")";
            return;
        }
        ffxQueryGetProviderVersion ver_query{};
        ver_query.header.type = FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION;
        if (query(&c.context, &ver_query.header) == FFX_API_RETURN_OK && ver_query.versionName) {
            c.provider = ver_query.versionName;
        }
        if (c.model != 0) {
            c.provider += std::string{" "} + Fsr4ModelNameById(c.model);
        }
    }

    void DestroyCurrent(bool recording) {
        if (!current.context) return;
        if (recording) {
            sync.WaitSubmittedWork();
        } else {
            sync.Finish();
        }
        destroy(&current.context, nullptr);
        current = {};
        ticks.clear();
    }

    void Install(Context&& c) {
        active_provider = c.provider.empty() ? "AMD FSR" : "AMD " + c.provider;
        current = std::move(c);
    }

    [[nodiscard]] int ResolveModel(int requested) const noexcept {
        return (requested > 0 && ((models_mask >> requested) & 1u)) ? requested : 0;
    }

    [[nodiscard]] bool Matches(const Context& c, u32 w, u32 h, bool ae, int req_model) const {
        return c.width == w && c.height == h && c.auto_exposure == ae &&
               c.model == ResolveModel(req_model);
    }

    bool Prepare(u32 w, u32 h, bool ae, int req_model) {
        if (!module || (current.context && Matches(current, w, h, ae, req_model))) return true;
        if (staging_thread.joinable()) {
            if (!staging_done.load(std::memory_order_acquire)) return false;
            staging_thread.join();
            if (Matches(*staging, w, h, ae, req_model)) {
                if (!staging->context) {
                    current.error = staging->error;
                    staging.reset();
                    return true;
                }
                DestroyCurrent(false);
                Install(std::move(*staging));
                staging.reset();
                return true;
            }
            if (staging->context) destroy(&staging->context, nullptr);
            staging.reset();
        }
        staging = std::make_unique<Context>();
        staging->width = w;
        staging->height = h;
        staging->auto_exposure = ae;
        staging->model = ResolveModel(req_model);
        ApplyModel(staging->model);
        staging_done.store(false, std::memory_order_relaxed);
        staging_thread = std::thread([this] {
            Create(*staging);
            staging_done.store(true, std::memory_order_release);
        });
        return false;
    }

    bool Record(const Fsr4Upscaler::Frame& f, std::string& problem, bool& fatal) {
        if (!module) {
            problem = "AMD's FSR DLLs are not installed";
            fatal = true;
            return false;
        }
        const u32 ow = f.output.width, oh = f.output.height;
        if (!current.context || !Matches(current, ow, oh, f.auto_exposure, f.fsr4_model)) {
            DestroyCurrent(true);
            Context c;
            c.width = ow;
            c.height = oh;
            c.auto_exposure = f.auto_exposure;
            c.model = ResolveModel(f.fsr4_model);
            ApplyModel(c.model);
            Create(c);
            if (!c.context) {
                problem = c.error;
                fatal = true;
                return false;
            }
            Install(std::move(c));
        }
        while (ticks.size() >= FramesInFlight) {
            sync.Wait(ticks.front());
            ticks.pop_front();
        }
        const uint32_t read_state = FFX_API_RESOURCE_STATE_GENERIC_READ;
        ffxDispatchDescUpscale dispatch_desc{};
        dispatch_desc.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
        dispatch_desc.commandList = reinterpret_cast<void*>(VkCommandBuffer(f.cmdbuf));
        dispatch_desc.output = Resource(f.output, FFX_API_RESOURCE_USAGE_UAV,
                                        FFX_API_RESOURCE_STATE_UNORDERED_ACCESS);
        dispatch_desc.motionVectors =
            Resource(f.motion, FFX_API_RESOURCE_USAGE_READ_ONLY, read_state);
        dispatch_desc.depth = Resource(f.depth, FFX_API_RESOURCE_USAGE_READ_ONLY, read_state);
        dispatch_desc.color = Resource(f.color, FFX_API_RESOURCE_USAGE_READ_ONLY, read_state);
        dispatch_desc.upscaleSize = {ow, oh};
        dispatch_desc.renderSize = {f.render_width, f.render_height};
        dispatch_desc.jitterOffset = {f.jitter[0], f.jitter[1]};
        dispatch_desc.motionVectorScale = {1.0f, f.motion_y_flip ? -1.0f : 1.0f};
        dispatch_desc.enableSharpening = f.sharpen && f.sharpness > 0.0f;
        dispatch_desc.sharpness = f.sharpness;
        dispatch_desc.reset = f.reset;
        dispatch_desc.preExposure = 1.0f;
        dispatch_desc.frameTimeDelta = f.frame_ms;
        dispatch_desc.viewSpaceToMetersFactor = 1.0f;
        dispatch_desc.cameraFovAngleVertical = f.vertical_fov;
        dispatch_desc.cameraFar = f.far_plane;
        dispatch_desc.cameraNear = f.near_plane;
        if (const auto result = dispatch(&current.context, &dispatch_desc.header);
            result != FFX_API_RETURN_OK) {
            problem = "ffxDispatch failed (" + std::to_string(result) + ")";
            return false;
        }
        ticks.push_back(sync.CurrentTick());
        return true;
    }

    void Reset() {
        DestroyCurrent(false);
    }
};

FsrAmd::FsrAmd(const Vulkan::Instance& instance, const SyncBridge& sync)
    : impl{std::make_unique<Impl>(instance, sync)} {}
FsrAmd::~FsrAmd() = default;
bool FsrAmd::Available() const noexcept { return impl->module != nullptr; }
u32 FsrAmd::AvailableModelsMask() const noexcept { return impl->models_mask; }
const char* FsrAmd::ProviderName() const noexcept {
    return impl->active_provider.empty() ? nullptr : impl->active_provider.c_str();
}
bool FsrAmd::Prepare(u32 output_width, u32 output_height, bool auto_exposure, int requested_model) {
    return impl->Prepare(output_width, output_height, auto_exposure, requested_model);
}
bool FsrAmd::Record(const Fsr4Upscaler::Frame& frame, std::string& problem, bool& fatal) {
    return impl->Record(frame, problem, fatal);
}
void FsrAmd::Reset() { impl->Reset(); }

namespace {
constexpr wchar_t FrameGenDllName[] = L"amd_fidelityfx_framegeneration_vk.dll";
constexpr const char* FgProviderTypes[] = {
    ".?AVffxProvider_MLFrameGeneration@@",
    ".?AVffxProvider_Fsr3FrameGeneration@@",
};
} // namespace

struct FgAmd::Impl {
    const Vulkan::Instance& instance;
    SyncBridge sync;
    HMODULE module = nullptr;
    PfnFfxCreateContext create = nullptr;
    PfnFfxDestroyContext destroy = nullptr;
    PfnFfxQuery query = nullptr;
    PfnFfxDispatch dispatch = nullptr;
    PfnFfxConfigure configure = nullptr;
    VkDeviceContext device_context{};
    ffxCreateBackendVKDesc backend{};
    ffxCreateContextDescFrameGenerationVersion api_version{};
    ffxOverrideVersion override_version{};
    bool override_on = false;
    u32 debug_flags = 0;
    std::string active_provider;

    ffxContext context = nullptr;
    u32 render_w = 0, render_h = 0, width = 0, height = 0;
    vk::Format format{};
    std::deque<u64> ticks;

    Impl(const Vulkan::Instance& instance_, const SyncBridge& sync_)
        : instance{instance_}, sync{sync_} {
        const auto dir = FindDirectory();
        std::error_code error;
        if (dir.empty() || !std::filesystem::is_regular_file(dir / FrameGenDllName, error)) {
            return;
        }
        module = LoadLibraryExW((dir / LoaderName).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!module) {
            return;
        }
        create = reinterpret_cast<PfnFfxCreateContext>(GetProcAddress(module, "ffxCreateContext"));
        destroy = reinterpret_cast<PfnFfxDestroyContext>(GetProcAddress(module, "ffxDestroyContext"));
        query = reinterpret_cast<PfnFfxQuery>(GetProcAddress(module, "ffxQuery"));
        dispatch = reinterpret_cast<PfnFfxDispatch>(GetProcAddress(module, "ffxDispatch"));
        configure = reinterpret_cast<PfnFfxConfigure>(GetProcAddress(module, "ffxConfigure"));
        if (!create || !destroy || !query || !dispatch || !configure) {
            FreeLibrary(module);
            module = nullptr;
            return;
        }
        device_context.vkDevice = VkDevice(instance.GetDevice());
        device_context.vkPhysicalDevice = VkPhysicalDevice(instance.GetPhysicalDevice());
        device_context.vkDeviceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;
        backend.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK;
        backend.deviceContext = device_context;
        api_version.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION_VERSION;
        api_version.version = FFX_FRAMEGENERATION_VERSION;
        if (bb_env_on("BB_FFX_FG_DEBUG")) {
            debug_flags = FFX_FRAMEGENERATION_FLAG_DRAW_DEBUG_TEAR_LINES |
                          FFX_FRAMEGENERATION_FLAG_DRAW_DEBUG_RESET_INDICATORS;
        }
        ListVersions(dir);
        ForceProvider();
    }

    void ListVersions(const std::filesystem::path& dir) {
        uint64_t count = 0;
        ffxQueryDescGetVersions versions{};
        versions.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
        versions.createDescType = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION;
        versions.device = &device_context;
        versions.outputCount = &count;
        if (query(nullptr, &versions.header) != FFX_API_RETURN_OK || count == 0) {
            return;
        }
        std::vector<uint64_t> ids(count);
        std::vector<const char*> names(count);
        versions.versionIds = ids.data();
        versions.versionNames = names.data();
        query(nullptr, &versions.header);
        const char* wanted = bb_env("BB_FFX_FG_VERSION");
        for (uint64_t i = 0; i < count; ++i) {
            const char* name = names[i] ? names[i] : "?";
            if (wanted && wanted[0] && std::strstr(name, wanted) && !override_on) {
                override_version.header.type = FFX_API_DESC_TYPE_OVERRIDE_VERSION;
                override_version.versionId = ids[i];
                override_on = true;
                std::printf("Frame generation: AMD %s chosen (BB_FFX_FG_VERSION)\n", name);
            }
        }
        (void)dir;
    }

    void ForceProvider() {
        const char* force = bb_env("BB_FFX_FG_ML");
        if (!force || !force[0]) return;
        const bool ml = force[0] != '0';
        for (const wchar_t* name : {FrameGenDllName, L"amdvkffx64.dll"}) {
            const HMODULE m = GetModuleHandleW(name);
            if (!m) continue;
            for (int i = 0; i < int(std::size(FgProviderTypes)); ++i) {
                void** const slot = DeviceCheck(m, FgProviderTypes[i]);
                if (!slot) continue;
                void* const want = (i == 0) == ml ? reinterpret_cast<void*>(&CheckYes)
                                                  : reinterpret_cast<void*>(&CheckNo);
                DWORD old = 0;
                if (VirtualProtect(slot, sizeof(void*), PAGE_READWRITE, &old)) {
                    *slot = want;
                    VirtualProtect(slot, sizeof(void*), old, &old);
                }
                std::printf("Frame generation: %ls %s: device check forced to %s (BB_FFX_FG_ML)\n",
                            name, FgProviderTypes[i], want == &CheckYes ? "yes" : "no");
            }
        }
    }

    ~Impl() { Destroy(); }

    void Destroy() {
        if (!context) return;
        sync.Finish();
        destroy(&context, nullptr);
        context = nullptr;
        ticks.clear();
    }

    bool Ensure(u32 rw, u32 rh, u32 w, u32 h, vk::Format f, bool& created, std::string& problem) {
        created = false;
        if (!module) {
            problem = "AMD's frame generation DLL is not installed";
            return false;
        }
        if (context && render_w == rw && render_h == rh && width == w && height == h && format == f) {
            return true;
        }
        Destroy();
        ffxCreateContextDescFrameGeneration fg_desc{};
        fg_desc.header = {.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION,
                          .pNext = &api_version.header};
        fg_desc.flags = 0;
        fg_desc.displaySize = {.width = w, .height = h};
        fg_desc.maxRenderSize = {.width = rw, .height = rh};
        fg_desc.backBufferFormat = ffxApiGetSurfaceFormatVK(static_cast<VkFormat>(f));
        api_version.header.pNext = &backend.header;
        backend.header.pNext = override_on ? &override_version.header : nullptr;
        if (const auto status = create(&context, &fg_desc.header, nullptr);
            status != FFX_API_RETURN_OK) {
            context = nullptr;
            problem = "AMD's ffxCreateContext failed (" + std::to_string(status) + ")";
            return false;
        }
        active_provider = "AMD";
        ffxQueryGetProviderVersion ver_query{};
        ver_query.header.type = FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION;
        if (query(&context, &ver_query.header) == FFX_API_RETURN_OK && ver_query.versionName) {
            active_provider += std::string{" "} + ver_query.versionName;
        }
        render_w = rw;
        render_h = rh;
        width = w;
        height = h;
        format = f;
        created = true;
        return true;
    }

    bool Record(const Frame& f, std::string& problem) {
        if (!context) {
            problem = "no context";
            return false;
        }
        while (ticks.size() >= FramesInFlight) {
            sync.Wait(ticks.front());
            ticks.pop_front();
        }
        const uint32_t read_state = FFX_API_RESOURCE_STATE_GENERIC_READ;
        const uint32_t fg_flags = FFX_FRAMEGENERATION_FLAG_NO_SWAPCHAIN_CONTEXT_NOTIFY | debug_flags;
        const FfxApiRect2D gen_rect{0, 0, int32_t(width), int32_t(height)};
        void* const cmdbuf = reinterpret_cast<void*>(VkCommandBuffer(f.cmdbuf));

        ffxConfigureDescFrameGeneration cfg{};
        cfg.header = {.type = FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATION};
        cfg.frameID = f.frame_id;
        cfg.generationRect = gen_rect;
        cfg.flags = fg_flags;
        cfg.allowAsyncWorkloads = false;
        cfg.frameGenerationEnabled = true;
        if (f.hudless.image) {
            cfg.HUDLessColor = Resource(f.hudless, FFX_API_RESOURCE_USAGE_READ_ONLY, read_state);
        }
        if (const auto status = configure(&context, &cfg.header); status != FFX_API_RETURN_OK) {
            problem = "ffxConfigure failed (" + std::to_string(status) + ")";
            return false;
        }

        ffxDispatchDescFrameGenerationPrepareV2 prep{};
        prep.header = {.type = FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION_PREPARE_V2};
        prep.motionVectors = Resource(f.motion, FFX_API_RESOURCE_USAGE_READ_ONLY, read_state);
        prep.depth = Resource(f.depth, FFX_API_RESOURCE_USAGE_READ_ONLY, read_state);
        prep.commandList = cmdbuf;
        prep.flags = fg_flags;
        prep.frameID = f.frame_id;
        prep.renderSize = {.width = f.depth.width, .height = f.depth.height};
        prep.motionVectorScale = {1.0f, 1.0f};
        prep.jitterOffset = {f.jitter[0], f.jitter[1]};
        prep.viewSpaceToMetersFactor = 1.0f;
        prep.cameraFovAngleVertical = f.vertical_fov;
        prep.cameraFar = f.far_plane;
        prep.cameraNear = f.near_plane;
        prep.reset = f.reset;
        prep.frameTimeDelta = f.frame_ms;
        std::ranges::copy(f.camera_forward, prep.cameraForward);
        std::ranges::copy(f.camera_right, prep.cameraRight);
        std::ranges::copy(f.camera_up, prep.cameraUp);
        std::ranges::copy(f.camera_position, prep.cameraPosition);
        if (const auto result = dispatch(&context, &prep.header); result != FFX_API_RETURN_OK) {
            problem = "prepare failed (" + std::to_string(result) + ")";
            return false;
        }

        ffxDispatchDescFrameGeneration gen{};
        gen.header.type = FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION;
        gen.frameID = f.frame_id;
        gen.generationRect = gen_rect;
        gen.minMaxLuminance[1] = 1.0f;
        gen.backbufferTransferFunction = FFX_API_BACKBUFFER_TRANSFER_FUNCTION_SRGB;
        gen.reset = f.reset;
        gen.numGeneratedFrames = 1;
        gen.outputs[0] = Resource(f.output, FFX_API_RESOURCE_USAGE_UAV,
                                  FFX_API_RESOURCE_STATE_UNORDERED_ACCESS);
        gen.presentColor = Resource(f.color, FFX_API_RESOURCE_USAGE_READ_ONLY, read_state);
        gen.commandList = cmdbuf;
        if (const auto result = dispatch(&context, &gen.header); result != FFX_API_RETURN_OK) {
            problem = "generation failed (" + std::to_string(result) + ")";
            return false;
        }
        ticks.push_back(sync.CurrentTick());
        return true;
    }
};

FgAmd::FgAmd(const Vulkan::Instance& instance, const SyncBridge& sync)
    : impl{std::make_unique<Impl>(instance, sync)} {}
FgAmd::~FgAmd() = default;
bool FgAmd::Available() const noexcept { return impl->module != nullptr; }
bool FgAmd::Ready() const noexcept { return impl->context != nullptr; }
const char* FgAmd::ProviderName() const noexcept {
    return impl->active_provider.empty() ? nullptr : impl->active_provider.c_str();
}
bool FgAmd::Ensure(u32 render_width, u32 render_height, u32 width, u32 height, vk::Format format,
                   bool& created, std::string& problem) {
    return impl->Ensure(render_width, render_height, width, height, format, created, problem);
}
void FgAmd::Destroy() { impl->Destroy(); }
bool FgAmd::Record(const Frame& frame, std::string& problem) { return impl->Record(frame, problem); }

} // namespace BineCore::Upscale

#else

namespace BineCore::Upscale {

struct FsrAmd::Impl {};

FsrAmd::FsrAmd(const Vulkan::Instance&, const SyncBridge&) {}
FsrAmd::~FsrAmd() = default;
bool FsrAmd::Available() const noexcept { return false; }
u32 FsrAmd::AvailableModelsMask() const noexcept { return 0u; }
const char* FsrAmd::ProviderName() const noexcept { return nullptr; }
bool FsrAmd::Prepare(u32, u32, bool, int) { return true; }
bool FsrAmd::Record(const Fsr4Upscaler::Frame&, std::string& problem, bool& fatal) {
    problem = "AMD's FSR DLLs need Windows";
    fatal = true;
    return false;
}
void FsrAmd::Reset() {}

struct FgAmd::Impl {};

FgAmd::FgAmd(const Vulkan::Instance&, const SyncBridge&) {}
FgAmd::~FgAmd() = default;
bool FgAmd::Available() const noexcept { return false; }
bool FgAmd::Ready() const noexcept { return false; }
const char* FgAmd::ProviderName() const noexcept { return nullptr; }
bool FgAmd::Ensure(u32, u32, u32, u32, vk::Format, bool& created, std::string& problem) {
    created = false;
    problem = "AMD's frame generation DLL needs Windows";
    return false;
}
void FgAmd::Destroy() {}
bool FgAmd::Record(const Frame&, std::string& problem) {
    problem = "AMD's frame generation DLL needs Windows";
    return false;
}

} // namespace BineCore::Upscale

#endif
