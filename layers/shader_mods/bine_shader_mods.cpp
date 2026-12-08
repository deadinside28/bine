// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: a Vulkan layer (VK_LAYER_BINE_shader_mods) under any frontend that hands the
// driver SPIR-V — DXVK (D3D8-11), vkd3d-proton (D3D12), bine's own PS4 path. It neither patches
// the frontend nor touches the game's code: it sees the shader modules the frontend creates.
//
//   BINE_SHADER_DUMP=dir       every SPIR-V module, once, as dir/<hash>.spv (hash: XXH3-64, hex),
//                              or dir/<name>.spv when the frontend named it (shader_names.h)
//   BINE_SHADER_MODS=dir       a module whose dir/<name>.spv or dir/<hash>.spv exists is replaced
//                              by that file
//   BINE_SHADER_MODS_RELOAD=1  mod files that change while the game runs take effect at once
//                              (hot_reload.h)
//   BINE_SHADER_CATALOG=file.jsonl  a line per shader module and per pipeline: stage, interface,
//                              descriptors, instruction histogram, guessed role with reasons, and
//                              what modules a pipeline uses (shader_catalog.h, spirv_info.h)
//
// `bine-shader-catalog CATALOG.jsonl DUMP_DIR` runs the same parser and role table over dumps
// without the game (build.sh builds it next to the layer).
//
// Covered: vkCreateShaderModule and the modules a pipeline carries inline (a
// VkShaderModuleCreateInfo in a stage's pNext, as DXVK 2.x does with graphics pipeline libraries).

#include "synthesized_upscale.h"
#include "swapchain_upscale.h"
#include "shader_names.h"
#include "shader_frames.h"
#include "shader_catalog.h"
#include "layer_state.h"
#include "implicit_profile.h"
#include "hot_reload.h"
#include "hidden_extensions.h"
#include "frame_plugin_host.h"
#include "drs_perf_flags.h"
#include "drs_profile.h"
#include "drs_heap.h"
#include "drs_viewport.h"
#include "descriptor_buffer_tracker.h"
#include "overlay_model.h"
#include "overlay_render.h"

#include <xxhash.h>
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>
#include <vulkan/utility/vk_safe_struct.hpp>

#include <vector>
#include <unordered_set>
#include <unordered_map>
#include <string>
#include <mutex>
#include <memory>
#include <fstream>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <atomic>
#include <memory>
#include <shared_mutex>

#if defined(_WIN32)
#define BINE_EXPORT extern "C" __declspec(dllexport)
#else
#define BINE_EXPORT extern "C" __attribute__((visibility("default")))
#endif

BINE_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice device,
                                                                         const char* name);
BINE_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance,
                                                                           const char* name);
BINE_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
bine_implicit_GetDeviceProcAddr(VkDevice device, const char* name);
BINE_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
bine_implicit_GetInstanceProcAddr(VkInstance instance, const char* name);

namespace BineShaderMods {

namespace {

constexpr size_t kLayerSlotExplicit = 0;
constexpr size_t kLayerSlotImplicit = 1;
constexpr size_t kLayerSlotCount = 2;

struct InstanceData {
    VkInstance instance = VK_NULL_HANDLE;
    PFN_vkGetInstanceProcAddr next_gipa = nullptr;
    PFN_vkDestroyInstance destroy = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties enumerate_device_extensions = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2 get_features2 = nullptr;
};

std::shared_mutex lock;
std::mutex dump_lock;
// Per-dispatch-key state indexed by manifest entry slot (0 = explicit VK_LAYER_BINE_shader_mods,
// 1 = implicit VK_LAYER_BINE_implicit via its own vkGet*ProcAddr exports). Keeping explicit and
// implicit dispatch tables in separate slots means even if the loader sandwiches another layer
// between both insertions (explicit -> layer_B -> implicit -> driver), calls arriving from layer_B
// into slot 1 always forward down slot 1's chain instead of looping back into slot 0.
std::unordered_map<void*, InstanceData> instances[kLayerSlotCount];
std::unordered_map<void*, std::unique_ptr<DeviceData>> devices[kLayerSlotCount];
std::unordered_set<std::string> dumped; // dump file names written
thread_local int instance_create_depth = 0;
thread_local int device_create_depth = 0;

struct DepthGuard {
    int& depth;
    explicit DepthGuard(int& value) : depth(value) { ++depth; }
    ~DepthGuard() { --depth; }
    DepthGuard(const DepthGuard&) = delete;
    DepthGuard& operator=(const DepthGuard&) = delete;
};

template <size_t Slot>
PFN_vkVoidFunction SelfGipa() {
    if constexpr (Slot == kLayerSlotExplicit) {
        return reinterpret_cast<PFN_vkVoidFunction>(&vkGetInstanceProcAddr);
    } else {
        return reinterpret_cast<PFN_vkVoidFunction>(&bine_implicit_GetInstanceProcAddr);
    }
}

template <size_t Slot>
PFN_vkVoidFunction SelfGdpa() {
    if constexpr (Slot == kLayerSlotExplicit) {
        return reinterpret_cast<PFN_vkVoidFunction>(&vkGetDeviceProcAddr);
    } else {
        return reinterpret_cast<PFN_vkVoidFunction>(&bine_implicit_GetDeviceProcAddr);
    }
}

void* Key(const void* handle) {
    return *static_cast<void* const*>(handle);
}

const char* EnvDir(const char* name, const char* profile_key) {
    return ImplicitProfile::Lookup(name, profile_key);
}

std::string FileName(uint64_t hash) {
    char name[32];
    std::snprintf(name, sizeof(name), "%016llx.spv", static_cast<unsigned long long>(hash));
    return name;
}

} // namespace

namespace detail {

[[gnu::tls_model("initial-exec")]] thread_local DeviceTlsCache g_device_cache;
std::atomic<uint64_t> g_device_epoch{1};

DeviceData& DeviceSlow(void* key) {
    std::shared_lock guard{lock};
    const uint64_t epoch = g_device_epoch.load(std::memory_order_acquire);
    for (size_t slot = 0; slot < kLayerSlotCount; ++slot) {
        const auto it = devices[slot].find(key);
        if (it != devices[slot].end()) {
            g_device_cache = DeviceTlsCache{key, it->second.get(), epoch};
            return *it->second;
        }
    }
    static DeviceData none; // a lookup during/after teardown: callers check the pointers
    return none;
}

} // namespace detail

uint64_t HashCode(const uint32_t* code, size_t bytes) {
    return XXH3_64bits(code, bytes);
}

namespace {

/// dir/`name` from BINE_SHADER_MODS as SPIR-V words; empty when absent or not SPIR-V.
std::vector<uint32_t> ReadModFile(const std::string& name) {
    const char* mods = EnvDir("BINE_SHADER_MODS", "shader_mods");
    if (mods == nullptr) {
        return {};
    }
    std::ifstream file(std::string(mods) + "/" + name, std::ios::binary | std::ios::ate);
    if (!file) {
        return {};
    }
    const std::streamsize bytes = file.tellg();
    if (bytes <= 20 || bytes % 4 != 0) {
        Log("bine-shader-mods: %s is not SPIR-V (size %lld)\n", name.c_str(),
                     static_cast<long long>(bytes));
        return {};
    }
    std::vector<uint32_t> words(static_cast<size_t>(bytes) / 4);
    file.seekg(0);
    file.read(reinterpret_cast<char*>(words.data()), bytes);
    if (words[0] != 0x07230203u) {
        Log("bine-shader-mods: %s has no SPIR-V magic\n", name.c_str());
        return {};
    }
    return words;
}

} // namespace

std::vector<uint32_t> ReadMod(uint64_t hash) {
    if (const std::string stem = Names::Of(hash); !stem.empty()) {
        if (std::vector<uint32_t> words = ReadModFile(stem + ".spv"); !words.empty()) {
            return words;
        }
    }
    return ReadModFile(FileName(hash));
}

namespace {

/// Writes `code` once as BINE_SHADER_DUMP/<file> (nothing without the variable).
void Dump(const std::string& file_name, const void* code, size_t size) {
    const char* dump = EnvDir("BINE_SHADER_DUMP", "shader_dump");
    if (dump == nullptr) {
        return;
    }
    {
        std::scoped_lock guard{dump_lock};
        if (!dumped.insert(file_name).second) {
            return;
        }
    }
    const std::string path = std::string(dump) + "/" + file_name;
    if (std::FILE* file = std::fopen(path.c_str(), "wb")) {
        std::fwrite(code, 1, size, file);
        std::fclose(file);
    }
}

/// What the layer knows of a module before the driver sees it: its hash, its stable name and,
/// when a mod replaces it, the replacement words.
struct ReplacementResult {
    std::vector<uint32_t> words;
    uint64_t hash = 0;
    std::string name;
};

/// The replacement SPIR-V for `code` (named `stem` by the frontend, or unnamed), if a mod
/// provides one (empty otherwise); dumps `code` too, under its name when it has one.
ReplacementResult Replacement(const uint32_t* code, size_t size, std::string stem) {
    ReplacementResult result;
    result.hash = HashCode(code, size);
    if (stem.empty()) {
        stem = Names::InSpirv(code, size); // the identity the frontend wrote into the module
    }
    Names::Note(result.hash, stem);
    Dump(stem.empty() ? FileName(result.hash) : stem + ".spv", code, size);
    result.words = ReadMod(result.hash);
    if (!result.words.empty()) {
        Log("bine-shader-mods: %s replaced (%zu bytes)\n",
                     stem.empty() ? FileName(result.hash).c_str() : (stem + ".spv").c_str(),
                     result.words.size() * 4);
    }
    result.name = std::move(stem);
    return result;
}

/// Read-only inspection of an inline stage module that the layer cannot replace in place (such as
/// a deferred vkCreateRayTracingPipelinesKHR call whose pCreateInfos remain owned by the caller
/// until vkDeferredOperationJoinKHR): records its hash, name, dump and catalog entry without
/// loading or logging a replacement.
void InspectStageCode(const uint32_t* code, size_t size, std::string stem, bool replaced) {
    if (code == nullptr || size == 0) {
        return;
    }
    const uint64_t hash = HashCode(code, size);
    if (stem.empty()) {
        stem = Names::InSpirv(code, size);
    }
    Names::Note(hash, stem);
    Dump(stem.empty() ? FileName(hash) : stem + ".spv", code, size);
    Catalog::NoteModule(hash, stem, code, size, replaced);
}

/// Modules the layer made for a module the frontend named after creating it (the mod is found by
/// that name only when a pipeline uses it); destroyed with the module.
std::unordered_map<VkShaderModule, std::vector<VkShaderModule>> substitutes;

VKAPI_ATTR VkResult VKAPI_CALL CreateShaderModule(VkDevice device,
                                                  const VkShaderModuleCreateInfo* info,
                                                  const VkAllocationCallbacks* allocator,
                                                  VkShaderModule* module) {
    const PFN_vkCreateShaderModule next = Device(device).create_shader_module;
    ReplacementResult replacement =
        Replacement(info->pCode, info->codeSize, Names::InChain(info->pNext));
    VkShaderModuleCreateInfo replaced = *info;
    if (!replacement.words.empty()) {
        replaced.pCode = replacement.words.data();
        replaced.codeSize = replacement.words.size() * 4;
    }
    const VkResult result = next(device, &replaced, allocator, module);
    if (result == VK_SUCCESS) {
        Catalog::NoteModule(replacement.hash, replacement.name, info->pCode, info->codeSize,
                            !replacement.words.empty());
        Catalog::NoteModuleHandle(*module, replacement.hash);
        // A replaced module is not substituted again by a name given later.
        Names::NoteModule(*module, replacement.words.empty() ? replacement.hash : 0);
        if (HotReload::Enabled()) {
            HotReload::NoteModule(*module, info->pCode, info->codeSize); // by the original code
        }
        if (DrsViewport::Active()) {
            DrsViewport::NoteShaderModule(device, *module, replaced.pCode, replaced.codeSize,
                                          replaced.pNext);
        }
    }
    return result;
}

VKAPI_ATTR void VKAPI_CALL DestroyShaderModule(VkDevice device, VkShaderModule module,
                                               const VkAllocationCallbacks* allocator) {
    if (HotReload::Enabled()) {
        HotReload::ForgetModule(module);
    }
    if (DrsViewport::Active()) {
        DrsViewport::ForgetShaderModule(device, module);
    }
    Names::ForgetModule(module);
    Catalog::ForgetModuleHandle(module);
    std::vector<VkShaderModule> made;
    {
        std::scoped_lock guard{lock};
        if (const auto it = substitutes.find(module); it != substitutes.end()) {
            made = std::move(it->second);
            substitutes.erase(it);
        }
    }
    const DeviceData& data = Device(device);
    for (const VkShaderModule substitute : made) {
        if (DrsViewport::Active()) {
            DrsViewport::ForgetShaderModule(device, substitute);
        }
        data.destroy_shader_module(device, substitute, nullptr);
    }
    data.destroy_shader_module(device, module, allocator);
}

VKAPI_ATTR VkResult VKAPI_CALL SetDebugUtilsObjectName(VkDevice device,
                                                       const VkDebugUtilsObjectNameInfoEXT* info) {
    if (info->objectType == VK_OBJECT_TYPE_SHADER_MODULE && info->pObjectName != nullptr) {
        const auto module = reinterpret_cast<VkShaderModule>(info->objectHandle);
        const std::string stem = Names::Stem(info->pObjectName);
        if (const uint64_t hash = Names::ModuleHash(module); hash != 0) {
            Names::Note(hash, stem);
        }
        if (const uint64_t hash = Catalog::ModuleHash(module); hash != 0) {
            Catalog::NoteName(hash, stem);
        }
    }
    const PFN_vkSetDebugUtilsObjectNameEXT next = Device(device).set_object_name;
    return next != nullptr ? next(device, info) : VK_SUCCESS;
}

/// Copies of a pipeline's stages whose modules a mod replaces.
struct InlineStages {
    std::vector<VkPipelineShaderStageCreateInfo> stages;
    std::vector<VkShaderModuleCreateInfo> modules;
    std::vector<std::vector<uint32_t>> code;
    std::vector<void*> chains; ///< private pNext copies (vku::SafePnextCopy), freed here
    InlineStages() = default;
    InlineStages(const InlineStages&) = delete;
    InlineStages& operator=(const InlineStages&) = delete;
    ~InlineStages() {
        for (void* chain : chains) {
            vku::FreePnextChain(chain);
        }
    }
};

/// A module of the layer's own for `module` when the frontend named it after creation and a mod
/// has that name; VK_NULL_HANDLE otherwise.
VkShaderModule NamedSubstitute(VkDevice device, VkShaderModule module) {
    const uint64_t hash = Names::ModuleHash(module);
    const std::string stem = hash != 0 ? Names::Of(hash) : std::string{};
    if (stem.empty()) {
        return VK_NULL_HANDLE;
    }
    const std::vector<uint32_t> words = ReadModFile(stem + ".spv");
    if (words.empty()) {
        return VK_NULL_HANDLE;
    }
    const VkShaderModuleCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .codeSize = words.size() * 4,
        .pCode = words.data(),
    };
    VkShaderModule substitute = VK_NULL_HANDLE;
    if (Device(device).create_shader_module(device, &info, nullptr, &substitute) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    if (DrsViewport::Active()) {
        // Lazy DRS variants compile a private copy of every stage; without the code the
        // substitute handle would have to be reused after the application may have destroyed it.
        DrsViewport::NoteShaderModule(device, substitute, words.data(), words.size() * 4);
    }
    Log("bine-shader-mods: %s.spv replaced (%zu bytes)\n", stem.c_str(),
                 words.size() * 4);
    std::scoped_lock guard{lock};
    substitutes[module].push_back(substitute);
    return substitute;
}

/// Rewrites `stages` when a mod replaces one of their modules — inline (a VkShaderModuleCreateInfo
/// heading the stage's pNext, named by a debug-utils name in the same chain) or a module named
/// after creation; returns whether it did (`out` then owns the copies).
bool ReplaceInline(VkDevice device, const VkPipelineShaderStageCreateInfo* stages, uint32_t count,
                   InlineStages& out) {
    bool any = false;
    out.stages.assign(stages, stages + count);
    out.modules.resize(count);
    out.code.resize(count);
    for (uint32_t i = 0; i < count; ++i) {
        if (stages[i].module != VK_NULL_HANDLE) {
            if (const VkShaderModule substitute = NamedSubstitute(device, stages[i].module)) {
                out.stages[i].module = substitute;
                any = true;
            }
            continue;
        }
        // The inline module, anywhere in the stage's pNext chain (a debug name may come first).
        const VkShaderModuleCreateInfo* module = nullptr;
        for (auto* node = static_cast<const VkBaseInStructure*>(stages[i].pNext); node;
             node = node->pNext) {
            if (node->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
                module = reinterpret_cast<const VkShaderModuleCreateInfo*>(node);
                break;
            }
        }
        if (module == nullptr) {
            continue;
        }
        ReplacementResult replacement =
            Replacement(module->pCode, module->codeSize, Names::InChain(stages[i].pNext));
        Catalog::NoteModule(replacement.hash, replacement.name, module->pCode, module->codeSize,
                            !replacement.words.empty());
        out.code[i] = std::move(replacement.words);
        if (out.code[i].empty()) {
            continue;
        }
        // A private copy of the chain without the game's module, behind the replacement.
        void* kept = vku::SafePnextCopy(stages[i].pNext);
        void* removed = nullptr;
        auto** link = reinterpret_cast<VkBaseOutStructure**>(&kept);
        while (*link != nullptr) {
            VkBaseOutStructure* node = *link;
            if (node->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
                *link = node->pNext;
                node->pNext = static_cast<VkBaseOutStructure*>(removed);
                removed = node;
            } else {
                link = &node->pNext;
            }
        }
        out.chains.push_back(kept);
        out.chains.push_back(removed);
        out.modules[i] = *module;
        out.modules[i].pNext = kept;
        out.modules[i].pCode = out.code[i].data();
        out.modules[i].codeSize = out.code[i].size() * 4;
        out.stages[i].pNext = &out.modules[i];
        any = true;
    }
    return any;
}

/// BINE_SHADER_MODS_VERBOSE=1: the first pipelines' stages as the layer sees them (module handle or
/// the sTypes of the stage's pNext chain), to check a frontend's way of passing shaders.
void TraceStages(const char* kind, const VkPipelineShaderStageCreateInfo* stages, uint32_t count) {
    static const bool on = std::getenv("BINE_SHADER_MODS_VERBOSE") != nullptr;
    static std::atomic<int> left{12};
    if (!on || stages == nullptr || left.fetch_sub(1) <= 0) {
        return;
    }
    Log("bine-shader-mods: %s pipeline, %u stage(s):", kind, count);
    for (uint32_t i = 0; i < count; ++i) {
        Log(" [module %p chain", (void*)stages[i].module);
        for (auto* node = static_cast<const VkBaseInStructure*>(stages[i].pNext); node;
             node = node->pNext) {
            Log(" %d", int(node->sType));
        }
        Log("]");
    }
    Log("\n");
}

VKAPI_ATTR VkResult VKAPI_CALL CreateGraphicsPipelines(VkDevice device, VkPipelineCache cache,
                                                       uint32_t count,
                                                       const VkGraphicsPipelineCreateInfo* infos,
                                                       const VkAllocationCallbacks* allocator,
                                                       VkPipeline* pipelines) {
    const PFN_vkCreateGraphicsPipelines next = Device(device).create_graphics_pipelines;
    std::vector<VkGraphicsPipelineCreateInfo> copies(infos, infos + count);
    std::vector<InlineStages> stages(count);
    std::vector<VkPipelineViewportStateCreateInfo> sc_vp_states;
    std::vector<std::vector<VkViewport>> sc_vps;
    std::vector<std::vector<VkRect2D>> sc_scs;
    bool any = false;
    for (uint32_t i = 0; i < count; ++i) {
        TraceStages("graphics", infos[i].pStages, infos[i].stageCount);
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (infos[i].pStages != nullptr &&
            ReplaceInline(device, infos[i].pStages, infos[i].stageCount, stages[i])) {
            copies[i].pStages = stages[i].stages.data();
            any = true;
        }
    }
    if (SwapchainUpscale::Active() &&
        SwapchainUpscale::AdjustGraphicsPipelineCreateInfos(device, count, copies.data(),
                                                            &sc_vp_states, &sc_vps, &sc_scs)) {
        any = true;
    }
    // The caller (the game or vkd3d-proton) keys its pipeline cache by the create info it passed.
    // A patched stage or a scaled viewport must not be stored under that key: a later cache hit
    // would hand the caller a pipeline it never asked for.
    const VkResult result = next(device, any ? VK_NULL_HANDLE : cache, count,
                                 any ? copies.data() : infos, allocator, pipelines);
    if (result == VK_SUCCESS) {
        Catalog::NotePipelines(count, infos, pipelines); // the original infos
        if (DrsViewport::Active()) {
            DrsViewport::NoteGraphicsPipelines(device, count, any ? copies.data() : infos,
                                               pipelines);
        }
    }
    if (HotReload::Enabled() && (result == VK_SUCCESS || result == VK_PIPELINE_COMPILE_REQUIRED)) {
        HotReload::NotePipelines(device, count, infos, pipelines); // the original infos
    }
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL CreateComputePipelines(VkDevice device, VkPipelineCache cache,
                                                      uint32_t count,
                                                      const VkComputePipelineCreateInfo* infos,
                                                      const VkAllocationCallbacks* allocator,
                                                      VkPipeline* pipelines) {
    const PFN_vkCreateComputePipelines next = Device(device).create_compute_pipelines;
    std::vector<VkComputePipelineCreateInfo> copies(infos, infos + count);
    std::vector<InlineStages> stages(count);
    bool any = false;
    for (uint32_t i = 0; i < count; ++i) {
        TraceStages("compute", &infos[i].stage, 1);
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (ReplaceInline(device, &infos[i].stage, 1, stages[i])) {
            copies[i].stage = stages[i].stages[0];
            any = true;
        }
    }
    // Patched SPIR-V under the caller's cache key would poison its disk pipeline cache; see
    // CreateGraphicsPipelines.
    const VkResult result = next(device, any ? VK_NULL_HANDLE : cache, count,
                                 any ? copies.data() : infos, allocator, pipelines);
    if (result == VK_SUCCESS) {
        Catalog::NotePipelines(count, infos, pipelines);
        if (DrsViewport::Active()) {
            DrsViewport::NoteComputePipelines(device, count, any ? copies.data() : infos, pipelines);
        }
    }
    if (HotReload::Enabled() && (result == VK_SUCCESS || result == VK_PIPELINE_COMPILE_REQUIRED)) {
        HotReload::NotePipelines(device, count, infos, pipelines);
    }
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL CreateRayTracingPipelinesKHR(
    VkDevice device, VkDeferredOperationKHR deferred_operation, VkPipelineCache cache,
    uint32_t count, const VkRayTracingPipelineCreateInfoKHR* infos,
    const VkAllocationCallbacks* allocator, VkPipeline* pipelines) {
    const PFN_vkCreateRayTracingPipelinesKHR next =
        Device(device).create_ray_tracing_pipelines_khr;
    if (next == nullptr) {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    const bool deferred = deferred_operation != VK_NULL_HANDLE;
    std::vector<VkRayTracingPipelineCreateInfoKHR> copies;
    std::vector<InlineStages> stages(!deferred && infos != nullptr ? count : 0);
    bool any = false;
    if (infos != nullptr) {
        for (uint32_t i = 0; i < count; ++i) {
            TraceStages("ray_tracing", infos[i].pStages, infos[i].stageCount);
        }
        if (!deferred) {
            copies.assign(infos, infos + count);
            for (uint32_t i = 0; i < count; ++i) {
                if (infos[i].pStages != nullptr &&
                    ReplaceInline(device, infos[i].pStages, infos[i].stageCount, stages[i])) {
                    copies[i].pStages = stages[i].stages.data();
                    any = true;
                }
            }
        } else {
            // A deferred operation may read pCreateInfos asynchronously on
            // vkDeferredOperationJoinKHR after this call returns: never pass stack-owned stage
            // copies to it, only inspect inline modules in place.
            for (uint32_t i = 0; i < count; ++i) {
                for (uint32_t s = 0; infos[i].pStages != nullptr && s < infos[i].stageCount; ++s) {
                    if (infos[i].pStages[s].module != VK_NULL_HANDLE) {
                        continue;
                    }
                    for (auto* node =
                             static_cast<const VkBaseInStructure*>(infos[i].pStages[s].pNext);
                         node != nullptr; node = node->pNext) {
                        if (node->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
                            const auto* mod =
                                reinterpret_cast<const VkShaderModuleCreateInfo*>(node);
                            InspectStageCode(mod->pCode, mod->codeSize,
                                             Names::InChain(infos[i].pStages[s].pNext),
                                             /*replaced=*/false);
                            break;
                        }
                    }
                }
            }
        }
    }
    // A patched stage is not what the caller's cache key describes; keep it out of that cache.
    const VkResult result = next(device, deferred_operation, any ? VK_NULL_HANDLE : cache, count,
                                 any ? copies.data() : infos, allocator, pipelines);
    if (result == VK_SUCCESS || result == VK_OPERATION_NOT_DEFERRED_KHR) {
        Catalog::NotePipelines(count, infos, pipelines);
    }
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL CreateRenderPass(VkDevice device,
                                                const VkRenderPassCreateInfo* info,
                                                const VkAllocationCallbacks* allocator,
                                                VkRenderPass* pass) {
    const PFN_vkCreateRenderPass next = Device(device).create_render_pass;
    if (next == nullptr) {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    VkRenderPassCreateInfo modified = info != nullptr ? *info : VkRenderPassCreateInfo{};
    std::vector<VkAttachmentDescription> attachments;
    std::vector<VkSubpassDescription> subpasses;
    std::vector<std::vector<VkAttachmentReference>> color_refs;
    std::vector<std::vector<VkAttachmentReference>> resolve_refs;
    std::vector<std::vector<VkAttachmentReference>> input_refs;
    std::vector<VkAttachmentReference> depth_refs;
    const VkRenderPassCreateInfo* actual_info = info;
    if (info != nullptr && SwapchainUpscale::Active() &&
        SwapchainUpscale::AdjustRenderPassCreateInfo(&modified, &attachments, &subpasses,
                                                     &color_refs, &resolve_refs, &input_refs,
                                                     &depth_refs)) {
        actual_info = &modified;
    }
    const VkResult result = next(device, actual_info, allocator, pass);
    if (result == VK_SUCCESS) {
        Catalog::NoteRenderPass(*pass, actual_info);
        if (DrsViewport::Active()) {
            DrsViewport::NoteRenderPass(*pass, actual_info);
        }
        if (SwapchainUpscale::Active()) {
            SwapchainUpscale::NoteRenderPass(*pass, actual_info);
        }
    }
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL CreateRenderPass2(VkDevice device,
                                                 const VkRenderPassCreateInfo2* info,
                                                 const VkAllocationCallbacks* allocator,
                                                 VkRenderPass* pass) {
    const PFN_vkCreateRenderPass2 next = Device(device).create_render_pass2;
    if (next == nullptr) {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    VkRenderPassCreateInfo2 modified = info != nullptr ? *info : VkRenderPassCreateInfo2{};
    std::vector<VkAttachmentDescription2> attachments;
    std::vector<VkSubpassDescription2> subpasses;
    std::vector<std::vector<VkAttachmentReference2>> color_refs;
    std::vector<std::vector<VkAttachmentReference2>> resolve_refs;
    std::vector<std::vector<VkAttachmentReference2>> input_refs;
    std::vector<VkAttachmentReference2> depth_refs;
    const VkRenderPassCreateInfo2* actual_info = info;
    if (info != nullptr && SwapchainUpscale::Active() &&
        SwapchainUpscale::AdjustRenderPassCreateInfo2(&modified, &attachments, &subpasses,
                                                      &color_refs, &resolve_refs, &input_refs,
                                                      &depth_refs)) {
        actual_info = &modified;
    }
    const VkResult result = next(device, actual_info, allocator, pass);
    if (result == VK_SUCCESS) {
        Catalog::NoteRenderPass(*pass, actual_info);
        if (DrsViewport::Active()) {
            DrsViewport::NoteRenderPass2(*pass, actual_info);
        }
        if (SwapchainUpscale::Active()) {
            SwapchainUpscale::NoteRenderPass2(*pass, actual_info);
        }
    }
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL CreateRenderPass2KHR(VkDevice device,
                                                    const VkRenderPassCreateInfo2* info,
                                                    const VkAllocationCallbacks* allocator,
                                                    VkRenderPass* pass) {
    const PFN_vkCreateRenderPass2KHR next = Device(device).create_render_pass2_khr;
    if (next == nullptr) {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    VkRenderPassCreateInfo2 modified = info != nullptr ? *info : VkRenderPassCreateInfo2{};
    std::vector<VkAttachmentDescription2> attachments;
    std::vector<VkSubpassDescription2> subpasses;
    std::vector<std::vector<VkAttachmentReference2>> color_refs;
    std::vector<std::vector<VkAttachmentReference2>> resolve_refs;
    std::vector<std::vector<VkAttachmentReference2>> input_refs;
    std::vector<VkAttachmentReference2> depth_refs;
    const VkRenderPassCreateInfo2* actual_info = info;
    if (info != nullptr && SwapchainUpscale::Active() &&
        SwapchainUpscale::AdjustRenderPassCreateInfo2(&modified, &attachments, &subpasses,
                                                      &color_refs, &resolve_refs, &input_refs,
                                                      &depth_refs)) {
        actual_info = &modified;
    }
    const VkResult result = next(device, actual_info, allocator, pass);
    if (result == VK_SUCCESS) {
        Catalog::NoteRenderPass(*pass, actual_info);
        if (DrsViewport::Active()) {
            DrsViewport::NoteRenderPass2(*pass, actual_info);
        }
        if (SwapchainUpscale::Active()) {
            SwapchainUpscale::NoteRenderPass2(*pass, actual_info);
        }
    }
    return result;
}

VKAPI_ATTR void VKAPI_CALL DestroyRenderPass(VkDevice device, VkRenderPass pass,
                                             const VkAllocationCallbacks* allocator) {
    Catalog::ForgetRenderPass(pass);
    if (DrsViewport::Active()) {
        DrsViewport::ForgetRenderPass(pass);
    }
    if (SwapchainUpscale::Active()) {
        SwapchainUpscale::ForgetRenderPass(pass);
    }
    Device(device).destroy_render_pass(device, pass, allocator);
}

VKAPI_ATTR void VKAPI_CALL DestroyPipeline(VkDevice device, VkPipeline pipeline,
                                           const VkAllocationCallbacks* allocator) {
    if (pipeline != VK_NULL_HANDLE) {
        Catalog::ForgetPipeline(pipeline);
        if (HotReload::Enabled()) {
            HotReload::ForgetPipeline(device, pipeline);
        }
        if (DrsViewport::Active()) {
            DrsViewport::ForgetPipeline(device, pipeline);
        }
    }
    Device(device).destroy_pipeline(device, pipeline, allocator);
}

VKAPI_ATTR void VKAPI_CALL CmdBindPipeline(VkCommandBuffer cmdbuf, VkPipelineBindPoint point,
                                           VkPipeline pipeline) {
    VkPipeline actual = pipeline;
    const bool drs_active = DrsViewport::Active();
    bool need_after_bind = drs_active;
    {
        DrsProfile::Scope prof_scope{DrsProfile::kBindPipeline};
        if (Frames::FullCaptureEnabled()) {
            Frames::BindPipeline(cmdbuf, point, pipeline);
        }
        actual = HotReload::Enabled() ? HotReload::Current(pipeline) : pipeline;
        if (drs_active) {
            if (DrsPerf::CmdRecordFast()) {
                actual = DrsViewport::OnBindPipelineFast(cmdbuf, point, actual, &need_after_bind);
            } else {
                actual = DrsViewport::OnBindPipeline(cmdbuf, point, actual);
            }
        }
    }
    const PFN_vkCmdBindPipeline next = Device(cmdbuf).cmd_bind_pipeline;
    next(cmdbuf, point, actual);
    if (need_after_bind) {
        DrsViewport::AfterBindPipeline(cmdbuf, point, pipeline);
    }
}

// --- BINE_SHADER_FRAMES hooks (shader_frames.h) ----------------------------------------------
//
// These wrappers are only returned by vkGetDeviceProcAddr when the frame capture is on; with the
// variable unset the frontend gets the next layer's function and pays nothing.

const VkRenderPassBeginInfo* PrepareRenderPassBegin(VkCommandBuffer cmdbuf,
                                                    const VkRenderPassBeginInfo* info,
                                                    VkRenderPassBeginInfo* storage) {
    const VkRenderPassBeginInfo* pass_info = info;
    if (info != nullptr && (SwapchainUpscale::Active() || DrsViewport::Active())) {
        *storage = *info;
        if (SwapchainUpscale::Active()) {
            SwapchainUpscale::AdjustRenderPassBeginInfo(cmdbuf, storage);
        }
        if (DrsViewport::Active()) {
            DrsViewport::BeginRenderPass(cmdbuf, storage);
        }
        pass_info = storage;
    }
    if (Frames::Enabled()) {
        Frames::BeginRenderPass(cmdbuf, pass_info);
    }
    return pass_info;
}

void NotifyAfterBeginRenderPass(VkCommandBuffer cmdbuf) {
    if (SwapchainUpscale::Active()) {
        SwapchainUpscale::AfterBeginRenderPass(cmdbuf);
    }
    if (DrsViewport::Active()) {
        DrsViewport::AfterBeginRenderPass(cmdbuf);
    }
}

void NotifyEndRenderPass(VkCommandBuffer cmdbuf) {
    if (Frames::Enabled()) {
        Frames::EndRenderPass(cmdbuf);
    }
    if (SwapchainUpscale::Active()) {
        SwapchainUpscale::EndRenderPass(cmdbuf);
    }
    if (DrsViewport::Active()) {
        DrsViewport::EndRenderPass(cmdbuf);
    }
}

VKAPI_ATTR void VKAPI_CALL CmdBeginRenderPass(VkCommandBuffer cmdbuf,
                                              const VkRenderPassBeginInfo* info,
                                              VkSubpassContents contents) {
    VkRenderPassBeginInfo storage{};
    const VkRenderPassBeginInfo* pass_info = PrepareRenderPassBegin(cmdbuf, info, &storage);
    Device(cmdbuf).cmd_begin_render_pass(cmdbuf, pass_info, contents);
    NotifyAfterBeginRenderPass(cmdbuf);
}

VKAPI_ATTR void VKAPI_CALL CmdEndRenderPass(VkCommandBuffer cmdbuf) {
    // End the game's pass first: a deferred upscaler command buffer must be executed outside it.
    Device(cmdbuf).cmd_end_render_pass(cmdbuf);
    NotifyEndRenderPass(cmdbuf);
}

VKAPI_ATTR void VKAPI_CALL CmdBeginRenderPass2(VkCommandBuffer cmdbuf,
                                               const VkRenderPassBeginInfo* info,
                                               const VkSubpassBeginInfo* subpass) {
    VkRenderPassBeginInfo storage{};
    const VkRenderPassBeginInfo* pass_info = PrepareRenderPassBegin(cmdbuf, info, &storage);
    Device(cmdbuf).cmd_begin_render_pass2(cmdbuf, pass_info, subpass);
    NotifyAfterBeginRenderPass(cmdbuf);
}

VKAPI_ATTR void VKAPI_CALL CmdEndRenderPass2(VkCommandBuffer cmdbuf,
                                             const VkSubpassEndInfo* subpass) {
    Device(cmdbuf).cmd_end_render_pass2(cmdbuf, subpass);
    NotifyEndRenderPass(cmdbuf);
}

VKAPI_ATTR void VKAPI_CALL CmdBeginRenderPass2KHR(VkCommandBuffer cmdbuf,
                                                  const VkRenderPassBeginInfo* info,
                                                  const VkSubpassBeginInfo* subpass) {
    VkRenderPassBeginInfo storage{};
    const VkRenderPassBeginInfo* pass_info = PrepareRenderPassBegin(cmdbuf, info, &storage);
    Device(cmdbuf).cmd_begin_render_pass2_khr(cmdbuf, pass_info, subpass);
    NotifyAfterBeginRenderPass(cmdbuf);
}

VKAPI_ATTR void VKAPI_CALL CmdEndRenderPass2KHR(VkCommandBuffer cmdbuf,
                                                const VkSubpassEndInfo* subpass) {
    Device(cmdbuf).cmd_end_render_pass2_khr(cmdbuf, subpass);
    if (Frames::Enabled()) {
        Frames::EndRenderPass(cmdbuf);
    }
    if (SwapchainUpscale::Active()) {
        SwapchainUpscale::EndRenderPass(cmdbuf);
    }
    if (DrsViewport::Active()) {
        DrsViewport::EndRenderPass(cmdbuf);
    }
}

VKAPI_ATTR void VKAPI_CALL CmdBeginRendering(VkCommandBuffer cmdbuf,
                                             const VkRenderingInfo* info) {
    VkRenderingInfo modified = info != nullptr ? *info : VkRenderingInfo{};
    const VkRenderingInfo* rendering_info = info;
    if (info != nullptr && (SwapchainUpscale::Active() || DrsViewport::Active())) {
        if (SwapchainUpscale::Active()) {
            SwapchainUpscale::AdjustRenderingInfo(cmdbuf, &modified);
        }
        if (DrsViewport::Active()) {
            DrsViewport::BeginRendering(cmdbuf, &modified);
        }
        rendering_info = &modified;
    }
    if (Frames::Enabled()) {
        Frames::BeginRendering(cmdbuf, rendering_info);
    }
    Device(cmdbuf).cmd_begin_rendering(cmdbuf, rendering_info);
    if (SwapchainUpscale::Active()) {
        SwapchainUpscale::AfterBeginRendering(cmdbuf);
    }
    if (DrsViewport::Active()) {
        DrsViewport::AfterBeginRendering(cmdbuf);
    }
}

VKAPI_ATTR void VKAPI_CALL CmdEndRendering(VkCommandBuffer cmdbuf) {
    Device(cmdbuf).cmd_end_rendering(cmdbuf);
    if (Frames::Enabled()) {
        Frames::EndRendering(cmdbuf);
    }
    if (SwapchainUpscale::Active()) {
        SwapchainUpscale::EndRendering(cmdbuf);
    }
    if (DrsViewport::Active()) {
        DrsViewport::EndRendering(cmdbuf);
    }
}

VKAPI_ATTR void VKAPI_CALL CmdBeginRenderingKHR(VkCommandBuffer cmdbuf,
                                                const VkRenderingInfo* info) {
    VkRenderingInfo modified = info != nullptr ? *info : VkRenderingInfo{};
    const VkRenderingInfo* rendering_info = info;
    if (info != nullptr && (SwapchainUpscale::Active() || DrsViewport::Active())) {
        if (SwapchainUpscale::Active()) {
            SwapchainUpscale::AdjustRenderingInfo(cmdbuf, &modified);
        }
        if (DrsViewport::Active()) {
            DrsViewport::BeginRendering(cmdbuf, &modified);
        }
        rendering_info = &modified;
    }
    if (Frames::Enabled()) {
        Frames::BeginRendering(cmdbuf, rendering_info);
    }
    Device(cmdbuf).cmd_begin_rendering_khr(cmdbuf, rendering_info);
    if (SwapchainUpscale::Active()) {
        SwapchainUpscale::AfterBeginRendering(cmdbuf);
    }
    if (DrsViewport::Active()) {
        DrsViewport::AfterBeginRendering(cmdbuf);
    }
}

VKAPI_ATTR void VKAPI_CALL CmdEndRenderingKHR(VkCommandBuffer cmdbuf) {
    Device(cmdbuf).cmd_end_rendering_khr(cmdbuf);
    if (Frames::Enabled()) {
        Frames::EndRendering(cmdbuf);
    }
    if (SwapchainUpscale::Active()) {
        SwapchainUpscale::EndRendering(cmdbuf);
    }
    if (DrsViewport::Active()) {
        DrsViewport::EndRendering(cmdbuf);
    }
}

VKAPI_ATTR void VKAPI_CALL CmdClearAttachments(VkCommandBuffer cmdbuf, uint32_t attachment_count,
                                               const VkClearAttachment* attachments,
                                               uint32_t rect_count, const VkClearRect* rects) {
    std::vector<VkClearRect> clamped_rects;
    if (DrsViewport::Active()) {
        DrsViewport::OnClearAttachments(cmdbuf, attachment_count, attachments, rect_count, rects,
                                        &clamped_rects);
    }
    // Clear rects map into the shrunk render area by default for passes the layer actually shrank;
    // BINE_CLEAR_RECT_MAP=0 or clear_passthrough forces pass-through.
    static const bool map_rects = [] {
        const char* v = std::getenv("BINE_CLEAR_RECT_MAP");
        // Opt-in (=1): offscreen HUD-element passes are still shrunk live in Metaphor and keep
        // garbage when their clears are mapped (29.11, after 92d6d554).
        return v != nullptr && v[0] == '1';
    }();
    const VkClearRect* use_rects =
        (!map_rects || clamped_rects.empty() || DrsProfile::ClearPassthrough())
            ? rects
            : clamped_rects.data();
    Device(cmdbuf).cmd_clear_attachments(cmdbuf, attachment_count, attachments, rect_count,
                                         use_rects);
}

VKAPI_ATTR void VKAPI_CALL CmdClearDepthStencilImage(
    VkCommandBuffer cmdbuf, VkImage image, VkImageLayout image_layout,
    const VkClearDepthStencilValue* depth_stencil, uint32_t range_count,
    const VkImageSubresourceRange* ranges) {
    if (DrsViewport::Active()) {
        DrsViewport::OnClearDepthStencilImage(cmdbuf, image, range_count, ranges);
    }
    Device(cmdbuf).cmd_clear_depth_stencil_image(cmdbuf, image, image_layout, depth_stencil,
                                                 range_count, ranges);
}

VKAPI_ATTR void VKAPI_CALL CmdBindVertexBuffers(VkCommandBuffer cmdbuf, uint32_t first,
                                                uint32_t count, const VkBuffer* buffers,
                                                const VkDeviceSize* offsets) {
    if (Frames::FullCaptureEnabled()) {
        Frames::BindVertexBuffers(cmdbuf, first, count, buffers);
    }
    Device(cmdbuf).cmd_bind_vertex_buffers(cmdbuf, first, count, buffers, offsets);
}

VKAPI_ATTR void VKAPI_CALL CmdBindVertexBuffers2(VkCommandBuffer cmdbuf, uint32_t first,
                                                 uint32_t count, const VkBuffer* buffers,
                                                 const VkDeviceSize* offsets,
                                                 const VkDeviceSize* sizes,
                                                 const VkDeviceSize* strides) {
    if (Frames::FullCaptureEnabled()) {
        Frames::BindVertexBuffers(cmdbuf, first, count, buffers);
    }
    Device(cmdbuf).cmd_bind_vertex_buffers2(cmdbuf, first, count, buffers, offsets, sizes,
                                            strides);
}

VKAPI_ATTR void VKAPI_CALL CmdBindVertexBuffers2EXT(VkCommandBuffer cmdbuf, uint32_t first,
                                                    uint32_t count, const VkBuffer* buffers,
                                                    const VkDeviceSize* offsets,
                                                    const VkDeviceSize* sizes,
                                                    const VkDeviceSize* strides) {
    if (Frames::FullCaptureEnabled()) {
        Frames::BindVertexBuffers(cmdbuf, first, count, buffers);
    }
    Device(cmdbuf).cmd_bind_vertex_buffers2_ext(cmdbuf, first, count, buffers, offsets, sizes,
                                                strides);
}

VKAPI_ATTR void VKAPI_CALL CmdDraw(VkCommandBuffer cmdbuf, uint32_t vertex_count,
                                   uint32_t instance_count, uint32_t first_vertex,
                                   uint32_t first_instance) {
    if (DrsPerf::FastActive()) {
        if (DrsViewport::Active()) {
            DrsViewport::BeforeDrawActive(cmdbuf);
            if (DrsProfile::SkipActive() && DrsViewport::SkipDrawFast(cmdbuf)) {
                return;
            }
        }
        if (Frames::FullCaptureEnabled() &&
            Frames::Draw(cmdbuf, vertex_count, instance_count, false)) {
            return;
        }
        Device(cmdbuf).cmd_draw(cmdbuf, vertex_count, instance_count, first_vertex, first_instance);
        return;
    }
    if (DrsViewport::Active()) {
        DrsViewport::BeforeDraw(cmdbuf);
    }
    if (DrsViewport::Active() && DrsViewport::SkipDrawFast(cmdbuf)) {
        return;
    }
    if (Frames::Enabled() &&
        Frames::Draw(cmdbuf, vertex_count, instance_count, false)) {
        return; // a frame plugin replaced this pass
    }
    Device(cmdbuf).cmd_draw(cmdbuf, vertex_count, instance_count, first_vertex, first_instance);
}

VKAPI_ATTR void VKAPI_CALL CmdDrawIndexed(VkCommandBuffer cmdbuf, uint32_t index_count,
                                          uint32_t instance_count, uint32_t first_index,
                                          int32_t vertex_offset, uint32_t first_instance) {
    if (DrsPerf::FastActive()) {
        if (DrsViewport::Active()) {
            DrsViewport::BeforeDrawActive(cmdbuf);
            if (DrsProfile::SkipActive() && DrsViewport::SkipDrawFast(cmdbuf)) {
                return;
            }
        }
        if (Frames::FullCaptureEnabled() &&
            Frames::Draw(cmdbuf, index_count, instance_count, true)) {
            return;
        }
        Device(cmdbuf).cmd_draw_indexed(cmdbuf, index_count, instance_count, first_index,
                                        vertex_offset, first_instance);
        return;
    }
    if (DrsViewport::Active()) {
        DrsViewport::BeforeDraw(cmdbuf);
    }
    if (DrsViewport::Active() && DrsViewport::SkipDrawFast(cmdbuf)) {
        return;
    }
    if (Frames::Enabled() && Frames::Draw(cmdbuf, index_count, instance_count, true)) {
        return;
    }
    Device(cmdbuf).cmd_draw_indexed(cmdbuf, index_count, instance_count, first_index,
                                    vertex_offset, first_instance);
}

VKAPI_ATTR void VKAPI_CALL CmdDrawIndirect(VkCommandBuffer cmdbuf, VkBuffer buffer,
                                           VkDeviceSize offset, uint32_t draw_count,
                                           uint32_t stride) {
    if (DrsViewport::Active()) {
        DrsViewport::BeforeDraw(cmdbuf);
    }
    if (Frames::FullCaptureEnabled() && Frames::DrawIndirect(cmdbuf, false, draw_count)) {
        return;
    }
    Device(cmdbuf).cmd_draw_indirect(cmdbuf, buffer, offset, draw_count, stride);
}

VKAPI_ATTR void VKAPI_CALL CmdDrawIndexedIndirect(VkCommandBuffer cmdbuf, VkBuffer buffer,
                                                  VkDeviceSize offset, uint32_t draw_count,
                                                  uint32_t stride) {
    if (DrsViewport::Active()) {
        DrsViewport::BeforeDraw(cmdbuf);
    }
    if (Frames::FullCaptureEnabled() && Frames::DrawIndirect(cmdbuf, true, draw_count)) {
        return;
    }
    Device(cmdbuf).cmd_draw_indexed_indirect(cmdbuf, buffer, offset, draw_count, stride);
}

VKAPI_ATTR void VKAPI_CALL CmdDrawIndirectCount(VkCommandBuffer cmdbuf, VkBuffer buffer,
                                                VkDeviceSize offset, VkBuffer count_buffer,
                                                VkDeviceSize count_offset, uint32_t max_count,
                                                uint32_t stride) {
    if (DrsViewport::Active()) {
        DrsViewport::BeforeDraw(cmdbuf);
    }
    if (Frames::Enabled() && Frames::DrawIndirectCount(cmdbuf, false)) {
        return;
    }
    Device(cmdbuf).cmd_draw_indirect_count(cmdbuf, buffer, offset, count_buffer, count_offset,
                                           max_count, stride);
}

VKAPI_ATTR void VKAPI_CALL CmdDrawIndexedIndirectCount(VkCommandBuffer cmdbuf, VkBuffer buffer,
                                                       VkDeviceSize offset,
                                                       VkBuffer count_buffer,
                                                       VkDeviceSize count_offset,
                                                       uint32_t max_count, uint32_t stride) {
    if (DrsViewport::Active()) {
        DrsViewport::BeforeDraw(cmdbuf);
    }
    if (Frames::Enabled() && Frames::DrawIndirectCount(cmdbuf, true)) {
        return;
    }
    Device(cmdbuf).cmd_draw_indexed_indirect_count(cmdbuf, buffer, offset, count_buffer,
                                                   count_offset, max_count, stride);
}

VKAPI_ATTR void VKAPI_CALL CmdDrawIndirectCountKHR(VkCommandBuffer cmdbuf, VkBuffer buffer,
                                                   VkDeviceSize offset, VkBuffer count_buffer,
                                                   VkDeviceSize count_offset, uint32_t max_count,
                                                   uint32_t stride) {
    if (DrsViewport::Active()) {
        DrsViewport::BeforeDraw(cmdbuf);
    }
    if (Frames::Enabled() && Frames::DrawIndirectCount(cmdbuf, false)) {
        return;
    }
    Device(cmdbuf).cmd_draw_indirect_count_khr(cmdbuf, buffer, offset, count_buffer,
                                               count_offset, max_count, stride);
}

VKAPI_ATTR void VKAPI_CALL CmdDrawIndexedIndirectCountKHR(VkCommandBuffer cmdbuf, VkBuffer buffer,
                                                          VkDeviceSize offset,
                                                          VkBuffer count_buffer,
                                                          VkDeviceSize count_offset,
                                                          uint32_t max_count, uint32_t stride) {
    if (DrsViewport::Active()) {
        DrsViewport::BeforeDraw(cmdbuf);
    }
    if (Frames::Enabled() && Frames::DrawIndirectCount(cmdbuf, true)) {
        return;
    }
    Device(cmdbuf).cmd_draw_indexed_indirect_count_khr(cmdbuf, buffer, offset, count_buffer,
                                                       count_offset, max_count, stride);
}

VKAPI_ATTR void VKAPI_CALL CmdDispatch(VkCommandBuffer cmdbuf, uint32_t group_x,
                                       uint32_t group_y, uint32_t group_z) {
    const bool was_drs =
        DrsViewport::Active() && DrsViewport::AdjustDispatch(cmdbuf, &group_x, &group_y, &group_z);
    if (Frames::Enabled() && Frames::Dispatch(cmdbuf, group_x, group_y, group_z)) {
        if (DrsViewport::Active()) {
            DrsViewport::AfterDispatch(cmdbuf, was_drs);
        }
        return; // a frame plugin replaced this dispatch
    }
    Device(cmdbuf).cmd_dispatch(cmdbuf, group_x, group_y, group_z);
    if (DrsViewport::Active()) {
        DrsViewport::AfterDispatch(cmdbuf, was_drs);
    }
}

VKAPI_ATTR void VKAPI_CALL CmdDispatchIndirect(VkCommandBuffer cmdbuf, VkBuffer buffer,
                                               VkDeviceSize offset) {
    if (Frames::Enabled() && Frames::DispatchIndirect(cmdbuf)) {
        return;
    }
    Device(cmdbuf).cmd_dispatch_indirect(cmdbuf, buffer, offset);
}

VKAPI_ATTR void VKAPI_CALL CmdTraceRaysKHR(
    VkCommandBuffer cmdbuf,
    const VkStridedDeviceAddressRegionKHR* raygen_shader_binding_table,
    const VkStridedDeviceAddressRegionKHR* miss_shader_binding_table,
    const VkStridedDeviceAddressRegionKHR* hit_shader_binding_table,
    const VkStridedDeviceAddressRegionKHR* callable_shader_binding_table,
    uint32_t width, uint32_t height, uint32_t depth) {
    if (Frames::Enabled() && Frames::TraceRays(cmdbuf, width, height, depth)) {
        return;
    }
    const PFN_vkCmdTraceRaysKHR next = Device(cmdbuf).cmd_trace_rays_khr;
    if (next != nullptr) {
        next(cmdbuf, raygen_shader_binding_table, miss_shader_binding_table,
             hit_shader_binding_table, callable_shader_binding_table, width, height, depth);
    }
}

VKAPI_ATTR void VKAPI_CALL CmdTraceRaysIndirectKHR(
    VkCommandBuffer cmdbuf,
    const VkStridedDeviceAddressRegionKHR* raygen_shader_binding_table,
    const VkStridedDeviceAddressRegionKHR* miss_shader_binding_table,
    const VkStridedDeviceAddressRegionKHR* hit_shader_binding_table,
    const VkStridedDeviceAddressRegionKHR* callable_shader_binding_table,
    VkDeviceAddress indirect_device_address) {
    if (Frames::Enabled() && Frames::TraceRaysIndirect(cmdbuf)) {
        return;
    }
    const PFN_vkCmdTraceRaysIndirectKHR next = Device(cmdbuf).cmd_trace_rays_indirect_khr;
    if (next != nullptr) {
        next(cmdbuf, raygen_shader_binding_table, miss_shader_binding_table,
             hit_shader_binding_table, callable_shader_binding_table, indirect_device_address);
    }
}

VKAPI_ATTR void VKAPI_CALL CmdTraceRaysIndirect2KHR(
    VkCommandBuffer cmdbuf, VkDeviceAddress indirect_device_address) {
    if (Frames::Enabled() && Frames::TraceRaysIndirect(cmdbuf)) {
        return;
    }
    const PFN_vkCmdTraceRaysIndirect2KHR next = Device(cmdbuf).cmd_trace_rays_indirect2_khr;
    if (next != nullptr) {
        next(cmdbuf, indirect_device_address);
    }
}

VKAPI_ATTR void VKAPI_CALL CmdSetViewport(VkCommandBuffer cmdbuf, uint32_t first_viewport,
                                          uint32_t viewport_count, const VkViewport* viewports) {
    if (Frames::FullCaptureEnabled()) {
        Frames::SetViewport(cmdbuf, first_viewport, viewport_count, viewports);
    }
    if (DrsViewport::Active()) {
        DrsViewport::CmdSetViewport(cmdbuf, first_viewport, viewport_count, viewports);
        return;
    }
    if (SwapchainUpscale::Active()) {
        SwapchainUpscale::CmdSetViewport(cmdbuf, first_viewport, viewport_count, viewports);
        return;
    }
    Device(cmdbuf).cmd_set_viewport(cmdbuf, first_viewport, viewport_count, viewports);
}

VKAPI_ATTR void VKAPI_CALL CmdSetScissor(VkCommandBuffer cmdbuf, uint32_t first_scissor,
                                         uint32_t scissor_count, const VkRect2D* scissors) {
    if (Frames::FullCaptureEnabled()) {
        Frames::SetScissor(cmdbuf, first_scissor, scissor_count, scissors);
    }
    if (DrsViewport::Active()) {
        DrsViewport::CmdSetScissor(cmdbuf, first_scissor, scissor_count, scissors);
        return;
    }
    if (SwapchainUpscale::Active()) {
        SwapchainUpscale::CmdSetScissor(cmdbuf, first_scissor, scissor_count, scissors);
        return;
    }
    Device(cmdbuf).cmd_set_scissor(cmdbuf, first_scissor, scissor_count, scissors);
}

VKAPI_ATTR void VKAPI_CALL CmdSetViewportWithCount(VkCommandBuffer cmdbuf, uint32_t viewport_count,
                                                   const VkViewport* viewports) {
    if (Frames::FullCaptureEnabled()) {
        Frames::SetViewport(cmdbuf, 0, viewport_count, viewports);
    }
    if (DrsViewport::Active()) {
        DrsViewport::CmdSetViewportWithCount(cmdbuf, viewport_count, viewports, false);
        return;
    }
    if (SwapchainUpscale::Active()) {
        SwapchainUpscale::CmdSetViewportWithCount(cmdbuf, viewport_count, viewports, false);
        return;
    }
    Device(cmdbuf).cmd_set_viewport_with_count(cmdbuf, viewport_count, viewports);
}

VKAPI_ATTR void VKAPI_CALL CmdSetViewportWithCountEXT(VkCommandBuffer cmdbuf,
                                                      uint32_t viewport_count,
                                                      const VkViewport* viewports) {
    if (Frames::FullCaptureEnabled()) {
        Frames::SetViewport(cmdbuf, 0, viewport_count, viewports);
    }
    if (DrsViewport::Active()) {
        DrsViewport::CmdSetViewportWithCount(cmdbuf, viewport_count, viewports, true);
        return;
    }
    if (SwapchainUpscale::Active()) {
        SwapchainUpscale::CmdSetViewportWithCount(cmdbuf, viewport_count, viewports, true);
        return;
    }
    Device(cmdbuf).cmd_set_viewport_with_count_ext(cmdbuf, viewport_count, viewports);
}

VKAPI_ATTR void VKAPI_CALL CmdSetScissorWithCount(VkCommandBuffer cmdbuf, uint32_t scissor_count,
                                                  const VkRect2D* scissors) {
    if (Frames::FullCaptureEnabled()) {
        Frames::SetScissor(cmdbuf, 0, scissor_count, scissors);
    }
    if (DrsViewport::Active()) {
        DrsViewport::CmdSetScissorWithCount(cmdbuf, scissor_count, scissors, false);
        return;
    }
    if (SwapchainUpscale::Active()) {
        SwapchainUpscale::CmdSetScissorWithCount(cmdbuf, scissor_count, scissors, false);
        return;
    }
    Device(cmdbuf).cmd_set_scissor_with_count(cmdbuf, scissor_count, scissors);
}

VKAPI_ATTR void VKAPI_CALL CmdSetScissorWithCountEXT(VkCommandBuffer cmdbuf,
                                                     uint32_t scissor_count,
                                                     const VkRect2D* scissors) {
    if (Frames::FullCaptureEnabled()) {
        Frames::SetScissor(cmdbuf, 0, scissor_count, scissors);
    }
    if (DrsViewport::Active()) {
        DrsViewport::CmdSetScissorWithCount(cmdbuf, scissor_count, scissors, true);
        return;
    }
    if (SwapchainUpscale::Active()) {
        SwapchainUpscale::CmdSetScissorWithCount(cmdbuf, scissor_count, scissors, true);
        return;
    }
    Device(cmdbuf).cmd_set_scissor_with_count_ext(cmdbuf, scissor_count, scissors);
}

VKAPI_ATTR void VKAPI_CALL CmdPipelineBarrier(
    VkCommandBuffer cmdbuf, VkPipelineStageFlags src_stage_mask,
    VkPipelineStageFlags dst_stage_mask, VkDependencyFlags dependency_flags,
    uint32_t memory_barrier_count, const VkMemoryBarrier* memory_barriers,
    uint32_t buffer_memory_barrier_count, const VkBufferMemoryBarrier* buffer_memory_barriers,
    uint32_t image_memory_barrier_count, const VkImageMemoryBarrier* image_memory_barriers) {
    if (Frames::FullCaptureEnabled()) {
        Frames::ImageBarriers(image_memory_barrier_count, image_memory_barriers);
    }
    if (DrsViewport::Active() && image_memory_barrier_count > 0) {
        DrsViewport::NotePipelineBarrier(cmdbuf, image_memory_barrier_count, image_memory_barriers);
    }
    if (SwapchainUpscale::Active() && image_memory_barrier_count > 0 &&
        image_memory_barriers != nullptr) {
        std::vector<VkImageMemoryBarrier> copies(image_memory_barriers,
                                                 image_memory_barriers + image_memory_barrier_count);
        SwapchainUpscale::NotePipelineBarrier(cmdbuf, image_memory_barrier_count, copies.data());
        Device(cmdbuf).cmd_pipeline_barrier(cmdbuf, src_stage_mask, dst_stage_mask, dependency_flags,
                                            memory_barrier_count, memory_barriers,
                                            buffer_memory_barrier_count, buffer_memory_barriers,
                                            image_memory_barrier_count, copies.data());
        return;
    }
    Device(cmdbuf).cmd_pipeline_barrier(cmdbuf, src_stage_mask, dst_stage_mask, dependency_flags,
                                        memory_barrier_count, memory_barriers,
                                        buffer_memory_barrier_count, buffer_memory_barriers,
                                        image_memory_barrier_count, image_memory_barriers);
}

void DispatchPipelineBarrier2(VkCommandBuffer cmdbuf, const VkDependencyInfo* dependency_info,
                            PFN_vkCmdPipelineBarrier2 next_fn) {
    if (dependency_info != nullptr) {
        if (Frames::FullCaptureEnabled()) {
            Frames::ImageBarriers2(dependency_info->imageMemoryBarrierCount,
                                   dependency_info->pImageMemoryBarriers);
        }
        if (DrsViewport::Active()) {
            DrsViewport::NotePipelineBarrier2(cmdbuf, dependency_info);
        }
        if (SwapchainUpscale::Active()) {
            VkDependencyInfo rewritten = *dependency_info;
            std::vector<VkImageMemoryBarrier2> barriers;
            if (SwapchainUpscale::RewriteDependencyInfo(&rewritten, &barriers)) {
                next_fn(cmdbuf, &rewritten);
                return;
            }
        }
    }
    next_fn(cmdbuf, dependency_info);
}

VKAPI_ATTR void VKAPI_CALL CmdPipelineBarrier2(VkCommandBuffer cmdbuf,
                                               const VkDependencyInfo* dependency_info) {
    DispatchPipelineBarrier2(cmdbuf, dependency_info, Device(cmdbuf).cmd_pipeline_barrier2);
}

VKAPI_ATTR void VKAPI_CALL CmdPipelineBarrier2KHR(VkCommandBuffer cmdbuf,
                                                  const VkDependencyInfo* dependency_info) {
    DispatchPipelineBarrier2(cmdbuf, dependency_info, Device(cmdbuf).cmd_pipeline_barrier2_khr);
}

VKAPI_ATTR void VKAPI_CALL CmdUpdateBuffer(VkCommandBuffer cmdbuf, VkBuffer dst_buffer,
                                           VkDeviceSize dst_offset, VkDeviceSize data_size,
                                           const void* data) {
    const auto update = Device(cmdbuf).cmd_update_buffer;
    if (update == nullptr) {
        return;
    }
    if (Frames::Recording()) {
        // The camera UBO may be updated through a transfer command and never mapped on the host;
        // copy the bytes now, the buffer contents are not readable at pass-record time.
        FramePipeline::Synthesized::NoteCmdUpdateBuffer(Device(cmdbuf).device, dst_buffer,
                                                        dst_offset, data, data_size);
    }
    update(cmdbuf, dst_buffer, dst_offset, data_size, data);
}

VKAPI_ATTR VkResult VKAPI_CALL BeginCommandBuffer(VkCommandBuffer cmdbuf,
                                                  const VkCommandBufferBeginInfo* info) {
    const VkResult result = Device(cmdbuf).begin_command_buffer(cmdbuf, info);
    if (result == VK_SUCCESS) {
        if (Frames::Enabled()) {
            Frames::BeginCommandBuffer(cmdbuf);
        }
        if (DrsViewport::Active()) {
            DrsViewport::BeginCommandBuffer(cmdbuf);
        }
        if (SwapchainUpscale::Active()) {
            SwapchainUpscale::BeginCommandBuffer(cmdbuf);
        }
        DrsHeap::BeginCommandBuffer(cmdbuf);
    }
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL EndCommandBuffer(VkCommandBuffer cmdbuf) {
    if (DrsViewport::Active()) {
        DrsViewport::EndCommandBuffer(cmdbuf);
    }
    return Device(cmdbuf).end_command_buffer(cmdbuf);
}

VKAPI_ATTR VkResult VKAPI_CALL ResetCommandBuffer(VkCommandBuffer cmdbuf,
                                                  VkCommandBufferResetFlags flags) {
    const VkResult result = Device(cmdbuf).reset_command_buffer(cmdbuf, flags);
    if (result == VK_SUCCESS) {
        if (Frames::Enabled()) {
            Frames::ResetCommandBuffer(cmdbuf);
        }
        if (DrsViewport::Active()) {
            DrsViewport::ResetCommandBuffer(cmdbuf);
        }
        if (SwapchainUpscale::Active()) {
            SwapchainUpscale::ResetCommandBuffer(cmdbuf);
        }
        DrsHeap::ResetCommandBuffer(cmdbuf);
    }
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL AllocateCommandBuffers(VkDevice device,
                                                      const VkCommandBufferAllocateInfo* info,
                                                      VkCommandBuffer* buffers) {
    const VkResult result = Device(device).allocate_command_buffers(device, info, buffers);
    if (result == VK_SUCCESS && info != nullptr && buffers != nullptr) {
        if (Frames::Enabled()) {
            Frames::NoteCommandBuffers(info->commandPool, info->commandBufferCount, buffers);
        }
        if (DrsViewport::Active()) {
            DrsViewport::NoteCommandBuffers(info->commandPool, info->commandBufferCount, buffers);
        }
        if (SwapchainUpscale::Active()) {
            SwapchainUpscale::NoteCommandBuffers(info->commandPool, info->commandBufferCount,
                                                 buffers);
        }
        DrsHeap::NoteCommandBuffers(info->commandPool, info->commandBufferCount, buffers);
    }
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL ResetCommandPool(VkDevice device, VkCommandPool pool,
                                                VkCommandPoolResetFlags flags) {
    const VkResult result = Device(device).reset_command_pool(device, pool, flags);
    if (result == VK_SUCCESS) {
        if (Frames::Enabled()) {
            Frames::ResetCommandPool(pool);
        }
        if (DrsViewport::Active()) {
            DrsViewport::ResetCommandPool(pool);
        }
        if (SwapchainUpscale::Active()) {
            SwapchainUpscale::ResetCommandPool(pool);
        }
        DrsHeap::ResetCommandPool(pool);
    }
    return result;
}

VKAPI_ATTR void VKAPI_CALL DestroyCommandPool(VkDevice device, VkCommandPool pool,
                                              const VkAllocationCallbacks* allocator) {
    if (Frames::Enabled()) {
        Frames::ForgetCommandPool(pool);
    }
    if (DrsViewport::Active()) {
        DrsViewport::ForgetCommandPool(pool);
    }
    if (SwapchainUpscale::Active()) {
        SwapchainUpscale::ForgetCommandPool(pool);
    }
    DrsHeap::ForgetCommandPool(pool);
    Device(device).destroy_command_pool(device, pool, allocator);
}

VKAPI_ATTR void VKAPI_CALL FreeCommandBuffers(VkDevice device, VkCommandPool pool, uint32_t count,
                                              const VkCommandBuffer* buffers) {
    if (Frames::Enabled() && buffers != nullptr) {
        Frames::ReleaseCommandBuffers(pool, count, buffers);
    }
    if (DrsViewport::Active() && buffers != nullptr) {
        DrsViewport::ReleaseCommandBuffers(pool, count, buffers);
    }
    if (SwapchainUpscale::Active() && buffers != nullptr) {
        SwapchainUpscale::ReleaseCommandBuffers(pool, count, buffers);
    }
    if (buffers != nullptr) {
        DrsHeap::ReleaseCommandBuffers(pool, count, buffers);
    }
    Device(device).free_command_buffers(device, pool, count, buffers);
}

VKAPI_ATTR void VKAPI_CALL GetDeviceQueue(VkDevice device, uint32_t queue_family_index,
                                          uint32_t queue_index, VkQueue* queue) {
    if (Device(device).get_device_queue != nullptr) {
        Device(device).get_device_queue(device, queue_family_index, queue_index, queue);
    }
    if (queue != nullptr && *queue != VK_NULL_HANDLE) {
        Overlay::NoteQueue(*queue, device, queue_family_index);
        if (SwapchainUpscale::Active()) {
            SwapchainUpscale::NoteQueue(*queue, queue_family_index);
        }
    }
}

VKAPI_ATTR void VKAPI_CALL GetDeviceQueue2(VkDevice device, const VkDeviceQueueInfo2* queue_info,
                                           VkQueue* queue) {
    if (Device(device).get_device_queue2 != nullptr) {
        Device(device).get_device_queue2(device, queue_info, queue);
    }
    if (queue != nullptr && *queue != VK_NULL_HANDLE && queue_info != nullptr) {
        Overlay::NoteQueue(*queue, device, queue_info->queueFamilyIndex);
        if (SwapchainUpscale::Active()) {
            SwapchainUpscale::NoteQueue(*queue, queue_info->queueFamilyIndex);
        }
    }
}

VKAPI_ATTR VkResult VKAPI_CALL CreateSwapchainKHR(VkDevice device,
                                                  const VkSwapchainCreateInfoKHR* info,
                                                  const VkAllocationCallbacks* allocator,
                                                  VkSwapchainKHR* swapchain) {
    if (SwapchainUpscale::Active()) {
        const VkResult result =
            SwapchainUpscale::CreateSwapchainKHR(device, info, allocator, swapchain);
        if (result == VK_SUCCESS && info != nullptr && DrsViewport::Active()) {
            DrsViewport::NoteSwapchain(device, info->imageExtent.width, info->imageExtent.height);
        }
        return result;
    }
    const VkResult result = Device(device).create_swapchain(device, info, allocator, swapchain);
    if (result == VK_SUCCESS) {
        if (Frames::Enabled()) {
            Frames::NoteSwapchain(*swapchain, info);
        }
        Overlay::NoteSwapchain(device, info, *swapchain);
        if (info != nullptr && DrsViewport::Active()) {
            DrsViewport::NoteSwapchain(device, info->imageExtent.width, info->imageExtent.height);
        }
    }
    return result;
}

VKAPI_ATTR void VKAPI_CALL DestroySwapchainKHR(VkDevice device, VkSwapchainKHR swapchain,
                                               const VkAllocationCallbacks* allocator) {
    // Overlay views/framebuffers/semaphores point at the app's swapchain images: destroy them
    // while the images are still alive, before SwapchainUpscale tears the real swapchain down.
    Overlay::ForgetSwapchain(device, swapchain);
    if (SwapchainUpscale::Active()) {
        SwapchainUpscale::DestroySwapchainKHR(device, swapchain, allocator);
        return;
    }
    if (Frames::Enabled()) {
        Frames::ForgetSwapchain(swapchain);
    }
    Device(device).destroy_swapchain(device, swapchain, allocator);
}

VKAPI_ATTR VkResult VKAPI_CALL GetSwapchainImagesKHR(VkDevice device, VkSwapchainKHR swapchain,
                                                     uint32_t* count, VkImage* images) {
    if (SwapchainUpscale::Active()) {
        return SwapchainUpscale::GetSwapchainImagesKHR(device, swapchain, count, images);
    }
    const VkResult result = Device(device).get_swapchain_images(device, swapchain, count, images);
    if (result == VK_SUCCESS && images != nullptr && count != nullptr) {
        if (Frames::Enabled()) {
            Frames::NoteSwapchainImages(swapchain, *count, images);
        }
        Overlay::NoteSwapchainImages(swapchain, *count, images);
    }
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL CreateImage(VkDevice device, const VkImageCreateInfo* info,
                                           const VkAllocationCallbacks* allocator,
                                           VkImage* image) {
    VkImageCreateInfo modified = info != nullptr ? *info : VkImageCreateInfo{};
    const VkImageCreateInfo* actual_info = info;
    if (info != nullptr && DrsViewport::Active()) {
        DrsViewport::AdjustImageCreateInfo(device, &modified);
        actual_info = &modified;
    }
    const VkResult result = Device(device).create_image(device, actual_info, allocator, image);
    if (result == VK_SUCCESS) {
        if (Frames::Enabled()) {
            Frames::NoteImage(*image, actual_info);
        }
        if (DrsViewport::Active()) {
            DrsViewport::NoteImage(device, *image, actual_info);
        }
    }
    return result;
}

VKAPI_ATTR void VKAPI_CALL DestroyImage(VkDevice device, VkImage image,
                                        const VkAllocationCallbacks* allocator) {
    if (Frames::Enabled()) {
        Frames::ForgetImage(image);
    }
    if (DrsViewport::Active()) {
        DrsViewport::ForgetImage(device, image);
    }
    // The descriptor-hash prefilter outlives DRS activity: it classifies images while the
    // upscaler is on and can be cleared while it is off, so a recycled VkImage handle must not
    // inherit a stale "never a DRS target" tag. ForgetImage exits cheaply without heap state.
    DrsHeap::ForgetImage(device, image);
    Device(device).destroy_image(device, image, allocator);
}

VKAPI_ATTR void VKAPI_CALL UpdateDescriptorSets(VkDevice device, uint32_t write_count,
                                                const VkWriteDescriptorSet* writes,
                                                uint32_t copy_count,
                                                const VkCopyDescriptorSet* copies) {
    Device(device).update_descriptor_sets(device, write_count, writes, copy_count, copies);
    if (Frames::Enabled()) {
        if (writes != nullptr) {
            Frames::NoteDescriptorWrites(device, write_count, writes);
        }
        // vkUpdateDescriptorSets copies run after the writes; a copied binding is as real as a
        // written one (DXVK/vkd3d-proton use copies to duplicate per-frame set state).
        if (copies != nullptr) {
            Frames::CopyDescriptorSets(device, copy_count, copies);
        }
    }
}

void NoteTemplateUpdate(VkDevice device, VkDescriptorSet set,
                        VkDescriptorUpdateTemplate descriptor_template, const void* data) {
    if (!Frames::Enabled()) {
        return;
    }
    std::shared_ptr<const std::vector<Descriptors::UpdateTemplateEntry>> entries =
        Descriptors::UpdateTemplate(descriptor_template);
    if (entries == nullptr) {
        // A template the layer did not create (or a push-descriptor template): the bindings the
        // game just overwrote must not stay in the contract.
        Frames::ForgetDescriptorSet(set);
        return;
    }
    Frames::NoteDescriptorTemplateUpdate(device, set, entries->data(), entries->size(), data);
}

VKAPI_ATTR void VKAPI_CALL UpdateDescriptorSetWithTemplate(VkDevice device,
                                                           VkDescriptorSet set,
                                                           VkDescriptorUpdateTemplate descriptor_template,
                                                           const void* data) {
    const auto update = Device(device).update_descriptor_set_with_template;
    if (update == nullptr) {
        return;
    }
    update(device, set, descriptor_template, data);
    NoteTemplateUpdate(device, set, descriptor_template, data);
}

VKAPI_ATTR void VKAPI_CALL UpdateDescriptorSetWithTemplateKHR(
    VkDevice device, VkDescriptorSet set, VkDescriptorUpdateTemplate descriptor_template,
    const void* data) {
    const auto update = Device(device).update_descriptor_set_with_template_khr;
    if (update == nullptr) {
        return;
    }
    update(device, set, descriptor_template, data);
    NoteTemplateUpdate(device, set, descriptor_template, data);
}

VKAPI_ATTR VkResult VKAPI_CALL CreateDescriptorUpdateTemplate(
    VkDevice device, const VkDescriptorUpdateTemplateCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkDescriptorUpdateTemplate* descriptor_template) {
    const auto create = Device(device).create_descriptor_update_template;
    if (create == nullptr) {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    const VkResult result = create(device, info, allocator, descriptor_template);
    if (result == VK_SUCCESS && descriptor_template != nullptr && Frames::Enabled()) {
        Descriptors::NoteUpdateTemplate(device, *descriptor_template, info);
    }
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL CreateDescriptorUpdateTemplateKHR(
    VkDevice device, const VkDescriptorUpdateTemplateCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkDescriptorUpdateTemplate* descriptor_template) {
    const auto create = Device(device).create_descriptor_update_template_khr;
    if (create == nullptr) {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    const VkResult result = create(device, info, allocator, descriptor_template);
    if (result == VK_SUCCESS && descriptor_template != nullptr && Frames::Enabled()) {
        Descriptors::NoteUpdateTemplate(device, *descriptor_template, info);
    }
    return result;
}

VKAPI_ATTR void VKAPI_CALL DestroyDescriptorUpdateTemplate(
    VkDevice device, VkDescriptorUpdateTemplate descriptor_template,
    const VkAllocationCallbacks* allocator) {
    const auto destroy = Device(device).destroy_descriptor_update_template;
    if (destroy == nullptr) {
        return;
    }
    if (Frames::Enabled()) {
        Descriptors::ForgetUpdateTemplate(descriptor_template);
    }
    destroy(device, descriptor_template, allocator);
}

VKAPI_ATTR void VKAPI_CALL DestroyDescriptorUpdateTemplateKHR(
    VkDevice device, VkDescriptorUpdateTemplate descriptor_template,
    const VkAllocationCallbacks* allocator) {
    const auto destroy = Device(device).destroy_descriptor_update_template_khr;
    if (destroy == nullptr) {
        return;
    }
    if (Frames::Enabled()) {
        Descriptors::ForgetUpdateTemplate(descriptor_template);
    }
    destroy(device, descriptor_template, allocator);
}

// --- VK_EXT_descriptor_buffer ----------------------------------------------------------------
VKAPI_ATTR VkResult VKAPI_CALL CreateBuffer(VkDevice device, const VkBufferCreateInfo* info,
                                            const VkAllocationCallbacks* allocator,
                                            VkBuffer* buffer) {
    const auto create = Device(device).create_buffer;
    if (create == nullptr) {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    const VkResult result = create(device, info, allocator, buffer);
    if (result == VK_SUCCESS && buffer != nullptr) {
        DrsHeap::NoteBuffer(device, *buffer, info != nullptr ? info->size : 0);
        if (Frames::Enabled()) {
            Descriptors::NoteBuffer(device, *buffer, info);
            FramePipeline::Synthesized::NoteBuffer(device, *buffer, info != nullptr ? info->size : 0);
        }
    }
    return result;
}

VKAPI_ATTR void VKAPI_CALL DestroyBuffer(VkDevice device, VkBuffer buffer,
                                         const VkAllocationCallbacks* allocator) {
    const auto destroy = Device(device).destroy_buffer;
    if (destroy == nullptr) {
        return;
    }
    DrsHeap::ForgetBuffer(device, buffer);
    if (Frames::Enabled()) {
        Descriptors::ForgetBuffer(buffer);
        FramePipeline::Synthesized::ForgetBuffer(buffer);
    }
    destroy(device, buffer, allocator);
}

VKAPI_ATTR VkResult VKAPI_CALL BindBufferMemory(VkDevice device, VkBuffer buffer,
                                                VkDeviceMemory memory,
                                                VkDeviceSize memory_offset) {
    const auto bind = Device(device).bind_buffer_memory;
    if (bind == nullptr) {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    const VkResult result = bind(device, buffer, memory, memory_offset);
    if (result == VK_SUCCESS) {
        DrsHeap::NoteBufferMemory(device, buffer, memory, memory_offset);
        if (Frames::Enabled()) {
            Descriptors::NoteBufferMemory(buffer, memory, memory_offset);
            FramePipeline::Synthesized::NoteBufferMemory(device, buffer, memory, memory_offset);
        }
    }
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL BindBufferMemory2(VkDevice device, uint32_t count,
                                                 const VkBindBufferMemoryInfo* infos) {
    const auto bind = Device(device).bind_buffer_memory2;
    if (bind == nullptr) {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    const VkResult result = bind(device, count, infos);
    if (result == VK_SUCCESS && infos != nullptr) {
        for (uint32_t i = 0; i < count; ++i) {
            DrsHeap::NoteBufferMemory(device, infos[i].buffer, infos[i].memory,
                                      infos[i].memoryOffset);
            if (Frames::Enabled()) {
                Descriptors::NoteBufferMemory(infos[i].buffer, infos[i].memory,
                                              infos[i].memoryOffset);
                FramePipeline::Synthesized::NoteBufferMemory(device, infos[i].buffer,
                                                             infos[i].memory,
                                                             infos[i].memoryOffset);
            }
        }
    }
    return result;
}

VKAPI_ATTR VkDeviceAddress VKAPI_CALL GetBufferDeviceAddress(
    VkDevice device, const VkBufferDeviceAddressInfo* info) {
    const auto get = Device(device).get_buffer_device_address;
    if (get == nullptr) {
        return 0;
    }
    const VkDeviceAddress address = get(device, info);
    if (address != 0 && info != nullptr) {
        DrsHeap::NoteBufferAddress(device, info->buffer, address);
        if (Frames::Enabled()) {
            Descriptors::NoteBufferAddress(info->buffer, address);
        }
    }
    return address;
}

VKAPI_ATTR VkDeviceAddress VKAPI_CALL GetBufferDeviceAddressKHR(
    VkDevice device, const VkBufferDeviceAddressInfo* info) {
    const auto get = Device(device).get_buffer_device_address_khr;
    if (get == nullptr) {
        return 0;
    }
    const VkDeviceAddress address = get(device, info);
    if (address != 0 && info != nullptr) {
        DrsHeap::NoteBufferAddress(device, info->buffer, address);
        if (Frames::Enabled()) {
            Descriptors::NoteBufferAddress(info->buffer, address);
        }
    }
    return address;
}

VKAPI_ATTR VkDeviceAddress VKAPI_CALL GetBufferDeviceAddressEXT(
    VkDevice device, const VkBufferDeviceAddressInfo* info) {
    const auto get = Device(device).get_buffer_device_address_ext;
    if (get == nullptr) {
        return 0;
    }
    const VkDeviceAddress address = get(device, info);
    if (address != 0 && info != nullptr) {
        DrsHeap::NoteBufferAddress(device, info->buffer, address);
        if (Frames::Enabled()) {
            Descriptors::NoteBufferAddress(info->buffer, address);
        }
    }
    return address;
}

VKAPI_ATTR VkResult VKAPI_CALL MapMemory(VkDevice device, VkDeviceMemory memory,
                                         VkDeviceSize offset, VkDeviceSize size,
                                         VkMemoryMapFlags flags, void** data) {
    const auto map = Device(device).map_memory;
    if (map == nullptr) {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    const VkResult result = map(device, memory, offset, size, flags, data);
    if (result == VK_SUCCESS && data != nullptr && *data != nullptr) {
        DrsHeap::NoteMemoryMap(device, memory, *data, offset, size);
        if (Frames::Enabled()) {
            Descriptors::NoteMemoryMap(memory, *data, offset, size);
            FramePipeline::Synthesized::NoteMemoryMap(device, memory, *data, offset, size);
        }
    }
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL MapMemory2(VkDevice device, const VkMemoryMapInfo* info,
                                          void** data) {
    const auto map = Device(device).map_memory2;
    if (map == nullptr) {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    const VkResult result = map(device, info, data);
    if (result == VK_SUCCESS && info != nullptr && data != nullptr && *data != nullptr) {
        DrsHeap::NoteMemoryMap(device, info->memory, *data, info->offset, info->size);
        if (Frames::Enabled()) {
            Descriptors::NoteMemoryMap(info->memory, *data, info->offset, info->size);
            FramePipeline::Synthesized::NoteMemoryMap(device, info->memory, *data, info->offset, info->size);
        }
    }
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL MapMemory2KHR(VkDevice device, const VkMemoryMapInfo* info,
                                             void** data) {
    const auto map = Device(device).map_memory2_khr;
    if (map == nullptr) {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    const VkResult result = map(device, info, data);
    if (result == VK_SUCCESS && info != nullptr && data != nullptr && *data != nullptr) {
        DrsHeap::NoteMemoryMap(device, info->memory, *data, info->offset, info->size);
        if (Frames::Enabled()) {
            Descriptors::NoteMemoryMap(info->memory, *data, info->offset, info->size);
            FramePipeline::Synthesized::NoteMemoryMap(device, info->memory, *data, info->offset, info->size);
        }
    }
    return result;
}

VKAPI_ATTR void VKAPI_CALL UnmapMemory(VkDevice device, VkDeviceMemory memory) {
    const auto unmap = Device(device).unmap_memory;
    if (unmap == nullptr) {
        return;
    }
    DrsHeap::ForgetMemoryMap(device, memory);
    if (Frames::Enabled()) {
        Descriptors::ForgetMemoryMap(memory);
        FramePipeline::Synthesized::ForgetMemoryMap(memory);
    }
    unmap(device, memory);
}

VKAPI_ATTR VkResult VKAPI_CALL UnmapMemory2(VkDevice device, const VkMemoryUnmapInfo* info) {
    const auto unmap = Device(device).unmap_memory2;
    if (unmap == nullptr) {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    // Forget before the driver unmaps the pages: another thread resolving descriptor-buffer bytes
    // holds Descriptors::mutex and would otherwise read host memory that has just been released.
    if (info != nullptr) {
        DrsHeap::ForgetMemoryMap(device, info->memory);
        if (Frames::Enabled()) {
            Descriptors::ForgetMemoryMap(info->memory);
            FramePipeline::Synthesized::ForgetMemoryMap(info->memory);
        }
    }
    return unmap(device, info);
}

VKAPI_ATTR VkResult VKAPI_CALL UnmapMemory2KHR(VkDevice device, const VkMemoryUnmapInfo* info) {
    const auto unmap = Device(device).unmap_memory2_khr;
    if (unmap == nullptr) {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    if (info != nullptr) {
        DrsHeap::ForgetMemoryMap(device, info->memory);
        if (Frames::Enabled()) {
            Descriptors::ForgetMemoryMap(info->memory);
            FramePipeline::Synthesized::ForgetMemoryMap(info->memory);
        }
    }
    return unmap(device, info);
}

VKAPI_ATTR VkResult VKAPI_CALL AllocateMemory(VkDevice device,
                                              const VkMemoryAllocateInfo* info,
                                              const VkAllocationCallbacks* allocator,
                                              VkDeviceMemory* memory) {
    const auto alloc = Device(device).allocate_memory;
    if (alloc == nullptr) {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    const VkResult result = alloc(device, info, allocator, memory);
    if (result == VK_SUCCESS && info != nullptr && memory != nullptr && *memory != VK_NULL_HANDLE &&
        Frames::Enabled()) {
        const DeviceData& d = Device(device);
        FramePipeline::Synthesized::NoteMemoryAllocation(device, *memory, info->memoryTypeIndex,
                                                         d.physical, d.instance, d.next_gipa);
    }
    return result;
}

VKAPI_ATTR void VKAPI_CALL FreeMemory(VkDevice device, VkDeviceMemory memory,
                                      const VkAllocationCallbacks* allocator) {
    const auto free = Device(device).free_memory;
    if (free == nullptr) {
        return;
    }
    // Vulkan implicitly unmaps a still-mapped VkDeviceMemory on vkFreeMemory; the tracked host
    // pointer would dangle afterwards.
    DrsHeap::ForgetMemoryMap(device, memory);
    if (Frames::Enabled()) {
        Descriptors::ForgetMemoryMap(memory);
        FramePipeline::Synthesized::ForgetMemoryMap(memory);
        FramePipeline::Synthesized::ForgetMemoryAllocation(memory);
    }
    free(device, memory, allocator);
}

VKAPI_ATTR VkResult VKAPI_CALL CreateDescriptorSetLayout(
    VkDevice device, const VkDescriptorSetLayoutCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkDescriptorSetLayout* set_layout) {
    const auto create = Device(device).create_descriptor_set_layout;
    if (create == nullptr) {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    const VkResult result = create(device, info, allocator, set_layout);
    if (result == VK_SUCCESS && set_layout != nullptr && Frames::Enabled()) {
        Descriptors::NoteDescriptorSetLayout(device, *set_layout, info);
    }
    return result;
}

VKAPI_ATTR void VKAPI_CALL DestroyDescriptorSetLayout(VkDevice device,
                                                      VkDescriptorSetLayout set_layout,
                                                      const VkAllocationCallbacks* allocator) {
    const auto destroy = Device(device).destroy_descriptor_set_layout;
    if (destroy == nullptr) {
        return;
    }
    if (Frames::Enabled()) {
        Descriptors::ForgetDescriptorSetLayout(set_layout);
    }
    destroy(device, set_layout, allocator);
}

VKAPI_ATTR VkResult VKAPI_CALL CreatePipelineLayout(VkDevice device,
                                                    const VkPipelineLayoutCreateInfo* info,
                                                    const VkAllocationCallbacks* allocator,
                                                    VkPipelineLayout* pipeline_layout) {
    const auto create = Device(device).create_pipeline_layout;
    if (create == nullptr) {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    const VkResult result = create(device, info, allocator, pipeline_layout);
    if (result == VK_SUCCESS && pipeline_layout != nullptr && Frames::Enabled()) {
        Descriptors::NotePipelineLayout(device, *pipeline_layout, info);
    }
    return result;
}

VKAPI_ATTR void VKAPI_CALL DestroyPipelineLayout(VkDevice device,
                                                 VkPipelineLayout pipeline_layout,
                                                 const VkAllocationCallbacks* allocator) {
    const auto destroy = Device(device).destroy_pipeline_layout;
    if (destroy == nullptr) {
        return;
    }
    if (Frames::Enabled()) {
        Descriptors::ForgetPipelineLayout(pipeline_layout);
    }
    destroy(device, pipeline_layout, allocator);
}

VKAPI_ATTR void VKAPI_CALL GetDescriptorEXT(VkDevice device,
                                            const VkDescriptorGetInfoEXT* info, size_t data_size,
                                            void* descriptor) {
    const auto get = Device(device).get_descriptor_ext;
    if (get == nullptr) {
        return;
    }
    get(device, info, data_size, descriptor);
    Frames::NoteDescriptorBufferGetDescriptor();
    if (Descriptors::StatsEnabled()) {
        Descriptors::NoteGetDescriptor(info != nullptr ? info->type : VK_DESCRIPTOR_TYPE_MAX_ENUM);
    }
    if (!Frames::Enabled() || Frames::Finished() || info == nullptr || descriptor == nullptr ||
        data_size == 0) {
        return;
    }
    VkImageView view = VK_NULL_HANDLE;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    const VkDescriptorImageInfo* image = nullptr;
    switch (info->type) {
    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
    case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
    case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
        image = info->data.pSampledImage;
        break;
    case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
        image = info->data.pCombinedImageSampler;
        break;
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
        if (info->data.pUniformBuffer != nullptr) {
            Descriptors::NoteUniformDescriptor(info->type, descriptor, data_size,
                                               info->data.pUniformBuffer->address,
                                               info->data.pUniformBuffer->range);
        }
        return;
    default:
        break;
    }
    if (image != nullptr) {
        view = image->imageView;
        layout = image->imageLayout;
    }
    Descriptors::NoteDescriptor(info->type, descriptor, data_size, view, layout);
}

#ifdef VK_EXT_descriptor_heap
VKAPI_ATTR VkResult VKAPI_CALL WriteResourceDescriptorsEXT(
    VkDevice device, uint32_t resource_count, const VkResourceDescriptorInfoEXT* resources,
    const VkHostAddressRangeEXT* descriptors) {
    const auto write = Device(device).write_resource_descriptors_ext;
    if (write == nullptr) {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    const VkResult result = write(device, resource_count, resources, descriptors);
    if (result == VK_SUCCESS && DrsViewport::Active()) {
        if (!DrsPerf::HeapFast() && !DrsHeap::HeapMode(device)) {
            return result;
        }
        DrsHeap::NoteWrittenResourceDescriptors(device, resource_count, resources, descriptors);
    }
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL WriteSamplerDescriptorsEXT(
    VkDevice device, uint32_t sampler_count, const VkSamplerCreateInfo* samplers,
    const VkHostAddressRangeEXT* descriptors) {
    const auto write = Device(device).write_sampler_descriptors_ext;
    if (write == nullptr) {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    return write(device, sampler_count, samplers, descriptors);
}

VKAPI_ATTR void VKAPI_CALL CmdBindResourceHeapEXT(VkCommandBuffer command_buffer,
                                                  const VkBindHeapInfoEXT* bind_info) {
    const DeviceData& d = Device(command_buffer);
    if (d.cmd_bind_resource_heap_ext != nullptr) {
        d.cmd_bind_resource_heap_ext(command_buffer, bind_info);
    }
    if (DrsPerf::FastActive()) {
        DrsHeap::NoteBindResourceHeapFast(d.device, command_buffer, bind_info);
    } else {
        DrsHeap::NoteBindResourceHeap(command_buffer, bind_info);
    }
}

VKAPI_ATTR void VKAPI_CALL CmdBindSamplerHeapEXT(VkCommandBuffer command_buffer,
                                                 const VkBindHeapInfoEXT* bind_info) {
    const DeviceData& d = Device(command_buffer);
    if (d.cmd_bind_sampler_heap_ext != nullptr) {
        d.cmd_bind_sampler_heap_ext(command_buffer, bind_info);
    }
    if (DrsPerf::FastActive()) {
        DrsHeap::NoteBindSamplerHeapFast(d.device, command_buffer, bind_info);
    } else {
        DrsHeap::NoteBindSamplerHeap(command_buffer, bind_info);
    }
}

VKAPI_ATTR void VKAPI_CALL CmdPushDataEXT(VkCommandBuffer command_buffer,
                                          const VkPushDataInfoEXT* push_data_info) {
    const DeviceData& d = Device(command_buffer);
    if (d.cmd_push_data_ext != nullptr) {
        d.cmd_push_data_ext(command_buffer, push_data_info);
    }
    if (DrsPerf::FastActive()) {
        DrsHeap::NotePushDataFast(d.device, d.cmd_push_data_ext, command_buffer, push_data_info);
    } else {
        DrsHeap::NotePushData(command_buffer, push_data_info);
    }
}
#endif

VKAPI_ATTR void VKAPI_CALL CmdBindDescriptorBuffersEXT(
    VkCommandBuffer command_buffer, uint32_t count,
    const VkDescriptorBufferBindingInfoEXT* bindings) {
    const auto bind = Device(command_buffer).cmd_bind_descriptor_buffers_ext;
    if (bind == nullptr) {
        return;
    }
    bind(command_buffer, count, bindings);
    if (Frames::Recording()) {
        Descriptors::BindDescriptorBuffers(command_buffer, count, bindings);
        // A new descriptor buffer changes what every bound set reads: invalidate the cached
        // DRS binding mask so the next draw re-resolves it.
        DrsViewport::OnBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS);
    }
}

VKAPI_ATTR void VKAPI_CALL CmdSetDescriptorBufferOffsetsEXT(
    VkCommandBuffer command_buffer, VkPipelineBindPoint bind_point, VkPipelineLayout layout,
    uint32_t first_set, uint32_t set_count, const uint32_t* buffer_indices,
    const VkDeviceSize* offsets) {
    const auto set_offsets = Device(command_buffer).cmd_set_descriptor_buffer_offsets_ext;
    if (set_offsets == nullptr) {
        return;
    }
    set_offsets(command_buffer, bind_point, layout, first_set, set_count, buffer_indices, offsets);
    Frames::NoteDescriptorBufferSetOffsets();
    if (Frames::Recording()) {
        Descriptors::SetDescriptorBufferOffsets(command_buffer, bind_point, layout, first_set,
                                                set_count, buffer_indices, offsets);
        DrsViewport::OnBindDescriptorSets(command_buffer, bind_point);
    }
}

/// Calls `emit` for every bind point a Vulkan 1.4 descriptor command's stage mask covers. Vulkan
/// defines a mask that spans several bind points as one command per affected bind point;
/// VK_SHADER_STAGE_ALL includes all of them, so deriving a single point would leave the other
/// bind points with the previous set/offset state. Any stage that is neither compute nor ray
/// tracing belongs to the graphics bind point (task/mesh/subpass stages included).
template <typename Emit>
void ForEachBindPointOfStages(VkShaderStageFlags stages, Emit&& emit) {
    constexpr VkShaderStageFlags ray_stages =
        VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR |
        VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR |
        VK_SHADER_STAGE_INTERSECTION_BIT_KHR | VK_SHADER_STAGE_CALLABLE_BIT_KHR;
    if ((stages & ~(VK_SHADER_STAGE_COMPUTE_BIT | ray_stages)) != 0) {
        emit(VK_PIPELINE_BIND_POINT_GRAPHICS);
    }
    if ((stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0) {
        emit(VK_PIPELINE_BIND_POINT_COMPUTE);
    }
    if ((stages & ray_stages) != 0) {
        emit(VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR);
    }
}

#ifdef VK_EXT_descriptor_buffer
VKAPI_ATTR void VKAPI_CALL CmdSetDescriptorBufferOffsets2EXT(
    VkCommandBuffer command_buffer, const VkSetDescriptorBufferOffsetsInfoEXT* info) {
    const auto set_offsets = Device(command_buffer).cmd_set_descriptor_buffer_offsets2_ext;
    if (set_offsets == nullptr) {
        // GetDeviceProcAddr returned null for a device without the entry point, so an application
        // that respects it never reaches this wrapper.
        return;
    }
    set_offsets(command_buffer, info);
    Frames::NoteDescriptorBufferSetOffsets();
    // A null layout is legal for the tracker (it keeps the layout of the earlier offsets call);
    // the 1.0 command takes the bind point explicitly, this one only carries the stage mask.
    if (Frames::Recording() && info != nullptr) {
        ForEachBindPointOfStages(info->stageFlags, [&](VkPipelineBindPoint bind_point) {
            Descriptors::SetDescriptorBufferOffsets2(
                command_buffer, bind_point, info->layout, info->firstSet, info->setCount,
                info->pBufferIndices, info->pOffsets);
            DrsViewport::OnBindDescriptorSets(command_buffer, bind_point);
        });
    }
}
#endif

VKAPI_ATTR VkResult VKAPI_CALL AllocateDescriptorSets(
    VkDevice device, const VkDescriptorSetAllocateInfo* info, VkDescriptorSet* sets) {
    const VkResult result = Device(device).allocate_descriptor_sets(device, info, sets);
    if (result == VK_SUCCESS && Frames::Enabled() && sets != nullptr && info != nullptr) {
        Frames::NoteDescriptorSets(info->descriptorPool, info->descriptorSetCount, sets);
    }
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL ResetDescriptorPool(VkDevice device, VkDescriptorPool pool,
                                                   VkDescriptorPoolResetFlags flags) {
    const VkResult result = Device(device).reset_descriptor_pool(device, pool, flags);
    if (result == VK_SUCCESS && Frames::Enabled()) {
        Frames::ResetDescriptorPool(pool);
    }
    return result;
}

VKAPI_ATTR void VKAPI_CALL DestroyDescriptorPool(VkDevice device, VkDescriptorPool pool,
                                                 const VkAllocationCallbacks* allocator) {
    if (Frames::Enabled()) {
        Frames::ForgetDescriptorPool(pool);
    }
    Device(device).destroy_descriptor_pool(device, pool, allocator);
}

VKAPI_ATTR VkResult VKAPI_CALL FreeDescriptorSets(VkDevice device, VkDescriptorPool pool,
                                                  uint32_t count,
                                                  const VkDescriptorSet* sets) {
    if (Frames::Enabled() && sets != nullptr) {
        Frames::ReleaseDescriptorSets(pool, count, sets);
    }
    return Device(device).free_descriptor_sets(device, pool, count, sets);
}

VKAPI_ATTR void VKAPI_CALL CmdBindDescriptorSets(VkCommandBuffer cmdbuf,
                                                 VkPipelineBindPoint bind_point,
                                                 VkPipelineLayout layout, uint32_t first_set,
                                                 uint32_t count, const VkDescriptorSet* sets,
                                                 uint32_t dynamic_count,
                                                 const uint32_t* dynamic_offsets) {
    {
    DrsProfile::Scope prof_scope{DrsProfile::kBindSets};
    if (Frames::Enabled()) {
        Frames::BindDescriptorSets(cmdbuf, bind_point, layout, first_set, count, sets,
                                   dynamic_count, dynamic_offsets);
    }
    if (DrsViewport::Active()) {
        DrsViewport::OnBindDescriptorSets(cmdbuf, bind_point);
    }
    }
    Device(cmdbuf).cmd_bind_descriptor_sets(cmdbuf, bind_point, layout, first_set, count, sets,
                                            dynamic_count, dynamic_offsets);
}

#ifdef VK_VERSION_1_4
VKAPI_ATTR void VKAPI_CALL CmdBindDescriptorSets2(VkCommandBuffer cmdbuf,
                                                  const VkBindDescriptorSetsInfo* info) {
    const auto bind = Device(cmdbuf).cmd_bind_descriptor_sets2;
    if (bind == nullptr) {
        return;
    }
    if (info != nullptr) {
        if (Frames::Recording()) {
            ForEachBindPointOfStages(info->stageFlags, [&](VkPipelineBindPoint bind_point) {
                Frames::BindDescriptorSets(cmdbuf, bind_point, info->layout, info->firstSet,
                                           info->descriptorSetCount, info->pDescriptorSets,
                                           info->dynamicOffsetCount, info->pDynamicOffsets);
            });
        }
        if (DrsViewport::Active()) {
            ForEachBindPointOfStages(info->stageFlags, [&](VkPipelineBindPoint bind_point) {
                DrsViewport::OnBindDescriptorSets(cmdbuf, bind_point);
            });
        }
    }
    bind(cmdbuf, info);
}
#endif

#ifdef VK_KHR_maintenance6
VKAPI_ATTR void VKAPI_CALL CmdBindDescriptorSets2KHR(VkCommandBuffer cmdbuf,
                                                     const VkBindDescriptorSetsInfoKHR* info) {
    const auto bind = Device(cmdbuf).cmd_bind_descriptor_sets2_khr;
    if (bind == nullptr) {
        return;
    }
    if (info != nullptr) {
        if (Frames::Recording()) {
            ForEachBindPointOfStages(info->stageFlags, [&](VkPipelineBindPoint bind_point) {
                Frames::BindDescriptorSets(cmdbuf, bind_point, info->layout, info->firstSet,
                                           info->descriptorSetCount, info->pDescriptorSets,
                                           info->dynamicOffsetCount, info->pDynamicOffsets);
            });
        }
        if (DrsViewport::Active()) {
            ForEachBindPointOfStages(info->stageFlags, [&](VkPipelineBindPoint bind_point) {
                DrsViewport::OnBindDescriptorSets(cmdbuf, bind_point);
            });
        }
    }
    bind(cmdbuf, info);
}
#endif

VKAPI_ATTR void VKAPI_CALL CmdPushDescriptorSetKHR(VkCommandBuffer cmdbuf,
                                                   VkPipelineBindPoint bind_point,
                                                   VkPipelineLayout layout, uint32_t set,
                                                   uint32_t count,
                                                   const VkWriteDescriptorSet* writes) {
    {
    DrsProfile::Scope prof_scope{DrsProfile::kPushSet};
    if (Frames::Enabled()) {
        Frames::PushDescriptorSet(cmdbuf, bind_point, layout, set, count, writes);
    }
    if (DrsViewport::Active()) {
        DrsViewport::OnBindDescriptorSets(cmdbuf, bind_point);
    }
    }
    Device(cmdbuf).cmd_push_descriptor_set_khr(cmdbuf, bind_point, layout, set, count, writes);
}

// vkCmdPushDescriptorSetWithTemplate* has no bind point argument: the template decides whether
// the pushed set belongs to graphics or compute. DXVK builds both kinds, so a hard-coded
// GRAPHICS point would file compute image bindings under push_graphics and hide them from the
// DRS mask.
static VkPipelineBindPoint PushTemplateBindPoint(VkDescriptorUpdateTemplate descriptor_template) {
    const VkPipelineBindPoint point = Descriptors::UpdateTemplateBindPoint(descriptor_template);
    return point == VK_PIPELINE_BIND_POINT_COMPUTE ? point : VK_PIPELINE_BIND_POINT_GRAPHICS;
}

VKAPI_ATTR void VKAPI_CALL CmdPushDescriptorSetWithTemplateKHR(
    VkCommandBuffer cmdbuf, VkDescriptorUpdateTemplate descriptor_template,
    VkPipelineLayout layout, uint32_t set, const void* data) {
    const auto push = Device(cmdbuf).cmd_push_descriptor_set_with_template_khr;
    if (push == nullptr) {
        return;
    }
    {
    DrsProfile::Scope prof_scope{DrsProfile::kPushTemplate};
    const VkPipelineBindPoint bind_point = PushTemplateBindPoint(descriptor_template);
    bool image_changed = true;
    if (Frames::Enabled()) {
        image_changed = Frames::PushDescriptorSetWithTemplate(
            cmdbuf, bind_point, layout, set, descriptor_template, data);
    }
    if (DrsViewport::Active() && image_changed) {
        DrsViewport::OnBindDescriptorSets(cmdbuf, bind_point);
    }
    }
    push(cmdbuf, descriptor_template, layout, set, data);
}

#ifdef VK_VERSION_1_4
VKAPI_ATTR void VKAPI_CALL CmdPushDescriptorSetWithTemplate(
    VkCommandBuffer cmdbuf, VkDescriptorUpdateTemplate descriptor_template,
    VkPipelineLayout layout, uint32_t set, const void* data) {
    const auto push = Device(cmdbuf).cmd_push_descriptor_set_with_template;
    if (push == nullptr) {
        return;
    }
    {
    DrsProfile::Scope prof_scope{DrsProfile::kPushTemplate};
    const VkPipelineBindPoint bind_point = PushTemplateBindPoint(descriptor_template);
    bool image_changed = true;
    if (Frames::Enabled()) {
        image_changed = Frames::PushDescriptorSetWithTemplate(
            cmdbuf, bind_point, layout, set, descriptor_template, data);
    }
    if (DrsViewport::Active() && image_changed) {
        DrsViewport::OnBindDescriptorSets(cmdbuf, bind_point);
    }
    }
    push(cmdbuf, descriptor_template, layout, set, data);
}
#endif

#ifdef VK_KHR_maintenance6
VKAPI_ATTR void VKAPI_CALL CmdPushDescriptorSet2KHR(VkCommandBuffer cmdbuf,
                                                    const VkPushDescriptorSetInfo* info) {
    const auto push = Device(cmdbuf).cmd_push_descriptor_set2_khr;
    if (push == nullptr) {
        return;
    }
    if (info != nullptr) {
        if (Frames::Recording()) {
            ForEachBindPointOfStages(info->stageFlags, [&](VkPipelineBindPoint bind_point) {
                Frames::PushDescriptorSet(cmdbuf, bind_point, info->layout, info->set,
                                          info->descriptorWriteCount, info->pDescriptorWrites);
            });
        }
        if (DrsViewport::Active()) {
            ForEachBindPointOfStages(info->stageFlags, [&](VkPipelineBindPoint bind_point) {
                DrsViewport::OnBindDescriptorSets(cmdbuf, bind_point);
            });
        }
    }
    push(cmdbuf, info);
}

#ifdef VK_VERSION_1_4
VKAPI_ATTR void VKAPI_CALL CmdPushDescriptorSet2(VkCommandBuffer cmdbuf,
                                                 const VkPushDescriptorSetInfo* info) {
    const auto push = Device(cmdbuf).cmd_push_descriptor_set2;
    if (push == nullptr) {
        return;
    }
    if (info != nullptr) {
        if (Frames::Recording()) {
            ForEachBindPointOfStages(info->stageFlags, [&](VkPipelineBindPoint bind_point) {
                Frames::PushDescriptorSet(cmdbuf, bind_point, info->layout, info->set,
                                          info->descriptorWriteCount, info->pDescriptorWrites);
            });
        }
        if (DrsViewport::Active()) {
            ForEachBindPointOfStages(info->stageFlags, [&](VkPipelineBindPoint bind_point) {
                DrsViewport::OnBindDescriptorSets(cmdbuf, bind_point);
            });
        }
    }
    push(cmdbuf, info);
}
#endif
#endif

#ifdef VK_KHR_maintenance6
VKAPI_ATTR void VKAPI_CALL CmdPushDescriptorSetWithTemplate2KHR(
    VkCommandBuffer cmdbuf, const VkPushDescriptorSetWithTemplateInfo* info) {
    const auto push = Device(cmdbuf).cmd_push_descriptor_set_with_template2_khr;
    if (push == nullptr) {
        return;
    }
    if (info != nullptr) {
        const VkPipelineBindPoint bind_point = PushTemplateBindPoint(info->descriptorUpdateTemplate);
        bool image_changed = true;
        if (Frames::Enabled()) {
            image_changed = Frames::PushDescriptorSetWithTemplate(
                cmdbuf, bind_point, info->layout, info->set, info->descriptorUpdateTemplate,
                info->pData);
        }
        if (DrsViewport::Active() && image_changed) {
            DrsViewport::OnBindDescriptorSets(cmdbuf, bind_point);
        }
    }
    push(cmdbuf, info);
}

#ifdef VK_VERSION_1_4
VKAPI_ATTR void VKAPI_CALL CmdPushDescriptorSetWithTemplate2(
    VkCommandBuffer cmdbuf, const VkPushDescriptorSetWithTemplateInfo* info) {
    const auto push = Device(cmdbuf).cmd_push_descriptor_set_with_template2;
    if (push == nullptr) {
        return;
    }
    if (info != nullptr) {
        const VkPipelineBindPoint bind_point = PushTemplateBindPoint(info->descriptorUpdateTemplate);
        bool image_changed = true;
        if (Frames::Enabled()) {
            image_changed = Frames::PushDescriptorSetWithTemplate(
                cmdbuf, bind_point, info->layout, info->set, info->descriptorUpdateTemplate,
                info->pData);
        }
        if (DrsViewport::Active() && image_changed) {
            DrsViewport::OnBindDescriptorSets(cmdbuf, bind_point);
        }
    }
    push(cmdbuf, info);
}
#endif
#endif

VKAPI_ATTR void VKAPI_CALL CmdPushConstants(VkCommandBuffer cmdbuf, VkPipelineLayout layout,
                                            VkShaderStageFlags stage_flags, uint32_t offset,
                                            uint32_t size, const void* values) {
    const auto push = Device(cmdbuf).cmd_push_constants;
    if (push == nullptr) {
        return;
    }
    push(cmdbuf, layout, stage_flags, offset, size, values);
    if (Frames::Recording()) {
        Descriptors::NotePushConstants(cmdbuf, offset, size, values);
    }
}

#ifdef VK_VERSION_1_4
VKAPI_ATTR void VKAPI_CALL CmdPushConstants2(VkCommandBuffer cmdbuf,
                                             const VkPushConstantsInfo* info) {
    const auto push = Device(cmdbuf).cmd_push_constants2;
    if (push == nullptr) {
        return;
    }
    push(cmdbuf, info);
    if (Frames::Recording() && info != nullptr) {
        Descriptors::NotePushConstants(cmdbuf, info->offset, info->size, info->pValues);
    }
}
#endif

#ifdef VK_KHR_maintenance6
VKAPI_ATTR void VKAPI_CALL CmdPushConstants2KHR(VkCommandBuffer cmdbuf,
                                                const VkPushConstantsInfoKHR* info) {
    const auto push = Device(cmdbuf).cmd_push_constants2_khr;
    if (push == nullptr) {
        return;
    }
    push(cmdbuf, info);
    if (Frames::Recording() && info != nullptr) {
        Descriptors::NotePushConstants(cmdbuf, info->offset, info->size, info->pValues);
    }
}
#endif

VKAPI_ATTR VkResult VKAPI_CALL CreateImageView(VkDevice device,
                                               const VkImageViewCreateInfo* info,
                                               const VkAllocationCallbacks* allocator,
                                               VkImageView* view) {
    const VkResult result = Device(device).create_image_view(device, info, allocator, view);
    if (result == VK_SUCCESS) {
        if (Frames::Enabled()) {
            Frames::NoteImageView(*view, info->image, info->format);
        }
        if (SwapchainUpscale::Active()) {
            SwapchainUpscale::NoteImageView(*view, info);
        }
    }
    return result;
}

VKAPI_ATTR void VKAPI_CALL DestroyImageView(VkDevice device, VkImageView view,
                                            const VkAllocationCallbacks* allocator) {
    if (Frames::Enabled()) {
        Frames::ForgetImageView(view);
        Descriptors::ForgetImageView(device, view);
    }
    DrsViewport::ForgetImageView(view);
    if (SwapchainUpscale::Active()) {
        SwapchainUpscale::ForgetImageView(view);
    }
    Device(device).destroy_image_view(device, view, allocator);
}

VKAPI_ATTR VkResult VKAPI_CALL CreateFramebuffer(VkDevice device,
                                                 const VkFramebufferCreateInfo* info,
                                                 const VkAllocationCallbacks* allocator,
                                                 VkFramebuffer* framebuffer) {
    VkFramebufferCreateInfo modified = info != nullptr ? *info : VkFramebufferCreateInfo{};
    const VkFramebufferCreateInfo* actual_info = info;
    if (info != nullptr && SwapchainUpscale::Active()) {
        SwapchainUpscale::AdjustFramebufferCreateInfo(device, &modified);
        actual_info = &modified;
    }
    const VkResult result =
        Device(device).create_framebuffer(device, actual_info, allocator, framebuffer);
    if (result == VK_SUCCESS && Frames::Enabled()) {
        Frames::NoteFramebuffer(*framebuffer, actual_info->attachmentCount,
                                actual_info->pAttachments);
    }
    return result;
}

VKAPI_ATTR void VKAPI_CALL DestroyFramebuffer(VkDevice device, VkFramebuffer framebuffer,
                                              const VkAllocationCallbacks* allocator) {
    if (Frames::Enabled()) {
        Frames::ForgetFramebuffer(framebuffer);
    }
    Device(device).destroy_framebuffer(device, framebuffer, allocator);
}

template <typename SubmitsPtr, typename NextFn, typename FrameFn, typename DrsFn>
VkResult DispatchQueueSubmit(SubmitsPtr submits, uint32_t count, VkQueue queue, VkFence fence,
                             NextFn next_fn, FrameFn frame_fn, DrsFn drs_fn) {
    if (Frames::Enabled()) {
        frame_fn(count, submits);
    }
    if (DrsViewport::Active()) {
        drs_fn(count, submits);
    }
    return next_fn(queue, count, submits, fence);
}

VKAPI_ATTR VkResult VKAPI_CALL QueueSubmit(VkQueue queue, uint32_t count,
                                           const VkSubmitInfo* submits, VkFence fence) {
    return DispatchQueueSubmit(submits, count, queue, fence, Device(queue).queue_submit,
                               Frames::Submit, DrsViewport::OnQueueSubmit);
}

VKAPI_ATTR VkResult VKAPI_CALL QueueSubmit2(VkQueue queue, uint32_t count,
                                            const VkSubmitInfo2* submits, VkFence fence) {
    return DispatchQueueSubmit(submits, count, queue, fence, Device(queue).queue_submit2,
                               Frames::Submit2, DrsViewport::OnQueueSubmit2);
}

VKAPI_ATTR VkResult VKAPI_CALL QueueSubmit2KHR(VkQueue queue, uint32_t count,
                                               const VkSubmitInfo2* submits, VkFence fence) {
    return DispatchQueueSubmit(submits, count, queue, fence, Device(queue).queue_submit2_khr,
                               Frames::Submit2, DrsViewport::OnQueueSubmit2);
}

VKAPI_ATTR VkResult VKAPI_CALL QueuePresent(VkQueue queue, const VkPresentInfoKHR* info) {
    DeviceData& data = Device(queue);
    if (HotReload::Enabled()) {
        HotReload::Poll(queue); // a queue shares its device's dispatch key
    }
    const VkResult result = SwapchainUpscale::Active()
                                ? SwapchainUpscale::QueuePresentKHR(queue, info)
                                : Overlay::Present(queue, info, data.queue_present);
    if (DrsViewport::Active()) {
        DrsViewport::OnPresent(data.device);
    }
    if (Frames::Enabled()) {
        Frames::Present();
    }
    return result;
}

template <typename T>
T* FindLinkInfo(const void* pnext, VkStructureType type) {
    for (auto* node = static_cast<const VkBaseInStructure*>(pnext); node; node = node->pNext) {
        auto* info = reinterpret_cast<T*>(const_cast<VkBaseInStructure*>(node));
        if (node->sType == type && info->function == VK_LAYER_LINK_INFO) {
            return info;
        }
    }
    return nullptr;
}

/// Resolves `name` through the chain below Slot's insertion. Because explicit and implicit
/// manifests register into separate slots, even sandwiched chains resolve directly down their own
/// next pointers without thread-local depth ambiguity.
template <size_t Slot>
PFN_vkVoidFunction ResolveGipa(VkInstance instance, const char* name) {
    PFN_vkGetInstanceProcAddr next = nullptr;
    {
        std::scoped_lock guard{lock};
        const auto it = instances[Slot].find(Key(instance));
        if (it != instances[Slot].end()) {
            next = it->second.next_gipa;
        }
    }
    if (next == nullptr) {
        return nullptr;
    }
    return next(instance, name);
}

template <size_t Slot>
PFN_vkVoidFunction ResolveGdpa(VkDevice device, const char* name) {
    PFN_vkGetDeviceProcAddr next = nullptr;
    {
        std::shared_lock guard{lock};
        const auto it = devices[Slot].find(Key(device));
        if (it != devices[Slot].end()) {
            next = it->second->next_gdpa;
        }
    }
    if (next == nullptr) {
        return nullptr;
    }
    return next(device, name);
}

/// The VkInstance that owns `physical` (recorded by CreateInstance).
template <size_t Slot>
VkInstance InstanceOfPhysical(VkPhysicalDevice physical) {
    std::scoped_lock guard{lock};
    const auto it = instances[Slot].find(Key(physical));
    return it != instances[Slot].end() ? it->second.instance : VK_NULL_HANDLE;
}

template <size_t Slot>
VKAPI_ATTR VkResult VKAPI_CALL EnumerateDeviceExtensionProperties(VkPhysicalDevice physical,
                                                                  const char* layer_name,
                                                                  uint32_t* count,
                                                                  VkExtensionProperties* properties) {
    PFN_vkEnumerateDeviceExtensionProperties next = nullptr;
    {
        std::scoped_lock guard{lock};
        const auto it = instances[Slot].find(Key(physical));
        if (it != instances[Slot].end()) {
            next = it->second.enumerate_device_extensions;
        }
    }
    if (next == nullptr) {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    if (!ImplicitProfile::Active()) {
        return next(physical, layer_name, count, properties);
    }
    if (layer_name != nullptr &&
        (std::strcmp(layer_name, "VK_LAYER_BINE_shader_mods") == 0 ||
         std::strcmp(layer_name, "VK_LAYER_BINE_implicit") == 0)) {
        *count = 0; // the layer adds no extension of its own
        return VK_SUCCESS;
    }
    uint32_t total = 0;
    VkResult result = next(physical, layer_name, &total, nullptr);
    if (result != VK_SUCCESS) {
        return result;
    }
    std::vector<VkExtensionProperties> all(total);
    result = next(physical, layer_name, &total, all.data());
    if (result < 0) {
        return result;
    }
    all.resize(total);
    return Hidden::Answer(all, count, properties);
}

template <size_t Slot>
VKAPI_ATTR void VKAPI_CALL GetPhysicalDeviceFeatures2(VkPhysicalDevice physical,
                                                      VkPhysicalDeviceFeatures2* features) {
    PFN_vkGetPhysicalDeviceFeatures2 next = nullptr;
    {
        std::scoped_lock guard{lock};
        const auto it = instances[Slot].find(Key(physical));
        if (it != instances[Slot].end()) {
            next = it->second.get_features2;
        }
    }
    if (next == nullptr || features == nullptr) {
        return;
    }
    next(physical, features);
    if (ImplicitProfile::Active()) {
        Hidden::ClearFeatures(features->pNext);
    }
}

template <size_t Slot>
VKAPI_ATTR VkResult VKAPI_CALL CreateInstance(const VkInstanceCreateInfo* info,
                                              const VkAllocationCallbacks* allocator,
                                              VkInstance* instance) {
    ImplicitProfile::Initialize();
    // A second, nested vkCreateInstance call is this same library inserted below us by the
    // loader (via the other manifest slot). Switch interception off for the process when that
    // happens; both slots keep their own dispatch tables independently.
    const bool outer = instance_create_depth == 0;
    if (!outer) {
        ImplicitProfile::DisableDuplicateInsertion();
    }
    DepthGuard instance_guard{instance_create_depth};
    auto* link = FindLinkInfo<VkLayerInstanceCreateInfo>(
        info->pNext, VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO);
    if (link == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const PFN_vkGetInstanceProcAddr next_gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    link->u.pLayerInfo = link->u.pLayerInfo->pNext;
    auto create = reinterpret_cast<PFN_vkCreateInstance>(next_gipa(nullptr, "vkCreateInstance"));
    std::vector<const char*> instance_extensions;
    VkInstanceCreateInfo modified_info{};
    const VkInstanceCreateInfo* create_info = info;
    if (outer && ImplicitProfile::Active() && info != nullptr) {
        std::vector<const char*> plugin_exts;
        FramePipeline::QueryRequiredInstanceExtensions(&plugin_exts);
        if (!plugin_exts.empty()) {
            instance_extensions.reserve(info->enabledExtensionCount + plugin_exts.size());
            for (uint32_t i = 0; i < info->enabledExtensionCount; ++i) {
                instance_extensions.push_back(info->ppEnabledExtensionNames[i]);
            }
            auto enum_inst_exts = reinterpret_cast<PFN_vkEnumerateInstanceExtensionProperties>(
                next_gipa(nullptr, "vkEnumerateInstanceExtensionProperties"));
            std::vector<VkExtensionProperties> available;
            if (enum_inst_exts != nullptr) {
                uint32_t avail_count = 0;
                if (enum_inst_exts(nullptr, &avail_count, nullptr) == VK_SUCCESS &&
                    avail_count > 0) {
                    available.resize(avail_count);
                    if (enum_inst_exts(nullptr, &avail_count, available.data()) >= 0) {
                        available.resize(avail_count);
                    } else {
                        available.clear();
                    }
                }
            }
            auto has_ext = [&](const char* target) {
                for (const char* existing : instance_extensions) {
                    if (existing != nullptr && std::strcmp(existing, target) == 0) {
                        return true;
                    }
                }
                return false;
            };
            auto is_available = [&](const char* target) {
                if (available.empty()) {
                    return true;
                }
                for (const VkExtensionProperties& prop : available) {
                    if (std::strcmp(prop.extensionName, target) == 0) {
                        return true;
                    }
                }
                return false;
            };
            for (const char* ext : plugin_exts) {
                if (ext == nullptr || ext[0] == '\0' || has_ext(ext)) {
                    continue;
                }
                if (!is_available(ext)) {
                    Log("bine-shader-mods: frame plugin requested unsupported instance "
                        "extension %s; skipping\n",
                        ext);
                    continue;
                }
                instance_extensions.push_back(ext);
            }
            modified_info = *info;
            modified_info.enabledExtensionCount = static_cast<uint32_t>(instance_extensions.size());
            modified_info.ppEnabledExtensionNames = instance_extensions.data();
            create_info = &modified_info;
        }
    }
    const VkResult result = create(create_info, allocator, instance);
    if (result != VK_SUCCESS) {
        return result;
    }
    // The Insert menu can change the frame plugin at runtime; resetting it is the layer's own job.
    Overlay::SetPluginResetHook(&FramePipeline::ResetPlugin);
    // The functions are taken through the next layer as a real dispatch so any layer below this
    // insertion is part of the chain.
    const auto forward = [&](const char* name) {
        return next_gipa(*instance, name);
    };
    InstanceData data;
    data.instance = *instance;
    data.next_gipa = next_gipa;
    data.destroy = reinterpret_cast<PFN_vkDestroyInstance>(forward("vkDestroyInstance"));
    data.enumerate_device_extensions = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
        forward("vkEnumerateDeviceExtensionProperties"));
    data.get_features2 =
        reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(forward("vkGetPhysicalDeviceFeatures2"));
    if (data.get_features2 == nullptr) {
        data.get_features2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
            forward("vkGetPhysicalDeviceFeatures2KHR"));
    }
    std::scoped_lock guard{lock};
    instances[Slot][Key(*instance)] = std::move(data);
    return VK_SUCCESS;
}

template <size_t Slot>
VKAPI_ATTR void VKAPI_CALL DestroyInstance(VkInstance instance,
                                           const VkAllocationCallbacks* allocator) {
    if (instance == VK_NULL_HANDLE) {
        return; // vkDestroyInstance(VK_NULL_HANDLE) is a legal no-op
    }
    PFN_vkDestroyInstance destroy = nullptr;
    {
        std::scoped_lock guard{lock};
        const auto it = instances[Slot].find(Key(instance));
        if (it != instances[Slot].end()) {
            destroy = it->second.destroy;
            instances[Slot].erase(it);
        }
    }
    if (destroy != nullptr) {
        destroy(instance, allocator);
    }
}

template <size_t Slot>
VKAPI_ATTR VkResult VKAPI_CALL CreateDevice(VkPhysicalDevice physical,
                                            const VkDeviceCreateInfo* info,
                                            const VkAllocationCallbacks* allocator,
                                            VkDevice* device) {
    const bool outer = device_create_depth == 0;
    if (!outer) {
        ImplicitProfile::DisableDuplicateInsertion();
    }
    DepthGuard device_guard{device_create_depth};
    auto* link = FindLinkInfo<VkLayerDeviceCreateInfo>(info->pNext,
                                                       VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO);
    if (link == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const PFN_vkGetInstanceProcAddr next_gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    const PFN_vkGetDeviceProcAddr next_gdpa = link->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    link->u.pLayerInfo = link->u.pLayerInfo->pNext;
    auto create = reinterpret_cast<PFN_vkCreateDevice>(next_gipa(nullptr, "vkCreateDevice"));
    // A hidden extension (hidden_extensions.h) the frontend enables anyway is not passed on.
    // With the implicit layer inactive the device is created exactly as the application asked.
    const bool active_before = ImplicitProfile::Active();
    if (outer && active_before && info != nullptr) {
        static std::atomic<bool> logged_device_exts{false};
        if (!logged_device_exts.exchange(true, std::memory_order_relaxed)) {
            auto has_ext = [&](const char* target) {
                for (uint32_t i = 0; i < info->enabledExtensionCount; ++i) {
                    if (info->ppEnabledExtensionNames[i] != nullptr &&
                        std::strcmp(info->ppEnabledExtensionNames[i], target) == 0) {
                        return 1;
                    }
                }
                return 0;
            };
            Log("bine-shader-mods: vkCreateDevice extensions: "
                "descriptor_buffer=%d descriptor_heap=%d gpl=%d maintenance5=%d mutable_desc=%d\n",
                has_ext("VK_EXT_descriptor_buffer"), has_ext("VK_EXT_descriptor_heap"),
                has_ext("VK_EXT_graphics_pipeline_library"), has_ext("VK_KHR_maintenance5"),
                has_ext("VK_EXT_mutable_descriptor_type"));
        }
    }
    if (info != nullptr) {
        for (uint32_t i = 0; i < info->enabledExtensionCount; ++i) {
            const char* name = info->ppEnabledExtensionNames[i];
            if (name != nullptr && (std::strcmp(name, "VK_EXT_mutable_descriptor_type") == 0 ||
                                     std::strcmp(name, "VK_VALVE_mutable_descriptor_type") == 0)) {
                FramePipeline::Synthesized::SetMutableDescriptorsPossible(true);
            }
        }
    }
    std::vector<const char*> extensions;
    VkDeviceCreateInfo stripped = *info;
    if (active_before) {
        for (uint32_t i = 0; i < info->enabledExtensionCount; ++i) {
            if (!Hidden::Is(info->ppEnabledExtensionNames[i])) {
                extensions.push_back(info->ppEnabledExtensionNames[i]);
            }
        }
        if (outer) {
            std::vector<const char*> plugin_exts;
            FramePipeline::QueryRequiredDeviceExtensions(physical, &plugin_exts);
            if (!plugin_exts.empty()) {
                PFN_vkEnumerateDeviceExtensionProperties enum_exts = nullptr;
                {
                    std::scoped_lock guard{lock};
                    const auto it = instances[Slot].find(Key(physical));
                    if (it != instances[Slot].end()) {
                        enum_exts = it->second.enumerate_device_extensions;
                    }
                }
                std::vector<VkExtensionProperties> available;
                if (enum_exts != nullptr) {
                    uint32_t avail_count = 0;
                    if (enum_exts(physical, nullptr, &avail_count, nullptr) == VK_SUCCESS &&
                        avail_count > 0) {
                        available.resize(avail_count);
                        if (enum_exts(physical, nullptr, &avail_count, available.data()) >= 0) {
                            available.resize(avail_count);
                        } else {
                            available.clear();
                        }
                    }
                }
                auto has_ext = [&](const char* target) {
                    for (const char* existing : extensions) {
                        if (existing != nullptr && std::strcmp(existing, target) == 0) {
                            return true;
                        }
                    }
                    return false;
                };
                auto is_available = [&](const char* target) {
                    if (available.empty()) {
                        return true;
                    }
                    for (const VkExtensionProperties& prop : available) {
                        if (std::strcmp(prop.extensionName, target) == 0) {
                            return true;
                        }
                    }
                    return false;
                };
                for (const char* ext : plugin_exts) {
                    if (ext == nullptr || ext[0] == '\0' || has_ext(ext)) {
                        continue;
                    }
                    if (!is_available(ext)) {
                        Log("bine-shader-mods: frame plugin requested unsupported device "
                            "extension %s; skipping\n",
                            ext);
                        continue;
                    }
                    extensions.push_back(ext);
                }
            }
        }
        stripped.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
        stripped.ppEnabledExtensionNames = extensions.data();
    }
    const VkResult result = create(physical, active_before ? &stripped : info, allocator, device);
    if (result != VK_SUCCESS) {
        return result;
    }
    // No lock is held while the next-layer functions and the physical device are queried: a
    // re-entrant callback from a lower layer into vkGetInstanceProcAddr/vkGetDeviceProcAddr would
    // otherwise deadlock on the same mutex. The maps are touched only to read the instance handle
    // and to publish the finished record.
    const VkInstance instance = InstanceOfPhysical<Slot>(physical);
    const auto get = [&](const char* name) {
        return next_gdpa(*device, name);
    };
    DeviceData data;
    data.next_gdpa = next_gdpa;
    data.next_gipa = next_gipa;
    data.instance = instance;
    data.physical = physical;
    data.device = *device;
    if (!outer || !active_before || !ImplicitProfile::Active()) {
        // Passthrough (or nested copy under duplicate insertion): only track vkDestroyDevice so
        // the per-slot dispatch entry is released cleanly on teardown.
        data.destroy = reinterpret_cast<PFN_vkDestroyDevice>(get("vkDestroyDevice"));
        std::unique_lock guard{lock};
        devices[Slot][Key(*device)] = std::make_unique<DeviceData>(std::move(data));
        detail::g_device_epoch.fetch_add(1, std::memory_order_acq_rel);
        return VK_SUCCESS;
    }
    // Pick a queue family that can actually take the frame plugin's commands: the first created
    // queue may be a transfer-only family (DXVK/vkd3d-proton create several). Prefer graphics,
    // then compute, among the families the frontend asked for.
    const auto [queue_family, queue_flags] = [&]() -> std::pair<uint32_t, VkDeviceQueueCreateFlags> {
        if (instance != VK_NULL_HANDLE) {
            const auto get_families =
                reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
                    next_gipa(instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
            uint32_t family_count = 0;
            if (get_families != nullptr) {
                get_families(physical, &family_count, nullptr);
            }
            std::vector<VkQueueFamilyProperties> families(family_count);
            if (get_families != nullptr && family_count != 0) {
                get_families(physical, &family_count, families.data());
            }
            int best_score = 0;
            uint32_t chosen_family = 0;
            VkDeviceQueueCreateFlags chosen_flags = 0;
            for (uint32_t i = 0; i < info->queueCreateInfoCount; ++i) {
                const VkDeviceQueueCreateInfo& q = info->pQueueCreateInfos[i];
                if (q.queueCount == 0 || q.queueFamilyIndex >= families.size()) {
                    continue;
                }
                const VkQueueFlags flags = families[q.queueFamilyIndex].queueFlags;
                const int score = (flags & VK_QUEUE_GRAPHICS_BIT) != 0 ? 2
                                  : (flags & VK_QUEUE_COMPUTE_BIT) != 0 ? 1
                                                                        : 0;
                if (score > best_score) {
                    best_score = score;
                    chosen_family = q.queueFamilyIndex;
                    chosen_flags = q.flags;
                }
            }
            if (best_score > 0) {
                return {chosen_family, chosen_flags};
            }
        }
        if (info->queueCreateInfoCount > 0) {
            return {info->pQueueCreateInfos[0].queueFamilyIndex, info->pQueueCreateInfos[0].flags};
        }
        return {0u, VkDeviceQueueCreateFlags{0}};
    }();
    data.queue_family = queue_family;
    if (std::getenv("BINE_SHADER_MODS_VERBOSE") != nullptr) {
        Log("bine-shader-mods: device created\n");
    }
    data.get_device_queue = reinterpret_cast<PFN_vkGetDeviceQueue>(get("vkGetDeviceQueue"));
    data.get_device_queue2 = reinterpret_cast<PFN_vkGetDeviceQueue2>(get("vkGetDeviceQueue2"));
    if (queue_flags != 0 && data.get_device_queue2 != nullptr) {
        const VkDeviceQueueInfo2 queue_info{
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2,
            .flags = queue_flags,
            .queueFamilyIndex = queue_family,
            .queueIndex = 0,
        };
        data.get_device_queue2(*device, &queue_info, &data.queue);
    } else if (queue_flags == 0 && data.get_device_queue != nullptr) {
        data.get_device_queue(*device, queue_family, 0, &data.queue);
    }
    if (data.queue != VK_NULL_HANDLE) {
        Overlay::NoteQueue(data.queue, *device, queue_family);
        if (SwapchainUpscale::Active()) {
            SwapchainUpscale::NoteQueue(data.queue, queue_family);
        }
    }
    data.destroy = reinterpret_cast<PFN_vkDestroyDevice>(get("vkDestroyDevice"));
    data.create_shader_module = reinterpret_cast<PFN_vkCreateShaderModule>(get("vkCreateShaderModule"));
    data.destroy_shader_module =
        reinterpret_cast<PFN_vkDestroyShaderModule>(get("vkDestroyShaderModule"));
    data.create_graphics_pipelines =
        reinterpret_cast<PFN_vkCreateGraphicsPipelines>(get("vkCreateGraphicsPipelines"));
    data.create_compute_pipelines =
        reinterpret_cast<PFN_vkCreateComputePipelines>(get("vkCreateComputePipelines"));
    data.create_ray_tracing_pipelines_khr = reinterpret_cast<PFN_vkCreateRayTracingPipelinesKHR>(
        get("vkCreateRayTracingPipelinesKHR"));
    data.destroy_pipeline = reinterpret_cast<PFN_vkDestroyPipeline>(get("vkDestroyPipeline"));
    data.cmd_bind_pipeline = reinterpret_cast<PFN_vkCmdBindPipeline>(get("vkCmdBindPipeline"));
    data.queue_present = reinterpret_cast<PFN_vkQueuePresentKHR>(get("vkQueuePresentKHR"));
    data.set_object_name =
        reinterpret_cast<PFN_vkSetDebugUtilsObjectNameEXT>(get("vkSetDebugUtilsObjectNameEXT"));
    data.create_render_pass = reinterpret_cast<PFN_vkCreateRenderPass>(get("vkCreateRenderPass"));
    data.create_render_pass2 =
        reinterpret_cast<PFN_vkCreateRenderPass2>(get("vkCreateRenderPass2"));
    data.create_render_pass2_khr =
        reinterpret_cast<PFN_vkCreateRenderPass2KHR>(get("vkCreateRenderPass2KHR"));
    data.destroy_render_pass =
        reinterpret_cast<PFN_vkDestroyRenderPass>(get("vkDestroyRenderPass"));
    data.get_swapchain_images =
        reinterpret_cast<PFN_vkGetSwapchainImagesKHR>(get("vkGetSwapchainImagesKHR"));
    data.create_swapchain =
        reinterpret_cast<PFN_vkCreateSwapchainKHR>(get("vkCreateSwapchainKHR"));
    data.destroy_swapchain =
        reinterpret_cast<PFN_vkDestroySwapchainKHR>(get("vkDestroySwapchainKHR"));
    data.create_image_view =
        reinterpret_cast<PFN_vkCreateImageView>(get("vkCreateImageView"));
    data.destroy_image_view =
        reinterpret_cast<PFN_vkDestroyImageView>(get("vkDestroyImageView"));
    data.create_image = reinterpret_cast<PFN_vkCreateImage>(get("vkCreateImage"));
    data.destroy_image = reinterpret_cast<PFN_vkDestroyImage>(get("vkDestroyImage"));
    data.update_descriptor_sets =
        reinterpret_cast<PFN_vkUpdateDescriptorSets>(get("vkUpdateDescriptorSets"));
    data.allocate_descriptor_sets =
        reinterpret_cast<PFN_vkAllocateDescriptorSets>(get("vkAllocateDescriptorSets"));
    data.free_descriptor_sets =
        reinterpret_cast<PFN_vkFreeDescriptorSets>(get("vkFreeDescriptorSets"));
    data.update_descriptor_set_with_template =
        reinterpret_cast<PFN_vkUpdateDescriptorSetWithTemplate>(
            get("vkUpdateDescriptorSetWithTemplate"));
    data.update_descriptor_set_with_template_khr =
        reinterpret_cast<PFN_vkUpdateDescriptorSetWithTemplateKHR>(
            get("vkUpdateDescriptorSetWithTemplateKHR"));
    if (data.update_descriptor_set_with_template == nullptr) {
        data.update_descriptor_set_with_template =
            reinterpret_cast<PFN_vkUpdateDescriptorSetWithTemplate>(
                data.update_descriptor_set_with_template_khr);
    }
    if (data.update_descriptor_set_with_template_khr == nullptr) {
        data.update_descriptor_set_with_template_khr =
            reinterpret_cast<PFN_vkUpdateDescriptorSetWithTemplateKHR>(
                data.update_descriptor_set_with_template);
    }
    data.create_descriptor_update_template =
        reinterpret_cast<PFN_vkCreateDescriptorUpdateTemplate>(
            get("vkCreateDescriptorUpdateTemplate"));
    data.create_descriptor_update_template_khr =
        reinterpret_cast<PFN_vkCreateDescriptorUpdateTemplateKHR>(
            get("vkCreateDescriptorUpdateTemplateKHR"));
    if (data.create_descriptor_update_template == nullptr) {
        data.create_descriptor_update_template =
            reinterpret_cast<PFN_vkCreateDescriptorUpdateTemplate>(
                data.create_descriptor_update_template_khr);
    }
    if (data.create_descriptor_update_template_khr == nullptr) {
        data.create_descriptor_update_template_khr =
            reinterpret_cast<PFN_vkCreateDescriptorUpdateTemplateKHR>(
                data.create_descriptor_update_template);
    }
    data.destroy_descriptor_update_template =
        reinterpret_cast<PFN_vkDestroyDescriptorUpdateTemplate>(
            get("vkDestroyDescriptorUpdateTemplate"));
    data.destroy_descriptor_update_template_khr =
        reinterpret_cast<PFN_vkDestroyDescriptorUpdateTemplateKHR>(
            get("vkDestroyDescriptorUpdateTemplateKHR"));
    if (data.destroy_descriptor_update_template == nullptr) {
        data.destroy_descriptor_update_template =
            reinterpret_cast<PFN_vkDestroyDescriptorUpdateTemplate>(
                data.destroy_descriptor_update_template_khr);
    }
    if (data.destroy_descriptor_update_template_khr == nullptr) {
        data.destroy_descriptor_update_template_khr =
            reinterpret_cast<PFN_vkDestroyDescriptorUpdateTemplateKHR>(
                data.destroy_descriptor_update_template);
    }
    data.create_buffer = reinterpret_cast<PFN_vkCreateBuffer>(get("vkCreateBuffer"));
    data.destroy_buffer = reinterpret_cast<PFN_vkDestroyBuffer>(get("vkDestroyBuffer"));
    data.bind_buffer_memory =
        reinterpret_cast<PFN_vkBindBufferMemory>(get("vkBindBufferMemory"));
    data.bind_buffer_memory2 =
        reinterpret_cast<PFN_vkBindBufferMemory2>(get("vkBindBufferMemory2"));
    data.get_buffer_device_address =
        reinterpret_cast<PFN_vkGetBufferDeviceAddress>(get("vkGetBufferDeviceAddress"));
    data.get_buffer_device_address_khr =
        reinterpret_cast<PFN_vkGetBufferDeviceAddressKHR>(get("vkGetBufferDeviceAddressKHR"));
    data.get_buffer_device_address_ext =
        reinterpret_cast<PFN_vkGetBufferDeviceAddressEXT>(get("vkGetBufferDeviceAddressEXT"));
    data.map_memory = reinterpret_cast<PFN_vkMapMemory>(get("vkMapMemory"));
    data.map_memory2 = reinterpret_cast<PFN_vkMapMemory2>(get("vkMapMemory2"));
    data.map_memory2_khr = reinterpret_cast<PFN_vkMapMemory2KHR>(get("vkMapMemory2KHR"));
    if (data.map_memory2 == nullptr && data.map_memory2_khr != nullptr) {
        data.map_memory2 = reinterpret_cast<PFN_vkMapMemory2>(data.map_memory2_khr);
    }
    if (data.map_memory2_khr == nullptr && data.map_memory2 != nullptr) {
        data.map_memory2_khr = reinterpret_cast<PFN_vkMapMemory2KHR>(data.map_memory2);
    }
    data.unmap_memory = reinterpret_cast<PFN_vkUnmapMemory>(get("vkUnmapMemory"));
    data.unmap_memory2 = reinterpret_cast<PFN_vkUnmapMemory2>(get("vkUnmapMemory2"));
    data.unmap_memory2_khr = reinterpret_cast<PFN_vkUnmapMemory2KHR>(get("vkUnmapMemory2KHR"));
    if (data.unmap_memory2 == nullptr && data.unmap_memory2_khr != nullptr) {
        data.unmap_memory2 = reinterpret_cast<PFN_vkUnmapMemory2>(data.unmap_memory2_khr);
    }
    if (data.unmap_memory2_khr == nullptr && data.unmap_memory2 != nullptr) {
        data.unmap_memory2_khr = reinterpret_cast<PFN_vkUnmapMemory2KHR>(data.unmap_memory2);
    }
    data.free_memory = reinterpret_cast<PFN_vkFreeMemory>(get("vkFreeMemory"));
    data.create_descriptor_set_layout =
        reinterpret_cast<PFN_vkCreateDescriptorSetLayout>(get("vkCreateDescriptorSetLayout"));
    data.destroy_descriptor_set_layout =
        reinterpret_cast<PFN_vkDestroyDescriptorSetLayout>(get("vkDestroyDescriptorSetLayout"));
    data.create_pipeline_layout =
        reinterpret_cast<PFN_vkCreatePipelineLayout>(get("vkCreatePipelineLayout"));
    data.destroy_pipeline_layout =
        reinterpret_cast<PFN_vkDestroyPipelineLayout>(get("vkDestroyPipelineLayout"));
    data.get_descriptor_set_layout_size_ext =
        reinterpret_cast<PFN_vkGetDescriptorSetLayoutSizeEXT>(
            get("vkGetDescriptorSetLayoutSizeEXT"));
    data.get_descriptor_set_layout_binding_offset_ext =
        reinterpret_cast<PFN_vkGetDescriptorSetLayoutBindingOffsetEXT>(
            get("vkGetDescriptorSetLayoutBindingOffsetEXT"));
    data.get_descriptor_ext = reinterpret_cast<PFN_vkGetDescriptorEXT>(get("vkGetDescriptorEXT"));
    data.cmd_bind_descriptor_buffers_ext =
        reinterpret_cast<PFN_vkCmdBindDescriptorBuffersEXT>(
            get("vkCmdBindDescriptorBuffersEXT"));
    data.cmd_set_descriptor_buffer_offsets_ext =
        reinterpret_cast<PFN_vkCmdSetDescriptorBufferOffsetsEXT>(
            get("vkCmdSetDescriptorBufferOffsetsEXT"));
#ifdef VK_EXT_descriptor_buffer
    data.cmd_set_descriptor_buffer_offsets2_ext =
        reinterpret_cast<PFN_vkCmdSetDescriptorBufferOffsets2EXT>(
            get("vkCmdSetDescriptorBufferOffsets2EXT"));
#endif
    data.get_buffer_memory_requirements =
        reinterpret_cast<PFN_vkGetBufferMemoryRequirements>(get("vkGetBufferMemoryRequirements"));
#ifdef VK_EXT_descriptor_heap
    data.write_resource_descriptors_ext =
        reinterpret_cast<PFN_vkWriteResourceDescriptorsEXT>(get("vkWriteResourceDescriptorsEXT"));
    data.write_sampler_descriptors_ext =
        reinterpret_cast<PFN_vkWriteSamplerDescriptorsEXT>(get("vkWriteSamplerDescriptorsEXT"));
    data.cmd_bind_resource_heap_ext =
        reinterpret_cast<PFN_vkCmdBindResourceHeapEXT>(get("vkCmdBindResourceHeapEXT"));
    data.cmd_bind_sampler_heap_ext =
        reinterpret_cast<PFN_vkCmdBindSamplerHeapEXT>(get("vkCmdBindSamplerHeapEXT"));
    data.cmd_push_data_ext = reinterpret_cast<PFN_vkCmdPushDataEXT>(get("vkCmdPushDataEXT"));
#endif
    Descriptors::Dispatch descriptor_dispatch;
    descriptor_dispatch.get_layout_size = data.get_descriptor_set_layout_size_ext;
    descriptor_dispatch.get_binding_offset = data.get_descriptor_set_layout_binding_offset_ext;
    descriptor_dispatch.get_descriptor = data.get_descriptor_ext;
    Descriptors::SetDispatch(*device, descriptor_dispatch);
    const bool has_desc_buf_ext = [&] {
        for (const char* ext : extensions) {
            if (ext != nullptr && std::strcmp(ext, "VK_EXT_descriptor_buffer") == 0) {
                return true;
            }
        }
        return false;
    }();
    if ((!DrsPerf::FramesSkipUnused() || has_desc_buf_ext) &&
        data.get_descriptor_ext != nullptr && instance != VK_NULL_HANDLE) {
        const auto get_properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            next_gipa(instance, "vkGetPhysicalDeviceProperties2"));
        if (get_properties2 != nullptr) {
            VkPhysicalDeviceDescriptorBufferPropertiesEXT properties{};
            properties.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT;
            VkPhysicalDeviceProperties2 base{};
            base.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            base.pNext = &properties;
            get_properties2(physical, &base);
            Descriptors::NoteDescriptorSizes(properties);
        }
    }
    data.create_descriptor_pool =
        reinterpret_cast<PFN_vkCreateDescriptorPool>(get("vkCreateDescriptorPool"));
    data.reset_descriptor_pool =
        reinterpret_cast<PFN_vkResetDescriptorPool>(get("vkResetDescriptorPool"));
    data.destroy_descriptor_pool =
        reinterpret_cast<PFN_vkDestroyDescriptorPool>(get("vkDestroyDescriptorPool"));
    data.allocate_command_buffers =
        reinterpret_cast<PFN_vkAllocateCommandBuffers>(get("vkAllocateCommandBuffers"));
    data.create_command_pool =
        reinterpret_cast<PFN_vkCreateCommandPool>(get("vkCreateCommandPool"));
    data.cmd_execute_commands =
        reinterpret_cast<PFN_vkCmdExecuteCommands>(get("vkCmdExecuteCommands"));
    data.cmd_set_viewport = reinterpret_cast<PFN_vkCmdSetViewport>(get("vkCmdSetViewport"));
    data.cmd_set_scissor = reinterpret_cast<PFN_vkCmdSetScissor>(get("vkCmdSetScissor"));
    data.cmd_set_viewport_with_count = reinterpret_cast<PFN_vkCmdSetViewportWithCount>(
        get("vkCmdSetViewportWithCount"));
    data.cmd_set_viewport_with_count_ext = reinterpret_cast<PFN_vkCmdSetViewportWithCountEXT>(
        get("vkCmdSetViewportWithCountEXT"));
    if (data.cmd_set_viewport_with_count_ext == nullptr) {
        data.cmd_set_viewport_with_count_ext =
            reinterpret_cast<PFN_vkCmdSetViewportWithCountEXT>(data.cmd_set_viewport_with_count);
    }
    data.cmd_set_scissor_with_count = reinterpret_cast<PFN_vkCmdSetScissorWithCount>(
        get("vkCmdSetScissorWithCount"));
    data.cmd_set_scissor_with_count_ext = reinterpret_cast<PFN_vkCmdSetScissorWithCountEXT>(
        get("vkCmdSetScissorWithCountEXT"));
    if (data.cmd_set_scissor_with_count_ext == nullptr) {
        data.cmd_set_scissor_with_count_ext =
            reinterpret_cast<PFN_vkCmdSetScissorWithCountEXT>(data.cmd_set_scissor_with_count);
    }
    data.cmd_pipeline_barrier =
        reinterpret_cast<PFN_vkCmdPipelineBarrier>(get("vkCmdPipelineBarrier"));
    data.cmd_pipeline_barrier2 =
        reinterpret_cast<PFN_vkCmdPipelineBarrier2>(get("vkCmdPipelineBarrier2"));
    data.cmd_pipeline_barrier2_khr =
        reinterpret_cast<PFN_vkCmdPipelineBarrier2KHR>(get("vkCmdPipelineBarrier2KHR"));
    if (data.cmd_pipeline_barrier2_khr == nullptr) {
        data.cmd_pipeline_barrier2_khr =
            reinterpret_cast<PFN_vkCmdPipelineBarrier2KHR>(data.cmd_pipeline_barrier2);
    }
    data.reset_command_pool =
        reinterpret_cast<PFN_vkResetCommandPool>(get("vkResetCommandPool"));
    data.destroy_command_pool =
        reinterpret_cast<PFN_vkDestroyCommandPool>(get("vkDestroyCommandPool"));
    data.cmd_bind_descriptor_sets =
        reinterpret_cast<PFN_vkCmdBindDescriptorSets>(get("vkCmdBindDescriptorSets"));
    data.cmd_push_descriptor_set_khr = reinterpret_cast<PFN_vkCmdPushDescriptorSetKHR>(
        get("vkCmdPushDescriptorSetKHR"));
    data.cmd_push_descriptor_set_with_template_khr =
        reinterpret_cast<PFN_vkCmdPushDescriptorSetWithTemplateKHR>(
            get("vkCmdPushDescriptorSetWithTemplateKHR"));
#ifdef VK_VERSION_1_4
    data.cmd_push_descriptor_set_with_template =
        reinterpret_cast<PFN_vkCmdPushDescriptorSetWithTemplate>(
            get("vkCmdPushDescriptorSetWithTemplate"));
    data.cmd_push_descriptor_set2 = reinterpret_cast<PFN_vkCmdPushDescriptorSet2>(
        get("vkCmdPushDescriptorSet2"));
    data.cmd_push_descriptor_set_with_template2 =
        reinterpret_cast<PFN_vkCmdPushDescriptorSetWithTemplate2>(
            get("vkCmdPushDescriptorSetWithTemplate2"));
#endif
#ifdef VK_KHR_maintenance6
    data.cmd_push_descriptor_set2_khr = reinterpret_cast<PFN_vkCmdPushDescriptorSet2KHR>(
        get("vkCmdPushDescriptorSet2KHR"));
    data.cmd_push_descriptor_set_with_template2_khr =
        reinterpret_cast<PFN_vkCmdPushDescriptorSetWithTemplate2KHR>(
            get("vkCmdPushDescriptorSetWithTemplate2KHR"));
#endif
    data.cmd_push_constants =
        reinterpret_cast<PFN_vkCmdPushConstants>(get("vkCmdPushConstants"));
#ifdef VK_VERSION_1_4
    data.cmd_push_constants2 =
        reinterpret_cast<PFN_vkCmdPushConstants2>(get("vkCmdPushConstants2"));
#endif
#ifdef VK_KHR_maintenance6
    data.cmd_push_constants2_khr =
        reinterpret_cast<PFN_vkCmdPushConstants2KHR>(get("vkCmdPushConstants2KHR"));
#endif
#ifdef VK_VERSION_1_4
    data.cmd_bind_descriptor_sets2 =
        reinterpret_cast<PFN_vkCmdBindDescriptorSets2>(get("vkCmdBindDescriptorSets2"));
#endif
#ifdef VK_KHR_maintenance6
    data.cmd_bind_descriptor_sets2_khr =
        reinterpret_cast<PFN_vkCmdBindDescriptorSets2KHR>(get("vkCmdBindDescriptorSets2KHR"));
#endif
#if defined(VK_VERSION_1_4) && defined(VK_KHR_maintenance6)
    if (data.cmd_push_constants2 == nullptr && data.cmd_push_constants2_khr != nullptr) {
        data.cmd_push_constants2 =
            reinterpret_cast<PFN_vkCmdPushConstants2>(data.cmd_push_constants2_khr);
    }
    if (data.cmd_push_constants2_khr == nullptr && data.cmd_push_constants2 != nullptr) {
        data.cmd_push_constants2_khr =
            reinterpret_cast<PFN_vkCmdPushConstants2KHR>(data.cmd_push_constants2);
    }
    if (data.cmd_bind_descriptor_sets2 == nullptr &&
        data.cmd_bind_descriptor_sets2_khr != nullptr) {
        data.cmd_bind_descriptor_sets2 =
            reinterpret_cast<PFN_vkCmdBindDescriptorSets2>(data.cmd_bind_descriptor_sets2_khr);
    }
    if (data.cmd_bind_descriptor_sets2_khr == nullptr && data.cmd_bind_descriptor_sets2 != nullptr) {
        data.cmd_bind_descriptor_sets2_khr =
            reinterpret_cast<PFN_vkCmdBindDescriptorSets2KHR>(data.cmd_bind_descriptor_sets2);
    }
    if (data.cmd_push_descriptor_set_with_template == nullptr &&
        data.cmd_push_descriptor_set_with_template_khr != nullptr) {
        data.cmd_push_descriptor_set_with_template =
            reinterpret_cast<PFN_vkCmdPushDescriptorSetWithTemplate>(
                data.cmd_push_descriptor_set_with_template_khr);
    }
    if (data.cmd_push_descriptor_set_with_template_khr == nullptr &&
        data.cmd_push_descriptor_set_with_template != nullptr) {
        data.cmd_push_descriptor_set_with_template_khr =
            reinterpret_cast<PFN_vkCmdPushDescriptorSetWithTemplateKHR>(
                data.cmd_push_descriptor_set_with_template);
    }
    if (data.cmd_push_descriptor_set2 == nullptr &&
        data.cmd_push_descriptor_set2_khr != nullptr) {
        data.cmd_push_descriptor_set2 = reinterpret_cast<PFN_vkCmdPushDescriptorSet2>(
            data.cmd_push_descriptor_set2_khr);
    }
    if (data.cmd_push_descriptor_set2_khr == nullptr && data.cmd_push_descriptor_set2 != nullptr) {
        data.cmd_push_descriptor_set2_khr = reinterpret_cast<PFN_vkCmdPushDescriptorSet2KHR>(
            data.cmd_push_descriptor_set2);
    }
    if (data.cmd_push_descriptor_set_with_template2 == nullptr &&
        data.cmd_push_descriptor_set_with_template2_khr != nullptr) {
        data.cmd_push_descriptor_set_with_template2 =
            reinterpret_cast<PFN_vkCmdPushDescriptorSetWithTemplate2>(
                data.cmd_push_descriptor_set_with_template2_khr);
    }
    if (data.cmd_push_descriptor_set_with_template2_khr == nullptr &&
        data.cmd_push_descriptor_set_with_template2 != nullptr) {
        data.cmd_push_descriptor_set_with_template2_khr =
            reinterpret_cast<PFN_vkCmdPushDescriptorSetWithTemplate2KHR>(
                data.cmd_push_descriptor_set_with_template2);
    }
#endif
    data.create_framebuffer =
        reinterpret_cast<PFN_vkCreateFramebuffer>(get("vkCreateFramebuffer"));
    data.destroy_framebuffer =
        reinterpret_cast<PFN_vkDestroyFramebuffer>(get("vkDestroyFramebuffer"));
    data.begin_command_buffer =
        reinterpret_cast<PFN_vkBeginCommandBuffer>(get("vkBeginCommandBuffer"));
    data.end_command_buffer =
        reinterpret_cast<PFN_vkEndCommandBuffer>(get("vkEndCommandBuffer"));
    data.reset_command_buffer =
        reinterpret_cast<PFN_vkResetCommandBuffer>(get("vkResetCommandBuffer"));
    data.free_command_buffers =
        reinterpret_cast<PFN_vkFreeCommandBuffers>(get("vkFreeCommandBuffers"));
    data.cmd_begin_render_pass =
        reinterpret_cast<PFN_vkCmdBeginRenderPass>(get("vkCmdBeginRenderPass"));
    data.cmd_end_render_pass =
        reinterpret_cast<PFN_vkCmdEndRenderPass>(get("vkCmdEndRenderPass"));
    data.cmd_begin_render_pass2 =
        reinterpret_cast<PFN_vkCmdBeginRenderPass2>(get("vkCmdBeginRenderPass2"));
    data.cmd_end_render_pass2 =
        reinterpret_cast<PFN_vkCmdEndRenderPass2>(get("vkCmdEndRenderPass2"));
    data.cmd_begin_render_pass2_khr =
        reinterpret_cast<PFN_vkCmdBeginRenderPass2KHR>(get("vkCmdBeginRenderPass2KHR"));
    if (data.cmd_begin_render_pass2_khr == nullptr) {
        data.cmd_begin_render_pass2_khr =
            reinterpret_cast<PFN_vkCmdBeginRenderPass2KHR>(data.cmd_begin_render_pass2);
    }
    data.cmd_end_render_pass2_khr =
        reinterpret_cast<PFN_vkCmdEndRenderPass2KHR>(get("vkCmdEndRenderPass2KHR"));
    if (data.cmd_end_render_pass2_khr == nullptr) {
        data.cmd_end_render_pass2_khr =
            reinterpret_cast<PFN_vkCmdEndRenderPass2KHR>(data.cmd_end_render_pass2);
    }
    data.cmd_begin_rendering =
        reinterpret_cast<PFN_vkCmdBeginRendering>(get("vkCmdBeginRendering"));
    data.cmd_end_rendering =
        reinterpret_cast<PFN_vkCmdEndRendering>(get("vkCmdEndRendering"));
    data.cmd_begin_rendering_khr =
        reinterpret_cast<PFN_vkCmdBeginRenderingKHR>(get("vkCmdBeginRenderingKHR"));
    if (data.cmd_begin_rendering_khr == nullptr) {
        data.cmd_begin_rendering_khr =
            reinterpret_cast<PFN_vkCmdBeginRenderingKHR>(data.cmd_begin_rendering);
    }
    data.cmd_end_rendering_khr =
        reinterpret_cast<PFN_vkCmdEndRenderingKHR>(get("vkCmdEndRenderingKHR"));
    if (data.cmd_end_rendering_khr == nullptr) {
        data.cmd_end_rendering_khr =
            reinterpret_cast<PFN_vkCmdEndRenderingKHR>(data.cmd_end_rendering);
    }
    data.cmd_bind_vertex_buffers =
        reinterpret_cast<PFN_vkCmdBindVertexBuffers>(get("vkCmdBindVertexBuffers"));
    data.cmd_bind_vertex_buffers2 =
        reinterpret_cast<PFN_vkCmdBindVertexBuffers2>(get("vkCmdBindVertexBuffers2"));
    data.cmd_bind_vertex_buffers2_ext =
        reinterpret_cast<PFN_vkCmdBindVertexBuffers2EXT>(get("vkCmdBindVertexBuffers2EXT"));
    if (data.cmd_bind_vertex_buffers2_ext == nullptr) {
        data.cmd_bind_vertex_buffers2_ext =
            reinterpret_cast<PFN_vkCmdBindVertexBuffers2EXT>(data.cmd_bind_vertex_buffers2);
    }
    data.cmd_draw = reinterpret_cast<PFN_vkCmdDraw>(get("vkCmdDraw"));
    data.cmd_draw_indexed = reinterpret_cast<PFN_vkCmdDrawIndexed>(get("vkCmdDrawIndexed"));
    data.cmd_draw_indirect =
        reinterpret_cast<PFN_vkCmdDrawIndirect>(get("vkCmdDrawIndirect"));
    data.cmd_draw_indexed_indirect =
        reinterpret_cast<PFN_vkCmdDrawIndexedIndirect>(get("vkCmdDrawIndexedIndirect"));
    data.cmd_draw_indirect_count =
        reinterpret_cast<PFN_vkCmdDrawIndirectCount>(get("vkCmdDrawIndirectCount"));
    data.cmd_draw_indexed_indirect_count = reinterpret_cast<PFN_vkCmdDrawIndexedIndirectCount>(
        get("vkCmdDrawIndexedIndirectCount"));
    data.cmd_draw_indirect_count_khr =
        reinterpret_cast<PFN_vkCmdDrawIndirectCountKHR>(get("vkCmdDrawIndirectCountKHR"));
    if (data.cmd_draw_indirect_count_khr == nullptr) {
        data.cmd_draw_indirect_count_khr =
            reinterpret_cast<PFN_vkCmdDrawIndirectCountKHR>(data.cmd_draw_indirect_count);
    }
    data.cmd_draw_indexed_indirect_count_khr =
        reinterpret_cast<PFN_vkCmdDrawIndexedIndirectCountKHR>(
            get("vkCmdDrawIndexedIndirectCountKHR"));
    if (data.cmd_draw_indexed_indirect_count_khr == nullptr) {
        data.cmd_draw_indexed_indirect_count_khr =
            reinterpret_cast<PFN_vkCmdDrawIndexedIndirectCountKHR>(
                data.cmd_draw_indexed_indirect_count);
    }
    data.cmd_dispatch = reinterpret_cast<PFN_vkCmdDispatch>(get("vkCmdDispatch"));
    data.cmd_dispatch_indirect =
        reinterpret_cast<PFN_vkCmdDispatchIndirect>(get("vkCmdDispatchIndirect"));
    data.cmd_trace_rays_khr =
        reinterpret_cast<PFN_vkCmdTraceRaysKHR>(get("vkCmdTraceRaysKHR"));
    data.cmd_trace_rays_indirect_khr =
        reinterpret_cast<PFN_vkCmdTraceRaysIndirectKHR>(get("vkCmdTraceRaysIndirectKHR"));
    data.cmd_trace_rays_indirect2_khr =
        reinterpret_cast<PFN_vkCmdTraceRaysIndirect2KHR>(get("vkCmdTraceRaysIndirect2KHR"));
    data.cmd_update_buffer =
        reinterpret_cast<PFN_vkCmdUpdateBuffer>(get("vkCmdUpdateBuffer"));
    data.cmd_fill_buffer = reinterpret_cast<PFN_vkCmdFillBuffer>(get("vkCmdFillBuffer"));
    data.fragment_stores_and_atomics = false;
    if (info->pEnabledFeatures != nullptr && info->pEnabledFeatures->fragmentStoresAndAtomics) {
        data.fragment_stores_and_atomics = true;
    } else {
        for (const auto* ext = reinterpret_cast<const VkBaseInStructure*>(info->pNext);
             ext != nullptr; ext = ext->pNext) {
            if (ext->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2) {
                const auto* f2 = reinterpret_cast<const VkPhysicalDeviceFeatures2*>(ext);
                if (f2->features.fragmentStoresAndAtomics) {
                    data.fragment_stores_and_atomics = true;
                }
                break;
            }
        }
    }
    data.get_image_memory_requirements = reinterpret_cast<PFN_vkGetImageMemoryRequirements>(
        get("vkGetImageMemoryRequirements"));
    data.allocate_memory = reinterpret_cast<PFN_vkAllocateMemory>(get("vkAllocateMemory"));
    data.bind_image_memory = reinterpret_cast<PFN_vkBindImageMemory>(get("vkBindImageMemory"));
    data.cmd_copy_image = reinterpret_cast<PFN_vkCmdCopyImage>(get("vkCmdCopyImage"));
    data.cmd_copy_buffer_to_image =
        reinterpret_cast<PFN_vkCmdCopyBufferToImage>(get("vkCmdCopyBufferToImage"));
    data.cmd_blit_image = reinterpret_cast<PFN_vkCmdBlitImage>(get("vkCmdBlitImage"));
    data.cmd_clear_attachments =
        reinterpret_cast<PFN_vkCmdClearAttachments>(get("vkCmdClearAttachments"));
    data.cmd_clear_depth_stencil_image =
        reinterpret_cast<PFN_vkCmdClearDepthStencilImage>(get("vkCmdClearDepthStencilImage"));
    data.create_semaphore = reinterpret_cast<PFN_vkCreateSemaphore>(get("vkCreateSemaphore"));
    data.destroy_semaphore =
        reinterpret_cast<PFN_vkDestroySemaphore>(get("vkDestroySemaphore"));
    data.create_fence = reinterpret_cast<PFN_vkCreateFence>(get("vkCreateFence"));
    data.destroy_fence = reinterpret_cast<PFN_vkDestroyFence>(get("vkDestroyFence"));
    data.wait_for_fences = reinterpret_cast<PFN_vkWaitForFences>(get("vkWaitForFences"));
    data.reset_fences = reinterpret_cast<PFN_vkResetFences>(get("vkResetFences"));
    data.queue_submit = reinterpret_cast<PFN_vkQueueSubmit>(get("vkQueueSubmit"));
    data.queue_submit2 = reinterpret_cast<PFN_vkQueueSubmit2>(get("vkQueueSubmit2"));
    data.queue_submit2_khr =
        reinterpret_cast<PFN_vkQueueSubmit2KHR>(get("vkQueueSubmit2KHR"));
    if (data.queue_submit2_khr == nullptr) {
        data.queue_submit2_khr =
            reinterpret_cast<PFN_vkQueueSubmit2KHR>(data.queue_submit2);
    }
#ifdef VK_EXT_descriptor_heap
    if (outer && active_before && DrsViewport::Active() && info != nullptr) {
        bool has_heap_ext = false;
        for (const char* ext : extensions) {
            if (ext != nullptr && std::strcmp(ext, VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME) == 0) {
                has_heap_ext = true;
                break;
            }
        }
        bool has_heap_feat = false;
        for (const auto* node = static_cast<const VkBaseInStructure*>(info->pNext); node != nullptr;
             node = node->pNext) {
            if (node->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT) {
                has_heap_feat =
                    reinterpret_cast<const VkPhysicalDeviceDescriptorHeapFeaturesEXT*>(node)
                        ->descriptorHeap == VK_TRUE;
                break;
            }
        }
        if (has_heap_ext && has_heap_feat) {
            auto get_bda = data.get_buffer_device_address;
            if (get_bda == nullptr) {
                get_bda = reinterpret_cast<PFN_vkGetBufferDeviceAddress>(
                    data.get_buffer_device_address_khr);
            }
            if (get_bda == nullptr) {
                get_bda = reinterpret_cast<PFN_vkGetBufferDeviceAddress>(
                    data.get_buffer_device_address_ext);
            }
            bool has_shader_int64 =
                (info->pEnabledFeatures != nullptr &&
                 info->pEnabledFeatures->shaderInt64 == VK_TRUE);
            if (!has_shader_int64) {
                for (const auto* node = static_cast<const VkBaseInStructure*>(info->pNext);
                     node != nullptr; node = node->pNext) {
                    if (node->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2) {
                        has_shader_int64 =
                            reinterpret_cast<const VkPhysicalDeviceFeatures2*>(node)
                                ->features.shaderInt64 == VK_TRUE;
                        break;
                    }
                }
            }
            DrsHeap::NoteDevice(*device, physical, instance, next_gipa, data.create_buffer,
                                data.destroy_buffer, data.get_buffer_memory_requirements,
                                data.allocate_memory, data.free_memory, data.bind_buffer_memory,
                                data.map_memory, data.unmap_memory, get_bda, has_shader_int64);
        }
    }
#endif
    std::unique_lock guard{lock};
    devices[Slot][Key(*device)] = std::make_unique<DeviceData>(std::move(data));
    detail::g_device_epoch.fetch_add(1, std::memory_order_acq_rel);
    return VK_SUCCESS;
}

template <size_t Slot>
VKAPI_ATTR void VKAPI_CALL DestroyDevice(VkDevice device, const VkAllocationCallbacks* allocator) {
    if (device == VK_NULL_HANDLE) {
        return; // vkDestroyDevice(VK_NULL_HANDLE) is a legal no-op
    }
    PFN_vkDestroyDevice destroy = nullptr;
    bool device_gone = false;
    bool last_device = false;
    void* const key = Key(device);
    {
        std::shared_lock guard{lock};
        const auto it = devices[Slot].find(key);
        if (it != devices[Slot].end()) {
            destroy = it->second->destroy;
        }
        device_gone = true;
        for (size_t s = 0; s < kLayerSlotCount; ++s) {
            if (s != Slot && devices[s].find(key) != devices[s].end()) {
                device_gone = false;
            }
        }
    }
    if (device_gone) {
        // Drop only what belongs to this device once all slots in the chain have torn it down,
        // before erasing devices[Slot][key] so Device(device) stays resolvable while internal
        // Vulkan resources are destroyed.
        Descriptors::PrintStats();
        Overlay::ForgetDevice(device);
        DrsHeap::ForgetDevice(device);
        DrsViewport::ForgetDevice(device);
        Frames::ForgetDevice(device);
        Descriptors::ForgetDevice(device);
    }
    {
        std::unique_lock guard{lock};
        detail::g_device_epoch.fetch_add(1, std::memory_order_acq_rel);
        devices[Slot].erase(key);
        last_device = true;
        for (size_t s = 0; s < kLayerSlotCount; ++s) {
            if (!devices[s].empty()) {
                last_device = false;
            }
        }
    }
    if (last_device) {
        if (Frames::Enabled()) {
            Frames::Reset();
        }
        Catalog::ResetDeviceState();
    }
    if (destroy != nullptr) {
        destroy(device, allocator);
    }
}

/// Commands the Insert menu needs even when frame capture is off: it has to see the swapchain and
/// own vkQueuePresentKHR to draw over the presented image. They stay cheap wrappers that forward.
bool IsOverlayHook(const char* name) {
    return std::strcmp(name, "vkCreateSwapchainKHR") == 0 ||
           std::strcmp(name, "vkDestroySwapchainKHR") == 0 ||
           std::strcmp(name, "vkGetSwapchainImagesKHR") == 0 ||
           std::strcmp(name, "vkQueuePresentKHR") == 0;
}

bool IsFrameHook(const char* name) {
    static const char* const names[] = {
        "vkBeginCommandBuffer",       "vkEndCommandBuffer",         "vkResetCommandBuffer",
        "vkFreeCommandBuffers",       "vkAllocateCommandBuffers",
        "vkResetCommandPool",         "vkDestroyCommandPool",
        "vkCmdBeginRenderPass",
        "vkCmdEndRenderPass",         "vkCmdBeginRenderPass2",
        "vkCmdEndRenderPass2",        "vkCmdBeginRenderPass2KHR",
        "vkCmdEndRenderPass2KHR",     "vkCmdBeginRendering",
        "vkCmdEndRendering",          "vkCmdBeginRenderingKHR",
        "vkCmdEndRenderingKHR",       "vkCmdClearAttachments",
        "vkCmdClearDepthStencilImage", "vkCmdSetViewport",
        "vkCmdSetScissor",            "vkCmdSetViewportWithCount",
        "vkCmdSetViewportWithCountEXT", "vkCmdSetScissorWithCount",
        "vkCmdSetScissorWithCountEXT", "vkCmdPipelineBarrier",
        "vkCmdPipelineBarrier2",      "vkCmdPipelineBarrier2KHR",
        "vkCmdBindVertexBuffers",
        "vkCmdBindVertexBuffers2",    "vkCmdBindVertexBuffers2EXT",
        "vkCmdDraw",                  "vkCmdDrawIndexed",
        "vkCmdDrawIndirect",          "vkCmdDrawIndexedIndirect",
        "vkCmdDrawIndirectCount",     "vkCmdDrawIndexedIndirectCount",
        "vkCmdDrawIndirectCountKHR",  "vkCmdDrawIndexedIndirectCountKHR",
        "vkCmdDispatch",              "vkCmdDispatchIndirect",
        "vkCmdTraceRaysKHR",          "vkCmdTraceRaysIndirectKHR",
        "vkCmdTraceRaysIndirect2KHR",
        "vkCmdSetViewport",           "vkCmdSetScissor",
        "vkCmdSetViewportWithCount",  "vkCmdSetViewportWithCountEXT",
        "vkCmdSetScissorWithCount",   "vkCmdSetScissorWithCountEXT",
        "vkCmdPipelineBarrier",       "vkCmdPipelineBarrier2",
        "vkCmdPipelineBarrier2KHR",
        "vkCmdUpdateBuffer",
        "vkCreateImage",              "vkDestroyImage",
        "vkUpdateDescriptorSets",     "vkAllocateDescriptorSets",
        "vkFreeDescriptorSets",       "vkCmdBindDescriptorSets",
        "vkCmdPushDescriptorSetKHR",  "vkCmdPushDescriptorSetWithTemplateKHR",
        "vkCmdPushDescriptorSet2KHR", "vkCmdPushDescriptorSetWithTemplate2KHR",
        "vkCmdPushConstants",
#ifdef VK_VERSION_1_4
        "vkCmdBindDescriptorSets2",
        "vkCmdPushDescriptorSet2",
        "vkCmdPushDescriptorSetWithTemplate",
        "vkCmdPushDescriptorSetWithTemplate2",
#endif
#ifdef VK_KHR_maintenance6
        "vkCmdBindDescriptorSets2KHR",
#endif
#ifdef VK_VERSION_1_4
        "vkCmdPushConstants2",
#endif
#ifdef VK_KHR_maintenance6
        "vkCmdPushConstants2KHR",
#endif
        "vkUpdateDescriptorSetWithTemplate", "vkUpdateDescriptorSetWithTemplateKHR",
        "vkCreateDescriptorUpdateTemplate", "vkCreateDescriptorUpdateTemplateKHR",
        "vkDestroyDescriptorUpdateTemplate", "vkDestroyDescriptorUpdateTemplateKHR",
        "vkCreateBuffer",             "vkDestroyBuffer",
        "vkBindBufferMemory",         "vkBindBufferMemory2",
        "vkGetBufferDeviceAddress",   "vkGetBufferDeviceAddressKHR",
        "vkGetBufferDeviceAddressEXT", "vkMapMemory",
        "vkMapMemory2",               "vkMapMemory2KHR",
        "vkUnmapMemory",              "vkUnmapMemory2",
        "vkUnmapMemory2KHR",          "vkCreateDescriptorSetLayout",
        "vkAllocateMemory",           "vkFreeMemory",
        "vkDestroyDescriptorSetLayout", "vkCreatePipelineLayout",
        "vkDestroyPipelineLayout",    "vkGetDescriptorEXT",
        "vkCmdBindDescriptorBuffersEXT", "vkCmdSetDescriptorBufferOffsetsEXT",
#ifdef VK_EXT_descriptor_buffer
        "vkCmdSetDescriptorBufferOffsets2EXT",
#endif
        "vkResetDescriptorPool",      "vkDestroyDescriptorPool",
        "vkCreateSwapchainKHR",       "vkDestroySwapchainKHR",
        "vkGetSwapchainImagesKHR",    "vkCreateImageView",
        "vkDestroyImageView",         "vkCreateFramebuffer",
        "vkDestroyFramebuffer",       "vkQueueSubmit",
        "vkQueueSubmit2",             "vkQueueSubmit2KHR",
        "vkGetDeviceQueue",           "vkGetDeviceQueue2",
    };
    for (const char* candidate : names) {
        if (std::strcmp(name, candidate) == 0) {
            return true;
        }
    }
    return false;
}

PFN_vkVoidFunction Own(const char* name) {
    struct Entry {
        const char* name;
        PFN_vkVoidFunction function;
    };
    static const Entry entries[] = {
        {"vkCreateShaderModule", reinterpret_cast<PFN_vkVoidFunction>(&CreateShaderModule)},
        {"vkDestroyShaderModule", reinterpret_cast<PFN_vkVoidFunction>(&DestroyShaderModule)},
        {"vkCreateGraphicsPipelines", reinterpret_cast<PFN_vkVoidFunction>(&CreateGraphicsPipelines)},
        {"vkCreateComputePipelines", reinterpret_cast<PFN_vkVoidFunction>(&CreateComputePipelines)},
        {"vkCreateRayTracingPipelinesKHR",
         reinterpret_cast<PFN_vkVoidFunction>(&CreateRayTracingPipelinesKHR)},
        {"vkDestroyPipeline", reinterpret_cast<PFN_vkVoidFunction>(&DestroyPipeline)},
        {"vkCreateRenderPass", reinterpret_cast<PFN_vkVoidFunction>(&CreateRenderPass)},
        {"vkCreateRenderPass2", reinterpret_cast<PFN_vkVoidFunction>(&CreateRenderPass2)},
        {"vkCreateRenderPass2KHR", reinterpret_cast<PFN_vkVoidFunction>(&CreateRenderPass2KHR)},
        {"vkDestroyRenderPass", reinterpret_cast<PFN_vkVoidFunction>(&DestroyRenderPass)},
        {"vkCmdBindPipeline", reinterpret_cast<PFN_vkVoidFunction>(&CmdBindPipeline)},
        {"vkQueuePresentKHR", reinterpret_cast<PFN_vkVoidFunction>(&QueuePresent)},
        // BINE_SHADER_FRAMES hooks; vkGetDeviceProcAddr hides them when the variable is unset.
        {"vkBeginCommandBuffer", reinterpret_cast<PFN_vkVoidFunction>(&BeginCommandBuffer)},
        {"vkEndCommandBuffer", reinterpret_cast<PFN_vkVoidFunction>(&EndCommandBuffer)},
        {"vkResetCommandBuffer", reinterpret_cast<PFN_vkVoidFunction>(&ResetCommandBuffer)},
        {"vkFreeCommandBuffers", reinterpret_cast<PFN_vkVoidFunction>(&FreeCommandBuffers)},
        {"vkAllocateCommandBuffers",
         reinterpret_cast<PFN_vkVoidFunction>(&AllocateCommandBuffers)},
        {"vkResetCommandPool", reinterpret_cast<PFN_vkVoidFunction>(&ResetCommandPool)},
        {"vkDestroyCommandPool", reinterpret_cast<PFN_vkVoidFunction>(&DestroyCommandPool)},
        {"vkCmdBeginRenderPass", reinterpret_cast<PFN_vkVoidFunction>(&CmdBeginRenderPass)},
        {"vkCmdEndRenderPass", reinterpret_cast<PFN_vkVoidFunction>(&CmdEndRenderPass)},
        {"vkCmdBeginRenderPass2", reinterpret_cast<PFN_vkVoidFunction>(&CmdBeginRenderPass2)},
        {"vkCmdEndRenderPass2", reinterpret_cast<PFN_vkVoidFunction>(&CmdEndRenderPass2)},
        {"vkCmdBeginRenderPass2KHR",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdBeginRenderPass2KHR)},
        {"vkCmdEndRenderPass2KHR", reinterpret_cast<PFN_vkVoidFunction>(&CmdEndRenderPass2KHR)},
        {"vkCmdBeginRendering", reinterpret_cast<PFN_vkVoidFunction>(&CmdBeginRendering)},
        {"vkCmdEndRendering", reinterpret_cast<PFN_vkVoidFunction>(&CmdEndRendering)},
        {"vkCmdBeginRenderingKHR", reinterpret_cast<PFN_vkVoidFunction>(&CmdBeginRenderingKHR)},
        {"vkCmdEndRenderingKHR", reinterpret_cast<PFN_vkVoidFunction>(&CmdEndRenderingKHR)},
        {"vkCmdClearAttachments", reinterpret_cast<PFN_vkVoidFunction>(&CmdClearAttachments)},
        {"vkCmdClearDepthStencilImage",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdClearDepthStencilImage)},
        {"vkCmdSetViewport", reinterpret_cast<PFN_vkVoidFunction>(&CmdSetViewport)},
        {"vkCmdSetScissor", reinterpret_cast<PFN_vkVoidFunction>(&CmdSetScissor)},
        {"vkCmdSetViewportWithCount",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdSetViewportWithCount)},
        {"vkCmdSetViewportWithCountEXT",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdSetViewportWithCountEXT)},
        {"vkCmdSetScissorWithCount",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdSetScissorWithCount)},
        {"vkCmdSetScissorWithCountEXT",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdSetScissorWithCountEXT)},
        {"vkCmdPipelineBarrier", reinterpret_cast<PFN_vkVoidFunction>(&CmdPipelineBarrier)},
        {"vkCmdPipelineBarrier2", reinterpret_cast<PFN_vkVoidFunction>(&CmdPipelineBarrier2)},
        {"vkCmdPipelineBarrier2KHR",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdPipelineBarrier2KHR)},
        {"vkCmdBindVertexBuffers",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdBindVertexBuffers)},
        {"vkCmdBindVertexBuffers2",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdBindVertexBuffers2)},
        {"vkCmdBindVertexBuffers2EXT",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdBindVertexBuffers2EXT)},
        {"vkCmdDraw", reinterpret_cast<PFN_vkVoidFunction>(&CmdDraw)},
        {"vkCmdDrawIndexed", reinterpret_cast<PFN_vkVoidFunction>(&CmdDrawIndexed)},
        {"vkCmdDrawIndirect", reinterpret_cast<PFN_vkVoidFunction>(&CmdDrawIndirect)},
        {"vkCmdDrawIndexedIndirect",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdDrawIndexedIndirect)},
        {"vkCmdDrawIndirectCount", reinterpret_cast<PFN_vkVoidFunction>(&CmdDrawIndirectCount)},
        {"vkCmdDrawIndexedIndirectCount",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdDrawIndexedIndirectCount)},
        {"vkCmdDrawIndirectCountKHR",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdDrawIndirectCountKHR)},
        {"vkCmdDrawIndexedIndirectCountKHR",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdDrawIndexedIndirectCountKHR)},
        {"vkCmdDispatch", reinterpret_cast<PFN_vkVoidFunction>(&CmdDispatch)},
        {"vkCmdDispatchIndirect", reinterpret_cast<PFN_vkVoidFunction>(&CmdDispatchIndirect)},
        {"vkCmdTraceRaysKHR", reinterpret_cast<PFN_vkVoidFunction>(&CmdTraceRaysKHR)},
        {"vkCmdTraceRaysIndirectKHR",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdTraceRaysIndirectKHR)},
        {"vkCmdTraceRaysIndirect2KHR",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdTraceRaysIndirect2KHR)},
        {"vkCmdSetViewport", reinterpret_cast<PFN_vkVoidFunction>(&CmdSetViewport)},
        {"vkCmdSetScissor", reinterpret_cast<PFN_vkVoidFunction>(&CmdSetScissor)},
        {"vkCmdSetViewportWithCount",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdSetViewportWithCount)},
        {"vkCmdSetViewportWithCountEXT",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdSetViewportWithCountEXT)},
        {"vkCmdSetScissorWithCount",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdSetScissorWithCount)},
        {"vkCmdSetScissorWithCountEXT",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdSetScissorWithCountEXT)},
        {"vkCmdPipelineBarrier", reinterpret_cast<PFN_vkVoidFunction>(&CmdPipelineBarrier)},
        {"vkCmdPipelineBarrier2", reinterpret_cast<PFN_vkVoidFunction>(&CmdPipelineBarrier2)},
        {"vkCmdPipelineBarrier2KHR",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdPipelineBarrier2KHR)},
        {"vkCmdUpdateBuffer", reinterpret_cast<PFN_vkVoidFunction>(&CmdUpdateBuffer)},
        {"vkCreateImage", reinterpret_cast<PFN_vkVoidFunction>(&CreateImage)},
        {"vkDestroyImage", reinterpret_cast<PFN_vkVoidFunction>(&DestroyImage)},
        {"vkUpdateDescriptorSets", reinterpret_cast<PFN_vkVoidFunction>(&UpdateDescriptorSets)},
        {"vkAllocateDescriptorSets",
         reinterpret_cast<PFN_vkVoidFunction>(&AllocateDescriptorSets)},
        {"vkFreeDescriptorSets", reinterpret_cast<PFN_vkVoidFunction>(&FreeDescriptorSets)},
        {"vkResetDescriptorPool", reinterpret_cast<PFN_vkVoidFunction>(&ResetDescriptorPool)},
        {"vkDestroyDescriptorPool",
         reinterpret_cast<PFN_vkVoidFunction>(&DestroyDescriptorPool)},
        {"vkUpdateDescriptorSetWithTemplate",
         reinterpret_cast<PFN_vkVoidFunction>(&UpdateDescriptorSetWithTemplate)},
        {"vkUpdateDescriptorSetWithTemplateKHR",
         reinterpret_cast<PFN_vkVoidFunction>(&UpdateDescriptorSetWithTemplateKHR)},
        {"vkCreateDescriptorUpdateTemplate",
         reinterpret_cast<PFN_vkVoidFunction>(&CreateDescriptorUpdateTemplate)},
        {"vkCreateDescriptorUpdateTemplateKHR",
         reinterpret_cast<PFN_vkVoidFunction>(&CreateDescriptorUpdateTemplateKHR)},
        {"vkDestroyDescriptorUpdateTemplate",
         reinterpret_cast<PFN_vkVoidFunction>(&DestroyDescriptorUpdateTemplate)},
        {"vkDestroyDescriptorUpdateTemplateKHR",
         reinterpret_cast<PFN_vkVoidFunction>(&DestroyDescriptorUpdateTemplateKHR)},
        {"vkCreateBuffer", reinterpret_cast<PFN_vkVoidFunction>(&CreateBuffer)},
        {"vkDestroyBuffer", reinterpret_cast<PFN_vkVoidFunction>(&DestroyBuffer)},
        {"vkBindBufferMemory", reinterpret_cast<PFN_vkVoidFunction>(&BindBufferMemory)},
        {"vkBindBufferMemory2", reinterpret_cast<PFN_vkVoidFunction>(&BindBufferMemory2)},
        {"vkGetBufferDeviceAddress",
         reinterpret_cast<PFN_vkVoidFunction>(&GetBufferDeviceAddress)},
        {"vkGetBufferDeviceAddressKHR",
         reinterpret_cast<PFN_vkVoidFunction>(&GetBufferDeviceAddressKHR)},
        {"vkGetBufferDeviceAddressEXT",
         reinterpret_cast<PFN_vkVoidFunction>(&GetBufferDeviceAddressEXT)},
        {"vkMapMemory", reinterpret_cast<PFN_vkVoidFunction>(&MapMemory)},
        {"vkMapMemory2", reinterpret_cast<PFN_vkVoidFunction>(&MapMemory2)},
        {"vkMapMemory2KHR", reinterpret_cast<PFN_vkVoidFunction>(&MapMemory2KHR)},
        {"vkUnmapMemory", reinterpret_cast<PFN_vkVoidFunction>(&UnmapMemory)},
        {"vkUnmapMemory2", reinterpret_cast<PFN_vkVoidFunction>(&UnmapMemory2)},
        {"vkUnmapMemory2KHR", reinterpret_cast<PFN_vkVoidFunction>(&UnmapMemory2KHR)},
        {"vkAllocateMemory", reinterpret_cast<PFN_vkVoidFunction>(&AllocateMemory)},
        {"vkFreeMemory", reinterpret_cast<PFN_vkVoidFunction>(&FreeMemory)},
        {"vkCreateDescriptorSetLayout",
         reinterpret_cast<PFN_vkVoidFunction>(&CreateDescriptorSetLayout)},
        {"vkDestroyDescriptorSetLayout",
         reinterpret_cast<PFN_vkVoidFunction>(&DestroyDescriptorSetLayout)},
        {"vkCreatePipelineLayout",
         reinterpret_cast<PFN_vkVoidFunction>(&CreatePipelineLayout)},
        {"vkDestroyPipelineLayout",
         reinterpret_cast<PFN_vkVoidFunction>(&DestroyPipelineLayout)},
        {"vkGetDescriptorEXT", reinterpret_cast<PFN_vkVoidFunction>(&GetDescriptorEXT)},
        {"vkCmdBindDescriptorBuffersEXT",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdBindDescriptorBuffersEXT)},
        {"vkCmdSetDescriptorBufferOffsetsEXT",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdSetDescriptorBufferOffsetsEXT)},
#ifdef VK_EXT_descriptor_buffer
        {"vkCmdSetDescriptorBufferOffsets2EXT",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdSetDescriptorBufferOffsets2EXT)},
#endif
#ifdef VK_EXT_descriptor_heap
        {"vkWriteResourceDescriptorsEXT",
         reinterpret_cast<PFN_vkVoidFunction>(&WriteResourceDescriptorsEXT)},
        {"vkWriteSamplerDescriptorsEXT",
         reinterpret_cast<PFN_vkVoidFunction>(&WriteSamplerDescriptorsEXT)},
        {"vkCmdBindResourceHeapEXT",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdBindResourceHeapEXT)},
        {"vkCmdBindSamplerHeapEXT",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdBindSamplerHeapEXT)},
        {"vkCmdPushDataEXT", reinterpret_cast<PFN_vkVoidFunction>(&CmdPushDataEXT)},
#endif
        {"vkCmdBindDescriptorSets",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdBindDescriptorSets)},
#ifdef VK_VERSION_1_4
        {"vkCmdBindDescriptorSets2",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdBindDescriptorSets2)},
#endif
#ifdef VK_KHR_maintenance6
        {"vkCmdBindDescriptorSets2KHR",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdBindDescriptorSets2KHR)},
#endif
        {"vkCmdPushDescriptorSetKHR",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdPushDescriptorSetKHR)},
        {"vkCmdPushDescriptorSetWithTemplateKHR",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdPushDescriptorSetWithTemplateKHR)},
#ifdef VK_VERSION_1_4
        {"vkCmdPushDescriptorSet2",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdPushDescriptorSet2)},
        {"vkCmdPushDescriptorSetWithTemplate",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdPushDescriptorSetWithTemplate)},
        {"vkCmdPushDescriptorSetWithTemplate2",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdPushDescriptorSetWithTemplate2)},
#endif
#ifdef VK_KHR_maintenance6
        {"vkCmdPushDescriptorSet2KHR",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdPushDescriptorSet2KHR)},
        {"vkCmdPushDescriptorSetWithTemplate2KHR",
         reinterpret_cast<PFN_vkVoidFunction>(&CmdPushDescriptorSetWithTemplate2KHR)},
#endif
        {"vkCmdPushConstants", reinterpret_cast<PFN_vkVoidFunction>(&CmdPushConstants)},
#ifdef VK_VERSION_1_4
        {"vkCmdPushConstants2", reinterpret_cast<PFN_vkVoidFunction>(&CmdPushConstants2)},
#endif
#ifdef VK_KHR_maintenance6
        {"vkCmdPushConstants2KHR", reinterpret_cast<PFN_vkVoidFunction>(&CmdPushConstants2KHR)},
#endif
        {"vkCreateSwapchainKHR", reinterpret_cast<PFN_vkVoidFunction>(&CreateSwapchainKHR)},
        {"vkDestroySwapchainKHR", reinterpret_cast<PFN_vkVoidFunction>(&DestroySwapchainKHR)},
        {"vkGetSwapchainImagesKHR", reinterpret_cast<PFN_vkVoidFunction>(&GetSwapchainImagesKHR)},
        {"vkCreateImageView", reinterpret_cast<PFN_vkVoidFunction>(&CreateImageView)},
        {"vkDestroyImageView", reinterpret_cast<PFN_vkVoidFunction>(&DestroyImageView)},
        {"vkCreateFramebuffer", reinterpret_cast<PFN_vkVoidFunction>(&CreateFramebuffer)},
        {"vkDestroyFramebuffer", reinterpret_cast<PFN_vkVoidFunction>(&DestroyFramebuffer)},
        {"vkQueueSubmit", reinterpret_cast<PFN_vkVoidFunction>(&QueueSubmit)},
        {"vkQueueSubmit2", reinterpret_cast<PFN_vkVoidFunction>(&QueueSubmit2)},
        {"vkQueueSubmit2KHR", reinterpret_cast<PFN_vkVoidFunction>(&QueueSubmit2KHR)},
        {"vkGetDeviceQueue", reinterpret_cast<PFN_vkVoidFunction>(&GetDeviceQueue)},
        {"vkGetDeviceQueue2", reinterpret_cast<PFN_vkVoidFunction>(&GetDeviceQueue2)},
        {"vkSetDebugUtilsObjectNameEXT", reinterpret_cast<PFN_vkVoidFunction>(&SetDebugUtilsObjectName)},
    };
    for (const Entry& entry : entries) {
        if (std::strcmp(name, entry.name) == 0) {
            return entry.function;
        }
    }
    return nullptr;
}

bool IsDescriptorHeapHook(const char* name) {
#ifdef VK_EXT_descriptor_heap
    static const char* const names[] = {
        "vkWriteResourceDescriptorsEXT",
        "vkWriteSamplerDescriptorsEXT",
        "vkCmdBindResourceHeapEXT",
        "vkCmdBindSamplerHeapEXT",
        "vkCmdPushDataEXT",
    };
    for (const char* candidate : names) {
        if (std::strcmp(name, candidate) == 0) {
            return true;
        }
    }
#else
    (void)name;
#endif
    return false;
}

template <size_t Slot>
PFN_vkVoidFunction GetDeviceProcAddrImpl(VkDevice device, const char* name) {
    if (name == nullptr) {
        return nullptr;
    }
    // A caller that keeps this pointer instead of the loader's would otherwise bypass the layer
    // (and leak the device record in vkDestroyDevice).
    if (std::strcmp(name, "vkGetDeviceProcAddr") == 0) {
        return SelfGdpa<Slot>();
    }
    if (std::strcmp(name, "vkDestroyDevice") == 0) {
        return reinterpret_cast<PFN_vkVoidFunction>(&DestroyDevice<Slot>);
    }
    if (!ImplicitProfile::Active()) {
        // Zero-overhead passthrough: the next layer/driver's entry points for every device command
        // (vkDestroyDevice stays ours so the per-slot bookkeeping is released).
        return ResolveGdpa<Slot>(device, name);
    }
    if (PFN_vkVoidFunction own = Own(name)) {
        if (IsFrameHook(name)) {
            // Do not claim a command the next layer/ICD does not have; with the capture off the
            // hook is not ours at all.
            const PFN_vkVoidFunction next = ResolveGdpa<Slot>(device, name);
            const bool overlay_needs = IsOverlayHook(name) && Overlay::Enabled();
            if (next == nullptr || (!Frames::Enabled() && !overlay_needs)) {
                return next;
            }
        } else if (IsDescriptorHeapHook(name)) {
            const PFN_vkVoidFunction next = ResolveGdpa<Slot>(device, name);
            if (next == nullptr || !DrsViewport::Active() || !DrsHeap::HeapMode(device)) {
                return next;
            }
        } else if (std::strcmp(name, "vkCreateRayTracingPipelinesKHR") == 0) {
            if (ResolveGdpa<Slot>(device, name) == nullptr) {
                return nullptr;
            }
        }
        return own;
    }
    return ResolveGdpa<Slot>(device, name);
}

template <size_t Slot>
PFN_vkVoidFunction GetInstanceProcAddrImpl(VkInstance instance, const char* name) {
    if (name == nullptr) {
        return nullptr;
    }
    if (std::strcmp(name, "vkCreateInstance") == 0) {
        return reinterpret_cast<PFN_vkVoidFunction>(&CreateInstance<Slot>);
    }
    if (std::strcmp(name, "vkDestroyInstance") == 0) {
        return reinterpret_cast<PFN_vkVoidFunction>(&DestroyInstance<Slot>);
    }
    if (std::strcmp(name, "vkCreateDevice") == 0) {
        return reinterpret_cast<PFN_vkVoidFunction>(&CreateDevice<Slot>);
    }
    if (const auto fixed = [&]() -> PFN_vkVoidFunction {
            const std::string_view fn_name{name};
            if (fn_name == "vkEnumerateDeviceExtensionProperties") {
                return reinterpret_cast<PFN_vkVoidFunction>(&EnumerateDeviceExtensionProperties<Slot>);
            }
            if (fn_name == "vkGetInstanceProcAddr") {
                return SelfGipa<Slot>();
            }
            if (fn_name == "vkGetDeviceProcAddr") {
                return SelfGdpa<Slot>();
            }
            if (instance != VK_NULL_HANDLE && fn_name == "vkDestroyDevice") {
                return reinterpret_cast<PFN_vkVoidFunction>(&DestroyDevice<Slot>);
            }
            return nullptr;
        }()) {
        return fixed;
    }
    if (!ImplicitProfile::Active()) {
        return instance == VK_NULL_HANDLE ? nullptr : ResolveGipa<Slot>(instance, name);
    }
    if (const std::string_view fn_name{name};
        fn_name == "vkGetPhysicalDeviceFeatures2" || fn_name == "vkGetPhysicalDeviceFeatures2KHR") {
        // Claim the wrapper only when an instance-level implementation exists: on a Vulkan 1.0
        // instance without VK_KHR_get_physical_device_properties2 the next layer returns null and
        // the wrapper would dereference a null get_features2.
        const bool backed = instance != VK_NULL_HANDLE && ResolveGipa<Slot>(instance, name) != nullptr;
        return backed ? reinterpret_cast<PFN_vkVoidFunction>(&GetPhysicalDeviceFeatures2<Slot>)
                      : nullptr;
    }
    if (PFN_vkVoidFunction own = Own(name)) {
        if (IsFrameHook(name)) {
            if (instance == VK_NULL_HANDLE) {
                return nullptr; // device-level commands are not reachable through a null instance
            }
            const PFN_vkVoidFunction next_fn = ResolveGipa<Slot>(instance, name);
            const bool overlay_needs = IsOverlayHook(name) && Overlay::Enabled();
            if (next_fn == nullptr || (!Frames::Enabled() && !overlay_needs)) {
                return next_fn;
            }
        } else if (IsDescriptorHeapHook(name)) {
            if (instance == VK_NULL_HANDLE) {
                return nullptr;
            }
            const PFN_vkVoidFunction next_fn = ResolveGipa<Slot>(instance, name);
            if (next_fn == nullptr || !DrsViewport::Active()) {
                return next_fn;
            }
        } else if (std::strcmp(name, "vkCreateRayTracingPipelinesKHR") == 0) {
            if (instance == VK_NULL_HANDLE || ResolveGipa<Slot>(instance, name) == nullptr) {
                return nullptr;
            }
        }
        return own;
    }
    if (instance == VK_NULL_HANDLE) {
        return nullptr;
    }
    return ResolveGipa<Slot>(instance, name);
}

} // namespace

} // namespace BineShaderMods

using namespace BineShaderMods;

BINE_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice device,
                                                                         const char* name) {
    return GetDeviceProcAddrImpl<kLayerSlotExplicit>(device, name);
}

BINE_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance,
                                                                           const char* name) {
    return GetInstanceProcAddrImpl<kLayerSlotExplicit>(instance, name);
}

BINE_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
bine_implicit_GetDeviceProcAddr(VkDevice device, const char* name) {
    return GetDeviceProcAddrImpl<kLayerSlotImplicit>(device, name);
}

BINE_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
bine_implicit_GetInstanceProcAddr(VkInstance instance, const char* name) {
    return GetInstanceProcAddrImpl<kLayerSlotImplicit>(instance, name);
}
