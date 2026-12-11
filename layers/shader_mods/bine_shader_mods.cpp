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
#include "drs_profile.h"
#include "drs_perf_flags.h"
#include "drs_heap.h"
#include "drs_viewport.h"
#include "descriptor_buffer_tracker.h"
#include "overlay_model.h"
#include "overlay_render.h"

#include <xxhash.h>
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>
#include <vulkan/utility/vk_safe_struct.hpp>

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

#ifndef VK_KHR_maintenance4
#define VK_KHR_maintenance4 1
#define VK_KHR_MAINTENANCE_4_EXTENSION_NAME "VK_KHR_maintenance4"
#endif

#include <vector>
#include <unordered_set>
#include <unordered_map>
#include <string>
#include <mutex>
#include <memory>
#include <fstream>
#include <cstring>
#include <ctime>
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
    uint32_t api_version = VK_API_VERSION_1_0;
    bool has_phys_dev_props2 = false;
    PFN_vkGetInstanceProcAddr next_gipa = nullptr;
    PFN_vkDestroyInstance destroy = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties enumerate_device_extensions = nullptr;
    PFN_vkGetPhysicalDeviceProperties get_properties = nullptr;
    PFN_vkGetPhysicalDeviceFeatures get_features = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2 get_features2 = nullptr;
};

uint32_t ApiMajorMinor(uint32_t ver) {
    return VK_MAKE_API_VERSION(0, VK_API_VERSION_MAJOR(ver), VK_API_VERSION_MINOR(ver), 0);
}

bool IsPromotedToVulkan12FeatureStruct(VkStructureType st) {
    switch (st) {
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES:
        return true;
    default:
        return false;
    }
}

bool IsPromotedToVulkan13FeatureStruct(VkStructureType st) {
    switch (st) {
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES:
        return true;
    default:
        return false;
    }
}

uint32_t InspectEnabledUpscalerCaps(const VkDeviceCreateInfo* ci) {
    if (ci == nullptr) {
        return 0u;
    }
    uint32_t caps = kDevCapKnown;
    for (uint32_t i = 0; i < ci->enabledExtensionCount; ++i) {
        const char* ext = ci->ppEnabledExtensionNames != nullptr ? ci->ppEnabledExtensionNames[i]
                                                                 : nullptr;
        if (ext != nullptr &&
            std::strcmp(ext, VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME) == 0) {
            caps |= kDevCapComputeShaderDerivativesExt;
        }
    }
    if (ci->pEnabledFeatures != nullptr) {
        if (ci->pEnabledFeatures->shaderInt16) {
            caps |= kDevCapShaderInt16;
        }
        if (ci->pEnabledFeatures->shaderStorageImageExtendedFormats) {
            caps |= kDevCapStorageImageExtendedFormats;
        }
        if (ci->pEnabledFeatures->shaderStorageImageWriteWithoutFormat) {
            caps |= kDevCapStorageImageWriteWithoutFormat;
        }
    }
    for (const auto* node = static_cast<const VkBaseInStructure*>(ci->pNext); node != nullptr;
         node = node->pNext) {
        switch (node->sType) {
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: {
            const auto* f2 = reinterpret_cast<const VkPhysicalDeviceFeatures2*>(node);
            if (f2->features.shaderInt16) {
                caps |= kDevCapShaderInt16;
            }
            if (f2->features.shaderStorageImageExtendedFormats) {
                caps |= kDevCapStorageImageExtendedFormats;
            }
            if (f2->features.shaderStorageImageWriteWithoutFormat) {
                caps |= kDevCapStorageImageWriteWithoutFormat;
            }
            break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: {
            const auto* v12 = reinterpret_cast<const VkPhysicalDeviceVulkan12Features*>(node);
            if (v12->shaderFloat16) {
                caps |= kDevCapShaderFloat16;
            }
            if (v12->shaderInt8) {
                caps |= kDevCapShaderInt8;
            }
            break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: {
            const auto* f16 =
                reinterpret_cast<const VkPhysicalDeviceShaderFloat16Int8Features*>(node);
            if (f16->shaderFloat16) {
                caps |= kDevCapShaderFloat16;
            }
            if (f16->shaderInt8) {
                caps |= kDevCapShaderInt8;
            }
            break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: {
            const auto* v13 = reinterpret_cast<const VkPhysicalDeviceVulkan13Features*>(node);
            if (v13->shaderIntegerDotProduct) {
                caps |= kDevCapShaderIntegerDotProduct;
            }
            if (v13->subgroupSizeControl) {
                caps |= kDevCapSubgroupSizeControl;
            }
            if (v13->computeFullSubgroups) {
                caps |= kDevCapComputeFullSubgroups;
            }
            break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES: {
            const auto* sc =
                reinterpret_cast<const VkPhysicalDeviceSubgroupSizeControlFeatures*>(node);
            if (sc->subgroupSizeControl) {
                caps |= kDevCapSubgroupSizeControl;
            }
            if (sc->computeFullSubgroups) {
                caps |= kDevCapComputeFullSubgroups;
            }
            break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES: {
            const auto* idot =
                reinterpret_cast<const VkPhysicalDeviceShaderIntegerDotProductFeatures*>(node);
            if (idot->shaderIntegerDotProduct) {
                caps |= kDevCapShaderIntegerDotProduct;
            }
            break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR: {
            const auto* deriv =
                reinterpret_cast<const VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR*>(node);
            if (deriv->computeDerivativeGroupLinear) {
                caps |= kDevCapComputeDerivativeGroupLinear;
            }
            break;
        }
        default:
            break;
        }
    }
    return caps;
}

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

namespace CpuTelemetry {
namespace {

std::atomic<uint64_t> g_acc_pass_ns{0};
std::atomic<uint64_t> g_acc_upscale_ns{0};
std::atomic<uint64_t> g_acc_submit_ns{0};
std::atomic<uint64_t> g_acc_present_ns{0};
std::atomic<uint64_t> g_acc_input_ns{0};
std::atomic<uint32_t> g_acc_frames{0};

std::atomic<uint32_t> g_pub_layer_us{0};
std::atomic<uint32_t> g_pub_submit_us{0};
std::atomic<uint32_t> g_pub_present_us{0};
std::atomic<uint32_t> g_pub_input_us{0};
std::atomic<uint32_t> g_pub_upscale_us{0};

constexpr uint32_t kWindowFrames = 16;

uint32_t NsToAvgUs(uint64_t ns, uint32_t frames) noexcept {
    if (frames == 0) {
        return 0;
    }
    const uint64_t denom = static_cast<uint64_t>(frames) * 1000ull;
    return static_cast<uint32_t>((ns + denom / 2ull) / denom);
}

} // namespace

uint64_t MonoNs() noexcept {
    struct timespec ts {};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec);
}

thread_local uint64_t g_tls_nested_upscale_ns = 0;

void AddPassNs(uint64_t ns) noexcept { g_acc_pass_ns.fetch_add(ns, std::memory_order_relaxed); }
void AddUpscaleNs(uint64_t ns) noexcept {
    g_tls_nested_upscale_ns += ns;
    g_acc_upscale_ns.fetch_add(ns, std::memory_order_relaxed);
}
uint64_t NestedUpscaleNs() noexcept { return g_tls_nested_upscale_ns; }
void AddSubmitNs(uint64_t ns) noexcept {
    g_acc_submit_ns.fetch_add(ns, std::memory_order_relaxed);
}
void AddPresentNs(uint64_t ns) noexcept {
    g_acc_present_ns.fetch_add(ns, std::memory_order_relaxed);
}
void AddInputNs(uint64_t ns) noexcept { g_acc_input_ns.fetch_add(ns, std::memory_order_relaxed); }

void OnPresent() noexcept {
    const uint32_t f = g_acc_frames.fetch_add(1, std::memory_order_relaxed) + 1;
    if (f < kWindowFrames && g_pub_layer_us.load(std::memory_order_relaxed) != 0) {
        return;
    }
    const uint32_t taken_frames = g_acc_frames.exchange(0, std::memory_order_relaxed);
    if (taken_frames == 0) {
        return;
    }
    const uint64_t pass_ns = g_acc_pass_ns.exchange(0, std::memory_order_relaxed);
    const uint64_t up_ns = g_acc_upscale_ns.exchange(0, std::memory_order_relaxed);
    const uint64_t sub_ns = g_acc_submit_ns.exchange(0, std::memory_order_relaxed);
    const uint64_t prs_ns = g_acc_present_ns.exchange(0, std::memory_order_relaxed);
    const uint64_t inp_ns = g_acc_input_ns.exchange(0, std::memory_order_relaxed);
    // Note: up_ns is recorded inside EvaluateAndEnterPass / BeforeDraw pass scope or standalone;
    // avoid double-counting when up_ns <= pass_ns, or include excess when outside pass.
    const uint64_t total_ns = pass_ns + up_ns + sub_ns + prs_ns;

    const uint32_t layer_us = NsToAvgUs(total_ns, taken_frames);
    const uint32_t sub_us = NsToAvgUs(sub_ns, taken_frames);
    const uint32_t prs_us = NsToAvgUs(prs_ns, taken_frames);
    const uint32_t inp_us = NsToAvgUs(inp_ns, taken_frames);
    const uint32_t up_us = NsToAvgUs(up_ns, taken_frames);

    g_pub_layer_us.store(layer_us, std::memory_order_relaxed);
    g_pub_submit_us.store(sub_us, std::memory_order_relaxed);
    g_pub_present_us.store(prs_us, std::memory_order_relaxed);
    g_pub_input_us.store(inp_us, std::memory_order_relaxed);
    g_pub_upscale_us.store(up_us, std::memory_order_relaxed);
    Overlay::NoteCpuTelemetry(layer_us, sub_us, prs_us, inp_us);
}

Snapshot Read() noexcept {
    Snapshot out;
    out.layer_cpu_us = g_pub_layer_us.load(std::memory_order_relaxed);
    out.submit_us = g_pub_submit_us.load(std::memory_order_relaxed);
    out.present_us = g_pub_present_us.load(std::memory_order_relaxed);
    out.input_us = g_pub_input_us.load(std::memory_order_relaxed);
    out.upscale_us = g_pub_upscale_us.load(std::memory_order_relaxed);
    return out;
}

} // namespace CpuTelemetry

namespace detail {

thread_local DeviceTlsCache g_device_cache;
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
        if (DrsViewport::TrackingActive()) {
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
    if (DrsViewport::TrackingActive()) {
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
        if (DrsViewport::TrackingActive()) {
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
    if (DrsViewport::TrackingActive()) {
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
        if (DrsViewport::TrackingActive()) {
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
        if (DrsViewport::TrackingActive()) {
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
        if (DrsViewport::TrackingActive()) {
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
        if (DrsViewport::TrackingActive()) {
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
        if (DrsViewport::TrackingActive()) {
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
    if (DrsViewport::TrackingActive()) {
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
        if (DrsViewport::TrackingActive()) {
            DrsViewport::ForgetPipeline(device, pipeline);
        }
    }
    Device(device).destroy_pipeline(device, pipeline, allocator);
}

struct FastCmdTlsEntry {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    uint64_t guard = 0;
    DrsViewport::InlineDrawState* draw_state = nullptr;
    const DeviceData* dev = nullptr;
    DrsHeap::InlineHeapCmdState* heap_state = nullptr;
};

struct FastCmdTlsPair {
    FastCmdTlsEntry slots[2]{};
};

constinit thread_local FastCmdTlsPair g_fast_cmd_tls{};

[[gnu::noinline]] const FastCmdTlsEntry* BindFastCmdTlsSlow(VkCommandBuffer cmdbuf) noexcept {
    const uint64_t cur_guard =
        DrsPerf::detail::g_inline_fast_guard.load(std::memory_order_acquire);
    if (DrsPerf::DrawFastR5() && (cur_guard & 2ull) != 0) {
        return nullptr;
    }
    if ((cur_guard & 1ull) != 0) {
        FastCmdTlsEntry& s1 = g_fast_cmd_tls.slots[1];
        if (s1.cmd == cmdbuf && s1.guard == cur_guard) {
            const FastCmdTlsEntry tmp = g_fast_cmd_tls.slots[0];
            g_fast_cmd_tls.slots[0] = s1;
            s1 = tmp;
            return &g_fast_cmd_tls.slots[0];
        }
    }
    uint64_t bound_guard = 0;
    DrsViewport::InlineDrawState* ds = DrsViewport::TryBindInlineFastCmd(cmdbuf, &bound_guard);
    if (ds == nullptr || bound_guard == 0) {
        return nullptr;
    }
    const DeviceData& dev = Device(cmdbuf);
    DrsHeap::InlineHeapCmdState* hs = DrsHeap::TryBindInlineHeapCmd(dev.device, cmdbuf);
    g_fast_cmd_tls.slots[1] = g_fast_cmd_tls.slots[0];
    g_fast_cmd_tls.slots[0] = FastCmdTlsEntry{cmdbuf, bound_guard, ds, &dev, hs};
    return &g_fast_cmd_tls.slots[0];
}

VKAPI_ATTR void VKAPI_CALL CmdBindPipeline(VkCommandBuffer cmdbuf, VkPipelineBindPoint point,
                                           VkPipeline pipeline) {
    const uint64_t g = DrsPerf::detail::g_inline_fast_guard.load(std::memory_order_acquire);
    const FastCmdTlsEntry& s0 = g_fast_cmd_tls.slots[0];
    if (__builtin_expect(DrsPerf::BindPassFastR4() && !HotReload::Enabled(), 1)) {
        if (__builtin_expect((g & 1ull) != 0 && s0.cmd == cmdbuf && s0.guard == g, 1)) {
            bool vp_sc_dirty = false;
            const VkPipeline actual = DrsViewport::OnBindPipelineKnownCmd(
                cmdbuf, s0.draw_state, point, pipeline, &vp_sc_dirty, s0.dev);
            s0.dev->cmd_bind_pipeline(cmdbuf, point, actual);
            if (__builtin_expect(vp_sc_dirty, 0)) {
                DrsViewport::AfterBindPipeline(cmdbuf, point, pipeline);
            }
            return;
        }
        if ((!DrsPerf::DrawFastR5() || (g & 2ull) == 0)) {
            if (const FastCmdTlsEntry* hit = BindFastCmdTlsSlow(cmdbuf)) {
                bool vp_sc_dirty = false;
                const VkPipeline actual = DrsViewport::OnBindPipelineKnownCmd(
                    cmdbuf, hit->draw_state, point, pipeline, &vp_sc_dirty, hit->dev);
                hit->dev->cmd_bind_pipeline(cmdbuf, point, actual);
                if (__builtin_expect(vp_sc_dirty, 0)) {
                    DrsViewport::AfterBindPipeline(cmdbuf, point, pipeline);
                }
                return;
            }
        }
    }
    VkPipeline actual = pipeline;
    bool vp_sc_dirty = false;
    {
        DrsProfile::Scope prof_scope{DrsProfile::kBindPipeline};
        if (Frames::InterceptActive()) {
            Frames::BindPipeline(cmdbuf, point, pipeline);
        }
        actual = HotReload::Enabled() ? HotReload::Current(pipeline) : pipeline;
        if (DrsViewport::Active()) {
            actual = DrsViewport::OnBindPipelineFast(cmdbuf, point, actual, &vp_sc_dirty);
        }
    }
    Device(cmdbuf).cmd_bind_pipeline(cmdbuf, point, actual);
    if (vp_sc_dirty) {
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
    if (__builtin_expect(DrsPerf::BindPassFastR5() && info != nullptr &&
                             !SwapchainUpscale::Active(),
                         1)) {
        const uint64_t g = DrsPerf::detail::g_inline_fast_guard.load(std::memory_order_acquire);
        const FastCmdTlsEntry* hit = nullptr;
        if (__builtin_expect(
                (g & 1ull) != 0 && g_fast_cmd_tls.slots[0].cmd == cmdbuf &&
                    g_fast_cmd_tls.slots[0].guard == g,
                1)) {
            hit = &g_fast_cmd_tls.slots[0];
        } else if ((g & 2ull) == 0) {
            hit = BindFastCmdTlsSlow(cmdbuf);
        }
        if (__builtin_expect(hit != nullptr, 1)) {
            VkRenderingInfo modified = *info;
            DrsViewport::BeginRenderingKnownCmd(cmdbuf, hit->draw_state, hit->dev, &modified);
            if ((hit->heap_state == nullptr || !DrsPerf::FramesSkipUnused()) &&
                Frames::Enabled()) {
                Frames::BeginRendering(cmdbuf, &modified);
            }
            hit->dev->cmd_begin_rendering(cmdbuf, &modified);
            DrsViewport::AfterBeginRenderingKnownCmd(cmdbuf, hit->draw_state, hit->dev);
            return;
        }
    }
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
    if (__builtin_expect(DrsPerf::BindPassFastR5() && !SwapchainUpscale::Active(), 1)) {
        const uint64_t g = DrsPerf::detail::g_inline_fast_guard.load(std::memory_order_acquire);
        const FastCmdTlsEntry* hit = nullptr;
        if (__builtin_expect(
                (g & 1ull) != 0 && g_fast_cmd_tls.slots[0].cmd == cmdbuf &&
                    g_fast_cmd_tls.slots[0].guard == g,
                1)) {
            hit = &g_fast_cmd_tls.slots[0];
        } else if ((g & 2ull) == 0) {
            hit = BindFastCmdTlsSlow(cmdbuf);
        }
        if (__builtin_expect(hit != nullptr, 1)) {
            hit->dev->cmd_end_rendering(cmdbuf);
            if ((hit->heap_state == nullptr || !DrsPerf::FramesSkipUnused()) &&
                Frames::Enabled()) {
                Frames::EndRendering(cmdbuf);
            }
            DrsViewport::EndRenderingKnownCmd(cmdbuf, hit->draw_state, hit->dev);
            return;
        }
    }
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
    if (__builtin_expect(DrsPerf::BindPassFastR5() && info != nullptr &&
                             !SwapchainUpscale::Active(),
                         1)) {
        const uint64_t g = DrsPerf::detail::g_inline_fast_guard.load(std::memory_order_acquire);
        const FastCmdTlsEntry* hit = nullptr;
        if (__builtin_expect(
                (g & 1ull) != 0 && g_fast_cmd_tls.slots[0].cmd == cmdbuf &&
                    g_fast_cmd_tls.slots[0].guard == g,
                1)) {
            hit = &g_fast_cmd_tls.slots[0];
        } else if ((g & 2ull) == 0) {
            hit = BindFastCmdTlsSlow(cmdbuf);
        }
        if (__builtin_expect(hit != nullptr, 1)) {
            VkRenderingInfo modified = *info;
            DrsViewport::BeginRenderingKnownCmd(cmdbuf, hit->draw_state, hit->dev, &modified);
            if ((hit->heap_state == nullptr || !DrsPerf::FramesSkipUnused()) &&
                Frames::Enabled()) {
                Frames::BeginRendering(cmdbuf, &modified);
            }
            hit->dev->cmd_begin_rendering_khr(cmdbuf, &modified);
            DrsViewport::AfterBeginRenderingKnownCmd(cmdbuf, hit->draw_state, hit->dev);
            return;
        }
    }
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
    if (__builtin_expect(DrsPerf::BindPassFastR5() && !SwapchainUpscale::Active(), 1)) {
        const uint64_t g = DrsPerf::detail::g_inline_fast_guard.load(std::memory_order_acquire);
        const FastCmdTlsEntry* hit = nullptr;
        if (__builtin_expect(
                (g & 1ull) != 0 && g_fast_cmd_tls.slots[0].cmd == cmdbuf &&
                    g_fast_cmd_tls.slots[0].guard == g,
                1)) {
            hit = &g_fast_cmd_tls.slots[0];
        } else if ((g & 2ull) == 0) {
            hit = BindFastCmdTlsSlow(cmdbuf);
        }
        if (__builtin_expect(hit != nullptr, 1)) {
            hit->dev->cmd_end_rendering_khr(cmdbuf);
            if ((hit->heap_state == nullptr || !DrsPerf::FramesSkipUnused()) &&
                Frames::Enabled()) {
                Frames::EndRendering(cmdbuf);
            }
            DrsViewport::EndRenderingKnownCmd(cmdbuf, hit->draw_state, hit->dev);
            return;
        }
    }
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
        DrsViewport::OnClearDepthStencilImage(cmdbuf, image, range_count, ranges, image_layout);
    }
    Device(cmdbuf).cmd_clear_depth_stencil_image(cmdbuf, image, image_layout, depth_stencil,
                                                 range_count, ranges);
}

VKAPI_ATTR void VKAPI_CALL CmdBindVertexBuffers(VkCommandBuffer cmdbuf, uint32_t first,
                                                uint32_t count, const VkBuffer* buffers,
                                                const VkDeviceSize* offsets) {
    if (Frames::InterceptActive()) {
        Frames::BindVertexBuffers(cmdbuf, first, count, buffers);
    }
    Device(cmdbuf).cmd_bind_vertex_buffers(cmdbuf, first, count, buffers, offsets);
}

VKAPI_ATTR void VKAPI_CALL CmdBindVertexBuffers2(VkCommandBuffer cmdbuf, uint32_t first,
                                                 uint32_t count, const VkBuffer* buffers,
                                                 const VkDeviceSize* offsets,
                                                 const VkDeviceSize* sizes,
                                                 const VkDeviceSize* strides) {
    if (Frames::InterceptActive()) {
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
    if (Frames::InterceptActive()) {
        Frames::BindVertexBuffers(cmdbuf, first, count, buffers);
    }
    Device(cmdbuf).cmd_bind_vertex_buffers2_ext(cmdbuf, first, count, buffers, offsets, sizes,
                                                strides);
}

[[gnu::noinline, gnu::cold]] static void CmdDrawSlow(VkCommandBuffer cmdbuf, uint32_t vertex_count,
                                                     uint32_t instance_count, uint32_t first_vertex,
                                                     uint32_t first_instance, uint64_t g) {
    const FastCmdTlsEntry& s0 = g_fast_cmd_tls.slots[0];
    if (!((g & 1ull) != 0 && s0.cmd == cmdbuf && s0.guard == g) &&
        ((g & 1ull) != 0 || DrsPerf::DrawFastR4()) &&
        (!DrsPerf::DrawFastR5() || (g & 2ull) == 0)) {
        if (const FastCmdTlsEntry* hit = BindFastCmdTlsSlow(cmdbuf)) {
            const uint8_t mode = hit->draw_state->draw_fast_mode;
            if (mode == DrsViewport::kDrawFastInPass) {
                hit->draw_state->ApplyInPassFast();
                hit->dev->cmd_draw(cmdbuf, vertex_count, instance_count, first_vertex,
                                   first_instance);
                return;
            }
            if (mode == DrsViewport::kDrawFastOutsidePass) {
                hit->dev->cmd_draw(cmdbuf, vertex_count, instance_count, first_vertex,
                                   first_instance);
                return;
            }
            if (mode == DrsViewport::kDrawFastHeapProbe && DrsPerf::DrawFastR5()) {
                if (hit->draw_state->inline_same_pipe_probed && hit->heap_state != nullptr &&
                    hit->draw_state->inline_last_probed_seq == hit->heap_state->push_seq) {
                    hit->draw_state->ApplyInPassFast();
                } else {
                    DrsViewport::ProbeHeapDrawInlineKnownCmd(cmdbuf, hit->draw_state,
                                                             hit->heap_state);
                }
                hit->dev->cmd_draw(cmdbuf, vertex_count, instance_count, first_vertex,
                                   first_instance);
                return;
            }
        }
    }
    if (DrsViewport::Active() && DrsViewport::BeforeDrawAndCheckSkip(cmdbuf)) {
        return;
    }
    if (Frames::InterceptActive() &&
        Frames::Draw(cmdbuf, vertex_count, instance_count, false)) {
        return; // a frame plugin replaced this pass
    }
    Device(cmdbuf).cmd_draw(cmdbuf, vertex_count, instance_count, first_vertex, first_instance);
}

VKAPI_ATTR void VKAPI_CALL CmdDraw(VkCommandBuffer cmdbuf, uint32_t vertex_count,
                                   uint32_t instance_count, uint32_t first_vertex,
                                   uint32_t first_instance) {
    const uint64_t g = DrsPerf::detail::g_inline_fast_guard.load(std::memory_order_acquire);
    const FastCmdTlsEntry& s0 = g_fast_cmd_tls.slots[0];
    if (__builtin_expect((g & 1ull) != 0 && s0.cmd == cmdbuf && s0.guard == g, 1)) {
        const uint8_t mode = s0.draw_state->draw_fast_mode;
        if (__builtin_expect(mode == DrsViewport::kDrawFastInPass, 1)) {
            s0.draw_state->ApplyInPassFast();
            s0.dev->cmd_draw(cmdbuf, vertex_count, instance_count, first_vertex, first_instance);
            return;
        }
        if (mode == DrsViewport::kDrawFastOutsidePass) {
            s0.dev->cmd_draw(cmdbuf, vertex_count, instance_count, first_vertex, first_instance);
            return;
        }
        if (mode == DrsViewport::kDrawFastHeapProbe && __builtin_expect(DrsPerf::DrawFastR5(), 1)) {
            if (__builtin_expect(
                    s0.draw_state->inline_same_pipe_probed && s0.heap_state != nullptr &&
                        s0.draw_state->inline_last_probed_seq == s0.heap_state->push_seq,
                    1)) {
                s0.draw_state->ApplyInPassFast();
            } else {
                DrsViewport::ProbeHeapDrawInlineKnownCmd(cmdbuf, s0.draw_state, s0.heap_state);
            }
            s0.dev->cmd_draw(cmdbuf, vertex_count, instance_count, first_vertex, first_instance);
            return;
        }
    }
    CmdDrawSlow(cmdbuf, vertex_count, instance_count, first_vertex, first_instance, g);
}

[[gnu::noinline, gnu::cold]] static void CmdDrawIndexedSlow(
    VkCommandBuffer cmdbuf, uint32_t index_count, uint32_t instance_count, uint32_t first_index,
    int32_t vertex_offset, uint32_t first_instance, uint64_t g) {
    const FastCmdTlsEntry& s0 = g_fast_cmd_tls.slots[0];
    if (!((g & 1ull) != 0 && s0.cmd == cmdbuf && s0.guard == g) &&
        ((g & 1ull) != 0 || DrsPerf::DrawFastR4()) &&
        (!DrsPerf::DrawFastR5() || (g & 2ull) == 0)) {
        if (const FastCmdTlsEntry* hit = BindFastCmdTlsSlow(cmdbuf)) {
            const uint8_t mode = hit->draw_state->draw_fast_mode;
            if (mode == DrsViewport::kDrawFastInPass) {
                hit->draw_state->ApplyInPassFast();
                hit->dev->cmd_draw_indexed(cmdbuf, index_count, instance_count, first_index,
                                           vertex_offset, first_instance);
                return;
            }
            if (mode == DrsViewport::kDrawFastOutsidePass) {
                hit->dev->cmd_draw_indexed(cmdbuf, index_count, instance_count, first_index,
                                           vertex_offset, first_instance);
                return;
            }
            if (mode == DrsViewport::kDrawFastHeapProbe && DrsPerf::DrawFastR5()) {
                if (hit->draw_state->inline_same_pipe_probed && hit->heap_state != nullptr &&
                    hit->draw_state->inline_last_probed_seq == hit->heap_state->push_seq) {
                    hit->draw_state->ApplyInPassFast();
                } else {
                    DrsViewport::ProbeHeapDrawInlineKnownCmd(cmdbuf, hit->draw_state,
                                                             hit->heap_state);
                }
                hit->dev->cmd_draw_indexed(cmdbuf, index_count, instance_count, first_index,
                                           vertex_offset, first_instance);
                return;
            }
        }
    }
    if (DrsViewport::Active() && DrsViewport::BeforeDrawAndCheckSkip(cmdbuf)) {
        return;
    }
    if (Frames::InterceptActive() && Frames::Draw(cmdbuf, index_count, instance_count, true)) {
        return;
    }
    Device(cmdbuf).cmd_draw_indexed(cmdbuf, index_count, instance_count, first_index,
                                    vertex_offset, first_instance);
}

VKAPI_ATTR void VKAPI_CALL CmdDrawIndexed(VkCommandBuffer cmdbuf, uint32_t index_count,
                                          uint32_t instance_count, uint32_t first_index,
                                          int32_t vertex_offset, uint32_t first_instance) {
    const uint64_t g = DrsPerf::detail::g_inline_fast_guard.load(std::memory_order_acquire);
    const FastCmdTlsEntry& s0 = g_fast_cmd_tls.slots[0];
    if (__builtin_expect((g & 1ull) != 0 && s0.cmd == cmdbuf && s0.guard == g, 1)) {
        const uint8_t mode = s0.draw_state->draw_fast_mode;
        if (__builtin_expect(mode == DrsViewport::kDrawFastInPass, 1)) {
            s0.draw_state->ApplyInPassFast();
            s0.dev->cmd_draw_indexed(cmdbuf, index_count, instance_count, first_index,
                                     vertex_offset, first_instance);
            return;
        }
        if (mode == DrsViewport::kDrawFastOutsidePass) {
            s0.dev->cmd_draw_indexed(cmdbuf, index_count, instance_count, first_index,
                                     vertex_offset, first_instance);
            return;
        }
        if (mode == DrsViewport::kDrawFastHeapProbe && __builtin_expect(DrsPerf::DrawFastR5(), 1)) {
            if (__builtin_expect(
                    s0.draw_state->inline_same_pipe_probed && s0.heap_state != nullptr &&
                        s0.draw_state->inline_last_probed_seq == s0.heap_state->push_seq,
                    1)) {
                s0.draw_state->ApplyInPassFast();
            } else {
                DrsViewport::ProbeHeapDrawInlineKnownCmd(cmdbuf, s0.draw_state, s0.heap_state);
            }
            s0.dev->cmd_draw_indexed(cmdbuf, index_count, instance_count, first_index,
                                     vertex_offset, first_instance);
            return;
        }
    }
    CmdDrawIndexedSlow(cmdbuf, index_count, instance_count, first_index, vertex_offset,
                       first_instance, g);
}

[[gnu::noinline, gnu::cold]] static void CmdDrawIndirectSlow(
    VkCommandBuffer cmdbuf, VkBuffer buffer, VkDeviceSize offset, uint32_t draw_count,
    uint32_t stride, uint64_t g) {
    const FastCmdTlsEntry& s0 = g_fast_cmd_tls.slots[0];
    if (!((g & 1ull) != 0 && s0.cmd == cmdbuf && s0.guard == g) &&
        ((g & 1ull) != 0 || DrsPerf::DrawFastR4()) &&
        (!DrsPerf::DrawFastR5() || (g & 2ull) == 0)) {
        if (const FastCmdTlsEntry* hit = BindFastCmdTlsSlow(cmdbuf)) {
            const uint8_t mode = hit->draw_state->draw_fast_mode;
            if (mode == DrsViewport::kDrawFastInPass) {
                hit->draw_state->ApplyInPassFast();
                hit->dev->cmd_draw_indirect(cmdbuf, buffer, offset, draw_count, stride);
                return;
            }
            if (mode == DrsViewport::kDrawFastOutsidePass) {
                hit->dev->cmd_draw_indirect(cmdbuf, buffer, offset, draw_count, stride);
                return;
            }
            if (mode == DrsViewport::kDrawFastHeapProbe && DrsPerf::DrawFastR5()) {
                if (hit->draw_state->inline_same_pipe_probed && hit->heap_state != nullptr &&
                    hit->draw_state->inline_last_probed_seq == hit->heap_state->push_seq) {
                    hit->draw_state->ApplyInPassFast();
                } else {
                    DrsViewport::ProbeHeapDrawInlineKnownCmd(cmdbuf, hit->draw_state,
                                                             hit->heap_state);
                }
                hit->dev->cmd_draw_indirect(cmdbuf, buffer, offset, draw_count, stride);
                return;
            }
        }
    }
    if (DrsViewport::Active()) {
        DrsViewport::BeforeDraw(cmdbuf);
    }
    if (Frames::InterceptActive() && Frames::DrawIndirect(cmdbuf, false, draw_count)) {
        return;
    }
    Device(cmdbuf).cmd_draw_indirect(cmdbuf, buffer, offset, draw_count, stride);
}

VKAPI_ATTR void VKAPI_CALL CmdDrawIndirect(VkCommandBuffer cmdbuf, VkBuffer buffer,
                                           VkDeviceSize offset, uint32_t draw_count,
                                           uint32_t stride) {
    const uint64_t g = DrsPerf::detail::g_inline_fast_guard.load(std::memory_order_acquire);
    const FastCmdTlsEntry& s0 = g_fast_cmd_tls.slots[0];
    if (__builtin_expect((g & 1ull) != 0 && s0.cmd == cmdbuf && s0.guard == g, 1)) {
        const uint8_t mode = s0.draw_state->draw_fast_mode;
        if (__builtin_expect(mode == DrsViewport::kDrawFastInPass, 1)) {
            s0.draw_state->ApplyInPassFast();
            s0.dev->cmd_draw_indirect(cmdbuf, buffer, offset, draw_count, stride);
            return;
        }
        if (mode == DrsViewport::kDrawFastOutsidePass) {
            s0.dev->cmd_draw_indirect(cmdbuf, buffer, offset, draw_count, stride);
            return;
        }
        if (mode == DrsViewport::kDrawFastHeapProbe && __builtin_expect(DrsPerf::DrawFastR5(), 1)) {
            if (__builtin_expect(
                    s0.draw_state->inline_same_pipe_probed && s0.heap_state != nullptr &&
                        s0.draw_state->inline_last_probed_seq == s0.heap_state->push_seq,
                    1)) {
                s0.draw_state->ApplyInPassFast();
            } else {
                DrsViewport::ProbeHeapDrawInlineKnownCmd(cmdbuf, s0.draw_state, s0.heap_state);
            }
            s0.dev->cmd_draw_indirect(cmdbuf, buffer, offset, draw_count, stride);
            return;
        }
    }
    CmdDrawIndirectSlow(cmdbuf, buffer, offset, draw_count, stride, g);
}

[[gnu::noinline, gnu::cold]] static void CmdDrawIndexedIndirectSlow(
    VkCommandBuffer cmdbuf, VkBuffer buffer, VkDeviceSize offset, uint32_t draw_count,
    uint32_t stride, uint64_t g) {
    const FastCmdTlsEntry& s0 = g_fast_cmd_tls.slots[0];
    if (!((g & 1ull) != 0 && s0.cmd == cmdbuf && s0.guard == g) &&
        ((g & 1ull) != 0 || DrsPerf::DrawFastR4()) &&
        (!DrsPerf::DrawFastR5() || (g & 2ull) == 0)) {
        if (const FastCmdTlsEntry* hit = BindFastCmdTlsSlow(cmdbuf)) {
            const uint8_t mode = hit->draw_state->draw_fast_mode;
            if (mode == DrsViewport::kDrawFastInPass) {
                hit->draw_state->ApplyInPassFast();
                hit->dev->cmd_draw_indexed_indirect(cmdbuf, buffer, offset, draw_count, stride);
                return;
            }
            if (mode == DrsViewport::kDrawFastOutsidePass) {
                hit->dev->cmd_draw_indexed_indirect(cmdbuf, buffer, offset, draw_count, stride);
                return;
            }
            if (mode == DrsViewport::kDrawFastHeapProbe && DrsPerf::DrawFastR5()) {
                if (hit->draw_state->inline_same_pipe_probed && hit->heap_state != nullptr &&
                    hit->draw_state->inline_last_probed_seq == hit->heap_state->push_seq) {
                    hit->draw_state->ApplyInPassFast();
                } else {
                    DrsViewport::ProbeHeapDrawInlineKnownCmd(cmdbuf, hit->draw_state,
                                                             hit->heap_state);
                }
                hit->dev->cmd_draw_indexed_indirect(cmdbuf, buffer, offset, draw_count, stride);
                return;
            }
        }
    }
    if (DrsViewport::Active()) {
        DrsViewport::BeforeDraw(cmdbuf);
    }
    if (Frames::InterceptActive() && Frames::DrawIndirect(cmdbuf, true, draw_count)) {
        return;
    }
    Device(cmdbuf).cmd_draw_indexed_indirect(cmdbuf, buffer, offset, draw_count, stride);
}

VKAPI_ATTR void VKAPI_CALL CmdDrawIndexedIndirect(VkCommandBuffer cmdbuf, VkBuffer buffer,
                                                  VkDeviceSize offset, uint32_t draw_count,
                                                  uint32_t stride) {
    const uint64_t g = DrsPerf::detail::g_inline_fast_guard.load(std::memory_order_acquire);
    const FastCmdTlsEntry& s0 = g_fast_cmd_tls.slots[0];
    if (__builtin_expect((g & 1ull) != 0 && s0.cmd == cmdbuf && s0.guard == g, 1)) {
        const uint8_t mode = s0.draw_state->draw_fast_mode;
        if (__builtin_expect(mode == DrsViewport::kDrawFastInPass, 1)) {
            s0.draw_state->ApplyInPassFast();
            s0.dev->cmd_draw_indexed_indirect(cmdbuf, buffer, offset, draw_count, stride);
            return;
        }
        if (mode == DrsViewport::kDrawFastOutsidePass) {
            s0.dev->cmd_draw_indexed_indirect(cmdbuf, buffer, offset, draw_count, stride);
            return;
        }
        if (mode == DrsViewport::kDrawFastHeapProbe && __builtin_expect(DrsPerf::DrawFastR5(), 1)) {
            if (__builtin_expect(
                    s0.draw_state->inline_same_pipe_probed && s0.heap_state != nullptr &&
                        s0.draw_state->inline_last_probed_seq == s0.heap_state->push_seq,
                    1)) {
                s0.draw_state->ApplyInPassFast();
            } else {
                DrsViewport::ProbeHeapDrawInlineKnownCmd(cmdbuf, s0.draw_state, s0.heap_state);
            }
            s0.dev->cmd_draw_indexed_indirect(cmdbuf, buffer, offset, draw_count, stride);
            return;
        }
    }
    CmdDrawIndexedIndirectSlow(cmdbuf, buffer, offset, draw_count, stride, g);
}

VKAPI_ATTR void VKAPI_CALL CmdDrawIndirectCount(VkCommandBuffer cmdbuf, VkBuffer buffer,
                                                VkDeviceSize offset, VkBuffer count_buffer,
                                                VkDeviceSize count_offset, uint32_t max_count,
                                                uint32_t stride) {
    if (DrsViewport::Active()) {
        DrsViewport::BeforeDraw(cmdbuf);
    }
    if (Frames::InterceptActive() && Frames::DrawIndirectCount(cmdbuf, false)) {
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
    if (Frames::InterceptActive() && Frames::DrawIndirectCount(cmdbuf, true)) {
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
    if (Frames::InterceptActive() && Frames::DrawIndirectCount(cmdbuf, false)) {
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
    if (Frames::InterceptActive() && Frames::DrawIndirectCount(cmdbuf, true)) {
        return;
    }
    Device(cmdbuf).cmd_draw_indexed_indirect_count_khr(cmdbuf, buffer, offset, count_buffer,
                                                       count_offset, max_count, stride);
}

VKAPI_ATTR void VKAPI_CALL CmdDispatch(VkCommandBuffer cmdbuf, uint32_t group_x,
                                       uint32_t group_y, uint32_t group_z) {
    if (__builtin_expect(DrsPerf::DispatchFastR4(), 1)) {
        const uint64_t g = DrsPerf::detail::g_inline_fast_guard.load(std::memory_order_acquire);
        const FastCmdTlsEntry& s0 = g_fast_cmd_tls.slots[0];
        if (__builtin_expect((g & 1ull) != 0 && s0.cmd == cmdbuf && s0.guard == g, 1)) {
            bool need_restore = false;
            const bool was_drs = DrsViewport::AdjustDispatchKnownCmd(
                cmdbuf, s0.draw_state, &group_x, &group_y, &group_z, &need_restore, s0.dev);
            s0.dev->cmd_dispatch(cmdbuf, group_x, group_y, group_z);
            if (__builtin_expect(need_restore, 0)) {
                DrsViewport::AfterDispatch(cmdbuf, was_drs);
            }
            return;
        }
        if (!DrsPerf::DrawFastR5() || (g & 2ull) == 0) {
            if (const FastCmdTlsEntry* hit = BindFastCmdTlsSlow(cmdbuf)) {
                bool need_restore = false;
                const bool was_drs = DrsViewport::AdjustDispatchKnownCmd(
                    cmdbuf, hit->draw_state, &group_x, &group_y, &group_z, &need_restore,
                    hit->dev);
                hit->dev->cmd_dispatch(cmdbuf, group_x, group_y, group_z);
                if (__builtin_expect(need_restore, 0)) {
                    DrsViewport::AfterDispatch(cmdbuf, was_drs);
                }
                return;
            }
        }
        const bool drs_on = DrsViewport::Active();
        bool need_restore = false;
        const bool was_drs =
            drs_on &&
            DrsViewport::AdjustDispatchFast(cmdbuf, &group_x, &group_y, &group_z, &need_restore);
        if (Frames::InterceptActive() && Frames::Dispatch(cmdbuf, group_x, group_y, group_z)) {
            if (drs_on && need_restore) {
                DrsViewport::AfterDispatch(cmdbuf, was_drs);
            }
            return; // a frame plugin replaced this dispatch
        }
        Device(cmdbuf).cmd_dispatch(cmdbuf, group_x, group_y, group_z);
        if (drs_on && need_restore) {
            DrsViewport::AfterDispatch(cmdbuf, was_drs);
        }
        return;
    }
    const bool drs_on = DrsViewport::Active();
    const bool was_drs =
        drs_on && DrsViewport::AdjustDispatch(cmdbuf, &group_x, &group_y, &group_z);
    if (Frames::InterceptActive() && Frames::Dispatch(cmdbuf, group_x, group_y, group_z)) {
        if (drs_on) {
            DrsViewport::AfterDispatch(cmdbuf, was_drs);
        }
        return; // a frame plugin replaced this dispatch
    }
    Device(cmdbuf).cmd_dispatch(cmdbuf, group_x, group_y, group_z);
    if (drs_on) {
        DrsViewport::AfterDispatch(cmdbuf, was_drs);
    }
}

VKAPI_ATTR void VKAPI_CALL CmdDispatchIndirect(VkCommandBuffer cmdbuf, VkBuffer buffer,
                                               VkDeviceSize offset) {
    if (DrsPerf::DispatchFastR5()) {
        const uint64_t g = DrsPerf::detail::g_inline_fast_guard.load(std::memory_order_acquire);
        const FastCmdTlsEntry& s0 = g_fast_cmd_tls.slots[0];
        if (__builtin_expect((g & 1ull) != 0 && s0.cmd == cmdbuf && s0.guard == g, 1)) {
            DrsViewport::EnsureAppComputeForIndirect(cmdbuf, s0.draw_state, s0.dev);
            s0.dev->cmd_dispatch_indirect(cmdbuf, buffer, offset);
            return;
        }
        const DeviceData& d = Device(cmdbuf);
        DrsViewport::EnsureAppComputeForIndirect(cmdbuf, nullptr, &d);
        if (Frames::InterceptActive() && Frames::DispatchIndirect(cmdbuf)) {
            return;
        }
        d.cmd_dispatch_indirect(cmdbuf, buffer, offset);
        return;
    }
    if (Frames::InterceptActive() && Frames::DispatchIndirect(cmdbuf)) {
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
    if (Frames::InterceptActive() && Frames::TraceRays(cmdbuf, width, height, depth)) {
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
    if (Frames::InterceptActive() && Frames::TraceRaysIndirect(cmdbuf)) {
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
    if (Frames::InterceptActive() && Frames::TraceRaysIndirect(cmdbuf)) {
        return;
    }
    const PFN_vkCmdTraceRaysIndirect2KHR next = Device(cmdbuf).cmd_trace_rays_indirect2_khr;
    if (next != nullptr) {
        next(cmdbuf, indirect_device_address);
    }
}

VKAPI_ATTR void VKAPI_CALL CmdSetViewport(VkCommandBuffer cmdbuf, uint32_t first_viewport,
                                          uint32_t viewport_count, const VkViewport* viewports) {
    if (Frames::InterceptActive()) {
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
    if (Frames::InterceptActive()) {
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
    if (Frames::InterceptActive()) {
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
    if (Frames::InterceptActive()) {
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
    if (Frames::InterceptActive()) {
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
    if (Frames::InterceptActive()) {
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
    if (DrsViewport::TrackingActive() && image_memory_barrier_count > 0) {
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
        if (DrsViewport::TrackingActive()) {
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

VKAPI_ATTR VkResult VKAPI_CALL EndCommandBuffer(VkCommandBuffer cmdbuf) {
    if (DrsViewport::Active()) {
        DrsViewport::EndCommandBuffer(cmdbuf);
    }
    std::atomic_thread_fence(std::memory_order_release);
    return Device(cmdbuf).end_command_buffer(cmdbuf);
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
        if (DrsViewport::TrackingActive()) {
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
        if (DrsViewport::TrackingActive()) {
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
    if (DrsViewport::TrackingActive()) {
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
    if (DrsViewport::TrackingActive() && buffers != nullptr) {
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
        if (result == VK_SUCCESS && info != nullptr && DrsViewport::TrackingActive()) {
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
        if (info != nullptr && DrsViewport::TrackingActive()) {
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
    if (info != nullptr && DrsViewport::TrackingActive()) {
        DrsViewport::AdjustImageCreateInfo(device, &modified);
        actual_info = &modified;
    }
    const VkResult result = Device(device).create_image(device, actual_info, allocator, image);
    if (result == VK_SUCCESS) {
        if (Frames::Enabled()) {
            Frames::NoteImage(*image, actual_info);
        }
        if (DrsViewport::TrackingActive()) {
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
    if (DrsViewport::TrackingActive()) {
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
    const Descriptors::TemplateFastInfo* fast =
        Descriptors::LookupTemplateFast(descriptor_template);
    if (fast == nullptr) {
        // A template the layer did not create (or a push-descriptor template): the bindings the
        // game just overwrote must not stay in the contract.
        Frames::ForgetDescriptorSet(set);
        return;
    }
    if (fast->entries.empty()) {
        return;
    }
    Frames::NoteDescriptorTemplateUpdate(device, set, fast->entries.data(), fast->entries.size(),
                                         data);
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
    if (result == VK_SUCCESS && info != nullptr && memory != nullptr && *memory != VK_NULL_HANDLE) {
        const DeviceData& d = Device(device);
        DrsHeap::NoteMemoryAllocation(device, *memory, info->memoryTypeIndex, d.physical,
                                      d.instance, d.next_gipa);
        if (Frames::Enabled()) {
            FramePipeline::Synthesized::NoteMemoryAllocation(device, *memory, info->memoryTypeIndex,
                                                             d.physical, d.instance, d.next_gipa);
        }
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
    DrsHeap::ForgetMemoryAllocation(device, memory);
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
    if (result == VK_SUCCESS && DrsViewport::TrackingActive()) {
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
    const uint64_t g = DrsPerf::detail::g_inline_fast_guard.load(std::memory_order_acquire);
    const FastCmdTlsEntry& s0 = g_fast_cmd_tls.slots[0];
    if (__builtin_expect(DrsPerf::BindPassFastR4() && (g & 1ull) != 0 &&
                             s0.cmd == command_buffer && s0.guard == g,
                         1)) {
        const DeviceData& d = *s0.dev;
        if (__builtin_expect(d.cmd_push_data_ext != nullptr, 1)) {
            d.cmd_push_data_ext(command_buffer, push_data_info);
        }
        if (__builtin_expect(DrsPerf::DrawFastR5() && s0.heap_state != nullptr &&
                                 push_data_info != nullptr &&
                                 push_data_info->data.address != nullptr &&
                                 push_data_info->data.size > 0,
                             1)) {
            DrsHeap::InlineHeapCmdState& hs = *s0.heap_state;
            const uint32_t off = push_data_info->offset;
            const uint64_t sz64 = push_data_info->data.size;
            if (__builtin_expect(
                    !hs.using_heap_vec && sz64 <= DrsHeap::InlineHeapCmdState::kInlinePushBytes &&
                        off <= DrsHeap::InlineHeapCmdState::kInlinePushBytes -
                                   static_cast<uint32_t>(sz64),
                    1)) {
                const uint32_t end = off + static_cast<uint32_t>(sz64);
                const uint32_t max_p = hs.max_push_data_size;
                const bool overlaps_layer_jitter =
                    hs.layer_jitter_pushed && off < DrsHeap::kLayerJitterPushOffset + 8u &&
                    end > DrsHeap::kLayerJitterPushOffset;
                if (__builtin_expect((max_p == 0 || end <= max_p) && !overlaps_layer_jitter, 1)) {
                    if (end > hs.push_size) {
                        if (off > hs.push_size) {
                            std::memset(hs.push_inline.data() + hs.push_size, 0,
                                        off - hs.push_size);
                        }
                        hs.push_size = end;
                    }
                    std::memcpy(hs.push_inline.data() + off, push_data_info->data.address,
                                end - off);
                    hs.has_push_data = true;
                    ++hs.push_seq;
                    if (off < hs.push_min) hs.push_min = off;
                    if (end > hs.push_max) hs.push_max = end;
                    return;
                }
            }
        }
        DrsHeap::NotePushDataFast(d.device, d.cmd_push_data_ext, command_buffer, push_data_info);
        return;
    }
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
            Frames::NoteImageView(*view, info->image, info->format, &info->subresourceRange);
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
    std::atomic_thread_fence(std::memory_order_acquire);
    const bool frames_on = Frames::InterceptActive();
    const bool drs_on = DrsViewport::Active();
    if (frames_on || drs_on) {
        const uint64_t t0 = CpuTelemetry::MonoNs();
        if (frames_on) {
            frame_fn(count, submits);
        }
        if (drs_on) {
            drs_fn(count, submits);
        }
        CpuTelemetry::AddSubmitNs(CpuTelemetry::MonoNs() - t0);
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
    const uint64_t t0 = CpuTelemetry::MonoNs();
    if (HotReload::Enabled()) {
        HotReload::Poll(queue); // a queue shares its device's dispatch key
    }
    VkResult result = VK_SUCCESS;
    if (SwapchainUpscale::Active()) {
        CpuTelemetry::AddPresentNs(CpuTelemetry::MonoNs() - t0);
        result = SwapchainUpscale::QueuePresentKHR(queue, info);
    } else if (!Overlay::IsOpen() && Overlay::Sharpness() <= 0.0f) {
        CpuTelemetry::AddPresentNs(CpuTelemetry::MonoNs() - t0);
        result = Overlay::Present(queue, info, data.queue_present);
    } else {
        result = Overlay::Present(queue, info, data.queue_present);
    }
    const uint64_t t1 = CpuTelemetry::MonoNs();
    if (DrsViewport::Active()) {
        DrsViewport::OnPresent(data.device);
    }
    if (Frames::Enabled()) {
        Frames::Present();
    }
    CpuTelemetry::AddPresentNs(CpuTelemetry::MonoNs() - t1);
    CpuTelemetry::OnPresent();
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
    return Hidden::Answer(all, DrsViewport::Active(), count, properties);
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
        Hidden::ClearFeatures(features->pNext, DrsViewport::Active());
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
    const uint32_t req_inst_api =
        (info != nullptr && info->pApplicationInfo != nullptr &&
         info->pApplicationInfo->apiVersion != 0u)
            ? info->pApplicationInfo->apiVersion
            : VK_API_VERSION_1_0;
    const VkInstanceCreateInfo* create_info = info;
    if (outer && ImplicitProfile::Active() && info != nullptr) {
        std::vector<const char*> plugin_exts;
        FramePipeline::QueryRequiredInstanceExtensions(&plugin_exts);
        if (ApiMajorMinor(req_inst_api) < VK_API_VERSION_1_1) {
            plugin_exts.push_back(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);
        }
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
    data.api_version = req_inst_api;
    data.has_phys_dev_props2 = ApiMajorMinor(req_inst_api) >= VK_API_VERSION_1_1;
    if (!data.has_phys_dev_props2 && create_info != nullptr) {
        for (uint32_t i = 0; i < create_info->enabledExtensionCount; ++i) {
            const char* ext = create_info->ppEnabledExtensionNames != nullptr
                                  ? create_info->ppEnabledExtensionNames[i]
                                  : nullptr;
            if (ext != nullptr &&
                std::strcmp(ext, VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME) == 0) {
                data.has_phys_dev_props2 = true;
                break;
            }
        }
    }
    data.next_gipa = next_gipa;
    data.destroy = reinterpret_cast<PFN_vkDestroyInstance>(forward("vkDestroyInstance"));
    data.enumerate_device_extensions = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
        forward("vkEnumerateDeviceExtensionProperties"));
    data.get_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
        forward("vkGetPhysicalDeviceProperties"));
    data.get_features =
        reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures>(forward("vkGetPhysicalDeviceFeatures"));
    if (ApiMajorMinor(req_inst_api) >= VK_API_VERSION_1_1) {
        data.get_features2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
            forward("vkGetPhysicalDeviceFeatures2"));
    }
    if (data.get_features2 == nullptr && data.has_phys_dev_props2) {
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
    struct PnextChainGuard {
        std::vector<VkBaseOutStructure*> chains;
        ~PnextChainGuard() {
            for (VkBaseOutStructure* c : chains) {
                if (c != nullptr) {
                    c->pNext = nullptr;
                    vku::FreePnextChain(c);
                }
            }
        }
    } pnext_guard;
    std::vector<VkLayerDeviceCreateInfo> loader_node_copies;
    VkPhysicalDeviceFeatures local_enabled_features{};
    VkPhysicalDeviceFeatures2 local_features2{};
    VkPhysicalDeviceVulkan12Features local_v12{};
    VkPhysicalDeviceShaderFloat16Int8Features local_f16i8{};
    VkPhysicalDeviceVulkan13Features local_v13{};
    VkPhysicalDeviceShaderIntegerDotProductFeatures local_idot{};
    VkPhysicalDeviceMaintenance4Features local_maint4{};
    VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR local_deriv{};

    std::vector<const char*> extensions;
    VkDeviceCreateInfo stripped = *info;
    if (active_before) {
        const bool drs_active = DrsViewport::Active();
        for (uint32_t i = 0; i < info->enabledExtensionCount; ++i) {
            if (!Hidden::Is(info->ppEnabledExtensionNames[i], drs_active)) {
                extensions.push_back(info->ppEnabledExtensionNames[i]);
            }
        }
        if (outer) {
            PFN_vkEnumerateDeviceExtensionProperties enum_exts = nullptr;
            PFN_vkGetPhysicalDeviceProperties get_props = nullptr;
            PFN_vkGetPhysicalDeviceFeatures get_feats = nullptr;
            PFN_vkGetPhysicalDeviceFeatures2 get_feats2 = nullptr;
            uint32_t inst_api_ver = VK_API_VERSION_1_0;
            bool has_phys_props2 = false;
            {
                std::scoped_lock guard{lock};
                const auto it = instances[Slot].find(Key(physical));
                if (it != instances[Slot].end()) {
                    enum_exts = it->second.enumerate_device_extensions;
                    get_props = it->second.get_properties;
                    get_feats = it->second.get_features;
                    get_feats2 = it->second.get_features2;
                    inst_api_ver = it->second.api_version;
                    has_phys_props2 = it->second.has_phys_dev_props2;
                }
            }

            std::vector<VkExtensionProperties> available;
            bool enum_exts_ok = false;
            if (enum_exts != nullptr) {
                uint32_t avail_count = 0;
                if (enum_exts(physical, nullptr, &avail_count, nullptr) == VK_SUCCESS) {
                    enum_exts_ok = true;
                    if (avail_count > 0) {
                        available.resize(avail_count);
                        if (enum_exts(physical, nullptr, &avail_count, available.data()) >= 0) {
                            available.resize(avail_count);
                        } else {
                            available.clear();
                            enum_exts_ok = false;
                        }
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
                if (!enum_exts_ok || Hidden::Is(target, drs_active)) {
                    return false;
                }
                for (const VkExtensionProperties& prop : available) {
                    if (std::strcmp(prop.extensionName, target) == 0) {
                        return true;
                    }
                }
                return false;
            };
            auto add_ext_if_supported = [&](const char* target, bool log_skip) {
                if (target == nullptr || target[0] == '\0') {
                    return false;
                }
                if (has_ext(target)) {
                    return true;
                }
                if (!is_available(target)) {
                    if (log_skip) {
                        Log("bine-shader-mods: frame plugin requested unsupported device "
                            "extension %s; skipping\n",
                            target);
                    }
                    return false;
                }
                extensions.push_back(target);
                return true;
            };

            std::vector<const char*> plugin_exts;
            FramePipeline::QueryRequiredDeviceExtensions(physical, &plugin_exts);
            for (const char* ext : plugin_exts) {
                add_ext_if_supported(ext, /*log_skip=*/true);
            }

            uint32_t effective_api = VK_API_VERSION_1_0;
            if (get_props != nullptr) {
                VkPhysicalDeviceProperties phys_props{};
                get_props(physical, &phys_props);
                effective_api =
                    std::min(ApiMajorMinor(inst_api_ver), ApiMajorMinor(phys_props.apiVersion));
            }

            // Query physical device support for FSR 4 / FSR 3.1 compute features using only
            // structures valid for the effective API version and supported extensions (0 VUID).
            const bool can_query_pnext = has_phys_props2 && get_feats2 != nullptr;
            const bool avail_deriv =
                can_query_pnext && is_available(VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME);
            const bool avail_f16i8_ext =
                can_query_pnext && is_available(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
            const bool avail_idot_ext =
                can_query_pnext && is_available(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
            const bool avail_maint4_ext =
                can_query_pnext && is_available(VK_KHR_MAINTENANCE_4_EXTENSION_NAME);

            bool sup_i16 = false;
            bool sup_ext_fmt = false;
            bool sup_write_no_fmt = false;
            bool sup_f16 = false;
            bool sup_i8 = false;
            bool sup_ssbo_i8 = false;
            bool sup_ubo_i8 = false;
            bool sup_idot = false;
            bool sup_maint4 = false;
            bool sup_subgrp_ctrl = false;
            bool sup_full_subgrp = false;
            bool sup_deriv_linear = false;

            if (can_query_pnext) {
                VkPhysicalDeviceFeatures2 q_f2{};
                q_f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
                void** q_tail = &q_f2.pNext;

                VkPhysicalDeviceVulkan12Features q_v12{};
                VkPhysicalDeviceShaderFloat16Int8Features q_f16i8{};
                if (effective_api >= VK_API_VERSION_1_2) {
                    q_v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
                    *q_tail = &q_v12;
                    q_tail = &q_v12.pNext;
                } else if (avail_f16i8_ext) {
                    q_f16i8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
                    *q_tail = &q_f16i8;
                    q_tail = &q_f16i8.pNext;
                }

                VkPhysicalDeviceVulkan13Features q_v13{};
                VkPhysicalDeviceShaderIntegerDotProductFeatures q_idot{};
                VkPhysicalDeviceMaintenance4Features q_maint4{};
                if (effective_api >= VK_API_VERSION_1_3) {
                    q_v13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
                    *q_tail = &q_v13;
                    q_tail = &q_v13.pNext;
                } else {
                    if (avail_idot_ext) {
                        q_idot.sType =
                            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
                        *q_tail = &q_idot;
                        q_tail = &q_idot.pNext;
                    }
                    if (avail_maint4_ext) {
                        q_maint4.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES;
                        *q_tail = &q_maint4;
                        q_tail = &q_maint4.pNext;
                    }
                }

                VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR q_deriv{};
                if (avail_deriv) {
                    q_deriv.sType =
                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR;
                    *q_tail = &q_deriv;
                    q_tail = &q_deriv.pNext;
                }

                get_feats2(physical, &q_f2);
                sup_i16 = q_f2.features.shaderInt16 == VK_TRUE;
                sup_ext_fmt = q_f2.features.shaderStorageImageExtendedFormats == VK_TRUE;
                sup_write_no_fmt = q_f2.features.shaderStorageImageWriteWithoutFormat == VK_TRUE;
                sup_f16 = (effective_api >= VK_API_VERSION_1_2 ? q_v12.shaderFloat16
                                                               : q_f16i8.shaderFloat16) == VK_TRUE;
                sup_i8 = (effective_api >= VK_API_VERSION_1_2 ? q_v12.shaderInt8
                                                              : q_f16i8.shaderInt8) == VK_TRUE;
                sup_ssbo_i8 =
                    effective_api >= VK_API_VERSION_1_2 && q_v12.storageBuffer8BitAccess == VK_TRUE;
                sup_ubo_i8 = effective_api >= VK_API_VERSION_1_2 &&
                             q_v12.uniformAndStorageBuffer8BitAccess == VK_TRUE;
                sup_idot = (effective_api >= VK_API_VERSION_1_3
                                ? q_v13.shaderIntegerDotProduct
                                : q_idot.shaderIntegerDotProduct) == VK_TRUE;
                sup_maint4 = (effective_api >= VK_API_VERSION_1_3
                                  ? q_v13.maintenance4
                                  : q_maint4.maintenance4) == VK_TRUE;
                sup_subgrp_ctrl =
                    effective_api >= VK_API_VERSION_1_3 && q_v13.subgroupSizeControl == VK_TRUE;
                sup_full_subgrp =
                    effective_api >= VK_API_VERSION_1_3 && q_v13.computeFullSubgroups == VK_TRUE;
                sup_deriv_linear = avail_deriv && q_deriv.computeDerivativeGroupLinear == VK_TRUE;
            } else if (get_feats != nullptr) {
                VkPhysicalDeviceFeatures q_f1{};
                get_feats(physical, &q_f1);
                sup_i16 = q_f1.shaderInt16 == VK_TRUE;
                sup_ext_fmt = q_f1.shaderStorageImageExtendedFormats == VK_TRUE;
                sup_write_no_fmt = q_f1.shaderStorageImageWriteWithoutFormat == VK_TRUE;
            }

            // Inspect the application's pNext chain without mutating any node in place.
            // Also detect whether the app already chained any Vulkan-1.2-promoted or
            // Vulkan-1.3-promoted extension feature struct (such as DynamicRenderingFeatures or
            // TimelineSemaphoreFeatures in DXVK), in which case appending Vulkan12Features /
            // Vulkan13Features would violate VUID-VkDeviceCreateInfo-pNext-02830 / 06532.
            std::vector<const VkBaseInStructure*> orig_nodes;
            int idx_f2 = -1;
            int idx_v12 = -1;
            int idx_f16i8 = -1;
            int idx_v13 = -1;
            int idx_idot = -1;
            int idx_maint4 = -1;
            int idx_deriv = -1;
            bool has_promoted_v12_struct = false;
            bool has_promoted_v13_struct = false;
            size_t loader_node_count = 0;
            for (const auto* node = static_cast<const VkBaseInStructure*>(info->pNext);
                 node != nullptr; node = node->pNext) {
                const int idx = static_cast<int>(orig_nodes.size());
                orig_nodes.push_back(node);
                if (IsPromotedToVulkan12FeatureStruct(node->sType)) {
                    has_promoted_v12_struct = true;
                }
                if (IsPromotedToVulkan13FeatureStruct(node->sType)) {
                    has_promoted_v13_struct = true;
                }
                switch (node->sType) {
                case VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO:
                    ++loader_node_count;
                    break;
                case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2:
                    if (idx_f2 < 0) idx_f2 = idx;
                    break;
                case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES:
                    if (idx_v12 < 0) idx_v12 = idx;
                    break;
                case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES:
                    if (idx_f16i8 < 0) idx_f16i8 = idx;
                    break;
                case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES:
                    if (idx_v13 < 0) idx_v13 = idx;
                    break;
                case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES:
                    if (idx_idot < 0) idx_idot = idx;
                    break;
                case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES:
                    if (idx_maint4 < 0) idx_maint4 = idx;
                    break;
                case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR:
                    if (idx_deriv < 0) idx_deriv = idx;
                    break;
                default:
                    break;
                }
            }

            // Opportunistically enable device extensions required by FSR 4 even when the user
            // enables FSR 4 later at runtime from the Insert menu.
            const bool deriv_ext_enabled =
                avail_deriv &&
                add_ext_if_supported(VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME, false);
            const bool use_khr_f16i8 =
                idx_v12 < 0 && (effective_api < VK_API_VERSION_1_2 || has_promoted_v12_struct);
            bool f16i8_ext_enabled =
                effective_api >= VK_API_VERSION_1_2 ||
                has_ext(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
            if (!f16i8_ext_enabled && (sup_f16 || sup_i8) && use_khr_f16i8 && avail_f16i8_ext) {
                f16i8_ext_enabled =
                    add_ext_if_supported(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME, false);
            }
            const bool use_khr_v13_structs =
                idx_v13 < 0 && (effective_api < VK_API_VERSION_1_3 || has_promoted_v13_struct);
            bool idot_ext_enabled =
                effective_api >= VK_API_VERSION_1_3 ||
                has_ext(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
            if (!idot_ext_enabled && sup_idot && use_khr_v13_structs && avail_idot_ext) {
                idot_ext_enabled =
                    add_ext_if_supported(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME, false);
            }
            bool maint4_ext_enabled =
                effective_api >= VK_API_VERSION_1_3 || has_ext(VK_KHR_MAINTENANCE_4_EXTENSION_NAME);
            if (!maint4_ext_enabled && sup_maint4 && use_khr_v13_structs && avail_maint4_ext) {
                maint4_ext_enabled =
                    add_ext_if_supported(VK_KHR_MAINTENANCE_4_EXTENSION_NAME, false);
            }

            bool mod_f2 = false;
            bool mod_v12 = false;
            bool mod_f16i8 = false;
            bool mod_v13 = false;
            bool mod_idot = false;
            bool mod_maint4 = false;
            bool mod_deriv = false;
            std::vector<VkBaseOutStructure*> prepended;

            if (idx_f2 >= 0) {
                const auto* src =
                    reinterpret_cast<const VkPhysicalDeviceFeatures2*>(orig_nodes[idx_f2]);
                if ((sup_i16 && !src->features.shaderInt16) ||
                    (sup_ext_fmt && !src->features.shaderStorageImageExtendedFormats) ||
                    (sup_write_no_fmt && !src->features.shaderStorageImageWriteWithoutFormat)) {
                    local_features2 = *src;
                    if (sup_i16) local_features2.features.shaderInt16 = VK_TRUE;
                    if (sup_ext_fmt) {
                        local_features2.features.shaderStorageImageExtendedFormats = VK_TRUE;
                    }
                    if (sup_write_no_fmt) {
                        local_features2.features.shaderStorageImageWriteWithoutFormat = VK_TRUE;
                    }
                    mod_f2 = true;
                }
                stripped.pEnabledFeatures = nullptr;
            } else {
                if (info->pEnabledFeatures != nullptr) {
                    local_enabled_features = *info->pEnabledFeatures;
                }
                const bool need_f1 =
                    info->pEnabledFeatures != nullptr || sup_i16 || sup_ext_fmt || sup_write_no_fmt;
                if (sup_i16) local_enabled_features.shaderInt16 = VK_TRUE;
                if (sup_ext_fmt) {
                    local_enabled_features.shaderStorageImageExtendedFormats = VK_TRUE;
                }
                if (sup_write_no_fmt) {
                    local_enabled_features.shaderStorageImageWriteWithoutFormat = VK_TRUE;
                }
                stripped.pEnabledFeatures = need_f1 ? &local_enabled_features : nullptr;
            }

            if (can_query_pnext) {
                if (idx_v12 >= 0) {
                    const auto* src = reinterpret_cast<const VkPhysicalDeviceVulkan12Features*>(
                        orig_nodes[idx_v12]);
                    if ((sup_f16 && !src->shaderFloat16) || (sup_i8 && !src->shaderInt8) ||
                        (sup_ssbo_i8 && !src->storageBuffer8BitAccess) ||
                        (sup_ubo_i8 && !src->uniformAndStorageBuffer8BitAccess)) {
                        local_v12 = *src;
                        if (sup_f16) local_v12.shaderFloat16 = VK_TRUE;
                        if (sup_i8) local_v12.shaderInt8 = VK_TRUE;
                        if (sup_ssbo_i8) local_v12.storageBuffer8BitAccess = VK_TRUE;
                        if (sup_ubo_i8) local_v12.uniformAndStorageBuffer8BitAccess = VK_TRUE;
                        mod_v12 = true;
                    }
                } else if (idx_f16i8 >= 0) {
                    const auto* src =
                        reinterpret_cast<const VkPhysicalDeviceShaderFloat16Int8Features*>(
                            orig_nodes[idx_f16i8]);
                    if ((sup_f16 && !src->shaderFloat16) || (sup_i8 && !src->shaderInt8)) {
                        local_f16i8 = *src;
                        if (sup_f16) local_f16i8.shaderFloat16 = VK_TRUE;
                        if (sup_i8) local_f16i8.shaderInt8 = VK_TRUE;
                        mod_f16i8 = true;
                    }
                } else if (sup_f16 || sup_i8) {
                    if (!use_khr_f16i8) {
                        local_v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
                        local_v12.shaderFloat16 = sup_f16 ? VK_TRUE : VK_FALSE;
                        local_v12.shaderInt8 = sup_i8 ? VK_TRUE : VK_FALSE;
                        local_v12.storageBuffer8BitAccess = sup_ssbo_i8 ? VK_TRUE : VK_FALSE;
                        local_v12.uniformAndStorageBuffer8BitAccess =
                            sup_ubo_i8 ? VK_TRUE : VK_FALSE;
                        prepended.push_back(reinterpret_cast<VkBaseOutStructure*>(&local_v12));
                    } else if (f16i8_ext_enabled) {
                        local_f16i8.sType =
                            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
                        local_f16i8.shaderFloat16 = sup_f16 ? VK_TRUE : VK_FALSE;
                        local_f16i8.shaderInt8 = sup_i8 ? VK_TRUE : VK_FALSE;
                        prepended.push_back(reinterpret_cast<VkBaseOutStructure*>(&local_f16i8));
                    }
                }

                if (idx_v13 >= 0) {
                    const auto* src = reinterpret_cast<const VkPhysicalDeviceVulkan13Features*>(
                        orig_nodes[idx_v13]);
                    if ((sup_idot && !src->shaderIntegerDotProduct) ||
                        (sup_maint4 && !src->maintenance4) ||
                        (sup_subgrp_ctrl && !src->subgroupSizeControl) ||
                        (sup_full_subgrp && !src->computeFullSubgroups)) {
                        local_v13 = *src;
                        if (sup_idot) local_v13.shaderIntegerDotProduct = VK_TRUE;
                        if (sup_maint4) local_v13.maintenance4 = VK_TRUE;
                        if (sup_subgrp_ctrl) local_v13.subgroupSizeControl = VK_TRUE;
                        if (sup_full_subgrp) local_v13.computeFullSubgroups = VK_TRUE;
                        mod_v13 = true;
                    }
                } else if (!use_khr_v13_structs) {
                    if (sup_idot || sup_maint4 || sup_subgrp_ctrl || sup_full_subgrp) {
                        local_v13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
                        local_v13.shaderIntegerDotProduct = sup_idot ? VK_TRUE : VK_FALSE;
                        local_v13.maintenance4 = sup_maint4 ? VK_TRUE : VK_FALSE;
                        local_v13.subgroupSizeControl = sup_subgrp_ctrl ? VK_TRUE : VK_FALSE;
                        local_v13.computeFullSubgroups = sup_full_subgrp ? VK_TRUE : VK_FALSE;
                        prepended.push_back(reinterpret_cast<VkBaseOutStructure*>(&local_v13));
                    }
                } else {
                    if (idx_idot >= 0) {
                        const auto* src =
                            reinterpret_cast<const VkPhysicalDeviceShaderIntegerDotProductFeatures*>(
                                orig_nodes[idx_idot]);
                        if (sup_idot && !src->shaderIntegerDotProduct) {
                            local_idot = *src;
                            local_idot.shaderIntegerDotProduct = VK_TRUE;
                            mod_idot = true;
                        }
                    } else if (sup_idot && idot_ext_enabled) {
                        local_idot.sType =
                            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
                        local_idot.shaderIntegerDotProduct = VK_TRUE;
                        prepended.push_back(reinterpret_cast<VkBaseOutStructure*>(&local_idot));
                    }

                    if (idx_maint4 >= 0) {
                        const auto* src =
                            reinterpret_cast<const VkPhysicalDeviceMaintenance4Features*>(
                                orig_nodes[idx_maint4]);
                        if (sup_maint4 && !src->maintenance4) {
                            local_maint4 = *src;
                            local_maint4.maintenance4 = VK_TRUE;
                            mod_maint4 = true;
                        }
                    } else if (sup_maint4 && maint4_ext_enabled) {
                        local_maint4.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES;
                        local_maint4.maintenance4 = VK_TRUE;
                        prepended.push_back(reinterpret_cast<VkBaseOutStructure*>(&local_maint4));
                    }
                }

                if (deriv_ext_enabled && sup_deriv_linear) {
                    if (idx_deriv >= 0) {
                        const auto* src = reinterpret_cast<
                            const VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR*>(
                            orig_nodes[idx_deriv]);
                        if (!src->computeDerivativeGroupLinear) {
                            local_deriv = *src;
                            local_deriv.computeDerivativeGroupLinear = VK_TRUE;
                            mod_deriv = true;
                        }
                    } else {
                        local_deriv.sType =
                            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR;
                        local_deriv.computeDerivativeGroupLinear = VK_TRUE;
                        prepended.push_back(reinterpret_cast<VkBaseOutStructure*>(&local_deriv));
                    }
                }
            }

            int last_modified_idx = -1;
            if (mod_f2) last_modified_idx = std::max(last_modified_idx, idx_f2);
            if (mod_v12) last_modified_idx = std::max(last_modified_idx, idx_v12);
            if (mod_f16i8) last_modified_idx = std::max(last_modified_idx, idx_f16i8);
            if (mod_v13) last_modified_idx = std::max(last_modified_idx, idx_v13);
            if (mod_idot) last_modified_idx = std::max(last_modified_idx, idx_idot);
            if (mod_maint4) last_modified_idx = std::max(last_modified_idx, idx_maint4);
            if (mod_deriv) last_modified_idx = std::max(last_modified_idx, idx_deriv);

            const void* chain_head = info->pNext;
            if (last_modified_idx >= 0) {
                loader_node_copies.reserve(loader_node_count);
                std::vector<VkBaseOutStructure*> cloned_prefix(
                    static_cast<size_t>(last_modified_idx + 1), nullptr);
                bool clone_ok = true;
                for (int i = 0; i <= last_modified_idx; ++i) {
                    if (mod_f2 && i == idx_f2) {
                        cloned_prefix[i] =
                            reinterpret_cast<VkBaseOutStructure*>(&local_features2);
                    } else if (mod_v12 && i == idx_v12) {
                        cloned_prefix[i] = reinterpret_cast<VkBaseOutStructure*>(&local_v12);
                    } else if (mod_f16i8 && i == idx_f16i8) {
                        cloned_prefix[i] = reinterpret_cast<VkBaseOutStructure*>(&local_f16i8);
                    } else if (mod_v13 && i == idx_v13) {
                        cloned_prefix[i] = reinterpret_cast<VkBaseOutStructure*>(&local_v13);
                    } else if (mod_idot && i == idx_idot) {
                        cloned_prefix[i] = reinterpret_cast<VkBaseOutStructure*>(&local_idot);
                    } else if (mod_maint4 && i == idx_maint4) {
                        cloned_prefix[i] = reinterpret_cast<VkBaseOutStructure*>(&local_maint4);
                    } else if (mod_deriv && i == idx_deriv) {
                        cloned_prefix[i] = reinterpret_cast<VkBaseOutStructure*>(&local_deriv);
                    } else if (orig_nodes[i]->sType ==
                               VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO) {
                        loader_node_copies.push_back(
                            *reinterpret_cast<const VkLayerDeviceCreateInfo*>(orig_nodes[i]));
                        cloned_prefix[i] =
                            reinterpret_cast<VkBaseOutStructure*>(&loader_node_copies.back());
                    } else {
                        auto* copied =
                            static_cast<VkBaseOutStructure*>(vku::SafePnextCopy(orig_nodes[i]));
                        if (copied == nullptr || copied->sType != orig_nodes[i]->sType) {
                            if (copied != nullptr) {
                                vku::FreePnextChain(copied);
                            }
                            clone_ok = false;
                            break;
                        }
                        if (copied->pNext != nullptr) {
                            vku::FreePnextChain(copied->pNext);
                            copied->pNext = nullptr;
                        }
                        pnext_guard.chains.push_back(copied);
                        cloned_prefix[i] = copied;
                    }
                }
                if (clone_ok) {
                    for (int i = 0; i < last_modified_idx; ++i) {
                        cloned_prefix[i]->pNext = cloned_prefix[i + 1];
                    }
                    const size_t tail_idx = static_cast<size_t>(last_modified_idx + 1);
                    cloned_prefix[last_modified_idx]->pNext =
                        tail_idx < orig_nodes.size()
                            ? reinterpret_cast<VkBaseOutStructure*>(
                                  const_cast<VkBaseInStructure*>(orig_nodes[tail_idx]))
                            : nullptr;
                    chain_head = cloned_prefix[0];
                } else {
                    Log("bine-shader-mods: skipped in-chain pNext clone due to unrecognized "
                        "extension struct\n");
                }
            }

            if (!prepended.empty()) {
                for (size_t i = 0; i + 1 < prepended.size(); ++i) {
                    prepended[i]->pNext = prepended[i + 1];
                }
                prepended.back()->pNext =
                    reinterpret_cast<VkBaseOutStructure*>(const_cast<void*>(chain_head));
                chain_head = prepended[0];
            }
            stripped.pNext = chain_head;
        }
        stripped.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
        stripped.ppEnabledExtensionNames = extensions.data();
    }
    const VkDeviceCreateInfo* final_device_info = active_before ? &stripped : info;
    const uint32_t enabled_upscaler_caps = InspectEnabledUpscalerCaps(final_device_info);
    const VkResult result = create(physical, final_device_info, allocator, device);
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
    data.upscaler_device_caps = enabled_upscaler_caps;
    if (!outer || !active_before || !ImplicitProfile::Active()) {
        // Passthrough (or nested copy under duplicate insertion): only track vkDestroyDevice so
        // the per-slot dispatch entry is released cleanly on teardown.
        data.destroy = reinterpret_cast<PFN_vkDestroyDevice>(get("vkDestroyDevice"));
        std::unique_lock guard{lock};
        devices[Slot][Key(*device)] = std::make_unique<DeviceData>(std::move(data));
        detail::g_device_epoch.fetch_add(1, std::memory_order_acq_rel);
    DrsPerf::InvalidateInlineFastGuard();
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
    bool has_desc_buf_ext = false;
    if (final_device_info != nullptr && final_device_info->ppEnabledExtensionNames != nullptr) {
        for (uint32_t i = 0; i < final_device_info->enabledExtensionCount; ++i) {
            if (final_device_info->ppEnabledExtensionNames[i] != nullptr &&
                std::strcmp(final_device_info->ppEnabledExtensionNames[i],
                            "VK_EXT_descriptor_buffer") == 0) {
                has_desc_buf_ext = true;
                break;
            }
        }
    }
    if (data.get_descriptor_ext != nullptr && instance != VK_NULL_HANDLE &&
        (!DrsPerf::FramesSkipUnused() || has_desc_buf_ext)) {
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
    DrsPerf::InvalidateInlineFastGuard();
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
    DrsPerf::InvalidateInlineFastGuard();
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
        "vkBeginCommandBuffer",       "vkResetCommandBuffer",
        "vkFreeCommandBuffers",       "vkAllocateCommandBuffers",
        "vkResetCommandPool",         "vkDestroyCommandPool",
        "vkBeginCommandBuffer",       "vkEndCommandBuffer",
        "vkResetCommandBuffer",       "vkFreeCommandBuffers",
        "vkAllocateCommandBuffers",   "vkResetCommandPool",
        "vkDestroyCommandPool",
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
