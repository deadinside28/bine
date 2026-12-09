// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine vulkan: C99 ABI implementation exported from `BineCore` (`libbine_core.so`).
#include "vulkan/gpu_vulkan_c_abi.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include "vulkan/access_tracker.h"
#include "vulkan/command_pool.h"
#include "vulkan/descriptor_heap.h"
#include "vulkan/instance.h"
#include "vulkan/nv_emulation.h"
#include "vulkan/platform.h"
#include "vulkan/shader_module.h"
#include "vulkan/staging_pool.h"
#include "vulkan/swapchain.h"
#include "vulkan/timeline.h"

namespace {

using namespace BineCore::Vulkan;

inline Instance* Unwrap(BineVkInstanceHandle h) noexcept {
    return reinterpret_cast<Instance*>(h);
}
inline Semaphore* Unwrap(BineVkTimelineHandle h) noexcept {
    return reinterpret_cast<Semaphore*>(h);
}
inline CommandPool* Unwrap(BineVkCommandPoolHandle h) noexcept {
    return reinterpret_cast<CommandPool*>(h);
}
inline SecondaryCommandPool* Unwrap(BineVkSecondaryCommandPoolHandle h) noexcept {
    return reinterpret_cast<SecondaryCommandPool*>(h);
}
inline DescriptorHeap* Unwrap(BineVkDescriptorHeapHandle h) noexcept {
    return reinterpret_cast<DescriptorHeap*>(h);
}
inline StagingBufferPool* Unwrap(BineVkStagingPoolHandle h) noexcept {
    return reinterpret_cast<StagingBufferPool*>(h);
}
inline Swapchain* Unwrap(BineVkSwapchainHandle h) noexcept {
    return reinterpret_cast<Swapchain*>(h);
}
inline AccessTracker* Unwrap(BineVkAccessTrackerHandle h) noexcept {
    return reinterpret_cast<AccessTracker*>(h);
}

// --- NvEmulation --------------------------------------------------------------------------------

uint32_t AbiNvEmulationMode() {
    return static_cast<uint32_t>(NvEmulation::Mode());
}

int32_t AbiNvEmulationEnabled() {
    return NvEmulation::Enabled() ? 1 : 0;
}

int32_t AbiNvEmulationBarycentricsKept() {
    return NvEmulation::BarycentricsKept() ? 1 : 0;
}

int32_t AbiNvEmulationExtensionMissing(const char* ext_name) {
    if (ext_name == nullptr) {
        return 0;
    }
    return NvEmulation::ExtensionMissing(std::string_view{ext_name}) ? 1 : 0;
}

// --- Platform & ShaderModule --------------------------------------------------------------------

int32_t AbiCreateStandaloneInstance(const BineVkInstanceConfig* config,
                                    BineGpuVkInstance* out_instance,
                                    BineGpuPFN_vkGetInstanceProcAddr* out_gipa) {
    if (out_instance == nullptr) {
        return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
    }
    BineVkInstanceConfig effective{};
    if (config != nullptr && config->struct_size >= 8u &&
        config->abi_version == BINE_GPU_VULKAN_ABI_VERSION) {
        bine_vk_instance_config_init(&effective);
        std::memcpy(&effective, config,
                    std::min<std::size_t>(sizeof(effective), config->struct_size));
        effective.struct_size = static_cast<uint32_t>(sizeof(effective));
    } else {
        bine_vk_instance_config_init(&effective);
    }
    PFN_vkGetInstanceProcAddr gipa = nullptr;
    vk::UniqueInstance created = CreateInstance(effective, &gipa);
    if (!created) {
        return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
    }
    *out_instance = static_cast<BineGpuVkInstance>(static_cast<VkInstance>(created.release()));
    if (out_gipa != nullptr) {
        *out_gipa = gipa;
    }
    return static_cast<int32_t>(VK_SUCCESS);
}

void AbiDestroyStandaloneInstance(BineGpuVkInstance instance) {
    if (instance != nullptr) {
        vk::Instance{static_cast<VkInstance>(instance)}.destroy();
    }
}

int32_t AbiCreateWindowSurface(BineGpuVkInstance instance,
                               const BineVkWindowSurfaceDesc* surface_desc,
                               BineGpuVkSurfaceKHR* out_surface) {
    if (instance == nullptr || surface_desc == nullptr || out_surface == nullptr) {
        return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
    }
    const vk::SurfaceKHR surf =
        CreateSurface(vk::Instance{static_cast<VkInstance>(instance)}, *surface_desc);
    *out_surface = static_cast<BineGpuVkSurfaceKHR>(static_cast<VkSurfaceKHR>(surf));
    return static_cast<int32_t>(VK_SUCCESS);
}

int32_t AbiCreateDebugMessenger(BineGpuVkInstance instance, const BineLogSink* log_sink,
                                uint64_t* out_messenger_handle) {
    if (instance == nullptr || out_messenger_handle == nullptr) {
        return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
    }
    vk::UniqueDebugUtilsMessengerEXT msgr =
        CreateDebugCallback(vk::Instance{static_cast<VkInstance>(instance)}, log_sink);
    const VkDebugUtilsMessengerEXT raw = static_cast<VkDebugUtilsMessengerEXT>(msgr.release());
    *out_messenger_handle = std::bit_cast<uint64_t>(raw);
    return static_cast<int32_t>(VK_SUCCESS);
}

void AbiDestroyDebugMessenger(BineGpuVkInstance instance, uint64_t messenger_handle) {
    if (instance == nullptr || messenger_handle == 0ull) {
        return;
    }
    const auto raw = std::bit_cast<VkDebugUtilsMessengerEXT>(messenger_handle);
    vk::Instance{static_cast<VkInstance>(instance)}.destroyDebugUtilsMessengerEXT(
        vk::DebugUtilsMessengerEXT{raw});
}

int32_t AbiSetObjectName(BineGpuVkDevice device, int32_t vk_object_type, uint64_t object_handle,
                         const char* name) {
    if (device == nullptr) {
        return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
    }
    const vk::Result res =
        SetObjectNameRaw(vk::Device{static_cast<VkDevice>(device)},
                         static_cast<vk::ObjectType>(vk_object_type), object_handle, name);
    return static_cast<int32_t>(res);
}

int32_t AbiCompileSpv(BineGpuVkDevice device, const uint32_t* code_words, std::size_t word_count,
                      BineGpuVkShaderModule* out_module) {
    if (device == nullptr || code_words == nullptr || word_count == 0u || out_module == nullptr) {
        return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
    }
    vk::ShaderModule mod{};
    const vk::Result res = TryCompileSPV(std::span<const u32>{code_words, word_count},
                                         vk::Device{static_cast<VkDevice>(device)}, &mod);
    *out_module = static_cast<BineGpuVkShaderModule>(static_cast<VkShaderModule>(mod));
    return static_cast<int32_t>(res);
}

// --- Instance -----------------------------------------------------------------------------------

int32_t AbiInstanceCreate(const BineVkInstanceConfig* config, BineVkInstanceHandle* out_instance,
                          BineVkDeviceCaps* out_caps) {
    if (out_instance == nullptr) {
        return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
    }
    BineVkInstanceConfig effective{};
    bine_vk_instance_config_init(&effective);
    if (config != nullptr) {
        if (config->abi_version != BINE_GPU_VULKAN_ABI_VERSION || config->struct_size < 8u) {
            return static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
        }
        std::memcpy(&effective, config,
                    std::min<std::size_t>(sizeof(effective), config->struct_size));
        effective.struct_size = static_cast<uint32_t>(sizeof(effective));
    }
    auto inst = std::make_unique<Instance>(effective);
    if (out_caps != nullptr) {
        inst->FillCaps(*out_caps);
    }
    *out_instance = reinterpret_cast<BineVkInstanceHandle>(inst.release());
    return static_cast<int32_t>(VK_SUCCESS);
}

int32_t AbiInstanceWrapExternal(const BineVkExternalDeviceDesc* desc,
                                const BineVkInstanceConfig* optional_config,
                                BineVkInstanceHandle* out_instance, BineVkDeviceCaps* out_caps) {
    if (desc == nullptr || out_instance == nullptr ||
        desc->abi_version != BINE_GPU_VULKAN_ABI_VERSION ||
        desc->struct_size < sizeof(BineVkExternalDeviceDesc)) {
        return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
    }
    BineVkInstanceConfig effective{};
    const BineVkInstanceConfig* cfg_ptr = nullptr;
    if (optional_config != nullptr) {
        if (optional_config->abi_version != BINE_GPU_VULKAN_ABI_VERSION ||
            optional_config->struct_size < 8u) {
            return static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
        }
        bine_vk_instance_config_init(&effective);
        std::memcpy(&effective, optional_config,
                    std::min<std::size_t>(sizeof(effective), optional_config->struct_size));
        effective.struct_size = static_cast<uint32_t>(sizeof(effective));
        cfg_ptr = &effective;
    }
    auto inst = Instance::WrapExternal(*desc, cfg_ptr);
    if (out_caps != nullptr) {
        inst->FillCaps(*out_caps);
    }
    *out_instance = reinterpret_cast<BineVkInstanceHandle>(inst.release());
    return static_cast<int32_t>(VK_SUCCESS);
}

void AbiInstanceDestroy(BineVkInstanceHandle instance) {
    delete Unwrap(instance);
}

int32_t AbiInstanceGetCaps(BineVkInstanceHandle instance, BineVkDeviceCaps* out_caps) {
    const Instance* inst = Unwrap(instance);
    if (inst == nullptr || out_caps == nullptr) {
        return -1;
    }
    inst->FillCaps(*out_caps);
    return 0;
}

int32_t AbiInstanceCopyVkStructs(BineVkInstanceHandle instance, void* out_vk_props,
                                 std::size_t vk_props_size, void* out_vk_mem_props,
                                 std::size_t vk_mem_props_size, void* out_vk12_props,
                                 std::size_t vk12_props_size) {
    const Instance* inst = Unwrap(instance);
    if (inst == nullptr) {
        return -1;
    }
    inst->CopyVkStructs(out_vk_props, vk_props_size, out_vk_mem_props, vk_mem_props_size,
                        out_vk12_props, vk12_props_size);
    return 0;
}

uint32_t AbiInstanceForcedWaveSize(BineVkInstanceHandle instance, uint32_t vk_shader_stage_bit) {
    const Instance* inst = Unwrap(instance);
    if (inst == nullptr) {
        return 0u;
    }
    return inst->ForcedWaveSize(static_cast<vk::ShaderStageFlagBits>(vk_shader_stage_bit));
}

int32_t AbiInstanceForcesComputeWave64(BineVkInstanceHandle instance, uint64_t program_hash) {
    const Instance* inst = Unwrap(instance);
    if (inst == nullptr) {
        return 0;
    }
    return inst->ForcesComputeWave64(program_hash) ? 1 : 0;
}

uint32_t AbiInstanceComputeSubgroupSize(BineVkInstanceHandle instance, uint64_t program_hash) {
    const Instance* inst = Unwrap(instance);
    if (inst == nullptr) {
        return 64u;
    }
    return inst->ComputeSubgroupSize(program_hash);
}

uint32_t AbiInstanceRequiredSubgroupStagesStr(BineVkInstanceHandle instance, char* out_buf,
                                              uint32_t buf_cap) {
    const Instance* inst = Unwrap(instance);
    if (inst == nullptr) {
        if (out_buf != nullptr && buf_cap > 0u) {
            out_buf[0] = '\0';
        }
        return 0u;
    }
    const std::string text = inst->RequiredSubgroupStagesString();
    if (out_buf != nullptr && buf_cap > 0u) {
        const std::size_t n = std::min<std::size_t>(text.size(), buf_cap - 1u);
        std::memcpy(out_buf, text.data(), n);
        out_buf[n] = '\0';
    }
    return static_cast<uint32_t>(text.size());
}

uint64_t AbiInstanceGetDeviceMemoryUsage(BineVkInstanceHandle instance) {
    const Instance* inst = Unwrap(instance);
    return inst != nullptr ? inst->GetDeviceMemoryUsage() : 0ull;
}

uint64_t AbiInstanceGetDeviceMemoryBudgetNow(BineVkInstanceHandle instance) {
    const Instance* inst = Unwrap(instance);
    return inst != nullptr ? inst->GetDeviceMemoryBudgetNow() : 0ull;
}

void AbiVmaDeviceUsage(BineVkInstanceHandle instance, uint64_t* out_block_bytes,
                       uint64_t* out_allocation_bytes) {
    u64 blocks = 0;
    u64 allocs = 0;
    if (const Instance* inst = Unwrap(instance)) {
        inst->QueryVmaDeviceUsage(blocks, allocs);
    } else {
        VmaDeviceUsage(blocks, allocs);
    }
    if (out_block_bytes != nullptr) {
        *out_block_bytes = blocks;
    }
    if (out_allocation_bytes != nullptr) {
        *out_allocation_bytes = allocs;
    }
}

void AbiVmaDeviceBudget(BineVkInstanceHandle instance, uint64_t* out_usage_bytes,
                        uint64_t* out_budget_bytes) {
    u64 usage = 0;
    u64 budget = 0;
    if (const Instance* inst = Unwrap(instance)) {
        inst->QueryVmaDeviceBudget(usage, budget);
    } else {
        VmaDeviceBudget(usage, budget);
    }
    if (out_usage_bytes != nullptr) {
        *out_usage_bytes = usage;
    }
    if (out_budget_bytes != nullptr) {
        *out_budget_bytes = budget;
    }
}

int32_t AbiInstanceIsFormatSupported(BineVkInstanceHandle instance, uint32_t vk_format,
                                     uint64_t format_feature_flags2) {
    const Instance* inst = Unwrap(instance);
    if (inst == nullptr) {
        return 0;
    }
    return inst->IsFormatSupported(static_cast<vk::Format>(vk_format),
                                   static_cast<vk::FormatFeatureFlags2>(format_feature_flags2))
               ? 1
               : 0;
}

uint32_t AbiInstanceGetSupportedFormat(BineVkInstanceHandle instance, uint32_t vk_format,
                                       uint64_t format_feature_flags2) {
    const Instance* inst = Unwrap(instance);
    if (inst == nullptr) {
        return vk_format;
    }
    return static_cast<uint32_t>(
        inst->GetSupportedFormat(static_cast<vk::Format>(vk_format),
                                 static_cast<vk::FormatFeatureFlags2>(format_feature_flags2)));
}

int32_t AbiInstanceGetImageFormatProperties(BineVkInstanceHandle instance,
                                            const BineVkImageFormatQuery* query,
                                            BineVkImageFormatResult* out_result) {
    const Instance* inst = Unwrap(instance);
    if (inst == nullptr || query == nullptr || out_result == nullptr) {
        return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
    }
    bine_vk_image_format_result_init(out_result);
    const auto ans = inst->GetImageFormatProperties(
        static_cast<vk::Format>(query->format), static_cast<vk::ImageType>(query->image_type),
        static_cast<vk::ImageTiling>(query->tiling),
        static_cast<vk::ImageUsageFlags>(query->usage),
        static_cast<vk::ImageCreateFlags>(query->create_flags));
    out_result->vk_result = static_cast<int32_t>(ans.result);
    const auto& p = ans.value.imageFormatProperties;
    out_result->max_extent_width = p.maxExtent.width;
    out_result->max_extent_height = p.maxExtent.height;
    out_result->max_extent_depth = p.maxExtent.depth;
    out_result->max_mip_levels = p.maxMipLevels;
    out_result->max_array_layers = p.maxArrayLayers;
    out_result->sample_counts = static_cast<uint32_t>(static_cast<VkSampleCountFlags>(p.sampleCounts));
    out_result->max_resource_size = p.maxResourceSize;
    return out_result->vk_result;
}

void AbiInstanceLockAsyncCompute(BineVkInstanceHandle instance) {
    if (const Instance* inst = Unwrap(instance)) {
        inst->AsyncComputeMutex().lock();
    }
}

void AbiInstanceUnlockAsyncCompute(BineVkInstanceHandle instance) {
    if (const Instance* inst = Unwrap(instance)) {
        inst->AsyncComputeMutex().unlock();
    }
}

// --- Timeline -----------------------------------------------------------------------------------

int32_t AbiTimelineCreate(BineVkInstanceHandle instance, const BineVkTimelineConfig* config,
                          BineVkTimelineHandle* out_timeline,
                          BineVkTimelineSharedState** out_shared_state) {
    const Instance* inst = Unwrap(instance);
    if (inst == nullptr || out_timeline == nullptr) {
        return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
    }
    auto sem = std::make_unique<Semaphore>(*inst, config);
    if (out_shared_state != nullptr) {
        *out_shared_state = sem->SharedState();
    }
    *out_timeline = reinterpret_cast<BineVkTimelineHandle>(sem.release());
    return static_cast<int32_t>(VK_SUCCESS);
}

void AbiTimelineDestroy(BineVkTimelineHandle timeline) {
    delete Unwrap(timeline);
}

BineVkTimelineSharedState* AbiTimelineGetSharedState(BineVkTimelineHandle timeline) {
    Semaphore* sem = Unwrap(timeline);
    return sem != nullptr ? sem->SharedState() : nullptr;
}

void AbiTimelineRefresh(BineVkTimelineHandle timeline) {
    if (Semaphore* sem = Unwrap(timeline)) {
        sem->Refresh();
    }
}

void AbiTimelineWait(BineVkTimelineHandle timeline, uint64_t tick) {
    if (Semaphore* sem = Unwrap(timeline)) {
        sem->Wait(tick);
    }
}

// --- CommandPool & SecondaryCommandPool ---------------------------------------------------------

int32_t AbiCommandPoolCreate(BineVkInstanceHandle instance, BineVkTimelineHandle timeline,
                             BineVkCommandPoolHandle* out_pool) {
    const Instance* inst = Unwrap(instance);
    Semaphore* sem = Unwrap(timeline);
    if (inst == nullptr || sem == nullptr || out_pool == nullptr) {
        return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
    }
    auto pool = std::make_unique<CommandPool>(*inst, sem);
    *out_pool = reinterpret_cast<BineVkCommandPoolHandle>(pool.release());
    return static_cast<int32_t>(VK_SUCCESS);
}

void AbiCommandPoolDestroy(BineVkCommandPoolHandle pool) {
    delete Unwrap(pool);
}

BineGpuVkCommandBuffer AbiCommandPoolCommit(BineVkCommandPoolHandle pool) {
    CommandPool* p = Unwrap(pool);
    if (p == nullptr) {
        return nullptr;
    }
    return static_cast<BineGpuVkCommandBuffer>(static_cast<VkCommandBuffer>(p->Commit()));
}

int32_t AbiSecondaryCommandPoolCreate(BineVkInstanceHandle instance, BineVkTimelineHandle timeline,
                                      BineVkSecondaryCommandPoolHandle* out_pool) {
    const Instance* inst = Unwrap(instance);
    Semaphore* sem = Unwrap(timeline);
    if (inst == nullptr || sem == nullptr || out_pool == nullptr) {
        return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
    }
    auto pool = std::make_unique<SecondaryCommandPool>(*inst, sem);
    *out_pool = reinterpret_cast<BineVkSecondaryCommandPoolHandle>(pool.release());
    return static_cast<int32_t>(VK_SUCCESS);
}

void AbiSecondaryCommandPoolDestroy(BineVkSecondaryCommandPoolHandle pool) {
    delete Unwrap(pool);
}

BineGpuVkCommandBuffer AbiSecondaryCommandPoolCommit(BineVkSecondaryCommandPoolHandle pool) {
    SecondaryCommandPool* p = Unwrap(pool);
    if (p == nullptr) {
        return nullptr;
    }
    return static_cast<BineGpuVkCommandBuffer>(static_cast<VkCommandBuffer>(p->Commit()));
}

void AbiSecondaryCommandPoolRelease(BineVkSecondaryCommandPoolHandle pool,
                                    BineGpuVkCommandBuffer buffer) {
    if (SecondaryCommandPool* p = Unwrap(pool)) {
        p->Release(vk::CommandBuffer{static_cast<VkCommandBuffer>(buffer)});
    }
}

// --- DescriptorHeap -----------------------------------------------------------------------------

int32_t AbiDescriptorHeapCreate(BineVkInstanceHandle instance, BineVkTimelineHandle timeline,
                                const BineVkDescriptorPoolSize* sizes, uint32_t size_count,
                                uint32_t max_sets_per_pool, BineVkDescriptorHeapHandle* out_heap) {
    const Instance* inst = Unwrap(instance);
    Semaphore* sem = Unwrap(timeline);
    if (inst == nullptr || sem == nullptr || out_heap == nullptr ||
        (size_count > 0u && sizes == nullptr)) {
        return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
    }
    static_assert(sizeof(BineVkDescriptorPoolSize) == sizeof(vk::DescriptorPoolSize));
    const auto* vk_sizes = reinterpret_cast<const vk::DescriptorPoolSize*>(sizes);
    const u32 max_sets = max_sets_per_pool != 0u ? max_sets_per_pool : 1024u;
    auto heap = std::make_unique<DescriptorHeap>(
        *inst, sem, std::span<const vk::DescriptorPoolSize>{vk_sizes, size_count}, max_sets);
    *out_heap = reinterpret_cast<BineVkDescriptorHeapHandle>(heap.release());
    return static_cast<int32_t>(VK_SUCCESS);
}

void AbiDescriptorHeapDestroy(BineVkDescriptorHeapHandle heap) {
    delete Unwrap(heap);
}

BineGpuVkDescriptorSet AbiDescriptorHeapCommit(BineVkDescriptorHeapHandle heap,
                                               BineGpuVkDescriptorSetLayout layout) {
    DescriptorHeap* h = Unwrap(heap);
    if (h == nullptr) {
        return static_cast<BineGpuVkDescriptorSet>(VK_NULL_HANDLE);
    }
    const vk::DescriptorSet set =
        h->Commit(vk::DescriptorSetLayout{static_cast<VkDescriptorSetLayout>(layout)});
    return static_cast<BineGpuVkDescriptorSet>(static_cast<VkDescriptorSet>(set));
}

// --- StagingBufferPool --------------------------------------------------------------------------

int32_t AbiStagingPoolCreate(BineVkInstanceHandle instance, const BineVkStagingPoolConfig* config,
                             BineVkStagingPoolHandle* out_pool) {
    const Instance* inst = Unwrap(instance);
    if (inst == nullptr || out_pool == nullptr) {
        return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
    }
    BineVkStagingPoolConfig effective{};
    bine_vk_staging_pool_config_init(&effective);
    if (config != nullptr) {
        if (config->abi_version != BINE_GPU_VULKAN_ABI_VERSION || config->struct_size < 8u) {
            return static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
        }
        std::memcpy(&effective, config,
                    std::min<std::size_t>(sizeof(effective), config->struct_size));
        effective.struct_size = static_cast<uint32_t>(sizeof(effective));
    }
    auto pool = std::make_unique<StagingBufferPool>(*inst, effective);
    *out_pool = reinterpret_cast<BineVkStagingPoolHandle>(pool.release());
    return static_cast<int32_t>(VK_SUCCESS);
}

void AbiStagingPoolDestroy(BineVkStagingPoolHandle pool) {
    delete Unwrap(pool);
}

int32_t AbiStagingPoolRequest(BineVkStagingPoolHandle pool, uint64_t byte_size,
                              uint32_t memory_type, uint64_t alignment, int32_t deferred,
                              BineVkStagingSlice* out_slice) {
    StagingBufferPool* p = Unwrap(pool);
    if (p == nullptr || out_slice == nullptr) {
        return -1;
    }
    const StagingSlice s = p->Request(byte_size, static_cast<StagingMemoryKind>(memory_type),
                                      alignment, deferred != 0);
    bine_vk_staging_slice_init(out_slice);
    out_slice->mapped = s.mapped;
    out_slice->user_buffer = s.user_buffer;
    out_slice->vk_buffer = static_cast<BineGpuVkBuffer>(static_cast<VkBuffer>(s.vk_buffer));
    out_slice->offset = s.offset;
    out_slice->size = s.size;
    out_slice->memory_type = static_cast<uint32_t>(s.type);
    return 0;
}

StagingSlice ToInternalSlice(const BineVkStagingSlice& s) noexcept {
    return StagingSlice{
        .mapped = s.mapped,
        .user_buffer = s.user_buffer,
        .vk_buffer = vk::Buffer{static_cast<VkBuffer>(s.vk_buffer)},
        .offset = s.offset,
        .size = s.size,
        .type = static_cast<StagingMemoryKind>(s.memory_type),
    };
}

void AbiStagingPoolFreeDeferred(BineVkStagingPoolHandle pool, const BineVkStagingSlice* slice) {
    StagingBufferPool* p = Unwrap(pool);
    if (p != nullptr && slice != nullptr) {
        p->FreeDeferred(ToInternalSlice(*slice));
    }
}

void AbiStagingPoolTickFrame(BineVkStagingPoolHandle pool) {
    if (StagingBufferPool* p = Unwrap(pool)) {
        p->TickFrame();
    }
}

void AbiStagingPoolFlushSlice(BineVkStagingPoolHandle pool, const BineVkStagingSlice* slice) {
    const StagingBufferPool* p = Unwrap(pool);
    if (p != nullptr && slice != nullptr) {
        p->FlushSlice(ToInternalSlice(*slice));
    }
}

void AbiStagingPoolInvalidateSlice(BineVkStagingPoolHandle pool, const BineVkStagingSlice* slice) {
    const StagingBufferPool* p = Unwrap(pool);
    if (p != nullptr && slice != nullptr) {
        p->InvalidateSlice(ToInternalSlice(*slice));
    }
}

// --- Swapchain ----------------------------------------------------------------------------------

int32_t AbiSwapchainCreate(BineVkInstanceHandle instance, const BineVkSwapchainConfig* config,
                           BineVkSwapchainHandle* out_swapchain,
                           const BineVkSwapchainState** out_state) {
    const Instance* inst = Unwrap(instance);
    if (inst == nullptr || config == nullptr || out_swapchain == nullptr) {
        return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
    }
    BineVkSwapchainConfig effective{};
    bine_vk_swapchain_config_init(&effective);
    if (config->abi_version != BINE_GPU_VULKAN_ABI_VERSION || config->struct_size < 8u) {
        return static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
    }
    std::memcpy(&effective, config, std::min<std::size_t>(sizeof(effective), config->struct_size));
    effective.struct_size = static_cast<uint32_t>(sizeof(effective));

    auto sc = std::make_unique<Swapchain>(*inst, effective);
    if (out_state != nullptr) {
        *out_state = sc->GetState();
    }
    *out_swapchain = reinterpret_cast<BineVkSwapchainHandle>(sc.release());
    return static_cast<int32_t>(VK_SUCCESS);
}

void AbiSwapchainDestroy(BineVkSwapchainHandle swapchain) {
    delete Unwrap(swapchain);
}

const BineVkSwapchainState* AbiSwapchainGetState(BineVkSwapchainHandle swapchain) {
    const Swapchain* sc = Unwrap(swapchain);
    return sc != nullptr ? sc->GetState() : nullptr;
}

int32_t AbiSwapchainAcquireNextImage(BineVkSwapchainHandle swapchain) {
    Swapchain* sc = Unwrap(swapchain);
    return (sc != nullptr && sc->AcquireNextImage()) ? 1 : 0;
}

int32_t AbiSwapchainPresent(BineVkSwapchainHandle swapchain, uint64_t present_id) {
    Swapchain* sc = Unwrap(swapchain);
    return (sc != nullptr && sc->Present(present_id)) ? 1 : 0;
}

void AbiSwapchainRecreate(BineVkSwapchainHandle swapchain, uint32_t new_width,
                          uint32_t new_height) {
    if (Swapchain* sc = Unwrap(swapchain)) {
        sc->Recreate(new_width, new_height);
    }
}

void AbiSwapchainSetHdr(BineVkSwapchainHandle swapchain, int32_t enable_hdr) {
    if (Swapchain* sc = Unwrap(swapchain)) {
        sc->SetHDR(enable_hdr != 0);
    }
}

// --- AccessTracker ------------------------------------------------------------------------------

int32_t AbiAccessTrackerCreate(BineVkAccessTrackerHandle* out_tracker) {
    if (out_tracker == nullptr) {
        return -1;
    }
    auto tracker = std::make_unique<AccessTracker>();
    *out_tracker = reinterpret_cast<BineVkAccessTrackerHandle>(tracker.release());
    return 0;
}

void AbiAccessTrackerDestroy(BineVkAccessTrackerHandle tracker) {
    delete Unwrap(tracker);
}

int32_t AbiAccessTrackerOverlaps(BineVkAccessTrackerHandle tracker, uint64_t resource,
                                 uint64_t first, uint64_t last, uint32_t kind) {
    const AccessTracker* t = Unwrap(tracker);
    if (t == nullptr) {
        return 0;
    }
    return t->Overlaps(resource, first, last, static_cast<AccessTracker::Kind>(kind)) ? 1 : 0;
}

void AbiAccessTrackerInsert(BineVkAccessTrackerHandle tracker, uint64_t resource, uint64_t first,
                            uint64_t last, uint32_t kind) {
    if (AccessTracker* t = Unwrap(tracker)) {
        t->Insert(resource, first, last, static_cast<AccessTracker::Kind>(kind));
    }
}

void AbiAccessTrackerClear(BineVkAccessTrackerHandle tracker) {
    if (AccessTracker* t = Unwrap(tracker)) {
        t->Clear();
    }
}

int32_t AbiAccessTrackerEmpty(BineVkAccessTrackerHandle tracker) {
    const AccessTracker* t = Unwrap(tracker);
    return (t == nullptr || t->Empty()) ? 1 : 0;
}

const BineGpuVulkanApi g_gpu_vulkan_api = [] {
    BineGpuVulkanApi api{};
    bine_gpu_vulkan_api_init(&api);

    api.nv_emulation_mode = AbiNvEmulationMode;
    api.nv_emulation_enabled = AbiNvEmulationEnabled;
    api.nv_emulation_barycentrics_kept = AbiNvEmulationBarycentricsKept;
    api.nv_emulation_extension_missing = AbiNvEmulationExtensionMissing;

    api.create_standalone_instance = AbiCreateStandaloneInstance;
    api.destroy_standalone_instance = AbiDestroyStandaloneInstance;
    api.create_window_surface = AbiCreateWindowSurface;
    api.create_debug_messenger = AbiCreateDebugMessenger;
    api.destroy_debug_messenger = AbiDestroyDebugMessenger;
    api.set_object_name = AbiSetObjectName;
    api.compile_spv = AbiCompileSpv;

    api.instance_create = AbiInstanceCreate;
    api.instance_wrap_external = AbiInstanceWrapExternal;
    api.instance_destroy = AbiInstanceDestroy;
    api.instance_get_caps = AbiInstanceGetCaps;
    api.instance_copy_vk_structs = AbiInstanceCopyVkStructs;
    api.instance_forced_wave_size = AbiInstanceForcedWaveSize;
    api.instance_forces_compute_wave64 = AbiInstanceForcesComputeWave64;
    api.instance_compute_subgroup_size = AbiInstanceComputeSubgroupSize;
    api.instance_required_subgroup_stages_str = AbiInstanceRequiredSubgroupStagesStr;
    api.instance_get_device_memory_usage = AbiInstanceGetDeviceMemoryUsage;
    api.instance_get_device_memory_budget_now = AbiInstanceGetDeviceMemoryBudgetNow;
    api.vma_device_usage = AbiVmaDeviceUsage;
    api.vma_device_budget = AbiVmaDeviceBudget;
    api.instance_is_format_supported = AbiInstanceIsFormatSupported;
    api.instance_get_supported_format = AbiInstanceGetSupportedFormat;
    api.instance_get_image_format_properties = AbiInstanceGetImageFormatProperties;
    api.instance_lock_async_compute = AbiInstanceLockAsyncCompute;
    api.instance_unlock_async_compute = AbiInstanceUnlockAsyncCompute;

    api.timeline_create = AbiTimelineCreate;
    api.timeline_destroy = AbiTimelineDestroy;
    api.timeline_get_shared_state = AbiTimelineGetSharedState;
    api.timeline_refresh = AbiTimelineRefresh;
    api.timeline_wait = AbiTimelineWait;

    api.command_pool_create = AbiCommandPoolCreate;
    api.command_pool_destroy = AbiCommandPoolDestroy;
    api.command_pool_commit = AbiCommandPoolCommit;
    api.secondary_command_pool_create = AbiSecondaryCommandPoolCreate;
    api.secondary_command_pool_destroy = AbiSecondaryCommandPoolDestroy;
    api.secondary_command_pool_commit = AbiSecondaryCommandPoolCommit;
    api.secondary_command_pool_release = AbiSecondaryCommandPoolRelease;

    api.descriptor_heap_create = AbiDescriptorHeapCreate;
    api.descriptor_heap_destroy = AbiDescriptorHeapDestroy;
    api.descriptor_heap_commit = AbiDescriptorHeapCommit;

    api.staging_pool_create = AbiStagingPoolCreate;
    api.staging_pool_destroy = AbiStagingPoolDestroy;
    api.staging_pool_request = AbiStagingPoolRequest;
    api.staging_pool_free_deferred = AbiStagingPoolFreeDeferred;
    api.staging_pool_tick_frame = AbiStagingPoolTickFrame;
    api.staging_pool_flush_slice = AbiStagingPoolFlushSlice;
    api.staging_pool_invalidate_slice = AbiStagingPoolInvalidateSlice;

    api.swapchain_create = AbiSwapchainCreate;
    api.swapchain_destroy = AbiSwapchainDestroy;
    api.swapchain_get_state = AbiSwapchainGetState;
    api.swapchain_acquire_next_image = AbiSwapchainAcquireNextImage;
    api.swapchain_present = AbiSwapchainPresent;
    api.swapchain_recreate = AbiSwapchainRecreate;
    api.swapchain_set_hdr = AbiSwapchainSetHdr;

    api.access_tracker_create = AbiAccessTrackerCreate;
    api.access_tracker_destroy = AbiAccessTrackerDestroy;
    api.access_tracker_overlaps = AbiAccessTrackerOverlaps;
    api.access_tracker_insert = AbiAccessTrackerInsert;
    api.access_tracker_clear = AbiAccessTrackerClear;
    api.access_tracker_empty = AbiAccessTrackerEmpty;

    return api;
}();

} // namespace

BINE_API_EXPORT const BineGpuVulkanApi* bine_gpu_vulkan_get_api(void) {
    return &g_gpu_vulkan_api;
}
