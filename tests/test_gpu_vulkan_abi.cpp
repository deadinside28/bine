// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Standalone unit test suite (`test_gpu_vulkan_abi`) verifying:
//   1. Strict `-std=c99` compilation & runtime ABI call (`bine_test_gpu_vulkan_abi_from_c99`)
//   2. POD layout, fixed offsets, and `struct_size` / `abi_version` validation
//   3. `NvEmulation` (`Off`, `Pascal`, `Turing`, barycentrics, `VK_AMD_*` filtering, env promotion)
//   4. `AccessTracker` (interval merging, 256 KiB chunk bucket promotion, wide spans, clear)
//   5. `Instance` config mapping (integrated callback, NVIDIA imitation alignments, wave overrides)
//   6. `Timeline` (`BineVkTimelineSharedState` inline atomics, `Refresh`, `Wait`, note callback)
//   7. `DescriptorHeap` (32-set batching, pool exhaustion, timeline-gated `vkResetDescriptorPool`)
//   8. `CommandPool`, `SecondaryCommandPool`, `StagingBufferPool`, and `CompileSPV`
// Runs deterministically without a PS4 game or physical GPU via an in-process mock Vulkan table.

#define BINE_GPU_VULKAN_ABI_INCLUDE_VULKAN 1
#include "bine/gpu_vulkan_abi.h"

#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

extern "C" int bine_test_gpu_vulkan_abi_from_c99(void);

namespace {

// --- Minimal in-process mock Vulkan dispatch table for headless deterministic unit tests --------

struct MockVkState {
    uint64_t next_handle = 0x1000u;
    uint64_t semaphore_counter = 0u;
    uint32_t semaphores_created = 0u;
    uint32_t semaphores_destroyed = 0u;
    uint32_t wait_calls = 0u;

    uint32_t cmd_pools_created = 0u;
    uint32_t cmd_pools_destroyed = 0u;
    uint32_t cmd_buffers_allocated = 0u;

    uint32_t desc_pools_created = 0u;
    uint32_t desc_pools_destroyed = 0u;
    uint32_t desc_pools_reset = 0u;
    uint32_t max_batches_per_pool = 1u;
    std::unordered_map<uint64_t, uint32_t> pool_batches_used;

    uint32_t shader_modules_created = 0u;
    std::size_t last_spv_bytes = 0u;
};

MockVkState g_mock{};

template <typename HandleT>
HandleT MakeMockHandle() {
    const uint64_t raw = g_mock.next_handle++;
    HandleT h{};
    std::memcpy(&h, &raw, sizeof(h));
    return h;
}

template <typename HandleT>
uint64_t HandleToU64(HandleT h) {
    uint64_t raw = 0;
    std::memcpy(&raw, &h, sizeof(h));
    return raw;
}

VKAPI_ATTR VkResult VKAPI_CALL MockCreateSemaphore(VkDevice, const VkSemaphoreCreateInfo* ci,
                                                   const VkAllocationCallbacks*,
                                                   VkSemaphore* out_sem) {
    assert(ci != nullptr && out_sem != nullptr);
    ++g_mock.semaphores_created;
    *out_sem = MakeMockHandle<VkSemaphore>();
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL MockDestroySemaphore(VkDevice, VkSemaphore sem,
                                                const VkAllocationCallbacks*) {
    if (sem != VK_NULL_HANDLE) {
        ++g_mock.semaphores_destroyed;
    }
}

VKAPI_ATTR VkResult VKAPI_CALL MockGetSemaphoreCounterValue(VkDevice, VkSemaphore,
                                                            uint64_t* value) {
    assert(value != nullptr);
    *value = g_mock.semaphore_counter;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL MockWaitSemaphores(VkDevice, const VkSemaphoreWaitInfo* wait_info,
                                                  uint64_t) {
    assert(wait_info != nullptr && wait_info->semaphoreCount == 1u);
    ++g_mock.wait_calls;
    if (g_mock.semaphore_counter < wait_info->pValues[0]) {
        g_mock.semaphore_counter = wait_info->pValues[0];
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL MockCreateCommandPool(VkDevice, const VkCommandPoolCreateInfo*,
                                                     const VkAllocationCallbacks*,
                                                     VkCommandPool* out_pool) {
    ++g_mock.cmd_pools_created;
    *out_pool = MakeMockHandle<VkCommandPool>();
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL MockDestroyCommandPool(VkDevice, VkCommandPool pool,
                                                  const VkAllocationCallbacks*) {
    if (pool != VK_NULL_HANDLE) {
        ++g_mock.cmd_pools_destroyed;
    }
}

VKAPI_ATTR VkResult VKAPI_CALL MockAllocateCommandBuffers(VkDevice,
                                                          const VkCommandBufferAllocateInfo* info,
                                                          VkCommandBuffer* out_bufs) {
    assert(info != nullptr && out_bufs != nullptr);
    for (uint32_t i = 0; i < info->commandBufferCount; ++i) {
        ++g_mock.cmd_buffers_allocated;
        out_bufs[i] = MakeMockHandle<VkCommandBuffer>();
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL MockCreateDescriptorPool(VkDevice,
                                                        const VkDescriptorPoolCreateInfo* ci,
                                                        const VkAllocationCallbacks*,
                                                        VkDescriptorPool* out_pool) {
    assert(ci != nullptr && out_pool != nullptr);
    assert((ci->flags & VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT) != 0);
    ++g_mock.desc_pools_created;
    *out_pool = MakeMockHandle<VkDescriptorPool>();
    g_mock.pool_batches_used[HandleToU64(*out_pool)] = 0u;
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL MockDestroyDescriptorPool(VkDevice, VkDescriptorPool pool,
                                                     const VkAllocationCallbacks*) {
    if (pool != VK_NULL_HANDLE) {
        ++g_mock.desc_pools_destroyed;
    }
}

VKAPI_ATTR VkResult VKAPI_CALL MockResetDescriptorPool(VkDevice, VkDescriptorPool pool,
                                                       VkDescriptorPoolResetFlags) {
    ++g_mock.desc_pools_reset;
    g_mock.pool_batches_used[HandleToU64(pool)] = 0u;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL MockAllocateDescriptorSets(VkDevice,
                                                          const VkDescriptorSetAllocateInfo* info,
                                                          VkDescriptorSet* out_sets) {
    assert(info != nullptr && out_sets != nullptr);
    uint32_t& used = g_mock.pool_batches_used[HandleToU64(info->descriptorPool)];
    if (used >= g_mock.max_batches_per_pool) {
        return VK_ERROR_OUT_OF_POOL_MEMORY;
    }
    ++used;
    for (uint32_t i = 0; i < info->descriptorSetCount; ++i) {
        out_sets[i] = MakeMockHandle<VkDescriptorSet>();
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL MockCreateShaderModule(VkDevice,
                                                      const VkShaderModuleCreateInfo* ci,
                                                      const VkAllocationCallbacks*,
                                                      VkShaderModule* out_mod) {
    assert(ci != nullptr && out_mod != nullptr);
    ++g_mock.shader_modules_created;
    g_mock.last_spv_bytes = ci->codeSize;
    *out_mod = MakeMockHandle<VkShaderModule>();
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL MockSetDebugUtilsObjectNameEXT(
    VkDevice, const VkDebugUtilsObjectNameInfoEXT*) {
    return VK_SUCCESS;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL MockGetDeviceProcAddr(VkDevice, const char* name) {
    if (name == nullptr) {
        return nullptr;
    }
    const std::string_view fn{name};
    if (fn == "vkGetDeviceProcAddr") {
        return reinterpret_cast<PFN_vkVoidFunction>(&MockGetDeviceProcAddr);
    }
    if (fn == "vkCreateSemaphore") {
        return reinterpret_cast<PFN_vkVoidFunction>(&MockCreateSemaphore);
    }
    if (fn == "vkDestroySemaphore") {
        return reinterpret_cast<PFN_vkVoidFunction>(&MockDestroySemaphore);
    }
    if (fn == "vkGetSemaphoreCounterValue" || fn == "vkGetSemaphoreCounterValueKHR") {
        return reinterpret_cast<PFN_vkVoidFunction>(&MockGetSemaphoreCounterValue);
    }
    if (fn == "vkWaitSemaphores" || fn == "vkWaitSemaphoresKHR") {
        return reinterpret_cast<PFN_vkVoidFunction>(&MockWaitSemaphores);
    }
    if (fn == "vkCreateCommandPool") {
        return reinterpret_cast<PFN_vkVoidFunction>(&MockCreateCommandPool);
    }
    if (fn == "vkDestroyCommandPool") {
        return reinterpret_cast<PFN_vkVoidFunction>(&MockDestroyCommandPool);
    }
    if (fn == "vkAllocateCommandBuffers") {
        return reinterpret_cast<PFN_vkVoidFunction>(&MockAllocateCommandBuffers);
    }
    if (fn == "vkCreateDescriptorPool") {
        return reinterpret_cast<PFN_vkVoidFunction>(&MockCreateDescriptorPool);
    }
    if (fn == "vkDestroyDescriptorPool") {
        return reinterpret_cast<PFN_vkVoidFunction>(&MockDestroyDescriptorPool);
    }
    if (fn == "vkResetDescriptorPool") {
        return reinterpret_cast<PFN_vkVoidFunction>(&MockResetDescriptorPool);
    }
    if (fn == "vkAllocateDescriptorSets") {
        return reinterpret_cast<PFN_vkVoidFunction>(&MockAllocateDescriptorSets);
    }
    if (fn == "vkCreateShaderModule") {
        return reinterpret_cast<PFN_vkVoidFunction>(&MockCreateShaderModule);
    }
    if (fn == "vkSetDebugUtilsObjectNameEXT") {
        return reinterpret_cast<PFN_vkVoidFunction>(&MockSetDebugUtilsObjectNameEXT);
    }
    return nullptr;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL MockGetInstanceProcAddr(VkInstance, const char* name) {
    if (name == nullptr) {
        return nullptr;
    }
    if (std::strcmp(name, "vkGetDeviceProcAddr") == 0) {
        return reinterpret_cast<PFN_vkVoidFunction>(&MockGetDeviceProcAddr);
    }
    return MockGetDeviceProcAddr(VK_NULL_HANDLE, name);
}

// --- Test suites --------------------------------------------------------------------------------

void TestPodVersioningAndC99() {
    assert(bine_test_gpu_vulkan_abi_from_c99() == 0);

    const BineGpuVulkanApi* api = bine_gpu_vulkan_get_api();
    assert(api != nullptr);
    assert(bine_gpu_vulkan_api_usable(api) == 1);

    // Bad abi_version must be rejected cleanly without crashing.
    BineVkExternalDeviceDesc bad_desc{};
    bine_vk_external_device_desc_init(&bad_desc);
    bad_desc.abi_version = 999u;
    BineVkInstanceHandle inst = nullptr;
    assert(api->instance_wrap_external(&bad_desc, nullptr, &inst, nullptr) != VK_SUCCESS);
    assert(inst == nullptr);
}

void TestNvEmulation() {
    const BineGpuVulkanApi* api = bine_gpu_vulkan_get_api();

    unsetenv("BB_EMULATE_NV_LIMITS");
    unsetenv("BB_IMITATE_NVIDIA");
    assert(api->nv_emulation_mode() == BINE_VK_NV_LIMITS_OFF);
    assert(api->nv_emulation_enabled() == 0);
    assert(api->nv_emulation_barycentrics_kept() == 0);

    setenv("BB_IMITATE_NVIDIA", "0", 1);
    setenv("BB_EMULATE_NV_LIMITS", "1", 1);
    assert(api->nv_emulation_mode() == BINE_VK_NV_LIMITS_PASCAL);
    assert(api->nv_emulation_enabled() == 1);
    assert(api->nv_emulation_barycentrics_kept() == 0);
    // Pascal emulation promotes BB_IMITATE_NVIDIA=1.
    assert(std::strcmp(std::getenv("BB_IMITATE_NVIDIA"), "1") == 0);

    setenv("BB_EMULATE_NV_LIMITS", "turing", 1);
    assert(api->nv_emulation_mode() == BINE_VK_NV_LIMITS_TURING);
    assert(api->nv_emulation_enabled() == 1);
    assert(api->nv_emulation_barycentrics_kept() == 1);

    // VK_AMD_* hidden except VK_AMD_device_coherent_memory.
    assert(api->nv_emulation_extension_missing("VK_AMD_buffer_marker") == 1);
    assert(api->nv_emulation_extension_missing("VK_AMD_gcn_shader") == 1);
    assert(api->nv_emulation_extension_missing("VK_AMD_device_coherent_memory") == 0);
    assert(api->nv_emulation_extension_missing("VK_KHR_push_descriptor") == 0);

    unsetenv("BB_EMULATE_NV_LIMITS");
    unsetenv("BB_IMITATE_NVIDIA");
}

void TestAccessTracker() {
    const BineGpuVulkanApi* api = bine_gpu_vulkan_get_api();
    BineVkAccessTrackerHandle tr = nullptr;
    assert(api->access_tracker_create(&tr) == 0 && tr != nullptr);
    assert(api->access_tracker_empty(tr) == 1);

    // Promote past SmallThreshold (32 disjoint ranges across distinct 256 KiB chunks) + wide span.
    for (uint64_t i = 0; i < 40; ++i) {
        const uint64_t base = (i << 18) + 64u;
        api->access_tracker_insert(tr, 42u, base, base + 127u, BINE_VK_ACCESS_WRITE);
    }
    assert(api->access_tracker_empty(tr) == 0);
    assert(api->access_tracker_overlaps(tr, 42u, (35ull << 18) + 100u, (35ull << 18) + 110u,
                                        BINE_VK_ACCESS_WRITE) == 1);
    assert(api->access_tracker_overlaps(tr, 42u, (35ull << 18) + 200u, (35ull << 18) + 250u,
                                        BINE_VK_ACCESS_WRITE) == 0);
    // Cross-chunk wide range spanning chunks 2..5.
    api->access_tracker_insert(tr, 42u, (2ull << 18) + 10u, (5ull << 18) + 20u,
                               BINE_VK_ACCESS_READ);
    assert(api->access_tracker_overlaps(tr, 42u, (4ull << 18), (4ull << 18) + 8u,
                                        BINE_VK_ACCESS_READ) == 1);
    assert(api->access_tracker_overlaps(tr, 99u, (4ull << 18), (4ull << 18) + 8u,
                                        BINE_VK_ACCESS_READ) == 0);

    api->access_tracker_clear(tr);
    assert(api->access_tracker_empty(tr) == 1);
    assert(api->access_tracker_overlaps(tr, 42u, (35ull << 18) + 100u, (35ull << 18) + 110u,
                                        BINE_VK_ACCESS_WRITE) == 0);
    api->access_tracker_destroy(tr);
}

void TestInstanceConfigTimelineDescriptorHeapAndPools() {
    const BineGpuVulkanApi* api = bine_gpu_vulkan_get_api();
    g_mock = MockVkState{};

    BineVkExternalDeviceDesc ext_desc{};
    bine_vk_external_device_desc_init(&ext_desc);
    ext_desc.instance = MakeMockHandle<VkInstance>();
    ext_desc.physical_device = MakeMockHandle<VkPhysicalDevice>();
    ext_desc.device = MakeMockHandle<VkDevice>();
    ext_desc.graphics_queue = MakeMockHandle<VkQueue>();
    ext_desc.get_instance_proc_addr = &MockGetInstanceProcAddr;
    ext_desc.get_device_proc_addr = &MockGetDeviceProcAddr;
    ext_desc.graphics_queue_family = 2u;
    ext_desc.subgroup_size = 64u;
    ext_desc.non_coherent_atom_size = 128u;

    int integrated_notified = -1;
    BineVkInstanceConfig cfg{};
    bine_vk_instance_config_init(&cfg);
    cfg.app_name = "BineUnitTestGPU";
    cfg.nv_limits_mode = BINE_VK_NV_LIMITS_TURING;
    cfg.imitate_nvidia = BINE_VK_TRISTATE_ON;
    cfg.unified_memory_override = BINE_VK_TRISTATE_ON;
    cfg.vram_limit_bytes = 2048ull << 20;
    cfg.wave_override_spec = "cs=32,fs=64";
    cfg.compute_wave64_hashes = "0xdeadbeef,cafebabe";
    cfg.user_data = &integrated_notified;
    cfg.on_device_integrated = [](void* ud, int32_t is_int) {
        *static_cast<int*>(ud) = is_int;
    };

    BineVkInstanceHandle inst = nullptr;
    BineVkDeviceCaps caps{};
    assert(api->instance_wrap_external(&ext_desc, &cfg, &inst, &caps) == VK_SUCCESS);
    assert(inst != nullptr);
    assert(integrated_notified == 1);
    assert((caps.core_feature_flags & BINE_VK_FEAT_IS_INTEGRATED) != 0);
    assert((caps.core_feature_flags & BINE_VK_FEAT_EMULATES_NV_LIMITS) != 0);
    assert(caps.vendor_id == 0x10DEu);
    assert(caps.subgroup_size == 32u);
    assert(caps.native_subgroup_size == 64u);
    assert(caps.min_storage_buffer_offset_alignment >= 16u);
    assert(caps.min_uniform_buffer_offset_alignment >= 64u);
    assert(caps.non_coherent_atom_size == 128u);
    assert(caps.total_memory_budget == (2048ull << 20));
    assert(caps.graphics_family == 2u);

    // Wave overrides & per-program compute wave64 override.
    assert(api->instance_forced_wave_size(inst, VK_SHADER_STAGE_COMPUTE_BIT) == 32u);
    assert(api->instance_forced_wave_size(inst, VK_SHADER_STAGE_FRAGMENT_BIT) == 64u);
    assert(api->instance_forces_compute_wave64(inst, 0xdeadbeefull) == 1);
    assert(api->instance_forces_compute_wave64(inst, 0x12345678ull) == 0);
    assert(api->instance_compute_subgroup_size(inst, 0xdeadbeefull) == 64u);
    assert(api->instance_compute_subgroup_size(inst, 0x12345678ull) == 32u);

    char stages_buf[128]{};
    assert(api->instance_required_subgroup_stages_str(inst, stages_buf, sizeof(stages_buf)) > 0u);
    assert(std::strstr(stages_buf, "compute") != nullptr);

    // CompileSPV via C99 ABI.
    const uint32_t dummy_spv[5] = {0x07230203u, 0x00010600u, 0u, 1u, 0u};
    VkShaderModule mod = VK_NULL_HANDLE;
    assert(api->compile_spv(caps.device, dummy_spv, 5u, &mod) == VK_SUCCESS);
    assert(mod != VK_NULL_HANDLE && g_mock.shader_modules_created == 1u &&
           g_mock.last_spv_bytes == 20u);

    // Timeline semaphore + shared 64-byte atomic state.
    VkSemaphore noted_sem = VK_NULL_HANDLE;
    BineVkTimelineConfig tl_cfg{};
    bine_vk_timeline_config_init(&tl_cfg);
    tl_cfg.poll_interval_us = 0; // disable TSC throttle for deterministic unit test refreshes
    tl_cfg.watchdog_enabled = BINE_VK_TRISTATE_OFF;
    tl_cfg.user_data = &noted_sem;
    tl_cfg.on_note_timeline = [](void* ud, BineGpuVkSemaphore sem) {
        *static_cast<VkSemaphore*>(ud) = sem;
    };

    BineVkTimelineHandle timeline = nullptr;
    BineVkTimelineSharedState* tl_state = nullptr;
    assert(api->timeline_create(inst, &tl_cfg, &timeline, &tl_state) == VK_SUCCESS);
    assert(timeline != nullptr && tl_state != nullptr);
    assert(reinterpret_cast<std::uintptr_t>(tl_state) % 64u == 0u);
    assert(noted_sem != VK_NULL_HANDLE && tl_state->semaphore == noted_sem);
    assert(tl_state->current_tick == 1u && tl_state->gpu_tick == 0u);

    // Inline atomic tick advance (matching bine-ps4 hot path).
    const uint64_t t1 =
        std::atomic_ref<uint64_t>(tl_state->current_tick).fetch_add(1u, std::memory_order_release);
    assert(t1 == 1u && tl_state->current_tick == 2u);
    g_mock.semaphore_counter = 1u;
    api->timeline_refresh(timeline);
    assert(std::atomic_ref<const uint64_t>(tl_state->gpu_tick).load(std::memory_order_acquire) ==
           1u);

    // Wait(5) advances mock GPU counter to 5.
    (void)std::atomic_ref<uint64_t>(tl_state->current_tick).fetch_add(4u, std::memory_order_release);
    api->timeline_wait(timeline, 5u);
    assert(tl_state->gpu_tick >= 5u && g_mock.wait_calls == 1u);

    // DescriptorHeap: 1 batch (32 sets) per pool -> exhaustion -> retire -> recycle after tick.
    const BineVkDescriptorPoolSize pool_sizes[1] = {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 128u}};
    BineVkDescriptorHeapHandle heap = nullptr;
    assert(api->descriptor_heap_create(inst, timeline, pool_sizes, 1u, 32u, &heap) == VK_SUCCESS);
    assert(heap != nullptr && g_mock.desc_pools_created == 1u);

    const VkDescriptorSetLayout layout_a = MakeMockHandle<VkDescriptorSetLayout>();
    // Current tick is 6, GPU tick is 5 (not yet >= 6). Exhaust first batch of 32 sets:
    for (int i = 0; i < 32; ++i) {
        assert(api->descriptor_heap_commit(heap, layout_a) != VK_NULL_HANDLE);
    }
    assert(g_mock.desc_pools_created == 1u);
    // 33rd commit retires pool #1 at tick 6 (still busy since gpu_tick == 5) and allocates pool #2:
    assert(api->descriptor_heap_commit(heap, layout_a) != VK_NULL_HANDLE);
    assert(g_mock.desc_pools_created == 2u && g_mock.desc_pools_reset == 0u);

    // Advance GPU counter past tick 6 so pool #1 becomes recyclable!
    g_mock.semaphore_counter = 6u;
    api->timeline_refresh(timeline);
    for (int i = 0; i < 31; ++i) {
        assert(api->descriptor_heap_commit(heap, layout_a) != VK_NULL_HANDLE);
    }
    // Exhausting pool #2 now recycles retired pool #1 via vkResetDescriptorPool instead of pool #3!
    assert(api->descriptor_heap_commit(heap, layout_a) != VK_NULL_HANDLE);
    assert(g_mock.desc_pools_created == 2u && g_mock.desc_pools_reset == 1u);

    // CommandPool & SecondaryCommandPool.
    BineVkCommandPoolHandle cmd_pool = nullptr;
    assert(api->command_pool_create(inst, timeline, &cmd_pool) == VK_SUCCESS);
    VkCommandBuffer cb0 = api->command_pool_commit(cmd_pool);
    assert(cb0 != nullptr && g_mock.cmd_buffers_allocated == 4u);

    BineVkSecondaryCommandPoolHandle sec_pool = nullptr;
    assert(api->secondary_command_pool_create(inst, timeline, &sec_pool) == VK_SUCCESS);
    VkCommandBuffer scb0 = api->secondary_command_pool_commit(sec_pool);
    assert(scb0 != nullptr);
    api->secondary_command_pool_release(sec_pool, scb0);
    // Released secondary buffer is reused even without advancing GPU tick:
    g_mock.cmd_buffers_allocated = 0u;
    for (int i = 0; i < 4; ++i) {
        assert(api->secondary_command_pool_commit(sec_pool) != nullptr);
    }
    assert(g_mock.cmd_buffers_allocated == 0u);

    // StagingBufferPool with custom buffer callbacks (verifying lcm(256, 128) == 256 alignment,
    // atom rounding to 128, deferred Whole hold/release, and frame TTL trimming).
    struct FakeBuf {
        std::vector<uint8_t> bytes;
        VkBuffer handle;
    };
    struct FakeBufCtx {
        uint32_t live = 0;
    } buf_ctx{};

    BineVkStagingBufferOps buf_ops{};
    bine_vk_staging_buffer_ops_init(&buf_ops);
    buf_ops.user_data = &buf_ctx;
    buf_ops.alloc = [](void* ud, uint64_t sz, uint32_t, const char*, void** out_ub,
                       BineGpuVkBuffer* out_vb, uint8_t** out_map,
                       uint64_t* out_cap) -> int32_t {
        auto* ctx = static_cast<FakeBufCtx*>(ud);
        auto* fb = new FakeBuf{};
        fb->bytes.resize(static_cast<std::size_t>(sz), 0xABu);
        fb->handle = MakeMockHandle<VkBuffer>();
        ++ctx->live;
        *out_ub = fb;
        *out_vb = fb->handle;
        *out_map = fb->bytes.data();
        *out_cap = sz;
        return 0;
    };
    buf_ops.free_buf = [](void* ud, void* ub) {
        auto* ctx = static_cast<FakeBufCtx*>(ud);
        delete static_cast<FakeBuf*>(ub);
        --ctx->live;
    };

    BineVkStagingPoolConfig stg_cfg{};
    bine_vk_staging_pool_config_init(&stg_cfg);
    stg_cfg.initial_upload_segments = 1u;
    stg_cfg.keep_upload_bytes = 16ull << 20;
    stg_cfg.vram_idle_ttl_ms = 0;
    stg_cfg.timeline = timeline;
    stg_cfg.buffer_ops = &buf_ops;

    BineVkStagingPoolHandle stg_pool = nullptr;
    assert(api->staging_pool_create(inst, &stg_cfg, &stg_pool) == VK_SUCCESS);
    assert(buf_ctx.live == 1u);

    BineVkStagingSlice s1{}, s2{}, s_def{};
    assert(api->staging_pool_request(stg_pool, 100u, BINE_VK_MEMORY_HOST_UNCACHED, 64u, 0, &s1) ==
           0);
    // Size rounded up to nonCoherentAtomSize (128); next offset aligned to max(64, 256) = 256.
    assert(s1.offset == 0u && s1.size == 128u && s1.mapped != nullptr);
    assert(api->staging_pool_request(stg_pool, 50u, BINE_VK_MEMORY_HOST_UNCACHED, 512u, 0, &s2) ==
           0);
    assert(s2.offset == 512u && s2.size == 128u);

    // Deferred allocation uses Whole buffer and holds it until FreeDeferred.
    assert(api->staging_pool_request(stg_pool, 4096u, BINE_VK_MEMORY_HOST_CACHED, 0u, 1, &s_def) ==
           0);
    assert(buf_ctx.live == 2u);
    api->staging_pool_free_deferred(stg_pool, &s_def);

    api->staging_pool_destroy(stg_pool);
    assert(buf_ctx.live == 0u);

    api->secondary_command_pool_destroy(sec_pool);
    api->command_pool_destroy(cmd_pool);
    api->descriptor_heap_destroy(heap);
    api->timeline_destroy(timeline);
    api->instance_destroy(inst);
}

} // namespace

int main() {
    TestPodVersioningAndC99();
    TestNvEmulation();
    TestAccessTracker();
    TestInstanceConfigTimelineDescriptorHeapAndPools();
    std::printf("test_gpu_vulkan_abi: ALL TESTS PASSED\n");
    return 0;
}
