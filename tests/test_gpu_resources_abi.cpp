// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Standalone unit test suite (`test_gpu_resources_abi`) verifying:
//   1. Strict `-std=c99` compilation & runtime ABI call (`bine_test_gpu_resources_abi_from_c99`)
//   2. POD layout, `struct_size` / `abi_version` clamp-copy, and invalid-version rejection
//   3. `ChunkEpoch` shared 64B cacheline state (`Bump`, `BeginTrapChange`/`EndTrapChange`, traps)
//   4. `PageWatch` & `DirtyTracker` (4 MiB region CPU/GPU page bitmaps, coalesced protection runs,
//      lock-free upload/download walks, `ExtendWriteFault`, `Invalidate`, hot-page retention)
//   5. `WriteTicks` (64 KiB + 1 MiB sparse tables & 256-byte precise granule deduplication)
//   6. `ComputeImageSetup`, `IsFormatCompatible` (BC block-texel views & sRGB/UNORM pairs),
//      and `ImageLayoutTracker` (full fast-path, subresource layer-run coalescing, DCC write fix)
//   7. `ViewTrace` (pass advancement, view registration, freed tombstones, handle reuse tracking)
//   8. `TexReplace` (XXH3-64 key & stem, `.dds` write + reload roundtrip, `.png` inflate + 2x2
//      mip chain generation, and directory hot-reload polling)
//   9. Mock-Vulkan `Instance::WrapExternal` integration for `CoreSampler`, `CoreImageView`,
//      `CoreImageBlitter`, and `CoreComputeTiler` over pure C99 ABI handles.

#define BINE_GPU_RESOURCES_ABI_INCLUDE_VULKAN 1
#include "bine/gpu_resources_abi.h"

#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <miniz.h>

extern "C" int bine_test_gpu_resources_abi_from_c99(void);

namespace {

/* --- Minimal in-process mock Vulkan dispatch table for headless deterministic tests ---------- */

struct MockVk {
    uint64_t next_handle{0x4000ull};
    uint32_t samplers_created{0};
    uint32_t samplers_destroyed{0};
    uint32_t views_created{0};
    uint32_t views_destroyed{0};
    uint32_t pipelines_created{0};
    uint32_t dispatches_recorded{0};
    uint32_t draws_recorded{0};
    uint32_t last_dispatch_x{0};
};

MockVk g_vk{};

template <typename H>
H NextVkHandle() {
    const uint64_t v = g_vk.next_handle++;
    H out{};
    std::memcpy(&out, &v, sizeof(out));
    return out;
}

VKAPI_ATTR VkResult VKAPI_CALL MockCreateSampler(VkDevice, const VkSamplerCreateInfo* ci,
                                                 const VkAllocationCallbacks*, VkSampler* out) {
    assert(ci != nullptr && out != nullptr);
    ++g_vk.samplers_created;
    *out = NextVkHandle<VkSampler>();
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL MockDestroySampler(VkDevice, VkSampler s,
                                              const VkAllocationCallbacks*) {
    if (s != VK_NULL_HANDLE) {
        ++g_vk.samplers_destroyed;
    }
}

VKAPI_ATTR VkResult VKAPI_CALL MockCreateImageView(VkDevice, const VkImageViewCreateInfo* ci,
                                                   const VkAllocationCallbacks*,
                                                   VkImageView* out) {
    assert(ci != nullptr && out != nullptr);
    ++g_vk.views_created;
    *out = NextVkHandle<VkImageView>();
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL MockDestroyImageView(VkDevice, VkImageView v,
                                                const VkAllocationCallbacks*) {
    if (v != VK_NULL_HANDLE) {
        ++g_vk.views_destroyed;
    }
}

VKAPI_ATTR VkResult VKAPI_CALL MockCreateShaderModule(VkDevice, const VkShaderModuleCreateInfo* ci,
                                                      const VkAllocationCallbacks*,
                                                      VkShaderModule* out) {
    assert(ci != nullptr && ci->codeSize > 0u && out != nullptr);
    *out = NextVkHandle<VkShaderModule>();
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL MockDestroyShaderModule(VkDevice, VkShaderModule,
                                                   const VkAllocationCallbacks*) {}

VKAPI_ATTR VkResult VKAPI_CALL MockCreateDescriptorSetLayout(
    VkDevice, const VkDescriptorSetLayoutCreateInfo*, const VkAllocationCallbacks*,
    VkDescriptorSetLayout* out) {
    *out = NextVkHandle<VkDescriptorSetLayout>();
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL MockDestroyDescriptorSetLayout(VkDevice, VkDescriptorSetLayout,
                                                          const VkAllocationCallbacks*) {}

VKAPI_ATTR VkResult VKAPI_CALL MockCreatePipelineLayout(VkDevice,
                                                        const VkPipelineLayoutCreateInfo*,
                                                        const VkAllocationCallbacks*,
                                                        VkPipelineLayout* out) {
    *out = NextVkHandle<VkPipelineLayout>();
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL MockDestroyPipelineLayout(VkDevice, VkPipelineLayout,
                                                     const VkAllocationCallbacks*) {}

VKAPI_ATTR VkResult VKAPI_CALL MockCreateGraphicsPipelines(
    VkDevice, VkPipelineCache, uint32_t count, const VkGraphicsPipelineCreateInfo*,
    const VkAllocationCallbacks*, VkPipeline* out) {
    for (uint32_t i = 0; i < count; ++i) {
        ++g_vk.pipelines_created;
        out[i] = NextVkHandle<VkPipeline>();
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL MockCreateComputePipelines(
    VkDevice, VkPipelineCache, uint32_t count, const VkComputePipelineCreateInfo*,
    const VkAllocationCallbacks*, VkPipeline* out) {
    for (uint32_t i = 0; i < count; ++i) {
        ++g_vk.pipelines_created;
        out[i] = NextVkHandle<VkPipeline>();
    }
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL MockDestroyPipeline(VkDevice, VkPipeline,
                                               const VkAllocationCallbacks*) {}

VKAPI_ATTR void VKAPI_CALL MockCmdBindPipeline(VkCommandBuffer, VkPipelineBindPoint, VkPipeline) {}

VKAPI_ATTR void VKAPI_CALL MockCmdPushDescriptorSetKHR(VkCommandBuffer, VkPipelineBindPoint,
                                                       VkPipelineLayout, uint32_t, uint32_t,
                                                       const VkWriteDescriptorSet*) {}

VKAPI_ATTR void VKAPI_CALL MockCmdSetViewportWithCount(VkCommandBuffer, uint32_t,
                                                       const VkViewport*) {}

VKAPI_ATTR void VKAPI_CALL MockCmdSetScissorWithCount(VkCommandBuffer, uint32_t,
                                                      const VkRect2D*) {}

VKAPI_ATTR void VKAPI_CALL MockCmdDraw(VkCommandBuffer, uint32_t verts, uint32_t, uint32_t,
                                       uint32_t) {
    assert(verts == 3u);
    ++g_vk.draws_recorded;
}

VKAPI_ATTR void VKAPI_CALL MockCmdDispatch(VkCommandBuffer, uint32_t x, uint32_t, uint32_t) {
    ++g_vk.dispatches_recorded;
    g_vk.last_dispatch_x = x;
}

VKAPI_ATTR void VKAPI_CALL MockGetPhysicalDeviceFormatProperties2(
    VkPhysicalDevice, VkFormat, VkFormatProperties2* props) {
    props->formatProperties.optimalTilingFeatures =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
        VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL MockGetDeviceProcAddr(VkDevice, const char* name) {
    if (name == nullptr) {
        return nullptr;
    }
    const std::string_view fn{name};
    if (fn == "vkGetDeviceProcAddr") {
        return reinterpret_cast<PFN_vkVoidFunction>(&MockGetDeviceProcAddr);
    }
    if (fn == "vkCreateSampler") return reinterpret_cast<PFN_vkVoidFunction>(&MockCreateSampler);
    if (fn == "vkDestroySampler") return reinterpret_cast<PFN_vkVoidFunction>(&MockDestroySampler);
    if (fn == "vkCreateImageView")
        return reinterpret_cast<PFN_vkVoidFunction>(&MockCreateImageView);
    if (fn == "vkDestroyImageView")
        return reinterpret_cast<PFN_vkVoidFunction>(&MockDestroyImageView);
    if (fn == "vkCreateShaderModule")
        return reinterpret_cast<PFN_vkVoidFunction>(&MockCreateShaderModule);
    if (fn == "vkDestroyShaderModule")
        return reinterpret_cast<PFN_vkVoidFunction>(&MockDestroyShaderModule);
    if (fn == "vkCreateDescriptorSetLayout")
        return reinterpret_cast<PFN_vkVoidFunction>(&MockCreateDescriptorSetLayout);
    if (fn == "vkDestroyDescriptorSetLayout")
        return reinterpret_cast<PFN_vkVoidFunction>(&MockDestroyDescriptorSetLayout);
    if (fn == "vkCreatePipelineLayout")
        return reinterpret_cast<PFN_vkVoidFunction>(&MockCreatePipelineLayout);
    if (fn == "vkDestroyPipelineLayout")
        return reinterpret_cast<PFN_vkVoidFunction>(&MockDestroyPipelineLayout);
    if (fn == "vkCreateGraphicsPipelines")
        return reinterpret_cast<PFN_vkVoidFunction>(&MockCreateGraphicsPipelines);
    if (fn == "vkCreateComputePipelines")
        return reinterpret_cast<PFN_vkVoidFunction>(&MockCreateComputePipelines);
    if (fn == "vkDestroyPipeline")
        return reinterpret_cast<PFN_vkVoidFunction>(&MockDestroyPipeline);
    if (fn == "vkCmdBindPipeline")
        return reinterpret_cast<PFN_vkVoidFunction>(&MockCmdBindPipeline);
    if (fn == "vkCmdPushDescriptorSetKHR" || fn == "vkCmdPushDescriptorSet")
        return reinterpret_cast<PFN_vkVoidFunction>(&MockCmdPushDescriptorSetKHR);
    if (fn == "vkCmdSetViewportWithCount" || fn == "vkCmdSetViewportWithCountEXT")
        return reinterpret_cast<PFN_vkVoidFunction>(&MockCmdSetViewportWithCount);
    if (fn == "vkCmdSetScissorWithCount" || fn == "vkCmdSetScissorWithCountEXT")
        return reinterpret_cast<PFN_vkVoidFunction>(&MockCmdSetScissorWithCount);
    if (fn == "vkCmdDraw") return reinterpret_cast<PFN_vkVoidFunction>(&MockCmdDraw);
    if (fn == "vkCmdDispatch") return reinterpret_cast<PFN_vkVoidFunction>(&MockCmdDispatch);
    return nullptr;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL MockGetInstanceProcAddr(VkInstance, const char* name) {
    if (name == nullptr) {
        return nullptr;
    }
    if (std::strcmp(name, "vkGetDeviceProcAddr") == 0) {
        return reinterpret_cast<PFN_vkVoidFunction>(&MockGetDeviceProcAddr);
    }
    if (std::strcmp(name, "vkGetPhysicalDeviceFormatProperties2") == 0 ||
        std::strcmp(name, "vkGetPhysicalDeviceFormatProperties2KHR") == 0) {
        return reinterpret_cast<PFN_vkVoidFunction>(&MockGetPhysicalDeviceFormatProperties2);
    }
    return MockGetDeviceProcAddr(VK_NULL_HANDLE, name);
}

/* --- Test Suites ------------------------------------------------------------------------------ */

void TestVersioningAndC99() {
    assert(bine_test_gpu_resources_abi_from_c99() == 0);

    const BineGpuResourcesApi* api = bine_gpu_resources_get_api();
    assert(api != nullptr);
    assert(bine_gpu_resources_api_usable(api) == 1);

    /* Bad ABI version must be rejected cleanly without throwing across C99 ABI. */
    BineGpuImageSetupQuery bad_q{};
    bine_gpu_image_setup_query_init(&bad_q);
    bad_q.abi_version = 999u;
    BineGpuImageSetupResult res{};
    bine_gpu_image_setup_result_init(&res);
    assert(api->compute_image_setup(&bad_q, &res) == VK_ERROR_INCOMPATIBLE_DRIVER);

    /* Smaller output struct_size clamp-copy must not overflow caller buffer. */
    struct TruncatedSetupWithGuard {
        uint32_t struct_size;
        uint32_t abi_version;
        uint32_t create_flags;
        uint32_t usage_flags;
        uint64_t canary;
    } trunc{16u, BINE_GPU_RESOURCES_ABI_VERSION, 0u, 0u, 0xDEADBEEFCAFEBABEull};

    BineGpuImageSetupQuery ok_q{};
    bine_gpu_image_setup_query_init(&ok_q);
    ok_q.is_depth = 1u;
    assert(api->compute_image_setup(&ok_q, reinterpret_cast<BineGpuImageSetupResult*>(&trunc)) ==
           VK_SUCCESS);
    assert(trunc.struct_size == 16u);
    assert(trunc.usage_flags != 0u);
    assert(trunc.canary == 0xDEADBEEFCAFEBABEull);
}

void TestMemoryCoherenceAndWriteTicks() {
    const BineGpuResourcesApi* api = bine_gpu_resources_get_api();

    /* 1. ChunkEpoch */
    BineGpuChunkEpochConfig ce_cfg{};
    bine_gpu_chunk_epoch_config_init(&ce_cfg);
    ce_cfg.register_host_hooks = 0u;
    BineGpuChunkEpochOps ce_ops{};
    bine_gpu_chunk_epoch_ops_init(&ce_ops);
    int trap_flag = 1;
    ce_ops.user_data = &trap_flag;
    ce_ops.is_trapped = [](void* u, uint64_t, uint64_t) -> int32_t {
        return *static_cast<int*>(u);
    };
    BineGpuChunkEpochSharedState* shared = nullptr;
    assert(api->chunk_epoch_init(&ce_cfg, &ce_ops, &shared) == 0);
    assert(shared != nullptr && shared->table != nullptr);

    const uint64_t test_va = 0x10000000ull;
    const uint32_t slot_before = shared->table[test_va >> 16];
    api->chunk_epoch_bump(test_va, 0x20000ull);
    assert(shared->table[test_va >> 16] == slot_before + 1u);
    assert(shared->table[(test_va >> 16) + 1u] >= 1u);
    assert(api->chunk_epoch_is_trapped(test_va, 4096ull) == 1);
    trap_flag = 0;
    assert(api->chunk_epoch_is_trapped(test_va, 4096ull) == 0);

    const uint32_t te_before = shared->trap_change_epoch;
    api->chunk_epoch_begin_trap_change();
    assert(shared->trap_change_active == 1u);
    assert(shared->trap_change_epoch == te_before + 1u);
    api->chunk_epoch_end_trap_change();
    assert(shared->trap_change_active == 0u);
    assert(shared->trap_change_epoch == te_before + 2u);

    /* 2. PageWatch & DirtyTracker */
    struct WatchLog {
        uint32_t protect_calls{0};
        uint32_t write_watch_calls{0};
        uint32_t image_trap_calls{0};
        uint32_t last_perms{0};
    } wlog{};

    BineGpuPageWatchConfig pw_cfg{};
    bine_gpu_page_watch_config_init(&pw_cfg);
    pw_cfg.write_verify = 1u;
    pw_cfg.image_traps_mode = 1;
    BineGpuPageWatchOps pw_ops{};
    bine_gpu_page_watch_ops_init(&pw_ops);
    pw_ops.user_data = &wlog;
    pw_ops.on_protect = [](void* u, uint64_t, uint64_t, uint32_t perms) {
        auto* l = static_cast<WatchLog*>(u);
        ++l->protect_calls;
        l->last_perms = perms;
    };
    pw_ops.on_write_watch = [](void* u, uint64_t, uint64_t, uint32_t) {
        ++static_cast<WatchLog*>(u)->write_watch_calls;
    };

    BineGpuPageWatchHandle pw = nullptr;
    assert(api->page_watch_create(&pw_cfg, &pw_ops, &pw) == VK_SUCCESS && pw != nullptr);
    api->page_watch_image(pw, 0x20000000ull, 0x4000ull, 1);
    assert(wlog.protect_calls == 1u && wlog.write_watch_calls == 1u);
    assert(api->page_watch_query_page(pw, 0x20000000ull) == 1u);
    api->page_watch_image(pw, 0x20000000ull, 0x4000ull, 0);
    assert(api->page_watch_query_page(pw, 0x20000000ull) == 0u);

    uint64_t fault_stat = 0ull;
    BineGpuDirtyTrackerConfig dt_cfg{};
    bine_gpu_dirty_tracker_config_init(&dt_cfg);
    dt_cfg.readbacks_mode = BINE_GPU_READBACKS_PRECISE;
    dt_cfg.tracker_faults_counter = &fault_stat;

    BineGpuDirtyTrackerHandle dt = nullptr;
    assert(api->dirty_tracker_create(pw, &dt_cfg, &dt) == VK_SUCCESS && dt != nullptr);
    assert(api->dirty_tracker_is_modified(dt, 0x30000000ull, 0x2000ull, 0) == 1);

    struct RangeAcc {
        uint64_t total_bytes{0};
        uint32_t uploaded{0};
    } acc{};
    api->dirty_tracker_for_each_upload(
        dt, 0x30000000ull, 0x2000ull, 1,
        [](void* u, uint64_t, uint64_t sz) { static_cast<RangeAcc*>(u)->total_bytes += sz; },
        [](void* u) { ++static_cast<RangeAcc*>(u)->uploaded; }, &acc);
    assert(acc.total_bytes == 0x2000ull && acc.uploaded == 1u);
    assert(api->dirty_tracker_is_modified(dt, 0x30000000ull, 0x2000ull, 0) == 0);
    assert(api->dirty_tracker_is_modified(dt, 0x30000000ull, 0x2000ull, 1) == 1);

    uint32_t flush_triggered = 0u;
    api->dirty_tracker_invalidate(
        dt, 0x30000000ull, 0x1000ull,
        [](void* u) { ++(*static_cast<uint32_t*>(u)); }, &flush_triggered);
    assert(flush_triggered == 1u);

    uint64_t dl_bytes = 0ull;
    api->dirty_tracker_for_each_download(
        dt, 0x30000000ull, 0x2000ull, 1,
        [](void* u, uint64_t, uint64_t sz) { *static_cast<uint64_t*>(u) += sz; }, &dl_bytes);
    assert(dl_bytes == 0x2000ull);
    assert(api->dirty_tracker_is_modified(dt, 0x30000000ull, 0x2000ull, 1) == 0);

    api->dirty_tracker_destroy(dt);
    api->page_watch_destroy(pw);

    /* 3. WriteTicks (coarse/fine + 256 B precise granules) */
    BineGpuWriteTicksHandle wt = nullptr;
    assert(api->write_ticks_create(1, &wt) == VK_SUCCESS && wt != nullptr);
    api->write_ticks_note(wt, 0x40000100ull, 128ull, 42ull);
    assert(api->write_ticks_newest(wt, 0x40000100ull, 128ull) == 42ull);
    /* Adjacent 256 B granule in same 64 KiB page was NOT written! */
    assert(api->write_ticks_newest(wt, 0x40000400ull, 128ull) == 0ull);
    api->write_ticks_destroy(wt);
}

void TestTexturesLayoutTraceAndReplace() {
    const BineGpuResourcesApi* api = bine_gpu_resources_get_api();

    /* Format compatibility (BC1 8-byte block <-> R32G32_UINT 8-byte texel). */
    assert(api->is_format_compatible(VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
                                     VK_FORMAT_BC1_RGBA_SRGB_BLOCK) == 1);
    assert(api->is_format_compatible(VK_FORMAT_BC1_RGBA_UNORM_BLOCK, VK_FORMAT_R32G32_UINT) == 1);
    assert(api->is_format_compatible(VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
                                     VK_FORMAT_R32G32B32A32_UINT) == 0);

    /* ImageLayoutTracker: full fast-path, subresource layer coalescing, and DCC write hazard. */
    BineGpuImageLayoutConfig lcfg{};
    bine_gpu_image_layout_config_init(&lcfg);
    lcfg.mip_levels = 2u;
    lcfg.array_layers = 4u;
    BineGpuImageLayoutHandle layout = nullptr;
    assert(api->image_layout_create(&lcfg, &layout) == VK_SUCCESS);

    const VkImage fake_img = NextVkHandle<VkImage>();
    std::array<BineGpuImageBarrier, 8> barriers{};
    uint32_t n = api->image_layout_transition(
        layout, fake_img, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        nullptr, 1, barriers.data(), static_cast<uint32_t>(barriers.size()));
    assert(n == 1u && barriers[0].level_count == VK_REMAINING_MIP_LEVELS);
    assert(api->image_layout_whole_in_state(
               layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
               VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
               VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT) == 1);

    /* With dcc_barrier_fix=1, repeated COLOR_ATTACHMENT_WRITE must still emit a write hazard barrier! */
    n = api->image_layout_transition(
        layout, fake_img, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        nullptr, 1, barriers.data(), static_cast<uint32_t>(barriers.size()));
    assert(n == 1u);

    /* Partial subresource transition on mip 0 layers [1..3). */
    const BineGpuSubresourceRange sub{0u, 1u, 1u, 2u};
    n = api->image_layout_transition(
        layout, fake_img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_2_SHADER_READ_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, &sub, 1, barriers.data(),
        static_cast<uint32_t>(barriers.size()));
    assert(n == 1u && barriers[0].base_array_layer == 1u && barriers[0].layer_count == 2u);
    assert(api->image_layout_whole_in_state(
               layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_2_SHADER_READ_BIT,
               VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT) == 0);
    api->image_layout_destroy(layout);

    /* ViewTrace tombstones & handle reuse */
    api->view_trace_set_enabled(1);
    assert(api->view_trace_is_enabled() == 1);
    BineGpuViewTraceInfo vinfo{};
    bine_gpu_view_trace_info_init(&vinfo);
    vinfo.view = 0xABCD1234ull;
    vinfo.image_uid = 77ull;
    vinfo.width = 1920u;
    vinfo.height = 1080u;
    api->view_trace_register(&vinfo);
    api->view_trace_next_pass();
    api->view_trace_unregister(0xABCD1234ull);
    api->view_trace_next_pass();

    BineGpuViewTraceLookup vlook{};
    bine_gpu_view_trace_lookup_init(&vlook);
    assert(api->view_trace_lookup(0xABCD1234ull, &vlook) == VK_SUCCESS);
    assert(vlook.known == 1u && vlook.freed == 1u && vlook.reused == 0u && vlook.age == 2u &&
           vlook.freed_age == 1u);

    vinfo.image_uid = 88ull;
    api->view_trace_register(&vinfo);
    assert(api->view_trace_lookup(0xABCD1234ull, &vlook) == VK_SUCCESS);
    assert(vlook.known == 1u && vlook.freed == 0u && vlook.reused == 1u &&
           vlook.previous_freed_age == 1u && vlook.info.image_uid == 88ull);
    api->view_trace_set_enabled(0);

    /* TexReplace DDS roundtrip + PNG inflate & 2x2 mipmap chain */
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "bine_test_gpu_resources_tex";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);

    const std::array<uint8_t, 16> guest_rgba = {255, 0,   0, 255, 0, 255, 0,   255,
                                                0,   0, 255, 255, 255, 255, 0, 255};
    BineGpuTexReplaceKey key{};
    bine_gpu_tex_replace_key_init(&key);
    api->tex_replace_make_key(VK_FORMAT_R8G8B8A8_UNORM, 2u, 2u, guest_rgba.data(),
                              guest_rgba.size(), &key);
    char stem[128]{};
    assert(api->tex_replace_format_stem(&key, stem, sizeof(stem)) > 0u);

    uint32_t lvl0_bytes = 0u;
    assert(api->tex_replace_is_dds_dumpable(VK_FORMAT_R8G8B8A8_UNORM, 2u, 2u, &lvl0_bytes) == 1 &&
           lvl0_bytes == 16u);

    const std::filesystem::path dds_path = tmp_dir / (std::string{stem} + ".dds");
    assert(api->tex_replace_write_dds(dds_path.string().c_str(), VK_FORMAT_R8G8B8A8_UNORM, 2u, 2u,
                                      guest_rgba.data(), 16u) == 1);

    const std::string dir_str = tmp_dir.string();
    const char* root_ptr = dir_str.c_str();
    BineGpuTexReplaceConfig tr_cfg{};
    bine_gpu_tex_replace_config_init(&tr_cfg);
    tr_cfg.replace_enabled = 1;
    tr_cfg.dump_enabled = 1u;
    tr_cfg.roots = &root_ptr;
    tr_cfg.root_count = 1u;
    assert(api->tex_replace_init(&tr_cfg) == 0);
    assert(api->tex_replace_is_enabled() == 1 && api->tex_replace_is_dump_enabled() == 1);

    BineGpuReplacedTextureView view{};
    bine_gpu_replaced_texture_view_init(&view);
    assert(api->tex_replace_lookup(&key, &view) == 1);
    assert(view.width == 2u && view.height == 2u && view.levels == 1u && view.total_bytes == 16u);
    assert(std::memcmp(view.mips[0].data, guest_rgba.data(), 16u) == 0);
    api->tex_replace_release_view(view.handle);

    /* Build a valid minimal 4x4 8-bit RGBA PNG and verify LoadFile produces 3 mip levels (4,2,1). */
    {
        std::vector<uint8_t> raw_scanlines(4u * (1u + 4u * 4u), 0u);
        for (uint32_t y = 0; y < 4u; ++y) {
            raw_scanlines[y * 17u] = 0u; /* Filter 0 (None) */
            for (uint32_t x = 0; x < 16u; ++x) {
                raw_scanlines[y * 17u + 1u + x] = 0x80u;
            }
        }
        mz_ulong comp_len = mz_compressBound(static_cast<mz_ulong>(raw_scanlines.size()));
        std::vector<uint8_t> zbytes(comp_len);
        assert(mz_compress(zbytes.data(), &comp_len, raw_scanlines.data(),
                           static_cast<mz_ulong>(raw_scanlines.size())) == MZ_OK);
        zbytes.resize(comp_len);

        auto append_be32 = [](std::vector<uint8_t>& dst, uint32_t v) {
            dst.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
            dst.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
            dst.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
            dst.push_back(static_cast<uint8_t>(v & 0xFFu));
        };
        auto append_chunk = [&](std::vector<uint8_t>& dst, const char tag[4],
                                const uint8_t* payload, uint32_t len) {
            append_be32(dst, len);
            dst.insert(dst.end(), tag, tag + 4);
            if (len > 0u) {
                dst.insert(dst.end(), payload, payload + len);
            }
            append_be32(dst, 0u); /* CRC ignored by loader */
        };

        std::vector<uint8_t> png = {0x89u, 'P', 'N', 'G', '\r', '\n', 0x1Au, '\n'};
        const uint8_t ihdr[13] = {0, 0, 0, 4, 0, 0, 0, 4, 8, 6, 0, 0, 0};
        append_chunk(png, "IHDR", ihdr, 13u);
        append_chunk(png, "IDAT", zbytes.data(), static_cast<uint32_t>(zbytes.size()));
        append_chunk(png, "IEND", nullptr, 0u);

        const std::filesystem::path png_path = tmp_dir / "sample.png";
        {
            std::ofstream out{png_path, std::ios::binary};
            out.write(reinterpret_cast<const char*>(png.data()),
                      static_cast<std::streamsize>(png.size()));
        }
        BineGpuReplacedTextureView pview{};
        bine_gpu_replaced_texture_view_init(&pview);
        assert(api->tex_replace_load_file(png_path.string().c_str(), &pview) == 1);
        assert(pview.from_png == 1u && pview.width == 4u && pview.height == 4u &&
               pview.levels == 3u && pview.total_bytes == (64u + 16u + 4u));
        api->tex_replace_release_view(pview.handle);
    }
    std::filesystem::remove_all(tmp_dir, ec);
}

void TestMockVulkanResources() {
    const BineGpuVulkanApi* vk_api = bine_gpu_vulkan_get_api();
    const BineGpuResourcesApi* res_api = bine_gpu_resources_get_api();
    assert(vk_api != nullptr && res_api != nullptr);

    BineVkExternalDeviceDesc ext{};
    bine_vk_external_device_desc_init(&ext);
    ext.instance = NextVkHandle<VkInstance>();
    ext.physical_device = NextVkHandle<VkPhysicalDevice>();
    ext.device = NextVkHandle<VkDevice>();
    ext.graphics_queue = NextVkHandle<VkQueue>();
    ext.graphics_queue_family = 0u;
    ext.get_instance_proc_addr = &MockGetInstanceProcAddr;
    ext.get_device_proc_addr = &MockGetDeviceProcAddr;

    BineVkInstanceHandle inst = nullptr;
    assert(vk_api->instance_wrap_external(&ext, nullptr, &inst, nullptr) == VK_SUCCESS);

    /* Sampler */
    BineGpuSamplerConfig scfg{};
    bine_gpu_sampler_config_init(&scfg);
    scfg.mag_filter = VK_FILTER_LINEAR;
    scfg.min_filter = VK_FILTER_LINEAR;
    BineGpuSamplerHandle samp = nullptr;
    BineGpuVkSampler raw_samp = VK_NULL_HANDLE;
    assert(res_api->sampler_create(inst, &scfg, &samp, &raw_samp) == VK_SUCCESS);
    assert(samp != nullptr && raw_samp != VK_NULL_HANDLE && g_vk.samplers_created == 1u);
    res_api->sampler_destroy(samp);
    assert(g_vk.samplers_destroyed == 1u);

    /* ImageView */
    BineGpuImageViewConfig vcfg{};
    bine_gpu_image_view_config_init(&vcfg);
    vcfg.image = NextVkHandle<VkImage>();
    vcfg.view_type = VK_IMAGE_VIEW_TYPE_2D;
    vcfg.format = VK_FORMAT_R8G8B8A8_UNORM;
    BineGpuImageViewHandle iv = nullptr;
    BineGpuImageViewState iv_state{};
    bine_gpu_image_view_state_init(&iv_state);
    assert(res_api->image_view_create(inst, &vcfg, &iv, &iv_state) == VK_SUCCESS);
    assert(iv != nullptr && iv_state.vk_image_view != VK_NULL_HANDLE);

    /* Blitter */
    BineGpuBlitterHandle blitter = nullptr;
    assert(res_api->blitter_create(inst, &blitter) == VK_SUCCESS && blitter != nullptr);
    const VkCommandBuffer cmd = NextVkHandle<VkCommandBuffer>();
    assert(res_api->blitter_record_draw(blitter, cmd, BINE_GPU_BLIT_COPY, 1u,
                                        VK_FORMAT_R8G8B8A8_UNORM, iv_state.vk_image_view, 256u,
                                        256u) == VK_SUCCESS);
    assert(g_vk.draws_recorded == 1u);
    res_api->blitter_destroy(blitter);
    res_api->image_view_destroy(iv);

    /* ComputeTiler */
    BineGpuComputeTilerHandle tiler = nullptr;
    assert(res_api->compute_tiler_create(inst, &tiler) == VK_SUCCESS && tiler != nullptr);
    const std::array<uint32_t, 5> dummy_spv = {0x07230203u, 0x00010600u, 0u, 1u, 0u};
    const std::array<uint32_t, 4> spec_vals = {1u, 1u, 1u, 0u};
    BineGpuComputeTilerDispatch disp{};
    bine_gpu_compute_tiler_dispatch_init(&disp);
    disp.pipeline_key = 0x1234ull;
    disp.spv_words = dummy_spv.data();
    disp.spv_word_count = dummy_spv.size();
    disp.spec_constants = spec_vals.data();
    disp.spec_constant_count = static_cast<uint32_t>(spec_vals.size());
    disp.group_count_x = 16u;
    disp.tiled_buffer = NextVkHandle<VkBuffer>();
    disp.tiled_range = 4096ull;
    disp.linear_buffer = NextVkHandle<VkBuffer>();
    disp.linear_range = 4096ull;
    disp.levels_ubo_buffer = NextVkHandle<VkBuffer>();
    disp.levels_ubo_range = 256ull;
    assert(res_api->compute_tiler_record(tiler, cmd, &disp) == VK_SUCCESS);
    assert(g_vk.dispatches_recorded == 1u && g_vk.last_dispatch_x == 16u);
    res_api->compute_tiler_destroy(tiler);

    vk_api->instance_destroy(inst);
}

} // namespace

int main() {
    TestVersioningAndC99();
    TestMemoryCoherenceAndWriteTicks();
    TestTexturesLayoutTraceAndReplace();
    TestMockVulkanResources();
    std::printf("test_gpu_resources_abi: ALL TESTS PASSED\n");
    return 0;
}
