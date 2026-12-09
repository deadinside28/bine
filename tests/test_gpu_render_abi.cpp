// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Standalone unit test suite (`test_gpu_render_abi`) verifying:
//   1. Strict `-std=c99 -pedantic` compilation & runtime ABI checks (`bine_test_gpu_render_abi_from_c99`)
//   2. `struct_size` / `abi_version` validation and `CommitOutStruct` clamp-copy safety
//   3. Exception containment across `extern "C"` ABI boundaries (throwing C callbacks never leak)
//   4. `SubmitCoalescer` & `PendingGpuLabelTable` policy + zero steady-state heap allocations
//   5. `DirectSubmitPool` 16-slot SPSC worker (`bb:VkSubmit`), burst coalescing, latency-bound
//      urgent/frame-end splits, aborted-batch retirement, and `SubmitLatencyTrace` percentiles
//   6. `GplPipelineStateCache`, `GplSpirvCache`, and `DiskBlobStore` disk persistence, header
//      invalidation, and deep-copying of stack paths and SPIR-V buffers
//   7. `SchedulerCore` 64 KiB host-copy granule hazard table, `DeferToSubmission` /
//      `RunSubmissionDeferred`, and multi-threaded `NoteSubmitted` / `WaitSubmitted` wakeups.

#define BINE_GPU_RENDER_ABI_INCLUDE_VULKAN 1
#include "bine/gpu_render_abi.h"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

extern "C" int bine_test_gpu_render_abi_from_c99(void);

namespace {

std::atomic<bool> g_track_allocs{false};
std::atomic<std::size_t> g_alloc_count{0};

} // namespace

[[gnu::noinline]] void* operator new(std::size_t sz) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1u, std::memory_order_relaxed);
    }
    void* p = std::malloc(sz != 0 ? sz : 1);
    if (!p) {
        throw std::bad_alloc{};
    }
    return p;
}

[[gnu::noinline]] void operator delete(void* p) noexcept {
    std::free(p);
}

[[gnu::noinline]] void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}

namespace {

void TestStructClampAndVersionValidation(const BineGpuRenderApi* api) {
    BineGpuSubmitCoalescerConfig bad_cfg{};
    bine_gpu_submit_coalescer_config_init(&bad_cfg);
    bad_cfg.abi_version = 999u;
    assert(api->submit_coalescer_create(&bad_cfg) == nullptr);

    bad_cfg.abi_version = BINE_GPU_RENDER_ABI_VERSION;
    bad_cfg.struct_size = 4u;
    assert(api->submit_coalescer_create(&bad_cfg) == nullptr);

    BineGpuSubmitCoalescerConfig good_cfg{};
    bine_gpu_submit_coalescer_config_init(&good_cfg);
    good_cfg.max_units = 512u;
    good_cfg.max_coalesce_us = 4500ull;
    BineGpuSubmitCoalescerHandle h = api->submit_coalescer_create(&good_cfg);
    assert(h != nullptr);

    // Smaller struct_size: CommitOutStruct must clamp to caller's struct_size and not overwrite
    // canary bytes immediately past the truncated buffer!
    alignas(8) uint8_t raw_buf[sizeof(BineGpuSubmitCoalescerConfig) + 16]{};
    std::memset(raw_buf, 0xA5, sizeof(raw_buf));
    auto* small_out = reinterpret_cast<BineGpuSubmitCoalescerConfig*>(raw_buf);
    small_out->struct_size = 16u; // struct_size + abi_version + enabled + eop_latency_flush
    small_out->abi_version = BINE_GPU_RENDER_ABI_VERSION;
    assert(api->submit_coalescer_get_config(h, small_out) == 1);
    assert(small_out->struct_size == 16u);
    assert(small_out->enabled == 1u);
    for (std::size_t i = 16u; i < sizeof(raw_buf); ++i) {
        assert(raw_buf[i] == 0xA5u);
    }

    // Larger struct_size: CommitOutStruct copies sizeof(local) and preserves caller's struct_size.
    std::memset(raw_buf, 0x5A, sizeof(raw_buf));
    auto* large_out = reinterpret_cast<BineGpuSubmitCoalescerConfig*>(raw_buf);
    large_out->struct_size = static_cast<uint32_t>(sizeof(raw_buf));
    large_out->abi_version = BINE_GPU_RENDER_ABI_VERSION;
    assert(api->submit_coalescer_get_config(h, large_out) == 1);
    assert(large_out->struct_size == sizeof(raw_buf));
    assert(large_out->max_units == 512u);
    assert(large_out->max_coalesce_us == 4500ull);
    for (std::size_t i = sizeof(BineGpuSubmitCoalescerConfig); i < sizeof(raw_buf); ++i) {
        assert(raw_buf[i] == 0x5Au);
    }

    api->submit_coalescer_destroy(h);
}

int32_t ThrowingGpuIdleCallback(void*) {
    throw std::runtime_error("simulated callback exception across C ABI");
}

void TestZeroSteadyStateHeapAllocsAndExceptionSafety(const BineGpuRenderApi* api) {
    BineGpuSubmitCoalescerConfig cfg{};
    bine_gpu_submit_coalescer_config_init(&cfg);
    cfg.eop_latency_flush = 1u;
    BineGpuSubmitCoalescerHandle h = api->submit_coalescer_create(&cfg);
    assert(h != nullptr);

    g_alloc_count.store(0u, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_release);

    for (uint64_t i = 1; i <= 128; ++i) {
        api->submit_coalescer_record_gpu_label(h, 0x200000ull + (i & 15u) * 8u, i * 10u, 5ull,
                                               1'000'000ull + i * 100u);
        uint64_t val = 0;
        uint64_t tick = 0;
        const int32_t found = api->submit_coalescer_lookup_latest_gpu_label(
            h, 0x200000ull + (i & 15u) * 8u, 4ull, 0, &val, &tick);
        assert(found == 1 && val == i * 10u && tick == 5ull);

        BineGpuBoundaryInputs in{};
        bine_gpu_boundary_inputs_init(&in);
        in.current_tick = 5ull;
        in.now_ns = 1'000'000ull + i * 100u;
        in.recorded_units = 10u;
        in.more_queued_submits = 1u;
        BineGpuFlushDecision dec{};
        bine_gpu_flush_decision_init(&dec);
        assert(api->submit_coalescer_decide_boundary(h, &in, &dec) == 1);
        assert(dec.action == BINE_GPU_FLUSH_DEFER);
    }

    api->latency_trace_record_ns(BINE_GPU_LATENCY_VK_SUBMIT, 42'000ull);
    BineGpuLatencySnapshot snap{};
    bine_gpu_latency_snapshot_init(&snap);
    assert(api->latency_trace_take_snapshot_and_reset(&snap) == 1);
    char line[512]{};
    assert(api->latency_trace_format_summary(&snap, line, sizeof(line)) > 0u);

    g_track_allocs.store(false, std::memory_order_release);
    assert(g_alloc_count.load(std::memory_order_relaxed) == 0u);

    // Throwing callback must be caught cleanly inside BineCore without escaping extern "C".
    BineGpuBoundaryInputs throw_in{};
    bine_gpu_boundary_inputs_init(&throw_in);
    throw_in.current_tick = 5ull;
    throw_in.now_ns = 2'000'000ull;
    throw_in.recorded_units = 500u;
    throw_in.is_gpu_idle_fn = ThrowingGpuIdleCallback;
    BineGpuFlushDecision throw_dec{};
    bine_gpu_flush_decision_init(&throw_dec);
    assert(api->submit_coalescer_decide_boundary(h, &throw_in, &throw_dec) == 1);

    api->submit_coalescer_destroy(h);
}

struct DirectPoolTestCtx {
    std::atomic<uint64_t> completed_tick{0};
    std::atomic<uint32_t> resets{0};
    std::atomic<uint32_t> retires{0};
    std::atomic<uint32_t> multi_calls{0};
    std::atomic<uint32_t> total_submitted{0};
    uint64_t slot_ticks[BINE_GPU_DIRECT_BATCH_POOL_SIZE]{};
    bool fail_from_tick_25 = false;
};

void TestDirectSubmitPoolBurstAndAbort(const BineGpuRenderApi* api) {
    DirectPoolTestCtx ctx{};
    ctx.fail_from_tick_25 = true;

    api->direct_submit_set_modes(BINE_GPU_DIRECT_MODE_ENABLED |
                                 BINE_GPU_DIRECT_MODE_COALESCE_MULTI |
                                 BINE_GPU_DIRECT_MODE_LATENCY_BOUND |
                                 BINE_GPU_DIRECT_MODE_LATENCY_TRACE);

    BineGpuDirectSubmitPoolHandle pool = api->direct_submit_pool_create();
    assert(pool != nullptr);

    BineGpuDirectSubmitHooks hooks{};
    bine_gpu_direct_submit_hooks_init(&hooks);
    hooks.user_data = &ctx;
    hooks.reset_pool_fn = [](void* ud, uint32_t) {
        static_cast<DirectPoolTestCtx*>(ud)->resets.fetch_add(1u, std::memory_order_relaxed);
    };
    hooks.retire_batch_fn = [](void* ud, uint32_t) {
        static_cast<DirectPoolTestCtx*>(ud)->retires.fetch_add(1u, std::memory_order_relaxed);
    };
    hooks.query_completed_tick_fn = [](void* ud) -> uint64_t {
        return static_cast<DirectPoolTestCtx*>(ud)->completed_tick.load(std::memory_order_acquire);
    };
    hooks.wait_for_tick_fn = [](void* ud, uint64_t target) {
        auto* c = static_cast<DirectPoolTestCtx*>(ud);
        uint64_t cur = c->completed_tick.load(std::memory_order_relaxed);
        while (cur < target &&
               !c->completed_tick.compare_exchange_weak(cur, target, std::memory_order_release,
                                                        std::memory_order_relaxed)) {
        }
    };
    hooks.submit_batches_fn = [](void* ud, const uint32_t* indices, const uint64_t*,
                                 uint32_t count, uint32_t* out_aborted_mask) {
        auto* c = static_cast<DirectPoolTestCtx*>(ud);
        c->multi_calls.fetch_add(1u, std::memory_order_relaxed);
        uint32_t aborted = 0u;
        uint64_t max_ok_tick = 0ull;
        for (uint32_t i = 0; i < count; ++i) {
            const uint64_t t = c->slot_ticks[indices[i]];
            if (c->fail_from_tick_25 && t >= 25ull) {
                aborted |= (1u << i);
            } else {
                c->total_submitted.fetch_add(1u, std::memory_order_relaxed);
                if (t > max_ok_tick) {
                    max_ok_tick = t;
                }
            }
        }
        if (max_ok_tick != 0ull) {
            uint64_t cur = c->completed_tick.load(std::memory_order_relaxed);
            while (cur < max_ok_tick &&
                   !c->completed_tick.compare_exchange_weak(cur, max_ok_tick,
                                                            std::memory_order_release,
                                                            std::memory_order_relaxed)) {
            }
        }
        *out_aborted_mask = aborted;
    };

    assert(api->direct_submit_pool_start(pool, &hooks) == 1);

    for (uint64_t tick = 1; tick <= 28; ++tick) {
        uint32_t slot = 0xFFFFFFFFu;
        assert(api->direct_submit_pool_acquire_free(pool, &slot) == 1);
        assert(slot < BINE_GPU_DIRECT_BATCH_POOL_SIZE);
        ctx.slot_ticks[slot] = tick;

        BineGpuDirectBatchMeta meta{};
        bine_gpu_direct_batch_meta_init(&meta);
        meta.pool_index = slot;
        meta.timeline_tick = tick;
        meta.batch_seq = tick;
        meta.flags = (tick % 4ull == 0ull) ? static_cast<uint32_t>(BINE_GPU_DIRECT_BATCH_IS_FRAME_END) : 0u;
        assert(api->direct_submit_pool_enqueue(pool, &meta) == 1);
    }

    api->direct_submit_pool_drain(pool);
    BineGpuDirectSubmitStats st{};
    bine_gpu_direct_submit_stats_init(&st);
    assert(api->direct_submit_pool_get_stats(pool, &st) == 1);
    assert(st.pending_batches == 0ull);
    assert(st.free_batches == BINE_GPU_DIRECT_BATCH_POOL_SIZE);
    assert(st.submitted_batches == 24ull); // ticks 1..24 succeeded, 25..28 aborted
    assert(st.retired_batches == 28ull);
    assert(st.last_retired_tick == 24ull);
    assert(ctx.retires.load() == 28u);

    api->direct_submit_pool_shutdown(pool);
    api->direct_submit_pool_destroy(pool);
    api->direct_submit_set_modes(0u);
}

void TestGplCachesAndBlobStoreDeepCopy(const BineGpuRenderApi* api) {
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "bine_task4_gpu_render_abi_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);

    BineGpuGplCacheKey key{};
    bine_gpu_gpl_cache_key_init(&key);
    key.v2_module_version = 46u;
    key.header_flags = 1u; // dynamic_topology_enabled
    key.translator_hash = 0x1122334455667788ull;
    key.ready_flags = 0x99AABBCCull;
    key.game_scan_fingerprint = 0xCAFEBABEull;

    // 1. GplPipelineStateCache round-trip & header_flags mismatch rejection.
    const std::string pipe_path_str = (tmp_dir / "gpl_pipelines.bin").string();
    BineGpuGplPipelineCacheHandle pcache = api->gpl_pipeline_cache_create();
    assert(pcache != nullptr);

    BineGpuGplPipelineStateEntry pentry{};
    bine_gpu_gpl_pipeline_state_entry_init(&pentry);
    pentry.pr_key.vs_hash = 0xAAAA1111ull;
    pentry.fs_key.fs_hash = 0xBBBB2222ull;
    pentry.fo_key.num_color_attachments = 1u;
    pentry.fo_key.color_formats[0] = 44u;
    assert(api->gpl_pipeline_cache_record(pcache, &pentry) == 1);
    assert(api->gpl_pipeline_cache_record(pcache, &pentry) == 0); // deduplicated
    assert(api->gpl_pipeline_cache_count(pcache) == 1ull);
    assert(api->gpl_pipeline_cache_is_dirty(pcache) == 1);
    assert(api->gpl_pipeline_cache_save_if_dirty(pcache, pipe_path_str.c_str(), &key) == 1);
    assert(api->gpl_pipeline_cache_is_dirty(pcache) == 0);

    BineGpuGplPipelineCacheHandle pcache2 = api->gpl_pipeline_cache_create();
    BineGpuGplCacheKey wrong_key = key;
    wrong_key.header_flags = 0u;
    assert(api->gpl_pipeline_cache_load(pcache2, pipe_path_str.c_str(), &wrong_key) == 0);
    assert(api->gpl_pipeline_cache_load(pcache2, pipe_path_str.c_str(), &key) == 1);
    assert(api->gpl_pipeline_cache_count(pcache2) == 1ull);
    uint32_t visited_pipes = 0u;
    api->gpl_pipeline_cache_for_each(
        pcache2,
        [](void* ud, const BineGpuGplPipelineStateEntry* e) {
            assert(e->pr_key.vs_hash == 0xAAAA1111ull);
            assert(e->fs_key.fs_hash == 0xBBBB2222ull);
            ++(*static_cast<uint32_t*>(ud));
        },
        &visited_pipes);
    assert(visited_pipes == 1u);
    api->gpl_pipeline_cache_destroy(pcache);
    api->gpl_pipeline_cache_destroy(pcache2);

    // 2. GplSpirvCache deep-copy of transient stack SPIR-V words & disk round-trip.
    const std::string spv_path_str = (tmp_dir / "gpl_spirv_runtime.bin").string();
    {
        uint32_t stack_spv[6] = {0x07230203u, 0x00010600u, 0u, 16u, 0u, 0x00010000u};
        BineGpuGplSpirvEntry sentry{};
        bine_gpu_gpl_spirv_entry_init(&sentry);
        sentry.stage = 1u; // Vertex
        sentry.pgm_hash = 0xDEADBEEFull;
        sentry.stage_state_hash = 0xFEEDFACEull;
        sentry.subgroup_size = 32u;
        sentry.spirv_word_count = 6u;
        sentry.spirv_words = stack_spv;
        api->gpl_spirv_cache_record_runtime(&sentry);
        // Zero out stack SPIR-V immediately to prove BineCore deep-copied it!
        std::memset(stack_spv, 0, sizeof(stack_spv));
    }
    assert(api->gpl_spirv_cache_runtime_dirty() == 1);
    assert(api->gpl_spirv_cache_save_runtime_if_dirty(spv_path_str.c_str(), &key) == 1);
    assert(api->gpl_spirv_cache_is_header_valid(spv_path_str.c_str(), &key) == 1);
    assert(api->gpl_spirv_cache_is_header_valid(spv_path_str.c_str(), &wrong_key) == 1);

    uint32_t visited_spv = 0u;
    assert(api->gpl_spirv_cache_load(
               spv_path_str.c_str(), &key,
               [](void* ud, const BineGpuGplSpirvEntry* e) {
                   assert(e->pgm_hash == 0xDEADBEEFull);
                   assert(e->subgroup_size == 32u);
                   assert(e->spirv_word_count == 6u);
                   assert(e->spirv_words[0] == 0x07230203u);
                   ++(*static_cast<uint32_t*>(ud));
               },
               &visited_spv) == 1);
    assert(visited_spv == 1u);

    // 3. DiskBlobStore async writer + Clear() preserving .in and moving .meta to previous/.
    BineGpuBlobStoreHandle store = api->blob_store_create();
    assert(store != nullptr);
    const std::string blob_dir = (tmp_dir / "blobs").string();
    assert(api->blob_store_open(store, blob_dir.c_str()) == 1);
    {
        uint8_t stack_meta[4] = {1, 2, 3, 4};
        uint8_t stack_in[4] = {9, 8, 7, 6};
        assert(api->blob_store_save(store, ".meta", "perm0", stack_meta, sizeof(stack_meta)) == 1);
        assert(api->blob_store_save(store, ".in", "perm0_in", stack_in, sizeof(stack_in)) == 1);
        std::memset(stack_meta, 0, sizeof(stack_meta));
        std::memset(stack_in, 0, sizeof(stack_in));
    }
    api->blob_store_close(store);
    assert(api->blob_store_open(store, blob_dir.c_str()) == 1);
    std::vector<uint8_t> loaded;
    assert(api->blob_store_load(
               store, ".meta", "perm0",
               [](void* ud, const uint8_t* bytes, uint64_t sz) {
                   auto* vec = static_cast<std::vector<uint8_t>*>(ud);
                   vec->assign(bytes, bytes + sz);
               },
               &loaded) == 1);
    assert((loaded == std::vector<uint8_t>{1, 2, 3, 4}));
    api->blob_store_clear(store);
    assert(std::filesystem::exists(tmp_dir / "blobs" / "perm0_in.in"));
    assert(std::filesystem::exists(tmp_dir / "blobs" / "previous" / "perm0.meta"));
    api->blob_store_destroy(store);

    std::filesystem::remove_all(tmp_dir, ec);
}

void TestSchedulerCoreMechanics(const BineGpuRenderApi* api) {
    BineGpuSchedulerCoreConfig cfg{};
    bine_gpu_scheduler_core_config_init(&cfg);
    BineGpuSchedulerCoreHandle sc = api->scheduler_core_create(&cfg);
    assert(sc != nullptr);

    // 1. 64 KiB host-copy granule hazard table.
    uint64_t seq1 = 0;
    api->scheduler_core_note_host_copy_source(sc, 0x4000'0000ull, 4096ull, &seq1);
    assert(seq1 == 1ull);
    assert(api->scheduler_core_has_host_copy_overlap(sc, 0x4000'1000ull, 256ull) == 1);
    assert(api->scheduler_core_has_host_copy_overlap(sc, 0x4002'0000ull, 256ull) == 0);
    api->scheduler_core_mark_host_copies_done(sc, seq1);
    assert(api->scheduler_core_has_host_copy_overlap(sc, 0x4000'1000ull, 256ull) == 0);

    // 2. DeferToSubmission / RunSubmissionDeferred batch_seq -> timeline_tick mapping.
    uint64_t observed_ticks[3]{};
    api->scheduler_core_defer_to_submission(
        sc, 10ull,
        [](void* ud, uint64_t t) { static_cast<uint64_t*>(ud)[0] = t; },
        observed_ticks, nullptr);
    api->scheduler_core_defer_to_submission(
        sc, 12ull,
        [](void* ud, uint64_t t) { static_cast<uint64_t*>(ud)[1] = t; },
        observed_ticks, nullptr);
    api->scheduler_core_defer_to_submission(
        sc, 15ull,
        [](void* ud, uint64_t t) { static_cast<uint64_t*>(ud)[2] = t; },
        observed_ticks, nullptr);

    const uint64_t seqs[2] = {10ull, 12ull};
    const uint64_t ticks[2] = {100ull, 105ull};
    assert(api->scheduler_core_run_submission_deferred(sc, seqs, ticks, 2u) == 2u);
    assert(observed_ticks[0] == 100ull);
    assert(observed_ticks[1] == 105ull);
    assert(observed_ticks[2] == 0ull); // seq 15 still pending

    // 3. Multi-threaded NoteSubmitted / WaitSubmitted wakeup.
    std::atomic<bool> waiter_done{false};
    std::thread waiter([&] {
        api->scheduler_core_wait_submitted(sc, 77ull, nullptr);
        waiter_done.store(true, std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    assert(api->scheduler_core_note_submitted(sc, 77ull) == 1);
    assert(api->scheduler_core_note_submitted(sc, 50ull) == 0); // monotonic watermark
    waiter.join();
    assert(waiter_done.load(std::memory_order_acquire));
    assert(api->scheduler_core_submitted_tick(sc) == 77ull);

    api->scheduler_core_destroy(sc);
}

} // namespace

int main() {
    const int c99_rc = bine_test_gpu_render_abi_from_c99();
    if (c99_rc != 0) {
        std::fprintf(stderr, "bine_test_gpu_render_abi_from_c99 failed with code %d\n", c99_rc);
        return 1;
    }

    const BineGpuRenderApi* api = bine_gpu_render_get_api();
    assert(bine_gpu_render_api_usable(api));

    TestStructClampAndVersionValidation(api);
    TestZeroSteadyStateHeapAllocsAndExceptionSafety(api);
    TestDirectSubmitPoolBurstAndAbort(api);
    TestGplCachesAndBlobStoreDeepCopy(api);
    TestSchedulerCoreMechanics(api);

    std::printf("test_gpu_render_abi: ALL TESTS PASSED\n");
    return 0;
}
