/* SPDX-FileCopyrightText: Copyright 2026 bine contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later
 *
 * Strict `-std=c99 -pedantic` translation unit linked into `test_gpu_render_abi` verifying that
 * `include/bine/gpu_render_abi.h` and `include/bine/sdk.h` compile cleanly and call into
 * `BineCore` (`bine_gpu_render_get_api`) from pure ISO C99 without C++ extensions.
 */
#include <bine/sdk.h>
#include <bine/gpu_render_abi.h>

#include <stddef.h>
#include <string.h>

static int32_t c99_mock_gpu_idle(void *user_data) {
    const int *flag = (const int *)user_data;
    return (flag != NULL && *flag != 0) ? 1 : 0;
}

int bine_test_gpu_render_abi_from_c99(void) {
    const BineGpuRenderApi *api = bine_gpu_render_get_api();
    const uint8_t *raw_bytes;
    size_t offset;
    BineGpuSubmitMutexHandle mtx;
    BineGpuSubmitOrderHandle order;
    BineGpuLabelTableHandle labels;
    BineGpuSubmitCoalescerConfig coal_cfg;
    BineGpuSubmitCoalescerHandle coal;
    BineGpuBoundaryInputs bin;
    BineGpuFlushDecision dec;
    BineGpuLatencySnapshot snap;
    BineGpuGameSecondariesCounters sec_cnt;
    const BineGpuBreadcrumbsSharedState *bc_shared;
    const BineGpuBindlessSharedState *bl_shared;
    BineGpuGplFragmentOutputDesc fo_desc;
    uint32_t spec_vals[BINE_GPU_RENDER_GPL_MAX_SPEC_CONSTANTS];
    uint64_t val = 0;
    uint64_t tick = 0;
    int gpu_idle = 1;
    char desc_buf[128];

    if (!bine_gpu_render_api_usable(api) || api->struct_size != 1432u) {
        return 1;
    }

    /* Every single function pointer slot in BineGpuRenderApi must be populated (non-NULL). */
    raw_bytes = (const uint8_t *)api;
    for (offset = 8u; offset < sizeof(BineGpuRenderApi); offset += 8u) {
        uint64_t slot_val = 0u;
        memcpy(&slot_val, raw_bytes + offset, sizeof(uint64_t));
        if (slot_val == 0u) {
            return 2;
        }
    }

    /* 1. SubmitMutex deep-copy of transient stack call-site string. */
    api->submit_mutex_set_watchdog_diag(1);
    if (api->submit_mutex_get_watchdog_diag() != 1) {
        return 3;
    }
    mtx = api->submit_mutex_create();
    if (mtx == NULL || api->queue_mutex_get() == NULL ||
        api->scheduler_submit_mutex_get() == NULL) {
        return 4;
    }
    {
        char stack_where[32];
        memcpy(stack_where, "c99.transient.site", 19u);
        api->submit_mutex_lock(mtx, stack_where);
        memset(stack_where, 'X', sizeof(stack_where));
    }
    if (api->submit_mutex_describe(mtx, desc_buf, (uint32_t)sizeof(desc_buf)) == 0u ||
        strstr(desc_buf, "c99.transient.site") == NULL) {
        api->submit_mutex_unlock(mtx);
        api->submit_mutex_destroy(mtx);
        return 5;
    }
    api->submit_mutex_unlock(mtx);
    api->submit_mutex_destroy(mtx);
    api->submit_mutex_set_watchdog_diag(0);

    /* 2. SubmitOrderGate. */
    order = api->submit_order_create(1);
    if (order == NULL || api->submit_order_enabled(order) != 1) {
        return 6;
    }
    api->submit_order_lock(order);
    api->submit_order_unlock(order);
    api->submit_order_destroy(order);

    /* 3. PendingGpuLabelTable & SubmitCoalescer. */
    labels = api->label_table_create();
    if (labels == NULL) {
        return 7;
    }
    api->label_table_record(labels, 0x100000ull, 0xABCDull, 42ull);
    if (api->label_table_lookup_latest(labels, 0x100000ull, 41ull, &val, &tick) != 1 ||
        val != 0xABCDull || tick != 42ull ||
        api->label_table_lookup_latest(labels, 0x100000ull, 42ull, &val, &tick) != 0) {
        api->label_table_destroy(labels);
        return 8;
    }
    api->label_table_destroy(labels);

    bine_gpu_submit_coalescer_config_init(&coal_cfg);
    coal_cfg.idle_min_units = 64u;
    coal = api->submit_coalescer_create(&coal_cfg);
    if (coal == NULL) {
        return 9;
    }
    bine_gpu_boundary_inputs_init(&bin);
    bin.current_tick = 10ull;
    bin.now_ns = 1000000ull;
    bin.recorded_units = 80u;
    bin.is_gpu_idle_fn = c99_mock_gpu_idle;
    bin.user_data = &gpu_idle;
    bine_gpu_flush_decision_init(&dec);
    if (api->submit_coalescer_decide_boundary(coal, &bin, &dec) != 1 ||
        dec.action != (uint32_t)BINE_GPU_FLUSH_NOW ||
        dec.reason != (uint32_t)BINE_GPU_FLUSH_REASON_GPU_IDLE) {
        api->submit_coalescer_destroy(coal);
        return 10;
    }
    api->submit_coalescer_destroy(coal);

    /* 4. SubmitLatencyTrace & GameSecondaries & shared POD states. */
    api->latency_trace_reset();
    api->latency_trace_record_us((uint32_t)BINE_GPU_LATENCY_VK_SUBMIT, 55u);
    bine_gpu_latency_snapshot_init(&snap);
    if (api->latency_trace_take_snapshot_and_reset(&snap) != 1 ||
        snap.metrics[BINE_GPU_LATENCY_VK_SUBMIT].sample_count != 1u ||
        snap.metrics[BINE_GPU_LATENCY_VK_SUBMIT].p50_us != 55u) {
        return 11;
    }

    bine_gpu_game_secondaries_counters_init(&sec_cnt);
    if (api->game_secondaries_snapshot(&sec_cnt) != 1) {
        return 12;
    }

    bc_shared = api->breadcrumbs_shared_state();
    bl_shared = api->bindless_shared_state();
    if (bc_shared == NULL || bc_shared->struct_size != 64u ||
        bl_shared == NULL || bl_shared->struct_size != 64u) {
        return 13;
    }

    memset(spec_vals, 0, sizeof(spec_vals));
    spec_vals[0] = 0x12345678u;
    bine_gpu_gpl_fragment_output_desc_init(&fo_desc);
    fo_desc.blend_attachments[0].blend_enable = 1u;
    fo_desc.blend_attachments[0].color_write_mask = 0xFu;
    if (api->gpl_hash_color_spec_constants(spec_vals, BINE_GPU_RENDER_GPL_MAX_SPEC_CONSTANTS) ==
            0ull ||
        api->gpl_hash_blend_state(&fo_desc, 1u) == 0ull) {
        return 14;
    }

    return 0;
}
