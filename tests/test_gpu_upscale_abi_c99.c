/* SPDX-FileCopyrightText: Copyright 2026 bine contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later
 * Pure C99 ABI layout and live dispatch verification for `<bine/gpu_upscale_abi.h>`.
 */
#include <bine/gpu_upscale_abi.h>

#include <stddef.h>
#include <stdint.h>
#include <string.h>

int test_gpu_upscale_abi_c99_check(void);

int test_gpu_upscale_abi_c99_check(void) {
    const BineGpuUpscaleApi *api = bine_gpu_upscale_get_api();
    const uint8_t *raw;
    size_t i;
    BineUpscaleDrawStateDesc bad_state;
    BineUpscaleDrawStateDesc good_state;
    BineImageDiffImageDesc img_a;
    BineImageDiffImageDesc img_b;
    BineImageDiffMetrics metrics;
    uint8_t pixels[16];
    char err[128];
    uint8_t stage_out = 99u;

    if (api == NULL) {
        return 1;
    }
    if (api->struct_size != 1512u || api->abi_version != BINE_GPU_UPSCALE_ABI_VERSION) {
        return 2;
    }

    /* Verify all 188 function pointers in the dispatch table are populated (non-NULL). */
    raw = (const uint8_t *)api;
    for (i = 8u; i < sizeof(BineGpuUpscaleApi); i += 8u) {
        uint64_t slot = 0u;
        memcpy(&slot, raw + i, sizeof(slot));
        if (slot == 0u) {
            return 3;
        }
    }

    /* Invalid struct_size / abi_version must be rejected safely without crashing. */
    memset(&bad_state, 0, sizeof(bad_state));
    bad_state.struct_size = 4u;
    bad_state.abi_version = 99u;
    if (api->hints_classify_scene_draw(NULL, NULL, &bad_state) != BINE_SCENE_DRAW_NONE) {
        return 4;
    }

    memset(&good_state, 0, sizeof(good_state));
    good_state.struct_size = (uint32_t)sizeof(good_state);
    good_state.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    good_state.blend = 1;
    good_state.depth_write = 0;
    good_state.small_draw = 0;
    if (api->hints_classify_scene_draw(NULL, NULL, &good_state) != BINE_SCENE_DRAW_BLENDED) {
        return 5;
    }

    /* ImageDiff identical 2x2 compare roundtrip via C99 ABI. */
    for (i = 0u; i < sizeof(pixels); ++i) {
        pixels[i] = (uint8_t)(i * 11u + 7u);
    }
    memset(&img_a, 0, sizeof(img_a));
    img_a.struct_size = (uint32_t)sizeof(img_a);
    img_a.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    img_a.width = 2u;
    img_a.height = 2u;
    img_a.rgba = pixels;
    img_a.rgba_size = sizeof(pixels);
    img_b = img_a;

    memset(&metrics, 0, sizeof(metrics));
    metrics.struct_size = (uint32_t)sizeof(metrics);
    metrics.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    err[0] = '\0';
    if (!api->image_diff_compare(&img_a, &img_b, &metrics, err, sizeof(err))) {
        return 6;
    }
    if (metrics.max_abs_diff != 0u || metrics.differing_pixels != 0u || metrics.ssim < 0.999999) {
        return 7;
    }

    /* BineCap stage parser via C99 ABI. */
    if (!api->binecap_parse_stage("cs", 2u, &stage_out) || stage_out != 2u) {
        return 8;
    }
    if (strcmp(api->binecap_stage_name(2u), "cs") != 0) {
        return 9;
    }

    /* Null-handle safety checks. */
    api->fsr411_destroy(NULL);
    api->fsr4_destroy(NULL);
    api->smaa_destroy(NULL);
    api->vbao_destroy(NULL);
    api->camera_motion_destroy(NULL);
    api->object_motion_destroy(NULL);
    api->scene_targets_destroy(NULL);
    api->frame_gen_destroy(NULL);
    api->upscaler_destroy(NULL);
    api->binecap_decoded_destroy(NULL);
    api->btrace_decoded_destroy(NULL);
    api->capture_free_buffer(NULL);

    return 0;
}
