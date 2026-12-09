/* SPDX-FileCopyrightText: Copyright 2026 bine contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later
 *
 * Strict `-std=c99 -pedantic` runtime ABI exercise linked into `test_gpu_resources_abi`.
 */
#include "bine/gpu_resources_abi.h"

int bine_test_gpu_resources_abi_from_c99(void) {
    const BineGpuResourcesApi *api = bine_gpu_resources_get_api();
    BineGpuChunkEpochConfig ce_cfg;
    BineGpuChunkEpochSharedState *shared = 0;
    BineGpuImageSetupQuery setup_q;
    BineGpuImageSetupResult setup_r;
    BineGpuTexReplaceKey tr_key;
    char stem[128];

    if (!bine_gpu_resources_api_usable(api)) {
        return 1;
    }

    bine_gpu_chunk_epoch_config_init(&ce_cfg);
    ce_cfg.register_host_hooks = 0u;
    if (api->chunk_epoch_init(&ce_cfg, 0, &shared) != 0 || !shared || !shared->table) {
        return 2;
    }

    bine_gpu_image_setup_query_init(&setup_q);
    bine_gpu_image_setup_result_init(&setup_r);
    setup_q.resolved_format = 37u; /* VK_FORMAT_R8G8B8A8_UNORM */
    setup_q.dcc_rt = 1u;
    if (api->compute_image_setup(&setup_q, &setup_r) != 0 || setup_r.view_format_count != 2u) {
        return 3;
    }

    bine_gpu_tex_replace_key_init(&tr_key);
    {
        const uint8_t payload[8] = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u};
        api->tex_replace_make_key(37u, 64u, 64u, payload, sizeof(payload), &tr_key);
    }
    if (tr_key.hash == 0ull || api->tex_replace_format_stem(&tr_key, stem, sizeof(stem)) == 0u) {
        return 4;
    }

    return 0;
}
