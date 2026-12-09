/* SPDX-FileCopyrightText: Copyright 2026 bine contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later
 *
 * Strict `-std=c99 -pedantic` translation unit linked into `test_gpu_vulkan_abi` to guarantee
 * `include/bine/gpu_vulkan_abi.h` and `include/bine/sdk.h` compile and call into `BineCore`
 * from pure ISO C99 without C++ extensions.
 */
#include <bine/sdk.h>
#include <bine/gpu_vulkan_abi.h>

int bine_test_gpu_vulkan_abi_from_c99(void) {
    const BineGpuVulkanApi *api = bine_gpu_vulkan_get_api();
    BineVkInstanceConfig inst_cfg;
    BineVkDeviceCaps caps;
    BineVkTimelineConfig tl_cfg;
    BineVkStagingPoolConfig stg_cfg;
    BineVkSwapchainConfig sc_cfg;
    BineVkAccessTrackerHandle tracker = NULL;

    if (!bine_gpu_vulkan_api_usable(api)) {
        return 1;
    }

    bine_vk_instance_config_init(&inst_cfg);
    bine_vk_device_caps_init(&caps);
    bine_vk_timeline_config_init(&tl_cfg);
    bine_vk_staging_pool_config_init(&stg_cfg);
    bine_vk_swapchain_config_init(&sc_cfg);

    if (inst_cfg.struct_size != 272u || caps.struct_size != 512u || tl_cfg.struct_size != 56u ||
        stg_cfg.struct_size != 56u || sc_cfg.struct_size != 136u || api->struct_size != 520u) {
        return 2;
    }

    if (api->access_tracker_create(&tracker) != 0 || tracker == NULL) {
        return 3;
    }
    if (api->access_tracker_empty(tracker) != 1) {
        api->access_tracker_destroy(tracker);
        return 4;
    }
    api->access_tracker_insert(tracker, 7u, 100u, 199u, (uint32_t)BINE_VK_ACCESS_WRITE);
    api->access_tracker_insert(tracker, 7u, 200u, 299u, (uint32_t)BINE_VK_ACCESS_WRITE);
    if (api->access_tracker_overlaps(tracker, 7u, 150u, 250u, (uint32_t)BINE_VK_ACCESS_WRITE) !=
            1 ||
        api->access_tracker_overlaps(tracker, 7u, 150u, 250u, (uint32_t)BINE_VK_ACCESS_READ) != 0) {
        api->access_tracker_destroy(tracker);
        return 5;
    }
    api->access_tracker_clear(tracker);
    if (api->access_tracker_empty(tracker) != 1) {
        api->access_tracker_destroy(tracker);
        return 6;
    }
    api->access_tracker_destroy(tracker);
    return 0;
}
