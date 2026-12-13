// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>

#include "bine/gpu_render_abi.h"
#include "render/gpl_pipeline_cache.h"
#include "render/pipeline_gpl.h"

int main() {
    using namespace BineCore::Render;

    BineGpuGplPreRasterKey raw_a{};
    bine_gpu_gpl_pre_raster_key_init(&raw_a);
    raw_a.vs_hash = 0xABCDEF0123456789ULL;
    raw_a.gs_hash = 0x1111222233334444ULL;
    raw_a.layout = reinterpret_cast<BineGpuVkPipelineLayout>(static_cast<uintptr_t>(0x77770000u));
    raw_a.patch_control_points = 3u;

    BineGpuGplPreRasterKey raw_b = raw_a;
    raw_b.polygon_mode = 1u;
    raw_b.provoking_vertex = 1u;
    raw_b.negative_one_to_one = 1u;
    raw_b.depth_clip_enable = 0u;
    raw_b.depth_clamp_enable = 1u;

    assert(!(ToInternalPrKey(raw_a, false) == ToInternalPrKey(raw_b, false)));
    assert(GplPreRasterKeyHash{}(ToInternalPrKey(raw_a, false)) !=
           GplPreRasterKeyHash{}(ToInternalPrKey(raw_b, false)));

    const GplPreRasterKey eds3_a = ToInternalPrKey(raw_a, true);
    const GplPreRasterKey eds3_b = ToInternalPrKey(raw_b, true);
    assert(eds3_a == eds3_b);
    assert(GplPreRasterKeyHash{}(eds3_a) == GplPreRasterKeyHash{}(eds3_b));

    BineGpuGplPreRasterKey diff_vs = raw_b;
    diff_vs.vs_hash ^= 1ULL;
    assert(!(ToInternalPrKey(diff_vs, true) == eds3_a));

    BineGpuGplPreRasterKey diff_patch = raw_b;
    diff_patch.patch_control_points = 4u;
    assert(!(ToInternalPrKey(diff_patch, true) == eds3_a));

    const auto tmp_dir = std::filesystem::temp_directory_path() / "bine_test_pipeline_gpl_eds3";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);
    const auto cache_file = tmp_dir / "gpl_pipelines.bin";

    BineGpuGplCacheKey key_eds3{};
    bine_gpu_gpl_cache_key_init(&key_eds3);
    key_eds3.v2_module_version = 48u;
    key_eds3.header_flags =
        BINE_GPU_GPL_CACHE_FLAG_DYNAMIC_TOPOLOGY | BINE_GPU_GPL_CACHE_FLAG_EDS3_PRE_RASTER;
    key_eds3.translator_hash = 0x1122334455667788ULL;

    GplPipelineStateCache cache_out;
    BineGpuGplPipelineStateEntry entry{};
    bine_gpu_gpl_pipeline_state_entry_init(&entry);
    entry.pr_key = raw_b;
    assert(cache_out.RecordPipeline(entry));
    assert(cache_out.SaveIfDirty(cache_file, key_eds3));

    BineGpuGplCacheKey key_no_eds3 = key_eds3;
    key_no_eds3.header_flags = BINE_GPU_GPL_CACHE_FLAG_DYNAMIC_TOPOLOGY;
    GplPipelineStateCache cache_mismatch;
    assert(!cache_mismatch.Load(cache_file, key_no_eds3));

    GplPipelineStateCache cache_in;
    assert(cache_in.Load(cache_file, key_eds3));
    uint32_t visited = 0u;
    cache_in.ForEach(
        [](void* ud, const BineGpuGplPipelineStateEntry* e) {
            assert(e->pr_key.polygon_mode == BINE_GPU_GPL_CANONICAL_POLYGON_MODE);
            assert(e->pr_key.provoking_vertex == BINE_GPU_GPL_CANONICAL_PROVOKING_VERTEX);
            assert(e->pr_key.negative_one_to_one == BINE_GPU_GPL_CANONICAL_NEG_ONE_TO_ONE);
            assert(e->pr_key.depth_clip_enable == BINE_GPU_GPL_CANONICAL_DEPTH_CLIP_ENABLE);
            assert(e->pr_key.depth_clamp_enable == BINE_GPU_GPL_CANONICAL_DEPTH_CLAMP_ENABLE);
            ++(*static_cast<uint32_t*>(ud));
        },
        &visited);
    assert(visited == 1u);

    {
        std::fstream fs(cache_file, std::ios::in | std::ios::out | std::ios::binary);
        const uint32_t old_v1 = 1u;
        fs.seekp(4);
        fs.write(reinterpret_cast<const char*>(&old_v1), sizeof(old_v1));
    }
    assert(!cache_mismatch.Load(cache_file, key_eds3));
    std::filesystem::remove_all(tmp_dir, ec);
    std::printf("bine test_pipeline_gpl: PASS\n");
    return 0;
}
