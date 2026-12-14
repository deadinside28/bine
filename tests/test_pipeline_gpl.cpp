// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>

#include "bine/gpu_render_abi.h"
#include "render/gpl_pipeline_cache.h"
#include "render/gpl_spirv_cache.h"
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

    // Verify GplSpirvMappedReader (mmap and pread fallback) matches LoadOwned bit-for-bit.
    {
        const std::filesystem::path spv_file = tmp_dir / "gpl_spirv_cache.bin";
        BineCore::Render::GplSpirvOwnedEntry vs{};
        vs.stage = BineCore::Render::GplSpirvOwnedEntry::StageVertex;
        vs.pgm_hash = 0xAAA1ULL;
        vs.stage_state_hash = 0xBBB2ULL;
        vs.subgroup_size = 64u;
        vs.spirv = {0x07230203u, 0x00010500u, 11u, 22u, 33u};

        BineCore::Render::GplSpirvOwnedEntry ps{};
        ps.stage = BineCore::Render::GplSpirvOwnedEntry::StageFragment;
        ps.sample_shading_enable = true;
        ps.has_spec_constants = true;
        ps.pgm_hash = 0xCCC3ULL;
        ps.stage_state_hash = 0xDDD4ULL;
        ps.subgroup_size = 32u;
        ps.spec_values[0] = 42u;
        ps.spec_values[55] = 99u;
        ps.spirv = {0x07230203u, 0x00010500u, 44u, 55u, 66u, 77u};

        const std::vector<BineCore::Render::GplSpirvOwnedEntry> to_save{vs, ps};
        assert(BineCore::Render::GplSpirvCache::SaveOwned(spv_file, key_eds3, to_save));

        std::vector<BineCore::Render::GplSpirvOwnedEntry> full_loaded;
        assert(BineCore::Render::GplSpirvCache::LoadOwned(spv_file, key_eds3, full_loaded));
        assert(full_loaded.size() == 2u);

        for (const bool use_mmap : {true, false}) {
            BineCore::Render::GplSpirvMappedReader reader;
            assert(reader.Open(spv_file, key_eds3, use_mmap));
            assert(reader.EntryCount() == 2u);
            std::vector<uint32_t> scratch;
            BineCore::Render::GplSpirvEntryView view{};
            assert(reader.Lookup(vs.stage, vs.pgm_hash, vs.stage_state_hash, vs.subgroup_size,
                                 view, scratch));
            assert(view.spirv.size() == full_loaded[0].spirv.size());
            assert(std::equal(view.spirv.begin(), view.spirv.end(), full_loaded[0].spirv.begin()));

            assert(reader.Lookup(ps.stage, ps.pgm_hash, ps.stage_state_hash, ps.subgroup_size,
                                 view, scratch));
            assert(view.sample_shading_enable == full_loaded[1].sample_shading_enable);
            assert(view.has_spec_constants == full_loaded[1].has_spec_constants);
            assert(view.spec_values == full_loaded[1].spec_values);
            assert(view.spirv.size() == full_loaded[1].spirv.size());
            assert(std::equal(view.spirv.begin(), view.spirv.end(), full_loaded[1].spirv.begin()));

            assert(!reader.Lookup(ps.stage, 0x9999ULL, ps.stage_state_hash, ps.subgroup_size, view,
                                  scratch));
        }
    }

    std::filesystem::remove_all(tmp_dir, ec);
    std::printf("bine test_pipeline_gpl: PASS\n");
    return 0;
}
