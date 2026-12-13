// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "render/gpl_pipeline_cache.h"

#include <cstring>
#include <string>
#include <system_error>

#include <xxhash.h>

#include "common/io_file.h"

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace BineCore::Render {

namespace {

constexpr u32 GplPipelinesMagic = 0x504C5047u; // "GPLP"
constexpr u32 GplPipelinesVersion = 2u;
constexpr u32 kGplCacheHeaderFlagsMask =
    static_cast<u32>(BINE_GPU_GPL_CACHE_FLAG_DYNAMIC_TOPOLOGY) |
    static_cast<u32>(BINE_GPU_GPL_CACHE_FLAG_EDS3_PRE_RASTER) |
    static_cast<u32>(BINE_GPU_GPL_CACHE_FLAG_FS_DYNAMIC_SPEC);

#pragma pack(push, 1)
struct GplPipelinesHeader {
    u32 magic = GplPipelinesMagic;
    u32 version = GplPipelinesVersion;
    u32 v2_module_version = 0;
    u32 reserved = 0;
    u64 translator_hash = 0;
    u64 ready_flags = 0;
    u64 game_scan_fingerprint = 0;
    u32 entry_count = 0;
    u32 payload_hash_lo = 0;
};

struct DiskPipelineEntry {
    u32 vi_topology = 0;
    u8 vi_primitive_restart = 0;
    u8 vi_dynamic_state = 1;
    u8 vi_dynamic_topology = 0;
    u8 pad0 = 0;

    u64 pr_vs_hash = 0;
    u64 pr_gs_hash = 0;
    u64 pr_tcs_hash = 0;
    u64 pr_tes_hash = 0;
    u32 pr_polygon_mode = 0;
    u32 pr_provoking_vertex = 0;
    u32 pr_patch_control_points = 0;
    u8 pr_negative_one_to_one = 0;
    u8 pr_depth_clip_enable = 1;
    u8 pr_depth_clamp_enable = 0;
    u8 pad1 = 0;
    u64 vs_pgm_hash = 0;
    u64 vs_stage_state_hash = 0;
    u32 vs_subgroup_size = 64;
    u32 pad2 = 0;

    u64 fs_hash = 0;
    u64 fs_color_spec_hash = 0;
    u32 fs_rasterization_samples = 1;
    u8 fs_sample_shading_enable = 0;
    u8 fs_has_spec_constants = 0;
    u16 pad3 = 0;
    u64 fs_pgm_hash = 0;
    u64 fs_stage_state_hash = 0;
    u32 fs_subgroup_size = 64;
    u32 pad4 = 0;
    u32 fs_spec_values[kGplMaxSpecConstants]{};

    u32 fo_num_color_attachments = 0;
    u32 fo_color_formats[kGplMaxColorAttachments]{};
    u32 fo_depth_format = 0;
    u32 fo_stencil_format = 0;
    u32 fo_rasterization_samples = 1;
    u8 fo_sample_shading_enable = 0;
    u8 fo_logic_op_enable = 0;
    u8 fo_mixed_depth_samples = 0;
    u8 pad5 = 0;
    u32 fo_logic_op = 0;
    u32 fo_depth_samples = 1;
    u32 fo_color_samples[kGplMaxColorAttachments]{};
    u64 fo_blend_hash = 0;
    struct DiskBlend {
        u8 blend_enable = 0;
        u8 pad[3]{};
        u32 src_color = 0;
        u32 dst_color = 0;
        u32 color_op = 0;
        u32 src_alpha = 0;
        u32 dst_alpha = 0;
        u32 alpha_op = 0;
        u32 write_mask = 0;
    } fo_blend[kGplMaxColorAttachments]{};
};
#pragma pack(pop)
static_assert(sizeof(GplPipelinesHeader) == 48);

DiskPipelineEntry ToDisk(const BineGpuGplPipelineStateEntry& in) noexcept {
    DiskPipelineEntry d{};
    d.vi_topology = in.vi_key.topology;
    d.vi_primitive_restart = in.vi_key.primitive_restart_enable != 0 ? 1 : 0;
    d.vi_dynamic_state = in.vi_key.vertex_input_dynamic_state != 0 ? 1 : 0;
    d.vi_dynamic_topology = in.vi_key.dynamic_topology != 0 ? 1 : 0;

    d.pr_vs_hash = in.pr_key.vs_hash;
    d.pr_gs_hash = in.pr_key.gs_hash;
    d.pr_tcs_hash = in.pr_key.tcs_hash;
    d.pr_tes_hash = in.pr_key.tes_hash;
    d.pr_polygon_mode = in.pr_key.polygon_mode;
    d.pr_provoking_vertex = in.pr_key.provoking_vertex;
    d.pr_patch_control_points = in.pr_key.patch_control_points;
    d.pr_negative_one_to_one = in.pr_key.negative_one_to_one != 0 ? 1 : 0;
    d.pr_depth_clip_enable = in.pr_key.depth_clip_enable != 0 ? 1 : 0;
    d.pr_depth_clamp_enable = in.pr_key.depth_clamp_enable != 0 ? 1 : 0;
    d.vs_pgm_hash = in.vs_pgm_hash;
    d.vs_stage_state_hash = in.vs_stage_state_hash;
    d.vs_subgroup_size = in.vs_subgroup_size;

    const bool has_fs_spec = (in.fs_key.has_spec_constants != 0);
    d.fs_hash = in.fs_key.fs_hash;
    d.fs_color_spec_hash = has_fs_spec ? in.fs_key.color_spec_hash : 0ull;
    d.fs_rasterization_samples = in.fs_key.rasterization_samples;
    d.fs_sample_shading_enable = in.fs_key.sample_shading_enable != 0 ? 1 : 0;
    d.fs_has_spec_constants = has_fs_spec ? 1 : 0;
    d.fs_pgm_hash = in.fs_pgm_hash;
    d.fs_stage_state_hash = in.fs_stage_state_hash;
    d.fs_subgroup_size = in.fs_subgroup_size;
    if (has_fs_spec) {
        std::memcpy(d.fs_spec_values, in.fs_spec_values, sizeof(d.fs_spec_values));
    } else {
        std::memset(d.fs_spec_values, 0, sizeof(d.fs_spec_values));
    }

    d.fo_num_color_attachments = in.fo_key.num_color_attachments;
    for (u32 i = 0; i < kGplMaxColorAttachments; ++i) {
        d.fo_color_formats[i] = in.fo_key.color_formats[i];
        d.fo_color_samples[i] = in.fo_desc.color_samples[i];
        const auto& b = in.fo_desc.blend_attachments[i];
        d.fo_blend[i].blend_enable = b.blend_enable != 0 ? 1 : 0;
        d.fo_blend[i].src_color = b.src_color_blend_factor;
        d.fo_blend[i].dst_color = b.dst_color_blend_factor;
        d.fo_blend[i].color_op = b.color_blend_op;
        d.fo_blend[i].src_alpha = b.src_alpha_blend_factor;
        d.fo_blend[i].dst_alpha = b.dst_alpha_blend_factor;
        d.fo_blend[i].alpha_op = b.alpha_blend_op;
        d.fo_blend[i].write_mask = b.color_write_mask;
    }
    d.fo_depth_format = in.fo_key.depth_format;
    d.fo_stencil_format = in.fo_key.stencil_format;
    d.fo_rasterization_samples = in.fo_key.rasterization_samples;
    d.fo_sample_shading_enable = in.fo_key.sample_shading_enable != 0 ? 1 : 0;
    d.fo_logic_op_enable = in.fo_desc.logic_op_enable != 0 ? 1 : 0;
    d.fo_mixed_depth_samples = in.fo_desc.mixed_depth_samples != 0 ? 1 : 0;
    d.fo_logic_op = in.fo_desc.logic_op;
    d.fo_depth_samples = in.fo_desc.depth_samples;
    d.fo_blend_hash = in.fo_key.blend_hash;
    return d;
}

BineGpuGplPipelineStateEntry FromDisk(const DiskPipelineEntry& d) noexcept {
    BineGpuGplPipelineStateEntry out{};
    bine_gpu_gpl_pipeline_state_entry_init(&out);

    out.vi_key.topology = d.vi_topology;
    out.vi_key.primitive_restart_enable = d.vi_primitive_restart != 0 ? 1u : 0u;
    out.vi_key.vertex_input_dynamic_state = d.vi_dynamic_state != 0 ? 1u : 0u;
    out.vi_key.dynamic_topology = d.vi_dynamic_topology != 0 ? 1u : 0u;

    out.pr_key.vs_hash = d.pr_vs_hash;
    out.pr_key.gs_hash = d.pr_gs_hash;
    out.pr_key.tcs_hash = d.pr_tcs_hash;
    out.pr_key.tes_hash = d.pr_tes_hash;
    out.pr_key.polygon_mode = d.pr_polygon_mode;
    out.pr_key.provoking_vertex = d.pr_provoking_vertex;
    out.pr_key.patch_control_points = d.pr_patch_control_points;
    out.pr_key.negative_one_to_one = d.pr_negative_one_to_one != 0 ? 1u : 0u;
    out.pr_key.depth_clip_enable = d.pr_depth_clip_enable != 0 ? 1u : 0u;
    out.pr_key.depth_clamp_enable = d.pr_depth_clamp_enable != 0 ? 1u : 0u;
    out.vs_pgm_hash = d.vs_pgm_hash;
    out.vs_stage_state_hash = d.vs_stage_state_hash;
    out.vs_subgroup_size = d.vs_subgroup_size;

    const bool has_fs_spec = (d.fs_has_spec_constants != 0);
    out.fs_key.fs_hash = d.fs_hash;
    out.fs_key.color_spec_hash = has_fs_spec ? d.fs_color_spec_hash : 0ull;
    out.fs_key.rasterization_samples =
        d.fs_rasterization_samples != 0u ? d.fs_rasterization_samples : 1u;
    out.fs_key.sample_shading_enable = d.fs_sample_shading_enable != 0 ? 1u : 0u;
    out.fs_key.has_spec_constants = has_fs_spec ? 1u : 0u;
    out.fs_pgm_hash = d.fs_pgm_hash;
    out.fs_stage_state_hash = d.fs_stage_state_hash;
    out.fs_subgroup_size = d.fs_subgroup_size;
    if (has_fs_spec) {
        std::memcpy(out.fs_spec_values, d.fs_spec_values, sizeof(out.fs_spec_values));
    } else {
        std::memset(out.fs_spec_values, 0, sizeof(out.fs_spec_values));
    }

    out.fo_key.num_color_attachments = d.fo_num_color_attachments;
    for (u32 i = 0; i < kGplMaxColorAttachments; ++i) {
        out.fo_key.color_formats[i] = d.fo_color_formats[i];
        out.fo_desc.color_samples[i] = d.fo_color_samples[i] != 0u ? d.fo_color_samples[i] : 1u;
        auto& b = out.fo_desc.blend_attachments[i];
        b.blend_enable = d.fo_blend[i].blend_enable != 0 ? 1u : 0u;
        b.src_color_blend_factor = d.fo_blend[i].src_color;
        b.dst_color_blend_factor = d.fo_blend[i].dst_color;
        b.color_blend_op = d.fo_blend[i].color_op;
        b.src_alpha_blend_factor = d.fo_blend[i].src_alpha;
        b.dst_alpha_blend_factor = d.fo_blend[i].dst_alpha;
        b.alpha_blend_op = d.fo_blend[i].alpha_op;
        b.color_write_mask = d.fo_blend[i].write_mask;
    }
    out.fo_key.depth_format = d.fo_depth_format;
    out.fo_key.stencil_format = d.fo_stencil_format;
    out.fo_key.rasterization_samples =
        d.fo_rasterization_samples != 0u ? d.fo_rasterization_samples : 1u;
    out.fo_key.sample_shading_enable = d.fo_sample_shading_enable != 0 ? 1u : 0u;
    out.fo_desc.logic_op_enable = d.fo_logic_op_enable != 0 ? 1u : 0u;
    out.fo_desc.mixed_depth_samples = d.fo_mixed_depth_samples != 0 ? 1u : 0u;
    out.fo_desc.logic_op = d.fo_logic_op;
    out.fo_desc.depth_samples = d.fo_depth_samples != 0u ? d.fo_depth_samples : 1u;
    out.fo_key.blend_hash = d.fo_blend_hash;
    return out;
}

bool HeaderMatches(const GplPipelinesHeader& h, const BineGpuGplCacheKey& key) noexcept {
    if (h.magic != GplPipelinesMagic || h.version != GplPipelinesVersion) {
        return false;
    }
    if ((h.reserved & kGplCacheHeaderFlagsMask) != (key.header_flags & kGplCacheHeaderFlagsMask)) {
        return false;
    }
    if (h.v2_module_version != key.v2_module_version ||
        h.translator_hash != key.translator_hash ||
        h.ready_flags != key.ready_flags) {
        return false;
    }
    if (key.game_scan_fingerprint != 0 && h.game_scan_fingerprint != 0 &&
        h.game_scan_fingerprint != key.game_scan_fingerprint) {
        return false;
    }
    return true;
}

bool WriteSnapshot(const std::filesystem::path& path, const BineGpuGplCacheKey& key,
                   const std::vector<BineGpuGplPipelineStateEntry>& entries) {
    if (path.empty()) {
        return false;
    }
    std::error_code ec;
    if (!path.parent_path().empty()) {
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return false;
        }
    }

    const bool eds3 =
        (key.header_flags & static_cast<u32>(BINE_GPU_GPL_CACHE_FLAG_EDS3_PRE_RASTER)) != 0u;
    std::vector<DiskPipelineEntry> disk_entries;
    disk_entries.reserve(entries.size());
    for (const auto& e : entries) {
        BineGpuGplPipelineStateEntry norm = e;
        if (eds3) {
            bine_gpu_gpl_pre_raster_key_normalize_eds3(&norm.pr_key);
        }
        disk_entries.push_back(ToDisk(norm));
    }

    GplPipelinesHeader header{};
    header.reserved = key.header_flags & kGplCacheHeaderFlagsMask;
    header.v2_module_version = key.v2_module_version;
    header.translator_hash = key.translator_hash;
    header.ready_flags = key.ready_flags;
    header.game_scan_fingerprint = key.game_scan_fingerprint;
    header.entry_count = static_cast<u32>(disk_entries.size());
    header.payload_hash_lo =
        disk_entries.empty()
            ? 0u
            : static_cast<u32>(XXH3_64bits(disk_entries.data(),
                                           disk_entries.size() * sizeof(DiskPipelineEntry)));

    std::vector<u8> bytes(sizeof(header) + disk_entries.size() * sizeof(DiskPipelineEntry));
    std::memcpy(bytes.data(), &header, sizeof(header));
    if (!disk_entries.empty()) {
        std::memcpy(bytes.data() + sizeof(header), disk_entries.data(),
                    disk_entries.size() * sizeof(DiskPipelineEntry));
    }

#ifdef _WIN32
    const unsigned long pid = static_cast<unsigned long>(_getpid());
#else
    const unsigned long pid = static_cast<unsigned long>(getpid());
#endif
    std::filesystem::path tmp = path;
    tmp += ".tmp." + std::to_string(pid);

    bool ok = false;
    {
        const Common::FS::IOFile file{tmp, Common::FS::FileAccessMode::Create};
        ok = file.IsOpen() && file.Write(bytes) == bytes.size();
    }
    if (!ok) {
        std::filesystem::remove(tmp, ec);
        return false;
    }
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        return false;
    }
    return true;
}

} // namespace

GplPipelineStateCache& GplPipelineStateCache::Global() noexcept {
    static GplPipelineStateCache instance;
    return instance;
}

GplFullPipelineKey GplPipelineStateCache::MakeDedupKey(
    const BineGpuGplPipelineStateEntry& entry) noexcept {
    GplFullPipelineKey k{
        .vi = ToInternalViKey(entry.vi_key),
        .pr = ToInternalPrKey(entry.pr_key),
        .fs = ToInternalFsKey(entry.fs_key),
        .fo = ToInternalFoKey(entry.fo_key),
    };
    k.pr.layout_bits = 0;
    k.fs.layout_bits = 0;
    return k;
}

bool GplPipelineStateCache::Load(const std::filesystem::path& path,
                                 const BineGpuGplCacheKey& expected_key) {
    std::lock_guard lock{mutex_};
    entries_.clear();
    seen_.clear();
    generation_ = 0;
    dirty_ = false;

    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        return false;
    }
    const Common::FS::IOFile file{path, Common::FS::FileAccessMode::Read};
    if (!file.IsOpen()) {
        return false;
    }
    const u64 file_size = file.GetSize();
    if (file_size < sizeof(GplPipelinesHeader) || file_size > (256ull << 20)) {
        return false;
    }
    std::vector<u8> bytes(static_cast<std::size_t>(file_size));
    if (file.Read(bytes) != bytes.size()) {
        return false;
    }
    GplPipelinesHeader header{};
    std::memcpy(&header, bytes.data(), sizeof(header));
    if (!HeaderMatches(header, expected_key)) {
        return false;
    }
    const u64 expected_payload_bytes = u64(header.entry_count) * sizeof(DiskPipelineEntry);
    if (sizeof(GplPipelinesHeader) + expected_payload_bytes != file_size) {
        return false;
    }
    std::vector<DiskPipelineEntry> disk_entries(header.entry_count);
    if (!disk_entries.empty()) {
        std::memcpy(disk_entries.data(), bytes.data() + sizeof(GplPipelinesHeader),
                    expected_payload_bytes);
    }
    const u32 actual_hash =
        disk_entries.empty()
            ? 0u
            : static_cast<u32>(XXH3_64bits(disk_entries.data(),
                                           disk_entries.size() * sizeof(DiskPipelineEntry)));
    if (actual_hash != header.payload_hash_lo) {
        return false;
    }

    entries_.reserve(disk_entries.size());
    seen_.reserve(disk_entries.size());
    const bool dyn_fs_spec =
        (expected_key.header_flags & BINE_GPU_GPL_CACHE_FLAG_FS_DYNAMIC_SPEC) != 0u;
    for (const auto& d : disk_entries) {
        BineGpuGplPipelineStateEntry entry = FromDisk(d);
        if (dyn_fs_spec || entry.fs_key.has_spec_constants == 0u) {
            bine_gpu_gpl_fragment_shader_key_clear_spec(&entry.fs_key);
            std::memset(entry.fs_spec_values, 0, sizeof(entry.fs_spec_values));
        }
        const GplFullPipelineKey dk = MakeDedupKey(entry);
        if (seen_.insert(dk).second) {
            entries_.push_back(entry);
        }
    }
    return true;
}

bool GplPipelineStateCache::Save(const std::filesystem::path& path,
                                 const BineGpuGplCacheKey& key) const {
    std::vector<BineGpuGplPipelineStateEntry> snapshot;
    {
        std::lock_guard lock{mutex_};
        snapshot = entries_;
    }
    std::lock_guard save_lock{save_mutex_};
    return WriteSnapshot(path, key, snapshot);
}

bool GplPipelineStateCache::SaveIfDirty(const std::filesystem::path& path,
                                        const BineGpuGplCacheKey& key) {
    std::vector<BineGpuGplPipelineStateEntry> snapshot;
    u64 snap_gen = 0;
    {
        std::lock_guard lock{mutex_};
        if (!dirty_) {
            return true;
        }
        snapshot = entries_;
        snap_gen = generation_;
    }
    std::lock_guard save_lock{save_mutex_};
    if (!WriteSnapshot(path, key, snapshot)) {
        return false;
    }
    std::lock_guard lock{mutex_};
    if (generation_ == snap_gen) {
        dirty_ = false;
    }
    return true;
}

bool GplPipelineStateCache::RecordPipeline(const BineGpuGplPipelineStateEntry& entry_in) {
    BineGpuGplPipelineStateEntry entry = entry_in;
    entry.struct_size = static_cast<uint32_t>(sizeof(entry));
    entry.abi_version = BINE_GPU_RENDER_ABI_VERSION;
    entry.pr_key.layout = BineGpuVkPipelineLayout{};
    entry.fs_key.layout = BineGpuVkPipelineLayout{};
    if (entry.fs_key.has_spec_constants == 0u) {
        bine_gpu_gpl_fragment_shader_key_clear_spec(&entry.fs_key);
        std::memset(entry.fs_spec_values, 0, sizeof(entry.fs_spec_values));
    }

    const GplFullPipelineKey dk = MakeDedupKey(entry);
    std::lock_guard lock{mutex_};
    if (!seen_.insert(dk).second) {
        return false;
    }
    entries_.push_back(entry);
    ++generation_;
    dirty_ = true;
    return true;
}

void GplPipelineStateCache::ForEach(BineGpuGplPipelineEntryVisitFn visit_fn,
                                    void* user_data) const {
    if (visit_fn == nullptr) {
        return;
    }
    std::vector<BineGpuGplPipelineStateEntry> snapshot;
    {
        std::lock_guard lock{mutex_};
        snapshot = entries_;
    }
    for (const auto& entry : snapshot) {
        visit_fn(user_data, &entry);
    }
}

std::size_t GplPipelineStateCache::Count() const {
    std::lock_guard lock{mutex_};
    return entries_.size();
}

bool GplPipelineStateCache::IsDirty() const {
    std::lock_guard lock{mutex_};
    return dirty_;
}

void GplPipelineStateCache::Clear() {
    std::lock_guard lock{mutex_};
    entries_.clear();
    seen_.clear();
    ++generation_;
    dirty_ = false;
}

} // namespace BineCore::Render
