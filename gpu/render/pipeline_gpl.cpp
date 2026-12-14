// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "render/pipeline_gpl.h"

#include <algorithm>
#include <chrono>
#include <cstring>

#ifndef _WIN32
#include <sys/resource.h>
#endif

#include <boost/container/static_vector.hpp>
#include <xxhash.h>

#include "vulkan/instance.h"
#include "vulkan/vk_assert.h"

namespace BineCore::Render {

namespace {

void MixHash(std::size_t& seed, u64 value) noexcept {
    seed ^= static_cast<std::size_t>(value) + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
}

template <typename Handle>
u64 HandleToU64(Handle h) noexcept {
    u64 bits = 0;
    std::memcpy(&bits, &h, std::min(sizeof(bits), sizeof(Handle)));
    return bits;
}

template <typename Array>
void DestroyShardMap(vk::Device device, Array& shards) {
    for (auto& shard : shards) {
        std::unique_lock lock(shard.mutex);
        for (const auto& [key, pipeline] : shard.map) {
            if (pipeline) {
                device.destroyPipeline(pipeline);
            }
        }
        shard.map.clear();
    }
}

vk::SampleCountFlagBits SafeSampleBits(u32 s) noexcept {
    return s != 0u ? static_cast<vk::SampleCountFlagBits>(s) : vk::SampleCountFlagBits::e1;
}

} // namespace

std::size_t GplVertexInputKeyHash::operator()(const GplVertexInputKey& key) const noexcept {
    std::size_t h = 0;
    MixHash(h, key.topology);
    MixHash(h, key.primitive_restart_enable ? 1ULL : 0ULL);
    MixHash(h, key.vertex_input_dynamic_state ? 1ULL : 0ULL);
    MixHash(h, key.dynamic_topology ? 1ULL : 0ULL);
    return h;
}

std::size_t GplPreRasterKeyHash::operator()(const GplPreRasterKey& key) const noexcept {
    std::size_t h = 0;
    MixHash(h, key.vs_hash);
    MixHash(h, key.gs_hash);
    MixHash(h, key.tcs_hash);
    MixHash(h, key.tes_hash);
    MixHash(h, key.layout_bits);
    MixHash(h, key.polygon_mode);
    MixHash(h, key.provoking_vertex);
    MixHash(h, key.patch_control_points);
    MixHash(h, (key.negative_one_to_one ? 1ULL : 0ULL) |
                   (key.depth_clip_enable ? 2ULL : 0ULL) |
                   (key.depth_clamp_enable ? 4ULL : 0ULL));
    return h;
}

std::size_t GplFragmentShaderKeyHash::operator()(const GplFragmentShaderKey& key) const noexcept {
    std::size_t h = 0;
    MixHash(h, key.fs_hash);
    MixHash(h, key.color_spec_hash);
    MixHash(h, key.layout_bits);
    MixHash(h, key.rasterization_samples);
    MixHash(h, (key.sample_shading_enable ? 1ULL : 0ULL) |
                   (key.has_spec_constants ? 2ULL : 0ULL));
    return h;
}

std::size_t GplFragmentOutputKeyHash::operator()(const GplFragmentOutputKey& key) const noexcept {
    std::size_t h = 0;
    MixHash(h, key.num_color_attachments);
    for (u32 i = 0; i < kGplMaxColorAttachments; ++i) {
        MixHash(h, key.color_formats[i]);
    }
    MixHash(h, key.depth_format);
    MixHash(h, key.stencil_format);
    MixHash(h, key.rasterization_samples);
    MixHash(h, key.sample_shading_enable ? 1ULL : 0ULL);
    MixHash(h, key.blend_hash);
    return h;
}

std::size_t GplFullPipelineKeyHash::operator()(const GplFullPipelineKey& key) const noexcept {
    std::size_t h = GplVertexInputKeyHash{}(key.vi);
    MixHash(h, GplPreRasterKeyHash{}(key.pr));
    MixHash(h, GplFragmentShaderKeyHash{}(key.fs));
    MixHash(h, GplFragmentOutputKeyHash{}(key.fo));
    return h;
}

GplVertexInputKey ToInternalViKey(const BineGpuGplVertexInputKey& k) noexcept {
    return GplVertexInputKey{
        .topology = k.topology,
        .primitive_restart_enable = static_cast<u8>(k.primitive_restart_enable != 0 ? 1 : 0),
        .vertex_input_dynamic_state = static_cast<u8>(k.vertex_input_dynamic_state != 0 ? 1 : 0),
        .dynamic_topology = static_cast<u8>(k.dynamic_topology != 0 ? 1 : 0),
    };
}

void NormalizePreRasterKeyEds3(GplPreRasterKey& key) noexcept {
    key.polygon_mode = BINE_GPU_GPL_CANONICAL_POLYGON_MODE;
    key.provoking_vertex = BINE_GPU_GPL_CANONICAL_PROVOKING_VERTEX;
    key.negative_one_to_one = static_cast<u8>(BINE_GPU_GPL_CANONICAL_NEG_ONE_TO_ONE);
    key.depth_clip_enable = static_cast<u8>(BINE_GPU_GPL_CANONICAL_DEPTH_CLIP_ENABLE);
    key.depth_clamp_enable = static_cast<u8>(BINE_GPU_GPL_CANONICAL_DEPTH_CLAMP_ENABLE);
}

GplPreRasterKey ToInternalPrKey(const BineGpuGplPreRasterKey& k, bool eds3_pre_raster) noexcept {
    GplPreRasterKey out{
        .vs_hash = k.vs_hash,
        .gs_hash = k.gs_hash,
        .tcs_hash = k.tcs_hash,
        .tes_hash = k.tes_hash,
        .layout_bits = HandleToU64(k.layout),
        .polygon_mode = k.polygon_mode,
        .provoking_vertex = k.provoking_vertex,
        .patch_control_points = k.patch_control_points,
        .negative_one_to_one = static_cast<u8>(k.negative_one_to_one != 0 ? 1 : 0),
        .depth_clip_enable = static_cast<u8>(k.depth_clip_enable != 0 ? 1 : 0),
        .depth_clamp_enable = static_cast<u8>(k.depth_clamp_enable != 0 ? 1 : 0),
    };
    if (eds3_pre_raster) {
        NormalizePreRasterKeyEds3(out);
    }
    return out;
}

GplFragmentShaderKey ToInternalFsKey(const BineGpuGplFragmentShaderKey& k) noexcept {
    const bool has_spec = (k.has_spec_constants != 0);
    return GplFragmentShaderKey{
        .fs_hash = k.fs_hash,
        .color_spec_hash = has_spec ? k.color_spec_hash : 0ull,
        .layout_bits = HandleToU64(k.layout),
        .rasterization_samples = k.rasterization_samples != 0u ? k.rasterization_samples : 1u,
        .sample_shading_enable = static_cast<u8>(k.sample_shading_enable != 0 ? 1 : 0),
        .has_spec_constants = static_cast<u8>(has_spec ? 1 : 0),
    };
}

GplFragmentOutputKey ToInternalFoKey(const BineGpuGplFragmentOutputKey& k) noexcept {
    GplFragmentOutputKey out{};
    out.num_color_attachments = k.num_color_attachments;
    for (u32 i = 0; i < kGplMaxColorAttachments; ++i) {
        out.color_formats[i] = k.color_formats[i];
    }
    out.depth_format = k.depth_format;
    out.stencil_format = k.stencil_format;
    out.rasterization_samples = k.rasterization_samples != 0u ? k.rasterization_samples : 1u;
    out.sample_shading_enable = static_cast<u8>(k.sample_shading_enable != 0 ? 1 : 0);
    out.blend_hash = k.blend_hash;
    return out;
}

GplFullPipelineKey ToInternalFullKey(const BineGpuGplFullPipelineKey& k) noexcept {
    return GplFullPipelineKey{
        .vi = ToInternalViKey(k.vi),
        .pr = ToInternalPrKey(k.pr),
        .fs = ToInternalFsKey(k.fs),
        .fo = ToInternalFoKey(k.fo),
    };
}

GplManager::PipelineCacheLockGuard::PipelineCacheLockGuard(const GplManager& s,
                                                           bool excl) noexcept
    : self{s}, exclusive{excl} {
    if (self.config_.lock_pipeline_cache_fn != nullptr) {
        try {
            self.config_.lock_pipeline_cache_fn(self.config_.user_data, exclusive ? 1 : 0);
        } catch (...) {
        }
    } else if (exclusive) {
        self.fallback_pcache_mutex_.lock();
    } else {
        self.fallback_pcache_mutex_.lock_shared();
    }
}

GplManager::PipelineCacheLockGuard::~PipelineCacheLockGuard() noexcept {
    if (self.config_.unlock_pipeline_cache_fn != nullptr) {
        try {
            self.config_.unlock_pipeline_cache_fn(self.config_.user_data, exclusive ? 1 : 0);
        } catch (...) {
        }
    } else if (exclusive) {
        self.fallback_pcache_mutex_.unlock();
    } else {
        self.fallback_pcache_mutex_.unlock_shared();
    }
}

GplManager::GplManager(const BineCore::Vulkan::Instance& instance, const BineGpuGplConfig& cfg)
    : instance_{instance}, config_{cfg} {
    config_.struct_size = static_cast<uint32_t>(sizeof(config_));
    config_.abi_version = BINE_GPU_RENDER_ABI_VERSION;
}

GplManager::~GplManager() {
    Shutdown();
}

bool GplManager::IsSupported() const noexcept {
    return instance_.IsGraphicsPipelineLibrarySupported();
}

void GplManager::EmitStat(BineGpuGplStatKind kind, u64 delta) const noexcept {
    if (config_.on_stat_fn != nullptr) {
        try {
            config_.on_stat_fn(config_.user_data, static_cast<uint32_t>(kind), delta);
        } catch (...) {
        }
    }
}

u64 GplManager::HashColorSpecConstants(const u32* values, u32 count) noexcept {
    if (values == nullptr || count == 0u) {
        std::array<u32, kGplMaxSpecConstants> zeros{};
        return XXH3_64bits(zeros.data(), zeros.size() * sizeof(u32));
    }
    const u32 clamped = std::min<u32>(count, kGplMaxSpecConstants);
    return XXH3_64bits(values, static_cast<std::size_t>(clamped) * sizeof(u32));
}

u64 GplManager::HashBlendState(const BineGpuGplFragmentOutputDesc& desc,
                               u32 num_color_attachments) noexcept {
    u64 h = 0;
    const u32 count = std::min<u32>(num_color_attachments, kGplMaxColorAttachments);
    for (u32 i = 0; i < count; ++i) {
        const auto& b = desc.blend_attachments[i];
        const u64 packed = (static_cast<u64>(b.blend_enable != 0 ? 1u : 0u) << 0) |
                           (static_cast<u64>(b.src_color_blend_factor) << 1) |
                           (static_cast<u64>(b.dst_color_blend_factor) << 7) |
                           (static_cast<u64>(b.color_blend_op) << 13) |
                           (static_cast<u64>(b.src_alpha_blend_factor) << 19) |
                           (static_cast<u64>(b.dst_alpha_blend_factor) << 25) |
                           (static_cast<u64>(b.alpha_blend_op) << 31) |
                           (static_cast<u64>(b.color_write_mask) << 37);
        h = XXH3_64bits_withSeed(&packed, sizeof(packed), h);
    }
    const u64 logic = (desc.logic_op_enable != 0 ? 1ULL : 0ULL) |
                      (static_cast<u64>(desc.logic_op) << 1);
    return XXH3_64bits_withSeed(&logic, sizeof(logic), h);
}

vk::PipelineCreateFlags GplManager::LibraryFlags() const noexcept {
    vk::PipelineCreateFlags flags = vk::PipelineCreateFlagBits::eLibraryKHR;
    if (RetainsLtoInfo()) {
        flags |= vk::PipelineCreateFlagBits::eRetainLinkTimeOptimizationInfoEXT;
    }
    return flags;
}

template <typename Key, typename Hash, typename Builder>
vk::Pipeline GplManager::GetOrCreateImpl(std::array<Shard<Key, Hash>, NumShards>& shards,
                                         const Key& key, const Hash& hasher,
                                         std::atomic<u64>& count_stat, std::atomic<u64>* hit_stat,
                                         std::atomic<u64>* miss_stat, int hit_stat_kind,
                                         int miss_stat_kind, Builder&& builder, bool* out_miss) {
    const std::size_t shard_idx = hasher(key) % NumShards;
    auto& shard = shards[shard_idx];
    {
        std::shared_lock lock(shard.mutex);
        if (const auto it = shard.map.find(key); it != shard.map.end()) {
            hits_.fetch_add(1u, std::memory_order_relaxed);
            EmitStat(BINE_GPU_GPL_STAT_LIB_HIT, 1ull);
            if (hit_stat != nullptr) {
                hit_stat->fetch_add(1u, std::memory_order_relaxed);
            }
            if (hit_stat_kind >= 0) {
                EmitStat(static_cast<BineGpuGplStatKind>(hit_stat_kind), 1ull);
            }
            if (out_miss != nullptr) {
                *out_miss = false;
            }
            return it->second;
        }
    }

    if (out_miss != nullptr) {
        *out_miss = true;
    }
    misses_.fetch_add(1u, std::memory_order_relaxed);
    EmitStat(BINE_GPU_GPL_STAT_LIB_MISS, 1ull);
    if (miss_stat != nullptr) {
        miss_stat->fetch_add(1u, std::memory_order_relaxed);
    }
    if (miss_stat_kind >= 0) {
        EmitStat(static_cast<BineGpuGplStatKind>(miss_stat_kind), 1ull);
    }
    vk::Pipeline created = builder();
    BINE_VK_ASSERT_MSG(created, "GplManager: failed to build GPL library");

    std::unique_lock lock(shard.mutex);
    const auto [it, inserted] = shard.map.emplace(key, created);
    if (!inserted) {
        instance_.GetDevice().destroyPipeline(created);
        return it->second;
    }
    count_stat.fetch_add(1u, std::memory_order_relaxed);
    return created;
}

vk::Pipeline GplManager::GetOrCreateVertexInput(const BineGpuGplVertexInputKey& key,
                                                vk::PipelineCache cache, bool* out_miss) {
    return GetOrCreateImpl(vi_shards_, ToInternalViKey(key), GplVertexInputKeyHash{}, vi_count_,
                           nullptr, nullptr, -1, -1,
                           [&] { return BuildVertexInput(key, cache); }, out_miss);
}

bool GplManager::IsEds3PreRasterEnabled() const noexcept {
    return bine_gpu_gpl_config_eds3_pre_raster_enabled(&config_) != 0 &&
           instance_.IsGplEds3Supported();
}

vk::Pipeline GplManager::GetOrCreatePreRaster(const BineGpuGplPreRasterKey& key,
                                              const BineGpuGplPreRasterDesc& desc,
                                              vk::PipelineCache cache, bool* out_miss) {
    const bool eds3 = IsEds3PreRasterEnabled();
    BineGpuGplPreRasterKey eff = key;
    if (eds3) {
        bine_gpu_gpl_pre_raster_key_normalize_eds3(&eff);
    }
    return GetOrCreateImpl(pre_raster_shards_, ToInternalPrKey(eff, eds3), GplPreRasterKeyHash{},
                           pre_raster_count_, &pre_raster_hits_, &pre_raster_misses_,
                           BINE_GPU_GPL_STAT_PRE_RASTER_HIT, BINE_GPU_GPL_STAT_PRE_RASTER_MISS,
                           [&] { return BuildPreRaster(eff, desc, cache); }, out_miss);
}

vk::Pipeline GplManager::GetOrCreateFragmentShader(const BineGpuGplFragmentShaderKey& key,
                                                   const BineGpuGplFragmentShaderDesc& desc,
                                                   vk::PipelineCache cache, bool* out_miss) {
    BineGpuGplFragmentShaderKey norm_key = key;
    if (UsesDynamicFsSpec() || norm_key.has_spec_constants == 0u) {
        bine_gpu_gpl_fragment_shader_key_clear_spec(&norm_key);
    }
    return GetOrCreateImpl(fs_shards_, ToInternalFsKey(norm_key), GplFragmentShaderKeyHash{},
                           fs_count_, &fs_hits_, &fs_misses_, BINE_GPU_GPL_STAT_FS_HIT,
                           BINE_GPU_GPL_STAT_FS_MISS,
                           [&] { return BuildFragmentShader(norm_key, desc, cache); }, out_miss);
}

vk::Pipeline GplManager::GetOrCreateFragmentOutput(const BineGpuGplFragmentOutputKey& key,
                                                   const BineGpuGplFragmentOutputDesc& desc,
                                                   vk::PipelineCache cache, bool* out_miss) {
    return GetOrCreateImpl(fo_shards_, ToInternalFoKey(key), GplFragmentOutputKeyHash{}, fo_count_,
                           nullptr, nullptr, -1, -1,
                           [&] { return BuildFragmentOutput(key, desc, cache); }, out_miss);
}

vk::Pipeline GplManager::BuildVertexInput(const BineGpuGplVertexInputKey& key,
                                          vk::PipelineCache cache) const {
    const vk::Device device = instance_.GetDevice();
    vk::GraphicsPipelineLibraryCreateInfoEXT gpl_info{};
    gpl_info.flags = vk::GraphicsPipelineLibraryFlagBitsEXT::eVertexInputInterface;

    vk::PipelineInputAssemblyStateCreateInfo ia_state{};
    ia_state.topology = static_cast<vk::PrimitiveTopology>(key.topology);
    ia_state.primitiveRestartEnable = key.primitive_restart_enable != 0;

    const vk::PipelineVertexInputStateCreateInfo empty_vi{};
    const bool dyn_vi =
        (key.vertex_input_dynamic_state != 0) && instance_.IsVertexInputDynamicState();
    boost::container::static_vector<vk::DynamicState, 4> dyn_states;
    dyn_states.push_back(vk::DynamicState::ePrimitiveRestartEnable);
    if (key.dynamic_topology != 0) {
        dyn_states.push_back(vk::DynamicState::ePrimitiveTopology);
    }
    if (dyn_vi) {
        dyn_states.push_back(vk::DynamicState::eVertexInputEXT);
    }
    vk::PipelineDynamicStateCreateInfo dyn_info{};
    dyn_info.dynamicStateCount = static_cast<u32>(dyn_states.size());
    dyn_info.pDynamicStates = dyn_states.data();

    vk::GraphicsPipelineCreateInfo gp_info{};
    gp_info.pNext = &gpl_info;
    gp_info.flags = LibraryFlags();
    gp_info.pVertexInputState = dyn_vi ? nullptr : &empty_vi;
    gp_info.pInputAssemblyState = &ia_state;
    gp_info.pDynamicState = &dyn_info;

    PipelineCacheLockGuard cache_lock{*this, instance_.IsValidationEnabled()};
    const auto [res, pipe] = device.createGraphicsPipeline(cache, gp_info);
    BINE_VK_ASSERT_MSG(res == vk::Result::eSuccess, "Failed to create VertexInput GPL library: {}",
                       vk::to_string(res));
    return pipe;
}

vk::Pipeline GplManager::BuildPreRaster(const BineGpuGplPreRasterKey& key,
                                        const BineGpuGplPreRasterDesc& desc,
                                        vk::PipelineCache cache) const {
    const vk::Device device = instance_.GetDevice();
    vk::GraphicsPipelineLibraryCreateInfoEXT gpl_info{};
    gpl_info.flags = vk::GraphicsPipelineLibraryFlagBitsEXT::ePreRasterizationShaders;

    boost::container::static_vector<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo, 4>
        subgroup_infos;
    boost::container::static_vector<vk::PipelineShaderStageCreateInfo, 4> stages;
    const auto add_stage = [&](vk::ShaderStageFlagBits stage, BineGpuVkShaderModule mod_raw,
                               u32 subgroup_size) {
        const vk::ShaderModule module{static_cast<VkShaderModule>(mod_raw)};
        if (!module) {
            return;
        }
        const void* pnext = nullptr;
        if (subgroup_size != 0u) {
            vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo sg{};
            sg.requiredSubgroupSize = subgroup_size;
            subgroup_infos.push_back(sg);
            pnext = &subgroup_infos.back();
        }
        vk::PipelineShaderStageCreateInfo st{};
        st.pNext = pnext;
        st.stage = stage;
        st.module = module;
        st.pName = "main";
        stages.push_back(st);
    };
    add_stage(vk::ShaderStageFlagBits::eVertex, desc.vs_module, desc.vs_subgroup_size);
    add_stage(vk::ShaderStageFlagBits::eTessellationControl, desc.tcs_module,
              desc.tcs_subgroup_size);
    add_stage(vk::ShaderStageFlagBits::eTessellationEvaluation, desc.tes_module,
              desc.tes_subgroup_size);
    add_stage(vk::ShaderStageFlagBits::eGeometry, desc.gs_module, desc.gs_subgroup_size);

    const bool eds3 = IsEds3PreRasterEnabled();
    const bool statics_ext =
        (config_.statics_ext_enabled & static_cast<u32>(BINE_GPU_GPL_CONFIG_STATICS_EXT)) != 0u;
    vk::PipelineViewportDepthClipControlCreateInfoEXT clip_ctrl{};
    clip_ctrl.negativeOneToOne = key.negative_one_to_one != 0;
    vk::PipelineViewportStateCreateInfo vp_state{};
    if (!eds3 && instance_.IsDepthClipControlSupported() &&
        !(statics_ext && instance_.IsDynamicDepthClipNegativeOneToOneSupported())) {
        vp_state.pNext = &clip_ctrl;
    }

    vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT provoking_info{};
    provoking_info.provokingVertexMode =
        static_cast<vk::ProvokingVertexModeEXT>(key.provoking_vertex);
    vk::PipelineRasterizationDepthClipStateCreateInfoEXT depth_clip_info{};
    depth_clip_info.depthClipEnable = key.depth_clip_enable != 0;
    void* raster_pnext = nullptr;
    if (!eds3 && instance_.IsProvokingVertexSupported()) {
        provoking_info.pNext = raster_pnext;
        raster_pnext = &provoking_info;
    }
    if (!eds3 && instance_.IsDepthClipEnableSupported() &&
        (!statics_ext || !instance_.IsDynamicDepthClipEnableSupported())) {
        depth_clip_info.pNext = raster_pnext;
        raster_pnext = &depth_clip_info;
    }

    vk::PipelineRasterizationStateCreateInfo rs_state{};
    rs_state.pNext = raster_pnext;
    rs_state.depthClampEnable = !eds3 && (key.depth_clamp_enable != 0);
    rs_state.polygonMode = eds3 ? vk::PolygonMode::eFill : static_cast<vk::PolygonMode>(key.polygon_mode);
    rs_state.lineWidth = 1.0f;

    const bool has_tess =
        static_cast<VkShaderModule>(desc.tcs_module) != VK_NULL_HANDLE ||
        static_cast<VkShaderModule>(desc.tes_module) != VK_NULL_HANDLE;
    vk::PipelineTessellationStateCreateInfo tess_state{};
    tess_state.patchControlPoints = key.patch_control_points > 0 ? key.patch_control_points : 3u;

    boost::container::static_vector<vk::DynamicState, 16> dyn_states = {
        vk::DynamicState::eViewportWithCount,
        vk::DynamicState::eScissorWithCount,
        vk::DynamicState::eCullMode,
        vk::DynamicState::eFrontFace,
        vk::DynamicState::eDepthBiasEnable,
        vk::DynamicState::eDepthBias,
        vk::DynamicState::eRasterizerDiscardEnable,
        vk::DynamicState::eLineWidth,
    };
    if (eds3) {
        dyn_states.push_back(vk::DynamicState::ePolygonModeEXT);
        dyn_states.push_back(vk::DynamicState::eDepthClampEnableEXT);
        dyn_states.push_back(vk::DynamicState::eDepthClipEnableEXT);
        dyn_states.push_back(vk::DynamicState::eDepthClipNegativeOneToOneEXT);
        dyn_states.push_back(vk::DynamicState::eProvokingVertexModeEXT);
    } else if (statics_ext) {
        if (instance_.IsDynamicDepthClipEnableSupported()) {
            dyn_states.push_back(vk::DynamicState::eDepthClipEnableEXT);
        }
        if (instance_.IsDynamicDepthClipNegativeOneToOneSupported()) {
            dyn_states.push_back(vk::DynamicState::eDepthClipNegativeOneToOneEXT);
        }
        if (instance_.IsDynamicDepthClampEnableSupported()) {
            dyn_states.push_back(vk::DynamicState::eDepthClampEnableEXT);
        }
    }
    vk::PipelineDynamicStateCreateInfo dyn_info{};
    dyn_info.dynamicStateCount = static_cast<u32>(dyn_states.size());
    dyn_info.pDynamicStates = dyn_states.data();

    vk::GraphicsPipelineCreateInfo gp_info{};
    gp_info.pNext = &gpl_info;
    gp_info.flags = LibraryFlags();
    gp_info.stageCount = static_cast<u32>(stages.size());
    gp_info.pStages = stages.data();
    gp_info.pTessellationState = has_tess ? &tess_state : nullptr;
    gp_info.pViewportState = &vp_state;
    gp_info.pRasterizationState = &rs_state;
    gp_info.pDynamicState = &dyn_info;
    gp_info.layout = vk::PipelineLayout{static_cast<VkPipelineLayout>(key.layout)};

    PipelineCacheLockGuard cache_lock{*this, instance_.IsValidationEnabled()};
    const auto [res, pipe] = device.createGraphicsPipeline(cache, gp_info);
    BINE_VK_ASSERT_MSG(res == vk::Result::eSuccess, "Failed to create PreRaster GPL library: {}",
                       vk::to_string(res));
    return pipe;
}

vk::Pipeline GplManager::BuildFragmentShader(const BineGpuGplFragmentShaderKey& key,
                                             const BineGpuGplFragmentShaderDesc& desc,
                                             vk::PipelineCache cache) const {
    BineGpuGplFragmentShaderKey norm_key = key;
    if (UsesDynamicFsSpec() || norm_key.has_spec_constants == 0u) {
        bine_gpu_gpl_fragment_shader_key_clear_spec(&norm_key);
    }
    const bool use_spec = (norm_key.has_spec_constants != 0u);
    const vk::Device device = instance_.GetDevice();
    vk::GraphicsPipelineLibraryCreateInfoEXT gpl_info{};
    gpl_info.flags = vk::GraphicsPipelineLibraryFlagBitsEXT::eFragmentShader;

    std::array<vk::SpecializationMapEntry, kGplMaxSpecConstants> spec_entries{};
    vk::SpecializationInfo spec_info{};
    if (use_spec) {
        for (u32 id = 0; id < kGplMaxSpecConstants; ++id) {
            spec_entries[id] =
                vk::SpecializationMapEntry{id, id * u32(sizeof(u32)), u32(sizeof(u32))};
        }
        spec_info.mapEntryCount = static_cast<u32>(spec_entries.size());
        spec_info.pMapEntries = spec_entries.data();
        spec_info.dataSize = kGplMaxSpecConstants * sizeof(u32);
        spec_info.pData = desc.spec_values;
    }

    vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup_info{};
    const void* stage_pnext = nullptr;
    if (desc.fs_subgroup_size != 0u) {
        subgroup_info.requiredSubgroupSize = desc.fs_subgroup_size;
        stage_pnext = &subgroup_info;
    }

    vk::PipelineShaderStageCreateInfo stage_info{};
    stage_info.pNext = stage_pnext;
    stage_info.stage = vk::ShaderStageFlagBits::eFragment;
    stage_info.module = vk::ShaderModule{static_cast<VkShaderModule>(desc.fs_module)};
    stage_info.pName = "main";
    stage_info.pSpecializationInfo = use_spec ? &spec_info : nullptr;

    vk::PipelineMultisampleStateCreateInfo ms_state{};
    ms_state.rasterizationSamples = SafeSampleBits(key.rasterization_samples);
    ms_state.sampleShadingEnable = key.sample_shading_enable != 0;
    const vk::PipelineDepthStencilStateCreateInfo ds_state{};

    boost::container::static_vector<vk::DynamicState, 12> dyn_states = {
        vk::DynamicState::eDepthTestEnable,
        vk::DynamicState::eDepthWriteEnable,
        vk::DynamicState::eDepthCompareOp,
        vk::DynamicState::eStencilTestEnable,
        vk::DynamicState::eStencilReference,
        vk::DynamicState::eStencilWriteMask,
        vk::DynamicState::eStencilCompareMask,
        vk::DynamicState::eStencilOp,
    };
    if (instance_.IsDepthBoundsSupported()) {
        dyn_states.push_back(vk::DynamicState::eDepthBounds);
        dyn_states.push_back(vk::DynamicState::eDepthBoundsTestEnable);
    }
    vk::PipelineDynamicStateCreateInfo dyn_info{};
    dyn_info.dynamicStateCount = static_cast<u32>(dyn_states.size());
    dyn_info.pDynamicStates = dyn_states.data();

    const bool has_fs = static_cast<bool>(stage_info.module);
    vk::GraphicsPipelineCreateInfo gp_info{};
    gp_info.pNext = &gpl_info;
    gp_info.flags = LibraryFlags();
    gp_info.stageCount = has_fs ? 1u : 0u;
    gp_info.pStages = has_fs ? &stage_info : nullptr;
    gp_info.pMultisampleState = &ms_state;
    gp_info.pDepthStencilState = &ds_state;
    gp_info.pDynamicState = &dyn_info;
    gp_info.layout = vk::PipelineLayout{static_cast<VkPipelineLayout>(key.layout)};

    PipelineCacheLockGuard cache_lock{*this, instance_.IsValidationEnabled()};
    const auto [res, pipe] = device.createGraphicsPipeline(cache, gp_info);
    BINE_VK_ASSERT_MSG(res == vk::Result::eSuccess,
                       "Failed to create FragmentShader GPL library: {}", vk::to_string(res));
    return pipe;
}

vk::Pipeline GplManager::BuildFragmentOutput(const BineGpuGplFragmentOutputKey& key,
                                             const BineGpuGplFragmentOutputDesc& desc,
                                             vk::PipelineCache cache) const {
    const vk::Device device = instance_.GetDevice();
    const u32 num_colors = std::min<u32>(key.num_color_attachments, kGplMaxColorAttachments);

    std::array<vk::Format, kGplMaxColorAttachments> color_formats{};
    std::array<vk::SampleCountFlagBits, kGplMaxColorAttachments> color_samples{};
    std::array<vk::PipelineColorBlendAttachmentState, kGplMaxColorAttachments> blends{};
    for (u32 i = 0; i < kGplMaxColorAttachments; ++i) {
        color_formats[i] = static_cast<vk::Format>(key.color_formats[i]);
        color_samples[i] = SafeSampleBits(desc.color_samples[i]);
        const auto& b = desc.blend_attachments[i];
        blends[i] = vk::PipelineColorBlendAttachmentState{
            .blendEnable = b.blend_enable != 0 ? VK_TRUE : VK_FALSE,
            .srcColorBlendFactor = static_cast<vk::BlendFactor>(b.src_color_blend_factor),
            .dstColorBlendFactor = static_cast<vk::BlendFactor>(b.dst_color_blend_factor),
            .colorBlendOp = static_cast<vk::BlendOp>(b.color_blend_op),
            .srcAlphaBlendFactor = static_cast<vk::BlendFactor>(b.src_alpha_blend_factor),
            .dstAlphaBlendFactor = static_cast<vk::BlendFactor>(b.dst_alpha_blend_factor),
            .alphaBlendOp = static_cast<vk::BlendOp>(b.alpha_blend_op),
            .colorWriteMask =
                vk::ColorComponentFlags{static_cast<VkColorComponentFlags>(b.color_write_mask)},
        };
    }

    vk::AttachmentSampleCountInfoAMD sample_counts{
        .colorAttachmentCount = num_colors,
        .pColorAttachmentSamples = color_samples.data(),
        .depthStencilAttachmentSamples = SafeSampleBits(desc.depth_samples),
    };
    const vk::PipelineRenderingCreateInfo rendering_info{
        .pNext = (desc.mixed_depth_samples != 0) ? &sample_counts : nullptr,
        .colorAttachmentCount = num_colors,
        .pColorAttachmentFormats = color_formats.data(),
        .depthAttachmentFormat = static_cast<vk::Format>(key.depth_format),
        .stencilAttachmentFormat = static_cast<vk::Format>(key.stencil_format),
    };
    const vk::GraphicsPipelineLibraryCreateInfoEXT gpl_info{
        .pNext = &rendering_info,
        .flags = vk::GraphicsPipelineLibraryFlagBitsEXT::eFragmentOutputInterface,
    };

    vk::PipelineMultisampleStateCreateInfo ms_state{};
    ms_state.rasterizationSamples = SafeSampleBits(key.rasterization_samples);
    ms_state.sampleShadingEnable = key.sample_shading_enable != 0;
    vk::PipelineColorBlendStateCreateInfo cb_state{};
    cb_state.logicOpEnable = desc.logic_op_enable != 0;
    cb_state.logicOp = static_cast<vk::LogicOp>(desc.logic_op);
    cb_state.attachmentCount = num_colors;
    cb_state.pAttachments = blends.data();
    cb_state.blendConstants = std::array<float, 4>{1.0f, 1.0f, 1.0f, 1.0f};

    boost::container::static_vector<vk::DynamicState, 4> dyn_states = {
        vk::DynamicState::eBlendConstants,
    };
    if (instance_.IsDynamicColorWriteMaskSupported()) {
        dyn_states.push_back(vk::DynamicState::eColorWriteMaskEXT);
    }
    vk::PipelineDynamicStateCreateInfo dyn_info{};
    dyn_info.dynamicStateCount = static_cast<u32>(dyn_states.size());
    dyn_info.pDynamicStates = dyn_states.data();

    vk::GraphicsPipelineCreateInfo gp_info{};
    gp_info.pNext = &gpl_info;
    gp_info.flags = LibraryFlags();
    gp_info.pMultisampleState = &ms_state;
    gp_info.pColorBlendState = &cb_state;
    gp_info.pDynamicState = &dyn_info;

    PipelineCacheLockGuard cache_lock{*this, instance_.IsValidationEnabled()};
    const auto [res, pipe] = device.createGraphicsPipeline(cache, gp_info);
    BINE_VK_ASSERT_MSG(res == vk::Result::eSuccess,
                       "Failed to create FragmentOutput GPL library: {}", vk::to_string(res));
    return pipe;
}

vk::Pipeline GplManager::LinkPipeline(vk::Pipeline vi, vk::Pipeline pre_raster,
                                      vk::Pipeline frag_shader, vk::Pipeline frag_out,
                                      vk::PipelineLayout layout, vk::PipelineCache cache,
                                      bool optimized) {
    const std::array<vk::Pipeline, 4> libs{vi, pre_raster, frag_shader, frag_out};
    const vk::PipelineLibraryCreateInfoKHR lib_info{
        .libraryCount = static_cast<u32>(libs.size()),
        .pLibraries = libs.data(),
    };
    const vk::GraphicsPipelineCreateInfo link_ci{
        .pNext = &lib_info,
        .flags = optimized ? vk::PipelineCreateFlagBits::eLinkTimeOptimizationEXT
                           : vk::PipelineCreateFlags{},
        .layout = layout,
    };

    const auto start = std::chrono::steady_clock::now();
    PipelineCacheLockGuard cache_lock{*this, instance_.IsValidationEnabled()};
    const auto [res, pipe] = instance_.GetDevice().createGraphicsPipeline(cache, link_ci);
    const auto elapsed_ns = static_cast<u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start)
            .count());

    BINE_VK_ASSERT_MSG(res == vk::Result::eSuccess, "Failed to link GPL pipeline ({}): {}",
                       optimized ? "LTO" : "FAST_LINK", vk::to_string(res));

    if (optimized) {
        optimized_links_.fetch_add(1u, std::memory_order_relaxed);
        optimized_link_total_ns_.fetch_add(elapsed_ns, std::memory_order_relaxed);
        EmitStat(BINE_GPU_GPL_STAT_OPT_LINK, 1ull);
        EmitStat(BINE_GPU_GPL_STAT_OPT_LINK_NS, elapsed_ns);
    } else {
        fast_links_.fetch_add(1u, std::memory_order_relaxed);
        fast_link_total_ns_.fetch_add(elapsed_ns, std::memory_order_relaxed);
        EmitStat(BINE_GPU_GPL_STAT_FAST_LINK, 1ull);
        EmitStat(BINE_GPU_GPL_STAT_FAST_LINK_NS, elapsed_ns);
    }
    return pipe;
}

vk::Pipeline GplManager::FindOptimized(const BineGpuGplFullPipelineKey& key) const {
    BineGpuGplFullPipelineKey norm_key = key;
    if (UsesDynamicFsSpec() || norm_key.fs.has_spec_constants == 0u) {
        bine_gpu_gpl_fragment_shader_key_clear_spec(&norm_key.fs);
    }
    GplFullPipelineKey ikey = ToInternalFullKey(norm_key);
    if (IsEds3PreRasterEnabled()) {
        NormalizePreRasterKeyEds3(ikey.pr);
    }
    const std::size_t shard_idx = GplFullPipelineKeyHash{}(ikey) % NumShards;
    const auto& shard = opt_shards_[shard_idx];
    std::shared_lock lock(shard.mutex);
    if (const auto it = shard.map.find(ikey); it != shard.map.end()) {
        optimized_hits_.fetch_add(1u, std::memory_order_relaxed);
        EmitStat(BINE_GPU_GPL_STAT_OPT_HIT, 1ull);
        return it->second.pipeline;
    }
    return vk::Pipeline{};
}

void GplManager::StoreOptimized(const BineGpuGplFullPipelineKey& key, vk::Pipeline pipeline,
                                bool take_ownership) {
    if (!pipeline) {
        return;
    }
    BineGpuGplFullPipelineKey norm_key = key;
    if (UsesDynamicFsSpec() || norm_key.fs.has_spec_constants == 0u) {
        bine_gpu_gpl_fragment_shader_key_clear_spec(&norm_key.fs);
    }
    GplFullPipelineKey ikey = ToInternalFullKey(norm_key);
    if (IsEds3PreRasterEnabled()) {
        NormalizePreRasterKeyEds3(ikey.pr);
    }
    const std::size_t shard_idx = GplFullPipelineKeyHash{}(ikey) % NumShards;
    auto& shard = opt_shards_[shard_idx];
    std::unique_lock lock(shard.mutex);
    const auto [it, inserted] = shard.map.try_emplace(ikey, OptEntry{pipeline, take_ownership});
    if (!inserted && take_ownership && it->second.pipeline != pipeline) {
        const vk::Device dev = instance_.GetDevice();
        if (dev) {
            dev.destroyPipeline(pipeline);
        }
    }
}

void GplManager::EnqueueLtoTask(BineGpuRenderVoidTaskFn task_fn, void* user_data,
                                BineGpuRenderDestroyCtxFn destroy_fn) {
    LtoTask task{task_fn, user_data, destroy_fn};
    if (task.task_fn == nullptr) {
        return;
    }
    std::scoped_lock lock{lto_mutex_};
    if (lto_stopping_) {
        return;
    }
    if (lto_workers_.empty()) {
        constexpr u32 kNumWorkers = 2u;
        lto_workers_.reserve(kNumWorkers);
        for (u32 i = 0; i < kNumWorkers; ++i) {
            lto_workers_.emplace_back([this] {
#ifndef _WIN32
                setpriority(PRIO_PROCESS, 0, 10);
#endif
                for (;;) {
                    LtoTask next;
                    {
                        std::unique_lock lk{lto_mutex_};
                        lto_cv_.wait(lk, [&] { return lto_stopping_ || !lto_queue_.empty(); });
                        if (lto_stopping_ && lto_queue_.empty()) {
                            return;
                        }
                        next = std::move(lto_queue_.front());
                        lto_queue_.pop_front();
                    }
                    next.Run();
                }
            });
        }
    }
    lto_queue_.push_back(std::move(task));
    lto_cv_.notify_one();
}

void GplManager::RetirePipeline(vk::Pipeline pipeline, u64 retire_frame) {
    if (!pipeline) {
        return;
    }
    std::scoped_lock lock{retired_mutex_};
    retired_pipelines_.emplace_back(retire_frame, pipeline);
}

void GplManager::DrainRetired(u64 current_frame) {
    std::vector<vk::Pipeline> to_destroy;
    {
        std::scoped_lock lock{retired_mutex_};
        if (retired_pipelines_.empty()) {
            return;
        }
        std::size_t keep = 0;
        for (std::size_t i = 0; i < retired_pipelines_.size(); ++i) {
            if (retired_pipelines_[i].first <= current_frame) {
                to_destroy.push_back(retired_pipelines_[i].second);
            } else {
                if (keep != i) {
                    retired_pipelines_[keep] = retired_pipelines_[i];
                }
                ++keep;
            }
        }
        retired_pipelines_.resize(keep);
    }
    const vk::Device device = instance_.GetDevice();
    if (device) {
        for (const vk::Pipeline p : to_destroy) {
            if (p) {
                device.destroyPipeline(p);
            }
        }
    }
}

void GplManager::Shutdown() {
    {
        std::scoped_lock lock{lto_mutex_};
        lto_stopping_ = true;
    }
    lto_cv_.notify_all();
    for (auto& w : lto_workers_) {
        if (w.joinable()) {
            w.join();
        }
    }
    lto_workers_.clear();
    {
        std::scoped_lock lock{lto_mutex_};
        lto_queue_.clear();
    }

    const vk::Device device = instance_.GetDevice();
    {
        std::vector<std::pair<u64, vk::Pipeline>> retired;
        {
            std::scoped_lock lock{retired_mutex_};
            retired.swap(retired_pipelines_);
        }
        if (device) {
            for (const auto& [_, pipe] : retired) {
                if (pipe) {
                    device.destroyPipeline(pipe);
                }
            }
        }
    }
    for (auto& shard : opt_shards_) {
        std::unique_lock lock(shard.mutex);
        if (device) {
            for (const auto& [_, entry] : shard.map) {
                if (entry.owned && entry.pipeline) {
                    device.destroyPipeline(entry.pipeline);
                }
            }
        }
        shard.map.clear();
    }
    if (!device) {
        return;
    }
    DestroyShardMap(device, vi_shards_);
    DestroyShardMap(device, pre_raster_shards_);
    DestroyShardMap(device, fs_shards_);
    DestroyShardMap(device, fo_shards_);
}

void GplManager::FillStats(BineGpuGplStats& out_stats) const noexcept {
    bine_gpu_gpl_stats_init(&out_stats);
    out_stats.vertex_input_count = vi_count_.load(std::memory_order_relaxed);
    out_stats.pre_raster_count = pre_raster_count_.load(std::memory_order_relaxed);
    out_stats.fragment_shader_count = fs_count_.load(std::memory_order_relaxed);
    out_stats.fragment_output_count = fo_count_.load(std::memory_order_relaxed);
    out_stats.hits = hits_.load(std::memory_order_relaxed);
    out_stats.misses = misses_.load(std::memory_order_relaxed);
    out_stats.pre_raster_hits = pre_raster_hits_.load(std::memory_order_relaxed);
    out_stats.pre_raster_misses = pre_raster_misses_.load(std::memory_order_relaxed);
    out_stats.fs_hits = fs_hits_.load(std::memory_order_relaxed);
    out_stats.fs_misses = fs_misses_.load(std::memory_order_relaxed);
    out_stats.fast_links = fast_links_.load(std::memory_order_relaxed);
    out_stats.optimized_links = optimized_links_.load(std::memory_order_relaxed);
    out_stats.optimized_hits = optimized_hits_.load(std::memory_order_relaxed);
    out_stats.fast_link_total_ns = fast_link_total_ns_.load(std::memory_order_relaxed);
    out_stats.optimized_link_total_ns = optimized_link_total_ns_.load(std::memory_order_relaxed);
}

} // namespace BineCore::Render
