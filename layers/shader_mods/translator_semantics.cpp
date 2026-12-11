// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT

#include "translator_semantics.h"

#include <mutex>
#include <shared_mutex>
#include <unordered_map>

#if defined(BINE_LAYER_WITH_SHADER_CORE) && BINE_LAYER_WITH_SHADER_CORE
#include "shader/frontends/spirv/spirv_frontend.h"
#endif

namespace BineShaderMods::TranslatorSemantics {

namespace {

constexpr uint64_t kCacheMaxEntries = 16384;

struct SemanticsCache {
    std::shared_mutex mutex;
    std::unordered_map<uint64_t, ModuleSemantics> entries;
};

SemanticsCache& Cache() {
    static SemanticsCache c;
    return c;
}

uint64_t HashSpirvWords(std::span<const uint32_t> words) noexcept {
    uint64_t h = 0xcbf29ce484222325ull;
    for (const uint32_t w : words) {
        h ^= static_cast<uint64_t>(w);
        h *= 0x100000001b3ull;
        h ^= (h >> 32);
    }
    return h == 0 ? 1ull : h;
}

} // namespace

bool LookupCachedSemantics(uint64_t module_hash, ModuleSemantics* out) {
    if (module_hash == 0 || out == nullptr) {
        return false;
    }
    SemanticsCache& cache = Cache();
    std::shared_lock guard{cache.mutex};
    const auto it = cache.entries.find(module_hash);
    if (it == cache.entries.end()) {
        return false;
    }
    *out = it->second;
    return true;
}

ModuleSemantics AnalyzeModule(std::span<const uint32_t> words, uint64_t module_hash) {
    ModuleSemantics out{};
    if (words.size() < 5 || words[0] != 0x07230203u) {
        return out;
    }
#if defined(BINE_LAYER_WITH_SHADER_CORE) && BINE_LAYER_WITH_SHADER_CORE
    const uint64_t key = module_hash != 0 ? module_hash : HashSpirvWords(words);
    {
        SemanticsCache& cache = Cache();
        std::shared_lock guard{cache.mutex};
        const auto it = cache.entries.find(key);
        if (it != cache.entries.end()) {
            return it->second;
        }
    }

    const auto rep = GcnV2::Frontends::Spirv::AnalyzeSpirvSemantics(words);
    if (rep.ok) {
        out.valid = true;
        out.shader_stage = static_cast<uint8_t>(rep.stage);
        out.vs_role = static_cast<StageVsRole>(rep.upscale_hints.vs_role);
        out.ps_class = static_cast<StagePsClass>(rep.upscale_hints.ps_class);
        out.camera_layout = static_cast<StageCameraLayout>(rep.motion_plan.camera_layout);
        out.skip_vs_jitter = rep.SkipVsJitter();
        out.screen_sampling = rep.upscale_hints.screen_sampling != 0;
        out.requires_wave64 = rep.requires_wave64;
        out.mrt_color_mask = rep.upscale_hints.mrt_color_mask;
        out.mrt_normal_mask = rep.upscale_hints.mrt_normal_mask;
        out.mrt_depth_vel_mask = rep.upscale_hints.mrt_depth_vel_mask;
        out.surface_uv_mask[0] = rep.upscale_hints.surface_uv_mask[0];
        out.surface_uv_mask[1] = rep.upscale_hints.surface_uv_mask[1];
        out.sampler_surface_mask[0] = rep.upscale_hints.sampler_surface_mask[0];
        out.sampler_surface_mask[1] = rep.upscale_hints.sampler_surface_mask[1];
        out.surface_uv_bindings = rep.SurfaceUvBindingKeys();

        if (const auto cam = rep.CameraSetBinding(); cam.has_value()) {
            out.has_camera_binding = true;
            out.camera_set = cam->first;
            out.camera_binding = cam->second;
            out.camera_byte_offset = rep.motion_plan.camera_offset;
        }
        if (const auto proj = rep.ProjectionSetBinding(); proj.has_value()) {
            out.has_projection_binding = true;
            out.projection_set = proj->first;
            out.projection_binding = proj->second;
            out.projection_byte_offset = rep.motion_plan.projection_offset;
        }
        if (const auto bone = rep.BonePaletteSetBinding(); bone.has_value()) {
            out.has_bone_palette = true;
            out.bone_set = bone->first;
            out.bone_binding = bone->second;
            out.bone_byte_offset = rep.motion_plan.bone_offset;
            out.bone_stride = rep.motion_plan.bone_stride;
            if (rep.motion_plan.bone_slot < rep.resources.size()) {
                out.bone_is_buffer_srv =
                    rep.resources[rep.motion_plan.bone_slot].kind == GcnV2::Core::ResourceKind::Buffer;
            }
        }
        if (rep.motion_plan.has_instance_matrix &&
            rep.motion_plan.instance_slot < rep.resources.size()) {
            const auto& r = rep.resources[rep.motion_plan.instance_slot];
            out.has_instance_matrix = true;
            out.instance_set = r.descriptor_set;
            out.instance_binding = r.binding;
            out.instance_byte_offset = rep.motion_plan.instance_offset;
            out.instance_stride = rep.motion_plan.instance_stride;
            out.instance_4x4 = rep.motion_plan.instance_4x4;
        }
        out.has_procedural_vertex_offset = rep.motion_plan.has_procedural_vertex_offset;
    }

    {
        SemanticsCache& cache = Cache();
        std::unique_lock guard{cache.mutex};
        if (cache.entries.size() >= kCacheMaxEntries) {
            cache.entries.clear();
        }
        cache.entries.emplace(key, out);
    }
#else
    (void)module_hash;
#endif
    return out;
}

} // namespace BineShaderMods::TranslatorSemantics
