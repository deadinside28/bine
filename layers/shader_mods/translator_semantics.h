// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: semantic bridge between PC Vulkan/DXVK/vkd3d-proton SPIR-V modules and the
// platform-neutral `bine_shader_core` SSA IR planners (`AnalyzeMotionPlan`, `AnalyzeUpscale`,
// `RequiresWave64`), with thread-safe memoization keyed by SPIR-V 64-bit module hash.

#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace BineShaderMods::TranslatorSemantics {

enum class StageVsRole : uint8_t {
    Unknown = 0,
    Scene3D = 1,
    Skybox = 2,
    FullscreenPass = 3,
    Ui2D = 4,
};

enum class StagePsClass : uint8_t {
    Opaque = 0,
    AlphaTest = 1,
    TranslucentOrRefractive = 2,
};

enum class StageCameraLayout : uint8_t {
    None = 0,
    View3x4Projection4x4 = 1,
    ViewProjection4x4 = 2,
};

struct ModuleSemantics {
    bool valid = false;
    uint8_t shader_stage = 0; // Core::ShaderStage ordinal (0=VS, 1=FS, 2=CS, ...)
    StageVsRole vs_role = StageVsRole::Unknown;
    StagePsClass ps_class = StagePsClass::Opaque;
    StageCameraLayout camera_layout = StageCameraLayout::None;
    bool skip_vs_jitter = false;
    bool screen_sampling = false;
    bool requires_wave64 = false;

    uint8_t mrt_color_mask = 0;
    uint8_t mrt_normal_mask = 0;
    uint8_t mrt_depth_vel_mask = 0;

    bool has_camera_binding = false;
    uint32_t camera_set = 0;
    uint32_t camera_binding = 0;
    uint32_t camera_byte_offset = 0;

    bool has_projection_binding = false;
    uint32_t projection_set = 0;
    uint32_t projection_binding = 0;
    uint32_t projection_byte_offset = 0;

    bool has_bone_palette = false;
    uint32_t bone_set = 0;
    uint32_t bone_binding = 0;
    uint32_t bone_byte_offset = 0;
    uint32_t bone_stride = 0;
    bool bone_is_buffer_srv = false;

    bool has_instance_matrix = false;
    uint32_t instance_set = 0;
    uint32_t instance_binding = 0;
    uint32_t instance_byte_offset = 0;
    uint32_t instance_stride = 0;
    bool instance_4x4 = false;
    bool has_procedural_vertex_offset = false;

    uint64_t surface_uv_mask[2] = {0, 0};
    uint64_t sampler_surface_mask[2] = {0, 0};
    /// Sorted `(uint64_t(set) << 32) | binding` keys of sampled surface textures safe for negative
    /// mip-LOD bias (excludes FragCoord/screen-space buffers).
    std::vector<uint64_t> surface_uv_bindings;

    [[nodiscard]] bool IsSkybox() const noexcept { return vs_role == StageVsRole::Skybox; }
    [[nodiscard]] bool IsUi2D() const noexcept { return vs_role == StageVsRole::Ui2D; }
    [[nodiscard]] bool IsFullscreenPass() const noexcept {
        return vs_role == StageVsRole::FullscreenPass;
    }
    [[nodiscard]] bool IsAlphaTest() const noexcept {
        return ps_class == StagePsClass::AlphaTest;
    }
};

/// Lifts a SPIR-V module through `GcnV2::Frontends::Spirv` (memoized by `module_hash`, or by an
/// internal 64-bit FNV-1a hash of `words` when `module_hash == 0`) and extracts exact SSA dataflow
/// semantics for DRS jitter gating, camera/bone/instance bindings, surface UV mip-bias masks, and
/// MRT G-buffer target classification.
[[nodiscard]] ModuleSemantics AnalyzeModule(std::span<const uint32_t> words,
                                            uint64_t module_hash = 0);

/// Looks up previously memoized module semantics by 64-bit hash without re-parsing SPIR-V.
[[nodiscard]] bool LookupCachedSemantics(uint64_t module_hash, ModuleSemantics* out);

} // namespace BineShaderMods::TranslatorSemantics
