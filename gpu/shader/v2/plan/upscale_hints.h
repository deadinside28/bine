// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bbport translator v2: what a program says about its role in a frame, read from the SSA IR for
// the temporal upscaler.
#pragma once

#include <array>
#include <span>

#include "common/types.h"
#include "shader/core/resource_binding_desc.h"
#include "shader/core/stage_interface_desc.h"

namespace GcnV2::Ir {
struct Program;
}

namespace GcnV2::Plan {

enum class VsRole : u8 {
    Unknown,        ///< no POS0 export with a w component
    Scene3D,        ///< perspective w
    Skybox,         ///< POS0.z is POS0.w: the geometry sits on the far plane
    FullscreenPass, ///< w is 1.0 and nothing but the vertex index feeds the exports
    Ui2D,           ///< w is 1.0 and vertex attributes feed the exports
};

enum class PsMaterialClass : u8 {
    Opaque,
    AlphaTest,               ///< a kill (EXP with VM) or an EXP to the null target
    TranslucentOrRefractive, ///< a screen-space sample, or the only colour target carries alpha
};

/// Slots past this are not described; callers treat them like the pre-hint behaviour.
inline constexpr u32 UpscaleHintSlots = 128;

struct UpscaleHints {
    VsRole vs_role = VsRole::Unknown;
    PsMaterialClass ps_class = PsMaterialClass::Opaque;
    /// Some image sample of the program takes its coordinates from FragCoord (a screen buffer).
    u8 screen_sampling = 0;
    /// Per-MRT colour export masks (bits 0..7 for colour targets 0..7).
    u8 mrt_color_mask = 0;
    u8 mrt_normal_mask = 0;
    u8 mrt_depth_vel_mask = 0;
    std::array<u8, 2> reserved{}; ///< explicit padding: preserves 40-byte cache/ABI layout
    /// Bit i, indexed by the plan slot of an Image: every sample of it takes coordinates from the
    /// interpolated varyings (SurfaceVaryingUv).
    std::array<u64, 2> surface_uv_mask{};
    /// The same, indexed by the plan slot of the Sampler a sample uses.
    std::array<u64, 2> sampler_surface_mask{};

    [[nodiscard]] bool SurfaceImage(u32 slot) const noexcept {
        return slot < UpscaleHintSlots && ((surface_uv_mask[slot >> 6] >> (slot & 63)) & 1) != 0;
    }
    /// True also for a slot the mask does not cover, so such a sampler keeps the old bias.
    [[nodiscard]] bool SurfaceSampler(u32 slot) const noexcept {
        return slot >= UpscaleHintSlots ||
               ((sampler_surface_mask[slot >> 6] >> (slot & 63)) & 1) != 0;
    }
    [[nodiscard]] bool operator==(const UpscaleHints&) const noexcept = default;
};

[[nodiscard]] const char* VsRoleName(VsRole role) noexcept;
[[nodiscard]] const char* PsMaterialClassName(PsMaterialClass cls) noexcept;

/// Platform-neutral upscale hint analysis over SSA IR and Core::StageInterfaceDesc.
[[nodiscard]] UpscaleHints AnalyzeUpscale(const Ir::Program& program,
                                          std::span<const Core::ResourceBindingDesc> resources,
                                          std::span<const u32> node_slots,
                                          std::span<const u32> node_sampler_slots,
                                          const Core::StageInterfaceDesc& stage_interface);

} // namespace GcnV2::Plan
