// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Platform-neutral SPIR-V 1.0–1.6 frontend (`IShaderFrontend` + C99 `BineShaderFrontendVtable`)
// for PC games (DX8/DX9/DX11 via DXVK, DX12 via vkd3d-proton, native Vulkan).
// Lifts binary SPIR-V modules into `bine_shader_core` CFG + SSA IR + StageInterfaceDesc +
// ResourceBindingDesc so neutral semantic passes (`AnalyzeMotionPlan`, `AnalyzeUpscale`,
// `RequiresWave64`) and backends (`SpirvBackend`) operate identically on PC and console shaders.
#pragma once

#include <algorithm>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "bine/shader_frontend_abi.h"
#include "shader/core/shader_interfaces.h"
#include "shader/v2/plan/motion_plan.h"
#include "shader/v2/plan/upscale_hints.h"
#include "shader/v2/plan/wave_plan.h"

namespace GcnV2::Frontends::Spirv {

struct SpirvSemanticReport {
    bool ok = false;
    std::string reason;
    std::string detail;
    Core::ShaderStage stage = Core::ShaderStage::Vertex;
    Plan::MotionPlan motion_plan{};
    Plan::UpscaleHints upscale_hints{};
    bool requires_wave64 = false;
    std::vector<Core::ResourceBindingDesc> resources;
    Core::StageInterfaceDesc stage_interface;

    /// True when SSA dataflow proves clip-space `w == 1.0` (fullscreen pass or 2D UI), meaning
    /// projection jitter must never be injected into this vertex shader even if it binds UBOs.
    [[nodiscard]] bool SkipVsJitter() const noexcept {
        return upscale_hints.vs_role == Plan::VsRole::FullscreenPass ||
               upscale_hints.vs_role == Plan::VsRole::Ui2D;
    }

    [[nodiscard]] bool IsSkybox() const noexcept {
        return upscale_hints.vs_role == Plan::VsRole::Skybox;
    }

    /// Resolves `motion_plan.camera_slot` back to `(descriptor_set, binding)` if valid.
    [[nodiscard]] std::optional<std::pair<u32, u32>> CameraSetBinding() const noexcept {
        if (!motion_plan.Valid() || motion_plan.camera_slot >= resources.size()) {
            return std::nullopt;
        }
        const auto& r = resources[motion_plan.camera_slot];
        return std::make_pair(r.descriptor_set, r.binding);
    }

    /// Resolves `motion_plan.projection_slot` back to `(descriptor_set, binding)` when separate
    /// from the view matrix (`CameraLayout::View3x4Projection4x4`).
    [[nodiscard]] std::optional<std::pair<u32, u32>> ProjectionSetBinding() const noexcept {
        if (!motion_plan.Valid() || motion_plan.projection_slot == Core::NoResourceSlot ||
            motion_plan.projection_slot >= resources.size()) {
            return std::nullopt;
        }
        const auto& r = resources[motion_plan.projection_slot];
        return std::make_pair(r.descriptor_set, r.binding);
    }

    /// Resolves `motion_plan.bone_slot` back to `(descriptor_set, binding)` if skinning is present.
    [[nodiscard]] std::optional<std::pair<u32, u32>> BonePaletteSetBinding() const noexcept {
        if (!motion_plan.has_bone_palette || motion_plan.bone_slot >= resources.size()) {
            return std::nullopt;
        }
        const auto& r = resources[motion_plan.bone_slot];
        return std::make_pair(r.descriptor_set, r.binding);
    }

    /// Sorted `(uint64_t(set) << 32) | binding` keys of sampled 2D surface textures whose UVs come
    /// purely from interpolated varyings (safe for negative mip-LOD bias).
    [[nodiscard]] std::vector<u64> SurfaceUvBindingKeys() const {
        std::vector<u64> out;
        for (u32 slot = 0; slot < resources.size() && slot < 128u; ++slot) {
            if (resources[slot].kind == Core::ResourceKind::Image &&
                upscale_hints.SurfaceImage(slot)) {
                out.push_back((u64(resources[slot].descriptor_set) << 32) |
                              u64(resources[slot].binding));
            }
        }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    }
};

[[nodiscard]] const Ir::RegisterModel& GetSpirvRegisterModel() noexcept;

class SpirvFrontend final : public Core::IShaderFrontend {
public:
    SpirvFrontend() = default;
    ~SpirvFrontend() override = default;

    [[nodiscard]] std::string_view Name() const noexcept override {
        return "spirv-pc";
    }

    [[nodiscard]] const Ir::RegisterModel& GetRegisterModel() const noexcept override {
        return GetSpirvRegisterModel();
    }

    [[nodiscard]] Core::FrontendOutput TranslateToCore(std::span<const u8> guest_bytes,
                                                       Core::ShaderStage stage_hint) const override;
};

/// Lifts a binary SPIR-V module into `bine_shader_core` SSA IR and executes all platform-neutral
/// semantic planners (`AnalyzeMotionPlan`, `AnalyzeUpscale`, `RequiresWave64`).
[[nodiscard]] SpirvSemanticReport AnalyzeSpirvSemantics(std::span<const u32> words);

} // namespace GcnV2::Frontends::Spirv

extern "C" const BineShaderFrontendVtable* BineSpirvFrontendGetVtable(void);
