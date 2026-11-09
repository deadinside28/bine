// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport shader translator IR: the exports to Position1..3, which carry system outputs (clip and
// cull distances, point size, render target and viewport index) as the stage's output map says.
#pragma once

#include <magic_enum/magic_enum.hpp>

#include "common/logging/log.h"
#include "shader/ir/ir_emitter.h"
#include "shader/runtime_info.h"

namespace Shader::IR {

template <typename StageRuntimeInfo>
inline void ExportPosition(IREmitter& bine_ir, const StageRuntimeInfo& bine_stage,
                           bool bine_tessEmulatedPrimitive, Attribute bine_attribute, u32 bine_comp,
                           const F32& bine_value) {
    if (bine_attribute == Attribute::Position0) {
        bine_ir.SetAttribute(bine_attribute, bine_value, bine_comp);
        return;
    }
    const u32 bine_index = u32(bine_attribute) - u32(Attribute::Position1);
    const auto bine_output = bine_stage.outputs[bine_index][bine_comp];
    if constexpr (std::is_same_v<StageRuntimeInfo, HwVertexRuntimeInfo>) {
        // These belong to the last pre-rasterization stage: with rect and quad lists drawn by a
        // tessellation stage after this one they are not passed on (not done yet).
        const bool bine_lastStageOnly = bine_output == Output::PointSize ||
                                     bine_output == Output::RenderTargetIndex ||
                                     bine_output == Output::ViewportIndex;
        if (bine_tessEmulatedPrimitive && bine_lastStageOnly) {
            LOG_WARNING(Render, "{} exported by a vertex shader while primitives are emulated by "
                                "tessellation: not passed on",
                        magic_enum::enum_name(bine_output));
            return;
        }
    }
    if (bine_output >= Output::ClipDist0 && bine_output <= Output::ClipDist7) {
        bine_ir.SetAttribute(Attribute::ClipDistance, bine_value, u32(bine_output) - u32(Output::ClipDist0));
        return;
    }
    if (bine_output >= Output::CullDist0 && bine_output <= Output::CullDist7) {
        bine_ir.SetAttribute(Attribute::CullDistance, bine_value, u32(bine_output) - u32(Output::CullDist0));
        return;
    }
    switch (bine_output) {
    case Output::PointSize:
        bine_ir.SetAttribute(Attribute::PointSize, bine_value);
        break;
    case Output::RenderTargetIndex:
        bine_ir.SetAttribute(Attribute::RenderTargetIndex, bine_value);
        break;
    case Output::ViewportIndex:
        bine_ir.SetAttribute(Attribute::ViewportIndex, bine_value);
        break;
    case Output::None:
        LOG_WARNING(Render_Recompiler, "The {} component of {} isn't mapped, skipping",
                    "xyzw"[bine_comp], NameOf(bine_attribute));
        break;
    default:
        UNREACHABLE_MSG("Unhandled output {} on attribute {}", u32(bine_output), NameOf(bine_attribute));
    }
}

} // namespace Shader::IR
