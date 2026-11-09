// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// The fixed-function user clip planes (PA_CL_UCP_*, enabled by PA_CL_CLIP_CNTL's UCP_ENA bits)
// as clip distances of the vertex shader: the plane equations change per draw and come from a
// per-draw uniform buffer (its binding is reserved for every vertex shader).
#include <algorithm>
#include <array>

#include "common/logging/log.h"
#include "shader/ir/ir_emitter.h"
#include "shader/ir/passes/ir_passes.h"
#include "shader/info.h"

namespace Shader::Optimization {

namespace {
constexpr u32 NumUserClipPlanes = 6;
}

void LowerUserClipPlanes(IR::Program& bine_program, const RuntimeInfo& bine_runtimeInfo) {
    Info& bine_info = bine_program.info;
    if (bine_info.hw_stage != HwStage::Vertex) {
        return;
    }
    const u32 bine_binding = static_cast<u32>(bine_info.buffers.size());
    bine_info.buffers.push_back(BufferResource{
        .used_types = IR::Type::F32,
        .buffer_type = BufferType::ClipPlanes,
    });
    const auto& bine_vs = bine_runtimeInfo.hw.vs;
    const u32 bine_enabled = bine_vs.user_clip_plane_mask;
    if (bine_enabled == 0) {
        return;
    }
    // The hardware clips by user planes and exported distances independently; here both share
    // the eight distance slots and the exports own theirs: such shaders keep the exported
    // distances alone.
    for (u32 bine_i = 0; bine_i < bine_vs.num_outputs; ++bine_i) {
        for (const auto bine_output : bine_vs.outputs[bine_i]) {
            if (bine_output >= Output::ClipDist0 && bine_output <= Output::ClipDist7) {
                LOG_WARNING(Render_Vulkan,
                            "Skipping user clip plane lowering: shader {:#x} exports its own clip "
                            "distances",
                            bine_info.pgm_hash);
                return;
            }
        }
    }
    // The distances are computed from the last export of the position.
    std::array<IR::Value, 4> bine_position{};
    IR::Block* bine_targetBlock{};
    IR::Block::iterator bine_targetIt{};
    for (IR::Block* const bine_block : bine_program.blocks) {
        for (auto bine_inst = bine_block->begin(); bine_inst != bine_block->end(); ++bine_inst) {
            if (bine_inst->GetOpcode() == IR::Opcode::SetAttribute &&
                bine_inst->Arg(0).Attribute() == IR::Attribute::Position0) {
                bine_position[bine_inst->Arg(2).U32()] = bine_inst->Arg(1);
                bine_targetBlock = bine_block;
                bine_targetIt = std::next(bine_inst);
            }
        }
    }
    if (std::ranges::any_of(bine_position, &IR::Value::IsEmpty)) {
        return;
    }
    IR::IREmitter bine_ir{*bine_targetBlock, bine_targetIt};
    const IR::U32 bine_handle = bine_ir.Imm32(bine_binding);
    for (u32 bine_plane = 0; bine_plane < NumUserClipPlanes; ++bine_plane) {
        if (((bine_enabled >> bine_plane) & 1) == 0) {
            continue;
        }
        // A plane is four dwords in the buffer: distance = dot(position, plane).
        const IR::Value bine_equation = bine_ir.LoadBufferF32(4, bine_handle, bine_ir.Imm32(bine_plane * 4), {});
        IR::F32 bine_distance{bine_ir.FPMul(IR::F32{bine_position[0]}, IR::F32{bine_ir.CompositeExtract(bine_equation, 0)})};
        for (u32 bine_comp = 1; bine_comp < 4; ++bine_comp) {
            bine_distance = IR::F32{bine_ir.FPFma(IR::F32{bine_position[bine_comp]},
                                        IR::F32{bine_ir.CompositeExtract(bine_equation, bine_comp)}, bine_distance)};
        }
        bine_ir.SetAttribute(IR::Attribute::ClipDistance, bine_distance, bine_plane);
    }
}

} // namespace Shader::Optimization
