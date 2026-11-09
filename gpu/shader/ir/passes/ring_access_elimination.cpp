// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Stage outputs passed through memory rings on GCN become attributes: the local stage's LDS
// writes (to the hull shader), the export stage's ES ring stores (to the geometry shader), and the
// geometry shader's ring reads and GS-VS ring stores (mapped through the copy shader).
#include "common/assert.h"
#include "common/logging/log.h"
#include "shader/ir/ir_emitter.h"
#include "shader/ir/operand_helper.h"
#include "shader/ir/passes/ir_passes.h"
#include "shader/ir/position.h"
#include "shader/frontend/copy_shader.h"
#include "shader/runtime_info.h"

namespace Shader::Optimization {

namespace {

/// Ring accesses are buffer accesses with both coherence bits set.
bool IsRingAccess(const IR::Inst& bine_inst) {
    const auto bine_flags = bine_inst.Flags<IR::BufferInstInfo>();
    return bine_flags.system_coherent && bine_flags.globally_coherent;
}

template <typename Func>
void ForEachInstruction(const IR::Program& bine_program, Func&& bine_func) {
    for (IR::Block* bine_block : bine_program.blocks) {
        for (IR::Inst& bine_inst : bine_block->Instructions()) {
            IR::IREmitter bine_ir{*bine_block, IR::Block::InstructionList::s_iterator_to(bine_inst)};
            bine_func(bine_ir, bine_inst);
        }
    }
}

/// Local stage: LDS writes at a constant offset are the outputs, 16 bytes per parameter.
void LocalStage(const IR::Program& bine_program) {
    ForEachInstruction(bine_program, [](IR::IREmitter& bine_ir, IR::Inst& bine_inst) {
        const auto bine_opcode = bine_inst.GetOpcode();
        if (bine_opcode != IR::Opcode::WriteSharedU32 && bine_opcode != IR::Opcode::WriteSharedU64) {
            return;
        }
        const bool bine_pair = bine_opcode == IR::Opcode::WriteSharedU64;
        ASSERT(bine_inst.Arg(0).IsImmediate());
        u32 bine_offset = bine_inst.Arg(0).U32();
        const IR::Value bine_data = bine_pair ? bine_ir.UnpackUint2x32(IR::U64{bine_inst.Arg(1)}) : bine_inst.Arg(1);
        for (s32 bine_i = 0; bine_i < (bine_pair ? 2 : 1); ++bine_i) {
            const auto bine_attribute = IR::Attribute::Param0 + (bine_offset / 16);
            const auto bine_comp = (bine_offset / 4) % 4;
            const IR::U32 bine_value = IR::U32{bine_pair ? bine_ir.CompositeExtract(bine_data, bine_i) : bine_data};
            bine_ir.SetAttribute(bine_attribute, bine_ir.BitCast<IR::F32, IR::U32>(bine_value), bine_comp);
            bine_offset += 4;
        }
        bine_inst.Invalidate();
    });
}

/// Export stage: ES ring stores; the first 16 bytes the position, then the parameters.
void ExportStage(const IR::Program& bine_program, const RuntimeInfo& bine_runtimeInfo) {
    ForEachInstruction(bine_program, [&](IR::IREmitter& bine_ir, IR::Inst& bine_inst) {
        if (bine_inst.GetOpcode() != IR::Opcode::StoreBufferU32 || !IsRingAccess(bine_inst)) {
            return;
        }
        const auto bine_offset = bine_inst.Flags<IR::BufferInstInfo>().inst_offset.Value();
        ASSERT(bine_offset < bine_runtimeInfo.hw.es.vertex_data_size * 4);
        const auto bine_data = bine_ir.BitCast<IR::F32>(IR::U32{bine_inst.Arg(2)});
        const auto bine_attribute = IR::Value{bine_offset < 16 ? IR::Attribute::Position0
                                                     : IR::Attribute::Param0 + (bine_offset / 16 - 1)};
        const u32 bine_comp = (bine_offset / 4) % 4;
        bine_inst.ReplaceOpcode(IR::Opcode::SetAttribute);
        bine_inst.ClearArgs();
        bine_inst.SetArg(0, bine_attribute);
        bine_inst.SetArg(1, bine_data);
        bine_inst.SetArg(2, bine_ir.Imm32(bine_comp));
    });
}

/// Geometry stage: ES ring reads (256 bytes per component bucket) are input attributes; GS-VS
/// ring stores are outputs, at the attributes the copy shader reads them to.
void GeometryStage(const IR::Program& bine_program, const RuntimeInfo& bine_runtimeInfo) {
    auto& bine_info = bine_program.info;
    const auto& bine_gs = bine_runtimeInfo.hw.gs;
    bine_info.gs_copy_data = Shader::ParseCopyShader(bine_gs.vs_copy);
    u32 bine_dwordsPerVertex = bine_gs.out_vertex_data_size;
    if (bine_info.gs_copy_data.num_comps && bine_info.gs_copy_data.num_comps > bine_dwordsPerVertex) {
        LOG_WARNING(Render_Vulkan,
                    "VERT_ITEMSIZE {} is different than actual number of dwords per vertex {}",
                    bine_dwordsPerVertex, bine_info.gs_copy_data.num_comps);
        bine_dwordsPerVertex = bine_info.gs_copy_data.num_comps;
    }
    ForEachInstruction(bine_program, [&](IR::IREmitter& bine_ir, IR::Inst& bine_inst) {
        switch (bine_inst.GetOpcode()) {
        case IR::Opcode::LoadBufferU32: {
            if (!IsRingAccess(bine_inst)) {
                break;
            }
            const auto bine_flags = bine_inst.Flags<IR::BufferInstInfo>();
            const auto bine_vertexId = (bine_flags.index_enable ? IR::GetBufferIndexArg(&bine_inst)
                                                       : IR::GetBufferVOffsetArg(&bine_inst))
                                       .U32() >>
                                   2;
            const auto bine_bucket = IR::GetBufferSOffsetArg(&bine_inst).U32() / 256u;
            const auto bine_attribute = bine_bucket < 4 ? IR::Attribute::Position0
                                              : IR::Attribute::Param0 + (bine_bucket / 4 - 1);
            const auto bine_value = bine_ir.GetAttribute(bine_attribute, bine_bucket % 4, bine_vertexId);
            bine_inst.ReplaceOpcode(IR::Opcode::BitCastU32F32);
            bine_inst.ClearArgs();
            bine_inst.SetArg(0, bine_value);
            break;
        }
        case IR::Opcode::StoreBufferU32: {
            if (!IsRingAccess(bine_inst)) {
                break;
            }
            const auto bine_offset = bine_inst.Flags<IR::BufferInstInfo>().inst_offset.Value();
            const auto bine_data = bine_ir.BitCast<IR::F32>(IR::U32{bine_inst.Arg(2)});
            const auto bine_compStride = bine_info.gs_copy_data.output_vertices * sizeof(u32);
            const auto bine_outputSize = bine_gs.output_vertices * bine_dwordsPerVertex * sizeof(u32);
            const auto bine_readOffset = (((bine_offset / bine_compStride) * bine_compStride) % bine_outputSize) * 16u;
            const auto bine_it = bine_info.gs_copy_data.attr_map.find(bine_readOffset);
            ASSERT(bine_it != bine_info.gs_copy_data.attr_map.cend());
            const auto& [attribute, comp] = bine_it->second;
            bine_inst.Invalidate();
            if (IsPosition(attribute)) {
                ExportPosition(bine_ir, bine_gs, false, attribute, comp, bine_data);
            } else {
                bine_ir.SetAttribute(attribute, bine_data, comp);
            }
            break;
        }
        default:
            break;
        }
    });
}

} // namespace

void RingAccessElimination(const IR::Program& bine_program, const RuntimeInfo& bine_runtimeInfo) {
    switch (bine_program.info.hw_stage) {
    case HwStage::Local:
        LocalStage(bine_program);
        break;
    case HwStage::Export:
        ExportStage(bine_program, bine_runtimeInfo);
        break;
    case HwStage::Geometry:
        GeometryStage(bine_program, bine_runtimeInfo);
        break;
    default:
        break;
    }
}

} // namespace Shader::Optimization
