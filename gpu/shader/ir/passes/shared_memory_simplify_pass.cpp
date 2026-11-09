// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Without aliased shared memory (VK_KHR_workgroup_memory_explicit_layout) shared memory has one
// element type: 16- and 64-bit loads and stores of compute shaders become 32-bit ones, unless
// atomics of that size need the type.
#include "shader/ir/ir_emitter.h"
#include "shader/ir/passes/ir_passes.h"
#include "shader/profile.h"

namespace Shader::Optimization {

namespace {

bool Is64BitSharedAtomic(IR::Opcode bine_op) {
    switch (bine_op) {
    case IR::Opcode::SharedAtomicXor64:
    case IR::Opcode::SharedAtomicAnd64:
    [[fallthrough]];
    case IR::Opcode::SharedAtomicDec64:
    case IR::Opcode::SharedAtomicIAdd64:
    [[fallthrough]];
    case IR::Opcode::SharedAtomicISub64:
    case IR::Opcode::SharedAtomicSMin64:
    [[fallthrough]];
    case IR::Opcode::SharedAtomicUMin64:
    case IR::Opcode::SharedAtomicSMax64:
    [[fallthrough]];
    case IR::Opcode::SharedAtomicUMax64:
    case IR::Opcode::SharedAtomicInc64:
    [[fallthrough]];
    case IR::Opcode::SharedAtomicOr64:
    case IR::Opcode::SharedAtomicCmpSwap64:
    [[fallthrough]];
        return true;
    default:
        return false;
    }
}

/// The types shared atomics need (there are no 16-bit ones).
IR::Type AtomicTypes(const IR::Program& bine_program) {
    IR::Type bine_types = IR::Type::Void;
    for (const IR::Block* bine_block : bine_program.blocks) {
        for (const IR::Inst& bine_inst : bine_block->Instructions()) {
            if (Is64BitSharedAtomic(bine_inst.GetOpcode())) {
                bine_types |= IR::Type::U64;
            }
        }
    }
    return bine_types;
}

} // namespace

void SharedMemorySimplifyPass(IR::Program& bine_program, const Profile& bine_profile) {
    if (bine_program.info.hw_stage != HwStage::Compute ||
        bine_profile.supports_workgroup_explicit_memory_layout) {
        return;
    }
    const IR::Type bine_atomicTypes = AtomicTypes(bine_program);
    const bool bine_keep16 = True(bine_atomicTypes & IR::Type::U16);
    const bool bine_keep64 = True(bine_atomicTypes & IR::Type::U64);
    if (bine_keep16 && bine_keep64) {
        return;
    }
    for (IR::Block* const bine_block : bine_program.blocks) {
        for (IR::Inst& bine_inst : bine_block->Instructions()) {
            const IR::Opcode bine_op = bine_inst.GetOpcode();
            if (bine_op != IR::Opcode::LoadSharedU16 && bine_op != IR::Opcode::LoadSharedU64 &&
                bine_op != IR::Opcode::WriteSharedU16 && bine_op != IR::Opcode::WriteSharedU64) {
                continue;
            }
            IR::IREmitter bine_ir{*bine_block, IR::Block::InstructionList::s_iterator_to(bine_inst)};
            const IR::U32 bine_offset{bine_inst.Arg(0)};
            if (!bine_keep16 && bine_op == IR::Opcode::LoadSharedU16) {
                // The half of the aligned dword.
                const IR::U32 bine_dwordOffset{bine_ir.BitwiseAnd(bine_offset, bine_ir.Imm32(~3U))};
                const IR::U32 bine_dword{bine_ir.LoadShared(32, false, bine_dwordOffset)};
                const IR::U32 bine_bitOffset{bine_ir.IMul(bine_ir.BitwiseAnd(bine_offset, bine_ir.Imm32(2U)), bine_ir.Imm32(8U))};
                const IR::U32 bine_value{bine_ir.BitFieldExtract(bine_dword, bine_bitOffset, bine_ir.Imm32(16U))};
                bine_inst.ReplaceUsesWithAndRemove(bine_ir.UConvert(16, bine_value));
                continue;
            }
            if (!bine_keep16 && bine_op == IR::Opcode::WriteSharedU16) {
                // Read, insert the half, write back.
                const IR::U32 bine_value{bine_ir.UConvert(32, IR::U16{bine_inst.Arg(1)})};
                const IR::U32 bine_bitOffset{bine_ir.IMul(bine_ir.BitwiseAnd(bine_offset, bine_ir.Imm32(2U)), bine_ir.Imm32(8U))};
                const IR::U32 bine_dwordOffset{bine_ir.BitwiseAnd(bine_offset, bine_ir.Imm32(~3U))};
                const IR::U32 bine_dword{bine_ir.LoadShared(32, false, bine_ir.BitwiseAnd(bine_offset, bine_dwordOffset))};
                const IR::U32 bine_merged{bine_ir.BitFieldInsert(bine_dword, bine_value, bine_bitOffset, bine_ir.Imm32(16U))};
                bine_ir.WriteShared(32, bine_merged, bine_dwordOffset);
                bine_inst.Invalidate();
                continue;
            }
            if (!bine_keep64 && bine_op == IR::Opcode::LoadSharedU64) {
                const IR::U32 bine_lo{bine_ir.LoadShared(32, false, bine_offset)};
                const IR::U32 bine_hi{bine_ir.LoadShared(32, false, bine_ir.IAdd(bine_offset, bine_ir.Imm32(4U)))};
                const IR::Value bine_value{bine_ir.PackUint2x32(bine_ir.CompositeConstruct(bine_lo, bine_hi))};
                bine_inst.ReplaceUsesWithAndRemove(bine_value);
                continue;
            }
            if (!bine_keep64 && bine_op == IR::Opcode::WriteSharedU64) {
                const IR::Value bine_halves{bine_ir.UnpackUint2x32(IR::U64{bine_inst.Arg(1)})};
                const IR::U32 bine_lo{bine_ir.CompositeExtract(bine_halves, 0)};
                const IR::U32 bine_hi{bine_ir.CompositeExtract(bine_halves, 1)};
                bine_ir.WriteShared(32, bine_lo, bine_offset);
                bine_ir.WriteShared(32, bine_hi, bine_ir.IAdd(bine_offset, bine_ir.Imm32(4U)));
                bine_inst.Invalidate();
            }
        }
    }
}

} // namespace Shader::Optimization
