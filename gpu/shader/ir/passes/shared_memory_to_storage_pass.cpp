// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Compute shaders whose LDS does not fit the host's shared memory (or that alias several types
// in it without explicit workgroup layouts) get it as a storage buffer instead: one slice of
// shared_memory_size per workgroup, with LDS accesses turned into buffer accesses.
#include <bit>

#include "common/assert.h"
#include "shader/ir/ir_emitter.h"
#include "shader/ir/passes/ir_passes.h"
#include "shader/ir/program.h"
#include "shader/profile.h"
#include "shader/runtime_info.h"

namespace Shader::Optimization {

namespace {

using IR::Opcode;

/// The type an LDS access works on; Void for other instructions.
IR::Type SharedAccessType(Opcode bine_op) {
    switch (bine_op) {
    case Opcode::WriteSharedU16:
    case Opcode::LoadSharedU16:
        return IR::Type::U16;
    case Opcode::SharedAtomicXor32:
    case Opcode::SharedAtomicAnd32:
    [[fallthrough]];
    case Opcode::SharedAtomicDec32:
    case Opcode::LoadSharedU32:
    [[fallthrough]];
    case Opcode::WriteSharedU32:
    case Opcode::SharedAtomicIAdd32:
    [[fallthrough]];
    case Opcode::SharedAtomicISub32:
    case Opcode::SharedAtomicSMin32:
    [[fallthrough]];
    case Opcode::SharedAtomicUMin32:
    case Opcode::SharedAtomicSMax32:
    [[fallthrough]];
    case Opcode::SharedAtomicUMax32:
    case Opcode::SharedAtomicInc32:
    [[fallthrough]];
    case Opcode::SharedAtomicOr32:
    case Opcode::SharedAtomicCmpSwap32:
    [[fallthrough]];
        return IR::Type::U32;
    case Opcode::SharedAtomicXor64:
    case Opcode::SharedAtomicAnd64:
    [[fallthrough]];
    case Opcode::SharedAtomicDec64:
    case Opcode::LoadSharedU64:
    [[fallthrough]];
    case Opcode::WriteSharedU64:
    case Opcode::SharedAtomicIAdd64:
    [[fallthrough]];
    case Opcode::SharedAtomicISub64:
    case Opcode::SharedAtomicSMin64:
    [[fallthrough]];
    case Opcode::SharedAtomicUMin64:
    case Opcode::SharedAtomicSMax64:
    [[fallthrough]];
    case Opcode::SharedAtomicUMax64:
    case Opcode::SharedAtomicInc64:
    [[fallthrough]];
    case Opcode::SharedAtomicOr64:
    case Opcode::SharedAtomicCmpSwap64:
    [[fallthrough]];
        return IR::Type::U64;
    default:
        return IR::Type::Void;
    }
}

IR::Type UsedSharedTypes(const IR::Program& bine_program) {
    IR::Type bine_types = IR::Type::Void;
    for (IR::Block* const bine_block : bine_program.blocks) {
        for (const IR::Inst& bine_inst : bine_block->Instructions()) {
            bine_types |= SharedAccessType(bine_inst.GetOpcode());
        }
    }
    return bine_types;
}

/// Replaces one LDS access with the buffer access at `address`.
void Lower(IR::IREmitter& bine_ir, IR::Inst& bine_inst, const IR::U32& bine_handle, const IR::U32& bine_address) {
    const IR::Value bine_data = bine_inst.NumArgs() > 1 ? bine_inst.Arg(1) : IR::Value{};
    switch (const Opcode bine_op = bine_inst.GetOpcode()) {
    case Opcode::SharedAtomicIAdd32:
    case Opcode::SharedAtomicIAdd64:
        bine_inst.ReplaceUsesWithAndRemove(bine_ir.BufferAtomicIAdd(bine_handle, bine_address, bine_data, {}));
        break;
    case Opcode::SharedAtomicISub32:
    case Opcode::SharedAtomicISub64:
        bine_inst.ReplaceUsesWithAndRemove(bine_ir.BufferAtomicISub(bine_handle, bine_address, bine_data, {}));
        break;
    case Opcode::SharedAtomicSMin32:
    case Opcode::SharedAtomicUMin32:
    case Opcode::SharedAtomicSMin64:
    case Opcode::SharedAtomicUMin64: {
        const bool bine_isSigned =
            bine_op == Opcode::SharedAtomicSMin32 || bine_op == Opcode::SharedAtomicSMin64;
        bine_inst.ReplaceUsesWithAndRemove(bine_ir.BufferAtomicIMin(bine_handle, bine_address, bine_data, bine_isSigned, {}));
        break;
    }
    case Opcode::SharedAtomicSMax32:
    case Opcode::SharedAtomicUMax32:
    case Opcode::SharedAtomicSMax64:
    case Opcode::SharedAtomicUMax64: {
        const bool bine_isSigned =
            bine_op == Opcode::SharedAtomicSMax32 || bine_op == Opcode::SharedAtomicSMax64;
        bine_inst.ReplaceUsesWithAndRemove(bine_ir.BufferAtomicIMax(bine_handle, bine_address, bine_data, bine_isSigned, {}));
        break;
    }
    case Opcode::SharedAtomicInc32:
        bine_inst.ReplaceUsesWithAndRemove(bine_ir.BufferAtomicInc(bine_handle, bine_address, {}));
        break;
    case Opcode::SharedAtomicDec32:
        bine_inst.ReplaceUsesWithAndRemove(bine_ir.BufferAtomicDec(bine_handle, bine_address, {}));
        break;
    case Opcode::SharedAtomicAnd32:
    case Opcode::SharedAtomicAnd64:
        bine_inst.ReplaceUsesWithAndRemove(bine_ir.BufferAtomicAnd(bine_handle, bine_address, bine_data, {}));
        break;
    case Opcode::SharedAtomicOr32:
    case Opcode::SharedAtomicOr64:
        bine_inst.ReplaceUsesWithAndRemove(bine_ir.BufferAtomicOr(bine_handle, bine_address, bine_data, {}));
        break;
    case Opcode::SharedAtomicXor32:
    case Opcode::SharedAtomicXor64:
        bine_inst.ReplaceUsesWithAndRemove(bine_ir.BufferAtomicXor(bine_handle, bine_address, bine_data, {}));
        break;
    case Opcode::SharedAtomicCmpSwap32:
    case Opcode::SharedAtomicCmpSwap64:
        bine_inst.ReplaceUsesWithAndRemove(
            bine_ir.BufferAtomicCmpSwap(bine_handle, bine_address, bine_data, bine_inst.Arg(2), {}));
        break;
    case Opcode::WriteSharedU16:
        bine_ir.StoreBufferU16(bine_handle, bine_address, IR::U16{bine_data}, {});
        bine_inst.Invalidate();
        break;
    case Opcode::WriteSharedU32: {
        bine_ir.StoreBufferU32(1U, bine_handle, bine_address, bine_data, {});
        bine_inst.Invalidate();
        break;
    }
    case Opcode::WriteSharedU64:
        bine_ir.StoreBufferU64(bine_handle, bine_address, IR::U64{bine_data}, {});
        bine_inst.Invalidate();
        break;
    case Opcode::LoadSharedU16:
        bine_inst.ReplaceUsesWithAndRemove(bine_ir.LoadBufferU16(bine_handle, bine_address, {}));
        break;
    case Opcode::LoadSharedU32:
        bine_inst.ReplaceUsesWithAndRemove(bine_ir.LoadBufferU32(1, bine_handle, bine_address, {}));
        break;
    case Opcode::LoadSharedU64:
        bine_inst.ReplaceUsesWithAndRemove(bine_ir.LoadBufferU64(bine_handle, bine_address, {}));
        break;
    default:
        UNREACHABLE_MSG("LDS access {} has no buffer form", bine_op);
    }
}

} // namespace

void SharedMemoryToStoragePass(IR::Program& bine_program, const RuntimeInfo& bine_runtimeInfo,
                               const Profile& bine_profile) {
    if (bine_program.info.hw_stage != HwStage::Compute) {
        return;
    }
    const u32 bine_sharedMemorySize = bine_runtimeInfo.hw.cs.shared_memory_size;
    const IR::Type bine_usedTypes = UsedSharedTypes(bine_program);
    if (bine_usedTypes == IR::Type::Void) {
        return;
    }
    const bool bine_fits = bine_sharedMemorySize <= bine_profile.max_shared_memory_size;
    const bool bine_oneType = std::popcount(static_cast<u32>(bine_usedTypes)) == 1;
    if (bine_fits && (bine_profile.supports_workgroup_explicit_memory_layout || bine_oneType)) {
        return;
    }

    const u32 bine_binding = static_cast<u32>(bine_program.info.buffers.size());
    BufferResource bine_buffer{};
    bine_buffer.used_types = bine_usedTypes;
    bine_buffer.buffer_type = BufferType::SharedMemory;
    bine_buffer.is_written = true;
    bine_program.info.buffers.push_back(bine_buffer);
    for (IR::Block* const bine_block : bine_program.blocks) {
        for (IR::Inst& bine_inst : bine_block->Instructions()) {
            if (SharedAccessType(bine_inst.GetOpcode()) == IR::Type::Void) {
                continue;
            }
            IR::IREmitter bine_ir{*bine_block, IR::Block::InstructionList::s_iterator_to(bine_inst)};
            const IR::U32 bine_handle = bine_ir.Imm32(bine_binding);
            const IR::U32 bine_workgroup = bine_ir.GetAttributeU32(IR::Attribute::WorkgroupIndex);
            const IR::U32 bine_offset = bine_ir.IMul(bine_workgroup, bine_ir.Imm32(bine_sharedMemorySize));
            const IR::U32 bine_address = bine_ir.IAdd(IR::U32{bine_inst.Arg(0)}, bine_offset);
            Lower(bine_ir, bine_inst, bine_handle, bine_address);
        }
    }
}

} // namespace Shader::Optimization
