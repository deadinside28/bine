// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "shader/v2/ir/rename.h"

namespace GcnV2::Ir {

u32 BitcastInBlock(Program& program, Block& block, u32 value, Type want, u32 pc) {
    if (program.Value(value).type == want) {
        return value;
    }
    return program.AddInst(block, Op::Bitcast, want, program.Value(value).uniform, {value}, 0, 0,
                           pc);
}

u32 ExtendInBlock(Program& program, Block& block, u32 value, Type want, bool sign, u32 pc) {
    if (program.Value(value).type == want) {
        return value;
    }
    return program.AddInst(block, sign ? Op::SignExtend : Op::ZeroExtend, want,
                           program.Value(value).uniform, {value}, 0, 0, pc);
}

u32 EnsureInBlock(Program& program, Block& block, u32 value, Type want, u32 pc) {
    const Type from = program.Value(value).type;
    if (from == want) {
        return value;
    }
    const u32 from_bits = BitWidth(from);
    const u32 want_bits = BitWidth(want);
    if (from_bits == want_bits) {
        return BitcastInBlock(program, block, value, want, pc);
    }
    if (from_bits == 1 && want_bits > 1) {
        return ExtendInBlock(program, block, value, want, false, pc);
    }
    if (from_bits < want_bits && !IsFloat(from)) {
        return ExtendInBlock(program, block, value, want, false, pc);
    }
    if (want_bits == 32 && from_bits == 64) {
        return program.AddInst(block, Op::Lo32, Type::B32, program.Value(value).uniform, {value}, 0,
                               0, pc);
    }
    if (want_bits == 16 && from_bits == 32) {
        return program.AddInst(block, Op::Bitcast, Type::F16, program.Value(value).uniform,
                               {value}, 0, 0, pc);
    }
    return BitcastInBlock(program, block, value, want, pc);
}

u32 RenameContext::BitcastValue(u32 value, Type want, Block& block, u32 pc) {
    return BitcastInBlock(program, block, value, want, pc);
}

u32 RenameContext::ExtendValue(u32 value, Type want, bool sign, Block& block, u32 pc) {
    return ExtendInBlock(program, block, value, want, sign, pc);
}

u32 RenameContext::EnsureType(u32 value, Type want, Block& block, u32 pc) {
    return EnsureInBlock(program, block, value, want, pc);
}

} // namespace GcnV2::Ir
