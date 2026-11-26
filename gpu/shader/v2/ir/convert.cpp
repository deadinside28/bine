// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include <bit>

#include "shader/v2/ir/emitter.h"
#include "shader/v2/ir/rename.h"

namespace GcnV2::Ir {

namespace {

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

} // namespace

u32 RenameContext::BitcastValue(u32 value, Type want, Block& block, u32 pc) {
    return BitcastInBlock(program, block, value, want, pc);
}

u32 RenameContext::ExtendValue(u32 value, Type want, bool sign, Block& block, u32 pc) {
    return ExtendInBlock(program, block, value, want, sign, pc);
}

u32 RenameContext::EnsureType(u32 value, Type want, Block& block, u32 pc) {
    return EnsureInBlock(program, block, value, want, pc);
}

u32 Emitter::Emit(Op op, Type type, bool uniform, ArgList args, u32 imm, u32 flags,
                  u32 pc) {
    if (block == nullptr) {
        return NoValue;
    }
    return program.AddInst(*block, op, type, uniform, args, imm, flags, pc);
}

u32 Emitter::ConvertConst(Type type, u64 bits, bool uniform) {
    if (type == Type::B64 || type == Type::F64) {
        const u32 lo = Emit(Op::Const, Type::B32, uniform, {}, u32(bits));
        const u32 hi = Emit(Op::Const, Type::B32, uniform, {}, u32(bits >> 32));
        const u32 pair = Emit(Op::Make64, Type::B64, uniform, {lo, hi});
        return type == Type::F64 ? BitcastValue(pair, Type::F64) : pair;
    }
    return Emit(Op::Const, type, uniform, {}, u32(bits));
}

u32 Emitter::Const32(u32 bits, bool uniform) {
    return ConvertConst(Type::B32, bits, uniform);
}

u32 Emitter::Const64(u64 bits, bool uniform) {
    return ConvertConst(Type::B64, bits, uniform);
}

u32 Emitter::ConstF32(f32 value, bool uniform) {
    return ConvertConst(Type::F32, std::bit_cast<u32>(value), uniform);
}

u32 Emitter::ConstF64(f64 value, bool uniform) {
    return ConvertConst(Type::F64, std::bit_cast<u64>(value), uniform);
}

u32 Emitter::ConstF16(u16 bits, bool uniform) {
    return ConvertConst(Type::F16, bits, uniform);
}

u32 Emitter::ConstU1(bool value, bool uniform) {
    return ConvertConst(Type::U1, value ? 1 : 0, uniform);
}

u32 Emitter::BitcastValue(u32 value, Type want) {
    if (block == nullptr) {
        return value;
    }
    return BitcastInBlock(program, *block, value, want, 0);
}

u32 Emitter::ExtendValue(u32 value, Type want, bool sign) {
    if (block == nullptr) {
        return value;
    }
    return ExtendInBlock(program, *block, value, want, sign, 0);
}

u32 Emitter::EnsureType(u32 value, Type want) {
    if (block == nullptr) {
        return value;
    }
    return EnsureInBlock(program, *block, value, want, 0);
}

} // namespace GcnV2::Ir
