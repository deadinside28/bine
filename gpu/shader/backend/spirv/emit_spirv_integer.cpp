// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Integer arithmetic, bit operations, min/max/clamp and compares. 64-bit bit counts and scans
// are done on the 32-bit halves (Vulkan allows them on 32 bits only).
#include "shader/backend/spirv/emit_spirv_instructions.h"
#include "shader/backend/spirv/spirv_emit_context.h"

namespace Shader::Backend::SPIRV {

#define UNARY(name, op, type)                                                                      \
    Id Emit##name(EmitContext& ctx, Id value) {                                                    \
        return ctx.op(type, value);                                                                \
    }
#define BINARY(name, op, type)                                                                     \
    Id Emit##name(EmitContext& ctx, Id a, Id b) {                                                  \
        return ctx.op(type, a, b);                                                                 \
    }
/// Instructions the translator gives their IR::Inst (unused here).
#define BINARY_INST(name, op, type)                                                                \
    Id Emit##name(EmitContext& ctx, IR::Inst*, Id a, Id b) {                                       \
        return ctx.op(type, a, b);                                                                 \
    }

BINARY_INST(IAdd32, OpIAdd, ctx.U32[1])
BINARY(IAdd64, OpIAdd, ctx.U64)
BINARY(IAddCarry32, OpIAddCarry, ctx.full_result_u32x2)
BINARY(ISub32, OpISub, ctx.U32[1])
BINARY(ISub64, OpISub, ctx.U64)
BINARY(IMul32, OpIMul, ctx.U32[1])
BINARY(IMul64, OpIMul, ctx.U64)
BINARY(SDiv32, OpSDiv, ctx.U32[1])
BINARY(UDiv32, OpUDiv, ctx.U32[1])
BINARY(SMod32, OpSMod, ctx.U32[1])
BINARY(UMod32, OpUMod, ctx.U32[1])
UNARY(INeg32, OpSNegate, ctx.U32[1])
UNARY(INeg64, OpSNegate, ctx.U64)
UNARY(IAbs32, OpSAbs, ctx.U32[1])
BINARY(ShiftLeftLogical32, OpShiftLeftLogical, ctx.U32[1])
BINARY(ShiftLeftLogical64, OpShiftLeftLogical, ctx.U64)
BINARY(ShiftRightLogical32, OpShiftRightLogical, ctx.U32[1])
BINARY(ShiftRightLogical64, OpShiftRightLogical, ctx.U64)
BINARY(ShiftRightArithmetic32, OpShiftRightArithmetic, ctx.U32[1])
BINARY(ShiftRightArithmetic64, OpShiftRightArithmetic, ctx.U64)
BINARY_INST(BitwiseAnd32, OpBitwiseAnd, ctx.U32[1])
BINARY_INST(BitwiseAnd64, OpBitwiseAnd, ctx.U64)
BINARY_INST(BitwiseOr32, OpBitwiseOr, ctx.U32[1])
BINARY_INST(BitwiseOr64, OpBitwiseOr, ctx.U64)
BINARY_INST(BitwiseXor32, OpBitwiseXor, ctx.U32[1])
BINARY_INST(BitwiseXor64, OpBitwiseXor, ctx.U64)
UNARY(BitwiseNot32, OpNot, ctx.U32[1])
UNARY(BitwiseNot64, OpNot, ctx.U64)
UNARY(BitReverse32, OpBitReverse, ctx.U32[1])
UNARY(BitCount32, OpBitCount, ctx.U32[1])
UNARY(FindSMsb32, OpFindSMsb, ctx.U32[1])
UNARY(FindUMsb32, OpFindUMsb, ctx.U32[1])
UNARY(FindILsb32, OpFindILsb, ctx.U32[1])
BINARY(SMin32, OpSMin, ctx.U32[1])
BINARY(UMin32, OpUMin, ctx.U32[1])
BINARY(SMax32, OpSMax, ctx.U32[1])
BINARY(UMax32, OpUMax, ctx.U32[1])

Id EmitSMulHi(EmitContext& bine_ctx, Id bine_a, Id bine_b) {
    const auto bine_signedA{bine_ctx.OpBitcast(bine_ctx.S32[1], bine_a)};
    const auto bine_signedB{bine_ctx.OpBitcast(bine_ctx.S32[1], bine_b)};
    const auto bine_product{bine_ctx.OpSMulExtended(bine_ctx.full_result_i32x2, bine_signedA, bine_signedB)};
    const auto bine_signedHi{bine_ctx.OpCompositeExtract(bine_ctx.S32[1], bine_product, 1)};
    return bine_ctx.OpBitcast(bine_ctx.U32[1], bine_signedHi);
}

Id EmitUMulHi(EmitContext& bine_ctx, Id bine_a, Id bine_b) {
    const auto bine_product{bine_ctx.OpUMulExtended(bine_ctx.full_result_u32x2, bine_a, bine_b)};
    return bine_ctx.OpCompositeExtract(bine_ctx.U32[1], bine_product, 1);
}

Id EmitBitFieldInsert32(EmitContext& bine_ctx, Id bine_base, Id bine_insert, Id bine_offset, Id bine_count) {
    return bine_ctx.OpBitFieldInsert(bine_ctx.U32[1], bine_base, bine_insert, bine_offset, bine_count);
}

Id EmitBitFieldInsert64(EmitContext& bine_ctx, Id bine_base, Id bine_insert, Id bine_offset, Id bine_count) {
    return bine_ctx.OpBitFieldInsert(bine_ctx.U64, bine_base, bine_insert, bine_offset, bine_count);
}

Id EmitBitFieldSExtract(EmitContext& bine_ctx, IR::Inst*, Id bine_base, Id bine_offset, Id bine_count) {
    return bine_ctx.OpBitFieldSExtract(bine_ctx.U32[1], bine_base, bine_offset, bine_count);
}

Id EmitBitFieldUExtract(EmitContext& bine_ctx, IR::Inst*, Id bine_base, Id bine_offset, Id bine_count) {
    return bine_ctx.OpBitFieldUExtract(bine_ctx.U32[1], bine_base, bine_offset, bine_count);
}

Id EmitBitCount64(EmitContext& bine_ctx, Id bine_value) {
    const Id bine_halves{bine_ctx.OpBitcast(bine_ctx.U32[2], bine_value)};
    const Id bine_lo{bine_ctx.OpCompositeExtract(bine_ctx.U32[1], bine_halves, 0U)};
    const Id bine_hi{bine_ctx.OpCompositeExtract(bine_ctx.U32[1], bine_halves, 1U)};
    const Id bine_loCount{bine_ctx.OpBitCount(bine_ctx.U32[1], bine_lo)};
    const Id bine_hiCount{bine_ctx.OpBitCount(bine_ctx.U32[1], bine_hi)};
    return bine_ctx.OpIAdd(bine_ctx.U32[1], bine_loCount, bine_hiCount);
}

/// The high half's MSB + 32 if it has one, else the low half's (0 is handled by the IR).
Id EmitFindUMsb64(EmitContext& bine_ctx, Id bine_value) {
    const Id bine_halves{bine_ctx.OpBitcast(bine_ctx.U32[2], bine_value)};
    const Id bine_hi{bine_ctx.OpCompositeExtract(bine_ctx.U32[1], bine_halves, 1U)};
    const Id bine_lo{bine_ctx.OpCompositeExtract(bine_ctx.U32[1], bine_halves, 0U)};
    const Id bine_hiMsb{bine_ctx.OpFindUMsb(bine_ctx.U32[1], bine_hi)};
    const Id bine_loMsb{bine_ctx.OpFindUMsb(bine_ctx.U32[1], bine_lo)};
    const Id bine_foundHi{bine_ctx.OpINotEqual(bine_ctx.U1[1], bine_hiMsb, bine_ctx.ConstU32(u32(-1)))};
    const Id bine_shiftedHi{bine_ctx.OpIAdd(bine_ctx.U32[1], bine_hiMsb, bine_ctx.ConstU32(32u))};
    return bine_ctx.OpSelect(bine_ctx.U32[1], bine_foundHi, bine_shiftedHi, bine_loMsb);
}

/// The low half's LSB if it has one, else the high half's.
Id EmitFindILsb64(EmitContext& bine_ctx, Id bine_value) {
    const Id bine_halves{bine_ctx.OpBitcast(bine_ctx.U32[2], bine_value)};
    const Id bine_lo{bine_ctx.OpCompositeExtract(bine_ctx.U32[1], bine_halves, 0U)};
    const Id bine_hi{bine_ctx.OpCompositeExtract(bine_ctx.U32[1], bine_halves, 1U)};
    const Id bine_loLsb{bine_ctx.OpFindILsb(bine_ctx.U32[1], bine_lo)};
    const Id bine_hiLsb{bine_ctx.OpFindILsb(bine_ctx.U32[1], bine_hi)};
    const Id bine_foundLo{bine_ctx.OpINotEqual(bine_ctx.U1[1], bine_loLsb, bine_ctx.ConstU32(u32(-1)))};
    return bine_ctx.OpSelect(bine_ctx.U32[1], bine_foundLo, bine_loLsb, bine_hiLsb);
}

// Three-operand min/max/median: AMD's instructions where available.

#define TRI_MINMAX(name, amd_op, op)                                                               \
    Id Emit##name(EmitContext& ctx, Id a, Id b, Id c) {                                            \
        if (ctx.profile.supports_trinary_minmax) {                                                 \
            return ctx.amd_op(ctx.U32[1], a, b, c);                                                \
        }                                                                                          \
        return ctx.op(ctx.U32[1], a, ctx.op(ctx.U32[1], b, c));                                    \
    }

TRI_MINMAX(SMinTri32, OpSMin3AMD, OpSMin)
TRI_MINMAX(UMinTri32, OpUMin3AMD, OpUMin)
TRI_MINMAX(SMaxTri32, OpSMax3AMD, OpSMax)
TRI_MINMAX(UMaxTri32, OpUMax3AMD, OpUMax)

#undef TRI_MINMAX

Id EmitSMedTri32(EmitContext& bine_ctx, Id bine_a, Id bine_b, Id bine_c) {
    if (bine_ctx.profile.supports_trinary_minmax) {
        return bine_ctx.OpSMid3AMD(bine_ctx.U32[1], bine_a, bine_b, bine_c);
    }
    const Id bine_upper{bine_ctx.OpSMin(bine_ctx.U32[1], bine_ctx.OpSMax(bine_ctx.U32[1], bine_a, bine_b), bine_c)};
    return bine_ctx.OpSMax(bine_ctx.U32[1], bine_ctx.OpSMin(bine_ctx.U32[1], bine_a, bine_b), bine_upper);
}

Id EmitUMedTri32(EmitContext& bine_ctx, Id bine_a, Id bine_b, Id bine_c) {
    if (bine_ctx.profile.supports_trinary_minmax) {
        return bine_ctx.OpUMid3AMD(bine_ctx.U32[1], bine_a, bine_b, bine_c);
    }
    const Id bine_upper{bine_ctx.OpUMin(bine_ctx.U32[1], bine_ctx.OpUMax(bine_ctx.U32[1], bine_a, bine_b), bine_c)};
    return bine_ctx.OpUMax(bine_ctx.U32[1], bine_ctx.OpUMin(bine_ctx.U32[1], bine_a, bine_b), bine_upper);
}

/// Clamps; drivers with broken clamp instructions get min/max (signed on signed types).
Id EmitSClamp32(EmitContext& bine_ctx, IR::Inst*, Id bine_value, Id bine_min, Id bine_max) {
    if (!bine_ctx.profile.has_broken_spirv_clamp) {
        return bine_ctx.OpSClamp(bine_ctx.U32[1], bine_value, bine_min, bine_max);
    }
    bine_value = bine_ctx.OpBitcast(bine_ctx.S32[1], bine_value);
    bine_min = bine_ctx.OpBitcast(bine_ctx.S32[1], bine_min);
    bine_max = bine_ctx.OpBitcast(bine_ctx.S32[1], bine_max);
    const Id bine_result = bine_ctx.OpSMax(bine_ctx.S32[1], bine_ctx.OpSMin(bine_ctx.S32[1], bine_value, bine_max), bine_min);
    return bine_ctx.OpBitcast(bine_ctx.U32[1], bine_result);
}

Id EmitUClamp32(EmitContext& bine_ctx, IR::Inst*, Id bine_value, Id bine_min, Id bine_max) {
    if (!bine_ctx.profile.has_broken_spirv_clamp) {
        return bine_ctx.OpUClamp(bine_ctx.U32[1], bine_value, bine_min, bine_max);
    }
    return bine_ctx.OpUMax(bine_ctx.U32[1], bine_ctx.OpUMin(bine_ctx.U32[1], bine_value, bine_max), bine_min);
}

#define COMPARE(name, op)                                                                          \
    BINARY(name##32, op, ctx.U1[1])                                                                \
    BINARY(name##64, op, ctx.U1[1])

COMPARE(SLessThan, OpSLessThan)
COMPARE(ULessThan, OpULessThan)
COMPARE(IEqual, OpIEqual)
COMPARE(SLessThanEqual, OpSLessThanEqual)
COMPARE(ULessThanEqual, OpULessThanEqual)
COMPARE(SGreaterThan, OpSGreaterThan)
COMPARE(UGreaterThan, OpUGreaterThan)
COMPARE(INotEqual, OpINotEqual)
COMPARE(SGreaterThanEqual, OpSGreaterThanEqual)
COMPARE(UGreaterThanEqual, OpUGreaterThanEqual)

/// (Lowered by the hardware intrinsics pass.)
Id EmitMaskedBitCount32(EmitContext& bine_ctx, Id bine_value, Id bine_addend, bool bine_hi) {
    UNREACHABLE_MSG("Unreachable instruction");
}

#undef COMPARE
#undef BINARY_INST
#undef BINARY
#undef UNARY

} // namespace Shader::Backend::SPIRV
