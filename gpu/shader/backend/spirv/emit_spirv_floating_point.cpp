// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Float arithmetic, transcendentals and compares. Adds, multiplies, divides and FMAs are
// NoContraction: the host compiler must not fuse what GCN computed separately.
#include "shader/backend/spirv/emit_spirv_instructions.h"
#include "shader/backend/spirv/spirv_emit_context.h"

namespace Shader::Backend::SPIRV {

namespace {

Id Exact(EmitContext& bine_ctx, Id bine_op) {
    bine_ctx.Decorate(bine_op, spv::Decoration::NoContraction);
    return bine_op;
}

} // namespace

#define UNARY(name, op, type)                                                                      \
    Id Emit##name(EmitContext& ctx, Id value) {                                                    \
        return ctx.op(type, value);                                                                \
    }
#define BINARY(name, op, type)                                                                     \
    Id Emit##name(EmitContext& ctx, Id a, Id b) {                                                  \
        return ctx.op(type, a, b);                                                                 \
    }
#define BINARY_EXACT(name, op, type)                                                               \
    Id Emit##name(EmitContext& ctx, IR::Inst*, Id a, Id b) {                                       \
        return Exact(ctx, ctx.op(type, a, b));                                                     \
    }
/// Float types in pairs: 32 and 64 bits.
#define UNARY_32_64(name, op)                                                                      \
    UNARY(name##32, op, ctx.F32[1])                                                                \
    UNARY(name##64, op, ctx.F64[1])

UNARY_32_64(FPAbs, OpFAbs)
UNARY_32_64(FPNeg, OpFNegate)
UNARY_32_64(FPRecipSqrt, OpInverseSqrt)
UNARY_32_64(FPRoundEven, OpRoundEven)
UNARY_32_64(FPFloor, OpFloor)
UNARY_32_64(FPCeil, OpCeil)
UNARY_32_64(FPTrunc, OpTrunc)
UNARY_32_64(FPFract, OpFract)
UNARY(FPExp2, OpExp2, ctx.F32[1])
UNARY(FPLog2, OpLog2, ctx.F32[1])
UNARY(FPSqrt, OpSqrt, ctx.F32[1])

BINARY_EXACT(FPAdd32, OpFAdd, ctx.F32[1])
BINARY_EXACT(FPAdd64, OpFAdd, ctx.F64[1])
BINARY_EXACT(FPSub32, OpFSub, ctx.F32[1])
BINARY_EXACT(FPMul32, OpFMul, ctx.F32[1])
BINARY_EXACT(FPMul64, OpFMul, ctx.F64[1])
BINARY_EXACT(FPDiv32, OpFDiv, ctx.F32[1])
BINARY_EXACT(FPDiv64, OpFDiv, ctx.F64[1])
// BB_GCN_NAN rules from yharnam-pc@ebd0f9d (Edouard Durand, GPL-2.0-or-later; NOTICE).
// GCN min/max return the non-NaN operand (NMin/NMax); FMin/FMax leave NaN undefined.
Id EmitFPMax32(EmitContext& bine_ctx, Id bine_a, Id bine_b) {
    if (bine_ctx.profile.gcn_nan) {
        return bine_ctx.OpNMax(bine_ctx.F32[1], bine_a, bine_b);
    }
    return bine_ctx.OpFMax(bine_ctx.F32[1], bine_a, bine_b);
}

Id EmitFPMax64(EmitContext& bine_ctx, Id bine_a, Id bine_b) {
    if (bine_ctx.profile.gcn_nan) {
        return bine_ctx.OpNMax(bine_ctx.F64[1], bine_a, bine_b);
    }
    return bine_ctx.OpFMax(bine_ctx.F64[1], bine_a, bine_b);
}

Id EmitFPMin32(EmitContext& bine_ctx, Id bine_a, Id bine_b) {
    if (bine_ctx.profile.gcn_nan) {
        return bine_ctx.OpNMin(bine_ctx.F32[1], bine_a, bine_b);
    }
    return bine_ctx.OpFMin(bine_ctx.F32[1], bine_a, bine_b);
}

Id EmitFPMin64(EmitContext& bine_ctx, Id bine_a, Id bine_b) {
    if (bine_ctx.profile.gcn_nan) {
        return bine_ctx.OpNMin(bine_ctx.F64[1], bine_a, bine_b);
    }
    return bine_ctx.OpFMin(bine_ctx.F64[1], bine_a, bine_b);
}
BINARY(FPPow, OpPow, ctx.F32[1])
BINARY(FPLdexp, OpLdexp, ctx.F32[1])

Id EmitFPFma32(EmitContext& bine_ctx, IR::Inst*, Id bine_a, Id bine_b, Id bine_c) {
    return Exact(bine_ctx, bine_ctx.OpFma(bine_ctx.F32[1], bine_a, bine_b, bine_c));
}

Id EmitFPFma64(EmitContext& bine_ctx, IR::Inst*, Id bine_a, Id bine_b, Id bine_c) {
    return Exact(bine_ctx, bine_ctx.OpFma(bine_ctx.F64[1], bine_a, bine_b, bine_c));
}

// Three-operand min/max/median: AMD's instructions where available. They leave NaN undefined,
// so the GCN rules use NMin/NMax chains instead (BB_GCN_NAN).

Id EmitFPMinTri32(EmitContext& bine_ctx, Id bine_a, Id bine_b, Id bine_c) {
    if (bine_ctx.profile.gcn_nan) {
        return bine_ctx.OpNMin(bine_ctx.F32[1], bine_a, bine_ctx.OpNMin(bine_ctx.F32[1], bine_b, bine_c));
    }
    if (bine_ctx.profile.supports_trinary_minmax) {
        return bine_ctx.OpFMin3AMD(bine_ctx.F32[1], bine_a, bine_b, bine_c);
    }
    return bine_ctx.OpFMin(bine_ctx.F32[1], bine_a, bine_ctx.OpFMin(bine_ctx.F32[1], bine_b, bine_c));
}

Id EmitFPMaxTri32(EmitContext& bine_ctx, Id bine_a, Id bine_b, Id bine_c) {
    if (bine_ctx.profile.gcn_nan) {
        return bine_ctx.OpNMax(bine_ctx.F32[1], bine_a, bine_ctx.OpNMax(bine_ctx.F32[1], bine_b, bine_c));
    }
    if (bine_ctx.profile.supports_trinary_minmax) {
        return bine_ctx.OpFMax3AMD(bine_ctx.F32[1], bine_a, bine_b, bine_c);
    }
    return bine_ctx.OpFMax(bine_ctx.F32[1], bine_a, bine_ctx.OpFMax(bine_ctx.F32[1], bine_b, bine_c));
}

/// med3(a, b, c) = max(min(a, b), min(max(a, b), c)).
Id EmitFPMedTri32(EmitContext& bine_ctx, Id bine_a, Id bine_b, Id bine_c) {
    if (bine_ctx.profile.gcn_nan) {
        // V_MED3_F32 falls back to V_MIN3_F32 when any input is NaN.
        const Id bine_abNan{bine_ctx.OpLogicalOr(bine_ctx.U1[1], bine_ctx.OpIsNan(bine_ctx.U1[1], bine_a),
                                       bine_ctx.OpIsNan(bine_ctx.U1[1], bine_b))};
        const Id bine_anyNan{bine_ctx.OpLogicalOr(bine_ctx.U1[1], bine_abNan, bine_ctx.OpIsNan(bine_ctx.U1[1], bine_c))};
        const Id bine_upper{bine_ctx.OpFMin(bine_ctx.F32[1], bine_ctx.OpFMax(bine_ctx.F32[1], bine_a, bine_b), bine_c)};
        const Id bine_med3{bine_ctx.OpFMax(bine_ctx.F32[1], bine_ctx.OpFMin(bine_ctx.F32[1], bine_a, bine_b), bine_upper)};
        const Id bine_min3{bine_ctx.OpNMin(bine_ctx.F32[1], bine_a, bine_ctx.OpNMin(bine_ctx.F32[1], bine_b, bine_c))};
        return bine_ctx.OpSelect(bine_ctx.F32[1], bine_anyNan, bine_min3, bine_med3);
    }
    if (bine_ctx.profile.supports_trinary_minmax) {
        return bine_ctx.OpFMid3AMD(bine_ctx.F32[1], bine_a, bine_b, bine_c);
    }
    const Id bine_upper{bine_ctx.OpFMin(bine_ctx.F32[1], bine_ctx.OpFMax(bine_ctx.F32[1], bine_a, bine_b), bine_c)};
    return bine_ctx.OpFMax(bine_ctx.F32[1], bine_ctx.OpFMin(bine_ctx.F32[1], bine_a, bine_b), bine_upper);
}

/// GCN sin/cos take revolutions.
Id EmitFPSin(EmitContext& bine_ctx, Id bine_value) {
    return bine_ctx.OpSin(bine_ctx.F32[1], bine_ctx.OpFMul(bine_ctx.F32[1], bine_ctx.pi_x2, bine_value));
}

Id EmitFPCos(EmitContext& bine_ctx, Id bine_value) {
    return bine_ctx.OpCos(bine_ctx.F32[1], bine_ctx.OpFMul(bine_ctx.F32[1], bine_ctx.pi_x2, bine_value));
}

Id EmitFPRecip32(EmitContext& bine_ctx, Id bine_value) {
    return bine_ctx.OpFDiv(bine_ctx.F32[1], bine_ctx.ConstF32(1.0f), bine_value);
}

Id EmitFPRecip64(EmitContext& bine_ctx, Id bine_value) {
    return bine_ctx.OpFDiv(bine_ctx.F64[1], bine_ctx.Constant(bine_ctx.F64[1], f64{1.0}), bine_value);
}

/// The clamp output modifier: with the GCN rules a NaN becomes 0 (DX10_CLAMP, assumed).
Id EmitFPSaturate32(EmitContext& bine_ctx, Id bine_value) {
    const Id bine_zero{bine_ctx.ConstF32(f32{0.0})};
    const Id bine_one{bine_ctx.ConstF32(f32{1.0})};
    if (bine_ctx.profile.gcn_nan) {
        return bine_ctx.OpNMin(bine_ctx.F32[1], bine_ctx.OpNMax(bine_ctx.F32[1], bine_value, bine_zero), bine_one);
    }
    return bine_ctx.OpFClamp(bine_ctx.F32[1], bine_value, bine_zero, bine_one);
}

Id EmitFPSaturate64(EmitContext& bine_ctx, Id bine_value) {
    const Id bine_zero{bine_ctx.Constant(bine_ctx.F64[1], f64{0.0})};
    const Id bine_one{bine_ctx.Constant(bine_ctx.F64[1], f64{1.0})};
    if (bine_ctx.profile.gcn_nan) {
        return bine_ctx.OpNMin(bine_ctx.F64[1], bine_ctx.OpNMax(bine_ctx.F64[1], bine_value, bine_zero), bine_one);
    }
    return bine_ctx.OpFClamp(bine_ctx.F64[1], bine_value, bine_zero, bine_one);
}

Id EmitFPClamp32(EmitContext& bine_ctx, Id bine_value, Id bine_minValue, Id bine_maxValue) {
    return bine_ctx.OpFClamp(bine_ctx.F32[1], bine_value, bine_minValue, bine_maxValue);
}

Id EmitFPClamp64(EmitContext& bine_ctx, Id bine_value, Id bine_minValue, Id bine_maxValue) {
    return bine_ctx.OpFClamp(bine_ctx.F64[1], bine_value, bine_minValue, bine_maxValue);
}

// frexp: the significand, or the exponent as a 32-bit integer.

Id EmitFPFrexpSig32(EmitContext& bine_ctx, Id bine_value) {
    const auto bine_frexp = bine_ctx.OpFrexpStruct(bine_ctx.frexp_result_f32, bine_value);
    return bine_ctx.OpCompositeExtract(bine_ctx.F32[1], bine_frexp, 0);
}

Id EmitFPFrexpSig64(EmitContext& bine_ctx, Id bine_value) {
    const auto bine_frexp = bine_ctx.OpFrexpStruct(bine_ctx.frexp_result_f64, bine_value);
    return bine_ctx.OpCompositeExtract(bine_ctx.F64[1], bine_frexp, 0);
}

Id EmitFPFrexpExp32(EmitContext& bine_ctx, Id bine_value) {
    const auto bine_frexp = bine_ctx.OpFrexpStruct(bine_ctx.frexp_result_f32, bine_value);
    return bine_ctx.OpBitcast(bine_ctx.U32[1], bine_ctx.OpCompositeExtract(bine_ctx.S32[1], bine_frexp, 1));
}

Id EmitFPFrexpExp64(EmitContext& bine_ctx, Id bine_value) {
    const auto bine_frexp = bine_ctx.OpFrexpStruct(bine_ctx.frexp_result_f64, bine_value);
    return bine_ctx.OpBitcast(bine_ctx.U32[1], bine_ctx.OpCompositeExtract(bine_ctx.S32[1], bine_frexp, 1));
}

// Compares (16, 32 and 64 bits alike).

#define COMPARE(name, op)                                                                          \
    BINARY(name##16, op, ctx.U1[1])                                                                \
    BINARY(name##32, op, ctx.U1[1])                                                                \
    BINARY(name##64, op, ctx.U1[1])

COMPARE(FPOrdEqual, OpFOrdEqual)
COMPARE(FPUnordEqual, OpFUnordEqual)
COMPARE(FPOrdNotEqual, OpFOrdNotEqual)
COMPARE(FPUnordNotEqual, OpFUnordNotEqual)
COMPARE(FPOrdLessThan, OpFOrdLessThan)
COMPARE(FPUnordLessThan, OpFUnordLessThan)
COMPARE(FPOrdGreaterThan, OpFOrdGreaterThan)
COMPARE(FPUnordGreaterThan, OpFUnordGreaterThan)
COMPARE(FPOrdLessThanEqual, OpFOrdLessThanEqual)
COMPARE(FPUnordLessThanEqual, OpFUnordLessThanEqual)
COMPARE(FPOrdGreaterThanEqual, OpFOrdGreaterThanEqual)
COMPARE(FPUnordGreaterThanEqual, OpFUnordGreaterThanEqual)
UNARY(FPIsNan16, OpIsNan, ctx.U1[1])
UNARY(FPIsNan32, OpIsNan, ctx.U1[1])
UNARY(FPIsNan64, OpIsNan, ctx.U1[1])
UNARY(FPIsInf32, OpIsInf, ctx.U1[1])
UNARY(FPIsInf64, OpIsInf, ctx.U1[1])

/// (Resolved by the hardware intrinsics lowering.)
void EmitFPCmpClass32(EmitContext&) {
    UNREACHABLE();
}

#undef COMPARE
#undef UNARY_32_64
#undef BINARY_EXACT
#undef BINARY
#undef UNARY

} // namespace Shader::Backend::SPIRV
