// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// VOP1/VOP2/VOP3/VOPC/VOP3P dispatch. Plain arithmetic is written here as the operation on
// its sources (read in operand order) through the Vop* templates; instructions with more to
// them are in vector_alu_ops.cpp.
#include <type_traits>

#include "shader/frontend/translate/translate.h"
#include "shader/ir/attribute.h"
#include "shader/profile.h"

namespace Shader::Gcn {

template <typename T>
T Translator::ReadSrc(const InstOperand& lf_operand) {
    if constexpr (std::is_same_v<T, IR::U64> || std::is_same_v<T, IR::F64>) {
        return GetSrc64<T>(lf_operand);
    } else {
        return GetSrc<T>(lf_operand);
    }
}

#define WRITE_DST(lf_value)                                                                           \
    if constexpr (lf_dst64) {                                                                         \
        SetDst64(lf_inst.dst[0], lf_value);                                                              \
    } else {                                                                                       \
        SetDst(lf_inst.dst[0], lf_value);                                                                \
    }

template <typename T, bool lf_dst64, typename Op>
void Translator::VopUnary(const GcnInst& lf_inst, Op&& lf_op) {
    const T lf_a = ReadSrc<T>(lf_inst.src[0]);
    WRITE_DST(lf_op(lf_a));
}

template <typename T, bool lf_dst64, typename Op>
void Translator::VopBinary(const GcnInst& lf_inst, Op&& lf_op) {
    const T lf_a = ReadSrc<T>(lf_inst.src[0]);
    const T lf_b = ReadSrc<T>(lf_inst.src[1]);
    WRITE_DST(lf_op(lf_a, lf_b));
}

template <typename T, bool lf_dst64, typename Op>
void Translator::VopTernary(const GcnInst& lf_inst, Op&& lf_op) {
    const T lf_a = ReadSrc<T>(lf_inst.src[0]);
    const T lf_b = ReadSrc<T>(lf_inst.src[1]);
    const T lf_c = ReadSrc<T>(lf_inst.src[2]);
    WRITE_DST(lf_op(lf_a, lf_b, lf_c));
}

#undef WRITE_DST

template <typename T, bool lf_is_signed, typename Op>
void Translator::Vop16(const GcnInst& lf_inst, Op&& lf_op) {
    const T lf_a = GetSrc16<T, lf_is_signed>(lf_inst.src[0]);
    const T lf_b = GetSrc16<T, lf_is_signed>(lf_inst.src[1]);
    if constexpr (std::is_invocable_v<Op&, T, T>) {
        SetDst16<lf_is_signed>(lf_inst.dst[0], lf_op(lf_a, lf_b));
    } else {
        const T lf_c = GetSrc16<T, lf_is_signed>(lf_inst.src[2]);
        SetDst16<lf_is_signed>(lf_inst.dst[0], lf_op(lf_a, lf_b, lf_c));
    }
}

template <typename T, bool lf_is_signed, typename Op>
void Translator::VopPacked(const GcnInst& lf_inst, Op&& lf_op) {
    const auto lf_a = GetSrcPk<T, lf_is_signed>(lf_inst.src[0]);
    const auto lf_b = GetSrcPk<T, lf_is_signed>(lf_inst.src[1]);
    if constexpr (std::is_invocable_v<Op&, T, T>) {
        const auto lf_lo = lf_op(lf_a.first, lf_b.first);
        const auto lf_hi = lf_op(lf_a.second, lf_b.second);
        SetDstPk<T, lf_is_signed>(lf_inst.dst[0], {lf_lo, lf_hi});
    } else {
        const auto lf_c = GetSrcPk<T, lf_is_signed>(lf_inst.src[2]);
        const auto lf_lo = lf_op(lf_a.first, lf_b.first, lf_c.first);
        const auto lf_hi = lf_op(lf_a.second, lf_b.second, lf_c.second);
        SetDstPk<T, lf_is_signed>(lf_inst.dst[0], {lf_lo, lf_hi});
    }
}

/// VOPC: D (VCC or an SGPR pair) = the lanes' compare results; V_CMPX also writes EXEC, and
/// both get EXEC & result (inactive lanes clear).
template <typename T>
void Translator::V_CMP(ConditionOp lf_op, bool lf_is_signed, bool lf_set_exec, const GcnInst& lf_inst,
                       bool lf_negated) {
    constexpr bool lf_is_float = std::is_same_v<T, IR::F32> || std::is_same_v<T, IR::F64>;
    // A negated compare is true for NaN, so it is the unordered form of the inverse compare.
    const bool lf_ordered = !lf_negated || !profile.gcn_nan;
    const T lf_src0 = ReadSrc<T>(lf_inst.src[0]);
    const T lf_src1 = ReadSrc<T>(lf_inst.src[1]);
    const IR::U1 lf_result = [&] -> IR::U1 {
        switch (lf_op) {
        case ConditionOp::F:
            return ir.Imm1(false);
        case ConditionOp::TRU:
            return ir.Imm1(true);
        default:
            break;
        }
        if constexpr (lf_is_float) {
            switch (lf_op) {
            case ConditionOp::EQ:
                return ir.FPEqual(lf_src0, lf_src1, lf_ordered);
            case ConditionOp::LG:
                return ir.FPNotEqual(lf_src0, lf_src1, lf_ordered);
            case ConditionOp::GT:
                return ir.FPGreaterThan(lf_src0, lf_src1, lf_ordered);
            case ConditionOp::LT:
                return ir.FPLessThan(lf_src0, lf_src1, lf_ordered);
            case ConditionOp::LE:
                return ir.FPLessThanEqual(lf_src0, lf_src1, lf_ordered);
            case ConditionOp::GE:
                return ir.FPGreaterThanEqual(lf_src0, lf_src1, lf_ordered);
            case ConditionOp::U:
                return ir.LogicalOr(ir.FPIsNan(lf_src0), ir.FPIsNan(lf_src1));
            default:
                UNREACHABLE();
            }
        } else {
            switch (lf_op) {
            case ConditionOp::EQ:
                return ir.IEqual(lf_src0, lf_src1);
            case ConditionOp::LG:
                return ir.INotEqual(lf_src0, lf_src1);
            case ConditionOp::GT:
                return ir.IGreaterThan(lf_src0, lf_src1, lf_is_signed);
            case ConditionOp::LT:
                return ir.ILessThan(lf_src0, lf_src1, lf_is_signed);
            case ConditionOp::LE:
                return ir.ILessThanEqual(lf_src0, lf_src1, lf_is_signed);
            case ConditionOp::GE:
                return ir.IGreaterThanEqual(lf_src0, lf_src1, lf_is_signed);
            default:
                UNREACHABLE();
            }
        }
    }();
    if (lf_set_exec) {
        const IR::U1 lf_masked{ir.LogicalAnd(ir.GetExec(), lf_result)};
        ir.SetExec(lf_masked);
        SetDst64(lf_inst.dst[1], ir.Ballot(lf_masked));
        return;
    }
    SetDst64(lf_inst.dst[1], ir.Ballot(lf_result));
}

void Translator::EmitVectorAlu(const GcnInst& lf_inst) {
    using F32 = IR::F32;
    using F64 = IR::F64;
    using U32 = IR::U32;
    using U64 = IR::U64;
    using enum ConditionOp;
    constexpr bool lf_Wide = true; // a 64-bit result
    const auto lf_sh5 = [&](const U32& lf_amount) { return ir.BitwiseAnd(lf_amount, ir.Imm32(0x1F)); };
    const auto lf_sh6 = [&](const U64& lf_amount) { return ir.BitwiseAnd(lf_amount, ir.Imm64(u64(0x3F))); };
    const auto lf_sh4 = [&](const U32& lf_amount) { return ir.BitwiseAnd(lf_amount, ir.Imm32(0xF)); };

    switch (lf_inst.opcode) {
    // VOP2
    case Opcode::V_CNDMASK_B32:
        return V_CNDMASK_B32(lf_inst);
    case Opcode::V_READLANE_B32:
        return V_READLANE_B32(lf_inst);
    case Opcode::V_WRITELANE_B32:
        return V_WRITELANE_B32(lf_inst);
    case Opcode::V_ADD_F32:
        return VopBinary<F32>(lf_inst, [&](F32 lf_a, F32 lf_b) { return ir.FPAdd(lf_a, lf_b); });
    case Opcode::V_SUB_F32:
        return VopBinary<F32>(lf_inst, [&](F32 lf_a, F32 lf_b) { return ir.FPSub(lf_a, lf_b); });
    case Opcode::V_SUBREV_F32:
        return VopBinary<F32>(lf_inst, [&](F32 lf_a, F32 lf_b) { return ir.FPSub(lf_b, lf_a); });
    case Opcode::V_MAC_LEGACY_F32:
        return V_MAC_LEGACY_F32(lf_inst);
    case Opcode::V_MAC_F32:
        return V_MAC_F32(lf_inst);
    case Opcode::V_MUL_LEGACY_F32:
        return V_MUL_LEGACY_F32(lf_inst);
    case Opcode::V_MUL_F32:
        return V_MUL_F32(lf_inst);
    case Opcode::V_MUL_I32_I24:
        return V_MUL_I32_I24(lf_inst, true);
    case Opcode::V_MUL_U32_U24:
        return V_MUL_I32_I24(lf_inst, false);
    case Opcode::V_MIN_LEGACY_F32:
        return V_MIN_F32(lf_inst, true);
    case Opcode::V_MAX_LEGACY_F32:
        return V_MAX_F32(lf_inst, true);
    case Opcode::V_MIN_F32:
        return V_MIN_F32(lf_inst, false);
    case Opcode::V_MAX_F32:
        return V_MAX_F32(lf_inst);
    case Opcode::V_MIN_I32:
        return VopBinary<U32>(lf_inst, [&](U32 lf_a, U32 lf_b) { return ir.SMin(lf_a, lf_b); });
    case Opcode::V_MAX_I32:
        return VopBinary<U32>(lf_inst, [&](U32 lf_a, U32 lf_b) { return ir.IMax(lf_a, lf_b, true); });
    case Opcode::V_MIN_U32:
        return VopBinary<U32>(lf_inst, [&](U32 lf_a, U32 lf_b) { return ir.IMin(lf_a, lf_b, false); });
    case Opcode::V_MAX_U32:
        return VopBinary<U32>(lf_inst, [&](U32 lf_a, U32 lf_b) { return ir.IMax(lf_a, lf_b, false); });
    case Opcode::V_LSHR_B32:
        return VopBinary<U32>(lf_inst, [&](U32 lf_a, U32 lf_b) { return ir.ShiftRightLogical(lf_a, lf_sh5(lf_b)); });
    case Opcode::V_LSHRREV_B32:
        return VopBinary<U32>(lf_inst, [&](U32 lf_a, U32 lf_b) { return ir.ShiftRightLogical(lf_b, lf_sh5(lf_a)); });
    case Opcode::V_ASHR_I32:
        return VopBinary<U32>(lf_inst,
                              [&](U32 lf_a, U32 lf_b) { return ir.ShiftRightArithmetic(lf_a, lf_sh5(lf_b)); });
    case Opcode::V_ASHRREV_I32:
        return VopBinary<U32>(lf_inst,
                              [&](U32 lf_a, U32 lf_b) { return ir.ShiftRightArithmetic(lf_b, lf_sh5(lf_a)); });
    case Opcode::V_LSHL_B32:
        return VopBinary<U32>(lf_inst, [&](U32 lf_a, U32 lf_b) { return ir.ShiftLeftLogical(lf_a, lf_sh5(lf_b)); });
    case Opcode::V_LSHLREV_B32:
        return VopBinary<U32>(lf_inst, [&](U32 lf_a, U32 lf_b) { return ir.ShiftLeftLogical(lf_b, lf_sh5(lf_a)); });
    case Opcode::V_AND_B32:
        return VopBinary<U32>(lf_inst, [&](U32 lf_a, U32 lf_b) { return ir.BitwiseAnd(lf_a, lf_b); });
    case Opcode::V_OR_B32:
        return VopBinary<U32>(lf_inst, [&](U32 lf_a, U32 lf_b) { return U32{ir.BitwiseOr(lf_a, lf_b)}; });
    case Opcode::V_XOR_B32:
        return VopBinary<U32>(lf_inst, [&](U32 lf_a, U32 lf_b) { return U32{ir.BitwiseXor(lf_a, lf_b)}; });
    case Opcode::V_BFM_B32:
        return V_BFM_B32(lf_inst);
    case Opcode::V_MADMK_F32: // D = S0 * K + S1
        return VopTernary<F32>(
            lf_inst, [&](F32 lf_a, F32 lf_b, F32 lf_k) { return ir.FPAdd(ir.FPMul(lf_a, lf_k), lf_b); });
    case Opcode::V_MADAK_F32: // D = S0 * S1 + K
    case Opcode::V_FMA_F32:
        return VopTernary<F32>(lf_inst, [&](F32 lf_a, F32 lf_b, F32 lf_c) { return ir.FPFma(lf_a, lf_b, lf_c); });
    case Opcode::V_BCNT_U32_B32:
        return VopBinary<U32>(lf_inst, [&](U32 lf_a, U32 lf_b) { return ir.IAdd(ir.BitCount(lf_a), lf_b); });
    case Opcode::V_MBCNT_LO_U32_B32:
        return VopBinary<U32>(lf_inst, [&](U32 lf_a, U32 lf_b) { return ir.MaskedBitCount(lf_a, lf_b, false); });
    case Opcode::V_MBCNT_HI_U32_B32:
        return VopBinary<U32>(lf_inst, [&](U32 lf_a, U32 lf_b) { return ir.MaskedBitCount(lf_a, lf_b, true); });
    case Opcode::V_ADD_I32:
        return V_ADD_I32(lf_inst);
    case Opcode::V_SUB_I32:
        return V_SUB_I32(lf_inst);
    case Opcode::V_SUBREV_I32:
        return V_SUBREV_I32(lf_inst);
    case Opcode::V_ADDC_U32:
        return V_ADDC_U32(lf_inst);
    case Opcode::V_SUBB_U32:
        return V_SUBB_U32(lf_inst);
    case Opcode::V_SUBBREV_U32:
        return V_SUBBREV_U32(lf_inst);
    case Opcode::V_LDEXP_F32:
        return V_LDEXP_F32(lf_inst);
    case Opcode::V_CVT_PKNORM_U16_F32:
        return V_CVT_PKNORM_U16_F32(lf_inst);
    case Opcode::V_CVT_PKNORM_I16_F32:
        return V_CVT_PKNORM_I16_F32(lf_inst);
    case Opcode::V_CVT_PKRTZ_F16_F32:
        return V_CVT_PKRTZ_F16_F32(lf_inst);
    case Opcode::V_ADD_F16:
        return Vop16<F32>(lf_inst, [&](F32 lf_a, F32 lf_b) { return ir.FPAdd(lf_a, lf_b); });
    case Opcode::V_SUB_F16:
        return Vop16<F32>(lf_inst, [&](F32 lf_a, F32 lf_b) { return ir.FPSub(lf_a, lf_b); });
    case Opcode::V_MUL_F16:
        return Vop16<F32>(lf_inst, [&](F32 lf_a, F32 lf_b) { return ir.FPMul(lf_a, lf_b); });
    case Opcode::V_MAX_F16:
        return Vop16<F32>(lf_inst, [&](F32 lf_a, F32 lf_b) { return ir.FPMax(lf_a, lf_b); });
    case Opcode::V_MIN_F16:
        return Vop16<F32>(lf_inst, [&](F32 lf_a, F32 lf_b) { return ir.FPMin(lf_a, lf_b); });

    // VOP1
    case Opcode::V_MOV_B32:
        return V_MOV(lf_inst);
    case Opcode::V_READFIRSTLANE_B32:
        return V_READFIRSTLANE_B32(lf_inst);
    case Opcode::V_CVT_I32_F64:
        return VopUnary<F64>(lf_inst, [&](F64 lf_a) { return ir.ConvertFToS(32, lf_a); });
    case Opcode::V_CVT_F64_I32:
        return VopUnary<U32, lf_Wide>(lf_inst, [&](U32 lf_a) { return ir.ConvertSToF(64, 32, lf_a); });
    case Opcode::V_CVT_F64_U32:
        return VopUnary<U32, lf_Wide>(lf_inst, [&](U32 lf_a) { return ir.ConvertUToF(64, 32, lf_a); });
    case Opcode::V_CVT_F32_I32:
        return VopUnary<U32>(lf_inst, [&](U32 lf_a) { return ir.ConvertSToF(32, 32, lf_a); });
    case Opcode::V_CVT_F32_U32:
        return VopUnary<U32>(lf_inst, [&](U32 lf_a) { return ir.ConvertUToF(32, 32, lf_a); });
    case Opcode::V_CVT_U32_F32:
        return VopUnary<F32>(lf_inst, [&](F32 lf_a) { return ir.ConvertFToU(32, lf_a); });
    case Opcode::V_CVT_I32_F32:
        return VopUnary<F32>(lf_inst, [&](F32 lf_a) { return ir.ConvertFToS(32, lf_a); });
    case Opcode::V_CVT_F16_F32:
        return V_CVT_F16_F32(lf_inst);
    case Opcode::V_CVT_F32_F16:
        return V_CVT_F32_F16(lf_inst);
    case Opcode::V_CVT_FLR_I32_F32:
        return VopUnary<F32>(lf_inst, [&](F32 lf_a) { return ir.ConvertFToI(32, true, ir.FPFloor(lf_a)); });
    case Opcode::V_CVT_RPI_I32_F32: // round half up
        return VopUnary<F32>(lf_inst, [&](F32 lf_a) {
            return ir.ConvertFToI(32, true, ir.FPFloor(ir.FPAdd(lf_a, ir.Imm32(0.5f))));
        });
    case Opcode::V_CVT_F32_F64:
        return VopUnary<F64>(lf_inst, [&](F64 lf_a) { return ir.FPConvert(32, lf_a); });
    case Opcode::V_CVT_F64_F32:
        return VopUnary<F32, lf_Wide>(lf_inst, [&](F32 lf_a) { return ir.FPConvert(64, lf_a); });
    case Opcode::V_CVT_OFF_F32_I4:
        return V_CVT_OFF_F32_I4(lf_inst);
    case Opcode::V_CVT_F32_UBYTE0:
        return V_CVT_F32_UBYTE(0, lf_inst);
    case Opcode::V_CVT_F32_UBYTE1:
        return V_CVT_F32_UBYTE(1, lf_inst);
    case Opcode::V_CVT_F32_UBYTE2:
        return V_CVT_F32_UBYTE(2, lf_inst);
    case Opcode::V_CVT_F32_UBYTE3:
        return V_CVT_F32_UBYTE(3, lf_inst);
    case Opcode::V_FLOOR_F64:
        return VopUnary<F64, lf_Wide>(lf_inst, [&](F64 lf_a) { return ir.FPFloor(lf_a); });
    case Opcode::V_FRACT_F64:
        return VopUnary<F64, lf_Wide>(lf_inst, [&](F64 lf_a) { return ir.FPFract(lf_a); });
    case Opcode::V_RCP_F64:
        return VopUnary<F64, lf_Wide>(lf_inst, [&](F64 lf_a) { return ir.FPRecip(lf_a); });
    case Opcode::V_FREXP_MANT_F64:
        return VopUnary<F64, lf_Wide>(lf_inst, [&](F64 lf_a) { return ir.FPFrexpSig(lf_a); });
    case Opcode::V_FREXP_EXP_I32_F64:
        return VopUnary<F64>(lf_inst, [&](F64 lf_a) { return ir.FPFrexpExp(lf_a); });
    case Opcode::V_FRACT_F32:
        return VopUnary<F32>(lf_inst, [&](F32 lf_a) { return ir.FPFract(lf_a); });
    case Opcode::V_TRUNC_F32:
        return VopUnary<F32>(lf_inst, [&](F32 lf_a) { return ir.FPTrunc(lf_a); });
    case Opcode::V_CEIL_F32:
        return VopUnary<F32>(lf_inst, [&](F32 lf_a) { return ir.FPCeil(lf_a); });
    case Opcode::V_RNDNE_F32:
        return VopUnary<F32>(lf_inst, [&](F32 lf_a) { return ir.FPRoundEven(lf_a); });
    case Opcode::V_FLOOR_F32:
        return VopUnary<F32>(lf_inst, [&](F32 lf_a) { return ir.FPFloor(lf_a); });
    case Opcode::V_EXP_F32:
        return VopUnary<F32>(lf_inst, [&](F32 lf_a) { return ir.FPExp2(lf_a); });
    case Opcode::V_LOG_CLAMP_F32:
    case Opcode::V_LOG_F32:
        return VopUnary<F32>(lf_inst, [&](F32 lf_a) { return ir.FPLog2(lf_a); });
    case Opcode::V_RCP_F32:
    case Opcode::V_RCP_IFLAG_F32:
        return VopUnary<F32>(lf_inst, [&](F32 lf_a) { return ir.FPRecip(lf_a); });
    case Opcode::V_RCP_CLAMP_F32:
        return V_RCP_CLAMP_F32(lf_inst);
    case Opcode::V_RCP_LEGACY_F32:
        return V_RCP_LEGACY_F32(lf_inst);
    case Opcode::V_RSQ_F32:
    case Opcode::V_RSQ_LEGACY_F32:
        return VopUnary<F32>(lf_inst, [&](F32 lf_a) { return ir.FPRecipSqrt(lf_a); });
    case Opcode::V_RSQ_CLAMP_F32:
        return V_RSQ_CLAMP_F32(lf_inst);
    case Opcode::V_SQRT_F32:
        return VopUnary<F32>(lf_inst, [&](F32 lf_a) { return ir.FPSqrt(lf_a); });
    case Opcode::V_SIN_F32:
        return VopUnary<F32>(lf_inst, [&](F32 lf_a) { return ir.FPSin(lf_a); });
    case Opcode::V_COS_F32:
        return VopUnary<F32>(lf_inst, [&](F32 lf_a) { return ir.FPCos(lf_a); });
    case Opcode::V_FREXP_EXP_I32_F32:
        return VopUnary<F32>(lf_inst, [&](F32 lf_a) { return ir.FPFrexpExp(lf_a); });
    case Opcode::V_FREXP_MANT_F32:
        return VopUnary<F32>(lf_inst, [&](F32 lf_a) { return ir.FPFrexpSig(lf_a); });
    case Opcode::V_NOT_B32:
        return VopUnary<U32>(lf_inst, [&](U32 lf_a) { return ir.BitwiseNot(lf_a); });
    case Opcode::V_BFREV_B32:
        return VopUnary<U32>(lf_inst, [&](U32 lf_a) { return ir.BitReverse(lf_a); });
    case Opcode::V_FFBL_B32:
        return VopUnary<U32>(lf_inst, [&](U32 lf_a) { return ir.FindILsb(lf_a); });
    case Opcode::V_FFBH_U32:
        return V_FFBH_U32(lf_inst);
    case Opcode::V_FFBH_I32:
        return V_FFBH_I32(lf_inst);
    case Opcode::V_MOVRELD_B32:
        return V_MOVRELD_B32(lf_inst);
    case Opcode::V_MOVRELS_B32:
        return V_MOVRELS_B32(lf_inst);
    case Opcode::V_MOVRELSD_B32:
        return V_MOVRELSD_B32(lf_inst);

    // VOPC (the N* forms are the negated compares, which equal the plain ones but for NaN)
    case Opcode::V_CMP_F_F32:
        return V_CMP<F32>(F, false, false, lf_inst);
    case Opcode::V_CMP_LT_F32:
        return V_CMP<F32>(LT, false, false, lf_inst);
    case Opcode::V_CMP_NGE_F32:
        return V_CMP<F32>(LT, false, false, lf_inst, true);
    case Opcode::V_CMP_EQ_F32:
        return V_CMP<F32>(EQ, false, false, lf_inst);
    case Opcode::V_CMP_NLG_F32:
        return V_CMP<F32>(EQ, false, false, lf_inst, true);
    case Opcode::V_CMP_LE_F32:
        return V_CMP<F32>(LE, false, false, lf_inst);
    case Opcode::V_CMP_NGT_F32:
        return V_CMP<F32>(LE, false, false, lf_inst, true);
    case Opcode::V_CMP_GT_F32:
        return V_CMP<F32>(GT, false, false, lf_inst);
    case Opcode::V_CMP_NLE_F32:
        return V_CMP<F32>(GT, false, false, lf_inst, true);
    case Opcode::V_CMP_LG_F32:
        return V_CMP<F32>(LG, false, false, lf_inst);
    case Opcode::V_CMP_NEQ_F32:
        return V_CMP<F32>(LG, false, false, lf_inst, true);
    case Opcode::V_CMP_GE_F32:
        return V_CMP<F32>(GE, false, false, lf_inst);
    case Opcode::V_CMP_NLT_F32:
        return V_CMP<F32>(GE, false, false, lf_inst, true);
    case Opcode::V_CMP_U_F32:
        return V_CMP<F32>(U, false, false, lf_inst);
    case Opcode::V_CMPX_F_F32:
        return V_CMP<F32>(F, false, true, lf_inst);
    case Opcode::V_CMPX_LT_F32:
        return V_CMP<F32>(LT, false, true, lf_inst);
    case Opcode::V_CMPX_NGE_F32:
        return V_CMP<F32>(LT, false, true, lf_inst, true);
    case Opcode::V_CMPX_EQ_F32:
        return V_CMP<F32>(EQ, false, true, lf_inst);
    case Opcode::V_CMPX_NLG_F32:
        return V_CMP<F32>(EQ, false, true, lf_inst, true);
    case Opcode::V_CMPX_LE_F32:
        return V_CMP<F32>(LE, false, true, lf_inst);
    case Opcode::V_CMPX_NGT_F32:
        return V_CMP<F32>(LE, false, true, lf_inst, true);
    case Opcode::V_CMPX_GT_F32:
        return V_CMP<F32>(GT, false, true, lf_inst);
    case Opcode::V_CMPX_NLE_F32:
        return V_CMP<F32>(GT, false, true, lf_inst, true);
    case Opcode::V_CMPX_LG_F32:
        return V_CMP<F32>(LG, false, true, lf_inst);
    case Opcode::V_CMPX_NEQ_F32:
        return V_CMP<F32>(LG, false, true, lf_inst, true);
    case Opcode::V_CMPX_GE_F32:
        return V_CMP<F32>(GE, false, true, lf_inst);
    case Opcode::V_CMPX_NLT_F32:
        return V_CMP<F32>(GE, false, true, lf_inst, true);
    case Opcode::V_CMPX_TRU_F32:
        return V_CMP<F32>(TRU, false, true, lf_inst);
    case Opcode::V_CMP_F_F64:
        return V_CMP<F64>(F, false, false, lf_inst);
    case Opcode::V_CMP_LT_F64:
        return V_CMP<F64>(LT, false, false, lf_inst);
    case Opcode::V_CMP_NGE_F64:
        return V_CMP<F64>(LT, false, false, lf_inst, true);
    case Opcode::V_CMP_EQ_F64:
        return V_CMP<F64>(EQ, false, false, lf_inst);
    case Opcode::V_CMP_NLG_F64:
        return V_CMP<F64>(EQ, false, false, lf_inst, true);
    case Opcode::V_CMP_LE_F64:
        return V_CMP<F64>(LE, false, false, lf_inst);
    case Opcode::V_CMP_NGT_F64:
        return V_CMP<F64>(LE, false, false, lf_inst, true);
    case Opcode::V_CMP_GT_F64:
        return V_CMP<F64>(GT, false, false, lf_inst);
    case Opcode::V_CMP_NLE_F64:
        return V_CMP<F64>(GT, false, false, lf_inst, true);
    case Opcode::V_CMP_LG_F64:
        return V_CMP<F64>(LG, false, false, lf_inst);
    case Opcode::V_CMP_NEQ_F64:
        return V_CMP<F64>(LG, false, false, lf_inst, true);
    case Opcode::V_CMP_GE_F64:
        return V_CMP<F64>(GE, false, false, lf_inst);
    case Opcode::V_CMP_NLT_F64:
        return V_CMP<F64>(GE, false, false, lf_inst, true);
    case Opcode::V_CMP_U_F64:
        return V_CMP<F64>(U, false, false, lf_inst);
    case Opcode::V_CMP_LT_I32:
        return V_CMP<U32>(LT, true, false, lf_inst);
    case Opcode::V_CMP_EQ_I32:
        return V_CMP<U32>(EQ, true, false, lf_inst);
    case Opcode::V_CMP_LE_I32:
        return V_CMP<U32>(LE, true, false, lf_inst);
    case Opcode::V_CMP_GT_I32:
        return V_CMP<U32>(GT, true, false, lf_inst);
    case Opcode::V_CMP_NE_I32:
        return V_CMP<U32>(LG, true, false, lf_inst);
    case Opcode::V_CMP_GE_I32:
        return V_CMP<U32>(GE, true, false, lf_inst);
    case Opcode::V_CMPX_LT_I32:
        return V_CMP<U32>(LT, true, true, lf_inst);
    case Opcode::V_CMPX_EQ_I32:
        return V_CMP<U32>(EQ, true, true, lf_inst);
    case Opcode::V_CMPX_LE_I32:
        return V_CMP<U32>(LE, true, true, lf_inst);
    case Opcode::V_CMPX_GT_I32:
        return V_CMP<U32>(GT, true, true, lf_inst);
    case Opcode::V_CMPX_LG_I32:
        return V_CMP<U32>(LG, true, true, lf_inst);
    case Opcode::V_CMPX_GE_I32:
        return V_CMP<U32>(GE, true, true, lf_inst);
    case Opcode::V_CMP_F_U32:
        return V_CMP<U32>(F, false, false, lf_inst);
    case Opcode::V_CMP_LT_U32:
        return V_CMP<U32>(LT, false, false, lf_inst);
    case Opcode::V_CMP_EQ_U32:
        return V_CMP<U32>(EQ, false, false, lf_inst);
    case Opcode::V_CMP_LE_U32:
        return V_CMP<U32>(LE, false, false, lf_inst);
    case Opcode::V_CMP_GT_U32:
        return V_CMP<U32>(GT, false, false, lf_inst);
    case Opcode::V_CMP_NE_U32:
        return V_CMP<U32>(LG, false, false, lf_inst);
    case Opcode::V_CMP_GE_U32:
        return V_CMP<U32>(GE, false, false, lf_inst);
    case Opcode::V_CMP_TRU_U32:
        return V_CMP<U32>(TRU, false, false, lf_inst);
    case Opcode::V_CMPX_F_U32:
        return V_CMP<U32>(F, false, true, lf_inst);
    case Opcode::V_CMPX_LT_U32:
        return V_CMP<U32>(LT, false, true, lf_inst);
    case Opcode::V_CMPX_EQ_U32:
        return V_CMP<U32>(EQ, false, true, lf_inst);
    case Opcode::V_CMPX_LE_U32:
        return V_CMP<U32>(LE, false, true, lf_inst);
    case Opcode::V_CMPX_GT_U32:
        return V_CMP<U32>(GT, false, true, lf_inst);
    case Opcode::V_CMPX_NE_U32:
        return V_CMP<U32>(LG, false, true, lf_inst);
    case Opcode::V_CMPX_GE_U32:
        return V_CMP<U32>(GE, false, true, lf_inst);
    case Opcode::V_CMPX_TRU_U32:
        return V_CMP<U32>(TRU, false, true, lf_inst);
    case Opcode::V_CMP_F_I64:
        return V_CMP<U64>(F, true, false, lf_inst);
    case Opcode::V_CMP_LT_I64:
        return V_CMP<U64>(LT, true, false, lf_inst);
    case Opcode::V_CMP_EQ_I64:
        return V_CMP<U64>(EQ, true, false, lf_inst);
    case Opcode::V_CMP_LE_I64:
        return V_CMP<U64>(LE, true, false, lf_inst);
    case Opcode::V_CMP_GT_I64:
        return V_CMP<U64>(GT, true, false, lf_inst);
    case Opcode::V_CMP_NE_I64:
        return V_CMP<U64>(LG, true, false, lf_inst);
    case Opcode::V_CMP_GE_I64:
        return V_CMP<U64>(GE, true, false, lf_inst);
    case Opcode::V_CMP_TRU_I64:
        return V_CMP<U64>(TRU, true, false, lf_inst);
    case Opcode::V_CMPX_EQ_I64:
        return V_CMP<U64>(EQ, true, true, lf_inst);
    case Opcode::V_CMP_EQ_U64:
        return V_CMP<U64>(EQ, false, false, lf_inst);
    case Opcode::V_CMP_NE_U64:
        return V_CMP<U64>(LG, false, false, lf_inst);
    case Opcode::V_CMP_GT_U64:
        return V_CMP<U64>(GT, false, false, lf_inst);
    case Opcode::V_CMP_LT_U64:
        return V_CMP<U64>(LT, false, false, lf_inst);
    case Opcode::V_CMPX_EQ_U64:
        return V_CMP<U64>(EQ, false, true, lf_inst);
    case Opcode::V_CMPX_LG_U64:
        return V_CMP<U64>(LG, false, true, lf_inst);
    case Opcode::V_CMP_CLASS_F32:
        return V_CMP_CLASS_F32(lf_inst);

    // VOP3a
    case Opcode::V_MAD_LEGACY_F32:
        return V_MAD_LEGACY_F32(lf_inst);
    case Opcode::V_MAD_F32:
        return VopTernary<F32>(
            lf_inst, [&](F32 lf_a, F32 lf_b, F32 lf_c) { return ir.FPAdd(ir.FPMul(lf_a, lf_b), lf_c); });
    case Opcode::V_MAD_I32_I24:
        return V_MAD_I32_I24(lf_inst, true);
    case Opcode::V_MAD_U32_U24:
        return V_MAD_I32_I24(lf_inst, false);
    case Opcode::V_CUBEID_F32:
        return V_CUBEID_F32(lf_inst);
    case Opcode::V_CUBESC_F32:
        return V_CUBESC_F32(lf_inst);
    case Opcode::V_CUBETC_F32:
        return V_CUBETC_F32(lf_inst);
    case Opcode::V_CUBEMA_F32:
        return V_CUBEMA_F32(lf_inst);
    case Opcode::V_BFE_U32:
        return V_BFE_U32(false, lf_inst);
    case Opcode::V_BFE_I32:
        return V_BFE_U32(true, lf_inst);
    case Opcode::V_BFI_B32: // (S0 & S1) | (~S0 & S2)
        return VopTernary<U32>(lf_inst, [&](U32 lf_a, U32 lf_b, U32 lf_c) {
            return ir.BitwiseOr(ir.BitwiseAnd(lf_a, lf_b), ir.BitwiseAnd(ir.BitwiseNot(lf_a), lf_c));
        });
    case Opcode::V_FMA_F64:
        return VopTernary<F64, lf_Wide>(lf_inst,
                                     [&](F64 lf_a, F64 lf_b, F64 lf_c) { return ir.FPFma(lf_a, lf_b, lf_c); });
    case Opcode::V_MIN3_F32:
        return VopTernary<F32>(lf_inst, [&](F32 lf_a, F32 lf_b, F32 lf_c) { return ir.FPMinTri(lf_a, lf_b, lf_c); });
    case Opcode::V_MIN3_I32:
        return VopTernary<U32>(lf_inst,
                               [&](U32 lf_a, U32 lf_b, U32 lf_c) { return ir.IMinTri(lf_a, lf_b, lf_c, true); });
    case Opcode::V_MIN3_U32:
        return VopTernary<U32>(lf_inst,
                               [&](U32 lf_a, U32 lf_b, U32 lf_c) { return ir.IMinTri(lf_a, lf_b, lf_c, false); });
    case Opcode::V_MAX3_F32:
        return VopTernary<F32>(lf_inst, [&](F32 lf_a, F32 lf_b, F32 lf_c) { return ir.FPMaxTri(lf_a, lf_b, lf_c); });
    case Opcode::V_MAX3_I32:
        return VopTernary<U32>(lf_inst,
                               [&](U32 lf_a, U32 lf_b, U32 lf_c) { return ir.IMaxTri(lf_a, lf_b, lf_c, true); });
    case Opcode::V_MAX3_U32:
        return VopTernary<U32>(lf_inst,
                               [&](U32 lf_a, U32 lf_b, U32 lf_c) { return ir.IMaxTri(lf_a, lf_b, lf_c, false); });
    case Opcode::V_MED3_F32:
        return VopTernary<F32>(lf_inst, [&](F32 lf_a, F32 lf_b, F32 lf_c) { return ir.FPMedTri(lf_a, lf_b, lf_c); });
    case Opcode::V_MED3_I32:
        return VopTernary<U32>(lf_inst,
                               [&](U32 lf_a, U32 lf_b, U32 lf_c) { return ir.IMedTri(lf_a, lf_b, lf_c, true); });
    case Opcode::V_MED3_U32:
        return VopTernary<U32>(lf_inst,
                               [&](U32 lf_a, U32 lf_b, U32 lf_c) { return ir.IMedTri(lf_a, lf_b, lf_c, false); });
    case Opcode::V_SAD_U32:
        return V_SAD_U32(lf_inst);
    case Opcode::V_CVT_PK_U16_U32:
        return V_CVT_PK_U16_U32(lf_inst);
    case Opcode::V_CVT_PK_I16_I32:
        return V_CVT_PK_I16_I32(lf_inst);
    case Opcode::V_CVT_PK_U8_F32:
        return V_CVT_PK_U8_F32(lf_inst);
    case Opcode::V_LSHL_B64:
        return VopBinary<U64, lf_Wide>(lf_inst,
                                    [&](U64 lf_a, U64 lf_b) { return ir.ShiftLeftLogical(lf_a, lf_sh6(lf_b)); });
    case Opcode::V_LSHR_B64:
        return VopBinary<U64, lf_Wide>(lf_inst,
                                    [&](U64 lf_a, U64 lf_b) { return ir.ShiftRightLogical(lf_a, lf_sh6(lf_b)); });
    case Opcode::V_ASHR_I64:
        return VopBinary<U64, lf_Wide>(
            lf_inst, [&](U64 lf_a, U64 lf_b) { return ir.ShiftRightArithmetic(lf_a, lf_sh6(lf_b)); });
    case Opcode::V_ADD_F64:
        return VopBinary<F64, lf_Wide>(lf_inst, [&](F64 lf_a, F64 lf_b) { return ir.FPAdd(lf_a, lf_b); });
    case Opcode::V_MUL_F64:
        return VopBinary<F64, lf_Wide>(lf_inst, [&](F64 lf_a, F64 lf_b) { return ir.FPMul(lf_a, lf_b); });
    case Opcode::V_MAX_F64:
        return VopBinary<F64, lf_Wide>(lf_inst, [&](F64 lf_a, F64 lf_b) { return ir.FPMax(lf_a, lf_b); });
    case Opcode::V_ALIGNBIT_B32:
        return V_ALIGNBIT_B32(lf_inst);
    case Opcode::V_ALIGNBYTE_B32:
        return V_ALIGNBYTE_B32(lf_inst);
    case Opcode::V_MUL_LO_U32:
    case Opcode::V_MUL_LO_I32:
        return VopBinary<U32>(lf_inst, [&](U32 lf_a, U32 lf_b) { return ir.IMul(lf_a, lf_b); });
    case Opcode::V_MUL_HI_U32:
        return VopBinary<U32>(lf_inst, [&](U32 lf_a, U32 lf_b) { return ir.IMulHi(lf_a, lf_b, false); });
    case Opcode::V_MUL_HI_I32:
        return VopBinary<U32>(lf_inst, [&](U32 lf_a, U32 lf_b) { return ir.IMulHi(lf_a, lf_b, true); });
    case Opcode::V_MAD_U64_U32:
        return V_MAD_U64_U32(lf_inst);
    case Opcode::V_LSHLREV_B16:
        return Vop16<U32>(lf_inst, [&](U32 lf_s, U32 lf_v) { return ir.ShiftLeftLogical(lf_v, lf_sh4(lf_s)); });
    case Opcode::V_LSHRREV_B16:
        return Vop16<U32>(lf_inst, [&](U32 lf_s, U32 lf_v) { return ir.ShiftRightLogical(lf_v, lf_sh4(lf_s)); });
    case Opcode::V_ASHRREV_I16:
        return Vop16<U32, true>(lf_inst,
                                [&](U32 lf_s, U32 lf_v) { return ir.ShiftRightArithmetic(lf_v, lf_sh4(lf_s)); });
    case Opcode::V_ADD_LSHL_U32: // (S0 + S1) << S2
        return VopTernary<U32>(lf_inst, [&](U32 lf_a, U32 lf_b, U32 lf_c) {
            const auto lf_shift = lf_sh5(lf_c);
            return ir.ShiftLeftLogical(ir.IAdd(lf_a, lf_b), lf_shift);
        });
    case Opcode::V_LSHL_ADD_U32: // (S0 << S1) + S2
        return VopTernary<U32>(lf_inst, [&](U32 lf_a, U32 lf_b, U32 lf_c) {
            const auto lf_shift = lf_sh5(lf_b);
            return ir.IAdd(ir.ShiftLeftLogical(lf_a, lf_shift), lf_c);
        });
    case Opcode::V_LSHL_OR_B32: // (S0 << S1) | S2
        return VopTernary<U32>(lf_inst, [&](U32 lf_a, U32 lf_b, U32 lf_c) {
            const auto lf_shift = lf_sh5(lf_b);
            return ir.BitwiseOr(ir.ShiftLeftLogical(lf_a, lf_shift), lf_c);
        });
    case Opcode::V_AND_OR_B32:
        return VopTernary<U32>(
            lf_inst, [&](U32 lf_a, U32 lf_b, U32 lf_c) { return ir.BitwiseOr(ir.BitwiseAnd(lf_a, lf_b), lf_c); });
    case Opcode::V_OR3_B32:
        return VopTernary<U32>(
            lf_inst, [&](U32 lf_a, U32 lf_b, U32 lf_c) { return ir.BitwiseOr(ir.BitwiseOr(lf_a, lf_b), lf_c); });
    case Opcode::V_ADD3_U32:
        return VopTernary<U32>(lf_inst,
                               [&](U32 lf_a, U32 lf_b, U32 lf_c) { return ir.IAdd(lf_a, ir.IAdd(lf_b, lf_c)); });
    case Opcode::V_MIN3_F16:
        return Vop16<F32>(lf_inst, [&](F32 lf_a, F32 lf_b, F32 lf_c) { return ir.FPMinTri(lf_a, lf_b, lf_c); });
    case Opcode::V_MAX3_F16:
        return Vop16<F32>(lf_inst, [&](F32 lf_a, F32 lf_b, F32 lf_c) { return ir.FPMaxTri(lf_a, lf_b, lf_c); });
    case Opcode::V_MED3_F16:
        return Vop16<F32>(lf_inst, [&](F32 lf_a, F32 lf_b, F32 lf_c) { return ir.FPMedTri(lf_a, lf_b, lf_c); });
    case Opcode::V_NOP:
        return;

    // VOP3P
    case Opcode::V_PK_MUL_LO_U16:
        return VopPacked<U32>(lf_inst, [&](U32 lf_a, U32 lf_b) { return ir.IMul(lf_a, lf_b); });
    case Opcode::V_PK_ADD_I16:
        return VopPacked<U32, true>(lf_inst, [&](U32 lf_a, U32 lf_b) { return ir.IAdd(lf_a, lf_b); });
    case Opcode::V_PK_SUB_I16:
        return VopPacked<U32, true>(lf_inst, [&](U32 lf_a, U32 lf_b) { return ir.ISub(lf_a, lf_b); });
    case Opcode::V_PK_LSHLREV_B16:
        return VopPacked<U32>(lf_inst, [&](U32 lf_s, U32 lf_v) { return ir.ShiftLeftLogical(lf_v, lf_s); });
    case Opcode::V_PK_LSHRREV_B16:
        return VopPacked<U32>(lf_inst, [&](U32 lf_s, U32 lf_v) { return ir.ShiftRightLogical(lf_v, lf_s); });
    case Opcode::V_PK_MAD_U16:
        return VopPacked<U32>(
            lf_inst, [&](U32 lf_a, U32 lf_b, U32 lf_c) { return ir.IAdd(ir.IMul(lf_a, lf_b), lf_c); });
    case Opcode::V_PK_ADD_U16:
        return VopPacked<U32>(lf_inst, [&](U32 lf_a, U32 lf_b) { return ir.IAdd(lf_a, lf_b); });
    case Opcode::V_PK_SUB_U16:
        return VopPacked<U32>(lf_inst, [&](U32 lf_a, U32 lf_b) { return ir.ISub(lf_a, lf_b); });
    case Opcode::V_PK_MAX_U16:
        return VopPacked<U32>(lf_inst, [&](U32 lf_a, U32 lf_b) { return ir.UMax(lf_a, lf_b); });
    case Opcode::V_PK_MIN_U16:
        return VopPacked<U32>(lf_inst, [&](U32 lf_a, U32 lf_b) { return ir.UMin(lf_a, lf_b); });
    case Opcode::V_PK_FMA_F16:
        return VopPacked<F32>(lf_inst, [&](F32 lf_a, F32 lf_b, F32 lf_c) { return ir.FPFma(lf_a, lf_b, lf_c); });
    case Opcode::V_PK_ADD_F16:
        return VopPacked<F32>(lf_inst, [&](F32 lf_a, F32 lf_b) { return ir.FPAdd(lf_a, lf_b); });
    case Opcode::V_PK_MUL_F16:
        return VopPacked<F32>(lf_inst, [&](F32 lf_a, F32 lf_b) { return ir.FPMul(lf_a, lf_b); });
    case Opcode::V_PK_MIN_F16:
        return VopPacked<F32>(lf_inst, [&](F32 lf_a, F32 lf_b) { return ir.FPMin(lf_a, lf_b); });
    case Opcode::V_PK_MAX_F16:
        return VopPacked<F32>(lf_inst, [&](F32 lf_a, F32 lf_b) { return ir.FPMax(lf_a, lf_b); });
    case Opcode::V_MAD_MIX_F32:
        return V_MAD_MIX_F32(lf_inst);
    case Opcode::V_MAD_MIXLO_F16:
        return V_MAD_MIXLO_F16(lf_inst);
    case Opcode::V_MAD_MIXHI_F16:
        return V_MAD_MIXHI_F16(lf_inst);
    default:
        LogMissingOpcode(lf_inst);
    }
}

} // namespace Shader::Gcn
