// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// SOP2/SOP1/SOPK/SOPC: scalar arithmetic, logic, shifts, bit fields and compares, with SCC.
// 64-bit masks (EXEC, VCC and their copies) are logic on lane masks: their SCC ("any bit
// set") is InverseBallot of the result.
#include "common/assert.h"
#include "shader/frontend/translate/translate.h"

namespace Shader::Gcn {

void Translator::EmitScalarAlu(const GcnInst& lf_inst) {
    if (lf_inst.encoding == InstEncoding::SOPC) {
        return EmitSOPC(lf_inst);
    }
    if (lf_inst.encoding == InstEncoding::SOPK) {
        return EmitSOPK(lf_inst);
    }
    switch (lf_inst.opcode) {
    // SOP2
    case Opcode::S_ADD_U32:
        return S_ADD_U32(lf_inst);
    case Opcode::S_SUB_U32:
        return S_SUB_U32(lf_inst);
    case Opcode::S_ADD_I32:
        return S_ADD_I32(lf_inst);
    case Opcode::S_SUB_I32:
        return S_SUB_I32(lf_inst);
    case Opcode::S_ADDC_U32:
        return S_ADDC_U32(lf_inst);
    case Opcode::S_SUBB_U32:
        return S_SUBB_U32(lf_inst);
    case Opcode::S_MIN_I32:
        return S_MIN_U32(true, lf_inst);
    case Opcode::S_MIN_U32:
        return S_MIN_U32(false, lf_inst);
    case Opcode::S_MAX_I32:
        return S_MAX_U32(true, lf_inst);
    case Opcode::S_MAX_U32:
        return S_MAX_U32(false, lf_inst);
    case Opcode::S_CSELECT_B32:
        return S_CSELECT_B32(lf_inst);
    case Opcode::S_CSELECT_B64:
        return S_CSELECT_B64(lf_inst);
    case Opcode::S_AND_B32:
        return S_AND_B32(NegateMode::None, lf_inst);
    case Opcode::S_ANDN2_B32:
        return S_AND_B32(NegateMode::Src1, lf_inst);
    case Opcode::S_NAND_B32:
        return S_AND_B32(NegateMode::Result, lf_inst);
    case Opcode::S_AND_B64:
        return S_AND_B64(NegateMode::None, lf_inst);
    case Opcode::S_ANDN2_B64:
        return S_AND_B64(NegateMode::Src1, lf_inst);
    case Opcode::S_NAND_B64:
        return S_AND_B64(NegateMode::Result, lf_inst);
    case Opcode::S_OR_B32:
        return S_OR_B32(lf_inst);
    case Opcode::S_OR_B64:
        return S_OR_B64(NegateMode::None, false, lf_inst);
    case Opcode::S_ORN2_B64:
        return S_OR_B64(NegateMode::Src1, false, lf_inst);
    case Opcode::S_NOR_B64:
        return S_OR_B64(NegateMode::Result, false, lf_inst);
    case Opcode::S_XOR_B32:
        return S_XOR_B32(lf_inst);
    case Opcode::S_XOR_B64:
        return S_OR_B64(NegateMode::None, true, lf_inst);
    case Opcode::S_XNOR_B64:
        return S_OR_B64(NegateMode::Result, true, lf_inst);
    case Opcode::S_LSHL_B32:
        return S_LSHL_B32(lf_inst);
    case Opcode::S_LSHL_B64:
        return S_LSHL_B64(lf_inst);
    case Opcode::S_LSHR_B32:
        return S_LSHR_B32(lf_inst);
    case Opcode::S_ASHR_I32:
        return S_ASHR_I32(lf_inst);
    case Opcode::S_ASHR_I64:
        return S_ASHR_I64(lf_inst);
    case Opcode::S_BFM_B32:
        return S_BFM_B32(lf_inst);
    case Opcode::S_MUL_I32:
        return S_MUL_I32(lf_inst);
    case Opcode::S_BFE_I32:
        return S_BFE(lf_inst, true);
    case Opcode::S_BFE_U32:
        return S_BFE(lf_inst, false);
    case Opcode::S_ABSDIFF_I32:
        return S_ABSDIFF_I32(lf_inst);
    // SOP1
    case Opcode::S_MOV_B32:
        return S_MOV(lf_inst);
    case Opcode::S_MOV_B64:
        return S_MOV_B64(lf_inst);
    case Opcode::S_NOT_B32:
        return S_NOT_B32(lf_inst);
    case Opcode::S_NOT_B64:
        return S_NOT_B64(lf_inst);
    case Opcode::S_WQM_B64:
        return; // (whole quad mode is implied by the host)
    case Opcode::S_BREV_B32:
        return S_BREV_B32(lf_inst);
    case Opcode::S_BCNT1_I32_B32:
        return S_BCNT1_I32_B32(lf_inst);
    case Opcode::S_BCNT1_I32_B64:
        return S_BCNT1_I32_B64(lf_inst);
    case Opcode::S_FF1_I32_B32:
        return S_FF1_I32_B32(lf_inst);
    case Opcode::S_FF1_I32_B64:
        return S_FF1_I32_B64(lf_inst);
    case Opcode::S_FLBIT_I32_B32:
        return S_FLBIT_I32_B32(lf_inst);
    case Opcode::S_FLBIT_I32_B64:
        return S_FLBIT_I32_B64(lf_inst);
    case Opcode::S_BITSET0_B32:
        return S_BITSET_B32(lf_inst, 0);
    case Opcode::S_BITSET1_B32:
        return S_BITSET_B32(lf_inst, 1);
    case Opcode::S_BITSET0_B64:
        return S_BITSET_B64(lf_inst, 0);
    case Opcode::S_BITSET1_B64:
        return S_BITSET_B64(lf_inst, 1);
    case Opcode::S_AND_SAVEEXEC_B64:
        return S_SAVEEXEC_B64(NegateMode::None, false, lf_inst);
    case Opcode::S_ORN2_SAVEEXEC_B64:
        return S_SAVEEXEC_B64(NegateMode::Src1, true, lf_inst);
    case Opcode::S_ABS_I32:
        return S_ABS_I32(lf_inst);
    default:
        LogMissingOpcode(lf_inst);
    }
}

void Translator::EmitSOPC(const GcnInst& lf_inst) {
    switch (lf_inst.opcode) {
    case Opcode::S_CMP_EQ_I32:
        return S_CMP(ConditionOp::EQ, true, lf_inst);
    case Opcode::S_CMP_LG_I32:
        return S_CMP(ConditionOp::LG, true, lf_inst);
    case Opcode::S_CMP_GT_I32:
        return S_CMP(ConditionOp::GT, true, lf_inst);
    case Opcode::S_CMP_GE_I32:
        return S_CMP(ConditionOp::GE, true, lf_inst);
    case Opcode::S_CMP_LT_I32:
        return S_CMP(ConditionOp::LT, true, lf_inst);
    case Opcode::S_CMP_LE_I32:
        return S_CMP(ConditionOp::LE, true, lf_inst);
    case Opcode::S_CMP_EQ_U32:
        return S_CMP(ConditionOp::EQ, false, lf_inst);
    case Opcode::S_CMP_LG_U32:
        return S_CMP(ConditionOp::LG, false, lf_inst);
    case Opcode::S_CMP_GT_U32:
        return S_CMP(ConditionOp::GT, false, lf_inst);
    case Opcode::S_CMP_GE_U32:
        return S_CMP(ConditionOp::GE, false, lf_inst);
    case Opcode::S_CMP_LT_U32:
        return S_CMP(ConditionOp::LT, false, lf_inst);
    case Opcode::S_CMP_LE_U32:
        return S_CMP(ConditionOp::LE, false, lf_inst);
    case Opcode::S_BITCMP0_B32:
        return S_BITCMP(false, 32, lf_inst);
    case Opcode::S_BITCMP1_B32:
        return S_BITCMP(true, 32, lf_inst);
    case Opcode::S_BITCMP0_B64:
        return S_BITCMP(false, 64, lf_inst);
    case Opcode::S_BITCMP1_B64:
        return S_BITCMP(true, 64, lf_inst);
    default:
        LogMissingOpcode(lf_inst);
    }
}

void Translator::EmitSOPK(const GcnInst& lf_inst) {
    switch (lf_inst.opcode) {
    case Opcode::S_MOVK_I32:
        return S_MOVK(lf_inst, false);
    case Opcode::S_CMOVK_I32:
        return S_MOVK(lf_inst, true);
    case Opcode::S_CMPK_EQ_I32:
        return S_CMPK(ConditionOp::EQ, true, lf_inst);
    case Opcode::S_CMPK_LG_I32:
        return S_CMPK(ConditionOp::LG, true, lf_inst);
    case Opcode::S_CMPK_GT_I32:
        return S_CMPK(ConditionOp::GT, true, lf_inst);
    case Opcode::S_CMPK_GE_I32:
        return S_CMPK(ConditionOp::GE, true, lf_inst);
    case Opcode::S_CMPK_LT_I32:
        return S_CMPK(ConditionOp::LT, true, lf_inst);
    case Opcode::S_CMPK_LE_I32:
        return S_CMPK(ConditionOp::LE, true, lf_inst);
    case Opcode::S_CMPK_EQ_U32:
        return S_CMPK(ConditionOp::EQ, false, lf_inst);
    case Opcode::S_CMPK_LG_U32:
        return S_CMPK(ConditionOp::LG, false, lf_inst);
    case Opcode::S_CMPK_GT_U32:
        return S_CMPK(ConditionOp::GT, false, lf_inst);
    case Opcode::S_CMPK_GE_U32:
        return S_CMPK(ConditionOp::GE, false, lf_inst);
    case Opcode::S_CMPK_LT_U32:
        return S_CMPK(ConditionOp::LT, false, lf_inst);
    case Opcode::S_CMPK_LE_U32:
        return S_CMPK(ConditionOp::LE, false, lf_inst);
    case Opcode::S_ADDK_I32:
        return S_ADDK_I32(lf_inst);
    case Opcode::S_MULK_I32:
        return S_MULK_I32(lf_inst);
    default:
        LogMissingOpcode(lf_inst);
    }
}

namespace {

IR::U1 Compare(IR::IREmitter& ir, ConditionOp lf_cond, const IR::U32& lf_lhs, const IR::U32& lf_rhs,
               bool lf_is_signed) {
    switch (lf_cond) {
    case ConditionOp::EQ:
        return ir.IEqual(lf_lhs, lf_rhs);
    case ConditionOp::LG:
        return ir.INotEqual(lf_lhs, lf_rhs);
    case ConditionOp::GT:
        return ir.IGreaterThan(lf_lhs, lf_rhs, lf_is_signed);
    case ConditionOp::GE:
        return ir.IGreaterThanEqual(lf_lhs, lf_rhs, lf_is_signed);
    case ConditionOp::LT:
        return ir.ILessThan(lf_lhs, lf_rhs, lf_is_signed);
    case ConditionOp::LE:
        return ir.ILessThanEqual(lf_lhs, lf_rhs, lf_is_signed);
    default:
        UNREACHABLE();
    }
}

/// Signed overflow of a = b +/- c from the sign bits: for an add, b and c agree and the result
/// differs; for a subtract, b and c differ and the result differs from b.
IR::U1 SignedOverflow(IR::IREmitter& ir, const IR::U32& lf_src0, const IR::U32& lf_src1,
                      const IR::U32& lf_result, bool lf_is_sub) {
    const IR::U32 lf_shift{ir.Imm32(31)};
    const IR::U32 lf_sign0{ir.ShiftRightLogical(lf_src0, lf_shift)};
    const IR::U32 lf_sign1{ir.ShiftRightLogical(lf_src1, lf_shift)};
    const IR::U32 lf_signr{ir.ShiftRightLogical(lf_result, lf_shift)};
    if (lf_is_sub) {
        return ir.LogicalAnd(ir.INotEqual(lf_sign0, lf_sign1), ir.INotEqual(lf_sign0, lf_signr));
    }
    return ir.LogicalAnd(ir.IEqual(lf_sign0, lf_sign1), ir.INotEqual(lf_sign0, lf_signr));
}

} // namespace

/// D = result, SCC = result != 0.
#define SET_DST_SCC_NONZERO(lf_result)                                                                \
    SetDst(lf_inst.dst[0], lf_result);                                                                   \
    ir.SetScc(ir.INotEqual(lf_result, ir.Imm32(0)))

// SOP2

void Translator::S_ADD_U32(const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_src1{GetSrc(lf_inst.src[1])};
    const IR::U32 lf_result{ir.IAdd(lf_src0, lf_src1)};
    SetDst(lf_inst.dst[0], lf_result);
    // Carry out: the truncated sum is below an operand.
    ir.SetScc(ir.ILessThan(lf_result, lf_src0, false));
}

void Translator::S_SUB_U32(const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_src1{GetSrc(lf_inst.src[1])};
    SetDst(lf_inst.dst[0], ir.ISub(lf_src0, lf_src1));
    // Borrow: S1 > S0.
    ir.SetScc(ir.IGreaterThan(lf_src1, lf_src0, false));
}

void Translator::S_SUBB_U32(const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_src1{GetSrc(lf_inst.src[1])};
    const IR::U1 lf_scc{ir.GetScc()};
    const IR::U32 lf_one = ir.Imm32(1);
    const IR::U32 lf_zero = ir.Imm32(0);
    const IR::U32 lf_borrow{ir.Select(lf_scc, lf_one, lf_zero)};
    const IR::U32 lf_difference{ir.ISub(lf_src0, lf_src1)};
    SetDst(lf_inst.dst[0], ir.ISub(lf_difference, lf_borrow));
    // S1 + SCC > S0 as a 33-bit compare.
    const IR::U1 lf_underflow{ir.IGreaterThan(lf_src1, lf_src0, false)};
    const IR::U1 lf_borrow_underflow{ir.IGreaterThan(lf_borrow, lf_difference, false)};
    ir.SetScc(ir.LogicalOr(lf_underflow, lf_borrow_underflow));
}

void Translator::S_ADD_I32(const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_src1{GetSrc(lf_inst.src[1])};
    const IR::U32 lf_result{ir.IAdd(lf_src0, lf_src1)};
    SetDst(lf_inst.dst[0], lf_result);
    ir.SetScc(SignedOverflow(ir, lf_src0, lf_src1, lf_result, false));
}

void Translator::S_SUB_I32(const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_src1{GetSrc(lf_inst.src[1])};
    const IR::U32 lf_result{ir.ISub(lf_src0, lf_src1)};
    SetDst(lf_inst.dst[0], lf_result);
    ir.SetScc(SignedOverflow(ir, lf_src0, lf_src1, lf_result, true));
}

void Translator::S_ADDC_U32(const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_src1{GetSrc(lf_inst.src[1])};
    const IR::U32 lf_carry{ir.Select(ir.GetScc(), ir.Imm32(1U), ir.Imm32(0U))};
    const IR::U32 lf_sum{ir.IAdd(lf_src0, lf_src1)};
    const IR::U32 lf_result{ir.IAdd(lf_sum, lf_carry)};
    const IR::U1 lf_carry_out1{ir.ILessThan(lf_sum, lf_src0, false)};
    const IR::U1 lf_carry_out2{ir.ILessThan(lf_result, lf_sum, false)};
    SetDst(lf_inst.dst[0], lf_result);
    ir.SetScc(ir.LogicalOr(lf_carry_out1, lf_carry_out2));
}

/// SCC = the result is S0.
void Translator::S_MIN_U32(bool lf_is_signed, const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_src1{GetSrc(lf_inst.src[1])};
    const IR::U32 lf_result = ir.IMin(lf_src0, lf_src1, lf_is_signed);
    SetDst(lf_inst.dst[0], lf_result);
    ir.SetScc(ir.IEqual(lf_result, lf_src0));
}

void Translator::S_MAX_U32(bool lf_is_signed, const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_src1{GetSrc(lf_inst.src[1])};
    const IR::U32 lf_result = ir.IMax(lf_src0, lf_src1, lf_is_signed);
    SetDst(lf_inst.dst[0], lf_result);
    ir.SetScc(ir.IEqual(lf_result, lf_src0));
}

void Translator::S_CSELECT_B32(const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_src1{GetSrc(lf_inst.src[1])};
    SetDst(lf_inst.dst[0], IR::U32{ir.Select(ir.GetScc(), lf_src0, lf_src1)});
}

void Translator::S_CSELECT_B64(const GcnInst& lf_inst) {
    const IR::U64 lf_src0{GetSrc64(lf_inst.src[0])};
    const IR::U64 lf_src1{GetSrc64(lf_inst.src[1])};
    SetDst64(lf_inst.dst[0], IR::U64{ir.Select(ir.GetScc(), lf_src0, lf_src1)});
}

void Translator::S_AND_B32(NegateMode lf_negate, const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    IR::U32 lf_src1{GetSrc(lf_inst.src[1])};
    if (lf_negate == NegateMode::Src1) {
        lf_src1 = ir.BitwiseNot(lf_src1);
    }
    IR::U32 lf_result{ir.BitwiseAnd(lf_src0, lf_src1)};
    if (lf_negate == NegateMode::Result) {
        lf_result = ir.BitwiseNot(lf_result);
    }
    SET_DST_SCC_NONZERO(lf_result);
}

void Translator::S_AND_B64(NegateMode lf_negate, const GcnInst& lf_inst) {
    const IR::U64 lf_src0{GetSrc64(lf_inst.src[0])};
    IR::U64 lf_src1{GetSrc64(lf_inst.src[1])};
    if (lf_negate == NegateMode::Src1) {
        lf_src1 = ir.BitwiseNot(lf_src1);
    }
    IR::U64 lf_result = ir.BitwiseAnd(lf_src0, lf_src1);
    if (lf_negate == NegateMode::Result) {
        lf_result = ir.BitwiseNot(lf_result);
    }
    ir.SetScc(ir.InverseBallot(lf_result));
    SetDst64(lf_inst.dst[0], lf_result);
}

void Translator::S_OR_B32(const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_src1{GetSrc(lf_inst.src[1])};
    const IR::U32 lf_result{ir.BitwiseOr(lf_src0, lf_src1)};
    SET_DST_SCC_NONZERO(lf_result);
}

void Translator::S_OR_B64(NegateMode lf_negate, bool lf_is_xor, const GcnInst& lf_inst) {
    const IR::U64 lf_src0{GetSrc64(lf_inst.src[0])};
    IR::U64 lf_src1{GetSrc64(lf_inst.src[1])};
    if (lf_negate == NegateMode::Src1) {
        lf_src1 = ir.BitwiseNot(lf_src1);
    }
    IR::U64 lf_result = lf_is_xor ? ir.BitwiseXor(lf_src0, lf_src1) : ir.BitwiseOr(lf_src0, lf_src1);
    if (lf_negate == NegateMode::Result) {
        lf_result = ir.BitwiseNot(lf_result);
    }
    ir.SetScc(ir.InverseBallot(lf_result));
    SetDst64(lf_inst.dst[0], lf_result);
}

void Translator::S_XOR_B32(const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_src1{GetSrc(lf_inst.src[1])};
    const IR::U32 lf_result{ir.BitwiseXor(lf_src0, lf_src1)};
    SET_DST_SCC_NONZERO(lf_result);
}

void Translator::S_NOT_B32(const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_result{ir.BitwiseNot(lf_src0)};
    SET_DST_SCC_NONZERO(lf_result);
}

// Shift amounts use the low 5 (6) bits.

void Translator::S_LSHL_B32(const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_src1{GetSrc(lf_inst.src[1])};
    const IR::U32 lf_result = ir.ShiftLeftLogical(lf_src0, ir.BitwiseAnd(lf_src1, ir.Imm32(0x1F)));
    SET_DST_SCC_NONZERO(lf_result);
}

void Translator::S_LSHL_B64(const GcnInst& lf_inst) {
    const IR::U64 lf_src0{GetSrc64(lf_inst.src[0])};
    const IR::U64 lf_src1{GetSrc64(lf_inst.src[1])};
    const IR::U64 lf_result = ir.ShiftLeftLogical(lf_src0, ir.BitwiseAnd(lf_src1, ir.Imm64(u64(0x3F))));
    SetDst64(lf_inst.dst[0], lf_result);
    ir.SetScc(ir.INotEqual(lf_result, ir.Imm64(u64(0))));
}

void Translator::S_LSHR_B32(const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_src1{GetSrc(lf_inst.src[1])};
    const IR::U32 lf_amount = ir.BitwiseAnd(lf_src1, ir.Imm32(0x1F));
    const IR::U32 lf_result = ir.ShiftRightLogical(lf_src0, lf_amount);
    SET_DST_SCC_NONZERO(lf_result);
}

void Translator::S_ASHR_I32(const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_src1{GetSrc(lf_inst.src[1])};
    const IR::U32 lf_result{ir.ShiftRightArithmetic(lf_src0, ir.BitwiseAnd(lf_src1, ir.Imm32(0x1F)))};
    SET_DST_SCC_NONZERO(lf_result);
}

void Translator::S_ASHR_I64(const GcnInst& lf_inst) {
    const IR::U64 lf_src0{GetSrc64(lf_inst.src[0])};
    const IR::U64 lf_src1{GetSrc64(lf_inst.src[1])};
    const IR::U64 lf_result{ir.ShiftRightArithmetic(lf_src0, ir.BitwiseAnd(lf_src1, ir.Imm64(u64(0x3F))))};
    SetDst64(lf_inst.dst[0], lf_result);
    ir.SetScc(ir.INotEqual(lf_result, ir.Imm64(u64(0))));
}

/// D = ((1 << S0[4:0]) - 1) << S1[4:0].
void Translator::S_BFM_B32(const GcnInst& lf_inst) {
    const IR::U32 lf_width{ir.BitwiseAnd(GetSrc(lf_inst.src[0]), ir.Imm32(0x1F))};
    const IR::U32 lf_offset{ir.BitwiseAnd(GetSrc(lf_inst.src[1]), ir.Imm32(0x1F))};
    const IR::U32 lf_mask{ir.ISub(ir.ShiftLeftLogical(ir.Imm32(1u), lf_width), ir.Imm32(1))};
    SetDst(lf_inst.dst[0], ir.ShiftLeftLogical(lf_mask, lf_offset));
}

void Translator::S_MUL_I32(const GcnInst& lf_inst) {
    SetDst(lf_inst.dst[0], ir.IMul(GetSrc(lf_inst.src[0]), GetSrc(lf_inst.src[1])));
}

/// S1: offset [4:0], width [22:16].
void Translator::S_BFE(const GcnInst& lf_inst, bool lf_is_signed) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_src1{GetSrc(lf_inst.src[1])};
    const IR::U32 lf_offset{ir.BitwiseAnd(lf_src1, ir.Imm32(0x1F))};
    const IR::U32 lf_count{ir.BitFieldExtract(lf_src1, ir.Imm32(16), ir.Imm32(7))};
    const IR::U32 lf_result{ir.BitFieldExtract(lf_src0, lf_offset, lf_count, lf_is_signed)};
    SET_DST_SCC_NONZERO(lf_result);
}

void Translator::S_ABSDIFF_I32(const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_src1{GetSrc(lf_inst.src[1])};
    const IR::U32 lf_result{ir.IAbs(ir.ISub(lf_src0, lf_src1))};
    SET_DST_SCC_NONZERO(lf_result);
}

// SOPK (16-bit signed immediate)

void Translator::S_MOVK(const GcnInst& lf_inst, bool lf_is_conditional) {
    const s16 lf_simm16 = lf_inst.control.sopk.simm;
    IR::U32 lf_value = ir.Imm32(static_cast<s32>(lf_simm16));
    if (lf_is_conditional) {
        lf_value = IR::U32{ir.Select(ir.GetScc(), lf_value, GetSrc(lf_inst.dst[0]))};
    }
    SetDst(lf_inst.dst[0], lf_value);
}

void Translator::S_CMPK(ConditionOp lf_cond, bool lf_is_signed, const GcnInst& lf_inst) {
    const s32 lf_simm16 = lf_inst.control.sopk.simm;
    const IR::U32 lf_lhs = GetSrc(lf_inst.dst[0]);
    const IR::U32 lf_rhs = ir.Imm32(lf_simm16);
    ir.SetScc(Compare(ir, lf_cond, lf_lhs, lf_rhs, lf_is_signed));
}

void Translator::S_ADDK_I32(const GcnInst& lf_inst) {
    const s32 lf_simm16 = lf_inst.control.sopk.simm;
    const IR::U32 lf_src0{GetSrc(lf_inst.dst[0])};
    const IR::U32 lf_src1{ir.Imm32(lf_simm16)};
    const IR::U32 lf_result{ir.IAdd(lf_src0, lf_src1)};
    SetDst(lf_inst.dst[0], lf_result);
    ir.SetScc(SignedOverflow(ir, lf_src0, lf_src1, lf_result, false));
}

void Translator::S_MULK_I32(const GcnInst& lf_inst) {
    const s32 lf_simm16 = lf_inst.control.sopk.simm;
    SetDst(lf_inst.dst[0], ir.IMul(GetSrc(lf_inst.dst[0]), ir.Imm32(lf_simm16)));
}

// SOP1

void Translator::S_MOV(const GcnInst& lf_inst) {
    SetDst(lf_inst.dst[0], GetSrc(lf_inst.src[0]));
}

void Translator::S_MOV_B64(const GcnInst& lf_inst) {
    SetDst64(lf_inst.dst[0], GetSrc64(lf_inst.src[0]));
}

void Translator::S_NOT_B64(const GcnInst& lf_inst) {
    const IR::U64 lf_src0{GetSrc64(lf_inst.src[0])};
    const IR::U64 lf_result = ir.BitwiseNot(lf_src0);
    ir.SetScc(ir.InverseBallot(lf_result));
    SetDst64(lf_inst.dst[0], lf_result);
}

void Translator::S_BREV_B32(const GcnInst& lf_inst) {
    SetDst(lf_inst.dst[0], ir.BitReverse(GetSrc(lf_inst.src[0])));
}

void Translator::S_BCNT1_I32_B32(const GcnInst& lf_inst) {
    const IR::U32 lf_result = ir.BitCount(GetSrc(lf_inst.src[0]));
    SET_DST_SCC_NONZERO(lf_result);
}

void Translator::S_BCNT1_I32_B64(const GcnInst& lf_inst) {
    const IR::U32 lf_result = ir.BitCount(GetSrc64(lf_inst.src[0]));
    SET_DST_SCC_NONZERO(lf_result);
}

void Translator::S_FF1_I32_B32(const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    SetDst(lf_inst.dst[0], ir.FindILsb(lf_src0));
}

void Translator::S_FF1_I32_B64(const GcnInst& lf_inst) {
    const IR::U64 lf_src0{GetSrc64(lf_inst.src[0])};
    SetDst(lf_inst.dst[0], ir.BallotFindLsb(lf_src0));
}

/// The MSB counted from the left (FindUMsb counts from the right); -1 for 0.
void Translator::S_FLBIT_I32_B32(const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_msb = ir.FindUMsb(lf_src0);
    const IR::U32 lf_from_left = ir.ISub(ir.Imm32(31), lf_msb);
    const IR::U1 lf_nonzero = ir.INotEqual(lf_src0, ir.Imm32(0));
    SetDst(lf_inst.dst[0], IR::U32{ir.Select(lf_nonzero, lf_from_left, ir.Imm32(~0U))});
}

void Translator::S_FLBIT_I32_B64(const GcnInst& lf_inst) {
    const IR::U64 lf_src0{GetSrc64(lf_inst.src[0])};
    const IR::U32 lf_msb = ir.FindUMsb(lf_src0);
    const IR::U32 lf_from_left = ir.ISub(ir.Imm32(63), lf_msb);
    const IR::U1 lf_nonzero = ir.INotEqual(lf_src0, ir.Imm64(u64(0u)));
    SetDst(lf_inst.dst[0], IR::U32{ir.Select(lf_nonzero, lf_from_left, ir.Imm32(~0U))});
}

void Translator::S_BITSET_B32(const GcnInst& lf_inst, u32 lf_bit_value) {
    const IR::U32 lf_old_value{GetSrc(lf_inst.dst[0])};
    const IR::U32 lf_offset{ir.BitFieldExtract(GetSrc(lf_inst.src[0]), ir.Imm32(0U), ir.Imm32(5U))};
    SetDst(lf_inst.dst[0], ir.BitFieldInsert(lf_old_value, ir.Imm32(lf_bit_value), lf_offset, ir.Imm32(1U)));
}

void Translator::S_BITSET_B64(const GcnInst& lf_inst, u32 lf_bit_value) {
    const IR::U64 lf_old_value{GetSrc64(lf_inst.dst[0])};
    const IR::U32 lf_offset{ir.BitwiseAnd(GetSrc(lf_inst.src[0]), ir.Imm32(0x3F))};
    SetDst64(lf_inst.dst[0],
             ir.BitFieldInsert(lf_old_value, ir.Imm64(u64(lf_bit_value)), lf_offset, ir.Imm32(1U)));
}

/// D = EXEC; EXEC = op(EXEC, S0); SCC = EXEC != 0.
void Translator::S_SAVEEXEC_B64(NegateMode lf_negate, bool lf_is_or, const GcnInst& lf_inst) {
    IR::U64 lf_exec{ir.Ballot(ir.GetExec())};
    const IR::U64 lf_src{GetSrc64(lf_inst.src[0])};
    SetDst64(lf_inst.dst[0], lf_exec);
    if (lf_negate == NegateMode::Src1) {
        lf_exec = ir.BitwiseNot(lf_exec);
    }
    IR::U64 lf_result = lf_is_or ? ir.BitwiseOr(lf_exec, lf_src) : ir.BitwiseAnd(lf_exec, lf_src);
    if (lf_negate == NegateMode::Result) {
        lf_result = ir.BitwiseNot(lf_result);
    }
    const IR::U1 lf_lanes = ir.InverseBallot(lf_result);
    ir.SetExec(lf_lanes);
    ir.SetScc(lf_lanes);
}

void Translator::S_ABS_I32(const GcnInst& lf_inst) {
    const IR::U32 lf_result = ir.IAbs(GetSrc(lf_inst.src[0]));
    SET_DST_SCC_NONZERO(lf_result);
}

// SOPC

void Translator::S_CMP(ConditionOp lf_cond, bool lf_is_signed, const GcnInst& lf_inst) {
    const IR::U32 lf_lhs = GetSrc(lf_inst.src[0]);
    const IR::U32 lf_rhs = GetSrc(lf_inst.src[1]);
    ir.SetScc(Compare(ir, lf_cond, lf_lhs, lf_rhs, lf_is_signed));
}

/// SCC = bit S1 of S0 is `compare_mode`.
void Translator::S_BITCMP(bool lf_compare_mode, u32 lf_bits, const GcnInst& lf_inst) {
    const IR::U32 lf_src1 = GetSrc(lf_inst.src[1]);
    const IR::U32 lf_bitpos{ir.BitwiseAnd(lf_src1, ir.Imm32(lf_bits == 64 ? 0x3f : 0x1f))};
    const IR::U32 lf_bit = [&] -> IR::U32 {
        if (lf_bits == 64) {
            const IR::U64 lf_src0 = GetSrc64(lf_inst.src[0]);
            return ir.UConvert(
                32, IR::U64{ir.BitwiseAnd(ir.ShiftRightLogical(lf_src0, lf_bitpos), ir.Imm64(u64(1)))});
        }
        ASSERT(lf_bits == 32);
        const IR::U32 lf_src0 = GetSrc(lf_inst.src[0]);
        return ir.BitwiseAnd(ir.ShiftRightLogical(lf_src0, lf_bitpos), ir.Imm32(1));
    }();
    ir.SetScc(ir.IEqual(lf_bit, ir.Imm32(lf_compare_mode ? 1 : 0)));
}

#undef SET_DST_SCC_NONZERO

} // namespace Shader::Gcn
