// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Vector ALU instructions with their own semantics: carries through VCC or an SGPR pair, legacy
// float rules, 24-bit multiplies, F16 conversions with and without host F16, cube map
// coordinates, relative VGPR addressing (M0), packing and mixed precision.
#include <limits>

#include "shader/frontend/translate/translate.h"
#include "shader/profile.h"

namespace Shader::Gcn {

// Carries: VOP3 forms name an SGPR pair (src2 / dst1), VOP2 forms use VCC.

IR::U32 Translator::GetCarryIn(const GcnInst& lf_inst) {
    IR::U64 lf_carry;
    if (lf_inst.src_count == 3) {
        lf_carry = GetSrc64(lf_inst.src[2]);
    } else {
        const IR::U32 lf_vcc_lo{ir.GetVccLo()};
        const IR::U32 lf_vcc_hi{ir.GetVccHi()};
        lf_carry = ir.PackUint2x32(ir.CompositeConstruct(lf_vcc_lo, lf_vcc_hi));
    }
    const IR::U1 lf_any{ir.InverseBallot(lf_carry)};
    const IR::U32 lf_one = ir.Imm32(1);
    const IR::U32 lf_zero = ir.Imm32(0);
    return IR::U32{ir.Select(lf_any, lf_one, lf_zero)};
}

void Translator::SetCarryOut(const GcnInst& lf_inst, const IR::U1& lf_carry) {
    if (lf_inst.dst_count == 2) {
        SetDst64(lf_inst.dst[1], ir.Ballot(lf_carry));
        return;
    }
    const auto lf_halves = ir.UnpackUint2x32(ir.Ballot(lf_carry));
    const IR::U32 lf_lo{ir.CompositeExtract(lf_halves, 0U)};
    const IR::U32 lf_hi{ir.CompositeExtract(lf_halves, 1U)};
    ir.SetVccLo(lf_lo);
    ir.SetVccHi(lf_hi);
}

// VOP2

/// D = mask ? S1 : S0, the mask from VCC (VOP2) or an SGPR pair (VOP3).
void Translator::V_CNDMASK_B32(const GcnInst& lf_inst) {
    IR::U64 lf_mask;
    if (lf_inst.src[2].field == OperandField::Undefined) {
        lf_mask = ir.PackUint2x32(ir.CompositeConstruct(ir.GetVccLo(), ir.GetVccHi()));
    } else {
        lf_mask = GetSrc64(lf_inst.src[2]);
    }
    const IR::Value lf_result = ir.Select(ir.InverseBallot(lf_mask), GetSrc<IR::F32>(lf_inst.src[1]),
                                       GetSrc<IR::F32>(lf_inst.src[0]));
    SetDst(lf_inst.dst[0], IR::U32F32{lf_result});
}

void Translator::V_MUL_F32(const GcnInst& lf_inst) {
    SetDst(lf_inst.dst[0], ir.FPMul(GetSrc<IR::F32>(lf_inst.src[0]), GetSrc<IR::F32>(lf_inst.src[1])));
}

// BB_GCN_NAN rules from yharnam-pc@ebd0f9d (Edouard Durand, GPL-2.0-or-later; NOTICE).

/// Legacy multiply: 0 times anything (even Inf or NaN) is +0.
IR::F32 Translator::LegacyMul(const IR::F32& lf_a, const IR::F32& lf_b) {
    const IR::F32 lf_zero{ir.Imm32(0.0f)};
    const IR::U1 lf_src0_zero{ir.FPEqual(lf_a, lf_zero)};
    const IR::U1 lf_src1_zero{ir.FPEqual(lf_b, lf_zero)};
    const IR::U1 lf_either_zero{ir.LogicalOr(lf_src0_zero, lf_src1_zero)};
    return IR::F32{ir.Select(lf_either_zero, lf_zero, ir.FPMul(lf_a, lf_b))};
}

void Translator::V_MUL_LEGACY_F32(const GcnInst& lf_inst) {
    SetDst(lf_inst.dst[0],
           LegacyMul(GetSrc<IR::F32>(lf_inst.src[0]), GetSrc<IR::F32>(lf_inst.src[1])));
}

/// V_MAC_LEGACY_F32: the legacy multiply of S0 * S1, then + D.
void Translator::V_MAC_LEGACY_F32(const GcnInst& lf_inst) {
    if (!profile.gcn_nan) {
        return V_MAC_F32(lf_inst);
    }
    const auto lf_dst = GetSrc<IR::F32>(lf_inst.dst[0]);
    SetDst(lf_inst.dst[0],
           ir.FPAdd(LegacyMul(GetSrc<IR::F32>(lf_inst.src[0]), GetSrc<IR::F32>(lf_inst.src[1])), lf_dst));
}

void Translator::V_MUL_I32_I24(const GcnInst& lf_inst, bool lf_is_signed) {
    const IR::U32 lf_src0{
        ir.BitFieldExtract(GetSrc(lf_inst.src[0]), ir.Imm32(0), ir.Imm32(24), lf_is_signed)};
    const IR::U32 lf_src1{
        ir.BitFieldExtract(GetSrc(lf_inst.src[1]), ir.Imm32(0), ir.Imm32(24), lf_is_signed)};
    SetDst(lf_inst.dst[0], ir.IMul(lf_src0, lf_src1));
}

/// Legacy min/max (DX9 rules): a NaN operand gives S1.
void Translator::V_MIN_F32(const GcnInst& lf_inst, bool lf_is_legacy) {
    const IR::F32 lf_src0{GetSrc<IR::F32>(lf_inst.src[0])};
    const IR::F32 lf_src1{GetSrc<IR::F32>(lf_inst.src[1])};
    const IR::F32 lf_min = ir.FPMin(lf_src0, lf_src1);
    const IR::F32 lf_result =
        lf_is_legacy
            ? IR::F32{ir.Select(ir.LogicalOr(ir.FPIsNan(lf_src0), ir.FPIsNan(lf_src1)), lf_src1, lf_min)}
            : lf_min;
    SetDst(lf_inst.dst[0], lf_result);
}

void Translator::V_MAX_F32(const GcnInst& lf_inst, bool lf_is_legacy) {
    const IR::F32 lf_src0{GetSrc<IR::F32>(lf_inst.src[0])};
    const IR::F32 lf_src1{GetSrc<IR::F32>(lf_inst.src[1])};
    const IR::F32 lf_max = ir.FPMax(lf_src0, lf_src1);
    const IR::F32 lf_result =
        lf_is_legacy
            ? IR::F32{ir.Select(ir.LogicalOr(ir.FPIsNan(lf_src0), ir.FPIsNan(lf_src1)), lf_src1, lf_max)}
            : lf_max;
    SetDst(lf_inst.dst[0], lf_result);
}

/// D = ((1 << S0[4:0]) - 1) << S1[4:0].
void Translator::V_BFM_B32(const GcnInst& lf_inst) {
    const IR::U32 lf_width{ir.BitFieldExtract(GetSrc(lf_inst.src[0]), ir.Imm32(0), ir.Imm32(5))};
    const IR::U32 lf_offset{ir.BitFieldExtract(GetSrc(lf_inst.src[1]), ir.Imm32(0), ir.Imm32(5))};
    const IR::U32 lf_ones = ir.ISub(ir.ShiftLeftLogical(ir.Imm32(1), lf_width), ir.Imm32(1));
    SetDst(lf_inst.dst[0], ir.ShiftLeftLogical(lf_ones, lf_offset));
}

/// D = S0 * S1 + D.
void Translator::V_MAC_F32(const GcnInst& lf_inst) {
    const auto lf_src0 = GetSrc<IR::F32>(lf_inst.src[0]);
    const auto lf_src1 = GetSrc<IR::F32>(lf_inst.src[1]);
    const auto lf_dst = GetSrc<IR::F32>(lf_inst.dst[0]);
    SetDst(lf_inst.dst[0], ir.FPAdd(ir.FPMul(lf_src0, lf_src1), lf_dst));
}

/// V_MAD_LEGACY_F32: the legacy multiply of S0 * S1, then + S2.
void Translator::V_MAD_LEGACY_F32(const GcnInst& lf_inst) {
    const IR::F32 lf_src0{GetSrc<IR::F32>(lf_inst.src[0])};
    const IR::F32 lf_src1{GetSrc<IR::F32>(lf_inst.src[1])};
    const IR::F32 lf_src2{GetSrc<IR::F32>(lf_inst.src[2])};
    const IR::F32 lf_product =
        profile.gcn_nan ? LegacyMul(lf_src0, lf_src1) : IR::F32{ir.FPMul(lf_src0, lf_src1)};
    SetDst(lf_inst.dst[0], ir.FPAdd(lf_product, lf_src2));
}

void Translator::V_ADD_I32(const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_src1{GetSrc(lf_inst.src[1])};
    const IR::U32 lf_result{ir.IAdd(lf_src0, lf_src1)};
    SetDst(lf_inst.dst[0], lf_result);
    SetCarryOut(lf_inst, ir.ILessThan(lf_result, lf_src0, false));
}

void Translator::V_SUB_I32(const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_src1{GetSrc(lf_inst.src[1])};
    SetDst(lf_inst.dst[0], IR::U32{ir.ISub(lf_src0, lf_src1)});
    const IR::U1 lf_borrow{ir.IGreaterThan(lf_src1, lf_src0, false)};
    SetCarryOut(lf_inst, lf_borrow);
}

void Translator::V_SUBREV_I32(const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_src1{GetSrc(lf_inst.src[1])};
    SetDst(lf_inst.dst[0], IR::U32{ir.ISub(lf_src1, lf_src0)});
    const IR::U1 lf_borrow{ir.IGreaterThan(lf_src0, lf_src1, false)};
    SetCarryOut(lf_inst, lf_borrow);
}

void Translator::V_ADDC_U32(const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_src1{GetSrc(lf_inst.src[1])};
    const IR::U32 lf_carry{GetCarryIn(lf_inst)};
    const IR::U32 lf_sum{ir.IAdd(lf_src0, lf_src1)};
    const IR::U32 lf_result{ir.IAdd(lf_sum, lf_carry)};
    const IR::U1 lf_carry_out1{ir.ILessThan(lf_sum, lf_src0, false)};
    const IR::U1 lf_carry_out2{ir.ILessThan(lf_result, lf_sum, false)};
    SetDst(lf_inst.dst[0], lf_result);
    const IR::U1 lf_carry_out{ir.LogicalOr(lf_carry_out1, lf_carry_out2)};
    SetCarryOut(lf_inst, lf_carry_out);
}

/// D = A - B - carry, borrow out: B > A or carry > A - B.
static void SubtractWithBorrow(IR::IREmitter& ir, const IR::U32& lf_a, const IR::U32& lf_b,
                               const IR::U32& lf_carry, auto&& lf_set_dst, auto&& lf_set_carry) {
    lf_set_dst(IR::U32{ir.ISub(ir.ISub(lf_a, lf_b), lf_carry)});
    const IR::U1 lf_underflow{ir.IGreaterThan(lf_b, lf_a, false)};
    const IR::U32 lf_difference{ir.ISub(lf_a, lf_b)};
    const IR::U1 lf_borrow_underflow{ir.IGreaterThan(lf_carry, lf_difference, false)};
    lf_set_carry(ir.LogicalOr(lf_underflow, lf_borrow_underflow));
}

void Translator::V_SUBB_U32(const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_src1{GetSrc(lf_inst.src[1])};
    const IR::U32 lf_carry{GetCarryIn(lf_inst)};
    SubtractWithBorrow(
        ir, lf_src0, lf_src1, lf_carry, [&](const IR::U32& lf_v) { SetDst(lf_inst.dst[0], lf_v); },
        [&](const IR::U1& lf_c) { SetCarryOut(lf_inst, lf_c); });
}

void Translator::V_SUBBREV_U32(const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_src1{GetSrc(lf_inst.src[1])};
    const IR::U32 lf_carry{GetCarryIn(lf_inst)};
    SubtractWithBorrow(
        ir, lf_src1, lf_src0, lf_carry, [&](const IR::U32& lf_v) { SetDst(lf_inst.dst[0], lf_v); },
        [&](const IR::U1& lf_c) { SetCarryOut(lf_inst, lf_c); });
}

void Translator::V_LDEXP_F32(const GcnInst& lf_inst) {
    const IR::F32 lf_src0{GetSrc<IR::F32>(lf_inst.src[0])};
    const IR::U32 lf_src1{GetSrc(lf_inst.src[1])};
    SetDst(lf_inst.dst[0], ir.FPLdexp(lf_src0, lf_src1));
}

void Translator::V_CVT_PKNORM_U16_F32(const GcnInst& lf_inst) {
    const IR::Value pair =
        ir.CompositeConstruct(GetSrc<IR::F32>(lf_inst.src[0]), GetSrc<IR::F32>(lf_inst.src[1]));
    SetDst(lf_inst.dst[0], ir.Pack2x16(::Gcn::NumberFormat::Unorm, pair));
}

void Translator::V_CVT_PKNORM_I16_F32(const GcnInst& lf_inst) {
    const IR::Value pair =
        ir.CompositeConstruct(GetSrc<IR::F32>(lf_inst.src[0]), GetSrc<IR::F32>(lf_inst.src[1]));
    SetDst(lf_inst.dst[0], ir.Pack2x16(::Gcn::NumberFormat::Snorm, pair));
}

void Translator::V_CVT_PKRTZ_F16_F32(const GcnInst& lf_inst) {
    const IR::Value pair =
        ir.CompositeConstruct(GetSrc<IR::F32>(lf_inst.src[0]), GetSrc<IR::F32>(lf_inst.src[1]));
    SetDst(lf_inst.dst[0], ir.Pack2x16(::Gcn::NumberFormat::Float, pair));
}

// VOP1

void Translator::V_MOV(const GcnInst& lf_inst) {
    SetDst(lf_inst.dst[0], GetSrc<IR::F32>(lf_inst.src[0]));
}

/// F32 to an F16 in the low half: with host F16 a conversion, otherwise a half-float pack.
void Translator::V_CVT_F16_F32(const GcnInst& lf_inst) {
    const IR::F32 lf_src0 = GetSrc<IR::F32>(lf_inst.src[0]);
    IR::U32 lf_half;
    if (profile.support_float16) {
        const IR::F16 lf_converted = ir.FPConvert(16, lf_src0);
        lf_half = ir.UConvert(32, ir.BitCast<IR::U16>(lf_converted));
    } else {
        const IR::U32 lf_packed =
            ir.Pack2x16(::Gcn::NumberFormat::Float, ir.CompositeConstruct(lf_src0, ir.Imm32(0.f)));
        lf_half = ir.BitFieldExtract(lf_packed, ir.Imm32(0U), ir.Imm32(16U));
    }
    SetDst(lf_inst.dst[0], lf_half);
}

void Translator::V_CVT_F32_F16(const GcnInst& lf_inst) {
    const IR::U32 lf_src0 = GetSrc(lf_inst.src[0]);
    IR::F32 lf_value;
    if (profile.support_float16) {
        const IR::U16 lf_low = ir.UConvert(16, lf_src0);
        lf_value = ir.FPConvert(32, ir.BitCast<IR::F16>(lf_low));
    } else {
        const IR::Value lf_unpacked = ir.Unpack2x16(::Gcn::NumberFormat::Float, lf_src0);
        lf_value = IR::F32{ir.CompositeExtract(lf_unpacked, 0)};
    }
    SetDst(lf_inst.dst[0], lf_value);
}

/// A 4-bit signed offset (two's complement, in sixteenths): only constants seen.
void Translator::V_CVT_OFF_F32_I4(const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    ASSERT(lf_src0.IsImmediate());
    static constexpr std::array lf_Offsets = {
        0.f,      .0625f,   .125f,    .1875f,   .25f,     .3125f,   .375f,    .4375f,
        -.5f,     -.4375f,  -.375f,   -.3125f,  -.25f,    -.1875f,  -.125f,   -.0625f};
    SetDst(lf_inst.dst[0], ir.Imm32(lf_Offsets[lf_src0.U32() & 0xF]));
}

void Translator::V_CVT_F32_UBYTE(u32 lf_index, const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_byte = ir.BitFieldExtract(lf_src0, ir.Imm32(8 * lf_index), ir.Imm32(8));
    SetDst(lf_inst.dst[0], ir.ConvertUToF(32, 32, lf_byte));
}

/// V_RCP_CLAMP_F32 / V_RSQ_CLAMP_F32: an infinity becomes the largest float of its sign.
IR::F32 Translator::ClampInfToMax(const IR::F32& lf_value) {
    if (!profile.gcn_nan) {
        return lf_value;
    }
    constexpr float lf_max_float = std::numeric_limits<float>::max();
    const IR::F32 lf_signed_max{ir.Select(ir.FPLessThan(lf_value, ir.Imm32(0.0f)),
                                       ir.Imm32(-lf_max_float), ir.Imm32(lf_max_float))};
    return IR::F32{ir.Select(ir.FPIsInf(lf_value), lf_signed_max, lf_value)};
}

void Translator::V_RCP_CLAMP_F32(const GcnInst& lf_inst) {
    SetDst(lf_inst.dst[0], ClampInfToMax(ir.FPRecip(GetSrc<IR::F32>(lf_inst.src[0]))));
}

void Translator::V_RSQ_CLAMP_F32(const GcnInst& lf_inst) {
    SetDst(lf_inst.dst[0], ClampInfToMax(ir.FPRecipSqrt(GetSrc<IR::F32>(lf_inst.src[0]))));
}

/// Legacy reciprocal: infinities become signed zero.
void Translator::V_RCP_LEGACY_F32(const GcnInst& lf_inst) {
    const IR::F32 lf_src0{GetSrc<IR::F32>(lf_inst.src[0])};
    const auto lf_result = ir.FPRecip(lf_src0);
    const auto lf_is_inf = ir.FPIsInf(lf_result);
    const auto lf_raw = ir.ConvertFToU(32, lf_result);
    const auto lf_sign = ir.ShiftRightLogical(lf_raw, ir.Imm32(31u));
    const auto lf_negative = ir.INotEqual(lf_sign, ir.Imm32(0u));
    const IR::F32 lf_zero{ir.Select(lf_negative, ir.Imm32(-0.0f), ir.Imm32(0.0f))};
    SetDst(lf_inst.dst[0], IR::F32{ir.Select(lf_is_inf, lf_zero, lf_result)});
}

/// The first set bit from the MSB (FindUMsb counts from the LSB); -1 for 0.
void Translator::V_FFBH_U32(const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_msb = ir.FindUMsb(lf_src0);
    const IR::U32 lf_from_left = ir.ISub(ir.Imm32(31), lf_msb);
    const IR::U1 lf_nonzero = ir.INotEqual(lf_src0, ir.Imm32(0));
    SetDst(lf_inst.dst[0], IR::U32{ir.Select(lf_nonzero, lf_from_left, ir.Imm32(~0U))});
}

/// The first bit differing from the sign from the MSB; -1 for 0 and -1.
void Translator::V_FFBH_I32(const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_msb = ir.FindSMsb(lf_src0);
    const IR::U32 lf_from_left = ir.ISub(ir.Imm32(31), lf_msb);
    const IR::U32 lf_minus_one = ir.Imm32(~0U);
    const IR::U1 lf_valid =
        ir.LogicalAnd(ir.INotEqual(lf_src0, ir.Imm32(0)), ir.INotEqual(lf_src0, lf_minus_one));
    SetDst(lf_inst.dst[0], IR::U32{ir.Select(lf_valid, lf_from_left, lf_minus_one)});
}

// V_MOVREL*: VGPRs indexed by M0, as a select over every candidate VGPR (reads past the
// allocated VGPRs give V0).

IR::U32 Translator::VMovRelSHelper(u32 lf_src_vgprno, const IR::U32 lf_m0) {
    IR::U32 lf_value = ir.GetVectorReg<IR::U32>(IR::VectorReg::V0);
    for (u32 lf_i = lf_src_vgprno; lf_i < runtime_info.props.num_allocated_vgprs; lf_i++) {
        const IR::U1 lf_selected = ir.IEqual(lf_m0, ir.Imm32(lf_i - lf_src_vgprno));
        lf_value = IR::U32{ir.Select(lf_selected, ir.GetVectorReg<IR::U32>(IR::VectorReg::V0 + lf_i), lf_value)};
    }
    return lf_value;
}

void Translator::VMovRelDHelper(u32 lf_dst_vgprno, const IR::U32 lf_src_val, const IR::U32 lf_m0) {
    for (u32 lf_i = lf_dst_vgprno; lf_i < runtime_info.props.num_allocated_vgprs; lf_i++) {
        const IR::U1 lf_selected = ir.IEqual(lf_m0, ir.Imm32(lf_i - lf_dst_vgprno));
        const IR::U32 lf_value =
            IR::U32{ir.Select(lf_selected, lf_src_val, ir.GetVectorReg<IR::U32>(IR::VectorReg::V0 + lf_i))};
        ir.SetVectorReg(IR::VectorReg::V0 + lf_i, lf_value);
    }
}

void Translator::V_MOVRELD_B32(const GcnInst& lf_inst) {
    const IR::U32 lf_value{GetSrc(lf_inst.src[0])};
    const u32 lf_dst_vgpr = lf_inst.dst[0].code - static_cast<u32>(IR::VectorReg::V0);
    const IR::U32 lf_m0 = ir.GetM0();
    VMovRelDHelper(lf_dst_vgpr, lf_value, lf_m0);
}

void Translator::V_MOVRELS_B32(const GcnInst& lf_inst) {
    const u32 lf_src_vgpr = lf_inst.src[0].code - static_cast<u32>(IR::VectorReg::V0);
    const IR::U32 lf_m0 = ir.GetM0();
    SetDst(lf_inst.dst[0], VMovRelSHelper(lf_src_vgpr, lf_m0));
}

void Translator::V_MOVRELSD_B32(const GcnInst& lf_inst) {
    const u32 lf_src_vgpr = lf_inst.src[0].code - static_cast<u32>(IR::VectorReg::V0);
    const u32 lf_dst_vgpr = lf_inst.dst[0].code - static_cast<u32>(IR::VectorReg::V0);
    const IR::U32 lf_m0 = ir.GetM0();
    const IR::U32 lf_value = VMovRelSHelper(lf_src_vgpr, lf_m0);
    VMovRelDHelper(lf_dst_vgpr, lf_value, lf_m0);
}

// VOPC

/// The class test with a constant mask resolved here (NaN, infinity, negative); a dynamic mask
/// is resolved once the type is known.
void Translator::V_CMP_CLASS_F32(const GcnInst& lf_inst) {
    using IR::FloatClassFunc;
    const IR::F32 lf_src0{GetSrc<IR::F32>(lf_inst.src[0])};
    const IR::U32 lf_src1{GetSrc(lf_inst.src[1])};
    IR::U1 lf_value;
    if (!lf_src1.IsImmediate()) {
        lf_value = ir.FPCmpClass32(lf_src0, lf_src1);
    } else {
        const auto lf_mask = static_cast<FloatClassFunc>(lf_src1.U32());
        if ((lf_mask & FloatClassFunc::NaN) == FloatClassFunc::NaN) {
            lf_value = ir.FPIsNan(lf_src0);
        } else if ((lf_mask & FloatClassFunc::Infinity) == FloatClassFunc::Infinity) {
            lf_value = ir.FPIsInf(lf_src0);
        } else if ((lf_mask & FloatClassFunc::Negative) == FloatClassFunc::Negative) {
            lf_value = ir.FPLessThanEqual(lf_src0, ir.Imm32(-0.f));
        } else {
            UNREACHABLE_MSG("Unsupported float class mask: {:#x}", static_cast<u32>(lf_mask));
        }
    }
    SetDst64(lf_inst.dst[1], ir.Ballot(lf_value));
}

// VOP3a

void Translator::V_MAD_I32_I24(const GcnInst& lf_inst, bool lf_is_signed) {
    const IR::U32 lf_src0{
        ir.BitFieldExtract(GetSrc(lf_inst.src[0]), ir.Imm32(0), ir.Imm32(24), lf_is_signed)};
    const IR::U32 lf_src1{
        ir.BitFieldExtract(GetSrc(lf_inst.src[1]), ir.Imm32(0), ir.Imm32(24), lf_is_signed)};
    const IR::U32 lf_src2{GetSrc(lf_inst.src[2])};
    SetDst(lf_inst.dst[0], ir.IAdd(ir.IMul(lf_src0, lf_src1), lf_src2));
}

/// The result for the cube face of (x, y, z): the major axis is z, then y, then x.
IR::F32 Translator::SelectCubeResult(const IR::F32& lf_x, const IR::F32& lf_y, const IR::F32& lf_z,
                                     const IR::F32& lf_x_res, const IR::F32& lf_y_res,
                                     const IR::F32& lf_z_res) {
    const auto lf_abs_x = ir.FPAbs(lf_x);
    const auto lf_abs_y = ir.FPAbs(lf_y);
    const auto lf_abs_z = ir.FPAbs(lf_z);
    const auto lf_z_major{
        ir.LogicalAnd(ir.FPGreaterThanEqual(lf_abs_z, lf_abs_x), ir.FPGreaterThanEqual(lf_abs_z, lf_abs_y))};
    const auto lf_y_major{ir.FPGreaterThanEqual(lf_abs_y, lf_abs_x)};
    return IR::F32{ir.Select(lf_z_major, lf_z_res, ir.Select(lf_y_major, lf_y_res, lf_x_res))};
}

/// The face index: +x 0, -x 1, +y 2, -y 3, +z 4, -z 5.
void Translator::V_CUBEID_F32(const GcnInst& lf_inst) {
    const auto lf_x = GetSrc<IR::F32>(lf_inst.src[0]);
    const auto lf_y = GetSrc<IR::F32>(lf_inst.src[1]);
    const auto lf_z = GetSrc<IR::F32>(lf_inst.src[2]);
    IR::F32 lf_result;
    if (profile.supports_native_cube_calc) {
        lf_result = ir.CubeFaceIndex(ir.CompositeConstruct(lf_x, lf_y, lf_z));
    } else {
        const auto lf_x_neg{ir.FPLessThan(lf_x, ir.Imm32(0.f))};
        const auto lf_y_neg{ir.FPLessThan(lf_y, ir.Imm32(0.f))};
        const auto lf_z_neg{ir.FPLessThan(lf_z, ir.Imm32(0.f))};
        const IR::F32 lf_x_face{ir.Select(lf_x_neg, ir.Imm32(1.f), ir.Imm32(0.f))};
        const IR::F32 lf_y_face{ir.Select(lf_y_neg, ir.Imm32(3.f), ir.Imm32(2.f))};
        const IR::F32 lf_z_face{ir.Select(lf_z_neg, ir.Imm32(5.f), ir.Imm32(4.f))};
        lf_result = SelectCubeResult(lf_x, lf_y, lf_z, lf_x_face, lf_y_face, lf_z_face);
    }
    SetDst(lf_inst.dst[0], lf_result);
}

/// The face's s coordinate (before the division by the major axis).
void Translator::V_CUBESC_F32(const GcnInst& lf_inst) {
    const auto lf_x = GetSrc<IR::F32>(lf_inst.src[0]);
    const auto lf_y = GetSrc<IR::F32>(lf_inst.src[1]);
    const auto lf_z = GetSrc<IR::F32>(lf_inst.src[2]);
    const auto lf_x_neg{ir.FPLessThan(lf_x, ir.Imm32(0.f))};
    const auto lf_z_neg{ir.FPLessThan(lf_z, ir.Imm32(0.f))};
    const IR::F32 lf_x_sc{ir.Select(lf_x_neg, lf_z, ir.FPNeg(lf_z))};
    const IR::F32 lf_y_sc{lf_x};
    const IR::F32 lf_z_sc{ir.Select(lf_z_neg, ir.FPNeg(lf_x), lf_x)};
    SetDst(lf_inst.dst[0], SelectCubeResult(lf_x, lf_y, lf_z, lf_x_sc, lf_y_sc, lf_z_sc));
}

/// The face's t coordinate.
void Translator::V_CUBETC_F32(const GcnInst& lf_inst) {
    const auto lf_x = GetSrc<IR::F32>(lf_inst.src[0]);
    const auto lf_y = GetSrc<IR::F32>(lf_inst.src[1]);
    const auto lf_z = GetSrc<IR::F32>(lf_inst.src[2]);
    const auto lf_y_neg{ir.FPLessThan(lf_y, ir.Imm32(0.f))};
    const IR::F32 lf_x_z_tc{ir.FPNeg(lf_y)};
    const IR::F32 lf_y_tc{ir.Select(lf_y_neg, ir.FPNeg(lf_z), lf_z)};
    SetDst(lf_inst.dst[0], SelectCubeResult(lf_x, lf_y, lf_z, lf_x_z_tc, lf_y_tc, lf_x_z_tc));
}

/// Twice the major axis.
void Translator::V_CUBEMA_F32(const GcnInst& lf_inst) {
    const auto lf_x = GetSrc<IR::F32>(lf_inst.src[0]);
    const auto lf_y = GetSrc<IR::F32>(lf_inst.src[1]);
    const auto lf_z = GetSrc<IR::F32>(lf_inst.src[2]);
    const auto lf_two{ir.Imm32(2.f)};
    const IR::F32 lf_x_major{ir.FPMul(lf_x, lf_two)};
    const IR::F32 lf_y_major{ir.FPMul(lf_y, lf_two)};
    const IR::F32 lf_z_major{ir.FPMul(lf_z, lf_two)};
    SetDst(lf_inst.dst[0], SelectCubeResult(lf_x, lf_y, lf_z, lf_x_major, lf_y_major, lf_z_major));
}

/// Offset and width use their low 5 bits.
void Translator::V_BFE_U32(bool lf_is_signed, const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    IR::U32 lf_offset{GetSrc(lf_inst.src[1])};
    IR::U32 lf_count{GetSrc(lf_inst.src[2])};
    if (!lf_offset.IsImmediate()) {
        lf_offset = ir.BitwiseAnd(lf_offset, ir.Imm32(0x1F));
    }
    if (!lf_count.IsImmediate()) {
        lf_count = ir.BitwiseAnd(lf_count, ir.Imm32(0x1F));
    }
    SetDst(lf_inst.dst[0], ir.BitFieldExtract(lf_src0, lf_offset, lf_count, lf_is_signed));
}

/// D = |S0 - S1| + S2 (unsigned).
void Translator::V_SAD_U32(const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_src1{GetSrc(lf_inst.src[1])};
    const IR::U32 lf_src2{GetSrc(lf_inst.src[2])};
    IR::U32 lf_difference;
    if (lf_src0.IsImmediate() && lf_src0.U32() == 0U) {
        lf_difference = lf_src1;
    } else if (lf_src1.IsImmediate() && lf_src1.U32() == 0U) {
        lf_difference = lf_src0;
    } else {
        const IR::U32 lf_max{ir.IMax(lf_src0, lf_src1, false)};
        const IR::U32 lf_min{ir.IMin(lf_src0, lf_src1, false)};
        lf_difference = ir.ISub(lf_max, lf_min);
    }
    SetDst(lf_inst.dst[0], ir.IAdd(lf_difference, lf_src2));
}

void Translator::V_CVT_PK_U16_U32(const GcnInst& lf_inst) {
    const IR::Value pair =
        ir.CompositeConstruct(ir.BitCast<IR::F32>(GetSrc<IR::U32>(lf_inst.src[0])),
                              ir.BitCast<IR::F32>(GetSrc<IR::U32>(lf_inst.src[1])));
    SetDst(lf_inst.dst[0], ir.Pack2x16(::Gcn::NumberFormat::Uint, pair));
}

void Translator::V_CVT_PK_I16_I32(const GcnInst& lf_inst) {
    const IR::Value pair =
        ir.CompositeConstruct(ir.BitCast<IR::F32>(GetSrc<IR::U32>(lf_inst.src[0])),
                              ir.BitCast<IR::F32>(GetSrc<IR::U32>(lf_inst.src[1])));
    SetDst(lf_inst.dst[0], ir.Pack2x16(::Gcn::NumberFormat::Sint, pair));
}

/// S0 rounded and clamped to a byte, inserted at byte S1[1:0] of S2 (NaN gives 0).
void Translator::V_CVT_PK_U8_F32(const GcnInst& lf_inst) {
    const IR::F32 lf_src0{GetSrc<IR::F32>(lf_inst.src[0])};
    const IR::U32 lf_src1{GetSrc(lf_inst.src[1])};
    const IR::U32 lf_src2{GetSrc(lf_inst.src[2])};
    const IR::F32 lf_clamped{ir.FPClamp(ir.FPRoundEven(lf_src0), ir.Imm32(0.0f), ir.Imm32(255.0f))};
    const IR::F32 lf_value{ir.Select(ir.FPIsNan(lf_src0), ir.Imm32(0.0f), lf_clamped)};
    const IR::U32 lf_byte{ir.ConvertFToU(32, lf_value)};
    const IR::U32 lf_offset{ir.ShiftLeftLogical(ir.BitwiseAnd(lf_src1, ir.Imm32(3)), ir.Imm32(3))};
    SetDst(lf_inst.dst[0], ir.BitFieldInsert(lf_src2, lf_byte, lf_offset, ir.Imm32(8)));
}

/// D = ({S0, S1} >> S2[4:0])[31:0].
void Translator::V_ALIGNBIT_B32(const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_src1{GetSrc(lf_inst.src[1])};
    const IR::U32 lf_shift{ir.BitwiseAnd(GetSrc(lf_inst.src[2]), ir.Imm32(0x1F))};
    const IR::U32 lf_lo{ir.ShiftRightLogical(lf_src1, lf_shift)};
    const IR::U32 lf_hi{
        ir.ShiftLeftLogical(ir.ShiftLeftLogical(lf_src0, ir.Imm32(1)), ir.ISub(ir.Imm32(31), lf_shift))};
    SetDst(lf_inst.dst[0], ir.BitwiseOr(lf_lo, lf_hi));
}

/// D = ({S0, S1} >> (8 * S2[1:0]))[31:0].
void Translator::V_ALIGNBYTE_B32(const GcnInst& lf_inst) {
    const IR::U32 lf_src0{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_src1{GetSrc(lf_inst.src[1])};
    const IR::U32 lf_bytes{ir.BitwiseAnd(GetSrc(lf_inst.src[2]), ir.Imm32(0x3))};
    const IR::U32 lf_shift{ir.ShiftLeftLogical(lf_bytes, ir.Imm32(3))};
    const IR::U32 lf_lo{ir.ShiftRightLogical(lf_src1, lf_shift)};
    const IR::U32 lf_hi{
        ir.ShiftLeftLogical(ir.ShiftLeftLogical(lf_src0, ir.Imm32(1)), ir.ISub(ir.Imm32(31), lf_shift))};
    SetDst(lf_inst.dst[0], ir.BitwiseOr(lf_lo, lf_hi));
}

/// D = S0 * S1 + S2 in 64 bits; the carry out to VCC.
void Translator::V_MAD_U64_U32(const GcnInst& lf_inst) {
    const auto lf_src0 = GetSrc<IR::U32>(lf_inst.src[0]);
    const auto lf_src1 = GetSrc<IR::U32>(lf_inst.src[1]);
    const auto lf_src2 = GetSrc64<IR::U64>(lf_inst.src[2]);
    const IR::U64 lf_product = ir.IMul(ir.UConvert(64, lf_src0), ir.UConvert(64, lf_src1));
    const IR::U64 lf_sum = ir.IAdd(lf_product, lf_src2);
    SetDst64(lf_inst.dst[0], lf_sum);
    const IR::U1 lf_below_product = ir.ILessThan(lf_sum, lf_product, false);
    const IR::U1 lf_below_addend = ir.ILessThan(lf_sum, lf_src2, false);
    const IR::U1 lf_overflow = ir.LogicalOr(lf_below_product, lf_below_addend);
    const auto lf_halves = ir.UnpackUint2x32(ir.Ballot(lf_overflow));
    const IR::U32 lf_lo{ir.CompositeExtract(lf_halves, 0U)};
    const IR::U32 lf_hi{ir.CompositeExtract(lf_halves, 1U)};
    ir.SetVccLo(lf_lo);
    ir.SetVccHi(lf_hi);
}

// VOP3P mixed precision: D = S0 * S1 + S2 with F16 or F32 sources, to F32 or an F16 half.

void Translator::V_MAD_MIX_F32(const GcnInst& lf_inst) {
    const auto lf_src0 = GetSrcMix(lf_inst.src[0]);
    const auto lf_src1 = GetSrcMix(lf_inst.src[1]);
    const auto lf_src2 = GetSrcMix(lf_inst.src[2]);
    SetDst(lf_inst.dst[0], IR::F32{ir.FPAdd(ir.FPMul(lf_src0, lf_src1), lf_src2)});
}

void Translator::V_MAD_MIXLO_F16(const GcnInst& lf_inst) {
    const auto lf_src0 = GetSrcMix(lf_inst.src[0]);
    const auto lf_src1 = GetSrcMix(lf_inst.src[1]);
    const auto lf_src2 = GetSrcMix(lf_inst.src[2]);
    const IR::F32 lf_result = ir.FPAdd(ir.FPMul(lf_src0, lf_src1), lf_src2);
    const IR::F16 lf_half = ir.FPConvert(16, lf_result);
    const IR::U16 lf_bits = ir.BitCast<IR::U16, IR::F16>(lf_half);
    const IR::U32 lf_old_value{GetSrc(lf_inst.dst[0])};
    SetDst(lf_inst.dst[0],
           IR::U32{ir.BitFieldInsert(lf_old_value, ir.UConvert(32, lf_bits), ir.Imm32(0U), ir.Imm32(16U))});
}

void Translator::V_MAD_MIXHI_F16(const GcnInst& lf_inst) {
    const auto lf_src0 = GetSrcMix(lf_inst.src[0]);
    const auto lf_src1 = GetSrcMix(lf_inst.src[1]);
    const auto lf_src2 = GetSrcMix(lf_inst.src[2]);
    const IR::F32 lf_result = ir.FPAdd(ir.FPMul(lf_src0, lf_src1), lf_src2);
    const IR::F16 lf_half = ir.FPConvert(16, lf_result);
    const IR::U16 lf_bits = ir.BitCast<IR::U16, IR::F16>(lf_half);
    const IR::U32 lf_old_value{GetSrc(lf_inst.dst[0])};
    SetDst(lf_inst.dst[0], IR::U32{ir.BitFieldInsert(lf_old_value, ir.UConvert(32, lf_bits), ir.Imm32(16U),
                                                  ir.Imm32(16U))});
}

} // namespace Shader::Gcn
