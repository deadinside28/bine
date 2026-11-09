// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Without 64-bit floats doubles are computed as floats: 64-bit operations take their 32-bit
// forms, and the packing of doubles to and from dword pairs converts between the encodings.
#include "shader/ir/ir_emitter.h"
#include "shader/ir/passes/ir_passes.h"

namespace Shader::Optimization {

namespace {

constexpr s32 F64ToF32Exp = +1023 - 127;
constexpr s32 F32ToF64Exp = +127 - 1023;

/// A double given as two dwords, as a float (the mantissa truncated, the exponent rebiased;
/// zero/denormal and infinity/NaN exponents kept as such).
IR::F32 PackedF64ToF32(IR::IREmitter& bine_ir, const IR::Value& bine_packed) {
    const IR::U32 bine_lo{bine_ir.CompositeExtract(bine_packed, 0)};
    const IR::U32 bine_hi{bine_ir.CompositeExtract(bine_packed, 1)};
    const IR::U32 bine_sign{bine_ir.BitFieldExtract(bine_hi, bine_ir.Imm32(31), bine_ir.Imm32(1))};
    const IR::U32 bine_exp{bine_ir.BitFieldExtract(bine_hi, bine_ir.Imm32(20), bine_ir.Imm32(11))};
    const IR::U32 bine_mantissaHi{bine_ir.BitFieldExtract(bine_hi, bine_ir.Imm32(0), bine_ir.Imm32(20))};
    const IR::U32 bine_mantissaLo{bine_ir.BitFieldExtract(bine_lo, bine_ir.Imm32(29), bine_ir.Imm32(3))};
    const IR::U32 bine_mantissa{
        bine_ir.BitwiseOr(bine_ir.ShiftLeftLogical(bine_mantissaHi, bine_ir.Imm32(3)), bine_mantissaLo)};
    const IR::U32 bine_expIfSubnorm{
        bine_ir.Select(bine_ir.IEqual(bine_exp, bine_ir.Imm32(0)), bine_ir.Imm32(0), bine_ir.IAdd(bine_exp, bine_ir.Imm32(F64ToF32Exp)))};
    const IR::U32 bine_expIfInfnan{
        bine_ir.Select(bine_ir.IEqual(bine_exp, bine_ir.Imm32(0x7ff)), bine_ir.Imm32(0xff), bine_expIfSubnorm)};
    const IR::U32 bine_result{
        bine_ir.BitwiseOr(bine_ir.ShiftLeftLogical(bine_sign, bine_ir.Imm32(31)),
                     bine_ir.BitwiseOr(bine_ir.ShiftLeftLogical(bine_expIfInfnan, bine_ir.Imm32(23)), bine_mantissa))};
    return bine_ir.BitCast<IR::F32>(bine_result);
}

/// A float as the two dwords of the double.
IR::Value F32ToPackedF64(IR::IREmitter& bine_ir, const IR::Value& bine_raw) {
    const IR::U32 bine_value{bine_ir.BitCast<IR::U32>(IR::F32(bine_raw))};
    const IR::U32 bine_sign{bine_ir.BitFieldExtract(bine_value, bine_ir.Imm32(31), bine_ir.Imm32(1))};
    const IR::U32 bine_exp{bine_ir.BitFieldExtract(bine_value, bine_ir.Imm32(23), bine_ir.Imm32(8))};
    const IR::U32 bine_mantissa{bine_ir.BitFieldExtract(bine_value, bine_ir.Imm32(0), bine_ir.Imm32(23))};
    const IR::U32 bine_mantissaHi{bine_ir.BitFieldExtract(bine_mantissa, bine_ir.Imm32(3), bine_ir.Imm32(20))};
    const IR::U32 bine_mantissaLo{bine_ir.BitFieldExtract(bine_mantissa, bine_ir.Imm32(0), bine_ir.Imm32(3))};
    const IR::U32 bine_expIfSubnorm{
        bine_ir.Select(bine_ir.IEqual(bine_exp, bine_ir.Imm32(0)), bine_ir.Imm32(0), bine_ir.IAdd(bine_exp, bine_ir.Imm32(F32ToF64Exp)))};
    const IR::U32 bine_expIfInfnan{
        bine_ir.Select(bine_ir.IEqual(bine_exp, bine_ir.Imm32(0xff)), bine_ir.Imm32(0x7ff), bine_expIfSubnorm)};
    const IR::U32 bine_lo{bine_ir.ShiftLeftLogical(bine_mantissaLo, bine_ir.Imm32(29))};
    const IR::U32 bine_hi{
        bine_ir.BitwiseOr(bine_ir.ShiftLeftLogical(bine_sign, bine_ir.Imm32(31)),
                     bine_ir.BitwiseOr(bine_ir.ShiftLeftLogical(bine_expIfInfnan, bine_ir.Imm32(20)), bine_mantissaHi))};
    return bine_ir.CompositeConstruct(bine_lo, bine_hi);
}

/// The 32-bit form of a 64-bit float operation (others unchanged).
IR::Opcode As32Bit(IR::Opcode bine_op) {
    using IR::Opcode;
    switch (bine_op) {
#define BB_FP64(name)                                                                             \
    case Opcode::name##64:                                                                        \
        return Opcode::name##32;
        BB_FP64(FPAbs)
        BB_FP64(FPAdd)
        BB_FP64(FPFma)
        BB_FP64(FPMax)
        BB_FP64(FPMin)
        BB_FP64(FPMul)
        BB_FP64(FPDiv)
        BB_FP64(FPNeg)
        BB_FP64(FPRecip)
        BB_FP64(FPRecipSqrt)
        BB_FP64(FPSaturate)
        BB_FP64(FPClamp)
        BB_FP64(FPRoundEven)
        BB_FP64(FPFloor)
        BB_FP64(FPCeil)
        BB_FP64(FPTrunc)
        BB_FP64(FPFract)
        BB_FP64(FPFrexpSig)
        BB_FP64(FPFrexpExp)
        BB_FP64(FPOrdEqual)
        BB_FP64(FPUnordEqual)
        BB_FP64(FPOrdNotEqual)
        BB_FP64(FPUnordNotEqual)
        BB_FP64(FPOrdLessThan)
        BB_FP64(FPUnordLessThan)
        BB_FP64(FPOrdGreaterThan)
        BB_FP64(FPUnordGreaterThan)
        BB_FP64(FPOrdLessThanEqual)
        BB_FP64(FPUnordLessThanEqual)
        BB_FP64(FPOrdGreaterThanEqual)
        BB_FP64(FPUnordGreaterThanEqual)
        BB_FP64(FPIsNan)
        BB_FP64(FPIsInf)
#undef BB_FP64
    case Opcode::ConvertS32F64:
        return Opcode::ConvertS32F32;
    case Opcode::ConvertF64S32:
        return Opcode::ConvertF32S32;
    case Opcode::ConvertF64U32:
        return Opcode::ConvertF32U32;
    default:
        return bine_op;
    }
}

} // namespace

void LowerFp64ToFp32(IR::Program& bine_program) {
    for (IR::Block* const bine_block : bine_program.blocks) {
        for (IR::Inst& bine_inst : bine_block->Instructions()) {
            IR::IREmitter bine_ir{*bine_block, IR::Block::InstructionList::s_iterator_to(bine_inst)};
            switch (bine_inst.GetOpcode()) {
            case IR::Opcode::PackDouble2x32:
                bine_inst.ReplaceUsesWithAndRemove(PackedF64ToF32(bine_ir, bine_inst.Arg(0)));
                break;
            case IR::Opcode::UnpackDouble2x32:
                bine_inst.ReplaceUsesWithAndRemove(F32ToPackedF64(bine_ir, bine_inst.Arg(0)));
                break;
            case IR::Opcode::ConvertF64F32:
            case IR::Opcode::ConvertF32F64:
                bine_inst.ReplaceUsesWithAndRemove(bine_inst.Arg(0)); // same in 32 bits
                break;
            default:
                bine_inst.ReplaceOpcode(As32Bit(bine_inst.GetOpcode()));
                break;
            }
        }
    }
}

} // namespace Shader::Optimization
