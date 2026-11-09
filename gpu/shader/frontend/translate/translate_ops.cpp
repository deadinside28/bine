// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Operand reads with their modifiers (32-bit, 16-bit halves, mixed precision, 64-bit pairs,
// packed pairs) and result writes with output modifiers.
#include <bit>
#include <numbers>
#include <optional>

#include "shader/frontend/translate/translate.h"
#include "shader/ir/reg.h"
#include "shader/ir/reinterpret.h"
#include "shader/info.h"
#include "shader/runtime_info.h"

namespace Shader::Gcn {

namespace {

/// The 32-bit pattern of an inline constant or literal; nullopt for other operands.
std::optional<u32> ConstantBits(const InstOperand& lf_operand) {
    switch (lf_operand.field) {
    case OperandField::ConstZero:
        return 0U;
    case OperandField::SignedConstIntPos:
        return std::bit_cast<u32>(lf_operand.code - SignedConstIntPosMin + 1);
    case OperandField::SignedConstIntNeg:
        return std::bit_cast<u32>(-s32(lf_operand.code) + SignedConstIntNegMin - 1);
    case OperandField::LiteralConst:
        return lf_operand.code;
    case OperandField::ConstFloatPos_1_0:
        return std::bit_cast<u32>(1.f);
    case OperandField::ConstFloatPos_0_5:
        return std::bit_cast<u32>(0.5f);
    case OperandField::ConstFloatPos_2_0:
        return std::bit_cast<u32>(2.0f);
    case OperandField::ConstFloatPos_4_0:
        return std::bit_cast<u32>(4.0f);
    case OperandField::ConstFloatNeg_0_5:
        return std::bit_cast<u32>(-0.5f);
    case OperandField::ConstFloatNeg_1_0:
        return std::bit_cast<u32>(-1.0f);
    case OperandField::ConstFloatNeg_2_0:
        return std::bit_cast<u32>(-2.0f);
    case OperandField::ConstFloatNeg_4_0:
        return std::bit_cast<u32>(-4.0f);
    case OperandField::Inv2Pi:
        return std::bit_cast<u32>(static_cast<float>(1.0f / (2.0f * std::numbers::pi)));
    default:
        return std::nullopt;
    }
}

/// The same for 64-bit operands: float constants as doubles, literals as the high dword of a
/// double (or a zero-extended integer).
std::optional<u64> ConstantBits64(const InstOperand& lf_operand, bool lf_is_float) {
    switch (lf_operand.field) {
    case OperandField::ConstZero:
        return 0ULL;
    case OperandField::SignedConstIntPos:
        return std::bit_cast<u64>(s64(lf_operand.code) - SignedConstIntPosMin + 1);
    case OperandField::SignedConstIntNeg:
        return std::bit_cast<u64>(-s64(lf_operand.code) + SignedConstIntNegMin - 1);
    case OperandField::LiteralConst:
        return lf_is_float ? u64(lf_operand.code) << 32 : u64(lf_operand.code);
    case OperandField::ConstFloatPos_1_0:
        return std::bit_cast<u64>(1.0);
    case OperandField::ConstFloatPos_0_5:
        return std::bit_cast<u64>(0.5);
    case OperandField::ConstFloatPos_2_0:
        return std::bit_cast<u64>(2.0);
    case OperandField::ConstFloatPos_4_0:
        return std::bit_cast<u64>(4.0);
    case OperandField::ConstFloatNeg_0_5:
        return std::bit_cast<u64>(-0.5);
    case OperandField::ConstFloatNeg_1_0:
        return std::bit_cast<u64>(-1.0);
    case OperandField::ConstFloatNeg_2_0:
        return std::bit_cast<u64>(-2.0);
    case OperandField::ConstFloatNeg_4_0:
        return std::bit_cast<u64>(-4.0);
    default:
        return std::nullopt;
    }
}

} // namespace

/// A VGPR standing for fragment shader LDS at `offset` (per-lane scratch).
IR::VectorReg Translator::GetScratchVgpr(u32 lf_offset) {
    const auto [it, lf_is_new] = vgpr_map.try_emplace(lf_offset);
    if (lf_is_new) {
        ASSERT_MSG(next_vgpr_num < 256, "Out of VGPRs");
        it->second = static_cast<IR::VectorReg>(next_vgpr_num++);
    }
    return it->second;
}

template <typename T>
T Translator::GetSrc(const InstOperand& lf_operand) {
    constexpr bool lf_is_float = std::is_same_v<T, IR::F32>;
    const auto lf_as_t = [&](const IR::U32& lf_value) -> T {
        if constexpr (lf_is_float) {
            return ir.BitCast<IR::F32>(lf_value);
        } else {
            return lf_value;
        }
    };
    const auto lf_exec_lane = [&](u32 lf_lane) {
        const IR::U64 lf_ballot{ir.Ballot(ir.GetExec())};
        return IR::U32{ir.CompositeExtract(ir.UnpackUint2x32(lf_ballot), lf_lane)};
    };
    T lf_value{};
    if (const auto lf_bits = ConstantBits(lf_operand)) {
        if constexpr (lf_is_float) {
            lf_value = ir.Imm32(std::bit_cast<float>(*lf_bits));
        } else {
            lf_value = ir.Imm32(*lf_bits);
        }
    } else {
        switch (lf_operand.field) {
        case OperandField::ScalarGPR:
            lf_value = ir.GetScalarReg<T>(IR::ScalarReg(lf_operand.code));
            break;
        case OperandField::VectorGPR:
            lf_value = ir.GetVectorReg<T>(IR::VectorReg(lf_operand.code));
            break;
        case OperandField::VccLo:
            lf_value = lf_as_t(ir.GetVccLo());
            break;
        case OperandField::VccHi:
            lf_value = lf_as_t(ir.GetVccHi());
            break;
        case OperandField::M0:
            lf_value = lf_as_t(ir.GetM0());
            break;
        case OperandField::Scc:
            if constexpr (lf_is_float) {
                UNREACHABLE();
            } else {
                lf_value = IR::U32{ir.Select(ir.GetScc(), ir.Imm32(1), ir.Imm32(0))};
            }
            break;
        case OperandField::ExecLo:
            lf_value = lf_as_t(lf_exec_lane(0));
            break;
        case OperandField::ExecHi:
            lf_value = lf_as_t(lf_exec_lane(1));
            break;
        case OperandField::Sdwa:
            UNREACHABLE_MSG("unhandled SDWA");
        case OperandField::Dpp:
            UNREACHABLE_MSG("unhandled DPP");
        default:
            UNREACHABLE_MSG("Unexpected operand: {}", std::to_underlying(lf_operand.field));
        }
    }
    // Input modifiers: on the sign bit for integers.
    if constexpr (lf_is_float) {
        if (lf_operand.input_modifier.abs) {
            lf_value = ir.FPAbs(lf_value);
        }
        if (lf_operand.input_modifier.neg) {
            lf_value = ir.FPNeg(lf_value);
        }
    } else {
        if (lf_operand.input_modifier.abs) {
            lf_value = ir.BitwiseAnd(lf_value, ir.Imm32(0x7FFFFFFFu));
        }
        if (lf_operand.input_modifier.neg) {
            lf_value = ir.BitwiseXor(lf_value, ir.Imm32(0x80000000u));
        }
    }
    return lf_value;
}

template IR::F32 Translator::GetSrc<IR::F32>(const InstOperand& lf_op);
template IR::U32 Translator::GetSrc<IR::U32>(const InstOperand& lf_op);

/// One 16-bit half (OP_SEL) of a register operand, as F32 or zero/sign-extended U32; constants
/// as 32-bit values.
template <typename T, bool lf_is_signed>
T Translator::GetSrc16(const InstOperand& lf_operand) {
    constexpr bool lf_is_float = std::is_same_v<T, IR::F32>;
    constexpr auto lf_number_format = lf_is_float ? ::Gcn::NumberFormat::Float : ::Gcn::NumberFormat::Uint;
    const auto lf_imm = [&](u32 lf_bits) -> T {
        if constexpr (lf_is_float) {
            return ir.Imm32(std::bit_cast<float>(lf_bits));
        } else {
            return ir.Imm32(lf_bits);
        }
    };
    const auto lf_to_u32 = [&](auto lf_value) -> IR::U32 {
        if constexpr (lf_is_float) {
            return ir.BitCast<IR::U32>(lf_value);
        } else {
            return lf_value;
        }
    };
    const auto lf_widen = [&](auto lf_value) -> T {
        if constexpr (lf_is_float) {
            return lf_value;
        } else {
            return ir.BitFieldExtract(ir.BitCast<IR::U32>(lf_value), ir.Imm32(0), ir.Imm32(16),
                                      lf_is_signed);
        }
    };
    const u32 lf_half = lf_operand.op_sel.op_sel ? 1 : 0;
    T lf_value{};
    if (const auto lf_bits = ConstantBits(lf_operand)) {
        lf_value = lf_imm(*lf_bits);
    } else {
        switch (lf_operand.field) {
        case OperandField::ScalarGPR: {
            const auto lf_reg = ir.GetScalarReg<T>(IR::ScalarReg(lf_operand.code));
            lf_value = lf_widen(
                IR::F32{ir.CompositeExtract(ir.Unpack2x16(lf_number_format, lf_to_u32(lf_reg)), lf_half)});
            break;
        }
        case OperandField::VectorGPR: {
            const auto lf_reg = ir.GetVectorReg<T>(IR::VectorReg(lf_operand.code));
            lf_value = lf_widen(
                IR::F32{ir.CompositeExtract(ir.Unpack2x16(lf_number_format, lf_to_u32(lf_reg)), lf_half)});
            break;
        }
        case OperandField::VccLo:
            lf_value = lf_widen(
                IR::F32{ir.CompositeExtract(ir.Unpack2x16(lf_number_format, ir.GetVccLo()), lf_half)});
            break;
        case OperandField::Sdwa:
            LOG_ERROR(Render_Recompiler, "unhandled SDWA");
            lf_value = lf_imm(0U);
            break;
        case OperandField::Dpp:
            LOG_ERROR(Render_Recompiler, "unhandled DPP");
            lf_value = lf_imm(0U);
            break;
        default:
            UNREACHABLE_MSG("Unexpected operand: {}", std::to_underlying(lf_operand.field));
        }
    }
    if constexpr (lf_is_float) {
        if (lf_operand.input_modifier.abs) {
            lf_value = ir.FPAbs(lf_value);
        }
        if (lf_operand.input_modifier.neg) {
            lf_value = ir.FPNeg(lf_value);
        }
    } else {
        if (lf_operand.input_modifier.abs) {
            lf_value = ir.BitwiseAnd(lf_value, ir.Imm32(0x7FFFFFFFu));
        }
        if (lf_operand.input_modifier.neg) {
            lf_value = ir.BitwiseXor(lf_value, ir.Imm32(0x80000000u));
        }
    }
    return lf_value;
}

template IR::F32 Translator::GetSrc16<IR::F32, false>(const InstOperand& lf_op);
template IR::U32 Translator::GetSrc16<IR::U32, true>(const InstOperand& lf_op);
template IR::U32 Translator::GetSrc16<IR::U32, false>(const InstOperand& lf_op);

/// A V_MAD_MIX operand: F32, or (OP_SEL_HI) one F16 half selected by OP_SEL. NEG_HI is abs.
IR::F32 Translator::GetSrcMix(const InstOperand& lf_operand) {
    const bool lf_is_f16{lf_operand.op_sel.op_sel_hi};
    const u32 lf_half = lf_operand.op_sel.op_sel ? 1 : 0;
    const auto lf_from_reg = [&](auto lf_reg) -> IR::F32 {
        constexpr bool lf_is_sgpr = std::same_as<decltype(lf_reg), IR::ScalarReg>;
        IR::U32 lf_raw;
        if constexpr (lf_is_sgpr) {
            lf_raw = ir.GetScalarReg<IR::U32>(lf_reg);
        } else {
            lf_raw = ir.GetVectorReg<IR::U32>(lf_reg);
        }
        if (!lf_is_f16) {
            // (The raw read above stays unused.)
            if constexpr (lf_is_sgpr) {
                return ir.GetScalarReg<IR::F32>(lf_reg);
            } else {
                return ir.GetVectorReg<IR::F32>(lf_reg);
            }
        }
        return IR::F32{ir.CompositeExtract(ir.Unpack2x16(::Gcn::NumberFormat::Float, lf_raw), lf_half)};
    };
    IR::F32 lf_value{};
    if (const auto lf_bits = ConstantBits(lf_operand)) {
        lf_value = ir.Imm32(std::bit_cast<float>(*lf_bits));
    } else {
        switch (lf_operand.field) {
        case OperandField::ScalarGPR:
            lf_value = lf_from_reg(IR::ScalarReg(lf_operand.code));
            break;
        case OperandField::VectorGPR:
            lf_value = lf_from_reg(IR::VectorReg(lf_operand.code));
            break;
        case OperandField::VccLo:
            if (!lf_is_f16) {
                lf_value = ir.BitCast<IR::F32>(ir.GetVccLo());
            } else {
                lf_value = IR::F32{ir.CompositeExtract(
                    ir.Unpack2x16(::Gcn::NumberFormat::Float, ir.GetVccLo()), lf_half)};
            }
            break;
        default:
            UNREACHABLE_MSG("Unexpected operand: {}", std::to_underlying(lf_operand.field));
        }
    }
    if (lf_operand.input_modifier.neg_hi) {
        lf_value = ir.FPAbs(lf_value);
    }
    if (lf_operand.input_modifier.neg) {
        lf_value = ir.FPNeg(lf_value);
    }
    return lf_value;
}

/// A register pair (lo, hi) or constant as U64/F64. Integer abs/neg modifiers act on bit 63.
template <typename T>
T Translator::GetSrc64(const InstOperand& lf_operand) {
    constexpr bool lf_is_float = std::is_same_v<T, IR::F64>;
    const auto lf_pack = [&](const IR::Value& pair) -> T {
        if constexpr (lf_is_float) {
            return ir.PackDouble2x32(pair);
        } else {
            return ir.PackUint2x32(pair);
        }
    };
    T lf_value{};
    if (const auto lf_bits = ConstantBits64(lf_operand, lf_is_float)) {
        if constexpr (lf_is_float) {
            lf_value = ir.Imm64(std::bit_cast<double>(*lf_bits));
        } else {
            lf_value = ir.Imm64(*lf_bits);
        }
    } else {
        switch (lf_operand.field) {
        case OperandField::ScalarGPR: {
            const auto lf_lo = ir.GetScalarReg(IR::ScalarReg(lf_operand.code));
            const auto lf_hi = ir.GetScalarReg(IR::ScalarReg(lf_operand.code + 1));
            lf_value = lf_pack(ir.CompositeConstruct(lf_lo, lf_hi));
            break;
        }
        case OperandField::VectorGPR: {
            const auto lf_lo = ir.GetVectorReg(IR::VectorReg(lf_operand.code));
            const auto lf_hi = ir.GetVectorReg(IR::VectorReg(lf_operand.code + 1));
            lf_value = lf_pack(ir.CompositeConstruct(lf_lo, lf_hi));
            break;
        }
        case OperandField::VccLo:
            lf_value = lf_pack(ir.CompositeConstruct(ir.GetVccLo(), ir.GetVccHi()));
            break;
        case OperandField::ExecLo:
            if constexpr (lf_is_float) {
                UNREACHABLE();
            } else {
                lf_value = ir.Ballot(ir.GetExec());
            }
            break;
        default:
            UNREACHABLE_MSG("Unexpected operand: {}", std::to_underlying(lf_operand.field));
        }
    }
    if constexpr (lf_is_float) {
        if (lf_operand.input_modifier.abs) {
            lf_value = ir.FPAbs(lf_value);
        }
        if (lf_operand.input_modifier.neg) {
            lf_value = ir.FPNeg(lf_value);
        }
    } else {
        const auto lf_modify_high = [&](auto&& lf_op) {
            const auto lf_halves = ir.UnpackUint2x32(lf_value);
            const auto lf_lo = IR::U32{ir.CompositeExtract(lf_halves, 0)};
            const auto lf_hi = IR::U32{ir.CompositeExtract(lf_halves, 1)};
            const auto lf_new_hi = lf_op(lf_hi);
            lf_value = ir.PackUint2x32(ir.CompositeConstruct(lf_lo, lf_new_hi));
        };
        if (lf_operand.input_modifier.abs) {
            lf_modify_high([&](const IR::U32& lf_hi) { return ir.BitwiseAnd(lf_hi, ir.Imm32(0x7FFFFFFFu)); });
        }
        if (lf_operand.input_modifier.neg) {
            lf_modify_high([&](const IR::U32& lf_hi) { return ir.BitwiseXor(lf_hi, ir.Imm32(0x80000000u)); });
        }
    }
    return lf_value;
}

template IR::F64 Translator::GetSrc64<IR::F64>(const InstOperand& lf_op);
template IR::U64 Translator::GetSrc64<IR::U64>(const InstOperand& lf_op);

/// A VOP3P operand: the halves OP_SEL and OP_SEL_HI select for the low and high lanes. A
/// constant goes to a lane whose select is 0 (the other gets 0). NEG/NEG_HI negate each lane.
template <typename T, bool lf_is_signed>
pk_type<T> Translator::GetSrcPk(const InstOperand& lf_operand) {
    constexpr bool lf_is_float = std::is_same_v<T, IR::F32>;
    constexpr auto lf_number_format = lf_is_float ? ::Gcn::NumberFormat::Float : ::Gcn::NumberFormat::Uint;
    const auto lf_imm = [&](u32 lf_bits) -> pk_type<T> {
        if constexpr (lf_is_float) {
            const auto lf_value = ir.Imm32(std::bit_cast<float>(lf_bits));
            return {lf_operand.op_sel.op_sel ? ir.Imm32(0.f) : lf_value,
                    lf_operand.op_sel.op_sel_hi ? ir.Imm32(0.f) : lf_value};
        } else {
            const auto lf_value = ir.Imm32(lf_bits);
            return {lf_operand.op_sel.op_sel ? ir.Imm32(0U) : lf_value,
                    lf_operand.op_sel.op_sel_hi ? ir.Imm32(0U) : lf_value};
        }
    };
    const auto lf_widen = [&](auto lf_value) -> T {
        if constexpr (lf_is_float) {
            return lf_value;
        } else {
            return ir.BitFieldExtract(ir.BitCast<IR::U32>(lf_value), ir.Imm32(0), ir.Imm32(16),
                                      lf_is_signed);
        }
    };
    const auto lf_halves = [&](auto lf_value) -> pk_type<T> {
        const auto lf_unpacked = ir.Unpack2x16(lf_number_format, lf_value);
        return {lf_widen(IR::F32{ir.CompositeExtract(lf_unpacked, lf_operand.op_sel.op_sel)}),
                lf_widen(IR::F32{ir.CompositeExtract(lf_unpacked, lf_operand.op_sel.op_sel_hi)})};
    };
    pk_type<T> lf_value{};
    if (lf_operand.field == OperandField::Inv2Pi) {
        // (In float arithmetic here.)
        lf_value = lf_imm(std::bit_cast<u32>(1.0f / (2.0f * std::numbers::pi_v<float>)));
    } else if (const auto lf_bits = ConstantBits(lf_operand)) {
        lf_value = lf_imm(*lf_bits);
    } else {
        switch (lf_operand.field) {
        case OperandField::ScalarGPR:
            lf_value = lf_halves(ir.GetScalarReg<IR::U32>(IR::ScalarReg(lf_operand.code)));
            break;
        case OperandField::VectorGPR:
            lf_value = lf_halves(ir.GetVectorReg<IR::U32>(IR::VectorReg(lf_operand.code)));
            break;
        case OperandField::VccLo:
            lf_value = lf_halves(ir.GetVccLo());
            break;
        default:
            UNREACHABLE_MSG("Unexpected operand: {}", std::to_underlying(lf_operand.field));
        }
    }
    if constexpr (lf_is_float) {
        if (lf_operand.input_modifier.neg) {
            lf_value.first = ir.FPNeg(lf_value.first);
        }
        if (lf_operand.input_modifier.neg_hi) {
            lf_value.second = ir.FPNeg(lf_value.second);
        }
    } else {
        if (lf_operand.input_modifier.neg) {
            lf_value.first = ir.INeg(lf_value.first);
        }
        if (lf_operand.input_modifier.neg_hi) {
            lf_value.second = ir.INeg(lf_value.second);
        }
    }
    return lf_value;
}

template pk_type<IR::F32> Translator::GetSrcPk<IR::F32, false>(const InstOperand& lf_op);
template pk_type<IR::U32> Translator::GetSrcPk<IR::U32, false>(const InstOperand& lf_op);
template pk_type<IR::U32> Translator::GetSrcPk<IR::U32, true>(const InstOperand& lf_op);

/// Writes a result; floats get the output modifiers (multiplier, clamp).
void Translator::SetDst(const InstOperand& lf_operand, const IR::U32F32& lf_value) {
    IR::U32F32 lf_result{lf_value};
    if (lf_value.Type() == IR::Type::F32) {
        if (lf_operand.output_modifier.multiplier != 0.f) {
            lf_result = ir.FPMul(lf_result, ir.Imm32(lf_operand.output_modifier.multiplier));
        }
        if (lf_operand.output_modifier.clamp) {
            lf_result = ir.FPSaturate(lf_result);
        }
    }
    switch (lf_operand.field) {
    case OperandField::ScalarGPR:
        return ir.SetScalarReg(IR::ScalarReg(lf_operand.code), lf_result);
    case OperandField::VectorGPR:
        return ir.SetVectorReg(IR::VectorReg(lf_operand.code), lf_result);
    case OperandField::VccLo:
        return ir.SetVccLo(lf_result);
    case OperandField::VccHi:
        return ir.SetVccHi(lf_result);
    case OperandField::M0:
        return ir.SetM0(lf_result);
    default:
        UNREACHABLE_MSG("Unknown field {}", u32(lf_operand.field));
    }
}

/// Writes one 16-bit half (OP_SEL) of the destination, keeping the other; floats are converted
/// to F16, integer clamps saturate to 16 bits.
template <bool lf_is_signed>
void Translator::SetDst16(const InstOperand& lf_operand, const IR::U32F32& lf_value) {
    IR::U32F32 lf_result = lf_value;
    if (lf_value.Type() == IR::Type::F32) {
        if (lf_operand.output_modifier.multiplier != 0.f) {
            lf_result = ir.FPMul(lf_result, ir.Imm32(lf_operand.output_modifier.multiplier));
        }
        if (lf_operand.output_modifier.clamp) {
            lf_result = ir.FPSaturate(lf_result);
        }
    } else if (lf_operand.output_modifier.clamp) {
        if constexpr (lf_is_signed) {
            lf_result = ir.SClamp(lf_result, ir.Imm32(-32768), ir.Imm32(32767));
        } else {
            lf_result = ir.UMin(lf_result, ir.Imm32(0xFFFF));
        }
    }
    const auto lf_to_bits16 = [&](auto lf_v) -> IR::U32 {
        if (lf_v.Type() == IR::Type::F32) {
            const IR::F16 lf_half{ir.FPConvert(16, lf_v)};
            return ir.UConvert(32, ir.BitCast<IR::U16>(lf_half));
        }
        if (lf_v.Type() == IR::Type::U32) {
            return lf_v;
        }
        UNREACHABLE();
    };
    const IR::U32 lf_offset = ir.Imm32(lf_operand.op_sel.op_sel ? 16 : 0);
    switch (lf_operand.field) {
    case OperandField::ScalarGPR: {
        const auto lf_previous = ir.GetScalarReg<IR::U32>(IR::ScalarReg(lf_operand.code));
        const auto lf_bits = lf_to_bits16(lf_result);
        return ir.SetScalarReg(IR::ScalarReg(lf_operand.code),
                               ir.BitFieldInsert(lf_previous, lf_bits, lf_offset, ir.Imm32(16)));
    }
    case OperandField::VectorGPR: {
        const auto lf_previous = ir.GetVectorReg<IR::U32>(IR::VectorReg(lf_operand.code));
        const auto lf_bits = lf_to_bits16(lf_result);
        return ir.SetVectorReg(IR::VectorReg(lf_operand.code),
                               ir.BitFieldInsert(lf_previous, lf_bits, lf_offset, ir.Imm32(16)));
    }
    default:
        UNREACHABLE_MSG("Unexpected operand: {}", std::to_underlying(lf_operand.field));
    }
}

template void Translator::SetDst16<false>(const InstOperand&, const IR::U32F32& lf_value);
template void Translator::SetDst16<true>(const InstOperand&, const IR::U32F32& lf_value);

/// Writes a 64-bit result to a register pair (high first), VCC, or EXEC (as lane mask).
void Translator::SetDst64(const InstOperand& lf_operand, const IR::U64F64& lf_value_raw) {
    IR::U64F64 lf_value = lf_value_raw;
    const bool lf_is_float = lf_value_raw.Type() == IR::Type::F64 || lf_value_raw.Type() == IR::Type::F32;
    if (lf_is_float) {
        if (lf_operand.output_modifier.multiplier != 0.f) {
            lf_value = ir.FPMul(lf_value, ir.Imm64(f64(lf_operand.output_modifier.multiplier)));
        }
        if (lf_operand.output_modifier.clamp) {
            lf_value = ir.FPSaturate(lf_value);
        }
    }
    const auto lf_split = [&] -> std::pair<IR::U32, IR::U32> {
        const IR::Value lf_halves{lf_is_float ? ir.UnpackDouble2x32(IR::F64{lf_value})
                                        : ir.UnpackUint2x32(IR::U64{lf_value})};
        const IR::U32 lf_lo{ir.CompositeExtract(lf_halves, 0U)};
        const IR::U32 lf_hi{ir.CompositeExtract(lf_halves, 1U)};
        return {lf_lo, lf_hi};
    };
    switch (lf_operand.field) {
    case OperandField::ScalarGPR: {
        const auto [lf_lo, lf_hi] = lf_split();
        ir.SetScalarReg(IR::ScalarReg(lf_operand.code + 1), lf_hi);
        ir.SetScalarReg(IR::ScalarReg(lf_operand.code), lf_lo);
        break;
    }
    case OperandField::VectorGPR: {
        const auto [lf_lo, lf_hi] = lf_split();
        ir.SetVectorReg(IR::VectorReg(lf_operand.code + 1), lf_hi);
        ir.SetVectorReg(IR::VectorReg(lf_operand.code), lf_lo);
        break;
    }
    case OperandField::VccLo: {
        const auto [lf_lo, lf_hi] = lf_split();
        ir.SetVccLo(lf_lo);
        ir.SetVccHi(lf_hi);
        break;
    }
    case OperandField::ExecLo:
        ir.SetExec(ir.InverseBallot(lf_value));
        break;
    default:
        UNREACHABLE_MSG("Unexpected operand: {}", std::to_underlying(lf_operand.field));
    }
}

/// Packs two 16-bit lanes into the destination (clamped per lane if asked).
template <typename T, bool lf_is_signed>
void Translator::SetDstPk(const InstOperand& lf_operand, const pk_type<T>& lf_value) {
    pk_type<T> lf_v = lf_value;
    if (lf_operand.output_modifier.clamp) {
        if constexpr (std::is_same_v<T, IR::F32>) {
            lf_v = {ir.FPSaturate(lf_v.first), ir.FPSaturate(lf_v.second)};
        } else if constexpr (lf_is_signed) {
            const auto lf_lower = ir.Imm32(-32768);
            const auto lf_upper = ir.Imm32(32767);
            lf_v = {ir.SClamp(lf_v.first, lf_lower, lf_upper), ir.SClamp(lf_v.second, lf_lower, lf_upper)};
        } else {
            const auto lf_max = ir.Imm32(0xFFFF);
            lf_v = {ir.UMin(lf_v.first, lf_max), ir.UMin(lf_v.second, lf_max)};
        }
    }
    IR::U32 lf_packed{};
    if constexpr (std::is_same_v<T, IR::F32>) {
        lf_packed = ir.Pack2x16(::Gcn::NumberFormat::Float, ir.CompositeConstruct(lf_v.first, lf_v.second));
    } else {
        lf_packed = ir.Pack2x16(::Gcn::NumberFormat::Uint,
                             ir.CompositeConstruct(ir.BitCast<IR::F32, IR::U32>(lf_v.first),
                                                   ir.BitCast<IR::F32, IR::U32>(lf_v.second)));
    }
    SetDst(lf_operand, lf_packed);
}

template void Translator::SetDstPk<IR::U32, false>(const InstOperand& lf_operand,
                                                   const pk_type<IR::U32>& lf_value);
template void Translator::SetDstPk<IR::U32, true>(const InstOperand& lf_operand,
                                                  const pk_type<IR::U32>& lf_value);
template void Translator::SetDstPk<IR::F32, false>(const InstOperand& lf_operand,
                                                   const pk_type<IR::F32>& lf_value);

} // namespace Shader::Gcn
