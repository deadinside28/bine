// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Constant folding and local algebraic simplification: operations on immediates are evaluated,
// commutative operations get their immediate on the right (and chains of them combined), and
// inverse pairs (pack/unpack, conversions, bit casts, composite construct/extract) cancel.
// Blocks are visited in reverse post order, so operands are folded before their users.
#include <array>
#include <bit>
#include <limits>
#include <optional>
#include <concepts>
#include <type_traits>
#include <utility>

#include "common/assert.h"
#include "common/func_traits.h"
#include "shader/ir/basic_block.h"
#include "shader/ir/ir_emitter.h"
#include "shader/ir/passes/ir_passes.h"

namespace Shader::Optimization {

namespace {

using IR::Opcode;

template <typename T>
T ImmArg(const IR::Value& bine_value) {
    if constexpr (std::same_as<T, bool>) {
        return bine_value.U1();
    } else if constexpr (std::same_as<T, s32>) {
        return static_cast<s32>(bine_value.U32());
    } else if constexpr (std::same_as<T, u32>) {
        return bine_value.U32();
    } else if constexpr (std::same_as<T, f32>) {
        return bine_value.F32();
    } else if constexpr (std::same_as<T, s64>) {
        return static_cast<s64>(bine_value.U64());
    } else if constexpr (std::same_as<T, u64>) {
        return static_cast<u64>(bine_value.U64());
    } else {
        static_assert(std::same_as<T, void>, "unsupported immediate type");
    }
}

/// An instruction whose operands are all immediates becomes `func` of them (its parameter types
/// say how each operand is read, its return type the result's).
template <typename Fn>
void FoldImmediates(IR::Inst& bine_inst, Fn&& bine_func) {
    if (!bine_inst.AreAllArgsImmediates()) {
        return;
    }
    using Traits = Common::LambdaTraits<std::remove_cvref_t<Fn>>;
    const auto bine_eval = [&]<size_t... I>(std::index_sequence<I...>) {
        return IR::Value{bine_func(ImmArg<typename Traits::template ArgType<I>>(bine_inst.Arg(I))...)};
    };
    bine_inst.ReplaceUsesWithAndRemove(bine_eval(std::make_index_sequence<Traits::NUM_ARGS>{}));
}

/// A commutative operation: evaluated on two immediates (false: the instruction is gone),
/// otherwise with the immediate moved to the right and combined with an operand that is the
/// same operation with an immediate.
template <typename T, typename Func>
bool FoldCommutative(IR::Inst& bine_inst, Func&& bine_func) {
    const IR::Value bine_lhs = bine_inst.Arg(0);
    const IR::Value bine_rhs = bine_inst.Arg(1);
    if (bine_lhs.IsImmediate() && bine_rhs.IsImmediate()) {
        bine_inst.ReplaceUsesWithAndRemove(IR::Value{bine_func(ImmArg<T>(bine_lhs), ImmArg<T>(bine_rhs))});
        return false;
    }
    if (bine_lhs.IsImmediate()) {
        const IR::Inst* const bine_rhsInst = bine_rhs.Inst();
        if (bine_rhsInst->GetOpcode() == bine_inst.GetOpcode() && bine_rhsInst->Arg(1).IsImmediate()) {
            const auto bine_combined = bine_func(ImmArg<T>(bine_lhs), ImmArg<T>(bine_rhsInst->Arg(1)));
            bine_inst.SetArg(0, bine_rhsInst->Arg(0));
            bine_inst.SetArg(1, IR::Value{bine_combined});
        } else {
            bine_inst.SetArg(0, bine_rhs);
            bine_inst.SetArg(1, bine_lhs);
        }
    } else if (bine_rhs.IsImmediate()) {
        const IR::Inst* const bine_lhsInst = bine_lhs.Inst();
        if (bine_lhsInst->GetOpcode() == bine_inst.GetOpcode() && bine_lhsInst->Arg(1).IsImmediate()) {
            const auto bine_combined = bine_func(ImmArg<T>(bine_rhs), ImmArg<T>(bine_lhsInst->Arg(1)));
            bine_inst.SetArg(0, bine_lhsInst->Arg(0));
            bine_inst.SetArg(1, IR::Value{bine_combined});
        }
    }
    return true;
}

/// f(g(x)) = x when the operand is the inverse operation.
void FoldInverse(IR::Inst& bine_inst, Opcode bine_inverse) {
    const IR::Value bine_value = bine_inst.Arg(0);
    if (!bine_value.IsImmediate() && bine_value.Inst()->GetOpcode() == bine_inverse) {
        bine_inst.ReplaceUsesWithAndRemove(bine_value.Inst()->Arg(0));
    }
}

template <typename Dest, typename Source>
void FoldBitCast(IR::Inst& bine_inst, Opcode bine_reverse) {
    const IR::Value bine_value = bine_inst.Arg(0);
    if (bine_value.IsImmediate()) {
        bine_inst.ReplaceUsesWithAndRemove(IR::Value{std::bit_cast<Dest>(ImmArg<Source>(bine_value))});
    } else {
        FoldInverse(bine_inst, bine_reverse);
    }
}

/// Unpacking a 64-bit value into two words: an immediate splits.
void FoldUnpack2x32(IR::Block& bine_block, IR::Inst& bine_inst, Opcode bine_pack) {
    const IR::Value bine_value = bine_inst.Arg(0);
    if (!bine_value.IsImmediate()) {
        FoldInverse(bine_inst, bine_pack);
        return;
    }
    IR::IREmitter bine_ir{bine_block, IR::Block::InstructionList::s_iterator_to(bine_inst)};
    const auto bine_lo = bine_ir.Imm32(static_cast<u32>(bine_value.U64()));
    const auto bine_hi = bine_ir.Imm32(static_cast<u32>(bine_value.U64() >> 32));
    bine_inst.ReplaceUsesWithAndRemove(bine_ir.CompositeConstruct(bine_lo, bine_hi));
}

/// The component `index` of a composite built by construct/insert instructions.
std::optional<IR::Value> ComponentOf(IR::Value bine_composite, Opcode bine_insert, Opcode bine_construct,
                                     u32 bine_index) {
    while (true) {
        const IR::Inst* const bine_inst = bine_composite.Inst();
        if (bine_inst->GetOpcode() == bine_construct) {
            return bine_inst->Arg(bine_index);
        }
        if (bine_inst->GetOpcode() != bine_insert || !bine_inst->Arg(2).IsImmediate()) {
            return std::nullopt;
        }
        if (bine_inst->Arg(2).U32() == bine_index) {
            return bine_inst->Arg(1);
        }
        bine_composite = bine_inst->Arg(0);
        if (bine_composite.IsImmediate()) {
            return std::nullopt;
        }
    }
}

void FoldCompositeExtract(IR::Inst& bine_inst, Opcode bine_construct, Opcode bine_insert) {
    const IR::Value bine_composite = bine_inst.Arg(0);
    const IR::Value bine_index = bine_inst.Arg(1);
    if (bine_composite.IsImmediate() || !bine_index.IsImmediate()) {
        return;
    }
    if (const auto bine_component = ComponentOf(bine_composite, bine_insert, bine_construct, bine_index.U32())) {
        bine_inst.ReplaceUsesWithAndRemove(*bine_component);
    }
}

/// A composite rebuilt from the components of one composite, in order, is that composite.
void FoldCompositeConstruct(IR::Inst& bine_inst, Opcode bine_extract) {
    IR::Value bine_source{};
    for (size_t bine_i = 0; bine_i < bine_inst.NumArgs(); ++bine_i) {
        const IR::Value bine_value = bine_inst.Arg(bine_i);
        if (bine_value.IsImmediate()) {
            return;
        }
        const IR::Inst* const bine_element = bine_value.Inst();
        if (bine_element->GetOpcode() != bine_extract || bine_element->Arg(1).U32() != bine_i) {
            return;
        }
        if (bine_source.IsEmpty()) {
            bine_source = bine_element->Arg(0);
        } else if (bine_source != bine_element->Arg(0)) {
            return;
        }
    }
    bine_inst.ReplaceUsesWithAndRemove(bine_source);
}

void FoldLogicalAnd(IR::Inst& bine_inst) {
    if (!FoldCommutative<bool>(bine_inst, [](bool bine_a, bool bine_b) { return bine_a && bine_b; })) {
        return;
    }
    const IR::Value bine_rhs = bine_inst.Arg(1);
    if (bine_rhs.IsImmediate()) {
        bine_inst.ReplaceUsesWithAndRemove(bine_rhs.U1() ? bine_inst.Arg(0) : IR::Value{false});
    }
}

void FoldLogicalOr(IR::Inst& bine_inst) {
    if (!FoldCommutative<bool>(bine_inst, [](bool bine_a, bool bine_b) { return bine_a || bine_b; })) {
        return;
    }
    const IR::Value bine_rhs = bine_inst.Arg(1);
    if (bine_rhs.IsImmediate()) {
        bine_inst.ReplaceUsesWithAndRemove(bine_rhs.U1() ? IR::Value{true} : bine_inst.Arg(0));
    }
}

void FoldLogicalNot(IR::Inst& bine_inst) {
    const IR::Value bine_value = bine_inst.Arg(0);
    if (bine_value.IsImmediate()) {
        bine_inst.ReplaceUsesWithAndRemove(IR::Value{!bine_value.U1()});
    } else {
        FoldInverse(bine_inst, Opcode::LogicalNot);
    }
}

void FoldSelect(IR::Inst& bine_inst) {
    const IR::Value bine_cond = bine_inst.Arg(0);
    if (bine_cond.IsImmediate()) {
        bine_inst.ReplaceUsesWithAndRemove(bine_cond.U1() ? bine_inst.Arg(1) : bine_inst.Arg(2));
        return;
    }
    // select(c, true, false) = c
    if (bine_inst.GetOpcode() == Opcode::SelectU1 && bine_inst.Arg(1).IsImmediate() && bine_inst.Arg(1).U1() &&
        bine_inst.Arg(2).IsImmediate() && !bine_inst.Arg(2).U1()) {
        bine_inst.ReplaceUsesWithAndRemove(bine_cond);
    }
}

void FoldInverseBallot(IR::Inst& bine_inst) {
    const IR::Value bine_mask = bine_inst.Arg(0);
    if (!bine_mask.IsImmediate()) {
        FoldInverse(bine_inst, Opcode::Ballot);
    } else if (bine_mask.U64() == 0ULL) {
        bine_inst.ReplaceUsesWithAndRemove(IR::Value{false});
    } else if (bine_mask.U64() == std::numeric_limits<u64>::max()) {
        bine_inst.ReplaceUsesWithAndRemove(IR::Value{true});
    }
}

void FoldDiscardCond(IR::Inst& bine_inst) {
    const IR::Value bine_cond = bine_inst.Arg(0);
    if (!bine_cond.IsImmediate()) {
        return;
    }
    if (bine_cond.U1()) {
        bine_inst.ReplaceOpcode(Opcode::Discard);
    } else {
        bine_inst.Invalidate();
    }
}

template <typename T>
void FoldAdd(IR::Inst& bine_inst) {
    if (FoldCommutative<T>(bine_inst, [](T bine_a, T bine_b) { return bine_a + bine_b; })) {
        const IR::Value bine_rhs = bine_inst.Arg(1);
        if (bine_rhs.IsImmediate() && ImmArg<T>(bine_rhs) == 0) {
            bine_inst.ReplaceUsesWithAndRemove(bine_inst.Arg(0));
        }
    }
}

template <typename T>
void FoldMul(IR::Inst& bine_inst) {
    if (!FoldCommutative<T>(bine_inst, [](T bine_a, T bine_b) { return bine_a * bine_b; })) {
        return;
    }
    const IR::Value bine_rhs = bine_inst.Arg(1);
    if (bine_rhs.IsImmediate() && ImmArg<T>(bine_rhs) == 0) {
        bine_inst.ReplaceUsesWithAndRemove(IR::Value(0u));
    } else if (bine_rhs.IsImmediate() && ImmArg<T>(bine_rhs) == 1) {
        bine_inst.ReplaceUsesWithAndRemove(bine_inst.Arg(0));
    }
}

constexpr size_t NumOpcodes = [] {
    size_t count = 0;
#define OPCODE(...) ++count;
#include "shader/ir/opcodes.inc"
#undef OPCODE
    return count;
}();

/// For each opcode, the operation it undoes (Void for none): the format packs and unpacks, the
/// half conversions, and packing two words to 64 bits.
constexpr auto InverseTable = [] {
    std::array<Opcode, NumOpcodes> bine_table{};
    bine_table.fill(Opcode::Void);
    const auto bine_pair = [&](Opcode bine_a, Opcode bine_b) {
        bine_table[size_t(bine_a)] = bine_b;
        bine_table[size_t(bine_b)] = bine_a;
    };
    bine_pair(Opcode::PackUnorm2x16, Opcode::UnpackUnorm2x16);
    bine_pair(Opcode::PackSnorm2x16, Opcode::UnpackSnorm2x16);
    bine_pair(Opcode::PackUint2x16, Opcode::UnpackUint2x16);
    bine_pair(Opcode::PackSint2x16, Opcode::UnpackSint2x16);
    bine_pair(Opcode::PackHalf2x16, Opcode::UnpackHalf2x16);
    bine_pair(Opcode::PackUnorm4x8, Opcode::UnpackUnorm4x8);
    bine_pair(Opcode::PackSnorm4x8, Opcode::UnpackSnorm4x8);
    bine_pair(Opcode::PackUint4x8, Opcode::UnpackUint4x8);
    bine_pair(Opcode::PackSint4x8, Opcode::UnpackSint4x8);
    bine_pair(Opcode::PackUfloat10_11_11, Opcode::UnpackUfloat10_11_11);
    bine_pair(Opcode::PackUnorm2_10_10_10, Opcode::UnpackUnorm2_10_10_10);
    bine_pair(Opcode::PackSnorm2_10_10_10, Opcode::UnpackSnorm2_10_10_10);
    bine_pair(Opcode::PackUint2_10_10_10, Opcode::UnpackUint2_10_10_10);
    bine_pair(Opcode::PackSint2_10_10_10, Opcode::UnpackSint2_10_10_10);
    bine_pair(Opcode::ConvertF32F16, Opcode::ConvertF16F32);
    // The unpacks of these fold immediates too (FoldUnpack2x32).
    bine_table[size_t(Opcode::PackUint2x32)] = Opcode::UnpackUint2x32;
    bine_table[size_t(Opcode::PackDouble2x32)] = Opcode::UnpackDouble2x32;
    return bine_table;
}();

u32 BitReverse(u32 bine_value) {
    u32 bine_result{};
    for (int bine_i = 0; bine_i < 32; bine_i++, bine_value >>= 1) {
        bine_result = (bine_result << 1) | (bine_value & 1);
    }
    return bine_result;
}

void FoldInst(IR::Block& bine_block, IR::Inst& bine_inst) {
    const Opcode bine_op = bine_inst.GetOpcode();
    if (const Opcode bine_inverse = InverseTable[size_t(bine_op)]; bine_inverse != Opcode::Void) {
        FoldInverse(bine_inst, bine_inverse);
        return;
    }
    switch (bine_op) {
    case Opcode::IAdd32:
        return FoldAdd<u32>(bine_inst);
    case Opcode::IMul32:
        return FoldMul<u32>(bine_inst);
    case Opcode::ISub32:
        return FoldImmediates(bine_inst, [](u32 bine_a, u32 bine_b) { return bine_a - bine_b; });
    case Opcode::UDiv32:
        return FoldImmediates(bine_inst, [](u32 bine_a, u32 bine_b) {
            ASSERT_MSG(bine_b != 0, "Folding UDiv32 with divisor 0");
            return bine_a / bine_b;
        });
    case Opcode::UMod32:
        return FoldImmediates(bine_inst, [](u32 bine_a, u32 bine_b) {
            ASSERT_MSG(bine_b != 0, "Folding UMod32 with modulo 0");
            return bine_a % bine_b;
        });
    case Opcode::UMin32:
        return FoldImmediates(bine_inst, [](u32 bine_a, u32 bine_b) { return bine_a > bine_b ? bine_b : bine_a; });
    case Opcode::UMax32:
        return FoldImmediates(bine_inst, [](u32 bine_a, u32 bine_b) { return bine_a > bine_b ? bine_a : bine_b; });
    case Opcode::ShiftLeftLogical32:
        return FoldImmediates(bine_inst, [](u32 bine_a, u32 bine_b) { return static_cast<u32>(bine_a << bine_b); });
    case Opcode::ShiftRightLogical32:
        return FoldImmediates(bine_inst, [](u32 bine_a, u32 bine_b) { return static_cast<u32>(bine_a >> bine_b); });
    case Opcode::ShiftRightArithmetic32:
        return FoldImmediates(bine_inst, [](s32 bine_a, s32 bine_b) { return static_cast<u32>(bine_a >> bine_b); });
    case Opcode::ConvertF32U32:
        return FoldImmediates(bine_inst, [](u32 bine_a) { return static_cast<f32>(bine_a); });
    case Opcode::FPNeg32:
        return FoldImmediates(bine_inst, [](f32 bine_a) { return -bine_a; });

    case Opcode::SLessThan32:
        return FoldImmediates(bine_inst, [](s32 bine_a, s32 bine_b) { return bine_a < bine_b; });
    case Opcode::SLessThan64:
        return FoldImmediates(bine_inst, [](s64 bine_a, s64 bine_b) { return bine_a < bine_b; });
    case Opcode::ULessThan32:
        return FoldImmediates(bine_inst, [](u32 bine_a, u32 bine_b) { return bine_a < bine_b; });
    case Opcode::ULessThan64:
        return FoldImmediates(bine_inst, [](u64 bine_a, u64 bine_b) { return bine_a < bine_b; });
    case Opcode::SLessThanEqual32:
        return FoldImmediates(bine_inst, [](s32 bine_a, s32 bine_b) { return bine_a <= bine_b; });
    case Opcode::SLessThanEqual64:
        return FoldImmediates(bine_inst, [](s64 bine_a, s64 bine_b) { return bine_a <= bine_b; });
    case Opcode::ULessThanEqual32:
        return FoldImmediates(bine_inst, [](u32 bine_a, u32 bine_b) { return bine_a <= bine_b; });
    case Opcode::ULessThanEqual64:
        return FoldImmediates(bine_inst, [](u64 bine_a, u64 bine_b) { return bine_a <= bine_b; });
    case Opcode::SGreaterThan32:
        return FoldImmediates(bine_inst, [](s32 bine_a, s32 bine_b) { return bine_a > bine_b; });
    case Opcode::SGreaterThan64:
        return FoldImmediates(bine_inst, [](s64 bine_a, s64 bine_b) { return bine_a > bine_b; });
    case Opcode::UGreaterThan32:
        return FoldImmediates(bine_inst, [](u32 bine_a, u32 bine_b) { return bine_a > bine_b; });
    case Opcode::UGreaterThan64:
        return FoldImmediates(bine_inst, [](u64 bine_a, u64 bine_b) { return bine_a > bine_b; });
    case Opcode::SGreaterThanEqual32:
        return FoldImmediates(bine_inst, [](s32 bine_a, s32 bine_b) { return bine_a >= bine_b; });
    case Opcode::SGreaterThanEqual64:
        return FoldImmediates(bine_inst, [](s64 bine_a, s64 bine_b) { return bine_a >= bine_b; });
    case Opcode::UGreaterThanEqual32:
        return FoldImmediates(bine_inst, [](u32 bine_a, u32 bine_b) { return bine_a >= bine_b; });
    case Opcode::UGreaterThanEqual64:
        return FoldImmediates(bine_inst, [](u64 bine_a, u64 bine_b) { return bine_a >= bine_b; });
    case Opcode::IEqual32:
        return FoldImmediates(bine_inst, [](u32 bine_a, u32 bine_b) { return bine_a == bine_b; });
    case Opcode::IEqual64:
        return FoldImmediates(bine_inst, [](u64 bine_a, u64 bine_b) { return bine_a == bine_b; });
    case Opcode::INotEqual32:
        return FoldImmediates(bine_inst, [](u32 bine_a, u32 bine_b) { return bine_a != bine_b; });
    case Opcode::INotEqual64:
        return FoldImmediates(bine_inst, [](u64 bine_a, u64 bine_b) { return bine_a != bine_b; });

    case Opcode::BitwiseAnd32:
        return FoldImmediates(bine_inst, [](u32 bine_a, u32 bine_b) { return bine_a & bine_b; });
    case Opcode::BitwiseAnd64:
        return FoldImmediates(bine_inst, [](u64 bine_a, u64 bine_b) { return bine_a & bine_b; });
    case Opcode::BitwiseOr32:
        return FoldImmediates(bine_inst, [](u32 bine_a, u32 bine_b) { return bine_a | bine_b; });
    case Opcode::BitwiseOr64:
        return FoldImmediates(bine_inst, [](u64 bine_a, u64 bine_b) { return bine_a | bine_b; });
    case Opcode::BitwiseXor32:
        return FoldImmediates(bine_inst, [](u32 bine_a, u32 bine_b) { return bine_a ^ bine_b; });
    case Opcode::BitwiseNot32:
        return FoldImmediates(bine_inst, [](u32 bine_a) { return ~bine_a; });
    case Opcode::BitReverse32:
        return FoldImmediates(bine_inst, [](u32 bine_a) { return BitReverse(bine_a); });
    case Opcode::BitCount32:
        return FoldImmediates(bine_inst, [](u32 bine_a) { return static_cast<u32>(std::popcount(bine_a)); });
    case Opcode::BitCount64:
        return FoldImmediates(bine_inst, [](u64 bine_a) { return static_cast<u32>(std::popcount(bine_a)); });
    case Opcode::BitFieldUExtract:
        return FoldImmediates(bine_inst, [](u32 bine_base, u32 bine_shift, u32 bine_count) {
            if (size_t(bine_shift) + size_t(bine_count) > 32) {
                UNREACHABLE_MSG("Undefined result in {}({}, {}, {})", Opcode::BitFieldUExtract,
                                bine_base, bine_shift, bine_count);
            }
            const u32 bine_mask = bine_count == 32 ? ~0u : (1u << bine_count) - 1;
            return (bine_base >> bine_shift) & bine_mask;
        });
    case Opcode::BitFieldSExtract:
        return FoldImmediates(bine_inst, [](s32 bine_base, u32 bine_shift, u32 bine_count) {
            const size_t bine_end = size_t(bine_shift) + size_t(bine_count);
            const size_t bine_leftShift = 32 - bine_end;
            const size_t bine_rightShift = size_t(32 - bine_count);
            if (bine_end > 32 || bine_leftShift >= 32 || bine_rightShift >= 32) {
                UNREACHABLE_MSG("Undefined result in {}({}, {}, {})", Opcode::BitFieldSExtract,
                                bine_base, bine_shift, bine_count);
            }
            return static_cast<u32>((bine_base << bine_leftShift) >> bine_rightShift);
        });
    case Opcode::BitFieldInsert32:
        return FoldImmediates(bine_inst, [](u32 bine_base, u32 bine_insert, u32 bine_offset, u32 bine_bits) {
            if (bine_bits >= 32 || bine_offset >= 32) {
                UNREACHABLE_MSG("Undefined result in {}({}, {}, {}, {})", Opcode::BitFieldInsert32,
                                bine_base, bine_insert, bine_offset, bine_bits);
            }
            return (bine_base & ~(~(~0u << bine_bits) << bine_offset)) | (bine_insert << bine_offset);
        });
    case Opcode::BitFieldInsert64:
        return FoldImmediates(bine_inst, [](u64 bine_base, u64 bine_insert, u32 bine_offset, u32 bine_bits) {
            if (bine_bits >= 64 || bine_offset >= 64) {
                UNREACHABLE_MSG("Undefined result in {}({}, {}, {}, {})", Opcode::BitFieldInsert64,
                                bine_base, bine_insert, bine_offset, bine_bits);
            }
            return (bine_base & ~(~(~u64{0} << bine_bits) << bine_offset)) | (bine_insert << bine_offset);
        });

    case Opcode::LogicalAnd:
        return FoldLogicalAnd(bine_inst);
    case Opcode::LogicalOr:
        return FoldLogicalOr(bine_inst);
    case Opcode::LogicalNot:
        return FoldLogicalNot(bine_inst);
    case Opcode::SelectU1:
    case Opcode::SelectU32:
    case Opcode::SelectF32:
        return FoldSelect(bine_inst);

    case Opcode::BitCastF32U32:
        return FoldBitCast<f32, u32>(bine_inst, Opcode::BitCastU32F32);
    case Opcode::BitCastU32F32:
        return FoldBitCast<u32, f32>(bine_inst, Opcode::BitCastF32U32);
    case Opcode::UnpackUint2x32:
        return FoldUnpack2x32(bine_block, bine_inst, Opcode::PackUint2x32);
    case Opcode::UnpackDouble2x32:
        return FoldUnpack2x32(bine_block, bine_inst, Opcode::PackDouble2x32);
    case Opcode::InverseBallot:
        return FoldInverseBallot(bine_inst);

    case Opcode::CompositeExtractU32x2:
        return FoldCompositeExtract(bine_inst, Opcode::CompositeConstructU32x2,
                                    Opcode::CompositeInsertU32x2);
    case Opcode::CompositeExtractU32x3:
        return FoldCompositeExtract(bine_inst, Opcode::CompositeConstructU32x3,
                                    Opcode::CompositeInsertU32x3);
    case Opcode::CompositeExtractU32x4:
        return FoldCompositeExtract(bine_inst, Opcode::CompositeConstructU32x4,
                                    Opcode::CompositeInsertU32x4);
    case Opcode::CompositeExtractF32x2:
        return FoldCompositeExtract(bine_inst, Opcode::CompositeConstructF32x2,
                                    Opcode::CompositeInsertF32x2);
    case Opcode::CompositeExtractF32x3:
        return FoldCompositeExtract(bine_inst, Opcode::CompositeConstructF32x3,
                                    Opcode::CompositeInsertF32x3);
    case Opcode::CompositeExtractF32x4:
        return FoldCompositeExtract(bine_inst, Opcode::CompositeConstructF32x4,
                                    Opcode::CompositeInsertF32x4);
    case Opcode::CompositeConstructU32x2:
        return FoldCompositeConstruct(bine_inst, Opcode::CompositeExtractU32x2);
    case Opcode::CompositeConstructU32x3:
        return FoldCompositeConstruct(bine_inst, Opcode::CompositeExtractU32x3);
    case Opcode::CompositeConstructU32x4:
        return FoldCompositeConstruct(bine_inst, Opcode::CompositeExtractU32x4);

    case Opcode::DiscardCond:
        return FoldDiscardCond(bine_inst);
    default:
        break;
    }
}

} // namespace

void ConstantPropagationPass(IR::BlockList& bine_program) {
    for (auto bine_it = bine_program.rbegin(); bine_it != bine_program.rend(); ++bine_it) {
        IR::Block* const bine_block = *bine_it;
        for (IR::Inst& bine_inst : bine_block->Instructions()) {
            FoldInst(*bine_block, bine_inst);
        }
    }
}

} // namespace Shader::Optimization
