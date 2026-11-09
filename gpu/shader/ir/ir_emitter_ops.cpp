// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// IREmitter: the operations that build composites, arithmetic and conversions (the simple
// one-instruction emitters are in ir_emitter.cpp).
#include "shader/ir/ir_emitter.h"

#include <array>

#include "shader/ir/ir_emitter_impl.h"

namespace Shader::IR {

using Detail::ExpectSameTypes;
using Detail::ThrowInvalidType;

// The emitters are one macro call each: the declaration's parameters and the single Inst()
// call stay together, and the repetitive bodies are not repeated in the source.
#define BB_EMIT_RET0(ret, name, op_expr)                                                          \
    ret IREmitter::name() {                                                                       \
        return Inst<ret>(op_expr);                                                                \
    }
#define BB_EMIT_VOID0(name, op_expr)                                                              \
    void IREmitter::name() {                                                                      \
        Inst(op_expr);                                                                            \
    }
#define BB_EMIT_RET(ret, name, decls, op_expr, ...)                                               \
    ret IREmitter::name decls {                                                                   \
        return Inst<ret>(op_expr, __VA_ARGS__);                                                   \
    }
#define BB_EMIT_VOID(name, decls, op_expr, ...)                                                   \
    void IREmitter::name decls {                                                                  \
        Inst(op_expr, __VA_ARGS__);                                                               \
    }
#define BB_EMIT_IMM(ret, name, ptype)                                                             \
    ret IREmitter::name(ptype value) const {                                                      \
        return ret{Value{value}};                                                                 \
    }
#define BB_EMIT_IMM_CAST(ret, name, ptype, cast)                                                  \
    ret IREmitter::name(ptype value) const {                                                      \
        return ret{Value{static_cast<cast>(value)}};                                              \
    }
#define BB_EMIT_BITCAST(dst, src, op)                                                             \
    template <>                                                                                   \
    dst IREmitter::BitCast<dst, src>(const src& value) {                                          \
        return Inst<dst>(Opcode::op, value);                                                      \
    }


// Composites.

Value IREmitter::CompositeConstruct(const Value& v1, const Value& v2) {
    ExpectSameTypes(v1, v2);
    switch (v1.Type()) {
    case Type::U32:
        return Inst(Opcode::CompositeConstructU32x2, v1, v2);
    case Type::U32x2:
        return Inst(Opcode::CompositeConstructU32x2x2, v1, v2);
    case Type::F32:
        return Inst(Opcode::CompositeConstructF32x2, v1, v2);
    case Type::F32x2:
        return Inst(Opcode::CompositeConstructF32x2x2, v1, v2);
    default:
        ThrowInvalidType(v1.Type());
    }
}

Value IREmitter::CompositeConstruct(const Value& v1, const Value& v2, const Value& v3) {
    ExpectSameTypes(v1, v2, v3);
    switch (v1.Type()) {
    case Type::U32:
        return Inst(Opcode::CompositeConstructU32x3, v1, v2, v3);
    case Type::F32:
        return Inst(Opcode::CompositeConstructF32x3, v1, v2, v3);
    default:
        ThrowInvalidType(v1.Type());
    }
}

Value IREmitter::CompositeConstruct(const Value& v1, const Value& v2, const Value& v3,
                                    const Value& v4) {
    ExpectSameTypes(v1, v2, v3, v4);
    switch (v1.Type()) {
    case Type::U32:
        return Inst(Opcode::CompositeConstructU32x4, v1, v2, v3, v4);
    case Type::F32:
        return Inst(Opcode::CompositeConstructF32x4, v1, v2, v3, v4);
    default:
        ThrowInvalidType(v1.Type());
    }
}

Value IREmitter::CompositeConstruct(std::span<const Value> parts) {
    switch (parts.size()) {
    case 2:
        return CompositeConstruct(parts[0], parts[1]);
    case 3:
        return CompositeConstruct(parts[0], parts[1], parts[2]);
    case 4:
        return CompositeConstruct(parts[0], parts[1], parts[2], parts[3]);
    default:
        UNREACHABLE_MSG("composite of {} elements", parts.size());
    }
}

namespace {
/// The operation for a vector type among U32x2..4 and F32x2..4, and its element count.
struct VecOp {
    Opcode code;
    size_t count;
};
template <size_t N>
VecOp LookupVecOp(Type type, const std::array<Opcode, N>& ops32,
                  const std::array<Opcode, N>& ops_f32) {
    switch (type) {
    case Type::U32x2:
        return {ops32[0], 2};
    case Type::U32x3:
        return {ops32[1], 3};
    case Type::U32x4:
        return {ops32[2], 4};
    case Type::F32x2:
        return {ops_f32[0], 2};
    case Type::F32x3:
        return {ops_f32[1], 3};
    case Type::F32x4:
        return {ops_f32[2], 4};
    default:
        ThrowInvalidType(type);
    }
}
} // namespace

Value IREmitter::CompositeExtract(const Value& vector, size_t element) {
    const auto [code, count] = LookupVecOp<3>(
        vector.Type(),
        {Opcode::CompositeExtractU32x2, Opcode::CompositeExtractU32x3,
         Opcode::CompositeExtractU32x4},
        {Opcode::CompositeExtractF32x2, Opcode::CompositeExtractF32x3,
         Opcode::CompositeExtractF32x4});
    ASSERT_MSG(element < count, "Out of bounds element {}", element);
    return Inst(code, vector, Value{static_cast<u32>(element)});
}

Value IREmitter::CompositeInsert(const Value& vector, const Value& object, size_t element) {
    const auto [code, count] = LookupVecOp<3>(
        vector.Type(),
        {Opcode::CompositeInsertU32x2, Opcode::CompositeInsertU32x3, Opcode::CompositeInsertU32x4},
        {Opcode::CompositeInsertF32x2, Opcode::CompositeInsertF32x3,
         Opcode::CompositeInsertF32x4});
    ASSERT_MSG(element < count, "Out of bounds element {}", element);
    return Inst(code, vector, object, Value{static_cast<u32>(element)});
}

Value IREmitter::CompositeShuffle(const Value& first, const Value& second, size_t c0,
                                  size_t c1) {
    ExpectSameTypes(first, second);
    ASSERT_MSG(c0 < 4 && c1 < 4, "shuffle elements {}, {}", c0, c1);
    switch (first.Type()) {
    case Type::U32x4:
        return Inst(Opcode::CompositeShuffleU32x2, first, second, Value{u32(c0)},
                    Value{u32(c1)});
    case Type::F32x4:
        return Inst(Opcode::CompositeShuffleF32x2, first, second, Value{u32(c0)},
                    Value{u32(c1)});
    default:
        ThrowInvalidType(first.Type());
    }
}

Value IREmitter::CompositeShuffle(const Value& first, const Value& second, size_t c0,
                                  size_t c1, size_t c2) {
    ExpectSameTypes(first, second);
    ASSERT_MSG(c0 < 6 && c1 < 6 && c2 < 6, "shuffle elements {}, {}, {}", c0, c1,
               c2);
    switch (first.Type()) {
    case Type::U32x4:
        return Inst(Opcode::CompositeShuffleU32x3, first, second, Value{u32(c0)},
                    Value{u32(c1)}, Value{u32(c2)});
    case Type::F32x4:
        return Inst(Opcode::CompositeShuffleF32x3, first, second, Value{u32(c0)},
                    Value{u32(c1)}, Value{u32(c2)});
    default:
        ThrowInvalidType(first.Type());
    }
}

Value IREmitter::CompositeShuffle(const Value& first, const Value& second, size_t c0,
                                  size_t c1, size_t c2, size_t c3) {
    ExpectSameTypes(first, second);
    ASSERT_MSG(c0 < 8 && c1 < 8 && c2 < 8 && c3 < 8,
               "shuffle elements {}, {}, {}, {}", c0, c1, c2, c3);
    switch (first.Type()) {
    case Type::U32x4:
        return Inst(Opcode::CompositeShuffleU32x4, first, second, Value{u32(c0)},
                    Value{u32(c1)}, Value{u32(c2)}, Value{u32(c3)});
    case Type::F32x4:
        return Inst(Opcode::CompositeShuffleF32x4, first, second, Value{u32(c0)},
                    Value{u32(c1)}, Value{u32(c2)}, Value{u32(c3)});
    default:
        ThrowInvalidType(first.Type());
    }
}

Value IREmitter::Select(const U1& mask, const Value& when_true, const Value& when_false) {
    ExpectSameTypes(when_true, when_false);
    switch (when_true.Type()) {
    case Type::U1:
        return Inst(Opcode::SelectU1, mask, when_true, when_false);
    case Type::U32:
        return Inst(Opcode::SelectU32, mask, when_true, when_false);
    case Type::F32:
        return Inst(Opcode::SelectF32, mask, when_true, when_false);
    case Type::U64:
        return Inst(Opcode::SelectU64, mask, when_true, when_false);
    default:
        UNREACHABLE_MSG("Invalid type {}", when_true.Type());
    }
}

// Packing.

BB_EMIT_RET(U64, PackUint2x32, (const Value& vector), Opcode::PackUint2x32, vector)
BB_EMIT_RET(Value, UnpackUint2x32, (const U64& value), Opcode::UnpackUint2x32, value)
BB_EMIT_RET(F64, PackDouble2x32, (const Value& vector), Opcode::PackDouble2x32, vector)
BB_EMIT_RET(Value, UnpackDouble2x32, (const F64& value), Opcode::UnpackDouble2x32, value)

namespace {
/// Operations of a packed layout by number format (Phi marks "none").
struct PackOps {
    Opcode unorm = Opcode::Phi;
    Opcode snorm = Opcode::Phi;
    Opcode uint = Opcode::Phi;
    Opcode sint = Opcode::Phi;
    Opcode fp = Opcode::Phi;

    Opcode Lookup(::Gcn::NumberFormat format, const char* layout) const {
        Opcode code = Opcode::Phi;
        switch (format) {
        case ::Gcn::NumberFormat::Unorm:
            code = unorm;
            break;
        case ::Gcn::NumberFormat::Snorm:
            code = snorm;
            break;
        case ::Gcn::NumberFormat::Uint:
            code = uint;
            break;
        case ::Gcn::NumberFormat::Sint:
            code = sint;
            break;
        case ::Gcn::NumberFormat::Float:
            code = fp;
            break;
        default:
            break;
        }
        ASSERT_MSG(code != Opcode::Phi, "Unsupported {} number format: {}", layout, u32(format));
        return code;
    }
};
} // namespace

U32 IREmitter::Pack2x16(::Gcn::NumberFormat number_format, const Value& vector) {
    static constexpr PackOps table{Opcode::PackUnorm2x16, Opcode::PackSnorm2x16,
                                   Opcode::PackUint2x16, Opcode::PackSint2x16,
                                   Opcode::PackHalf2x16};
    return Inst<U32>(table.Lookup(number_format, "2x16"), vector);
}
Value IREmitter::Unpack2x16(::Gcn::NumberFormat number_format, const U32& value) {
    static constexpr PackOps table{Opcode::UnpackUnorm2x16, Opcode::UnpackSnorm2x16,
                                   Opcode::UnpackUint2x16, Opcode::UnpackSint2x16,
                                   Opcode::UnpackHalf2x16};
    return Inst(table.Lookup(number_format, "2x16"), value);
}
U32 IREmitter::Pack4x8(::Gcn::NumberFormat number_format, const Value& vector) {
    static constexpr PackOps table{Opcode::PackUnorm4x8, Opcode::PackSnorm4x8,
                                   Opcode::PackUint4x8, Opcode::PackSint4x8};
    return Inst<U32>(table.Lookup(number_format, "4x8"), vector);
}
Value IREmitter::Unpack4x8(::Gcn::NumberFormat number_format, const U32& value) {
    static constexpr PackOps table{Opcode::UnpackUnorm4x8, Opcode::UnpackSnorm4x8,
                                   Opcode::UnpackUint4x8, Opcode::UnpackSint4x8};
    return Inst(table.Lookup(number_format, "4x8"), value);
}
U32 IREmitter::Pack10_11_11(::Gcn::NumberFormat number_format, const Value& vector) {
    static constexpr PackOps table{.fp = Opcode::PackUfloat10_11_11};
    return Inst<U32>(table.Lookup(number_format, "10_11_11"), vector);
}
Value IREmitter::Unpack10_11_11(::Gcn::NumberFormat number_format, const U32& value) {
    static constexpr PackOps table{.fp = Opcode::UnpackUfloat10_11_11};
    return Inst(table.Lookup(number_format, "10_11_11"), value);
}
U32 IREmitter::Pack2_10_10_10(::Gcn::NumberFormat number_format, const Value& vector) {
    static constexpr PackOps table{Opcode::PackUnorm2_10_10_10, Opcode::PackSnorm2_10_10_10,
                                   Opcode::PackUint2_10_10_10, Opcode::PackSint2_10_10_10};
    return Inst<U32>(table.Lookup(number_format, "2_10_10_10"), vector);
}
Value IREmitter::Unpack2_10_10_10(::Gcn::NumberFormat number_format, const U32& value) {
    static constexpr PackOps table{Opcode::UnpackUnorm2_10_10_10, Opcode::UnpackSnorm2_10_10_10,
                                   Opcode::UnpackUint2_10_10_10, Opcode::UnpackSint2_10_10_10};
    return Inst(table.Lookup(number_format, "2_10_10_10"), value);
}

// Floating point.

F32F64 IREmitter::FPAdd(const F32F64& lhs, const F32F64& rhs) {
    ExpectSameTypes(lhs, rhs);
    return F32F64{By32Or64<F32, F64>(lhs.Type(), Opcode::FPAdd32, Opcode::FPAdd64, lhs, rhs)};
}

F32F64 IREmitter::FPSub(const F32F64& lhs, const F32F64& rhs) {
    ExpectSameTypes(lhs, rhs);
    if (lhs.Type() != Type::F32) {
        ThrowInvalidType(lhs.Type());
    }
    return Inst<F32>(Opcode::FPSub32, lhs, rhs);
}

F32F64 IREmitter::FPMul(const F32F64& lhs, const F32F64& rhs) {
    ExpectSameTypes(lhs, rhs);
    return F32F64{By32Or64<F32, F64>(lhs.Type(), Opcode::FPMul32, Opcode::FPMul64, lhs, rhs)};
}

F32F64 IREmitter::FPDiv(const F32F64& lhs, const F32F64& rhs) {
    ExpectSameTypes(lhs, rhs);
    return F32F64{By32Or64<F32, F64>(lhs.Type(), Opcode::FPDiv32, Opcode::FPDiv64, lhs, rhs)};
}

F32F64 IREmitter::FPFma(const F32F64& lhs, const F32F64& rhs, const F32F64& addend) {
    ExpectSameTypes(lhs, rhs, addend);
    return F32F64{By32Or64<F32, F64>(lhs.Type(), Opcode::FPFma32, Opcode::FPFma64, lhs, rhs,
                                     addend)};
}

#define BB_FP_UNARY(name, op)                                                                     \
    F32F64 IREmitter::name(const F32F64& input) {                                                 \
        return F32F64{                                                                            \
            By32Or64<F32, F64>(input.Type(), Opcode::op##32, Opcode::op##64, input)};             \
    }
BB_FP_UNARY(FPAbs, FPAbs)
BB_FP_UNARY(FPNeg, FPNeg)
BB_FP_UNARY(FPRecip, FPRecip)
BB_FP_UNARY(FPRecipSqrt, FPRecipSqrt)
BB_FP_UNARY(FPSaturate, FPSaturate)
BB_FP_UNARY(FPRoundEven, FPRoundEven)
BB_FP_UNARY(FPFloor, FPFloor)
BB_FP_UNARY(FPCeil, FPCeil)
BB_FP_UNARY(FPTrunc, FPTrunc)
BB_FP_UNARY(FPFract, FPFract)
BB_FP_UNARY(FPFrexpSig, FPFrexpSig)
#undef BB_FP_UNARY

F32F64 IREmitter::FPAbsNeg(const F32F64& input, bool abs, bool neg) {
    const F32F64 result = abs ? FPAbs(input) : input;
    return neg ? FPNeg(result) : result;
}

BB_EMIT_RET(F32, FPCos, (const F32& value), Opcode::FPCos, value)
BB_EMIT_RET(F32, FPSin, (const F32& value), Opcode::FPSin, value)
BB_EMIT_RET(F32, FPExp2, (const F32& value), Opcode::FPExp2, value)
BB_EMIT_RET(F32, FPLog2, (const F32& value), Opcode::FPLog2, value)
BB_EMIT_RET(F32, FPPow, (const F32& x, const F32& y), Opcode::FPPow, x, y)
BB_EMIT_RET(F32, FPLdexp, (const F32& value, const U32& exp), Opcode::FPLdexp, value, exp)
BB_EMIT_RET(F32, FPSqrt, (const F32& value), Opcode::FPSqrt, value)

F32F64 IREmitter::FPClamp(const F32F64& value, const F32F64& min_value,
                          const F32F64& max_value) {
    ExpectSameTypes(value, min_value, max_value);
    return F32F64{By32Or64<F32, F64>(value.Type(), Opcode::FPClamp32, Opcode::FPClamp64, value,
                                     min_value, max_value)};
}

U32 IREmitter::FPFrexpExp(const F32F64& input) {
    return U32{By32Or64<U32, U32>(input.Type(), Opcode::FPFrexpExp32, Opcode::FPFrexpExp64,
                                  input)};
}

#define BB_FP_COMPARE(name, op)                                                                   \
    U1 IREmitter::name(const F32F64& lhs, const F32F64& rhs, bool ordered) {                      \
        ExpectSameTypes(lhs, rhs);                                                                \
        return U1{By32Or64<U1, U1>(lhs.Type(),                                                    \
                                   ordered ? Opcode::FPOrd##op##32 : Opcode::FPUnord##op##32,     \
                                   ordered ? Opcode::FPOrd##op##64 : Opcode::FPUnord##op##64,     \
                                   lhs, rhs)};                                                    \
    }
BB_FP_COMPARE(FPEqual, Equal)
BB_FP_COMPARE(FPNotEqual, NotEqual)
BB_FP_COMPARE(FPLessThan, LessThan)
BB_FP_COMPARE(FPGreaterThan, GreaterThan)
BB_FP_COMPARE(FPLessThanEqual, LessThanEqual)
BB_FP_COMPARE(FPGreaterThanEqual, GreaterThanEqual)
#undef BB_FP_COMPARE

U1 IREmitter::FPIsNan(const F32F64& input) {
    return U1{By32Or64<U1, U1>(input.Type(), Opcode::FPIsNan32, Opcode::FPIsNan64, input)};
}
U1 IREmitter::FPIsInf(const F32F64& input) {
    return U1{By32Or64<U1, U1>(input.Type(), Opcode::FPIsInf32, Opcode::FPIsInf64, input)};
}
BB_EMIT_RET(U1, FPCmpClass32, (const F32& value, const U32& op), Opcode::FPCmpClass32, value, op)

U1 IREmitter::FPOrdered(const F32F64& lhs, const F32F64& rhs) {
    ExpectSameTypes(lhs, rhs);
    const U1 lhs_ordered = LogicalNot(FPIsNan(lhs));
    return LogicalAnd(lhs_ordered, LogicalNot(FPIsNan(rhs)));
}
U1 IREmitter::FPUnordered(const F32F64& left, const F32F64& right) {
    ExpectSameTypes(left, right);
    const U1 left_nan = FPIsNan(left);
    return LogicalOr(left_nan, FPIsNan(right));
}

F32F64 IREmitter::FPMax(const F32F64& lhs, const F32F64& rhs) {
    ExpectSameTypes(lhs, rhs);
    return F32F64{By32Or64<F32, F64>(lhs.Type(), Opcode::FPMax32, Opcode::FPMax64, lhs, rhs)};
}
F32F64 IREmitter::FPMin(const F32F64& lhs, const F32F64& rhs) {
    ExpectSameTypes(lhs, rhs);
    return F32F64{By32Or64<F32, F64>(lhs.Type(), Opcode::FPMin32, Opcode::FPMin64, lhs, rhs)};
}
F32F64 IREmitter::FPMinTri(const F32F64& x, const F32F64& y, const F32F64& z) {
    return Inst<F32>(Opcode::FPMinTri32, x, y, z);
}
F32F64 IREmitter::FPMaxTri(const F32F64& x, const F32F64& y, const F32F64& z) {
    return Inst<F32>(Opcode::FPMaxTri32, x, y, z);
}
F32F64 IREmitter::FPMedTri(const F32F64& x, const F32F64& y, const F32F64& z) {
    return Inst<F32>(Opcode::FPMedTri32, x, y, z);
}

// Integers.

#define BB_INT_BINARY(name, op)                                                                   \
    U32U64 IREmitter::name(const U32U64& lhs, const U32U64& rhs) {                                \
        ExpectSameTypes(lhs, rhs);                                                                \
        return U32U64{By32Or64<U32, U64>(lhs.Type(), Opcode::op##32, Opcode::op##64, lhs, rhs)};  \
    }
BB_INT_BINARY(IAdd, IAdd)
BB_INT_BINARY(ISub, ISub)
BB_INT_BINARY(IMul, IMul)
BB_INT_BINARY(BitwiseAnd, BitwiseAnd)
BB_INT_BINARY(BitwiseOr, BitwiseOr)
BB_INT_BINARY(BitwiseXor, BitwiseXor)
#undef BB_INT_BINARY

Value IREmitter::IAddCarry(const U32& lhs, const U32& rhs) {
    ExpectSameTypes(lhs, rhs);
    if (lhs.Type() != Type::U32) {
        ThrowInvalidType(lhs.Type());
    }
    return Inst(Opcode::IAddCarry32, lhs, rhs);
}

BB_EMIT_RET(U32, IMulHi, (const U32& a, const U32& b, bool is_signed),
            is_signed ? Opcode::SMulHi : Opcode::UMulHi, a, b)
BB_EMIT_RET(U32, IDiv, (const U32& a, const U32& b, bool is_signed),
            is_signed ? Opcode::SDiv32 : Opcode::UDiv32, a, b)
BB_EMIT_RET(U32, IMod, (const U32& a, const U32& b, bool is_signed),
            is_signed ? Opcode::SMod32 : Opcode::UMod32, a, b)
U32U64 IREmitter::INeg(const U32U64& input) {
    return U32U64{By32Or64<U32, U64>(input.Type(), Opcode::INeg32, Opcode::INeg64, input)};
}
BB_EMIT_RET(U32, IAbs, (const U32& value), Opcode::IAbs32, value)

#define BB_SHIFT(name)                                                                            \
    U32U64 IREmitter::name(const U32U64& lhs, const U32& amount) {                                \
        if (amount.IsImmediate() && amount.U32() == 0) {                                          \
            return lhs;                                                                           \
        }                                                                                         \
        return U32U64{                                                                            \
            By32Or64<U32, U64>(lhs.Type(), Opcode::name##32, Opcode::name##64, lhs, amount)};     \
    }
BB_SHIFT(ShiftLeftLogical)
BB_SHIFT(ShiftRightLogical)
BB_SHIFT(ShiftRightArithmetic)
#undef BB_SHIFT

U32U64 IREmitter::BitFieldInsert(const U32U64& input, const U32U64& bits, const U32& low,
                                 const U32& width) {
    ExpectSameTypes(input, bits);
    return U32U64{By32Or64<U32, U64>(input.Type(), Opcode::BitFieldInsert32,
                                     Opcode::BitFieldInsert64, input, bits, low, width)};
}
U32 IREmitter::BitFieldExtract(const U32& input, const U32& low, const U32& width,
                               bool signed_op) {
    return Inst<U32>(signed_op ? Opcode::BitFieldSExtract : Opcode::BitFieldUExtract, input, low,
                     width);
}
BB_EMIT_RET(U32, BitReverse, (const U32& value), Opcode::BitReverse32, value)
U32 IREmitter::BitCount(const U32U64& input) {
    return U32{By32Or64<U32, U32>(input.Type(), Opcode::BitCount32, Opcode::BitCount64, input)};
}
U32U64 IREmitter::BitwiseNot(const U32U64& input) {
    return U32U64{
        By32Or64<U32, U64>(input.Type(), Opcode::BitwiseNot32, Opcode::BitwiseNot64, input)};
}
BB_EMIT_RET(U32, MaskedBitCount, (const U32& value, const U32& addend, bool hi),
            Opcode::MaskedBitCount32, value, addend, Imm1(hi))
BB_EMIT_RET(U32, FindSMsb, (const U32& value), Opcode::FindSMsb32, value)
U32 IREmitter::FindUMsb(const U32U64& input) {
    return U32{By32Or64<U32, U32>(input.Type(), Opcode::FindUMsb32, Opcode::FindUMsb64, input)};
}
U32 IREmitter::FindILsb(const U32U64& input) {
    return U32{By32Or64<U32, U32>(input.Type(), Opcode::FindILsb32, Opcode::FindILsb64, input)};
}

BB_EMIT_RET(U32, SMin, (const U32& a, const U32& b), Opcode::SMin32, a, b)
BB_EMIT_RET(U32, UMin, (const U32& a, const U32& b), Opcode::UMin32, a, b)
U32 IREmitter::IMin(const U32& a, const U32& b, bool is_signed) {
    if (is_signed) {
        return SMin(a, b);
    }
    return UMin(a, b);
}
BB_EMIT_RET(U32, SMax, (const U32& a, const U32& b), Opcode::SMax32, a, b)
BB_EMIT_RET(U32, UMax, (const U32& a, const U32& b), Opcode::UMax32, a, b)
U32 IREmitter::IMax(const U32& a, const U32& b, bool is_signed) {
    if (is_signed) {
        return SMax(a, b);
    }
    return UMax(a, b);
}
BB_EMIT_RET(U32, SMinTri, (const U32& a, const U32& b, const U32& c), Opcode::SMinTri32, a, b, c)
BB_EMIT_RET(U32, UMinTri, (const U32& a, const U32& b, const U32& c), Opcode::UMinTri32, a, b, c)
U32 IREmitter::IMinTri(const U32& a, const U32& b, const U32& c, bool is_signed) {
    if (is_signed) {
        return SMinTri(a, b, c);
    }
    return UMinTri(a, b, c);
}
BB_EMIT_RET(U32, SMaxTri, (const U32& a, const U32& b, const U32& c), Opcode::SMaxTri32, a, b, c)
BB_EMIT_RET(U32, UMaxTri, (const U32& a, const U32& b, const U32& c), Opcode::UMaxTri32, a, b, c)
U32 IREmitter::IMaxTri(const U32& x, const U32& y, const U32& z, bool is_signed) {
    if (is_signed) {
        return SMaxTri(x, y, z);
    }
    return UMaxTri(x, y, z);
}
BB_EMIT_RET(U32, SMedTri, (const U32& a, const U32& b, const U32& c), Opcode::SMedTri32, a, b, c)
BB_EMIT_RET(U32, UMedTri, (const U32& a, const U32& b, const U32& c), Opcode::UMedTri32, a, b, c)
U32 IREmitter::IMedTri(const U32& a, const U32& b, const U32& c, bool is_signed) {
    if (is_signed) {
        return SMedTri(a, b, c);
    }
    return UMedTri(a, b, c);
}
BB_EMIT_RET(U32, SClamp, (const U32& value, const U32& min, const U32& max), Opcode::SClamp32,
            value, min, max)
BB_EMIT_RET(U32, UClamp, (const U32& value, const U32& min, const U32& max), Opcode::UClamp32,
            value, min, max)

#define BB_INT_COMPARE(name, signed_op, unsigned_op)                                              \
    U1 IREmitter::name(const U32U64& lhs, const U32U64& rhs, bool is_signed) {                    \
        ExpectSameTypes(lhs, rhs);                                                                \
        return U1{By32Or64<U1, U1>(lhs.Type(),                                                    \
                                   is_signed ? Opcode::signed_op##32 : Opcode::unsigned_op##32,   \
                                   is_signed ? Opcode::signed_op##64 : Opcode::unsigned_op##64,   \
                                   lhs, rhs)};                                                    \
    }
BB_INT_COMPARE(ILessThan, SLessThan, ULessThan)
BB_INT_COMPARE(ILessThanEqual, SLessThanEqual, ULessThanEqual)
BB_INT_COMPARE(IGreaterThan, SGreaterThan, UGreaterThan)
BB_INT_COMPARE(IGreaterThanEqual, SGreaterThanEqual, UGreaterThanEqual)
#undef BB_INT_COMPARE

U1 IREmitter::IEqual(const U32U64& lhs, const U32U64& rhs) {
    ExpectSameTypes(lhs, rhs);
    return U1{By32Or64<U1, U1>(lhs.Type(), Opcode::IEqual32, Opcode::IEqual64, lhs, rhs)};
}
U1 IREmitter::INotEqual(const U32U64& lhs, const U32U64& rhs) {
    ExpectSameTypes(lhs, rhs);
    return U1{By32Or64<U1, U1>(lhs.Type(), Opcode::INotEqual32, Opcode::INotEqual64, lhs, rhs)};
}

BB_EMIT_RET(U1, LogicalOr, (const U1& a, const U1& b), Opcode::LogicalOr, a, b)
BB_EMIT_RET(U1, LogicalAnd, (const U1& a, const U1& b), Opcode::LogicalAnd, a, b)
BB_EMIT_RET(U1, LogicalXor, (const U1& a, const U1& b), Opcode::LogicalXor, a, b)
BB_EMIT_RET(U1, LogicalNot, (const U1& value), Opcode::LogicalNot, value)

// Conversions. Only the pairs below exist.

U32U64 IREmitter::ConvertFToS(size_t bits, const F32F64& input) {
    ASSERT_MSG(bits == 32, "Invalid destination bitsize {}", bits);
    return U32U64{By32Or64<U32, U32>(input.Type(), Opcode::ConvertS32F32, Opcode::ConvertS32F64,
                                     input)};
}

U32U64 IREmitter::ConvertFToU(size_t bits, const F32F64& input) {
    ASSERT_MSG(bits == 32, "Invalid destination bitsize {}", bits);
    if (input.Type() != Type::F32) {
        ThrowInvalidType(input.Type());
    }
    return Inst<U32>(Opcode::ConvertU32F32, input);
}

U32U64 IREmitter::ConvertFToI(size_t bits, bool is_signed, const F32F64& input) {
    return is_signed ? ConvertFToS(bits, input) : ConvertFToU(bits, input);
}

F32F64 IREmitter::ConvertSToF(size_t dest_bits, size_t src_bits, const Value& input) {
    if (src_bits == 32 && dest_bits == 32) {
        return Inst<F32>(Opcode::ConvertF32S32, input);
    }
    if (src_bits == 32 && dest_bits == 64) {
        return Inst<F64>(Opcode::ConvertF64S32, input);
    }
    UNREACHABLE_MSG("Invalid bit size combination dst={} src={}", dest_bits, src_bits);
}

F32F64 IREmitter::ConvertUToF(size_t dest_bits, size_t src_bits, const Value& input) {
    if (dest_bits == 32 && src_bits == 16) {
        return Inst<F32>(Opcode::ConvertF32U16, input);
    }
    if (dest_bits == 32 && src_bits == 32) {
        return Inst<F32>(Opcode::ConvertF32U32, input);
    }
    if ((dest_bits == 32 || dest_bits == 64) && src_bits == 32) {
        return Inst<F64>(Opcode::ConvertF64U32, input);
    }
    UNREACHABLE_MSG("Invalid bit size combination dst={} src={}", dest_bits, src_bits);
}

F32F64 IREmitter::ConvertIToF(size_t dest_bits, size_t src_bits, bool is_signed,
                              const Value& input) {
    return is_signed ? ConvertSToF(dest_bits, src_bits, input)
                     : ConvertUToF(dest_bits, src_bits, input);
}

U8U16U32U64 IREmitter::UConvert(size_t result_bits, const U8U16U32U64& input) {
    // A result size falls through to the larger ones when it has no conversion of this type.
    const Type type = input.Type();
    switch (result_bits) {
    case 8:
        if (type == Type::U32) {
            return Inst<U8>(Opcode::ConvertU8U32, input);
        }
        [[fallthrough]];
    case 16:
        if (type == Type::U32) {
            return Inst<U16>(Opcode::ConvertU16U32, input);
        }
        [[fallthrough]];
    case 32:
        if (type == Type::U8) {
            return Inst<U32>(Opcode::ConvertU32U8, input);
        }
        if (type == Type::U16) {
            return Inst<U32>(Opcode::ConvertU32U16, input);
        }
        [[fallthrough]];
    case 64:
        if (type == Type::U32) {
            return Inst<U64>(Opcode::ConvertU64U32, input);
        }
        break;
    default:
        break;
    }
    UNREACHABLE_MSG("Conversion from {} to {} bits", type, result_bits);
}

U8U16U32U64 IREmitter::SConvert(size_t result_bits, const U8U16U32U64& input) {
    if (result_bits == 32 && input.Type() == Type::U8) {
        return Inst<U32>(Opcode::ConvertS32S8, input);
    }
    if (result_bits == 32 && input.Type() == Type::U16) {
        return Inst<U32>(Opcode::ConvertS32S16, input);
    }
    UNREACHABLE_MSG("Signed Conversion from {} to {} bits", input.Type(), result_bits);
}

F16F32F64 IREmitter::FPConvert(size_t result_bits, const F16F32F64& input) {
    const Type type = input.Type();
    switch (result_bits) {
    case 16:
        if (type == Type::F32) {
            return Inst<F16>(Opcode::ConvertF16F32, input);
        }
        [[fallthrough]];
    case 32:
        if (type == Type::F16) {
            return Inst<F32>(Opcode::ConvertF32F16, input);
        }
        if (type == Type::F64) {
            return Inst<F32>(Opcode::ConvertF32F64, input);
        }
        [[fallthrough]];
    case 64:
        if (type == Type::F32) {
            return Inst<F64>(Opcode::ConvertF64F32, input);
        }
        break;
    default:
        break;
    }
    UNREACHABLE_MSG("Conversion from {} to {} bits", type, result_bits);
}

// Images.

#define BB_IMAGE_ATOMIC(name, op)                                                                 \
    Value IREmitter::ImageAtomic##name(const Value& resource, const Value& coord,                 \
                                       const Value& val, TextureInstInfo layout) {                \
        return Inst(Opcode::ImageAtomic##op, Flags{layout}, resource, coord, val);                \
    }
BB_IMAGE_ATOMIC(IAdd, IAdd32)
BB_IMAGE_ATOMIC(SMin, SMin32)
BB_IMAGE_ATOMIC(UMin, UMin32)
BB_IMAGE_ATOMIC(SMax, SMax32)
BB_IMAGE_ATOMIC(UMax, UMax32)
BB_IMAGE_ATOMIC(FMax, FMax32)
BB_IMAGE_ATOMIC(FMin, FMin32)
BB_IMAGE_ATOMIC(Inc, Inc32)
BB_IMAGE_ATOMIC(Dec, Dec32)
BB_IMAGE_ATOMIC(And, And32)
BB_IMAGE_ATOMIC(Or, Or32)
BB_IMAGE_ATOMIC(Xor, Xor32)
BB_IMAGE_ATOMIC(Exchange, Exchange32)
#undef BB_IMAGE_ATOMIC

Value IREmitter::ImageAtomicIMin(const Value& resource, const Value& coord, const Value& val,
                                 bool signed_op, TextureInstInfo layout) {
    return signed_op ? ImageAtomicSMin(resource, coord, val, layout)
                     : ImageAtomicUMin(resource, coord, val, layout);
}
Value IREmitter::ImageAtomicIMax(const Value& resource, const Value& coord, const Value& val,
                                 bool signed_op, TextureInstInfo layout) {
    return signed_op ? ImageAtomicSMax(resource, coord, val, layout)
                     : ImageAtomicUMax(resource, coord, val, layout);
}
Value IREmitter::ImageAtomicCmpSwap(const Value& resource, const Value& coord, const Value& val,
                                    const Value& compare, TextureInstInfo layout) {
    return Inst(Opcode::ImageAtomicCmpSwap32, Flags{layout}, resource, coord, val, compare);
}

BB_EMIT_RET(Value, ImageHandle, (const Value& tsharp_low, const Value& tsharp_high),
            Opcode::ImageHandle, tsharp_low, tsharp_high)

BB_EMIT_RET(Value, ImageSampleRaw,
            (const Value& resource, const Value& sampler, const Value& addr1,
             const Value& addr2, const Value& addr3, const Value& addr4,
             TextureInstInfo layout),
            Opcode::ImageSampleRaw, Flags{layout}, resource, sampler, addr1, addr2, addr3, addr4)
BB_EMIT_RET(Value, ImageSampleImplicitLod,
            (const Value& resource, const Value& coord, const F32& bias, const Value& disp,
             TextureInstInfo layout),
            Opcode::ImageSampleImplicitLod, Flags{layout}, resource, coord, bias, disp)
BB_EMIT_RET(Value, ImageSampleExplicitLod,
            (const Value& resource, const Value& coord, const F32& level, const Value& disp,
             TextureInstInfo layout),
            Opcode::ImageSampleExplicitLod, Flags{layout}, resource, coord, level, disp)
BB_EMIT_RET(Value, ImageSampleDrefImplicitLod,
            (const Value& resource, const Value& coord, const F32& depth_ref,
             const F32& lod_bias, const Value& disp, TextureInstInfo layout),
            Opcode::ImageSampleDrefImplicitLod, Flags{layout}, resource, coord, depth_ref, lod_bias,
            disp)
BB_EMIT_RET(Value, ImageSampleDrefExplicitLod,
            (const Value& resource, const Value& coord, const F32& depth_ref, const F32& level,
             const Value& disp, TextureInstInfo layout),
            Opcode::ImageSampleDrefExplicitLod, Flags{layout}, resource, coord, depth_ref, level,
            disp)
BB_EMIT_RET(Value, ImageGather,
            (const Value& resource, const Value& coord, const Value& disp,
             TextureInstInfo layout),
            Opcode::ImageGather, Flags{layout}, resource, coord, disp)
BB_EMIT_RET(Value, ImageGatherDref,
            (const Value& resource, const Value& coord, const Value& disp, const F32& depth_ref,
             TextureInstInfo layout),
            Opcode::ImageGatherDref, Flags{layout}, resource, coord, disp, depth_ref)
BB_EMIT_RET(Value, ImageQueryDimension,
            (const Value& resource, const U32& level, const U1& skip_mips_levels,
             TextureInstInfo layout),
            Opcode::ImageQueryDimensions, Flags{layout}, resource, level, skip_mips_levels)
BB_EMIT_RET(Value, ImageQueryLod, (const Value& resource, const Value& coord, TextureInstInfo layout),
            Opcode::ImageQueryLod, Flags{layout}, resource, coord)
BB_EMIT_RET(Value, ImageGradient,
            (const Value& resource, const Value& coord, const Value& dx, const Value& dy,
             const Value& disp, const F32& clamp, TextureInstInfo layout),
            Opcode::ImageGradient, Flags{layout}, resource, coord, dx, dy, disp, clamp)
BB_EMIT_RET(Value, ImageRead,
            (const Value& resource, const Value& coord, const U32& level,
             const U32& multisampling, TextureInstInfo layout),
            Opcode::ImageRead, Flags{layout}, resource, coord, level, multisampling)
BB_EMIT_VOID(ImageWrite,
             (const Value& resource, const Value& coord, const U32& level,
              const U32& multisampling, const Value& color, TextureInstInfo layout),
             Opcode::ImageWrite, Flags{layout}, resource, coord, level, multisampling, color)
BB_EMIT_RET(F32, CubeFaceIndex, (const Value& cube_coords), Opcode::CubeFaceIndex, cube_coords)

} // namespace Shader::IR
