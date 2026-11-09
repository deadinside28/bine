// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport shader translator IR: an operand: an instruction's result, a register, an attribute or
// patch value, or an immediate. TypedValue restricts the types a function accepts.
#pragma once

#include <functional>
#include <type_traits>

#include "common/assert.h"
#include "shader/ir/attribute.h"
#include "shader/ir/patch.h"
#include "shader/ir/reg.h"
#include "shader/ir/type.h"

namespace Shader::IR {

class Block;
class Inst;

class Value {
public:
    Value() noexcept = default;
    explicit Value(IR::Inst* bine_value) noexcept : type{Type::Opaque}, inst{bine_value} {}
    explicit Value(IR::ScalarReg bine_reg) noexcept : type{Type::ScalarReg}, sreg{bine_reg} {}
    explicit Value(IR::VectorReg bine_reg) noexcept : type{Type::VectorReg}, vreg{bine_reg} {}
    explicit Value(IR::VirtualReg bine_reg) noexcept : type{Type::VirtualReg}, reg{bine_reg} {}
    explicit Value(IR::Attribute bine_value) noexcept : type{Type::Attribute}, attribute{bine_value} {}
    explicit Value(IR::Patch bine_value) noexcept : type{Type::Patch}, patch{bine_value} {}
    explicit Value(bool bine_value) noexcept : type{Type::U1}, imm_u1{bine_value} {}
    explicit Value(u8 bine_value) noexcept : type{Type::U8}, imm_u8{bine_value} {}
    explicit Value(u16 bine_value) noexcept : type{Type::U16}, imm_u16{bine_value} {}
    explicit Value(u32 bine_value) noexcept : type{Type::U32}, imm_u32{bine_value} {}
    explicit Value(f32 bine_value) noexcept : type{Type::F32}, imm_f32{bine_value} {}
    explicit Value(u64 bine_value) noexcept : type{Type::U64}, imm_u64{bine_value} {}
    explicit Value(f64 bine_value) noexcept : type{Type::F64}, imm_f64{bine_value} {}
    explicit Value(const char* bine_value) noexcept : type{Type::StringLiteral}, string_literal{bine_value} {}

    /// Whether this is the result of a phi.
    bool IsPhi() const noexcept;
    /// The type; of an instruction's result, the instruction's.
    IR::Type Type() const noexcept;
    u64 Hash() const noexcept;

    bool IsEmpty() const noexcept {
        return type == Type::Void;
    }
    /// Anything but an instruction's result.
    bool IsImmediate() const noexcept {
        return type != Type::Opaque;
    }

    IR::Inst* Inst() const {
        DEBUG_ASSERT(type == Type::Opaque);
        return inst;
    }
    IR::Inst* TryInst() const {
        return type == Type::Opaque ? inst : nullptr;
    }
    IR::ScalarReg ScalarReg() const {
        DEBUG_ASSERT(type == Type::ScalarReg);
        return sreg;
    }
    IR::VectorReg VectorReg() const {
        DEBUG_ASSERT(type == Type::VectorReg);
        return vreg;
    }
    IR::VirtualReg VirtualReg() const {
        DEBUG_ASSERT(type == Type::VirtualReg);
        return reg;
    }
    IR::Attribute Attribute() const {
        DEBUG_ASSERT(type == Type::Attribute);
        return attribute;
    }
    IR::Patch Patch() const {
        DEBUG_ASSERT(type == Type::Patch);
        return patch;
    }
    bool U1() const {
        DEBUG_ASSERT(type == Type::U1);
        return imm_u1;
    }
    u8 U8() const {
        DEBUG_ASSERT(type == Type::U8);
        return imm_u8;
    }
    u16 U16() const {
        DEBUG_ASSERT(type == Type::U16);
        return imm_u16;
    }
    u32 U32() const {
        DEBUG_ASSERT(type == Type::U32);
        return imm_u32;
    }
    f32 F32() const {
        DEBUG_ASSERT(type == Type::F32);
        return imm_f32;
    }
    u64 U64() const {
        DEBUG_ASSERT(type == Type::U64);
        return imm_u64;
    }
    f64 F64() const {
        DEBUG_ASSERT(type == Type::F64);
        return imm_f64;
    }
    const char* StringLiteral() const {
        DEBUG_ASSERT(type == Type::StringLiteral);
        return string_literal;
    }

    [[nodiscard]] bool operator==(const Value& bine_other) const;
    [[nodiscard]] bool operator!=(const Value& bine_other) const {
        return !(*this == bine_other);
    }

private:
    IR::Type type{};
    union {
        const char* string_literal;
        f64 imm_f64;
        f32 imm_f32;
        u64 imm_u64;
        u32 imm_u32;
        bool imm_u1;
        u16 imm_u16;
        u8 imm_u8;
        IR::Patch patch;
        IR::Attribute attribute;
        IR::VirtualReg reg;
        IR::VectorReg vreg;
        IR::ScalarReg sreg;
        IR::Inst* inst{};
    };
};
static_assert(static_cast<u32>(IR::Type::Void) == 0, "zeroed values are empty");
static_assert(std::is_trivially_copyable_v<Value>);

/// A value of one of the types in `type_` (checked when converting from a plain Value).
template <IR::Type accepted>
class TypedValue : public Value {
public:
    TypedValue() = default;

    template <IR::Type other>
        requires((other & accepted) != IR::Type::Void)
    TypedValue(const TypedValue<other>& bine_value) : Value(bine_value) {}

    explicit TypedValue(const Value& bine_value) : Value(bine_value) {
        ASSERT_MSG((bine_value.Type() & accepted) != IR::Type::Void, "Incompatible types {} and {}", accepted,
                   bine_value.Type());
    }

    explicit TypedValue(IR::Inst* bine_inst) : TypedValue(Value(bine_inst)) {}
};

template <IR::Type mask>
using MaskedValue = TypedValue<mask>;

using F64 = MaskedValue<Type::F64>;
using U64 = MaskedValue<Type::U64>;
using F32 = MaskedValue<Type::F32>;
using U32 = MaskedValue<Type::U32>;
using F16 = MaskedValue<Type::F16>;
using U16 = MaskedValue<Type::U16>;
using U8 = MaskedValue<Type::U8>;
using U1 = MaskedValue<Type::U1>;
using UAny = MaskedValue<Type::U8 | Type::U16 | Type::U32 | Type::U64>;
using F16F32F64 = MaskedValue<Type::F16 | Type::F32 | Type::F64>;
using F32F64 = MaskedValue<Type::F32 | Type::F64>;
using U8U16U32U64 = MaskedValue<Type::U8 | Type::U16 | Type::U32 | Type::U64>;
using U16U32U64 = MaskedValue<Type::U16 | Type::U32 | Type::U64>;
using U32U64 = MaskedValue<Type::U32 | Type::U64>;
using U32F32 = MaskedValue<Type::U32 | Type::F32>;
using U64F64 = MaskedValue<Type::U64 | Type::F64>;
static_assert(alignof(Value) <= 16, "Value alignment");

} // namespace Shader::IR

namespace std {

template <>
struct hash<Shader::IR::Value> {
    size_t operator()(const Shader::IR::Value& bine_v) const {
        return bine_v.Hash();
    }
};

} // namespace std
