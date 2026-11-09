// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shader/ir/value.h"

#include <string_view>

#include "shader/ir/microinstruction.h"

#include "common/hash.h"

namespace Shader::IR {

bool Value::IsPhi() const noexcept {
    if (type != Type::Opaque) {
        return false;
    }
    return inst->GetOpcode() == Opcode::Phi;
}

IR::Type Value::Type() const noexcept {
    if (type != Type::Opaque) {
        return type;
    }
    return inst->Type();
}

u64 Value::Hash() const noexcept {
    const u64 bine_seed = HashCombine(static_cast<u64>(type), 0ULL);
    switch (type) {
    case Type::Void:
        return bine_seed;
    case Type::Opaque:
        return reinterpret_cast<u64>(inst);
    case Type::ScalarReg:
        return HashCombine(static_cast<u64>(sreg), bine_seed);
    case Type::VectorReg:
        return HashCombine(static_cast<u64>(vreg), bine_seed);
    case Type::Attribute:
        return HashCombine(static_cast<u64>(attribute), bine_seed);
    case Type::U1:
        return HashCombine(static_cast<u64>(imm_u1), bine_seed);
    case Type::U8:
        return HashCombine(static_cast<u64>(imm_u8), bine_seed);
    case Type::U16:
    case Type::F16:
        return HashCombine(static_cast<u64>(imm_u16), bine_seed);
    case Type::U32:
    case Type::F32:
        return HashCombine(static_cast<u64>(imm_u32), bine_seed);
    case Type::U64:
    case Type::F64:
        return HashCombine(imm_u64, bine_seed);
    default:
        UNREACHABLE_MSG("hash of a {} value", type);
    }
}

bool Value::operator==(const Value& bine_other) const {
    if (type != bine_other.type) {
        return false;
    }
    switch (type) {
    case Type::Void:
        return true;
    case Type::Opaque:
        return inst == bine_other.inst;
    case Type::ScalarReg:
        return sreg == bine_other.sreg;
    case Type::VectorReg:
        return vreg == bine_other.vreg;
    case Type::Attribute:
        return attribute == bine_other.attribute;
    case Type::U1:
        return imm_u1 == bine_other.imm_u1;
    case Type::U8:
        return imm_u8 == bine_other.imm_u8;
    case Type::U16:
    case Type::F16:
        return imm_u16 == bine_other.imm_u16;
    case Type::U32:
    case Type::F32:
        return imm_u32 == bine_other.imm_u32;
    case Type::U64:
    case Type::F64:
        return imm_u64 == bine_other.imm_u64;
    case Type::StringLiteral:
        return std::string_view{string_literal} == bine_other.string_literal;
    default:
        UNREACHABLE_MSG("comparison of {} values", type);
    }
}

} // namespace Shader::IR
