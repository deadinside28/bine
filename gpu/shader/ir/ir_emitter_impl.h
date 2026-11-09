// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Internal helpers shared by the IREmitter definition files (not a public header).
#pragma once

#include <source_location>

#include "common/assert.h"
#include "shader/ir/ir_emitter.h"

namespace Shader::IR::Detail {

[[noreturn]] inline void ThrowInvalidType(
    Type type, std::source_location at = std::source_location::current()) {
    UNREACHABLE_MSG("Invalid type = {}, functionName = {}, line = {}", u32(type),
                    at.function_name(), at.line());
}

template <typename... Values>
inline void ExpectSameTypes(const Value& first, const Values&... rest) {
    if (((first.Type() != rest.Type()) || ...)) {
        UNREACHABLE_MSG("Mismatching types {}{}", first.Type(),
                        ((", " + NameOf(rest.Type())) + ...));
    }
}

inline bool Is32(Type type) {
    return type == Type::U32 || type == Type::F32;
}
inline bool Is64(Type type) {
    return type == Type::U64 || type == Type::F64;
}

} // namespace Shader::IR::Detail

namespace Shader::IR {

template <typename T32, typename T64, typename... Args>
Value IREmitter::By32Or64(Type type, Opcode op32, Opcode op64, const Args&... args) {
    if (Detail::Is32(type)) {
        return Inst<T32>(op32, args...);
    }
    if (Detail::Is64(type)) {
        return Inst<T64>(op64, args...);
    }
    Detail::ThrowInvalidType(type);
}

} // namespace Shader::IR
