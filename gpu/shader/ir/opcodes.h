// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport shader translator IR: operations with their result and argument types (opcodes.inc).
#pragma once

#include <array>
#include <string_view>

#include <fmt/format.h>
#include <magic_enum/magic_enum.hpp>

#include "common/types.h"
#include "shader/ir/type.h"

namespace Shader::IR {

enum class Opcode {
#define OPCODE(name, ...) name,
#include "shader/ir/opcodes.inc"
#undef OPCODE
};

constexpr size_t MaxArgs = 6;

namespace Detail {

struct OpcodeMeta {
    std::string_view name;
    Type type;
    std::array<Type, MaxArgs> args;
    u8 num_args;
};

/// A row of the table: the arguments are the types given.
template <typename... Args>
constexpr OpcodeMeta Meta(std::string_view bine_name, Type bine_type, Args... bine_argTypes) {
    static_assert(sizeof...(Args) <= MaxArgs);
    return OpcodeMeta{bine_name, bine_type, {bine_argTypes...}, u8(sizeof...(Args))};
}

constexpr auto MakeTable() {
    using enum Type;
    return std::array{
#define OPCODE(name, type, ...) Meta(#name, type __VA_OPT__(, ) __VA_ARGS__),
#include "shader/ir/opcodes.inc"
#undef OPCODE
    };
}

inline constexpr auto Table = MakeTable();

} // namespace Detail

/// The type of an operation's result.
[[nodiscard]] constexpr Type TypeOf(Opcode bine_op) noexcept {
    return Detail::Table[static_cast<size_t>(bine_op)].type;
}

/// The number of arguments (phis have any number: see Inst::NumArgs).
[[nodiscard]] constexpr size_t NumArgsOf(Opcode bine_op) noexcept {
    return Detail::Table[static_cast<size_t>(bine_op)].num_args;
}

/// The type an argument must have.
[[nodiscard]] constexpr Type ArgTypeOf(Opcode bine_op, size_t bine_argIndex) noexcept {
    return Detail::Table[static_cast<size_t>(bine_op)].args[bine_argIndex];
}

[[nodiscard]] constexpr std::string_view NameOf(Opcode bine_op) noexcept {
    return Detail::Table[static_cast<size_t>(bine_op)].name;
}

} // namespace Shader::IR

template <>
struct fmt::formatter<Shader::IR::Opcode> : fmt::formatter<std::string_view> {
    auto format(Shader::IR::Opcode bine_op, format_context& bine_ctx) const {
        return fmt::formatter<std::string_view>::format(Shader::IR::NameOf(bine_op), bine_ctx);
    }
};

template <>
struct magic_enum::customize::enum_range<Shader::IR::Opcode> {
    static constexpr int min = 0;
    static constexpr int max = static_cast<int>(Shader::IR::Detail::Table.size()) - 1;
};
