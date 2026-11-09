// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport shader translator IR: per-patch tessellation values: the tessellation factors, then 120
// generic components (30 vec4s).
#pragma once

#include <fmt/format.h>
#include <cstddef>
#include <string>

#include "common/types.h"

namespace Shader::IR {

enum class Patch : u64 {
    TessellationLodLeft = 0x0,
    TessellationLodTop = 0x1,
    TessellationLodRight = 0x2,
    TessellationLodBottom = 0x3,
    TessellationLodInteriorU = 0x4,
    TessellationLodInteriorV = 0x5,
    Component0 = 0x6,
    Component119 = 0x7D,
};
static_assert(static_cast<u64>(Patch::Component119) == 125);

constexpr bool IsGeneric(Patch bine_patch) noexcept {
    return bine_patch >= Patch::Component0 && bine_patch <= Patch::Component119;
}
constexpr Patch PatchFactor(u32 bine_index) {
    return static_cast<Patch>(bine_index);
}
constexpr Patch PatchGeneric(u32 bine_index) {
    return static_cast<Patch>(static_cast<u32>(Patch::Component0) + bine_index);
}
/// The vec4 of a generic component, and its element.
constexpr u32 GenericPatchIndex(Patch bine_patch) {
    return (static_cast<u32>(bine_patch) - static_cast<u32>(Patch::Component0)) / 4;
}
constexpr u32 GenericPatchElement(Patch bine_patch) {
    return (static_cast<u32>(bine_patch) - static_cast<u32>(Patch::Component0)) % 4;
}

[[nodiscard]] std::string NameOf(Patch bine_patch);

} // namespace Shader::IR

template <>
struct fmt::formatter<Shader::IR::Patch> : fmt::formatter<std::string> {
    auto format(Shader::IR::Patch bine_patch, format_context& bine_ctx) const {
        return fmt::formatter<std::string>::format(Shader::IR::NameOf(bine_patch), bine_ctx);
    }
};
