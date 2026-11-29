// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <array>
#include <cstddef>
#include <cstdio>
#include <string>

#include "common/types.h"
#include "shader/v2/ir/type.h"

namespace GcnV2::Ir {

inline constexpr u16 kInvalidVar = 0xFFFFu;
inline constexpr u32 kMaxRegBanks = 8;

/// Flat description of one contiguous register bank in a target architecture.
struct RegBankDesc {
    u8 id = 0;
    const char* name_prefix = "";
    u16 count = 0;
    u16 base_var = 0;
    Type value_type = Type::B32;
    bool is_uniform = true;
};

/// Platform-neutral register file layout for SSA IR construction and passes.
/// Designed as a flat value struct so hot-path lookups avoid virtual dispatch.
struct RegisterModel {
    u32 native_wave_size = 64; ///< 32 or 64
    std::array<RegBankDesc, kMaxRegBanks> banks{};
    u8 bank_count = 0;
    u16 exec_var = kInvalidVar;
    u16 cond_var = kInvalidVar;
    u16 carry_var = kInvalidVar;
    u16 aux_var = kInvalidVar;
    u16 total_vars = 0;

    [[nodiscard]] constexpr u32 VarCount() const noexcept {
        return total_vars;
    }

    [[nodiscard]] constexpr const RegBankDesc* FindBank(u16 var) const noexcept {
        for (u8 i = 0; i < bank_count && i < kMaxRegBanks; ++i) {
            const RegBankDesc& b = banks[i];
            if (var >= b.base_var && u32(var - b.base_var) < b.count) {
                return &b;
            }
        }
        return nullptr;
    }

    [[nodiscard]] constexpr Type VarType(u16 var) const noexcept {
        const RegBankDesc* b = FindBank(var);
        return b != nullptr ? b->value_type : Type::Undefined;
    }

    [[nodiscard]] constexpr bool IsUniformVar(u16 var) const noexcept {
        const RegBankDesc* b = FindBank(var);
        return b != nullptr ? b->is_uniform : true;
    }

    [[nodiscard]] constexpr u64 InitialExecMask() const noexcept {
        return native_wave_size <= 32 ? u64{0xFFFFFFFFu} : ~u64{0};
    }

    [[nodiscard]] constexpr bool IsExecVar(u16 var) const noexcept {
        return exec_var != kInvalidVar && var == exec_var;
    }

    [[nodiscard]] constexpr bool IsCondVar(u16 var) const noexcept {
        return cond_var != kInvalidVar && var == cond_var;
    }

    [[nodiscard]] constexpr bool IsCarryVar(u16 var) const noexcept {
        return carry_var != kInvalidVar && var == carry_var;
    }

    [[nodiscard]] constexpr bool IsAuxVar(u16 var) const noexcept {
        return aux_var != kInvalidVar && var == aux_var;
    }

    [[nodiscard]] constexpr bool IsControlVar(u16 var) const noexcept {
        return IsExecVar(var) || IsCondVar(var) || IsCarryVar(var);
    }

    [[nodiscard]] constexpr bool IsUniformReg(u16 var, u16& index) const noexcept {
        const RegBankDesc* b = FindBank(var);
        if (b != nullptr && b->is_uniform && b->count > 1) {
            index = u16(var - b->base_var);
            return true;
        }
        return false;
    }

    [[nodiscard]] constexpr bool IsLaneReg(u16 var, u16& index) const noexcept {
        const RegBankDesc* b = FindBank(var);
        if (b != nullptr && !b->is_uniform && b->count > 1) {
            index = u16(var - b->base_var);
            return true;
        }
        return false;
    }

    const char* VarName(u16 var, char* buf, size_t n) const noexcept {
        if (buf == nullptr || n == 0) {
            return "";
        }
        const RegBankDesc* b = FindBank(var);
        if (b == nullptr) {
            std::snprintf(buf, n, "?");
            return buf;
        }
        const char* prefix = b->name_prefix != nullptr ? b->name_prefix : "?";
        if (b->count == 1) {
            std::snprintf(buf, n, "%s", prefix);
        } else {
            std::snprintf(buf, n, "%s%u", prefix, unsigned(var - b->base_var));
        }
        return buf;
    }

    [[nodiscard]] std::string VarNameString(u16 var) const {
        char buf[32];
        return std::string{VarName(var, buf, sizeof(buf))};
    }
};

} // namespace GcnV2::Ir
