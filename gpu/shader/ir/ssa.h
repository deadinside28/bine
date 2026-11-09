// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport shader translator IR: what an instruction's result stands for (a GCN register, a goto
// variable of the structurizer, a virtual register), and the per-block values of the registers
// during SSA construction.
#pragma once

#include <array>
#include <cstring>

#include "common/assert.h"
#include "shader/ir/reg.h"
#include "shader/ir/value.h"

namespace Shader::IR {

/// Register kinds; the intrusive ones (below IntrusiveEnd) have a slot each in SsaState.
enum class RegType {
    ScalarReg = 0,
    VectorReg = NumScalarRegs,
    Scc = VectorReg + NumVectorRegs,
    Exec = Scc + 1,
    VccLo = Exec + 1,
    VccHi = VccLo + 1,
    M0 = VccHi + 1,
    IntrusiveEnd = M0 + 1,
    GotoVariable = IntrusiveEnd + 1,
    VirtualReg = GotoVariable + 1,
    None = VirtualReg + 1,
};

struct SsaState {
    static constexpr size_t NumValues = size_t(RegType::IntrusiveEnd);
    std::array<Value, NumValues> values;

    void Reset() {
        std::memset(this, 0, sizeof(*this));
    }
};

struct RegTag {
    RegType type{RegType::None};
    union {
        IR::VirtualReg reg;
        IR::VectorReg vreg;
        IR::ScalarReg sreg;
        u32 index{};
    };

    RegTag() = default;
    RegTag(IR::ScalarReg bine_reg) : type{RegType::ScalarReg}, sreg{bine_reg} {}
    RegTag(IR::VectorReg bine_reg) : type{RegType::VectorReg}, vreg{bine_reg} {}
    RegTag(IR::VirtualReg bine_reg) : type{RegType::VirtualReg}, reg{bine_reg} {}
    RegTag(RegType bine_type, u32 bine_index = 0) : type{bine_type}, index{bine_index} {}

    bool IsIntrusive() const {
        return static_cast<u32>(type) < static_cast<u32>(RegType::IntrusiveEnd);
    }
    /// The slot in SsaState.
    u32 Index() const {
        DEBUG_ASSERT(IsIntrusive());
        return index + static_cast<u32>(type);
    }
    bool operator==(const RegTag& bine_other) const {
        return bine_other.type == type && bine_other.index == index;
    }
    explicit operator bool() const {
        return RegType::None != type;
    }
};

inline constexpr RegTag EMPTY_REG_TAG{};

} // namespace Shader::IR
