// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bbport translator v2, step 3: a CPU interpreter of the SSA IR for ALU semantics tests. It
// evaluates one basic block over 64 lanes, with per-lane VGPRs and uniform SGPR/VCC/EXEC/SCC/M0;
// wave ops (Ballot, ReadLane, ReadFirstLane, WriteLane, Mbcnt) follow the GCN lane model.
#pragma once

#include <array>
#include <string>
#include <vector>

#include "shader/v2/ir/program.h"

namespace GcnV2::Ir {

inline constexpr u32 WaveLanes = 64;

struct LaneValue {
    std::array<u64, WaveLanes> lanes{};
};

struct MachineState {
    u32 wave_lanes = WaveLanes;
    std::vector<LaneValue> regs;
    u64 exec = ~u64{0};

    explicit MachineState(u32 var_count = 512, u64 initial_exec = ~u64{0})
        : regs(var_count), exec{initial_exec} {}

    void SetUniform(u16 var, u64 value) noexcept {
        if (var < regs.size()) {
            regs[var].lanes.fill(value);
        }
    }
    void SetLane(u16 var, u32 lane, u64 value) noexcept {
        if (var < regs.size() && lane < WaveLanes) {
            regs[var].lanes[lane] = value;
        }
    }
    [[nodiscard]] u64 GetLane(u16 var, u32 lane) const noexcept {
        return (var < regs.size() && lane < WaveLanes) ? regs[var].lanes[lane] : 0;
    }
};

class Interpreter {
public:
    explicit Interpreter(const Program& program) : program{program} {}

    /// Evaluates `ir_block` and writes the final register values back into `state`.
    /// Memory/export opaque nodes read as zero; Phis are not executable (the step-3 tests use
    /// straight-line blocks, SSA phis are checked structurally).
    [[nodiscard]] bool RunBlock(u32 ir_block, MachineState& state, std::string* error = nullptr);

    [[nodiscard]] const LaneValue& Value(u32 value) const {
        return values[value];
    }

private:
    const Program& program;
    std::vector<LaneValue> values;
};

} // namespace GcnV2::Ir
