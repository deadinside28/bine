// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bbport translator v2: platform-neutral control-flow and exec-analysis instruction summary.
#pragma once

#include <array>
#include <cstddef>

#include "common/types.h"

namespace GcnV2::Cfg {

inline constexpr u32 NoBlock = 0xFFFFFFFFu;

/// Why a block ends.
enum class BranchCond : u8 {
    None,
    CondZero,
    CondNonZero,
    CarryZero,
    CarryNonZero,
    ExecZero,
    ExecNonZero,
    LaneTrue,  ///< lifted per-lane branch: taken (succ[0]) when lane predicate is true
    LaneFalse, ///< lifted per-lane branch: taken (succ[0]) when lane predicate is false
    Indirect,  ///< indirect jump/call without a statically known target
    End,       ///< explicit program end (or the end of the code)

    // Aliases preserved for IR / Plan / SPIR-V backends:
    Scc0 = CondZero,
    Scc1 = CondNonZero,
    Vccz = CarryZero,
    Vccnz = CarryNonZero,
    Execz = ExecZero,
    Execnz = ExecNonZero,
};

enum class FlowKind : u8 {
    Normal,
    Branch,          ///< unconditional direct branch (`branch_target` is byte offset)
    CondBranch,      ///< conditional direct branch (`branch_cond` + `branch_target`)
    IndirectJump,    ///< indirect jump (`branch_target` == NoBlock when unresolved)
    IndirectCall,    ///< call that returns to the next instruction
    GetPc,           ///< PC materialization counted in FlowCounts
    EndProgram,      ///< terminates program execution
    UnsupportedFork, ///< fork/join control flow rejected by the CFG builder
};

enum class ExecOpKind : u8 {
    None,
    CompareWrite, ///< vector compare-and-mask writing active execution mask
    SaveAndMask,  ///< save execution mask to uniform dst and mask with src
    SaveOther,    ///< any other save-and-modify execution mask form
    AndMask,      ///< exec = exec & mask
    AndNotMask,   ///< exec = save & ~exec or exec & ~mask
    OrRestore,    ///< exec = exec | src
    MovRestore,   ///< exec = src
    XorFlip,      ///< exec = exec ^ src
    OtherWrite,   ///< any other instruction writing exec
};

enum class FlowOpKind : u8 {
    None,
    UniformReg,
    VectorReg,
    Exec,
    Carry,
    Cond,
    Aux,
    AllOnes,
    Other,
};

struct FlowOperand {
    FlowOpKind kind = FlowOpKind::None;
    u16 reg = 0; ///< base register index for UniformReg / VectorReg
    bool is_pair = false;
};

/// 256-bit uniform scalar liveness bitset (uniform registers + carry/cond/aux flags).
struct ScalarRegMask {
    static constexpr u32 kMaxUniformRegs = 252;
    static constexpr u32 kCarryBit = 252;
    static constexpr u32 kCondBit = 253;
    static constexpr u32 kAuxBit = 254;
    static constexpr u32 kNumBits = 255;
    static constexpr size_t kWords = 4;

    std::array<u64, kWords> words{};

    void Set(u32 bit) {
        if (bit < kNumBits) {
            words[bit >> 6] |= u64{1} << (bit & 63u);
        }
    }

    [[nodiscard]] bool Test(u32 bit) const {
        return bit < kNumBits && ((words[bit >> 6] >> (bit & 63u)) & 1u) != 0;
    }

    void Clear(u32 bit) {
        if (bit < kNumBits) {
            words[bit >> 6] &= ~(u64{1} << (bit & 63u));
        }
    }

    void Or(const ScalarRegMask& other) {
        for (size_t w = 0; w < kWords; ++w) {
            words[w] |= other.words[w];
        }
    }

    [[nodiscard]] bool Overlaps(const ScalarRegMask& other) const {
        u64 any = 0;
        for (size_t w = 0; w < kWords; ++w) {
            any |= words[w] & other.words[w];
        }
        return any != 0;
    }

    [[nodiscard]] bool Any() const {
        u64 any = 0;
        for (size_t w = 0; w < kWords; ++w) {
            any |= words[w];
        }
        return any != 0;
    }
};

/// Platform-neutral per-instruction summary consumed by Cfg::Build, AnalyzeExec, and
/// LiftStructuredExec.
struct FlowInst {
    static constexpr u16 kInvalidReg = 0xFFFFu;

    u32 length = 4;                  ///< instruction byte length (0 fails CFG build)
    u32 branch_target = NoBlock;     ///< byte address target for Branch/CondBranch/IndirectJump
    FlowKind kind = FlowKind::Normal;
    BranchCond branch_cond = BranchCond::None;
    ExecOpKind exec_op = ExecOpKind::None;

    FlowOperand dst{};
    std::array<FlowOperand, 4> srcs{};
    u8 src_count = 0;

    ScalarRegMask scalar_defs{};
    ScalarRegMask scalar_uses{};

    std::array<u16, 2> vec_dsts{kInvalidReg, kInvalidReg};
    std::array<u16, 4> vec_srcs{kInvalidReg, kInvalidReg, kInvalidReg, kInvalidReg};

    bool reads_raw_exec = false;
    bool is_uniform_mov = false;          ///< copies source (e.g. EXEC) into a uniform register pair
    bool is_nop_or_wait = false;          ///< scheduling/barrier wait/nop ignorable in patterns
    bool is_forbidden_cross_lane = false; ///< cross-lane or carry-out op unsafe to lift
    bool is_wqm = false;                  ///< whole-quad-mode op
    bool is_implicit_lod_sample = false;  ///< derivative-sensitive texture op
    bool writes_non_vector = false;       ///< writes uniform/control state instead of pure vector
    bool is_export = false;
    bool is_fragment_export = false;
    bool is_null_export = false;
    bool is_memory_or_resource = false;
    bool reads_active_mask_count = false; ///< reads active-lane bit count / first-set bit
};

} // namespace GcnV2::Cfg