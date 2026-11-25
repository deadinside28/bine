// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2: lift canonical divergent GCN EXEC patterns (if, if/else, early demote)
// into structured per-lane SPIR-V control flow.
#pragma once

#include <span>
#include <vector>

#include "common/types.h"
#include "shader/v2/cfg/cfg.h"
#include "shader/v2/cfg/dominators.h"
#include "shader/v2/cfg/loops.h"
#include "shader/v2/cfg/structure.h"
#include "shader/v2/decode/isa.h"

namespace GcnV2::Cfg {

struct ExecLiftStats {
    u32 if_candidates = 0;
    u32 if_lifted = 0;
    u32 if_else_lifted = 0;
    u32 demote_lifted = 0;
    u32 rejected_cross_lane = 0;
    u32 rejected_live_out_sgpr = 0;
    u32 rejected_wqm_sample = 0;
    u32 rejected_exec_read = 0;
    u32 rejected_exec_unbalanced = 0;
    u32 rejected_shape = 0;
};

struct ExecLiftInfo {
    /// Machine instruction indices eliminated by structured EXEC lifting (SAVEEXEC, XOR/OR/MOV exec).
    std::vector<u8> skip_inst;
    /// Machine instruction indices of V_CMPX / S_AND*_B64 exec lifted to Op::Demote.
    std::vector<u8> demote_inst;
    /// Per-CFG block: machine instruction index of the SAVEEXEC supplying the per-lane condition
    /// for a lifted BranchCond::LaneTrue/LaneFalse branch (NoBlock if not lifted).
    std::vector<u32> block_branch_inst;
};

/// Recognizes canonical divergent if, if/else, and early-kill patterns on `tree` and `cfg`,
/// verifies safety (no cross-lane ops, no live-out SGPRs, no S_WQM + implicit-LOD sample,
/// balanced EXEC, no raw EXEC reads), and records the lifted instructions in `out`.
void LiftStructuredExec(std::span<const Inst> insts, Program& cfg, Dominators& dominators,
                        const LoopInfo& loops, Tree& tree, ExecLiftInfo& out,
                        ExecLiftStats* stats = nullptr);

} // namespace GcnV2::Cfg
