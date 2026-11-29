// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bbport translator v2: lift canonical divergent mask patterns (if, if/else, early demote, loops)
// into structured per-lane control flow over neutral FlowInst summaries.
#pragma once

#include <span>
#include <vector>

#include "common/types.h"
#include "shader/v2/cfg/cfg.h"
#include "shader/v2/cfg/dominators.h"
#include "shader/v2/cfg/loops.h"
#include "shader/v2/cfg/structure.h"
#include "shader/v2/ir/register_model.h"

namespace GcnV2::Cfg {

struct ExecLiftStats {
    u32 if_candidates = 0;
    u32 if_lifted = 0;
    u32 if_else_lifted = 0;
    u32 demote_lifted = 0;
    u32 loop_candidates = 0;
    u32 loop_lifted = 0;
    u32 rejected_cross_lane = 0;
    u32 rejected_live_out_sgpr = 0;
    u32 rejected_wqm_sample = 0;
    u32 rejected_exec_read = 0;
    u32 rejected_exec_unbalanced = 0;
    u32 rejected_shape = 0;
};

struct ExecLiftInfo {
    /// Machine instruction indices eliminated by structured mask lifting (save/restore/flip).
    std::vector<u8> skip_inst;
    /// Machine instruction indices of mask-narrowing instructions lifted to demote ops.
    std::vector<u8> demote_inst;
    /// Per-CFG block: instruction index supplying the per-lane condition for a lifted
    /// BranchCond::LaneTrue/LaneFalse branch (NoBlock if not lifted).
    std::vector<u32> block_branch_inst;
    /// Per-CFG block: 1 if this block is a lifted loop header (safe for lane regions).
    std::vector<u8> lifted_loop_header;
};

/// Recognizes canonical divergent if, if/else, early-kill, and (when `lift_loops` is true)
/// divergent loop patterns on `tree` and `cfg`, verifies safety (no cross-lane ops, no live-out
/// uniform regs, no whole-quad-mode + implicit-LOD sample, balanced mask save/restore, no raw mask
/// reads), and records the lifted instructions in `out`.
void LiftStructuredExec(std::span<const FlowInst> insts, Program& cfg, Dominators& dominators,
                        const LoopInfo& loops, Tree& tree, ExecLiftInfo& out,
                        ExecLiftStats* stats = nullptr, bool lift_ifs = true,
                        bool lift_loops = false, const Ir::RegisterModel* reg_model = nullptr);

} // namespace GcnV2::Cfg