// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bbport translator v2: active execution mask divergence as a first-class property of blocks and
// edges.
#pragma once

#include <span>

#include "common/types.h"
#include "shader/v2/cfg/cfg.h"

namespace GcnV2::Cfg {

struct ExecInfo {
    u32 divergent_blocks = 0;
    u32 divergent_edges = 0;
    u32 exec_writes = 0;
    u32 saveexec = 0;
    u32 restores = 0;
};

/// Marks a block divergent when a path to it narrows EXEC (any save-and-modify, compare-and-mask,
/// or AND/ANDN/XOR to EXEC) without a later restore. A saved-mask restore clears divergence when
/// the register was saved under a uniform mask; if it was saved under an outer narrowed mask,
/// restoring it keeps the block divergent. `MovRestore`/`OrRestore` with AllOnes restores all lanes
/// (other save-exec forms with AllOnes are not identity and still narrow). Branch conditions that
/// read carry or exec (`CarryZero`/`CarryNonZero`/`ExecZero`/`ExecNonZero`) make their edges
/// divergent. The analysis is static and does not try to prove a mask uniform.
void AnalyzeExec(std::span<const FlowInst> insts, Program& program, ExecInfo* out = nullptr,
                 std::span<const u8> skip_inst = {}, std::span<const u8> demote_inst = {});

} // namespace GcnV2::Cfg