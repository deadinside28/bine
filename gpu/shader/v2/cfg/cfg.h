// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bbport translator v2: platform-neutral control flow graph built from FlowInst records. A block
// is the linear range between branch targets (and the instruction after a branch). Scalar
// branches, resolved indirect jumps, returning calls, and active-lane execution divergence are
// first-class here.
#pragma once

#include <span>
#include <string>
#include <vector>

#include "common/types.h"
#include "shader/v2/cfg/flow_inst.h"

namespace GcnV2::Cfg {

enum class EdgeKind : u8 {
    Fallthrough,      ///< the next block in address order
    Taken,            ///< an unconditional branch, or the only target of a conditional one
    ConditionalTrue,  ///< the taken target of a conditional branch
    ConditionalFalse, ///< its fallthrough target
    Indirect,         ///< a target this module could not resolve
    End,              ///< the program ends here (target is NoBlock)
};

/// An edge; `target == NoBlock` means the program ends.
struct Edge {
    u32 target = NoBlock;
    EdgeKind kind = EdgeKind::End;
    bool divergent = false; ///< the condition depends on per-lane carry/exec, not scalar cond
};

struct Block {
    u32 begin_pc = 0;
    u32 end_pc = 0;
    u32 begin_index = 0;
    u32 end_index = 0;
    std::vector<Edge> succ;
    std::vector<u32> pred;
    BranchCond cond = BranchCond::None;
    bool divergent = false;    ///< entered with active execution mask narrowed by a preceding scope
    bool exec_write = false;   ///< writes the active execution mask
    bool exec_restore = false; ///< its last mask write restores a saved mask / all lanes
    bool unreachable = false;
};

/// The control-flow and mask-manipulation instructions met while building the CFG.
struct FlowCounts {
    u32 branch = 0;
    u32 cbranch_cond0 = 0;
    u32 cbranch_cond1 = 0;
    u32 cbranch_carry0 = 0;
    u32 cbranch_carry1 = 0;
    u32 cbranch_exec0 = 0;
    u32 cbranch_exec1 = 0;
    u32 indirect_jump = 0;
    u32 getpc = 0;
    u32 indirect_call = 0;
    u32 end_program = 0;
    u32 unsupported_fork = 0;
    u32 unresolved_indirect = 0;
    u32 exec_compare_write = 0;
    u32 exec_save_mask = 0;
};

struct BuildError {
    u32 pc = 0;
    std::string message;
};

struct Program {
    std::vector<Block> blocks;
    u32 entry = 0;
    u32 exit = 0;                 ///< one past the last block; the virtual exit node
    std::vector<u32> index_to_pc; ///< instruction index -> byte address, plus the end of the code
    FlowCounts counts;
    u32 unreachable_blocks = 0;

    [[nodiscard]] bool IsReachable(u32 block) const {
        return block < blocks.size() && !blocks[block].unreachable;
    }
};

/// Splits `insts` into basic blocks and links them. A program that ends without an explicit
/// EndProgram instruction gets an exit edge; an unresolved IndirectJump fails unless resolved by
/// the frontend adapter. Returns false for malformed input (branch target not on an instruction
/// boundary, zero-length instruction, unresolved indirect jump, or fork/join control flow).
[[nodiscard]] bool Build(std::span<const FlowInst> insts, Program& out,
                         BuildError* error = nullptr);

} // namespace GcnV2::Cfg