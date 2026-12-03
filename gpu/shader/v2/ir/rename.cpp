// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bbport translator v2, step 3: SSA renaming for neutral IR programs.
#include "shader/v2/ir/rename.h"

#include "shader/v2/host.h"

#include <utility>
#include <vector>

namespace GcnV2::Ir {

RenameContext::RenameContext(const Cfg::Program& cfg, const Cfg::Dominators& dominators,
                             Program& program)
    : cfg{cfg}, dominators{dominators}, program{program}, stacks(program.VarCount()),
      entry_values(program.VarCount(), NoValue), dom_children(cfg.blocks.size()) {
    for (u32 b = 0; b < cfg.blocks.size(); ++b) {
        if (!cfg.IsReachable(b) || b == cfg.entry) {
            continue;
        }
        const u32 parent = dominators.idom[b];
        if (parent < dom_children.size() && parent != b) {
            dom_children[parent].push_back(b);
        }
    }
}

u64 RenameContext::EntryBits(u32 var) const noexcept {
    return program.IsExecVar(var) ? program.InitialExecMask() : 0;
}

u32 RenameContext::ValueOfVar(u32 var) {
    if (var >= stacks.size()) {
        return program.Undef(Type::B32, true);
    }
    auto& stack = stacks[var];
    if (!stack.empty()) {
        return stack.back();
    }
    if (entry_values[var] == NoValue) {
        entry_values[var] = program.AddValue(program.VarType(var), program.VarUniform(var),
                                             ValueKind::Entry, var, EntryBits(var));
    }
    stack.push_back(entry_values[var]);
    return entry_values[var];
}

void RenameContext::DefineVar(u32 var, u32 value) {
    if (var == NoVar || var >= stacks.size()) {
        return;
    }
    program.Value(value).var = var;
    auto& stack = stacks[var];
    changes.emplace_back(var, u32(stack.size()));
    stack.push_back(value);
}

void RenameContext::RecordTerminatorCond(Block& ir_block) {
    if (ir_block.branch_cond != NoValue || program.reg_model == nullptr ||
        V2EnvOff("BB_V2_SSA_OPT")) {
        return;
    }
    switch (ir_block.cond) {
    case Cfg::BranchCond::Scc0:
    case Cfg::BranchCond::Scc1:
        ir_block.branch_cond = ValueOfVar(program.reg_model->cond_var);
        break;
    case Cfg::BranchCond::Vccz:
    case Cfg::BranchCond::Vccnz:
        ir_block.branch_cond = ValueOfVar(program.reg_model->carry_var);
        break;
    case Cfg::BranchCond::Execz:
    case Cfg::BranchCond::Execnz:
        ir_block.branch_cond = ValueOfVar(program.reg_model->exec_var);
        break;
    default:
        break;
    }
}

void RenameContext::FinishPhis() {
    for (Block& ir_block : program.blocks) {
        for (Phi& phi : ir_block.phis) {
            for (u32& incoming : program.MutableIncoming(phi)) {
                if (incoming == NoValue) {
                    incoming = program.Undef(phi.type, phi.uniform);
                }
            }
        }
    }
}

} // namespace GcnV2::Ir
