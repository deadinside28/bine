// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <utility>
#include <vector>

#include "shader/v2/cfg/cfg.h"
#include "shader/v2/cfg/dominators.h"
#include "shader/v2/ir/program.h"

namespace GcnV2::Ir {

/// Platform-neutral IR type adaptation helpers.
[[nodiscard]] u32 BitcastInBlock(Program& program, Block& block, u32 value, Type want, u32 pc = 0);
[[nodiscard]] u32 ExtendInBlock(Program& program, Block& block, u32 value, Type want, bool sign,
                                u32 pc = 0);
[[nodiscard]] u32 EnsureInBlock(Program& program, Block& block, u32 value, Type want, u32 pc = 0);

/// Platform-neutral SSA variable stack renamer over `Program::reg_model`.
class RenameContext {
public:
    RenameContext(const Cfg::Program& cfg, const Cfg::Dominators& dominators, Program& program);

    [[nodiscard]] u32 ValueOfVar(u32 var);
    void DefineVar(u32 var, u32 value);
    [[nodiscard]] u64 EntryBits(u32 var) const noexcept;
    [[nodiscard]] u32 EnsureType(u32 value, Type want, Block& block, u32 pc);
    [[nodiscard]] u32 BitcastValue(u32 value, Type want, Block& block, u32 pc);
    [[nodiscard]] u32 ExtendValue(u32 value, Type want, bool sign, Block& block, u32 pc);

    template <typename EmitFn>
    void Run(EmitFn&& emit_block) {
        if (cfg.entry < cfg.blocks.size()) {
            RenameBlock(cfg.entry, emit_block);
        }
        FinishPhis();
    }

private:
    template <typename EmitFn>
    void RenameBlock(u32 cfg_block, EmitFn& emit_block) {
        if (cfg_block >= program.block_of_cfg.size()) {
            return;
        }
        const u32 ir_index = program.block_of_cfg[cfg_block];
        if (ir_index == NoBlock) {
            return;
        }
        const size_t change_mark = changes.size();
        Block& ir_block = program.blocks[ir_index];

        for (Phi& phi : ir_block.phis) {
            DefineVar(phi.var, phi.result);
        }

        emit_block(cfg_block, ir_block, *this);
        RecordTerminatorCond(ir_block);

        for (const Cfg::Edge& edge : cfg.blocks[cfg_block].succ) {
            if (edge.target == Cfg::NoBlock || edge.target >= program.block_of_cfg.size()) {
                continue;
            }
            const u32 target = program.block_of_cfg[edge.target];
            if (target == NoBlock) {
                continue;
            }
            for (Phi& phi : program.blocks[target].phis) {
                program.MutableIncoming(phi)[cfg_block] =
                    EnsureType(ValueOfVar(phi.var), phi.type, ir_block, ir_block.end_pc);
            }
        }

        for (const u32 child : dom_children[cfg_block]) {
            RenameBlock(child, emit_block);
        }

        while (changes.size() > change_mark) {
            const auto [var, previous_size] = changes.back();
            changes.pop_back();
            stacks[var].resize(previous_size);
        }
    }

    void RecordTerminatorCond(Block& ir_block);
    void FinishPhis();

    const Cfg::Program& cfg;
    const Cfg::Dominators& dominators;
    Program& program;
    std::vector<std::vector<u32>> stacks;
    std::vector<u32> entry_values;
    std::vector<std::vector<u32>> dom_children;
    std::vector<std::pair<u32, u32>> changes;
};

} // namespace GcnV2::Ir
