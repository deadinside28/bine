// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bbport translator v2: execution mask divergence analysis over neutral FlowInst summaries.
#include "shader/v2/cfg/exec.h"

#include <array>

namespace GcnV2::Cfg {

namespace {

bool IsCmpx(const FlowInst& inst) {
    return inst.exec_op == ExecOpKind::CompareWrite;
}

bool IsSaveExec(const FlowInst& inst) {
    return inst.exec_op == ExecOpKind::SaveAndMask || inst.exec_op == ExecOpKind::SaveOther;
}

bool IsRestoreOp(const FlowInst& inst) {
    return inst.exec_op == ExecOpKind::MovRestore || inst.exec_op == ExecOpKind::OrRestore;
}

bool WritesExec(const FlowInst& inst) {
    return inst.exec_op != ExecOpKind::None;
}

bool IsDivergentCondition(BranchCond cond) {
    return cond == BranchCond::CarryZero || cond == BranchCond::CarryNonZero ||
           cond == BranchCond::ExecZero || cond == BranchCond::ExecNonZero;
}

constexpr u32 RegisterSpace = 256;

} // namespace

void AnalyzeExec(std::span<const FlowInst> insts, Program& program, ExecInfo* out,
                 std::span<const u8> skip_inst, std::span<const u8> demote_inst) {
    const auto is_ignored = [&](u32 i) {
        return (i < skip_inst.size() && skip_inst[i] != 0) ||
               (i < demote_inst.size() && demote_inst[i] != 0);
    };
    const u32 n = u32(program.blocks.size());
    std::array<u8, RegisterSpace> saved_seen{};
    std::array<u8, RegisterSpace> saved_narrow{};

    // A save-exec register is only meaningful if its save is on a reachable block.
    for (u32 b = 0; b < n; ++b) {
        if (!program.IsReachable(b)) {
            continue;
        }
        const Block& block = program.blocks[b];
        for (u32 i = block.begin_index; i <= block.end_index && i < insts.size(); ++i) {
            if (is_ignored(i)) {
                continue;
            }
            const FlowInst& inst = insts[i];
            if (IsSaveExec(inst) && inst.dst.kind == FlowOpKind::UniformReg &&
                inst.dst.reg < RegisterSpace) {
                saved_seen[inst.dst.reg] = 1;
            }
        }
    }

    std::vector<u8> in(n, 0);
    std::vector<u8> out_value(n, 0);
    std::vector<u8> saw_divergent(n, 0);
    for (u32 iteration = 0; iteration <= n + 2; ++iteration) {
        bool changed = false;
        for (u32 b = 0; b < n; ++b) {
            if (!program.IsReachable(b)) {
                continue;
            }
            u8 new_in = 0;
            for (const u32 pred : program.blocks[b].pred) {
                if (pred < n && program.IsReachable(pred) && out_value[pred] != 0) {
                    new_in = 1;
                    break;
                }
            }
            u8 state = new_in;
            bool saw = new_in != 0;
            const Block& block = program.blocks[b];
            for (u32 i = block.begin_index; i <= block.end_index && i < insts.size(); ++i) {
                if (is_ignored(i)) {
                    continue;
                }
                const FlowInst& inst = insts[i];
                if (!WritesExec(inst)) {
                    continue;
                }
                if (IsSaveExec(inst)) {
                    if (inst.dst.kind == FlowOpKind::UniformReg && inst.dst.reg < RegisterSpace &&
                        state != 0 && saved_narrow[inst.dst.reg] == 0) {
                        saved_narrow[inst.dst.reg] = 1;
                        changed = true;
                    }
                    state = 1;
                    saw = true;
                } else if (IsCmpx(inst)) {
                    state = 1;
                    saw = true;
                } else if (IsRestoreOp(inst)) {
                    bool has_saved = false;
                    bool maybe_narrow = false;
                    bool full = false;
                    for (u32 source = 0; source < inst.src_count && source < inst.srcs.size();
                         ++source) {
                        const FlowOperand& src = inst.srcs[source];
                        if (src.kind == FlowOpKind::UniformReg && src.reg < RegisterSpace &&
                            saved_seen[src.reg] != 0) {
                            has_saved = true;
                            maybe_narrow |= saved_narrow[src.reg] != 0;
                        }
                        full |= (src.kind == FlowOpKind::AllOnes);
                    }
                    if (full || (has_saved && !maybe_narrow)) {
                        state = 0;
                    } else {
                        state = 1;
                        saw = true;
                    }
                } else {
                    state = 1;
                    saw = true;
                }
            }
            if (new_in != in[b] || state != out_value[b] || saw != saw_divergent[b]) {
                in[b] = new_in;
                out_value[b] = state;
                saw_divergent[b] = saw ? 1 : 0;
                changed = true;
            }
        }
        if (!changed) {
            break;
        }
    }

    ExecInfo info;
    for (u32 b = 0; b < n; ++b) {
        Block& block = program.blocks[b];
        bool writes = false;
        bool last_restore = false;
        if (program.IsReachable(b)) {
            for (u32 i = block.begin_index; i <= block.end_index && i < insts.size(); ++i) {
                if (is_ignored(i)) {
                    continue;
                }
                const FlowInst& inst = insts[i];
                if (!WritesExec(inst)) {
                    continue;
                }
                writes = true;
                ++info.exec_writes;
                bool restore = false;
                if (IsSaveExec(inst)) {
                    ++info.saveexec;
                } else if (IsRestoreOp(inst) && !IsCmpx(inst)) {
                    for (u32 source = 0; source < inst.src_count && source < inst.srcs.size();
                         ++source) {
                        const FlowOperand& src = inst.srcs[source];
                        if ((src.kind == FlowOpKind::UniformReg && src.reg < RegisterSpace &&
                             saved_seen[src.reg] != 0) ||
                            src.kind == FlowOpKind::AllOnes) {
                            restore = true;
                        }
                    }
                    if (restore) {
                        ++info.restores;
                    }
                }
                last_restore = restore;
            }
        }
        block.exec_write = writes;
        block.exec_restore = last_restore;
        block.divergent = program.IsReachable(b) && saw_divergent[b] != 0;
        if (block.divergent) {
            ++info.divergent_blocks;
        }
        for (Edge& edge : block.succ) {
            edge.divergent = block.divergent || IsDivergentCondition(block.cond);
            if (edge.divergent) {
                ++info.divergent_edges;
            }
        }
    }
    if (out != nullptr) {
        *out = info;
    }
}

} // namespace GcnV2::Cfg