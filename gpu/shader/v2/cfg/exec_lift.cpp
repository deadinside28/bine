// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "shader/v2/cfg/exec_lift.h"

#include <algorithm>
#include <array>
#include <unordered_set>

#include "shader/v2/cfg/exec.h"

namespace GcnV2::Cfg {

namespace {

u32 UniformRegLimit(const Ir::RegisterModel* reg_model) {
    if (reg_model == nullptr) {
        return ScalarRegMask::kMaxUniformRegs;
    }
    u32 limit = 0;
    for (u8 i = 0; i < reg_model->bank_count && i < Ir::kMaxRegBanks; ++i) {
        if (reg_model->banks[i].is_uniform) {
            limit = std::max(limit, u32(reg_model->banks[i].count));
        }
    }
    return limit == 0 ? ScalarRegMask::kMaxUniformRegs
                      : std::min(limit, ScalarRegMask::kMaxUniformRegs);
}

bool WritesExec(const FlowInst& inst) {
    return inst.exec_op != ExecOpKind::None;
}

bool IsCmpx(const FlowInst& inst) {
    return inst.exec_op == ExecOpKind::CompareWrite;
}

bool IsSaveExec(const FlowInst& inst) {
    return inst.exec_op == ExecOpKind::SaveAndMask || inst.exec_op == ExecOpKind::SaveOther;
}

bool ReadsRawExec(const FlowInst& inst) {
    return inst.reads_raw_exec;
}

bool IsEmptyArm(const Node& node) {
    switch (node.kind) {
    case NodeKind::Block:
    case NodeKind::If:
    case NodeKind::Loop:
    case NodeKind::StateMachine:
        return false;
    case NodeKind::Sequence:
        for (const Node& child : node.children) {
            if (!IsEmptyArm(child)) {
                return false;
            }
        }
        return true;
    case NodeKind::Break:
    case NodeKind::Continue:
    case NodeKind::Exit:
        return true;
    }
    return false;
}

void CollectNodeBlocks(const Node& node, std::vector<u32>& out) {
    switch (node.kind) {
    case NodeKind::Block:
        if (node.block != NoBlock) {
            out.push_back(node.block);
        }
        break;
    case NodeKind::If:
        if (node.block != NoBlock) {
            out.push_back(node.block);
        }
        for (const Node& child : node.children) {
            CollectNodeBlocks(child, out);
        }
        break;
    case NodeKind::Sequence:
    case NodeKind::Loop:
        for (const Node& child : node.children) {
            CollectNodeBlocks(child, out);
        }
        break;
    case NodeKind::StateMachine:
        for (const StateCase& c : node.cases) {
            if (c.block != NoBlock) {
                out.push_back(c.block);
            }
        }
        break;
    case NodeKind::Break:
    case NodeKind::Continue:
    case NodeKind::Exit:
        break;
    }
}

bool IsUniformPair(const FlowOperand& op, u32 base) {
    return op.kind == FlowOpKind::UniformReg && op.reg == base;
}

bool IsExecDst(const FlowInst& inst) {
    return inst.dst.kind == FlowOpKind::Exec;
}

bool IsExecSrc(const FlowOperand& op) {
    return op.kind == FlowOpKind::Exec;
}

bool IsRestoreExecPair(const FlowInst& inst, u32 s_save) {
    if (!IsExecDst(inst)) {
        return false;
    }
    if (inst.exec_op == ExecOpKind::MovRestore && inst.src_count >= 1) {
        return IsUniformPair(inst.srcs[0], s_save);
    }
    if (inst.exec_op == ExecOpKind::OrRestore && inst.src_count >= 2) {
        return (IsExecSrc(inst.srcs[0]) && IsUniformPair(inst.srcs[1], s_save)) ||
               (IsExecSrc(inst.srcs[1]) && IsUniformPair(inst.srcs[0], s_save));
    }
    return false;
}

bool IsElseFlipExecPair(const FlowInst& inst, u32 s_save) {
    if (!IsExecDst(inst) || inst.src_count < 2) {
        return false;
    }
    if (inst.exec_op == ExecOpKind::XorFlip) {
        return (IsExecSrc(inst.srcs[0]) && IsUniformPair(inst.srcs[1], s_save)) ||
               (IsExecSrc(inst.srcs[1]) && IsUniformPair(inst.srcs[0], s_save));
    }
    if (inst.exec_op == ExecOpKind::AndNotMask) {
        return IsUniformPair(inst.srcs[0], s_save) && IsExecSrc(inst.srcs[1]);
    }
    return false;
}

bool WritesAnyExecOrSave(const FlowInst& inst, u32 s_save) {
    if (WritesExec(inst)) {
        return true;
    }
    return inst.scalar_defs.Test(s_save) || inst.scalar_defs.Test(s_save + 1);
}

bool InstUsesVecReg(const FlowInst& inst, u32 vreg) {
    for (const u16 src_vec : inst.vec_srcs) {
        if (src_vec == vreg) {
            return true;
        }
    }
    return false;
}

/// Checks if vector register `vreg` may be live on entry to `taken_entries` by traversing reachable
/// CFG blocks (stopping along a path if `vreg` is overwritten before any use in a block).
bool VecRegMayBeLiveIn(std::span<const FlowInst> insts, const Program& cfg,
                       const std::vector<u32>& taken_entries, u32 vreg) {
    std::vector<u8> visited(cfg.blocks.size(), 0);
    std::vector<u32> work;
    for (const u32 entry : taken_entries) {
        if (entry < cfg.blocks.size() && visited[entry] == 0) {
            visited[entry] = 1;
            work.push_back(entry);
        }
    }
    while (!work.empty()) {
        const u32 b = work.back();
        work.pop_back();
        const Block& blk = cfg.blocks[b];
        bool killed = false;
        for (u32 i = blk.begin_index; i <= blk.end_index && i < insts.size(); ++i) {
            if (InstUsesVecReg(insts[i], vreg)) {
                return true;
            }
            if (insts[i].dst.kind == FlowOpKind::VectorReg && insts[i].dst.reg == vreg &&
                !insts[i].writes_non_vector) {
                killed = true;
                break;
            }
        }
        if (!killed) {
            for (const Edge& e : blk.succ) {
                if (e.target < cfg.blocks.size() && visited[e.target] == 0) {
                    visited[e.target] = 1;
                    work.push_back(e.target);
                }
            }
        }
    }
    return false;
}

/// Finds a save-and-mask instruction `save_exec s_save, mask` near the end of `header`. Allows safe
/// vector-only instructions scheduled between the save and the branch as long as their written
/// vector registers are not live in the taken (skip-then) arm.
u32 FindSaveExecInHeader(std::span<const FlowInst> insts, const Program& cfg, const Block& header,
                         const ExecLiftInfo& info, const std::vector<u32>& taken_blocks,
                         u32 uniform_limit, u32& s_save_out) {
    std::vector<u32> inter_vecs;
    for (u32 i = header.end_index + 1; i-- > header.begin_index;) {
        if (i >= insts.size()) {
            continue;
        }
        const FlowInst& inst = insts[i];
        if (inst.kind == FlowKind::CondBranch || inst.is_nop_or_wait) {
            continue;
        }
        if (inst.exec_op == ExecOpKind::SaveAndMask && info.skip_inst[i] == 0 &&
            info.demote_inst[i] == 0 && inst.dst.kind == FlowOpKind::UniformReg &&
            u32(inst.dst.reg) + 1 < uniform_limit && inst.src_count >= 1) {
            const u32 s_save = inst.dst.reg;
            for (const u32 v : inter_vecs) {
                if (VecRegMayBeLiveIn(insts, cfg, taken_blocks, v)) {
                    return NoBlock;
                }
            }
            s_save_out = s_save;
            return i;
        }
        if (WritesExec(inst) || ReadsRawExec(inst) || inst.is_forbidden_cross_lane ||
            inst.writes_non_vector) {
            return NoBlock;
        }
        for (const u16 dst_vec : inst.vec_dsts) {
            if (dst_vec != FlowInst::kInvalidReg) {
                inter_vecs.push_back(dst_vec);
            }
        }
    }
    return NoBlock;
}

/// Finds `MovRestore` or `OrRestore` restoring `s_save` into EXEC at the start of `merge`.
bool FindRestoreInMerge(std::span<const FlowInst> insts, const Block& merge, u32 s_save,
                        const ExecLiftInfo& info, u32& restore_idx_out) {
    for (u32 i = merge.begin_index; i <= merge.end_index && i < insts.size(); ++i) {
        const FlowInst& inst = insts[i];
        if (inst.is_nop_or_wait) {
            continue;
        }
        if (info.skip_inst[i] == 0 && IsRestoreExecPair(inst, s_save)) {
            restore_idx_out = i;
            return true;
        }
        return false;
    }
    return false;
}

struct Liveness {
    std::vector<ScalarRegMask> live_in;
    std::vector<ScalarRegMask> live_out;
    std::vector<ScalarRegMask> block_def;
};

Liveness ComputeScalarLiveness(std::span<const FlowInst> insts, const Program& cfg) {
    const u32 n = u32(cfg.blocks.size());
    Liveness liveness;
    liveness.live_in.resize(n);
    liveness.live_out.resize(n);
    liveness.block_def.resize(n);
    std::vector<ScalarRegMask> block_use(n);

    for (u32 b = 0; b < n; ++b) {
        if (!cfg.IsReachable(b)) {
            continue;
        }
        const Block& block = cfg.blocks[b];
        ScalarRegMask defs_so_far{};
        for (u32 i = block.begin_index; i <= block.end_index && i < insts.size(); ++i) {
            const ScalarRegMask& d = insts[i].scalar_defs;
            const ScalarRegMask& u = insts[i].scalar_uses;
            for (size_t w = 0; w < ScalarRegMask::kWords; ++w) {
                block_use[b].words[w] |= u.words[w] & ~defs_so_far.words[w];
            }
            defs_so_far.Or(d);
        }
        liveness.block_def[b] = defs_so_far;
    }

    bool changed = true;
    while (changed) {
        changed = false;
        for (u32 b = n; b-- > 0;) {
            if (!cfg.IsReachable(b)) {
                continue;
            }
            ScalarRegMask out{};
            for (const Edge& edge : cfg.blocks[b].succ) {
                if (edge.target < n && cfg.IsReachable(edge.target)) {
                    out.Or(liveness.live_in[edge.target]);
                }
            }
            ScalarRegMask in = block_use[b];
            for (size_t w = 0; w < ScalarRegMask::kWords; ++w) {
                in.words[w] |= out.words[w] & ~liveness.block_def[b].words[w];
            }
            if (out.words != liveness.live_out[b].words ||
                in.words != liveness.live_in[b].words) {
                liveness.live_out[b] = out;
                liveness.live_in[b] = in;
                changed = true;
            }
        }
    }
    return liveness;
}

/// Checks if `s_save` or `s_save+1` is live *after* `restore_idx` in `merge`.
bool SavedMaskLiveAfterMerge(std::span<const FlowInst> insts, const Block& merge, u32 restore_idx,
                             u32 s_save, const Liveness& liveness, u32 merge_block) {
    ScalarRegMask live = liveness.live_out[merge_block];
    for (u32 i = merge.end_index + 1; i-- > restore_idx + 1;) {
        if (i >= insts.size()) {
            continue;
        }
        const ScalarRegMask& d = insts[i].scalar_defs;
        const ScalarRegMask& u = insts[i].scalar_uses;
        for (size_t w = 0; w < ScalarRegMask::kWords; ++w) {
            live.words[w] = (live.words[w] & ~d.words[w]) | u.words[w];
        }
    }
    return live.Test(s_save) || live.Test(s_save + 1);
}

bool MatchElseHeader(const Node& taken_arm, std::span<const FlowInst> insts, const Program& cfg,
                     u32 merge, u32 header, u32 s_save, const ExecLiftInfo& info,
                     u32& else_hdr_out, u32& xor_idx_out) {
    if (taken_arm.kind != NodeKind::Sequence || taken_arm.children.size() != 2) {
        return false;
    }
    const Node& blk_node = taken_arm.children[0];
    const Node& if_node = taken_arm.children[1];
    if (blk_node.kind != NodeKind::Block || if_node.kind != NodeKind::If ||
        blk_node.block == NoBlock || if_node.block != blk_node.block) {
        return false;
    }
    const u32 else_hdr = blk_node.block;
    if (else_hdr >= cfg.blocks.size() ||
        (if_node.cond != BranchCond::ExecZero && if_node.cond != BranchCond::CondZero) ||
        if_node.merge != merge || if_node.children.size() != 2 ||
        !IsEmptyArm(if_node.children[0])) {
        return false;
    }
    const Block& blk = cfg.blocks[else_hdr];
    if (blk.succ.size() != 2 || blk.pred.size() != 1 || blk.pred[0] != header) {
        return false;
    }
    u32 found_xor = NoBlock;
    for (u32 i = blk.begin_index; i <= blk.end_index && i < insts.size(); ++i) {
        const FlowInst& inst = insts[i];
        if (inst.is_nop_or_wait ||
            (inst.kind == FlowKind::CondBranch &&
             (inst.branch_cond == BranchCond::ExecZero ||
              inst.branch_cond == BranchCond::CondZero))) {
            continue;
        }
        if (found_xor == NoBlock && info.skip_inst[i] == 0 && IsElseFlipExecPair(inst, s_save)) {
            found_xor = i;
            continue;
        }
        if (found_xor != NoBlock && !WritesAnyExecOrSave(inst, s_save) && !ReadsRawExec(inst) &&
            !inst.is_forbidden_cross_lane && !inst.writes_non_vector) {
            continue;
        }
        return false;
    }
    if (found_xor == NoBlock) {
        return false;
    }
    else_hdr_out = else_hdr;
    xor_idx_out = found_xor;
    return true;
}

bool CheckBranchSafety(std::span<const FlowInst> insts, const Program& cfg,
                       const Liveness& liveness, const std::vector<u32>& blocks, u32 s_save,
                       u32 merge, const ExecLiftInfo& info, ExecLiftStats* stats, bool& has_wqm,
                       bool& has_implicit_sample, u32 ignore_inst = NoBlock) {
    std::unordered_set<u32> block_set(blocks.begin(), blocks.end());
    ScalarRegMask defs_in_arm{};

    for (const u32 b : blocks) {
        if (b >= cfg.blocks.size()) {
            continue;
        }
        const Block& blk = cfg.blocks[b];
        for (u32 i = blk.begin_index; i <= blk.end_index && i < insts.size(); ++i) {
            if (info.skip_inst[i] != 0 || i == ignore_inst) {
                continue;
            }
            const FlowInst& inst = insts[i];
            if (inst.is_forbidden_cross_lane) {
                if (stats != nullptr) {
                    ++stats->rejected_cross_lane;
                }
                return false;
            }
            if (ReadsRawExec(inst)) {
                if (stats != nullptr) {
                    ++stats->rejected_exec_read;
                }
                return false;
            }
            if (WritesExec(inst) || info.demote_inst[i] != 0) {
                if (stats != nullptr) {
                    ++stats->rejected_exec_unbalanced;
                }
                return false;
            }
            if (inst.is_wqm) {
                has_wqm = true;
            }
            if (inst.is_implicit_lod_sample) {
                has_implicit_sample = true;
            }
            const ScalarRegMask& d = inst.scalar_defs;
            const ScalarRegMask& u = inst.scalar_uses;
            if (d.Test(s_save) || d.Test(s_save + 1) || u.Test(s_save) || u.Test(s_save + 1)) {
                if (stats != nullptr) {
                    ++stats->rejected_exec_unbalanced;
                }
                return false;
            }
            defs_in_arm.Or(d);
        }
    }

    for (const u32 b : blocks) {
        if (b >= cfg.blocks.size()) {
            continue;
        }
        for (const Edge& edge : cfg.blocks[b].succ) {
            if (edge.target == NoBlock || edge.target >= cfg.blocks.size() ||
                block_set.contains(edge.target)) {
                continue;
            }
            ScalarRegMask live = liveness.live_in[edge.target];
            if (edge.target == merge) {
                live.Clear(s_save);
                live.Clear(s_save + 1);
            } else if (live.Test(s_save) || live.Test(s_save + 1)) {
                if (stats != nullptr) {
                    ++stats->rejected_exec_unbalanced;
                }
                return false;
            }
            if (defs_in_arm.Overlaps(live)) {
                if (stats != nullptr) {
                    ++stats->rejected_live_out_sgpr;
                }
                return false;
            }
        }
    }
    return true;
}

bool MatchSiblingElseHeader(const Node& blk_node, const Node& if_node,
                            std::span<const FlowInst> insts, const Program& cfg, u32 header,
                            u32 expected_else_hdr, u32 s_save, const ExecLiftInfo& info,
                            u32& xor_idx_out) {
    if (blk_node.kind != NodeKind::Block || if_node.kind != NodeKind::If ||
        blk_node.block != expected_else_hdr || if_node.block != expected_else_hdr) {
        return false;
    }
    const u32 else_hdr = expected_else_hdr;
    if (else_hdr >= cfg.blocks.size() ||
        (if_node.cond != BranchCond::ExecZero && if_node.cond != BranchCond::CondZero) ||
        if_node.children.size() != 2 || !IsEmptyArm(if_node.children[0])) {
        return false;
    }
    const Block& blk = cfg.blocks[else_hdr];
    if (blk.succ.size() != 2) {
        return false;
    }
    bool has_header_pred = false;
    for (const u32 p : blk.pred) {
        if (p == header) {
            has_header_pred = true;
            break;
        }
    }
    if (!has_header_pred) {
        return false;
    }
    u32 found_xor = NoBlock;
    for (u32 i = blk.begin_index; i <= blk.end_index && i < insts.size(); ++i) {
        const FlowInst& inst = insts[i];
        if (inst.is_nop_or_wait ||
            (inst.kind == FlowKind::CondBranch &&
             (inst.branch_cond == BranchCond::ExecZero ||
              inst.branch_cond == BranchCond::CondZero))) {
            continue;
        }
        if (found_xor == NoBlock && info.skip_inst[i] == 0 && IsElseFlipExecPair(inst, s_save)) {
            found_xor = i;
            continue;
        }
        if (found_xor != NoBlock && !WritesAnyExecOrSave(inst, s_save) && !ReadsRawExec(inst) &&
            !inst.is_forbidden_cross_lane && !inst.writes_non_vector) {
            continue;
        }
        return false;
    }
    if (found_xor == NoBlock) {
        return false;
    }
    xor_idx_out = found_xor;
    return true;
}

void LiftLoop(Node& node, std::span<const FlowInst> insts, Program& cfg, const Liveness& liveness,
              ExecLiftInfo& info, ExecLiftStats* stats, bool lift_ifs, u32 uniform_limit,
              u32 enclosing_if_header, u32 enclosing_if_merge) {
    const u32 header = node.header;
    const u32 merge = node.merge;

    std::vector<u32> loop_blocks;
    CollectNodeBlocks(node, loop_blocks);
    std::sort(loop_blocks.begin(), loop_blocks.end());
    loop_blocks.erase(std::unique(loop_blocks.begin(), loop_blocks.end()), loop_blocks.end());
    std::unordered_set<u32> loop_set(loop_blocks.begin(), loop_blocks.end());

    bool has_exec_op = false;
    for (const u32 b : loop_blocks) {
        if (b >= cfg.blocks.size()) {
            continue;
        }
        const Block& blk = cfg.blocks[b];
        if (blk.cond == BranchCond::ExecZero || blk.cond == BranchCond::ExecNonZero) {
            has_exec_op = true;
            break;
        }
        for (u32 i = blk.begin_index; i <= blk.end_index && i < insts.size(); ++i) {
            if (info.skip_inst[i] == 0 && WritesExec(insts[i])) {
                has_exec_op = true;
                break;
            }
        }
        if (has_exec_op) {
            break;
        }
    }
    if (!has_exec_op) {
        return;
    }
    if (stats != nullptr) {
        ++stats->loop_candidates;
    }

    if (header >= cfg.blocks.size() || merge == NoBlock || merge >= cfg.blocks.size()) {
        if (stats != nullptr) {
            ++stats->rejected_shape;
        }
        return;
    }

    std::vector<u32> entry_preds;
    for (const u32 p : cfg.blocks[header].pred) {
        if (p < cfg.blocks.size() && cfg.IsReachable(p) && !loop_set.contains(p)) {
            entry_preds.push_back(p);
        }
    }
    if (entry_preds.size() != 1) {
        if (stats != nullptr) {
            ++stats->rejected_shape;
        }
        return;
    }
    const u32 preheader = entry_preds[0];
    const Block& pre_blk = cfg.blocks[preheader];

    bool preheader_is_if = false;
    u32 s_save = 0;
    u32 save_idx = NoBlock;
    if (pre_blk.succ.size() == 1) {
        for (u32 i = pre_blk.end_index + 1; i-- > pre_blk.begin_index;) {
            if (i >= insts.size()) {
                continue;
            }
            const FlowInst& inst = insts[i];
            if (inst.is_uniform_mov && info.skip_inst[i] == 0 && info.demote_inst[i] == 0 &&
                inst.dst.kind == FlowOpKind::UniformReg &&
                u32(inst.dst.reg) + 1 < uniform_limit && inst.src_count >= 1 &&
                IsExecSrc(inst.srcs[0])) {
                const u32 cand = inst.dst.reg;
                // Ensure s_save wasn't overwritten or read between save_idx and end of preheader.
                bool clobbered = false;
                for (u32 j = i + 1; j <= pre_blk.end_index && j < insts.size(); ++j) {
                    const ScalarRegMask& d = insts[j].scalar_defs;
                    const ScalarRegMask& u = insts[j].scalar_uses;
                    if (d.Test(cand) || d.Test(cand + 1) || u.Test(cand) || u.Test(cand + 1)) {
                        clobbered = true;
                        break;
                    }
                }
                if (!clobbered) {
                    s_save = cand;
                    save_idx = i;
                }
                break;
            }
            if (WritesExec(inst) || ReadsRawExec(inst)) {
                break;
            }
        }
    } else if (lift_ifs && preheader == enclosing_if_header && merge == enclosing_if_merge &&
               pre_blk.succ.size() == 2 &&
               (pre_blk.cond == BranchCond::ExecZero || pre_blk.cond == BranchCond::CondZero) &&
               pre_blk.succ[0].target == merge && pre_blk.succ[1].target == header) {
        preheader_is_if = true;
        save_idx = FindSaveExecInHeader(insts, cfg, pre_blk, info, {merge}, uniform_limit, s_save);
    }

    if (save_idx == NoBlock) {
        if (stats != nullptr) {
            ++stats->rejected_shape;
        }
        return;
    }

    u32 restore_idx = NoBlock;
    if (!FindRestoreInMerge(insts, cfg.blocks[merge], s_save, info, restore_idx)) {
        if (stats != nullptr) {
            ++stats->rejected_shape;
        }
        return;
    }
    if (SavedMaskLiveAfterMerge(insts, cfg.blocks[merge], restore_idx, s_save, liveness, merge)) {
        if (stats != nullptr) {
            ++stats->rejected_exec_unbalanced;
        }
        return;
    }

    struct LiftedLoopBranch {
        u32 block = NoBlock;
        u32 inst = NoBlock;
        BranchCond cond = BranchCond::None;
    };
    std::vector<LiftedLoopBranch> branches;
    std::unordered_set<u32> matched_exec_insts;

    const auto is_valid_mask_op = [&](const FlowOperand& op) {
        if (op.kind == FlowOpKind::Carry) {
            return true;
        }
        if (op.kind == FlowOpKind::UniformReg && u32(op.reg) + 1 < uniform_limit) {
            return u32(op.reg) != s_save && u32(op.reg) != s_save + 1u && u32(op.reg) + 1u != s_save;
        }
        return false;
    };

    for (const u32 b : loop_blocks) {
        if (b >= cfg.blocks.size()) {
            continue;
        }
        const Block& blk = cfg.blocks[b];
        u32 exec_idx = NoBlock;
        std::vector<u32> inter_vecs;
        bool block_ok = true;

        for (u32 i = blk.end_index + 1; i-- > blk.begin_index;) {
            if (i >= insts.size() || info.skip_inst[i] != 0) {
                continue;
            }
            const FlowInst& inst = insts[i];
            if (exec_idx == NoBlock) {
                if (inst.kind == FlowKind::CondBranch || inst.kind == FlowKind::Branch ||
                    inst.is_nop_or_wait) {
                    continue;
                }
                if (WritesExec(inst)) {
                    exec_idx = i;
                    continue;
                }
                if (ReadsRawExec(inst) || inst.is_forbidden_cross_lane || inst.writes_non_vector ||
                    inst.is_export || inst.is_memory_or_resource) {
                    // Only allow non-EXEC-writing blocks if there is no EXEC write anywhere in blk.
                    exec_idx = NoBlock;
                    inter_vecs.clear();
                    break;
                }
                for (const u16 dst_vec : inst.vec_dsts) {
                    if (dst_vec != FlowInst::kInvalidReg) {
                        inter_vecs.push_back(dst_vec);
                    }
                }
            } else if (WritesExec(inst)) {
                block_ok = false;
                break;
            }
        }
        if (!block_ok) {
            if (stats != nullptr) {
                ++stats->rejected_exec_unbalanced;
            }
            return;
        }
        // Also scan forward for any WritesExec that might have been preceded by non-vector ops.
        if (exec_idx == NoBlock) {
            for (u32 i = blk.begin_index; i <= blk.end_index && i < insts.size(); ++i) {
                if (info.skip_inst[i] == 0 && WritesExec(insts[i])) {
                    if (stats != nullptr) {
                        ++stats->rejected_exec_unbalanced;
                    }
                    return;
                }
            }
            if (blk.cond == BranchCond::ExecZero || blk.cond == BranchCond::ExecNonZero) {
                if (stats != nullptr) {
                    ++stats->rejected_exec_unbalanced;
                }
                return;
            }
            continue;
        }

        if (blk.succ.size() != 2 ||
            (blk.cond != BranchCond::ExecZero && blk.cond != BranchCond::ExecNonZero &&
             blk.cond != BranchCond::CondZero && blk.cond != BranchCond::CondNonZero)) {
            if (stats != nullptr) {
                ++stats->rejected_shape;
            }
            return;
        }

        const FlowInst& ein = insts[exec_idx];
        const bool is_zero_branch =
            blk.cond == BranchCond::ExecZero || blk.cond == BranchCond::CondZero;
        const u32 exit_target = is_zero_branch ? blk.succ[0].target : blk.succ[1].target;
        if (exit_target != merge) {
            if (stats != nullptr) {
                ++stats->rejected_shape;
            }
            return;
        }
        for (const u32 v : inter_vecs) {
            if (VecRegMayBeLiveIn(insts, cfg, {exit_target}, v)) {
                if (stats != nullptr) {
                    ++stats->rejected_shape;
                }
                return;
            }
        }

        BranchCond new_cond = BranchCond::None;
        if (ein.exec_op == ExecOpKind::AndMask && IsExecDst(ein) && ein.src_count >= 2) {
            const FlowOperand* mask_op = nullptr;
            if (IsExecSrc(ein.srcs[0]) && is_valid_mask_op(ein.srcs[1])) {
                mask_op = &ein.srcs[1];
            } else if (IsExecSrc(ein.srcs[1]) && is_valid_mask_op(ein.srcs[0])) {
                mask_op = &ein.srcs[0];
            }
            if (mask_op == nullptr || liveness.live_out[b].Test(ScalarRegMask::kCondBit)) {
                if (stats != nullptr) {
                    ++stats->rejected_exec_unbalanced;
                }
                return;
            }
            new_cond = is_zero_branch ? BranchCond::LaneFalse : BranchCond::LaneTrue;
        } else if (ein.exec_op == ExecOpKind::AndNotMask && IsExecDst(ein) && ein.src_count >= 2 &&
                   IsExecSrc(ein.srcs[0]) && is_valid_mask_op(ein.srcs[1]) &&
                   !liveness.live_out[b].Test(ScalarRegMask::kCondBit)) {
            new_cond = is_zero_branch ? BranchCond::LaneTrue : BranchCond::LaneFalse;
        } else if (IsCmpx(ein) &&
                   (ein.dst.kind == FlowOpKind::None || ein.dst.kind == FlowOpKind::Exec) &&
                   (blk.cond == BranchCond::ExecZero || blk.cond == BranchCond::ExecNonZero)) {
            new_cond = (blk.cond == BranchCond::ExecZero) ? BranchCond::LaneFalse
                                                          : BranchCond::LaneTrue;
        } else {
            if (stats != nullptr) {
                ++stats->rejected_exec_unbalanced;
            }
            return;
        }

        matched_exec_insts.insert(exec_idx);
        branches.push_back(LiftedLoopBranch{b, exec_idx, new_cond});
    }

    if (branches.empty()) {
        if (stats != nullptr) {
            ++stats->rejected_shape;
        }
        return;
    }

    // Safety checks across all loop blocks (ignoring the matched EXEC-branch instructions).
    ScalarRegMask defs_in_loop{};
    bool has_wqm = false;
    bool has_implicit_sample = false;

    for (const u32 b : loop_blocks) {
        if (b >= cfg.blocks.size()) {
            continue;
        }
        const Block& blk = cfg.blocks[b];
        for (u32 i = blk.begin_index; i <= blk.end_index && i < insts.size(); ++i) {
            if (info.skip_inst[i] != 0 || matched_exec_insts.contains(i)) {
                continue;
            }
            const FlowInst& inst = insts[i];
            if (inst.is_forbidden_cross_lane) {
                if (stats != nullptr) {
                    ++stats->rejected_cross_lane;
                }
                return;
            }
            if (ReadsRawExec(inst)) {
                if (stats != nullptr) {
                    ++stats->rejected_exec_read;
                }
                return;
            }
            if (WritesExec(inst) || info.demote_inst[i] != 0) {
                if (stats != nullptr) {
                    ++stats->rejected_exec_unbalanced;
                }
                return;
            }
            if (inst.is_wqm) {
                has_wqm = true;
            }
            if (inst.is_implicit_lod_sample) {
                has_implicit_sample = true;
            }
            const ScalarRegMask& d = inst.scalar_defs;
            const ScalarRegMask& u = inst.scalar_uses;
            if (d.Test(s_save) || d.Test(s_save + 1) || u.Test(s_save) || u.Test(s_save + 1)) {
                if (stats != nullptr) {
                    ++stats->rejected_exec_unbalanced;
                }
                return;
            }
            defs_in_loop.Or(d);
        }
    }

    if (has_wqm && has_implicit_sample) {
        if (stats != nullptr) {
            ++stats->rejected_wqm_sample;
        }
        return;
    }

    for (const u32 b : loop_blocks) {
        if (b >= cfg.blocks.size()) {
            continue;
        }
        for (const Edge& edge : cfg.blocks[b].succ) {
            if (edge.target == NoBlock || edge.target >= cfg.blocks.size() ||
                loop_set.contains(edge.target)) {
                continue;
            }
            ScalarRegMask live = liveness.live_in[edge.target];
            if (edge.target == merge) {
                live.Clear(s_save);
                live.Clear(s_save + 1);
            } else if (live.Test(s_save) || live.Test(s_save + 1)) {
                if (stats != nullptr) {
                    ++stats->rejected_exec_unbalanced;
                }
                return;
            }
            if (defs_in_loop.Overlaps(live)) {
                if (stats != nullptr) {
                    ++stats->rejected_live_out_sgpr;
                }
                return;
            }
        }
    }

    for (const LiftedLoopBranch& br : branches) {
        info.block_branch_inst[br.block] = br.inst;
        info.skip_inst[br.inst] = 1;
        cfg.blocks[br.block].cond = br.cond;
    }
    if (header < info.lifted_loop_header.size()) {
        info.lifted_loop_header[header] = 1;
    }
    if (!preheader_is_if) {
        info.skip_inst[save_idx] = 1;
        info.skip_inst[restore_idx] = 1;
    }
    if (stats != nullptr) {
        ++stats->loop_lifted;
    }
}

void LiftNode(Node& node, std::span<const FlowInst> insts, Program& cfg, const Liveness& liveness,
              ExecLiftInfo& info, ExecLiftStats* stats, bool& cfg_changed, bool lift_ifs,
              bool lift_loops, u32 uniform_limit, u32 enclosing_if_header = NoBlock,
              u32 enclosing_if_merge = NoBlock) {
    if (node.kind == NodeKind::If && node.children.size() == 2 &&
        (node.cond == BranchCond::ExecZero || node.cond == BranchCond::CondZero) &&
        IsEmptyArm(node.children[0])) {
        LiftNode(node.children[0], insts, cfg, liveness, info, stats, cfg_changed, lift_ifs,
                 lift_loops, uniform_limit);
        LiftNode(node.children[1], insts, cfg, liveness, info, stats, cfg_changed, lift_ifs,
                 lift_loops, uniform_limit, node.block, node.merge);
    } else {
        for (Node& child : node.children) {
            LiftNode(child, insts, cfg, liveness, info, stats, cfg_changed, lift_ifs, lift_loops,
                     uniform_limit);
        }
    }
    if (node.kind == NodeKind::Loop && lift_loops) {
        LiftLoop(node, insts, cfg, liveness, info, stats, lift_ifs, uniform_limit,
                 enclosing_if_header, enclosing_if_merge);
        return;
    }
    if (!lift_ifs) {
        return;
    }
    if (node.kind == NodeKind::Sequence) {
        // Recognize sibling fallthrough if/else:
        // [k]: If(header, merge=else_hdr, taken=empty, fallthrough=then_body)
        // [k+1]: Block(else_hdr)
        // [k+2]: If(else_hdr, merge=merge, taken=empty, fallthrough=else_body)
        for (size_t k = 0; k + 2 < node.children.size(); ++k) {
            Node& first_if = node.children[k];
            Node& else_blk = node.children[k + 1];
            Node& second_if = node.children[k + 2];
            if (first_if.kind != NodeKind::If || first_if.children.size() != 2 ||
                (first_if.cond != BranchCond::ExecZero && first_if.cond != BranchCond::CondZero) ||
                !IsEmptyArm(first_if.children[0])) {
                continue;
            }
            const u32 header = first_if.block;
            const u32 else_hdr = first_if.merge;
            if (header >= cfg.blocks.size() || else_hdr >= cfg.blocks.size() ||
                cfg.blocks[header].succ.size() != 2) {
                continue;
            }
            std::vector<u32> taken_entries{else_hdr};
            u32 s_save = 0;
            const u32 saveexec_idx = FindSaveExecInHeader(insts, cfg, cfg.blocks[header], info,
                                                          taken_entries, uniform_limit, s_save);
            if (saveexec_idx == NoBlock) {
                continue;
            }
            u32 xor_idx = NoBlock;
            if (!MatchSiblingElseHeader(else_blk, second_if, insts, cfg, header, else_hdr,
                                        s_save, info, xor_idx)) {
                continue;
            }
            std::vector<u32> then_blocks;
            CollectNodeBlocks(first_if.children[1], then_blocks);
            bool external_pred = false;
            for (const u32 p : cfg.blocks[else_hdr].pred) {
                if (p != header &&
                    std::find(then_blocks.begin(), then_blocks.end(), p) == then_blocks.end()) {
                    external_pred = true;
                    break;
                }
            }
            if (external_pred) {
                continue;
            }
            const u32 merge = second_if.merge;
            if (stats != nullptr) {
                ++stats->if_candidates;
            }
            u32 restore_idx = NoBlock;
            if (merge != NoBlock && merge < cfg.blocks.size()) {
                if (!FindRestoreInMerge(insts, cfg.blocks[merge], s_save, info, restore_idx)) {
                    if (stats != nullptr) {
                        ++stats->rejected_shape;
                    }
                    continue;
                }
                if (SavedMaskLiveAfterMerge(insts, cfg.blocks[merge], restore_idx, s_save,
                                            liveness, merge)) {
                    if (stats != nullptr) {
                        ++stats->rejected_exec_unbalanced;
                    }
                    continue;
                }
            }
            std::vector<u32> else_blocks{else_hdr};
            CollectNodeBlocks(second_if.children[1], else_blocks);
            bool has_wqm = false;
            bool has_implicit_sample = false;
            if (!CheckBranchSafety(insts, cfg, liveness, then_blocks, s_save, merge, info, stats,
                                   has_wqm, has_implicit_sample) ||
                !CheckBranchSafety(insts, cfg, liveness, else_blocks, s_save, merge, info, stats,
                                   has_wqm, has_implicit_sample, xor_idx)) {
                continue;
            }
            if (has_wqm && has_implicit_sample) {
                if (stats != nullptr) {
                    ++stats->rejected_wqm_sample;
                }
                continue;
            }

            info.skip_inst[saveexec_idx] = 1;
            info.skip_inst[xor_idx] = 1;
            if (restore_idx != NoBlock) {
                info.skip_inst[restore_idx] = 1;
            }
            info.block_branch_inst[header] = saveexec_idx;
            cfg.blocks[header].cond = BranchCond::LaneFalse;
            first_if.cond = BranchCond::LaneFalse;
            first_if.merge = merge;

            for (const u32 tb : then_blocks) {
                if (tb >= cfg.blocks.size()) {
                    continue;
                }
                for (Edge& e : cfg.blocks[tb].succ) {
                    if (e.target == else_hdr) {
                        e.target = merge;
                        auto& eh_preds = cfg.blocks[else_hdr].pred;
                        eh_preds.erase(std::remove(eh_preds.begin(), eh_preds.end(), tb),
                                       eh_preds.end());
                        if (merge < cfg.blocks.size()) {
                            cfg.blocks[merge].pred.push_back(tb);
                        }
                    }
                }
            }

            Block& eh = cfg.blocks[else_hdr];
            const Edge fallthrough = eh.succ[1];
            eh.cond = BranchCond::None;
            eh.succ.clear();
            eh.succ.push_back(Edge{fallthrough.target, EdgeKind::Taken, false});
            if (merge < cfg.blocks.size() && fallthrough.target != merge) {
                auto& m_preds = cfg.blocks[merge].pred;
                m_preds.erase(std::remove(m_preds.begin(), m_preds.end(), else_hdr), m_preds.end());
            }

            Node else_arm{NodeKind::Sequence};
            else_arm.children.push_back(std::move(else_blk));
            else_arm.children.push_back(std::move(second_if.children[1]));
            first_if.children[0] = std::move(else_arm);
            node.children.erase(node.children.begin() + ptrdiff_t(k + 1),
                                node.children.begin() + ptrdiff_t(k + 3));
            cfg_changed = true;
            if (stats != nullptr) {
                ++stats->if_else_lifted;
            }
        }
    }
    if (node.kind != NodeKind::If || node.block >= cfg.blocks.size() ||
        node.children.size() != 2) {
        return;
    }
    if (node.cond != BranchCond::ExecZero && node.cond != BranchCond::ExecNonZero &&
        node.cond != BranchCond::CondZero) {
        return;
    }
    if (stats != nullptr) {
        ++stats->if_candidates;
    }

    const u32 header = node.block;
    const u32 merge = node.merge;
    if (cfg.blocks[header].succ.size() != 2) {
        if (stats != nullptr) {
            ++stats->rejected_shape;
        }
        return;
    }

    std::vector<u32> taken_blocks;
    if (node.cond == BranchCond::ExecZero || node.cond == BranchCond::CondZero) {
        CollectNodeBlocks(node.children[0], taken_blocks);
        if (merge < cfg.blocks.size()) {
            taken_blocks.push_back(merge);
        }
    } else {
        CollectNodeBlocks(node.children[1], taken_blocks);
        if (merge < cfg.blocks.size()) {
            taken_blocks.push_back(merge);
        }
    }

    u32 s_save = 0;
    const u32 saveexec_idx = FindSaveExecInHeader(insts, cfg, cfg.blocks[header], info,
                                                  taken_blocks, uniform_limit, s_save);
    if (saveexec_idx == NoBlock) {
        if (stats != nullptr) {
            ++stats->rejected_shape;
        }
        return;
    }

    bool is_if_else = false;
    u32 else_hdr = NoBlock;
    u32 xor_idx = NoBlock;
    const Node* then_node = nullptr;
    const Node* else_node = nullptr;

    if (node.cond == BranchCond::ExecZero || node.cond == BranchCond::CondZero) {
        then_node = &node.children[1];
        if (!IsEmptyArm(node.children[0])) {
            if (MatchElseHeader(node.children[0], insts, cfg, merge, header, s_save, info, else_hdr,
                                xor_idx)) {
                is_if_else = true;
                else_node = &node.children[0].children[1].children[1];
            } else {
                if (stats != nullptr) {
                    ++stats->rejected_shape;
                }
                return;
            }
        }
    } else {
        if (!IsEmptyArm(node.children[1])) {
            if (stats != nullptr) {
                ++stats->rejected_shape;
            }
            return;
        }
        then_node = &node.children[0];
    }

    u32 restore_idx = NoBlock;
    if (merge != NoBlock && merge < cfg.blocks.size()) {
        if (!FindRestoreInMerge(insts, cfg.blocks[merge], s_save, info, restore_idx)) {
            if (stats != nullptr) {
                ++stats->rejected_shape;
            }
            return;
        }
        if (SavedMaskLiveAfterMerge(insts, cfg.blocks[merge], restore_idx, s_save, liveness,
                                    merge)) {
            if (stats != nullptr) {
                ++stats->rejected_exec_unbalanced;
            }
            return;
        }
    }

    std::vector<u32> then_blocks;
    CollectNodeBlocks(*then_node, then_blocks);
    std::vector<u32> else_blocks;
    if (is_if_else) {
        CollectNodeBlocks(*else_node, else_blocks);
    }

    bool has_wqm = false;
    bool has_implicit_sample = false;
    if (!CheckBranchSafety(insts, cfg, liveness, then_blocks, s_save, merge, info, stats, has_wqm,
                           has_implicit_sample)) {
        return;
    }
    if (is_if_else &&
        !CheckBranchSafety(insts, cfg, liveness, else_blocks, s_save, merge, info, stats, has_wqm,
                           has_implicit_sample)) {
        return;
    }
    if (has_wqm && has_implicit_sample) {
        if (stats != nullptr) {
            ++stats->rejected_wqm_sample;
        }
        return;
    }

    info.skip_inst[saveexec_idx] = 1;
    if (restore_idx != NoBlock) {
        info.skip_inst[restore_idx] = 1;
    }
    info.block_branch_inst[header] = saveexec_idx;
    const BranchCond lifted_cond =
        node.cond == BranchCond::ExecNonZero ? BranchCond::LaneTrue : BranchCond::LaneFalse;
    cfg.blocks[header].cond = lifted_cond;
    node.cond = lifted_cond;

    if (is_if_else) {
        info.skip_inst[xor_idx] = 1;
        Block& eh = cfg.blocks[else_hdr];
        const Edge fallthrough = eh.succ[1];
        eh.cond = BranchCond::None;
        eh.succ.clear();
        eh.succ.push_back(Edge{fallthrough.target, EdgeKind::Taken, false});
        if (merge < cfg.blocks.size() && fallthrough.target != merge) {
            auto& preds = cfg.blocks[merge].pred;
            preds.erase(std::remove(preds.begin(), preds.end(), else_hdr), preds.end());
        }
        Node else_body = std::move(node.children[0].children[1].children[1]);
        node.children[0].children[1] = std::move(else_body);
        cfg_changed = true;
        if (stats != nullptr) {
            ++stats->if_else_lifted;
        }
    } else if (stats != nullptr) {
        ++stats->if_lifted;
    }
}

bool HasFragmentExport(std::span<const FlowInst> insts) {
    for (const FlowInst& inst : insts) {
        if (inst.is_fragment_export) {
            return true;
        }
    }
    return false;
}

bool IsPureKillBlock(std::span<const FlowInst> insts, const Block& blk) {
    if (!blk.succ.empty()) {
        return false;
    }
    for (u32 i = blk.begin_index; i <= blk.end_index && i < insts.size(); ++i) {
        const FlowInst& inst = insts[i];
        if (inst.is_nop_or_wait || inst.kind == FlowKind::EndProgram || inst.is_null_export) {
            continue;
        }
        return false;
    }
    return true;
}

bool IsTopLevelKillWrite(const FlowInst& inst) {
    if (IsCmpx(inst)) {
        return inst.dst.kind == FlowOpKind::None || inst.dst.kind == FlowOpKind::Exec;
    }
    return (inst.exec_op == ExecOpKind::AndMask || inst.exec_op == ExecOpKind::AndNotMask) &&
           IsExecDst(inst) && inst.src_count >= 2 && IsExecSrc(inst.srcs[0]);
}

bool RemoveKillBranchInTree(Node& node, u32 block_id) {
    for (size_t i = 0; i < node.children.size(); ++i) {
        Node& child = node.children[i];
        if (child.kind == NodeKind::If && child.block == block_id && child.children.size() == 2) {
            Node kept = std::move(child.children[1]);
            child = std::move(kept);
            return true;
        }
        if (RemoveKillBranchInTree(child, block_id)) {
            return true;
        }
    }
    return false;
}

bool SubsequentHelperLanesSafe(std::span<const FlowInst> insts, const Program& cfg, u32 start_block,
                                 u32 after_inst, const ExecLiftInfo& info) {
    std::vector<u8> visited(cfg.blocks.size(), 0);
    std::vector<u32> work{start_block};
    visited[start_block] = 1;
    while (!work.empty()) {
        const u32 b = work.back();
        work.pop_back();
        const Block& blk = cfg.blocks[b];
        const u32 begin = (b == start_block) ? (after_inst + 1) : blk.begin_index;
        for (u32 i = begin; i <= blk.end_index && i < insts.size(); ++i) {
            if (info.skip_inst[i] != 0) {
                continue;
            }
            const FlowInst& inst = insts[i];
            const bool is_carry_branch =
                inst.kind == FlowKind::CondBranch &&
                (inst.branch_cond == BranchCond::CarryZero ||
                 inst.branch_cond == BranchCond::CarryNonZero);
            if (inst.is_forbidden_cross_lane || ReadsRawExec(inst) || is_carry_branch ||
                inst.reads_active_mask_count) {
                return false;
            }
        }
        for (const Edge& e : blk.succ) {
            if (e.target < cfg.blocks.size() && visited[e.target] == 0) {
                visited[e.target] = 1;
                work.push_back(e.target);
            }
        }
    }
    return true;
}

bool LiftEarlyDemotes(std::span<const FlowInst> insts, Program& cfg, const LoopInfo& loops,
                      Tree& tree, const Liveness& liveness, ExecLiftInfo& info,
                      ExecLiftStats* stats) {
    if (!HasFragmentExport(insts)) {
        return false;
    }
    // Never lift demote if EXEC is ever restored in the program (conservative against restore
    // reviving killed lanes).
    for (u32 i = 0; i < insts.size(); ++i) {
        if (info.skip_inst[i] != 0) {
            continue;
        }
        const FlowInst& inst = insts[i];
        if (IsSaveExec(inst)) {
            return false;
        }
        if ((inst.exec_op == ExecOpKind::OrRestore || inst.exec_op == ExecOpKind::MovRestore) &&
            IsExecDst(inst)) {
            return false;
        }
    }

    bool demote_cfg_changed = false;
    for (u32 b = 0; b < cfg.blocks.size(); ++b) {
        if (!cfg.IsReachable(b) || loops.IsHeader(b)) {
            continue;
        }
        Block& blk = cfg.blocks[b];
        bool pred_divergent = false;
        for (const u32 p : blk.pred) {
            if (p < cfg.blocks.size() && cfg.blocks[p].divergent) {
                pred_divergent = true;
                break;
            }
        }
        if (pred_divergent) {
            continue;
        }

        u32 kill_idx = NoBlock;
        bool valid = true;
        for (u32 i = blk.begin_index; i <= blk.end_index && i < insts.size(); ++i) {
            if (info.skip_inst[i] != 0) {
                continue;
            }
            const FlowInst& inst = insts[i];
            if (WritesExec(inst)) {
                if (kill_idx != NoBlock || !IsTopLevelKillWrite(inst)) {
                    valid = false;
                    break;
                }
                kill_idx = i;
            } else if (kill_idx != NoBlock && ReadsRawExec(inst)) {
                valid = false;
                break;
            }
        }
        if (!valid || kill_idx == NoBlock) {
            continue;
        }
        // If scalar AND/ANDN2 writes condition flag, ensure it is not live out of this block.
        if (!IsCmpx(insts[kill_idx]) && liveness.live_out[b].Test(ScalarRegMask::kCondBit)) {
            continue;
        }
        if (!SubsequentHelperLanesSafe(insts, cfg, b, kill_idx, info)) {
            continue;
        }

        if (blk.cond == BranchCond::ExecZero && blk.succ.size() == 2) {
            const u32 kill_target = blk.succ[0].target;
            const u32 keep_target = blk.succ[1].target;
            if (kill_target >= cfg.blocks.size() || !IsPureKillBlock(insts, cfg.blocks[kill_target]) ||
                cfg.blocks[kill_target].pred.size() != 1) {
                continue;
            }
            if (!RemoveKillBranchInTree(tree.root, b)) {
                continue;
            }
            info.demote_inst[kill_idx] = 1;
            blk.cond = BranchCond::None;
            blk.succ.clear();
            blk.succ.push_back(Edge{keep_target, EdgeKind::Taken, false});
            cfg.blocks[kill_target].pred.clear();
            cfg.blocks[kill_target].unreachable = true;
            ++cfg.unreachable_blocks;
            demote_cfg_changed = true;
            if (stats != nullptr) {
                ++stats->demote_lifted;
            }
        } else if (blk.cond != BranchCond::ExecZero && blk.cond != BranchCond::ExecNonZero) {
            info.demote_inst[kill_idx] = 1;
            if (stats != nullptr) {
                ++stats->demote_lifted;
            }
        }
    }
    return demote_cfg_changed;
}

} // namespace

void LiftStructuredExec(std::span<const FlowInst> insts, Program& cfg, Dominators& dominators,
                        const LoopInfo& loops, Tree& tree, ExecLiftInfo& out,
                        ExecLiftStats* stats, bool lift_ifs, bool lift_loops,
                        const Ir::RegisterModel* reg_model) {
    out.skip_inst.assign(insts.size(), 0);
    out.demote_inst.assign(insts.size(), 0);
    out.block_branch_inst.assign(cfg.blocks.size(), NoBlock);
    out.lifted_loop_header.assign(cfg.blocks.size(), 0);
    if (tree.fallback) {
        return;
    }

    const u32 uniform_limit = UniformRegLimit(reg_model);
    const Liveness liveness = ComputeScalarLiveness(insts, cfg);
    bool cfg_changed = false;
    LiftNode(tree.root, insts, cfg, liveness, out, stats, cfg_changed, lift_ifs, lift_loops,
             uniform_limit);
    if (cfg_changed) {
        (void)ComputeDominators(cfg, dominators);
    }
    AnalyzeExec(insts, cfg, nullptr, out.skip_inst, out.demote_inst);
    if (lift_ifs && LiftEarlyDemotes(insts, cfg, loops, tree, liveness, out, stats)) {
        (void)ComputeDominators(cfg, dominators);
    }
    AnalyzeExec(insts, cfg, nullptr, out.skip_inst, out.demote_inst);
}

} // namespace GcnV2::Cfg