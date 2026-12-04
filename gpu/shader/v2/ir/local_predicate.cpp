// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "shader/v2/ir/local_predicate.h"

#include <algorithm>
#include <unordered_map>
#include <vector>

#include "shader/v2/host.h"
#include "shader/v2/ir/op.h"
#include "shader/v2/ir/uses.h"

namespace GcnV2::Ir {

namespace {

enum class SeedKind : u8 {
    None,
    EntryExec,
    ConstZero,
    ConstAllOnes,
    Ballot,
    HalfLo,
    HalfHi,
    Combinator,
    Phi,
};

bool IsEntryExec(const Program& program, u32 value_id) noexcept {
    if (value_id >= program.values.size()) {
        return false;
    }
    const ValueInfo& val = program.values[value_id];
    return val.kind == ValueKind::Entry && val.var != NoVar && program.IsExecVar(val.var);
}

const Inst* DefiningInst(const Program& program, u32 value_id) noexcept {
    if (value_id >= program.values.size()) {
        return nullptr;
    }
    const ValueInfo& val = program.values[value_id];
    if (val.kind != ValueKind::Inst || val.block >= program.blocks.size()) {
        return nullptr;
    }
    const Block& block = program.blocks[val.block];
    if (val.index >= block.insts.size()) {
        return nullptr;
    }
    const Inst& inst = block.insts[val.index];
    return inst.op == Op::Nop ? nullptr : &inst;
}

bool IsConstMask(const Program& program, u32 value_id, bool& bit_out) noexcept {
    const Inst* inst = DefiningInst(program, value_id);
    if (inst == nullptr || inst->type != Type::B64) {
        return false;
    }
    if (inst->op == Op::Const) {
        if (inst->imm == 0) {
            bit_out = false;
            return true;
        }
        return false;
    }
    if (inst->op == Op::Make64) {
        const auto args = program.Args(*inst);
        if (args.size() != 2) {
            return false;
        }
        const Inst* lo = DefiningInst(program, args[0]);
        const Inst* hi = DefiningInst(program, args[1]);
        if (lo == nullptr || hi == nullptr || lo->op != Op::Const || hi->op != Op::Const) {
            return false;
        }
        if (lo->imm == 0 && hi->imm == 0) {
            bit_out = false;
            return true;
        }
        if (lo->imm == ~u32{0} && hi->imm == ~u32{0}) {
            bit_out = true;
            return true;
        }
    }
    return false;
}

bool IsMaskCombinatorOp(Op op) noexcept {
    switch (op) {
    case Op::And:
    case Op::Or:
    case Op::Xor:
    case Op::Not:
    case Op::Copy:
    case Op::Bitcast:
        return true;
    default:
        return false;
    }
}

/// If `p` is `And(cond, LaneMask(entry_exec))` (in either operand order) in a non-divergent
/// block, returns `cond` and records the bypassed `And` and `LaneMask` result value ids.
u32 UnwrapEntryExecMask(const Program& program, u32 pred_id, bool block_divergent,
                        u32& bypassed_and, u32& bypassed_lane_mask) noexcept {
    bypassed_and = NoValue;
    bypassed_lane_mask = NoValue;
    if (block_divergent) {
        return pred_id;
    }
    const Inst* and_inst = DefiningInst(program, pred_id);
    if (and_inst == nullptr || and_inst->op != Op::And || and_inst->type != Type::U1) {
        return pred_id;
    }
    const auto args = program.Args(*and_inst);
    if (args.size() != 2) {
        return pred_id;
    }
    for (u32 slot = 0; slot < 2; ++slot) {
        const Inst* lm = DefiningInst(program, args[slot]);
        if (lm == nullptr || lm->op != Op::LaneMask) {
            continue;
        }
        const auto lm_args = program.Args(*lm);
        if (lm_args.size() == 1 && IsEntryExec(program, lm_args[0])) {
            bypassed_and = pred_id;
            bypassed_lane_mask = args[slot];
            return args[1 - slot];
        }
    }
    return pred_id;
}

void MarkScopedImplicitVarLiveness(const Program& program,
                                   const std::vector<std::vector<u32>>& succ_ir,
                                   const std::vector<u32>& idom_ir,
                                   const std::vector<u8>& reads_at_end, bool is_carry,
                                   std::vector<u8>& out_live_values) {
    const u32 num_blocks = u32(program.blocks.size());
    const size_t num_values = program.values.size();
    const auto matches_var = [&](u32 var) noexcept {
        return var != NoVar && (is_carry ? program.IsCarryVar(var) : program.IsExecVar(var));
    };

    std::vector<u32> last_def(num_blocks, NoValue);
    for (u32 b = 0; b < num_blocks; ++b) {
        const Block& blk = program.blocks[b];
        for (auto it = blk.insts.rbegin(); it != blk.insts.rend(); ++it) {
            if (it->op == Op::Nop || it->result >= num_values) {
                continue;
            }
            if (matches_var(program.values[it->result].var)) {
                last_def[b] = it->result;
                break;
            }
        }
        if (last_def[b] == NoValue) {
            for (const Phi& phi : blk.phis) {
                if (phi.result < num_values &&
                    (matches_var(phi.var) || matches_var(program.values[phi.result].var))) {
                    last_def[b] = phi.result;
                    break;
                }
            }
        }
    }

    std::vector<u8> live_in(num_blocks, 0);
    std::vector<u8> live_out(num_blocks, 0);
    bool fp_changed = true;
    while (fp_changed) {
        fp_changed = false;
        for (u32 b = num_blocks; b-- > 0;) {
            u8 out = 0;
            for (const u32 s : succ_ir[b]) {
                if (live_in[s] != 0) {
                    out = 1;
                    break;
                }
            }
            const u8 need_end = (reads_at_end[b] != 0 || out != 0) ? 1 : 0;
            const u8 in = (last_def[b] == NoValue && need_end != 0) ? 1 : 0;
            if (out != live_out[b] || in != live_in[b]) {
                live_out[b] = out;
                live_in[b] = in;
                fp_changed = true;
            }
        }
    }

    for (u32 b = 0; b < num_blocks; ++b) {
        if (last_def[b] != NoValue && (reads_at_end[b] != 0 || live_out[b] != 0)) {
            out_live_values[last_def[b]] = 1;
        }
        // Protect the nearest dominating definition when an implicit branch block has no local
        // definition/Phi (matching Builder::BranchCondition's dominator walk on un-Phi'd IR).
        if (reads_at_end[b] != 0 && last_def[b] == NoValue && b < idom_ir.size()) {
            u32 cur = idom_ir[b];
            for (u32 guard = 0; guard <= num_blocks && cur < num_blocks; ++guard) {
                if (last_def[cur] != NoValue) {
                    out_live_values[last_def[cur]] = 1;
                    break;
                }
                const u32 next = idom_ir[cur];
                if (next == cur || next == NoBlock) {
                    break;
                }
                cur = next;
            }
        }
    }
}

} // namespace

void EliminateLocalBallots(Program& program) {
    if (program.blocks.empty() || program.values.empty()) {
        return;
    }

    const size_t num_values = program.values.size();
    const u32 num_blocks = u32(program.blocks.size());
    std::vector<SeedKind> kind(num_values, SeedKind::None);

    const bool ssa_opt_enabled = !V2EnvOff("BB_V2_SSA_OPT");
    const bool scoped_local_ballot = V2EnvOn("BB_V2_SCOPED_LOCAL_BALLOT");

    bool has_vcc_branch = false;
    bool has_exec_branch = false;
    std::vector<u8> vcc_branch_at_end(num_blocks, 0);
    std::vector<u8> exec_branch_at_end(num_blocks, 0);
    for (u32 b = 0; b < num_blocks; ++b) {
        const Block& block = program.blocks[b];
        if (block.branch_cond != NoValue && ssa_opt_enabled) {
            continue;
        }
        if (block.cond == Cfg::BranchCond::Vccz || block.cond == Cfg::BranchCond::Vccnz) {
            has_vcc_branch = true;
            vcc_branch_at_end[b] = 1;
        } else if (block.cond == Cfg::BranchCond::Execz ||
                   block.cond == Cfg::BranchCond::Execnz) {
            has_exec_branch = true;
            exec_branch_at_end[b] = 1;
        }
    }

    std::vector<u8> scoped_implicit_live;
    if (scoped_local_ballot && (has_vcc_branch || has_exec_branch)) {
        scoped_implicit_live.assign(num_values, 0);
        std::unordered_map<u32, u32> cfg_to_ir;
        cfg_to_ir.reserve(num_blocks);
        for (u32 i = 0; i < num_blocks; ++i) {
            if (program.blocks[i].cfg_block != NoBlock) {
                cfg_to_ir[program.blocks[i].cfg_block] = i;
            }
        }
        std::vector<std::vector<u32>> succ_ir(num_blocks);
        std::vector<std::vector<u32>> pred_ir(num_blocks);
        for (u32 b = 0; b < num_blocks; ++b) {
            for (const Cfg::Edge& e : program.blocks[b].succ) {
                u32 dst = NoBlock;
                if (e.target < program.block_of_cfg.size() &&
                    program.block_of_cfg[e.target] < num_blocks) {
                    dst = program.block_of_cfg[e.target];
                } else if (const auto it = cfg_to_ir.find(e.target); it != cfg_to_ir.end()) {
                    dst = it->second;
                } else if (program.blocks[b].cfg_block == NoBlock && e.target < num_blocks) {
                    dst = e.target;
                }
                if (dst < num_blocks &&
                    std::find(succ_ir[b].begin(), succ_ir[b].end(), dst) == succ_ir[b].end()) {
                    succ_ir[b].push_back(dst);
                    pred_ir[dst].push_back(b);
                }
            }
        }

        // Compute immediate dominators on reachable IR blocks from entry 0.
        std::vector<u8> reachable(num_blocks, 0);
        std::vector<u32> postorder;
        postorder.reserve(num_blocks);
        struct Frame {
            u32 node;
            size_t idx;
        };
        std::vector<Frame> dfs{{0u, 0u}};
        reachable[0] = 1;
        while (!dfs.empty()) {
            Frame& top = dfs.back();
            if (top.idx < succ_ir[top.node].size()) {
                const u32 nxt = succ_ir[top.node][top.idx++];
                if (!reachable[nxt]) {
                    reachable[nxt] = 1;
                    dfs.push_back({nxt, 0u});
                }
            } else {
                postorder.push_back(top.node);
                dfs.pop_back();
            }
        }
        std::vector<u32> rpo(postorder.rbegin(), postorder.rend());
        std::vector<u32> rpo_rank(num_blocks, NoBlock);
        for (u32 i = 0; i < rpo.size(); ++i) {
            rpo_rank[rpo[i]] = i;
        }
        std::vector<u32> idom_ir(num_blocks, NoBlock);
        idom_ir[0] = 0;
        const auto intersect = [&](u32 b1, u32 b2) {
            while (b1 != b2) {
                while (rpo_rank[b1] > rpo_rank[b2]) {
                    b1 = idom_ir[b1];
                }
                while (rpo_rank[b2] > rpo_rank[b1]) {
                    b2 = idom_ir[b2];
                }
            }
            return b1;
        };
        bool dom_changed = true;
        while (dom_changed) {
            dom_changed = false;
            for (size_t i = 1; i < rpo.size(); ++i) {
                const u32 b = rpo[i];
                u32 new_idom = NoBlock;
                for (const u32 p : pred_ir[b]) {
                    if (!reachable[p] || idom_ir[p] == NoBlock) {
                        continue;
                    }
                    new_idom = new_idom == NoBlock ? p : intersect(p, new_idom);
                }
                if (new_idom != NoBlock && idom_ir[b] != new_idom) {
                    idom_ir[b] = new_idom;
                    dom_changed = true;
                }
            }
        }

        if (has_vcc_branch) {
            MarkScopedImplicitVarLiveness(program, succ_ir, idom_ir, vcc_branch_at_end,
                                          /*is_carry=*/true, scoped_implicit_live);
        }
        if (has_exec_branch) {
            MarkScopedImplicitVarLiveness(program, succ_ir, idom_ir, exec_branch_at_end,
                                          /*is_carry=*/false, scoped_implicit_live);
        }
    }

    const auto implicit_branch_reader = [&](u32 id) -> bool {
        if (id >= num_values) {
            return false;
        }
        const ValueInfo& val = program.values[id];
        if (val.var == NoVar || val.kind == ValueKind::Entry) {
            return false;
        }
        if (scoped_local_ballot) {
            return id < scoped_implicit_live.size() && scoped_implicit_live[id] != 0;
        }
        return (has_vcc_branch && program.IsCarryVar(val.var)) ||
               (has_exec_branch && program.IsExecVar(val.var));
    };

    for (u32 id = 0; id < num_values; ++id) {
        if (IsEntryExec(program, id)) {
            kind[id] = SeedKind::EntryExec;
            continue;
        }
        bool bit = false;
        if (IsConstMask(program, id, bit)) {
            kind[id] = bit ? SeedKind::ConstAllOnes : SeedKind::ConstZero;
            continue;
        }
        if (implicit_branch_reader(id)) {
            continue;
        }
        const Inst* inst = DefiningInst(program, id);
        if (inst != nullptr && inst->op == Op::Ballot && inst->type == Type::B64 &&
            program.Args(*inst).size() == 1) {
            kind[id] = SeedKind::Ballot;
        }
    }

    // Forward fixed point: discover combinators and B64 Phis whose inputs are all candidates.
    bool changed = true;
    while (changed) {
        changed = false;
        for (const Block& block : program.blocks) {
            for (const Phi& phi : block.phis) {
                if (phi.result >= num_values || kind[phi.result] != SeedKind::None ||
                    phi.type != Type::B64 || implicit_branch_reader(phi.result)) {
                    continue;
                }
                const auto incoming = program.Incoming(phi);
                bool has_candidate = false;
                bool all_ok = true;
                for (const u32 inc : incoming) {
                    if (inc == NoValue) {
                        continue;
                    }
                    if (inc >= num_values || kind[inc] == SeedKind::None) {
                        all_ok = false;
                        break;
                    }
                    has_candidate = true;
                }
                if (has_candidate && all_ok) {
                    kind[phi.result] = SeedKind::Phi;
                    changed = true;
                }
            }
            for (const Inst& inst : block.insts) {
                if (inst.op == Op::Nop || inst.result >= num_values ||
                    kind[inst.result] != SeedKind::None || implicit_branch_reader(inst.result)) {
                    continue;
                }
                const auto args = program.Args(inst);
                if (args.empty()) {
                    continue;
                }
                if ((inst.op == Op::Lo32 || inst.op == Op::Hi32) && inst.type == Type::B32 &&
                    args.size() == 1 && args[0] < num_values && kind[args[0]] != SeedKind::None) {
                    kind[inst.result] = inst.op == Op::Lo32 ? SeedKind::HalfLo : SeedKind::HalfHi;
                    changed = true;
                    continue;
                }
                if (inst.op == Op::Make64 && inst.type == Type::B64 && args.size() == 2) {
                    const Inst* lo = DefiningInst(program, args[0]);
                    const Inst* hi = DefiningInst(program, args[1]);
                    if (lo != nullptr && hi != nullptr && lo->op == Op::Lo32 &&
                        hi->op == Op::Hi32 && kind[args[0]] == SeedKind::HalfLo &&
                        kind[args[1]] == SeedKind::HalfHi) {
                        const auto lo_args = program.Args(*lo);
                        const auto hi_args = program.Args(*hi);
                        if (lo_args.size() == 1 && hi_args.size() == 1 &&
                            lo_args[0] == hi_args[0] && lo_args[0] < num_values &&
                            kind[lo_args[0]] != SeedKind::None) {
                            kind[inst.result] = SeedKind::Combinator;
                            changed = true;
                            continue;
                        }
                    }
                }
                if (inst.type != Type::B64 || !IsMaskCombinatorOp(inst.op)) {
                    continue;
                }
                bool all_ok = true;
                for (const u32 arg : args) {
                    if (arg >= num_values || kind[arg] == SeedKind::None) {
                        all_ok = false;
                        break;
                    }
                }
                if (all_ok) {
                    kind[inst.result] = SeedKind::Combinator;
                    changed = true;
                }
            }
        }
    }

    const UseIndex uses = BuildUses(program);

    const auto is_eliminable = [&](u32 id) -> bool {
        return id < num_values &&
                (kind[id] == SeedKind::Ballot || kind[id] == SeedKind::HalfLo ||
                 kind[id] == SeedKind::HalfHi || kind[id] == SeedKind::Combinator ||
                 kind[id] == SeedKind::Phi);
    };

    const auto is_local_use = [&](const Use& use) -> bool {
        if (use.block >= program.blocks.size()) {
            return false;
        }
        const Block& block = program.blocks[use.block];
        if (use.kind == UseKind::Branch) {
            return false;
        }
        if (use.kind == UseKind::Phi) {
            if (use.index >= block.phis.size()) {
                return false;
            }
            const u32 res = block.phis[use.index].result;
            if (res < num_values && !uses.HasUses(res) && !implicit_branch_reader(res)) {
                return true;
            }
            return res < num_values && kind[res] == SeedKind::Phi;
        }
        if (use.index >= block.insts.size()) {
            return false;
        }
        const Inst& user = block.insts[use.index];
        if (user.op == Op::Nop) {
            return true;
        }
        if (user.op == Op::LaneMask) {
            return use.arg == 0;
        }
        if (user.op == Op::LaneSelect) {
            return use.arg == 0 && (user.flags & FlagRegionMerge) == 0;
        }
        if (user.op == Op::Lo32 || user.op == Op::Hi32) {
            return user.result < num_values &&
                   (kind[user.result] == SeedKind::HalfLo ||
                    kind[user.result] == SeedKind::HalfHi);
        }
        if (user.op == Op::Make64) {
            return user.result < num_values && kind[user.result] == SeedKind::Combinator;
        }
        if (IsMaskCombinatorOp(user.op)) {
            return user.result < num_values && kind[user.result] == SeedKind::Combinator;
        }
        if (user.op == Op::ICmp && user.result < num_values && !uses.HasUses(user.result)) {
            // Dead SCC nonzero check emitted by S_AND/OR/NOR/XOR/NOT_B64 when SCC is unused.
            return true;
        }
        return false;
    };

    // Backward pruning: disqualify any candidate mask with a non-local consumer, propagating
    // disqualification to its operands.
    std::vector<u32> worklist;
    std::vector<u8> in_worklist(num_values, 0);
    for (u32 id = 0; id < num_values; ++id) {
        if (is_eliminable(id)) {
            worklist.push_back(id);
            in_worklist[id] = 1;
        }
    }

    while (!worklist.empty()) {
        const u32 id = worklist.back();
        worklist.pop_back();
        in_worklist[id] = 0;
        if (!is_eliminable(id)) {
            continue;
        }

        bool all_ok = true;
        for (const Use& use : uses.UsesOf(id)) {
            if (!is_local_use(use)) {
                all_ok = false;
                break;
            }
        }
        if (all_ok) {
            const ValueInfo& val = program.values[id];
            if (val.kind == ValueKind::Inst && val.block < program.blocks.size()) {
                const Inst& inst = program.blocks[val.block].insts[val.index];
                if (inst.op != Op::Ballot) {
                    for (const u32 arg : program.Args(inst)) {
                        if (arg >= num_values || kind[arg] == SeedKind::None) {
                            all_ok = false;
                            break;
                        }
                    }
                }
            } else if (val.kind == ValueKind::Phi && val.block < program.blocks.size()) {
                const Phi& phi = program.blocks[val.block].phis[val.index];
                for (const u32 inc : program.Incoming(phi)) {
                    if (inc != NoValue && (inc >= num_values || kind[inc] == SeedKind::None)) {
                        all_ok = false;
                        break;
                    }
                }
            }
        }
        if (all_ok) {
            continue;
        }

        kind[id] = SeedKind::None;
        const auto push_node = [&](u32 node_id) {
            if (is_eliminable(node_id) && !in_worklist[node_id]) {
                worklist.push_back(node_id);
                in_worklist[node_id] = 1;
            }
        };

        const ValueInfo& val = program.values[id];
        if (val.kind == ValueKind::Inst && val.block < program.blocks.size()) {
            const Inst& inst = program.blocks[val.block].insts[val.index];
            for (const u32 arg : program.Args(inst)) {
                push_node(arg);
            }
        } else if (val.kind == ValueKind::Phi && val.block < program.blocks.size()) {
            const Phi& phi = program.blocks[val.block].phis[val.index];
            for (const u32 inc : program.Incoming(phi)) {
                if (inc != NoValue) {
                    push_node(inc);
                }
            }
        }
        for (const Use& use : uses.UsesOf(id)) {
            if (use.block >= program.blocks.size()) {
                continue;
            }
            const Block& block = program.blocks[use.block];
            if (use.kind == UseKind::Phi && use.index < block.phis.size()) {
                push_node(block.phis[use.index].result);
            } else if (use.kind == UseKind::Inst && use.index < block.insts.size()) {
                push_node(block.insts[use.index].result);
            }
        }
    }

    // Check if any Ballot/Combinator/Phi survived before mutating the program.
    bool any_eliminated = false;
    for (u32 id = 0; id < num_values; ++id) {
        if (is_eliminable(id)) {
            any_eliminated = true;
            break;
        }
    }
    if (!any_eliminated) {
        return;
    }

    // Lazily materialized U1 constants (inserted at the start of entry block if needed).
    u32 const_false_id = NoValue;
    u32 const_true_id = NoValue;
    u32 prepended_consts = 0;
    std::vector<Inst> entry_consts;
    const auto get_const_u1 = [&](bool v) -> u32 {
        u32& slot = v ? const_true_id : const_false_id;
        if (slot == NoValue) {
            slot = program.AddValue(Type::U1, true, ValueKind::Inst, NoVar);
            Inst c{};
            c.op = Op::Const;
            c.type = Type::U1;
            c.uniform = true;
            c.imm = v ? 1u : 0u;
            c.result = slot;
            program.values[slot].block = 0;
            program.values[slot].index = prepended_consts++;
            entry_consts.push_back(c);
        }
        return slot;
    };

    std::vector<u32> pred(num_values, NoValue);
    std::vector<u8> touched(num_values, 0);

    // Seed EntryExec and constant masks.
    for (u32 id = 0; id < num_values; ++id) {
        if (kind[id] == SeedKind::EntryExec || kind[id] == SeedKind::ConstAllOnes) {
            // Materialize only if actually referenced by a surviving combinator/phi/consumer.
            bool used_locally = false;
            for (const Use& use : uses.UsesOf(id)) {
                if (is_local_use(use)) {
                    used_locally = true;
                    break;
                }
            }
            if (used_locally) {
                pred[id] = get_const_u1(true);
            }
        } else if (kind[id] == SeedKind::ConstZero) {
            bool used_locally = false;
            for (const Use& use : uses.UsesOf(id)) {
                if (is_local_use(use)) {
                    used_locally = true;
                    break;
                }
            }
            if (used_locally) {
                pred[id] = get_const_u1(false);
            }
        }
    }

    // Pre-assign pred[] for all self-defining Phi/Combinator nodes and Ballots first so
    // backedges in loops and Copy/Bitcast/Make64 chains resolve regardless of block order.
    for (const Block& block : program.blocks) {
        for (const Phi& phi : block.phis) {
            if (phi.result < num_values && kind[phi.result] == SeedKind::Phi) {
                pred[phi.result] = phi.result;
            }
        }
        for (const Inst& inst : block.insts) {
            if (inst.op == Op::Nop || inst.result >= num_values) {
                continue;
            }
            const SeedKind k = kind[inst.result];
            if (k == SeedKind::Ballot) {
                const auto args = program.Args(inst);
                u32 bypassed_and = NoValue;
                u32 bypassed_lm = NoValue;
                pred[inst.result] =
                    UnwrapEntryExecMask(program, args[0], block.divergent, bypassed_and, bypassed_lm);
                touched[inst.result] = 1;
                if (bypassed_and < num_values) {
                    touched[bypassed_and] = 1;
                }
                if (bypassed_lm < num_values) {
                    touched[bypassed_lm] = 1;
                }
            } else if (k == SeedKind::HalfLo || k == SeedKind::HalfHi) {
                touched[inst.result] = 1;
            } else if (k == SeedKind::Combinator) {
                if (inst.op != Op::Make64 && inst.op != Op::Copy && inst.op != Op::Bitcast) {
                    pred[inst.result] = inst.result;
                } else {
                    touched[inst.result] = 1;
                }
            }
        }
    }

    // Resolve Copy / Bitcast / Make64 aliases iteratively (handles any block/instruction order).
    bool resolved = true;
    while (resolved) {
        resolved = false;
        for (const Block& block : program.blocks) {
            for (const Inst& inst : block.insts) {
                if (inst.op == Op::Nop || inst.result >= num_values ||
                    kind[inst.result] != SeedKind::Combinator || pred[inst.result] != NoValue) {
                    continue;
                }
                const auto args = program.Args(inst);
                u32 src = NoValue;
                if (inst.op == Op::Make64) {
                    const Inst* lo = DefiningInst(program, args[0]);
                    if (lo != nullptr) {
                        src = program.Args(*lo)[0];
                    }
                } else if (inst.op == Op::Copy || inst.op == Op::Bitcast) {
                    src = args[0];
                }
                if (src < num_values && pred[src] != NoValue) {
                    pred[inst.result] = pred[src];
                    resolved = true;
                }
            }
        }
    }

    // Rewrite surviving And/Or/Xor/Not combinators in-place to Type::U1.
    for (Block& block : program.blocks) {
        for (Inst& inst : block.insts) {
            if (inst.op == Op::Nop || inst.result >= num_values ||
                kind[inst.result] != SeedKind::Combinator) {
                continue;
            }
            if (inst.op == Op::Make64 || inst.op == Op::Copy || inst.op == Op::Bitcast) {
                continue;
            }
            const auto args = program.Args(inst);
            // Mark any dead ICmp(Ne, mask, 0) consumers as touched so they become Nop.
            for (const Use& use : uses.UsesOf(inst.result)) {
                if (use.kind == UseKind::Inst && use.block < program.blocks.size() &&
                    use.index < program.blocks[use.block].insts.size()) {
                    const Inst& u = program.blocks[use.block].insts[use.index];
                    if (u.op == Op::ICmp && u.result < num_values && !uses.HasUses(u.result)) {
                        touched[u.result] = 1;
                    }
                }
            }
            bool all_uniform = true;
            std::vector<u32> new_args;
            new_args.reserve(args.size());
            for (const u32 arg : args) {
                const u32 p = arg < num_values ? pred[arg] : NoValue;
                if (p >= program.values.size()) {
                    return; // defensive guard against unresolved cycle
                }
                new_args.push_back(p);
                all_uniform &= program.values[p].uniform;
            }
            inst.type = Type::U1;
            inst.uniform = all_uniform;
            program.SetArgs(inst, new_args);
            ValueInfo& val = program.values[inst.result];
            val.type = Type::U1;
            val.uniform = all_uniform;
            val.var = NoVar;
        }
    }

    // Rewrite surviving Phis in-place to Type::U1.
    for (Block& block : program.blocks) {
        for (Phi& phi : block.phis) {
            if (phi.result >= num_values || kind[phi.result] != SeedKind::Phi) {
                continue;
            }
            const auto incoming = program.Incoming(phi);
            std::vector<u32> new_incoming;
            new_incoming.reserve(incoming.size());
            bool all_uniform = true;
            for (const u32 inc : incoming) {
                if (inc == NoValue) {
                    new_incoming.push_back(NoValue);
                } else {
                    const u32 p = inc < num_values ? pred[inc] : NoValue;
                    if (p >= program.values.size()) {
                        return;
                    }
                    new_incoming.push_back(p);
                    all_uniform &= program.values[p].uniform;
                }
            }
            phi.type = Type::U1;
            phi.var = NoVar;
            phi.uniform = all_uniform;
            program.SetIncoming(phi, new_incoming);
            ValueInfo& val = program.values[phi.result];
            val.type = Type::U1;
            val.var = NoVar;
            val.uniform = all_uniform;
        }
    }

    // Dead Phis (0 uses) whose incoming values were eliminated would otherwise reference Nop'd
    // HalfLo/HalfHi/Ballot values; replace those dead incoming references with Undef.
    for (Block& block : program.blocks) {
        for (Phi& phi : block.phis) {
            if (phi.result >= num_values || kind[phi.result] == SeedKind::Phi ||
                uses.HasUses(phi.result) || implicit_branch_reader(phi.result)) {
                continue;
            }
            const auto incoming = program.MutableIncoming(phi);
            bool has_dead_ref = false;
            for (const u32 inc : incoming) {
                if (inc < num_values && is_eliminable(inc) && kind[inc] != SeedKind::None) {
                    has_dead_ref = true;
                    break;
                }
            }
            if (has_dead_ref) {
                const u32 undef = program.Undef(phi.type, phi.uniform);
                for (u32& inc : program.MutableIncoming(phi)) {
                    if (inc < num_values && is_eliminable(inc) && kind[inc] != SeedKind::None) {
                        inc = undef;
                    }
                }
            }
        }
    }

    // Rewrite local consumers: LaneMask -> Copy(U1), LaneSelect -> Select(U1, t, f).
    for (Block& block : program.blocks) {
        for (Inst& inst : block.insts) {
            if (inst.op == Op::LaneMask) {
                const auto args = program.Args(inst);
                if (args.size() == 1 && args[0] < num_values && pred[args[0]] != NoValue) {
                    const u32 p = pred[args[0]];
                    inst.op = Op::Copy;
                    inst.type = Type::U1;
                    inst.uniform = program.values[p].uniform;
                    program.SetArgs(inst, {p});
                    if (inst.result < num_values) {
                        program.values[inst.result].type = Type::U1;
                        program.values[inst.result].uniform = inst.uniform;
                        program.values[inst.result].var = NoVar;
                    }
                }
            } else if (inst.op == Op::LaneSelect && (inst.flags & FlagRegionMerge) == 0) {
                const auto args = program.Args(inst);
                if (args.size() == 3 && args[0] < num_values && pred[args[0]] != NoValue) {
                    inst.op = Op::Select;
                    program.MutableArgs(inst)[0] = pred[args[0]];
                }
            }
        }
    }

    // Eliminate dead Ballot / Copy / Bitcast / bypassed And / bypassed LaneMask instructions.
    std::vector<u32> use_count(program.values.size(), 0);
    for (const Block& block : program.blocks) {
        if (block.branch_cond < use_count.size()) {
            ++use_count[block.branch_cond];
        }
        for (const Phi& phi : block.phis) {
            for (const u32 inc : program.Incoming(phi)) {
                if (inc < use_count.size()) {
                    ++use_count[inc];
                }
            }
        }
        for (const Inst& inst : block.insts) {
            if (inst.op == Op::Nop) {
                continue;
            }
            for (const u32 arg : program.Args(inst)) {
                if (arg < use_count.size()) {
                    ++use_count[arg];
                }
            }
        }
    }

    for (auto bit = program.blocks.rbegin(); bit != program.blocks.rend(); ++bit) {
        for (auto iit = bit->insts.rbegin(); iit != bit->insts.rend(); ++iit) {
            Inst& inst = *iit;
            if (inst.op == Op::Nop || inst.result >= num_values || !touched[inst.result]) {
                continue;
            }
            if (use_count[inst.result] == 0) {
                for (const u32 arg : program.Args(inst)) {
                    if (arg < use_count.size() && use_count[arg] > 0) {
                        --use_count[arg];
                    }
                }
                program.values[inst.result].var = NoVar;
                inst.op = Op::Nop;
                program.SetArgs(inst, {});
            }
        }
    }

    // Prepend any newly created U1 constants to the entry block and keep ValueInfo indices exact.
    if (!entry_consts.empty()) {
        Block& entry = program.blocks[0];
        entry.insts.insert(entry.insts.begin(), entry_consts.begin(), entry_consts.end());
        for (u32 i = prepended_consts; i < entry.insts.size(); ++i) {
            const u32 res = entry.insts[i].result;
            if (res < program.values.size() && program.values[res].kind == ValueKind::Inst &&
                program.values[res].block == 0) {
                program.values[res].index = i;
            }
        }
    }
}

} // namespace GcnV2::Ir
