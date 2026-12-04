// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "shader/v2/ir/opt.h"

#include <algorithm>
#include <unordered_map>
#include <utility>
#include <vector>

#include "shader/v2/host.h"
#include "shader/v2/ir/mem.h"
#include "shader/v2/ir/op.h"
#include "shader/v2/ir/uses.h"

namespace GcnV2::Ir {

namespace {

[[nodiscard]] bool IsImplicitCondKind(Cfg::BranchCond cond) noexcept {
    switch (cond) {
    case Cfg::BranchCond::Scc0:
    case Cfg::BranchCond::Scc1:
    case Cfg::BranchCond::Vccz:
    case Cfg::BranchCond::Vccnz:
    case Cfg::BranchCond::Execz:
    case Cfg::BranchCond::Execnz:
        return true;
    default:
        return false;
    }
}

[[nodiscard]] bool IsRootInst(const Inst& inst) noexcept {
    if (inst.op == Op::Nop) {
        return false;
    }
    if ((inst.flags & FlagRegionMerge) != 0) {
        return true;
    }
    if (IsMemoryOp(inst.op)) {
        return true;
    }
    switch (inst.op) {
    case Op::LaneRegionBegin:
    case Op::LaneRegionEnd:
    case Op::CacheOp:
    case Op::Barrier:
    case Op::EmitVertex:
    case Op::EndPrimitive:
    case Op::Demote:
    case Op::Opaque:
        return true;
    default:
        return false;
    }
}

[[nodiscard]] bool IsPureCseOp(const Inst& inst) noexcept {
    if ((inst.flags & FlagRegionMerge) != 0 || IsMemoryOp(inst.op)) {
        return false;
    }
    switch (inst.op) {
    case Op::Undef:
    case Op::Copy:
    case Op::LaneRegionBegin:
    case Op::LaneRegionEnd:
    case Op::QuadMask:
    case Op::Mbcnt:
    case Op::ReadLane:
    case Op::ReadFirstLane:
    case Op::WriteLane:
    case Op::CacheOp:
    case Op::Barrier:
    case Op::EmitVertex:
    case Op::EndPrimitive:
    case Op::Demote:
    case Op::Opaque:
    case Op::Nop:
    case Op::Count:
        return false;
    default:
        return inst.result != NoValue;
    }
}

[[nodiscard]] bool IsCommutativeIntOp(Op op) noexcept {
    switch (op) {
    case Op::IAdd:
    case Op::IMul:
    case Op::IMin:
    case Op::IMax:
    case Op::And:
    case Op::Or:
    case Op::Xor:
        return true;
    default:
        return false;
    }
}

struct CseKey {
    Op op = Op::Nop;
    Type type = Type::Undefined;
    bool uniform = false;
    u32 flags = 0;
    u32 imm = 0;
    u32 arg_count = 0;
    u32 a0 = NoValue;
    u32 a1 = NoValue;
    u32 a2 = NoValue;
    u32 a3 = NoValue;

    bool operator==(const CseKey&) const noexcept = default;
};

struct CseKeyHash {
    size_t operator()(const CseKey& k) const noexcept {
        size_t h = size_t(k.op) * 0x9E3779B1u;
        h ^= (size_t(k.type) << 8) ^ (size_t(k.uniform) << 16);
        h ^= size_t(k.flags) * 0x85EBCA6Bu;
        h ^= size_t(k.imm) * 0xC2B2AE35u;
        h ^= size_t(k.arg_count) << 24;
        h ^= size_t(k.a0) * 0x27D4EB2Fu;
        h ^= size_t(k.a1) * 0x165667B1u;
        h ^= size_t(k.a2) * 0x9E3779B9u;
        h ^= size_t(k.a3) * 0x85EBCA77u;
        return h;
    }
};

const Inst* DefiningInst(const Program& program, u32 id) noexcept {
    if (id >= program.values.size()) {
        return nullptr;
    }
    const ValueInfo& info = program.values[id];
    if (info.kind != ValueKind::Inst || info.block >= program.blocks.size()) {
        return nullptr;
    }
    const Block& blk = program.blocks[info.block];
    if (info.index >= blk.insts.size()) {
        return nullptr;
    }
    const Inst& inst = blk.insts[info.index];
    return inst.op == Op::Nop ? nullptr : &inst;
}

u32 ResolveChain(const std::vector<u32>& repl, u32 id) noexcept {
    u32 cur = id;
    u32 guard = 0;
    while (cur < repl.size() && repl[cur] != NoValue && repl[cur] != cur && guard++ < 64u) {
        cur = repl[cur];
    }
    return cur;
}

void ApplyReplacements(Program& program, const std::vector<u32>& repl) {
    for (Block& block : program.blocks) {
        if (block.branch_cond != NoValue) {
            block.branch_cond = ResolveChain(repl, block.branch_cond);
        }
        for (Phi& phi : block.phis) {
            for (u32& inc : program.MutableIncoming(phi)) {
                if (inc != NoValue) {
                    inc = ResolveChain(repl, inc);
                }
            }
        }
        for (Inst& inst : block.insts) {
            if (inst.op == Op::Nop) {
                continue;
            }
            for (u32& arg : program.MutableArgs(inst)) {
                if (arg != NoValue) {
                    arg = ResolveChain(repl, arg);
                }
            }
        }
    }
}

bool CompatibleReplacement(const Program& program, u32 dst_id, u32 src_id) noexcept {
    if (dst_id >= program.values.size() || src_id >= program.values.size() || dst_id == src_id) {
        return false;
    }
    const ValueInfo& dst = program.values[dst_id];
    const ValueInfo& src = program.values[src_id];
    if (dst.type != src.type) {
        return false;
    }
    if (dst.uniform && !src.uniform) {
        return false;
    }
    return true;
}

[[nodiscard]] bool IsConstAddrOperand(const Program& program, u32 id, u32 depth = 0) noexcept {
    if (depth >= 8u) {
        return false;
    }
    const Inst* inst = DefiningInst(program, id);
    if (inst == nullptr) {
        return false;
    }
    if (inst->op == Op::Const) {
        return true;
    }
    const auto args = program.Args(*inst);
    switch (inst->op) {
    case Op::Make64:
        return args.size() == 2 && IsConstAddrOperand(program, args[0], depth + 1) &&
               IsConstAddrOperand(program, args[1], depth + 1);
    case Op::ZeroExtend:
    case Op::SignExtend:
    case Op::Bitcast:
    case Op::Copy:
    case Op::Lo32:
    case Op::Hi32:
        return args.size() == 1 && IsConstAddrOperand(program, args[0], depth + 1);
    default:
        return false;
    }
}

[[nodiscard]] bool IsSinkableAddrInst(const Program& program, const Inst& inst) noexcept {
    if (inst.op == Op::Nop || inst.result == NoValue || inst.result >= program.values.size() ||
        (inst.flags & FlagRegionMerge) != 0) {
        return false;
    }
    if (program.reg_model != nullptr) {
        const u32 var = program.values[inst.result].var;
        if (var != NoVar && var <= 0xFFFFu && program.reg_model->IsControlVar(u16(var))) {
            return false;
        }
    }
    const auto args = program.Args(inst);
    switch (inst.op) {
    case Op::Make64:
        return inst.type == Type::B64 && args.size() == 2;
    case Op::Lo32:
    case Op::Hi32:
        return inst.type == Type::B32 && args.size() == 1;
    case Op::IAdd:
        if (args.size() != 2) {
            return false;
        }
        return inst.type == Type::B64 || IsConstAddrOperand(program, args[0]) ||
               IsConstAddrOperand(program, args[1]);
    default:
        return false;
    }
}

[[nodiscard]] bool IsMemoryLoadStoreAtomicOp(Op op) noexcept {
    switch (op) {
    case Op::ScalarLoad:
    case Op::BufferLoad:
    case Op::BufferStore:
    case Op::BufferAtomic:
    case Op::ImageSample:
    case Op::ImageGather:
    case Op::ImageLoad:
    case Op::ImageStore:
    case Op::ImageAtomic:
    case Op::ImageQuery:
    case Op::SharedLoad:
    case Op::SharedStore:
    case Op::SharedAtomic:
    case Op::DataAppend:
    case Op::DataConsume:
        return true;
    default:
        return false;
    }
}

[[nodiscard]] bool IsHighLatencyTriggerOp(Op op) noexcept {
    switch (op) {
    case Op::ImageSample:
    case Op::ImageGather:
    case Op::ImageLoad:
    case Op::Barrier:
        return true;
    default:
        return false;
    }
}

void CollectSensitiveAddrVars(const Program& program, const Inst& root,
                              std::vector<u32>& out_vars, u32 depth = 0) {
    const auto add_var = [&](u32 var) {
        if (var == NoVar) {
            return;
        }
        if (std::find(out_vars.begin(), out_vars.end(), var) == out_vars.end()) {
            out_vars.push_back(var);
        }
    };
    if (root.result < program.values.size()) {
        add_var(program.values[root.result].var);
    }
    if (depth >= 8u) {
        return;
    }
    for (const u32 arg : program.Args(root)) {
        if (arg >= program.values.size()) {
            continue;
        }
        add_var(program.values[arg].var);
        if (const Inst* def = DefiningInst(program, arg);
            def != nullptr && IsSinkableAddrInst(program, *def)) {
            CollectSensitiveAddrVars(program, *def, out_vars, depth + 1);
        }
    }
}

[[nodiscard]] bool HasSensitiveVar(const std::vector<u32>& vars, u32 var) noexcept {
    return var != NoVar && std::find(vars.begin(), vars.end(), var) != vars.end();
}

[[nodiscard]] bool InstBlocksSink(const Program& program, const Inst& mid,
                                  const std::vector<u32>& sensitive_vars) noexcept {
    if (mid.op == Op::Nop) {
        return false;
    }
    if (mid.op == Op::LaneRegionBegin || mid.op == Op::LaneRegionEnd) {
        return true;
    }
    if (mid.result < program.values.size() &&
        HasSensitiveVar(sensitive_vars, program.values[mid.result].var)) {
        return true;
    }
    return false;
}

[[nodiscard]] bool PhiBlocksSink(const Program& program, const Phi& phi,
                                 const std::vector<u32>& sensitive_vars) noexcept {
    if (HasSensitiveVar(sensitive_vars, phi.var)) {
        return true;
    }
    return phi.result < program.values.size() &&
           HasSensitiveVar(sensitive_vars, program.values[phi.result].var);
}

[[nodiscard]] bool FeedsOnlyMemoryTargets(const Program& program, const UseIndex& uses, u32 val_id,
                                          u32 depth = 0) noexcept {
    if (depth >= 8u || val_id >= program.values.size() || !uses.HasUses(val_id)) {
        return false;
    }
    for (const Use& u : uses.UsesOf(val_id)) {
        if (u.kind != UseKind::Inst || u.block >= program.blocks.size() ||
            u.index >= program.blocks[u.block].insts.size()) {
            return false;
        }
        const Inst& user = program.blocks[u.block].insts[u.index];
        if (user.op == Op::Nop) {
            continue;
        }
        if (IsMemoryLoadStoreAtomicOp(user.op)) {
            continue;
        }
        if (IsSinkableAddrInst(program, user) &&
            FeedsOnlyMemoryTargets(program, uses, user.result, depth + 1)) {
            continue;
        }
        return false;
    }
    return true;
}

struct IrBlockGraph {
    u32 num_blocks = 0;
    std::vector<std::vector<u32>> succ;
    std::vector<std::vector<u32>> pred;
    std::vector<u8> reachable;
    std::vector<u32> rpo_rank;
    std::vector<u32> idom;

    [[nodiscard]] bool Dominates(u32 a, u32 b) const noexcept {
        if (a >= num_blocks || b >= num_blocks || !reachable[a] || !reachable[b]) {
            return false;
        }
        u32 cur = b;
        u32 guard = 0;
        while (cur != a && guard++ <= num_blocks) {
            const u32 next = idom[cur];
            if (next == NoBlock || next == cur) {
                return false;
            }
            cur = next;
        }
        return cur == a;
    }

    /// Returns true if `target_b` lies on any directed cycle (natural or irreducible loop) that
    /// does not pass through `def_b`.
    [[nodiscard]] bool TargetEntersLoopRelativeTo(u32 def_b, u32 target_b) const {
        std::vector<u8> visited(num_blocks, 0);
        std::vector<u32> stack;
        for (const u32 s : succ[target_b]) {
            if (s == target_b) {
                return true;
            }
            if (s != def_b && !visited[s]) {
                visited[s] = 1;
                stack.push_back(s);
            }
        }
        while (!stack.empty()) {
            const u32 cur = stack.back();
            stack.pop_back();
            for (const u32 nxt : succ[cur]) {
                if (nxt == target_b) {
                    return true;
                }
                if (nxt != def_b && !visited[nxt]) {
                    visited[nxt] = 1;
                    stack.push_back(nxt);
                }
            }
        }
        return false;
    }
};

IrBlockGraph BuildIrBlockGraph(const Program& program) {
    IrBlockGraph g;
    g.num_blocks = u32(program.blocks.size());
    g.succ.resize(g.num_blocks);
    g.pred.resize(g.num_blocks);
    g.reachable.assign(g.num_blocks, 0);
    g.rpo_rank.assign(g.num_blocks, NoBlock);
    g.idom.assign(g.num_blocks, NoBlock);
    if (g.num_blocks == 0) {
        return g;
    }

    std::unordered_map<u32, u32> cfg_to_ir;
    cfg_to_ir.reserve(g.num_blocks);
    for (u32 i = 0; i < g.num_blocks; ++i) {
        if (program.blocks[i].cfg_block != NoBlock) {
            cfg_to_ir[program.blocks[i].cfg_block] = i;
        }
    }

    const auto resolve_target = [&](u32 from_ir, u32 raw_target) -> u32 {
        if (raw_target < program.block_of_cfg.size()) {
            const u32 mapped = program.block_of_cfg[raw_target];
            if (mapped < g.num_blocks) {
                return mapped;
            }
        }
        if (const auto it = cfg_to_ir.find(raw_target); it != cfg_to_ir.end()) {
            return it->second;
        }
        if (program.blocks[from_ir].cfg_block == NoBlock && raw_target < g.num_blocks) {
            return raw_target;
        }
        return NoBlock;
    };

    for (u32 b = 0; b < g.num_blocks; ++b) {
        for (const Cfg::Edge& e : program.blocks[b].succ) {
            const u32 dst = resolve_target(b, e.target);
            if (dst < g.num_blocks &&
                std::find(g.succ[b].begin(), g.succ[b].end(), dst) == g.succ[b].end()) {
                g.succ[b].push_back(dst);
                g.pred[dst].push_back(b);
            }
        }
    }

    std::vector<u32> postorder;
    postorder.reserve(g.num_blocks);
    struct Frame {
        u32 node;
        size_t idx;
    };
    std::vector<Frame> dfs{{0u, 0u}};
    g.reachable[0] = 1;
    while (!dfs.empty()) {
        Frame& top = dfs.back();
        if (top.idx < g.succ[top.node].size()) {
            const u32 nxt = g.succ[top.node][top.idx++];
            if (!g.reachable[nxt]) {
                g.reachable[nxt] = 1;
                dfs.push_back({nxt, 0u});
            }
        } else {
            postorder.push_back(top.node);
            dfs.pop_back();
        }
    }

    std::vector<u32> rpo(postorder.rbegin(), postorder.rend());
    for (u32 i = 0; i < rpo.size(); ++i) {
        g.rpo_rank[rpo[i]] = i;
    }

    g.idom[0] = 0;
    const auto intersect = [&](u32 b1, u32 b2) {
        while (b1 != b2) {
            while (g.rpo_rank[b1] > g.rpo_rank[b2]) {
                b1 = g.idom[b1];
            }
            while (g.rpo_rank[b2] > g.rpo_rank[b1]) {
                b2 = g.idom[b2];
            }
        }
        return b1;
    };

    bool changed = true;
    while (changed) {
        changed = false;
        for (size_t i = 1; i < rpo.size(); ++i) {
            const u32 b = rpo[i];
            u32 new_idom = NoBlock;
            for (const u32 p : g.pred[b]) {
                if (!g.reachable[p] || g.idom[p] == NoBlock) {
                    continue;
                }
                new_idom = new_idom == NoBlock ? p : intersect(p, new_idom);
            }
            if (new_idom != NoBlock && g.idom[b] != new_idom) {
                g.idom[b] = new_idom;
                changed = true;
            }
        }
    }
    return g;
}

/// Sinks pure 64-bit address construction chains (`Op::Make64`, constant-offset / B64 `Op::IAdd`,
/// and `Op::Lo32`/`Op::Hi32` scalar pair unpacks) across high-latency texture fetches or barriers
/// directly to their single/block-local memory consumer (`Load`/`Store`/`Atomic`), preserving SSA
/// dominance, register overwrite ordering, lane-region boundaries, and loop-invariance.
void SinkAddressConstructs(Program& program) {
    if (program.blocks.empty() || program.values.empty()) {
        return;
    }

    const IrBlockGraph graph = BuildIrBlockGraph(program);

    for (u32 iter = 0; iter < 8u; ++iter) {
        bool moved_any = false;
        UseIndex uses = BuildUses(program);

        for (u32 b_idx = u32(program.blocks.size()); b_idx-- > 0;) {
            if (!graph.reachable[b_idx]) {
                continue;
            }
            Block& def_block = program.blocks[b_idx];
            if (def_block.insts.empty()) {
                continue;
            }

            // Precompute lane-region nesting depth per instruction in def_block.
            std::vector<u32> def_region_depth(def_block.insts.size(), 0u);
            u32 cur_depth = 0;
            for (size_t k = 0; k < def_block.insts.size(); ++k) {
                if (def_block.insts[k].op == Op::LaneRegionEnd && cur_depth > 0) {
                    --cur_depth;
                }
                def_region_depth[k] = cur_depth;
                if (def_block.insts[k].op == Op::LaneRegionBegin) {
                    ++cur_depth;
                }
            }

            for (u32 i = u32(def_block.insts.size()); i-- > 0;) {
                const Inst& cand = def_block.insts[i];
                if (!IsSinkableAddrInst(program, cand)) {
                    continue;
                }
                const u32 val_id = cand.result;
                if (!FeedsOnlyMemoryTargets(program, uses, val_id)) {
                    continue;
                }

                // All uses must reside as instruction operands inside one target basic block.
                u32 target_b = NoBlock;
                u32 first_use_idx = ~u32{0};
                bool local_target_ok = true;
                for (const Use& u : uses.UsesOf(val_id)) {
                    if (u.kind != UseKind::Inst || u.block >= program.blocks.size()) {
                        local_target_ok = false;
                        break;
                    }
                    if (target_b == NoBlock) {
                        target_b = u.block;
                    } else if (target_b != u.block) {
                        local_target_ok = false;
                        break;
                    }
                    first_use_idx = std::min(first_use_idx, u.index);
                }
                if (!local_target_ok || target_b == NoBlock ||
                    first_use_idx >= program.blocks[target_b].insts.size()) {
                    continue;
                }

                std::vector<u32> sensitive_vars;
                CollectSensitiveAddrVars(program, cand, sensitive_vars);

                if (target_b == b_idx) {
                    if (i + 1u >= first_use_idx) {
                        continue;
                    }
                    bool has_trigger = false;
                    bool blocked = false;
                    for (u32 k = i + 1u; k < first_use_idx; ++k) {
                        const Inst& mid = def_block.insts[k];
                        if (InstBlocksSink(program, mid, sensitive_vars)) {
                            blocked = true;
                            break;
                        }
                        if (IsHighLatencyTriggerOp(mid.op)) {
                            has_trigger = true;
                        }
                    }
                    if (blocked || !has_trigger) {
                        continue;
                    }

                    Inst moved = std::move(def_block.insts[i]);
                    for (u32 k = i; k + 1u < first_use_idx; ++k) {
                        def_block.insts[k] = std::move(def_block.insts[k + 1u]);
                    }
                    def_block.insts[first_use_idx - 1u] = std::move(moved);
                    for (u32 k = i; k < first_use_idx; ++k) {
                        const u32 res = def_block.insts[k].result;
                        if (res != NoValue && res < program.values.size() &&
                            program.values[res].kind == ValueKind::Inst &&
                            def_block.insts[k].op != Op::Nop) {
                            program.values[res].block = b_idx;
                            program.values[res].index = k;
                        }
                    }
                    moved_any = true;
                    break; // Rebuild uses cleanly on next pass / block scan.
                }

                // Cross-block sinking into a dominated block without entering any loop.
                if (program.order_fallback || def_region_depth[i] != 0u ||
                    !graph.Dominates(b_idx, target_b) ||
                    graph.TargetEntersLoopRelativeTo(b_idx, target_b)) {
                    continue;
                }

                Block& dst_block = program.blocks[target_b];
                u32 dst_depth = 0;
                for (u32 k = 0; k < first_use_idx; ++k) {
                    if (dst_block.insts[k].op == Op::LaneRegionEnd && dst_depth > 0) {
                        --dst_depth;
                    }
                    if (dst_block.insts[k].op == Op::LaneRegionBegin) {
                        ++dst_depth;
                    }
                }
                if (dst_depth != 0u) {
                    continue;
                }

                // Find all intermediate blocks on paths from b_idx to target_b avoiding b_idx.
                std::vector<u8> can_reach_target(graph.num_blocks, 0);
                std::vector<u32> rev_stack{target_b};
                can_reach_target[target_b] = 1;
                while (!rev_stack.empty()) {
                    const u32 cur = rev_stack.back();
                    rev_stack.pop_back();
                    if (cur == b_idx) {
                        continue;
                    }
                    for (const u32 p : graph.pred[cur]) {
                        if (graph.reachable[p] && !can_reach_target[p]) {
                            can_reach_target[p] = 1;
                            rev_stack.push_back(p);
                        }
                    }
                }

                bool blocked = false;
                bool has_trigger = false;
                for (u32 k = i + 1u; k < def_block.insts.size(); ++k) {
                    const Inst& mid = def_block.insts[k];
                    if (InstBlocksSink(program, mid, sensitive_vars)) {
                        blocked = true;
                        break;
                    }
                    if (IsHighLatencyTriggerOp(mid.op)) {
                        has_trigger = true;
                    }
                }
                if (!blocked) {
                    for (u32 m = 0; m < graph.num_blocks && !blocked; ++m) {
                        if (m == b_idx || m == target_b || !can_reach_target[m] ||
                            !graph.Dominates(b_idx, m)) {
                            continue;
                        }
                        for (const Phi& phi : program.blocks[m].phis) {
                            if (PhiBlocksSink(program, phi, sensitive_vars)) {
                                blocked = true;
                                break;
                            }
                        }
                        for (const Inst& mid : program.blocks[m].insts) {
                            if (InstBlocksSink(program, mid, sensitive_vars)) {
                                blocked = true;
                                break;
                            }
                            if (IsHighLatencyTriggerOp(mid.op)) {
                                has_trigger = true;
                            }
                        }
                    }
                }
                if (!blocked) {
                    for (const Phi& phi : dst_block.phis) {
                        if (PhiBlocksSink(program, phi, sensitive_vars)) {
                            blocked = true;
                            break;
                        }
                    }
                }
                if (!blocked) {
                    for (u32 k = 0; k < first_use_idx; ++k) {
                        const Inst& mid = dst_block.insts[k];
                        if (InstBlocksSink(program, mid, sensitive_vars)) {
                            blocked = true;
                            break;
                        }
                        if (IsHighLatencyTriggerOp(mid.op)) {
                            has_trigger = true;
                        }
                    }
                }
                if (blocked || !has_trigger) {
                    continue;
                }

                Inst moved = def_block.insts[i];
                def_block.insts[i].op = Op::Nop;
                def_block.insts[i].result = NoValue;
                def_block.insts[i].arg_begin = 0;
                def_block.insts[i].arg_count = 0;
                def_block.insts[i].args = {};

                dst_block.insts.insert(dst_block.insts.begin() + first_use_idx, std::move(moved));
                for (u32 k = first_use_idx; k < dst_block.insts.size(); ++k) {
                    const u32 res = dst_block.insts[k].result;
                    if (res != NoValue && res < program.values.size() &&
                        program.values[res].kind == ValueKind::Inst &&
                        dst_block.insts[k].op != Op::Nop) {
                        program.values[res].block = target_b;
                        program.values[res].index = k;
                    }
                }
                moved_any = true;
                break;
            }
            if (moved_any) {
                break;
            }
        }

        if (!moved_any) {
            break;
        }
    }
}

} // namespace

void OptimizeProgram(Program& program) {
    if (program.blocks.empty() || program.values.empty()) {
        return;
    }

    bool has_implicit_ctrl_branch = false;
    for (const Block& block : program.blocks) {
        if (IsImplicitCondKind(block.cond) && block.branch_cond == NoValue) {
            has_implicit_ctrl_branch = true;
            break;
        }
    }
    const auto protects_implicit_ctrl = [&](u32 id) noexcept {
        if (!has_implicit_ctrl_branch || id >= program.values.size() ||
            program.reg_model == nullptr) {
            return false;
        }
        const u32 var = program.values[id].var;
        return var != NoVar && var <= 0xFFFFu && program.reg_model->IsControlVar(u16(var));
    };

    const size_t num_values = program.values.size();
    std::vector<u32> repl(num_values, NoValue);

    // 1. Iterative trivial Phi, Copy, same-type Bitcast, Make64->Lo32/Hi32, and Select folding.
    bool folded = true;
    u32 iter = 0;
    while (folded && iter++ < 16u) {
        folded = false;
        bool step_changed = false;
        for (Block& block : program.blocks) {
            for (Phi& phi : block.phis) {
                if (phi.result >= num_values || repl[phi.result] != NoValue ||
                    protects_implicit_ctrl(phi.result)) {
                    continue;
                }
                u32 same = NoValue;
                bool non_trivial = false;
                for (u32 raw : program.Incoming(phi)) {
                    if (raw == NoValue) {
                        non_trivial = true;
                        break;
                    }
                    const u32 inc = ResolveChain(repl, raw);
                    if (inc == phi.result) {
                        continue;
                    }
                    if (same == NoValue) {
                        same = inc;
                    } else if (same != inc) {
                        non_trivial = true;
                        break;
                    }
                }
                if (!non_trivial && same != NoValue &&
                    CompatibleReplacement(program, phi.result, same)) {
                    repl[phi.result] = same;
                    step_changed = true;
                }
            }

            std::unordered_map<CseKey, u32, CseKeyHash> block_cse;
            std::unordered_map<CseKey, u32, CseKeyHash> region_cse;
            u32 lane_region_depth = 0;
            for (Inst& inst : block.insts) {
                if (inst.op == Op::LaneRegionBegin) {
                    ++lane_region_depth;
                    region_cse.clear();
                } else if (inst.op == Op::LaneRegionEnd) {
                    if (lane_region_depth > 0) {
                        --lane_region_depth;
                    }
                    region_cse.clear();
                }
                if (inst.op == Op::Nop || inst.result == NoValue || inst.result >= num_values ||
                    repl[inst.result] != NoValue || protects_implicit_ctrl(inst.result)) {
                    continue;
                }
                for (u32& arg : program.MutableArgs(inst)) {
                    if (arg != NoValue) {
                        arg = ResolveChain(repl, arg);
                    }
                }
                const auto args = program.Args(inst);

                u32 simplified = NoValue;
                if (inst.op == Op::Copy && args.size() == 1) {
                    simplified = args[0];
                } else if (inst.op == Op::Bitcast && args.size() == 1 &&
                           args[0] < num_values && program.values[args[0]].type == inst.type) {
                    simplified = args[0];
                } else if ((inst.op == Op::Lo32 || inst.op == Op::Hi32) && args.size() == 1) {
                    if (const Inst* mk = DefiningInst(program, args[0]);
                        mk != nullptr && mk->op == Op::Make64) {
                        const auto margs = program.Args(*mk);
                        if (margs.size() == 2) {
                            simplified = inst.op == Op::Lo32 ? margs[0] : margs[1];
                        }
                    }
                } else if ((inst.op == Op::And || inst.op == Op::Or) && args.size() == 2 &&
                           args[0] == args[1]) {
                    simplified = args[0];
                } else if (inst.op == Op::Select && args.size() == 3) {
                    if (args[1] == args[2]) {
                        simplified = args[1];
                    } else if (const Inst* c = DefiningInst(program, args[0]);
                               c != nullptr && c->op == Op::Const) {
                        simplified = c->imm != 0 ? args[1] : args[2];
                    }
                } else if (inst.op == Op::LaneSelect && (inst.flags & FlagRegionMerge) == 0 &&
                           args.size() == 3 && args[1] == args[2]) {
                    simplified = args[1];
                }

                if (simplified != NoValue &&
                    CompatibleReplacement(program, inst.result, simplified)) {
                    repl[inst.result] = simplified;
                    inst.op = Op::Nop;
                    program.SetArgs(inst, {});
                    step_changed = true;
                    continue;
                }

                if (IsPureCseOp(inst) && args.size() <= 4) {
                    CseKey key{};
                    key.op = inst.op;
                    key.type = inst.type;
                    key.uniform = inst.uniform;
                    key.flags = inst.flags;
                    key.imm = inst.imm;
                    key.arg_count = u32(args.size());
                    if (args.size() > 0) key.a0 = args[0];
                    if (args.size() > 1) key.a1 = args[1];
                    if (args.size() > 2) key.a2 = args[2];
                    if (args.size() > 3) key.a3 = args[3];
                    if (args.size() == 2 && IsCommutativeIntOp(inst.op) && key.a0 > key.a1) {
                        std::swap(key.a0, key.a1);
                    }
                    u32 existing = NoValue;
                    if (const auto bit = block_cse.find(key); bit != block_cse.end()) {
                        existing = bit->second;
                    } else if (lane_region_depth > 0) {
                        const auto [rit, inserted] = region_cse.emplace(key, inst.result);
                        if (!inserted) {
                            existing = rit->second;
                        }
                    } else {
                        block_cse.emplace(key, inst.result);
                    }
                    if (existing != NoValue &&
                        CompatibleReplacement(program, inst.result, existing)) {
                        repl[inst.result] = existing;
                        inst.op = Op::Nop;
                        program.SetArgs(inst, {});
                        step_changed = true;
                    }
                }
            }
        }
        if (step_changed) {
            ApplyReplacements(program, repl);
            folded = true;
        }
    }

    // 2. Root-based live mark + dead Phi / dead pure ALU pruning.
    bool has_roots = false;
    for (const Block& block : program.blocks) {
        if (block.branch_cond != NoValue || IsImplicitCondKind(block.cond)) {
            has_roots = true;
            break;
        }
        for (const Inst& inst : block.insts) {
            if (IsRootInst(inst)) {
                has_roots = true;
                break;
            }
        }
        if (has_roots) {
            break;
        }
    }

    std::vector<u8> live(program.values.size(), 0);
    std::vector<u32> worklist;
    const auto mark_live = [&](u32 id) {
        if (id != NoValue && id < live.size() && live[id] == 0) {
            live[id] = 1;
            worklist.push_back(id);
        }
    };

    for (const Block& block : program.blocks) {
        if (block.branch_cond != NoValue) {
            mark_live(block.branch_cond);
        }
        for (const Phi& phi : block.phis) {
            if (protects_implicit_ctrl(phi.result)) {
                mark_live(phi.result);
            }
        }
        for (const Inst& inst : block.insts) {
            if (inst.op == Op::Nop) {
                continue;
            }
            if (!has_roots) {
                // Synthetic side-effect-free single-block ALU test: keep surviving insts,
                // while still pruning unreferenced Phis.
                if (inst.result != NoValue) {
                    mark_live(inst.result);
                }
                for (const u32 arg : program.Args(inst)) {
                    mark_live(arg);
                }
                continue;
            }
            if (IsRootInst(inst) || (inst.result != NoValue && protects_implicit_ctrl(inst.result))) {
                if (inst.result != NoValue) {
                    mark_live(inst.result);
                }
                for (const u32 arg : program.Args(inst)) {
                    mark_live(arg);
                }
            }
        }
    }

    while (!worklist.empty()) {
        const u32 cur = worklist.back();
        worklist.pop_back();
        const ValueInfo& info = program.values[cur];
        if (info.kind == ValueKind::Inst && info.block < program.blocks.size()) {
            const Block& blk = program.blocks[info.block];
            if (info.index < blk.insts.size() && blk.insts[info.index].op != Op::Nop) {
                for (const u32 arg : program.Args(blk.insts[info.index])) {
                    mark_live(arg);
                }
            }
        } else if (info.kind == ValueKind::Phi && info.block < program.blocks.size()) {
            const Block& blk = program.blocks[info.block];
            if (info.index < blk.phis.size()) {
                for (const u32 inc : program.Incoming(blk.phis[info.index])) {
                    mark_live(inc);
                }
            }
        }
    }

    for (Block& block : program.blocks) {
        size_t out_p = 0;
        for (size_t p = 0; p < block.phis.size(); ++p) {
            const u32 res = block.phis[p].result;
            if (res < live.size() && live[res] != 0 && repl[res] == NoValue) {
                if (out_p != p) {
                    block.phis[out_p] = block.phis[p];
                }
                if (res < program.values.size()) {
                    program.values[res].index = u32(out_p);
                }
                ++out_p;
            }
        }
        block.phis.resize(out_p);

        if (has_roots) {
            for (Inst& inst : block.insts) {
                if (inst.op == Op::Nop || IsRootInst(inst)) {
                    continue;
                }
                if (inst.result != NoValue &&
                    (inst.result >= live.size() || live[inst.result] == 0)) {
                    inst.op = Op::Nop;
                    program.SetArgs(inst, {});
                }
            }
        }
    }

    if (V2EnvOn("BB_V2_SINK_BDA_ADDR")) {
        SinkAddressConstructs(program);
    }
}

} // namespace GcnV2::Ir
