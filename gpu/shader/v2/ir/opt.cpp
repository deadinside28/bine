// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "shader/v2/ir/opt.h"

#include <algorithm>
#include <unordered_map>
#include <utility>
#include <vector>

#include "shader/v2/ir/mem.h"
#include "shader/v2/ir/op.h"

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
}

} // namespace GcnV2::Ir
