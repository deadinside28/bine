// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bbport translator v2: neutral FlowInst stream -> basic blocks and edges.
#include "shader/v2/cfg/cfg.h"

#include <algorithm>

namespace GcnV2::Cfg {

namespace {

struct Flow {
    bool terminator = false;
    bool conditional = false;
    bool end = false;
    bool returns = false; ///< indirect call: the block after the call is reachable on return
    BranchCond cond = BranchCond::None;
    u32 target = NoBlock;
};

void CountFlow(const FlowInst& inst, FlowCounts& counts) {
    switch (inst.kind) {
    case FlowKind::Branch:
        ++counts.branch;
        break;
    case FlowKind::CondBranch:
        switch (inst.branch_cond) {
        case BranchCond::CondZero:
            ++counts.cbranch_cond0;
            break;
        case BranchCond::CondNonZero:
            ++counts.cbranch_cond1;
            break;
        case BranchCond::CarryZero:
            ++counts.cbranch_carry0;
            break;
        case BranchCond::CarryNonZero:
            ++counts.cbranch_carry1;
            break;
        case BranchCond::ExecZero:
            ++counts.cbranch_exec0;
            break;
        case BranchCond::ExecNonZero:
            ++counts.cbranch_exec1;
            break;
        default:
            break;
        }
        break;
    case FlowKind::IndirectJump:
        ++counts.indirect_jump;
        break;
    case FlowKind::GetPc:
        ++counts.getpc;
        break;
    case FlowKind::IndirectCall:
        ++counts.indirect_call;
        break;
    case FlowKind::EndProgram:
        ++counts.end_program;
        break;
    case FlowKind::UnsupportedFork:
        ++counts.unsupported_fork;
        break;
    case FlowKind::Normal:
        if (inst.exec_op == ExecOpKind::SaveAndMask) {
            ++counts.exec_save_mask;
        } else if (inst.exec_op == ExecOpKind::CompareWrite) {
            ++counts.exec_compare_write;
        }
        break;
    }
}

/// A short block that ends the program and is entered from several blocks (the
/// early-out null-export / discard kill path a fragment shader jumps to) gets a
/// copy per extra predecessor. The shared tail is not structured (it is reached from two
/// branches before their post-dominator) and the whole program would fall back to the state
/// machine, which is many times slower on the GPU; each copy is a plain exit of its branch.
/// With a single terminal block every branch merges there and nothing is copied.
void CopySharedTails(Program& out) {
    constexpr u32 TailCopyLimit = 16; // instructions
    const u32 original_count = u32(out.blocks.size());
    const auto terminals = std::ranges::count_if(
        out.blocks, [](const Block& block) { return block.succ.empty(); });
    if (terminals < 2) {
        return;
    }
    for (u32 b = 0; b < original_count; ++b) {
        const Block& tail = out.blocks[b];
        if (!tail.succ.empty() || tail.pred.size() < 2 ||
            tail.end_index - tail.begin_index > TailCopyLimit) {
            continue;
        }
        std::vector<u32> preds = tail.pred;
        std::ranges::sort(preds);
        preds.erase(std::unique(preds.begin(), preds.end()), preds.end());
        if (preds.size() < 2) {
            continue;
        }
        out.blocks[b].pred = {preds[0]};
        for (size_t i = 1; i < preds.size(); ++i) {
            const u32 copy = u32(out.blocks.size());
            Block clone = out.blocks[b];
            clone.pred = {preds[i]};
            out.blocks.push_back(std::move(clone));
            for (Edge& edge : out.blocks[preds[i]].succ) {
                if (edge.target == b) {
                    edge.target = copy;
                }
            }
        }
    }
    out.exit = u32(out.blocks.size());
}

} // namespace

bool Build(std::span<const FlowInst> insts, Program& out, BuildError* error) {
    out = Program{};
    const auto fail = [error](u32 pc, std::string message) {
        if (error != nullptr) {
            error->pc = pc;
            error->message = std::move(message);
        }
        return false;
    };
    if (insts.empty()) {
        out.exit = 0;
        out.index_to_pc.push_back(0);
        return true;
    }

    std::vector<u32> pc_of(insts.size() + 1, 0);
    std::vector<Flow> flows(insts.size());
    std::vector<u32> labels{0};
    u32 pc = 0;
    for (u32 i = 0; i < insts.size(); ++i) {
        const FlowInst& inst = insts[i];
        if (inst.length == 0) {
            return fail(pc, "zero-length instruction");
        }
        pc_of[i] = pc;
        Flow& flow = flows[i];
        CountFlow(inst, out.counts);
        switch (inst.kind) {
        case FlowKind::Branch:
            flow.terminator = true;
            flow.cond = BranchCond::None;
            flow.target = inst.branch_target;
            labels.push_back(flow.target);
            labels.push_back(pc + inst.length);
            break;
        case FlowKind::CondBranch:
            flow.terminator = true;
            flow.conditional = true;
            flow.cond = inst.branch_cond;
            flow.target = inst.branch_target;
            labels.push_back(flow.target);
            labels.push_back(pc + inst.length);
            break;
        case FlowKind::IndirectJump:
            flow.terminator = true;
            flow.target = inst.branch_target;
            flow.cond = BranchCond::Indirect;
            if (flow.target == NoBlock) {
                ++out.counts.unresolved_indirect;
                return fail(pc, "indirect jump without a statically resolved target");
            }
            labels.push_back(flow.target);
            labels.push_back(pc + inst.length);
            break;
        case FlowKind::IndirectCall:
            // A call: the following block is the return path; the call target is a uniform reg.
            flow.terminator = true;
            flow.returns = true;
            flow.cond = BranchCond::Indirect;
            labels.push_back(pc + inst.length);
            break;
        case FlowKind::EndProgram:
            flow.terminator = true;
            flow.end = true;
            flow.cond = BranchCond::End;
            labels.push_back(pc + inst.length);
            break;
        case FlowKind::UnsupportedFork:
            return fail(pc, "fork/join branch is not supported by the CFG");
        case FlowKind::GetPc:
        case FlowKind::Normal:
            break;
        }
        pc += inst.length;
        if (pc < pc_of[i]) {
            return fail(pc_of[i], "code length overflow");
        }
    }
    pc_of[insts.size()] = pc;
    out.index_to_pc = pc_of;
    labels.push_back(pc);
    std::ranges::sort(labels);
    labels.erase(std::unique(labels.begin(), labels.end()), labels.end());

    const auto is_instruction_start = [&pc_of, pc](u32 address) {
        return address == pc || std::ranges::binary_search(pc_of, address);
    };
    for (size_t i = 0; i < flows.size(); ++i) {
        const Flow& flow = flows[i];
        if (!flow.terminator) {
            continue;
        }
        if (flow.target != NoBlock && flow.target > pc) {
            return fail(pc_of[i], "branch target past the end of the program");
        }
        if (flow.target != NoBlock && (flow.target & 3u) != 0) {
            return fail(pc_of[i], "branch target is not dword aligned");
        }
        if (flow.target != NoBlock && !is_instruction_start(flow.target)) {
            return fail(flow.target, "branch target is not an instruction boundary");
        }
    }

    // One block from each label to the next; the label at the end of the code is not a block.
    out.blocks.clear();
    std::vector<u32> block_pc;
    for (size_t i = 0; i + 1 < labels.size(); ++i) {
        if (labels[i] == pc) {
            continue;
        }
        if (labels[i] > labels[i + 1]) {
            return fail(labels[i], "labels are not ordered");
        }
        const u32 begin_index = u32(std::ranges::lower_bound(pc_of, labels[i]) - pc_of.begin());
        const u32 end_index =
            u32(std::ranges::lower_bound(pc_of, labels[i + 1]) - pc_of.begin()) - 1;
        if (begin_index >= insts.size() || end_index < begin_index) {
            return fail(labels[i], "empty basic block");
        }
        Block block;
        block.begin_pc = labels[i];
        block.end_pc = labels[i + 1];
        block.begin_index = begin_index;
        block.end_index = end_index;
        out.blocks.push_back(std::move(block));
        block_pc.push_back(labels[i]);
    }
    out.exit = u32(out.blocks.size());
    out.entry = out.blocks.empty() ? out.exit : 0;

    const auto block_at = [&block_pc](u32 address) -> u32 {
        const auto it = std::ranges::lower_bound(block_pc, address);
        if (it == block_pc.end() || *it != address) {
            return NoBlock;
        }
        return u32(it - block_pc.begin());
    };

    for (u32 b = 0; b < out.blocks.size(); ++b) {
        Block& block = out.blocks[b];
        const Flow& flow = flows[block.end_index];
        const auto add_edge = [&block](u32 target, EdgeKind kind) {
            block.succ.push_back(Edge{target, kind, false});
        };
        if (!flow.terminator) {
            if (block.end_pc < pc) {
                add_edge(block_at(block.end_pc), EdgeKind::Fallthrough);
            }
            continue;
        }
        block.cond = flow.cond;
        if (flow.end) {
            continue;
        }
        if (flow.returns) {
            const u32 target = block_at(block.end_pc);
            add_edge(target, target == NoBlock ? EdgeKind::End : EdgeKind::Fallthrough);
            continue;
        }
        if (flow.conditional) {
            const u32 target = block_at(flow.target);
            const u32 fallthrough = block_at(block.end_pc);
            if (target == fallthrough) {
                add_edge(target, target == NoBlock ? EdgeKind::End : EdgeKind::Taken);
            } else {
                add_edge(target, target == NoBlock ? EdgeKind::End : EdgeKind::ConditionalTrue);
                add_edge(fallthrough,
                         fallthrough == NoBlock ? EdgeKind::End : EdgeKind::ConditionalFalse);
            }
            continue;
        }
        if (flow.target == NoBlock) {
            add_edge(NoBlock, EdgeKind::Indirect);
            continue;
        }
        const u32 target = block_at(flow.target);
        if (target == NoBlock) {
            // A branch to the end of the code: the program exits on that path.
            add_edge(NoBlock, EdgeKind::End);
        } else {
            add_edge(target, EdgeKind::Taken);
        }
    }

    for (u32 b = 0; b < out.blocks.size(); ++b) {
        for (const Edge& edge : out.blocks[b].succ) {
            if (edge.target < out.blocks.size()) {
                out.blocks[edge.target].pred.push_back(b);
            }
        }
    }
    CopySharedTails(out);

    // Reachability from the entry: blocks no path reaches stay in the graph but are marked.
    std::vector<u32> work{out.entry};
    if (out.entry < out.blocks.size()) {
        out.blocks[out.entry].unreachable = false;
    }
    std::vector<u8> seen(out.blocks.size(), 0);
    while (!work.empty()) {
        const u32 b = work.back();
        work.pop_back();
        if (b >= out.blocks.size() || seen[b] != 0) {
            continue;
        }
        seen[b] = 1;
        for (const Edge& edge : out.blocks[b].succ) {
            if (edge.target < out.blocks.size() && seen[edge.target] == 0) {
                work.push_back(edge.target);
            }
        }
    }
    out.unreachable_blocks = 0;
    for (u32 b = 0; b < out.blocks.size(); ++b) {
        out.blocks[b].unreachable = seen[b] == 0;
        if (seen[b] == 0) {
            ++out.unreachable_blocks;
        }
    }
    return true;
}

} // namespace GcnV2::Cfg