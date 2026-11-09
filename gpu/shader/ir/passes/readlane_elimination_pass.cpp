// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// v_readlane of a constant lane after v_writelane to that lane (scalar values spilled into VGPR
// lanes and read back) is the written value. Through control flow the read follows the phis:
// each phi on the way is duplicated with the lane's values, and phis left trivial are removed.
#include <queue>
#include <unordered_map>
#include <vector>

#include <boost/container/small_vector.hpp>

#include "common/assert.h"
#include "shader/ir/passes/ir_passes.h"
#include "shader/ir/program.h"

namespace Shader::Optimization {

namespace {

/// Walks back a WriteLane chain: the write to `lane`, or the value under the chain.
IR::Inst* SearchChain(IR::Inst* bine_inst, u32 bine_lane) {
    while (bine_inst->GetOpcode() == IR::Opcode::WriteLane) {
        if (bine_inst->Arg(2).U32() == bine_lane) {
            break;
        }
        bine_inst = bine_inst->Arg(0).Inst();
    }
    return bine_inst;
}

/// Whether every path back from `inst` ends at a write to `lane` (or undef) through phis and
/// other reads only.
bool IsPossibleToEliminate(IR::Inst* bine_start, u32 bine_lane) {
    boost::container::small_vector<IR::Inst*, 16> bine_visited;
    std::queue<IR::Inst*> bine_queue;
    bine_queue.push(bine_start);
    while (!bine_queue.empty()) {
        IR::Inst* const bine_inst = SearchChain(bine_queue.front(), bine_lane);
        bine_queue.pop();
        const IR::Opcode bine_op = bine_inst->GetOpcode();
        if (bine_op == IR::Opcode::WriteLane) {
            continue;
        }
        if (bine_op != IR::Opcode::ReadLane && bine_op != IR::Opcode::Phi && bine_op != IR::Opcode::UndefU32) {
            return false;
        }
        // Rightmost arguments first.
        for (size_t bine_arg = bine_inst->NumArgs(); bine_arg--;) {
            const IR::Value bine_value = bine_inst->Arg(bine_arg);
            if (bine_value.IsImmediate()) {
                continue;
            }
            IR::Inst* const bine_argInst = bine_value.Inst();
            if (std::ranges::find(bine_visited, bine_argInst) == bine_visited.end()) {
                bine_visited.push_back(bine_argInst);
                bine_queue.push(bine_argInst);
            }
        }
    }
    return true;
}

/// The lane's value at a phi network, made once per phi; `made` keeps creation order.
struct LanePhis {
    std::unordered_map<IR::Inst*, IR::Value> map;
    std::vector<IR::Inst*> made;
};

IR::Value GetRealValue(LanePhis& bine_phis, IR::Inst* bine_inst, u32 bine_lane) {
    bine_inst = SearchChain(bine_inst, bine_lane);
    switch (bine_inst->GetOpcode()) {
    case IR::Opcode::WriteLane:
        return bine_inst->Arg(1);
    case IR::Opcode::UndefU32:
        return IR::Value{bine_inst};
    case IR::Opcode::Phi:
        break;
    default:
        UNREACHABLE();
    }
    const auto [it, is_new] = bine_phis.map.try_emplace(bine_inst);
    if (!is_new) {
        // A phi cycle: the duplicate is already there.
        return it->second;
    }
    IR::Block* const bine_block = bine_inst->GetParent();
    IR::Inst* const bine_phi =
        &*bine_block->PrependNewInst(IR::Block::InstructionList::s_iterator_to(*bine_inst), IR::Opcode::Phi);
    bine_phi->SetFlags(IR::Type::U32);
    it->second = IR::Value{bine_phi};
    bine_phis.made.push_back(bine_phi);

    // All operands first (the recursion may add phis), then attached in order.
    boost::container::small_vector<IR::Value, 5> bine_args;
    for (size_t bine_i = 0; bine_i < bine_inst->NumArgs(); ++bine_i) {
        const IR::Value bine_arg = bine_inst->Arg(bine_i);
        bine_args.push_back(bine_arg.IsImmediate() ? bine_arg : GetRealValue(bine_phis, bine_arg.Inst(), bine_lane));
    }
    for (size_t bine_i = 0; bine_i < bine_inst->NumArgs(); ++bine_i) {
        bine_phi->AddPhiOperand(bine_inst->PhiBlock(bine_i), bine_args[bine_i]);
    }
    return IR::Value{bine_phi};
}

/// Removes phis that merge a single value (besides themselves), and the ones that become so.
void RemoveTrivialPhis(std::vector<IR::Inst*>& bine_worklist) {
    while (!bine_worklist.empty()) {
        IR::Inst* const bine_phi = bine_worklist.back();
        bine_worklist.pop_back();
        if (bine_phi->GetOpcode() == IR::Opcode::Void) {
            continue;
        }
        IR::Value bine_same;
        bool bine_trivial = true;
        for (size_t bine_i = 0; bine_i < bine_phi->NumArgs(); ++bine_i) {
            const IR::Value bine_op = bine_phi->Arg(bine_i);
            if (bine_op == bine_same || bine_op == IR::Value{bine_phi}) {
                continue;
            }
            if (!bine_same.IsEmpty()) {
                bine_trivial = false;
                break;
            }
            bine_same = bine_op;
        }
        if (!bine_trivial) {
            continue;
        }
        ASSERT(!bine_same.IsEmpty());
        IR::Block* const bine_block = bine_phi->GetParent();
        for (const auto& [user, operand] : bine_phi->Uses()) {
            if (user->GetOpcode() == IR::Opcode::Phi && user != bine_phi) {
                bine_worklist.push_back(user);
            }
        }
        bine_phi->ReplaceUsesWithAndRemove(bine_same);
        bine_block->Instructions().erase(IR::Block::InstructionList::s_iterator_to(*bine_phi));
    }
}

} // namespace

void ReadLaneEliminationPass(IR::Program& bine_program) {
    LanePhis bine_phis;
    std::vector<IR::Inst*> bine_worklist;
    for (IR::Block* const bine_block : bine_program.blocks) {
        for (IR::Inst& bine_inst : bine_block->Instructions()) {
            if (bine_inst.GetOpcode() != IR::Opcode::ReadLane || !bine_inst.Arg(1).IsImmediate()) {
                continue;
            }
            const u32 bine_lane = bine_inst.Arg(1).U32();
            IR::Inst* const bine_producer = SearchChain(bine_inst.Arg(0).Inst(), bine_lane);
            IR::Value bine_replacement{};
            if (bine_producer->GetOpcode() == IR::Opcode::WriteLane) {
                bine_replacement = bine_producer->Arg(1);
            } else if (bine_producer->GetOpcode() == IR::Opcode::Phi &&
                       IsPossibleToEliminate(bine_producer, bine_lane)) {
                bine_replacement = GetRealValue(bine_phis, bine_producer, bine_lane);
                bine_worklist.insert(bine_worklist.end(), bine_phis.made.begin(), bine_phis.made.end());
                bine_phis.map.clear();
                bine_phis.made.clear();
            }
            if (bine_replacement.IsEmpty()) {
                continue;
            }
            for (const auto& [user, operand] : bine_inst.Uses()) {
                if (user->GetOpcode() == IR::Opcode::Phi) {
                    bine_worklist.push_back(user);
                }
            }
            bine_inst.ReplaceUsesWith(bine_replacement);
        }
    }
    RemoveTrivialPhis(bine_worklist);
}

} // namespace Shader::Optimization
