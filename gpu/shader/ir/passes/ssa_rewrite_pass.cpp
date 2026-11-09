// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Register reads and writes (GCN registers, goto variables, virtual registers) become SSA
// values, by the on-the-fly construction of Braun et al., "Simple and Efficient Construction of
// Static Single Assignment Form" (CC 2013): blocks are visited in reverse post order, a read
// looks back through the predecessors, a join block gets a phi (operands filled once all blocks
// are visited), and phis that merge one value are removed at the end.
#include <unordered_map>
#include <utility>
#include <vector>

#include <boost/container/small_vector.hpp>
#include <magic_enum/magic_enum.hpp>

#include "common/assert.h"
#include "shader/ir/basic_block.h"
#include "shader/ir/passes/ir_passes.h"
#include "shader/ir/program.h"

namespace Shader::Optimization {

namespace {

using IR::Opcode;
using IR::RegType;

/// The current value of each register per block: GCN registers in the block's SsaState slots,
/// the others in maps.
class DefTable {
public:
    IR::Value& Def(IR::Block* bine_block, IR::RegTag bine_tag) {
        if (bine_tag.IsIntrusive()) {
            return bine_block->ssa_state.values[bine_tag.Index()];
        }
        switch (bine_tag.type) {
        case RegType::GotoVariable:
            return goto_vars[bine_tag.index][bine_block];
        case RegType::VirtualReg:
            return virtual_regs[bine_tag.reg.Key()][bine_block];
        default:
            UNREACHABLE();
        }
    }

private:
    using PerBlock = std::unordered_map<IR::Block*, IR::Value>;
    std::unordered_map<u32, PerBlock> goto_vars;
    std::unordered_map<u64, PerBlock> virtual_regs;
};

IR::Type TypeOf(IR::RegTag bine_tag) {
    switch (bine_tag.type) {
    case RegType::M0:
    case RegType::VccHi:
    case RegType::VccLo:
    case RegType::VectorReg:
    case RegType::ScalarReg:
        return IR::Type::U32;
    case RegType::GotoVariable:
    case RegType::Exec:
    case RegType::Scc:
        return IR::Type::U1;
    case RegType::VirtualReg:
        return bine_tag.reg.type;
    default:
        UNREACHABLE();
    }
}

Opcode UndefOpcode(IR::RegTag bine_tag) {
    switch (TypeOf(bine_tag)) {
    case IR::Type::U1:
        return Opcode::UndefU1;
    case IR::Type::U32:
        return Opcode::UndefU32;
    case IR::Type::U64:
        return Opcode::UndefU64;
    case IR::Type::U32x2:
        return Opcode::UndefU32x2;
    case IR::Type::U32x3:
        return Opcode::UndefU32x3;
    case IR::Type::U32x4:
        return Opcode::UndefU32x4;
    case IR::Type::F32:
        return Opcode::UndefF32;
    default:
        UNREACHABLE_MSG("No undefined value of {} for {}", TypeOf(bine_tag),
                        magic_enum::enum_name(bine_tag.type));
    }
}

/// A register access: which register, and whether it writes it.
struct RegAccess {
    IR::RegTag tag;
    bool write{};
};

RegAccess AccessOf(const IR::Inst& bine_inst) {
    switch (bine_inst.GetOpcode()) {
    case Opcode::SetScalarRegister:
        return {IR::RegTag{bine_inst.Arg(0).ScalarReg()}, true};
    case Opcode::GetScalarRegister:
        return {IR::RegTag{bine_inst.Arg(0).ScalarReg()}};
    case Opcode::SetVectorRegister:
        return {IR::RegTag{bine_inst.Arg(0).VectorReg()}, true};
    case Opcode::GetVectorRegister:
        return {IR::RegTag{bine_inst.Arg(0).VectorReg()}};
    case Opcode::SetVirtualRegister:
        return {IR::RegTag{bine_inst.Arg(0).VirtualReg()}, true};
    case Opcode::GetVirtualRegister:
        return {IR::RegTag{bine_inst.Arg(0).VirtualReg()}};
    case Opcode::SetGotoVariable:
        return {IR::RegTag{RegType::GotoVariable, bine_inst.Arg(0).U32()}, true};
    case Opcode::GetGotoVariable:
        return {IR::RegTag{RegType::GotoVariable, bine_inst.Arg(0).U32()}};
    case Opcode::SetExec:
        return {IR::RegTag{RegType::Exec}, true};
    case Opcode::GetExec:
        return {IR::RegTag{RegType::Exec}};
    case Opcode::SetScc:
        return {IR::RegTag{RegType::Scc}, true};
    case Opcode::GetScc:
        return {IR::RegTag{RegType::Scc}};
    case Opcode::SetVccLo:
        return {IR::RegTag{RegType::VccLo}, true};
    case Opcode::GetVccLo:
        return {IR::RegTag{RegType::VccLo}};
    case Opcode::SetVccHi:
        return {IR::RegTag{RegType::VccHi}, true};
    case Opcode::GetVccHi:
        return {IR::RegTag{RegType::VccHi}};
    case Opcode::SetM0:
        return {IR::RegTag{RegType::M0}, true};
    case Opcode::GetM0:
        return {IR::RegTag{RegType::M0}};
    default:
        return {};
    }
}

class SsaBuilder {
public:
    void Write(IR::RegTag bine_tag, IR::Block* bine_block, const IR::Value& bine_value) {
        defs.Def(bine_block, bine_tag) = bine_value;
    }

    IR::Value Read(IR::RegTag bine_tag, IR::Block* bine_block) {
        // Blocks with one predecessor passed on the way take the value found.
        boost::container::small_vector<IR::Block*, 16> bine_chain;
        IR::Value bine_result{};
        while (bine_block) {
            if (const IR::Value& bine_def = defs.Def(bine_block, bine_tag); !bine_def.IsEmpty()) {
                bine_result = bine_def;
                break;
            }
            const auto bine_preds = bine_block->ImmPredecessors();
            if (bine_preds.size() == 1) {
                bine_chain.push_back(std::exchange(bine_block, bine_preds.front()));
                continue;
            }
            if (bine_preds.empty()) {
                // Read before any write.
                bine_result = IR::Value{&*bine_block->PrependNewInst(bine_block->begin(), UndefOpcode(bine_tag))};
            } else {
                // A join: a phi, the block's value from now on (which ends cycles).
                IR::Inst* const bine_phi = &*bine_block->PrependNewInst(bine_block->begin(), Opcode::Phi);
                bine_phi->SetFlags(TypeOf(bine_tag));
                bine_phi->SetRegTag(bine_tag);
                pending_phis.push_back(bine_phi);
                bine_result = IR::Value{bine_phi};
            }
            Write(bine_tag, bine_block, bine_result);
            break;
        }
        for (auto bine_it = bine_chain.rbegin(); bine_it != bine_chain.rend(); ++bine_it) {
            Write(bine_tag, *bine_it, bine_result);
        }
        return bine_result;
    }

    /// Fills the phis' operands (reads may add phis on the way).
    void FillPhis() {
        for (size_t bine_i = 0; bine_i < pending_phis.size(); bine_i++) {
            IR::Inst* const bine_phi = pending_phis[bine_i];
            for (IR::Block* const bine_pred : bine_phi->GetParent()->ImmPredecessors()) {
                bine_phi->AddPhiOperand(bine_pred, Read(bine_phi->GetRegTag(), bine_pred));
            }
        }
    }

    /// Removes phis merging one value besides themselves, and the ones that become so.
    void RemoveTrivialPhis() {
        std::vector<IR::Inst*> bine_worklist = std::move(pending_phis);
        while (!bine_worklist.empty()) {
            IR::Inst* const bine_phi = bine_worklist.back();
            bine_worklist.pop_back();
            if (bine_phi->GetOpcode() == Opcode::Void) {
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
            IR::Block* const bine_block = bine_phi->GetParent();
            if (bine_same.IsEmpty()) {
                // Only itself: undefined, placed after the block's phis.
                const auto bine_afterPhis = std::ranges::find_if_not(bine_block->Instructions(), IR::IsPhi);
                bine_same = IR::Value{
                    &*bine_block->PrependNewInst(bine_afterPhis, UndefOpcode(bine_phi->GetRegTag()))};
            }
            for (const auto& [user, operand] : bine_phi->Uses()) {
                if (user->GetOpcode() == Opcode::Phi && user != bine_phi) {
                    bine_worklist.push_back(user);
                }
            }
            bine_phi->ReplaceUsesWithAndRemove(bine_same);
            bine_block->Instructions().erase(IR::Block::InstructionList::s_iterator_to(*bine_phi));
        }
    }

private:
    DefTable defs;
    std::vector<IR::Inst*> pending_phis;
};

} // namespace

void SsaRewritePass(IR::Program& bine_program) {
    SsaBuilder bine_builder;
    for (auto bine_it = bine_program.post_order_blocks.rbegin(); bine_it != bine_program.post_order_blocks.rend();
         ++bine_it) {
        IR::Block* const bine_block = *bine_it;
        for (IR::Inst& bine_inst : bine_block->Instructions()) {
            const RegAccess bine_access = AccessOf(bine_inst);
            if (!bine_access.tag) {
                continue;
            }
            if (bine_access.write) {
                bine_builder.Write(bine_access.tag, bine_block, bine_inst.Arg(bine_inst.NumArgs() - 1));
            } else {
                bine_inst.ReplaceUsesWithAndRemove(bine_builder.Read(bine_access.tag, bine_block));
            }
        }
    }
    bine_builder.FillPhis();
    bine_builder.RemoveTrivialPhis();
}

} // namespace Shader::Optimization
