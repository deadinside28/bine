// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Simplifies networks of phis, taken as strongly connected components (Tarjan):
//  - an SCC whose outside operands all come from the same one-operand instruction (a conversion,
//    a component extract) merges the operands instead, and the instruction is applied once after
//    the phis; this may make the SCCs that use it foldable in turn;
//  - SCCs of the same shape (phis in the same blocks, the same internal edges) with the same
//    outside operands are duplicates: the uses of one take the other, which may make the SCCs
//    using them duplicates in turn.
#include <algorithm>
#include <functional>
#include <limits>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

#include <boost/container/small_vector.hpp>

#include "common/assert.h"
#include "common/hash.h"
#include "shader/frontend/cfg.h"
#include "shader/ir/passes/expression_elimination.h"
#include "shader/ir/passes/ir_passes.h"
#include "shader/ir/program.h"

namespace Shader::Optimization {

namespace {

using IR::Opcode;
using InstList = boost::container::small_vector<IR::Inst*, 4>;

bool IsCompositeExtract(Opcode bine_op) {
    return bine_op == Opcode::CompositeExtractU32x2 || bine_op == Opcode::CompositeExtractU32x3 ||
           bine_op == Opcode::CompositeExtractU32x4;
}

/// The instruction applied to every outside operand of an SCC.
struct CommonOp {
    Opcode op{Opcode::Void};
    u32 extract_comp{};
};

bool InSameScc(const IR::Inst* bine_arg, const IR::Inst* bine_phi) {
    return bine_arg->GetOpcode() == Opcode::Phi && bine_arg->scc_index == bine_phi->scc_index;
}

/// The index of `phi` in `phis`.
std::ptrdiff_t PositionIn(const InstList& bine_phis, const IR::Inst* bine_phi) {
    return std::distance(bine_phis.begin(), std::ranges::find(bine_phis, bine_phi));
}

struct PhiScc {
    bool queued{};
    bool dead{};
    u64 hash{};
    InstList phis;

    /// Whether every outside operand is the same one-operand instruction (or the same component
    /// extract); InverseBallot stays (the ballot passes need it at the operand).
    bool FindCommonOp(CommonOp& bine_out) const {
        bine_out = {};
        for (const IR::Inst* const bine_phi : phis) {
            for (size_t bine_i = 0; bine_i < bine_phi->NumArgs(); ++bine_i) {
                if (bine_phi->Arg(bine_i).IsImmediate()) {
                    return false;
                }
                const IR::Inst* const bine_arg = bine_phi->Arg(bine_i).Inst();
                if (bine_arg->GetOpcode() == Opcode::Phi) {
                    if (InSameScc(bine_arg, bine_phi)) {
                        continue;
                    }
                    return false;
                }
                const Opcode bine_op = bine_arg->GetOpcode();
                if (bine_out.op == Opcode::Void) {
                    bine_out.op = bine_op;
                    if (IsCompositeExtract(bine_op)) {
                        bine_out.extract_comp = bine_arg->Arg(1).U32();
                    } else if (bine_arg->NumArgs() != 1 || bine_op == Opcode::InverseBallot) {
                        return false;
                    }
                } else if (bine_op != bine_out.op ||
                           (IsCompositeExtract(bine_op) && bine_arg->Arg(1).U32() != bine_out.extract_comp)) {
                    return false;
                }
            }
        }
        ASSERT(bine_out.op != Opcode::Void);
        return true;
    }

    /// The phis of other SCCs using this one.
    InstList OutsidePhiUsers() const {
        InstList bine_users;
        for (const IR::Inst* const bine_phi : phis) {
            for (const auto& [user, operand] : bine_phi->Uses()) {
                if (user->GetOpcode() == Opcode::Phi && user->scc_index != bine_phi->scc_index) {
                    bine_users.push_back(user);
                }
            }
        }
        return bine_users;
    }

    /// Phis merge the operands' operands; the outside uses take the common op applied after the
    /// phis.
    void FoldCommonOp(const CommonOp& bine_common) {
        const IR::Type bine_type = IR::ArgTypeOf(bine_common.op, 0);
        for (IR::Inst* const bine_phi : phis) {
            for (size_t bine_i = 0; bine_i < bine_phi->NumArgs(); ++bine_i) {
                const IR::Inst* const bine_arg = bine_phi->Arg(bine_i).Inst();
                if (bine_arg->GetOpcode() != Opcode::Phi) {
                    bine_phi->SetArg(bine_i, bine_arg->Arg(0));
                }
            }
            bine_phi->SetRegTag(IR::EMPTY_REG_TAG);
            bine_phi->SetFlags(bine_type);

            IR::Block* const bine_block = bine_phi->GetParent();
            IR::Inst* bine_replacement{};
            // (New uses go to the front: the replacement's own use is not visited.)
            const auto& bine_uses = bine_phi->Uses();
            for (auto bine_it = bine_uses.begin(); bine_it != bine_uses.end();) {
                const auto [user, operand] = *bine_it++;
                if (InSameScc(user, bine_phi)) {
                    continue;
                }
                if (!bine_replacement) {
                    const auto bine_afterPhis = std::ranges::find_if_not(bine_block->Instructions(), IR::IsPhi);
                    if (IsCompositeExtract(bine_common.op)) {
                        bine_replacement = &*bine_block->PrependNewInst(
                            bine_afterPhis, bine_common.op,
                            {IR::Value{bine_phi}, IR::Value{bine_common.extract_comp}});
                    } else {
                        bine_replacement =
                            &*bine_block->PrependNewInst(bine_afterPhis, bine_common.op, {IR::Value{bine_phi}});
                    }
                }
                user->SetArg(operand, IR::Value{bine_replacement});
            }
        }
    }

    /// A hash of the shape: phi count, blocks (by program address, deterministic), immediates,
    /// and the internal edges.
    void ComputeShapeHash() {
        hash = HashCombine(0ull, phis.size());
        for (const IR::Inst* const bine_phi : phis) {
            const IR::Block* const bine_block = bine_phi->GetParent();
            hash = HashCombine(hash, bine_block->cfg_block ? u64(bine_block->cfg_block->begin)
                                                      : u64(bine_block->po_index));
            for (size_t bine_i = 0; bine_i < bine_phi->NumArgs(); ++bine_i) {
                const IR::Value bine_arg = bine_phi->Arg(bine_i);
                hash = HashCombine(hash, bine_arg.IsImmediate());
                if (bine_arg.IsImmediate()) {
                    hash = HashCombine(hash, bine_arg.Hash());
                    continue;
                }
                const bool bine_internal = InSameScc(bine_arg.Inst(), bine_phi);
                hash = HashCombine(hash, bine_internal);
                if (bine_internal) {
                    hash = HashCombine(hash, PositionIn(phis, bine_arg.Inst()));
                }
            }
        }
    }

    /// The same shape with the same outside operands.
    bool IsSameAs(const PhiScc& bine_other) const {
        if (phis.size() != bine_other.phis.size()) {
            return false;
        }
        for (size_t bine_i = 0; bine_i < phis.size(); ++bine_i) {
            const IR::Inst* const bine_a = phis[bine_i];
            const IR::Inst* const bine_b = bine_other.phis[bine_i];
            if (bine_a->GetParent() != bine_b->GetParent()) {
                return false;
            }
            for (size_t bine_j = 0; bine_j < bine_a->NumArgs(); ++bine_j) {
                const IR::Value bine_valueA = bine_a->Arg(bine_j);
                const IR::Value bine_valueB = bine_b->Arg(bine_j);
                if (bine_valueA.IsImmediate() != bine_valueB.IsImmediate()) {
                    return false;
                }
                if (bine_valueA.IsImmediate()) {
                    if (bine_valueA.Hash() != bine_valueB.Hash()) {
                        return false;
                    }
                    continue;
                }
                const IR::Inst* const bine_argA = bine_valueA.Inst();
                const IR::Inst* const bine_argB = bine_valueB.Inst();
                if (bine_argA->GetOpcode() != bine_argB->GetOpcode()) {
                    return false;
                }
                if (bine_argA->GetOpcode() == Opcode::Phi) {
                    if (bine_argA->Flags<IR::Type>() != bine_argB->Flags<IR::Type>()) {
                        return false;
                    }
                    const bool bine_internal = bine_argA->scc_index == bine_a->scc_index;
                    if (bine_internal != (bine_argB->scc_index == bine_b->scc_index)) {
                        return false;
                    }
                    if (bine_internal) {
                        if (PositionIn(phis, bine_argA) != PositionIn(bine_other.phis, bine_argB)) {
                            return false;
                        }
                        continue;
                    }
                }
                if (bine_argA != bine_argB) {
                    return false;
                }
            }
        }
        return true;
    }
};

/// Tarjan's algorithm over the phi graph (iterative), numbering the phis' scc_index.
class SccFinder {
public:
    explicit SccFinder(std::span<IR::Inst* const> bine_allPhis) {
        nodes.reserve(bine_allPhis.size());
        for (IR::Inst* const bine_phi : bine_allPhis) {
            if (nodes[bine_phi].index == Unvisited) {
                Visit(bine_phi);
            }
        }
        for (u32 bine_i = 0; bine_i < sccs.size(); bine_i++) {
            for (IR::Inst* const bine_phi : sccs[bine_i].phis) {
                bine_phi->scc_index = bine_i;
            }
        }
    }

    std::vector<PhiScc> sccs;

private:
    static constexpr u32 Unvisited = std::numeric_limits<u32>::max();

    struct Node {
        u32 index{Unvisited};
        u32 lowlink{Unvisited};
        bool on_stack{};
    };
    struct Frame {
        IR::Inst* phi;
        size_t next_arg;
    };

    void Push(IR::Inst* bine_phi, Node& bine_node) {
        bine_node.index = counter;
        bine_node.lowlink = counter++;
        bine_node.on_stack = true;
        stack.push_back(bine_phi);
        dfs.push_back({bine_phi, 0});
    }

    void Visit(IR::Inst* bine_root) {
        Push(bine_root, nodes[bine_root]);
        while (!dfs.empty()) {
            auto& [phi, next_arg] = dfs.back();
            Node& bine_node = nodes[phi];
            bool bine_descended = false;
            for (; next_arg < phi->NumArgs(); next_arg++) {
                const IR::Value bine_value = phi->Arg(next_arg);
                if (bine_value.IsImmediate() || bine_value.Inst()->GetOpcode() != Opcode::Phi) {
                    continue;
                }
                IR::Inst* const bine_arg = bine_value.Inst();
                Node& bine_argNode = nodes[bine_arg];
                if (bine_argNode.index == Unvisited) {
                    next_arg++;
                    Push(bine_arg, bine_argNode);
                    bine_descended = true;
                    break;
                }
                if (bine_argNode.on_stack) {
                    bine_node.lowlink = std::min(bine_node.lowlink, bine_argNode.index);
                }
            }
            if (bine_descended) {
                continue;
            }
            if (bine_node.lowlink == bine_node.index) {
                PhiScc& bine_scc = sccs.emplace_back();
                IR::Inst* bine_member;
                do {
                    bine_member = stack.back();
                    stack.pop_back();
                    nodes[bine_member].on_stack = false;
                    bine_scc.phis.push_back(bine_member);
                } while (bine_member != phi);
            }
            const u32 bine_lowlink = bine_node.lowlink;
            dfs.pop_back();
            if (!dfs.empty()) {
                Node& bine_parent = nodes[dfs.back().phi];
                bine_parent.lowlink = std::min(bine_parent.lowlink, bine_lowlink);
            }
        }
    }

    std::unordered_map<IR::Inst*, Node> nodes;
    InstList stack;
    boost::container::small_vector<Frame, 8> dfs;
    u32 counter{0};
};

void FoldCommonOps(std::vector<PhiScc>& bine_sccs) {
    std::vector<u32> bine_worklist;
    bine_worklist.reserve(bine_sccs.size());
    for (u32 bine_i = 0; bine_i < bine_sccs.size(); bine_i++) {
        bine_worklist.push_back(bine_i);
        bine_sccs[bine_i].queued = true;
    }
    while (!bine_worklist.empty()) {
        PhiScc& bine_scc = bine_sccs[bine_worklist.back()];
        bine_worklist.pop_back();
        bine_scc.queued = false;

        CommonOp bine_op;
        if (!bine_scc.FindCommonOp(bine_op)) {
            continue;
        }
        const InstList bine_users = bine_scc.OutsidePhiUsers();
        do {
            bine_scc.FoldCommonOp(bine_op);
        } while (bine_scc.FindCommonOp(bine_op));
        for (IR::Inst* const bine_user : bine_users) {
            if (!std::exchange(bine_sccs[bine_user->scc_index].queued, true)) {
                bine_worklist.push_back(bine_user->scc_index);
            }
        }
    }
}

void Deduplicate(std::vector<PhiScc>& bine_sccs) {
    struct Group {
        boost::container::small_vector<u32, 4> members;
        bool pending{};
    };
    // Keyed by the shape hash itself; the worklist follows this map's order.
    std::unordered_map<u64, Group, std::identity> bine_groups;
    for (size_t bine_i = 0; bine_i < bine_sccs.size(); ++bine_i) {
        bine_sccs[bine_i].ComputeShapeHash();
        bine_groups[bine_sccs[bine_i].hash].members.emplace_back(bine_i);
    }
    std::vector<Group*> bine_worklist;
    bine_worklist.reserve(bine_groups.size());
    for (auto& [hash, group] : bine_groups) {
        if (group.members.size() > 1) {
            bine_worklist.push_back(&group);
            group.pending = true;
        }
    }

    // The uses of `dup` take `keep`; SCCs using `dup` may have become duplicates.
    const auto bine_replace = [&](const PhiScc& bine_keep, const PhiScc& bine_dup) {
        for (size_t bine_k = 0; bine_k < bine_dup.phis.size(); bine_k++) {
            IR::Inst* const bine_oldPhi = bine_dup.phis[bine_k];
            const auto bine_uses = bine_oldPhi->Uses();
            for (const auto& [user, operand] : bine_uses) {
                if (user->GetOpcode() == Opcode::Phi) {
                    if (user->scc_index == bine_oldPhi->scc_index) {
                        continue;
                    }
                    Group& bine_userGroup = bine_groups[bine_sccs[user->scc_index].hash];
                    if (!std::exchange(bine_userGroup.pending, true)) {
                        bine_worklist.push_back(&bine_userGroup);
                    }
                }
                if (user->GetOpcode() != Opcode::Void) {
                    user->SetArg(operand, IR::Value{bine_keep.phis[bine_k]});
                    RunLocalCSE(user->GetParent());
                }
            }
        }
    };

    while (!bine_worklist.empty()) {
        Group* const bine_group = bine_worklist.back();
        bine_worklist.pop_back();
        bine_group->pending = false;
        for (size_t bine_i = 0; bine_i < bine_group->members.size(); ++bine_i) {
            const PhiScc& bine_keep = bine_sccs[bine_group->members[bine_i]];
            if (bine_keep.dead) {
                continue;
            }
            for (size_t bine_j = bine_i + 1; bine_j < bine_group->members.size(); ++bine_j) {
                PhiScc& bine_dup = bine_sccs[bine_group->members[bine_j]];
                if (bine_dup.dead || !bine_keep.IsSameAs(bine_dup)) {
                    continue;
                }
                bine_replace(bine_keep, bine_dup);
                bine_dup.dead = true;
            }
        }
    }
}

} // namespace

void PhiSimplificationPass(IR::Program& bine_program) {
    std::vector<IR::Inst*> bine_allPhis;
    for (IR::Block* const bine_block : bine_program.blocks) {
        for (IR::Inst& bine_inst : bine_block->Instructions()) {
            if (bine_inst.GetOpcode() != Opcode::Phi) {
                break;
            }
            bine_allPhis.push_back(&bine_inst);
        }
    }
    SccFinder bine_finder{bine_allPhis};
    FoldCommonOps(bine_finder.sccs);
    Deduplicate(bine_finder.sccs);
}

} // namespace Shader::Optimization
