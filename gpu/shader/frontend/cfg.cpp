// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shader/frontend/cfg.h"

#include <algorithm>
#include <optional>

#include "common/assert.h"
#include "common/logging/log.h"

namespace Shader::Gcn {

using GcnIsa::InstCategory;
using GcnIsa::Opcode;
using GcnIsa::OperandField;

namespace {

/// The condition under which a block ending in `inst` takes its branch.
IR::Condition ConditionOf(const GcnInst& bine_inst) {
    if (bine_inst.IsCmpx()) {
        return IR::Condition::Execnz;
    }
    switch (bine_inst.opcode) {
    case Opcode::S_CBRANCH_EXECNZ:
        return IR::Condition::Execnz;
    case Opcode::S_CBRANCH_EXECZ:
    [[fallthrough]];
        return IR::Condition::Execz;
    case Opcode::S_CBRANCH_VCCNZ:
        return IR::Condition::Vccnz;
    case Opcode::S_CBRANCH_VCCZ:
    [[fallthrough]];
        return IR::Condition::Vccz;
    case Opcode::S_CBRANCH_SCC1:
        return IR::Condition::Scc1;
    case Opcode::S_CBRANCH_SCC0:
    [[fallthrough]];
        return IR::Condition::Scc0;
    default:
        return IR::Condition::True;
    }
}

/// Scalar instructions, branches and lane accesses run whatever the EXEC mask.
bool IgnoresExec(const GcnInst& bine_inst) {
    switch (bine_inst.category) {
    case InstCategory::ScalarALU:
    case InstCategory::ScalarMemory:
    case InstCategory::FlowControl:
        return true;
    default:
        break;
    }
    return bine_inst.opcode == Opcode::V_READLANE_B32 || bine_inst.opcode == Opcode::V_WRITELANE_B32 ||
           bine_inst.opcode == Opcode::V_READFIRSTLANE_B32;
}

/// The target of an S_SETPC_B64 that jumps by an offset from S_GETPC_B64:
///   s_getpc_b64 s[n:n+1]; ...; s_add_u32/s_sub_u32 sn, sn, literal; ...; s_setpc_b64 s[n:n+1]
std::optional<u32> SetPcTarget(std::span<const GcnInst> bine_list, u32 bine_setpcIndex,
                               std::span<const u32> bine_pcOf) {
    if (bine_setpcIndex < 3) {
        return std::nullopt;
    }
    const auto& bine_getpc = bine_list[bine_setpcIndex - 3];
    const auto& bine_arith = bine_list[bine_setpcIndex - 2];
    const auto& bine_setpc = bine_list[bine_setpcIndex];
    const bool bine_add = bine_arith.opcode == Opcode::S_ADD_U32;
    if (bine_getpc.opcode != Opcode::S_GETPC_B64 || (!bine_add && bine_arith.opcode != Opcode::S_SUB_U32) ||
        bine_setpc.opcode != Opcode::S_SETPC_B64 || bine_getpc.dst[0].code != bine_setpc.src[0].code ||
        bine_arith.dst[0].code != bine_setpc.src[0].code || bine_arith.src_count < 2 ||
        bine_arith.src[1].field != OperandField::LiteralConst) {
        return std::nullopt;
    }
    const s32 bine_offset = bine_add ? s32(bine_arith.src[1].code) : -s32(bine_arith.src[1].code);
    const u32 bine_base = bine_pcOf[bine_setpcIndex - 3] + bine_getpc.length;
    return u32(s32(bine_base) + bine_offset) & ~0x3u;
}

/// Where the branch ending at `index` (at byte address `pc`) goes.
u32 BranchTargetOf(std::span<const GcnInst> bine_list, u32 bine_index, std::span<const u32> bine_pcOf,
                   u32 bine_pc) {
    const auto& bine_inst = bine_list[bine_index];
    if (bine_inst.opcode != Opcode::S_SETPC_B64) {
        return bine_inst.BranchTarget(bine_pc);
    }
    const auto bine_target = SetPcTarget(bine_list, bine_index, bine_pcOf);
    ASSERT_MSG(bine_target, "S_SETPC_B64 at {:#x} (instruction {}) without a recognized offset", bine_pc,
               bine_index);
    return *bine_target;
}

} // namespace

CFG::CFG(Common::ObjectPool<Block>& bine_blockPool, std::span<const GcnInst> bine_instList)
    : block_pool{bine_blockPool}, inst_list{bine_instList} {
    FindLabels();
    MakeBlocks();
    LinkBlocks();
    SplitDivergenceScopes();
    RemoveUnreachableBlocks();
}

void CFG::FindLabels() {
    index_to_pc.resize(inst_list.size() + 1);
    labels.reserve(32);
    labels.push_back(0); // the entry
    u32 bine_pc = 0;
    for (u32 bine_i = 0; bine_i < inst_list.size(); ++bine_i) {
        index_to_pc[bine_i] = bine_pc;
        const auto& bine_inst = inst_list[bine_i];
        const u32 bine_next = bine_pc + bine_inst.length;
        if (bine_inst.IsUnconditionalBranch()) {
            labels.push_back(BranchTargetOf(inst_list, bine_i, index_to_pc, bine_pc));
            labels.push_back(bine_next); // the branch ends its block
        } else if (bine_inst.IsConditionalBranch()) {
            const u32 bine_target = bine_inst.BranchTarget(bine_pc);
            if (bine_target != bine_next) {
                labels.push_back(bine_target);
                labels.push_back(bine_next);
            }
        } else if (bine_inst.opcode == Opcode::S_ENDPGM) {
            labels.push_back(bine_next);
        }
        bine_pc = bine_next;
    }
    index_to_pc[inst_list.size()] = bine_pc;
    std::ranges::sort(labels);
    labels.erase(std::unique(labels.begin(), labels.end()), labels.end());
}

u32 CFG::IndexOf(u32 bine_pc) const {
    if (bine_pc == 0) {
        return 0;
    }
    const auto bine_it = std::ranges::lower_bound(index_to_pc, bine_pc);
    ASSERT(bine_it != index_to_pc.end() || bine_pc > index_to_pc.back());
    return u32(bine_it - index_to_pc.begin());
}

Block& CFG::BlockAt(u32 bine_pc) {
    const auto bine_it = std::ranges::lower_bound(blocks.blocks, bine_pc, {}, &Block::begin);
    ASSERT_MSG(bine_it != blocks.blocks.end() && (*bine_it)->begin == bine_pc, "no block at {:#x}", bine_pc);
    return **bine_it;
}

void CFG::MakeBlocks() {
    // A block from each label to the next (the last label is the program's end).
    for (size_t bine_i = 0; bine_i + 1 < labels.size(); ++bine_i) {
        const u32 bine_endIndex = IndexOf(labels[bine_i + 1]) - 1;
        Block* bine_block = block_pool.Create();
        bine_block->begin = labels[bine_i];
        bine_block->end = labels[bine_i + 1];
        bine_block->begin_index = IndexOf(labels[bine_i]);
        bine_block->end_index = bine_endIndex;
        bine_block->end_inst = inst_list[bine_endIndex];
        bine_block->cond = ConditionOf(bine_block->end_inst);
        blocks.blocks.push_back(bine_block);
    }
}

void CFG::LinkBlocks() {
    for (Block* bine_block : blocks.blocks) {
        const auto& bine_endInst = bine_block->end_inst;
        if (!bine_endInst.IsTerminateInstruction()) {
            // Falls through to the next block.
            Block& bine_next = BlockAt(bine_block->end);
            bine_block->branch_true = &bine_next;
            bine_block->end_class = EndClass::Branch;
            ++bine_next.num_predecessors;
            continue;
        }
        const u32 bine_branchPc = bine_block->end - bine_endInst.length;
        if (bine_endInst.opcode == Opcode::S_ENDPGM) {
            bine_block->end_class = EndClass::Exit;
            continue;
        }
        const u32 bine_target = BranchTargetOf(inst_list, bine_block->end_index, index_to_pc, bine_branchPc);
        if (bine_endInst.IsUnconditionalBranch()) {
            Block& bine_taken = BlockAt(bine_target);
            bine_block->branch_true = &bine_taken;
            bine_block->end_class = EndClass::Branch;
            ++bine_taken.num_predecessors;
        } else if (bine_endInst.IsConditionalBranch()) {
            Block& bine_next = BlockAt(bine_block->end);
            bine_block->end_class = EndClass::Branch;
            if (bine_target != bine_block->end) {
                Block& bine_taken = BlockAt(bine_target);
                bine_block->branch_true = &bine_taken;
                bine_block->branch_false = &bine_next;
                ++bine_taken.num_predecessors;
            } else {
                // A branch to the next instruction.
                bine_block->branch_true = &bine_next;
                bine_block->cond = IR::Condition::True;
            }
            ++bine_next.num_predecessors;
        } else {
            UNREACHABLE_MSG("branch {} at {:#x}", GcnIsa::NameOf(bine_endInst.opcode), bine_branchPc);
        }
    }
}

void CFG::SplitDivergenceScopes() {
    // A scope opens where EXEC is narrowed (saving it, or masking it out after a save) ...
    const auto bine_opens = [](const GcnInst& bine_inst) {
        return bine_inst.opcode == Opcode::S_AND_SAVEEXEC_B64 ||
               (bine_inst.opcode == Opcode::S_ANDN2_B64 && bine_inst.dst[0].field == OperandField::ExecLo) ||
               bine_inst.IsCmpx();
    };
    // ... and closes where EXEC is restored, at the branch skipping it, or at the end.
    const auto bine_closes = [](const GcnInst& bine_inst) {
        return (bine_inst.opcode == Opcode::S_MOV_B64 && bine_inst.dst[0].field == OperandField::ExecLo) ||
               bine_inst.opcode == Opcode::S_CBRANCH_EXECZ || bine_inst.opcode == Opcode::S_ENDPGM ||
               (bine_inst.opcode == Opcode::S_ANDN2_B64 && bine_inst.dst[0].field == OperandField::ExecLo);
    };
    auto& bine_list = blocks.blocks;
    // The blocks inserted below are visited as well.
    for (size_t bine_b = 0; bine_b < bine_list.size(); ++bine_b) {
        Block* const bine_parent = bine_list[bine_b];
        size_t bine_insertAt = bine_b + 1;
        s32 bine_scopeBegin = -1;
        for (u32 bine_index = bine_parent->begin_index; bine_index <= bine_parent->end_index; ++bine_index) {
            const auto& bine_inst = inst_list[bine_index];
            const bool bine_close = bine_closes(bine_inst);
            if ((bine_close || bine_index == bine_parent->end_index) && bine_scopeBegin != -1) {
                // An empty scope, or one whose instructions all ignore EXEC, needs no block.
                const bool bine_empty = bine_index - bine_scopeBegin == 1 && bine_close;
                const auto bine_bodyFirst = inst_list.begin() + bine_scopeBegin + 1;
                const auto bine_bodyEnd = inst_list.begin() + bine_index + !bine_close;
                if (!bine_empty && !std::all_of(bine_bodyFirst, bine_bodyEnd, IgnoresExec)) {
                    // The instructions from the first to the last one EXEC affects.
                    s32 bine_first = bine_scopeBegin;
                    do {
                        ++bine_first;
                    } while (IgnoresExec(inst_list[bine_first]));
                    s32 bine_last = s32(bine_index);
                    while (IgnoresExec(inst_list[bine_last])) {
                        --bine_last;
                    }
                    Block* bine_scope = block_pool.Create();
                    bine_scope->begin = index_to_pc[bine_first];
                    bine_scope->end = index_to_pc[bine_last];
                    bine_scope->begin_index = u32(bine_first);
                    bine_scope->end_index = u32(bine_last);
                    bine_scope->end_inst = inst_list[bine_last];
                    bine_scope->num_predecessors = 1;
                    bine_list.insert(bine_list.begin() + bine_insertAt++, bine_scope);
                    bine_scope->cond = IR::Condition::True;
                    bine_scope->branch_false = nullptr;
                    if (u32(bine_last) != bine_parent->end_index) {
                        // The rest of the parent goes to an epilogue block both reach.
                        Block* bine_epilogue = block_pool.Create();
                        bine_epilogue->begin = index_to_pc[bine_last + 1];
                        bine_epilogue->end = bine_parent->end;
                        bine_epilogue->begin_index = u32(bine_last + 1);
                        bine_epilogue->end_index = bine_parent->end_index;
                        bine_epilogue->end_inst = bine_parent->end_inst;
                        bine_epilogue->cond = bine_parent->cond;
                        bine_epilogue->end_class = bine_parent->end_class;
                        bine_epilogue->branch_true = bine_parent->branch_true;
                        bine_epilogue->branch_false = bine_parent->branch_false;
                        bine_epilogue->num_predecessors = 2;
                        bine_list.insert(bine_list.begin() + bine_insertAt++, bine_epilogue);
                        bine_scope->branch_true = bine_epilogue;
                        bine_parent->branch_false = bine_epilogue;
                    } else {
                        // The scope ends the parent: both go where the parent went.
                        ASSERT(bine_parent->cond == IR::Condition::True && bine_parent->branch_true);
                        bine_scope->branch_true = bine_parent->branch_true;
                        bine_parent->branch_false = bine_parent->branch_true;
                        ++bine_parent->branch_true->num_predecessors;
                    }
                    // The parent ends right before the scope and enters it when a lane is on.
                    const u32 bine_parentLast = u32(bine_first - 1);
                    bine_parent->end = index_to_pc[bine_parentLast];
                    bine_parent->end_index = bine_parentLast;
                    bine_parent->end_inst = inst_list[bine_parentLast];
                    bine_parent->cond = IR::Condition::Execnz;
                    bine_parent->end_class = EndClass::Branch;
                    bine_parent->branch_true = bine_scope;
                }
                bine_scopeBegin = -1;
            }
            if (bine_opens(bine_inst)) {
                bine_scopeBegin = s32(bine_index);
            }
        }
    }
}

void CFG::RemoveUnreachableBlocks() {
    auto& bine_list = blocks.blocks;
    std::erase_if(bine_list, [bine_first = bine_list.empty() ? nullptr : bine_list.front()](const Block* bine_block) {
        if (bine_block == bine_first || bine_block->num_predecessors != 0) {
            return false;
        }
        LOG_WARNING(Render_Recompiler, "Removing unreachable block begin={:#x}", bine_block->begin);
        return true;
    });
}

} // namespace Shader::Gcn
