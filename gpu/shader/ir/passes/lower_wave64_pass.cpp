// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Compute shaders written for 64-lane waves on hosts with smaller subgroups (32): 64-bit ballots,
// reads of a fixed lane and the lane-below mask go through shared memory scratch (one dword per
// host subgroup). Only in control flow every invocation of the workgroup runs.
#include <algorithm>
#include <optional>
#include <vector>

#include "common/alignment.h"
#include "common/logging/log.h"
#include "shader/ir/breadth_first_search.h"
#include "shader/ir/ir_emitter.h"
#include "shader/ir/passes/ir_passes.h"
#include "shader/info.h"
#include "shader/profile.h"

namespace Shader::Optimization {

namespace {

bool IsDivergent(const IR::U1& condition) {
    if (condition.IsImmediate()) {
        return false;
    }
    const auto divergent_at = [](const IR::Inst* inst) -> std::optional<bool> {
        const IR::Opcode op = inst->GetOpcode();
        if (op == IR::Opcode::LaneId) {
            return std::optional<bool>{true};
        }
        if (op != IR::Opcode::GetAttributeU32) {
            return std::nullopt;
        }
        const bool local = inst->Arg(0).Attribute() == IR::Attribute::LocalInvocationId;
        return local ? std::optional<bool>{true} : std::nullopt;
    };
    return IR::BreadthFirstSearch(condition.Inst(), divergent_at).value_or(false);
}

/// The blocks outside divergent conditionals and outside loops (none if the structure is not
/// understood).
std::vector<IR::Block*> UniformBlocks(const IR::Program& program) {
    using Type = IR::AbstractSyntaxNode::Type;
    struct Conditional {
        const IR::Block* merge;
        bool diverges;
    };
    std::vector<IR::Block*> result;
    std::vector<Conditional> conditionals;
    std::vector<const IR::Block*> loops;
    u32 divergent_depth = 0;
    for (const auto& node : program.syntax_list) {
        switch (node.type) {
        case Type::If: {
            const bool diverges = IsDivergent(node.data.if_node.cond);
            conditionals.push_back({node.data.if_node.merge, diverges});
            divergent_depth += u32(diverges);
            break;
        }
        case Type::EndIf: {
            ASSERT(!conditionals.empty());
            const Conditional& current = conditionals.back();
            ASSERT(current.merge == node.data.end_if.merge);
            divergent_depth -= u32(current.diverges);
            conditionals.pop_back();
            break;
        }
        case Type::Loop:
            loops.push_back(node.data.loop.merge);
            break;
        case Type::Repeat: {
            const IR::Block* merge = node.data.repeat.merge;
            if (loops.size() > 0 && loops.back() == merge) {
                loops.pop_back();
                break;
            }
            return {};
        }
        case Type::Block:
            if (divergent_depth != 0 || !loops.empty()) {
                break;
            }
            result.push_back(node.data.block);
            break;
        default:
            break;
        }
    }
    if (conditionals.empty() && loops.empty()) {
        return result;
    }
    return {};
}

} // namespace

void LowerWave64BallotPass(IR::Program& program, const RuntimeInfo& runtime_info,
                           const Profile& profile) {
    const bool is_compute = program.info.hw_stage == HwStage::Compute;
    const bool lowers_wave64 = profile.subgroup_size != 64;
    if (!is_compute || !lowers_wave64) {
        return;
    }
    const auto [wg_x, wg_y, wg_z] = runtime_info.hw.cs.workgroup_size;
    const u32 num_threads = wg_x * (wg_y * wg_z);
    if (num_threads <= 32) {
        return;
    }
    std::vector<IR::Inst*> pending;
    const auto uniform_blocks = UniformBlocks(program);
    for (IR::Block* candidate_block : program.blocks) {
        const bool uniform_control = std::ranges::contains(uniform_blocks, candidate_block);
        const auto take = [&](IR::Inst& candidate) {
            if (!uniform_control) {
                LOG_WARNING(Render_Recompiler, "{} instruction in non uniform control flow",
                            candidate.GetOpcode());
                return;
            }
            pending.push_back(&candidate);
        };
        for (IR::Inst& inst : candidate_block->Instructions()) {
            switch (inst.GetOpcode()) {
            case IR::Opcode::ReadLane:
                if (inst.Arg(1).IsImmediate()) {
                    take(inst);
                }
                break;
            case IR::Opcode::Ballot: {
                // Ballots whose high half is read.
                bool reads_high_half = false;
                for (const IR::Use& use : inst.Uses()) {
                    if (use.user->GetOpcode() == IR::Opcode::UnpackUint2x32) {
                        reads_high_half = true;
                        break;
                    }
                }
                if (reads_high_half) {
                    take(inst);
                }
                break;
            }
            case IR::Opcode::GetAttributeU32: {
                const bool below_mask = inst.Arg(0).Attribute() == IR::Attribute::SubgroupLtMask;
                if (below_mask) {
                    pending.push_back(&inst);
                }
                break;
            }
            default:
                break;
            }
        }
    }
    if (pending.empty()) {
        return;
    }
    // The scratch after the shader's own shared memory.
    const auto& cs = runtime_info.hw.cs;
    const u32 scratch_base = Common::AlignUp(cs.shared_memory_size, sizeof(u64));
    const u32 waves = Common::AlignUp(num_threads, 64) / profile.subgroup_size;
    const u32 scratch_size = waves * sizeof(u32);
    program.info.shared_memory_scratch_size = scratch_base + scratch_size - cs.shared_memory_size;

    for (IR::Inst* instruction : pending) {
        LOG_INFO(Render_Recompiler, "Lowering wave64 instruction {}", instruction->GetOpcode());
        IR::IREmitter ir{*instruction->GetParent(),
                         IR::Block::InstructionList::s_iterator_to(*instruction)};
        const IR::U32 thread_index = ir.GetAttributeU32(IR::Attribute::LocalInvocationIndex);
        const IR::U32 wave_id = ir.ShiftRightLogical(thread_index, ir.Imm32(5u));
        const IR::U32 scratch_offset =
            ir.IAdd(ir.Imm32(scratch_base), ir.ShiftLeftLogical(wave_id, ir.Imm32(2u)));
        constexpr u32 kMaskBits{32};
        switch (instruction->GetOpcode()) {
        case IR::Opcode::Ballot: {
            // Each 32-lane half writes its mask; the 64-bit mask is both, read back.
            const IR::U1 vote = IR::U1{instruction->Arg(0)};
            const IR::U64 ballot = ir.Ballot(vote);
            const IR::Value halves = ir.UnpackUint2x32(ballot);
            const IR::U32 low_half = IR::U32{ir.CompositeExtract(halves, 0)};
            ir.WriteShared(kMaskBits, low_half, scratch_offset);
            ir.Barrier();
            const IR::U64 loaded_mask = IR::U64{ir.LoadShared(64, false, scratch_offset)};
            ir.Barrier();
            instruction->ReplaceUsesWithAndRemove(loaded_mask);
            break;
        }
        case IR::Opcode::ReadLane: {
            // Each half publishes its lane's value; the one of the lane's half is read.
            const IR::U32 lane_number = IR::U32{instruction->Arg(1)};
            const IR::U32 lane_in_half = ir.BitwiseAnd(lane_number, ir.Imm32(31u));
            const IR::U32 half_index = ir.ShiftRightLogical(lane_number, ir.Imm32(5u));
            const IR::U32 lane_value =
                ir.ReadLane(IR::U32{instruction->Arg(0)}, lane_in_half);
            ir.WriteShared(kMaskBits, lane_value, scratch_offset);
            ir.Barrier();
            const IR::U32 aligned_offset = ir.BitwiseAnd(scratch_offset, ir.Imm32(~7u));
            const IR::U32 slot =
                ir.IAdd(aligned_offset, ir.ShiftLeftLogical(half_index, ir.Imm32(2u)));
            const IR::U32 value = IR::U32{ir.LoadShared(kMaskBits, false, slot)};
            ir.Barrier();
            instruction->ReplaceUsesWithAndRemove(value);
            break;
        }
        default: {
            // SubgroupLtMask over 64 lanes: (1 << lane) - 1, low or high dword.
            const IR::U32 lane = ir.BitwiseAnd(thread_index, ir.Imm32(63u));
            const IR::U64 one = ir.Imm64(u64{1});
            const IR::U64 shifted = ir.ShiftLeftLogical(one, lane);
            const IR::U64 mask = ir.ISub(shifted, one);
            const IR::Value halves = ir.UnpackUint2x32(mask);
            instruction->ReplaceUsesWithAndRemove(
                ir.CompositeExtract(halves, instruction->Arg(1).U32()));
            break;
        }
        }
    }
}

} // namespace Shader::Optimization
