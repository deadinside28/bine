// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "shader/v2/plan/wave_plan.h"

#include <array>
#include <vector>

#include "shader/v2/ir/uses.h"

namespace GcnV2::Plan {

bool RequiresWave64(const Ir::Program& program, Core::ShaderStage stage,
                    const WavePlanOptions& opts) noexcept {
    // Native 32-lane architectures (PC DXVK/Vulkan/DXBC, Metal simdgroup=32) do not require
    // 64-lane lockstep unless an unsupported/opaque wave-64 construct was flagged.
    if (program.reg_model != nullptr && program.reg_model->native_wave_size <= 32) {
        return false;
    }

    if (program.order_fallback || program.memory_unsupported != 0 ||
        program.alu_unsupported != 0) {
        return true;
    }
    if (opts.swizzle_nodes != 0 || opts.gds_uses != 0) {
        return true;
    }

    const bool tess_lds = stage == Core::ShaderStage::TessControl ||
                          stage == Core::ShaderStage::TessEval;
    if (!tess_lds && opts.shared_uses != 0) {
        return true;
    }

    const bool local =
        (stage == Core::ShaderStage::Fragment || stage == Core::ShaderStage::Vertex) &&
        opts.allow_local_lane_masks;

    const auto is_exec_var = [&](u32 var) noexcept -> bool {
        return var != Ir::NoVar && program.reg_model != nullptr &&
               program.reg_model->IsExecVar(u16(var));
    };

    const u32 value_count = u32(program.values.size());
    const u32 block_count = u32(program.blocks.size());
    const u32 mem_count = u32(program.mem.size());

    Ir::UseIndex mask_uses;
    bool mask_uses_built = false;
    const auto mask_is_local = [&](u32 id) -> bool {
        if (id == Ir::NoValue || id >= value_count) {
            return false;
        }
        if (!mask_uses_built) {
            mask_uses = Ir::BuildUses(program);
            mask_uses_built = true;
        }
        std::vector<u8> visited(value_count, 0);
        std::vector<u32> worklist;
        visited[id] = 1;
        worklist.push_back(id);
        while (!worklist.empty()) {
            const u32 cur = worklist.back();
            worklist.pop_back();
            for (const Ir::Use& use : mask_uses.UsesOf(cur)) {
                if (use.kind != Ir::UseKind::Inst || use.block >= block_count) {
                    return false;
                }
                const Ir::Block& blk = program.blocks[use.block];
                if (use.index >= blk.insts.size()) {
                    return false;
                }
                const Ir::Inst& user = blk.insts[use.index];
                switch (user.op) {
                case Ir::Op::LaneSelect:
                case Ir::Op::LaneMask:
                case Ir::Op::LaneRegionBegin:
                case Ir::Op::LaneRegionEnd:
                    break;
                case Ir::Op::And:
                case Ir::Op::Or:
                case Ir::Op::Xor:
                case Ir::Op::Not:
                case Ir::Op::Copy:
                case Ir::Op::QuadMask:
                case Ir::Op::Select: {
                    if (user.op == Ir::Op::Select && use.arg == 0) {
                        return false;
                    }
                    if (user.result == Ir::NoValue || user.result >= value_count) {
                        return false;
                    }
                    if (!visited[user.result]) {
                        visited[user.result] = 1;
                        worklist.push_back(user.result);
                    }
                    break;
                }
                case Ir::Op::Lo32:
                case Ir::Op::Hi32: {
                    if (user.result == Ir::NoValue || user.result >= value_count) {
                        return false;
                    }
                    const bool want_lo = user.op == Ir::Op::Lo32;
                    for (const Ir::Use& hu : mask_uses.UsesOf(user.result)) {
                        if (hu.kind != Ir::UseKind::Inst || hu.block >= block_count) {
                            return false;
                        }
                        const Ir::Block& hblk = program.blocks[hu.block];
                        if (hu.index >= hblk.insts.size()) {
                            return false;
                        }
                        const Ir::Inst& m = hblk.insts[hu.index];
                        const auto m_args = program.Args(m);
                        if (m.op != Ir::Op::Make64 || m_args.size() != 2 ||
                            hu.arg != (want_lo ? 0u : 1u) || m.result == Ir::NoValue ||
                            m.result >= value_count) {
                            return false;
                        }
                        const u32 other_id = m_args[want_lo ? 1u : 0u];
                        if (other_id >= value_count) {
                            return false;
                        }
                        const Ir::ValueInfo& ov = program.values[other_id];
                        if (ov.kind != Ir::ValueKind::Inst || ov.block >= block_count) {
                            return false;
                        }
                        const Ir::Block& oblk = program.blocks[ov.block];
                        if (ov.index >= oblk.insts.size()) {
                            return false;
                        }
                        const Ir::Inst& other = oblk.insts[ov.index];
                        const auto o_args = program.Args(other);
                        if (other.op != (want_lo ? Ir::Op::Hi32 : Ir::Op::Lo32) ||
                            o_args.size() != 1 || o_args[0] != cur) {
                            return false;
                        }
                        if (!visited[m.result]) {
                            visited[m.result] = 1;
                            worklist.push_back(m.result);
                        }
                    }
                    break;
                }
                case Ir::Op::ICmp:
                    if (user.result == Ir::NoValue || mask_uses.HasUses(user.result)) {
                        return false;
                    }
                    break;
                default:
                    if (!Ir::IsMemoryOp(user.op) || user.imm >= mem_count) {
                        return false;
                    }
                    {
                        const Ir::MemInfo& umem = program.mem[user.imm];
                        if (umem.exec_arg == Ir::NoArg || use.arg != umem.exec_arg) {
                            return false;
                        }
                    }
                    break;
                }
            }
        }
        return true;
    };

    for (u32 id = 0; id < value_count; ++id) {
        const Ir::ValueInfo& value = program.values[id];
        if (!is_exec_var(value.var) || value.kind == Ir::ValueKind::Entry) {
            continue;
        }
        if (!local || !mask_is_local(id)) {
            return true;
        }
    }

    u32 counted_exports = opts.export_nodes;
    for (u32 b = 0; b < block_count; ++b) {
        const Ir::Block& block = program.blocks[b];
        if (block.divergent && !local) {
            return true;
        }
        for (const Ir::Phi& phi : block.phis) {
            if (is_exec_var(phi.var)) {
                return true;
            }
        }
        switch (block.cond) {
        case Cfg::BranchCond::CondZero:
        case Cfg::BranchCond::CondNonZero:
        case Cfg::BranchCond::ExecZero:
        case Cfg::BranchCond::ExecNonZero:
        case Cfg::BranchCond::Indirect:
            return true;
        default:
            break;
        }
        for (const Ir::Inst& inst : block.insts) {
            switch (inst.op) {
            case Ir::Op::Ballot:
                if (!local || !mask_is_local(inst.result)) {
                    return true;
                }
                break;
            case Ir::Op::LaneSelect:
            case Ir::Op::LaneMask:
            case Ir::Op::LaneRegionBegin:
            case Ir::Op::LaneRegionEnd:
                if (!local) {
                    return true;
                }
                break;
            case Ir::Op::QuadMask:
                if (!local || !mask_is_local(inst.result)) {
                    return true;
                }
                break;
            case Ir::Op::ReadLane:
            case Ir::Op::ReadFirstLane:
            case Ir::Op::WriteLane:
            case Ir::Op::Mbcnt:
            case Ir::Op::DataAppend:
            case Ir::Op::DataConsume:
            case Ir::Op::Opaque:
                return true;
            case Ir::Op::Barrier:
                if (stage == Core::ShaderStage::Compute) {
                    return true;
                }
                break;
            case Ir::Op::Export:
                if (opts.export_nodes == 0) {
                    ++counted_exports;
                }
                break;
            default:
                break;
            }

            const bool is_mem = Ir::IsMemoryOp(inst.op);
            if (is_mem && inst.imm >= mem_count) {
                return true;
            }
            const Ir::MemInfo* mem = is_mem ? &program.mem[inst.imm] : nullptr;
            const auto args = program.Args(inst);
            for (u32 arg_idx = 0; arg_idx < args.size(); ++arg_idx) {
                const u32 arg_id = args[arg_idx];
                if (arg_id >= value_count) {
                    continue;
                }
                const Ir::ValueInfo& arg_val = program.values[arg_id];
                if (is_exec_var(arg_val.var)) {
                    const bool uniform_export_vm =
                        mem != nullptr && mem->kind == Ir::MemKind::Export && !block.divergent &&
                        arg_idx == mem->exec_arg && arg_val.kind == Ir::ValueKind::Entry;
                    const bool is_mem_exec = mem != nullptr && arg_idx == mem->exec_arg;
                    const bool lane_mask_op =
                        inst.op == Ir::Op::Ballot || inst.op == Ir::Op::LaneSelect ||
                        inst.op == Ir::Op::LaneMask || inst.op == Ir::Op::LaneRegionBegin ||
                        inst.op == Ir::Op::LaneRegionEnd ||
                        ((inst.op == Ir::Op::QuadMask || inst.op == Ir::Op::And ||
                          inst.op == Ir::Op::Or || inst.op == Ir::Op::Xor ||
                          inst.op == Ir::Op::Not || inst.op == Ir::Op::Copy ||
                          (inst.op == Ir::Op::Select && arg_idx != 0)) &&
                         mask_is_local(inst.result));
                    if (!uniform_export_vm && !(local && (is_mem_exec || lane_mask_op))) {
                        return true;
                    }
                }
            }
            if (mem != nullptr) {
                if (mem->exec_arg != Ir::NoArg &&
                    (mem->kind != Ir::MemKind::Export || block.divergent) && !local) {
                    return true;
                }
                switch (mem->kind) {
                case Ir::MemKind::Swizzle:
                case Ir::MemKind::DataAppend:
                case Ir::MemKind::DataConsume:
                case Ir::MemKind::Clock:
                    return true;
                case Ir::MemKind::SharedLoad:
                case Ir::MemKind::SharedStore:
                case Ir::MemKind::SharedAtomic:
                    if (!tess_lds) {
                        return true;
                    }
                    break;
                default:
                    break;
                }
                if (mem->space == Ir::MemSpace::Gds) {
                    return true;
                }
            }
        }
    }

    if (stage == Core::ShaderStage::Fragment && opts.selective_fragment_floor &&
        program.reg_model != nullptr) {
        bool has_lifted_branch = false;
        for (const Ir::Block& block : program.blocks) {
            if (block.cond == Cfg::BranchCond::LaneTrue ||
                block.cond == Cfg::BranchCond::LaneFalse) {
                has_lifted_branch = true;
                break;
            }
        }
        if (!has_lifted_branch && counted_exports < 4 &&
            program.machine_instructions < 256) {
            std::array<u64, 8> lane_mask{};
            u32 distinct_lane_regs = 0;
            for (const Ir::ValueInfo& val : program.values) {
                if (val.var == Ir::NoVar) {
                    continue;
                }
                u16 lindex = 0;
                if (program.reg_model->IsLaneReg(u16(val.var), lindex) && lindex < 512) {
                    const u64 bit = u64{1} << (lindex & 63u);
                    u64& word = lane_mask[lindex >> 6];
                    if ((word & bit) == 0) {
                        word |= bit;
                        ++distinct_lane_regs;
                    }
                }
            }
            if (distinct_lane_regs < opts.min_lane_regs) {
                return true;
            }
        }
    }

    return false;
}

} // namespace GcnV2::Plan
