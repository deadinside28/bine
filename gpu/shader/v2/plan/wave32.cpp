// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shader/v2/plan/wave32.h"

namespace GcnV2::Plan {

bool RequiresWave64(const Ir::Program& program, const Plan& plan,
                    Spirv::Stage stage) noexcept {
    if (program.order_fallback || program.memory_unsupported != 0 ||
        program.alu_unsupported != 0) {
        return true;
    }
    if (plan.swizzle_nodes != 0 || plan.gds_uses != 0) {
        return true;
    }
    // Tessellation stages use LDS as the hardware patch/factor ring lowered per-invocation or
    // per-patch by the backend; compute and other non-tessellation stages using shared memory
    // may rely on implicit 64-lane lockstep or wave-sized workgroup reductions.
    const bool tess_lds = stage == Spirv::Stage::Local || stage == Spirv::Stage::Hull ||
                          stage == Spirv::Stage::Domain;
    if (!tess_lds && plan.shared_uses != 0) {
        return true;
    }

    // Any non-entry definition of EXEC (comparison masks, saved EXEC masks, or 64-bit scalar
    // operations writing EXEC) makes the shader wave-mask aware. Note that every PS4 OrbShdr
    // starts with `s_mov_b32 vcc_hi, <imm>` (0xBEEB03FF) to name its header length, so a bare
    // scalar write to VCC is not itself a wave op; any wave-mask producer or consumer of VCC
    // goes through Op::Ballot, Op::LaneSelect, Op::LaneMask, or BranchCond::Vccz/Vccnz below.
    // Likewise, EmitExportInst attaches the entry EXEC value to every `EXP ... vm` node even in
    // a uniform block (where EmitExport ignores exec_arg), so an unmodified entry EXEC referenced
    // only by uniform exports is not a wave64 dependency.
    for (u32 id = 0; id < program.values.size(); ++id) {
        const Ir::ValueInfo& value = program.values[id];
        if (value.var == Ir::NoVar) {
            continue;
        }
        const Ir::VarKind kind = Ir::VariableOf(value.var).kind;
        if (kind == Ir::VarKind::Exec && value.kind != Ir::ValueKind::Entry) {
            return true;
        }
    }

    for (const Ir::Block& block : program.blocks) {
        if (block.divergent) {
            return true;
        }
        for (const Ir::Phi& phi : block.phis) {
            if (phi.var != Ir::NoVar) {
                const Ir::VarKind kind = Ir::VariableOf(phi.var).kind;
                if (kind == Ir::VarKind::Exec) {
                    return true;
                }
            }
        }
        switch (block.cond) {
        case Cfg::BranchCond::Vccz:
        case Cfg::BranchCond::Vccnz:
        case Cfg::BranchCond::Execz:
        case Cfg::BranchCond::Execnz:
        case Cfg::BranchCond::Indirect:
            return true;
        default:
            break;
        }
        for (const Ir::Inst& inst : block.insts) {
            switch (inst.op) {
            case Ir::Op::Ballot:
            case Ir::Op::ReadLane:
            case Ir::Op::ReadFirstLane:
            case Ir::Op::WriteLane:
            case Ir::Op::Mbcnt:
            case Ir::Op::QuadMask:
            case Ir::Op::LaneSelect:
            case Ir::Op::LaneMask:
            case Ir::Op::LaneRegionBegin:
            case Ir::Op::LaneRegionEnd:
            case Ir::Op::DataAppend:
            case Ir::Op::DataConsume:
            case Ir::Op::Opaque:
                return true;
            case Ir::Op::Barrier:
                if (stage == Spirv::Stage::Compute) {
                    return true;
                }
                break;
            default:
                break;
            }
            const bool is_mem = Ir::IsMemoryOp(inst.op);
            if (is_mem && inst.imm >= program.mem.size()) {
                return true;
            }
            const Ir::MemInfo* mem = is_mem ? &program.mem[inst.imm] : nullptr;
            const auto args = program.Args(inst);
            for (u32 arg_idx = 0; arg_idx < args.size(); ++arg_idx) {
                const u32 arg_id = args[arg_idx];
                if (arg_id >= program.values.size()) {
                    continue;
                }
                const Ir::ValueInfo& arg_val = program.values[arg_id];
                if (arg_val.var == Ir::NoVar) {
                    continue;
                }
                const Ir::VarKind arg_kind = Ir::VariableOf(arg_val.var).kind;
                if (arg_kind == Ir::VarKind::Exec) {
                    const bool uniform_export_vm =
                        mem != nullptr && mem->kind == Ir::MemKind::Export &&
                        !block.divergent && arg_idx == mem->exec_arg &&
                        arg_val.kind == Ir::ValueKind::Entry;
                    if (!uniform_export_vm) {
                        return true;
                    }
                }
            }
            if (mem != nullptr) {
                if (mem->exec_arg != Ir::NoArg &&
                    (mem->kind != Ir::MemKind::Export || block.divergent)) {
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
            }
        }
    }

    return false;
}

} // namespace GcnV2::Plan
