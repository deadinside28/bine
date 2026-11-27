// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Platform-neutral test for the v2 translator core (`v2/cfg/` + `v2/ir/`): constructs a synthetic
// 32-lane non-GCN RegisterModel and neutral Cfg::FlowInst program (if/else + natural loop +
// EXEC masking) without including or calling anything from `v2/decode/`.
#include <bit>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

#include "bine/shader_frontend_abi.h"
#include "shader/core/resource_binding_desc.h"
#include "shader/core/shader_interfaces.h"
#include "shader/core/stage_interface_desc.h"
#include "shader/v2/cfg/cfg.h"
#include "shader/v2/cfg/dominators.h"
#include "shader/v2/cfg/exec.h"
#include "shader/v2/cfg/exec_lift.h"
#include "shader/v2/cfg/flow_inst.h"
#include "shader/v2/cfg/loops.h"
#include "shader/v2/cfg/structure.h"
#include "shader/v2/cfg/verify.h"
#include "shader/v2/ir/dominance.h"
#include "shader/v2/ir/dump.h"
#include "shader/v2/ir/interp.h"
#include "shader/v2/ir/local_predicate.h"
#include "shader/v2/ir/phi.h"
#include "shader/v2/ir/program.h"
#include "shader/v2/ir/register_model.h"
#include "shader/v2/ir/rename.h"
#include "shader/v2/plan/motion_plan.h"
#include "shader/v2/plan/upscale_hints.h"
#include "shader/v2/spirv/spirv_aux.h"
#include "shader/v2/spirv/spirv_backend.h"

#if BB_HAVE_SPIRV_TOOLS
#include <spirv-tools/libspirv.hpp>
#endif

namespace {

using namespace GcnV2;

int failures = 0;

void Expect(bool condition, std::string_view what) {
    if (!condition) {
        std::printf("FAIL: %.*s\n", int(what.size()), what.data());
        ++failures;
    }
}

/// Synthetic 32-lane non-GCN architecture:
/// - Bank 0 ("r", uniform): 16 B32 registers at vars [0..15]
/// - Bank 1 ("x", vector):  64 B32 registers at vars [16..79]
/// - Bank 2 ("exec"):       var 80 (B32, uniform)
/// - Bank 3 ("cond"):       var 81 (U1,  uniform)
/// - Bank 4 ("carry"):      var 82 (B32, uniform)
constexpr Ir::RegisterModel kWave32Model = [] {
    Ir::RegisterModel m{};
    m.native_wave_size = 32;
    m.bank_count = 5;
    m.banks[0] = Ir::RegBankDesc{
        .id = 0,
        .name_prefix = "r",
        .count = 16,
        .base_var = 0,
        .value_type = Ir::Type::B32,
        .is_uniform = true,
    };
    m.banks[1] = Ir::RegBankDesc{
        .id = 1,
        .name_prefix = "x",
        .count = 64,
        .base_var = 16,
        .value_type = Ir::Type::B32,
        .is_uniform = false,
    };
    m.banks[2] = Ir::RegBankDesc{
        .id = 2,
        .name_prefix = "exec",
        .count = 1,
        .base_var = 80,
        .value_type = Ir::Type::B32,
        .is_uniform = true,
    };
    m.banks[3] = Ir::RegBankDesc{
        .id = 3,
        .name_prefix = "cond",
        .count = 1,
        .base_var = 81,
        .value_type = Ir::Type::U1,
        .is_uniform = true,
    };
    m.banks[4] = Ir::RegBankDesc{
        .id = 4,
        .name_prefix = "carry",
        .count = 1,
        .base_var = 82,
        .value_type = Ir::Type::B32,
        .is_uniform = true,
    };
    m.exec_var = 80;
    m.cond_var = 81;
    m.carry_var = 82;
    m.aux_var = Ir::kInvalidVar;
    m.total_vars = 83;
    return m;
}();

constexpr u16 UniformVar(u16 idx) {
    return u16(kWave32Model.banks[0].base_var + idx);
}

constexpr u16 VectorVar(u16 idx) {
    return u16(kWave32Model.banks[1].base_var + idx);
}

Cfg::FlowInst MakeNormal(u16 dst_vec = Cfg::FlowInst::kInvalidReg) {
    Cfg::FlowInst inst{};
    inst.length = 4;
    inst.kind = Cfg::FlowKind::Normal;
    if (dst_vec != Cfg::FlowInst::kInvalidReg) {
        inst.dst = Cfg::FlowOperand{Cfg::FlowOpKind::VectorReg, dst_vec, false};
        inst.vec_dsts[0] = dst_vec;
    }
    return inst;
}

Cfg::FlowInst MakeBranch(u32 target_pc) {
    Cfg::FlowInst inst{};
    inst.length = 4;
    inst.kind = Cfg::FlowKind::Branch;
    inst.branch_target = target_pc;
    return inst;
}

Cfg::FlowInst MakeCondBranch(Cfg::BranchCond cond, u32 target_pc) {
    Cfg::FlowInst inst{};
    inst.length = 4;
    inst.kind = Cfg::FlowKind::CondBranch;
    inst.branch_cond = cond;
    inst.branch_target = target_pc;
    return inst;
}

Cfg::FlowInst MakeSaveMask(u16 save_reg, u16 mask_reg) {
    Cfg::FlowInst inst{};
    inst.length = 4;
    inst.kind = Cfg::FlowKind::Normal;
    inst.exec_op = Cfg::ExecOpKind::SaveAndMask;
    inst.dst = Cfg::FlowOperand{Cfg::FlowOpKind::UniformReg, save_reg, true};
    inst.srcs[0] = Cfg::FlowOperand{Cfg::FlowOpKind::UniformReg, mask_reg, true};
    inst.src_count = 1;
    inst.scalar_defs.Set(save_reg);
    inst.scalar_defs.Set(save_reg + 1);
    inst.scalar_defs.Set(Cfg::ScalarRegMask::kCondBit);
    inst.scalar_uses.Set(mask_reg);
    inst.scalar_uses.Set(mask_reg + 1);
    inst.writes_non_vector = true;
    return inst;
}

Cfg::FlowInst MakeXorFlip(u16 save_reg) {
    Cfg::FlowInst inst{};
    inst.length = 4;
    inst.kind = Cfg::FlowKind::Normal;
    inst.exec_op = Cfg::ExecOpKind::XorFlip;
    inst.dst = Cfg::FlowOperand{Cfg::FlowOpKind::Exec, 0, true};
    inst.srcs[0] = Cfg::FlowOperand{Cfg::FlowOpKind::Exec, 0, true};
    inst.srcs[1] = Cfg::FlowOperand{Cfg::FlowOpKind::UniformReg, save_reg, true};
    inst.src_count = 2;
    inst.reads_raw_exec = true;
    inst.scalar_uses.Set(save_reg);
    inst.scalar_uses.Set(save_reg + 1);
    inst.writes_non_vector = true;
    return inst;
}

Cfg::FlowInst MakeOrRestore(u16 save_reg) {
    Cfg::FlowInst inst{};
    inst.length = 4;
    inst.kind = Cfg::FlowKind::Normal;
    inst.exec_op = Cfg::ExecOpKind::OrRestore;
    inst.dst = Cfg::FlowOperand{Cfg::FlowOpKind::Exec, 0, true};
    inst.srcs[0] = Cfg::FlowOperand{Cfg::FlowOpKind::Exec, 0, true};
    inst.srcs[1] = Cfg::FlowOperand{Cfg::FlowOpKind::UniformReg, save_reg, true};
    inst.src_count = 2;
    inst.reads_raw_exec = true;
    inst.scalar_uses.Set(save_reg);
    inst.scalar_uses.Set(save_reg + 1);
    inst.writes_non_vector = true;
    return inst;
}

Cfg::FlowInst MakeEnd() {
    Cfg::FlowInst inst{};
    inst.length = 4;
    inst.kind = Cfg::FlowKind::EndProgram;
    return inst;
}

void TestRegisterModelContract() {
    Expect(kWave32Model.VarCount() == 83, "neutral 32-lane model total_vars == 83");
    Expect(kWave32Model.InitialExecMask() == 0xFFFFFFFFu,
           "32-lane model InitialExecMask is 0xFFFFFFFFu");
    Expect(kWave32Model.VarType(UniformVar(0)) == Ir::Type::B32, "uniform var type B32");
    Expect(kWave32Model.VarType(VectorVar(3)) == Ir::Type::B32, "vector var type B32");
    Expect(kWave32Model.VarType(kWave32Model.exec_var) == Ir::Type::B32, "exec var type B32");
    Expect(kWave32Model.VarType(kWave32Model.cond_var) == Ir::Type::U1, "cond var type U1");
    Expect(kWave32Model.VarType(kWave32Model.carry_var) == Ir::Type::B32, "carry var type B32");
    Expect(kWave32Model.IsUniformVar(UniformVar(0)), "r0 is uniform");
    Expect(!kWave32Model.IsUniformVar(VectorVar(0)), "x0 is varying");
    Expect(kWave32Model.VarNameString(UniformVar(2)) == "r2", "uniform var formatted as r2");
    Expect(kWave32Model.VarNameString(VectorVar(5)) == "x5", "vector var formatted as x5");
    Expect(kWave32Model.VarNameString(kWave32Model.exec_var) == "exec", "exec var name");
}

void TestNeutralCfgAndSsaPipeline() {
    // Synthetic control flow with EXEC-masked if/else + natural loop:
    //  [0] pc 0:   normal x1 (sets initial vector state)
    //  [1] pc 4:   save_mask r2, r4
    //  [2] pc 8:   cbranch ExecZero -> 20
    //  [3] pc 12:  normal x1 (then arm)
    //  [4] pc 16:  branch -> 32
    //  [5] pc 20:  xor_flip exec, exec, r2 (else header)
    //  [6] pc 24:  cbranch ExecZero -> 32
    //  [7] pc 28:  normal x1 (else arm)
    //  [8] pc 32:  or_restore exec, exec, r2 (if/else merge)
    //  [9] pc 36:  cbranch CondNonZero -> 48 (natural loop header; fallthrough 40, exit 48)
    // [10] pc 40:  normal x1 (loop body)
    // [11] pc 44:  branch -> 36 (loop back-edge)
    // [12] pc 48:  end_program
    const std::vector<Cfg::FlowInst> flow_insts{
        MakeNormal(1),                                // 0
        MakeSaveMask(2, 4),                           // 4
        MakeCondBranch(Cfg::BranchCond::ExecZero, 20),// 8
        MakeNormal(1),                                // 12
        MakeBranch(32),                               // 16
        MakeXorFlip(2),                               // 20
        MakeCondBranch(Cfg::BranchCond::ExecZero, 32),// 24
        MakeNormal(1),                                // 28
        MakeOrRestore(2),                             // 32
        MakeCondBranch(Cfg::BranchCond::CondNonZero, 48), // 36
        MakeNormal(1),                                // 40
        MakeBranch(36),                               // 44
        MakeEnd(),                                    // 48
    };

    Cfg::Program cfg;
    Cfg::BuildError cfg_error;
    Expect(Cfg::Build(flow_insts, cfg, &cfg_error),
           "neutral Cfg::Build: " + cfg_error.message);
    Expect(cfg.blocks.size() == 8, "8 CFG blocks produced");
    Expect(cfg.counts.exec_save_mask == 1, "exec_save_mask counted once");

    Cfg::ExecInfo exec_info;
    Cfg::AnalyzeExec(flow_insts, cfg, &exec_info);
    Expect(exec_info.saveexec == 1 && exec_info.restores == 1,
           "AnalyzeExec tracks neutral save and restore");
    Expect(cfg.blocks[0].divergent && cfg.blocks[1].divergent,
           "entry/then divergent before restore");

    Cfg::Dominators dom;
    Cfg::DomError dom_error;
    Expect(Cfg::ComputeDominators(cfg, dom, &dom_error),
           "ComputeDominators: " + dom_error.message);

    Cfg::LoopInfo loops;
    Cfg::LoopError loop_error;
    Expect(Cfg::FindLoops(cfg, dom, loops, &loop_error), "FindLoops: " + loop_error.message);
    Expect(loops.loops.size() == 1 && loops.loops[0].simple, "one simple natural loop detected");

    Cfg::Tree tree;
    Cfg::StructureError struct_error;
    Expect(Cfg::Structure(cfg, dom, loops, tree, &struct_error),
           "Structure: " + struct_error.message);
    Expect(!tree.fallback && tree.ifs >= 1 && tree.loops == 1,
           "CFG structured cleanly with if + loop and no state-machine fallback");

    Cfg::Coverage coverage;
    std::string verify_error;
    Expect(Cfg::VerifyTree(cfg, tree, coverage, &verify_error),
           "VerifyTree: " + verify_error);

    Cfg::ExecLiftInfo exec_lifts;
    Cfg::ExecLiftStats lift_stats;
    Cfg::LiftStructuredExec(flow_insts, cfg, dom, loops, tree, exec_lifts, &lift_stats,
                            /*lift_ifs=*/true, /*lift_loops=*/false, &kWave32Model);
    Expect(lift_stats.if_else_lifted == 1,
           "LiftStructuredExec lifts neutral if/else using 32-lane RegisterModel");
    Expect(cfg.blocks[0].cond == Cfg::BranchCond::LaneFalse,
           "lifted if header becomes BranchCond::LaneFalse");

    // Build Ir::Program directly over the neutral RegisterModel + CFG.
    Ir::Program ir{&kWave32Model};
    Expect(ir.InitialExecMask() == 0xFFFFFFFFu, "Ir::Program InitialExecMask is 0xFFFFFFFFu");
    ir.block_of_cfg.assign(cfg.blocks.size(), Ir::NoBlock);
    for (u32 b = 0; b < cfg.blocks.size(); ++b) {
        if (cfg.blocks[b].unreachable) {
            continue;
        }
        Ir::Block blk;
        blk.cfg_block = b;
        blk.order = u32(ir.blocks.size());
        blk.begin_pc = cfg.blocks[b].begin_pc;
        blk.end_pc = cfg.blocks[b].end_pc;
        blk.divergent = cfg.blocks[b].divergent;
        blk.cond = cfg.blocks[b].cond;
        blk.succ = cfg.blocks[b].succ;
        ir.block_of_cfg[b] = blk.order;
        ir.blocks.push_back(std::move(blk));
    }

    // Find CFG block indices by PC for clarity.
    auto block_at_pc = [&](u32 pc) -> u32 {
        for (u32 b = 0; b < cfg.blocks.size(); ++b) {
            if (cfg.blocks[b].begin_pc == pc) {
                return b;
            }
        }
        return Cfg::NoBlock;
    };
    const u32 b_entry = block_at_pc(0);
    const u32 b_then = block_at_pc(12);
    const u32 b_else = block_at_pc(28);
    const u32 b_merge = block_at_pc(32);
    const u32 b_loop_hdr = block_at_pc(36);
    const u32 b_loop_body = block_at_pc(40);
    Expect(b_entry != Cfg::NoBlock && b_then != Cfg::NoBlock && b_else != Cfg::NoBlock &&
               b_merge != Cfg::NoBlock && b_loop_hdr != Cfg::NoBlock && b_loop_body != Cfg::NoBlock,
           "located expected CFG blocks by PC");

    std::vector<std::vector<u32>> def_blocks(ir.VarCount());
    def_blocks[VectorVar(1)] = {b_entry, b_then, b_else, b_loop_body};
    def_blocks[UniformVar(0)] = {b_entry, b_loop_body};

    std::vector<std::vector<u32>> frontier;
    Ir::ComputeDominanceFrontier(cfg, dom, frontier);
    const u32 inserted = Ir::InsertPhis(cfg, ir, def_blocks, frontier);
    Expect(inserted >= 2, "InsertPhis creates merge and loop-header Phis");

    Ir::RenameContext renamer{cfg, dom, ir};
    Expect(renamer.EntryBits(kWave32Model.exec_var) == 0xFFFFFFFFu,
           "RenameContext entry EXEC bits == 0xFFFFFFFFu for 32-lane model");

    u32 local_select_result = Ir::NoValue;
    renamer.Run([&](u32 cfg_b, Ir::Block& ir_b, Ir::RenameContext& ctx) {
        if (cfg_b == b_entry) {
            const u32 init_x1 = ir.AddInst(ir_b, Ir::Op::Const, Ir::Type::B32, false, {}, 10, 0,
                                           ir_b.begin_pc);
            ctx.DefineVar(VectorVar(1), init_x1);
            const u32 init_r0 = ir.AddInst(ir_b, Ir::Op::Const, Ir::Type::B32, true, {}, 1, 0,
                                           ir_b.begin_pc);
            ctx.DefineVar(UniformVar(0), init_r0);

            // Emit a local Ballot -> LaneSelect pair for LocalPredicate pass verification.
            const u32 pred_u1 =
                ir.AddInst(ir_b, Ir::Op::Const, Ir::Type::U1, false, {}, 1, 0, ir_b.begin_pc);
            const u32 ballot =
                ir.AddInst(ir_b, Ir::Op::Ballot, Ir::Type::B64, true, {pred_u1}, 0, 0, 4);
            const u32 ten = ir.AddInst(ir_b, Ir::Op::Const, Ir::Type::B32, true, {}, 10, 0, 4);
            const u32 twenty = ir.AddInst(ir_b, Ir::Op::Const, Ir::Type::B32, true, {}, 20, 0, 4);
            local_select_result =
                ir.AddInst(ir_b, Ir::Op::LaneSelect, Ir::Type::B32, false,
                           {ballot, ten, twenty}, 0, 0, 4);
        } else if (cfg_b == b_then) {
            const u32 cur = ctx.ValueOfVar(VectorVar(1));
            const u32 one = ir.AddInst(ir_b, Ir::Op::Const, Ir::Type::B32, true, {}, 1, 0, 12);
            const u32 next = ir.AddInst(ir_b, Ir::Op::IAdd, Ir::Type::B32, false, {cur, one}, 0, 0,
                                        12);
            ctx.DefineVar(VectorVar(1), next);
        } else if (cfg_b == b_else) {
            const u32 cur = ctx.ValueOfVar(VectorVar(1));
            const u32 two = ir.AddInst(ir_b, Ir::Op::Const, Ir::Type::B32, true, {}, 2, 0, 28);
            const u32 next = ir.AddInst(ir_b, Ir::Op::IAdd, Ir::Type::B32, false, {cur, two}, 0, 0,
                                        28);
            ctx.DefineVar(VectorVar(1), next);
        } else if (cfg_b == b_loop_body) {
            const u32 cur_x = ctx.ValueOfVar(VectorVar(1));
            const u32 cur_r = ctx.ValueOfVar(UniformVar(0));
            const u32 next_x = ir.AddInst(ir_b, Ir::Op::IAdd, Ir::Type::B32, false,
                                          {cur_x, cur_r}, 0, 0, 40);
            ctx.DefineVar(VectorVar(1), next_x);
            const u32 one = ir.AddInst(ir_b, Ir::Op::Const, Ir::Type::B32, true, {}, 1, 0, 40);
            const u32 next_r = ir.AddInst(ir_b, Ir::Op::IAdd, Ir::Type::B32, true, {cur_r, one}, 0,
                                          0, 40);
            ctx.DefineVar(UniformVar(0), next_r);
        }
    });

    // Validate SSA Phis and incoming values across merge and loop header.
    const u32 ir_merge = ir.block_of_cfg[b_merge];
    const u32 ir_loop_hdr = ir.block_of_cfg[b_loop_hdr];
    Expect(!ir.blocks[ir_merge].phis.empty(), "if/else merge block contains Phi");
    Expect(ir.blocks[ir_loop_hdr].phis.size() >= 2,
           "loop header contains Phis for both uniform r0 and vector x1");

    for (const Ir::Block& blk : ir.blocks) {
        for (const Ir::Phi& phi : blk.phis) {
            Expect(phi.result < ir.values.size() && ir.Value(phi.result).kind == Ir::ValueKind::Phi,
                   "Phi result has ValueKind::Phi");
            const auto inc = ir.Incoming(phi);
            Expect(inc.size() == cfg.blocks.size(),
                   "Phi incoming table is indexed by CFG block count");
            for (const u32 p : cfg.blocks[blk.cfg_block].pred) {
                Expect(p < inc.size() && inc[p] != Ir::NoValue && inc[p] < ir.values.size(),
                       "Phi incoming value for predecessor is valid");
            }
        }
    }

    Ir::EliminateLocalBallots(ir);
    Expect(local_select_result != Ir::NoValue, "local LaneSelect created");
    bool saw_select = false;
    bool saw_ballot = false;
    for (const Ir::Inst& inst : ir.blocks[ir.block_of_cfg[b_entry]].insts) {
        if (inst.op == Ir::Op::Select) {
            saw_select = true;
        } else if (inst.op == Ir::Op::Ballot) {
            saw_ballot = true;
        }
    }
    Expect(saw_select && !saw_ballot, "EliminateLocalBallots converts local Ballot -> Select");

    const std::string dump = Ir::Dump(ir);
    Expect(dump.find("sgpr") == std::string::npos && dump.find("vgpr") == std::string::npos,
           "IR dump contains no hardcoded sgpr/vgpr names");

    Ir::MachineState state{ir.VarCount(), ir.InitialExecMask()};
    Expect(state.exec == 0xFFFFFFFFu, "MachineState initialized with 32-bit EXEC mask");
    Ir::Interpreter interp{ir};
    std::string interp_err;
    Expect(interp.RunBlock(ir.block_of_cfg[b_entry], state, &interp_err),
           "Interpreter executes neutral IR entry block: " + interp_err);
    Expect(interp.Value(local_select_result).lanes[0] == 10,
           "Interpreter evaluates converted Select to true branch value");
}

void ValidateSpirv(std::span<const u32> words, std::string_view label) {
    Expect(!words.empty() && words[0] == 0x07230203u,
           std::string(label) + ": valid SPIR-V header magic");
#if BB_HAVE_SPIRV_TOOLS
    spvtools::SpirvTools tools{SPV_ENV_VULKAN_1_3};
    std::string msg;
    tools.SetMessageConsumer(
        [&msg](spv_message_level_t, const char*, const spv_position_t&, const char* text) {
            if (!msg.empty()) {
                msg += "; ";
            }
            msg += text;
        });
    Expect(tools.Validate(words.data(), words.size()),
           std::string(label) + ": spirv-val failed: " + msg);
#endif
}

void TestNeutralSpirvEmissionAndValidation() {
    // 1. Neutral Compute shader: reads buffer[0] word, adds 1, stores back.
    {
        const std::vector<Cfg::FlowInst> flow{MakeNormal(0), MakeEnd()};
        Cfg::Program cfg;
        Cfg::BuildError cfg_err;
        Expect(Cfg::Build(flow, cfg, &cfg_err), "Compute CFG: " + cfg_err.message);
        Cfg::Dominators dom;
        Cfg::DomError dom_err;
        Expect(Cfg::ComputeDominators(cfg, dom, &dom_err), "Compute Dom");
        Cfg::LoopInfo loops;
        Cfg::LoopError loop_err;
        Expect(Cfg::FindLoops(cfg, dom, loops, &loop_err), "Compute Loops");
        Cfg::Tree tree;
        Cfg::StructureError struct_err;
        Expect(Cfg::Structure(cfg, dom, loops, tree, &struct_err), "Compute Structure");

        Ir::Program ir{&kWave32Model};
        ir.block_of_cfg.assign(cfg.blocks.size(), 0);
        Ir::Block blk;
        blk.cfg_block = 0;
        blk.order = 0;
        blk.begin_pc = 0;
        blk.end_pc = 8;

        const u32 tid = ir.AddValue(Ir::Type::B32, false, Ir::ValueKind::Entry, VectorVar(0));
        const u32 two = ir.AddInst(blk, Ir::Op::Const, Ir::Type::B32, true, {}, 2, 0, 0);
        const u32 byte_off =
            ir.AddInst(blk, Ir::Op::Shl, Ir::Type::B32, false, {tid, two}, 0, 0, 0);
        const u32 one = ir.AddInst(blk, Ir::Op::Const, Ir::Type::B32, true, {}, 1, 0, 0);

        Ir::MemInfo load_mem{};
        load_mem.kind = Ir::MemKind::BufferLoad;
        load_mem.size = 4;
        load_mem.words = 1;
        load_mem.flags = Ir::MemOffen;
        load_mem.address_arg = 0;
        load_mem.group = 0;
        const u32 load_mem_idx = u32(ir.mem.size());
        ir.mem.push_back(load_mem);
        const u32 loaded =
            ir.AddInst(blk, Ir::Op::BufferLoad, Ir::Type::B32, false, {byte_off}, load_mem_idx);

        const u32 sum =
            ir.AddInst(blk, Ir::Op::IAdd, Ir::Type::B32, false, {loaded, one}, 0, 0, 4);

        Ir::MemInfo store_mem{};
        store_mem.kind = Ir::MemKind::BufferStore;
        store_mem.size = 4;
        store_mem.data_words = 1;
        store_mem.flags = Ir::MemOffen;
        store_mem.address_arg = 0;
        store_mem.data_arg = 1;
        store_mem.group = 1;
        const u32 store_mem_idx = u32(ir.mem.size());
        ir.mem.push_back(store_mem);
        ir.AddVoid(blk, Ir::Op::BufferStore, {byte_off, sum}, store_mem_idx);

        ir.blocks.push_back(std::move(blk));

        Core::ResourceBindingDesc buf{};
        buf.slot = 0;
        buf.kind = Core::ResourceKind::Buffer;
        buf.usage_mask = Core::UsageRead | Core::UsageWrite;
        buf.buffer_stride = 4;
        buf.descriptor_set = 0;
        buf.binding = 0;

        Core::StageInterfaceDesc stage{};
        stage.stage = Core::ShaderStage::Compute;
        stage.subgroup_size = 64;
        stage.local_size = {64, 1, 1};
        stage.system_inputs.push_back(Core::SystemValueBinding{
            .kind = Core::SystemValueKind::LocalInvocationId,
            .entry_var = VectorVar(0),
            .component = 0,
        });

        std::vector<Core::ResourceBindingDesc> resources{buf};
        std::vector<u32> node_slots{0, 0};
        std::vector<u32> node_samplers{Core::NoResourceSlot, Core::NoResourceSlot};

        Core::BackendOptions opts{};
        opts.subgroup_size = 64;
        Spirv::SpirvBackend backend;
        const Core::BackendResult res =
            backend.Emit(ir, cfg, dom, tree, resources, node_slots, node_samplers, stage, opts);
        Expect(res.ok, "Neutral Compute SpirvBackend::Emit: " + res.reason + " " + res.detail);
        if (res.ok) {
            ValidateSpirv(res.binary, "NeutralCompute64");
        }

        // Neutral UpscaleHints & MotionPlan over zero PS4 dependencies
        const auto upscale = Plan::AnalyzeUpscale(ir, resources, node_slots, node_samplers, stage);
        Expect(upscale.vs_role == Plan::VsRole::Unknown, "Neutral AnalyzeUpscale runs on compute");
        const auto motion = Plan::AnalyzeMotionPlan(ir, resources, node_slots);
        Expect(!motion.Valid(), "Neutral AnalyzeMotionPlan runs on compute");
    }

    // 2. Neutral Vertex shader: copies vec4 attribute[0] -> POS0 (export target 12).
    {
        const std::vector<Cfg::FlowInst> flow{MakeNormal(0), MakeEnd()};
        Cfg::Program cfg;
        Cfg::BuildError cfg_err;
        Expect(Cfg::Build(flow, cfg, &cfg_err), "VS CFG");
        Cfg::Dominators dom;
        Cfg::DomError dom_err;
        Expect(Cfg::ComputeDominators(cfg, dom, &dom_err), "VS Dom");
        Cfg::LoopInfo loops;
        Cfg::LoopError loop_err;
        Expect(Cfg::FindLoops(cfg, dom, loops, &loop_err), "VS Loops");
        Cfg::Tree tree;
        Cfg::StructureError struct_err;
        Expect(Cfg::Structure(cfg, dom, loops, tree, &struct_err), "VS Structure");

        Ir::Program ir{&kWave32Model};
        ir.block_of_cfg.assign(cfg.blocks.size(), 0);
        Ir::Block blk;
        blk.cfg_block = 0;
        blk.order = 0;
        blk.begin_pc = 0;
        blk.end_pc = 8;

        const u32 vx = ir.AddValue(Ir::Type::B32, false, Ir::ValueKind::Entry, VectorVar(0));
        const u32 vy = ir.AddValue(Ir::Type::B32, false, Ir::ValueKind::Entry, VectorVar(1));
        const u32 vz = ir.AddValue(Ir::Type::B32, false, Ir::ValueKind::Entry, VectorVar(2));
        const u32 vw = ir.AddValue(Ir::Type::B32, false, Ir::ValueKind::Entry, VectorVar(3));

        Ir::MemInfo exp_mem{};
        exp_mem.kind = Ir::MemKind::Export;
        exp_mem.exp_target = 12;
        exp_mem.exp_en = 0xFu;
        exp_mem.data_arg = 0;
        exp_mem.data_words = 4;
        exp_mem.flags = Ir::MemDone;
        const u32 exp_idx = u32(ir.mem.size());
        ir.mem.push_back(exp_mem);
        ir.AddVoid(blk, Ir::Op::Export, {vx, vy, vz, vw}, exp_idx);
        ir.blocks.push_back(std::move(blk));

        Core::StageInputAttr pos_attr{};
        pos_attr.location = 0;
        pos_attr.component_entry_vars = {VectorVar(0), VectorVar(1), VectorVar(2), VectorVar(3)};

        Core::StageInterfaceDesc stage{};
        stage.stage = Core::ShaderStage::Vertex;
        stage.subgroup_size = 32;
        stage.inputs.push_back(pos_attr);

        std::vector<u32> node_slots{Core::NoResourceSlot};
        std::vector<u32> node_samplers{Core::NoResourceSlot};
        Core::BackendOptions opts{};
        opts.subgroup_size = 32;
        Spirv::SpirvBackend backend;
        const Core::BackendResult res =
            backend.Emit(ir, cfg, dom, tree, {}, node_slots, node_samplers, stage, opts);
        Expect(res.ok, "Neutral Vertex SpirvBackend::Emit: " + res.reason + " " + res.detail);
        if (res.ok) {
            ValidateSpirv(res.binary, "NeutralVertex32");
        }
        const auto upscale = Plan::AnalyzeUpscale(ir, {}, node_slots, node_samplers, stage);
        Expect(upscale.vs_role == Plan::VsRole::Scene3D,
               "Neutral AnalyzeUpscale detects Scene3D from POS0");
    }

    // 3. Neutral auxiliary SPIR-V shaders validate standalone.
    {
        const std::array<u32, 1> locs{0};
        const auto tcs = Spirv::EmitAuxTessShader(Spirv::AuxTessKind::QuadListTCS, locs);
        ValidateSpirv(tcs, "NeutralAuxQuadTcs");
        const auto tes = Spirv::EmitAuxTessShader(Spirv::AuxTessKind::PassthroughTES, locs);
        ValidateSpirv(tes, "NeutralAuxPassthroughTes");
        const std::array<std::pair<u8, u8>, 1> clips{std::pair<u8, u8>{0, 0}};
        const auto disc = Spirv::EmitDiscardFragmentShader(clips);
        ValidateSpirv(disc, "NeutralAuxDiscardFs");
    }
}

void TestSyntheticNonGcnFrontendWithCompileAbi() {
    // 1. Verify neutral IR interpreter treats FSin/FCos as radians.
    {
        Ir::Program ir{&kWave32Model};
        Ir::Block blk{};
        blk.cfg_block = 0;
        blk.order = 0;
        const u32 half_pi = ir.AddInst(blk, Ir::Op::Const, Ir::Type::F32, true, {},
                                       std::bit_cast<u32>(1.57079637f));
        const u32 pi =
            ir.AddInst(blk, Ir::Op::Const, Ir::Type::F32, true, {}, std::bit_cast<u32>(3.14159274f));
        const u32 s = ir.AddInst(blk, Ir::Op::FSin, Ir::Type::F32, true, {half_pi});
        const u32 c = ir.AddInst(blk, Ir::Op::FCos, Ir::Type::F32, true, {pi});
        ir.blocks.push_back(std::move(blk));
        Ir::Interpreter interp{ir};
        Ir::MachineState state{};
        std::string err;
        const bool interp_ok = interp.RunBlock(0u, state, &err);
        Expect(interp_ok, "Neutral FSin/FCos interpreter ok: " + err);
        if (interp_ok) {
            const float sin_res = std::bit_cast<float>(u32(interp.Value(s).lanes[0]));
            const float cos_res = std::bit_cast<float>(u32(interp.Value(c).lanes[0]));
            Expect(sin_res > 0.999f && sin_res < 1.001f, "Neutral FSin(pi/2) == 1.0");
            Expect(cos_res < -0.999f && cos_res > -1.001f, "Neutral FCos(pi) == -1.0");
        }
    }

    // 2. Minimal synthetic non-GCN frontend driven via BineShaderFrontendVtable and
    //    bine_shader_core_compile_with_frontend: no EXEC, no GCN mnemonics, radian FSin/FCos,
    //    and explicit BINE_SHADER_ATOMIC_ADD.
    auto get_reg_model = [](uint32_t wave_size, BineShaderRegisterModel* out_model) -> int {
        if (out_model == nullptr) {
            return 0;
        }
        bine_shader_register_model_init(out_model);
        out_model->native_wave_size = wave_size != 0u ? wave_size : 32u;
        out_model->bank_count = 2u;
        out_model->banks[0].id = 0;
        out_model->banks[0].is_uniform = 1;
        out_model->banks[0].count = 8;
        out_model->banks[0].base_var = 0;
        out_model->banks[0].value_type = BINE_SHADER_TYPE_B32;
        out_model->banks[0].name_prefix = "u";
        out_model->banks[1].id = 1;
        out_model->banks[1].is_uniform = 0;
        out_model->banks[1].count = 16;
        out_model->banks[1].base_var = 8;
        out_model->banks[1].value_type = BINE_SHADER_TYPE_B32;
        out_model->banks[1].name_prefix = "v";
        out_model->total_vars = 24u;
        return 1;
    };

    auto translate_to_ir = [](const void* /*code_bytes*/, uint64_t /*code_size*/,
                              uint32_t /*stage_hint*/, void* core_ir_builder,
                              BineShaderResourceDesc* out_resources, uint32_t max_resources,
                              uint32_t* out_resource_count) -> int {
        auto* ctx = static_cast<BineShaderFrontendBuildContext*>(core_ir_builder);
        if (ctx == nullptr || ctx->api == nullptr || ctx->cfg == nullptr || ctx->ir == nullptr) {
            return 0;
        }
        BineCfgFlowInst flow[2]{};
        flow[0].length = 4u;
        flow[0].kind = BINE_CFG_FLOW_NORMAL;
        flow[1].length = 4u;
        flow[1].kind = BINE_CFG_FLOW_END_PROGRAM;

        char err[128]{};
        if (ctx->api->cfg_build(ctx->cfg, flow, 2u, err, sizeof(err), nullptr) == 0 ||
            ctx->api->cfg_compute_dominators(ctx->cfg, err, sizeof(err)) == 0 ||
            ctx->api->cfg_find_loops(ctx->cfg, err, sizeof(err)) == 0 ||
            ctx->api->cfg_structure(ctx->cfg, err, sizeof(err)) == 0) {
            return 0;
        }
        uint32_t cfg_blocks[4]{};
        if (ctx->api->ir_prepare_blocks(ctx->ir, ctx->cfg, cfg_blocks, 4u, err, sizeof(err)) == 0) {
            return 0;
        }
        const uint32_t angle = ctx->api->ir_add_inst(
            ctx->ir, 0u, BINE_IR_OP_CONST, BINE_SHADER_TYPE_F32, 1u, nullptr, 0u,
            std::bit_cast<uint32_t>(1.57079637f), 0u, 0u);
        const uint32_t sin_v = ctx->api->ir_add_inst(
            ctx->ir, 0u, BINE_IR_OP_FSIN, BINE_SHADER_TYPE_F32, 1u, &angle, 1u, 0u, 0u, 0u);
        const uint32_t cos_v = ctx->api->ir_add_inst(
            ctx->ir, 0u, BINE_IR_OP_FCOS, BINE_SHADER_TYPE_F32, 1u, &angle, 1u, 0u, 0u, 0u);
        const uint32_t sin_b = ctx->api->ir_add_inst(
            ctx->ir, 0u, BINE_IR_OP_BITCAST, BINE_SHADER_TYPE_B32, 1u, &sin_v, 1u, 0u, 0u, 0u);
        const uint32_t cos_b = ctx->api->ir_add_inst(
            ctx->ir, 0u, BINE_IR_OP_BITCAST, BINE_SHADER_TYPE_B32, 1u, &cos_v, 1u, 0u, 0u, 0u);
        const uint32_t add_args[2]{sin_b, cos_b};
        const uint32_t sum_b = ctx->api->ir_add_inst(
            ctx->ir, 0u, BINE_IR_OP_IADD, BINE_SHADER_TYPE_B32, 1u, add_args, 2u, 0u, 0u, 0u);
        const uint32_t buf_res = ctx->api->ir_add_value(
            ctx->ir, BINE_SHADER_TYPE_B32, 1u, BINE_IR_VALUE_ENTRY, 0u, 0u);
        const uint32_t zero_off = ctx->api->ir_add_inst(
            ctx->ir, 0u, BINE_IR_OP_CONST, BINE_SHADER_TYPE_B32, 1u, nullptr, 0u, 0u, 0u, 0u);

        BineShaderMemInfo atomic_mem{};
        atomic_mem.kind = BINE_IR_MEM_BUFFER_ATOMIC;
        atomic_mem.space = BINE_IR_MEM_SPACE_GLOBAL;
        atomic_mem.access =
            BINE_IR_MEM_ACCESS_ATOMIC | BINE_IR_MEM_ACCESS_READ | BINE_IR_MEM_ACCESS_WRITE;
        atomic_mem.words = 1u;
        atomic_mem.data_words = 1u;
        atomic_mem.size = 4u;
        atomic_mem.address_arg = 0u;
        atomic_mem.address_words = 1u;
        atomic_mem.exec_arg = BINE_SHADER_NO_ARG;
        atomic_mem.index_arg = BINE_SHADER_NO_ARG;
        atomic_mem.offset_arg = BINE_SHADER_NO_ARG;
        atomic_mem.soffset_arg = BINE_SHADER_NO_ARG;
        atomic_mem.resource_arg = 1u;
        atomic_mem.resource_dwords = 1u;
        atomic_mem.sampler_arg = BINE_SHADER_NO_ARG;
        atomic_mem.data_arg = 2u;
        atomic_mem.atomic_op = BINE_SHADER_ATOMIC_ADD;
        atomic_mem.return_old = 1u;
        atomic_mem.flags = BINE_IR_MEM_OFFEN;
        const uint32_t mem_idx = ctx->api->ir_add_mem(ctx->ir, &atomic_mem, "synth_atomic_add");
        const uint32_t mem_args[3]{zero_off, buf_res, sum_b};
        ctx->api->ir_add_inst(ctx->ir, 0u, BINE_IR_OP_BUFFER_ATOMIC, BINE_SHADER_TYPE_B32, 0u,
                              mem_args, 3u, mem_idx, 0u, 0u);

        if (out_resources != nullptr && max_resources >= 1u && out_resource_count != nullptr) {
            bine_shader_resource_desc_init(&out_resources[0]);
            out_resources[0].slot = 0u;
            out_resources[0].kind = BINE_SHADER_RESOURCE_STORAGE_BUF;
            out_resources[0].usage_mask = Core::UsageRead | Core::UsageWrite;
            *out_resource_count = 1u;
        }
        return 1;
    };

    BineShaderFrontendVtable vt{};
    bine_shader_frontend_vtable_init(&vt);
    vt.frontend_name = "synthetic-non-gcn";
    vt.get_register_model = get_reg_model;
    vt.translate_to_ir = translate_to_ir;

    BineShaderStageInterface stage_iface{};
    bine_shader_stage_interface_init(&stage_iface);
    stage_iface.stage = BINE_SHADER_STAGE_COMPUTE;
    stage_iface.subgroup_size = 32u;
    stage_iface.local_size[0] = 32u;
    stage_iface.local_size[1] = 1u;
    stage_iface.local_size[2] = 1u;

    BineSpirvEmitOptions emit_opts{};
    emit_opts.struct_size = uint32_t(sizeof(emit_opts));
    emit_opts.abi_version = BINE_SHADER_FRONTEND_ABI_VERSION;
    emit_opts.subgroup_size = 32u;

    std::vector<u32> words;
    auto sink = [](void* ctx, const uint32_t* w, uint32_t count) {
        auto* out = static_cast<std::vector<u32>*>(ctx);
        out->assign(w, w + count);
    };
    const uint32_t dummy_code[2]{0u, 0u};
    char reason[128]{};
    char detail[256]{};
    const int ok = bine_shader_core_compile_with_frontend(
        bine_shader_core_get_api(), &vt, dummy_code, sizeof(dummy_code), BINE_SHADER_STAGE_COMPUTE,
        &stage_iface, &emit_opts, sink, &words, reason, sizeof(reason), detail, sizeof(detail));
    Expect(ok != 0, std::string("Synthetic non-GCN compile failed: ") + reason + " " + detail);
    if (ok != 0) {
        ValidateSpirv(words, "SyntheticNonGcnFrontend");
    }
}

} // namespace

int main() {
    TestRegisterModelContract();
    TestNeutralCfgAndSsaPipeline();
    TestNeutralSpirvEmissionAndValidation();
    TestSyntheticNonGcnFrontendWithCompileAbi();
    if (failures != 0) {
        std::printf("shader-core-neutral-test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("shader-core-neutral-test: PASS\n");
    return 0;
}
