// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Platform-neutral test for the v2 translator core (`v2/cfg/` + `v2/ir/`): constructs a synthetic
// 32-lane non-GCN RegisterModel and neutral Cfg::FlowInst program (if/else + natural loop +
// EXEC masking) without including or calling anything from `v2/decode/`.
#include <bit>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "bine/shader_frontend_abi.h"

#if __has_include("../examples/shader_frontend_minimal/shader_frontend_minimal.c")
#define BINE_TEST_HAS_SYNTH_MINIMAL 1
namespace SynthMinimal {
using std::memset;
#include "../examples/shader_frontend_minimal/shader_frontend_minimal.c"
} // namespace SynthMinimal
#endif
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
#include "shader/v2/ir/opt.h"
#include "shader/v2/ir/phi.h"
#include "shader/v2/ir/program.h"
#include "shader/v2/ir/register_model.h"
#include "shader/v2/ir/rename.h"
#include "shader/v2/plan/motion_plan.h"
#include "shader/v2/plan/upscale_hints.h"
#include "shader/v2/spirv/spirv_aux.h"
#include "shader/v2/spirv/spirv_backend.h"
#include "shader/v2/spirv/spirv_builder.h"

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

void ValidateSpirvStructure(std::span<const u32> words, std::string_view label) {
    const std::string prefix = std::string(label) + ": ";
    if (words.size() < 5u || words[0] != 0x07230203u) {
        Expect(false, prefix + "invalid SPIR-V header");
        return;
    }
    const u32 bound = words[3];
    Expect(bound > 0u && words[4] == 0u, prefix + "header bound/schema");

    std::unordered_set<u32> defined_ids;
    std::unordered_set<u32> psb_ptr_types;
    std::unordered_map<u32, u32> result_types;

    struct SpvBlock {
        u32 label = 0;
        std::vector<u32> succs;
        std::vector<std::pair<u32, std::vector<std::pair<u32, u32>>>> phis;
        std::vector<u32> defs;
        bool has_merge = false;
        bool merge_just_before_term = true;
        bool terminated = false;
    };

    bool in_function = false;
    bool in_block = false;
    bool seen_non_phi = false;
    bool pending_merge = false;
    u32 block_count_in_fn = 0;
    std::vector<SpvBlock> fn_blocks;
    std::unordered_map<u32, size_t> block_index_of;

    auto finish_function = [&]() {
        if (fn_blocks.empty()) {
            return;
        }
        // Compute reachability from entry block 0.
        std::vector<u8> reachable(fn_blocks.size(), 0);
        std::vector<size_t> stack{0};
        reachable[0] = 1;
        while (!stack.empty()) {
            const size_t cur = stack.back();
            stack.pop_back();
            for (const u32 s_lbl : fn_blocks[cur].succs) {
                auto it = block_index_of.find(s_lbl);
                Expect(it != block_index_of.end(), prefix + "branch target is a declared OpLabel");
                if (it != block_index_of.end() && !reachable[it->second]) {
                    reachable[it->second] = 1;
                    stack.push_back(it->second);
                }
            }
        }
        // Build reachable predecessor sets per block and verify OpPhi predecessor lists.
        for (size_t bi = 0; bi < fn_blocks.size(); ++bi) {
            Expect(fn_blocks[bi].terminated, prefix + "every block ends with a terminator");
            Expect(fn_blocks[bi].merge_just_before_term,
                   prefix + "OpSelectionMerge/OpLoopMerge immediately precedes terminator");
            if (!reachable[bi] || fn_blocks[bi].phis.empty()) {
                continue;
            }
            std::unordered_set<u32> preds;
            for (size_t pi = 0; pi < fn_blocks.size(); ++pi) {
                if (!reachable[pi]) {
                    continue;
                }
                for (const u32 s_lbl : fn_blocks[pi].succs) {
                    if (s_lbl == fn_blocks[bi].label) {
                        preds.insert(fn_blocks[pi].label);
                    }
                }
            }
            for (const auto& [phi_id, inc] : fn_blocks[bi].phis) {
                (void)phi_id;
                Expect(inc.size() == preds.size(),
                       prefix + "OpPhi incoming count matches reachable predecessors");
                std::unordered_set<u32> seen_parents;
                for (const auto& [val_id, parent_lbl] : inc) {
                    Expect(preds.contains(parent_lbl),
                           prefix + "OpPhi parent is a reachable predecessor");
                    Expect(seen_parents.insert(parent_lbl).second,
                           prefix + "OpPhi has no duplicate predecessor labels");
                    Expect(val_id > 0u && val_id < bound && defined_ids.contains(val_id),
                           prefix + "OpPhi incoming value is defined");
                }
            }
        }
    };

    size_t idx = 5u;
    while (idx < words.size()) {
        const u32 wc = words[idx] >> 16u;
        const u32 op = words[idx] & 0xFFFFu;
        if (wc == 0u || idx + wc > words.size()) {
            Expect(false, prefix + "malformed SPIR-V instruction framing");
            return;
        }
        // Track PhysicalStorageBuffer pointer types (OpTypePointer = 32, PSB = 5349).
        if (op == 32u && wc >= 4u) {
            const u32 res_id = words[idx + 1u];
            const u32 sc = words[idx + 2u];
            if (sc == 5349u) {
                psb_ptr_types.insert(res_id);
            }
            defined_ids.insert(res_id);
        } else if (op == 54u) { // OpFunction
            in_function = true;
            in_block = false;
            block_count_in_fn = 0;
            fn_blocks.clear();
            block_index_of.clear();
            if (wc >= 3u) {
                defined_ids.insert(words[idx + 2u]);
            }
        } else if (op == 56u) { // OpFunctionEnd
            Expect(!in_block, prefix + "OpFunctionEnd after terminator");
            finish_function();
            in_function = false;
        } else if (op == 248u) { // OpLabel
            Expect(in_function && !in_block && wc == 2u, prefix + "valid OpLabel placement");
            const u32 lbl = words[idx + 1u];
            Expect(lbl > 0u && lbl < bound && defined_ids.insert(lbl).second,
                   prefix + "unique OpLabel id");
            block_index_of[lbl] = fn_blocks.size();
            fn_blocks.push_back(SpvBlock{.label = lbl, .succs = {}, .phis = {}, .defs = {}});
            in_block = true;
            seen_non_phi = false;
            pending_merge = false;
            ++block_count_in_fn;
        } else if (in_block) {
            SpvBlock& cur = fn_blocks.back();
            const bool is_term =
                (op == 249u || op == 250u || op == 251u || op == 252u || op == 253u ||
                 op == 254u || op == 255u);
            if (pending_merge && !is_term) {
                cur.merge_just_before_term = false;
            }
            if (op == 245u) { // OpPhi
                Expect(!seen_non_phi && wc >= 3u && (wc - 3u) % 2u == 0u,
                       prefix + "OpPhi at start of block with pairs");
                const u32 rtype = words[idx + 1u];
                const u32 rid = words[idx + 2u];
                Expect(rid > 0u && rid < bound && defined_ids.insert(rid).second,
                       prefix + "unique OpPhi result id");
                result_types[rid] = rtype;
                std::vector<std::pair<u32, u32>> inc;
                for (u32 k = 3u; k + 1u < wc; k += 2u) {
                    inc.emplace_back(words[idx + k], words[idx + k + 1u]);
                }
                cur.phis.emplace_back(rid, std::move(inc));
            } else if (op == 59u) { // OpVariable (Function scope in entry block)
                Expect(block_count_in_fn == 1u && !seen_non_phi && wc >= 4u,
                       prefix + "local OpVariable in entry block before code");
                const u32 rtype = words[idx + 1u];
                const u32 rid = words[idx + 2u];
                Expect(rid > 0u && rid < bound && defined_ids.insert(rid).second,
                       prefix + "unique local OpVariable id");
                result_types[rid] = rtype;
            } else if (op == 246u || op == 247u) { // OpLoopMerge / OpSelectionMerge
                seen_non_phi = true;
                Expect(!cur.has_merge, prefix + "at most one merge instruction per block");
                cur.has_merge = true;
                pending_merge = true;
            } else if (is_term) {
                seen_non_phi = true;
                pending_merge = false;
                cur.terminated = true;
                if (op == 249u && wc == 2u) { // OpBranch
                    cur.succs.push_back(words[idx + 1u]);
                } else if (op == 250u && wc >= 4u) { // OpBranchConditional
                    cur.succs.push_back(words[idx + 2u]);
                    if (words[idx + 3u] != words[idx + 2u]) {
                        cur.succs.push_back(words[idx + 3u]);
                    }
                } else if (op == 251u && wc >= 3u) { // OpSwitch
                    cur.succs.push_back(words[idx + 2u]);
                    for (u32 k = 4u; k < wc; k += 2u) {
                        cur.succs.push_back(words[idx + k]);
                    }
                }
                in_block = false;
            } else {
                seen_non_phi = true;
                // Check PhysicalStorageBuffer OpLoad (61) and OpStore (62) Aligned mask (bit 1 = 2).
                if (op == 61u && wc >= 4u) {
                    const u32 rtype = words[idx + 1u];
                    const u32 rid = words[idx + 2u];
                    const u32 ptr = words[idx + 3u];
                    Expect(rid > 0u && rid < bound && defined_ids.insert(rid).second,
                           prefix + "unique OpLoad result id");
                    result_types[rid] = rtype;
                    if (auto it = result_types.find(ptr);
                        it != result_types.end() && psb_ptr_types.contains(it->second)) {
                        Expect(wc >= 6u && (words[idx + 4u] & 2u) != 0u &&
                                   std::has_single_bit(words[idx + 5u]),
                               prefix + "PhysicalStorageBuffer OpLoad has power-of-two Aligned");
                    }
                } else if (op == 62u && wc >= 3u) {
                    const u32 ptr = words[idx + 1u];
                    if (auto it = result_types.find(ptr);
                        it != result_types.end() && psb_ptr_types.contains(it->second)) {
                        Expect(wc >= 5u && (words[idx + 3u] & 2u) != 0u &&
                                   std::has_single_bit(words[idx + 4u]),
                               prefix + "PhysicalStorageBuffer OpStore has power-of-two Aligned");
                    }
                } else if (wc >= 3u &&
                           (op == 12u || (op >= 65u && op <= 212u) || op == 57u)) {
                    // Common value-producing ops: record result type & id.
                    const u32 rtype = words[idx + 1u];
                    const u32 rid = words[idx + 2u];
                    if (rid > 0u && rid < bound) {
                        defined_ids.insert(rid);
                        result_types[rid] = rtype;
                    }
                }
            }
        } else if (wc >= 3u && op >= 19u && op <= 52u) {
            // Global types, constants, undefs.
            const u32 rid = (op >= 41u && op <= 51u) || op == 1u ? words[idx + 2u] : words[idx + 1u];
            if (rid > 0u && rid < bound) {
                defined_ids.insert(rid);
                if ((op >= 41u && op <= 51u) || op == 1u) {
                    result_types[rid] = words[idx + 1u];
                }
            }
        } else if (op == 59u && wc >= 4u) { // Global OpVariable
            defined_ids.insert(words[idx + 2u]);
            result_types[words[idx + 2u]] = words[idx + 1u];
        }
        idx += wc;
    }
    Expect(idx == words.size(), prefix + "exact SPIR-V stream end");
}

void ValidateSpirv(std::span<const u32> words, std::string_view label) {
    ValidateSpirvStructure(words, label);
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
    const bool valid = tools.Validate(words.data(), words.size());
    if (!valid && msg.empty()) {
        std::string disasm;
        if (tools.Disassemble(words.data(), words.size(), &disasm)) {
            std::printf("=== %.*s SPIR-V ===\n%s\n", int(label.size()), label.data(),
                        disasm.c_str());
        }
    }
    Expect(valid, std::string(label) + ": spirv-val failed: " + msg);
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

void TestShaderCAbiTypesFlagsAndMinimalExample() {
    const BineShaderCoreApi* api = bine_shader_core_get_api();
    Expect(api != nullptr, "bine_shader_core_get_api non-null");

    // 1. Verify ToIrType maps U8/U16/U32 -> B32 and U64 -> B64, and ToIrOpFlags strips ABS0.
    {
        BineShaderRegisterModel reg_model{};
        bine_shader_register_model_init(&reg_model);
        reg_model.native_wave_size = 32u;
        reg_model.exec_var = BINE_SHADER_FRONTEND_INVALID_VAR;
        reg_model.cond_var = BINE_SHADER_FRONTEND_INVALID_VAR;
        reg_model.carry_var = BINE_SHADER_FRONTEND_INVALID_VAR;
        reg_model.aux_var = BINE_SHADER_FRONTEND_INVALID_VAR;
        reg_model.bank_count = 1u;
        reg_model.banks[0].id = 0u;
        reg_model.banks[0].is_uniform = 1u;
        reg_model.banks[0].count = 8u;
        reg_model.banks[0].base_var = 0u;
        reg_model.banks[0].value_type = BINE_SHADER_TYPE_U32;
        reg_model.banks[0].name_prefix = "u";
        reg_model.total_vars = 8u;

        BineShaderCfgHandle cfg = api->cfg_create();
        BineShaderIrHandle ir = api->ir_create(&reg_model);
        Expect(cfg != nullptr && ir != nullptr, "cfg/ir create");

        BineCfgFlowInst flow{};
        flow.length = 4u;
        flow.kind = BINE_CFG_FLOW_END_PROGRAM;
        flow.branch_cond = BINE_CFG_BRANCH_END;
        flow.exec_op = BINE_CFG_EXEC_NONE;
        char err[128]{};
        uint32_t err_pc = 0u;
        Expect(api->cfg_build(cfg, &flow, 1u, err, sizeof(err), &err_pc) != 0, "cfg_build");
        Expect(api->cfg_compute_dominators(cfg, err, sizeof(err)) != 0, "cfg_compute_dominators");
        Expect(api->cfg_find_loops(cfg, err, sizeof(err)) != 0, "cfg_find_loops");
        Expect(api->cfg_structure(cfg, err, sizeof(err)) != 0, "cfg_structure");
        uint32_t blocks[1]{};
        Expect(api->ir_prepare_blocks(ir, cfg, blocks, 1u, err, sizeof(err)) != 0,
               "ir_prepare_blocks");

        const uint32_t v_u8 = api->ir_add_value(ir, BINE_SHADER_TYPE_U8, 0u, BINE_IR_VALUE_ENTRY, 0u, 0u);
        const uint32_t v_u16 = api->ir_add_value(ir, BINE_SHADER_TYPE_U16, 0u, BINE_IR_VALUE_ENTRY, 1u, 0u);
        const uint32_t v_u32 = api->ir_add_value(ir, BINE_SHADER_TYPE_U32, 0u, BINE_IR_VALUE_ENTRY, 2u, 0u);
        const uint32_t v_u64 = api->ir_add_value(ir, BINE_SHADER_TYPE_U64, 0u, BINE_IR_VALUE_ENTRY, 4u, 0u);

        auto check_val_type = [&](uint32_t val, uint8_t expected, const char* label) {
            BineShaderValueInfo info{};
            Expect(api->ir_get_value(ir, val, &info) != 0, label);
            Expect(info.type == expected, label);
        };
        check_val_type(v_u8, BINE_SHADER_TYPE_B32, "U8 widens to B32");
        check_val_type(v_u16, BINE_SHADER_TYPE_B32, "U16 widens to B32");
        check_val_type(v_u32, BINE_SHADER_TYPE_B32, "U32 maps to B32");
        check_val_type(v_u64, BINE_SHADER_TYPE_B64, "U64 maps to B64");

        // BINE_IR_FLAG_ABS0 (1<<3) must NOT become Ir::FlagDivergent (1<<3);
        // supported flags (SIGNED, HIGH, ROUND_ZERO, REGION_MERGE) must survive.
        const uint32_t args[2]{v_u32, v_u32};
        const uint32_t in_flags = BINE_IR_FLAG_SIGNED | BINE_IR_FLAG_HIGH |
                                  BINE_IR_FLAG_ROUND_ZERO | BINE_IR_FLAG_ABS0 |
                                  BINE_IR_FLAG_CLAMP | BINE_IR_FLAG_REGION_MERGE;
        api->ir_add_inst(ir, 0u, BINE_IR_OP_IADD, BINE_SHADER_TYPE_U32, 0u, args, 2u, 0u,
                         in_flags, 0u);
        BineShaderInstInfo inst_info{};
        Expect(api->ir_get_inst(ir, 0u, 0u, &inst_info) != 0, "ir_get_inst");
        Expect((inst_info.flags & BINE_IR_FLAG_ABS0) == 0u, "ABS0 stripped and not FlagDivergent");
        Expect((inst_info.flags & BINE_IR_FLAG_CLAMP) == 0u, "CLAMP stripped");
        Expect(inst_info.flags == (BINE_IR_FLAG_SIGNED | BINE_IR_FLAG_HIGH |
                                   BINE_IR_FLAG_ROUND_ZERO | BINE_IR_FLAG_REGION_MERGE),
               "supported flags preserved");

        BineShaderMemInfo slot_mem{};
        slot_mem.kind = BINE_IR_MEM_IMAGE_SAMPLE;
        slot_mem.space = BINE_IR_MEM_SPACE_IMAGE;
        slot_mem.access = BINE_IR_MEM_ACCESS_READ;
        slot_mem.words = 1u;
        slot_mem.resource_slot_plus1 = 3u;
        slot_mem.sampler_slot_plus1 = 5u;
        const uint32_t mem_idx = api->ir_add_mem(ir, &slot_mem, "clone_slot_test");
        BineShaderIrHandle cloned = api->ir_clone(ir);
        Expect(cloned != nullptr, "ir_clone");
        if (cloned != nullptr) {
            BineShaderMemInfo cloned_mem{};
            Expect(api->ir_get_mem(cloned, mem_idx, &cloned_mem) != 0, "ir_get_mem on cloned IR");
            Expect(cloned_mem.resource_slot_plus1 == 3u,
                   "ir_clone preserves mem_resource_slots");
            Expect(cloned_mem.sampler_slot_plus1 == 5u,
                   "ir_clone preserves mem_sampler_slots");
            api->ir_destroy(cloned);
        }

        api->ir_destroy(ir);
        api->cfg_destroy(cfg);
    }

#ifdef BINE_TEST_HAS_SYNTH_MINIMAL
    // 2. Compile examples/shader_frontend_minimal/shader_frontend_minimal.c end-to-end.
    {
        const BineShaderFrontendVtable* vt = SynthMinimal::BineShaderFrontendGetVtable();
        Expect(vt != nullptr && vt->describe_stage != nullptr && vt->translate_to_ir != nullptr,
               "shader_frontend_minimal vtable");

        const uint8_t synth_code[16] = {
            0x00u, 0x00u, 0x01u, 0x01u, // FSIN r1, r0
            0x00u, 0x01u, 0x02u, 0x02u, // FCOS r2, r1
            0x00u, 0x02u, 0x03u, 0x03u, // ATOMIC_ADD r3, r2, slot0
            0x00u, 0x00u, 0x00u, 0x04u  // END
        };

        BineShaderStageDesc stage_desc{};
        bine_shader_stage_desc_init(&stage_desc);
        Expect(vt->describe_stage(synth_code, sizeof(synth_code), BINE_SHADER_STAGE_COMPUTE,
                                  &stage_desc) != 0,
               "minimal describe_stage");

        BineShaderStageInterface stage_iface{};
        bine_shader_stage_interface_init(&stage_iface);
        stage_iface.stage = stage_desc.stage;
        stage_iface.subgroup_size = stage_desc.wave_size;
        stage_iface.local_size[0] = stage_desc.workgroup_size[0];
        stage_iface.local_size[1] = stage_desc.workgroup_size[1];
        stage_iface.local_size[2] = stage_desc.workgroup_size[2];

        BineSpirvEmitOptions emit_opts{};
        emit_opts.struct_size = uint32_t(sizeof(emit_opts));
        emit_opts.abi_version = BINE_SHADER_FRONTEND_ABI_VERSION;
        emit_opts.subgroup_size = stage_desc.wave_size;

        std::vector<u32> words;
        auto sink = [](void* ctx, const uint32_t* w, uint32_t count) {
            auto* out = static_cast<std::vector<u32>*>(ctx);
            out->assign(w, w + count);
        };
        char reason[128]{};
        char detail[256]{};
        const int ok = bine_shader_core_compile_with_frontend(
            api, vt, synth_code, sizeof(synth_code), BINE_SHADER_STAGE_COMPUTE, &stage_iface,
            &emit_opts, sink, &words, reason, sizeof(reason), detail, sizeof(detail));
        Expect(ok != 0, std::string("shader_frontend_minimal compile failed: ") + reason + " " +
                              detail);
        if (ok != 0) {
            ValidateSpirv(words, "ShaderFrontendMinimal");
        }
    }
#else
    // 2. Built-in standalone equivalent of shader_frontend_minimal (FSIN + FCOS + ATOMIC_ADD).
    {
        auto get_reg_model = [](uint32_t, BineShaderRegisterModel* out_model) -> int {
            bine_shader_register_model_init(out_model);
            out_model->native_wave_size = 32u;
            out_model->exec_var = BINE_SHADER_FRONTEND_INVALID_VAR;
            out_model->cond_var = BINE_SHADER_FRONTEND_INVALID_VAR;
            out_model->carry_var = BINE_SHADER_FRONTEND_INVALID_VAR;
            out_model->aux_var = BINE_SHADER_FRONTEND_INVALID_VAR;
            out_model->bank_count = 2u;
            out_model->banks[0].id = 0u;
            out_model->banks[0].is_uniform = 1u;
            out_model->banks[0].count = 16u;
            out_model->banks[0].base_var = 0u;
            out_model->banks[0].value_type = BINE_SHADER_TYPE_B32;
            out_model->banks[0].name_prefix = "u";
            out_model->banks[1].id = 1u;
            out_model->banks[1].is_uniform = 0u;
            out_model->banks[1].count = 16u;
            out_model->banks[1].base_var = 16u;
            out_model->banks[1].value_type = BINE_SHADER_TYPE_F32;
            out_model->banks[1].name_prefix = "x";
            out_model->total_vars = 32u;
            return 1;
        };

        auto describe_stage = [](const void*, uint64_t code_size, uint32_t stage_hint,
                                 BineShaderStageDesc* out_desc) -> int {
            if (out_desc == nullptr || code_size == 0u) {
                return 0;
            }
            bine_shader_stage_desc_init(out_desc);
            out_desc->stage = stage_hint;
            out_desc->wave_size = 32u;
            out_desc->workgroup_size[0] = 1u;
            out_desc->workgroup_size[1] = 1u;
            out_desc->workgroup_size[2] = 1u;
            return 1;
        };

        auto translate_to_ir = [](const void*, uint64_t, uint32_t, void* builder_ctx,
                                  BineShaderResourceDesc* out_resources, uint32_t max_resources,
                                  uint32_t* out_resource_count) -> int {
            auto* ctx = static_cast<BineShaderFrontendBuildContext*>(builder_ctx);
            BineCfgFlowInst flow{};
            flow.length = 16u;
            flow.kind = BINE_CFG_FLOW_END_PROGRAM;
            flow.branch_cond = BINE_CFG_BRANCH_END;
            flow.exec_op = BINE_CFG_EXEC_NONE;
            char err[128]{};
            uint32_t err_pc = 0u;
            if (ctx->api->cfg_build(ctx->cfg, &flow, 1u, err, sizeof(err), &err_pc) == 0 ||
                ctx->api->cfg_compute_dominators(ctx->cfg, err, sizeof(err)) == 0 ||
                ctx->api->cfg_find_loops(ctx->cfg, err, sizeof(err)) == 0 ||
                ctx->api->cfg_structure(ctx->cfg, err, sizeof(err)) == 0) {
                return 0;
            }
            uint32_t blocks[1]{};
            if (ctx->api->ir_prepare_blocks(ctx->ir, ctx->cfg, blocks, 1u, err, sizeof(err)) == 0) {
                return 0;
            }

            const uint32_t r0 = ctx->api->ir_add_value(ctx->ir, BINE_SHADER_TYPE_F32, 0u,
                                                       BINE_IR_VALUE_ENTRY, 16u, 0u);
            const uint32_t v_sin = ctx->api->ir_add_inst(ctx->ir, 0u, BINE_IR_OP_FSIN,
                                                         BINE_SHADER_TYPE_F32, 0u, &r0, 1u, 0u, 0u, 0u);
            const uint32_t v_cos = ctx->api->ir_add_inst(ctx->ir, 0u, BINE_IR_OP_FCOS,
                                                         BINE_SHADER_TYPE_F32, 0u, &v_sin, 1u, 0u, 0u, 4u);
            const uint32_t v_data = ctx->api->ir_add_value(ctx->ir, BINE_SHADER_TYPE_U32, 0u,
                                                           BINE_IR_VALUE_ENTRY, 0u, 1u);
            const uint32_t v_addr = ctx->api->ir_add_value(ctx->ir, BINE_SHADER_TYPE_U32, 0u,
                                                           BINE_IR_VALUE_ENTRY, 16u, 0u);
            (void)v_cos;

            BineShaderMemInfo mem{};
            mem.kind = BINE_IR_MEM_BUFFER_ATOMIC;
            mem.space = BINE_IR_MEM_SPACE_GLOBAL;
            mem.access = BINE_IR_MEM_ACCESS_ATOMIC;
            mem.atomic_op = BINE_SHADER_ATOMIC_ADD;
            mem.return_old = 1u;
            mem.words = 1u;
            mem.data_words = 1u;
            mem.size = 4u;
            mem.address_arg = 0u;
            mem.address_words = 1u;
            mem.data_arg = 1u;
            mem.exec_arg = BINE_SHADER_NO_ARG;
            mem.index_arg = BINE_SHADER_NO_ARG;
            mem.offset_arg = BINE_SHADER_NO_ARG;
            mem.soffset_arg = BINE_SHADER_NO_ARG;
            mem.resource_arg = 1u;
            mem.sampler_arg = BINE_SHADER_NO_ARG;
            mem.group = BINE_SHADER_NO_BLOCK;
            mem.flags = BINE_IR_MEM_OFFEN;
            mem.resource_slot_plus1 = 1u;
            const uint32_t mem_idx = ctx->api->ir_add_mem(ctx->ir, &mem, "atomic_add");
            const uint32_t atomic_args[2]{v_addr, v_data};
            ctx->api->ir_add_inst(ctx->ir, 0u, BINE_IR_OP_BUFFER_ATOMIC, BINE_SHADER_TYPE_B32, 0u,
                                  atomic_args, 2u, mem_idx, 0u, 8u);

            if (out_resources != nullptr && max_resources >= 1u && out_resource_count != nullptr) {
                bine_shader_resource_desc_init(&out_resources[0]);
                out_resources[0].slot = 0u;
                out_resources[0].kind = BINE_SHADER_RESOURCE_STORAGE_BUF;
                out_resources[0].usage_mask = BINE_SHADER_USAGE_ATOMIC;
                bine_shader_resource_desc_set_binding(&out_resources[0], 0u, 0u);
                *out_resource_count = 1u;
            }
            return 1;
        };

        BineShaderFrontendVtable vt{};
        bine_shader_frontend_vtable_init(&vt);
        vt.frontend_name = "builtin-minimal-synth";
        vt.get_register_model = get_reg_model;
        vt.describe_stage = describe_stage;
        vt.translate_to_ir = translate_to_ir;

        const uint8_t synth_code[16]{};
        BineShaderStageDesc stage_desc{};
        bine_shader_stage_desc_init(&stage_desc);
        Expect(vt.describe_stage(synth_code, sizeof(synth_code), BINE_SHADER_STAGE_COMPUTE,
                                 &stage_desc) != 0,
               "builtin minimal describe_stage");

        BineShaderStageInterface stage_iface{};
        bine_shader_stage_interface_init(&stage_iface);
        stage_iface.stage = stage_desc.stage;
        stage_iface.subgroup_size = stage_desc.wave_size;
        stage_iface.local_size[0] = stage_desc.workgroup_size[0];
        stage_iface.local_size[1] = stage_desc.workgroup_size[1];
        stage_iface.local_size[2] = stage_desc.workgroup_size[2];

        BineSpirvEmitOptions emit_opts{};
        emit_opts.struct_size = uint32_t(sizeof(emit_opts));
        emit_opts.abi_version = BINE_SHADER_FRONTEND_ABI_VERSION;
        emit_opts.subgroup_size = stage_desc.wave_size;

        std::vector<u32> words;
        auto sink = [](void* ctx, const uint32_t* w, uint32_t count) {
            auto* out = static_cast<std::vector<u32>*>(ctx);
            out->assign(w, w + count);
        };
        char reason[128]{};
        char detail[256]{};
        const int ok = bine_shader_core_compile_with_frontend(
            api, &vt, synth_code, sizeof(synth_code), BINE_SHADER_STAGE_COMPUTE, &stage_iface,
            &emit_opts, sink, &words, reason, sizeof(reason), detail, sizeof(detail));
        Expect(ok != 0, std::string("builtin minimal compile failed: ") + reason + " " + detail);
        if (ok != 0) {
            ValidateSpirv(words, "BuiltinShaderFrontendMinimal");
        }
    }
#endif

    // 3. Compile a shader with 2 different images and 2 different samplers + explicit bindings.
    {
        auto get_reg_model = [](uint32_t, BineShaderRegisterModel* out_model) -> int {
            bine_shader_register_model_init(out_model);
            out_model->native_wave_size = 32u;
            out_model->exec_var = BINE_SHADER_FRONTEND_INVALID_VAR;
            out_model->cond_var = BINE_SHADER_FRONTEND_INVALID_VAR;
            out_model->carry_var = BINE_SHADER_FRONTEND_INVALID_VAR;
            out_model->aux_var = BINE_SHADER_FRONTEND_INVALID_VAR;
            out_model->bank_count = 2u;
            out_model->banks[0].id = 0u;
            out_model->banks[0].is_uniform = 1u;
            out_model->banks[0].count = 16u;
            out_model->banks[0].base_var = 0u;
            out_model->banks[0].value_type = BINE_SHADER_TYPE_B32;
            out_model->banks[0].name_prefix = "u";
            out_model->banks[1].id = 1u;
            out_model->banks[1].is_uniform = 0u;
            out_model->banks[1].count = 16u;
            out_model->banks[1].base_var = 16u;
            out_model->banks[1].value_type = BINE_SHADER_TYPE_F32;
            out_model->banks[1].name_prefix = "v";
            out_model->total_vars = 32u;
            return 1;
        };

        auto translate_to_ir = [](const void*, uint64_t, uint32_t, void* builder_ctx,
                                  BineShaderResourceDesc* out_resources, uint32_t max_resources,
                                  uint32_t* out_resource_count) -> int {
            auto* ctx = static_cast<BineShaderFrontendBuildContext*>(builder_ctx);
            BineCfgFlowInst flow{};
            flow.length = 4u;
            flow.kind = BINE_CFG_FLOW_END_PROGRAM;
            flow.branch_cond = BINE_CFG_BRANCH_END;
            flow.exec_op = BINE_CFG_EXEC_NONE;
            char err[128]{};
            uint32_t err_pc = 0u;
            if (ctx->api->cfg_build(ctx->cfg, &flow, 1u, err, sizeof(err), &err_pc) == 0 ||
                ctx->api->cfg_compute_dominators(ctx->cfg, err, sizeof(err)) == 0 ||
                ctx->api->cfg_find_loops(ctx->cfg, err, sizeof(err)) == 0 ||
                ctx->api->cfg_structure(ctx->cfg, err, sizeof(err)) == 0) {
                return 0;
            }
            uint32_t blocks[1]{};
            if (ctx->api->ir_prepare_blocks(ctx->ir, ctx->cfg, blocks, 1u, err, sizeof(err)) == 0) {
                return 0;
            }

            const uint32_t uv_x = ctx->api->ir_add_value(ctx->ir, BINE_SHADER_TYPE_F32, 0u,
                                                         BINE_IR_VALUE_ENTRY, 16u, 0u);
            const uint32_t uv_y = ctx->api->ir_add_value(ctx->ir, BINE_SHADER_TYPE_F32, 0u,
                                                         BINE_IR_VALUE_ENTRY, 17u, 0u);
            const uint32_t args[2]{uv_x, uv_y};

            auto emit_sample = [&](uint32_t img_slot, uint32_t smp_slot, uint32_t pc) {
                BineShaderMemInfo mem{};
                mem.kind = BINE_IR_MEM_IMAGE_SAMPLE;
                mem.space = BINE_IR_MEM_SPACE_IMAGE;
                mem.access = BINE_IR_MEM_ACCESS_READ;
                mem.words = 1u;
                mem.address_arg = 0u;
                mem.address_words = 2u;
                mem.exec_arg = BINE_SHADER_NO_ARG;
                mem.index_arg = BINE_SHADER_NO_ARG;
                mem.offset_arg = BINE_SHADER_NO_ARG;
                mem.soffset_arg = BINE_SHADER_NO_ARG;
                mem.resource_arg = BINE_SHADER_NO_ARG;
                mem.sampler_arg = BINE_SHADER_NO_ARG;
                mem.data_arg = BINE_SHADER_NO_ARG;
                mem.dmask = 0x1u;
                mem.image_mods = BINE_IR_IMAGE_MOD_LEVEL0;
                mem.group = BINE_SHADER_NO_BLOCK;
                mem.resource_slot_plus1 = static_cast<uint8_t>(img_slot + 1u);
                mem.sampler_slot_plus1 = static_cast<uint8_t>(smp_slot + 1u);
                const uint32_t mem_idx = ctx->api->ir_add_mem(ctx->ir, &mem, "sample_2d");
                return ctx->api->ir_add_inst(ctx->ir, 0u, BINE_IR_OP_IMAGE_SAMPLE,
                                             BINE_SHADER_TYPE_B32, 0u, args, 2u, mem_idx, 0u, pc);
            };

            const uint32_t s0 = emit_sample(0u, 2u, 0u);
            const uint32_t s1 = emit_sample(1u, 3u, 4u);
            const uint32_t add_args[2]{s0, s1};
            ctx->api->ir_add_inst(ctx->ir, 0u, BINE_IR_OP_IADD, BINE_SHADER_TYPE_B32, 0u,
                                  add_args, 2u, 0u, 0u, 8u);

            if (out_resources != nullptr && max_resources >= 4u && out_resource_count != nullptr) {
                for (uint32_t i = 0u; i < 4u; ++i) {
                    bine_shader_resource_desc_init(&out_resources[i]);
                    out_resources[i].slot = i;
                    out_resources[i].image_dim = BINE_SHADER_IMAGE_DIM_2D;
                    out_resources[i].sample_class = BINE_SHADER_SAMPLE_CLASS_FLOAT;
                    out_resources[i].comp_swizzle[0] = BINE_SHADER_SWIZZLE_RED;
                    out_resources[i].comp_swizzle[1] = BINE_SHADER_SWIZZLE_GREEN;
                    out_resources[i].comp_swizzle[2] = BINE_SHADER_SWIZZLE_BLUE;
                    out_resources[i].comp_swizzle[3] = BINE_SHADER_SWIZZLE_ALPHA;
                }
                out_resources[0].kind = BINE_SHADER_RESOURCE_SAMPLED_IMAGE;
                out_resources[0].usage_mask = BINE_SHADER_USAGE_SAMPLE;
                bine_shader_resource_desc_set_binding(&out_resources[0], 1u, 10u);

                out_resources[1].kind = BINE_SHADER_RESOURCE_SAMPLED_IMAGE;
                out_resources[1].usage_mask = BINE_SHADER_USAGE_SAMPLE;
                bine_shader_resource_desc_set_binding(&out_resources[1], 1u, 11u);

                out_resources[2].kind = BINE_SHADER_RESOURCE_SAMPLER;
                out_resources[2].usage_mask = BINE_SHADER_USAGE_SAMPLE;
                bine_shader_resource_desc_set_binding(&out_resources[2], 1u, 12u);

                out_resources[3].kind = BINE_SHADER_RESOURCE_SAMPLER;
                out_resources[3].usage_mask = BINE_SHADER_USAGE_SAMPLE;
                bine_shader_resource_desc_set_binding(&out_resources[3], 1u, 13u);

                *out_resource_count = 4u;
            }
            return 1;
        };

        BineShaderFrontendVtable vt{};
        bine_shader_frontend_vtable_init(&vt);
        vt.frontend_name = "multi-sampler-test";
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
            api, &vt, dummy_code, sizeof(dummy_code), BINE_SHADER_STAGE_COMPUTE, &stage_iface,
            &emit_opts, sink, &words, reason, sizeof(reason), detail, sizeof(detail));
        Expect(ok != 0, std::string("Multi-sampler compile failed: ") + reason + " " + detail);
        if (ok != 0) {
            ValidateSpirv(words, "MultiSamplerFrontend");
            auto has_binding = [&](uint32_t binding_val) {
                for (size_t idx = 5u; idx + 3u < words.size();) {
                    const uint32_t op_word = words[idx];
                    const uint32_t wc = op_word >> 16u;
                    const uint32_t op = op_word & 0xFFFFu;
                    if (wc == 0u) {
                        break;
                    }
                    if (op == 71u && wc == 4u && words[idx + 2u] == 33u &&
                        words[idx + 3u] == binding_val) {
                        return true;
                    }
                    idx += wc;
                }
                return false;
            };
            Expect(has_binding(10u), "image 0 binding 10 present");
            Expect(has_binding(11u), "image 1 binding 11 present");
            Expect(has_binding(12u), "sampler 0 binding 12 present");
            Expect(has_binding(13u), "sampler 1 binding 13 present");
        }
    }
}


u32 CountSpvOpcode(std::span<const u32> words, u32 target_op) {
    u32 count = 0;
    for (size_t idx = 5u; idx < words.size();) {
        const u32 wc = words[idx] >> 16u;
        const u32 op = words[idx] & 0xFFFFu;
        if (wc == 0u || idx + wc > words.size()) {
            break;
        }
        if (op == target_op) {
            ++count;
        }
        idx += wc;
    }
    return count;
}

u32 CountSpvDecoration(std::span<const u32> words, u32 decoration) {
    u32 count = 0;
    for (size_t idx = 5u; idx < words.size();) {
        const u32 wc = words[idx] >> 16u;
        const u32 op = words[idx] & 0xFFFFu;
        if (wc == 0u || idx + wc > words.size()) {
            break;
        }
        if (op == 71u && wc >= 3u && words[idx + 2u] == decoration) {
            ++count;
        }
        idx += wc;
    }
    return count;
}

u32 CountSpvWorkgroupVars(std::span<const u32> words) {
    u32 count = 0;
    for (size_t idx = 5u; idx < words.size();) {
        const u32 wc = words[idx] >> 16u;
        const u32 op = words[idx] & 0xFFFFu;
        if (wc == 0u || idx + wc > words.size()) {
            break;
        }
        if (op == 59u && wc >= 4u && words[idx + 3u] == 4u) { // StorageClass::Workgroup = 4
            ++count;
        }
        idx += wc;
    }
    return count;
}

struct ScopedEnv {
    std::string name;
    bool had_old = false;
    std::string old_val;

    ScopedEnv(const char* k, const char* v) : name(k) {
        if (const char* cur = std::getenv(k)) {
            had_old = true;
            old_val = cur;
        }
        if (v != nullptr) {
            setenv(k, v, 1);
        } else {
            unsetenv(k);
        }
    }
    ~ScopedEnv() {
        if (had_old) {
            setenv(name.c_str(), old_val.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};

void TestPhase1SpirvQualityOptimizations() {
    const std::vector<Cfg::FlowInst> flow{MakeNormal(0), MakeEnd()};
    Cfg::Program cfg;
    Expect(Cfg::Build(flow, cfg, nullptr), "Phase1 CS CFG");
    Cfg::Dominators dom;
    Expect(Cfg::ComputeDominators(cfg, dom, nullptr), "Phase1 CS Dom");
    Cfg::LoopInfo loops;
    Expect(Cfg::FindLoops(cfg, dom, loops, nullptr), "Phase1 CS Loops");
    Cfg::Tree tree;
    Expect(Cfg::Structure(cfg, dom, loops, tree, nullptr), "Phase1 CS Structure");

    auto build_cs = [&](bool with_ballot) {
        Ir::Program ir{&kWave32Model};
        ir.block_of_cfg.assign(cfg.blocks.size(), 0);
        Ir::Block blk;
        blk.cfg_block = 0;
        blk.order = 0;
        blk.begin_pc = 0;
        blk.end_pc = 8;

        const u32 tid = ir.AddValue(Ir::Type::B32, false, Ir::ValueKind::Entry, VectorVar(0));
        const u32 zero = ir.AddInst(blk, Ir::Op::Const, Ir::Type::B32, true, {}, 0, 0, 0);
        u32 payload = tid;
        if (with_ballot) {
            const u32 pred = ir.AddInst(
                blk, Ir::Op::ICmp, Ir::Type::U1, false, {tid, zero}, u32(Ir::IntCond::Ne), 0, 0);
            const u32 bal =
                ir.AddInst(blk, Ir::Op::Ballot, Ir::Type::B64, true, {pred}, 0, 0, 0);
            payload = ir.AddInst(blk, Ir::Op::Lo32, Ir::Type::B32, true, {bal}, 0, 0, 0);
        }

        Ir::MemInfo store_mem{};
        store_mem.kind = Ir::MemKind::BufferStore;
        store_mem.size = 4;
        store_mem.data_words = 1;
        store_mem.flags = Ir::MemOffen;
        store_mem.address_arg = 0;
        store_mem.data_arg = 1;
        store_mem.group = 1;
        const u32 sm_idx = u32(ir.mem.size());
        ir.mem.push_back(store_mem);
        ir.AddVoid(blk, Ir::Op::BufferStore, {zero, payload}, sm_idx);
        ir.blocks.push_back(std::move(blk));
        return ir;
    };

    Core::ResourceBindingDesc buf{};
    buf.slot = 0;
    buf.kind = Core::ResourceKind::Buffer;
    buf.usage_mask = Core::UsageWrite;
    buf.buffer_stride = 4;
    buf.descriptor_set = 0;
    buf.binding = 0;
    const std::vector<Core::ResourceBindingDesc> resources{buf};
    const std::vector<u32> node_slots{0u};
    const std::vector<u32> node_samplers{Core::NoResourceSlot};

    Core::StageInterfaceDesc stage{};
    stage.stage = Core::ShaderStage::Compute;
    stage.subgroup_size = 32;
    stage.local_size = {64, 1, 1};
    stage.system_inputs.push_back(Core::SystemValueBinding{
        .kind = Core::SystemValueKind::LocalInvocationId,
        .entry_var = VectorVar(0),
        .component = 0,
    });

    Core::BackendOptions opts{};
    opts.subgroup_size = 32;
    Spirv::SpirvBackend backend;

    const Ir::Program pure_ir = build_cs(false);
    const auto pure_opt =
        backend.Emit(pure_ir, cfg, dom, tree, resources, node_slots, node_samplers, stage, opts);
    Expect(pure_opt.ok, "Phase1 pure CS emits: " + pure_opt.reason);
    ValidateSpirv(pure_opt.binary, "Phase1_CS_NoWaveSync");
    Expect(CountSpvWorkgroupVars(pure_opt.binary) == 0u &&
               CountSpvOpcode(pure_opt.binary, 224u) == 0u,
           "BB_V2_COND_WAVE_SYNC eliminates unused Workgroup LDS & entry barrier");

    {
        ScopedEnv rollback{"BB_V2_COND_WAVE_SYNC", "0"};
        const auto pure_old = backend.Emit(pure_ir, cfg, dom, tree, resources, node_slots,
                                           node_samplers, stage, opts);
        Expect(pure_old.ok, "Phase1 pure CS rollback emits");
        ValidateSpirv(pure_old.binary, "Phase1_CS_RollbackWaveSync");
        Expect(CountSpvWorkgroupVars(pure_old.binary) == 1u &&
                   CountSpvOpcode(pure_old.binary, 224u) == 1u,
               "BB_V2_COND_WAVE_SYNC=0 restores legacy InitWaveSync");
    }

    const Ir::Program bal_ir = build_cs(true);
    const auto bal_fast =
        backend.Emit(bal_ir, cfg, dom, tree, resources, node_slots, node_samplers, stage, opts);
    Expect(bal_fast.ok, "Phase1 fast ballot CS emits: " + bal_fast.reason);
    ValidateSpirv(bal_fast.binary, "Phase1_CS_FastSplitBallot");
    Expect(CountSpvOpcode(bal_fast.binary, 246u) == 1u &&
               CountSpvOpcode(bal_fast.binary, 229u) == 0u,
           "BB_V2_FAST_SPLIT_BALLOT uses 1 WaveRendezvous loop and 0 AtomicExchange");

    {
        ScopedEnv rollback{"BB_V2_FAST_SPLIT_BALLOT", "0"};
        const auto bal_old = backend.Emit(bal_ir, cfg, dom, tree, resources, node_slots,
                                          node_samplers, stage, opts);
        Expect(bal_old.ok, "Phase1 slow ballot CS emits");
        ValidateSpirv(bal_old.binary, "Phase1_CS_SlowSplitBallot");
        Expect(CountSpvOpcode(bal_old.binary, 246u) == 3u &&
                   CountSpvOpcode(bal_old.binary, 229u) == 2u,
               "BB_V2_FAST_SPLIT_BALLOT=0 restores 3-rendezvous path");
    }

    // Bindless push-constant NonUniform check:
    {
        Ir::Program bir{&kWave32Model};
        bir.block_of_cfg.assign(cfg.blocks.size(), 0);
        Ir::Block bblk;
        bblk.cfg_block = 0;
        bblk.order = 0;
        bblk.begin_pc = 0;
        bblk.end_pc = 8;

        const u32 uv = bir.AddInst(bblk, Ir::Op::Const, Ir::Type::F32, false, {}, 0x3F000000u, 0, 0);
        Ir::MemInfo sm{};
        sm.kind = Ir::MemKind::ImageSample;
        sm.space = Ir::MemSpace::Image;
        sm.group = 1u;
        sm.word = 0;
        sm.words = 1;
        sm.dmask = 0x1u;
        sm.address_arg = 0;
        sm.address_words = 2;
        const u32 sm_idx = u32(bir.mem.size());
        bir.mem.push_back(sm);
        const u32 sampled =
            bir.AddInst(bblk, Ir::Op::ImageSample, Ir::Type::B32, false, {uv, uv}, sm_idx);

        Ir::MemInfo ex{};
        ex.kind = Ir::MemKind::Export;
        ex.space = Ir::MemSpace::Export;
        ex.exp_target = 0;
        ex.exp_en = 0x1u;
        ex.words = 1;
        ex.data_words = 1;
        ex.data_arg = 0;
        const u32 ex_idx = u32(bir.mem.size());
        bir.mem.push_back(ex);
        bir.AddVoid(bblk, Ir::Op::Export, {sampled}, ex_idx);
        bir.blocks.push_back(std::move(bblk));

        Core::ResourceBindingDesc img{};
        img.slot = 0;
        img.kind = Core::ResourceKind::Image;
        img.dim = Core::ImageDim::Dim2D;
        img.sample_class = Core::SampleClass::Float;
        img.usage_mask = Core::UsageSample;
        img.bindless_eligible = true;
        img.bindless_class = Core::BindlessImageClass::Plain2D;

        Core::ResourceBindingDesc smp{};
        smp.slot = 1;
        smp.kind = Core::ResourceKind::Sampler;
        smp.usage_mask = Core::UsageSample;
        smp.bindless_eligible = true;

        const std::vector<Core::ResourceBindingDesc> bres{img, smp};
        const std::vector<u32> bslots{0u, Core::NoResourceSlot};
        const std::vector<u32> bsamplers{1u, Core::NoResourceSlot};

        Core::StageInterfaceDesc fstage{};
        fstage.stage = Core::ShaderStage::Fragment;
        fstage.subgroup_size = 64;
        fstage.bindless.enabled = true;
        fstage.bindless.set = 1u;
        fstage.bindless.image_count = 1u;
        fstage.bindless.sampler_count = 1u;
        fstage.bindless.sampler_binding = 10u;
        fstage.bindless.sampler_capacity = 64u;
        fstage.bindless.image_bindings[u32(Core::BindlessImageClass::Plain2D)] = 0u;
        fstage.bindless.image_capacities[u32(Core::BindlessImageClass::Plain2D)] = 256u;

        Core::BackendOptions bopts{};
        bopts.subgroup_size = 64;

        const auto uni = backend.Emit(bir, cfg, dom, tree, bres, bslots, bsamplers, fstage, bopts);
        Expect(uni.ok, "Phase1 uniform bindless emits: " + uni.reason);
        ValidateSpirv(uni.binary, "Phase1_Bindless_Uniform");
        Expect(CountSpvDecoration(uni.binary, 5300u) == 0u,
               "BB_V2_UNIFORM_BINDLESS_PUSH omits NonUniform on PushData()[const][const]");
        {
            ScopedEnv rb{"BB_V2_UNIFORM_BINDLESS_PUSH", "0"};
            const auto old_uni =
                backend.Emit(bir, cfg, dom, tree, bres, bslots, bsamplers, fstage, bopts);
            Expect(old_uni.ok && CountSpvDecoration(old_uni.binary, 5300u) == 2u,
                   "BB_V2_UNIFORM_BINDLESS_PUSH=0 restores NonUniform on image & sampler indices");
        }
    }
}

void TestPhase2SpirvQualityOptimizations() {
    Spirv::SpirvBackend backend;
    const std::vector<Cfg::FlowInst> flow{MakeNormal(0), MakeEnd()};
    Cfg::Program cfg;
    Expect(Cfg::Build(flow, cfg, nullptr), "Phase2 CFG");
    Cfg::Dominators dom;
    Expect(Cfg::ComputeDominators(cfg, dom, nullptr), "Phase2 Dom");
    Cfg::LoopInfo loops;
    Expect(Cfg::FindLoops(cfg, dom, loops, nullptr), "Phase2 Loops");
    Cfg::Tree tree;
    Expect(Cfg::Structure(cfg, dom, loops, tree, nullptr), "Phase2 Structure");

    // 1. BB_V2_MEM_LIVE_WIDE: BufferLoad x4 with only word 3 live -> 1 SSBO OpLoad instead of 4.
    {
        Ir::Program ir{&kWave32Model};
        ir.block_of_cfg.assign(cfg.blocks.size(), 0);
        Ir::Block blk;
        blk.cfg_block = 0;
        blk.order = 0;
        blk.begin_pc = 0;
        blk.end_pc = 8;
        const u32 c0 = ir.AddInst(blk, Ir::Op::Const, Ir::Type::B32, true, {}, 0u, 0, 0);
        for (u32 w = 0; w < 4; ++w) {
            Ir::MemInfo ld{};
            ld.kind = Ir::MemKind::BufferLoad;
            ld.group = 0u;
            ld.word = u8(w);
            ld.words = 4u;
            ld.size = 16u;
            ld.flags = Ir::MemOffen;
            ld.address_words = 1u;
            ld.address_arg = 0u;
            const u32 m_idx = u32(ir.mem.size());
            ir.mem.push_back(ld);
            const u32 r = ir.AddInst(blk, Ir::Op::BufferLoad, Ir::Type::B32, false, {c0}, m_idx);
            if (w == 3u) {
                const u32 f = ir.AddInst(blk, Ir::Op::Bitcast, Ir::Type::F32, false, {r});
                Ir::MemInfo ex{};
                ex.kind = Ir::MemKind::Export;
                ex.space = Ir::MemSpace::Export;
                ex.group = 1u;
                ex.exp_target = 0;
                ex.exp_en = 0x1u;
                ex.words = 1u;
                ex.data_words = 1u;
                ex.data_arg = 0u;
                const u32 ex_idx = u32(ir.mem.size());
                ir.mem.push_back(ex);
                ir.AddVoid(blk, Ir::Op::Export, {f}, ex_idx);
            }
        }
        ir.blocks.push_back(std::move(blk));

        Core::ResourceBindingDesc buf{};
        buf.slot = 0u;
        buf.kind = Core::ResourceKind::Buffer;
        buf.usage_mask = Core::UsageLoad;
        buf.binding = 0u;
        const std::vector<Core::ResourceBindingDesc> res{buf};
        const std::vector<u32> slots{0u, 0u, 0u, 0u, Core::NoResourceSlot};
        const std::vector<u32> samplers(5, Core::NoResourceSlot);

        Core::StageInterfaceDesc fstage{};
        fstage.stage = Core::ShaderStage::Fragment;
        fstage.subgroup_size = 64;
        Core::BackendOptions opts{};
        opts.subgroup_size = 64;
        opts.buffer_offsets = false;

        const auto live_res = backend.Emit(ir, cfg, dom, tree, res, slots, samplers, fstage, opts);
        Expect(live_res.ok, "Phase2 live BufferLoad x4 emits: " + live_res.reason);
        ValidateSpirv(live_res.binary, "Phase2_LiveBufferLoad");
        {
            ScopedEnv rb{"BB_V2_MEM_LIVE_WIDE", "0"};
            const auto full_res = backend.Emit(ir, cfg, dom, tree, res, slots, samplers, fstage, opts);
            Expect(full_res.ok, "Phase2 full BufferLoad x4 emits");
            ValidateSpirv(full_res.binary, "Phase2_FullBufferLoad");
            Expect(CountSpvOpcode(live_res.binary, 61u) + 3u <=
                       CountSpvOpcode(full_res.binary, 61u),
                   "BB_V2_MEM_LIVE_WIDE prunes 3 dead words from BufferLoad x4");
        }
    }

    // 2. BB_V2_GATHER_OPT: dead texel pruning + single-mip native OpImageGather.
    {
        Ir::Program ir{&kWave32Model};
        ir.block_of_cfg.assign(cfg.blocks.size(), 0);
        Ir::Block blk;
        blk.cfg_block = 0;
        blk.order = 0;
        blk.begin_pc = 0;
        blk.end_pc = 8;
        const u32 u_half = ir.AddInst(blk, Ir::Op::Const, Ir::Type::F32, false, {}, 0x3F000000u, 0, 0);
        u32 g2 = Ir::NoValue;
        for (u32 w = 0; w < 4; ++w) {
            Ir::MemInfo gm{};
            gm.kind = Ir::MemKind::ImageGather;
            gm.space = Ir::MemSpace::Image;
            gm.group = 0u;
            gm.word = u8(w);
            gm.words = 4u;
            gm.dmask = 0x1u;
            gm.image_mods = Ir::ImageModBit(Ir::ImageModLevel0);
            gm.address_words = 2u;
            gm.address_arg = 0u;
            const u32 m_idx = u32(ir.mem.size());
            ir.mem.push_back(gm);
            const u32 r = ir.AddInst(blk, Ir::Op::ImageGather, Ir::Type::B32, false, {u_half, u_half}, m_idx);
            if (w == 2u) {
                g2 = r;
            }
        }
        const u32 gf = ir.AddInst(blk, Ir::Op::Bitcast, Ir::Type::F32, false, {g2});
        Ir::MemInfo ex{};
        ex.kind = Ir::MemKind::Export;
        ex.space = Ir::MemSpace::Export;
        ex.group = 1u;
        ex.exp_target = 0;
        ex.exp_en = 0x1u;
        ex.words = 1u;
        ex.data_words = 1u;
        ex.data_arg = 0u;
        const u32 ex_idx = u32(ir.mem.size());
        ir.mem.push_back(ex);
        ir.AddVoid(blk, Ir::Op::Export, {gf}, ex_idx);
        ir.blocks.push_back(std::move(blk));

        Core::ResourceBindingDesc img{};
        img.slot = 0u;
        img.kind = Core::ResourceKind::Image;
        img.dim = Core::ImageDim::Dim2D;
        img.sample_class = Core::SampleClass::Float;
        img.usage_mask = Core::UsageGather | Core::UsageGatherLevelZero;
        img.binding = 0u;

        Core::ResourceBindingDesc smp{};
        smp.slot = 1u;
        smp.kind = Core::ResourceKind::Sampler;
        smp.usage_mask = Core::UsageGather | Core::UsageGatherLevelZero;
        smp.binding = 1u;

        std::vector<Core::ResourceBindingDesc> res{img, smp};
        const std::vector<u32> slots{0u, 0u, 0u, 0u, Core::NoResourceSlot};
        const std::vector<u32> samplers{1u, 1u, 1u, 1u, Core::NoResourceSlot};
        Core::StageInterfaceDesc fstage{};
        fstage.stage = Core::ShaderStage::Fragment;
        fstage.subgroup_size = 64;
        Core::BackendOptions opts{};
        opts.subgroup_size = 64;

        const auto pruned = backend.Emit(ir, cfg, dom, tree, res, slots, samplers, fstage, opts);
        Expect(pruned.ok, "Phase2 pruned gather_lz emits: " + pruned.reason);
        ValidateSpirv(pruned.binary, "Phase2_GatherLz_Pruned");
        Expect(CountSpvOpcode(pruned.binary, 88u) == 1u,
               "BB_V2_GATHER_OPT emits 1 sample when 1 of 4 gather_lz texels is live");
        {
            ScopedEnv rb{"BB_V2_GATHER_OPT", "0"};
            const auto unpruned = backend.Emit(ir, cfg, dom, tree, res, slots, samplers, fstage, opts);
            Expect(unpruned.ok && CountSpvOpcode(unpruned.binary, 88u) == 4u,
                   "BB_V2_GATHER_OPT=0 emits all 4 samples");
        }

        res[0].opaque_frontend_key = 1ull;
        const auto native_g = backend.Emit(ir, cfg, dom, tree, res, slots, samplers, fstage, opts);
        Expect(native_g.ok, "Phase2 single-mip native gather emits: " + native_g.reason);
        ValidateSpirv(native_g.binary, "Phase2_GatherLz_SingleMip");
        Expect(CountSpvOpcode(native_g.binary, 96u) == 1u &&
                   CountSpvOpcode(native_g.binary, 88u) == 0u,
               "Single-mip gather_lz lowers to 1 native OpImageGather");
    }
}

void TestPhase3SpirvQualityOptimizations() {
    Spirv::SpirvBackend backend;

    // 1. OptimizeProgram + UseKind::Branch: local Ballot eliminated even when VCC branch exists!
    {
        const std::vector<Cfg::FlowInst> flow{
            MakeCondBranch(Cfg::BranchCond::CarryNonZero, 8), // 0
            MakeNormal(1),                                    // 4
            MakeEnd(),                                        // 8
        };
        Cfg::Program cfg;
        Expect(Cfg::Build(flow, cfg, nullptr), "Phase3 branch CFG");
        Cfg::Dominators dom;
        Expect(Cfg::ComputeDominators(cfg, dom, nullptr), "Phase3 branch Dom");
        Cfg::LoopInfo loops;
        Expect(Cfg::FindLoops(cfg, dom, loops, nullptr), "Phase3 branch Loops");
        Cfg::Tree tree;
        Expect(Cfg::Structure(cfg, dom, loops, tree, nullptr), "Phase3 branch Structure");

        Ir::Program ir{&kWave32Model};
        ir.block_of_cfg.assign(cfg.blocks.size(), Ir::NoBlock);
        for (u32 i = 0; i + 1 < cfg.blocks.size(); ++i) {
            Ir::Block b;
            b.cfg_block = i;
            b.order = i;
            b.cond = cfg.blocks[i].cond;
            b.succ = cfg.blocks[i].succ;
            ir.block_of_cfg[i] = i;
            ir.blocks.push_back(std::move(b));
        }
        Ir::Block& b0 = ir.blocks[0];
        const u32 v0 = ir.AddValue(Ir::Type::B32, false, Ir::ValueKind::Entry, VectorVar(0));
        const u32 c0 = ir.AddInst(b0, Ir::Op::Const, Ir::Type::B32, true, {}, 0u);
        const u32 c1 = ir.AddInst(b0, Ir::Op::Const, Ir::Type::B32, true, {}, 1u);
        const u32 cmp_br = ir.AddInst(b0, Ir::Op::ICmp, Ir::Type::U1, false, {v0, c0}, u32(Ir::IntCond::Ne));
        const u32 bal_br = ir.AddInst(b0, Ir::Op::Ballot, Ir::Type::B64, true, {cmp_br});
        ir.Value(bal_br).var = kWave32Model.carry_var;
        b0.branch_cond = bal_br;

        const u32 cmp_loc = ir.AddInst(b0, Ir::Op::ICmp, Ir::Type::U1, false, {v0, c1}, u32(Ir::IntCond::Eq));
        const u32 bal_loc = ir.AddInst(b0, Ir::Op::Ballot, Ir::Type::B64, true, {cmp_loc});
        ir.Value(bal_loc).var = kWave32Model.carry_var;
        const u32 sel = ir.AddInst(b0, Ir::Op::LaneSelect, Ir::Type::B32, false, {bal_loc, c1, c0});
        const u32 dup1 = ir.AddInst(b0, Ir::Op::IAdd, Ir::Type::B32, false, {sel, v0});
        const u32 dup2 = ir.AddInst(b0, Ir::Op::IAdd, Ir::Type::B32, false, {v0, sel});
        const u32 pair = ir.AddInst(b0, Ir::Op::Make64, Ir::Type::B64, false, {dup2, c0});
        const u32 lo = ir.AddInst(b0, Ir::Op::Lo32, Ir::Type::B32, false, {pair});
        (void)ir.AddInst(b0, Ir::Op::IMul, Ir::Type::B32, false, {dup1, c1});

        Ir::Block& b2 = ir.blocks.back();
        const u32 out_f = ir.AddInst(b2, Ir::Op::Bitcast, Ir::Type::F32, false, {lo});
        Ir::MemInfo ex{};
        ex.kind = Ir::MemKind::Export;
        ex.space = Ir::MemSpace::Export;
        ex.exp_target = 0;
        ex.exp_en = 0x1u;
        ex.words = 1u;
        ex.data_words = 1u;
        ex.data_arg = 0u;
        const u32 ex_idx = u32(ir.mem.size());
        ir.mem.push_back(ex);
        ir.AddVoid(b2, Ir::Op::Export, {out_f}, ex_idx);

        const Ir::UseIndex u_before = Ir::BuildUses(ir);
        Expect(u_before.Count(bal_br) == 1u && u_before.UsesOf(bal_br)[0].kind == Ir::UseKind::Branch,
               "BuildUses records UseKind::Branch for block.branch_cond");

        Ir::OptimizeProgram(ir);
        Ir::EliminateLocalBallots(ir);
        Ir::OptimizeProgram(ir);

        u32 live_ballots = 0u, live_iadds = 0u, live_make64 = 0u;
        for (const Ir::Block& b : ir.blocks) {
            for (const Ir::Inst& ins : b.insts) {
                if (ins.op == Ir::Op::Ballot) ++live_ballots;
                if (ins.op == Ir::Op::IAdd) ++live_iadds;
                if (ins.op == Ir::Op::Make64) ++live_make64;
            }
        }
        Expect(live_ballots == 1u, "Local Ballot eliminated alongside active VCC branch Ballot");
        Expect(live_iadds == 1u, "Commutative IAdd CSE folds duplicate IAdd");
        Expect(live_make64 == 0u, "Lo32(Make64(x, y)) -> x + DCE removes Make64");
    }

    // 2. BB_V2_CFG_STRUCT_OPT: 2-guard rotated loop header chain structures without state_machine_!
    {
        // PC 0 (header): if (c1) goto body(12) else guard1(4)
        // PC 4 (guard1): if (c2) goto exit(16) else guard2(8)
        // PC 8 (guard2): if (c3) goto exit(16) else body(12)
        // PC 12 (body):  goto header(0)
        // PC 16 (exit):  end
        const std::vector<Cfg::FlowInst> flow{
            MakeCondBranch(Cfg::BranchCond::CondNonZero, 12), // 0
            MakeCondBranch(Cfg::BranchCond::CondNonZero, 16), // 4
            MakeCondBranch(Cfg::BranchCond::CondNonZero, 16), // 8
            MakeBranch(0),                                    // 12
            MakeEnd(),                                        // 16
        };
        Cfg::Program cfg;
        Expect(Cfg::Build(flow, cfg, nullptr), "Phase3 2-guard loop CFG");
        Cfg::Dominators dom;
        Expect(Cfg::ComputeDominators(cfg, dom, nullptr), "Phase3 2-guard loop Dom");
        Cfg::LoopInfo loops;
        Expect(Cfg::FindLoops(cfg, dom, loops, nullptr), "Phase3 2-guard loop Loops");
        Cfg::Tree tree_opt, tree_old;
        Expect(Cfg::Structure(cfg, dom, loops, tree_opt, nullptr), "Phase3 2-guard loop Structure opt");
        Expect(!tree_opt.fallback, "BB_V2_CFG_STRUCT_OPT structures 2-guard rotated loop without fallback");
        Cfg::Coverage cov;
        std::string verr;
        Expect(Cfg::VerifyTree(cfg, tree_opt, cov, &verr), "VerifyTree 2-guard loop: " + verr);
        {
            ScopedEnv rb{"BB_V2_CFG_STRUCT_OPT", "0"};
            Expect(Cfg::Structure(cfg, dom, loops, tree_old, nullptr), "Phase3 2-guard loop Structure old");
            Expect(tree_old.fallback, "BB_V2_CFG_STRUCT_OPT=0 falls back to state machine on 2-guard loop");
        }
    }

    // 3. BB_V2_SMART_INTERP: mixed attribute 0 (force_hw_interp) + attribute 1 (manual MOV).
    {
        const std::vector<Cfg::FlowInst> flow{MakeNormal(0), MakeEnd()};
        Cfg::Program cfg;
        Expect(Cfg::Build(flow, cfg, nullptr), "Phase3 SmartInterp CFG");
        Cfg::Dominators dom;
        Expect(Cfg::ComputeDominators(cfg, dom, nullptr), "Phase3 SmartInterp Dom");
        Cfg::LoopInfo loops;
        Expect(Cfg::FindLoops(cfg, dom, loops, nullptr), "Phase3 SmartInterp Loops");
        Cfg::Tree tree;
        Expect(Cfg::Structure(cfg, dom, loops, tree, nullptr), "Phase3 SmartInterp Structure");

        Ir::Program ir{&kWave32Model};
        ir.block_of_cfg.assign(cfg.blocks.size(), 0);
        Ir::Block blk;
        blk.cfg_block = 0;
        blk.order = 0;
        const u32 bary_i = ir.AddInst(blk, Ir::Op::Const, Ir::Type::F32, false, {}, 0x3E800000u);
        const u32 bary_j = ir.AddInst(blk, Ir::Op::Const, Ir::Type::F32, false, {}, 0x3E800000u);
        const u32 zero = ir.AddInst(blk, Ir::Op::Const, Ir::Type::B32, false, {}, 0u);

        Ir::MemInfo p1{};
        p1.kind = Ir::MemKind::Interp;
        p1.group = 0u;
        p1.words = 1u;
        p1.attr = 0u;
        p1.chan = 0u;
        p1.interp_mode = 0u;
        const u32 p1_idx = u32(ir.mem.size());
        ir.mem.push_back(p1);
        const u32 r_p1 = ir.AddInst(blk, Ir::Op::Interp, Ir::Type::B32, false, {bary_i, zero}, p1_idx);

        Ir::MemInfo p2 = p1;
        p2.group = 1u;
        p2.interp_mode = 1u;
        const u32 p2_idx = u32(ir.mem.size());
        ir.mem.push_back(p2);
        const u32 r_p2 = ir.AddInst(blk, Ir::Op::Interp, Ir::Type::B32, false, {bary_j, r_p1}, p2_idx);

        Ir::MemInfo mov{};
        mov.kind = Ir::MemKind::Interp;
        mov.group = 2u;
        mov.words = 1u;
        mov.attr = 1u;
        mov.chan = 0u;
        mov.interp_mode = 2u;
        mov.interp_source = 2u;
        const u32 mov_idx = u32(ir.mem.size());
        ir.mem.push_back(mov);
        const u32 r_mov = ir.AddInst(blk, Ir::Op::Interp, Ir::Type::B32, false, {}, mov_idx);

        const u32 f0 = ir.AddInst(blk, Ir::Op::Bitcast, Ir::Type::F32, false, {r_p2});
        const u32 f1 = ir.AddInst(blk, Ir::Op::Bitcast, Ir::Type::F32, false, {r_mov});
        const u32 sum = ir.AddInst(blk, Ir::Op::FAdd, Ir::Type::F32, false, {f0, f1});
        Ir::MemInfo ex{};
        ex.kind = Ir::MemKind::Export;
        ex.space = Ir::MemSpace::Export;
        ex.group = 3u;
        ex.exp_target = 0;
        ex.exp_en = 0x1u;
        ex.words = 1u;
        ex.data_words = 1u;
        ex.data_arg = 0u;
        const u32 ex_idx = u32(ir.mem.size());
        ir.mem.push_back(ex);
        ir.AddVoid(blk, Ir::Op::Export, {sum}, ex_idx);
        ir.blocks.push_back(std::move(blk));

        Core::StageInterfaceDesc fstage{};
        fstage.stage = Core::ShaderStage::Fragment;
        fstage.subgroup_size = 64;
        fstage.manual_interpolation = true;
        fstage.barycentrics = Core::BarycentricExt::Khr;
        Core::StageInputAttr a0{};
        a0.location = 0u;
        a0.interp_mode = Core::InterpMode::Smooth;
        a0.force_hw_interp = true;
        Core::StageInputAttr a1{};
        a1.location = 1u;
        a1.interp_mode = Core::InterpMode::Smooth;
        a1.force_hw_interp = false;
        fstage.inputs = {a0, a1};

        Core::BackendOptions opts{};
        opts.subgroup_size = 64;
        const std::vector<u32> slots(4, Core::NoResourceSlot);

        const auto smart = backend.Emit(ir, cfg, dom, tree, {}, slots, slots, fstage, opts);
        Expect(smart.ok, "Phase3 smart hybrid interp emits: " + smart.reason);
        ValidateSpirv(smart.binary, "Phase3_SmartInterp_Hybrid");
        {
            ScopedEnv rb{"BB_V2_SMART_INTERP", "0"};
            const auto all_man = backend.Emit(ir, cfg, dom, tree, {}, slots, slots, fstage, opts);
            Expect(all_man.ok, "Phase3 full manual interp emits");
            ValidateSpirv(all_man.binary, "Phase3_SmartInterp_Rollback");
            Expect(CountSpvOpcode(smart.binary, u32(spv::Op::OpFSub)) + 2u ==
                       CountSpvOpcode(all_man.binary, u32(spv::Op::OpFSub)),
                   "BB_V2_SMART_INTERP eliminates PerVertex FSub/FMA on force_hw_interp attr 0 while keeping PerVertexKHR on attr 1");
        }
    }
}
void TestVertexDynamicResourceCustomEmitterHooks() {
    struct VertexDynamicEmitter final : Core::ISpirvCustomMemoryEmitter {
        u32 word_loads = 0;
        u32 sampler_loads = 0;
        Sirit::Id sampler_var{};

        bool CheckPreconditions(Spirv::Builder&) override {
            return true;
        }

        bool TryLoadWord(Spirv::Builder& builder, const Ir::Inst&, const Ir::MemInfo&, u32 slot,
                         Sirit::Id byte_address, Sirit::Id& out_id) override {
            if (slot != Core::NoResourceSlot) {
                return false;
            }
            ++word_loads;
            out_id = byte_address;
            (void)builder;
            return true;
        }

        bool TryLoadSampler(Spirv::Builder& builder, const Ir::Inst&, const Ir::MemInfo&, u32 slot,
                            Sirit::Id& out_id) override {
            if (slot != Core::NoResourceSlot) {
                return false;
            }
            ++sampler_loads;
            auto& mod = builder.Module();
            const Sirit::Id st = mod.TypeSampler();
            if (sampler_var.value == 0) {
                const Sirit::Id ptr = mod.TypePointer(spv::StorageClass::UniformConstant, st);
                sampler_var = mod.AddGlobalVariable(ptr, spv::StorageClass::UniformConstant);
                mod.Decorate(sampler_var, spv::Decoration::DescriptorSet, 0u);
                mod.Decorate(sampler_var, spv::Decoration::Binding, 16020u);
            }
            out_id = mod.OpLoad(st, sampler_var);
            return true;
        }
    };

    const std::vector<Cfg::FlowInst> flow{MakeNormal(0), MakeEnd()};
    Cfg::Program cfg;
    Expect(Cfg::Build(flow, cfg, nullptr), "VS dynamic hooks CFG");
    Cfg::Dominators dom;
    Expect(Cfg::ComputeDominators(cfg, dom, nullptr), "VS dynamic hooks Dom");
    Cfg::LoopInfo loops;
    Expect(Cfg::FindLoops(cfg, dom, loops, nullptr), "VS dynamic hooks Loops");
    Cfg::Tree tree;
    Expect(Cfg::Structure(cfg, dom, loops, tree, nullptr), "VS dynamic hooks Structure");

    Ir::Program ir{&kWave32Model};
    ir.block_of_cfg.assign(cfg.blocks.size(), 0);
    Ir::Block blk;
    blk.cfg_block = 0;
    blk.order = 0;

    // Multi-word dynamic BufferLoad (NoResourceSlot) + ImageSample with NoResourceSlot sampler in VS.
    const u32 c0 = ir.AddInst(blk, Ir::Op::Const, Ir::Type::B32, false, {}, 0u);

    Ir::MemInfo bl0{};
    bl0.kind = Ir::MemKind::BufferLoad;
    bl0.space = Ir::MemSpace::Global;
    bl0.group = 1u;
    bl0.word = 0u;
    bl0.size = 4u;
    bl0.words = 2u;
    bl0.flags = Ir::MemOffen;
    bl0.address_arg = 0u;
    bl0.address_words = 1u;
    const u32 bl0_idx = u32(ir.mem.size());
    ir.mem.push_back(bl0);
    Ir::MemInfo bl1 = bl0;
    bl1.word = 1u;
    const u32 bl1_idx = u32(ir.mem.size());
    ir.mem.push_back(bl1);
    const u32 bl_r0 = ir.AddInst(blk, Ir::Op::BufferLoad, Ir::Type::B32, false, {c0}, bl0_idx);
    const u32 bl_r1 = ir.AddInst(blk, Ir::Op::BufferLoad, Ir::Type::B32, false, {c0}, bl1_idx);

    const u32 uv_x = ir.AddInst(blk, Ir::Op::Bitcast, Ir::Type::F32, false, {bl_r0});
    const u32 uv_y = ir.AddInst(blk, Ir::Op::Bitcast, Ir::Type::F32, false, {bl_r1});
    const u32 lod0 = ir.AddInst(blk, Ir::Op::Const, Ir::Type::F32, false, {}, 0u);

    std::array<u32, 4> s_r{};
    for (u32 w = 0; w < 4u; ++w) {
        Ir::MemInfo smp{};
        smp.kind = Ir::MemKind::ImageSample;
        smp.space = Ir::MemSpace::Image;
        smp.group = 2u;
        smp.word = u8(w);
        smp.dmask = 0xFu;
        smp.words = 4u;
        smp.image_mods = Ir::ImageModBit(Ir::ImageModLod);
        smp.address_arg = 0u;
        smp.address_words = 3u;
        smp.sampler_arg = 3u;
        const u32 smp_idx = u32(ir.mem.size());
        ir.mem.push_back(smp);
        s_r[w] = ir.AddInst(blk, Ir::Op::ImageSample, Ir::Type::B32, false,
                            {uv_x, uv_y, lod0, c0, c0, c0, c0}, smp_idx);
    }

    Ir::MemInfo pos{};
    pos.kind = Ir::MemKind::Export;
    pos.space = Ir::MemSpace::Export;
    pos.group = 3u;
    pos.exp_target = 12u;
    pos.exp_en = 0xFu;
    pos.words = 4u;
    pos.data_words = 4u;
    pos.data_arg = 0u;
    const u32 pos_idx = u32(ir.mem.size());
    ir.mem.push_back(pos);
    ir.AddVoid(blk, Ir::Op::Export, {s_r[0], s_r[1], s_r[2], s_r[3]}, pos_idx);
    ir.blocks.push_back(std::move(blk));

    Core::ResourceBindingDesc img_res{};
    img_res.slot = 0u;
    img_res.kind = Core::ResourceKind::Image;
    img_res.usage_mask = Core::UsageSample;
    img_res.binding = 512u;
    img_res.descriptor_set = 0u;
    img_res.dim = Core::ImageDim::Dim2D;
    img_res.sample_class = Core::SampleClass::Float;

    Core::StageInterfaceDesc vstage{};
    vstage.stage = Core::ShaderStage::Vertex;
    vstage.subgroup_size = 64u;
    vstage.export_pos0_target = 12u;
    vstage.export_first_param_target = 32u;

    const std::vector<Core::ResourceBindingDesc> resources{img_res};
    const std::vector<u32> node_slots{Core::NoResourceSlot, Core::NoResourceSlot,
                                      0u, 0u, 0u, 0u, Core::NoResourceSlot};
    const std::vector<u32> node_sampler_slots(7, Core::NoResourceSlot);

    Spirv::SpirvBackend backend;
    VertexDynamicEmitter emitter;
    Core::BackendOptions opts{};
    opts.subgroup_size = 64u;
    opts.custom_memory_emitter = &emitter;

    {
        ScopedEnv access_words{"BB_V2_ACCESS_WORDS", "1"};
        const auto res = backend.Emit(ir, cfg, dom, tree, resources, node_slots,
                                      node_sampler_slots, vstage, opts);
        Expect(res.ok, "VS dynamic buffer + dynamic sampler emits via custom emitter: " +
                           res.reason + " " + res.detail);
        Expect(emitter.word_loads == 2u,
               "multi-dword dynamic VS BufferLoad delegates both words to TryLoadWord");
        Expect(emitter.sampler_loads == 1u,
               "NoResourceSlot VS ImageSample delegates sampler to TryLoadSampler");
        ValidateSpirv(res.binary, "VS_DynamicSamplerAndLoad_CustomEmitter");
    }

    {
        ScopedEnv off{"BB_V2_DYNAMIC_SAMPLER", "0"};
        const auto res = backend.Emit(ir, cfg, dom, tree, resources, node_slots,
                                      node_sampler_slots, vstage, opts);
        Expect(!res.ok && res.reason == "dynamic_resource",
               "BB_V2_DYNAMIC_SAMPLER=0 refuses NoResourceSlot sampler in core CheckSupported");
    }
}

} // namespace

int main() {
    TestRegisterModelContract();
    TestNeutralCfgAndSsaPipeline();
    TestNeutralSpirvEmissionAndValidation();
    TestSyntheticNonGcnFrontendWithCompileAbi();
    TestShaderCAbiTypesFlagsAndMinimalExample();
    TestPhase1SpirvQualityOptimizations();
    TestPhase2SpirvQualityOptimizations();
    TestPhase3SpirvQualityOptimizations();
    TestVertexDynamicResourceCustomEmitterHooks();
    if (failures != 0) {
        std::printf("shader-core-neutral-test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("shader-core-neutral-test: PASS\n");
    return 0;
}
