// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Unit tests for Wave 8 Task 8-2 in the `bine` translation layer (`gpu/shader/v2/`):
// 1. `SinkAddressConstructs` (`BB_V2_SINK_BDA_ADDR`, default = 0): sinks `Make64` + `IAdd`
//    (+ `Lo32`/`Hi32`) across `ImageSample`/`Barrier` to `Load`, never sinks into loops, and
//    preserves register overwrite order.
// 2. Scoped `EliminateLocalBallots` (`BB_V2_SCOPED_LOCAL_BALLOT`, default = 0): folds local
//    `Ballot` in block A when an unrelated block B uses `BranchCond::Vccz`, while keeping
//    `Ballot` when `vcc`/`exec` is genuinely `live_out` to `BranchCond::Vccz`/`Execz`.
// 3. Function-level `SubgroupLocalInvocationId` (`lane_load_`) caching in `entry_label_` across
//    multiple `AddLabel` blocks on wave32 and wave64.
// 4. Reciprocal `OpFMul` conversions (`Sint8ToSnormNz`, `Sint16ToSnormNz`, `Uint32ToUnorm`) with
//    exhaustive <= 0.5 ULP check across all 256 int8 and 65536 int16 values, plus GLSL.std.450
//    `PackHalf2x16` / `UnpackHalf2x16` lowering.

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <spirv/unified1/GLSL.std.450.h>

#include "shader/core/resource_binding_desc.h"
#include "shader/core/shader_interfaces.h"
#include "shader/core/stage_interface_desc.h"
#include "shader/v2/cfg/cfg.h"
#include "shader/v2/cfg/dominators.h"
#include "shader/v2/cfg/flow_inst.h"
#include "shader/v2/cfg/loops.h"
#include "shader/v2/cfg/structure.h"
#include "shader/v2/ir/local_predicate.h"
#include "shader/v2/ir/opt.h"
#include "shader/v2/ir/program.h"
#include "shader/v2/ir/register_model.h"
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

struct ScopedEnv {
    std::string name;
    std::string old_value;
    bool had_old = false;

    ScopedEnv(const char* var_name, const char* value) : name{var_name} {
        if (const char* prev = std::getenv(var_name)) {
            had_old = true;
            old_value = prev;
        }
        if (value != nullptr) {
            ::setenv(var_name, value, 1);
        } else {
            ::unsetenv(var_name);
        }
    }

    ~ScopedEnv() {
        if (had_old) {
            ::setenv(name.c_str(), old_value.c_str(), 1);
        } else {
            ::unsetenv(name.c_str());
        }
    }
};

constexpr Ir::RegisterModel kWave64Model = [] {
    Ir::RegisterModel m{};
    m.native_wave_size = 64;
    m.bank_count = 5;
    m.banks[0] = Ir::RegBankDesc{
        .id = 0,
        .name_prefix = "s",
        .count = 32,
        .base_var = 0,
        .value_type = Ir::Type::B32,
        .is_uniform = true,
    };
    m.banks[1] = Ir::RegBankDesc{
        .id = 1,
        .name_prefix = "v",
        .count = 64,
        .base_var = 32,
        .value_type = Ir::Type::B32,
        .is_uniform = false,
    };
    m.banks[2] = Ir::RegBankDesc{
        .id = 2,
        .name_prefix = "exec",
        .count = 1,
        .base_var = 96,
        .value_type = Ir::Type::B64,
        .is_uniform = true,
    };
    m.banks[3] = Ir::RegBankDesc{
        .id = 3,
        .name_prefix = "scc",
        .count = 1,
        .base_var = 97,
        .value_type = Ir::Type::U1,
        .is_uniform = true,
    };
    m.banks[4] = Ir::RegBankDesc{
        .id = 4,
        .name_prefix = "vcc",
        .count = 1,
        .base_var = 98,
        .value_type = Ir::Type::B64,
        .is_uniform = true,
    };
    m.exec_var = 96;
    m.cond_var = 97;
    m.carry_var = 98;
    m.aux_var = Ir::kInvalidVar;
    m.total_vars = 99;
    return m;
}();

constexpr u16 ScalarVar(u16 idx) {
    return u16(kWave64Model.banks[0].base_var + idx);
}

constexpr u16 VectorVar(u16 idx) {
    return u16(kWave64Model.banks[1].base_var + idx);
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

Cfg::FlowInst MakeEnd() {
    Cfg::FlowInst inst{};
    inst.length = 4;
    inst.kind = Cfg::FlowKind::EndProgram;
    return inst;
}

struct BuiltCfg {
    Cfg::Program cfg;
    Cfg::Dominators dom;
    Cfg::LoopInfo loops;
    Cfg::Tree tree;
};

BuiltCfg BuildStructuredCfg(const std::vector<Cfg::FlowInst>& flow, std::string_view label) {
    BuiltCfg out;
    Cfg::BuildError cfg_err;
    Expect(Cfg::Build(flow, out.cfg, &cfg_err),
           std::string(label) + " Cfg::Build: " + cfg_err.message);
    Cfg::DomError dom_err;
    Expect(Cfg::ComputeDominators(out.cfg, out.dom, &dom_err),
           std::string(label) + " ComputeDominators: " + dom_err.message);
    Cfg::LoopError loop_err;
    Expect(Cfg::FindLoops(out.cfg, out.dom, out.loops, &loop_err),
           std::string(label) + " FindLoops: " + loop_err.message);
    Cfg::StructureError struct_err;
    Expect(Cfg::Structure(out.cfg, out.dom, out.loops, out.tree, &struct_err),
           std::string(label) + " Structure: " + struct_err.message);
    return out;
}

void ValidateSpirv(std::span<const u32> words, std::string_view label) {
    Expect(words.size() >= 5u && words[0] == 0x07230203u,
           std::string(label) + ": valid SPIR-V magic");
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
    Expect(valid, std::string(label) + ": spirv-val failed: " + msg);
#endif
}

u32 CountSpvOpcode(std::span<const u32> words, u32 target_op) {
    u32 count = 0;
    size_t idx = 5u;
    while (idx < words.size()) {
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

u32 CountGlslExtInst(std::span<const u32> words, u32 ext_opcode) {
    u32 count = 0;
    size_t idx = 5u;
    while (idx < words.size()) {
        const u32 wc = words[idx] >> 16u;
        const u32 op = words[idx] & 0xFFFFu;
        if (wc == 0u || idx + wc > words.size()) {
            break;
        }
        // OpExtInst = 12: [wc|12, result_type, result_id, set_id, instruction, ...operands]
        if (op == 12u && wc >= 5u && words[idx + 4u] == ext_opcode) {
            ++count;
        }
        idx += wc;
    }
    return count;
}

u32 FindInstIndex(const Ir::Block& block, Ir::Op op) {
    for (u32 i = 0; i < block.insts.size(); ++i) {
        if (block.insts[i].op == op) {
            return i;
        }
    }
    return ~u32{0};
}

void VerifyValueIndices(const Ir::Program& ir, std::string_view label) {
    for (u32 b = 0; b < ir.blocks.size(); ++b) {
        const Ir::Block& blk = ir.blocks[b];
        for (u32 i = 0; i < blk.insts.size(); ++i) {
            const Ir::Inst& inst = blk.insts[i];
            if (inst.op == Ir::Op::Nop || inst.result == Ir::NoValue) {
                continue;
            }
            const Ir::ValueInfo& info = ir.Value(inst.result);
            Expect(info.kind == Ir::ValueKind::Inst && info.block == b && info.index == i,
                   std::string(label) + ": exact ValueInfo block/index mapping");
        }
    }
}

void AppendExport(Ir::Program& ir, Ir::Block& blk, u32 f32_val) {
    Ir::MemInfo ex{};
    ex.kind = Ir::MemKind::Export;
    ex.space = Ir::MemSpace::Export;
    ex.group = u32(ir.mem.size());
    ex.exp_target = 0;
    ex.exp_en = 0x1u;
    ex.words = 1u;
    ex.data_words = 1u;
    ex.data_arg = 0u;
    const u32 ex_idx = u32(ir.mem.size());
    ir.mem.push_back(ex);
    ir.AddVoid(blk, Ir::Op::Export, {f32_val}, ex_idx);
}

// -----------------------------------------------------------------------------------------------
// 1. SinkAddressConstructs (`BB_V2_SINK_BDA_ADDR`)
// -----------------------------------------------------------------------------------------------
void TestSinkAddressConstructs() {
    // 1A. Intra-block: Make64 + constant IAdd sinks across ImageSample right to Load,
    //     while default BB_V2_SINK_BDA_ADDR=0 leaves the original order untouched.
    {
        const auto built = BuildStructuredCfg({MakeNormal(0), MakeEnd()}, "SinkIntra");
        auto make_program = [&]() {
            Ir::Program ir{&kWave64Model};
            ir.block_of_cfg.assign(built.cfg.blocks.size(), Ir::NoBlock);
            Ir::Block blk;
            blk.cfg_block = 0;
            blk.order = 0;
            ir.block_of_cfg[0] = 0;

            const u32 s_lo = ir.AddValue(Ir::Type::B32, true, Ir::ValueKind::Entry, ScalarVar(0));
            const u32 s_hi = ir.AddValue(Ir::Type::B32, true, Ir::ValueKind::Entry, ScalarVar(1));
            const u32 off_lo = ir.AddInst(blk, Ir::Op::Const, Ir::Type::B32, true, {}, 64u);
            const u32 off_hi = ir.AddInst(blk, Ir::Op::Const, Ir::Type::B32, true, {}, 0u);
            const u32 off64 =
                ir.AddInst(blk, Ir::Op::Make64, Ir::Type::B64, true, {off_lo, off_hi});
            const u32 base64 = ir.AddInst(blk, Ir::Op::Make64, Ir::Type::B64, true, {s_lo, s_hi});
            const u32 addr64 =
                ir.AddInst(blk, Ir::Op::IAdd, Ir::Type::B64, true, {base64, off64});

            const u32 uv = ir.AddInst(blk, Ir::Op::Const, Ir::Type::F32, false, {}, 0x3F000000u);
            Ir::MemInfo img_m{};
            img_m.kind = Ir::MemKind::ImageSample;
            img_m.space = Ir::MemSpace::Image;
            img_m.words = 1u;
            img_m.dmask = 0x1u;
            img_m.address_arg = 0u;
            img_m.address_words = 2u;
            const u32 img_idx = u32(ir.mem.size());
            ir.mem.push_back(img_m);
            const u32 tex =
                ir.AddInst(blk, Ir::Op::ImageSample, Ir::Type::B32, false, {uv, uv}, img_idx);

            Ir::MemInfo ld_m{};
            ld_m.kind = Ir::MemKind::BufferLoad;
            ld_m.space = Ir::MemSpace::Global;
            ld_m.size = 4u;
            ld_m.words = 1u;
            ld_m.flags = Ir::MemAddr64;
            ld_m.address_arg = 0u;
            ld_m.address_words = 2u;
            ld_m.group = 1u;
            const u32 ld_idx = u32(ir.mem.size());
            ir.mem.push_back(ld_m);
            const u32 loaded =
                ir.AddInst(blk, Ir::Op::BufferLoad, Ir::Type::B32, false, {addr64}, ld_idx);

            const u32 tex_f = ir.AddInst(blk, Ir::Op::Bitcast, Ir::Type::F32, false, {tex});
            const u32 ld_f = ir.AddInst(blk, Ir::Op::Bitcast, Ir::Type::F32, false, {loaded});
            const u32 sum = ir.AddInst(blk, Ir::Op::FAdd, Ir::Type::F32, false, {tex_f, ld_f});
            AppendExport(ir, blk, sum);
            ir.blocks.push_back(std::move(blk));
            return ir;
        };

        // Default = 0: Make64 and IAdd stay before ImageSample.
        {
            ScopedEnv unset_env{"BB_V2_SINK_BDA_ADDR", nullptr};
            Ir::Program ir_def = make_program();
            Ir::OptimizeProgram(ir_def);
            const Ir::Block& blk = ir_def.blocks[0];
            const u32 i_add = FindInstIndex(blk, Ir::Op::IAdd);
            const u32 i_smp = FindInstIndex(blk, Ir::Op::ImageSample);
            Expect(i_add < i_smp, "BB_V2_SINK_BDA_ADDR=0 (default) keeps IAdd before ImageSample");
        }

        // Enabled = 1: Make64 + IAdd sink across ImageSample directly before BufferLoad.
        {
            ScopedEnv enable_env{"BB_V2_SINK_BDA_ADDR", "1"};
            Ir::Program ir_opt = make_program();
            Ir::OptimizeProgram(ir_opt);
            VerifyValueIndices(ir_opt, "SinkIntra_Enabled");
            const Ir::Block& blk = ir_opt.blocks[0];
            const u32 i_smp = FindInstIndex(blk, Ir::Op::ImageSample);
            const u32 i_add = FindInstIndex(blk, Ir::Op::IAdd);
            const u32 i_ld = FindInstIndex(blk, Ir::Op::BufferLoad);
            u32 i_runtime_mk64 = ~u32{0};
            for (u32 k = 0; k < blk.insts.size(); ++k) {
                if (blk.insts[k].op == Ir::Op::Make64) {
                    const auto a = ir_opt.Args(blk.insts[k]);
                    if (a.size() == 2 && ir_opt.Value(a[0]).kind == Ir::ValueKind::Entry) {
                        i_runtime_mk64 = k;
                    }
                }
            }
            Expect(i_smp < i_runtime_mk64 && i_runtime_mk64 < i_add && i_add + 1u == i_ld,
                   "SinkAddressConstructs sinks Make64 + IAdd across ImageSample directly to Load");

            // Emit SPIR-V (both wave64 and wave32) and validate SSA dominance.
            Core::ResourceBindingDesc img_r{};
            img_r.slot = 0u;
            img_r.kind = Core::ResourceKind::Image;
            img_r.dim = Core::ImageDim::Dim2D;
            img_r.sample_class = Core::SampleClass::Float;
            img_r.usage_mask = Core::UsageSample;
            img_r.binding = 0u;
            Core::ResourceBindingDesc smp_r{};
            smp_r.slot = 1u;
            smp_r.kind = Core::ResourceKind::Sampler;
            smp_r.usage_mask = Core::UsageSample;
            smp_r.binding = 1u;
            Core::ResourceBindingDesc buf_r{};
            buf_r.slot = 2u;
            buf_r.kind = Core::ResourceKind::Buffer;
            buf_r.usage_mask = Core::UsageLoad;
            buf_r.binding = 2u;

            const std::vector<Core::ResourceBindingDesc> resources{img_r, smp_r, buf_r};
            const std::vector<u32> slots{0u, 2u, Core::NoResourceSlot};
            const std::vector<u32> samplers{1u, Core::NoResourceSlot, Core::NoResourceSlot};
            Core::StageInterfaceDesc fstage{};
            fstage.stage = Core::ShaderStage::Fragment;
            fstage.user_data_reg_count = 4;
            fstage.user_data_mask = 0x3u;

            Spirv::SpirvBackend backend;
            for (const u32 wave : {64u, 32u}) {
                fstage.subgroup_size = wave;
                Core::BackendOptions opts{};
                opts.subgroup_size = wave;
                opts.buffer_offsets = false;
                const auto res = backend.Emit(ir_opt, built.cfg, built.dom, built.tree, resources,
                                              slots, samplers, fstage, opts);
                Expect(res.ok, "SinkIntra SPIR-V emits: " + res.reason + " " + res.detail);
                if (res.ok) {
                    ValidateSpirv(res.binary,
                                  wave == 64u ? "SinkIntra_Wave64" : "SinkIntra_Wave32");
                }
            }
        }
    }

    // 1B. Loop boundary guard: Make64 + IAdd in preheader MUST NOT sink into a loop body.
    {
        // PC 0 (preheader) -> PC 4 (loop header/body: cbranch CondNonZero -> 12, back -> 4) -> PC 12 (end)
        const std::vector<Cfg::FlowInst> flow{
            MakeNormal(0),                                    // 0: preheader (block 0)
            MakeCondBranch(Cfg::BranchCond::CondNonZero, 12), // 4: loop header (block 1)
            MakeBranch(4),                                    // 8: loop latch (block 2 -> 1)
            MakeEnd(),                                        // 12: exit (block 3)
        };
        const auto built = BuildStructuredCfg(flow, "SinkLoopGuard");
        Ir::Program ir{&kWave64Model};
        ir.block_of_cfg.assign(built.cfg.blocks.size(), Ir::NoBlock);
        for (u32 b = 0; b < built.cfg.blocks.size(); ++b) {
            if (built.cfg.blocks[b].unreachable) {
                continue;
            }
            Ir::Block blk;
            blk.cfg_block = b;
            blk.order = u32(ir.blocks.size());
            blk.cond = built.cfg.blocks[b].cond;
            blk.succ = built.cfg.blocks[b].succ;
            ir.block_of_cfg[b] = blk.order;
            ir.blocks.push_back(std::move(blk));
        }

        Ir::Block& preheader = ir.blocks[0];
        Ir::Block& loop_hdr = ir.blocks[1];
        const u32 s_lo = ir.AddValue(Ir::Type::B32, true, Ir::ValueKind::Entry, ScalarVar(2));
        const u32 s_hi = ir.AddValue(Ir::Type::B32, true, Ir::ValueKind::Entry, ScalarVar(3));
        const u32 c16 = ir.AddInst(preheader, Ir::Op::Const, Ir::Type::B64, true, {}, 16u);
        const u32 base64 =
            ir.AddInst(preheader, Ir::Op::Make64, Ir::Type::B64, true, {s_lo, s_hi});
        const u32 addr64 =
            ir.AddInst(preheader, Ir::Op::IAdd, Ir::Type::B64, true, {base64, c16});

        const u32 cond_u1 = ir.AddInst(loop_hdr, Ir::Op::Const, Ir::Type::U1, true, {}, 1u);
        loop_hdr.branch_cond = cond_u1;
        const u32 uv = ir.AddInst(loop_hdr, Ir::Op::Const, Ir::Type::F32, false, {}, 0x3F000000u);
        Ir::MemInfo img_m{};
        img_m.kind = Ir::MemKind::ImageSample;
        img_m.space = Ir::MemSpace::Image;
        img_m.words = 1u;
        img_m.dmask = 0x1u;
        img_m.address_arg = 0u;
        img_m.address_words = 2u;
        const u32 img_idx = u32(ir.mem.size());
        ir.mem.push_back(img_m);
        (void)ir.AddInst(loop_hdr, Ir::Op::ImageSample, Ir::Type::B32, false, {uv, uv}, img_idx);

        Ir::MemInfo ld_m{};
        ld_m.kind = Ir::MemKind::BufferLoad;
        ld_m.space = Ir::MemSpace::Global;
        ld_m.size = 4u;
        ld_m.words = 1u;
        ld_m.flags = Ir::MemAddr64;
        ld_m.address_arg = 0u;
        ld_m.address_words = 2u;
        ld_m.group = 1u;
        const u32 ld_idx = u32(ir.mem.size());
        ir.mem.push_back(ld_m);
        const u32 ld =
            ir.AddInst(loop_hdr, Ir::Op::BufferLoad, Ir::Type::B32, false, {addr64}, ld_idx);
        const u32 ld_f = ir.AddInst(loop_hdr, Ir::Op::Bitcast, Ir::Type::F32, false, {ld});
        AppendExport(ir, ir.blocks.back(), ld_f);

        ScopedEnv enable_env{"BB_V2_SINK_BDA_ADDR", "1"};
        Ir::OptimizeProgram(ir);
        VerifyValueIndices(ir, "SinkLoopGuard");
        Expect(FindInstIndex(ir.blocks[0], Ir::Op::Make64) != ~u32{0} &&
                   FindInstIndex(ir.blocks[0], Ir::Op::IAdd) != ~u32{0} &&
                   FindInstIndex(ir.blocks[1], Ir::Op::Make64) == ~u32{0} &&
                   FindInstIndex(ir.blocks[1], Ir::Op::IAdd) == ~u32{0},
               "SinkAddressConstructs NEVER sinks Make64/IAdd from preheader into a loop");
    }

    // 1C. Overwrite guard: Make64 + IAdd MUST NOT cross an instruction that overwrites an
    //     operand's architectural register (`var`) or the result's architectural register.
    {
        const auto built = BuildStructuredCfg({MakeNormal(0), MakeEnd()}, "SinkOverwriteGuard");
        Ir::Program ir{&kWave64Model};
        ir.block_of_cfg.assign(built.cfg.blocks.size(), 0);
        Ir::Block blk;
        blk.cfg_block = 0;
        blk.order = 0;

        const u32 lo_v1 = ir.AddInst(blk, Ir::Op::Const, Ir::Type::B32, true, {}, 0x1000u);
        ir.Value(lo_v1).var = ScalarVar(4);
        const u32 hi_v1 = ir.AddInst(blk, Ir::Op::Const, Ir::Type::B32, true, {}, 0x0002u);
        ir.Value(hi_v1).var = ScalarVar(5);
        // Make non-constant via Entry so constant folding does not collapse Make64:
        const u32 dyn_lo = ir.AddValue(Ir::Type::B32, true, Ir::ValueKind::Entry, ScalarVar(4));
        const u32 off64 = ir.AddInst(blk, Ir::Op::Const, Ir::Type::B64, true, {}, 32u);
        const u32 base64 = ir.AddInst(blk, Ir::Op::Make64, Ir::Type::B64, true, {dyn_lo, hi_v1});
        const u32 addr64 = ir.AddInst(blk, Ir::Op::IAdd, Ir::Type::B64, true, {base64, off64});

        const u32 uv = ir.AddInst(blk, Ir::Op::Const, Ir::Type::F32, false, {}, 0x3F000000u);
        Ir::MemInfo img_m{};
        img_m.kind = Ir::MemKind::ImageSample;
        img_m.space = Ir::MemSpace::Image;
        img_m.words = 1u;
        img_m.dmask = 0x1u;
        img_m.address_arg = 0u;
        img_m.address_words = 2u;
        const u32 img_idx = u32(ir.mem.size());
        ir.mem.push_back(img_m);
        const u32 tex =
            ir.AddInst(blk, Ir::Op::ImageSample, Ir::Type::B32, false, {uv, uv}, img_idx);

        // Overwrite ScalarVar(4) before BufferLoad!
        const u32 overwrite_s4 =
            ir.AddInst(blk, Ir::Op::IAdd, Ir::Type::B32, false, {tex, lo_v1});
        ir.Value(overwrite_s4).var = ScalarVar(4);

        Ir::MemInfo ld_m{};
        ld_m.kind = Ir::MemKind::BufferLoad;
        ld_m.space = Ir::MemSpace::Global;
        ld_m.size = 4u;
        ld_m.words = 1u;
        ld_m.flags = Ir::MemAddr64;
        ld_m.address_arg = 0u;
        ld_m.address_words = 2u;
        ld_m.group = 1u;
        const u32 ld_idx = u32(ir.mem.size());
        ir.mem.push_back(ld_m);
        const u32 loaded =
            ir.AddInst(blk, Ir::Op::BufferLoad, Ir::Type::B32, false, {addr64}, ld_idx);

        const u32 sum =
            ir.AddInst(blk, Ir::Op::IAdd, Ir::Type::B32, false, {loaded, overwrite_s4});
        const u32 sum_f = ir.AddInst(blk, Ir::Op::Bitcast, Ir::Type::F32, false, {sum});
        AppendExport(ir, blk, sum_f);
        ir.blocks.push_back(std::move(blk));

        ScopedEnv enable_env{"BB_V2_SINK_BDA_ADDR", "1"};
        Ir::OptimizeProgram(ir);
        VerifyValueIndices(ir, "SinkOverwriteGuard");
        const Ir::Block& out_blk = ir.blocks[0];
        const u32 idx_mk64 = ir.Value(base64).index;
        const u32 idx_addr = ir.Value(addr64).index;
        const u32 idx_ovw = ir.Value(overwrite_s4).index;
        Expect(out_blk.insts[idx_mk64].op == Ir::Op::Make64 && idx_mk64 < idx_ovw &&
                   idx_addr < idx_ovw,
               "SinkAddressConstructs preserves order and refuses to cross register overwrite");
    }
    // 1D. Dominated cross-block sinking + Lo32/Hi32 scalar pair unpack across Barrier (no loop).
    {
        // b0 (entry) -> b1 (dominated block in compute shader with Barrier + ScalarLoad)
        const std::vector<Cfg::FlowInst> flow{
            MakeBranch(4), // 0: b0 -> b1
            MakeEnd(),     // 4: b1
        };
        const auto built = BuildStructuredCfg(flow, "SinkCrossBlockBarrier");
        Ir::Program ir{&kWave64Model};
        ir.block_of_cfg.assign(built.cfg.blocks.size(), Ir::NoBlock);
        for (u32 b = 0; b < built.cfg.blocks.size(); ++b) {
            Ir::Block blk;
            blk.cfg_block = b;
            blk.order = b;
            blk.cond = built.cfg.blocks[b].cond;
            blk.succ = built.cfg.blocks[b].succ;
            ir.block_of_cfg[b] = b;
            ir.blocks.push_back(std::move(blk));
        }

        Ir::Block& b0 = ir.blocks[0];
        Ir::Block& b1 = ir.blocks[1];
        const u32 pair_in = ir.AddValue(Ir::Type::B64, true, Ir::ValueKind::Entry, Ir::NoVar);
        const u32 lo = ir.AddInst(b0, Ir::Op::Lo32, Ir::Type::B32, true, {pair_in});
        const u32 hi = ir.AddInst(b0, Ir::Op::Hi32, Ir::Type::B32, true, {pair_in});
        const u32 c32 = ir.AddInst(b0, Ir::Op::Const, Ir::Type::B32, true, {}, 32u);
        const u32 lo_off = ir.AddInst(b0, Ir::Op::IAdd, Ir::Type::B32, true, {lo, c32});
        const u32 addr64 = ir.AddInst(b0, Ir::Op::Make64, Ir::Type::B64, true, {lo_off, hi});

        ir.AddVoid(b1, Ir::Op::Barrier, {});
        Ir::MemInfo sld{};
        sld.kind = Ir::MemKind::BufferLoad;
        sld.space = Ir::MemSpace::Global;
        sld.size = 4u;
        sld.words = 1u;
        sld.flags = Ir::MemAddr64;
        sld.address_arg = 0u;
        sld.address_words = 2u;
        const u32 sld_idx = u32(ir.mem.size());
        ir.mem.push_back(sld);
        const u32 val = ir.AddInst(b1, Ir::Op::BufferLoad, Ir::Type::B32, false, {addr64}, sld_idx);

        Ir::MemInfo st{};
        st.kind = Ir::MemKind::BufferStore;
        st.space = Ir::MemSpace::Global;
        st.size = 4u;
        st.data_words = 1u;
        st.flags = Ir::MemOffen;
        st.address_arg = 0u;
        st.data_arg = 1u;
        st.group = 1u;
        const u32 st_idx = u32(ir.mem.size());
        ir.mem.push_back(st);
        ir.AddVoid(b1, Ir::Op::BufferStore, {c32, val}, st_idx);

        ScopedEnv enable_env{"BB_V2_SINK_BDA_ADDR", "1"};
        Ir::OptimizeProgram(ir);
        VerifyValueIndices(ir, "SinkCrossBlockBarrier");
        const u32 bar_idx = FindInstIndex(ir.blocks[1], Ir::Op::Barrier);
        const u32 mk_idx = FindInstIndex(ir.blocks[1], Ir::Op::Make64);
        const u32 lo_idx = FindInstIndex(ir.blocks[1], Ir::Op::Lo32);
        const u32 hi_idx = FindInstIndex(ir.blocks[1], Ir::Op::Hi32);
        const u32 ld_idx = FindInstIndex(ir.blocks[1], Ir::Op::BufferLoad);
        Expect(bar_idx < lo_idx && bar_idx < hi_idx && lo_idx < mk_idx && hi_idx < mk_idx &&
                   mk_idx + 1u == ld_idx,
               "SinkAddressConstructs sinks Lo32/Hi32 + IAdd + Make64 into dominated block past Barrier");
    }
}

// -----------------------------------------------------------------------------------------------
// 2. Scoped EliminateLocalBallots (`BB_V2_SCOPED_LOCAL_BALLOT`)
// -----------------------------------------------------------------------------------------------
void TestScopedLocalBallots() {
    // 2A. Unrelated block B has implicit BranchCond::Vccz -> Block A's local Ballot folds to U1
    //     under BB_V2_SCOPED_LOCAL_BALLOT=1 (and stays B64 under default = 0).
    {
        // Diamond CFG:
        // PC 0 (b0): CondNonZero -> PC 12 (b2, Block B) else fallthrough PC 4 (b1, Block A)
        // PC 4 (b1, Block A): local Ballot(vcc) -> LaneSelect, branch -> PC 20 (b4, merge)
        // PC 12 (b2, Block B): Ballot(vcc) -> CondBranch CarryZero (Vccz) -> PC 20 (b4) else PC 16 (b3)
        // PC 16 (b3): normal
        // PC 20 (b4): end
        const std::vector<Cfg::FlowInst> flow{
            MakeCondBranch(Cfg::BranchCond::CondNonZero, 12),  // 0: b0
            MakeNormal(1),                                     // 4: b1 (Block A)
            MakeBranch(20),                                    // 8: b1 -> 20
            MakeCondBranch(Cfg::BranchCond::CarryZero, 20),    // 12: b2 (Block B, Vccz)
            MakeNormal(2),                                     // 16: b3
            MakeEnd(),                                         // 20: b4 (merge/exit)
        };
        const auto built = BuildStructuredCfg(flow, "ScopedBallotUnrelated");

        auto make_ir = [&]() {
            Ir::Program ir{&kWave64Model};
            ir.block_of_cfg.assign(built.cfg.blocks.size(), Ir::NoBlock);
            for (u32 b = 0; b < built.cfg.blocks.size(); ++b) {
                if (built.cfg.blocks[b].unreachable) {
                    continue;
                }
                Ir::Block blk;
                blk.cfg_block = b;
                blk.order = u32(ir.blocks.size());
                blk.cond = built.cfg.blocks[b].cond;
                blk.succ = built.cfg.blocks[b].succ;
                ir.block_of_cfg[b] = blk.order;
                ir.blocks.push_back(std::move(blk));
            }

            auto block_at_pc = [&](u32 pc) -> u32 {
                for (u32 b = 0; b < built.cfg.blocks.size(); ++b) {
                    if (built.cfg.blocks[b].begin_pc == pc) {
                        return ir.block_of_cfg[b];
                    }
                }
                return Ir::NoBlock;
            };
            const u32 ir_b0 = block_at_pc(0);
            const u32 ir_a = block_at_pc(4);
            const u32 ir_b = block_at_pc(12);
            const u32 ir_exit = block_at_pc(20);

            const u32 v0 = ir.AddValue(Ir::Type::B32, false, Ir::ValueKind::Entry, VectorVar(0));
            const u32 c0 = ir.AddInst(ir.blocks[ir_b0], Ir::Op::Const, Ir::Type::B32, true, {}, 0u);
            const u32 c1 = ir.AddInst(ir.blocks[ir_b0], Ir::Op::Const, Ir::Type::B32, true, {}, 1u);
            const u32 scc = ir.AddInst(ir.blocks[ir_b0], Ir::Op::Const, Ir::Type::U1, true, {}, 1u);
            ir.blocks[ir_b0].branch_cond = scc;

            // Block A: local Ballot into vcc consumed strictly by LaneSelect.
            const u32 cmp_a = ir.AddInst(ir.blocks[ir_a], Ir::Op::ICmp, Ir::Type::U1, false,
                                         {v0, c0}, u32(Ir::IntCond::Ne));
            const u32 bal_a =
                ir.AddInst(ir.blocks[ir_a], Ir::Op::Ballot, Ir::Type::B64, true, {cmp_a});
            ir.Value(bal_a).var = kWave64Model.carry_var;
            const u32 sel_a = ir.AddInst(ir.blocks[ir_a], Ir::Op::LaneSelect, Ir::Type::B32, false,
                                         {bal_a, c1, c0});
            const u32 sel_f =
                ir.AddInst(ir.blocks[ir_a], Ir::Op::Bitcast, Ir::Type::F32, false, {sel_a});
            AppendExport(ir, ir.blocks[ir_a], sel_f);

            // Block B: Ballot into vcc consumed by implicit BranchCond::Vccz (branch_cond = NoValue).
            const u32 cmp_b = ir.AddInst(ir.blocks[ir_b], Ir::Op::ICmp, Ir::Type::U1, false,
                                         {v0, c1}, u32(Ir::IntCond::Eq));
            const u32 bal_b =
                ir.AddInst(ir.blocks[ir_b], Ir::Op::Ballot, Ir::Type::B64, true, {cmp_b});
            ir.Value(bal_b).var = kWave64Model.carry_var;
            ir.blocks[ir_b].branch_cond = Ir::NoValue; // Implicit Vccz!

            const u32 zero_f =
                ir.AddInst(ir.blocks[ir_exit], Ir::Op::Const, Ir::Type::F32, true, {}, 0u);
            AppendExport(ir, ir.blocks[ir_exit], zero_f);
            return ir;
        };

        // Default = 0: global has_vcc_branch keeps both Ballots.
        u32 default_spv_ballots = 0;
        {
            ScopedEnv unset_env{"BB_V2_SCOPED_LOCAL_BALLOT", nullptr};
            Ir::Program ir_def = make_ir();
            Ir::EliminateLocalBallots(ir_def);
            u32 ballots = 0;
            for (const Ir::Block& blk : ir_def.blocks) {
                for (const Ir::Inst& ins : blk.insts) {
                    if (ins.op == Ir::Op::Ballot) {
                        ++ballots;
                    }
                }
            }
            Expect(ballots == 2u,
                   "BB_V2_SCOPED_LOCAL_BALLOT=0 (default) retains both Ballots globally");

            Core::StageInterfaceDesc fstage{};
            fstage.stage = Core::ShaderStage::Fragment;
            fstage.subgroup_size = 64;
            Core::BackendOptions opts{};
            opts.subgroup_size = 64;
            const std::vector<u32> slots(2, Core::NoResourceSlot);
            Spirv::SpirvBackend backend;
            const auto res = backend.Emit(ir_def, built.cfg, built.dom, built.tree, {}, slots,
                                          slots, fstage, opts);
            Expect(res.ok, "ScopedBallot default SPIR-V emits");
            ValidateSpirv(res.binary, "ScopedBallot_Default64");
            default_spv_ballots =
                CountSpvOpcode(res.binary, u32(spv::Op::OpGroupNonUniformBallot));
        }

        // Enabled = 1: Block A's local Ballot is folded to U1 Select; Block B's Ballot survives.
        {
            ScopedEnv enable_env{"BB_V2_SCOPED_LOCAL_BALLOT", "1"};
            Ir::Program ir_opt = make_ir();
            Ir::EliminateLocalBallots(ir_opt);
            u32 ballots = 0;
            u32 selects = 0;
            for (const Ir::Block& blk : ir_opt.blocks) {
                for (const Ir::Inst& ins : blk.insts) {
                    if (ins.op == Ir::Op::Ballot) {
                        ++ballots;
                    }
                    if (ins.op == Ir::Op::Select) {
                        ++selects;
                    }
                }
            }
            Expect(ballots == 1u && selects == 1u,
                   "BB_V2_SCOPED_LOCAL_BALLOT=1 folds Block A Ballot to U1 Select while keeping Block B Ballot");

            Spirv::SpirvBackend backend;
            const std::vector<u32> slots(2, Core::NoResourceSlot);
            for (const u32 wave : {64u, 32u}) {
                Core::StageInterfaceDesc fstage{};
                fstage.stage = Core::ShaderStage::Fragment;
                fstage.subgroup_size = wave;
                Core::BackendOptions opts{};
                opts.subgroup_size = wave;
                const auto res = backend.Emit(ir_opt, built.cfg, built.dom, built.tree, {}, slots,
                                              slots, fstage, opts);
                Expect(res.ok, "ScopedBallot enabled SPIR-V emits: " + res.reason);
                if (res.ok) {
                    ValidateSpirv(res.binary,
                                  wave == 64u ? "ScopedBallot_Opt64" : "ScopedBallot_Opt32");
                    if (wave == 64u) {
                        const u32 opt_ballots =
                            CountSpvOpcode(res.binary, u32(spv::Op::OpGroupNonUniformBallot));
                        Expect(opt_ballots + 1u == default_spv_ballots,
                               "SPIR-V OpGroupNonUniformBallot count reduced by 1");
                    }
                }
            }
        }
    }

    // 2B. Live-out preservation: Block A defines `vcc` via Ballot (+ LaneSelect) AND `vcc` flows
    //     live-out into Block B which ends with implicit BranchCond::Vccz -> Ballot MUST survive!
    {
        // PC 0 (b0, Block A): Ballot(vcc) + LaneSelect, unconditional fallthrough to PC 4
        // PC 4 (b1, Block B): no vcc write, implicit CondBranch CarryZero (Vccz) -> PC 12 else PC 8
        // PC 8 (b2): normal
        // PC 12 (b3): end
        const std::vector<Cfg::FlowInst> flow{
            MakeNormal(1),                                  // 0: b0 (writes vcc)
            MakeCondBranch(Cfg::BranchCond::CarryZero, 12), // 4: b1 (reads live-in vcc via Vccz)
            MakeNormal(2),                                  // 8: b2
            MakeEnd(),                                      // 12: b3
        };
        const auto built = BuildStructuredCfg(flow, "ScopedBallotLiveOut");
        Ir::Program ir{&kWave64Model};
        ir.block_of_cfg.assign(built.cfg.blocks.size(), Ir::NoBlock);
        for (u32 b = 0; b < built.cfg.blocks.size(); ++b) {
            if (built.cfg.blocks[b].unreachable) {
                continue;
            }
            Ir::Block blk;
            blk.cfg_block = b;
            blk.order = u32(ir.blocks.size());
            blk.cond = built.cfg.blocks[b].cond;
            blk.succ = built.cfg.blocks[b].succ;
            ir.block_of_cfg[b] = blk.order;
            ir.blocks.push_back(std::move(blk));
        }

        Ir::Block& b0 = ir.blocks[0];
        Ir::Block& b1 = ir.blocks[1];
        const u32 v0 = ir.AddValue(Ir::Type::B32, false, Ir::ValueKind::Entry, VectorVar(0));
        const u32 c0 = ir.AddInst(b0, Ir::Op::Const, Ir::Type::B32, true, {}, 0u);
        const u32 c1 = ir.AddInst(b0, Ir::Op::Const, Ir::Type::B32, true, {}, 1u);

        // First Ballot in b0 is overwritten in the SAME block by bal_live, so bal_overwritten CAN fold!
        const u32 cmp_dead =
            ir.AddInst(b0, Ir::Op::ICmp, Ir::Type::U1, false, {v0, c0}, u32(Ir::IntCond::Eq));
        const u32 bal_overwritten =
            ir.AddInst(b0, Ir::Op::Ballot, Ir::Type::B64, true, {cmp_dead});
        ir.Value(bal_overwritten).var = kWave64Model.carry_var;
        const u32 sel0 =
            ir.AddInst(b0, Ir::Op::LaneSelect, Ir::Type::B32, false, {bal_overwritten, c1, c0});

        // Second Ballot in b0 is live-out into b1's implicit BranchCond::Vccz -> MUST be preserved!
        const u32 cmp_live =
            ir.AddInst(b0, Ir::Op::ICmp, Ir::Type::U1, false, {v0, c1}, u32(Ir::IntCond::Ne));
        const u32 bal_live = ir.AddInst(b0, Ir::Op::Ballot, Ir::Type::B64, true, {cmp_live});
        ir.Value(bal_live).var = kWave64Model.carry_var;
        const u32 sel1 =
            ir.AddInst(b0, Ir::Op::LaneSelect, Ir::Type::B32, false, {bal_live, sel0, c0});

        b1.branch_cond = Ir::NoValue; // Implicit Vccz reading b0's live-out vcc!

        const u32 out_f =
            ir.AddInst(ir.blocks.back(), Ir::Op::Bitcast, Ir::Type::F32, false, {sel1});
        AppendExport(ir, ir.blocks.back(), out_f);

        ScopedEnv enable_env{"BB_V2_SCOPED_LOCAL_BALLOT", "1"};
        Ir::EliminateLocalBallots(ir);

        Expect(b0.insts[ir.Value(bal_overwritten).index].op == Ir::Op::Nop,
               "Overwritten intra-block Ballot is eliminated");
        Expect(b0.insts[ir.Value(bal_live).index].op == Ir::Op::Ballot,
               "Live-out Ballot reaching BranchCond::Vccz is preserved");

        Spirv::SpirvBackend backend;
        const std::vector<u32> slots(1, Core::NoResourceSlot);
        for (const u32 wave : {64u, 32u}) {
            Core::StageInterfaceDesc fstage{};
            fstage.stage = Core::ShaderStage::Fragment;
            fstage.subgroup_size = wave;
            Core::BackendOptions opts{};
            opts.subgroup_size = wave;
            const auto res =
                backend.Emit(ir, built.cfg, built.dom, built.tree, {}, slots, slots, fstage, opts);
            Expect(res.ok, "ScopedBallot live-out SPIR-V emits: " + res.reason);
            if (res.ok) {
                ValidateSpirv(res.binary,
                              wave == 64u ? "ScopedBallot_LiveOut64" : "ScopedBallot_LiveOut32");
            }
        }
    }
    // 2C. Phi merge into implicit BranchCond::Vccz: Phi has 0 explicit SSA uses, yet carries vcc
    //     into BranchCond::Vccz -> incoming Ballots and Phi MUST NOT be folded or Undef'd!
    {
        const std::vector<Cfg::FlowInst> flow{
            MakeCondBranch(Cfg::BranchCond::CondNonZero, 12), // 0: b0 -> b2 else b1
            MakeNormal(1),                                    // 4: b1
            MakeBranch(16),                                   // 8: b1 -> 16
            MakeNormal(2),                                    // 12: b2
            MakeCondBranch(Cfg::BranchCond::CarryZero, 24),   // 16: b3 (merge, implicit Vccz!)
            MakeNormal(3),                                    // 20: b4
            MakeEnd(),                                        // 24: b5
        };
        const auto built = BuildStructuredCfg(flow, "ScopedBallotPhiMerge");
        Ir::Program ir{&kWave64Model};
        ir.block_of_cfg.assign(built.cfg.blocks.size(), Ir::NoBlock);
        for (u32 b = 0; b < built.cfg.blocks.size(); ++b) {
            if (built.cfg.blocks[b].unreachable) {
                continue;
            }
            Ir::Block blk;
            blk.cfg_block = b;
            blk.order = u32(ir.blocks.size());
            blk.cond = built.cfg.blocks[b].cond;
            blk.succ = built.cfg.blocks[b].succ;
            ir.block_of_cfg[b] = blk.order;
            ir.blocks.push_back(std::move(blk));
        }

        const u32 v0 = ir.AddValue(Ir::Type::B32, false, Ir::ValueKind::Entry, VectorVar(0));
        const u32 c0 = ir.AddInst(ir.blocks[0], Ir::Op::Const, Ir::Type::B32, true, {}, 0u);
        const u32 c1 = ir.AddInst(ir.blocks[0], Ir::Op::Const, Ir::Type::B32, true, {}, 1u);
        ir.blocks[0].branch_cond =
            ir.AddInst(ir.blocks[0], Ir::Op::Const, Ir::Type::U1, true, {}, 1u);

        const u32 cmp1 = ir.AddInst(ir.blocks[1], Ir::Op::ICmp, Ir::Type::U1, false, {v0, c0},
                                    u32(Ir::IntCond::Eq));
        const u32 bal1 = ir.AddInst(ir.blocks[1], Ir::Op::Ballot, Ir::Type::B64, true, {cmp1});
        ir.Value(bal1).var = kWave64Model.carry_var;

        const u32 cmp2 = ir.AddInst(ir.blocks[2], Ir::Op::ICmp, Ir::Type::U1, false, {v0, c1},
                                    u32(Ir::IntCond::Ne));
        const u32 bal2 = ir.AddInst(ir.blocks[2], Ir::Op::Ballot, Ir::Type::B64, true, {cmp2});
        ir.Value(bal2).var = kWave64Model.carry_var;

        // Merge block 3: B64 Phi on carry_var with 0 explicit uses, read by implicit Vccz.
        Ir::Block& merge_blk = ir.blocks[3];
        const u32 phi_res =
            ir.AddValue(Ir::Type::B64, true, Ir::ValueKind::Phi, kWave64Model.carry_var);
        ir.Value(phi_res).block = 3u;
        ir.Value(phi_res).index = 0u;
        Ir::Phi phi{};
        phi.result = phi_res;
        phi.var = kWave64Model.carry_var;
        phi.type = Ir::Type::B64;
        phi.uniform = true;
        ir.AssignIncoming(phi, u32(built.cfg.blocks.size()), Ir::NoValue);
        ir.MutableIncoming(phi)[ir.blocks[1].cfg_block] = bal1;
        ir.MutableIncoming(phi)[ir.blocks[2].cfg_block] = bal2;
        merge_blk.phis.push_back(phi);
        merge_blk.branch_cond = Ir::NoValue; // Implicit Vccz!

        const u32 zf = ir.AddInst(ir.blocks.back(), Ir::Op::Const, Ir::Type::F32, true, {}, 0u);
        AppendExport(ir, ir.blocks.back(), zf);

        ScopedEnv enable_env{"BB_V2_SCOPED_LOCAL_BALLOT", "1"};
        Ir::EliminateLocalBallots(ir);
        Expect(ir.blocks[1].insts[ir.Value(bal1).index].op == Ir::Op::Ballot &&
                   ir.blocks[2].insts[ir.Value(bal2).index].op == Ir::Op::Ballot &&
                   ir.blocks[3].phis[0].type == Ir::Type::B64,
               "ScopedLocalBallots preserves B64 Phi and incoming Ballots feeding implicit Vccz");

        Spirv::SpirvBackend backend;
        const std::vector<u32> slots(1, Core::NoResourceSlot);
        Core::StageInterfaceDesc fstage{};
        fstage.stage = Core::ShaderStage::Fragment;
        fstage.subgroup_size = 64;
        Core::BackendOptions opts{};
        opts.subgroup_size = 64;
        const auto res =
            backend.Emit(ir, built.cfg, built.dom, built.tree, {}, slots, slots, fstage, opts);
        Expect(res.ok, "ScopedBallot Phi->Vccz SPIR-V emits: " + res.reason);
        if (res.ok) {
            ValidateSpirv(res.binary, "ScopedBallot_PhiVccz64");
        }
    }
}

// -----------------------------------------------------------------------------------------------
// 3. Function-level SubgroupLocalInvocationId caching across multiple AddLabel blocks
// -----------------------------------------------------------------------------------------------
u32 CountSubgroupLaneLoads(std::span<const u32> words, u32& out_label_count) {
    out_label_count = 0;
    std::unordered_set<u32> lane_vars;
    size_t idx = 5u;
    while (idx < words.size()) {
        const u32 wc = words[idx] >> 16u;
        const u32 op = words[idx] & 0xFFFFu;
        if (wc == 0u || idx + wc > words.size()) {
            break;
        }
        // OpDecorate = 71: [wc|71, target_id, Decoration::BuiltIn(11), SubgroupLocalInvocationId(41)]
        if (op == u32(spv::Op::OpDecorate) && wc >= 4u &&
            words[idx + 2u] == u32(spv::Decoration::BuiltIn) &&
            words[idx + 3u] == u32(spv::BuiltIn::SubgroupLocalInvocationId)) {
            lane_vars.insert(words[idx + 1u]);
        }
        idx += wc;
    }

    u32 load_count = 0;
    idx = 5u;
    while (idx < words.size()) {
        const u32 wc = words[idx] >> 16u;
        const u32 op = words[idx] & 0xFFFFu;
        if (wc == 0u || idx + wc > words.size()) {
            break;
        }
        if (op == u32(spv::Op::OpLabel)) {
            ++out_label_count;
        } else if (op == u32(spv::Op::OpLoad) && wc >= 4u && lane_vars.contains(words[idx + 3u])) {
            ++load_count;
        }
        idx += wc;
    }
    return load_count;
}

void TestSubgroupLaneCachedOnce() {
    // Multi-block CFG (if/else + merge) + Demote internal labels, using LaneMask, LaneSelect,
    // Mbcnt, and WriteLane across separate blocks.
    const std::vector<Cfg::FlowInst> flow{
        MakeCondBranch(Cfg::BranchCond::CondNonZero, 12), // 0: b0
        MakeNormal(1),                                    // 4: b1 (then)
        MakeBranch(16),                                   // 8: b1 -> 16
        MakeNormal(2),                                    // 12: b2 (else)
        MakeEnd(),                                        // 16: b3 (merge)
    };
    const auto built = BuildStructuredCfg(flow, "SubgroupLaneOnce");

    Ir::Program ir{&kWave64Model};
    ir.block_of_cfg.assign(built.cfg.blocks.size(), Ir::NoBlock);
    for (u32 b = 0; b < built.cfg.blocks.size(); ++b) {
        if (built.cfg.blocks[b].unreachable) {
            continue;
        }
        Ir::Block blk;
        blk.cfg_block = b;
        blk.order = u32(ir.blocks.size());
        blk.cond = built.cfg.blocks[b].cond;
        blk.succ = built.cfg.blocks[b].succ;
        ir.block_of_cfg[b] = blk.order;
        ir.blocks.push_back(std::move(blk));
    }

    Ir::Block& b0 = ir.blocks[0];
    Ir::Block& b1 = ir.blocks[1];
    Ir::Block& b2 = ir.blocks[2];
    Ir::Block& b3 = ir.blocks[3];

    const u32 s0 = ir.AddValue(Ir::Type::B32, true, Ir::ValueKind::Entry, ScalarVar(0));
    const u32 s1 = ir.AddValue(Ir::Type::B32, true, Ir::ValueKind::Entry, ScalarVar(1));
    const u32 mask64 = ir.AddInst(b0, Ir::Op::Make64, Ir::Type::B64, true, {s0, s1});
    const u32 lm0 = ir.AddInst(b0, Ir::Op::LaneMask, Ir::Type::U1, false, {mask64});
    ir.AddVoid(b0, Ir::Op::Demote, {lm0}); // Adds 2 internal labels inside b0!
    const u32 scc = ir.AddInst(b0, Ir::Op::Const, Ir::Type::U1, true, {}, 1u);
    b0.branch_cond = scc;

    const u32 c10 = ir.AddInst(b1, Ir::Op::Const, Ir::Type::B32, true, {}, 10u);
    const u32 c20 = ir.AddInst(b1, Ir::Op::Const, Ir::Type::B32, true, {}, 20u);
    const u32 sel1 =
        ir.AddInst(b1, Ir::Op::LaneSelect, Ir::Type::B32, false, {mask64, c10, c20});
    const u32 mb1 = ir.AddInst(b1, Ir::Op::Mbcnt, Ir::Type::B32, false, {sel1, s0});
    AppendExport(ir, b1, ir.AddInst(b1, Ir::Op::Bitcast, Ir::Type::F32, false, {mb1}));

    const u32 c3 = ir.AddInst(b2, Ir::Op::Const, Ir::Type::B32, true, {}, 3u);
    const u32 wl2 = ir.AddInst(b2, Ir::Op::WriteLane, Ir::Type::B32, false, {s0, s1, c3});
    AppendExport(ir, b2, ir.AddInst(b2, Ir::Op::Bitcast, Ir::Type::F32, false, {wl2}));

    const u32 c30 = ir.AddInst(b3, Ir::Op::Const, Ir::Type::B32, true, {}, 30u);
    const u32 c40 = ir.AddInst(b3, Ir::Op::Const, Ir::Type::B32, true, {}, 40u);
    const u32 sel3 =
        ir.AddInst(b3, Ir::Op::LaneSelect, Ir::Type::B32, false, {mask64, c30, c40});
    AppendExport(ir, b3, ir.AddInst(b3, Ir::Op::Bitcast, Ir::Type::F32, false, {sel3}));

    Spirv::SpirvBackend backend;
    const std::vector<u32> slots(3, Core::NoResourceSlot);
    for (const u32 wave : {64u, 32u}) {
        Core::StageInterfaceDesc fstage{};
        fstage.stage = Core::ShaderStage::Fragment;
        fstage.subgroup_size = wave;
        fstage.user_data_reg_count = 4;
        fstage.user_data_mask = 0x3u;
        Core::BackendOptions opts{};
        opts.subgroup_size = wave;

        const auto res =
            backend.Emit(ir, built.cfg, built.dom, built.tree, {}, slots, slots, fstage, opts);
        Expect(res.ok, "SubgroupLaneOnce SPIR-V emits: " + res.reason);
        if (res.ok) {
            ValidateSpirv(res.binary, wave == 64u ? "SubgroupLaneOnce_64" : "SubgroupLaneOnce_32");
            u32 label_count = 0;
            const u32 lane_loads = CountSubgroupLaneLoads(res.binary, label_count);
            Expect(label_count >= 6u, "Multiple OpLabel blocks emitted via AddLabel");
            Expect(lane_loads == 1u,
                   "SubgroupLocalInvocationId is loaded EXACTLY ONCE per function across AddLabel");
        }
    }
}

// -----------------------------------------------------------------------------------------------
// 4. Reciprocal OpFMul Conversions (<= 0.5 ULP on all int8/int16) & PackHalf2x16 / UnpackHalf2x16
// -----------------------------------------------------------------------------------------------
class ConversionTestEmitter final : public Core::ISpirvCustomMemoryEmitter {
public:
    bool CheckPreconditions(Spirv::Builder&) override {
        return true;
    }

    bool CheckMemorySupported(Spirv::Builder&, const Ir::Inst&, const Ir::MemInfo&,
                              bool& handled) override {
        handled = true;
        return true;
    }

    bool TryEmitBufferLoad(Spirv::Builder& b, const Ir::Inst& inst, const Ir::MemInfo& mem,
                           bool& handled) override {
        handled = true;
        const auto args = b.Program().Args(inst);
        const Sirit::Id src = b.Value(args[0]);
        const auto conv = static_cast<Core::NumberConversion>(mem.nfmt);
        const Sirit::Id converted = b.ReadComponentConversion(src, conv);
        b.SetValue(inst.result, converted, b.T(Spirv::Basic::F32));
        return true;
    }
};

std::unordered_set<u32> CollectSpvF32Constants(std::span<const u32> words) {
    u32 f32_type_id = 0;
    std::unordered_set<u32> out;
    size_t idx = 5u;
    while (idx < words.size()) {
        const u32 wc = words[idx] >> 16u;
        const u32 op = words[idx] & 0xFFFFu;
        if (wc == 0u || idx + wc > words.size()) {
            break;
        }
        if (op == u32(spv::Op::OpTypeFloat) && wc >= 3u && words[idx + 2u] == 32u) {
            f32_type_id = words[idx + 1u];
        } else if (op == u32(spv::Op::OpConstant) && wc == 4u && f32_type_id != 0u &&
                   words[idx + 1u] == f32_type_id) {
            out.insert(words[idx + 3u]);
        }
        idx += wc;
    }
    return out;
}

[[gnu::noinline]] float EvalMulVolatile(float num, float inv) noexcept {
    volatile float a = num;
    volatile float b = inv;
    return a * b;
}

[[gnu::noinline]] float EvalDivVolatile(float num, float denom) noexcept {
    volatile float a = num;
    volatile float b = denom;
    return a / b;
}

void TestConversionsAndHalfBuiltins() {
    // 4A. Emit Sint8ToSnormNz, Sint16ToSnormNz, Uint32ToUnorm + Pack2xF16 + F16ToF32(UnpackF16).
    const auto built = BuildStructuredCfg({MakeNormal(0), MakeEnd()}, "ConvAndHalf");
    Ir::Program ir{&kWave64Model};
    ir.block_of_cfg.assign(built.cfg.blocks.size(), 0);
    Ir::Block blk;
    blk.cfg_block = 0;
    blk.order = 0;

    const u32 v0 = ir.AddValue(Ir::Type::B32, false, Ir::ValueKind::Entry, VectorVar(0));
    const u32 v1 = ir.AddValue(Ir::Type::B32, false, Ir::ValueKind::Entry, VectorVar(1));
    const u32 v2 = ir.AddValue(Ir::Type::B32, false, Ir::ValueKind::Entry, VectorVar(2));
    const u32 v3 = ir.AddValue(Ir::Type::B32, false, Ir::ValueKind::Entry, VectorVar(3));

    auto add_conv_load = [&](u32 src_val, Core::NumberConversion conv) {
        Ir::MemInfo m{};
        m.kind = Ir::MemKind::BufferLoad;
        m.words = 1u;
        m.size = 4u;
        m.nfmt = u16(conv);
        m.group = u32(ir.mem.size());
        const u32 m_idx = u32(ir.mem.size());
        ir.mem.push_back(m);
        return ir.AddInst(blk, Ir::Op::BufferLoad, Ir::Type::F32, false, {src_val}, m_idx);
    };

    const u32 f_s8 = add_conv_load(v0, Core::NumberConversion::Sint8ToSnormNz);
    const u32 f_s16 = add_conv_load(v1, Core::NumberConversion::Sint16ToSnormNz);
    const u32 f_u32 = add_conv_load(v2, Core::NumberConversion::Uint32ToUnorm);

    // Pack2xF16 + UnpackF16 (low & high) -> F16ToF32:
    const u32 packed_half = ir.AddInst(blk, Ir::Op::Pack2xF16, Ir::Type::B32, false, {f_s8, f_s16});
    const u32 mixed_packed = ir.AddInst(blk, Ir::Op::Xor, Ir::Type::B32, false, {packed_half, v3});
    const u32 unp_lo = ir.AddInst(blk, Ir::Op::UnpackF16, Ir::Type::F16, false, {mixed_packed}, 0u,
                                  0u);
    const u32 unp_hi = ir.AddInst(blk, Ir::Op::UnpackF16, Ir::Type::F16, false, {mixed_packed}, 0u,
                                  Ir::FlagHigh);
    const u32 cvt_lo = ir.AddInst(blk, Ir::Op::F16ToF32, Ir::Type::F32, false, {unp_lo});
    const u32 cvt_hi = ir.AddInst(blk, Ir::Op::F16ToF32, Ir::Type::F32, false, {unp_hi});

    const u32 sum0 = ir.AddInst(blk, Ir::Op::FAdd, Ir::Type::F32, false, {cvt_lo, cvt_hi});
    const u32 sum1 = ir.AddInst(blk, Ir::Op::FAdd, Ir::Type::F32, false, {sum0, f_u32});
    Ir::MemInfo pos_ex{};
    pos_ex.kind = Ir::MemKind::Export;
    pos_ex.space = Ir::MemSpace::Export;
    pos_ex.group = u32(ir.mem.size());
    pos_ex.exp_target = 12u;
    pos_ex.exp_en = 0x1u;
    pos_ex.words = 1u;
    pos_ex.data_words = 1u;
    pos_ex.data_arg = 0u;
    const u32 pos_ex_idx = u32(ir.mem.size());
    ir.mem.push_back(pos_ex);
    ir.AddVoid(blk, Ir::Op::Export, {sum1}, pos_ex_idx);
    ir.blocks.push_back(std::move(blk));

    ConversionTestEmitter custom_emitter;
    Core::StageInterfaceDesc vstage{};
    vstage.stage = Core::ShaderStage::Vertex;
    vstage.subgroup_size = 64;
    Core::BackendOptions opts{};
    opts.subgroup_size = 64;
    opts.custom_memory_emitter = &custom_emitter;
    const std::vector<u32> slots(4, Core::NoResourceSlot);

    Spirv::SpirvBackend backend;
    const auto res =
        backend.Emit(ir, built.cfg, built.dom, built.tree, {}, slots, slots, vstage, opts);
    Expect(res.ok, "ConvAndHalf SPIR-V emits: " + res.reason + " " + res.detail);
    if (!res.ok) {
        return;
    }
    ValidateSpirv(res.binary, "ConvAndHalf");

    Expect(CountSpvOpcode(res.binary, u32(spv::Op::OpFDiv)) == 0u,
           "ReadComponentConversion emits zero OpFDiv instructions");
    Expect(CountSpvOpcode(res.binary, u32(spv::Op::OpFMul)) >= 3u,
           "ReadComponentConversion emits OpFMul for Sint8/16ToSnormNz and Uint32ToUnorm");

    const auto f32_consts = CollectSpvF32Constants(res.binary);
    const u32 kInv255Bits = std::bit_cast<u32>(1.0f / 255.0f);
    const u32 kInv65535Bits = std::bit_cast<u32>(1.0f / 65535.0f);
    const u32 kInvU32MaxBits = std::bit_cast<u32>(1.0f / 4294967295.0f);
    Expect(f32_consts.contains(kInv255Bits), "SPIR-V contains exact IEEE-754 1.0f / 255.0f");
    Expect(f32_consts.contains(kInv65535Bits), "SPIR-V contains exact IEEE-754 1.0f / 65535.0f");
    Expect(f32_consts.contains(kInvU32MaxBits),
           "SPIR-V contains exact IEEE-754 1.0f / 4294967295.0f");

    Expect(CountGlslExtInst(res.binary, GLSLstd450PackHalf2x16) == 1u,
           "Pack2xF16 lowers to GLSL.std.450 PackHalf2x16");
    Expect(CountGlslExtInst(res.binary, GLSLstd450UnpackHalf2x16) == 2u,
           "F16ToF32(UnpackF16) lowers directly to GLSL.std.450 UnpackHalf2x16");
    Expect(CountSpvOpcode(res.binary, u32(spv::Op::OpUConvert)) == 0u &&
               CountSpvOpcode(res.binary, u32(spv::Op::OpFConvert)) == 0u,
           "GLSL.std.450 PackHalf2x16/UnpackHalf2x16 eliminates scalar OpUConvert/OpFConvert");

    // 4B. Exhaustive precision verification:
    //     - All 256 int8 values (-128 .. 127) for Sint8ToSnormNz
    //     - All 65536 int16 values (-32768 .. 32767) for Sint16ToSnormNz
    //     Deviation from IEEE-754 division <= 0.5 ULP (on normalized [-1, 1] scale, FLT_EPSILON).
    const float inv_255 = std::bit_cast<float>(kInv255Bits);
    const float inv_65535 = std::bit_cast<float>(kInv65535Bits);
    const float unit_ulp = std::numeric_limits<float>::epsilon(); // 2^-23 ULP step on [-1, 1]

    u32 s8_checked = 0;
    float max_s8_ulp = 0.0f;
    for (int x = -128; x <= 127; ++x) {
        const float numerator = static_cast<float>(2 * x + 1);
        const float mul_val = EvalMulVolatile(numerator, inv_255);
        const float div_val = EvalDivVolatile(numerator, 255.0f);
        const float ulp_diff = std::fabs(mul_val - div_val) / unit_ulp;
        if (ulp_diff > max_s8_ulp) {
            max_s8_ulp = ulp_diff;
        }
        ++s8_checked;
    }
    Expect(s8_checked == 256u && max_s8_ulp <= 0.5f,
           "Sint8ToSnormNz exhaustive 256-value accuracy <= 0.5 ULP vs division");

    u32 s16_checked = 0;
    float max_s16_ulp = 0.0f;
    for (int x = -32768; x <= 32767; ++x) {
        const float numerator = static_cast<float>(2 * x + 1);
        const float mul_val = EvalMulVolatile(numerator, inv_65535);
        const float div_val = EvalDivVolatile(numerator, 65535.0f);
        const float ulp_diff = std::fabs(mul_val - div_val) / unit_ulp;
        if (ulp_diff > max_s16_ulp) {
            max_s16_ulp = ulp_diff;
        }
        ++s16_checked;
    }
    Expect(s16_checked == 65536u && max_s16_ulp <= 0.5f,
           "Sint16ToSnormNz exhaustive 65536-value accuracy <= 0.5 ULP vs division");
}

} // namespace

int main() {
    TestSinkAddressConstructs();
    TestScopedLocalBallots();
    TestSubgroupLaneCachedOnce();
    TestConversionsAndHalfBuiltins();
    if (failures != 0) {
        std::printf("wave8-vgpr-sink-scoped-ballot-conv-test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("wave8-vgpr-sink-scoped-ballot-conv-test: PASS\n");
    return 0;
}
