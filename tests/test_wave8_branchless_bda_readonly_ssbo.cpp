// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Wave 8, Package 8-1 unit tests for the `bine` translation layer SPIR-V backend (`gpu/shader/v2`):
//   1) `BB_V2_BRANCHLESS_TABLE_LOAD`: branchless `EmitTableGuardedLoadU32` / `EmitTableMultiLoad`
//      via `OpSelect` + `zero_bda` with zero extra `OpBranchConditional` / `OpPhi`, and safe
//      branching fallback when `zero_bda` is unavailable or `=0`.
//   2) `BB_V2_READONLY_SSBO_DECOR`: `NonWritable` + `Restrict` on internal translation layer tables
//      (`draw_table`, `constant_table`, `user_data`), `NonWritable` only (never `Restrict`) on
//      read-only guest SSBOs, and neither on writable/atomic UAVs.
//   3) `TableWord` CSE memoization preserved across internal helper labels within one IR block
//      and safe SSA dominance across `LaneRegionBegin`/`LaneRegionEnd`.
//   4) `EmitVertexMotion` single 16-byte aligned `OpStore(vec4)` instead of 4x `OpAtomicExchange`,
//      and `EmitVertexSceneJitter` single 8-byte aligned `OpLoad(vec2)`.
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <spirv/unified1/spirv.hpp11>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "shader/core/resource_binding_desc.h"
#include "shader/core/shader_interfaces.h"
#include "shader/core/stage_interface_desc.h"
#include "shader/v2/cfg/cfg.h"
#include "shader/v2/cfg/dominators.h"
#include "shader/v2/cfg/flow_inst.h"
#include "shader/v2/cfg/loops.h"
#include "shader/v2/cfg/structure.h"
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

void SetEnvVar(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value != nullptr ? value : "");
#else
    if (value != nullptr) {
        ::setenv(name, value, 1);
    } else {
        ::unsetenv(name);
    }
#endif
}

struct ScopedEnv {
    const char* name;
    explicit ScopedEnv(const char* env_name, const char* value) : name(env_name) {
        SetEnvVar(name, value);
    }
    ~ScopedEnv() {
        SetEnvVar(name, nullptr);
    }
};

constexpr Ir::RegisterModel kNeutralModel = [] {
    Ir::RegisterModel m{};
    m.native_wave_size = 64;
    m.bank_count = 4;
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
        .name_prefix = "cond",
        .count = 1,
        .base_var = 97,
        .value_type = Ir::Type::U1,
        .is_uniform = true,
    };
    m.exec_var = 96;
    m.cond_var = 97;
    m.carry_var = Ir::kInvalidVar;
    m.aux_var = Ir::kInvalidVar;
    m.total_vars = 98;
    return m;
}();

constexpr u16 UniformVar(u16 idx) {
    return u16(kNeutralModel.banks[0].base_var + idx);
}

constexpr u16 VectorVar(u16 idx) {
    return u16(kNeutralModel.banks[1].base_var + idx);
}

struct SingleBlockCfg {
    Cfg::Program cfg;
    Cfg::Dominators dom;
    Cfg::LoopInfo loops;
    Cfg::Tree tree;

    SingleBlockCfg() {
        Cfg::FlowInst normal{};
        normal.length = 4;
        normal.kind = Cfg::FlowKind::Normal;
        Cfg::FlowInst end{};
        end.length = 4;
        end.kind = Cfg::FlowKind::EndProgram;
        const std::vector<Cfg::FlowInst> flow{normal, end};
        Cfg::BuildError berr;
        Expect(Cfg::Build(flow, cfg, &berr), "SingleBlockCfg Build");
        Cfg::DomError derr;
        Expect(Cfg::ComputeDominators(cfg, dom, &derr), "SingleBlockCfg Dominators");
        Cfg::LoopError lerr;
        Expect(Cfg::FindLoops(cfg, dom, loops, &lerr), "SingleBlockCfg Loops");
        Cfg::StructureError serr;
        Expect(Cfg::Structure(cfg, dom, loops, tree, &serr), "SingleBlockCfg Structure");
    }
};

Ir::Block MakeIrEntryBlock(Ir::Program& ir) {
    ir.block_of_cfg.assign(1, 0);
    Ir::Block blk{};
    blk.cfg_block = 0;
    blk.order = 0;
    blk.begin_pc = 0;
    blk.end_pc = 8;
    return blk;
}

void AppendColorExport(Ir::Program& ir, Ir::Block& blk, std::array<u32, 4> comps) {
    Ir::MemInfo exp{};
    exp.kind = Ir::MemKind::Export;
    exp.exp_target = 0;
    exp.exp_en = 0xFu;
    exp.data_words = 4;
    exp.data_arg = 0;
    const u32 idx = u32(ir.mem.size());
    ir.mem.push_back(exp);
    ir.AddVoid(blk, Ir::Op::Export, comps, idx);
}

void AppendPositionExport(Ir::Program& ir, Ir::Block& blk, std::array<u32, 4> comps,
                          u32 pos0_target = 12u) {
    Ir::MemInfo exp{};
    exp.kind = Ir::MemKind::Export;
    exp.exp_target = u8(pos0_target);
    exp.exp_en = 0xFu;
    exp.data_words = 4;
    exp.data_arg = 0;
    const u32 idx = u32(ir.mem.size());
    ir.mem.push_back(exp);
    ir.AddVoid(blk, Ir::Op::Export, comps, idx);
}

Core::StageInterfaceDesc MakeTableFragmentStage() {
    Core::StageInterfaceDesc stage{};
    stage.stage = Core::ShaderStage::Fragment;
    stage.subgroup_size = 64;
    stage.table.enabled = true;
    stage.table.draw_id = false;
    stage.table.set = 2;
    stage.table.binding = 0;
    stage.table.row_dwords = 168;
    stage.table.push_dwords = 32;
    stage.table.entry_dwords = 4;
    stage.table.stage_base_entry = 16;
    stage.table.flat_entry_index = 33;
    stage.table.stage_buffer_cap = 16;
    stage.table.total_buffers = 32;
    return stage;
}

/// Custom emitter supplying `zero_bda` via `TryReadPushWord(8)` / `TryReadPushWord(9)` either as
/// compile-time constants or as dynamic push-constant loads (mirroring `ReadyCompactPassPush`).
class TestZeroBdaEmitter final : public Core::ISpirvCustomMemoryEmitter {
public:
    TestZeroBdaEmitter(u64 zero_bda, bool dynamic_push)
        : zero_bda_(zero_bda), dynamic_push_(dynamic_push) {}

    bool CheckPreconditions(Spirv::Builder&) override {
        return true;
    }

    bool RequiresPhysicalStorageBuffer() const noexcept override {
        return zero_bda_ != 0 || dynamic_push_;
    }

    bool TryGetCustomPushBlock(Spirv::Builder& b, Sirit::Id& out_id) override {
        if (!dynamic_push_) {
            return false;
        }
        if (push_var_.value == 0) {
            auto& m = b.Module();
            const Sirit::Id u32_t = b.T(Spirv::Basic::U32);
            std::vector<Sirit::Id> members(12, u32_t);
            const Sirit::Id block = m.TypeStruct(members);
            m.Decorate(block, spv::Decoration::Block);
            m.Name(block, "TestCompactPassPush");
            for (u32 i = 0; i < members.size(); ++i) {
                m.MemberDecorate(block, i, spv::Decoration::Offset, i * 4u);
            }
            push_var_ = m.AddGlobalVariable(b.Ptr(spv::StorageClass::PushConstant, block),
                                            spv::StorageClass::PushConstant);
            b.SetPushDataVar(push_var_);
        }
        out_id = push_var_;
        return true;
    }

    bool TryReadPushWord(Spirv::Builder& b, u32 member, Sirit::Id& out_id) override {
        if (!dynamic_push_) {
            if (member == 8u) {
                out_id = b.ConstU32(u32(zero_bda_));
                return true;
            }
            if (member == 9u) {
                out_id = b.ConstU32(u32(zero_bda_ >> 32u));
                return true;
            }
            return false;
        }
        if (member != 8u && member != 9u) {
            return false;
        }
        Sirit::Id push{};
        (void)TryGetCustomPushBlock(b, push);
        const Sirit::Id u32_t = b.T(Spirv::Basic::U32);
        const Sirit::Id ptr = b.Module().OpAccessChain(
            b.Ptr(spv::StorageClass::PushConstant, u32_t), push, b.ConstU32(member));
        out_id = b.NoteType(b.Module().OpLoad(u32_t, ptr), u32_t);
        return true;
    }

private:
    u64 zero_bda_ = 0;
    bool dynamic_push_ = false;
    Sirit::Id push_var_{};
};

struct SpirvInspection {
    std::unordered_map<spv::Op, u32> op_counts;
    std::unordered_map<u32, std::string> names;
    std::unordered_map<u32, std::unordered_set<spv::Decoration>> decorations;
    std::unordered_map<u32, u32> result_types;
    std::unordered_set<u32> psb_ptr_types;
    std::unordered_map<u32, u32> vector_component_counts;
    std::unordered_map<u32, u64> u64_constants;
    u32 u64_type_id = 0;
    u32 f32_type_id = 0;
    u32 psb_vec4_stores_aligned16 = 0;
    u32 psb_vec2_loads_aligned8 = 0;
    u32 psb_f32_loads = 0;
    u32 psb_uvec4_loads = 0;
    u32 psb_uvec2_loads = 0;
    u32 psb_u32_loads = 0;
    u32 draw_table_loads = 0;
    bool saw_zero_bda_select = false;

    [[nodiscard]] u32 Count(spv::Op op) const {
        const auto it = op_counts.find(op);
        return it != op_counts.end() ? it->second : 0u;
    }

    [[nodiscard]] u32 FindNamedId(std::string_view target) const {
        for (const auto& [id, n] : names) {
            if (n == target) {
                return id;
            }
        }
        return 0u;
    }

    [[nodiscard]] bool HasDecor(u32 id, spv::Decoration d) const {
        const auto it = decorations.find(id);
        return it != decorations.end() && it->second.contains(d);
    }
};

SpirvInspection InspectAndValidateSpirv(std::span<const u32> words, std::string_view label,
                                        u64 expected_zero_bda = 0) {
    SpirvInspection info{};
    if (words.size() < 5u || words[0] != 0x07230203u) {
        Expect(false, std::string(label) + ": invalid SPIR-V header");
        return info;
    }

#if BB_HAVE_SPIRV_TOOLS
    {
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
        if (!valid) {
            std::string disasm;
            if (tools.Disassemble(words.data(), words.size(), &disasm)) {
                std::printf("=== %.*s SPIR-V ===\n%s\n", int(label.size()), label.data(),
                            disasm.c_str());
            }
        }
        Expect(valid, std::string(label) + ": spirv-val Vulkan 1.3 failed: " + msg);
    }
#endif

    u32 u32_type_id = 0;
    std::unordered_map<u32, std::pair<u32, u32>> ptr_info; // ptr_type_id -> (storage_class, elem_type)
    std::unordered_map<u32, u32> access_chain_base;        // ptr_id -> base_var_id

    size_t idx = 5u;
    while (idx < words.size()) {
        const u32 wc = words[idx] >> 16u;
        const auto op = static_cast<spv::Op>(words[idx] & 0xFFFFu);
        if (wc == 0u || idx + wc > words.size()) {
            Expect(false, std::string(label) + ": truncated SPIR-V instruction");
            break;
        }
        ++info.op_counts[op];

        switch (op) {
        case spv::Op::OpName: {
            if (wc >= 3u) {
                const u32 target = words[idx + 1u];
                const char* str = reinterpret_cast<const char*>(&words[idx + 2u]);
                const size_t max_bytes = (wc - 2u) * sizeof(u32);
                info.names[target] = std::string(str, ::strnlen(str, max_bytes));
            }
            break;
        }
        case spv::Op::OpDecorate: {
            if (wc >= 3u) {
                info.decorations[words[idx + 1u]].insert(
                    static_cast<spv::Decoration>(words[idx + 2u]));
            }
            break;
        }
        case spv::Op::OpTypeInt: {
            if (wc >= 4u) {
                if (words[idx + 2u] == 32u && words[idx + 3u] == 0u) {
                    u32_type_id = words[idx + 1u];
                } else if (words[idx + 2u] == 64u && words[idx + 3u] == 0u) {
                    info.u64_type_id = words[idx + 1u];
                }
            }
            break;
        }
        case spv::Op::OpTypeFloat: {
            if (wc >= 3u && words[idx + 2u] == 32u) {
                info.f32_type_id = words[idx + 1u];
            }
            break;
        }
        case spv::Op::OpTypeVector: {
            if (wc >= 4u) {
                info.vector_component_counts[words[idx + 1u]] = words[idx + 3u];
                info.result_types[words[idx + 1u]] = words[idx + 2u];
            }
            break;
        }
        case spv::Op::OpTypePointer: {
            if (wc >= 4u) {
                const u32 res_id = words[idx + 1u];
                const u32 sc = words[idx + 2u];
                const u32 elem = words[idx + 3u];
                ptr_info[res_id] = {sc, elem};
                if (sc == u32(spv::StorageClass::PhysicalStorageBuffer)) {
                    info.psb_ptr_types.insert(res_id);
                }
            }
            break;
        }
        case spv::Op::OpConstant: {
            if (wc == 5u && words[idx + 1u] == info.u64_type_id) {
                const u64 val = u64(words[idx + 3u]) | (u64(words[idx + 4u]) << 32u);
                info.u64_constants[words[idx + 2u]] = val;
                info.result_types[words[idx + 2u]] = words[idx + 1u];
            }
            break;
        }
        case spv::Op::OpConvertUToPtr: {
            if (wc >= 4u) {
                info.result_types[words[idx + 2u]] = words[idx + 1u];
            }
            break;
        }
        case spv::Op::OpAccessChain: {
            if (wc >= 4u) {
                info.result_types[words[idx + 2u]] = words[idx + 1u];
                access_chain_base[words[idx + 2u]] = words[idx + 3u];
            }
            break;
        }
        case spv::Op::OpSelect: {
            if (wc >= 6u) {
                const u32 rtype = words[idx + 1u];
                info.result_types[words[idx + 2u]] = rtype;
                if (rtype == info.u64_type_id) {
                    const u32 false_val = words[idx + 5u];
                    if (expected_zero_bda != 0) {
                        const auto cit = info.u64_constants.find(false_val);
                        if (cit != info.u64_constants.end() &&
                            cit->second == expected_zero_bda) {
                            info.saw_zero_bda_select = true;
                        }
                    } else {
                        info.saw_zero_bda_select = true;
                    }
                }
            }
            break;
        }
        case spv::Op::OpLoad: {
            if (wc >= 4u) {
                const u32 rtype = words[idx + 1u];
                const u32 rid = words[idx + 2u];
                const u32 ptr = words[idx + 3u];
                info.result_types[rid] = rtype;
                if (const auto bit = access_chain_base.find(ptr); bit != access_chain_base.end()) {
                    const auto nit = info.names.find(bit->second);
                    if (nit != info.names.end() && nit->second == "draw_table") {
                        ++info.draw_table_loads;
                    }
                }
                if (const auto pit = info.result_types.find(ptr);
                    pit != info.result_types.end() && info.psb_ptr_types.contains(pit->second)) {
                    Expect(wc >= 6u && (words[idx + 4u] & u32(spv::MemoryAccessMask::Aligned)) != 0u &&
                               std::has_single_bit(words[idx + 5u]),
                           std::string(label) + ": PSB OpLoad must carry power-of-two Aligned");
                    const u32 align = wc >= 6u ? words[idx + 5u] : 0u;
                    if (rtype == info.f32_type_id) {
                        ++info.psb_f32_loads;
                    } else if (rtype == u32_type_id) {
                        ++info.psb_u32_loads;
                    } else if (const auto vit = info.vector_component_counts.find(rtype);
                               vit != info.vector_component_counts.end()) {
                        const u32 comp_type = info.result_types[rtype];
                        if (vit->second == 2u && comp_type == info.f32_type_id && align == 8u) {
                            ++info.psb_vec2_loads_aligned8;
                        } else if (vit->second == 4u && comp_type == u32_type_id) {
                            ++info.psb_uvec4_loads;
                        } else if (vit->second == 2u && comp_type == u32_type_id) {
                            ++info.psb_uvec2_loads;
                        }
                    }
                }
            }
            break;
        }
        case spv::Op::OpStore: {
            if (wc >= 3u) {
                const u32 ptr = words[idx + 1u];
                if (const auto pit = info.result_types.find(ptr);
                    pit != info.result_types.end() && info.psb_ptr_types.contains(pit->second)) {
                    Expect(wc >= 5u && (words[idx + 3u] & u32(spv::MemoryAccessMask::Aligned)) != 0u &&
                               std::has_single_bit(words[idx + 4u]),
                           std::string(label) + ": PSB OpStore must carry power-of-two Aligned");
                    const u32 align = wc >= 5u ? words[idx + 4u] : 0u;
                    const u32 elem = ptr_info[pit->second].second;
                    if (const auto vit = info.vector_component_counts.find(elem);
                        vit != info.vector_component_counts.end() && vit->second == 4u &&
                        info.result_types[elem] == info.f32_type_id && align == 16u) {
                        ++info.psb_vec4_stores_aligned16;
                    }
                }
            }
            break;
        }
        default:
            break;
        }
        idx += wc;
    }
    return info;
}

void TestDefaultFlagsAreOptInOff() {
    ScopedEnv env_branchless{"BB_V2_BRANCHLESS_TABLE_LOAD", nullptr};
    ScopedEnv env_readonly{"BB_V2_READONLY_SSBO_DECOR", nullptr};

    const SingleBlockCfg scfg;
    Ir::Program ir{&kNeutralModel};
    Ir::Block blk = MakeIrEntryBlock(ir);

    const u32 voff = ir.AddValue(Ir::Type::B32, false, Ir::ValueKind::Entry, VectorVar(0));
    Ir::MemInfo load_mem{};
    load_mem.kind = Ir::MemKind::BufferLoad;
    load_mem.size = 4;
    load_mem.words = 1;
    load_mem.flags = Ir::MemOffen;
    load_mem.address_arg = 0;
    load_mem.group = 0;
    ir.mem.push_back(load_mem);
    const u32 loaded = ir.AddInst(blk, Ir::Op::BufferLoad, Ir::Type::B32, false, {voff}, 0u);
    const u32 fval = ir.AddInst(blk, Ir::Op::Bitcast, Ir::Type::F32, false, {loaded});
    AppendColorExport(ir, blk, {fval, fval, fval, fval});
    ir.blocks.push_back(std::move(blk));

    Core::ResourceBindingDesc buf{};
    buf.slot = 0;
    buf.kind = Core::ResourceKind::Buffer;
    buf.usage_mask = Core::UsageRead | Core::UsageLoad;
    buf.table_buffer_index = 16;

    Core::StageInterfaceDesc stage = MakeTableFragmentStage();
    stage.inputs.push_back(Core::StageInputAttr{
        .location = 0,
        .component_mask = 0x1u,
        .entry_var = VectorVar(0),
        .component_entry_vars = {VectorVar(0), 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu},
    });

    TestZeroBdaEmitter emitter{0x0000000880010000ull, false};
    Core::BackendOptions opts{};
    opts.subgroup_size = 64;
    opts.custom_memory_emitter = &emitter;

    Spirv::SpirvBackend backend;
    const std::vector<Core::ResourceBindingDesc> resources{buf};
    const std::vector<u32> node_slots{0u, Core::NoResourceSlot};
    const std::vector<u32> node_samplers{Core::NoResourceSlot, Core::NoResourceSlot};
    const Core::BackendResult res =
        backend.Emit(ir, scfg.cfg, scfg.dom, scfg.tree, resources, node_slots, node_samplers,
                     stage, opts);
    Expect(res.ok, "DefaultFlagsAreOptInOff emit: " + res.reason + " " + res.detail);
    if (!res.ok) {
        return;
    }

    const SpirvInspection spv = InspectAndValidateSpirv(res.binary, "DefaultFlagsAreOptInOff");
    Expect(spv.Count(spv::Op::OpBranchConditional) >= 1u && spv.Count(spv::Op::OpPhi) >= 1u,
           "BB_V2_BRANCHLESS_TABLE_LOAD defaults to 0 (branching fallback active)");
    const u32 draw_table = spv.FindNamedId("draw_table");
    Expect(draw_table != 0u && !spv.HasDecor(draw_table, spv::Decoration::NonWritable) &&
               !spv.HasDecor(draw_table, spv::Decoration::Restrict),
           "BB_V2_READONLY_SSBO_DECOR defaults to 0 (no NonWritable/Restrict on draw_table)");
}

void TestBranchlessTableGuardedLoadAndFallback() {
    ScopedEnv env_branchless{"BB_V2_BRANCHLESS_TABLE_LOAD", "1"};

    const SingleBlockCfg scfg;
    Ir::Program ir{&kNeutralModel};
    Ir::Block blk = MakeIrEntryBlock(ir);

    // Exercise FlatWord (entry SGPR outside user_data_mask), 4-byte BufferLoad, and 2-byte
    // sub-dword BufferLoad — all routed through EmitTableGuardedLoadU32.
    const u32 flat_ud = ir.AddValue(Ir::Type::B32, true, Ir::ValueKind::Entry, UniformVar(4));
    const u32 voff = ir.AddValue(Ir::Type::B32, false, Ir::ValueKind::Entry, VectorVar(0));

    Ir::MemInfo load32{};
    load32.kind = Ir::MemKind::BufferLoad;
    load32.size = 4;
    load32.words = 1;
    load32.flags = Ir::MemOffen;
    load32.address_arg = 0;
    load32.group = 0;
    ir.mem.push_back(load32);
    const u32 w32 = ir.AddInst(blk, Ir::Op::BufferLoad, Ir::Type::B32, false, {voff}, 0u);

    Ir::MemInfo load16{};
    load16.kind = Ir::MemKind::BufferLoad;
    load16.size = 2;
    load16.words = 1;
    load16.flags = Ir::MemOffen;
    load16.address_arg = 0;
    load16.group = 1;
    ir.mem.push_back(load16);
    const u32 w16 = ir.AddInst(blk, Ir::Op::BufferLoad, Ir::Type::B32, false, {voff}, 1u);

    const u32 sum0 = ir.AddInst(blk, Ir::Op::IAdd, Ir::Type::B32, false, {w32, w16});
    const u32 sum1 = ir.AddInst(blk, Ir::Op::IAdd, Ir::Type::B32, false, {sum0, flat_ud});
    const u32 fval = ir.AddInst(blk, Ir::Op::Bitcast, Ir::Type::F32, false, {sum1});
    AppendColorExport(ir, blk, {fval, fval, fval, fval});
    ir.blocks.push_back(std::move(blk));

    Core::ResourceBindingDesc buf{};
    buf.slot = 0;
    buf.kind = Core::ResourceKind::Buffer;
    buf.usage_mask = Core::UsageRead | Core::UsageLoad;
    buf.table_buffer_index = 16;

    Core::StageInterfaceDesc stage = MakeTableFragmentStage();
    stage.user_data_mask = 0u; // forces UniformVar(4) through FlatWord
    stage.inputs.push_back(Core::StageInputAttr{
        .location = 0,
        .component_mask = 0x1u,
        .entry_var = VectorVar(0),
        .component_entry_vars = {VectorVar(0), 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu},
    });

    const std::vector<Core::ResourceBindingDesc> resources{buf};
    const std::vector<u32> node_slots{0u, 0u, Core::NoResourceSlot};
    const std::vector<u32> node_samplers{Core::NoResourceSlot, Core::NoResourceSlot,
                                         Core::NoResourceSlot};
    Spirv::SpirvBackend backend;

    // 1a. Constant non-zero zero_bda via ISpirvCustomMemoryEmitter.
    {
        constexpr u64 kZeroBda = 0x0000000880010000ull;
        TestZeroBdaEmitter emitter{kZeroBda, /*dynamic_push=*/false};
        Core::BackendOptions opts{};
        opts.subgroup_size = 64;
        opts.custom_memory_emitter = &emitter;
        const Core::BackendResult res =
            backend.Emit(ir, scfg.cfg, scfg.dom, scfg.tree, resources, node_slots, node_samplers,
                         stage, opts);
        Expect(res.ok, "BranchlessGuardedConstZeroBda emit: " + res.reason + " " + res.detail);
        const SpirvInspection spv =
            InspectAndValidateSpirv(res.binary, "BranchlessGuardedConstZeroBda", kZeroBda);
        Expect(spv.Count(spv::Op::OpBranchConditional) == 0u,
               "BranchlessGuardedConstZeroBda has 0 OpBranchConditional");
        Expect(spv.Count(spv::Op::OpPhi) == 0u, "BranchlessGuardedConstZeroBda has 0 OpPhi");
        Expect(spv.saw_zero_bda_select,
               "BranchlessGuardedConstZeroBda uses OpSelect(u64, ..., zero_bda)");
    }

    // 1b. Dynamic push-constant zero_bda (ReadyCompactPassPush words 8..9).
    {
        TestZeroBdaEmitter emitter{0u, /*dynamic_push=*/true};
        Core::BackendOptions opts{};
        opts.subgroup_size = 64;
        opts.custom_memory_emitter = &emitter;
        const Core::BackendResult res =
            backend.Emit(ir, scfg.cfg, scfg.dom, scfg.tree, resources, node_slots, node_samplers,
                         stage, opts);
        Expect(res.ok, "BranchlessGuardedDynamicZeroBda emit: " + res.reason + " " + res.detail);
        const SpirvInspection spv =
            InspectAndValidateSpirv(res.binary, "BranchlessGuardedDynamicZeroBda");
        Expect(spv.Count(spv::Op::OpBranchConditional) == 0u,
               "BranchlessGuardedDynamicZeroBda has 0 OpBranchConditional");
        Expect(spv.Count(spv::Op::OpPhi) == 0u, "BranchlessGuardedDynamicZeroBda has 0 OpPhi");
        Expect(spv.saw_zero_bda_select,
               "BranchlessGuardedDynamicZeroBda uses OpSelect(u64) with pushed zero_bda");
    }

    // 1c. Fallback when zero_bda is absent (no custom emitter) or statically 0.
    {
        Core::BackendOptions opts{};
        opts.subgroup_size = 64;
        const Core::BackendResult res =
            backend.Emit(ir, scfg.cfg, scfg.dom, scfg.tree, resources, node_slots, node_samplers,
                         stage, opts);
        Expect(res.ok, "GuardedFallbackNoZeroBda emit: " + res.reason + " " + res.detail);
        const SpirvInspection spv =
            InspectAndValidateSpirv(res.binary, "GuardedFallbackNoZeroBda");
        Expect(spv.Count(spv::Op::OpBranchConditional) == 3u && spv.Count(spv::Op::OpPhi) == 3u,
               "GuardedFallbackNoZeroBda preserves branching diamonds when zero_bda is absent");
    }
    {
        TestZeroBdaEmitter zero_emitter{0ull, /*dynamic_push=*/false};
        Core::BackendOptions opts{};
        opts.subgroup_size = 64;
        opts.custom_memory_emitter = &zero_emitter;
        const Core::BackendResult res =
            backend.Emit(ir, scfg.cfg, scfg.dom, scfg.tree, resources, node_slots, node_samplers,
                         stage, opts);
        Expect(res.ok, "GuardedFallbackZeroConstBda emit: " + res.reason + " " + res.detail);
        const SpirvInspection spv =
            InspectAndValidateSpirv(res.binary, "GuardedFallbackZeroConstBda");
        Expect(spv.Count(spv::Op::OpBranchConditional) == 3u && spv.Count(spv::Op::OpPhi) == 3u,
               "GuardedFallbackZeroConstBda rejects zero_bda == 0 and preserves branching");
    }
}

void TestBranchlessTableMultiLoadAndTailAndFallback() {
    ScopedEnv env_branchless{"BB_V2_BRANCHLESS_TABLE_LOAD", "1"};

    const SingleBlockCfg scfg;
    Ir::Program ir{&kNeutralModel};
    Ir::Block blk = MakeIrEntryBlock(ir);

    const u32 voff = ir.AddValue(Ir::Type::B32, false, Ir::ValueKind::Entry, VectorVar(0));
    const u32 soff = ir.AddValue(Ir::Type::B32, true, Ir::ValueKind::Entry, UniformVar(0));

    // Group 0: ScalarLoad x4 (all 4 words live -> single aligned uvec4 BDA load).
    std::array<u32, 4> s_words{};
    for (u32 w = 0; w < 4; ++w) {
        Ir::MemInfo smem{};
        smem.kind = Ir::MemKind::ScalarLoad;
        smem.size = 16;
        smem.words = 4;
        smem.word = u8(w);
        smem.offset_arg = 0;
        smem.group = 0;
        const u32 midx = u32(ir.mem.size());
        ir.mem.push_back(smem);
        s_words[w] = ir.AddInst(blk, Ir::Op::ScalarLoad, Ir::Type::B32, true, {soff}, midx);
    }

    // Group 4: BufferLoad x4 with only 3 words live (.xyz tail case: uvec2 + per-word u32).
    const u32 b_group = u32(ir.mem.size());
    std::array<u32, 4> b_words{};
    for (u32 w = 0; w < 4; ++w) {
        Ir::MemInfo bmem{};
        bmem.kind = Ir::MemKind::BufferLoad;
        bmem.size = 16;
        bmem.words = 4;
        bmem.word = u8(w);
        bmem.flags = Ir::MemOffen;
        bmem.address_arg = 0;
        bmem.group = b_group;
        const u32 midx = u32(ir.mem.size());
        ir.mem.push_back(bmem);
        b_words[w] = ir.AddInst(blk, Ir::Op::BufferLoad, Ir::Type::B32, false, {voff}, midx);
    }

    // Export uses s_words[0..3] and b_words[0..2] (leaving b_words[3] dead: live_mask == 0b0111).
    std::array<u32, 4> out_f{};
    for (u32 c = 0; c < 4; ++c) {
        const u32 sum =
            c < 3 ? ir.AddInst(blk, Ir::Op::IAdd, Ir::Type::B32, false, {s_words[c], b_words[c]})
                  : s_words[3];
        out_f[c] = ir.AddInst(blk, Ir::Op::Bitcast, Ir::Type::F32, false, {sum});
    }
    AppendColorExport(ir, blk, out_f);
    ir.blocks.push_back(std::move(blk));

    Core::ResourceBindingDesc cbuf{};
    cbuf.slot = 0;
    cbuf.kind = Core::ResourceKind::Buffer;
    cbuf.usage_mask = Core::UsageRead | Core::UsageLoad;
    cbuf.table_buffer_index = 16;

    Core::ResourceBindingDesc vbuf{};
    vbuf.slot = 1;
    vbuf.kind = Core::ResourceKind::Buffer;
    vbuf.usage_mask = Core::UsageRead | Core::UsageLoad;
    vbuf.table_buffer_index = 17;

    Core::StageInterfaceDesc stage = MakeTableFragmentStage();
    stage.user_data_mask = 0x1u;
    stage.inputs.push_back(Core::StageInputAttr{
        .location = 0,
        .component_mask = 0x1u,
        .entry_var = VectorVar(0),
        .component_entry_vars = {VectorVar(0), 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu},
    });

    const std::vector<Core::ResourceBindingDesc> resources{cbuf, vbuf};
    const std::vector<u32> node_slots{0u, 0u, 0u, 0u, 1u, 1u, 1u, 1u, Core::NoResourceSlot};
    const std::vector<u32> node_samplers(9, Core::NoResourceSlot);
    Spirv::SpirvBackend backend;

    // With valid zero_bda: 0 branches, 0 OpPhis, uvec4 + uvec2 + per-word u32 aligned PSB loads.
    {
        constexpr u64 kZeroBda = 0x0000000900020000ull;
        TestZeroBdaEmitter emitter{kZeroBda, /*dynamic_push=*/false};
        Core::BackendOptions opts{};
        opts.subgroup_size = 64;
        opts.custom_memory_emitter = &emitter;
        const Core::BackendResult res =
            backend.Emit(ir, scfg.cfg, scfg.dom, scfg.tree, resources, node_slots, node_samplers,
                         stage, opts);
        Expect(res.ok, "BranchlessMultiLoad emit: " + res.reason + " " + res.detail);
        const SpirvInspection spv =
            InspectAndValidateSpirv(res.binary, "BranchlessMultiLoad", kZeroBda);
        Expect(spv.Count(spv::Op::OpBranchConditional) == 0u,
               "BranchlessMultiLoad emits 0 OpBranchConditional");
        Expect(spv.Count(spv::Op::OpPhi) == 0u, "BranchlessMultiLoad emits 0 OpPhi");
        Expect(spv.psb_uvec4_loads == 1u && spv.psb_uvec2_loads == 1u && spv.psb_u32_loads == 1u,
               "BranchlessMultiLoad emits uvec4 + tail uvec2 + tail u32 PSB loads");
        Expect(spv.saw_zero_bda_select, "BranchlessMultiLoad selects zero_bda on OOB");
    }

    // Without zero_bda: falls back to fast_bb/slow_bb + per-word guarded diamonds.
    {
        Core::BackendOptions opts{};
        opts.subgroup_size = 64;
        const Core::BackendResult res =
            backend.Emit(ir, scfg.cfg, scfg.dom, scfg.tree, resources, node_slots, node_samplers,
                         stage, opts);
        Expect(res.ok, "MultiLoadFallback emit: " + res.reason + " " + res.detail);
        const SpirvInspection spv = InspectAndValidateSpirv(res.binary, "MultiLoadFallback");
        Expect(spv.Count(spv::Op::OpBranchConditional) >= 9u && spv.Count(spv::Op::OpPhi) >= 14u,
               "MultiLoadFallback preserves fast_bb/slow_bb branching cascade without zero_bda");
    }
}

void TestTableWordCseAcrossInternalLabels() {
    ScopedEnv env_branchless{"BB_V2_BRANCHLESS_TABLE_LOAD", "1"};

    const SingleBlockCfg scfg;
    Ir::Program ir{&kNeutralModel};
    Ir::Block blk = MakeIrEntryBlock(ir);

    const u32 voff0 = ir.AddValue(Ir::Type::B32, false, Ir::ValueKind::Entry, VectorVar(0));
    const u32 mask = ir.AddValue(Ir::Type::B64, true, Ir::ValueKind::Entry, UniformVar(0));
    const u32 keep = ir.AddInst(blk, Ir::Op::Const, Ir::Type::U1, false, {}, 1u);

    Ir::MemInfo load0{};
    load0.kind = Ir::MemKind::BufferLoad;
    load0.size = 4;
    load0.words = 1;
    load0.flags = Ir::MemOffen;
    load0.address_arg = 0;
    load0.group = 0;
    ir.mem.push_back(load0);
    const u32 val0 = ir.AddInst(blk, Ir::Op::BufferLoad, Ir::Type::B32, false, {voff0}, 0u);

    // Internal Demote opens an inactive_label + merge_label (incrementing label_epoch_ twice)
    // inside the same dominating Ir::Block.
    ir.AddVoid(blk, Ir::Op::Demote, {keep});

    // Also open and close a LaneRegion inside the same block with an uncached slot 1 load inside
    // the non-dominating region body, followed by slot 0 + slot 1 loads after LaneRegionEnd,
    // verifying both CSE reuse of spine loads and strict SSA dominance for region-local loads.
    ir.AddVoid(blk, Ir::Op::LaneRegionBegin, {mask});
    Ir::MemInfo load_region{};
    load_region.kind = Ir::MemKind::BufferLoad;
    load_region.size = 4;
    load_region.words = 1;
    load_region.flags = Ir::MemOffen;
    load_region.address_arg = 0;
    load_region.group = 1;
    ir.mem.push_back(load_region);
    const u32 val_reg = ir.AddInst(blk, Ir::Op::BufferLoad, Ir::Type::B32, false, {voff0}, 1u);
    ir.AddVoid(blk, Ir::Op::LaneRegionEnd, {});
    const u32 merged_reg = ir.AddInst(blk, Ir::Op::LaneSelect, Ir::Type::B32, false,
                                      {mask, val_reg, val0}, 0u, Ir::FlagRegionMerge);

    const u32 four = ir.AddInst(blk, Ir::Op::Const, Ir::Type::B32, true, {}, 4u);
    const u32 voff1 = ir.AddInst(blk, Ir::Op::IAdd, Ir::Type::B32, false, {voff0, four});

    Ir::MemInfo load2{};
    load2.kind = Ir::MemKind::BufferLoad;
    load2.size = 4;
    load2.words = 1;
    load2.flags = Ir::MemOffen;
    load2.address_arg = 0;
    load2.group = 2;
    ir.mem.push_back(load2);
    const u32 val2 = ir.AddInst(blk, Ir::Op::BufferLoad, Ir::Type::B32, false, {voff1}, 2u);

    Ir::MemInfo load3{};
    load3.kind = Ir::MemKind::BufferLoad;
    load3.size = 4;
    load3.words = 1;
    load3.flags = Ir::MemOffen;
    load3.address_arg = 0;
    load3.group = 3;
    ir.mem.push_back(load3);
    const u32 val3 = ir.AddInst(blk, Ir::Op::BufferLoad, Ir::Type::B32, false, {voff1}, 3u);

    const u32 sum0 = ir.AddInst(blk, Ir::Op::IAdd, Ir::Type::B32, false, {merged_reg, val2});
    const u32 sum1 = ir.AddInst(blk, Ir::Op::IAdd, Ir::Type::B32, false, {sum0, val3});
    const u32 fval = ir.AddInst(blk, Ir::Op::Bitcast, Ir::Type::F32, false, {sum1});
    AppendColorExport(ir, blk, {fval, fval, fval, fval});
    ir.blocks.push_back(std::move(blk));

    Core::ResourceBindingDesc buf0{};
    buf0.slot = 0;
    buf0.kind = Core::ResourceKind::Buffer;
    buf0.usage_mask = Core::UsageRead | Core::UsageLoad;
    buf0.table_buffer_index = 16;

    Core::ResourceBindingDesc buf1{};
    buf1.slot = 1;
    buf1.kind = Core::ResourceKind::Buffer;
    buf1.usage_mask = Core::UsageRead | Core::UsageLoad;
    buf1.table_buffer_index = 17;

    Core::StageInterfaceDesc stage = MakeTableFragmentStage();
    stage.user_data_mask = 0x3u;
    stage.buffer_offsets = false;
    stage.inputs.push_back(Core::StageInputAttr{
        .location = 0,
        .component_mask = 0x1u,
        .entry_var = VectorVar(0),
        .component_entry_vars = {VectorVar(0), 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu},
    });

    TestZeroBdaEmitter emitter{0x0000000880010000ull, false};
    Core::BackendOptions opts{};
    opts.subgroup_size = 64;
    opts.buffer_offsets = false;
    opts.custom_memory_emitter = &emitter;

    const std::vector<Core::ResourceBindingDesc> resources{buf0, buf1};
    // Mem groups: 0 -> slot 0, 1 -> slot 1 (in LaneRegion), 2 -> slot 0 (after Demote & LaneRegion),
    // 3 -> slot 1 (after LaneRegion), 4 -> Export.
    const std::vector<u32> node_slots{0u, 1u, 0u, 1u, Core::NoResourceSlot};
    const std::vector<u32> node_samplers(5, Core::NoResourceSlot);

    Spirv::SpirvBackend backend;
    const Core::BackendResult res =
        backend.Emit(ir, scfg.cfg, scfg.dom, scfg.tree, resources, node_slots, node_samplers,
                     stage, opts);
    Expect(res.ok, "TableWordCseAcrossInternalLabels emit: " + res.reason + " " + res.detail);
    if (!res.ok) {
        return;
    }

    const SpirvInspection spv =
        InspectAndValidateSpirv(res.binary, "TableWordCseAcrossInternalLabels");
    // In block 0:
    // - slot 0 loads 3 words on the dominating spine before Demote, and reuses all 3 after
    //   Demote + LaneRegion (0 extra draw_table loads despite 4 internal AddLabel calls!).
    // - slot 1 loads 3 words inside the non-dominating LaneRegion body, and 3 dominating words
    //   on the spine after LaneRegionEnd (preserving strict SSA dominance under spirv-val).
    // Total draw_table loads = 3 + 3 + 0 + 3 = 9 (instead of 12 when label_epoch_ reset CSE).
    Expect(spv.draw_table_loads == 9u,
           "TableWord CSE memoizes draw_table loads across internal AddLabel calls in IR block");
}

void TestReadonlySsboAndRestrictDecorations() {
    ScopedEnv env_readonly{"BB_V2_READONLY_SSBO_DECOR", "1"};

    const SingleBlockCfg scfg;

    // Part A: Compute shader exercising ConstantVar (`constant_table_*`), UserDataVar (`user_data`),
    // two read-only guest SSBOs (`resource_0`, `resource_1`), a writable UAV (`resource_2`), and an
    // atomic UAV (`resource_3`).
    {
        Ir::Program ir{&kNeutralModel};
        Ir::Block blk = MakeIrEntryBlock(ir);

        const u32 tid = ir.AddValue(Ir::Type::B32, false, Ir::ValueKind::Entry, VectorVar(0));
        // UniformVar(8) outside user_data_mask -> UserDataVar (`user_data`).
        const u32 ud_val = ir.AddValue(Ir::Type::B32, true, Ir::ValueKind::Entry, UniformVar(8));
        // UniformVar(0) root for dynamic ConstantVar (`constant_table_0`).
        const u32 croot = ir.AddValue(Ir::Type::B32, true, Ir::ValueKind::Entry, UniformVar(0));
        const u32 two = ir.AddInst(blk, Ir::Op::Const, Ir::Type::B32, true, {}, 2u);
        const u32 byte_off = ir.AddInst(blk, Ir::Op::Shl, Ir::Type::B32, false, {tid, two});

        // Node 0: ScalarLoad with NoResourceSlot & resource_arg == NoArg -> ConstantVar.
        Ir::MemInfo cmem{};
        cmem.kind = Ir::MemKind::ScalarLoad;
        cmem.size = 4;
        cmem.words = 1;
        cmem.address_arg = 0;
        cmem.group = 0;
        ir.mem.push_back(cmem);
        const u32 cval = ir.AddInst(blk, Ir::Op::ScalarLoad, Ir::Type::B32, true, {croot}, 0u);

        // Node 1: read-only guest SSBO slot 0.
        Ir::MemInfo ro0{};
        ro0.kind = Ir::MemKind::BufferLoad;
        ro0.size = 4;
        ro0.words = 1;
        ro0.flags = Ir::MemOffen;
        ro0.address_arg = 0;
        ro0.group = 1;
        ir.mem.push_back(ro0);
        const u32 rval0 = ir.AddInst(blk, Ir::Op::BufferLoad, Ir::Type::B32, false, {byte_off}, 1u);

        // Node 2: second read-only guest SSBO slot 1 (may alias guest V# in games -> NO Restrict!).
        Ir::MemInfo ro1{};
        ro1.kind = Ir::MemKind::BufferLoad;
        ro1.size = 4;
        ro1.words = 1;
        ro1.flags = Ir::MemOffen;
        ro1.address_arg = 0;
        ro1.group = 2;
        ir.mem.push_back(ro1);
        const u32 rval1 = ir.AddInst(blk, Ir::Op::BufferLoad, Ir::Type::B32, false, {byte_off}, 2u);

        const u32 acc0 = ir.AddInst(blk, Ir::Op::IAdd, Ir::Type::B32, false, {cval, ud_val});
        const u32 acc1 = ir.AddInst(blk, Ir::Op::IAdd, Ir::Type::B32, false, {rval0, rval1});
        const u32 total = ir.AddInst(blk, Ir::Op::IAdd, Ir::Type::B32, false, {acc0, acc1});

        // Node 3: writable guest UAV slot 2 (BufferStore).
        Ir::MemInfo wmem{};
        wmem.kind = Ir::MemKind::BufferStore;
        wmem.size = 4;
        wmem.data_words = 1;
        wmem.flags = Ir::MemOffen;
        wmem.address_arg = 0;
        wmem.data_arg = 1;
        wmem.group = 3;
        ir.mem.push_back(wmem);
        ir.AddVoid(blk, Ir::Op::BufferStore, {byte_off, total}, 3u);

        // Node 4: atomic guest UAV slot 3 (BufferAtomic).
        const u32 exec_all =
            ir.AddInst(blk, Ir::Op::Const, Ir::Type::B64, true, {}, 0xFFFFFFFFu, 0xFFFFFFFFu);
        Ir::MemInfo amem{};
        amem.kind = Ir::MemKind::BufferAtomic;
        amem.atomic_op = Ir::AtomicOp::Add;
        amem.size = 4;
        amem.words = 1;
        amem.data_words = 1;
        amem.flags = Ir::MemOffen;
        amem.address_arg = 0;
        amem.data_arg = 1;
        amem.exec_arg = 2;
        amem.group = 4;
        ir.mem.push_back(amem);
        (void)ir.AddInst(blk, Ir::Op::BufferAtomic, Ir::Type::B32, false,
                         {byte_off, total, exec_all}, 4u);

        ir.blocks.push_back(std::move(blk));

        Core::ResourceBindingDesc b0{.slot = 0,
                                     .kind = Core::ResourceKind::Buffer,
                                     .usage_mask = Core::UsageRead | Core::UsageLoad,
                                     .binding = 0};
        Core::ResourceBindingDesc b1{.slot = 1,
                                     .kind = Core::ResourceKind::Buffer,
                                     .usage_mask = Core::UsageRead,
                                     .binding = 1};
        Core::ResourceBindingDesc b2{.slot = 2,
                                     .kind = Core::ResourceKind::Buffer,
                                     .usage_mask = Core::UsageRead | Core::UsageStore,
                                     .binding = 2};
        Core::ResourceBindingDesc b3{.slot = 3,
                                     .kind = Core::ResourceKind::Buffer,
                                     .usage_mask = Core::UsageAtomic,
                                     .binding = 3};

        Core::StageInterfaceDesc stage{};
        stage.stage = Core::ShaderStage::Compute;
        stage.subgroup_size = 64;
        stage.local_size = {64, 1, 1};
        stage.user_data_mask = 0x1u; // UniformVar(0) in push, UniformVar(8) in user_data SSBO
        stage.buffer_offsets = false;
        stage.system_inputs.push_back(Core::SystemValueBinding{
            .kind = Core::SystemValueKind::LocalInvocationId,
            .entry_var = VectorVar(0),
            .component = 0,
        });

        Core::BackendOptions opts{};
        opts.subgroup_size = 64;
        opts.buffer_offsets = false;
        const std::vector<Core::ResourceBindingDesc> resources{b0, b1, b2, b3};
        const std::vector<u32> node_slots{Core::NoResourceSlot, 0u, 1u, 2u, 3u};
        const std::vector<u32> node_samplers(5, Core::NoResourceSlot);

        Spirv::SpirvBackend backend;
        const Core::BackendResult res =
            backend.Emit(ir, scfg.cfg, scfg.dom, scfg.tree, resources, node_slots, node_samplers,
                         stage, opts);
        Expect(res.ok, "ReadonlySsboCompute emit: " + res.reason + " " + res.detail);
        const SpirvInspection spv = InspectAndValidateSpirv(res.binary, "ReadonlySsboCompute");

        const u32 ctable = spv.FindNamedId("constant_table_0");
        const u32 udata = spv.FindNamedId("user_data");
        const u32 r0 = spv.FindNamedId("resource_0");
        const u32 r1 = spv.FindNamedId("resource_1");
        const u32 r2 = spv.FindNamedId("resource_2");
        const u32 r3 = spv.FindNamedId("resource_3");

        Expect(ctable != 0u && spv.HasDecor(ctable, spv::Decoration::NonWritable) &&
                   spv.HasDecor(ctable, spv::Decoration::Restrict),
               "constant_table_0 carries NonWritable + Restrict");
        Expect(udata != 0u && spv.HasDecor(udata, spv::Decoration::NonWritable) &&
                   spv.HasDecor(udata, spv::Decoration::Restrict),
               "user_data carries NonWritable + Restrict");
        Expect(r0 != 0u && spv.HasDecor(r0, spv::Decoration::NonWritable) &&
                   !spv.HasDecor(r0, spv::Decoration::Restrict),
               "read-only guest SSBO resource_0 carries NonWritable and NEVER Restrict");
        Expect(r1 != 0u && spv.HasDecor(r1, spv::Decoration::NonWritable) &&
                   !spv.HasDecor(r1, spv::Decoration::Restrict),
               "read-only guest SSBO resource_1 carries NonWritable and NEVER Restrict");
        Expect(r2 != 0u && !spv.HasDecor(r2, spv::Decoration::NonWritable) &&
                   !spv.HasDecor(r2, spv::Decoration::Restrict),
               "writable UAV resource_2 carries neither NonWritable nor Restrict");
        Expect(r3 != 0u && !spv.HasDecor(r3, spv::Decoration::NonWritable) &&
                   !spv.HasDecor(r3, spv::Decoration::Restrict),
               "atomic UAV resource_3 carries neither NonWritable nor Restrict");
    }

    // Part B: Table-mode fragment shader exercising TableVar (`draw_table`).
    {
        Ir::Program ir{&kNeutralModel};
        Ir::Block blk = MakeIrEntryBlock(ir);
        const u32 ud = ir.AddValue(Ir::Type::B32, true, Ir::ValueKind::Entry, UniformVar(0));
        const u32 fval = ir.AddInst(blk, Ir::Op::Bitcast, Ir::Type::F32, true, {ud});
        AppendColorExport(ir, blk, {fval, fval, fval, fval});
        ir.blocks.push_back(std::move(blk));

        Core::StageInterfaceDesc stage = MakeTableFragmentStage();
        stage.user_data_mask = 0x1u; // reads UniformVar(0) from draw_table via TableWord
        Core::BackendOptions opts{};
        opts.subgroup_size = 64;
        const std::vector<u32> node_slots{Core::NoResourceSlot};
        const std::vector<u32> node_samplers{Core::NoResourceSlot};

        Spirv::SpirvBackend backend;
        const Core::BackendResult res =
            backend.Emit(ir, scfg.cfg, scfg.dom, scfg.tree, {}, node_slots, node_samplers, stage,
                         opts);
        Expect(res.ok, "ReadonlySsboDrawTable emit: " + res.reason + " " + res.detail);
        const SpirvInspection spv = InspectAndValidateSpirv(res.binary, "ReadonlySsboDrawTable");
        const u32 dtable = spv.FindNamedId("draw_table");
        Expect(dtable != 0u && spv.HasDecor(dtable, spv::Decoration::NonWritable) &&
                   spv.HasDecor(dtable, spv::Decoration::Restrict),
               "draw_table carries NonWritable + Restrict");
    }
}

void TestVertexMotionVectorStoreAndSceneJitterVec2Load() {
    ScopedEnv env_branchless{"BB_V2_BRANCHLESS_TABLE_LOAD", nullptr};
    ScopedEnv env_readonly{"BB_V2_READONLY_SSBO_DECOR", nullptr};

    const SingleBlockCfg scfg;
    Ir::Program ir{&kNeutralModel};
    Ir::Block blk = MakeIrEntryBlock(ir);

    const u32 zero_f = ir.AddInst(blk, Ir::Op::Const, Ir::Type::F32, true, {}, 0u);
    const u32 one_f =
        ir.AddInst(blk, Ir::Op::Const, Ir::Type::F32, true, {}, std::bit_cast<u32>(1.0f));
    AppendPositionExport(ir, blk, {zero_f, zero_f, zero_f, one_f});
    ir.blocks.push_back(std::move(blk));

    Core::StageInterfaceDesc stage{};
    stage.stage = Core::ShaderStage::Vertex;
    stage.subgroup_size = 64;
    stage.motion_vectors = true;
    stage.motion_params_address = 0x0000000A00001000ull;
    stage.motion_positions_address = 0x0000000A00100000ull;
    stage.motion_current_location = 30;
    stage.motion_previous_location = 31;
    stage.scene_jitter = true;
    stage.scene_jitter_address = 0x0000000A00002000ull;

    Core::CanonicalStageHints hints{};
    hints.vs_role = Core::VsRoleHint::Scene3D;

    Core::BackendOptions opts{};
    opts.subgroup_size = 64;
    opts.upscale = &hints;

    const std::vector<u32> node_slots{Core::NoResourceSlot};
    const std::vector<u32> node_samplers{Core::NoResourceSlot};

    Spirv::SpirvBackend backend;
    const Core::BackendResult res =
        backend.Emit(ir, scfg.cfg, scfg.dom, scfg.tree, {}, node_slots, node_samplers, stage, opts);
    Expect(res.ok, "VertexMotionAndJitter emit: " + res.reason + " " + res.detail);
    if (!res.ok) {
        return;
    }

    const SpirvInspection spv = InspectAndValidateSpirv(res.binary, "VertexMotionAndJitter");
    Expect(spv.Count(spv::Op::OpAtomicExchange) == 0u,
           "EmitVertexMotion emits 0 OpAtomicExchange instructions");
    Expect(spv.psb_vec4_stores_aligned16 == 1u,
           "EmitVertexMotion emits 1 16-byte aligned PSB OpStore(vec4)");
    Expect(spv.psb_vec2_loads_aligned8 == 1u && spv.psb_f32_loads == 0u,
           "EmitVertexSceneJitter emits 1 8-byte aligned PSB OpLoad(vec2) instead of 2x f32 loads");
}

void TestDiamondCfgDynamicZeroBdaDominance() {
    ScopedEnv env_branchless{"BB_V2_BRANCHLESS_TABLE_LOAD", "1"};

    // 4-block diamond CFG: 0 -> {1 (then), 2 (else)} -> 3 (merge/end), where block 0 has NO BDA
    // loads and both sibling blocks 1 and 2 emit dynamic-push zero_bda BDA loads.
    std::vector<Cfg::FlowInst> flow(6);
    flow[0].length = 4; // pc=0 (entry) -> taken=12 (else), fallthrough=4 (then)
    flow[0].kind = Cfg::FlowKind::CondBranch;
    flow[0].branch_cond = Cfg::BranchCond::LaneTrue;
    flow[0].branch_target = 12;
    flow[1].length = 4; // pc=4 (then)
    flow[1].kind = Cfg::FlowKind::Normal;
    flow[2].length = 4; // pc=8 -> 20 (merge)
    flow[2].kind = Cfg::FlowKind::Branch;
    flow[2].branch_target = 20;
    flow[3].length = 4; // pc=12 (else)
    flow[3].kind = Cfg::FlowKind::Normal;
    flow[4].length = 4; // pc=16 -> falls through to 20 (merge)
    flow[4].kind = Cfg::FlowKind::Normal;
    flow[5].length = 4; // pc=20 (merge)
    flow[5].kind = Cfg::FlowKind::EndProgram;

    Cfg::Program cfg;
    Cfg::Dominators dom;
    Cfg::LoopInfo loops;
    Cfg::Tree tree;
    Cfg::BuildError berr;
    Expect(Cfg::Build(flow, cfg, &berr) && cfg.blocks.size() == 4u, "DiamondCfg Build");
    Cfg::DomError derr;
    Expect(Cfg::ComputeDominators(cfg, dom, &derr), "DiamondCfg Dominators");
    Cfg::LoopError lerr;
    Expect(Cfg::FindLoops(cfg, dom, loops, &lerr), "DiamondCfg Loops");
    Cfg::StructureError serr;
    Expect(Cfg::Structure(cfg, dom, loops, tree, &serr), "DiamondCfg Structure");

    Ir::Program ir{&kNeutralModel};
    ir.block_of_cfg.assign(cfg.blocks.size(), Ir::NoBlock);
    for (u32 b = 0; b < cfg.blocks.size(); ++b) {
        Ir::Block blk{};
        blk.cfg_block = b;
        blk.order = b;
        blk.begin_pc = cfg.blocks[b].begin_pc;
        blk.end_pc = cfg.blocks[b].end_pc;
        blk.divergent = cfg.blocks[b].divergent;
        blk.cond = cfg.blocks[b].cond;
        blk.succ = cfg.blocks[b].succ;
        ir.block_of_cfg[b] = b;
        ir.blocks.push_back(std::move(blk));
    }

    const u32 cond_u32 = ir.AddValue(Ir::Type::B32, true, Ir::ValueKind::Entry, UniformVar(0));
    const u32 voff = ir.AddValue(Ir::Type::B32, false, Ir::ValueKind::Entry, VectorVar(0));
    const u32 zero = ir.AddInst(ir.blocks[0], Ir::Op::Const, Ir::Type::B32, true, {}, 0u);
    const u32 cond = ir.AddInst(ir.blocks[0], Ir::Op::ICmp, Ir::Type::U1, true, {cond_u32, zero},
                                u32(Ir::IntCond::Ne));
    ir.blocks[0].cond = Cfg::BranchCond::LaneTrue;
    ir.blocks[0].branch_cond = cond;

    const auto block_at_pc = [&](u32 pc) -> u32 {
        for (u32 b = 0; b < cfg.blocks.size(); ++b) {
            if (cfg.blocks[b].begin_pc == pc) {
                return b;
            }
        }
        return Cfg::NoBlock;
    };
    const u32 b_then = block_at_pc(4);
    const u32 b_else = block_at_pc(12);
    const u32 b_merge = block_at_pc(20);
    Expect(b_then != Cfg::NoBlock && b_else != Cfg::NoBlock && b_merge != Cfg::NoBlock,
           "DiamondCfg located then/else/merge blocks");

    // Sibling then block: 2-word BufferLoad at wrapped-boundary offset (voff + 0xFFFFFFFCu) with
    // sparse/partial live words (word 0 dead, word 1 live -> tests off_w 32-bit wraparound safety).
    const u32 minus4 =
        ir.AddInst(ir.blocks[b_then], Ir::Op::Const, Ir::Type::B32, true, {}, 0xFFFFFFFCu);
    const u32 wrapped_off =
        ir.AddInst(ir.blocks[b_then], Ir::Op::IAdd, Ir::Type::B32, false, {voff, minus4});
    Ir::MemInfo m1{};
    m1.kind = Ir::MemKind::BufferLoad;
    m1.size = 8;
    m1.words = 2;
    m1.word = 0;
    m1.flags = Ir::MemOffen;
    m1.address_arg = 0;
    m1.group = 0;
    ir.mem.push_back(m1);
    (void)ir.AddInst(ir.blocks[b_then], Ir::Op::BufferLoad, Ir::Type::B32, false, {wrapped_off}, 0u);
    Ir::MemInfo m1b = m1;
    m1b.word = 1;
    ir.mem.push_back(m1b);
    const u32 sum_then =
        ir.AddInst(ir.blocks[b_then], Ir::Op::BufferLoad, Ir::Type::B32, false, {wrapped_off}, 1u);

    // Sibling else block: BufferLoad in non-dominating else branch (emits its own dominating zero_bda).
    Ir::MemInfo m2{};
    m2.kind = Ir::MemKind::BufferLoad;
    m2.size = 4;
    m2.words = 1;
    m2.flags = Ir::MemOffen;
    m2.address_arg = 0;
    m2.group = 2;
    ir.mem.push_back(m2);
    const u32 sum_else =
        ir.AddInst(ir.blocks[b_else], Ir::Op::BufferLoad, Ir::Type::B32, false, {voff}, 2u);

    // Merge block: Phi + Export.
    const u32 phi_res = ir.AddValue(Ir::Type::B32, false, Ir::ValueKind::Phi, VectorVar(1));
    ir.values[phi_res].block = b_merge;
    Ir::Phi phi{};
    phi.result = phi_res;
    phi.var = VectorVar(1);
    phi.type = Ir::Type::B32;
    phi.uniform = false;
    std::vector<u32> incoming(cfg.blocks.size(), Ir::NoValue);
    incoming[b_then] = sum_then;
    incoming[b_else] = sum_else;
    ir.SetIncoming(phi, incoming);
    ir.blocks[b_merge].phis.push_back(phi);
    const u32 fout = ir.AddInst(ir.blocks[b_merge], Ir::Op::Bitcast, Ir::Type::F32, false, {phi_res});
    AppendColorExport(ir, ir.blocks[b_merge], {fout, fout, fout, fout});

    Core::ResourceBindingDesc buf{};
    buf.slot = 0;
    buf.kind = Core::ResourceKind::Buffer;
    buf.usage_mask = Core::UsageRead | Core::UsageLoad;
    buf.table_buffer_index = 16;

    Core::StageInterfaceDesc stage = MakeTableFragmentStage();
    stage.user_data_mask = 0x1u;
    stage.inputs.push_back(Core::StageInputAttr{
        .location = 0,
        .component_mask = 0x1u,
        .entry_var = VectorVar(0),
        .component_entry_vars = {VectorVar(0), 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu},
    });

    TestZeroBdaEmitter emitter{0u, /*dynamic_push=*/true};
    Core::BackendOptions opts{};
    opts.subgroup_size = 64;
    opts.custom_memory_emitter = &emitter;

    const std::vector<Core::ResourceBindingDesc> resources{buf};
    const std::vector<u32> node_slots{0u, 0u, 0u, Core::NoResourceSlot};
    const std::vector<u32> node_samplers(4, Core::NoResourceSlot);

    Spirv::SpirvBackend backend;
    const Core::BackendResult res =
        backend.Emit(ir, cfg, dom, tree, resources, node_slots, node_samplers, stage, opts);
    Expect(res.ok, "DiamondCfgDynamicZeroBda emit: " + res.reason + " " + res.detail);
    if (!res.ok) {
        return;
    }
    const SpirvInspection spv = InspectAndValidateSpirv(res.binary, "DiamondCfgDynamicZeroBda");
    // Only the 1 IR diamond branch and 1 IR Phi exist (0 extra branches/Phis from table loads).
    Expect(spv.Count(spv::Op::OpBranchConditional) == 1u && spv.Count(spv::Op::OpPhi) == 1u,
           "DiamondCfgDynamicZeroBda adds 0 extra branches/Phis beyond the IR diamond");
}

} // namespace

int main() {
    TestDefaultFlagsAreOptInOff();
    TestBranchlessTableGuardedLoadAndFallback();
    TestBranchlessTableMultiLoadAndTailAndFallback();
    TestTableWordCseAcrossInternalLabels();
    TestReadonlySsboAndRestrictDecorations();
    TestVertexMotionVectorStoreAndSceneJitterVec2Load();
    TestDiamondCfgDynamicZeroBdaDominance();

    if (failures != 0) {
        std::printf("wave8-branchless-bda-readonly-ssbo-test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("wave8-branchless-bda-readonly-ssbo-test: PASS\n");
    return 0;
}
