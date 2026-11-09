// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// The translator core: the stage prologue (what GCN hands a wave in SGPRs and VGPRs at start),
// operand reads with their modifiers (32-bit, 16-bit halves, mixed precision, 64-bit pairs,
// packed pairs), result writes with output modifiers, the fetch shader call, and dispatch by
// instruction category.
#include <algorithm>
#include <atomic>
#include <optional>

#include <magic_enum/magic_enum.hpp>

#include "common/io_file.h"
#include "common/logging/log.h"
#include "common/path_util.h"
#include "core/emulator_settings.h"
#include "gcn/sharps.h"
#include "shader/frontend/translate/translate.h"
#include "shader/ir/attribute.h"
#include "shader/ir/condition.h"
#include "shader/ir/reg.h"
#include "shader/ir/reinterpret.h"
#include "shader/frontend/fetch_shader.h"
#include "shader/info.h"
#include "shader/profile.h"
#include "shader/runtime_info.h"

namespace Shader::Gcn {

namespace {

/// Calls set(vgpr, attribute, component) for the barycentrics a fragment shader receives in
/// its first VGPRs (SPI_PS_INPUT_ADDR); the first VGPR after them.
template <typename Set>
IR::VectorReg IterateBarycentrics(const RuntimeInfo& lf_runtime, Set&& lf_set) {
    if (lf_runtime.hw_stage != HwStage::Fragment) {
        return IR::VectorReg::V0;
    }
    using enum IR::Attribute;
    u32 lf_vgpr{};
    const auto pair = [&](IR::Attribute lf_attribute) {
        lf_set(lf_vgpr++, lf_attribute, 0); // I
        lf_set(lf_vgpr++, lf_attribute, 1); // J
    };
    const auto lf_flags = lf_runtime.hw.fs.addr_flags;
    if (lf_flags.persp_sample_ena) {
        pair(BaryCoordSmoothSample);
    }
    if (lf_flags.persp_center_ena) {
        pair(BaryCoordSmooth);
    }
    if (lf_flags.persp_centroid_ena) {
        pair(BaryCoordSmoothCentroid);
    }
    if (lf_flags.persp_pull_model_ena) {
        lf_set(lf_vgpr++, BaryCoordPullModel, 0); // I/W
        lf_set(lf_vgpr++, BaryCoordPullModel, 1); // J/W
        lf_set(lf_vgpr++, BaryCoordPullModel, 2); // 1/W
    }
    if (lf_flags.linear_sample_ena) {
        pair(BaryCoordNoPerspSample);
    }
    if (lf_flags.linear_center_ena) {
        pair(BaryCoordNoPersp);
    }
    if (lf_flags.linear_centroid_ena) {
        pair(BaryCoordNoPerspCentroid);
    }
    if (lf_flags.line_stipple_tex_ena) {
        ++lf_vgpr;
    }
    return IR::VectorReg(lf_vgpr);
}

/// The user data SGPR the driver writes base vertex/instance to (an SPI_SHADER_USER_DATA
/// register offset of the stage); -1 for none.
s8 UserDataRegOf(u16 lf_sgpr_offset, HwStage lf_hw_stage) {
    static constexpr std::array lf_StageUserDataBase{0u, 0x4cu, 0u, 0xccu, 0u, 0x14cu};
    if (!lf_sgpr_offset) {
        return -1;
    }
    const u32 lf_reg = lf_sgpr_offset - lf_StageUserDataBase[u32(lf_hw_stage)];
    ASSERT_MSG(lf_reg < 16, "Out of bounds indirect SGPR copy");
    return lf_reg;
}

} // namespace

Translator::Translator(Info& lf_info_, const RuntimeInfo& lf_runtime_info_,
                       const Profile& lf_profile_)
    : info{lf_info_}, runtime_info{lf_runtime_info_}, profile{lf_profile_},
      next_vgpr_num{runtime_info.props.num_allocated_vgprs} {
    IterateBarycentrics(runtime_info, [this](u32 lf_vgpr, IR::Attribute lf_attribute, u32) {
        vgpr_to_interp[lf_vgpr] = lf_attribute;
    });
}

void Translator::EmitPrologue(IR::Block* lf_first_block) {
    ir = IR::IREmitter(*lf_first_block, lf_first_block->begin());
    ir.Prologue();
    ir.SetExec(ir.Imm1(true));

    IR::ScalarReg lf_dst_sreg = IR::ScalarReg::S0;
    for (u32 lf_i = 0; lf_i < runtime_info.props.num_user_data; lf_i++) {
        ir.SetScalarReg(lf_dst_sreg, ir.GetUserData(lf_dst_sreg));
        ++lf_dst_sreg;
    }

    IR::VectorReg lf_dst_vreg = IR::VectorReg::V0;
    const auto lf_primitive_id = [&] {
        return ir.GetAttributeU32(IR::Attribute::PrimitiveId);
    };
    switch (info.sw_stage) {
    case SwStage::Vertex: {
        const auto& lf_vs = runtime_info.sw.vs;
        const s8 lf_base_vertex_sgpr = UserDataRegOf(lf_vs.vertex_sgpr_offset, info.hw_stage);
        if (lf_base_vertex_sgpr != -1) {
            ir.SetScalarReg(IR::ScalarReg(lf_base_vertex_sgpr),
                            ir.GetAttributeU32(IR::Attribute::BaseVertex));
        }
        const s8 lf_base_instance_sgpr = UserDataRegOf(lf_vs.instance_sgpr_offset, info.hw_stage);
        if (lf_base_instance_sgpr != -1) {
            ir.SetScalarReg(IR::ScalarReg(lf_base_instance_sgpr),
                            ir.GetAttributeU32(IR::Attribute::BaseInstance));
        }
        // v0: vertex index (without the base vertex, unless the fetch shader adds it).
        IR::U32 lf_vertex_id = ir.GetAttributeU32(IR::Attribute::VertexId);
        if (lf_base_vertex_sgpr != -1) {
            if (!fetch_data || fetch_data->vertex_offset_sgpr == -1) {
                lf_vertex_id = ir.ISub(lf_vertex_id, ir.GetAttributeU32(IR::Attribute::BaseVertex));
            } else {
                ASSERT_MSG(fetch_data->vertex_offset_sgpr == lf_base_vertex_sgpr,
                           "Fetch shader in indirect draw uses wrong base vertex");
            }
        }
        ir.SetVectorReg(lf_dst_vreg++, lf_vertex_id);

        const u32 lf_input_vgprs = runtime_info.props.num_input_vgprs;
        if (info.hw_stage == HwStage::Local) {
            // v1: relative patch id; v2: unknown.
            if (lf_input_vgprs > 0) {
                ir.SetVectorReg(lf_dst_vreg++, ir.Imm32(0));
            }
            if (lf_input_vgprs > 1) {
                ++lf_dst_vreg;
            }
        } else {
            // v1, v2: instance id divided by step rate 0 and 1.
            const auto lf_stepped_instance = [&](u32 lf_step_rate) {
                if (lf_step_rate != 0) {
                    ir.SetVectorReg(lf_dst_vreg++,
                                    ir.IDiv(ir.GetAttributeU32(IR::Attribute::InstanceId),
                                            ir.Imm32(lf_step_rate)));
                } else {
                    ir.SetVectorReg(lf_dst_vreg++, ir.Imm32(0));
                }
            };
            if (lf_input_vgprs > 0) {
                lf_stepped_instance(lf_vs.step_rate_0);
            }
            if (lf_input_vgprs > 1) {
                lf_stepped_instance(lf_vs.step_rate_1);
            }
        }
        // v3: instance index (without the base instance, unless the fetch shader adds it).
        if (lf_input_vgprs > 2) {
            IR::U32 lf_instance_id = ir.GetAttributeU32(IR::Attribute::InstanceId);
            if (lf_base_instance_sgpr != -1) {
                if (!fetch_data || fetch_data->instance_offset_sgpr == -1) {
                    lf_instance_id =
                        ir.ISub(lf_instance_id, ir.GetAttributeU32(IR::Attribute::BaseInstance));
                } else {
                    ASSERT_MSG(fetch_data->instance_offset_sgpr == lf_base_instance_sgpr,
                               "Fetch shader in indirect draw uses wrong base instance");
                }
            }
            ir.SetVectorReg(lf_dst_vreg++, lf_instance_id);
        }
        break;
    }
    case SwStage::Fragment: {
        // Barycentrics (read by the shader only with per-vertex attribute access), then the
        // inputs SPI_PS_INPUT_ADDR allocates, 0 where SPI_PS_INPUT_ENA does not enable them.
        lf_dst_vreg = IterateBarycentrics(runtime_info, [this](u32 lf_vgpr, IR::Attribute lf_attribute,
                                                            u32 lf_comp) {
            if (profile.supports_amd_shader_explicit_vertex_parameter ||
                profile.supports_fragment_shader_barycentric) {
                ir.SetVectorReg(IR::VectorReg(lf_vgpr), ir.GetAttribute(lf_attribute, lf_comp));
            }
        });
        const auto& lf_fs = runtime_info.hw.fs;
        const auto lf_addr = lf_fs.addr_flags;
        const auto lf_en = lf_fs.en_flags;
        const auto lf_input = [&](bool lf_allocated, bool lf_enabled, auto&& lf_value, IR::Value lf_zero) {
            if (!lf_allocated) {
                return;
            }
            if (lf_enabled) {
                ir.SetVectorReg(lf_dst_vreg++, lf_value());
            } else {
                ir.SetVectorReg(lf_dst_vreg++, IR::U32F32{lf_zero});
            }
        };
        const IR::Value lf_zero_f = ir.Imm32(0.0f);
        const IR::Value lf_zero_u = ir.Imm32(0);
        for (u32 lf_i = 0; lf_i < 3; lf_i++) {
            const bool lf_allocated = lf_i == 0 ? lf_addr.pos_x_float_ena
                                   : lf_i == 1 ? lf_addr.pos_y_float_ena
                                            : lf_addr.pos_z_float_ena;
            const bool lf_enabled = lf_i == 0   ? lf_en.pos_x_float_ena
                                 : lf_i == 1 ? lf_en.pos_y_float_ena
                                          : lf_en.pos_z_float_ena;
            lf_input(lf_allocated, lf_enabled,
                  [&] { return ir.GetAttribute(IR::Attribute::FragCoord, lf_i); }, lf_zero_f);
        }
        lf_input(lf_addr.pos_w_float_ena, lf_en.pos_w_float_ena,
              [&] { return ir.FPRecip(ir.GetAttribute(IR::Attribute::FragCoord, 3)); }, lf_zero_f);
        lf_input(lf_addr.front_face_ena, lf_en.front_face_ena, [&] -> IR::U32F32 {
            const IR::U1 lf_front_face = ir.GetAttributeU1(IR::Attribute::IsFrontFace);
            if (lf_fs.front_face_all_bits) {
                return IR::U32{ir.Select(lf_front_face, ir.Imm32(1), ir.Imm32(0))};
            }
            return IR::F32{ir.Select(lf_front_face, ir.Imm32(1.0f), ir.Imm32(-1.0f))};
        }, lf_zero_u);
        lf_input(lf_addr.ancillary_ena, lf_en.ancillary_ena,
              [&] { return ir.GetAttributeU32(IR::Attribute::PackedAncillary); }, lf_zero_u);
        lf_input(lf_addr.sample_coverage_ena, lf_en.sample_coverage_ena, [&] {
            // The sample mask, 0 for helper invocations.
            const u32 lf_num_samples = std::clamp<u32>(lf_fs.num_samples, 1U, 16U);
            IR::U32 lf_coverage = ir.Imm32(1U);
            if (lf_num_samples > 1) {
                const u32 lf_valid_samples = (1U << lf_num_samples) - 1U;
                lf_coverage = ir.BitwiseAnd(ir.GetAttributeU32(IR::Attribute::SampleMask),
                                         ir.Imm32(lf_valid_samples));
            }
            const IR::U1 lf_is_helper = ir.GetAttributeU1(IR::Attribute::IsHelperInvocation);
            return IR::U32{ir.Select(lf_is_helper, ir.Imm32(0U), lf_coverage)};
        }, lf_zero_u);
        break;
    }
    case SwStage::TessellationControl: {
        // v1: patch id within the VGT group [7:0], output control point id [12:8].
        const IR::U32 lf_hull_invocation{ir.GetAttributeU32(IR::Attribute::PackedHullInvocationInfo)};
        ir.SetVectorReg(IR::VectorReg::V1, lf_hull_invocation);
        ir.SetVectorReg(IR::VectorReg::V0, lf_primitive_id());
        if (runtime_info.sw.tcs.offchip_lds_enable) {
            // (Off-chip tessellation not seen yet.)
            const IR::U32 lf_offchip{ir.GetAttributeU32(IR::Attribute::OffChipLdsBase)};
            ir.SetScalarReg(lf_dst_sreg++, lf_offchip);
        }
        const IR::U32 lf_tess_factors{ir.GetAttributeU32(IR::Attribute::TessFactorsBufferBase)};
        ir.SetScalarReg(lf_dst_sreg++, lf_tess_factors);
        break;
    }
    case SwStage::TessellationEval: {
        const IR::U32 lf_eval_u{ir.GetAttribute(IR::Attribute::TessellationEvaluationPointU)};
        const IR::U32 lf_eval_v{ir.GetAttribute(IR::Attribute::TessellationEvaluationPointV)};
        ir.SetVectorReg(IR::VectorReg::V1, lf_eval_v);
        ir.SetVectorReg(IR::VectorReg::V0, lf_eval_u);
        // v2: the patch id within the VGT group, only used in LDS addresses: 0 (see the hull
        // shader transform). v3: the primitive id.
        ir.SetVectorReg(IR::VectorReg::V3, lf_primitive_id());
        ir.SetVectorReg(IR::VectorReg::V2, ir.Imm32(0u));
        break;
    }
    case SwStage::Compute:
        for (u32 lf_i = 0; lf_i < 3; lf_i++) {
            ir.SetVectorReg(lf_dst_vreg++, ir.GetAttributeU32(IR::Attribute::LocalInvocationId, lf_i));
        }
        for (u32 lf_i = 0; lf_i < 3; lf_i++) {
            if (runtime_info.hw.cs.tgid_enable[lf_i]) {
                ir.SetScalarReg(lf_dst_sreg++, ir.GetAttributeU32(IR::Attribute::WorkgroupId, lf_i));
            }
        }
        break;
    case SwStage::Geometry: {
        // One ES vertex offset per input primitive vertex in v0-v6 (up to 6 with adjacency),
        // the primitive id in v2.
        u32 lf_max_vgpr = 0;
        switch (runtime_info.hw.gs.in_primitive) {
        case ::Gcn::PrimitiveType::AdjTriangleList:
        case ::Gcn::PrimitiveType::AdjTriangleStrip:
            lf_max_vgpr = 6;
            break;
        case ::Gcn::PrimitiveType::AdjLineList:
        case ::Gcn::PrimitiveType::AdjLineStrip:
            lf_max_vgpr = 4;
            break;
        case ::Gcn::PrimitiveType::TriangleList:
        case ::Gcn::PrimitiveType::TriangleStrip:
        case ::Gcn::PrimitiveType::RectList:
            lf_max_vgpr = 3;
            break;
        case ::Gcn::PrimitiveType::LineList:
        case ::Gcn::PrimitiveType::LineStrip:
            lf_max_vgpr = 1;
            break;
        default:
            break;
        }
        for (u32 lf_v = 0; lf_v <= lf_max_vgpr; lf_v++) {
            if (lf_v != 2) {
                ir.SetVectorReg(IR::VectorReg(lf_v), ir.Imm32(lf_v < 2 ? lf_v : lf_v - 1));
            }
        }
        ir.SetVectorReg(IR::VectorReg::V2, lf_primitive_id());
        break;
    }
    default:
        UNREACHABLE_MSG("Unknown shader stage");
    }
}


/// S_SWAPPC_B64 to the fetch shader: the vertex attributes it loads become input attributes
/// (converted and swizzled by their V#s) written to its destination VGPRs.
void Translator::EmitFetch(const GcnInst& lf_inst) {
    const auto lf_code_sgpr_base = lf_inst.src[0].code;
    info.has_fetch_shader = true;
    info.fetch_shader_sgpr_base = lf_code_sgpr_base;
    fetch_data = ParseFetchShader(info);
    if (!fetch_data) {
        // The program was checked before it was translated; a guest write between the two, or a
        // pointer that moved. The stage cannot have its vertex inputs: CompileModule drops it
        // (the draw is skipped) instead of caching a stage without them.
        info.fetch_shader_invalid = true;
        static std::atomic<u32> lf_reported{0};
        if (lf_reported.fetch_add(1, std::memory_order_relaxed) < 8) {
            LOG_WARNING(Render_Recompiler,
                        "Shader {:#x}: its fetch shader at user data s[{}] does not decode: the "
                        "draw is skipped",
                        info.pgm_hash, lf_code_sgpr_base);
        }
        return;
    }

    if (EmulatorSettings.IsDumpShaders()) {
        using namespace Common::FS;
        const auto lf_dir = GetUserPath(PathType::ShaderDir) / "dumps";
        std::filesystem::create_directories(lf_dir);
        const IOFile lf_file{lf_dir / fmt::format("vs_{:#018x}.fetch.bin", info.pgm_hash),
                          FileAccessMode::Create};
        lf_file.WriteRaw<u8>(GetFetchShaderCode(info, lf_code_sgpr_base), fetch_data->size);
    }

    for (const auto& lf_attrib : fetch_data->attributes) {
        const IR::Attribute lf_attribute{IR::Attribute::Param0 + lf_attrib.semantic};
        IR::VectorReg lf_dst{lf_attrib.dest_vgpr};
        const auto lf_buffer = lf_attrib.GetSharp(info);
        const auto lf_values =
            ir.CompositeConstruct(ir.GetAttribute(lf_attribute, 0), ir.GetAttribute(lf_attribute, 1),
                                  ir.GetAttribute(lf_attribute, 2), ir.GetAttribute(lf_attribute, 3));
        const auto lf_converted =
            IR::ApplyReadNumberConversionVec4(ir, lf_values, lf_buffer.GetNumberConversion());
        const auto lf_swizzled = ApplySwizzle(ir, lf_converted, lf_buffer.DstSelect());
        for (u32 lf_i = 0; lf_i < 4; lf_i++) {
            ir.SetVectorReg(lf_dst++, IR::F32{ir.CompositeExtract(lf_swizzled, lf_i)});
        }
    }
}

void Translator::LogMissingOpcode(const GcnInst& lf_inst) {
    LOG_ERROR(Render_Recompiler, "Unknown opcode {} ({}, category = {})",
              GcnIsa::NameOf(lf_inst.opcode), u32(lf_inst.opcode), magic_enum::enum_name(lf_inst.category));
    info.translation_failed = true;
}

void Translator::Translate(IR::Block* lf_block, u32 lf_start_pc, IR::Condition lf_cond,
                           std::span<const GcnInst> lf_inst_list) {
    if (lf_inst_list.empty()) {
        return;
    }
    ir = IR::IREmitter{*lf_block, lf_block->begin()};
    pc = lf_start_pc;
    for (const auto& lf_inst : lf_inst_list) {
        pc += lf_inst.length;
        const bool lf_is_swappc = lf_inst.opcode == Opcode::S_SWAPPC_B64;
        if (lf_is_swappc) {
            const bool lf_fetch_stage = info.hw_stage == HwStage::Local ||
                                        info.hw_stage == HwStage::Vertex ||
                                        info.hw_stage == HwStage::Export;
            ASSERT(lf_fetch_stage);
            EmitFetch(lf_inst);
            continue;
        }
        TranslateInstruction(lf_inst);
    }
    if (lf_cond != IR::Condition::True && lf_cond != IR::Condition::False) {
        lf_block->branch_cond = ir.ConditionRef(ir.Condition(lf_cond));
    }
}

void Translator::TranslateInstruction(const GcnInst& lf_inst) {
    switch (lf_inst.category) {
    case InstCategory::DataShare:
        return EmitDataShare(lf_inst);
    case InstCategory::VectorInterpolation:
        return EmitVectorInterpolation(lf_inst);
    case InstCategory::ScalarMemory:
        return EmitScalarMemory(lf_inst);
    case InstCategory::VectorMemory:
        return EmitVectorMemory(lf_inst);
    case InstCategory::Export:
        return EmitExport(lf_inst);
    case InstCategory::FlowControl:
        return EmitFlowControl(lf_inst);
    case InstCategory::ScalarALU:
        return EmitScalarAlu(lf_inst);
    case InstCategory::VectorALU:
        return EmitVectorAlu(lf_inst);
    case InstCategory::DebugProfile:
        return;
    default:
        UNREACHABLE();
    }
}

} // namespace Shader::Gcn
