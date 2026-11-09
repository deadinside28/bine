// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// VINTRP: attribute interpolation. Normally the host interpolates (P1 is dropped, P2 reads the
// attribute and records the qualifier its barycentric VGPR stands for). Hosts that need it
// interpolate manually from the per-vertex values; V_INTERP_MOV reads one vertex's value (with
// explicit vertex parameters or barycentric support), or the flat value.
#include "shader/frontend/translate/translate.h"
#include "shader/profile.h"

namespace Shader::Gcn {

namespace {

using Interpolation = Info::Interpolation;

Interpolation InterpolationOf(IR::Attribute bine_barycentrics) {
    switch (bine_barycentrics) {
    case IR::Attribute::BaryCoordSmoothSample:
        return {Qualifier::Smooth, Qualifier::Sample};
    case IR::Attribute::BaryCoordSmoothCentroid:
    [[fallthrough]];
        return {Qualifier::Smooth, Qualifier::Centroid};
    case IR::Attribute::BaryCoordPullModel:
    case IR::Attribute::BaryCoordSmooth:
    [[fallthrough]];
        return {Qualifier::Smooth, Qualifier::None};
    case IR::Attribute::BaryCoordNoPerspSample:
        return {Qualifier::NoPerspective, Qualifier::Sample};
    case IR::Attribute::BaryCoordNoPerspCentroid:
    [[fallthrough]];
        return {Qualifier::NoPerspective, Qualifier::Centroid};
    case IR::Attribute::BaryCoordNoPersp:
        return {Qualifier::NoPerspective, Qualifier::None};
    default:
        UNREACHABLE_MSG("Unhandled barycentric attribute {}", NameOf(bine_barycentrics));
    }
}

/// The values of inputs the vertex shader does not write (SPI_PS_INPUT_CNTL default).
constexpr std::array DefaultValues = {
    std::array{0.f, 0.f, 0.f, 0.f},
    std::array{0.f, 0.f, 0.f, 1.f},
    std::array{1.f, 1.f, 1.f, 0.f},
    std::array{1.f, 1.f, 1.f, 1.f},
};

} // namespace

void Translator::EmitVectorInterpolation(const GcnInst& bine_inst) {
    switch (bine_inst.opcode) {
    case Opcode::V_INTERP_P1_F32:
        return V_INTERP_P1_F32(bine_inst);
    case Opcode::V_INTERP_P2_F32:
        return V_INTERP_P2_F32(bine_inst);
    case Opcode::V_INTERP_MOV_F32:
        return V_INTERP_MOV_F32(bine_inst);
    default:
        LogMissingOpcode(bine_inst);
    }
}

/// VDST = (P1 - P0) * I + P0 (manual interpolation only).
void Translator::V_INTERP_P1_F32(const GcnInst& bine_inst) {
    if (!profile.needs_manual_interpolation) {
        return;
    }
    const u32 bine_index = bine_inst.control.vintrp.attr;
    if (runtime_info.hw.fs.inputs[bine_index].IsDefault()) {
        return;
    }
    const IR::Attribute bine_attribute = IR::Attribute::Param0 + bine_index;
    const u32 bine_chan = bine_inst.control.vintrp.chan;
    const IR::F32 bine_p0 = ir.GetAttribute(bine_attribute, bine_chan, 0);
    const IR::F32 bine_p1 = ir.GetAttribute(bine_attribute, bine_chan, 1);
    const IR::F32 bine_i = GetSrc<IR::F32>(bine_inst.src[0]);
    SetDst(bine_inst.dst[0], ir.FPFma(ir.FPSub(bine_p1, bine_p0), bine_i, bine_p0));
}

/// VDST = (P2 - P0) * J + VDST, or the host-interpolated attribute.
void Translator::V_INTERP_P2_F32(const GcnInst& bine_inst) {
    const u32 bine_index = bine_inst.control.vintrp.attr;
    const IR::Attribute bine_attribute = IR::Attribute::Param0 + bine_index;
    const u32 bine_chan = bine_inst.control.vintrp.chan;
    const auto& bine_input = runtime_info.hw.fs.inputs[bine_index];
    auto& bine_interp = info.fs_interpolation[bine_index];
    if (bine_input.IsDefault()) {
        SetDst(bine_inst.dst[0], ir.Imm32(DefaultValues[bine_input.default_value][bine_chan]));
        return;
    }
    ASSERT(!bine_input.is_flat);
    if (!profile.needs_manual_interpolation) {
        bine_interp = InterpolationOf(vgpr_to_interp[bine_inst.src[0].code]);
        SetDst(bine_inst.dst[0], ir.GetAttribute(bine_attribute, bine_chan));
        return;
    }
    const IR::F32 bine_p0 = ir.GetAttribute(bine_attribute, bine_chan, 0);
    const IR::F32 bine_p2 = ir.GetAttribute(bine_attribute, bine_chan, 2);
    const IR::F32 bine_j = GetSrc<IR::F32>(bine_inst.src[0]);
    const IR::F32 bine_result = ir.FPFma(ir.FPSub(bine_p2, bine_p0), bine_j, GetSrc<IR::F32>(bine_inst.dst[0]));
    bine_interp.primary = Qualifier::PerVertex;
    SetDst(bine_inst.dst[0], bine_result);
}

/// One vertex's value: selector 0 = P10, 1 = P20 (relative to P0), 2 = P0.
void Translator::V_INTERP_MOV_F32(const GcnInst& bine_inst) {
    const u32 bine_index = bine_inst.control.vintrp.attr;
    const IR::Attribute bine_attribute = IR::Attribute::Param0 + bine_index;
    const u32 bine_chan = bine_inst.control.vintrp.chan;
    const auto& bine_input = runtime_info.hw.fs.inputs[bine_index];
    auto& bine_interp = info.fs_interpolation[bine_index];
    const u32 bine_select = bine_inst.src[0].code;
    ASSERT_MSG(bine_select < 3, "Invalid V_INTERP_MOV_F32 selector {}", bine_select);
    const bool bine_perVertex = profile.supports_amd_shader_explicit_vertex_parameter ||
                            profile.supports_fragment_shader_barycentric;
    ASSERT(bine_input.is_flat || bine_select == 2 || bine_perVertex);
    if (!bine_perVertex) {
        bine_interp.primary = Qualifier::Flat;
        SetDst(bine_inst.dst[0], ir.GetAttribute(bine_attribute, bine_chan));
        return;
    }
    bine_interp.primary = Qualifier::PerVertex;
    IR::F32 bine_result = ir.GetAttribute(bine_attribute, bine_chan, (bine_select + 1) % 3);
    if (bine_select != 2 && !bine_input.IsPassthrough()) {
        const IR::F32 bine_p0 = ir.GetAttribute(bine_attribute, bine_chan, 0);
        bine_result = ir.FPSub(bine_result, bine_p0);
    }
    SetDst(bine_inst.dst[0], bine_result);
}

} // namespace Shader::Gcn
