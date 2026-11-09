// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// EXP: render target exports (unpacked from 16-bit pairs when compressed, masked by the export
// format, swizzled to the color buffer's component order and converted), depth/stencil/sample
// mask exports, positions (with clip/cull distances) and parameters.
#include "shader/abi_v2/spec_constants.h"
#include "shader/abi_v2/spec_export.h"
#include "shader/frontend/translate/translate.h"
#include "shader/ir/position.h"
#include "shader/ir/reinterpret.h"
#include "shader/profile.h"
#include "shader/runtime_info.h"

namespace Shader::Gcn {

namespace {

using ::Gcn::ShaderExportFormat;

::Gcn::NumberFormat CompressedNumberFormat(ShaderExportFormat bine_format) {
    switch (bine_format) {
    case ShaderExportFormat::ABGR_FP16:
        return ::Gcn::NumberFormat::Float;
    case ShaderExportFormat::ABGR_UNORM16:
        return ::Gcn::NumberFormat::Unorm;
    case ShaderExportFormat::ABGR_SNORM16:
        return ::Gcn::NumberFormat::Snorm;
    case ShaderExportFormat::ABGR_UINT16:
        return ::Gcn::NumberFormat::Uint;
    case ShaderExportFormat::ABGR_SINT16:
        return ::Gcn::NumberFormat::Sint;
    default:
        UNREACHABLE_MSG("Unimplemented compressed export format {}", static_cast<u32>(bine_format));
    }
}

/// The components an uncompressed 32-bit export format keeps.
u32 ExportedComponents(u32 bine_mask, ShaderExportFormat bine_format) {
    switch (bine_format) {
    case ShaderExportFormat::R_32:
        return bine_mask & 1;
    case ShaderExportFormat::GR_32:
        return bine_mask & 3;
    case ShaderExportFormat::AR_32:
        return bine_mask & 9;
    case ShaderExportFormat::ABGR_32:
        return bine_mask;
    default:
        UNREACHABLE_MSG("Unimplemented uncompressed export format {}", static_cast<u32>(bine_format));
    }
}

bool NeedsUnormFixup(const Profile& bine_profile, const auto& bine_colorBuffer) {
    using ::Gcn::DataFormat;
    using ::Gcn::NumberFormat;
    const auto bine_nfmt = bine_colorBuffer.num_format;
    const auto bine_dfmt = bine_colorBuffer.data_format;
    return bine_profile.needs_unorm_fixup &&
           (bine_nfmt == NumberFormat::Unorm || bine_nfmt == NumberFormat::Snorm ||
            bine_nfmt == NumberFormat::Srgb) &&
           (bine_dfmt == DataFormat::Format8 || bine_dfmt == DataFormat::Format8_8 ||
            bine_dfmt == DataFormat::Format8_8_8_8);
}

} // namespace

/// The four components of an export (empty where not exported): from VGPR pairs of 16-bit
/// values (compressed: src0 = R, G; src1 = B, A) or one VGPR each.
static std::array<IR::F32, 4> ExportComponents(IR::IREmitter& bine_ir, const GcnInst& bine_inst,
                                               ShaderExportFormat bine_format, u32 bine_mask,
                                               bool bine_alphaInCompressed) {
    std::array<IR::F32, 4> bine_components{};
    const auto& bine_exp = bine_inst.control.exp;
    if (!bine_exp.compr) {
        bine_mask = ExportedComponents(bine_mask, bine_format);
        for (u32 bine_i = 0; bine_i < 4; bine_i++, bine_mask >>= 1) {
            if (bine_mask & 1) {
                bine_components[bine_i] = bine_ir.GetVectorReg<IR::F32>(IR::VectorReg(bine_inst.src[bine_i].code));
            }
        }
        return bine_components;
    }
    const auto bine_numFormat = CompressedNumberFormat(bine_format);
    if (bine_exp.en & 1) {
        const IR::Value bine_rg =
            bine_ir.Unpack2x16(bine_numFormat, bine_ir.GetVectorReg(IR::VectorReg(bine_inst.src[0].code)));
        bine_components[0] = IR::F32{bine_ir.CompositeExtract(bine_rg, 0)};
        bine_components[1] = IR::F32{bine_ir.CompositeExtract(bine_rg, 1)};
    }
    if ((bine_exp.en >> 2) & 1) {
        const IR::Value bine_ba =
            bine_ir.Unpack2x16(bine_numFormat, bine_ir.GetVectorReg(IR::VectorReg(bine_inst.src[1].code)));
        bine_components[2] = IR::F32{bine_ir.CompositeExtract(bine_ba, 0)};
        if (bine_alphaInCompressed) {
            bine_components[3] = IR::F32{bine_ir.CompositeExtract(bine_ba, 1)};
        }
    }
    return bine_components;
}

void Translator::ExportRenderTarget(const GcnInst& bine_inst) {
    const auto& bine_exp = bine_inst.control.exp;
    const IR::Attribute bine_mrt{bine_exp.target};
    info.mrt_mask |= 1u << static_cast<u8>(bine_mrt);

    // With dual source blending MRT1 is the second source of color buffer 0.
    const u32 bine_mrtIndex = static_cast<u32>(bine_mrt) - static_cast<u32>(IR::Attribute::RenderTarget0);
    u32 bine_cbIndex = bine_mrtIndex;
    if (runtime_info.hw.fs.dual_source_blending && bine_mrt == IR::Attribute::RenderTarget1) {
        bine_cbIndex = 0;
    }
    const auto bine_colorBuffer = runtime_info.hw.fs.color_buffers[bine_cbIndex];
    if (bine_exp.en == 0) {
        return;
    }
    if (AbiV2::Enabled()) {
        // One module for every non-zero export format, swizzle and write conversion: the module
        // carries the choices as specialization constants and the pipeline supplies them from
        // its key. Zero is a different module and writes nothing (as in the compile-time path).
        if (bine_colorBuffer.export_format == ShaderExportFormat::Zero) {
            return;
        }
        const u32 bine_formatId = AbiV2::ColorExportFormatSpecId(bine_cbIndex);
        std::array<IR::F32, 4> bine_components{};
        if (!bine_exp.compr) {
            for (u32 bine_i = 0; bine_i < 4; ++bine_i) {
                if (bine_exp.en & (1u << bine_i)) {
                    bine_components[bine_i] = ir.GetVectorReg<IR::F32>(IR::VectorReg(bine_inst.src[bine_i].code));
                }
            }
        } else {
            if (bine_exp.en & 1) {
                const auto bine_rg = AbiV2::Unpack2x16Spec(
                    ir, ir.GetVectorReg(IR::VectorReg(bine_inst.src[0].code)), bine_formatId);
                bine_components[0] = bine_rg[0];
                bine_components[1] = bine_rg[1];
            }
            if ((bine_exp.en >> 2) & 1) {
                const auto bine_ba = AbiV2::Unpack2x16Spec(
                    ir, ir.GetVectorReg(IR::VectorReg(bine_inst.src[1].code)), bine_formatId);
                bine_components[2] = bine_ba[0];
                bine_components[3] = bine_ba[1];
            }
        }
        // Hosts whose float to 8-bit unorm rounding is off get a bias.
        const bool bine_unormFixup = NeedsUnormFixup(profile, bine_colorBuffer);
        const IR::U32 bine_exported = AbiV2::ExportMaskSpec(ir, bine_formatId, bine_exp.en, bine_exp.compr);
        for (u32 bine_i = 0; bine_i < 4; ++bine_i) {
            const u32 bine_swizzleId = AbiV2::ColorSwizzleSpecId(bine_cbIndex, bine_i);
            IR::F32 bine_converted = AbiV2::SelectSwizzle(ir, bine_components, bine_swizzleId, bine_i);
            bine_converted =
                AbiV2::SelectWriteConversion(ir, bine_converted, AbiV2::ColorConversionSpecId(bine_cbIndex));
            if (bine_unormFixup) {
                bine_converted = ir.FPSub(bine_converted, ir.Imm32(1.f / 127500.f));
            }
            if (bine_i < 3) {
                bine_converted =
                    AbiV2::SelectSelfScale(ir, bine_converted, AbiV2::ColorSelfScaleSpecId(bine_mrtIndex));
            }
            // Several EXP instructions can write one MRT: an export that does not write a
            // component must keep the previous store (exported is the instruction's source mask
            // masked by the format and the swizzle). With format Zero it writes nothing; the
            // merge then keeps the previous value (undefined before any store, as before).
            const IR::U1 bine_present = AbiV2::SelectPresent(ir, bine_swizzleId, bine_i, bine_exported);
            const IR::F32 bine_previous = ir.GetOutputAttribute(bine_mrt, bine_i);
            const IR::F32 bine_merged = IR::F32{ir.Select(bine_present, bine_converted, bine_previous)};
            ir.SetAttribute(bine_mrt, bine_merged, bine_i);
        }
        return;
    }
    if (bine_colorBuffer.export_format == ShaderExportFormat::Zero) {
        return;
    }
    const auto bine_components = ExportComponents(ir, bine_inst, bine_colorBuffer.export_format, bine_exp.en, true);
    // Hosts whose float to 8-bit unorm rounding is off get a bias.
    const bool bine_unormFixup = NeedsUnormFixup(profile, bine_colorBuffer);
    for (u32 bine_i = 0; bine_i < 4; ++bine_i) {
        const IR::F32 bine_component = bine_components[bine_colorBuffer.swizzle.Map(bine_i)];
        if (bine_component.IsEmpty()) {
            continue;
        }
        auto bine_converted = ApplyWriteNumberConversion(ir, bine_component, bine_colorBuffer.num_conversion);
        if (bine_unormFixup) {
            bine_converted = ir.FPSub(bine_converted, ir.Imm32(1.f / 127500.f));
        }
        ir.SetAttribute(bine_mrt, bine_converted, bine_i);
    }
}

void Translator::ExportDepth(const GcnInst& bine_inst) {
    const auto& bine_exp = bine_inst.control.exp;
    if (bine_exp.en == 0) {
        return;
    }
    const auto& bine_fs = runtime_info.hw.fs;
    // (Compressed: no sample mask from the high half of the second pair.)
    const auto bine_components =
        ExportComponents(ir, bine_inst, bine_fs.z_export_format, bine_exp.en & bine_fs.mrtz_mask, false);
    static constexpr auto bine_mrtzBuiltins = std::to_array<IR::Attribute>(
        {IR::Attribute::Depth, IR::Attribute::StencilRef, IR::Attribute::SampleMask,
         IR::Attribute::Null});
    for (u32 bine_i = 0; bine_i < 4U; ++bine_i) {
        if (!bine_components[bine_i].IsEmpty()) {
            ir.SetAttribute(bine_mrtzBuiltins[bine_i], bine_components[bine_i]);
        }
    }
}

void Translator::EmitExport(const GcnInst& bine_inst) {
    // "Valid mask": lanes outside EXEC are discarded.
    if (info.hw_stage == HwStage::Fragment && bine_inst.control.exp.vm) {
        ir.Discard(ir.LogicalNot(ir.GetExec()));
    }
    const IR::Attribute bine_attribute{bine_inst.control.exp.target};
    if (IR::IsMrt(bine_attribute)) {
        return ExportRenderTarget(bine_inst);
    }
    if (bine_attribute == IR::Attribute::Depth) {
        return ExportDepth(bine_inst);
    }
    ASSERT_MSG(!bine_inst.control.exp.compr, "Compressed exports only supported for render targets");
    const bool bine_tessEmulatedPrimitive =
        info.sw_stage == SwStage::Vertex && runtime_info.sw.vs.tess_emulated_primitive;
    u32 bine_mask = bine_inst.control.exp.en;
    for (u32 bine_i = 0; bine_i < 4; bine_i++, bine_mask >>= 1) {
        if ((bine_mask & 1) == 0) {
            continue;
        }
        const auto bine_value = ir.GetVectorReg<IR::F32>(IR::VectorReg(bine_inst.src[bine_i].code));
        if (IsPosition(bine_attribute)) {
            IR::ExportPosition(ir, runtime_info.hw.vs, bine_tessEmulatedPrimitive, bine_attribute, bine_i,
                               bine_value);
        } else {
            ir.SetAttribute(bine_attribute, bine_value, bine_i);
        }
    }
}

} // namespace Shader::Gcn
