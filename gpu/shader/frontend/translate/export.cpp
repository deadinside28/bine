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

::Gcn::NumberFormat CompressedNumberFormat(ShaderExportFormat format) {
    switch (format) {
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
        UNREACHABLE_MSG("Unimplemented compressed export format {}", static_cast<u32>(format));
    }
}

/// The components an uncompressed 32-bit export format keeps.
u32 ExportedComponents(u32 mask, ShaderExportFormat format) {
    switch (format) {
    case ShaderExportFormat::R_32:
        return mask & 1;
    case ShaderExportFormat::GR_32:
        return mask & 3;
    case ShaderExportFormat::AR_32:
        return mask & 9;
    case ShaderExportFormat::ABGR_32:
        return mask;
    default:
        UNREACHABLE_MSG("Unimplemented uncompressed export format {}", static_cast<u32>(format));
    }
}

bool NeedsUnormFixup(const Profile& profile, const auto& color_buffer) {
    using ::Gcn::DataFormat;
    using ::Gcn::NumberFormat;
    const auto nfmt = color_buffer.num_format;
    const auto dfmt = color_buffer.data_format;
    return profile.needs_unorm_fixup &&
           (nfmt == NumberFormat::Unorm || nfmt == NumberFormat::Snorm ||
            nfmt == NumberFormat::Srgb) &&
           (dfmt == DataFormat::Format8 || dfmt == DataFormat::Format8_8 ||
            dfmt == DataFormat::Format8_8_8_8);
}

} // namespace

/// The four components of an export (empty where not exported): from VGPR pairs of 16-bit
/// values (compressed: src0 = R, G; src1 = B, A) or one VGPR each.
static std::array<IR::F32, 4> ExportComponents(IR::IREmitter& ir, const GcnInst& inst,
                                               ShaderExportFormat format, u32 mask,
                                               bool alpha_in_compressed) {
    std::array<IR::F32, 4> components{};
    const auto& exp = inst.control.exp;
    if (!exp.compr) {
        mask = ExportedComponents(mask, format);
        for (u32 i = 0; i < 4; i++, mask >>= 1) {
            if (mask & 1) {
                components[i] = ir.GetVectorReg<IR::F32>(IR::VectorReg(inst.src[i].code));
            }
        }
        return components;
    }
    const auto num_format = CompressedNumberFormat(format);
    if (exp.en & 1) {
        const IR::Value rg =
            ir.Unpack2x16(num_format, ir.GetVectorReg(IR::VectorReg(inst.src[0].code)));
        components[0] = IR::F32{ir.CompositeExtract(rg, 0)};
        components[1] = IR::F32{ir.CompositeExtract(rg, 1)};
    }
    if ((exp.en >> 2) & 1) {
        const IR::Value ba =
            ir.Unpack2x16(num_format, ir.GetVectorReg(IR::VectorReg(inst.src[1].code)));
        components[2] = IR::F32{ir.CompositeExtract(ba, 0)};
        if (alpha_in_compressed) {
            components[3] = IR::F32{ir.CompositeExtract(ba, 1)};
        }
    }
    return components;
}

void Translator::ExportRenderTarget(const GcnInst& inst) {
    const auto& exp = inst.control.exp;
    const IR::Attribute mrt{exp.target};
    info.mrt_mask |= 1u << static_cast<u8>(mrt);

    // With dual source blending MRT1 is the second source of color buffer 0.
    const u32 mrt_index = static_cast<u32>(mrt) - static_cast<u32>(IR::Attribute::RenderTarget0);
    u32 cb_index = mrt_index;
    if (runtime_info.hw.fs.dual_source_blending && mrt == IR::Attribute::RenderTarget1) {
        cb_index = 0;
    }
    const auto color_buffer = runtime_info.hw.fs.color_buffers[cb_index];
    if (exp.en == 0) {
        return;
    }
    if (AbiV2::Enabled()) {
        // One module for every non-zero export format, swizzle and write conversion: the module
        // carries the choices as specialization constants and the pipeline supplies them from
        // its key. Zero is a different module and writes nothing (as in the compile-time path).
        if (color_buffer.export_format == ShaderExportFormat::Zero) {
            return;
        }
        const u32 format_id = AbiV2::ColorExportFormatSpecId(cb_index);
        std::array<IR::F32, 4> components{};
        if (!exp.compr) {
            for (u32 i = 0; i < 4; ++i) {
                if (exp.en & (1u << i)) {
                    components[i] = ir.GetVectorReg<IR::F32>(IR::VectorReg(inst.src[i].code));
                }
            }
        } else {
            if (exp.en & 1) {
                const auto rg = AbiV2::Unpack2x16Spec(
                    ir, ir.GetVectorReg(IR::VectorReg(inst.src[0].code)), format_id);
                components[0] = rg[0];
                components[1] = rg[1];
            }
            if ((exp.en >> 2) & 1) {
                const auto ba = AbiV2::Unpack2x16Spec(
                    ir, ir.GetVectorReg(IR::VectorReg(inst.src[1].code)), format_id);
                components[2] = ba[0];
                components[3] = ba[1];
            }
        }
        // Hosts whose float to 8-bit unorm rounding is off get a bias.
        const bool unorm_fixup = NeedsUnormFixup(profile, color_buffer);
        const IR::U32 exported = AbiV2::ExportMaskSpec(ir, format_id, exp.en, exp.compr);
        for (u32 i = 0; i < 4; ++i) {
            const u32 swizzle_id = AbiV2::ColorSwizzleSpecId(cb_index, i);
            IR::F32 converted = AbiV2::SelectSwizzle(ir, components, swizzle_id, i);
            converted =
                AbiV2::SelectWriteConversion(ir, converted, AbiV2::ColorConversionSpecId(cb_index));
            if (unorm_fixup) {
                converted = ir.FPSub(converted, ir.Imm32(1.f / 127500.f));
            }
            if (i < 3) {
                converted =
                    AbiV2::SelectSelfScale(ir, converted, AbiV2::ColorSelfScaleSpecId(mrt_index));
            }
            // Several EXP instructions can write one MRT: an export that does not write a
            // component must keep the previous store (exported is the instruction's source mask
            // masked by the format and the swizzle). With format Zero it writes nothing; the
            // merge then keeps the previous value (undefined before any store, as before).
            const IR::U1 present = AbiV2::SelectPresent(ir, swizzle_id, i, exported);
            const IR::F32 previous = ir.GetOutputAttribute(mrt, i);
            const IR::F32 merged = IR::F32{ir.Select(present, converted, previous)};
            ir.SetAttribute(mrt, merged, i);
        }
        return;
    }
    if (color_buffer.export_format == ShaderExportFormat::Zero) {
        return;
    }
    const auto components = ExportComponents(ir, inst, color_buffer.export_format, exp.en, true);
    // Hosts whose float to 8-bit unorm rounding is off get a bias.
    const bool unorm_fixup = NeedsUnormFixup(profile, color_buffer);
    for (u32 i = 0; i < 4; ++i) {
        const IR::F32 component = components[color_buffer.swizzle.Map(i)];
        if (component.IsEmpty()) {
            continue;
        }
        auto converted = ApplyWriteNumberConversion(ir, component, color_buffer.num_conversion);
        if (unorm_fixup) {
            converted = ir.FPSub(converted, ir.Imm32(1.f / 127500.f));
        }
        ir.SetAttribute(mrt, converted, i);
    }
}

void Translator::ExportDepth(const GcnInst& inst) {
    const auto& exp = inst.control.exp;
    if (exp.en == 0) {
        return;
    }
    const auto& fs = runtime_info.hw.fs;
    // (Compressed: no sample mask from the high half of the second pair.)
    const auto components =
        ExportComponents(ir, inst, fs.z_export_format, exp.en & fs.mrtz_mask, false);
    static constexpr std::array MrtzBuiltins = {IR::Attribute::Depth, IR::Attribute::StencilRef,
                                                IR::Attribute::SampleMask, IR::Attribute::Null};
    for (u32 i = 0; i < 4; ++i) {
        if (!components[i].IsEmpty()) {
            ir.SetAttribute(MrtzBuiltins[i], components[i]);
        }
    }
}

void Translator::EmitExport(const GcnInst& inst) {
    // "Valid mask": lanes outside EXEC are discarded.
    if (info.hw_stage == HwStage::Fragment && inst.control.exp.vm) {
        ir.Discard(ir.LogicalNot(ir.GetExec()));
    }
    const IR::Attribute attribute{inst.control.exp.target};
    if (IR::IsMrt(attribute)) {
        return ExportRenderTarget(inst);
    }
    if (attribute == IR::Attribute::Depth) {
        return ExportDepth(inst);
    }
    ASSERT_MSG(!inst.control.exp.compr, "Compressed exports only supported for render targets");
    const bool tess_emulated_primitive =
        info.sw_stage == SwStage::Vertex && runtime_info.sw.vs.tess_emulated_primitive;
    u32 mask = inst.control.exp.en;
    for (u32 i = 0; i < 4; i++, mask >>= 1) {
        if ((mask & 1) == 0) {
            continue;
        }
        const auto value = ir.GetVectorReg<IR::F32>(IR::VectorReg(inst.src[i].code));
        if (IsPosition(attribute)) {
            IR::ExportPosition(ir, runtime_info.hw.vs, tess_emulated_primitive, attribute, i,
                               value);
        } else {
            ir.SetAttribute(attribute, value, i);
        }
    }
}

} // namespace Shader::Gcn
