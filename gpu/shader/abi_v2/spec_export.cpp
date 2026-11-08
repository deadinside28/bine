// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shader/abi_v2/spec_export.h"

#include <utility>

#include "gcn/regs_shader.h"
#include "shader/ir/reinterpret.h"

namespace Shader::AbiV2 {

IR::F32 SelectSwizzle(IR::IREmitter& ir, const std::array<IR::F32, 4>& components,
                      u32 spec_id, u32 destination) {
    const IR::U32 selector = ir.SpecConstantU32(spec_id);
    const auto zero = ir.Imm32(0.0f);
    // Selectors 0/1 (constants) map to the destination itself, as CompMapping::Map did; only
    // 4..7 select a source component.
    IR::F32 result = components[destination].IsEmpty() ? zero : components[destination];
    for (u32 source = 0; source < components.size(); ++source) {
        const IR::F32 value = components[source].IsEmpty() ? zero : components[source];
        result = IR::F32{ir.Select(ir.IEqual(selector, ir.Imm32(4 + source)), value, result)};
    }
    return result;
}

IR::U32 ExportMaskSpec(IR::IREmitter& ir, u32 format_spec_id, u32 exported, bool compressed) {
    if (compressed) {
        // A compressed export writes whole 16-bit pairs: R,G or B,A. A Zero format writes
        // nothing, as in the compile-time path.
        const u32 pairs = ((exported & 1) ? 0x3u : 0u) | ((exported & 4) ? 0xCu : 0u);
        const IR::U32 format = ir.SpecConstantU32(format_spec_id);
        return IR::U32{ir.Select(
            ir.IEqual(format, ir.Imm32(u32(::Gcn::ShaderExportFormat::Zero))), ir.Imm32(0u),
            ir.Imm32(pairs))};
    }
    const IR::U32 format = ir.SpecConstantU32(format_spec_id);
    IR::U32 mask = ir.Imm32(0u);
    static constexpr std::array cases{
        std::pair{u32(::Gcn::ShaderExportFormat::R_32), 0x1u},
        std::pair{u32(::Gcn::ShaderExportFormat::GR_32), 0x3u},
        std::pair{u32(::Gcn::ShaderExportFormat::AR_32), 0x9u},
        std::pair{u32(::Gcn::ShaderExportFormat::ABGR_32), 0xFu},
    };
    for (const auto& [format_value, components] : cases) {
        mask = IR::U32{ir.Select(ir.IEqual(format, ir.Imm32(format_value)),
                                 ir.Imm32(components), mask)};
    }
    return IR::U32{ir.BitwiseAnd(ir.Imm32(exported), mask)};
}

IR::U1 SelectPresent(IR::IREmitter& ir, u32 swizzle_spec_id, u32 destination,
                     const IR::U32& exported) {
    const IR::U32 selector = ir.SpecConstantU32(swizzle_spec_id);
    const auto has = [&](u32 source) {
        return ir.INotEqual(
            IR::U32{ir.BitwiseAnd(exported, ir.Imm32(1u << source))}, ir.Imm32(0u));
    };
    IR::U1 present = has(destination);
    for (u32 source = 0; source < 4; ++source) {
        present =
            IR::U1{ir.Select(ir.IEqual(selector, ir.Imm32(4 + source)), has(source), present)};
    }
    return present;
}

IR::F32 SelectWriteConversion(IR::IREmitter& ir, const IR::F32& value, u32 spec_id) {
    const IR::U32 conversion = ir.SpecConstantU32(spec_id);
    IR::F32 result = value;
    for (u32 c = 1; c <= u32(::Gcn::NumberConversion::Uint32ToUnorm); ++c) {
        const IR::F32 converted =
            IR::ApplyWriteNumberConversion(ir, value, ::Gcn::NumberConversion(c));
        result = IR::F32{ir.Select(ir.IEqual(conversion, ir.Imm32(c)), converted, result)};
    }
    return result;
}

IR::F32 SelectSelfScale(IR::IREmitter& ir, const IR::F32& value, u32 spec_id) {
    const IR::U32 scale = ir.SpecConstantU32(spec_id);
    return IR::F32{
        ir.Select(ir.INotEqual(scale, ir.Imm32(0)), ir.FPMul(value, value), value)};
}

std::array<IR::F32, 2> Unpack2x16Spec(IR::IREmitter& ir, const IR::U32& value, u32 spec_id) {
    const IR::U32 format = ir.SpecConstantU32(spec_id);
    // IR::Select works on scalars; select each component of the pair (a vector select is not an
    // IR type).
    const auto extract = [&](const IR::Value& pair, u32 component) {
        return IR::F32{ir.CompositeExtract(pair, component)};
    };
    IR::Value base = ir.Unpack2x16(::Gcn::NumberFormat::Float, value);
    IR::F32 x = extract(base, 0);
    IR::F32 y = extract(base, 1);
    static constexpr std::array cases{
        std::pair{u32(::Gcn::ShaderExportFormat::ABGR_FP16), ::Gcn::NumberFormat::Float},
        std::pair{u32(::Gcn::ShaderExportFormat::ABGR_UNORM16), ::Gcn::NumberFormat::Unorm},
        std::pair{u32(::Gcn::ShaderExportFormat::ABGR_SNORM16), ::Gcn::NumberFormat::Snorm},
        std::pair{u32(::Gcn::ShaderExportFormat::ABGR_UINT16), ::Gcn::NumberFormat::Uint},
        std::pair{u32(::Gcn::ShaderExportFormat::ABGR_SINT16), ::Gcn::NumberFormat::Sint},
    };
    for (const auto& [format_value, number_format] : cases) {
        const IR::U1 selected = ir.IEqual(format, ir.Imm32(format_value));
        const IR::Value pair = ir.Unpack2x16(number_format, value);
        x = IR::F32{ir.Select(selected, extract(pair, 0), x)};
        y = IR::F32{ir.Select(selected, extract(pair, 1), y)};
    }
    return {x, y};
}

} // namespace Shader::AbiV2
