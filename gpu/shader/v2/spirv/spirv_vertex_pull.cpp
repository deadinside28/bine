// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2: BB_V2_READY_VERTEX_PULL. A Ready vertex module loads its fetch-shader
// attributes itself through the guest page table, as the fetch shader does on GCN: the V# from
// the user-data table, the element at base + inst_offset + index * stride, the data/number
// format and DST_SEL decoded at run time. The module then declares no vertex inputs and does not
// depend on any V# field, so the CPU binds no vertex buffers and a pipeline needs no vertex
// state (what a precompiled pipeline or a device-generated draw needs too).
//
// Formats: the data formats the formatted-load path lays out (8, 16, 8_8, 32, 16_16, 10_11_11,
// 2_10_10_10, 8_8_8_8, 32_32, 16_16_16_16, 32_32_32, 32_32_32_32) and the number formats unorm,
// snorm, uscaled, sscaled, uint, sint and float. The CPU pulls a draw only while its V#s use
// these (V2VertexPull::Eligible); this decoder handles exactly that set.
#include "shader/abi_v2/ready.h"
#include "shader/v2/spirv/spirv_builder.h"

namespace GcnV2::Spirv {

namespace {
/// Component bit widths per GCN buffer data format, X in the low byte (X at the low bits of the
/// element, as LayoutOf in spirv_buffer_format.cpp). 0 for formats outside the pulled set.
constexpr u32 PackedWidths(u32 dfmt) {
    switch (dfmt) {
    case 1: return 0x00000008u;  // 8
    case 2: return 0x00000010u;  // 16
    case 3: return 0x00000808u;  // 8_8
    case 4: return 0x00000020u;  // 32
    case 5: return 0x00001010u;  // 16_16
    case 6: return 0x000A0B0Bu;  // 10_11_11: x 11, y 11, z 10
    case 9: return 0x020A0A0Au;  // 2_10_10_10: x 10, y 10, z 10, w 2
    case 10: return 0x08080808u; // 8_8_8_8
    case 11: return 0x00002020u; // 32_32
    case 12: return 0x10101010u; // 16_16_16_16
    case 13: return 0x00202020u; // 32_32_32
    case 14: return 0x20202020u; // 32_32_32_32
    default: return 0;
    }
}
} // namespace

void Builder::DeclareVertexPull() {
    const auto u32_type = T(Basic::U32);
    const auto i32_type = T(Basic::I32);
    const auto u64_type = T(Basic::U64);
    const auto f32_type = T(Basic::F32);
    const auto b1 = T(Basic::Bool);
    const auto uvec4 = Vec(u32_type, 4);
    const auto fn_u32_ptr = Ptr(spv::StorageClass::Function, u32_type);

    // uvec4 vertex_pull(v0, v1, v2, v3, index, inst_offset, format_override)
    std::vector<Sirit::Id> param_types(7, u32_type);
    const auto fn_type = module_.TypeFunction(uvec4, param_types);
    vertex_pull_fn_ = module_.OpFunction(uvec4, spv::FunctionControlMask::MaskNone, fn_type);
    module_.Name(vertex_pull_fn_, "ready_vertex_pull");
    std::array<Sirit::Id, 4> v{};
    for (auto& word : v) {
        word = module_.OpFunctionParameter(u32_type);
    }
    const auto index = module_.OpFunctionParameter(u32_type);
    const auto inst_offset = module_.OpFunctionParameter(u32_type);
    const auto override_fmt = module_.OpFunctionParameter(u32_type);
    module_.AddLabel(module_.OpLabel());
    std::array<Sirit::Id, 4> dword_vars{};
    for (auto& var : dword_vars) {
        var = module_.AddLocalVariable(fn_u32_ptr, spv::StorageClass::Function);
    }
    const auto hi_var = module_.AddLocalVariable(fn_u32_ptr, spv::StorageClass::Function);
    for (const auto& var : dword_vars) {
        module_.OpStore(var, ConstU32(0));
    }

    const auto bits = [&](Sirit::Id value, u32 offset, u32 count) {
        return module_.OpBitFieldUExtract(u32_type, value, ConstU32(offset), ConstU32(count));
    };
    const auto select_u32 = [&](Sirit::Id cond, Sirit::Id a, Sirit::Id b) {
        return module_.OpSelect(u32_type, cond, a, b);
    };
    const auto eq = [&](Sirit::Id a, u32 c) { return module_.OpIEqual(b1, a, ConstU32(c)); };

    // The V# fields (Gcn::Buffer): a 40-bit base as ReadyLoad reads it, STRIDE [29:16] of
    // word 1, NUM_RECORDS, DST_SEL_X..W [11:0], NUM_FORMAT [14:12] and DATA_FORMAT [18:15].
    const auto stride = bits(v[1], 16, 14);
    const auto records = v[2];
    const auto has_override = module_.OpINotEqual(b1, override_fmt, ConstU32(0));
    const auto dfmt = select_u32(has_override, bits(override_fmt, 0, 8), bits(v[3], 15, 4));
    const auto nfmt = select_u32(has_override, bits(override_fmt, 8, 8), bits(v[3], 12, 3));

    Sirit::Id widths = ConstU32(0);
    for (u32 format = 1; format < 16; ++format) {
        if (const u32 packed = PackedWidths(format); packed != 0) {
            widths = select_u32(eq(dfmt, format), ConstU32(packed), widths);
        }
    }
    std::array<Sirit::Id, 4> width{};
    std::array<Sirit::Id, 4> offset{};
    Sirit::Id total = ConstU32(0);
    for (u32 c = 0; c < 4; ++c) {
        width[c] = bits(widths, c * 8, 8);
        offset[c] = total;
        total = module_.OpIAdd(u32_type, total, width[c]);
    }
    const auto dwords = module_.OpShiftRightLogical(u32_type, module_.OpIAdd(u32_type, total,
                                                    ConstU32(31)), ConstU32(5));
    // GCN's structured-buffer range check: an index past NUM_RECORDS (or, with stride 0, an
    // element past NUM_RECORDS bytes) reads zero.
    const auto element_end = module_.OpIAdd(u32_type, inst_offset,
                                            module_.OpShiftRightLogical(u32_type, total, ConstU32(3)));
    const auto in_range = module_.OpSelect(b1, eq(stride, 0),
        module_.OpULessThanEqual(b1, element_end, records), module_.OpULessThan(b1, index, records));
    const auto readable = module_.OpLogicalAnd(b1, in_range, module_.OpINotEqual(b1, dwords,
                                                                                ConstU32(0)));
    const auto base = module_.OpIAdd(u64_type,
        module_.OpIAdd(u64_type, ReadyPointer(v[0], bits(v[1], 0, 8)),
                       module_.OpUConvert(u64_type, inst_offset)),
        module_.OpIMul(u64_type, module_.OpUConvert(u64_type, index),
                       module_.OpUConvert(u64_type, stride)));

    // One dword of the element, unaligned when the element is (8- and 16-bit formats): the
    // second aligned read translates its own page.
    const auto read_dword = [&](Sirit::Id address) {
        const auto aligned = module_.OpBitwiseAnd(u64_type, address, ConstU64(~u64{3}));
        const auto shift = module_.OpIMul(u32_type, module_.OpBitwiseAnd(u32_type,
            module_.OpUConvert(u32_type, address), ConstU32(3)), ConstU32(8));
        const auto low = module_.OpFunctionCall(u32_type, ready_read_fn_, aligned);
        module_.OpStore(hi_var, ConstU32(0));
        const auto unaligned = module_.OpINotEqual(b1, shift, ConstU32(0));
        const auto then_label = module_.OpLabel();
        const auto merge_label = module_.OpLabel();
        module_.OpSelectionMerge(merge_label, spv::SelectionControlMask::MaskNone);
        module_.OpBranchConditional(unaligned, then_label, merge_label);
        module_.AddLabel(then_label);
        module_.OpStore(hi_var, module_.OpFunctionCall(u32_type, ready_read_fn_,
            module_.OpIAdd(u64_type, aligned, ConstU64(4))));
        module_.OpBranch(merge_label);
        module_.AddLabel(merge_label);
        const auto high = module_.OpLoad(u32_type, hi_var);
        const auto combined = module_.OpBitwiseOr(u32_type,
            module_.OpShiftRightLogical(u32_type, low, shift),
            module_.OpShiftLeftLogical(u32_type, high,
                                       module_.OpISub(u32_type, ConstU32(32), shift)));
        return select_u32(unaligned, combined, low);
    };
    // Nested selections: dword i is read only when the element has it.
    std::array<Sirit::Id, 4> merges{};
    for (u32 i = 0; i < 4; ++i) {
        const auto cond = i == 0 ? readable
                                 : module_.OpUGreaterThan(b1, dwords, ConstU32(i));
        const auto then_label = module_.OpLabel();
        merges[i] = module_.OpLabel();
        module_.OpSelectionMerge(merges[i], spv::SelectionControlMask::MaskNone);
        module_.OpBranchConditional(cond, then_label, merges[i]);
        module_.AddLabel(then_label);
        module_.OpStore(dword_vars[i],
                        read_dword(module_.OpIAdd(u64_type, base, ConstU64(u64(i) * 4))));
    }
    for (u32 i = 4; i-- > 0;) {
        module_.OpBranch(merges[i]);
        module_.AddLabel(merges[i]);
    }
    std::array<Sirit::Id, 4> d{};
    for (u32 i = 0; i < 4; ++i) {
        d[i] = module_.OpLoad(u32_type, dword_vars[i]);
    }

    const auto as_bits = [&](Sirit::Id f) { return module_.OpBitcast(u32_type, f); };
    // A packed small float (10_11_11 with the float number format): 5 exponent bits, no sign.
    const auto small_float = [&](Sirit::Id raw, u32 mantissa) {
        const auto e = module_.OpShiftRightLogical(u32_type, raw, ConstU32(mantissa));
        const auto m = module_.OpBitwiseAnd(u32_type, raw, ConstU32((1u << mantissa) - 1));
        const auto m_shift = module_.OpShiftLeftLogical(u32_type, m, ConstU32(23 - mantissa));
        const auto normal = module_.OpBitwiseOr(u32_type,
            module_.OpShiftLeftLogical(u32_type, module_.OpIAdd(u32_type, e, ConstU32(112)),
                                       ConstU32(23)), m_shift);
        const auto denormal = as_bits(module_.OpFMul(f32_type, module_.OpConvertUToF(f32_type, m),
            ConstF32(1.0f / float(1u << (14 + mantissa)))));
        const auto special = module_.OpBitwiseOr(u32_type, ConstU32(0x7F800000u), m_shift);
        return select_u32(eq(e, 0), denormal, select_u32(eq(e, 31), special, normal));
    };
    const auto int_class = module_.OpLogicalOr(b1, eq(nfmt, 4),
        module_.OpLogicalOr(b1, eq(nfmt, 5), module_.OpLogicalAnd(b1, eq(nfmt, 7), eq(dfmt, 1))));

    std::array<Sirit::Id, 4> comp{};
    for (u32 c = 0; c < 4; ++c) {
        const auto w = width[c];
        const auto dword_index = module_.OpShiftRightLogical(u32_type, offset[c], ConstU32(5));
        const auto shift = module_.OpBitwiseAnd(u32_type, offset[c], ConstU32(31));
        Sirit::Id source = d[0];
        for (u32 i = 1; i < 4; ++i) {
            source = select_u32(eq(dword_index, i), d[i], source);
        }
        const auto full = module_.OpUGreaterThanEqual(b1, w, ConstU32(32));
        const auto safe_w = select_u32(full, ConstU32(31), select_u32(eq(w, 0), ConstU32(1), w));
        const auto mask = select_u32(full, ConstU32(~0u),
            module_.OpISub(u32_type, module_.OpShiftLeftLogical(u32_type, ConstU32(1), safe_w),
                           ConstU32(1)));
        const auto raw = module_.OpBitwiseAnd(u32_type,
                                              module_.OpShiftRightLogical(u32_type, source, shift),
                                              mask);
        const auto pad = select_u32(full, ConstU32(0), module_.OpISub(u32_type, ConstU32(32), safe_w));
        const auto sext_i = module_.OpShiftRightArithmetic(i32_type,
            module_.OpBitcast(i32_type, module_.OpShiftLeftLogical(u32_type, raw, pad)), pad);
        const auto sext = module_.OpBitcast(u32_type, sext_i);
        const auto raw_f = module_.OpConvertUToF(f32_type, raw);
        const auto sext_f = module_.OpConvertSToF(f32_type, sext_i);
        const auto unorm = as_bits(module_.OpFDiv(f32_type, raw_f,
                                                  module_.OpConvertUToF(f32_type, mask)));
        const auto snorm_max = module_.OpConvertUToF(f32_type,
            module_.OpShiftRightLogical(u32_type, mask, ConstU32(1)));
        const auto snorm = as_bits(module_.OpFMax(f32_type,
            module_.OpFDiv(f32_type, sext_f, snorm_max), ConstF32(-1.0f)));
        const auto half = as_bits(module_.OpCompositeExtract(f32_type,
            module_.OpUnpackHalf2x16(Vec(f32_type, 2), raw), 0));
        const auto float_value = select_u32(eq(w, 16), half,
            select_u32(eq(w, 11), small_float(raw, 6),
                       select_u32(eq(w, 10), small_float(raw, 5), raw)));
        Sirit::Id value = raw; // uint, and the 8-bit "float" passing its bits as uint
        value = select_u32(eq(nfmt, 0), unorm, value);
        value = select_u32(eq(nfmt, 1), snorm, value);
        value = select_u32(eq(nfmt, 2), as_bits(raw_f), value);
        value = select_u32(eq(nfmt, 3), as_bits(sext_f), value);
        value = select_u32(eq(nfmt, 5), sext, value);
        value = select_u32(module_.OpLogicalAnd(b1, eq(nfmt, 7), module_.OpINotEqual(b1, w,
                                                                                     ConstU32(8))),
                           float_value, value);
        // A component the format lacks reads as Vulkan's default (0, 0, 0, 1).
        const auto absent = c == 3 ? select_u32(int_class, ConstU32(1), ConstU32(0x3F800000u))
                                   : ConstU32(0);
        comp[c] = select_u32(eq(w, 0), absent, value);
    }
    // DST_SEL as VertexInputValue applies it: 0/2/3 zero, 1 the float one, 4..7 a component.
    std::array<Sirit::Id, 4> out{};
    for (u32 k = 0; k < 4; ++k) {
        const auto sel = bits(v[3], 3 * k, 3);
        Sirit::Id value = ConstU32(0);
        value = select_u32(eq(sel, 1), ConstU32(0x3F800000u), value);
        for (u32 c = 0; c < 4; ++c) {
            value = select_u32(eq(sel, 4 + c), comp[c], value);
        }
        out[k] = value;
    }
    module_.OpReturnValue(module_.OpCompositeConstruct(uvec4, out[0], out[1], out[2], out[3]));
    module_.OpFunctionEnd();
}

Sirit::Id Builder::PulledVertexComponent(u32 attribute, u32 component) {
    const auto u32_type = T(Basic::U32);
    const auto u64_type = T(Basic::U64);
    Sirit::Id& cached = pulled_values_[attribute];
    if (cached.value == 0) {
        const auto& a = vertex_->pulled[attribute];
        // The fetch shader's S_LOAD of the V#: a 48-bit table pointer in the user-data pair.
        const auto table = module_.OpBitwiseAnd(u64_type,
            ReadyPointer(UserDataWord(a.sgpr_base), UserDataWord(a.sgpr_base + 1u)),
            ConstU64(0xFFFFFFFFFFFFull));
        std::array<Sirit::Id, 4> words{};
        for (u32 i = 0; i < 4; ++i) {
            words[i] = module_.OpFunctionCall(u32_type, ready_read_fn_,
                module_.OpIAdd(u64_type, table, ConstU64(u64(a.dword_offset) * 4 + i * 4)));
        }
        // The index the vertex input binding would use: gl_VertexIndex for per-vertex data;
        // per-instance data advances every `step rate` instances from the first instance
        // (VK_EXT_vertex_attribute_divisor, as the old pipeline's divisor state).
        Sirit::Id index{};
        const u32 divisor = a.instance_data == 1 ? vertex_->step_rate_0
                            : a.instance_data == 2 ? vertex_->step_rate_1 : 1u;
        if (a.instance_data == 0) {
            index = VertexBuiltin(spv::BuiltIn::VertexIndex);
        } else if (divisor == 1) {
            index = VertexBuiltin(spv::BuiltIn::InstanceIndex);
        } else {
            const auto first = VertexBuiltin(spv::BuiltIn::BaseInstance);
            const auto relative = module_.OpISub(u32_type,
                                                 VertexBuiltin(spv::BuiltIn::InstanceIndex), first);
            index = divisor == 0 ? first
                                 : module_.OpIAdd(u32_type, first,
                                                  module_.OpUDiv(u32_type, relative,
                                                                 ConstU32(divisor)));
        }
        const u32 override_fmt = a.data_format != 0 ? u32(a.data_format) | (u32(a.num_format) << 8)
                                                    : 0u;
        cached = module_.OpFunctionCall(Vec(u32_type, 4), vertex_pull_fn_, words[0], words[1],
                                        words[2], words[3], index, ConstU32(a.inst_offset),
                                        ConstU32(override_fmt));
    }
    return NoteType(module_.OpCompositeExtract(u32_type, cached, component), u32_type);
}

} // namespace GcnV2::Spirv
