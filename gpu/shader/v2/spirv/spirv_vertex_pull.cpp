// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2: BB_V2_READY_VERTEX_PULL. A Ready vertex module loads its fetch-shader
// attributes itself through the guest page table, as the fetch shader does on GCN: the V# from
// the user-data table, the element at base + inst_offset + index * stride, the data/number
// format and DST_SEL decoded at run time. The module then declares no vertex inputs and does not
// depend on any V# field, so the CPU binds no vertex buffers and a pipeline needs no vertex
// state (what a precompiled pipeline or a device-generated draw needs too).
//
// The element decoder is the shared ready_typed_element (spirv_ready_typed.cpp), the same one a
// BB_V2_READY_TYPED buffer load calls: this file only forms the attribute's address and its GCN
// structured-buffer bound, and caches one call per pulled attribute.
#include "shader/abi_v2/ready.h"
#include "shader/v2/spirv/spirv_builder.h"

namespace GcnV2::Spirv {

void Builder::DeclareVertexPull() {
    const auto u32_type = T(Basic::U32);
    const auto u64_type = T(Basic::U64);
    const auto b1 = T(Basic::Bool);
    const auto uvec4 = Vec(u32_type, 4);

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

    const auto bits = [&](Sirit::Id value, u32 offset, u32 count) {
        return module_.OpBitFieldUExtract(u32_type, value, ConstU32(offset), ConstU32(count));
    };
    const auto eq = [&](Sirit::Id a, u32 c) { return module_.OpIEqual(b1, a, ConstU32(c)); };

    // The V# fields (Gcn::Buffer): a 40-bit base, STRIDE [29:16] of word 1, NUM_RECORDS.
    const auto stride = bits(v[1], 16, 14);
    const auto records = v[2];
    // The element's own size decides the stride-0 bound; the shared decoder owns the widths.
    const auto widths = ReadyTypedLayoutCall(v[3], override_fmt);
    Sirit::Id total = ConstU32(0);
    for (u32 c = 0; c < 4; ++c) {
        total = module_.OpIAdd(u32_type, total,
                               module_.OpCompositeExtract(u32_type, widths, c));
    }
    const auto dwords = module_.OpShiftRightLogical(
        u32_type, module_.OpIAdd(u32_type, total, ConstU32(31)), ConstU32(5));
    // GCN's structured-buffer range check: an index past NUM_RECORDS (or, with stride 0, an
    // element past NUM_RECORDS bytes) reads zero.
    const auto element_end =
        module_.OpIAdd(u32_type, inst_offset,
                       module_.OpShiftRightLogical(u32_type, total, ConstU32(3)));
    const auto in_range = module_.OpSelect(b1, eq(stride, 0),
                                           module_.OpULessThanEqual(b1, element_end, records),
                                           module_.OpULessThan(b1, index, records));
    const auto readable =
        module_.OpLogicalAnd(b1, in_range, module_.OpINotEqual(b1, dwords, ConstU32(0)));
    const auto byte_offset = module_.OpIAdd(
        u64_type, module_.OpUConvert(u64_type, inst_offset),
        module_.OpIMul(u64_type, module_.OpUConvert(u64_type, index),
                       module_.OpUConvert(u64_type, stride)));
    // DST_SEL as VertexInputValue applies it (the V# word 3 select bits).
    const auto dst_sel = bits(v[3], 0, 12);
    const Sirit::Id element =
        ReadyTypedElement(v, byte_offset, readable, override_fmt, dst_sel, true);
    module_.OpReturnValue(element);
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
