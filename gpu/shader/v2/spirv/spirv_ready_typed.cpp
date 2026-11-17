// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2: the runtime typed-buffer decoder of the Ready modules. A Ready module
// binds no V# descriptors, so the element's data/number format and destination select must be
// decoded from the raw descriptor the shader carries (or from the instruction's own format, as
// TBUFFER_LOAD_FORMAT_* carries it). The same emitted decoder serves BB_V2_READY_TYPED buffer
// loads (spirv_buffer_format.cpp) and BB_V2_READY_VERTEX_PULL (spirv_vertex_pull.cpp): the two
// paths differ only in how they bound the element and form its address, never in what a format
// means. Formats outside PackedWidths read as zero (the callers refuse them at admission).
//
// The formats are the ones the v2 formatted-load path lowers: 8, 16, 8_8, 32, 16_16, 10_11_11,
// 11_11_10, 10_10_10_2, 2_10_10_10, 8_8_8_8, 32_32, 16_16_16_16, 32_32_32, 32_32_32_32, with
// the number formats unorm, snorm, uscaled, sscaled, uint, sint and (where the data format has
// one) float. The component values are the packed bits a GCN typed read writes to its VGPRs.
#include "shader/v2/spirv/spirv_builder.h"

namespace GcnV2::Spirv {

namespace {
/// Component bit widths per GCN buffer data format, X in the low byte (X at the low bits of the
/// element, as LayoutOf in spirv_buffer_format.cpp). 0 for formats outside the decoded set.
/// raw 11_11_10 and 10_10_10_2 keep the widths of their Vulkan remaps; the caller passes the
/// remapped DST_SEL the old path applies to them.
constexpr u32 PackedWidths(u32 dfmt) {
    switch (dfmt) {
    case 1: return 0x00000008u;  // 8
    case 2: return 0x00000010u;  // 16
    case 3: return 0x00000808u;  // 8_8
    case 4: return 0x00000020u;  // 32
    case 5: return 0x00001010u;  // 16_16
    case 6: return 0x000A0B0Bu;  // 10_11_11: x 11, y 11, z 10
    case 7: return 0x000A0B0Bu;  // 11_11_10 (Vulkan 10_11_11's reversed order)
    case 8: return 0x020A0A0Au;  // 10_10_10_2 (Vulkan 2_10_10_10's reversed order)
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

bool Builder::NeedsReadyTyped() const {
    if (stage_ == Stage::Vertex && vertex_ != nullptr && !vertex_->pulled.empty()) {
        return true;
    }
    for (const auto& mem : program_.mem) {
        if ((mem.flags & Ir::MemTyped) != 0 && mem.kind == Ir::MemKind::BufferLoad) {
            return true;
        }
    }
    return false;
}

void Builder::DeclareReadyTyped() {
    const auto u32_type = T(Basic::U32);
    const auto u64_type = T(Basic::U64);
    const auto i32_type = T(Basic::I32);
    const auto f32_type = T(Basic::F32);
    const auto b1 = T(Basic::Bool);
    const auto uvec4 = Vec(u32_type, 4);
    const auto bits = [&](Sirit::Id value, u32 offset, u32 count) {
        return module_.OpBitFieldUExtract(u32_type, value, ConstU32(offset), ConstU32(count));
    };
    const auto select_u32 = [&](Sirit::Id cond, Sirit::Id a, Sirit::Id b) {
        return module_.OpSelect(u32_type, cond, a, b);
    };
    const auto eq = [&](Sirit::Id a, u32 c) { return module_.OpIEqual(b1, a, ConstU32(c)); };

    // uvec4 ready_typed_layout(v3, override_fmt): the component bit widths of the effective
    // format. `override_fmt` is a typed instruction's dfmt/nfmt (low/high byte); zero means the
    // format is the V#'s own word 3.
    {
        const auto fn_type = module_.TypeFunction(uvec4, u32_type, u32_type);
        ready_typed_layout_fn_ =
            module_.OpFunction(uvec4, spv::FunctionControlMask::MaskNone, fn_type);
        module_.Name(ready_typed_layout_fn_, "ready_typed_layout");
        const auto v3 = module_.OpFunctionParameter(u32_type);
        const auto override_fmt = module_.OpFunctionParameter(u32_type);
        module_.AddLabel(module_.OpLabel());
        const auto has_override = module_.OpINotEqual(b1, override_fmt, ConstU32(0));
        const auto dfmt =
            select_u32(has_override, bits(override_fmt, 0, 8), bits(v3, 15, 4));
        Sirit::Id widths = ConstU32(0);
        for (u32 format = 1; format < 16; ++format) {
            if (const u32 packed = PackedWidths(format); packed != 0) {
                widths = select_u32(eq(dfmt, format), ConstU32(packed), widths);
            }
        }
        std::array<Sirit::Id, 4> width{};
        for (u32 c = 0; c < 4; ++c) {
            width[c] = bits(widths, c * 8, 8);
        }
        module_.OpReturnValue(module_.OpCompositeConstruct(uvec4, width[0], width[1], width[2],
                                                           width[3]));
        module_.OpFunctionEnd();
    }

    // uvec4 ready_typed_element(v0, v1, v2, v3, byte_offset, readable, override_fmt, dst_sel,
    //                           vertex_defaults)
    // Reads the format's element at the V# base + byte_offset through the page table and decodes
    // it: the number format per component, then DST_SEL. `readable` (the caller's GCN bounds
    // check) gates every read, so an out-of-range element is all zero. `vertex_defaults` selects
    // the missing-W value: the vertex input's (0, 0, 0, 1) versus a typed read's zero.
    {
        const std::vector<Sirit::Id> param_types{u32_type, u32_type, u32_type, u32_type, u64_type,
                                                 b1,       u32_type, u32_type, b1};
        const auto fn_type = module_.TypeFunction(uvec4, param_types);
        ready_typed_element_fn_ =
            module_.OpFunction(uvec4, spv::FunctionControlMask::MaskNone, fn_type);
        module_.Name(ready_typed_element_fn_, "ready_typed_element");
        std::array<Sirit::Id, 4> v{};
        for (auto& word : v) {
            word = module_.OpFunctionParameter(u32_type);
        }
        const auto offset = module_.OpFunctionParameter(u64_type);
        const auto readable = module_.OpFunctionParameter(b1);
        const auto override_fmt = module_.OpFunctionParameter(u32_type);
        const auto dst_sel = module_.OpFunctionParameter(u32_type);
        const auto vertex_defaults = module_.OpFunctionParameter(b1);
        module_.AddLabel(module_.OpLabel());

        const auto fn_u32_ptr = Ptr(spv::StorageClass::Function, u32_type);
        const auto vec4_type = Vec(u32_type, 4);
        // BB_V2_READY_TYPED_FAST: the element is at most 16 bytes, so one 16-byte-aligned chunk
        // holds it unless it starts late in a chunk. Read the chunk(s) once behind the caller's
        // range check and take the element's dwords from that window; the per-dword reader was
        // up to eight dependent reads, each with its own selection.
        const bool fast = ready_->typed_fast && ready_->ReadsRealData() &&
                          ready_read_vec_fn_.value != 0;
        std::array<Sirit::Id, 4> dword_vars{};
        Sirit::Id hi_var{};
        Sirit::Id vec0_var{};
        Sirit::Id vec1_var{};
        if (fast) {
            const auto fn_vec_ptr = Ptr(spv::StorageClass::Function, vec4_type);
            vec0_var = module_.AddLocalVariable(fn_vec_ptr, spv::StorageClass::Function);
            vec1_var = module_.AddLocalVariable(fn_vec_ptr, spv::StorageClass::Function);
            const std::vector<Sirit::Id> zeros(4, ConstU32(0));
            const auto zero_vec = module_.ConstantComposite(vec4_type, zeros);
            module_.OpStore(vec0_var, zero_vec);
            module_.OpStore(vec1_var, zero_vec);
        } else {
            for (auto& var : dword_vars) {
                var = module_.AddLocalVariable(fn_u32_ptr, spv::StorageClass::Function);
            }
            hi_var = module_.AddLocalVariable(fn_u32_ptr, spv::StorageClass::Function);
            for (const auto& var : dword_vars) {
                module_.OpStore(var, ConstU32(0));
            }
            module_.OpStore(hi_var, ConstU32(0));
        }

        const auto has_override = module_.OpINotEqual(b1, override_fmt, ConstU32(0));
        const auto dfmt = select_u32(has_override, bits(override_fmt, 0, 8), bits(v[3], 15, 4));
        const auto nfmt = select_u32(has_override, bits(override_fmt, 8, 8), bits(v[3], 12, 3));

        const auto layout = module_.OpFunctionCall(uvec4, ready_typed_layout_fn_, v[3],
                                                   override_fmt);
        std::array<Sirit::Id, 4> width{};
        std::array<Sirit::Id, 4> component_offset{};
        Sirit::Id total = ConstU32(0);
        for (u32 c = 0; c < 4; ++c) {
            width[c] = module_.OpCompositeExtract(u32_type, layout, c);
            component_offset[c] = total;
            total = module_.OpIAdd(u32_type, total, width[c]);
        }
        const auto dwords = module_.OpShiftRightLogical(
            u32_type, module_.OpIAdd(u32_type, total, ConstU32(31)), ConstU32(5));
        const auto base = module_.OpIAdd(u64_type, ReadyPointer(v[0], bits(v[1], 0, 8)), offset);

        // One 16-byte-aligned chunk of the element (two when it starts past the last 16 bytes the
        // element needs): the window holds every dword the element can touch. `readable` gates
        // both reads, so an out-of-range element is all zero. The second read's condition is a
        // uniform branch for a typed buffer load (V# base plus the instruction's offset); a
        // pulled vertex takes the branch per vertex.
        const auto read_window = [&] {
            const auto chunk = module_.OpBitwiseAnd(u64_type, base, ConstU64(~u64{15}));
            const auto low = module_.OpIMul(
                u32_type,
                module_.OpUConvert(u32_type,
                                   module_.OpBitwiseAnd(u64_type, base, ConstU64(15))),
                ConstU32(8));
            const auto crosses = module_.OpUGreaterThan(
                b1, module_.OpIAdd(u32_type, low, total), ConstU32(128));
            const auto read_label = module_.OpLabel();
            const auto guard_merge = module_.OpLabel();
            module_.OpSelectionMerge(guard_merge, spv::SelectionControlMask::MaskNone);
            module_.OpBranchConditional(readable, read_label, guard_merge);
            module_.AddLabel(read_label);
            module_.OpStore(vec0_var, ReadyReadVec(chunk));
            const auto next_label = module_.OpLabel();
            const auto next_merge = module_.OpLabel();
            module_.OpSelectionMerge(next_merge, spv::SelectionControlMask::MaskNone);
            module_.OpBranchConditional(crosses, next_label, next_merge);
            module_.AddLabel(next_label);
            module_.OpStore(vec1_var, ReadyReadVec(module_.OpIAdd(u64_type, chunk,
                                                                 ConstU64(16))));
            module_.OpBranch(next_merge);
            module_.AddLabel(next_merge);
            module_.OpBranch(guard_merge);
            module_.AddLabel(guard_merge);
            const auto low_vec = module_.OpLoad(vec4_type, vec0_var);
            const auto high_vec = module_.OpLoad(vec4_type, vec1_var);
            std::array<Sirit::Id, 8> window{};
            for (u32 k = 0; k < 4; ++k) {
                window[k] = module_.OpCompositeExtract(u32_type, low_vec, k);
                window[4 + k] = module_.OpCompositeExtract(u32_type, high_vec, k);
            }
            // dword `i` of the element is bits [32i, 32i+32) of the window at its chunk offset:
            // the dword at (element & 15) / 4 plus i, funneled by the byte offset.
            const auto q = module_.OpBitwiseAnd(
                u32_type,
                module_.OpShiftRightLogical(
                    u32_type, module_.OpUConvert(u32_type, base), ConstU32(2)),
                ConstU32(3));
            const auto shift = module_.OpBitwiseAnd(u32_type, low, ConstU32(31));
            const auto aligned = eq(shift, 0);
            const auto back = module_.OpBitwiseAnd(
                u32_type, module_.OpISub(u32_type, ConstU32(32), shift), ConstU32(31));
            const auto pick = [&](u32 k) {
                Sirit::Id value = window[k];
                for (u32 j = 1; j < 4; ++j) {
                    value = select_u32(eq(q, j), window[k + j], value);
                }
                return value;
            };
            std::array<Sirit::Id, 4> words{};
            for (u32 i = 0; i < 4; ++i) {
                const auto lo = pick(i);
                const auto hi = pick(i + 1);
                const auto joined = module_.OpBitwiseOr(
                    u32_type, module_.OpShiftRightLogical(u32_type, lo, shift),
                    module_.OpShiftLeftLogical(u32_type, hi, back));
                words[i] = select_u32(aligned, lo, joined);
            }
            return words;
        };
        // One dword of the element, unaligned when the element is (8- and 16-bit formats): the
        // second aligned read translates its own page.
        const auto read_dword = [&](Sirit::Id address) {
            const auto aligned = module_.OpBitwiseAnd(u64_type, address, ConstU64(~u64{3}));
            const auto shift = module_.OpIMul(
                u32_type,
                module_.OpBitwiseAnd(u32_type, module_.OpUConvert(u32_type, address), ConstU32(3)),
                ConstU32(8));
            const auto low = module_.OpFunctionCall(u32_type, ready_read_fn_, aligned);
            module_.OpStore(hi_var, ConstU32(0));
            const auto unaligned = module_.OpINotEqual(b1, shift, ConstU32(0));
            const auto then_label = module_.OpLabel();
            const auto merge_label = module_.OpLabel();
            module_.OpSelectionMerge(merge_label, spv::SelectionControlMask::MaskNone);
            module_.OpBranchConditional(unaligned, then_label, merge_label);
            module_.AddLabel(then_label);
            module_.OpStore(hi_var, module_.OpFunctionCall(
                                        u32_type, ready_read_fn_,
                                        module_.OpIAdd(u64_type, aligned, ConstU64(4))));
            module_.OpBranch(merge_label);
            module_.AddLabel(merge_label);
            const auto high = module_.OpLoad(u32_type, hi_var);
            const auto combined = module_.OpBitwiseOr(
                u32_type, module_.OpShiftRightLogical(u32_type, low, shift),
                module_.OpShiftLeftLogical(
                    u32_type, high, module_.OpISub(u32_type, ConstU32(32), shift)));
            return select_u32(unaligned, combined, low);
        };
        std::array<Sirit::Id, 4> d{};
        if (fast) {
            d = read_window();
        } else {
            // Nested selections: dword i is read only when the element is readable and has it.
            std::array<Sirit::Id, 4> merges{};
            for (u32 i = 0; i < 4; ++i) {
                const auto has_dword = i == 0
                                           ? readable
                                           : module_.OpLogicalAnd(
                                                 b1, readable,
                                                 module_.OpUGreaterThan(b1, dwords,
                                                                        ConstU32(i)));
                const auto then_label = module_.OpLabel();
                merges[i] = module_.OpLabel();
                module_.OpSelectionMerge(merges[i], spv::SelectionControlMask::MaskNone);
                module_.OpBranchConditional(has_dword, then_label, merges[i]);
                module_.AddLabel(then_label);
                module_.OpStore(dword_vars[i],
                                read_dword(module_.OpIAdd(u64_type, base, ConstU64(u64(i) * 4))));
            }
            for (u32 i = 4; i-- > 0;) {
                module_.OpBranch(merges[i]);
                module_.AddLabel(merges[i]);
            }
            for (u32 i = 0; i < 4; ++i) {
                d[i] = module_.OpLoad(u32_type, dword_vars[i]);
            }
        }

        const auto as_bits = [&](Sirit::Id f) { return module_.OpBitcast(u32_type, f); };
        // A packed small float (10_11_11 with the float number format): 5 exponent bits, no sign.
        const auto small_float = [&](Sirit::Id raw, u32 mantissa) {
            const auto e = module_.OpShiftRightLogical(u32_type, raw, ConstU32(mantissa));
            const auto m = module_.OpBitwiseAnd(u32_type, raw, ConstU32((1u << mantissa) - 1));
            const auto m_shift =
                module_.OpShiftLeftLogical(u32_type, m, ConstU32(23 - mantissa));
            const auto normal = module_.OpBitwiseOr(
                u32_type,
                module_.OpShiftLeftLogical(u32_type,
                                           module_.OpIAdd(u32_type, e, ConstU32(112)),
                                           ConstU32(23)),
                m_shift);
            const auto denormal = as_bits(module_.OpFMul(
                f32_type, module_.OpConvertUToF(f32_type, m),
                ConstF32(1.0f / float(1u << (14 + mantissa)))));
            const auto special = module_.OpBitwiseOr(u32_type, ConstU32(0x7F800000u), m_shift);
            return select_u32(eq(e, 0), denormal,
                              select_u32(eq(e, 31), special, normal));
        };
        const auto int_class = module_.OpLogicalOr(
            b1, eq(nfmt, 4),
            module_.OpLogicalOr(b1, eq(nfmt, 5),
                                module_.OpLogicalAnd(b1, eq(nfmt, 7), eq(dfmt, 1))));

        std::array<Sirit::Id, 4> comp{};
        for (u32 c = 0; c < 4; ++c) {
            const auto w = width[c];
            const auto dword_index =
                module_.OpShiftRightLogical(u32_type, component_offset[c], ConstU32(5));
            const auto shift =
                module_.OpBitwiseAnd(u32_type, component_offset[c], ConstU32(31));
            Sirit::Id source = d[0];
            for (u32 i = 1; i < 4; ++i) {
                source = select_u32(eq(dword_index, i), d[i], source);
            }
            const auto full = module_.OpUGreaterThanEqual(b1, w, ConstU32(32));
            const auto safe_w =
                select_u32(full, ConstU32(31), select_u32(eq(w, 0), ConstU32(1), w));
            const auto mask = select_u32(
                full, ConstU32(~0u),
                module_.OpISub(u32_type,
                               module_.OpShiftLeftLogical(u32_type, ConstU32(1), safe_w),
                               ConstU32(1)));
            const auto raw = module_.OpBitwiseAnd(
                u32_type, module_.OpShiftRightLogical(u32_type, source, shift), mask);
            const auto pad = select_u32(full, ConstU32(0),
                                        module_.OpISub(u32_type, ConstU32(32), safe_w));
            const auto sext_i = module_.OpShiftRightArithmetic(
                i32_type,
                module_.OpBitcast(i32_type,
                                  module_.OpShiftLeftLogical(u32_type, raw, pad)),
                pad);
            const auto sext = module_.OpBitcast(u32_type, sext_i);
            const auto raw_f = module_.OpConvertUToF(f32_type, raw);
            const auto sext_f = module_.OpConvertSToF(f32_type, sext_i);
            const auto unorm = as_bits(module_.OpFDiv(
                f32_type, raw_f, module_.OpConvertUToF(f32_type, mask)));
            const auto snorm_max = module_.OpConvertUToF(
                f32_type, module_.OpShiftRightLogical(u32_type, mask, ConstU32(1)));
            const auto snorm = as_bits(module_.OpFMax(
                f32_type, module_.OpFDiv(f32_type, sext_f, snorm_max), ConstF32(-1.0f)));
            const auto half = as_bits(module_.OpCompositeExtract(
                f32_type, module_.OpUnpackHalf2x16(Vec(f32_type, 2), raw), 0));
            const auto float_value =
                select_u32(eq(w, 16), half,
                           select_u32(eq(w, 11), small_float(raw, 6),
                                      select_u32(eq(w, 10), small_float(raw, 5), raw)));
            Sirit::Id value = raw; // uint, and the 8-bit "float" passing its bits as uint
            value = select_u32(eq(nfmt, 0), unorm, value);
            value = select_u32(eq(nfmt, 1), snorm, value);
            value = select_u32(eq(nfmt, 2), as_bits(raw_f), value);
            value = select_u32(eq(nfmt, 3), as_bits(sext_f), value);
            value = select_u32(eq(nfmt, 5), sext, value);
            value = select_u32(
                module_.OpLogicalAnd(b1, eq(nfmt, 7),
                                     module_.OpINotEqual(b1, w, ConstU32(8))),
                float_value, value);
            // A component the format lacks reads as zero for a typed read; the vertex input's
            // default is (0, 0, 0, 1) (an integer 1 for the integer classes).
            const auto absent_w = select_u32(
                vertex_defaults,
                select_u32(int_class, ConstU32(1), ConstU32(0x3F800000u)), ConstU32(0));
            const auto absent = c == 3 ? absent_w : ConstU32(0);
            comp[c] = select_u32(eq(w, 0), absent, value);
        }
        // DST_SEL: 0/2/3 zero, 1 the float one, 4..7 a component.
        std::array<Sirit::Id, 4> out{};
        for (u32 k = 0; k < 4; ++k) {
            const auto sel = bits(dst_sel, 3 * k, 3);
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
}

Sirit::Id Builder::ReadyTypedLayoutCall(Sirit::Id v3, Sirit::Id override_fmt) {
    if (ready_typed_layout_fn_.value == 0) {
        Fail("ready_typed", "typed layout decoder not declared");
        return {};
    }
    return module_.OpFunctionCall(Vec(T(Basic::U32), 4), ready_typed_layout_fn_, v3,
                                  override_fmt);
}

Sirit::Id Builder::ReadyTypedElement(const std::array<Sirit::Id, 4>& sharp, Sirit::Id offset,
                                     Sirit::Id readable, Sirit::Id override_fmt,
                                     Sirit::Id dst_sel, bool vertex_defaults) {
    if (ready_typed_element_fn_.value == 0) {
        Fail("ready_typed", "typed element decoder not declared");
        return {};
    }
    return module_.OpFunctionCall(Vec(T(Basic::U32), 4), ready_typed_element_fn_, sharp[0],
                                  sharp[1], sharp[2], sharp[3], offset, readable, override_fmt,
                                  dst_sel, ConstBool(vertex_defaults));
}

bool ReadyTypedFormatDecodable(const Plan::BufferFormat& format) {
    if (!Plan::FormatSupported(format)) {
        return false;
    }
    // MTBUF's nfmt field is three bits, so only 0..7 occur. 6 (SnormNz) is remapped to Sint by
    // FormatSupported but the runtime decoder does not sign-extend it; it stays on the old path.
    if (format.raw_nfmt == 6) {
        return false;
    }
    switch (format.num_conversion) {
    case Gcn::NumberConversion::None:
    case Gcn::NumberConversion::UintToUscaled:
    case Gcn::NumberConversion::SintToSscaled:
    case Gcn::NumberConversion::Uint32ToUnorm:
        return true;
    default:
        return false;
    }
}

Sirit::Id Builder::ReadyTypedLoad(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                  const Plan::BufferFormat& format, u32 element_bytes) {
    const auto u32_type = T(Basic::U32);
    const auto u64_type = T(Basic::U64);
    const auto b1 = T(Basic::Bool);
    const u32 slot = plan_.node_slots[inst.imm];
    if (slot == Plan::NoSlot || slot >= plan_.resources.size()) {
        Fail("ready_dynamic", "typed load has no V# plan slot");
        return {};
    }
    if (mem.resource_arg == Ir::NoArg || mem.resource_arg + 4u > inst.args.size()) {
        Fail("ready_descriptor", "typed load has no four-word V# operand");
        return {};
    }
    // As ReadyLoad: the V# operands are the SSA values the instruction carries (a nested SRT
    // chain is already dereferenced), the 40-bit base, STRIDE and the GCN size.
    const auto d0 = AsU32(Value(inst.args[mem.resource_arg]));
    const auto d1 = AsU32(Value(inst.args[mem.resource_arg + 1]));
    const auto records = AsU32(Value(inst.args[mem.resource_arg + 2]));
    const auto d3 = AsU32(Value(inst.args[mem.resource_arg + 3]));
    const auto stride = module_.OpBitFieldUExtract(u32_type, d1, ConstU32(16), ConstU32(14));
    const auto size = module_.OpSelect(u32_type, module_.OpIEqual(b1, stride, ConstU32(0)),
                                       records,
                                       module_.OpIMul(u32_type, records, stride));
    // The byte address is the one the formatted path forms: the instruction offset, soffset,
    // offen/addr64 and index*stride over the V# base (BufferAddress).
    const auto offset = BufferAddress(inst, mem);
    const auto in_range = module_.OpULessThanEqual(
        b1,
        module_.OpIAdd(u64_type, module_.OpUConvert(u64_type, offset), ConstU64(element_bytes)),
        module_.OpUConvert(u64_type, size));
    const u32 swizzle = u32(format.swizzle.array[0]) | (u32(format.swizzle.array[1]) << 3) |
                        (u32(format.swizzle.array[2]) << 6) |
                        (u32(format.swizzle.array[3]) << 9);
    const auto override_fmt = ConstU32(u32(format.raw_dfmt) | (u32(format.raw_nfmt) << 8));
    return ReadyTypedElement({d0, d1, records, d3}, module_.OpUConvert(u64_type, offset),
                             in_range, override_fmt, ConstU32(swizzle), false);
}

} // namespace GcnV2::Spirv
