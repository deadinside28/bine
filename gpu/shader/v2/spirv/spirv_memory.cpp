// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bbport translator v2, step 5: typed memory, EXP and VINTRP. Buffers are storage buffers at
// their plan slot; the V# base is the binding base, so the shader address is the GCN in-buffer
// offset (element offset, voffset, soffset and index*stride). Images use a separate sampled image
// and sampler variable per plan slot, as the plan keeps them separate.
#include <algorithm>
#include <array>
#include <bit>
#include <string_view>

#include "shader/v2/host.h"
#include "shader/v2/spirv/spirv_builder.h"

namespace GcnV2::Spirv {

namespace {

bool AccessWordsEnabled() {
    if (const auto fn = GetShaderHostCallbacks().access_words) {
        return fn();
    }
    return false;
}

bool ExportF16DirectEnabled() {
    if (const auto fn = GetShaderHostCallbacks().export_f16_direct) {
        return fn();
    }
    return false;
}

[[nodiscard]] bool IsStorageImageUsage(const Core::ResourceBindingDesc& resource) noexcept {
    return (resource.usage_mask & (Core::UsageStore | Core::UsageAtomic)) != 0;
}

[[nodiscard]] u32 ImageSpatialDimensions(const Core::ResourceBindingDesc* res) noexcept {
    if (res == nullptr) {
        return 2;
    }
    switch (res->dim) {
    case Core::ImageDim::Dim1D:
        return 1;
    case Core::ImageDim::Dim2D:
        return 2;
    case Core::ImageDim::Dim3D:
        return 3;
    }
    return 2;
}

[[nodiscard]] u32 ImageCoordinateCount(const Core::ResourceBindingDesc* res) noexcept {
    if (res == nullptr) {
        return 2;
    }
    switch (res->dim) {
    case Core::ImageDim::Dim1D:
        return res->arrayed ? 2u : 1u;
    case Core::ImageDim::Dim2D:
        return res->arrayed ? 3u : 2u;
    case Core::ImageDim::Dim3D:
        return 3u;
    }
    return 2;
}

[[nodiscard]] u32 ImageModifierWords(u32 mods, const Core::ResourceBindingDesc* res) noexcept {
    u32 words = 0;
    words += (mods & Ir::ImageModBit(Ir::ImageModOffset)) != 0 ? 1u : 0u;
    words += (mods & Ir::ImageModBit(Ir::ImageModLodBias)) != 0 ? 1u : 0u;
    words += (mods & Ir::ImageModBit(Ir::ImageModPcf)) != 0 ? 1u : 0u;
    if ((mods & (Ir::ImageModBit(Ir::ImageModDerivative) |
                 Ir::ImageModBit(Ir::ImageModCoarseDerivative))) != 0) {
        words += 2u * ImageSpatialDimensions(res);
    }
    return words;
}

[[nodiscard]] std::array<Core::ComponentSwizzle, 4> InvertSwizzle(
    const std::array<Core::ComponentSwizzle, 4>& mapping) noexcept {
    std::array<Core::ComponentSwizzle, 4> inv{
        Core::ComponentSwizzle::Zero,
        Core::ComponentSwizzle::Zero,
        Core::ComponentSwizzle::Zero,
        Core::ComponentSwizzle::Zero,
    };
    for (u32 dst = 0; dst < 4; ++dst) {
        const u32 sel = u32(mapping[dst]);
        if (sel >= u32(Core::ComponentSwizzle::Red)) {
            const u32 src = sel - u32(Core::ComponentSwizzle::Red);
            if (src < 4 && inv[src] == Core::ComponentSwizzle::Zero) {
                inv[src] = Core::ComponentSwizzle(u32(Core::ComponentSwizzle::Red) + dst);
            }
        }
    }
    return inv;
}

constexpr std::array<std::array<f32, 4>, 4> FragmentDefaultValues{{
    {{0.0f, 0.0f, 0.0f, 0.0f}},
    {{0.0f, 0.0f, 0.0f, 1.0f}},
    {{1.0f, 1.0f, 1.0f, 0.0f}},
    {{1.0f, 1.0f, 1.0f, 1.0f}},
}};

[[maybe_unused]] [[nodiscard]] Core::ShaderStage VertexOutputStage(Core::ShaderStage stage) noexcept {
    return stage == Core::ShaderStage::TessEval ? Core::ShaderStage::TessEval
                                                : Core::ShaderStage::Vertex;
}

[[nodiscard]] bool IsVertexOutput(Core::ShaderStage stage) noexcept {
    return stage == Core::ShaderStage::Vertex || stage == Core::ShaderStage::TessEval;
}

bool ConstantBits(const Ir::Program& program, u32 value, u32& bits, u32 depth = 0) {
    if (depth > 16 || value == Ir::NoValue || value >= program.values.size()) {
        return false;
    }
    const Ir::ValueInfo& info = program.Value(value);
    if (info.kind != Ir::ValueKind::Inst || info.block == Ir::NoBlock) {
        return false;
    }
    const Ir::Inst& inst = program.blocks[info.block].insts[info.index];
    if (inst.op == Ir::Op::Const) {
        bits = inst.imm;
        return true;
    }
    const auto args = program.Args(inst);
    if (inst.op == Ir::Op::IAdd || inst.op == Ir::Op::ISub || inst.op == Ir::Op::IMul ||
        inst.op == Ir::Op::And || inst.op == Ir::Op::Or || inst.op == Ir::Op::Shl) {
        if (args.size() < 2) {
            return false;
        }
        u32 left = 0;
        u32 right = 0;
        if (!ConstantBits(program, args[0], left, depth + 1) ||
            !ConstantBits(program, args[1], right, depth + 1)) {
            return false;
        }
        if (inst.op == Ir::Op::And) {
            bits = left & right;
        } else if (inst.op == Ir::Op::Or) {
            bits = left | right;
        } else if (inst.op == Ir::Op::IAdd) {
            bits = left + right;
        } else if (inst.op == Ir::Op::ISub) {
            bits = left - right;
        } else if (inst.op == Ir::Op::IMul) {
            bits = left * right;
        } else {
            bits = right >= 32 ? 0 : left << right;
        }
        return true;
    }
    if ((inst.op != Ir::Op::Copy && inst.op != Ir::Op::Bitcast) || args.empty()) {
        return false;
    }
    return ConstantBits(program, args[0], bits, depth + 1);
}

} // namespace


u32 Builder::MemLiveMask(u32 mem_index, bool for_gather) {
    if (!for_gather && mem_live_wide_) {
        return ~0u;
    }
    const std::vector<u32> res = MemResults(mem_index);
    u32 mask = 0u;
    for (u32 w = 0; w < res.size() && w < 32u; ++w) {
        const u32 vid = res[w];
        if (vid == Ir::NoValue || vid >= program_.values.size()) {
            continue;
        }
        const auto& vinfo = program_.Value(vid);
        const bool implicit_ctrl = program_.reg_model != nullptr && vinfo.var != Ir::NoVar &&
                                   program_.reg_model->IsControlVar(u16(vinfo.var));
        const bool spilled = state_machine_ && vid < sm_spill_.size() && sm_spill_[vid] != 0;
        if (uses_.HasUses(vid) || implicit_ctrl || spilled) {
            mask |= (1u << w);
        }
    }
    if (mask == 0u && !has_observable_outputs_) {
        return ~0u;
    }
    return mask;
}

std::vector<u32> Builder::MemResults(u32 mem_index) {
    const u32 group =
        mem_index < program_.mem.size() ? program_.mem[mem_index].group : mem_index;
    if (const auto it = mem_results_.find(group); it != mem_results_.end()) {
        return it->second;
    }
    const Ir::MemInfo& mem = program_.mem[group];
    std::vector<u32> results(mem.words, Ir::NoValue);
    for (const Ir::Block& block : program_.blocks) {
        for (const Ir::Inst& inst : block.insts) {
            if (!Ir::IsMemoryOp(inst.op) || inst.imm >= program_.mem.size() ||
                inst.result == Ir::NoValue) {
                continue;
            }
            const Ir::MemInfo& node = program_.mem[inst.imm];
            if (node.group != group) {
                continue;
            }
            if (node.word < results.size()) {
                results[node.word] = inst.result;
            }
        }
    }
    mem_results_.emplace(group, results);
    return results;
}

Sirit::Id Builder::BufferStride(u32 slot) {
    if (slot >= resources_.size()) {
        Fail("buffer_stride", "no resource for an indexed buffer");
        return ConstU32(0);
    }
    return ConstU32(resources_[slot].buffer_stride);
}

Sirit::Id Builder::BufferAddress(const Ir::Inst& inst, const Ir::MemInfo& mem) {
    Sirit::Id address = ConstU32(mem.offset);
    const auto args = program_.Args(inst);
    const auto add = [&](Sirit::Id value) { address = AddU32(address, AsU32(value)); };
    if (mem.soffset_arg != Ir::NoArg) {
        add(Value(args[mem.soffset_arg]));
    }
    if ((mem.flags & Ir::MemOffen) != 0 && mem.address_arg != Ir::NoArg) {
        add(Value(args[mem.address_arg]));
    }
    if ((mem.flags & Ir::MemAddr64) != 0 && mem.address_arg != Ir::NoArg) {
        add(module_.OpUConvert(T(Basic::U32), AsU64(Value(args[mem.address_arg]))));
    }
    if ((mem.flags & Ir::MemIdxen) != 0 && mem.index_arg != Ir::NoArg) {
        const Sirit::Id index = AsU32(Value(args[mem.index_arg]));
        const u32 slot = MemSlot(inst);
        Sirit::Id stride{};
        if (custom_emitter_ == nullptr ||
            !custom_emitter_->TryEmitBufferStride(*this, inst, mem, slot, stride)) {
            stride = BufferStride(slot);
        }
        add(MulU32(index, stride));
    }
    if (mem.offset_arg != Ir::NoArg) {
        add(Value(args[mem.offset_arg]));
    }
    if (const Sirit::Id offset = NodeBufferOffset(inst); offset.value != 0) {
        add(offset);
    }
    return address;
}

Builder::TableBufferInfo Builder::TableEntryDesc(u32 entry) {
    TableBufferInfo info{};
    const Sirit::Id u64_type = T(Basic::U64);
    const Sirit::Id b1_type = T(Basic::Bool);
    info.base_lo = TableWord(entry);
    const Sirit::Id base_hi = TableWord(entry + 1u);
    info.size_u32 = TableWord(entry + 2u);
    const Sirit::Id low64 = module_.OpUConvert(u64_type, info.base_lo);
    const Sirit::Id high64 = module_.OpShiftLeftLogical(
        u64_type, module_.OpUConvert(u64_type, base_hi), ConstU64(32u));
    info.base_u64 = module_.OpBitwiseOr(u64_type, low64, high64);
    info.non_null = module_.OpLogicalOr(
        b1_type, module_.OpINotEqual(b1_type, info.base_lo, ConstU32(0u)),
        module_.OpINotEqual(b1_type, base_hi, ConstU32(0u)));
    info.valid = true;
    return info;
}

Builder::TableBufferInfo Builder::TableBufferDesc(u32 slot) {
    const u32 index = TableBufferIndex(slot);
    if (index >= stage_interface_.table.total_buffers) {
        return {};
    }
    const u32 entry =
        stage_interface_.table.push_dwords + index * stage_interface_.table.entry_dwords;
    return TableEntryDesc(entry);
}

Sirit::Id Builder::TableCheckRangeU32(const TableBufferInfo& desc, Sirit::Id byte_offset,
                                      u32 bytes, u32 align) {
    const Sirit::Id u32_type = T(Basic::U32);
    const Sirit::Id b1_type = T(Basic::Bool);
    const Sirit::Id off = AsU32(byte_offset);
    const Sirit::Id has_room =
        module_.OpUGreaterThanEqual(b1_type, desc.size_u32, ConstU32(bytes));
    const Sirit::Id max_off = module_.OpISub(u32_type, desc.size_u32, ConstU32(bytes));
    const Sirit::Id fits = module_.OpULessThanEqual(b1_type, off, max_off);
    Sirit::Id ok = module_.OpLogicalAnd(
        b1_type, desc.non_null, module_.OpLogicalAnd(b1_type, has_room, fits));
    if (align > 1u) {
        const Sirit::Id low_bits = module_.OpBitwiseOr(u32_type, desc.base_lo, off);
        const Sirit::Id aligned = module_.OpIEqual(
            b1_type, module_.OpBitwiseAnd(u32_type, low_bits, ConstU32(align - 1u)),
            ConstU32(0u));
        ok = module_.OpLogicalAnd(b1_type, ok, aligned);
    }
    return ok;
}

bool Builder::TryEmitZeroBda(Sirit::Id& out_zero_bda) {
    if (zero_bda_const_ != 0) {
        out_zero_bda = ConstU64(zero_bda_const_);
        return true;
    }
    const u64 spine_epoch = TableSpineEpoch();
    const u64 active_epoch = TableActiveEpoch();
    if (zero_bda_cached_.value != 0 &&
        (zero_bda_epoch_ == spine_epoch || zero_bda_epoch_ == active_epoch)) {
        out_zero_bda = zero_bda_cached_;
        return true;
    }
    if (custom_emitter_ == nullptr) {
        return false;
    }
    Sirit::Id lo{};
    Sirit::Id hi{};
    if (!custom_emitter_->TryReadPushWord(*this, 8u, lo) || lo.value == 0 ||
        !custom_emitter_->TryReadPushWord(*this, 9u, hi) || hi.value == 0) {
        return false;
    }
    const Sirit::Id lo_u32 = AsU32(lo);
    const Sirit::Id hi_u32 = AsU32(hi);
    u32 lo_bits = 0;
    u32 hi_bits = 0;
    if (WordConstant(lo_u32, lo_bits) && WordConstant(hi_u32, hi_bits)) {
        const u64 combined = u64(lo_bits) | (u64(hi_bits) << 32u);
        if (combined == 0) {
            return false;
        }
        out_zero_bda = ConstU64(combined);
        zero_bda_cached_ = out_zero_bda;
        zero_bda_epoch_ = active_epoch;
        return true;
    }
    const Sirit::Id u64_type = T(Basic::U64);
    const Sirit::Id low64 = module_.OpUConvert(u64_type, lo_u32);
    const Sirit::Id high64 = module_.OpShiftLeftLogical(
        u64_type, module_.OpUConvert(u64_type, hi_u32), ConstU64(32u));
    out_zero_bda = NoteType(module_.OpBitwiseOr(u64_type, low64, high64), u64_type);
    zero_bda_cached_ = out_zero_bda;
    zero_bda_epoch_ = active_epoch;
    return true;
}

Sirit::Id Builder::EmitTableGuardedLoadU32(const TableBufferInfo& desc, Sirit::Id byte_offset,
                                           u32 bytes, u32 align) {
    const Sirit::Id u32_type = T(Basic::U32);
    const Sirit::Id u64_type = T(Basic::U64);
    const Sirit::Id elem_type = bytes == 1u ? T(Basic::U8)
                              : bytes == 2u ? T(Basic::U16)
                                            : u32_type;
    const Sirit::Id off = AsU32(byte_offset);
    const Sirit::Id ok = TableCheckRangeU32(desc, off, bytes, align);
    Sirit::Id zero_bda{};
    if (branchless_table_load_ && TryEmitZeroBda(zero_bda)) {
        const Sirit::Id raw_addr =
            module_.OpIAdd(u64_type, desc.base_u64, module_.OpUConvert(u64_type, off));
        const Sirit::Id safe_addr =
            NoteType(module_.OpSelect(u64_type, ok, raw_addr, zero_bda), u64_type);
        const Sirit::Id ptr_type = Ptr(spv::StorageClass::PhysicalStorageBuffer, elem_type);
        const Sirit::Id element = NoteType(module_.OpConvertUToPtr(ptr_type, safe_addr), ptr_type);
        const Sirit::Id raw = NoteType(
            module_.OpLoad(elem_type, element, spv::MemoryAccessMask::Aligned, align), elem_type);
        return bytes < 4u ? NoteType(module_.OpUConvert(u32_type, raw), u32_type) : raw;
    }
    const Sirit::Id from_bb = current_block_ != Ir::NoBlock ? CurrentLabel() : entry_label_;
    const Sirit::Id load_bb = module_.OpLabel();
    const Sirit::Id merge_bb = module_.OpLabel();
    module_.OpSelectionMerge(merge_bb, spv::SelectionControlMask::MaskNone);
    module_.OpBranchConditional(ok, load_bb, merge_bb);
    AddLabel(load_bb);
    const Sirit::Id element = module_.OpConvertUToPtr(
        Ptr(spv::StorageClass::PhysicalStorageBuffer, elem_type),
        module_.OpIAdd(u64_type, desc.base_u64, module_.OpUConvert(u64_type, off)));
    const Sirit::Id raw = NoteType(
        module_.OpLoad(elem_type, element, spv::MemoryAccessMask::Aligned, align), elem_type);
    const Sirit::Id loaded =
        bytes < 4u ? NoteType(module_.OpUConvert(u32_type, raw), u32_type) : raw;
    module_.OpBranch(merge_bb);
    AddLabel(merge_bb);
    if (current_block_ != Ir::NoBlock) {
        block_exit_labels_[current_block_] = merge_bb;
    } else {
        entry_label_ = merge_bb;
    }
    return NoteType(module_.OpPhi(u32_type, loaded, load_bb, ConstU32(0u), from_bb), u32_type);
}

bool Builder::EmitTableMultiLoad(u32 slot, Sirit::Id byte_address, u32 words,
                                 std::span<const u32> results, u32 live_mask) {
    if (live_mask == 0u) {
        for (u32 i = 0; i < words; ++i) {
            if (i < results.size() && results[i] != Ir::NoValue) {
                SetValue(results[i], ConstU32(0u), T(Basic::U32));
            }
        }
        return true;
    }
    const TableBufferInfo desc = TableBufferDesc(slot);
    const Sirit::Id u32_type = T(Basic::U32);
    if (!desc.valid) {
        for (u32 i = 0; i < words; ++i) {
            if (i < results.size() && results[i] != Ir::NoValue) {
                SetValue(results[i], ConstU32(0u), u32_type);
            }
        }
        return true;
    }
    const Sirit::Id u64_type = T(Basic::U64);
    const Sirit::Id off = AsU32(byte_address);
    Sirit::Id zero_bda{};
    if (branchless_table_load_ && TryEmitZeroBda(zero_bda)) {
        const Sirit::Id base_addr =
            module_.OpIAdd(u64_type, desc.base_u64, module_.OpUConvert(u64_type, off));
        const auto is_word_live = [&](u32 idx) noexcept {
            return idx >= 32u || (live_mask & (1u << idx)) != 0u;
        };
        for (u32 w = 0; w < words;) {
            if (!is_word_live(w)) {
                if (w < results.size() && results[w] != Ir::NoValue) {
                    SetValue(results[w], ConstU32(0u), u32_type);
                }
                ++w;
                continue;
            }
            u32 live_run = 1u;
            while (w + live_run < words && is_word_live(w + live_run)) {
                ++live_run;
            }
            const Sirit::Id off_w = w == 0 ? off : AddU32(off, ConstU32(w * 4u));
            const Sirit::Id addr_w =
                w == 0 ? base_addr
                       : module_.OpIAdd(u64_type, desc.base_u64, module_.OpUConvert(u64_type, off_w));
            if (live_run >= 4u) {
                const Sirit::Id ok = TableCheckRangeU32(desc, off_w, 16u, 4u);
                const Sirit::Id safe_addr =
                    NoteType(module_.OpSelect(u64_type, ok, addr_w, zero_bda), u64_type);
                const Sirit::Id v4 = Vec(u32_type, 4);
                const Sirit::Id ptr_type = Ptr(spv::StorageClass::PhysicalStorageBuffer, v4);
                const Sirit::Id ptr = NoteType(module_.OpConvertUToPtr(ptr_type, safe_addr), ptr_type);
                const Sirit::Id vec =
                    NoteType(module_.OpLoad(v4, ptr, spv::MemoryAccessMask::Aligned, 4u), v4);
                for (u32 k = 0; k < 4u; ++k) {
                    if (w + k < results.size() && results[w + k] != Ir::NoValue) {
                        const Sirit::Id comp =
                            NoteType(module_.OpCompositeExtract(u32_type, vec, k), u32_type);
                        SetValue(results[w + k], comp, u32_type);
                    }
                }
                w += 4u;
            } else if (live_run >= 2u) {
                const Sirit::Id ok = TableCheckRangeU32(desc, off_w, 8u, 4u);
                const Sirit::Id safe_addr =
                    NoteType(module_.OpSelect(u64_type, ok, addr_w, zero_bda), u64_type);
                const Sirit::Id v2 = Vec(u32_type, 2);
                const Sirit::Id ptr_type = Ptr(spv::StorageClass::PhysicalStorageBuffer, v2);
                const Sirit::Id ptr = NoteType(module_.OpConvertUToPtr(ptr_type, safe_addr), ptr_type);
                const Sirit::Id vec =
                    NoteType(module_.OpLoad(v2, ptr, spv::MemoryAccessMask::Aligned, 4u), v2);
                for (u32 k = 0; k < 2u; ++k) {
                    if (w + k < results.size() && results[w + k] != Ir::NoValue) {
                        const Sirit::Id comp =
                            NoteType(module_.OpCompositeExtract(u32_type, vec, k), u32_type);
                        SetValue(results[w + k], comp, u32_type);
                    }
                }
                w += 2u;
            } else {
                const Sirit::Id word_ok = TableCheckRangeU32(desc, off_w, 4u, 4u);
                const Sirit::Id safe_word_addr =
                    NoteType(module_.OpSelect(u64_type, word_ok, addr_w, zero_bda), u64_type);
                const Sirit::Id ptr_type = Ptr(spv::StorageClass::PhysicalStorageBuffer, u32_type);
                const Sirit::Id ptr =
                    NoteType(module_.OpConvertUToPtr(ptr_type, safe_word_addr), ptr_type);
                const Sirit::Id val = NoteType(
                    module_.OpLoad(u32_type, ptr, spv::MemoryAccessMask::Aligned, 4u), u32_type);
                if (w < results.size() && results[w] != Ir::NoValue) {
                    SetValue(results[w], val, u32_type);
                }
                w += 1u;
            }
        }
        return true;
    }
    const Sirit::Id all_valid = TableCheckRangeU32(desc, off, words * 4u, 4u);
    const Sirit::Id fast_bb = module_.OpLabel();
    const Sirit::Id slow_bb = module_.OpLabel();
    const Sirit::Id merge_bb = module_.OpLabel();
    module_.OpSelectionMerge(merge_bb, spv::SelectionControlMask::MaskNone);
    module_.OpBranchConditional(all_valid, fast_bb, slow_bb);
    AddLabel(fast_bb);
    const Sirit::Id base_addr =
        module_.OpIAdd(u64_type, desc.base_u64, module_.OpUConvert(u64_type, off));
    std::vector<Sirit::Id> fast_vals(words);
    for (u32 w = 0; w < words;) {
        const u32 rem = words - w;
        const Sirit::Id addr =
            w == 0 ? base_addr : module_.OpIAdd(u64_type, base_addr, ConstU64(u64(w) * 4u));
        if (rem >= 4u) {
            const Sirit::Id v4 = Vec(u32_type, 4);
            const Sirit::Id ptr = module_.OpConvertUToPtr(
                Ptr(spv::StorageClass::PhysicalStorageBuffer, v4), addr);
            const Sirit::Id vec =
                module_.OpLoad(v4, ptr, spv::MemoryAccessMask::Aligned, 4u);
            for (u32 k = 0; k < 4u; ++k) {
                fast_vals[w + k] =
                    NoteType(module_.OpCompositeExtract(u32_type, vec, k), u32_type);
            }
            w += 4u;
        } else if (rem >= 2u) {
            const Sirit::Id v2 = Vec(u32_type, 2);
            const Sirit::Id ptr = module_.OpConvertUToPtr(
                Ptr(spv::StorageClass::PhysicalStorageBuffer, v2), addr);
            const Sirit::Id vec =
                module_.OpLoad(v2, ptr, spv::MemoryAccessMask::Aligned, 4u);
            for (u32 k = 0; k < 2u; ++k) {
                fast_vals[w + k] =
                    NoteType(module_.OpCompositeExtract(u32_type, vec, k), u32_type);
            }
            w += 2u;
        } else {
            const Sirit::Id ptr = module_.OpConvertUToPtr(
                Ptr(spv::StorageClass::PhysicalStorageBuffer, u32_type), addr);
            fast_vals[w] =
                NoteType(module_.OpLoad(u32_type, ptr, spv::MemoryAccessMask::Aligned, 4u),
                         u32_type);
            w += 1u;
        }
    }
    module_.OpBranch(merge_bb);
    AddLabel(slow_bb);
    if (current_block_ != Ir::NoBlock) {
        block_exit_labels_[current_block_] = slow_bb;
    } else {
        entry_label_ = slow_bb;
    }
    std::vector<Sirit::Id> slow_vals(words);
    for (u32 w = 0; w < words; ++w) {
        if (w < 32u && (live_mask & (1u << w)) == 0u) {
            slow_vals[w] = ConstU32(0u);
            continue;
        }
        const Sirit::Id off_w = w == 0 ? off : AddU32(off, ConstU32(w * 4u));
        slow_vals[w] = EmitTableGuardedLoadU32(desc, off_w, 4u, 4u);
    }
    const Sirit::Id slow_end = current_block_ != Ir::NoBlock ? CurrentLabel() : entry_label_;
    module_.OpBranch(merge_bb);
    AddLabel(merge_bb);
    if (current_block_ != Ir::NoBlock) {
        block_exit_labels_[current_block_] = merge_bb;
    } else {
        entry_label_ = merge_bb;
    }
    for (u32 w = 0; w < words; ++w) {
        if (w < results.size() && results[w] != Ir::NoValue) {
            if (w < 32u && (live_mask & (1u << w)) == 0u) {
                SetValue(results[w], ConstU32(0u), u32_type);
                continue;
            }
            const Sirit::Id val = NoteType(
                module_.OpPhi(u32_type, fast_vals[w], fast_bb, slow_vals[w], slow_end),
                u32_type);
            SetValue(results[w], val, u32_type);
        }
    }
    return true;
}

bool Builder::EmitTableMultiStore(const Ir::Inst& inst, const Ir::MemInfo& mem, u32 slot,
                                  Sirit::Id byte_address, std::span<const Sirit::Id> values) {
    const TableBufferInfo desc = TableBufferDesc(slot);
    if (!desc.valid) {
        return Fail("table_bounds", "buffer slot past table capacity");
    }
    if (current_block_ == Ir::NoBlock) {
        return Fail("exec_mask", "divergent store outside a block");
    }
    const Ir::Block& block = program_.blocks[current_block_];
    if (!state_machine_ && IsLoopHeader(block.cfg_block) &&
        controls_[block.cfg_block].loop_body_label.value == 0) {
        return Fail("table_loop_store", "table store in a loop header");
    }
    Sirit::Id exec_merge{};
    if (!BeginExecGuard(inst, mem, exec_merge)) {
        return false;
    }
    const u32 words = u32(values.size());
    const Sirit::Id u32_type = T(Basic::U32);
    const Sirit::Id u64_type = T(Basic::U64);
    const Sirit::Id off = AsU32(byte_address);
    const Sirit::Id all_valid = TableCheckRangeU32(desc, off, words * 4u, 4u);
    const Sirit::Id fast_bb = module_.OpLabel();
    const Sirit::Id slow_bb = module_.OpLabel();
    const Sirit::Id store_merge = module_.OpLabel();
    module_.OpSelectionMerge(store_merge, spv::SelectionControlMask::MaskNone);
    module_.OpBranchConditional(all_valid, fast_bb, slow_bb);
    AddLabel(fast_bb);
    const Sirit::Id base_addr =
        module_.OpIAdd(u64_type, desc.base_u64, module_.OpUConvert(u64_type, off));
    for (u32 w = 0; w < words;) {
        const u32 rem = words - w;
        const Sirit::Id addr =
            w == 0 ? base_addr : module_.OpIAdd(u64_type, base_addr, ConstU64(u64(w) * 4u));
        if (rem >= 4u) {
            const Sirit::Id v4 = Vec(u32_type, 4);
            const Sirit::Id ptr = module_.OpConvertUToPtr(
                Ptr(spv::StorageClass::PhysicalStorageBuffer, v4), addr);
            const Sirit::Id vec = module_.OpCompositeConstruct(
                v4, values[w], values[w + 1u], values[w + 2u], values[w + 3u]);
            module_.OpStore(ptr, vec, spv::MemoryAccessMask::Aligned, 4u);
            w += 4u;
        } else if (rem >= 2u) {
            const Sirit::Id v2 = Vec(u32_type, 2);
            const Sirit::Id ptr = module_.OpConvertUToPtr(
                Ptr(spv::StorageClass::PhysicalStorageBuffer, v2), addr);
            const Sirit::Id vec = module_.OpCompositeConstruct(v2, values[w], values[w + 1u]);
            module_.OpStore(ptr, vec, spv::MemoryAccessMask::Aligned, 4u);
            w += 2u;
        } else {
            const Sirit::Id ptr = module_.OpConvertUToPtr(
                Ptr(spv::StorageClass::PhysicalStorageBuffer, u32_type), addr);
            module_.OpStore(ptr, values[w], spv::MemoryAccessMask::Aligned, 4u);
            w += 1u;
        }
    }
    module_.OpBranch(store_merge);
    AddLabel(slow_bb);
    for (u32 w = 0; w < words; ++w) {
        const Sirit::Id off_w = w == 0 ? off : AddU32(off, ConstU32(w * 4u));
        const Sirit::Id ok_w = TableCheckRangeU32(desc, off_w, 4u, 4u);
        const Sirit::Id write_w = module_.OpLabel();
        const Sirit::Id next_w = module_.OpLabel();
        module_.OpSelectionMerge(next_w, spv::SelectionControlMask::MaskNone);
        module_.OpBranchConditional(ok_w, write_w, next_w);
        AddLabel(write_w);
        const Sirit::Id ptr_w = module_.OpConvertUToPtr(
            Ptr(spv::StorageClass::PhysicalStorageBuffer, u32_type),
            module_.OpIAdd(u64_type, desc.base_u64, module_.OpUConvert(u64_type, off_w)));
        module_.OpStore(ptr_w, values[w], spv::MemoryAccessMask::Aligned, 4u);
        module_.OpBranch(next_w);
        AddLabel(next_w);
    }
    module_.OpBranch(store_merge);
    AddLabel(store_merge);
    block_exit_labels_[current_block_] = store_merge;
    EndExecGuard(exec_merge);
    return true;
}

Sirit::Id Builder::LoadTableWord(u32 slot, Sirit::Id byte_address) {
    if (!!table_opt_) {
        const TableBufferInfo desc = TableBufferDesc(slot);
        if (!desc.valid) {
            return ConstU32(0u);
        }
        return EmitTableGuardedLoadU32(desc, byte_address, 4u, 4u);
    }
    const u32 index = TableBufferIndex(slot);
    if (index >= stage_interface_.table.total_buffers) {
        return ConstU32(0u);
    }
    const u32 entry =
        stage_interface_.table.push_dwords + index * stage_interface_.table.entry_dwords;
    const Sirit::Id u32_type = T(Basic::U32);
    const Sirit::Id u64_type = T(Basic::U64);
    const Sirit::Id address = TableLoadU64(entry);
    const Sirit::Id size = TableWord(entry + 2u);
    const Sirit::Id offset = module_.OpUConvert(u64_type, AsU32(byte_address));
    const Sirit::Id end = module_.OpIAdd(u64_type, offset, ConstU64(4u));
    const Sirit::Id in_range =
        module_.OpULessThanEqual(T(Basic::Bool), end, module_.OpUConvert(u64_type, size));
    const Sirit::Id last =
        module_.OpSelect(u64_type, module_.OpUGreaterThanEqual(T(Basic::Bool), size, ConstU32(4u)),
                         module_.OpISub(u64_type, module_.OpUConvert(u64_type, size),
                                        ConstU64(4u)),
                         ConstU64(0u));
    const Sirit::Id clamped = module_.OpSelect(
        u64_type, module_.OpULessThanEqual(T(Basic::Bool), offset, last), offset, last);
    const Sirit::Id element = module_.OpConvertUToPtr(
        Ptr(spv::StorageClass::PhysicalStorageBuffer, u32_type),
        module_.OpIAdd(u64_type, address, clamped));
    const Sirit::Id loaded = NoteType(
        module_.OpLoad(u32_type, element, spv::MemoryAccessMask::Aligned, 4u), u32_type);
    return NoteType(module_.OpSelect(u32_type, in_range, loaded, ConstU32(0u)), u32_type);
}

Sirit::Id Builder::LoadTableSubDword(u32 slot, Sirit::Id byte_address, u32 bytes) {
    const u32 index = TableBufferIndex(slot);
    if (index >= stage_interface_.table.total_buffers) {
        return ConstU32(0u);
    }
    module_.AddCapability(bytes == 1 ? spv::Capability::StorageBuffer8BitAccess
                                     : spv::Capability::StorageBuffer16BitAccess);
    module_.AddExtension(bytes == 1 ? "SPV_KHR_8bit_storage" : "SPV_KHR_16bit_storage");
    if (!!table_opt_) {
        const TableBufferInfo desc = TableBufferDesc(slot);
        return EmitTableGuardedLoadU32(desc, byte_address, bytes, bytes);
    }
    const u32 entry =
        stage_interface_.table.push_dwords + index * stage_interface_.table.entry_dwords;
    const Sirit::Id u32_type = T(Basic::U32);
    const Sirit::Id u64_type = T(Basic::U64);
    const Sirit::Id elem_type = T(bytes == 1 ? Basic::U8 : Basic::U16);
    const Sirit::Id address = TableLoadU64(entry);
    const Sirit::Id size = TableWord(entry + 2u);
    const Sirit::Id offset = module_.OpUConvert(u64_type, AsU32(byte_address));
    const Sirit::Id end = module_.OpIAdd(u64_type, offset, ConstU64(bytes));
    const Sirit::Id in_range =
        module_.OpULessThanEqual(T(Basic::Bool), end, module_.OpUConvert(u64_type, size));
    const Sirit::Id last =
        module_.OpSelect(u64_type,
                         module_.OpUGreaterThanEqual(T(Basic::Bool), size, ConstU32(bytes)),
                         module_.OpISub(u64_type, module_.OpUConvert(u64_type, size),
                                        ConstU64(bytes)),
                         ConstU64(0u));
    const Sirit::Id clamped = module_.OpSelect(
        u64_type, module_.OpULessThanEqual(T(Basic::Bool), offset, last), offset, last);
    const Sirit::Id element = module_.OpConvertUToPtr(
        Ptr(spv::StorageClass::PhysicalStorageBuffer, elem_type),
        module_.OpIAdd(u64_type, address, clamped));
    const Sirit::Id raw_elem = NoteType(
        module_.OpLoad(elem_type, element, spv::MemoryAccessMask::Aligned, bytes), elem_type);
    const Sirit::Id loaded = NoteType(module_.OpUConvert(u32_type, raw_elem), u32_type);
    return NoteType(module_.OpSelect(u32_type, in_range, loaded, ConstU32(0u)), u32_type);
}

Sirit::Id Builder::TableRangePointer(u32 slot, Sirit::Id byte_address, u32 bytes,
                                     Sirit::Id elem_type, Sirit::Id& in_range,
                                     bool require_dword_aligned) {
    if (!!table_opt_) {
        const TableBufferInfo desc = TableBufferDesc(slot);
        if (!desc.valid) {
            Fail("table_bounds", "buffer slot past table capacity");
            in_range = ConstBool(false);
            return {};
        }
        const u32 align = require_dword_aligned ? 4u : (bytes >= 4u ? 4u : bytes);
        const Sirit::Id off = AsU32(byte_address);
        in_range = TableCheckRangeU32(desc, off, bytes, align);
        return module_.OpConvertUToPtr(
            Ptr(spv::StorageClass::PhysicalStorageBuffer, elem_type),
            module_.OpIAdd(T(Basic::U64), desc.base_u64, module_.OpUConvert(T(Basic::U64), off)));
    }
    const u32 index = TableBufferIndex(slot);
    if (index >= stage_interface_.table.total_buffers) {
        Fail("table_bounds", "buffer slot past table capacity");
        in_range = ConstBool(false);
        return {};
    }
    const u32 entry =
        stage_interface_.table.push_dwords + index * stage_interface_.table.entry_dwords;
    const Sirit::Id u64_type = T(Basic::U64);
    const Sirit::Id address = TableLoadU64(entry);
    const Sirit::Id size = TableWord(entry + 2u);
    const Sirit::Id offset = module_.OpUConvert(u64_type, AsU32(byte_address));
    const Sirit::Id end = module_.OpIAdd(u64_type, offset, ConstU64(bytes));
    in_range =
        module_.OpULessThanEqual(T(Basic::Bool), end, module_.OpUConvert(u64_type, size));
    if (require_dword_aligned) {
        const Sirit::Id aligned_off = module_.OpIEqual(
            T(Basic::Bool), module_.OpBitwiseAnd(u64_type, offset, ConstU64(3u)),
            ConstU64(0u));
        in_range = module_.OpLogicalAnd(T(Basic::Bool), in_range, aligned_off);
    }
    return module_.OpConvertUToPtr(Ptr(spv::StorageClass::PhysicalStorageBuffer, elem_type),
                                   module_.OpIAdd(u64_type, address, offset));
}

Sirit::Id Builder::FlatWord(u32 index) {
    uses_flat_ud_ = true;
    if (custom_emitter_ != nullptr) {
        Sirit::Id custom{};
        if (custom_emitter_->TryEmitFlatWord(*this, index, custom)) {
            return custom;
        }
    }
    const u32 entry = stage_interface_.table.push_dwords +
                      stage_interface_.table.flat_entry_index * stage_interface_.table.entry_dwords;
    if (!!table_opt_) {
        const TableBufferInfo desc = TableEntryDesc(entry);
        return EmitTableGuardedLoadU32(desc, ConstU32(index * 4u), 4u, 4u);
    }
    const Sirit::Id u32_type = T(Basic::U32);
    const Sirit::Id u64_type = T(Basic::U64);
    const Sirit::Id address = TableLoadU64(entry);
    const Sirit::Id size = TableWord(entry + 2u);
    const Sirit::Id offset = ConstU64(u64(index) * sizeof(u32));
    const Sirit::Id end = module_.OpIAdd(u64_type, offset, ConstU64(4u));
    const Sirit::Id in_range =
        module_.OpULessThanEqual(T(Basic::Bool), end, module_.OpUConvert(u64_type, size));
    const Sirit::Id last =
        module_.OpSelect(u64_type, module_.OpUGreaterThanEqual(T(Basic::Bool), size, ConstU32(4u)),
                         module_.OpISub(u64_type, module_.OpUConvert(u64_type, size),
                                        ConstU64(4u)),
                         ConstU64(0u));
    const Sirit::Id clamped = module_.OpSelect(
        u64_type, module_.OpULessThanEqual(T(Basic::Bool), offset, last), offset, last);
    const Sirit::Id element = module_.OpConvertUToPtr(
        Ptr(spv::StorageClass::PhysicalStorageBuffer, u32_type),
        module_.OpIAdd(u64_type, address, clamped));
    const Sirit::Id loaded = NoteType(
        module_.OpLoad(u32_type, element, spv::MemoryAccessMask::Aligned, 4u), u32_type);
    return NoteType(module_.OpSelect(u32_type, in_range, loaded, ConstU32(0u)), u32_type);
}

Sirit::Id Builder::NodeBufferOffset(const Ir::Inst& inst) {
    if (!buffer_offsets_) {
        return {};
    }
    const u32 slot = MemSlot(inst);
    if (slot != Core::NoResourceSlot && slot < resources_.size() &&
        resources_[slot].kind == Core::ResourceKind::Buffer) {
        return table_ ? Sirit::Id{} : BufferOffset(slot);
    }
    return {};
}

Sirit::Id Builder::LoadWord(const Ir::Inst& inst, const Ir::MemInfo& mem,
                            Sirit::Id byte_address) {
    const u32 slot = MemSlot(inst);
    if (custom_emitter_ != nullptr) {
        Sirit::Id custom{};
        if (custom_emitter_->TryLoadWord(*this, inst, mem, slot, byte_address, custom)) {
            return custom;
        }
    }
    if (slot != Core::NoResourceSlot) {
        if (table_ && slot < resources_.size() &&
            resources_[slot].kind == Core::ResourceKind::Buffer) {
            return LoadTableWord(slot, byte_address);
        }
    }
    Sirit::Id buffer{};
    if (!PlainWordBuffer(inst, mem, buffer)) {
        return {};
    }
    return LoadWordAt(buffer, WordIndex(byte_address));
}

Sirit::Id Builder::WordIndex(Sirit::Id byte_address) {
    const Sirit::Id word_address = AsU32(byte_address);
    u32 address_bits = 0;
    if (WordConstant(word_address, address_bits) && address_bits % 4 == 0) {
        return ConstU32(address_bits / 4);
    }
    return module_.OpShiftRightLogical(T(Basic::U32), word_address, ConstU32(2));
}

bool Builder::PlainWordBuffer(const Ir::Inst& inst, const Ir::MemInfo& mem, Sirit::Id& buffer) {
    buffer = {};
    const u32 slot = MemSlot(inst);
    if (slot != Core::NoResourceSlot) {
        if (PagedSlot(slot) || UsesTableBuffer(slot)) {
            return false;
        }
        buffer = BufferVar(slot);
        return buffer.value != 0;
    }
    if (mem.kind == Ir::MemKind::ScalarLoad && mem.resource_arg == Ir::NoArg) {
        const auto args = program_.Args(inst);
        const u32 address =
            mem.address_arg != Ir::NoArg && mem.address_arg < args.size()
                ? args[mem.address_arg]
                : Ir::NoValue;
        buffer = ConstantVar(ConstantRoot(address));
        return buffer.value != 0;
    }
    buffer = BufferForMem(inst, mem);
    return buffer.value != 0;
}

Sirit::Id Builder::LoadWordAt(Sirit::Id buffer, Sirit::Id index) {
    const Sirit::Id pointer = module_.OpAccessChain(
        Ptr(spv::StorageClass::StorageBuffer, T(Basic::U32)), buffer, ConstU32(0), index);
    return NoteType(module_.OpLoad(T(Basic::U32), pointer), T(Basic::U32));
}

bool Builder::EmitScalarLoad(const Ir::Inst& inst, const Ir::MemInfo& mem) {
    if (custom_emitter_ != nullptr) {
        bool handled = false;
        const bool ok = custom_emitter_->TryEmitScalarLoad(*this, inst, mem, handled);
        if (handled) {
            return ok;
        }
    }
    Sirit::Id address = ConstU32(mem.offset);
    if (mem.offset_arg != Ir::NoArg) {
        address = AddU32(address, AsU32(Value(program_.Args(inst)[mem.offset_arg])));
    }
    if (const Sirit::Id offset = NodeBufferOffset(inst); offset.value != 0) {
        address = AddU32(address, offset);
    }
    const std::vector<u32> results = MemResults(inst.imm);
    const u32 live_mask = MemLiveMask(inst.imm);
    if (live_mask == 0u) {
        for (u32 word = 0; word < mem.words; ++word) {
            if (word < results.size() && results[word] != Ir::NoValue) {
                SetValue(results[word], ConstU32(0u), T(Basic::U32));
            }
        }
        return true;
    }
    if (!!table_opt_ && mem.words >= 2) {
        if (const u32 slot = MemSlot(inst); UsesTableBuffer(slot)) {
            return EmitTableMultiLoad(slot, address, mem.words, results, live_mask);
        }
    }
    if (AccessWordsEnabled() && mem.words >= 2 &&
        !(MemSlot(inst) == Core::NoResourceSlot && custom_emitter_ != nullptr)) {
        Sirit::Id buffer{};
        if (PlainWordBuffer(inst, mem, buffer)) {
            const Sirit::Id base = WordIndex(address);
            for (u32 word = 0; word < mem.words; ++word) {
                if (word < 32u && (live_mask & (1u << word)) == 0u) {
                    if (word < results.size() && results[word] != Ir::NoValue) {
                        SetValue(results[word], ConstU32(0u), T(Basic::U32));
                    }
                    continue;
                }
                const Sirit::Id value = LoadWordAt(buffer, AddU32(base, ConstU32(word)));
                if (word < results.size() && results[word] != Ir::NoValue) {
                    SetValue(results[word], value, T(Basic::U32));
                }
            }
            return true;
        }
    }
    for (u32 word = 0; word < mem.words; ++word) {
        if (word < 32u && (live_mask & (1u << word)) == 0u) {
            if (word < results.size() && results[word] != Ir::NoValue) {
                SetValue(results[word], ConstU32(0u), T(Basic::U32));
            }
            continue;
        }
        const Sirit::Id offset = word == 0 ? address : AddU32(address, ConstU32(word * 4));
        const Sirit::Id value = LoadWord(inst, mem, offset);
        if (value.value == 0) {
            return Fail("dynamic_resource", "scalar load without a buffer");
        }
        if (word < results.size() && results[word] != Ir::NoValue) {
            SetValue(results[word], value, T(Basic::U32));
        }
    }
    return true;
}

bool Builder::EmitBufferLoad(const Ir::Inst& inst, const Ir::MemInfo& mem) {
    if (custom_emitter_ != nullptr) {
        bool handled = false;
        const bool ok = custom_emitter_->TryEmitBufferLoad(*this, inst, mem, handled);
        if (handled) {
            return ok;
        }
    }
    if ((mem.flags & (Ir::MemTyped | Ir::MemFormatted)) != 0) {
        return Fail("buffer_form", "formatted buffer requires platform emitter");
    }
    const std::vector<u32> results = MemResults(inst.imm);
    const u32 live_mask = MemLiveMask(inst.imm);
    if (live_mask == 0u) {
        for (u32 word = 0; word < mem.words; ++word) {
            if (word < results.size() && results[word] != Ir::NoValue) {
                SetValue(results[word], ConstU32(0u), T(Basic::U32));
            }
        }
        return true;
    }
    const Sirit::Id address = BufferAddress(inst, mem);
    if (mem.size == 1 || mem.size == 2) {
        const u32 bits = u32(mem.size) * 8;
        Sirit::Id value{};
        if (const u32 slot = MemSlot(inst); UsesTableBuffer(slot)) {
            const Sirit::Id raw = LoadTableSubDword(slot, address, mem.size);
            if ((mem.flags & Ir::MemSigned) != 0) {
                value = module_.OpBitcast(
                    T(Basic::U32), module_.OpBitFieldSExtract(T(Basic::I32), AsI32(raw),
                                                              ConstU32(0u), ConstU32(bits)));
            } else {
                value = raw;
            }
        } else {
            const Sirit::Id word_address =
                module_.OpBitwiseAnd(T(Basic::U32), address, ConstU32(~3u));
            const Sirit::Id raw = LoadWord(inst, mem, word_address);
            const Sirit::Id shift = module_.OpIMul(
                T(Basic::U32),
                module_.OpBitwiseAnd(T(Basic::U32), address, ConstU32(3u)), ConstU32(8));
            if ((mem.flags & Ir::MemSigned) != 0) {
                value = module_.OpBitcast(
                    T(Basic::U32),
                    module_.OpBitFieldSExtract(T(Basic::I32), AsI32(raw), shift,
                                               ConstU32(bits)));
            } else {
                value = module_.OpBitFieldUExtract(T(Basic::U32), raw, shift, ConstU32(bits));
            }
        }
        if (!results.empty() && results[0] != Ir::NoValue) {
            SetValue(results[0], value, T(Basic::U32));
        }
        return true;
    }
    if (!!table_opt_ && mem.words >= 2) {
        if (const u32 slot = MemSlot(inst); UsesTableBuffer(slot)) {
            return EmitTableMultiLoad(slot, address, mem.words, results, live_mask);
        }
    }
    if (AccessWordsEnabled() && mem.words >= 2 &&
        !(MemSlot(inst) == Core::NoResourceSlot && custom_emitter_ != nullptr)) {
        Sirit::Id buffer{};
        if (PlainWordBuffer(inst, mem, buffer)) {
            const Sirit::Id base = WordIndex(address);
            for (u32 word = 0; word < mem.words; ++word) {
                if (word < 32u && (live_mask & (1u << word)) == 0u) {
                    if (word < results.size() && results[word] != Ir::NoValue) {
                        SetValue(results[word], ConstU32(0u), T(Basic::U32));
                    }
                    continue;
                }
                const Sirit::Id value = LoadWordAt(buffer, AddU32(base, ConstU32(word)));
                if (word < results.size() && results[word] != Ir::NoValue) {
                    SetValue(results[word], value, T(Basic::U32));
                }
            }
            return true;
        }
    }
    for (u32 word = 0; word < mem.words; ++word) {
        if (word < 32u && (live_mask & (1u << word)) == 0u) {
            if (word < results.size() && results[word] != Ir::NoValue) {
                SetValue(results[word], ConstU32(0u), T(Basic::U32));
            }
            continue;
        }
        const Sirit::Id offset = word == 0 ? address : AddU32(address, ConstU32(word * 4));
        const Sirit::Id value = LoadWord(inst, mem, offset);
        if (word < results.size() && results[word] != Ir::NoValue) {
            SetValue(results[word], value, T(Basic::U32));
        }
    }
    return true;
}

bool Builder::EmitBufferStore(const Ir::Inst& inst, const Ir::MemInfo& mem) {
    if (custom_emitter_ != nullptr) {
        bool handled = false;
        const bool ok = custom_emitter_->TryEmitBufferStore(*this, inst, mem, handled);
        if (handled) {
            return ok;
        }
    }
    const auto args = program_.Args(inst);
    if ((mem.flags & (Ir::MemTyped | Ir::MemFormatted)) != 0) {
        return Fail("buffer_form", "formatted buffer requires platform emitter");
    }
    const Sirit::Id address = BufferAddress(inst, mem);
    if (mem.size == 1 || mem.size == 2) {
        if (mem.data_words != 1 || mem.data_arg == Ir::NoArg ||
            mem.data_arg >= args.size()) {
            return Fail("buffer_store_size", std::to_string(mem.size));
        }
        return StoreSubDword(inst, mem, address, mem.size, Value(args[mem.data_arg]));
    }
    if (UsesTableBuffer(MemSlot(inst))) {
        const u32 slot = MemSlot(inst);
        std::vector<Sirit::Id> values(mem.data_words);
        for (u32 word = 0; word < mem.data_words; ++word) {
            values[word] = AsU32(Value(args[mem.data_arg + word]));
        }
        if (!!table_opt_ && mem.data_words >= 2) {
            return EmitTableMultiStore(inst, mem, slot, address, values);
        }
        for (u32 word = 0; word < mem.data_words; ++word) {
            const Sirit::Id offset =
                word == 0 ? address : AddU32(address, ConstU32(word * 4));
            Sirit::Id in_range{};
            const Sirit::Id pointer =
                TableRangePointer(slot, offset, 4u, T(Basic::U32), in_range);
            if (pointer.value == 0) {
                return false;
            }
            Sirit::Id merge{};
            if (!BeginStoreGuard(inst, mem, in_range, merge)) {
                return false;
            }
            module_.OpStore(pointer, values[word], spv::MemoryAccessMask::Aligned, 4u);
            EndExecGuard(merge);
        }
        return true;
    }
    const u32 slot = MemSlot(inst);
    const bool paged = slot != Core::NoResourceSlot && PagedSlot(slot) && custom_emitter_ != nullptr;
    const Sirit::Id buffer = paged ? Sirit::Id{} : BufferForMem(inst, mem);
    Sirit::Id merge{};
    if (!BeginExecGuard(inst, mem, merge)) {
        return false;
    }
    const bool words =
        AccessWordsEnabled() && !paged && mem.data_words >= 2 && buffer.value != 0;
    const Sirit::Id word_index = words ? WordIndex(address) : Sirit::Id{};
    for (u32 word = 0; word < mem.data_words; ++word) {
        const Sirit::Id offset = word == 0 ? address : AddU32(address, ConstU32(word * 4));
        if (paged) {
            bool handled = false;
            if (!custom_emitter_->TryEmitPagedBufferStore(*this, slot, offset,
                                                          Value(args[mem.data_arg + word]),
                                                          handled)) {
                return false;
            }
            if (handled) {
                continue;
            }
        }
        const Sirit::Id index = words ? AddU32(word_index, ConstU32(word))
                                      : WordIndex(offset);
        const Sirit::Id pointer = module_.OpAccessChain(
            Ptr(spv::StorageClass::StorageBuffer, T(Basic::U32)), buffer, ConstU32(0), index);
        module_.OpStore(pointer, AsU32(Value(args[mem.data_arg + word])));
    }
    EndExecGuard(merge);
    return true;
}

Sirit::Id Builder::ImageCoordinate(const Ir::Inst& inst, const Ir::MemInfo& mem, bool arrayed,
                                   const Core::ResourceBindingDesc* res, bool integer, u32 base,
                                   bool cube_sample) {
    const u32 count = res != nullptr ? ImageCoordinateCount(res) : (arrayed ? 3u : 2u);
    const u32 layer_index = res != nullptr && res->dim == Core::ImageDim::Dim1D ? 1u : 2u;
    const bool has_layer = arrayed && (res == nullptr || res->dim != Core::ImageDim::Dim3D);
    const auto args = program_.Args(inst);
    std::vector<Sirit::Id> components;
    components.reserve(count);
    for (u32 i = 0; i < count; ++i) {
        const Sirit::Id raw = Value(args[mem.address_arg + base + i]);
        if (integer) {
            // OpImageFetch/OpImageWrite take integer coordinates. The vaddr already holds
            // integers; do not reinterpret or convert those bits to float.
            components.push_back(AsI32(raw));
        } else if (has_layer && i == layer_index && !cube_sample) {
            // An array slice is an integer in GCN, but the sample coordinate vector is float.
            // A cube's face component is the float `tc` the hardware produced, not a layer.
            components.push_back(module_.OpConvertSToF(T(Basic::F32), AsI32(raw)));
        } else {
            components.push_back(AsF32(raw));
        }
    }
    if (cube_sample && !integer && components.size() == 3) {
        // The old frontend's CubeCoords (resource_patching_pass.cpp): sc/tc are in [1, 2] and
        // the face carries the cube-array index * 8. To [0, 1] and face + 6 * array index.
        const Sirit::Id fixed_x = module_.OpFSub(T(Basic::F32), components[0], ConstF32(1.0f));
        const Sirit::Id fixed_y = module_.OpFSub(T(Basic::F32), components[1], ConstF32(1.0f));
        const Sirit::Id scaled =
            module_.OpFDiv(T(Basic::F32), components[2], ConstF32(8.0f));
        const Sirit::Id fixed_face = module_.OpFSub(
            T(Basic::F32), components[2],
            module_.OpFMul(T(Basic::F32), module_.OpFloor(T(Basic::F32), scaled),
                           ConstF32(2.0f)));
        components[0] = fixed_x;
        components[1] = fixed_y;
        components[2] = fixed_face;
    }
    if (count == 1) {
        // A 1-D image's coordinate is a scalar, not a one-component vector.
        return components[0];
    }
    return module_.OpCompositeConstruct(Vec(integer ? T(Basic::I32) : T(Basic::F32), count),
                                        components);
}

Sirit::Id Builder::LodValue(const Ir::Inst& inst, const Ir::MemInfo& mem, bool arrayed,
                            const Core::ResourceBindingDesc* res) {
    if ((mem.image_mods & Ir::ImageModBit(Ir::ImageModLevel0)) != 0) {
        return ConstF32(0.0f);
    }
    const u32 coordinates = res != nullptr ? ImageCoordinateCount(res) : (arrayed ? 3u : 2u);
    const u32 index =
        mem.address_arg + ImageModifierWords(mem.image_mods, res) + coordinates;
    return AsF32(Value(program_.Args(inst)[index]));
}

Sirit::Id Builder::UnpackHalf(Sirit::Id bits, bool high) {
    Sirit::Id value = AsU32(bits);
    if (high) {
        value = module_.OpShiftRightLogical(T(Basic::U32), value, ConstU32(16));
    }
    const Sirit::Id low = module_.OpUConvert(T(Basic::U16), value);
    return module_.OpFConvert(T(Basic::F32), module_.OpBitcast(T(Basic::F16), low));
}

std::array<Sirit::Id, 4> Builder::SelectStorageComponents(
    const std::array<Sirit::Id, 4>& texel,
    const std::array<Core::ComponentSwizzle, 4>& mapping, Sirit::Id component_type,
    bool integer) {
    const Sirit::Id zero = integer ? ConstInt(component_type, 0) : ConstF32(0.0f);
    const Sirit::Id one = integer ? ConstInt(component_type, 1) : ConstF32(1.0f);
    std::array<Sirit::Id, 4> out{};
    for (u32 i = 0; i < 4; ++i) {
        const u32 select = u32(mapping[i]);
        out[i] = select >= u32(Core::ComponentSwizzle::Red)
                     ? texel[select - u32(Core::ComponentSwizzle::Red)]
                     : (select == u32(Core::ComponentSwizzle::One) ? one : zero);
    }
    return out;
}

Sirit::Id Builder::UnpackColor16(Sirit::Id bits, bool high, u32 mrt, Sirit::Id direct) {
    const Sirit::Id word = AsU32(bits);
    const Sirit::Id format =
        SpecConstantU32(stage_interface_.color_format_spec_base + mrt);
    const auto component = [&](Sirit::Id vector) {
        return module_.OpCompositeExtract(T(Basic::F32), vector, high ? 1u : 0u);
    };
    Sirit::Id result = UnpackHalf(word, high);
    const auto select = [&](Core::ColorExportFormat value, Sirit::Id vector) {
        const Sirit::Id match = module_.OpIEqual(T(Basic::Bool), format, ConstU32(u32(value)));
        result = module_.OpSelect(T(Basic::F32), match, component(vector), result);
    };
    select(Core::ColorExportFormat::AbgrUnorm16,
           module_.OpUnpackUnorm2x16(Vec(T(Basic::F32), 2), word));
    select(Core::ColorExportFormat::AbgrSnorm16,
           module_.OpUnpackSnorm2x16(Vec(T(Basic::F32), 2), word));
    if (direct.value != 0) {
        const Sirit::Id fp16 = module_.OpIEqual(
            T(Basic::Bool), format, ConstU32(u32(Core::ColorExportFormat::AbgrFp16)));
        result = module_.OpSelect(T(Basic::F32), fp16, direct, result);
    }
    return result;
}

Sirit::Id Builder::DegammaChannel(Sirit::Id value) {
    // The old frontend's ApplyGammaToLinear (ir/reinterpret.h): a value above 0.04045 follows
    // the sRGB curve; below it is a straight divide by 12.92. The divide is a multiply by the
    // reciprocal, exactly as the v1 IR emits it.
    const Sirit::Id curve = module_.OpPow(
        T(Basic::F32),
        module_.OpFMul(T(Basic::F32),
                       module_.OpFAdd(T(Basic::F32), value, ConstF32(0.055f)),
                       ConstF32(1.0f / 1.055f)),
        ConstF32(2.4f));
    const Sirit::Id linear = module_.OpFMul(T(Basic::F32), value, ConstF32(1.0f / 12.92f));
    return module_.OpSelect(
        T(Basic::F32),
        module_.OpFOrdGreaterThan(T(Basic::Bool), value, ConstF32(0.04045f)), curve, linear);
}

Sirit::Id Builder::ForceDegamma(Sirit::Id vector) {
    // Alpha is linear in both spaces and stays as the sample returned it.
    const std::array<Sirit::Id, 4> channels{
        DegammaChannel(module_.OpCompositeExtract(T(Basic::F32), vector, 0u)),
        DegammaChannel(module_.OpCompositeExtract(T(Basic::F32), vector, 1u)),
        DegammaChannel(module_.OpCompositeExtract(T(Basic::F32), vector, 2u)),
        module_.OpCompositeExtract(T(Basic::F32), vector, 3u)};
    return module_.OpCompositeConstruct(Vec(T(Basic::F32), 4), channels);
}

void Builder::ExtractImageDmask(const Ir::Inst& inst, const Ir::MemInfo& mem, Sirit::Id vec,
                                Sirit::Id sampled_type, const Core::ResourceBindingDesc* word_res) {
    const std::vector<u32> results = MemResults(inst.imm);
    u32 word = 0;
    for (u32 component = 0; component < 4; ++component) {
        if ((mem.dmask & (1u << component)) == 0) {
            continue;
        }
        const Sirit::Id scalar = module_.OpCompositeExtract(sampled_type, vec, component);
        if (word < results.size() && results[word] != Ir::NoValue) {
            SetValue(results[word], ImageResultBits(scalar, word_res), T(Basic::U32));
        }
        ++word;
    }
}

Builder::ImageOffset Builder::ParseImageOffset(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                               const Core::ResourceBindingDesc* res,
                                               u32 offset_index) {
    const auto args = program_.Args(inst);
    if (mem.address_arg + offset_index >= args.size()) {
        Fail("image_offset", "offset operand is missing");
        return {};
    }
    const u32 word = args[mem.address_arg + offset_index];
    u32 bits = 0;
    const u32 offset_components = res != nullptr ? ImageSpatialDimensions(res) : 2u;
    if (ConstantBits(program_, word, bits)) {
        std::vector<Sirit::Id> fields;
        fields.reserve(offset_components);
        for (u32 i = 0; i < offset_components; ++i) {
            const s32 field = s32((bits >> (i * 8)) & 0x3Fu);
            const s32 sign_extended = field >= 32 ? field - 64 : field;
            fields.push_back(ConstInt(T(Basic::I32), u32(sign_extended)));
        }
        if (offset_components == 1) {
            return {fields[0], true};
        }
        // ConstOffset must be a constant object: OpCompositeConstruct of constants is
        // not constant, so use OpConstantComposite for the packed-field vector.
        return {module_.ConstantComposite(Vec(T(Basic::I32), offset_components), fields), true};
    }
    // A runtime packed offset: no ConstOffset (SPIR-V requires a constant there). A
    // gather passes the fields as the Offset operand; a sample folds them into its
    // normalized coordinate below (SPIR-V allows Offset only on gathers).
    const Sirit::Id packed = AsU32(Value(args[mem.address_arg + offset_index]));
    const auto field = [&](u32 bit) {
        Sirit::Id value = module_.OpShiftRightLogical(T(Basic::U32), packed, ConstU32(bit));
        value = module_.OpBitwiseAnd(T(Basic::U32), value, ConstU32(0x3Fu));
        value = module_.OpShiftLeftLogical(T(Basic::U32), value, ConstU32(26));
        return module_.OpShiftRightArithmetic(T(Basic::I32), AsI32(value), ConstU32(26));
    };
    std::vector<Sirit::Id> fields;
    fields.reserve(offset_components);
    for (u32 i = 0; i < offset_components; ++i) {
        fields.push_back(field(i * 8));
    }
    if (offset_components == 1) {
        return {fields[0], false};
    }
    return {module_.OpCompositeConstruct(Vec(T(Basic::I32), offset_components), fields), false};
}

Sirit::Id Builder::LoadSampledImage(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                    const ImageCtx& ctx, u32& sampler_slot) {
    sampler_slot =
        inst.imm < node_sampler_slots_.size() ? node_sampler_slots_[inst.imm] : Core::NoResourceSlot;
    const auto args = program_.Args(inst);
    Sirit::Id sampler{};
    if (sampler_slot == Core::NoResourceSlot) {
        if (custom_emitter_ == nullptr ||
            !custom_emitter_->TryLoadSampler(*this, inst, mem, Core::NoResourceSlot, sampler)) {
            const u32 sampler_root =
                mem.sampler_arg != Ir::NoArg && mem.sampler_arg < args.size()
                    ? ConstantRoot(args[mem.sampler_arg])
                    : 0xFFFFFFFFu;
            sampler = module_.OpLoad(module_.TypeSampler(), FallbackSampler(sampler_root));
        }
    } else {
        sampler = LoadSampler(inst, mem, sampler_slot);
    }
    if (sampler.value == 0) {
        return {};
    }
    const Sirit::Id sampled = module_.OpSampledImage(
        module_.TypeSampledImage(ctx.image_type), ctx.image, sampler);
    if (custom_emitter_ != nullptr &&
        custom_emitter_->RequiresNonUniformSampledImage(*this, inst, mem)) {
        module_.Decorate(sampled, spv::Decoration::NonUniform);
    }
    return sampled;
}

Sirit::Id Builder::ScaleUnnormalizedCoord(const ImageCtx& ctx, Sirit::Id coordinate) {
    module_.AddCapability(spv::Capability::ImageQuery);
    const u32 spatial = ctx.resource != nullptr ? ImageSpatialDimensions(ctx.resource) : 2u;
    const u32 count =
        ctx.resource != nullptr ? ImageCoordinateCount(ctx.resource) : (ctx.arrayed ? 3u : 2u);
    // OpImageQuerySizeLod's result has one component per spatial dimension plus the
    // array layer: the coordinate arity, not the spatial one (a cube T# is a 2-D array
    // view). A 1-D array's extent is the first component of a vec2.
    const Sirit::Id size = module_.OpImageQuerySizeLod(
        count == 1 ? T(Basic::U32) : Vec(T(Basic::U32), count), ctx.image, ConstU32(0));
    const auto extent = [&](u32 dimension) {
        return module_.OpConvertUToF(
            T(Basic::F32),
            count == 1 ? size
                       : module_.OpCompositeExtract(T(Basic::U32), size, dimension));
    };
    if (count == 1) {
        return module_.OpFDiv(T(Basic::F32), coordinate, extent(0));
    }
    // The array layer/cube face is an index, not a spatial coordinate: it keeps the
    // value the emitter already converted.
    std::vector<Sirit::Id> components;
    components.reserve(count);
    for (u32 i = 0; i < count; ++i) {
        Sirit::Id value = module_.OpCompositeExtract(T(Basic::F32), coordinate, i);
        if (i < spatial) {
            value = module_.OpFDiv(T(Basic::F32), value, extent(i));
        }
        components.push_back(value);
    }
    return module_.OpCompositeConstruct(Vec(T(Basic::F32), count), components);
}

bool Builder::EmitImage(const Ir::Inst& inst, const Ir::MemInfo& mem) {
    const u32 slot = MemSlot(inst);
    const bool fallback = slot == Core::NoResourceSlot || slot >= resources_.size();
    if (fallback && mem.kind == Ir::MemKind::ImageStore) {
        return Fail("dynamic_resource", "storage image");
    }
    const Core::ResourceBindingDesc* resource = fallback ? nullptr : &resources_[slot];
    const bool arrayed =
        resource != nullptr
            ? (resource->arrayed || (resource->usage_mask & Core::UsageArray) != 0)
            : (mem.flags & Ir::MemDa) != 0;
    const u32 mods = mem.image_mods;
    const u32 modifier_words = ImageModifierWords(mods, resource);
    const bool lod_clamp = (mods & Ir::ImageModBit(Ir::ImageModLodClamp)) != 0;
    (void)lod_clamp;
    const bool integer_coordinate =
        mem.kind == Ir::MemKind::ImageLoad || mem.kind == Ir::MemKind::ImageStore;
    const bool sampled = mem.kind == Ir::MemKind::ImageSample ||
                         mem.kind == Ir::MemKind::ImageGather;
    const bool cube_sample = resource != nullptr && resource->cube_coords && sampled;
    const u32 coordinate_base = integer_coordinate ? 0 : modifier_words;
    const Sirit::Id coordinate = ImageCoordinate(inst, mem, arrayed, resource, integer_coordinate,
                                                 coordinate_base, cube_sample);
    const Sirit::Id sampled_type = ImageSampledType(resource);
    const Sirit::Id image_type =
        fallback ? module_.TypeImage(T(Basic::F32), spv::Dim::Dim2D, 1, false, false, 1,
                                     spv::ImageFormat::Unknown)
                 : ImageType(*resource);
    const Sirit::Id image =
        fallback ? module_.OpLoad(image_type, FallbackImage(DescriptorRoot(inst, mem)))
                 : LoadImage(inst, mem, slot, image_type);
    if (image.value == 0) {
        return false;
    }
    const ImageCtx ctx{slot, resource, arrayed, mods, coordinate, sampled_type, image_type,
                       image};
    switch (mem.kind) {
    case Ir::MemKind::ImageQuery:
        return EmitImageQuery(inst, mem, ctx);
    case Ir::MemKind::ImageSample:
    case Ir::MemKind::ImageGather:
        return EmitImageSampleOrGather(inst, mem, ctx);
    case Ir::MemKind::ImageLoad:
    case Ir::MemKind::ImageStore:
        return EmitImageLoadStore(inst, mem, ctx);
    default:
        return Fail("image_kind", "unsupported image operation");
    }
}

bool Builder::EmitImageQuery(const Ir::Inst& inst, const Ir::MemInfo& mem, const ImageCtx& ctx) {
    module_.AddCapability(spv::Capability::ImageQuery);
    const std::string_view name =
        mem.name < program_.mem_names.size() ? std::string_view(program_.mem_names[mem.name])
                                             : std::string_view("?");
    const std::vector<u32> results = MemResults(inst.imm);
    const auto store = [&](u32 word, Sirit::Id value) {
        if (word < results.size() && results[word] != Ir::NoValue) {
            SetValue(results[word], NoteType(value, T(Basic::U32)), T(Basic::U32));
        }
    };
    if (mem.image_query_op == Ir::ImageQueryOp::ResInfo) {
        const auto args = program_.Args(inst);
        const Sirit::Id lod = AsU32(Value(args[mem.address_arg]));
        const u32 dimensions = ctx.resource != nullptr ? ImageCoordinateCount(ctx.resource)
                                                       : (ctx.arrayed ? 3u : 2u);
        const Sirit::Id size = module_.OpImageQuerySizeLod(
            dimensions == 1 ? T(Basic::U32) : Vec(T(Basic::U32), dimensions), ctx.image, lod);
        const auto component = [&](u32 index) {
            return module_.OpCompositeExtract(T(Basic::U32), size, index);
        };
        const Sirit::Id width = dimensions == 1 ? size : component(0);
        const Sirit::Id height = dimensions >= 2 ? component(1) : ConstU32(0);
        const Sirit::Id depth = dimensions >= 3 ? component(2) : ConstU32(0);
        const Sirit::Id levels = module_.OpImageQueryLevels(T(Basic::U32), ctx.image);
        const std::array<Sirit::Id, 4> components{width, height, depth, levels};
        u32 word = 0;
        for (u32 bit = 0; bit < 4; ++bit) {
            if ((mem.dmask & (1u << bit)) != 0) {
                store(word++, components[bit]);
            }
        }
        return true;
    }
    if (mem.image_query_op != Ir::ImageQueryOp::Lod) {
        return Fail("image_query", std::string(name));
    }
    u32 sampler_slot = 0;
    const Sirit::Id sampled = LoadSampledImage(inst, mem, ctx, sampler_slot);
    if (sampled.value == 0) {
        return false;
    }
    const Sirit::Id coordinate =
        ImageCoordinate(inst, mem, ctx.arrayed, ctx.resource, false, 0, false);
    const u32 lod_coordinates = ctx.resource != nullptr ? ImageCoordinateCount(ctx.resource)
                                                        : (ctx.arrayed ? 3u : 2u);
    const Sirit::Id lod = module_.OpImageQueryLod(
        lod_coordinates == 1 ? T(Basic::F32) : Vec(T(Basic::F32), lod_coordinates), sampled,
        coordinate);
    u32 word = 0;
    for (u32 bit = 0; bit < 2; ++bit) {
        if ((mem.dmask & (1u << bit)) == 0) {
            continue;
        }
        const Sirit::Id scalar = module_.OpCompositeExtract(T(Basic::F32), lod, bit);
        store(word++, module_.OpBitcast(T(Basic::U32), scalar));
    }
    return true;
}

bool Builder::EmitImageSampleOrGather(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                      const ImageCtx& ctx) {
    u32 sampler_slot = 0;
    const Sirit::Id sampled = LoadSampledImage(inst, mem, ctx, sampler_slot);
    if (sampled.value == 0) {
        return false;
    }
    const Core::ResourceBindingDesc* smp_res =
        sampler_slot == Core::NoResourceSlot ? nullptr : ResourceAt(sampler_slot);
    const Sirit::Id sample_coordinate =
        (smp_res != nullptr && smp_res->force_unnormalized)
            ? ScaleUnnormalizedCoord(ctx, ctx.coordinate)
            : ctx.coordinate;
    const bool has_offset = (ctx.mods & Ir::ImageModBit(Ir::ImageModOffset)) != 0;
    const bool has_pcf = (ctx.mods & Ir::ImageModBit(Ir::ImageModPcf)) != 0;
    const bool force_degamma = smp_res != nullptr && smp_res->force_degamma &&
                               !(ctx.resource != nullptr && ctx.resource->is_srgb);
    const bool float_samples =
        ctx.resource == nullptr || ctx.resource->sample_class == Core::SampleClass::Float;
    const bool no_conversion = (force_degamma && float_samples) || has_pcf;
    ImageOffset offset{};
    if (has_offset) {
        offset = ParseImageOffset(inst, mem, ctx.resource, 0);
        if (offset.value.value == 0) {
            return false;
        }
    }
    if (mem.kind == Ir::MemKind::ImageGather) {
        return EmitImageGather(inst, mem, ctx, sampled, sample_coordinate, offset, has_offset,
                               force_degamma, float_samples, no_conversion);
    }
    return EmitImageSample(inst, mem, ctx, sampled, sample_coordinate, offset, has_offset,
                           force_degamma, float_samples, no_conversion);
}

bool Builder::EmitImageGather(const Ir::Inst& inst, const Ir::MemInfo& mem, const ImageCtx& ctx,
                              Sirit::Id sampled, Sirit::Id sample_coordinate,
                              const ImageOffset& offset, bool has_offset, bool force_degamma,
                              bool float_samples, bool no_conversion) {
    const auto args = program_.Args(inst);
    const auto argument = [&](u32 index) { return Value(args[mem.address_arg + index]); };
    const bool has_bias = (ctx.mods & Ir::ImageModBit(Ir::ImageModLodBias)) != 0;
    const bool has_pcf = (ctx.mods & Ir::ImageModBit(Ir::ImageModPcf)) != 0;
    const bool level0 = (ctx.mods & Ir::ImageModBit(Ir::ImageModLevel0)) != 0;
    const u32 compare_index = (has_offset ? 1u : 0u) + (has_bias ? 1u : 0u);
    const u32 channel = std::countr_zero(u32(mem.dmask));
    if (level0 && (mem.image_mods & (Ir::ImageModBit(Ir::ImageModLodBias) |
                                     Ir::ImageModBit(Ir::ImageModDerivative) |
                                     Ir::ImageModBit(Ir::ImageModLod))) != 0) {
        return Fail("image_modifier", "gather LZ with an LOD operand");
    }
    const bool gather_opt = gather_opt_;
    const u32 gather_live = gather_opt ? (MemLiveMask(inst.imm, true) & 0xFu) : 0xFu;
    if (gather_opt && gather_live == 0u) {
        const std::vector<u32> dead_res = MemResults(inst.imm);
        for (u32 r : dead_res) {
            if (r != Ir::NoValue) {
                SetValue(r, ConstU32(0u), T(Basic::U32));
            }
        }
        return true;
    }
    const bool single_mip_native = gather_opt && stage_ == Core::ShaderStage::Fragment &&
                                   (mem.flags & Ir::MemUnrm) == 0 &&
                                   ctx.resource != nullptr && !ctx.resource->cube_coords &&
                                   (ctx.resource->opaque_frontend_key & 1ull) != 0ull;
    if (level0 && !single_mip_native) {
        module_.AddCapability(spv::Capability::ImageQuery);
        const bool layered =
            ctx.arrayed || (ctx.resource != nullptr && ctx.resource->cube_coords);
        const u32 dimensions = layered ? 3 : 2;
        const Sirit::Id size = module_.OpImageQuerySizeLod(
            Vec(T(Basic::U32), dimensions), ctx.image, ConstU32(0));
        const Sirit::Id width = module_.OpConvertUToF(
            T(Basic::F32), module_.OpCompositeExtract(T(Basic::U32), size, 0));
        const Sirit::Id height = module_.OpConvertUToF(
            T(Basic::F32), module_.OpCompositeExtract(T(Basic::U32), size, 1));
        Sirit::Id t_x = module_.OpCompositeExtract(T(Basic::F32), sample_coordinate, 0);
        Sirit::Id t_y = module_.OpCompositeExtract(T(Basic::F32), sample_coordinate, 1);
        if ((mem.flags & Ir::MemUnrm) == 0) {
            t_x = module_.OpFMul(T(Basic::F32), t_x, width);
            t_y = module_.OpFMul(T(Basic::F32), t_y, height);
        }
        t_x = module_.OpFSub(T(Basic::F32), t_x, ConstF32(0.5f));
        t_y = module_.OpFSub(T(Basic::F32), t_y, ConstF32(0.5f));
        if (has_offset) {
            const Sirit::Id off_x = module_.OpConvertSToF(
                T(Basic::F32), module_.OpCompositeExtract(T(Basic::I32), offset.value, 0));
            const Sirit::Id off_y = module_.OpConvertSToF(
                T(Basic::F32), module_.OpCompositeExtract(T(Basic::I32), offset.value, 1));
            t_x = module_.OpFAdd(T(Basic::F32), t_x, off_x);
            t_y = module_.OpFAdd(T(Basic::F32), t_y, off_y);
        }
        const Sirit::Id base_x = module_.OpFloor(T(Basic::F32), t_x);
        const Sirit::Id base_y = module_.OpFloor(T(Basic::F32), t_y);
        const Sirit::Id layer =
            layered ? module_.OpCompositeExtract(T(Basic::F32), ctx.coordinate, 2) : Sirit::Id{};
        const Sirit::Id dref = has_pcf ? AsF32(argument(compare_index)) : Sirit::Id{};
        const auto centre = [&](Sirit::Id base, Sirit::Id extent, u32 delta) {
            const Sirit::Id value = module_.OpFAdd(
                T(Basic::F32), base, ConstF32(0.5f + static_cast<float>(delta)));
            return module_.OpFDiv(T(Basic::F32), value, extent);
        };
        const std::vector<u32> results = MemResults(inst.imm);
        for (u32 texel = 0; texel < 4; ++texel) {
            if (gather_opt && (gather_live & (1u << texel)) == 0u) {
                if (texel < results.size() && results[texel] != Ir::NoValue) {
                    SetValue(results[texel], ConstU32(0u), T(Basic::U32));
                }
                continue;
            }
            const u32 dx = texel & 1u;
            const u32 dy = texel >> 1;
            std::vector<Sirit::Id> components{centre(base_x, width, dx),
                                              centre(base_y, height, dy)};
            if (layered) {
                components.push_back(layer);
            }
            const Sirit::Id at =
                module_.OpCompositeConstruct(Vec(T(Basic::F32), dimensions), components);
            Sirit::Id value{};
            if (has_pcf) {
                value = module_.OpImageSampleDrefExplicitLod(
                    T(Basic::F32), sampled, at, dref,
                    spv::ImageOperandsMask::Lod, ConstF32(0.0f));
            } else {
                const Sirit::Id texels = module_.OpImageSampleExplicitLod(
                    Vec(ctx.sampled_type, 4), sampled, at,
                    spv::ImageOperandsMask::Lod, ConstF32(0.0f));
                value = module_.OpCompositeExtract(ctx.sampled_type, texels, channel);
            }
            if (force_degamma && float_samples && !has_pcf) {
                value = DegammaChannel(value);
            }
            if (texel < results.size() && results[texel] != Ir::NoValue) {
                SetValue(results[texel],
                         ImageResultBits(value, no_conversion ? nullptr : ctx.resource),
                         T(Basic::U32));
            }
        }
        return true;
    }
    if (stage_ != Core::ShaderStage::Fragment) {
        return Fail("image_stage", "gather outside a fragment program");
    }
    spv::ImageOperandsMask mask = spv::ImageOperandsMask::MaskNone;
    std::vector<Sirit::Id> operands;
    if (has_offset) {
        module_.AddCapability(spv::Capability::ImageGatherExtended);
        mask = spv::ImageOperandsMask::Offset;
        operands.push_back(offset.value);
    }
    Sirit::Id result{};
    if (has_pcf) {
        const Sirit::Id dref = AsF32(argument(compare_index));
        result = has_offset
                     ? module_.OpImageDrefGather(Vec(T(Basic::F32), 4), sampled,
                                                 sample_coordinate, dref, mask, operands)
                     : module_.OpImageDrefGather(Vec(T(Basic::F32), 4), sampled,
                                                 sample_coordinate, dref);
    } else {
        result = has_offset
                     ? module_.OpImageGather(Vec(ctx.sampled_type, 4), sampled,
                                             sample_coordinate, ConstU32(channel), mask,
                                             operands)
                     : module_.OpImageGather(Vec(ctx.sampled_type, 4), sampled,
                                             sample_coordinate, ConstU32(channel));
    }
    const std::vector<u32> results = MemResults(inst.imm);
    for (u32 texel = 0; texel < 4; ++texel) {
        if (texel >= results.size() || results[texel] == Ir::NoValue) {
            continue;
        }
        const Sirit::Id scalar = module_.OpCompositeExtract(
            has_pcf ? T(Basic::F32) : ctx.sampled_type, result, texel);
        const Sirit::Id converted =
            force_degamma && float_samples && !has_pcf ? DegammaChannel(scalar) : scalar;
        SetValue(results[texel],
                 ImageResultBits(converted, no_conversion ? nullptr : ctx.resource), T(Basic::U32));
    }
    return true;
}

bool Builder::EmitImageSample(const Ir::Inst& inst, const Ir::MemInfo& mem, const ImageCtx& ctx,
                              Sirit::Id sampled, Sirit::Id sample_coordinate,
                              const ImageOffset& offset, bool has_offset, bool force_degamma,
                              bool float_samples, bool no_conversion) {
    const auto args = program_.Args(inst);
    const auto argument = [&](u32 index) { return Value(args[mem.address_arg + index]); };
    const bool has_bias = (ctx.mods & Ir::ImageModBit(Ir::ImageModLodBias)) != 0;
    const bool has_pcf = (ctx.mods & Ir::ImageModBit(Ir::ImageModPcf)) != 0;
    const bool has_deriv =
        (ctx.mods & (Ir::ImageModBit(Ir::ImageModDerivative) |
                     Ir::ImageModBit(Ir::ImageModCoarseDerivative))) != 0;
    const bool level0 = (ctx.mods & Ir::ImageModBit(Ir::ImageModLevel0)) != 0;
    const bool lod_operand = (ctx.mods & Ir::ImageModBit(Ir::ImageModLod)) != 0;
    const bool fragment = stage_ == Core::ShaderStage::Fragment;
    const u32 bias_index = has_offset ? 1u : 0u;
    const u32 compare_index = (has_offset ? 1u : 0u) + (has_bias ? 1u : 0u);
    const u32 derivative_index = compare_index + (has_pcf ? 1u : 0u);
    Sirit::Id sample_coord = sample_coordinate;
    if (has_offset && !offset.constant) {
        module_.AddCapability(spv::Capability::ImageQuery);
        const u32 spatial = ctx.resource != nullptr ? ImageSpatialDimensions(ctx.resource) : 2u;
        const u32 count =
            ctx.resource != nullptr ? ImageCoordinateCount(ctx.resource) : (ctx.arrayed ? 3u : 2u);
        const Sirit::Id size = module_.OpImageQuerySizeLod(
            count == 1 ? T(Basic::U32) : Vec(T(Basic::U32), count), ctx.image, ConstU32(0));
        const auto extent = [&](u32 dimension) {
            return module_.OpConvertUToF(
                T(Basic::F32),
                count == 1 ? size
                           : module_.OpCompositeExtract(T(Basic::U32), size, dimension));
        };
        const auto offset_component = [&](u32 dimension) {
            const Sirit::Id field =
                spatial == 1 ? offset.value
                             : module_.OpCompositeExtract(T(Basic::I32), offset.value, dimension);
            return module_.OpConvertSToF(T(Basic::F32), field);
        };
        const auto shifted = [&](u32 dimension) {
            return module_.OpFDiv(T(Basic::F32), offset_component(dimension), extent(dimension));
        };
        if (count == 1) {
            sample_coord = module_.OpFAdd(T(Basic::F32), sample_coord, shifted(0));
        } else {
            std::vector<Sirit::Id> components;
            components.reserve(count);
            for (u32 i = 0; i < count; ++i) {
                Sirit::Id value = module_.OpCompositeExtract(T(Basic::F32), sample_coord, i);
                if (i < spatial) {
                    value = module_.OpFAdd(T(Basic::F32), value, shifted(i));
                }
                components.push_back(value);
            }
            sample_coord = module_.OpCompositeConstruct(Vec(T(Basic::F32), count), components);
        }
    }
    if (has_bias && !fragment) {
        return Fail("image_stage", "bias outside a fragment program");
    }
    spv::ImageOperandsMask mask = spv::ImageOperandsMask::MaskNone;
    std::vector<Sirit::Id> operands;
    const auto add = [&](spv::ImageOperandsMask operand_mask, Sirit::Id value) {
        mask = static_cast<spv::ImageOperandsMask>(
            static_cast<u32>(mask) | static_cast<u32>(operand_mask));
        operands.push_back(value);
    };
    if (has_bias) {
        add(spv::ImageOperandsMask::Bias, AsF32(argument(bias_index)));
    }
    if (lod_operand) {
        add(spv::ImageOperandsMask::Lod, LodValue(inst, mem, ctx.arrayed, ctx.resource));
    } else if (!has_deriv && (level0 || !fragment)) {
        add(spv::ImageOperandsMask::Lod, ConstF32(0.0f));
    }
    if (has_deriv) {
        const u32 spatial = ctx.resource != nullptr ? ImageSpatialDimensions(ctx.resource) : 2u;
        const auto derivative = [&](u32 first) -> Sirit::Id {
            if (spatial == 1) {
                return AsF32(argument(derivative_index + first));
            }
            std::vector<Sirit::Id> components;
            components.reserve(spatial);
            for (u32 i = 0; i < spatial; ++i) {
                components.push_back(AsF32(argument(derivative_index + first + i)));
            }
            return module_.OpCompositeConstruct(Vec(T(Basic::F32), spatial), components);
        };
        const Sirit::Id dx = derivative(0);
        const Sirit::Id dy = derivative(spatial);
        // Grad carries two ids under one mask bit; the second does not set a bit again.
        add(spv::ImageOperandsMask::Grad, dx);
        operands.push_back(dy);
    }
    if (has_offset && offset.constant) {
        add(spv::ImageOperandsMask::ConstOffset, offset.value);
    }
    Sirit::Id result{};
    if (has_pcf) {
        const Sirit::Id compare = AsF32(argument(compare_index));
        const bool has_lod =
            (static_cast<u32>(mask) & static_cast<u32>(spv::ImageOperandsMask::Lod)) != 0;
        if (has_lod || has_deriv) {
            result = module_.OpImageSampleDrefExplicitLod(
                T(Basic::F32), sampled, sample_coord, compare, mask, operands);
        } else {
            result = operands.empty()
                         ? module_.OpImageSampleDrefImplicitLod(T(Basic::F32), sampled,
                                                                sample_coord, compare)
                         : module_.OpImageSampleDrefImplicitLod(T(Basic::F32), sampled,
                                                                sample_coord, compare, mask,
                                                                operands);
        }
        // The compare result is returned in R, G and B; alpha is one (the old frontend's
        // IMAGE_SAMPLE_C write-back).
        result = module_.OpCompositeConstruct(Vec(T(Basic::F32), 4), result, result, result,
                                              ConstF32(1.0f));
    } else {
        const bool explicit_lod =
            (static_cast<u32>(mask) & static_cast<u32>(spv::ImageOperandsMask::Lod)) != 0;
        // An integer T# samples as uvec4/ivec4; the fetched words go to the result VGPRs
        // unchanged (ImageResultBits bitcasts an SInt texel).
        if (explicit_lod || has_deriv) {
            result = module_.OpImageSampleExplicitLod(Vec(ctx.sampled_type, 4), sampled,
                                                      sample_coord, mask, operands);
        } else {
            result = operands.empty()
                         ? module_.OpImageSampleImplicitLod(Vec(ctx.sampled_type, 4), sampled,
                                                            sample_coord)
                         : module_.OpImageSampleImplicitLod(Vec(ctx.sampled_type, 4), sampled,
                                                            sample_coord, mask, operands);
        }
    }
    if (force_degamma && float_samples) {
        // Applied after the sample, as the old frontend's PatchImageSample does; alpha is
        // linear in both spaces and keeps the sampled value.
        result = ForceDegamma(result);
    }
    ExtractImageDmask(inst, mem, result, ctx.sampled_type,
                      no_conversion ? nullptr : ctx.resource);
    return true;
}

bool Builder::EmitImageLoadStore(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                 const ImageCtx& ctx) {
    constexpr u16 kRuntimeStorageSwizzle = 0xFFFFu;
    const auto args = program_.Args(inst);
    const auto emit_runtime_storage_swizzle = [&](const std::array<Sirit::Id, 4>& src,
                                                  bool is_store,
                                                  bool integer) -> std::array<Sirit::Id, 4> {
        const auto u32_t = T(Basic::U32);
        const auto b1_t = T(Basic::Bool);
        const Sirit::Id d1 = AsU32(Value(args[mem.resource_arg + 1u]));
        const Sirit::Id d3 = AsU32(Value(args[mem.resource_arg + 3u]));
        const Sirit::Id dfmt = module_.OpBitFieldUExtract(u32_t, d1, ConstU32(20u), ConstU32(6u));
        const auto eq_u32 = [&](Sirit::Id a, u32 c) { return module_.OpIEqual(b1_t, a, ConstU32(c)); };
        const auto sel_u32 = [&](Sirit::Id c, Sirit::Id a, Sirit::Id b) {
            return module_.OpSelect(u32_t, c, a, b);
        };
        std::array<Sirit::Id, 4> sel{};
        for (u32 k = 0; k < 4u; ++k) {
            sel[k] = module_.OpBitFieldUExtract(u32_t, d3, ConstU32(3u * k), ConstU32(3u));
        }
        const Sirit::Id is_rev = eq_u32(dfmt, 8u);
        const Sirit::Id is_xz = eq_u32(dfmt, 7u);
        const Sirit::Id is_single = module_.OpLogicalOr(
            b1_t, eq_u32(dfmt, 1u),
            module_.OpLogicalOr(b1_t, eq_u32(dfmt, 2u), eq_u32(dfmt, 4u)));
        std::array<Sirit::Id, 4> mapped{};
        mapped[0] = sel_u32(is_rev, sel[3], sel_u32(is_xz, sel[2], sel[0]));
        mapped[1] = sel_u32(is_rev, sel[2], sel[1]);
        mapped[2] = sel_u32(is_rev, sel[1], sel_u32(is_xz, sel[0], sel[2]));
        mapped[3] = sel_u32(is_rev, sel[0], sel[3]);
        for (u32 k = 0; k < 4u; ++k) {
            const Sirit::Id a2r = sel_u32(eq_u32(sel[k], 7u), ConstU32(4u), sel[k]);
            mapped[k] = sel_u32(is_single, a2r, mapped[k]);
        }
        const Sirit::Id zero_v = integer ? ConstInt(ctx.sampled_type, 0) : ConstF32(0.0f);
        const Sirit::Id one_v = integer ? ConstInt(ctx.sampled_type, 1) : ConstF32(1.0f);
        std::array<Sirit::Id, 4> out{};
        if (!is_store) {
            for (u32 k = 0; k < 4u; ++k) {
                Sirit::Id v = zero_v;
                v = module_.OpSelect(ctx.sampled_type, eq_u32(mapped[k], 1u), one_v, v);
                v = module_.OpSelect(ctx.sampled_type, eq_u32(mapped[k], 4u), src[0], v);
                v = module_.OpSelect(ctx.sampled_type, eq_u32(mapped[k], 5u), src[1], v);
                v = module_.OpSelect(ctx.sampled_type, eq_u32(mapped[k], 6u), src[2], v);
                v = module_.OpSelect(ctx.sampled_type, eq_u32(mapped[k], 7u), src[3], v);
                out[k] = v;
            }
        } else {
            for (u32 c = 0; c < 4u; ++c) {
                Sirit::Id v = zero_v;
                for (u32 k = 4u; k-- > 0;) {
                    v = module_.OpSelect(ctx.sampled_type, eq_u32(mapped[k], 4u + c), src[k], v);
                }
                out[c] = v;
            }
        }
        return out;
    };
    const bool has_tsharp_args =
        mem.resource_arg != Ir::NoArg && mem.resource_arg + 4u <= args.size();
    if (mem.kind == Ir::MemKind::ImageLoad) {
        Sirit::Id result{};
        if (ctx.resource != nullptr && IsStorageImageUsage(*ctx.resource)) {
            result = module_.OpImageRead(Vec(ctx.sampled_type, 4), ctx.image, ctx.coordinate);
            if (ctx.resource->storage_swizzle == kRuntimeStorageSwizzle && has_tsharp_args) {
                std::array<Sirit::Id, 4> texel{};
                for (u32 i = 0; i < 4; ++i) {
                    texel[i] = module_.OpCompositeExtract(ctx.sampled_type, result, i);
                }
                const auto selected = emit_runtime_storage_swizzle(
                    texel, false, ctx.resource->sample_class != Core::SampleClass::Float);
                result = module_.OpCompositeConstruct(
                    Vec(ctx.sampled_type, 4),
                    std::vector<Sirit::Id>{selected[0], selected[1], selected[2], selected[3]});
            } else if (ctx.resource->storage_swizzle != 0 &&
                       ctx.resource->storage_swizzle != kRuntimeStorageSwizzle) {
                std::array<Sirit::Id, 4> texel{};
                for (u32 i = 0; i < 4; ++i) {
                    texel[i] = module_.OpCompositeExtract(ctx.sampled_type, result, i);
                }
                const auto unpacked = Core::SwizzleMapping::Unpack(ctx.resource->storage_swizzle);
                const auto selected = SelectStorageComponents(
                    texel, unpacked.components, ctx.sampled_type,
                    ctx.resource->sample_class != Core::SampleClass::Float);
                result = module_.OpCompositeConstruct(Vec(ctx.sampled_type, 4), selected);
            }
            ExtractImageDmask(inst, mem, result, ctx.sampled_type, ctx.resource);
            return true;
        }
        const bool explicit_load =
            (ctx.mods & Ir::ImageModBit(Ir::ImageModLod)) != 0 ||
            (ctx.mods & Ir::ImageModBit(Ir::ImageModLevel0)) != 0;
        const Sirit::Id lod = explicit_load
                                  ? module_.OpConvertFToU(T(Basic::U32),
                                                          LodValue(inst, mem, ctx.arrayed,
                                                                   ctx.resource))
                                  : ConstU32(0);
        result = module_.OpImageFetch(Vec(ctx.sampled_type, 4), ctx.image, ctx.coordinate,
                                      spv::ImageOperandsMask::Lod, lod);
        ExtractImageDmask(inst, mem, result, ctx.sampled_type, ctx.resource);
        return true;
    }
    const bool integer_store =
        ctx.resource != nullptr && ctx.resource->sample_class != Core::SampleClass::Float;
    const auto store_component = [&](Sirit::Id value) {
        return integer_store
                   ? (ctx.resource->sample_class == Core::SampleClass::SInt ? AsI32(value)
                                                                            : AsU32(value))
                   : AsF32(value);
    };
    const Sirit::Id zero = integer_store ? ConstInt(ctx.sampled_type, 0) : ConstF32(0.0f);
    std::vector<Sirit::Id> components;
    components.reserve(4);
    u32 word = 0;
    for (u32 component = 0; component < 4; ++component) {
        if ((mem.dmask & (1u << component)) != 0 && word < mem.data_words) {
            components.push_back(store_component(Value(args[mem.data_arg + word])));
            ++word;
        } else {
            components.push_back(zero);
        }
    }
    if (ctx.resource != nullptr && ctx.resource->storage_swizzle == kRuntimeStorageSwizzle &&
        has_tsharp_args) {
        const std::array<Sirit::Id, 4> written{components[0], components[1], components[2],
                                               components[3]};
        const auto stored = emit_runtime_storage_swizzle(written, true, integer_store);
        components.assign(stored.begin(), stored.end());
    } else if (ctx.resource != nullptr && ctx.resource->storage_swizzle != 0 &&
               ctx.resource->storage_swizzle != kRuntimeStorageSwizzle) {
        const std::array<Sirit::Id, 4> written{components[0], components[1], components[2],
                                               components[3]};
        const auto unpacked = Core::SwizzleMapping::Unpack(ctx.resource->storage_swizzle);
        const auto stored = SelectStorageComponents(written, InvertSwizzle(unpacked.components),
                                                    ctx.sampled_type, integer_store);
        components.assign(stored.begin(), stored.end());
    }
    Sirit::Id merge{};
    if (!BeginExecGuard(inst, mem, merge)) {
        return false;
    }
    module_.OpImageWrite(ctx.image, ctx.coordinate,
                         module_.OpCompositeConstruct(Vec(ctx.sampled_type, 4), components));
    EndExecGuard(merge);
    return true;
}

bool Builder::EmitImageAtomic(const Ir::Inst& inst, const Ir::MemInfo& mem) {
    if (custom_emitter_ != nullptr) {
        bool handled = false;
        const bool ok = custom_emitter_->TryEmitImageAtomic(*this, inst, mem, handled);
        if (handled) {
            return ok;
        }
    }
    const std::string_view name =
        mem.name < program_.mem_names.size() ? std::string_view(program_.mem_names[mem.name])
                                             : std::string_view("?");
    if (stage_ != Core::ShaderStage::Compute) {
        return Fail("image_atomic", std::string(name));
    }
    const u32 slot = MemSlot(inst);
    if (slot == Core::NoResourceSlot || slot >= resources_.size() ||
        resources_[slot].kind != Core::ResourceKind::Image) {
        return Fail("dynamic_resource", std::string(name));
    }
    const Core::ResourceBindingDesc& resource = resources_[slot];
    if (!IsStorageImageUsage(resource)) {
        return Fail("image_atomic", std::string(name) + " needs a storage image");
    }
    Sirit::Id scalar_type{};
    if (resource.storage_format == Core::ImageFormatClass::R32Uint) {
        scalar_type = T(Basic::U32);
    } else if (resource.storage_format == Core::ImageFormatClass::R32Sint) {
        scalar_type = T(Basic::I32);
    } else {
        return Fail("image_atomic_format", std::string(name));
    }
    const Ir::AtomicOp op = mem.atomic_op;
    switch (op) {
    case Ir::AtomicOp::Swap:
    case Ir::AtomicOp::CmpSwap:
    case Ir::AtomicOp::Add:
    case Ir::AtomicOp::Sub:
    case Ir::AtomicOp::SMin:
    case Ir::AtomicOp::UMin:
    case Ir::AtomicOp::SMax:
    case Ir::AtomicOp::UMax:
    case Ir::AtomicOp::And:
    case Ir::AtomicOp::Or:
    case Ir::AtomicOp::Xor:
    case Ir::AtomicOp::Inc:
    case Ir::AtomicOp::Dec:
        break;
    default:
        // Float/unknown atomics are not supported without device float atomic features.
        return Fail("image_atomic", std::string(name));
    }
    const bool implicit = op == Ir::AtomicOp::Inc || op == Ir::AtomicOp::Dec;
    const u32 data_words = op == Ir::AtomicOp::CmpSwap ? 2u : implicit ? 0u : 1u;
    const auto args = program_.Args(inst);
    if (data_words != 0 &&
        (mem.data_arg == Ir::NoArg || mem.data_arg + data_words > args.size())) {
        return Fail("memory_payload", std::string(name));
    }
    const bool arrayed =
        resource.arrayed || (resource.usage_mask & Core::UsageArray) != 0;
    const Sirit::Id coordinate =
        ImageCoordinate(inst, mem, arrayed, &resource, true, 0u, false);
    const Sirit::Id image = ImageVar(slot);
    if (image.value == 0) {
        return Fail("dynamic_resource", std::string(name));
    }
    const Sirit::Id pointer = module_.OpImageTexelPointer(
        Ptr(spv::StorageClass::Image, scalar_type), image, coordinate, ConstU32(0u));
    const Sirit::Id scope = ConstU32(u32(spv::Scope::Device));
    const Sirit::Id semantics = ConstU32(0u);
    const bool sint = resource.storage_format == Core::ImageFormatClass::R32Sint;
    const auto value = [&](u32 arg) {
        const Sirit::Id raw = Value(args[mem.data_arg + arg]);
        return sint ? AsI32(raw) : AsU32(raw);
    };
    Sirit::Id merge{}, body{}, from{};
    if (!BeginStoreGuard(inst, mem, {}, merge, &body, &from)) {
        return false;
    }
    Sirit::Id old{};
    switch (op) {
    case Ir::AtomicOp::Swap:
        old = module_.OpAtomicExchange(scalar_type, pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::CmpSwap:
        // GCN CMPSWAP: VGPR0 is the new value, VGPR1 the comparator; SPIR-V takes them in
        // that order and the comparator last (the old backend's EmitImageAtomicCmpSwap32).
        old = module_.OpAtomicCompareExchange(scalar_type, pointer, scope, semantics, semantics,
                                              value(0), value(1));
        break;
    case Ir::AtomicOp::Add:
        old = module_.OpAtomicIAdd(scalar_type, pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::Sub:
        old = module_.OpAtomicISub(scalar_type, pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::SMin:
        old = module_.OpAtomicSMin(scalar_type, pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::UMin:
        old = module_.OpAtomicUMin(scalar_type, pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::SMax:
        old = module_.OpAtomicSMax(scalar_type, pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::UMax:
        old = module_.OpAtomicUMax(scalar_type, pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::And:
        old = module_.OpAtomicAnd(scalar_type, pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::Or:
        old = module_.OpAtomicOr(scalar_type, pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::Xor:
        old = module_.OpAtomicXor(scalar_type, pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::Inc:
        old = module_.OpAtomicIIncrement(scalar_type, pointer, scope, semantics);
        break;
    case Ir::AtomicOp::Dec:
        old = module_.OpAtomicIDecrement(scalar_type, pointer, scope, semantics);
        break;
    default:
        return Fail("image_atomic", std::string(name));
    }
    const std::vector<u32> results = MemResults(inst.imm);
    if (!results.empty() && results[0] != Ir::NoValue) {
        SetValue(results[0], EndExecGuardValue(merge, body, from, ImageResultBits(old, &resource)),
                 T(Basic::U32));
    } else {
        EndExecGuard(merge);
    }
    return true;
}

Sirit::Id Builder::LdsVar() {
    if (lds_var_.value != 0) {
        return lds_var_;
    }
    const u32 dwords =
        stage_interface_.shared_memory_bytes != 0 ? (stage_interface_.shared_memory_bytes + 3) / 4
                                                  : 1;
    const Sirit::Id array = module_.TypeArray(T(Basic::U32), ConstU32(dwords));
    const Sirit::Id pointer = Ptr(spv::StorageClass::Workgroup, array);
    lds_var_ = module_.AddGlobalVariable(pointer, spv::StorageClass::Workgroup);
    module_.Name(lds_var_, "lds");
    return lds_var_;
}

bool Builder::EmitBarrier() {
    if (stage_ != Core::ShaderStage::Compute && stage_ != Core::ShaderStage::TessControl) {
        return Fail("barrier_stage", Core::ShaderStageName(stage_));
    }
    const Sirit::Id scope = ConstU32(u32(spv::Scope::Workgroup));
    const bool hull = stage_ == Core::ShaderStage::TessControl;
    const Sirit::Id memory = hull ? ConstU32(u32(spv::Scope::Invocation)) : scope;
    const Sirit::Id semantics =
        hull ? ConstU32(0u)
             : ConstU32(u32(spv::MemorySemanticsMask::AcquireRelease) |
                        u32(spv::MemorySemanticsMask::WorkgroupMemory));
    module_.OpControlBarrier(scope, memory, semantics);
    return true;
}

bool Builder::EmitSwizzle(const Ir::Inst& inst, const Ir::MemInfo& mem) {
    const auto args = program_.Args(inst);
    if (args.empty()) {
        return Fail("swizzle", "missing source operand");
    }
    const u32 offset0 = mem.ds_offset0;
    const u32 offset1 = mem.ds_offset1;
    const Sirit::Id lane = SubgroupLane();
    Sirit::Id index{};
    if ((offset1 & 0x80u) != 0) {
        // Quad permute: offset0 holds four 2-bit selects, one per lane of the quad. The
        // selection stays inside the lane's quad, so it is a subgroup-local shuffle.
        const Sirit::Id quad = module_.OpBitwiseAnd(T(Basic::U32), lane, ConstU32(~3u));
        const Sirit::Id in_quad = module_.OpBitwiseAnd(T(Basic::U32), lane, ConstU32(3u));
        const Sirit::Id shift =
            module_.OpShiftLeftLogical(T(Basic::U32), in_quad, ConstU32(1));
        const Sirit::Id select = module_.OpBitFieldUExtract(
            T(Basic::U32), ConstU32(offset0), shift, ConstU32(2));
        index = module_.OpBitwiseOr(T(Basic::U32), quad, select);
    } else {
        // Bitmask mode: the hardware permutes lanes inside each 32-lane half of the wave.
        // Subgroup shuffles are confined to a subgroup; a subgroup of 32 or 64 lanes maps
        // each GCN half onto one subgroup, so the same index works for wave32 and wave64.
        const u32 and_mask = offset0 & 0x1Fu;
        const u32 or_mask = (offset0 >> 5) | ((offset1 & 0x3u) << 3);
        const u32 xor_mask = offset1 >> 2;
        const Sirit::Id half = module_.OpBitwiseAnd(T(Basic::U32), lane, ConstU32(~31u));
        Sirit::Id local = module_.OpBitwiseAnd(T(Basic::U32), lane, ConstU32(31u));
        local = module_.OpBitwiseAnd(T(Basic::U32), local, ConstU32(and_mask));
        local = module_.OpBitwiseOr(T(Basic::U32), local, ConstU32(or_mask));
        local = module_.OpBitwiseXor(T(Basic::U32), local, ConstU32(xor_mask));
        index = module_.OpBitwiseOr(T(Basic::U32), local, half);
    }
    module_.AddCapability(spv::Capability::GroupNonUniform);
    module_.AddCapability(spv::Capability::GroupNonUniformShuffle);
    const Sirit::Id source = AsU32(Value(args[0]));
    const Sirit::Id result = SplitComputeWave() ? WaveShuffle(source, index)
        : module_.OpGroupNonUniformShuffle(T(Basic::U32), ConstU32(3), source, index);
    SetValue(inst.result, result, T(Basic::U32));
    return true;
}

bool Builder::EmitShared(const Ir::Inst& inst, const Ir::MemInfo& mem) {
    const std::string_view name =
        mem.name < program_.mem_names.size()
            ? std::string_view(program_.mem_names[mem.name])
            : std::string_view("?");
    if (mem.space != Ir::MemSpace::Shared || (mem.flags & Ir::MemGds) != 0) {
        return Fail("shared_or_atomic", std::string(name));
    }
    const auto args = program_.Args(inst);
    const u32 bytes = mem.size != 0 ? mem.size : 4;
    const u32 element_words = (bytes + 3) / 4;
    const bool dual = (mem.flags & Ir::MemDual) != 0;
    const bool stride = (mem.flags & Ir::MemStride) != 0;
    const bool store = mem.kind == Ir::MemKind::SharedStore;
    if (bytes == 1 || bytes == 2) {
        if (store) {
            return Fail("shared_or_atomic", std::string(name) + " sub-dword store");
        }
        const bool sign = (mem.flags & Ir::MemSigned) != 0;
        const Sirit::Id lds = LdsVar();
        const Sirit::Id addr =
            module_.OpIAdd(T(Basic::U32), AsU32(Value(args[mem.address_arg])),
                           ConstU32(dual ? u32(mem.ds_offset0) : u32(mem.ds_offset)));
        const Sirit::Id index =
            module_.OpShiftRightLogical(T(Basic::U32), addr, ConstU32(2));
        const Sirit::Id pointer = module_.OpAccessChain(
            Ptr(spv::StorageClass::Workgroup, T(Basic::U32)), lds, index);
        const Sirit::Id raw = module_.OpLoad(T(Basic::U32), pointer);
        const Sirit::Id shift = module_.OpIMul(
            T(Basic::U32), module_.OpBitwiseAnd(T(Basic::U32), addr, ConstU32(3)), ConstU32(8));
        const u32 bits = bytes * 8;
        Sirit::Id value{};
        if (sign) {
            value = module_.OpBitcast(
                T(Basic::U32),
                module_.OpBitFieldSExtract(T(Basic::I32), AsI32(raw), shift, ConstU32(bits)));
        } else {
            value = module_.OpBitFieldUExtract(T(Basic::U32), raw, shift, ConstU32(bits));
        }
        const std::vector<u32> results = MemResults(inst.imm);
        if (!results.empty() && results[0] != Ir::NoValue) {
            SetValue(results[0], value, T(Basic::U32));
        }
        return true;
    }
    const Sirit::Id lds = LdsVar();
    const auto word_pointer = [&](Sirit::Id byte_addr) {
        const Sirit::Id index =
            module_.OpShiftRightLogical(T(Basic::U32), byte_addr, ConstU32(2));
        return module_.OpAccessChain(Ptr(spv::StorageClass::Workgroup, T(Basic::U32)), lds,
                                     index);
    };
    const Sirit::Id base =
        module_.OpIAdd(T(Basic::U32), AsU32(Value(args[mem.address_arg])),
                       ConstU32(dual ? 0u : u32(mem.ds_offset)));
    const u32 lanes = dual ? 2 : 1;
    // DS_READ2/WRITE2 offsets are in elements; ST64 scales them by another 64.
    const u32 scale = bytes * (stride ? 64u : 1u);
    const std::vector<u32> results = MemResults(inst.imm);
    if (store) {
        Sirit::Id merge;
        if (!BeginExecGuard(inst, mem, merge)) {
            return false;
        }
        const u32 lane_words = element_words;
        u32 data = mem.data_arg;
        for (u32 lane = 0; lane < lanes; ++lane) {
            const u32 offset = dual ? u32(lane == 0 ? mem.ds_offset0 : mem.ds_offset1) * scale
                                    : 0u;
            const Sirit::Id address =
                offset == 0 ? base : module_.OpIAdd(T(Basic::U32), base, ConstU32(offset));
            for (u32 word = 0; word < lane_words; ++word) {
                const u32 arg = data + word;
                if (arg >= args.size() || word >= mem.data_words) {
                    break;
                }
                module_.OpStore(word_pointer(module_.OpIAdd(T(Basic::U32), address,
                                                             ConstU32(word * 4))),
                                AsU32(Value(args[arg])));
            }
            data += lane_words;
        }
        EndExecGuard(merge);
        return true;
    }
    for (u32 lane = 0; lane < lanes; ++lane) {
        const u32 offset = dual ? u32(lane == 0 ? mem.ds_offset0 : mem.ds_offset1) * scale
                                : 0u;
        const Sirit::Id address =
            offset == 0 ? base : module_.OpIAdd(T(Basic::U32), base, ConstU32(offset));
        for (u32 word = 0; word < element_words; ++word) {
            const Sirit::Id value = module_.OpLoad(
                T(Basic::U32),
                word_pointer(module_.OpIAdd(T(Basic::U32), address, ConstU32(word * 4))));
            const u32 result = lane * element_words + word;
            if (result < results.size() && results[result] != Ir::NoValue) {
                SetValue(results[result], value, T(Basic::U32));
            }
        }
    }
    return true;
}

Sirit::Id Builder::SwizzledComponent(const std::array<Sirit::Id, 4>& components, u32 mrt,
                                     u32 dest) {
    const Sirit::Id selector =
        SpecConstantU32(stage_interface_.color_swizzle_spec_base + mrt * 4u + dest);
    Sirit::Id result = components[dest];
    for (u32 source = 0; source < components.size(); ++source) {
        const Sirit::Id match =
            module_.OpIEqual(T(Basic::Bool), selector, ConstU32(4u + source));
        result = module_.OpSelect(T(Basic::F32), match, components[source], result);
    }
    return result;
}

Sirit::Id Builder::SourcePresent(u32 mrt, u32 source, u32 exp_mask, bool compressed) {
    const Sirit::Id format =
        SpecConstantU32(stage_interface_.color_format_spec_base + mrt);
    if (compressed) {
        const bool pair = source < 2 ? (exp_mask & 1) != 0 : (exp_mask & 4) != 0;
        return module_.OpLogicalAnd(
            T(Basic::Bool), ConstBool(pair),
            module_.OpINotEqual(T(Basic::Bool), format,
                                ConstU32(u32(Core::ColorExportFormat::Zero))));
    }
    if (((exp_mask >> source) & 1) == 0) {
        return ConstBool(false);
    }
    Sirit::Id present = ConstBool(false);
    for (const auto& [value, mask] :
         {std::pair{u32(Core::ColorExportFormat::R32), 0x1u},
          std::pair{u32(Core::ColorExportFormat::GR32), 0x3u},
          std::pair{u32(Core::ColorExportFormat::AR32), 0x9u},
          std::pair{u32(Core::ColorExportFormat::Abgr32), 0xFu},
          std::pair{u32(Core::ColorExportFormat::AbgrFp16), 0xFu}}) {
        const Sirit::Id match =
            module_.OpIEqual(T(Basic::Bool), format, ConstU32(value));
        present = module_.OpSelect(T(Basic::Bool), match,
                                   ConstBool(((mask >> source) & 1) != 0), present);
    }
    return present;
}

bool Builder::EmitExport(const Ir::Block& block, const Ir::Inst& inst, const Ir::MemInfo& mem) {
    const u32 target = mem.exp_target;
    const auto args = program_.Args(inst);
    if (stage_ == Core::ShaderStage::Fragment && (mem.flags & Ir::MemVm) != 0 && block.divergent) {
        if (mem.exec_arg == Ir::NoArg || mem.exec_arg >= args.size()) {
            return Fail("export_vm", "missing EXEC mask");
        }
        module_.AddExtension("SPV_EXT_demote_to_helper_invocation");
        module_.AddCapability(spv::Capability::DemoteToHelperInvocation);
        const Sirit::Id exec = AsU64(Value(args[mem.exec_arg]));
        const Sirit::Id lane = module_.OpUConvert(T(Basic::U64), SubgroupLane());
        const Sirit::Id bit = module_.OpBitwiseAnd(
            T(Basic::U64), module_.OpShiftRightLogical(T(Basic::U64), exec, lane), ConstU64(1));
        const Sirit::Id active = module_.OpINotEqual(T(Basic::Bool), bit, ConstU64(0));
        const Sirit::Id inactive_label{module_.OpLabel()};
        const Sirit::Id merge_label{module_.OpLabel()};
        module_.OpSelectionMerge(merge_label, spv::SelectionControlMask::MaskNone);
        module_.OpBranchConditional(active, merge_label, inactive_label);
        AddLabel(inactive_label);
        module_.OpDemoteToHelperInvocationEXT();
        module_.OpBranch(merge_label);
        AddLabel(merge_label);
        block_exit_labels_[current_block_] = merge_label;
    }
    if (custom_emitter_ != nullptr) {
        bool handled = false;
        const bool ok = custom_emitter_->TryEmitExport(*this, block, inst, mem, handled);
        if (handled) {
            return ok;
        }
    }
    if (mem.exp_en == 0) {
        return true;
    }
    u32 data = mem.data_arg;
    const auto component = [&](u32 index) -> Sirit::Id {
        return Value(args[data + index]);
    };
    const auto write = [&](Sirit::Id var, u32 component_index, Sirit::Id value) {
        if (var.value != 0) {
            WriteComponent(var, component_index, value);
        }
    };
    if (target >= 13 && target <= 15) {
        if (!stage_interface_.has_position_export_map) {
            return Fail("export_target", std::to_string(target));
        }
        if (!IsVertexOutput(stage_)) {
            return Fail("export_stage", "system output outside a vertex program");
        }
        if ((mem.flags & Ir::MemCompr) != 0) {
            return Fail("export_target", "compressed target " + std::to_string(target));
        }
        const auto& outputs = stage_interface_.position_exports[target - 13];
        for (u32 component_index = 0; component_index < 4; ++component_index) {
            if ((mem.exp_en & (1u << component_index)) == 0) {
                continue;
            }
            switch (outputs[component_index].output) {
            case Core::ExportOutputKind::None:
                break;
            case Core::ExportOutputKind::PointSize:
                WriteScalar(PointSizeOutput(), component(0));
                break;
            case Core::ExportOutputKind::Layer:
                WriteIntScalar(LayerOutput(), component(0));
                break;
            case Core::ExportOutputKind::ViewportIndex:
                WriteIntScalar(ViewportIndexOutput(), component(0));
                break;
            case Core::ExportOutputKind::ClipDistance:
            case Core::ExportOutputKind::CullDistance: {
                const u32 index = outputs[component_index].index;
                if (stage_interface_.clip_distance_emulation) {
                    if (outputs[component_index].output == Core::ExportOutputKind::CullDistance) {
                        return Fail("export_cull_emulation", "distance " + std::to_string(index));
                    }
                    if (index >= Core::EmulatedClipDistanceCount) {
                        return Fail("export_clip_emulation", "distance " + std::to_string(index));
                    }
                }
                if (index >= Core::MaxDistanceOutputs) {
                    return Fail("export_target", "distance index " + std::to_string(index));
                }
                WriteDistance(DistanceOutput(outputs[component_index].output ==
                                             Core::ExportOutputKind::CullDistance),
                              index, component(0));
                break;
            }
            }
            data += 1;
        }
        return true;
    }
    const bool compressed = (mem.flags & Ir::MemCompr) != 0;
    const auto pack_source = [&](u32 value_id, std::array<Sirit::Id, 2>& out) -> bool {
        if (!ExportF16DirectEnabled()) {
            return false;
        }
        u32 id = value_id;
        for (u32 depth = 0; depth < 8; ++depth) {
            if (id == Ir::NoValue || id >= program_.values.size()) {
                return false;
            }
            const Ir::ValueInfo& info = program_.Value(id);
            if (info.kind != Ir::ValueKind::Inst || info.block == Ir::NoBlock) {
                return false;
            }
            const Ir::Inst& def = program_.blocks[info.block].insts[info.index];
            const auto def_args = program_.Args(def);
            if ((def.op == Ir::Op::Copy || def.op == Ir::Op::Bitcast) &&
                def_args.size() == 1) {
                id = def_args[0];
                continue;
            }
            if (def.op != Ir::Op::Pack2xF16 || def_args.size() < 2) {
                return false;
            }
            out[0] = AsF32(Value(def_args[0]));
            out[1] = AsF32(Value(def_args[1]));
            return true;
        }
        return false;
    };
    if (compressed && target >= 8) {
        Sirit::Id var{};
        if (target >= stage_interface_.export_first_param_target && IsVertexOutput(stage_) &&
            target - stage_interface_.export_first_param_target < 32) {
            const u32 param_index = target - stage_interface_.export_first_param_target;
            const u32 location = param_index < stage_interface_.outputs.size()
                                     ? stage_interface_.outputs[param_index].location
                                     : param_index;
            var = VertexOutput(location);
        } else if (target == stage_interface_.export_pos0_target && IsVertexOutput(stage_)) {
            var = PositionOutput();
        }
        if (var.value == 0) {
            return Fail("export_target", "compressed target " + std::to_string(target));
        }
        if ((mem.exp_en & 1) != 0) {
            const Sirit::Id pair = component(0);
            write(var, 0, UnpackHalf(pair, false));
            write(var, 1, UnpackHalf(pair, true));
            data += 1;
        }
        if ((mem.exp_en & 4) != 0) {
            const Sirit::Id pair = component(0);
            write(var, 2, UnpackHalf(pair, false));
            write(var, 3, UnpackHalf(pair, true));
        }
        return true;
    }
    if (target < stage_interface_.num_color_exports) {
        if (stage_ != Core::ShaderStage::Fragment) {
            if (compressed) {
                return Fail("export_target", "compressed target " + std::to_string(target));
            }
            return Fail("export_stage", "MRT in a vertex program");
        }
        const Sirit::Id var = MrtOutput(target);
        std::array<Sirit::Id, 4> components{ConstF32(0.0f), ConstF32(0.0f), ConstF32(0.0f),
                                            ConstF32(0.0f)};
        if (compressed) {
            if ((mem.exp_en & 1) != 0) {
                const Sirit::Id pair = component(0);
                std::array<Sirit::Id, 2> direct{};
                const bool direct_ok = pack_source(args[data], direct);
                components[0] = UnpackColor16(pair, false, target,
                                              direct_ok ? direct[0] : Sirit::Id{});
                components[1] = UnpackColor16(pair, true, target,
                                              direct_ok ? direct[1] : Sirit::Id{});
                data += 1;
            }
            if ((mem.exp_en & 4) != 0) {
                const Sirit::Id pair = component(0);
                std::array<Sirit::Id, 2> direct{};
                const bool direct_ok = pack_source(args[data], direct);
                components[2] = UnpackColor16(pair, false, target,
                                              direct_ok ? direct[0] : Sirit::Id{});
                components[3] = UnpackColor16(pair, true, target,
                                              direct_ok ? direct[1] : Sirit::Id{});
            }
        } else {
            for (u32 c = 0; c < 4; ++c) {
                if ((mem.exp_en & (1u << c)) != 0) {
                    components[c] = AsF32(component(0));
                    data += 1;
                }
            }
        }
        const Sirit::Id loaded = module_.OpLoad(Vec(T(Basic::F32), 4), var);
        std::array<Sirit::Id, 4> present{};
        for (u32 source = 0; source < 4; ++source) {
            present[source] = SourcePresent(target, source, mem.exp_en, compressed);
        }
        std::array<Sirit::Id, 4> merged{};
        for (u32 dest = 0; dest < 4; ++dest) {
            const Sirit::Id previous =
                module_.OpCompositeExtract(T(Basic::F32), loaded, dest);
            const Sirit::Id swizzled = SwizzledComponent(components, target, dest);
            Sirit::Id writes = present[dest];
            const Sirit::Id selector = SpecConstantU32(
                stage_interface_.color_swizzle_spec_base + target * 4u + dest);
            for (u32 source = 0; source < 4; ++source) {
                const Sirit::Id match =
                    module_.OpIEqual(T(Basic::Bool), selector, ConstU32(4u + source));
                writes = module_.OpSelect(T(Basic::Bool), match, present[source], writes);
            }
            merged[dest] =
                module_.OpSelect(T(Basic::F32), writes, swizzled, previous);
        }
        module_.OpStore(var, module_.OpCompositeConstruct(
                                 Vec(T(Basic::F32), 4), std::span<const Sirit::Id>(merged)));
        return true;
    }
    if (target == 8) {
        if (stage_ != Core::ShaderStage::Fragment) {
            return Fail("export_stage", "depth outside a fragment program");
        }
        if ((mem.exp_en & 1) != 0) {
            const Sirit::Id var = DepthOutput();
            WriteScalar(var, component(0));
        }
        return true;
    }
    if (target == stage_interface_.export_pos0_target && IsVertexOutput(stage_)) {
        const Sirit::Id var = PositionOutput();
        for (u32 c = 0; c < 4; ++c) {
            if ((mem.exp_en & (1u << c)) != 0) {
                write(var, c, component(0));
                data += 1;
            }
        }
        return true;
    }
    if (target >= stage_interface_.export_first_param_target && IsVertexOutput(stage_)) {
        const u32 param_index = target - stage_interface_.export_first_param_target;
        if (param_index >= 32) {
            return Fail("export_param", std::to_string(target));
        }
        const u32 location = param_index < stage_interface_.outputs.size()
                                 ? stage_interface_.outputs[param_index].location
                                 : param_index;
        const Sirit::Id var = VertexOutput(location);
        if (var.value == 0) {
            return false;
        }
        for (u32 c = 0; c < 4; ++c) {
            if ((mem.exp_en & (1u << c)) != 0) {
                write(var, c, component(0));
                data += 1;
            }
        }
        return true;
    }
    return Fail("export_target", std::to_string(target));
}

bool Builder::EmitInterp(const Ir::Inst& inst, const Ir::MemInfo& mem) {
    if (stage_ != Core::ShaderStage::Fragment) {
        return Fail("interp_stage", "VINTRP outside a fragment program");
    }
    if (stage_interface_.inputs.empty()) {
        return Fail("fragment_state", "VINTRP without fragment input interface");
    }
    if (mem.attr >= 32 || mem.chan >= 4) {
        return Fail("interp_attr", std::to_string(mem.attr));
    }
    if (mem.attr >= stage_interface_.inputs.size()) {
        return Fail("interp_slot", std::to_string(mem.attr));
    }
    const Core::StageInputAttr& input = stage_interface_.inputs[mem.attr];
    const bool manual = stage_interface_.manual_interpolation && !input.is_default &&
                        !input.is_flat &&
                        (!smart_interp_ || !input.force_hw_interp);
    if (mem.interp_mode == 2) {
        if (input.is_default) {
            return Fail("interp_default_mov", std::to_string(mem.attr));
        }
        if (mem.interp_source > 2) {
            return Fail("interp_selector", std::to_string(mem.interp_source));
        }
        if (!input.is_flat && !manual) {
            return Fail("interp_pervertex", std::to_string(mem.attr));
        }
        Sirit::Id bits{};
        if (manual) {
            const Sirit::Id f32 = T(Basic::F32);
            Sirit::Id value = PerVertexInputF32(mem.attr, mem.chan,
                                                (mem.interp_source + 1u) % 3u);
            if (mem.interp_source != 2 && !input.is_passthrough) {
                value = module_.OpFSub(f32, value,
                                       PerVertexInputF32(mem.attr, mem.chan, 0u));
            }
            bits = AsU32(NoteType(value, f32));
        } else {
            const Sirit::Id var =
                InterpInputVar(input.location, InterpPrimary::Flat, InterpAux::None);
            if (var.value == 0) {
                return false;
            }
            const Sirit::Id value = module_.OpLoad(Vec(T(Basic::F32), 4), var);
            Sirit::Id component = module_.OpCompositeExtract(T(Basic::F32), value, mem.chan);
            if (mem.interp_source != 2 && !input.is_passthrough) {
                component = module_.OpFSub(T(Basic::F32), component, component);
            }
            bits = module_.OpBitcast(T(Basic::U32), component);
        }
        SetValue(inst.result, bits, T(Basic::U32));
        return true;
    }
    if (mem.interp_mode == 0) {
        const auto args = program_.Args(inst);
        if (!manual) {
            if (args.size() < 2) {
                return Fail("interp_args", "P1 without the previous destination");
            }
            SetValue(inst.result, AsU32(Value(args[1])), T(Basic::U32));
            return true;
        }
        if (args.size() < 2) {
            return Fail("interp_args", "P1 without the previous destination");
        }
        const Sirit::Id f32 = T(Basic::F32);
        const Sirit::Id p0 = PerVertexInputF32(mem.attr, mem.chan, 0u);
        const Sirit::Id p1 = PerVertexInputF32(mem.attr, mem.chan, 1u);
        const Sirit::Id i = AsF32(Value(args[0]));
        const Sirit::Id value =
            module_.OpFma(f32, module_.OpFSub(f32, p1, p0), i, p0);
        SetValue(inst.result, AsU32(NoteType(value, f32)), T(Basic::U32));
        return true;
    }
    Sirit::Id bits{};
    if (input.is_default) {
        const u8 kind = input.default_value_kind < 4 ? input.default_value_kind : 0;
        const float value = FragmentDefaultValues[kind][mem.chan];
        bits = ConstU32(std::bit_cast<u32>(value));
    } else if (input.is_flat) {
        const Sirit::Id var = InterpInputVar(input.location, InterpPrimary::Flat, InterpAux::None);
        if (var.value == 0) {
            return false;
        }
        const Sirit::Id value = module_.OpLoad(Vec(T(Basic::F32), 4), var);
        bits = module_.OpBitcast(T(Basic::U32),
                                 module_.OpCompositeExtract(T(Basic::F32), value, mem.chan));
    } else if (manual) {
        const auto args = program_.Args(inst);
        if (args.size() < 2) {
            return Fail("interp_args", "P2 without the accumulated destination");
        }
        const Sirit::Id f32 = T(Basic::F32);
        const Sirit::Id p0 = PerVertexInputF32(mem.attr, mem.chan, 0u);
        const Sirit::Id p2 = PerVertexInputF32(mem.attr, mem.chan, 2u);
        const Sirit::Id j = AsF32(Value(args[0]));
        const Sirit::Id accumulated = AsF32(Value(args[1]));
        const Sirit::Id value =
            module_.OpFma(f32, module_.OpFSub(f32, p2, p0), j, accumulated);
        bits = AsU32(NoteType(value, f32));
    } else {
        const Sirit::Id var =
            InterpInputVar(input.location, input.interp_mode, input.interp_loc);
        if (var.value == 0) {
            return false;
        }
        const Sirit::Id value = module_.OpLoad(Vec(T(Basic::F32), 4), var);
        bits = module_.OpBitcast(T(Basic::U32),
                                 module_.OpCompositeExtract(T(Basic::F32), value, mem.chan));
    }
    SetValue(inst.result, bits, T(Basic::U32));
    return true;
}

bool Builder::EmitMemory(const Ir::Block& block, const Ir::Inst& inst, const Ir::MemInfo& mem) {
    phase_ = "memory";
    if (mem.word != 0) {
        return true;
    }
    switch (mem.kind) {
    case Ir::MemKind::ScalarLoad:
        return EmitScalarLoad(inst, mem);
    case Ir::MemKind::BufferLoad:
        return EmitBufferLoad(inst, mem);
    case Ir::MemKind::BufferStore:
        return EmitBufferStore(inst, mem);
    case Ir::MemKind::ImageSample:
    case Ir::MemKind::ImageGather:
    case Ir::MemKind::ImageLoad:
    case Ir::MemKind::ImageStore:
    case Ir::MemKind::ImageQuery:
        return EmitImage(inst, mem);
    case Ir::MemKind::Export:
        return EmitExport(block, inst, mem);
    case Ir::MemKind::Interp:
        return EmitInterp(inst, mem);
    case Ir::MemKind::Swizzle:
        return EmitSwizzle(inst, mem);
    case Ir::MemKind::SharedLoad:
    case Ir::MemKind::SharedStore: {
        if (custom_emitter_ != nullptr) {
            bool handled = false;
            const bool ok = custom_emitter_->TryEmitShared(*this, inst, mem, handled);
            if (handled) {
                return ok;
            }
        }
        return EmitShared(inst, mem);
    }
    case Ir::MemKind::ImageAtomic:
        return EmitImageAtomic(inst, mem);
    case Ir::MemKind::BufferAtomic:
        return EmitBufferAtomic(inst, mem);
    case Ir::MemKind::SharedAtomic:
        return EmitSharedAtomic(inst, mem);
    case Ir::MemKind::DataAppend:
    case Ir::MemKind::DataConsume: {
        if (custom_emitter_ != nullptr) {
            bool handled = false;
            const bool ok = custom_emitter_->TryEmitDataShareCounter(
                *this, inst, mem, mem.kind == Ir::MemKind::DataAppend, handled);
            if (handled) {
                return ok;
            }
        }
        return Fail("gds_counter", "data share counter requires platform emitter");
    }
    case Ir::MemKind::CacheOp:
        return true;
    default:
        (void)block;
        return Fail("memory_kind", Ir::OpName(inst.op));
    }
}

} // namespace GcnV2::Spirv
