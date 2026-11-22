// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2: BB_V2_READY_FLAT_ROOTS. The recording CPU resolves a Ready draw's root
// SRTs and its first dense V# slots into device addresses (render/v2_ready_flat.cpp) and pushes
// the ReadyFlatArgs row's BDA. This file reads a pushed root word or typed V# element straight
// through PhysicalStorageBuffer behind a non-zero root/slot guard; a root or V# the CPU could
// not resolve is zero, and that read keeps the page-table reader (spirv_ready.cpp).
#include "shader/abi_v2/ready.h"
#include "shader/abi_v2/ready_gpu_prep.h"
#include "shader/v2/spirv/spirv_builder.h"

namespace GcnV2::Spirv {

namespace {
/// The instruction behind an IR value (as RootSpans in render/v2_ready_gate.cpp).
const Ir::Inst* DefInst(const Ir::Program& program, u32 value) {
    if (value == Ir::NoValue || value >= program.values.size()) {
        return nullptr;
    }
    const Ir::ValueInfo& info = program.Value(value);
    return info.kind == Ir::ValueKind::Inst && info.block != Ir::NoBlock
               ? &program.blocks[info.block].insts[info.index]
               : nullptr;
}

u32 StripValue(const Ir::Program& program, u32 value) {
    for (u32 depth = 0; depth < 32; ++depth) {
        const Ir::Inst* inst = DefInst(program, value);
        if (inst == nullptr || (inst->op != Ir::Op::Copy && inst->op != Ir::Op::Bitcast) ||
            program.Args(*inst).empty()) {
            break;
        }
        value = program.Args(*inst)[0];
    }
    return value;
}

u32 SgprOf(const Ir::Program& program, u32 value) {
    value = StripValue(program, value);
    if (value == Ir::NoValue || value >= program.values.size()) {
        return ~0u;
    }
    const Ir::ValueInfo& info = program.Value(value);
    if (info.kind != Ir::ValueKind::Entry || info.var == Ir::NoVar) {
        return ~0u;
    }
    const Ir::VarRef var = Ir::VariableOf(info.var);
    return var.kind == Ir::VarKind::Sgpr ? var.index : ~0u;
}
} // namespace

int Builder::ReadyRootIndex(const Ir::Inst& inst, const Ir::MemInfo& mem) const {
    const auto args = program_.Args(inst);
    if (mem.kind != Ir::MemKind::ScalarLoad || mem.resource_arg != Ir::NoArg ||
        mem.address_arg == Ir::NoArg || mem.address_arg >= args.size()) {
        return -1;
    }
    const Ir::Inst* pointer = DefInst(program_, StripValue(program_, args[mem.address_arg]));
    if (pointer == nullptr || pointer->op != Ir::Op::Make64 || program_.Args(*pointer).size() != 2) {
        return -1;
    }
    const auto ptr_args = program_.Args(*pointer);
    const u32 root = SgprOf(program_, ptr_args[0]);
    if (root >= 15 || SgprOf(program_, ptr_args[1]) != root + 1) {
        return -1;
    }
    return int(root);
}

int Builder::ReadyBufferOrdinal(u32 slot) const {
    if (slot >= plan_.resources.size() ||
        plan_.resources[slot].kind != Plan::ResourceKind::Buffer) {
        return -1;
    }
    u32 ordinal = 0;
    for (u32 i = 0; i < slot; ++i) {
        if (plan_.resources[i].kind == Plan::ResourceKind::Buffer) {
            ++ordinal;
        }
    }
    return ordinal < Shader::AbiV2::ReadyFlatVSharpSlots ? int(ordinal) : -1;
}

void Builder::DeclareReadyFlat() {
    if (ready_ == nullptr || (!ready_->flat_roots && !IsAuxReadyStage())) {
        return;
    }
    const auto fn = spv::StorageClass::Function;
    const auto u32_type = T(Basic::U32);
    const auto u64_type = T(Basic::U64);
    ready_flat_bda_var_ = module_.AddLocalVariable(Ptr(fn, u64_type), fn);
    module_.Name(ready_flat_bda_var_, "ready_flat_bda");
    if (ready_->gpu_flat_prep) {
        ready_row_bda_var_ = module_.AddLocalVariable(Ptr(fn, u64_type), fn);
        module_.Name(ready_row_bda_var_, "ready_row_bda");
    }
    if (IsAuxReadyStage()) {
        for (auto& var : ready_aux_ud_vars_) {
            var = module_.AddLocalVariable(Ptr(fn, u32_type), fn);
            module_.Name(var, "ready_aux_ud");
        }
    }
    if (!ready_->flat_roots) {
        return;
    }
    for (auto& var : ready_flat_root_vars_) {
        var = module_.AddLocalVariable(Ptr(fn, u64_type), fn);
        module_.Name(var, "ready_flat_root");
    }
    const auto vec_ptr = Ptr(fn, Vec(u32_type, 4));
    for (auto& var : ready_flat_vsharp_vars_) {
        var = module_.AddLocalVariable(vec_ptr, fn);
        module_.Name(var, "ready_flat_vsharp");
    }
    for (auto& var : ready_flat_word_vars_) {
        var = module_.AddLocalVariable(Ptr(fn, u32_type), fn);
        module_.Name(var, "ready_flat_word");
    }
    for (auto& var : ready_flat_buf_word_vars_) {
        var = module_.AddLocalVariable(Ptr(fn, u32_type), fn);
        module_.Name(var, "ready_flat_buf_word");
    }
    ready_flat_word_var_ = module_.AddLocalVariable(Ptr(fn, u32_type), fn);
    module_.Name(ready_flat_word_var_, "ready_flat_scalar");
}

void Builder::EmitReadyFlatPrologue() {
    if (ready_ == nullptr || (!ready_->flat_roots && !IsAuxReadyStage())) {
        return;
    }
    const auto u32_type = T(Basic::U32);
    const auto u64_type = T(Basic::U64);
    const auto b1 = T(Basic::Bool);
    const int aux_slot = ReadyAuxSlot();
    const bool vertex = IsVertexClass(stage_);
    const u32 roots_offset =
        aux_slot >= 0
            ? Shader::AbiV2::ReadyAuxRootsOffset(u32(aux_slot))
            : (vertex ? 0u : Shader::AbiV2::ReadyFlatRootsPerStage * u32(sizeof(u64)));
    const u32 vsharp_offset =
        aux_slot >= 0
            ? Shader::AbiV2::ReadyAuxVsharpOffset(u32(aux_slot))
            : ((vertex ? 0u : Shader::AbiV2::ReadyFlatRootsPerStage * u32(sizeof(u64))) +
               2u * Shader::AbiV2::ReadyFlatRootsPerStage * u32(sizeof(u64)));
    // Only the roots and V# slots this module can read are fetched: the prologue runs per
    // invocation, and an unused slot would cost a load for nothing.
    std::array<bool, 15> roots{};
    std::array<bool, 8> buffers{};
    if (ready_->flat_roots) {
        for (const Ir::Block& block : program_.blocks) {
            for (const Ir::Inst& inst : block.insts) {
                if (!Ir::IsMemoryOp(inst.op) || inst.imm >= program_.mem.size()) {
                    continue;
                }
                const Ir::MemInfo& mem = program_.mem[inst.imm];
                const int root = ReadyRootIndex(inst, mem);
                if (root >= 0) {
                    roots[root] = true;
                }
                if (mem.resource_arg != Ir::NoArg && inst.imm < plan_.node_slots.size()) {
                    const u32 slot = plan_.node_slots[inst.imm];
                    if (ready_->multistage &&
                        IsLoweredStageBufferResource(program_, plan_, stage_, slot)) {
                        continue;
                    }
                    const int ordinal = ReadyBufferOrdinal(slot);
                    if (ordinal >= 0) {
                        buffers[ordinal] = true;
                    }
                }
            }
        }
    }
    if (ready_->gpu_flat_prep) {
        // The compute-prepared row: the flat block is the row's first 512/1664 bytes, so every
        // existing flat reader keeps its offsets.
        const auto row = ReadyRowBdaInline();
        module_.OpStore(ready_row_bda_var_, row);
        module_.OpStore(ready_flat_bda_var_, row);
    } else {
        module_.OpStore(ready_flat_bda_var_,
                        ReadyPointer(ReadyPushWord(Shader::AbiV2::ReadyFirstFlatMember),
                                     ReadyPushWord(Shader::AbiV2::ReadyFirstFlatMember + 1u)));
    }
    if (ready_->tsharp_index && ready_->index_prologue && ready_index_epoch_var_.value != 0 &&
        ready_control_var_.value != 0) {
        // BB_V2_READY_INDEX_PROLOGUE: one SSBO read for every image the program samples, instead
        // of one per sample inside each picker.
        module_.OpStore(
            ready_index_epoch_var_,
            module_.OpLoad(u32_type,
                           module_.OpAccessChain(
                               Ptr(spv::StorageClass::StorageBuffer, u32_type),
                               ready_control_var_, ConstU32(0), ConstU32(5))));
    }
    if (aux_slot >= 0) {
        for (u32 i = 0; i < ready_aux_ud_vars_.size(); ++i) {
            module_.OpStore(ready_aux_ud_vars_[i], ConstU32(0));
        }
    }
    if (ready_->flat_roots) {
        const std::vector<Sirit::Id> zeros(4, ConstU32(0));
        const auto zero_vec = module_.ConstantComposite(Vec(u32_type, 4), zeros);
        for (u32 root = 0; root < roots.size(); ++root) {
            if (roots[root]) {
                module_.OpStore(ready_flat_root_vars_[root], ConstU64(0));
            }
        }
        for (u32 ordinal = 0; ordinal < buffers.size(); ++ordinal) {
            if (buffers[ordinal]) {
                module_.OpStore(ready_flat_vsharp_vars_[ordinal], zero_vec);
            }
        }
    }
    const auto load = module_.OpLabel();
    const auto merge = module_.OpLabel();
    const auto flat = module_.OpINotEqual(b1, module_.OpLoad(u64_type, ready_flat_bda_var_),
                                          ConstU64(0));
    module_.OpSelectionMerge(merge, spv::SelectionControlMask::MaskNone);
    module_.OpBranchConditional(flat, load, merge);
    module_.AddLabel(load);
    const auto row = module_.OpLoad(u64_type, ready_flat_bda_var_);
    if (aux_slot >= 0) {
        for (u32 chunk = 0; chunk < 4u; ++chunk) {
            const u32 byte_off = Shader::AbiV2::ReadyAuxUdOffset(u32(aux_slot), chunk * 4u);
            const auto ptr = module_.OpConvertUToPtr(
                Ptr(spv::StorageClass::PhysicalStorageBuffer, Vec(u32_type, 4)),
                module_.OpIAdd(u64_type, row, ConstU64(byte_off)));
            const auto vec =
                module_.OpLoad(Vec(u32_type, 4), ptr, spv::MemoryAccessMask::Aligned, 16u);
            for (u32 c = 0; c < 4u; ++c) {
                module_.OpStore(ready_aux_ud_vars_[chunk * 4u + c],
                                module_.OpCompositeExtract(u32_type, vec, c));
            }
        }
    }
    if (ready_->flat_roots) {
        for (u32 root = 0; root < roots.size(); ++root) {
            if (!roots[root]) {
                continue;
            }
            const auto ptr = module_.OpConvertUToPtr(
                Ptr(spv::StorageClass::PhysicalStorageBuffer, u64_type),
                module_.OpIAdd(u64_type, row, ConstU64(roots_offset + u64(root) * 8u)));
            module_.OpStore(ready_flat_root_vars_[root],
                            module_.OpLoad(u64_type, ptr, spv::MemoryAccessMask::Aligned, 8u));
        }
        for (u32 ordinal = 0; ordinal < buffers.size(); ++ordinal) {
            if (!buffers[ordinal]) {
                continue;
            }
            const auto ptr = module_.OpConvertUToPtr(
                Ptr(spv::StorageClass::PhysicalStorageBuffer, Vec(u32_type, 4)),
                module_.OpIAdd(u64_type, row, ConstU64(vsharp_offset + u64(ordinal) * 16u)));
            module_.OpStore(
                ready_flat_vsharp_vars_[ordinal],
                module_.OpLoad(Vec(u32_type, 4), ptr, spv::MemoryAccessMask::Aligned, 16u));
        }
    }
    module_.OpBranch(merge);
    AddLabel(merge);
    // The entry block's code continues in the merge: a phi of the first IR block names it as
    // the predecessor instead of the label the selection split (spirv_control.cpp, EmitPhi).
    entry_label_ = merge;
}

Sirit::Id Builder::ReadyFlatBufferBda(u32 ordinal, Sirit::Id d0, Sirit::Id d1,
                                      Sirit::Id* max_bytes_out) {
    if (max_bytes_out != nullptr) {
        *max_bytes_out = ConstU32(0);
    }
    if (ready_ == nullptr || !ready_->flat_roots ||
        ordinal >= ready_flat_vsharp_vars_.size() ||
        ready_flat_vsharp_vars_[ordinal].value == 0) {
        return ConstU64(0);
    }
    const auto u32_type = T(Basic::U32);
    const auto b1 = T(Basic::Bool);
    const auto slot = module_.OpLoad(Vec(u32_type, 4), ready_flat_vsharp_vars_[ordinal]);
    const auto word = [&](u32 index) {
        return module_.OpCompositeExtract(u32_type, slot, index);
    };
    const auto tag = word(3);
    const auto resolved_dwords = module_.OpShiftRightLogical(u32_type, tag, ConstU32(8));
    if (max_bytes_out != nullptr) {
        *max_bytes_out = module_.OpShiftLeftLogical(u32_type, resolved_dwords, ConstU32(2));
    }
    const auto filled = module_.OpINotEqual(b1, resolved_dwords, ConstU32(0));
    const auto base_match = module_.OpIEqual(b1, word(2), d0);
    const auto high_match = module_.OpIEqual(
        b1, module_.OpBitwiseAnd(u32_type, d1, ConstU32(0xFFu)),
        module_.OpBitwiseAnd(u32_type, tag, ConstU32(0xFFu)));
    return module_.OpSelect(
        T(Basic::U64),
        module_.OpLogicalAnd(b1, filled, module_.OpLogicalAnd(b1, base_match, high_match)),
        ReadyPointer(word(0), word(1)), ConstU64(0));
}

void Builder::ReadyFlatMismatch(Sirit::Id cond) {
    if (ready_ == nullptr || !ready_->verify || ready_control_var_.value == 0 ||
        cond.value == 0) {
        return;
    }
    const auto u32_type = T(Basic::U32);
    const auto then_label = module_.OpLabel();
    const auto merge = module_.OpLabel();
    module_.OpSelectionMerge(merge, spv::SelectionControlMask::MaskNone);
    module_.OpBranchConditional(cond, then_label, merge);
    module_.AddLabel(then_label);
    const auto ptr =
        module_.OpAccessChain(Ptr(spv::StorageClass::StorageBuffer, u32_type),
                              ready_control_var_, ConstU32(0), ConstU32(15));
    module_.OpAtomicIAdd(u32_type, ptr, ConstU32(u32(spv::Scope::Device)),
                         ConstU32(u32(spv::MemorySemanticsMask::MaskNone)), ConstU32(1));
    module_.OpBranch(merge);
    AddLabel(merge);
    if (current_block_ < block_exit_labels_.size()) {
        block_exit_labels_[current_block_] = merge;
    }
}

std::array<Sirit::Id, 8> Builder::ReadyRootWords(u32 root, u32 byte_offset, u32 words,
                                                 Sirit::Id address, bool uniform) {
    std::array<Sirit::Id, 8> out{};
    if (ready_ == nullptr || !ready_->flat_roots || root >= ready_flat_root_vars_.size() ||
        ready_flat_root_vars_[root].value == 0 || words == 0) {
        return ReadyReadWide(address, words, uniform);
    }
    const auto u32_type = T(Basic::U32);
    const auto u64_type = T(Basic::U64);
    const auto b1 = T(Basic::Bool);
    const auto& vars = ready_flat_word_vars_;
    const auto root_bda = module_.OpLoad(u64_type, ready_flat_root_vars_[root]);
    // A resolved root is 4-byte aligned; the admission's extent bounds every run the fast arm
    // reads, so no read can leave the CPU-resolved span.
    const auto aligned = module_.OpIEqual(
        b1, module_.OpBitwiseAnd(u64_type, root_bda, ConstU64(3)), ConstU64(0));
    const auto flat = module_.OpLogicalAnd(
        b1, module_.OpINotEqual(b1, root_bda, ConstU64(0)), aligned);
    const auto load_flat = [&] {
        for (u32 chunk = 0; chunk * 4 < words; ++chunk) {
            const u32 first = chunk * 4;
            const u32 remain = words - first;
            const auto chunk_address =
                module_.OpIAdd(u64_type, root_bda, ConstU64(byte_offset + chunk * 16u));
            const auto store = [&](Sirit::Id value, u32 index) {
                module_.OpStore(vars[index], uniform ? ReadyUniform(value) : value);
            };
            if (remain >= 4) {
                const auto vec4 = Vec(u32_type, 4);
                const auto vec = module_.OpLoad(
                    vec4,
                    module_.OpConvertUToPtr(
                        Ptr(spv::StorageClass::PhysicalStorageBuffer, vec4), chunk_address),
                    spv::MemoryAccessMask::Aligned, 4u);
                for (u32 k = 0; k < 4; ++k) {
                    store(module_.OpCompositeExtract(u32_type, vec, k), first + k);
                }
            } else if (remain == 2) {
                const auto vec2 = Vec(u32_type, 2);
                const auto vec = module_.OpLoad(
                    vec2,
                    module_.OpConvertUToPtr(
                        Ptr(spv::StorageClass::PhysicalStorageBuffer, vec2), chunk_address),
                    spv::MemoryAccessMask::Aligned, 4u);
                for (u32 k = 0; k < 2; ++k) {
                    store(module_.OpCompositeExtract(u32_type, vec, k), first + k);
                }
            } else if (remain == 3) {
                const auto vec2 = Vec(u32_type, 2);
                const auto vec = module_.OpLoad(
                    vec2,
                    module_.OpConvertUToPtr(
                        Ptr(spv::StorageClass::PhysicalStorageBuffer, vec2), chunk_address),
                    spv::MemoryAccessMask::Aligned, 4u);
                store(module_.OpCompositeExtract(u32_type, vec, 0), first);
                store(module_.OpCompositeExtract(u32_type, vec, 1), first + 1);
                const auto last = module_.OpLoad(
                    u32_type,
                    module_.OpConvertUToPtr(
                        Ptr(spv::StorageClass::PhysicalStorageBuffer, u32_type),
                        module_.OpIAdd(u64_type, chunk_address, ConstU64(8))),
                    spv::MemoryAccessMask::Aligned, 4u);
                store(last, first + 2);
            } else {
                const auto value = module_.OpLoad(
                    u32_type,
                    module_.OpConvertUToPtr(
                        Ptr(spv::StorageClass::PhysicalStorageBuffer, u32_type), chunk_address),
                    spv::MemoryAccessMask::Aligned, 4u);
                store(value, first);
            }
        }
    };
    Sirit::Id merge{};
    if (ready_->verify) {
        const auto slow = ReadyReadWide(address, words, uniform);
        for (u32 i = 0; i < words; ++i) {
            module_.OpStore(vars[i], slow[i]);
        }
        const auto fast = module_.OpLabel();
        merge = module_.OpLabel();
        module_.OpSelectionMerge(merge, spv::SelectionControlMask::MaskNone);
        module_.OpBranchConditional(flat, fast, merge);
        module_.AddLabel(fast);
        load_flat();
        Sirit::Id mismatch{};
        for (u32 i = 0; i < words; ++i) {
            const auto differs =
                module_.OpINotEqual(b1, module_.OpLoad(u32_type, vars[i]), slow[i]);
            mismatch = i == 0 ? differs : module_.OpLogicalOr(b1, mismatch, differs);
        }
        ReadyFlatMismatch(mismatch);
        module_.OpBranch(merge);
        AddLabel(merge);
    } else {
        const auto fast = module_.OpLabel();
        const auto slow = module_.OpLabel();
        merge = module_.OpLabel();
        module_.OpSelectionMerge(merge, spv::SelectionControlMask::MaskNone);
        module_.OpBranchConditional(flat, fast, slow);
        module_.AddLabel(fast);
        load_flat();
        module_.OpBranch(merge);
        module_.AddLabel(slow);
        const auto wide = ReadyReadWide(address, words, uniform);
        for (u32 i = 0; i < words; ++i) {
            module_.OpStore(vars[i], wide[i]);
        }
        module_.OpBranch(merge);
        AddLabel(merge);
    }
    if (current_block_ < block_exit_labels_.size()) {
        block_exit_labels_[current_block_] = merge;
    }
    for (u32 i = 0; i < words; ++i) {
        out[i] = NoteType(module_.OpLoad(u32_type, vars[i]), u32_type);
    }
    return out;
}

std::array<Sirit::Id, 16> Builder::ReadyFlatBufferWords(const Ir::Inst& inst,
                                                        const Ir::MemInfo& mem,
                                                        Sirit::Id byte_offset, u32 words,
                                                        bool uniform) {
    std::array<Sirit::Id, 16> out{};
    const auto args = program_.Args(inst);
    if (ready_ == nullptr || !ready_->flat_roots || words < 2 || words > 16 ||
        mem.resource_arg == Ir::NoArg || mem.resource_arg + 4u > args.size() ||
        inst.imm >= plan_.node_slots.size() || ready_flat_buf_word_vars_[0].value == 0) {
        return out;
    }
    const int ordinal = ReadyBufferOrdinal(plan_.node_slots[inst.imm]);
    if (ordinal < 0) {
        return out;
    }
    const auto u32_type = T(Basic::U32);
    const auto u64_type = T(Basic::U64);
    const auto b1 = T(Basic::Bool);
    const auto& vars = ready_flat_buf_word_vars_;
    // The sharp's own range, as the per-word reader computes it: records * stride (the 32-bit
    // multiplication of Gcn::Buffer::GetSize) or records alone for a zero stride.
    const auto d0 = AsU32(Value(args[mem.resource_arg]));
    const auto d1 = AsU32(Value(args[mem.resource_arg + 1]));
    const auto records = AsU32(Value(args[mem.resource_arg + 2]));
    const auto stride = module_.OpBitFieldUExtract(u32_type, d1, ConstU32(16), ConstU32(14));
    const auto size = module_.OpSelect(
        u32_type, module_.OpIEqual(b1, stride, ConstU32(0)), records,
        module_.OpIMul(u32_type, records, stride));
    Sirit::Id flat_max{};
    const auto flat = ReadyFlatBufferBda(u32(ordinal), d0, d1, &flat_max);
    // One admission bounds the whole run: it must lie inside the sharp (the per-word reader's
    // own range check) and inside the span the CPU resolved (never read past the mapping), and
    // its first word must be 4-byte aligned (the page-table reader's tail semantics are
    // byte-addressed; a flat read starts at a dword).
    const auto offset64 = module_.OpUConvert(u64_type, byte_offset);
    const auto end_bytes = module_.OpIAdd(u64_type, offset64, ConstU64(u64(words) * 4u));
    const auto size64 = module_.OpUConvert(u64_type, size);
    const auto in_range = module_.OpULessThanEqual(b1, end_bytes, size64);
    const auto within_resolved =
        module_.OpULessThanEqual(b1, end_bytes, module_.OpUConvert(u64_type, flat_max));
    const auto flat_address = module_.OpIAdd(u64_type, flat, offset64);
    const auto aligned = module_.OpIEqual(
        b1, module_.OpBitwiseAnd(u64_type, flat_address, ConstU64(3)), ConstU64(0));
    const auto flat_ok = module_.OpLogicalAnd(
        b1, module_.OpINotEqual(b1, flat, ConstU64(0)),
        module_.OpLogicalAnd(b1, in_range,
                             module_.OpLogicalAnd(b1, within_resolved, aligned)));
    const auto base = ReadyPointer(d0, module_.OpBitwiseAnd(u32_type, d1, ConstU32(0xFF)));
    // The per-word answer, word for word what the caller's old loop produced: a word whose end
    // leaves the sharp reads 0, an in-range word goes through the page-table reader.
    const auto slow_word = [&](u32 index) {
        const auto word_offset32 =
            index == 0 ? byte_offset
                       : module_.OpIAdd(u32_type, byte_offset, ConstU32(index * 4u));
        const auto word_offset = module_.OpUConvert(u64_type, word_offset32);
        const auto word_end = module_.OpIAdd(u64_type, word_offset, ConstU64(4u));
        const auto word_in_range = module_.OpULessThanEqual(b1, word_end, size64);
        const auto address = module_.OpSelect(
            u64_type, word_in_range, module_.OpIAdd(u64_type, base, word_offset),
            ConstU64(0));
        return module_.OpSelect(u32_type, word_in_range, ReadyRead(address, 4, uniform),
                                ConstU32(0));
    };
    const auto load_flat = [&] {
        for (u32 chunk = 0; chunk * 4 < words; ++chunk) {
            const u32 first = chunk * 4;
            const u32 remain = words - first;
            const auto chunk_address =
                module_.OpIAdd(u64_type, flat_address, ConstU64(u64(chunk) * 16u));
            const auto store = [&](Sirit::Id value, u32 index) {
                module_.OpStore(vars[index], uniform ? ReadyUniform(value) : value);
            };
            if (remain >= 4) {
                const auto vec4 = Vec(u32_type, 4);
                const auto vec = module_.OpLoad(
                    vec4,
                    module_.OpConvertUToPtr(
                        Ptr(spv::StorageClass::PhysicalStorageBuffer, vec4), chunk_address),
                    spv::MemoryAccessMask::Aligned, 4u);
                for (u32 k = 0; k < 4; ++k) {
                    store(module_.OpCompositeExtract(u32_type, vec, k), first + k);
                }
            } else if (remain == 2) {
                const auto vec2 = Vec(u32_type, 2);
                const auto vec = module_.OpLoad(
                    vec2,
                    module_.OpConvertUToPtr(
                        Ptr(spv::StorageClass::PhysicalStorageBuffer, vec2), chunk_address),
                    spv::MemoryAccessMask::Aligned, 4u);
                for (u32 k = 0; k < 2; ++k) {
                    store(module_.OpCompositeExtract(u32_type, vec, k), first + k);
                }
            } else if (remain == 3) {
                const auto vec2 = Vec(u32_type, 2);
                const auto vec = module_.OpLoad(
                    vec2,
                    module_.OpConvertUToPtr(
                        Ptr(spv::StorageClass::PhysicalStorageBuffer, vec2), chunk_address),
                    spv::MemoryAccessMask::Aligned, 4u);
                store(module_.OpCompositeExtract(u32_type, vec, 0), first);
                store(module_.OpCompositeExtract(u32_type, vec, 1), first + 1);
                const auto last = module_.OpLoad(
                    u32_type,
                    module_.OpConvertUToPtr(
                        Ptr(spv::StorageClass::PhysicalStorageBuffer, u32_type),
                        module_.OpIAdd(u64_type, chunk_address, ConstU64(8))),
                    spv::MemoryAccessMask::Aligned, 4u);
                store(last, first + 2);
            } else {
                const auto value = module_.OpLoad(
                    u32_type,
                    module_.OpConvertUToPtr(
                        Ptr(spv::StorageClass::PhysicalStorageBuffer, u32_type), chunk_address),
                    spv::MemoryAccessMask::Aligned, 4u);
                store(value, first);
            }
        }
    };
    Sirit::Id merge{};
    if (ready_->verify) {
        std::array<Sirit::Id, 16> slow{};
        for (u32 i = 0; i < words; ++i) {
            slow[i] = slow_word(i);
            module_.OpStore(vars[i], slow[i]);
        }
        const auto fast = module_.OpLabel();
        merge = module_.OpLabel();
        module_.OpSelectionMerge(merge, spv::SelectionControlMask::MaskNone);
        module_.OpBranchConditional(flat_ok, fast, merge);
        module_.AddLabel(fast);
        load_flat();
        Sirit::Id mismatch{};
        for (u32 i = 0; i < words; ++i) {
            const auto differs =
                module_.OpINotEqual(b1, module_.OpLoad(u32_type, vars[i]), slow[i]);
            mismatch = i == 0 ? differs : module_.OpLogicalOr(b1, mismatch, differs);
        }
        ReadyFlatMismatch(mismatch);
        module_.OpBranch(merge);
        AddLabel(merge);
    } else {
        const auto fast = module_.OpLabel();
        const auto slow = module_.OpLabel();
        merge = module_.OpLabel();
        module_.OpSelectionMerge(merge, spv::SelectionControlMask::MaskNone);
        module_.OpBranchConditional(flat_ok, fast, slow);
        module_.AddLabel(fast);
        load_flat();
        module_.OpBranch(merge);
        module_.AddLabel(slow);
        for (u32 i = 0; i < words; ++i) {
            module_.OpStore(vars[i], slow_word(i));
        }
        module_.OpBranch(merge);
        AddLabel(merge);
    }
    if (current_block_ < block_exit_labels_.size()) {
        block_exit_labels_[current_block_] = merge;
    }
    for (u32 i = 0; i < words; ++i) {
        out[i] = NoteType(module_.OpLoad(u32_type, vars[i]), u32_type);
    }
    return out;
}

Sirit::Id Builder::ReadyRootWord(u32 root, u32 byte_offset, Sirit::Id address, bool uniform) {
    if (ready_ == nullptr || !ready_->flat_roots || root >= ready_flat_root_vars_.size() ||
        ready_flat_root_vars_[root].value == 0) {
        return ReadyRead(address, 4, uniform);
    }
    const auto u32_type = T(Basic::U32);
    const auto u64_type = T(Basic::U64);
    const auto b1 = T(Basic::Bool);
    const auto root_bda = module_.OpLoad(u64_type, ready_flat_root_vars_[root]);
    const auto aligned = module_.OpIEqual(
        b1, module_.OpBitwiseAnd(u64_type, root_bda, ConstU64(3)), ConstU64(0));
    const auto flat = module_.OpLogicalAnd(
        b1, module_.OpINotEqual(b1, root_bda, ConstU64(0)), aligned);
    const auto load_flat = [&] {
        const auto ptr = module_.OpConvertUToPtr(
            Ptr(spv::StorageClass::PhysicalStorageBuffer, u32_type),
            module_.OpIAdd(u64_type, root_bda, ConstU64(byte_offset)));
        auto value = module_.OpLoad(u32_type, ptr, spv::MemoryAccessMask::Aligned, 4u);
        return uniform ? ReadyUniform(value) : value;
    };
    Sirit::Id result{};
    if (ready_->verify) {
        const auto slow = ReadyRead(address, 4, uniform);
        module_.OpStore(ready_flat_word_var_, slow);
        const auto fast = module_.OpLabel();
        const auto merge = module_.OpLabel();
        module_.OpSelectionMerge(merge, spv::SelectionControlMask::MaskNone);
        module_.OpBranchConditional(flat, fast, merge);
        module_.AddLabel(fast);
        const auto value = load_flat();
        module_.OpStore(ready_flat_word_var_, value);
        ReadyFlatMismatch(module_.OpINotEqual(b1, value, slow));
        module_.OpBranch(merge);
        AddLabel(merge);
        if (current_block_ < block_exit_labels_.size()) {
            block_exit_labels_[current_block_] = merge;
        }
        result = NoteType(module_.OpLoad(u32_type, ready_flat_word_var_), u32_type);
    } else {
        const auto fast = module_.OpLabel();
        const auto slow = module_.OpLabel();
        const auto merge = module_.OpLabel();
        module_.OpSelectionMerge(merge, spv::SelectionControlMask::MaskNone);
        module_.OpBranchConditional(flat, fast, slow);
        module_.AddLabel(fast);
        module_.OpStore(ready_flat_word_var_, load_flat());
        module_.OpBranch(merge);
        module_.AddLabel(slow);
        module_.OpStore(ready_flat_word_var_, ReadyRead(address, 4, uniform));
        module_.OpBranch(merge);
        AddLabel(merge);
        if (current_block_ < block_exit_labels_.size()) {
            block_exit_labels_[current_block_] = merge;
        }
        result = NoteType(module_.OpLoad(u32_type, ready_flat_word_var_), u32_type);
    }
    return result;
}

} // namespace GcnV2::Spirv
