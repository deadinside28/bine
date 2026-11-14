// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shader/abi_v2/ready.h"
#include "shader/profile.h"
#include "shader/v2/spirv/spirv_builder.h"

namespace GcnV2::Spirv {

bool Builder::CheckReady() {
    if ((stage_ != Stage::Vertex && stage_ != Stage::Fragment) || table_ ||
        bindless_ != nullptr || injection_ != nullptr || ready_->page_shift < 12 ||
        ready_->page_shift > 30 || (vertex_ != nullptr && vertex_->motion_vectors)) {
        return Fail("ready_mode", "Ready requires a plain VS/PS and a valid page shift");
    }
    for (const auto& resource : plan_.resources) {
        if (resource.kind == Plan::ResourceKind::Constant) {
            continue; // S_LOAD addresses are evaluated from SSA, including nested SRT pointers.
        }
        if (resource.kind != Plan::ResourceKind::Buffer || resource.source_count != 4 ||
            (resource.usage & (Plan::UsageWrite | Plan::UsageStore | Plan::UsageAtomic |
                               Plan::UsageFormatted | Plan::UsageTyped)) != 0) {
            return Fail("ready_resource", "Ready subset accepts only read-only raw buffers");
        }
    }
    for (const auto& mem : program_.mem) {
        if (mem.kind != Ir::MemKind::ScalarLoad && mem.kind != Ir::MemKind::BufferLoad &&
            mem.kind != Ir::MemKind::Export && mem.kind != Ir::MemKind::Interp) {
            return Fail("ready_memory", "memory operation outside the Ready read-only subset");
        }
        if (mem.resource_arg != Ir::NoArg &&
            (mem.group >= plan_.node_slots.size() || plan_.node_slots[mem.group] == Plan::NoSlot)) {
            return Fail("ready_dynamic", "untraced V#");
        }
    }
    return true;
}

Sirit::Id Builder::ReadyPush() {
    if (push_data_var_.value != 0) {
        return push_data_var_;
    }
    const auto u32_type = T(Basic::U32);
    const auto f32 = T(Basic::F32);
    const auto ud = module_.TypeArray(u32_type, ConstU32(16));
    module_.Decorate(ud, spv::Decoration::ArrayStride, 4u);
    const std::array<Sirit::Id, 10> members{
        ud, ud, f32, f32, f32, f32, u32_type, u32_type, u32_type, u32_type};
    const auto block = module_.TypeStruct(members);
    module_.Decorate(block, spv::Decoration::Block);
    module_.Name(block, "ReadyPushData");
    for (u32 i = 0; i < members.size(); ++i) {
        module_.MemberDecorate(block, i, spv::Decoration::Offset,
                               i < 2 ? i * 64u : 128u + (i - 2u) * 4u);
    }
    push_data_var_ = module_.AddGlobalVariable(Ptr(spv::StorageClass::PushConstant, block),
                                               spv::StorageClass::PushConstant);
    return push_data_var_;
}

Sirit::Id Builder::ReadyPushWord(u32 member) {
    const auto type = T(member >= 2 && member <= 5 ? Basic::F32 : Basic::U32);
    const auto value = module_.OpLoad(type, module_.OpAccessChain(
        Ptr(spv::StorageClass::PushConstant, type), ReadyPush(), ConstU32(member)));
    return AsU32(NoteType(value, type));
}

Sirit::Id Builder::ReadyPointer(Sirit::Id low, Sirit::Id high) {
    return module_.OpBitwiseOr(T(Basic::U64), module_.OpUConvert(T(Basic::U64), low),
        module_.OpShiftLeftLogical(T(Basic::U64), module_.OpUConvert(T(Basic::U64), high),
                                   ConstU64(32)));
}

void Builder::DeclareReadyReader() {
    // Keep the address translation in a separate function. Inline selections would split a
    // GCN loop header between its phis and OpLoopMerge, violating structured SPIR-V rules.
    const auto u32_type = T(Basic::U32);
    const auto u64_type = T(Basic::U64);
    const auto b1 = T(Basic::Bool);
    const auto storage = spv::StorageClass::StorageBuffer;
    const auto pt = module_.AddGlobalVariable(Ptr(storage, BufferStruct()), storage);
    module_.Name(pt, "ready_page_table");
    module_.Decorate(pt, spv::Decoration::DescriptorSet, Shader::AbiV2::ReadySet);
    module_.Decorate(pt, spv::Decoration::Binding, Shader::AbiV2::ReadyPageTableBinding);
    module_.Decorate(pt, spv::Decoration::NonWritable);
    const auto type = module_.TypeFunction(u32_type, u64_type);
    ready_read_fn_ = module_.OpFunction(u32_type, spv::FunctionControlMask::Inline, type);
    module_.Name(ready_read_fn_, "ready_read_aligned_u32");
    const auto address = module_.OpFunctionParameter(u64_type);
    module_.AddLabel(module_.OpLabel());
    const auto relative = module_.OpISub(u64_type, address, ConstU64(Shader::PageTableBase));
    // Unsigned subtraction also rejects addresses below the window. Clamp the table index
    // before loading: OpSelect after an out-of-bounds load cannot protect the device.
    const auto in_window = module_.OpULessThan(b1, relative, ConstU64(Shader::PageTableSpan));
    const auto page = module_.OpSelect(u64_type, in_window,
        module_.OpShiftRightLogical(u64_type, relative, ConstU64(ready_->page_shift)), ConstU64(0));
    const auto index = module_.OpIMul(u32_type, module_.OpUConvert(u32_type, page), ConstU32(2));
    const auto word = [&](Sirit::Id i) {
        return module_.OpLoad(u32_type, module_.OpAccessChain(Ptr(storage, u32_type), pt, ConstU32(0), i));
    };
    const auto base = ReadyPointer(word(index), word(AddU32(index, ConstU32(1))));
    const auto mapped = module_.OpLogicalAnd(b1, in_window,
        module_.OpINotEqual(b1, base, ConstU64(0)));
    const auto offset = module_.OpBitwiseAnd(u64_type, relative,
        ConstU64(((u64{1} << ready_->page_shift) - 1) & ~u64{3}));
    const auto zero = ReadyPointer(ReadyPushWord(8), ReadyPushWord(9));
    const auto safe = module_.OpSelect(u64_type, mapped, module_.OpIAdd(u64_type, base, offset), zero);
    const auto ptr = module_.OpConvertUToPtr(Ptr(spv::StorageClass::PhysicalStorageBuffer, u32_type), safe);
    const auto loaded = module_.OpLoad(u32_type, ptr, spv::MemoryAccessMask::Aligned, 4u);
    module_.OpReturnValue(module_.OpSelect(u32_type, mapped, loaded, ConstU32(0)));
    module_.OpFunctionEnd();
}

Sirit::Id Builder::ReadyRead(Sirit::Id address, u32 bytes) {
    const auto u32_type = T(Basic::U32);
    const auto u64_type = T(Basic::U64);
    const auto aligned = module_.OpBitwiseAnd(u64_type, address, ConstU64(~u64{3}));
    const auto low = module_.OpFunctionCall(u32_type, ready_read_fn_, aligned);
    const auto byte = module_.OpBitwiseAnd(u32_type, module_.OpUConvert(u32_type, address), ConstU32(3));
    const auto shift = MulU32(byte, ConstU32(8));
    auto result = module_.OpShiftRightLogical(u32_type, low, shift);
    if (bytes > 1) {
        // The second aligned access translates its own page, so an unaligned read crossing a
        // page boundary never assumes physically contiguous guest pages.
        const auto high = module_.OpFunctionCall(u32_type, ready_read_fn_,
            module_.OpIAdd(u64_type, aligned, ConstU64(4)));
        const auto combined = module_.OpShiftRightLogical(u64_type, ReadyPointer(low, high),
                                                         module_.OpUConvert(u64_type, shift));
        result = module_.OpUConvert(u32_type, combined);
    }
    if (bytes < 4) {
        result = module_.OpBitwiseAnd(u32_type, result, ConstU32((1u << (bytes * 8u)) - 1));
    }
    return NoteType(result, u32_type);
}

Sirit::Id Builder::ReadyLoad(const Ir::Inst& inst, const Ir::MemInfo& mem,
                            Sirit::Id offset, u32 bytes) {
    const auto u32_type = T(Basic::U32);
    const auto u64_type = T(Basic::U64);
    if (mem.kind == Ir::MemKind::ScalarLoad && mem.resource_arg == Ir::NoArg) {
        if (mem.address_arg == Ir::NoArg || mem.address_arg >= inst.args.size()) {
            Fail("ready_address", "S_LOAD has no address");
            return ConstU32(0);
        }
        const auto base = module_.OpBitwiseAnd(u64_type, AsU64(Value(inst.args[mem.address_arg])),
                                              ConstU64(0xFFFFFFFFFFFFull));
        return ReadyRead(module_.OpIAdd(u64_type, base, module_.OpUConvert(u64_type, offset)), bytes);
    }
    const u32 slot = plan_.node_slots[inst.imm];
    if (slot == Plan::NoSlot || slot >= plan_.resources.size()) {
        Fail("ready_dynamic", "load has no V# plan slot");
        return ConstU32(0);
    }
    if (mem.resource_arg == Ir::NoArg || mem.resource_arg + 4u > inst.args.size()) {
        Fail("ready_descriptor", "load has no four-word V# operand");
        return ConstU32(0);
    }
    // The plan identifies a resource, but its flattened provenance cannot represent a nested
    // SRT chain. The actual GCN descriptor operands already contain all SSA dereferences.
    const auto d0 = AsU32(Value(inst.args[mem.resource_arg]));
    const auto d1 = AsU32(Value(inst.args[mem.resource_arg + 1]));
    const auto records = AsU32(Value(inst.args[mem.resource_arg + 2]));
    const auto stride = module_.OpBitFieldUExtract(u32_type, d1, ConstU32(16), ConstU32(14));
    // Match Gcn::Buffer::GetSize, including its 32-bit multiplication semantics.
    const auto size = module_.OpSelect(u32_type,
        module_.OpIEqual(T(Basic::Bool), stride, ConstU32(0)), records,
        module_.OpIMul(u32_type, records, stride));
    const auto in_range = module_.OpULessThanEqual(T(Basic::Bool),
        module_.OpIAdd(u64_type, module_.OpUConvert(u64_type, offset), ConstU64(bytes)),
        module_.OpUConvert(u64_type, size));
    const auto base = ReadyPointer(d0, module_.OpBitwiseAnd(u32_type, d1, ConstU32(0xFF)));
    const auto address = module_.OpSelect(u64_type, in_range,
        module_.OpIAdd(u64_type, base, module_.OpUConvert(u64_type, offset)), ConstU64(0));
    const auto value = ReadyRead(address, bytes);
    return module_.OpSelect(u32_type, in_range, value, ConstU32(0));
}

} // namespace GcnV2::Spirv
