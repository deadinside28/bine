// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bbport translator v2, step 6: buffer and LDS atomics. Buffers are StorageBuffers at their plan
// slot, addressed like the v2 loads/stores (GCN in-buffer byte offset); LDS is the Workgroup
// array. The GCN result is the old value and is written only for GLC / _RTN forms, so the
// non-returning instruction is still emitted for its side effect and its result is dropped.
#include <string_view>

#include "shader/v2/spirv/spirv_builder.h"

namespace GcnV2::Spirv {

namespace {

bool IsSupportedIntegerAtomic(Ir::AtomicOp op) noexcept {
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
        return true;
    default:
        return false;
    }
}

} // namespace

bool Builder::EmitBufferAtomic(const Ir::Inst& inst, const Ir::MemInfo& mem) {
    const std::string_view name =
        mem.name < program_.mem_names.size() ? std::string_view(program_.mem_names[mem.name])
                                             : std::string_view("?");
    if (custom_emitter_ != nullptr) {
        bool handled = false;
        const bool ok = custom_emitter_->TryEmitBufferStore(*this, inst, mem, handled);
        if (handled) {
            return ok;
        }
    }
    // BB_LAYER_MEMORY: a paged slot's binding is its record, not the V# range; the atomic
    // addressing has no page-table lowering here.
    if (const u32 paged_slot = MemSlot(inst);
        paged_slot != Core::NoResourceSlot && PagedSlot(paged_slot)) {
        return Fail("paged_atomic", std::string(name));
    }
    const Ir::AtomicOp op = mem.atomic_op;
    if (mem.size != 4 || !IsSupportedIntegerAtomic(op)) {
        return Fail("buffer_atomic", std::string(name));
    }
    const bool implicit = op == Ir::AtomicOp::Inc || op == Ir::AtomicOp::Dec;
    const u32 data_words = op == Ir::AtomicOp::CmpSwap ? 2u : implicit ? 0u : 1u;
    const auto args = program_.Args(inst);
    if (data_words != 0 && (mem.data_arg == Ir::NoArg ||
                            mem.data_arg + data_words > args.size())) {
        return Fail("memory_payload", std::string(name));
    }
    const Sirit::Id address = BufferAddress(inst, mem);
    const u32 slot = MemSlot(inst);
    const bool table_buf = UsesTableBuffer(slot);
    Sirit::Id pointer{};
    Sirit::Id in_range{};
    if (table_buf) {
        pointer = TableRangePointer(slot, address, 4u, T(Basic::U32), in_range,
                                    /*require_dword_aligned=*/true);
        if (pointer.value == 0) {
            return false;
        }
    } else {
        const Sirit::Id buffer = BufferForMem(inst, mem);
        if (buffer.value == 0) {
            return Fail("dynamic_resource", std::string(name));
        }
        const Sirit::Id index =
            module_.OpShiftRightLogical(T(Basic::U32), AsU32(address), ConstU32(2));
        pointer = module_.OpAccessChain(
            Ptr(spv::StorageClass::StorageBuffer, T(Basic::U32)), buffer, ConstU32(0), index);
    }
    // GCN atomics have no ordering beyond the instruction: relaxed, device scope for the
    // globally visible buffer. GLC selects the old-value result; SLC only widens the cache
    // level and needs no SPIR-V operand without the Vulkan memory model.
    const Sirit::Id scope = ConstU32(u32(spv::Scope::Device));
    const Sirit::Id semantics = ConstU32(0);
    const auto value = [&](u32 arg) { return AsU32(Value(args[mem.data_arg + arg])); };
    // A lane outside the wave's EXEC must not touch the buffer: its payload is the old
    // (undefined) register value, and an unguarded atomic adds that garbage to the counter.
    const std::vector<u32> results = MemResults(inst.imm);
    const bool has_result = !results.empty() && results[0] != Ir::NoValue;
    Sirit::Id merge{};
    Sirit::Id body{};
    Sirit::Id from{};
    if (!(table_buf ? BeginStoreGuard(inst, mem, in_range, merge, &body, &from)
                    : BeginExecGuard(inst, mem, merge, &body, &from))) {
        return false;
    }
    Sirit::Id old{};
    switch (op) {
    case Ir::AtomicOp::Swap:
        old = module_.OpAtomicExchange(T(Basic::U32), pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::CmpSwap:
        // GCN CMPSWAP: VGPR0 is the new value, VGPR1 the comparator; SPIR-V takes them in
        // that order and the comparator last.
        old = module_.OpAtomicCompareExchange(T(Basic::U32), pointer, scope, semantics,
                                              semantics, value(0), value(1));
        break;
    case Ir::AtomicOp::Add:
        old = module_.OpAtomicIAdd(T(Basic::U32), pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::Sub:
        old = module_.OpAtomicISub(T(Basic::U32), pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::SMin:
        old = module_.OpAtomicSMin(T(Basic::U32), pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::UMin:
        old = module_.OpAtomicUMin(T(Basic::U32), pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::SMax:
        old = module_.OpAtomicSMax(T(Basic::U32), pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::UMax:
        old = module_.OpAtomicUMax(T(Basic::U32), pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::And:
        old = module_.OpAtomicAnd(T(Basic::U32), pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::Or:
        old = module_.OpAtomicOr(T(Basic::U32), pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::Xor:
        old = module_.OpAtomicXor(T(Basic::U32), pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::Inc:
        old = module_.OpAtomicIIncrement(T(Basic::U32), pointer, scope, semantics);
        break;
    case Ir::AtomicOp::Dec:
        old = module_.OpAtomicIDecrement(T(Basic::U32), pointer, scope, semantics);
        break;
    default:
        return Fail("buffer_atomic", std::string(name));
    }
    if (has_result) {
        SetValue(results[0], EndExecGuardValue(merge, body, from, old), T(Basic::U32));
    } else {
        EndExecGuard(merge);
    }
    return true;
}

bool Builder::EmitSharedAtomic(const Ir::Inst& inst, const Ir::MemInfo& mem) {
    const std::string_view name =
        mem.name < program_.mem_names.size() ? std::string_view(program_.mem_names[mem.name])
                                             : std::string_view("?");
    const Ir::AtomicOp op = mem.atomic_op;
    const auto args = program_.Args(inst);
    if (stage_ != Core::ShaderStage::Compute || mem.size != 4 || (mem.flags & Ir::MemDual) != 0 ||
        mem.address_arg == Ir::NoArg || mem.address_arg >= args.size() ||
        !IsSupportedIntegerAtomic(op)) {
        return Fail("shared_atomic", std::string(name));
    }
    const bool implicit = op == Ir::AtomicOp::Inc || op == Ir::AtomicOp::Dec;
    const u32 data_words = op == Ir::AtomicOp::CmpSwap ? 2u : implicit ? 0u : 1u;
    if (data_words != 0 && (mem.data_arg == Ir::NoArg ||
                            mem.data_arg + data_words > args.size())) {
        return Fail("memory_payload", std::string(name));
    }
    const Sirit::Id lds = LdsVar();
    const Sirit::Id address = module_.OpIAdd(
        T(Basic::U32), AsU32(Value(args[mem.address_arg])), ConstU32(mem.ds_offset));
    const Sirit::Id index =
        module_.OpShiftRightLogical(T(Basic::U32), address, ConstU32(2));
    const Sirit::Id pointer = module_.OpAccessChain(
        Ptr(spv::StorageClass::Workgroup, T(Basic::U32)), lds, index);
    // LDS is per workgroup: Workgroup scope is the narrowest legal one. Relaxed ordering matches
    // S_BARRIER as the only cross-wave ordering the hardware offers.
    const Sirit::Id scope = ConstU32(u32(spv::Scope::Workgroup));
    const Sirit::Id semantics = ConstU32(0);
    const auto value = [&](u32 arg) { return AsU32(Value(args[mem.data_arg + arg])); };
    // A lane outside EXEC must not update LDS: the v2 register writeback leaves its payload at
    // the old (possibly undefined) value, which an unguarded atomic would write into the array.
    const std::vector<u32> results = MemResults(inst.imm);
    const bool has_result = !results.empty() && results[0] != Ir::NoValue;
    Sirit::Id merge{};
    Sirit::Id body{};
    Sirit::Id from{};
    if (!BeginExecGuard(inst, mem, merge, &body, &from)) {
        return false;
    }
    Sirit::Id old{};
    switch (op) {
    case Ir::AtomicOp::Swap:
        old = module_.OpAtomicExchange(T(Basic::U32), pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::CmpSwap:
        // GCN CMPST keeps the comparator in src[1] and the new value in src[2]; the IR stores
        // them in that order (data word 0 = comparator, see EmitSharedMemory). SPIR-V takes
        // (value, comparator), hence value(1), value(0).
        old = module_.OpAtomicCompareExchange(T(Basic::U32), pointer, scope, semantics,
                                              semantics, value(1), value(0));
        break;
    case Ir::AtomicOp::Add:
        old = module_.OpAtomicIAdd(T(Basic::U32), pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::Sub:
        old = module_.OpAtomicISub(T(Basic::U32), pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::SMin:
        old = module_.OpAtomicSMin(T(Basic::U32), pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::UMin:
        old = module_.OpAtomicUMin(T(Basic::U32), pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::SMax:
        old = module_.OpAtomicSMax(T(Basic::U32), pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::UMax:
        old = module_.OpAtomicUMax(T(Basic::U32), pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::And:
        old = module_.OpAtomicAnd(T(Basic::U32), pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::Or:
        old = module_.OpAtomicOr(T(Basic::U32), pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::Xor:
        old = module_.OpAtomicXor(T(Basic::U32), pointer, scope, semantics, value(0));
        break;
    case Ir::AtomicOp::Inc:
        old = module_.OpAtomicIIncrement(T(Basic::U32), pointer, scope, semantics);
        break;
    case Ir::AtomicOp::Dec:
        old = module_.OpAtomicIDecrement(T(Basic::U32), pointer, scope, semantics);
        break;
    default:
        return Fail("shared_atomic", std::string(name));
    }
    if (has_result) {
        SetValue(results[0], EndExecGuardValue(merge, body, from, old), T(Basic::U32));
    } else {
        EndExecGuard(merge);
    }
    return true;
}

} // namespace GcnV2::Spirv
