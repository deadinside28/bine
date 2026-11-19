// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_V2_READY_TSHARP_INDEX: the Ready ABI's T#/S# bindless indices computed on the CPU. The
// admission already resolves every descriptor of an admitted draw by value, and publication
// turns each (sharp, spec) into a bindless array index; the draw's push block carries those
// indices so the module reads one instead of hashing the sharp and walking the Set 2 table.
// A 0xFFFF entry (and any ordinal past the eight per stage) keeps the old hash lookup: the
// index block is an optimization, never the only way to resolve a descriptor.
#include "shader/abi_v2/ready.h"
#include "shader/abi_v2/ready_gpu_prep.h"
#include "shader/v2/spirv/spirv_builder.h"

namespace GcnV2::Spirv {
namespace {

/// The dense ordinal of `slot` among the plan's resources of one kind. The CPU reproduces it by
/// counting the same kind over `pipeline.V2Descriptors(stage)` (plan order there too).
u32 OrdinalOf(const Plan::Plan& plan, u32 slot, Plan::ResourceKind kind) {
    u32 ordinal = 0;
    for (u32 i = 0; i < slot && i < plan.resources.size(); ++i) {
        if (plan.resources[i].kind == kind) {
            ++ordinal;
        }
    }
    return ordinal;
}

} // namespace

void Builder::DeclareReadyIndexPick() {
    if (ready_ == nullptr || !ready_->tsharp_index) {
        return;
    }
    const auto u32_type = T(Basic::U32);
    const auto u64_type = T(Basic::U64);
    const auto b1 = T(Basic::Bool);
    const auto storage = spv::StorageClass::StorageBuffer;
    const auto fn_u32_ptr = Ptr(spv::StorageClass::Function, u32_type);
    const int aux_slot = ReadyAuxSlot();
    // A stage's entries: fragment 0..7, vertex/local/export 8..15; HS/DS/GS read 0..7 from their
    // aux block in ReadyMultiStageFlatArgs (flat_bda + 512 + aux_slot * 384).
    const u32 base = IsVertexClass(stage_) ? Shader::AbiV2::ReadyIndexPerStage : 0;
    for (u32 slot = 0; slot < plan_.resources.size(); ++slot) {
        const auto& resource = plan_.resources[slot];
        const bool sampler = resource.kind == Plan::ResourceKind::Sampler;
        if (!sampler && resource.kind != Plan::ResourceKind::Image) {
            continue;
        }
        if (!ready_->allow_images) {
            continue;
        }
        const u32 ordinal =
            OrdinalOf(plan_, slot, sampler ? Plan::ResourceKind::Sampler : Plan::ResourceKind::Image);
        if (ordinal >= Shader::AbiV2::ReadyIndexPerStage) {
            continue; // beyond the block: the slot keeps the hash lookup
        }
        const u32 entry = base + ordinal;
        const u32 member = (sampler ? Shader::AbiV2::ReadyFirstSamplerIndexMember
                                    : Shader::AbiV2::ReadyFirstImageIndexMember) +
                           entry / 2u;
        const u32 shift = ((aux_slot >= 0 ? ordinal : entry) % 2u) * 16u;
        const u32 aux_byte_offset =
            aux_slot >= 0
                ? (sampler ? Shader::AbiV2::ReadyAuxSamplerIndexOffset(u32(aux_slot), ordinal / 2u)
                           : Shader::AbiV2::ReadyAuxImageIndexOffset(u32(aux_slot), ordinal / 2u))
                : 0u;
        const u32 spec_key =
            sampler ? ReadySamplerSpecKey(resource, SamplerSpec(resource.slot),
                                          SamplerAppliesSceneMipBias(slot))
                    : ReadyImageSpecKey(resource, ImageSpec(resource.slot));
        const Sirit::Id lookup =
            sampler ? ready_lookup_sampler_fn_ : ready_lookup_image_fn_;
        if (lookup.value == 0) {
            return; // the control/lookup block was not declared: not a Ready image module
        }
        const u32 sharp_words = sampler ? 4u : 8u;
        std::vector<Sirit::Id> param_types(sharp_words, u32_type);
        const auto fn_type = module_.TypeFunction(u32_type, param_types);
        const auto fn = module_.OpFunction(u32_type, spv::FunctionControlMask::MaskNone, fn_type);
        module_.Name(fn, sampler ? "ready_index_sampler_" + std::to_string(slot)
                                 : "ready_index_image_" + std::to_string(slot));
        std::vector<Sirit::Id> params(sharp_words);
        for (u32 i = 0; i < sharp_words; ++i) {
            params[i] = module_.OpFunctionParameter(u32_type);
        }
        module_.AddLabel(module_.OpLabel());
        // A function's OpVariable instructions must be the first ones in its first block.
        Sirit::Id result_var{};
        if (!ready_->verify) {
            result_var = module_.AddLocalVariable(fn_u32_ptr, spv::StorageClass::Function);
        }
        Sirit::Id packed{};
        if (aux_slot >= 0) {
            const Sirit::Id packed_var =
                module_.AddLocalVariable(fn_u32_ptr, spv::StorageClass::Function);
            module_.OpStore(packed_var, ConstU32(0xFFFFFFFFu));
            // BB_V2_GPU_FLAT_PREP: the aux block follows the row (base + draw id * stride); the
            // old compact push has no flat BDA member, so the row is recomputed here.
            const auto row = ready_->gpu_flat_prep
                                 ? ReadyRowBdaInline()
                                 : ReadyPointer(ReadyPushWord(Shader::AbiV2::ReadyFirstFlatMember),
                                                ReadyPushWord(Shader::AbiV2::ReadyFirstFlatMember +
                                                              1u));
            const auto row_ok = module_.OpINotEqual(b1, row, ConstU64(0));
            const auto row_load = module_.OpLabel();
            const auto row_merge = module_.OpLabel();
            module_.OpSelectionMerge(row_merge, spv::SelectionControlMask::MaskNone);
            module_.OpBranchConditional(row_ok, row_load, row_merge);
            module_.AddLabel(row_load);
            const auto ptr = module_.OpConvertUToPtr(
                Ptr(spv::StorageClass::PhysicalStorageBuffer, u32_type),
                module_.OpIAdd(u64_type, row, ConstU64(aux_byte_offset)));
            module_.OpStore(packed_var,
                            module_.OpLoad(u32_type, ptr, spv::MemoryAccessMask::Aligned, 4u));
            module_.OpBranch(row_merge);
            module_.AddLabel(row_merge);
            packed = module_.OpLoad(u32_type, packed_var);
        } else if (ready_->gpu_flat_prep) {
            // BB_V2_GPU_FLAT_PREP: the packed half lives in the compute-prepared row. A draw
            // without a row (the fallback) reads the zero page and keeps ReadyNoIndex, the same
            // value a host row the CPU could not fill would carry.
            const u32 base = sampler
                                 ? Shader::AbiV2::ReadyGpuRowSamplerIndexOffset(ready_->multistage)
                                 : Shader::AbiV2::ReadyGpuRowImageIndexOffset(ready_->multistage);
            const u32 word = member - (sampler ? Shader::AbiV2::ReadyFirstSamplerIndexMember
                                               : Shader::AbiV2::ReadyFirstImageIndexMember);
            const auto row = ReadyRowBdaInline();
            const auto row_ok = module_.OpINotEqual(b1, row, ConstU64(0));
            const auto zero = ReadyPointer(ReadyPushWord(8), ReadyPushWord(9));
            const auto address = module_.OpSelect(
                u64_type, row_ok,
                module_.OpIAdd(u64_type, row, ConstU64(base + word * 4u)), zero);
            const auto ptr = module_.OpConvertUToPtr(
                Ptr(spv::StorageClass::PhysicalStorageBuffer, u32_type), address);
            const auto loaded =
                module_.OpLoad(u32_type, ptr, spv::MemoryAccessMask::Aligned, 4u);
            packed = module_.OpSelect(u32_type, row_ok, loaded, ConstU32(0xFFFFFFFFu));
        } else {
            packed = ReadyPushWord(member);
        }
        const auto index = module_.OpBitFieldUExtract(u32_type, packed, ConstU32(shift),
                                                      ConstU32(16));
        // The hash lookup fails safe on an epoch bump (its entry epoch will not match), while a
        // pushed index resolved before the bump could name a bindless slot the new epoch freed:
        // only an index published under the table epoch the GPU holds now is used.
        const auto ctrl_epoch = module_.OpLoad(
            u32_type, module_.OpAccessChain(Ptr(storage, u32_type), ready_control_var_,
                                            ConstU32(0), ConstU32(5)));
        const auto epoch_ok = module_.OpIEqual(b1, ctrl_epoch, ReadyPushWord(10));
        const auto has_value =
            module_.OpINotEqual(b1, index, ConstU32(Shader::AbiV2::ReadyNoIndex));
        const auto has_index = module_.OpLogicalAnd(b1, epoch_ok, has_value);
        std::vector<Sirit::Id> call_args = params;
        call_args.push_back(ConstU32(spec_key));
        if (ready_->verify) {
            // Verify mode is the oracle for the CPU index: the hash lookup still runs, a
            // disagreement lands in ReadyControlBuffer::index_mismatch (word 9), and the frame
            // follows the CPU index whenever its epoch is current (so it compares against C0).
            const auto hashed = module_.OpFunctionCall(u32_type, lookup, call_args);
            const auto differs = module_.OpINotEqual(b1, hashed, index);
            // Compare every pushed value, even one whose epoch already moved: that is exactly the
            // stale-index draw this walk-up flag must expose. The image still follows has_index.
            const auto mismatch = module_.OpLogicalAnd(b1, has_value, differs);
            const auto then_label = module_.OpLabel();
            const auto merge_label = module_.OpLabel();
            module_.OpSelectionMerge(merge_label, spv::SelectionControlMask::MaskNone);
            module_.OpBranchConditional(mismatch, then_label, merge_label);
            module_.AddLabel(then_label);
            const auto mismatch_ptr = module_.OpAccessChain(
                Ptr(storage, u32_type), ready_control_var_, ConstU32(0), ConstU32(9));
            module_.OpAtomicIAdd(u32_type, mismatch_ptr, ConstU32(u32(spv::Scope::Device)),
                                 ConstU32(u32(spv::MemorySemanticsMask::MaskNone)), ConstU32(1));
            module_.OpBranch(merge_label);
            module_.AddLabel(merge_label);
            module_.OpReturnValue(module_.OpSelect(u32_type, has_index, index, hashed));
        } else {
            // One uniform branch on the pushed word: the hash lookup (and its loop) is not
            // executed for a draw whose CPU index is present.
            const auto then_label = module_.OpLabel();
            const auto else_label = module_.OpLabel();
            const auto merge_label = module_.OpLabel();
            module_.OpSelectionMerge(merge_label, spv::SelectionControlMask::MaskNone);
            module_.OpBranchConditional(has_index, then_label, else_label);
            module_.AddLabel(then_label);
            module_.OpStore(result_var, index);
            module_.OpBranch(merge_label);
            module_.AddLabel(else_label);
            module_.OpStore(result_var, module_.OpFunctionCall(u32_type, lookup, call_args));
            module_.OpBranch(merge_label);
            module_.AddLabel(merge_label);
            module_.OpReturnValue(module_.OpLoad(u32_type, result_var));
        }
        module_.OpFunctionEnd();
        (sampler ? ready_pick_sampler_fn_ : ready_pick_image_fn_).emplace(slot, fn);
    }
}

Sirit::Id Builder::ReadyIndexPick(u32 slot, bool sampler,
                                  const std::vector<Sirit::Id>& sharp) {
    const auto& functions = sampler ? ready_pick_sampler_fn_ : ready_pick_image_fn_;
    const auto it = functions.find(slot);
    if (it == functions.end()) {
        return {};
    }
    return module_.OpFunctionCall(T(Basic::U32), it->second, sharp);
}

} // namespace GcnV2::Spirv
