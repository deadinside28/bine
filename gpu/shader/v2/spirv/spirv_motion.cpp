// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, step 5: object motion vectors in a vertex module. The module writes its
// clip position for this frame and reads the one of the previous frame (same draw, same vertex)
// through the session's motion buffers, addressed by buffer device addresses as the old
// backend's EmitVertexMotion does (backend/spirv/emit_spirv_special.cpp). The two extra outputs
// are the varyings MotionVectors::CurrentLocation/PreviousLocation the fragment stage reads.
#include "shader/runtime_info.h"
#include "shader/v2/spirv/spirv_builder.h"

namespace GcnV2::Spirv {

bool Builder::EmitVertexMotion() {
    if (stage_ != Stage::Vertex || vertex_ == nullptr || !vertex_->motion_vectors) {
        return true;
    }
    const Sirit::Id f32_type = T(Basic::F32);
    const Sirit::Id u32_type = T(Basic::U32);
    const Sirit::Id u64_type = T(Basic::U64);
    const Sirit::Id bool_type = T(Basic::Bool);
    const Sirit::Id vec4 = Vec(f32_type, 4);
    const Sirit::Id position = module_.OpLoad(vec4, PositionOutput());
    const Sirit::Id param_index = MotionParam();
    const auto address = [&](u64 base, Sirit::Id index, u32 stride) {
        const Sirit::Id scaled =
            module_.OpIMul(u64_type, module_.OpUConvert(u64_type, index), ConstU64(stride));
        return module_.OpIAdd(u64_type, ConstU64(base), scaled);
    };
    const Sirit::Id u32x4_ptr = Ptr(spv::StorageClass::PhysicalStorageBuffer, Vec(u32_type, 4));
    const Sirit::Id f32x4_ptr = Ptr(spv::StorageClass::PhysicalStorageBuffer, vec4);
    // Per-draw parameters (u32x4 store base, load base, vertices per instance, flags) and the
    // draw's vertex offsets, at MotionVectors::params_address + index * 32.
    const Sirit::Id params = module_.OpLoad(
        Vec(u32_type, 4),
        module_.OpConvertUToPtr(u32x4_ptr, address(::Shader::MotionVectors::params_address,
                                                   param_index, 32)),
        spv::MemoryAccessMask::Aligned, 16u);
    const Sirit::Id store_base = module_.OpCompositeExtract(u32_type, params, 0u);
    const Sirit::Id load_base = module_.OpCompositeExtract(u32_type, params, 1u);
    const Sirit::Id vertices = module_.OpCompositeExtract(u32_type, params, 2u);
    const Sirit::Id flags = module_.OpCompositeExtract(u32_type, params, 3u);
    const Sirit::Id offsets = module_.OpLoad(
        Vec(u32_type, 4),
        module_.OpConvertUToPtr(
            u32x4_ptr,
            address(::Shader::MotionVectors::params_address + 16, param_index, 32)),
        spv::MemoryAccessMask::Aligned, 16u);
    const Sirit::Id first_vertex = module_.OpCompositeExtract(u32_type, offsets, 0u);
    const Sirit::Id first_instance = module_.OpCompositeExtract(u32_type, offsets, 1u);
    const Sirit::Id instances = module_.OpCompositeExtract(u32_type, offsets, 2u);
    // gl_VertexIndex/gl_InstanceIndex already include the draw's first vertex/instance.
    const Sirit::Id vertex = module_.OpISub(
        u32_type, VertexBuiltin(spv::BuiltIn::VertexIndex), first_vertex);
    const Sirit::Id instance = module_.OpISub(
        u32_type, VertexBuiltin(spv::BuiltIn::InstanceIndex), first_instance);
    const Sirit::Id in_range = module_.OpLogicalAnd(
        bool_type, module_.OpULessThan(bool_type, vertex, vertices),
        module_.OpULessThan(bool_type, instance, instances));
    const Sirit::Id slot = module_.OpIAdd(
        u32_type, vertex, module_.OpIMul(u32_type, instance, vertices));
    const auto flag = [&](u32 bit) {
        return module_.OpLogicalAnd(
            bool_type, in_range,
            module_.OpINotEqual(
                bool_type,
                module_.OpBitwiseAnd(u32_type, flags, ConstU32(bit)), ConstU32(0)));
    };
    // FlagInstanceTable (BB_V2_INSTANCE_MOTION): the instance's table entry says whether it
    // stores, and which slot of last frame's store is its own (instances are matched by the
    // hash of their world matrices, so the load slot is not the store slot). The load without a
    // branch: a draw without a table reads the table's first entry, which always exists.
    const Sirit::Id use_table = flag(::Shader::MotionVectors::FlagInstanceTable);
    const Sirit::Id table_index = module_.OpIAdd(
        u32_type, module_.OpCompositeExtract(u32_type, offsets, 3u), instance);
    const u64 table_base = ::Shader::MotionVectors::params_address +
                           ::Shader::MotionVectors::TableOffset;
    const Sirit::Id table_address = module_.OpSelect(
        u64_type, use_table, address(table_base, table_index, 4), ConstU64(table_base));
    const Sirit::Id entry = module_.OpSelect(
        u32_type, use_table,
        module_.OpLoad(u32_type,
                       module_.OpConvertUToPtr(
                           Ptr(spv::StorageClass::PhysicalStorageBuffer, u32_type), table_address),
                       spv::MemoryAccessMask::Aligned, 4u),
        ConstU32(0));
    const Sirit::Id skip = module_.OpLogicalAnd(
        bool_type, use_table, module_.OpIEqual(bool_type, entry, ConstU32(0xFFFFFFFFu)));
    const Sirit::Id has_history = module_.OpLogicalOr(
        bool_type, module_.OpLogicalNot(bool_type, use_table),
        module_.OpINotEqual(bool_type, entry, ConstU32(0)));
    const Sirit::Id not_skip = module_.OpLogicalNot(bool_type, skip);
    const Sirit::Id do_store = module_.OpLogicalAnd(
        bool_type, flag(::Shader::MotionVectors::FlagStore), not_skip);
    const Sirit::Id do_load = module_.OpLogicalAnd(
        bool_type,
        module_.OpLogicalAnd(bool_type, flag(::Shader::MotionVectors::FlagLoad), not_skip),
        has_history);
    const Sirit::Id load_instance = module_.OpSelect(
        u32_type, use_table, module_.OpISub(u32_type, entry, ConstU32(1)), instance);
    const Sirit::Id load_slot = module_.OpIAdd(
        u32_type, vertex, module_.OpIMul(u32_type, load_instance, vertices));
    const Sirit::Id store_label = module_.OpLabel();
    const Sirit::Id store_merge = module_.OpLabel();
    module_.OpSelectionMerge(store_merge, spv::SelectionControlMask::MaskNone);
    module_.OpBranchConditional(do_store, store_label, store_merge);
    module_.AddLabel(store_label);
    const Sirit::Id store_address = address(
        ::Shader::MotionVectors::positions_address,
        module_.OpIAdd(u32_type, store_base, slot), 16);
    // Indexed draws may invoke the same vertex more than once. Atomic component stores avoid
    // write/write races; all these invocations store the same clip position.
    const Sirit::Id scalar_ptr = Ptr(spv::StorageClass::PhysicalStorageBuffer, u32_type);
    for (u32 i = 0; i < 4; ++i) {
        const Sirit::Id pointer = module_.OpConvertUToPtr(
            scalar_ptr,
            module_.OpIAdd(u64_type, store_address, ConstU64(u64(i) * 4)));
        const Sirit::Id bits =
            module_.OpBitcast(u32_type, module_.OpCompositeExtract(f32_type, position, i));
        module_.OpAtomicExchange(u32_type, pointer, ConstU32(u32(spv::Scope::Device)),
                                 ConstU32(0), bits);
    }
    module_.OpBranch(store_merge);
    module_.AddLabel(store_merge);

    const Sirit::Id load_label = module_.OpLabel();
    const Sirit::Id load_merge = module_.OpLabel();
    module_.OpSelectionMerge(load_merge, spv::SelectionControlMask::MaskNone);
    module_.OpBranchConditional(do_load, load_label, load_merge);
    module_.AddLabel(load_label);
    const Sirit::Id loaded = module_.OpLoad(
        vec4,
        module_.OpConvertUToPtr(
            f32x4_ptr,
            address(::Shader::MotionVectors::positions_address,
                    module_.OpIAdd(u32_type, load_base, load_slot), 16)),
        spv::MemoryAccessMask::Aligned, 16u);
    module_.OpBranch(load_merge);
    module_.AddLabel(load_merge);
    // z carries the validity flag the fragment stage tests; x/y are the previous position.
    Sirit::Id previous = module_.OpPhi(vec4, position, store_merge, loaded, load_label);
    const Sirit::Id valid =
        module_.OpSelect(f32_type, do_load, ConstF32(1.0f), ConstF32(0.0f));
    previous = module_.OpCompositeInsert(vec4, valid, previous, 2u);
    module_.OpStore(VertexOutput(::Shader::MotionVectors::CurrentLocation), position);
    module_.OpStore(VertexOutput(::Shader::MotionVectors::PreviousLocation), previous);
    return true;
}

} // namespace GcnV2::Spirv
