// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// LDS accesses, barriers and subgroup operations.
#include "shader/backend/spirv/emit_spirv_instructions.h"
#include "shader/backend/spirv/spirv_emit_context.h"

namespace Shader::Backend::SPIRV {

namespace {

void MemoryBarrier(EmitContext& c, spv::Scope where) {
    const auto flags{spv::MemorySemanticsMask::ImageMemory |
                     spv::MemorySemanticsMask::AtomicCounterMemory |
                     spv::MemorySemanticsMask::WorkgroupMemory |
                     spv::MemorySemanticsMask::UniformMemory |
                     spv::MemorySemanticsMask::AcquireRelease};
    c.OpMemoryBarrier(c.ConstU32(static_cast<u32>(where)),
                      c.ConstU32(static_cast<u32>(flags)));
}

Id SubgroupScope(EmitContext& c) {
    return c.ConstU32(static_cast<u32>(spv::Scope::Subgroup));
}

/// The pointer to the LDS element an access of 2^shift bytes at byte `offset` reads.
Id SharedPointer(EmitContext& c, Id offset, u32 shift, Id element_pointer, Id array) {
    const Id shift_id{c.ConstU32(shift)};
    const Id index{c.OpShiftRightLogical(c.U32[1], offset, shift_id)};
    return c.EmitSharedMemoryAccess(element_pointer, array, index);
}

/// A 64-bit lane mask as the uvec4 ballot form.
Id BallotVector(EmitContext& c, Id mask) {
    return c.OpCompositeConstruct(c.U32[4], c.OpBitcast(c.U32[2], mask), c.u32_zero_value,
                                  c.u32_zero_value);
}

} // namespace

/// s_barrier: workgroup execution barrier; tessellation control shaders (one invocation per
/// output control point) synchronize without memory semantics.
void EmitBarrier(EmitContext& c) {
    constexpr auto execution{spv::Scope::Workgroup};
    const bool tcs = c.sw_stage == Shader::SwStage::TessellationControl;
    const spv::Scope memory = tcs ? spv::Scope::Invocation : spv::Scope::Workgroup;
    const auto memory_semantics =
        tcs ? spv::MemorySemanticsMask::MaskNone
            : spv::MemorySemanticsMask::AcquireRelease | spv::MemorySemanticsMask::WorkgroupMemory;
    c.OpControlBarrier(c.ConstU32(static_cast<u32>(execution)),
                       c.ConstU32(static_cast<u32>(memory)),
                       c.ConstU32(static_cast<u32>(memory_semantics)));
}

void EmitWorkgroupMemoryBarrier(EmitContext& c) {
    MemoryBarrier(c, spv::Scope::Workgroup);
}

void EmitDeviceMemoryBarrier(EmitContext& c) {
    MemoryBarrier(c, spv::Scope::Device);
}

/// Orders LDS accesses of the invocations inside one host subgroup without syncing the whole
/// workgroup: a GCN wave's invocations share LDS in lockstep, separate waves do not.
void EmitSubgroupBarrier(EmitContext& c) {
    const auto flags{spv::MemorySemanticsMask::AcquireRelease |
                     spv::MemorySemanticsMask::WorkgroupMemory};
    c.OpMemoryBarrier(c.ConstU32(static_cast<u32>(spv::Scope::Subgroup)),
                      c.ConstU32(static_cast<u32>(flags)));
}

Id EmitLoadSharedU16(EmitContext& c, Id offset) {
    return c.OpLoad(c.U16, SharedPointer(c, offset, 1, c.shared_u16, c.shared_memory_u16));
}

Id EmitLoadSharedU32(EmitContext& c, Id offset) {
    return c.OpLoad(c.U32[1], SharedPointer(c, offset, 2, c.shared_u32, c.shared_memory_u32));
}

Id EmitLoadSharedU64(EmitContext& c, Id offset) {
    return c.OpLoad(c.U64, SharedPointer(c, offset, 3, c.shared_u64, c.shared_memory_u64));
}

void EmitWriteSharedU16(EmitContext& c, Id offset, Id value) {
    c.OpStore(SharedPointer(c, offset, 1, c.shared_u16, c.shared_memory_u16), value);
}

void EmitWriteSharedU32(EmitContext& c, Id offset, Id value) {
    c.OpStore(SharedPointer(c, offset, 2, c.shared_u32, c.shared_memory_u32), value);
}

void EmitWriteSharedU64(EmitContext& c, Id offset, Id value) {
    c.OpStore(SharedPointer(c, offset, 3, c.shared_u64, c.shared_memory_u64), value);
}

Id EmitWarpId(EmitContext& c) {
    UNREACHABLE();
}

Id EmitLaneId(EmitContext& c) {
    return c.OpLoad(c.U32[1], c.subgroup_local_invocation_id);
}

Id EmitQuadBroadcast(EmitContext& c, Id value, Id index) {
    return c.OpGroupNonUniformQuadBroadcast(c.U32[1], SubgroupScope(c), value, index);
}

Id EmitReadFirstLane(EmitContext& c, Id value) {
    return c.OpGroupNonUniformBroadcastFirst(c.U32[1], SubgroupScope(c), value);
}

Id EmitShuffle(EmitContext& c, Id value, Id index) {
    return c.OpGroupNonUniformShuffle(c.U32[1], SubgroupScope(c), value, index);
}

Id EmitShuffleXor(EmitContext& c, Id value, Id mask) {
    return c.OpGroupNonUniformShuffleXor(c.U32[1], SubgroupScope(c), value, mask);
}

Id EmitReadLane(EmitContext& c, Id value, Id lane) {
    return c.OpGroupNonUniformBroadcast(c.U32[1], SubgroupScope(c), value, lane);
}

/// (Lane writes are resolved by the read lane elimination; any left are dead.)
Id EmitWriteLane(EmitContext& c, Id, Id, u32) {
    // The zero comes from the context, not the dead write.
    return c.u32_zero_value;
}

Id EmitBallot(EmitContext& c, Id bit) {
    const Id ballot{c.OpGroupNonUniformBallot(c.U32[4], SubgroupScope(c), bit)};
    return c.OpBitcast(c.U64, c.OpVectorShuffle(c.U32[2], ballot, ballot, 0, 1));
}

Id EmitBallotFindLsb(EmitContext& c, Id mask) {
    return c.OpGroupNonUniformBallotFindLSB(c.U32[1], SubgroupScope(c), BallotVector(c, mask));
}

Id EmitInverseBallot(EmitContext& c, Id mask) {
    return c.OpGroupNonUniformInverseBallot(c.U1[1], SubgroupScope(c), BallotVector(c, mask));
}

Id EmitGroupAny(EmitContext& c, Id bit) {
    return c.OpGroupNonUniformAny(c.U1[1], SubgroupScope(c), bit);
}

} // namespace Shader::Backend::SPIRV
