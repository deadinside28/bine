// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Fills the shader's Info from its instructions: attributes and user data it reads or writes,
// the shared memory types, and the device features it needs (fp16/fp64, subgroup operations,
// image and buffer atomics, gathers, queries, discard, DMA).
#include "common/logging/log.h"
#include "core/emulator_settings.h"
#include "shader/ir/passes/ir_passes.h"
#include "shader/ir/program.h"
#include "shader/profile.h"
#include "shader/resource.h"

namespace Shader::Optimization {

namespace {

using IR::Opcode;

void VisitPatch(Info& bine_info, const IR::Inst& bine_inst, bool bine_store) {
    const IR::Patch bine_patch = bine_inst.Arg(0).Patch();
    if (bine_store && bine_patch <= IR::Patch::TessellationLodBottom) {
        bine_info.stores_tess_level_outer = true;
    } else if (bine_store && bine_patch <= IR::Patch::TessellationLodInteriorV) {
        bine_info.stores_tess_level_inner = true;
    } else {
        bine_info.uses_patches |= 1U << IR::GenericPatchIndex(bine_patch);
    }
}

void VisitReadConst(Info& bine_info, const IR::Inst& bine_inst) {
    if (!bine_info.has_readconst) {
        bine_info.buffers.push_back({
            .used_types = IR::Type::U32,
            .buffer_type = BufferType::Flatbuf,
        });
        bine_info.has_readconst = true;
    }
    // Flags 0: the address is not a known constant buffer, read through DMA.
    if (bine_inst.Flags<u32>() == 0) {
        bine_info.readconst_types |= Info::ReadConstType::Immediate;
        bine_info.readconst_types |= Info::ReadConstType::Dynamic;
        bine_info.uses_dma = true;
    }
}

void Visit(Info& bine_info, const IR::Inst& bine_inst) {
    switch (bine_inst.GetOpcode()) {
    case Opcode::GetAttribute:
    case Opcode::GetAttributeU1:
    case Opcode::GetAttributeU32:
        bine_info.loads.Set(bine_inst.Arg(0).Attribute(), bine_inst.Arg(1).U32());
        break;
    case Opcode::SetAttribute:
        bine_info.stores.Set(bine_inst.Arg(0).Attribute(), bine_inst.Arg(2).U32());
        break;
    case Opcode::GetUserData:
        bine_info.ud_mask.Set(bine_inst.Arg(0).ScalarReg());
        break;
    case Opcode::SetPatch:
        VisitPatch(bine_info, bine_inst, true);
        break;
    case Opcode::GetPatch:
        VisitPatch(bine_info, bine_inst, false);
        break;

    case Opcode::WriteSharedU16:
    case Opcode::LoadSharedU16:
        bine_info.shared_types |= IR::Type::U16;
        break;
    case Opcode::SharedAtomicXor32:
    case Opcode::SharedAtomicAnd32:
    [[fallthrough]];
    case Opcode::SharedAtomicDec32:
    case Opcode::LoadSharedU32:
    [[fallthrough]];
    case Opcode::WriteSharedU32:
    case Opcode::SharedAtomicIAdd32:
    [[fallthrough]];
    case Opcode::SharedAtomicISub32:
    case Opcode::SharedAtomicSMin32:
    [[fallthrough]];
    case Opcode::SharedAtomicUMin32:
    case Opcode::SharedAtomicSMax32:
    [[fallthrough]];
    case Opcode::SharedAtomicUMax32:
    case Opcode::SharedAtomicInc32:
    [[fallthrough]];
    case Opcode::SharedAtomicOr32:
    case Opcode::SharedAtomicCmpSwap32:
    [[fallthrough]];
        bine_info.shared_types |= IR::Type::U32;
        break;
    case Opcode::SharedAtomicXor64:
    case Opcode::SharedAtomicAnd64:
    [[fallthrough]];
    case Opcode::SharedAtomicDec64:
    case Opcode::SharedAtomicIAdd64:
    [[fallthrough]];
    case Opcode::SharedAtomicISub64:
    case Opcode::SharedAtomicSMin64:
    [[fallthrough]];
    case Opcode::SharedAtomicUMin64:
    case Opcode::SharedAtomicSMax64:
    [[fallthrough]];
    case Opcode::SharedAtomicUMax64:
    case Opcode::SharedAtomicInc64:
    [[fallthrough]];
    case Opcode::SharedAtomicOr64:
    case Opcode::SharedAtomicCmpSwap64:
    [[fallthrough]];
        bine_info.uses_shared_int64_atomics = true;
        bine_info.shared_types |= IR::Type::U64;
        break;
    case Opcode::LoadSharedU64:
    case Opcode::WriteSharedU64:
        bine_info.shared_types |= IR::Type::U64;
        break;

    case Opcode::ConvertF16F32:
    case Opcode::ConvertF32F16:
    case Opcode::BitCastU16F16:
    case Opcode::BitCastF16U16:
        bine_info.uses_fp16 = true;
        break;
    case Opcode::PackDouble2x32:
    case Opcode::UnpackDouble2x32:
        bine_info.uses_fp64 = true;
        break;
    case Opcode::PackUfloat10_11_11:
        bine_info.uses_pack_10_11_11 = true;
        break;
    case Opcode::UnpackUfloat10_11_11:
        bine_info.uses_unpack_10_11_11 = true;
        break;
    case Opcode::BitwiseXor32:
        bine_info.has_bitwise_xor = true;
        break;

    case Opcode::QuadBroadcast:
        bine_info.uses_group_quad = true;
        break;
    case Opcode::Shuffle:
    case Opcode::ShuffleXor:
        bine_info.uses_group_shuffle = true;
        break;
    case Opcode::ReadLane:
    case Opcode::ReadFirstLane:
    case Opcode::WriteLane:
        bine_info.uses_group_ballot = true;
        break;
    case Opcode::DataAppend:
    case Opcode::DataConsume:
    case Opcode::Ballot:
    case Opcode::InverseBallot:
    case Opcode::BallotFindLsb:
        bine_info.uses_group_ballot = true;
        bine_info.uses_lane_id = true;
        break;
    case Opcode::LaneId:
        bine_info.uses_lane_id = true;
        break;
    case Opcode::Memtime:
        bine_info.uses_shader_clock = true;
        break;
    case Opcode::Discard:
    case Opcode::DiscardCond:
        bine_info.has_discard = true;
        break;

    case Opcode::ImageWrite:
        bine_info.has_storage_images = true;
        break;
    case Opcode::ImageGather:
    case Opcode::ImageGatherDref:
        bine_info.has_image_gather = true;
        break;
    case Opcode::ImageQueryDimensions:
    case Opcode::ImageQueryLod:
        bine_info.has_image_query = true;
        break;
    case Opcode::ImageAtomicFMax32:
    case Opcode::ImageAtomicFMin32:
        bine_info.uses_image_atomic_float_min_max = true;
        break;
    case Opcode::BufferAtomicFMax32:
    case Opcode::BufferAtomicFMin32:
        bine_info.uses_buffer_atomic_float_min_max = true;
        break;
    case Opcode::BufferAtomicIAdd64:
    case Opcode::BufferAtomicSMax64:
    case Opcode::BufferAtomicSMin64:
    case Opcode::BufferAtomicUMax64:
    case Opcode::BufferAtomicUMin64:
        bine_info.uses_buffer_int64_atomics = true;
        break;
    case Opcode::ReadConst:
        VisitReadConst(bine_info, bine_inst);
        break;
    default:
        break;
    }
}

} // namespace

void CollectShaderInfoPass(IR::Program& bine_program, const Profile& bine_profile) {
    Info& bine_info = bine_program.info;
    for (IR::Block* const bine_block : bine_program.post_order_blocks) {
        for (const IR::Inst& bine_inst : bine_block->Instructions()) {
            Visit(bine_info, bine_inst);
        }
    }

    if (!EmulatorSettings.IsDirectMemoryAccessEnabled()) {
        bine_info.uses_dma = false;
        bine_info.readconst_types = Info::ReadConstType::None;
    }
    if (bine_info.uses_dma) {
        bine_info.buffers.push_back({
            .used_types = IR::Type::U64,
            .buffer_type = BufferType::BdaPagetable,
            .is_written = true,
        });
        bine_info.buffers.push_back({
            .used_types = IR::Type::U32,
            .buffer_type = BufferType::FaultBuffer,
            .is_written = true,
        });
        LOG_WARNING(Render, "Enabling DMA for shader {:#x}", bine_info.pgm_hash);
    }

    // bbport BB_LAYER_MEMORY: buffers over nearly all memory read the page table. Every shader with
    // guest buffers gets it (a later permutation may have a paged buffer where the first one had
    // none, and the program's resource list comes from the first).
    if (bine_profile.paged_buffers) {
        bool bine_guestBuffers = false;
        for (const auto& bine_buffer : bine_info.buffers) {
            if (bine_buffer.buffer_type == BufferType::Guest) {
                bine_guestBuffers = true;
                // Any guest buffer may be paged in a later permutation (size, or lazy guest
                // memory: a range across imports): the module's physical addressing for all of
                // them. Taken from the first permutation only, a later paged one lacked it.
                bine_info.uses_paged_buffers = true;
            }
        }
        if (bine_guestBuffers && !bine_info.uses_dma) {
            bine_info.buffers.push_back({
                .used_types = IR::Type::U64,
                .buffer_type = BufferType::BdaPagetable,
            });
        }
    }
}

} // namespace Shader::Optimization
