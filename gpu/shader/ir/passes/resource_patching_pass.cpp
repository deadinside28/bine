// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Turns the discovered resource vx_uses into bindings: each distinct sharp (with its post
// operation) becomes a vsharp, img or ssharp resource of the shader, and the instructions
// take the list_index index instead of the sharp. Then their operands are rewritten for the host:
// vsharp addresses computed from index/offsets/stride/swizzling (in elements of the access), img
// coordinates taken from the GCN address registers (offsets, lod_bias, compare value, derivatives,
// LOD, cube face fix-up, (un)normalization), and the formats' number conversions applied. GDS
// accesses (append/consume counters, GDS atomics) go to a GDS storage vsharp.
#include <bit>
#include <limits>
#include <utility>

#include "common/assert.h"
#include "common/logging/log.h"
#include "gcn/sharps.h"
#include "shader/ir/basic_block.h"
#include "shader/ir/ir_emitter.h"
#include "shader/ir/operand_helper.h"
#include "shader/ir/passes/ir_passes.h"
#include "shader/ir/passes/resource_pass.h"
#include "shader/ir/program.h"
#include "shader/ir/reinterpret.h"
#include "shader/info.h"
#include "shader/profile.h"

namespace Shader::Optimization {

namespace {

using IR::Opcode;
using ::Gcn::DataFormat;
using ::Gcn::ImageType;

IR::Type BufferDataType(const IR::Inst& access, const Profile& profile) {
    switch (access.GetOpcode()) {
    case Opcode::StoreBufferU8:
    case Opcode::LoadBufferU8:
        return IR::Type::U8;
    case Opcode::StoreBufferU16:
    case Opcode::LoadBufferU16:
        return IR::Type::U16;
    case Opcode::StoreBufferU64:
    case Opcode::LoadBufferU64:
    case Opcode::BufferAtomicSMin64:
    case Opcode::BufferAtomicSMax64:
    case Opcode::BufferAtomicUMin64:
    case Opcode::BufferAtomicUMax64:
    case Opcode::BufferAtomicIAdd64:
        return IR::Type::U64;
    case Opcode::BufferAtomicFMin32:
    case Opcode::BufferAtomicFMax32:
        return profile.supports_buffer_fp32_atomic_min_max ? IR::Type::F32 : IR::Type::U32;
    case Opcode::StoreBufferFormatF32:
    case Opcode::LoadBufferFormatF32:
        // Lowered later to any of these.
        return IR::Type::U8 | IR::Type::U16 | IR::Type::F32 | IR::Type::U32;
    default:
        return IR::Type::U32;
    }
}

/// log2 of the access's element size: vsharp addresses are in elements.
u32 BufferAddressShift(const IR::Inst& access, DataFormat data_format) {
    switch (access.GetOpcode()) {
    case Opcode::StoreBufferFormatF32:
    case Opcode::LoadBufferFormatF32:
        switch (data_format) {
        case DataFormat::Format32_32_32_32:
        case DataFormat::Format32_32_32:
        case DataFormat::Format32_32:
        case DataFormat::Format32:
        case DataFormat::Format16_16_16_16:
        case DataFormat::Format2_10_10_10:
        case DataFormat::Format10_11_11:
        case DataFormat::Format16_16:
        case DataFormat::Format8_8_8_8:
            return 2;
        case DataFormat::Format16:
        case DataFormat::Format8_8:
            return 1;
        default:
            return 0;
        }
    case Opcode::StoreBufferU8:
    case Opcode::LoadBufferU8:
    case Opcode::ReadConstBuffer: // (already in dwords)
        return 0;
    case Opcode::StoreBufferU16:
    case Opcode::LoadBufferU16:
        return 1;
    case Opcode::StoreBufferU64:
    case Opcode::LoadBufferU64:
    case Opcode::BufferAtomicSMin64:
    case Opcode::BufferAtomicSMax64:
    case Opcode::BufferAtomicUMin64:
    case Opcode::BufferAtomicUMax64:
    case Opcode::BufferAtomicIAdd64:
        return 3;
    default:
        return 2;
    }
}

/// The shader's resource lists; equal descriptions share an entry (usage tex_flags merged).
class Descriptors {
public:
    explicit Descriptors(Info& info)
        : buffers{info.buffers}, images{info.images}, samplers{info.samplers},
          fmasks{info.fmasks} {}

    u32 Add(const BufferResource& desc) {
        const u32 index = Find(buffers, desc, [&desc](const BufferResource& other) {
            return other.post_op == desc.post_op &&
                   other.post_op_dw1_mask == desc.post_op_dw1_mask &&
                   other.buffer_type == desc.buffer_type &&
                   other.sharp_fetch == desc.sharp_fetch;
        });
        BufferResource& vsharp = buffers[index];
        vsharp.is_formatted |= desc.is_formatted;
        vsharp.is_written |= desc.is_written;
        vsharp.used_types |= desc.used_types;
        return index;
    }

    u32 Add(const ImageResource& desc) {
        const u32 index = Find(images, desc, [&desc](const ImageResource& other) {
            return other.post_op == desc.post_op &&
                   other.constant_mip_index == desc.constant_mip_index &&
                   other.mip_fallback_mode == desc.mip_fallback_mode &&
                   other.is_array == desc.is_array && other.sharp_fetch == desc.sharp_fetch;
        });
        ImageResource& img = images[index];
        img.needs_native |= desc.needs_native;
        img.is_written |= desc.is_written;
        img.is_atomic |= desc.is_atomic;
        return index;
    }

    u32 Add(const SamplerResource& desc) {
        return Find(samplers, desc, [&desc](const SamplerResource& other) {
            return other.is_depth == desc.is_depth &&
                   other.post_op_tsharp_dw3_off == desc.post_op_tsharp_dw3_off &&
                   other.post_op == desc.post_op && other.sharp_fetch == desc.sharp_fetch;
        });
    }

    u32 Add(const FMaskResource& desc) {
        return Find(fmasks, desc,
                    [&desc](const FMaskResource& other) { return other.sharp_idx == desc.sharp_idx; });
    }

private:
    template <typename List, typename Desc, typename Equal>
    static u32 Find(List& list, const Desc& desc, Equal&& equal) {
        for (u32 i = 0; i < list.size(); ++i) {
            if (equal(list[i])) {
                return i;
            }
        }
        list.push_back(desc);
        return static_cast<u32>(list.size()) - 1u;
    }

    BufferResourceList& buffers;
    ImageResourceList& images;
    SamplerResourceList& samplers;
    FMaskResourceList& fmasks;
};

/// Where a sharp dword is extract_field from: a user data register, or its flat vsharp slot.
SharpLocation LocationOf(const IR::Inst* source) {
    SharpLocation location;
    switch (source->GetOpcode()) {
    case Opcode::GetUserData:
        return static_cast<SharpLocation>(source->Arg(0).ScalarReg());
    case Opcode::ReadConstBuffer:
        location = source->Flags<IR::BufferInstInfo>().flatbuf_off_dw;
        break;
    default:
        location = source->Flags<SharpLocation>();
        break;
    }
    if (location == 0) {
        LOG_WARNING(Render_Recompiler, "Sharp source was not flattened");
        return UNKNOWN_LOCATION;
    }
    return location;
}

template <typename T>
SharpFetch<T> FetchOf(const SharpReference& sharp) {
    SharpFetch<T> fetch{};
    for (u32 i = 0; i < sharp.num_dwords; ++i) {
        const IR::Value& dword = sharp.dwords[i];
        if (!dword.IsImmediate()) {
            fetch.offsets[i] = LocationOf(dword.Inst());
            fetch.load_mask |= static_cast<u8>(u32{1} << i);
            continue;
        }
        fetch.immediates[i] = dword.U32();
    }
    return fetch;
}

void BindBuffer(const ResourceDiscovery& resource, Descriptors& lists,
                const Profile& profile) {
    IR::Inst& access = *resource.user;
    const SharpReference& vsharp = resource.sharps[0];
    const Opcode opcode = access.GetOpcode();
    const bool formatted = opcode == Opcode::StoreBufferFormatF32 || opcode == Opcode::LoadBufferFormatF32;
    const u32 list_index = lists.Add(BufferResource{
        .sharp_fetch = FetchOf<::Gcn::Buffer>(vsharp),
        .used_types = BufferDataType(access, profile),
        .buffer_type = BufferType::Guest,
        .is_written = IsBufferStore(access),
        .is_formatted = formatted,
        .post_op = vsharp.post_op,
        .post_op_dw1_mask = vsharp.post_op_data.dw1_mask,
    });
    IR::IREmitter emit{*access.GetParent(), IR::Block::InstructionList::s_iterator_to(access)};
    access.SetArg(0, emit.Imm32(list_index));
}

/// Sampling with normalized coordinates and no offsets works on a host view of any format;
/// the rest needs the native format.
bool IsNormalizedSample(const IR::Inst& access, IR::TextureInstInfo tex_flags) {
    switch (access.GetOpcode()) {
    case Opcode::ImageGradient:
    case Opcode::ImageGatherDref:
    case Opcode::ImageGather:
    case Opcode::ImageQueryLod:
    case Opcode::ImageSampleDrefExplicitLod:
    case Opcode::ImageSampleDrefImplicitLod:
    case Opcode::ImageSampleExplicitLod:
    case Opcode::ImageSampleImplicitLod:
    case Opcode::ImageSampleRaw:
        return !(tex_flags.has_offset || tex_flags.is_unnormalized);
    default:
        return false;
    }
}

/// The LOD operand of an image_load/store_mip in its address vector.
IR::Value MipOperand(const IR::Inst& access, ImageType view) {
    const IR::Inst* const address_body = access.Arg(1).Inst();
    switch (view) {
    case ImageType::Color3D:      // x, y, z, [lod]
    case ImageType::Color2DArray: // x, y, slice, [lod]
        return address_body->Arg(3);
    case ImageType::Color2D:      // x, y, [lod]
    case ImageType::Color1DArray: // x, slice, [lod]
        return address_body->Arg(2);
    case ImageType::Color1D: // x, [lod]
        return address_body->Arg(1);
    default:
        UNREACHABLE_MSG("Invalid img type {}", view);
    }
}

/// FMask reads are answered with constants: the identity sample_index mapping, one level, the sharp's
/// size (tracked for specialization).
void ReplaceFmaskAccess(IR::Inst& access, const ::Gcn::Image& img, const SharpReference& tsharp,
                        Descriptors& lists) {
    IR::IREmitter emit{*access.GetParent(), IR::Block::InstructionList::s_iterator_to(access)};
    switch (access.GetOpcode()) {
    case Opcode::ImageQueryDimensions:
        access.ReplaceUsesWith(emit.CompositeConstruct(emit.Imm32(static_cast<u32>(img.width)),
                                                   emit.Imm32(static_cast<u32>(img.height)),
                                                   emit.Imm32(1u), emit.Imm32(1u)));
        lists.Add(FMaskResource{.sharp_idx = LocationOf(tsharp.dwords[0].Inst())});
        break;
    case Opcode::ImageQueryLod:
        access.ReplaceUsesWith(emit.Imm32(1u));
        break;
    case Opcode::ImageSampleRaw:
    case Opcode::ImageRead: {
        const IR::F32 low = emit.BitCast<IR::F32>(emit.Imm32(0x76543210u));
        const IR::F32 high = emit.BitCast<IR::F32>(emit.Imm32(0xfedcba98u));
        access.ReplaceUsesWith(emit.CompositeConstruct(low, high));
        break;
    }
    default:
        UNREACHABLE_MSG("Can't patch fmask instruction {}", access.GetOpcode());
    }
}

void BindImage(const ResourceDiscovery& resource, const Info& info, Descriptors& lists,
               const Profile& profile) {
    IR::Inst& access = *resource.user;
    const SharpReference& tsharp = resource.sharps[0];
    const auto tex_flags = access.Flags<IR::TextureInstInfo>();
    const bool atomic = IsImageAtomicInstruction(access);
    const bool written = atomic || access.GetOpcode() == Opcode::ImageWrite;
    ImageResource desc{
        .sharp_fetch = FetchOf<::Gcn::Image>(tsharp),
        .is_depth = bool(tex_flags.is_depth),
        .is_atomic = atomic,
        .is_array = bool(tex_flags.is_array),
        .is_written = written,
        .is_r128 = bool(tex_flags.is_r128),
        .needs_native = !IsNormalizedSample(access, tex_flags),
        .post_op = tsharp.post_op,
    };
    const auto img = desc.GetSharp(info);
    ASSERT(img.GetType() != ImageType::Invalid);

    // Storage access to one mip_level level without host support: a constant level binds that level
    // alone, a dynamic one binds the levels as an array. (Reads with a LOD are fetches.)
    if (written && !profile.supports_image_load_store_lod && tex_flags.has_lod) {
        const IR::Value mip_level = MipOperand(access, img.GetViewType(desc.is_array));
        if (mip_level.IsImmediate()) {
            desc.constant_mip_index = mip_level.U32();
            desc.mip_fallback_mode = MipStorageFallbackMode::ConstantIndex;
        } else {
            desc.mip_fallback_mode = MipStorageFallbackMode::DynamicIndex;
        }
    }
    if (::Gcn::IsFmask(img.GetDataFmt())) {
        ASSERT_MSG(!written, "FMask storage instructions are not supported");
        ReplaceFmaskAccess(access, img, tsharp, lists);
        return;
    }

    const u32 image_index = lists.Add(desc);
    IR::IREmitter emit{*access.GetParent(), IR::Block::InstructionList::s_iterator_to(access)};
    if (access.GetOpcode() != Opcode::ImageSampleRaw) {
        access.SetArg(0, emit.Imm32(image_index));
        return;
    }
    const SharpReference& ssharp = resource.sharps[1];
    const IR::Value& lod_source = ssharp.post_op_data.lod_prod;
    const u32 sampler_index = lists.Add(SamplerResource{
        .sharp_fetch = FetchOf<::Gcn::Sampler>(ssharp),
        .post_op = ssharp.post_op,
        .post_op_tsharp_dw3_off =
            lod_source.IsEmpty() ? UNKNOWN_LOCATION : LocationOf(lod_source.Inst()),
        .is_depth = bool(tex_flags.is_depth), // the compare opcodes
    });
    access.SetArg(0, emit.Imm32(image_index | sampler_index << 16));
}

/// The operand of `value` = v_mbcnt_(lo|hi)(exec_mask half, operand), where the exec_mask half comes from
/// Ballot(exec_mask) (any ballot for the high half); empty otherwise.
IR::Value MbcntOperand(const IR::Value& value, bool is_hi, const IR::U1& exec_mask) {
    if (value.IsImmediate()) {
        return {};
    }
    const IR::Inst* const mbcnt = value.Inst();
    if (mbcnt->GetOpcode() != Opcode::MaskedBitCount32 || mbcnt->Arg(0).IsImmediate() ||
        mbcnt->Arg(2).U1() != is_hi) {
        return {};
    }
    const IR::Inst* const half = mbcnt->Arg(0).Inst();
    if (half->GetOpcode() != Opcode::CompositeExtractU32x2 || half->Arg(0).IsImmediate() ||
        half->Arg(1).U32() != is_hi) {
        return {};
    }
    const IR::Inst* const unpack = half->Arg(0).Inst();
    if (unpack->GetOpcode() != Opcode::UnpackUint2x32 || unpack->Arg(0).IsImmediate()) {
        return {};
    }
    const IR::Inst* const ballot = unpack->Arg(0).Inst();
    if (ballot->GetOpcode() != Opcode::Ballot) {
        return {};
    }
    if (!is_hi && ballot->Arg(0) != exec_mask) {
        return {};
    }
    return mbcnt->Arg(1);
}

template <typename Pred>
IR::Use UniqueUser(const IR::Inst* access, Pred&& pred) {
    IR::Use picked{};
    for (const IR::Use& vx_use : access->Uses()) {
        if (!pred(vx_use.user)) {
            continue;
        }
        ASSERT(!picked.user);
        picked = vx_use;
    }
    ASSERT(picked.user);
    return picked;
}

bool IsAddOrSub(const IR::Inst* access) {
    return access->GetOpcode() == Opcode::ISub32 || access->GetOpcode() == Opcode::IAdd32;
}

/// ds_append/ds_consume are per wave on GCN, with the lane's index added by v_mbcnt; on the host
/// the counter atomic runs per invocation, so the lane offset goes away. Patterns:
///   ds_append vX; v_mbcnt_hi vY, exec_hi, vX; v_mbcnt_lo idx, exec_lo, vY
///   v_mbcnt_hi vY, exec_hi, 0; v_mbcnt_lo vZ, exec_lo, vY; ds_append vX; v_add idx, vX, vZ
///   ds_consume vX; (mbcnt vZ as above); v_sub vK, vX, vZ; v_add idx, -1, vK (or v_subrev 1)
///   ds_consume vX; (mbcnt vZ as above); v_add vK, -1, vX; v_sub idx, vK, vZ
void RemoveAppendLaneOffset(IR::Inst& vx) {
    const IR::U1 exec_mask{vx.Arg(1)};
    const auto vx_uses = vx.Uses();
    for (const IR::Use& vx_use : vx_uses) {
        IR::Inst* const user = vx_use.user;
        const u32 use_operand = vx_use.operand;
        if (user->GetOpcode() == Opcode::MaskedBitCount32) {
            ASSERT(vx.GetOpcode() == Opcode::DataAppend);
            IR::Inst* const vy = user;
            const IR::Value hi_check = MbcntOperand(IR::Value{vy}, true, exec_mask);
            ASSERT(!hi_check.IsEmpty() && hi_check == IR::Value{&vx});
            const IR::Use lane_idx_use = UniqueUser(vy, [](const IR::Inst* access) {
                return access->GetOpcode() == Opcode::MaskedBitCount32;
            });
            IR::Inst* const lane_idx = lane_idx_use.user;
            const IR::Value lo_check = MbcntOperand(IR::Value{lane_idx}, false, exec_mask);
            ASSERT(!lo_check.IsEmpty() && lo_check == IR::Value{vy});
            lane_idx->ReplaceUsesWithAndRemove(IR::Value{&vx});
            continue;
        }
        if (!IsAddOrSub(user)) {
            continue;
        }
        const IR::Value other = user->Arg(1 - use_operand);
        if (other.IsImmediate()) {
            const u32 value = other.U32();
            ASSERT_MSG(value == 1u || (value == std::numeric_limits<u32>::max() &&
                                       vx.GetOpcode() == Opcode::DataConsume),
                       "Unexpected constant offset {} to DataConsume result", value);
            (void)UniqueUser(user, IsAddOrSub);
        }
        const IR::Value addend = user->Arg(1 - use_operand);
        const IR::Value vy = MbcntOperand(addend, false, exec_mask);
        ASSERT(!vy.IsEmpty() && !vy.IsImmediate());
        const IR::Value hi_zero = MbcntOperand(vy, true, exec_mask);
        ASSERT(!hi_zero.IsEmpty() && hi_zero.IsImmediate() && hi_zero.U32() == 0u);
        addend.Inst()->ReplaceUsesWithAndRemove(IR::Value{u32{0u}});
    }
}

void LowerGdsAccess(IR::Inst& access, Info& info, Descriptors& lists) {
    const u32 list_index = lists.Add(BufferResource{
        .sharp_fetch = {},
        .used_types = IR::Type::U32,
        .buffer_type = BufferType::GdsBuffer,
        .is_written = true,
        .is_formatted = false,
    });
    IR::IREmitter emit{*access.GetParent(), IR::Block::InstructionList::s_iterator_to(access)};
    if (access.GetOpcode() == Opcode::DataConsume || access.GetOpcode() == Opcode::DataAppend) {
        RemoveAppendLaneOffset(access);
        const IR::Value counter =
            access.GetOpcode() == Opcode::DataConsume
                ? emit.BufferAtomicISub(emit.Imm32(list_index), access.Arg(0), emit.Imm32(1u), {})
                : emit.BufferAtomicIAdd(emit.Imm32(list_index), access.Arg(0), emit.Imm32(1u), {});
        access.ReplaceUsesWithAndRemove(counter);
        return;
    }

    // LDS operations flagged GDS: storage vsharp accesses at the byte offset in elements.
    BufferResource& vsharp = info.buffers[list_index];
    const IR::U32 byte_offset{access.Arg(0)};
    const IR::U32 words = emit.ShiftRightLogical(byte_offset, emit.Imm32(1u));
    const IR::U32 dwords = emit.ShiftRightLogical(byte_offset, emit.Imm32(2u));
    const IR::U32 qwords = emit.ShiftRightLogical(byte_offset, emit.Imm32(3u));
    const IR::U32 resource_handle = emit.Imm32(list_index);
    switch (const Opcode opcode = access.GetOpcode()) {
    case Opcode::SharedAtomicCmpSwap32:
        access.ReplaceUsesWith(emit.BufferAtomicCmpSwap(resource_handle, dwords, access.Arg(1), access.Arg(2), {}));
        break;
    case Opcode::SharedAtomicXor32:
        access.ReplaceUsesWith(emit.BufferAtomicXor(resource_handle, dwords, access.Arg(1), {}));
        break;
    case Opcode::SharedAtomicOr32:
        access.ReplaceUsesWith(emit.BufferAtomicOr(resource_handle, dwords, access.Arg(1), {}));
        break;
    case Opcode::SharedAtomicAnd32:
        access.ReplaceUsesWith(emit.BufferAtomicAnd(resource_handle, dwords, access.Arg(1), {}));
        break;
    case Opcode::SharedAtomicDec32:
        access.ReplaceUsesWith(emit.BufferAtomicDec(resource_handle, dwords, {}));
        break;
    case Opcode::SharedAtomicInc32:
        access.ReplaceUsesWith(emit.BufferAtomicInc(resource_handle, dwords, {}));
        break;
    case Opcode::SharedAtomicUMax32:
        access.ReplaceUsesWith(emit.BufferAtomicIMax(resource_handle, dwords, access.Arg(1), false, {}));
        break;
    case Opcode::SharedAtomicSMax32:
        access.ReplaceUsesWith(emit.BufferAtomicIMax(resource_handle, dwords, access.Arg(1), true, {}));
        break;
    case Opcode::SharedAtomicUMin32:
        access.ReplaceUsesWith(emit.BufferAtomicIMin(resource_handle, dwords, access.Arg(1), false, {}));
        break;
    case Opcode::SharedAtomicSMin32:
        access.ReplaceUsesWith(emit.BufferAtomicIMin(resource_handle, dwords, access.Arg(1), true, {}));
        break;
    case Opcode::SharedAtomicISub32:
        access.ReplaceUsesWith(emit.BufferAtomicISub(resource_handle, dwords, access.Arg(1), {}));
        break;
    case Opcode::SharedAtomicIAdd64:
        access.ReplaceUsesWith(emit.BufferAtomicIAdd(resource_handle, qwords, IR::U64{access.Arg(1)}, {}));
        vsharp.used_types |= IR::Type::U64;
        break;
    case Opcode::SharedAtomicIAdd32:
        access.ReplaceUsesWith(emit.BufferAtomicIAdd(resource_handle, dwords, access.Arg(1), {}));
        break;
    case Opcode::WriteSharedU64:
        emit.StoreBufferU64(resource_handle, qwords, IR::U64{access.Arg(1)}, {});
        access.Invalidate();
        vsharp.used_types |= IR::Type::U64;
        break;
    case Opcode::WriteSharedU32:
        emit.StoreBufferU32(1, resource_handle, dwords, access.Arg(1), {});
        access.Invalidate();
        break;
    case Opcode::WriteSharedU16:
        emit.StoreBufferU16(resource_handle, words, IR::U16{access.Arg(1)}, {});
        access.Invalidate();
        vsharp.used_types |= IR::Type::U16;
        break;
    case Opcode::LoadSharedU64:
        access.ReplaceUsesWith(emit.LoadBufferU64(resource_handle, qwords, {}));
        vsharp.used_types |= IR::Type::U64;
        break;
    case Opcode::LoadSharedU32:
        access.ReplaceUsesWith(emit.LoadBufferU32(1, resource_handle, dwords, {}));
        break;
    case Opcode::LoadSharedU16:
        access.ReplaceUsesWith(emit.LoadBufferU16(resource_handle, words, {}));
        vsharp.used_types |= IR::Type::U16;
        break;
    default:
        UNREACHABLE_MSG("Unexpected opcode {}", opcode);
    }
}

/// The element address of a vsharp access:
///   index = (idxen ? vgpr index : 0) + (add_tid ? lane : 0)
///   offset = inst_offset + soffset + (offen ? vgpr offset : 0)
///   address = index * stride + offset, or with swizzling
///     (index / index_stride * stride + offset / element_size * element_size) * index_stride
///     + index % index_stride * element_size + offset % element_size
/// in bytes, then shifted to elements.
IR::U32 BufferAddress(IR::IREmitter& emit, const IR::Inst& access, const Info& info,
                      const ::Gcn::Buffer& vsharp, u32 stride) {
    const auto tex_flags = access.Flags<IR::BufferInstInfo>();
    const u32 inst_offset = tex_flags.inst_offset.Value();
    const bool typed = tex_flags.inst_data_fmt != DataFormat::FormatInvalid;
    const DataFormat data_format =
        typed ? ::Gcn::RemapDataFormat(tex_flags.inst_data_fmt.Value()) : vsharp.GetDataFmt();
    const u32 shift = BufferAddressShift(access, data_format);
    const u32 mask = (u32{1} << shift) - 1u;
    const IR::U32 soffset = IR::GetBufferSOffsetArg(&access);

    // index * stride + constant, both multiples of the element size: shift the constants.
    const bool simple = tex_flags.index_enable && !tex_flags.voffset_enable && soffset.IsImmediate() &&
                        !vsharp.swizzle_enable && !vsharp.add_tid_enable && (stride & mask) == 0;
    if (simple) {
        const u32 byte_offset = soffset.U32() + inst_offset;
        if ((byte_offset & mask) == 0) {
            const IR::U32 raw_index = IR::GetBufferIndexArg(&access);
            const IR::U32 scaled_index = emit.IMul(raw_index, emit.Imm32(stride >> shift));
            return emit.IAdd(scaled_index, emit.Imm32(byte_offset >> shift));
        }
    }

    IR::U32 index = emit.Imm32(0u);
    if (tex_flags.index_enable) {
        const IR::U32 vgpr_index = IR::GetBufferIndexArg(&access);
        index = emit.IAdd(index, vgpr_index);
    }
    if (vsharp.add_tid_enable) {
        ASSERT_MSG(info.sw_stage == SwStage::Compute,
                   "Thread ID vsharp addressing is not supported outside of compute.");
        const IR::U32 lane_id{emit.LaneId()};
        index = emit.IAdd(index, lane_id);
    }
    IR::U32 offset = emit.IAdd(emit.Imm32(inst_offset), soffset);
    if (tex_flags.voffset_enable) {
        const IR::U32 voffset = IR::GetBufferVOffsetArg(&access);
        offset = emit.IAdd(offset, voffset);
    }
    const IR::U32 stride_const = emit.Imm32(stride);
    IR::U32 address;
    if (vsharp.swizzle_enable) {
        const IR::U32 index_stride = emit.Imm32(vsharp.GetIndexStride());
        const IR::U32 element_size = emit.Imm32(vsharp.GetElementSize());
        const IR::U32 index_high{emit.IDiv(index, index_stride)};
        const IR::U32 index_low{emit.IMod(index, index_stride)};
        const IR::U32 offset_high{emit.IDiv(offset, element_size)};
        const IR::U32 offset_low{emit.IMod(offset, element_size)};
        const IR::U32 high = emit.IMul(
            emit.IAdd(emit.IMul(index_high, stride_const), emit.IMul(offset_high, element_size)),
            index_stride);
        const IR::U32 low = emit.IAdd(emit.IMul(index_low, element_size), offset_low);
        address = emit.IAdd(high, low);
    } else {
        address = emit.IAdd(emit.IMul(index, stride_const), offset);
    }
    if (shift != 0) {
        address = emit.ShiftRightLogical(address, emit.Imm32(shift));
    }
    return address;
}

void PatchBufferAddress(IR::Inst& access, const Info& info) {
    // Constant vsharp reads have their dword address from the translator.
    if (access.GetOpcode() == Opcode::ReadConstBuffer) {
        return;
    }
    const auto vsharp = info.buffers[access.Arg(0).U32()].GetSharp(info);
    IR::IREmitter emit{*access.GetParent(), IR::Block::InstructionList::s_iterator_to(access)};
    access.SetArg(IR::LoadBufferArgs::Address, BufferAddress(emit, access, info, vsharp, vsharp.stride));
}

/// Cube coordinates from v_cubema/sc/tc are in [1, 2] with the face as the slice (and the cube
/// array index * 8 added): to [0, 1], and face + 6 * array index.
IR::Value CubeCoords(IR::IREmitter& emit, const ::Gcn::Image& img, const IR::Value& cube_x,
                     const IR::Value& cube_y, const IR::Value& cube_face) {
    if (!img.IsCube()) {
        return emit.CompositeConstruct(cube_x, cube_y, cube_face);
    }
    const IR::F32 fixed_x = emit.FPSub(IR::F32{cube_x}, emit.Imm32(1.0f));
    const IR::F32 fixed_y = emit.FPSub(IR::F32{cube_y}, emit.Imm32(1.0f));
    const IR::F32 scaled_face = emit.FPDiv(IR::F32{cube_face}, emit.Imm32(8.0f));
    const IR::F32 fixed_face =
        emit.FPFma(emit.FPFloor(scaled_face), emit.Imm32(-2.0f), IR::F32{cube_face});
    return emit.CompositeConstruct(fixed_x, fixed_y, fixed_face);
}

/// The GCN address registers of an image_sample, in order (8.2.4 "VGPR Usage" in the Sea
/// Islands ISA): [offsets] [lod_bias] [compare] [derivatives] coordinates [lod_operand | clamp].
class AddressRegs {
public:
    explicit AddressRegs(const IR::Inst& access)
        : bodies{access.Arg(2).Inst(), access.Arg(3).Inst(), access.Arg(4).Inst()}, last{access.Arg(5)} {}

    IR::F32 At(u32 index) const {
        if (index < 12) {
            return IR::F32{bodies[index / 4]->Arg(index % 4)};
        }
        ASSERT(index == 12);
        return last;
    }
    IR::F32 Next() {
        const u32 index = next++;
        return At(index);
    }
    /// Skips `count` registers; the first of them.
    u32 Take(u32 count) {
        const u32 first = next;
        next += count;
        return first;
    }

private:
    std::array<const IR::Inst*, 3> bodies;
    IR::F32 last;
    u32 next{};
};

void PatchImageSample(IR::Inst& access, const Info& info, const ImageResource& image_res,
                      const ::Gcn::Image& img) {
    const IR::Value resource_handle = access.Arg(0);
    const auto ssharp = info.samplers[(resource_handle.U32() >> 16) & 0xFFFF].GetSharp(info);
    IR::IREmitter emit{*access.GetParent(), IR::Block::InstructionList::s_iterator_to(access)};
    const auto tex_flags = access.Flags<IR::TextureInstInfo>();
    const ImageType view = img.GetViewType(image_res.is_array);
    AddressRegs address_regs{access};

    // Texel offsets: six-bit signed X [5:0], Y [13:8], Z [21:16].
    const IR::Value offset = [&] -> IR::Value {
        if (!tex_flags.has_offset) {
            return IR::U32{};
        }
        IR::Value packed_offset = address_regs.Next();
        if (const IR::Inst* const cast = packed_offset.TryInst()) {
            ASSERT(cast->GetOpcode() == Opcode::BitCastF32U32);
            packed_offset = cast->Arg(0);
        }
        const auto extract_field = [&](u32 bit) -> IR::U32 {
            if (packed_offset.IsImmediate()) {
                const u32 raw =
                    packed_offset.Type() == IR::Type::F32 ? std::bit_cast<u32>(packed_offset.F32()) : packed_offset.U32();
                const u16 field = (raw >> bit) & 0x3F;
                return emit.Imm32(s32(field << 26) >> 26);
            }
            return emit.BitFieldExtract(IR::U32{packed_offset}, emit.Imm32(bit), emit.Imm32(6), true);
        };
        switch (view) {
        case ImageType::Color2DArray:
        case ImageType::Color2DMsaa:
        case ImageType::Color2D:
            return emit.CompositeConstruct(extract_field(0), extract_field(8));
        case ImageType::Color1DArray:
        case ImageType::Color1D:
            return extract_field(0);
        case ImageType::Color3D:
            return emit.CompositeConstruct(extract_field(0), extract_field(8), extract_field(16));
        default:
            UNREACHABLE();
        }
    }();
    const IR::F32 lod_bias = tex_flags.has_bias ? address_regs.Next() : IR::F32{};
    const IR::F32 compare_value = tex_flags.is_depth ? address_regs.Next() : IR::F32{};
    const auto [dx_deriv, dy_deriv] = [&] -> std::pair<IR::Value, IR::Value> {
        if (!tex_flags.has_derivatives) {
            return {};
        }
        switch (view) {
        case ImageType::Color3D: { // (du/dx, dv/dx, dw/dx), (du/dy, dv/dy, dw/dy)
            const u32 r = address_regs.Take(6);
            return {emit.CompositeConstruct(address_regs.At(r), address_regs.At(r + 1), address_regs.At(r + 2)),
                    emit.CompositeConstruct(address_regs.At(r + 3), address_regs.At(r + 4), address_regs.At(r + 5))};
        }
        case ImageType::Color2DArray:
        case ImageType::Color2DMsaa:
        case ImageType::Color2D: { // (du/dx, dv/dx), (du/dy, dv/dy)
            const u32 r = address_regs.Take(4);
            return {emit.CompositeConstruct(address_regs.At(r), address_regs.At(r + 1)),
                    emit.CompositeConstruct(address_regs.At(r + 2), address_regs.At(r + 3))};
        }
        case ImageType::Color1DArray:
        case ImageType::Color1D: { // du/dx, du/dy
            const u32 r = address_regs.Take(2);
            return {address_regs.At(r), address_regs.At(r + 1)};
        }
        default:
            UNREACHABLE();
        }
    }();

    // MSAA images are extract_field by sample_value: normalized coordinates are scaled by the size. Other images
    // are sampled: unnormalized coordinates are divided by it.
    const bool is_msaa =
        view == ImageType::Color2DMsaa || view == ImageType::Color2DMsaaArray;
    const bool unnormalized = ssharp.force_unnormalized || tex_flags.is_unnormalized;
    const bool needs_size = is_msaa != unnormalized;
    const auto size =
        needs_size ? emit.ImageQueryDimension(resource_handle, emit.Imm32(0u), emit.Imm1(false), tex_flags)
                   : IR::Value{};
    const auto sample_coord = [&](u32 reg, u32 dim) -> IR::Value {
        const auto value = address_regs.At(reg);
        if (is_msaa) {
            if (unnormalized) {
                return emit.ConvertFToU(32, value);
            }
            const auto extent = emit.ConvertUToF(32, 32, IR::U32{emit.CompositeExtract(size, dim)});
            return emit.ConvertFToU(32, emit.FPMul(value, extent));
        }
        if (unnormalized) {
            const auto extent = emit.ConvertUToF(32, 32, IR::U32{emit.CompositeExtract(size, dim)});
            return emit.FPDiv(value, extent);
        }
        return value;
    };
    const IR::Value coord_vec = [&] -> IR::Value {
        switch (view) {
        case ImageType::Color2DArray: { // x, y, slice (or face, for cubes)
            const u32 r = address_regs.Take(3);
            return CubeCoords(emit, img, sample_coord(r, 0), sample_coord(r + 1, 1), address_regs.At(r + 2));
        }
        case ImageType::Color2D:
        case ImageType::Color2DMsaa:
        case ImageType::Color1DArray: {
            const u32 r = address_regs.Take(2);
            return emit.CompositeConstruct(sample_coord(r, 0), sample_coord(r + 1, 1));
        }
        case ImageType::Color1D: {
            const u32 r = address_regs.Take(1);
            return sample_coord(r, 0);
        }
        case ImageType::Color3D: { // x, y, z
            const u32 r = address_regs.Take(3);
            return emit.CompositeConstruct(sample_coord(r, 0), sample_coord(r + 1, 1), sample_coord(r + 2, 2));
        }
        default:
            UNREACHABLE();
        }
    }();

    ASSERT(!tex_flags.has_lod || !tex_flags.has_lod_clamp);
    const bool uses_lod = tex_flags.has_lod || tex_flags.force_level0;
    const IR::F32 lod_operand = tex_flags.has_lod        ? address_regs.Next()
                        : tex_flags.force_level0 ? emit.Imm32(0.0f)
                                             : IR::F32{};
    const IR::F32 lod_clamp = tex_flags.has_lod_clamp ? address_regs.Next() : IR::F32{};

    const IR::Value sample_value = [&] -> IR::Value {
        if (is_msaa) {
            return emit.ImageRead(resource_handle, coord_vec, {}, emit.Imm32(0u), tex_flags);
        }
        if (tex_flags.is_gather) {
            return tex_flags.is_depth ? emit.ImageGatherDref(resource_handle, coord_vec, offset, compare_value, tex_flags)
                                  : emit.ImageGather(resource_handle, coord_vec, offset, tex_flags);
        }
        if (tex_flags.has_derivatives) {
            return emit.ImageGradient(resource_handle, coord_vec, dx_deriv, dy_deriv, offset, lod_clamp, tex_flags);
        }
        if (tex_flags.is_depth) {
            return uses_lod
                       ? emit.ImageSampleDrefExplicitLod(resource_handle, coord_vec, compare_value, lod_operand, offset, tex_flags)
                       : emit.ImageSampleDrefImplicitLod(resource_handle, coord_vec, compare_value, lod_bias, offset, tex_flags);
        }
        return uses_lod ? emit.ImageSampleExplicitLod(resource_handle, coord_vec, lod_operand, offset, tex_flags)
                            : emit.ImageSampleImplicitLod(resource_handle, coord_vec, lod_bias, offset, tex_flags);
    }();
    IR::Value result_value = ApplyReadNumberConversionVec4(emit, sample_value, img.GetNumberConversion());
    if (ssharp.force_degamma && img.GetNumberFmt() != ::Gcn::NumberFormat::Srgb) {
        result_value = ApplyForceDegamma(emit, sample_value);
    }
    access.ReplaceUsesWith(result_value);
}

/// Image loads, stores and atomics: the coordinate vector by view type; the mip_level or sample_index
/// operand; storage formats swizzled and result_value in the shader.
void PatchImageArgs(IR::Inst& access, const Info& info) {
    if (access.GetOpcode() == Opcode::ImageQueryDimensions) {
        return;
    }
    const IR::Value resource_handle = access.Arg(0);
    const ImageResource& image_res = info.images[resource_handle.U32() & 0xFFFF];
    const auto img = image_res.GetSharp(info);
    if (access.GetOpcode() == Opcode::ImageSampleRaw) {
        PatchImageSample(access, info, image_res, img);
        return;
    }
    IR::IREmitter emit{*access.GetParent(), IR::Block::InstructionList::s_iterator_to(access)};
    auto tex_flags = access.Flags<IR::TextureInstInfo>();
    const ImageType view = img.GetViewType(image_res.is_array);
    const IR::Inst* const address_body = access.Arg(1).Inst();
    const auto [coord_vec, mip_or_sample] = [&] -> std::pair<IR::Value, IR::Value> {
        switch (view) {
        case ImageType::Color2DMsaa: { // x, y, (sample_index, in its own operand)
            // A _mip access to an MSAA img: only level 0 exists, the sample_index follows it.
            bool drop_lod = false;
            if (tex_flags.has_lod) {
                const IR::Value mip_level = address_body->Arg(2);
                if (!mip_level.IsImmediate() || mip_level.U32() != 0) {
                    UNREACHABLE_MSG(
                        "Encountered a _mip instruction with MSAA img, and mipid is non-zero");
                }
                LOG_WARNING(Render_Recompiler, "Encountered a _mip instruction with MSAA image, "
                                               "and mipid is 0, skipping LoD");
                tex_flags.has_lod.Assign(false);
                drop_lod = true;
            }
            return {emit.CompositeConstruct(address_body->Arg(0), address_body->Arg(1)),
                    address_body->Arg(drop_lod ? 3 : 2)};
        }
        case ImageType::Color3D:          // x, y, z, [lod]
        case ImageType::Color2DMsaaArray: // x, y, slice, (sample)
        case ImageType::Color2DArray:     // x, y, slice, [lod]
            return {emit.CompositeConstruct(address_body->Arg(0), address_body->Arg(1), address_body->Arg(2)),
                    address_body->Arg(3)};
        case ImageType::Color2D:      // x, y, [lod]
        case ImageType::Color1DArray: // x, slice, [lod]
            return {emit.CompositeConstruct(address_body->Arg(0), address_body->Arg(1)), address_body->Arg(2)};
        case ImageType::Color1D: // x, [lod]
            return {address_body->Arg(0), address_body->Arg(1)};
        default:
            UNREACHABLE_MSG("Unknown image type {}", view);
        }
    }();
    const bool has_ms =
        view == ImageType::Color2DMsaa || view == ImageType::Color2DMsaaArray;
    ASSERT(!tex_flags.has_lod || !has_ms);
    // A level bound alone (mip_level fallback) needs no LOD.
    const auto lod_operand =
        tex_flags.has_lod && image_res.mip_fallback_mode != MipStorageFallbackMode::ConstantIndex
            ? IR::U32{mip_or_sample}
            : IR::U32{};
    const auto sample_index = has_ms ? IR::U32{mip_or_sample} : IR::U32{};
    const bool is_storage = image_res.is_written;

    if (access.GetOpcode() == Opcode::ImageRead) {
        auto sample_value = emit.ImageRead(resource_handle, coord_vec, lod_operand, sample_index, tex_flags);
        if (is_storage) {
            sample_value = ApplySwizzle(emit, sample_value, img.DstSelect());
        }
        access.ReplaceUsesWith(ApplyReadNumberConversionVec4(emit, sample_value, img.GetNumberConversion()));
        return;
    }
    access.SetArg(1, coord_vec);
    if (access.GetOpcode() == Opcode::ImageWrite) {
        access.SetArg(2, lod_operand);
        access.SetArg(3, sample_index);
        IR::Value sample_value = access.Arg(4);
        if (is_storage) {
            sample_value = ApplySwizzle(emit, sample_value, img.DstSelect().Inverse());
        }
        access.SetArg(4, ApplyWriteNumberConversionVec4(emit, sample_value, img.GetNumberConversion()));
    }
}

} // namespace

void ResourcePatchingPass(Info& info, const ResourceDiscoveryList& resources,
                          const Profile& profile) {
    // First all bindings (the operand patching reads the resource lists), then the operands.
    Descriptors lists{info};
    for (const ResourceDiscovery& resource : resources) {
        const IR::Inst& access = *resource.user;
        if (IsBufferInstruction(access)) {
            BindBuffer(resource, lists, profile);
        } else if (IsImageInstruction(access)) {
            BindImage(resource, info, lists, profile);
        }
    }
    for (const ResourceDiscovery& resource : resources) {
        IR::Inst& access = *resource.user;
        if (IsBufferInstruction(access)) {
            PatchBufferAddress(access, info);
        } else if (IsImageInstruction(access)) {
            PatchImageArgs(access, info);
        } else if (IsDataRingInstruction(access)) {
            LowerGdsAccess(access, info, lists);
        }
    }
}

} // namespace Shader::Optimization
