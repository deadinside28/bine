// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Image sampling, gathers, fetches, storage reads/writes and queries. The handle is the image
// binding (low 16 bits) and the sampler binding (high 16 bits); integer images are read as
// their float bits.
#include <boost/container/static_vector.hpp>

#include "shader/ir/microinstruction.h"
#include "shader/backend/spirv/emit_spirv_instructions.h"
#include "shader/backend/spirv/spirv_emit_context.h"

namespace Shader::Backend::SPIRV {

namespace {

/// The optional operands of an image instruction.
struct ImageOperands {
    void Include(spv::ImageOperandsMask extra) {
        flags = static_cast<spv::ImageOperandsMask>(static_cast<u32>(flags) |
                                                    static_cast<u32>(extra));
    }

    void Add(spv::ImageOperandsMask extra, Id value) {
        if (!Sirit::ValidId(value)) {
            return;
        }
        Include(extra);
        values.push_back(value);
    }

    void Add(spv::ImageOperandsMask extra, Id value1, Id value2) {
        Include(extra);
        values.push_back(value1);
        values.push_back(value2);
    }

    /// Constant offsets as ConstOffset; dynamic ones only where SPIR-V allows them (gathers).
    void AddOffset(EmitContext& c, const IR::Value& offset, bool runtime_ok = false) {
        if (offset.IsEmpty()) {
            return;
        }
        if (offset.IsImmediate()) {
            Add(spv::ImageOperandsMask::ConstOffset, c.ConstS32(s32(offset.U32())));
            return;
        }
        const IR::Inst* const producer{offset.Inst()};
        if (producer->AreAllArgsImmediates()) {
            const IR::Opcode opcode = producer->GetOpcode();
            if (opcode == IR::Opcode::CompositeConstructU32x2) {
                Add(spv::ImageOperandsMask::ConstOffset,
                    c.ConstS32(static_cast<s32>(producer->Arg(0).U32()),
                               static_cast<s32>(producer->Arg(1).U32())));
                return;
            }
            if (opcode == IR::Opcode::CompositeConstructU32x3) {
                Add(spv::ImageOperandsMask::ConstOffset,
                    c.ConstS32(static_cast<s32>(producer->Arg(0).U32()),
                               static_cast<s32>(producer->Arg(1).U32()),
                               static_cast<s32>(producer->Arg(2).U32())));
                return;
            }
        }
        if (runtime_ok) {
            Add(spv::ImageOperandsMask::Offset, c.Def(offset));
        } else {
            LOG_WARNING(Render_Vulkan,
                        "Runtime offset provided to unsupported image sample instruction");
        }
    }

    void AddDerivatives(Id dx, Id dy) {
        if (Sirit::ValidId(dx) && Sirit::ValidId(dy)) {
            Add(spv::ImageOperandsMask::Grad, dx, dy);
        }
    }

    spv::ImageOperandsMask flags{};
    boost::container::static_vector<Id, 4> values;
};

/// An image with its sampler, and the result type of `num_components`.
struct SampledImage {
    const EmitContext::TextureDefinition& texture;
    Id result_type;
    Id sampled;
};

SampledImage Sample(EmitContext& c, u32 handle, u32 num_components) {
    const auto& texture = c.images[handle & 0xFFFF];
    const Id image = c.OpLoad(texture.image_type, texture.id);
    const Id result_type = texture.data_types->Get(num_components);
    const Id sampler = c.OpLoad(c.sampler_type, c.samplers[handle >> 16]);
    const Id sampled = c.OpSampledImage(texture.sampled_type, image, sampler);
    return {texture, result_type, sampled};
}

/// Integer texels as float bits.
Id AsFloat(EmitContext& c, const EmitContext::TextureDefinition& texture, Id type, Id texel) {
    return texture.is_integer ? c.OpBitcast(type, texel) : texel;
}

/// A depth compare result as a vec4 (r = result).
Id DepthResult(EmitContext& c, const EmitContext::TextureDefinition& texture, Id sample) {
    const Id value = AsFloat(c, texture, c.F32[1], sample);
    return c.OpCompositeConstruct(c.F32[4], value, c.f32_zero_value, c.f32_zero_value,
                                  c.f32_zero_value);
}

} // namespace

Id EmitImageHandle(EmitContext&, Id, Id) {
    UNREACHABLE_MSG("Unreachable instruction");
}

Id EmitImageSampleRaw(EmitContext&, IR::Inst*, u32, Id, Id, Id, Id) {
    UNREACHABLE_MSG("Unreachable instruction");
}

Id EmitImageSampleImplicitLod(EmitContext& c, IR::Inst*, u32 handle, Id coords, Id bias,
                              const IR::Value& offset) {
    const SampledImage image = Sample(c, handle, 4);
    ImageOperands extra;
    extra.Add(spv::ImageOperandsMask::Bias, bias);
    extra.AddOffset(c, offset);
    const Id sample = c.OpImageSampleImplicitLod(image.result_type, image.sampled, coords,
                                                extra.flags, extra.values);
    return AsFloat(c, image.texture, c.F32[4], sample);
}

Id EmitImageSampleExplicitLod(EmitContext& c, IR::Inst*, u32 handle, Id coords, Id lod,
                              const IR::Value& offset) {
    const SampledImage image = Sample(c, handle, 4);
    ImageOperands extra;
    extra.Add(spv::ImageOperandsMask::Lod, lod);
    extra.AddOffset(c, offset);
    const Id sample = c.OpImageSampleExplicitLod(image.result_type, image.sampled, coords,
                                                extra.flags, extra.values);
    return AsFloat(c, image.texture, c.F32[4], sample);
}

Id EmitImageSampleDrefImplicitLod(EmitContext& c, IR::Inst*, u32 handle, Id coords, Id dref,
                                  Id bias, const IR::Value& offset) {
    const SampledImage image = Sample(c, handle, 1);
    ImageOperands extra;
    extra.Add(spv::ImageOperandsMask::Bias, bias);
    extra.AddOffset(c, offset);
    const Id sample = c.OpImageSampleDrefImplicitLod(image.result_type, image.sampled, coords, dref,
                                                    extra.flags, extra.values);
    return DepthResult(c, image.texture, sample);
}

Id EmitImageSampleDrefExplicitLod(EmitContext& c, IR::Inst*, u32 handle, Id coords, Id dref,
                                  Id lod, const IR::Value& offset) {
    const SampledImage image = Sample(c, handle, 1);
    ImageOperands extra;
    extra.Add(spv::ImageOperandsMask::Lod, lod);
    extra.AddOffset(c, offset);
    const Id sample = c.OpImageSampleDrefExplicitLod(image.result_type, image.sampled, coords, dref,
                                                    extra.flags, extra.values);
    return DepthResult(c, image.texture, sample);
}

Id EmitImageGather(EmitContext& c, IR::Inst* inst, u32 handle, Id coords,
                   const IR::Value& offset) {
    const SampledImage image = Sample(c, handle, 4);
    const u32 comp = inst->Flags<IR::TextureInstInfo>().gather_comp.Value();
    ImageOperands extra;
    extra.AddOffset(c, offset, true);
    const Id texels = c.OpImageGather(image.result_type, image.sampled, coords, c.ConstU32(comp),
                                     extra.flags, extra.values);
    return AsFloat(c, image.texture, c.F32[4], texels);
}

Id EmitImageGatherDref(EmitContext& c, IR::Inst*, u32 handle, Id coords,
                       const IR::Value& offset, Id dref) {
    const SampledImage image = Sample(c, handle, 4);
    ImageOperands extra;
    extra.AddOffset(c, offset, true);
    const Id texels = c.OpImageDrefGather(image.result_type, image.sampled, coords, dref,
                                         extra.flags, extra.values);
    return AsFloat(c, image.texture, c.F32[4], texels);
}

Id EmitImageGradient(EmitContext& c, IR::Inst*, u32 handle, Id coords, Id derivatives_dx,
                     Id derivatives_dy, const IR::Value& offset, const IR::Value&) {
    const SampledImage image = Sample(c, handle, 4);
    ImageOperands extra;
    extra.AddDerivatives(derivatives_dx, derivatives_dy);
    extra.AddOffset(c, offset);
    const Id sample = c.OpImageSampleExplicitLod(image.result_type, image.sampled, coords,
                                                extra.flags, extra.values);
    return AsFloat(c, image.texture, c.F32[4], sample);
}

/// (width, height, depth/layers, levels) as GCN returns them.
Id EmitImageQueryDimensions(EmitContext& c, IR::Inst*, u32 handle, Id lod, bool has_mips) {
    const auto& texture = c.images[handle & 0xFFFF];
    const Id image = c.OpLoad(texture.image_type, texture.id);
    const Id zero = c.u32_zero_value;
    const auto mips{[&] { return has_mips ? c.OpImageQueryLevels(c.U32[1], image) : zero; }};
    const bool uses_lod{texture.view_type != ::Gcn::ImageType::Color2DMsaa && !texture.is_storage};
    const auto query{[&](Id type) {
        return uses_lod ? c.OpImageQuerySizeLod(type, image, lod)
                        : c.OpImageQuerySize(type, image);
    }};
    switch (texture.view_type) {
    case ::Gcn::ImageType::Color1DArray:
    case ::Gcn::ImageType::Color2DMsaa:
    case ::Gcn::ImageType::Color2D:
        return c.OpCompositeConstruct(c.U32[4], query(c.U32[2]), zero, mips());
    case ::Gcn::ImageType::Color3D:
    case ::Gcn::ImageType::Color2DArray:
        return c.OpCompositeConstruct(c.U32[4], query(c.U32[3]), mips());
    case ::Gcn::ImageType::Color1D:
        return c.OpCompositeConstruct(c.U32[4], query(c.U32[1]), zero, zero, mips());
    default:
        UNREACHABLE_MSG("SPIR-V Instruction");
    }
}

Id EmitImageQueryLod(EmitContext& c, IR::Inst*, u32 handle, Id coords) {
    const auto& texture = c.images[handle & 0xFFFF];
    const Id image = c.OpLoad(texture.image_type, texture.id);
    const Id sampler = c.OpLoad(c.sampler_type, c.samplers[handle >> 16]);
    const Id sampled_image = c.OpSampledImage(texture.sampled_type, image, sampler);
    return c.OpImageQueryLod(c.F32[2], sampled_image, coords);
}

/// Texel fetches (sampled images; MSAA sample indices wrap like on GCN) and storage reads.
Id EmitImageRead(EmitContext& c, IR::Inst*, u32 handle, Id coords, Id lod, Id ms) {
    const auto& texture = c.images[handle & 0xFFFF];
    const Id color_type = texture.data_types->Get(4);
    ImageOperands extra;
    Id texel;
    if (texture.is_storage) {
        if (c.profile.supports_image_load_store_lod) {
            extra.Add(spv::ImageOperandsMask::Lod, lod);
        } else if (Sirit::ValidId(lod)) {
            // (image_load_mip of sampled images is a fetch; a storage read with a LOD has not
            // been seen.)
            UNREACHABLE_MSG("Unsupported ImageRead with Lod");
        }
        const Id image = c.OpLoad(texture.image_type, texture.id);
        texel = c.OpImageRead(color_type, image, coords, extra.flags, extra.values);
    } else {
        const Id image = c.OpLoad(texture.image_type, texture.id);
        if (texture.view_type == ::Gcn::ImageType::Color2DMsaa) {
            if (Sirit::ValidId(ms)) {
                const Id sample_total = c.OpImageQuerySamples(c.U32[1], image);
                const Id wrapped_sample = c.OpUMod(c.U32[1], ms, sample_total);
                extra.Add(spv::ImageOperandsMask::Sample, wrapped_sample);
            }
        } else {
            if (Sirit::ValidId(ms)) {
                LOG_ERROR(Render_Recompiler, "image is not MS but ms operand is provided");
            }
            extra.Add(spv::ImageOperandsMask::Lod, lod);
            extra.Add(spv::ImageOperandsMask::Sample, ms);
        }
        texel = c.OpImageFetch(color_type, image, coords, extra.flags, extra.values);
    }
    return AsFloat(c, texture, c.F32[4], texel);
}

/// Storage writes; without host LOD support the level is an index into the bound views.
void EmitImageWrite(EmitContext& c, IR::Inst*, u32 handle, Id coords, Id lod, Id ms, Id color) {
    const auto& texture = c.images[handle & 0xFFFF];
    Id image_ptr = texture.id;
    const Id color_type = texture.data_types->Get(4);
    ImageOperands extra;
    extra.Add(spv::ImageOperandsMask::Sample, ms);
    if (c.profile.supports_image_load_store_lod) {
        extra.Add(spv::ImageOperandsMask::Lod, lod);
    } else {
        if (Sirit::ValidId(lod)) {
            LOG_WARNING(Render, "Fallback for ImageWrite with LOD");
            ASSERT(texture.mip_fallback_mode == MipStorageFallbackMode::DynamicIndex);
            const Id single_image_ptr_type =
                c.TypePointer(spv::StorageClass::UniformConstant, texture.image_type);
            image_ptr = c.OpAccessChain(single_image_ptr_type, image_ptr, std::array{lod});
        }
    }
    const Id image = c.OpLoad(texture.image_type, image_ptr);
    const Id texel = AsFloat(c, texture, color_type, color);
    c.OpImageWrite(image, coords, texel, extra.flags, extra.values);
}

Id EmitCubeFaceIndex(EmitContext& c, IR::Inst*, Id cube_coords) {
    if (c.profile.supports_native_cube_calc) {
        return c.OpCubeFaceIndexAMD(c.F32[1], cube_coords);
    }
    UNREACHABLE_MSG("SPIR-V Instruction");
}

} // namespace Shader::Backend::SPIRV
