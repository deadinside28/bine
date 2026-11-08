// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport shader translator: what a compiled shader depends on beyond its program and runtime
// info: the bound resources' types and formats, vertex input types and divisors. The key of
// shader permutations (a module is recompiled when it differs).
#pragma once

#include <bitset>
#include <optional>

#include <boost/container/small_vector.hpp>

#include "common/types.h"
#include "shader/abi_v2/spec_constants.h"
#include "shader/backend/bindings.h"
#include "shader/draw_sharps.h"
#include "shader/frontend/fetch_shader.h"
#include "shader/info.h"
#include "shader/profile.h"

namespace Shader {

struct VsAttribSpecialization {
    u32 divisor{};
    ::Gcn::NumberClass num_class{};
    ::Gcn::CompMapping dst_select{};

    bool operator==(const VsAttribSpecialization&) const = default;
};

struct BufferSpecialization {
    u32 stride : 14;
    u32 is_formatted : 1;
    u32 swizzle_enable : 1;
    u32 data_format : 6;
    u32 num_format : 4;
    u32 index_stride : 2;
    u32 element_size : 2;
    u32 paged : 1; ///< BB_LAYER_MEMORY: through the page table (IsPagedBuffer)
    ::Gcn::CompMapping dst_select{};
    ::Gcn::NumberConversion num_conversion{};

    bool operator==(const BufferSpecialization& other) const {
        return stride == other.stride && is_formatted == other.is_formatted &&
               paged == other.paged &&
               swizzle_enable == other.swizzle_enable &&
               (!is_formatted ||
                (data_format == other.data_format && num_format == other.num_format &&
                 dst_select == other.dst_select && num_conversion == other.num_conversion)) &&
               (!swizzle_enable ||
                (index_stride == other.index_stride && element_size == other.element_size));
    }
};

struct ImageSpecialization {
    ::Gcn::ImageType type = ::Gcn::ImageType::Color2D;
    bool is_integer = false;
    bool is_storage = false;
    bool is_cube = false;
    bool is_srgb = false;
    ::Gcn::CompMapping dst_select{};
    ::Gcn::NumberConversion num_conversion{};
    u32 num_bindings = 0; ///< views bound (mip fallback arrays)

    bool operator==(const ImageSpecialization&) const = default;
};

struct FMaskSpecialization {
    u32 width;
    u32 height;

    bool operator==(const FMaskSpecialization&) const = default;
};

struct SamplerSpecialization {
    u8 force_unnormalized : 1;
    u8 force_degamma : 1;

    bool operator==(const SamplerSpecialization&) const = default;
};

/// The specialization of one stage. Separate from the runtime info: the resource layout is
/// known only once the module has been compiled.
struct StageSpecialization {
    static constexpr size_t MaxStageResources = 128;

    const Info* info{};
    RuntimeInfo runtime_info{};
    std::bitset<MaxStageResources> bitset{};
    std::optional<Gcn::FetchShaderData> fetch_shader_data{};
    boost::container::small_vector<VsAttribSpecialization, 32> vs_attribs;
    boost::container::small_vector<BufferSpecialization, 16> buffers;
    boost::container::small_vector<ImageSpecialization, 16> images;
    boost::container::small_vector<FMaskSpecialization, 8> fmasks;
    boost::container::small_vector<SamplerSpecialization, 16> samplers;
    Backend::Bindings start{};

    StageSpecialization() = default;
    StageSpecialization(const Info& info_, RuntimeInfo runtime_info_, const Profile& profile_,
                        Backend::Bindings start_)
        : info{&info_}, runtime_info{runtime_info_}, start{start_} {
        fetch_shader_data = Gcn::ParseFetchShader(info_);
        if (info_.sw_stage == SwStage::Vertex && fetch_shader_data) {
            // Vertex input number types (Vulkan requires matching shader types).
            ForEachSharp(vs_attribs, fetch_shader_data->attributes,
                         [this](auto& spec, const auto& desc, ::Gcn::Buffer sharp) {
                             FillVsAttrib(spec, desc, sharp, runtime_info);
                         });
        }
        u32 binding{};
        ForEachSharp(binding, buffers, info->buffers,
                     [&profile_, this](auto& spec, const auto& desc, ::Gcn::Buffer sharp) {
                         FillBuffer(spec, desc, sharp, profile_, info->pgm_hash);
                     });
        ForEachSharp(binding, images, info->images,
                     [&](auto& spec, const auto& desc, ::Gcn::Image sharp) {
                         FillImage(spec, desc, sharp, *info);
                     });
        ForEachSharp(binding, fmasks, info->fmasks,
                     [](auto& spec, const auto& desc, ::Gcn::Image sharp) {
                         FillFmask(spec, sharp);
                     });
        ForEachSharp(samplers, info->samplers,
                     [](auto& spec, const auto& desc, ::Gcn::Sampler sharp) {
                         FillSampler(spec, sharp);
                     });

        NormalizeSrgb();
        AbiV2::NormalizeRuntimeInfo(runtime_info);

        // Runtime info found by the tessellation passes.
        if (info->sw_stage == SwStage::TessellationControl ||
            info->sw_stage == SwStage::TessellationEval) {
            TessellationDataConstantBuffer tess_constants{};
            info->ReadTessConstantBuffer(tess_constants);
            runtime_info.InitFromTessConstants(tess_constants);
        }
    }

    /// bbport: an image's sRGB number format changes the code only where a sampler forces degamma
    /// (resource_patching_pass: the degamma is skipped for sRGB images, the view decodes them);
    /// without one it is not part of the specialization. Bloodborne: 259 of its 732 extra
    /// permutations differed in it alone.
    [[nodiscard]] bool SrgbMatters() const {
        for (const auto& sampler : samplers) {
            if (sampler.force_degamma) {
                return true;
            }
        }
        return false;
    }
    void NormalizeSrgb() {
        if (!SrgbMatters()) {
            for (auto& image : images) {
                image.is_srgb = false;
            }
        }
    }

    // bbport: each resource's part of the specialization (the constructor and Matches).
    static void FillVsAttrib(VsAttribSpecialization& spec, const auto& desc, ::Gcn::Buffer sharp,
                             const RuntimeInfo& rt) {
        using InstanceIdType = Shader::Gcn::VertexAttribute::InstanceIdType;
        if (const auto step_rate = desc.GetStepRate(); step_rate != InstanceIdType::None) {
            spec.divisor = step_rate == InstanceIdType::OverStepRate0
                               ? rt.sw.vs.step_rate_0
                               : (step_rate == InstanceIdType::OverStepRate1 ? rt.sw.vs.step_rate_1
                                                                              : 1);
        }
        spec.num_class = ::Gcn::GetNumberClass(sharp.GetNumberFmt());
        spec.dst_select = sharp.DstSelect();
    }
    static void FillBuffer(BufferSpecialization& spec, const auto& desc, ::Gcn::Buffer sharp,
                           const Profile& profile, u64 pgm_hash) {
        spec.stride = sharp.GetStride();
        spec.paged = IsPagedBuffer(profile.paged_buffers, sharp, desc.is_formatted, pgm_hash);
        spec.is_formatted = desc.is_formatted;
        spec.swizzle_enable = sharp.swizzle_enable;
        if (spec.is_formatted) {
            spec.data_format = static_cast<u32>(sharp.GetDataFmt());
            spec.num_format = static_cast<u32>(sharp.GetNumberFmt());
            spec.dst_select = sharp.DstSelect();
            spec.num_conversion = sharp.GetNumberConversion();
        }
        if (spec.swizzle_enable) {
            spec.index_stride = sharp.index_stride;
            spec.element_size = sharp.element_size;
        }
    }
    static void FillImage(ImageSpecialization& spec, const auto& desc, ::Gcn::Image sharp,
                          const Info& info_) {
        spec.type = sharp.GetViewType(desc.is_array);
        spec.is_integer = ::Gcn::IsInteger(sharp.GetNumberFmt());
        spec.is_storage = desc.is_written;
        spec.is_cube = sharp.IsCube();
        if (spec.is_storage) {
            spec.dst_select = sharp.DstSelect();
        } else {
            spec.is_srgb = sharp.GetNumberFmt() == ::Gcn::NumberFormat::Srgb;
        }
        spec.num_conversion = sharp.GetNumberConversion();
        spec.num_bindings = desc.NumBindings(info_);
    }
    static void FillFmask(FMaskSpecialization& spec, ::Gcn::Image sharp) {
        spec.width = sharp.width;
        spec.height = sharp.height;
    }
    static void FillSampler(SamplerSpecialization& spec, ::Gcn::Sampler sharp) {
        spec.force_unnormalized = sharp.force_unnormalized;
        spec.force_degamma = sharp.force_degamma;
    }

    /// bbport: whether `*this == StageSpecialization(info_, rt, profile_, start_)`, without
    /// building the right side (no copies; the first difference ends it): building and comparing
    /// it was ~11 % of the GPU command thread on the Steam Deck. `fetch`: the info's parsed fetch
    /// shader (Gcn::ParseFetchShaderRef), null without one. `capture`: keep the V#s resolved
    /// here for the ring copies and vertex-stream notes (DrawSharps). Not for tessellation
    /// stages (their runtime info comes from a constant buffer).
    [[nodiscard]] bool Matches(const Info& info_, const RuntimeInfo& rt, const Profile& profile_,
                               Backend::Bindings start_, const Gcn::FetchShaderData* fetch,
                               DrawSharps* capture = nullptr) const {
        if (!Valid()) {
            return false;
        }
        DrawSharps::StageSharps* capture_buffers = nullptr;
        DrawSharps::StageSharps* capture_attributes = nullptr;
        if (capture) {
            capture_buffers = &capture->Buffers(info_);
            if (info_.sw_stage == SwStage::Vertex && fetch) {
                capture_attributes = &capture->vertex_attributes;
            }
        }
        size_t attribs = 0;
        if (info_.sw_stage == SwStage::Vertex && fetch) {
            for (const auto& desc : fetch->attributes) {
                VsAttribSpecialization spec{};
                const auto sharp = desc.GetSharp(info_);
                // Every slot, including a null V#: the snapshot is reused by index and a slot
                // left out would keep the previous draw's sharp.
                if (capture_attributes && attribs < capture_attributes->sharps.size()) {
                    capture_attributes->sharps[attribs] = sharp;
                }
                if (sharp) {
                    FillVsAttrib(spec, desc, sharp, rt);
                }
                if (attribs >= vs_attribs.size() || !(vs_attribs[attribs] == spec)) {
                    return false;
                }
                ++attribs;
            }
        }
        if (attribs != vs_attribs.size() || !AbiV2::RuntimeInfoEquals(runtime_info, rt) ||
            fetch_shader_data.has_value() != (fetch != nullptr) ||
            (fetch && !(*fetch_shader_data == *fetch))) {
            return false;
        }
        if (capture_attributes) {
            capture_attributes->info = &info_;
            capture_attributes->count = static_cast<u32>(attribs);
            capture_attributes->valid = true;
        }
        if (fmasks.size() != info_.fmasks.size() || buffers.size() != info_.buffers.size() ||
            images.size() != info_.images.size() || samplers.size() != info_.samplers.size()) {
            return false;
        }
        bool any_bound = false; // the other side's bitset is not empty
        for (size_t i = 0; i < fmasks.size(); ++i) {
            FMaskSpecialization spec{};
            if (const auto sharp = info_.fmasks[i].GetSharp(info_)) {
                FillFmask(spec, sharp);
                any_bound = true;
            }
            if (!(fmasks[i] == spec)) {
                return false;
            }
        }
        // The engine's own buffers (flat buffer, page table, fault buffer, clip planes) carry no
        // sharp and so are not in `bitset`, but bind from `start`; user data slots do too. Only a
        // stage with no resources at all can be reused whatever its start bindings. Based on
        // yharnam-pc@17edac0 by Edouard Durand, GPL-2.0-or-later.
        if (!any_bound && bitset.none() && buffers.empty() && images.empty() && samplers.empty() &&
            fmasks.empty() && info->ud_mask.NumRegs() == 0 && info_.ud_mask.NumRegs() == 0) {
            return true;
        }
        if (start != start_) {
            return false;
        }
        for (size_t i = 0; i < buffers.size(); ++i) {
            const auto& desc = info_.buffers[i];
            const auto sharp = desc.GetSharp(info_);
            if (capture_buffers) {
                capture_buffers->sharps[i] = sharp;
            }
            if (sharp) {
                BufferSpecialization spec{};
                FillBuffer(spec, desc, sharp, profile_, info_.pgm_hash);
                if (buffers[i] != spec) {
                    return false;
                }
            }
        }
        // The samplers must match below: without degamma here, there is none there either.
        const bool srgb_matters = SrgbMatters();
        for (size_t i = 0; i < images.size(); ++i) {
            const auto& desc = info_.images[i];
            if (const auto sharp = desc.GetSharp(info_)) {
                ImageSpecialization spec{};
                FillImage(spec, desc, sharp, info_);
                if (!srgb_matters) {
                    spec.is_srgb = images[i].is_srgb;
                }
                if (images[i] != spec) {
                    return false;
                }
            }
        }
        for (size_t i = 0; i < samplers.size(); ++i) {
            SamplerSpecialization spec{};
            if (const auto sharp = info_.samplers[i].GetSharp(info_)) {
                FillSampler(spec, sharp);
            }
            if (samplers[i] != spec) {
                return false;
            }
        }
        if (capture_buffers) {
            capture_buffers->info = &info_;
            capture_buffers->count = static_cast<u32>(buffers.size());
            capture_buffers->valid = true;
        }
        return true;
    }

    void ForEachSharp(auto& spec_list, auto& desc_list, auto&& func) {
        for (const auto& desc : desc_list) {
            auto& spec = spec_list.emplace_back();
            const auto sharp = desc.GetSharp(*info);
            if (!sharp) {
                continue;
            }
            func(spec, desc, sharp);
        }
    }

    void ForEachSharp(u32& binding, auto& spec_list, auto& desc_list, auto&& func) {
        for (const auto& desc : desc_list) {
            auto& spec = spec_list.emplace_back();
            const auto sharp = desc.GetSharp(*info);
            if (!sharp) {
                binding++;
                continue;
            }
            bitset.set(binding++);
            func(spec, desc, sharp);
        }
    }

    [[nodiscard]] bool Valid() const {
        return info != nullptr;
    }

    bool operator==(const StageSpecialization& other) const {
        if (!Valid() || !other.Valid() || buffers.size() != other.buffers.size() ||
            images.size() != other.images.size() || samplers.size() != other.samplers.size() ||
            fmasks.size() != other.fmasks.size()) {
            return false;
        }

        if (vs_attribs != other.vs_attribs) {
            return false;
        }

        if (!AbiV2::RuntimeInfoEquals(runtime_info, other.runtime_info)) {
            return false;
        }

        if (fetch_shader_data != other.fetch_shader_data) {
            return false;
        }

        if (fmasks != other.fmasks) {
            return false;
        }

        // Without resources the start bindings (which follow the other stages) do not matter;
        // the other side's engine buffers still bind from its start, and user data slots are
        // counted from it too. Based on yharnam-pc@17edac0 by Edouard Durand, GPL-2.0-or-later.
        if (bitset.none() && other.bitset.none() && buffers.empty() && images.empty() &&
            samplers.empty() && fmasks.empty() && info->ud_mask.NumRegs() == 0 &&
            other.info->ud_mask.NumRegs() == 0) {
            return true;
        }

        if (start != other.start) {
            return false;
        }

        u32 binding{};
        for (u32 i = 0; i < buffers.size(); i++) {
            if (other.bitset[binding++] && buffers[i] != other.buffers[i]) {
                return false;
            }
        }
        for (u32 i = 0; i < images.size(); i++) {
            if (other.bitset[binding++] && images[i] != other.images[i]) {
                return false;
            }
        }

        for (u32 i = 0; i < samplers.size(); i++) {
            if (samplers[i] != other.samplers[i]) {
                return false;
            }
        }
        return true;
    }

    void Serialize(Serialization::Archive& ar) const;
    bool Deserialize(Serialization::Archive& ar);
};

} // namespace Shader
