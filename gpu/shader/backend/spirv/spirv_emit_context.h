// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport shader backend: the SPIR-V module being built for one shader (a Sirit module) with the
// ids the emitters use: types, constants, interface variables, resources and helper functions.
#pragma once

#include <array>
#include <optional>
#include <unordered_map>

#include <boost/container/small_vector.hpp>
#include <boost/container/static_vector.hpp>
#include <sirit/sirit.h>

#include "gcn/xmacro.h"
#include "shader/backend/bindings.h"
#include "shader/info.h"
#include "shader/ir/value.h"
#include "shader/profile.h"

namespace Shader::Backend::SPIRV {

using Sirit::Id;

// The context's id members come in groups; a table keeps the declaration order (and any
// initializer) visible in one place.
#define BB_CTX_TYPE_IDS(X) X(void_id) X(U8) X(S8) X(U16) X(S16) X(U64)
#define BB_CTX_TYPE_VECTORS(X) X(F16) X(F32) X(F64) X(S32) X(U32) X(U1)
#define BB_CTX_CONSTANTS(X)                                                                       \
    X(true_value) X(false_value) X(u8_one_value) X(u8_zero_value) X(u16_zero_value)               \
    X(u32_one_value) X(u32_zero_value) X(f32_zero_value) X(u64_one_value) X(u64_zero_value)
#define BB_CTX_SHARED_IDS(X) X(shared_u16) X(shared_u32) X(shared_u64)
#define BB_CTX_INTERFACE_IDS(X)                                                                   \
    X(input_u32) X(input_f32) X(input_s32) X(output_u32) X(output_f32) X(output_s32)
#define BB_CTX_OUTPUT_IDS(X)                                                                      \
    X(output_position) X(output_point_size) X(output_layer) X(output_viewport_index)              \
    X(primitive_id) X(vertex_index) X(instance_id) X(push_data_block) X(motion_out_cur)           \
    X(motion_out_prev) X(motion_in_cur) X(motion_in_prev) X(motion_frag_out)
#define BB_CTX_BUILTIN_IDS(X)                                                                     \
    X(base_vertex) X(base_instance) X(frag_coord) X(front_facing) X(frag_depth) X(stencil_ref)    \
    X(sample_mask) X(sample_mask_in) X(helper_invocation) X(sample_index) X(clip_distances)       \
    X(cull_distances)
#define BB_CTX_PATCH_IDS(X)                                                                       \
    X(patch_vertices) X(output_tess_level_outer) X(output_tess_level_inner) X(tess_coord)
#define BB_CTX_WORKGROUP_IDS(X)                                                                   \
    X(workgroup_id) X(num_workgroups_id) X(workgroup_index_id) X(local_invocation_id)             \
    X(local_invocation_index) X(invocation_id) X(subgroup_local_invocation_id)                    \
    X(subgroup_lt_mask) X(image_u32) X(image_f32)
#define BB_CTX_SHARED_MEMORY_IDS(X)                                                               \
    X(shared_memory_u16) X(shared_memory_u32) X(shared_memory_u64) X(shared_memory_u16_type)      \
    X(shared_memory_u32_type) X(shared_memory_u64_type)
#define BB_CTX_BARY_IDS(X)                                                                        \
    X(bary_coord) X(bary_coord_smooth) X(bary_coord_smooth_centroid)                              \
    X(bary_coord_smooth_sample) X(bary_coord_pull_model) X(bary_coord_nopersp)                    \
    X(bary_coord_nopersp_sample)
#define BB_CTX_LAYOUT_IDS(X)                                                                      \
    X(flatbuf_index) X(bda_pagetable_index) X(fault_buffer_index) X(physical_pointer_type_u32)
#define BB_CTX_SAMPLER_IDS(X) X(sampler_type) X(sampler_pointer_type)
#define BB_CTX_ATTRIBUTE_FIELDS(X)                                                                \
    X(Id, input_attr_array, ) X(Id, output_attr_array, )                                          \
    X(AttrArray, input_params, {}) X(SpecConstantMap, spec_constants, {})                         \
    X(AttrArray, output_params, {}) X(FragAttrArray, frag_outputs, {})
#define BB_CTX_UF_IDS(X) X(uf11_to_f32) X(f32_to_uf11) X(uf10_to_f32) X(f32_to_uf10)
#define BB_CTX_BDA_IDS(X) X(get_bda_pointer) X(read_const) X(read_const_dynamic)

/// The ids of a scalar type and its vectors, indexed by component count (1-4).
struct VectorIds {
    [[nodiscard]] Id& operator[](u32 bine_component) {
        return entries[bine_component - 1];
    }

    [[nodiscard]] const Id& operator[](u32 bine_component) const {
        return entries[bine_component - 1];
    }

    [[nodiscard]] Id& Get(u32 bine_component) {
        return (*this)[bine_component];
    }

    [[nodiscard]] const Id& Get(u32 bine_component) const {
        return (*this)[bine_component];
    }

    std::array<Id, 4> entries;
};

class EmitContext final : public Sirit::Module {
public:
    void DefineWorkgroupIndex();
    void DefineAmdPerVertexAttribs();
    void DefineBufferProperties();

    explicit EmitContext(const Profile& bine_shaderProfile, const RuntimeInfo& bine_shaderRuntime,
                         Info& bine_shaderInfo, Bindings& bine_bindingsOut);
    ~EmitContext();

    Id Def(const IR::Value& bine_value);

    [[nodiscard]] Id DefineInput(Id bine_type, std::optional<u32> bine_slot = std::nullopt,
                                 std::optional<spv::BuiltIn> bine_builtin = std::nullopt) {
        const Id bine_var{DefineVariable(bine_type, bine_builtin, spv::StorageClass::Input)};
        if (bine_slot.has_value()) {
            Decorate(bine_var, spv::Decoration::Location, *bine_slot);
        }
        return bine_var;
    }

    [[nodiscard]] Id DefineOutput(Id bine_type, std::optional<u32> bine_slot = std::nullopt,
                                  std::optional<spv::BuiltIn> bine_builtin = std::nullopt) {
        const Id bine_var{DefineVariable(bine_type, bine_builtin, spv::StorageClass::Output)};
        if (bine_slot.has_value()) {
            Decorate(bine_var, spv::Decoration::Location, *bine_slot);
        }
        return bine_var;
    }

    [[nodiscard]] Id DefineUniformConst(Id bine_type, u32 bine_set, u32 bine_slot, bool bine_readonly = false) {
        const Id bine_var{DefineVar(bine_type, spv::StorageClass::UniformConstant)};
        Decorate(bine_var, spv::Decoration::DescriptorSet, bine_set);
        Decorate(bine_var, spv::Decoration::Binding, bine_slot);
        if (bine_readonly) {
            Decorate(bine_var, spv::Decoration::NonWritable);
        }
        return bine_var;
    }

    template <bool global = true>
    [[nodiscard]] Id DefineVar(Id bine_type, spv::StorageClass bine_storage,
                               std::optional<Id> bine_init = std::nullopt) {
        const Id bine_pointer{TypePointer(bine_storage, bine_type)};
        return global ? AddGlobalVariable(bine_pointer, bine_storage, bine_init)
                      : AddLocalVariable(bine_pointer, bine_storage, bine_init);
    }

    [[nodiscard]] Id DefineVariable(Id bine_type, std::optional<spv::BuiltIn> bine_builtin,
                                    spv::StorageClass bine_storage,
                                    std::optional<Id> bine_init = std::nullopt) {
        const Id bine_var{DefineVar(bine_type, bine_storage, bine_init)};
        if (bine_builtin.has_value()) {
            Decorate(bine_var, spv::Decoration::BuiltIn, *bine_builtin);
        }
        interfaces.push_back(bine_var);
        return bine_var;
    }

    [[nodiscard]] Id ConstU32(u32 bine_scalarValue) {
        return Constant(U32.Get(1), bine_scalarValue);
    }

    /// A u32 specialization constant, declared once per SpecId. The default is the id (a
    /// different word per constant, so Sirit's declaration cache cannot merge two ids); every
    /// pipeline overrides it through VkSpecializationInfo.
    [[nodiscard]] Id SpecConstantU32(u32 bine_specId);

    template <typename... Args>
    [[nodiscard]] Id ConstU32(Args&&... bine_args) {
        return ConstVector(U32, bine_args...);
    }

    [[nodiscard]] Id ConstS32(s32 bine_scalarValue) {
        return Constant(S32.Get(1), bine_scalarValue);
    }

    template <typename... Args>
    [[nodiscard]] Id ConstS32(Args&&... bine_args) {
        return ConstVector(S32, bine_args...);
    }

    [[nodiscard]] Id ConstF32(f32 bine_scalarValue) {
        return Constant(F32.Get(1), bine_scalarValue);
    }

    template <typename... Args>
    [[nodiscard]] Id ConstF32(Args... bine_args) {
        return ConstVector(F32, bine_args...);
    }

    inline Id AddLabel() {
        return last_label = Module::AddLabel();
    }

    inline Id AddLabel(Id bine_target) {
        return last_label = Module::AddLabel(bine_target);
    }

    /// A dword read by DMA (through the page table), or `fallback()` where the page is absent.
    Id EmitDwordMemoryRead(Id bine_guestAddr, auto&& bine_onMissing) {
        const Id bine_okLabel = OpLabel();
        const Id bine_missLabel = OpLabel();
        const Id bine_joinLabel = OpLabel();

        const Id bine_mapped = OpFunctionCall(U64, get_bda_pointer, bine_guestAddr);
        const Id bine_present = OpINotEqual(U1[1], bine_mapped, u64_zero_value);
        OpSelectionMerge(bine_joinLabel, spv::SelectionControlMask::MaskNone);
        OpBranchConditional(bine_present, bine_okLabel, bine_missLabel);

        AddLabel(bine_okLabel);
        const Id bine_physical = OpConvertUToPtr(physical_pointer_type_u32, bine_mapped);
        const Id bine_dword = OpLoad(U32[1], bine_physical, spv::MemoryAccessMask::Aligned, 4u);
        OpBranch(bine_joinLabel);

        AddLabel(bine_missLabel);
        const Id bine_missing = bine_onMissing();
        OpBranch(bine_joinLabel);

        AddLabel(bine_joinLabel);
        return OpPhi(U32[1], bine_missing, bine_missLabel, bine_dword, bine_okLabel);
    }

    /// An LDS element pointer (inside the block struct when several types alias LDS).
    Id EmitSharedMemoryAccess(const Id bine_pointerType, const Id bine_block, const Id bine_slot) {
        if (std::popcount(u32(info.shared_types)) > 1) {
            return OpAccessChain(bine_pointerType, bine_block, u32_zero_value, bine_slot);
        }
        return OpAccessChain(bine_pointerType, bine_block, bine_slot);
    }

    /// A dword of the flattened user data.
    Id EmitFlatbufferLoad(Id bine_dwordOffset) {
        const auto& bine_flatBuffer{buffers[flatbuf_index]};
        ASSERT(bine_flatBuffer.binding >= 0 && bine_flatBuffer.buffer_type == BufferType::Flatbuf);
        const auto [buffer_id, pointer_type] = bine_flatBuffer.aliases[u32(PointerType::U32)];
        const auto bine_element{OpAccessChain(pointer_type, buffer_id, u32_zero_value, bine_dwordOffset)};
        return OpLoad(U32[1], bine_element);
    }

    Info& info;
    const RuntimeInfo& runtime_info;
    const Profile& profile;
    HwStage hw_stage;
    SwStage sw_stage{};

    Id last_label{};

#define BB_CTX_ID(name) Id name{};
    BB_CTX_TYPE_IDS(BB_CTX_ID)
#undef BB_CTX_ID
#define BB_CTX_VECTOR(name) VectorIds name{};
    BB_CTX_TYPE_VECTORS(BB_CTX_VECTOR)
#undef BB_CTX_VECTOR

    Id full_result_i32x2;
    Id full_result_u32x2;
    Id frexp_result_f32;
    Id frexp_result_f64;

    Id pi_x2;

#define BB_CTX_MEMBER(name) Id name{};
    BB_CTX_CONSTANTS(BB_CTX_MEMBER)
#undef BB_CTX_MEMBER

#define BB_CTX_MEMBER(name) Id name{};
    BB_CTX_SHARED_IDS(BB_CTX_MEMBER)
#undef BB_CTX_MEMBER

#define BB_CTX_MEMBER(name) Id name{};
    BB_CTX_INTERFACE_IDS(BB_CTX_MEMBER)
#undef BB_CTX_MEMBER

    Id gl_in{};

    boost::container::small_vector<Id, 16> interfaces;

#define BB_CTX_MEMBER(name) Id name{};
    BB_CTX_OUTPUT_IDS(BB_CTX_MEMBER)
#undef BB_CTX_MEMBER
    [[nodiscard]] bool VertexMotion() const {
        return sw_stage == SwStage::Vertex && hw_stage == HwStage::Vertex &&
               runtime_info.hw.vs.motion_vectors && MotionVectors::positions_address != 0;
    }
    [[nodiscard]] bool FragmentMotion() const {
        return sw_stage == SwStage::Fragment && runtime_info.hw.fs.motion_vectors;
    }
#define BB_CTX_MEMBER(name) Id name{};
    BB_CTX_BUILTIN_IDS(BB_CTX_MEMBER)
#undef BB_CTX_MEMBER

#define BB_CTX_MEMBER(name) Id name{};
    BB_CTX_PATCH_IDS(BB_CTX_MEMBER)
#undef BB_CTX_MEMBER
    std::array<Id, 30> patches{};

#define BB_CTX_MEMBER(name) Id name{};
    BB_CTX_WORKGROUP_IDS(BB_CTX_MEMBER)
#undef BB_CTX_MEMBER

#define BB_CTX_MEMBER(name) Id name{};
    BB_CTX_SHARED_MEMORY_IDS(BB_CTX_MEMBER)
#undef BB_CTX_MEMBER

#define BB_CTX_MEMBER(name) Id name{};
    BB_CTX_BARY_IDS(BB_CTX_MEMBER)
#undef BB_CTX_MEMBER

    /// A bound image: its variable, types and how it is accessed.
#define BB_CTX_TEXDEF_FIELDS(X)                                                                   \
    X(const VectorIds*, data_types, ) X(Id, id, ) X(Id, sampled_type, ) X(Id, image_type, )        \
    X(::Gcn::ImageType, view_type, ) X(bool, is_integer, = false) X(bool, is_storage, = false)    \
    X(MipStorageFallbackMode, mip_fallback_mode, {})
    /// A bound image: its variable, types and how it is accessed.
    struct TextureDefinition {
        BB_CTX_TEXDEF_FIELDS(BB_X_DECL)
    };
#undef BB_CTX_TEXDEF_FIELDS

#define BB_CTX_POINTER_TYPES(X) X(U8, 0) X(U16, 1) X(U32, 2) X(F32, 3) X(U64, 4) X(F64, 5)         \
    X(NumAlias, 6)
#define BB_CTX_POINTER_SIZES(X) X(B8, 0) X(B16, 1) X(B32, 2) X(B64, 3) X(NumClass, 4)
    /// The element types a buffer is viewed as.
    enum class PointerType : u32 {
        BB_CTX_POINTER_TYPES(BB_X_VALUE)
    };

    enum class PointerSize : u32 {
        BB_CTX_POINTER_SIZES(BB_X_VALUE)
    };

    struct BufferSpv {
        Id id;
        Id pointer_type;
    };
    using OffsetArray = std::array<Id, u32(PointerSize::NumClass)>;
    using AliasArray = std::array<BufferSpv, u32(PointerType::NumAlias)>;

    /// A bound buffer: its views per element type, and its offset below the alignment per
    /// access size (push data).
    struct BufferDefinition {
        u32 binding;
        BufferType buffer_type;
        OffsetArray offsets;
        AliasArray aliases;
        /// BB_LAYER_MEMORY: reached through the page table (IsPagedBuffer); the descriptor
        /// holds {guest address lo, hi, size, write-through, trash address lo, hi} (PagedPointer).
        bool paged = false;
        /// The record's fields, read once in the prologue (DefinePagedRecords): every access
        /// read all of them again, and after a store the driver may not reuse earlier loads (the
        /// game's copy shader read 6 record words per dword it copied, three times: load, store,
        /// guest store; 25 us a dispatch on an RTX 5060 against 7 on an RX 7800 XT).
        struct PagedRecord {
            Id base;        ///< U64 guest address
            Id size;        ///< U32
            Id write;       ///< U32 write-through (stores reach the guest's bytes too)
            Id trash;       ///< U64
            Id table_start; ///< U32 guest page-table start (entries)
        } record{};


        template <class Self>
        auto& Alias(this Self& bine_self, PointerType bine_view) {
            return bine_self.aliases[u32(bine_view)];
        }

        template <class Self>
        auto& Offset(this Self& bine_self, PointerSize bine_bytes) {
            return bine_self.offsets[u32(bine_bytes)];
        }
    };
    /// BB_LAYER_MEMORY: an access of `access_bytes` at `byte_offset` of a paged buffer:
    /// the guest address translated through the page table. `guard` is false out of the
    /// buffer's range or on an unmapped page; the pointer then goes to a trash area (loads
    /// select zero with the guard, stores and atomics land there).
    struct PagedAccess {
        Id pointer;
        Id guard;
    };
    PagedAccess PagedPointer(const BufferDefinition& bine_buffer, Id bine_byteOffset, u32 bine_accessBytes,
                             Id bine_pointee, bool bine_guestWrite = false);
    /// `count` consecutive dwords from `byte_offset` (4-aligned): two page table lookups (the
    /// first and the last dword's page; 16 bytes never span more) instead of one per dword.
    boost::container::static_vector<PagedAccess, 4> PagedDwords(const BufferDefinition& bine_buffer,
                                                               Id bine_byteOffset, u32 bine_count,
                                                               Id bine_pointee, bool bine_guestWrite = false);
    /// The paged buffers' records loaded in the entry block (EmitPrologue).
    void DefinePagedRecords();
    /// A PhysicalStorageBuffer pointer to `pointee` (cached per type).
    Id PhysicalPointer(Id bine_pointee);


    using BufTypeIds = boost::container::small_vector<Id, 16>;
    using BufferList = boost::container::small_vector<BufferDefinition, 16>;
    using ImageList = boost::container::small_vector<TextureDefinition, 8>;
    using SamplerList = boost::container::small_vector<Id, 4>;
    using FirstLastMap = std::unordered_map<u32, Id>;

#define BB_CTX_RESOURCE_FIELDS(X)                                                                 \
    X(Bindings&, binding, ) X(BufTypeIds, buf_type_ids, ) X(BufferList, buffers, )                \
    X(ImageList, images, ) X(SamplerList, samplers, ) X(FirstLastMap, first_to_last_label_map, {})
    BB_CTX_RESOURCE_FIELDS(BB_X_DECL)
#undef BB_CTX_RESOURCE_FIELDS

#define BB_CTX_LAYOUT_FIELDS(X)                                                                   \
    X(size_t, flatbuf_index, {}) X(size_t, bda_pagetable_index, {})                               \
    X(size_t, fault_buffer_index, {}) X(Id, physical_pointer_type_u32, )
    BB_CTX_LAYOUT_FIELDS(BB_X_DECL)
#undef BB_CTX_LAYOUT_FIELDS

#define BB_CTX_MEMBER(name) Id name{};
    BB_CTX_SAMPLER_IDS(BB_CTX_MEMBER)
#undef BB_CTX_MEMBER

    using IdTriple = std::array<Id, 3>;
#define BB_CTX_ATTR_UNION(X) X(Id, id) X(IdTriple, id_array)
#define BB_CTX_ATTR_FIELDS(X)                                                                     \
    X(Id, pointer_type, ) X(Id, component_type, ) X(u32, num_components, )                        \
    X(bool, is_integer, {}) X(bool, is_loaded, {}) X(bool, is_array, {})
    /// An input or output attribute (a vector, or per-vertex values in id_array).
    struct SpirvAttribute {
        union {
            BB_CTX_ATTR_UNION(BB_X_ALIAS)
        };
        BB_CTX_ATTR_FIELDS(BB_X_DECL)
    };
#undef BB_CTX_ATTR_FIELDS
#undef BB_CTX_ATTR_UNION
    using AttrArray = std::array<SpirvAttribute, IR::NumParams>;
    using FragAttrArray = std::array<SpirvAttribute, IR::NumRenderTargets>;
    using SpecConstantMap = std::unordered_map<u32, Id>;

    BB_CTX_ATTRIBUTE_FIELDS(BB_X_DECL)

#define BB_CTX_MEMBER(name) Id name{};
    BB_CTX_UF_IDS(BB_CTX_MEMBER)
#undef BB_CTX_MEMBER

#define BB_CTX_BDA_MEMBER(name) Id name{};
    BB_CTX_BDA_IDS(BB_CTX_BDA_MEMBER)
#undef BB_CTX_BDA_MEMBER

private:
    template <typename... Args>
    [[nodiscard]] Id ConstVector(const VectorIds& bine_scalar, Args&&... bine_args) {
        constexpr u32 bine_count = static_cast<u32>(sizeof...(bine_args));
        static_assert(bine_count >= 2);
        const std::array bine_parts{Constant(bine_scalar[1], bine_args)...};
        const Id bine_arrayType = bine_count <= 4 ? bine_scalar[bine_count] : TypeArray(bine_scalar[1], ConstU32(bine_count));
        return ConstantComposite(bine_arrayType, bine_parts);
    }

#define BB_CTX_DEFINE_HEADERS(X)                                                                  \
    X(DefineArithmeticTypes) X(DefineInterfaces) X(DefineInputs) X(DefineVertexBlock)             \
    X(DefineOutputs) X(DefinePushDataBlock) X(DefineBuffers) X(DefineImagesAndSamplers)           \
    X(DefineSharedMemory) X(DefineFunctions)
#define BB_CTX_DEFINE(name) void name();
    BB_CTX_DEFINE_HEADERS(BB_CTX_DEFINE)
#undef BB_CTX_DEFINE
#undef BB_CTX_DEFINE_HEADERS

    SpirvAttribute GetAttributeInfo(::Gcn::NumberFormat bine_fmt, Id bine_attributeId, u32 bine_components,
                                    bool bine_isOutput, bool bine_isLoaded = false, bool bine_isArray = false);

    BufferSpv DefineBuffer(bool bine_written, bool bine_coherent, u32 bine_shift, BufferType bine_kind, Id bine_data);

    Id DefineFloat32ToUfloatM5(u32 bine_mantissaBits, std::string_view bine_debugName);
    Id DefineUfloatM5ToFloat32(u32 bine_mantissaBits, std::string_view bine_debugName);

    [[nodiscard]] Id DefineGetBdaPointer();
    std::unordered_map<u32, Id> physical_pointer_types; ///< by pointee Id (PhysicalPointer)

    Id DefineReadConst(bool bine_dynamic);

    Id GetBufferSize(u32 bine_sharpIdx);
};

} // namespace Shader::Backend::SPIRV
