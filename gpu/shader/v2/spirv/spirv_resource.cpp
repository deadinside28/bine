// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bbport translator v2, step 5: resource declarations. The temporary ABI v2 layout is set 0 and
// binding = plan slot for every buffer, image and sampler. SGPR entry values come from a
// storage buffer at the reserved binding 65535; it is not a plan resource and only stands in for
// the draw-time user-data record until step 6 writes the real table.
#include "shader/v2/host.h"
#include "shader/v2/spirv/spirv_builder.h"

namespace GcnV2::Spirv {

namespace {

[[nodiscard]] bool IsStorageImageUsage(const Core::ResourceBindingDesc& resource) noexcept {
    return (resource.usage_mask & Core::UsageStore) != 0 ||
           (resource.usage_mask & Core::UsageAtomic) != 0;
}

[[nodiscard]] spv::ImageFormat DeclaredImageFormat(
    const Core::ResourceBindingDesc* resource) noexcept {
    if (resource == nullptr) {
        return spv::ImageFormat::Unknown;
    }
    switch (resource->storage_format) {
    case Core::ImageFormatClass::R32Uint:
        return spv::ImageFormat::R32ui;
    case Core::ImageFormatClass::R32Sint:
        return spv::ImageFormat::R32i;
    case Core::ImageFormatClass::R32Float:
        return spv::ImageFormat::R32f;
    case Core::ImageFormatClass::Unknown:
        break;
    }
    return spv::ImageFormat::Unknown;
}

} // namespace


Sirit::Id Builder::DwordRuntimeArray() {
    if (dword_array_.value != 0) {
        return dword_array_;
    }
    // Sirit caches type declarations: two TypeRuntimeArray u32 calls return the same id, and
    // decorating it twice is invalid SPIR-V ("decorated with ArrayStride multiple times").
    const Sirit::Id array = module_.TypeRuntimeArray(T(Basic::U32));
    module_.Decorate(array, spv::Decoration::ArrayStride, 4u);
    dword_array_ = array;
    return dword_array_;
}

Sirit::Id Builder::BufferStruct() {
    if (buffer_struct_.value != 0) {
        return buffer_struct_;
    }
    const Sirit::Id array = DwordRuntimeArray();
    buffer_struct_ = module_.TypeStruct(std::span<const Sirit::Id>({array}));
    module_.Decorate(buffer_struct_, spv::Decoration::Block);
    module_.MemberDecorate(buffer_struct_, 0u, spv::Decoration::Offset, 0u);
    return buffer_struct_;
}

Sirit::Id Builder::BufferElementStruct(u32 bytes) {
    Sirit::Id& cached = bytes == 1 ? buffer_byte_struct_ : buffer_half_struct_;
    if (cached.value != 0) {
        return cached;
    }
    // Same binding, element width of the store: a byte store must write one byte, not a dword
    // read-modify-write (the lanes of one wave address the four bytes of a dword independently,
    // and a plain load/store pair loses their stores; the old backend writes through this view).
    const Sirit::Id element = T(bytes == 1 ? Basic::U8 : Basic::U16);
    // An 8/16-bit view of a storage buffer needs the storage capability on top of Int8/Int16
    // (the old backend's DefineBuffer declares the same pair for every module).
    module_.AddCapability(bytes == 1 ? spv::Capability::StorageBuffer8BitAccess
                                     : spv::Capability::StorageBuffer16BitAccess);
    module_.AddExtension(bytes == 1 ? "SPV_KHR_8bit_storage" : "SPV_KHR_16bit_storage");
    const Sirit::Id array = module_.TypeRuntimeArray(element);
    module_.Decorate(array, spv::Decoration::ArrayStride, bytes);
    cached = module_.TypeStruct(std::span<const Sirit::Id>({array}));
    module_.Decorate(cached, spv::Decoration::Block);
    module_.MemberDecorate(cached, 0u, spv::Decoration::Offset, 0u);
    return cached;
}

Sirit::Id Builder::BufferElementVar(u32 slot, u32 bytes) {
    std::vector<Sirit::Id>& vars = bytes == 1 ? buffer_byte_vars_ : buffer_half_vars_;
    if (slot >= vars.size()) {
        return {};
    }
    if (vars[slot].value != 0) {
        return vars[slot];
    }
    const Sirit::Id block = BufferElementStruct(bytes);
    const Sirit::Id pointer = Ptr(spv::StorageClass::StorageBuffer, block);
    const Sirit::Id var = module_.AddGlobalVariable(pointer, spv::StorageClass::StorageBuffer);
    module_.Name(var, "resource_" + std::to_string(slot) + (bytes == 1 ? "_u8" : "_u16"));
    const u32 set = slot < resources_.size() ? resources_[slot].descriptor_set : 0u;
    const u32 binding =
        slot < resources_.size() && resources_[slot].binding != 0
            ? resources_[slot].binding
            : stage_interface_.resource_binding_base + slot;
    module_.Decorate(var, spv::Decoration::DescriptorSet, set);
    module_.Decorate(var, spv::Decoration::Binding, binding);
    vars[slot] = var;
    return var;
}

Sirit::Id Builder::ConstantVar(u32 root) {
    const u32 key = root == 0xFFFFFFFFu ? 256u : root;
    if (const auto it = constant_vars_.find(key); it != constant_vars_.end()) {
        return it->second;
    }
    const Sirit::Id block = BufferStruct();
    const Sirit::Id pointer = Ptr(spv::StorageClass::StorageBuffer, block);
    const Sirit::Id var = module_.AddGlobalVariable(pointer, spv::StorageClass::StorageBuffer);
    module_.Name(var, "constant_table_" + std::to_string(key));
    module_.Decorate(var, spv::Decoration::DescriptorSet, 0u);
    module_.Decorate(var, spv::Decoration::Binding,
                     stage_interface_.constant_table_binding_base + key);
    if (readonly_ssbo_decor_) {
        module_.Decorate(var, spv::Decoration::NonWritable);
        module_.Decorate(var, spv::Decoration::Restrict);
    }
    constant_vars_.emplace(key, var);
    return var;
}

u32 Builder::ConstantRoot(u32 value) {
    for (u32 guard = 0; guard < 32 && value != Ir::NoValue; ++guard) {
        if (value >= program_.values.size()) {
            break;
        }
        const Ir::ValueInfo& info = program_.Value(value);
        if (info.kind == Ir::ValueKind::Entry) {
            u16 idx = 0;
            if (info.var != Ir::NoVar && program_.reg_model != nullptr &&
                program_.reg_model->IsUniformReg(u16(info.var), idx)) {
                return idx;
            }
            break;
        }
        if (info.kind != Ir::ValueKind::Inst || info.block == Ir::NoBlock) {
            break;
        }
        const Ir::Inst& inst = program_.blocks[info.block].insts[info.index];
        if (inst.op != Ir::Op::Make64 && inst.op != Ir::Op::Copy &&
            inst.op != Ir::Op::Bitcast && inst.op != Ir::Op::Lo32) {
            break;
        }
        const auto args = program_.Args(inst);
        if (args.empty()) {
            break;
        }
        value = args[0];
    }
    return 0xFFFFFFFFu;
}

Sirit::Id Builder::FallbackBuffer(u32 root) {
    const u32 key = root == 0xFFFFFFFFu ? 256u : root;
    if (const auto it = fallback_buffers_.find(key); it != fallback_buffers_.end()) {
        return it->second;
    }
    const Sirit::Id block = BufferStruct();
    const Sirit::Id pointer = Ptr(spv::StorageClass::StorageBuffer, block);
    const Sirit::Id var = module_.AddGlobalVariable(pointer, spv::StorageClass::StorageBuffer);
    module_.Name(var, "dynamic_buffer_" + std::to_string(key));
    module_.Decorate(var, spv::Decoration::DescriptorSet, 0u);
    module_.Decorate(var, spv::Decoration::Binding, 32768u + key);
    fallback_buffers_.emplace(key, var);
    return var;
}

Sirit::Id Builder::FallbackImage(u32 root) {
    const u32 key = root == 0xFFFFFFFFu ? 256u : root;
    if (const auto it = fallback_images_.find(key); it != fallback_images_.end()) {
        return it->second;
    }
    // Depth = 1 keeps the dummy usable for both ordinary sampling and the Dref forms, which
    // require a depth image type. EmitImage must declare the loaded type identically.
    const Sirit::Id image_type = module_.TypeImage(
        T(Basic::F32), spv::Dim::Dim2D, 1, false, false, 1, spv::ImageFormat::Unknown);
    const Sirit::Id pointer = Ptr(spv::StorageClass::UniformConstant, image_type);
    const Sirit::Id var = module_.AddGlobalVariable(pointer, spv::StorageClass::UniformConstant);
    module_.Name(var, "dynamic_image_" + std::to_string(key));
    module_.Decorate(var, spv::Decoration::DescriptorSet, 0u);
    module_.Decorate(var, spv::Decoration::Binding, 33024u + key);
    fallback_images_.emplace(key, var);
    return var;
}

Sirit::Id Builder::FallbackSampler(u32 root) {
    const u32 key = root == 0xFFFFFFFFu ? 256u : root;
    if (const auto it = fallback_samplers_.find(key); it != fallback_samplers_.end()) {
        return it->second;
    }
    const Sirit::Id sampler_type = module_.TypeSampler();
    const Sirit::Id pointer = Ptr(spv::StorageClass::UniformConstant, sampler_type);
    const Sirit::Id var = module_.AddGlobalVariable(pointer, spv::StorageClass::UniformConstant);
    module_.Name(var, "dynamic_sampler_" + std::to_string(key));
    module_.Decorate(var, spv::Decoration::DescriptorSet, 0u);
    module_.Decorate(var, spv::Decoration::Binding, 33280u + key);
    fallback_samplers_.emplace(key, var);
    return var;
}

u32 Builder::DescriptorRoot(const Ir::Inst& inst, const Ir::MemInfo& mem) {
    const auto args = program_.Args(inst);
    if (mem.resource_arg == Ir::NoArg || mem.resource_arg >= args.size()) {
        return 0xFFFFFFFFu;
    }
    return ConstantRoot(args[mem.resource_arg]);
}

Sirit::Id Builder::BufferForMem(const Ir::Inst& inst, const Ir::MemInfo& mem) {
    const u32 slot = MemSlot(inst);
    if (slot != Core::NoResourceSlot) {
        return BufferVar(slot);
    }
    return FallbackBuffer(DescriptorRoot(inst, mem));
}

Sirit::Id Builder::BufferVar(u32 slot) {
    if (slot >= buffer_vars_.size()) {
        return {};
    }
    if (buffer_vars_[slot].value != 0) {
        return buffer_vars_[slot];
    }
    const Sirit::Id block = BufferStruct();
    const Sirit::Id pointer = Ptr(spv::StorageClass::StorageBuffer, block);
    const Sirit::Id var = module_.AddGlobalVariable(pointer, spv::StorageClass::StorageBuffer);
    module_.Name(var, "resource_" + std::to_string(slot));
    const u32 set = slot < resources_.size() ? resources_[slot].descriptor_set : 0u;
    const u32 binding =
        slot < resources_.size() && resources_[slot].binding != 0
            ? resources_[slot].binding
            : stage_interface_.resource_binding_base + slot;
    module_.Decorate(var, spv::Decoration::DescriptorSet, set);
    module_.Decorate(var, spv::Decoration::Binding, binding);
    if (readonly_ssbo_decor_ && slot < resources_.size() &&
        (resources_[slot].kind == Core::ResourceKind::Buffer ||
         resources_[slot].kind == Core::ResourceKind::Constant) &&
        (resources_[slot].usage_mask &
         (Core::UsageWrite | Core::UsageStore | Core::UsageAtomic)) == 0 &&
        (slot >= buffer_written_.size() || buffer_written_[slot] == 0)) {
        module_.Decorate(var, spv::Decoration::NonWritable);
    }
    buffer_vars_[slot] = var;
    return var;
}

u32 Builder::BufferOrdinal(u32 slot) const {
    if (slot < resources_.size() && resources_[slot].kind == Core::ResourceKind::Buffer) {
        return resources_[slot].buffer_ordinal;
    }
    u32 ordinal = 0;
    for (u32 i = 0; i < slot && i < resources_.size(); ++i) {
        if (resources_[i].kind == Core::ResourceKind::Buffer) {
            ++ordinal;
        }
    }
    return ordinal;
}

u32 Builder::TableBufferIndex(u32 slot) const {
    if (slot >= resources_.size()) {
        return stage_interface_.table.total_buffers;
    }
    if (resources_[slot].table_buffer_index != 0 || stage_interface_.table.stage_base_entry == 0) {
        return resources_[slot].table_buffer_index;
    }
    return stage_interface_.table.stage_base_entry + BufferOrdinal(slot);
}

Sirit::Id Builder::UserDataVar() {
    uses_flat_ud_ = true;
    if (user_data_var_.value != 0) {
        return user_data_var_;
    }
    user_data_struct_ = BufferStruct();
    const Sirit::Id pointer = Ptr(spv::StorageClass::StorageBuffer, user_data_struct_);
    user_data_var_ = module_.AddGlobalVariable(pointer, spv::StorageClass::StorageBuffer);
    module_.Name(user_data_var_, "user_data");
    module_.Decorate(user_data_var_, spv::Decoration::DescriptorSet, 0u);
    module_.Decorate(user_data_var_, spv::Decoration::Binding, user_data_binding_);
    if (readonly_ssbo_decor_) {
        module_.Decorate(user_data_var_, spv::Decoration::NonWritable);
        module_.Decorate(user_data_var_, spv::Decoration::Restrict);
    }
    return user_data_var_;
}

Sirit::Id Builder::BufferForMemElements(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                        u32 bytes) {
    const u32 slot = MemSlot(inst);
    if (slot != Core::NoResourceSlot) {
        return BufferElementVar(slot, bytes);
    }
    const u32 key = DescriptorRoot(inst, mem);
    std::unordered_map<u32, Sirit::Id>& aliases =
        bytes == 1 ? fallback_byte_buffers_ : fallback_half_buffers_;
    const auto it = aliases.find(key);
    if (it != aliases.end()) {
        return it->second;
    }
    const Sirit::Id block = BufferElementStruct(bytes);
    const Sirit::Id pointer = Ptr(spv::StorageClass::StorageBuffer, block);
    const Sirit::Id var = module_.AddGlobalVariable(pointer, spv::StorageClass::StorageBuffer);
    module_.Name(var, std::string(bytes == 1 ? "dynamic_byte_" : "dynamic_half_") +
                          std::to_string(key));
    module_.Decorate(var, spv::Decoration::DescriptorSet, 0u);
    module_.Decorate(var, spv::Decoration::Binding, 32768u + key);
    aliases.emplace(key, var);
    return var;
}

Sirit::Id Builder::ImageSampledType(const Core::ResourceBindingDesc* resource) {
    if (resource == nullptr) {
        return T(Basic::F32);
    }
    switch (resource->sample_class) {
    case Core::SampleClass::UInt:
        return T(Basic::U32);
    case Core::SampleClass::SInt:
        return T(Basic::I32);
    case Core::SampleClass::Float:
        break;
    }
    return T(Basic::F32);
}

Sirit::Id Builder::ImageResultBits(Sirit::Id value, const Core::ResourceBindingDesc* resource) {
    if (resource != nullptr && resource->num_conversion != Core::NumberConversion::None) {
        const Sirit::Id converted =
            resource->num_conversion == Core::NumberConversion::SrgbToNorm
                ? DegammaChannel(AsF32(value))
                : ReadComponentConversion(value, resource->num_conversion);
        return module_.OpBitcast(T(Basic::U32), converted);
    }
    if (resource == nullptr || resource->sample_class == Core::SampleClass::Float ||
        resource->sample_class == Core::SampleClass::UInt) {
        return resource != nullptr && resource->sample_class == Core::SampleClass::UInt
                   ? value
                   : module_.OpBitcast(T(Basic::U32), value);
    }
    return module_.OpBitcast(T(Basic::U32), value);
}

Sirit::Id Builder::ImageType(const Core::ResourceBindingDesc& resource) {
    const bool storage = IsStorageImageUsage(resource);
    const bool arrayed =
        resource.arrayed || (resource.usage_mask & Core::UsageArray) != 0;
    spv::Dim dim = spv::Dim::Dim2D;
    dim = resource.dim == Core::ImageDim::Dim1D   ? spv::Dim::Dim1D
          : resource.dim == Core::ImageDim::Dim3D ? spv::Dim::Dim3D
                                                  : spv::Dim::Dim2D;
    const u32 depth = !storage && dim == spv::Dim::Dim2D &&
                              (resource.usage_mask & Core::UsageCompare) != 0
                          ? 1u
                          : 0u;
    if (dim == spv::Dim::Dim1D) {
        module_.AddCapability(storage ? spv::Capability::Image1D : spv::Capability::Sampled1D);
    }
    return module_.TypeImage(ImageSampledType(&resource), dim, depth, arrayed, false,
                             storage ? 2 : 1, DeclaredImageFormat(&resource));
}

Sirit::Id Builder::ImageVar(u32 slot) {
    if (slot >= image_vars_.size()) {
        return {};
    }
    if (image_vars_[slot].value != 0) {
        return image_vars_[slot];
    }
    const Core::ResourceBindingDesc& resource = resources_[slot];
    const Sirit::Id image_type = ImageType(resource);
    const Sirit::Id pointer = Ptr(spv::StorageClass::UniformConstant, image_type);
    const Sirit::Id var = module_.AddGlobalVariable(pointer, spv::StorageClass::UniformConstant);
    module_.Name(var, "image_" + std::to_string(slot));
    module_.Decorate(var, spv::Decoration::DescriptorSet, resource.descriptor_set);
    const u32 binding = resource.binding != 0 ? resource.binding
                                              : stage_interface_.resource_binding_base + slot;
    module_.Decorate(var, spv::Decoration::Binding, binding);
    image_vars_[slot] = var;
    image_storage_[slot] = IsStorageImageUsage(resource) ? 1 : 0;
    return var;
}

Sirit::Id Builder::SamplerVar(u32 slot) {
    if (slot >= sampler_vars_.size()) {
        return {};
    }
    if (sampler_vars_[slot].value != 0) {
        return sampler_vars_[slot];
    }
    const Core::ResourceBindingDesc& resource = resources_[slot];
    const Sirit::Id sampler_type = module_.TypeSampler();
    const Sirit::Id pointer = Ptr(spv::StorageClass::UniformConstant, sampler_type);
    const Sirit::Id var = module_.AddGlobalVariable(pointer, spv::StorageClass::UniformConstant);
    module_.Name(var, "sampler_" + std::to_string(slot));
    module_.Decorate(var, spv::Decoration::DescriptorSet, resource.descriptor_set);
    const u32 binding = resource.binding != 0 ? resource.binding
                                              : stage_interface_.resource_binding_base + slot;
    module_.Decorate(var, spv::Decoration::Binding, binding);
    sampler_vars_[slot] = var;
    return var;
}

u32 Builder::BindlessOrdinal(u32 slot, Core::ResourceKind kind) const {
    u32 ordinal = 0;
    for (u32 i = 0; i < slot && i < resources_.size(); ++i) {
        if (resources_[i].kind == kind) {
            ++ordinal;
        }
    }
    return ordinal;
}

Sirit::Id Builder::BindlessImageArray(Core::BindlessImageClass kind, Sirit::Id element) {
    Sirit::Id& cached = bindless_images_var_[u32(kind)];
    if (cached.value != 0) {
        return cached;
    }
    module_.AddExtension("SPV_EXT_descriptor_indexing");
    module_.AddCapability(spv::Capability::ShaderNonUniform);
    module_.AddCapability(spv::Capability::SampledImageArrayDynamicIndexing);
    module_.AddCapability(spv::Capability::SampledImageArrayNonUniformIndexing);
    const u32 length = stage_interface_.bindless.image_capacities[u32(kind)];
    const Sirit::Id array = module_.TypeArray(element, ConstU32(length));
    const Sirit::Id pointer = Ptr(spv::StorageClass::UniformConstant, array);
    const Sirit::Id var = module_.AddGlobalVariable(pointer, spv::StorageClass::UniformConstant);
    module_.Name(var, "bindless_images_" + std::to_string(u32(kind)));
    module_.Decorate(var, spv::Decoration::DescriptorSet, stage_interface_.bindless.set);
    module_.Decorate(var, spv::Decoration::Binding,
                     stage_interface_.bindless.image_bindings[u32(kind)]);
    cached = var;
    return var;
}

Sirit::Id Builder::BindlessSamplerArray(Sirit::Id element) {
    if (bindless_samplers_var_.value != 0) {
        return bindless_samplers_var_;
    }
    module_.AddExtension("SPV_EXT_descriptor_indexing");
    module_.AddCapability(spv::Capability::ShaderNonUniform);
    module_.AddCapability(spv::Capability::SampledImageArrayDynamicIndexing);
    module_.AddCapability(spv::Capability::SampledImageArrayNonUniformIndexing);
    const Sirit::Id array =
        module_.TypeArray(element, ConstU32(stage_interface_.bindless.sampler_capacity));
    const Sirit::Id pointer = Ptr(spv::StorageClass::UniformConstant, array);
    const Sirit::Id var = module_.AddGlobalVariable(pointer, spv::StorageClass::UniformConstant);
    module_.Name(var, "bindless_samplers");
    module_.Decorate(var, spv::Decoration::DescriptorSet, stage_interface_.bindless.set);
    module_.Decorate(var, spv::Decoration::Binding,
                     stage_interface_.bindless.sampler_binding);
    bindless_samplers_var_ = var;
    return var;
}

Sirit::Id Builder::BindlessIndex(bool image, u32 ordinal) {
    const u32 member = table_ ? (image ? 1u : 2u) : (image ? 8u : 9u);
    const Sirit::Id pointer = module_.OpAccessChain(
        Ptr(spv::StorageClass::PushConstant, T(Basic::U32)), PushData(), ConstU32(member),
        ConstU32(ordinal));
    const Sirit::Id index = module_.OpLoad(T(Basic::U32), pointer);
    if (!uniform_bindless_push_) {
        module_.Decorate(index, spv::Decoration::NonUniform);
    }
    return index;
}

Sirit::Id Builder::LoadImage(const Ir::Inst& inst, const Ir::MemInfo& mem, u32 slot,
                             Sirit::Id image_type) {
    if (custom_emitter_ != nullptr) {
        Sirit::Id custom{};
        if (custom_emitter_->TryLoadImage(*this, inst, mem, slot, image_type, custom)) {
            return custom;
        }
    }
    const Core::ResourceBindingDesc& resource = resources_[slot];
    if (bindless_ && resource.bindless_eligible &&
        resource.bindless_class != Core::BindlessImageClass::Count) {
        const u32 ordinal = BindlessOrdinal(slot, Core::ResourceKind::Image);
        if (ordinal >= stage_interface_.bindless.image_count) {
            return {};
        }
        const Sirit::Id array = BindlessImageArray(resource.bindless_class, image_type);
        const Sirit::Id pointer = Ptr(spv::StorageClass::UniformConstant, image_type);
        const Sirit::Id element =
            module_.OpAccessChain(pointer, array, BindlessIndex(true, ordinal));
        return module_.OpLoad(image_type, element);
    }
    return module_.OpLoad(image_type, ImageVar(slot));
}

Sirit::Id Builder::LoadSampler(const Ir::Inst& inst, const Ir::MemInfo& mem, u32 slot) {
    if (custom_emitter_ != nullptr) {
        Sirit::Id custom{};
        if (custom_emitter_->TryLoadSampler(*this, inst, mem, slot, custom)) {
            return custom;
        }
    }
    if (bindless_) {
        const u32 ordinal = BindlessOrdinal(slot, Core::ResourceKind::Sampler);
        if (ordinal >= stage_interface_.bindless.sampler_count) {
            return {};
        }
        const Sirit::Id sampler_type = module_.TypeSampler();
        const Sirit::Id array = BindlessSamplerArray(sampler_type);
        const Sirit::Id element = module_.OpAccessChain(
            Ptr(spv::StorageClass::UniformConstant, sampler_type), array,
            BindlessIndex(false, ordinal));
        return module_.OpLoad(sampler_type, element);
    }
    return module_.OpLoad(module_.TypeSampler(), SamplerVar(slot));
}

bool Builder::DeclareResources() {
    buffer_vars_.assign(resources_.size(), {});
    buffer_written_.assign(resources_.size(), 0);
    for (const Ir::Block& block : program_.blocks) {
        for (const Ir::Inst& inst : block.insts) {
            if (inst.op == Ir::Op::BufferStore || inst.op == Ir::Op::BufferAtomic ||
                inst.op == Ir::Op::DataAppend || inst.op == Ir::Op::DataConsume) {
                const u32 slot = MemSlot(inst);
                if (slot < buffer_written_.size()) {
                    buffer_written_[slot] = 1;
                }
            }
        }
    }
    buffer_byte_vars_.assign(resources_.size(), {});
    buffer_half_vars_.assign(resources_.size(), {});
    image_vars_.assign(resources_.size(), {});
    sampler_vars_.assign(resources_.size(), {});
    image_storage_.assign(resources_.size(), 0);
    if (bindless_) {
        u32 images = 0;
        u32 samplers = 0;
        std::array<Sirit::Id, size_t(Core::BindlessImageClass::Count)> first_image_type{};
        for (const auto& resource : resources_) {
            if (resource.kind == Core::ResourceKind::Image) {
                ++images;
                if (!resource.bindless_eligible ||
                    resource.bindless_class == Core::BindlessImageClass::Count) {
                    continue;
                }
                const Sirit::Id type = ImageType(resource);
                Sirit::Id& first = first_image_type[u32(resource.bindless_class)];
                if (first.value == 0) {
                    first = type;
                } else if (type.value != first.value) {
                    return Fail("bindless_type", "image types differ within one array");
                }
            } else if (resource.kind == Core::ResourceKind::Sampler) {
                ++samplers;
            }
        }
        if (images != stage_interface_.bindless.image_count ||
            samplers != stage_interface_.bindless.sampler_count) {
            return Fail("bindless_count", "plan counts differ");
        }
    }
    return true;
}

} // namespace GcnV2::Spirv
