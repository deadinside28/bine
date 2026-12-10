// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bbport translator v2, step 5: the shader interface. Vertex VGPR entry values are the fetch
// shader's attributes (location = the fetch attribute's semantic, the old backend's vertex input
// state) or the old prologue's vertex/instance ids; fragment VINTRP attributes are
// location = attribute vectors decorated with the qualifier their P2 VGPR or flat MOV names
// (smooth/no-perspective, centroid/sample, flat). EXP targets become gl_Position,
// gl_FragDepth or numbered color/parameter outputs.
#include <algorithm>
#include <array>
#include <bit>
#include <utility>

#include "shader/v2/inject.h"
#include "shader/v2/host.h"
#include "shader/v2/spirv/spirv_builder.h"

namespace GcnV2::Spirv {

Sirit::Id Builder::VertexInputVar(u32 vgpr) {
    const u32 location = vgpr / 4;
    if (const auto it = vertex_inputs_.find(location); it != vertex_inputs_.end()) {
        return it->second;
    }
    const Sirit::Id type = Vec(T(Basic::F32), 4);
    const Sirit::Id pointer = Ptr(spv::StorageClass::Input, type);
    const Sirit::Id var = module_.AddGlobalVariable(pointer, spv::StorageClass::Input);
    module_.Name(var, "attribute_" + std::to_string(location));
    module_.Decorate(var, spv::Decoration::Location, location);
    vertex_inputs_.emplace(location, var);
    AddInterface(var);
    return var;
}

Sirit::Id Builder::InterpInputVar(u32 location, InterpPrimary primary, InterpAux aux) {
    if (const auto it = interp_inputs_.find(location); it != interp_inputs_.end()) {
        const auto qualifier = interp_input_qualifiers_.find(location);
        if (qualifier != interp_input_qualifiers_.end() &&
            (qualifier->second.first != primary || qualifier->second.second != aux)) {
            // One SPIR-V input variable per Location: two readers that ask for different
            // decorations cannot both be named by this interface.
            Fail("interp_location_conflict", std::to_string(location));
        }
        return it->second;
    }
    const u32 declared =
        location + (stage_interface_.clip_distance_emulation ? 1u : 0u);
    if (declared >= 32) {
        Fail("interp_location", std::to_string(location));
        return Sirit::Id{};
    }
    if (table_draw_id_ && declared == stage_interface_.table.row_location) {
        Fail("table_row_location", std::to_string(location));
        return Sirit::Id{};
    }
    const Sirit::Id value_type = Vec(T(Basic::F32), 4);
    const bool per_vertex = primary == InterpPrimary::PerVertex;
    const Sirit::Id type =
        per_vertex ? module_.TypeArray(value_type, ConstU32(3u)) : value_type;
    const Sirit::Id pointer = Ptr(spv::StorageClass::Input, type);
    const Sirit::Id var = module_.AddGlobalVariable(pointer, spv::StorageClass::Input);
    module_.Name(var, "param_in_" + std::to_string(declared));
    module_.Decorate(var, spv::Decoration::Location, declared);
    if (per_vertex) {
        if (stage_interface_.barycentrics == Core::BarycentricExt::Amd) {
            module_.AddExtension("SPV_AMD_shader_explicit_vertex_parameter");
            module_.Decorate(var, spv::Decoration::ExplicitInterpAMD);
        } else {
            module_.AddExtension("SPV_KHR_fragment_shader_barycentric");
            module_.AddCapability(spv::Capability::FragmentBarycentricKHR);
            module_.Decorate(var, spv::Decoration::PerVertexKHR);
        }
    } else if (primary == InterpPrimary::NoPerspective) {
        module_.Decorate(var, spv::Decoration::NoPerspective);
    } else if (primary == InterpPrimary::Flat) {
        module_.Decorate(var, spv::Decoration::Flat);
    }
    if (aux == InterpAux::Centroid) {
        module_.Decorate(var, spv::Decoration::Centroid);
    } else if (aux == InterpAux::Sample) {
        // The Sample decoration is what asks the driver for per-sample interpolation; the
        // validator rejects it without SampleRateShading (a fragment input, so no other use
        // adds the capability).
        module_.AddCapability(spv::Capability::SampleRateShading);
        module_.Decorate(var, spv::Decoration::Sample);
    }
    interp_input_qualifiers_.emplace(location, std::make_pair(primary, aux));
    interp_inputs_.emplace(location, var);
    AddInterface(var);
    return var;
}

namespace {

[[nodiscard]] u32 GeomInputVerticesCount(Core::GeomInputPrim prim) noexcept {
    switch (prim) {
    case Core::GeomInputPrim::Points:
        return 1;
    case Core::GeomInputPrim::Lines:
        return 2;
    case Core::GeomInputPrim::LinesAdjacency:
        return 4;
    case Core::GeomInputPrim::Triangles:
        return 3;
    case Core::GeomInputPrim::TrianglesAdjacency:
        return 6;
    }
    return 3;
}

} // namespace

bool Builder::EmitFragmentClipDistances() {
    if (stage_ != Core::ShaderStage::Fragment || !stage_interface_.clip_distance_emulation) {
        return true;
    }
    const Sirit::Id f32 = T(Basic::F32);
    const Sirit::Id vec4 = Vec(f32, 4);
    const Sirit::Id var = module_.AddGlobalVariable(Ptr(spv::StorageClass::Input, vec4),
                                                   spv::StorageClass::Input);
    module_.Name(var, "cldist_attr0");
    module_.Decorate(var, spv::Decoration::Location, 0u);
    AddInterface(var);
    const Sirit::Id value = module_.OpLoad(vec4, var);
    module_.AddExtension("SPV_EXT_demote_to_helper_invocation");
    module_.AddCapability(spv::Capability::DemoteToHelperInvocation);
    const Sirit::Id zero = ConstF32(0.0f);
    Sirit::Id outside{};
    for (u32 component = 0; component < Core::EmulatedClipDistanceCount; ++component) {
        const Sirit::Id distance = module_.OpCompositeExtract(f32, value, component);
        const Sirit::Id beyond = module_.OpFOrdLessThan(T(Basic::Bool), distance, zero);
        outside = outside.value == 0
                      ? beyond
                      : module_.OpLogicalOr(T(Basic::Bool), outside, beyond);
    }
    const Sirit::Id outside_label{module_.OpLabel()};
    const Sirit::Id merge_label{module_.OpLabel()};
    module_.OpSelectionMerge(merge_label, spv::SelectionControlMask::MaskNone);
    module_.OpBranchConditional(outside, outside_label, merge_label);
    AddLabel(outside_label);
    module_.OpDemoteToHelperInvocationEXT();
    module_.OpBranch(merge_label);
    AddLabel(merge_label);
    return true;
}

Sirit::Id Builder::FragmentBuiltin(spv::BuiltIn builtin, Sirit::Id type) {
    if (const auto it = fragment_builtin_vars_.find(u32(builtin));
        it != fragment_builtin_vars_.end()) {
        return it->second;
    }
    switch (builtin) {
    case spv::BuiltIn::BaryCoordSmoothAMD:
    case spv::BuiltIn::BaryCoordSmoothCentroidAMD:
    case spv::BuiltIn::BaryCoordSmoothSampleAMD:
    case spv::BuiltIn::BaryCoordNoPerspAMD:
    case spv::BuiltIn::BaryCoordNoPerspCentroidAMD:
    case spv::BuiltIn::BaryCoordNoPerspSampleAMD:
    case spv::BuiltIn::BaryCoordPullModelAMD:
        module_.AddExtension("SPV_AMD_shader_explicit_vertex_parameter");
        break;
    case spv::BuiltIn::BaryCoordKHR:
    case spv::BuiltIn::BaryCoordNoPerspKHR:
        module_.AddExtension("SPV_KHR_fragment_shader_barycentric");
        module_.AddCapability(spv::Capability::FragmentBarycentricKHR);
        break;
    case spv::BuiltIn::SampleId:
    case spv::BuiltIn::SampleMask:
        module_.AddCapability(spv::Capability::SampleRateShading);
        break;
    case spv::BuiltIn::Layer:
        module_.AddCapability(spv::Capability::Geometry);
        break;
    default:
        break;
    }
    const Sirit::Id pointer = Ptr(spv::StorageClass::Input, type);
    const Sirit::Id var = module_.AddGlobalVariable(pointer, spv::StorageClass::Input);
    switch (builtin) {
    case spv::BuiltIn::FragCoord:
        module_.Name(var, "gl_FragCoord");
        break;
    case spv::BuiltIn::FrontFacing:
        module_.Name(var, "gl_FrontFacing");
        break;
    case spv::BuiltIn::Layer:
        module_.Name(var, "gl_Layer");
        break;
    case spv::BuiltIn::SampleId:
        module_.Name(var, "gl_SampleID");
        break;
    case spv::BuiltIn::SampleMask:
        module_.Name(var, "gl_SampleMaskIn");
        break;
    case spv::BuiltIn::HelperInvocation:
        module_.Name(var, "gl_HelperInvocation");
        break;
    default:
        module_.Name(var, "fs_builtin");
        break;
    }
    module_.Decorate(var, spv::Decoration::BuiltIn, builtin);
    if (builtin == spv::BuiltIn::Layer || builtin == spv::BuiltIn::SampleId) {
        module_.Decorate(var, spv::Decoration::Flat);
    }
    AddInterface(var);
    fragment_builtin_vars_.emplace(u32(builtin), var);
    return var;
}

Sirit::Id Builder::PerVertexInputF32(u32 attr, u32 component, u32 vertex) {
    if (attr >= stage_interface_.inputs.size() || component >= 4 || vertex >= 3) {
        Fail("interp_attr", std::to_string(attr));
        return Undef(T(Basic::F32));
    }
    const Sirit::Id var = InterpInputVar(stage_interface_.inputs[attr].location,
                                         InterpPrimary::PerVertex, InterpAux::None);
    if (var.value == 0) {
        return Undef(T(Basic::F32));
    }
    const Sirit::Id pointer = module_.OpAccessChain(
        Ptr(spv::StorageClass::Input, T(Basic::F32)), var, ConstU32(vertex),
        ConstU32(component));
    return NoteType(module_.OpLoad(T(Basic::F32), pointer), T(Basic::F32));
}

Sirit::Id Builder::FragCoordComponent(u32 component) {
    const Sirit::Id var = FragmentBuiltin(spv::BuiltIn::FragCoord, Vec(T(Basic::F32), 4));
    const Sirit::Id pointer =
        module_.OpAccessChain(Ptr(spv::StorageClass::Input, T(Basic::F32)), var,
                              ConstU32(component));
    const Sirit::Id value = NoteType(module_.OpLoad(T(Basic::F32), pointer), T(Basic::F32));
    if (component >= 2) {
        return value;
    }
    Sirit::Id packed{};
    if (custom_emitter_ != nullptr && custom_emitter_->TryReadPushWord(*this, 7u, packed)) {
    } else if (table_) {
        packed = TableWord(stage_interface_.table.push_dwords - 1u);
    } else {
        packed = module_.OpLoad(
            T(Basic::U32),
            module_.OpAccessChain(Ptr(spv::StorageClass::PushConstant, T(Basic::U32)),
                                  PushData(), ConstU32(7u)));
    }
    const Sirit::Id dimension =
        component == 0
            ? module_.OpBitwiseAnd(T(Basic::U32), packed, ConstU32(0xFFFFu))
            : module_.OpShiftRightLogical(T(Basic::U32), packed, ConstU32(16u));
    const Sirit::Id native = ConstU32(component == 0 ? stage_interface_.native_width
                                                     : stage_interface_.native_height);
    const Sirit::Id safe = module_.OpSelect(
        T(Basic::U32), module_.OpIEqual(T(Basic::Bool), dimension, ConstU32(0u)), native,
        dimension);
    const Sirit::Id scale = module_.OpFDiv(
        T(Basic::F32), module_.OpConvertUToF(T(Basic::F32), native),
        module_.OpConvertUToF(T(Basic::F32), safe));
    return NoteType(module_.OpFMul(T(Basic::F32), value, scale), T(Basic::F32));
}

Sirit::Id Builder::GlInVar() {
    if (gl_in_var_.value != 0) {
        return gl_in_var_;
    }
    const u32 input_vertices = GeomInputVerticesCount(stage_interface_.geom_in_primitive);
    const Sirit::Id vec4 = Vec(T(Basic::F32), 4);
    const Sirit::Id per_vertex = module_.TypeStruct(std::span<const Sirit::Id>(&vec4, 1));
    module_.Name(per_vertex, "gl_PerVertex");
    module_.MemberDecorate(per_vertex, 0, spv::Decoration::BuiltIn,
                           static_cast<u32>(spv::BuiltIn::Position));
    const Sirit::Id array = module_.TypeArray(per_vertex, ConstU32(input_vertices));
    gl_in_var_ = module_.AddGlobalVariable(Ptr(spv::StorageClass::Input, array),
                                          spv::StorageClass::Input);
    module_.Name(gl_in_var_, "gl_in");
    AddInterface(gl_in_var_);
    return gl_in_var_;
}

Sirit::Id Builder::GeometryInputVar(u32 location) {
    if (const auto it = geometry_inputs_.find(location); it != geometry_inputs_.end()) {
        return it->second;
    }
    const u32 input_vertices = GeomInputVerticesCount(stage_interface_.geom_in_primitive);
    const Sirit::Id type =
        module_.TypeArray(Vec(T(Basic::F32), 4), ConstU32(input_vertices));
    const Sirit::Id var =
        module_.AddGlobalVariable(Ptr(spv::StorageClass::Input, type), spv::StorageClass::Input);
    module_.Name(var, "gs_in_param_" + std::to_string(location));
    module_.Decorate(var, spv::Decoration::Location, location);
    geometry_inputs_.emplace(location, var);
    AddInterface(var);
    return var;
}

Sirit::Id Builder::GeometryInputComponent(u32 location, Sirit::Id vertex, u32 component) {
    const Sirit::Id array = GeometryInputVar(location);
    const Sirit::Id element = module_.OpAccessChain(
        Ptr(spv::StorageClass::Input, Vec(T(Basic::F32), 4)), array, vertex);
    const Sirit::Id pointer = module_.OpAccessChain(
        Ptr(spv::StorageClass::Input, T(Basic::F32)), element, ConstU32(component));
    return NoteType(module_.OpBitcast(T(Basic::U32), module_.OpLoad(T(Basic::F32), pointer)),
                    T(Basic::U32));
}

Sirit::Id Builder::GeometryPosition(Sirit::Id vertex, u32 component) {
    const Sirit::Id array = GlInVar();
    const Sirit::Id element = module_.OpAccessChain(
        Ptr(spv::StorageClass::Input, Vec(T(Basic::F32), 4)), array, vertex, ConstU32(0));
    const Sirit::Id pointer = module_.OpAccessChain(
        Ptr(spv::StorageClass::Input, T(Basic::F32)), element, ConstU32(component));
    return NoteType(module_.OpBitcast(T(Basic::U32), module_.OpLoad(T(Basic::F32), pointer)),
                    T(Basic::U32));
}

Sirit::Id Builder::VertexOutput(u32 location) {
    return VertexOutputAt(location, stage_interface_.clip_distance_emulation);
}

Sirit::Id Builder::VertexOutputAt(u32 location, bool shift) {
    const u32 declared = location + (shift ? 1u : 0u);
    if (declared >= 32) {
        Fail("vertex_output_location", std::to_string(location));
        return Sirit::Id{};
    }
    if (const auto it = vertex_outputs_.find(declared); it != vertex_outputs_.end()) {
        return it->second;
    }
    if (table_draw_id_ && declared == stage_interface_.table.row_location) {
        Fail("table_row_location", std::to_string(declared));
        return Sirit::Id{};
    }
    const Sirit::Id type = Vec(T(Basic::F32), 4);
    const Sirit::Id pointer = Ptr(spv::StorageClass::Output, type);
    const Sirit::Id var = module_.AddGlobalVariable(pointer, spv::StorageClass::Output);
    module_.Name(var, "param_out_" + std::to_string(declared));
    module_.Decorate(var, spv::Decoration::Location, declared);
    vertex_outputs_.emplace(declared, var);
    AddInterface(var);
    return var;
}

Sirit::Id Builder::MrtOutput(u32 target) {
    if (const auto it = mrt_outputs_.find(target); it != mrt_outputs_.end()) {
        return it->second;
    }
    const Sirit::Id type = Vec(T(Basic::F32), 4);
    const Sirit::Id pointer = Ptr(spv::StorageClass::Output, type);
    const Sirit::Id var = module_.AddGlobalVariable(pointer, spv::StorageClass::Output);
    module_.Name(var, "mrt_" + std::to_string(target));
    if (stage_interface_.dual_source_blending && target < 2) {
        module_.Decorate(var, spv::Decoration::Location, 0u);
        module_.Decorate(var, spv::Decoration::Index, target);
    } else {
        module_.Decorate(var, spv::Decoration::Location, target);
    }
    mrt_outputs_.emplace(target, var);
    AddInterface(var);
    return var;
}

Sirit::Id Builder::PositionOutput() {
    if (position_output_.value != 0) {
        return position_output_;
    }
    const Sirit::Id type = Vec(T(Basic::F32), 4);
    const Sirit::Id pointer = Ptr(spv::StorageClass::Output, type);
    position_output_ = module_.AddGlobalVariable(pointer, spv::StorageClass::Output);
    module_.Name(position_output_, "gl_Position");
    module_.Decorate(position_output_, spv::Decoration::BuiltIn, spv::BuiltIn::Position);
    AddInterface(position_output_);
    return position_output_;
}

Sirit::Id Builder::DepthOutput() {
    if (depth_output_.value != 0) {
        return depth_output_;
    }
    const Sirit::Id type = T(Basic::F32);
    const Sirit::Id pointer = Ptr(spv::StorageClass::Output, type);
    depth_output_ = module_.AddGlobalVariable(pointer, spv::StorageClass::Output);
    module_.Name(depth_output_, "gl_FragDepth");
    module_.Decorate(depth_output_, spv::Decoration::BuiltIn, spv::BuiltIn::FragDepth);
    AddInterface(depth_output_);
    writes_depth_ = true;
    return depth_output_;
}

Sirit::Id Builder::PointSizeOutput() {
    if (point_size_output_.value != 0) {
        return point_size_output_;
    }
    const Sirit::Id pointer = Ptr(spv::StorageClass::Output, T(Basic::F32));
    point_size_output_ = module_.AddGlobalVariable(pointer, spv::StorageClass::Output);
    module_.Name(point_size_output_, "gl_PointSize");
    module_.Decorate(point_size_output_, spv::Decoration::BuiltIn, spv::BuiltIn::PointSize);
    AddInterface(point_size_output_);
    return point_size_output_;
}

Sirit::Id Builder::LayerOutput() {
    if (layer_output_.value != 0) {
        return layer_output_;
    }
    // ShaderLayer/ShaderViewportIndex are SPIR-V 1.5; a 1.3 module for Vulkan 1.1 uses the
    // extension capability instead.
    module_.AddExtension("SPV_EXT_shader_viewport_index_layer");
    module_.AddCapability(spv::Capability::ShaderViewportIndexLayerEXT);
    const Sirit::Id pointer = Ptr(spv::StorageClass::Output, T(Basic::U32));
    layer_output_ = module_.AddGlobalVariable(pointer, spv::StorageClass::Output);
    module_.Name(layer_output_, "gl_Layer");
    module_.Decorate(layer_output_, spv::Decoration::BuiltIn, spv::BuiltIn::Layer);
    AddInterface(layer_output_);
    return layer_output_;
}

Sirit::Id Builder::ViewportIndexOutput() {
    if (viewport_index_output_.value != 0) {
        return viewport_index_output_;
    }
    module_.AddExtension("SPV_EXT_shader_viewport_index_layer");
    module_.AddCapability(spv::Capability::ShaderViewportIndexLayerEXT);
    const Sirit::Id pointer = Ptr(spv::StorageClass::Output, T(Basic::U32));
    viewport_index_output_ = module_.AddGlobalVariable(pointer, spv::StorageClass::Output);
    module_.Name(viewport_index_output_, "gl_ViewportIndex");
    module_.Decorate(viewport_index_output_, spv::Decoration::BuiltIn,
                     spv::BuiltIn::ViewportIndex);
    AddInterface(viewport_index_output_);
    return viewport_index_output_;
}

Sirit::Id Builder::DistanceOutput(bool cull) {
    Sirit::Id& output = cull ? cull_distance_output_ : clip_distance_output_;
    if (output.value != 0) {
        return output;
    }
    if (!cull && stage_interface_.clip_distance_emulation) {
        const Sirit::Id type = Vec(T(Basic::F32), 4);
        std::array<Sirit::Id, Core::EmulatedClipDistanceCount> zeros;
        zeros.fill(ConstF32(0.0f));
        output = module_.AddGlobalVariable(Ptr(spv::StorageClass::Output, type),
                                          spv::StorageClass::Output,
                                          module_.ConstantComposite(type, zeros));
        module_.Name(output, "cldist_attr0");
        module_.Decorate(output, spv::Decoration::Location, 0u);
        AddInterface(output);
        return output;
    }
    module_.AddCapability(cull ? spv::Capability::CullDistance : spv::Capability::ClipDistance);
    const Sirit::Id type = module_.TypeArray(T(Basic::F32), ConstU32(Core::MaxDistanceOutputs));
    const Sirit::Id pointer = Ptr(spv::StorageClass::Output, type);
    std::array<Sirit::Id, Core::MaxDistanceOutputs> zeros;
    zeros.fill(ConstF32(0.0f));
    const Sirit::Id initializer = module_.ConstantComposite(type, zeros);
    output = module_.AddGlobalVariable(pointer, spv::StorageClass::Output, initializer);
    module_.Name(output, cull ? "gl_CullDistance" : "gl_ClipDistance");
    module_.Decorate(output, spv::Decoration::BuiltIn,
                     cull ? spv::BuiltIn::CullDistance : spv::BuiltIn::ClipDistance);
    AddInterface(output);
    return output;
}

void Builder::WriteComponent(Sirit::Id var, u32 component, Sirit::Id value) {
    const Sirit::Id pointer_type = Ptr(spv::StorageClass::Output, T(Basic::F32));
    const Sirit::Id pointer =
        module_.OpAccessChain(pointer_type, var, ConstU32(component));
    module_.OpStore(pointer, AsF32(value));
}

void Builder::WriteScalar(Sirit::Id var, Sirit::Id value) {
    module_.OpStore(var, AsF32(value));
}

void Builder::WriteIntScalar(Sirit::Id var, Sirit::Id value) {
    // The GCN export is a float-typed dword; gl_Layer/gl_ViewportIndex are integers.
    module_.OpStore(var, module_.OpBitcast(T(Basic::U32), AsF32(value)));
}

void Builder::WriteDistance(Sirit::Id var, u32 index, Sirit::Id value) {
    const Sirit::Id pointer = Ptr(spv::StorageClass::Output, T(Basic::F32));
    module_.OpStore(module_.OpAccessChain(pointer, var, ConstU32(index)), AsF32(value));
}

void Builder::AddInterface(Sirit::Id var) {
    for (const Sirit::Id existing : interfaces_) {
        if (existing.value == var.value) {
            return;
        }
    }
    interfaces_.push_back(var);
}

Sirit::Id Builder::SubgroupLane() {
    if (SplitComputeWave()) {
        return NoteType(module_.OpBitwiseAnd(T(Basic::U32), LocalLinearId(), ConstU32(63)),
                        T(Basic::U32));
    }
    if (subgroup_lane_var_.value == 0) {
        module_.AddCapability(spv::Capability::GroupNonUniform);
        const Sirit::Id pointer = Ptr(spv::StorageClass::Input, T(Basic::U32));
        subgroup_lane_var_ = module_.AddGlobalVariable(pointer, spv::StorageClass::Input);
        module_.Name(subgroup_lane_var_, "subgroup_lane");
        module_.Decorate(subgroup_lane_var_, spv::Decoration::BuiltIn,
                         spv::BuiltIn::SubgroupLocalInvocationId);
        if (stage_ == Core::ShaderStage::Fragment) {
            // Integer fragment inputs need Flat; the decoration is invalid on a vertex input.
            module_.Decorate(subgroup_lane_var_, spv::Decoration::Flat);
        }
        AddInterface(subgroup_lane_var_);
    }
    if (lane_load_.value != 0 && lane_load_epoch_ == label_epoch_) {
        // The builtin is invariant per invocation; the lane tests of one label share a load.
        return lane_load_;
    }
    const Sirit::Id load = NoteType(module_.OpLoad(T(Basic::U32), subgroup_lane_var_),
                                    T(Basic::U32));
    lane_load_ = load;
    lane_load_epoch_ = label_epoch_;
    return load;
}

Sirit::Id Builder::ComputeBuiltin(spv::BuiltIn builtin, u32 component) {
    const u32 key = u32(builtin);
    Sirit::Id var{};
    if (const auto it = compute_inputs_.find(key); it != compute_inputs_.end()) {
        var = it->second;
    } else {
        const Sirit::Id type = Vec(T(Basic::U32), 3);
        const Sirit::Id pointer = Ptr(spv::StorageClass::Input, type);
        var = module_.AddGlobalVariable(pointer, spv::StorageClass::Input);
        module_.Name(var, builtin == spv::BuiltIn::WorkgroupId ? "workgroup_id"
                                                              : "local_invocation_id");
        module_.Decorate(var, spv::Decoration::BuiltIn, builtin);
        AddInterface(var);
        compute_inputs_.emplace(key, var);
    }
    return module_.OpCompositeExtract(T(Basic::U32), module_.OpLoad(Vec(T(Basic::U32), 3), var),
                                      component);
}

Sirit::Id Builder::VertexAttributeVar(const Core::StageInputAttr& attribute) {
    if (const auto it = vertex_attribute_vars_.find(attribute.location);
        it != vertex_attribute_vars_.end()) {
        return it->second;
    }
    const Sirit::Id component =
        attribute.numeric_class == Core::NumericClass::Sint ? T(Basic::I32)
        : attribute.numeric_class == Core::NumericClass::Uint ? T(Basic::U32)
                                                              : T(Basic::F32);
    const Sirit::Id type = Vec(component, 4);
    const Sirit::Id var =
        module_.AddGlobalVariable(Ptr(spv::StorageClass::Input, type), spv::StorageClass::Input);
    module_.Name(var, "vs_in_attr" + std::to_string(attribute.location));
    module_.Decorate(var, spv::Decoration::Location, attribute.location);
    vertex_attribute_vars_.emplace(attribute.location, var);
    AddInterface(var);
    return var;
}

Sirit::Id Builder::VertexAttributeComponent(const Core::StageInputAttr& attribute,
                                            u32 component) {
    const Sirit::Id var = VertexAttributeVar(attribute);
    const Sirit::Id component_type =
        attribute.numeric_class == Core::NumericClass::Sint ? T(Basic::I32)
        : attribute.numeric_class == Core::NumericClass::Uint ? T(Basic::U32)
                                                              : T(Basic::F32);
    const Sirit::Id pointer = module_.OpAccessChain(
        Ptr(spv::StorageClass::Input, component_type), var, ConstU32(component));
    const Sirit::Id loaded = NoteType(module_.OpLoad(component_type, pointer), component_type);
    return ReadComponentConversion(loaded, attribute.num_conversion);
}

Sirit::Id Builder::VertexBuiltin(spv::BuiltIn builtin) {
    const u32 key = u32(builtin);
    Sirit::Id& var = vertex_builtin_vars_[key];
    if (var.value == 0) {
        if (builtin == spv::BuiltIn::BaseVertex || builtin == spv::BuiltIn::BaseInstance ||
            builtin == spv::BuiltIn::DrawIndex) {
            // Only a module that reads a draw parameter declares the capability: a device
            // without shaderDrawParameters (the feature is requested, not required) could not
            // create the pipeline of any vertex module otherwise, and a program that does not
            // use the builtin does not need it. The old backend declares it per load too.
            // DrawIndex is core in SPIR-V 1.3 (this module's version); the other two are not.
            if (builtin != spv::BuiltIn::DrawIndex) {
                module_.AddExtension("SPV_KHR_shader_draw_parameters");
            }
            module_.AddCapability(spv::Capability::DrawParameters);
        }
        var = module_.AddGlobalVariable(Ptr(spv::StorageClass::Input, T(Basic::U32)),
                                        spv::StorageClass::Input);
        if (builtin == spv::BuiltIn::VertexIndex) {
            module_.Name(var, "gl_VertexIndex");
        } else if (builtin == spv::BuiltIn::InstanceIndex) {
            module_.Name(var, "gl_InstanceIndex");
        } else if (builtin == spv::BuiltIn::BaseVertex) {
            module_.Name(var, "gl_BaseVertex");
        } else if (builtin == spv::BuiltIn::DrawIndex) {
            module_.Name(var, "gl_DrawID");
        } else {
            module_.Name(var, "gl_BaseInstance");
        }
        module_.Decorate(var, spv::Decoration::BuiltIn, builtin);
        AddInterface(var);
    }
    return module_.OpLoad(T(Basic::U32), var);
}

Sirit::Id Builder::PushData() {
    if (custom_emitter_ != nullptr) {
        Sirit::Id ready_push{};
        if (custom_emitter_->TryGetCustomPushBlock(*this, ready_push)) {
            return ready_push;
        }
    }
    if (push_data_var_.value == 0) {
        const Sirit::Id f32_type = T(Basic::F32);
        const Sirit::Id u32_type = T(Basic::U32);
        const Sirit::Id ud_regs =
            module_.TypeArray(u32_type, ConstU32(stage_interface_.user_data_reg_count));
        const Sirit::Id offsets = module_.TypeArray(u32_type, ConstU32(BufferOffsetDwords));
        module_.Decorate(ud_regs, spv::Decoration::ArrayStride, 4u);
        module_.Decorate(offsets, spv::Decoration::ArrayStride, 4u);
        const bool injected = injection_ != nullptr && injection_->valid;
        const bool bindless = bindless_;
        const Sirit::Id vec4 = Vec(f32_type, 4);
        const Sirit::Id bindless_images =
            bindless ? module_.TypeArray(u32_type,
                                         ConstU32(stage_interface_.bindless.max_stage_images))
                     : Sirit::Id{};
        const Sirit::Id bindless_samplers =
            bindless ? module_.TypeArray(u32_type,
                                         ConstU32(stage_interface_.bindless.max_stage_samplers))
                     : Sirit::Id{};
        if (bindless) {
            module_.Decorate(bindless_images, spv::Decoration::ArrayStride, 4u);
            module_.Decorate(bindless_samplers, spv::Decoration::ArrayStride, 4u);
        }
        if (table_) {
            std::array<Sirit::Id, 3> table_members{u32_type, bindless_images, bindless_samplers};
            const Sirit::Id block = module_.TypeStruct(std::span<const Sirit::Id>{
                table_members.data(), bindless ? 3u : 1u});
            module_.Decorate(block, spv::Decoration::Block);
            module_.Name(block, "PushData");
            module_.MemberDecorate(block, 0, spv::Decoration::Offset, 0u);
            if (bindless) {
                module_.MemberDecorate(block, 1, spv::Decoration::Offset,
                                       stage_interface_.bindless.push_offset);
                module_.MemberDecorate(block, 2, spv::Decoration::Offset,
                                       stage_interface_.bindless.sampler_push_offset);
            }
            push_data_var_ = module_.AddGlobalVariable(
                Ptr(spv::StorageClass::PushConstant, block), spv::StorageClass::PushConstant);
            module_.Name(push_data_var_, "push_data");
            return push_data_var_;
        }
        std::vector<Sirit::Id> members{
            f32_type, f32_type, f32_type, f32_type, ud_regs,
            offsets,  u32_type, u32_type};
        if (bindless) {
            members.push_back(bindless_images);
            members.push_back(bindless_samplers);
        }
        const u32 bindless_members = u32(members.size()) - 8u;
        if (injected) {
            for (u32 i = 0; i < stage_interface_.mod_param_vectors + 1; ++i) {
                members.push_back(vec4);
            }
        }
        const Sirit::Id block = module_.TypeStruct(members);
        module_.Decorate(block, spv::Decoration::Block);
        module_.Name(block, "PushData");
        for (u32 i = 0; i < 4; ++i) {
            module_.MemberDecorate(block, i, spv::Decoration::Offset, 4u * i);
        }
        module_.MemberDecorate(block, 4, spv::Decoration::Offset, 16u);
        module_.MemberDecorate(block, 5, spv::Decoration::Offset, 80u);
        module_.MemberDecorate(block, 6, spv::Decoration::Offset, 120u);
        module_.MemberDecorate(block, 7, spv::Decoration::Offset, 124u);
        if (bindless) {
            module_.MemberDecorate(block, 8, spv::Decoration::Offset,
                                   stage_interface_.bindless.push_offset);
            module_.MemberDecorate(block, 9, spv::Decoration::Offset,
                                   stage_interface_.bindless.sampler_push_offset);
        }
        if (injected) {
            for (u32 i = 0; i < stage_interface_.mod_param_vectors + 1; ++i) {
                module_.MemberDecorate(block, 8 + bindless_members + i,
                                       spv::Decoration::Offset,
                                       stage_interface_.mod_push_offset + 16u * i);
            }
        }
        push_data_var_ = module_.AddGlobalVariable(Ptr(spv::StorageClass::PushConstant, block),
                                                   spv::StorageClass::PushConstant);
        module_.Name(push_data_var_, "push_data");
    }
    return push_data_var_;
}

Sirit::Id Builder::TableVar() {
    if (table_var_.value != 0) {
        return table_var_;
    }
    const Sirit::Id block = BufferStruct();
    table_var_ = module_.AddGlobalVariable(Ptr(spv::StorageClass::StorageBuffer, block),
                                           spv::StorageClass::StorageBuffer);
    module_.Name(table_var_, "draw_table");
    module_.Decorate(table_var_, spv::Decoration::DescriptorSet, stage_interface_.table.set);
    module_.Decorate(table_var_, spv::Decoration::Binding, stage_interface_.table.binding);
    if (readonly_ssbo_decor_) {
        module_.Decorate(table_var_, spv::Decoration::NonWritable);
        module_.Decorate(table_var_, spv::Decoration::Restrict);
    }
    return table_var_;
}

Sirit::Id Builder::TableRowIndex() {
    if (table_draw_id_) {
        if (table_row_.value != 0) {
            return table_row_;
        }
        if (stage_ == Core::ShaderStage::Vertex) {
            const Sirit::Id pointer = module_.OpAccessChain(
                Ptr(spv::StorageClass::PushConstant, T(Basic::U32)), PushData(), ConstU32(0u));
            const Sirit::Id base = module_.OpLoad(T(Basic::U32), pointer);
            table_row_ = module_.OpIAdd(T(Basic::U32), base,
                                        VertexBuiltin(spv::BuiltIn::DrawIndex));
        } else {
            table_row_ = TableRowInput();
        }
        return table_row_;
    }
    if (table_push_.value != 0) {
        return table_push_;
    }
    const Sirit::Id pointer = module_.OpAccessChain(Ptr(spv::StorageClass::PushConstant,
                                                        T(Basic::U32)),
                                                    PushData(), ConstU32(0u));
    table_push_ = module_.OpLoad(T(Basic::U32), pointer);
    return table_push_;
}

Sirit::Id Builder::TableRowOutput() {
    if (table_row_io_.value != 0) {
        return table_row_io_;
    }
    const Sirit::Id type = T(Basic::U32);
    const Sirit::Id var =
        module_.AddGlobalVariable(Ptr(spv::StorageClass::Output, type), spv::StorageClass::Output);
    module_.Name(var, "table_row_out");
    module_.Decorate(var, spv::Decoration::Location, stage_interface_.table.row_location);
    module_.Decorate(var, spv::Decoration::Flat);
    table_row_io_ = var;
    AddInterface(var);
    return var;
}

Sirit::Id Builder::TableRowInput() {
    if (table_row_io_.value != 0) {
        return table_row_io_;
    }
    const Sirit::Id type = T(Basic::U32);
    const Sirit::Id var =
        module_.AddGlobalVariable(Ptr(spv::StorageClass::Input, type), spv::StorageClass::Input);
    module_.Name(var, "table_row_in");
    module_.Decorate(var, spv::Decoration::Location, stage_interface_.table.row_location);
    module_.Decorate(var, spv::Decoration::Flat);
    table_row_io_ = var;
    AddInterface(var);
    return module_.OpLoad(type, var);
}

Sirit::Id Builder::TableWord(u32 word) {
    const bool opt = table_opt_;
    const u64 spine_epoch = TableSpineEpoch();
    const u64 active_epoch = TableActiveEpoch();
    if (opt) {
        if (const auto it = table_words_.find(word);
            it != table_words_.end() &&
            (it->second.first == spine_epoch || it->second.first == active_epoch)) {
            return it->second.second;
        }
    }
    Sirit::Id row_base{};
    if (opt && table_row_base_.value != 0 &&
        (table_row_base_epoch_ == spine_epoch || table_row_base_epoch_ == active_epoch)) {
        row_base = table_row_base_;
    } else {
        const Sirit::Id row = TableRowIndex();
        row_base = MulU32(row, ConstU32(stage_interface_.table.row_dwords));
        if (opt) {
            table_row_base_ = row_base;
            table_row_base_epoch_ = active_epoch;
        }
    }
    const Sirit::Id index = AddU32(row_base, ConstU32(word));
    const Sirit::Id pointer = module_.OpAccessChain(
        Ptr(spv::StorageClass::StorageBuffer, T(Basic::U32)), TableVar(), ConstU32(0u), index);
    const Sirit::Id loaded = NoteType(module_.OpLoad(T(Basic::U32), pointer), T(Basic::U32));
    if (opt) {
        table_words_[word] = {active_epoch, loaded};
    }
    return loaded;
}

Sirit::Id Builder::TableLoadU64(u32 word) {
    const Sirit::Id low = module_.OpUConvert(T(Basic::U64), TableWord(word));
    const Sirit::Id high = module_.OpShiftLeftLogical(
        T(Basic::U64), module_.OpUConvert(T(Basic::U64), TableWord(word + 1u)), ConstU64(32u));
    return module_.OpBitwiseOr(T(Basic::U64), low, high);
}

Sirit::Id Builder::ViewportPushValue(u32 index) {
    if (custom_emitter_ != nullptr) {
        Sirit::Id custom{};
        if (custom_emitter_->TryReadPushWord(*this, 2u + index, custom)) {
            return module_.OpBitcast(T(Basic::F32), custom);
        }
    }
    if (table_) {
        return module_.OpBitcast(T(Basic::F32), TableWord(index));
    }
    const Sirit::Id pointer = module_.OpAccessChain(Ptr(spv::StorageClass::PushConstant,
                                                        T(Basic::F32)),
                                                    PushData(), ConstU32(index));
    return module_.OpLoad(T(Basic::F32), pointer);
}

Sirit::Id Builder::MotionParam() {
    if (custom_emitter_ != nullptr) {
        Sirit::Id custom{};
        if (custom_emitter_->TryReadPushWord(*this, 6u, custom)) {
            return custom;
        }
    }
    if (table_) {
        return TableWord(stage_interface_.table.push_dwords - 2u);
    }
    const Sirit::Id pointer = module_.OpAccessChain(Ptr(spv::StorageClass::PushConstant,
                                                        T(Basic::U32)),
                                                    PushData(), ConstU32(6));
    return module_.OpLoad(T(Basic::U32), pointer);
}

Sirit::Id Builder::BufferOffset(u32 slot) {
    const u32 ordinal = BufferOrdinal(slot);
    const u32 index = stage_interface_.buffer_offset_descending
                          ? stage_interface_.buffer_offset_base - ordinal
                          : stage_interface_.buffer_offset_base + ordinal;
    Sirit::Id loaded{};
    if (table_) {
        loaded = TableWord(5u + index / 4u);
    } else {
        const Sirit::Id word = module_.OpAccessChain(Ptr(spv::StorageClass::PushConstant,
                                                         T(Basic::U32)),
                                                     PushData(), ConstU32(5u),
                                                     ConstU32(index / 4u));
        loaded = module_.OpLoad(T(Basic::U32), word);
    }
    const Sirit::Id shift = ConstU32((index % 4u) * 8u);
    return module_.OpBitFieldUExtract(T(Basic::U32), loaded, shift, ConstU32(8u));
}

void Builder::EmitUiEdgeStretch() {
    const Sirit::Id f32 = T(Basic::F32);
    const Sirit::Id u32 = T(Basic::U32);
    const Sirit::Id b1 = T(Basic::Bool);
    const Sirit::Id param = MotionParam();
    const Sirit::Id zero = ConstU32(0);
    const Sirit::Id on = module_.OpINotEqual(b1, param, zero);
    // The edges the game's screen has in the output, normalized: x in the high 16 bits, y in
    // bits 1..15; bit 0 says clip-space +y is the bottom.
    const Sirit::Id ex = module_.OpFMul(
        f32, module_.OpConvertUToF(f32, module_.OpShiftRightLogical(u32, param, ConstU32(16u))),
        ConstF32(1.0f / 65535.0f));
    const Sirit::Id ey = module_.OpFMul(
        f32,
        module_.OpConvertUToF(
            f32, module_.OpShiftRightLogical(
                     u32, module_.OpBitwiseAnd(u32, param, ConstU32(65534u)), ConstU32(1u))),
        ConstF32(1.0f / 32767.0f));
    const Sirit::Id y_down =
        module_.OpINotEqual(b1, module_.OpBitwiseAnd(u32, param, ConstU32(1u)), zero);
    const Sirit::Id vec4 = Vec(f32, 4);
    const Sirit::Id position = module_.OpLoad(vec4, PositionOutput());
    const Sirit::Id x = module_.OpCompositeExtract(f32, position, 0u);
    const Sirit::Id y = module_.OpCompositeExtract(f32, position, 1u);
    const Sirit::Id w = module_.OpFAbs(f32, module_.OpCompositeExtract(f32, position, 3u));
    // On the edge (within 0.002: a pixel of the 1080 lines, two of the 1920 columns) or past it.
    const auto out = [&](Sirit::Id v, Sirit::Id edge) {
        return module_.OpFOrdGreaterThanEqual(
            b1, module_.OpFAbs(f32, v),
            module_.OpFMul(f32, w, module_.OpFSub(f32, edge, ConstF32(0.002f))));
    };
    // On the edge only (up to two pixels past it: Scaleform's anti-aliasing fringe).
    const auto at = [&](Sirit::Id v, Sirit::Id edge) {
        return module_.OpLogicalAnd(
            b1, out(v, edge),
            module_.OpFOrdLessThanEqual(
                b1, module_.OpFAbs(f32, v),
                module_.OpFMul(f32, w, module_.OpFAdd(f32, edge, ConstF32(0.004f)))));
    };
    const Sirit::Id towards_bottom =
        module_.OpSelect(f32, y_down, y, module_.OpFNegate(f32, y));
    const Sirit::Id lower = module_.OpFOrdGreaterThan(
        b1, towards_bottom, module_.OpFMul(f32, w, ConstF32(0.4f)));
    const Sirit::Id corner = module_.OpLogicalAnd(b1, out(x, ex), out(y, ey));
    const Sirit::Id snap_x = module_.OpLogicalAnd(
        b1, on, module_.OpLogicalOr(b1, corner, module_.OpLogicalAnd(b1, lower, at(x, ex))));
    const Sirit::Id snap_y = module_.OpLogicalAnd(b1, on, corner);
    // v * |w| / |v|: the output's edge on v's side.
    const auto snap = [&](Sirit::Id v, Sirit::Id when) {
        return module_.OpSelect(
            f32, when,
            module_.OpFDiv(f32, module_.OpFMul(f32, v, w), module_.OpFAbs(f32, v)), v);
    };
    module_.OpStore(PositionOutput(), module_.OpCompositeInsert(
                                          vec4, snap(y, snap_y),
                                          module_.OpCompositeInsert(vec4, snap(x, snap_x),
                                                                    position, 0u),
                                          1u));
}

bool Builder::EmitVertexEpilogue() {
    if (stage_ != Core::ShaderStage::Vertex) {
        return true;
    }
    const Sirit::Id f32 = T(Basic::F32);
    const Sirit::Id vec4 = Vec(f32, 4);
    if (stage_interface_.user_clip_plane_mask != 0) {
        bool exports_distances = false;
        for (const auto& position : stage_interface_.position_exports) {
            for (const auto& slot : position) {
                exports_distances |= slot.output == Core::ExportOutputKind::ClipDistance;
            }
        }
        if (!exports_distances) {
            const Sirit::Id position = module_.OpLoad(vec4, PositionOutput());
            const Sirit::Id clip = DistanceOutput(false);
            const Sirit::Id pointer_type = Ptr(spv::StorageClass::Output, f32);
            for (u32 plane = 0; plane < stage_interface_.user_clip_planes.size(); ++plane) {
                if (((stage_interface_.user_clip_plane_mask >> plane) & 1u) == 0) {
                    continue;
                }
                if (stage_interface_.clip_distance_emulation &&
                    plane >= Core::EmulatedClipDistanceCount) {
                    return Fail("clip_plane_index", std::to_string(plane));
                }
                Sirit::Id distance{};
                for (u32 component = 0; component < 4; ++component) {
                    const Sirit::Id value = module_.OpCompositeExtract(f32, position, component);
                    Sirit::Id coefficient{};
                    if (stage_interface_.dynamic_user_clip_planes) {
                        Sirit::Id word{};
                        if (custom_emitter_ == nullptr ||
                            !custom_emitter_->TryReadClipPlaneWord(*this, plane * 4 + component,
                                                                   word)) {
                            return Fail("clip_plane_data", std::to_string(plane));
                        }
                        coefficient = module_.OpBitcast(f32, word);
                    } else {
                        coefficient = ConstF32(std::bit_cast<float>(
                            stage_interface_.user_clip_planes[plane][component]));
                    }
                    distance = component == 0
                                   ? module_.OpFMul(f32, value, coefficient)
                                   : module_.OpFma(f32, value, coefficient, distance);
                }
                module_.OpStore(module_.OpAccessChain(pointer_type, clip, ConstU32(plane)),
                                distance);
            }
        }
    }
    if (stage_interface_.depth_negative_one_to_one) {
        const Sirit::Id position = module_.OpLoad(vec4, PositionOutput());
        const Sirit::Id z = module_.OpCompositeExtract(f32, position, 2u);
        const Sirit::Id w = module_.OpCompositeExtract(f32, position, 3u);
        const Sirit::Id depth =
            module_.OpFMul(f32, module_.OpFAdd(f32, z, w), ConstF32(0.5f));
        module_.OpStore(PositionOutput(), module_.OpCompositeInsert(vec4, depth, position, 2u));
    }
    if (stage_interface_.clip_disabled) {
        const Sirit::Id position = module_.OpLoad(vec4, PositionOutput());
        const Sirit::Id x = module_.OpCompositeExtract(f32, position, 0u);
        const Sirit::Id y = module_.OpCompositeExtract(f32, position, 1u);
        const Sirit::Id z = module_.OpCompositeExtract(f32, position, 2u);
        const Sirit::Id w = module_.OpCompositeExtract(f32, position, 3u);
        const Sirit::Id xoffset = ViewportPushValue(0);
        const Sirit::Id yoffset = ViewportPushValue(1);
        const Sirit::Id xscale = ViewportPushValue(2);
        const Sirit::Id yscale = ViewportPushValue(3);
        const Sirit::Id viewport_w =
            ConstF32(float(std::min<u32>(stage_interface_.max_viewport_width / 2, 8192u)));
        const Sirit::Id viewport_h =
            ConstF32(float(std::min<u32>(stage_interface_.max_viewport_height / 2, 8192u)));
        const Sirit::Id window_x =
            module_.OpFAdd(f32, module_.OpFMul(f32, x, xscale), xoffset);
        const Sirit::Id ndc_x =
            module_.OpFSub(f32, module_.OpFDiv(f32, window_x, viewport_w), ConstF32(1.0f));
        const Sirit::Id window_y =
            module_.OpFAdd(f32, module_.OpFMul(f32, y, yscale), yoffset);
        const Sirit::Id ndc_y =
            module_.OpFSub(f32, module_.OpFDiv(f32, window_y, viewport_h), ConstF32(1.0f));
        const Sirit::Id converted =
            module_.OpCompositeConstruct(vec4, std::array<Sirit::Id, 4>{ndc_x, ndc_y, z, w});
        module_.OpStore(PositionOutput(), converted);
    } else if (stage_interface_.ui_edge_stretch && !stage_interface_.motion_vectors) {
        EmitUiEdgeStretch();
    }
    if (injection_ != nullptr && injection_->valid && !EmitInjection()) {
        return false;
    }
    if (!EmitVertexMotion()) {
        return false;
    }
    return EmitVertexSceneJitter();
}

bool Builder::EmitVertexSceneJitter() {
    if (!scene_jitter_enabled_) {
        return true;
    }
    const Sirit::Id f32 = T(Basic::F32);
    const Sirit::Id vec2 = Vec(f32, 2);
    const Sirit::Id vec4 = Vec(f32, 4);
    Sirit::Id jitter{};
    if (stage_interface_.dynamic_scene_jitter) {
        if (custom_emitter_ == nullptr || !custom_emitter_->TryReadSceneJitter(*this, jitter)) {
            return Fail("scene_jitter_data", "");
        }
    } else {
        const Sirit::Id pointer_type = Ptr(spv::StorageClass::PhysicalStorageBuffer, vec2);
        const Sirit::Id pointer = module_.OpConvertUToPtr(
            pointer_type, ConstU64(stage_interface_.scene_jitter_address));
        jitter = NoteType(module_.OpLoad(vec2, pointer, spv::MemoryAccessMask::Aligned, 8u), vec2);
    }
    const Sirit::Id jx = module_.OpCompositeExtract(f32, jitter, 0u);
    const Sirit::Id jy = module_.OpCompositeExtract(f32, jitter, 1u);
    const Sirit::Id pos = module_.OpLoad(vec4, PositionOutput());
    const Sirit::Id px = module_.OpCompositeExtract(f32, pos, 0u);
    const Sirit::Id py = module_.OpCompositeExtract(f32, pos, 1u);
    const Sirit::Id pw = module_.OpCompositeExtract(f32, pos, 3u);
    const Sirit::Id jx_w = module_.OpFMul(f32, jx, pw);
    const Sirit::Id jy_w = module_.OpFMul(f32, jy, pw);
    const Sirit::Id jpx = module_.OpFAdd(f32, px, jx_w);
    const Sirit::Id jpy = module_.OpFAdd(f32, py, jy_w);
    const Sirit::Id pos1 = module_.OpCompositeInsert(vec4, jpx, pos, 0u);
    const Sirit::Id pos2 = module_.OpCompositeInsert(vec4, jpy, pos1, 1u);
    module_.OpStore(PositionOutput(), pos2);
    return true;
}

Sirit::Id Builder::TessInputVar() {
    if (tess_input_var_.value != 0) {
        return tess_input_var_;
    }
    const u32 input_attrs = stage_interface_.tess_input_attributes;
    const Sirit::Id attributes = module_.TypeArray(Vec(T(Basic::F32), 4), ConstU32(input_attrs));
    const Sirit::Id patch = module_.TypeArray(attributes, ConstU32(32));
    tess_input_var_ =
        module_.AddGlobalVariable(Ptr(spv::StorageClass::Input, patch), spv::StorageClass::Input);
    module_.Name(tess_input_var_, "in_attrs");
    module_.Decorate(tess_input_var_, spv::Decoration::Location, 0u);
    AddInterface(tess_input_var_);
    return tess_input_var_;
}

Sirit::Id Builder::TessOutputVar() {
    if (tess_output_var_.value != 0) {
        return tess_output_var_;
    }
    const u32 out_attrs = stage_interface_.tess_output_attributes;
    const u32 patch_size = stage_interface_.tess_patch_size != 0
                               ? stage_interface_.tess_patch_size
                               : stage_interface_.tess_output_control_points;
    const Sirit::Id attributes = module_.TypeArray(Vec(T(Basic::F32), 4), ConstU32(out_attrs));
    const Sirit::Id patch = module_.TypeArray(attributes, ConstU32(patch_size));
    tess_output_var_ = module_.AddGlobalVariable(Ptr(spv::StorageClass::Output, patch),
                                                 spv::StorageClass::Output);
    module_.Name(tess_output_var_, "out_attrs");
    module_.Decorate(tess_output_var_, spv::Decoration::Location, 0u);
    AddInterface(tess_output_var_);
    return tess_output_var_;
}

Sirit::Id Builder::TessPatchVar(u32 attribute, bool output) {
    const u32 key = attribute | (output ? 1u << 8 : 0u);
    if (const auto it = tess_patch_vars_.find(key); it != tess_patch_vars_.end()) {
        return it->second;
    }
    const spv::StorageClass storage =
        output ? spv::StorageClass::Output : spv::StorageClass::Input;
    const Sirit::Id var = module_.AddGlobalVariable(Ptr(storage, Vec(T(Basic::F32), 4)), storage);
    module_.Name(var, (output ? "patch_out_" : "patch_in_") + std::to_string(attribute));
    module_.Decorate(var, spv::Decoration::Location,
                     stage_interface_.tess_output_attributes + attribute);
    module_.Decorate(var, spv::Decoration::Patch);
    tess_patch_vars_.emplace(key, var);
    AddInterface(var);
    return var;
}

Sirit::Id Builder::TessCoordVar() {
    if (tess_coord_var_.value != 0) {
        return tess_coord_var_;
    }
    tess_coord_var_ =
        module_.AddGlobalVariable(Ptr(spv::StorageClass::Input, Vec(T(Basic::F32), 3)),
                                  spv::StorageClass::Input);
    module_.Name(tess_coord_var_, "gl_TessCoord");
    module_.Decorate(tess_coord_var_, spv::Decoration::BuiltIn, spv::BuiltIn::TessCoord);
    AddInterface(tess_coord_var_);
    return tess_coord_var_;
}

Sirit::Id Builder::TessPrimitiveIdVar() {
    if (tess_primitive_id_var_.value != 0) {
        return tess_primitive_id_var_;
    }
    tess_primitive_id_var_ = module_.AddGlobalVariable(
        Ptr(spv::StorageClass::Input, T(Basic::U32)), spv::StorageClass::Input);
    module_.Name(tess_primitive_id_var_, "gl_PrimitiveID");
    module_.Decorate(tess_primitive_id_var_, spv::Decoration::BuiltIn,
                     spv::BuiltIn::PrimitiveId);
    AddInterface(tess_primitive_id_var_);
    return tess_primitive_id_var_;
}

Sirit::Id Builder::TessInvocationIdVar() {
    if (tess_invocation_id_var_.value != 0) {
        return tess_invocation_id_var_;
    }
    tess_invocation_id_var_ = module_.AddGlobalVariable(
        Ptr(spv::StorageClass::Input, T(Basic::U32)), spv::StorageClass::Input);
    module_.Name(tess_invocation_id_var_, "gl_InvocationID");
    module_.Decorate(tess_invocation_id_var_, spv::Decoration::BuiltIn,
                     spv::BuiltIn::InvocationId);
    AddInterface(tess_invocation_id_var_);
    return tess_invocation_id_var_;
}

Sirit::Id Builder::TessLevelOuterVar() {
    if (tess_level_outer_var_.value != 0) {
        return tess_level_outer_var_;
    }
    tess_level_outer_var_ = module_.AddGlobalVariable(
        Ptr(spv::StorageClass::Output, module_.TypeArray(T(Basic::F32), ConstU32(4))),
        spv::StorageClass::Output);
    module_.Name(tess_level_outer_var_, "gl_TessLevelOuter");
    module_.Decorate(tess_level_outer_var_, spv::Decoration::BuiltIn,
                     spv::BuiltIn::TessLevelOuter);
    module_.Decorate(tess_level_outer_var_, spv::Decoration::Patch);
    AddInterface(tess_level_outer_var_);
    return tess_level_outer_var_;
}

Sirit::Id Builder::TessLevelInnerVar() {
    if (tess_level_inner_var_.value != 0) {
        return tess_level_inner_var_;
    }
    tess_level_inner_var_ = module_.AddGlobalVariable(
        Ptr(spv::StorageClass::Output, module_.TypeArray(T(Basic::F32), ConstU32(2))),
        spv::StorageClass::Output);
    module_.Name(tess_level_inner_var_, "gl_TessLevelInner");
    module_.Decorate(tess_level_inner_var_, spv::Decoration::BuiltIn,
                     spv::BuiltIn::TessLevelInner);
    module_.Decorate(tess_level_inner_var_, spv::Decoration::Patch);
    AddInterface(tess_level_inner_var_);
    return tess_level_inner_var_;
}

} // namespace GcnV2::Spirv
