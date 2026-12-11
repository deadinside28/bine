// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "shader/v2/spirv/spirv_aux.h"
#include <cassert>

#include <sirit/sirit.h>

#include <string>
#include <utility>
#include <tuple>
#include <span>
#include <set>
#include <map>

namespace GcnV2::Spirv {

namespace {

using Sirit::Id;

constexpr u32 kSpirv15 = 0x00010500u;

struct TypeCache {
    Id c_one_f32;
    Id c_neg_one_f32;
    Id c_zero_s32;
    Id per_vertex_struct;
    Id t_vec4;
    Id t_vec3;
    Id t_vec2;
    Id t_bvec2;
    Id t_s32;
    Id t_u32;
    Id t_f32;
    Id t_bool;
    Id t_void;

    void Init(Sirit::Module& mod) {
        t_bool = mod.TypeBool();
        t_void = mod.TypeVoid();
        t_s32 = mod.TypeInt(32, true);
        t_u32 = mod.TypeUInt(32U);
        t_f32 = mod.TypeFloat(32U);
        t_bvec2 = mod.TypeVector(t_bool, 2U);
        t_vec2 = mod.TypeVector(t_f32, 2U);
        t_vec3 = mod.TypeVector(t_f32, 3U);
        t_vec4 = mod.TypeVector(t_f32, 4U);
        c_one_f32 = mod.Constant(t_f32, 1.0f);
        c_neg_one_f32 = mod.Constant(t_f32, -1.0f);
        c_zero_s32 = mod.Constant(t_s32, 0);

        const Id dist_arr = mod.TypeArray(t_f32, mod.Constant(t_u32, 1U));
        per_vertex_struct = mod.TypeStruct(t_vec4, t_f32, dist_arr, dist_arr);
        mod.Decorate(per_vertex_struct, spv::Decoration::Block);
        const auto bind_builtin = [&](u32 idx, spv::BuiltIn b) {
            mod.MemberDecorate(per_vertex_struct, idx, spv::Decoration::BuiltIn,
                               static_cast<u32>(b));
        };
        bind_builtin(0U, spv::BuiltIn::Position);
        bind_builtin(1U, spv::BuiltIn::PointSize);
        bind_builtin(2U, spv::BuiltIn::ClipDistance);
        bind_builtin(3U, spv::BuiltIn::CullDistance);
    }
};

class PatchPassthroughEmitter final : public Sirit::Module {
public:
    explicit PatchPassthroughEmitter(std::span<const u32> locations_in)
        : Sirit::Module{kSpirv15}, attr_locations(locations_in.begin(), locations_in.end()) {
        tc.Init(*this);
    }

    void Build(AuxTessKind kind) {
        const auto model = kind == AuxTessKind::PassthroughTES
                               ? spv::ExecutionModel::TessellationEvaluation
                               : spv::ExecutionModel::TessellationControl;
        BeginShaderEntry(model);
        switch (kind) {
        case AuxTessKind::QuadListTCS:
            EmitQuadTcsBody();
            break;
        case AuxTessKind::RectListTCS:
            EmitRectTcsBody();
            break;
        case AuxTessKind::PassthroughTES:
            EmitTesBody();
            break;
        }
        OpReturn();
        OpFunctionEnd();
    }

private:
    Id ConstS32(s32 v) { return Constant(tc.t_s32, v); }

    Id DeclareIoVar(spv::StorageClass sc, Id pointee) {
        const Id var = AddGlobalVariable(TypePointer(sc, pointee), sc);
        iface_vars.push_back(var);
        return var;
    }

    Id LoadIndexedVec4(Id ptr_ty, Id base_var, Id idx0, Id idx1 = {}) {
        const Id ptr = (idx1.value == 0) ? OpAccessChain(ptr_ty, base_var, idx0)
                                         : OpAccessChain(ptr_ty, base_var, idx0, idx1);
        return OpLoad(tc.t_vec4, ptr);
    }

    void StoreUnitTessFactors() {
        const Id ptr_out_f32 = TypePointer(spv::StorageClass::Output, tc.t_f32);
        const auto fill_array = [&](Id arr_var, s32 len) {
            for (s32 k = 0; k < len; ++k) {
                OpStore(OpAccessChain(ptr_out_f32, arr_var, ConstS32(k)), tc.c_one_f32);
            }
        };
        fill_array(var_tess_outer, 4);
        fill_array(var_tess_inner, 2);
    }

    Id AddDecoratedVar(spv::StorageClass sc, Id type, spv::Decoration dec, u32 val) {
        const Id sym = DeclareIoVar(sc, type);
        Decorate(sym, dec, val);
        return sym;
    }

    void SetupTcsHeader(Id entry_fn) {
        AddExecutionMode(entry_fn, spv::ExecutionMode::OutputVertices, 4U);
        var_invoc_id = AddDecoratedVar(spv::StorageClass::Input, tc.t_s32, spv::Decoration::BuiltIn,
                                       static_cast<u32>(spv::BuiltIn::InvocationId));
        var_gl_out = DeclareIoVar(spv::StorageClass::Output,
                                  TypeArray(tc.per_vertex_struct, Constant(tc.t_u32, 4U)));
        var_tess_inner = DeclareIoVar(spv::StorageClass::Output,
                                      TypeArray(tc.t_f32, Constant(tc.t_u32, 2U)));
        var_tess_outer = DeclareIoVar(spv::StorageClass::Output,
                                      TypeArray(tc.t_f32, Constant(tc.t_u32, 4U)));
        for (const auto& [var, builtin] :
             {std::pair{var_tess_inner, spv::BuiltIn::TessLevelInner},
              std::pair{var_tess_outer, spv::BuiltIn::TessLevelOuter}}) {
            Decorate(var, spv::Decoration::Patch);
            Decorate(var, spv::Decoration::BuiltIn, static_cast<u32>(builtin));
        }
    }

    void SetupTesHeader(Id entry_fn) {
        var_tess_coord = AddDecoratedVar(spv::StorageClass::Input, tc.t_vec3,
                                         spv::Decoration::BuiltIn,
                                         static_cast<u32>(spv::BuiltIn::TessCoord));
        var_gl_vertex_out = DeclareIoVar(spv::StorageClass::Output, tc.per_vertex_struct);
        for (const auto mode : {spv::ExecutionMode::SpacingEqual, spv::ExecutionMode::VertexOrderCw,
                                spv::ExecutionMode::Quads}) {
            AddExecutionMode(entry_fn, mode);
        }
    }

    void AllocateAttributeVars(bool is_tcs) {
        const Id in_arr = TypeArray(tc.t_vec4, ConstS32(32));
        const Id out_ty = is_tcs ? TypeArray(tc.t_vec4, ConstS32(4)) : tc.t_vec4;
        var_in_attrs.reserve(attr_locations.size());
        var_out_attrs.reserve(attr_locations.size());
        for (const u32 loc : attr_locations) {
            var_in_attrs.push_back(
                AddDecoratedVar(spv::StorageClass::Input, in_arr, spv::Decoration::Location, loc));
            var_out_attrs.push_back(
                AddDecoratedVar(spv::StorageClass::Output, out_ty, spv::Decoration::Location, loc));
        }
    }

    void BeginShaderEntry(spv::ExecutionModel model) {
        for (const auto cap : {spv::Capability::Shader, spv::Capability::Tessellation}) {
            AddCapability(cap);
        }
        const Id entry_fn = OpFunction(tc.t_void, spv::FunctionControlMask::MaskNone,
                                       TypeFunction(tc.t_void));
        const bool is_tcs = (model == spv::ExecutionModel::TessellationControl);
        if (is_tcs) {
            SetupTcsHeader(entry_fn);
        } else {
            SetupTesHeader(entry_fn);
        }

        var_gl_in = DeclareIoVar(spv::StorageClass::Input,
                                 TypeArray(tc.per_vertex_struct, Constant(tc.t_u32, 32U)));
        AllocateAttributeVars(is_tcs);
        AddEntryPoint(model, entry_fn, "main", iface_vars);
        AddLabel(OpLabel());
    }

    /// Rect list passes 3 vertices; opposite corner weights {-1, +1, +1}.
    void EmitRectTcsBody() {
        StoreUnitTessFactors();
        const Id ptr_in_v4 = TypePointer(spv::StorageClass::Input, tc.t_vec4);
        const Id ptr_out_v4 = TypePointer(spv::StorageClass::Output, tc.t_vec4);

        std::array<Id, 3> tri_pos{};
        std::array<Id, 3> edge_match{};
        for (s32 v = 0; v < 3; ++v) {
            tri_pos[v] = LoadIndexedVec4(ptr_in_v4, var_gl_in, ConstS32(v), tc.c_zero_s32);
        }
        const auto extract_xy = [&](Id vec4_val) {
            return OpVectorShuffle(tc.t_vec2, vec4_val, vec4_val, 0U, 1U);
        };
        for (s32 v = 0; v < 3; ++v) {
            const Id a_xy = extract_xy(tri_pos[v]);
            const Id b_xy = extract_xy(tri_pos[(v + 1) % 3]);
            edge_match[v] = OpFOrdEqual(tc.t_bvec2, a_xy, b_xy);
        }

        std::array<Id, 3> corner_flag{};
        std::array<Id, 3> coeff{};
        const auto axis_bit = [&](Id pair_vec, u32 comp) {
            return OpCompositeExtract(tc.t_bool, pair_vec, comp);
        };
        for (s32 v = 0; v < 3; ++v) {
            const Id prev = edge_match[(v + 2) % 3];
            const Id ortho_a = OpLogicalAnd(tc.t_bool, axis_bit(edge_match[v], 0U), axis_bit(prev, 1U));
            const Id ortho_b = OpLogicalAnd(tc.t_bool, axis_bit(edge_match[v], 1U), axis_bit(prev, 0U));
            corner_flag[v] = OpLogicalOr(tc.t_bool, ortho_a, ortho_b);
            coeff[v] = OpSelect(tc.t_f32, corner_flag[v], tc.c_neg_one_f32, tc.c_one_f32);
        }

        const auto reflect_corner = [&](Id v0, Id v1, Id v2) {
            return OpFAdd(tc.t_vec4,
                          OpFAdd(tc.t_vec4, OpVectorTimesScalar(tc.t_vec4, v0, coeff[0]),
                                 OpVectorTimesScalar(tc.t_vec4, v1, coeff[1])),
                          OpVectorTimesScalar(tc.t_vec4, v2, coeff[2]));
        };

        Id origin_idx = OpSelect(tc.t_s32, corner_flag[2], ConstS32(2), tc.c_zero_s32);
        origin_idx = OpSelect(tc.t_s32, corner_flag[1], ConstS32(1), origin_idx);

        const Id lane_id = OpLoad(tc.t_s32, var_invoc_id);
        const Id emit_fourth = OpIEqual(tc.t_bool, lane_id, ConstS32(3));
        const Id wrapped = OpSMod(tc.t_s32, OpIAdd(tc.t_s32, origin_idx, lane_id), ConstS32(3));

        const Id ref_pos = reflect_corner(tri_pos[0], tri_pos[1], tri_pos[2]);
        const Id passthrough_pos = LoadIndexedVec4(ptr_in_v4, var_gl_in, wrapped, tc.c_zero_s32);
        OpStore(OpAccessChain(ptr_out_v4, var_gl_out, lane_id, tc.c_zero_s32),
                OpSelect(tc.t_vec4, emit_fourth, ref_pos, passthrough_pos));

        for (size_t a = 0; a < var_in_attrs.size(); ++a) {
            const Id a0 = LoadIndexedVec4(ptr_in_v4, var_in_attrs[a], tc.c_zero_s32);
            const Id a1 = LoadIndexedVec4(ptr_in_v4, var_in_attrs[a], ConstS32(1));
            const Id a2 = LoadIndexedVec4(ptr_in_v4, var_in_attrs[a], ConstS32(2));
            const Id reflected = reflect_corner(a0, a1, a2);
            const Id copied = LoadIndexedVec4(ptr_in_v4, var_in_attrs[a], wrapped);
            OpStore(OpAccessChain(ptr_out_v4, var_out_attrs[a], lane_id),
                    OpSelect(tc.t_vec4, emit_fourth, reflected, copied));
        }
    }

    /// Reorders quad list corners to {1, 2, 0, 3} to match Vulkan quad domain ordering.
    void EmitQuadTcsBody() {
        const Id idx_arr_ty = TypeArray(tc.t_s32, ConstS32(4));
        const Id map_init =
            ConstantComposite(idx_arr_ty, ConstS32(1), ConstS32(2), ConstS32(0), ConstS32(3));
        const Id map_var = AddLocalVariable(TypePointer(spv::StorageClass::Function, idx_arr_ty),
                                            spv::StorageClass::Function, map_init);
        StoreUnitTessFactors();
        const Id out_slot = OpLoad(tc.t_s32, var_invoc_id);
        const Id fn_s32_ptr = TypePointer(spv::StorageClass::Function, tc.t_s32);
        const Id src_slot = OpLoad(tc.t_s32, OpAccessChain(fn_s32_ptr, map_var, out_slot));

        const Id out_ptr = TypePointer(spv::StorageClass::Output, tc.t_vec4);
        const Id in_ptr = TypePointer(spv::StorageClass::Input, tc.t_vec4);
        for (size_t a = 0; a < var_in_attrs.size(); ++a) {
            OpStore(OpAccessChain(out_ptr, var_out_attrs[a], out_slot),
                    LoadIndexedVec4(in_ptr, var_in_attrs[a], src_slot));
        }
        OpStore(OpAccessChain(out_ptr, var_gl_out, out_slot, tc.c_zero_s32),
                LoadIndexedVec4(in_ptr, var_gl_in, src_slot, tc.c_zero_s32));
    }

    void EmitTesBody() {
        const Id in_f32_ptr = TypePointer(spv::StorageClass::Input, tc.t_f32);
        const Id u_f = OpLoad(tc.t_f32, OpAccessChain(in_f32_ptr, var_tess_coord, tc.c_zero_s32));
        const Id v_f = OpLoad(tc.t_f32, OpAccessChain(in_f32_ptr, var_tess_coord, ConstS32(1)));
        const Id row = OpIMul(tc.t_s32, OpConvertFToS(tc.t_s32, v_f), ConstS32(2));
        const Id cp = OpIAdd(tc.t_s32, row, OpConvertFToS(tc.t_s32, u_f));

        const Id in_vec4_ptr = TypePointer(spv::StorageClass::Input, tc.t_vec4);
        const Id out_vec4_ptr = TypePointer(spv::StorageClass::Output, tc.t_vec4);
        for (size_t a = 0; a < var_in_attrs.size(); ++a) {
            OpStore(var_out_attrs[a], LoadIndexedVec4(in_vec4_ptr, var_in_attrs[a], cp));
        }
        OpStore(OpAccessChain(out_vec4_ptr, var_gl_vertex_out, tc.c_zero_s32),
                LoadIndexedVec4(in_vec4_ptr, var_gl_in, cp, tc.c_zero_s32));
    }

    std::vector<u32> attr_locations;
    TypeCache tc{};
    Id var_gl_in{};
    Id var_gl_out{};
    Id var_gl_vertex_out{};
    Id var_tess_inner{};
    Id var_tess_outer{};
    Id var_tess_coord{};
    Id var_invoc_id{};
    std::vector<Id> var_in_attrs;
    std::vector<Id> var_out_attrs;
    std::vector<Id> iface_vars;
};

class ClipDiscardFragmentEmitter final : public Sirit::Module {
public:
    explicit ClipDiscardFragmentEmitter(std::span<const std::pair<u8, u8>> planes)
        : Sirit::Module{kSpirv15}, entries(planes.begin(), planes.end()) {}

    void EmitClipHeader(Id entry_fn, std::span<const Id> iface) {
        AddExtension("SPV_EXT_demote_to_helper_invocation");
        AddCapability(spv::Capability::Shader);
        AddCapability(spv::Capability::DemoteToHelperInvocation);
        SetMemoryModel(spv::AddressingModel::Logical, spv::MemoryModel::GLSL450);
        AddEntryPoint(spv::ExecutionModel::Fragment, entry_fn, "main", iface);
        AddExecutionMode(entry_fn, spv::ExecutionMode::OriginUpperLeft);
        AddLabel(OpLabel());
    }

    void Build() {
        std::set<u8> loc_set;
        for (const auto& [loc, comp] : entries) {
            loc_set.insert(loc);
        }
        assert(loc_set.size() <= 2 && "clip discard supports at most two vec4 locations");

        const Id t_void = TypeVoid();
        const Id t_bool = TypeBool();
        const Id t_f32 = TypeFloat(32U);
        const Id t_vec4 = TypeVector(t_f32, 4U);
        const Id c_zero = Constant(t_f32, 0.0f);

        const Id fn = OpFunction(t_void, spv::FunctionControlMask::MaskNone, TypeFunction(t_void));
        const Id ptr_in = TypePointer(spv::StorageClass::Input, t_vec4);

        const std::vector<u8> locs(loc_set.begin(), loc_set.end());
        std::array<Id, 2> input_syms{};
        for (size_t idx = 0; idx < locs.size(); ++idx) {
            input_syms[idx] = AddGlobalVariable(ptr_in, spv::StorageClass::Input);
            Decorate(input_syms[idx], spv::Decoration::Location, locs[idx]);
            Name(input_syms[idx], "ccdist" + std::to_string(idx) + "_in");
        }
        EmitClipHeader(fn, std::span<const Id>(input_syms.data(), locs.size()));

        std::map<u8, Id> loaded_vecs;
        for (size_t idx = 0; idx < locs.size(); ++idx) {
            const Id vec_id = OpLoad(t_vec4, input_syms[idx]);
            Name(vec_id, "ccdist" + std::to_string(idx));
            loaded_vecs.emplace(locs[idx], vec_id);
        }

        for (const auto& [loc, comp] : entries) {
            const Id comp_val = OpCompositeExtract(t_f32, loaded_vecs.at(loc), comp);
            Name(comp_val, "plane" + std::to_string(static_cast<u32>(loc) * 4U + comp));
            const Id below_zero = OpFOrdLessThan(t_bool, comp_val, c_zero);
            const Id bb_kill = OpLabel();
            const Id bb_keep = OpLabel();
            OpSelectionMerge(bb_keep, spv::SelectionControlMask::MaskNone);
            OpBranchConditional(below_zero, bb_kill, bb_keep);
            AddLabel(bb_kill);
            OpDemoteToHelperInvocationEXT();
            OpBranch(bb_keep);
            AddLabel(bb_keep);
        }
        OpReturn();
        OpFunctionEnd();
    }

private:
    std::vector<std::pair<u8, u8>> entries;
};

} // namespace

std::vector<u32> EmitAuxTessShader(AuxTessKind kind, std::span<const u32> param_locations) {
    PatchPassthroughEmitter emitter{param_locations};
    emitter.Build(kind);
    return emitter.Assemble();
}

std::vector<u32> EmitDiscardFragmentShader(std::span<const std::pair<u8, u8>> clip_components) {
    ClipDiscardFragmentEmitter emitter{clip_components};
    emitter.Build();
    return emitter.Assemble();
}

} // namespace GcnV2::Spirv
