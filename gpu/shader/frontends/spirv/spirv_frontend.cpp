// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "shader/frontends/spirv/spirv_frontend.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <map>
#include <spirv/unified1/GLSL.std.450.h>
#include <spirv/unified1/spirv.hpp11>
#include <unordered_map>
#include <unordered_set>

#include "shader/v2/cfg/dominators.h"
#include "shader/v2/cfg/loops.h"
#include "shader/v2/cfg/structure.h"

namespace GcnV2::Frontends::Spirv {

namespace {

constexpr u32 kSpirvMagic = 0x07230203u;
constexpr u16 kUniformBase = 0;
constexpr u16 kUniformCount = 128;
constexpr u16 kVaryingBase = 128;
constexpr u16 kVaryingCount = 512;

constexpr Ir::RegisterModel kSpirvRegisterModel = [] {
    Ir::RegisterModel m{};
    m.native_wave_size = 32;
    m.bank_count = 2;
    m.banks[0] = Ir::RegBankDesc{
        .id = 0,
        .name_prefix = "u",
        .count = kUniformCount,
        .base_var = kUniformBase,
        .value_type = Ir::Type::B32,
        .is_uniform = true,
    };
    m.banks[1] = Ir::RegBankDesc{
        .id = 1,
        .name_prefix = "v",
        .count = kVaryingCount,
        .base_var = kVaryingBase,
        .value_type = Ir::Type::B32,
        .is_uniform = false,
    };
    m.exec_var = Ir::kInvalidVar;
    m.cond_var = Ir::kInvalidVar;
    m.carry_var = Ir::kInvalidVar;
    m.aux_var = Ir::kInvalidVar;
    m.total_vars = kUniformCount + kVaryingCount;
    return m;
}();

enum class SpvTypeKind : u8 {
    Unknown = 0,
    Void,
    Bool,
    Int,
    Float,
    Vector,
    Matrix,
    Array,
    RuntimeArray,
    Struct,
    Pointer,
    Image,
    Sampler,
    SampledImage,
};

struct SpvType {
    SpvTypeKind kind = SpvTypeKind::Unknown;
    u32 width = 32;
    bool is_signed = false;
    u32 elem_type = 0;
    u32 count = 0; // vector components, matrix columns, or fixed array length
    spv::StorageClass storage_class = spv::StorageClass::Generic;
    spv::Dim image_dim = spv::Dim::Dim2D;
    bool image_depth = false;
    bool image_arrayed = false;
    bool image_ms = false;
    u32 image_sampled = 1;
    std::vector<u32> members;
};

struct VarDecorations {
    std::optional<u32> location;
    u32 component = 0;
    std::optional<spv::BuiltIn> builtin;
    std::optional<u32> descriptor_set;
    std::optional<u32> binding;
    std::optional<u32> array_stride;
    std::optional<u32> matrix_stride;
    bool row_major = false;
    bool flat = false;
    bool no_perspective = false;
    bool centroid = false;
    bool sample = false;
    bool block = false;
    bool buffer_block = false;
    std::unordered_map<u32, u32> member_offsets;
    std::unordered_map<u32, spv::BuiltIn> member_builtins;
    std::unordered_map<u32, u32> member_matrix_strides;
    std::unordered_set<u32> member_row_major;
};

struct ConstVal {
    u32 type_id = 0;
    std::vector<u32> words; // scalar/vector/matrix flattened 32-bit words
};

/// Multi-component SSA vector/matrix value in IR (up to 16 scalar lanes for a 4x4 matrix).
struct IrVec {
    Ir::Type scalar_type = Ir::Type::F32;
    u32 count = 0;
    std::array<u32, 16> comps{};

    IrVec() {
        comps.fill(Ir::NoValue);
    }

    [[nodiscard]] bool Valid() const noexcept {
        return count > 0 && comps[0] != Ir::NoValue;
    }
};

struct AccessChainInfo {
    u32 base_var = 0;
    spv::StorageClass storage = spv::StorageClass::Generic;
    u32 pointee_type = 0;
    u32 static_byte_offset = 0;
    u32 dynamic_byte_offset = Ir::NoValue; // IR value (B32) added to byte offset
    u32 dynamic_index = Ir::NoValue;       // Raw index IR value before stride scaling
    u32 dynamic_stride = 0;
    std::optional<spv::BuiltIn> builtin;
    std::optional<u32> location;
    u32 component_offset = 0;
    bool matrix_row_major = false;
    u32 matrix_stride = 16;
};

struct GlobalVarInfo {
    u32 id = 0;
    u32 ptr_type = 0;
    u32 value_type = 0;
    u32 initializer_id = 0;
    spv::StorageClass storage = spv::StorageClass::Generic;
    u32 resource_slot = Core::NoResourceSlot;
    u32 sampler_slot = Core::NoResourceSlot; // for OpTypeSampledImage combined bindings
    std::array<u32, 16> entry_vals{};        // pre-materialized Entry IR values for Inputs
    std::unordered_map<u32, std::array<u32, 16>> member_entry_vals; // struct inputs
    std::array<u32, 16> output_vals{};       // accumulated stores to Output variables
    u32 output_mask = 0;
    std::unordered_map<u32, std::array<u32, 4>> builtin_outputs; // BuiltIn -> vec4 components
    std::unordered_map<u32, u32> builtin_output_masks;

    GlobalVarInfo() {
        entry_vals.fill(Ir::NoValue);
        output_vals.fill(Ir::NoValue);
    }
};

[[nodiscard]] Core::ShaderStage MapExecutionModel(spv::ExecutionModel model,
                                                  Core::ShaderStage fallback) noexcept {
    switch (model) {
    case spv::ExecutionModel::Vertex:
        return Core::ShaderStage::Vertex;
    case spv::ExecutionModel::Fragment:
        return Core::ShaderStage::Fragment;
    case spv::ExecutionModel::GLCompute:
        return Core::ShaderStage::Compute;
    case spv::ExecutionModel::Geometry:
        return Core::ShaderStage::Geometry;
    case spv::ExecutionModel::TessellationControl:
        return Core::ShaderStage::TessControl;
    case spv::ExecutionModel::TessellationEvaluation:
        return Core::ShaderStage::TessEval;
    default:
        return fallback;
    }
}

[[nodiscard]] Core::ImageDim MapImageDim(spv::Dim dim) noexcept {
    switch (dim) {
    case spv::Dim::Dim1D:
        return Core::ImageDim::Dim1D;
    case spv::Dim::Dim3D:
        return Core::ImageDim::Dim3D;
    default:
        return Core::ImageDim::Dim2D;
    }
}

class ModuleLifter {
public:
    explicit ModuleLifter(std::span<const u32> words, Core::ShaderStage stage_hint)
        : words_(words), stage_hint_(stage_hint) {}

    Core::FrontendOutput Lift() {
        Core::FrontendOutput out{};
        out.ir = Ir::Program{&kSpirvRegisterModel};
        if (words_.size() < 5 || words_[0] != kSpirvMagic) {
            out.reason = "invalid_spirv_header";
            out.detail = "missing SPIR-V magic word 0x07230203";
            return out;
        }
        bound_ = words_[3];
        if (bound_ == 0 || bound_ > (1u << 22)) {
            out.reason = "invalid_spirv_bound";
            return out;
        }

        if (!ScanDeclarations()) {
            out.reason = "spirv_scan_failed";
            out.detail = error_detail_;
            return out;
        }

        out.stage_interface.stage = stage_;
        out.stage_interface.subgroup_size = subgroup_size_;
        out.stage_interface.local_size = local_size_;
        out.stage_interface.export_pos0_target = 12;
        out.stage_interface.export_first_param_target = 32;
        out.stage_interface.export_null_target = 9;
        out.stage_interface.num_color_exports = 0;

        SetupGlobalsAndInterface(out);

        if (!BuildCfgAndIr(out)) {
            out.reason = "spirv_ir_lift_failed";
            out.detail = error_detail_;
            return out;
        }

        // Compute canonical stage hints via neutral planners.
        const Plan::UpscaleHints up =
            Plan::AnalyzeUpscale(out.ir, out.resources, out.node_slots, out.node_sampler_slots,
                                 out.stage_interface);
        out.hints.vs_role = static_cast<Core::VsRoleHint>(up.vs_role);
        out.hints.ps_class = static_cast<Core::PsMaterialHint>(up.ps_class);
        out.hints.screen_sampling = up.screen_sampling != 0;
        out.hints.mrt_color_mask = up.mrt_color_mask;
        out.hints.mrt_normal_mask = up.mrt_normal_mask;
        out.hints.mrt_depth_vel_mask = up.mrt_depth_vel_mask;
        out.hints.surface_uv_mask = up.surface_uv_mask;
        out.hints.sampler_surface_mask = up.sampler_surface_mask;
        out.hints.requires_wave64 = Plan::RequiresWave64(out.ir, out.stage_interface.stage);
        out.ok = true;
        return out;
    }

private:
    struct RawInst {
        spv::Op op = spv::Op::OpNop;
        u32 word_offset = 0;
        u32 len = 0;
    };

    struct RawBlock {
        u32 label_id = 0;
        u32 index = 0;
        std::vector<size_t> inst_indices; // indices into entry_insts_
    };

    std::span<const u32> words_;
    Core::ShaderStage stage_hint_;
    Core::ShaderStage stage_ = Core::ShaderStage::Vertex;
    u32 bound_ = 0;
    u32 entry_fn_id_ = 0;
    u32 glsl_ext_id_ = 0;
    u32 subgroup_size_ = 32;
    std::array<u32, 3> local_size_{1, 1, 1};
    std::string error_detail_;

    std::unordered_map<u32, SpvType> types_;
    std::unordered_map<u32, VarDecorations> decos_;
    std::unordered_map<u32, ConstVal> consts_;
    std::unordered_map<u32, GlobalVarInfo> globals_;
    std::vector<u32> global_order_;

    struct HelperFnDef {
        std::vector<u32> param_ids;
        std::vector<std::pair<u32, u32>> body_spans;
    };

    std::unordered_map<u32, u32> result_types_; // spv result_id -> type_id
    std::unordered_map<u32, HelperFnDef> helper_fns_;

    // Entry function body
    std::vector<std::pair<u32, u32>> entry_inst_spans_; // (offset, len)
    std::vector<RawBlock> raw_blocks_;
    std::unordered_map<u32, u32> block_by_label_;

    u16 next_uniform_var_ = kUniformBase;
    u16 next_varying_var_ = kVaryingBase;

    u32 AllocVaryingVar() noexcept {
        if (next_varying_var_ < kVaryingBase + kVaryingCount) {
            return next_varying_var_++;
        }
        return kVaryingBase + kVaryingCount - 1u;
    }

    [[nodiscard]] u32 TypeWordCount(u32 type_id, u32 depth = 0) const noexcept {
        if (depth > 8) {
            return 1;
        }
        const auto it = types_.find(type_id);
        if (it == types_.end()) {
            return 1;
        }
        const SpvType& t = it->second;
        switch (t.kind) {
        case SpvTypeKind::Bool:
        case SpvTypeKind::Int:
        case SpvTypeKind::Float:
            return t.width == 64 ? 2u : 1u;
        case SpvTypeKind::Vector:
            return std::min<u32>(t.count * TypeWordCount(t.elem_type, depth + 1), 16u);
        case SpvTypeKind::Matrix:
        case SpvTypeKind::Array:
            return std::min<u32>(t.count * TypeWordCount(t.elem_type, depth + 1), 16u);
        case SpvTypeKind::Struct: {
            u32 total = 0;
            for (const u32 m : t.members) {
                total += TypeWordCount(m, depth + 1);
            }
            return std::clamp<u32>(total, 1u, 16u);
        }
        default:
            return 1;
        }
    }

    [[nodiscard]] u32 CompositeFlatWordOffset(u32 root_type_id,
                                              std::span<const u32> indices) const noexcept {
        u32 flat = 0;
        u32 cur_ty = root_type_id;
        for (const u32 idx : indices) {
            const auto it = types_.find(cur_ty);
            if (it == types_.end()) {
                flat += idx;
                break;
            }
            const SpvType& t = it->second;
            if (t.kind == SpvTypeKind::Struct) {
                for (u32 m = 0; m < idx && m < t.members.size(); ++m) {
                    flat += TypeWordCount(t.members[m]);
                }
                if (idx < t.members.size()) {
                    cur_ty = t.members[idx];
                } else {
                    break;
                }
            } else if (t.kind == SpvTypeKind::Matrix || t.kind == SpvTypeKind::Array) {
                const u32 elem_w = TypeWordCount(t.elem_type);
                flat += idx * elem_w;
                cur_ty = t.elem_type;
            } else if (t.kind == SpvTypeKind::Vector) {
                const u32 elem_w = TypeWordCount(t.elem_type);
                flat += idx * elem_w;
                cur_ty = t.elem_type;
            } else {
                flat += idx;
                break;
            }
        }
        return flat;
    }

    [[nodiscard]] u32 TypeByteSize(u32 type_id, u32 depth = 0) const noexcept {
        if (depth > 8) {
            return 4;
        }
        const auto it = types_.find(type_id);
        if (it == types_.end()) {
            return 4;
        }
        const SpvType& t = it->second;
        switch (t.kind) {
        case SpvTypeKind::Bool:
            return 4;
        case SpvTypeKind::Int:
        case SpvTypeKind::Float:
            return std::max<u32>(t.width / 8u, 1u);
        case SpvTypeKind::Vector:
            return t.count * TypeByteSize(t.elem_type, depth + 1);
        case SpvTypeKind::Matrix: {
            const auto dit = decos_.find(type_id);
            const u32 mstride =
                (dit != decos_.end() && dit->second.matrix_stride.has_value())
                    ? *dit->second.matrix_stride
                    : 16u;
            return t.count * mstride;
        }
        case SpvTypeKind::Array: {
            const auto dit = decos_.find(type_id);
            const u32 stride =
                (dit != decos_.end() && dit->second.array_stride.has_value())
                    ? *dit->second.array_stride
                    : TypeByteSize(t.elem_type, depth + 1);
            return t.count * stride;
        }
        case SpvTypeKind::Struct: {
            u32 end_byte = 0;
            const auto dit = decos_.find(type_id);
            for (u32 m = 0; m < t.members.size(); ++m) {
                u32 m_off = end_byte;
                if (dit != decos_.end()) {
                    if (const auto oit = dit->second.member_offsets.find(m);
                        oit != dit->second.member_offsets.end()) {
                        m_off = oit->second;
                    }
                }
                end_byte = std::max(end_byte, m_off + TypeByteSize(t.members[m], depth + 1));
            }
            return (end_byte + 15u) & ~15u;
        }
        default:
            return 4;
        }
    }

    [[nodiscard]] Ir::Type ScalarIrType(u32 type_id, u32 depth = 0) const noexcept {
        if (depth > 8) {
            return Ir::Type::B32;
        }
        const auto it = types_.find(type_id);
        if (it == types_.end()) {
            return Ir::Type::B32;
        }
        const SpvType& t = it->second;
        switch (t.kind) {
        case SpvTypeKind::Bool:
            return Ir::Type::U1;
        case SpvTypeKind::Int:
            return t.width == 64 ? Ir::Type::B64 : Ir::Type::B32;
        case SpvTypeKind::Float:
            if (t.width == 16) {
                return Ir::Type::F16;
            }
            return t.width == 64 ? Ir::Type::F64 : Ir::Type::F32;
        case SpvTypeKind::Vector:
        case SpvTypeKind::Matrix:
        case SpvTypeKind::Array:
            return ScalarIrType(t.elem_type, depth + 1);
        default:
            return Ir::Type::B32;
        }
    }

    [[nodiscard]] Core::NumericClass ScalarNumericClass(u32 type_id, u32 depth = 0) const noexcept {
        if (depth > 8) {
            return Core::NumericClass::Float;
        }
        const auto it = types_.find(type_id);
        if (it == types_.end()) {
            return Core::NumericClass::Float;
        }
        const SpvType& t = it->second;
        if (t.kind == SpvTypeKind::Int) {
            return t.is_signed ? Core::NumericClass::Sint : Core::NumericClass::Uint;
        }
        if (t.kind == SpvTypeKind::Vector || t.kind == SpvTypeKind::Array) {
            return ScalarNumericClass(t.elem_type, depth + 1);
        }
        return Core::NumericClass::Float;
    }

    bool ScanDeclarations() {
        bool in_entry_fn = false;
        u32 current_fn_id = 0;
        bool found_entry = false;

        for (size_t at = 5; at < words_.size();) {
            const u32 head = words_[at];
            const u32 len = head >> 16;
            const auto op = static_cast<spv::Op>(head & 0xFFFFu);
            if (len == 0 || at + len > words_.size()) {
                error_detail_ = "truncated SPIR-V instruction";
                return false;
            }

            if (current_fn_id != 0) {
                if (op == spv::Op::OpFunctionEnd) {
                    current_fn_id = 0;
                    in_entry_fn = false;
                } else if (in_entry_fn) {
                    entry_inst_spans_.emplace_back(u32(at), len);
                } else {
                    auto& hfn = helper_fns_[current_fn_id];
                    if (op == spv::Op::OpFunctionParameter && len >= 3) {
                        result_types_[words_[at + 2]] = words_[at + 1];
                        hfn.param_ids.push_back(words_[at + 2]);
                    } else {
                        hfn.body_spans.emplace_back(u32(at), len);
                    }
                }
                at += len;
                continue;
            }

            switch (op) {
            case spv::Op::OpExtInstImport: {
                if (len >= 3) {
                    const char* name = reinterpret_cast<const char*>(&words_[at + 2]);
                    const size_t max_chars = (len - 2) * 4;
                    if (std::strncmp(name, "GLSL.std.450", max_chars) == 0) {
                        glsl_ext_id_ = words_[at + 1];
                    }
                }
                break;
            }
            case spv::Op::OpEntryPoint: {
                if (len >= 4 && !found_entry) {
                    const auto model = static_cast<spv::ExecutionModel>(words_[at + 1]);
                    stage_ = MapExecutionModel(model, stage_hint_);
                    entry_fn_id_ = words_[at + 2];
                    found_entry = true;
                }
                break;
            }
            case spv::Op::OpExecutionMode: {
                if (len >= 3 && (entry_fn_id_ == 0 || words_[at + 1] == entry_fn_id_)) {
                    const auto mode = static_cast<spv::ExecutionMode>(words_[at + 2]);
                    if (mode == spv::ExecutionMode::LocalSize && len >= 6) {
                        local_size_ = {words_[at + 3], words_[at + 4], words_[at + 5]};
                    } else if (mode == spv::ExecutionMode::SubgroupSize && len >= 4) {
                        subgroup_size_ = words_[at + 3];
                    }
                }
                break;
            }
            case spv::Op::OpDecorate: {
                if (len >= 3) {
                    VarDecorations& d = decos_[words_[at + 1]];
                    const auto dec = static_cast<spv::Decoration>(words_[at + 2]);
                    ApplyDecoration(d, dec, at, len, 3);
                }
                break;
            }
            case spv::Op::OpMemberDecorate: {
                if (len >= 4) {
                    VarDecorations& d = decos_[words_[at + 1]];
                    const u32 member = words_[at + 2];
                    const auto dec = static_cast<spv::Decoration>(words_[at + 3]);
                    if (dec == spv::Decoration::Offset && len >= 5) {
                        d.member_offsets[member] = words_[at + 4];
                    } else if (dec == spv::Decoration::BuiltIn && len >= 5) {
                        d.member_builtins[member] = static_cast<spv::BuiltIn>(words_[at + 4]);
                    } else if (dec == spv::Decoration::MatrixStride && len >= 5) {
                        d.member_matrix_strides[member] = words_[at + 4];
                    } else if (dec == spv::Decoration::RowMajor) {
                        d.member_row_major.insert(member);
                    }
                }
                break;
            }
            case spv::Op::OpTypeVoid:
                if (len >= 2) {
                    SpvType t{};
                    t.kind = SpvTypeKind::Void;
                    types_[words_[at + 1]] = std::move(t);
                }
                break;
            case spv::Op::OpTypeBool:
                if (len >= 2) {
                    SpvType t{};
                    t.kind = SpvTypeKind::Bool;
                    t.width = 1;
                    types_[words_[at + 1]] = std::move(t);
                }
                break;
            case spv::Op::OpTypeInt:
                if (len >= 4) {
                    SpvType t{};
                    t.kind = SpvTypeKind::Int;
                    t.width = words_[at + 2];
                    t.is_signed = words_[at + 3] != 0;
                    types_[words_[at + 1]] = std::move(t);
                }
                break;
            case spv::Op::OpTypeFloat:
                if (len >= 3) {
                    SpvType t{};
                    t.kind = SpvTypeKind::Float;
                    t.width = words_[at + 2];
                    types_[words_[at + 1]] = std::move(t);
                }
                break;
            case spv::Op::OpTypeVector:
                if (len >= 4) {
                    SpvType t{};
                    t.kind = SpvTypeKind::Vector;
                    t.elem_type = words_[at + 2];
                    t.count = words_[at + 3];
                    types_[words_[at + 1]] = std::move(t);
                }
                break;
            case spv::Op::OpTypeMatrix:
                if (len >= 4) {
                    SpvType t{};
                    t.kind = SpvTypeKind::Matrix;
                    t.elem_type = words_[at + 2];
                    t.count = words_[at + 3];
                    types_[words_[at + 1]] = std::move(t);
                }
                break;
            case spv::Op::OpTypeArray:
                if (len >= 4) {
                    u32 arr_len = 1;
                    if (const auto cit = consts_.find(words_[at + 3]);
                        cit != consts_.end() && !cit->second.words.empty()) {
                        arr_len = std::max<u32>(cit->second.words[0], 1u);
                    }
                    SpvType t{};
                    t.kind = SpvTypeKind::Array;
                    t.elem_type = words_[at + 2];
                    t.count = arr_len;
                    types_[words_[at + 1]] = std::move(t);
                }
                break;
            case spv::Op::OpTypeRuntimeArray:
                if (len >= 3) {
                    SpvType t{};
                    t.kind = SpvTypeKind::RuntimeArray;
                    t.elem_type = words_[at + 2];
                    types_[words_[at + 1]] = std::move(t);
                }
                break;
            case spv::Op::OpTypeStruct:
                if (len >= 2) {
                    SpvType st{};
                    st.kind = SpvTypeKind::Struct;
                    for (u32 i = 2; i < len; ++i) {
                        st.members.push_back(words_[at + i]);
                    }
                    types_[words_[at + 1]] = std::move(st);
                }
                break;
            case spv::Op::OpTypePointer:
                if (len >= 4) {
                    SpvType t{};
                    t.kind = SpvTypeKind::Pointer;
                    t.elem_type = words_[at + 3];
                    t.storage_class = static_cast<spv::StorageClass>(words_[at + 2]);
                    types_[words_[at + 1]] = std::move(t);
                }
                break;
            case spv::Op::OpTypeImage:
                if (len >= 9) {
                    SpvType t{};
                    t.kind = SpvTypeKind::Image;
                    t.elem_type = words_[at + 2];
                    t.image_dim = static_cast<spv::Dim>(words_[at + 3]);
                    t.image_depth = words_[at + 4] == 1u;
                    t.image_arrayed = words_[at + 5] != 0u;
                    t.image_ms = words_[at + 6] != 0u;
                    t.image_sampled = words_[at + 7];
                    types_[words_[at + 1]] = std::move(t);
                }
                break;
            case spv::Op::OpTypeSampler:
                if (len >= 2) {
                    SpvType t{};
                    t.kind = SpvTypeKind::Sampler;
                    types_[words_[at + 1]] = std::move(t);
                }
                break;
            case spv::Op::OpTypeSampledImage:
                if (len >= 3) {
                    SpvType t{};
                    t.kind = SpvTypeKind::SampledImage;
                    t.elem_type = words_[at + 2];
                    types_[words_[at + 1]] = std::move(t);
                }
                break;
            case spv::Op::OpConstantTrue:
            case spv::Op::OpSpecConstantTrue:
                if (len >= 3) consts_[words_[at + 2]] = ConstVal{words_[at + 1], {1u}};
                break;
            case spv::Op::OpConstantFalse:
            case spv::Op::OpSpecConstantFalse:
                if (len >= 3) consts_[words_[at + 2]] = ConstVal{words_[at + 1], {0u}};
                break;
            case spv::Op::OpConstantNull:
            case spv::Op::OpUndef:
                if (len >= 3) {
                    const u32 n = TypeWordCount(words_[at + 1]);
                    consts_[words_[at + 2]] = ConstVal{words_[at + 1], std::vector<u32>(n, 0u)};
                }
                break;
            case spv::Op::OpConstant:
            case spv::Op::OpSpecConstant:
                if (len >= 4) {
                    result_types_[words_[at + 2]] = words_[at + 1];
                    ConstVal cv{words_[at + 1], {}};
                    for (u32 i = 3; i < len; ++i) {
                        cv.words.push_back(words_[at + i]);
                    }
                    consts_[words_[at + 2]] = std::move(cv);
                }
                break;
            case spv::Op::OpConstantComposite:
            case spv::Op::OpSpecConstantComposite:
                if (len >= 3) {
                    result_types_[words_[at + 2]] = words_[at + 1];
                    ConstVal cv{words_[at + 1], {}};
                    for (u32 i = 3; i < len; ++i) {
                        if (const auto cit = consts_.find(words_[at + i]); cit != consts_.end()) {
                            cv.words.insert(cv.words.end(), cit->second.words.begin(),
                                            cit->second.words.end());
                        } else {
                            cv.words.push_back(0u);
                        }
                    }
                    consts_[words_[at + 2]] = std::move(cv);
                }
                break;
            case spv::Op::OpVariable:
                if (len >= 4) {
                    GlobalVarInfo gv;
                    gv.ptr_type = words_[at + 1];
                    gv.id = words_[at + 2];
                    gv.storage = static_cast<spv::StorageClass>(words_[at + 3]);
                    if (len >= 5) {
                        gv.initializer_id = words_[at + 4];
                    }
                    if (const auto pit = types_.find(gv.ptr_type); pit != types_.end()) {
                        gv.value_type = pit->second.elem_type;
                    }
                    result_types_[gv.id] = gv.ptr_type;
                    globals_[gv.id] = gv;
                    global_order_.push_back(gv.id);
                }
                break;
            case spv::Op::OpFunction:
                if (len >= 5) {
                    current_fn_id = words_[at + 2];
                    if (entry_fn_id_ == 0) {
                        entry_fn_id_ = current_fn_id;
                    }
                    in_entry_fn = (current_fn_id == entry_fn_id_);
                }
                break;
            default:
                break;
            }
            at += len;
        }

        if (entry_inst_spans_.empty()) {
            error_detail_ = "entry function has no instructions";
            return false;
        }
        return true;
    }

    void ApplyDecoration(VarDecorations& d, spv::Decoration dec, size_t at, u32 len, u32 arg0) {
        switch (dec) {
        case spv::Decoration::Location:
            if (len > arg0) d.location = words_[at + arg0];
            break;
        case spv::Decoration::Component:
            if (len > arg0) d.component = words_[at + arg0];
            break;
        case spv::Decoration::BuiltIn:
            if (len > arg0) d.builtin = static_cast<spv::BuiltIn>(words_[at + arg0]);
            break;
        case spv::Decoration::DescriptorSet:
            if (len > arg0) d.descriptor_set = words_[at + arg0];
            break;
        case spv::Decoration::Binding:
            if (len > arg0) d.binding = words_[at + arg0];
            break;
        case spv::Decoration::ArrayStride:
            if (len > arg0) d.array_stride = words_[at + arg0];
            break;
        case spv::Decoration::MatrixStride:
            if (len > arg0) d.matrix_stride = words_[at + arg0];
            break;
        case spv::Decoration::RowMajor:
            d.row_major = true;
            break;
        case spv::Decoration::Flat:
            d.flat = true;
            break;
        case spv::Decoration::NoPerspective:
            d.no_perspective = true;
            break;
        case spv::Decoration::Centroid:
            d.centroid = true;
            break;
        case spv::Decoration::Sample:
            d.sample = true;
            break;
        case spv::Decoration::Block:
            d.block = true;
            break;
        case spv::Decoration::BufferBlock:
            d.buffer_block = true;
            break;
        default:
            break;
        }
    }

    u32 UnwrapArrayType(u32 type_id, u32* out_array_count = nullptr) const noexcept {
        u32 cur = type_id;
        for (u32 guard = 0; guard < 4; ++guard) {
            const auto it = types_.find(cur);
            if (it == types_.end()) {
                break;
            }
            if (it->second.kind == SpvTypeKind::Array ||
                it->second.kind == SpvTypeKind::RuntimeArray) {
                if (out_array_count != nullptr && it->second.kind == SpvTypeKind::Array) {
                    *out_array_count = it->second.count;
                }
                cur = it->second.elem_type;
            } else {
                break;
            }
        }
        return cur;
    }

    void AddSystemInput(Core::FrontendOutput& out, GlobalVarInfo& gv, spv::BuiltIn builtin) {
        auto bind_sys = [&](Core::SystemValueKind kind, u32 comps, Ir::Type ty = Ir::Type::B32) {
            for (u32 c = 0; c < comps && c < 4; ++c) {
                const u32 evar = AllocVaryingVar();
                out.stage_interface.system_inputs.push_back(Core::SystemValueBinding{
                    .kind = kind,
                    .entry_var = evar,
                    .component = u8(c),
                    .enabled = true,
                });
                const Ir::Type entry_ty = ty == Ir::Type::U1 ? Ir::Type::B32 : Ir::Type::B32;
                gv.entry_vals[c] = out.ir.AddValue(entry_ty, false, Ir::ValueKind::Entry, evar);
            }
        };

        switch (builtin) {
        case spv::BuiltIn::VertexIndex:
        case spv::BuiltIn::VertexId:
            bind_sys(Core::SystemValueKind::VertexId, 1, Ir::Type::B32);
            break;
        case spv::BuiltIn::InstanceIndex:
        case spv::BuiltIn::InstanceId:
            bind_sys(Core::SystemValueKind::InstanceId, 1, Ir::Type::B32);
            break;
        case spv::BuiltIn::BaseVertex:
            bind_sys(Core::SystemValueKind::BaseVertex, 1, Ir::Type::B32);
            break;
        case spv::BuiltIn::BaseInstance:
            bind_sys(Core::SystemValueKind::BaseInstance, 1, Ir::Type::B32);
            break;
        case spv::BuiltIn::FragCoord:
            bind_sys(Core::SystemValueKind::FragCoord, 4, Ir::Type::F32);
            break;
        case spv::BuiltIn::Position:
            bind_sys(Core::SystemValueKind::Position, 4, Ir::Type::F32);
            break;
        case spv::BuiltIn::FrontFacing:
            bind_sys(Core::SystemValueKind::FrontFacing, 1, Ir::Type::U1);
            break;
        case spv::BuiltIn::SampleId:
            bind_sys(Core::SystemValueKind::SampleId, 1, Ir::Type::B32);
            break;
        case spv::BuiltIn::SampleMask:
            bind_sys(Core::SystemValueKind::SampleMask, 1, Ir::Type::B32);
            break;
        case spv::BuiltIn::PrimitiveId:
            bind_sys(Core::SystemValueKind::PrimitiveId, 1, Ir::Type::B32);
            break;
        case spv::BuiltIn::InvocationId:
            bind_sys(Core::SystemValueKind::InvocationId, 1, Ir::Type::B32);
            break;
        case spv::BuiltIn::TessCoord:
            bind_sys(Core::SystemValueKind::TessCoord, 3, Ir::Type::F32);
            break;
        case spv::BuiltIn::LocalInvocationId:
            bind_sys(Core::SystemValueKind::LocalInvocationId, 3, Ir::Type::B32);
            break;
        case spv::BuiltIn::WorkgroupId:
            bind_sys(Core::SystemValueKind::WorkgroupId, 3, Ir::Type::B32);
            break;
        case spv::BuiltIn::LocalInvocationIndex:
            bind_sys(Core::SystemValueKind::LocalInvocationIndex, 1, Ir::Type::B32);
            break;
        case spv::BuiltIn::SubgroupLocalInvocationId:
            bind_sys(Core::SystemValueKind::SubgroupLane, 1, Ir::Type::B32);
            break;
        default: {
            const u32 comps = std::min<u32>(TypeWordCount(gv.value_type), 4u);
            for (u32 c = 0; c < comps; ++c) {
                const u32 evar = AllocVaryingVar();
                gv.entry_vals[c] =
                    out.ir.AddValue(ScalarIrType(gv.value_type), false, Ir::ValueKind::Entry, evar);
            }
            break;
        }
        }
    }

    void SetupGlobalsAndInterface(Core::FrontendOutput& out) {
        u32 buffer_ordinal = 0;
        for (const u32 gid : global_order_) {
            GlobalVarInfo& gv = globals_[gid];
            const VarDecorations d = decos_.contains(gid) ? decos_[gid] : VarDecorations{};
            const u32 base_val_ty = UnwrapArrayType(gv.value_type);
            const VarDecorations td =
                decos_.contains(base_val_ty) ? decos_[base_val_ty] : VarDecorations{};

            switch (gv.storage) {
            case spv::StorageClass::Input: {
                if (d.builtin.has_value()) {
                    AddSystemInput(out, gv, *d.builtin);
                } else if (const auto tit = types_.find(base_val_ty);
                           tit != types_.end() && tit->second.kind == SpvTypeKind::Struct &&
                           !td.member_builtins.empty()) {
                    for (const auto& [member_idx, b_in] : td.member_builtins) {
                        GlobalVarInfo sub_gv{};
                        sub_gv.value_type =
                            member_idx < tit->second.members.size() ? tit->second.members[member_idx] : 0;
                        AddSystemInput(out, sub_gv, b_in);
                        gv.member_entry_vals[member_idx] = sub_gv.entry_vals;
                    }
                } else {
                    const u32 loc = d.location.value_or(u32(out.stage_interface.inputs.size()));
                    const u32 comps = std::clamp<u32>(TypeWordCount(base_val_ty), 1u, 4u);
                    Core::StageInputAttr attr{};
                    attr.location = loc;
                    attr.component_mask = (1u << comps) - 1u;
                    attr.numeric_class = ScalarNumericClass(base_val_ty);
                    attr.is_flat = d.flat || attr.numeric_class != Core::NumericClass::Float;
                    attr.interp_mode = attr.is_flat ? Core::InterpMode::Flat
                                       : d.no_perspective ? Core::InterpMode::NoPerspective
                                                          : Core::InterpMode::Smooth;
                    attr.interp_loc = d.sample ? Core::InterpLocation::Sample
                                      : d.centroid ? Core::InterpLocation::Centroid
                                                   : Core::InterpLocation::Center;
                    const Ir::Type ir_ty = ScalarIrType(base_val_ty);
                    for (u32 c = 0; c < comps; ++c) {
                        const u32 comp_idx = std::min<u32>(d.component + c, 3u);
                        const u32 evar = AllocVaryingVar();
                        attr.component_entry_vars[comp_idx] = evar;
                        if (c == 0) {
                            attr.entry_var = evar;
                        }
                        (void)ir_ty;
                        gv.entry_vals[comp_idx] =
                            out.ir.AddValue(Ir::Type::B32, false, Ir::ValueKind::Entry, evar);
                    }
                    out.stage_interface.inputs.push_back(attr);
                }
                break;
            }
            case spv::StorageClass::Output: {
                if (stage_ == Core::ShaderStage::Fragment && d.location.has_value()) {
                    const u32 loc = *d.location;
                    if (loc < 8u) {
                        out.stage_interface.num_color_exports =
                            std::max<u32>(out.stage_interface.num_color_exports, loc + 1u);
                    }
                }
                if (d.location.has_value()) {
                    Core::StageOutputAttr oa{};
                    oa.location = *d.location;
                    oa.component_mask = (1u << std::clamp<u32>(TypeWordCount(base_val_ty), 1u, 4u)) - 1u;
                    oa.numeric_class = ScalarNumericClass(base_val_ty);
                    out.stage_interface.outputs.push_back(oa);
                }
                break;
            }
            case spv::StorageClass::Uniform:
            case spv::StorageClass::StorageBuffer:
            case spv::StorageClass::PushConstant: {
                const bool is_ssbo =
                    gv.storage == spv::StorageClass::StorageBuffer ||
                    (gv.storage == spv::StorageClass::Uniform &&
                     decos_.contains(base_val_ty) &&
                     decos_[base_val_ty].buffer_block);
                Core::ResourceBindingDesc res{};
                res.slot = u32(out.resources.size());
                res.kind = (gv.storage == spv::StorageClass::StorageBuffer || is_ssbo)
                               ? Core::ResourceKind::Buffer
                               : Core::ResourceKind::Constant;
                res.usage_mask = Core::UsageRead |
                                 (gv.storage == spv::StorageClass::StorageBuffer ? Core::UsageWrite : 0u);
                res.descriptor_set = d.descriptor_set.value_or(0u);
                res.binding = d.binding.value_or(gv.storage == spv::StorageClass::PushConstant
                                                     ? 65534u
                                                     : res.slot);
                res.buffer_ordinal = buffer_ordinal++;
                res.buffer_stride = 0u;
                gv.resource_slot = res.slot;
                out.resources.push_back(res);
                break;
            }
            case spv::StorageClass::UniformConstant: {
                const auto tit = types_.find(base_val_ty);
                if (tit == types_.end()) {
                    break;
                }
                const u32 dset = d.descriptor_set.value_or(0u);
                const u32 dbind = d.binding.value_or(u32(out.resources.size()));
                if (tit->second.kind == SpvTypeKind::Image) {
                    Core::ResourceBindingDesc res{};
                    res.slot = u32(out.resources.size());
                    if (tit->second.image_dim == spv::Dim::Buffer) {
                        // DX11/DXVK Buffer<float4> / RWBuffer (t# / u# TexelBuffer): model as a
                        // 16-byte-texel Buffer resource so motion_plan & dataflow see indexed rows.
                        res.kind = Core::ResourceKind::Buffer;
                        res.usage_mask = tit->second.image_sampled == 2u
                                             ? (Core::UsageRead | Core::UsageWrite)
                                             : Core::UsageRead;
                        res.buffer_ordinal = buffer_ordinal++;
                        res.buffer_stride = 0u;
                    } else {
                        res.kind = Core::ResourceKind::Image;
                        res.usage_mask = tit->second.image_sampled == 2u
                                             ? (Core::UsageLoad | Core::UsageStore)
                                             : Core::UsageSample;
                        res.dim = MapImageDim(tit->second.image_dim);
                        res.arrayed = tit->second.image_arrayed;
                    }
                    res.descriptor_set = dset;
                    res.binding = dbind;
                    gv.resource_slot = res.slot;
                    out.resources.push_back(res);
                } else if (tit->second.kind == SpvTypeKind::Sampler) {
                    Core::ResourceBindingDesc res{};
                    res.slot = u32(out.resources.size());
                    res.kind = Core::ResourceKind::Sampler;
                    res.descriptor_set = dset;
                    res.binding = dbind;
                    gv.sampler_slot = res.slot;
                    out.resources.push_back(res);
                } else if (tit->second.kind == SpvTypeKind::SampledImage) {
                    const auto iit = types_.find(tit->second.elem_type);
                    Core::ResourceBindingDesc img_res{};
                    img_res.slot = u32(out.resources.size());
                    img_res.kind = Core::ResourceKind::Image;
                    img_res.usage_mask = Core::UsageSample;
                    if (iit != types_.end()) {
                        img_res.dim = MapImageDim(iit->second.image_dim);
                        img_res.arrayed = iit->second.image_arrayed;
                    }
                    img_res.descriptor_set = dset;
                    img_res.binding = dbind;
                    gv.resource_slot = img_res.slot;
                    out.resources.push_back(img_res);

                    Core::ResourceBindingDesc smp_res{};
                    smp_res.slot = u32(out.resources.size());
                    smp_res.kind = Core::ResourceKind::Sampler;
                    smp_res.descriptor_set = dset;
                    smp_res.binding = dbind;
                    gv.sampler_slot = smp_res.slot;
                    out.resources.push_back(smp_res);
                }
                break;
            }
            default:
                break;
            }
        }
    }

    bool BuildCfgAndIr(Core::FrontendOutput& out) {
        // Partition entry_inst_spans_ into SPIR-V basic blocks starting at OpLabel.
        for (size_t i = 0; i < entry_inst_spans_.size(); ++i) {
            const auto [off, len] = entry_inst_spans_[i];
            const auto op = static_cast<spv::Op>(words_[off] & 0xFFFFu);
            if (op == spv::Op::OpLabel && len >= 2) {
                RawBlock rb;
                rb.label_id = words_[off + 1];
                rb.index = u32(raw_blocks_.size());
                block_by_label_[rb.label_id] = rb.index;
                raw_blocks_.push_back(std::move(rb));
            } else if (!raw_blocks_.empty()) {
                raw_blocks_.back().inst_indices.push_back(i);
            }
        }
        if (raw_blocks_.empty()) {
            error_detail_ = "no OpLabel blocks in entry function";
            return false;
        }

        // Build neutral FlowInst stream (2 FlowInsts per block, 8 bytes/block) for Cfg::Build.
        std::vector<Cfg::FlowInst> flow_insts;
        flow_insts.reserve(raw_blocks_.size() * 2);
        for (const RawBlock& rb : raw_blocks_) {
            Cfg::FlowInst body{};
            body.length = 4;
            body.kind = Cfg::FlowKind::Normal;

            Cfg::FlowInst term{};
            term.length = 4;
            term.kind = Cfg::FlowKind::EndProgram;

            if (!rb.inst_indices.empty()) {
                const auto [toff, tlen] = entry_inst_spans_[rb.inst_indices.back()];
                const auto top = static_cast<spv::Op>(words_[toff] & 0xFFFFu);
                if (top == spv::Op::OpBranch && tlen >= 2) {
                    if (const auto tit = block_by_label_.find(words_[toff + 1]);
                        tit != block_by_label_.end()) {
                        term.kind = Cfg::FlowKind::Branch;
                        term.branch_target = tit->second * 8u;
                    }
                } else if (top == spv::Op::OpBranchConditional && tlen >= 4) {
                    const auto t_true = block_by_label_.find(words_[toff + 2]);
                    const auto t_false = block_by_label_.find(words_[toff + 3]);
                    if (t_true != block_by_label_.end() && t_false != block_by_label_.end()) {
                        const u32 true_idx = t_true->second;
                        const u32 false_idx = t_false->second;
                        if (true_idx == false_idx) {
                            term.kind = Cfg::FlowKind::Branch;
                            term.branch_target = true_idx * 8u;
                        } else if (false_idx == rb.index + 1u) {
                            body.kind = Cfg::FlowKind::CondBranch;
                            body.branch_cond = Cfg::BranchCond::LaneTrue;
                            body.branch_target = true_idx * 8u;
                            term.kind = Cfg::FlowKind::Normal;
                        } else if (true_idx == rb.index + 1u) {
                            body.kind = Cfg::FlowKind::CondBranch;
                            body.branch_cond = Cfg::BranchCond::LaneFalse;
                            body.branch_target = false_idx * 8u;
                            term.kind = Cfg::FlowKind::Normal;
                        } else {
                            body.kind = Cfg::FlowKind::CondBranch;
                            body.branch_cond = Cfg::BranchCond::LaneTrue;
                            body.branch_target = true_idx * 8u;
                            term.kind = Cfg::FlowKind::Branch;
                            term.branch_target = false_idx * 8u;
                        }
                    }
                }
            }
            flow_insts.push_back(body);
            flow_insts.push_back(term);
        }

        Cfg::BuildError cfg_err{};
        if (!Cfg::Build(flow_insts, out.cfg, &cfg_err)) {
            flow_insts.clear();
            Cfg::FlowInst end_inst{};
            end_inst.length = 4;
            end_inst.kind = Cfg::FlowKind::EndProgram;
            flow_insts.push_back(end_inst);
            (void)Cfg::Build(flow_insts, out.cfg, &cfg_err);
        }
        Cfg::DomError dom_err{};
        (void)Cfg::ComputeDominators(out.cfg, out.dominators, &dom_err);
        Cfg::LoopInfo loops{};
        Cfg::LoopError loop_err{};
        (void)Cfg::FindLoops(out.cfg, out.dominators, loops, &loop_err);
        Cfg::StructureError struct_err{};
        (void)Cfg::Structure(out.cfg, out.dominators, loops, out.tree, &struct_err);

        std::vector<u32> order;
        Ir::CollectBlockOrder(out.cfg, out.tree, order, &out.ir.order_fallback);
        out.ir.block_of_cfg.assign(out.cfg.blocks.size(), Ir::NoBlock);
        for (const u32 cb : order) {
            Ir::Block blk{};
            blk.cfg_block = cb;
            blk.order = u32(out.ir.blocks.size());
            blk.begin_pc = out.cfg.blocks[cb].begin_pc;
            blk.end_pc = out.cfg.blocks[cb].end_pc;
            blk.cond = out.cfg.blocks[cb].cond;
            blk.succ = out.cfg.blocks[cb].succ;
            out.ir.block_of_cfg[cb] = blk.order;
            out.ir.blocks.push_back(std::move(blk));
        }
        if (out.ir.blocks.empty()) {
            Ir::Block blk{};
            blk.cfg_block = 0;
            blk.order = 0;
            out.ir.blocks.push_back(std::move(blk));
        }

        return LiftInstructions(out);
    }

    u32 IrBlockForRawBlock(const Core::FrontendOutput& out, u32 raw_idx) const noexcept {
        const u32 target_pc = raw_idx * 8u;
        for (u32 b = 0; b < out.ir.blocks.size(); ++b) {
            if (target_pc >= out.ir.blocks[b].begin_pc && target_pc < out.ir.blocks[b].end_pc) {
                return b;
            }
        }
        return 0u;
    }

    struct LocalSlotSeed {
        IrVec vec{};
        u32 last_block = 0;
    };

    template <typename SlotMap>
    void SeedLocalConstInitializer(Core::FrontendOutput& out, Ir::Block& b0, u32 /*var_id*/,
                                   u32 val_ty, u32 init_id, SlotMap& slots) {
        const auto cit = consts_.find(init_id);
        if (cit == consts_.end() || cit->second.words.empty()) {
            return;
        }
        const auto tit = types_.find(val_ty);
        if (tit != types_.end() && tit->second.kind == SpvTypeKind::Array) {
            const u32 elem_ty = tit->second.elem_type;
            const Ir::Type sty = ScalarIrType(elem_ty);
            const u32 elem_words = std::clamp<u32>(TypeWordCount(elem_ty), 1u, 16u);
            const auto dit = decos_.find(val_ty);
            const u32 elem_bytes =
                (dit != decos_.end() && dit->second.array_stride.has_value())
                    ? *dit->second.array_stride
                    : TypeByteSize(elem_ty);
            const u32 count = std::min<u32>(tit->second.count, 64u);
            for (u32 e = 0; e < count; ++e) {
                IrVec ev;
                ev.scalar_type = sty;
                ev.count = elem_words;
                for (u32 c = 0; c < elem_words; ++c) {
                    const size_t widx = size_t(e) * elem_words + c;
                    const u32 wval = widx < cit->second.words.size() ? cit->second.words[widx] : 0u;
                    ev.comps[c] = out.ir.AddInst(b0, Ir::Op::Const, sty, true, {}, wval);
                }
                slots[e * elem_bytes] = {ev, 0u};
            }
        } else {
            IrVec ev;
            ev.scalar_type = ScalarIrType(val_ty);
            ev.count = std::clamp<u32>(u32(cit->second.words.size()), 1u, 16u);
            for (u32 c = 0; c < ev.count; ++c) {
                ev.comps[c] =
                    out.ir.AddInst(b0, Ir::Op::Const, ev.scalar_type, true, {}, cit->second.words[c]);
            }
            slots[0u] = {ev, 0u};
        }
    }

    bool LiftInstructions(Core::FrontendOutput& out) {
        std::unordered_map<u32, IrVec> ssa_vals;
        std::unordered_map<u32, AccessChainInfo> ptr_chains;
        std::unordered_map<u32, std::pair<u32, u32>> sampled_images; // id -> (image_slot, sampler_slot)
        struct LocalSlotEntry {
            IrVec vec{};
            u32 last_block = 0;
        };
        std::unordered_map<u32, std::map<u32, LocalSlotEntry>> func_var_slots;
        std::unordered_map<u64, u32> output_write_blocks;

        // Materialize SPIR-V constants in entry block 0.
        Ir::Block& b0 = out.ir.blocks[0];
        for (const auto& [cid, cv] : consts_) {
            IrVec v;
            v.scalar_type = ScalarIrType(cv.type_id);
            v.count = std::min<u32>(u32(cv.words.size()), 16u);
            for (u32 c = 0; c < v.count; ++c) {
                v.comps[c] = out.ir.AddInst(b0, Ir::Op::Const, v.scalar_type, true, {}, cv.words[c]);
            }
            ssa_vals[cid] = v;
        }

        // Seed pointer roots for all global OpVariables.
        for (const auto& [gid, gv] : globals_) {
            AccessChainInfo ac{};
            ac.base_var = gid;
            ac.storage = gv.storage;
            ac.pointee_type = gv.value_type;
            if (const auto dit = decos_.find(gid); dit != decos_.end()) {
                ac.builtin = dit->second.builtin;
                ac.location = dit->second.location;
                ac.component_offset = dit->second.component;
            }
            ptr_chains[gid] = ac;
            if ((gv.storage == spv::StorageClass::Private ||
                 gv.storage == spv::StorageClass::Function) &&
                gv.initializer_id != 0) {
                SeedLocalConstInitializer(out, b0, gid, gv.value_type, gv.initializer_id,
                                          func_var_slots[gid]);
            }
        }

        // Pre-create Phi nodes so cyclic loop back-edges have valid SSA ValueIds on first pass.
        struct PendingPhi {
            u32 spv_result = 0;
            u32 ir_block = 0;
            u32 type_id = 0;
            u32 word_offset = 0;
            u32 len = 0;
            std::array<u32, 16> phi_indices{};
        };
        std::vector<PendingPhi> pending_phis;

        for (const RawBlock& rb : raw_blocks_) {
            const u32 ir_b = IrBlockForRawBlock(out, rb.index);
            Ir::Block& blk = out.ir.blocks[ir_b];
            const u32 pred_count = blk.cfg_block < out.cfg.blocks.size()
                                       ? u32(out.cfg.blocks[blk.cfg_block].pred.size())
                                       : 0u;
            for (const size_t idx : rb.inst_indices) {
                const auto [off, len] = entry_inst_spans_[idx];
                const auto op = static_cast<spv::Op>(words_[off] & 0xFFFFu);
                if (op != spv::Op::OpPhi || len < 3) {
                    break;
                }
                const u32 res_ty = words_[off + 1];
                const u32 res_id = words_[off + 2];
                IrVec pv;
                pv.scalar_type = ScalarIrType(res_ty);
                pv.count = std::clamp<u32>(TypeWordCount(res_ty), 1u, 16u);
                PendingPhi pp{};
                pp.spv_result = res_id;
                pp.ir_block = ir_b;
                pp.type_id = res_ty;
                pp.word_offset = off;
                pp.len = len;
                if (pred_count > 0) {
                    for (u32 c = 0; c < pv.count; ++c) {
                        Ir::Phi phi{};
                        phi.type = pv.scalar_type;
                        phi.uniform = false;
                        phi.result = out.ir.AddValue(pv.scalar_type, false, Ir::ValueKind::Phi);
                        out.ir.Value(phi.result).block = ir_b;
                        out.ir.Value(phi.result).index = u32(blk.phis.size());
                        out.ir.AssignIncoming(phi, pred_count, out.ir.Undef(pv.scalar_type, false));
                        pp.phi_indices[c] = u32(blk.phis.size());
                        blk.phis.push_back(phi);
                        pv.comps[c] = phi.result;
                    }
                    pending_phis.push_back(pp);
                } else {
                    for (u32 c = 0; c < pv.count; ++c) {
                        pv.comps[c] = out.ir.Undef(pv.scalar_type, false);
                    }
                }
                ssa_vals[res_id] = pv;
            }
        }

        auto get_vec = [&](u32 spv_id, u32 expected_ty = 0) -> IrVec {
            if (const auto it = ssa_vals.find(spv_id); it != ssa_vals.end()) {
                return it->second;
            }
            IrVec fallback;
            fallback.scalar_type = expected_ty != 0 ? ScalarIrType(expected_ty) : Ir::Type::F32;
            fallback.count = expected_ty != 0 ? std::clamp<u32>(TypeWordCount(expected_ty), 1u, 16u) : 1u;
            for (u32 c = 0; c < fallback.count; ++c) {
                fallback.comps[c] = out.ir.Undef(fallback.scalar_type, false);
            }
            return fallback;
        };

        auto add_mem = [&](const Ir::MemInfo& m, u32 res_slot, u32 smp_slot, const char* name) -> u32 {
            Ir::MemInfo copy = m;
            copy.name = u16(out.ir.mem_names.size());
            const u32 idx = u32(out.ir.mem.size());
            out.ir.mem.push_back(copy);
            out.ir.mem_names.emplace_back(name);
            out.node_slots.push_back(res_slot);
            out.node_sampler_slots.push_back(smp_slot);
            ++out.ir.memory_nodes;
            return idx;
        };

        auto const_u32_ir = [&](Ir::Block& blk, u32 val) -> u32 {
            return out.ir.AddInst(blk, Ir::Op::Const, Ir::Type::B32, true, {}, val);
        };
        auto const_f32_ir = [&](Ir::Block& blk, float val) -> u32 {
            return out.ir.AddInst(blk, Ir::Op::Const, Ir::Type::F32, true, {},
                                  std::bit_cast<u32>(val));
        };

        auto emit_dot = [&](Ir::Block& blk, const IrVec& a, const IrVec& b, u32 comps) -> u32 {
            const u32 n = std::min({comps, a.count, b.count});
            if (n == 0) {
                return const_f32_ir(blk, 0.0f);
            }
            u32 acc = out.ir.AddInst(blk, Ir::Op::FMul, Ir::Type::F32, false,
                                     {a.comps[0], b.comps[0]});
            for (u32 i = 1; i < n; ++i) {
                acc = out.ir.AddInst(blk, Ir::Op::FFma, Ir::Type::F32, false,
                                     {a.comps[i], b.comps[i], acc});
            }
            return acc;
        };

        auto block_guard_cond = [&](u32 ir_b) -> u32 {
            if (ir_b == 0 || ir_b >= out.ir.blocks.size()) {
                return Ir::NoValue;
            }
            const u32 cfg_b = out.ir.blocks[ir_b].cfg_block;
            if (cfg_b >= out.cfg.blocks.size() || out.cfg.blocks[cfg_b].pred.size() != 1) {
                return Ir::NoValue;
            }
            const u32 pred_cfg = out.cfg.blocks[cfg_b].pred[0];
            if (pred_cfg >= out.ir.block_of_cfg.size()) {
                return Ir::NoValue;
            }
            const u32 pred_ir = out.ir.block_of_cfg[pred_cfg];
            if (pred_ir >= out.ir.blocks.size()) {
                return Ir::NoValue;
            }
            const Ir::Block& pblk = out.ir.blocks[pred_ir];
            if (pblk.branch_cond == Ir::NoValue) {
                return Ir::NoValue;
            }
            if (!pblk.succ.empty() && pblk.succ[0].target == cfg_b) {
                return pblk.branch_cond;
            }
            return out.ir.AddInst(out.ir.blocks[ir_b], Ir::Op::Not, Ir::Type::U1, false,
                                  {pblk.branch_cond});
        };

        u32 last_return_ir_block = u32(out.ir.blocks.size() - 1u);

        auto lift_one_span = [&](auto& self, Ir::Block& blk, u32 ir_b, u32 off, u32 len,
                                 u32 inline_depth, IrVec* inline_ret_out) -> void {
            const auto op = static_cast<spv::Op>(words_[off] & 0xFFFFu);
            if (len >= 3) {
                // Record result_id -> type_id for composite/type queries
                switch (op) {
                case spv::Op::OpStore:
                case spv::Op::OpBranch:
                case spv::Op::OpBranchConditional:
                case spv::Op::OpSelectionMerge:
                case spv::Op::OpLoopMerge:
                case spv::Op::OpReturn:
                case spv::Op::OpReturnValue:
                case spv::Op::OpKill:
                case spv::Op::OpTerminateInvocation:
                case spv::Op::OpDemoteToHelperInvocation:
                    break;
                default:
                    result_types_[words_[off + 2]] = words_[off + 1];
                    break;
                }
            }
            ++out.ir.machine_instructions;

                switch (op) {
                case spv::Op::OpPhi:
                case spv::Op::OpSelectionMerge:
                case spv::Op::OpLoopMerge:
                case spv::Op::OpNop:
                    break;

                case spv::Op::OpBranchConditional: {
                    if (len >= 4 &&
                        (blk.cond == Cfg::BranchCond::LaneTrue ||
                         blk.cond == Cfg::BranchCond::LaneFalse)) {
                        const IrVec cond = get_vec(words_[off + 1]);
                        blk.branch_cond = cond.comps[0];
                    }
                    break;
                }

                case spv::Op::OpKill:
                case spv::Op::OpTerminateInvocation:
                case spv::Op::OpDemoteToHelperInvocation: {
                    const u32 false_val =
                        out.ir.AddInst(blk, Ir::Op::Const, Ir::Type::U1, true, {}, 0u);
                    out.ir.AddVoid(blk, Ir::Op::Demote, {false_val});
                    break;
                }

                case spv::Op::OpReturn:
                    if (inline_depth == 0) {
                        last_return_ir_block = ir_b;
                    }
                    break;

                case spv::Op::OpReturnValue:
                    if (inline_ret_out != nullptr && len >= 2) {
                        *inline_ret_out = get_vec(words_[off + 1]);
                    }
                    break;

                case spv::Op::OpVariable: {
                    if (len >= 4) {
                        const u32 ptr_ty = words_[off + 1];
                        const u32 var_id = words_[off + 2];
                        const auto st_cls = static_cast<spv::StorageClass>(words_[off + 3]);
                        AccessChainInfo ac{};
                        ac.base_var = var_id;
                        ac.storage = st_cls;
                        if (const auto pit = types_.find(ptr_ty); pit != types_.end()) {
                            ac.pointee_type = pit->second.elem_type;
                        }
                        ptr_chains[var_id] = ac;
                        if (len >= 5) {
                            SeedLocalConstInitializer(out, out.ir.blocks[0], var_id,
                                                      ac.pointee_type, words_[off + 4],
                                                      func_var_slots[var_id]);
                        }
                    }
                    break;
                }

                case spv::Op::OpFunctionCall: {
                    if (len >= 4 && inline_depth < 4) {
                        const u32 res_ty = words_[off + 1];
                        const u32 res_id = words_[off + 2];
                        const u32 callee_id = words_[off + 3];
                        const auto fit = helper_fns_.find(callee_id);
                        if (fit != helper_fns_.end()) {
                            const HelperFnDef& hfn = fit->second;
                            for (size_t p = 0; p < hfn.param_ids.size() && (4u + p) < len; ++p) {
                                const u32 actual = words_[off + 4u + u32(p)];
                                const u32 formal = hfn.param_ids[p];
                                if (ptr_chains.contains(actual)) {
                                    ptr_chains[formal] = ptr_chains[actual];
                                }
                                if (sampled_images.contains(actual)) {
                                    sampled_images[formal] = sampled_images[actual];
                                }
                                if (ssa_vals.contains(actual)) {
                                    ssa_vals[formal] = ssa_vals[actual];
                                }
                            }
                            IrVec call_ret{};
                            call_ret.scalar_type = ScalarIrType(res_ty);
                            call_ret.count = std::clamp<u32>(TypeWordCount(res_ty), 1u, 16u);
                            for (u32 c = 0; c < call_ret.count; ++c) {
                                call_ret.comps[c] = out.ir.Undef(call_ret.scalar_type, false);
                            }
                            for (const auto& [hoff, hlen] : hfn.body_spans) {
                                const auto hop = static_cast<spv::Op>(words_[hoff] & 0xFFFFu);
                                if (hop == spv::Op::OpLabel || hop == spv::Op::OpBranch ||
                                    hop == spv::Op::OpBranchConditional) {
                                    continue;
                                }
                                self(self, blk, ir_b, hoff, hlen, inline_depth + 1u, &call_ret);
                            }
                            if (types_.contains(res_ty) &&
                                types_[res_ty].kind != SpvTypeKind::Void) {
                                ssa_vals[res_id] = call_ret;
                            }
                        }
                    }
                    break;
                }

                case spv::Op::OpAccessChain:
                case spv::Op::OpInBoundsAccessChain:
                case spv::Op::OpPtrAccessChain: {
                    if (len < 4) {
                        break;
                    }
                    const u32 ptr_ty = words_[off + 1];
                    const u32 res_id = words_[off + 2];
                    const u32 base_id = words_[off + 3];
                    AccessChainInfo ac = ptr_chains.contains(base_id)
                                             ? ptr_chains[base_id]
                                             : AccessChainInfo{};
                    const u32 first_idx_word = (op == spv::Op::OpPtrAccessChain) ? 5u : 4u;
                    u32 cur_ty = ac.pointee_type;

                    for (u32 w = first_idx_word; w < len; ++w) {
                        const u32 idx_spv = words_[off + w];
                        const auto tit = types_.find(cur_ty);
                        if (tit == types_.end()) {
                            break;
                        }
                        const SpvType& t = tit->second;
                        std::optional<u32> const_idx;
                        if (const auto cit = consts_.find(idx_spv);
                            cit != consts_.end() && !cit->second.words.empty()) {
                            const_idx = cit->second.words[0];
                        }

                        if (t.kind == SpvTypeKind::Struct) {
                            const u32 m = const_idx.value_or(0u);
                            const auto dit = decos_.find(cur_ty);
                            u32 m_off = 0;
                            if (dit != decos_.end()) {
                                if (const auto oit = dit->second.member_offsets.find(m);
                                    oit != dit->second.member_offsets.end()) {
                                    m_off = oit->second;
                                }
                                if (const auto bit = dit->second.member_builtins.find(m);
                                    bit != dit->second.member_builtins.end()) {
                                    ac.builtin = bit->second;
                                }
                                if (const auto mit = dit->second.member_matrix_strides.find(m);
                                    mit != dit->second.member_matrix_strides.end()) {
                                    ac.matrix_stride = mit->second;
                                }
                                if (dit->second.member_row_major.contains(m)) {
                                    ac.matrix_row_major = true;
                                }
                            }
                            ac.static_byte_offset += m_off;
                            if (m < t.members.size()) {
                                cur_ty = t.members[m];
                            }
                        } else if (t.kind == SpvTypeKind::Array ||
                                   t.kind == SpvTypeKind::RuntimeArray) {
                            const auto dit = decos_.find(cur_ty);
                            const u32 stride =
                                (dit != decos_.end() && dit->second.array_stride.has_value())
                                    ? *dit->second.array_stride
                                    : TypeByteSize(t.elem_type);
                            if (const_idx.has_value()) {
                                ac.static_byte_offset += (*const_idx) * stride;
                            } else {
                                const IrVec iv = get_vec(idx_spv);
                                u32 raw_i = iv.comps[0];
                                if (iv.scalar_type != Ir::Type::B32) {
                                    raw_i = out.ir.AddInst(blk, Ir::Op::Bitcast, Ir::Type::B32,
                                                           false, {raw_i});
                                }
                                ac.dynamic_index = raw_i;
                                ac.dynamic_stride = stride;
                                const u32 stride_c = const_u32_ir(blk, stride);
                                const u32 scaled =
                                    out.ir.AddInst(blk, Ir::Op::IMul, Ir::Type::B32, false,
                                                   {raw_i, stride_c});
                                ac.dynamic_byte_offset =
                                    ac.dynamic_byte_offset == Ir::NoValue
                                        ? scaled
                                        : out.ir.AddInst(blk, Ir::Op::IAdd, Ir::Type::B32, false,
                                                         {ac.dynamic_byte_offset, scaled});
                            }
                            cur_ty = t.elem_type;
                        } else if (t.kind == SpvTypeKind::Matrix) {
                            const u32 col_stride = ac.matrix_stride != 0 ? ac.matrix_stride : 16u;
                            if (const_idx.has_value()) {
                                ac.static_byte_offset += (*const_idx) * col_stride;
                                ac.component_offset += (*const_idx) * 4u;
                            } else {
                                const IrVec iv = get_vec(idx_spv);
                                const u32 scaled = out.ir.AddInst(
                                    blk, Ir::Op::IMul, Ir::Type::B32, false,
                                    {iv.comps[0], const_u32_ir(blk, col_stride)});
                                ac.dynamic_byte_offset =
                                    ac.dynamic_byte_offset == Ir::NoValue
                                        ? scaled
                                        : out.ir.AddInst(blk, Ir::Op::IAdd, Ir::Type::B32, false,
                                                         {ac.dynamic_byte_offset, scaled});
                            }
                            cur_ty = t.elem_type;
                        } else if (t.kind == SpvTypeKind::Vector) {
                            const u32 elem_bytes = TypeByteSize(t.elem_type);
                            if (const_idx.has_value()) {
                                ac.static_byte_offset += (*const_idx) * elem_bytes;
                                ac.component_offset += *const_idx;
                            }
                            cur_ty = t.elem_type;
                        }
                    }
                    if (const auto pit = types_.find(ptr_ty); pit != types_.end()) {
                        ac.pointee_type = pit->second.elem_type;
                        ac.storage = pit->second.storage_class;
                    } else {
                        ac.pointee_type = cur_ty;
                    }
                    ptr_chains[res_id] = ac;
                    break;
                }

                case spv::Op::OpLoad: {
                    if (len < 4) {
                        break;
                    }
                    const u32 res_ty = words_[off + 1];
                    const u32 res_id = words_[off + 2];
                    const u32 ptr_id = words_[off + 3];

                    // Image / Sampler / SampledImage handle loads
                    if (const auto tit = types_.find(res_ty); tit != types_.end() &&
                        (tit->second.kind == SpvTypeKind::Image ||
                         tit->second.kind == SpvTypeKind::Sampler ||
                         tit->second.kind == SpvTypeKind::SampledImage)) {
                        const u32 root = ptr_chains.contains(ptr_id) ? ptr_chains[ptr_id].base_var : ptr_id;
                        if (const auto git = globals_.find(root); git != globals_.end()) {
                            sampled_images[res_id] = {git->second.resource_slot,
                                                      git->second.sampler_slot};
                        }
                        break;
                    }

                    const AccessChainInfo ac =
                        ptr_chains.contains(ptr_id) ? ptr_chains[ptr_id] : AccessChainInfo{};
                    IrVec loaded;
                    loaded.scalar_type = ScalarIrType(res_ty);
                    loaded.count = std::clamp<u32>(TypeWordCount(res_ty), 1u, 16u);

                    if (ac.storage == spv::StorageClass::Input) {
                        const auto git = globals_.find(ac.base_var);
                        for (u32 c = 0; c < loaded.count; ++c) {
                            u32 ev = Ir::NoValue;
                            if (git != globals_.end()) {
                                const u32 comp = std::min<u32>(ac.component_offset + c, 15u);
                                ev = git->second.entry_vals[comp];
                            }
                            if (ev == Ir::NoValue) {
                                loaded.comps[c] = out.ir.Undef(loaded.scalar_type, false);
                            } else if (loaded.scalar_type == Ir::Type::B32) {
                                loaded.comps[c] = ev;
                            } else if (loaded.scalar_type == Ir::Type::U1) {
                                const u32 zero = const_u32_ir(blk, 0u);
                                loaded.comps[c] = out.ir.AddInst(
                                    blk, Ir::Op::ICmp, Ir::Type::U1, false, {ev, zero},
                                    u32(Ir::IntCond::Ne));
                            } else {
                                loaded.comps[c] = out.ir.AddInst(
                                    blk, Ir::Op::Bitcast, loaded.scalar_type, false, {ev});
                            }
                        }
                    } else if (ac.storage == spv::StorageClass::Uniform ||
                               ac.storage == spv::StorageClass::StorageBuffer ||
                               ac.storage == spv::StorageClass::PushConstant) {
                        const auto git = globals_.find(ac.base_var);
                        const u32 slot =
                            git != globals_.end() ? git->second.resource_slot : Core::NoResourceSlot;

                        // Check if loading a matrix so RowMajor UBO matrices transpose cleanly into
                        // SPIR-V column-major IrVec order while preserving exact byte offsets.
                        const auto rtit = types_.find(res_ty);
                        const bool is_mat =
                            rtit != types_.end() && rtit->second.kind == SpvTypeKind::Matrix;
                        u32 cols = 1, rows = loaded.count;
                        if (is_mat) {
                            cols = rtit->second.count;
                            rows = std::max<u32>(TypeWordCount(rtit->second.elem_type), 1u);
                        }

                        for (u32 col = 0; col < cols; ++col) {
                            for (u32 row = 0; row < rows; ++row) {
                                const u32 linear = col * rows + row;
                                if (linear >= loaded.count) {
                                    continue;
                                }
                                u32 word_byte_off = ac.static_byte_offset + linear * 4u;
                                if (is_mat) {
                                    const u32 mstride = ac.matrix_stride != 0 ? ac.matrix_stride : 16u;
                                    word_byte_off =
                                        ac.matrix_row_major
                                            ? ac.static_byte_offset + row * mstride + col * 4u
                                            : ac.static_byte_offset + col * mstride + row * 4u;
                                }

                                Ir::MemInfo mem{};
                                mem.kind = Ir::MemKind::BufferLoad;
                                mem.space = ac.storage == spv::StorageClass::StorageBuffer
                                                ? Ir::MemSpace::Global
                                                : Ir::MemSpace::Constant;
                                mem.access = Ir::MemRead;
                                mem.word = 0;
                                mem.words = 1;
                                mem.size = 4;
                                mem.offset = word_byte_off;

                                std::vector<u32> margs;
                                if (ac.dynamic_byte_offset != Ir::NoValue) {
                                    mem.flags |= Ir::MemOffen;
                                    mem.address_arg = 0;
                                    mem.address_words = 1;
                                    margs.push_back(ac.dynamic_byte_offset);
                                }
                                const u32 midx =
                                    add_mem(mem, slot, Core::NoResourceSlot, "spv_buf_load");
                                out.ir.mem[midx].group = midx;
                                const u32 raw_b32 = out.ir.AddInst(
                                    blk, Ir::Op::BufferLoad, Ir::Type::B32, false, margs, midx);
                                loaded.comps[linear] =
                                    loaded.scalar_type == Ir::Type::B32
                                        ? raw_b32
                                        : out.ir.AddInst(blk, Ir::Op::Bitcast, loaded.scalar_type,
                                                         false, {raw_b32});
                            }
                        }
                    } else if (ac.storage == spv::StorageClass::Function ||
                               ac.storage == spv::StorageClass::Private) {
                        const auto vit = func_var_slots.find(ac.base_var);
                        if (vit != func_var_slots.end() && !vit->second.empty()) {
                            if (ac.dynamic_byte_offset == Ir::NoValue) {
                                const auto sit = vit->second.find(ac.static_byte_offset);
                                if (sit != vit->second.end()) {
                                    for (u32 c = 0; c < loaded.count; ++c) {
                                        const u32 sc = std::min<u32>(ac.component_offset + c, 15u);
                                        u32 v = sit->second.vec.comps[sc];
                                        if (v == Ir::NoValue) {
                                            v = out.ir.Undef(loaded.scalar_type, false);
                                        } else if (sit->second.vec.scalar_type != loaded.scalar_type &&
                                                   sit->second.vec.scalar_type != Ir::Type::U1 &&
                                                   loaded.scalar_type != Ir::Type::U1) {
                                            v = out.ir.AddInst(blk, Ir::Op::Bitcast,
                                                               loaded.scalar_type, false, {v});
                                        }
                                        loaded.comps[c] = v;
                                    }
                                } else {
                                    for (u32 c = 0; c < loaded.count; ++c) {
                                        loaded.comps[c] = out.ir.Undef(loaded.scalar_type, false);
                                    }
                                }
                            } else {
                                // Dynamic array read (`positions[gl_VertexIndex]` or DXBC `x0[i]`):
                                // build an SSA Select chain across populated element offsets.
                                bool first_elem = true;
                                for (const auto& [slot_off, entry] : vit->second) {
                                    if (slot_off < ac.static_byte_offset) {
                                        continue;
                                    }
                                    const u32 rel_off = slot_off - ac.static_byte_offset;
                                    if (first_elem) {
                                        for (u32 c = 0; c < loaded.count; ++c) {
                                            const u32 sc = std::min<u32>(ac.component_offset + c, 15u);
                                            loaded.comps[c] =
                                                entry.vec.comps[sc] != Ir::NoValue
                                                    ? entry.vec.comps[sc]
                                                    : out.ir.Undef(loaded.scalar_type, false);
                                        }
                                        first_elem = false;
                                    } else {
                                        const u32 cmp = out.ir.AddInst(
                                            blk, Ir::Op::ICmp, Ir::Type::U1, false,
                                            {ac.dynamic_byte_offset, const_u32_ir(blk, rel_off)},
                                            u32(Ir::IntCond::Eq));
                                        for (u32 c = 0; c < loaded.count; ++c) {
                                            const u32 sc = std::min<u32>(ac.component_offset + c, 15u);
                                            const u32 cand =
                                                entry.vec.comps[sc] != Ir::NoValue
                                                    ? entry.vec.comps[sc]
                                                    : loaded.comps[c];
                                            loaded.comps[c] = out.ir.AddInst(
                                                blk, Ir::Op::Select, loaded.scalar_type, false,
                                                {cmp, cand, loaded.comps[c]});
                                        }
                                    }
                                }
                                if (first_elem) {
                                    for (u32 c = 0; c < loaded.count; ++c) {
                                        loaded.comps[c] = out.ir.Undef(loaded.scalar_type, false);
                                    }
                                }
                            }
                        } else {
                            for (u32 c = 0; c < loaded.count; ++c) {
                                loaded.comps[c] = out.ir.Undef(loaded.scalar_type, false);
                            }
                        }
                    } else {
                        for (u32 c = 0; c < loaded.count; ++c) {
                            loaded.comps[c] = out.ir.Undef(loaded.scalar_type, false);
                        }
                    }
                    ssa_vals[res_id] = loaded;
                    break;
                }

                case spv::Op::OpStore: {
                    if (len < 3) {
                        break;
                    }
                    const u32 ptr_id = words_[off + 1];
                    const IrVec val = get_vec(words_[off + 2]);
                    const AccessChainInfo ac =
                        ptr_chains.contains(ptr_id) ? ptr_chains[ptr_id] : AccessChainInfo{};
                    if (ac.storage == spv::StorageClass::Output) {
                        auto git = globals_.find(ac.base_var);
                        if (git != globals_.end()) {
                            const u32 guard_c = block_guard_cond(ir_b);
                            auto merge_out = [&](u32 prev_v, u32 new_v, u64 wkey) -> u32 {
                                const auto wit = output_write_blocks.find(wkey);
                                const bool cross_block =
                                    prev_v != Ir::NoValue && wit != output_write_blocks.end() &&
                                    wit->second != ir_b;
                                output_write_blocks[wkey] = ir_b;
                                if (!cross_block) {
                                    return new_v;
                                }
                                const u32 cond =
                                    guard_c != Ir::NoValue
                                        ? guard_c
                                        : out.ir.AddInst(blk, Ir::Op::Const, Ir::Type::U1, true, {},
                                                         1u);
                                return out.ir.AddInst(blk, Ir::Op::Select, val.scalar_type, false,
                                                      {cond, new_v, prev_v});
                            };
                            if (ac.builtin.has_value()) {
                                const u32 key = u32(*ac.builtin);
                                auto& arr = git->second.builtin_outputs[key];
                                if ((git->second.builtin_output_masks[key]) == 0) {
                                    arr.fill(Ir::NoValue);
                                }
                                for (u32 c = 0; c < val.count && ac.component_offset + c < 4u; ++c) {
                                    const u32 dst_c = ac.component_offset + c;
                                    const u64 wkey =
                                        (u64(ac.base_var) << 32) | (0x80000000ull | (key << 4) | dst_c);
                                    arr[dst_c] = merge_out(arr[dst_c], val.comps[c], wkey);
                                    git->second.builtin_output_masks[key] |= 1u << dst_c;
                                }
                            } else {
                                for (u32 c = 0; c < val.count && ac.component_offset + c < 16u; ++c) {
                                    const u32 dst_c = ac.component_offset + c;
                                    const u64 wkey = (u64(ac.base_var) << 32) | dst_c;
                                    git->second.output_vals[dst_c] =
                                        merge_out(git->second.output_vals[dst_c], val.comps[c], wkey);
                                    git->second.output_mask |= 1u << dst_c;
                                }
                            }
                        }
                    } else if (ac.storage == spv::StorageClass::StorageBuffer) {
                        const auto git = globals_.find(ac.base_var);
                        const u32 slot =
                            git != globals_.end() ? git->second.resource_slot : Core::NoResourceSlot;
                        for (u32 c = 0; c < val.count; ++c) {
                            Ir::MemInfo mem{};
                            mem.kind = Ir::MemKind::BufferStore;
                            mem.space = Ir::MemSpace::Global;
                            mem.access = Ir::MemWrite;
                            mem.size = 4;
                            mem.data_words = 1;
                            mem.offset = ac.static_byte_offset + c * 4u;
                            std::vector<u32> margs;
                            if (ac.dynamic_byte_offset != Ir::NoValue) {
                                mem.flags |= Ir::MemOffen;
                                mem.address_arg = 0;
                                mem.address_words = 1;
                                margs.push_back(ac.dynamic_byte_offset);
                            }
                            mem.data_arg = u8(margs.size());
                            u32 data_b32 = val.comps[c];
                            if (val.scalar_type != Ir::Type::B32) {
                                data_b32 = out.ir.AddInst(blk, Ir::Op::Bitcast, Ir::Type::B32,
                                                          false, {data_b32});
                            }
                            margs.push_back(data_b32);
                            const u32 midx =
                                add_mem(mem, slot, Core::NoResourceSlot, "spv_buf_store");
                            out.ir.mem[midx].group = midx;
                            out.ir.AddVoid(blk, Ir::Op::BufferStore, margs, midx);
                        }
                    } else if (ac.storage == spv::StorageClass::Function ||
                               ac.storage == spv::StorageClass::Private) {
                        auto& slots = func_var_slots[ac.base_var];
                        if (ac.dynamic_index != Ir::NoValue && ac.dynamic_stride != 0) {
                            u32 arr_len = 8u;
                            if (const auto rtit = result_types_.find(ac.base_var);
                                rtit != result_types_.end()) {
                                if (const auto ptit = types_.find(rtit->second);
                                    ptit != types_.end()) {
                                    if (const auto atit = types_.find(ptit->second.elem_type);
                                        atit != types_.end() &&
                                        atit->second.kind == SpvTypeKind::Array) {
                                        arr_len = std::min<u32>(atit->second.count, 32u);
                                    }
                                }
                            }
                            for (u32 e = 0; e < arr_len; ++e) {
                                const u32 e_off = ac.static_byte_offset + e * ac.dynamic_stride;
                                const u32 cmp = out.ir.AddInst(
                                    blk, Ir::Op::ICmp, Ir::Type::U1, false,
                                    {ac.dynamic_index, const_u32_ir(blk, e)}, u32(Ir::IntCond::Eq));
                                auto sit = slots.find(e_off);
                                IrVec merged = val;
                                if (sit != slots.end()) {
                                    merged = sit->second.vec;
                                    merged.count = std::max(merged.count, val.count);
                                    for (u32 c = 0; c < val.count && ac.component_offset + c < 16u;
                                         ++c) {
                                        const u32 dc = ac.component_offset + c;
                                        const u32 prev_v =
                                            merged.comps[dc] != Ir::NoValue
                                                ? merged.comps[dc]
                                                : out.ir.Undef(val.scalar_type, false);
                                        merged.comps[dc] =
                                            out.ir.AddInst(blk, Ir::Op::Select, val.scalar_type,
                                                           false, {cmp, val.comps[c], prev_v});
                                    }
                                }
                                slots[e_off] = {merged, ir_b};
                            }
                        } else {
                            auto sit = slots.find(ac.static_byte_offset);
                            if (sit == slots.end()) {
                                IrVec init = val;
                                if (ac.component_offset > 0) {
                                    init = IrVec{};
                                    init.scalar_type = val.scalar_type;
                                    init.count = std::min<u32>(ac.component_offset + val.count, 16u);
                                    for (u32 c = 0; c < val.count && ac.component_offset + c < 16u;
                                         ++c) {
                                        init.comps[ac.component_offset + c] = val.comps[c];
                                    }
                                }
                                slots[ac.static_byte_offset] = {init, ir_b};
                            } else {
                                IrVec& cur = sit->second.vec;
                                cur.scalar_type = val.scalar_type;
                                cur.count =
                                    std::max<u32>(cur.count,
                                                  std::min<u32>(ac.component_offset + val.count, 16u));
                                const bool cross_blk = sit->second.last_block != ir_b;
                                const u32 guard_c = cross_blk ? block_guard_cond(ir_b) : Ir::NoValue;
                                for (u32 c = 0; c < val.count && ac.component_offset + c < 16u; ++c) {
                                    const u32 dc = ac.component_offset + c;
                                    if (cross_blk && cur.comps[dc] != Ir::NoValue &&
                                        guard_c != Ir::NoValue) {
                                        cur.comps[dc] = out.ir.AddInst(
                                            blk, Ir::Op::Select, val.scalar_type, false,
                                            {guard_c, val.comps[c], cur.comps[dc]});
                                    } else {
                                        cur.comps[dc] = val.comps[c];
                                    }
                                }
                                sit->second.last_block = ir_b;
                            }
                        }
                    }
                    break;
                }

                case spv::Op::OpSampledImage: {
                    if (len >= 5) {
                        const u32 res_id = words_[off + 2];
                        const u32 img_id = words_[off + 3];
                        const u32 smp_id = words_[off + 4];
                        const u32 islot = sampled_images.contains(img_id)
                                              ? sampled_images[img_id].first
                                              : Core::NoResourceSlot;
                        const u32 sslot = sampled_images.contains(smp_id)
                                              ? sampled_images[smp_id].second
                                              : Core::NoResourceSlot;
                        sampled_images[res_id] = {islot, sslot};
                    }
                    break;
                }

                case spv::Op::OpImage: {
                    if (len >= 4) {
                        const u32 res_id = words_[off + 2];
                        const u32 si_id = words_[off + 3];
                        if (sampled_images.contains(si_id)) {
                            sampled_images[res_id] = {sampled_images[si_id].first,
                                                      Core::NoResourceSlot};
                        }
                    }
                    break;
                }

                case spv::Op::OpImageSampleImplicitLod:
                case spv::Op::OpImageSampleExplicitLod:
                case spv::Op::OpImageSampleDrefImplicitLod:
                case spv::Op::OpImageSampleDrefExplicitLod:
                case spv::Op::OpImageSampleProjImplicitLod:
                case spv::Op::OpImageSampleProjExplicitLod:
                case spv::Op::OpImageGather:
                case spv::Op::OpImageDrefGather:
                case spv::Op::OpImageFetch:
                case spv::Op::OpImageRead: {
                    if (len < 5) {
                        break;
                    }
                    const u32 res_ty = words_[off + 1];
                    const u32 res_id = words_[off + 2];
                    const u32 img_id = words_[off + 3];
                    const IrVec coord = get_vec(words_[off + 4]);

                    u32 islot = Core::NoResourceSlot;
                    u32 sslot = Core::NoResourceSlot;
                    if (const auto sit = sampled_images.find(img_id); sit != sampled_images.end()) {
                        islot = sit->second.first;
                        sslot = sit->second.second;
                    } else if (const auto git = globals_.find(img_id); git != globals_.end()) {
                        islot = git->second.resource_slot;
                        sslot = git->second.sampler_slot;
                    }

                    if ((op == spv::Op::OpImageFetch || op == spv::Op::OpImageRead) &&
                        islot < out.resources.size() &&
                        out.resources[islot].kind == Core::ResourceKind::Buffer) {
                        IrVec res;
                        res.scalar_type = ScalarIrType(res_ty);
                        res.count = std::clamp<u32>(TypeWordCount(res_ty), 1u, 4u);
                        std::optional<u32> const_texel;
                        if (const auto cit = consts_.find(words_[off + 4]);
                            cit != consts_.end() && !cit->second.words.empty()) {
                            const_texel = cit->second.words[0];
                        }
                        u32 dyn_byte_off = Ir::NoValue;
                        if (!const_texel.has_value()) {
                            u32 idx_b32 = coord.comps[0];
                            if (coord.scalar_type != Ir::Type::B32) {
                                idx_b32 = out.ir.AddInst(blk, Ir::Op::Bitcast, Ir::Type::B32, false,
                                                         {idx_b32});
                            }
                            dyn_byte_off = out.ir.AddInst(blk, Ir::Op::IMul, Ir::Type::B32, false,
                                                          {idx_b32, const_u32_ir(blk, 16u)});
                        }
                        for (u32 w = 0; w < res.count; ++w) {
                            Ir::MemInfo mem{};
                            mem.kind = Ir::MemKind::BufferLoad;
                            mem.space = Ir::MemSpace::Global;
                            mem.access = Ir::MemRead;
                            mem.word = 0;
                            mem.words = 1;
                            mem.size = 4;
                            mem.offset = const_texel.has_value() ? (*const_texel * 16u + w * 4u)
                                                                 : (w * 4u);
                            std::vector<u32> margs;
                            if (dyn_byte_off != Ir::NoValue) {
                                mem.flags |= Ir::MemOffen;
                                mem.address_arg = 0;
                                mem.address_words = 1;
                                margs.push_back(dyn_byte_off);
                            }
                            const u32 midx =
                                add_mem(mem, islot, Core::NoResourceSlot, "spv_texbuf_load");
                            out.ir.mem[midx].group = midx;
                            const u32 raw_b32 = out.ir.AddInst(blk, Ir::Op::BufferLoad,
                                                               Ir::Type::B32, false, margs, midx);
                            res.comps[w] =
                                res.scalar_type == Ir::Type::B32
                                    ? raw_b32
                                    : out.ir.AddInst(blk, Ir::Op::Bitcast, res.scalar_type, false,
                                                     {raw_b32});
                        }
                        ssa_vals[res_id] = res;
                        break;
                    }

                    const bool is_gather =
                        op == spv::Op::OpImageGather || op == spv::Op::OpImageDrefGather;
                    const bool is_load =
                        op == spv::Op::OpImageFetch || op == spv::Op::OpImageRead;
                    const bool is_dref =
                        op == spv::Op::OpImageSampleDrefImplicitLod ||
                        op == spv::Op::OpImageSampleDrefExplicitLod ||
                        op == spv::Op::OpImageDrefGather;

                    const Ir::MemKind mkind = is_gather ? Ir::MemKind::ImageGather
                                              : is_load ? Ir::MemKind::ImageLoad
                                                        : Ir::MemKind::ImageSample;
                    const Ir::Op irop = is_gather ? Ir::Op::ImageGather
                                        : is_load ? Ir::Op::ImageLoad
                                                  : Ir::Op::ImageSample;

                    IrVec res;
                    res.scalar_type = ScalarIrType(res_ty);
                    res.count = std::clamp<u32>(TypeWordCount(res_ty), 1u, 4u);

                    std::vector<u32> margs;
                    const u32 addr_words = std::clamp<u32>(coord.count, 1u, 3u);
                    for (u32 c = 0; c < addr_words; ++c) {
                        margs.push_back(coord.comps[c]);
                    }
                    if (is_dref && len >= 6) {
                        const IrVec dref = get_vec(words_[off + 5]);
                        margs.push_back(dref.comps[0]);
                    }
                    if (op == spv::Op::OpImageSampleExplicitLod ||
                        op == spv::Op::OpImageFetch) {
                        // Force level-0 modifier for explicit LOD 0 so standaloneSpirvBackend works
                        margs.push_back(const_f32_ir(blk, 0.0f));
                    }

                    u32 group_idx = 0;
                    for (u32 w = 0; w < res.count; ++w) {
                        Ir::MemInfo mem{};
                        mem.kind = mkind;
                        mem.space = Ir::MemSpace::Image;
                        mem.access = Ir::MemRead;
                        mem.word = u8(w);
                        mem.words = u8(res.count);
                        mem.dmask = u8((1u << res.count) - 1u);
                        mem.address_arg = 0;
                        mem.address_words = u8(margs.size());
                        if (is_dref) {
                            mem.flags |= Ir::MemCompare;
                            mem.image_mods |= Ir::ImageModBit(Ir::ImageModPcf);
                        }
                        if (op == spv::Op::OpImageSampleExplicitLod) {
                            mem.image_mods |= Ir::ImageModBit(Ir::ImageModLod);
                        }
                        const u32 midx = add_mem(mem, islot, sslot, "spv_img_op");
                        if (w == 0) {
                            group_idx = midx;
                        }
                        out.ir.mem[midx].group = group_idx;
                        const u32 raw_b32 =
                            out.ir.AddInst(blk, irop, Ir::Type::B32, false, margs, midx);
                        res.comps[w] =
                            res.scalar_type == Ir::Type::B32
                                ? raw_b32
                                : out.ir.AddInst(blk, Ir::Op::Bitcast, res.scalar_type, false,
                                                 {raw_b32});
                    }
                    ssa_vals[res_id] = res;
                    break;
                }

                case spv::Op::OpCompositeConstruct: {
                    if (len < 3) {
                        break;
                    }
                    const u32 res_ty = words_[off + 1];
                    const u32 res_id = words_[off + 2];
                    IrVec res;
                    res.scalar_type = ScalarIrType(res_ty);
                    u32 cursor = 0;
                    for (u32 i = 3; i < len && cursor < 16u; ++i) {
                        const IrVec part = get_vec(words_[off + i]);
                        for (u32 c = 0; c < part.count && cursor < 16u; ++c) {
                            res.comps[cursor++] = part.comps[c];
                        }
                    }
                    res.count = std::max<u32>(cursor, 1u);
                    ssa_vals[res_id] = res;
                    break;
                }

                case spv::Op::OpCompositeExtract: {
                    if (len < 4) {
                        break;
                    }
                    const u32 res_ty = words_[off + 1];
                    const u32 res_id = words_[off + 2];
                    const u32 src_id = words_[off + 3];
                    const IrVec src = get_vec(src_id);
                    u32 flat_idx = 0;
                    if (const auto rtit = result_types_.find(src_id); rtit != result_types_.end()) {
                        flat_idx = CompositeFlatWordOffset(
                            rtit->second, std::span<const u32>(&words_[off + 4], len - 4u));
                    } else if (len == 5) {
                        const u32 wanted_words = std::clamp<u32>(TypeWordCount(res_ty), 1u, 16u);
                        flat_idx = words_[off + 4] * wanted_words;
                    } else if (len >= 6) {
                        flat_idx = words_[off + 4] * 4u + words_[off + 5];
                    }
                    IrVec res;
                    res.scalar_type = ScalarIrType(res_ty);
                    res.count = std::clamp<u32>(TypeWordCount(res_ty), 1u, 16u);
                    for (u32 c = 0; c < res.count; ++c) {
                        const u32 sidx = std::min<u32>(flat_idx + c, 15u);
                        res.comps[c] = src.comps[sidx] != Ir::NoValue
                                           ? src.comps[sidx]
                                           : out.ir.Undef(res.scalar_type, false);
                    }
                    ssa_vals[res_id] = res;
                    break;
                }

                case spv::Op::OpCompositeInsert: {
                    if (len < 5) {
                        break;
                    }
                    const u32 res_ty = words_[off + 1];
                    const u32 res_id = words_[off + 2];
                    const IrVec ins = get_vec(words_[off + 3]);
                    IrVec dst = get_vec(words_[off + 4], res_ty);
                    const u32 flat_idx =
                        len >= 6 ? CompositeFlatWordOffset(
                                       res_ty, std::span<const u32>(&words_[off + 5], len - 5u))
                                 : 0u;
                    for (u32 c = 0; c < ins.count && flat_idx + c < 16u; ++c) {
                        dst.comps[flat_idx + c] = ins.comps[c];
                    }
                    ssa_vals[res_id] = dst;
                    break;
                }

                case spv::Op::OpVectorExtractDynamic: {
                    if (len >= 5) {
                        const u32 res_ty = words_[off + 1];
                        const u32 res_id = words_[off + 2];
                        const IrVec vec = get_vec(words_[off + 3]);
                        const IrVec idx_v = get_vec(words_[off + 4]);
                        u32 idx_b32 = idx_v.comps[0];
                        if (idx_v.scalar_type != Ir::Type::B32) {
                            idx_b32 = out.ir.AddInst(blk, Ir::Op::Bitcast, Ir::Type::B32, false,
                                                     {idx_b32});
                        }
                        IrVec res;
                        res.scalar_type = ScalarIrType(res_ty);
                        res.count = 1;
                        u32 acc = vec.comps[0] != Ir::NoValue
                                      ? vec.comps[0]
                                      : out.ir.Undef(res.scalar_type, false);
                        for (u32 c = 1; c < vec.count && c < 16u; ++c) {
                            const u32 cmp = out.ir.AddInst(
                                blk, Ir::Op::ICmp, Ir::Type::U1, false,
                                {idx_b32, const_u32_ir(blk, c)}, u32(Ir::IntCond::Eq));
                            const u32 cand = vec.comps[c] != Ir::NoValue ? vec.comps[c] : acc;
                            acc = out.ir.AddInst(blk, Ir::Op::Select, res.scalar_type, false,
                                                 {cmp, cand, acc});
                        }
                        res.comps[0] = acc;
                        ++out.ir.alu_translated;
                        ssa_vals[res_id] = res;
                    }
                    break;
                }

                case spv::Op::OpVectorInsertDynamic: {
                    if (len >= 6) {
                        const u32 res_ty = words_[off + 1];
                        const u32 res_id = words_[off + 2];
                        IrVec dst = get_vec(words_[off + 3], res_ty);
                        const IrVec val = get_vec(words_[off + 4]);
                        const IrVec idx_v = get_vec(words_[off + 5]);
                        u32 idx_b32 = idx_v.comps[0];
                        if (idx_v.scalar_type != Ir::Type::B32) {
                            idx_b32 = out.ir.AddInst(blk, Ir::Op::Bitcast, Ir::Type::B32, false,
                                                     {idx_b32});
                        }
                        for (u32 c = 0; c < dst.count && c < 16u; ++c) {
                            const u32 cmp = out.ir.AddInst(
                                blk, Ir::Op::ICmp, Ir::Type::U1, false,
                                {idx_b32, const_u32_ir(blk, c)}, u32(Ir::IntCond::Eq));
                            dst.comps[c] = out.ir.AddInst(blk, Ir::Op::Select, dst.scalar_type,
                                                          false, {cmp, val.comps[0], dst.comps[c]});
                        }
                        ++out.ir.alu_translated;
                        ssa_vals[res_id] = dst;
                    }
                    break;
                }

                case spv::Op::OpTranspose: {
                    if (len >= 4) {
                        const u32 res_ty = words_[off + 1];
                        const u32 res_id = words_[off + 2];
                        const IrVec src = get_vec(words_[off + 3]);
                        const auto rtit = types_.find(res_ty);
                        const u32 dst_cols =
                            rtit != types_.end() ? std::clamp<u32>(rtit->second.count, 1u, 4u) : 4u;
                        const u32 dst_rows =
                            rtit != types_.end()
                                ? std::clamp<u32>(TypeWordCount(rtit->second.elem_type), 1u, 4u)
                                : 4u;
                        // Source matrix has `src_cols = dst_rows` columns of `src_rows = dst_cols`
                        IrVec res;
                        res.scalar_type = src.scalar_type;
                        res.count = std::min<u32>(dst_cols * dst_rows, 16u);
                        for (u32 c = 0; c < dst_cols; ++c) {
                            for (u32 r = 0; r < dst_rows; ++r) {
                                const u32 src_idx = std::min<u32>(r * dst_cols + c, 15u);
                                res.comps[c * dst_rows + r] =
                                    src.comps[src_idx] != Ir::NoValue
                                        ? src.comps[src_idx]
                                        : out.ir.Undef(res.scalar_type, false);
                            }
                        }
                        ++out.ir.alu_translated;
                        ssa_vals[res_id] = res;
                    }
                    break;
                }

                case spv::Op::OpImageQuerySizeLod:
                case spv::Op::OpImageQuerySize: {
                    if (len >= 4) {
                        const u32 res_ty = words_[off + 1];
                        const u32 res_id = words_[off + 2];
                        IrVec res;
                        res.scalar_type = ScalarIrType(res_ty);
                        res.count = std::clamp<u32>(TypeWordCount(res_ty), 1u, 4u);
                        for (u32 c = 0; c < res.count; ++c) {
                            res.comps[c] = const_u32_ir(blk, c == 0 ? 1920u : 1080u);
                        }
                        ssa_vals[res_id] = res;
                    }
                    break;
                }

                case spv::Op::OpDPdx:
                case spv::Op::OpDPdy:
                case spv::Op::OpDPdxFine:
                case spv::Op::OpDPdyFine:
                case spv::Op::OpDPdxCoarse:
                case spv::Op::OpDPdyCoarse:
                case spv::Op::OpFwidth:
                case spv::Op::OpFwidthFine:
                case spv::Op::OpFwidthCoarse: {
                    if (len >= 4) {
                        const u32 res_ty = words_[off + 1];
                        const u32 res_id = words_[off + 2];
                        const IrVec src = get_vec(words_[off + 3], res_ty);
                        IrVec res;
                        res.scalar_type = ScalarIrType(res_ty);
                        res.count = std::clamp<u32>(TypeWordCount(res_ty), 1u, 16u);
                        const bool is_fw = op == spv::Op::OpFwidth ||
                                           op == spv::Op::OpFwidthFine ||
                                           op == spv::Op::OpFwidthCoarse;
                        for (u32 c = 0; c < res.count; ++c) {
                            const u32 sv = src.comps[std::min(c, src.count - 1u)];
                            res.comps[c] = out.ir.AddInst(
                                blk, is_fw ? Ir::Op::FAbs : Ir::Op::Copy, res.scalar_type, false,
                                {sv});
                        }
                        ++out.ir.alu_translated;
                        ssa_vals[res_id] = res;
                    }
                    break;
                }

                case spv::Op::OpVectorShuffle: {
                    if (len < 5) {
                        break;
                    }
                    const u32 res_ty = words_[off + 1];
                    const u32 res_id = words_[off + 2];
                    const IrVec v0 = get_vec(words_[off + 3]);
                    const IrVec v1 = get_vec(words_[off + 4]);
                    IrVec res;
                    res.scalar_type = ScalarIrType(res_ty);
                    res.count = std::min<u32>(len - 5u, 16u);
                    for (u32 c = 0; c < res.count; ++c) {
                        const u32 sel = words_[off + 5 + c];
                        if (sel == 0xFFFFFFFFu) {
                            res.comps[c] = out.ir.Undef(res.scalar_type, false);
                        } else if (sel < v0.count) {
                            res.comps[c] = v0.comps[sel];
                        } else if (sel - v0.count < v1.count) {
                            res.comps[c] = v1.comps[sel - v0.count];
                        } else {
                            res.comps[c] = out.ir.Undef(res.scalar_type, false);
                        }
                    }
                    ssa_vals[res_id] = res;
                    break;
                }

                case spv::Op::OpCopyObject: {
                    if (len >= 4) {
                        ssa_vals[words_[off + 2]] = get_vec(words_[off + 3], words_[off + 1]);
                    }
                    break;
                }

                case spv::Op::OpDot: {
                    if (len >= 5) {
                        const IrVec a = get_vec(words_[off + 3]);
                        const IrVec b = get_vec(words_[off + 4]);
                        IrVec res;
                        res.scalar_type = Ir::Type::F32;
                        res.count = 1;
                        res.comps[0] = emit_dot(blk, a, b, std::min(a.count, b.count));
                        ++out.ir.alu_translated;
                        ssa_vals[words_[off + 2]] = res;
                    }
                    break;
                }

                case spv::Op::OpMatrixTimesVector: {
                    // Matrix `M` has `cols` columns of `rows` elements: result[r] = sum_c M[c, r] * v[c]
                    if (len >= 5) {
                        const u32 res_ty = words_[off + 1];
                        const u32 res_id = words_[off + 2];
                        const IrVec mat = get_vec(words_[off + 3]);
                        const IrVec vec = get_vec(words_[off + 4]);
                        const u32 rows = std::clamp<u32>(TypeWordCount(res_ty), 1u, 4u);
                        const u32 cols = std::clamp<u32>(vec.count, 1u, 4u);
                        IrVec res;
                        res.scalar_type = Ir::Type::F32;
                        res.count = rows;
                        for (u32 r = 0; r < rows; ++r) {
                            u32 acc = out.ir.AddInst(blk, Ir::Op::FMul, Ir::Type::F32, false,
                                                     {mat.comps[r], vec.comps[0]});
                            for (u32 c = 1; c < cols; ++c) {
                                const u32 m_elem = mat.comps[std::min<u32>(c * rows + r, 15u)];
                                acc = out.ir.AddInst(blk, Ir::Op::FFma, Ir::Type::F32, false,
                                                     {m_elem, vec.comps[c], acc});
                            }
                            res.comps[r] = acc;
                        }
                        ++out.ir.alu_translated;
                        ssa_vals[res_id] = res;
                    }
                    break;
                }

                case spv::Op::OpVectorTimesMatrix: {
                    // result[c] = dot(vec, M_col[c])
                    if (len >= 5) {
                        const u32 res_ty = words_[off + 1];
                        const u32 res_id = words_[off + 2];
                        const IrVec vec = get_vec(words_[off + 3]);
                        const IrVec mat = get_vec(words_[off + 4]);
                        const u32 cols = std::clamp<u32>(TypeWordCount(res_ty), 1u, 4u);
                        const u32 rows = std::clamp<u32>(vec.count, 1u, 4u);
                        IrVec res;
                        res.scalar_type = Ir::Type::F32;
                        res.count = cols;
                        for (u32 c = 0; c < cols; ++c) {
                            u32 acc = out.ir.AddInst(
                                blk, Ir::Op::FMul, Ir::Type::F32, false,
                                {vec.comps[0], mat.comps[std::min<u32>(c * rows, 15u)]});
                            for (u32 r = 1; r < rows; ++r) {
                                acc = out.ir.AddInst(
                                    blk, Ir::Op::FFma, Ir::Type::F32, false,
                                    {vec.comps[r], mat.comps[std::min<u32>(c * rows + r, 15u)], acc});
                            }
                            res.comps[c] = acc;
                        }
                        ++out.ir.alu_translated;
                        ssa_vals[res_id] = res;
                    }
                    break;
                }

                case spv::Op::OpMatrixTimesMatrix: {
                    if (len >= 5) {
                        const u32 res_ty = words_[off + 1];
                        const u32 res_id = words_[off + 2];
                        const IrVec a = get_vec(words_[off + 3]);
                        const IrVec b = get_vec(words_[off + 4]);
                        const auto rtit = types_.find(res_ty);
                        const u32 cols =
                            rtit != types_.end() ? std::clamp<u32>(rtit->second.count, 1u, 4u) : 4u;
                        const u32 rows = rtit != types_.end()
                                             ? std::clamp<u32>(TypeWordCount(rtit->second.elem_type), 1u, 4u)
                                             : 4u;
                        const u32 inner = std::clamp<u32>(a.count / rows, 1u, 4u);
                        IrVec res;
                        res.scalar_type = Ir::Type::F32;
                        res.count = std::min<u32>(cols * rows, 16u);
                        for (u32 c = 0; c < cols; ++c) {
                            for (u32 r = 0; r < rows; ++r) {
                                u32 acc = out.ir.AddInst(
                                    blk, Ir::Op::FMul, Ir::Type::F32, false,
                                    {a.comps[r], b.comps[c * inner]});
                                for (u32 k = 1; k < inner; ++k) {
                                    acc = out.ir.AddInst(
                                        blk, Ir::Op::FFma, Ir::Type::F32, false,
                                        {a.comps[k * rows + r], b.comps[c * inner + k], acc});
                                }
                                res.comps[c * rows + r] = acc;
                            }
                        }
                        ++out.ir.alu_translated;
                        ssa_vals[res_id] = res;
                    }
                    break;
                }

                case spv::Op::OpVectorTimesScalar:
                case spv::Op::OpMatrixTimesScalar: {
                    if (len >= 5) {
                        const u32 res_ty = words_[off + 1];
                        const u32 res_id = words_[off + 2];
                        const IrVec v = get_vec(words_[off + 3], res_ty);
                        const IrVec s = get_vec(words_[off + 4]);
                        IrVec res;
                        res.scalar_type = v.scalar_type;
                        res.count = v.count;
                        for (u32 c = 0; c < res.count; ++c) {
                            res.comps[c] = out.ir.AddInst(blk, Ir::Op::FMul, res.scalar_type, false,
                                                          {v.comps[c], s.comps[0]});
                        }
                        ++out.ir.alu_translated;
                        ssa_vals[res_id] = res;
                    }
                    break;
                }

                case spv::Op::OpExtInst: {
                    if (len >= 5 && words_[off + 3] == glsl_ext_id_) {
                        LiftGlslExtInst(out, blk, off, len, ssa_vals, get_vec, emit_dot);
                    }
                    break;
                }

                default:
                    LiftAluOrCmpInst(out, blk, op, off, len, ssa_vals, get_vec);
                    break;
                }
        };

        // Lift instructions block-by-block in RPO/raw order.
        for (const RawBlock& rb : raw_blocks_) {
            const u32 ir_b = IrBlockForRawBlock(out, rb.index);
            Ir::Block& blk = out.ir.blocks[ir_b];
            for (const size_t idx : rb.inst_indices) {
                const auto [off, len] = entry_inst_spans_[idx];
                lift_one_span(lift_one_span, blk, ir_b, off, len, 0u, nullptr);
            }
        }

        // Emit consolidated stage exports once in the exit block.
        EmitPendingExports(out, out.ir.blocks[std::min<u32>(
                                    last_return_ir_block, u32(out.ir.blocks.size() - 1u))]);

        // Populate incoming operands of all pre-created Phi nodes.
        for (const PendingPhi& pp : pending_phis) {
            Ir::Block& blk = out.ir.blocks[pp.ir_block];
            if (blk.cfg_block >= out.cfg.blocks.size()) {
                continue;
            }
            const auto& preds = out.cfg.blocks[blk.cfg_block].pred;
            const u32 comp_count = std::clamp<u32>(TypeWordCount(pp.type_id), 1u, 16u);
            for (u32 w = 3; w + 1 < pp.len; w += 2) {
                const IrVec val = get_vec(words_[pp.word_offset + w], pp.type_id);
                const u32 pred_label = words_[pp.word_offset + w + 1];
                const auto rbit = block_by_label_.find(pred_label);
                if (rbit == block_by_label_.end()) {
                    continue;
                }
                const u32 pred_ir = IrBlockForRawBlock(out, rbit->second);
                const u32 pred_cfg = out.ir.blocks[pred_ir].cfg_block;
                for (u32 slot = 0; slot < preds.size(); ++slot) {
                    if (preds[slot] == pred_cfg) {
                        for (u32 c = 0; c < comp_count; ++c) {
                            Ir::Phi& phi = blk.phis[pp.phi_indices[c]];
                            auto inc = out.ir.MutableIncoming(phi);
                            if (slot < inc.size() && val.comps[c] != Ir::NoValue) {
                                inc[slot] = val.comps[c];
                            }
                        }
                    }
                }
            }
        }

        return true;
    }

    template <typename GetVecFn, typename DotFn>
    void LiftGlslExtInst(Core::FrontendOutput& out, Ir::Block& blk, u32 off, u32 len,
                         std::unordered_map<u32, IrVec>& ssa_vals, GetVecFn& get_vec,
                         DotFn& emit_dot) {
        const u32 res_ty = words_[off + 1];
        const u32 res_id = words_[off + 2];
        const u32 ext_op = words_[off + 4];
        IrVec res;
        res.scalar_type = ScalarIrType(res_ty);
        res.count = std::clamp<u32>(TypeWordCount(res_ty), 1u, 16u);

        const auto unary = [&](Ir::Op irop) {
            const IrVec a = get_vec(words_[off + 5], res_ty);
            for (u32 c = 0; c < res.count; ++c) {
                res.comps[c] = out.ir.AddInst(blk, irop, res.scalar_type, false, {a.comps[c]});
            }
        };
        const auto binary = [&](Ir::Op irop) {
            const IrVec a = get_vec(words_[off + 5], res_ty);
            const IrVec b = get_vec(words_[off + 6], res_ty);
            for (u32 c = 0; c < res.count; ++c) {
                res.comps[c] =
                    out.ir.AddInst(blk, irop, res.scalar_type, false, {a.comps[c], b.comps[c]});
            }
        };

        switch (ext_op) {
        case GLSLstd450RoundEven:
            if (len >= 6) unary(Ir::Op::FRndNe);
            break;
        case GLSLstd450Trunc:
            if (len >= 6) unary(Ir::Op::FTrunc);
            break;
        case GLSLstd450FAbs:
            if (len >= 6) unary(Ir::Op::FAbs);
            break;
        case GLSLstd450SAbs:
            if (len >= 6) unary(Ir::Op::IAbs);
            break;
        case GLSLstd450Floor:
            if (len >= 6) unary(Ir::Op::FFloor);
            break;
        case GLSLstd450Ceil:
            if (len >= 6) unary(Ir::Op::FCeil);
            break;
        case GLSLstd450Fract:
            if (len >= 6) unary(Ir::Op::FFract);
            break;
        case GLSLstd450Sin:
            if (len >= 6) unary(Ir::Op::FSin);
            break;
        case GLSLstd450Cos:
            if (len >= 6) unary(Ir::Op::FCos);
            break;
        case GLSLstd450Exp2:
            if (len >= 6) unary(Ir::Op::FExp2);
            break;
        case GLSLstd450Log2:
            if (len >= 6) unary(Ir::Op::FLog2);
            break;
        case GLSLstd450Sqrt:
            if (len >= 6) unary(Ir::Op::FSqrt);
            break;
        case GLSLstd450InverseSqrt:
            if (len >= 6) unary(Ir::Op::FRsqrt);
            break;
        case GLSLstd450Pow:
            if (len >= 7) {
                const IrVec a = get_vec(words_[off + 5], res_ty);
                const IrVec b = get_vec(words_[off + 6], res_ty);
                for (u32 c = 0; c < res.count; ++c) {
                    const u32 lg = out.ir.AddInst(blk, Ir::Op::FLog2, res.scalar_type, false, {a.comps[c]});
                    const u32 pr = out.ir.AddInst(blk, Ir::Op::FMul, res.scalar_type, false, {lg, b.comps[c]});
                    res.comps[c] = out.ir.AddInst(blk, Ir::Op::FExp2, res.scalar_type, false, {pr});
                }
            }
            break;
        case GLSLstd450FMin:
        case GLSLstd450NMin:
            if (len >= 7) binary(Ir::Op::FMin);
            break;
        case GLSLstd450FMax:
        case GLSLstd450NMax:
            if (len >= 7) binary(Ir::Op::FMax);
            break;
        case GLSLstd450UMin:
        case GLSLstd450SMin:
            if (len >= 7) {
                const IrVec a = get_vec(words_[off + 5], res_ty);
                const IrVec b = get_vec(words_[off + 6], res_ty);
                const u32 fl = ext_op == GLSLstd450SMin ? Ir::FlagSigned : 0u;
                for (u32 c = 0; c < res.count; ++c) {
                    res.comps[c] = out.ir.AddInst(blk, Ir::Op::IMin, Ir::Type::B32, false,
                                                  {a.comps[c], b.comps[c]}, 0, fl);
                }
            }
            break;
        case GLSLstd450UMax:
        case GLSLstd450SMax:
            if (len >= 7) {
                const IrVec a = get_vec(words_[off + 5], res_ty);
                const IrVec b = get_vec(words_[off + 6], res_ty);
                const u32 fl = ext_op == GLSLstd450SMax ? Ir::FlagSigned : 0u;
                for (u32 c = 0; c < res.count; ++c) {
                    res.comps[c] = out.ir.AddInst(blk, Ir::Op::IMax, Ir::Type::B32, false,
                                                  {a.comps[c], b.comps[c]}, 0, fl);
                }
            }
            break;
        case GLSLstd450FClamp:
        case GLSLstd450NClamp:
            if (len >= 8) {
                const IrVec x = get_vec(words_[off + 5], res_ty);
                const IrVec lo = get_vec(words_[off + 6], res_ty);
                const IrVec hi = get_vec(words_[off + 7], res_ty);
                for (u32 c = 0; c < res.count; ++c) {
                    const u32 mx = out.ir.AddInst(blk, Ir::Op::FMax, res.scalar_type, false,
                                                  {x.comps[c], lo.comps[c]});
                    res.comps[c] = out.ir.AddInst(blk, Ir::Op::FMin, res.scalar_type, false,
                                                  {mx, hi.comps[c]});
                }
            }
            break;
        case GLSLstd450FMix:
            if (len >= 8) {
                const IrVec a = get_vec(words_[off + 5], res_ty);
                const IrVec b = get_vec(words_[off + 6], res_ty);
                const IrVec t = get_vec(words_[off + 7], res_ty);
                for (u32 c = 0; c < res.count; ++c) {
                    const u32 diff = out.ir.AddInst(blk, Ir::Op::FSub, res.scalar_type, false,
                                                    {b.comps[c], a.comps[c]});
                    res.comps[c] = out.ir.AddInst(blk, Ir::Op::FFma, res.scalar_type, false,
                                                  {diff, t.comps[std::min(c, t.count - 1u)], a.comps[c]});
                }
            }
            break;
        case GLSLstd450Fma:
            if (len >= 8) {
                const IrVec a = get_vec(words_[off + 5], res_ty);
                const IrVec b = get_vec(words_[off + 6], res_ty);
                const IrVec d = get_vec(words_[off + 7], res_ty);
                for (u32 c = 0; c < res.count; ++c) {
                    res.comps[c] = out.ir.AddInst(blk, Ir::Op::FFma, res.scalar_type, false,
                                                  {a.comps[c], b.comps[c], d.comps[c]});
                }
            }
            break;
        case GLSLstd450Length:
            if (len >= 6) {
                const IrVec a = get_vec(words_[off + 5]);
                const u32 d2 = emit_dot(blk, a, a, a.count);
                res.count = 1;
                res.comps[0] = out.ir.AddInst(blk, Ir::Op::FSqrt, Ir::Type::F32, false, {d2});
            }
            break;
        case GLSLstd450Normalize:
            if (len >= 6) {
                const IrVec a = get_vec(words_[off + 5], res_ty);
                const u32 d2 = emit_dot(blk, a, a, a.count);
                const u32 inv = out.ir.AddInst(blk, Ir::Op::FRsqrt, Ir::Type::F32, false, {d2});
                for (u32 c = 0; c < res.count; ++c) {
                    res.comps[c] =
                        out.ir.AddInst(blk, Ir::Op::FMul, Ir::Type::F32, false, {a.comps[c], inv});
                }
            }
            break;
        case GLSLstd450Cross:
            if (len >= 7) {
                const IrVec a = get_vec(words_[off + 5], res_ty);
                const IrVec b = get_vec(words_[off + 6], res_ty);
                res.count = 3;
                auto cross_c = [&](u32 i, u32 j) {
                    const u32 p0 = out.ir.AddInst(blk, Ir::Op::FMul, Ir::Type::F32, false,
                                                  {a.comps[i], b.comps[j]});
                    const u32 p1 = out.ir.AddInst(blk, Ir::Op::FMul, Ir::Type::F32, false,
                                                  {a.comps[j], b.comps[i]});
                    return out.ir.AddInst(blk, Ir::Op::FSub, Ir::Type::F32, false, {p0, p1});
                };
                res.comps[0] = cross_c(1, 2);
                res.comps[1] = cross_c(2, 0);
                res.comps[2] = cross_c(0, 1);
            }
            break;
        default: {
            // Propagate operand dataflow via Copy/FAdd so origin tainting stays conservative
            if (len >= 6) {
                const IrVec a = get_vec(words_[off + 5], res_ty);
                for (u32 c = 0; c < res.count; ++c) {
                    res.comps[c] = out.ir.AddInst(blk, Ir::Op::Copy, res.scalar_type, false,
                                                  {a.comps[std::min(c, a.count - 1u)]});
                }
            } else {
                for (u32 c = 0; c < res.count; ++c) {
                    res.comps[c] = out.ir.Undef(res.scalar_type, false);
                }
            }
            break;
        }
        }
        ++out.ir.alu_translated;
        ssa_vals[res_id] = res;
    }

    template <typename GetVecFn>
    void LiftAluOrCmpInst(Core::FrontendOutput& out, Ir::Block& blk, spv::Op op, u32 off, u32 len,
                          std::unordered_map<u32, IrVec>& ssa_vals, GetVecFn& get_vec) {
        if (len < 4) {
            return;
        }
        const u32 res_ty = words_[off + 1];
        const u32 res_id = words_[off + 2];
        if (!types_.contains(res_ty) || types_[res_ty].kind == SpvTypeKind::Void ||
            types_[res_ty].kind == SpvTypeKind::Pointer) {
            return;
        }

        IrVec res;
        res.scalar_type = ScalarIrType(res_ty);
        res.count = std::clamp<u32>(TypeWordCount(res_ty), 1u, 16u);

        const auto bin = [&](Ir::Op irop, u32 flags = 0) {
            if (len < 5) return false;
            const IrVec a = get_vec(words_[off + 3], res_ty);
            const IrVec b = get_vec(words_[off + 4], res_ty);
            for (u32 c = 0; c < res.count; ++c) {
                res.comps[c] = out.ir.AddInst(blk, irop, res.scalar_type, false,
                                              {a.comps[std::min(c, a.count - 1u)],
                                               b.comps[std::min(c, b.count - 1u)]},
                                              0, flags);
            }
            return true;
        };
        const auto un = [&](Ir::Op irop, u32 flags = 0) {
            const IrVec a = get_vec(words_[off + 3]);
            for (u32 c = 0; c < res.count; ++c) {
                res.comps[c] = out.ir.AddInst(blk, irop, res.scalar_type, false,
                                              {a.comps[std::min(c, a.count - 1u)]}, 0, flags);
            }
            return true;
        };
        const auto fcmp = [&](Ir::FpCond cond) {
            if (len < 5) return false;
            const IrVec a = get_vec(words_[off + 3]);
            const IrVec b = get_vec(words_[off + 4]);
            for (u32 c = 0; c < res.count; ++c) {
                res.comps[c] = out.ir.AddInst(blk, Ir::Op::FCmp, Ir::Type::U1, false,
                                              {a.comps[std::min(c, a.count - 1u)],
                                               b.comps[std::min(c, b.count - 1u)]},
                                              u32(cond));
            }
            return true;
        };
        const auto icmp = [&](Ir::IntCond cond, u32 flags = 0) {
            if (len < 5) return false;
            const IrVec a = get_vec(words_[off + 3]);
            const IrVec b = get_vec(words_[off + 4]);
            for (u32 c = 0; c < res.count; ++c) {
                res.comps[c] = out.ir.AddInst(blk, Ir::Op::ICmp, Ir::Type::U1, false,
                                              {a.comps[std::min(c, a.count - 1u)],
                                               b.comps[std::min(c, b.count - 1u)]},
                                              u32(cond), flags);
            }
            return true;
        };

        bool handled = false;
        switch (op) {
        case spv::Op::OpFAdd: handled = bin(Ir::Op::FAdd); break;
        case spv::Op::OpFSub: handled = bin(Ir::Op::FSub); break;
        case spv::Op::OpFMul: handled = bin(Ir::Op::FMul); break;
        case spv::Op::OpFDiv:
            if (len >= 5) {
                const IrVec a = get_vec(words_[off + 3], res_ty);
                const IrVec b = get_vec(words_[off + 4], res_ty);
                for (u32 c = 0; c < res.count; ++c) {
                    const u32 rcp = out.ir.AddInst(blk, Ir::Op::FRcp, res.scalar_type, false,
                                                   {b.comps[std::min(c, b.count - 1u)]});
                    res.comps[c] = out.ir.AddInst(blk, Ir::Op::FMul, res.scalar_type, false,
                                                  {a.comps[std::min(c, a.count - 1u)], rcp});
                }
                handled = true;
            }
            break;
        case spv::Op::OpFNegate: handled = un(Ir::Op::FNeg); break;
        case spv::Op::OpIAdd: handled = bin(Ir::Op::IAdd); break;
        case spv::Op::OpISub: handled = bin(Ir::Op::ISub); break;
        case spv::Op::OpIMul: handled = bin(Ir::Op::IMul); break;
        case spv::Op::OpSNegate: handled = un(Ir::Op::INeg); break;
        case spv::Op::OpBitwiseAnd:
        case spv::Op::OpLogicalAnd: handled = bin(Ir::Op::And); break;
        case spv::Op::OpBitwiseOr:
        case spv::Op::OpLogicalOr: handled = bin(Ir::Op::Or); break;
        case spv::Op::OpBitwiseXor: handled = bin(Ir::Op::Xor); break;
        case spv::Op::OpNot:
        case spv::Op::OpLogicalNot: handled = un(Ir::Op::Not); break;
        case spv::Op::OpShiftLeftLogical: handled = bin(Ir::Op::Shl); break;
        case spv::Op::OpShiftRightLogical: handled = bin(Ir::Op::ShrL); break;
        case spv::Op::OpShiftRightArithmetic: handled = bin(Ir::Op::ShrA); break;
        case spv::Op::OpBitcast: handled = un(Ir::Op::Bitcast); break;
        case spv::Op::OpConvertFToS: handled = un(Ir::Op::CvtFToI, Ir::FlagSigned); break;
        case spv::Op::OpConvertFToU: handled = un(Ir::Op::CvtFToU); break;
        case spv::Op::OpConvertSToF: handled = un(Ir::Op::CvtIToF, Ir::FlagSigned); break;
        case spv::Op::OpConvertUToF: handled = un(Ir::Op::CvtUToF); break;
        case spv::Op::OpFConvert: handled = un(Ir::Op::FConvert); break;
        case spv::Op::OpUConvert: handled = un(Ir::Op::ZeroExtend); break;
        case spv::Op::OpSConvert: handled = un(Ir::Op::SignExtend); break;
        case spv::Op::OpBitFieldUExtract:
        case spv::Op::OpBitFieldSExtract:
            if (len >= 6) {
                const IrVec base = get_vec(words_[off + 3], res_ty);
                const IrVec boff = get_vec(words_[off + 4]);
                const IrVec bcnt = get_vec(words_[off + 5]);
                const u32 fl = op == spv::Op::OpBitFieldSExtract ? Ir::FlagSigned : 0u;
                for (u32 c = 0; c < res.count; ++c) {
                    res.comps[c] = out.ir.AddInst(
                        blk, Ir::Op::Bfe, Ir::Type::B32, false,
                        {base.comps[std::min(c, base.count - 1u)], boff.comps[0], bcnt.comps[0]},
                        0, fl);
                }
                handled = true;
            }
            break;
        case spv::Op::OpSelect:
            if (len >= 6) {
                const IrVec cond = get_vec(words_[off + 3]);
                const IrVec tv = get_vec(words_[off + 4], res_ty);
                const IrVec fv = get_vec(words_[off + 5], res_ty);
                for (u32 c = 0; c < res.count; ++c) {
                    res.comps[c] = out.ir.AddInst(
                        blk, Ir::Op::Select, res.scalar_type, false,
                        {cond.comps[std::min(c, cond.count - 1u)],
                         tv.comps[std::min(c, tv.count - 1u)],
                         fv.comps[std::min(c, fv.count - 1u)]});
                }
                handled = true;
            }
            break;
        case spv::Op::OpFOrdEqual:
        case spv::Op::OpFUnordEqual: handled = fcmp(Ir::FpCond::Eq); break;
        case spv::Op::OpFOrdNotEqual:
        case spv::Op::OpFUnordNotEqual: handled = fcmp(Ir::FpCond::Lg); break;
        case spv::Op::OpFOrdLessThan:
        case spv::Op::OpFUnordLessThan: handled = fcmp(Ir::FpCond::Lt); break;
        case spv::Op::OpFOrdLessThanEqual:
        case spv::Op::OpFUnordLessThanEqual: handled = fcmp(Ir::FpCond::Le); break;
        case spv::Op::OpFOrdGreaterThan:
        case spv::Op::OpFUnordGreaterThan: handled = fcmp(Ir::FpCond::Gt); break;
        case spv::Op::OpFOrdGreaterThanEqual:
        case spv::Op::OpFUnordGreaterThanEqual: handled = fcmp(Ir::FpCond::Ge); break;
        case spv::Op::OpIEqual:
        case spv::Op::OpLogicalEqual: handled = icmp(Ir::IntCond::Eq); break;
        case spv::Op::OpINotEqual:
        case spv::Op::OpLogicalNotEqual: handled = icmp(Ir::IntCond::Ne); break;
        case spv::Op::OpULessThan: handled = icmp(Ir::IntCond::Lt); break;
        case spv::Op::OpSLessThan: handled = icmp(Ir::IntCond::Lt, Ir::FlagSigned); break;
        case spv::Op::OpULessThanEqual: handled = icmp(Ir::IntCond::Le); break;
        case spv::Op::OpSLessThanEqual: handled = icmp(Ir::IntCond::Le, Ir::FlagSigned); break;
        case spv::Op::OpUGreaterThan: handled = icmp(Ir::IntCond::Gt); break;
        case spv::Op::OpSGreaterThan: handled = icmp(Ir::IntCond::Gt, Ir::FlagSigned); break;
        case spv::Op::OpUGreaterThanEqual: handled = icmp(Ir::IntCond::Ge); break;
        case spv::Op::OpSGreaterThanEqual: handled = icmp(Ir::IntCond::Ge, Ir::FlagSigned); break;
        default:
            break;
        }

        if (handled) {
            ++out.ir.alu_translated;
            ssa_vals[res_id] = res;
        }
    }

    void EmitPendingExports(Core::FrontendOutput& out, Ir::Block& blk) {
        auto emit_exp = [&](u8 target, u8 en_mask, const std::array<u32, 4>& vals, bool done) {
            std::vector<u32> args;
            for (u32 c = 0; c < 4; ++c) {
                if (((en_mask >> c) & 1u) == 0) {
                    continue;
                }
                u32 v = vals[c];
                if (v == Ir::NoValue) {
                    v = out.ir.AddInst(blk, Ir::Op::Const, Ir::Type::F32, true, {}, 0u);
                }
                args.push_back(v);
            }
            if (args.empty()) {
                return;
            }
            Ir::MemInfo mem{};
            mem.kind = Ir::MemKind::Export;
            mem.space = Ir::MemSpace::Export;
            mem.access = Ir::MemWrite;
            mem.exp_target = target;
            mem.exp_en = en_mask;
            mem.data_arg = 0;
            mem.data_words = u8(args.size());
            if (done) {
                mem.flags |= Ir::MemDone;
            }
            const u32 midx = u32(out.ir.mem.size());
            mem.name = u16(out.ir.mem_names.size());
            mem.group = midx;
            out.ir.mem.push_back(mem);
            out.ir.mem_names.emplace_back("spv_export");
            out.node_slots.push_back(Core::NoResourceSlot);
            out.node_sampler_slots.push_back(Core::NoResourceSlot);
            out.ir.AddVoid(blk, Ir::Op::Export, args, midx);
        };

        for (const u32 gid : global_order_) {
            const GlobalVarInfo& gv = globals_[gid];
            if (gv.storage != spv::StorageClass::Output) {
                continue;
            }
            for (const auto& [b_key, vals] : gv.builtin_outputs) {
                const auto mask_it = gv.builtin_output_masks.find(b_key);
                const u8 mask = mask_it != gv.builtin_output_masks.end()
                                    ? u8(mask_it->second & 0xFu)
                                    : 0u;
                if (mask == 0) {
                    continue;
                }
                const auto builtin = static_cast<spv::BuiltIn>(b_key);
                if (builtin == spv::BuiltIn::Position) {
                    emit_exp(u8(out.stage_interface.export_pos0_target), 0xFu, vals, true);
                } else if (builtin == spv::BuiltIn::FragDepth) {
                    emit_exp(8u, 0x1u, vals, false);
                }
            }
            if (gv.output_mask != 0) {
                const auto dit = decos_.find(gid);
                const u32 loc = (dit != decos_.end() && dit->second.location.has_value())
                                    ? *dit->second.location
                                    : 0u;
                std::array<u32, 4> vals{gv.output_vals[0], gv.output_vals[1], gv.output_vals[2],
                                        gv.output_vals[3]};
                if (stage_ == Core::ShaderStage::Fragment && loc < 8u) {
                    emit_exp(u8(loc), u8(gv.output_mask & 0xFu), vals, loc == 0u);
                } else if (stage_ != Core::ShaderStage::Fragment && loc < 32u) {
                    emit_exp(u8(out.stage_interface.export_first_param_target + loc),
                             u8(gv.output_mask & 0xFu), vals, false);
                }
            }
        }
    }
};

// ---- C99 BineShaderFrontendVtable wrappers ----
int SpirvGetRegisterModelAbi(uint32_t wave_size, BineShaderRegisterModel* out_model) {
    if (out_model == nullptr) {
        return 0;
    }
    bine_shader_register_model_init(out_model);
    out_model->native_wave_size = wave_size != 0u ? wave_size : kSpirvRegisterModel.native_wave_size;
    out_model->bank_count = kSpirvRegisterModel.bank_count;
    out_model->exec_var = BINE_SHADER_FRONTEND_INVALID_VAR;
    out_model->cond_var = BINE_SHADER_FRONTEND_INVALID_VAR;
    out_model->carry_var = BINE_SHADER_FRONTEND_INVALID_VAR;
    out_model->aux_var = BINE_SHADER_FRONTEND_INVALID_VAR;
    out_model->total_vars = kSpirvRegisterModel.total_vars;
    for (u8 i = 0; i < kSpirvRegisterModel.bank_count; ++i) {
        const auto& b = kSpirvRegisterModel.banks[i];
        out_model->banks[i].id = b.id;
        out_model->banks[i].is_uniform = b.is_uniform ? 1u : 0u;
        out_model->banks[i].count = b.count;
        out_model->banks[i].base_var = b.base_var;
        out_model->banks[i].value_type = uint8_t(b.value_type);
        out_model->banks[i].name_prefix = b.name_prefix;
    }
    return 1;
}

int SpirvDescribeStageAbi(const void* code_bytes, uint64_t code_size, uint32_t stage_hint,
                          BineShaderStageDesc* out_desc) {
    if (code_bytes == nullptr || code_size < 20u || (code_size % 4u) != 0u || out_desc == nullptr) {
        return 0;
    }
    bine_shader_stage_desc_init(out_desc);
    SpirvFrontend fe;
    const auto fallback = stage_hint <= uint32_t(Core::ShaderStage::TessEval)
                              ? static_cast<Core::ShaderStage>(stage_hint)
                              : Core::ShaderStage::Vertex;
    const Core::FrontendOutput lifted = fe.TranslateToCore(
        {static_cast<const u8*>(code_bytes), size_t(code_size)}, fallback);
    if (!lifted.ok) {
        return 0;
    }
    out_desc->stage = uint8_t(lifted.stage_interface.stage);
    out_desc->wave_size = lifted.stage_interface.subgroup_size;
    out_desc->workgroup_size[0] = lifted.stage_interface.local_size[0];
    out_desc->workgroup_size[1] = lifted.stage_interface.local_size[1];
    out_desc->workgroup_size[2] = lifted.stage_interface.local_size[2];
    return 1;
}

uint32_t ToAbiResKind(Core::ResourceKind kind, uint32_t usage) noexcept {
    switch (kind) {
    case Core::ResourceKind::Buffer:
        return BINE_SHADER_RESOURCE_STORAGE_BUF;
    case Core::ResourceKind::Constant:
        return BINE_SHADER_RESOURCE_CONSTANT_BUF;
    case Core::ResourceKind::Image:
        return (usage & (Core::UsageStore | Core::UsageAtomic)) != 0u
                   ? BINE_SHADER_RESOURCE_STORAGE_IMAGE
                   : BINE_SHADER_RESOURCE_SAMPLED_IMAGE;
    case Core::ResourceKind::Sampler:
        return BINE_SHADER_RESOURCE_SAMPLER;
    case Core::ResourceKind::Shared:
        return BINE_SHADER_RESOURCE_SHARED;
    case Core::ResourceKind::Gds:
        return BINE_SHADER_RESOURCE_GDS;
    }
    return BINE_SHADER_RESOURCE_STORAGE_BUF;
}

int SpirvTranslateToIrAbi(const void* code_bytes, uint64_t code_size, uint32_t stage_hint,
                          void* core_ir_builder, BineShaderResourceDesc* out_resources,
                          uint32_t max_resources, uint32_t* out_resource_count) {
    auto* ctx = static_cast<BineShaderFrontendBuildContext*>(core_ir_builder);
    if (ctx == nullptr || ctx->api == nullptr || ctx->cfg == nullptr || ctx->ir == nullptr ||
        code_bytes == nullptr || code_size < 20u || (code_size % 4u) != 0u) {
        return 0;
    }
    SpirvFrontend fe;
    const auto fallback = stage_hint <= uint32_t(Core::ShaderStage::TessEval)
                              ? static_cast<Core::ShaderStage>(stage_hint)
                              : Core::ShaderStage::Vertex;
    const Core::FrontendOutput lifted = fe.TranslateToCore(
        {static_cast<const u8*>(code_bytes), size_t(code_size)}, fallback);
    if (!lifted.ok) {
        return 0;
    }

    // Populate single-block linearized CFG + IR across C99 builder handles for ABI consumers.
    BineCfgFlowInst flow{};
    flow.length = 4u;
    flow.kind = BINE_CFG_FLOW_END_PROGRAM;
    flow.branch_cond = BINE_CFG_BRANCH_END;
    char err[128]{};
    if (ctx->api->cfg_build(ctx->cfg, &flow, 1u, err, sizeof(err), nullptr) == 0 ||
        ctx->api->cfg_compute_dominators(ctx->cfg, err, sizeof(err)) == 0 ||
        ctx->api->cfg_find_loops(ctx->cfg, err, sizeof(err)) == 0 ||
        ctx->api->cfg_structure(ctx->cfg, err, sizeof(err)) == 0) {
        return 0;
    }
    uint32_t blocks[1]{};
    if (ctx->api->ir_prepare_blocks(ctx->ir, ctx->cfg, blocks, 1u, err, sizeof(err)) == 0) {
        return 0;
    }

    std::vector<uint32_t> val_map(lifted.ir.values.size(), BINE_SHADER_NO_VALUE);
    for (u32 vid = 0; vid < lifted.ir.values.size(); ++vid) {
        const auto& v = lifted.ir.values[vid];
        if (v.kind == Ir::ValueKind::Entry) {
            val_map[vid] = ctx->api->ir_add_value(ctx->ir, uint32_t(v.type), v.uniform ? 1u : 0u,
                                                  BINE_IR_VALUE_ENTRY, v.var, v.entry_bits);
        }
    }
    for (const Ir::Block& b : lifted.ir.blocks) {
        for (const Ir::Inst& inst : b.insts) {
            if (inst.op == Ir::Op::Demote) {
                continue;
            }
            std::vector<uint32_t> mapped_args;
            for (const u32 a : lifted.ir.Args(inst)) {
                mapped_args.push_back(a < val_map.size() && val_map[a] != BINE_SHADER_NO_VALUE
                                          ? val_map[a]
                                          : ctx->api->ir_undef(ctx->ir, BINE_SHADER_TYPE_F32, 0u));
            }
            uint32_t imm = inst.imm;
            if (Ir::IsMemoryOp(inst.op) && inst.imm < lifted.ir.mem.size()) {
                const Ir::MemInfo& sm = lifted.ir.mem[inst.imm];
                BineShaderMemInfo dm{};
                dm.kind = uint8_t(sm.kind);
                dm.space = uint8_t(sm.space);
                dm.access = sm.access;
                dm.word = sm.word;
                dm.words = sm.words;
                dm.data_words = sm.data_words;
                dm.size = sm.size;
                dm.address_arg = sm.address_arg;
                dm.address_words = sm.address_words;
                dm.exec_arg = sm.exec_arg;
                dm.index_arg = sm.index_arg;
                dm.offset_arg = sm.offset_arg;
                dm.soffset_arg = sm.soffset_arg;
                dm.resource_arg = sm.resource_arg;
                dm.sampler_arg = sm.sampler_arg;
                dm.data_arg = sm.data_arg;
                dm.exp_en = sm.exp_en;
                dm.exp_target = sm.exp_target;
                dm.dmask = sm.dmask;
                dm.flags = sm.flags;
                dm.offset = sm.offset;
                dm.image_mods = sm.image_mods;
                const u32 rslot = inst.imm < lifted.node_slots.size()
                                      ? lifted.node_slots[inst.imm]
                                      : Core::NoResourceSlot;
                const u32 sslot = inst.imm < lifted.node_sampler_slots.size()
                                      ? lifted.node_sampler_slots[inst.imm]
                                      : Core::NoResourceSlot;
                dm.resource_slot_plus1 = rslot != Core::NoResourceSlot ? (rslot + 1u) : 0u;
                dm.sampler_slot_plus1 = sslot != Core::NoResourceSlot ? (sslot + 1u) : 0u;
                dm.group = BINE_SHADER_NO_BLOCK;
                imm = ctx->api->ir_add_mem(ctx->ir, &dm, "spirv_fe_mem");
            }
            if (inst.result != Ir::NoValue) {
                val_map[inst.result] = ctx->api->ir_add_inst(
                    ctx->ir, 0u, uint16_t(inst.op), uint8_t(inst.type), inst.uniform ? 1u : 0u,
                    mapped_args.data(), uint32_t(mapped_args.size()), imm, inst.flags, inst.pc);
            } else {
                ctx->api->ir_add_void(ctx->ir, 0u, uint16_t(inst.op), mapped_args.data(),
                                      uint32_t(mapped_args.size()), imm, inst.flags, inst.pc);
            }
        }
    }

    if (out_resource_count != nullptr) {
        const uint32_t n = std::min<uint32_t>(uint32_t(lifted.resources.size()), max_resources);
        for (uint32_t i = 0; i < n && out_resources != nullptr; ++i) {
            const auto& r = lifted.resources[i];
            bine_shader_resource_desc_init(&out_resources[i]);
            out_resources[i].slot = r.slot;
            out_resources[i].kind = ToAbiResKind(r.kind, r.usage_mask);
            out_resources[i].usage_mask = r.usage_mask;
            out_resources[i].image_dim =
                uint32_t(r.dim) | (r.arrayed ? BINE_SHADER_RES_ARRAYED_BIT : 0u);
            bine_shader_resource_desc_set_binding(&out_resources[i], r.descriptor_set, r.binding);
        }
        *out_resource_count = n;
    }
    return 1;
}

const BineShaderFrontendVtable* GetSpirvVtableSingleton() noexcept {
    static const BineShaderFrontendVtable vt = [] {
        BineShaderFrontendVtable v{};
        bine_shader_frontend_vtable_init(&v);
        v.frontend_name = "spirv-pc";
        v.get_register_model = &SpirvGetRegisterModelAbi;
        v.describe_stage = &SpirvDescribeStageAbi;
        v.translate_to_ir = &SpirvTranslateToIrAbi;
        return v;
    }();
    return &vt;
}

} // namespace

const Ir::RegisterModel& GetSpirvRegisterModel() noexcept {
    return kSpirvRegisterModel;
}

Core::FrontendOutput SpirvFrontend::TranslateToCore(std::span<const u8> guest_bytes,
                                                    Core::ShaderStage stage_hint) const {
    if (guest_bytes.size() < 20 || (guest_bytes.size() % 4) != 0) {
        Core::FrontendOutput err{};
        err.reason = "invalid_spirv_size";
        err.detail = "SPIR-V byte buffer must be >= 20 bytes and a multiple of 4";
        return err;
    }
    const std::span<const u32> words{reinterpret_cast<const u32*>(guest_bytes.data()),
                                     guest_bytes.size() / 4u};
    ModuleLifter lifter{words, stage_hint};
    return lifter.Lift();
}

SpirvSemanticReport AnalyzeSpirvSemantics(std::span<const u32> words) {
    SpirvSemanticReport report{};
    if (words.size() < 5) {
        report.reason = "invalid_spirv_size";
        return report;
    }
    SpirvFrontend fe;
    const std::span<const u8> bytes{reinterpret_cast<const u8*>(words.data()),
                                    words.size() * sizeof(u32)};
    Core::FrontendOutput lifted = fe.TranslateToCore(bytes, Core::ShaderStage::Vertex);
    if (!lifted.ok) {
        report.reason = std::move(lifted.reason);
        report.detail = std::move(lifted.detail);
        return report;
    }
    report.ok = true;
    report.stage = lifted.stage_interface.stage;
    report.motion_plan = Plan::AnalyzeMotionPlan(
        lifted.ir, lifted.resources, lifted.node_slots,
        lifted.stage_interface.export_pos0_target, &lifted.stage_interface);
    report.upscale_hints = Plan::AnalyzeUpscale(
        lifted.ir, lifted.resources, lifted.node_slots, lifted.node_sampler_slots,
        lifted.stage_interface);
    report.requires_wave64 = lifted.hints.requires_wave64;
    report.resources = std::move(lifted.resources);
    report.stage_interface = std::move(lifted.stage_interface);
    return report;
}

} // namespace GcnV2::Frontends::Spirv

extern "C" const BineShaderFrontendVtable* BineSpirvFrontendGetVtable(void) {
    return GcnV2::Frontends::Spirv::GetSpirvVtableSingleton();
}
