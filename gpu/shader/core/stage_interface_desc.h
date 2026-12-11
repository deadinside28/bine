// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Platform-neutral shader stage interface descriptor.
// Frontends translate platform-specific register state into StageInterfaceDesc.
#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "common/types.h"
#include "shader/core/resource_binding_desc.h"

namespace GcnV2::Core {

enum class ShaderStage : u8 {
    Vertex,
    Fragment,
    Compute,
    Geometry,
    TessControl,
    TessEval,
};

[[nodiscard]] constexpr const char* ShaderStageName(ShaderStage stage) noexcept {
    switch (stage) {
    case ShaderStage::Vertex:
        return "vs";
    case ShaderStage::Fragment:
        return "ps";
    case ShaderStage::Compute:
        return "cs";
    case ShaderStage::Geometry:
        return "gs";
    case ShaderStage::TessControl:
        return "hs";
    case ShaderStage::TessEval:
        return "ds";
    }
    return "?";
}

enum class InterpMode : u8 {
    Smooth,
    NoPerspective,
    Flat,
    PerVertex,
};

enum class InterpLocation : u8 {
    Center = 0,
    None = 0,
    Centroid = 1,
    Sample = 2,
};

enum class NumericClass : u8 {
    Float,
    Sint,
    Uint,
};

enum class SystemValueKind : u8 {
    None = 0,
    Position,
    FragCoord,
    FrontFacing,
    InvocationId,
    VertexId,
    InstanceId,
    PrimitiveId,
    TessCoord,
    PointSize,
    Layer,
    ViewportIndex,
    ClipDistance,
    CullDistance,
    SampleId,
    SampleMask,
    LocalInvocationId,
    WorkgroupId,
    LocalInvocationIndex,
    SubgroupLane,
    BaseVertex,
    BaseInstance,
    Ancillary,
};

struct StageInputAttr {
    u32 location = 0;
    u32 component_mask = 0xFu;
    InterpMode interp_mode = InterpMode::Smooth;
    InterpLocation interp_loc = InterpLocation::Center;
    NumericClass numeric_class = NumericClass::Float;
    NumberConversion num_conversion = NumberConversion::None;
    std::array<ComponentSwizzle, 4> swizzle{
        ComponentSwizzle::Red,
        ComponentSwizzle::Green,
        ComponentSwizzle::Blue,
        ComponentSwizzle::Alpha,
    };
    u32 entry_var = 0xFFFFFFFFu; ///< IR variable index initialized by this input
    std::array<u32, 4> component_entry_vars{
        0xFFFFFFFFu,
        0xFFFFFFFFu,
        0xFFFFFFFFu,
        0xFFFFFFFFu,
    }; ///< Per-component IR variable indices (when attributes map to vector components)
    u8 default_value_kind = 0;
    bool is_default = false;
    bool is_flat = false;
    bool is_passthrough = false;
    bool force_hw_interp = false;

    bool operator==(const StageInputAttr&) const noexcept = default;
};

struct StageOutputAttr {
    u32 location = 0;
    u32 component_mask = 0xFu;
    NumericClass numeric_class = NumericClass::Float;
    SystemValueKind system_value = SystemValueKind::None;
    u8 system_index = 0;

    bool operator==(const StageOutputAttr&) const noexcept = default;
};

struct SystemValueBinding {
    SystemValueKind kind = SystemValueKind::None;
    u32 entry_var = 0xFFFFFFFFu; ///< IR variable index receiving this system value
    u8 component = 0;
    bool enabled = true;

    bool operator==(const SystemValueBinding&) const noexcept = default;
};

inline constexpr u32 MaxDistanceOutputs = 8;
inline constexpr u32 EmulatedClipDistanceCount = 4;

enum class ColorExportFormat : u32 {
    Zero = 0,
    R32 = 1,
    GR32 = 2,
    AR32 = 3,
    AbgrFp16 = 4,
    AbgrUnorm16 = 5,
    AbgrSnorm16 = 6,
    AbgrUint16 = 7,
    AbgrSint16 = 8,
    Abgr32 = 9,
};

enum class ExportOutputKind : u8 {
    None,
    PointSize,
    Layer,
    ViewportIndex,
    ClipDistance,
    CullDistance,
};

struct ExportSlotDesc {
    ExportOutputKind output = ExportOutputKind::None;
    u8 index = 0;

    bool operator==(const ExportSlotDesc&) const noexcept = default;
};

enum class TessPrimitive : u8 {
    Isoline,
    Triangle,
    Quad,
};

enum class TessSpacing : u8 {
    Equal,
    FractionalOdd,
    FractionalEven,
};

enum class TessWinding : u8 {
    Ccw,
    Cw,
};

enum class GeomInputPrim : u8 {
    Points,
    Lines,
    LinesAdjacency,
    Triangles,
    TrianglesAdjacency,
};

enum class GeomOutputPrim : u8 {
    Points,
    LineStrip,
    TriangleStrip,
};

enum class BarycentricExt : u8 {
    None,
    Amd,
    Khr,
};

struct FloatControlsDesc {
    bool denorm_flush32 = false;
    bool denorm_flush16 = false;
    bool denorm_flush64 = false;
    bool denorm_preserve16 = false;
    bool denorm_preserve64 = false;
    bool round_to_zero32 = false;
    bool round_to_zero16 = false;
    bool round_to_zero64 = false;
    bool signed_zero_inf_nan16 = false;
    bool signed_zero_inf_nan32 = false;
    bool signed_zero_inf_nan64 = false;

    bool operator==(const FloatControlsDesc&) const noexcept = default;
};

struct BindlessLayoutDesc {
    bool enabled = false;
    bool all_kinds = false;
    u32 set = 1;
    u32 sampler_binding = 1;
    u32 sampler_capacity = 1024;
    u32 push_offset = 128;
    u32 sampler_push_offset = 224;
    u32 max_stage_images = 24;
    u32 max_stage_samplers = 8;
    u32 image_count = 0;
    u32 sampler_count = 0;
    std::array<u32, 17> image_bindings{};
    std::array<u32, 17> image_capacities{};
};

struct TableLayoutDesc {
    bool enabled = false;
    bool draw_id = false;
    u32 set = 2;
    u32 binding = 0;
    u32 row_location = 29;
    u32 row_dwords = 0;
    u32 push_dwords = 32;
    u32 entry_dwords = 4;
    u32 stage_base_entry = 0;
    u32 flat_entry_index = 0;
    u32 stage_buffer_cap = 16;
    u32 total_buffers = 32;
};

/// Complete platform-neutral stage interface passed into a shader backend.
struct StageInterfaceDesc {
    ShaderStage stage = ShaderStage::Fragment;
    u32 subgroup_size = 64;
    std::vector<StageInputAttr> inputs;
    std::vector<StageOutputAttr> outputs;
    std::vector<SystemValueBinding> system_inputs;

    std::array<u32, 3> local_size{1, 1, 1};
    u32 shared_memory_bytes = 0;

    // Tessellation parameters
    TessPrimitive tess_primitive = TessPrimitive::Triangle;
    TessSpacing tess_spacing = TessSpacing::Equal;
    TessWinding tess_winding = TessWinding::Ccw;
    u32 tess_input_control_points = 3;
    u32 tess_output_control_points = 3;
    u32 tess_patch_size = 3;
    u32 tess_input_attributes = 0;
    u32 tess_output_attributes = 0;

    // Geometry parameters
    GeomInputPrim geom_in_primitive = GeomInputPrim::Triangles;
    GeomOutputPrim geom_out_primitive = GeomOutputPrim::TriangleStrip;
    u32 geom_output_vertices = 3;
    u32 geom_invocations = 1;

    // Export / upscale mapping (frontends supply concrete export slot ranges)
    u32 export_null_target = 9;
    u32 export_pos0_target = 12;
    u32 export_first_param_target = 32;
    u32 num_color_exports = 8;
    std::array<std::array<ExportSlotDesc, 4>, 3> position_exports{};
    bool has_position_export_map = false;
    u32 color_export_spec_count = 0;
    u32 color_swizzle_spec_base = 0;
    u32 color_format_spec_base = 32;
    u32 color_conv_spec_base = 40;
    u32 color_self_scale_spec_base = 48;

    // Descriptor / push / ABI parameters
    u32 stage_binding_slot = 0;
    u32 resource_binding_base = 0;
    u32 constant_table_binding_base = 16384;
    u32 buffer_offset_base = 0;
    bool buffer_offset_descending = false;
    u32 user_data_binding = 65535;
    u32 user_data_mask = 0;
    u32 user_data_reg_count = 16;
    bool user_data_vertex = false;
    bool buffer_offsets = true;
    u32 mod_push_offset = 128;
    u32 mod_param_vectors = 4;
    u32 native_width = 1920;
    u32 native_height = 1080;
    u32 swizzle_nodes = 0;
    u32 tess_constants_slot = NoResourceSlot;

    BindlessLayoutDesc bindless{};
    TableLayoutDesc table{};
    FloatControlsDesc float_controls{};

    // Vertex/Fragment interface options
    BarycentricExt barycentrics = BarycentricExt::None;
    bool manual_interpolation = false;
    bool clip_distance_emulation = false;
    bool dual_source_blending = false;
    bool front_face_all_bits = false;
    bool depth_negative_one_to_one = false;
    bool clip_disabled = false;
    bool subtract_base_vertex = false;
    bool subtract_base_instance = false;
    u32 base_vertex_entry_var = 0xFFFFFFFFu;
    u32 base_instance_entry_var = 0xFFFFFFFFu;
    u32 max_viewport_width = 0;
    u32 max_viewport_height = 0;
    u8 user_clip_plane_mask = 0;
    std::array<std::array<u32, 4>, 6> user_clip_planes{};
    bool dynamic_user_clip_planes = false;
    u32 num_samples = 1;

    /// Multi-API GPU buffer addressing mode:
    /// - FlatBda64: Vulkan `PhysicalStorageBuffer` or Metal `device T*` (with residency registration).
    /// - DescriptorHeapIndexed: D3D12 SM 6.6 `ResourceDescriptorHeap[heap_index]` + `byte_offset`,
    ///   avoiding raw 64-bit pointer dereferences unsupported by HLSL/DXIL.
    enum class GpuAddressMode : u8 {
        FlatBda64 = 0,
        DescriptorHeapIndexed = 1,
    };

    struct GpuBufferRef {
        GpuAddressMode mode = GpuAddressMode::FlatBda64;
        bool requires_residency = false; ///< Metal `MTLResidencySet` / `useResource` hint
        u32 heap_index = 0xFFFFFFFFu;
        u32 byte_offset = 0;
        u64 flat_address = 0;

        [[nodiscard]] constexpr bool Valid() const noexcept {
            return mode == GpuAddressMode::FlatBda64 ? flat_address != 0
                                                     : heap_index != 0xFFFFFFFFu;
        }
    };

    // Motion & jitter hooks
    bool motion_vectors = false;
    u64 motion_params_address = 0;
    u64 motion_positions_address = 0;
    GpuBufferRef motion_params_ref{};
    GpuBufferRef motion_positions_ref{};
    GpuBufferRef scene_jitter_ref{};
    u32 motion_current_location = 30;
    u32 motion_previous_location = 31;
    u32 motion_output_location = 0;
    u32 motion_flag_store = 1u << 0;
    u32 motion_flag_load = 1u << 1;
    u32 motion_flag_instance_table = 1u << 2;
    u32 motion_table_offset = 0;
    bool scene_jitter = false;
    bool dynamic_scene_jitter = false;
    u64 scene_jitter_address = 0;
    bool ui_edge_stretch = false;

    // Debug / module identification
    u64 program_hash = 0;
    std::string program_label_prefix = "SHADER";
    std::string stage_tag;

    /// Optional opaque pointer for frontend-owned stage extensions used by
    /// ISpirvCustomMemoryEmitter.
    const void* opaque_frontend_stage_data = nullptr;
};

} // namespace GcnV2::Core
