// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "shader/core/shader_c_abi.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <sirit/sirit.h>
#include <spirv/unified1/spirv.hpp>

#include "shader/v2/cfg/dominators.h"
#include "shader/v2/cfg/exec.h"
#include "shader/v2/cfg/exec_lift.h"
#include "shader/v2/cfg/loops.h"
#include "shader/v2/cfg/structure.h"
#include "shader/v2/host.h"
#include "shader/v2/ir/dominance.h"
#include "shader/v2/ir/dump.h"
#include "shader/v2/ir/integer_interpolation.h"
#include "shader/v2/host.h"
#include "shader/v2/ir/local_predicate.h"
#include "shader/v2/ir/opt.h"
#include "shader/v2/ir/phi.h"
#include "shader/v2/ir/rename.h"
#include "shader/v2/ir/uses.h"
#include "shader/v2/plan/motion_plan.h"
#include "shader/v2/plan/upscale_hints.h"
#include "shader/v2/plan/wave_plan.h"
#include "shader/v2/spirv/spirv_aux.h"
#include "shader/v2/spirv/spirv_backend.h"
#include "shader/v2/spirv/spirv_builder.h"

struct BineShaderCfgOpaque {
    GcnV2::Cfg::Program cfg;
    GcnV2::Cfg::Dominators dominators;
    GcnV2::Cfg::LoopInfo loops;
    GcnV2::Cfg::Tree tree;
    GcnV2::Cfg::ExecLiftInfo exec_lifts;
};

struct BineShaderIrOpaque {
    GcnV2::Ir::Program owned{};
    GcnV2::Ir::Program* ptr = nullptr;
    bool owns = true;
    std::vector<GcnV2::Ir::RegisterModel> owned_models;
    std::vector<uint32_t> mem_resource_slots;
    std::vector<uint32_t> mem_sampler_slots;
};

struct BineShaderIrUsesOpaque {
    GcnV2::Ir::UseIndex index;
};

namespace {

using namespace GcnV2;

static_assert(size_t(BINE_IR_OP_COUNT) == size_t(Ir::Op::Count),
              "BineShaderIrOp must match GcnV2::Ir::Op count");

static_assert(uint32_t(BINE_SHADER_USAGE_READ) == uint32_t(Core::UsageRead) &&
                  uint32_t(BINE_SHADER_USAGE_WRITE) == uint32_t(Core::UsageWrite) &&
                  uint32_t(BINE_SHADER_USAGE_ATOMIC) == uint32_t(Core::UsageAtomic) &&
                  uint32_t(BINE_SHADER_USAGE_SAMPLE) == uint32_t(Core::UsageSample) &&
                  uint32_t(BINE_SHADER_USAGE_GATHER) == uint32_t(Core::UsageGather) &&
                  uint32_t(BINE_SHADER_USAGE_LOAD) == uint32_t(Core::UsageLoad) &&
                  uint32_t(BINE_SHADER_USAGE_STORE) == uint32_t(Core::UsageStore) &&
                  uint32_t(BINE_SHADER_USAGE_QUERY) == uint32_t(Core::UsageQuery) &&
                  uint32_t(BINE_SHADER_USAGE_COMPARE) == uint32_t(Core::UsageCompare) &&
                  uint32_t(BINE_SHADER_USAGE_FORMATTED) == uint32_t(Core::UsageFormatted) &&
                  uint32_t(BINE_SHADER_USAGE_TYPED) == uint32_t(Core::UsageTyped) &&
                  uint32_t(BINE_SHADER_USAGE_R128) == uint32_t(Core::UsageR128) &&
                  uint32_t(BINE_SHADER_USAGE_ARRAY) == uint32_t(Core::UsageArray) &&
                  uint32_t(BINE_SHADER_USAGE_GATHER_LEVEL_ZERO) ==
                      uint32_t(Core::UsageGatherLevelZero),
              "BineShaderResourceUsage must match GcnV2::Core::ResourceUsage");

static_assert(uint32_t(BINE_SHADER_IMAGE_DIM_1D) == uint32_t(Core::ImageDim::Dim1D) &&
                  uint32_t(BINE_SHADER_IMAGE_DIM_2D) == uint32_t(Core::ImageDim::Dim2D) &&
                  uint32_t(BINE_SHADER_IMAGE_DIM_3D) == uint32_t(Core::ImageDim::Dim3D),
              "BineShaderImageDim must match GcnV2::Core::ImageDim");

static_assert(uint32_t(BINE_SHADER_SAMPLE_CLASS_FLOAT) == uint32_t(Core::SampleClass::Float) &&
                  uint32_t(BINE_SHADER_SAMPLE_CLASS_UINT) == uint32_t(Core::SampleClass::UInt) &&
                  uint32_t(BINE_SHADER_SAMPLE_CLASS_SINT) == uint32_t(Core::SampleClass::SInt),
              "BineShaderSampleClass must match GcnV2::Core::SampleClass");

static_assert(uint32_t(BINE_SHADER_SWIZZLE_ZERO) == uint32_t(Core::ComponentSwizzle::Zero) &&
                  uint32_t(BINE_SHADER_SWIZZLE_ONE) == uint32_t(Core::ComponentSwizzle::One) &&
                  uint32_t(BINE_SHADER_SWIZZLE_RED) == uint32_t(Core::ComponentSwizzle::Red) &&
                  uint32_t(BINE_SHADER_SWIZZLE_GREEN) == uint32_t(Core::ComponentSwizzle::Green) &&
                  uint32_t(BINE_SHADER_SWIZZLE_BLUE) == uint32_t(Core::ComponentSwizzle::Blue) &&
                  uint32_t(BINE_SHADER_SWIZZLE_ALPHA) == uint32_t(Core::ComponentSwizzle::Alpha),
              "BineShaderComponentSwizzle must match GcnV2::Core::ComponentSwizzle");

static_assert(
    uint32_t(BINE_SHADER_SYSVAL_NONE) == uint32_t(Core::SystemValueKind::None) &&
        uint32_t(BINE_SHADER_SYSVAL_POSITION) == uint32_t(Core::SystemValueKind::Position) &&
        uint32_t(BINE_SHADER_SYSVAL_FRAG_COORD) == uint32_t(Core::SystemValueKind::FragCoord) &&
        uint32_t(BINE_SHADER_SYSVAL_FRONT_FACING) == uint32_t(Core::SystemValueKind::FrontFacing) &&
        uint32_t(BINE_SHADER_SYSVAL_INVOCATION_ID) ==
            uint32_t(Core::SystemValueKind::InvocationId) &&
        uint32_t(BINE_SHADER_SYSVAL_VERTEX_ID) == uint32_t(Core::SystemValueKind::VertexId) &&
        uint32_t(BINE_SHADER_SYSVAL_INSTANCE_ID) == uint32_t(Core::SystemValueKind::InstanceId) &&
        uint32_t(BINE_SHADER_SYSVAL_PRIMITIVE_ID) == uint32_t(Core::SystemValueKind::PrimitiveId) &&
        uint32_t(BINE_SHADER_SYSVAL_TESS_COORD) == uint32_t(Core::SystemValueKind::TessCoord) &&
        uint32_t(BINE_SHADER_SYSVAL_POINT_SIZE) == uint32_t(Core::SystemValueKind::PointSize) &&
        uint32_t(BINE_SHADER_SYSVAL_LAYER) == uint32_t(Core::SystemValueKind::Layer) &&
        uint32_t(BINE_SHADER_SYSVAL_VIEWPORT_INDEX) ==
            uint32_t(Core::SystemValueKind::ViewportIndex) &&
        uint32_t(BINE_SHADER_SYSVAL_CLIP_DISTANCE) ==
            uint32_t(Core::SystemValueKind::ClipDistance) &&
        uint32_t(BINE_SHADER_SYSVAL_CULL_DISTANCE) ==
            uint32_t(Core::SystemValueKind::CullDistance) &&
        uint32_t(BINE_SHADER_SYSVAL_SAMPLE_ID) == uint32_t(Core::SystemValueKind::SampleId) &&
        uint32_t(BINE_SHADER_SYSVAL_SAMPLE_MASK) == uint32_t(Core::SystemValueKind::SampleMask) &&
        uint32_t(BINE_SHADER_SYSVAL_LOCAL_INVOCATION_ID) ==
            uint32_t(Core::SystemValueKind::LocalInvocationId) &&
        uint32_t(BINE_SHADER_SYSVAL_WORKGROUP_ID) == uint32_t(Core::SystemValueKind::WorkgroupId) &&
        uint32_t(BINE_SHADER_SYSVAL_LOCAL_INVOCATION_INDEX) ==
            uint32_t(Core::SystemValueKind::LocalInvocationIndex) &&
        uint32_t(BINE_SHADER_SYSVAL_SUBGROUP_LANE) ==
            uint32_t(Core::SystemValueKind::SubgroupLane) &&
        uint32_t(BINE_SHADER_SYSVAL_BASE_VERTEX) == uint32_t(Core::SystemValueKind::BaseVertex) &&
        uint32_t(BINE_SHADER_SYSVAL_BASE_INSTANCE) ==
            uint32_t(Core::SystemValueKind::BaseInstance) &&
        uint32_t(BINE_SHADER_SYSVAL_ANCILLARY) == uint32_t(Core::SystemValueKind::Ancillary),
    "BineShaderSystemValueKind must match GcnV2::Core::SystemValueKind");

static_assert(
    uint32_t(BINE_SHADER_NUMERIC_FORMAT_UNKNOWN) == uint32_t(Core::NumericFormat::Unknown) &&
        uint32_t(BINE_SHADER_NUMERIC_FORMAT_UNORM) == uint32_t(Core::NumericFormat::Unorm) &&
        uint32_t(BINE_SHADER_NUMERIC_FORMAT_SNORM) == uint32_t(Core::NumericFormat::Snorm) &&
        uint32_t(BINE_SHADER_NUMERIC_FORMAT_USCALED) == uint32_t(Core::NumericFormat::Uscaled) &&
        uint32_t(BINE_SHADER_NUMERIC_FORMAT_SSCALED) == uint32_t(Core::NumericFormat::Sscaled) &&
        uint32_t(BINE_SHADER_NUMERIC_FORMAT_UINT) == uint32_t(Core::NumericFormat::Uint) &&
        uint32_t(BINE_SHADER_NUMERIC_FORMAT_SINT) == uint32_t(Core::NumericFormat::Sint) &&
        uint32_t(BINE_SHADER_NUMERIC_FORMAT_SRGB) == uint32_t(Core::NumericFormat::Srgb) &&
        uint32_t(BINE_SHADER_NUMERIC_FORMAT_FLOAT) == uint32_t(Core::NumericFormat::Float) &&
        uint32_t(BINE_SHADER_NUMERIC_FORMAT_SNORM_NZ) == uint32_t(Core::NumericFormat::SnormNz),
    "BineShaderNumericFormat must match GcnV2::Core::NumericFormat");

static_assert(
    uint32_t(BINE_SHADER_NUM_CONV_NONE) == uint32_t(Core::NumberConversion::None) &&
        uint32_t(BINE_SHADER_NUM_CONV_UINT_TO_USCALED) ==
            uint32_t(Core::NumberConversion::UintToUscaled) &&
        uint32_t(BINE_SHADER_NUM_CONV_SINT_TO_SSCALED) ==
            uint32_t(Core::NumberConversion::SintToSscaled) &&
        uint32_t(BINE_SHADER_NUM_CONV_UNORM_TO_UBNORM) ==
            uint32_t(Core::NumberConversion::UnormToUbnorm) &&
        uint32_t(BINE_SHADER_NUM_CONV_SINT8_TO_SNORM_NZ) ==
            uint32_t(Core::NumberConversion::Sint8ToSnormNz) &&
        uint32_t(BINE_SHADER_NUM_CONV_SINT16_TO_SNORM_NZ) ==
            uint32_t(Core::NumberConversion::Sint16ToSnormNz) &&
        uint32_t(BINE_SHADER_NUM_CONV_UINT32_TO_UNORM) ==
            uint32_t(Core::NumberConversion::Uint32ToUnorm) &&
        uint32_t(BINE_SHADER_NUM_CONV_SRGB_TO_NORM) ==
            uint32_t(Core::NumberConversion::SrgbToNorm),
    "BineShaderNumberConversion must match GcnV2::Core::NumberConversion");

static_assert(
    uint32_t(BINE_SHADER_IMAGE_FMT_UNKNOWN) == uint32_t(Core::ImageFormatClass::Unknown) &&
        uint32_t(BINE_SHADER_IMAGE_FMT_R32_UINT) == uint32_t(Core::ImageFormatClass::R32Uint) &&
        uint32_t(BINE_SHADER_IMAGE_FMT_R32_SINT) == uint32_t(Core::ImageFormatClass::R32Sint) &&
        uint32_t(BINE_SHADER_IMAGE_FMT_R32_FLOAT) == uint32_t(Core::ImageFormatClass::R32Float),
    "BineShaderImageFormatClass must match GcnV2::Core::ImageFormatClass");

static_assert(
    uint32_t(BINE_SHADER_BINDLESS_PLAIN_2D) == uint32_t(Core::BindlessImageClass::Plain2D) &&
        uint32_t(BINE_SHADER_BINDLESS_ARRAY_2D) == uint32_t(Core::BindlessImageClass::Array2D) &&
        uint32_t(BINE_SHADER_BINDLESS_DEPTH_2D) == uint32_t(Core::BindlessImageClass::Depth2D) &&
        uint32_t(BINE_SHADER_BINDLESS_DEPTH_2D_ARRAY) ==
            uint32_t(Core::BindlessImageClass::Depth2DArray) &&
        uint32_t(BINE_SHADER_BINDLESS_UINT_2D) == uint32_t(Core::BindlessImageClass::UInt2D) &&
        uint32_t(BINE_SHADER_BINDLESS_UINT_2D_ARRAY) ==
            uint32_t(Core::BindlessImageClass::UInt2DArray) &&
        uint32_t(BINE_SHADER_BINDLESS_SINT_2D) == uint32_t(Core::BindlessImageClass::SInt2D) &&
        uint32_t(BINE_SHADER_BINDLESS_SINT_2D_ARRAY) ==
            uint32_t(Core::BindlessImageClass::SInt2DArray) &&
        uint32_t(BINE_SHADER_BINDLESS_FLOAT_1D) == uint32_t(Core::BindlessImageClass::Float1D) &&
        uint32_t(BINE_SHADER_BINDLESS_FLOAT_1D_ARRAY) ==
            uint32_t(Core::BindlessImageClass::Float1DArray) &&
        uint32_t(BINE_SHADER_BINDLESS_UINT_1D) == uint32_t(Core::BindlessImageClass::UInt1D) &&
        uint32_t(BINE_SHADER_BINDLESS_UINT_1D_ARRAY) ==
            uint32_t(Core::BindlessImageClass::UInt1DArray) &&
        uint32_t(BINE_SHADER_BINDLESS_SINT_1D) == uint32_t(Core::BindlessImageClass::SInt1D) &&
        uint32_t(BINE_SHADER_BINDLESS_SINT_1D_ARRAY) ==
            uint32_t(Core::BindlessImageClass::SInt1DArray) &&
        uint32_t(BINE_SHADER_BINDLESS_FLOAT_3D) == uint32_t(Core::BindlessImageClass::Float3D) &&
        uint32_t(BINE_SHADER_BINDLESS_UINT_3D) == uint32_t(Core::BindlessImageClass::UInt3D) &&
        uint32_t(BINE_SHADER_BINDLESS_SINT_3D) == uint32_t(Core::BindlessImageClass::SInt3D) &&
        uint32_t(BINE_SHADER_BINDLESS_COUNT) == uint32_t(Core::BindlessImageClass::Count),
    "BineShaderBindlessImageClass must match GcnV2::Core::BindlessImageClass");

static_assert(
    uint32_t(BINE_SHADER_INTERP_SMOOTH) == uint32_t(Core::InterpMode::Smooth) &&
        uint32_t(BINE_SHADER_INTERP_NO_PERSPECTIVE) == uint32_t(Core::InterpMode::NoPerspective) &&
        uint32_t(BINE_SHADER_INTERP_FLAT) == uint32_t(Core::InterpMode::Flat) &&
        uint32_t(BINE_SHADER_INTERP_PER_VERTEX) == uint32_t(Core::InterpMode::PerVertex),
    "BineShaderInterpMode must match GcnV2::Core::InterpMode");

static_assert(
    uint32_t(BINE_SHADER_INTERP_LOC_CENTER) == uint32_t(Core::InterpLocation::Center) &&
        uint32_t(BINE_SHADER_INTERP_LOC_NONE) == uint32_t(Core::InterpLocation::None) &&
        uint32_t(BINE_SHADER_INTERP_LOC_CENTROID) == uint32_t(Core::InterpLocation::Centroid) &&
        uint32_t(BINE_SHADER_INTERP_LOC_SAMPLE) == uint32_t(Core::InterpLocation::Sample),
    "BineShaderInterpLocation must match GcnV2::Core::InterpLocation");

static_assert(
    uint32_t(BINE_SHADER_NUMERIC_CLASS_FLOAT) == uint32_t(Core::NumericClass::Float) &&
        uint32_t(BINE_SHADER_NUMERIC_CLASS_SINT) == uint32_t(Core::NumericClass::Sint) &&
        uint32_t(BINE_SHADER_NUMERIC_CLASS_UINT) == uint32_t(Core::NumericClass::Uint),
    "BineShaderNumericClass must match GcnV2::Core::NumericClass");

static_assert(
    uint32_t(BINE_SHADER_COLOR_EXPORT_ZERO) == uint32_t(Core::ColorExportFormat::Zero) &&
        uint32_t(BINE_SHADER_COLOR_EXPORT_R32) == uint32_t(Core::ColorExportFormat::R32) &&
        uint32_t(BINE_SHADER_COLOR_EXPORT_GR32) == uint32_t(Core::ColorExportFormat::GR32) &&
        uint32_t(BINE_SHADER_COLOR_EXPORT_AR32) == uint32_t(Core::ColorExportFormat::AR32) &&
        uint32_t(BINE_SHADER_COLOR_EXPORT_ABGR_FP16) ==
            uint32_t(Core::ColorExportFormat::AbgrFp16) &&
        uint32_t(BINE_SHADER_COLOR_EXPORT_ABGR_UNORM16) ==
            uint32_t(Core::ColorExportFormat::AbgrUnorm16) &&
        uint32_t(BINE_SHADER_COLOR_EXPORT_ABGR_SNORM16) ==
            uint32_t(Core::ColorExportFormat::AbgrSnorm16) &&
        uint32_t(BINE_SHADER_COLOR_EXPORT_ABGR_UINT16) ==
            uint32_t(Core::ColorExportFormat::AbgrUint16) &&
        uint32_t(BINE_SHADER_COLOR_EXPORT_ABGR_SINT16) ==
            uint32_t(Core::ColorExportFormat::AbgrSint16) &&
        uint32_t(BINE_SHADER_COLOR_EXPORT_ABGR_32) == uint32_t(Core::ColorExportFormat::Abgr32),
    "BineShaderColorExportFormat must match GcnV2::Core::ColorExportFormat");

static_assert(
    uint32_t(BINE_SHADER_EXPORT_OUTPUT_NONE) == uint32_t(Core::ExportOutputKind::None) &&
        uint32_t(BINE_SHADER_EXPORT_OUTPUT_POINT_SIZE) ==
            uint32_t(Core::ExportOutputKind::PointSize) &&
        uint32_t(BINE_SHADER_EXPORT_OUTPUT_LAYER) == uint32_t(Core::ExportOutputKind::Layer) &&
        uint32_t(BINE_SHADER_EXPORT_OUTPUT_VIEWPORT_INDEX) ==
            uint32_t(Core::ExportOutputKind::ViewportIndex) &&
        uint32_t(BINE_SHADER_EXPORT_OUTPUT_CLIP_DISTANCE) ==
            uint32_t(Core::ExportOutputKind::ClipDistance) &&
        uint32_t(BINE_SHADER_EXPORT_OUTPUT_CULL_DISTANCE) ==
            uint32_t(Core::ExportOutputKind::CullDistance),
    "BineShaderExportOutputKind must match GcnV2::Core::ExportOutputKind");

static_assert(
    uint32_t(BINE_SHADER_TESS_PRIM_ISOLINE) == uint32_t(Core::TessPrimitive::Isoline) &&
        uint32_t(BINE_SHADER_TESS_PRIM_TRIANGLE) == uint32_t(Core::TessPrimitive::Triangle) &&
        uint32_t(BINE_SHADER_TESS_PRIM_QUAD) == uint32_t(Core::TessPrimitive::Quad),
    "BineShaderTessPrimitive must match GcnV2::Core::TessPrimitive");

static_assert(
    uint32_t(BINE_SHADER_TESS_SPACING_EQUAL) == uint32_t(Core::TessSpacing::Equal) &&
        uint32_t(BINE_SHADER_TESS_SPACING_FRACTIONAL_ODD) ==
            uint32_t(Core::TessSpacing::FractionalOdd) &&
        uint32_t(BINE_SHADER_TESS_SPACING_FRACTIONAL_EVEN) ==
            uint32_t(Core::TessSpacing::FractionalEven),
    "BineShaderTessSpacing must match GcnV2::Core::TessSpacing");

static_assert(
    uint32_t(BINE_SHADER_TESS_WINDING_CCW) == uint32_t(Core::TessWinding::Ccw) &&
        uint32_t(BINE_SHADER_TESS_WINDING_CW) == uint32_t(Core::TessWinding::Cw),
    "BineShaderTessWinding must match GcnV2::Core::TessWinding");

static_assert(
    uint32_t(BINE_SHADER_GEOM_IN_POINTS) == uint32_t(Core::GeomInputPrim::Points) &&
        uint32_t(BINE_SHADER_GEOM_IN_LINES) == uint32_t(Core::GeomInputPrim::Lines) &&
        uint32_t(BINE_SHADER_GEOM_IN_LINES_ADJACENCY) ==
            uint32_t(Core::GeomInputPrim::LinesAdjacency) &&
        uint32_t(BINE_SHADER_GEOM_IN_TRIANGLES) == uint32_t(Core::GeomInputPrim::Triangles) &&
        uint32_t(BINE_SHADER_GEOM_IN_TRIANGLES_ADJACENCY) ==
            uint32_t(Core::GeomInputPrim::TrianglesAdjacency),
    "BineShaderGeomInputPrim must match GcnV2::Core::GeomInputPrim");

static_assert(
    uint32_t(BINE_SHADER_GEOM_OUT_POINTS) == uint32_t(Core::GeomOutputPrim::Points) &&
        uint32_t(BINE_SHADER_GEOM_OUT_LINE_STRIP) == uint32_t(Core::GeomOutputPrim::LineStrip) &&
        uint32_t(BINE_SHADER_GEOM_OUT_TRIANGLE_STRIP) ==
            uint32_t(Core::GeomOutputPrim::TriangleStrip),
    "BineShaderGeomOutputPrim must match GcnV2::Core::GeomOutputPrim");

void CopyCString(char* dst, uint32_t cap, std::string_view src) noexcept {
    if (dst == nullptr || cap == 0) {
        return;
    }
    const size_t n = std::min<size_t>(src.size(), cap - 1);
    if (n > 0) {
        std::memcpy(dst, src.data(), n);
    }
    dst[n] = '\0';
}

Ir::Type ToIrType(uint32_t t) noexcept {
    switch (t) {
    case BINE_SHADER_TYPE_U1: return Ir::Type::U1;
    // Scalar 8/16/32-bit unsigned integer types widen to 32-bit registers in the neutral IR,
    // and 64-bit unsigned integers map to 64-bit register pairs.
    case BINE_SHADER_TYPE_U8:
    case BINE_SHADER_TYPE_U16:
    case BINE_SHADER_TYPE_U32:
    case BINE_SHADER_TYPE_B32: return Ir::Type::B32;
    case BINE_SHADER_TYPE_U64:
    case BINE_SHADER_TYPE_B64: return Ir::Type::B64;
    case BINE_SHADER_TYPE_F16: return Ir::Type::F16;
    case BINE_SHADER_TYPE_F32: return Ir::Type::F32;
    case BINE_SHADER_TYPE_F64: return Ir::Type::F64;
    default: return Ir::Type::Undefined;
    }
}

uint8_t FromIrType(Ir::Type t) noexcept {
    switch (t) {
    case Ir::Type::U1: return BINE_SHADER_TYPE_U1;
    case Ir::Type::B32: return BINE_SHADER_TYPE_B32;
    case Ir::Type::B64: return BINE_SHADER_TYPE_B64;
    case Ir::Type::F16: return BINE_SHADER_TYPE_F16;
    case Ir::Type::F32: return BINE_SHADER_TYPE_F32;
    case Ir::Type::F64: return BINE_SHADER_TYPE_F64;
    default: return BINE_SHADER_TYPE_UNDEFINED;
    }
}

uint32_t FromIrOpFlags(uint32_t f) noexcept {
    uint32_t out = 0u;
    if ((f & static_cast<uint32_t>(Ir::FlagSigned)) != 0u) {
        out |= BINE_IR_FLAG_SIGNED;
    }
    if ((f & static_cast<uint32_t>(Ir::FlagHigh)) != 0u) {
        out |= BINE_IR_FLAG_HIGH;
    }
    if ((f & static_cast<uint32_t>(Ir::FlagRoundZero)) != 0u) {
        out |= BINE_IR_FLAG_ROUND_ZERO;
    }
    if ((f & static_cast<uint32_t>(Ir::FlagRegionMerge)) != 0u) {
        out |= BINE_IR_FLAG_REGION_MERGE;
    }
    return out;
}

uint32_t ToIrOpFlags(uint32_t f) noexcept {
    // Explicitly map only supported neutral IR flags; strip VOP3-only modifiers (e.g.
    // BINE_IR_FLAG_ABS0 at bit 3) so they cannot alias Ir::FlagDivergent (1u << 3).
    uint32_t out = 0u;
    if ((f & BINE_IR_FLAG_SIGNED) != 0u) {
        out |= static_cast<uint32_t>(Ir::FlagSigned);
    }
    if ((f & BINE_IR_FLAG_HIGH) != 0u) {
        out |= static_cast<uint32_t>(Ir::FlagHigh);
    }
    if ((f & BINE_IR_FLAG_ROUND_ZERO) != 0u) {
        out |= static_cast<uint32_t>(Ir::FlagRoundZero);
    }
    if ((f & BINE_IR_FLAG_REGION_MERGE) != 0u) {
        out |= static_cast<uint32_t>(Ir::FlagRegionMerge);
    }
    return out;
}

BineShaderInstInfo FromIrInst(const Ir::Inst& in) noexcept {
    BineShaderInstInfo out{};
    out.op = static_cast<uint16_t>(in.op);
    out.type = FromIrType(in.type);
    out.uniform = in.uniform ? 1u : 0u;
    out.flags = FromIrOpFlags(in.flags);
    out.imm = in.imm;
    out.pc = in.pc;
    out.result = in.result;
    out.arg_begin = in.arg_begin;
    out.arg_count = in.arg_count;
    return out;
}

BineShaderMemInfo FromIrMemInfo(const Ir::MemInfo& m) noexcept {
    BineShaderMemInfo out{};
    out.kind = static_cast<uint8_t>(m.kind);
    out.space = static_cast<uint8_t>(m.space);
    out.access = m.access;
    out.word = m.word;
    out.words = m.words;
    out.data_words = m.data_words;
    out.size = m.size;
    out.address_arg = m.address_arg;
    out.address_words = m.address_words;
    out.exec_arg = m.exec_arg;
    out.index_arg = m.index_arg;
    out.offset_arg = m.offset_arg;
    out.soffset_arg = m.soffset_arg;
    out.resource_arg = m.resource_arg;
    out.resource_dwords = m.resource_dwords;
    out.sampler_arg = m.sampler_arg;
    out.sampler_dwords = m.sampler_dwords;
    out.data_arg = m.data_arg;
    out.ds_offset0 = m.ds_offset0;
    out.ds_offset1 = m.ds_offset1;
    out.ds_offset = m.ds_offset;
    out.interp_mode = m.interp_mode;
    out.interp_source = m.interp_source;
    out.attr = m.attr;
    out.chan = m.chan;
    out.exp_en = m.exp_en;
    out.exp_target = m.exp_target;
    out.dfmt = m.dfmt;
    out.nfmt = m.nfmt;
    out.dmask = m.dmask;
    out.atomic_op = static_cast<uint8_t>(m.atomic_op);
    out.image_query_op = static_cast<uint8_t>(m.image_query_op);
    out.return_old = m.return_old ? 1u : 0u;
    out.name = m.name;
    out.group = m.group;
    out.flags = m.flags;
    out.offset = m.offset;
    out.image_mods = m.image_mods;
    out.platform_flags = m.platform_flags;
    return out;
}

Ir::MemInfo ToIrMemInfo(const BineShaderMemInfo& m) noexcept {
    Ir::MemInfo out{};
    out.kind = static_cast<Ir::MemKind>(m.kind);
    out.space = static_cast<Ir::MemSpace>(m.space);
    out.access = m.access;
    out.word = m.word;
    out.words = m.words;
    out.data_words = m.data_words;
    out.size = m.size;
    out.address_arg = m.address_arg;
    out.address_words = m.address_words;
    out.exec_arg = m.exec_arg;
    out.index_arg = m.index_arg;
    out.offset_arg = m.offset_arg;
    out.soffset_arg = m.soffset_arg;
    out.resource_arg = m.resource_arg;
    out.resource_dwords = m.resource_dwords;
    out.sampler_arg = m.sampler_arg;
    out.sampler_dwords = m.sampler_dwords;
    out.data_arg = m.data_arg;
    out.ds_offset0 = m.ds_offset0;
    out.ds_offset1 = m.ds_offset1;
    out.ds_offset = m.ds_offset;
    out.interp_mode = m.interp_mode;
    out.interp_source = m.interp_source;
    out.attr = m.attr;
    out.chan = m.chan;
    out.exp_en = m.exp_en;
    out.exp_target = m.exp_target;
    out.dfmt = m.dfmt;
    out.nfmt = m.nfmt;
    out.dmask = m.dmask;
    out.atomic_op = static_cast<Ir::AtomicOp>(m.atomic_op);
    out.image_query_op = static_cast<Ir::ImageQueryOp>(m.image_query_op);
    out.return_old = m.return_old != 0;
    out.name = m.name;
    out.group = m.group;
    out.flags = m.flags;
    out.offset = m.offset;
    out.image_mods = m.image_mods;
    out.platform_flags = m.platform_flags;
    return out;
}

Core::ResourceBindingDesc ToResourceBindingDesc(const BineShaderResourceBinding& b) noexcept {
    Core::ResourceBindingDesc r{};
    r.slot = b.slot;
    switch (b.kind) {
    case BINE_SHADER_RESOURCE_STORAGE_BUF: r.kind = Core::ResourceKind::Buffer; break;
    case BINE_SHADER_RESOURCE_SAMPLED_IMAGE:
    case BINE_SHADER_RESOURCE_STORAGE_IMAGE: r.kind = Core::ResourceKind::Image; break;
    case BINE_SHADER_RESOURCE_SAMPLER: r.kind = Core::ResourceKind::Sampler; break;
    case BINE_SHADER_RESOURCE_CONSTANT_BUF: r.kind = Core::ResourceKind::Constant; break;
    case BINE_SHADER_RESOURCE_SHARED: r.kind = Core::ResourceKind::Shared; break;
    case BINE_SHADER_RESOURCE_GDS: r.kind = Core::ResourceKind::Gds; break;
    default: r.kind = static_cast<Core::ResourceKind>(b.kind); break;
    }
    r.usage_mask = b.usage_mask;
    r.vk_format = b.vk_format;
    r.numeric_format = static_cast<Core::NumericFormat>(b.numeric_format);
    r.num_conversion = static_cast<Core::NumberConversion>(b.num_conversion);
    for (size_t i = 0; i < 4; ++i) {
        r.swizzle[i] = static_cast<Core::ComponentSwizzle>(b.comp_swizzle[i]);
    }
    r.dim = static_cast<Core::ImageDim>(b.dim);
    r.sample_class = static_cast<Core::SampleClass>(b.sample_class);
    r.storage_format = static_cast<Core::ImageFormatClass>(b.storage_format);
    r.arrayed = b.arrayed != 0;
    r.cube_coords = b.cube_coords != 0;
    r.is_srgb = b.is_srgb != 0;
    r.force_unnormalized = b.force_unnormalized != 0;
    r.force_degamma = b.force_degamma != 0;
    r.apply_scene_mip_bias = b.apply_scene_mip_bias != 0;
    r.bindless_eligible = b.bindless_eligible != 0;
    r.bindless_class = static_cast<Core::BindlessImageClass>(b.bindless_class);
    r.is_paged = b.is_paged != 0;
    r.is_lowered_stage_io = b.is_lowered_stage_io != 0;
    r.binding = b.binding;
    r.descriptor_set = b.descriptor_set;
    r.constant_root = b.constant_root;
    r.buffer_ordinal = b.buffer_ordinal;
    r.table_buffer_index = b.table_buffer_index;
    r.buffer_stride = b.buffer_stride;
    r.storage_swizzle = b.storage_swizzle;
    r.sampler_edits = b.sampler_edits;
    r.opaque_frontend_key = b.opaque_frontend_key;
    return r;
}

Core::StageInterfaceDesc ToStageInterfaceDesc(const BineShaderStageInterface& in) {
    Core::StageInterfaceDesc d{};
    d.stage = static_cast<Core::ShaderStage>(in.stage);
    d.subgroup_size = in.subgroup_size;
    if (in.inputs != nullptr && in.input_count > 0) {
        d.inputs.reserve(in.input_count);
        for (uint32_t i = 0; i < in.input_count; ++i) {
            const BineShaderStageInputAttr& src = in.inputs[i];
            Core::StageInputAttr dst{};
            dst.location = src.location;
            dst.component_mask = src.component_mask;
            dst.interp_mode = static_cast<Core::InterpMode>(src.interp_mode);
            dst.interp_loc = static_cast<Core::InterpLocation>(src.interp_loc);
            dst.numeric_class = static_cast<Core::NumericClass>(src.numeric_class);
            dst.num_conversion = static_cast<Core::NumberConversion>(src.num_conversion);
            for (size_t c = 0; c < 4; ++c) {
                dst.swizzle[c] = static_cast<Core::ComponentSwizzle>(src.swizzle[c]);
                dst.component_entry_vars[c] = src.component_entry_vars[c];
            }
            dst.entry_var = src.entry_var;
            dst.default_value_kind = src.default_value_kind;
            dst.is_default = src.is_default != 0;
            dst.is_flat = src.is_flat != 0;
            dst.is_passthrough = src.is_passthrough != 0;
            dst.force_hw_interp = (src.reserved & 1u) != 0u;
            d.inputs.push_back(dst);
        }
    }
    if (in.outputs != nullptr && in.output_count > 0) {
        d.outputs.reserve(in.output_count);
        for (uint32_t i = 0; i < in.output_count; ++i) {
            const BineShaderStageOutputAttr& src = in.outputs[i];
            Core::StageOutputAttr dst{};
            dst.location = src.location;
            dst.component_mask = src.component_mask;
            dst.numeric_class = static_cast<Core::NumericClass>(src.numeric_class);
            dst.system_value = static_cast<Core::SystemValueKind>(src.system_value);
            dst.system_index = src.system_index;
            d.outputs.push_back(dst);
        }
    }
    if (in.system_inputs != nullptr && in.system_input_count > 0) {
        d.system_inputs.reserve(in.system_input_count);
        for (uint32_t i = 0; i < in.system_input_count; ++i) {
            const BineShaderSystemValueBinding& src = in.system_inputs[i];
            Core::SystemValueBinding dst{};
            dst.kind = static_cast<Core::SystemValueKind>(src.kind);
            dst.entry_var = src.entry_var;
            dst.component = src.component;
            dst.enabled = src.enabled != 0;
            d.system_inputs.push_back(dst);
        }
    }
    for (size_t i = 0; i < 3; ++i) {
        d.local_size[i] = in.local_size[i];
    }
    d.shared_memory_bytes = in.shared_memory_bytes;
    d.tess_primitive = static_cast<Core::TessPrimitive>(in.tess_primitive);
    d.tess_spacing = static_cast<Core::TessSpacing>(in.tess_spacing);
    d.tess_winding = static_cast<Core::TessWinding>(in.tess_winding);
    d.tess_input_control_points = in.tess_input_control_points;
    d.tess_output_control_points = in.tess_output_control_points;
    d.tess_patch_size = in.tess_patch_size;
    d.tess_input_attributes = in.tess_input_attributes;
    d.tess_output_attributes = in.tess_output_attributes;
    d.geom_in_primitive = static_cast<Core::GeomInputPrim>(in.geom_in_primitive);
    d.geom_out_primitive = static_cast<Core::GeomOutputPrim>(in.geom_out_primitive);
    d.geom_output_vertices = in.geom_output_vertices;
    d.geom_invocations = in.geom_invocations;
    d.export_null_target = in.export_null_target;
    d.export_pos0_target = in.export_pos0_target;
    d.export_first_param_target = in.export_first_param_target;
    d.num_color_exports = in.num_color_exports;
    for (size_t p = 0; p < 3; ++p) {
        for (size_t c = 0; c < 4; ++c) {
            d.position_exports[p][c] = Core::ExportSlotDesc{
                static_cast<Core::ExportOutputKind>(in.position_exports[p][c].output),
                in.position_exports[p][c].index,
            };
        }
    }
    d.has_position_export_map = in.has_position_export_map != 0;
    d.color_export_spec_count = in.color_export_spec_count;
    d.color_swizzle_spec_base = in.color_swizzle_spec_base;
    d.color_format_spec_base = in.color_format_spec_base;
    d.color_conv_spec_base = in.color_conv_spec_base;
    d.color_self_scale_spec_base = in.color_self_scale_spec_base;
    d.stage_binding_slot = in.stage_binding_slot;
    d.resource_binding_base = in.resource_binding_base;
    d.constant_table_binding_base = in.constant_table_binding_base;
    d.buffer_offset_base = in.buffer_offset_base;
    d.buffer_offset_descending = in.buffer_offset_descending != 0;
    d.user_data_binding = in.user_data_binding;
    d.user_data_mask = in.user_data_mask;
    d.user_data_reg_count = in.user_data_reg_count;
    d.user_data_vertex = in.user_data_vertex != 0;
    d.buffer_offsets = in.buffer_offsets != 0;
    d.mod_push_offset = in.mod_push_offset;
    d.mod_param_vectors = in.mod_param_vectors;
    d.native_width = in.native_width;
    d.native_height = in.native_height;
    d.swizzle_nodes = in.swizzle_nodes;
    d.tess_constants_slot = in.tess_constants_slot;

    d.bindless.enabled = in.bindless.enabled != 0;
    d.bindless.all_kinds = in.bindless.all_kinds != 0;
    d.bindless.set = in.bindless.set;
    d.bindless.sampler_binding = in.bindless.sampler_binding;
    d.bindless.sampler_capacity = in.bindless.sampler_capacity;
    d.bindless.push_offset = in.bindless.push_offset;
    d.bindless.sampler_push_offset = in.bindless.sampler_push_offset;
    d.bindless.max_stage_images = in.bindless.max_stage_images;
    d.bindless.max_stage_samplers = in.bindless.max_stage_samplers;
    d.bindless.image_count = in.bindless.image_count;
    d.bindless.sampler_count = in.bindless.sampler_count;
    for (size_t i = 0; i < 17; ++i) {
        d.bindless.image_bindings[i] = in.bindless.image_bindings[i];
        d.bindless.image_capacities[i] = in.bindless.image_capacities[i];
    }

    d.table.enabled = in.table.enabled != 0;
    d.table.draw_id = in.table.draw_id != 0;
    d.table.set = in.table.set;
    d.table.binding = in.table.binding;
    d.table.row_location = in.table.row_location;
    d.table.row_dwords = in.table.row_dwords;
    d.table.push_dwords = in.table.push_dwords;
    d.table.entry_dwords = in.table.entry_dwords;
    d.table.stage_base_entry = in.table.stage_base_entry;
    d.table.flat_entry_index = in.table.flat_entry_index;
    d.table.stage_buffer_cap = in.table.stage_buffer_cap;
    d.table.total_buffers = in.table.total_buffers;

    d.float_controls.denorm_flush32 = in.float_controls.denorm_flush32 != 0;
    d.float_controls.denorm_flush16 = in.float_controls.denorm_flush16 != 0;
    d.float_controls.denorm_flush64 = in.float_controls.denorm_flush64 != 0;
    d.float_controls.denorm_preserve16 = in.float_controls.denorm_preserve16 != 0;
    d.float_controls.denorm_preserve64 = in.float_controls.denorm_preserve64 != 0;
    d.float_controls.round_to_zero32 = in.float_controls.round_to_zero32 != 0;
    d.float_controls.round_to_zero16 = in.float_controls.round_to_zero16 != 0;
    d.float_controls.round_to_zero64 = in.float_controls.round_to_zero64 != 0;
    d.float_controls.signed_zero_inf_nan16 = in.float_controls.signed_zero_inf_nan16 != 0;
    d.float_controls.signed_zero_inf_nan32 = in.float_controls.signed_zero_inf_nan32 != 0;
    d.float_controls.signed_zero_inf_nan64 = in.float_controls.signed_zero_inf_nan64 != 0;

    d.barycentrics = static_cast<Core::BarycentricExt>(in.barycentrics);
    d.manual_interpolation = in.manual_interpolation != 0;
    d.clip_distance_emulation = in.clip_distance_emulation != 0;
    d.dual_source_blending = in.dual_source_blending != 0;
    d.front_face_all_bits = in.front_face_all_bits != 0;
    d.depth_negative_one_to_one = in.depth_negative_one_to_one != 0;
    d.clip_disabled = in.clip_disabled != 0;
    d.subtract_base_vertex = in.subtract_base_vertex != 0;
    d.subtract_base_instance = in.subtract_base_instance != 0;
    d.base_vertex_entry_var = in.base_vertex_entry_var;
    d.base_instance_entry_var = in.base_instance_entry_var;
    d.max_viewport_width = in.max_viewport_width;
    d.max_viewport_height = in.max_viewport_height;
    d.dynamic_user_clip_planes = in.dynamic_user_clip_planes != 0;
    d.user_clip_plane_mask = in.user_clip_plane_mask;
    for (size_t i = 0; i < 6; ++i) {
        for (size_t c = 0; c < 4; ++c) {
            d.user_clip_planes[i][c] = in.user_clip_planes[i][c];
        }
    }
    d.num_samples = in.num_samples;
    d.motion_vectors = in.motion_vectors != 0;
    d.motion_params_address = in.motion_params_address;
    d.motion_positions_address = in.motion_positions_address;
    d.motion_current_location = in.motion_current_location;
    d.motion_previous_location = in.motion_previous_location;
    d.motion_output_location = in.motion_output_location;
    d.motion_flag_store = in.motion_flag_store;
    d.motion_flag_load = in.motion_flag_load;
    d.motion_flag_instance_table = in.motion_flag_instance_table;
    d.motion_table_offset = in.motion_table_offset;
    d.scene_jitter = in.scene_jitter != 0;
    d.dynamic_scene_jitter = in.scene_jitter == 2;
    d.scene_jitter_address = in.scene_jitter_address;
    d.ui_edge_stretch = in.ui_edge_stretch != 0;
    d.program_hash = in.program_hash;
    if (in.program_label_prefix != nullptr) {
        d.program_label_prefix = in.program_label_prefix;
    }
    if (in.stage_tag != nullptr) {
        d.stage_tag = in.stage_tag;
    }
    d.opaque_frontend_stage_data = in.opaque_frontend_stage_data;
    return d;
}

// ---- Host shader policy queries ----
int HostDeferLaneSelect() {
    const auto fn = GetShaderHostCallbacks().defer_lane_select;
    return fn != nullptr ? (fn() ? 1 : 0) : 1;
}
int HostLaneRegions() {
    const auto fn = GetShaderHostCallbacks().lane_regions;
    return fn != nullptr ? (fn() ? 1 : 0) : 1;
}
int HostAccessWords() {
    const auto fn = GetShaderHostCallbacks().access_words;
    return fn != nullptr ? (fn() ? 1 : 0) : 0;
}
int HostExportF16Direct() {
    const auto fn = GetShaderHostCallbacks().export_f16_direct;
    return fn != nullptr ? (fn() ? 1 : 0) : 0;
}
int HostAllowImageMods() {
    const auto fn = GetShaderHostCallbacks().allow_image_mods;
    return fn != nullptr ? (fn() ? 1 : 0) : 1;
}
int HostDeferStats() {
    const auto fn = GetShaderHostCallbacks().defer_stats;
    return fn != nullptr ? (fn() ? 1 : 0) : 0;
}

// ---- CFG wrappers ----
BineShaderCfgHandle CfgCreate() {
    return new BineShaderCfgOpaque{};
}
BineShaderCfgHandle CfgClone(const BineShaderCfgOpaque* src) {
    if (src == nullptr) {
        return CfgCreate();
    }
    return new BineShaderCfgOpaque{*src};
}
void CfgDestroy(BineShaderCfgHandle cfg) {
    delete cfg;
}
int CfgBuild(BineShaderCfgHandle cfg, const BineCfgFlowInst* insts, uint32_t count, char* err_buf,
             uint32_t err_cap, uint32_t* out_err_pc) {
    if (cfg == nullptr) {
        return 0;
    }
    const auto flow = CoreAbi::ToCfgFlowInsts({insts, count});
    Cfg::BuildError err{};
    if (!Cfg::Build(flow, cfg->cfg, &err)) {
        CopyCString(err_buf, err_cap, err.message);
        if (out_err_pc != nullptr) {
            *out_err_pc = err.pc;
        }
        return 0;
    }
    return 1;
}
void CfgAnalyzeExec(BineShaderCfgHandle cfg, const BineCfgFlowInst* insts, uint32_t count) {
    if (cfg == nullptr) {
        return;
    }
    const auto flow = CoreAbi::ToCfgFlowInsts({insts, count});
    Cfg::AnalyzeExec(flow, cfg->cfg);
}
int CfgComputeDominators(BineShaderCfgHandle cfg, char* err_buf, uint32_t err_cap) {
    if (cfg == nullptr) {
        return 0;
    }
    Cfg::DomError err{};
    if (!Cfg::ComputeDominators(cfg->cfg, cfg->dominators, &err)) {
        CopyCString(err_buf, err_cap, err.message);
        return 0;
    }
    return 1;
}
int CfgFindLoops(BineShaderCfgHandle cfg, char* err_buf, uint32_t err_cap) {
    if (cfg == nullptr) {
        return 0;
    }
    Cfg::LoopError err{};
    if (!Cfg::FindLoops(cfg->cfg, cfg->dominators, cfg->loops, &err)) {
        CopyCString(err_buf, err_cap, err.message);
        return 0;
    }
    return 1;
}
int CfgStructure(BineShaderCfgHandle cfg, char* err_buf, uint32_t err_cap) {
    if (cfg == nullptr) {
        return 0;
    }
    Cfg::StructureError err{};
    if (!Cfg::Structure(cfg->cfg, cfg->dominators, cfg->loops, cfg->tree, &err)) {
        CopyCString(err_buf, err_cap, err.message);
        return 0;
    }
    return 1;
}
void CfgLiftExec(BineShaderCfgHandle cfg, const BineCfgFlowInst* insts, uint32_t count,
                 const BineShaderRegisterModel* reg_model, int lift_ifs, int lift_loops,
                 BineCfgExecLiftStats* out_stats) {
    if (cfg == nullptr) {
        return;
    }
    const auto flow = CoreAbi::ToCfgFlowInsts({insts, count});
    const Ir::RegisterModel model =
        reg_model != nullptr ? CoreAbi::ToRegisterModel(*reg_model) : Ir::RegisterModel{};
    Cfg::ExecLiftStats stats{};
    cfg->exec_lifts = {};
    Cfg::LiftStructuredExec(flow, cfg->cfg, cfg->dominators, cfg->loops, cfg->tree, cfg->exec_lifts,
                            out_stats != nullptr ? &stats : nullptr, lift_ifs != 0,
                            lift_loops != 0, reg_model != nullptr ? &model : nullptr);
    if (out_stats != nullptr) {
        out_stats->if_candidates = stats.if_candidates;
        out_stats->if_lifted = stats.if_lifted;
        out_stats->if_else_lifted = stats.if_else_lifted;
        out_stats->demote_lifted = stats.demote_lifted;
        out_stats->loop_candidates = stats.loop_candidates;
        out_stats->loop_lifted = stats.loop_lifted;
        out_stats->rejected_cross_lane = stats.rejected_cross_lane;
        out_stats->rejected_live_out_sgpr = stats.rejected_live_out_sgpr;
        out_stats->rejected_wqm_sample = stats.rejected_wqm_sample;
        out_stats->rejected_exec_read = stats.rejected_exec_read;
        out_stats->rejected_exec_unbalanced = stats.rejected_exec_unbalanced;
        out_stats->rejected_shape = stats.rejected_shape;
    }
}
uint32_t CfgBlockCount(const BineShaderCfgOpaque* cfg) {
    return cfg != nullptr ? static_cast<uint32_t>(cfg->cfg.blocks.size()) : 0u;
}
uint32_t CfgEntry(const BineShaderCfgOpaque* cfg) {
    return cfg != nullptr ? cfg->cfg.entry : BINE_SHADER_NO_BLOCK;
}
int CfgBlockInfoFnImpl(const BineShaderCfgOpaque* cfg, uint32_t block, BineCfgBlockInfo* out_info) {
    if (cfg == nullptr || out_info == nullptr || block >= cfg->cfg.blocks.size()) {
        return 0;
    }
    const Cfg::Block& b = cfg->cfg.blocks[block];
    *out_info = {};
    out_info->begin_pc = b.begin_pc;
    out_info->end_pc = b.end_pc;
    out_info->begin_index = b.begin_index;
    out_info->end_index = b.end_index;
    out_info->succ_count = static_cast<uint32_t>(b.succ.size());
    out_info->pred_count = static_cast<uint32_t>(b.pred.size());
    out_info->cond = static_cast<uint8_t>(b.cond);
    out_info->divergent = b.divergent ? 1u : 0u;
    out_info->exec_write = b.exec_write ? 1u : 0u;
    out_info->exec_restore = b.exec_restore ? 1u : 0u;
    out_info->unreachable = b.unreachable ? 1u : 0u;
    return 1;
}
uint32_t CfgBlockSuccs(const BineShaderCfgOpaque* cfg, uint32_t block, BineCfgEdge* out_edges,
                       uint32_t cap) {
    if (cfg == nullptr || block >= cfg->cfg.blocks.size()) {
        return 0;
    }
    const auto& succ = cfg->cfg.blocks[block].succ;
    if (out_edges != nullptr && cap > 0) {
        const uint32_t n = std::min<uint32_t>(cap, static_cast<uint32_t>(succ.size()));
        for (uint32_t i = 0; i < n; ++i) {
            out_edges[i] = BineCfgEdge{
                succ[i].target,
                static_cast<uint8_t>(succ[i].kind),
                static_cast<uint8_t>(succ[i].divergent ? 1u : 0u),
                0u,
            };
        }
    }
    return static_cast<uint32_t>(succ.size());
}
uint32_t CfgBlockPreds(const BineShaderCfgOpaque* cfg, uint32_t block, uint32_t* out_preds,
                       uint32_t cap) {
    if (cfg == nullptr || block >= cfg->cfg.blocks.size()) {
        return 0;
    }
    const auto& pred = cfg->cfg.blocks[block].pred;
    if (out_preds != nullptr && cap > 0) {
        const uint32_t n = std::min<uint32_t>(cap, static_cast<uint32_t>(pred.size()));
        std::memcpy(out_preds, pred.data(), n * sizeof(uint32_t));
    }
    return static_cast<uint32_t>(pred.size());
}
uint32_t CfgIndexToPc(const BineShaderCfgOpaque* cfg, uint32_t inst_index) {
    if (cfg == nullptr || inst_index >= cfg->cfg.index_to_pc.size()) {
        return 0u;
    }
    return cfg->cfg.index_to_pc[inst_index];
}
int CfgDomInfo(const BineShaderCfgOpaque* cfg, uint32_t block, uint32_t* out_idom,
               uint8_t* out_reachable) {
    if (cfg == nullptr) {
        return 0;
    }
    if (out_idom != nullptr) {
        *out_idom =
            block < cfg->dominators.idom.size() ? cfg->dominators.idom[block] : BINE_SHADER_NO_BLOCK;
    }
    if (out_reachable != nullptr) {
        *out_reachable = block < cfg->dominators.reachable.size() ? cfg->dominators.reachable[block]
                                                                  : 0u;
    }
    return 1;
}
int CfgDominates(const BineShaderCfgOpaque* cfg, uint32_t a, uint32_t b) {
    if (cfg == nullptr) {
        return 0;
    }
    return cfg->dominators.Dominates(a, b) ? 1 : 0;
}
void CfgTreeSummary(const BineShaderCfgOpaque* cfg, BineCfgTreeSummary* out_summary) {
    if (out_summary == nullptr) {
        return;
    }
    *out_summary = {};
    if (cfg == nullptr) {
        return;
    }
    out_summary->fallback = cfg->tree.fallback ? 1u : 0u;
    out_summary->irreducible = cfg->tree.irreducible ? 1u : 0u;
    out_summary->ifs = cfg->tree.ifs;
    out_summary->loops = cfg->tree.loops;
    out_summary->breaks = cfg->tree.breaks;
    out_summary->continues = cfg->tree.continues;
    out_summary->state_machines = cfg->tree.state_machines;
}
int CfgExecLiftQuery(const BineShaderCfgOpaque* cfg, uint32_t cfg_block, uint32_t inst_idx,
                     int* out_is_branch, int* out_skip, int* out_demote,
                     int* out_lifted_loop_hdr) {
    if (cfg == nullptr) {
        return 0;
    }
    const auto& el = cfg->exec_lifts;
    if (out_is_branch != nullptr) {
        *out_is_branch = (cfg_block < el.block_branch_inst.size() &&
                          el.block_branch_inst[cfg_block] == inst_idx)
                             ? 1
                             : 0;
    }
    if (out_skip != nullptr) {
        *out_skip = (inst_idx < el.skip_inst.size() && el.skip_inst[inst_idx] != 0) ? 1 : 0;
    }
    if (out_demote != nullptr) {
        *out_demote = (inst_idx < el.demote_inst.size() && el.demote_inst[inst_idx] != 0) ? 1 : 0;
    }
    if (out_lifted_loop_hdr != nullptr) {
        *out_lifted_loop_hdr =
            (cfg_block < el.lifted_loop_header.size() && el.lifted_loop_header[cfg_block] != 0)
                ? 1
                : 0;
    }
    return 1;
}

// ---- IR wrappers ----
BineShaderIrHandle IrCreate(const BineShaderRegisterModel* reg_model) {
    auto* h = new BineShaderIrOpaque{};
    if (reg_model != nullptr) {
        h->owned_models.push_back(CoreAbi::ToRegisterModel(*reg_model));
        h->owned = Ir::Program{&h->owned_models.back()};
    }
    h->ptr = &h->owned;
    h->owns = true;
    return h;
}
BineShaderIrHandle IrClone(const BineShaderIrOpaque* src) {
    auto* h = new BineShaderIrOpaque{};
    if (src != nullptr && src->ptr != nullptr) {
        h->owned = *src->ptr;
        if (src->ptr->reg_model != nullptr) {
            h->owned_models.push_back(*src->ptr->reg_model);
            h->owned.reg_model = &h->owned_models.back();
        }
        h->mem_resource_slots = src->mem_resource_slots;
        h->mem_sampler_slots = src->mem_sampler_slots;
    }
    h->ptr = &h->owned;
    h->owns = true;
    return h;
}
void IrDestroy(BineShaderIrHandle ir) {
    delete ir;
}
int IrPrepareBlocks(BineShaderIrHandle ir, BineShaderCfgHandle cfg, uint32_t* out_cfg_blocks,
                    uint32_t cap, char* err_buf, uint32_t err_cap) {
    if (ir == nullptr || ir->ptr == nullptr || cfg == nullptr) {
        return -1;
    }
    Ir::Program& out = *ir->ptr;
    const Cfg::Program& c = cfg->cfg;
    std::vector<u32> order;
    bool fallback = false;
    Ir::CollectBlockOrder(c, cfg->tree, order, &fallback);
    out.order_fallback = fallback;
    out.block_of_cfg.assign(c.blocks.size(), Ir::NoBlock);
    out.blocks.clear();
    out.blocks.reserve(order.size());
    for (u32 i = 0; i < order.size(); ++i) {
        const u32 cfg_block = order[i];
        if (cfg_block >= c.blocks.size()) {
            CopyCString(err_buf, err_cap, "structured tree names a block outside the CFG");
            return -1;
        }
        Ir::Block block;
        block.cfg_block = cfg_block;
        block.order = i;
        block.begin_pc = c.blocks[cfg_block].begin_pc;
        block.end_pc = c.blocks[cfg_block].end_pc;
        block.divergent = c.blocks[cfg_block].divergent;
        block.cond = c.blocks[cfg_block].cond;
        block.succ = c.blocks[cfg_block].succ;
        out.block_of_cfg[cfg_block] = i;
        out.blocks.push_back(std::move(block));
    }
    if (out_cfg_blocks != nullptr && cap > 0) {
        const uint32_t n = std::min<uint32_t>(cap, static_cast<uint32_t>(order.size()));
        std::memcpy(out_cfg_blocks, order.data(), n * sizeof(uint32_t));
    }
    return static_cast<int>(order.size());
}
void IrInsertPhis(BineShaderIrHandle ir, const BineShaderCfgOpaque* cfg, const uint32_t* def_counts,
                  const uint32_t* def_blocks_flat) {
    if (ir == nullptr || ir->ptr == nullptr || cfg == nullptr || def_counts == nullptr) {
        return;
    }
    Ir::Program& program = *ir->ptr;
    const uint32_t nvars = program.VarCount();
    std::vector<std::vector<u32>> def_blocks(nvars);
    size_t cursor = 0;
    for (uint32_t v = 0; v < nvars; ++v) {
        const uint32_t c = def_counts[v];
        if (c > 0 && def_blocks_flat != nullptr) {
            def_blocks[v].assign(def_blocks_flat + cursor, def_blocks_flat + cursor + c);
            cursor += c;
        }
    }
    std::vector<std::vector<u32>> frontier;
    Ir::ComputeDominanceFrontier(cfg->cfg, cfg->dominators, frontier);
    Ir::InsertPhis(cfg->cfg, program, def_blocks, frontier);
}
void IrComputeDomFrontierStub(BineShaderIrHandle, const BineShaderCfgOpaque*, uint32_t, uint32_t*,
                              uint32_t* inout_count) {
    if (inout_count != nullptr) {
        *inout_count = 0;
    }
}
uint32_t IrAddValue(BineShaderIrHandle ir, uint32_t type, uint8_t uniform, uint8_t kind,
                    uint32_t var, uint64_t entry_bits) {
    if (ir == nullptr || ir->ptr == nullptr) {
        return BINE_SHADER_NO_VALUE;
    }
    return ir->ptr->AddValue(ToIrType(type), uniform != 0, static_cast<Ir::ValueKind>(kind), var,
                             entry_bits);
}
uint32_t IrUndef(BineShaderIrHandle ir, uint32_t type, uint8_t uniform) {
    if (ir == nullptr || ir->ptr == nullptr) {
        return BINE_SHADER_NO_VALUE;
    }
    return ir->ptr->Undef(ToIrType(type), uniform != 0);
}
int IrGetValue(const BineShaderIrOpaque* ir, uint32_t val_id, BineShaderValueInfo* out_info) {
    if (ir == nullptr || ir->ptr == nullptr || out_info == nullptr ||
        val_id >= ir->ptr->values.size()) {
        return 0;
    }
    const Ir::ValueInfo& v = ir->ptr->values[val_id];
    out_info->type = FromIrType(v.type);
    out_info->uniform = v.uniform ? 1u : 0u;
    out_info->kind = static_cast<uint8_t>(v.kind);
    out_info->reserved = 0u;
    out_info->var = v.var;
    out_info->block = v.block;
    out_info->index = v.index;
    out_info->entry_bits = v.entry_bits;
    return 1;
}
int IrSetValueVar(BineShaderIrHandle ir, uint32_t val_id, uint32_t var) {
    if (ir == nullptr || ir->ptr == nullptr || val_id >= ir->ptr->values.size()) {
        return 0;
    }
    ir->ptr->values[val_id].var = var;
    return 1;
}
uint32_t IrValueCount(const BineShaderIrOpaque* ir) {
    return (ir != nullptr && ir->ptr != nullptr) ? static_cast<uint32_t>(ir->ptr->values.size())
                                                 : 0u;
}
uint32_t IrAddInst(BineShaderIrHandle ir, uint32_t ir_block, uint16_t op, uint8_t type,
                   uint8_t uniform, const uint32_t* args, uint32_t arg_count, uint32_t imm,
                   uint32_t flags, uint32_t pc) {
    if (ir == nullptr || ir->ptr == nullptr || ir_block >= ir->ptr->blocks.size()) {
        return BINE_SHADER_NO_VALUE;
    }
    const Ir::ArgList arg_list{std::span<const u32>{args, arg_count}};
    return ir->ptr->AddInst(ir->ptr->blocks[ir_block], static_cast<Ir::Op>(op), ToIrType(type),
                            uniform != 0, arg_list, imm, ToIrOpFlags(flags), pc);
}
void IrAddVoid(BineShaderIrHandle ir, uint32_t ir_block, uint16_t op, const uint32_t* args,
               uint32_t arg_count, uint32_t imm, uint32_t flags, uint32_t pc) {
    if (ir == nullptr || ir->ptr == nullptr || ir_block >= ir->ptr->blocks.size()) {
        return;
    }
    const Ir::ArgList arg_list{std::span<const u32>{args, arg_count}};
    ir->ptr->AddVoid(ir->ptr->blocks[ir_block], static_cast<Ir::Op>(op), arg_list, imm,
                     ToIrOpFlags(flags), pc);
}
uint32_t IrAddOpaque(BineShaderIrHandle ir, uint32_t ir_block, const char* name, uint8_t type,
                     uint8_t uniform, const uint32_t* args, uint32_t arg_count, uint32_t pc) {
    if (ir == nullptr || ir->ptr == nullptr || ir_block >= ir->ptr->blocks.size()) {
        return BINE_SHADER_NO_VALUE;
    }
    const Ir::ArgList arg_list{std::span<const u32>{args, arg_count}};
    return ir->ptr->AddOpaque(ir->ptr->blocks[ir_block], name != nullptr ? name : "", ToIrType(type),
                              uniform != 0, arg_list, pc);
}
uint32_t IrAddMem(BineShaderIrHandle ir, const BineShaderMemInfo* mem, const char* mnemonic) {
    if (ir == nullptr || ir->ptr == nullptr || mem == nullptr) {
        return 0u;
    }
    Ir::MemInfo m = ToIrMemInfo(*mem);
    m.name = static_cast<u16>(ir->ptr->mem_names.size());
    ir->ptr->mem_names.emplace_back(mnemonic != nullptr ? mnemonic : "?");
    const uint32_t idx = static_cast<uint32_t>(ir->ptr->mem.size());
    if (mem->group == BINE_SHADER_NO_BLOCK) {
        m.group = idx;
    }
    ir->ptr->mem.push_back(m);
    if (ir->mem_resource_slots.size() <= idx) {
        ir->mem_resource_slots.resize(idx + 1u, BINE_SHADER_NO_SLOT);
        ir->mem_sampler_slots.resize(idx + 1u, BINE_SHADER_NO_SLOT);
    }
    ir->mem_resource_slots[idx] =
        mem->resource_slot_plus1 != 0u ? static_cast<uint32_t>(mem->resource_slot_plus1 - 1u)
                                      : BINE_SHADER_NO_SLOT;
    ir->mem_sampler_slots[idx] =
        mem->sampler_slot_plus1 != 0u ? static_cast<uint32_t>(mem->sampler_slot_plus1 - 1u)
                                     : BINE_SHADER_NO_SLOT;
    return idx;
}
void IrAddUnsupported(BineShaderIrHandle ir, const char* reason) {
    if (ir != nullptr && ir->ptr != nullptr) {
        ir->ptr->unsupported.emplace_back(reason != nullptr ? reason : "?");
    }
}
void IrAddStats(BineShaderIrHandle ir, const BineShaderIrStats* delta) {
    if (ir == nullptr || ir->ptr == nullptr || delta == nullptr) {
        return;
    }
    Ir::Program& p = *ir->ptr;
    p.machine_instructions += delta->machine_instructions;
    p.alu_translated += delta->alu_translated;
    p.alu_unsupported += delta->alu_unsupported;
    p.memory_nodes += delta->memory_nodes;
    p.memory_unsupported += delta->memory_unsupported;
    p.control_ignored += delta->control_ignored;
    p.other_nodes += delta->other_nodes;
    if (delta->order_fallback != 0) {
        p.order_fallback = true;
    }
}
void IrGetStats(const BineShaderIrOpaque* ir, BineShaderIrStats* out_stats) {
    if (out_stats == nullptr) {
        return;
    }
    *out_stats = {};
    if (ir == nullptr || ir->ptr == nullptr) {
        return;
    }
    const Ir::Program& p = *ir->ptr;
    out_stats->machine_instructions = p.machine_instructions;
    out_stats->alu_translated = p.alu_translated;
    out_stats->alu_unsupported = p.alu_unsupported;
    out_stats->memory_nodes = p.memory_nodes;
    out_stats->memory_unsupported = p.memory_unsupported;
    out_stats->control_ignored = p.control_ignored;
    out_stats->other_nodes = p.other_nodes;
    out_stats->order_fallback = p.order_fallback ? 1u : 0u;
}
uint32_t IrBitcastInBlock(BineShaderIrHandle ir, uint32_t ir_block, uint32_t val,
                          uint8_t want_type, uint32_t pc) {
    if (ir == nullptr || ir->ptr == nullptr || ir_block >= ir->ptr->blocks.size()) {
        return val;
    }
    return Ir::BitcastInBlock(*ir->ptr, ir->ptr->blocks[ir_block], val, ToIrType(want_type), pc);
}
uint32_t IrExtendInBlock(BineShaderIrHandle ir, uint32_t ir_block, uint32_t val, uint8_t want_type,
                         int is_signed, uint32_t pc) {
    if (ir == nullptr || ir->ptr == nullptr || ir_block >= ir->ptr->blocks.size()) {
        return val;
    }
    return Ir::ExtendInBlock(*ir->ptr, ir->ptr->blocks[ir_block], val, ToIrType(want_type),
                             is_signed != 0, pc);
}
uint32_t IrEnsureInBlock(BineShaderIrHandle ir, uint32_t ir_block, uint32_t val, uint8_t want_type,
                         uint32_t pc) {
    if (ir == nullptr || ir->ptr == nullptr || ir_block >= ir->ptr->blocks.size()) {
        return val;
    }
    return Ir::EnsureInBlock(*ir->ptr, ir->ptr->blocks[ir_block], val, ToIrType(want_type), pc);
}
void IrSetBlockBranchCond(BineShaderIrHandle ir, uint32_t ir_block, uint32_t branch_cond) {
    if (ir != nullptr && ir->ptr != nullptr && ir_block < ir->ptr->blocks.size()) {
        ir->ptr->blocks[ir_block].branch_cond = branch_cond;
    }
}
uint32_t IrBlockCount(const BineShaderIrOpaque* ir) {
    return (ir != nullptr && ir->ptr != nullptr) ? static_cast<uint32_t>(ir->ptr->blocks.size())
                                                 : 0u;
}
int IrGetBlock(const BineShaderIrOpaque* ir, uint32_t ir_block, BineShaderIrBlockInfo* out_info) {
    if (ir == nullptr || ir->ptr == nullptr || out_info == nullptr ||
        ir_block >= ir->ptr->blocks.size()) {
        return 0;
    }
    const Ir::Block& b = ir->ptr->blocks[ir_block];
    out_info->cfg_block = b.cfg_block;
    out_info->order = b.order;
    out_info->begin_pc = b.begin_pc;
    out_info->end_pc = b.end_pc;
    out_info->divergent = b.divergent ? 1u : 0u;
    out_info->cond = static_cast<uint8_t>(b.cond);
    out_info->reserved = 0u;
    out_info->branch_cond = b.branch_cond;
    out_info->phi_count = static_cast<uint32_t>(b.phis.size());
    out_info->inst_count = static_cast<uint32_t>(b.insts.size());
    return 1;
}
uint32_t IrBlockOfCfg(const BineShaderIrOpaque* ir, uint32_t cfg_block) {
    if (ir == nullptr || ir->ptr == nullptr || cfg_block >= ir->ptr->block_of_cfg.size()) {
        return BINE_SHADER_NO_BLOCK;
    }
    return ir->ptr->block_of_cfg[cfg_block];
}
int IrGetInst(const BineShaderIrOpaque* ir, uint32_t ir_block, uint32_t inst_idx,
              BineShaderInstInfo* out_inst) {
    if (ir == nullptr || ir->ptr == nullptr || out_inst == nullptr ||
        ir_block >= ir->ptr->blocks.size() ||
        inst_idx >= ir->ptr->blocks[ir_block].insts.size()) {
        return 0;
    }
    *out_inst = FromIrInst(ir->ptr->blocks[ir_block].insts[inst_idx]);
    return 1;
}
uint32_t IrReadArgs(const BineShaderIrOpaque* ir, uint32_t begin_idx, uint32_t count,
                    uint32_t* out_args, uint32_t cap) {
    if (ir == nullptr || ir->ptr == nullptr || count == 0) {
        return 0u;
    }
    const auto& pool = ir->ptr->arg_pool;
    if (begin_idx >= pool.size()) {
        return 0u;
    }
    const uint32_t avail = std::min<uint32_t>(count, static_cast<uint32_t>(pool.size() - begin_idx));
    if (out_args != nullptr && cap > 0) {
        const uint32_t n = std::min<uint32_t>(cap, avail);
        std::memcpy(out_args, pool.data() + begin_idx, n * sizeof(uint32_t));
    }
    return avail;
}
int IrGetPhi(const BineShaderIrOpaque* ir, uint32_t ir_block, uint32_t phi_idx,
             BineShaderPhiInfo* out_phi) {
    if (ir == nullptr || ir->ptr == nullptr || out_phi == nullptr ||
        ir_block >= ir->ptr->blocks.size() ||
        phi_idx >= ir->ptr->blocks[ir_block].phis.size()) {
        return 0;
    }
    const Ir::Phi& p = ir->ptr->blocks[ir_block].phis[phi_idx];
    out_phi->result = p.result;
    out_phi->var = p.var;
    out_phi->type = FromIrType(p.type);
    out_phi->uniform = p.uniform ? 1u : 0u;
    out_phi->reserved = 0u;
    out_phi->arg_begin = p.arg_begin;
    out_phi->arg_count = p.arg_count;
    out_phi->reserved1 = 0u;
    return 1;
}
int IrSetPhiIncomingAt(BineShaderIrHandle ir, uint32_t ir_block, uint32_t phi_idx,
                       uint32_t cfg_pred_slot, uint32_t value_id) {
    if (ir == nullptr || ir->ptr == nullptr || ir_block >= ir->ptr->blocks.size() ||
        phi_idx >= ir->ptr->blocks[ir_block].phis.size()) {
        return 0;
    }
    auto incoming = ir->ptr->MutableIncoming(ir->ptr->blocks[ir_block].phis[phi_idx]);
    if (cfg_pred_slot >= incoming.size()) {
        return 0;
    }
    incoming[cfg_pred_slot] = value_id;
    return 1;
}
uint32_t IrMemCount(const BineShaderIrOpaque* ir) {
    return (ir != nullptr && ir->ptr != nullptr) ? static_cast<uint32_t>(ir->ptr->mem.size()) : 0u;
}
int IrGetMem(const BineShaderIrOpaque* ir, uint32_t mem_idx, BineShaderMemInfo* out_mem) {
    if (ir == nullptr || ir->ptr == nullptr || out_mem == nullptr ||
        mem_idx >= ir->ptr->mem.size()) {
        return 0;
    }
    *out_mem = FromIrMemInfo(ir->ptr->mem[mem_idx]);
    if (mem_idx < ir->mem_resource_slots.size() &&
        ir->mem_resource_slots[mem_idx] != BINE_SHADER_NO_SLOT &&
        ir->mem_resource_slots[mem_idx] < 255u) {
        out_mem->resource_slot_plus1 = static_cast<uint8_t>(ir->mem_resource_slots[mem_idx] + 1u);
    }
    if (mem_idx < ir->mem_sampler_slots.size() &&
        ir->mem_sampler_slots[mem_idx] != BINE_SHADER_NO_SLOT &&
        ir->mem_sampler_slots[mem_idx] < 255u) {
        out_mem->sampler_slot_plus1 = static_cast<uint8_t>(ir->mem_sampler_slots[mem_idx] + 1u);
    }
    return 1;
}
const char* IrMemName(const BineShaderIrOpaque* ir, uint16_t name_idx) {
    if (ir == nullptr || ir->ptr == nullptr || name_idx >= ir->ptr->mem_names.size()) {
        return "?";
    }
    return ir->ptr->mem_names[name_idx].c_str();
}
uint32_t IrEliminateLocalBallots(BineShaderIrHandle ir) {
    if (ir == nullptr || ir->ptr == nullptr) {
        return 0u;
    }
    if (!V2EnvOff("BB_V2_SSA_OPT")) {
        Ir::OptimizeProgram(*ir->ptr);
    }
    if (V2EnvOn("BB_V2_LOCAL_PREDICATE") ||
        (!V2EnvOff("BB_V2_SSA_OPT") && !V2EnvOff("BB_V2_LOCAL_PREDICATE"))) {
        Ir::EliminateLocalBallots(*ir->ptr);
        if (!V2EnvOff("BB_V2_SSA_OPT")) {
            Ir::OptimizeProgram(*ir->ptr);
        }
    }
    return 1u;
}
uint32_t IrApplyIntegerInterpFix(BineShaderIrHandle ir) {
    if (ir == nullptr || ir->ptr == nullptr) {
        return 0u;
    }
    return Ir::ApplyIntegerInterpolationFix(*ir->ptr);
}
void IrDump(const BineShaderIrOpaque* ir, BineStrSinkFn sink, void* sink_ctx) {
    if (ir == nullptr || ir->ptr == nullptr || sink == nullptr) {
        return;
    }
    const std::string text = Ir::Dump(*ir->ptr);
    sink(sink_ctx, text.data(), static_cast<uint32_t>(text.size()));
}
uint32_t IrBlockSuccs(const BineShaderIrOpaque* ir, uint32_t ir_block, uint32_t* out_cfg_targets,
                      uint32_t cap) {
    if (ir == nullptr || ir->ptr == nullptr || ir_block >= ir->ptr->blocks.size()) {
        return 0u;
    }
    const auto& succ = ir->ptr->blocks[ir_block].succ;
    if (out_cfg_targets != nullptr && cap > 0u) {
        const uint32_t n = std::min<uint32_t>(cap, static_cast<uint32_t>(succ.size()));
        for (uint32_t i = 0; i < n; ++i) {
            out_cfg_targets[i] = succ[i].target;
        }
    }
    return static_cast<uint32_t>(succ.size());
}
BineShaderIrUsesHandle IrUsesBuild(const BineShaderIrOpaque* ir) {
    if (ir == nullptr || ir->ptr == nullptr) {
        return nullptr;
    }
    return new BineShaderIrUsesOpaque{Ir::BuildUses(*ir->ptr)};
}
void IrUsesDestroy(BineShaderIrUsesHandle uses) {
    delete uses;
}
uint32_t IrUsesForValue(const BineShaderIrUsesOpaque* uses, uint32_t val_id,
                        BineShaderIrUse* out_uses, uint32_t cap) {
    if (uses == nullptr) {
        return 0u;
    }
    const auto span = uses->index.UsesOf(val_id);
    if (out_uses != nullptr && cap > 0) {
        const uint32_t n = std::min<uint32_t>(cap, static_cast<uint32_t>(span.size()));
        for (uint32_t i = 0; i < n; ++i) {
            out_uses[i] = BineShaderIrUse{
                static_cast<uint8_t>(span[i].kind),
                {0, 0, 0},
                span[i].block,
                span[i].index,
                span[i].arg,
            };
        }
    }
    return static_cast<uint32_t>(span.size());
}
uint32_t IrUsesCount(const BineShaderIrUsesOpaque* uses, uint32_t val_id) {
    return uses != nullptr ? uses->index.Count(val_id) : 0u;
}

// ---- Plan wrappers ----
void AnalyzeMotionPlanAbi(const BineShaderIrOpaque* ir, const BineShaderResourceBinding* res,
                          uint32_t res_count, const uint32_t* node_slots,
                          uint32_t node_slot_count, uint32_t pos0_export_target,
                          BineShaderMotionPlan* out_plan) {
    if (out_plan == nullptr) {
        return;
    }
    *out_plan = {};
    if (ir == nullptr || ir->ptr == nullptr) {
        return;
    }
    std::vector<Core::ResourceBindingDesc> descs;
    descs.reserve(res_count);
    for (uint32_t i = 0; i < res_count; ++i) {
        descs.push_back(ToResourceBindingDesc(res[i]));
    }
    const Plan::MotionPlan mp = Plan::AnalyzeMotionPlan(
        *ir->ptr, descs, std::span<const u32>{node_slots, node_slot_count}, pos0_export_target);
    *out_plan = CoreAbi::FromMotionPlan(mp);
}

void AnalyzeUpscaleAbi(const BineShaderIrOpaque* ir, const BineShaderResourceBinding* res,
                       uint32_t res_count, const uint32_t* node_slots, uint32_t node_slot_count,
                       const uint32_t* node_sampler_slots, uint32_t node_sampler_count,
                       const BineShaderStageInterface* stage_iface,
                       BineShaderUpscaleHints* out_hints) {
    if (out_hints == nullptr) {
        return;
    }
    *out_hints = {};
    if (ir == nullptr || ir->ptr == nullptr || stage_iface == nullptr) {
        return;
    }
    std::vector<Core::ResourceBindingDesc> descs;
    descs.reserve(res_count);
    for (uint32_t i = 0; i < res_count; ++i) {
        descs.push_back(ToResourceBindingDesc(res[i]));
    }
    const Core::StageInterfaceDesc iface = ToStageInterfaceDesc(*stage_iface);
    const Plan::UpscaleHints hints = Plan::AnalyzeUpscale(
        *ir->ptr, descs, std::span<const u32>{node_slots, node_slot_count},
        std::span<const u32>{node_sampler_slots, node_sampler_count}, iface);
    *out_hints = CoreAbi::FromUpscaleHints(hints);
}

int AnalyzeWave64Abi(const BineShaderIrOpaque* ir, uint8_t stage, uint32_t flags,
                     uint32_t swizzle_nodes, uint32_t gds_uses, uint32_t shared_uses,
                     uint32_t export_nodes) {
    if (ir == nullptr || ir->ptr == nullptr) {
        return 1;
    }
    Plan::WavePlanOptions opts{};
    opts.allow_local_lane_masks = (flags & BINE_WAVE_PLAN_ALLOW_LOCAL_MASKS) != 0u;
    opts.selective_fragment_floor = (flags & BINE_WAVE_PLAN_SELECTIVE_FRAG_FLOOR) != 0u;
    opts.swizzle_nodes = swizzle_nodes;
    opts.gds_uses = gds_uses;
    opts.shared_uses = (flags & BINE_WAVE_PLAN_TESS_LDS_SAFE) != 0u ? 0u : shared_uses;
    opts.export_nodes = export_nodes;
    const auto core_stage = stage <= uint8_t(Core::ShaderStage::TessEval)
                                ? static_cast<Core::ShaderStage>(stage)
                                : Core::ShaderStage::Compute;
    return Plan::RequiresWave64(*ir->ptr, core_stage, opts) ? 1 : 0;
}

// ---- Sirit::Module C99 Ops ----
inline Sirit::Module* UnwrapMod(BineShaderSpvModuleHandle mod) noexcept {
    return reinterpret_cast<Sirit::Module*>(mod);
}
inline Sirit::Id ToId(uint32_t v) noexcept {
    return Sirit::Id{v};
}

uint32_t SpvModEmitOpId(BineShaderSpvModuleHandle mod_h, uint32_t spv_op, uint32_t result_type,
                        const uint32_t* words, uint32_t word_count) {
    Sirit::Module* m = UnwrapMod(mod_h);
    if (m == nullptr) {
        return 0u;
    }
    const Sirit::Id rt = ToId(result_type);
    const auto W = [&](uint32_t idx) -> uint32_t { return idx < word_count ? words[idx] : 0u; };
    const auto I = [&](uint32_t idx) -> Sirit::Id { return ToId(W(idx)); };
    switch (spv_op) {
    case BINE_SPV_EXT_ROUND_EVEN: return m->OpRoundEven(rt, I(0)).value;
    case BINE_SPV_EXT_FMAX: return m->OpFMax(rt, I(0), I(1)).value;
    case BINE_SPV_EXT_FCLAMP: return m->OpFClamp(rt, I(0), I(1), I(2)).value;
    case BINE_SPV_EXT_PACK_HALF_2X16: return m->OpPackHalf2x16(rt, I(0)).value;
    case BINE_SPV_EXT_UNPACK_HALF_2X16: return m->OpUnpackHalf2x16(rt, I(0)).value;
    case BINE_SPV_EXT_PACK_UNORM_2X16: return m->OpPackUnorm2x16(rt, I(0)).value;
    case BINE_SPV_EXT_UNPACK_UNORM_2X16: return m->OpUnpackUnorm2x16(rt, I(0)).value;
    case BINE_SPV_EXT_PACK_SNORM_2X16: return m->OpPackSnorm2x16(rt, I(0)).value;
    case BINE_SPV_EXT_UNPACK_SNORM_2X16: return m->OpUnpackSnorm2x16(rt, I(0)).value;
    case BINE_SPV_EXT_PACK_UNORM_4X8: return m->OpPackUnorm4x8(rt, I(0)).value;
    case BINE_SPV_EXT_UNPACK_UNORM_4X8: return m->OpUnpackUnorm4x8(rt, I(0)).value;
    case BINE_SPV_EXT_PACK_SNORM_4X8: return m->OpPackSnorm4x8(rt, I(0)).value;
    case BINE_SPV_EXT_UNPACK_SNORM_4X8: return m->OpUnpackSnorm4x8(rt, I(0)).value;
    case BINE_SPV_EXT_FIND_I_LSB: return m->OpFindILsb(rt, I(0)).value;
    case BINE_SPV_EXT_INTERPOLATE_AT_CENTROID: return m->OpInterpolateAtCentroid(rt, I(0)).value;
    case BINE_SPV_EXT_INTERPOLATE_AT_SAMPLE: return m->OpInterpolateAtSample(rt, I(0), I(1)).value;
    default: break;
    }
    switch (static_cast<spv::Op>(spv_op)) {
    case spv::Op::OpFunctionCall: {
        std::vector<Sirit::Id> args;
        for (uint32_t i = 1; i < word_count; ++i) {
            args.push_back(I(i));
        }
        return m->OpFunctionCall(rt, I(0), args).value;
    }
    case spv::Op::OpLoad: {
        if (word_count <= 1) {
            return m->OpLoad(rt, I(0)).value;
        }
        std::vector<Sirit::MemoryAccessLiteral> ma;
        ma.reserve(word_count - 1);
        ma.emplace_back(static_cast<spv::MemoryAccessMask>(W(1)));
        for (uint32_t i = 2; i < word_count; ++i) {
            ma.emplace_back(W(i));
        }
        return m->OpLoad(rt, I(0), ma).value;
    }
    case spv::Op::OpAccessChain: {
        std::vector<Sirit::Id> idx;
        for (uint32_t i = 1; i < word_count; ++i) {
            idx.push_back(I(i));
        }
        return m->OpAccessChain(rt, I(0), idx).value;
    }
    case spv::Op::OpCompositeExtract: {
        std::vector<Sirit::Literal> idx;
        for (uint32_t i = 1; i < word_count; ++i) {
            idx.emplace_back(W(i));
        }
        return m->OpCompositeExtract(rt, I(0), idx).value;
    }
    case spv::Op::OpCompositeConstruct: {
        std::vector<Sirit::Id> ids;
        for (uint32_t i = 0; i < word_count; ++i) {
            ids.push_back(I(i));
        }
        return m->OpCompositeConstruct(rt, ids).value;
    }
    case spv::Op::OpLogicalOr: return m->OpLogicalOr(rt, I(0), I(1)).value;
    case spv::Op::OpLogicalAnd: return m->OpLogicalAnd(rt, I(0), I(1)).value;
    case spv::Op::OpLogicalNot: return m->OpLogicalNot(rt, I(0)).value;
    case spv::Op::OpSelect: return m->OpSelect(rt, I(0), I(1), I(2)).value;
    case spv::Op::OpIEqual: return m->OpIEqual(rt, I(0), I(1)).value;
    case spv::Op::OpINotEqual: return m->OpINotEqual(rt, I(0), I(1)).value;
    case spv::Op::OpUGreaterThan: return m->OpUGreaterThan(rt, I(0), I(1)).value;
    case spv::Op::OpUGreaterThanEqual: return m->OpUGreaterThanEqual(rt, I(0), I(1)).value;
    case spv::Op::OpULessThan: return m->OpULessThan(rt, I(0), I(1)).value;
    case spv::Op::OpULessThanEqual: return m->OpULessThanEqual(rt, I(0), I(1)).value;
    case spv::Op::OpConvertFToU: return m->OpConvertFToU(rt, I(0)).value;
    case spv::Op::OpConvertFToS: return m->OpConvertFToS(rt, I(0)).value;
    case spv::Op::OpConvertSToF: return m->OpConvertSToF(rt, I(0)).value;
    case spv::Op::OpConvertUToF: return m->OpConvertUToF(rt, I(0)).value;
    case spv::Op::OpConvertUToPtr: return m->OpConvertUToPtr(rt, I(0)).value;
    case spv::Op::OpUConvert: return m->OpUConvert(rt, I(0)).value;
    case spv::Op::OpBitcast: return m->OpBitcast(rt, I(0)).value;
    case spv::Op::OpShiftRightLogical: return m->OpShiftRightLogical(rt, I(0), I(1)).value;
    case spv::Op::OpShiftRightArithmetic: return m->OpShiftRightArithmetic(rt, I(0), I(1)).value;
    case spv::Op::OpShiftLeftLogical: return m->OpShiftLeftLogical(rt, I(0), I(1)).value;
    case spv::Op::OpBitwiseOr: return m->OpBitwiseOr(rt, I(0), I(1)).value;
    case spv::Op::OpBitwiseXor: return m->OpBitwiseXor(rt, I(0), I(1)).value;
    case spv::Op::OpBitwiseAnd: return m->OpBitwiseAnd(rt, I(0), I(1)).value;
    case spv::Op::OpBitFieldInsert: return m->OpBitFieldInsert(rt, I(0), I(1), I(2), I(3)).value;
    case spv::Op::OpBitFieldSExtract: return m->OpBitFieldSExtract(rt, I(0), I(1), I(2)).value;
    case spv::Op::OpBitFieldUExtract: return m->OpBitFieldUExtract(rt, I(0), I(1), I(2)).value;
    case spv::Op::OpBitCount: return m->OpBitCount(rt, I(0)).value;
    case spv::Op::OpIAdd: return m->OpIAdd(rt, I(0), I(1)).value;
    case spv::Op::OpISub: return m->OpISub(rt, I(0), I(1)).value;
    case spv::Op::OpIMul: return m->OpIMul(rt, I(0), I(1)).value;
    case spv::Op::OpFMul: return m->OpFMul(rt, I(0), I(1)).value;
    case spv::Op::OpSMulExtended: return m->OpSMulExtended(rt, I(0), I(1)).value;
    case spv::Op::OpUMulExtended: return m->OpUMulExtended(rt, I(0), I(1)).value;
    case spv::Op::OpUDiv: return m->OpUDiv(rt, I(0), I(1)).value;
    case spv::Op::OpFDiv: return m->OpFDiv(rt, I(0), I(1)).value;
    case spv::Op::OpUMod: return m->OpUMod(rt, I(0), I(1)).value;
    case spv::Op::OpGroupNonUniformBroadcastFirst:
        return m->OpGroupNonUniformBroadcastFirst(rt, I(0), I(1)).value;
    case spv::Op::OpGroupNonUniformShuffle:
        return m->OpGroupNonUniformShuffle(rt, I(0), I(1), I(2)).value;
    case spv::Op::OpGroupNonUniformBallot:
        return m->OpGroupNonUniformBallot(rt, I(0), I(1)).value;
    case spv::Op::OpGroupNonUniformBallotBitCount:
        return m->OpGroupNonUniformBallotBitCount(
                   rt, I(0), static_cast<spv::GroupOperation>(W(1)), I(2))
            .value;
    case spv::Op::OpPhi: {
        std::vector<Sirit::Id> ops;
        ops.reserve(word_count);
        for (uint32_t i = 0; i < word_count; ++i) ops.push_back(I(i));
        return m->OpPhi(rt, ops).value;
    }
    case spv::Op::OpAtomicExchange: return m->OpAtomicExchange(rt, I(0), I(1), I(2), I(3)).value;
    case spv::Op::OpAtomicCompareExchange:
        return m->OpAtomicCompareExchange(rt, I(0), I(1), I(2), I(3), I(4), I(5)).value;
    case spv::Op::OpAtomicIIncrement: return m->OpAtomicIIncrement(rt, I(0), I(1), I(2)).value;
    case spv::Op::OpAtomicIDecrement: return m->OpAtomicIDecrement(rt, I(0), I(1), I(2)).value;
    case spv::Op::OpAtomicIAdd: return m->OpAtomicIAdd(rt, I(0), I(1), I(2), I(3)).value;
    case spv::Op::OpAtomicISub: return m->OpAtomicISub(rt, I(0), I(1), I(2), I(3)).value;
    case spv::Op::OpAtomicSMin: return m->OpAtomicSMin(rt, I(0), I(1), I(2), I(3)).value;
    case spv::Op::OpAtomicUMin: return m->OpAtomicUMin(rt, I(0), I(1), I(2), I(3)).value;
    case spv::Op::OpAtomicSMax: return m->OpAtomicSMax(rt, I(0), I(1), I(2), I(3)).value;
    case spv::Op::OpAtomicUMax: return m->OpAtomicUMax(rt, I(0), I(1), I(2), I(3)).value;
    case spv::Op::OpAtomicAnd: return m->OpAtomicAnd(rt, I(0), I(1), I(2), I(3)).value;
    case spv::Op::OpAtomicOr: return m->OpAtomicOr(rt, I(0), I(1), I(2), I(3)).value;
    case spv::Op::OpAtomicXor: return m->OpAtomicXor(rt, I(0), I(1), I(2), I(3)).value;
    default: return 0u;
    }
}

void SpvModEmitOpVoid(BineShaderSpvModuleHandle mod_h, uint32_t spv_op, const uint32_t* words,
                      uint32_t word_count) {
    Sirit::Module* m = UnwrapMod(mod_h);
    if (m == nullptr) {
        return;
    }
    const auto W = [&](uint32_t idx) -> uint32_t { return idx < word_count ? words[idx] : 0u; };
    const auto I = [&](uint32_t idx) -> Sirit::Id { return ToId(W(idx)); };
    switch (static_cast<spv::Op>(spv_op)) {
    case spv::Op::OpStore: {
        if (word_count <= 2) {
            m->OpStore(I(0), I(1));
        } else {
            std::vector<Sirit::MemoryAccessLiteral> ma;
            ma.reserve(word_count - 2);
            ma.emplace_back(static_cast<spv::MemoryAccessMask>(W(2)));
            for (uint32_t i = 3; i < word_count; ++i) {
                ma.emplace_back(W(i));
            }
            m->OpStore(I(0), I(1), ma);
        }
        break;
    }
    case spv::Op::OpBranch: m->OpBranch(I(0)); break;
    case spv::Op::OpBranchConditional:
        if (word_count >= 5) {
            m->OpBranchConditional(I(0), I(1), I(2), W(3), W(4));
        } else {
            m->OpBranchConditional(I(0), I(1), I(2));
        }
        break;
    case spv::Op::OpSelectionMerge:
        m->OpSelectionMerge(I(0), static_cast<spv::SelectionControlMask>(W(1)));
        break;
    case spv::Op::OpLoopMerge: {
        std::vector<Sirit::Id> lits;
        for (uint32_t i = 3; i < word_count; ++i) {
            lits.push_back(I(i));
        }
        m->OpLoopMerge(I(0), I(1), static_cast<spv::LoopControlMask>(W(2)), lits);
        break;
    }
    case spv::Op::OpReturnValue: m->OpReturnValue(I(0)); break;
    default: break;
    }
}

uint32_t SpvModOpFunction(BineShaderSpvModuleHandle m, uint32_t rt, uint32_t ctrl, uint32_t fty) {
    return m != nullptr
               ? UnwrapMod(m)
                     ->OpFunction(ToId(rt), static_cast<spv::FunctionControlMask>(ctrl), ToId(fty))
                     .value
               : 0u;
}
void SpvModOpFunctionEnd(BineShaderSpvModuleHandle m) {
    if (m != nullptr) {
        UnwrapMod(m)->OpFunctionEnd();
    }
}
uint32_t SpvModOpFunctionParameter(BineShaderSpvModuleHandle m, uint32_t rt) {
    return m != nullptr ? UnwrapMod(m)->OpFunctionParameter(ToId(rt)).value : 0u;
}
uint32_t SpvModOpLabel(BineShaderSpvModuleHandle m) {
    return m != nullptr ? UnwrapMod(m)->OpLabel().value : 0u;
}
uint32_t SpvModAddLabel(BineShaderSpvModuleHandle m, uint32_t lbl) {
    return m != nullptr ? UnwrapMod(m)->AddLabel(ToId(lbl)).value : 0u;
}
uint32_t SpvModAddGlobalVar(BineShaderSpvModuleHandle m, uint32_t rt, uint32_t sc, uint32_t init) {
    if (m == nullptr) {
        return 0u;
    }
    if (init != 0u) {
        return UnwrapMod(m)
            ->AddGlobalVariable(ToId(rt), static_cast<spv::StorageClass>(sc), ToId(init))
            .value;
    }
    return UnwrapMod(m)->AddGlobalVariable(ToId(rt), static_cast<spv::StorageClass>(sc)).value;
}
uint32_t SpvModAddLocalVar(BineShaderSpvModuleHandle m, uint32_t rt, uint32_t sc, uint32_t init) {
    if (m == nullptr) {
        return 0u;
    }
    if (init != 0u) {
        return UnwrapMod(m)
            ->AddLocalVariable(ToId(rt), static_cast<spv::StorageClass>(sc), ToId(init))
            .value;
    }
    return UnwrapMod(m)->AddLocalVariable(ToId(rt), static_cast<spv::StorageClass>(sc)).value;
}
void SpvModAddCapability(BineShaderSpvModuleHandle m, uint32_t cap) {
    if (m != nullptr) {
        UnwrapMod(m)->AddCapability(static_cast<spv::Capability>(cap));
    }
}
uint32_t SpvModDecorate(BineShaderSpvModuleHandle m, uint32_t target, uint32_t deco,
                        const uint32_t* lits, uint32_t count) {
    if (m == nullptr) {
        return 0u;
    }
    std::vector<Sirit::Literal> v;
    v.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        v.emplace_back(lits[i]);
    }
    return UnwrapMod(m)->Decorate(ToId(target), static_cast<spv::Decoration>(deco), v).value;
}
uint32_t SpvModMemberDecorate(BineShaderSpvModuleHandle m, uint32_t st, uint32_t member,
                              uint32_t deco, const uint32_t* lits, uint32_t count) {
    if (m == nullptr) {
        return 0u;
    }
    std::vector<Sirit::Literal> v;
    v.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        v.emplace_back(lits[i]);
    }
    return UnwrapMod(m)
        ->MemberDecorate(ToId(st), member, static_cast<spv::Decoration>(deco), v)
        .value;
}
uint32_t SpvModName(BineShaderSpvModuleHandle m, uint32_t target, const char* name) {
    if (m == nullptr) {
        return 0u;
    }
    return UnwrapMod(m)->Name(ToId(target), name != nullptr ? name : "").value;
}
uint32_t SpvModTypeStruct(BineShaderSpvModuleHandle m, const uint32_t* members, uint32_t count) {
    if (m == nullptr) {
        return 0u;
    }
    std::vector<Sirit::Id> v(count);
    for (uint32_t i = 0; i < count; ++i) {
        v[i] = ToId(members[i]);
    }
    return UnwrapMod(m)->TypeStruct(v).value;
}
uint32_t SpvModTypeArray(BineShaderSpvModuleHandle m, uint32_t elem, uint32_t len) {
    return m != nullptr ? UnwrapMod(m)->TypeArray(ToId(elem), ToId(len)).value : 0u;
}
uint32_t SpvModTypeRuntimeArray(BineShaderSpvModuleHandle m, uint32_t elem) {
    return m != nullptr ? UnwrapMod(m)->TypeRuntimeArray(ToId(elem)).value : 0u;
}
uint32_t SpvModTypeFunction(BineShaderSpvModuleHandle m, uint32_t ret, const uint32_t* args,
                            uint32_t count) {
    if (m == nullptr) {
        return 0u;
    }
    std::vector<Sirit::Id> v(count);
    for (uint32_t i = 0; i < count; ++i) {
        v[i] = ToId(args[i]);
    }
    return UnwrapMod(m)->TypeFunction(ToId(ret), v).value;
}
uint32_t SpvModTypeSampler(BineShaderSpvModuleHandle m) {
    return m != nullptr ? UnwrapMod(m)->TypeSampler().value : 0u;
}
uint32_t SpvModConstComposite(BineShaderSpvModuleHandle m, uint32_t rt, const uint32_t* c,
                              uint32_t count) {
    if (m == nullptr) {
        return 0u;
    }
    std::vector<Sirit::Id> v(count);
    for (uint32_t i = 0; i < count; ++i) {
        v[i] = ToId(c[i]);
    }
    return UnwrapMod(m)->ConstantComposite(ToId(rt), v).value;
}

const BineSpirvModuleOps kSpvModuleOps{
    static_cast<uint32_t>(sizeof(BineSpirvModuleOps)),
    BINE_SHADER_FRONTEND_ABI_VERSION,
    &SpvModEmitOpId,
    &SpvModEmitOpVoid,
    &SpvModOpFunction,
    &SpvModOpFunctionEnd,
    &SpvModOpFunctionParameter,
    &SpvModOpLabel,
    &SpvModAddLabel,
    &SpvModAddGlobalVar,
    &SpvModAddLocalVar,
    &SpvModAddCapability,
    &SpvModDecorate,
    &SpvModMemberDecorate,
    &SpvModName,
    &SpvModTypeStruct,
    &SpvModTypeArray,
    &SpvModTypeRuntimeArray,
    &SpvModTypeFunction,
    &SpvModTypeSampler,
    &SpvModConstComposite,
};

// ---- Spirv::Builder C99 Ops ----
inline Spirv::Builder* UnwrapBuilder(BineShaderSpvBuilderHandle b) noexcept {
    return reinterpret_cast<Spirv::Builder*>(b);
}
struct BuilderInstRef {
    Ir::Inst inst;
    Ir::MemInfo mem;
};
BuilderInstRef MakeBuilderInstRef(const Spirv::Builder& b, const BineShaderInstInfo* i,
                                  const BineShaderMemInfo* m) noexcept {
    BuilderInstRef r{};
    if (i != nullptr) {
        r.inst.op = static_cast<Ir::Op>(i->op);
        r.inst.type = ToIrType(i->type);
        r.inst.uniform = i->uniform != 0;
        r.inst.flags = i->flags;
        r.inst.imm = i->imm;
        r.inst.pc = i->pc;
        r.inst.result = i->result;
        r.inst.arg_begin = i->arg_begin;
        r.inst.arg_count = i->arg_count;
        r.inst.args = Ir::ArgView{&b.Program().arg_pool, i->arg_begin, i->arg_count};
    }
    if (m != nullptr) {
        r.mem = ToIrMemInfo(*m);
    }
    return r;
}

BineShaderSpvModuleHandle SpvBGetModule(BineShaderSpvBuilderHandle b) {
    return reinterpret_cast<BineShaderSpvModuleHandle>(&UnwrapBuilder(b)->Module());
}
uint32_t SpvBCurrentLabel(BineShaderSpvBuilderHandle b) {
    return UnwrapBuilder(b)->CurrentLabel().value;
}
void SpvBAddLabel(BineShaderSpvBuilderHandle b, uint32_t lbl) {
    UnwrapBuilder(b)->AddLabel(ToId(lbl));
}
void SpvBAddInterface(BineShaderSpvBuilderHandle b, uint32_t var) {
    UnwrapBuilder(b)->AddInterface(ToId(var));
}
int SpvBFail(BineShaderSpvBuilderHandle b, const char* reason, const char* detail) {
    return UnwrapBuilder(b)->Fail(reason != nullptr ? reason : "",
                                  detail != nullptr ? detail : "")
               ? 1
               : 0;
}
int SpvBHasFailed(BineShaderSpvBuilderHandle b) {
    return UnwrapBuilder(b)->HasFailed() ? 1 : 0;
}
uint32_t SpvBCurrentBlock(BineShaderSpvBuilderHandle b) {
    return UnwrapBuilder(b)->CurrentBlock();
}
void SpvBSetBlockExitLabel(BineShaderSpvBuilderHandle b, uint32_t ir_block, uint32_t lbl) {
    UnwrapBuilder(b)->SetBlockExitLabel(ir_block, ToId(lbl));
}
void SpvBSetEntryLabel(BineShaderSpvBuilderHandle b, uint32_t lbl) {
    UnwrapBuilder(b)->SetEntryLabel(ToId(lbl));
}
uint64_t SpvBLabelEpoch(BineShaderSpvBuilderHandle b) {
    return UnwrapBuilder(b)->LabelEpoch();
}
uint32_t SpvBPushDataVar(BineShaderSpvBuilderHandle b) {
    return UnwrapBuilder(b)->PushDataVar().value;
}
void SpvBSetPushDataVar(BineShaderSpvBuilderHandle b, uint32_t id) {
    UnwrapBuilder(b)->SetPushDataVar(ToId(id));
}
uint32_t SpvBBasicType(BineShaderSpvBuilderHandle b, uint32_t basic) {
    return UnwrapBuilder(b)->T(static_cast<Spirv::Basic>(basic)).value;
}
uint32_t SpvBVecType(BineShaderSpvBuilderHandle b, uint32_t comp, uint32_t cnt) {
    return UnwrapBuilder(b)->Vec(ToId(comp), cnt).value;
}
uint32_t SpvBPtrType(BineShaderSpvBuilderHandle b, uint32_t sc, uint32_t ty) {
    return UnwrapBuilder(b)->Ptr(static_cast<spv::StorageClass>(sc), ToId(ty)).value;
}
uint32_t SpvBTypeOf(BineShaderSpvBuilderHandle b, uint32_t ir_type) {
    return UnwrapBuilder(b)->TypeOf(ToIrType(ir_type)).value;
}
uint32_t SpvBUndef(BineShaderSpvBuilderHandle b, uint32_t ty) {
    return UnwrapBuilder(b)->Undef(ToId(ty)).value;
}
uint32_t SpvBConstInt(BineShaderSpvBuilderHandle b, uint32_t ty, uint64_t bits) {
    return UnwrapBuilder(b)->ConstInt(ToId(ty), bits).value;
}
uint32_t SpvBConstU32(BineShaderSpvBuilderHandle b, uint32_t v) {
    return UnwrapBuilder(b)->ConstU32(v).value;
}
uint32_t SpvBConstU64(BineShaderSpvBuilderHandle b, uint64_t v) {
    return UnwrapBuilder(b)->ConstU64(v).value;
}
uint32_t SpvBConstBool(BineShaderSpvBuilderHandle b, int v) {
    return UnwrapBuilder(b)->ConstBool(v != 0).value;
}
uint32_t SpvBConstF32(BineShaderSpvBuilderHandle b, float v) {
    return UnwrapBuilder(b)->ConstF32(v).value;
}
uint32_t SpvBAddU32(BineShaderSpvBuilderHandle b, uint32_t l, uint32_t r) {
    return UnwrapBuilder(b)->AddU32(ToId(l), ToId(r)).value;
}
uint32_t SpvBMulU32(BineShaderSpvBuilderHandle b, uint32_t l, uint32_t r) {
    return UnwrapBuilder(b)->MulU32(ToId(l), ToId(r)).value;
}
int SpvBWordConst(BineShaderSpvBuilderHandle b, uint32_t val, uint32_t* out_bits) {
    u32 tmp = 0;
    const bool ok = UnwrapBuilder(b)->WordConstant(ToId(val), tmp);
    if (out_bits != nullptr) {
        *out_bits = tmp;
    }
    return ok ? 1 : 0;
}
int SpvBConstOf(BineShaderSpvBuilderHandle b, uint32_t val, uint64_t* out_bits,
                uint32_t* out_width) {
    u64 bits = 0;
    u32 width = 0;
    const bool ok = UnwrapBuilder(b)->ConstantOf(ToId(val), bits, width);
    if (out_bits != nullptr) {
        *out_bits = bits;
    }
    if (out_width != nullptr) {
        *out_width = width;
    }
    return ok ? 1 : 0;
}
uint32_t SpvBAs(BineShaderSpvBuilderHandle b, uint32_t val, uint32_t ty) {
    return UnwrapBuilder(b)->As(ToId(val), ToId(ty)).value;
}
uint32_t SpvBNoteType(BineShaderSpvBuilderHandle b, uint32_t val, uint32_t ty) {
    return UnwrapBuilder(b)->NoteType(ToId(val), ToId(ty)).value;
}
uint32_t SpvBSpvTypeOf(BineShaderSpvBuilderHandle b, uint32_t val) {
    return UnwrapBuilder(b)->SpvTypeOf(ToId(val)).value;
}
uint32_t SpvBAsU32(BineShaderSpvBuilderHandle b, uint32_t v) {
    return UnwrapBuilder(b)->AsU32(ToId(v)).value;
}
uint32_t SpvBAsI32(BineShaderSpvBuilderHandle b, uint32_t v) {
    return UnwrapBuilder(b)->AsI32(ToId(v)).value;
}
uint32_t SpvBAsU64(BineShaderSpvBuilderHandle b, uint32_t v) {
    return UnwrapBuilder(b)->AsU64(ToId(v)).value;
}
uint32_t SpvBAsF32(BineShaderSpvBuilderHandle b, uint32_t v) {
    return UnwrapBuilder(b)->AsF32(ToId(v)).value;
}
uint32_t SpvBBoolToU32(BineShaderSpvBuilderHandle b, uint32_t v) {
    return UnwrapBuilder(b)->BoolToU32(ToId(v)).value;
}
uint32_t SpvBU32ToBool(BineShaderSpvBuilderHandle b, uint32_t v) {
    return UnwrapBuilder(b)->U32ToBool(ToId(v)).value;
}
uint32_t SpvBValue(BineShaderSpvBuilderHandle b, uint32_t id) {
    return UnwrapBuilder(b)->Value(id).value;
}
uint32_t SpvBValueOrUndef(BineShaderSpvBuilderHandle b, uint32_t id) {
    return UnwrapBuilder(b)->ValueOrUndef(id).value;
}
void SpvBSetValue(BineShaderSpvBuilderHandle b, uint32_t id, uint32_t spv, uint32_t ty) {
    UnwrapBuilder(b)->SetValue(id, ToId(spv), ToId(ty));
}
int SpvBValueReady(BineShaderSpvBuilderHandle b, uint32_t id) {
    return UnwrapBuilder(b)->ValueReady(id) ? 1 : 0;
}
uint32_t SpvBCachedValue(BineShaderSpvBuilderHandle b, uint32_t id) {
    return UnwrapBuilder(b)->CachedValue(id).value;
}
int SpvBEntryReachesLiveInst(BineShaderSpvBuilderHandle b, uint32_t entry_id) {
    return UnwrapBuilder(b)->EntryReachesLiveInst(entry_id) ? 1 : 0;
}
uint32_t SpvBMemSlot(BineShaderSpvBuilderHandle b, uint32_t inst_imm) {
    Ir::Inst tmp{};
    tmp.imm = inst_imm;
    return UnwrapBuilder(b)->MemSlot(tmp);
}
uint32_t SpvBMemResults(BineShaderSpvBuilderHandle b, uint32_t mem_index, uint32_t* out_ids,
                        uint32_t cap) {
    const auto res = UnwrapBuilder(b)->MemResults(mem_index);
    if (out_ids != nullptr && cap > 0) {
        const uint32_t n = std::min<uint32_t>(cap, static_cast<uint32_t>(res.size()));
        std::memcpy(out_ids, res.data(), n * sizeof(uint32_t));
    }
    return static_cast<uint32_t>(res.size());
}
int SpvBEmitScalarLoad(BineShaderSpvBuilderHandle b, const BineShaderInstInfo* inst,
                       const BineShaderMemInfo* mem) {
    Spirv::Builder* ub = UnwrapBuilder(b);
    const BuilderInstRef r = MakeBuilderInstRef(*ub, inst, mem);
    return ub->EmitScalarLoad(r.inst, r.mem) ? 1 : 0;
}
uint32_t SpvBLoadWord(BineShaderSpvBuilderHandle b, const BineShaderInstInfo* inst,
                      const BineShaderMemInfo* mem, uint32_t byte_address) {
    Spirv::Builder* ub = UnwrapBuilder(b);
    const BuilderInstRef r = MakeBuilderInstRef(*ub, inst, mem);
    return ub->LoadWord(r.inst, r.mem, ToId(byte_address)).value;
}
uint32_t SpvBBufferAddress(BineShaderSpvBuilderHandle b, const BineShaderInstInfo* inst,
                           const BineShaderMemInfo* mem) {
    Spirv::Builder* ub = UnwrapBuilder(b);
    const BuilderInstRef r = MakeBuilderInstRef(*ub, inst, mem);
    return ub->BufferAddress(r.inst, r.mem).value;
}
uint32_t SpvBNodeBufferOffset(BineShaderSpvBuilderHandle b, const BineShaderInstInfo* inst) {
    Spirv::Builder* ub = UnwrapBuilder(b);
    const BuilderInstRef r = MakeBuilderInstRef(*ub, inst, nullptr);
    return ub->NodeBufferOffset(r.inst).value;
}
uint32_t SpvBLoadSubDword(BineShaderSpvBuilderHandle b, const BineShaderInstInfo* inst,
                          const BineShaderMemInfo* mem, uint32_t byte_address, uint32_t bytes) {
    Spirv::Builder* ub = UnwrapBuilder(b);
    const BuilderInstRef r = MakeBuilderInstRef(*ub, inst, mem);
    return ub->LoadSubDword(r.inst, r.mem, ToId(byte_address), bytes).value;
}
int SpvBStoreBufferDword(BineShaderSpvBuilderHandle b, const BineShaderInstInfo* inst,
                         const BineShaderMemInfo* mem, uint32_t byte_address, uint32_t val) {
    Spirv::Builder* ub = UnwrapBuilder(b);
    const BuilderInstRef r = MakeBuilderInstRef(*ub, inst, mem);
    return ub->StoreBufferDword(r.inst, r.mem, ToId(byte_address), ToId(val)) ? 1 : 0;
}
int SpvBStoreSubDword(BineShaderSpvBuilderHandle b, const BineShaderInstInfo* inst,
                      const BineShaderMemInfo* mem, uint32_t byte_address, uint32_t bytes,
                      uint32_t val) {
    Spirv::Builder* ub = UnwrapBuilder(b);
    const BuilderInstRef r = MakeBuilderInstRef(*ub, inst, mem);
    return ub->StoreSubDword(r.inst, r.mem, ToId(byte_address), bytes, ToId(val)) ? 1 : 0;
}
int SpvBBeginExecGuard(BineShaderSpvBuilderHandle b, const BineShaderInstInfo* inst,
                       const BineShaderMemInfo* mem, uint32_t* out_merge, uint32_t* out_body,
                       uint32_t* out_from) {
    Spirv::Builder* ub = UnwrapBuilder(b);
    const BuilderInstRef r = MakeBuilderInstRef(*ub, inst, mem);
    Sirit::Id merge{}, body{}, from{};
    const bool ok = ub->BeginExecGuard(r.inst, r.mem, merge, out_body ? &body : nullptr,
                                       out_from ? &from : nullptr);
    if (out_merge) *out_merge = merge.value;
    if (out_body) *out_body = body.value;
    if (out_from) *out_from = from.value;
    return ok ? 1 : 0;
}
int SpvBBeginStoreGuard(BineShaderSpvBuilderHandle b, const BineShaderInstInfo* inst,
                        const BineShaderMemInfo* mem, uint32_t extra_cond, uint32_t* out_merge,
                        uint32_t* out_body, uint32_t* out_from) {
    Spirv::Builder* ub = UnwrapBuilder(b);
    const BuilderInstRef r = MakeBuilderInstRef(*ub, inst, mem);
    Sirit::Id merge{}, body{}, from{};
    const bool ok = ub->BeginStoreGuard(r.inst, r.mem, ToId(extra_cond), merge,
                                        out_body ? &body : nullptr, out_from ? &from : nullptr);
    if (out_merge) *out_merge = merge.value;
    if (out_body) *out_body = body.value;
    if (out_from) *out_from = from.value;
    return ok ? 1 : 0;
}
void SpvBEndExecGuard(BineShaderSpvBuilderHandle b, uint32_t merge) {
    UnwrapBuilder(b)->EndExecGuard(ToId(merge));
}
uint32_t SpvBEndExecGuardValue(BineShaderSpvBuilderHandle b, uint32_t merge, uint32_t body,
                               uint32_t from, uint32_t val) {
    return UnwrapBuilder(b)->EndExecGuardValue(ToId(merge), ToId(body), ToId(from), ToId(val)).value;
}
uint32_t SpvBReadComponentConv(BineShaderSpvBuilderHandle b, uint32_t val, uint32_t conv) {
    return UnwrapBuilder(b)
        ->ReadComponentConversion(ToId(val), static_cast<Core::NumberConversion>(conv))
        .value;
}
uint32_t SpvBWriteComponentConv(BineShaderSpvBuilderHandle b, uint32_t val, uint32_t conv) {
    return UnwrapBuilder(b)
        ->WriteComponentConversion(ToId(val), static_cast<Core::NumberConversion>(conv))
        .value;
}
uint32_t SpvBUfloatToF32(BineShaderSpvBuilderHandle b, uint32_t m, uint32_t bits) {
    return UnwrapBuilder(b)->UfloatToF32(m, ToId(bits)).value;
}
uint32_t SpvBF32ToUfloat(BineShaderSpvBuilderHandle b, uint32_t m, uint32_t val) {
    return UnwrapBuilder(b)->F32ToUfloat(m, ToId(val)).value;
}
uint32_t SpvBBufferStruct(BineShaderSpvBuilderHandle b) {
    return UnwrapBuilder(b)->BufferStruct().value;
}
uint32_t SpvBBufferVar(BineShaderSpvBuilderHandle b, uint32_t slot) {
    return UnwrapBuilder(b)->BufferVar(slot).value;
}
uint32_t SpvBConstantVar(BineShaderSpvBuilderHandle b, uint32_t root) {
    return UnwrapBuilder(b)->ConstantVar(root).value;
}
uint32_t SpvBFallbackImage(BineShaderSpvBuilderHandle b, uint32_t root) {
    return UnwrapBuilder(b)->FallbackImage(root).value;
}
uint32_t SpvBFallbackSampler(BineShaderSpvBuilderHandle b, uint32_t root) {
    return UnwrapBuilder(b)->FallbackSampler(root).value;
}
uint32_t SpvBDescriptorRoot(BineShaderSpvBuilderHandle b, const BineShaderInstInfo* inst,
                            const BineShaderMemInfo* mem) {
    Spirv::Builder* ub = UnwrapBuilder(b);
    const BuilderInstRef r = MakeBuilderInstRef(*ub, inst, mem);
    return ub->DescriptorRoot(r.inst, r.mem);
}
uint32_t SpvBUserDataWord(BineShaderSpvBuilderHandle b, uint32_t index) {
    return UnwrapBuilder(b)->UserDataWord(index).value;
}
uint32_t SpvBBindlessImageArray(BineShaderSpvBuilderHandle b, uint32_t kind, uint32_t elem) {
    return UnwrapBuilder(b)
        ->BindlessImageArray(static_cast<Core::BindlessImageClass>(kind), ToId(elem))
        .value;
}
uint32_t SpvBBindlessSamplerArray(BineShaderSpvBuilderHandle b, uint32_t elem) {
    return UnwrapBuilder(b)->BindlessSamplerArray(ToId(elem)).value;
}
uint32_t SpvBResourceImageType(BineShaderSpvBuilderHandle b, uint32_t slot) {
    Spirv::Builder* ub = UnwrapBuilder(b);
    const Core::ResourceBindingDesc* res = ub->ResourceAt(slot);
    return res != nullptr ? ub->ImageType(*res).value : 0u;
}
uint32_t SpvBVertexBuiltin(BineShaderSpvBuilderHandle b, uint32_t builtin) {
    return UnwrapBuilder(b)->VertexBuiltin(static_cast<spv::BuiltIn>(builtin)).value;
}
uint32_t SpvBFragmentBuiltin(BineShaderSpvBuilderHandle b, uint32_t builtin, uint32_t ty) {
    return UnwrapBuilder(b)->FragmentBuiltin(static_cast<spv::BuiltIn>(builtin), ToId(ty)).value;
}
uint32_t SpvBFragCoordComponent(BineShaderSpvBuilderHandle b, uint32_t comp) {
    return UnwrapBuilder(b)->FragCoordComponent(comp).value;
}
uint32_t SpvBComputeBuiltin(BineShaderSpvBuilderHandle b, uint32_t builtin, uint32_t comp) {
    return UnwrapBuilder(b)->ComputeBuiltin(static_cast<spv::BuiltIn>(builtin), comp).value;
}
uint32_t SpvBPositionOutput(BineShaderSpvBuilderHandle b) {
    return UnwrapBuilder(b)->PositionOutput().value;
}
uint32_t SpvBVertexOutput(BineShaderSpvBuilderHandle b, uint32_t loc) {
    return UnwrapBuilder(b)->VertexOutput(loc).value;
}
uint32_t SpvBVertexAttrComp(BineShaderSpvBuilderHandle b, uint32_t loc, uint32_t comp) {
    Spirv::Builder* ub = UnwrapBuilder(b);
    if (loc < ub->StageInterface().inputs.size()) {
        return ub->VertexAttributeComponent(ub->StageInterface().inputs[loc], comp).value;
    }
    return 0u;
}
void SpvBWriteComponent(BineShaderSpvBuilderHandle b, uint32_t var, uint32_t comp, uint32_t val) {
    UnwrapBuilder(b)->WriteComponent(ToId(var), comp, ToId(val));
}
void SpvBWriteScalar(BineShaderSpvBuilderHandle b, uint32_t var, uint32_t val) {
    UnwrapBuilder(b)->WriteScalar(ToId(var), ToId(val));
}
uint32_t SpvBTessCoordVar(BineShaderSpvBuilderHandle b) {
    return UnwrapBuilder(b)->TessCoordVar().value;
}
uint32_t SpvBTessPrimIdVar(BineShaderSpvBuilderHandle b) {
    return UnwrapBuilder(b)->TessPrimitiveIdVar().value;
}
uint32_t SpvBTessInvocIdVar(BineShaderSpvBuilderHandle b) {
    return UnwrapBuilder(b)->TessInvocationIdVar().value;
}
uint32_t SpvBTessInputVar(BineShaderSpvBuilderHandle b) {
    return UnwrapBuilder(b)->TessInputVar().value;
}
uint32_t SpvBTessOutputVar(BineShaderSpvBuilderHandle b) {
    return UnwrapBuilder(b)->TessOutputVar().value;
}
uint32_t SpvBTessPatchVar(BineShaderSpvBuilderHandle b, uint32_t attr, int output) {
    return UnwrapBuilder(b)->TessPatchVar(attr, output != 0).value;
}
uint32_t SpvBTessLevelOuterVar(BineShaderSpvBuilderHandle b) {
    return UnwrapBuilder(b)->TessLevelOuterVar().value;
}
uint32_t SpvBTessLevelInnerVar(BineShaderSpvBuilderHandle b) {
    return UnwrapBuilder(b)->TessLevelInnerVar().value;
}
uint32_t SpvBGeomInputComp(BineShaderSpvBuilderHandle b, uint32_t loc, uint32_t vtx,
                           uint32_t comp) {
    return UnwrapBuilder(b)->GeometryInputComponent(loc, ToId(vtx), comp).value;
}
uint32_t SpvBGeomPosition(BineShaderSpvBuilderHandle b, uint32_t vtx, uint32_t comp) {
    return UnwrapBuilder(b)->GeometryPosition(ToId(vtx), comp).value;
}
int SpvBSplitComputeWave(BineShaderSpvBuilderHandle b) {
    return UnwrapBuilder(b)->SplitComputeWave() ? 1 : 0;
}
uint32_t SpvBSubgroupLane(BineShaderSpvBuilderHandle b) {
    return UnwrapBuilder(b)->SubgroupLane().value;
}
uint32_t SpvBBallotMask(BineShaderSpvBuilderHandle b, uint32_t pred) {
    return UnwrapBuilder(b)->BallotMask(ToId(pred)).value;
}
uint32_t SpvBWaveShuffle(BineShaderSpvBuilderHandle b, uint32_t val, uint32_t lane) {
    return UnwrapBuilder(b)->WaveShuffle(ToId(val), ToId(lane)).value;
}
uint32_t SpvBWaveBallot(BineShaderSpvBuilderHandle b, uint32_t pred) {
    return UnwrapBuilder(b)->WaveBallot(ToId(pred)).value;
}
uint32_t SpvBLaneBit(BineShaderSpvBuilderHandle b, uint32_t mask_val) {
    return UnwrapBuilder(b)->LaneBit(mask_val).value;
}

const BineSpirvBuilderOps kSpvBuilderOps{
    static_cast<uint32_t>(sizeof(BineSpirvBuilderOps)),
    BINE_SHADER_FRONTEND_ABI_VERSION,
    &SpvBGetModule,
    &SpvBCurrentLabel,
    &SpvBAddLabel,
    &SpvBAddInterface,
    &SpvBFail,
    &SpvBHasFailed,
    &SpvBCurrentBlock,
    &SpvBSetBlockExitLabel,
    &SpvBSetEntryLabel,
    &SpvBLabelEpoch,
    &SpvBPushDataVar,
    &SpvBSetPushDataVar,
    &SpvBBasicType,
    &SpvBVecType,
    &SpvBPtrType,
    &SpvBTypeOf,
    &SpvBUndef,
    &SpvBConstInt,
    &SpvBConstU32,
    &SpvBConstU64,
    &SpvBConstBool,
    &SpvBConstF32,
    &SpvBAddU32,
    &SpvBMulU32,
    &SpvBWordConst,
    &SpvBConstOf,
    &SpvBAs,
    &SpvBNoteType,
    &SpvBSpvTypeOf,
    &SpvBAsU32,
    &SpvBAsI32,
    &SpvBAsU64,
    &SpvBAsF32,
    &SpvBBoolToU32,
    &SpvBU32ToBool,
    &SpvBValue,
    &SpvBValueOrUndef,
    &SpvBSetValue,
    &SpvBValueReady,
    &SpvBCachedValue,
    &SpvBEntryReachesLiveInst,
    &SpvBMemSlot,
    &SpvBMemResults,
    &SpvBEmitScalarLoad,
    &SpvBLoadWord,
    &SpvBBufferAddress,
    &SpvBNodeBufferOffset,
    &SpvBLoadSubDword,
    &SpvBStoreBufferDword,
    &SpvBStoreSubDword,
    &SpvBBeginExecGuard,
    &SpvBBeginStoreGuard,
    &SpvBEndExecGuard,
    &SpvBEndExecGuardValue,
    &SpvBReadComponentConv,
    &SpvBWriteComponentConv,
    &SpvBUfloatToF32,
    &SpvBF32ToUfloat,
    &SpvBBufferStruct,
    &SpvBBufferVar,
    &SpvBConstantVar,
    &SpvBFallbackImage,
    &SpvBFallbackSampler,
    &SpvBDescriptorRoot,
    &SpvBUserDataWord,
    &SpvBBindlessImageArray,
    &SpvBBindlessSamplerArray,
    &SpvBResourceImageType,
    &SpvBVertexBuiltin,
    &SpvBFragmentBuiltin,
    &SpvBFragCoordComponent,
    &SpvBComputeBuiltin,
    &SpvBPositionOutput,
    &SpvBVertexOutput,
    &SpvBVertexAttrComp,
    &SpvBWriteComponent,
    &SpvBWriteScalar,
    &SpvBTessCoordVar,
    &SpvBTessPrimIdVar,
    &SpvBTessInvocIdVar,
    &SpvBTessInputVar,
    &SpvBTessOutputVar,
    &SpvBTessPatchVar,
    &SpvBTessLevelOuterVar,
    &SpvBTessLevelInnerVar,
    &SpvBGeomInputComp,
    &SpvBGeomPosition,
    &SpvBSplitComputeWave,
    &SpvBSubgroupLane,
    &SpvBBallotMask,
    &SpvBWaveShuffle,
    &SpvBWaveBallot,
    &SpvBLaneBit,
};

// ---- Bridge Core::ISpirvCustomMemoryEmitter -> BineSpirvCustomEmitterVtable ----
class CAbiCustomEmitter final : public Core::ISpirvCustomMemoryEmitter {
public:
    CAbiCustomEmitter(const BineSpirvCustomEmitterVtable* vt, void* ctx) noexcept
        : vt_{vt}, ctx_{ctx} {}

    bool CheckPreconditions(Spirv::Builder& builder) override {
        return vt_->check_preconditions != nullptr
                   ? vt_->check_preconditions(ctx_, Handle(builder)) != 0
                   : true;
    }
    bool RequiresPhysicalStorageBuffer() const noexcept override {
        return vt_->requires_physical_storage_buffer != nullptr &&
               vt_->requires_physical_storage_buffer(ctx_) != 0;
    }
    bool RequiresInlineLoopControl() const noexcept override {
        return vt_->requires_inline_loop_control != nullptr &&
               vt_->requires_inline_loop_control(ctx_) != 0;
    }
    bool CheckProgramSupported(Spirv::Builder& builder) override {
        return vt_->check_program_supported != nullptr
                   ? vt_->check_program_supported(ctx_, Handle(builder)) != 0
                   : true;
    }
    void PrepareModule(Spirv::Builder& builder) override {
        if (vt_->prepare_module != nullptr) {
            vt_->prepare_module(ctx_, Handle(builder));
        }
    }
    void DeclareFunctions(Spirv::Builder& builder) override {
        if (vt_->declare_functions != nullptr) {
            vt_->declare_functions(ctx_, Handle(builder));
        }
    }
    void DeclareEntryLocals(Spirv::Builder& builder) override {
        if (vt_->declare_entry_locals != nullptr) {
            vt_->declare_entry_locals(ctx_, Handle(builder));
        }
    }
    void EmitEntryPrologue(Spirv::Builder& builder) override {
        if (vt_->emit_entry_prologue != nullptr) {
            vt_->emit_entry_prologue(ctx_, Handle(builder));
        }
    }
    bool EmitStagePrologue(Spirv::Builder& builder) override {
        return vt_->emit_stage_prologue != nullptr
                   ? vt_->emit_stage_prologue(ctx_, Handle(builder)) != 0
                   : true;
    }
    void EmitExecutionModes(Spirv::Builder& builder) override {
        if (vt_->emit_execution_modes != nullptr) {
            vt_->emit_execution_modes(ctx_, Handle(builder));
        }
    }
    bool IsLoweredStageInst(const Spirv::Builder& builder, const Ir::Inst& inst,
                            const Ir::MemInfo& mem) const override {
        if (vt_->is_lowered_stage_inst == nullptr) {
            return false;
        }
        const auto ci = FromIrInst(inst);
        const auto cm = FromIrMemInfo(mem);
        return vt_->is_lowered_stage_inst(
                   ctx_,
                   reinterpret_cast<BineShaderSpvBuilderHandle>(const_cast<Spirv::Builder*>(&builder)),
                   &ci, &cm) != 0;
    }
    bool CheckMemorySupported(Spirv::Builder& builder, const Ir::Inst& inst, const Ir::MemInfo& mem,
                              bool& handled) override {
        if (vt_->check_memory_supported == nullptr) {
            handled = false;
            return true;
        }
        const auto ci = FromIrInst(inst);
        const auto cm = FromIrMemInfo(mem);
        int h = 0;
        const int ok = vt_->check_memory_supported(ctx_, Handle(builder), &ci, &cm, &h);
        handled = h != 0;
        return ok != 0;
    }
    bool TryMaterializeEntryVar(Spirv::Builder& builder, u32 entry_id, u32 var, Ir::Type type,
                                Sirit::Id& out_id) override {
        if (vt_->try_materialize_entry_var == nullptr) {
            return false;
        }
        uint32_t out = 0;
        if (vt_->try_materialize_entry_var(ctx_, Handle(builder), entry_id, var, FromIrType(type),
                                           &out) != 0) {
            out_id = Sirit::Id{out};
            return true;
        }
        return false;
    }
    bool TryEmitLazyValue(Spirv::Builder& builder, u32 value_id) override {
        return vt_->try_emit_lazy_value != nullptr &&
               vt_->try_emit_lazy_value(ctx_, Handle(builder), value_id) != 0;
    }
    bool TryEmitScalarLoad(Spirv::Builder& builder, const Ir::Inst& inst, const Ir::MemInfo& mem,
                           bool& handled) override {
        return MemHook(vt_->try_emit_scalar_load, builder, inst, mem, handled);
    }
    bool TryEmitBufferLoad(Spirv::Builder& builder, const Ir::Inst& inst, const Ir::MemInfo& mem,
                           bool& handled) override {
        return MemHook(vt_->try_emit_buffer_load, builder, inst, mem, handled);
    }
    bool TryEmitBufferStore(Spirv::Builder& builder, const Ir::Inst& inst, const Ir::MemInfo& mem,
                            bool& handled) override {
        return MemHook(vt_->try_emit_buffer_store, builder, inst, mem, handled);
    }
    bool TryEmitBufferStride(Spirv::Builder& builder, const Ir::Inst& inst, const Ir::MemInfo& mem,
                             u32 slot, Sirit::Id& out_id) override {
        if (vt_->try_emit_buffer_stride == nullptr) {
            return false;
        }
        const auto ci = FromIrInst(inst);
        const auto cm = FromIrMemInfo(mem);
        uint32_t out = 0;
        if (vt_->try_emit_buffer_stride(ctx_, Handle(builder), &ci, &cm, slot, &out) != 0) {
            out_id = Sirit::Id{out};
            return true;
        }
        return false;
    }
    bool TryEmitShared(Spirv::Builder& builder, const Ir::Inst& inst, const Ir::MemInfo& mem,
                       bool& handled) override {
        return MemHook(vt_->try_emit_shared, builder, inst, mem, handled);
    }
    bool TryEmitDataShareCounter(Spirv::Builder& builder, const Ir::Inst& inst,
                                 const Ir::MemInfo& mem, bool append, bool& handled) override {
        if (vt_->try_emit_data_share_counter == nullptr) {
            handled = false;
            return true;
        }
        const auto ci = FromIrInst(inst);
        const auto cm = FromIrMemInfo(mem);
        int h = 0;
        const int ok =
            vt_->try_emit_data_share_counter(ctx_, Handle(builder), &ci, &cm, append ? 1 : 0, &h);
        handled = h != 0;
        return ok != 0;
    }
    bool TryLoadImage(Spirv::Builder& builder, const Ir::Inst& inst, const Ir::MemInfo& mem,
                      u32 slot, Sirit::Id image_type, Sirit::Id& out_id) override {
        if (vt_->try_load_image == nullptr) {
            return false;
        }
        const auto ci = FromIrInst(inst);
        const auto cm = FromIrMemInfo(mem);
        uint32_t out = 0;
        if (vt_->try_load_image(ctx_, Handle(builder), &ci, &cm, slot, image_type.value, &out) !=
            0) {
            out_id = Sirit::Id{out};
            return true;
        }
        return false;
    }
    bool TryLoadSampler(Spirv::Builder& builder, const Ir::Inst& inst, const Ir::MemInfo& mem,
                        u32 slot, Sirit::Id& out_id) override {
        if (vt_->try_load_sampler == nullptr) {
            return false;
        }
        const auto ci = FromIrInst(inst);
        const auto cm = FromIrMemInfo(mem);
        uint32_t out = 0;
        if (vt_->try_load_sampler(ctx_, Handle(builder), &ci, &cm, slot, &out) != 0) {
            out_id = Sirit::Id{out};
            return true;
        }
        return false;
    }
    bool RequiresNonUniformSampledImage(const Spirv::Builder& builder, const Ir::Inst& inst,
                                        const Ir::MemInfo& mem) const override {
        if (vt_->requires_non_uniform_sampled_image == nullptr) {
            return false;
        }
        const auto ci = FromIrInst(inst);
        const auto cm = FromIrMemInfo(mem);
        return vt_->requires_non_uniform_sampled_image(
                   ctx_,
                   reinterpret_cast<BineShaderSpvBuilderHandle>(const_cast<Spirv::Builder*>(&builder)),
                   &ci, &cm) != 0;
    }
    bool TryReadSceneJitter(Spirv::Builder& builder, Sirit::Id& out_id) override {
        if (vt_->struct_size < offsetof(BineSpirvCustomEmitterVtable, try_read_scene_jitter) +
                                   sizeof(vt_->try_read_scene_jitter) ||
            vt_->try_read_scene_jitter == nullptr) {
            return false;
        }
        uint32_t out = 0;
        if (vt_->try_read_scene_jitter(ctx_, Handle(builder), &out) == 0) {
            return false;
        }
        out_id = Sirit::Id{out};
        return true;
    }
    bool TryReadClipPlaneWord(Spirv::Builder& builder, u32 word, Sirit::Id& out_id) override {
        if (vt_->struct_size < offsetof(BineSpirvCustomEmitterVtable, try_read_clip_plane_word) +
                                   sizeof(vt_->try_read_clip_plane_word)) {
            return false;
        }
        return U32IdHook(vt_->try_read_clip_plane_word, builder, word, out_id);
    }
    bool TryReadMotionParam(Spirv::Builder& builder, Sirit::Id& out_id) override {
        if (vt_->try_read_motion_param == nullptr) {
            return false;
        }
        uint32_t out = 0;
        if (vt_->try_read_motion_param(ctx_, Handle(builder), &out) != 0) {
            out_id = Sirit::Id{out};
            return true;
        }
        return false;
    }
    bool TryReadFlatUserData(Spirv::Builder& builder, u32 index, Sirit::Id& out_id) override {
        return U32IdHook(vt_->try_read_flat_user_data, builder, index, out_id);
    }
    bool TryReadPushWord(Spirv::Builder& builder, u32 member, Sirit::Id& out_id) override {
        return U32IdHook(vt_->try_read_push_word, builder, member, out_id);
    }
    bool TryGetCustomPushBlock(Spirv::Builder& builder, Sirit::Id& out_id) override {
        if (vt_->try_get_custom_push_block == nullptr) {
            return false;
        }
        uint32_t out = 0;
        if (vt_->try_get_custom_push_block(ctx_, Handle(builder), &out) != 0) {
            out_id = Sirit::Id{out};
            return true;
        }
        return false;
    }
    bool TryEmitExport(Spirv::Builder& builder, const Ir::Block& block, const Ir::Inst& inst,
                       const Ir::MemInfo& mem, bool& handled) override {
        if (vt_->try_emit_export == nullptr) {
            handled = false;
            return true;
        }
        const auto ci = FromIrInst(inst);
        const auto cm = FromIrMemInfo(mem);
        int h = 0;
        const int ok = vt_->try_emit_export(ctx_, Handle(builder), block.order, &ci, &cm, &h);
        handled = h != 0;
        return ok != 0;
    }
    bool TryEmitImageAtomic(Spirv::Builder& builder, const Ir::Inst& inst, const Ir::MemInfo& mem,
                            bool& handled) override {
        return MemHook(vt_->try_emit_image_atomic, builder, inst, mem, handled);
    }
    bool TryEmitUserDataWord(Spirv::Builder& builder, u32 index, Sirit::Id& out_id) override {
        return U32IdHook(vt_->try_emit_user_data_word, builder, index, out_id);
    }
    bool TryEmitFlatWord(Spirv::Builder& builder, u32 index, Sirit::Id& out_id) override {
        return U32IdHook(vt_->try_emit_flat_word, builder, index, out_id);
    }
    bool TryLoadWord(Spirv::Builder& builder, const Ir::Inst& inst, const Ir::MemInfo& mem,
                     u32 slot, Sirit::Id byte_address, Sirit::Id& out_id) override {
        if (vt_->try_load_word == nullptr) {
            return false;
        }
        const auto ci = FromIrInst(inst);
        const auto cm = FromIrMemInfo(mem);
        uint32_t out = 0;
        if (vt_->try_load_word(ctx_, Handle(builder), &ci, &cm, slot, byte_address.value, &out) !=
            0) {
            out_id = Sirit::Id{out};
            return true;
        }
        return false;
    }
    bool TryEmitPagedBufferStore(Spirv::Builder& builder, u32 slot, Sirit::Id byte_address,
                                 Sirit::Id value, bool& handled) override {
        if (vt_->try_emit_paged_buffer_store == nullptr) {
            handled = false;
            return true;
        }
        int h = 0;
        const int ok = vt_->try_emit_paged_buffer_store(ctx_, Handle(builder), slot,
                                                        byte_address.value, value.value, &h);
        handled = h != 0;
        return ok != 0;
    }

private:
    static BineShaderSpvBuilderHandle Handle(Spirv::Builder& b) noexcept {
        return reinterpret_cast<BineShaderSpvBuilderHandle>(&b);
    }
    bool MemHook(BineCeCheckMemFn fn, Spirv::Builder& builder, const Ir::Inst& inst,
                 const Ir::MemInfo& mem, bool& handled) {
        if (fn == nullptr) {
            handled = false;
            return true;
        }
        const auto ci = FromIrInst(inst);
        const auto cm = FromIrMemInfo(mem);
        int h = 0;
        const int ok = fn(ctx_, Handle(builder), &ci, &cm, &h);
        handled = h != 0;
        return ok != 0;
    }
    bool U32IdHook(BineCeU32OutIdFn fn, Spirv::Builder& builder, u32 idx, Sirit::Id& out_id) {
        if (fn == nullptr) {
            return false;
        }
        uint32_t out = 0;
        if (fn(ctx_, Handle(builder), idx, &out) != 0) {
            out_id = Sirit::Id{out};
            return true;
        }
        return false;
    }

    const BineSpirvCustomEmitterVtable* vt_ = nullptr;
    void* ctx_ = nullptr;
};

int SpvEmitAbi(const BineShaderIrOpaque* ir, const BineShaderCfgOpaque* cfg,
               const BineShaderResourceBinding* res, uint32_t res_count, const uint32_t* node_slots,
               uint32_t node_slot_count, const uint32_t* node_sampler_slots,
               uint32_t node_sampler_count, const BineShaderStageInterface* stage_iface,
               const BineSpirvEmitOptions* options, BineSpvWordsSinkFn spirv_sink, void* spirv_ctx,
               char* err_reason, uint32_t err_reason_cap, char* err_detail, uint32_t err_detail_cap,
               int* out_uses_flat_ud) {
    if (ir == nullptr || ir->ptr == nullptr || cfg == nullptr || stage_iface == nullptr) {
        CopyCString(err_reason, err_reason_cap, "invalid_args");
        return 0;
    }
    std::vector<Core::ResourceBindingDesc> descs;
    descs.reserve(res_count);
    for (uint32_t i = 0; i < res_count; ++i) {
        descs.push_back(ToResourceBindingDesc(res[i]));
    }
    const Core::StageInterfaceDesc iface = ToStageInterfaceDesc(*stage_iface);
    Core::BackendOptions backend_opts{};
    Core::CanonicalStageHints hints_storage{};
    std::unique_ptr<CAbiCustomEmitter> custom_holder;
    if (options != nullptr) {
        backend_opts.subgroup_size = options->subgroup_size;
        backend_opts.spirv_magic = options->spirv_magic;
        backend_opts.allow_image_mods = options->allow_image_mods != 0;
        backend_opts.buffer_offsets = options->buffer_offsets != 0;
        backend_opts.injection = static_cast<const Inject::Program*>(options->opaque_injection);
        if (options->has_upscale != 0) {
            hints_storage.vs_role = static_cast<Core::VsRoleHint>(options->upscale.vs_role);
            hints_storage.ps_class = static_cast<Core::PsMaterialHint>(options->upscale.ps_class);
            hints_storage.screen_sampling = options->upscale.screen_sampling != 0;
            hints_storage.surface_uv_mask = {options->upscale.surface_uv_mask[0],
                                             options->upscale.surface_uv_mask[1]};
            hints_storage.sampler_surface_mask = {options->upscale.sampler_surface_mask[0],
                                                  options->upscale.sampler_surface_mask[1]};
            backend_opts.upscale = &hints_storage;
        }
        if (options->custom_vtable != nullptr) {
            custom_holder =
                std::make_unique<CAbiCustomEmitter>(options->custom_vtable, options->custom_ctx);
            backend_opts.custom_memory_emitter = custom_holder.get();
        }
    }
    std::vector<u32> words;
    Spirv::Error error{};
    const bool ok = Spirv::GenerateNeutral(
        *ir->ptr, cfg->cfg, cfg->dominators, cfg->tree, descs,
        std::span<const u32>{node_slots, node_slot_count},
        std::span<const u32>{node_sampler_slots, node_sampler_count}, iface, backend_opts, words,
        &error);
    if (out_uses_flat_ud != nullptr) {
        *out_uses_flat_ud = error.uses_flat_ud ? 1 : 0;
    }
    if (!ok) {
        CopyCString(err_reason, err_reason_cap, error.reason);
        CopyCString(err_detail, err_detail_cap, error.detail);
        return 0;
    }
    if (spirv_sink != nullptr) {
        spirv_sink(spirv_ctx, words.data(), static_cast<uint32_t>(words.size()));
    }
    return 1;
}

void SpvEmitAuxTessAbi(uint8_t aux_kind, const uint32_t* param_locs, uint32_t count,
                       BineSpvWordsSinkFn spirv_sink, void* spirv_ctx) {
    const std::vector<u32> words = Spirv::EmitAuxTessShader(
        static_cast<Spirv::AuxTessKind>(aux_kind), std::span<const u32>{param_locs, count});
    if (spirv_sink != nullptr && !words.empty()) {
        spirv_sink(spirv_ctx, words.data(), static_cast<uint32_t>(words.size()));
    }
}

void SpvEmitDiscardAbi(const uint8_t* locations, const uint8_t* components, uint32_t count,
                       BineSpvWordsSinkFn spirv_sink, void* spirv_ctx) {
    std::vector<std::pair<u8, u8>> pairs;
    pairs.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        pairs.emplace_back(locations[i], components[i]);
    }
    const std::vector<u32> words = Spirv::EmitDiscardFragmentShader(pairs);
    if (spirv_sink != nullptr && !words.empty()) {
        spirv_sink(spirv_ctx, words.data(), static_cast<uint32_t>(words.size()));
    }
}

const BineShaderCoreApi kShaderCoreApi{
    static_cast<uint32_t>(sizeof(BineShaderCoreApi)),
    BINE_SHADER_FRONTEND_ABI_VERSION,
    &HostDeferLaneSelect,
    &HostLaneRegions,
    &HostAccessWords,
    &HostExportF16Direct,
    &HostAllowImageMods,
    &HostDeferStats,
    &CfgCreate,
    &CfgClone,
    &CfgDestroy,
    &CfgBuild,
    &CfgAnalyzeExec,
    &CfgComputeDominators,
    &CfgFindLoops,
    &CfgStructure,
    &CfgLiftExec,
    &CfgBlockCount,
    &CfgEntry,
    &CfgBlockInfoFnImpl,
    &CfgBlockSuccs,
    &CfgBlockPreds,
    &CfgIndexToPc,
    &CfgDomInfo,
    &CfgDominates,
    &CfgTreeSummary,
    &CfgExecLiftQuery,
    &IrCreate,
    &IrClone,
    &IrDestroy,
    &IrPrepareBlocks,
    &IrInsertPhis,
    &IrComputeDomFrontierStub,
    &IrAddValue,
    &IrUndef,
    &IrGetValue,
    &IrSetValueVar,
    &IrValueCount,
    &IrAddInst,
    &IrAddVoid,
    &IrAddOpaque,
    &IrAddMem,
    &IrAddUnsupported,
    &IrAddStats,
    &IrGetStats,
    &IrBitcastInBlock,
    &IrExtendInBlock,
    &IrEnsureInBlock,
    &IrSetBlockBranchCond,
    &IrBlockCount,
    &IrGetBlock,
    &IrBlockOfCfg,
    &IrGetInst,
    &IrReadArgs,
    &IrGetPhi,
    &IrSetPhiIncomingAt,
    &IrMemCount,
    &IrGetMem,
    &IrMemName,
    &IrEliminateLocalBallots,
    &IrApplyIntegerInterpFix,
    &IrDump,
    &IrBlockSuccs,
    &IrUsesBuild,
    &IrUsesDestroy,
    &IrUsesForValue,
    &IrUsesCount,
    &AnalyzeMotionPlanAbi,
    &AnalyzeUpscaleAbi,
    &kSpvModuleOps,
    &kSpvBuilderOps,
    &SpvEmitAbi,
    &SpvEmitAuxTessAbi,
    &SpvEmitDiscardAbi,
    &AnalyzeWave64Abi,
};

} // namespace

BINE_API_EXPORT const BineShaderCoreApi* bine_shader_core_get_api(void) {
    return &kShaderCoreApi;
}

extern "C" int bine_shader_core_compile_with_frontend(
    const BineShaderCoreApi* core_api, const BineShaderFrontendVtable* frontend,
    const void* code_bytes, uint64_t code_size, uint32_t stage_hint,
    const BineShaderStageInterface* stage_iface, const BineSpirvEmitOptions* options,
    BineSpvWordsSinkFn spirv_sink, void* spirv_ctx, char* err_reason, uint32_t err_reason_cap,
    char* err_detail, uint32_t err_detail_cap) {
    if (core_api == nullptr) {
        core_api = &kShaderCoreApi;
    }
    if (frontend == nullptr || stage_iface == nullptr ||
        frontend->get_register_model == nullptr || frontend->translate_to_ir == nullptr ||
        core_api->cfg_create == nullptr || core_api->cfg_destroy == nullptr ||
        core_api->ir_create == nullptr || core_api->ir_destroy == nullptr ||
        core_api->spv_emit == nullptr) {
        CopyCString(err_reason, err_reason_cap, "invalid_args");
        return 0;
    }
    if (frontend->struct_size != 0 &&
        frontend->struct_size < sizeof(BineShaderFrontendVtable)) {
        CopyCString(err_reason, err_reason_cap, "frontend_abi_mismatch");
        return 0;
    }
    if (frontend->abi_version != 0 &&
        frontend->abi_version != BINE_SHADER_FRONTEND_ABI_VERSION) {
        CopyCString(err_reason, err_reason_cap, "frontend_abi_version");
        return 0;
    }

    BineShaderRegisterModel reg_model{};
    bine_shader_register_model_init(&reg_model);
    const uint32_t wave_size = stage_iface->subgroup_size != 0 ? stage_iface->subgroup_size : 64u;
    if (frontend->get_register_model(wave_size, &reg_model) == 0) {
        CopyCString(err_reason, err_reason_cap, "register_model");
        return 0;
    }

    struct CfgGuard {
        const BineShaderCoreApi* api;
        BineShaderCfgHandle handle;
        ~CfgGuard() {
            if (handle != nullptr && api->cfg_destroy != nullptr) {
                api->cfg_destroy(handle);
            }
        }
    } cfg_guard{core_api, core_api->cfg_create()};

    struct IrGuard {
        const BineShaderCoreApi* api;
        BineShaderIrHandle handle;
        ~IrGuard() {
            if (handle != nullptr && api->ir_destroy != nullptr) {
                api->ir_destroy(handle);
            }
        }
    } ir_guard{core_api, core_api->ir_create(&reg_model)};

    if (cfg_guard.handle == nullptr || ir_guard.handle == nullptr) {
        CopyCString(err_reason, err_reason_cap, "alloc_failed");
        return 0;
    }

    BineShaderStageInterface local_iface = *stage_iface;
    BineShaderFrontendBuildContext build_ctx{};
    bine_shader_frontend_build_context_init(&build_ctx);
    build_ctx.api = core_api;
    build_ctx.cfg = cfg_guard.handle;
    build_ctx.ir = ir_guard.handle;
    build_ctx.reg_model = &reg_model;
    build_ctx.stage_iface = &local_iface;

    constexpr uint32_t kMaxResources = 128u;
    std::vector<BineShaderResourceDesc> res_descs(kMaxResources);
    uint32_t res_count = 0u;
    if (frontend->translate_to_ir(code_bytes, code_size, stage_hint, &build_ctx, res_descs.data(),
                                  kMaxResources, &res_count) == 0) {
        CopyCString(err_reason, err_reason_cap, "translate_to_ir");
        return 0;
    }
    if (res_count > kMaxResources) {
        res_count = kMaxResources;
    }

    std::vector<BineShaderResourceBinding> bindings(res_count);
    uint32_t only_sampler_idx = BINE_SHADER_NO_SLOT;
    uint32_t sampler_count = 0u;
    for (uint32_t i = 0; i < res_count; ++i) {
        const BineShaderResourceDesc& d = res_descs[i];
        BineShaderResourceBinding& b = bindings[i];
        b.slot = d.slot;
        b.kind = static_cast<uint8_t>(d.kind);
        b.usage_mask = d.usage_mask;
        b.vk_format = d.vk_format;
        b.dim = static_cast<uint8_t>(d.image_dim & BINE_SHADER_RES_DIM_MASK);
        b.sample_class = static_cast<uint8_t>(d.sample_class & BINE_SHADER_RES_SAMPLE_CLASS_MASK);
        b.storage_format = static_cast<uint8_t>(
            (d.image_dim >> BINE_SHADER_RES_STORAGE_FMT_SHIFT) & BINE_SHADER_RES_STORAGE_FMT_MASK);
        b.arrayed = (d.image_dim & BINE_SHADER_RES_ARRAYED_BIT) != 0u ? 1u : 0u;
        b.cube_coords = (d.image_dim & BINE_SHADER_RES_CUBE_COORDS_BIT) != 0u ? 1u : 0u;
        b.is_srgb = (d.image_dim & BINE_SHADER_RES_IS_SRGB_BIT) != 0u ? 1u : 0u;
        for (size_t c = 0; c < 4; ++c) {
            b.comp_swizzle[c] = static_cast<uint8_t>(d.comp_swizzle[c]);
        }
        b.opaque_frontend_key = d.opaque_frontend_key;
        b.descriptor_set =
            (d.image_dim & BINE_SHADER_RES_HAS_SET_BIT) != 0u
                ? ((d.image_dim >> BINE_SHADER_RES_SET_SHIFT) & BINE_SHADER_RES_SET_MASK)
                : 0u;
        b.binding =
            (d.sample_class & BINE_SHADER_RES_HAS_BINDING_BIT) != 0u
                ? ((d.sample_class >> BINE_SHADER_RES_BINDING_SHIFT) & BINE_SHADER_RES_BINDING_MASK)
                : d.slot;
        if (d.kind == BINE_SHADER_RESOURCE_SAMPLER) {
            if (sampler_count == 0u) {
                only_sampler_idx = i;
            } else {
                only_sampler_idx = BINE_SHADER_NO_SLOT;
            }
            ++sampler_count;
        }
    }

    const uint32_t mem_count =
        core_api->ir_mem_count != nullptr ? core_api->ir_mem_count(ir_guard.handle) : 0u;
    std::vector<uint32_t> node_slots(mem_count, BINE_SHADER_NO_SLOT);
    std::vector<uint32_t> node_sampler_slots(mem_count, BINE_SHADER_NO_SLOT);
    if (core_api->ir_get_mem != nullptr) {
        const auto find_resource_by_slot = [&](uint32_t target_slot, bool prefer_non_sampler) {
            uint32_t fallback = BINE_SHADER_NO_SLOT;
            for (uint32_t r = 0; r < res_count; ++r) {
                if (bindings[r].slot != target_slot) {
                    continue;
                }
                if (!prefer_non_sampler || bindings[r].kind != BINE_SHADER_RESOURCE_SAMPLER) {
                    return r;
                }
                if (fallback == BINE_SHADER_NO_SLOT) {
                    fallback = r;
                }
            }
            return fallback;
        };
        const auto find_sampler_by_slot = [&](uint32_t target_slot) {
            uint32_t fallback = BINE_SHADER_NO_SLOT;
            for (uint32_t r = 0; r < res_count; ++r) {
                if (bindings[r].slot != target_slot) {
                    continue;
                }
                if (bindings[r].kind == BINE_SHADER_RESOURCE_SAMPLER) {
                    return r;
                }
                if (fallback == BINE_SHADER_NO_SLOT) {
                    fallback = r;
                }
            }
            return fallback;
        };
        for (uint32_t i = 0; i < mem_count; ++i) {
            BineShaderMemInfo mem{};
            if (core_api->ir_get_mem(ir_guard.handle, i, &mem) == 0 || res_count == 0u) {
                continue;
            }
            if (mem.resource_slot_plus1 != 0u) {
                const uint32_t target_slot = static_cast<uint32_t>(mem.resource_slot_plus1 - 1u);
                const bool prefer_non_sampler = mem.space == BINE_IR_MEM_SPACE_IMAGE;
                node_slots[i] = find_resource_by_slot(target_slot, prefer_non_sampler);
            } else if (mem.resource_arg != BINE_SHADER_NO_ARG && res_count == 1u) {
                node_slots[i] = 0u;
            }
            if (mem.sampler_slot_plus1 != 0u) {
                const uint32_t target_slot = static_cast<uint32_t>(mem.sampler_slot_plus1 - 1u);
                node_sampler_slots[i] = find_sampler_by_slot(target_slot);
            } else if (mem.sampler_arg != BINE_SHADER_NO_ARG && sampler_count == 1u) {
                node_sampler_slots[i] = only_sampler_idx;
            }
        }
    }

    return core_api->spv_emit(
        ir_guard.handle, cfg_guard.handle, bindings.empty() ? nullptr : bindings.data(), res_count,
        node_slots.empty() ? nullptr : node_slots.data(), mem_count,
        node_sampler_slots.empty() ? nullptr : node_sampler_slots.data(), mem_count, &local_iface,
        options, spirv_sink, spirv_ctx, err_reason, err_reason_cap, err_detail, err_detail_cap,
        nullptr);
}

namespace GcnV2::CoreAbi {

namespace {
const Ir::Program& EmptyIrProgram() {
    static const Ir::Program empty{};
    return empty;
}
Ir::Program& MutableFallbackIrProgram() {
    static Ir::Program dummy{};
    return dummy;
}
const BineShaderCfgOpaque& EmptyCfgState() {
    static const BineShaderCfgOpaque empty{};
    return empty;
}
} // namespace

const Ir::Program& UnwrapIr(const BineShaderIrOpaque* handle) noexcept {
    return (handle != nullptr && handle->ptr != nullptr) ? *handle->ptr : EmptyIrProgram();
}

Ir::Program& UnwrapIr(BineShaderIrHandle handle) noexcept {
    return (handle != nullptr && handle->ptr != nullptr) ? *handle->ptr : MutableFallbackIrProgram();
}

const Cfg::Program& UnwrapCfg(const BineShaderCfgOpaque* handle) noexcept {
    return handle != nullptr ? handle->cfg : EmptyCfgState().cfg;
}

const Cfg::Dominators& UnwrapDominators(const BineShaderCfgOpaque* handle) noexcept {
    return handle != nullptr ? handle->dominators : EmptyCfgState().dominators;
}

const Cfg::Tree& UnwrapTree(const BineShaderCfgOpaque* handle) noexcept {
    return handle != nullptr ? handle->tree : EmptyCfgState().tree;
}

const Cfg::ExecLiftInfo& UnwrapExecLift(const BineShaderCfgOpaque* handle) noexcept {
    return handle != nullptr ? handle->exec_lifts : EmptyCfgState().exec_lifts;
}

void IrHandleDeleter::operator()(BineShaderIrHandle h) const noexcept {
    delete h;
}

ScopedExternalIr WrapExternalIr(Ir::Program& program) {
    auto* h = new BineShaderIrOpaque{};
    h->ptr = &program;
    h->owns = false;
    return ScopedExternalIr{h};
}

BineShaderCfgHandle WrapCfgCopy(const Cfg::Program& cfg, const Cfg::Dominators& dominators,
                                const Cfg::Tree& tree) {
    auto* h = new BineShaderCfgOpaque{};
    h->cfg = cfg;
    h->dominators = dominators;
    h->tree = tree;
    return h;
}

Cfg::FlowInst ToCfgFlowInst(const BineCfgFlowInst& s) noexcept {
    Cfg::FlowInst d{};
    d.length = s.length;
    d.branch_target = s.branch_target;
    d.kind = static_cast<Cfg::FlowKind>(s.kind);
    d.branch_cond = static_cast<Cfg::BranchCond>(s.branch_cond);
    d.exec_op = static_cast<Cfg::ExecOpKind>(s.exec_op);
    d.dst = Cfg::FlowOperand{static_cast<Cfg::FlowOpKind>(s.dst_kind), s.dst_reg,
                             s.dst_is_pair != 0};
    d.src_count = s.src_count;
    for (size_t i = 0; i < 4; ++i) {
        d.srcs[i] = Cfg::FlowOperand{static_cast<Cfg::FlowOpKind>(s.src_kind[i]), s.src_reg[i],
                                     s.src_is_pair[i] != 0};
        d.scalar_defs.words[i] = s.scalar_defs[i];
        d.scalar_uses.words[i] = s.scalar_uses[i];
        d.vec_srcs[i] = s.vec_srcs[i];
    }
    d.vec_dsts = {s.vec_dsts[0], s.vec_dsts[1]};
    d.reads_raw_exec = (s.flags & BINE_CFG_FLOW_FLAG_READS_RAW_EXEC) != 0;
    d.is_uniform_mov = (s.flags & BINE_CFG_FLOW_FLAG_UNIFORM_MOV) != 0;
    d.is_nop_or_wait = (s.flags & BINE_CFG_FLOW_FLAG_NOP_OR_WAIT) != 0;
    d.is_forbidden_cross_lane = (s.flags & BINE_CFG_FLOW_FLAG_FORBIDDEN_CROSS_LANE) != 0;
    d.is_wqm = (s.flags & BINE_CFG_FLOW_FLAG_WQM) != 0;
    d.is_implicit_lod_sample = (s.flags & BINE_CFG_FLOW_FLAG_IMPLICIT_LOD_SAMPLE) != 0;
    d.writes_non_vector = (s.flags & BINE_CFG_FLOW_FLAG_WRITES_NON_VECTOR) != 0;
    d.is_export = (s.flags & BINE_CFG_FLOW_FLAG_EXPORT) != 0;
    d.is_fragment_export = (s.flags & BINE_CFG_FLOW_FLAG_FRAGMENT_EXPORT) != 0;
    d.is_null_export = (s.flags & BINE_CFG_FLOW_FLAG_NULL_EXPORT) != 0;
    d.is_memory_or_resource = (s.flags & BINE_CFG_FLOW_FLAG_MEMORY_OR_RESOURCE) != 0;
    d.reads_active_mask_count = (s.flags & BINE_CFG_FLOW_FLAG_READS_ACTIVE_MASK_CNT) != 0;
    return d;
}

std::vector<Cfg::FlowInst> ToCfgFlowInsts(std::span<const BineCfgFlowInst> src) {
    std::vector<Cfg::FlowInst> out;
    out.reserve(src.size());
    for (const auto& s : src) {
        out.push_back(ToCfgFlowInst(s));
    }
    return out;
}

Plan::MotionPlan ToMotionPlan(const BineShaderMotionPlan& src) noexcept {
    Plan::MotionPlan dst{};
    dst.camera_layout = static_cast<Plan::CameraLayout>(src.camera_layout);
    dst.camera_slot = src.camera_slot;
    dst.camera_offset = src.camera_offset;
    dst.projection_slot = src.projection_slot;
    dst.projection_offset = src.projection_offset;
    dst.has_bone_palette = src.has_bone_palette != 0;
    dst.bone_slot = src.bone_slot;
    dst.bone_offset = src.bone_offset;
    dst.bone_stride = src.bone_stride;
    dst.has_instance_matrix = src.has_instance_matrix != 0;
    dst.instance_slot = src.instance_slot;
    dst.instance_offset = src.instance_offset;
    dst.instance_stride = src.instance_stride;
    dst.instance_4x4 = src.instance_4x4 != 0;
    dst.has_procedural_vertex_offset = src.has_procedural_vertex_offset != 0;
    return dst;
}

BineShaderMotionPlan FromMotionPlan(const Plan::MotionPlan& src) noexcept {
    BineShaderMotionPlan dst{};
    dst.camera_layout = static_cast<uint8_t>(src.camera_layout);
    dst.has_bone_palette = src.has_bone_palette ? 1u : 0u;
    dst.has_instance_matrix = src.has_instance_matrix ? 1u : 0u;
    dst.instance_4x4 = src.instance_4x4 ? 1u : 0u;
    dst.has_procedural_vertex_offset = src.has_procedural_vertex_offset ? 1u : 0u;
    dst.camera_slot = src.camera_slot;
    dst.camera_offset = src.camera_offset;
    dst.projection_slot = src.projection_slot;
    dst.projection_offset = src.projection_offset;
    dst.bone_slot = src.bone_slot;
    dst.bone_offset = src.bone_offset;
    dst.bone_stride = src.bone_stride;
    dst.instance_slot = src.instance_slot;
    dst.instance_offset = src.instance_offset;
    dst.instance_stride = src.instance_stride;
    return dst;
}

Plan::UpscaleHints ToUpscaleHints(const BineShaderUpscaleHints& src) noexcept {
    Plan::UpscaleHints dst{};
    dst.vs_role = static_cast<Plan::VsRole>(src.vs_role);
    dst.ps_class = static_cast<Plan::PsMaterialClass>(src.ps_class);
    dst.screen_sampling = src.screen_sampling;
    dst.mrt_color_mask = src.mrt_color_mask;
    dst.mrt_normal_mask = src.mrt_normal_mask;
    dst.mrt_depth_vel_mask = src.mrt_depth_vel_mask;
    dst.surface_uv_mask = {src.surface_uv_mask[0], src.surface_uv_mask[1]};
    dst.sampler_surface_mask = {src.sampler_surface_mask[0], src.sampler_surface_mask[1]};
    return dst;
}

BineShaderUpscaleHints FromUpscaleHints(const Plan::UpscaleHints& src) noexcept {
    BineShaderUpscaleHints dst{};
    dst.vs_role = static_cast<uint8_t>(src.vs_role);
    dst.ps_class = static_cast<uint8_t>(src.ps_class);
    dst.screen_sampling = src.screen_sampling;
    dst.mrt_color_mask = src.mrt_color_mask;
    dst.mrt_normal_mask = src.mrt_normal_mask;
    dst.mrt_depth_vel_mask = src.mrt_depth_vel_mask;
    dst.surface_uv_mask[0] = src.surface_uv_mask[0];
    dst.surface_uv_mask[1] = src.surface_uv_mask[1];
    dst.sampler_surface_mask[0] = src.sampler_surface_mask[0];
    dst.sampler_surface_mask[1] = src.sampler_surface_mask[1];
    return dst;
}

Ir::RegisterModel ToRegisterModel(const BineShaderRegisterModel& src) noexcept {
    Ir::RegisterModel dst{};
    dst.native_wave_size = src.native_wave_size;
    dst.bank_count = src.bank_count;
    dst.exec_var = src.exec_var;
    dst.cond_var = src.cond_var;
    dst.carry_var = src.carry_var;
    dst.aux_var = src.aux_var;
    dst.total_vars = src.total_vars;
    for (size_t i = 0; i < Ir::kMaxRegBanks && i < BINE_SHADER_FRONTEND_MAX_REG_BANKS; ++i) {
        const auto& b = src.banks[i];
        dst.banks[i] = Ir::RegBankDesc{
            b.id,
            b.name_prefix,
            b.count,
            b.base_var,
            ToIrType(b.value_type),
            b.is_uniform != 0,
        };
    }
    return dst;
}

} // namespace GcnV2::CoreAbi
