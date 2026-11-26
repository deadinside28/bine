// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: a small SPIR-V reader (no external library) for the shader catalog. It answers
// what a module is: its stage and entry point, its interface (locations, built-ins, types), the
// descriptors it declares (set/binding, kind, image dimension), push-constant size, compute workgroup
// size, names the frontend wrote (OpName/OpMemberName/OpString/OpSource) and a histogram of the
// instructions that tell roles apart (texture samples, dot/matrix, discard, derivatives, atomics,
// barriers). It is a reader, not a validator: malformed input yields false, never a crash.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace BineShaderMods {

enum class Stage : uint8_t {
    Unknown,
    Vertex,
    TessControl,
    TessEval,
    Geometry,
    Fragment,
    Compute,
    Task,
    Mesh,
    RayGen,
    Intersect,
    AnyHit,
    ClosestHit,
    Miss,
    Callable,
};

const char* StageName(Stage stage);

/// A known SPIR-V built-in, named as in the SPIR-V spec ("FragCoord", "Position"); "builtin_<n>"
/// for one this reader does not name.
std::string BuiltinName(int32_t builtin);

enum class DescriptorKind : uint8_t {
    Unknown,
    SampledImage,
    StorageImage,
    TexelBuffer,
    Sampler,
    UniformBuffer,
    StorageBuffer,
    InputAttachment,
    AccelerationStructure,
};

const char* DescriptorKindName(DescriptorKind kind);

struct ShaderIo {
    int32_t location = -1;  ///< OpDecorate Location, -1 without one
    int32_t component = -1;
    int32_t builtin = -1;   ///< SpvBuiltIn, -1 without one
    std::string name;       ///< OpName/OpMemberName, else the HLSL semantic
    std::string semantic;   ///< UserSemantic/HlslSemanticGOOGLE decoration
    std::string type;       ///< "vec4", "mat4x4", "float", "vec2[8]", ...
    uint32_t width = 0;     ///< component width in bits
};

struct Descriptor {
    uint32_t set = 0;
    uint32_t binding = 0;
    DescriptorKind kind = DescriptorKind::Unknown;
    std::string dim;        ///< "1d", "2d", "3d", "cube", "rect", "buffer", "subpass"
    bool depth = false;
    bool arrayed = false;
    bool runtime_array = false;
    uint32_t array_count = 0; ///< 0: not a fixed-size array
    uint32_t size = 0;        ///< UBO/SSBO declared bytes, 0 when unknown
    uint32_t members = 0;
    std::string image_format; ///< SpvImageFormat name ("rgba16f", ...), empty when Unknown
    bool non_readable = false;
    bool non_writable = false;
    uint32_t reads = 0;       ///< static sample/fetch/gather/read operations targeting this descriptor
    uint32_t writes = 0;      ///< static OpImageWrite operations targeting this descriptor
    std::string name;
};

struct OpCounts {
    uint32_t total = 0;
    uint32_t samples = 0;     ///< OpImageSample*, OpImageFetch, OpImageGather, OpImageDrefGather
    uint32_t fetches = 0;     ///< OpImageFetch, OpImageSparseFetch
    uint32_t gathers = 0;     ///< OpImageGather, OpImageDrefGather (incl. sparse)
    uint32_t image_queries = 0; ///< OpImageQuerySize, OpImageQuerySizeLod
    uint32_t image_reads = 0; ///< OpImageRead/OpImageSparseRead
    uint32_t image_writes = 0;
    uint32_t dot = 0;
    uint32_t matrix = 0;      ///< OpVectorTimesMatrix, OpMatrixTimesVector, OpMatrixTimesMatrix, OpOuterProduct
    uint32_t discard = 0;     ///< OpKill, OpTerminateInvocation, OpDemoteToHelperInvocation
    uint32_t derivatives = 0; ///< OpDPdx*, OpDPdy*, OpFwidth*
    uint32_t atomics = 0;
    uint32_t barriers = 0;    ///< OpControlBarrier, OpMemoryBarrier
    uint32_t loops = 0;       ///< OpLoopMerge
    uint32_t branches = 0;    ///< OpBranch, OpBranchConditional, OpSwitch
    uint32_t exp_log = 0;     ///< GLSL.std.450 Pow/Exp/Log/Exp2/Log2
    uint32_t clamps = 0;      ///< GLSL.std.450 FMin/FMax/FClamp/NMin/NMax/NClamp
    uint32_t subgroup = 0;    ///< OpGroupNonUniform*
    uint32_t ray_queries = 0; ///< OpRayQuery*, OpTraceRayKHR, OpExecuteCallableKHR,
                              ///< OpConvertUToAccelerationStructureKHR
    uint32_t trace_rays = 0;  ///< OpTraceRayKHR alone: the module launches rays
};

struct ModuleInfo {
    uint64_t hash = 0;        ///< the catalog's identity (XXH3-64); filled by the caller
    std::string name;         ///< stable name from the layer (shader_names.h); may be empty
    Stage stage = Stage::Unknown;
    std::string entry;
    uint32_t entry_points = 0;
    std::string source_language;
    std::string source_file;
    std::vector<std::string> strings; ///< OpString values (DXC debug file names, vkd3d .dxil names)
    std::vector<ShaderIo> inputs;
    std::vector<ShaderIo> outputs;
    std::vector<Descriptor> descriptors;
    uint32_t push_bytes = 0;
    uint32_t push_members = 0;
    uint32_t workgroup_bytes = 0; ///< declared StorageClassWorkgroup (shared) memory in bytes
    uint32_t local_size[3] = {0, 0, 0};
    uint32_t color_outputs = 0;  ///< distinct output Location values (MRT count)
    uint32_t regular_inputs = 0; ///< inputs with a Location
    bool frag_depth = false;     ///< the module stores to the FragDepth built-in
    bool frag_coord = false;
    bool vertex_index = false;
    bool instance_index = false;
    bool position_output = false;
    bool point_size_output = false; ///< the module stores to the PointSize built-in
    bool ray_query = false;      ///< SPV_KHR_ray_query: capability, type or RayQuery instruction
    bool ray_tracing = false;    ///< SPV_KHR_ray_tracing: capability, RT stage or OpTraceRayKHR
    bool acceleration_structure = false; ///< OpTypeAccelerationStructureKHR is declared
    OpCounts ops;
};

/// Reads `words` (SPIR-V words, `size` bytes). False when it is not SPIR-V or is too damaged to
/// make sense of; `out` is then not to be used.
bool ParseSpirv(const uint32_t* words, size_t size, ModuleInfo* out);

} // namespace BineShaderMods
