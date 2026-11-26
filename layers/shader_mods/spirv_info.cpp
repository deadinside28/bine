// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: the SPIR-V reader behind spirv_info.h.

#include "spirv_info.h"

#include <algorithm>
#include <cstring>
#include <unordered_map>
#include <unordered_set>

namespace BineShaderMods {

namespace {

// Opcodes and decoration/built-in numbers used here (SPIR-V 1.6, unified spec).
enum : uint32_t {
    OpSource = 3,
    OpName = 5,
    OpMemberName = 6,
    OpString = 7,
    OpExtInstImport = 11,
    OpExtInst = 12,
    OpEntryPoint = 15,
    OpExecutionMode = 16,
    OpCapability = 17,
    OpExecutionModeId = 331,
    OpTypeVoid = 19,
    OpTypeBool = 20,
    OpTypeInt = 21,
    OpTypeFloat = 22,
    OpTypeVector = 23,
    OpTypeMatrix = 24,
    OpTypeImage = 25,
    OpTypeSampler = 26,
    OpTypeSampledImage = 27,
    OpTypeArray = 28,
    OpTypeRuntimeArray = 29,
    OpTypeStruct = 30,
    OpTypePointer = 32,
    OpTraceRayKHR = 4445,
    OpExecuteCallableKHR = 4446,
    OpConvertUToAccelerationStructureKHR = 4447,
    OpIgnoreIntersectionKHR = 4448,
    OpTerminateRayKHR = 4449,
    OpTypeRayQueryKHR = 4472,
    OpReportIntersectionKHR = 5334,
    OpRayQueryGetIntersectionTriangleVertexPositionsKHR = 5340,
    OpTypeAccelerationStructureKHR = 5341,
    OpConstant = 43,
    OpSpecConstant = 50,
    OpLoad = 61,
    OpStore = 62,
    OpAccessChain = 65,
    OpInBoundsAccessChain = 66,
    OpVariable = 59,
    OpDecorate = 71,
    OpMemberDecorate = 72,
    OpCopyObject = 83,
    OpSampledImage = 86,
    OpImage = 100,
    OpSelect = 169,
};

enum : uint32_t {
    DecBlock = 2,
    DecBufferBlock = 3,
    DecArrayStride = 6,
    DecMatrixStride = 7,
    DecBuiltIn = 11,
    DecNonWritable = 24,
    DecNonReadable = 25,
    DecLocation = 30,
    DecComponent = 31,
    DecIndex = 32,
    DecBinding = 33,
    DecDescriptorSet = 34,
    DecOffset = 35,
    DecUserSemantic = 5635, // HlslSemanticGOOGLE
};

enum : uint32_t {
    StorageUniformConstant = 0,
    StorageInput = 1,
    StorageUniform = 2,
    StorageOutput = 3,
    StorageWorkgroup = 4,
    StoragePushConstant = 9,
    StorageImage = 11,
    StorageStorageBuffer = 12,
};

enum : uint32_t {
    ExecutionModelVertex = 0,
    ExecutionModelTessControl = 1,
    ExecutionModelTessEval = 2,
    ExecutionModelGeometry = 3,
    ExecutionModelFragment = 4,
    ExecutionModelGLCompute = 5,
    ExecutionModelTaskNV = 5267,
    ExecutionModelMeshNV = 5268,
    ExecutionModelRayGen = 5313,
    ExecutionModelIntersect = 5314,
    ExecutionModelAnyHit = 5315,
    ExecutionModelClosestHit = 5316,
    ExecutionModelMiss = 5317,
    ExecutionModelCallable = 5318,
    ExecutionModelTaskEXT = 5364,
    ExecutionModelMeshEXT = 5365,
};

enum : uint32_t {
    ExecutionModeLocalSize = 17,
    ExecutionModeLocalSizeId = 38,
};

enum : uint32_t {
    CapabilityRayQueryProvisionalKHR = 4471,
    CapabilityRayQueryKHR = 4472,
    CapabilityRayTracingKHR = 4479,
    CapabilityRayTracingNV = 5340,
    CapabilityRayTracingProvisionalKHR = 5353,
};

struct TypeInfo {
    enum Kind : uint32_t {
        Unknown,
        Void,
        Bool,
        Int,
        Float,
        Vector,
        Matrix,
        Image,
        Sampler,
        SampledImage,
        Array,
        RuntimeArray,
        Struct,
        Pointer,
        AccelerationStructure,
    } kind = Unknown;
    uint32_t elem = 0;
    uint32_t count = 0;  ///< vector components, matrix columns, or (array) the length constant id
    uint32_t width = 0;  ///< integer/float component width in bits
    bool is_signed = false;
    uint32_t storage = 0;
    uint32_t dim = 0;    ///< SpvDim
    bool depth = false;
    bool arrayed = false;
    bool ms = false;
    uint32_t sampled = 0; ///< 0 unknown, 1 sampled, 2 storage
    uint32_t image_format = 0; ///< SpvImageFormat
    std::vector<uint32_t> members;
};

struct Decoration {
    int32_t location = -1;
    int32_t component = -1;
    int32_t binding = -1;
    int32_t set = -1;
    int32_t builtin = -1;
    int32_t offset = -1;
    int32_t array_stride = -1;
    int32_t matrix_stride = -1;
    bool block = false;
    bool buffer_block = false;
    bool non_writable = false;
    bool non_readable = false;
    std::string semantic;
};

struct Variable {
    uint32_t type = 0;
    uint32_t storage = 0;
};

struct Entry {
    uint32_t model = 0;
    uint32_t function = 0;
    std::string name;
    std::vector<uint32_t> interface;
};

struct Parser {
    std::unordered_map<uint32_t, TypeInfo> types;
    std::unordered_map<uint32_t, Decoration> decorations;            // by id
    std::unordered_map<uint64_t, Decoration> member_decorations;     // (struct id << 32) | member
    std::unordered_map<uint32_t, std::string> names;
    std::unordered_map<uint64_t, std::string> member_names;
    std::unordered_map<uint32_t, std::string> string_ids;
    std::unordered_map<uint32_t, uint64_t> constants;
    std::unordered_map<uint32_t, Variable> variables;
    std::unordered_map<uint32_t, std::string> ext_imports;
    struct Access {
        uint32_t base = 0;   ///< the variable the chain starts at
        int32_t member = -1; ///< the struct member selected, -1 for the variable itself
        uint32_t pointer = 0; ///< the pointer type of this access
    };
    std::unordered_map<uint32_t, Access> derived; // access-chain result -> its base
    std::unordered_map<uint32_t, uint32_t> image_origin; // loaded/sampled image ssa id -> variable id
    std::unordered_map<uint32_t, uint32_t> var_reads;
    std::unordered_map<uint32_t, uint32_t> var_writes;
    std::unordered_set<uint64_t> stored;
    std::vector<Entry> entries;
    std::unordered_map<uint32_t, uint32_t> local_size[3];

    Access BaseAccess(uint32_t id) const {
        Access access;
        access.base = id;
        const auto variable = variables.find(id);
        if (variable != variables.end()) {
            access.pointer = variable->second.type;
            return access;
        }
        for (int depth = 0; depth < 8; ++depth) {
            const auto it = derived.find(id);
            if (it == derived.end()) {
                break;
            }
            access = it->second;
            id = access.base;
        }
        return access;
    }

    static uint64_t MemberKey(uint32_t id, int32_t member) {
        return (static_cast<uint64_t>(id) << 32) | static_cast<uint32_t>(member + 1);
    }

    const Decoration* DecorationOf(uint32_t id) const {
        const auto it = decorations.find(id);
        return it != decorations.end() ? &it->second : nullptr;
    }

    Decoration& DecorationFor(uint32_t id) { return decorations[id]; }

    const Decoration* MemberDecorationOf(uint32_t id, int32_t member) const {
        const auto it = member_decorations.find(MemberKey(id, member));
        return it != member_decorations.end() ? &it->second : nullptr;
    }

    Decoration& MemberDecorationFor(uint32_t id, int32_t member) {
        return member_decorations[MemberKey(id, member)];
    }

    /// Bytes a value of `id` occupies; 0 when it cannot be known without the pipeline.
    uint64_t TypeSize(uint32_t id, int depth = 0) const;
    /// Bytes of a struct member, honouring Offset/MatrixStride.
    uint64_t MemberSize(uint32_t struct_id, uint32_t member, int depth) const;
    uint64_t StructSize(uint32_t id, int depth) const;
    uint64_t ArrayLength(uint32_t id) const;
    std::string TypeString(uint32_t id, int depth = 0) const;
    uint32_t TypeWidth(uint32_t id, int depth = 0) const;
};

uint64_t Parser::ArrayLength(uint32_t id) const {
    const TypeInfo& type = types.at(id);
    if (type.kind != TypeInfo::Array) {
        return 0;
    }
    const auto it = constants.find(type.count);
    return it != constants.end() ? it->second : 0;
}

uint64_t Parser::MemberSize(uint32_t struct_id, uint32_t member, int depth) const {
    const auto type_it = types.find(struct_id);
    if (type_it == types.end() || member >= type_it->second.members.size() || depth > 8) {
        return 0;
    }
    const uint32_t member_type = type_it->second.members[member];
    const Decoration* decoration = MemberDecorationOf(struct_id, static_cast<int32_t>(member));
    if (decoration != nullptr && decoration->matrix_stride > 0) {
        const auto member_it = types.find(member_type);
        if (member_it != types.end() && member_it->second.kind == TypeInfo::Matrix) {
            return static_cast<uint64_t>(decoration->matrix_stride) * member_it->second.count;
        }
    }
    return TypeSize(member_type, depth + 1);
}

uint64_t Parser::TypeSize(uint32_t id, int depth) const {
    const auto it = types.find(id);
    if (it == types.end() || depth > 8) {
        return 0;
    }
    const TypeInfo& type = it->second;
    switch (type.kind) {
    case TypeInfo::Bool:
        return 4;
    case TypeInfo::Int:
    case TypeInfo::Float:
        return type.width / 8;
    case TypeInfo::Vector:
        return static_cast<uint64_t>(type.count) * TypeSize(type.elem, depth + 1);
    case TypeInfo::Matrix:
        return static_cast<uint64_t>(type.count) * TypeSize(type.elem, depth + 1);
    case TypeInfo::Array: {
        const uint64_t length = ArrayLength(id);
        const auto decoration = DecorationOf(id);
        const uint64_t stride = decoration != nullptr && decoration->array_stride > 0
                                    ? static_cast<uint64_t>(decoration->array_stride)
                                    : TypeSize(type.elem, depth + 1);
        return length * stride;
    }
    case TypeInfo::RuntimeArray:
        return 0;
    case TypeInfo::Struct:
        return StructSize(id, depth + 1);
    default:
        return 0;
    }
}

uint64_t Parser::StructSize(uint32_t id, int depth) const {
    const auto it = types.find(id);
    if (it == types.end() || depth > 8) {
        return 0;
    }
    const TypeInfo& type = it->second;
    uint64_t end = 0;
    uint64_t running = 0;
    for (uint32_t member = 0; member < type.members.size(); ++member) {
        const Decoration* decoration = MemberDecorationOf(id, static_cast<int32_t>(member));
        const uint64_t offset =
            decoration != nullptr && decoration->offset >= 0
                ? static_cast<uint64_t>(decoration->offset)
                : running;
        const uint64_t size = MemberSize(id, member, depth);
        end = std::max(end, offset + size);
        running = offset + size;
    }
    return end;
}

std::string Parser::TypeString(uint32_t id, int depth) const {
    const auto it = types.find(id);
    if (it == types.end() || depth > 8) {
        return "?";
    }
    const TypeInfo& type = it->second;
    switch (type.kind) {
    case TypeInfo::Void:
        return "void";
    case TypeInfo::Bool:
        return "bool";
    case TypeInfo::Int:
        if (type.width == 32) {
            return type.is_signed ? "int" : "uint";
        }
        return (type.is_signed ? "i" : "u") + std::to_string(type.width);
    case TypeInfo::Float:
        if (type.width == 32) {
            return "float";
        }
        if (type.width == 16) {
            return "half";
        }
        if (type.width == 64) {
            return "double";
        }
        return "f" + std::to_string(type.width);
    case TypeInfo::Vector: {
        const auto component_it = types.find(type.elem);
        if (component_it == types.end()) {
            return "vec?";
        }
        const TypeInfo& component = component_it->second;
        const std::string count_text = std::to_string(type.count);
        if (component.kind == TypeInfo::Float) {
            if (component.width == 16) {
                return "f16vec" + count_text;
            }
            if (component.width == 64) {
                return "f64vec" + count_text;
            }
            return "vec" + count_text;
        }
        if (component.kind == TypeInfo::Int) {
            return (component.is_signed ? "ivec" : "uvec") + count_text;
        }
        if (component.kind == TypeInfo::Bool) {
            return "bvec" + count_text;
        }
        return "vec" + count_text;
    }
    case TypeInfo::Matrix: {
        const auto column_it = types.find(type.elem);
        if (column_it == types.end()) {
            return "mat?";
        }
        const auto row_it = types.find(column_it->second.elem);
        const uint32_t width = row_it != types.end() ? row_it->second.width : 32;
        return "mat" + std::to_string(type.count) + "x" +
               std::to_string(column_it->second.count) +
               (width == 16 ? "f16" : width == 64 ? "f64" : "");
    }
    case TypeInfo::Array:
        return TypeString(type.elem, depth + 1) + "[" + std::to_string(ArrayLength(id)) + "]";
    case TypeInfo::RuntimeArray:
        return TypeString(type.elem, depth + 1) + "[]";
    case TypeInfo::Struct:
        return "struct";
    case TypeInfo::Image:
        return "image";
    case TypeInfo::Sampler:
        return "sampler";
    case TypeInfo::SampledImage:
        return "sampled_image";
    case TypeInfo::Pointer:
        return TypeString(type.elem, depth + 1);
    default:
        return "?";
    }
}

uint32_t Parser::TypeWidth(uint32_t id, int depth) const {
    const auto it = types.find(id);
    if (it == types.end() || depth > 8) {
        return 0;
    }
    const TypeInfo& type = it->second;
    switch (type.kind) {
    case TypeInfo::Int:
    case TypeInfo::Float:
        return type.width;
    case TypeInfo::Vector:
    case TypeInfo::Matrix:
    case TypeInfo::Array:
    case TypeInfo::RuntimeArray:
    case TypeInfo::Pointer:
        return TypeWidth(type.elem, depth + 1);
    default:
        return 0;
    }
}

/// A NUL-terminated string in instruction words: `out` gets the text, the return value the number
/// of words it occupies (at least one).
size_t ReadString(const uint32_t* words, size_t max_words, std::string* out) {
    const char* bytes = reinterpret_cast<const char*>(words);
    const size_t limit = max_words * 4;
    size_t length = 0;
    while (length < limit && bytes[length] != '\0') {
        ++length;
    }
    if (out != nullptr) {
        *out = std::string(bytes, std::min<size_t>(length, 200));
    }
    return std::max<size_t>(1, std::min(max_words, length / 4 + 1));
}

Stage StageFromExecutionModel(uint32_t model) {
    switch (model) {
    case ExecutionModelVertex:
        return Stage::Vertex;
    case ExecutionModelTessControl:
        return Stage::TessControl;
    case ExecutionModelTessEval:
        return Stage::TessEval;
    case ExecutionModelGeometry:
        return Stage::Geometry;
    case ExecutionModelFragment:
        return Stage::Fragment;
    case ExecutionModelGLCompute:
        return Stage::Compute;
    case ExecutionModelTaskNV:
    case ExecutionModelTaskEXT:
        return Stage::Task;
    case ExecutionModelMeshNV:
    case ExecutionModelMeshEXT:
        return Stage::Mesh;
    case ExecutionModelRayGen:
        return Stage::RayGen;
    case ExecutionModelIntersect:
        return Stage::Intersect;
    case ExecutionModelAnyHit:
        return Stage::AnyHit;
    case ExecutionModelClosestHit:
        return Stage::ClosestHit;
    case ExecutionModelMiss:
        return Stage::Miss;
    case ExecutionModelCallable:
        return Stage::Callable;
    default:
        return Stage::Unknown;
    }
}

const char* DimName(uint32_t dim) {
    switch (dim) {
    case 0:
        return "1d";
    case 1:
        return "2d";
    case 2:
        return "3d";
    case 3:
        return "cube";
    case 4:
        return "rect";
    case 5:
        return "buffer";
    case 6:
        return "subpass";
    default:
        return "?";
    }
}

const char* ImageFormatName(uint32_t format) {
    switch (format) {
    case 0:
        return "";
    case 1:
        return "rgba32f";
    case 2:
        return "rgba16f";
    case 3:
        return "r32f";
    case 4:
        return "rgba8";
    case 5:
        return "rgba8_snorm";
    case 6:
        return "rg32f";
    case 7:
        return "rg16f";
    case 8:
        return "r11f_g11f_b10f";
    case 9:
        return "r16f";
    case 10:
        return "rgba16";
    case 11:
        return "rgb10_a2";
    case 12:
        return "rg16";
    case 13:
        return "rg8";
    case 14:
        return "r16";
    case 15:
        return "r8";
    case 16:
        return "rgba16_snorm";
    case 17:
        return "rg16_snorm";
    case 18:
        return "rg8_snorm";
    case 19:
        return "r16_snorm";
    case 20:
        return "r8_snorm";
    case 21:
        return "rgba32i";
    case 22:
        return "rgba16i";
    case 23:
        return "rgba8i";
    case 24:
        return "r32i";
    case 25:
        return "rg32i";
    case 26:
        return "rg16i";
    case 27:
        return "rg8i";
    case 28:
        return "r16i";
    case 29:
        return "r8i";
    case 30:
        return "rgba32ui";
    case 31:
        return "rgba16ui";
    case 32:
        return "rgba8ui";
    case 33:
        return "r32ui";
    case 34:
        return "rgb10_a2ui";
    case 35:
        return "rg32ui";
    case 36:
        return "rg16ui";
    case 37:
        return "rg8ui";
    case 38:
        return "r16ui";
    case 39:
        return "r8ui";
    case 40:
        return "r64ui";
    case 41:
        return "r64i";
    default:
        return "";
    }
}

const char* SourceLanguageName(uint32_t language) {
    switch (language) {
    case 1:
        return "ESSL";
    case 2:
        return "GLSL";
    case 3:
        return "OpenCL_C";
    case 4:
        return "OpenCL_CPP";
    case 5:
        return "HLSL";
    case 6:
        return "CPP_for_OpenCL";
    case 7:
        return "SYCL";
    case 8:
        return "HERO_C";
    case 9:
        return "NZSL";
    case 10:
        return "WGSL";
    case 11:
        return "Slang";
    default:
        return "Unknown";
    }
}

} // namespace

const char* StageName(Stage stage) {
    switch (stage) {
    case Stage::Vertex:
        return "vertex";
    case Stage::TessControl:
        return "tess_control";
    case Stage::TessEval:
        return "tess_eval";
    case Stage::Geometry:
        return "geometry";
    case Stage::Fragment:
        return "fragment";
    case Stage::Compute:
        return "compute";
    case Stage::Task:
        return "task";
    case Stage::Mesh:
        return "mesh";
    case Stage::RayGen:
        return "raygen";
    case Stage::Intersect:
        return "intersect";
    case Stage::AnyHit:
        return "anyhit";
    case Stage::ClosestHit:
        return "closesthit";
    case Stage::Miss:
        return "miss";
    case Stage::Callable:
        return "callable";
    default:
        return "unknown";
    }
}

std::string BuiltinName(int32_t builtin) {
    switch (builtin) {
    case 0:
        return "Position";
    case 1:
        return "PointSize";
    case 3:
        return "ClipDistance";
    case 4:
        return "CullDistance";
    case 5:
        return "VertexId";
    case 6:
        return "InstanceId";
    case 7:
        return "PrimitiveId";
    case 8:
        return "InvocationId";
    case 9:
        return "Layer";
    case 10:
        return "ViewportIndex";
    case 11:
        return "TessLevelOuter";
    case 12:
        return "TessLevelInner";
    case 13:
        return "TessCoord";
    case 15:
        return "FragCoord";
    case 16:
        return "PointCoord";
    case 17:
        return "FrontFacing";
    case 18:
        return "SampleId";
    case 19:
        return "SamplePosition";
    case 20:
        return "SampleMask";
    case 22:
        return "FragDepth";
    case 23:
        return "HelperInvocation";
    case 24:
        return "NumWorkgroups";
    case 25:
        return "WorkgroupSize";
    case 26:
        return "WorkgroupId";
    case 27:
        return "LocalInvocationId";
    case 28:
        return "GlobalInvocationId";
    case 29:
        return "LocalInvocationIndex";
    case 36:
        return "SubgroupSize";
    case 41:
        return "SubgroupLocalInvocationId";
    case 42:
        return "VertexIndex";
    case 43:
        return "InstanceIndex";
    case 4424:
        return "BaseVertex";
    case 4425:
        return "BaseInstance";
    case 4426:
        return "DrawIndex";
    default:
        return "builtin_" + std::to_string(builtin);
    }
}

const char* DescriptorKindName(DescriptorKind kind) {
    switch (kind) {
    case DescriptorKind::SampledImage:
        return "sampled_image";
    case DescriptorKind::StorageImage:
        return "storage_image";
    case DescriptorKind::TexelBuffer:
        return "texel_buffer";
    case DescriptorKind::Sampler:
        return "sampler";
    case DescriptorKind::UniformBuffer:
        return "uniform_buffer";
    case DescriptorKind::StorageBuffer:
        return "storage_buffer";
    case DescriptorKind::InputAttachment:
        return "input_attachment";
    case DescriptorKind::AccelerationStructure:
        return "acceleration_structure";
    default:
        return "unknown";
    }
}

namespace {

void AddIo(ModuleInfo& info, const Parser& parser, uint32_t variable_id, bool input) {
    const auto variable_it = parser.variables.find(variable_id);
    if (variable_it == parser.variables.end()) {
        return;
    }
    const TypeInfo* pointer = nullptr;
    const auto pointer_it = parser.types.find(variable_it->second.type);
    if (pointer_it != parser.types.end() && pointer_it->second.kind == TypeInfo::Pointer) {
        pointer = &pointer_it->second;
    }
    if (pointer == nullptr) {
        return;
    }
    uint32_t type_id = pointer->elem;
    for (int peel = 0; peel < 4; ++peel) {
        const auto type_it = parser.types.find(type_id);
        if (type_it == parser.types.end()) {
            return;
        }
        if (type_it->second.kind == TypeInfo::Array ||
            type_it->second.kind == TypeInfo::RuntimeArray) {
            type_id = type_it->second.elem;
            continue;
        }
        break;
    }
    const auto type_it = parser.types.find(type_id);
    if (type_it == parser.types.end()) {
        return;
    }
    const TypeInfo& type = type_it->second;
    std::vector<ShaderIo>& list = input ? info.inputs : info.outputs;

    if (type.kind == TypeInfo::Struct) {
        const Decoration* variable_decoration = parser.DecorationOf(variable_id);
        const int32_t base_location =
            variable_decoration != nullptr ? variable_decoration->location : -1;
        for (uint32_t member = 0; member < type.members.size(); ++member) {
            ShaderIo io;
            const Decoration* decoration =
                parser.MemberDecorationOf(type_id, static_cast<int32_t>(member));
            if (decoration != nullptr) {
                io.location = decoration->location;
                io.component = decoration->component;
                io.builtin = decoration->builtin;
                io.semantic = decoration->semantic;
            }
            if (io.location < 0 && io.builtin < 0 && base_location >= 0) {
                io.location = base_location + static_cast<int32_t>(member);
            }
            const auto name = parser.member_names.find(Parser::MemberKey(type_id, static_cast<int32_t>(member)));
            if (name != parser.member_names.end()) {
                io.name = name->second;
            } else if (!io.semantic.empty()) {
                io.name = io.semantic;
            }
            io.type = parser.TypeString(type.members[member]);
            io.width = parser.TypeWidth(type.members[member]);
            list.push_back(std::move(io));
        }
        return;
    }

    ShaderIo io;
    if (const Decoration* decoration = parser.DecorationOf(variable_id); decoration != nullptr) {
        io.location = decoration->location;
        io.component = decoration->component;
        io.builtin = decoration->builtin;
        io.semantic = decoration->semantic;
    }
    const auto name = parser.names.find(variable_id);
    if (name != parser.names.end()) {
        io.name = name->second;
    } else if (!io.semantic.empty()) {
        io.name = io.semantic;
    }
    io.type = parser.TypeString(type_id);
    io.width = parser.TypeWidth(type_id);
    list.push_back(std::move(io));
}

void AddDescriptors(ModuleInfo& info, Parser& parser) {
    for (const auto& [variable_id, variable] : parser.variables) {
        const uint32_t storage = variable.storage;
        if (storage != StorageUniformConstant && storage != StorageUniform &&
            storage != StorageStorageBuffer) {
            continue;
        }
        const auto pointer_it = parser.types.find(variable.type);
        if (pointer_it == parser.types.end() || pointer_it->second.kind != TypeInfo::Pointer) {
            continue;
        }
        Descriptor descriptor;
        if (const Decoration* decoration = parser.DecorationOf(variable_id); decoration != nullptr) {
            descriptor.set = decoration->set >= 0 ? static_cast<uint32_t>(decoration->set) : 0;
            descriptor.binding =
                decoration->binding >= 0 ? static_cast<uint32_t>(decoration->binding) : 0;
            descriptor.non_readable = decoration->non_readable;
            descriptor.non_writable = decoration->non_writable;
        }
        if (const auto reads_it = parser.var_reads.find(variable_id);
            reads_it != parser.var_reads.end()) {
            descriptor.reads = reads_it->second;
        }
        if (const auto writes_it = parser.var_writes.find(variable_id);
            writes_it != parser.var_writes.end()) {
            descriptor.writes = writes_it->second;
        }
        const auto name = parser.names.find(variable_id);
        if (name != parser.names.end()) {
            descriptor.name = name->second;
        }
        uint32_t type_id = pointer_it->second.elem;
        for (int peel = 0; peel < 4; ++peel) {
            const auto type_it = parser.types.find(type_id);
            if (type_it == parser.types.end()) {
                break;
            }
            if (type_it->second.kind == TypeInfo::Array) {
                descriptor.arrayed = true;
                descriptor.array_count = static_cast<uint32_t>(parser.ArrayLength(type_id));
                type_id = type_it->second.elem;
                continue;
            }
            if (type_it->second.kind == TypeInfo::RuntimeArray) {
                descriptor.arrayed = true;
                descriptor.runtime_array = true;
                type_id = type_it->second.elem;
                continue;
            }
            break;
        }
        const auto type_it = parser.types.find(type_id);
        if (type_it == parser.types.end()) {
            continue;
        }
        const TypeInfo& type = type_it->second;
        switch (type.kind) {
        case TypeInfo::SampledImage: {
            descriptor.kind = DescriptorKind::SampledImage;
            const auto image = parser.types.find(type.elem);
            if (image != parser.types.end()) {
                descriptor.dim = DimName(image->second.dim);
                descriptor.depth = image->second.depth != 0;
                descriptor.arrayed = descriptor.arrayed || image->second.arrayed;
                descriptor.image_format = ImageFormatName(image->second.image_format);
            }
            break;
        }
        case TypeInfo::Image:
            descriptor.kind = type.dim == 6       ? DescriptorKind::InputAttachment
                             : type.sampled == 2 ? DescriptorKind::StorageImage
                             : type.dim == 5     ? DescriptorKind::TexelBuffer
                                                 : DescriptorKind::SampledImage;
            descriptor.dim = DimName(type.dim);
            descriptor.depth = type.depth != 0;
            descriptor.arrayed = descriptor.arrayed || type.arrayed;
            descriptor.image_format = ImageFormatName(type.image_format);
            break;
        case TypeInfo::Sampler:
            descriptor.kind = DescriptorKind::Sampler;
            break;
        case TypeInfo::Struct:
        case TypeInfo::Array:
        case TypeInfo::RuntimeArray: {
            const bool buffer_block = type.kind == TypeInfo::Struct &&
                                      parser.DecorationOf(type_id) != nullptr &&
                                      parser.DecorationOf(type_id)->buffer_block;
            descriptor.kind = storage == StorageStorageBuffer || buffer_block
                                  ? DescriptorKind::StorageBuffer
                                  : DescriptorKind::UniformBuffer;
            const uint32_t struct_id = type.kind == TypeInfo::Struct ? type_id : type.elem;
            const auto struct_it = parser.types.find(struct_id);
            if (struct_it != parser.types.end() && struct_it->second.kind == TypeInfo::Struct) {
                descriptor.size = static_cast<uint32_t>(parser.StructSize(struct_id, 0));
                descriptor.members = static_cast<uint32_t>(struct_it->second.members.size());
            }
            break;
        }
        case TypeInfo::AccelerationStructure:
            descriptor.kind = DescriptorKind::AccelerationStructure;
            break;
        default:
            if (storage == StorageUniform && type.kind == TypeInfo::SampledImage) {
                descriptor.kind = DescriptorKind::SampledImage;
            }
            break;
        }
        info.descriptors.push_back(std::move(descriptor));
    }
}

} // namespace

bool ParseSpirv(const uint32_t* words, size_t size, ModuleInfo* out) {
    if (words == nullptr || out == nullptr || size < 5 * 4) {
        return false;
    }
    if (words[0] != 0x07230203u) {
        return false;
    }
    const size_t count = size / 4;
    Parser parser;
    bool damaged = false;

    for (size_t at = 5; at < count;) {
        const uint32_t head = words[at];
        const uint32_t length = head >> 16;
        const uint32_t opcode = head & 0xffffu;
        if (length == 0 || at + length > count) {
            damaged = true;
            break;
        }
        const uint32_t* w = &words[at];
        switch (opcode) {
        case OpString: {
            if (length >= 3) {
                std::string text;
                ReadString(w + 2, length - 2, &text);
                parser.string_ids[w[1]] = std::move(text);
            }
            break;
        }
        case OpSource: {
            if (length >= 3) {
                out->source_language = SourceLanguageName(w[1]);
                if (length >= 4) {
                    const auto file = parser.string_ids.find(w[3]);
                    if (file != parser.string_ids.end()) {
                        out->source_file = file->second;
                    }
                }
            }
            break;
        }
        case OpName: {
            if (length >= 3) {
                std::string text;
                ReadString(w + 2, length - 2, &text);
                parser.names[w[1]] = std::move(text);
            }
            break;
        }
        case OpMemberName: {
            if (length >= 4) {
                std::string text;
                ReadString(w + 3, length - 3, &text);
                parser.member_names[Parser::MemberKey(w[1], static_cast<int32_t>(w[2]))] =
                    std::move(text);
            }
            break;
        }
        case OpExtInstImport: {
            if (length >= 3) {
                std::string text;
                ReadString(w + 2, length - 2, &text);
                parser.ext_imports[w[1]] = std::move(text);
            }
            break;
        }
        case OpEntryPoint: {
            if (length >= 4) {
                Entry entry;
                entry.model = w[1];
                entry.function = w[2];
                std::string name;
                const size_t name_words = ReadString(w + 3, length - 3, &name);
                entry.name = std::move(name);
                const size_t interface_at = 3 + name_words;
                for (size_t i = interface_at; i < length; ++i) {
                    entry.interface.push_back(w[i]);
                }
                parser.entries.push_back(std::move(entry));
            }
            break;
        }
        case OpCapability:
            if (length >= 2) {
                switch (w[1]) {
                case CapabilityRayQueryProvisionalKHR:
                case CapabilityRayQueryKHR:
                    out->ray_query = true;
                    break;
                case CapabilityRayTracingKHR:
                case CapabilityRayTracingNV:
                case CapabilityRayTracingProvisionalKHR:
                    out->ray_tracing = true;
                    break;
                default:
                    break;
                }
            }
            break;
        case OpExecutionMode:
        case OpExecutionModeId: {
            if (length >= 4 && (w[2] == ExecutionModeLocalSize || w[2] == ExecutionModeLocalSizeId)) {
                const uint32_t function = w[1];
                uint32_t sizes[3] = {1, 1, 1};
                for (uint32_t i = 0; i < 3 && 3 + i < length; ++i) {
                    if (w[2] == ExecutionModeLocalSize) {
                        sizes[i] = w[3 + i];
                    } else {
                        const auto constant = parser.constants.find(w[3 + i]);
                        sizes[i] = constant != parser.constants.end()
                                       ? static_cast<uint32_t>(constant->second)
                                       : 0;
                    }
                }
                for (uint32_t i = 0; i < 3; ++i) {
                    parser.local_size[i][function] = sizes[i];
                }
            }
            break;
        }
        case OpTypeVoid:
            if (length >= 2) {
                parser.types[w[1]].kind = TypeInfo::Void;
            }
            break;
        case OpTypeBool:
            if (length >= 2) {
                parser.types[w[1]].kind = TypeInfo::Bool;
            }
            break;
        case OpTypeInt:
            if (length >= 4) {
                TypeInfo& type = parser.types[w[1]];
                type.kind = TypeInfo::Int;
                type.width = w[2];
                type.is_signed = w[3] != 0;
            }
            break;
        case OpTypeFloat:
            if (length >= 3) {
                TypeInfo& type = parser.types[w[1]];
                type.kind = TypeInfo::Float;
                type.width = w[2];
            }
            break;
        case OpTypeVector:
            if (length >= 4) {
                TypeInfo& type = parser.types[w[1]];
                type.kind = TypeInfo::Vector;
                type.elem = w[2];
                type.count = w[3];
            }
            break;
        case OpTypeMatrix:
            if (length >= 4) {
                TypeInfo& type = parser.types[w[1]];
                type.kind = TypeInfo::Matrix;
                type.elem = w[2];
                type.count = w[3];
            }
            break;
        case OpTypeImage:
            if (length >= 9) {
                TypeInfo& type = parser.types[w[1]];
                type.kind = TypeInfo::Image;
                type.elem = w[2];
                type.dim = w[3];
                type.depth = w[4] != 0;
                type.arrayed = w[5] != 0;
                type.ms = w[6] != 0;
                type.sampled = w[7];
                type.image_format = w[8];
            }
            break;
        case OpTypeSampler:
            if (length >= 2) {
                parser.types[w[1]].kind = TypeInfo::Sampler;
            }
            break;
        case OpTypeSampledImage:
            if (length >= 3) {
                TypeInfo& type = parser.types[w[1]];
                type.kind = TypeInfo::SampledImage;
                type.elem = w[2];
            }
            break;
        case OpTypeArray:
            if (length >= 4) {
                TypeInfo& type = parser.types[w[1]];
                type.kind = TypeInfo::Array;
                type.elem = w[2];
                type.count = w[3];
            }
            break;
        case OpTypeRuntimeArray:
            if (length >= 3) {
                TypeInfo& type = parser.types[w[1]];
                type.kind = TypeInfo::RuntimeArray;
                type.elem = w[2];
            }
            break;
        case OpTypeStruct:
            if (length >= 2) {
                TypeInfo& type = parser.types[w[1]];
                type.kind = TypeInfo::Struct;
                type.members.assign(w + 2, w + length);
            }
            break;
        case OpTypePointer:
            if (length >= 4) {
                TypeInfo& type = parser.types[w[1]];
                type.kind = TypeInfo::Pointer;
                type.storage = w[2];
                type.elem = w[3];
            }
            break;
        case OpTypeAccelerationStructureKHR:
            if (length >= 2) {
                parser.types[w[1]].kind = TypeInfo::AccelerationStructure;
                out->acceleration_structure = true;
            }
            break;
        case OpTypeRayQueryKHR:
            out->ray_query = true;
            break;
        case OpConstant:
        case OpSpecConstant:
            if (length >= 4) {
                const auto type = parser.types.find(w[1]);
                const uint32_t bits = type != parser.types.end() ? type->second.width : 32;
                uint64_t value = w[3];
                if (bits == 64 && length >= 5) {
                    value = static_cast<uint64_t>(w[3]) | (static_cast<uint64_t>(w[4]) << 32);
                }
                parser.constants[w[2]] = value;
            }
            break;
        case OpVariable:
            if (length >= 4) {
                parser.variables[w[2]] = Variable{w[1], w[3]};
            }
            break;
        case OpAccessChain:
        case OpInBoundsAccessChain:
            if (length >= 4) {
                const Parser::Access base = parser.BaseAccess(w[3]);
                Parser::Access access = base;
                access.pointer = w[1];
                // The first indices select array elements; the next selects a struct member.
                uint32_t pointee = 0;
                const auto pointer = parser.types.find(base.pointer);
                if (pointer != parser.types.end() && pointer->second.kind == TypeInfo::Pointer) {
                    pointee = pointer->second.elem;
                }
                uint32_t array_dimensions = 0;
                for (int peel = 0; peel < 8; ++peel) {
                    const auto type = parser.types.find(pointee);
                    if (type == parser.types.end()) {
                        break;
                    }
                    if (type->second.kind == TypeInfo::Array ||
                        type->second.kind == TypeInfo::RuntimeArray) {
                        pointee = type->second.elem;
                        ++array_dimensions;
                        continue;
                    }
                    break;
                }
                const auto struct_type = parser.types.find(pointee);
                const uint32_t member_index_at = 4 + array_dimensions;
                if (member_index_at < length && struct_type != parser.types.end() &&
                    struct_type->second.kind == TypeInfo::Struct) {
                    const auto constant = parser.constants.find(w[member_index_at]);
                    if (constant != parser.constants.end()) {
                        access.member = static_cast<int32_t>(constant->second);
                    }
                }
                parser.derived[w[2]] = access;
            }
            break;
        case OpStore:
            if (length >= 3) {
                const Parser::Access access = parser.BaseAccess(w[1]);
                parser.stored.insert(Parser::MemberKey(access.base, access.member));
            }
            break;
        case OpLoad:
            if (length >= 4) {
                const Parser::Access access = parser.BaseAccess(w[3]);
                if (parser.variables.find(access.base) != parser.variables.end()) {
                    parser.image_origin[w[2]] = access.base;
                } else if (const auto origin = parser.image_origin.find(w[3]);
                           origin != parser.image_origin.end()) {
                    parser.image_origin[w[2]] = origin->second;
                }
            }
            break;
        case OpCopyObject:
            if (length >= 4) {
                if (const auto origin = parser.image_origin.find(w[3]);
                    origin != parser.image_origin.end()) {
                    parser.image_origin[w[2]] = origin->second;
                } else {
                    const Parser::Access access = parser.BaseAccess(w[3]);
                    if (parser.variables.find(access.base) != parser.variables.end()) {
                        parser.image_origin[w[2]] = access.base;
                    }
                }
            }
            break;
        case OpSampledImage:
            if (length >= 5) {
                if (const auto origin = parser.image_origin.find(w[3]);
                    origin != parser.image_origin.end()) {
                    parser.image_origin[w[2]] = origin->second;
                }
            }
            break;
        case OpImage:
            if (length >= 4) {
                if (const auto origin = parser.image_origin.find(w[3]);
                    origin != parser.image_origin.end()) {
                    parser.image_origin[w[2]] = origin->second;
                }
            }
            break;
        case OpSelect:
            if (length >= 6) {
                const auto left = parser.image_origin.find(w[4]);
                const auto right = parser.image_origin.find(w[5]);
                if (left != parser.image_origin.end() && right != parser.image_origin.end() &&
                    left->second == right->second) {
                    parser.image_origin[w[2]] = left->second;
                }
            }
            break;
        case OpDecorate: {
            if (length < 3) {
                break;
            }
            Decoration& decoration = parser.DecorationFor(w[1]);
            switch (w[2]) {
            case DecBuiltIn:
                if (length >= 4) {
                    decoration.builtin = static_cast<int32_t>(w[3]);
                }
                break;
            case DecLocation:
                if (length >= 4) {
                    decoration.location = static_cast<int32_t>(w[3]);
                }
                break;
            case DecComponent:
                if (length >= 4) {
                    decoration.component = static_cast<int32_t>(w[3]);
                }
                break;
            case DecBinding:
                if (length >= 4) {
                    decoration.binding = static_cast<int32_t>(w[3]);
                }
                break;
            case DecDescriptorSet:
                if (length >= 4) {
                    decoration.set = static_cast<int32_t>(w[3]);
                }
                break;
            case DecOffset:
                if (length >= 4) {
                    decoration.offset = static_cast<int32_t>(w[3]);
                }
                break;
            case DecArrayStride:
                if (length >= 4) {
                    decoration.array_stride = static_cast<int32_t>(w[3]);
                }
                break;
            case DecMatrixStride:
                if (length >= 4) {
                    decoration.matrix_stride = static_cast<int32_t>(w[3]);
                }
                break;
            case DecBlock:
                decoration.block = true;
                break;
            case DecBufferBlock:
                decoration.buffer_block = true;
                break;
            case DecNonWritable:
                decoration.non_writable = true;
                break;
            case DecNonReadable:
                decoration.non_readable = true;
                break;
            case DecUserSemantic:
                if (length >= 4) {
                    ReadString(w + 3, length - 3, &decoration.semantic);
                }
                break;
            default:
                break;
            }
            break;
        }
        case OpMemberDecorate: {
            if (length < 4) {
                break;
            }
            Decoration& decoration =
                parser.MemberDecorationFor(w[1], static_cast<int32_t>(w[2]));
            switch (w[3]) {
            case DecBuiltIn:
                if (length >= 5) {
                    decoration.builtin = static_cast<int32_t>(w[4]);
                }
                break;
            case DecLocation:
                if (length >= 5) {
                    decoration.location = static_cast<int32_t>(w[4]);
                }
                break;
            case DecComponent:
                if (length >= 5) {
                    decoration.component = static_cast<int32_t>(w[4]);
                }
                break;
            case DecOffset:
                if (length >= 5) {
                    decoration.offset = static_cast<int32_t>(w[4]);
                }
                break;
            case DecMatrixStride:
                if (length >= 5) {
                    decoration.matrix_stride = static_cast<int32_t>(w[4]);
                }
                break;
            case DecUserSemantic:
                if (length >= 5) {
                    ReadString(w + 4, length - 4, &decoration.semantic);
                }
                break;
            default:
                break;
            }
            break;
        }
        default:
            break;
        }

        // Histogram of the instructions that distinguish shader roles.
        ++out->ops.total;
        switch (opcode) {
        case 95:
        case 313:
            ++out->ops.fetches;
            [[fallthrough]];
        case 87:
        case 88:
        case 89:
        case 90:
        case 91:
        case 92:
        case 93:
        case 94:
        case 305:
        case 306:
        case 307:
        case 308:
        case 309:
        case 310:
        case 311:
        case 312:
            ++out->ops.samples;
            if (length >= 4) {
                if (const auto origin = parser.image_origin.find(w[3]);
                    origin != parser.image_origin.end()) {
                    ++parser.var_reads[origin->second];
                }
            }
            break;
        case 96:
        case 97:
        case 314:
        case 315:
            ++out->ops.gathers;
            ++out->ops.samples;
            if (length >= 4) {
                if (const auto origin = parser.image_origin.find(w[3]);
                    origin != parser.image_origin.end()) {
                    ++parser.var_reads[origin->second];
                }
            }
            break;
        case 98:
        case 320: // OpImageSparseRead
            ++out->ops.image_reads;
            if (length >= 4) {
                if (const auto origin = parser.image_origin.find(w[3]);
                    origin != parser.image_origin.end()) {
                    ++parser.var_reads[origin->second];
                }
            }
            break;
        case 99:
            ++out->ops.image_writes;
            if (length >= 4) {
                if (const auto origin = parser.image_origin.find(w[1]);
                    origin != parser.image_origin.end()) {
                    ++parser.var_writes[origin->second];
                }
            }
            break;
        case 103:
        case 104:
            ++out->ops.image_queries;
            break;
        case 148:
            ++out->ops.dot;
            break;
        case 144:
        case 145:
        case 146:
        case 147:
            ++out->ops.matrix;
            break;
        case 252:
        case 4416:
        case 5380:
            ++out->ops.discard;
            break;
        case 207:
        case 208:
        case 209:
        case 210:
        case 211:
        case 212:
        case 213:
        case 214:
        case 215:
            ++out->ops.derivatives;
            break;
        case 227:
        case 228:
        case 229:
        case 230:
        case 231:
        case 232:
        case 233:
        case 234:
        case 235:
        case 236:
        case 237:
        case 238:
        case 239:
        case 240:
        case 241:
        case 242:
        case 243:
        case 244:
        case 5614:
        case 5615:
        case 6035:
            ++out->ops.atomics;
            break;
        case 224:
        case 225:
            ++out->ops.barriers;
            break;
        case 246:
            ++out->ops.loops;
            break;
        case 249:
        case 250:
        case 251:
            ++out->ops.branches;
            break;
        case OpTraceRayKHR:
            ++out->ops.ray_queries;
            ++out->ops.trace_rays;
            out->ray_tracing = true;
            break;
        case OpExecuteCallableKHR:
            ++out->ops.ray_queries;
            break;
        case OpConvertUToAccelerationStructureKHR:
            ++out->ops.ray_queries;
            out->acceleration_structure = true;
            break;
        case OpIgnoreIntersectionKHR:
        case OpTerminateRayKHR:
        case OpReportIntersectionKHR:
            ++out->ops.ray_queries;
            out->ray_tracing = true;
            break;
        case OpExtInst:
            if (length >= 5) {
                const auto set = parser.ext_imports.find(w[3]);
                const uint32_t instruction = w[4];
                if (set != parser.ext_imports.end() && set->second == "GLSL.std.450") {
                    if (instruction >= 26 && instruction <= 30) {
                        ++out->ops.exp_log;
                    } else if (instruction == 37 || instruction == 40 || instruction == 43 ||
                               instruction == 79 || instruction == 80 || instruction == 81) {
                        ++out->ops.clamps;
                    }
                }
            }
            break;
        default:
            if (opcode >= 333 && opcode <= 366) {
                ++out->ops.subgroup;
            } else if ((opcode >= 4473 && opcode <= 4479) ||
                       opcode == OpRayQueryGetIntersectionTriangleVertexPositionsKHR ||
                       (opcode >= 6016 && opcode <= 6032)) {
                // OpRayQueryInitializeKHR .. OpRayQueryGetIntersectionTypeKHR and the
                // OpRayQueryGet* accessors: the module traces rays inline (DXR 1.1 / ray query).
                ++out->ops.ray_queries;
                out->ray_query = true;
            }
            break;
        }
        at += length;
    }

    out->entry_points = static_cast<uint32_t>(parser.entries.size());
    if (!parser.entries.empty()) {
        const Entry& entry = parser.entries.front();
        out->entry = entry.name;
        out->stage = StageFromExecutionModel(entry.model);
        if (out->stage == Stage::RayGen || out->stage == Stage::Intersect ||
            out->stage == Stage::AnyHit || out->stage == Stage::ClosestHit ||
            out->stage == Stage::Miss || out->stage == Stage::Callable) {
            out->ray_tracing = true;
        }
        const auto local = parser.local_size[0].find(entry.function);
        if (local != parser.local_size[0].end()) {
            out->local_size[0] = local->second;
            out->local_size[1] = parser.local_size[1].at(entry.function);
            out->local_size[2] = parser.local_size[2].at(entry.function);
        }
        std::unordered_set<uint32_t> interface;
        for (const uint32_t id : entry.interface) {
            interface.insert(id);
        }
        const bool filter = !interface.empty();
        for (const auto& [variable_id, variable] : parser.variables) {
            if (filter && interface.find(variable_id) == interface.end()) {
                continue;
            }
            if (variable.storage == StorageInput) {
                AddIo(*out, parser, variable_id, true);
            } else if (variable.storage == StorageOutput) {
                AddIo(*out, parser, variable_id, false);
            }
        }
    } else {
        for (const auto& [variable_id, variable] : parser.variables) {
            if (variable.storage == StorageInput) {
                AddIo(*out, parser, variable_id, true);
            } else if (variable.storage == StorageOutput) {
                AddIo(*out, parser, variable_id, false);
            }
        }
    }

    AddDescriptors(*out, parser);

    uint64_t workgroup_bytes = 0;
    for (const auto& [variable_id, variable] : parser.variables) {
        if (variable.storage != StoragePushConstant && variable.storage != StorageWorkgroup) {
            continue;
        }
        const auto pointer_it = parser.types.find(variable.type);
        if (pointer_it == parser.types.end() || pointer_it->second.kind != TypeInfo::Pointer) {
            continue;
        }
        const uint32_t type_id = pointer_it->second.elem;
        const auto type_it = parser.types.find(type_id);
        if (type_it == parser.types.end()) {
            continue;
        }
        const uint64_t size_bytes = parser.TypeSize(type_id);
        if (variable.storage == StoragePushConstant) {
            out->push_bytes = static_cast<uint32_t>(size_bytes);
            if (type_it->second.kind == TypeInfo::Struct) {
                out->push_members = static_cast<uint32_t>(type_it->second.members.size());
            }
        } else {
            workgroup_bytes += size_bytes;
        }
    }
    out->workgroup_bytes = workgroup_bytes > 0xffffffffu ? 0xffffffffu
                                                         : static_cast<uint32_t>(workgroup_bytes);

    for (const auto& entry : parser.string_ids) {
        if (!entry.second.empty() && out->strings.size() < 4) {
            out->strings.push_back(entry.second);
        }
    }
    std::sort(out->strings.begin(), out->strings.end());
    std::sort(out->descriptors.begin(), out->descriptors.end(),
              [](const Descriptor& a, const Descriptor& b) {
                  return a.set != b.set ? a.set < b.set : a.binding < b.binding;
              });

    std::unordered_set<int32_t> output_locations;
    for (const ShaderIo& io : out->outputs) {
        if (io.location >= 0) {
            output_locations.insert(io.location);
        }
        if (io.builtin == 0) {
            out->position_output = true;
        }
    }
    // A declared built-in is not necessarily written (glslang lists gl_PointSize and
    // gl_ClipDistance in every vertex shader's interface); only a store counts.
    for (const uint64_t key : parser.stored) {
        const uint32_t id = static_cast<uint32_t>(key >> 32);
        const int32_t member = static_cast<int32_t>(key & 0xffffffffu) - 1;
        const auto variable = parser.variables.find(id);
        if (variable == parser.variables.end() || variable->second.storage != StorageOutput) {
            continue;
        }
        const Decoration* decoration = nullptr;
        if (member >= 0) {
            const auto pointer = parser.types.find(variable->second.type);
            uint32_t pointee = pointer != parser.types.end() ? pointer->second.elem : 0;
            for (int peel = 0; peel < 4; ++peel) {
                const auto type = parser.types.find(pointee);
                if (type == parser.types.end()) {
                    break;
                }
                if (type->second.kind == TypeInfo::Array ||
                    type->second.kind == TypeInfo::RuntimeArray) {
                    pointee = type->second.elem;
                    continue;
                }
                break;
            }
            decoration = parser.MemberDecorationOf(pointee, member);
        } else {
            decoration = parser.DecorationOf(id);
        }
        if (decoration == nullptr) {
            continue;
        }
        if (decoration->builtin == 22) {
            out->frag_depth = true;
        } else if (decoration->builtin == 1) {
            out->point_size_output = true;
        }
    }
    out->color_outputs = out->stage == Stage::Fragment
                             ? static_cast<uint32_t>(output_locations.size())
                             : 0;
    for (const ShaderIo& io : out->inputs) {
        if (io.location >= 0) {
            ++out->regular_inputs;
        }
        if (io.builtin == 15) {
            out->frag_coord = true;
        } else if (io.builtin == 42 || io.builtin == 5) {
            out->vertex_index = true;
        } else if (io.builtin == 43 || io.builtin == 6) {
            out->instance_index = true;
        }
    }
    return !damaged;
}

} // namespace BineShaderMods
