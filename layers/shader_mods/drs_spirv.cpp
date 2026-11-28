// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: modular SPIR-V rewriter for `scale_mode=drs_viewport` (drs_spirv.h).

#include "drs_spirv.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <unordered_set>

namespace BineShaderMods::DrsSpirv {

namespace {

constexpr uint32_t kSpirvMagic = 0x07230203u;

enum : uint32_t {
    OpNop = 0,
    OpSourceContinued = 2,
    OpSource = 3,
    OpSourceExtension = 4,
    OpName = 5,
    OpMemberName = 6,
    OpString = 7,
    OpLine = 8,
    OpExtension = 10,
    OpExtInstImport = 11,
    OpMemoryModel = 14,
    OpEntryPoint = 15,
    OpExecutionMode = 16,
    OpCapability = 17,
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
    OpTypeOpaque = 31,
    OpTypePointer = 32,
    OpTypeFunction = 33,
    OpTypeForwardPointer = 39,
    OpConstant = 43,
    OpConstantComposite = 44,
    OpFunction = 54,
    OpFunctionParameter = 55,
    OpFunctionEnd = 56,
    OpVariable = 59,
    OpLoad = 61,
    OpStore = 62,
    OpCopyMemory = 63,
    OpCopyMemorySized = 64,
    OpAccessChain = 65,
    OpPtrAccessChain = 67,
    OpInBoundsAccessChain = 70,
    OpDecorate = 71,
    OpMemberDecorate = 72,
    OpDecorationGroup = 73,
    OpGroupDecorate = 74,
    OpGroupMemberDecorate = 75,
    OpVectorExtractDynamic = 77,
    OpVectorInsertDynamic = 78,
    OpVectorShuffle = 79,
    OpCompositeConstruct = 80,
    OpCompositeExtract = 81,
    OpCompositeInsert = 82,
    OpCopyObject = 83,
    OpSampledImage = 86,
    OpImageSampleImplicitLod = 87,
    OpImageSampleExplicitLod = 88,
    OpImageSampleDrefImplicitLod = 89,
    OpImageSampleDrefExplicitLod = 90,
    OpImageSampleProjImplicitLod = 91,
    OpImageSampleProjExplicitLod = 92,
    OpImageSampleProjDrefImplicitLod = 93,
    OpImageSampleProjDrefExplicitLod = 94,
    OpImageFetch = 95,
    OpImageGather = 96,
    OpImageDrefGather = 97,
    OpImageRead = 98,
    OpImageWrite = 99,
    OpImage = 100,
    OpImageQuerySizeLod = 103,
    OpImageQuerySize = 104,
    OpConvertFToU = 109,
    OpConvertFToS = 110,
    OpConvertSToF = 111,
    OpConvertUToF = 112,
    OpUConvert = 113,
    OpFConvert = 115,
    OpConvertUToPtr = 120,
    OpBitcast = 124,
    OpSNegate = 126,
    OpFNegate = 127,
    OpIAdd = 128,
    OpFAdd = 129,
    OpFSub = 130,
    OpIMul = 132,
    OpFMul = 133,
    OpFDiv = 136,
    OpVectorTimesScalar = 142,
    OpSelect = 169,
    OpIEqual = 170,
    OpULessThan = 176,
    OpShiftRightLogical = 194,
    OpShiftLeftLogical = 196,
    OpBitwiseXor = 198,
    OpBitwiseAnd = 199,
    OpEmitVertex = 218,
    OpEndPrimitive = 219,
    OpEmitStreamVertex = 220,
    OpEndStreamPrimitive = 221,
    OpControlBarrier = 224,
    OpMemoryBarrier = 225,
    OpAtomicStore = 228,
    OpAtomicOr = 241,
    OpAtomicFlagClear = 235,
    OpPhi = 245,
    OpLoopMerge = 246,
    OpSelectionMerge = 247,
    OpLabel = 248,
    OpBranch = 249,
    OpBranchConditional = 250,
    OpSwitch = 251,
    OpKill = 252,
    OpReturn = 253,
    OpReturnValue = 254,
    OpUnreachable = 255,
    OpLifetimeStart = 256,
    OpLifetimeStop = 257,
    OpImageSparseSampleImplicitLod = 305,
    OpImageSparseSampleExplicitLod = 306,
    OpImageSparseGather = 314,
    OpNoLine = 317,
    OpTypePipeStorage = 322,
    OpModuleProcessed = 330,
    OpExecutionModeId = 331,
    OpDecorateId = 332,
    OpTerminateInvocation = 4416,
    OpTraceRayKHR = 4445,
    OpIgnoreIntersectionKHR = 4448,
    OpTerminateRayKHR = 4449,
    OpExecuteCallableKHR = 4450,
    OpRayQueryInitializeKHR = 4473,
    OpRayQueryTerminateKHR = 4474,
    OpRayQueryGenerateIntersectionKHR = 4475,
    OpRayQueryConfirmIntersectionKHR = 4476,
    OpEmitMeshTasksEXT = 5294,
    OpSetMeshOutputsEXT = 5295,
    OpTypeAccelerationStructureKHR = 5341,
    OpBeginInvocationInterlockEXT = 5364,
    OpEndInvocationInterlockEXT = 5365,
    OpDemoteToHelperInvocation = 5380,
    OpAssumeTrueKHR = 5630,
    OpDecorateString = 5632,
    OpMemberDecorateString = 5633,
    OpGroupNonUniformBroadcastFirst = 338,
};

enum : uint32_t {
    ExecutionModelVertex = 0,
    ExecutionModelTessellationEvaluation = 2,
    ExecutionModelGeometry = 3,
    ExecutionModelFragment = 4,
    ExecutionModelGLCompute = 5,
};

enum : uint32_t {
    StorageClassUniformConstant = 0,
    StorageClassInput = 1,
    StorageClassUniform = 2,
    StorageClassOutput = 3,
    StorageClassFunction = 7,
    StorageClassPushConstant = 9,
    StorageClassPhysicalStorageBuffer = 5349,
    DecorationBlock = 2,
    DecorationArrayStride = 6,
    DecorationBuiltIn = 11,
    DecorationNonWritable = 24,
    DecorationBinding = 33,
    DecorationDescriptorSet = 34,
    DecorationOffset = 35,
    BuiltInPosition = 0,
    BuiltInFragCoord = 15,
    CapabilityInt64 = 11,
    CapabilityGroupNonUniform = 61,
    CapabilityGroupNonUniformBallot = 64,
    CapabilityPhysicalStorageBufferAddresses = 5347,
    ScopeDevice = 1,
    ScopeSubgroup = 3,
    AddressingModelLogical = 0,
    AddressingModelPhysicalStorageBuffer64 = 5348,
    MemoryAccessAligned = 2,
};

struct TypeDesc {
    enum Kind : uint8_t {
        kOther = 0,
        kInt,
        kFloat,
        kVector,
        kImage,
        kSampledImage,
    } kind = kOther;
    uint32_t elem = 0;
    uint32_t count = 0;
    uint32_t width = 0;
    bool is_signed = false;
    uint32_t dim = 0; // 1 = 2D
    uint32_t depth = 0; // 0 = non-depth, 1 = depth, 2 = unknown
    bool arrayed = false;
    bool ms = false;
    uint32_t sampled = 0; // 1 = sampled, 2 = storage
};

bool HasResultTypeAndId(uint32_t opcode) {
    if (opcode >= OpTypeVoid && opcode <= OpTypeFunction) {
        return false;
    }
    switch (opcode) {
    case OpNop:
    case OpSourceContinued:
    case OpSource:
    case OpSourceExtension:
    case OpName:
    case OpMemberName:
    case OpString:
    case OpLine:
    case OpExtension:
    case OpExtInstImport:
    case OpMemoryModel:
    case OpEntryPoint:
    case OpExecutionMode:
    case OpCapability:
    case OpTypeForwardPointer:
    case OpFunctionEnd:
    case OpStore:
    case OpCopyMemory:
    case OpCopyMemorySized:
    case OpDecorate:
    case OpMemberDecorate:
    case OpDecorationGroup:
    case OpGroupDecorate:
    case OpGroupMemberDecorate:
    case OpImageWrite:
    case OpEmitVertex:
    case OpEndPrimitive:
    case OpEmitStreamVertex:
    case OpEndStreamPrimitive:
    case OpControlBarrier:
    case OpMemoryBarrier:
    case OpAtomicStore:
    case OpAtomicFlagClear:
    case OpLoopMerge:
    case OpSelectionMerge:
    case OpLabel:
    case OpBranch:
    case OpBranchConditional:
    case OpSwitch:
    case OpKill:
    case OpReturn:
    case OpReturnValue:
    case OpUnreachable:
    case OpLifetimeStart:
    case OpLifetimeStop:
    case OpNoLine:
    case OpTypePipeStorage:
    case OpModuleProcessed:
    case OpExecutionModeId:
    case OpDecorateId:
    case OpTerminateInvocation:
    case OpTraceRayKHR:
    case OpIgnoreIntersectionKHR:
    case OpTerminateRayKHR:
    case OpExecuteCallableKHR:
    case OpRayQueryInitializeKHR:
    case OpRayQueryTerminateKHR:
    case OpRayQueryGenerateIntersectionKHR:
    case OpRayQueryConfirmIntersectionKHR:
    case OpEmitMeshTasksEXT:
    case OpSetMeshOutputsEXT:
    case OpTypeAccelerationStructureKHR:
    case OpBeginInvocationInterlockEXT:
    case OpEndInvocationInterlockEXT:
    case OpDemoteToHelperInvocation:
    case OpAssumeTrueKHR:
    case OpDecorateString:
    case OpMemberDecorateString:
        return false;
    default:
        return true;
    }
}

uint32_t FloatBits(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

uint32_t FloatToHalfBits(float value) {
    const uint32_t fbits = FloatBits(value);
    const uint32_t sign = (fbits >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((fbits >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = fbits & 0x007fffffu;
    if (exp <= 0) {
        if (exp < -10) {
            return sign;
        }
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t half_bit = 1u << (shift - 1);
        const uint32_t odd_bit = (mant >> shift) & 1u;
        const uint32_t rem = mant & (half_bit - 1u);
        uint32_t sub = mant >> shift;
        if ((mant & half_bit) != 0 && (rem != 0 || odd_bit != 0)) {
            ++sub;
        }
        return sign | (sub & 0x03ffu);
    }
    if (exp >= 31) {
        return sign | 0x7c00u;
    }
    const uint32_t round_bit = 0x00001000u;
    const uint32_t odd_bit = (mant >> 13) & 1u;
    const uint32_t rem = mant & 0x00000fffu;
    if ((mant & round_bit) != 0 && (rem != 0 || odd_bit != 0)) {
        mant += 0x00002000u;
        if ((mant & 0x00800000u) != 0) {
            mant = 0;
            if (exp + 1 >= 31) {
                return sign | 0x7c00u;
            }
            return sign | (static_cast<uint32_t>(exp + 1) << 10);
        }
    }
    return sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
}

bool IsSampleUvOpcode(uint32_t opcode) {
    switch (opcode) {
    case OpImageSampleImplicitLod:
    case OpImageSampleExplicitLod:
    case OpImageGather:
    case OpImageSparseSampleImplicitLod:
    case OpImageSparseSampleExplicitLod:
    case OpImageSparseGather:
    case OpImageSampleProjImplicitLod:
    case OpImageSampleProjExplicitLod:
        return true;
    default:
        return false;
    }
}

bool IsProjSampleOpcode(uint32_t opcode) {
    return opcode == OpImageSampleProjImplicitLod || opcode == OpImageSampleProjExplicitLod;
}

bool IsQuerySizeOpcode(uint32_t opcode) {
    return opcode == OpImageQuerySizeLod || opcode == OpImageQuerySize;
}

bool IsFetchOpcode(uint32_t opcode) { return opcode == OpImageFetch; }

} // namespace

RewriteResult Rewrite(const uint32_t* code, size_t size_bytes, float scale_x, float scale_y) {
    return Rewrite(code, size_bytes, scale_x, scale_y, nullptr, true);
}

RewriteResult Rewrite(const uint32_t* code, size_t size_bytes, float scale_x, float scale_y,
                      const std::vector<uint64_t>* drs_bindings,
                      bool frag_coord_is_render_space) {
    RewriteResult result;
    if (code == nullptr || size_bytes < 20 || (size_bytes % 4) != 0) {
        return result;
    }
    if (code[0] != kSpirvMagic || code[3] == 0) {
        return result;
    }
    if (scale_x <= 0.0f || scale_y <= 0.0f || scale_x > 1.0f || scale_y > 1.0f) {
        return result;
    }
    if (std::fabs(scale_x - 1.0f) < 1e-4f && std::fabs(scale_y - 1.0f) < 1e-4f) {
        return result;
    }

    const size_t word_count = size_bytes / 4;
    std::unordered_map<uint32_t, TypeDesc> types;
    std::unordered_map<uint32_t, uint32_t> value_types;

    // Descriptor attribution: which (set, binding) each sample's image variable comes from, and
    // whether a coordinate was already derived from gl_FragCoord.
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> descriptor_bindings;
    std::unordered_map<uint32_t, uint32_t> set_numbers;
    std::unordered_set<uint32_t> frag_coord_vars;
    std::unordered_map<uint32_t, uint32_t> load_pointers;
    std::unordered_map<uint32_t, uint32_t> access_bases;
    std::unordered_map<uint32_t, uint32_t> sampled_sources;
    std::unordered_map<uint32_t, uint32_t> image_sources;
    std::unordered_map<uint32_t, uint32_t> copy_sources;
    std::unordered_set<uint32_t> frag_derived;
    std::unordered_set<uint32_t> query_derived;
    std::unordered_set<uint32_t> inv_query_derived;
    std::unordered_set<uint64_t> drs_mask;
    if (drs_bindings != nullptr) {
        drs_mask.insert(drs_bindings->begin(), drs_bindings->end());
    }

    uint32_t float32_type = 0;
    uint32_t vec2_float_type = 0;
    uint32_t vec3_float_type = 0;
    uint32_t vec4_float_type = 0;
    uint32_t float16_type = 0;
    uint32_t vec2_float16_type = 0;
    uint32_t vec3_float16_type = 0;
    uint32_t vec4_float16_type = 0;

    bool has_frag_or_comp = false;
    bool has_other_stage = false;
    size_t first_function_at = 0;
    size_t pending_line_at = 0;

    // A coordinate derived from gl_FragCoord is already in render-pixel space, UNLESS it was
    // normalized by a patched OpImageQuerySize(drs_image) (where the scale factor cancels out).
    // The transfer functions are shared with the fixed-point pass below because OpPhi back edges
    // reference values that appear later in the binary.
    const auto mark_set_from_op = [&](std::unordered_set<uint32_t>& target_set, uint32_t opcode,
                                      const uint32_t* w, uint32_t length, bool is_frag_pass) {
        if (target_set.count(w[2]) != 0) {
            return false;
        }
        bool derived = false;
        const auto from = [&](uint32_t id) {
            derived = derived || target_set.count(id) != 0;
        };
        switch (opcode) {
        case OpFMul:
            if (is_frag_pass && length >= 5) {
                const bool a_frag = frag_derived.count(w[3]) != 0;
                const bool b_frag = frag_derived.count(w[4]) != 0;
                const bool a_invq = inv_query_derived.count(w[3]) != 0;
                const bool b_invq = inv_query_derived.count(w[4]) != 0;
                if ((a_frag && b_invq) || (b_frag && a_invq)) {
                    break; // scale * (1 / scale) == 1: unscaled UV in [0..1]
                }
            }
            for (uint32_t i = 3; i < length; ++i) {
                from(w[i]);
            }
            break;
        case OpFDiv:
            if (is_frag_pass && length >= 5 && frag_derived.count(w[3]) != 0 &&
                query_derived.count(w[4]) != 0) {
                break; // scale / scale == 1: unscaled UV in [0..1]
            }
            if (!is_frag_pass && target_set.count(w[3]) == 0 && length >= 5 &&
                query_derived.count(w[4]) != 0) {
                break; // 1 / query_size is tracked in inv_query_derived, not query_derived
            }
            for (uint32_t i = 3; i < length; ++i) {
                from(w[i]);
            }
            break;
        case OpFAdd:
        case OpFSub:
        case OpVectorTimesScalar:
        case OpCompositeConstruct:
        case OpFConvert:
        case OpConvertFToU:
        case OpConvertFToS:
        case OpConvertSToF:
        case OpConvertUToF:
            for (uint32_t i = 3; i < length; ++i) {
                from(w[i]);
            }
            break;
        // Literal indices after the composite/vector operands are not IDs: scanning them
        // would mark an unrelated result as derived when a literal matches a value ID.
        case OpCompositeExtract:
            from(w[3]);
            break;
        case OpCompositeInsert:
            from(w[3]);
            from(w[4]);
            break;
        case OpVectorShuffle:
            from(w[3]);
            from(w[4]);
            break;
        case OpVectorExtractDynamic:
            from(w[3]);
            from(w[4]);
            break;
        case OpVectorInsertDynamic:
            from(w[3]);
            from(w[4]);
            from(w[5]);
            break;
        case OpSelect:
            from(w[3]);
            from(w[4]);
            from(w[5]);
            break;
        case OpPhi:
            for (uint32_t i = 3; i + 1 < length; i += 2) {
                from(w[i]);
            }
            break;
        case OpFNegate:
        case OpCopyObject:
            from(w[3]);
            break;
        default:
            break;
        }
        if (derived) {
            target_set.insert(w[2]);
            return true;
        }
        return false;
    };

    // Pass 1: discover entry points, types, SSA value types, and the function boundary.
    for (size_t at = 5; at < word_count;) {
        const uint32_t head = code[at];
        const uint32_t length = head >> 16;
        const uint32_t opcode = head & 0xffffu;
        if (length == 0 || at + length > word_count) {
            return result; // malformed SPIR-V
        }
        const uint32_t* w = &code[at];

        if (first_function_at == 0) {
            if (opcode == OpLine) {
                if (pending_line_at == 0) {
                    pending_line_at = at;
                }
            } else if (opcode == OpFunction) {
                first_function_at = pending_line_at != 0 ? pending_line_at : at;
            } else {
                pending_line_at = 0;
            }
        }

        switch (opcode) {
        case OpEntryPoint:
            if (length >= 3) {
                if (w[1] == ExecutionModelFragment || w[1] == ExecutionModelGLCompute) {
                    has_frag_or_comp = true;
                } else {
                    has_other_stage = true;
                }
            }
            break;
        case OpDecorate:
            if (length >= 4) {
                if (w[2] == DecorationDescriptorSet) {
                    set_numbers[w[1]] = w[3];
                } else if (w[2] == DecorationBinding) {
                    descriptor_bindings[w[1]].second = w[3];
                } else if (w[2] == DecorationBuiltIn && w[3] == BuiltInFragCoord) {
                    frag_coord_vars.insert(w[1]);
                }
            }
            break;
        case OpVariable:
            if (length >= 4 && w[3] == StorageClassUniformConstant) {
                descriptor_bindings.try_emplace(w[2], 0, 0);
            }
            break;
        case OpLoad:
            if (length >= 4) {
                load_pointers[w[2]] = w[3];
                if (frag_coord_vars.count(w[3]) != 0) {
                    frag_derived.insert(w[2]);
                }
            }
            break;
        case OpAccessChain:
        case OpInBoundsAccessChain:
        case OpPtrAccessChain:
            if (length >= 4) {
                access_bases[w[2]] = w[3];
            }
            break;
        case OpSampledImage:
            if (length >= 5) {
                sampled_sources[w[2]] = w[3];
            }
            break;
        case OpImage:
            if (length >= 4) {
                image_sources[w[2]] = w[3];
            }
            break;
        case OpCopyObject:
            if (length >= 4) {
                copy_sources[w[2]] = w[3];
            }
            break;
        case OpTypeInt:
            if (length >= 4) {
                TypeDesc& t = types[w[1]];
                t.kind = TypeDesc::kInt;
                t.width = w[2];
                t.is_signed = w[3] != 0;
            }
            break;
        case OpTypeFloat:
            if (length >= 3) {
                TypeDesc& t = types[w[1]];
                t.kind = TypeDesc::kFloat;
                t.width = w[2];
                if (w[2] == 32 && float32_type == 0) {
                    float32_type = w[1];
                } else if (w[2] == 16 && float16_type == 0) {
                    float16_type = w[1];
                }
            }
            break;
        case OpTypeVector:
            if (length >= 4) {
                TypeDesc& t = types[w[1]];
                t.kind = TypeDesc::kVector;
                t.elem = w[2];
                t.count = w[3];
                if (float32_type != 0 && w[2] == float32_type) {
                    if (w[3] == 2 && vec2_float_type == 0) {
                        vec2_float_type = w[1];
                    } else if (w[3] == 3 && vec3_float_type == 0) {
                        vec3_float_type = w[1];
                    } else if (w[3] == 4 && vec4_float_type == 0) {
                        vec4_float_type = w[1];
                    }
                } else if (float16_type != 0 && w[2] == float16_type) {
                    if (w[3] == 2 && vec2_float16_type == 0) {
                        vec2_float16_type = w[1];
                    } else if (w[3] == 3 && vec3_float16_type == 0) {
                        vec3_float16_type = w[1];
                    } else if (w[3] == 4 && vec4_float16_type == 0) {
                        vec4_float16_type = w[1];
                    }
                }
            }
            break;
        case OpTypeImage:
            if (length >= 9) {
                TypeDesc& t = types[w[1]];
                t.kind = TypeDesc::kImage;
                t.elem = w[2];
                t.dim = w[3];
                t.depth = w[4];
                t.arrayed = w[5] != 0;
                t.ms = w[6] != 0;
                t.sampled = w[7];
            }
            break;
        case OpTypeSampledImage:
            if (length >= 3) {
                TypeDesc& t = types[w[1]];
                t.kind = TypeDesc::kSampledImage;
                t.elem = w[2];
            }
            break;
        default:
            if ( opcode >= OpTypeVoid && opcode <= OpTypeFunction && length >= 2) {
                types[w[1]].kind = TypeDesc::kOther;
            } else if (opcode == OpTypeAccelerationStructureKHR && length >= 2) {
                types[w[1]].kind = TypeDesc::kOther;
            }
            break;
        }

        if (length >= 3 && HasResultTypeAndId(opcode)) {
            value_types[w[2]] = w[1];
        }
        at += length;
    }

    for (const auto& entry : set_numbers) {
        descriptor_bindings[entry.first].first = entry.second;
    }

    if (!has_frag_or_comp || has_other_stage || first_function_at == 0) {
        return result;
    }

    const auto is_eligible_2d_image_operand = [&](uint32_t operand_id) -> bool {
        const auto val_it = value_types.find(operand_id);
        if (val_it == value_types.end()) {
            return false;
        }
        uint32_t type_id = val_it->second;
        const auto type_it = types.find(type_id);
        if (type_it == types.end()) {
            return false;
        }
        if (type_it->second.kind == TypeDesc::kSampledImage) {
            type_id = type_it->second.elem;
        }
        const auto img_it = types.find(type_id);
        if (img_it == types.end() || img_it->second.kind != TypeDesc::kImage) {
            return false;
        }
        const TypeDesc& img = img_it->second;
        // Strictly 2D (dim == 1), non-arrayed, single-sample. Depth=2 means "unspecified" in
        // SPIR-V (common for DXVK/vkd3d-proton Texture2D); when drs_bindings is provided, the
        // runtime tracker already proves the binding holds a DRS target.
        const bool depth_ok = drs_bindings != nullptr ? true : (img.depth == 0 || img.depth == 2);
        return img.dim == 1 && depth_ok && !img.arrayed && !img.ms;
    };

    const auto is_int32_vec2_type = [&](uint32_t type_id, bool* out_signed) -> bool {
        const auto vec_it = types.find(type_id);
        if (vec_it == types.end() || vec_it->second.kind != TypeDesc::kVector ||
            vec_it->second.count != 2) {
            return false;
        }
        const auto elem_it = types.find(vec_it->second.elem);
        if (elem_it == types.end() || elem_it->second.kind != TypeDesc::kInt ||
            elem_it->second.width != 32) {
            return false;
        }
        if (out_signed != nullptr) {
            *out_signed = elem_it->second.is_signed;
        }
        return true;
    };

    // The descriptor variable a sample/image value reads, or 0 when it cannot be named (push
    // constants, function parameters, opaque handles created at run time).
    const auto descriptor_variable = [&](uint32_t id) -> uint32_t {
        for (int hop = 0; hop < 32 && id != 0; ++hop) {
            uint32_t next = 0;
            if (const auto it = sampled_sources.find(id); it != sampled_sources.end()) {
                next = it->second;
            } else if (const auto it = image_sources.find(id); it != image_sources.end()) {
                next = it->second;
            } else if (const auto it = copy_sources.find(id); it != copy_sources.end()) {
                next = it->second;
            } else if (const auto it = load_pointers.find(id); it != load_pointers.end()) {
                next = it->second;
            } else if (const auto it = access_bases.find(id); it != access_bases.end()) {
                next = it->second;
            } else {
                return descriptor_bindings.count(id) != 0 ? id : 0;
            }
            id = next;
        }
        return 0;
    };

    const auto binding_is_drs = [&](uint32_t variable) -> bool {
        if (drs_bindings == nullptr) {
            return true;
        }
        if (variable == 0) {
            // The descriptor cannot be named (function parameter, Phi/Select, runtime handle).
            // Keep the previous conservative behaviour for this sample instead of silently
            // leaving a compressed DRS input unscaled.
            return true;
        }
        const auto it = descriptor_bindings.find(variable);
        if (it == descriptor_bindings.end()) {
            return false;
        }
        return drs_mask.count((static_cast<uint64_t>(it->second.first) << 32) |
                              it->second.second) != 0;
    };

    // Seed query_derived from patched OpImageQuerySize* instructions, then iterate to a fixed
    // point for query_derived, inv_query_derived, and frag_derived (handling OpPhi back edges and
    // gl_FragCoord / textureSize(drs_img) scale cancellation).
    for (size_t at = first_function_at; at < word_count;) {
        const uint32_t head = code[at];
        const uint32_t length = head >> 16;
        const uint32_t opcode = head & 0xffffu;
        const uint32_t* w = &code[at];
        bool is_signed = false;
        if (IsQuerySizeOpcode(opcode) && length >= 4 &&
            is_eligible_2d_image_operand(w[3]) &&
            binding_is_drs(descriptor_variable(w[3])) &&
            is_int32_vec2_type(w[1], &is_signed)) {
            query_derived.insert(w[2]);
        }
        at += length;
    }
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t at = first_function_at; at < word_count;) {
            const uint32_t head = code[at];
            const uint32_t length = head >> 16;
            const uint32_t opcode = head & 0xffffu;
            const uint32_t* w = &code[at];
            if (length >= 3 && HasResultTypeAndId(opcode)) {
                if (mark_set_from_op(query_derived, opcode, w, length, false)) {
                    changed = true;
                }
                if (opcode == OpFDiv && length >= 5 && inv_query_derived.count(w[2]) == 0 &&
                    frag_derived.count(w[3]) == 0 && query_derived.count(w[4]) != 0) {
                    inv_query_derived.insert(w[2]);
                    changed = true;
                } else if (mark_set_from_op(inv_query_derived, opcode, w, length, false)) {
                    changed = true;
                }
                if (mark_set_from_op(frag_derived, opcode, w, length, true)) {
                    changed = true;
                }
            }
            at += length;
        }
    }

    // Only samples whose image is a DRS render target are rewritten; material textures, alpha
    // masks and LUTs bound in the same shader keep their UVs.
    const auto sample_needs_scale = [&](const uint32_t* w) -> bool {
        const uint32_t variable = descriptor_variable(w[3]);
        if (!binding_is_drs(variable)) {
            return false;
        }
        // Inside a compressed pass a coordinate built from gl_FragCoord already lives in the
        // compressed pixel space. An uncompressed pass reads the full display extent, so its
        // gl_FragCoord-derived coordinate is still normalized against the physical image and
        // needs the scale factor like any other UV.
        if (frag_coord_is_render_space && frag_derived.count(w[4]) != 0) {
            return false;
        }
        return true;
    };

    const auto fetch_needs_scale = [&](const uint32_t* w) -> bool {
        const uint32_t variable = descriptor_variable(w[3]);
        if (!binding_is_drs(variable)) {
            return false;
        }
        // Coordinates derived from a patched OpImageQuerySize*(drs_img) already live in render
        // pixel space. Inside a compressed pass, gl_FragCoord-derived pixel coordinates also live
        // in render pixel space; inside an uncompressed pass they live in display pixel space and
        // must be scaled.
        if (query_derived.count(w[4]) != 0) {
            return false;
        }
        if (frag_coord_is_render_space && frag_derived.count(w[4]) != 0) {
            return false;
        }
        return true;
    };

    // Scan function bodies to see which instructions qualify for patching.
    bool need_vec2_scale = false;
    bool need_vec3_scale = false;
    bool need_vec4_scale = false;
    bool need_vec2_f16_scale = false;
    bool need_vec3_f16_scale = false;
    bool need_vec4_f16_scale = false;
    bool need_query_scale = false;
    bool need_fetch_scale = false;

    for (size_t at = first_function_at; at < word_count;) {
        const uint32_t head = code[at];
        const uint32_t length = head >> 16;
        const uint32_t opcode = head & 0xffffu;
        const uint32_t* w = &code[at];

        if (IsSampleUvOpcode(opcode) && length >= 5 && is_eligible_2d_image_operand(w[3]) &&
            sample_needs_scale(w)) {
            const auto coord_type_it = value_types.find(w[4]);
            if (coord_type_it != value_types.end()) {
                const uint32_t ctype = coord_type_it->second;
                if (!IsProjSampleOpcode(opcode) && vec2_float_type != 0 &&
                    ctype == vec2_float_type) {
                    need_vec2_scale = true;
                } else if (IsProjSampleOpcode(opcode) && vec3_float_type != 0 &&
                           ctype == vec3_float_type) {
                    need_vec3_scale = true;
                } else if (IsProjSampleOpcode(opcode) && vec4_float_type != 0 &&
                           ctype == vec4_float_type) {
                    need_vec4_scale = true;
                } else if (!IsProjSampleOpcode(opcode) && vec2_float16_type != 0 &&
                           ctype == vec2_float16_type) {
                    need_vec2_f16_scale = true;
                } else if (IsProjSampleOpcode(opcode) && vec3_float16_type != 0 &&
                           ctype == vec3_float16_type) {
                    need_vec3_f16_scale = true;
                } else if (IsProjSampleOpcode(opcode) && vec4_float16_type != 0 &&
                           ctype == vec4_float16_type) {
                    need_vec4_f16_scale = true;
                }
            }
        } else if (IsQuerySizeOpcode(opcode) && length >= 4 &&
                   is_eligible_2d_image_operand(w[3]) &&
                   binding_is_drs(descriptor_variable(w[3]))) {
            bool is_signed = false;
            if (is_int32_vec2_type(w[1], &is_signed)) {
                need_query_scale = true;
                need_vec2_scale = true;
            }
        } else if (IsFetchOpcode(opcode) && length >= 5 &&
                   is_eligible_2d_image_operand(w[3]) && fetch_needs_scale(w)) {
            const auto coord_type_it = value_types.find(w[4]);
            bool is_signed = false;
            if (coord_type_it != value_types.end() &&
                is_int32_vec2_type(coord_type_it->second, &is_signed)) {
                need_fetch_scale = true;
                need_vec2_scale = true;
            }
        }
        at += length;
    }

    const bool need_f32 = need_vec2_scale || need_vec3_scale || need_vec4_scale ||
                          need_query_scale || need_fetch_scale;
    const bool need_f16 = need_vec2_f16_scale || need_vec3_f16_scale || need_vec4_f16_scale;
    if (!need_f32 && !need_f16) {
        return result;
    }

    uint32_t next_id = code[3];
    result.words.reserve(word_count + 80);
    // Copy everything up to the end of the types/constants/globals section.
    result.words.insert(result.words.end(), code, code + first_function_at);

    uint32_t scale_vec2_id = 0;
    uint32_t scale_vec3_id = 0;
    uint32_t scale_vec4_id = 0;
    uint32_t half_vec2_id = 0;

    if (need_f32 || need_f16) {
        // Emit missing float32 / vec_float types before the first OpFunction.
        if (float32_type == 0) {
            float32_type = next_id++;
            result.words.push_back((3u << 16) | OpTypeFloat);
            result.words.push_back(float32_type);
            result.words.push_back(32u);
        }
        if ((need_vec2_scale || need_vec2_f16_scale) && vec2_float_type == 0) {
            vec2_float_type = next_id++;
            result.words.push_back((4u << 16) | OpTypeVector);
            result.words.push_back(vec2_float_type);
            result.words.push_back(float32_type);
            result.words.push_back(2u);
        }
        if ((need_vec3_scale || need_vec3_f16_scale) && vec3_float_type == 0) {
            vec3_float_type = next_id++;
            result.words.push_back((4u << 16) | OpTypeVector);
            result.words.push_back(vec3_float_type);
            result.words.push_back(float32_type);
            result.words.push_back(3u);
        }
        if ((need_vec4_scale || need_vec4_f16_scale) && vec4_float_type == 0) {
            vec4_float_type = next_id++;
            result.words.push_back((4u << 16) | OpTypeVector);
            result.words.push_back(vec4_float_type);
            result.words.push_back(float32_type);
            result.words.push_back(4u);
        }
    }

    if (need_f32) {
        const uint32_t const_sx = next_id++;
        result.words.push_back((4u << 16) | OpConstant);
        result.words.push_back(float32_type);
        result.words.push_back(const_sx);
        result.words.push_back(FloatBits(scale_x));

        const uint32_t const_sy = next_id++;
        result.words.push_back((4u << 16) | OpConstant);
        result.words.push_back(float32_type);
        result.words.push_back(const_sy);
        result.words.push_back(FloatBits(scale_y));

        uint32_t const_one = 0;
        if (need_vec3_scale || need_vec4_scale) {
            const_one = next_id++;
            result.words.push_back((4u << 16) | OpConstant);
            result.words.push_back(float32_type);
            result.words.push_back(const_one);
            result.words.push_back(FloatBits(1.0f));
        }

        if (need_vec2_scale) {
            scale_vec2_id = next_id++;
            result.words.push_back((5u << 16) | OpConstantComposite);
            result.words.push_back(vec2_float_type);
            result.words.push_back(scale_vec2_id);
            result.words.push_back(const_sx);
            result.words.push_back(const_sy);
        }

        if (need_vec3_scale) {
            scale_vec3_id = next_id++;
            result.words.push_back((6u << 16) | OpConstantComposite);
            result.words.push_back(vec3_float_type);
            result.words.push_back(scale_vec3_id);
            result.words.push_back(const_sx);
            result.words.push_back(const_sy);
            result.words.push_back(const_one);
        }

        if (need_vec4_scale) {
            scale_vec4_id = next_id++;
            result.words.push_back((7u << 16) | OpConstantComposite);
            result.words.push_back(vec4_float_type);
            result.words.push_back(scale_vec4_id);
            result.words.push_back(const_sx);
            result.words.push_back(const_sy);
            result.words.push_back(const_one);
            result.words.push_back(const_one);
        }

        if (need_query_scale) {
            const uint32_t const_half = next_id++;
            result.words.push_back((4u << 16) | OpConstant);
            result.words.push_back(float32_type);
            result.words.push_back(const_half);
            result.words.push_back(FloatBits(0.5f));

            half_vec2_id = next_id++;
            result.words.push_back((5u << 16) | OpConstantComposite);
            result.words.push_back(vec2_float_type);
            result.words.push_back(half_vec2_id);
            result.words.push_back(const_half);
            result.words.push_back(const_half);
        }
    }

    uint32_t scale_vec2_f16_id = 0;
    uint32_t scale_vec3_f16_id = 0;
    uint32_t scale_vec4_f16_id = 0;
    if (need_f16 && float16_type != 0) {
        const uint32_t const_sx16 = next_id++;
        result.words.push_back((4u << 16) | OpConstant);
        result.words.push_back(float16_type);
        result.words.push_back(const_sx16);
        result.words.push_back(FloatToHalfBits(scale_x));

        const uint32_t const_sy16 = next_id++;
        result.words.push_back((4u << 16) | OpConstant);
        result.words.push_back(float16_type);
        result.words.push_back(const_sy16);
        result.words.push_back(FloatToHalfBits(scale_y));

        uint32_t const_one16 = 0;
        if (need_vec3_f16_scale || need_vec4_f16_scale) {
            const_one16 = next_id++;
            result.words.push_back((4u << 16) | OpConstant);
            result.words.push_back(float16_type);
            result.words.push_back(const_one16);
            result.words.push_back(FloatToHalfBits(1.0f));
        }

        if (need_vec2_f16_scale && vec2_float16_type != 0) {
            scale_vec2_f16_id = next_id++;
            result.words.push_back((5u << 16) | OpConstantComposite);
            result.words.push_back(vec2_float16_type);
            result.words.push_back(scale_vec2_f16_id);
            result.words.push_back(const_sx16);
            result.words.push_back(const_sy16);
        }

        if (need_vec3_f16_scale && vec3_float16_type != 0) {
            scale_vec3_f16_id = next_id++;
            result.words.push_back((6u << 16) | OpConstantComposite);
            result.words.push_back(vec3_float16_type);
            result.words.push_back(scale_vec3_f16_id);
            result.words.push_back(const_sx16);
            result.words.push_back(const_sy16);
            result.words.push_back(const_one16);
        }

        if (need_vec4_f16_scale && vec4_float16_type != 0) {
            scale_vec4_f16_id = next_id++;
            result.words.push_back((7u << 16) | OpConstantComposite);
            result.words.push_back(vec4_float16_type);
            result.words.push_back(scale_vec4_f16_id);
            result.words.push_back(const_sx16);
            result.words.push_back(const_sy16);
            result.words.push_back(const_one16);
            result.words.push_back(const_one16);
        }
    }

    // Pass 2: copy functions, patching eligible sample and size-query instructions.
    for (size_t at = first_function_at; at < word_count;) {
        const uint32_t head = code[at];
        const uint32_t length = head >> 16;
        const uint32_t opcode = head & 0xffffu;
        const uint32_t* w = &code[at];

        if (IsSampleUvOpcode(opcode) && length >= 5 && is_eligible_2d_image_operand(w[3]) &&
            sample_needs_scale(w)) {
            const auto coord_type_it = value_types.find(w[4]);
            uint32_t scale_const_id = 0;
            uint32_t coord_type_id = 0;
            uint32_t f32_convert_type_id = 0;
            if (coord_type_it != value_types.end()) {
                coord_type_id = coord_type_it->second;
                if (!IsProjSampleOpcode(opcode) && coord_type_id == vec2_float_type) {
                    scale_const_id = scale_vec2_id;
                } else if (IsProjSampleOpcode(opcode) && coord_type_id == vec3_float_type) {
                    scale_const_id = scale_vec3_id;
                } else if (IsProjSampleOpcode(opcode) && coord_type_id == vec4_float_type) {
                    scale_const_id = scale_vec4_id;
                } else if (!IsProjSampleOpcode(opcode) && coord_type_id == vec2_float16_type) {
                    scale_const_id = scale_vec2_f16_id;
                    f32_convert_type_id = vec2_float_type;
                } else if (IsProjSampleOpcode(opcode) && coord_type_id == vec3_float16_type) {
                    scale_const_id = scale_vec3_f16_id;
                    f32_convert_type_id = vec3_float_type;
                } else if (IsProjSampleOpcode(opcode) && coord_type_id == vec4_float16_type) {
                    scale_const_id = scale_vec4_f16_id;
                    f32_convert_type_id = vec4_float_type;
                }
            }
            if (scale_const_id != 0) {
                uint32_t scaled_coord_id = next_id++;
                result.words.push_back((5u << 16) | OpFMul);
                result.words.push_back(coord_type_id);
                result.words.push_back(scaled_coord_id);
                result.words.push_back(w[4]);
                result.words.push_back(scale_const_id);

                if (f32_convert_type_id != 0) {
                    const uint32_t converted_id = next_id++;
                    result.words.push_back((4u << 16) | OpFConvert);
                    result.words.push_back(f32_convert_type_id);
                    result.words.push_back(converted_id);
                    result.words.push_back(scaled_coord_id);
                    scaled_coord_id = converted_id;
                }

                const size_t sample_pos = result.words.size();
                result.words.insert(result.words.end(), w, w + length);
                result.words[sample_pos + 4] = scaled_coord_id;
                ++result.patched_samples;
                result.modified = true;
                at += length;
                continue;
            }
        } else if (IsQuerySizeOpcode(opcode) && length >= 4 &&
                   is_eligible_2d_image_operand(w[3]) &&
                   binding_is_drs(descriptor_variable(w[3]))) {
            bool is_signed = false;
            if (is_int32_vec2_type(w[1], &is_signed)) {
                const uint32_t res_type_id = w[1];
                const uint32_t orig_res_id = w[2];
                const uint32_t raw_size_id = next_id++;

                const size_t query_pos = result.words.size();
                result.words.insert(result.words.end(), w, w + length);
                result.words[query_pos + 2] = raw_size_id;

                const uint32_t fsize_id = next_id++;
                result.words.push_back((4u << 16) | (is_signed ? OpConvertSToF : OpConvertUToF));
                result.words.push_back(vec2_float_type);
                result.words.push_back(fsize_id);
                result.words.push_back(raw_size_id);

                const uint32_t scaled_f_id = next_id++;
                result.words.push_back((5u << 16) | OpFMul);
                result.words.push_back(vec2_float_type);
                result.words.push_back(scaled_f_id);
                result.words.push_back(fsize_id);
                result.words.push_back(scale_vec2_id);

                const uint32_t rounded_f_id = next_id++;
                result.words.push_back((5u << 16) | OpFAdd);
                result.words.push_back(vec2_float_type);
                result.words.push_back(rounded_f_id);
                result.words.push_back(scaled_f_id);
                result.words.push_back(half_vec2_id);

                result.words.push_back((4u << 16) | (is_signed ? OpConvertFToS : OpConvertFToU));
                result.words.push_back(res_type_id);
                result.words.push_back(orig_res_id);
                result.words.push_back(rounded_f_id);

                ++result.patched_queries;
                result.modified = true;
                at += length;
                continue;
            }
        } else if (IsFetchOpcode(opcode) && length >= 5 &&
                   is_eligible_2d_image_operand(w[3]) && fetch_needs_scale(w)) {
            const auto coord_type_it = value_types.find(w[4]);
            bool is_signed = false;
            if (coord_type_it != value_types.end() &&
                is_int32_vec2_type(coord_type_it->second, &is_signed)) {
                const uint32_t coord_type_id = coord_type_it->second;
                const uint32_t fcoord_id = next_id++;
                result.words.push_back((4u << 16) | (is_signed ? OpConvertSToF : OpConvertUToF));
                result.words.push_back(vec2_float_type);
                result.words.push_back(fcoord_id);
                result.words.push_back(w[4]);

                const uint32_t scaled_f_id = next_id++;
                result.words.push_back((5u << 16) | OpFMul);
                result.words.push_back(vec2_float_type);
                result.words.push_back(scaled_f_id);
                result.words.push_back(fcoord_id);
                result.words.push_back(scale_vec2_id);

                const uint32_t scaled_i_id = next_id++;
                result.words.push_back((4u << 16) | (is_signed ? OpConvertFToS : OpConvertFToU));
                result.words.push_back(coord_type_id);
                result.words.push_back(scaled_i_id);
                result.words.push_back(scaled_f_id);

                const size_t fetch_pos = result.words.size();
                result.words.insert(result.words.end(), w, w + length);
                result.words[fetch_pos + 4] = scaled_i_id;
                ++result.patched_samples;
                result.modified = true;
                at += length;
                continue;
            }
        }

        result.words.insert(result.words.end(), w, w + length);
        at += length;
    }

    if (!result.modified) {
        result.words.clear();
        return result;
    }
    result.words[3] = next_id;
    return result;
}

namespace {

void AppendSpirvString(std::vector<uint32_t>& out, const char* s) {
    const size_t len = std::strlen(s) + 1; // include NUL
    const size_t words = (len + 3) / 4;
    for (size_t i = 0; i < words; ++i) {
        uint32_t w = 0;
        for (size_t b = 0; b < 4; ++b) {
            const size_t idx = i * 4 + b;
            if (idx < len) {
                w |= static_cast<uint32_t>(static_cast<uint8_t>(s[idx])) << (b * 8);
            }
        }
        out.push_back(w);
    }
}

bool ExtensionEquals(const uint32_t* w, uint32_t length, const char* target) {
    if (length < 2) {
        return false;
    }
    const size_t tlen = std::strlen(target);
    const size_t max_bytes = static_cast<size_t>(length - 1) * 4;
    if (tlen >= max_bytes) {
        return false;
    }
    const char* str = reinterpret_cast<const char*>(w + 1);
    return std::strncmp(str, target, max_bytes) == 0;
}

} // namespace

HeapRewriteResult RewriteHeapTable(const uint32_t* code, size_t size_bytes, uint64_t table_bda,
                                   uint32_t descriptor_words, uint32_t synth_set,
                                   uint32_t synth_binding_base,
                                   const std::vector<uint64_t>* eligible_bindings,
                                   bool frag_coord_is_render_space, bool scalarize_subgroup,
                                   bool use_hash64) {
    HeapRewriteResult result;
    if (code == nullptr || size_bytes < 20 || (size_bytes % 4) != 0) {
        return result;
    }
    if (code[0] != kSpirvMagic || code[3] == 0) {
        return result;
    }
    if (table_bda == 0 || descriptor_words == 0 || descriptor_words > 64) {
        return result;
    }

    const size_t word_count = size_bytes / 4;
    std::unordered_map<uint32_t, TypeDesc> types;
    std::unordered_map<uint32_t, uint32_t> value_types;
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> descriptor_bindings;
    std::unordered_map<uint32_t, uint32_t> set_numbers;
    std::unordered_set<uint32_t> frag_coord_vars;
    std::unordered_map<uint32_t, uint32_t> load_pointers;
    std::unordered_map<uint32_t, uint32_t> access_bases;
    std::unordered_map<uint32_t, uint32_t> sampled_sources;
    std::unordered_map<uint32_t, uint32_t> image_sources;
    std::unordered_map<uint32_t, uint32_t> copy_sources;
    std::unordered_set<uint32_t> frag_derived;
    std::unordered_set<uint32_t> query_derived;
    std::unordered_set<uint32_t> inv_query_derived;

    std::unordered_set<uint64_t> eligible_set;
    if (eligible_bindings != nullptr) {
        eligible_set.insert(eligible_bindings->begin(), eligible_bindings->end());
    }

    uint32_t bool_type = 0;
    uint32_t uint32_type = 0;
    uint32_t uint64_type = 0;
    uint32_t uvec2_type = 0;
    uint32_t uvec4_type = 0;
    uint32_t float32_type = 0;
    uint32_t vec2_float_type = 0;
    uint32_t vec3_float_type = 0;
    uint32_t vec4_float_type = 0;
    uint32_t float16_type = 0;
    uint32_t vec2_float16_type = 0;
    uint32_t vec3_float16_type = 0;
    uint32_t vec4_float16_type = 0;

    bool has_frag_or_comp = false;
    bool has_other_stage = false;
    bool has_cap_int64 = false;
    bool has_cap_psb = false;
    bool has_cap_gn = false;
    bool has_cap_gnb = false;
    bool has_ext_psb = false;

    size_t last_cap_end = 5;
    size_t last_ext_end = 5;
    size_t last_anno_end = 0;
    size_t first_type_at = 0;
    size_t first_function_at = 0;
    size_t pending_line_at = 0;

    std::unordered_map<uint32_t, size_t> func_insert_at;
    std::unordered_map<uint32_t, uint32_t> func_entry_label;
    uint32_t cur_func_id = 0;
    bool in_func_entry_block = false;
    size_t cur_func_last_var_end = 0;

    const auto mark_set_from_op = [&](std::unordered_set<uint32_t>& target_set, uint32_t opcode,
                                      const uint32_t* w, uint32_t length, bool is_frag_pass) {
        if (target_set.count(w[2]) != 0) {
            return false;
        }
        bool derived = false;
        const auto from = [&](uint32_t id) {
            derived = derived || target_set.count(id) != 0;
        };
        switch (opcode) {
        case OpFMul:
            if (is_frag_pass && length >= 5) {
                const bool a_frag = frag_derived.count(w[3]) != 0;
                const bool b_frag = frag_derived.count(w[4]) != 0;
                const bool a_invq = inv_query_derived.count(w[3]) != 0;
                const bool b_invq = inv_query_derived.count(w[4]) != 0;
                if ((a_frag && b_invq) || (b_frag && a_invq)) {
                    break;
                }
            }
            for (uint32_t i = 3; i < length; ++i) {
                from(w[i]);
            }
            break;
        case OpFDiv:
            if (is_frag_pass && length >= 5 && frag_derived.count(w[3]) != 0 &&
                query_derived.count(w[4]) != 0) {
                break;
            }
            if (!is_frag_pass && target_set.count(w[3]) == 0 && length >= 5 &&
                query_derived.count(w[4]) != 0) {
                break;
            }
            for (uint32_t i = 3; i < length; ++i) {
                from(w[i]);
            }
            break;
        case OpFAdd:
        case OpFSub:
        case OpVectorTimesScalar:
        case OpCompositeConstruct:
        case OpFConvert:
        case OpConvertFToU:
        case OpConvertFToS:
        case OpConvertSToF:
        case OpConvertUToF:
            for (uint32_t i = 3; i < length; ++i) {
                from(w[i]);
            }
            break;
        case OpCompositeExtract:
            from(w[3]);
            break;
        case OpCompositeInsert:
            from(w[3]);
            from(w[4]);
            break;
        case OpVectorShuffle:
            from(w[3]);
            from(w[4]);
            break;
        case OpVectorExtractDynamic:
            from(w[3]);
            from(w[4]);
            break;
        case OpVectorInsertDynamic:
            from(w[3]);
            from(w[4]);
            from(w[5]);
            break;
        case OpSelect:
            from(w[3]);
            from(w[4]);
            from(w[5]);
            break;
        case OpPhi:
            for (uint32_t i = 3; i + 1 < length; i += 2) {
                from(w[i]);
            }
            break;
        case OpFNegate:
        case OpCopyObject:
            from(w[3]);
            break;
        default:
            break;
        }
        if (derived) {
            target_set.insert(w[2]);
            return true;
        }
        return false;
    };

    for (size_t at = 5; at < word_count;) {
        const uint32_t head = code[at];
        const uint32_t length = head >> 16;
        const uint32_t opcode = head & 0xffffu;
        if (length == 0 || at + length > word_count) {
            return result;
        }
        const uint32_t* w = &code[at];

        if (first_function_at == 0) {
            if (opcode == OpLine) {
                if (pending_line_at == 0) {
                    pending_line_at = at;
                }
            } else if (opcode == OpFunction) {
                first_function_at = pending_line_at != 0 ? pending_line_at : at;
            } else {
                pending_line_at = 0;
            }
        }

        if (first_type_at == 0 &&
            ((opcode >= OpTypeVoid && opcode <= OpTypeFunction) ||
             opcode == OpTypeForwardPointer || opcode == OpConstant ||
             opcode == OpConstantComposite || opcode == OpVariable ||
             opcode == OpTypePipeStorage || opcode == OpTypeAccelerationStructureKHR)) {
            first_type_at = at;
        }

        switch (opcode) {
        case OpCapability:
            last_cap_end = at + length;
            if (length >= 2) {
                if (w[1] == CapabilityInt64) {
                    has_cap_int64 = true;
                } else if (w[1] == CapabilityPhysicalStorageBufferAddresses) {
                    has_cap_psb = true;
                } else if (w[1] == CapabilityGroupNonUniform) {
                    has_cap_gn = true;
                } else if (w[1] == CapabilityGroupNonUniformBallot) {
                    has_cap_gnb = true;
                }
            }
            break;
        case OpExtension:
            last_ext_end = at + length;
            if (ExtensionEquals(w, length, "SPV_KHR_physical_storage_buffer")) {
                has_ext_psb = true;
            }
            break;
        case OpEntryPoint:
            if (length >= 3) {
                if (w[1] == ExecutionModelFragment || w[1] == ExecutionModelGLCompute) {
                    has_frag_or_comp = true;
                } else {
                    has_other_stage = true;
                }
            }
            break;
        case OpDecorate:
        case OpMemberDecorate:
        case OpDecorationGroup:
        case OpGroupDecorate:
        case OpGroupMemberDecorate:
        case OpDecorateId:
        case OpDecorateString:
        case OpMemberDecorateString:
            last_anno_end = at + length;
            if (opcode == OpDecorate && length >= 4) {
                if (w[2] == DecorationDescriptorSet) {
                    set_numbers[w[1]] = w[3];
                } else if (w[2] == DecorationBinding) {
                    descriptor_bindings[w[1]].second = w[3];
                } else if (w[2] == DecorationBuiltIn && w[3] == BuiltInFragCoord) {
                    frag_coord_vars.insert(w[1]);
                }
            }
            break;
        case OpFunction:
            if (length >= 3) {
                cur_func_id = w[2];
                in_func_entry_block = false;
                cur_func_last_var_end = 0;
            }
            break;
        case OpFunctionEnd:
            if (cur_func_id != 0 && cur_func_last_var_end != 0) {
                func_insert_at[cur_func_id] = cur_func_last_var_end;
            }
            cur_func_id = 0;
            in_func_entry_block = false;
            break;
        case OpLabel:
            if (cur_func_id != 0 && length >= 2 && func_entry_label.count(cur_func_id) == 0) {
                func_entry_label[cur_func_id] = w[1];
                in_func_entry_block = true;
                cur_func_last_var_end = at + length;
            } else {
                in_func_entry_block = false;
            }
            break;
        case OpVariable:
            if (in_func_entry_block && length >= 4 && w[3] == StorageClassFunction) {
                cur_func_last_var_end = at + length;
            } else if (first_function_at == 0 && length >= 4 &&
                       w[3] == StorageClassUniformConstant) {
                descriptor_bindings.try_emplace(w[2], 0, 0);
            }
            break;
        case OpLoad:
            if (length >= 4) {
                load_pointers[w[2]] = w[3];
                if (frag_coord_vars.count(w[3]) != 0) {
                    frag_derived.insert(w[2]);
                }
            }
            break;
        case OpAccessChain:
        case OpInBoundsAccessChain:
        case OpPtrAccessChain:
            if (length >= 4) {
                access_bases[w[2]] = w[3];
            }
            break;
        case OpSampledImage:
            if (length >= 5) {
                sampled_sources[w[2]] = w[3];
            }
            break;
        case OpImage:
            if (length >= 4) {
                image_sources[w[2]] = w[3];
            }
            break;
        case OpCopyObject:
            if (length >= 4) {
                copy_sources[w[2]] = w[3];
            }
            break;
        case OpTypeBool:
            if (length >= 2 && bool_type == 0) {
                bool_type = w[1];
            }
            types[w[1]].kind = TypeDesc::kOther;
            break;
        case OpTypeInt:
            if (length >= 4) {
                TypeDesc& t = types[w[1]];
                t.kind = TypeDesc::kInt;
                t.width = w[2];
                t.is_signed = w[3] != 0;
                if (w[2] == 32 && w[3] == 0 && uint32_type == 0) {
                    uint32_type = w[1];
                } else if (w[2] == 64 && w[3] == 0 && uint64_type == 0) {
                    uint64_type = w[1];
                }
            }
            break;
        case OpTypeFloat:
            if (length >= 3) {
                TypeDesc& t = types[w[1]];
                t.kind = TypeDesc::kFloat;
                t.width = w[2];
                if (w[2] == 32 && float32_type == 0) {
                    float32_type = w[1];
                } else if (w[2] == 16 && float16_type == 0) {
                    float16_type = w[1];
                }
            }
            break;
        case OpTypeVector:
            if (length >= 4) {
                TypeDesc& t = types[w[1]];
                t.kind = TypeDesc::kVector;
                t.elem = w[2];
                t.count = w[3];
                if (uint32_type != 0 && w[2] == uint32_type) {
                    if (w[3] == 2 && uvec2_type == 0) {
                        uvec2_type = w[1];
                    } else if (w[3] == 4 && uvec4_type == 0) {
                        uvec4_type = w[1];
                    }
                } else if (float32_type != 0 && w[2] == float32_type) {
                    if (w[3] == 2 && vec2_float_type == 0) {
                        vec2_float_type = w[1];
                    } else if (w[3] == 3 && vec3_float_type == 0) {
                        vec3_float_type = w[1];
                    } else if (w[3] == 4 && vec4_float_type == 0) {
                        vec4_float_type = w[1];
                    }
                } else if (float16_type != 0 && w[2] == float16_type) {
                    if (w[3] == 2 && vec2_float16_type == 0) {
                        vec2_float16_type = w[1];
                    } else if (w[3] == 3 && vec3_float16_type == 0) {
                        vec3_float16_type = w[1];
                    } else if (w[3] == 4 && vec4_float16_type == 0) {
                        vec4_float16_type = w[1];
                    }
                }
            }
            break;
        case OpTypeImage:
            if (length >= 9) {
                TypeDesc& t = types[w[1]];
                t.kind = TypeDesc::kImage;
                t.elem = w[2];
                t.dim = w[3];
                t.depth = w[4];
                t.arrayed = w[5] != 0;
                t.ms = w[6] != 0;
                t.sampled = w[7];
            }
            break;
        case OpTypeSampledImage:
            if (length >= 3) {
                TypeDesc& t = types[w[1]];
                t.kind = TypeDesc::kSampledImage;
                t.elem = w[2];
            }
            break;
        default:
            if (opcode >= OpTypeVoid && opcode <= OpTypeFunction && length >= 2) {
                types[w[1]].kind = TypeDesc::kOther;
            } else if (opcode == OpTypeAccelerationStructureKHR && length >= 2) {
                types[w[1]].kind = TypeDesc::kOther;
            }
            break;
        }

        if (length >= 3 && HasResultTypeAndId(opcode)) {
            value_types[w[2]] = w[1];
        }
        at += length;
    }

    for (const auto& entry : set_numbers) {
        descriptor_bindings[entry.first].first = entry.second;
    }

    if (!has_frag_or_comp || has_other_stage || first_function_at == 0) {
        return result;
    }
    if (last_ext_end < last_cap_end) {
        last_ext_end = last_cap_end;
    }
    if (last_anno_end == 0) {
        last_anno_end = first_type_at != 0 ? first_type_at : first_function_at;
    }

    const auto is_eligible_2d_image_operand = [&](uint32_t operand_id) -> bool {
        const auto val_it = value_types.find(operand_id);
        if (val_it == value_types.end()) {
            return false;
        }
        uint32_t type_id = val_it->second;
        const auto type_it = types.find(type_id);
        if (type_it == types.end()) {
            return false;
        }
        if (type_it->second.kind == TypeDesc::kSampledImage) {
            type_id = type_it->second.elem;
        }
        const auto img_it = types.find(type_id);
        if (img_it == types.end() || img_it->second.kind != TypeDesc::kImage) {
            return false;
        }
        const TypeDesc& img = img_it->second;
        const bool depth_ok = (img.depth == 0 || img.depth == 2);
        return img.dim == 1 && depth_ok && !img.arrayed && !img.ms;
    };

    const auto is_int32_vec2_type = [&](uint32_t type_id, bool* out_signed) -> bool {
        const auto vec_it = types.find(type_id);
        if (vec_it == types.end() || vec_it->second.kind != TypeDesc::kVector ||
            vec_it->second.count != 2) {
            return false;
        }
        const auto elem_it = types.find(vec_it->second.elem);
        if (elem_it == types.end() || elem_it->second.kind != TypeDesc::kInt ||
            elem_it->second.width != 32) {
            return false;
        }
        if (out_signed != nullptr) {
            *out_signed = elem_it->second.is_signed;
        }
        return true;
    };

    const auto descriptor_variable = [&](uint32_t id) -> uint32_t {
        for (int hop = 0; hop < 32 && id != 0; ++hop) {
            uint32_t next = 0;
            if (const auto it = sampled_sources.find(id); it != sampled_sources.end()) {
                next = it->second;
            } else if (const auto it = image_sources.find(id); it != image_sources.end()) {
                next = it->second;
            } else if (const auto it = copy_sources.find(id); it != copy_sources.end()) {
                next = it->second;
            } else if (const auto it = load_pointers.find(id); it != load_pointers.end()) {
                next = it->second;
            } else if (const auto it = access_bases.find(id); it != access_bases.end()) {
                next = it->second;
            } else {
                return descriptor_bindings.count(id) != 0 ? id : 0;
            }
            id = next;
        }
        return 0;
    };

    const auto binding_is_eligible = [&](uint32_t variable, uint64_t* out_key) -> bool {
        if (variable == 0) {
            return false;
        }
        const auto it = descriptor_bindings.find(variable);
        if (it == descriptor_bindings.end()) {
            return false;
        }
        const uint64_t key =
            (static_cast<uint64_t>(it->second.first) << 32) | it->second.second;
        if (eligible_bindings != nullptr && eligible_set.count(key) == 0) {
            return false;
        }
        if (out_key != nullptr) {
            *out_key = key;
        }
        return true;
    };

    // Dataflow pass for gl_FragCoord / textureSize scale cancellation.
    for (size_t at = first_function_at; at < word_count;) {
        const uint32_t head = code[at];
        const uint32_t length = head >> 16;
        const uint32_t opcode = head & 0xffffu;
        const uint32_t* w = &code[at];
        bool is_signed = false;
        if (IsQuerySizeOpcode(opcode) && length >= 4 &&
            is_eligible_2d_image_operand(w[3]) &&
            binding_is_eligible(descriptor_variable(w[3]), nullptr) &&
            is_int32_vec2_type(w[1], &is_signed)) {
            query_derived.insert(w[2]);
        }
        at += length;
    }
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t at = first_function_at; at < word_count;) {
            const uint32_t head = code[at];
            const uint32_t length = head >> 16;
            const uint32_t opcode = head & 0xffffu;
            const uint32_t* w = &code[at];
            if (length >= 3 && HasResultTypeAndId(opcode)) {
                if (mark_set_from_op(query_derived, opcode, w, length, false)) {
                    changed = true;
                }
                if (opcode == OpFDiv && length >= 5 && inv_query_derived.count(w[2]) == 0 &&
                    frag_derived.count(w[3]) == 0 && query_derived.count(w[4]) != 0) {
                    inv_query_derived.insert(w[2]);
                    changed = true;
                } else if (mark_set_from_op(inv_query_derived, opcode, w, length, false)) {
                    changed = true;
                }
                if (mark_set_from_op(frag_derived, opcode, w, length, true)) {
                    changed = true;
                }
            }
            at += length;
        }
    }

    const auto sample_needs_scale = [&](const uint32_t* w, uint64_t* out_key) -> bool {
        if (!binding_is_eligible(descriptor_variable(w[3]), out_key)) {
            return false;
        }
        if (frag_coord_is_render_space && frag_derived.count(w[4]) != 0) {
            return false;
        }
        return true;
    };

    const auto fetch_needs_scale = [&](const uint32_t* w, uint64_t* out_key) -> bool {
        if (!binding_is_eligible(descriptor_variable(w[3]), out_key)) {
            return false;
        }
        if (query_derived.count(w[4]) != 0) {
            return false;
        }
        if (frag_coord_is_render_space && frag_derived.count(w[4]) != 0) {
            return false;
        }
        return true;
    };

    // Pass 1b: collect all bindings that actually have at least one patchable op, and which
    // functions use them.
    bool need_vec3_scale = false;
    bool need_vec4_scale = false;
    bool need_vec3_f16_scale = false;
    bool need_vec4_f16_scale = false;
    bool need_query_scale = false;

    std::vector<uint64_t> patched_keys;
    std::unordered_map<uint64_t, uint32_t> key_to_binding_idx;
    std::unordered_map<uint32_t, std::vector<uint32_t>> func_bindings;
    std::unordered_map<uint32_t, std::unordered_set<uint32_t>> func_bindings_seen;

    const auto record_binding_use = [&](uint32_t func_id, uint64_t key) {
        auto [it, inserted] = key_to_binding_idx.try_emplace(key, static_cast<uint32_t>(patched_keys.size()));
        if (inserted) {
            patched_keys.push_back(key);
        }
        const uint32_t bidx = it->second;
        if (func_bindings_seen[func_id].insert(bidx).second) {
            func_bindings[func_id].push_back(bidx);
        }
    };

    cur_func_id = 0;
    for (size_t at = first_function_at; at < word_count;) {
        const uint32_t head = code[at];
        const uint32_t length = head >> 16;
        const uint32_t opcode = head & 0xffffu;
        const uint32_t* w = &code[at];

        if (opcode == OpFunction && length >= 3) {
            cur_func_id = w[2];
        } else if (opcode == OpFunctionEnd) {
            cur_func_id = 0;
        } else if (cur_func_id != 0 && func_insert_at.count(cur_func_id) != 0) {
            uint64_t bkey = 0;
            if (IsSampleUvOpcode(opcode) && length >= 5 && is_eligible_2d_image_operand(w[3]) &&
                sample_needs_scale(w, &bkey)) {
                const auto coord_type_it = value_types.find(w[4]);
                if (coord_type_it != value_types.end()) {
                    const uint32_t ctype = coord_type_it->second;
                    bool ok = false;
                    if (!IsProjSampleOpcode(opcode) && vec2_float_type != 0 &&
                        ctype == vec2_float_type) {
                        ok = true;
                    } else if (IsProjSampleOpcode(opcode) && vec3_float_type != 0 &&
                               ctype == vec3_float_type) {
                        need_vec3_scale = true;
                        ok = true;
                    } else if (IsProjSampleOpcode(opcode) && vec4_float_type != 0 &&
                               ctype == vec4_float_type) {
                        need_vec4_scale = true;
                        ok = true;
                    } else if (!IsProjSampleOpcode(opcode) && vec2_float16_type != 0 &&
                               ctype == vec2_float16_type) {
                        ok = true;
                    } else if (IsProjSampleOpcode(opcode) && vec3_float16_type != 0 &&
                               ctype == vec3_float16_type) {
                        need_vec3_f16_scale = true;
                        ok = true;
                    } else if (IsProjSampleOpcode(opcode) && vec4_float16_type != 0 &&
                               ctype == vec4_float16_type) {
                        need_vec4_f16_scale = true;
                        ok = true;
                    }
                    if (ok) {
                        record_binding_use(cur_func_id, bkey);
                    }
                }
            } else if (IsQuerySizeOpcode(opcode) && length >= 4 &&
                       is_eligible_2d_image_operand(w[3]) &&
                       binding_is_eligible(descriptor_variable(w[3]), &bkey)) {
                bool is_signed = false;
                if (is_int32_vec2_type(w[1], &is_signed)) {
                    need_query_scale = true;
                    record_binding_use(cur_func_id, bkey);
                }
            } else if (IsFetchOpcode(opcode) && length >= 5 &&
                       is_eligible_2d_image_operand(w[3]) && fetch_needs_scale(w, &bkey)) {
                const auto coord_type_it = value_types.find(w[4]);
                bool is_signed = false;
                if (coord_type_it != value_types.end() &&
                    is_int32_vec2_type(coord_type_it->second, &is_signed)) {
                    record_binding_use(cur_func_id, bkey);
                }
            }
        }
        at += length;
    }

    if (patched_keys.empty()) {
        return result;
    }

    uint32_t next_id = code[3];
    const uint32_t num_bindings = static_cast<uint32_t>(patched_keys.size());
    const uint32_t num_uvec4 = (descriptor_words + 3) / 4;

    // Allocate IDs for synthetic UBO variables, types, and constants.
    const bool emit_bool = (bool_type == 0);
    if (emit_bool) {
        bool_type = next_id++;
    }
    const bool emit_u32 = (uint32_type == 0);
    if (emit_u32) {
        uint32_type = next_id++;
    }
    const bool emit_u64 = (uint64_type == 0);
    if (emit_u64) {
        uint64_type = next_id++;
    }
    const bool emit_uvec2 = (use_hash64 && uvec2_type == 0);
    if (emit_uvec2) {
        uvec2_type = next_id++;
    }
    const bool emit_uvec4 = (uvec4_type == 0);
    if (emit_uvec4) {
        uvec4_type = next_id++;
    }
    const bool emit_f32 = (float32_type == 0);
    if (emit_f32) {
        float32_type = next_id++;
    }
    const bool emit_vec2_f32 = (vec2_float_type == 0);
    if (emit_vec2_f32) {
        vec2_float_type = next_id++;
    }
    const bool emit_vec3_f32 =
        ((need_vec3_scale || need_vec3_f16_scale) && vec3_float_type == 0);
    if (emit_vec3_f32) {
        vec3_float_type = next_id++;
    }
    const bool emit_vec4_f32 =
        ((need_vec4_scale || need_vec4_f16_scale) && vec4_float_type == 0);
    if (emit_vec4_f32) {
        vec4_float_type = next_id++;
    }

    const uint32_t const_u32_0 = next_id++;
    const uint32_t const_u32_1 = next_id++;
    const uint32_t const_u32_3 = scalarize_subgroup ? next_id++ : 0u;
    const uint32_t const_u32_64 = next_id++;
    const uint32_t const_u32_uvec4_count = next_id++;
    const uint32_t const_fnv_init = next_id++;
    const uint32_t const_fnv_prime = next_id++;
    const uint32_t const_u64_table_bda = next_id++;
    const uint32_t const_f32_1 = next_id++;
    const uint32_t const_vec2_one = next_id++;
    uint32_t half_vec2_id = 0;
    uint32_t const_f32_half = 0;
    if (need_query_scale) {
        const_f32_half = next_id++;
        half_vec2_id = next_id++;
    }
    std::vector<uint32_t> const_u32_indices(num_uvec4);
    for (uint32_t k = 0; k < num_uvec4; ++k) {
        if (k == 0) {
            const_u32_indices[k] = const_u32_0;
        } else if (k == 1) {
            const_u32_indices[k] = const_u32_1;
        } else {
            const_u32_indices[k] = next_id++;
        }
    }

    const uint32_t arr_uvec4_type = next_id++;
    const uint32_t desc_bytes_struct_type = next_id++;
    const uint32_t ptr_uniform_desc_bytes = next_id++;
    const uint32_t ptr_uniform_uvec4 = next_id++;
    std::vector<uint32_t> synth_vars(num_bindings);
    for (uint32_t b = 0; b < num_bindings; ++b) {
        synth_vars[b] = next_id++;
        const uint64_t key = patched_keys[b];
        result.patched_bindings.push_back(HeapPatchedBinding{
            static_cast<uint32_t>(key >> 32),
            static_cast<uint32_t>(key & 0xffffffffu),
            synth_set,
            synth_binding_base + b,
        });
    }

    const uint32_t arr_table_entry_type = next_id++;
    const uint32_t table_buf_struct_type = next_id++;
    const uint32_t ptr_psb_table_buf = next_id++;
    const uint32_t ptr_psb_uint = next_id++;
    const uint32_t ptr_psb_uvec4 = next_id++;

    result.words.reserve(word_count + 256 + num_bindings * 64);
    // Header (5 words)
    result.words.insert(result.words.end(), code, code + 5);

    // 1. Capabilities
    result.words.insert(result.words.end(), code + 5, code + last_cap_end);
    if (!has_cap_int64) {
        result.words.push_back((2u << 16) | OpCapability);
        result.words.push_back(CapabilityInt64);
    }
    if (!has_cap_psb) {
        result.words.push_back((2u << 16) | OpCapability);
        result.words.push_back(CapabilityPhysicalStorageBufferAddresses);
    }
    if (scalarize_subgroup) {
        if (!has_cap_gn) {
            result.words.push_back((2u << 16) | OpCapability);
            result.words.push_back(CapabilityGroupNonUniform);
        }
        if (!has_cap_gnb) {
            result.words.push_back((2u << 16) | OpCapability);
            result.words.back() = (2u << 16) | OpCapability;
            result.words.push_back(CapabilityGroupNonUniformBallot);
        }
    }

    // 2. Extensions
    result.words.insert(result.words.end(), code + last_cap_end, code + last_ext_end);
    if (!has_ext_psb) {
        const size_t ext_pos = result.words.size();
        result.words.push_back(0);
        AppendSpirvString(result.words, "SPV_KHR_physical_storage_buffer");
        const uint32_t ext_len = static_cast<uint32_t>(result.words.size() - ext_pos);
        result.words[ext_pos] = (ext_len << 16) | OpExtension;
    }

    // 3. ExtInstImport .. Annotations (updating OpMemoryModel and OpEntryPoint)
    const bool need_ep_vars = (code[1] >= 0x00010400u);
    for (size_t at = last_ext_end; at < last_anno_end;) {
        const uint32_t head = code[at];
        const uint32_t length = head >> 16;
        const uint32_t opcode = head & 0xffffu;
        const uint32_t* w = &code[at];

        if (opcode == OpMemoryModel && length >= 3) {
            result.words.insert(result.words.end(), w, w + length);
            if (w[1] == AddressingModelLogical) {
                result.words[result.words.size() - length + 1] = AddressingModelPhysicalStorageBuffer64;
            }
        } else if (opcode == OpEntryPoint && need_ep_vars) {
            const size_t ep_pos = result.words.size();
            result.words.insert(result.words.end(), w, w + length);
            result.words.insert(result.words.end(), synth_vars.begin(), synth_vars.end());
            result.words[ep_pos] =
                ((length + num_bindings) << 16) | OpEntryPoint;
        } else {
            result.words.insert(result.words.end(), w, w + length);
        }
        at += length;
    }

    // Emit new Annotations
    result.words.push_back((4u << 16) | OpDecorate);
    result.words.push_back(arr_uvec4_type);
    result.words.push_back(DecorationArrayStride);
    result.words.push_back(16u);

    result.words.push_back((3u << 16) | OpDecorate);
    result.words.push_back(desc_bytes_struct_type);
    result.words.push_back(DecorationBlock);

    result.words.push_back((5u << 16) | OpMemberDecorate);
    result.words.push_back(desc_bytes_struct_type);
    result.words.push_back(0u);
    result.words.push_back(DecorationOffset);
    result.words.push_back(0u);

    for (uint32_t b = 0; b < num_bindings; ++b) {
        result.words.push_back((4u << 16) | OpDecorate);
        result.words.push_back(synth_vars[b]);
        result.words.push_back(DecorationDescriptorSet);
        result.words.push_back(synth_set);

        result.words.push_back((4u << 16) | OpDecorate);
        result.words.push_back(synth_vars[b]);
        result.words.push_back(DecorationBinding);
        result.words.push_back(synth_binding_base + b);
    }

    result.words.push_back((4u << 16) | OpDecorate);
    result.words.push_back(arr_table_entry_type);
    result.words.push_back(DecorationArrayStride);
    result.words.push_back(16u);

    result.words.push_back((3u << 16) | OpDecorate);
    result.words.push_back(table_buf_struct_type);
    result.words.push_back(DecorationBlock);

    result.words.push_back((4u << 16) | OpMemberDecorate);
    result.words.push_back(table_buf_struct_type);
    result.words.push_back(0u);
    result.words.push_back(DecorationNonWritable);

    result.words.push_back((5u << 16) | OpMemberDecorate);
    result.words.push_back(table_buf_struct_type);
    result.words.push_back(0u);
    result.words.push_back(DecorationOffset);
    result.words.push_back(0u);

    result.words.push_back((4u << 16) | OpMemberDecorate);
    result.words.push_back(table_buf_struct_type);
    result.words.push_back(1u);
    result.words.push_back(DecorationNonWritable);

    result.words.push_back((5u << 16) | OpMemberDecorate);
    result.words.push_back(table_buf_struct_type);
    result.words.push_back(1u);
    result.words.push_back(DecorationOffset);
    result.words.push_back(16u);

    // 4. Types, Constants, Global Variables
    result.words.insert(result.words.end(), code + last_anno_end, code + first_function_at);

    if (emit_bool) {
        result.words.push_back((2u << 16) | OpTypeBool);
        result.words.push_back(bool_type);
    }
    if (emit_u32) {
        result.words.push_back((4u << 16) | OpTypeInt);
        result.words.push_back(uint32_type);
        result.words.push_back(32u);
        result.words.push_back(0u);
    }
    if (emit_u64) {
        result.words.push_back((4u << 16) | OpTypeInt);
        result.words.push_back(uint64_type);
        result.words.push_back(64u);
        result.words.push_back(0u);
    }
    if (emit_uvec2) {
        result.words.push_back((4u << 16) | OpTypeVector);
        result.words.push_back(uvec2_type);
        result.words.push_back(uint32_type);
        result.words.push_back(2u);
    }
    if (emit_uvec4) {
        result.words.push_back((4u << 16) | OpTypeVector);
        result.words.push_back(uvec4_type);
        result.words.push_back(uint32_type);
        result.words.push_back(4u);
    }
    if (emit_f32) {
        result.words.push_back((3u << 16) | OpTypeFloat);
        result.words.push_back(float32_type);
        result.words.push_back(32u);
    }
    if (emit_vec2_f32) {
        result.words.push_back((4u << 16) | OpTypeVector);
        result.words.push_back(vec2_float_type);
        result.words.push_back(float32_type);
        result.words.push_back(2u);
    }
    if (emit_vec3_f32) {
        result.words.push_back((4u << 16) | OpTypeVector);
        result.words.push_back(vec3_float_type);
        result.words.push_back(float32_type);
        result.words.push_back(3u);
    }
    if (emit_vec4_f32) {
        result.words.push_back((4u << 16) | OpTypeVector);
        result.words.push_back(vec4_float_type);
        result.words.push_back(float32_type);
        result.words.push_back(4u);
    }

    const auto emit_const_u32 = [&](uint32_t id, uint32_t val) {
        result.words.push_back((4u << 16) | OpConstant);
        result.words.push_back(uint32_type);
        result.words.push_back(id);
        result.words.push_back(val);
    };
    emit_const_u32(const_u32_0, 0u);
    emit_const_u32(const_u32_1, 1u);
    if (scalarize_subgroup) {
        emit_const_u32(const_u32_3, ScopeSubgroup);
    }
    emit_const_u32(const_u32_64, 64u);
    emit_const_u32(const_u32_uvec4_count, num_uvec4);
    if (use_hash64) {
        const auto emit_const_u64 = [&](uint32_t id, uint64_t val) {
            result.words.push_back((5u << 16) | OpConstant);
            result.words.push_back(uint64_type);
            result.words.push_back(id);
            result.words.push_back(static_cast<uint32_t>(val & 0xffffffffull));
            result.words.push_back(static_cast<uint32_t>(val >> 32));
        };
        emit_const_u64(const_fnv_init, 0xcbf29ce484222325ull);
        emit_const_u64(const_fnv_prime, 0x100000001b3ull);
    } else {
        emit_const_u32(const_fnv_init, 2166136261u);
        emit_const_u32(const_fnv_prime, 16777619u);
    }
    for (uint32_t k = 2; k < num_uvec4; ++k) {
        emit_const_u32(const_u32_indices[k], k);
    }

    result.words.push_back((5u << 16) | OpConstant);
    result.words.push_back(uint64_type);
    result.words.push_back(const_u64_table_bda);
    result.words.push_back(static_cast<uint32_t>(table_bda & 0xffffffffull));
    result.words.push_back(static_cast<uint32_t>(table_bda >> 32));

    result.words.push_back((4u << 16) | OpConstant);
    result.words.push_back(float32_type);
    result.words.push_back(const_f32_1);
    result.words.push_back(FloatBits(1.0f));

    result.words.push_back((5u << 16) | OpConstantComposite);
    result.words.push_back(vec2_float_type);
    result.words.push_back(const_vec2_one);
    result.words.push_back(const_f32_1);
    result.words.push_back(const_f32_1);

    if (need_query_scale) {
        result.words.push_back((4u << 16) | OpConstant);
        result.words.push_back(float32_type);
        result.words.push_back(const_f32_half);
        result.words.push_back(FloatBits(0.5f));

        result.words.push_back((5u << 16) | OpConstantComposite);
        result.words.push_back(vec2_float_type);
        result.words.push_back(half_vec2_id);
        result.words.push_back(const_f32_half);
        result.words.push_back(const_f32_half);
    }

    // Synthetic UBO types & variables
    result.words.push_back((4u << 16) | OpTypeArray);
    result.words.push_back(arr_uvec4_type);
    result.words.push_back(uvec4_type);
    result.words.push_back(const_u32_uvec4_count);

    result.words.push_back((3u << 16) | OpTypeStruct);
    result.words.push_back(desc_bytes_struct_type);
    result.words.push_back(arr_uvec4_type);

    result.words.push_back((4u << 16) | OpTypePointer);
    result.words.push_back(ptr_uniform_desc_bytes);
    result.words.push_back(StorageClassUniform);
    result.words.push_back(desc_bytes_struct_type);

    result.words.push_back((4u << 16) | OpTypePointer);
    result.words.push_back(ptr_uniform_uvec4);
    result.words.push_back(StorageClassUniform);
    result.words.push_back(uvec4_type);

    for (uint32_t b = 0; b < num_bindings; ++b) {
        result.words.push_back((4u << 16) | OpVariable);
        result.words.push_back(ptr_uniform_desc_bytes);
        result.words.push_back(synth_vars[b]);
        result.words.push_back(StorageClassUniform);
    }

    // TableBuf PSB types
    result.words.push_back((4u << 16) | OpTypeArray);
    result.words.push_back(arr_table_entry_type);
    result.words.push_back(uvec4_type);
    result.words.push_back(const_u32_64);

    result.words.push_back((4u << 16) | OpTypeStruct);
    result.words.push_back(table_buf_struct_type);
    result.words.push_back(uint32_type);
    result.words.push_back(arr_table_entry_type);

    result.words.push_back((4u << 16) | OpTypePointer);
    result.words.push_back(ptr_psb_table_buf);
    result.words.push_back(StorageClassPhysicalStorageBuffer);
    result.words.push_back(table_buf_struct_type);

    result.words.push_back((4u << 16) | OpTypePointer);
    result.words.push_back(ptr_psb_uint);
    result.words.push_back(StorageClassPhysicalStorageBuffer);
    result.words.push_back(uint32_type);

    result.words.push_back((4u << 16) | OpTypePointer);
    result.words.push_back(ptr_psb_uvec4);
    result.words.push_back(StorageClassPhysicalStorageBuffer);
    result.words.push_back(uvec4_type);

    // 5. Functions
    cur_func_id = 0;
    uint32_t cur_orig_entry_label = 0;
    uint32_t cur_exit_label = 0;
    std::unordered_map<uint32_t, uint32_t> binding_scale_vec2_id;

    const auto emit_func_lookups = [&](uint32_t func_id) {
        binding_scale_vec2_id.clear();
        const auto fit = func_bindings.find(func_id);
        if (fit == func_bindings.end() || fit->second.empty()) {
            return;
        }
        uint32_t cur_blk = func_entry_label[func_id];
        cur_orig_entry_label = cur_blk;

        const uint32_t tbl_id = next_id++;
        result.words.push_back((4u << 16) | OpConvertUToPtr);
        result.words.push_back(ptr_psb_table_buf);
        result.words.push_back(tbl_id);
        result.words.push_back(const_u64_table_bda);

        const uint32_t cnt_ptr_id = next_id++;
        result.words.push_back((5u << 16) | OpAccessChain);
        result.words.push_back(ptr_psb_uint);
        result.words.push_back(cnt_ptr_id);
        result.words.push_back(tbl_id);
        result.words.push_back(const_u32_0);

        const uint32_t raw_cnt_id = next_id++;
        result.words.push_back((6u << 16) | OpLoad);
        result.words.push_back(uint32_type);
        result.words.push_back(raw_cnt_id);
        result.words.push_back(cnt_ptr_id);
        result.words.push_back(MemoryAccessAligned);
        result.words.push_back(16u);

        const uint32_t cnt_lt_id = next_id++;
        result.words.push_back((5u << 16) | OpULessThan);
        result.words.push_back(bool_type);
        result.words.push_back(cnt_lt_id);
        result.words.push_back(raw_cnt_id);
        result.words.push_back(const_u32_64);

        uint32_t cnt_id = next_id++;
        result.words.push_back((6u << 16) | OpSelect);
        result.words.push_back(uint32_type);
        result.words.push_back(cnt_id);
        result.words.push_back(cnt_lt_id);
        result.words.push_back(raw_cnt_id);
        result.words.push_back(const_u32_64);
        if (scalarize_subgroup) {
            const uint32_t sc_cnt_id = next_id++;
            result.words.push_back((5u << 16) | OpGroupNonUniformBroadcastFirst);
            result.words.push_back(uint32_type);
            result.words.push_back(sc_cnt_id);
            result.words.push_back(const_u32_3);
            result.words.push_back(cnt_id);
            cnt_id = sc_cnt_id;
        }

        for (const uint32_t bidx : fit->second) {
            // Load descriptor uvec4s and compute unrolled FNV-1a hash.
            std::vector<uint32_t> loaded_uvec4(num_uvec4);
            for (uint32_t k = 0; k < num_uvec4; ++k) {
                const uint32_t ptr_id = next_id++;
                result.words.push_back((6u << 16) | OpAccessChain);
                result.words.push_back(ptr_uniform_uvec4);
                result.words.push_back(ptr_id);
                result.words.push_back(synth_vars[bidx]);
                result.words.push_back(const_u32_0);
                result.words.push_back(const_u32_indices[k]);

                const uint32_t val_id = next_id++;
                result.words.push_back((4u << 16) | OpLoad);
                result.words.push_back(uvec4_type);
                result.words.push_back(val_id);
                result.words.push_back(ptr_id);
                loaded_uvec4[k] = val_id;
            }

            uint32_t h_id = const_fnv_init;
            if (use_hash64) {
                for (uint32_t widx = 0; widx < descriptor_words; ++widx) {
                    const uint32_t word_id = next_id++;
                    result.words.push_back((5u << 16) | OpCompositeExtract);
                    result.words.push_back(uint32_type);
                    result.words.push_back(word_id);
                    result.words.push_back(loaded_uvec4[widx >> 2]);
                    result.words.push_back(widx & 3u);

                    const uint32_t w64_id = next_id++;
                    result.words.push_back((4u << 16) | OpUConvert);
                    result.words.push_back(uint64_type);
                    result.words.push_back(w64_id);
                    result.words.push_back(word_id);

                    const uint32_t xor_id = next_id++;
                    result.words.push_back((5u << 16) | OpBitwiseXor);
                    result.words.push_back(uint64_type);
                    result.words.push_back(xor_id);
                    result.words.push_back(h_id);
                    result.words.push_back(w64_id);

                    const uint32_t mul_id = next_id++;
                    result.words.push_back((5u << 16) | OpIMul);
                    result.words.push_back(uint64_type);
                    result.words.push_back(mul_id);
                    result.words.push_back(xor_id);
                    result.words.push_back(const_fnv_prime);
                    h_id = mul_id;
                }
                if (scalarize_subgroup) {
                    const uint32_t h_vec_id = next_id++;
                    result.words.push_back((4u << 16) | OpBitcast);
                    result.words.push_back(uvec2_type);
                    result.words.push_back(h_vec_id);
                    result.words.push_back(h_id);

                    const uint32_t sc_vec_id = next_id++;
                    result.words.push_back((5u << 16) | OpGroupNonUniformBroadcastFirst);
                    result.words.push_back(uvec2_type);
                    result.words.push_back(sc_vec_id);
                    result.words.push_back(const_u32_3);
                    result.words.push_back(h_vec_id);

                    const uint32_t sc_h_id = next_id++;
                    result.words.push_back((4u << 16) | OpBitcast);
                    result.words.push_back(uint64_type);
                    result.words.push_back(sc_h_id);
                    result.words.push_back(sc_vec_id);
                    h_id = sc_h_id;
                }
            } else {
                for (uint32_t widx = 0; widx < descriptor_words; ++widx) {
                    const uint32_t word_id = next_id++;
                    result.words.push_back((5u << 16) | OpCompositeExtract);
                    result.words.push_back(uint32_type);
                    result.words.push_back(word_id);
                    result.words.push_back(loaded_uvec4[widx >> 2]);
                    result.words.push_back(widx & 3u);

                    const uint32_t xor_id = next_id++;
                    result.words.push_back((5u << 16) | OpBitwiseXor);
                    result.words.push_back(uint32_type);
                    result.words.push_back(xor_id);
                    result.words.push_back(h_id);
                    result.words.push_back(word_id);

                    const uint32_t mul_id = next_id++;
                    result.words.push_back((5u << 16) | OpIMul);
                    result.words.push_back(uint32_type);
                    result.words.push_back(mul_id);
                    result.words.push_back(xor_id);
                    result.words.push_back(const_fnv_prime);
                    h_id = mul_id;
                }
                if (scalarize_subgroup) {
                    const uint32_t sc_h_id = next_id++;
                    result.words.push_back((5u << 16) | OpGroupNonUniformBroadcastFirst);
                    result.words.push_back(uint32_type);
                    result.words.push_back(sc_h_id);
                    result.words.push_back(const_u32_3);
                    result.words.push_back(h_id);
                    h_id = sc_h_id;
                }
            }

            // Structured lookup loop over entries[0..cnt_id).
            const uint32_t loop_hdr = next_id++;
            const uint32_t loop_body = next_id++;
            const uint32_t match_blk = next_id++;
            const uint32_t sel_merge = next_id++;
            const uint32_t loop_cont = next_id++;
            const uint32_t loop_merge = next_id++;
            const uint32_t i_phi = next_id++;
            const uint32_t i_next = next_id++;
            const uint32_t cond_id = next_id++;
            const uint32_t entry_ptr = next_id++;
            const uint32_t entry_val = next_id++;
            const uint32_t entry_hash = next_id++;
            const uint32_t eq_id = next_id++;
            const uint32_t sx_u = next_id++;
            const uint32_t sy_u = next_id++;
            const uint32_t sx_f = next_id++;
            const uint32_t sy_f = next_id++;
            const uint32_t matched_scale = next_id++;
            const uint32_t scale_res = next_id++;

            result.words.push_back((2u << 16) | OpBranch);
            result.words.push_back(loop_hdr);

            result.words.push_back((2u << 16) | OpLabel);
            result.words.push_back(loop_hdr);

            result.words.push_back((7u << 16) | OpPhi);
            result.words.push_back(uint32_type);
            result.words.push_back(i_phi);
            result.words.push_back(const_u32_0);
            result.words.push_back(cur_blk);
            result.words.push_back(i_next);
            result.words.push_back(loop_cont);

            result.words.push_back((5u << 16) | OpULessThan);
            result.words.push_back(bool_type);
            result.words.push_back(cond_id);
            result.words.push_back(i_phi);
            result.words.push_back(cnt_id);

            result.words.push_back((4u << 16) | OpLoopMerge);
            result.words.push_back(loop_merge);
            result.words.push_back(loop_cont);
            result.words.push_back(0u);

            result.words.push_back((4u << 16) | OpBranchConditional);
            result.words.push_back(cond_id);
            result.words.push_back(loop_body);
            result.words.push_back(loop_merge);

            result.words.push_back((2u << 16) | OpLabel);
            result.words.push_back(loop_body);

            result.words.push_back((6u << 16) | OpAccessChain);
            result.words.push_back(ptr_psb_uvec4);
            result.words.push_back(entry_ptr);
            result.words.push_back(tbl_id);
            result.words.push_back(const_u32_1);
            result.words.push_back(i_phi);

            result.words.push_back((6u << 16) | OpLoad);
            result.words.push_back(uvec4_type);
            result.words.push_back(entry_val);
            result.words.push_back(entry_ptr);
            result.words.push_back(MemoryAccessAligned);
            result.words.push_back(16u);

            if (use_hash64) {
                const uint32_t entry_hash_vec = next_id++;
                result.words.push_back((7u << 16) | OpVectorShuffle);
                result.words.push_back(uvec2_type);
                result.words.push_back(entry_hash_vec);
                result.words.push_back(entry_val);
                result.words.push_back(entry_val);
                result.words.push_back(0u);
                result.words.push_back(1u);

                result.words.push_back((4u << 16) | OpBitcast);
                result.words.push_back(uint64_type);
                result.words.push_back(entry_hash);
                result.words.push_back(entry_hash_vec);
            } else {
                result.words.push_back((5u << 16) | OpCompositeExtract);
                result.words.push_back(uint32_type);
                result.words.push_back(entry_hash);
                result.words.push_back(entry_val);
                result.words.push_back(0u);
            }

            result.words.push_back((5u << 16) | OpIEqual);
            result.words.push_back(bool_type);
            result.words.push_back(eq_id);
            result.words.push_back(entry_hash);
            result.words.push_back(h_id);

            result.words.push_back((3u << 16) | OpSelectionMerge);
            result.words.push_back(sel_merge);
            result.words.push_back(0u);

            result.words.push_back((4u << 16) | OpBranchConditional);
            result.words.push_back(eq_id);
            result.words.push_back(match_blk);
            result.words.push_back(sel_merge);

            result.words.push_back((2u << 16) | OpLabel);
            result.words.push_back(match_blk);

            result.words.push_back((5u << 16) | OpCompositeExtract);
            result.words.push_back(uint32_type);
            result.words.push_back(sx_u);
            result.words.push_back(entry_val);
            result.words.push_back(use_hash64 ? 2u : 1u);

            result.words.push_back((5u << 16) | OpCompositeExtract);
            result.words.push_back(uint32_type);
            result.words.push_back(sy_u);
            result.words.push_back(entry_val);
            result.words.push_back(use_hash64 ? 3u : 2u);

            result.words.push_back((4u << 16) | OpBitcast);
            result.words.push_back(float32_type);
            result.words.push_back(sx_f);
            result.words.push_back(sx_u);

            result.words.push_back((4u << 16) | OpBitcast);
            result.words.push_back(float32_type);
            result.words.push_back(sy_f);
            result.words.push_back(sy_u);

            result.words.push_back((5u << 16) | OpCompositeConstruct);
            result.words.push_back(vec2_float_type);
            result.words.push_back(matched_scale);
            result.words.push_back(sx_f);
            result.words.push_back(sy_f);

            result.words.push_back((2u << 16) | OpBranch);
            result.words.push_back(loop_merge);

            result.words.push_back((2u << 16) | OpLabel);
            result.words.push_back(sel_merge);
            result.words.push_back((2u << 16) | OpBranch);
            result.words.push_back(loop_cont);

            result.words.push_back((2u << 16) | OpLabel);
            result.words.push_back(loop_cont);

            result.words.push_back((5u << 16) | OpIAdd);
            result.words.push_back(uint32_type);
            result.words.push_back(i_next);
            result.words.push_back(i_phi);
            result.words.push_back(const_u32_1);

            result.words.push_back((2u << 16) | OpBranch);
            result.words.push_back(loop_hdr);

            result.words.push_back((2u << 16) | OpLabel);
            result.words.push_back(loop_merge);

            result.words.push_back((7u << 16) | OpPhi);
            result.words.push_back(vec2_float_type);
            result.words.push_back(scale_res);
            result.words.push_back(const_vec2_one);
            result.words.push_back(loop_hdr);
            result.words.push_back(matched_scale);
            result.words.push_back(match_blk);

            binding_scale_vec2_id[bidx] = scale_res;
            cur_blk = loop_merge;
        }
        cur_exit_label = cur_blk;
    };

    const auto make_scale_for_type = [&](uint32_t scale_vec2_id, uint32_t coord_type_id,
                                         bool is_proj, uint32_t* out_f32_convert_type) -> uint32_t {
        *out_f32_convert_type = 0;
        if (!is_proj && coord_type_id == vec2_float_type) {
            return scale_vec2_id;
        }
        if (is_proj && (coord_type_id == vec3_float_type || coord_type_id == vec4_float_type)) {
            const uint32_t sx = next_id++;
            result.words.push_back((5u << 16) | OpCompositeExtract);
            result.words.push_back(float32_type);
            result.words.push_back(sx);
            result.words.push_back(scale_vec2_id);
            result.words.push_back(0u);

            const uint32_t sy = next_id++;
            result.words.push_back((5u << 16) | OpCompositeExtract);
            result.words.push_back(float32_type);
            result.words.push_back(sy);
            result.words.push_back(scale_vec2_id);
            result.words.push_back(1u);

            const uint32_t vec_id = next_id++;
            if (coord_type_id == vec3_float_type) {
                result.words.push_back((6u << 16) | OpCompositeConstruct);
                result.words.push_back(vec3_float_type);
                result.words.push_back(vec_id);
                result.words.push_back(sx);
                result.words.push_back(sy);
                result.words.push_back(const_f32_1);
            } else {
                result.words.push_back((7u << 16) | OpCompositeConstruct);
                result.words.push_back(vec4_float_type);
                result.words.push_back(vec_id);
                result.words.push_back(sx);
                result.words.push_back(sy);
                result.words.push_back(const_f32_1);
                result.words.push_back(const_f32_1);
            }
            return vec_id;
        }
        if (!is_proj && coord_type_id == vec2_float16_type && vec2_float16_type != 0) {
            const uint32_t f16_id = next_id++;
            result.words.push_back((4u << 16) | OpFConvert);
            result.words.push_back(vec2_float16_type);
            result.words.push_back(f16_id);
            result.words.push_back(scale_vec2_id);
            *out_f32_convert_type = vec2_float_type;
            return f16_id;
        }
        if (is_proj &&
            ((coord_type_id == vec3_float16_type && vec3_float16_type != 0) ||
             (coord_type_id == vec4_float16_type && vec4_float16_type != 0))) {
            const uint32_t sx = next_id++;
            result.words.push_back((5u << 16) | OpCompositeExtract);
            result.words.push_back(float32_type);
            result.words.push_back(sx);
            result.words.push_back(scale_vec2_id);
            result.words.push_back(0u);

            const uint32_t sy = next_id++;
            result.words.push_back((5u << 16) | OpCompositeExtract);
            result.words.push_back(float32_type);
            result.words.push_back(sy);
            result.words.push_back(scale_vec2_id);
            result.words.push_back(1u);

            const bool is_v3 = (coord_type_id == vec3_float16_type);
            const uint32_t f32_vec_type = is_v3 ? vec3_float_type : vec4_float_type;
            const uint32_t f32_vec_id = next_id++;
            if (is_v3) {
                result.words.push_back((6u << 16) | OpCompositeConstruct);
                result.words.push_back(f32_vec_type);
                result.words.push_back(f32_vec_id);
                result.words.push_back(sx);
                result.words.push_back(sy);
                result.words.push_back(const_f32_1);
            } else {
                result.words.push_back((7u << 16) | OpCompositeConstruct);
                result.words.push_back(f32_vec_type);
                result.words.push_back(f32_vec_id);
                result.words.push_back(sx);
                result.words.push_back(sy);
                result.words.push_back(const_f32_1);
                result.words.push_back(const_f32_1);
            }

            const uint32_t f16_id = next_id++;
            result.words.push_back((4u << 16) | OpFConvert);
            result.words.push_back(coord_type_id);
            result.words.push_back(f16_id);
            result.words.push_back(f32_vec_id);
            *out_f32_convert_type = f32_vec_type;
            return f16_id;
        }
        return 0;
    };

    for (size_t at = first_function_at; at < word_count;) {
        const uint32_t head = code[at];
        const uint32_t length = head >> 16;
        const uint32_t opcode = head & 0xffffu;
        const uint32_t* w = &code[at];

        if (opcode == OpFunction && length >= 3) {
            cur_func_id = w[2];
            cur_orig_entry_label = 0;
            cur_exit_label = 0;
            binding_scale_vec2_id.clear();
        } else if (opcode == OpFunctionEnd) {
            cur_func_id = 0;
            cur_orig_entry_label = 0;
            cur_exit_label = 0;
            binding_scale_vec2_id.clear();
        }

        if (cur_func_id != 0) {
            const auto ins_it = func_insert_at.find(cur_func_id);
            if (ins_it != func_insert_at.end() && at == ins_it->second) {
                emit_func_lookups(cur_func_id);
            }
        }

        if (opcode == OpPhi && cur_orig_entry_label != 0 && cur_exit_label != 0 &&
            cur_orig_entry_label != cur_exit_label) {
            const size_t phi_pos = result.words.size();
            result.words.insert(result.words.end(), w, w + length);
            for (uint32_t i = 3; i + 1 < length; i += 2) {
                if (result.words[phi_pos + i + 1] == cur_orig_entry_label) {
                    result.words[phi_pos + i + 1] = cur_exit_label;
                }
            }
            at += length;
            continue;
        }

        uint64_t bkey = 0;
        if (IsSampleUvOpcode(opcode) && length >= 5 && is_eligible_2d_image_operand(w[3]) &&
            sample_needs_scale(w, &bkey)) {
            const auto bit = key_to_binding_idx.find(bkey);
            const auto sit = bit != key_to_binding_idx.end()
                                 ? binding_scale_vec2_id.find(bit->second)
                                 : binding_scale_vec2_id.end();
            const auto coord_type_it = value_types.find(w[4]);
            if (sit != binding_scale_vec2_id.end() && coord_type_it != value_types.end()) {
                uint32_t f32_convert_type_id = 0;
                const uint32_t coord_type_id = coord_type_it->second;
                const uint32_t scale_val_id = make_scale_for_type(
                    sit->second, coord_type_id, IsProjSampleOpcode(opcode), &f32_convert_type_id);
                if (scale_val_id != 0) {
                    uint32_t scaled_coord_id = next_id++;
                    result.words.push_back((5u << 16) | OpFMul);
                    result.words.push_back(coord_type_id);
                    result.words.push_back(scaled_coord_id);
                    result.words.push_back(w[4]);
                    result.words.push_back(scale_val_id);

                    if (f32_convert_type_id != 0) {
                        const uint32_t converted_id = next_id++;
                        result.words.push_back((4u << 16) | OpFConvert);
                        result.words.push_back(f32_convert_type_id);
                        result.words.push_back(converted_id);
                        result.words.push_back(scaled_coord_id);
                        scaled_coord_id = converted_id;
                    }

                    const size_t sample_pos = result.words.size();
                    result.words.insert(result.words.end(), w, w + length);
                    result.words[sample_pos + 4] = scaled_coord_id;
                    ++result.patched_samples;
                    result.modified = true;
                    at += length;
                    continue;
                }
            }
        } else if (IsQuerySizeOpcode(opcode) && length >= 4 &&
                   is_eligible_2d_image_operand(w[3]) &&
                   binding_is_eligible(descriptor_variable(w[3]), &bkey)) {
            const auto bit = key_to_binding_idx.find(bkey);
            const auto sit = bit != key_to_binding_idx.end()
                                 ? binding_scale_vec2_id.find(bit->second)
                                 : binding_scale_vec2_id.end();
            bool is_signed = false;
            if (sit != binding_scale_vec2_id.end() && is_int32_vec2_type(w[1], &is_signed)) {
                const uint32_t res_type_id = w[1];
                const uint32_t orig_res_id = w[2];
                const uint32_t raw_size_id = next_id++;

                const size_t query_pos = result.words.size();
                result.words.insert(result.words.end(), w, w + length);
                result.words[query_pos + 2] = raw_size_id;

                const uint32_t fsize_id = next_id++;
                result.words.push_back((4u << 16) | (is_signed ? OpConvertSToF : OpConvertUToF));
                result.words.push_back(vec2_float_type);
                result.words.push_back(fsize_id);
                result.words.push_back(raw_size_id);

                const uint32_t scaled_f_id = next_id++;
                result.words.push_back((5u << 16) | OpFMul);
                result.words.push_back(vec2_float_type);
                result.words.push_back(scaled_f_id);
                result.words.push_back(fsize_id);
                result.words.push_back(sit->second);

                const uint32_t rounded_f_id = next_id++;
                result.words.push_back((5u << 16) | OpFAdd);
                result.words.push_back(vec2_float_type);
                result.words.push_back(rounded_f_id);
                result.words.push_back(scaled_f_id);
                result.words.push_back(half_vec2_id);

                result.words.push_back((4u << 16) | (is_signed ? OpConvertFToS : OpConvertFToU));
                result.words.push_back(res_type_id);
                result.words.push_back(orig_res_id);
                result.words.push_back(rounded_f_id);

                ++result.patched_queries;
                result.modified = true;
                at += length;
                continue;
            }
        } else if (IsFetchOpcode(opcode) && length >= 5 &&
                   is_eligible_2d_image_operand(w[3]) && fetch_needs_scale(w, &bkey)) {
            const auto bit = key_to_binding_idx.find(bkey);
            const auto sit = bit != key_to_binding_idx.end()
                                 ? binding_scale_vec2_id.find(bit->second)
                                 : binding_scale_vec2_id.end();
            const auto coord_type_it = value_types.find(w[4]);
            bool is_signed = false;
            if (sit != binding_scale_vec2_id.end() && coord_type_it != value_types.end() &&
                is_int32_vec2_type(coord_type_it->second, &is_signed)) {
                const uint32_t coord_type_id = coord_type_it->second;
                const uint32_t fcoord_id = next_id++;
                result.words.push_back((4u << 16) | (is_signed ? OpConvertSToF : OpConvertUToF));
                result.words.push_back(vec2_float_type);
                result.words.push_back(fcoord_id);
                result.words.push_back(w[4]);

                const uint32_t scaled_f_id = next_id++;
                result.words.push_back((5u << 16) | OpFMul);
                result.words.push_back(vec2_float_type);
                result.words.push_back(scaled_f_id);
                result.words.push_back(fcoord_id);
                result.words.push_back(sit->second);

                const uint32_t scaled_i_id = next_id++;
                result.words.push_back((4u << 16) | (is_signed ? OpConvertFToS : OpConvertFToU));
                result.words.push_back(coord_type_id);
                result.words.push_back(scaled_i_id);
                result.words.push_back(scaled_f_id);

                const size_t fetch_pos = result.words.size();
                result.words.insert(result.words.end(), w, w + length);
                result.words[fetch_pos + 4] = scaled_i_id;
                ++result.patched_samples;
                result.modified = true;
                at += length;
                continue;
            }
        }

        result.words.insert(result.words.end(), w, w + length);
        at += length;
    }

    if (!result.modified) {
        result.words.clear();
        result.patched_bindings.clear();
        return result;
    }
    result.words[3] = next_id;
    return result;
}

VertexJitterRewriteResult RewritePreRastPositionJitter(const uint32_t* code, size_t size_bytes,
                                                       uint32_t push_offset) {
    VertexJitterRewriteResult result;
    if (code == nullptr || size_bytes < 20 || (size_bytes % 4) != 0) {
        return result;
    }
    if (code[0] != kSpirvMagic || code[3] == 0) {
        return result;
    }

    const size_t word_count = size_bytes / 4;
    const uint32_t spv_version = code[1];

    struct StructInfo {
        size_t inst_at = 0;
        std::vector<uint32_t> members;
        std::unordered_map<uint32_t, uint32_t> member_offsets;
        uint32_t builtin_pos_member = UINT32_MAX;
    };
    struct TypeInfo {
        uint32_t opcode = 0;
        uint32_t elem = 0;
        uint32_t count = 0;
        uint32_t width = 0;
        uint32_t storage = 0;
    };
    struct GlobalVar {
        uint32_t var_id = 0;
        uint32_t ptr_type = 0;
        uint32_t storage = 0;
    };

    std::unordered_map<uint32_t, TypeInfo> types;
    std::unordered_map<uint32_t, StructInfo> structs;
    std::unordered_map<uint32_t, uint32_t> uint_consts; // value -> id
    std::unordered_set<uint32_t> builtin_pos_vars;
    std::vector<GlobalVar> global_vars;
    std::unordered_map<uint32_t, uint32_t> entry_models; // func_id -> ExecutionModel
    bool has_geometry = false;

    uint32_t float32_type = 0;
    uint32_t vec2_type = 0;
    uint32_t vec4_type = 0;
    uint32_t uint32_type = 0;
    uint32_t ptr_out_vec4 = 0;
    uint32_t ptr_pc_vec2 = 0;

    size_t last_anno_end = 0;
    size_t first_type_at = 0;
    size_t first_function_at = 0;
    size_t pending_line_at = 0;

    for (size_t at = 5; at < word_count;) {
        const uint32_t head = code[at];
        const uint32_t length = head >> 16;
        const uint32_t opcode = head & 0xffffu;
        if (length == 0 || at + length > word_count) {
            return result;
        }
        const uint32_t* w = &code[at];

        if (first_function_at == 0) {
            if (opcode == OpLine) {
                if (pending_line_at == 0) {
                    pending_line_at = at;
                }
            } else if (opcode == OpFunction) {
                first_function_at = pending_line_at != 0 ? pending_line_at : at;
            } else {
                pending_line_at = 0;
            }
        }

        if (first_type_at == 0 &&
            ((opcode >= OpTypeVoid && opcode <= OpTypeFunction) ||
             opcode == OpTypeForwardPointer || opcode == OpConstant ||
             opcode == OpConstantComposite || opcode == OpVariable)) {
            first_type_at = at;
        }

        if (opcode == OpEntryPoint && length >= 4) {
            const uint32_t model = w[1];
            if (model == ExecutionModelVertex ||
                model == ExecutionModelTessellationEvaluation ||
                model == ExecutionModelGeometry) {
                entry_models[w[2]] = model;
                if (model == ExecutionModelGeometry) {
                    has_geometry = true;
                }
            }
        } else if (opcode == OpDecorate || opcode == OpMemberDecorate ||
                   opcode == OpDecorationGroup || opcode == OpGroupDecorate ||
                   opcode == OpGroupMemberDecorate || opcode == OpDecorateId ||
                   opcode == OpDecorateString || opcode == OpMemberDecorateString) {
            last_anno_end = at + length;
            if (opcode == OpDecorate && length >= 4 && w[2] == DecorationBuiltIn &&
                w[3] == BuiltInPosition) {
                builtin_pos_vars.insert(w[1]);
            } else if (opcode == OpMemberDecorate && length >= 5 && w[3] == DecorationBuiltIn &&
                       w[4] == BuiltInPosition) {
                structs[w[1]].builtin_pos_member = w[2];
            } else if (opcode == OpMemberDecorate && length >= 5 && w[3] == DecorationOffset) {
                structs[w[1]].member_offsets[w[2]] = w[4];
            }
        } else if (opcode == OpTypeFloat && length >= 3) {
            TypeInfo ti;
            ti.opcode = opcode;
            ti.width = w[2];
            types[w[1]] = ti;
            if (w[2] == 32 && float32_type == 0) {
                float32_type = w[1];
            }
        } else if (opcode == OpTypeInt && length >= 4) {
            TypeInfo ti;
            ti.opcode = opcode;
            ti.width = w[2];
            types[w[1]] = ti;
            if (w[2] == 32 && w[3] == 0 && uint32_type == 0) {
                uint32_type = w[1];
            }
        } else if (opcode == OpTypeVector && length >= 4) {
            TypeInfo ti;
            ti.opcode = opcode;
            ti.elem = w[2];
            ti.count = w[3];
            types[w[1]] = ti;
            if (w[2] == float32_type && w[3] == 2 && vec2_type == 0) {
                vec2_type = w[1];
            } else if (w[2] == float32_type && w[3] == 4 && vec4_type == 0) {
                vec4_type = w[1];
            }
        } else if (opcode == OpTypeMatrix && length >= 4) {
            TypeInfo ti;
            ti.opcode = opcode;
            ti.elem = w[2];
            ti.count = w[3];
            types[w[1]] = ti;
        } else if (opcode == OpTypeStruct && length >= 2) {
            StructInfo& si = structs[w[1]];
            si.inst_at = at;
            si.members.assign(w + 2, w + length);
        } else if (opcode == OpTypePointer && length >= 4) {
            TypeInfo ti;
            ti.opcode = opcode;
            ti.storage = w[2];
            ti.elem = w[3];
            types[w[1]] = ti;
            if (w[2] == StorageClassOutput && w[3] == vec4_type && ptr_out_vec4 == 0) {
                ptr_out_vec4 = w[1];
            } else if (w[2] == StorageClassPushConstant && w[3] == vec2_type &&
                       ptr_pc_vec2 == 0) {
                ptr_pc_vec2 = w[1];
            }
        } else if (opcode == OpConstant && length >= 4) {
            if (w[1] == uint32_type) {
                uint_consts.try_emplace(w[3], w[2]);
            }
        } else if (opcode == OpVariable && first_function_at == 0 && length >= 4) {
            global_vars.push_back(GlobalVar{w[2], w[1], w[3]});
        }

        at += length;
    }

    if (entry_models.empty() || first_function_at == 0) {
        return result;
    }
    if (last_anno_end == 0) {
        last_anno_end = first_type_at != 0 ? first_type_at : first_function_at;
    }

    // Locate the Output Position variable (direct vec4 or gl_PerVertex struct member).
    uint32_t pos_var = 0;
    bool pos_is_member = false;
    uint32_t pos_member_idx = 0;
    for (const GlobalVar& gv : global_vars) {
        if (gv.storage != StorageClassOutput) {
            continue;
        }
        if (builtin_pos_vars.count(gv.var_id) != 0) {
            pos_var = gv.var_id;
            pos_is_member = false;
            break;
        }
        const auto pt_it = types.find(gv.ptr_type);
        if (pt_it == types.end()) {
            continue;
        }
        const auto st_it = structs.find(pt_it->second.elem);
        if (st_it != structs.end() && st_it->second.builtin_pos_member != UINT32_MAX) {
            pos_var = gv.var_id;
            pos_is_member = true;
            pos_member_idx = st_it->second.builtin_pos_member;
            break;
        }
    }
    if (pos_var == 0) {
        return result;
    }

    const auto type_byte_size = [&](uint32_t tid) -> uint32_t {
        const auto it = types.find(tid);
        if (it == types.end()) {
            return 16u;
        }
        const TypeInfo& ti = it->second;
        if (ti.opcode == OpTypeFloat || ti.opcode == OpTypeInt) {
            return std::max<uint32_t>(4u, ti.width / 8u);
        }
        if (ti.opcode == OpTypeVector) {
            const auto eit = types.find(ti.elem);
            const uint32_t eb = (eit != types.end() && eit->second.width != 0)
                                    ? std::max<uint32_t>(4u, eit->second.width / 8u)
                                    : 4u;
            return eb * ti.count;
        }
        if (ti.opcode == OpTypeMatrix) {
            const auto cit = types.find(ti.elem);
            const uint32_t cb = (cit != types.end() && cit->second.count != 0)
                                    ? 4u * cit->second.count
                                    : 16u;
            return cb * ti.count;
        }
        return 16u;
    };

    // Check existing PushConstant variable (Vulkan allows at most one per entry point).
    uint32_t existing_pc_var = 0;
    uint32_t existing_pc_struct = 0;
    uint32_t pc_member_idx = 0;
    for (const GlobalVar& gv : global_vars) {
        if (gv.storage != StorageClassPushConstant) {
            continue;
        }
        if (existing_pc_var != 0) {
            return result; // Multiple PushConstant variables: unsupported.
        }
        existing_pc_var = gv.var_id;
        const auto pt_it = types.find(gv.ptr_type);
        if (pt_it == types.end()) {
            return result;
        }
        existing_pc_struct = pt_it->second.elem;
    }

    if (existing_pc_var != 0) {
        const auto st_it = structs.find(existing_pc_struct);
        if (st_it == structs.end() || st_it->second.inst_at == 0) {
            return result;
        }
        const StructInfo& si = st_it->second;
        for (size_t i = 0; i < si.members.size(); ++i) {
            const auto off_it = si.member_offsets.find(static_cast<uint32_t>(i));
            if (off_it == si.member_offsets.end()) {
                continue;
            }
            const uint32_t moff = off_it->second;
            const uint32_t msz = type_byte_size(si.members[i]);
            if (moff < push_offset + 8u && moff + msz > push_offset) {
                result.skipped_existing_push_overlap = true;
                return result;
            }
        }
        for (const auto& [tid, ti] : types) {
            if (ti.opcode == OpTypePointer && ti.elem == existing_pc_struct &&
                ti.storage != StorageClassPushConstant) {
                return result;
            }
        }
        pc_member_idx = static_cast<uint32_t>(si.members.size());
    }

    // Allocate/reuse IDs for types, constants, and PushConstant variable.
    uint32_t next_id = code[3];
    const bool need_float32 = (float32_type == 0);
    if (need_float32) {
        float32_type = next_id++;
    }
    const bool need_vec2 = (vec2_type == 0);
    if (need_vec2) {
        vec2_type = next_id++;
    }
    const bool need_vec4 = (vec4_type == 0);
    if (need_vec4) {
        vec4_type = next_id++;
    }
    const bool need_uint32 = (uint32_type == 0);
    if (need_uint32) {
        uint32_type = next_id++;
    }
    const bool need_ptr_out_vec4 = pos_is_member && (ptr_out_vec4 == 0);
    if (need_ptr_out_vec4) {
        ptr_out_vec4 = next_id++;
    }
    const bool need_ptr_pc_vec2 = (ptr_pc_vec2 == 0);
    if (need_ptr_pc_vec2) {
        ptr_pc_vec2 = next_id++;
    }

    uint32_t const_pos_member_id = 0;
    bool need_const_pos_member = false;
    if (pos_is_member) {
        const auto it = uint_consts.find(pos_member_idx);
        if (it != uint_consts.end()) {
            const_pos_member_id = it->second;
        } else {
            const_pos_member_id = next_id++;
            uint_consts.emplace(pos_member_idx, const_pos_member_id);
            need_const_pos_member = true;
        }
    }

    uint32_t const_pc_member_id = 0;
    bool need_const_pc_member = false;
    {
        const auto it = uint_consts.find(pc_member_idx);
        if (it != uint_consts.end()) {
            const_pc_member_id = it->second;
        } else {
            const_pc_member_id = next_id++;
            uint_consts.emplace(pc_member_idx, const_pc_member_id);
            need_const_pc_member = true;
        }
    }

    uint32_t pc_struct_id = existing_pc_struct;
    uint32_t ptr_pc_struct_id = 0;
    uint32_t pc_var_id = existing_pc_var;
    const bool need_new_pc_var = (existing_pc_var == 0);
    if (need_new_pc_var) {
        pc_struct_id = next_id++;
        ptr_pc_struct_id = next_id++;
        pc_var_id = next_id++;
    }

    result.words.reserve(word_count + 128);
    result.words.insert(result.words.end(), code, code + 5);

    uint32_t cur_func_id = 0;
    bool cur_func_is_vs_or_tes = false;
    bool cur_func_is_gs = false;

    const auto emit_jitter_store = [&]() {
        uint32_t pos_ptr_id = pos_var;
        if (pos_is_member) {
            pos_ptr_id = next_id++;
            result.words.push_back((5u << 16) | OpAccessChain);
            result.words.push_back(ptr_out_vec4);
            result.words.push_back(pos_ptr_id);
            result.words.push_back(pos_var);
            result.words.push_back(const_pos_member_id);
        }

        const uint32_t pos_id = next_id++;
        result.words.push_back((4u << 16) | OpLoad);
        result.words.push_back(vec4_type);
        result.words.push_back(pos_id);
        result.words.push_back(pos_ptr_id);

        const uint32_t j_ptr_id = next_id++;
        result.words.push_back((5u << 16) | OpAccessChain);
        result.words.push_back(ptr_pc_vec2);
        result.words.push_back(j_ptr_id);
        result.words.push_back(pc_var_id);
        result.words.push_back(const_pc_member_id);

        const uint32_t jitter_id = next_id++;
        result.words.push_back((4u << 16) | OpLoad);
        result.words.push_back(vec2_type);
        result.words.push_back(jitter_id);
        result.words.push_back(j_ptr_id);

        const uint32_t w_id = next_id++;
        result.words.push_back((5u << 16) | OpCompositeExtract);
        result.words.push_back(float32_type);
        result.words.push_back(w_id);
        result.words.push_back(pos_id);
        result.words.push_back(3u);

        const uint32_t j_scaled_id = next_id++;
        result.words.push_back((5u << 16) | OpVectorTimesScalar);
        result.words.push_back(vec2_type);
        result.words.push_back(j_scaled_id);
        result.words.push_back(jitter_id);
        result.words.push_back(w_id);

        const uint32_t pos_xy_id = next_id++;
        result.words.push_back((7u << 16) | OpVectorShuffle);
        result.words.push_back(vec2_type);
        result.words.push_back(pos_xy_id);
        result.words.push_back(pos_id);
        result.words.push_back(pos_id);
        result.words.push_back(0u);
        result.words.push_back(1u);

        const uint32_t new_xy_id = next_id++;
        result.words.push_back((5u << 16) | OpFAdd);
        result.words.push_back(vec2_type);
        result.words.push_back(new_xy_id);
        result.words.push_back(pos_xy_id);
        result.words.push_back(j_scaled_id);

        const uint32_t new_pos_id = next_id++;
        result.words.push_back((9u << 16) | OpVectorShuffle);
        result.words.push_back(vec4_type);
        result.words.push_back(new_pos_id);
        result.words.push_back(new_xy_id);
        result.words.push_back(pos_id);
        result.words.push_back(0u);
        result.words.push_back(1u);
        result.words.push_back(4u);
        result.words.push_back(5u);

        result.words.push_back((3u << 16) | OpStore);
        result.words.push_back(pos_ptr_id);
        result.words.push_back(new_pos_id);

        result.modified = true;
    };

    for (size_t at = 5; at < word_count;) {
        if (at == last_anno_end) {
            if (need_new_pc_var) {
                result.words.push_back((3u << 16) | OpDecorate);
                result.words.push_back(pc_struct_id);
                result.words.push_back(DecorationBlock);
            }
            result.words.push_back((5u << 16) | OpMemberDecorate);
            result.words.push_back(pc_struct_id);
            result.words.push_back(pc_member_idx);
            result.words.push_back(DecorationOffset);
            result.words.push_back(push_offset);
        }
        if (at == first_function_at) {
            if (need_float32) {
                result.words.push_back((3u << 16) | OpTypeFloat);
                result.words.push_back(float32_type);
                result.words.push_back(32u);
            }
            if (need_vec2) {
                result.words.push_back((4u << 16) | OpTypeVector);
                result.words.push_back(vec2_type);
                result.words.push_back(float32_type);
                result.words.push_back(2u);
            }
            if (need_vec4) {
                result.words.push_back((4u << 16) | OpTypeVector);
                result.words.push_back(vec4_type);
                result.words.push_back(float32_type);
                result.words.push_back(4u);
            }
            if (need_uint32) {
                result.words.push_back((4u << 16) | OpTypeInt);
                result.words.push_back(uint32_type);
                result.words.push_back(32u);
                result.words.push_back(0u);
            }
            if (need_const_pos_member) {
                result.words.push_back((4u << 16) | OpConstant);
                result.words.push_back(uint32_type);
                result.words.push_back(const_pos_member_id);
                result.words.push_back(pos_member_idx);
            }
            if (need_const_pc_member) {
                result.words.push_back((4u << 16) | OpConstant);
                result.words.push_back(uint32_type);
                result.words.push_back(const_pc_member_id);
                result.words.push_back(pc_member_idx);
            }
            if (need_ptr_out_vec4) {
                result.words.push_back((4u << 16) | OpTypePointer);
                result.words.push_back(ptr_out_vec4);
                result.words.push_back(StorageClassOutput);
                result.words.push_back(vec4_type);
            }
            if (need_ptr_pc_vec2) {
                result.words.push_back((4u << 16) | OpTypePointer);
                result.words.push_back(ptr_pc_vec2);
                result.words.push_back(StorageClassPushConstant);
                result.words.push_back(vec2_type);
            }
            if (need_new_pc_var) {
                result.words.push_back((3u << 16) | OpTypeStruct);
                result.words.push_back(pc_struct_id);
                result.words.push_back(vec2_type);

                result.words.push_back((4u << 16) | OpTypePointer);
                result.words.push_back(ptr_pc_struct_id);
                result.words.push_back(StorageClassPushConstant);
                result.words.push_back(pc_struct_id);

                result.words.push_back((4u << 16) | OpVariable);
                result.words.push_back(ptr_pc_struct_id);
                result.words.push_back(pc_var_id);
                result.words.push_back(StorageClassPushConstant);
            }
        }

        const uint32_t head = code[at];
        const uint32_t length = head >> 16;
        const uint32_t opcode = head & 0xffffu;
        const uint32_t* w = &code[at];

        if (need_new_pc_var && spv_version >= 0x00010400u && opcode == OpEntryPoint &&
            length >= 4 && entry_models.count(w[2]) != 0) {
            const size_t ep_pos = result.words.size();
            result.words.insert(result.words.end(), w, w + length);
            result.words.push_back(pc_var_id);
            result.words[ep_pos] = ((length + 1u) << 16) | OpEntryPoint;
            at += length;
            continue;
        }

        if (!need_new_pc_var && opcode == OpTypeStruct && length >= 2 &&
            w[1] == existing_pc_struct) {
            const size_t st_pos = result.words.size();
            result.words.insert(result.words.end(), w, w + length);
            result.words.push_back(vec2_type);
            result.words[st_pos] = ((length + 1u) << 16) | OpTypeStruct;
            at += length;
            continue;
        }

        if (opcode == OpFunction && length >= 3) {
            cur_func_id = w[2];
            const auto em_it = entry_models.find(cur_func_id);
            cur_func_is_vs_or_tes =
                (em_it != entry_models.end() &&
                 (em_it->second == ExecutionModelVertex ||
                  em_it->second == ExecutionModelTessellationEvaluation));
            cur_func_is_gs =
                (em_it != entry_models.end() && em_it->second == ExecutionModelGeometry);
        } else if (opcode == OpFunctionEnd) {
            cur_func_id = 0;
            cur_func_is_vs_or_tes = false;
            cur_func_is_gs = false;
        } else if (cur_func_is_vs_or_tes && opcode == OpReturn) {
            emit_jitter_store();
        } else if (cur_func_is_gs && has_geometry &&
                   (opcode == OpEmitVertex || opcode == OpEmitStreamVertex)) {
            emit_jitter_store();
        }

        result.words.insert(result.words.end(), w, w + length);
        at += length;
    }

    if (!result.modified) {
        result.words.clear();
        return result;
    }
    result.words[3] = next_id;
    return result;
}

FragTransparentMaskRewriteResult RewriteFragTransparentMask(const uint32_t* code,
                                                            size_t size_bytes, uint64_t mask_bda,
                                                            uint64_t stride_bda) {
    FragTransparentMaskRewriteResult result;
    if (code == nullptr || size_bytes < 20 || (size_bytes % 4) != 0 || mask_bda == 0 ||
        stride_bda == 0) {
        return result;
    }
    if (code[0] != kSpirvMagic || code[3] == 0) {
        return result;
    }

    const size_t word_count = size_bytes / 4;
    const uint32_t spv_version = code[1];

    struct TypeInfo {
        uint32_t opcode = 0;
        uint32_t elem = 0;
        uint32_t count = 0;
        uint32_t width = 0;
        uint32_t storage = 0;
    };
    std::unordered_map<uint32_t, TypeInfo> types;
    std::unordered_map<uint32_t, uint32_t> uint_consts;
    std::unordered_map<uint64_t, uint32_t> ulong_consts;
    std::unordered_set<uint32_t> frag_entries;
    std::unordered_set<uint32_t> fragcoord_vars;

    bool has_cap_int64 = false;
    bool has_cap_psb = false;
    bool has_ext_psb = false;
    uint32_t float32_type = 0;
    uint32_t vec4_type = 0;
    uint32_t uint32_type = 0;
    uint32_t uint64_type = 0;
    uint32_t ptr_in_vec4 = 0;
    uint32_t ptr_psb_uint = 0;
    uint32_t fragcoord_var = 0;

    size_t last_cap_end = 5;
    size_t last_ext_end = 5;
    size_t last_anno_end = 5;
    size_t first_type_at = 0;
    size_t first_function_at = 0;
    size_t pending_line_at = 0;

    for (size_t at = 5; at < word_count;) {
        const uint32_t head = code[at];
        const uint32_t length = head >> 16;
        const uint32_t opcode = head & 0xffffu;
        if (length == 0 || at + length > word_count) {
            return result;
        }
        const uint32_t* w = &code[at];

        if (first_function_at == 0) {
            if (opcode == OpLine) {
                if (pending_line_at == 0) {
                    pending_line_at = at;
                }
            } else if (opcode == OpFunction) {
                first_function_at = pending_line_at != 0 ? pending_line_at : at;
            } else {
                pending_line_at = 0;
            }
        }

        if (opcode == OpCapability && length >= 2) {
            if (w[1] == CapabilityInt64) {
                has_cap_int64 = true;
            } else if (w[1] == CapabilityPhysicalStorageBufferAddresses) {
                has_cap_psb = true;
            }
            last_cap_end = at + length;
            last_ext_end = std::max(last_ext_end, last_cap_end);
        } else if (opcode == OpExtension && length >= 2) {
            if (std::strcmp(reinterpret_cast<const char*>(&w[1]),
                            "SPV_KHR_physical_storage_buffer") == 0) {
                has_ext_psb = true;
            }
            last_ext_end = at + length;
        } else if (opcode == OpEntryPoint && length >= 3 && w[1] == ExecutionModelFragment) {
            frag_entries.insert(w[2]);
        } else if (opcode == OpDecorate && length >= 4 && w[2] == DecorationBuiltIn &&
                   w[3] == BuiltInFragCoord) {
            fragcoord_vars.insert(w[1]);
            last_anno_end = at + length;
        } else if (opcode == OpDecorate || opcode == OpMemberDecorate ||
                   opcode == OpDecorateId || opcode == OpDecorateString ||
                   opcode == OpMemberDecorateString) {
            last_anno_end = at + length;
        } else if (opcode == OpTypeFloat && length >= 3) {
            if (first_type_at == 0) {
                first_type_at = at;
            }
            types[w[1]] = {OpTypeFloat, 0, 0, w[2], 0};
            if (w[2] == 32) {
                float32_type = w[1];
            }
        } else if (opcode == OpTypeInt && length >= 4) {
            if (first_type_at == 0) {
                first_type_at = at;
            }
            types[w[1]] = {OpTypeInt, 0, 0, w[2], 0};
            if (w[2] == 32 && w[3] == 0) {
                uint32_type = w[1];
            } else if (w[2] == 64 && w[3] == 0) {
                uint64_type = w[1];
            }
        } else if (opcode == OpTypeVector && length >= 4) {
            if (first_type_at == 0) {
                first_type_at = at;
            }
            types[w[1]] = {OpTypeVector, w[2], w[3], 0, 0};
            if (w[2] == float32_type && w[3] == 4) {
                vec4_type = w[1];
            }
        } else if (opcode == OpTypePointer && length >= 4) {
            if (first_type_at == 0) {
                first_type_at = at;
            }
            types[w[1]] = {OpTypePointer, w[3], 0, 0, w[2]};
            if (w[2] == StorageClassInput && w[3] == vec4_type) {
                ptr_in_vec4 = w[1];
            } else if (w[2] == StorageClassPhysicalStorageBuffer && w[3] == uint32_type) {
                ptr_psb_uint = w[1];
            }
        } else if (opcode == OpTypeVoid || opcode == OpTypeBool || opcode == OpTypeStruct ||
                   opcode == OpTypeFunction) {
            if (first_type_at == 0) {
                first_type_at = at;
            }
        } else if (opcode == OpConstant && length >= 4) {
            if (w[1] == uint32_type) {
                uint_consts[w[3]] = w[2];
            } else if (w[1] == uint64_type && length >= 5) {
                const uint64_t val =
                    static_cast<uint64_t>(w[3]) | (static_cast<uint64_t>(w[4]) << 32);
                ulong_consts[val] = w[2];
            }
        } else if (opcode == OpVariable && length >= 4 && w[3] == StorageClassInput &&
                   fragcoord_vars.count(w[2]) != 0) {
            fragcoord_var = w[2];
        }
        at += length;
    }

    if (frag_entries.empty() || first_function_at == 0) {
        return result;
    }

    uint32_t next_id = code[3];
    auto alloc_id = [&]() -> uint32_t { return next_id++; };

    std::vector<uint32_t> extra_caps;
    if (!has_cap_int64) {
        extra_caps.push_back((2u << 16) | OpCapability);
        extra_caps.push_back(CapabilityInt64);
    }
    if (!has_cap_psb) {
        extra_caps.push_back((2u << 16) | OpCapability);
        extra_caps.push_back(CapabilityPhysicalStorageBufferAddresses);
    }
    std::vector<uint32_t> extra_exts;
    if (!has_ext_psb && spv_version < 0x00010500u) {
        // "SPV_KHR_physical_storage_buffer\0" = 32 bytes = 8 words
        static constexpr const char kExt[] = "SPV_KHR_physical_storage_buffer";
        const uint32_t str_words = (sizeof(kExt) + 3) / 4;
        extra_exts.push_back(((1u + str_words) << 16) | OpExtension);
        for (uint32_t i = 0; i < str_words; ++i) {
            uint32_t word = 0;
            for (uint32_t b = 0; b < 4; ++b) {
                const size_t idx = i * 4 + b;
                if (idx < sizeof(kExt)) {
                    word |= static_cast<uint32_t>(static_cast<unsigned char>(kExt[idx]))
                            << (b * 8);
                }
            }
            extra_exts.push_back(word);
        }
    }

    std::vector<uint32_t> extra_types;
    auto ensure_uint32 = [&]() -> uint32_t {
        if (uint32_type == 0) {
            uint32_type = alloc_id();
            extra_types.push_back((4u << 16) | OpTypeInt);
            extra_types.push_back(uint32_type);
            extra_types.push_back(32);
            extra_types.push_back(0);
        }
        return uint32_type;
    };
    auto ensure_uint64 = [&]() -> uint32_t {
        if (uint64_type == 0) {
            uint64_type = alloc_id();
            extra_types.push_back((4u << 16) | OpTypeInt);
            extra_types.push_back(uint64_type);
            extra_types.push_back(64);
            extra_types.push_back(0);
        }
        return uint64_type;
    };
    auto ensure_float32 = [&]() -> uint32_t {
        if (float32_type == 0) {
            float32_type = alloc_id();
            extra_types.push_back((3u << 16) | OpTypeFloat);
            extra_types.push_back(float32_type);
            extra_types.push_back(32);
        }
        return float32_type;
    };
    auto ensure_vec4 = [&]() -> uint32_t {
        if (vec4_type == 0) {
            const uint32_t f32 = ensure_float32();
            vec4_type = alloc_id();
            extra_types.push_back((4u << 16) | OpTypeVector);
            extra_types.push_back(vec4_type);
            extra_types.push_back(f32);
            extra_types.push_back(4);
        }
        return vec4_type;
    };
    auto ensure_uint_const = [&](uint32_t val) -> uint32_t {
        const auto it = uint_consts.find(val);
        if (it != uint_consts.end()) {
            return it->second;
        }
        const uint32_t u32 = ensure_uint32();
        const uint32_t id = alloc_id();
        extra_types.push_back((4u << 16) | OpConstant);
        extra_types.push_back(u32);
        extra_types.push_back(id);
        extra_types.push_back(val);
        uint_consts[val] = id;
        return id;
    };
    auto ensure_ulong_const = [&](uint64_t val) -> uint32_t {
        const auto it = ulong_consts.find(val);
        if (it != ulong_consts.end()) {
            return it->second;
        }
        const uint32_t u64 = ensure_uint64();
        const uint32_t id = alloc_id();
        extra_types.push_back((5u << 16) | OpConstant);
        extra_types.push_back(u64);
        extra_types.push_back(id);
        extra_types.push_back(static_cast<uint32_t>(val & 0xffffffffu));
        extra_types.push_back(static_cast<uint32_t>(val >> 32));
        ulong_consts[val] = id;
        return id;
    };

    const uint32_t u32_t = ensure_uint32();
    const uint32_t u64_t = ensure_uint64();
    const uint32_t f32_t = ensure_float32();
    const uint32_t v4_t = ensure_vec4();
    if (ptr_in_vec4 == 0) {
        ptr_in_vec4 = alloc_id();
        extra_types.push_back((4u << 16) | OpTypePointer);
        extra_types.push_back(ptr_in_vec4);
        extra_types.push_back(StorageClassInput);
        extra_types.push_back(v4_t);
    }
    if (ptr_psb_uint == 0) {
        ptr_psb_uint = alloc_id();
        extra_types.push_back((4u << 16) | OpTypePointer);
        extra_types.push_back(ptr_psb_uint);
        extra_types.push_back(StorageClassPhysicalStorageBuffer);
        extra_types.push_back(u32_t);
    }

    const uint32_t c_1 = ensure_uint_const(1u);
    const uint32_t c_5 = ensure_uint_const(5u);
    const uint32_t c_31 = ensure_uint_const(31u);
    const uint32_t c_scope_dev = ensure_uint_const(ScopeDevice);
    const uint32_t c_sem_none = ensure_uint_const(0u);
    const uint32_t c_shift_2_u64 = ensure_ulong_const(2ull);
    const uint32_t c_mask_bda = ensure_ulong_const(mask_bda);
    const uint32_t c_stride_bda = ensure_ulong_const(stride_bda);

    std::vector<uint32_t> extra_annos;
    const bool need_new_fc = (fragcoord_var == 0);
    if (need_new_fc) {
        fragcoord_var = alloc_id();
        extra_annos.push_back((4u << 16) | OpDecorate);
        extra_annos.push_back(fragcoord_var);
        extra_annos.push_back(DecorationBuiltIn);
        extra_annos.push_back(BuiltInFragCoord);

        extra_types.push_back((4u << 16) | OpVariable);
        extra_types.push_back(ptr_in_vec4);
        extra_types.push_back(fragcoord_var);
        extra_types.push_back(StorageClassInput);
    }

    result.words.reserve(word_count + 128);
    result.words.insert(result.words.end(), code, code + 5);

    const size_t anno_insert_at = last_anno_end > 5 ? last_anno_end : first_type_at;
    uint32_t cur_func_id = 0;
    bool cur_func_is_frag = false;

    auto emit_mask_atomic = [&]() {
        const uint32_t fc = alloc_id();
        const uint32_t fx = alloc_id();
        const uint32_t fy = alloc_id();
        const uint32_t x = alloc_id();
        const uint32_t y = alloc_id();
        const uint32_t stride_ptr = alloc_id();
        const uint32_t stride = alloc_id();
        const uint32_t y_stride = alloc_id();
        const uint32_t bit_idx = alloc_id();
        const uint32_t word_idx = alloc_id();
        const uint32_t bit_mod = alloc_id();
        const uint32_t bit_val = alloc_id();
        const uint32_t word_u64 = alloc_id();
        const uint32_t byte_off = alloc_id();
        const uint32_t addr = alloc_id();
        const uint32_t ptr = alloc_id();
        const uint32_t dummy = alloc_id();

        auto push = [&](std::initializer_list<uint32_t> inst) {
            result.words.insert(result.words.end(), inst.begin(), inst.end());
        };
        push({(4u << 16) | OpLoad, v4_t, fc, fragcoord_var});
        push({(5u << 16) | OpCompositeExtract, f32_t, fx, fc, 0});
        push({(5u << 16) | OpCompositeExtract, f32_t, fy, fc, 1});
        push({(4u << 16) | OpConvertFToU, u32_t, x, fx});
        push({(4u << 16) | OpConvertFToU, u32_t, y, fy});
        push({(4u << 16) | OpConvertUToPtr, ptr_psb_uint, stride_ptr, c_stride_bda});
        push({(6u << 16) | OpLoad, u32_t, stride, stride_ptr, MemoryAccessAligned, 4});
        push({(5u << 16) | OpIMul, u32_t, y_stride, y, stride});
        push({(5u << 16) | OpIAdd, u32_t, bit_idx, y_stride, x});
        push({(5u << 16) | OpShiftRightLogical, u32_t, word_idx, bit_idx, c_5});
        push({(5u << 16) | OpBitwiseAnd, u32_t, bit_mod, bit_idx, c_31});
        push({(5u << 16) | OpShiftLeftLogical, u32_t, bit_val, c_1, bit_mod});
        push({(4u << 16) | OpUConvert, u64_t, word_u64, word_idx});
        push({(5u << 16) | OpShiftLeftLogical, u64_t, byte_off, word_u64, c_shift_2_u64});
        push({(5u << 16) | OpIAdd, u64_t, addr, c_mask_bda, byte_off});
        push({(4u << 16) | OpConvertUToPtr, ptr_psb_uint, ptr, addr});
        push({(7u << 16) | OpAtomicOr, u32_t, dummy, ptr, c_scope_dev, c_sem_none, bit_val});
        result.modified = true;
    };

    bool inserted_caps = false;
    bool inserted_exts = false;
    bool inserted_annos = false;
    bool inserted_types = false;

    for (size_t at = 5; at < word_count;) {
        if (!inserted_caps && at >= last_cap_end) {
            result.words.insert(result.words.end(), extra_caps.begin(), extra_caps.end());
            inserted_caps = true;
        }
        if (!inserted_exts && at >= last_ext_end) {
            result.words.insert(result.words.end(), extra_exts.begin(), extra_exts.end());
            inserted_exts = true;
        }
        if (!inserted_annos && at >= anno_insert_at) {
            result.words.insert(result.words.end(), extra_annos.begin(), extra_annos.end());
            inserted_annos = true;
        }
        if (!inserted_types && at >= first_function_at) {
            result.words.insert(result.words.end(), extra_types.begin(), extra_types.end());
            inserted_types = true;
        }

        const uint32_t head = code[at];
        const uint32_t length = head >> 16;
        const uint32_t opcode = head & 0xffffu;
        const uint32_t* w = &code[at];

        if (opcode == OpMemoryModel && length >= 3) {
            result.words.push_back(head);
            result.words.push_back(AddressingModelPhysicalStorageBuffer64);
            result.words.push_back(w[2]);
            at += length;
            continue;
        }
        if (need_new_fc && spv_version >= 0x00010400u && opcode == OpEntryPoint &&
            length >= 4 && frag_entries.count(w[2]) != 0) {
            const size_t ep_pos = result.words.size();
            result.words.insert(result.words.end(), w, w + length);
            result.words.push_back(fragcoord_var);
            result.words[ep_pos] = ((length + 1u) << 16) | OpEntryPoint;
            at += length;
            continue;
        }

        if (opcode == OpFunction && length >= 3) {
            cur_func_id = w[2];
            cur_func_is_frag = frag_entries.count(cur_func_id) != 0;
        } else if (opcode == OpFunctionEnd) {
            cur_func_id = 0;
            cur_func_is_frag = false;
        } else if (cur_func_is_frag && opcode == OpReturn) {
            emit_mask_atomic();
        }

        result.words.insert(result.words.end(), w, w + length);
        at += length;
    }

    if (!result.modified) {
        result.words.clear();
        return result;
    }
    result.words[3] = next_id;
    return result;
}

} // namespace BineShaderMods::DrsSpirv
