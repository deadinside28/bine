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
    OpExtInst = 12,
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
    OpTranspose = 84,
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
    OpFSub = 131,
    OpIMul = 132,
    OpFMul = 133,
    OpFDiv = 136,
    OpVectorTimesScalar = 142,
    OpMatrixTimesVector = 145,
    OpLogicalOr = 166,
    OpLogicalAnd = 167,
    OpSelect = 169,
    OpIEqual = 170,
    OpUGreaterThan = 172,
    OpULessThan = 176,
    OpFOrdLessThan = 184,
    OpFOrdGreaterThan = 186,
    OpShiftRightLogical = 194,
    OpShiftLeftLogical = 196,
    OpBitwiseOr = 197,
    OpBitwiseXor = 198,
    OpBitwiseAnd = 199,
    OpEmitVertex = 218,
    OpEndPrimitive = 219,
    OpEmitStreamVertex = 220,
    OpEndStreamPrimitive = 221,
    OpControlBarrier = 224,
    OpMemoryBarrier = 225,
    OpAtomicStore = 228,
    OpAtomicUMax = 239,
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
    DecorationLocation = 30,
    DecorationBinding = 33,
    DecorationDescriptorSet = 34,
    DecorationOffset = 35,
    BuiltInPosition = 0,
    BuiltInFragCoord = 15,
    BuiltInFragDepth = 22,
    ExecutionModeEarlyFragmentTests = 9,
    GlslExtFAbs = 4,
    GlslExtDeterminant = 33,
    GlslExtMatrixInverse = 34,
    GlslExtPackHalf2x16 = 58,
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

bool IsSampleImplicitOpcode(uint32_t opcode) {
    return opcode == OpImageSampleImplicitLod || opcode == OpImageSampleProjImplicitLod;
}

void EmitBiasedSampleInstruction(std::vector<uint32_t>& out, const uint32_t* w, uint32_t length,
                                 uint32_t coord_id, uint32_t float32_type, uint32_t bias_id,
                                 uint32_t* next_id) {
    constexpr uint32_t kImageOperandBiasMask = 0x0001u;
    const uint32_t opcode = w[0] & 0xffffu;
    if (length == 5) {
        out.push_back((7u << 16) | opcode);
        out.push_back(w[1]);
        out.push_back(w[2]);
        out.push_back(w[3]);
        out.push_back(coord_id);
        out.push_back(kImageOperandBiasMask);
        out.push_back(bias_id);
        return;
    }
    const uint32_t operands_mask = w[5];
    if ((operands_mask & kImageOperandBiasMask) != 0 && length >= 7) {
        const uint32_t combined_id = (*next_id)++;
        out.push_back((5u << 16) | OpFAdd);
        out.push_back(float32_type);
        out.push_back(combined_id);
        out.push_back(w[6]);
        out.push_back(bias_id);

        const size_t pos = out.size();
        out.insert(out.end(), w, w + length);
        out[pos + 4] = coord_id;
        out[pos + 6] = combined_id;
        return;
    }
    out.push_back(((length + 1u) << 16) | opcode);
    out.push_back(w[1]);
    out.push_back(w[2]);
    out.push_back(w[3]);
    out.push_back(coord_id);
    out.push_back(operands_mask | kImageOperandBiasMask);
    out.push_back(bias_id);
    for (uint32_t i = 6; i < length; ++i) {
        out.push_back(w[i]);
    }
}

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
                                   bool use_hash64, uint64_t mip_bias_bda,
                                   const std::vector<uint64_t>* surface_uv_bindings) {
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
    bool has_frag = false;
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
                    if (w[1] == ExecutionModelFragment) {
                        has_frag = true;
                    }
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

    std::unordered_set<uint64_t> surface_uv_set;
    if (surface_uv_bindings != nullptr) {
        surface_uv_set.insert(surface_uv_bindings->begin(), surface_uv_bindings->end());
    }

    const auto resolve_operand_binding_key = [&](uint32_t id, uint64_t* out_bkey) -> bool {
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
                const auto bit = descriptor_bindings.find(id);
                if (bit == descriptor_bindings.end()) {
                    return false;
                }
                *out_bkey =
                    (static_cast<uint64_t>(bit->second.first) << 32) | bit->second.second;
                return true;
            }
            id = next;
        }
        return false;
    };

    const auto is_biasable_image_operand = [&](uint32_t operand_id) -> bool {
        if (surface_uv_bindings != nullptr) {
            uint64_t bkey = 0;
            if (!resolve_operand_binding_key(operand_id, &bkey) ||
                surface_uv_set.count(bkey) == 0) {
                return false;
            }
        }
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
        if (img.depth == 1 || img.ms || img.dim == 5 || img.dim == 6 || img.dim == 7) {
            return false;
        }
        const auto elem_it = types.find(img.elem);
        return elem_it != types.end() && elem_it->second.kind == TypeDesc::kFloat;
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
    std::unordered_set<uint32_t> funcs_with_biasable_sample;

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
            if (mip_bias_bda != 0 && has_frag && IsSampleImplicitOpcode(opcode) && length >= 5 &&
                is_biasable_image_operand(w[3])) {
                funcs_with_biasable_sample.insert(cur_func_id);
            }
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
    const bool apply_mip_bias =
        (mip_bias_bda != 0 && has_frag && !has_other_stage && !funcs_with_biasable_sample.empty());
    uint32_t const_u64_mip_bias_bda = 0;
    uint32_t const_f32_0 = 0;
    uint32_t const_f32_thresh = 0;
    uint32_t ptr_psb_f32 = 0;
    if (apply_mip_bias) {
        const_u64_mip_bias_bda = next_id++;
        const_f32_0 = next_id++;
        const_f32_thresh = next_id++;
        ptr_psb_f32 = next_id++;
    }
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

    if (apply_mip_bias) {
        result.words.push_back((5u << 16) | OpConstant);
        result.words.push_back(uint64_type);
        result.words.push_back(const_u64_mip_bias_bda);
        result.words.push_back(static_cast<uint32_t>(mip_bias_bda & 0xffffffffu));
        result.words.push_back(static_cast<uint32_t>(mip_bias_bda >> 32));

        result.words.push_back((4u << 16) | OpConstant);
        result.words.push_back(float32_type);
        result.words.push_back(const_f32_0);
        result.words.push_back(FloatBits(0.0f));

        result.words.push_back((4u << 16) | OpConstant);
        result.words.push_back(float32_type);
        result.words.push_back(const_f32_thresh);
        result.words.push_back(FloatBits(0.9999f));

        result.words.push_back((4u << 16) | OpTypePointer);
        result.words.push_back(ptr_psb_f32);
        result.words.push_back(StorageClassPhysicalStorageBuffer);
        result.words.push_back(float32_type);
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
    uint32_t func_mip_bias_id = 0;
    std::unordered_map<uint32_t, uint32_t> binding_scale_vec2_id;
    std::unordered_map<uint32_t, uint32_t> binding_mip_bias_id;

    const auto emit_func_lookups = [&](uint32_t func_id) {
        binding_scale_vec2_id.clear();
        binding_mip_bias_id.clear();
        func_mip_bias_id = 0;
        if (apply_mip_bias && funcs_with_biasable_sample.count(func_id) != 0) {
            const uint32_t bias_ptr_id = next_id++;
            result.words.push_back((4u << 16) | OpConvertUToPtr);
            result.words.push_back(ptr_psb_f32);
            result.words.push_back(bias_ptr_id);
            result.words.push_back(const_u64_mip_bias_bda);

            func_mip_bias_id = next_id++;
            result.words.push_back((6u << 16) | OpLoad);
            result.words.push_back(float32_type);
            result.words.push_back(func_mip_bias_id);
            result.words.push_back(bias_ptr_id);
            result.words.push_back(MemoryAccessAligned);
            result.words.push_back(4u);
        }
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
            if (func_mip_bias_id != 0) {
                const uint32_t sx_ext = next_id++;
                result.words.push_back((5u << 16) | OpCompositeExtract);
                result.words.push_back(float32_type);
                result.words.push_back(sx_ext);
                result.words.push_back(scale_res);
                result.words.push_back(0u);

                const uint32_t sy_ext = next_id++;
                result.words.push_back((5u << 16) | OpCompositeExtract);
                result.words.push_back(float32_type);
                result.words.push_back(sy_ext);
                result.words.push_back(scale_res);
                result.words.push_back(1u);

                const uint32_t sx_lt = next_id++;
                result.words.push_back((5u << 16) | OpFOrdLessThan);
                result.words.push_back(bool_type);
                result.words.push_back(sx_lt);
                result.words.push_back(sx_ext);
                result.words.push_back(const_f32_thresh);

                const uint32_t sy_lt = next_id++;
                result.words.push_back((5u << 16) | OpFOrdLessThan);
                result.words.push_back(bool_type);
                result.words.push_back(sy_lt);
                result.words.push_back(sy_ext);
                result.words.push_back(const_f32_thresh);

                const uint32_t is_drs = next_id++;
                result.words.push_back((5u << 16) | OpLogicalOr);
                result.words.push_back(bool_type);
                result.words.push_back(is_drs);
                result.words.push_back(sx_lt);
                result.words.push_back(sy_lt);

                const uint32_t b_bias = next_id++;
                result.words.push_back((6u << 16) | OpSelect);
                result.words.push_back(float32_type);
                result.words.push_back(b_bias);
                result.words.push_back(is_drs);
                result.words.push_back(const_f32_0);
                result.words.push_back(func_mip_bias_id);
                binding_mip_bias_id[bidx] = b_bias;
            }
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
            func_mip_bias_id = 0;
            binding_scale_vec2_id.clear();
            binding_mip_bias_id.clear();
        } else if (opcode == OpFunctionEnd) {
            cur_func_id = 0;
            cur_orig_entry_label = 0;
            cur_exit_label = 0;
            func_mip_bias_id = 0;
            binding_scale_vec2_id.clear();
            binding_mip_bias_id.clear();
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

                    if (func_mip_bias_id != 0 && IsSampleImplicitOpcode(opcode) &&
                        is_biasable_image_operand(w[3])) {
                        const auto mit = binding_mip_bias_id.find(bit->second);
                        const uint32_t bias_id = mit != binding_mip_bias_id.end()
                                                     ? mit->second
                                                     : func_mip_bias_id;
                        EmitBiasedSampleInstruction(result.words, w, length, scaled_coord_id,
                                                    float32_type, bias_id, &next_id);
                    } else {
                        const size_t sample_pos = result.words.size();
                        result.words.insert(result.words.end(), w, w + length);
                        result.words[sample_pos + 4] = scaled_coord_id;
                    }
                    ++result.patched_samples;
                    result.modified = true;
                    at += length;
                    continue;
                }
            }
        } else if (func_mip_bias_id != 0 && IsSampleImplicitOpcode(opcode) && length >= 5 &&
                   is_biasable_image_operand(w[3])) {
            EmitBiasedSampleInstruction(result.words, w, length, w[4], float32_type,
                                        func_mip_bias_id, &next_id);
            ++result.patched_samples;
            result.modified = true;
            at += length;
            continue;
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

namespace {

constexpr uint32_t kBlendMaskBitMode = 0xFFFFFFFFu;

/// Shared implementation: `value_mode == kBlendMaskBitMode` sets one bit per pixel (the
/// transparency/composition coverage mask); otherwise it stores a byte-per-pixel contribution
/// (the reactive mask) with `OpAtomicUMax` before the fragment's `OpReturn`.
FragTransparentMaskRewriteResult RewriteFragBlendMask(const uint32_t* code, size_t size_bytes,
                                                      uint64_t mask_bda, uint64_t stride_bda,
                                                      uint32_t value_mode, uint32_t max_pixels,
                                                      float weight) {
    FragTransparentMaskRewriteResult result;
    if (code == nullptr || size_bytes < 20 || (size_bytes % 4) != 0 || mask_bda == 0 ||
        stride_bda == 0) {
        return result;
    }
    const bool bit_mode = value_mode == kBlendMaskBitMode;
    const bool constant_value = value_mode == static_cast<uint32_t>(ReactiveValueMode::kConstant);
    if (!bit_mode && max_pixels == 0) {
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
    std::unordered_set<uint32_t> location0_vars;
    std::unordered_map<uint32_t, uint32_t> f32_const_bits;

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
    uint32_t bool_type = 0;
    uint32_t color_out_var = 0;
    uint32_t color_out_var_type = 0;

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
        } else if (opcode == OpDecorate && length >= 4 && w[2] == DecorationLocation &&
                   w[3] == 0) {
            location0_vars.insert(w[1]);
            last_anno_end = at + length;
        } else if (opcode == OpDecorate || opcode == OpMemberDecorate ||
                   opcode == OpDecorateId || opcode == OpDecorateString ||
                   opcode == OpMemberDecorateString) {
            last_anno_end = at + length;
        } else if (opcode == OpTypeBool && length >= 2) {
            if (first_type_at == 0) {
                first_type_at = at;
            }
            bool_type = w[1];
            types[w[1]] = {OpTypeBool, 0, 0, 0, 0};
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
        } else if (opcode == OpVariable && first_function_at == 0 && length >= 4 &&
                   w[3] == StorageClassOutput && location0_vars.count(w[2]) != 0 &&
                   color_out_var == 0) {
            color_out_var = w[2];
            color_out_var_type = w[1];
        }
        at += length;
    }

    if (frag_entries.empty() || first_function_at == 0) {
        return result;
    }
    if (!bit_mode && !constant_value) {
        // The value is taken from the fragment's colour output; without a plain `vec4`
        // Location 0 output there is nothing to quantise, so leave the module untouched.
        if (color_out_var == 0 || vec4_type == 0) {
            return result;
        }
        const auto out_type = types.find(color_out_var_type);
        if (out_type == types.end() || out_type->second.opcode != OpTypePointer ||
            out_type->second.storage != StorageClassOutput ||
            out_type->second.elem != vec4_type) {
            return result;
        }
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
    auto ensure_bool = [&]() -> uint32_t {
        if (bool_type == 0) {
            bool_type = alloc_id();
            extra_types.push_back((2u << 16) | OpTypeBool);
            extra_types.push_back(bool_type);
        }
        return bool_type;
    };
    auto alloc_bool_id = [&]() -> uint32_t { return ensure_bool(); };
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
    auto ensure_f32_const = [&](float val) -> uint32_t {
        uint32_t bits = 0;
        std::memcpy(&bits, &val, sizeof(bits));
        const auto it = f32_const_bits.find(bits);
        if (it != f32_const_bits.end()) {
            return it->second;
        }
        const uint32_t f32 = ensure_float32();
        const uint32_t id = alloc_id();
        extra_types.push_back((4u << 16) | OpConstant);
        extra_types.push_back(f32);
        extra_types.push_back(id);
        extra_types.push_back(bits);
        f32_const_bits[bits] = id;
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
    const uint32_t c_0 = ensure_uint_const(0u);
    const uint32_t c_5 = ensure_uint_const(5u);
    const uint32_t c_31 = ensure_uint_const(31u);
    const uint32_t c_scope_dev = ensure_uint_const(ScopeDevice);
    const uint32_t c_sem_none = ensure_uint_const(0u);
    const uint32_t c_shift_2_u64 = ensure_ulong_const(2ull);
    const uint32_t c_mask_bda = ensure_ulong_const(mask_bda);
    const uint32_t c_off_bda = ensure_ulong_const(stride_bda >= 4u ? stride_bda - 4u : stride_bda);
    const uint32_t c_stride_bda = ensure_ulong_const(stride_bda);
    const uint32_t c_height_bda = ensure_ulong_const(stride_bda + 4u);
    const uint32_t c_max_px = ensure_uint_const(max_pixels);
    const uint32_t c_hmask = ensure_uint_const(0x7FFFu);
    const uint32_t c_slot_mask = ensure_uint_const(0x3F0u);
    const uint32_t c_0f = ensure_f32_const(0.0f);
    const uint32_t c_1f = ensure_f32_const(1.0f);
    const uint32_t c_constant_quant = constant_value
        ? ensure_uint_const(static_cast<uint32_t>(255.0f * weight))
        : 0;
    const uint32_t c_255f = ensure_f32_const(255.0f * weight);
    const uint32_t c_lr = ensure_f32_const(0.2126f);
    const uint32_t c_lg = ensure_f32_const(0.7152f);
    const uint32_t c_lb = ensure_f32_const(0.0722f);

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
    // Types must exist before the single `first_function_at` insertion point; the value path
    // allocates its bool operands lazily inside the emitted block.
    ensure_bool();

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
        const uint32_t off_ptr = alloc_id();
        const uint32_t off_raw = alloc_id();
        const uint32_t off_masked = alloc_id();
        const uint32_t off_u64 = alloc_id();
        const uint32_t eff_stride_bda = alloc_id();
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
        push({(4u << 16) | OpConvertUToPtr, ptr_psb_uint, off_ptr, c_off_bda});
        push({(6u << 16) | OpLoad, u32_t, off_raw, off_ptr, MemoryAccessAligned, 4});
        push({(5u << 16) | OpBitwiseAnd, u32_t, off_masked, off_raw, c_slot_mask});
        push({(4u << 16) | OpUConvert, u64_t, off_u64, off_masked});
        push({(5u << 16) | OpIAdd, u64_t, eff_stride_bda, c_stride_bda, off_u64});
        push({(4u << 16) | OpConvertUToPtr, ptr_psb_uint, stride_ptr, eff_stride_bda});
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

    auto emit_value_atomic = [&]() {
        auto push = [&](std::initializer_list<uint32_t> inst) {
            result.words.insert(result.words.end(), inst.begin(), inst.end());
        };
        uint32_t quant = c_constant_quant;
        if (!constant_value) {
            const uint32_t out_v = alloc_id();
            const uint32_t alpha = alloc_id();
            push({(4u << 16) | OpLoad, v4_t, out_v, color_out_var});
            push({(5u << 16) | OpCompositeExtract, f32_t, alpha, out_v, 3});
            uint32_t value = alpha;
            if (value_mode != static_cast<uint32_t>(ReactiveValueMode::kAlpha)) {
                const uint32_t r = alloc_id();
                const uint32_t g = alloc_id();
                const uint32_t b = alloc_id();
                const uint32_t lr = alloc_id();
                const uint32_t lg = alloc_id();
                const uint32_t lb = alloc_id();
                const uint32_t lrg = alloc_id();
                const uint32_t luma = alloc_id();
                push({(5u << 16) | OpCompositeExtract, f32_t, r, out_v, 0});
                push({(5u << 16) | OpCompositeExtract, f32_t, g, out_v, 1});
                push({(5u << 16) | OpCompositeExtract, f32_t, b, out_v, 2});
                push({(5u << 16) | OpFMul, f32_t, lr, r, c_lr});
                push({(5u << 16) | OpFMul, f32_t, lg, g, c_lg});
                push({(5u << 16) | OpFMul, f32_t, lb, b, c_lb});
                push({(5u << 16) | OpFAdd, f32_t, lrg, lr, lg});
                push({(5u << 16) | OpFAdd, f32_t, luma, lrg, lb});
                if (value_mode == static_cast<uint32_t>(ReactiveValueMode::kLuminance)) {
                    value = luma;
                } else if (value_mode ==
                           static_cast<uint32_t>(ReactiveValueMode::kAlphaLuminance)) {
                    const uint32_t scaled_luma = alloc_id();
                    push({(5u << 16) | OpFMul, f32_t, scaled_luma, luma, alpha});
                    value = scaled_luma;
                } else {
                    const uint32_t alpha_gt_luma = alloc_id();
                    const uint32_t max_value = alloc_id();
                    push({(5u << 16) | OpFOrdGreaterThan, alloc_bool_id(), alpha_gt_luma, alpha,
                          luma});
                    push({(6u << 16) | OpSelect, f32_t, max_value, alpha_gt_luma, alpha, luma});
                    value = max_value;
                }
            }
            // HDR additive draws can exceed 1.0; R8_UNORM keeps the low byte of the word, so an
            // unclamped 256 would wrap to 0 and mark the brightest particles non-reactive.
            const uint32_t neg = alloc_id();
            const uint32_t clamped_lo = alloc_id();
            const uint32_t hi = alloc_id();
            const uint32_t clamped = alloc_id();
            const uint32_t scaled = alloc_id();
            quant = alloc_id();
            push({(5u << 16) | OpFOrdGreaterThan, alloc_bool_id(), neg, c_0f, value});
            push({(6u << 16) | OpSelect, f32_t, clamped_lo, neg, c_0f, value});
            push({(5u << 16) | OpFOrdGreaterThan, alloc_bool_id(), hi, clamped_lo, c_1f});
            push({(6u << 16) | OpSelect, f32_t, clamped, hi, c_1f, clamped_lo});
            push({(5u << 16) | OpFMul, f32_t, scaled, clamped, c_255f});
            push({(4u << 16) | OpConvertFToU, u32_t, quant, scaled});
        }

        const uint32_t fc = alloc_id();
        const uint32_t fx = alloc_id();
        const uint32_t fy = alloc_id();
        const uint32_t x = alloc_id();
        const uint32_t y = alloc_id();
        const uint32_t off_ptr = alloc_id();
        const uint32_t off_raw = alloc_id();
        const uint32_t off_masked = alloc_id();
        const uint32_t off_u64 = alloc_id();
        const uint32_t eff_stride_bda = alloc_id();
        const uint32_t eff_height_bda = alloc_id();
        const uint32_t stride_ptr = alloc_id();
        const uint32_t stride = alloc_id();
        const uint32_t height_ptr = alloc_id();
        const uint32_t height_word = alloc_id();
        const uint32_t height = alloc_id();
        const uint32_t idx_row = alloc_id();
        const uint32_t idx = alloc_id();
        const uint32_t ok_s = alloc_id();
        const uint32_t ok_x = alloc_id();
        const uint32_t ok_y = alloc_id();
        const uint32_t ok_idx = alloc_id();
        const uint32_t ok_xy = alloc_id();
        const uint32_t ok_0 = alloc_id();
        const uint32_t in_bounds = alloc_id();
        push({(4u << 16) | OpLoad, v4_t, fc, fragcoord_var});
        push({(5u << 16) | OpCompositeExtract, f32_t, fx, fc, 0});
        push({(5u << 16) | OpCompositeExtract, f32_t, fy, fc, 1});
        push({(4u << 16) | OpConvertFToU, u32_t, x, fx});
        push({(4u << 16) | OpConvertFToU, u32_t, y, fy});
        push({(4u << 16) | OpConvertUToPtr, ptr_psb_uint, off_ptr, c_off_bda});
        push({(6u << 16) | OpLoad, u32_t, off_raw, off_ptr, MemoryAccessAligned, 4});
        push({(5u << 16) | OpBitwiseAnd, u32_t, off_masked, off_raw, c_slot_mask});
        push({(4u << 16) | OpUConvert, u64_t, off_u64, off_masked});
        push({(5u << 16) | OpIAdd, u64_t, eff_stride_bda, c_stride_bda, off_u64});
        push({(5u << 16) | OpIAdd, u64_t, eff_height_bda, c_height_bda, off_u64});
        push({(4u << 16) | OpConvertUToPtr, ptr_psb_uint, stride_ptr, eff_stride_bda});
        push({(6u << 16) | OpLoad, u32_t, stride, stride_ptr, MemoryAccessAligned, 4});
        push({(4u << 16) | OpConvertUToPtr, ptr_psb_uint, height_ptr, eff_height_bda});
        push({(6u << 16) | OpLoad, u32_t, height_word, height_ptr, MemoryAccessAligned, 4});
        push({(5u << 16) | OpBitwiseAnd, u32_t, height, height_word, c_hmask});
        push({(5u << 16) | OpIMul, u32_t, idx_row, y, stride});
        push({(5u << 16) | OpIAdd, u32_t, idx, idx_row, x});
        push({(5u << 16) | OpUGreaterThan, alloc_bool_id(), ok_s, stride, c_0});
        push({(5u << 16) | OpULessThan, alloc_bool_id(), ok_x, x, stride});
        push({(5u << 16) | OpULessThan, alloc_bool_id(), ok_y, y, height});
        push({(5u << 16) | OpULessThan, alloc_bool_id(), ok_idx, idx, c_max_px});
        push({(5u << 16) | OpLogicalAnd, alloc_bool_id(), ok_xy, ok_x, ok_y});
        push({(5u << 16) | OpLogicalAnd, alloc_bool_id(), ok_0, ok_s, ok_xy});
        push({(5u << 16) | OpLogicalAnd, alloc_bool_id(), in_bounds, ok_0, ok_idx});

        const uint32_t write_blk = alloc_id();
        const uint32_t done_blk = alloc_id();
        const uint32_t idx_u64 = alloc_id();
        const uint32_t byte_off = alloc_id();
        const uint32_t addr = alloc_id();
        const uint32_t ptr = alloc_id();
        const uint32_t dummy = alloc_id();
        push({(3u << 16) | OpSelectionMerge, done_blk, 0});
        push({(4u << 16) | OpBranchConditional, in_bounds, write_blk, done_blk});
        push({(2u << 16) | OpLabel, write_blk});
        push({(4u << 16) | OpUConvert, u64_t, idx_u64, idx});
        push({(5u << 16) | OpShiftLeftLogical, u64_t, byte_off, idx_u64, c_shift_2_u64});
        push({(5u << 16) | OpIAdd, u64_t, addr, c_mask_bda, byte_off});
        push({(4u << 16) | OpConvertUToPtr, ptr_psb_uint, ptr, addr});
        push({(7u << 16) | OpAtomicUMax, u32_t, dummy, ptr, c_scope_dev, c_sem_none, quant});
        push({(2u << 16) | OpBranch, done_blk});
        push({(2u << 16) | OpLabel, done_blk});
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
        if (need_new_fc && opcode == OpEntryPoint &&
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
            if (bit_mode) {
                emit_mask_atomic();
            } else {
                emit_value_atomic();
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

} // namespace

FragTransparentMaskRewriteResult RewriteFragTransparentMask(const uint32_t* code,
                                                            size_t size_bytes, uint64_t mask_bda,
                                                            uint64_t stride_bda) {
    return RewriteFragBlendMask(code, size_bytes, mask_bda, stride_bda, kBlendMaskBitMode, 0, 1.0f);
}

FragTransparentMaskRewriteResult RewriteFragReactiveMask(const uint32_t* code, size_t size_bytes,
                                                         uint64_t value_bda, uint64_t stride_bda,
                                                         ReactiveValueMode mode,
                                                         uint32_t max_pixels, float weight) {
    return RewriteFragBlendMask(code, size_bytes, value_bda, stride_bda,
                                static_cast<uint32_t>(mode), max_pixels, weight);
}

PreRastObjectMvRewriteResult RewritePreRastObjectMv(const uint32_t* code, size_t size_bytes,
                                                    uint32_t ubo_set, uint32_t ubo_binding,
                                                    uint32_t cur_byte_offset,
                                                    uint32_t prev_byte_offset, bool transposed) {
    PreRastObjectMvRewriteResult result;
    if (code == nullptr || size_bytes < 20 || (size_bytes % 4) != 0 ||
        (cur_byte_offset % 16) != 0 || (prev_byte_offset % 16) != 0 ||
        cur_byte_offset == prev_byte_offset) {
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
    struct StructInfo {
        std::vector<uint32_t> members;
        std::unordered_map<uint32_t, uint32_t> member_offsets;
        std::unordered_map<uint32_t, uint32_t> member_locs;
        uint32_t builtin_pos_member = UINT32_MAX;
    };
    struct GlobalVar {
        uint32_t var_id = 0;
        uint32_t ptr_type = 0;
        uint32_t storage = 0;
    };

    std::unordered_map<uint32_t, TypeInfo> types;
    std::unordered_map<uint32_t, StructInfo> structs;
    std::unordered_map<uint32_t, uint32_t> uint_consts;
    std::unordered_map<uint32_t, uint32_t> var_sets;
    std::unordered_map<uint32_t, uint32_t> var_bindings;
    std::unordered_map<uint32_t, uint32_t> var_locs;
    std::unordered_set<uint32_t> builtin_pos_vars;
    std::unordered_set<uint32_t> vert_entries;
    std::vector<GlobalVar> global_vars;

    uint32_t glsl_ext_id = 0;
    uint32_t float32_type = 0;
    uint32_t uint32_type = 0;
    uint32_t bool_type = 0;
    uint32_t vec4_type = 0;
    uint32_t bvec4_type = 0;
    uint32_t mat4_type = 0;
    uint32_t ptr_out_vec4 = 0;
    uint32_t ptr_uniform_vec4 = 0;
    uint32_t ptr_uniform_mat4 = 0;

    size_t last_ext_end = 5;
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

        if (opcode == OpCapability || opcode == OpExtension) {
            last_ext_end = at + length;
        } else if (opcode == OpExtInstImport && length >= 3) {
            if (std::strcmp(reinterpret_cast<const char*>(&w[2]), "GLSL.std.450") == 0) {
                glsl_ext_id = w[1];
            }
            last_ext_end = at + length;
        } else if (opcode == OpEntryPoint && length >= 4 && w[1] == ExecutionModelVertex) {
            vert_entries.insert(w[2]);
        } else if (opcode == OpDecorate || opcode == OpMemberDecorate ||
                   opcode == OpDecorationGroup || opcode == OpGroupDecorate ||
                   opcode == OpGroupMemberDecorate || opcode == OpDecorateId ||
                   opcode == OpDecorateString || opcode == OpMemberDecorateString) {
            last_anno_end = at + length;
            if (opcode == OpDecorate && length >= 4) {
                if (w[2] == DecorationDescriptorSet) {
                    var_sets[w[1]] = w[3];
                } else if (w[2] == DecorationBinding) {
                    var_bindings[w[1]] = w[3];
                } else if (w[2] == DecorationLocation) {
                    var_locs[w[1]] = w[3];
                } else if (w[2] == DecorationBuiltIn && w[3] == BuiltInPosition) {
                    builtin_pos_vars.insert(w[1]);
                }
            } else if (opcode == OpMemberDecorate && length >= 5) {
                if (w[3] == DecorationOffset) {
                    structs[w[1]].member_offsets[w[2]] = w[4];
                } else if (w[3] == DecorationLocation) {
                    structs[w[1]].member_locs[w[2]] = w[4];
                } else if (w[3] == DecorationBuiltIn && w[4] == BuiltInPosition) {
                    structs[w[1]].builtin_pos_member = w[2];
                }
            }
        } else if (opcode == OpTypeBool && length >= 2) {
            bool_type = w[1];
            types[w[1]] = {OpTypeBool, 0, 0, 0, 0};
        } else if (opcode == OpTypeFloat && length >= 3) {
            types[w[1]] = {OpTypeFloat, 0, 0, w[2], 0};
            if (w[2] == 32 && float32_type == 0) {
                float32_type = w[1];
            }
        } else if (opcode == OpTypeInt && length >= 4) {
            types[w[1]] = {OpTypeInt, 0, 0, w[2], 0};
            if (w[2] == 32 && w[3] == 0 && uint32_type == 0) {
                uint32_type = w[1];
            }
        } else if (opcode == OpTypeVector && length >= 4) {
            types[w[1]] = {OpTypeVector, w[2], w[3], 0, 0};
            if (w[2] == float32_type && w[3] == 4 && vec4_type == 0) {
                vec4_type = w[1];
            } else if (w[2] == bool_type && w[3] == 4 && bvec4_type == 0) {
                bvec4_type = w[1];
            }
        } else if (opcode == OpTypeMatrix && length >= 4) {
            types[w[1]] = {OpTypeMatrix, w[2], w[3], 0, 0};
            if (w[2] == vec4_type && w[3] == 4 && mat4_type == 0) {
                mat4_type = w[1];
            }
        } else if (opcode == OpTypeArray && length >= 4) {
            types[w[1]] = {OpTypeArray, w[2], w[3], 0, 0};
        } else if (opcode == OpTypeStruct && length >= 2) {
            structs[w[1]].members.assign(w + 2, w + length);
        } else if (opcode == OpTypePointer && length >= 4) {
            types[w[1]] = {OpTypePointer, w[3], 0, 0, w[2]};
            if (w[2] == StorageClassOutput && w[3] == vec4_type && ptr_out_vec4 == 0) {
                ptr_out_vec4 = w[1];
            } else if (w[2] == StorageClassUniform && w[3] == vec4_type && ptr_uniform_vec4 == 0) {
                ptr_uniform_vec4 = w[1];
            } else if (w[2] == StorageClassUniform && w[3] == mat4_type && ptr_uniform_mat4 == 0) {
                ptr_uniform_mat4 = w[1];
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

    if (vert_entries.empty() || first_function_at == 0) {
        return result;
    }
    if (last_anno_end == 0) {
        last_anno_end = first_type_at != 0 ? first_type_at : first_function_at;
    }

    // Locate gl_Position.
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

    // Locate the target UBO OpVariable at (ubo_set, ubo_binding).
    uint32_t ubo_var = 0;
    uint32_t ubo_struct_type = 0;
    for (const GlobalVar& gv : global_vars) {
        if (gv.storage != StorageClassUniform) {
            continue;
        }
        const auto sit = var_sets.find(gv.var_id);
        const auto bit = var_bindings.find(gv.var_id);
        const uint32_t s = sit != var_sets.end() ? sit->second : 0;
        const uint32_t b = bit != var_bindings.end() ? bit->second : 0;
        if (s == ubo_set && b == ubo_binding) {
            const auto pt_it = types.find(gv.ptr_type);
            if (pt_it != types.end() && structs.count(pt_it->second.elem) != 0) {
                ubo_var = gv.var_id;
                ubo_struct_type = pt_it->second.elem;
                break;
            }
        }
    }
    if (ubo_var == 0) {
        return result;
    }

    // Determine how cur_byte_offset & prev_byte_offset are addressed in ubo_struct_type.
    const StructInfo& ubo_st = structs[ubo_struct_type];
    bool ubo_is_vec4_array = false;
    uint32_t ubo_array_len = 0;
    uint32_t cur_mat_member = UINT32_MAX;
    uint32_t prev_mat_member = UINT32_MAX;
    if (!ubo_st.members.empty()) {
        const auto m0_it = types.find(ubo_st.members[0]);
        const auto off0_it = ubo_st.member_offsets.find(0);
        if (m0_it != types.end() && m0_it->second.opcode == OpTypeArray &&
            m0_it->second.elem == vec4_type &&
            (off0_it == ubo_st.member_offsets.end() || off0_it->second == 0)) {
            ubo_is_vec4_array = true;
            for (const auto& [val, cid] : uint_consts) {
                if (cid == m0_it->second.count) {
                    ubo_array_len = val;
                    break;
                }
            }
        }
    }
    if (!ubo_is_vec4_array) {
        for (uint32_t m = 0; m < ubo_st.members.size(); ++m) {
            const auto oit = ubo_st.member_offsets.find(m);
            const auto tit = types.find(ubo_st.members[m]);
            if (oit == ubo_st.member_offsets.end() || tit == types.end() ||
                tit->second.opcode != OpTypeMatrix || tit->second.count != 4) {
                continue;
            }
            if (oit->second == cur_byte_offset) {
                cur_mat_member = m;
            } else if (oit->second == prev_byte_offset) {
                prev_mat_member = m;
            }
        }
        if (cur_mat_member == UINT32_MAX || prev_mat_member == UINT32_MAX) {
            return result;
        }
    }

    // Find max output Location so our two new vec4 outputs don't collide.
    int32_t max_loc = -1;
    auto type_loc_span = [&](uint32_t tid) -> int32_t {
        const auto it = types.find(tid);
        if (it == types.end()) {
            return 1;
        }
        if (it->second.opcode == OpTypeMatrix) {
            return static_cast<int32_t>(it->second.count);
        }
        if (it->second.opcode == OpTypeArray) {
            for (const auto& [val, cid] : uint_consts) {
                if (cid == it->second.count) {
                    return static_cast<int32_t>(val);
                }
            }
            return 4;
        }
        return 1;
    };
    for (const GlobalVar& gv : global_vars) {
        if (gv.storage != StorageClassOutput) {
            continue;
        }
        const auto pt_it = types.find(gv.ptr_type);
        const uint32_t elem_t = pt_it != types.end() ? pt_it->second.elem : 0;
        const auto lit = var_locs.find(gv.var_id);
        if (lit != var_locs.end()) {
            const int32_t end_loc = static_cast<int32_t>(lit->second) + type_loc_span(elem_t) - 1;
            max_loc = std::max(max_loc, end_loc);
        }
        const auto st_it = structs.find(elem_t);
        if (st_it != structs.end()) {
            for (const auto& [m, loc] : st_it->second.member_locs) {
                const uint32_t mt = m < st_it->second.members.size() ? st_it->second.members[m] : 0;
                const int32_t end_loc = static_cast<int32_t>(loc) + type_loc_span(mt) - 1;
                max_loc = std::max(max_loc, end_loc);
            }
        }
    }
    const uint32_t loc_cur = static_cast<uint32_t>(max_loc + 1);
    const uint32_t loc_prev = static_cast<uint32_t>(max_loc + 2);
    if (loc_prev >= 30u) {
        return result;
    }

    uint32_t next_id = code[3];
    auto alloc_id = [&]() { return next_id++; };

    std::vector<uint32_t> extra_exts;
    if (glsl_ext_id == 0) {
        glsl_ext_id = alloc_id();
        // "GLSL.std.450" = 12 chars + NUL = 13 bytes = 4 words.
        extra_exts.push_back((6u << 16) | OpExtInstImport);
        extra_exts.push_back(glsl_ext_id);
        uint32_t name_words[4]{};
        std::memcpy(name_words, "GLSL.std.450", 13);
        for (uint32_t nw : name_words) {
            extra_exts.push_back(nw);
        }
    }

    std::vector<uint32_t> extra_annos;
    std::vector<uint32_t> extra_types;

    auto ensure_f32 = [&]() -> uint32_t {
        if (float32_type == 0) {
            float32_type = alloc_id();
            extra_types.push_back((3u << 16) | OpTypeFloat);
            extra_types.push_back(float32_type);
            extra_types.push_back(32);
        }
        return float32_type;
    };
    auto ensure_u32 = [&]() -> uint32_t {
        if (uint32_type == 0) {
            uint32_type = alloc_id();
            extra_types.push_back((4u << 16) | OpTypeInt);
            extra_types.push_back(uint32_type);
            extra_types.push_back(32);
            extra_types.push_back(0);
        }
        return uint32_type;
    };
    auto ensure_bool = [&]() -> uint32_t {
        if (bool_type == 0) {
            bool_type = alloc_id();
            extra_types.push_back((2u << 16) | OpTypeBool);
            extra_types.push_back(bool_type);
        }
        return bool_type;
    };
    auto ensure_vec4 = [&]() -> uint32_t {
        const uint32_t f32 = ensure_f32();
        if (vec4_type == 0) {
            vec4_type = alloc_id();
            extra_types.push_back((4u << 16) | OpTypeVector);
            extra_types.push_back(vec4_type);
            extra_types.push_back(f32);
            extra_types.push_back(4);
        }
        return vec4_type;
    };
    auto ensure_bvec4 = [&]() -> uint32_t {
        const uint32_t bt = ensure_bool();
        if (bvec4_type == 0) {
            bvec4_type = alloc_id();
            extra_types.push_back((4u << 16) | OpTypeVector);
            extra_types.push_back(bvec4_type);
            extra_types.push_back(bt);
            extra_types.push_back(4);
        }
        return bvec4_type;
    };
    auto ensure_mat4 = [&]() -> uint32_t {
        const uint32_t v4 = ensure_vec4();
        if (mat4_type == 0) {
            mat4_type = alloc_id();
            extra_types.push_back((4u << 16) | OpTypeMatrix);
            extra_types.push_back(mat4_type);
            extra_types.push_back(v4);
            extra_types.push_back(4);
        }
        return mat4_type;
    };
    auto ensure_u32_const = [&](uint32_t val) -> uint32_t {
        const auto it = uint_consts.find(val);
        if (it != uint_consts.end()) {
            return it->second;
        }
        const uint32_t u32 = ensure_u32();
        const uint32_t id = alloc_id();
        extra_types.push_back((4u << 16) | OpConstant);
        extra_types.push_back(u32);
        extra_types.push_back(id);
        extra_types.push_back(val);
        uint_consts[val] = id;
        return id;
    };

    const uint32_t f32_t = ensure_f32();
    const uint32_t u32_t = ensure_u32();
    const uint32_t bool_t = ensure_bool();
    const uint32_t v4_t = ensure_vec4();
    const uint32_t bv4_t = ensure_bvec4();
    const uint32_t m4_t = ensure_mat4();

    if (ptr_out_vec4 == 0) {
        ptr_out_vec4 = alloc_id();
        extra_types.push_back((4u << 16) | OpTypePointer);
        extra_types.push_back(ptr_out_vec4);
        extra_types.push_back(StorageClassOutput);
        extra_types.push_back(v4_t);
    }
    if (ubo_is_vec4_array && ptr_uniform_vec4 == 0) {
        ptr_uniform_vec4 = alloc_id();
        extra_types.push_back((4u << 16) | OpTypePointer);
        extra_types.push_back(ptr_uniform_vec4);
        extra_types.push_back(StorageClassUniform);
        extra_types.push_back(v4_t);
    }
    if (!ubo_is_vec4_array && ptr_uniform_mat4 == 0) {
        ptr_uniform_mat4 = alloc_id();
        extra_types.push_back((4u << 16) | OpTypePointer);
        extra_types.push_back(ptr_uniform_mat4);
        extra_types.push_back(StorageClassUniform);
        extra_types.push_back(m4_t);
    }

    const uint32_t cur_vec4_base = cur_byte_offset / 16u;
    const uint32_t prev_vec4_base = prev_byte_offset / 16u;
    const uint32_t needed_vec4s = std::max(cur_vec4_base, prev_vec4_base) + 4u;
    uint32_t replace_ubo_ptr_type = 0;
    if (ubo_is_vec4_array && ubo_array_len < needed_vec4s) {
        const uint32_t c_len = ensure_u32_const(needed_vec4s);
        const uint32_t new_arr_t = alloc_id();
        extra_types.push_back((4u << 16) | OpTypeArray);
        extra_types.push_back(new_arr_t);
        extra_types.push_back(v4_t);
        extra_types.push_back(c_len);
        extra_annos.push_back((4u << 16) | OpDecorate);
        extra_annos.push_back(new_arr_t);
        extra_annos.push_back(DecorationArrayStride);
        extra_annos.push_back(16);

        const uint32_t new_st_t = alloc_id();
        extra_types.push_back((3u << 16) | OpTypeStruct);
        extra_types.push_back(new_st_t);
        extra_types.push_back(new_arr_t);
        extra_annos.push_back((3u << 16) | OpDecorate);
        extra_annos.push_back(new_st_t);
        extra_annos.push_back(DecorationBlock);
        extra_annos.push_back((5u << 16) | OpMemberDecorate);
        extra_annos.push_back(new_st_t);
        extra_annos.push_back(0);
        extra_annos.push_back(DecorationOffset);
        extra_annos.push_back(0);

        replace_ubo_ptr_type = alloc_id();
        extra_types.push_back((4u << 16) | OpTypePointer);
        extra_types.push_back(replace_ubo_ptr_type);
        extra_types.push_back(StorageClassUniform);
        extra_types.push_back(new_st_t);
    }

    const uint32_t c_0 = ensure_u32_const(0u);
    const uint32_t c_pos_idx = pos_is_member ? ensure_u32_const(pos_member_idx) : 0u;
    uint32_t c_cur_idx[4]{};
    uint32_t c_prev_idx[4]{};
    if (ubo_is_vec4_array) {
        for (uint32_t k = 0; k < 4; ++k) {
            c_cur_idx[k] = ensure_u32_const(cur_vec4_base + k);
            c_prev_idx[k] = ensure_u32_const(prev_vec4_base + k);
        }
    } else {
        c_cur_idx[0] = ensure_u32_const(cur_mat_member);
        c_prev_idx[0] = ensure_u32_const(prev_mat_member);
    }
    const uint32_t c_eps = alloc_id();
    {
        uint32_t eps_bits = 0;
        const float eps = 1e-12f;
        std::memcpy(&eps_bits, &eps, 4);
        extra_types.push_back((4u << 16) | OpConstant);
        extra_types.push_back(f32_t);
        extra_types.push_back(c_eps);
        extra_types.push_back(eps_bits);
    }
    const uint32_t c_fzero = alloc_id();
    extra_types.push_back((4u << 16) | OpConstant);
    extra_types.push_back(f32_t);
    extra_types.push_back(c_fzero);
    extra_types.push_back(0u);
    const uint32_t c_zero_v4 = alloc_id();
    extra_types.push_back((7u << 16) | OpConstantComposite);
    extra_types.push_back(v4_t);
    extra_types.push_back(c_zero_v4);
    extra_types.push_back(c_fzero);
    extra_types.push_back(c_fzero);
    extra_types.push_back(c_fzero);
    extra_types.push_back(c_fzero);

    const uint32_t out_cur_var = alloc_id();
    extra_types.push_back((4u << 16) | OpVariable);
    extra_types.push_back(ptr_out_vec4);
    extra_types.push_back(out_cur_var);
    extra_types.push_back(StorageClassOutput);
    extra_annos.push_back((4u << 16) | OpDecorate);
    extra_annos.push_back(out_cur_var);
    extra_annos.push_back(DecorationLocation);
    extra_annos.push_back(loc_cur);

    const uint32_t out_prev_var = alloc_id();
    extra_types.push_back((4u << 16) | OpVariable);
    extra_types.push_back(ptr_out_vec4);
    extra_types.push_back(out_prev_var);
    extra_types.push_back(StorageClassOutput);
    extra_annos.push_back((4u << 16) | OpDecorate);
    extra_annos.push_back(out_prev_var);
    extra_annos.push_back(DecorationLocation);
    extra_annos.push_back(loc_prev);

    result.words.reserve(word_count + 160);
    result.words.insert(result.words.end(), code, code + 5);

    uint32_t cur_func_id = 0;
    bool cur_func_is_vert = false;
    bool inserted_exts = false;
    bool inserted_annos = false;
    bool inserted_types = false;

    auto emit_obj_mv = [&]() {
        auto push = [&](std::initializer_list<uint32_t> inst) {
            result.words.insert(result.words.end(), inst.begin(), inst.end());
        };
        uint32_t pos_ptr = pos_var;
        if (pos_is_member) {
            pos_ptr = alloc_id();
            push({(5u << 16) | OpAccessChain, ptr_out_vec4, pos_ptr, pos_var, c_pos_idx});
        }
        const uint32_t cur_clip = alloc_id();
        push({(4u << 16) | OpLoad, v4_t, cur_clip, pos_ptr});

        auto load_mat = [&](const uint32_t idx[4]) -> uint32_t {
            uint32_t raw_m = 0;
            if (ubo_is_vec4_array) {
                uint32_t cols[4]{};
                for (uint32_t k = 0; k < 4; ++k) {
                    const uint32_t p = alloc_id();
                    cols[k] = alloc_id();
                    push({(6u << 16) | OpAccessChain, ptr_uniform_vec4, p, ubo_var, c_0, idx[k]});
                    push({(4u << 16) | OpLoad, v4_t, cols[k], p});
                }
                raw_m = alloc_id();
                push({(7u << 16) | OpCompositeConstruct, m4_t, raw_m, cols[0], cols[1], cols[2],
                      cols[3]});
            } else {
                const uint32_t p = alloc_id();
                raw_m = alloc_id();
                push({(5u << 16) | OpAccessChain, ptr_uniform_mat4, p, ubo_var, idx[0]});
                push({(4u << 16) | OpLoad, m4_t, raw_m, p});
            }
            if (transposed) {
                const uint32_t tm = alloc_id();
                push({(4u << 16) | OpTranspose, m4_t, tm, raw_m});
                return tm;
            }
            return raw_m;
        };

        (void)bv4_t;
        const uint32_t m_cur = load_mat(c_cur_idx);
        const uint32_t m_prev = load_mat(c_prev_idx);
        const uint32_t det = alloc_id();
        push({(6u << 16) | OpExtInst, f32_t, det, glsl_ext_id, GlslExtDeterminant, m_cur});
        const uint32_t abs_det = alloc_id();
        push({(6u << 16) | OpExtInst, f32_t, abs_det, glsl_ext_id, GlslExtFAbs, det});
        const uint32_t valid = alloc_id();
        push({(5u << 16) | OpFOrdGreaterThan, bool_t, valid, abs_det, c_eps});
        push({(3u << 16) | OpStore, out_cur_var, cur_clip});
        push({(3u << 16) | OpStore, out_prev_var, c_zero_v4});
        const uint32_t inv_blk = alloc_id();
        const uint32_t done_blk = alloc_id();
        push({(3u << 16) | OpSelectionMerge, done_blk, 0u});
        push({(4u << 16) | OpBranchConditional, valid, inv_blk, done_blk});
        push({(2u << 16) | OpLabel, inv_blk});
        const uint32_t inv_cur = alloc_id();
        push({(6u << 16) | OpExtInst, m4_t, inv_cur, glsl_ext_id, GlslExtMatrixInverse, m_cur});
        const uint32_t obj_pos = alloc_id();
        push({(5u << 16) | OpMatrixTimesVector, v4_t, obj_pos, inv_cur, cur_clip});
        const uint32_t raw_prev = alloc_id();
        push({(5u << 16) | OpMatrixTimesVector, v4_t, raw_prev, m_prev, obj_pos});
        push({(3u << 16) | OpStore, out_prev_var, raw_prev});
        push({(2u << 16) | OpBranch, done_blk});
        push({(2u << 16) | OpLabel, done_blk});
        result.modified = true;
    };

    for (size_t at = 5; at < word_count;) {
        if (!inserted_exts && at >= last_ext_end) {
            result.words.insert(result.words.end(), extra_exts.begin(), extra_exts.end());
            inserted_exts = true;
        }
        if (!inserted_annos && at >= last_anno_end) {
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

        if (opcode == OpEntryPoint && length >= 4 && vert_entries.count(w[2]) != 0) {
            const size_t ep_pos = result.words.size();
            result.words.insert(result.words.end(), w, w + length);
            result.words.push_back(out_cur_var);
            result.words.push_back(out_prev_var);
            result.words[ep_pos] = ((length + 2u) << 16) | OpEntryPoint;
            at += length;
            continue;
        }
        if (replace_ubo_ptr_type != 0 && opcode == OpVariable && first_function_at != 0 &&
            at < first_function_at && length >= 4 && w[2] == ubo_var) {
            result.words.push_back(head);
            result.words.push_back(replace_ubo_ptr_type);
            result.words.insert(result.words.end(), w + 2, w + length);
            at += length;
            continue;
        }
        if (opcode == OpFunction && length >= 3) {
            cur_func_id = w[2];
            cur_func_is_vert = vert_entries.count(cur_func_id) != 0;
        } else if (opcode == OpFunctionEnd) {
            cur_func_id = 0;
            cur_func_is_vert = false;
        } else if (cur_func_is_vert && opcode == OpReturn) {
            emit_obj_mv();
        }
        result.words.insert(result.words.end(), w, w + length);
        at += length;
    }

    if (!result.modified) {
        result.words.clear();
        return result;
    }
    (void)spv_version;
    (void)u32_t;
    result.loc_cur_clip = loc_cur;
    result.loc_prev_clip = loc_prev;
    result.words[3] = next_id;
    return result;
}

FragObjectMvRewriteResult RewriteFragObjectMv(const uint32_t* code, size_t size_bytes,
                                              uint32_t loc_cur_clip, uint32_t loc_prev_clip,
                                              uint64_t obj_mv_bda, uint64_t info_bda,
                                              uint32_t max_pixels) {
    FragObjectMvRewriteResult result;
    if (code == nullptr || size_bytes < 20 || (size_bytes % 4) != 0 || obj_mv_bda == 0 ||
        info_bda == 0 || max_pixels == 0) {
        return result;
    }
    if (code[0] != kSpirvMagic || code[3] == 0) {
        return result;
    }

    const size_t word_count = size_bytes / 4;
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
    bool has_early_z = false;
    bool has_kill_or_frag_depth = false;
    uint32_t glsl_ext_id = 0;
    uint32_t bool_type = 0;
    uint32_t float32_type = 0;
    uint32_t vec2_type = 0;
    uint32_t vec4_type = 0;
    uint32_t uint32_type = 0;
    uint32_t uint64_type = 0;
    uint32_t ptr_in_vec4 = 0;
    uint32_t ptr_psb_uint = 0;
    uint32_t fragcoord_var = 0;

    size_t last_cap_end = 5;
    size_t last_ext_end = 5;
    size_t last_ext_import_end = 5;
    size_t last_exec_end = 5;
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
        if (opcode == OpKill || opcode == OpTerminateInvocation ||
            opcode == OpDemoteToHelperInvocation) {
            has_kill_or_frag_depth = true;
        } else if (opcode == OpCapability && length >= 2) {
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
        } else if (opcode == OpExtInstImport && length >= 3) {
            if (std::strcmp(reinterpret_cast<const char*>(&w[2]), "GLSL.std.450") == 0) {
                glsl_ext_id = w[1];
            }
            last_ext_import_end = at + length;
        } else if (opcode == OpEntryPoint && length >= 3 && w[1] == ExecutionModelFragment) {
            frag_entries.insert(w[2]);
            last_exec_end = at + length;
        } else if ((opcode == OpExecutionMode || opcode == OpExecutionModeId) && length >= 3) {
            if (w[2] == ExecutionModeEarlyFragmentTests) {
                has_early_z = true;
            }
            last_exec_end = at + length;
        } else if (opcode == OpDecorate && length >= 4 && w[2] == DecorationBuiltIn) {
            if (w[3] == BuiltInFragCoord) {
                fragcoord_vars.insert(w[1]);
            } else if (w[3] == BuiltInFragDepth) {
                has_kill_or_frag_depth = true;
            }
            last_anno_end = at + length;
        } else if (opcode == OpDecorate || opcode == OpMemberDecorate ||
                   opcode == OpDecorateId || opcode == OpDecorateString ||
                   opcode == OpMemberDecorateString) {
            last_anno_end = at + length;
        } else if (opcode == OpTypeBool && length >= 2) {
            if (first_type_at == 0) {
                first_type_at = at;
            }
            bool_type = w[1];
            types[w[1]] = {OpTypeBool, 0, 0, 0, 0};
        } else if (opcode == OpTypeFloat && length >= 3) {
            if (first_type_at == 0) {
                first_type_at = at;
            }
            types[w[1]] = {OpTypeFloat, 0, 0, w[2], 0};
            if (w[2] == 32 && float32_type == 0) {
                float32_type = w[1];
            }
        } else if (opcode == OpTypeInt && length >= 4) {
            if (first_type_at == 0) {
                first_type_at = at;
            }
            types[w[1]] = {OpTypeInt, 0, 0, w[2], 0};
            if (w[2] == 32 && w[3] == 0 && uint32_type == 0) {
                uint32_type = w[1];
            } else if (w[2] == 64 && w[3] == 0 && uint64_type == 0) {
                uint64_type = w[1];
            }
        } else if (opcode == OpTypeVector && length >= 4) {
            if (first_type_at == 0) {
                first_type_at = at;
            }
            types[w[1]] = {OpTypeVector, w[2], w[3], 0, 0};
            if (w[2] == float32_type && w[3] == 2 && vec2_type == 0) {
                vec2_type = w[1];
            } else if (w[2] == float32_type && w[3] == 4 && vec4_type == 0) {
                vec4_type = w[1];
            }
        } else if (opcode == OpTypePointer && length >= 4) {
            if (first_type_at == 0) {
                first_type_at = at;
            }
            types[w[1]] = {OpTypePointer, w[3], 0, 0, w[2]};
            if (w[2] == StorageClassInput && w[3] == vec4_type && ptr_in_vec4 == 0) {
                ptr_in_vec4 = w[1];
            } else if (w[2] == StorageClassPhysicalStorageBuffer && w[3] == uint32_type &&
                       ptr_psb_uint == 0) {
                ptr_psb_uint = w[1];
            }
        } else if (opcode == OpConstant && length >= 4) {
            if (w[1] == uint32_type) {
                uint_consts.try_emplace(w[3], w[2]);
            } else if (w[1] == uint64_type && length >= 5) {
                const uint64_t val = static_cast<uint64_t>(w[3]) |
                                     (static_cast<uint64_t>(w[4]) << 32);
                ulong_consts.try_emplace(val, w[2]);
            }
        } else if (opcode == OpVariable && first_function_at == 0 && length >= 4) {
            if (w[3] == StorageClassInput && fragcoord_vars.count(w[2]) != 0) {
                fragcoord_var = w[2];
            }
        }
        at += length;
    }

    // Without EarlyFragmentTests, a fragment shader containing OpKill / OpDemote / FragDepth
    // executes before late-Z testing: an occluded alpha-test surface behind a wall would write
    // into object_mv_buffer via BDA and corrupt foreground motion vectors. Leave it unpatched so
    // camera_mv.comp reconstructs clean depth-reprojected motion vectors via NaN sentinel.
    if (frag_entries.empty() || first_function_at == 0 ||
        (has_kill_or_frag_depth && !has_early_z)) {
        return result;
    }
    const size_t anno_insert_at =
        last_anno_end > 5 ? last_anno_end : (first_type_at != 0 ? first_type_at : first_function_at);

    uint32_t next_id = code[3];
    auto alloc_id = [&]() { return next_id++; };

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
    if (!has_ext_psb) {
        // "SPV_KHR_physical_storage_buffer" = 31 chars + NUL = 32 bytes = 8 words.
        extra_exts.push_back((9u << 16) | OpExtension);
        uint32_t ext_words[8]{};
        std::memcpy(ext_words, "SPV_KHR_physical_storage_buffer", 32);
        for (uint32_t ew : ext_words) {
            extra_exts.push_back(ew);
        }
    }
    std::vector<uint32_t> extra_ext_imports;
    if (glsl_ext_id == 0) {
        glsl_ext_id = alloc_id();
        extra_ext_imports.push_back((6u << 16) | OpExtInstImport);
        extra_ext_imports.push_back(glsl_ext_id);
        uint32_t name_words[4]{};
        std::memcpy(name_words, "GLSL.std.450", 13);
        for (uint32_t nw : name_words) {
            extra_ext_imports.push_back(nw);
        }
    }
    last_ext_import_end = std::max(last_ext_import_end, last_ext_end);

    std::vector<uint32_t> extra_execs;
    if (!has_early_z && !has_kill_or_frag_depth) {
        for (uint32_t eid : frag_entries) {
            extra_execs.push_back((3u << 16) | OpExecutionMode);
            extra_execs.push_back(eid);
            extra_execs.push_back(ExecutionModeEarlyFragmentTests);
        }
    }

    std::vector<uint32_t> extra_annos;
    std::vector<uint32_t> extra_types;

    auto ensure_bool = [&]() -> uint32_t {
        if (bool_type == 0) {
            bool_type = alloc_id();
            extra_types.push_back((2u << 16) | OpTypeBool);
            extra_types.push_back(bool_type);
        }
        return bool_type;
    };
    auto ensure_f32 = [&]() -> uint32_t {
        if (float32_type == 0) {
            float32_type = alloc_id();
            extra_types.push_back((3u << 16) | OpTypeFloat);
            extra_types.push_back(float32_type);
            extra_types.push_back(32);
        }
        return float32_type;
    };
    auto ensure_v2 = [&]() -> uint32_t {
        const uint32_t f32 = ensure_f32();
        if (vec2_type == 0) {
            vec2_type = alloc_id();
            extra_types.push_back((4u << 16) | OpTypeVector);
            extra_types.push_back(vec2_type);
            extra_types.push_back(f32);
            extra_types.push_back(2);
        }
        return vec2_type;
    };
    auto ensure_v4 = [&]() -> uint32_t {
        const uint32_t f32 = ensure_f32();
        if (vec4_type == 0) {
            vec4_type = alloc_id();
            extra_types.push_back((4u << 16) | OpTypeVector);
            extra_types.push_back(vec4_type);
            extra_types.push_back(f32);
            extra_types.push_back(4);
        }
        return vec4_type;
    };
    auto ensure_u32 = [&]() -> uint32_t {
        if (uint32_type == 0) {
            uint32_type = alloc_id();
            extra_types.push_back((4u << 16) | OpTypeInt);
            extra_types.push_back(uint32_type);
            extra_types.push_back(32);
            extra_types.push_back(0);
        }
        return uint32_type;
    };
    auto ensure_u64 = [&]() -> uint32_t {
        if (uint64_type == 0) {
            uint64_type = alloc_id();
            extra_types.push_back((4u << 16) | OpTypeInt);
            extra_types.push_back(uint64_type);
            extra_types.push_back(64);
            extra_types.push_back(0);
        }
        return uint64_type;
    };
    auto ensure_uint_const = [&](uint32_t val) -> uint32_t {
        const auto it = uint_consts.find(val);
        if (it != uint_consts.end()) {
            return it->second;
        }
        const uint32_t u32 = ensure_u32();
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
        const uint32_t u64 = ensure_u64();
        const uint32_t id = alloc_id();
        extra_types.push_back((5u << 16) | OpConstant);
        extra_types.push_back(u64);
        extra_types.push_back(id);
        extra_types.push_back(static_cast<uint32_t>(val & 0xffffffffull));
        extra_types.push_back(static_cast<uint32_t>(val >> 32));
        ulong_consts[val] = id;
        return id;
    };
    auto make_f32_const = [&](float val) -> uint32_t {
        const uint32_t id = alloc_id();
        uint32_t bits = 0;
        std::memcpy(&bits, &val, 4);
        extra_types.push_back((4u << 16) | OpConstant);
        extra_types.push_back(ensure_f32());
        extra_types.push_back(id);
        extra_types.push_back(bits);
        return id;
    };

    const uint32_t bool_t = ensure_bool();
    const uint32_t f32_t = ensure_f32();
    const uint32_t v2_t = ensure_v2();
    const uint32_t v4_t = ensure_v4();
    const uint32_t u32_t = ensure_u32();
    const uint32_t u64_t = ensure_u64();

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

    const bool need_new_fc = (fragcoord_var == 0);
    if (need_new_fc) {
        fragcoord_var = alloc_id();
        extra_types.push_back((4u << 16) | OpVariable);
        extra_types.push_back(ptr_in_vec4);
        extra_types.push_back(fragcoord_var);
        extra_types.push_back(StorageClassInput);
        extra_annos.push_back((4u << 16) | OpDecorate);
        extra_annos.push_back(fragcoord_var);
        extra_annos.push_back(DecorationBuiltIn);
        extra_annos.push_back(BuiltInFragCoord);
    }

    const uint32_t in_cur_var = alloc_id();
    extra_types.push_back((4u << 16) | OpVariable);
    extra_types.push_back(ptr_in_vec4);
    extra_types.push_back(in_cur_var);
    extra_types.push_back(StorageClassInput);
    extra_annos.push_back((4u << 16) | OpDecorate);
    extra_annos.push_back(in_cur_var);
    extra_annos.push_back(DecorationLocation);
    extra_annos.push_back(loc_cur_clip);

    const uint32_t in_prev_var = alloc_id();
    extra_types.push_back((4u << 16) | OpVariable);
    extra_types.push_back(ptr_in_vec4);
    extra_types.push_back(in_prev_var);
    extra_types.push_back(StorageClassInput);
    extra_annos.push_back((4u << 16) | OpDecorate);
    extra_annos.push_back(in_prev_var);
    extra_annos.push_back(DecorationLocation);
    extra_annos.push_back(loc_prev_clip);

    const uint32_t c_off_bda = ensure_ulong_const(info_bda + 4u);
    const uint32_t c_stride_bda = ensure_ulong_const(info_bda + 8u);
    const uint32_t c_info_bda = ensure_ulong_const(info_bda + 12u);
    const uint32_t c_mv_bda = ensure_ulong_const(obj_mv_bda);
    const uint32_t c_shift_2_u64 = ensure_ulong_const(2ull);
    const uint32_t c_0_u32 = ensure_uint_const(0u);
    const uint32_t c_hmask = ensure_uint_const(0x7FFFu);
    const uint32_t c_slot_mask = ensure_uint_const(0x3F0u);
    const uint32_t c_ybit = ensure_uint_const(0x80000000u);
    const uint32_t c_max_px = ensure_uint_const(max_pixels);
    const uint32_t c_eps = make_f32_const(1e-6f);
    const uint32_t c_half = make_f32_const(0.5f);
    const uint32_t c_pos1 = make_f32_const(1.0f);
    const uint32_t c_neg1 = make_f32_const(-1.0f);

    result.words.reserve(word_count + 240);
    result.words.insert(result.words.end(), code, code + 5);

    uint32_t cur_func_id = 0;
    bool cur_func_is_frag = false;
    bool inserted_caps = false;
    bool inserted_exts = false;
    bool inserted_ext_imports = false;
    bool inserted_execs = false;
    bool inserted_annos = false;
    bool inserted_types = false;

    auto emit_obj_mv_store = [&]() {
        auto push = [&](std::initializer_list<uint32_t> inst) {
            result.words.insert(result.words.end(), inst.begin(), inst.end());
        };
        const uint32_t cur_c = alloc_id();
        const uint32_t prev_c = alloc_id();
        const uint32_t cur_w = alloc_id();
        const uint32_t prev_w = alloc_id();
        const uint32_t abs_cw = alloc_id();
        const uint32_t abs_pw = alloc_id();
        const uint32_t ok_cw = alloc_id();
        const uint32_t ok_pw = alloc_id();
        const uint32_t ok_w = alloc_id();
        push({(4u << 16) | OpLoad, v4_t, cur_c, in_cur_var});
        push({(4u << 16) | OpLoad, v4_t, prev_c, in_prev_var});
        push({(5u << 16) | OpCompositeExtract, f32_t, cur_w, cur_c, 3});
        push({(5u << 16) | OpCompositeExtract, f32_t, prev_w, prev_c, 3});
        push({(6u << 16) | OpExtInst, f32_t, abs_cw, glsl_ext_id, GlslExtFAbs, cur_w});
        push({(6u << 16) | OpExtInst, f32_t, abs_pw, glsl_ext_id, GlslExtFAbs, prev_w});
        push({(5u << 16) | OpFOrdGreaterThan, bool_t, ok_cw, abs_cw, c_eps});
        push({(5u << 16) | OpFOrdGreaterThan, bool_t, ok_pw, abs_pw, c_eps});
        push({(5u << 16) | OpLogicalAnd, bool_t, ok_w, ok_cw, ok_pw});

        const uint32_t fc = alloc_id();
        const uint32_t fx = alloc_id();
        const uint32_t fy = alloc_id();
        const uint32_t px = alloc_id();
        const uint32_t py = alloc_id();
        const uint32_t off_ptr = alloc_id();
        const uint32_t off_raw = alloc_id();
        const uint32_t off_masked = alloc_id();
        const uint32_t off_u64 = alloc_id();
        const uint32_t eff_stride_bda = alloc_id();
        const uint32_t eff_info_bda = alloc_id();
        const uint32_t s_ptr = alloc_id();
        const uint32_t stride = alloc_id();
        const uint32_t i_ptr = alloc_id();
        const uint32_t info_v = alloc_id();
        const uint32_t rh = alloc_id();
        const uint32_t yflag = alloc_id();
        const uint32_t y_flipped = alloc_id();
        push({(4u << 16) | OpLoad, v4_t, fc, fragcoord_var});
        push({(5u << 16) | OpCompositeExtract, f32_t, fx, fc, 0});
        push({(5u << 16) | OpCompositeExtract, f32_t, fy, fc, 1});
        push({(4u << 16) | OpConvertFToU, u32_t, px, fx});
        push({(4u << 16) | OpConvertFToU, u32_t, py, fy});
        push({(4u << 16) | OpConvertUToPtr, ptr_psb_uint, off_ptr, c_off_bda});
        push({(6u << 16) | OpLoad, u32_t, off_raw, off_ptr, MemoryAccessAligned, 4});
        push({(5u << 16) | OpBitwiseAnd, u32_t, off_masked, off_raw, c_slot_mask});
        push({(4u << 16) | OpUConvert, u64_t, off_u64, off_masked});
        push({(5u << 16) | OpIAdd, u64_t, eff_stride_bda, c_stride_bda, off_u64});
        push({(5u << 16) | OpIAdd, u64_t, eff_info_bda, c_info_bda, off_u64});
        push({(4u << 16) | OpConvertUToPtr, ptr_psb_uint, s_ptr, eff_stride_bda});
        push({(6u << 16) | OpLoad, u32_t, stride, s_ptr, MemoryAccessAligned, 4});
        push({(4u << 16) | OpConvertUToPtr, ptr_psb_uint, i_ptr, eff_info_bda});
        push({(6u << 16) | OpLoad, u32_t, info_v, i_ptr, MemoryAccessAligned, 4});
        push({(5u << 16) | OpBitwiseAnd, u32_t, rh, info_v, c_hmask});
        push({(5u << 16) | OpBitwiseAnd, u32_t, yflag, info_v, c_ybit});
        push({(5u << 16) | OpUGreaterThan, bool_t, y_flipped, yflag, c_0_u32});

        const uint32_t ok_s = alloc_id();
        const uint32_t ok_x = alloc_id();
        const uint32_t ok_y = alloc_id();
        const uint32_t idx_row = alloc_id();
        const uint32_t idx = alloc_id();
        const uint32_t ok_idx = alloc_id();
        const uint32_t ok_0 = alloc_id();
        const uint32_t ok_1 = alloc_id();
        const uint32_t ok_2 = alloc_id();
        const uint32_t in_bounds = alloc_id();
        push({(5u << 16) | OpUGreaterThan, bool_t, ok_s, stride, c_0_u32});
        push({(5u << 16) | OpULessThan, bool_t, ok_x, px, stride});
        push({(5u << 16) | OpULessThan, bool_t, ok_y, py, rh});
        push({(5u << 16) | OpIMul, u32_t, idx_row, py, stride});
        push({(5u << 16) | OpIAdd, u32_t, idx, idx_row, px});
        push({(5u << 16) | OpULessThan, bool_t, ok_idx, idx, c_max_px});
        push({(5u << 16) | OpLogicalAnd, bool_t, ok_0, ok_w, ok_s});
        push({(5u << 16) | OpLogicalAnd, bool_t, ok_1, ok_x, ok_y});
        push({(5u << 16) | OpLogicalAnd, bool_t, ok_2, ok_0, ok_1});
        push({(5u << 16) | OpLogicalAnd, bool_t, in_bounds, ok_2, ok_idx});

        const uint32_t write_blk = alloc_id();
        const uint32_t done_blk = alloc_id();
        push({(3u << 16) | OpSelectionMerge, done_blk, 0});
        push({(4u << 16) | OpBranchConditional, in_bounds, write_blk, done_blk});
        push({(2u << 16) | OpLabel, write_blk});

        const uint32_t cur_x = alloc_id();
        const uint32_t cur_y = alloc_id();
        const uint32_t prev_x = alloc_id();
        const uint32_t prev_y = alloc_id();
        const uint32_t cur_xy = alloc_id();
        const uint32_t prev_xy = alloc_id();
        const uint32_t cur_ndc_x = alloc_id();
        const uint32_t cur_ndc_y = alloc_id();
        const uint32_t prev_ndc_x = alloc_id();
        const uint32_t prev_ndc_y = alloc_id();
        const uint32_t cur_ndc = alloc_id();
        const uint32_t prev_ndc = alloc_id();
        const uint32_t delta_ndc = alloc_id();
        const uint32_t delta_half = alloc_id();
        const uint32_t f_rw = alloc_id();
        const uint32_t f_rh = alloc_id();
        const uint32_t y_sign = alloc_id();
        const uint32_t f_rh_signed = alloc_id();
        const uint32_t dims = alloc_id();
        const uint32_t mv_px = alloc_id();
        const uint32_t packed = alloc_id();
        const uint32_t idx_u64 = alloc_id();
        const uint32_t byte_off = alloc_id();
        const uint32_t addr = alloc_id();
        const uint32_t out_ptr = alloc_id();

        push({(5u << 16) | OpCompositeExtract, f32_t, cur_x, cur_c, 0});
        push({(5u << 16) | OpCompositeExtract, f32_t, cur_y, cur_c, 1});
        push({(5u << 16) | OpCompositeExtract, f32_t, prev_x, prev_c, 0});
        push({(5u << 16) | OpCompositeExtract, f32_t, prev_y, prev_c, 1});
        push({(5u << 16) | OpFDiv, f32_t, cur_ndc_x, cur_x, cur_w});
        push({(5u << 16) | OpFDiv, f32_t, cur_ndc_y, cur_y, cur_w});
        push({(5u << 16) | OpFDiv, f32_t, prev_ndc_x, prev_x, prev_w});
        push({(5u << 16) | OpFDiv, f32_t, prev_ndc_y, prev_y, prev_w});
        push({(5u << 16) | OpCompositeConstruct, v2_t, cur_ndc, cur_ndc_x, cur_ndc_y});
        push({(5u << 16) | OpCompositeConstruct, v2_t, prev_ndc, prev_ndc_x, prev_ndc_y});
        push({(5u << 16) | OpFSub, v2_t, delta_ndc, cur_ndc, prev_ndc});
        push({(5u << 16) | OpVectorTimesScalar, v2_t, delta_half, delta_ndc, c_half});
        push({(4u << 16) | OpConvertUToF, f32_t, f_rw, stride});
        push({(4u << 16) | OpConvertUToF, f32_t, f_rh, rh});
        push({(6u << 16) | OpSelect, f32_t, y_sign, y_flipped, c_neg1, c_pos1});
        push({(5u << 16) | OpFMul, f32_t, f_rh_signed, f_rh, y_sign});
        push({(5u << 16) | OpCompositeConstruct, v2_t, dims, f_rw, f_rh_signed});
        push({(5u << 16) | OpFMul, v2_t, mv_px, delta_half, dims});
        push({(6u << 16) | OpExtInst, u32_t, packed, glsl_ext_id, GlslExtPackHalf2x16, mv_px});
        push({(4u << 16) | OpUConvert, u64_t, idx_u64, idx});
        push({(5u << 16) | OpShiftLeftLogical, u64_t, byte_off, idx_u64, c_shift_2_u64});
        push({(5u << 16) | OpIAdd, u64_t, addr, c_mv_bda, byte_off});
        push({(4u << 16) | OpConvertUToPtr, ptr_psb_uint, out_ptr, addr});
        push({(5u << 16) | OpStore, out_ptr, packed, MemoryAccessAligned, 4});
        push({(2u << 16) | OpBranch, done_blk});
        push({(2u << 16) | OpLabel, done_blk});
        (void)cur_xy;
        (void)prev_xy;
        result.modified = true;
    };

    for (size_t at = 5; at < word_count;) {
        if (!inserted_caps && at >= last_cap_end) {
            result.words.insert(result.words.end(), extra_caps.begin(), extra_caps.end());
            inserted_caps = true;
        }
        if (!inserted_exts && at >= last_ext_end) {
            result.words.insert(result.words.end(), extra_exts.begin(), extra_exts.end());
            inserted_exts = true;
        }
        if (!inserted_ext_imports && at >= last_ext_import_end) {
            result.words.insert(result.words.end(), extra_ext_imports.begin(),
                                extra_ext_imports.end());
            inserted_ext_imports = true;
        }
        if (!inserted_execs && at >= last_exec_end) {
            result.words.insert(result.words.end(), extra_execs.begin(), extra_execs.end());
            inserted_execs = true;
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
        if (opcode == OpEntryPoint && length >= 4 && frag_entries.count(w[2]) != 0) {
            const size_t ep_pos = result.words.size();
            result.words.insert(result.words.end(), w, w + length);
            uint32_t added = 2u;
            result.words.push_back(in_cur_var);
            result.words.push_back(in_prev_var);
            if (need_new_fc) {
                result.words.push_back(fragcoord_var);
                ++added;
            }
            result.words[ep_pos] = ((length + added) << 16) | OpEntryPoint;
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
            emit_obj_mv_store();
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

FragMipBiasRewriteResult RewriteFragMipBias(
    const uint32_t* code, size_t size_bytes, uint64_t mip_bias_bda,
    const std::vector<uint64_t>* surface_uv_bindings) {
    FragMipBiasRewriteResult result;
    if (code == nullptr || size_bytes < 20 || (size_bytes % 4) != 0 || mip_bias_bda == 0) {
        return result;
    }
    if (code[0] != kSpirvMagic || code[3] == 0) {
        return result;
    }

    const size_t word_count = size_bytes / 4;
    std::unordered_map<uint32_t, TypeDesc> types;
    std::unordered_map<uint32_t, uint32_t> value_types;
    std::unordered_map<uint32_t, uint32_t> var_sets;
    std::unordered_map<uint32_t, uint32_t> var_bindings;
    std::unordered_map<uint32_t, uint32_t> load_ptrs;
    std::unordered_map<uint32_t, uint32_t> sampled_imgs;
    std::unordered_map<uint32_t, uint32_t> copy_srcs;
    std::unordered_map<uint32_t, uint32_t> access_bases;
    std::unordered_set<uint64_t> surface_uv_set;
    if (surface_uv_bindings != nullptr) {
        surface_uv_set.insert(surface_uv_bindings->begin(), surface_uv_bindings->end());
    }
    std::unordered_map<uint32_t, size_t> func_insert_at;
    std::unordered_set<uint32_t> funcs_with_biasable;

    bool has_frag = false;
    bool has_other_stage = false;
    bool has_cap_int64 = false;
    bool has_cap_psb = false;
    bool has_ext_psb = false;
    uint32_t uint64_type = 0;
    uint32_t float32_type = 0;

    size_t last_cap_end = 5;
    size_t last_ext_end = 5;
    size_t last_anno_end = 0;
    size_t first_type_at = 0;
    size_t first_function_at = 0;
    size_t pending_line_at = 0;

    uint32_t cur_func_id = 0;
    bool in_func_entry_block = false;
    size_t cur_func_last_var_end = 0;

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
        switch (opcode) {
        case OpCapability:
            last_cap_end = at + length;
            if (length >= 2) {
                if (w[1] == CapabilityInt64) {
                    has_cap_int64 = true;
                } else if (w[1] == CapabilityPhysicalStorageBufferAddresses) {
                    has_cap_psb = true;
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
                if (w[1] == ExecutionModelFragment) {
                    has_frag = true;
                } else {
                    has_other_stage = true;
                }
            }
            break;
        case OpDecorate:
            last_anno_end = at + length;
            if (length >= 4) {
                if (w[2] == DecorationDescriptorSet) {
                    var_sets[w[1]] = w[3];
                } else if (w[2] == DecorationBinding) {
                    var_bindings[w[1]] = w[3];
                }
            }
            break;
        case OpMemberDecorate:
        case OpDecorationGroup:
        case OpGroupDecorate:
        case OpGroupMemberDecorate:
        case OpDecorateId:
        case OpDecorateString:
        case OpMemberDecorateString:
            last_anno_end = at + length;
            break;
        case OpTypeInt:
            if (first_type_at == 0) {
                first_type_at = at;
            }
            if (length >= 4) {
                types[w[1]].kind = TypeDesc::kInt;
                types[w[1]].width = w[2];
                types[w[1]].is_signed = w[3] != 0;
                if (w[2] == 64 && w[3] == 0 && uint64_type == 0) {
                    uint64_type = w[1];
                }
            }
            break;
        case OpTypeFloat:
            if (first_type_at == 0) {
                first_type_at = at;
            }
            if (length >= 3) {
                types[w[1]].kind = TypeDesc::kFloat;
                types[w[1]].width = w[2];
                if (w[2] == 32 && float32_type == 0) {
                    float32_type = w[1];
                }
            }
            break;
        case OpTypeImage:
            if (first_type_at == 0) {
                first_type_at = at;
            }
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
            if (first_type_at == 0) {
                first_type_at = at;
            }
            if (length >= 3) {
                TypeDesc& t = types[w[1]];
                t.kind = TypeDesc::kSampledImage;
                t.elem = w[2];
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
            if (cur_func_id != 0 && cur_func_last_var_end == 0) {
                in_func_entry_block = true;
                cur_func_last_var_end = at + length;
            } else {
                in_func_entry_block = false;
            }
            break;
        case OpVariable:
            if (in_func_entry_block && length >= 4 && w[3] == StorageClassFunction) {
                cur_func_last_var_end = at + length;
            }
            break;
        case OpLoad:
            if (length >= 4) {
                load_ptrs[w[2]] = w[3];
            }
            break;
        case OpSampledImage:
        case OpImage:
            if (length >= 4) {
                sampled_imgs[w[2]] = w[3];
            }
            break;
        case OpCopyObject:
            if (length >= 4) {
                copy_srcs[w[2]] = w[3];
            }
            break;
        case OpAccessChain:
        case OpInBoundsAccessChain:
            if (length >= 4) {
                access_bases[w[2]] = w[3];
            }
            break;
        default:
            if (first_type_at == 0 && opcode >= OpTypeVoid && opcode <= OpTypeFunction) {
                first_type_at = at;
            }
            break;
        }
        if (length >= 3 && HasResultTypeAndId(opcode)) {
            value_types[w[2]] = w[1];
        }
        at += length;
    }

    if (!has_frag || has_other_stage || first_function_at == 0) {
        return result;
    }
    if (last_ext_end < last_cap_end) {
        last_ext_end = last_cap_end;
    }
    if (last_anno_end == 0) {
        last_anno_end = first_type_at != 0 ? first_type_at : first_function_at;
    }

    const auto resolve_mip_bkey = [&](uint32_t id, uint64_t* out_bkey) -> bool {
        for (int hop = 0; hop < 32 && id != 0; ++hop) {
            if (const auto it = sampled_imgs.find(id); it != sampled_imgs.end()) {
                id = it->second;
            } else if (const auto it = copy_srcs.find(id); it != copy_srcs.end()) {
                id = it->second;
            } else if (const auto it = load_ptrs.find(id); it != load_ptrs.end()) {
                id = it->second;
            } else if (const auto it = access_bases.find(id); it != access_bases.end()) {
                id = it->second;
            } else {
                const auto sit = var_sets.find(id);
                const auto bit = var_bindings.find(id);
                if (sit == var_sets.end() && bit == var_bindings.end()) {
                    return false;
                }
                const uint32_t s = sit != var_sets.end() ? sit->second : 0u;
                const uint32_t b = bit != var_bindings.end() ? bit->second : 0u;
                *out_bkey = (static_cast<uint64_t>(s) << 32) | b;
                return true;
            }
        }
        return false;
    };

    const auto is_biasable = [&](uint32_t operand_id) -> bool {
        if (surface_uv_bindings != nullptr) {
            uint64_t bkey = 0;
            if (!resolve_mip_bkey(operand_id, &bkey) || surface_uv_set.count(bkey) == 0) {
                return false;
            }
        }
        const auto vit = value_types.find(operand_id);
        if (vit == value_types.end()) {
            return false;
        }
        uint32_t tid = vit->second;
        const auto tit = types.find(tid);
        if (tit == types.end()) {
            return false;
        }
        if (tit->second.kind == TypeDesc::kSampledImage) {
            tid = tit->second.elem;
        }
        const auto iit = types.find(tid);
        if (iit == types.end() || iit->second.kind != TypeDesc::kImage) {
            return false;
        }
        const TypeDesc& img = iit->second;
        if (img.depth == 1 || img.ms || img.dim == 5 || img.dim == 6 || img.dim == 7) {
            return false;
        }
        const auto eit = types.find(img.elem);
        return eit != types.end() && eit->second.kind == TypeDesc::kFloat;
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
        } else if (cur_func_id != 0 && func_insert_at.count(cur_func_id) != 0 &&
                   IsSampleImplicitOpcode(opcode) && length >= 5 && is_biasable(w[3])) {
            funcs_with_biasable.insert(cur_func_id);
        }
        at += length;
    }

    if (funcs_with_biasable.empty()) {
        return result;
    }

    uint32_t next_id = code[3];
    const bool emit_u64 = (uint64_type == 0);
    if (emit_u64) {
        uint64_type = next_id++;
    }
    const bool emit_f32 = (float32_type == 0);
    if (emit_f32) {
        float32_type = next_id++;
    }
    const uint32_t const_u64_bda = next_id++;
    const uint32_t ptr_psb_f32 = next_id++;

    result.words.reserve(word_count + 64);
    result.words.insert(result.words.end(), code, code + 5);

    result.words.insert(result.words.end(), code + 5, code + last_cap_end);
    if (!has_cap_int64) {
        result.words.push_back((2u << 16) | OpCapability);
        result.words.push_back(CapabilityInt64);
    }
    if (!has_cap_psb) {
        result.words.push_back((2u << 16) | OpCapability);
        result.words.push_back(CapabilityPhysicalStorageBufferAddresses);
    }

    result.words.insert(result.words.end(), code + last_cap_end, code + last_ext_end);
    if (!has_ext_psb) {
        const size_t ext_pos = result.words.size();
        result.words.push_back(0);
        AppendSpirvString(result.words, "SPV_KHR_physical_storage_buffer");
        const uint32_t ext_len = static_cast<uint32_t>(result.words.size() - ext_pos);
        result.words[ext_pos] = (ext_len << 16) | OpExtension;
    }

    for (size_t at = last_ext_end; at < last_anno_end;) {
        const uint32_t head = code[at];
        const uint32_t length = head >> 16;
        const uint32_t opcode = head & 0xffffu;
        const uint32_t* w = &code[at];
        if (opcode == OpMemoryModel && length >= 3) {
            result.words.insert(result.words.end(), w, w + length);
            if (w[1] == AddressingModelLogical) {
                result.words[result.words.size() - length + 1] =
                    AddressingModelPhysicalStorageBuffer64;
            }
        } else {
            result.words.insert(result.words.end(), w, w + length);
        }
        at += length;
    }

    result.words.insert(result.words.end(), code + last_anno_end, code + first_function_at);

    if (emit_u64) {
        result.words.push_back((4u << 16) | OpTypeInt);
        result.words.push_back(uint64_type);
        result.words.push_back(64u);
        result.words.push_back(0u);
    }
    if (emit_f32) {
        result.words.push_back((3u << 16) | OpTypeFloat);
        result.words.push_back(float32_type);
        result.words.push_back(32u);
    }
    result.words.push_back((5u << 16) | OpConstant);
    result.words.push_back(uint64_type);
    result.words.push_back(const_u64_bda);
    result.words.push_back(static_cast<uint32_t>(mip_bias_bda & 0xffffffffu));
    result.words.push_back(static_cast<uint32_t>(mip_bias_bda >> 32));

    result.words.push_back((4u << 16) | OpTypePointer);
    result.words.push_back(ptr_psb_f32);
    result.words.push_back(StorageClassPhysicalStorageBuffer);
    result.words.push_back(float32_type);

    cur_func_id = 0;
    uint32_t func_bias_id = 0;
    for (size_t at = first_function_at; at < word_count;) {
        const uint32_t head = code[at];
        const uint32_t length = head >> 16;
        const uint32_t opcode = head & 0xffffu;
        const uint32_t* w = &code[at];

        if (opcode == OpFunction && length >= 3) {
            cur_func_id = w[2];
            func_bias_id = 0;
        } else if (opcode == OpFunctionEnd) {
            cur_func_id = 0;
            func_bias_id = 0;
        }

        if (cur_func_id != 0 && funcs_with_biasable.count(cur_func_id) != 0) {
            const auto ins_it = func_insert_at.find(cur_func_id);
            if (ins_it != func_insert_at.end() && at == ins_it->second) {
                const uint32_t ptr_id = next_id++;
                result.words.push_back((4u << 16) | OpConvertUToPtr);
                result.words.push_back(ptr_psb_f32);
                result.words.push_back(ptr_id);
                result.words.push_back(const_u64_bda);

                func_bias_id = next_id++;
                result.words.push_back((6u << 16) | OpLoad);
                result.words.push_back(float32_type);
                result.words.push_back(func_bias_id);
                result.words.push_back(ptr_id);
                result.words.push_back(MemoryAccessAligned);
                result.words.push_back(4u);
            }
        }

        if (func_bias_id != 0 && IsSampleImplicitOpcode(opcode) && length >= 5 &&
            is_biasable(w[3])) {
            EmitBiasedSampleInstruction(result.words, w, length, w[4], float32_type, func_bias_id,
                                        &next_id);
            ++result.patched_samples;
            result.modified = true;
            at += length;
            continue;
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


PreRastObjectMvRewriteResult RewritePreRastKinematicHistoryMv(
    const uint32_t* code, size_t size_bytes, uint32_t ubo_set, uint32_t ubo_binding,
    uint32_t cur_byte_offset, bool transposed, uint64_t kinematic_table_bda,
    bool has_bone_palette, uint32_t bone_set, uint32_t bone_binding,
    uint32_t bone_byte_offset, uint32_t bone_stride, bool require_bone_motion) {
    PreRastObjectMvRewriteResult result;
    if (code == nullptr || size_bytes < 20 || (size_bytes % 4) != 0 ||
        kinematic_table_bda == 0 || (cur_byte_offset % 16) != 0) {
        return result;
    }
    if (code[0] != kSpirvMagic || code[3] == 0) {
        return result;
    }

    struct KTypeInfo {
        uint32_t opcode = 0;
        uint32_t elem = 0;
        uint32_t count = 0;
        uint32_t width = 0;
        uint32_t storage = 0;
        bool is_signed = false;
    };
    struct KStructInfo {
        std::vector<uint32_t> members;
        std::unordered_map<uint32_t, uint32_t> member_offsets;
        std::unordered_map<uint32_t, uint32_t> member_locs;
        uint32_t builtin_pos_member = UINT32_MAX;
    };
    struct KGlobalVar {
        uint32_t var_id = 0;
        uint32_t ptr_type = 0;
        uint32_t storage = 0;
    };

    const size_t word_count = size_bytes / 4;
    std::unordered_map<uint32_t, KTypeInfo> types;
    std::unordered_map<uint32_t, KStructInfo> structs;
    std::unordered_map<uint32_t, uint32_t> var_sets;
    std::unordered_map<uint32_t, uint32_t> var_bindings;
    std::unordered_map<uint32_t, uint32_t> var_locs;
    std::unordered_set<uint32_t> builtin_pos_vars;
    std::unordered_set<uint32_t> builtin_any_vars;
    std::unordered_set<uint32_t> vert_entries;
    std::vector<KGlobalVar> global_vars;
    std::unordered_map<uint32_t, uint32_t> uint_consts;

    bool has_cap_int64 = false;
    bool has_cap_psb = false;
    bool has_ext_psb = false;
    uint32_t glsl_ext_id = 0;
    uint32_t float32_type = 0;
    uint32_t uint32_type = 0;
    uint32_t uint64_type = 0;
    uint32_t bool_type = 0;
    uint32_t vec4_type = 0;
    uint32_t uvec4_type = 0;
    uint32_t mat4_type = 0;
    uint32_t ptr_out_vec4 = 0;
    uint32_t ptr_uniform_vec4 = 0;
    uint32_t ptr_uniform_mat4 = 0;
    uint32_t ptr_psb_uvec4 = 0;
    uint32_t ptr_psb_vec4 = 0;

    size_t last_cap_end = 5;
    size_t last_ext_end = 5;
    size_t last_ext_import_end = 5;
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
                if (pending_line_at == 0) pending_line_at = at;
            } else if (opcode == OpFunction) {
                first_function_at = pending_line_at != 0 ? pending_line_at : at;
            } else {
                pending_line_at = 0;
            }
        }
        if (first_type_at == 0 && opcode >= OpTypeVoid && opcode <= OpTypeFunction) {
            first_type_at = at;
        }

        if (opcode == OpCapability && length >= 2) {
            last_cap_end = at + length;
            if (w[1] == CapabilityInt64) has_cap_int64 = true;
            else if (w[1] == CapabilityPhysicalStorageBufferAddresses) has_cap_psb = true;
        } else if (opcode == OpExtension) {
            last_ext_end = at + length;
            if (ExtensionEquals(w, length, "SPV_KHR_physical_storage_buffer")) {
                has_ext_psb = true;
            }
        } else if (opcode == OpExtInstImport && length >= 3) {
            last_ext_import_end = at + length;
            const char* name = reinterpret_cast<const char*>(&w[2]);
            const size_t max_chars = (length - 2) * 4;
            if (std::strncmp(name, "GLSL.std.450", max_chars) == 0) {
                glsl_ext_id = w[1];
            }
        } else if (opcode == OpEntryPoint && length >= 4 && w[1] == ExecutionModelVertex) {
            vert_entries.insert(w[2]);
        } else if (opcode == OpDecorate || opcode == OpMemberDecorate ||
                   opcode == OpDecorationGroup || opcode == OpGroupDecorate ||
                   opcode == OpGroupMemberDecorate || opcode == OpDecorateId ||
                   opcode == OpDecorateString || opcode == OpMemberDecorateString) {
            last_anno_end = at + length;
            if (opcode == OpDecorate && length >= 4) {
                if (w[2] == DecorationDescriptorSet) var_sets[w[1]] = w[3];
                else if (w[2] == DecorationBinding) var_bindings[w[1]] = w[3];
                else if (w[2] == DecorationLocation) var_locs[w[1]] = w[3];
                else if (w[2] == DecorationBuiltIn) {
                    builtin_any_vars.insert(w[1]);
                    if (w[3] == BuiltInPosition) builtin_pos_vars.insert(w[1]);
                }
            } else if (opcode == OpMemberDecorate && length >= 5) {
                if (w[3] == DecorationOffset) structs[w[1]].member_offsets[w[2]] = w[4];
                else if (w[3] == DecorationLocation) structs[w[1]].member_locs[w[2]] = w[4];
                else if (w[3] == DecorationBuiltIn && w[4] == BuiltInPosition) {
                    structs[w[1]].builtin_pos_member = w[2];
                }
            }
        } else if (opcode == OpTypeBool && length >= 2) {
            bool_type = w[1];
            types[w[1]] = {OpTypeBool, 0, 0, 0, 0, false};
        } else if (opcode == OpTypeFloat && length >= 3) {
            types[w[1]] = {OpTypeFloat, 0, 0, w[2], 0, false};
            if (w[2] == 32 && float32_type == 0) float32_type = w[1];
        } else if (opcode == OpTypeInt && length >= 4) {
            types[w[1]] = {OpTypeInt, 0, 0, w[2], 0, w[3] != 0};
            if (w[2] == 32 && w[3] == 0 && uint32_type == 0) uint32_type = w[1];
            else if (w[2] == 64 && w[3] == 0 && uint64_type == 0) uint64_type = w[1];
        } else if (opcode == OpTypeVector && length >= 4) {
            types[w[1]] = {OpTypeVector, w[2], w[3], 0, 0, false};
            if (w[2] == float32_type && w[3] == 4 && vec4_type == 0) vec4_type = w[1];
            else if (w[2] == uint32_type && w[3] == 4 && uvec4_type == 0) uvec4_type = w[1];
        } else if (opcode == OpTypeMatrix && length >= 4) {
            types[w[1]] = {OpTypeMatrix, w[2], w[3], 0, 0, false};
            if (w[2] == vec4_type && w[3] == 4 && mat4_type == 0) mat4_type = w[1];
        } else if (opcode == OpTypeArray && length >= 4) {
            types[w[1]] = {OpTypeArray, w[2], w[3], 0, 0, false};
        } else if (opcode == OpTypeStruct && length >= 2) {
            structs[w[1]].members.assign(w + 2, w + length);
        } else if (opcode == OpTypePointer && length >= 4) {
            types[w[1]] = {OpTypePointer, w[3], 0, 0, w[2], false};
            if (w[2] == StorageClassOutput && w[3] == vec4_type && ptr_out_vec4 == 0)
                ptr_out_vec4 = w[1];
            else if (w[2] == StorageClassUniform && w[3] == vec4_type && ptr_uniform_vec4 == 0)
                ptr_uniform_vec4 = w[1];
            else if (w[2] == StorageClassUniform && w[3] == mat4_type && ptr_uniform_mat4 == 0)
                ptr_uniform_mat4 = w[1];
            else if (w[2] == StorageClassPhysicalStorageBuffer && w[3] == uvec4_type &&
                     ptr_psb_uvec4 == 0)
                ptr_psb_uvec4 = w[1];
            else if (w[2] == StorageClassPhysicalStorageBuffer && w[3] == vec4_type &&
                     ptr_psb_vec4 == 0)
                ptr_psb_vec4 = w[1];
        } else if (opcode == OpConstant && length >= 4) {
            if (w[1] == uint32_type) uint_consts.try_emplace(w[3], w[2]);
        } else if (opcode == OpVariable && first_function_at == 0 && length >= 4) {
            global_vars.push_back(KGlobalVar{w[2], w[1], w[3]});
        }
        at += length;
    }

    if (vert_entries.empty() || first_function_at == 0) {
        return result;
    }
    last_ext_end = std::max(last_ext_end, last_cap_end);
    last_ext_import_end = std::max(last_ext_import_end, last_ext_end);
    if (last_anno_end == 0) {
        last_anno_end = first_type_at != 0 ? first_type_at : first_function_at;
    }

    // Locate gl_Position.
    uint32_t pos_var = 0;
    bool pos_is_member = false;
    uint32_t pos_member_idx = 0;
    for (const KGlobalVar& gv : global_vars) {
        if (gv.storage != StorageClassOutput) continue;
        if (builtin_pos_vars.count(gv.var_id) != 0) {
            pos_var = gv.var_id;
            break;
        }
        const auto pt_it = types.find(gv.ptr_type);
        if (pt_it == types.end()) continue;
        const auto st_it = structs.find(pt_it->second.elem);
        if (st_it != structs.end() && st_it->second.builtin_pos_member != UINT32_MAX) {
            pos_var = gv.var_id;
            pos_is_member = true;
            pos_member_idx = st_it->second.builtin_pos_member;
            break;
        }
    }
    if (pos_var == 0) return result;

    // Locate camera/MVP UBO at (ubo_set, ubo_binding).
    auto find_ubo = [&](uint32_t wset, uint32_t wbind, uint32_t* out_st) -> uint32_t {
        for (const KGlobalVar& gv : global_vars) {
            if (gv.storage != StorageClassUniform) continue;
            const uint32_t s = var_sets.count(gv.var_id) ? var_sets[gv.var_id] : 0u;
            const uint32_t b = var_bindings.count(gv.var_id) ? var_bindings[gv.var_id] : 0u;
            if (s == wset && b == wbind) {
                const auto pt_it = types.find(gv.ptr_type);
                if (pt_it != types.end() && structs.count(pt_it->second.elem) != 0) {
                    *out_st = pt_it->second.elem;
                    return gv.var_id;
                }
            }
        }
        return 0;
    };

    uint32_t ubo_struct_type = 0;
    const uint32_t ubo_var = find_ubo(ubo_set, ubo_binding, &ubo_struct_type);
    if (ubo_var == 0) return result;

    const KStructInfo& ubo_st = structs[ubo_struct_type];
    bool ubo_is_vec4_array = false;
    bool ubo_is_mat4_array = false;
    uint32_t cur_mat_member = UINT32_MAX;
    if (!ubo_st.members.empty()) {
        const auto m0_it = types.find(ubo_st.members[0]);
        const auto off0_it = ubo_st.member_offsets.find(0);
        if (m0_it != types.end() && m0_it->second.opcode == OpTypeArray &&
            (off0_it == ubo_st.member_offsets.end() || off0_it->second == 0)) {
            if (m0_it->second.elem == vec4_type) {
                ubo_is_vec4_array = true;
            } else if (m0_it->second.elem == mat4_type && (cur_byte_offset % 64) == 0) {
                ubo_is_mat4_array = true;
            }
        }
    }
    if (!ubo_is_vec4_array && !ubo_is_mat4_array) {
        for (uint32_t m = 0; m < ubo_st.members.size(); ++m) {
            const auto oit = ubo_st.member_offsets.find(m);
            const auto tit = types.find(ubo_st.members[m]);
            if (oit != ubo_st.member_offsets.end() && tit != types.end() &&
                tit->second.opcode == OpTypeMatrix && tit->second.count == 4 &&
                oit->second == cur_byte_offset) {
                cur_mat_member = m;
                break;
            }
        }
        if (cur_mat_member == UINT32_MAX) return result;
    }

    // Optional bone palette UBO + integer bone-index vertex input discovery.
    uint32_t bone_ubo_struct = 0;
    uint32_t bone_ubo_var = has_bone_palette ? find_ubo(bone_set, bone_binding, &bone_ubo_struct) : 0u;
    bool bone_is_vec4_array = false;
    bool bone_is_mat4_array = false;
    uint32_t bone_idx_in_var = 0;
    uint32_t bone_idx_in_type = 0;
    bool bone_idx_is_vec = false;
    bool bone_idx_is_signed = false;
    if (bone_ubo_var != 0 && bone_stride >= 64) {
        const KStructInfo& bst = structs[bone_ubo_struct];
        if (!bst.members.empty()) {
            const auto bm0 = types.find(bst.members[0]);
            if (bm0 != types.end() && bm0->second.opcode == OpTypeArray) {
                if (bm0->second.elem == vec4_type) bone_is_vec4_array = true;
                else if (bm0->second.elem == mat4_type) bone_is_mat4_array = true;
            }
        }
        for (const KGlobalVar& gv : global_vars) {
            if (gv.storage != StorageClassInput || builtin_any_vars.count(gv.var_id) != 0) continue;
            const auto ptit = types.find(gv.ptr_type);
            if (ptit == types.end()) continue;
            const auto vtit = types.find(ptit->second.elem);
            if (vtit == types.end()) continue;
            if (vtit->second.opcode == OpTypeInt && vtit->second.width == 32) {
                bone_idx_in_var = gv.var_id;
                bone_idx_in_type = ptit->second.elem;
                bone_idx_is_vec = false;
                bone_idx_is_signed = vtit->second.is_signed;
                break;
            }
            if (vtit->second.opcode == OpTypeVector) {
                const auto etit = types.find(vtit->second.elem);
                if (etit != types.end() && etit->second.opcode == OpTypeInt &&
                    etit->second.width == 32) {
                    bone_idx_in_var = gv.var_id;
                    bone_idx_in_type = ptit->second.elem;
                    bone_idx_is_vec = true;
                    bone_idx_is_signed = etit->second.is_signed;
                    break;
                }
            }
        }
        if ((!bone_is_vec4_array && !bone_is_mat4_array) || bone_idx_in_var == 0) {
            bone_ubo_var = 0;
        }
    } else {
        bone_ubo_var = 0;
    }

    if (require_bone_motion && bone_ubo_var == 0) {
        return result;
    }

    int32_t max_loc = -1;
    for (const KGlobalVar& gv : global_vars) {
        if (gv.storage != StorageClassOutput) continue;
        if (const auto lit = var_locs.find(gv.var_id); lit != var_locs.end()) {
            max_loc = std::max(max_loc, static_cast<int32_t>(lit->second) + 1);
        }
        const auto pt_it = types.find(gv.ptr_type);
        if (pt_it != types.end()) {
            const auto st_it = structs.find(pt_it->second.elem);
            if (st_it != structs.end()) {
                for (const auto& [m, loc] : st_it->second.member_locs) {
                    (void)m;
                    max_loc = std::max(max_loc, static_cast<int32_t>(loc) + 1);
                }
            }
        }
    }
    const uint32_t loc_cur = static_cast<uint32_t>(max_loc + 1);
    const uint32_t loc_prev = static_cast<uint32_t>(max_loc + 2);
    if (loc_prev >= 30u) return result;
    result.loc_cur_clip = loc_cur;
    result.loc_prev_clip = loc_prev;

    uint32_t next_id = code[3];
    auto alloc_id = [&]() { return next_id++; };

    std::vector<uint32_t> extra_ext_imports;
    if (glsl_ext_id == 0) {
        glsl_ext_id = alloc_id();
        extra_ext_imports.push_back((6u << 16) | OpExtInstImport);
        extra_ext_imports.push_back(glsl_ext_id);
        uint32_t name_words[4]{};
        std::memcpy(name_words, "GLSL.std.450", 13);
        for (uint32_t nw : name_words) extra_ext_imports.push_back(nw);
    }

    std::vector<uint32_t> extra_annos;
    std::vector<uint32_t> extra_types;

    auto ensure_bool = [&]() -> uint32_t {
        if (bool_type == 0) {
            bool_type = alloc_id();
            extra_types.push_back((2u << 16) | OpTypeBool);
            extra_types.push_back(bool_type);
        }
        return bool_type;
    };
    auto ensure_f32 = [&]() -> uint32_t {
        if (float32_type == 0) {
            float32_type = alloc_id();
            extra_types.push_back((3u << 16) | OpTypeFloat);
            extra_types.push_back(float32_type);
            extra_types.push_back(32);
        }
        return float32_type;
    };
    auto ensure_u32 = [&]() -> uint32_t {
        if (uint32_type == 0) {
            uint32_type = alloc_id();
            extra_types.push_back((4u << 16) | OpTypeInt);
            extra_types.push_back(uint32_type);
            extra_types.push_back(32);
            extra_types.push_back(0);
        }
        return uint32_type;
    };
    auto ensure_u64 = [&]() -> uint32_t {
        if (uint64_type == 0) {
            uint64_type = alloc_id();
            extra_types.push_back((4u << 16) | OpTypeInt);
            extra_types.push_back(uint64_type);
            extra_types.push_back(64);
            extra_types.push_back(0);
        }
        return uint64_type;
    };
    auto ensure_v4 = [&]() -> uint32_t {
        const uint32_t f32 = ensure_f32();
        if (vec4_type == 0) {
            vec4_type = alloc_id();
            extra_types.push_back((4u << 16) | OpTypeVector);
            extra_types.push_back(vec4_type);
            extra_types.push_back(f32);
            extra_types.push_back(4);
        }
        return vec4_type;
    };
    auto ensure_uv4 = [&]() -> uint32_t {
        const uint32_t u32 = ensure_u32();
        if (uvec4_type == 0) {
            uvec4_type = alloc_id();
            extra_types.push_back((4u << 16) | OpTypeVector);
            extra_types.push_back(uvec4_type);
            extra_types.push_back(u32);
            extra_types.push_back(4);
        }
        return uvec4_type;
    };
    auto ensure_m4 = [&]() -> uint32_t {
        const uint32_t v4 = ensure_v4();
        if (mat4_type == 0) {
            mat4_type = alloc_id();
            extra_types.push_back((4u << 16) | OpTypeMatrix);
            extra_types.push_back(mat4_type);
            extra_types.push_back(v4);
            extra_types.push_back(4);
        }
        return mat4_type;
    };
    auto ensure_u32_const = [&](uint32_t val) -> uint32_t {
        const auto it = uint_consts.find(val);
        if (it != uint_consts.end()) return it->second;
        const uint32_t u32 = ensure_u32();
        const uint32_t id = alloc_id();
        extra_types.push_back((4u << 16) | OpConstant);
        extra_types.push_back(u32);
        extra_types.push_back(id);
        extra_types.push_back(val);
        uint_consts[val] = id;
        return id;
    };
    auto make_u64_const = [&](uint64_t val) -> uint32_t {
        const uint32_t u64 = ensure_u64();
        const uint32_t id = alloc_id();
        extra_types.push_back((5u << 16) | OpConstant);
        extra_types.push_back(u64);
        extra_types.push_back(id);
        extra_types.push_back(static_cast<uint32_t>(val & 0xffffffffull));
        extra_types.push_back(static_cast<uint32_t>(val >> 32));
        return id;
    };

    const uint32_t bool_t = ensure_bool();
    const uint32_t f32_t = ensure_f32();
    const uint32_t u32_t = ensure_u32();
    const uint32_t u64_t = ensure_u64();
    const uint32_t v4_t = ensure_v4();
    const uint32_t uv4_t = ensure_uv4();
    const uint32_t m4_t = ensure_m4();

    if (ptr_out_vec4 == 0) {
        ptr_out_vec4 = alloc_id();
        extra_types.push_back((4u << 16) | OpTypePointer);
        extra_types.push_back(ptr_out_vec4);
        extra_types.push_back(StorageClassOutput);
        extra_types.push_back(v4_t);
    }
    if ((ubo_is_vec4_array || bone_is_vec4_array) && ptr_uniform_vec4 == 0) {
        ptr_uniform_vec4 = alloc_id();
        extra_types.push_back((4u << 16) | OpTypePointer);
        extra_types.push_back(ptr_uniform_vec4);
        extra_types.push_back(StorageClassUniform);
        extra_types.push_back(v4_t);
    }
    if ((!ubo_is_vec4_array || bone_is_mat4_array) && ptr_uniform_mat4 == 0) {
        ptr_uniform_mat4 = alloc_id();
        extra_types.push_back((4u << 16) | OpTypePointer);
        extra_types.push_back(ptr_uniform_mat4);
        extra_types.push_back(StorageClassUniform);
        extra_types.push_back(m4_t);
    }
    if (ptr_psb_uvec4 == 0) {
        ptr_psb_uvec4 = alloc_id();
        extra_types.push_back((4u << 16) | OpTypePointer);
        extra_types.push_back(ptr_psb_uvec4);
        extra_types.push_back(StorageClassPhysicalStorageBuffer);
        extra_types.push_back(uv4_t);
    }
    if (ptr_psb_vec4 == 0) {
        ptr_psb_vec4 = alloc_id();
        extra_types.push_back((4u << 16) | OpTypePointer);
        extra_types.push_back(ptr_psb_vec4);
        extra_types.push_back(StorageClassPhysicalStorageBuffer);
        extra_types.push_back(v4_t);
    }

    const uint32_t c_0 = ensure_u32_const(0u);
    const uint32_t c_1 = ensure_u32_const(1u);
    const uint32_t c_2 = ensure_u32_const(2u);
    const uint32_t c_3 = ensure_u32_const(3u);
    const uint32_t c_4 = ensure_u32_const(4u);
    const uint32_t c_32 = ensure_u32_const(32u);
    const uint32_t c_64 = ensure_u32_const(64u);
    const uint32_t c_pos_idx = pos_is_member ? ensure_u32_const(pos_member_idx) : 0u;
    uint32_t c_cur_idx[4]{};
    if (ubo_is_vec4_array) {
        const uint32_t base = cur_byte_offset / 16u;
        for (uint32_t k = 0; k < 4; ++k) c_cur_idx[k] = ensure_u32_const(base + k);
    } else if (ubo_is_mat4_array) {
        c_cur_idx[0] = ensure_u32_const(cur_byte_offset / 64u);
    } else {
        c_cur_idx[0] = ensure_u32_const(cur_mat_member);
    }
    const uint32_t c_bone_base_v4 = ensure_u32_const(bone_byte_offset / 16u);
    const uint32_t c_bone_stride_v4 = ensure_u32_const(std::max<uint32_t>(bone_stride / 16u, 4u));

    const uint32_t c_table_bda = make_u64_const(kinematic_table_bda);
    const uint32_t c_entries_bda = make_u64_const(kinematic_table_bda + 16ull);
    const uint32_t c_bones_bda = make_u64_const(kinematic_table_bda + 16ull + 64ull * 80ull);
    const uint32_t c_80_u64 = make_u64_const(80ull);
    const uint32_t c_16_u64 = make_u64_const(16ull);
    const uint32_t c_32_u64 = make_u64_const(32ull);
    const uint32_t c_48_u64 = make_u64_const(48ull);
    const uint32_t c_64_u64 = make_u64_const(64ull);
    const uint32_t c_fnv_init = make_u64_const(0xcbf29ce484222325ull);
    const uint32_t c_fnv_prime = make_u64_const(0x100000001b3ull);

    const uint32_t c_eps = alloc_id();
    {
        uint32_t eps_bits = 0;
        const float eps = 1e-12f;
        std::memcpy(&eps_bits, &eps, 4);
        extra_types.push_back((4u << 16) | OpConstant);
        extra_types.push_back(f32_t);
        extra_types.push_back(c_eps);
        extra_types.push_back(eps_bits);
    }
    const uint32_t c_fzero = alloc_id();
    extra_types.push_back((4u << 16) | OpConstant);
    extra_types.push_back(f32_t);
    extra_types.push_back(c_fzero);
    extra_types.push_back(0u);
    const uint32_t c_zero_v4 = alloc_id();
    extra_types.push_back((7u << 16) | OpConstantComposite);
    extra_types.push_back(v4_t);
    extra_types.push_back(c_zero_v4);
    extra_types.push_back(c_fzero);
    extra_types.push_back(c_fzero);
    extra_types.push_back(c_fzero);
    extra_types.push_back(c_fzero);

    const uint32_t out_cur_var = alloc_id();
    extra_types.push_back((4u << 16) | OpVariable);
    extra_types.push_back(ptr_out_vec4);
    extra_types.push_back(out_cur_var);
    extra_types.push_back(StorageClassOutput);
    extra_annos.push_back((4u << 16) | OpDecorate);
    extra_annos.push_back(out_cur_var);
    extra_annos.push_back(DecorationLocation);
    extra_annos.push_back(loc_cur);

    const uint32_t out_prev_var = alloc_id();
    extra_types.push_back((4u << 16) | OpVariable);
    extra_types.push_back(ptr_out_vec4);
    extra_types.push_back(out_prev_var);
    extra_types.push_back(StorageClassOutput);
    extra_annos.push_back((4u << 16) | OpDecorate);
    extra_annos.push_back(out_prev_var);
    extra_annos.push_back(DecorationLocation);
    extra_annos.push_back(loc_prev);

    result.words.reserve(word_count + 480);
    result.words.insert(result.words.end(), code, code + 5);
    result.words.insert(result.words.end(), code + 5, code + last_cap_end);
    if (!has_cap_int64) {
        result.words.push_back((2u << 16) | OpCapability);
        result.words.push_back(CapabilityInt64);
    }
    if (!has_cap_psb) {
        result.words.push_back((2u << 16) | OpCapability);
        result.words.push_back(CapabilityPhysicalStorageBufferAddresses);
    }
    result.words.insert(result.words.end(), code + last_cap_end, code + last_ext_end);
    if (!has_ext_psb) {
        const size_t ext_pos = result.words.size();
        result.words.push_back(0);
        AppendSpirvString(result.words, "SPV_KHR_physical_storage_buffer");
        const uint32_t ext_len = static_cast<uint32_t>(result.words.size() - ext_pos);
        result.words[ext_pos] = (ext_len << 16) | OpExtension;
    }
    result.words.insert(result.words.end(), code + last_ext_end, code + last_ext_import_end);
    result.words.insert(result.words.end(), extra_ext_imports.begin(), extra_ext_imports.end());

    for (size_t at = last_ext_import_end; at < last_anno_end;) {
        const uint32_t head = code[at];
        const uint32_t length = head >> 16;
        const uint32_t opcode = head & 0xffffu;
        const uint32_t* w = &code[at];
        if (opcode == OpMemoryModel && length >= 3) {
            result.words.insert(result.words.end(), w, w + length);
            if (w[1] == AddressingModelLogical) {
                result.words[result.words.size() - length + 1] =
                    AddressingModelPhysicalStorageBuffer64;
            }
        } else if (opcode == OpEntryPoint && length >= 4 && w[1] == ExecutionModelVertex) {
            result.words.push_back(((length + 2u) << 16) | OpEntryPoint);
            result.words.insert(result.words.end(), w + 1, w + length);
            result.words.push_back(out_cur_var);
            result.words.push_back(out_prev_var);
        } else {
            result.words.insert(result.words.end(), w, w + length);
        }
        at += length;
    }

    result.words.insert(result.words.end(), extra_annos.begin(), extra_annos.end());
    result.words.insert(result.words.end(), code + last_anno_end, code + first_function_at);
    result.words.insert(result.words.end(), extra_types.begin(), extra_types.end());

    auto emit_kinematic_mv = [&](uint32_t entry_pre_blk) {
        auto push = [&](std::initializer_list<uint32_t> inst) {
            result.words.insert(result.words.end(), inst.begin(), inst.end());
        };
        uint32_t pos_ptr = pos_var;
        if (pos_is_member) {
            pos_ptr = alloc_id();
            push({(5u << 16) | OpAccessChain, ptr_out_vec4, pos_ptr, pos_var, c_pos_idx});
        }
        const uint32_t cur_clip = alloc_id();
        push({(4u << 16) | OpLoad, v4_t, cur_clip, pos_ptr});
        push({(3u << 16) | OpStore, out_cur_var, cur_clip});
        push({(3u << 16) | OpStore, out_prev_var, c_zero_v4});

        // Load M_cur (4 vec4 columns) and compute its 16-word FNV-1a 64-bit hash.
        uint32_t raw_cols[4]{};
        uint32_t m_cur = 0;
        if (ubo_is_vec4_array) {
            for (uint32_t k = 0; k < 4; ++k) {
                const uint32_t p = alloc_id();
                raw_cols[k] = alloc_id();
                push({(6u << 16) | OpAccessChain, ptr_uniform_vec4, p, ubo_var, c_0, c_cur_idx[k]});
                push({(4u << 16) | OpLoad, v4_t, raw_cols[k], p});
            }
            const uint32_t raw_m = alloc_id();
            push({(7u << 16) | OpCompositeConstruct, m4_t, raw_m, raw_cols[0], raw_cols[1],
                  raw_cols[2], raw_cols[3]});
            m_cur = raw_m;
        } else {
            const uint32_t p = alloc_id();
            const uint32_t raw_m = alloc_id();
            if (ubo_is_mat4_array) {
                push({(6u << 16) | OpAccessChain, ptr_uniform_mat4, p, ubo_var, c_0, c_cur_idx[0]});
            } else {
                push({(5u << 16) | OpAccessChain, ptr_uniform_mat4, p, ubo_var, c_cur_idx[0]});
            }
            push({(4u << 16) | OpLoad, m4_t, raw_m, p});
            for (uint32_t k = 0; k < 4; ++k) {
                raw_cols[k] = alloc_id();
                push({(5u << 16) | OpCompositeExtract, v4_t, raw_cols[k], raw_m, k});
            }
            m_cur = raw_m;
        }
        if (transposed) {
            const uint32_t tm = alloc_id();
            push({(4u << 16) | OpTranspose, m4_t, tm, m_cur});
            m_cur = tm;
        }

        uint32_t h_id = c_fnv_init;
        for (uint32_t k = 0; k < 4; ++k) {
            const uint32_t ucol = alloc_id();
            push({(4u << 16) | OpBitcast, uv4_t, ucol, raw_cols[k]});
            for (uint32_t c = 0; c < 4; ++c) {
                const uint32_t w32 = alloc_id();
                const uint32_t w64 = alloc_id();
                const uint32_t xid = alloc_id();
                const uint32_t mid = alloc_id();
                push({(5u << 16) | OpCompositeExtract, u32_t, w32, ucol, c});
                push({(4u << 16) | OpUConvert, u64_t, w64, w32});
                push({(5u << 16) | OpBitwiseXor, u64_t, xid, h_id, w64});
                push({(5u << 16) | OpIMul, u64_t, mid, xid, c_fnv_prime});
                h_id = mid;
            }
        }

        // Read header count at kinematic_table_bda.
        const uint32_t hdr_ptr = alloc_id();
        const uint32_t hdr_val = alloc_id();
        const uint32_t raw_cnt = alloc_id();
        const uint32_t cnt_clamped = alloc_id();
        push({(4u << 16) | OpConvertUToPtr, ptr_psb_uvec4, hdr_ptr, c_table_bda});
        push({(6u << 16) | OpLoad, uv4_t, hdr_val, hdr_ptr, MemoryAccessAligned, 16u});
        push({(5u << 16) | OpCompositeExtract, u32_t, raw_cnt, hdr_val, 0u});
        push({(7u << 16) | OpExtInst, u32_t, cnt_clamped, glsl_ext_id, 39u /*UMin*/, raw_cnt, c_64});

        const uint32_t loop_hdr = alloc_id();
        const uint32_t loop_body = alloc_id();
        const uint32_t match_blk = alloc_id();
        const uint32_t inv_blk = alloc_id();
        const uint32_t sel_merge = alloc_id();
        const uint32_t loop_cont = alloc_id();
        const uint32_t loop_exit = alloc_id();
        const uint32_t i_phi = alloc_id();
        const uint32_t i_next = alloc_id();

        push({(2u << 16) | OpBranch, loop_hdr});
        push({(2u << 16) | OpLabel, loop_hdr});
        push({(7u << 16) | OpPhi, u32_t, i_phi, c_0, entry_pre_blk, i_next, loop_cont});
        const uint32_t cmp_loop = alloc_id();
        push({(5u << 16) | OpULessThan, bool_t, cmp_loop, i_phi, cnt_clamped});
        push({(4u << 16) | OpLoopMerge, loop_exit, loop_cont, 0u});
        push({(4u << 16) | OpBranchConditional, cmp_loop, loop_body, loop_exit});

        push({(2u << 16) | OpLabel, loop_body});
        const uint32_t i64 = alloc_id();
        const uint32_t off64 = alloc_id();
        const uint32_t entry_addr = alloc_id();
        const uint32_t meta_ptr = alloc_id();
        const uint32_t meta_val = alloc_id();
        push({(4u << 16) | OpUConvert, u64_t, i64, i_phi});
        push({(5u << 16) | OpIMul, u64_t, off64, i64, c_80_u64});
        push({(5u << 16) | OpIAdd, u64_t, entry_addr, c_entries_bda, off64});
        push({(4u << 16) | OpConvertUToPtr, ptr_psb_uvec4, meta_ptr, entry_addr});
        push({(6u << 16) | OpLoad, uv4_t, meta_val, meta_ptr, MemoryAccessAligned, 16u});

        const uint32_t h_lo = alloc_id();
        const uint32_t h_hi = alloc_id();
        const uint32_t h_lo64 = alloc_id();
        const uint32_t h_hi64 = alloc_id();
        const uint32_t c_32_shift = make_u64_const(32ull);
        const uint32_t h_hi_sh = alloc_id();
        const uint32_t entry_h = alloc_id();
        const uint32_t h_eq = alloc_id();
        push({(5u << 16) | OpCompositeExtract, u32_t, h_lo, meta_val, 0u});
        push({(5u << 16) | OpCompositeExtract, u32_t, h_hi, meta_val, 1u});
        push({(4u << 16) | OpUConvert, u64_t, h_lo64, h_lo});
        push({(4u << 16) | OpUConvert, u64_t, h_hi64, h_hi});
        push({(5u << 16) | OpShiftLeftLogical, u64_t, h_hi_sh, h_hi64, c_32_shift});
        push({(5u << 16) | OpBitwiseOr, u64_t, entry_h, h_lo64, h_hi_sh});
        push({(5u << 16) | OpIEqual, bool_t, h_eq, entry_h, h_id});

        push({(3u << 16) | OpSelectionMerge, sel_merge, 0u});
        push({(4u << 16) | OpBranchConditional, h_eq, match_blk, sel_merge});

        push({(2u << 16) | OpLabel, match_blk});
        const uint32_t col_offs[4] = {c_16_u64, c_32_u64, c_48_u64, c_64_u64};
        uint32_t pcols[4]{};
        for (uint32_t k = 0; k < 4; ++k) {
            const uint32_t ca = alloc_id();
            const uint32_t cp = alloc_id();
            pcols[k] = alloc_id();
            push({(5u << 16) | OpIAdd, u64_t, ca, entry_addr, col_offs[k]});
            push({(4u << 16) | OpConvertUToPtr, ptr_psb_vec4, cp, ca});
            push({(6u << 16) | OpLoad, v4_t, pcols[k], cp, MemoryAccessAligned, 16u});
        }
        const uint32_t m_prev = alloc_id();
        push({(7u << 16) | OpCompositeConstruct, m4_t, m_prev, pcols[0], pcols[1], pcols[2], pcols[3]});

        const uint32_t det = alloc_id();
        const uint32_t abs_det = alloc_id();
        const uint32_t det_ok = alloc_id();
        push({(6u << 16) | OpExtInst, f32_t, det, glsl_ext_id, GlslExtDeterminant, m_cur});
        push({(6u << 16) | OpExtInst, f32_t, abs_det, glsl_ext_id, GlslExtFAbs, det});
        push({(5u << 16) | OpFOrdGreaterThan, bool_t, det_ok, abs_det, c_eps});

        const uint32_t match_done = alloc_id();
        push({(3u << 16) | OpSelectionMerge, match_done, 0u});
        push({(4u << 16) | OpBranchConditional, det_ok, inv_blk, match_done});

        push({(2u << 16) | OpLabel, inv_blk});
        const uint32_t inv_cur = alloc_id();
        push({(6u << 16) | OpExtInst, m4_t, inv_cur, glsl_ext_id, GlslExtMatrixInverse, m_cur});
        uint32_t world_pos = alloc_id();
        push({(5u << 16) | OpMatrixTimesVector, v4_t, world_pos, inv_cur, cur_clip});

        if (bone_ubo_var != 0) {
            const uint32_t bone_base_vec4 = alloc_id();
            const uint32_t bone_cnt = alloc_id();
            push({(5u << 16) | OpCompositeExtract, u32_t, bone_base_vec4, meta_val, 2u});
            push({(5u << 16) | OpCompositeExtract, u32_t, bone_cnt, meta_val, 3u});

            const uint32_t raw_bi = alloc_id();
            push({(4u << 16) | OpLoad, bone_idx_in_type, raw_bi, bone_idx_in_var});
            uint32_t bi_u32 = raw_bi;
            if (bone_idx_is_vec) {
                const uint32_t c0_bi = alloc_id();
                push({(5u << 16) | OpCompositeExtract, types[bone_idx_in_type].elem, c0_bi, raw_bi, 0u});
                bi_u32 = c0_bi;
            }
            if (bone_idx_is_signed) {
                const uint32_t cast_bi = alloc_id();
                push({(4u << 16) | OpBitcast, u32_t, cast_bi, bi_u32});
                bi_u32 = cast_bi;
            }
            const uint32_t bi_in_range = alloc_id();
            push({(5u << 16) | OpULessThan, bool_t, bi_in_range, bi_u32, bone_cnt});
            const uint32_t bone_blk = alloc_id();
            const uint32_t bone_done = alloc_id();
            push({(3u << 16) | OpSelectionMerge, bone_done, 0u});
            push({(4u << 16) | OpBranchConditional, bi_in_range, bone_blk, bone_done});

            push({(2u << 16) | OpLabel, bone_blk});
            uint32_t b_cur_m = 0;
            if (bone_is_mat4_array) {
                const uint32_t bp = alloc_id();
                b_cur_m = alloc_id();
                push({(6u << 16) | OpAccessChain, ptr_uniform_mat4, bp, bone_ubo_var, c_0, bi_u32});
                push({(4u << 16) | OpLoad, m4_t, b_cur_m, bp});
            } else {
                const uint32_t bmul = alloc_id();
                const uint32_t bstart = alloc_id();
                push({(5u << 16) | OpIMul, u32_t, bmul, bi_u32, c_bone_stride_v4});
                push({(5u << 16) | OpIAdd, u32_t, bstart, c_bone_base_v4, bmul});
                const uint32_t idx_offs[4] = {c_0, c_1, c_2, c_3};
                uint32_t bcols[4]{};
                for (uint32_t k = 0; k < 4; ++k) {
                    const uint32_t row_i = alloc_id();
                    const uint32_t rp = alloc_id();
                    bcols[k] = alloc_id();
                    push({(5u << 16) | OpIAdd, u32_t, row_i, bstart, idx_offs[k]});
                    push({(6u << 16) | OpAccessChain, ptr_uniform_vec4, rp, bone_ubo_var, c_0, row_i});
                    push({(4u << 16) | OpLoad, v4_t, bcols[k], rp});
                }
                b_cur_m = alloc_id();
                push({(7u << 16) | OpCompositeConstruct, m4_t, b_cur_m, bcols[0], bcols[1], bcols[2], bcols[3]});
            }
            if (transposed) {
                const uint32_t tbm = alloc_id();
                push({(4u << 16) | OpTranspose, m4_t, tbm, b_cur_m});
                b_cur_m = tbm;
            }
            const uint32_t b_det = alloc_id();
            const uint32_t b_abs = alloc_id();
            const uint32_t b_ok = alloc_id();
            push({(6u << 16) | OpExtInst, f32_t, b_det, glsl_ext_id, GlslExtDeterminant, b_cur_m});
            push({(6u << 16) | OpExtInst, f32_t, b_abs, glsl_ext_id, GlslExtFAbs, b_det});
            push({(5u << 16) | OpFOrdGreaterThan, bool_t, b_ok, b_abs, c_eps});
            const uint32_t bone_apply = alloc_id();
            const uint32_t bone_skip = alloc_id();
            push({(3u << 16) | OpSelectionMerge, bone_skip, 0u});
            push({(4u << 16) | OpBranchConditional, b_ok, bone_apply, bone_skip});

            push({(2u << 16) | OpLabel, bone_apply});
            const uint32_t bi_v4 = alloc_id();
            const uint32_t pbone_v4_idx = alloc_id();
            push({(5u << 16) | OpIMul, u32_t, bi_v4, bi_u32, c_4});
            push({(5u << 16) | OpIAdd, u32_t, pbone_v4_idx, bone_base_vec4, bi_v4});
            const uint32_t idx_offs[4] = {c_0, c_1, c_2, c_3};
            uint32_t pbcols[4]{};
            for (uint32_t k = 0; k < 4; ++k) {
                const uint32_t pv_i = alloc_id();
                const uint32_t pv_i64 = alloc_id();
                const uint32_t pv_bytes = alloc_id();
                const uint32_t pv_addr = alloc_id();
                const uint32_t pv_ptr = alloc_id();
                pbcols[k] = alloc_id();
                push({(5u << 16) | OpIAdd, u32_t, pv_i, pbone_v4_idx, idx_offs[k]});
                push({(4u << 16) | OpUConvert, u64_t, pv_i64, pv_i});
                push({(5u << 16) | OpIMul, u64_t, pv_bytes, pv_i64, c_16_u64});
                push({(5u << 16) | OpIAdd, u64_t, pv_addr, c_bones_bda, pv_bytes});
                push({(4u << 16) | OpConvertUToPtr, ptr_psb_vec4, pv_ptr, pv_addr});
                push({(6u << 16) | OpLoad, v4_t, pbcols[k], pv_ptr, MemoryAccessAligned, 16u});
            }
            const uint32_t b_prev_m = alloc_id();
            const uint32_t b_inv_cur = alloc_id();
            const uint32_t local_pos = alloc_id();
            const uint32_t prev_world = alloc_id();
            push({(7u << 16) | OpCompositeConstruct, m4_t, b_prev_m, pbcols[0], pbcols[1], pbcols[2], pbcols[3]});
            push({(6u << 16) | OpExtInst, m4_t, b_inv_cur, glsl_ext_id, GlslExtMatrixInverse, b_cur_m});
            push({(5u << 16) | OpMatrixTimesVector, v4_t, local_pos, b_inv_cur, world_pos});
            push({(5u << 16) | OpMatrixTimesVector, v4_t, prev_world, b_prev_m, local_pos});
            push({(2u << 16) | OpBranch, bone_skip});

            push({(2u << 16) | OpLabel, bone_skip});
            const uint32_t merged_world = alloc_id();
            push({(7u << 16) | OpPhi, v4_t, merged_world, world_pos, bone_blk, prev_world, bone_apply});
            push({(2u << 16) | OpBranch, bone_done});

            push({(2u << 16) | OpLabel, bone_done});
            const uint32_t after_bone_world = alloc_id();
            push({(7u << 16) | OpPhi, v4_t, after_bone_world, world_pos, inv_blk, merged_world, bone_skip});
            world_pos = after_bone_world;
        }

        const uint32_t prev_clip = alloc_id();
        push({(5u << 16) | OpMatrixTimesVector, v4_t, prev_clip, m_prev, world_pos});
        push({(3u << 16) | OpStore, out_prev_var, prev_clip});
        push({(2u << 16) | OpBranch, match_done});

        push({(2u << 16) | OpLabel, match_done});
        push({(2u << 16) | OpBranch, loop_exit});

        push({(2u << 16) | OpLabel, sel_merge});
        push({(2u << 16) | OpBranch, loop_cont});

        push({(2u << 16) | OpLabel, loop_cont});
        push({(5u << 16) | OpIAdd, u32_t, i_next, i_phi, c_1});
        push({(2u << 16) | OpBranch, loop_hdr});

        push({(2u << 16) | OpLabel, loop_exit});
        (void)c_2;
        (void)c_32;
        result.modified = true;
    };

    uint32_t cur_fn = 0;
    bool cur_fn_is_vert = false;
    uint32_t cur_label = 0;
    for (size_t at = first_function_at; at < word_count;) {
        const uint32_t head = code[at];
        const uint32_t length = head >> 16;
        const uint32_t opcode = head & 0xffffu;
        const uint32_t* w = &code[at];
        if (opcode == OpFunction && length >= 3) {
            cur_fn = w[2];
            cur_fn_is_vert = vert_entries.count(cur_fn) != 0;
        } else if (opcode == OpFunctionEnd) {
            cur_fn = 0;
            cur_fn_is_vert = false;
        } else if (opcode == OpLabel && length >= 2) {
            cur_label = w[1];
        } else if (cur_fn_is_vert && opcode == OpReturn && cur_label != 0) {
            emit_kinematic_mv(cur_label);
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
