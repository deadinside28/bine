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
    OpFConvert = 115,
    OpSNegate = 126,
    OpFNegate = 127,
    OpFAdd = 129,
    OpFSub = 130,
    OpFMul = 133,
    OpFDiv = 136,
    OpVectorTimesScalar = 142,
    OpSelect = 169,
    OpEmitVertex = 218,
    OpEndPrimitive = 219,
    OpEmitStreamVertex = 220,
    OpEndStreamPrimitive = 221,
    OpControlBarrier = 224,
    OpMemoryBarrier = 225,
    OpAtomicStore = 228,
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
};

enum : uint32_t {
    ExecutionModelFragment = 4,
    ExecutionModelGLCompute = 5,
};

enum : uint32_t {
    StorageClassUniformConstant = 0,
    DecorationBinding = 33,
    DecorationDescriptorSet = 34,
    DecorationBuiltIn = 11,
    BuiltInFragCoord = 15,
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

} // namespace BineShaderMods::DrsSpirv
