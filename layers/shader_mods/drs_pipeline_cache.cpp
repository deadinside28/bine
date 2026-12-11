// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: lazy DRS pipeline & SPIR-V variant cache for `scale_mode=drs_viewport`.

#include "drs_viewport_internal.h"
#include "drs_heap.h"
#include "drs_profile.h"
#include "spirv_info.h"
#include "translator_semantics.h"

#include <algorithm>
#include <sys/stat.h>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace BineShaderMods::DrsViewport {

namespace {

std::atomic<uint32_t> dumped_patched_index{0};

uint32_t FloatToBits(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    return bits;
}

void DumpPatchedSpirv(const char* tag, const std::vector<uint32_t>& words) {
    const char* dump_dir = ImplicitProfile::Lookup("BINE_SHADER_DUMP", "shader_dump");
    if ((dump_dir == nullptr || dump_dir[0] == '\0') &&
        std::strcmp(tag, "heap_vs_jitter") == 0) {
        dump_dir = ImplicitProfile::Lookup("BINE_DRS_DUMP_JITTER_SPV", "drs_dump_jitter_spv");
    }
    if (dump_dir == nullptr || dump_dir[0] == '\0' || words.empty()) {
        return;
    }
    const uint32_t idx = dumped_patched_index.fetch_add(1, std::memory_order_relaxed) + 1;
    char path[512];
    std::snprintf(path, sizeof(path), "%s/drs_patched_%s_%u.spv", dump_dir, tag, idx);
    if (std::FILE* file = std::fopen(path, "wb")) {
        std::fwrite(words.data(), sizeof(uint32_t), words.size(), file);
        std::fclose(file);
    }
}

bool SpirvHasMatrixType(const std::vector<uint32_t>& words) {
    if (words.size() < 5 || words[0] != 0x07230203u) {
        return false;
    }
    constexpr uint32_t kOpTypeMatrix = 24u;
    for (size_t at = 5; at < words.size();) {
        const uint32_t len = words[at] >> 16;
        const uint32_t op = words[at] & 0xffffu;
        if (len == 0 || at + len > words.size()) {
            break;
        }
        if (op == kOpTypeMatrix) {
            return true;
        }
        at += len;
    }
    return false;
}

// True when a shader declares no buffer/descriptor/push-constant inputs at all: such a vertex
// shader cannot apply a camera, so its positions are already in clip/screen space (screen quads,
// pre-transformed 2D) and it must not get projection jitter.
bool SpirvReadsNoResources(const std::vector<uint32_t>& words) {
    if (words.size() < 5 || words[0] != 0x07230203u) {
        return false;
    }
    constexpr uint32_t kOpVariable = 59u;
    constexpr uint32_t kOpUntypedVariableKHR = 4417u;
    for (size_t at = 5; at < words.size();) {
        const uint32_t len = words[at] >> 16;
        const uint32_t op = words[at] & 0xffffu;
        if (len == 0 || at + len > words.size()) {
            return false;
        }
        if (op == kOpUntypedVariableKHR) {
            return false;
        }
        if (op == kOpVariable && len >= 4) {
            const uint32_t storage = words[at + 3];
            // UniformConstant 0, Uniform 2, PushConstant 9, StorageBuffer 12
            if (storage == 0u || storage == 2u || storage == 9u || storage == 12u) {
                return false;
            }
        }
        at += len;
    }
    return true;
}

bool ExtractStageSpirvLocked(const GlobalState& state, const VkPipelineShaderStageCreateInfo& stage,
                             std::vector<uint32_t>* out,
                             std::shared_ptr<const std::vector<uint32_t>>* shared_out) {
    if (stage.module != VK_NULL_HANDLE) {
        const auto it = state.shader_modules.find(stage.module);
        if (it != state.shader_modules.end() && it->second != nullptr && !it->second->empty()) {
            *out = *it->second;
            *shared_out = it->second;
            return true;
        }
    }
    for (auto* node = static_cast<const VkBaseInStructure*>(stage.pNext); node != nullptr;
         node = node->pNext) {
        if (node->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
            const auto* mod = reinterpret_cast<const VkShaderModuleCreateInfo*>(node);
            if (mod->pCode != nullptr && mod->codeSize >= 20 && (mod->codeSize % 4) == 0) {
                *out = std::vector<uint32_t>(mod->pCode, mod->pCode + mod->codeSize / 4);
                *shared_out = std::make_shared<const std::vector<uint32_t>>(*out);
                return true;
            }
        }
    }
    return false;
}

void* StripInlineShaderModulePnext(const void* pnext) {
    if (pnext == nullptr) {
        return nullptr;
    }
    void* copy = vku::SafePnextCopy(pnext);
    auto** link = reinterpret_cast<VkBaseOutStructure**>(&copy);
    while (*link != nullptr) {
        VkBaseOutStructure* node = *link;
        if (node->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
            *link = node->pNext;
            node->pNext = nullptr;
            vku::FreePnextChain(node);
        } else {
            link = &node->pNext;
        }
    }
    return copy;
}

void* StripInlineShaderModuleAndMappingPnext(const void* pnext) {
    if (pnext == nullptr) {
        return nullptr;
    }
    void* copy = vku::SafePnextCopy(pnext);
    auto** link = reinterpret_cast<VkBaseOutStructure**>(&copy);
    while (*link != nullptr) {
        VkBaseOutStructure* node = *link;
        if (node->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO ||
            node->sType ==
                VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT) {
            *link = node->pNext;
            node->pNext = nullptr;
            vku::FreePnextChain(node);
        } else {
            link = &node->pNext;
        }
    }
    return copy;
}

std::vector<VkDescriptorSetAndBindingMappingEXT> ExtractStageMappings(const void* pnext) {
    std::vector<VkDescriptorSetAndBindingMappingEXT> out;
    for (auto* node = static_cast<const VkBaseInStructure*>(pnext); node != nullptr;
         node = node->pNext) {
        if (node->sType ==
            VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT) {
            const auto* info =
                reinterpret_cast<const VkShaderDescriptorSetAndBindingMappingInfoEXT*>(node);
            if (info->pMappings != nullptr && info->mappingCount > 0) {
                out.assign(info->pMappings, info->pMappings + info->mappingCount);
            }
            break;
        }
    }
    return out;
}

/// Whether a dynamic-rendering pipeline create info names colour/depth attachments. The safe
/// create-info copy needs this to know whether it may dereference pColorBlendState and
/// pDepthStencilState.
bool HasColorAttachment(const void* pnext) {
    for (auto* node = static_cast<const VkBaseInStructure*>(pnext); node != nullptr;
         node = node->pNext) {
        if (node->sType == VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO) {
            return reinterpret_cast<const VkPipelineRenderingCreateInfo*>(node)
                       ->colorAttachmentCount != 0;
        }
    }
    return true;
}

bool HasDepthAttachment(const void* pnext) {
    for (auto* node = static_cast<const VkBaseInStructure*>(pnext); node != nullptr;
         node = node->pNext) {
        if (node->sType == VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO) {
            const auto* rendering =
                reinterpret_cast<const VkPipelineRenderingCreateInfo*>(node);
            return rendering->depthAttachmentFormat != VK_FORMAT_UNDEFINED ||
                   rendering->stencilAttachmentFormat != VK_FORMAT_UNDEFINED;
        }
    }
    return true;
}

const std::vector<uint64_t>* MaskKeysToRewrite(const DrsBindingMask& mask) {
    if (mask.keys.size() == 1 && mask.keys[0] == kAllBindingsMaskKey) {
        return nullptr;
    }
    return &mask.keys;
}

bool GetOrCreateDrsShaderWords(VkDevice device, VkShaderModule orig_module,
                               VkShaderStageFlagBits stage, const std::vector<uint32_t>& code,
                               float scale_x, float scale_y,
                               const std::vector<uint64_t>* bindings,
                               bool frag_coord_is_render_space, const char* dump_tag,
                               std::shared_ptr<const std::vector<uint32_t>>* out_words) {
    out_words->reset();
    if (code.empty()) {
        return false;
    }
    uint64_t code_hash = 0xcbf29ce484222325ull;
    for (const uint32_t word : code) {
        code_hash ^= word;
        code_hash *= 0x100000001b3ull;
    }
    DrsModuleCacheKey key{device, orig_module, code_hash, FloatToBits(scale_x),
                          FloatToBits(scale_y), stage, {}, frag_coord_is_render_space};
    if (bindings != nullptr) {
        key.bindings = *bindings;
    }
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        const auto it = state.drs_module_cache.find(key);
        if (it != state.drs_module_cache.end()) {
            if (it->second.modified && it->second.words != nullptr) {
                *out_words = it->second.words;
                return true;
            }
            return false;
        }
    }

    DrsSpirv::RewriteResult rw = DrsSpirv::Rewrite(code.data(), code.size() * 4, scale_x, scale_y,
                                                   bindings, frag_coord_is_render_space);
    if (!rw.modified) {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        state.drs_module_cache.try_emplace(key, DrsModuleCacheEntry{});
        return false;
    }

    std::shared_ptr<const std::vector<uint32_t>> words =
        std::make_shared<const std::vector<uint32_t>>(std::move(rw.words));
    DumpPatchedSpirv(dump_tag, *words);
    const uint32_t total = patched_shaders.fetch_add(1, std::memory_order_relaxed) + 1;
    FramePipeline::Synthesized::SetDrsPatchedShaders(total);
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    const auto [it, inserted] = state.drs_module_cache.emplace(
        key, DrsModuleCacheEntry{true, std::move(words)});
    (void)inserted;
    if (it->second.modified && it->second.words != nullptr) {
        *out_words = it->second.words;
    }
    return *out_words != nullptr;
}

bool FindFragmentLibraryLocked(
    const GlobalState& state, const std::vector<VkPipeline>& libraries, int depth,
    VkPipeline* out_lib, std::unique_ptr<vku::safe_VkGraphicsPipelineCreateInfo>* out_info,
    std::shared_ptr<const std::vector<uint32_t>>* out_code, uint32_t* out_idx,
    std::vector<VkDescriptorSetAndBindingMappingEXT>* out_mappings = nullptr) {
    if (depth > 8) {
        return false;
    }
    for (VkPipeline lib_handle : libraries) {
        const auto lit = state.graphics_pipelines.find(lib_handle);
        if (lit == state.graphics_pipelines.end()) {
            continue;
        }
        const GraphicsPipelineRecord& lib_rec = lit->second;
        if (lib_rec.has_fragment_stage && lib_rec.create_info != nullptr &&
            lib_rec.fragment_stage_index < lib_rec.stage_code.size() &&
            lib_rec.stage_has_code[lib_rec.fragment_stage_index] &&
            lib_rec.stage_code[lib_rec.fragment_stage_index] != nullptr) {
            *out_lib = lib_handle;
            *out_info = std::make_unique<vku::safe_VkGraphicsPipelineCreateInfo>(
                *lib_rec.create_info);
            *out_code = lib_rec.stage_code[lib_rec.fragment_stage_index];
            *out_idx = lib_rec.fragment_stage_index;
            if (out_mappings != nullptr &&
                lib_rec.fragment_stage_index < lib_rec.stage_mappings.size()) {
                *out_mappings = lib_rec.stage_mappings[lib_rec.fragment_stage_index].mappings;
            }
            return true;
        }
        if (!lib_rec.libraries.empty() &&
            FindFragmentLibraryLocked(state, lib_rec.libraries, depth + 1, out_lib, out_info,
                                      out_code, out_idx, out_mappings)) {
            return true;
        }
    }
    return false;
}

bool FindPreRastLibraryLocked(
    const GlobalState& state, const std::vector<VkPipeline>& libraries, int depth,
    VkPipeline* out_lib, std::unique_ptr<vku::safe_VkGraphicsPipelineCreateInfo>* out_info,
    std::shared_ptr<const std::vector<uint32_t>>* out_code, uint32_t* out_idx,
    std::vector<VkDescriptorSetAndBindingMappingEXT>* out_mappings = nullptr,
    bool* out_skip_vs_jitter = nullptr) {
    if (depth > 8) {
        return false;
    }
    for (VkPipeline lib_handle : libraries) {
        const auto lit = state.graphics_pipelines.find(lib_handle);
        if (lit == state.graphics_pipelines.end()) {
            continue;
        }
        const GraphicsPipelineRecord& lib_rec = lit->second;
        if (lib_rec.has_pre_rast_stage && lib_rec.create_info != nullptr &&
            lib_rec.pre_rast_stage_index < lib_rec.stage_code.size() &&
            lib_rec.stage_has_code[lib_rec.pre_rast_stage_index] &&
            lib_rec.stage_code[lib_rec.pre_rast_stage_index] != nullptr) {
            *out_lib = lib_handle;
            *out_info = std::make_unique<vku::safe_VkGraphicsPipelineCreateInfo>(
                *lib_rec.create_info);
            *out_code = lib_rec.stage_code[lib_rec.pre_rast_stage_index];
            *out_idx = lib_rec.pre_rast_stage_index;
            if (out_mappings != nullptr &&
                lib_rec.pre_rast_stage_index < lib_rec.stage_mappings.size()) {
                *out_mappings = lib_rec.stage_mappings[lib_rec.pre_rast_stage_index].mappings;
            }
            if (out_skip_vs_jitter != nullptr) {
                *out_skip_vs_jitter = lib_rec.skip_vs_jitter || lib_rec.semantic_skip_vs_jitter;
            }
            return true;
        }
        if (!lib_rec.libraries.empty() &&
            FindPreRastLibraryLocked(state, lib_rec.libraries, depth + 1, out_lib, out_info,
                                     out_code, out_idx, out_mappings, out_skip_vs_jitter)) {
            return true;
        }
    }
    return false;
}

bool ReplaceLibraryInChain(void* pnext, VkPipeline orig_lib, VkPipeline patched_lib) {
    bool replaced = false;
    for (auto* node = reinterpret_cast<VkBaseOutStructure*>(pnext); node; node = node->pNext) {
        if (node->sType != VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR) {
            continue;
        }
        auto* pl_info = reinterpret_cast<VkPipelineLibraryCreateInfoKHR*>(node);
        auto* libs = const_cast<VkPipeline*>(pl_info->pLibraries);
        for (uint32_t l = 0; libs != nullptr && l < pl_info->libraryCount; ++l) {
            if (libs[l] == orig_lib) {
                libs[l] = patched_lib;
                replaced = true;
            }
        }
    }
    return replaced;
}

/// Whether the module declares a sampled image at all (OpTypeImage with Sampled=1). Used only for
/// the conservative fallback: when the pass must sample something but the descriptor tracker saw
/// no image binding, the bindings are unavailable rather than absent, and scaling every 2D sample
/// is safer than leaving a DRS input unscaled (a black/quarter-scene frame).
bool SpirvHasSampledImage(const std::vector<uint32_t>& code) {
    for (size_t at = 5; at < code.size();) {
        const uint32_t head = code[at];
        const uint32_t length = head >> 16;
        const uint32_t opcode = head & 0xffffu;
        if (length == 0 || at + length > code.size()) {
            return false;
        }
        // OpTypeImage: result id, sampled type, Dim, Depth, Arrayed, MS, Sampled, Format.
        if (opcode == 25 && length >= 9 && code[at + 7] == 1) {
            return true;
        }
        at += length;
    }
    return false;
}

#if defined(VK_KHR_maintenance5) || defined(VK_VERSION_1_4)
using PipelineCreateFlags2 = VkPipelineCreateFlags2KHR;
#else
using PipelineCreateFlags2 = uint64_t;
#endif

PipelineCreateFlags2 GetEffectivePipelineCreateFlags(VkPipelineCreateFlags flags,
                                                     const void* pnext) {
#if defined(VK_KHR_maintenance5) || defined(VK_VERSION_1_4)
    for (auto* node = static_cast<const VkBaseInStructure*>(pnext); node != nullptr;
         node = node->pNext) {
        if (node->sType == VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR) {
            return reinterpret_cast<const VkPipelineCreateFlags2CreateInfoKHR*>(node)->flags;
        }
    }
#else
    (void)pnext;
#endif
    return static_cast<PipelineCreateFlags2>(flags);
}

void StripFailOnCompileRequiredFlags(VkPipelineCreateFlags* flags, void* pnext_copy) {
    if (flags != nullptr) {
        *flags &= ~VkPipelineCreateFlags(VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT);
#ifdef VK_PIPELINE_CREATE_EARLY_RETURN_ON_FAILURE_BIT
        *flags &= ~VkPipelineCreateFlags(VK_PIPELINE_CREATE_EARLY_RETURN_ON_FAILURE_BIT);
#endif
    }
#if defined(VK_KHR_maintenance5) || defined(VK_VERSION_1_4)
    for (auto* node = static_cast<VkBaseOutStructure*>(pnext_copy); node != nullptr;
         node = node->pNext) {
        if (node->sType == VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR) {
            auto* f2 = reinterpret_cast<VkPipelineCreateFlags2CreateInfoKHR*>(node);
            f2->flags &= ~VkPipelineCreateFlags2KHR(
                VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR);
#ifdef VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT_KHR
            f2->flags &= ~VkPipelineCreateFlags2KHR(
                VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT_KHR);
#endif
        }
    }
#else
    (void)pnext_copy;
#endif
}

struct ScaledViewportStateStorage {
    VkPipelineViewportStateCreateInfo vp_state{};
    std::vector<VkViewport> scaled_vps;
    std::vector<VkRect2D> scaled_scs;
    VkPipelineDynamicStateCreateInfo dyn_info{};
    std::vector<VkDynamicState> dyn_states;
};

void ApplyScaledViewportState(const VkGraphicsPipelineCreateInfo& src_info, bool has_dyn_vp,
                              bool has_dyn_sc, bool has_dyn_vp_wc, bool has_dyn_sc_wc,
                              float scale_x, float scale_y, uint32_t render_w, uint32_t render_h,
                              uint32_t display_w, uint32_t display_h,
                              ScaledViewportStateStorage* storage,
                              VkGraphicsPipelineCreateInfo* dst_info) {
    if (src_info.pViewportState != nullptr) {
        storage->vp_state = *src_info.pViewportState;
        if (src_info.pViewportState->pViewports != nullptr &&
            src_info.pViewportState->viewportCount > 0) {
            storage->scaled_vps.assign(
                src_info.pViewportState->pViewports,
                src_info.pViewportState->pViewports + src_info.pViewportState->viewportCount);
            for (VkViewport& vp : storage->scaled_vps) {
                vp = ScaleViewport(vp, scale_x, scale_y, 0.0f, 0.0f);
            }
            storage->vp_state.pViewports = storage->scaled_vps.data();
        }
        if (src_info.pViewportState->pScissors != nullptr &&
            src_info.pViewportState->scissorCount > 0) {
            storage->scaled_scs.assign(
                src_info.pViewportState->pScissors,
                src_info.pViewportState->pScissors + src_info.pViewportState->scissorCount);
            for (VkRect2D& sc : storage->scaled_scs) {
                sc = ScaleRect(sc, scale_x, scale_y, render_w, render_h, display_w, display_h);
            }
            storage->vp_state.pScissors = storage->scaled_scs.data();
        }
        dst_info->pViewportState = &storage->vp_state;
    }

    if (src_info.pDynamicState != nullptr) {
        storage->dyn_info = *src_info.pDynamicState;
        if (src_info.pDynamicState->pDynamicStates != nullptr &&
            src_info.pDynamicState->dynamicStateCount > 0) {
            storage->dyn_states.assign(
                src_info.pDynamicState->pDynamicStates,
                src_info.pDynamicState->pDynamicStates + src_info.pDynamicState->dynamicStateCount);
        }
    } else {
        storage->dyn_info.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    }
    if (src_info.pViewportState != nullptr) {
        if (!has_dyn_vp && !has_dyn_vp_wc && src_info.pViewportState->viewportCount > 0) {
            storage->dyn_states.push_back(VK_DYNAMIC_STATE_VIEWPORT);
        }
        if (!has_dyn_sc && !has_dyn_sc_wc && src_info.pViewportState->scissorCount > 0) {
            storage->dyn_states.push_back(VK_DYNAMIC_STATE_SCISSOR);
        }
        if (!storage->dyn_states.empty()) {
            storage->dyn_info.dynamicStateCount = static_cast<uint32_t>(storage->dyn_states.size());
            storage->dyn_info.pDynamicStates = storage->dyn_states.data();
            dst_info->pDynamicState = &storage->dyn_info;
        }
    }
}

void ExtractDescriptorMappingsFromChain(const void* pnext, StageDescriptorMappings* out) {
#ifdef VK_EXT_descriptor_heap
    for (const auto* node = static_cast<const VkBaseInStructure*>(pnext); node != nullptr;
         node = node->pNext) {
        if (node->sType == VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT) {
            const auto* info =
                reinterpret_cast<const VkShaderDescriptorSetAndBindingMappingInfoEXT*>(node);
            if (info->pMappings != nullptr && info->mappingCount > 0) {
                out->mappings.reserve(out->mappings.size() + info->mappingCount);
                for (uint32_t i = 0; i < info->mappingCount; ++i) {
                    VkDescriptorSetAndBindingMappingEXT copy = info->pMappings[i];
                    copy.pNext = nullptr;
                    if (copy.source == VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT &&
                        copy.sourceData.constantOffset.pEmbeddedSampler != nullptr) {
                        auto sampler = std::make_shared<VkSamplerCreateInfo>(
                            *copy.sourceData.constantOffset.pEmbeddedSampler);
                        sampler->pNext = nullptr;
                        copy.sourceData.constantOffset.pEmbeddedSampler = sampler.get();
                        out->embedded_samplers.push_back(std::move(sampler));
                    }
                    out->mappings.push_back(copy);
                }
            }
        } else if (node->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
            const auto* sm = reinterpret_cast<const VkShaderModuleCreateInfo*>(node);
            ExtractDescriptorMappingsFromChain(sm->pNext, out);
        }
    }
#else
    (void)pnext;
    (void)out;
#endif
}

} // namespace

void NoteShaderModule(VkDevice device, VkShaderModule module, const uint32_t* code, size_t bytes,
                      const void* pnext) {
    if (!Active() || module == VK_NULL_HANDLE || code == nullptr || bytes < 20 ||
        (bytes % 4) != 0) {
        return;
    }
    StageDescriptorMappings mappings;
    ExtractDescriptorMappingsFromChain(pnext, &mappings);
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    EnsureDevicePoolLocked(state, device);
    auto code_copy = std::make_shared<std::vector<uint32_t>>(code, code + bytes / 4);
    state.shader_modules[module] = std::move(code_copy);
    if (!mappings.mappings.empty()) {
        state.shader_module_mappings[module] = std::move(mappings);
    }
}

void ForgetShaderModule(VkDevice device, VkShaderModule module) {
    if (!Active() || module == VK_NULL_HANDLE) {
        return;
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    state.shader_modules.erase(module);
    state.shader_module_mappings.erase(module);
    // The cache only holds rewritten SPIR-V words (reference-counted). A variant creation that
    // is still in flight keeps its own reference, so dropping the entry here cannot pull words
    // out from under it; Vulkan shader modules are created per variant and owned by the pipeline.
    for (auto it = state.drs_module_cache.begin(); it != state.drs_module_cache.end();) {
        if (it->first.orig_module == module &&
            (device == VK_NULL_HANDLE || it->first.device == device)) {
            it = state.drs_module_cache.erase(it);
        } else {
            ++it;
        }
    }
}

/// Builds (or returns a cached) pipeline whose fragment shader scales UV only for `mask`'s DRS
/// bindings. `scaled_viewport` selects the DRS-compressed viewport state (inside a DRS pass) or
/// the game's original viewport (a pass that reads a DRS image but is not itself compressed).
VkPipeline GetOrCreateMaskedGraphicsVariant(VkPipeline original, const DrsBindingMask& mask,
                                            bool scaled_viewport, float pass_scale_x,
                                            float pass_scale_y) {
    if (mask.empty()) {
        return VK_NULL_HANDLE;
    }
    std::unique_ptr<vku::safe_VkGraphicsPipelineCreateInfo> info_copy;
    std::vector<std::shared_ptr<const std::vector<uint32_t>>> stage_code;
    std::vector<bool> stage_has_code;
    VkPipeline orig_frag_lib = VK_NULL_HANDLE;
    std::unique_ptr<vku::safe_VkGraphicsPipelineCreateInfo> lib_info_copy;
    std::shared_ptr<const std::vector<uint32_t>> lib_frag_code;
    uint32_t lib_frag_idx = UINT32_MAX;
    VkPipeline orig_pre_rast_lib = VK_NULL_HANDLE;
    std::unique_ptr<vku::safe_VkGraphicsPipelineCreateInfo> pre_lib_info_copy;
    std::shared_ptr<const std::vector<uint32_t>> lib_pre_code;
    uint32_t lib_pre_idx = UINT32_MAX;
    bool skip_vs_jitter = false;
    std::vector<uint64_t> surface_uv_bindings;
    float scale_x = 1.0f;
    float scale_y = 1.0f;
    uint32_t render_w = 0;
    uint32_t render_h = 0;
    uint32_t display_w = 0;
    uint32_t display_h = 0;
    bool need_dynamic_scaled_vp = false;
    bool has_dyn_vp = false;
    bool has_dyn_sc = false;
    bool has_dyn_vp_wc = false;
    bool has_dyn_sc_wc = false;
    VkDevice device = VK_NULL_HANDLE;
    {
        GlobalState& state = State();
        std::shared_lock guard{state.mutex};
        const auto it = state.graphics_pipelines.find(original);
        if (it == state.graphics_pipelines.end()) {
            return VK_NULL_HANDLE;
        }
        const GraphicsPipelineRecord& rec = it->second;
        const auto& cache = scaled_viewport ? rec.scaled_variants : rec.unscaled_variants;
        const auto hit = cache.find(mask);
        if (hit != cache.end()) {
            return hit->second;
        }
    }
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        const auto it = state.graphics_pipelines.find(original);
        if (it == state.graphics_pipelines.end()) {
            return VK_NULL_HANDLE;
        }
        GraphicsPipelineRecord& rec = it->second;
        const auto& cache = scaled_viewport ? rec.scaled_variants : rec.unscaled_variants;
        const auto hit = cache.find(mask);
        if (hit != cache.end()) {
            return hit->second;
        }
        const vku::safe_VkGraphicsPipelineCreateInfo* src =
            scaled_viewport && rec.scaled_create_info != nullptr ? rec.scaled_create_info.get()
                                                                 : rec.create_info.get();
        if (src == nullptr) {
            return VK_NULL_HANDLE;
        }
        need_dynamic_scaled_vp = scaled_viewport && rec.scaled_create_info == nullptr;
        has_dyn_vp = rec.has_dynamic_viewport;
        has_dyn_sc = rec.has_dynamic_scissor;
        has_dyn_vp_wc = rec.has_dynamic_viewport_with_count;
        has_dyn_sc_wc = rec.has_dynamic_scissor_with_count;
        info_copy = std::make_unique<vku::safe_VkGraphicsPipelineCreateInfo>(*src);
        stage_code = rec.stage_code;
        stage_has_code = rec.stage_has_code;
        scale_x = rec.scale_x;
        scale_y = rec.scale_y;
        render_w = rec.render_w;
        render_h = rec.render_h;
        display_w = rec.display_w;
        display_h = rec.display_h;
        if (pass_scale_x > 0.0f && pass_scale_x < 1.0f && pass_scale_y > 0.0f &&
            pass_scale_y < 1.0f) {
            scale_x = pass_scale_x;
            scale_y = pass_scale_y;
            if (display_w == 0 || display_h == 0) {
                uint32_t dummy_rw = 0, dummy_rh = 0;
                float dummy_sx = 1.0f, dummy_sy = 1.0f;
                ResolveExtentsLocked(state, 0, 0, &dummy_rw, &dummy_rh, &display_w, &display_h,
                                     &dummy_sx, &dummy_sy);
            }
            if (display_w != 0 && display_h != 0) {
                render_w = FramePipeline::Synthesized::ScaledEven(display_w, scale_x);
                render_h = FramePipeline::Synthesized::ScaledEven(display_h, scale_y);
            }
        } else if (rec.display_w == 0 || rec.display_h == 0 || (scale_x >= 1.0f && scale_y >= 1.0f)) {
            uint32_t hint_w = 0;
            uint32_t hint_h = 0;
            if (!rec.static_viewports.empty()) {
                hint_w = static_cast<uint32_t>(
                    std::llround(std::fabs(static_cast<double>(rec.static_viewports[0].width))));
                hint_h = static_cast<uint32_t>(
                    std::llround(std::fabs(static_cast<double>(rec.static_viewports[0].height))));
            }
            ResolveExtentsLocked(state, hint_w, hint_h, &render_w, &render_h, &display_w,
                                 &display_h, &scale_x, &scale_y);
        }
        device = rec.device;
        skip_vs_jitter = rec.depth_test_off || rec.skip_vs_jitter ||
                         (rec.fs_hash != 0 && DrsProfile::IsNativeFs(rec.fs_hash));
        if (rec.fs_semantics.valid) {
            surface_uv_bindings = rec.fs_semantics.surface_uv_bindings;
        }
        if (!rec.has_fragment_stage && !rec.libraries.empty()) {
            FindFragmentLibraryLocked(state, rec.libraries, 0, &orig_frag_lib, &lib_info_copy,
                                      &lib_frag_code, &lib_frag_idx);
        }
        if (!rec.has_pre_rast_stage && !rec.libraries.empty()) {
            bool lib_skip_vs_jitter = false;
            FindPreRastLibraryLocked(state, rec.libraries, 0, &orig_pre_rast_lib,
                                     &pre_lib_info_copy, &lib_pre_code, &lib_pre_idx, nullptr,
                                     &lib_skip_vs_jitter);
            skip_vs_jitter = skip_vs_jitter || lib_skip_vs_jitter;
        }
    }
    const DeviceData& d = Device(device);
    VkGraphicsPipelineCreateInfo info = *info_copy->ptr();
    ScaledViewportStateStorage scaled_vp_storage;
    if (need_dynamic_scaled_vp &&
        (std::fabs(scale_x - 1.0f) > 1e-4f || std::fabs(scale_y - 1.0f) > 1e-4f)) {
        ApplyScaledViewportState(*info_copy->ptr(), has_dyn_vp, has_dyn_sc, has_dyn_vp_wc,
                                 has_dyn_sc_wc, scale_x, scale_y, render_w, render_h, display_w,
                                 display_h, &scaled_vp_storage, &info);
    }
    std::vector<VkPipelineShaderStageCreateInfo> stages;
    std::vector<void*> pnext_copies;
    std::vector<VkShaderModule> owned_modules;
    std::vector<VkPipeline> owned_libraries;
    bool any_modified = false;
    bool masked_vs_jitter_patched = false;
    if (info.pStages != nullptr) {
        stages.assign(info.pStages, info.pStages + info.stageCount);
        const bool can_create_module = d.create_shader_module != nullptr;
        for (uint32_t s = 0; s < info.stageCount; ++s) {
            if (s >= stage_has_code.size() || !stage_has_code[s] || stage_code[s] == nullptr) {
                continue;
            }
            std::shared_ptr<const std::vector<uint32_t>> words;
            bool rewritten = false;
            if (stages[s].stage == VK_SHADER_STAGE_FRAGMENT_BIT) {
                rewritten = GetOrCreateDrsShaderWords(
                    device, stages[s].module, stages[s].stage, *stage_code[s], scale_x, scale_y,
                    MaskKeysToRewrite(mask), scaled_viewport, "frag", &words);
                const uint64_t masked_mip_bda =
                    (scaled_viewport && DrsMipBiasEnabled()) ? DrsHeap::MipBiasAddress(device) : 0;
                if (masked_mip_bda != 0) {
                    const std::vector<uint32_t>& mb_src =
                        (rewritten && words != nullptr) ? *words : *stage_code[s];
                    const std::vector<uint64_t>* uv_filter =
                        !surface_uv_bindings.empty() ? &surface_uv_bindings : nullptr;
                    DrsSpirv::FragMipBiasRewriteResult mb = DrsSpirv::RewriteFragMipBias(
                        mb_src.data(), mb_src.size() * 4, masked_mip_bda, uv_filter);
                    if (mb.modified && !mb.words.empty()) {
                        words = std::make_shared<const std::vector<uint32_t>>(std::move(mb.words));
                        rewritten = true;
                    }
                }
            } else if (scaled_viewport && !skip_vs_jitter &&
                       stages[s].stage == VK_SHADER_STAGE_VERTEX_BIT &&
                       FramePipeline::Synthesized::ConfiguredProjectionVsJitter() &&
                       DrsHeap::SupportsLayerJitterPush(device)) {
                DrsSpirv::VertexJitterRewriteResult jrw = DrsSpirv::RewritePreRastPositionJitter(
                    stage_code[s]->data(), stage_code[s]->size() * 4,
                    DrsHeap::kLayerJitterPushOffset);
                if (jrw.modified && !jrw.words.empty()) {
                    words = std::make_shared<const std::vector<uint32_t>>(std::move(jrw.words));
                    rewritten = true;
                    masked_vs_jitter_patched = true;
                } else {
                    words = stage_code[s];
                }
            } else {
                // Non-fragment stages are used verbatim, but from the layer's own module: the
                // application's handle may be gone by the time this variant is first needed.
                words = stage_code[s];
            }
            if (!rewritten && stages[s].stage == VK_SHADER_STAGE_FRAGMENT_BIT) {
                continue;
            }
            if (words == nullptr || !can_create_module) {
                continue;
            }
            VkShaderModuleCreateInfo module_info{};
            module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            module_info.codeSize = words->size() * 4;
            module_info.pCode = words->data();
            VkShaderModule mod = VK_NULL_HANDLE;
            if (d.create_shader_module(device, &module_info, nullptr, &mod) != VK_SUCCESS ||
                mod == VK_NULL_HANDLE) {
                continue;
            }
            owned_modules.push_back(mod);
            stages[s].module = mod;
            void* kept = StripInlineShaderModulePnext(stages[s].pNext);
            pnext_copies.push_back(kept);
            stages[s].pNext = kept;
            if (rewritten) {
                any_modified = true;
            }
        }
        info.pStages = stages.data();
        if (!any_modified) {
            // No fragment needed a rewrite, so no variant will be created; release the modules
            // that were only prepared for it.
            for (VkShaderModule mod : owned_modules) {
                if (d.destroy_shader_module != nullptr) {
                    d.destroy_shader_module(device, mod, nullptr);
                }
            }
            owned_modules.clear();
        }
    }
    if (orig_frag_lib != VK_NULL_HANDLE && lib_info_copy != nullptr &&
        lib_frag_code != nullptr && d.create_shader_module != nullptr &&
        d.create_graphics_pipelines != nullptr) {
        VkGraphicsPipelineCreateInfo lib_info = *lib_info_copy->ptr();
        if (lib_info.pStages != nullptr && lib_frag_idx < lib_info.stageCount) {
            std::vector<VkPipelineShaderStageCreateInfo> lib_stages(
                lib_info.pStages, lib_info.pStages + lib_info.stageCount);
            std::shared_ptr<const std::vector<uint32_t>> words;
            if (GetOrCreateDrsShaderWords(device, lib_stages[lib_frag_idx].module,
                                          VK_SHADER_STAGE_FRAGMENT_BIT, *lib_frag_code, scale_x,
                                          scale_y, MaskKeysToRewrite(mask), scaled_viewport, "frag",
                                          &words) &&
                words != nullptr) {
                VkShaderModuleCreateInfo module_info{};
                module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
                module_info.codeSize = words->size() * 4;
                module_info.pCode = words->data();
                VkShaderModule mod = VK_NULL_HANDLE;
                if (d.create_shader_module(device, &module_info, nullptr, &mod) == VK_SUCCESS &&
                    mod != VK_NULL_HANDLE) {
                    owned_modules.push_back(mod);
                    lib_stages[lib_frag_idx].module = mod;
                    void* kept = StripInlineShaderModulePnext(lib_stages[lib_frag_idx].pNext);
                    pnext_copies.push_back(kept);
                    lib_stages[lib_frag_idx].pNext = kept;
                    lib_info.pStages = lib_stages.data();
                    StripFailOnCompileRequiredFlags(&lib_info.flags,
                                                    const_cast<void*>(lib_info.pNext));
                    VkPipeline patched_lib = VK_NULL_HANDLE;
                    if (d.create_graphics_pipelines(device, VK_NULL_HANDLE, 1, &lib_info, nullptr,
                                                    &patched_lib) == VK_SUCCESS &&
                        patched_lib != VK_NULL_HANDLE) {
                        owned_libraries.push_back(patched_lib);
                        if (ReplaceLibraryInChain(const_cast<void*>(info.pNext), orig_frag_lib,
                                                  patched_lib)) {
                            any_modified = true;
                        }
                    }
                }
            }
        }
    }
    if (scaled_viewport && !skip_vs_jitter && orig_pre_rast_lib != VK_NULL_HANDLE &&
        orig_pre_rast_lib != orig_frag_lib && pre_lib_info_copy != nullptr &&
        lib_pre_code != nullptr && FramePipeline::Synthesized::ConfiguredProjectionVsJitter() &&
        DrsHeap::SupportsLayerJitterPush(device) && d.create_shader_module != nullptr &&
        d.create_graphics_pipelines != nullptr) {
        VkGraphicsPipelineCreateInfo pre_info = *pre_lib_info_copy->ptr();
        if (pre_info.pStages != nullptr && lib_pre_idx < pre_info.stageCount) {
            DrsSpirv::VertexJitterRewriteResult jrw = DrsSpirv::RewritePreRastPositionJitter(
                lib_pre_code->data(), lib_pre_code->size() * 4, DrsHeap::kLayerJitterPushOffset);
            if (jrw.modified && !jrw.words.empty()) {
                VkShaderModuleCreateInfo module_info{};
                module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
                module_info.codeSize = jrw.words.size() * 4;
                module_info.pCode = jrw.words.data();
                VkShaderModule mod = VK_NULL_HANDLE;
                if (d.create_shader_module(device, &module_info, nullptr, &mod) == VK_SUCCESS &&
                    mod != VK_NULL_HANDLE) {
                    owned_modules.push_back(mod);
                    std::vector<VkPipelineShaderStageCreateInfo> pre_stages(
                        pre_info.pStages, pre_info.pStages + pre_info.stageCount);
                    pre_stages[lib_pre_idx].module = mod;
                    void* kept = StripInlineShaderModulePnext(pre_stages[lib_pre_idx].pNext);
                    pnext_copies.push_back(kept);
                    pre_stages[lib_pre_idx].pNext = kept;
                    pre_info.pStages = pre_stages.data();
                    StripFailOnCompileRequiredFlags(&pre_info.flags,
                                                    const_cast<void*>(pre_info.pNext));
                    VkPipeline patched_pre_lib = VK_NULL_HANDLE;
                    if (d.create_graphics_pipelines(device, VK_NULL_HANDLE, 1, &pre_info, nullptr,
                                                    &patched_pre_lib) == VK_SUCCESS &&
                        patched_pre_lib != VK_NULL_HANDLE) {
                        owned_libraries.push_back(patched_pre_lib);
                        if (ReplaceLibraryInChain(const_cast<void*>(info.pNext), orig_pre_rast_lib,
                                                  patched_pre_lib)) {
                            any_modified = true;
                            masked_vs_jitter_patched = true;
                        }
                    }
                }
            }
        }
    }
    VkPipeline variant = VK_NULL_HANDLE;
    if (any_modified && d.create_graphics_pipelines != nullptr) {
        // Never store a layer-private pipeline in the game's cache (see NoteGraphicsPipelines).
        StripFailOnCompileRequiredFlags(&info.flags, const_cast<void*>(info.pNext));
        if (d.create_graphics_pipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &variant) !=
            VK_SUCCESS) {
            variant = VK_NULL_HANDLE;
        }
    }
    for (void* chain : pnext_copies) {
        vku::FreePnextChain(chain);
    }

    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    const auto it = state.graphics_pipelines.find(original);
    if (it == state.graphics_pipelines.end()) {
        // The game destroyed the pipeline while the variant compiled.
        if (variant != VK_NULL_HANDLE && d.destroy_pipeline != nullptr) {
            d.destroy_pipeline(device, variant, nullptr);
        }
        for (VkPipeline lib : owned_libraries) {
            if (d.destroy_pipeline != nullptr) {
                d.destroy_pipeline(device, lib, nullptr);
            }
        }
        for (VkShaderModule mod : owned_modules) {
            if (d.destroy_shader_module != nullptr) {
                d.destroy_shader_module(device, mod, nullptr);
            }
        }
        return VK_NULL_HANDLE;
    }
    GraphicsPipelineRecord& rec = it->second;
    auto& cache = scaled_viewport ? rec.scaled_variants : rec.unscaled_variants;
    const auto [inserted, ok] = cache.emplace(mask, variant);
    if (!ok) {
        if (scaled_viewport) {
            rec.last_scaled_variant = inserted->second;
        }
        // Another thread won the race; keep its pipeline.
        if (variant != VK_NULL_HANDLE && d.destroy_pipeline != nullptr) {
            d.destroy_pipeline(device, variant, nullptr);
        }
        for (VkPipeline lib : owned_libraries) {
            if (d.destroy_pipeline != nullptr) {
                d.destroy_pipeline(device, lib, nullptr);
            }
        }
        for (VkShaderModule mod : owned_modules) {
            if (d.destroy_shader_module != nullptr) {
                d.destroy_shader_module(device, mod, nullptr);
            }
        }
        return inserted->second;
    }
    if (scaled_viewport) {
        rec.last_scaled_variant = variant;
        state.pipe_epoch.fetch_add(1, std::memory_order_acq_rel);
    }
    if (variant != VK_NULL_HANDLE && masked_vs_jitter_patched) {
        rec.vs_jitter_variants.push_back(variant);
    }
    for (VkPipeline lib : owned_libraries) {
        rec.owned_libraries.push_back(lib);
    }
    for (VkShaderModule mod : owned_modules) {
        rec.drs_modules.push_back(mod);
    }
    return variant;
}

/// Compute counterpart: group counts are scaled for every dispatch in a DRS frame, but the shader
/// UV/size rewrite only touches the dispatch's own DRS bindings.
VkPipeline GetOrCreateMaskedComputeVariant(VkPipeline original, const DrsBindingMask& mask) {
    if (mask.empty()) {
        return VK_NULL_HANDLE;
    }
    std::unique_ptr<vku::safe_VkComputePipelineCreateInfo> info_copy;
    std::shared_ptr<const std::vector<uint32_t>> code;
    bool has_code = false;
    float scale_x = 1.0f;
    float scale_y = 1.0f;
    VkDevice device = VK_NULL_HANDLE;
    {
        GlobalState& state = State();
        std::shared_lock guard{state.mutex};
        const auto it = state.compute_pipelines.find(original);
        if (it == state.compute_pipelines.end()) {
            return VK_NULL_HANDLE;
        }
        const ComputePipelineRecord& rec = it->second;
        const auto hit = rec.variants.find(mask);
        if (hit != rec.variants.end()) {
            return hit->second;
        }
    }
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        const auto it = state.compute_pipelines.find(original);
        if (it == state.compute_pipelines.end()) {
            return VK_NULL_HANDLE;
        }
        ComputePipelineRecord& rec = it->second;
        const auto hit = rec.variants.find(mask);
        if (hit != rec.variants.end()) {
            return hit->second;
        }
        if (rec.create_info == nullptr) {
            return VK_NULL_HANDLE;
        }
        info_copy = std::make_unique<vku::safe_VkComputePipelineCreateInfo>(*rec.create_info);
        code = rec.stage_code;
        has_code = rec.has_stage_code && code != nullptr;
        scale_x = rec.scale_x;
        scale_y = rec.scale_y;
        if (scale_x >= 1.0f && scale_y >= 1.0f) {
            uint32_t rw = 0, rh = 0, dw = 0, dh = 0;
            ResolveExtentsLocked(state, 0, 0, &rw, &rh, &dw, &dh, &scale_x, &scale_y);
        }
        device = rec.device;
    }
    const DeviceData& d = Device(device);
    VkComputePipelineCreateInfo info = *info_copy->ptr();
    VkShaderModule module = VK_NULL_HANDLE;
    void* kept = nullptr;
    bool modified = false;
    if (has_code) {
        std::shared_ptr<const std::vector<uint32_t>> words;
        if (GetOrCreateDrsShaderWords(device, info.stage.module, info.stage.stage, *code,
                                      scale_x, scale_y, MaskKeysToRewrite(mask), true, "comp",
                                      &words) &&
            words != nullptr && d.create_shader_module != nullptr) {
            VkShaderModuleCreateInfo module_info{};
            module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            module_info.codeSize = words->size() * 4;
            module_info.pCode = words->data();
            if (d.create_shader_module(device, &module_info, nullptr, &module) == VK_SUCCESS &&
                module != VK_NULL_HANDLE) {
                info.stage.module = module;
                kept = StripInlineShaderModulePnext(info.stage.pNext);
                info.stage.pNext = kept;
                modified = true;
            } else {
                module = VK_NULL_HANDLE;
            }
        }
    }
    VkPipeline variant = VK_NULL_HANDLE;
    if (modified && d.create_compute_pipelines != nullptr) {
        StripFailOnCompileRequiredFlags(&info.flags, const_cast<void*>(info.pNext));
        if (d.create_compute_pipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &variant) !=
            VK_SUCCESS) {
            variant = VK_NULL_HANDLE;
        }
    }
    if (kept != nullptr) {
        vku::FreePnextChain(kept);
    }

    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    const auto it = state.compute_pipelines.find(original);
    if (it == state.compute_pipelines.end()) {
        if (variant != VK_NULL_HANDLE && d.destroy_pipeline != nullptr) {
            d.destroy_pipeline(device, variant, nullptr);
        }
        if (module != VK_NULL_HANDLE && d.destroy_shader_module != nullptr) {
            d.destroy_shader_module(device, module, nullptr);
        }
        return VK_NULL_HANDLE;
    }
    ComputePipelineRecord& rec = it->second;
    const auto [inserted, ok] = rec.variants.emplace(mask, variant);
    if (!ok) {
        if (variant != VK_NULL_HANDLE && d.destroy_pipeline != nullptr) {
            d.destroy_pipeline(device, variant, nullptr);
        }
        if (module != VK_NULL_HANDLE && d.destroy_shader_module != nullptr) {
            d.destroy_shader_module(device, module, nullptr);
        }
        return inserted->second;
    }
    if (module != VK_NULL_HANDLE) {
        rec.drs_modules.push_back(module);
    }
    return variant;
}

std::vector<uint64_t> FindEligibleHeapImageBindings(
    const std::vector<VkDescriptorSetAndBindingMappingEXT>& mappings) {
    static std::atomic<bool> logged_non_push_index{false};
    static std::atomic<bool> logged_bad_stride{false};
    std::vector<uint64_t> out;
    for (const auto& m : mappings) {
        if ((m.resourceMask & VK_SPIRV_RESOURCE_TYPE_SAMPLED_IMAGE_BIT_EXT) == 0) {
            continue;
        }
        if (m.source != VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX_EXT) {
            if (!logged_non_push_index.exchange(true, std::memory_order_relaxed)) {
                Log("drs_viewport: heap-mode skipping sampled image mapping (%u:%u) source=%u\n",
                    m.descriptorSet, m.firstBinding, static_cast<unsigned>(m.source));
            }
            continue;
        }
        if (m.sourceData.pushIndex.heapIndexStride != 1) {
            if (!logged_bad_stride.exchange(true, std::memory_order_relaxed)) {
                Log("drs_viewport: heap-mode skipping sampled image mapping (%u:%u) "
                    "heapIndexStride=%u (must be 1)\n",
                    m.descriptorSet, m.firstBinding, m.sourceData.pushIndex.heapIndexStride);
            }
            continue;
        }
        for (uint32_t k = 0; k < m.bindingCount; ++k) {
            out.push_back((static_cast<uint64_t>(m.descriptorSet) << 32) | (m.firstBinding + k));
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

void CheckHeapMappingsSupported(VkDevice device,
                                const std::vector<VkDescriptorSetAndBindingMappingEXT>& mappings) {
    for (const auto& m : mappings) {
        if ((m.resourceMask & VK_SPIRV_RESOURCE_TYPE_SAMPLED_IMAGE_BIT_EXT) == 0) {
            continue;
        }
        if (m.source != VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX_EXT ||
            m.sourceData.pushIndex.heapIndexStride != 1) {
            const uint32_t stride =
                m.source == VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX_EXT
                    ? m.sourceData.pushIndex.heapIndexStride
                    : 0u;
            Verdict::NotePermanentDisable(device, Verdict::Reason::HeapUnsupported,
                                          static_cast<uint32_t>(m.source), stride);
            return;
        }
    }
}

void ExtractPushAddressUbos(const std::vector<VkDescriptorSetAndBindingMappingEXT>& mappings,
                            std::vector<PushAddressUboBinding>* out) {
    if (out == nullptr) {
        return;
    }
    for (const auto& m : mappings) {
        if ((m.resourceMask & VK_SPIRV_RESOURCE_TYPE_UNIFORM_BUFFER_BIT_EXT) == 0) {
            continue;
        }
        if (m.source == VK_DESCRIPTOR_MAPPING_SOURCE_PUSH_ADDRESS_EXT) {
            const uint32_t count = std::min<uint32_t>(m.bindingCount, 64u);
            for (uint32_t k = 0; k < count; ++k) {
                PushAddressUboBinding entry;
                entry.set = m.descriptorSet;
                entry.binding = m.firstBinding + k;
                entry.push_offset = m.sourceData.pushAddressOffset + k * 8u;
                entry.kind = PushAddressMappingKind::kPushAddress;
                out->push_back(entry);
            }
        } else if (m.source == VK_DESCRIPTOR_MAPPING_SOURCE_INDIRECT_ADDRESS_EXT) {
            const uint32_t count = std::min<uint32_t>(m.bindingCount, 64u);
            for (uint32_t k = 0; k < count; ++k) {
                PushAddressUboBinding entry;
                entry.set = m.descriptorSet;
                entry.binding = m.firstBinding + k;
                entry.push_offset = m.sourceData.indirectAddress.pushOffset;
                entry.kind = PushAddressMappingKind::kIndirectAddress;
                out->push_back(entry);
            }
        }
    }
}

void ExtractHeapPushUbos(const std::shared_ptr<const std::vector<uint32_t>>& code,
                         const std::vector<VkDescriptorSetAndBindingMappingEXT>& mappings,
                         std::vector<PushAddressUboBinding>* out) {
    if (out == nullptr || code == nullptr || code->empty() || mappings.empty()) {
        return;
    }
    bool has_heap_ubo_mapping = false;
    for (const auto& m : mappings) {
        if ((m.resourceMask & VK_SPIRV_RESOURCE_TYPE_UNIFORM_BUFFER_BIT_EXT) != 0 &&
            m.source == VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX_EXT) {
            has_heap_ubo_mapping = true;
            break;
        }
    }
    if (!has_heap_ubo_mapping) {
        return;
    }
    ModuleInfo mod_info;
    if (!ParseSpirv(code->data(), code->size() * sizeof(uint32_t), &mod_info)) {
        return;
    }
    for (const Descriptor& d : mod_info.descriptors) {
        if (d.kind != DescriptorKind::UniformBuffer) {
            continue;
        }
        for (const auto& m : mappings) {
            if ((m.resourceMask & VK_SPIRV_RESOURCE_TYPE_UNIFORM_BUFFER_BIT_EXT) == 0 ||
                m.source != VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX_EXT) {
                continue;
            }
            if (m.descriptorSet != d.set || d.binding < m.firstBinding ||
                d.binding - m.firstBinding >= m.bindingCount) {
                continue;
            }
            PushAddressUboBinding entry;
            entry.set = d.set;
            entry.binding = d.binding;
            entry.push_offset = m.sourceData.pushIndex.pushOffset;
            entry.heap_offset = m.sourceData.pushIndex.heapOffset +
                                (d.binding - m.firstBinding) *
                                    m.sourceData.pushIndex.heapArrayStride;
            entry.heap_index_stride = m.sourceData.pushIndex.heapIndexStride;
            entry.kind = PushAddressMappingKind::kHeapPushIndex;
            out->push_back(entry);
            break;
        }
    }
}

void DeduplicatePushAddressUbos(std::vector<PushAddressUboBinding>* list) {
    if (list == nullptr || list->size() <= 1) {
        return;
    }
    std::sort(list->begin(), list->end(),
              [](const PushAddressUboBinding& a, const PushAddressUboBinding& b) {
                  if (a.set != b.set) {
                      return a.set < b.set;
                  }
                  if (a.binding != b.binding) {
                      return a.binding < b.binding;
                  }
                  if (a.push_offset != b.push_offset) {
                      return a.push_offset < b.push_offset;
                  }
                  if (a.heap_offset != b.heap_offset) {
                      return a.heap_offset < b.heap_offset;
                  }
                  if (a.heap_index_stride != b.heap_index_stride) {
                      return a.heap_index_stride < b.heap_index_stride;
                  }
                  return static_cast<uint8_t>(a.kind) < static_cast<uint8_t>(b.kind);
              });
    list->erase(std::unique(list->begin(), list->end(),
                            [](const PushAddressUboBinding& a, const PushAddressUboBinding& b) {
                                return a.set == b.set && a.binding == b.binding &&
                                       a.push_offset == b.push_offset &&
                                       a.heap_offset == b.heap_offset &&
                                       a.heap_index_stride == b.heap_index_stride &&
                                       a.kind == b.kind;
                            }),
                list->end());
}

uint32_t ChooseUnusedHeapSynthSet(
    const std::vector<VkDescriptorSetAndBindingMappingEXT>& mappings) {
    uint32_t max_set = 0;
    bool any = false;
    for (const auto& m : mappings) {
        max_set = any ? std::max(max_set, m.descriptorSet) : m.descriptorSet;
        any = true;
    }
    return any ? (max_set + 1) : 0u;
}

void* BuildHeapExtendedStagePnext(
    const void* orig_pnext,
    const std::vector<VkDescriptorSetAndBindingMappingEXT>& base_mappings,
    const std::vector<DrsSpirv::HeapPatchedBinding>& patched_bindings,
    std::vector<VkDescriptorSetAndBindingMappingEXT>* out_mappings,
    VkShaderDescriptorSetAndBindingMappingInfoEXT* out_map_info,
    void** out_kept_pnext_to_free) {
    *out_mappings = base_mappings;
    for (const auto& pb : patched_bindings) {
        for (const auto& m : base_mappings) {
            if (m.source != VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX_EXT ||
                m.sourceData.pushIndex.heapIndexStride != 1 ||
                (m.resourceMask & VK_SPIRV_RESOURCE_TYPE_SAMPLED_IMAGE_BIT_EXT) == 0 ||
                m.descriptorSet != pb.orig_set || pb.orig_binding < m.firstBinding ||
                pb.orig_binding >= m.firstBinding + m.bindingCount) {
                continue;
            }
            const uint32_t idx = pb.orig_binding - m.firstBinding;
            VkDescriptorSetAndBindingMappingEXT ext{};
            ext.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT;
            ext.descriptorSet = pb.synth_set;
            ext.firstBinding = pb.synth_binding;
            ext.bindingCount = 1;
            ext.resourceMask = VK_SPIRV_RESOURCE_TYPE_UNIFORM_BUFFER_BIT_EXT;
            ext.source = VK_DESCRIPTOR_MAPPING_SOURCE_RESOURCE_HEAP_DATA_EXT;
            ext.sourceData.heapData.heapOffset =
                m.sourceData.pushIndex.heapOffset + idx * m.sourceData.pushIndex.heapArrayStride;
            ext.sourceData.heapData.pushOffset = m.sourceData.pushIndex.pushOffset;
            out_mappings->push_back(ext);
            break;
        }
    }
    void* kept = StripInlineShaderModuleAndMappingPnext(orig_pnext);
    *out_kept_pnext_to_free = kept;
    *out_map_info = VkShaderDescriptorSetAndBindingMappingInfoEXT{};
    out_map_info->sType = VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT;
    out_map_info->pNext = kept;
    out_map_info->mappingCount = static_cast<uint32_t>(out_mappings->size());
    out_map_info->pMappings = out_mappings->data();
    return out_map_info;
}

namespace {

void ResolveHeapVariantGeometryLocked(const GlobalState& state, const GraphicsPipelineRecord& rec,
                                      const HeapVariantRequest& req, uint32_t* out_rw,
                                      uint32_t* out_rh, uint32_t* out_dw, uint32_t* out_dh,
                                      float* out_sx, float* out_sy) {
    uint32_t rw = rec.render_w;
    uint32_t rh = rec.render_h;
    uint32_t dw = rec.display_w;
    uint32_t dh = rec.display_h;
    float sx = rec.scale_x;
    float sy = rec.scale_y;
    if (req.target_render_w != 0 && req.target_render_h != 0 && req.target_display_w != 0 &&
        req.target_display_h != 0) {
        rw = req.target_render_w;
        rh = req.target_render_h;
        dw = req.target_display_w;
        dh = req.target_display_h;
        sx = static_cast<float>(rw) / static_cast<float>(dw);
        sy = static_cast<float>(rh) / static_cast<float>(dh);
    } else if (req.pass_scale_x > 0.0f && req.pass_scale_x < 1.0f && req.pass_scale_y > 0.0f &&
               req.pass_scale_y < 1.0f) {
        sx = req.pass_scale_x;
        sy = req.pass_scale_y;
        if (dw == 0 || dh == 0) {
            uint32_t dummy_rw = 0, dummy_rh = 0;
            float dummy_sx = 1.0f, dummy_sy = 1.0f;
            ResolveExtentsLocked(state, 0, 0, &dummy_rw, &dummy_rh, &dw, &dh, &dummy_sx,
                                 &dummy_sy);
        }
        if (dw != 0 && dh != 0) {
            rw = FramePipeline::Synthesized::ScaledEven(dw, sx);
            rh = FramePipeline::Synthesized::ScaledEven(dh, sy);
            sx = static_cast<float>(rw) / static_cast<float>(dw);
            sy = static_cast<float>(rh) / static_cast<float>(dh);
        }
    }
    *out_rw = rw;
    *out_rh = rh;
    *out_dw = dw;
    *out_dh = dh;
    *out_sx = sx;
    *out_sy = sy;
}

HeapVariantKey MakeHeapVariantKey(const GraphicsPipelineRecord& rec, const HeapVariantRequest& req,
                                  uint32_t render_w, uint32_t render_h) {
    HeapVariantKey key{};
    if (req.scaled_viewport) {
        key.flags |= kHeapVarScaledViewport;
    }
    if (req.native_aa_temporal) {
        key.flags |= kHeapVarNativeAaTemporal;
    }
    if (req.post_upscale) {
        key.flags |= kHeapVarPostUpscale;
    }
    if (req.with_object_mv) {
        key.flags |= kHeapVarWithObjectMv;
    }
    if (req.with_mip_bias && req.scaled_viewport && !req.post_upscale) {
        key.flags |= kHeapVarWithMipBias;
    }
    if (req.with_reactive) {
        key.flags |= kHeapVarWithReactive;
    }
    const bool already_dynamic_vp_sc =
        (rec.has_dynamic_viewport || rec.has_dynamic_viewport_with_count) &&
        (rec.has_dynamic_scissor || rec.has_dynamic_scissor_with_count);
    if (req.scaled_viewport && !rec.is_library && !already_dynamic_vp_sc) {
        key.baked_render_w = render_w;
        key.baked_render_h = render_h;
    }
    return key;
}

} // namespace

VkPipeline GetOrCreateHeapGraphicsVariant(VkPipeline original, bool scaled_viewport,
                                          bool post_upscale, float pass_scale_x,
                                          float pass_scale_y, bool with_object_mv,
                                          bool with_mip_bias, bool with_reactive) {
    HeapVariantRequest req{};
    req.scaled_viewport = scaled_viewport;
    req.post_upscale = post_upscale;
    req.pass_scale_x = pass_scale_x;
    req.pass_scale_y = pass_scale_y;
    req.with_object_mv = with_object_mv;
    req.with_mip_bias = with_mip_bias;
    req.with_reactive = with_reactive;
    return GetOrCreateHeapGraphicsVariant(original, req, nullptr);
}

VkPipeline GetOrCreateHeapGraphicsVariant(VkPipeline original, const HeapVariantRequest& req,
                                          HeapVariantEntry* out_entry) {
    if (out_entry != nullptr) {
        *out_entry = HeapVariantEntry{};
    }
    std::unique_ptr<vku::safe_VkGraphicsPipelineCreateInfo> info_copy;
    std::vector<std::shared_ptr<const std::vector<uint32_t>>> stage_code;
    std::vector<bool> stage_has_code;
    std::vector<std::vector<VkDescriptorSetAndBindingMappingEXT>> stage_mappings;
    VkPipeline orig_frag_lib = VK_NULL_HANDLE;
    std::unique_ptr<vku::safe_VkGraphicsPipelineCreateInfo> lib_info_copy;
    std::shared_ptr<const std::vector<uint32_t>> lib_frag_code;
    std::vector<VkDescriptorSetAndBindingMappingEXT> lib_frag_mappings;
    uint32_t lib_frag_idx = UINT32_MAX;
    VkPipeline orig_pre_rast_lib = VK_NULL_HANDLE;
    std::unique_ptr<vku::safe_VkGraphicsPipelineCreateInfo> pre_lib_info_copy;
    std::shared_ptr<const std::vector<uint32_t>> lib_pre_code;
    uint32_t lib_pre_idx = UINT32_MAX;
    ReactiveSource reactive_source = ReactiveSource::None;
    std::optional<VkPipelineColorBlendAttachmentState> blend0;
    std::vector<uint64_t> surface_uv_bindings;
    float scale_x = 1.0f;
    float scale_y = 1.0f;
    uint32_t render_w = 0, render_h = 0, display_w = 0, display_h = 0;
    bool bake_scaled_vp = false;
    bool has_dyn_vp = false, has_dyn_sc = false, has_dyn_vp_wc = false, has_dyn_sc_wc = false;
    bool skip_vs_jitter = false;
    bool is_transparent_scene = false;
    HeapVariantKey key{};
    VkDevice device = VK_NULL_HANDLE;
    {
        GlobalState& state = State();
        std::shared_lock guard{state.mutex};
        const auto it = state.graphics_pipelines.find(original);
        if (it == state.graphics_pipelines.end()) {
            return VK_NULL_HANDLE;
        }
        const GraphicsPipelineRecord& rec = it->second;
        if (!rec.is_descriptor_heap) {
            return VK_NULL_HANDLE;
        }
        ResolveHeapVariantGeometryLocked(state, rec, req, &render_w, &render_h, &display_w,
                                         &display_h, &scale_x, &scale_y);
        key = MakeHeapVariantKey(rec, req, render_w, render_h);
        if (const HeapVariantEntry* hit = rec.FindHeapVariant(key);
            hit != nullptr && hit->attempted) {
            if (out_entry != nullptr) {
                *out_entry = *hit;
            }
            return hit->pipeline;
        }
    }
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        const auto it = state.graphics_pipelines.find(original);
        if (it == state.graphics_pipelines.end()) {
            return VK_NULL_HANDLE;
        }
        const GraphicsPipelineRecord& rec = it->second;
        if (!rec.is_descriptor_heap) {
            return VK_NULL_HANDLE;
        }
        ResolveHeapVariantGeometryLocked(state, rec, req, &render_w, &render_h, &display_w,
                                         &display_h, &scale_x, &scale_y);
        key = MakeHeapVariantKey(rec, req, render_w, render_h);
        if (const HeapVariantEntry* hit = rec.FindHeapVariant(key);
            hit != nullptr && hit->attempted) {
            if (out_entry != nullptr) {
                *out_entry = *hit;
            }
            return hit->pipeline;
        }
        // Always start from the game's original create_info (never a stale scaled_create_info from
        // an earlier render_scale) so static viewports/scissors bake the exact requested extent.
        const vku::safe_VkGraphicsPipelineCreateInfo* src = rec.create_info.get();
        if (src == nullptr) {
            return VK_NULL_HANDLE;
        }
        has_dyn_vp = rec.has_dynamic_viewport;
        has_dyn_sc = rec.has_dynamic_scissor;
        has_dyn_vp_wc = rec.has_dynamic_viewport_with_count;
        has_dyn_sc_wc = rec.has_dynamic_scissor_with_count;
        const bool already_dynamic_vp_sc =
            (has_dyn_vp || has_dyn_vp_wc) && (has_dyn_sc || has_dyn_sc_wc);
        bake_scaled_vp = req.scaled_viewport && !rec.is_library && !already_dynamic_vp_sc;
        static const bool jitter_dw_only = [] {
            struct stat st {};
            return ::stat(DrsProfile::RuntimeFilePath("jitter_dw_only").c_str(), &st) == 0;
        }();
        static const std::unordered_set<uint64_t> jitter_exclude = [] {
            std::unordered_set<uint64_t> set;
            if (const char* home = std::getenv("HOME"); home != nullptr) {
                const std::string path = std::string(home) + "/.cache/bine/jitter_exclude";
                if (FILE* f = std::fopen(path.c_str(), "r"); f != nullptr) {
                    unsigned long long v = 0;
                    while (std::fscanf(f, "%llx", &v) == 1) {
                        set.insert(static_cast<uint64_t>(v));
                    }
                    std::fclose(f);
                }
            }
            return set;
        }();
        const bool jitter_excluded = jitter_exclude.count(rec.vs_hash) != 0;
        const bool is_native_fs_pipe = rec.fs_hash != 0 && DrsProfile::IsNativeFs(rec.fs_hash);
        skip_vs_jitter = jitter_excluded || is_native_fs_pipe || rec.is_ui || rec.is_shadow ||
                         rec.depth_test_off || rec.skip_vs_jitter ||
                         (jitter_dw_only && rec.depth_write_off);
        is_transparent_scene =
            rec.blend0_on && rec.depth_write_off && !rec.is_ui && !rec.is_shadow;
        const bool split_reactive = ReactiveSplitEnabled();
        if (!rec.is_ui && !rec.is_shadow &&
            (req.with_reactive || (!split_reactive && ReactiveMaskEnabled()))) {
            reactive_source = SelectReactiveSource(split_reactive, is_transparent_scene,
                                                   rec.semantic_alpha_test_or_proc,
                                                   rec.vs_semantics.has_bone_palette &&
                                                       !is_native_fs_pipe && !rec.is_depth_only);
            blend0 = rec.blend0;
        }
        if (rec.fs_semantics.valid) {
            surface_uv_bindings = rec.fs_semantics.surface_uv_bindings;
        }
        info_copy = std::make_unique<vku::safe_VkGraphicsPipelineCreateInfo>(*src);
        stage_code = rec.stage_code;
        stage_has_code = rec.stage_has_code;
        stage_mappings.clear();
        for (const StageDescriptorMappings& m : rec.stage_mappings) {
            stage_mappings.push_back(m.mappings);
        }
        device = rec.device;
        if (!rec.has_fragment_stage && !rec.libraries.empty()) {
            FindFragmentLibraryLocked(state, rec.libraries, 0, &orig_frag_lib, &lib_info_copy,
                                      &lib_frag_code, &lib_frag_idx, &lib_frag_mappings);
        }
        if (!rec.has_pre_rast_stage && !rec.libraries.empty()) {
            bool lib_skip_vs_jitter = false;
            FindPreRastLibraryLocked(state, rec.libraries, 0, &orig_pre_rast_lib,
                                     &pre_lib_info_copy, &lib_pre_code, &lib_pre_idx, nullptr,
                                     &lib_skip_vs_jitter);
            skip_vs_jitter = skip_vs_jitter || lib_skip_vs_jitter;
        }
    }

    const bool temporal_pass = req.scaled_viewport || req.native_aa_temporal;
    const uint64_t table_bda =
        req.native_aa_temporal ? 0 : DrsHeap::TableAddress(device, req.post_upscale);
    const uint64_t mip_bias_bda =
        (req.with_mip_bias && req.scaled_viewport && !req.post_upscale)
            ? DrsHeap::MipBiasAddress(device)
            : 0;
    const uint64_t scene_info_bda =
        (temporal_pass && !req.post_upscale) ? DrsHeap::ObjectMvInfoAddress(device) : 0;
    const uint32_t desc_words = DrsHeap::DescriptorWords(device, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
    const DeviceData& d = Device(device);
    VkGraphicsPipelineCreateInfo info = *info_copy->ptr();
    ScaledViewportStateStorage scaled_vp_storage;
    bool baked_vp_modified = false;
    if (bake_scaled_vp &&
        (std::fabs(scale_x - 1.0f) > 1e-4f || std::fabs(scale_y - 1.0f) > 1e-4f)) {
        ApplyScaledViewportState(*info_copy->ptr(), has_dyn_vp, has_dyn_sc, has_dyn_vp_wc,
                                 has_dyn_sc_wc, scale_x, scale_y, render_w, render_h, display_w,
                                 display_h, &scaled_vp_storage, &info);
        baked_vp_modified = true;
    }

    std::vector<VkPipelineShaderStageCreateInfo> stages;
    std::vector<void*> pnext_copies;
    std::vector<VkShaderModule> owned_modules;
    std::vector<VkPipeline> owned_libraries;
    std::vector<std::vector<VkDescriptorSetAndBindingMappingEXT>> extended_mappings_storage;
    std::vector<VkShaderDescriptorSetAndBindingMappingInfoEXT> extended_map_infos;
    extended_mappings_storage.reserve(4);
    extended_map_infos.reserve(4);
    bool any_modified = false;
    bool vs_jitter_patched = false;
    bool reactive_patched = false;
    DrsSpirv::ReactiveValueMode reactive_mode = DrsSpirv::ReactiveValueMode::kMaxAlphaLuma;
    float reactive_weight = 1.0f;
    if (reactive_source == ReactiveSource::Legacy) {
        // Preserve the original blend lookup for the rollback path.
        const auto* blend = info.pColorBlendState;
        blend0 = blend != nullptr && blend->attachmentCount > 0 && blend->pAttachments != nullptr
                     ? std::optional{blend->pAttachments[0]}
                     : std::nullopt;
    } else if (reactive_source == ReactiveSource::Blend) {
        reactive_weight = 0.5f;
    } else if (reactive_source == ReactiveSource::Skinning) {
        reactive_mode = DrsSpirv::ReactiveValueMode::kConstant;
        reactive_weight = 0.75f;
    }
    const bool legacy_reactive = reactive_source == ReactiveSource::Legacy;
    if (blend0 && (legacy_reactive || reactive_source == ReactiveSource::Blend) &&
        (legacy_reactive || blend0->colorBlendOp == VK_BLEND_OP_ADD)) {
        const auto src = blend0->srcColorBlendFactor;
        const auto dst = blend0->dstColorBlendFactor;
        if (src == VK_BLEND_FACTOR_ONE && dst == VK_BLEND_FACTOR_ONE) {
            reactive_mode = DrsSpirv::ReactiveValueMode::kLuminance;
            reactive_weight = 1.0f;
        } else if (src == VK_BLEND_FACTOR_SRC_ALPHA && dst == VK_BLEND_FACTOR_ONE) {
            reactive_mode = DrsSpirv::ReactiveValueMode::kAlphaLuminance;
            reactive_weight = 1.0f;
        } else if (dst == VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA &&
                   (src == VK_BLEND_FACTOR_SRC_ALPHA ||
                    (!legacy_reactive && src == VK_BLEND_FACTOR_ONE))) {
            reactive_mode = DrsSpirv::ReactiveValueMode::kAlpha;
        }
    }

    const auto patch_stage = [&](VkPipelineShaderStageCreateInfo* st,
                                 const std::vector<uint32_t>& code,
                                 const std::vector<VkDescriptorSetAndBindingMappingEXT>& base_maps,
                                 std::vector<uint32_t>* out_words = nullptr)
        -> bool {
        if (req.native_aa_temporal || d.create_shader_module == nullptr) {
            return false;
        }
        const std::vector<uint64_t> eligible = FindEligibleHeapImageBindings(base_maps);
        const std::vector<uint64_t>* surface_uv_filter =
            !surface_uv_bindings.empty() ? &surface_uv_bindings : nullptr;
        if (table_bda != 0 && desc_words != 0 && !eligible.empty()) {
            const uint32_t synth_set = ChooseUnusedHeapSynthSet(base_maps);
            DrsSpirv::HeapRewriteResult rw = DrsSpirv::RewriteHeapTable(
                code.data(), code.size() * 4, table_bda, desc_words, synth_set, 0, &eligible,
                req.scaled_viewport, false, DrsHeap::UseHash64(device), mip_bias_bda,
                surface_uv_filter);
            if (rw.modified && !rw.words.empty()) {
                if (out_words != nullptr) {
                    *out_words = rw.words;
                }
                DumpPatchedSpirv("heap_frag", rw.words);
                VkShaderModuleCreateInfo module_info{};
                module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
                module_info.codeSize = rw.words.size() * 4;
                module_info.pCode = rw.words.data();
                VkShaderModule mod = VK_NULL_HANDLE;
                if (d.create_shader_module(device, &module_info, nullptr, &mod) != VK_SUCCESS ||
                    mod == VK_NULL_HANDLE) {
                    return false;
                }
                owned_modules.push_back(mod);
                st->module = mod;
                extended_mappings_storage.emplace_back();
                extended_map_infos.emplace_back();
                void* kept = nullptr;
                st->pNext = BuildHeapExtendedStagePnext(
                    st->pNext, base_maps, rw.patched_bindings, &extended_mappings_storage.back(),
                    &extended_map_infos.back(), &kept);
                if (kept != nullptr) {
                    pnext_copies.push_back(kept);
                }
                return true;
            }
        }
        if (mip_bias_bda != 0) {
            DrsSpirv::FragMipBiasRewriteResult mb = DrsSpirv::RewriteFragMipBias(
                code.data(), code.size() * 4, mip_bias_bda, surface_uv_filter);
            if (mb.modified && !mb.words.empty()) {
                if (out_words != nullptr) {
                    *out_words = mb.words;
                }
                DumpPatchedSpirv("heap_frag_mip_bias", mb.words);
                VkShaderModuleCreateInfo module_info{};
                module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
                module_info.codeSize = mb.words.size() * 4;
                module_info.pCode = mb.words.data();
                VkShaderModule mod = VK_NULL_HANDLE;
                if (d.create_shader_module(device, &module_info, nullptr, &mod) == VK_SUCCESS &&
                    mod != VK_NULL_HANDLE) {
                    owned_modules.push_back(mod);
                    st->module = mod;
                    return true;
                }
            }
        }
        return false;
    };

    const bool reactive_variant_ok =
        reactive_source != ReactiveSource::None && temporal_pass &&
        !req.post_upscale && d.fragment_stores_and_atomics && DrsHeap::UseHash64(device) &&
        d.create_shader_module != nullptr;
    const uint64_t reactive_bda =
        reactive_variant_ok ? DrsHeap::ReactiveMaskAddress(device) : 0;
    const uint64_t reactive_info_bda = reactive_variant_ok ? scene_info_bda : 0;

    auto rewrite_vs_object_mv = [&](const std::vector<uint32_t>& vs_code,
                                    const DrsProjJitter::ObjectMvLayout& layout)
        -> DrsSpirv::PreRastObjectMvRewriteResult {
        if (layout.use_kinematic_bda) {
            const uint64_t kin_bda = DrsHeap::KinematicTableAddress(device);
            if (kin_bda == 0) {
                return DrsSpirv::PreRastObjectMvRewriteResult{};
            }
            return DrsSpirv::RewritePreRastKinematicHistoryMv(
                vs_code.data(), vs_code.size() * 4, layout.set, layout.binding,
                layout.cur_byte_offset, layout.transposed, kin_bda, layout.has_bone_palette,
                layout.bone_set, layout.bone_binding, layout.bone_byte_offset, layout.bone_stride,
                req.fallback_to_skinning_reactive);
        }
        return DrsSpirv::RewritePreRastObjectMv(
            vs_code.data(), vs_code.size() * 4, layout.set, layout.binding, layout.cur_byte_offset,
            layout.prev_byte_offset, layout.transposed);
    };

    auto apply_full_frag_patches = [&](VkPipelineShaderStageCreateInfo* st,
                                       const std::vector<uint32_t>& orig_code,
                                       const std::vector<VkDescriptorSetAndBindingMappingEXT>& base_maps,
                                       DrsSpirv::PreRastObjectMvRewriteResult* io_omv_vs,
                                       uint64_t obj_mv_bda, uint64_t obj_mv_info_bda) -> bool {
        bool stage_mod = false;
        std::vector<uint32_t> frag_words;
        const bool heap_patched = patch_stage(st, orig_code, base_maps, &frag_words);
        if (heap_patched) {
            stage_mod = true;
        }
        if (io_omv_vs != nullptr && io_omv_vs->modified && obj_mv_bda != 0 &&
            obj_mv_info_bda != 0 && d.create_shader_module != nullptr) {
            const std::vector<uint32_t>& src_words =
                heap_patched && !frag_words.empty() ? frag_words : orig_code;
            DrsSpirv::FragObjectMvRewriteResult omv_fs = DrsSpirv::RewriteFragObjectMv(
                src_words.data(), src_words.size() * 4, io_omv_vs->loc_cur_clip,
                io_omv_vs->loc_prev_clip, obj_mv_bda, obj_mv_info_bda,
                DrsHeap::kObjectMvMaxPixels);
            if (omv_fs.modified && !omv_fs.words.empty()) {
                DumpPatchedSpirv("heap_frag_obj_mv", omv_fs.words);
                VkShaderModuleCreateInfo module_info{};
                module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
                module_info.codeSize = omv_fs.words.size() * 4;
                module_info.pCode = omv_fs.words.data();
                VkShaderModule mod = VK_NULL_HANDLE;
                if (d.create_shader_module(device, &module_info, nullptr, &mod) == VK_SUCCESS &&
                    mod != VK_NULL_HANDLE) {
                    owned_modules.push_back(mod);
                    st->module = mod;
                    if (!heap_patched) {
                        void* kept = StripInlineShaderModulePnext(st->pNext);
                        if (kept != nullptr) {
                            pnext_copies.push_back(kept);
                        }
                        st->pNext = kept;
                    }
                    frag_words = std::move(omv_fs.words);
                    stage_mod = true;
                } else {
                    io_omv_vs->modified = false;
                }
            } else {
                io_omv_vs->modified = false;
            }
        }
        if (is_transparent_scene && temporal_pass && !req.post_upscale &&
            d.fragment_stores_and_atomics && DrsHeap::UseHash64(device) &&
            d.create_shader_module != nullptr) {
            const uint64_t mask_bda = DrsHeap::TransparentMaskAddress(device);
            if (mask_bda != 0 && scene_info_bda != 0) {
                const std::vector<uint32_t>& src_words =
                    !frag_words.empty() ? frag_words : orig_code;
                DrsSpirv::FragTransparentMaskRewriteResult trw =
                    DrsSpirv::RewriteFragTransparentMask(src_words.data(), src_words.size() * 4,
                                                         mask_bda, scene_info_bda + 8u);
                if (trw.modified && !trw.words.empty()) {
                    DumpPatchedSpirv("heap_frag_trans", trw.words);
                    VkShaderModuleCreateInfo module_info{};
                    module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
                    module_info.codeSize = trw.words.size() * 4;
                    module_info.pCode = trw.words.data();
                    VkShaderModule mod = VK_NULL_HANDLE;
                    if (d.create_shader_module(device, &module_info, nullptr, &mod) == VK_SUCCESS &&
                        mod != VK_NULL_HANDLE) {
                        owned_modules.push_back(mod);
                        st->module = mod;
                        if (!heap_patched && !stage_mod) {
                            void* kept = StripInlineShaderModulePnext(st->pNext);
                            if (kept != nullptr) {
                                pnext_copies.push_back(kept);
                            }
                            st->pNext = kept;
                        }
                        frag_words = std::move(trw.words);
                        stage_mod = true;
                    }
                }
            }
        }
        if (reactive_bda != 0 && reactive_info_bda != 0 && reactive_variant_ok) {
            const std::vector<uint32_t>& src_words =
                !frag_words.empty() ? frag_words : orig_code;
            DrsSpirv::FragTransparentMaskRewriteResult rrw = DrsSpirv::RewriteFragReactiveMask(
                src_words.data(), src_words.size() * 4, reactive_bda, reactive_info_bda + 8u,
                reactive_mode, DrsHeap::kReactiveMaxPixels, reactive_weight);
            if (rrw.modified && !rrw.words.empty()) {
                DumpPatchedSpirv("heap_frag_reactive", rrw.words);
                VkShaderModuleCreateInfo module_info{};
                module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
                module_info.codeSize = rrw.words.size() * 4;
                module_info.pCode = rrw.words.data();
                VkShaderModule mod = VK_NULL_HANDLE;
                if (d.create_shader_module(device, &module_info, nullptr, &mod) == VK_SUCCESS &&
                    mod != VK_NULL_HANDLE) {
                    owned_modules.push_back(mod);
                    st->module = mod;
                    if (!heap_patched && !stage_mod) {
                        void* kept = StripInlineShaderModulePnext(st->pNext);
                        if (kept != nullptr) {
                            pnext_copies.push_back(kept);
                        }
                        st->pNext = kept;
                    }
                    frag_words = std::move(rrw.words);
                    stage_mod = true;
                    reactive_patched = true;
                }
            }
        }
        return stage_mod;
    };

    const bool want_vs_jitter =
        temporal_pass && !req.post_upscale && !skip_vs_jitter &&
        FramePipeline::Synthesized::ConfiguredProjectionVsJitter() &&
        DrsHeap::SupportsLayerJitterPush(device) && d.create_shader_module != nullptr;

    DrsProjJitter::ObjectMvLayout obj_mv_layout{};
    uint64_t obj_mv_bda = 0;
    uint64_t obj_mv_info_bda = 0;
    DrsSpirv::PreRastObjectMvRewriteResult omv_vs{};
    uint32_t omv_vs_stage_idx = UINT32_MAX;
    bool omv_vs_in_gpl = false;

    if (req.with_object_mv && temporal_pass && !req.post_upscale && d.fragment_stores_and_atomics &&
        DrsHeap::UseHash64(device) && d.create_shader_module != nullptr &&
        DrsProjJitter::GetObjectMvLayout(device, original, &obj_mv_layout)) {
        obj_mv_bda = DrsHeap::ObjectMvAddress(device);
        obj_mv_info_bda = scene_info_bda;
        if (obj_mv_bda != 0 && obj_mv_info_bda != 0) {
            if (info.pStages != nullptr) {
                for (uint32_t s = 0; s < info.stageCount; ++s) {
                    if (info.pStages[s].stage == VK_SHADER_STAGE_VERTEX_BIT &&
                        s < stage_has_code.size() && stage_has_code[s] &&
                        stage_code[s] != nullptr) {
                        omv_vs = rewrite_vs_object_mv(*stage_code[s], obj_mv_layout);
                        if (omv_vs.modified && !omv_vs.words.empty()) {
                            omv_vs_stage_idx = s;
                            DumpPatchedSpirv("heap_vs_obj_mv", omv_vs.words);
                        }
                        break;
                    }
                }
            }
            if (!omv_vs.modified && orig_pre_rast_lib != VK_NULL_HANDLE &&
                pre_lib_info_copy != nullptr && lib_pre_code != nullptr) {
                const VkGraphicsPipelineCreateInfo& pre_ci = *pre_lib_info_copy->ptr();
                if (pre_ci.pStages != nullptr && lib_pre_idx < pre_ci.stageCount &&
                    pre_ci.pStages[lib_pre_idx].stage == VK_SHADER_STAGE_VERTEX_BIT) {
                    omv_vs = rewrite_vs_object_mv(*lib_pre_code, obj_mv_layout);
                    if (omv_vs.modified && !omv_vs.words.empty()) {
                        omv_vs_in_gpl = true;
                        DumpPatchedSpirv("heap_gpl_vs_obj_mv", omv_vs.words);
                    }
                }
            }
        }
    }
    if (req.with_object_mv && !omv_vs.modified) {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        if (const auto it = state.graphics_pipelines.find(original);
            it != state.graphics_pipelines.end()) {
            if (HeapVariantEntry* existing = it->second.FindHeapVariantMutable(key);
                existing != nullptr) {
                existing->attempted = true;
                existing->pipeline = VK_NULL_HANDLE;
            } else {
                HeapVariantEntry failed{};
                failed.key = key;
                failed.attempted = true;
                it->second.heap_variants.push_back(failed);
            }
        }
        return VK_NULL_HANDLE;
    }

    if (info.pStages != nullptr) {
        stages.assign(info.pStages, info.pStages + info.stageCount);
        for (uint32_t s = 0; s < info.stageCount; ++s) {
            if (stages[s].stage != VK_SHADER_STAGE_FRAGMENT_BIT || s >= stage_has_code.size() ||
                !stage_has_code[s] || stage_code[s] == nullptr) {
                continue;
            }
            const std::vector<VkDescriptorSetAndBindingMappingEXT> base_maps =
                s < stage_mappings.size() ? stage_mappings[s]
                                          : ExtractStageMappings(stages[s].pNext);
            if (apply_full_frag_patches(&stages[s], *stage_code[s], base_maps, &omv_vs, obj_mv_bda,
                                        obj_mv_info_bda)) {
                any_modified = true;
            }
        }
        if (want_vs_jitter) {
            constexpr VkShaderStageFlagBits kPreRastStages[] = {
                VK_SHADER_STAGE_GEOMETRY_BIT,
                VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
                VK_SHADER_STAGE_VERTEX_BIT,
            };
            uint32_t pre_rast_idx = UINT32_MAX;
            for (VkShaderStageFlagBits target_stage : kPreRastStages) {
                for (uint32_t s = 0; s < info.stageCount; ++s) {
                    if (stages[s].stage == target_stage) {
                        pre_rast_idx = s;
                        break;
                    }
                }
                if (pre_rast_idx != UINT32_MAX) {
                    break;
                }
            }
            if (pre_rast_idx != UINT32_MAX && pre_rast_idx < stage_has_code.size() &&
                stage_has_code[pre_rast_idx] && stage_code[pre_rast_idx] != nullptr) {
                const bool chained_omv =
                    omv_vs.modified && !omv_vs_in_gpl && pre_rast_idx == omv_vs_stage_idx;
                const std::vector<uint32_t>& vs_src =
                    chained_omv ? omv_vs.words : *stage_code[pre_rast_idx];
                DrsSpirv::VertexJitterRewriteResult jrw = DrsSpirv::RewritePreRastPositionJitter(
                    vs_src.data(), vs_src.size() * 4, DrsHeap::kLayerJitterPushOffset);
                if (jrw.modified && !jrw.words.empty()) {
                    DumpPatchedSpirv(
                        chained_omv ? "heap_vs_obj_mv_jitter" : "heap_vs_jitter", jrw.words);
                    VkShaderModuleCreateInfo module_info{};
                    module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
                    module_info.codeSize = jrw.words.size() * 4;
                    module_info.pCode = jrw.words.data();
                    VkShaderModule mod = VK_NULL_HANDLE;
                    if (d.create_shader_module(device, &module_info, nullptr, &mod) == VK_SUCCESS &&
                        mod != VK_NULL_HANDLE) {
                        owned_modules.push_back(mod);
                        stages[pre_rast_idx].module = mod;
                        void* kept = StripInlineShaderModulePnext(stages[pre_rast_idx].pNext);
                        if (kept != nullptr) {
                            pnext_copies.push_back(kept);
                        }
                        stages[pre_rast_idx].pNext = kept;
                        any_modified = true;
                        vs_jitter_patched = true;
                    }
                } else if (chained_omv && d.create_shader_module != nullptr) {
                    VkShaderModuleCreateInfo module_info{};
                    module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
                    module_info.codeSize = omv_vs.words.size() * 4;
                    module_info.pCode = omv_vs.words.data();
                    VkShaderModule mod = VK_NULL_HANDLE;
                    if (d.create_shader_module(device, &module_info, nullptr, &mod) == VK_SUCCESS &&
                        mod != VK_NULL_HANDLE) {
                        owned_modules.push_back(mod);
                        stages[omv_vs_stage_idx].module = mod;
                        void* kept = StripInlineShaderModulePnext(stages[omv_vs_stage_idx].pNext);
                        if (kept != nullptr) {
                            pnext_copies.push_back(kept);
                        }
                        stages[omv_vs_stage_idx].pNext = kept;
                        any_modified = true;
                    }
                }
            }
        } else if (omv_vs.modified && !omv_vs_in_gpl && omv_vs_stage_idx != UINT32_MAX &&
                   d.create_shader_module != nullptr) {
            VkShaderModuleCreateInfo module_info{};
            module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            module_info.codeSize = omv_vs.words.size() * 4;
            module_info.pCode = omv_vs.words.data();
            VkShaderModule mod = VK_NULL_HANDLE;
            if (d.create_shader_module(device, &module_info, nullptr, &mod) == VK_SUCCESS &&
                mod != VK_NULL_HANDLE) {
                owned_modules.push_back(mod);
                stages[omv_vs_stage_idx].module = mod;
                void* kept = StripInlineShaderModulePnext(stages[omv_vs_stage_idx].pNext);
                if (kept != nullptr) {
                    pnext_copies.push_back(kept);
                }
                stages[omv_vs_stage_idx].pNext = kept;
                any_modified = true;
            }
        }
        info.pStages = stages.data();
    }

    if (orig_frag_lib != VK_NULL_HANDLE && lib_info_copy != nullptr && lib_frag_code != nullptr &&
        d.create_graphics_pipelines != nullptr) {
        VkGraphicsPipelineCreateInfo lib_info = *lib_info_copy->ptr();
        if (lib_info.pStages != nullptr && lib_frag_idx < lib_info.stageCount) {
            std::vector<VkPipelineShaderStageCreateInfo> lib_stages(
                lib_info.pStages, lib_info.pStages + lib_info.stageCount);
            const std::vector<VkDescriptorSetAndBindingMappingEXT> base_maps =
                !lib_frag_mappings.empty() ? lib_frag_mappings
                                           : ExtractStageMappings(lib_stages[lib_frag_idx].pNext);
            bool lib_mod = apply_full_frag_patches(&lib_stages[lib_frag_idx], *lib_frag_code,
                                                   base_maps, &omv_vs, obj_mv_bda, obj_mv_info_bda);
            bool combined_lib_jitter = false;
            if (orig_pre_rast_lib == orig_frag_lib && lib_pre_code != nullptr &&
                lib_pre_idx < lib_stages.size()) {
                std::vector<uint32_t> pre_words;
                const std::vector<uint32_t>* pre_src = lib_pre_code.get();
                if (omv_vs.modified && omv_vs_in_gpl) {
                    pre_src = &omv_vs.words;
                }
                if (want_vs_jitter) {
                    DrsSpirv::VertexJitterRewriteResult jrw =
                        DrsSpirv::RewritePreRastPositionJitter(
                            pre_src->data(), pre_src->size() * 4, DrsHeap::kLayerJitterPushOffset);
                    if (jrw.modified && !jrw.words.empty()) {
                        pre_words = std::move(jrw.words);
                        pre_src = &pre_words;
                        combined_lib_jitter = true;
                    }
                }
                if (pre_src != lib_pre_code.get() && d.create_shader_module != nullptr) {
                    VkShaderModuleCreateInfo module_info{};
                    module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
                    module_info.codeSize = pre_src->size() * 4;
                    module_info.pCode = pre_src->data();
                    VkShaderModule mod = VK_NULL_HANDLE;
                    if (d.create_shader_module(device, &module_info, nullptr, &mod) == VK_SUCCESS &&
                        mod != VK_NULL_HANDLE) {
                        owned_modules.push_back(mod);
                        lib_stages[lib_pre_idx].module = mod;
                        void* kept = StripInlineShaderModulePnext(lib_stages[lib_pre_idx].pNext);
                        if (kept != nullptr) {
                            pnext_copies.push_back(kept);
                        }
                        lib_stages[lib_pre_idx].pNext = kept;
                        lib_mod = true;
                    } else {
                        combined_lib_jitter = false;
                    }
                }
            }
            if (lib_mod) {
                lib_info.pStages = lib_stages.data();
                StripFailOnCompileRequiredFlags(&lib_info.flags,
                                                const_cast<void*>(lib_info.pNext));
                VkPipeline patched_lib = VK_NULL_HANDLE;
                if (d.create_graphics_pipelines(device, VK_NULL_HANDLE, 1, &lib_info, nullptr,
                                                &patched_lib) == VK_SUCCESS &&
                    patched_lib != VK_NULL_HANDLE) {
                    owned_libraries.push_back(patched_lib);
                    if (ReplaceLibraryInChain(const_cast<void*>(info.pNext), orig_frag_lib,
                                              patched_lib)) {
                        any_modified = true;
                        if (combined_lib_jitter) {
                            vs_jitter_patched = true;
                        }
                    }
                }
            }
        }
    }

    if (orig_pre_rast_lib != VK_NULL_HANDLE && orig_pre_rast_lib != orig_frag_lib &&
        pre_lib_info_copy != nullptr && lib_pre_code != nullptr &&
        ((omv_vs.modified && omv_vs_in_gpl) || want_vs_jitter) &&
        d.create_shader_module != nullptr && d.create_graphics_pipelines != nullptr) {
        VkGraphicsPipelineCreateInfo pre_info = *pre_lib_info_copy->ptr();
        if (pre_info.pStages != nullptr && lib_pre_idx < pre_info.stageCount) {
            std::vector<uint32_t> jrw_words;
            const std::vector<uint32_t>* final_pre_words = nullptr;
            bool gpl_jitter_ok = false;
            if (omv_vs.modified && omv_vs_in_gpl) {
                final_pre_words = &omv_vs.words;
            }
            if (want_vs_jitter) {
                const std::vector<uint32_t>& vs_src =
                    final_pre_words != nullptr ? *final_pre_words : *lib_pre_code;
                DrsSpirv::VertexJitterRewriteResult jrw = DrsSpirv::RewritePreRastPositionJitter(
                    vs_src.data(), vs_src.size() * 4, DrsHeap::kLayerJitterPushOffset);
                if (jrw.modified && !jrw.words.empty()) {
                    jrw_words = std::move(jrw.words);
                    final_pre_words = &jrw_words;
                    gpl_jitter_ok = true;
                    DumpPatchedSpirv((omv_vs.modified && omv_vs_in_gpl)
                                         ? "heap_gpl_vs_obj_mv_jitter"
                                         : "heap_gpl_vs_jitter",
                                     *final_pre_words);
                }
            }
            if (final_pre_words != nullptr) {
                VkShaderModuleCreateInfo module_info{};
                module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
                module_info.codeSize = final_pre_words->size() * 4;
                module_info.pCode = final_pre_words->data();
                VkShaderModule mod = VK_NULL_HANDLE;
                if (d.create_shader_module(device, &module_info, nullptr, &mod) == VK_SUCCESS &&
                    mod != VK_NULL_HANDLE) {
                    owned_modules.push_back(mod);
                    std::vector<VkPipelineShaderStageCreateInfo> pre_stages(
                        pre_info.pStages, pre_info.pStages + pre_info.stageCount);
                    pre_stages[lib_pre_idx].module = mod;
                    void* kept = StripInlineShaderModulePnext(pre_stages[lib_pre_idx].pNext);
                    if (kept != nullptr) {
                        pnext_copies.push_back(kept);
                    }
                    pre_stages[lib_pre_idx].pNext = kept;
                    pre_info.pStages = pre_stages.data();
                    StripFailOnCompileRequiredFlags(&pre_info.flags,
                                                    const_cast<void*>(pre_info.pNext));
                    VkPipeline patched_pre_lib = VK_NULL_HANDLE;
                    if (d.create_graphics_pipelines(device, VK_NULL_HANDLE, 1, &pre_info, nullptr,
                                                    &patched_pre_lib) == VK_SUCCESS &&
                        patched_pre_lib != VK_NULL_HANDLE) {
                        owned_libraries.push_back(patched_pre_lib);
                        if (ReplaceLibraryInChain(const_cast<void*>(info.pNext), orig_pre_rast_lib,
                                                  patched_pre_lib)) {
                            any_modified = true;
                            if (gpl_jitter_ok) {
                                vs_jitter_patched = true;
                            }
                        }
                    }
                }
            }
        }
    }

    if (req.with_reactive && !reactive_patched) {
        for (VkPipeline lib : owned_libraries) {
            if (d.destroy_pipeline != nullptr) {
                d.destroy_pipeline(device, lib, nullptr);
            }
        }
        for (VkShaderModule mod : owned_modules) {
            if (d.destroy_shader_module != nullptr) {
                d.destroy_shader_module(device, mod, nullptr);
            }
        }
        for (void* chain : pnext_copies) {
            vku::FreePnextChain(chain);
        }
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        if (auto it = state.graphics_pipelines.find(original);
            it != state.graphics_pipelines.end()) {
            if (HeapVariantEntry* existing = it->second.FindHeapVariantMutable(key);
                existing != nullptr) {
                existing->attempted = true;
                existing->pipeline = VK_NULL_HANDLE;
            } else {
                HeapVariantEntry failed{};
                failed.key = key;
                failed.attempted = true;
                it->second.heap_variants.push_back(failed);
            }
        }
        return VK_NULL_HANDLE;
    }

    VkPipeline variant = VK_NULL_HANDLE;
    if ((any_modified || baked_vp_modified) && d.create_graphics_pipelines != nullptr) {
        StripFailOnCompileRequiredFlags(&info.flags, const_cast<void*>(info.pNext));
        const VkResult res =
            d.create_graphics_pipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &variant);
        if (res != VK_SUCCESS) {
            variant = VK_NULL_HANDLE;
            static std::atomic<bool> logged_gfx_fail{false};
            if (!logged_gfx_fail.exchange(true, std::memory_order_relaxed)) {
                Log("drs_viewport: heap-mode graphics variant creation failed (res=%d, "
                    "scaled=%d, native_aa=%d), falling back\n",
                    static_cast<int>(res), req.scaled_viewport ? 1 : 0,
                    req.native_aa_temporal ? 1 : 0);
            }
        }
    }
    for (void* chain : pnext_copies) {
        vku::FreePnextChain(chain);
    }

    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    const auto it = state.graphics_pipelines.find(original);
    if (it == state.graphics_pipelines.end()) {
        if (variant != VK_NULL_HANDLE && d.destroy_pipeline != nullptr) {
            d.destroy_pipeline(device, variant, nullptr);
        }
        for (VkPipeline lib : owned_libraries) {
            if (d.destroy_pipeline != nullptr) {
                d.destroy_pipeline(device, lib, nullptr);
            }
        }
        for (VkShaderModule mod : owned_modules) {
            if (d.destroy_shader_module != nullptr) {
                d.destroy_shader_module(device, mod, nullptr);
            }
        }
        return VK_NULL_HANDLE;
    }
    GraphicsPipelineRecord& rec = it->second;
    if (const HeapVariantEntry* existing = rec.FindHeapVariant(key);
        existing != nullptr && existing->attempted) {
        if (variant != VK_NULL_HANDLE && d.destroy_pipeline != nullptr) {
            d.destroy_pipeline(device, variant, nullptr);
        }
        for (VkPipeline lib : owned_libraries) {
            if (d.destroy_pipeline != nullptr) {
                d.destroy_pipeline(device, lib, nullptr);
            }
        }
        for (VkShaderModule mod : owned_modules) {
            if (d.destroy_shader_module != nullptr) {
                d.destroy_shader_module(device, mod, nullptr);
            }
        }
        if (out_entry != nullptr) {
            *out_entry = *existing;
        }
        return existing->pipeline;
    }
    HeapVariantEntry created{};
    created.key = key;
    created.pipeline = variant;
    created.attempted = true;
    created.has_vs_jitter = variant != VK_NULL_HANDLE && vs_jitter_patched;
    created.has_object_mv = variant != VK_NULL_HANDLE && omv_vs.modified;
    created.has_reactive = variant != VK_NULL_HANDLE && reactive_patched;
    if (HeapVariantEntry* slot = rec.FindHeapVariantMutable(key); slot != nullptr) {
        *slot = created;
    } else {
        rec.heap_variants.push_back(created);
    }
    if (created.has_vs_jitter) {
        rec.vs_jitter_variants.push_back(variant);
    }
    if (created.has_object_mv) {
        rec.obj_mv_variants.push_back(variant);
    }
    if (created.has_reactive) {
        rec.reactive_variants.push_back(variant);
    }
    state.pipe_epoch.fetch_add(1, std::memory_order_acq_rel);
    if (variant != VK_NULL_HANDLE && any_modified) {
        const uint32_t total = patched_shaders.fetch_add(1, std::memory_order_relaxed) + 1;
        FramePipeline::Synthesized::SetDrsPatchedShaders(total);
    }
    for (VkPipeline lib : owned_libraries) {
        rec.owned_libraries.push_back(lib);
    }
    for (VkShaderModule mod : owned_modules) {
        rec.drs_modules.push_back(mod);
    }
    if (out_entry != nullptr) {
        *out_entry = created;
    }
    return variant;
}

VkPipeline GetOrCreateNativeAaGraphicsVariant(VkPipeline original, bool* out_has_vs_jitter) {
    if (out_has_vs_jitter != nullptr) {
        *out_has_vs_jitter = false;
    }
    std::unique_ptr<vku::safe_VkGraphicsPipelineCreateInfo> info_copy;
    std::vector<std::shared_ptr<const std::vector<uint32_t>>> stage_code;
    std::vector<bool> stage_has_code;
    VkPipeline orig_pre_rast_lib = VK_NULL_HANDLE;
    std::unique_ptr<vku::safe_VkGraphicsPipelineCreateInfo> pre_lib_info_copy;
    std::shared_ptr<const std::vector<uint32_t>> lib_pre_code;
    uint32_t lib_pre_idx = UINT32_MAX;
    bool skip_vs_jitter = false;
    VkDevice device = VK_NULL_HANDLE;
    {
        GlobalState& state = State();
        std::shared_lock guard{state.mutex};
        const auto it = state.graphics_pipelines.find(original);
        if (it == state.graphics_pipelines.end()) {
            return VK_NULL_HANDLE;
        }
        const GraphicsPipelineRecord& rec = it->second;
        bool attempted = false;
        const VkPipeline existing = rec.native_aa_jitter.Load(&attempted);
        if (attempted) {
            if (out_has_vs_jitter != nullptr) {
                *out_has_vs_jitter = existing != VK_NULL_HANDLE;
            }
            return existing;
        }
    }
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        const auto it = state.graphics_pipelines.find(original);
        if (it == state.graphics_pipelines.end()) {
            return VK_NULL_HANDLE;
        }
        GraphicsPipelineRecord& rec = it->second;
        bool attempted = false;
        const VkPipeline existing = rec.native_aa_jitter.Load(&attempted);
        if (attempted) {
            if (out_has_vs_jitter != nullptr) {
                *out_has_vs_jitter = existing != VK_NULL_HANDLE;
            }
            return existing;
        }
        if (rec.create_info == nullptr || rec.is_ui || rec.is_shadow ||
            (rec.fs_hash != 0 && DrsProfile::IsNativeFs(rec.fs_hash))) {
            rec.native_aa_jitter.StoreAttempted(VK_NULL_HANDLE);
            state.pipe_epoch.fetch_add(1, std::memory_order_acq_rel);
            return VK_NULL_HANDLE;
        }
        info_copy = std::make_unique<vku::safe_VkGraphicsPipelineCreateInfo>(*rec.create_info);
        stage_code = rec.stage_code;
        stage_has_code = rec.stage_has_code;
        device = rec.device;
        skip_vs_jitter = rec.depth_test_off || rec.skip_vs_jitter;
        if (!rec.has_pre_rast_stage && !rec.libraries.empty()) {
            bool lib_skip_vs_jitter = false;
            FindPreRastLibraryLocked(state, rec.libraries, 0, &orig_pre_rast_lib,
                                     &pre_lib_info_copy, &lib_pre_code, &lib_pre_idx, nullptr,
                                     &lib_skip_vs_jitter);
            skip_vs_jitter = skip_vs_jitter || lib_skip_vs_jitter;
        }
    }
    const DeviceData& d = Device(device);
    if (skip_vs_jitter || !FramePipeline::Synthesized::ConfiguredProjectionVsJitter() ||
        !DrsHeap::SupportsLayerJitterPush(device) || d.create_shader_module == nullptr ||
        d.create_graphics_pipelines == nullptr) {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        if (const auto it = state.graphics_pipelines.find(original);
            it != state.graphics_pipelines.end()) {
            it->second.native_aa_jitter.StoreAttempted(VK_NULL_HANDLE);
            state.pipe_epoch.fetch_add(1, std::memory_order_acq_rel);
        }
        return VK_NULL_HANDLE;
    }

    VkGraphicsPipelineCreateInfo info = *info_copy->ptr();
    std::vector<VkPipelineShaderStageCreateInfo> stages;
    std::vector<void*> pnext_copies;
    std::vector<VkShaderModule> owned_modules;
    std::vector<VkPipeline> owned_libraries;
    bool patched = false;
    if (info.pStages != nullptr) {
        stages.assign(info.pStages, info.pStages + info.stageCount);
        constexpr VkShaderStageFlagBits kPreRastStages[] = {
            VK_SHADER_STAGE_GEOMETRY_BIT,
            VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
            VK_SHADER_STAGE_VERTEX_BIT,
        };
        uint32_t pre_rast_idx = UINT32_MAX;
        for (VkShaderStageFlagBits target_stage : kPreRastStages) {
            for (uint32_t s = 0; s < info.stageCount; ++s) {
                if (stages[s].stage == target_stage) {
                    pre_rast_idx = s;
                    break;
                }
            }
            if (pre_rast_idx != UINT32_MAX) {
                break;
            }
        }
        if (pre_rast_idx != UINT32_MAX && pre_rast_idx < stage_has_code.size() &&
            stage_has_code[pre_rast_idx] && stage_code[pre_rast_idx] != nullptr) {
            DrsSpirv::VertexJitterRewriteResult jrw = DrsSpirv::RewritePreRastPositionJitter(
                stage_code[pre_rast_idx]->data(), stage_code[pre_rast_idx]->size() * 4,
                DrsHeap::kLayerJitterPushOffset);
            if (jrw.modified && !jrw.words.empty()) {
                VkShaderModuleCreateInfo module_info{};
                module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
                module_info.codeSize = jrw.words.size() * 4;
                module_info.pCode = jrw.words.data();
                VkShaderModule mod = VK_NULL_HANDLE;
                if (d.create_shader_module(device, &module_info, nullptr, &mod) == VK_SUCCESS &&
                    mod != VK_NULL_HANDLE) {
                    owned_modules.push_back(mod);
                    stages[pre_rast_idx].module = mod;
                    void* kept = StripInlineShaderModulePnext(stages[pre_rast_idx].pNext);
                    if (kept != nullptr) {
                        pnext_copies.push_back(kept);
                    }
                    stages[pre_rast_idx].pNext = kept;
                    info.pStages = stages.data();
                    patched = true;
                }
            }
        }
    }
    if (!patched && orig_pre_rast_lib != VK_NULL_HANDLE && pre_lib_info_copy != nullptr &&
        lib_pre_code != nullptr) {
        VkGraphicsPipelineCreateInfo pre_info = *pre_lib_info_copy->ptr();
        if (pre_info.pStages != nullptr && lib_pre_idx < pre_info.stageCount) {
            DrsSpirv::VertexJitterRewriteResult jrw = DrsSpirv::RewritePreRastPositionJitter(
                lib_pre_code->data(), lib_pre_code->size() * 4, DrsHeap::kLayerJitterPushOffset);
            if (jrw.modified && !jrw.words.empty()) {
                VkShaderModuleCreateInfo module_info{};
                module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
                module_info.codeSize = jrw.words.size() * 4;
                module_info.pCode = jrw.words.data();
                VkShaderModule mod = VK_NULL_HANDLE;
                if (d.create_shader_module(device, &module_info, nullptr, &mod) == VK_SUCCESS &&
                    mod != VK_NULL_HANDLE) {
                    owned_modules.push_back(mod);
                    std::vector<VkPipelineShaderStageCreateInfo> pre_stages(
                        pre_info.pStages, pre_info.pStages + pre_info.stageCount);
                    pre_stages[lib_pre_idx].module = mod;
                    void* kept = StripInlineShaderModulePnext(pre_stages[lib_pre_idx].pNext);
                    if (kept != nullptr) {
                        pnext_copies.push_back(kept);
                    }
                    pre_stages[lib_pre_idx].pNext = kept;
                    pre_info.pStages = pre_stages.data();
                    StripFailOnCompileRequiredFlags(&pre_info.flags,
                                                    const_cast<void*>(pre_info.pNext));
                    VkPipeline patched_pre_lib = VK_NULL_HANDLE;
                    if (d.create_graphics_pipelines(device, VK_NULL_HANDLE, 1, &pre_info, nullptr,
                                                    &patched_pre_lib) == VK_SUCCESS &&
                        patched_pre_lib != VK_NULL_HANDLE) {
                        owned_libraries.push_back(patched_pre_lib);
                        if (ReplaceLibraryInChain(const_cast<void*>(info.pNext), orig_pre_rast_lib,
                                                  patched_pre_lib)) {
                            patched = true;
                        }
                    }
                }
            }
        }
    }

    VkPipeline variant = VK_NULL_HANDLE;
    if (patched) {
        StripFailOnCompileRequiredFlags(&info.flags, const_cast<void*>(info.pNext));
        if (d.create_graphics_pipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &variant) !=
            VK_SUCCESS) {
            variant = VK_NULL_HANDLE;
        }
    }
    for (void* chain : pnext_copies) {
        vku::FreePnextChain(chain);
    }

    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    const auto it = state.graphics_pipelines.find(original);
    if (it == state.graphics_pipelines.end()) {
        if (variant != VK_NULL_HANDLE && d.destroy_pipeline != nullptr) {
            d.destroy_pipeline(device, variant, nullptr);
        }
        for (VkPipeline lib : owned_libraries) {
            if (d.destroy_pipeline != nullptr) {
                d.destroy_pipeline(device, lib, nullptr);
            }
        }
        for (VkShaderModule mod : owned_modules) {
            if (d.destroy_shader_module != nullptr) {
                d.destroy_shader_module(device, mod, nullptr);
            }
        }
        return VK_NULL_HANDLE;
    }
    GraphicsPipelineRecord& rec = it->second;
    bool naa_attempted = false;
    const VkPipeline naa_existing = rec.native_aa_jitter.Load(&naa_attempted);
    if (naa_attempted) {
        if (variant != VK_NULL_HANDLE && d.destroy_pipeline != nullptr) {
            d.destroy_pipeline(device, variant, nullptr);
        }
        for (VkPipeline lib : owned_libraries) {
            if (d.destroy_pipeline != nullptr) {
                d.destroy_pipeline(device, lib, nullptr);
            }
        }
        for (VkShaderModule mod : owned_modules) {
            if (d.destroy_shader_module != nullptr) {
                d.destroy_shader_module(device, mod, nullptr);
            }
        }
        if (out_has_vs_jitter != nullptr) {
            *out_has_vs_jitter = naa_existing != VK_NULL_HANDLE;
        }
        return naa_existing;
    }
    rec.native_aa_jitter.StoreAttempted(variant);
    state.pipe_epoch.fetch_add(1, std::memory_order_acq_rel);
    if (variant != VK_NULL_HANDLE) {
        rec.vs_jitter_variants.push_back(variant);
        const uint32_t total = patched_shaders.fetch_add(1, std::memory_order_relaxed) + 1;
        FramePipeline::Synthesized::SetDrsPatchedShaders(total);
    }
    for (VkPipeline lib : owned_libraries) {
        rec.owned_libraries.push_back(lib);
    }
    for (VkShaderModule mod : owned_modules) {
        rec.drs_modules.push_back(mod);
    }
    if (out_has_vs_jitter != nullptr) {
        *out_has_vs_jitter = variant != VK_NULL_HANDLE;
    }
    return variant;
}

VkPipeline GetOrCreateHeapComputeVariant(VkPipeline original, bool post_upscale) {
    std::unique_ptr<vku::safe_VkComputePipelineCreateInfo> info_copy;
    std::shared_ptr<const std::vector<uint32_t>> code;
    std::vector<VkDescriptorSetAndBindingMappingEXT> base_maps;
    bool has_code = false;
    VkDevice device = VK_NULL_HANDLE;
    {
        GlobalState& state = State();
        std::shared_lock guard{state.mutex};
        const auto it = state.compute_pipelines.find(original);
        if (it == state.compute_pipelines.end() || !it->second.is_descriptor_heap) {
            return VK_NULL_HANDLE;
        }
        const AtomicPipelineSlot& slot =
            post_upscale ? it->second.heap_post_variant : it->second.heap_variant;
        bool attempted = false;
        const VkPipeline existing = slot.Load(&attempted);
        if (attempted) {
            return existing;
        }
    }
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        const auto it = state.compute_pipelines.find(original);
        if (it == state.compute_pipelines.end() || !it->second.is_descriptor_heap) {
            return VK_NULL_HANDLE;
        }
        ComputePipelineRecord& rec = it->second;
        const AtomicPipelineSlot& slot =
            post_upscale ? rec.heap_post_variant : rec.heap_variant;
        bool attempted = false;
        const VkPipeline existing = slot.Load(&attempted);
        if (attempted) {
            return existing;
        }
        if (rec.create_info == nullptr) {
            return VK_NULL_HANDLE;
        }
        info_copy = std::make_unique<vku::safe_VkComputePipelineCreateInfo>(*rec.create_info);
        code = rec.stage_code;
        has_code = rec.has_stage_code && code != nullptr;
        base_maps = rec.stage_mappings.mappings;
        device = rec.device;
    }
    const uint64_t table_bda = DrsHeap::TableAddress(device, post_upscale);
    const uint32_t desc_words = DrsHeap::DescriptorWords(device, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
    const DeviceData& d = Device(device);
    VkComputePipelineCreateInfo info = *info_copy->ptr();
    VkShaderModule module = VK_NULL_HANDLE;
    void* kept = nullptr;
    bool modified = false;
    std::vector<VkDescriptorSetAndBindingMappingEXT> extended_mappings;
    VkShaderDescriptorSetAndBindingMappingInfoEXT extended_map_info{};
    if (has_code && table_bda != 0 && desc_words != 0 && d.create_shader_module != nullptr) {
        if (base_maps.empty()) {
            base_maps = ExtractStageMappings(info.stage.pNext);
        }
        const std::vector<uint64_t> eligible = FindEligibleHeapImageBindings(base_maps);
        if (!eligible.empty()) {
            const uint32_t synth_set = ChooseUnusedHeapSynthSet(base_maps);
            DrsSpirv::HeapRewriteResult rw = DrsSpirv::RewriteHeapTable(
                code->data(), code->size() * 4, table_bda, desc_words, synth_set, 0, &eligible,
                true, false, DrsHeap::UseHash64(device));
            if (rw.modified && !rw.words.empty()) {
                DumpPatchedSpirv("heap_comp", rw.words);
                VkShaderModuleCreateInfo module_info{};
                module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
                module_info.codeSize = rw.words.size() * 4;
                module_info.pCode = rw.words.data();
                if (d.create_shader_module(device, &module_info, nullptr, &module) == VK_SUCCESS &&
                    module != VK_NULL_HANDLE) {
                    info.stage.module = module;
                    info.stage.pNext = BuildHeapExtendedStagePnext(
                        info.stage.pNext, base_maps, rw.patched_bindings, &extended_mappings,
                        &extended_map_info, &kept);
                    modified = true;
                } else {
                    module = VK_NULL_HANDLE;
                }
            }
        }
    }
    VkPipeline variant = VK_NULL_HANDLE;
    if (modified && d.create_compute_pipelines != nullptr) {
        StripFailOnCompileRequiredFlags(&info.flags, const_cast<void*>(info.pNext));
        if (d.create_compute_pipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &variant) !=
            VK_SUCCESS) {
            variant = VK_NULL_HANDLE;
        }
    }
    if (kept != nullptr) {
        vku::FreePnextChain(kept);
    }

    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    const auto it = state.compute_pipelines.find(original);
    if (it == state.compute_pipelines.end()) {
        if (variant != VK_NULL_HANDLE && d.destroy_pipeline != nullptr) {
            d.destroy_pipeline(device, variant, nullptr);
        }
        if (module != VK_NULL_HANDLE && d.destroy_shader_module != nullptr) {
            d.destroy_shader_module(device, module, nullptr);
        }
        return VK_NULL_HANDLE;
    }
    ComputePipelineRecord& rec = it->second;
    AtomicPipelineSlot& slot = post_upscale ? rec.heap_post_variant : rec.heap_variant;
    bool attempted = false;
    const VkPipeline existing = slot.Load(&attempted);
    if (attempted) {
        if (variant != VK_NULL_HANDLE && d.destroy_pipeline != nullptr) {
            d.destroy_pipeline(device, variant, nullptr);
        }
        if (module != VK_NULL_HANDLE && d.destroy_shader_module != nullptr) {
            d.destroy_shader_module(device, module, nullptr);
        }
        return existing;
    }
    slot.StoreAttempted(variant);
    state.pipe_epoch.fetch_add(1, std::memory_order_acq_rel);
    if (variant != VK_NULL_HANDLE) {
        const uint32_t total = patched_shaders.fetch_add(1, std::memory_order_relaxed) + 1;
        FramePipeline::Synthesized::SetDrsPatchedShaders(total);
    }
    if (module != VK_NULL_HANDLE) {
        rec.drs_modules.push_back(module);
    }
    return variant;
}

void NoteGraphicsPipelines(VkDevice device, uint32_t count,
                           const VkGraphicsPipelineCreateInfo* infos, const VkPipeline* pipelines) {
    if (!Active() || infos == nullptr || pipelines == nullptr || count == 0) {
        return;
    }
    const DeviceData& d = Device(device);
    for (uint32_t i = 0; i < count; ++i) {
        if (pipelines[i] == VK_NULL_HANDLE) {
            continue;
        }
        Catalog::PipelineSnapshot snapshot;
        const bool known = Catalog::LookupPipeline(pipelines[i], &snapshot);
        std::vector<RoleVerdict> roles;
        if (known) {
            roles = Catalog::ClassifyStages(snapshot.all_stages, snapshot.facts);
        }

        GraphicsPipelineRecord rec;
        rec.device = device;
        rec.original = pipelines[i];
        if (known) {
            rec.catalog_id = snapshot.id;
            rec.depth_test_off = snapshot.facts.depth_known && !snapshot.facts.depth_test;
            rec.depth_write_off = snapshot.facts.depth_known && !snapshot.facts.depth_write;
            rec.depth_compare_known = snapshot.facts.depth_compare_known;
            rec.depth_compare = static_cast<VkCompareOp>(snapshot.facts.depth_compare);
            rec.blend0_on = snapshot.facts.blend_known && !snapshot.facts.blend_enabled.empty() &&
                            snapshot.facts.blend_enabled[0];
            rec.fullscreen_vertex = snapshot.facts.fullscreen_vertex;
            if (!roles.empty() && roles[0].confidence >= 0.70f &&
                (roles[0].role == "lighting_composite" || roles[0].role == "tonemap" ||
                 roles[0].role == "postfx" || roles[0].role == "ui_2d" ||
                 roles[0].role == "upscaler" || roles[0].role == "taa")) {
                rec.role_skip_vs_jitter = true;
            }
            for (const Catalog::StageRef& sr : snapshot.all_stages) {
                if (sr.stage == Stage::Vertex && rec.vs_hash == 0) {
                    rec.vs_hash = sr.hash;
                } else if (sr.stage == Stage::Fragment && rec.fs_hash == 0) {
                    rec.fs_hash = sr.hash;
                }
            }
        }
        if (rec.fs_hash != 0 && DrsProfile::IsUiFragmentShader(rec.fs_hash)) {
            rec.is_ui = true;
        }
        // Only the primary role decides UI: a tonemap/composite shader that samples a texture and
        // writes a full-screen quad often carries a weak secondary ui_2d guess, and marking such a
        // 3D/G-buffer pipeline as UI turns the first colour pass after it into a false pre-UI
        // boundary (the scene is upscaled in place before lighting/tonemap ever ran).
        const bool has_depth_attachment =
            known && snapshot.facts.valid && snapshot.facts.depth_format != 0;
        rec.role_ui2d = !roles.empty() && roles[0].role == "ui_2d" && roles[0].confidence >= 0.70f;
        if (!has_depth_attachment && !roles.empty() && roles[0].role == "ui_2d" &&
            roles[0].confidence >= 0.70f) {
            rec.is_ui = true;
        }
        for (const RoleVerdict& role : roles) {
            if (role.role == "shadow") {
                // RuleShadow also fires for every depth-only pipeline (confidence 0.9),
                // Z-prepasses included. Only frame-context evidence of a shadow target (0.92+,
                // square POT) may block DRS here; scene-sized prepasses are judged by their pass
                // targets in BeginRenderPass/BeginRendering.
                if (role.confidence >= 0.92f) {
                    rec.is_shadow = true;
                }
            }
        }
        if (known && snapshot.facts.valid && snapshot.facts.color_formats.empty() &&
            IsDepthFormat(snapshot.facts.depth_format)) {
            // Depth-only: a scene-sized Z-prepass unless the pass target checks prove a shadow
            // map (square POT target or a frame-context shadow pipeline).
            rec.is_depth_only = true;
        }

        if (infos[i].pDynamicState != nullptr) {
            for (uint32_t s = 0; s < infos[i].pDynamicState->dynamicStateCount; ++s) {
                const VkDynamicState ds = infos[i].pDynamicState->pDynamicStates[s];
                if (ds == VK_DYNAMIC_STATE_VIEWPORT) {
                    rec.has_dynamic_viewport = true;
                } else if (ds == VK_DYNAMIC_STATE_SCISSOR) {
                    rec.has_dynamic_scissor = true;
                } else if (ds == VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT) {
                    rec.has_dynamic_viewport_with_count = true;
                } else if (ds == VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT) {
                    rec.has_dynamic_scissor_with_count = true;
                }
            }
        }
        if (infos[i].pViewportState != nullptr) {
            rec.has_viewport_state = true;
            const VkPipelineViewportStateCreateInfo& vs = *infos[i].pViewportState;
            if (vs.pViewports != nullptr && vs.viewportCount > 0) {
                rec.static_viewports.assign(vs.pViewports, vs.pViewports + vs.viewportCount);
            }
            if (vs.pScissors != nullptr && vs.scissorCount > 0) {
                rec.static_scissors.assign(vs.pScissors, vs.pScissors + vs.scissorCount);
            }
        }
        // A depth-only pipeline whose baked viewport is a square power-of-two (1024x1024 shadow
        // map, 4096x4096 cascaded atlas) is a shadow pass, not a scene-sized Z-prepass.
        if (rec.is_depth_only && !rec.static_viewports.empty()) {
            const uint32_t vw = static_cast<uint32_t>(
                std::llround(std::fabs(static_cast<double>(rec.static_viewports[0].width))));
            const uint32_t vh = static_cast<uint32_t>(
                std::llround(std::fabs(static_cast<double>(rec.static_viewports[0].height))));
            if (vw == vh && vw >= 256 && IsPowerOfTwoExtent(vw)) {
                rec.is_shadow = true;
            }
        }

        uint32_t render_w = 0, render_h = 0, display_w = 0, display_h = 0;
        float scale_x = 1.0f, scale_y = 1.0f;
        std::vector<std::vector<uint32_t>> stage_codes(infos[i].stageCount);
        std::vector<std::shared_ptr<const std::vector<uint32_t>>> stage_shared(infos[i].stageCount);
        std::vector<bool> has_stage_code(infos[i].stageCount, false);
        std::vector<StageDescriptorMappings> stage_mappings(infos[i].stageCount);
        {
            GlobalState& state = State();
            std::scoped_lock guard{state.mutex};
            EnsureDevicePoolLocked(state, device);
            uint32_t hint_w = 0;
            uint32_t hint_h = 0;
            if (!rec.static_viewports.empty()) {
                hint_w = static_cast<uint32_t>(
                    std::llround(std::fabs(static_cast<double>(rec.static_viewports[0].width))));
                hint_h = static_cast<uint32_t>(
                    std::llround(std::fabs(static_cast<double>(rec.static_viewports[0].height))));
            }
            float raw_scale_x = 1.0f, raw_scale_y = 1.0f;
            ResolveExtentsLocked(state, hint_w, hint_h, &render_w, &render_h, &display_w,
                                 &display_h, &scale_x, &scale_y, &raw_scale_x, &raw_scale_y);
            // A pipeline with a baked scene-sized viewport compresses exactly this target. Prefer
            // that target over the (possibly wider) swapchain so the patched shader UV scale equals
            // the pass viewport scale; dynamic-viewport games keep the swapchain-based scale.
            if (hint_w != 0 && hint_h != 0 && (hint_w != display_w || hint_h != display_h) &&
                IsFullSceneTargetExtent(hint_w, hint_h, display_w, display_h, 0, 0, true, true)) {
                const uint32_t hint_rw =
                    FramePipeline::Synthesized::ScaledEven(hint_w, raw_scale_x);
                const uint32_t hint_rh =
                    FramePipeline::Synthesized::ScaledEven(hint_h, raw_scale_y);
                if (hint_rw < hint_w || hint_rh < hint_h) {
                    render_w = hint_rw;
                    render_h = hint_rh;
                    display_w = hint_w;
                    display_h = hint_h;
                    scale_x = static_cast<float>(hint_rw) / static_cast<float>(hint_w);
                    scale_y = static_cast<float>(hint_rh) / static_cast<float>(hint_h);
                }
            }
            for (uint32_t s = 0; s < infos[i].stageCount; ++s) {
                if (infos[i].pStages != nullptr) {
                    // Keep every stage's SPIR-V: mask variants are compiled lazily at draw time,
                    // long after the application may have destroyed the module handles it passed
                    // to vkCreateGraphicsPipelines (allowed by the spec and common in DXVK).
                    has_stage_code[s] = ExtractStageSpirvLocked(
                        state, infos[i].pStages[s], &stage_codes[s], &stage_shared[s]);
                    ExtractDescriptorMappingsFromChain(infos[i].pStages[s].pNext,
                                                       &stage_mappings[s]);
                    if (stage_mappings[s].mappings.empty() &&
                        infos[i].pStages[s].module != VK_NULL_HANDLE) {
                        const auto mit =
                            state.shader_module_mappings.find(infos[i].pStages[s].module);
                        if (mit != state.shader_module_mappings.end()) {
                            stage_mappings[s] = mit->second;
                        }
                    }
                    const VkShaderStageFlagBits st_bit = infos[i].pStages[s].stage;
                    if (st_bit == VK_SHADER_STAGE_FRAGMENT_BIT) {
                        rec.has_fragment_stage = true;
                        rec.fragment_stage_index = s;
                    } else if (st_bit == VK_SHADER_STAGE_GEOMETRY_BIT) {
                        rec.has_pre_rast_stage = true;
                        rec.pre_rast_stage_index = s;
                    } else if (st_bit == VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT &&
                               (!rec.has_pre_rast_stage ||
                                infos[i].pStages[rec.pre_rast_stage_index].stage !=
                                    VK_SHADER_STAGE_GEOMETRY_BIT)) {
                        rec.has_pre_rast_stage = true;
                        rec.pre_rast_stage_index = s;
                    } else if (st_bit == VK_SHADER_STAGE_VERTEX_BIT && !rec.has_pre_rast_stage) {
                        rec.has_pre_rast_stage = true;
                        rec.pre_rast_stage_index = s;
                    }
                }
            }
            rec.has_depth_attachment_info =
                has_depth_attachment || HasDepthAttachment(infos[i].pNext);
            for (auto* node = static_cast<const VkBaseInStructure*>(infos[i].pNext); node;
                 node = node->pNext) {
                if (node->sType != VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR) {
                    continue;
                }
                const auto* lib_info =
                    reinterpret_cast<const VkPipelineLibraryCreateInfoKHR*>(node);
                if (lib_info->pLibraries == nullptr) {
                    continue;
                }
                for (uint32_t l = 0; l < lib_info->libraryCount; ++l) {
                    const VkPipeline lib_handle = lib_info->pLibraries[l];
                    if (lib_handle == VK_NULL_HANDLE) {
                        continue;
                    }
                    rec.libraries.push_back(lib_handle);
                    const auto lit = state.graphics_pipelines.find(lib_handle);
                    if (lit == state.graphics_pipelines.end()) {
                        continue;
                    }
                    const GraphicsPipelineRecord& lib_rec = lit->second;
                    rec.has_dynamic_viewport =
                        rec.has_dynamic_viewport || lib_rec.has_dynamic_viewport;
                    rec.has_dynamic_scissor =
                        rec.has_dynamic_scissor || lib_rec.has_dynamic_scissor;
                    rec.has_dynamic_viewport_with_count =
                        rec.has_dynamic_viewport_with_count ||
                        lib_rec.has_dynamic_viewport_with_count;
                    rec.has_dynamic_scissor_with_count =
                        rec.has_dynamic_scissor_with_count ||
                        lib_rec.has_dynamic_scissor_with_count;
                    rec.has_viewport_state = rec.has_viewport_state || lib_rec.has_viewport_state;
                    if (rec.static_viewports.empty() && !lib_rec.static_viewports.empty()) {
                        rec.static_viewports = lib_rec.static_viewports;
                    }
                    if (rec.static_scissors.empty() && !lib_rec.static_scissors.empty()) {
                        rec.static_scissors = lib_rec.static_scissors;
                    }
                    rec.has_sampled_image_bindings =
                        rec.has_sampled_image_bindings || lib_rec.has_sampled_image_bindings;
                    if (!lib_rec.push_address_ubos.empty()) {
                        rec.push_address_ubos.insert(rec.push_address_ubos.end(),
                                                     lib_rec.push_address_ubos.begin(),
                                                     lib_rec.push_address_ubos.end());
                    }
                    if (!rec.vs_semantics.valid && lib_rec.vs_semantics.valid) {
                        rec.vs_semantics = lib_rec.vs_semantics;
                    }
                    if (!rec.fs_semantics.valid && lib_rec.fs_semantics.valid) {
                        rec.fs_semantics = lib_rec.fs_semantics;
                    }
                    if (rec.vs_hash == 0) {
                        rec.vs_hash = lib_rec.vs_hash;
                    }
                    if (rec.fs_hash == 0) {
                        rec.fs_hash = lib_rec.fs_hash;
                    }
                    rec.has_depth_attachment_info =
                        rec.has_depth_attachment_info || lib_rec.has_depth_attachment_info;
                    rec.depth_test_off = rec.depth_test_off || lib_rec.depth_test_off;
                    rec.depth_write_off = rec.depth_write_off || lib_rec.depth_write_off;
                    if (!rec.depth_compare_known && lib_rec.depth_compare_known) {
                        rec.depth_compare_known = true;
                        rec.depth_compare = lib_rec.depth_compare;
                    }
                    rec.blend0_on = rec.blend0_on || lib_rec.blend0_on;
                    if (!rec.blend0 && lib_rec.blend0) {
                        rec.blend0 = lib_rec.blend0;
                    }
                    rec.skip_vs_jitter = rec.skip_vs_jitter || lib_rec.skip_vs_jitter;
                    rec.vs_has_matrix = rec.vs_has_matrix || lib_rec.vs_has_matrix;
                    rec.fullscreen_vertex = rec.fullscreen_vertex || lib_rec.fullscreen_vertex;
                    rec.role_skip_vs_jitter = rec.role_skip_vs_jitter || lib_rec.role_skip_vs_jitter;
                    rec.semantic_skip_vs_jitter =
                        rec.semantic_skip_vs_jitter || lib_rec.semantic_skip_vs_jitter;
                    rec.semantic_ui2d = rec.semantic_ui2d || lib_rec.semantic_ui2d;
                    rec.semantic_skybox = rec.semantic_skybox || lib_rec.semantic_skybox;
                    rec.semantic_alpha_test_or_proc =
                        rec.semantic_alpha_test_or_proc || lib_rec.semantic_alpha_test_or_proc;
                    rec.role_ui2d = rec.role_ui2d || lib_rec.role_ui2d;
                }
            }
            if (infos[i].renderPass != VK_NULL_HANDLE) {
                RenderPassRecord& rp = state.render_passes[infos[i].renderPass];
                if (rec.is_ui) {
                    rp.has_ui_pipeline = true;
                } else if (rec.is_shadow) {
                    rp.has_shadow_pipeline = true;
                } else if (rec.is_depth_only) {
                    rp.has_depth_prepass_pipeline = true;
                } else {
                    rp.has_scene_pipeline = true;
                }
            }
        }

        rec.scale_x = scale_x;
        rec.scale_y = scale_y;
        rec.render_w = render_w;
        rec.render_h = render_h;
        rec.display_w = display_w;
        rec.display_h = display_h;

        const PipelineCreateFlags2 effective_flags =
            GetEffectivePipelineCreateFlags(infos[i].flags, infos[i].pNext);
        bool is_library = (effective_flags & VK_PIPELINE_CREATE_LIBRARY_BIT_KHR) != 0;
#ifdef VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR
        is_library = is_library || (effective_flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR) != 0;
#endif
        rec.is_library = is_library;
#ifdef VK_EXT_descriptor_heap
        rec.is_descriptor_heap =
            (effective_flags & VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT) != 0;
#endif
        const bool has_scale =
            std::fabs(scale_x - 1.0f) > 1e-4f || std::fabs(scale_y - 1.0f) > 1e-4f;
        if (!rec.is_ui && !rec.is_shadow) {
            // Shader variants are created lazily: the exact (set, binding) bindings that hold DRS
            // render targets are only known at draw time, and patch every other sampled texture
            // would shift material UVs and alpha masks. The retained create infos and stage code
            // let a new mask be compiled when it first appears, even for GPL libraries/pipelines
            // created before the first swapchain or while render_scale == 1.0.
            const bool color_attachment =
                infos[i].renderPass != VK_NULL_HANDLE || HasColorAttachment(infos[i].pNext);
            const bool depth_attachment =
                infos[i].renderPass != VK_NULL_HANDLE || HasDepthAttachment(infos[i].pNext);
            rec.create_info = std::make_unique<vku::safe_VkGraphicsPipelineCreateInfo>(
                &infos[i], color_attachment, depth_attachment);
            const auto* blend = rec.create_info->ptr()->pColorBlendState;
            if (blend != nullptr && blend->attachmentCount > 0 && blend->pAttachments != nullptr) {
                rec.blend0 = blend->pAttachments[0];
            }
            for (const auto& code : stage_shared) {
                if (code != nullptr && SpirvHasSampledImage(*code)) {
                    rec.has_sampled_image_bindings = true;
                    break;
                }
            }
            rec.stage_code = std::move(stage_shared);
            rec.stage_has_code = std::move(has_stage_code);
            // Fullscreen/post-process passes with depth test enabled (e.g. ALWAYS or skybox mask)
            // sample an already-jittered scene target via VS-interpolated UVs; jittering their
            // VS shifts the image a second time (2x).
            bool vs_reads_nothing = false;
            for (uint32_t s = 0; s < infos[i].stageCount; ++s) {
                if (infos[i].pStages == nullptr || s >= rec.stage_code.size() ||
                    rec.stage_code[s] == nullptr) {
                    continue;
                }
                if (infos[i].pStages[s].stage == VK_SHADER_STAGE_VERTEX_BIT) {
                    vs_reads_nothing = SpirvReadsNoResources(*rec.stage_code[s]);
                    if (SpirvHasMatrixType(*rec.stage_code[s])) {
                        rec.vs_has_matrix = true;
                    }
                    rec.vs_semantics =
                        TranslatorSemantics::AnalyzeModule(*rec.stage_code[s], rec.vs_hash);
                    if (vs_reads_nothing ||
                        (rec.vs_semantics.valid && rec.vs_semantics.skip_vs_jitter)) {
                        rec.semantic_skip_vs_jitter = true;
                    }
                    if (rec.vs_semantics.IsUi2D()) {
                        rec.semantic_ui2d = true;
                    }
                    if (rec.vs_semantics.IsSkybox()) {
                        rec.semantic_skybox = true;
                    }
                } else if (infos[i].pStages[s].stage == VK_SHADER_STAGE_FRAGMENT_BIT) {
                    rec.fs_semantics =
                        TranslatorSemantics::AnalyzeModule(*rec.stage_code[s], rec.fs_hash);
                    if (rec.fs_semantics.IsAlphaTest()) {
                        rec.semantic_alpha_test_or_proc = true;
                    }
                    if (rec.fs_semantics.IsUi2D()) {
                        rec.semantic_ui2d = true;
                    }
                }
            }
            if (!is_library && !rec.has_depth_attachment_info && rec.semantic_ui2d) {
                rec.role_ui2d = true;
                rec.is_ui = true;
            }
            if (rec.fs_hash != 0 && DrsProfile::IsNativeFs(rec.fs_hash)) {
                rec.skip_vs_jitter = true;
            }
            if (vs_reads_nothing || rec.semantic_skip_vs_jitter) {
                // Live Metaphor & PC games: pass-through fullscreen VS or ortho 2D UI VS with
                // SSA-proven w == 1.0 (even when binding UBOs/PushConstants) must never receive
                // 3D camera jitter, including when linked via GPL libraries.
                rec.skip_vs_jitter = true;
            }
            // Only geometry rendered against a depth attachment is jittered. D3D11 leaves the
            // default depth state (test+write on) on fullscreen/post passes that bind no depth;
            // jittering those shifts their fullscreen triangle, so they resample an already
            // jittered scene between texels (live Metaphor: input sharpness 1622 -> 721).
            if ((!is_library && !rec.has_depth_attachment_info) || rec.depth_test_off ||
                (rec.has_sampled_image_bindings && rec.depth_compare_known &&
                 rec.depth_compare == VK_COMPARE_OP_ALWAYS)) {
                rec.skip_vs_jitter = true;
            } else if (rec.role_skip_vs_jitter) {
                rec.skip_vs_jitter = true;
            } else if (rec.fullscreen_vertex && rec.has_sampled_image_bindings &&
                       (!rec.vs_has_matrix || rec.depth_write_off)) {
                rec.skip_vs_jitter = true;
            } else if (rec.vs_semantics.valid && !rec.vs_semantics.has_camera_binding &&
                       !rec.vs_semantics.has_projection_binding && !rec.vs_has_matrix) {
                rec.skip_vs_jitter = true;
            }

            if (has_scale && d.create_graphics_pipelines != nullptr) {
                VkGraphicsPipelineCreateInfo drs_info = infos[i];
                ScaledViewportStateStorage scaled_vp_storage;
                ApplyScaledViewportState(infos[i], rec.has_dynamic_viewport,
                                         rec.has_dynamic_scissor,
                                         rec.has_dynamic_viewport_with_count,
                                         rec.has_dynamic_scissor_with_count, scale_x, scale_y,
                                         render_w, render_h, display_w, display_h,
                                         &scaled_vp_storage, &drs_info);
                void* drs_pnext_copy =
                    drs_info.pNext != nullptr ? vku::SafePnextCopy(drs_info.pNext) : nullptr;
                if (drs_pnext_copy != nullptr) {
                    drs_info.pNext = drs_pnext_copy;
                }
                StripFailOnCompileRequiredFlags(&drs_info.flags, drs_pnext_copy);

                const bool already_dynamic_vp_sc =
                    (rec.has_dynamic_viewport || rec.has_dynamic_viewport_with_count) &&
                    (rec.has_dynamic_scissor || rec.has_dynamic_scissor_with_count);
                if (is_library || already_dynamic_vp_sc) {
                    rec.drs_viewport_only = rec.original;
                } else {
                    // The clones are the layer's own pipelines (scaled viewport and/or patched
                    // fragment SPIR-V): keep them out of the game's pipeline cache instead of
                    // filling it with layer-private entries under the game's lookup key.
                    VkPipeline vp_only = VK_NULL_HANDLE;
                    if (d.create_graphics_pipelines(device, VK_NULL_HANDLE, 1, &drs_info, nullptr,
                                                    &vp_only) == VK_SUCCESS) {
                        rec.drs_viewport_only = vp_only;
                    }
                }
                rec.scaled_create_info = std::make_unique<vku::safe_VkGraphicsPipelineCreateInfo>(
                    &drs_info, color_attachment, depth_attachment);
                if (drs_pnext_copy != nullptr) {
                    vku::FreePnextChain(drs_pnext_copy);
                }
            }
        }

        rec.stage_mappings = std::move(stage_mappings);
        if (rec.is_descriptor_heap && DrsHeap::HeapMode(device)) {
#ifdef VK_EXT_descriptor_heap
            const auto& stage_codes_ref = rec.stage_code.empty() ? stage_shared : rec.stage_code;
            for (size_t s = 0; s < rec.stage_mappings.size(); ++s) {
                CheckHeapMappingsSupported(device, rec.stage_mappings[s].mappings);
                ExtractPushAddressUbos(rec.stage_mappings[s].mappings, &rec.push_address_ubos);
                if (s < stage_codes_ref.size()) {
                    ExtractHeapPushUbos(stage_codes_ref[s], rec.stage_mappings[s].mappings,
                                        &rec.push_address_ubos);
                }
            }
            DeduplicatePushAddressUbos(&rec.push_address_ubos);
#endif
        }
        if (!rec.is_library &&
            (rec.vs_semantics.valid || rec.semantic_skybox || rec.semantic_ui2d || rec.is_ui)) {
            DrsProjJitter::PipelineSemanticsHint hint{};
            hint.is_skybox = rec.semantic_skybox;
            hint.is_ui2d = rec.semantic_ui2d || rec.is_ui || rec.role_ui2d;
            if (rec.vs_semantics.valid) {
                hint.has_camera = rec.vs_semantics.has_camera_binding;
                hint.camera_set = rec.vs_semantics.camera_set;
                hint.camera_binding = rec.vs_semantics.camera_binding;
                hint.camera_byte_offset = rec.vs_semantics.camera_byte_offset;
                hint.camera_row_major = false;
                hint.has_projection = rec.vs_semantics.has_projection_binding;
                hint.projection_set = rec.vs_semantics.projection_set;
                hint.projection_binding = rec.vs_semantics.projection_binding;
                hint.projection_byte_offset = rec.vs_semantics.projection_byte_offset;
                hint.has_bone_palette = rec.vs_semantics.has_bone_palette;
                hint.bone_is_buffer_srv = rec.vs_semantics.bone_is_buffer_srv;
                hint.bone_set = rec.vs_semantics.bone_set;
                hint.bone_binding = rec.vs_semantics.bone_binding;
                hint.bone_byte_offset = rec.vs_semantics.bone_byte_offset;
                hint.bone_stride = rec.vs_semantics.bone_stride;
            }
            DrsProjJitter::RegisterPipelineSemantics(device, pipelines[i], hint);
        }
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        if (state.graphics_pipelines.count(pipelines[i]) != 0) {
            state.pipe_epoch.fetch_add(1, std::memory_order_acq_rel);
        }
        state.graphics_pipelines[pipelines[i]] = std::move(rec);
    }
}

void NoteComputePipelines(VkDevice device, uint32_t count,
                          const VkComputePipelineCreateInfo* infos, const VkPipeline* pipelines) {
    if (!Active() || infos == nullptr || pipelines == nullptr || count == 0) {
        return;
    }
    const DeviceData& d = Device(device);
    for (uint32_t i = 0; i < count; ++i) {
        if (pipelines[i] == VK_NULL_HANDLE) {
            continue;
        }
        ComputePipelineRecord rec;
        rec.device = device;
        rec.original = pipelines[i];
        Catalog::PipelineSnapshot snapshot;
        if (Catalog::LookupPipeline(pipelines[i], &snapshot)) {
            rec.local_size[0] = snapshot.local_size[0];
            rec.local_size[1] = snapshot.local_size[1];
            rec.local_size[2] = snapshot.local_size[2];
        }

        uint32_t render_w = 0, render_h = 0, display_w = 0, display_h = 0;
        float scale_x = 1.0f, scale_y = 1.0f;
        std::shared_ptr<const std::vector<uint32_t>> code;
        bool has_code = false;
        StageDescriptorMappings stage_mappings;
        {
            GlobalState& state = State();
            std::scoped_lock guard{state.mutex};
            EnsureDevicePoolLocked(state, device);
            ResolveExtentsLocked(state, 0, 0, &render_w, &render_h, &display_w, &display_h,
                                 &scale_x, &scale_y);
            std::vector<uint32_t> code_copy;
            has_code = ExtractStageSpirvLocked(state, infos[i].stage, &code_copy, &code);
            ExtractDescriptorMappingsFromChain(infos[i].stage.pNext, &stage_mappings);
            if (stage_mappings.mappings.empty() && infos[i].stage.module != VK_NULL_HANDLE) {
                const auto mit = state.shader_module_mappings.find(infos[i].stage.module);
                if (mit != state.shader_module_mappings.end()) {
                    stage_mappings = mit->second;
                }
            }
        }
        rec.stage_mappings = std::move(stage_mappings);
        const PipelineCreateFlags2 effective_flags =
            GetEffectivePipelineCreateFlags(infos[i].flags, infos[i].pNext);
#ifdef VK_EXT_descriptor_heap
        rec.is_descriptor_heap =
            (effective_flags & VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT) != 0;
#endif
        if (rec.is_descriptor_heap && DrsHeap::HeapMode(device)) {
#ifdef VK_EXT_descriptor_heap
            CheckHeapMappingsSupported(device, rec.stage_mappings.mappings);
            ExtractPushAddressUbos(rec.stage_mappings.mappings, &rec.push_address_ubos);
            ExtractHeapPushUbos(code, rec.stage_mappings.mappings, &rec.push_address_ubos);
            DeduplicatePushAddressUbos(&rec.push_address_ubos);
#endif
        }

        if (has_code && d.create_compute_pipelines != nullptr &&
            d.create_shader_module != nullptr) {
            // Bindings are attributed per dispatch; the variant itself is compiled lazily by
            // GetOrCreateMaskedComputeVariant.
            rec.create_info = std::make_unique<vku::safe_VkComputePipelineCreateInfo>(&infos[i]);
            rec.has_sampled_image_bindings = SpirvHasSampledImage(*code);
            rec.stage_code = std::move(code);
            rec.has_stage_code = true;
            rec.scale_x = scale_x;
            rec.scale_y = scale_y;
        }

        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        if (state.compute_pipelines.find(pipelines[i]) != state.compute_pipelines.end()) {
            state.pipe_epoch.fetch_add(1, std::memory_order_acq_rel);
        }
        state.compute_pipelines[pipelines[i]] = std::move(rec);
    }
}

void ForgetPipeline(VkDevice device, VkPipeline pipeline) {
    if (!Active() || pipeline == VK_NULL_HANDLE) {
        return;
    }
    VkPipeline destroy_pipe1 = VK_NULL_HANDLE;
    VkPipeline destroy_pipe2 = VK_NULL_HANDLE;
    std::vector<VkPipeline> pipes_to_destroy_extra;
    std::vector<VkShaderModule> destroy_mods;
    DeviceCleanupFns fns;
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        const auto git = state.graphics_pipelines.find(pipeline);
        if (git != state.graphics_pipelines.end()) {
            for (auto& [mask, variant] : git->second.scaled_variants) {
                (void)mask;
                if (variant != VK_NULL_HANDLE && variant != git->second.original) {
                    if (destroy_pipe1 == VK_NULL_HANDLE) {
                        destroy_pipe1 = variant;
                    } else if (destroy_pipe2 == VK_NULL_HANDLE) {
                        destroy_pipe2 = variant;
                    } else {
                        pipes_to_destroy_extra.push_back(variant);
                    }
                }
            }
            for (auto& [mask, variant] : git->second.unscaled_variants) {
                (void)mask;
                if (variant != VK_NULL_HANDLE && variant != git->second.original) {
                    if (destroy_pipe1 == VK_NULL_HANDLE) {
                        destroy_pipe1 = variant;
                    } else if (destroy_pipe2 == VK_NULL_HANDLE) {
                        destroy_pipe2 = variant;
                    } else {
                        pipes_to_destroy_extra.push_back(variant);
                    }
                }
            }
            if (git->second.drs_viewport_only != VK_NULL_HANDLE &&
                git->second.drs_viewport_only != git->second.original) {
                pipes_to_destroy_extra.push_back(git->second.drs_viewport_only);
            }
            for (const HeapVariantEntry& hv : git->second.heap_variants) {
                if (hv.pipeline != VK_NULL_HANDLE && hv.pipeline != git->second.original) {
                    pipes_to_destroy_extra.push_back(hv.pipeline);
                }
            }
            const VkPipeline naa_var = git->second.native_aa_jitter.LoadVariant();
            if (naa_var != VK_NULL_HANDLE && naa_var != git->second.original) {
                pipes_to_destroy_extra.push_back(naa_var);
            }
            for (VkPipeline lib : git->second.owned_libraries) {
                if (lib != VK_NULL_HANDLE) {
                    pipes_to_destroy_extra.push_back(lib);
                }
            }
            destroy_mods = std::move(git->second.drs_modules);
            const auto dit = state.devices.find(git->second.device);
            fns = dit != state.devices.end() ? dit->second.fns : CaptureDeviceFns(device);
            state.pipe_epoch.fetch_add(1, std::memory_order_acq_rel);
            state.graphics_pipelines.erase(git);
            DrsProjJitter::ForgetPipeline(device, pipeline);
        } else {
            const auto cit = state.compute_pipelines.find(pipeline);
            if (cit != state.compute_pipelines.end()) {
                for (const auto& entry : cit->second.variants) {
                    if (entry.second != VK_NULL_HANDLE) {
                        pipes_to_destroy_extra.push_back(entry.second);
                    }
                }
                if (const VkPipeline hv = cit->second.heap_variant.LoadVariant();
                    hv != VK_NULL_HANDLE) {
                    pipes_to_destroy_extra.push_back(hv);
                }
                if (const VkPipeline hpv = cit->second.heap_post_variant.LoadVariant();
                    hpv != VK_NULL_HANDLE) {
                    pipes_to_destroy_extra.push_back(hpv);
                }
                for (VkShaderModule mod : cit->second.drs_modules) {
                    if (mod != VK_NULL_HANDLE) {
                        destroy_mods.push_back(mod);
                    }
                }
                const auto dit = state.devices.find(cit->second.device);
                fns = dit != state.devices.end() ? dit->second.fns : CaptureDeviceFns(device);
                state.pipe_epoch.fetch_add(1, std::memory_order_acq_rel);
                state.compute_pipelines.erase(cit);
            }
        }
    }
    if (destroy_pipe1 != VK_NULL_HANDLE && fns.destroy_pipeline != nullptr) {
        fns.destroy_pipeline(fns.device, destroy_pipe1, nullptr);
    }
    if (destroy_pipe2 != VK_NULL_HANDLE && fns.destroy_pipeline != nullptr) {
        fns.destroy_pipeline(fns.device, destroy_pipe2, nullptr);
    }
    if (fns.destroy_pipeline != nullptr) {
        for (VkPipeline pipe : pipes_to_destroy_extra) {
            if (pipe != VK_NULL_HANDLE) {
                fns.destroy_pipeline(fns.device, pipe, nullptr);
            }
        }
    }
    if (fns.destroy_shader_module != nullptr) {
        for (VkShaderModule mod : destroy_mods) {
            if (mod != VK_NULL_HANDLE) {
                fns.destroy_shader_module(fns.device, mod, nullptr);
            }
        }
    }
}

/// True when `image` is a DRS-compressed render target of this command buffer or frame.
bool IsDrsImage(const CommandState& cs, const DeviceFrameState* ds, VkImage image) {
    if (cs.drs_scaled_images.count(image) != 0) {
        return true;
    }
    if (ds == nullptr) {
        return false;
    }
    // Never let frame N+1's in-progress DRS targets taint an older frame N's command buffer
    // (e.g. frame N's post-upscale UI or swapchain blit recorded after frame N+1 started).
    if (cs.recorded_frame != 0 && ds->current_frame != cs.recorded_frame) {
        return false;
    }
    return ds->drs_scaled_images.count(image) != 0;
}

/// The DRS bindings a draw samples. An image the descriptor tracker could not attribute to a
/// (set, binding) makes the mask unusable: the caller then falls back to the conservative
/// "scale every eligible 2D image" variant instead of leaving a DRS input unscaled.
bool BuildDrsBindingMask(const CommandState& cs, const DeviceFrameState* ds,
                         const std::vector<Frames::FrameImage>& sampled, DrsBindingMask* mask) {
    mask->keys.clear();
    bool unnamed = false;
    for (const Frames::FrameImage& image : sampled) {
        if (!IsDrsImage(cs, ds, image.image)) {
            continue;
        }
        if (image.set == UINT32_MAX) {
            unnamed = true;
            continue;
        }
        mask->keys.push_back((static_cast<uint64_t>(image.set) << 32) | image.binding);
    }
    std::sort(mask->keys.begin(), mask->keys.end());
    mask->keys.erase(std::unique(mask->keys.begin(), mask->keys.end()), mask->keys.end());
    return unnamed;
}

} // namespace BineShaderMods::DrsViewport
