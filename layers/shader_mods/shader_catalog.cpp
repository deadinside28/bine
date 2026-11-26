// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: BINE_SHADER_CATALOG (shader_catalog.h).

#include "shader_catalog.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <xxhash.h>

#include "drs_viewport.h"
#include "frame_plugin_host.h"
#include "implicit_profile.h"
#include "layer_state.h"
#include "shader_json.h"
#include "shader_names.h"
#include "spirv_info.h"
#include "swapchain_upscale.h"

namespace BineShaderMods::Catalog {

namespace {

using SubpassFacts = RenderPassFacts;

struct PipelineRecord {
    uint64_t id = 0;
    bool compute = false;
    bool ray_tracing = false;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    uint32_t local_size[3] = {0, 0, 0};
    std::vector<StageRef> stages;
    std::vector<StageRef> library_stages;
    std::vector<StageRef> all;
    PipelineFacts facts;
    bool viewport_known = false;
    float viewport[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool scissor_known = false;
    int32_t scissor[4] = {0, 0, 0, 0};
    bool dynamic_viewport = false;
    bool dynamic_scissor = false;
};

std::mutex mutex;
std::unordered_set<uint64_t> written;
std::unordered_map<uint64_t, ModuleInfo> infos;
std::unordered_map<uint64_t, std::string> earlier_names;
std::unordered_map<VkRenderPass, std::vector<SubpassFacts>> render_passes;
std::unordered_map<VkPipeline, PipelineRecord> pipelines;
std::unordered_map<VkShaderModule, uint64_t> module_hashes;
uint64_t next_pipeline_id = 1;

std::FILE* Output() {
    static std::FILE* const output = [] {
        const char* path = ImplicitProfile::Lookup("BINE_SHADER_CATALOG", "shader_catalog");
        if (path == nullptr || path[0] == '\0') {
            return static_cast<std::FILE*>(nullptr);
        }
        std::FILE* opened = std::fopen(path, "a");
        if (opened == nullptr) {
            Log("bine-shader-mods: BINE_SHADER_CATALOG=%s cannot be opened\n", path);
        }
        return opened;
    }();
    return output;
}

void WriteLine(const std::string& line) { // mutex held
    std::FILE* output = Output();
    if (output == nullptr) {
        return;
    }
    std::fwrite(line.data(), 1, line.size(), output);
    std::fputc('\n', output);
    std::fflush(output);
}

void Quote(std::string& out, const std::string& value) {
    out.push_back('"');
    for (const unsigned char character : value) {
        switch (character) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (character < 0x20) {
                char escape[8];
                std::snprintf(escape, sizeof(escape), "\\u%04x", character);
                out += escape;
            } else {
                out.push_back(static_cast<char>(character));
            }
            break;
        }
    }
    out.push_back('"');
}

void Key(std::string& out, bool& first, const char* name) {
    if (!first) {
        out.push_back(',');
    }
    first = false;
    Quote(out, name);
    out.push_back(':');
}

std::string HashText(uint64_t hash) {
    char text[32];
    std::snprintf(text, sizeof(text), "%016" PRIx64, hash);
    return text;
}

uint64_t StageHash(const VkPipelineShaderStageCreateInfo& stage) {
    if (stage.module != VK_NULL_HANDLE) {
        const uint64_t catalog_hash = ModuleHash(stage.module);
        return catalog_hash != 0 ? catalog_hash : Names::ModuleHash(stage.module);
    }
    for (auto* node = static_cast<const VkBaseInStructure*>(stage.pNext); node;
         node = node->pNext) {
        if (node->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
            const auto* module = reinterpret_cast<const VkShaderModuleCreateInfo*>(node);
            return XXH3_64bits(module->pCode, module->codeSize);
        }
    }
    return 0;
}

void AppendStages(std::string& out, bool& first, const char* key,
                  const std::vector<StageRef>& stages) {
    if (stages.empty()) {
        return;
    }
    Key(out, first, key);
    out.push_back('[');
    bool first_stage = true;
    for (const StageRef& stage : stages) {
        if (!first_stage) {
            out.push_back(',');
        }
        first_stage = false;
        out.push_back('{');
        bool first_field = true;
        Key(out, first_field, "stage");
        Quote(out, StageName(stage.stage));
        Key(out, first_field, "hash");
        Quote(out, HashText(stage.hash));
        if (!stage.name.empty()) {
            Key(out, first_field, "name");
            Quote(out, stage.name);
        }
        out.push_back('}');
    }
    out.push_back(']');
}

std::string PipelineJson(const char* type, uint64_t id, const std::vector<StageRef>& stages,
                         const std::vector<StageRef>& library_stages,
                         const PipelineFacts& facts, const std::vector<RoleVerdict>& roles) {
    std::string out;
    out.reserve(512);
    out.push_back('{');
    bool first = true;
    Key(out, first, "kind");
    Quote(out, "pipeline");
    Key(out, first, "id");
    out += std::to_string(id);
    Key(out, first, "pipeline_type");
    Quote(out, type);
    AppendStages(out, first, "stages", stages);
    AppendStages(out, first, "library_stages", library_stages);
    if (facts.valid) {
        Key(out, first, "color_formats");
        out.push_back('[');
        bool first_format = true;
        for (const uint32_t format : facts.color_formats) {
            if (!first_format) {
                out.push_back(',');
            }
            first_format = false;
            Quote(out, FormatName(format));
        }
        out.push_back(']');
        if (facts.depth_format != 0) {
            Key(out, first, "depth_format");
            Quote(out, FormatName(facts.depth_format));
        }
        if (facts.stencil_format != 0) {
            Key(out, first, "stencil_format");
            Quote(out, FormatName(facts.stencil_format));
        }
        if (facts.depth_known) {
            Key(out, first, "depth_test");
            out += facts.depth_test ? "true" : "false";
            Key(out, first, "depth_write");
            out += facts.depth_write ? "true" : "false";
            if (facts.depth_compare_known) {
                Key(out, first, "depth_compare");
                Quote(out, CompareOpName(facts.depth_compare));
            }
        }
        if (facts.blend_known) {
            Key(out, first, "blend");
            out.push_back('[');
            bool first_blend = true;
            for (const bool enabled : facts.blend_enabled) {
                if (!first_blend) {
                    out.push_back(',');
                }
                first_blend = false;
                out += enabled ? "true" : "false";
            }
            out.push_back(']');
        }
        if (facts.blend_known && facts.blend_any) {
            Key(out, first, "blend_any");
            out += "true";
        }
        if (facts.topology != 0) {
            Key(out, first, "topology");
            Quote(out, TopologyName(facts.topology));
        }
        if (facts.samples != 0) {
            Key(out, first, "samples");
            out += std::to_string(facts.samples);
        }
    }
    // Dynamic state is worth knowing even when the attachment formats are not.
    if (facts.dynamic_depth) {
        Key(out, first, "depth_dynamic");
        out += "true";
    }
    if (facts.blend_dynamic) {
        Key(out, first, "blend_dynamic");
        out += "true";
    }
    if (facts.dynamic_topology) {
        Key(out, first, "topology_dynamic");
        out += "true";
    }
    AppendRolesJson(out, first, roles);
    out.push_back('}');
    return out;
}

void SetDepthFormat(SubpassFacts& facts, uint32_t format) {
    if (format == 0 || format == VK_FORMAT_UNDEFINED) {
        return;
    }
    if (format == VK_FORMAT_S8_UINT) {
        facts.stencil_format = format;
        return;
    }
    facts.depth_format = format;
    if (format == VK_FORMAT_D16_UNORM_S8_UINT || format == VK_FORMAT_D24_UNORM_S8_UINT ||
        format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
        facts.stencil_format = format;
    }
}

std::vector<SubpassFacts> FactsFrom(const VkRenderPassCreateInfo* info) {
    std::vector<SubpassFacts> subpasses;
    if (info == nullptr) {
        return subpasses;
    }
    for (uint32_t s = 0; s < info->subpassCount; ++s) {
        const VkSubpassDescription& subpass = info->pSubpasses[s];
        SubpassFacts facts;
        for (uint32_t i = 0; i < subpass.colorAttachmentCount; ++i) {
            const uint32_t index = subpass.pColorAttachments[i].attachment;
            if (index == VK_ATTACHMENT_UNUSED || index >= info->attachmentCount) {
                continue;
            }
            const VkAttachmentDescription& attachment = info->pAttachments[index];
            if (attachment.format == VK_FORMAT_UNDEFINED) {
                continue;
            }
            facts.color_formats.push_back(attachment.format);
            facts.color_load_ops.push_back(attachment.loadOp);
            facts.color_store_ops.push_back(attachment.storeOp);
            facts.color_layouts.push_back(subpass.pColorAttachments[i].layout);
            facts.color_final_layouts.push_back(attachment.finalLayout);
            facts.color_attachment_indices.push_back(index);
            facts.samples = std::max(facts.samples, static_cast<uint32_t>(attachment.samples));
        }
        if (subpass.pDepthStencilAttachment != nullptr) {
            const uint32_t index = subpass.pDepthStencilAttachment->attachment;
            if (index != VK_ATTACHMENT_UNUSED && index < info->attachmentCount) {
                const VkAttachmentDescription& attachment = info->pAttachments[index];
                SetDepthFormat(facts, attachment.format);
                facts.depth_load_op = attachment.loadOp;
                facts.depth_store_op = attachment.storeOp;
                facts.depth_attachment_index = index;
                facts.depth_layout = subpass.pDepthStencilAttachment->layout;
                facts.depth_final_layout = attachment.finalLayout;
                facts.samples = std::max(facts.samples, static_cast<uint32_t>(attachment.samples));
            }
        }
        subpasses.push_back(std::move(facts));
    }
    return subpasses;
}

std::vector<SubpassFacts> FactsFrom(const VkRenderPassCreateInfo2* info) {
    std::vector<SubpassFacts> subpasses;
    if (info == nullptr) {
        return subpasses;
    }
    for (uint32_t s = 0; s < info->subpassCount; ++s) {
        const VkSubpassDescription2& subpass = info->pSubpasses[s];
        SubpassFacts facts;
        for (uint32_t i = 0; i < subpass.colorAttachmentCount; ++i) {
            const uint32_t index = subpass.pColorAttachments[i].attachment;
            if (index == VK_ATTACHMENT_UNUSED || index >= info->attachmentCount) {
                continue;
            }
            const VkAttachmentDescription2& attachment = info->pAttachments[index];
            if (attachment.format == VK_FORMAT_UNDEFINED) {
                continue;
            }
            facts.color_formats.push_back(attachment.format);
            facts.color_load_ops.push_back(attachment.loadOp);
            facts.color_store_ops.push_back(attachment.storeOp);
            facts.color_layouts.push_back(subpass.pColorAttachments[i].layout);
            facts.color_final_layouts.push_back(attachment.finalLayout);
            facts.color_attachment_indices.push_back(index);
            facts.samples = std::max(facts.samples, static_cast<uint32_t>(attachment.samples));
        }
        if (subpass.pDepthStencilAttachment != nullptr) {
            const uint32_t index = subpass.pDepthStencilAttachment->attachment;
            if (index != VK_ATTACHMENT_UNUSED && index < info->attachmentCount) {
                const VkAttachmentDescription2& attachment = info->pAttachments[index];
                SetDepthFormat(facts, attachment.format);
                facts.depth_load_op = attachment.loadOp;
                facts.depth_store_op = attachment.storeOp;
                facts.depth_attachment_index = index;
                facts.depth_layout = subpass.pDepthStencilAttachment->layout;
                facts.depth_final_layout = attachment.finalLayout;
                facts.samples = std::max(facts.samples, static_cast<uint32_t>(attachment.samples));
            }
        }
        subpasses.push_back(std::move(facts));
    }
    return subpasses;
}

PipelineFacts GraphicsFacts(const VkGraphicsPipelineCreateInfo& info) {
    PipelineFacts facts;
    bool attachments_known = false;
    if (info.renderPass != VK_NULL_HANDLE) {
        const auto it = render_passes.find(info.renderPass);
        if (it != render_passes.end() && !it->second.empty()) {
            const uint32_t index = info.subpass < it->second.size() ? info.subpass : 0;
            const SubpassFacts& subpass = it->second[index];
            facts.color_formats = subpass.color_formats;
            facts.depth_format = subpass.depth_format;
            facts.stencil_format = subpass.stencil_format;
            facts.samples = subpass.samples;
            attachments_known = true;
        }
    } else {
        for (auto* node = static_cast<const VkBaseInStructure*>(info.pNext); node;
             node = node->pNext) {
            if (node->sType != VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO) {
                continue;
            }
            const auto* rendering = reinterpret_cast<const VkPipelineRenderingCreateInfo*>(node);
            for (uint32_t i = 0; i < rendering->colorAttachmentCount; ++i) {
                if (rendering->pColorAttachmentFormats[i] != VK_FORMAT_UNDEFINED) {
                    facts.color_formats.push_back(rendering->pColorAttachmentFormats[i]);
                }
            }
            facts.depth_format = rendering->depthAttachmentFormat == VK_FORMAT_UNDEFINED
                                     ? 0
                                     : rendering->depthAttachmentFormat;
            facts.stencil_format = rendering->stencilAttachmentFormat == VK_FORMAT_UNDEFINED
                                       ? 0
                                       : rendering->stencilAttachmentFormat;
            attachments_known = true;
            break;
        }
    }
    facts.valid = attachments_known;
    if (info.pDepthStencilState != nullptr) {
        facts.depth_test = info.pDepthStencilState->depthTestEnable != VK_FALSE;
        facts.depth_write = info.pDepthStencilState->depthWriteEnable != VK_FALSE;
        facts.depth_compare = info.pDepthStencilState->depthCompareOp;
        facts.depth_compare_known = true;
        facts.depth_known = true;
    }
    if (info.pColorBlendState != nullptr) {
        facts.blend_known = true;
        for (uint32_t i = 0; i < info.pColorBlendState->attachmentCount; ++i) {
            const bool enabled =
                info.pColorBlendState->pAttachments[i].blendEnable != VK_FALSE;
            facts.blend_enabled.push_back(enabled);
            facts.blend_any = facts.blend_any || enabled;
        }
    }
    if (info.pInputAssemblyState != nullptr) {
        facts.topology = info.pInputAssemblyState->topology;
    }
    if (info.pMultisampleState != nullptr) {
        facts.samples = info.pMultisampleState->rasterizationSamples;
    }
    if (info.pDynamicState != nullptr) {
        for (uint32_t i = 0; i < info.pDynamicState->dynamicStateCount; ++i) {
            switch (info.pDynamicState->pDynamicStates[i]) {
            case VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE:
            case VK_DYNAMIC_STATE_DEPTH_COMPARE_OP:
            case VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE:
                facts.dynamic_depth = true;
                break;
            case VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY:
                facts.dynamic_topology = true;
                break;
            case VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT:
                facts.blend_known = false;
                facts.blend_dynamic = true;
                facts.blend_any = false;
                facts.blend_enabled.clear();
                break;
            default:
                break;
            }
        }
    }
    // The static depth state is not what the draw uses when it is dynamic.
    facts.depth_known = facts.depth_known && !facts.dynamic_depth;
    return facts;
}

std::vector<StageRef> StagesOf(const VkPipelineShaderStageCreateInfo* stages, uint32_t count) {
    std::vector<StageRef> refs;
    refs.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        StageRef ref;
        ref.hash = StageHash(stages[i]);
        if (ref.hash == 0) {
            continue;
        }
        ref.name = Names::Of(ref.hash);
        switch (stages[i].stage) {
        case VK_SHADER_STAGE_VERTEX_BIT:
            ref.stage = Stage::Vertex;
            break;
        case VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT:
            ref.stage = Stage::TessControl;
            break;
        case VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT:
            ref.stage = Stage::TessEval;
            break;
        case VK_SHADER_STAGE_GEOMETRY_BIT:
            ref.stage = Stage::Geometry;
            break;
        case VK_SHADER_STAGE_FRAGMENT_BIT:
            ref.stage = Stage::Fragment;
            break;
        case VK_SHADER_STAGE_COMPUTE_BIT:
            ref.stage = Stage::Compute;
            break;
        case VK_SHADER_STAGE_TASK_BIT_EXT:
            ref.stage = Stage::Task;
            break;
        case VK_SHADER_STAGE_MESH_BIT_EXT:
            ref.stage = Stage::Mesh;
            break;
        case VK_SHADER_STAGE_RAYGEN_BIT_KHR:
            ref.stage = Stage::RayGen;
            break;
        case VK_SHADER_STAGE_INTERSECTION_BIT_KHR:
            ref.stage = Stage::Intersect;
            break;
        case VK_SHADER_STAGE_ANY_HIT_BIT_KHR:
            ref.stage = Stage::AnyHit;
            break;
        case VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR:
            ref.stage = Stage::ClosestHit;
            break;
        case VK_SHADER_STAGE_MISS_BIT_KHR:
            ref.stage = Stage::Miss;
            break;
        case VK_SHADER_STAGE_CALLABLE_BIT_KHR:
            ref.stage = Stage::Callable;
            break;
        default:
            ref.stage = Stage::Unknown;
            break;
        }
        refs.push_back(std::move(ref));
    }
    return refs;
}

const ModuleInfo* Find(uint64_t hash) {
    const auto it = infos.find(hash);
    return it != infos.end() ? &it->second : nullptr;
}

std::vector<RoleVerdict> MergeRoles(const std::vector<StageRef>& refs, const PipelineFacts& facts) {
    std::vector<RoleVerdict> merged;
    for (const StageRef& ref : refs) {
        const ModuleInfo* module = Find(ref.hash);
        if (module == nullptr) {
            continue;
        }
        for (RoleVerdict verdict : Classify(*module, &facts)) {
            const std::string prefix = std::string(StageName(ref.stage)) + ": ";
            for (std::string& reason : verdict.reasons) {
                reason = prefix + reason;
            }
            auto it = std::find_if(merged.begin(), merged.end(), [&](const RoleVerdict& other) {
                return other.role == verdict.role;
            });
            if (it == merged.end()) {
                merged.push_back(std::move(verdict));
                continue;
            }
            if (verdict.confidence > it->confidence) {
                it->confidence = verdict.confidence;
            }
            it->reasons.insert(it->reasons.end(), verdict.reasons.begin(),
                               verdict.reasons.end());
        }
    }
    std::stable_sort(merged.begin(), merged.end(),
                     [](const RoleVerdict& a, const RoleVerdict& b) {
                         return a.confidence > b.confidence;
                     });
    if (merged.size() > 4) {
        merged.resize(4);
    }
    return merged;
}

std::vector<PipelineRecord> LibraryRecordsFrom(const VkPipelineLibraryCreateInfoKHR* libraries) {
    std::vector<PipelineRecord> records;
    if (libraries == nullptr || libraries->libraryCount == 0 ||
        libraries->pLibraries == nullptr) {
        return records;
    }
    for (uint32_t i = 0; i < libraries->libraryCount; ++i) {
        const auto it = pipelines.find(libraries->pLibraries[i]);
        if (it == pipelines.end()) {
            continue;
        }
        records.push_back(it->second);
    }
    return records;
}

std::vector<PipelineRecord> LibraryRecords(const void* pnext) {
    std::vector<PipelineRecord> records;
    for (auto* node = static_cast<const VkBaseInStructure*>(pnext); node;
         node = node->pNext) {
        if (node->sType != VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR) {
            continue;
        }
        const auto* libraries = reinterpret_cast<const VkPipelineLibraryCreateInfoKHR*>(node);
        std::vector<PipelineRecord> batch = LibraryRecordsFrom(libraries);
        records.insert(records.end(), batch.begin(), batch.end());
    }
    return records;
}

/// Fills the gaps of a linked pipeline's facts from a pipeline library (DXVK 2.x puts the vertex
/// stage and the rendering state into libraries, and the linked pipeline only links them).
PipelineFacts MergeFacts(PipelineFacts own, const PipelineFacts& library) {
    if (own.color_formats.empty() && !library.color_formats.empty()) {
        own.color_formats = library.color_formats;
    }
    own.valid = own.valid || library.valid;
    if (own.depth_format == 0 && library.depth_format != 0) {
        own.depth_format = library.depth_format;
    }
    if (own.stencil_format == 0 && library.stencil_format != 0) {
        own.stencil_format = library.stencil_format;
    }
    if (own.samples <= 1 && library.samples > 1) {
        own.samples = library.samples;
    }
    if (!own.dynamic_depth && !own.depth_known && library.depth_known) {
        own.depth_test = library.depth_test;
        own.depth_write = library.depth_write;
        own.depth_compare = library.depth_compare;
        own.depth_compare_known = library.depth_compare_known;
        own.depth_known = true;
    }
    if (!own.blend_dynamic && !own.blend_known && library.blend_known) {
        own.blend_known = true;
        own.blend_any = library.blend_any;
        own.blend_enabled = library.blend_enabled;
    }
    if (own.topology == 0 && !own.dynamic_topology) {
        own.topology = library.topology;
    }
    own.dynamic_depth = own.dynamic_depth || library.dynamic_depth;
    own.dynamic_topology = own.dynamic_topology || library.dynamic_topology;
    own.blend_dynamic = own.blend_dynamic || library.blend_dynamic;
    if (own.dynamic_depth) {
        own.depth_known = false;
    }
    if (own.blend_dynamic) {
        own.blend_known = false;
    }
    return own;
}

void NoteNameLocked(uint64_t hash, const std::string& name) { // mutex held
    auto it = infos.find(hash);
    if (it == infos.end()) {
        earlier_names[hash] = name;
        return;
    }
    if (it->second.name == name) {
        return;
    }
    it->second.name = name;
    if (written.count(hash) == 0) {
        return;
    }
    std::string line = "{\"kind\":\"module_name\",\"hash\":";
    Quote(line, HashText(hash));
    line += ",\"name\":";
    Quote(line, name);
    line += "}";
    WriteLine(line);
}

} // namespace

bool FileEnabled() { return Output() != nullptr; }

bool TrackingEnabled() {
    return FileEnabled() || Frames::Enabled() || FramePipeline::Requested() ||
           DrsViewport::Active() || SwapchainUpscale::Active();
}

void NoteModule(uint64_t hash, const std::string& name, const uint32_t* code, size_t bytes,
                bool replaced) {
    if (!TrackingEnabled() || code == nullptr) {
        return;
    }
    {
        std::scoped_lock guard{mutex};
        if (written.count(hash) != 0) {
            if (!name.empty()) {
                NoteNameLocked(hash, name);
            }
            return;
        }
    }
    ModuleInfo info;
    if (!ParseSpirv(code, bytes, &info)) {
        Log("bine-shader-mods: catalog: %016" PRIx64 " is not SPIR-V\n", hash);
        return;
    }
    info.hash = hash;
    info.name = name;
    std::scoped_lock guard{mutex};
    if (!written.insert(hash).second) {
        if (!name.empty()) {
            NoteNameLocked(hash, name);
        }
        return;
    }
    if (info.name.empty()) {
        const auto earlier = earlier_names.find(hash);
        if (earlier != earlier_names.end()) {
            info.name = earlier->second;
        }
    }
    infos[hash] = info;
    WriteLine(ModuleJson(info, nullptr, replaced));
}

void NoteName(uint64_t hash, const std::string& name) {
    if (!TrackingEnabled() || name.empty()) {
        return;
    }
    std::scoped_lock guard{mutex};
    NoteNameLocked(hash, name);
}

void NoteModuleHandle(VkShaderModule module, uint64_t hash) {
    if (!TrackingEnabled() || module == VK_NULL_HANDLE) {
        return;
    }
    std::scoped_lock guard{mutex};
    module_hashes[module] = hash;
}

void ForgetModuleHandle(VkShaderModule module) {
    if (!TrackingEnabled()) {
        return;
    }
    std::scoped_lock guard{mutex};
    module_hashes.erase(module);
}

uint64_t ModuleHash(VkShaderModule module) {
    if (!TrackingEnabled()) {
        return 0;
    }
    std::scoped_lock guard{mutex};
    const auto it = module_hashes.find(module);
    return it != module_hashes.end() ? it->second : 0;
}

void NoteRenderPass(VkRenderPass pass, const VkRenderPassCreateInfo* info) {
    if (!TrackingEnabled() || pass == VK_NULL_HANDLE || info == nullptr) {
        return;
    }
    std::vector<SubpassFacts> facts = FactsFrom(info);
    std::scoped_lock guard{mutex};
    render_passes[pass] = std::move(facts);
}

void NoteRenderPass(VkRenderPass pass, const VkRenderPassCreateInfo2* info) {
    if (!TrackingEnabled() || pass == VK_NULL_HANDLE || info == nullptr) {
        return;
    }
    std::vector<SubpassFacts> facts = FactsFrom(info);
    std::scoped_lock guard{mutex};
    render_passes[pass] = std::move(facts);
}

void ForgetRenderPass(VkRenderPass pass) {
    if (!TrackingEnabled()) {
        return;
    }
    std::scoped_lock guard{mutex};
    render_passes.erase(pass);
}

void NotePipelines(uint32_t count, const VkGraphicsPipelineCreateInfo* infos,
                   const VkPipeline* pipelines_created) {
    if (!TrackingEnabled() || infos == nullptr || pipelines_created == nullptr) {
        return;
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (pipelines_created[i] == VK_NULL_HANDLE) {
            continue;
        }
        const std::vector<StageRef> stages =
            StagesOf(infos[i].pStages, infos[i].stageCount);
        std::scoped_lock guard{mutex};
        PipelineFacts facts = GraphicsFacts(infos[i]);
        std::vector<PipelineRecord> libraries = LibraryRecords(infos[i].pNext);
        std::vector<StageRef> library_stages;
        std::vector<StageRef> all = stages;
        for (const PipelineRecord& library : libraries) {
            facts = MergeFacts(facts, library.facts);
            library_stages.insert(library_stages.end(), library.stages.begin(),
                                  library.stages.end());
            all.insert(all.end(), library.stages.begin(), library.stages.end());
        }
        // A non-library graphics pipeline without VkPipelineDepthStencilStateCreateInfo has depth
        // test and write off. A linked pipeline may take the state from a library, so only apply
        // this after the libraries were merged, and never to a library pipeline itself.
        if (infos[i].pDepthStencilState == nullptr && !facts.depth_known &&
            !facts.dynamic_depth &&
            (infos[i].flags & VK_PIPELINE_CREATE_LIBRARY_BIT_KHR) == 0) {
            facts.depth_test = false;
            facts.depth_write = false;
            facts.depth_compare_known = false;
            facts.depth_known = true;
        }
        facts.has_vertex_stage = false;
        facts.has_fragment_stage = false;
        facts.fullscreen_vertex = false;
        bool extra_geometry = false; // tessellation or geometry: not a full-screen pass
        for (const StageRef& stage : all) {
            extra_geometry = extra_geometry || stage.stage == Stage::TessControl ||
                             stage.stage == Stage::TessEval || stage.stage == Stage::Geometry;
            facts.has_vertex_stage = facts.has_vertex_stage || stage.stage == Stage::Vertex;
            facts.has_fragment_stage =
                facts.has_fragment_stage || stage.stage == Stage::Fragment;
            if (stage.stage == Stage::Vertex) {
                const ModuleInfo* module = Find(stage.hash);
                if (module != nullptr && LooksFullscreenVertex(*module)) {
                    facts.fullscreen_vertex = true;
                }
            }
        }
        facts.fullscreen_vertex = facts.fullscreen_vertex && !extra_geometry;
        std::vector<RoleVerdict> roles = MergeRoles(all, facts);
        const uint64_t id = next_pipeline_id++;
        WriteLine(PipelineJson("graphics", id, stages, library_stages, facts, roles));
        PipelineRecord record;
        record.id = id;
        record.layout = infos[i].layout;
        record.stages = stages;
        record.library_stages = library_stages;
        record.all = std::move(all);
        record.facts = std::move(facts);
        if (infos[i].pViewportState != nullptr) {
            const VkPipelineViewportStateCreateInfo& viewport = *infos[i].pViewportState;
            if (viewport.viewportCount > 0 && viewport.pViewports != nullptr) {
                record.viewport_known = true;
                record.viewport[0] = viewport.pViewports[0].x;
                record.viewport[1] = viewport.pViewports[0].y;
                record.viewport[2] = viewport.pViewports[0].width;
                record.viewport[3] = viewport.pViewports[0].height;
            }
            if (viewport.scissorCount > 0 && viewport.pScissors != nullptr) {
                record.scissor_known = true;
                record.scissor[0] = viewport.pScissors[0].offset.x;
                record.scissor[1] = viewport.pScissors[0].offset.y;
                record.scissor[2] = static_cast<int32_t>(viewport.pScissors[0].extent.width);
                record.scissor[3] = static_cast<int32_t>(viewport.pScissors[0].extent.height);
            }
        }
        if (infos[i].pDynamicState != nullptr) {
            for (uint32_t d = 0; d < infos[i].pDynamicState->dynamicStateCount; ++d) {
                switch (infos[i].pDynamicState->pDynamicStates[d]) {
                case VK_DYNAMIC_STATE_VIEWPORT:
                case VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT:
                    record.dynamic_viewport = true;
                    break;
                case VK_DYNAMIC_STATE_SCISSOR:
                case VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT:
                    record.dynamic_scissor = true;
                    break;
                default:
                    break;
                }
            }
        }
        // A linked pipeline can take viewport state from a library; the library record is the
        // only place that state exists. Prefer the pipeline's own state when it has one.
        for (const PipelineRecord& library : libraries) {
            if (!record.viewport_known && library.viewport_known) {
                record.viewport_known = true;
                std::memcpy(record.viewport, library.viewport, sizeof(record.viewport));
            }
            if (!record.scissor_known && library.scissor_known) {
                record.scissor_known = true;
                std::memcpy(record.scissor, library.scissor, sizeof(record.scissor));
            }
            record.dynamic_viewport = record.dynamic_viewport || library.dynamic_viewport;
            record.dynamic_scissor = record.dynamic_scissor || library.dynamic_scissor;
        }
        pipelines[pipelines_created[i]] = std::move(record);
    }
}

void NotePipelines(uint32_t count, const VkComputePipelineCreateInfo* infos,
                   const VkPipeline* pipelines_created) {
    if (!TrackingEnabled() || infos == nullptr || pipelines_created == nullptr) {
        return;
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (pipelines_created[i] == VK_NULL_HANDLE) {
            continue;
        }
        const std::vector<StageRef> stages = StagesOf(&infos[i].stage, 1);
        std::scoped_lock guard{mutex};
        PipelineFacts facts;
        facts.has_compute_stage = true;
        uint32_t local_size[3] = {0, 0, 0};
        if (!stages.empty()) {
            if (const ModuleInfo* module = Find(stages[0].hash); module != nullptr) {
                local_size[0] = module->local_size[0];
                local_size[1] = module->local_size[1];
                local_size[2] = module->local_size[2];
            }
        }
        std::vector<RoleVerdict> roles = MergeRoles(stages, facts);
        const uint64_t id = next_pipeline_id++;
        WriteLine(PipelineJson("compute", id, stages, {}, facts, roles));
        PipelineRecord record;
        record.id = id;
        record.compute = true;
        record.layout = infos[i].layout;
        record.local_size[0] = local_size[0];
        record.local_size[1] = local_size[1];
        record.local_size[2] = local_size[2];
        record.stages = stages;
        record.all = stages;
        record.facts = facts;
        pipelines[pipelines_created[i]] = std::move(record);
    }
}

void NotePipelines(uint32_t count, const VkRayTracingPipelineCreateInfoKHR* infos,
                   const VkPipeline* pipelines_created) {
    if (!TrackingEnabled() || infos == nullptr || pipelines_created == nullptr) {
        return;
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (pipelines_created[i] == VK_NULL_HANDLE) {
            continue;
        }
        const std::vector<StageRef> stages = StagesOf(infos[i].pStages, infos[i].stageCount);
        std::scoped_lock guard{mutex};
        PipelineFacts facts;
        std::vector<PipelineRecord> libraries = LibraryRecordsFrom(infos[i].pLibraryInfo);
        std::vector<StageRef> library_stages;
        std::vector<StageRef> all = stages;
        for (const PipelineRecord& library : libraries) {
            facts = MergeFacts(facts, library.facts);
            library_stages.insert(library_stages.end(), library.all.begin(),
                                  library.all.end());
            all.insert(all.end(), library.all.begin(), library.all.end());
        }
        std::vector<RoleVerdict> roles = MergeRoles(all, facts);
        const uint64_t id = next_pipeline_id++;
        WriteLine(PipelineJson("ray_tracing", id, stages, library_stages, facts, roles));
        PipelineRecord record;
        record.id = id;
        record.ray_tracing = true;
        record.layout = infos[i].layout;
        record.stages = stages;
        record.library_stages = library_stages;
        record.all = std::move(all);
        record.facts = std::move(facts);
        pipelines[pipelines_created[i]] = std::move(record);
    }
}

void ForgetPipeline(VkPipeline pipeline) {
    if (!TrackingEnabled()) {
        return;
    }
    std::scoped_lock guard{mutex};
    pipelines.erase(pipeline);
}

void ResetDeviceState() {
    std::scoped_lock guard{mutex};
    pipelines.clear();
    render_passes.clear();
    module_hashes.clear();
}

bool LookupRenderPass(VkRenderPass pass, uint32_t subpass, RenderPassFacts* facts) {
    if (!TrackingEnabled() || pass == VK_NULL_HANDLE || facts == nullptr) {
        return false;
    }
    std::scoped_lock guard{mutex};
    const auto it = render_passes.find(pass);
    if (it == render_passes.end() || it->second.empty()) {
        return false;
    }
    *facts = it->second[subpass < it->second.size() ? subpass : 0];
    return true;
}

bool LookupPipeline(VkPipeline pipeline, PipelineSnapshot* snapshot) {
    if (!TrackingEnabled() || pipeline == VK_NULL_HANDLE || snapshot == nullptr) {
        return false;
    }
    std::scoped_lock guard{mutex};
    const auto it = pipelines.find(pipeline);
    if (it == pipelines.end()) {
        return false;
    }
    const PipelineRecord& record = it->second;
    snapshot->id = record.id;
    snapshot->compute = record.compute;
    snapshot->ray_tracing = record.ray_tracing;
    snapshot->layout = record.layout;
    snapshot->local_size[0] = record.local_size[0];
    snapshot->local_size[1] = record.local_size[1];
    snapshot->local_size[2] = record.local_size[2];
    snapshot->stages = record.stages;
    snapshot->library_stages = record.library_stages;
    snapshot->all_stages = record.all;
    snapshot->facts = record.facts;
    snapshot->facts.frame = nullptr;
    snapshot->viewport_known = record.viewport_known;
    std::memcpy(snapshot->viewport, record.viewport, sizeof(snapshot->viewport));
    snapshot->scissor_known = record.scissor_known;
    std::memcpy(snapshot->scissor, record.scissor, sizeof(snapshot->scissor));
    snapshot->dynamic_viewport = record.dynamic_viewport;
    snapshot->dynamic_scissor = record.dynamic_scissor;
    return true;
}

std::vector<RoleVerdict> ClassifyStages(const std::vector<StageRef>& stages,
                                        const PipelineFacts& facts) {
    if (!TrackingEnabled() || stages.empty()) {
        return {};
    }
    std::scoped_lock guard{mutex};
    return MergeRoles(stages, facts);
}

bool StageReadsColor(const std::vector<StageRef>& stages, Stage stage) {
    if (!TrackingEnabled() || stages.empty()) {
        return true;
    }
    std::scoped_lock guard{mutex};
    bool found = false;
    for (const StageRef& ref : stages) {
        if (ref.stage != stage) {
            continue;
        }
        found = true;
        const ModuleInfo* module = Find(ref.hash);
        if (module == nullptr) {
            return true;
        }
        for (const Descriptor& descriptor : module->descriptors) {
            if (descriptor.kind == DescriptorKind::SampledImage ||
                descriptor.kind == DescriptorKind::InputAttachment ||
                descriptor.kind == DescriptorKind::StorageImage ||
                descriptor.kind == DescriptorKind::TexelBuffer) {
                return true;
            }
        }
    }
    // A stage with no module record is unknown, not "no reads".
    return !found;
}

void AppendLine(const std::string& line) {
    if (!FileEnabled()) {
        return;
    }
    std::scoped_lock guard{mutex};
    WriteLine(line);
}

} // namespace BineShaderMods::Catalog
