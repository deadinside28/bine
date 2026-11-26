// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: BINE_SHADER_CATALOG (shader_catalog.h).

#include "shader_catalog.h"

#include "swapchain_upscale.h"
#include "spirv_info.h"
#include "shader_names.h"
#include "shader_json.h"
#include "layer_state.h"
#include "implicit_profile.h"
#include "frame_plugin_host.h"
#include "drs_viewport.h"

#include <xxhash.h>

#include <vector>
#include <utility>
#include <unordered_set>
#include <unordered_map>
#include <string>
#include <shared_mutex>
#include <mutex>
#include <memory>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <cinttypes>
#include <atomic>
#include <algorithm>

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
    std::shared_ptr<const PipelineSnapshot> snapshot;
};

std::shared_ptr<const PipelineSnapshot> BuildSnapshot(const PipelineRecord& rec) {
    auto snap = std::make_shared<PipelineSnapshot>(PipelineSnapshot{
        .id = rec.id,
        .compute = rec.compute,
        .ray_tracing = rec.ray_tracing,
        .layout = rec.layout,
        .local_size = {rec.local_size[0], rec.local_size[1], rec.local_size[2]},
        .stages = rec.stages,
        .library_stages = rec.library_stages,
        .all_stages = rec.all,
        .facts = rec.facts,
        .viewport_known = rec.viewport_known,
        .viewport = {rec.viewport[0], rec.viewport[1], rec.viewport[2], rec.viewport[3]},
        .scissor_known = rec.scissor_known,
        .scissor = {rec.scissor[0], rec.scissor[1], rec.scissor[2], rec.scissor[3]},
        .dynamic_viewport = rec.dynamic_viewport,
        .dynamic_scissor = rec.dynamic_scissor,
    });
    snap->facts.frame = nullptr;
    return snap;
}

std::shared_mutex mutex;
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
    for (const unsigned char ch : value) {
        const char* esc = nullptr;
        if (ch == '"') esc = "\\\"";
        else if (ch == '\\') esc = "\\\\";
        else if (ch == '\n') esc = "\\n";
        else if (ch == '\r') esc = "\\r";
        else if (ch == '\t') esc = "\\t";
        if (esc != nullptr) {
            out += esc;
        } else if (ch < 0x20u) {
            char hex_buf[8];
            std::snprintf(hex_buf, sizeof(hex_buf), "\\u%04x", ch);
            out += hex_buf;
        } else {
            out.push_back(static_cast<char>(ch));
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
        const uint64_t cat_hash = ModuleHash(stage.module);
        return cat_hash != 0 ? cat_hash : Names::ModuleHash(stage.module);
    }
    for (const auto* ext = static_cast<const VkBaseInStructure*>(stage.pNext); ext != nullptr;
         ext = ext->pNext) {
        if (ext->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
            const auto* mod_ci = reinterpret_cast<const VkShaderModuleCreateInfo*>(ext);
            return XXH3_64bits(mod_ci->pCode, mod_ci->codeSize);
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
    for (size_t idx = 0; idx < stages.size(); ++idx) {
        if (idx != 0) {
            out.push_back(',');
        }
        const StageRef& st = stages[idx];
        out.push_back('{');
        bool first_kv = true;
        Key(out, first_kv, "stage");
        Quote(out, StageName(st.stage));
        Key(out, first_kv, "hash");
        Quote(out, HashText(st.hash));
        if (!st.name.empty()) {
            Key(out, first_kv, "name");
            Quote(out, st.name);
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
    const auto emit_str = [&](const char* k, const std::string& v) {
        Key(out, first, k);
        Quote(out, v);
    };
    const auto emit_bool = [&](const char* k, bool v) {
        Key(out, first, k);
        out += v ? "true" : "false";
    };
    emit_str("kind", "pipeline");
    Key(out, first, "id");
    out += std::to_string(id);
    emit_str("pipeline_type", type);
    AppendStages(out, first, "stages", stages);
    AppendStages(out, first, "library_stages", library_stages);
    if (facts.valid) {
        Key(out, first, "color_formats");
        out.push_back('[');
        for (size_t idx = 0; idx < facts.color_formats.size(); ++idx) {
            if (idx != 0) {
                out.push_back(',');
            }
            Quote(out, FormatName(facts.color_formats[idx]));
        }
        out.push_back(']');
        if (facts.depth_format != 0) {
            emit_str("depth_format", FormatName(facts.depth_format));
        }
        if (facts.stencil_format != 0) {
            emit_str("stencil_format", FormatName(facts.stencil_format));
        }
        if (facts.depth_known) {
            emit_bool("depth_test", facts.depth_test);
            emit_bool("depth_write", facts.depth_write);
            if (facts.depth_compare_known) {
                emit_str("depth_compare", CompareOpName(facts.depth_compare));
            }
        }
        if (facts.blend_known) {
            Key(out, first, "blend");
            out.push_back('[');
            for (size_t idx = 0; idx < facts.blend_enabled.size(); ++idx) {
                if (idx != 0) {
                    out.push_back(',');
                }
                out += facts.blend_enabled[idx] ? "true" : "false";
            }
            out.push_back(']');
            if (facts.blend_any) {
                emit_bool("blend_any", true);
            }
        }
        if (facts.topology != 0) {
            emit_str("topology", TopologyName(facts.topology));
        }
        if (facts.samples != 0) {
            Key(out, first, "samples");
            out += std::to_string(facts.samples);
        }
    }
    if (facts.dynamic_depth) {
        emit_bool("depth_dynamic", true);
    }
    if (facts.blend_dynamic) {
        emit_bool("blend_dynamic", true);
    }
    if (facts.dynamic_topology) {
        emit_bool("topology_dynamic", true);
    }
    AppendRolesJson(out, first, roles);
    out.push_back('}');
    return out;
}

void SetDepthFormat(SubpassFacts& facts, uint32_t format) {
    if (format == 0 || format == VK_FORMAT_UNDEFINED) {
        return;
    }
    switch (static_cast<VkFormat>(format)) {
    case VK_FORMAT_S8_UINT:
        facts.stencil_format = format;
        return;
    case VK_FORMAT_D16_UNORM_S8_UINT:
    case VK_FORMAT_D24_UNORM_S8_UINT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
        facts.stencil_format = format;
        facts.depth_format = format;
        return;
    default:
        facts.depth_format = format;
        return;
    }
}

template <typename RenderPassCreateInfoT>
std::vector<SubpassFacts> ExtractSubpassFacts(const RenderPassCreateInfoT* info) {
    std::vector<SubpassFacts> subpasses;
    if (info == nullptr || info->pSubpasses == nullptr) {
        return subpasses;
    }
    subpasses.reserve(info->subpassCount);
    for (uint32_t sp = 0; sp < info->subpassCount; ++sp) {
        const auto& sub = info->pSubpasses[sp];
        SubpassFacts facts{};
        for (uint32_t slot = 0; slot < sub.colorAttachmentCount; ++slot) {
            const uint32_t attach_idx = sub.pColorAttachments[slot].attachment;
            if (attach_idx == VK_ATTACHMENT_UNUSED || attach_idx >= info->attachmentCount) {
                continue;
            }
            const auto& att = info->pAttachments[attach_idx];
            if (att.format == VK_FORMAT_UNDEFINED) {
                continue;
            }
            facts.color_store_ops.push_back(att.storeOp);
            facts.color_load_ops.push_back(att.loadOp);
            facts.color_final_layouts.push_back(att.finalLayout);
            facts.color_layouts.push_back(sub.pColorAttachments[slot].layout);
            facts.color_formats.push_back(att.format);
            facts.color_attachment_indices.push_back(attach_idx);
            facts.samples = std::max(facts.samples, static_cast<uint32_t>(att.samples));
        }
        if (sub.pDepthStencilAttachment != nullptr) {
            const uint32_t ds_idx = sub.pDepthStencilAttachment->attachment;
            if (ds_idx != VK_ATTACHMENT_UNUSED && ds_idx < info->attachmentCount) {
                const auto& att = info->pAttachments[ds_idx];
                SetDepthFormat(facts, att.format);
                facts.depth_store_op = att.storeOp;
                facts.depth_load_op = att.loadOp;
                facts.depth_final_layout = att.finalLayout;
                facts.depth_layout = sub.pDepthStencilAttachment->layout;
                facts.depth_attachment_index = ds_idx;
                facts.samples = std::max(facts.samples, static_cast<uint32_t>(att.samples));
            }
        }
        subpasses.push_back(std::move(facts));
    }
    return subpasses;
}

void ApplyRenderingAttachmentFormats(const VkPipelineRenderingCreateInfo* dyn,
                                     PipelineFacts* facts) {
    for (uint32_t i = 0; i < dyn->colorAttachmentCount; ++i) {
        if (dyn->pColorAttachmentFormats[i] != VK_FORMAT_UNDEFINED) {
            facts->color_formats.push_back(dyn->pColorAttachmentFormats[i]);
        }
    }
    facts->depth_format =
        (dyn->depthAttachmentFormat != VK_FORMAT_UNDEFINED) ? dyn->depthAttachmentFormat : 0;
    facts->stencil_format =
        (dyn->stencilAttachmentFormat != VK_FORMAT_UNDEFINED) ? dyn->stencilAttachmentFormat : 0;
    facts->valid = true;
}

void ApplyDynamicStates(const VkPipelineDynamicStateCreateInfo* dyn_state, PipelineFacts* facts) {
    if (dyn_state == nullptr) {
        return;
    }
    for (uint32_t i = 0; i < dyn_state->dynamicStateCount; ++i) {
        const VkDynamicState st = dyn_state->pDynamicStates[i];
        if (st == VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE || st == VK_DYNAMIC_STATE_DEPTH_COMPARE_OP ||
            st == VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE) {
            facts->dynamic_depth = true;
        } else if (st == VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY) {
            facts->dynamic_topology = true;
        } else if (st == VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT) {
            facts->blend_dynamic = true;
            facts->blend_known = false;
            facts->blend_any = false;
            facts->blend_enabled.clear();
        }
    }
}

PipelineFacts GraphicsFacts(const VkGraphicsPipelineCreateInfo& info) {
    PipelineFacts facts;
    if (info.renderPass != VK_NULL_HANDLE) {
        const auto it = render_passes.find(info.renderPass);
        if (it != render_passes.end() && !it->second.empty()) {
            const SubpassFacts& sp =
                it->second[info.subpass < it->second.size() ? info.subpass : 0];
            facts.color_formats = sp.color_formats;
            facts.depth_format = sp.depth_format;
            facts.stencil_format = sp.stencil_format;
            facts.samples = sp.samples;
            facts.valid = true;
        }
    } else {
        for (const auto* ext = static_cast<const VkBaseInStructure*>(info.pNext); ext != nullptr;
             ext = ext->pNext) {
            if (ext->sType == VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO) {
                ApplyRenderingAttachmentFormats(
                    reinterpret_cast<const VkPipelineRenderingCreateInfo*>(ext), &facts);
                break;
            }
        }
    }
    if (info.pInputAssemblyState != nullptr) {
        facts.topology = info.pInputAssemblyState->topology;
    }
    if (info.pMultisampleState != nullptr) {
        facts.samples = info.pMultisampleState->rasterizationSamples;
    }
    if (info.pDepthStencilState != nullptr) {
        const auto& ds = *info.pDepthStencilState;
        facts.depth_compare = ds.depthCompareOp;
        facts.depth_write = ds.depthWriteEnable != VK_FALSE;
        facts.depth_test = ds.depthTestEnable != VK_FALSE;
        facts.depth_compare_known = true;
        facts.depth_known = true;
    }
    if (info.pColorBlendState != nullptr) {
        const auto& cb = *info.pColorBlendState;
        facts.blend_known = true;
        for (uint32_t i = 0; i < cb.attachmentCount; ++i) {
            const bool on = cb.pAttachments[i].blendEnable != VK_FALSE;
            facts.blend_enabled.push_back(on);
            facts.blend_any = facts.blend_any || on;
        }
    }
    ApplyDynamicStates(info.pDynamicState, &facts);
    facts.depth_known = facts.depth_known && !facts.dynamic_depth;
    return facts;
}

Stage TranslateVkStage(VkShaderStageFlagBits flag) {
    struct StageEntry {
        VkShaderStageFlagBits bit;
        Stage value;
    };
    constexpr StageEntry kTable[] = {
        {VK_SHADER_STAGE_VERTEX_BIT, Stage::Vertex},
        {VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, Stage::TessControl},
        {VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, Stage::TessEval},
        {VK_SHADER_STAGE_GEOMETRY_BIT, Stage::Geometry},
        {VK_SHADER_STAGE_FRAGMENT_BIT, Stage::Fragment},
        {VK_SHADER_STAGE_COMPUTE_BIT, Stage::Compute},
        {VK_SHADER_STAGE_TASK_BIT_EXT, Stage::Task},
        {VK_SHADER_STAGE_MESH_BIT_EXT, Stage::Mesh},
        {VK_SHADER_STAGE_RAYGEN_BIT_KHR, Stage::RayGen},
        {VK_SHADER_STAGE_INTERSECTION_BIT_KHR, Stage::Intersect},
        {VK_SHADER_STAGE_ANY_HIT_BIT_KHR, Stage::AnyHit},
        {VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, Stage::ClosestHit},
        {VK_SHADER_STAGE_MISS_BIT_KHR, Stage::Miss},
        {VK_SHADER_STAGE_CALLABLE_BIT_KHR, Stage::Callable},
    };
    for (const auto& entry : kTable) {
        if (entry.bit == flag) {
            return entry.value;
        }
    }
    return Stage::Unknown;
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
        ref.stage = TranslateVkStage(stages[i].stage);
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

std::vector<PipelineRecord> LibraryRecordsFrom(const VkPipelineLibraryCreateInfoKHR* libs) {
    std::vector<PipelineRecord> collected;
    if (!libs || libs->libraryCount == 0 || !libs->pLibraries) {
        return collected;
    }
    collected.reserve(libs->libraryCount);
    for (uint32_t idx = 0; idx < libs->libraryCount; ++idx) {
        if (const auto found = pipelines.find(libs->pLibraries[idx]); found != pipelines.end()) {
            collected.push_back(found->second);
        }
    }
    return collected;
}

std::vector<PipelineRecord> LibraryRecords(const void* pnext) {
    std::vector<PipelineRecord> collected;
    for (const auto* item = static_cast<const VkBaseInStructure*>(pnext); item != nullptr;
         item = item->pNext) {
        if (item->sType != VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR) {
            continue;
        }
        const auto* libs = reinterpret_cast<const VkPipelineLibraryCreateInfoKHR*>(item);
        auto entries = LibraryRecordsFrom(libs);
        collected.insert(collected.end(), std::make_move_iterator(entries.begin()),
                         std::make_move_iterator(entries.end()));
    }
    return collected;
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
    own.stencil_format = own.stencil_format ? own.stencil_format : library.stencil_format;
    own.samples = std::max(own.samples, library.samples);
    own.dynamic_depth = own.dynamic_depth || library.dynamic_depth;
    own.dynamic_topology = own.dynamic_topology || library.dynamic_topology;
    own.blend_dynamic = own.blend_dynamic || library.blend_dynamic;
    if (own.dynamic_depth) {
        own.depth_known = false;
    } else if (!own.depth_known && library.depth_known) {
        own.depth_test = library.depth_test;
        own.depth_write = library.depth_write;
        own.depth_compare = library.depth_compare;
        own.depth_compare_known = library.depth_compare_known;
        own.depth_known = true;
    }
    if (own.blend_dynamic) {
        own.blend_known = false;
    } else if (!own.blend_known && library.blend_known) {
        own.blend_known = true;
        own.blend_any = library.blend_any;
        own.blend_enabled = library.blend_enabled;
    }
    if (own.topology == 0 && !own.dynamic_topology) {
        own.topology = library.topology;
    }
    return own;
}

void NoteNameLocked(uint64_t hash, const std::string& name) { // mutex held
    const auto entry = infos.find(hash);
    if (entry == infos.end()) {
        earlier_names[hash] = name;
        return;
    }
    if (entry->second.name == name) {
        return;
    }
    entry->second.name = name;
    if (!written.contains(hash)) {
        return;
    }
    std::string record = "{\"kind\":\"module_name\",\"hash\":";
    Quote(record, HashText(hash));
    record += ",\"name\":";
    Quote(record, name);
    record += "}";
    WriteLine(record);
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
    std::vector<SubpassFacts> facts = ExtractSubpassFacts(info);
    std::scoped_lock guard{mutex};
    render_passes[pass] = std::move(facts);
}

void NoteRenderPass(VkRenderPass pass, const VkRenderPassCreateInfo2* info) {
    if (!TrackingEnabled() || pass == VK_NULL_HANDLE || info == nullptr) {
        return;
    }
    std::vector<SubpassFacts> facts = ExtractSubpassFacts(info);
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
            const VkPipelineViewportStateCreateInfo& vp_state = *infos[i].pViewportState;
            if (vp_state.pViewports != nullptr && vp_state.viewportCount > 0) {
                const VkViewport& v = vp_state.pViewports[0];
                record.viewport_known = true;
                record.viewport[0] = v.x;
                record.viewport[1] = v.y;
                record.viewport[2] = v.width;
                record.viewport[3] = v.height;
            }
            if (vp_state.pScissors != nullptr && vp_state.scissorCount > 0) {
                const VkRect2D& s = vp_state.pScissors[0];
                record.scissor_known = true;
                record.scissor[0] = s.offset.x;
                record.scissor[1] = s.offset.y;
                record.scissor[2] = static_cast<int32_t>(s.extent.width);
                record.scissor[3] = static_cast<int32_t>(s.extent.height);
            }
        }
        if (infos[i].pDynamicState != nullptr) {
            const auto* dyn = infos[i].pDynamicState;
            for (uint32_t d = 0; d < dyn->dynamicStateCount; ++d) {
                const VkDynamicState s = dyn->pDynamicStates[d];
                if (s == VK_DYNAMIC_STATE_VIEWPORT || s == VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT) {
                    record.dynamic_viewport = true;
                } else if (s == VK_DYNAMIC_STATE_SCISSOR ||
                           s == VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT) {
                    record.dynamic_scissor = true;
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
        record.snapshot = BuildSnapshot(record);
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
        record.snapshot = BuildSnapshot(record);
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
        record.snapshot = BuildSnapshot(record);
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
    std::shared_lock guard{mutex};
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
    std::shared_lock guard{mutex};
    const auto it = pipelines.find(pipeline);
    if (it == pipelines.end()) {
        return false;
    }
    if (it->second.snapshot != nullptr) {
        *snapshot = *it->second.snapshot;
        return true;
    }
    const PipelineRecord& rec = it->second;
    *snapshot = PipelineSnapshot{
        .id = rec.id,
        .compute = rec.compute,
        .ray_tracing = rec.ray_tracing,
        .layout = rec.layout,
        .local_size = {rec.local_size[0], rec.local_size[1], rec.local_size[2]},
        .stages = rec.stages,
        .library_stages = rec.library_stages,
        .all_stages = rec.all,
        .facts = rec.facts,
        .viewport_known = rec.viewport_known,
        .viewport = {rec.viewport[0], rec.viewport[1], rec.viewport[2], rec.viewport[3]},
        .scissor_known = rec.scissor_known,
        .scissor = {rec.scissor[0], rec.scissor[1], rec.scissor[2], rec.scissor[3]},
        .dynamic_viewport = rec.dynamic_viewport,
        .dynamic_scissor = rec.dynamic_scissor,
    };
    snapshot->facts.frame = nullptr;
    return true;
}

std::shared_ptr<const PipelineSnapshot> LookupPipelineShared(VkPipeline pipeline) {
    if (!TrackingEnabled() || pipeline == VK_NULL_HANDLE) {
        return nullptr;
    }
    std::shared_lock guard{mutex};
    const auto it = pipelines.find(pipeline);
    return it != pipelines.end() ? it->second.snapshot : nullptr;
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
    bool matched_stage = false;
    for (const StageRef& ref : stages) {
        if (ref.stage != stage) {
            continue;
        }
        matched_stage = true;
        const ModuleInfo* module = Find(ref.hash);
        if (module == nullptr) {
            return true;
        }
        const bool reads_image =
            std::any_of(module->descriptors.begin(), module->descriptors.end(),
                        [](const Descriptor& d) {
                            return d.kind == DescriptorKind::SampledImage ||
                                   d.kind == DescriptorKind::InputAttachment ||
                                   d.kind == DescriptorKind::StorageImage ||
                                   d.kind == DescriptorKind::TexelBuffer;
                        });
        if (reads_image) {
            return true;
        }
    }
    return !matched_stage;
}

void AppendLine(const std::string& line) {
    if (!FileEnabled()) {
        return;
    }
    std::scoped_lock guard{mutex};
    WriteLine(line);
}

} // namespace BineShaderMods::Catalog
