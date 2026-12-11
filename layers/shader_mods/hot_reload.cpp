// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: BINE_SHADER_MODS_RELOAD (hot_reload.h).

#include "hot_reload.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

#include <vulkan/utility/vk_safe_struct.hpp>

#include "implicit_profile.h"
#include "layer_state.h"
#include "shader_names.h"

namespace BineShaderMods::HotReload {
namespace {

struct Record {
    uint64_t seq = 0; ///< creation order: libraries before the pipelines linked from them
    VkDevice device = VK_NULL_HANDLE;
    std::unique_ptr<vku::safe_VkGraphicsPipelineCreateInfo> graphics;
    std::unique_ptr<vku::safe_VkComputePipelineCreateInfo> compute;
    std::vector<uint64_t> hashes;     ///< per stage, the module's hash (0: unknown)
    std::vector<VkPipeline> libraries; ///< the game's library handles it links
    VkPipeline current = VK_NULL_HANDLE; ///< the re-created pipeline, null while none
};

struct Retired {
    VkDevice device;
    VkPipeline pipeline;
    uint64_t frame; ///< destroyed once the device has presented this many frames more
};

std::mutex mutex;
std::shared_mutex current_mutex; ///< guards Record::current for Current()
std::unordered_map<VkShaderModule, uint64_t> module_hash;
std::unordered_map<uint64_t, std::vector<uint32_t>> original_code;
std::unordered_map<VkPipeline, std::unique_ptr<Record>> records;
std::atomic<uint64_t> next_seq{0};
std::atomic<uint32_t> replaced{0}; ///< pipelines with a current one: Current() looks only then
std::vector<Retired> retired;
uint64_t frames = 0;
std::chrono::steady_clock::time_point last_poll{};
std::map<uint64_t, std::filesystem::file_time_type> mod_times; ///< mod files seen, by hash

uint64_t KeepCode(const uint32_t* code, size_t bytes) {
    const uint64_t hash = HashCode(code, bytes);
    original_code.try_emplace(hash, code, code + bytes / 4);
    return hash;
}

/// The hash of a stage's module: a game module's, or the inline module's in its pNext.
uint64_t StageHash(const VkPipelineShaderStageCreateInfo& stage) {
    if (stage.module != VK_NULL_HANDLE) {
        const auto it = module_hash.find(stage.module);
        return it != module_hash.end() ? it->second : 0;
    }
    for (auto* node = static_cast<const VkBaseInStructure*>(stage.pNext); node; node = node->pNext) {
        if (node->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
            const auto* module = reinterpret_cast<const VkShaderModuleCreateInfo*>(node);
            return KeepCode(module->pCode, module->codeSize);
        }
    }
    return 0;
}

std::vector<VkPipeline> Libraries(const void* pnext) {
    for (auto* node = static_cast<const VkBaseInStructure*>(pnext); node; node = node->pNext) {
        if (node->sType == VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR) {
            const auto* info = reinterpret_cast<const VkPipelineLibraryCreateInfoKHR*>(node);
            return {info->pLibraries, info->pLibraries + info->libraryCount};
        }
    }
    return {};
}

/// Whether a graphics pipeline's create info names colour or depth/stencil attachments (what
/// the safe copy needs to know whether it may read pColorBlendState / pDepthStencilState).
std::pair<bool, bool> Attachments(const VkGraphicsPipelineCreateInfo& info) {
    if (info.renderPass != VK_NULL_HANDLE) {
        return {true, true};
    }
    for (auto* node = static_cast<const VkBaseInStructure*>(info.pNext); node; node = node->pNext) {
        if (node->sType == VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO) {
            const auto* rendering = reinterpret_cast<const VkPipelineRenderingCreateInfo*>(node);
            return {rendering->colorAttachmentCount != 0,
                    rendering->depthAttachmentFormat != VK_FORMAT_UNDEFINED ||
                        rendering->stencilAttachmentFormat != VK_FORMAT_UNDEFINED};
        }
    }
    return {true, true};
}

/// A stage re-created from `code`: a fresh module, and a private copy of its pNext chain without
/// the inline module nodes. The caller frees `kept`, `removed` (FreePnextChain) and `module`.
VkPipelineShaderStageCreateInfo RebuildStage(const vku::safe_VkPipelineShaderStageCreateInfo& safe,
                                             DeviceData& device, VkDevice handle,
                                             const std::vector<uint32_t>& code, void*& kept,
                                             void*& removed, VkShaderModule& module) {
    VkPipelineShaderStageCreateInfo stage = *safe.ptr();
    kept = vku::SafePnextCopy(safe.pNext);
    removed = nullptr;
    VkBaseOutStructure** link = reinterpret_cast<VkBaseOutStructure**>(&kept);
    while (*link != nullptr) {
        VkBaseOutStructure* node = *link;
        if (node->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
            *link = node->pNext;
            node->pNext = static_cast<VkBaseOutStructure*>(removed);
            removed = node;
        } else {
            link = &node->pNext;
        }
    }
    stage.pNext = kept;
    const VkShaderModuleCreateInfo info{.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                        .pNext = nullptr,
                                        .flags = 0,
                                        .codeSize = code.size() * 4,
                                        .pCode = code.data()};
    module = VK_NULL_HANDLE;
    device.create_shader_module(handle, &info, nullptr, &module);
    stage.module = module;
    return stage;
}

/// The code a stage uses now: its mod's, else the original.
std::vector<uint32_t> CodeFor(uint64_t hash) {
    std::vector<uint32_t> code = ReadMod(hash);
    if (code.empty()) {
        if (const auto it = original_code.find(hash); it != original_code.end()) {
            code = it->second;
        }
    }
    return code;
}

/// Re-creates `record` (mutex held). False when a stage's code is unknown or creation failed.
bool Rebuild(Record& record) {
    DeviceData& device = Device(record.device);
    const auto* safe_stages = record.graphics ? record.graphics->pStages : &record.compute->stage;
    const uint32_t count = record.graphics ? record.graphics->stageCount : 1;
    std::vector<VkPipelineShaderStageCreateInfo> stages(count);
    std::vector<void*> chains(count, nullptr), removed_chains(count, nullptr);
    std::vector<VkShaderModule> modules(count, VK_NULL_HANDLE);
    bool ok = true;
    for (uint32_t i = 0; i < count && ok; ++i) {
        const std::vector<uint32_t> code = CodeFor(record.hashes[i]);
        if (code.empty()) {
            ok = false;
            break;
        }
        stages[i] = RebuildStage(safe_stages[i], device, record.device, code, chains[i],
                                 removed_chains[i], modules[i]);
        ok = modules[i] != VK_NULL_HANDLE;
    }
    VkPipeline created = VK_NULL_HANDLE;
    if (ok) {
        // A private copy of the top-level pNext: the libraries it links are replaced by the
        // re-created ones.
        void* top = vku::SafePnextCopy(record.graphics ? record.graphics->pNext : record.compute->pNext);
        for (auto* node = static_cast<VkBaseOutStructure*>(top); node; node = node->pNext) {
            if (node->sType == VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR) {
                auto* info = reinterpret_cast<VkPipelineLibraryCreateInfoKHR*>(node);
                for (uint32_t l = 0; l < info->libraryCount; ++l) {
                    const auto it = records.find(info->pLibraries[l]);
                    if (it != records.end() && it->second->current != VK_NULL_HANDLE) {
                        const_cast<VkPipeline*>(info->pLibraries)[l] = it->second->current;
                    }
                }
            }
        }
        // A re-created stage comes from a mod (and linked libraries may be re-created too):
        // storing that pipeline in the game's cache would leave patched SPIR-V under a key the
        // game later looks up with its unpatched create info.
        if (record.graphics) {
            VkGraphicsPipelineCreateInfo info = *record.graphics->ptr();
            info.pNext = top;
            info.pStages = count ? stages.data() : nullptr;
            info.flags &= ~VkPipelineCreateFlags(VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT);
            ok = device.create_graphics_pipelines(record.device, VK_NULL_HANDLE, 1, &info, nullptr,
                                                  &created) == VK_SUCCESS;
        } else {
            VkComputePipelineCreateInfo info = *record.compute->ptr();
            info.pNext = top;
            info.stage = stages[0];
            info.flags &= ~VkPipelineCreateFlags(VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT);
            ok = device.create_compute_pipelines(record.device, VK_NULL_HANDLE, 1, &info, nullptr,
                                                 &created) == VK_SUCCESS;
        }
        vku::FreePnextChain(top);
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (modules[i] != VK_NULL_HANDLE) {
            device.destroy_shader_module(record.device, modules[i], nullptr);
        }
        vku::FreePnextChain(chains[i]);
        vku::FreePnextChain(removed_chains[i]);
    }
    if (!ok) {
        return false;
    }
    std::unique_lock lock{current_mutex};
    if (record.current != VK_NULL_HANDLE) {
        retired.push_back({record.device, record.current, frames + 8});
    } else {
        replaced.fetch_add(1, std::memory_order_relaxed);
    }
    record.current = created;
    return true;
}

} // namespace

namespace detail {
std::atomic<int8_t> g_enabled{-1};

[[gnu::noinline]] bool EnabledSlow() {
    static const bool on = [] {
        const char* value = std::getenv("BINE_SHADER_MODS_RELOAD");
        return value != nullptr && value[0] == '1' &&
               ImplicitProfile::Lookup("BINE_SHADER_MODS", "shader_mods") != nullptr;
    }();
    g_enabled.store(on ? 1 : 0, std::memory_order_release);
    return on;
}
} // namespace detail

void NoteModule(VkShaderModule module, const uint32_t* code, size_t bytes) {
    std::scoped_lock lock{mutex};
    module_hash[module] = KeepCode(code, bytes);
}

void ForgetModule(VkShaderModule module) {
    std::scoped_lock lock{mutex};
    module_hash.erase(module); // the code stays: pipelines created from it may be re-created
}

void NotePipelines(VkDevice device, uint32_t count,
                   const VkGraphicsPipelineCreateInfo* infos, const VkPipeline* pipelines) {
    std::scoped_lock lock{mutex};
    for (uint32_t i = 0; i < count; ++i) {
        if (pipelines[i] == VK_NULL_HANDLE) {
            continue;
        }
        auto record = std::make_unique<Record>();
        record->seq = next_seq++;
        record->device = device;
        const auto [color, depth] = Attachments(infos[i]);
        record->graphics =
            std::make_unique<vku::safe_VkGraphicsPipelineCreateInfo>(&infos[i], color, depth);
        for (uint32_t s = 0; s < infos[i].stageCount; ++s) {
            record->hashes.push_back(StageHash(infos[i].pStages[s]));
        }
        record->libraries = Libraries(infos[i].pNext);
        records[pipelines[i]] = std::move(record);
    }
}

void NotePipelines(VkDevice device, uint32_t count,
                   const VkComputePipelineCreateInfo* infos, const VkPipeline* pipelines) {
    std::scoped_lock lock{mutex};
    for (uint32_t i = 0; i < count; ++i) {
        if (pipelines[i] == VK_NULL_HANDLE) {
            continue;
        }
        auto record = std::make_unique<Record>();
        record->seq = next_seq++;
        record->device = device;
        record->compute = std::make_unique<vku::safe_VkComputePipelineCreateInfo>(&infos[i]);
        record->hashes.push_back(StageHash(infos[i].stage));
        records[pipelines[i]] = std::move(record);
    }
}

void ForgetPipeline(VkDevice device, VkPipeline pipeline) {
    std::scoped_lock lock{mutex};
    const auto it = records.find(pipeline);
    if (it == records.end()) {
        return;
    }
    {
        std::unique_lock current_lock{current_mutex};
        if (it->second->current != VK_NULL_HANDLE) {
            retired.push_back({device, it->second->current, frames + 8});
            replaced.fetch_sub(1, std::memory_order_relaxed);
        }
    }
    records.erase(it);
}

VkPipeline Current(VkPipeline pipeline) {
    if (replaced.load(std::memory_order_relaxed) == 0) {
        return pipeline;
    }
    std::shared_lock lock{current_mutex};
    const auto it = records.find(pipeline);
    return it != records.end() && it->second->current != VK_NULL_HANDLE ? it->second->current
                                                                          : pipeline;
}

void Poll(const void* handle) {
    const auto key = [](const void* object) { return *static_cast<void* const*>(object); };
    std::scoped_lock lock{mutex};
    ++frames;
    // Pipelines replaced 8 presents ago: no command buffer the game still submits uses them.
    std::erase_if(retired, [&](const Retired& old) {
        if (old.frame > frames) {
            return false;
        }
        Device(old.device).destroy_pipeline(old.device, old.pipeline, nullptr);
        return true;
    });
    const auto now = std::chrono::steady_clock::now();
    if (now - last_poll < std::chrono::milliseconds(500)) {
        return;
    }
    last_poll = now;
    // The mod files now, by the hashes they stand for (dir/<hash>.spv, or dir/<name>.spv for the
    // modules the frontend named); a new, changed or removed file changes its modules. A module
    // with both files counts the later time.
    std::map<uint64_t, std::filesystem::file_time_type> seen;
    std::error_code ec;
    const char* mods = ImplicitProfile::Lookup("BINE_SHADER_MODS", "shader_mods");
    if (mods == nullptr) {
        return;
    }
    for (const auto& entry : std::filesystem::directory_iterator(mods, ec)) {
        if (entry.path().extension() != ".spv") {
            continue;
        }
        const auto time = entry.last_write_time(ec);
        for (const uint64_t hash : Names::HashesOf(entry.path().stem().string())) {
            auto [it, added] = seen.try_emplace(hash, time);
            if (!added && it->second < time) {
                it->second = time;
            }
        }
    }
    std::set<uint64_t> changed;
    for (const auto& [hash, time] : seen) {
        const auto it = mod_times.find(hash);
        if (it == mod_times.end() || it->second != time) {
            changed.insert(hash);
        }
    }
    for (const auto& [hash, time] : mod_times) {
        if (!seen.contains(hash)) {
            changed.insert(hash);
        }
    }
    static bool scanned = false;
    const bool first = !scanned;
    scanned = true;
    mod_times = std::move(seen);
    if (changed.empty() || first) {
        return; // the first look only learns the files (creation already used them)
    }
    // In creation order: a library is re-created before the pipelines linked from it.
    std::vector<std::pair<uint64_t, std::pair<VkPipeline, Record*>>> order;
    for (auto& [pipeline, record] : records) {
        if (key(record->device) == key(handle)) {
            order.push_back({record->seq, {pipeline, record.get()}});
        }
    }
    std::sort(order.begin(), order.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    std::set<VkPipeline> rebuilt;
    uint32_t done = 0, failed = 0;
    for (auto& [seq, entry] : order) {
        Record& record = *entry.second;
        const bool uses = std::ranges::any_of(record.hashes, [&](uint64_t h) {
            return changed.contains(h);
        });
        const bool links = std::ranges::any_of(record.libraries, [&](VkPipeline l) {
            return rebuilt.contains(l);
        });
        if (!uses && !links) {
            continue;
        }
        if (Rebuild(record)) {
            rebuilt.insert(entry.first);
            ++done;
        } else {
            ++failed;
        }
    }
    Log("bine-shader-mods: %zu mod file(s) changed, %u pipeline(s) re-created, %u failed\n",
                 changed.size(), done, failed);
    if (done == 0 && std::getenv("BINE_SHADER_MODS_VERBOSE")) {
        for (const auto& [handle, record] : records) {
            Log("bine-shader-mods:   pipeline %p seq %llu stages:", (void*)handle,
                         (unsigned long long)record->seq);
            for (uint64_t h : record->hashes) {
                Log(" %016llx", (unsigned long long)h);
            }
            Log("\n");
        }
        Log("bine-shader-mods:   modules known %zu\n", module_hash.size());
    }
}

} // namespace BineShaderMods::HotReload
