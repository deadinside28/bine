// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods, BINE_SHADER_MODS_RELOAD=1: a mod file that changes, appears or disappears
// while the game runs takes effect at once. The layer keeps a deep copy of every pipeline's create
// info and the SPIR-V of every module by hash; at a present (at most every 0.5 s) it looks at
// the mod files' times, re-creates the pipelines that use a changed module (and the pipelines
// linked from a re-created library), and vkCmdBindPipeline binds the new pipeline in place of the
// game's handle. Command buffers recorded before keep the old one; replaced pipelines are
// destroyed some presents later.

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

#include <vulkan/vulkan.h>

#include "drs_perf_flags.h"

namespace BineShaderMods::HotReload {

namespace detail {
inline std::atomic<uint8_t> g_enabled_state{0}; // 0 = uninit, 1 = off, 2 = on
bool EnabledSlow();
} // namespace detail

inline bool Enabled() {
    if (!DrsPerf::FastActive()) {
        return detail::EnabledSlow();
    }
    const uint8_t s = detail::g_enabled_state.load(std::memory_order_relaxed);
    if (s != 0) {
        return s == 2;
    }
    return detail::EnabledSlow();
}

/// A shader module the game created, with its original SPIR-V.
void NoteModule(VkShaderModule module, const uint32_t* code, size_t bytes);
void ForgetModule(VkShaderModule module);

/// Pipelines the game created (`pipelines[i]` from `infos[i]`; null handles are skipped).
void NotePipelines(VkDevice device, uint32_t count,
                   const VkGraphicsPipelineCreateInfo* infos, const VkPipeline* pipelines);
void NotePipelines(VkDevice device, uint32_t count,
                   const VkComputePipelineCreateInfo* infos, const VkPipeline* pipelines);
void ForgetPipeline(VkDevice device, VkPipeline pipeline);

/// The pipeline to bind for the game's `pipeline` (itself unless a mod re-created it).
VkPipeline Current(VkPipeline pipeline);

/// Called at each present (`handle`: the queue, which shares its device's dispatch key): checks
/// the mod files and re-creates what changed on that device.
void Poll(const void* handle);

} // namespace BineShaderMods::HotReload
