// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "upscale/fg_profile.h"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "shim/bb_env.h"

extern "C" void (*ffxVkJobMark)(uint32_t x, uint32_t y, uint32_t z);

namespace BineCore::Upscale::FgProfile {

namespace {

constexpr u32 Slots = 4;
constexpr u32 PerSlot = 64;

struct State {
    vk::Device device{};
    vk::QueryPool pool{};
    double period_ns = 1.0;
    u32 slot = 0;
    std::vector<std::string> names[Slots];
    bool pending[Slots]{};
    vk::CommandBuffer cmd{};
    std::map<std::string, double> total_ms;
    double frame_total_ms = 0.0;
    u32 frames = 0;
};

std::mutex g_fg_prof_mutex;
State g_state;

void MarkLocked(const char* name) {
    auto& names = g_state.names[g_state.slot];
    if (!g_state.cmd || names.size() + 1 >= PerSlot) {
        return;
    }
    g_state.cmd.writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands, g_state.pool,
                                g_state.slot * PerSlot + u32(names.size()));
    names.emplace_back(name ? name : "?");
}

void JobMark(uint32_t x, uint32_t y, uint32_t z) {
    std::scoped_lock lock{g_fg_prof_mutex};
    char name[64];
    std::snprintf(name, sizeof(name), "job %02zu (%ux%ux%u)", g_state.names[g_state.slot].size(), x,
                  y, z);
    MarkLocked(name);
}

void CollectLocked(u32 slot) {
    auto& names = g_state.names[slot];
    std::vector<u64> ticks(names.size());
    if (names.size() < 2 ||
        g_state.device.getQueryPoolResults(g_state.pool, slot * PerSlot, u32(names.size()),
                                           ticks.size() * sizeof(u64), ticks.data(), sizeof(u64),
                                           vk::QueryResultFlagBits::e64) != vk::Result::eSuccess) {
        return;
    }
    for (size_t i = 0; i + 1 < names.size(); ++i) {
        const double ms = double(ticks[i + 1] - ticks[i]) * g_state.period_ns / 1e6;
        g_state.total_ms[names[i]] += ms;
    }
    g_state.frame_total_ms += double(ticks.back() - ticks.front()) * g_state.period_ns / 1e6;
    if (++g_state.frames == 300) {
        std::printf("FG profile: %.3f ms/frame over %u frames\n",
                    g_state.frame_total_ms / g_state.frames, g_state.frames);
        for (const auto& [name, ms] : g_state.total_ms) {
            std::printf("  %7.3f ms  %s\n", ms / g_state.frames, name.c_str());
        }
        g_state.total_ms.clear();
        g_state.frame_total_ms = 0.0;
        g_state.frames = 0;
    }
}

} // namespace

bool Enabled() {
    static const bool on = bb_env_on("BB_FG_PROFILE");
    return on;
}

void Begin(const Vulkan::Instance& instance, vk::CommandBuffer cmd) {
    if (!Enabled() || !cmd) {
        return;
    }
    std::scoped_lock lock{g_fg_prof_mutex};
    if (!g_state.pool) {
        g_state.device = instance.GetDevice();
        g_state.period_ns = instance.GetProperties().limits.timestampPeriod;
        auto [result, pool] = g_state.device.createQueryPool(
            {.queryType = vk::QueryType::eTimestamp, .queryCount = Slots * PerSlot});
        if (result != vk::Result::eSuccess) {
            return;
        }
        g_state.pool = pool;
        ffxVkJobMark = &JobMark;
    }
    g_state.slot = (g_state.slot + 1) % Slots;
    if (g_state.pending[g_state.slot]) {
        CollectLocked(g_state.slot);
    }
    g_state.names[g_state.slot].clear();
    cmd.resetQueryPool(g_state.pool, g_state.slot * PerSlot, PerSlot);
    g_state.pending[g_state.slot] = true;
    g_state.cmd = cmd;
    MarkLocked("(start)");
}

void End(vk::CommandBuffer cmd) {
    if (!Enabled()) {
        return;
    }
    std::scoped_lock lock{g_fg_prof_mutex};
    if (!g_state.pool) {
        return;
    }
    MarkLocked("(end)");
    g_state.cmd = vk::CommandBuffer{};
    (void)cmd;
}

} // namespace BineCore::Upscale::FgProfile
