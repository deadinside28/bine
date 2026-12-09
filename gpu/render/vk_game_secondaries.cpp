// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine render: TLS-free per-thread Vulkan 1.3 secondary command-buffer capture implementation.
// Zero `per-thread TLS` variables so `libbine_core.so` preserves `PT_TLS == 0`.
#include "render/vk_game_secondaries.h"

#include <array>
#include <atomic>
#include <cstdio>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <unistd.h>
#endif

#include "vulkan/command_pool.h"
#include "vulkan/instance.h"
#include "vulkan/timeline.h"
#include "vulkan/vk_assert.h"

namespace BineCore::Render::GameSecondaries {

namespace {

std::atomic<bool> g_enabled{false};
std::atomic<u32> g_active_captures{0};
std::atomic<u32> g_overflow_captures{0};

constexpr std::size_t kActiveTidSlots = 32;
std::array<std::atomic<u32>, kActiveTidSlots> g_recording_tids{};

struct Count {
    std::atomic<u64> passes{0};
    std::atomic<u64> draws{0};
    std::atomic<u64> refused{0};
    std::atomic<u64> aborted{0};

    void Reset() noexcept {
        passes.store(0, std::memory_order_relaxed);
        draws.store(0, std::memory_order_relaxed);
        refused.store(0, std::memory_order_relaxed);
        aborted.store(0, std::memory_order_relaxed);
    }
};

Count g_count{};
std::array<std::atomic<u64>, BINE_GPU_SEC_ABORT_COUNT> g_aborts{};

u32 CurrentOsTid() noexcept {
#if defined(_WIN32)
    const u32 tid = static_cast<u32>(::GetCurrentThreadId());
#elif defined(__linux__)
    const u32 tid = static_cast<u32>(::gettid());
#else
    const u32 tid = static_cast<u32>(std::hash<std::thread::id>{}(std::this_thread::get_id()));
#endif
    return tid != 0u ? tid : 1u;
}

void MarkTidRecording(u32 tid) noexcept {
    for (auto& slot : g_recording_tids) {
        u32 expected = 0u;
        if (slot.compare_exchange_strong(expected, tid, std::memory_order_release,
                                         std::memory_order_relaxed)) {
            g_active_captures.fetch_add(1u, std::memory_order_release);
            return;
        }
    }
    g_overflow_captures.fetch_add(1u, std::memory_order_release);
    g_active_captures.fetch_add(1u, std::memory_order_release);
}

void ClearTidRecording(u32 tid) noexcept {
    for (auto& slot : g_recording_tids) {
        u32 expected = tid;
        if (slot.compare_exchange_strong(expected, 0u, std::memory_order_release,
                                         std::memory_order_relaxed)) {
            g_active_captures.fetch_sub(1u, std::memory_order_release);
            return;
        }
    }
    u32 cur_overflow = g_overflow_captures.load(std::memory_order_relaxed);
    while (cur_overflow != 0u &&
           !g_overflow_captures.compare_exchange_weak(cur_overflow, cur_overflow - 1u,
                                                      std::memory_order_release,
                                                      std::memory_order_relaxed)) {
    }
    u32 cur = g_active_captures.load(std::memory_order_relaxed);
    while (cur != 0u &&
           !g_active_captures.compare_exchange_weak(cur, cur - 1u, std::memory_order_release,
                                                    std::memory_order_relaxed)) {
    }
}

const char* ReasonName(u32 reason) noexcept {
    switch (reason) {
    case BINE_GPU_SEC_ABORT_PASS_BEGIN:
        return "pass begin";
    case BINE_GPU_SEC_ABORT_PASS_END:
        return "pass end";
    case BINE_GPU_SEC_ABORT_SEGMENT_CUT:
        return "segment cut";
    case BINE_GPU_SEC_ABORT_SYNC:
        return "sync";
    case BINE_GPU_SEC_ABORT_DIRECT:
        return "direct";
    case BINE_GPU_SEC_ABORT_SUBMISSION:
        return "submission";
    case BINE_GPU_SEC_ABORT_PENDING_OPS:
        return "pending ops";
    case BINE_GPU_SEC_ABORT_ORDERED:
        return "ordered task";
    case BINE_GPU_SEC_ABORT_TRANSFER:
        return "transfer";
    case BINE_GPU_SEC_ABORT_QUERY:
        return "occlusion query";
    case BINE_GPU_SEC_ABORT_NON_READY:
        return "non-ready twin";
    default:
        break;
    }
    return "?";
}

struct ThreadRecorder {
    const void* scheduler_token = nullptr;
    u32 owner_tid = 0;
    std::unique_ptr<BineCore::Vulkan::SecondaryCommandPool> pool{};
    std::array<vk::Format, BINE_GPU_RENDER_MAX_COLOR_ATTACHMENTS> color_formats{};
    std::array<vk::SampleCountFlagBits, BINE_GPU_RENDER_MAX_COLOR_ATTACHMENTS> color_samples{};
    vk::AttachmentSampleCountInfoAMD sample_counts{};
    vk::CommandBufferInheritanceRenderingInfo rendering{};
    vk::CommandBufferInheritanceInfo inheritance{};
    vk::CommandBuffer buffer{};
    bool recording = false;
};

std::mutex g_mutex{};
std::vector<std::unique_ptr<ThreadRecorder>> g_recorders{};

ThreadRecorder* FindExistingRecorder(const void* scheduler_token, u32 self_tid) noexcept {
    std::scoped_lock lock{g_mutex};
    for (auto& rec : g_recorders) {
        if (rec->owner_tid == self_tid &&
            (scheduler_token == nullptr || rec->scheduler_token == scheduler_token)) {
            return rec.get();
        }
    }
    return nullptr;
}

ThreadRecorder* GetOrCreateRecorder(const void* scheduler_token,
                                    const BineCore::Vulkan::Instance& instance,
                                    BineCore::Vulkan::Semaphore* timeline, u32 self_tid) {
    std::scoped_lock lock{g_mutex};
    for (auto& rec : g_recorders) {
        if (rec->scheduler_token == scheduler_token && rec->owner_tid == self_tid) {
            return rec.get();
        }
    }
    if (timeline == nullptr) {
        return nullptr;
    }
    auto rec = std::make_unique<ThreadRecorder>();
    rec->scheduler_token = scheduler_token;
    rec->owner_tid = self_tid;
    rec->pool = std::make_unique<BineCore::Vulkan::SecondaryCommandPool>(instance, timeline);
    ThreadRecorder* raw = rec.get();
    g_recorders.push_back(std::move(rec));
    return raw;
}

vk::SampleCountFlagBits SafeSamples(u32 raw) noexcept {
    return raw != 0u ? static_cast<vk::SampleCountFlagBits>(raw) : vk::SampleCountFlagBits::e1;
}

} // namespace

void SetEnabled(bool enabled) noexcept {
    g_enabled.store(enabled, std::memory_order_release);
}

bool Enabled() noexcept {
    return g_enabled.load(std::memory_order_acquire);
}

bool Active() noexcept {
    if (g_active_captures.load(std::memory_order_acquire) == 0u) {
        return false;
    }
    const u32 self_tid = CurrentOsTid();
    for (const auto& slot : g_recording_tids) {
        if (slot.load(std::memory_order_acquire) == self_tid) {
            return true;
        }
    }
    if (g_overflow_captures.load(std::memory_order_acquire) == 0u) {
        return false;
    }
    std::scoped_lock lock{g_mutex};
    for (const auto& rec : g_recorders) {
        if (rec->owner_tid == self_tid && rec->recording) {
            return true;
        }
    }
    return false;
}

bool Begin(const void* scheduler_token, const BineCore::Vulkan::Instance& instance,
           BineCore::Vulkan::Semaphore* timeline, const BineGpuSecondaryPassFormats& formats,
           vk::CommandBuffer& out_secondary_cb) {
    out_secondary_cb = vk::CommandBuffer{};
    if (!Enabled() || scheduler_token == nullptr || Active()) {
        return false;
    }
    const u32 self_tid = CurrentOsTid();
    ThreadRecorder* const recorder =
        GetOrCreateRecorder(scheduler_token, instance, timeline, self_tid);
    if (recorder == nullptr) {
        g_count.refused.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    const vk::CommandBuffer buffer = recorder->pool->Commit();
    recorder->buffer = buffer;

    const u32 color_count =
        std::min<u32>(formats.num_color_attachments, BINE_GPU_RENDER_MAX_COLOR_ATTACHMENTS);
    for (u32 i = 0; i < BINE_GPU_RENDER_MAX_COLOR_ATTACHMENTS; ++i) {
        recorder->color_formats[i] = static_cast<vk::Format>(formats.color_formats[i]);
        recorder->color_samples[i] = SafeSamples(formats.color_samples[i]);
    }

    const bool mixed_depth_samples = (formats.flags & BINE_GPU_SEC_PASS_MIXED_DEPTH_SAMPLES) != 0u;
    const bool mixed_passes = (formats.flags & BINE_GPU_SEC_PASS_MIXED_PASSES) != 0u;

    recorder->sample_counts = vk::AttachmentSampleCountInfoAMD{
        .colorAttachmentCount = color_count,
        .pColorAttachmentSamples = recorder->color_samples.data(),
        .depthStencilAttachmentSamples = SafeSamples(formats.depth_samples),
    };
    recorder->rendering = vk::CommandBufferInheritanceRenderingInfo{
        .pNext = mixed_depth_samples ? &recorder->sample_counts : nullptr,
        .flags = mixed_passes ? vk::RenderingFlags{vk::RenderingFlagBits::eContentsInlineKHR}
                              : vk::RenderingFlags{},
        .viewMask = 0,
        .colorAttachmentCount = color_count,
        .pColorAttachmentFormats = color_count != 0u ? recorder->color_formats.data() : nullptr,
        .depthAttachmentFormat = static_cast<vk::Format>(formats.depth_format),
        .stencilAttachmentFormat = static_cast<vk::Format>(formats.stencil_format),
        .rasterizationSamples = SafeSamples(formats.rasterization_samples),
    };
    recorder->inheritance = vk::CommandBufferInheritanceInfo{
        .pNext = &recorder->rendering,
        .renderPass = nullptr,
    };

    const vk::CommandBufferBeginInfo begin_info{
        .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit |
                 vk::CommandBufferUsageFlagBits::eRenderPassContinue,
        .pInheritanceInfo = &recorder->inheritance,
    };
    const vk::Result result = buffer.begin(begin_info);
    if (result != vk::Result::eSuccess) {
        recorder->pool->Release(buffer);
        recorder->buffer = vk::CommandBuffer{};
        g_count.refused.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    recorder->recording = true;
    MarkTidRecording(self_tid);
    out_secondary_cb = buffer;
    return true;
}

bool CommitOrDiscard(const void* scheduler_token, int primary_ok, u32 draw_count,
                     vk::CommandBuffer* out_secondary_cb) {
    if (out_secondary_cb != nullptr) {
        *out_secondary_cb = vk::CommandBuffer{};
    }
    const u32 self_tid = CurrentOsTid();
    ThreadRecorder* const recorder = FindExistingRecorder(scheduler_token, self_tid);
    if (recorder == nullptr || !recorder->recording) {
        return false;
    }
    recorder->recording = false;
    ClearTidRecording(self_tid);

    const vk::CommandBuffer buffer = recorder->buffer;
    recorder->buffer = vk::CommandBuffer{};

    if (primary_ok < 0) {
        (void)buffer.end();
        recorder->pool->Release(buffer);
        g_count.refused.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }
    if (primary_ok == 0) {
        (void)buffer.reset();
        recorder->pool->Release(buffer);
        g_count.aborted.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }
    const vk::Result result = buffer.end();
    if (result != vk::Result::eSuccess) {
        recorder->pool->Release(buffer);
        g_count.aborted.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }
    g_count.passes.fetch_add(1u, std::memory_order_relaxed);
    g_count.draws.fetch_add(draw_count, std::memory_order_relaxed);
    if (out_secondary_cb != nullptr) {
        *out_secondary_cb = buffer;
    }
    return true;
}

void Abort(const void* scheduler_token) {
    const u32 self_tid = CurrentOsTid();
    ThreadRecorder* const recorder = FindExistingRecorder(scheduler_token, self_tid);
    if (recorder == nullptr || !recorder->recording) {
        return;
    }
    recorder->recording = false;
    ClearTidRecording(self_tid);

    const vk::CommandBuffer buffer = recorder->buffer;
    recorder->buffer = vk::CommandBuffer{};
    (void)buffer.reset();
    recorder->pool->Release(buffer);
    g_count.aborted.fetch_add(1u, std::memory_order_relaxed);
}

void NoteAbort(u32 reason) noexcept {
    if (reason < g_aborts.size()) {
        g_aborts[reason].fetch_add(1u, std::memory_order_relaxed);
    }
}

void NoteRefused() noexcept {
    g_count.refused.fetch_add(1u, std::memory_order_relaxed);
}

void Snapshot(BineGpuGameSecondariesCounters& out_counters) noexcept {
    bine_gpu_game_secondaries_counters_init(&out_counters);
    out_counters.passes = g_count.passes.load(std::memory_order_relaxed);
    out_counters.draws = g_count.draws.load(std::memory_order_relaxed);
    out_counters.refused = g_count.refused.load(std::memory_order_relaxed);
    out_counters.aborted = g_count.aborted.load(std::memory_order_relaxed);
}

void Report() {
    if (!Enabled()) {
        return;
    }
    BineGpuGameSecondariesCounters before{};
    Snapshot(before);
    if (before.passes == 0 && before.refused == 0 && before.aborted == 0) {
        return;
    }
    g_count.Reset();
    std::printf("Vk game secondaries: %llu passes, %llu draws, %llu refused, %llu aborted\n",
                (unsigned long long)before.passes, (unsigned long long)before.draws,
                (unsigned long long)before.refused, (unsigned long long)before.aborted);
    if (before.aborted != 0) {
        std::printf("  Vk game secondaries aborts:");
        for (std::size_t i = 0; i < g_aborts.size(); ++i) {
            const u64 n = g_aborts[i].exchange(0, std::memory_order_relaxed);
            if (n != 0) {
                std::printf(" %s %llu;", ReasonName(static_cast<u32>(i)), (unsigned long long)n);
            }
        }
        std::printf("\n");
    }
}

void ReleaseScheduler(const void* scheduler_token) {
    if (scheduler_token == nullptr) {
        return;
    }
    std::scoped_lock lock{g_mutex};
    for (auto it = g_recorders.begin(); it != g_recorders.end();) {
        if ((*it)->scheduler_token == scheduler_token) {
            BINE_VK_ASSERT_MSG(!(*it)->recording, "a secondary capture outlived its scheduler");
            it = g_recorders.erase(it);
        } else {
            ++it;
        }
    }
}

} // namespace BineCore::Render::GameSecondaries
