// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine render: C99 ABI implementation exported from `BineCore` (`libbine_core.so`).
#include "render/gpu_render_c_abi.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "render/bindless.h"
#include "render/direct_submit_batch.h"
#include "render/disk_blob_store.h"
#include "render/gpl_pipeline_cache.h"
#include "render/gpl_spirv_cache.h"
#include "render/pipeline_gpl.h"
#include "render/scheduler_core.h"
#include "render/submit_coalescer.h"
#include "render/submit_mutex.h"
#include "render/submit_order.h"
#include "render/vk_breadcrumbs.h"
#include "render/vk_game_secondaries.h"
#include "render/vk_low_latency.h"
#include "render/vk_submit_sync.h"
#include "vulkan/instance.h"
#include "vulkan/timeline.h"

namespace {

using namespace BineCore::Render;

inline BineCore::Vulkan::Instance* Unwrap(BineVkInstanceHandle h) noexcept {
    return reinterpret_cast<BineCore::Vulkan::Instance*>(h);
}
inline BineCore::Vulkan::Semaphore* Unwrap(BineVkTimelineHandle h) noexcept {
    return reinterpret_cast<BineCore::Vulkan::Semaphore*>(h);
}
inline SubmitMutex* Unwrap(BineGpuSubmitMutexHandle h) noexcept {
    return reinterpret_cast<SubmitMutex*>(h);
}
inline SubmitOrderGate* Unwrap(BineGpuSubmitOrderHandle h) noexcept {
    return reinterpret_cast<SubmitOrderGate*>(h);
}
inline PendingGpuLabelTable* Unwrap(BineGpuLabelTableHandle h) noexcept {
    return reinterpret_cast<PendingGpuLabelTable*>(h);
}
inline SubmitCoalescer* Unwrap(BineGpuSubmitCoalescerHandle h) noexcept {
    return reinterpret_cast<SubmitCoalescer*>(h);
}
inline DirectSubmitPool* Unwrap(BineGpuDirectSubmitPoolHandle h) noexcept {
    return reinterpret_cast<DirectSubmitPool*>(h);
}
inline GplManager* Unwrap(BineGpuGplManagerHandle h) noexcept {
    return reinterpret_cast<GplManager*>(h);
}
inline GplPipelineStateCache* Unwrap(BineGpuGplPipelineCacheHandle h) noexcept {
    return reinterpret_cast<GplPipelineStateCache*>(h);
}
inline DiskBlobStore* Unwrap(BineGpuBlobStoreHandle h) noexcept {
    return reinterpret_cast<DiskBlobStore*>(h);
}
inline SchedulerCore* Unwrap(BineGpuSchedulerCoreHandle h) noexcept {
    return reinterpret_cast<SchedulerCore*>(h);
}

template <typename T>
[[nodiscard]] bool CopyAbiStruct(const T* src, T& dst, void (*init_fn)(T*)) noexcept {
    if (src == nullptr || src->struct_size < 8u ||
        src->abi_version != BINE_GPU_RENDER_ABI_VERSION) {
        return false;
    }
    init_fn(&dst);
    std::memcpy(&dst, src, std::min<std::size_t>(sizeof(dst), src->struct_size));
    dst.struct_size = static_cast<uint32_t>(sizeof(dst));
    dst.abi_version = BINE_GPU_RENDER_ABI_VERSION;
    return true;
}

template <typename T>
[[nodiscard]] bool CommitOutStruct(T* out, const T& local) noexcept {
    if (out == nullptr || out->struct_size < 8u ||
        (out->abi_version != 0u && out->abi_version != BINE_GPU_RENDER_ABI_VERSION)) {
        return false;
    }
    const uint32_t caller_size = out->struct_size;
    const std::size_t copy_bytes = std::min<std::size_t>(sizeof(local), caller_size);
    std::memcpy(out, &local, copy_bytes);
    out->struct_size = caller_size;
    out->abi_version = BINE_GPU_RENDER_ABI_VERSION;
    return true;
}

[[nodiscard]] std::filesystem::path PathFromUtf8(const char* utf8) {
    if (utf8 == nullptr || utf8[0] == '\0') {
        return {};
    }
    const auto* u8_begin = reinterpret_cast<const char8_t*>(utf8);
    return std::filesystem::path(std::u8string_view{u8_begin, std::strlen(utf8)});
}

} // namespace

extern "C" {

// --- 1. SubmitMutex & QueueMutex ---------------------------------------------------------------

static void AbiSubmitMutexSetWatchdogDiag(int32_t enabled) {
    try {
        SetWatchdogDiagEnabled(enabled != 0);
    } catch (...) {
    }
}

static int32_t AbiSubmitMutexGetWatchdogDiag() {
    try {
        return WatchdogDiagEnabled() ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static BineGpuSubmitMutexHandle AbiSubmitMutexCreate() {
    try {
        return reinterpret_cast<BineGpuSubmitMutexHandle>(new SubmitMutex());
    } catch (...) {
        return nullptr;
    }
}

static void AbiSubmitMutexDestroy(BineGpuSubmitMutexHandle h) {
    try {
        SubmitMutex* m = Unwrap(h);
        if (m == nullptr || m == &QueueMutex() || m == &SchedulerSubmitMutex()) {
            return;
        }
        delete m;
    } catch (...) {
    }
}

static BineGpuSubmitMutexHandle AbiQueueMutexGet() {
    try {
        return reinterpret_cast<BineGpuSubmitMutexHandle>(&QueueMutex());
    } catch (...) {
        return nullptr;
    }
}

static BineGpuSubmitMutexHandle AbiSchedulerSubmitMutexGet() {
    try {
        return reinterpret_cast<BineGpuSubmitMutexHandle>(&SchedulerSubmitMutex());
    } catch (...) {
        return nullptr;
    }
}

static void AbiSubmitMutexLock(BineGpuSubmitMutexHandle h, const char* where) {
    try {
        if (SubmitMutex* m = Unwrap(h)) {
            m->lock(where);
        }
    } catch (...) {
    }
}

static void AbiSubmitMutexUnlock(BineGpuSubmitMutexHandle h) {
    try {
        if (SubmitMutex* m = Unwrap(h)) {
            m->unlock();
        }
    } catch (...) {
    }
}

static int32_t AbiSubmitMutexTryLock(BineGpuSubmitMutexHandle h) {
    try {
        SubmitMutex* m = Unwrap(h);
        return (m != nullptr && m->try_lock()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static uint32_t AbiSubmitMutexDescribe(BineGpuSubmitMutexHandle h, char* out_buf,
                                       uint32_t out_cap) {
    try {
        SubmitMutex* m = Unwrap(h);
        if (m == nullptr || out_buf == nullptr || out_cap == 0u) {
            return 0u;
        }
        return static_cast<uint32_t>(m->DescribeToBuffer(out_buf, out_cap));
    } catch (...) {
        if (out_buf != nullptr && out_cap > 0u) {
            out_buf[0] = '\0';
        }
        return 0u;
    }
}

// --- 2. SubmitOrderGate ------------------------------------------------------------------------

static BineGpuSubmitOrderHandle AbiSubmitOrderCreate(int32_t enabled) {
    try {
        return reinterpret_cast<BineGpuSubmitOrderHandle>(new SubmitOrderGate(enabled != 0));
    } catch (...) {
        return nullptr;
    }
}

static void AbiSubmitOrderDestroy(BineGpuSubmitOrderHandle h) {
    try {
        delete Unwrap(h);
    } catch (...) {
    }
}

static int32_t AbiSubmitOrderEnabled(BineGpuSubmitOrderHandle h) {
    try {
        SubmitOrderGate* g = Unwrap(h);
        return (g != nullptr && g->Enabled()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiSubmitOrderLock(BineGpuSubmitOrderHandle h) {
    try {
        if (SubmitOrderGate* g = Unwrap(h)) {
            g->LockRaw();
        }
    } catch (...) {
    }
}

static void AbiSubmitOrderUnlock(BineGpuSubmitOrderHandle h) {
    try {
        if (SubmitOrderGate* g = Unwrap(h)) {
            g->UnlockRaw();
        }
    } catch (...) {
    }
}

// --- 3. PendingGpuLabelTable & SubmitCoalescer -------------------------------------------------

static BineGpuLabelTableHandle AbiLabelTableCreate() {
    try {
        return reinterpret_cast<BineGpuLabelTableHandle>(new PendingGpuLabelTable());
    } catch (...) {
        return nullptr;
    }
}

static void AbiLabelTableDestroy(BineGpuLabelTableHandle h) {
    try {
        delete Unwrap(h);
    } catch (...) {
    }
}

static void AbiLabelTableRecord(BineGpuLabelTableHandle h, uint64_t address, uint64_t value,
                                uint64_t tick) {
    try {
        if (PendingGpuLabelTable* t = Unwrap(h)) {
            t->Record(address, value, tick);
        }
    } catch (...) {
    }
}

static int32_t AbiLabelTableLookupLatest(BineGpuLabelTableHandle h, uint64_t address,
                                         uint64_t completed_tick, uint64_t* out_value,
                                         uint64_t* out_tick) {
    try {
        PendingGpuLabelTable* t = Unwrap(h);
        if (t == nullptr || out_value == nullptr) {
            return 0;
        }
        return t->LookupLatest(address, completed_tick, *out_value, out_tick) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiLabelTableClear(BineGpuLabelTableHandle h) {
    try {
        if (PendingGpuLabelTable* t = Unwrap(h)) {
            t->Clear();
        }
    } catch (...) {
    }
}

static BineGpuSubmitCoalescerHandle AbiSubmitCoalescerCreate(
    const BineGpuSubmitCoalescerConfig* cfg) {
    try {
        if (cfg == nullptr) {
            return reinterpret_cast<BineGpuSubmitCoalescerHandle>(new SubmitCoalescer());
        }
        BineGpuSubmitCoalescerConfig local{};
        if (!CopyAbiStruct(cfg, local, bine_gpu_submit_coalescer_config_init)) {
            return nullptr;
        }
        return reinterpret_cast<BineGpuSubmitCoalescerHandle>(new SubmitCoalescer(local));
    } catch (...) {
        return nullptr;
    }
}

static void AbiSubmitCoalescerDestroy(BineGpuSubmitCoalescerHandle h) {
    try {
        delete Unwrap(h);
    } catch (...) {
    }
}

static int32_t AbiSubmitCoalescerGetConfig(BineGpuSubmitCoalescerHandle h,
                                           BineGpuSubmitCoalescerConfig* out_cfg) {
    try {
        SubmitCoalescer* c = Unwrap(h);
        if (c == nullptr) {
            return 0;
        }
        return CommitOutStruct(out_cfg, c->Config()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiSubmitCoalescerRecordGpuLabel(BineGpuSubmitCoalescerHandle h, uint64_t address,
                                             uint64_t value, uint64_t tick, uint64_t now_ns) {
    try {
        if (SubmitCoalescer* c = Unwrap(h)) {
            c->RecordGpuLabel(address, value, tick, now_ns);
        }
    } catch (...) {
    }
}

static void AbiSubmitCoalescerMarkCpuBoundaryMask(BineGpuSubmitCoalescerHandle h, uint64_t tick,
                                                  uint32_t mask) {
    try {
        if (SubmitCoalescer* c = Unwrap(h)) {
            c->MarkCpuObservedBoundaryMask(tick, mask);
        }
    } catch (...) {
    }
}

static uint32_t AbiSubmitCoalescerGetCpuBoundaryFlags(BineGpuSubmitCoalescerHandle h,
                                                      uint64_t current_tick) {
    try {
        SubmitCoalescer* c = Unwrap(h);
        return c != nullptr ? c->CpuObservedBoundaryFlags(current_tick) : 0u;
    } catch (...) {
        return 0u;
    }
}

static int32_t AbiSubmitCoalescerLookupLatestGpuLabel(BineGpuSubmitCoalescerHandle h,
                                                      uint64_t address, uint64_t completed_tick,
                                                      int32_t use_internal_completed,
                                                      uint64_t* out_value, uint64_t* out_tick) {
    try {
        SubmitCoalescer* c = Unwrap(h);
        if (c == nullptr || out_value == nullptr) {
            return 0;
        }
        return c->LookupLatestGpuLabel(address, completed_tick, use_internal_completed != 0,
                                       *out_value, out_tick)
                   ? 1
                   : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiSubmitCoalescerOnTickCompleted(BineGpuSubmitCoalescerHandle h,
                                              uint64_t completed_tick) {
    try {
        if (SubmitCoalescer* c = Unwrap(h)) {
            c->OnTickCompleted(completed_tick);
        }
    } catch (...) {
    }
}

static uint64_t AbiSubmitCoalescerGetCompletedTick(BineGpuSubmitCoalescerHandle h) {
    try {
        SubmitCoalescer* c = Unwrap(h);
        return c != nullptr ? c->CompletedTick() : 0ull;
    } catch (...) {
        return 0ull;
    }
}

static int32_t AbiSubmitCoalescerHasUnsubmitted(BineGpuSubmitCoalescerHandle h,
                                                uint64_t current_tick) {
    try {
        SubmitCoalescer* c = Unwrap(h);
        return (c != nullptr && c->HasUnsubmitted(current_tick)) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static uint32_t AbiSubmitCoalescerUnsubmittedGpuLabelCount(BineGpuSubmitCoalescerHandle h,
                                                           uint64_t current_tick) {
    try {
        SubmitCoalescer* c = Unwrap(h);
        return c != nullptr ? c->UnsubmittedGpuLabelCount(current_tick) : 0u;
    } catch (...) {
        return 0u;
    }
}

static uint64_t AbiSubmitCoalescerUnflushedDeadlineNs(BineGpuSubmitCoalescerHandle h,
                                                      uint64_t current_tick) {
    try {
        SubmitCoalescer* c = Unwrap(h);
        return c != nullptr ? c->UnflushedDeadlineNs(current_tick) : 0ull;
    } catch (...) {
        return 0ull;
    }
}

static void AbiSubmitCoalescerOnFlushed(BineGpuSubmitCoalescerHandle h, uint64_t next_tick,
                                        uint64_t now_ns) {
    try {
        if (SubmitCoalescer* c = Unwrap(h)) {
            c->OnFlushed(next_tick, now_ns);
        }
    } catch (...) {
    }
}

static void AbiSubmitCoalescerNoteFlushTelemetry(BineGpuSubmitCoalescerHandle h,
                                                 uint32_t recorded_units,
                                                 int32_t eop_latency_triggered) {
    try {
        if (SubmitCoalescer* c = Unwrap(h)) {
            c->NoteFlushTelemetry(recorded_units, eop_latency_triggered != 0);
        }
    } catch (...) {
    }
}

static void AbiSubmitCoalescerGetTelemetry(BineGpuSubmitCoalescerHandle h, int32_t reset,
                                           uint64_t* out_eop_flushes,
                                           uint64_t* out_small_submits) {
    try {
        SubmitCoalescer* c = Unwrap(h);
        if (c == nullptr) {
            if (out_eop_flushes != nullptr) {
                *out_eop_flushes = 0ull;
            }
            if (out_small_submits != nullptr) {
                *out_small_submits = 0ull;
            }
            return;
        }
        c->GetTelemetry(reset != 0, out_eop_flushes, out_small_submits);
    } catch (...) {
    }
}

static void AbiSubmitCoalescerSetPendingCpuSignals(BineGpuSubmitCoalescerHandle h,
                                                   uint32_t count) {
    try {
        if (SubmitCoalescer* c = Unwrap(h)) {
            c->SetPendingCpuSignals(count);
        }
    } catch (...) {
    }
}

static uint32_t AbiSubmitCoalescerGetPendingCpuSignals(BineGpuSubmitCoalescerHandle h) {
    try {
        SubmitCoalescer* c = Unwrap(h);
        return c != nullptr ? c->PendingCpuSignals() : 0u;
    } catch (...) {
        return 0u;
    }
}

static int32_t AbiSubmitCoalescerDecideBoundary(BineGpuSubmitCoalescerHandle h,
                                                const BineGpuBoundaryInputs* in,
                                                BineGpuFlushDecision* out_decision) {
    try {
        SubmitCoalescer* c = Unwrap(h);
        BineGpuBoundaryInputs local_in{};
        if (c == nullptr || !CopyAbiStruct(in, local_in, bine_gpu_boundary_inputs_init)) {
            return 0;
        }
        const BineGpuFlushDecision local_out = c->DecideBoundary(local_in);
        return CommitOutStruct(out_decision, local_out) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

// --- 4. SubmitSync -----------------------------------------------------------------------------

static void AbiSubmitSyncConfigure(const BineGpuSubmitSyncConfig* cfg) {
    try {
        BineGpuSubmitSyncConfig local{};
        if (!CopyAbiStruct(cfg, local, bine_gpu_submit_sync_config_init)) {
            return;
        }
        SubmitSync::Configure(local.log_enabled != 0u, local.check_enabled != 0u);
    } catch (...) {
    }
}

static int32_t AbiSubmitSyncEnabled() {
    try {
        return SubmitSync::Enabled() ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiSubmitSyncCheckEnabled() {
    try {
        return SubmitSync::CheckEnabled() ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiSubmitSyncNoteTimeline(BineGpuVkSemaphore semaphore) {
    try {
        SubmitSync::NoteTimeline(vk::Semaphore{static_cast<VkSemaphore>(semaphore)});
    } catch (...) {
    }
}

static void AbiSubmitSyncNoteBindSignal(BineGpuVkSemaphore semaphore) {
    try {
        SubmitSync::NoteBindSignal(vk::Semaphore{static_cast<VkSemaphore>(semaphore)});
    } catch (...) {
    }
}

static void AbiSubmitSyncNoteBindWait(uint64_t wait_tick, uint64_t signal_tick) {
    try {
        SubmitSync::NoteBindWait(wait_tick, signal_tick);
    } catch (...) {
    }
}

static void AbiSubmitSyncRecord(BineGpuVkDevice device, BineGpuVkQueue queue, uint32_t submit_kind,
                                const BineGpuSemaphoreValue* waits, uint32_t wait_count,
                                const BineGpuSemaphoreValue* signals, uint32_t signal_count) {
    try {
        if (!SubmitSync::Enabled()) {
            return;
        }
        const uint32_t nw = std::min<uint32_t>(wait_count, BINE_GPU_MAX_SUBMIT_SEMAPHORES);
        const uint32_t ns = std::min<uint32_t>(signal_count, BINE_GPU_MAX_SUBMIT_SEMAPHORES);
        std::array<vk::SemaphoreSubmitInfo, BINE_GPU_MAX_SUBMIT_SEMAPHORES> vk_waits{};
        std::array<vk::SemaphoreSubmitInfo, BINE_GPU_MAX_SUBMIT_SEMAPHORES> vk_signals{};
        uint32_t valid_w = 0u;
        uint32_t valid_s = 0u;
        if (waits != nullptr) {
            for (uint32_t i = 0; i < nw; ++i) {
                BineGpuSemaphoreValue sv{};
                if (CopyAbiStruct(&waits[i], sv, bine_gpu_semaphore_value_init)) {
                    vk_waits[valid_w++] = vk::SemaphoreSubmitInfo{
                        .semaphore = vk::Semaphore{static_cast<VkSemaphore>(sv.semaphore)},
                        .value = sv.value,
                        .stageMask = vk::PipelineStageFlags2{sv.stage_mask},
                    };
                }
            }
        }
        if (signals != nullptr) {
            for (uint32_t i = 0; i < ns; ++i) {
                BineGpuSemaphoreValue sv{};
                if (CopyAbiStruct(&signals[i], sv, bine_gpu_semaphore_value_init)) {
                    vk_signals[valid_s++] = vk::SemaphoreSubmitInfo{
                        .semaphore = vk::Semaphore{static_cast<VkSemaphore>(sv.semaphore)},
                        .value = sv.value,
                        .stageMask = vk::PipelineStageFlags2{sv.stage_mask},
                    };
                }
            }
        }
        SubmitSync::Record(
            vk::Device{device}, vk::Queue{queue}, static_cast<BineGpuSubmitKind>(submit_kind),
            std::span<const vk::SemaphoreSubmitInfo>{vk_waits.data(), valid_w},
            std::span<const vk::SemaphoreSubmitInfo>{vk_signals.data(), valid_s});
    } catch (...) {
    }
}

static void AbiSubmitSyncReport(const char* reason) {
    try {
        SubmitSync::Report(reason);
    } catch (...) {
    }
}

// --- 5. LowLatency -----------------------------------------------------------------------------

static int32_t AbiLowLatencyInit(BineVkInstanceHandle instance, int32_t initial_effective_mode,
                                 BineGpuLowLatencyStatus* out_status) {
    try {
        BineCore::Vulkan::Instance* inst = Unwrap(instance);
        if (inst == nullptr) {
            return 0;
        }
        auto& ll = LowLatency::Get();
        ll.Initialize(*inst, initial_effective_mode);
        if (out_status != nullptr) {
            BineGpuLowLatencyStatus local{};
            ll.FillStatus(local);
            if (!CommitOutStruct(out_status, local)) {
                return 0;
            }
        }
        return 1;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiLowLatencyGetStatus(BineGpuLowLatencyStatus* out_status) {
    try {
        BineGpuLowLatencyStatus local{};
        LowLatency::Get().FillStatus(local);
        return CommitOutStruct(out_status, local) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiLowLatencySwapchainCreated(BineGpuVkSwapchainKHR swapchain) {
    try {
        LowLatency::Get().SwapchainCreated(
            vk::SwapchainKHR{static_cast<VkSwapchainKHR>(swapchain)});
    } catch (...) {
    }
}

static void AbiLowLatencySwapchainDestroying(BineGpuVkSwapchainKHR swapchain) {
    try {
        LowLatency::Get().SwapchainDestroying(
            vk::SwapchainKHR{static_cast<VkSwapchainKHR>(swapchain)});
    } catch (...) {
    }
}

static void AbiLowLatencyApplyMode(int32_t effective_mode) {
    try {
        LowLatency::Get().ApplyMode(effective_mode);
    } catch (...) {
    }
}

static void AbiLowLatencySetGeneratedPresents(int32_t enabled) {
    try {
        LowLatency::Get().SetGeneratedPresents(enabled != 0);
    } catch (...) {
    }
}

static void AbiLowLatencyGameFrameStart() {
    try {
        LowLatency::Get().GameFrameStart();
    } catch (...) {
    }
}

static void AbiLowLatencyGameFrameEnd() {
    try {
        LowLatency::Get().GameFrameEnd();
    } catch (...) {
    }
}

static uint64_t AbiLowLatencyRenderPresentId() {
    try {
        return LowLatency::Get().RenderPresentId();
    } catch (...) {
        return 0ull;
    }
}

static void AbiLowLatencyRenderSubmitStart() {
    try {
        LowLatency::Get().RenderSubmitStart();
    } catch (...) {
    }
}

static uint64_t AbiLowLatencyRenderSubmitEnd() {
    try {
        return LowLatency::Get().RenderSubmitEnd();
    } catch (...) {
        return 0ull;
    }
}

static void AbiLowLatencyPresentStart(uint64_t id, int32_t generated) {
    try {
        LowLatency::Get().PresentStart(id, generated != 0);
    } catch (...) {
    }
}

static void AbiLowLatencyPresentEnd(uint64_t id, int32_t generated) {
    try {
        LowLatency::Get().PresentEnd(id, generated != 0);
    } catch (...) {
    }
}

// --- 6. SubmitLatencyTrace & DirectSubmitPool --------------------------------------------------

static void AbiDirectSubmitSetModes(uint32_t mode_flags) {
    try {
        SetDirectSubmitModes(mode_flags);
    } catch (...) {
    }
}

static uint32_t AbiDirectSubmitGetModes() {
    try {
        return GetDirectSubmitModes();
    } catch (...) {
        return 0u;
    }
}

static uint64_t AbiLatencyTraceNowNs() {
    try {
        return SubmitLatencyTrace::NowNs();
    } catch (...) {
        return 0ull;
    }
}

static void AbiLatencyTraceRecordUs(uint32_t metric, uint32_t duration_us) {
    try {
        SubmitLatencyTrace::RecordUs(metric, duration_us);
    } catch (...) {
    }
}

static void AbiLatencyTraceRecordNs(uint32_t metric, uint64_t duration_ns) {
    try {
        SubmitLatencyTrace::RecordNs(metric, duration_ns);
    } catch (...) {
    }
}

static void AbiLatencyTraceNoteSubmitReturnedNs(uint64_t submit_return_ns) {
    try {
        SubmitLatencyTrace::NoteSubmitReturnedNs(submit_return_ns);
    } catch (...) {
    }
}

static void AbiLatencyTraceNoteNextEnqueueNs(uint64_t ts_ns) {
    try {
        SubmitLatencyTrace::NoteNextEnqueueOrSubmitNs(ts_ns);
    } catch (...) {
    }
}

static int32_t AbiLatencyTraceTakeSnapshotAndReset(BineGpuLatencySnapshot* out_snapshot) {
    try {
        BineGpuLatencySnapshot local{};
        SubmitLatencyTrace::TakeWindowSnapshotAndReset(local);
        return CommitOutStruct(out_snapshot, local) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static uint32_t AbiLatencyTraceFormatSummary(const BineGpuLatencySnapshot* snap, char* out_buf,
                                             uint32_t out_cap) {
    try {
        BineGpuLatencySnapshot local{};
        if (!CopyAbiStruct(snap, local, bine_gpu_latency_snapshot_init)) {
            if (out_buf != nullptr && out_cap > 0u) {
                out_buf[0] = '\0';
            }
            return 0u;
        }
        return static_cast<uint32_t>(
            SubmitLatencyTrace::FormatSummaryLine(local, out_buf, out_cap));
    } catch (...) {
        return 0u;
    }
}

static void AbiLatencyTraceOnFlipMaybePrint(uint64_t now_ns, int32_t trace_enabled) {
    try {
        SubmitLatencyTrace::OnFlipMaybePrint(now_ns, trace_enabled != 0);
    } catch (...) {
    }
}

static void AbiLatencyTraceReset() {
    try {
        SubmitLatencyTrace::Reset();
    } catch (...) {
    }
}

static BineGpuDirectSubmitPoolHandle AbiDirectSubmitPoolCreate() {
    try {
        return reinterpret_cast<BineGpuDirectSubmitPoolHandle>(new DirectSubmitPool());
    } catch (...) {
        return nullptr;
    }
}

static void AbiDirectSubmitPoolDestroy(BineGpuDirectSubmitPoolHandle h) {
    try {
        delete Unwrap(h);
    } catch (...) {
    }
}

static int32_t AbiDirectSubmitPoolStart(BineGpuDirectSubmitPoolHandle h,
                                        const BineGpuDirectSubmitHooks* hooks) {
    try {
        DirectSubmitPool* pool = Unwrap(h);
        BineGpuDirectSubmitHooks local{};
        if (pool == nullptr ||
            !CopyAbiStruct(hooks, local, bine_gpu_direct_submit_hooks_init)) {
            return 0;
        }
        return pool->Start(local) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiDirectSubmitPoolAcquireFree(BineGpuDirectSubmitPoolHandle h,
                                              uint32_t* out_batch_index) {
    try {
        DirectSubmitPool* pool = Unwrap(h);
        if (pool == nullptr || out_batch_index == nullptr) {
            return 0;
        }
        return pool->AcquireFreeBatch(*out_batch_index) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiDirectSubmitPoolEnqueue(BineGpuDirectSubmitPoolHandle h,
                                          const BineGpuDirectBatchMeta* meta) {
    try {
        DirectSubmitPool* pool = Unwrap(h);
        BineGpuDirectBatchMeta local{};
        if (pool == nullptr || !CopyAbiStruct(meta, local, bine_gpu_direct_batch_meta_init)) {
            return 0;
        }
        return pool->EnqueueSubmit(local) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiDirectSubmitPoolWake(BineGpuDirectSubmitPoolHandle h) {
    try {
        if (DirectSubmitPool* pool = Unwrap(h)) {
            pool->WakeConsumer();
        }
    } catch (...) {
    }
}

static void AbiDirectSubmitPoolDrain(BineGpuDirectSubmitPoolHandle h) {
    try {
        if (DirectSubmitPool* pool = Unwrap(h)) {
            pool->Drain();
        }
    } catch (...) {
    }
}

static void AbiDirectSubmitPoolShutdown(BineGpuDirectSubmitPoolHandle h) {
    try {
        if (DirectSubmitPool* pool = Unwrap(h)) {
            pool->Shutdown();
        }
    } catch (...) {
    }
}

static int32_t AbiDirectSubmitPoolGetStats(BineGpuDirectSubmitPoolHandle h,
                                           BineGpuDirectSubmitStats* out_stats) {
    try {
        DirectSubmitPool* pool = Unwrap(h);
        if (pool == nullptr) {
            return 0;
        }
        BineGpuDirectSubmitStats local{};
        pool->FillStats(local);
        return CommitOutStruct(out_stats, local) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

// --- 7. GameSecondaries ------------------------------------------------------------------------

static void AbiGameSecondariesSetEnabled(int32_t enabled) {
    try {
        GameSecondaries::SetEnabled(enabled != 0);
    } catch (...) {
    }
}

static int32_t AbiGameSecondariesGetEnabled() {
    try {
        return GameSecondaries::Enabled() ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiGameSecondariesActive() {
    try {
        return GameSecondaries::Active() ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiGameSecondariesBegin(const void* scheduler_token, BineVkInstanceHandle instance,
                                       BineVkTimelineHandle timeline,
                                       const BineGpuSecondaryPassFormats* formats,
                                       BineGpuVkCommandBuffer* out_secondary_cb) {
    try {
        if (out_secondary_cb != nullptr) {
            *out_secondary_cb = nullptr;
        }
        BineCore::Vulkan::Instance* inst = Unwrap(instance);
        BineCore::Vulkan::Semaphore* sem = Unwrap(timeline);
        BineGpuSecondaryPassFormats local{};
        if (inst == nullptr || sem == nullptr || out_secondary_cb == nullptr ||
            !CopyAbiStruct(formats, local, bine_gpu_secondary_pass_formats_init)) {
            return 0;
        }
        vk::CommandBuffer cb{};
        if (!GameSecondaries::Begin(scheduler_token, *inst, sem, local, cb)) {
            return 0;
        }
        *out_secondary_cb = static_cast<VkCommandBuffer>(cb);
        return 1;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiGameSecondariesCommitOrDiscard(const void* scheduler_token, int32_t primary_ok,
                                                 uint32_t draw_count,
                                                 BineGpuVkCommandBuffer* out_secondary_cb) {
    try {
        if (out_secondary_cb != nullptr) {
            *out_secondary_cb = nullptr;
        }
        vk::CommandBuffer cb{};
        if (!GameSecondaries::CommitOrDiscard(scheduler_token, primary_ok, draw_count, &cb)) {
            return 0;
        }
        if (out_secondary_cb != nullptr) {
            *out_secondary_cb = static_cast<VkCommandBuffer>(cb);
        }
        return 1;
    } catch (...) {
        return 0;
    }
}

static void AbiGameSecondariesAbort(const void* scheduler_token) {
    try {
        GameSecondaries::Abort(scheduler_token);
    } catch (...) {
    }
}

static void AbiGameSecondariesNoteAbort(uint32_t reason) {
    try {
        GameSecondaries::NoteAbort(reason);
    } catch (...) {
    }
}

static void AbiGameSecondariesNoteRefused() {
    try {
        GameSecondaries::NoteRefused();
    } catch (...) {
    }
}

static int32_t AbiGameSecondariesSnapshot(BineGpuGameSecondariesCounters* out_counters) {
    try {
        BineGpuGameSecondariesCounters local{};
        GameSecondaries::Snapshot(local);
        return CommitOutStruct(out_counters, local) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiGameSecondariesReport() {
    try {
        GameSecondaries::Report();
    } catch (...) {
    }
}

static void AbiGameSecondariesReleaseScheduler(const void* scheduler_token) {
    try {
        GameSecondaries::ReleaseScheduler(scheduler_token);
    } catch (...) {
    }
}

// --- 8. Breadcrumbs ----------------------------------------------------------------------------

static void AbiBreadcrumbsConfigure(const BineGpuBreadcrumbsConfig* cfg) {
    try {
        BineGpuBreadcrumbsConfig local{};
        if (!CopyAbiStruct(cfg, local, bine_gpu_breadcrumbs_config_init)) {
            return;
        }
        Breadcrumbs::Configure(local);
    } catch (...) {
    }
}

static const BineGpuBreadcrumbsSharedState* AbiBreadcrumbsSharedState() {
    try {
        return Breadcrumbs::SharedState();
    } catch (...) {
        return nullptr;
    }
}

static uint32_t AbiBreadcrumbsNewStream(BineVkInstanceHandle instance, const char* name) {
    try {
        BineCore::Vulkan::Instance* inst = Unwrap(instance);
        if (inst == nullptr) {
            return 16u;
        }
        return Breadcrumbs::NewStream(*inst, name);
    } catch (...) {
        return 16u;
    }
}

static uint32_t AbiBreadcrumbsNote(uint32_t stream, const BineGpuCrumb* crumb) {
    try {
        BineGpuCrumb local{};
        if (!CopyAbiStruct(crumb, local, bine_gpu_crumb_init)) {
            return 0u;
        }
        return Breadcrumbs::Note(stream, local);
    } catch (...) {
        return 0u;
    }
}

static uint32_t AbiBreadcrumbsNotePass(const BineGpuPassTrace* pass_trace) {
    try {
        BineGpuPassTrace local{};
        if (!CopyAbiStruct(pass_trace, local, bine_gpu_pass_trace_init)) {
            return 0xFFFFFFFFu;
        }
        return Breadcrumbs::NotePass(local);
    } catch (...) {
        return 0xFFFFFFFFu;
    }
}

static void AbiBreadcrumbsMark(BineGpuVkCommandBuffer cmdbuf, uint32_t stream, uint32_t id,
                               int32_t after) {
    try {
        Breadcrumbs::Mark(vk::CommandBuffer{cmdbuf}, stream, id, after != 0);
    } catch (...) {
    }
}

static uint32_t AbiBreadcrumbsArgsSlot() {
    try {
        return Breadcrumbs::ArgsSlot();
    } catch (...) {
        return 0xFFFFFFFFu;
    }
}

static void AbiBreadcrumbsCopyArgs(BineGpuVkCommandBuffer cmdbuf, BineGpuVkBuffer args_buffer,
                                   uint64_t offset, uint32_t slot) {
    try {
        Breadcrumbs::CopyArgs(vk::CommandBuffer{cmdbuf},
                              vk::Buffer{static_cast<VkBuffer>(args_buffer)}, offset, slot);
    } catch (...) {
    }
}

static void AbiBreadcrumbsReportDeviceLost(const char* where) {
    try {
        Breadcrumbs::ReportDeviceLost(where);
    } catch (...) {
    }
}

static void AbiBreadcrumbsReportStuck(const char* where) {
    try {
        Breadcrumbs::ReportStuck(where);
    } catch (...) {
    }
}

static void AbiBreadcrumbsReportUnfinished(const char* where) {
    try {
        Breadcrumbs::ReportUnfinished(where);
    } catch (...) {
    }
}

static void AbiBreadcrumbsPrintProgress() {
    try {
        Breadcrumbs::PrintProgress();
    } catch (...) {
    }
}

// --- 9. Bindless Descriptor Engine -------------------------------------------------------------

static int32_t AbiBindlessInit(BineVkInstanceHandle instance, const BineGpuBindlessConfig* cfg) {
    try {
        BineCore::Vulkan::Instance* inst = Unwrap(instance);
        BineGpuBindlessConfig local{};
        if (inst == nullptr || !CopyAbiStruct(cfg, local, bine_gpu_bindless_config_init)) {
            return 0;
        }
        return Bindless::Initialize(*inst, local) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiBindlessShutdown() {
    try {
        Bindless::Shutdown();
    } catch (...) {
    }
}

static const BineGpuBindlessSharedState* AbiBindlessSharedState() {
    try {
        return Bindless::SharedState();
    } catch (...) {
        return nullptr;
    }
}

static uint32_t AbiBindlessAcquireImage(uint32_t kind, uint64_t view_id, BineGpuVkImageView view,
                                        uint32_t layout, int32_t* out_created) {
    try {
        bool created = false;
        const uint32_t slot = Bindless::AcquireImage(
            kind, view_id, vk::ImageView{static_cast<VkImageView>(view)},
            static_cast<vk::ImageLayout>(layout), out_created != nullptr ? &created : nullptr);
        if (out_created != nullptr) {
            *out_created = created ? 1 : 0;
        }
        return slot;
    } catch (...) {
        if (out_created != nullptr) {
            *out_created = 0;
        }
        return BINE_GPU_BINDLESS_INVALID_INDEX;
    }
}

static uint32_t AbiBindlessAcquireExternalImage(uint32_t kind, BineGpuVkImageView view,
                                                uint32_t layout, int32_t* out_created) {
    try {
        bool created = false;
        const uint32_t slot = Bindless::AcquireExternalImage(
            kind, vk::ImageView{static_cast<VkImageView>(view)},
            static_cast<vk::ImageLayout>(layout), out_created != nullptr ? &created : nullptr);
        if (out_created != nullptr) {
            *out_created = created ? 1 : 0;
        }
        return slot;
    } catch (...) {
        if (out_created != nullptr) {
            *out_created = 0;
        }
        return BINE_GPU_BINDLESS_INVALID_INDEX;
    }
}

static uint32_t AbiBindlessAcquireSampler(uint64_t key, BineGpuVkSampler sampler) {
    try {
        return Bindless::AcquireSampler(key, vk::Sampler{static_cast<VkSampler>(sampler)});
    } catch (...) {
        return BINE_GPU_BINDLESS_INVALID_INDEX;
    }
}

static int32_t AbiBindlessReleaseView(uint64_t view_id, int32_t v2_ready_cleared) {
    try {
        return Bindless::ReleaseView(view_id, v2_ready_cleared != 0) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiBindlessReleaseExternalView(BineGpuVkImageView view) {
    try {
        return Bindless::ReleaseExternalView(vk::ImageView{static_cast<VkImageView>(view)}) ? 1
                                                                                            : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiBindlessReleaseSampler(BineGpuVkSampler sampler) {
    try {
        return Bindless::ReleaseSampler(vk::Sampler{static_cast<VkSampler>(sampler)}) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiBindlessNotifyTick(uint64_t tick) {
    try {
        Bindless::NotifyTick(tick);
    } catch (...) {
    }
}

static void AbiBindlessNotifyGpuTick(uint64_t gpu_tick) {
    try {
        Bindless::NotifyGpuTick(gpu_tick);
    } catch (...) {
    }
}

static void AbiBindlessNoteRecordingTick(uint64_t recording_tick) {
    try {
        Bindless::NoteRecordingTick(recording_tick);
    } catch (...) {
    }
}

// --- 10. GPL (`GplManager`, `GplPipelineStateCache`, `GplSpirvCache`) & DiskBlobStore ---------

static BineGpuGplManagerHandle AbiGplManagerCreate(BineVkInstanceHandle instance,
                                                   const BineGpuGplConfig* cfg) {
    try {
        BineCore::Vulkan::Instance* inst = Unwrap(instance);
        if (inst == nullptr) {
            return nullptr;
        }
        BineGpuGplConfig local{};
        if (cfg != nullptr) {
            if (!CopyAbiStruct(cfg, local, bine_gpu_gpl_config_init)) {
                return nullptr;
            }
        } else {
            bine_gpu_gpl_config_init(&local);
        }
        return reinterpret_cast<BineGpuGplManagerHandle>(new GplManager(*inst, local));
    } catch (...) {
        return nullptr;
    }
}

static void AbiGplManagerDestroy(BineGpuGplManagerHandle h) {
    try {
        delete Unwrap(h);
    } catch (...) {
    }
}

static void AbiGplManagerShutdown(BineGpuGplManagerHandle h) {
    try {
        if (GplManager* m = Unwrap(h)) {
            m->Shutdown();
        }
    } catch (...) {
    }
}

static int32_t AbiGplManagerIsSupported(BineGpuGplManagerHandle h) {
    try {
        GplManager* m = Unwrap(h);
        return (m != nullptr && m->IsSupported()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiGplManagerRetainsLto(BineGpuGplManagerHandle h) {
    try {
        GplManager* m = Unwrap(h);
        return (m != nullptr && m->RetainsLtoInfo()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static uint64_t AbiGplHashColorSpecConstants(const uint32_t* spec_values, uint32_t count) {
    try {
        return GplManager::HashColorSpecConstants(spec_values, count);
    } catch (...) {
        return 0ull;
    }
}

static uint64_t AbiGplHashBlendState(const BineGpuGplFragmentOutputDesc* desc,
                                     uint32_t num_color_attachments) {
    try {
        BineGpuGplFragmentOutputDesc local{};
        if (!CopyAbiStruct(desc, local, bine_gpu_gpl_fragment_output_desc_init)) {
            return 0ull;
        }
        return GplManager::HashBlendState(local, num_color_attachments);
    } catch (...) {
        return 0ull;
    }
}

static BineGpuVkPipeline AbiGplGetOrCreateVertexInput(BineGpuGplManagerHandle h,
                                                      const BineGpuGplVertexInputKey* key,
                                                      BineGpuVkPipelineCache cache,
                                                      int32_t* out_miss) {
    try {
        GplManager* m = Unwrap(h);
        BineGpuGplVertexInputKey local_key{};
        if (m == nullptr || !CopyAbiStruct(key, local_key, bine_gpu_gpl_vertex_input_key_init)) {
            return BineGpuVkPipeline{};
        }
        bool miss = false;
        const vk::Pipeline pipe = m->GetOrCreateVertexInput(
            local_key, vk::PipelineCache{static_cast<VkPipelineCache>(cache)},
            out_miss != nullptr ? &miss : nullptr);
        if (out_miss != nullptr) {
            *out_miss = miss ? 1 : 0;
        }
        return reinterpret_cast<BineGpuVkPipeline>(static_cast<VkPipeline>(pipe));
    } catch (...) {
        return BineGpuVkPipeline{};
    }
}

static BineGpuVkPipeline AbiGplGetOrCreatePreRaster(BineGpuGplManagerHandle h,
                                                    const BineGpuGplPreRasterKey* key,
                                                    const BineGpuGplPreRasterDesc* desc,
                                                    BineGpuVkPipelineCache cache,
                                                    int32_t* out_miss) {
    try {
        GplManager* m = Unwrap(h);
        BineGpuGplPreRasterKey local_key{};
        BineGpuGplPreRasterDesc local_desc{};
        if (m == nullptr ||
            !CopyAbiStruct(key, local_key, bine_gpu_gpl_pre_raster_key_init) ||
            !CopyAbiStruct(desc, local_desc, bine_gpu_gpl_pre_raster_desc_init)) {
            return BineGpuVkPipeline{};
        }
        bool miss = false;
        const vk::Pipeline pipe = m->GetOrCreatePreRaster(
            local_key, local_desc, vk::PipelineCache{static_cast<VkPipelineCache>(cache)},
            out_miss != nullptr ? &miss : nullptr);
        if (out_miss != nullptr) {
            *out_miss = miss ? 1 : 0;
        }
        return reinterpret_cast<BineGpuVkPipeline>(static_cast<VkPipeline>(pipe));
    } catch (...) {
        return BineGpuVkPipeline{};
    }
}

static BineGpuVkPipeline AbiGplGetOrCreateFragmentShader(BineGpuGplManagerHandle h,
                                                         const BineGpuGplFragmentShaderKey* key,
                                                         const BineGpuGplFragmentShaderDesc* desc,
                                                         BineGpuVkPipelineCache cache,
                                                         int32_t* out_miss) {
    try {
        GplManager* m = Unwrap(h);
        BineGpuGplFragmentShaderKey local_key{};
        BineGpuGplFragmentShaderDesc local_desc{};
        if (m == nullptr ||
            !CopyAbiStruct(key, local_key, bine_gpu_gpl_fragment_shader_key_init) ||
            !CopyAbiStruct(desc, local_desc, bine_gpu_gpl_fragment_shader_desc_init)) {
            return BineGpuVkPipeline{};
        }
        if (local_key.has_spec_constants == 0u || m->UsesDynamicFsSpec()) {
            bine_gpu_gpl_fragment_shader_key_clear_spec(&local_key);
            std::memset(local_desc.spec_values, 0, sizeof(local_desc.spec_values));
        }
        bool miss = false;
        const vk::Pipeline pipe = m->GetOrCreateFragmentShader(
            local_key, local_desc, vk::PipelineCache{static_cast<VkPipelineCache>(cache)},
            out_miss != nullptr ? &miss : nullptr);
        if (out_miss != nullptr) {
            *out_miss = miss ? 1 : 0;
        }
        return reinterpret_cast<BineGpuVkPipeline>(static_cast<VkPipeline>(pipe));
    } catch (...) {
        return BineGpuVkPipeline{};
    }
}

static BineGpuVkPipeline AbiGplGetOrCreateFragmentOutput(BineGpuGplManagerHandle h,
                                                         const BineGpuGplFragmentOutputKey* key,
                                                         const BineGpuGplFragmentOutputDesc* desc,
                                                         BineGpuVkPipelineCache cache,
                                                         int32_t* out_miss) {
    try {
        GplManager* m = Unwrap(h);
        BineGpuGplFragmentOutputKey local_key{};
        BineGpuGplFragmentOutputDesc local_desc{};
        if (m == nullptr ||
            !CopyAbiStruct(key, local_key, bine_gpu_gpl_fragment_output_key_init) ||
            !CopyAbiStruct(desc, local_desc, bine_gpu_gpl_fragment_output_desc_init)) {
            return BineGpuVkPipeline{};
        }
        bool miss = false;
        const vk::Pipeline pipe = m->GetOrCreateFragmentOutput(
            local_key, local_desc, vk::PipelineCache{static_cast<VkPipelineCache>(cache)},
            out_miss != nullptr ? &miss : nullptr);
        if (out_miss != nullptr) {
            *out_miss = miss ? 1 : 0;
        }
        return reinterpret_cast<BineGpuVkPipeline>(static_cast<VkPipeline>(pipe));
    } catch (...) {
        return BineGpuVkPipeline{};
    }
}

static BineGpuVkPipeline AbiGplLinkPipeline(BineGpuGplManagerHandle h, BineGpuVkPipeline vi,
                                            BineGpuVkPipeline pre_raster,
                                            BineGpuVkPipeline frag_shader,
                                            BineGpuVkPipeline frag_out,
                                            BineGpuVkPipelineLayout layout,
                                            BineGpuVkPipelineCache cache, int32_t optimized) {
    try {
        GplManager* m = Unwrap(h);
        if (m == nullptr) {
            return BineGpuVkPipeline{};
        }
        const vk::Pipeline pipe = m->LinkPipeline(
            vk::Pipeline{static_cast<VkPipeline>(vi)},
            vk::Pipeline{static_cast<VkPipeline>(pre_raster)},
            vk::Pipeline{static_cast<VkPipeline>(frag_shader)},
            vk::Pipeline{static_cast<VkPipeline>(frag_out)},
            vk::PipelineLayout{static_cast<VkPipelineLayout>(layout)},
            vk::PipelineCache{static_cast<VkPipelineCache>(cache)}, optimized != 0);
        return reinterpret_cast<BineGpuVkPipeline>(static_cast<VkPipeline>(pipe));
    } catch (...) {
        return BineGpuVkPipeline{};
    }
}

static BineGpuVkPipeline AbiGplFindOptimized(BineGpuGplManagerHandle h,
                                             const BineGpuGplFullPipelineKey* key) {
    try {
        GplManager* m = Unwrap(h);
        BineGpuGplFullPipelineKey local_key{};
        if (m == nullptr ||
            !CopyAbiStruct(key, local_key, bine_gpu_gpl_full_pipeline_key_init)) {
            return BineGpuVkPipeline{};
        }
        const vk::Pipeline pipe = m->FindOptimized(local_key);
        return reinterpret_cast<BineGpuVkPipeline>(static_cast<VkPipeline>(pipe));
    } catch (...) {
        return BineGpuVkPipeline{};
    }
}

static void AbiGplStoreOptimized(BineGpuGplManagerHandle h, const BineGpuGplFullPipelineKey* key,
                                 BineGpuVkPipeline pipeline, int32_t take_ownership) {
    try {
        GplManager* m = Unwrap(h);
        BineGpuGplFullPipelineKey local_key{};
        if (m == nullptr ||
            !CopyAbiStruct(key, local_key, bine_gpu_gpl_full_pipeline_key_init)) {
            return;
        }
        m->StoreOptimized(local_key, vk::Pipeline{static_cast<VkPipeline>(pipeline)},
                          take_ownership != 0);
    } catch (...) {
    }
}

static void AbiGplEnqueueLtoTask(BineGpuGplManagerHandle h, BineGpuRenderVoidTaskFn task_fn,
                                 void* user_data, BineGpuRenderDestroyCtxFn destroy_fn) {
    try {
        GplManager* m = Unwrap(h);
        if (m == nullptr) {
            if (destroy_fn != nullptr) {
                destroy_fn(user_data);
            }
            return;
        }
        m->EnqueueLtoTask(task_fn, user_data, destroy_fn);
    } catch (...) {
    }
}

static void AbiGplRetirePipeline(BineGpuGplManagerHandle h, BineGpuVkPipeline pipeline,
                                 uint64_t retire_frame) {
    try {
        if (GplManager* m = Unwrap(h)) {
            m->RetirePipeline(vk::Pipeline{static_cast<VkPipeline>(pipeline)}, retire_frame);
        }
    } catch (...) {
    }
}

static void AbiGplDrainRetired(BineGpuGplManagerHandle h, uint64_t current_frame) {
    try {
        if (GplManager* m = Unwrap(h)) {
            m->DrainRetired(current_frame);
        }
    } catch (...) {
    }
}

static int32_t AbiGplGetStats(BineGpuGplManagerHandle h, BineGpuGplStats* out_stats) {
    try {
        GplManager* m = Unwrap(h);
        if (m == nullptr) {
            return 0;
        }
        BineGpuGplStats local{};
        m->FillStats(local);
        return CommitOutStruct(out_stats, local) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static BineGpuGplPipelineCacheHandle AbiGplPipelineCacheCreate() {
    try {
        return reinterpret_cast<BineGpuGplPipelineCacheHandle>(new GplPipelineStateCache());
    } catch (...) {
        return nullptr;
    }
}

static void AbiGplPipelineCacheDestroy(BineGpuGplPipelineCacheHandle h) {
    try {
        GplPipelineStateCache* c = Unwrap(h);
        if (c == nullptr || c == &GplPipelineStateCache::Global()) {
            return;
        }
        delete c;
    } catch (...) {
    }
}

static BineGpuGplPipelineCacheHandle AbiGplPipelineCacheGlobal() {
    try {
        return reinterpret_cast<BineGpuGplPipelineCacheHandle>(&GplPipelineStateCache::Global());
    } catch (...) {
        return nullptr;
    }
}

static int32_t AbiGplPipelineCacheLoad(BineGpuGplPipelineCacheHandle h, const char* path_utf8,
                                       const BineGpuGplCacheKey* expected_key) {
    try {
        GplPipelineStateCache* c = Unwrap(h);
        BineGpuGplCacheKey local_key{};
        if (c == nullptr || path_utf8 == nullptr ||
            !CopyAbiStruct(expected_key, local_key, bine_gpu_gpl_cache_key_init)) {
            return 0;
        }
        return c->Load(PathFromUtf8(path_utf8), local_key) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiGplPipelineCacheSave(BineGpuGplPipelineCacheHandle h, const char* path_utf8,
                                       const BineGpuGplCacheKey* key) {
    try {
        GplPipelineStateCache* c = Unwrap(h);
        BineGpuGplCacheKey local_key{};
        if (c == nullptr || path_utf8 == nullptr ||
            !CopyAbiStruct(key, local_key, bine_gpu_gpl_cache_key_init)) {
            return 0;
        }
        return c->Save(PathFromUtf8(path_utf8), local_key) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiGplPipelineCacheSaveIfDirty(BineGpuGplPipelineCacheHandle h,
                                              const char* path_utf8,
                                              const BineGpuGplCacheKey* key) {
    try {
        GplPipelineStateCache* c = Unwrap(h);
        BineGpuGplCacheKey local_key{};
        if (c == nullptr || path_utf8 == nullptr ||
            !CopyAbiStruct(key, local_key, bine_gpu_gpl_cache_key_init)) {
            return 0;
        }
        return c->SaveIfDirty(PathFromUtf8(path_utf8), local_key) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiGplPipelineCacheRecord(BineGpuGplPipelineCacheHandle h,
                                         const BineGpuGplPipelineStateEntry* entry) {
    try {
        GplPipelineStateCache* c = Unwrap(h);
        BineGpuGplPipelineStateEntry local{};
        if (c == nullptr ||
            !CopyAbiStruct(entry, local, bine_gpu_gpl_pipeline_state_entry_init)) {
            return 0;
        }
        return c->RecordPipeline(local) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiGplPipelineCacheForEach(BineGpuGplPipelineCacheHandle h,
                                       BineGpuGplPipelineEntryVisitFn visit_fn, void* user_data) {
    try {
        if (GplPipelineStateCache* c = Unwrap(h)) {
            c->ForEach(visit_fn, user_data);
        }
    } catch (...) {
    }
}

static uint64_t AbiGplPipelineCacheCount(BineGpuGplPipelineCacheHandle h) {
    try {
        GplPipelineStateCache* c = Unwrap(h);
        return c != nullptr ? static_cast<uint64_t>(c->Count()) : 0ull;
    } catch (...) {
        return 0ull;
    }
}

static int32_t AbiGplPipelineCacheIsDirty(BineGpuGplPipelineCacheHandle h) {
    try {
        GplPipelineStateCache* c = Unwrap(h);
        return (c != nullptr && c->IsDirty()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiGplPipelineCacheClear(BineGpuGplPipelineCacheHandle h) {
    try {
        if (GplPipelineStateCache* c = Unwrap(h)) {
            c->Clear();
        }
    } catch (...) {
    }
}

static inline void NormalizeSpirvCacheAbiKey(BineGpuGplCacheKey& k) noexcept {
    if ((k.header_flags & BINE_GPU_GPL_CACHE_FLAG_FS_DYNAMIC_SPEC) != 0u) {
        k.ready_flags |= (1ull << 62);
    }
}

static void AbiGplSpirvCacheRecordRuntime(const BineGpuGplSpirvEntry* entry) {
    try {
        BineGpuGplSpirvEntry local{};
        if (!CopyAbiStruct(entry, local, bine_gpu_gpl_spirv_entry_init)) {
            return;
        }
        if (local.stage == 0u && local.has_spec_constants == 0u) {
            std::memset(local.spec_values, 0, sizeof(local.spec_values));
        }
        GplSpirvCache::RecordRuntimeEntry(local);
    } catch (...) {
    }
}

static int32_t AbiGplSpirvCacheRuntimeDirty() {
    try {
        return GplSpirvCache::RuntimeDirty() ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static uint64_t AbiGplSpirvCacheRuntimeCount() {
    try {
        return static_cast<uint64_t>(GplSpirvCache::RuntimeCount());
    } catch (...) {
        return 0ull;
    }
}

static int32_t AbiGplSpirvCacheSaveRuntimeIfDirty(const char* path_utf8,
                                                  const BineGpuGplCacheKey* key) {
    try {
        BineGpuGplCacheKey local_key{};
        if (path_utf8 == nullptr ||
            !CopyAbiStruct(key, local_key, bine_gpu_gpl_cache_key_init)) {
            return 0;
        }
        NormalizeSpirvCacheAbiKey(local_key);
        return GplSpirvCache::SaveRuntimeIfDirty(PathFromUtf8(path_utf8), local_key) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiGplSpirvCacheIsHeaderValid(const char* path_utf8,
                                             const BineGpuGplCacheKey* expected_key) {
    try {
        BineGpuGplCacheKey local_key{};
        if (path_utf8 == nullptr ||
            !CopyAbiStruct(expected_key, local_key, bine_gpu_gpl_cache_key_init)) {
            return 0;
        }
        NormalizeSpirvCacheAbiKey(local_key);
        return GplSpirvCache::IsHeaderValid(PathFromUtf8(path_utf8), local_key) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiGplSpirvCacheLoad(const char* path_utf8, const BineGpuGplCacheKey* expected_key,
                                    BineGpuGplSpirvEntryVisitFn visit_fn, void* user_data) {
    try {
        BineGpuGplCacheKey local_key{};
        if (path_utf8 == nullptr ||
            !CopyAbiStruct(expected_key, local_key, bine_gpu_gpl_cache_key_init)) {
            return 0;
        }
        NormalizeSpirvCacheAbiKey(local_key);
        return GplSpirvCache::Load(PathFromUtf8(path_utf8), local_key, visit_fn, user_data) ? 1
                                                                                            : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiGplSpirvCacheSave(const char* path_utf8, const BineGpuGplCacheKey* key,
                                    const BineGpuGplSpirvEntry* entries, uint32_t entry_count) {
    try {
        BineGpuGplCacheKey local_key{};
        if (path_utf8 == nullptr ||
            !CopyAbiStruct(key, local_key, bine_gpu_gpl_cache_key_init)) {
            return 0;
        }
        NormalizeSpirvCacheAbiKey(local_key);
        if (entry_count > 0u && entries == nullptr) {
            return 0;
        }
        std::vector<BineGpuGplSpirvEntry> validated;
        validated.reserve(entry_count);
        for (uint32_t i = 0; i < entry_count; ++i) {
            BineGpuGplSpirvEntry item{};
            if (!CopyAbiStruct(&entries[i], item, bine_gpu_gpl_spirv_entry_init)) {
                return 0;
            }
            if (item.stage == 0u && item.has_spec_constants == 0u) {
                std::memset(item.spec_values, 0, sizeof(item.spec_values));
            }
            validated.push_back(item);
        }
        return GplSpirvCache::Save(PathFromUtf8(path_utf8), local_key, validated) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static BineGpuBlobStoreHandle AbiBlobStoreCreate() {
    try {
        return reinterpret_cast<BineGpuBlobStoreHandle>(new DiskBlobStore());
    } catch (...) {
        return nullptr;
    }
}

static void AbiBlobStoreDestroy(BineGpuBlobStoreHandle h) {
    try {
        delete Unwrap(h);
    } catch (...) {
    }
}

static int32_t AbiBlobStoreOpen(BineGpuBlobStoreHandle h, const char* dir_utf8) {
    try {
        DiskBlobStore* s = Unwrap(h);
        if (s == nullptr || dir_utf8 == nullptr) {
            return 0;
        }
        return s->Open(PathFromUtf8(dir_utf8)) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiBlobStoreClose(BineGpuBlobStoreHandle h) {
    try {
        if (DiskBlobStore* s = Unwrap(h)) {
            s->Close();
        }
    } catch (...) {
    }
}

static void AbiBlobStoreClear(BineGpuBlobStoreHandle h) {
    try {
        if (DiskBlobStore* s = Unwrap(h)) {
            s->Clear();
        }
    } catch (...) {
    }
}

static int32_t AbiBlobStoreSave(BineGpuBlobStoreHandle h, const char* ext_utf8,
                                const char* key_utf8, const uint8_t* bytes, uint64_t size) {
    try {
        DiskBlobStore* s = Unwrap(h);
        if (s == nullptr || ext_utf8 == nullptr || key_utf8 == nullptr ||
            (size > 0u && bytes == nullptr)) {
            return 0;
        }
        return s->Save(ext_utf8, key_utf8,
                       std::span<const uint8_t>{bytes, static_cast<std::size_t>(size)})
                   ? 1
                   : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiBlobStoreLoad(BineGpuBlobStoreHandle h, const char* ext_utf8,
                                const char* key_utf8, BineGpuBlobVisitFn visit_fn,
                                void* user_data) {
    try {
        DiskBlobStore* s = Unwrap(h);
        if (s == nullptr || ext_utf8 == nullptr || key_utf8 == nullptr) {
            return 0;
        }
        return s->Load(ext_utf8, key_utf8, visit_fn, user_data) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiBlobStoreForEach(BineGpuBlobStoreHandle h, const char* ext_utf8,
                                BineGpuBlobVisitFn visit_fn, void* user_data) {
    try {
        DiskBlobStore* s = Unwrap(h);
        if (s == nullptr || ext_utf8 == nullptr) {
            return;
        }
        s->ForEach(ext_utf8, visit_fn, user_data);
    } catch (...) {
    }
}

// --- 11. Neutral SchedulerCore Mechanics -------------------------------------------------------

static BineGpuSchedulerCoreHandle AbiSchedulerCoreCreate(const BineGpuSchedulerCoreConfig* cfg) {
    try {
        BineGpuSchedulerCoreConfig local{};
        if (!CopyAbiStruct(cfg, local, bine_gpu_scheduler_core_config_init)) {
            return nullptr;
        }
        return reinterpret_cast<BineGpuSchedulerCoreHandle>(new SchedulerCore(local));
    } catch (...) {
        return nullptr;
    }
}

static void AbiSchedulerCoreDestroy(BineGpuSchedulerCoreHandle h) {
    try {
        delete Unwrap(h);
    } catch (...) {
    }
}

static void AbiSchedulerCoreSetRendersFrames(BineGpuSchedulerCoreHandle h,
                                             int32_t renders_frames) {
    try {
        if (SchedulerCore* sc = Unwrap(h)) {
            sc->SetRendersFrames(renders_frames != 0);
        }
    } catch (...) {
    }
}

static int32_t AbiSchedulerCoreQueueSubmit(BineGpuSchedulerCoreHandle h,
                                           const BineGpuQueueSubmitDesc* desc) {
    try {
        SchedulerCore* sc = Unwrap(h);
        BineGpuQueueSubmitDesc local{};
        if (sc == nullptr || !CopyAbiStruct(desc, local, bine_gpu_queue_submit_desc_init)) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        return static_cast<int32_t>(sc->QueueSubmit(local));
    } catch (...) {
        return static_cast<int32_t>(VK_ERROR_UNKNOWN);
    }
}

static void AbiSchedulerCoreCmdBeginRendering(BineGpuVkCommandBuffer cmdbuf,
                                              const BineGpuRenderingDesc* desc) {
    try {
        BineGpuRenderingDesc local{};
        if (!CopyAbiStruct(desc, local, bine_gpu_rendering_desc_init)) {
            return;
        }
        SchedulerCore::CmdBeginRendering(vk::CommandBuffer{cmdbuf}, local);
    } catch (...) {
    }
}

static void AbiSchedulerCoreCmdEndRendering(BineGpuVkCommandBuffer cmdbuf, uint32_t crumb_stream,
                                            uint32_t crumb_id) {
    try {
        SchedulerCore::CmdEndRendering(vk::CommandBuffer{cmdbuf}, crumb_stream, crumb_id);
    } catch (...) {
    }
}

static void AbiSchedulerCoreNoteHostCopySource(BineGpuSchedulerCoreHandle h, uint64_t address,
                                               uint64_t size, uint64_t* out_seq) {
    try {
        if (SchedulerCore* sc = Unwrap(h)) {
            sc->NoteHostCopySource(address, size, out_seq);
        }
    } catch (...) {
    }
}

static int32_t AbiSchedulerCoreHasHostCopyOverlap(BineGpuSchedulerCoreHandle h, uint64_t address,
                                                  uint64_t size) {
    try {
        SchedulerCore* sc = Unwrap(h);
        return (sc != nullptr && sc->HasHostCopyOverlap(address, size)) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static uint64_t AbiSchedulerCoreCurrentHostCopySeq(BineGpuSchedulerCoreHandle h) {
    try {
        SchedulerCore* sc = Unwrap(h);
        return sc != nullptr ? sc->CurrentHostCopySeq() : 0ull;
    } catch (...) {
        return 0ull;
    }
}

static void AbiSchedulerCoreMarkHostCopiesDone(BineGpuSchedulerCoreHandle h, uint64_t seen_seq) {
    try {
        if (SchedulerCore* sc = Unwrap(h)) {
            sc->MarkHostCopiesDone(seen_seq);
        }
    } catch (...) {
    }
}

static void AbiSchedulerCoreDeferOperation(BineGpuSchedulerCoreHandle h, uint64_t gpu_tick,
                                           BineGpuRenderVoidTaskFn task_fn, void* user_data,
                                           BineGpuRenderDestroyCtxFn destroy_fn) {
    try {
        SchedulerCore* sc = Unwrap(h);
        if (sc == nullptr) {
            if (destroy_fn != nullptr) {
                destroy_fn(user_data);
            }
            return;
        }
        sc->DeferOperation(gpu_tick, task_fn, user_data, destroy_fn);
    } catch (...) {
    }
}

static uint32_t AbiSchedulerCorePopPendingOperations(BineGpuSchedulerCoreHandle h,
                                                     int32_t force_poll) {
    try {
        SchedulerCore* sc = Unwrap(h);
        return sc != nullptr ? sc->PopPendingOperations(force_poll != 0) : 0u;
    } catch (...) {
        return 0u;
    }
}

static uint32_t AbiSchedulerCorePendingOperationCount(BineGpuSchedulerCoreHandle h) {
    try {
        SchedulerCore* sc = Unwrap(h);
        return sc != nullptr ? sc->PendingOperationCount() : 0u;
    } catch (...) {
        return 0u;
    }
}

static void AbiSchedulerCoreDeferPriorityOperation(BineGpuSchedulerCoreHandle h, uint64_t gpu_tick,
                                                   BineGpuRenderVoidTaskFn task_fn,
                                                   void* user_data,
                                                   BineGpuRenderDestroyCtxFn destroy_fn) {
    try {
        SchedulerCore* sc = Unwrap(h);
        if (sc == nullptr) {
            if (destroy_fn != nullptr) {
                destroy_fn(user_data);
            }
            return;
        }
        sc->DeferPriorityOperation(gpu_tick, task_fn, user_data, destroy_fn);
    } catch (...) {
    }
}

static void AbiSchedulerCoreDeferToSubmission(BineGpuSchedulerCoreHandle h, uint64_t batch_seq,
                                              BineGpuRenderTickTaskFn task_fn, void* user_data,
                                              BineGpuRenderDestroyCtxFn destroy_fn) {
    try {
        SchedulerCore* sc = Unwrap(h);
        if (sc == nullptr) {
            if (destroy_fn != nullptr) {
                destroy_fn(user_data);
            }
            return;
        }
        sc->DeferToSubmission(batch_seq, task_fn, user_data, destroy_fn);
    } catch (...) {
    }
}

static uint32_t AbiSchedulerCoreRunSubmissionDeferred(BineGpuSchedulerCoreHandle h,
                                                      const uint64_t* batch_seqs,
                                                      const uint64_t* timeline_ticks,
                                                      uint32_t batch_count) {
    try {
        SchedulerCore* sc = Unwrap(h);
        if (sc == nullptr || batch_count == 0u || batch_seqs == nullptr ||
            timeline_ticks == nullptr) {
            return 0u;
        }
        return sc->RunSubmissionDeferred(std::span<const uint64_t>{batch_seqs, batch_count},
                                         std::span<const uint64_t>{timeline_ticks, batch_count});
    } catch (...) {
        return 0u;
    }
}

static int32_t AbiSchedulerCoreNoteSubmitted(BineGpuSchedulerCoreHandle h,
                                             uint64_t submitted_tick) {
    try {
        SchedulerCore* sc = Unwrap(h);
        return (sc != nullptr && sc->NoteSubmitted(submitted_tick)) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static uint64_t AbiSchedulerCoreSubmittedTick(BineGpuSchedulerCoreHandle h) {
    try {
        SchedulerCore* sc = Unwrap(h);
        return sc != nullptr ? sc->SubmittedTick() : 0ull;
    } catch (...) {
        return 0ull;
    }
}

static int32_t AbiSchedulerCoreHasUrgentWaiters(BineGpuSchedulerCoreHandle h) {
    try {
        SchedulerCore* sc = Unwrap(h);
        return (sc != nullptr && sc->HasUrgentWaiters()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiSchedulerCoreWaitSubmitted(BineGpuSchedulerCoreHandle h, uint64_t target_tick,
                                          BineGpuDirectSubmitPoolHandle wake_pool) {
    try {
        if (SchedulerCore* sc = Unwrap(h)) {
            sc->WaitSubmitted(target_tick, Unwrap(wake_pool));
        }
    } catch (...) {
    }
}

// --- Root API Table Export ---------------------------------------------------------------------

static const BineGpuRenderApi g_gpu_render_api = {
    .struct_size = static_cast<uint32_t>(sizeof(BineGpuRenderApi)),
    .abi_version = BINE_GPU_RENDER_ABI_VERSION,

    .submit_mutex_set_watchdog_diag = AbiSubmitMutexSetWatchdogDiag,
    .submit_mutex_get_watchdog_diag = AbiSubmitMutexGetWatchdogDiag,
    .submit_mutex_create = AbiSubmitMutexCreate,
    .submit_mutex_destroy = AbiSubmitMutexDestroy,
    .queue_mutex_get = AbiQueueMutexGet,
    .scheduler_submit_mutex_get = AbiSchedulerSubmitMutexGet,
    .submit_mutex_lock = AbiSubmitMutexLock,
    .submit_mutex_unlock = AbiSubmitMutexUnlock,
    .submit_mutex_try_lock = AbiSubmitMutexTryLock,
    .submit_mutex_describe = AbiSubmitMutexDescribe,

    .submit_order_create = AbiSubmitOrderCreate,
    .submit_order_destroy = AbiSubmitOrderDestroy,
    .submit_order_enabled = AbiSubmitOrderEnabled,
    .submit_order_lock = AbiSubmitOrderLock,
    .submit_order_unlock = AbiSubmitOrderUnlock,

    .label_table_create = AbiLabelTableCreate,
    .label_table_destroy = AbiLabelTableDestroy,
    .label_table_record = AbiLabelTableRecord,
    .label_table_lookup_latest = AbiLabelTableLookupLatest,
    .label_table_clear = AbiLabelTableClear,

    .submit_coalescer_create = AbiSubmitCoalescerCreate,
    .submit_coalescer_destroy = AbiSubmitCoalescerDestroy,
    .submit_coalescer_get_config = AbiSubmitCoalescerGetConfig,
    .submit_coalescer_record_gpu_label = AbiSubmitCoalescerRecordGpuLabel,
    .submit_coalescer_mark_cpu_boundary_mask = AbiSubmitCoalescerMarkCpuBoundaryMask,
    .submit_coalescer_get_cpu_boundary_flags = AbiSubmitCoalescerGetCpuBoundaryFlags,
    .submit_coalescer_lookup_latest_gpu_label = AbiSubmitCoalescerLookupLatestGpuLabel,
    .submit_coalescer_on_tick_completed = AbiSubmitCoalescerOnTickCompleted,
    .submit_coalescer_get_completed_tick = AbiSubmitCoalescerGetCompletedTick,
    .submit_coalescer_has_unsubmitted = AbiSubmitCoalescerHasUnsubmitted,
    .submit_coalescer_unsubmitted_gpu_label_count = AbiSubmitCoalescerUnsubmittedGpuLabelCount,
    .submit_coalescer_unflushed_deadline_ns = AbiSubmitCoalescerUnflushedDeadlineNs,
    .submit_coalescer_on_flushed = AbiSubmitCoalescerOnFlushed,
    .submit_coalescer_note_flush_telemetry = AbiSubmitCoalescerNoteFlushTelemetry,
    .submit_coalescer_get_telemetry = AbiSubmitCoalescerGetTelemetry,
    .submit_coalescer_set_pending_cpu_signals = AbiSubmitCoalescerSetPendingCpuSignals,
    .submit_coalescer_get_pending_cpu_signals = AbiSubmitCoalescerGetPendingCpuSignals,
    .submit_coalescer_decide_boundary = AbiSubmitCoalescerDecideBoundary,

    .submit_sync_configure = AbiSubmitSyncConfigure,
    .submit_sync_enabled = AbiSubmitSyncEnabled,
    .submit_sync_check_enabled = AbiSubmitSyncCheckEnabled,
    .submit_sync_note_timeline = AbiSubmitSyncNoteTimeline,
    .submit_sync_note_bind_signal = AbiSubmitSyncNoteBindSignal,
    .submit_sync_note_bind_wait = AbiSubmitSyncNoteBindWait,
    .submit_sync_record = AbiSubmitSyncRecord,
    .submit_sync_report = AbiSubmitSyncReport,

    .low_latency_init = AbiLowLatencyInit,
    .low_latency_get_status = AbiLowLatencyGetStatus,
    .low_latency_swapchain_created = AbiLowLatencySwapchainCreated,
    .low_latency_swapchain_destroying = AbiLowLatencySwapchainDestroying,
    .low_latency_apply_mode = AbiLowLatencyApplyMode,
    .low_latency_set_generated_presents = AbiLowLatencySetGeneratedPresents,
    .low_latency_game_frame_start = AbiLowLatencyGameFrameStart,
    .low_latency_game_frame_end = AbiLowLatencyGameFrameEnd,
    .low_latency_render_present_id = AbiLowLatencyRenderPresentId,
    .low_latency_render_submit_start = AbiLowLatencyRenderSubmitStart,
    .low_latency_render_submit_end = AbiLowLatencyRenderSubmitEnd,
    .low_latency_present_start = AbiLowLatencyPresentStart,
    .low_latency_present_end = AbiLowLatencyPresentEnd,

    .direct_submit_set_modes = AbiDirectSubmitSetModes,
    .direct_submit_get_modes = AbiDirectSubmitGetModes,
    .latency_trace_now_ns = AbiLatencyTraceNowNs,
    .latency_trace_record_us = AbiLatencyTraceRecordUs,
    .latency_trace_record_ns = AbiLatencyTraceRecordNs,
    .latency_trace_note_submit_returned_ns = AbiLatencyTraceNoteSubmitReturnedNs,
    .latency_trace_note_next_enqueue_ns = AbiLatencyTraceNoteNextEnqueueNs,
    .latency_trace_take_snapshot_and_reset = AbiLatencyTraceTakeSnapshotAndReset,
    .latency_trace_format_summary = AbiLatencyTraceFormatSummary,
    .latency_trace_on_flip_maybe_print = AbiLatencyTraceOnFlipMaybePrint,
    .latency_trace_reset = AbiLatencyTraceReset,

    .direct_submit_pool_create = AbiDirectSubmitPoolCreate,
    .direct_submit_pool_destroy = AbiDirectSubmitPoolDestroy,
    .direct_submit_pool_start = AbiDirectSubmitPoolStart,
    .direct_submit_pool_acquire_free = AbiDirectSubmitPoolAcquireFree,
    .direct_submit_pool_enqueue = AbiDirectSubmitPoolEnqueue,
    .direct_submit_pool_wake = AbiDirectSubmitPoolWake,
    .direct_submit_pool_drain = AbiDirectSubmitPoolDrain,
    .direct_submit_pool_shutdown = AbiDirectSubmitPoolShutdown,
    .direct_submit_pool_get_stats = AbiDirectSubmitPoolGetStats,

    .game_secondaries_set_enabled = AbiGameSecondariesSetEnabled,
    .game_secondaries_get_enabled = AbiGameSecondariesGetEnabled,
    .game_secondaries_active = AbiGameSecondariesActive,
    .game_secondaries_begin = AbiGameSecondariesBegin,
    .game_secondaries_commit_or_discard = AbiGameSecondariesCommitOrDiscard,
    .game_secondaries_abort = AbiGameSecondariesAbort,
    .game_secondaries_note_abort = AbiGameSecondariesNoteAbort,
    .game_secondaries_note_refused = AbiGameSecondariesNoteRefused,
    .game_secondaries_snapshot = AbiGameSecondariesSnapshot,
    .game_secondaries_report = AbiGameSecondariesReport,
    .game_secondaries_release_scheduler = AbiGameSecondariesReleaseScheduler,

    .breadcrumbs_configure = AbiBreadcrumbsConfigure,
    .breadcrumbs_shared_state = AbiBreadcrumbsSharedState,
    .breadcrumbs_new_stream = AbiBreadcrumbsNewStream,
    .breadcrumbs_note = AbiBreadcrumbsNote,
    .breadcrumbs_note_pass = AbiBreadcrumbsNotePass,
    .breadcrumbs_mark = AbiBreadcrumbsMark,
    .breadcrumbs_args_slot = AbiBreadcrumbsArgsSlot,
    .breadcrumbs_copy_args = AbiBreadcrumbsCopyArgs,
    .breadcrumbs_report_device_lost = AbiBreadcrumbsReportDeviceLost,
    .breadcrumbs_report_stuck = AbiBreadcrumbsReportStuck,
    .breadcrumbs_report_unfinished = AbiBreadcrumbsReportUnfinished,
    .breadcrumbs_print_progress = AbiBreadcrumbsPrintProgress,

    .bindless_init = AbiBindlessInit,
    .bindless_shutdown = AbiBindlessShutdown,
    .bindless_shared_state = AbiBindlessSharedState,
    .bindless_acquire_image = AbiBindlessAcquireImage,
    .bindless_acquire_external_image = AbiBindlessAcquireExternalImage,
    .bindless_acquire_sampler = AbiBindlessAcquireSampler,
    .bindless_release_view = AbiBindlessReleaseView,
    .bindless_release_external_view = AbiBindlessReleaseExternalView,
    .bindless_release_sampler = AbiBindlessReleaseSampler,
    .bindless_notify_tick = AbiBindlessNotifyTick,
    .bindless_notify_gpu_tick = AbiBindlessNotifyGpuTick,
    .bindless_note_recording_tick = AbiBindlessNoteRecordingTick,

    .gpl_manager_create = AbiGplManagerCreate,
    .gpl_manager_destroy = AbiGplManagerDestroy,
    .gpl_manager_shutdown = AbiGplManagerShutdown,
    .gpl_manager_is_supported = AbiGplManagerIsSupported,
    .gpl_manager_retains_lto = AbiGplManagerRetainsLto,
    .gpl_hash_color_spec_constants = AbiGplHashColorSpecConstants,
    .gpl_hash_blend_state = AbiGplHashBlendState,
    .gpl_get_or_create_vertex_input = AbiGplGetOrCreateVertexInput,
    .gpl_get_or_create_pre_raster = AbiGplGetOrCreatePreRaster,
    .gpl_get_or_create_fragment_shader = AbiGplGetOrCreateFragmentShader,
    .gpl_get_or_create_fragment_output = AbiGplGetOrCreateFragmentOutput,
    .gpl_link_pipeline = AbiGplLinkPipeline,
    .gpl_find_optimized = AbiGplFindOptimized,
    .gpl_store_optimized = AbiGplStoreOptimized,
    .gpl_enqueue_lto_task = AbiGplEnqueueLtoTask,
    .gpl_retire_pipeline = AbiGplRetirePipeline,
    .gpl_drain_retired = AbiGplDrainRetired,
    .gpl_get_stats = AbiGplGetStats,

    .gpl_pipeline_cache_create = AbiGplPipelineCacheCreate,
    .gpl_pipeline_cache_destroy = AbiGplPipelineCacheDestroy,
    .gpl_pipeline_cache_global = AbiGplPipelineCacheGlobal,
    .gpl_pipeline_cache_load = AbiGplPipelineCacheLoad,
    .gpl_pipeline_cache_save = AbiGplPipelineCacheSave,
    .gpl_pipeline_cache_save_if_dirty = AbiGplPipelineCacheSaveIfDirty,
    .gpl_pipeline_cache_record = AbiGplPipelineCacheRecord,
    .gpl_pipeline_cache_for_each = AbiGplPipelineCacheForEach,
    .gpl_pipeline_cache_count = AbiGplPipelineCacheCount,
    .gpl_pipeline_cache_is_dirty = AbiGplPipelineCacheIsDirty,
    .gpl_pipeline_cache_clear = AbiGplPipelineCacheClear,

    .gpl_spirv_cache_record_runtime = AbiGplSpirvCacheRecordRuntime,
    .gpl_spirv_cache_runtime_dirty = AbiGplSpirvCacheRuntimeDirty,
    .gpl_spirv_cache_runtime_count = AbiGplSpirvCacheRuntimeCount,
    .gpl_spirv_cache_save_runtime_if_dirty = AbiGplSpirvCacheSaveRuntimeIfDirty,
    .gpl_spirv_cache_is_header_valid = AbiGplSpirvCacheIsHeaderValid,
    .gpl_spirv_cache_load = AbiGplSpirvCacheLoad,
    .gpl_spirv_cache_save = AbiGplSpirvCacheSave,

    .blob_store_create = AbiBlobStoreCreate,
    .blob_store_destroy = AbiBlobStoreDestroy,
    .blob_store_open = AbiBlobStoreOpen,
    .blob_store_close = AbiBlobStoreClose,
    .blob_store_clear = AbiBlobStoreClear,
    .blob_store_save = AbiBlobStoreSave,
    .blob_store_load = AbiBlobStoreLoad,
    .blob_store_for_each = AbiBlobStoreForEach,

    .scheduler_core_create = AbiSchedulerCoreCreate,
    .scheduler_core_destroy = AbiSchedulerCoreDestroy,
    .scheduler_core_set_renders_frames = AbiSchedulerCoreSetRendersFrames,
    .scheduler_core_queue_submit = AbiSchedulerCoreQueueSubmit,
    .scheduler_core_cmd_begin_rendering = AbiSchedulerCoreCmdBeginRendering,
    .scheduler_core_cmd_end_rendering = AbiSchedulerCoreCmdEndRendering,
    .scheduler_core_note_host_copy_source = AbiSchedulerCoreNoteHostCopySource,
    .scheduler_core_has_host_copy_overlap = AbiSchedulerCoreHasHostCopyOverlap,
    .scheduler_core_current_host_copy_seq = AbiSchedulerCoreCurrentHostCopySeq,
    .scheduler_core_mark_host_copies_done = AbiSchedulerCoreMarkHostCopiesDone,
    .scheduler_core_defer_operation = AbiSchedulerCoreDeferOperation,
    .scheduler_core_pop_pending_operations = AbiSchedulerCorePopPendingOperations,
    .scheduler_core_pending_operation_count = AbiSchedulerCorePendingOperationCount,
    .scheduler_core_defer_priority_operation = AbiSchedulerCoreDeferPriorityOperation,
    .scheduler_core_defer_to_submission = AbiSchedulerCoreDeferToSubmission,
    .scheduler_core_run_submission_deferred = AbiSchedulerCoreRunSubmissionDeferred,
    .scheduler_core_note_submitted = AbiSchedulerCoreNoteSubmitted,
    .scheduler_core_submitted_tick = AbiSchedulerCoreSubmittedTick,
    .scheduler_core_has_urgent_waiters = AbiSchedulerCoreHasUrgentWaiters,
    .scheduler_core_wait_submitted = AbiSchedulerCoreWaitSubmitted,
};

BINE_API_EXPORT const BineGpuRenderApi* bine_gpu_render_get_api(void) {
    return &g_gpu_render_api;
}

} // extern "C"
