// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "render/direct_submit_batch.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace BineCore::Render {

namespace {

std::atomic<std::uint32_t> g_direct_modes{0u};

void AdvanceMonotonicMax(std::atomic<u64>& target, u64 candidate) noexcept {
    (void)AdvanceSubmittedWatermark(target, candidate, std::memory_order_release);
}

struct SubmitLatencyRingState {
    static constexpr u32 kMetrics = SubmitLatencyTrace::kMetricCount;
    static constexpr u32 kCap = SubmitLatencyTrace::kRingSampleCapacity;
    static constexpr u32 kMask = kCap - 1u;

    alignas(64) std::array<std::atomic<u32>, kMetrics> write_pos{};
    alignas(64) std::array<std::atomic<u32>, kMetrics> read_pos{};
    std::array<std::array<std::atomic<u32>, kCap>, kMetrics> samples{};

    alignas(64) std::atomic<u64> last_submit_return_ns{0};
    alignas(64) std::atomic<u64> window_start_ns{0};
    std::atomic<u32> window_flips{0};
};

SubmitLatencyRingState g_latency_trace{};

} // namespace

void SetDirectSubmitModes(std::uint32_t mode_flags) noexcept {
    g_direct_modes.store(mode_flags, std::memory_order_release);
}

std::uint32_t GetDirectSubmitModes() noexcept {
    return g_direct_modes.load(std::memory_order_acquire);
}

namespace SubmitLatencyTrace {

u64 NowNs() noexcept {
    return static_cast<u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

void RecordUs(u32 metric, u32 duration_us) noexcept {
    if (metric >= kMetricCount) [[unlikely]] {
        return;
    }
    const u32 pos = g_latency_trace.write_pos[metric].fetch_add(1u, std::memory_order_relaxed);
    g_latency_trace.samples[metric][pos & SubmitLatencyRingState::kMask].store(
        duration_us, std::memory_order_relaxed);
}

void RecordNs(u32 metric, u64 duration_ns) noexcept {
    const u64 us64 = duration_ns / 1000ull;
    const u32 clamped = static_cast<u32>(std::min<u64>(us64, 0xFFFF'FFFFull));
    RecordUs(metric, clamped);
}

void NoteSubmitReturnedNs(u64 submit_return_ns) noexcept {
    if (submit_return_ns != 0ull) {
        g_latency_trace.last_submit_return_ns.store(submit_return_ns, std::memory_order_release);
    }
}

void NoteNextEnqueueOrSubmitNs(u64 ts_ns) noexcept {
    if (ts_ns == 0ull) {
        return;
    }
    const u64 prev_ret =
        g_latency_trace.last_submit_return_ns.exchange(0ull, std::memory_order_acq_rel);
    if (prev_ret != 0ull && ts_ns >= prev_ret) {
        RecordNs(BINE_GPU_LATENCY_INTER_SUBMIT_GAP, ts_ns - prev_ret);
    }
}

void TakeWindowSnapshotAndReset(BineGpuLatencySnapshot& out_snap) noexcept {
    bine_gpu_latency_snapshot_init(&out_snap);
    std::array<u32, kRingSampleCapacity> scratch{};

    for (u32 m = 0u; m < kMetricCount; ++m) {
        const u32 end = g_latency_trace.write_pos[m].load(std::memory_order_acquire);
        u32 begin = g_latency_trace.read_pos[m].exchange(end, std::memory_order_acq_rel);
        u32 raw_count = end - begin;
        if (raw_count == 0u) {
            continue;
        }
        if (raw_count > kRingSampleCapacity) {
            begin = end - kRingSampleCapacity;
            raw_count = kRingSampleCapacity;
        }
        for (u32 i = 0u; i < raw_count; ++i) {
            scratch[i] = g_latency_trace.samples[m][(begin + i) & SubmitLatencyRingState::kMask]
                             .load(std::memory_order_relaxed);
        }
        std::sort(scratch.begin(), scratch.begin() + raw_count);
        BineGpuLatencyPercentiles& out = out_snap.metrics[m];
        out.sample_count = raw_count;
        out.p50_us = scratch[((raw_count - 1u) * 50u) / 100u];
        out.p95_us = scratch[((raw_count - 1u) * 95u) / 100u];
        out.p99_us = scratch[((raw_count - 1u) * 99u) / 100u];
        out.max_us = scratch[raw_count - 1u];
    }
}

bool HasAnySamples(const BineGpuLatencySnapshot& snap) noexcept {
    for (u32 m = 0u; m < kMetricCount; ++m) {
        if (snap.metrics[m].sample_count != 0u) {
            return true;
        }
    }
    return false;
}

std::size_t FormatSummaryLine(const BineGpuLatencySnapshot& snap, char* out_buf,
                              std::size_t out_cap) noexcept {
    if (out_buf == nullptr || out_cap == 0u) {
        return 0u;
    }
    const BineGpuLatencyPercentiles& rq = snap.metrics[BINE_GPU_LATENCY_RING_QUEUE];
    const BineGpuLatencyPercentiles& wc = snap.metrics[BINE_GPU_LATENCY_WAIT_COPY];
    const BineGpuLatencyPercentiles& sl = snap.metrics[BINE_GPU_LATENCY_SUBMIT_LOCK];
    const BineGpuLatencyPercentiles& vs = snap.metrics[BINE_GPU_LATENCY_VK_SUBMIT];
    const BineGpuLatencyPercentiles& sn = snap.metrics[BINE_GPU_LATENCY_SUBMIT_TO_NOTIFY];
    const BineGpuLatencyPercentiles& ig = snap.metrics[BINE_GPU_LATENCY_INTER_SUBMIT_GAP];
    const BineGpuLatencyPercentiles& wa = snap.metrics[BINE_GPU_LATENCY_WSI_ACQUIRE];
    const BineGpuLatencyPercentiles& ws = snap.metrics[BINE_GPU_LATENCY_WAIT_SUBMITTED];
    const BineGpuLatencyPercentiles& wf = snap.metrics[BINE_GPU_LATENCY_WAIT_FRAME_POOL];
    const BineGpuLatencyPercentiles& wp = snap.metrics[BINE_GPU_LATENCY_WSI_PRESENT];

    const int written = std::snprintf(
        out_buf, out_cap,
        "Submit latency (us p50/p95/max): ring_q %u/%u/%u (p99 %u), wait_copy %u/%u/%u, "
        "submit_lock %u/%u/%u, vk_submit %u/%u/%u (p99 %u), submit_to_notify %u/%u/%u, "
        "inter_submit_gap %u/%u/%u; WSI acquire %u/%u/%u, wait_submitted %u/%u/%u, "
        "wait_frame_pool %u/%u/%u, present %u/%u/%u (submits %u, presents %u)\n",
        rq.p50_us, rq.p95_us, rq.max_us, rq.p99_us,
        wc.p50_us, wc.p95_us, wc.max_us,
        sl.p50_us, sl.p95_us, sl.max_us,
        vs.p50_us, vs.p95_us, vs.max_us, vs.p99_us,
        sn.p50_us, sn.p95_us, sn.max_us,
        ig.p50_us, ig.p95_us, ig.max_us,
        wa.p50_us, wa.p95_us, wa.max_us,
        ws.p50_us, ws.p95_us, ws.max_us,
        wf.p50_us, wf.p95_us, wf.max_us,
        wp.p50_us, wp.p95_us, wp.max_us,
        vs.sample_count, wp.sample_count);
    if (written <= 0) {
        out_buf[0] = '\0';
        return 0u;
    }
    return std::min<std::size_t>(static_cast<std::size_t>(written), out_cap - 1u);
}

void OnFlipMaybePrint(u64 now_ns, bool trace_enabled) noexcept {
    if (!trace_enabled) {
        return;
    }
    u64 expected_start = 0ull;
    if (g_latency_trace.window_start_ns.compare_exchange_strong(
            expected_start, now_ns, std::memory_order_acq_rel, std::memory_order_acquire)) {
        g_latency_trace.window_flips.store(1u, std::memory_order_relaxed);
        return;
    }
    (void)g_latency_trace.window_flips.fetch_add(1u, std::memory_order_relaxed);
    constexpr u64 kReportWindowNs = 5'000'000'000ull;
    if (now_ns < expected_start || (now_ns - expected_start) < kReportWindowNs) {
        return;
    }
    if (!g_latency_trace.window_start_ns.compare_exchange_strong(
            expected_start, now_ns, std::memory_order_acq_rel, std::memory_order_relaxed)) {
        return;
    }
    g_latency_trace.window_flips.store(0u, std::memory_order_relaxed);
    BineGpuLatencySnapshot snap{};
    TakeWindowSnapshotAndReset(snap);
    if (!HasAnySamples(snap)) {
        return;
    }
    char line[512];
    if (FormatSummaryLine(snap, line, sizeof(line)) != 0u) {
        std::fputs(line, stdout);
        std::fflush(stdout);
    }
}

void Reset() noexcept {
    for (u32 m = 0u; m < kMetricCount; ++m) {
        g_latency_trace.write_pos[m].store(0u, std::memory_order_relaxed);
        g_latency_trace.read_pos[m].store(0u, std::memory_order_relaxed);
    }
    g_latency_trace.last_submit_return_ns.store(0ull, std::memory_order_relaxed);
    g_latency_trace.window_start_ns.store(0ull, std::memory_order_relaxed);
    g_latency_trace.window_flips.store(0u, std::memory_order_relaxed);
}

} // namespace SubmitLatencyTrace

DirectSubmitPool::DirectSubmitPool() noexcept {
    bine_gpu_direct_submit_hooks_init(&hooks_);
    for (u32 i = 0; i < kBatchPoolSize; ++i) {
        slots_[i] = SlotState{};
        if (!free_ring_.TryPush(i)) {
            std::abort();
        }
    }
}

DirectSubmitPool::~DirectSubmitPool() {
    Shutdown();
}

u32 DirectSubmitPool::EffectiveModes() const noexcept {
    if (hooks_.query_modes_fn != nullptr) {
        try {
            return hooks_.query_modes_fn(hooks_.user_data);
        } catch (...) {
            return GetDirectSubmitModes();
        }
    }
    return GetDirectSubmitModes();
}

bool DirectSubmitPool::Start(const BineGpuDirectSubmitHooks& hooks) {
    bool expected = false;
    if (!started_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        return false;
    }
    hooks_ = hooks;
    hooks_.struct_size = static_cast<uint32_t>(sizeof(hooks_));
    hooks_.abi_version = BINE_GPU_RENDER_ABI_VERSION;
    stop_requested_.store(false, std::memory_order_release);
    wake_state_.store(0u, std::memory_order_release);
    retire_state_.store(0u, std::memory_order_release);
    submit_thread_ = std::thread(&DirectSubmitPool::WorkerLoop, this);
    return true;
}

bool DirectSubmitPool::AcquireFreeBatch(u32& out_batch_index) {
    u32 idx = 0u;
    if (!free_ring_.TryPop(idx, std::memory_order_acquire)) [[unlikely]] {
        std::unique_lock lk{wake_mutex_};
        producer_waiting_free_.fetch_add(1u, std::memory_order_acq_rel);
        for (;;) {
            (void)retire_state_.fetch_or(kRetireHasWaiters, std::memory_order_acq_rel);
            if (free_ring_.TryPop(idx, std::memory_order_acquire)) {
                break;
            }
            const u32 prev_wake = wake_state_.fetch_or(kWakeWorkPending, std::memory_order_acq_rel);
            if ((prev_wake & kWakeConsumerSleeping) != 0u) {
                consumer_wakeups_.fetch_add(1u, std::memory_order_relaxed);
                submit_cv_.notify_one();
            }
            free_cv_.wait(lk);
        }
        const u32 rem_free = producer_waiting_free_.fetch_sub(1u, std::memory_order_acq_rel) - 1u;
        if (rem_free == 0u && drain_waiters_.load(std::memory_order_acquire) == 0u) {
            retire_state_.fetch_and(~kRetireHasWaiters, std::memory_order_acq_rel);
        }
    }

    SlotState& slot = slots_[idx];
    if ((slot.flags & BINE_GPU_DIRECT_BATCH_NEEDS_POOL_RESET) != 0u) {
        if (hooks_.reset_pool_fn != nullptr) {
            hooks_.reset_pool_fn(hooks_.user_data, idx);
        }
        slot = SlotState{};
    }
    out_batch_index = idx;
    return true;
}

bool DirectSubmitPool::EnqueueSubmit(const BineGpuDirectBatchMeta& meta) {
    const u32 idx = meta.pool_index;
    if (idx >= kBatchPoolSize) {
        return false;
    }
    SlotState& slot = slots_[idx];
    slot.timeline_tick = meta.timeline_tick;
    slot.batch_seq = meta.batch_seq;
    slot.flags = (meta.flags | BINE_GPU_DIRECT_BATCH_NEEDS_POOL_RESET) &
                 ~static_cast<u32>(BINE_GPU_DIRECT_BATCH_SUBMIT_ABORTED);

    const bool trace_lat = (EffectiveModes() & BINE_GPU_DIRECT_MODE_LATENCY_TRACE) != 0u;
    if (trace_lat) [[unlikely]] {
        const u64 ts_ns =
            meta.enqueue_ts_ns != 0ull ? meta.enqueue_ts_ns : SubmitLatencyTrace::NowNs();
        slot.enqueue_ts_ns = ts_ns;
        SubmitLatencyTrace::NoteNextEnqueueOrSubmitNs(ts_ns);
    } else {
        slot.enqueue_ts_ns = meta.enqueue_ts_ns;
    }

    pending_batches_.fetch_add(1u, std::memory_order_acq_rel);
    if (!submit_ring_.TryPush(idx, std::memory_order_release)) [[unlikely]] {
        std::abort();
    }
    const u32 prev_wake = wake_state_.fetch_or(kWakeWorkPending, std::memory_order_acq_rel);
    if ((prev_wake & kWakeConsumerSleeping) != 0u) {
        std::scoped_lock lk{wake_mutex_};
        consumer_wakeups_.fetch_add(1u, std::memory_order_relaxed);
        submit_cv_.notify_one();
    }
    return true;
}

void DirectSubmitPool::WakeConsumer() noexcept {
    const u32 prev_wake = wake_state_.fetch_or(kWakeWorkPending, std::memory_order_acq_rel);
    if ((prev_wake & kWakeConsumerSleeping) != 0u) {
        std::scoped_lock lk{wake_mutex_};
        consumer_wakeups_.fetch_add(1u, std::memory_order_relaxed);
        submit_cv_.notify_one();
    }
}

void DirectSubmitPool::Drain() {
    if (!started_.load(std::memory_order_acquire)) {
        return;
    }
    if (pending_batches_.load(std::memory_order_acquire) == 0u) {
        return;
    }
    std::unique_lock lk{wake_mutex_};
    drain_waiters_.fetch_add(1u, std::memory_order_acq_rel);
    for (;;) {
        (void)retire_state_.fetch_or(kRetireHasWaiters, std::memory_order_acq_rel);
        if (pending_batches_.load(std::memory_order_acquire) == 0u) {
            break;
        }
        const u32 prev_wake = wake_state_.fetch_or(kWakeWorkPending, std::memory_order_acq_rel);
        if ((prev_wake & kWakeConsumerSleeping) != 0u) {
            consumer_wakeups_.fetch_add(1u, std::memory_order_relaxed);
            submit_cv_.notify_one();
        }
        free_cv_.wait(lk);
    }
    const u32 rem_drain = drain_waiters_.fetch_sub(1u, std::memory_order_acq_rel) - 1u;
    if (rem_drain == 0u && producer_waiting_free_.load(std::memory_order_acquire) == 0u) {
        retire_state_.fetch_and(~kRetireHasWaiters, std::memory_order_acq_rel);
    }
}

void DirectSubmitPool::Shutdown() {
    if (!started_.load(std::memory_order_acquire)) {
        return;
    }
    Drain();
    {
        std::scoped_lock lk{wake_mutex_};
        (void)stop_requested_.exchange(true, std::memory_order_acq_rel);
        (void)wake_state_.fetch_or(kWakeWorkPending, std::memory_order_acq_rel);
        submit_cv_.notify_all();
    }
    if (submit_thread_.joinable()) {
        submit_thread_.join();
    }
    started_.store(false, std::memory_order_release);
}

void DirectSubmitPool::FillStats(BineGpuDirectSubmitStats& out_stats) const noexcept {
    bine_gpu_direct_submit_stats_init(&out_stats);
    out_stats.queued_submits = submit_ring_.Size();
    out_stats.free_batches = free_ring_.Size();
    out_stats.pending_batches = pending_batches_.load(std::memory_order_acquire);
    out_stats.submitted_batches = submitted_batches_.load(std::memory_order_relaxed);
    out_stats.submitted_multi_calls = submitted_multi_calls_.load(std::memory_order_relaxed);
    out_stats.retired_batches = retired_batches_.load(std::memory_order_relaxed);
    out_stats.last_retired_tick = last_retired_tick_.load(std::memory_order_acquire);
    out_stats.consumer_wakeups = consumer_wakeups_.load(std::memory_order_relaxed);
    out_stats.consumer_poll_wakeups = consumer_poll_wakeups_.load(std::memory_order_relaxed);
    out_stats.harvest_calls = harvest_calls_.load(std::memory_order_relaxed);
}

void DirectSubmitPool::RetireFrontBatchNoNotify(u32 batch_index) {
    ++in_flight_head_;
    --in_flight_count_;

    SlotState& slot = slots_[batch_index];
    if (hooks_.retire_batch_fn != nullptr) {
        try {
            hooks_.retire_batch_fn(hooks_.user_data, batch_index);
        } catch (...) {
        }
    }

    if ((slot.flags & BINE_GPU_DIRECT_BATCH_SUBMIT_ABORTED) == 0u) {
        AdvanceMonotonicMax(last_retired_tick_, slot.timeline_tick);
    }
    retired_batches_.fetch_add(1u, std::memory_order_relaxed);

    if (!free_ring_.TryPush(batch_index, std::memory_order_release)) [[unlikely]] {
        std::abort();
    }
    pending_batches_.fetch_sub(1u, std::memory_order_acq_rel);
}

void DirectSubmitPool::NotifyFreeWaitersIfNeeded() {
    const u32 prev = retire_state_.fetch_or(kRetireBatchFreed, std::memory_order_acq_rel);
    if ((prev & kRetireHasWaiters) != 0u ||
        producer_waiting_free_.load(std::memory_order_acquire) != 0u ||
        drain_waiters_.load(std::memory_order_acquire) != 0u) {
        std::scoped_lock lk{wake_mutex_};
        free_cv_.notify_all();
    }
}

u32 DirectSubmitPool::HarvestCompletedNonBlocking() {
    if (in_flight_count_ == 0u) {
        return 0u;
    }
    harvest_calls_.fetch_add(1u, std::memory_order_relaxed);
    u64 completed = 0ull;
    if (hooks_.query_completed_tick_fn != nullptr) {
        try {
            completed = hooks_.query_completed_tick_fn(hooks_.user_data);
        } catch (...) {
            completed = 0ull;
        }
    }
    u32 retired = 0u;
    while (in_flight_count_ != 0u) {
        const u32 front_idx = in_flight_[in_flight_head_ & (kBatchPoolSize - 1u)];
        const SlotState& front = slots_[front_idx];
        const bool aborted = (front.flags & BINE_GPU_DIRECT_BATCH_SUBMIT_ABORTED) != 0u;
        if (!aborted && front.timeline_tick > completed) {
            break;
        }
        RetireFrontBatchNoNotify(front_idx);
        ++retired;
    }
    if (retired != 0u) {
        NotifyFreeWaitersIfNeeded();
    }
    return retired;
}

void DirectSubmitPool::WaitAndRetireOldest() {
    if (HarvestCompletedNonBlocking() != 0u && in_flight_count_ < kBatchPoolSize &&
        producer_waiting_free_.load(std::memory_order_acquire) == 0u &&
        drain_waiters_.load(std::memory_order_acquire) == 0u &&
        !stop_requested_.load(std::memory_order_acquire)) {
        return;
    }
    if (in_flight_count_ == 0u) {
        return;
    }
    const u32 oldest_idx = in_flight_[in_flight_head_ & (kBatchPoolSize - 1u)];
    const SlotState& oldest = slots_[oldest_idx];
    const bool oldest_aborted = (oldest.flags & BINE_GPU_DIRECT_BATCH_SUBMIT_ABORTED) != 0u;
    const u64 target_tick = oldest_aborted ? 0ull : oldest.timeline_tick;
    if (hooks_.wait_for_tick_fn != nullptr && target_tick != 0ull) {
        try {
            hooks_.wait_for_tick_fn(hooks_.user_data, target_tick);
        } catch (...) {
        }
    }
    u64 queried = 0ull;
    if (hooks_.query_completed_tick_fn != nullptr) {
        try {
            queried = hooks_.query_completed_tick_fn(hooks_.user_data);
        } catch (...) {
            queried = 0ull;
        }
    }
    const u64 completed = std::max(target_tick, queried);
    u32 retired = 0u;
    while (in_flight_count_ != 0u) {
        const u32 front_idx = in_flight_[in_flight_head_ & (kBatchPoolSize - 1u)];
        const SlotState& front = slots_[front_idx];
        const bool aborted = (front.flags & BINE_GPU_DIRECT_BATCH_SUBMIT_ABORTED) != 0u;
        if (!aborted && front.timeline_tick > completed) {
            break;
        }
        RetireFrontBatchNoNotify(front_idx);
        ++retired;
    }
    if (retired != 0u) {
        NotifyFreeWaitersIfNeeded();
    }
}

void DirectSubmitPool::WorkerLoop() {
    if (hooks_.on_worker_start_fn != nullptr) {
        try {
            hooks_.on_worker_start_fn(hooks_.user_data);
        } catch (...) {
        }
    }

    while (true) {
        wake_state_.fetch_and(~kWakeWorkPending, std::memory_order_acq_rel);

        const u32 modes = EffectiveModes();
        const bool coalesce_multi =
            (hooks_.submit_batches_fn != nullptr) &&
            (((modes & BINE_GPU_DIRECT_MODE_COALESCE_MULTI) != 0u) ||
             (hooks_.submit_batch_fn == nullptr));
        const bool latency_bound = (modes & BINE_GPU_DIRECT_MODE_LATENCY_BOUND) != 0u;
        const bool trace_latency = (modes & BINE_GPU_DIRECT_MODE_LATENCY_TRACE) != 0u;

        bool did_work = false;
        if (coalesce_multi) {
            if (in_flight_count_ >= kBatchPoolSize &&
                !submit_ring_.Empty(std::memory_order_acquire)) {
                (void)HarvestCompletedNonBlocking();
            }

            u32 max_burst = kBatchPoolSize;
            if (latency_bound) {
                bool ext_urgent = false;
                if (hooks_.has_urgent_waiter_fn != nullptr) {
                    try {
                        ext_urgent = hooks_.has_urgent_waiter_fn(hooks_.user_data) != 0;
                    } catch (...) {
                        ext_urgent = false;
                    }
                }
                const bool urgent_waiter =
                    drain_waiters_.load(std::memory_order_acquire) != 0u ||
                    producer_waiting_free_.load(std::memory_order_acquire) != 0u || ext_urgent;
                if (in_flight_count_ <= 1u || urgent_waiter) {
                    max_burst = kLatencyBoundLowBurst;
                }
            }

            std::array<u32, kBatchPoolSize> burst_indices{};
            std::array<u64, kBatchPoolSize> burst_ts{};
            u32 burst_count = 0u;
            bool harvested_for_room = false;
            while (burst_count < max_burst) {
                if (in_flight_count_ + burst_count >= kBatchPoolSize) {
                    if (!harvested_for_room && in_flight_count_ != 0u &&
                        !submit_ring_.Empty(std::memory_order_acquire)) {
                        harvested_for_room = true;
                        (void)HarvestCompletedNonBlocking();
                    }
                    if (in_flight_count_ + burst_count >= kBatchPoolSize) {
                        break;
                    }
                }
                u32 idx = 0u;
                if (!submit_ring_.TryPop(idx, std::memory_order_acquire)) {
                    break;
                }
                const SlotState& slot = slots_[idx];
                if (trace_latency && slot.enqueue_ts_ns != 0ull) [[unlikely]] {
                    const u64 pop_ns = SubmitLatencyTrace::NowNs();
                    if (pop_ns >= slot.enqueue_ts_ns) {
                        SubmitLatencyTrace::RecordNs(BINE_GPU_LATENCY_RING_QUEUE,
                                                     pop_ns - slot.enqueue_ts_ns);
                    }
                }
                burst_indices[burst_count] = idx;
                burst_ts[burst_count] = slot.enqueue_ts_ns;
                ++burst_count;
                if (latency_bound &&
                    (slot.flags & (BINE_GPU_DIRECT_BATCH_IS_FRAME_END |
                                   BINE_GPU_DIRECT_BATCH_URGENT_FLUSH)) != 0u) {
                    break;
                }
            }
            if (burst_count != 0u) {
                did_work = true;
                u32 aborted_mask = 0u;
                try {
                    hooks_.submit_batches_fn(hooks_.user_data, burst_indices.data(),
                                             burst_ts.data(), burst_count, &aborted_mask);
                } catch (...) {
                    aborted_mask = (burst_count >= 32u) ? 0xFFFF'FFFFu : ((1u << burst_count) - 1u);
                }
                submitted_multi_calls_.fetch_add(1u, std::memory_order_relaxed);
                u32 actually_submitted = 0u;
                for (u32 i = 0u; i < burst_count; ++i) {
                    const u32 idx = burst_indices[i];
                    if ((aborted_mask & (1u << i)) != 0u) {
                        slots_[idx].flags |= BINE_GPU_DIRECT_BATCH_SUBMIT_ABORTED;
                    } else {
                        ++actually_submitted;
                    }
                    in_flight_[in_flight_tail_ & (kBatchPoolSize - 1u)] = idx;
                    ++in_flight_tail_;
                    ++in_flight_count_;
                }
                if (actually_submitted != 0u) {
                    submitted_batches_.fetch_add(actually_submitted, std::memory_order_relaxed);
                }
                (void)HarvestCompletedNonBlocking();
            }
        } else {
            while (in_flight_count_ < kBatchPoolSize) {
                u32 idx = 0u;
                if (!submit_ring_.TryPop(idx, std::memory_order_acquire)) {
                    break;
                }
                SlotState& slot = slots_[idx];
                if (trace_latency && slot.enqueue_ts_ns != 0ull) [[unlikely]] {
                    const u64 pop_ns = SubmitLatencyTrace::NowNs();
                    if (pop_ns >= slot.enqueue_ts_ns) {
                        SubmitLatencyTrace::RecordNs(BINE_GPU_LATENCY_RING_QUEUE,
                                                     pop_ns - slot.enqueue_ts_ns);
                    }
                }
                did_work = true;
                u32 aborted = 0u;
                try {
                    if (hooks_.submit_batch_fn != nullptr) {
                        hooks_.submit_batch_fn(hooks_.user_data, idx, slot.enqueue_ts_ns, &aborted);
                    } else if (hooks_.submit_batches_fn != nullptr) {
                        u32 mask = 0u;
                        hooks_.submit_batches_fn(hooks_.user_data, &idx, &slot.enqueue_ts_ns, 1u,
                                                 &mask);
                        aborted = mask & 1u;
                    }
                } catch (...) {
                    aborted = 1u;
                }
                if (aborted != 0u) {
                    slot.flags |= BINE_GPU_DIRECT_BATCH_SUBMIT_ABORTED;
                } else {
                    submitted_batches_.fetch_add(1u, std::memory_order_relaxed);
                }
                in_flight_[in_flight_tail_ & (kBatchPoolSize - 1u)] = idx;
                ++in_flight_tail_;
                ++in_flight_count_;
                (void)HarvestCompletedNonBlocking();
            }
        }

        if (!did_work && in_flight_count_ != 0u) {
            did_work = (HarvestCompletedNonBlocking() != 0u);
        }

        const bool must_retire_now =
            in_flight_count_ != 0u &&
            (in_flight_count_ >= kBatchPoolSize ||
             producer_waiting_free_.load(std::memory_order_acquire) != 0u ||
             drain_waiters_.load(std::memory_order_acquire) != 0u ||
             stop_requested_.load(std::memory_order_acquire));
        if (must_retire_now) {
            WaitAndRetireOldest();
            continue;
        }

        if (!submit_ring_.Empty(std::memory_order_acquire)) {
            continue;
        }

        if (stop_requested_.load(std::memory_order_acquire) && in_flight_count_ == 0u &&
            submit_ring_.Empty(std::memory_order_acquire)) {
            return;
        }

        std::unique_lock lk{wake_mutex_};
        const u32 prev_wake =
            wake_state_.fetch_or(kWakeConsumerSleeping, std::memory_order_acq_rel);

        const bool need_immediate_wake =
            (prev_wake & kWakeWorkPending) != 0u ||
            !submit_ring_.Empty(std::memory_order_acquire) ||
            (in_flight_count_ != 0u &&
             (producer_waiting_free_.load(std::memory_order_acquire) != 0u ||
              drain_waiters_.load(std::memory_order_acquire) != 0u)) ||
            (stop_requested_.load(std::memory_order_acquire) && in_flight_count_ == 0u);

        if (!need_immediate_wake) {
            if (!coalesce_multi && in_flight_count_ != 0u) {
                if (submit_cv_.wait_for(lk, std::chrono::microseconds(500)) ==
                    std::cv_status::timeout) {
                    consumer_poll_wakeups_.fetch_add(1u, std::memory_order_relaxed);
                }
            } else if (in_flight_count_ < kHarvestWatermark) {
                submit_cv_.wait(lk);
            } else {
                if (submit_cv_.wait_for(lk, std::chrono::milliseconds(2)) ==
                    std::cv_status::timeout) {
                    consumer_poll_wakeups_.fetch_add(1u, std::memory_order_relaxed);
                }
            }
        }
        wake_state_.fetch_and(~kWakeConsumerSleeping, std::memory_order_acq_rel);
    }
}

} // namespace BineCore::Render
