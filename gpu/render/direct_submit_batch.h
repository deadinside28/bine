// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine render: lock-free zero-allocation SubmitLatencyTrace percentile ring and 16-slot SPSC
// DirectSubmitPool (`bb:VkSubmit` worker + adaptive burst coalescing).
#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>

#include "bine/gpu_render_abi.h"
#include "common/types.h"

namespace BineCore::Render {

void SetDirectSubmitModes(std::uint32_t mode_flags) noexcept;
[[nodiscard]] std::uint32_t GetDirectSubmitModes() noexcept;

[[nodiscard]] inline bool AdvanceSubmittedWatermark(
    std::atomic<u64>& target, u64 candidate,
    std::memory_order success_order = std::memory_order_release) noexcept {
    u64 noted = target.load(std::memory_order_relaxed);
    while (noted < candidate) {
        if (target.compare_exchange_weak(noted, candidate, success_order,
                                         std::memory_order_relaxed)) {
            return true;
        }
    }
    return false;
}

namespace SubmitLatencyTrace {

inline constexpr u32 kMetricCount = BINE_GPU_LATENCY_METRIC_COUNT;
inline constexpr u32 kRingSampleCapacity = 2048u;
static_assert((kRingSampleCapacity & (kRingSampleCapacity - 1u)) == 0u,
              "Latency trace sample ring capacity must be a power of two");

[[nodiscard]] u64 NowNs() noexcept;
void RecordUs(u32 metric, u32 duration_us) noexcept;
void RecordNs(u32 metric, u64 duration_ns) noexcept;
void NoteSubmitReturnedNs(u64 submit_return_ns) noexcept;
void NoteNextEnqueueOrSubmitNs(u64 ts_ns) noexcept;
void TakeWindowSnapshotAndReset(BineGpuLatencySnapshot& out_snap) noexcept;
[[nodiscard]] bool HasAnySamples(const BineGpuLatencySnapshot& snap) noexcept;
std::size_t FormatSummaryLine(const BineGpuLatencySnapshot& snap, char* out_buf,
                              std::size_t out_cap) noexcept;
void OnFlipMaybePrint(u64 now_ns, bool trace_enabled) noexcept;
void Reset() noexcept;

} // namespace SubmitLatencyTrace

class DirectSubmitIndexRing {
public:
    static constexpr u32 kCapacity = BINE_GPU_DIRECT_SUBMIT_RING_SIZE;
    static constexpr u32 kMask = kCapacity - 1u;
    static_assert((kCapacity & (kCapacity - 1u)) == 0u, "Ring capacity must be a power of two");

    constexpr DirectSubmitIndexRing() noexcept = default;
    DirectSubmitIndexRing(const DirectSubmitIndexRing&) = delete;
    DirectSubmitIndexRing& operator=(const DirectSubmitIndexRing&) = delete;

    [[nodiscard]] bool TryPush(u32 index,
                               std::memory_order publish_order = std::memory_order_release) noexcept {
        const u32 tail = tail_.load(std::memory_order_relaxed);
        const u32 head = head_.load(std::memory_order_acquire);
        if (tail - head >= kCapacity) {
            return false;
        }
        slots_[tail & kMask] = index;
        tail_.store(tail + 1u, publish_order);
        return true;
    }

    [[nodiscard]] bool TryPop(u32& out_index,
                              std::memory_order check_order = std::memory_order_acquire) noexcept {
        const u32 head = head_.load(std::memory_order_relaxed);
        const u32 tail = tail_.load(check_order);
        if (head == tail) {
            return false;
        }
        out_index = slots_[head & kMask];
        head_.store(head + 1u, std::memory_order_release);
        return true;
    }

    [[nodiscard]] bool Empty(std::memory_order order = std::memory_order_acquire) const noexcept {
        return head_.load(order) == tail_.load(order);
    }

    [[nodiscard]] u32 Size() const noexcept {
        const u32 tail = tail_.load(std::memory_order_acquire);
        const u32 head = head_.load(std::memory_order_acquire);
        return tail - head;
    }

private:
    alignas(64) std::atomic<u32> head_{0};
    alignas(64) std::atomic<u32> tail_{0};
    alignas(64) std::array<u32, kCapacity> slots_{};
};

class DirectSubmitPool {
public:
    static constexpr u32 kBatchPoolSize = BINE_GPU_DIRECT_BATCH_POOL_SIZE;
    static constexpr u32 kHarvestWatermark = kBatchPoolSize / 2u;
    static constexpr u32 kLatencyBoundLowBurst = BINE_GPU_LATENCY_BOUND_LOW_BURST;

    DirectSubmitPool() noexcept;
    ~DirectSubmitPool();

    DirectSubmitPool(const DirectSubmitPool&) = delete;
    DirectSubmitPool& operator=(const DirectSubmitPool&) = delete;

    bool Start(const BineGpuDirectSubmitHooks& hooks);
    bool AcquireFreeBatch(u32& out_batch_index);
    bool EnqueueSubmit(const BineGpuDirectBatchMeta& meta);
    void WakeConsumer() noexcept;
    void Drain();
    void Shutdown();
    void FillStats(BineGpuDirectSubmitStats& out_stats) const noexcept;

private:
    struct SlotState {
        u64 timeline_tick = 0;
        u64 batch_seq = 0;
        u64 enqueue_ts_ns = 0;
        u32 flags = 0;
    };

    static constexpr u32 kWakeConsumerSleeping = 1u << 0;
    static constexpr u32 kWakeWorkPending = 1u << 1;

    static constexpr u32 kRetireHasWaiters = 1u << 0;
    static constexpr u32 kRetireBatchFreed = 1u << 1;

    [[nodiscard]] u32 EffectiveModes() const noexcept;
    void WorkerLoop();
    u32 HarvestCompletedNonBlocking();
    void WaitAndRetireOldest();
    void RetireFrontBatchNoNotify(u32 batch_index);
    void NotifyFreeWaitersIfNeeded();

    std::array<SlotState, kBatchPoolSize> slots_{};
    DirectSubmitIndexRing submit_ring_{};
    DirectSubmitIndexRing free_ring_{};

    std::array<u32, kBatchPoolSize> in_flight_{};
    u32 in_flight_head_ = 0;
    u32 in_flight_tail_ = 0;
    u32 in_flight_count_ = 0;

    BineGpuDirectSubmitHooks hooks_{};
    std::mutex wake_mutex_{};
    std::condition_variable submit_cv_{};
    std::condition_variable free_cv_{};

    alignas(64) std::atomic<u32> wake_state_{0};
    alignas(64) std::atomic<u32> retire_state_{0};
    std::atomic<u32> producer_waiting_free_{0};
    std::atomic<u32> drain_waiters_{0};
    std::atomic<bool> started_{false};
    std::atomic<bool> stop_requested_{false};

    alignas(64) std::atomic<u64> pending_batches_{0};
    std::atomic<u64> submitted_batches_{0};
    std::atomic<u64> submitted_multi_calls_{0};
    std::atomic<u64> retired_batches_{0};
    std::atomic<u64> last_retired_tick_{0};
    std::atomic<u64> consumer_wakeups_{0};
    std::atomic<u64> consumer_poll_wakeups_{0};
    std::atomic<u64> harvest_calls_{0};

    std::thread submit_thread_{};
};

} // namespace BineCore::Render
