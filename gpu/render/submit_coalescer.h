// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine render: platform-neutral lock-free seqlock PendingGpuLabelTable and SubmitCoalescer
// boundary policy engine (zero steady-state heap allocations).
#pragma once

#include <array>
#include <atomic>
#include <cstdint>

#include "bine/gpu_render_abi.h"

namespace BineCore::Render {

class PendingGpuLabelTable {
public:
    static constexpr std::uint32_t kRingSize = 512u;
    static constexpr std::uint32_t kRingMask = kRingSize - 1u;
    static constexpr std::uint32_t kHashSize = 1024u;
    static constexpr std::uint32_t kHashMask = kHashSize - 1u;
    static constexpr std::uint16_t kEmptySlot = 0xFFFFu;

    PendingGpuLabelTable() noexcept;

    void Record(std::uint64_t address, std::uint64_t value, std::uint64_t tick) noexcept;

    [[nodiscard]] bool LookupLatest(std::uint64_t address, std::uint64_t completed_tick,
                                    std::uint64_t& out_value,
                                    std::uint64_t* out_tick = nullptr) const noexcept;

    void Clear() noexcept;

private:
    struct Entry {
        std::atomic<std::uint64_t> address{0};
        std::atomic<std::uint64_t> value{0};
        std::atomic<std::uint64_t> tick{0};
        std::atomic<std::uint64_t> seq{0};
    };

    [[nodiscard]] static constexpr std::uint32_t HashAddr(std::uint64_t address) noexcept {
        std::uint64_t x = address >> 2;
        x ^= x >> 17;
        x *= 0xbf58476d1ce4e5b9ull;
        x ^= x >> 31;
        return static_cast<std::uint32_t>(x) & kHashMask;
    }

    void LockWriter() noexcept;
    void UnlockWriter() noexcept;
    void RemoveFromHash(std::uint64_t address, std::uint16_t expected_ring_idx) noexcept;

    alignas(64) std::atomic<std::uint64_t> seq_lock_{0};
    std::atomic_flag write_lock_ = ATOMIC_FLAG_INIT;
    std::uint64_t next_seq_ = 0;
    std::array<Entry, kRingSize> ring_{};
    std::array<std::atomic<std::uint16_t>, kHashSize> hash_table_{};
};

class SubmitCoalescer {
public:
    SubmitCoalescer() noexcept;
    explicit SubmitCoalescer(const BineGpuSubmitCoalescerConfig& config) noexcept;

    [[nodiscard]] const BineGpuSubmitCoalescerConfig& Config() const noexcept {
        return config_;
    }

    [[nodiscard]] constexpr std::uint64_t MaxCoalesceNs() const noexcept {
        return config_.max_coalesce_us * 1000ull;
    }

    void RecordGpuLabel(std::uint64_t address, std::uint64_t value, std::uint64_t tick,
                        std::uint64_t now_ns) noexcept;

    void MarkCpuObservedBoundaryMask(std::uint64_t tick, std::uint32_t mask) noexcept;
    [[nodiscard]] std::uint32_t CpuObservedBoundaryFlags(std::uint64_t current_tick) const noexcept;

    [[nodiscard]] bool LookupLatestGpuLabel(std::uint64_t address, std::uint64_t completed_tick,
                                            bool use_internal_completed,
                                            std::uint64_t& out_value,
                                            std::uint64_t* out_tick = nullptr) const noexcept;

    void OnTickCompleted(std::uint64_t completed_tick) noexcept;

    [[nodiscard]] std::uint64_t CompletedTick() const noexcept {
        return completed_tick_.load(std::memory_order_acquire);
    }

    [[nodiscard]] bool HasUnsubmitted(std::uint64_t current_tick) const noexcept;
    [[nodiscard]] std::uint32_t UnsubmittedGpuLabelCount(std::uint64_t current_tick) const noexcept;
    [[nodiscard]] std::uint64_t UnflushedDeadlineNs(std::uint64_t current_tick) const noexcept;

    void OnFlushed(std::uint64_t next_tick, std::uint64_t now_ns) noexcept;

    void NoteFlushTelemetry(std::uint32_t recorded_units, bool eop_latency_triggered) noexcept;

    void GetTelemetry(bool reset, std::uint64_t* out_eop_flushes,
                      std::uint64_t* out_small_submits) noexcept;

    void SetPendingCpuSignals(std::uint32_t count) noexcept {
        pending_cpu_signals_.store(count, std::memory_order_release);
    }

    [[nodiscard]] std::uint32_t PendingCpuSignals() const noexcept {
        return pending_cpu_signals_.load(std::memory_order_acquire);
    }

    [[nodiscard]] BineGpuFlushDecision DecideBoundary(const BineGpuBoundaryInputs& in) noexcept;

private:
    std::uint64_t EnsureFirstUnflushedNs(std::uint64_t current_tick,
                                         std::uint64_t now_ns) noexcept;

    BineGpuSubmitCoalescerConfig config_{};
    PendingGpuLabelTable label_table_{};
    std::atomic<std::uint64_t> completed_tick_{0};
    std::atomic<std::uint64_t> unflushed_tick_{0};
    std::atomic<std::uint32_t> unflushed_gpu_labels_{0};
    std::atomic<std::uint64_t> first_unflushed_ns_{0};
    std::atomic<std::uint64_t> unflushed_deadline_ns_{0};
    std::atomic<std::uint32_t> pending_cpu_signals_{0};
    std::atomic<std::uint64_t> cpu_boundary_tick_{0};
    std::atomic<std::uint32_t> cpu_boundary_flags_{0};
    std::atomic<std::uint64_t> eop_latency_flushes_{0};
    std::atomic<std::uint64_t> small_submits_{0};
};

} // namespace BineCore::Render
