// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "render/submit_coalescer.h"

#include <algorithm>

namespace BineCore::Render {

namespace {

inline void CpuRelax() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

constexpr std::uint32_t kUrgentCpuBoundaryMask =
    static_cast<std::uint32_t>(BINE_GPU_CPU_BOUNDARY_GUEST_WAIT) |
    static_cast<std::uint32_t>(BINE_GPU_CPU_BOUNDARY_SUBMIT_DONE) |
    static_cast<std::uint32_t>(BINE_GPU_CPU_BOUNDARY_WAIT_REG_MEM_STALL) |
    static_cast<std::uint32_t>(BINE_GPU_CPU_BOUNDARY_CP_PAUSE);

[[nodiscard]] bool QueryBoolHook(BineGpuRenderBoolQueryFn fn, void* user_data) noexcept {
    if (fn == nullptr) {
        return false;
    }
    try {
        return fn(user_data) != 0;
    } catch (...) {
        return false;
    }
}

} // namespace

PendingGpuLabelTable::PendingGpuLabelTable() noexcept {
    for (auto& slot : hash_table_) {
        slot.store(kEmptySlot, std::memory_order_relaxed);
    }
}

void PendingGpuLabelTable::LockWriter() noexcept {
    while (write_lock_.test_and_set(std::memory_order_acquire)) {
        CpuRelax();
    }
}

void PendingGpuLabelTable::UnlockWriter() noexcept {
    write_lock_.clear(std::memory_order_release);
}

void PendingGpuLabelTable::RemoveFromHash(std::uint64_t address,
                                          std::uint16_t expected_ring_idx) noexcept {
    std::uint32_t slot = HashAddr(address);
    for (std::uint32_t probe = 0; probe < kHashSize; ++probe) {
        const std::uint16_t cur = hash_table_[slot].load(std::memory_order_relaxed);
        if (cur == kEmptySlot) {
            return;
        }
        if (cur == expected_ring_idx) {
            std::uint32_t hole = slot;
            std::uint32_t next = (hole + 1u) & kHashMask;
            for (std::uint32_t step = 0; step < kHashSize; ++step) {
                const std::uint16_t next_idx = hash_table_[next].load(std::memory_order_relaxed);
                if (next_idx == kEmptySlot) {
                    hash_table_[hole].store(kEmptySlot, std::memory_order_relaxed);
                    return;
                }
                const std::uint64_t next_addr =
                    ring_[next_idx].address.load(std::memory_order_relaxed);
                const std::uint32_t ideal = HashAddr(next_addr);
                const std::uint32_t dist_next = (next - ideal) & kHashMask;
                const std::uint32_t dist_hole = (hole - ideal) & kHashMask;
                if (dist_hole < dist_next) {
                    hash_table_[hole].store(next_idx, std::memory_order_relaxed);
                    hole = next;
                }
                next = (next + 1u) & kHashMask;
            }
            hash_table_[hole].store(kEmptySlot, std::memory_order_relaxed);
            return;
        }
        slot = (slot + 1u) & kHashMask;
    }
}

void PendingGpuLabelTable::Record(std::uint64_t address, std::uint64_t value,
                                  std::uint64_t tick) noexcept {
    if (address == 0) {
        return;
    }
    LockWriter();
    const std::uint64_t v = seq_lock_.load(std::memory_order_relaxed);
    seq_lock_.store(v + 1u, std::memory_order_release);

    const std::uint64_t seq = ++next_seq_;
    const std::uint16_t ring_idx = static_cast<std::uint16_t>((seq - 1u) & kRingMask);

    const std::uint64_t old_seq = ring_[ring_idx].seq.load(std::memory_order_relaxed);
    if (old_seq != 0) {
        const std::uint64_t old_addr = ring_[ring_idx].address.load(std::memory_order_relaxed);
        if (old_addr != 0 && old_addr != address) {
            RemoveFromHash(old_addr, ring_idx);
        }
    }

    ring_[ring_idx].address.store(address, std::memory_order_relaxed);
    ring_[ring_idx].value.store(value, std::memory_order_relaxed);
    ring_[ring_idx].tick.store(tick, std::memory_order_relaxed);
    ring_[ring_idx].seq.store(seq, std::memory_order_relaxed);

    std::uint32_t slot = HashAddr(address);
    for (std::uint32_t probe = 0; probe < kHashSize; ++probe) {
        const std::uint16_t cur = hash_table_[slot].load(std::memory_order_relaxed);
        if (cur == kEmptySlot) {
            hash_table_[slot].store(ring_idx, std::memory_order_relaxed);
            break;
        }
        if (cur == ring_idx ||
            ring_[cur].address.load(std::memory_order_relaxed) == address) {
            hash_table_[slot].store(ring_idx, std::memory_order_relaxed);
            break;
        }
        slot = (slot + 1u) & kHashMask;
    }

    seq_lock_.store(v + 2u, std::memory_order_release);
    UnlockWriter();
}

bool PendingGpuLabelTable::LookupLatest(std::uint64_t address, std::uint64_t completed_tick,
                                        std::uint64_t& out_value,
                                        std::uint64_t* out_tick) const noexcept {
    if (address == 0) {
        return false;
    }
    for (;;) {
        const std::uint64_t s1 = seq_lock_.load(std::memory_order_acquire);
        if ((s1 & 1u) != 0u) {
            CpuRelax();
            continue;
        }

        bool found = false;
        std::uint64_t candidate_val = 0;
        std::uint64_t candidate_tick = 0;

        std::uint32_t slot = HashAddr(address);
        for (std::uint32_t probe = 0; probe < kHashSize; ++probe) {
            const std::uint16_t idx = hash_table_[slot].load(std::memory_order_relaxed);
            if (idx == kEmptySlot) {
                break;
            }
            if (idx < kRingSize) {
                const std::uint64_t e_seq = ring_[idx].seq.load(std::memory_order_relaxed);
                const std::uint64_t e_addr = ring_[idx].address.load(std::memory_order_relaxed);
                if (e_seq != 0 && e_addr == address) {
                    candidate_val = ring_[idx].value.load(std::memory_order_relaxed);
                    candidate_tick = ring_[idx].tick.load(std::memory_order_relaxed);
                    found = true;
                    break;
                }
            }
            slot = (slot + 1u) & kHashMask;
        }

        std::atomic_thread_fence(std::memory_order_acquire);
        const std::uint64_t s2 = seq_lock_.load(std::memory_order_relaxed);
        if (s1 != s2) {
            CpuRelax();
            continue;
        }

        if (!found || candidate_tick <= completed_tick) {
            return false;
        }
        out_value = candidate_val;
        if (out_tick != nullptr) {
            *out_tick = candidate_tick;
        }
        return true;
    }
}

void PendingGpuLabelTable::Clear() noexcept {
    LockWriter();
    const std::uint64_t v = seq_lock_.load(std::memory_order_relaxed);
    seq_lock_.store(v + 1u, std::memory_order_release);

    next_seq_ = 0;
    for (auto& entry : ring_) {
        entry.address.store(0, std::memory_order_relaxed);
        entry.value.store(0, std::memory_order_relaxed);
        entry.tick.store(0, std::memory_order_relaxed);
        entry.seq.store(0, std::memory_order_relaxed);
    }
    for (auto& slot : hash_table_) {
        slot.store(kEmptySlot, std::memory_order_relaxed);
    }

    seq_lock_.store(v + 2u, std::memory_order_release);
    UnlockWriter();
}

SubmitCoalescer::SubmitCoalescer() noexcept {
    bine_gpu_submit_coalescer_config_init(&config_);
}

SubmitCoalescer::SubmitCoalescer(const BineGpuSubmitCoalescerConfig& config) noexcept
    : config_{config} {
    config_.struct_size = static_cast<std::uint32_t>(sizeof(config_));
    config_.abi_version = BINE_GPU_RENDER_ABI_VERSION;
}

std::uint64_t SubmitCoalescer::EnsureFirstUnflushedNs(std::uint64_t current_tick,
                                                      std::uint64_t now_ns) noexcept {
    const std::uint64_t tracked_tick = unflushed_tick_.load(std::memory_order_acquire);
    if (tracked_tick != current_tick) {
        unflushed_tick_.store(current_tick, std::memory_order_release);
        unflushed_gpu_labels_.store(0, std::memory_order_release);
        first_unflushed_ns_.store(now_ns, std::memory_order_release);
        unflushed_deadline_ns_.store(now_ns + MaxCoalesceNs(), std::memory_order_release);
        return now_ns;
    }
    const std::uint64_t first = first_unflushed_ns_.load(std::memory_order_acquire);
    if (first == 0 && now_ns != 0) {
        first_unflushed_ns_.store(now_ns, std::memory_order_release);
        unflushed_deadline_ns_.store(now_ns + MaxCoalesceNs(), std::memory_order_release);
        return now_ns;
    }
    return first;
}

void SubmitCoalescer::RecordGpuLabel(std::uint64_t address, std::uint64_t value,
                                     std::uint64_t tick, std::uint64_t now_ns) noexcept {
    label_table_.Record(address, value, tick);
    const std::uint64_t tracked_tick = unflushed_tick_.load(std::memory_order_acquire);
    if (tracked_tick != tick) {
        unflushed_tick_.store(tick, std::memory_order_release);
        first_unflushed_ns_.store(now_ns, std::memory_order_release);
        unflushed_deadline_ns_.store(now_ns + MaxCoalesceNs(), std::memory_order_release);
        unflushed_gpu_labels_.store(1u, std::memory_order_release);
    } else {
        if (first_unflushed_ns_.load(std::memory_order_acquire) == 0 && now_ns != 0) {
            first_unflushed_ns_.store(now_ns, std::memory_order_release);
            unflushed_deadline_ns_.store(now_ns + MaxCoalesceNs(), std::memory_order_release);
        }
        unflushed_gpu_labels_.fetch_add(1u, std::memory_order_acq_rel);
    }
}

void SubmitCoalescer::MarkCpuObservedBoundaryMask(std::uint64_t tick,
                                                  std::uint32_t mask) noexcept {
    if (mask == 0u) {
        return;
    }
    const std::uint64_t prev_tick = cpu_boundary_tick_.load(std::memory_order_acquire);
    if (prev_tick != tick) {
        cpu_boundary_tick_.store(tick, std::memory_order_release);
        cpu_boundary_flags_.store(mask, std::memory_order_release);
    } else {
        cpu_boundary_flags_.fetch_or(mask, std::memory_order_acq_rel);
    }
}

std::uint32_t SubmitCoalescer::CpuObservedBoundaryFlags(
    std::uint64_t current_tick) const noexcept {
    if (cpu_boundary_tick_.load(std::memory_order_acquire) != current_tick) {
        return 0u;
    }
    return cpu_boundary_flags_.load(std::memory_order_acquire);
}

bool SubmitCoalescer::LookupLatestGpuLabel(std::uint64_t address, std::uint64_t completed_tick,
                                           bool use_internal_completed,
                                           std::uint64_t& out_value,
                                           std::uint64_t* out_tick) const noexcept {
    const std::uint64_t internal = completed_tick_.load(std::memory_order_acquire);
    const std::uint64_t effective =
        use_internal_completed ? internal : std::max(completed_tick, internal);
    return label_table_.LookupLatest(address, effective, out_value, out_tick);
}

void SubmitCoalescer::OnTickCompleted(std::uint64_t completed_tick) noexcept {
    std::uint64_t cur = completed_tick_.load(std::memory_order_relaxed);
    while (completed_tick > cur &&
           !completed_tick_.compare_exchange_weak(cur, completed_tick, std::memory_order_release,
                                                  std::memory_order_relaxed)) {
    }
}

bool SubmitCoalescer::HasUnsubmitted(std::uint64_t current_tick) const noexcept {
    return unflushed_tick_.load(std::memory_order_acquire) == current_tick &&
           unflushed_gpu_labels_.load(std::memory_order_acquire) != 0;
}

std::uint32_t SubmitCoalescer::UnsubmittedGpuLabelCount(
    std::uint64_t current_tick) const noexcept {
    if (unflushed_tick_.load(std::memory_order_acquire) != current_tick) {
        return 0;
    }
    return unflushed_gpu_labels_.load(std::memory_order_acquire);
}

std::uint64_t SubmitCoalescer::UnflushedDeadlineNs(std::uint64_t current_tick) const noexcept {
    if (unflushed_tick_.load(std::memory_order_acquire) != current_tick) {
        return 0;
    }
    return unflushed_deadline_ns_.load(std::memory_order_acquire);
}

void SubmitCoalescer::OnFlushed(std::uint64_t next_tick, std::uint64_t /*now_ns*/) noexcept {
    unflushed_tick_.store(next_tick, std::memory_order_release);
    unflushed_gpu_labels_.store(0, std::memory_order_release);
    first_unflushed_ns_.store(0, std::memory_order_release);
    unflushed_deadline_ns_.store(0, std::memory_order_release);
    cpu_boundary_tick_.store(next_tick, std::memory_order_release);
    cpu_boundary_flags_.store(0, std::memory_order_release);
}

void SubmitCoalescer::NoteFlushTelemetry(std::uint32_t recorded_units,
                                         bool eop_latency_triggered) noexcept {
    if (eop_latency_triggered) {
        eop_latency_flushes_.fetch_add(1u, std::memory_order_relaxed);
    }
    if (recorded_units < config_.small_submit_units) {
        small_submits_.fetch_add(1u, std::memory_order_relaxed);
    }
}

void SubmitCoalescer::GetTelemetry(bool reset, std::uint64_t* out_eop_flushes,
                                   std::uint64_t* out_small_submits) noexcept {
    const std::uint64_t eop =
        reset ? eop_latency_flushes_.exchange(0u, std::memory_order_relaxed)
              : eop_latency_flushes_.load(std::memory_order_relaxed);
    const std::uint64_t small =
        reset ? small_submits_.exchange(0u, std::memory_order_relaxed)
              : small_submits_.load(std::memory_order_relaxed);
    if (out_eop_flushes != nullptr) {
        *out_eop_flushes = eop;
    }
    if (out_small_submits != nullptr) {
        *out_small_submits = small;
    }
}

BineGpuFlushDecision SubmitCoalescer::DecideBoundary(const BineGpuBoundaryInputs& in) noexcept {
    BineGpuFlushDecision out{};
    bine_gpu_flush_decision_init(&out);

    const auto make_decision = [&](BineGpuFlushAction action, BineGpuFlushReason reason,
                                   std::uint64_t wakeup_ns) noexcept {
        out.action = static_cast<std::uint32_t>(action);
        out.reason = static_cast<std::uint32_t>(reason);
        out.next_wakeup_ns = wakeup_ns;
        return out;
    };

    const bool explicit_sync = (in.flags & BINE_GPU_BOUNDARY_INPUT_EXPLICIT_SYNC) != 0u;
    if (explicit_sync) {
        return make_decision(BINE_GPU_FLUSH_NOW, BINE_GPU_FLUSH_REASON_EXPLICIT_SYNC, 0ull);
    }

    const bool has_cpu_signals = (in.flags & BINE_GPU_BOUNDARY_INPUT_HAS_CPU_SIGNALS) != 0u;
    const bool in_eop_latency = (in.flags & BINE_GPU_BOUNDARY_INPUT_EOP_LATENCY_FLUSH) != 0u;
    const bool in_cpu_observed = (in.flags & BINE_GPU_BOUNDARY_INPUT_CPU_OBSERVED_BOUNDARY) != 0u;

    const bool latency_opt = (config_.eop_latency_flush != 0u) || in_eop_latency;
    const std::uint32_t gpu_labels =
        std::max(in.unsubmitted_gpu_labels, UnsubmittedGpuLabelCount(in.current_tick));
    const std::uint32_t boundary_flags =
        latency_opt ? CpuObservedBoundaryFlags(in.current_tick) : 0u;
    const bool has_cpu_dep = latency_opt && (in_cpu_observed || boundary_flags != 0u);
    const bool has_work =
        (in.recorded_units > 0u) || (gpu_labels > 0u) || has_cpu_signals || has_cpu_dep;
    if (!has_work) {
        return make_decision(BINE_GPU_FLUSH_DEFER, BINE_GPU_FLUSH_REASON_NONE, 0ull);
    }

    if (latency_opt && (boundary_flags & kUrgentCpuBoundaryMask) != 0u) {
        return make_decision(BINE_GPU_FLUSH_NOW, BINE_GPU_FLUSH_REASON_CPU_OBSERVED_BOUNDARY,
                             0ull);
    }

    const std::uint64_t first_ns = EnsureFirstUnflushedNs(in.current_tick, in.now_ns);
    const std::uint64_t max_ns = MaxCoalesceNs();
    const std::uint64_t deadline_ns = first_ns + max_ns;
    const std::uint64_t elapsed_ns = (in.now_ns >= first_ns) ? (in.now_ns - first_ns) : 0ull;

    if (in.recorded_units >= config_.max_units) {
        return make_decision(BINE_GPU_FLUSH_NOW, BINE_GPU_FLUSH_REASON_MAX_UNITS, 0ull);
    }

    if (in.more_queued_submits > 0u) {
        if (in.recorded_units >= config_.idle_min_units &&
            QueryBoolHook(in.is_gpu_idle_fn, in.user_data)) {
            return make_decision(BINE_GPU_FLUSH_NOW, BINE_GPU_FLUSH_REASON_GPU_IDLE, 0ull);
        }
        if (latency_opt && (has_cpu_signals || has_cpu_dep)) {
            if (QueryBoolHook(in.is_gpu_idle_fn, in.user_data)) {
                return make_decision(BINE_GPU_FLUSH_NOW, BINE_GPU_FLUSH_REASON_GPU_IDLE, 0ull);
            }
            if (QueryBoolHook(in.is_gpu_draining_fn, in.user_data)) {
                return make_decision(BINE_GPU_FLUSH_NOW, BINE_GPU_FLUSH_REASON_GPU_DRAINING, 0ull);
            }
        }
        unflushed_deadline_ns_.store(deadline_ns, std::memory_order_release);
        return make_decision(BINE_GPU_FLUSH_DEFER, BINE_GPU_FLUSH_REASON_NONE, deadline_ns);
    }

    if (elapsed_ns >= max_ns) {
        return make_decision(BINE_GPU_FLUSH_NOW, BINE_GPU_FLUSH_REASON_MAX_COALESCE_WINDOW, 0ull);
    }

    if (latency_opt) {
        if (has_cpu_signals || has_cpu_dep) {
            return make_decision(BINE_GPU_FLUSH_NOW, BINE_GPU_FLUSH_REASON_CPU_OBSERVED_BOUNDARY,
                                 0ull);
        }
        if (gpu_labels > 0u || in.recorded_units >= config_.idle_min_units) {
            if (QueryBoolHook(in.is_gpu_idle_fn, in.user_data)) {
                return make_decision(BINE_GPU_FLUSH_NOW, BINE_GPU_FLUSH_REASON_GPU_IDLE, 0ull);
            }
            if (gpu_labels > 0u && QueryBoolHook(in.is_gpu_draining_fn, in.user_data)) {
                return make_decision(BINE_GPU_FLUSH_NOW, BINE_GPU_FLUSH_REASON_GPU_DRAINING, 0ull);
            }
        }
        unflushed_deadline_ns_.store(deadline_ns, std::memory_order_release);
        return make_decision(BINE_GPU_FLUSH_DEFER, BINE_GPU_FLUSH_REASON_NONE, deadline_ns);
    }

    if (in.recorded_units >= config_.idle_min_units &&
        QueryBoolHook(in.is_gpu_idle_fn, in.user_data)) {
        return make_decision(BINE_GPU_FLUSH_NOW, BINE_GPU_FLUSH_REASON_GPU_IDLE, 0ull);
    }

    unflushed_deadline_ns_.store(deadline_ns, std::memory_order_release);
    return make_decision(BINE_GPU_FLUSH_DEFER, BINE_GPU_FLUSH_REASON_NONE, deadline_ns);
}

} // namespace BineCore::Render
