// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine memory: compact 4-byte spin + atomic-wait lock safe for zero-initialized mmap tables.
#pragma once

#include <atomic>
#include <cstdint>

namespace BineCore::Memory {

inline void CpuRelax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
    asm volatile("yield" ::: "memory");
#endif
}

class PageLock {
public:
    void lock() noexcept {
        uint32_t expected = 0u;
        if (state_.compare_exchange_strong(expected, 1u, std::memory_order_acquire)) [[likely]] {
            return;
        }
        LockSlow();
    }

    [[nodiscard]] bool try_lock() noexcept {
        uint32_t expected = 0u;
        return state_.compare_exchange_strong(expected, 1u, std::memory_order_acquire);
    }

    void unlock() noexcept {
        if (state_.exchange(0u, std::memory_order_release) == 2u) [[unlikely]] {
            state_.notify_one();
        }
    }

private:
    void LockSlow() noexcept {
        for (int spin = 0; spin < 128; ++spin) {
            CpuRelax();
            uint32_t expected = 0u;
            if (state_.load(std::memory_order_relaxed) == 0u &&
                state_.compare_exchange_weak(expected, 1u, std::memory_order_acquire)) {
                return;
            }
        }
        while (state_.exchange(2u, std::memory_order_acquire) != 0u) {
            state_.wait(2u, std::memory_order_relaxed);
        }
    }

    std::atomic<uint32_t> state_{0u};
};

} // namespace BineCore::Memory
