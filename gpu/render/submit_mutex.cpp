// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "render/submit_mutex.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <thread>

#if defined(_WIN32)
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace BineCore::Render {

namespace {

std::atomic<bool> g_watchdog_diag_enabled{false};

std::uint64_t NowNs() noexcept {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

std::uint32_t CurrentTid() noexcept {
#if defined(_WIN32)
    return static_cast<std::uint32_t>(::GetCurrentThreadId());
#elif defined(__linux__)
    return static_cast<std::uint32_t>(::gettid());
#else
    return static_cast<std::uint32_t>(std::hash<std::thread::id>{}(std::this_thread::get_id()));
#endif
}

void ReadThreadName(std::uint32_t tid, char (&out)[32]) noexcept {
    out[0] = '?';
    out[1] = '\0';
#if defined(__linux__)
    char path[64]{};
    std::snprintf(path, sizeof(path), "/proc/self/task/%u/comm", tid);
    if (FILE* file = std::fopen(path, "r")) {
        if (std::fgets(out, static_cast<int>(sizeof(out)), file)) {
            const std::size_t len = std::strlen(out);
            if (len > 0 && out[len - 1] == '\n') {
                out[len - 1] = '\0';
            }
        }
        std::fclose(file);
    }
#else
    (void)tid;
#endif
}

} // namespace

void SetWatchdogDiagEnabled(bool enabled) noexcept {
    g_watchdog_diag_enabled.store(enabled, std::memory_order_release);
}

bool WatchdogDiagEnabled() noexcept {
    return g_watchdog_diag_enabled.load(std::memory_order_acquire);
}

SubmitMutex& QueueMutex() noexcept {
    static SubmitMutex mutex;
    return mutex;
}

SubmitMutex& SchedulerSubmitMutex() noexcept {
    static SubmitMutex mutex;
    return mutex;
}

void SubmitMutex::SetOwner(const char* where) noexcept {
    const std::uint64_t seq = owner_seq_.load(std::memory_order_relaxed);
    owner_seq_.store(seq + 1u, std::memory_order_release);

    if (where != nullptr && where[0] != '\0') {
        std::strncpy(owner_where_.data(), where, owner_where_.size() - 1u);
        owner_where_.back() = '\0';
    } else {
        owner_where_[0] = '?';
        owner_where_[1] = '\0';
    }
    owner_since_ns_.store(NowNs(), std::memory_order_relaxed);
    owner_tid_.store(CurrentTid(), std::memory_order_relaxed);

    owner_seq_.store(seq + 2u, std::memory_order_release);
}

void SubmitMutex::lock(const char* where) noexcept {
    if (!WatchdogDiagEnabled()) {
        mutex_.lock();
        return;
    }
    waiters_.fetch_add(1u, std::memory_order_relaxed);
    mutex_.lock();
    waiters_.fetch_sub(1u, std::memory_order_relaxed);
    SetOwner(where);
}

void SubmitMutex::unlock() noexcept {
    if (WatchdogDiagEnabled() || owner_tid_.load(std::memory_order_relaxed) != 0u) {
        const std::uint64_t seq = owner_seq_.load(std::memory_order_relaxed);
        owner_seq_.store(seq + 1u, std::memory_order_release);
        owner_tid_.store(0u, std::memory_order_relaxed);
        owner_since_ns_.store(0u, std::memory_order_relaxed);
        owner_where_[0] = '\0';
        owner_seq_.store(seq + 2u, std::memory_order_release);
    }
    mutex_.unlock();
}

bool SubmitMutex::try_lock() noexcept {
    if (!mutex_.try_lock()) {
        return false;
    }
    if (WatchdogDiagEnabled()) {
        SetOwner("(try_lock)");
    }
    return true;
}

std::size_t SubmitMutex::DescribeToBuffer(char* out_buf, std::size_t out_cap) const noexcept {
    if (out_buf == nullptr || out_cap == 0u) {
        return 0u;
    }
    for (int attempt = 0; attempt < 4; ++attempt) {
        const std::uint64_t s1 = owner_seq_.load(std::memory_order_acquire);
        if ((s1 & 1u) != 0u) {
            continue;
        }
        const std::uint32_t tid = owner_tid_.load(std::memory_order_relaxed);
        const std::uint64_t since = owner_since_ns_.load(std::memory_order_relaxed);
        std::array<char, 64> where_copy{};
        std::memcpy(where_copy.data(), owner_where_.data(), where_copy.size());
        where_copy.back() = '\0';

        std::atomic_thread_fence(std::memory_order_acquire);
        if (owner_seq_.load(std::memory_order_relaxed) != s1) {
            continue;
        }

        const std::uint32_t waiting = waiters_.load(std::memory_order_relaxed);
        int written = 0;
        if (tid == 0u) {
            if (waiting == 0u) {
                written = std::snprintf(out_buf, out_cap, "free");
            } else {
                written = std::snprintf(out_buf, out_cap, "free, %u thread(s) waiting",
                                        static_cast<unsigned>(waiting));
            }
        } else {
            const std::uint64_t now = NowNs();
            const std::uint64_t held_ns = (since != 0u && now >= since) ? (now - since) : 0u;
            char comm[32]{};
            ReadThreadName(tid, comm);
            const char* where_str = where_copy[0] != '\0' ? where_copy.data() : "?";
            written = std::snprintf(out_buf, out_cap,
                                    "held by thread %u (%s) from %s for %.1f ms, %u waiting",
                                    static_cast<unsigned>(tid), comm, where_str,
                                    static_cast<double>(held_ns) / 1'000'000.0,
                                    static_cast<unsigned>(waiting));
        }
        if (written <= 0) {
            out_buf[0] = '\0';
            return 0u;
        }
        return std::min<std::size_t>(static_cast<std::size_t>(written), out_cap - 1u);
    }
    const int written = std::snprintf(out_buf, out_cap, "changing owner");
    if (written <= 0) {
        out_buf[0] = '\0';
        return 0u;
    }
    return std::min<std::size_t>(static_cast<std::size_t>(written), out_cap - 1u);
}

std::string SubmitMutex::Describe() const {
    char buf[256]{};
    const std::size_t len = DescribeToBuffer(buf, sizeof(buf));
    return std::string{buf, len};
}

} // namespace BineCore::Render
