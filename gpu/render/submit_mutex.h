// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine render: owner-tracking SubmitMutex with deep-copied call-site strings, global QueueMutex,
// and shared Scheduler submit lock.
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>

namespace BineCore::Render {

void SetWatchdogDiagEnabled(bool enabled) noexcept;
[[nodiscard]] bool WatchdogDiagEnabled() noexcept;

class SubmitMutex {
public:
    SubmitMutex() noexcept = default;
    SubmitMutex(const SubmitMutex&) = delete;
    SubmitMutex& operator=(const SubmitMutex&) = delete;

    void lock(const char* where) noexcept;
    void unlock() noexcept;
    [[nodiscard]] bool try_lock() noexcept;

    void lock() noexcept {
        lock("(std::scoped_lock)");
    }

    [[nodiscard]] std::size_t DescribeToBuffer(char* out_buf, std::size_t out_cap) const noexcept;
    [[nodiscard]] std::string Describe() const;

private:
    void SetOwner(const char* where) noexcept;

    std::mutex mutex_{};
    alignas(64) std::atomic<std::uint64_t> owner_seq_{0};
    std::atomic<std::uint32_t> owner_tid_{0};
    std::atomic<std::uint64_t> owner_since_ns_{0};
    std::array<char, 64> owner_where_{};
    std::atomic<std::uint32_t> waiters_{0};
};

class SubmitLock {
public:
    SubmitLock(SubmitMutex& mutex, const char* where) noexcept : mutex_{mutex} {
        mutex_.lock(where);
    }
    ~SubmitLock() noexcept {
        mutex_.unlock();
    }
    SubmitLock(const SubmitLock&) = delete;
    SubmitLock& operator=(const SubmitLock&) = delete;

private:
    SubmitMutex& mutex_;
};

SubmitMutex& QueueMutex() noexcept;
SubmitMutex& SchedulerSubmitMutex() noexcept;

} // namespace BineCore::Render
