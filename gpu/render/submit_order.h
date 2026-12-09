// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine render: atomic timeline-tick and ordered-enqueue gate preventing multi-producer timeline
// signal inversions (VUID-vkQueueSubmit2-semaphore-03258).
#pragma once

#include <mutex>

namespace BineCore::Render {

class SubmitOrderGate {
public:
    explicit SubmitOrderGate(bool enabled) noexcept : enabled_{enabled} {}

    SubmitOrderGate(const SubmitOrderGate&) = delete;
    SubmitOrderGate& operator=(const SubmitOrderGate&) = delete;

    [[nodiscard]] bool Enabled() const noexcept {
        return enabled_;
    }

    [[nodiscard]] std::unique_lock<std::mutex> Lock() {
        return enabled_ ? std::unique_lock<std::mutex>{mutex_} : std::unique_lock<std::mutex>{};
    }

    void LockRaw() noexcept {
        if (enabled_) {
            mutex_.lock();
        }
    }

    void UnlockRaw() noexcept {
        if (enabled_) {
            mutex_.unlock();
        }
    }

private:
    bool enabled_{false};
    std::mutex mutex_{};
};

} // namespace BineCore::Render
