// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine render: queue-order, timeline-inversion, own-signal, and pending-wait diagnostic ring.
#pragma once

#include <span>

#include "bine/gpu_render_abi.h"
#include "common/types.h"
#include "vulkan/vk_common.h"

namespace BineCore::Render {

class SubmitSync {
public:
    static void Configure(bool log_enabled, bool check_enabled) noexcept;
    [[nodiscard]] static bool Enabled() noexcept;
    [[nodiscard]] static bool CheckEnabled() noexcept;

    static void NoteTimeline(vk::Semaphore semaphore) noexcept;
    static void NoteBindSignal(vk::Semaphore semaphore) noexcept;
    static void NoteBindWait(u64 wait_tick, u64 signal_tick) noexcept;

    static void Record(vk::Device device, vk::Queue queue, BineGpuSubmitKind kind,
                       std::span<const vk::SemaphoreSubmitInfo> waits,
                       std::span<const vk::SemaphoreSubmitInfo> signals);

    static void Report(const char* reason);
};

} // namespace BineCore::Render
