// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine render: TLS-free per-thread Vulkan 1.3 secondary command-buffer capture engine.
#pragma once

#include "bine/gpu_render_abi.h"
#include "common/types.h"
#include "vulkan/vk_common.h"

namespace BineCore::Vulkan {
class Instance;
class Semaphore;
} // namespace BineCore::Vulkan

namespace BineCore::Render::GameSecondaries {

void SetEnabled(bool enabled) noexcept;
[[nodiscard]] bool Enabled() noexcept;
[[nodiscard]] bool Active() noexcept;

bool Begin(const void* scheduler_token, const BineCore::Vulkan::Instance& instance,
           BineCore::Vulkan::Semaphore* timeline, const BineGpuSecondaryPassFormats& formats,
           vk::CommandBuffer& out_secondary_cb);

/// `primary_ok > 0`: end secondary CB & count pass/draws.
/// `primary_ok == 0`: primary rejected recorded commands -> reset secondary CB & count abort.
/// `primary_ok < 0`: primary refused before recording -> end secondary CB & count refused.
bool CommitOrDiscard(const void* scheduler_token, int primary_ok, u32 draw_count,
                     vk::CommandBuffer* out_secondary_cb);

void Abort(const void* scheduler_token);
void NoteAbort(u32 reason) noexcept;
void NoteRefused() noexcept;
void Snapshot(BineGpuGameSecondariesCounters& out_counters) noexcept;
void Report();
void ReleaseScheduler(const void* scheduler_token);

} // namespace BineCore::Render::GameSecondaries
