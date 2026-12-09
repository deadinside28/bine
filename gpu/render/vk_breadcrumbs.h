// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine render: GPU breadcrumbs (`VK_AMD_buffer_marker` + `VK_EXT_device_fault`) with deep-copied
// stream and command names and ~0 ns shared POD state.
#pragma once

#include "bine/gpu_render_abi.h"
#include "common/types.h"
#include "vulkan/vk_common.h"

namespace BineCore::Vulkan {
class Instance;
}

namespace BineCore::Render::Breadcrumbs {

void Configure(const BineGpuBreadcrumbsConfig& cfg) noexcept;
[[nodiscard]] const BineGpuBreadcrumbsSharedState* SharedState() noexcept;

[[nodiscard]] bool Enabled() noexcept;
[[nodiscard]] bool DrawCrumbsEnabled() noexcept;
[[nodiscard]] bool InternalCrumbsEnabled() noexcept;

u32 NewStream(const BineCore::Vulkan::Instance& instance, const char* name);
u32 Note(u32 stream, const BineGpuCrumb& crumb) noexcept;
u32 NotePass(const BineGpuPassTrace& pass) noexcept;
void Mark(vk::CommandBuffer cmdbuf, u32 stream, u32 id, bool after) noexcept;
u32 ArgsSlot() noexcept;
void CopyArgs(vk::CommandBuffer cmdbuf, vk::Buffer source, u64 offset, u32 slot) noexcept;

void ReportDeviceLost(const char* where);
void ReportStuck(const char* where);
void ReportUnfinished(const char* where);
void PrintProgress();

} // namespace BineCore::Render::Breadcrumbs
