// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine render: global set-1 bindless sampled-image and sampler descriptor engine over IndexPool.
#pragma once

#include "bine/gpu_render_abi.h"
#include "common/types.h"
#include "render/bindless_index_pool.h"
#include "vulkan/vk_common.h"

namespace BineCore::Vulkan {
class Instance;
}

namespace BineCore::Render::Bindless {

using ::Vulkan::Bindless::IndexPool;
using ::Vulkan::Bindless::InvalidIndex;

[[nodiscard]] bool Initialize(const BineCore::Vulkan::Instance& instance,
                              const BineGpuBindlessConfig& cfg);
void Shutdown() noexcept;

[[nodiscard]] const BineGpuBindlessSharedState* SharedState() noexcept;
[[nodiscard]] bool Available() noexcept;
[[nodiscard]] vk::DescriptorSetLayout Layout() noexcept;
[[nodiscard]] vk::DescriptorSet Set() noexcept;

[[nodiscard]] u32 AcquireImage(u32 kind, u64 view_id, vk::ImageView view, vk::ImageLayout layout,
                               bool* out_created);
[[nodiscard]] u32 AcquireExternalImage(u32 kind, vk::ImageView view, vk::ImageLayout layout,
                                       bool* out_created);
[[nodiscard]] u32 AcquireSampler(u64 key, vk::Sampler sampler);

bool ReleaseView(u64 view_id, bool v2_ready_cleared);
bool ReleaseExternalView(vk::ImageView view);
bool ReleaseSampler(vk::Sampler sampler);

void NotifyTick(u64 tick) noexcept;
void NotifyGpuTick(u64 gpu_tick) noexcept;
void NoteRecordingTick(u64 recording_tick) noexcept;

} // namespace BineCore::Render::Bindless
