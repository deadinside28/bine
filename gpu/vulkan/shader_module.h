// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine vulkan: SPIR-V shader module creation.
#pragma once

#include <span>

#include "common/types.h"
#include "vulkan/vk_common.h"

namespace BineCore::Vulkan {

/// Creates a `VkShaderModule` from SPIR-V words; caller owns destruction.
[[nodiscard]] vk::ShaderModule CompileSPV(std::span<const u32> code, vk::Device device);
[[nodiscard]] vk::Result TryCompileSPV(std::span<const u32> code, vk::Device device,
                                       vk::ShaderModule* out_module);

} // namespace BineCore::Vulkan
