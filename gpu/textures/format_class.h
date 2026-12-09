// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine textures: Vulkan format compatibility & block-texel view checker.
#pragma once

#include "vulkan/vk_common.h"

namespace BineCore::Textures {

[[nodiscard]] bool IsVulkanFormatCompatible(vk::Format base_format,
                                            vk::Format view_format) noexcept;

} // namespace BineCore::Textures
