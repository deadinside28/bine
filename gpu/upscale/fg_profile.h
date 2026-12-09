// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "vulkan/instance.h"
#include "vulkan/vk_common.h"

namespace BineCore::Upscale::FgProfile {

[[nodiscard]] bool Enabled();
void Begin(const Vulkan::Instance& instance, vk::CommandBuffer cmd);
void End(vk::CommandBuffer cmd);

} // namespace BineCore::Upscale::FgProfile
