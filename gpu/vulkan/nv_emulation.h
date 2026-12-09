// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine vulkan: NVIDIA limits / 32-lane subgroup emulation profile on non-NVIDIA hardware
// (`BB_EMULATE_NV_LIMITS=1` Pascal profile without fragment barycentrics, `=turing` Turing+
// profile keeping `VK_KHR_fragment_shader_barycentric`, hiding `VK_AMD_*` except
// `VK_AMD_device_coherent_memory`).
#pragma once

#include <cstdint>
#include <string_view>

#include "bine/base.h"
#include "bine/gpu_vulkan_abi.h"

namespace BineCore::Vulkan::NvEmulation {

enum class LimitsMode : unsigned char {
    Off = 0,
    Pascal = 1,
    Turing = 2,
};

/// Evaluates the NVIDIA limits emulation mode from `override_mode` (when not `AUTO`) or from
/// `env_ops` / process environment (`BB_EMULATE_NV_LIMITS`). When enabled, promotes
/// `BB_IMITATE_NVIDIA=1` in the process environment.
[[nodiscard]] LimitsMode EvaluateMode(const BineEnvOps* env_ops,
                                      std::uint32_t override_mode = BINE_VK_NV_LIMITS_AUTO);

[[nodiscard]] LimitsMode Mode();
[[nodiscard]] bool Enabled();
[[nodiscard]] bool BarycentricsKept();
[[nodiscard]] bool ExtensionMissing(std::string_view name);

} // namespace BineCore::Vulkan::NvEmulation
