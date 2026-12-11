// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: device extensions the layer hides from the frontend because they would let
// it create pipelines without handing over SPIR-V. VK_EXT_shader_module_identifier (vkd3d-proton
// uses it with its pipeline cache) names a module by an opaque driver key: the layer would never
// see, dump or replace that shader. Hidden, the frontend falls back to the SPIR-V it has.

#pragma once

#include <cstdint>
#include <vector>

#include <vulkan/vulkan.h>

namespace BineShaderMods::Hidden {

/// Removes the hidden extensions from a vkEnumerateDeviceExtensionProperties result `all` and
/// answers the call (`count`/`properties` as the caller passed them).
VkResult Answer(const std::vector<VkExtensionProperties>& all, bool drs_active, uint32_t* count,
                VkExtensionProperties* properties);

/// Clears the hidden extensions' feature bits in a VkPhysicalDeviceFeatures2 pNext chain.
void ClearFeatures(void* pnext, bool drs_active);

/// Whether `name` is a hidden extension (a device create info enabling it is stripped).
bool Is(const char* name, bool drs_active);

} // namespace BineShaderMods::Hidden
