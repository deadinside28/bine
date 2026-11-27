// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// STUB: Temporary contract header for stage 2 (heap-spirv) compilation.
// Stage 1 (heap-hooks) provides the real drs_heap.h and implementation on merge.

#pragma once

#include <cstdint>
#include <vulkan/vulkan_core.h>

namespace BineShaderMods::DrsHeap {

inline uint64_t TableAddress(VkDevice) { return 0; }
inline uint32_t DescriptorWords(VkDevice, VkDescriptorType) { return 0; }
inline bool HeapMode(VkDevice) { return false; }

} // namespace BineShaderMods::DrsHeap
