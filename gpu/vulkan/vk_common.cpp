// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine vulkan: single translation unit hosting VMA's implementation and BineCore's dynamic
// Vulkan-Hpp dispatch table storage.
#include "vulkan/vk_common.h"

#if defined(_WIN32)
#define VMA_CALL_PRE __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#define VMA_CALL_PRE __attribute__((visibility("default")))
#endif

#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>

VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE
