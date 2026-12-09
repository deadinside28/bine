// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Platform-neutral RenderDoc in-app capture bridge (loaded dynamically via dlopen/GetModuleHandle;
// zero build-time RenderDoc SDK dependency).
#pragma once

#include "common/types.h"
#include "vulkan/vk_common.h"

namespace BineCore::Capture::RenderDoc {

[[nodiscard]] bool IsAvailable() noexcept;
void TriggerCapture() noexcept;
[[nodiscard]] bool StartFrameCapture(VkInstance vk_instance, void* native_window) noexcept;
[[nodiscard]] bool EndFrameCapture(VkInstance vk_instance, void* native_window) noexcept;
[[nodiscard]] bool IsCapturing() noexcept;
void SetCaptureFilePathTemplate(const char* path_template) noexcept;
void SetCaptureTitle(const char* title) noexcept;

} // namespace BineCore::Capture::RenderDoc
