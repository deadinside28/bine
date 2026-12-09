// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine render: platform-neutral constants and key helpers for GPL pipeline and SPIR-V caches.
#pragma once

#include "bine/gpu_render_abi.h"
#include "common/types.h"

namespace BineCore::Render {

inline constexpr u32 kGplMaxColorAttachments = BINE_GPU_RENDER_MAX_COLOR_ATTACHMENTS;
inline constexpr u32 kGplMaxSpecConstants = BINE_GPU_RENDER_GPL_MAX_SPEC_CONSTANTS;

} // namespace BineCore::Render
