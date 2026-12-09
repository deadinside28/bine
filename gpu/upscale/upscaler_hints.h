// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <bine/gpu_upscale_abi.h>

#include "common/types.h"

namespace BineCore::Upscale::UpscalerHints {

[[nodiscard]] bool Enabled();
[[nodiscard]] bool SmartMipBias();
[[nodiscard]] u32 ClassifySceneDraw(const BineUpscaleStageHints* vs,
                                    const BineUpscaleStageHints* fs,
                                    const BineUpscaleDrawStateDesc& state);
void NoteDraw(const BineUpscaleStageHints* vs, const BineUpscaleStageHints* fs);
void NoteSampler(bool biased);

} // namespace BineCore::Upscale::UpscalerHints
