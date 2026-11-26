// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: the pass-level entry point of the frame pipeline. shader_frames.cpp builds a
// FrameInterceptInput for a recorded graphics pass or compute dispatch and calls Intercept();
// true means an active plugin recorded its own commands and the layer must not record the game's
// original draw/dispatch.

#pragma once

#include "shader_frames.h"

namespace BineShaderMods::FramePipeline {

bool Intercept(const Frames::FrameInterceptInput& input);

/// A graphics pass with no legal place for a dispatch. `input.command_buffer` is the game's
/// command buffer (descriptor bindings are recorded there); `deferred` is the plugin's secondary
/// command buffer, executed after the render pass ends.
bool InterceptDeferred(const Frames::FrameInterceptInput& input, VkCommandBuffer deferred);

/// Forgets the per-frame scenario history and unloads the plugin (device destroyed).
void Reset();

} // namespace BineShaderMods::FramePipeline
