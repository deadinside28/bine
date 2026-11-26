// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: the Insert menu's draw list (overlay_ui.h). Pure CPU: no Vulkan here, so the
// unit test can check the model and the layout without a GPU.

#pragma once

#include <cstdint>
#include <vector>

#include "overlay_model.h"

namespace BineShaderMods::Overlay {

struct UiVertex {
    float x;
    float y;
    float u;
    float v;
    float r;
    float g;
    float b;
    float a;
};

struct UiDrawList {
    std::vector<UiVertex> vertices;
    uint32_t scale = 1;
};

/// Appends the menu panel, items and status lines to `out` (empty when `menu.open` is false).
/// `status_lines` are pre-formatted one-line strings (active mode, extents, plugin status, FPS).
void BuildUi(const MenuSnapshot& menu, const char* const* status_lines, int status_count,
             uint32_t width, uint32_t height, UiDrawList* out);

} // namespace BineShaderMods::Overlay
