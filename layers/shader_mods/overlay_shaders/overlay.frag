#version 450
// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
layout(set = 0, binding = 0) uniform sampler2D font_atlas;

layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec4 v_color;
layout(location = 0) out vec4 out_color;

void main() {
    // Rectangles use a negative u to select the solid path; text samples the 8x8 font atlas.
    if (v_uv.x < 0.0) {
        out_color = v_color;
        return;
    }
    const float alpha = texture(font_atlas, v_uv).r;
    out_color = vec4(v_color.rgb, v_color.a * alpha);
}
