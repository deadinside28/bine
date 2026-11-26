#version 450
// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
// Single-target lighting/tonemap pass reading the compressed MRT G-buffer. This pass is the only
// legal pre-UI upscale source after an MRT scene pass.
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2D in_scene;

void main() {
    const vec3 scene = texture(in_scene, v_uv).rgb;
    out_color = vec4(scene * vec3(0.9, 1.0, 0.8), 1.0);
}
