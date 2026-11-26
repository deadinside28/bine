#version 450
// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
// Material pass mixing a compressed DRS input with an ordinary texture. The alpha mask binding is
// NOT a DRS image and must keep its own UV: scaling it selects the transparent half of the atlas.
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2D in_scene;
layout(set = 0, binding = 1) uniform sampler2D in_alpha;

void main() {
    const vec3 scene = texture(in_scene, v_uv).rgb;
    const float alpha = texture(in_alpha, v_uv).r;
    out_color = vec4(scene * alpha, alpha);
}
