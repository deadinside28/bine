#version 450
// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
// DXVK-style separate SAMPLED_IMAGE + SAMPLER bindings (DRS scene + non-DRS LUT).
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform texture2D in_scene;
layout(set = 0, binding = 1) uniform sampler s_scene;
layout(set = 0, binding = 2) uniform texture2D in_lut;

void main() {
    const vec3 scene = texture(sampler2D(in_scene, s_scene), v_uv).rgb;
    const float lut = texture(sampler2D(in_lut, s_scene), v_uv).r;
    out_color = vec4(scene * lut, lut);
}
