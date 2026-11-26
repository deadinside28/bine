#version 450
// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
// Half-resolution bloom downsample. The target (160x90) is not a DRS scene target, but the shader
// reads the compressed scene color: only the in_scene binding may get the UV scale factor.
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2D in_scene;

void main() {
    out_color = vec4(texture(in_scene, v_uv).rgb, 1.0);
}
