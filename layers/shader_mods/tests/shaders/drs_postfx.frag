#version 450
// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
// Post-FX pass sampling the DRS-scaled 2D scene color buffer (OpImageSampleImplicitLod +
// OpImageQuerySizeLod), a 3D color LUT (Dim=3D, must NOT be scaled), and a 2D shadow depth map
// (Depth=1 / OpImageSampleDrefImplicitLod, must NOT be scaled).
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2D in_scene;
layout(set = 0, binding = 1) uniform sampler3D in_lut;
layout(set = 0, binding = 2) uniform sampler2DShadow in_shadow;

void main() {
    const ivec2 sz = textureSize(in_scene, 0);
    const float sz_ok = ((sz.x == 320 && sz.y == 180) || (sz.x == 960 && sz.y == 540)) ? 1.0 : 0.0;
    const vec4 scene = texture(in_scene, v_uv);
    // LUT has (1,1,1) in the upper octant (u,v,w >= 0.5) and (0,0,0) in the lower octant.
    const vec3 lut = texture(in_lut, vec3(0.75, 0.75, 0.75)).rgb;
    // Shadow map has depth 1.0 in the lower-right quadrant (u,v >= 0.5) and 0.0 in upper-left.
    const float sh = texture(in_shadow, vec3(0.75, 0.75, 0.5));
    out_color = vec4(scene.rgb * lut * sh * sz_ok, 1.0);
}
