// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine textures: unpacks per-channel color texels into per-sample MSAA depth values.
#version 450
#extension GL_EXT_samplerless_texture_functions : require

layout(set = 0, binding = 0) uniform texture2D src_tex;
layout(location = 0) in vec2 in_uv;

void main() {
    const ivec2 coord = ivec2(in_uv * vec2(textureSize(src_tex, 0)));
    gl_FragDepth = texelFetch(src_tex, coord, 0)[gl_SampleID];
}
