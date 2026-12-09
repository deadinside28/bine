// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine textures: 1:1 texel / MSAA sample copy fragment shader.
#version 450
#extension GL_EXT_samplerless_texture_functions : require

#ifdef MSAA_SOURCE
layout(set = 0, binding = 0) uniform texture2DMS src_tex;
#else
layout(set = 0, binding = 0) uniform texture2D src_tex;
#endif

layout(location = 0) in vec2 in_uv;
layout(location = 0) out vec4 out_color;

void main() {
#ifdef MSAA_SOURCE
    out_color = texelFetch(src_tex, ivec2(gl_FragCoord.xy), gl_SampleID);
#else
    out_color = texelFetch(src_tex, ivec2(gl_FragCoord.xy), 0);
#endif
}
