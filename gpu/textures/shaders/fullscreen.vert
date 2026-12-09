// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine textures: procedural full-screen triangle vertex shader for image blits.
#version 450

layout(location = 0) out vec2 out_uv;

void main() {
    out_uv = vec2(float(gl_VertexIndex & 1) * 2.0, float(gl_VertexIndex >> 1) * 2.0);
    gl_Position = vec4(out_uv * 2.0 - 1.0, 0.0, 1.0);
}
