#version 450
// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
// Blended, depth-write-disabled full-screen pass in the middle of the 3D scene (decals/hair
// cards). It must be compressed with the scene but must never open a pre-UI boundary.
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

void main() {
    out_color = vec4(0.20, 0.85, 0.40, 0.50);
}
