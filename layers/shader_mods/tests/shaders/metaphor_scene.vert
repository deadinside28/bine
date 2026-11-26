#version 450
// SPDX-License-Identifier: MIT
// Fullscreen triangle for the Metaphor-like Scenario 4 scene and UI passes.
void main() {
    const vec2 positions[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    gl_Position = vec4(positions[gl_VertexIndex], 0.0, 1.0);
}
