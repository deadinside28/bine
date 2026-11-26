#version 450
// Depth-only pass: writes depth, no colour outputs.
void main() {
    gl_FragDepth = 0.5;
}
