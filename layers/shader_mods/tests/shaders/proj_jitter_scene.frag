#version 460
layout(location = 0) in vec4 in_unjittered_ndc;
layout(location = 0) out vec4 out_color;

void main() {
    // Output the interpolated unjittered NDC at this pixel center: if the geometry was shifted by
    // +jitter_px in framebuffer space, the value sampled at (320, 180) shifts by -2*jitter_px/render_size.
    out_color = in_unjittered_ndc;
}
