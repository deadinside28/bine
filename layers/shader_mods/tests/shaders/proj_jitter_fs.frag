#version 460
layout(set = 2, binding = 3, std140) uniform SharedCamUbo {
    vec4 screen_vec;
    mat4 v0;
    mat4 v1;
    mat4 p;
    mat4 inv_p;
    vec4 pad;
} cam;

layout(location = 0) out vec4 out_color;

void main() {
    // Reconstruct unjittered view-space X/Y at z=2.0 from jittered gl_FragCoord using shared cam.p.
    // Note: in DRS pass, gl_FragCoord.xy is in render-pixel coordinates (640x360), while
    // cam.screen_vec.zw is 1/(display_w, display_h) scaled by DRS SPIR-V rewrite? No, here we
    // test directly with render_size = 640x360: ndc = gl_FragCoord.xy / vec2(640.0, 360.0) * 2.0 - 1.0.
    vec2 ndc = (gl_FragCoord.xy / vec2(640.0, 360.0)) * 2.0 - 1.0;
    // Row-major P: p[0][0]=1.5, p[1][1]=2.0, p[2][0]=jx_ndc, p[2][1]=jy_ndc.
    float jx_ndc = cam.p[2][0];
    float jy_ndc = cam.p[2][1];
    vec2 unjittered_ndc = ndc - vec2(jx_ndc, jy_ndc);
    // At pixel (320.5, 180.5), unjittered_ndc should equal scene_px.xy!
    out_color = vec4(unjittered_ndc, jx_ndc, jy_ndc);
}
