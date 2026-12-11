#version 460
layout(location = 0) in vec4 in_color;
layout(location = 1) in vec4 in_cur_clip;
layout(location = 2) in vec4 in_prev_clip;
layout(location = 3) in vec2 in_local;

layout(location = 0) out vec4 out_color;
layout(location = 1) out vec2 out_mv;

void main() {
#ifdef TEST_ALPHA_TEST
    if (in_color.a < 0.5) {
        discard;
    }
#endif
    vec4 col = in_color;
    if (in_local.y > 0.5) {
        float g = 0.55 + 0.45 * sin(in_local.x * 9.0);
        col.rgb *= g;
    }
    out_color = col;
    vec2 cur_ndc = in_cur_clip.xy / in_cur_clip.w;
    vec2 prev_ndc = in_prev_clip.xy / in_prev_clip.w;
    out_mv = (cur_ndc - prev_ndc) * 0.5;
}
