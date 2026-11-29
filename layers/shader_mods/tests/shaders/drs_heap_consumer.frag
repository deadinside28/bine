#version 460
#extension GL_EXT_samplerless_texture_functions : require

layout(set = 0, binding = 0) uniform sampler samp;
layout(set = 1, binding = 0) uniform texture2D tex_scene;
layout(set = 1, binding = 1) uniform texture2D tex_non_drs;

layout(push_constant, std430) uniform Push {
    uint set_heap_offset;
} pc;

layout(location = 0) out vec4 out_color;
void main() {
    vec2 uv = gl_FragCoord.xy / vec2(1024.0, 512.0);
    vec4 s = texture(sampler2D(tex_scene, samp), uv);
    vec4 n = texture(sampler2D(tex_non_drs, samp), uv);
    float luma = dot(s.rgb, vec3(0.2126, 0.7152, 0.0722));
    float keep = luma >= -1.0 ? 1.0 : 0.0;
    out_color = vec4(s.r * keep, s.g * keep, n.b, 1.0);
}
