#version 460
#extension GL_EXT_samplerless_texture_functions : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(set = 0, binding = 0) uniform sampler u_sampler;
layout(set = 1, binding = 0) uniform texture2D u_tex;

layout(set = 2, binding = 0, std140) uniform DescBytes {
    uvec4 words[2]; // 32 bytes = 8 dwords for RADV sampled image
} u_desc_bytes;

struct TableEntry {
    uint hash;
    float scale_x;
    float scale_y;
    uint pad;
};

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer TableBuf {
    uint count;
    uint pad0;
    uint pad1;
    uint pad2;
    TableEntry entries[32];
};

// Simulate DXVK GPL mode where [0..244) is used by DXVK and [248..256) holds table_bda
layout(push_constant, std430) uniform Push {
    uint set_heap_offset; // offset 0
    layout(offset = 248) uint64_t table_bda; // offset 248
} pc;

layout(location = 0) out vec4 o_color;

void main() {
    uint h = 2166136261u;
    for (uint i = 0u; i < 8u; ++i) {
        uint w = u_desc_bytes.words[i >> 2u][i & 3u];
        h ^= w;
        h *= 16777619u;
    }

    vec2 scale = vec2(1.0, 1.0);
    TableBuf tbl = TableBuf(pc.table_bda);
    uint cnt = min(tbl.count, 32u);
    for (uint i = 0u; i < cnt; ++i) {
        if (tbl.entries[i].hash == h) {
            scale = vec2(tbl.entries[i].scale_x, tbl.entries[i].scale_y);
            break;
        }
    }

    vec2 uv = (gl_FragCoord.xy / vec2(1920.0, 1080.0)) * scale;
    o_color = texture(sampler2D(u_tex, u_sampler), uv);
}
