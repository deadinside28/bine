#version 460
#extension GL_EXT_samplerless_texture_functions : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_nonuniform_qualifier : require

layout(set = 0, binding = 0) uniform sampler u_sampler;
layout(set = 1, binding = 0) uniform texture2D u_tex;

// Synthetic UBO mapped via VK_DESCRIPTOR_MAPPING_SOURCE_RESOURCE_HEAP_DATA_EXT
// with the same pushOffset and heapOffset as u_tex.
layout(set = 2, binding = 0, std140) uniform DescBytes {
    uvec4 words[4]; // up to 64 bytes (16 dwords)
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

layout(buffer_reference, std430, buffer_reference_align = 16) writeonly buffer OutBuf {
    float scale_x;
    float scale_y;
    uint computed_hash;
    uint sampled_rgba_u32;
    uint desc_words[16];
};

layout(push_constant, std430) uniform Push {
    uint set_heap_offset; // offset 0 (matches pushOffset = 0)
    uint desc_dword_count; // offset 4
    uint write_out;        // offset 8
    uint pad;              // offset 12
    uint64_t table_bda;    // offset 16 (or high offset [240..256) in real layer)
    uint64_t out_bda;      // offset 24
} pc;

layout(location = 0) out vec4 o_color;

uint fnv1a_words(uint n) {
    uint h = 2166136261u;
    for (uint i = 0u; i < n; ++i) {
        uint w = u_desc_bytes.words[i >> 2u][i & 3u];
        h ^= w;
        h *= 16777619u;
    }
    return h;
}

void main() {
    uint n = min(pc.desc_dword_count, 16u);
    uint h = fnv1a_words(n);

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
    vec4 col = texture(sampler2D(u_tex, u_sampler), uv);
    o_color = col;

    if (pc.write_out != 0u && uint(gl_FragCoord.x) == 0u && uint(gl_FragCoord.y) == 0u) {
        OutBuf outb = OutBuf(pc.out_bda);
        outb.scale_x = scale.x;
        outb.scale_y = scale.y;
        outb.computed_hash = h;
        outb.sampled_rgba_u32 = packUnorm4x8(col);
        for (uint i = 0u; i < 16u; ++i) {
            outb.desc_words[i] = (i < n) ? u_desc_bytes.words[i >> 2u][i & 3u] : 0u;
        }
    }
}
