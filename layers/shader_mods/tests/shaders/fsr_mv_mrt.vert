#version 460
layout(set = 2, binding = 0, std140) uniform ObjUbo {
    mat4 v;
    mat4 curr_vp;
    mat4 prev_vp;
    mat4 pad;
} obj;

#ifdef TEST_SKINNING
layout(location = 0) in uint bone_index;
layout(set = 2, binding = 3, std140) uniform BoneUbo {
    mat4 bones[4];
} palette;
#endif

layout(location = 0) out vec4 out_color;
layout(location = 1) out vec4 out_cur_clip;
layout(location = 2) out vec4 out_prev_clip;
layout(location = 3) out vec2 out_local;

void main() {
    // 2-triangle quad in [-1, 1] x [-1, 1] using gl_VertexIndex 0..5.
    const vec2 corners[6] = vec2[6](
        vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
        vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0)
    );
    vec2 q = corners[gl_VertexIndex % 6];
    // obj.pad[0].xyz = color, obj.pad[1].xyz = (scale_x, scale_y, z_ndc), obj.pad[1].w = pattern_flag
    vec4 local_pos = vec4(q.x * obj.pad[1].x, q.y * obj.pad[1].y, obj.pad[1].z, 1.0);
#ifdef TEST_SKINNING
    local_pos = palette.bones[bone_index] * local_pos;
#endif
    vec4 cur_clip = obj.curr_vp * local_pos;
    vec4 prev_clip = obj.prev_vp * local_pos;
    gl_Position = cur_clip;
    out_color = vec4(obj.pad[0].rgb, obj.pad[0].a);
    out_cur_clip = cur_clip;
    out_prev_clip = prev_clip;
    out_local = vec2(q.x, obj.pad[1].w);
}
