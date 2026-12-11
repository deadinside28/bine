#!/usr/bin/env bash
# End-to-end test for stage 6b projection-matrix jitter (`jitter_mode=projection`).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/../../../out/layers}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

cp -r "$out/implicit" "$work/implicit"
mkdir -p "$work/conf" "$work/runtime/bine"
DXVK_VK_INC=${DXVK_UPSTREAM:-$HOME/Games/dxvk-upstream}/include/vulkan/include

nix-shell -p gcc glslang spirv-tools vulkan-loader vulkan-validation-layers python3 --run "
    set -euo pipefail
    glslangValidator -V --target-env vulkan1.3 -o '$work/scene.vert.spv' '$here/shaders/proj_jitter_scene.vert' &&
    glslangValidator -V --target-env vulkan1.3 -o '$work/scene.frag.spv' '$here/shaders/proj_jitter_scene.frag' &&
    glslangValidator -V --target-env vulkan1.3 -o '$work/hf.frag.spv' '$here/shaders/proj_jitter_hf.frag' &&
    glslangValidator -V --target-env vulkan1.3 -o '$work/fs.vert.spv' '$here/shaders/proj_jitter_fs.vert' &&
    glslangValidator -V --target-env vulkan1.3 -o '$work/fs.frag.spv' '$here/shaders/proj_jitter_fs.frag' &&
    g++ -std=c++20 -O2 -Wall -Wextra -Wno-missing-field-initializers \
        -I'$DXVK_VK_INC' '$here/test_drs_proj_jitter.cpp' -lvulkan -o '$work/test_drs_proj_jitter' &&
    vvl_dir=\$(echo \"\$buildInputs\" | tr ' ' '\n' | grep 'vulkan-validation-layers' | head -1) &&
    vvl_layer_dir=\"\${vvl_dir}/share/vulkan/explicit_layer.d\" &&
    mkdir -p '$work/spv_dump' &&

    run_case() {
        local tag=\$1 jmode=\$2 dump_dir=\${3:-}
        shift 3 || true
        env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
            -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
            -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u BINE_DRS_HIDE_DESCRIPTOR_HEAP \
            -u BINE_DRS_UI_FRAGMENT_SHADERS \
            \${BINE_SHADER_CATALOG:+BINE_SHADER_CATALOG=\"\$BINE_SHADER_CATALOG\"} \
            \${BINE_SHADER_FRAMES:+BINE_SHADER_FRAMES=\"\$BINE_SHADER_FRAMES\"} \
            HOME='$work/home' XDG_DATA_HOME='$work/data' XDG_RUNTIME_DIR='$work/runtime' \
            DISABLE_MANGOHUD=1 MANGOHUD=0 \
            VK_ADD_IMPLICIT_LAYER_PATH='$work/implicit' \
            VK_LAYER_PATH=\"\$vvl_layer_dir\" \
            VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
            BINE_FRAME_PIPELINE_PLUGIN='$out/libbine_upscaler.so' \
            BINE_SCALE_MODE=drs_viewport \
            BINE_RENDER_SCALE=0.5 \
            BINE_UPSCALER_JITTER_MODE=\"\$jmode\" \
            BINE_UPSCALER_DIAGNOSTICS=1 \
            BINE_SHADER_DUMP=\"\$dump_dir\" \
            BINE_SHADER_MODS_LOG=\"$work/layer_\${tag}.log\" \
            BINE_MODS_CONFIG_DIR='$work/conf' \
            '$work/test_drs_proj_jitter' \
            '$work/scene.vert.spv' '$work/scene.frag.spv' '$work/fs.vert.spv' '$work/fs.frag.spv' \
            \"\$@\" \
            > \"$work/out_\${tag}.txt\" 2> \"$work/vvl_\${tag}.err\" || {
                cat \"$work/out_\${tag}.txt\" \"$work/vvl_\${tag}.err\"
                cat \"$work/layer_\${tag}.log\" || true
                exit 1
            }
        if grep -qiE 'VUID-|Validation Error' \"$work/out_\${tag}.txt\" \"$work/vvl_\${tag}.err\"; then
            echo \"ERROR: Validation errors in \$tag:\"
            cat \"$work/out_\${tag}.txt\" \"$work/vvl_\${tag}.err\"
            exit 1
        fi
    }

    # Fixed Halton phase 2 for viewport, projection (6c), and projection_cpu (6b fallback).
    echo 2 > '$work/runtime/bine/jitter_debug'
    run_case vp viewport
    run_case proj projection '$work/spv_dump'
    run_case proj_cpu projection_cpu

    # Validate all patched SPIR-V modules with spirv-val.
    spv_count=0
    for f in '$work/spv_dump'/*.spv; do
        [ -e \"\$f\" ] || continue
        spirv-val --target-env vulkan1.3 \"\$f\"
        spv_count=\$((spv_count + 1))
    done
    [ \"\$spv_count\" -gt 0 ] || { echo 'ERROR: no patched SPIR-V dumped'; exit 1; }
    echo \"spirv-val PASS on \$spv_count patched modules\"

    # Runtime jitter_off and drs_force_off must produce 0 shader jitter, no CPU patch, and
    # honest (0,0) / missing jitter in the published frame contract.
    touch '$work/runtime/bine/jitter_off'
    BINE_SHADER_CATALOG='$work/joff_contracts.jsonl' BINE_SHADER_FRAMES=1:4 \
        run_case joff projection
    python3 - '$work/joff_contracts.jsonl' <<'PY'
import json, sys
contracts = [json.loads(l) for l in open(sys.argv[1]) if l.strip() and '"frame_contract"' in l]
executed = [c for c in contracts if c.get('plugin_status') == 'executed']
assert executed, f'expected executed frame_contract records for jitter_off: {contracts}'
for c in executed:
    assert c.get('jitter_quality') == 'missing', f'suppressed jitter not missing: {c}'
    assert 'jitter_px' not in c, f'suppressed jitter emitted jitter_px: {c}'
print(f'honest suppressed jitter contract OK ({len(executed)} records)')
PY
    rm -f '$work/runtime/bine/jitter_off'

    # Dynamic viewport height sign transitions (<0 -> >0 and >0 -> <0) on vkCmdSetViewport
    # and vkCmdSetViewportWithCount (0 VUID).
    echo 2 > '$work/runtime/bine/jitter_debug'
    run_case yflip_trans projection '' --y-flip-transitions --frames 2 --skip-mem-check --scene-only
    grep -q 'y_flip_transitions OK' '$work/out_yflip_trans.txt'

    touch '$work/runtime/bine/drs_force_off'
    run_case foff projection
    rm -f '$work/runtime/bine/drs_force_off' '$work/runtime/bine/jitter_debug'

    # Stage 6d: stable shared camera CBV across 122 frames with per-frame changing object MVPs,
    # both with viewport jitter and with projection jitter (unjittered VP handed to upscaler).
    run_case cam_vp viewport '' --frames 122 --vary-obj --skip-mem-check
    run_case cam_proj projection '' --frames 122 --vary-obj --skip-mem-check
    for tag in cam_vp cam_proj; do
        if ! grep -qE 'diag .*cam_ubo=s2:b3:.*cam_src=shared vp_d=0 stuck=1 pos_d=0' \"$work/layer_\${tag}.log\"; then
            echo \"ERROR: stable shared camera check failed in \$tag:\"
            grep 'diag ' \"$work/layer_\${tag}.log\" || cat \"$work/layer_\${tag}.log\"
            exit 1
        fi
    done
    echo 'stage 6d stable shared camera OK (cam_src=shared vp_d=0 stuck=1 for viewport & projection)'

    python3 - \"$work/out_vp.txt\" \"$work/out_proj.txt\" \"$work/out_proj_cpu.txt\" \"$work/out_joff.txt\" \"$work/out_foff.txt\" <<'PY'
import re, sys

def parse(path):
    txt = open(path).read()
    m_mem = re.search(r'mem cam_p_20=([-\d.eE]+) cam_p_21=([-\d.eE]+) cam_invp_20=([-\d.eE]+) cam_v0_00=([-\d.eE]+) obj0_curr_20=([-\d.eE]+) obj0_prev_20=([-\d.eE]+).*obj1_curr_20=([-\d.eE]+)', txt)
    m_rb = re.search(r'readback scene_px=\(([-\d.eE]+),([-\d.eE]+),[-\d.eE]+,[-\d.eE]+\) recon_px=\(([-\d.eE]+),([-\d.eE]+),([-\d.eE]+),([-\d.eE]+)\) recon_corner=\(([-\d.eE]+),([-\d.eE]+),([-\d.eE]+),([-\d.eE]+)\)', txt)
    assert m_mem and m_rb, f'parse failed for {path}:\n{txt}'
    return [float(x) for x in m_mem.groups()], [float(x) for x in m_rb.groups()]

vp_mem, vp_rb = parse(sys.argv[1])
pr_mem, pr_rb = parse(sys.argv[2])
pc_mem, pc_rb = parse(sys.argv[3])
jo_mem, jo_rb = parse(sys.argv[4])
fo_mem, fo_rb = parse(sys.argv[5])

# (a) Rasterized geometry shift in projection (6c) matches viewport and 6b (projection_cpu).
assert abs(pr_rb[0] - vp_rb[0]) < 2e-5 and abs(pr_rb[1] - vp_rb[1]) < 2e-5, (vp_rb, pr_rb)
assert abs(pr_rb[0] - pc_rb[0]) < 2e-5 and abs(pr_rb[1] - pc_rb[1]) < 2e-5, (pc_rb, pr_rb)
assert abs(pr_rb[0] - jo_rb[0]) > 1e-4, 'projection jitter did not shift geometry!'

# (b) Full-screen reconstruction using shared P: in 6c (VS-jitter) shared cam.p is NOT
# patched on CPU (otherwise 3D VS reading cam.p would double-jitter), so recon_px stays
# unjittered (matching jitter_off) while 6b (projection_cpu) patches cam.p and matches scene_px.
assert abs(pr_rb[2] - jo_rb[0]) < 2e-5 and abs(pr_rb[3] - jo_rb[1]) < 2e-5, (pr_rb, jo_rb)
assert abs(pc_rb[2] - pc_rb[0]) < 2e-5 and abs(pc_rb[3] - pc_rb[1]) < 2e-5, pc_rb

# (c) 6c: neither shared cam.p nor per-object CBVs are written on CPU (VS injects jitter).
assert abs(pr_mem[0]) < 1e-6 and abs(pr_mem[1]) < 1e-6, f'cam.p modified in 6c: {pr_mem}'
assert abs(pr_mem[4]) < 1e-6 and abs(pr_mem[5]) < 1e-6 and abs(pr_mem[6]) < 1e-6, f'per-object CBV modified in 6c: {pr_mem}'
assert abs(pr_mem[2]) < 1e-6, f'invP modified: {pr_mem}'

# 6b fallback (projection_cpu) still patches both cam.p and per-object CBVs.
assert abs(pc_mem[0] - pc_rb[4]) < 1e-5 and abs(pc_mem[1] - pc_rb[5]) < 1e-5, (pc_mem, pc_rb)
assert abs(pc_mem[4] - pc_mem[0]) < 1e-6 and abs(pc_mem[5] - pc_mem[0]) < 1e-6, pc_mem

# (d) jitter_off and drs_force_off produce 0 shader jitter and no CPU patch.
for label, mem in [('jitter_off', jo_mem), ('drs_force_off', fo_mem)]:
    assert all(abs(x) < 1e-6 for x in (mem[0], mem[1], mem[4], mem[5], mem[6])), (label, mem)
assert abs(jo_rb[0] - 0.001562) < 2e-5 and abs(jo_rb[1] - 0.002777) < 2e-5, ('jitter_off', jo_rb)
assert abs(fo_rb[2] - 0.001562) < 2e-5 and abs(fo_rb[3] - 0.002777) < 2e-5, ('drs_force_off', fo_rb)
assert abs(vp_mem[0]) < 1e-6 and abs(vp_mem[1]) < 1e-6, vp_mem

# (e) Full-screen depth-test-off draw not shifted: pixel (0,0) is covered (not clear color 0),
# and its reconstructed corner NDC is (-1+1/640, -1+1/360) - jitter_ndc, NOT shifted by +jitter.
assert abs(pr_rb[8] - pr_rb[4]) < 1e-5 and abs(pr_rb[9] - pr_rb[5]) < 1e-5, f'corner uncovered (shifted?): {pr_rb}'

print(f'proj_jitter verify OK: scene_vp=({vp_rb[0]:.6f},{vp_rb[1]:.6f}) scene_proj=({pr_rb[0]:.6f},{pr_rb[1]:.6f}) recon=({pr_rb[2]:.6f},{pr_rb[3]:.6f}) cam_p_20={pr_mem[0]:.6f} obj0_20={pr_mem[4]:.6f} (0 VUID)')
PY

    # P0.3: transposed P + invP in Metaphor layout (P * invP == I).
    echo 2 > '$work/runtime/bine/jitter_debug'
    run_case transposed_pinvp projection_cpu '' --transposed-pinvp --frames 3
    grep -q 'transposed_pinvp OK' '$work/out_transposed_pinvp.txt'
    rm -f '$work/runtime/bine/jitter_debug'

    # P0.5: split-CB camera snapshot taken at record time (no 1-frame lag / stuck=1).
    run_case split_cb projection '' --split-cb-cam --frames 4
    if ! grep -qE 'diag .*cam_src=shared .*stuck=0' '$work/layer_split_cb.log'; then
        echo 'ERROR: split-CB camera snapshot stayed stuck=1:'
        grep 'diag ' '$work/layer_split_cb.log' || cat '$work/layer_split_cb.log'
        exit 1
    fi
    echo 'P0.3 transposed P*invP==I and P0.5 split-CB record-time camera snapshot OK'

    # E2E jitter registration through the layer -> FSR 3.1 on a static high-frequency pattern:
    # (1) constant jitter must produce an unshifted, sharp FSR output matching zero jitter;
    # (2) Halton sequence must produce a sharper / lower-RMSE output than zero jitter (spatial).
    run_hf_fsr() {
        local tag=\$1 jmode=\$2 cap_dir=\$3
        shift 3
        mkdir -p \"\$cap_dir\"
        env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
            -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
            -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u BINE_DRS_HIDE_DESCRIPTOR_HEAP \
            -u BINE_DRS_UI_FRAGMENT_SHADERS \
            \${BINE_SHADER_CATALOG:+BINE_SHADER_CATALOG=\"\$BINE_SHADER_CATALOG\"} \
            \${BINE_SHADER_FRAMES:+BINE_SHADER_FRAMES=\"\$BINE_SHADER_FRAMES\"} \
            HOME='$work/home' XDG_DATA_HOME='$work/data' XDG_RUNTIME_DIR='$work/runtime' \
            DISABLE_MANGOHUD=1 MANGOHUD=0 \
            VK_ADD_IMPLICIT_LAYER_PATH='$work/implicit' \
            BINE_FRAME_PIPELINE_PLUGIN='$out/libbine_upscaler.so' \
            BINE_UPSCALER_BACKEND=fsr3 \
            BINE_SCALE_MODE=drs_viewport \
            BINE_RENDER_SCALE=0.5 \
            BINE_UPSCALER_JITTER_MODE=\"\$jmode\" \
            BINE_FSR_CAPTURE=16 \
            BINE_FSR_CAPTURE_DIR=\"\$cap_dir\" \
            BINE_SHADER_MODS_LOG=\"$work/layer_\${tag}.log\" \
            BINE_MODS_CONFIG_DIR='$work/conf' \
            '$work/test_drs_proj_jitter' \
            '$work/scene.vert.spv' '$work/hf.frag.spv' '$work/fs.vert.spv' '$work/fs.frag.spv' \
            --frames 16 --skip-mem-check --scene-only > \"$work/out_\${tag}.txt\"
    }
    echo 100 > '$work/runtime/bine/jitter_debug'
    run_hf_fsr e2e_zero projection '$work/cap_zero'
    echo 3 > '$work/runtime/bine/jitter_debug'
    run_hf_fsr e2e_const projection '$work/cap_const'
    rm -f '$work/runtime/bine/jitter_debug'
    run_hf_fsr e2e_halton projection '$work/cap_halton'

    python3 - '$work/cap_zero' '$work/cap_const' '$work/cap_halton' <<'PY'
import glob, json, math, os, struct, sys

def load_out(cap_dir):
    dirs = sorted(glob.glob(os.path.join(cap_dir, 'fsr_*')))
    assert len(dirs) >= 12, f'expected >=12 captured frames in {cap_dir}, got {len(dirs)}: {dirs}'
    d = dirs[-1]
    m = json.load(open(os.path.join(d, 'meta.json')))
    w, h = m['display_width'], m['display_height']
    raw = open(os.path.join(d, 'output.raw'), 'rb').read()
    vals = struct.unpack(f'<{len(raw)//2}e', raw)
    # Luminance-like R channel on central crop [160:560, 240:1040]
    img = [[vals[(y * w + x) * 4] for x in range(240, 1040)] for y in range(160, 560)]
    return img, m

def lap_energy(img):
    s = 0.0
    n = 0
    for y in range(1, len(img) - 1):
        row_m, row_0, row_p = img[y - 1], img[y], img[y + 1]
        for x in range(1, len(row_0) - 1):
            l = 4.0 * row_0[x] - row_0[x - 1] - row_0[x + 1] - row_m[x] - row_p[x]
            s += l * l
            n += 1
    return math.sqrt(s / n)

def subpixel_shift_lk(a, b):
    # Estimate shift d = (dx, dy) such that a(p) ≈ b(p - d)
    axx = axy = ayy = bx = by = 0.0
    for y in range(2, len(a) - 2):
        for x in range(2, len(a[0]) - 2):
            gx = 0.5 * (b[y][x + 1] - b[y][x - 1])
            gy = 0.5 * (b[y + 1][x] - b[y - 1][x])
            dt = a[y][x] - b[y][x]
            axx += gx * gx
            axy += gx * gy
            ayy += gy * gy
            bx -= gx * dt
            by -= gy * dt
    det = axx * ayy - axy * axy
    dx = (ayy * bx - axy * by) / det
    dy = (axx * by - axy * bx) / det
    return dx, dy

def make_gt():
    g = []
    for y in range(160, 560):
        py = (((y + 0.5) / 720.0) * 2.0 - 1.0) * 180.0
        row = []
        for x in range(240, 1040):
            px = (((x + 0.5) / 1280.0) * 2.0 - 1.0) * 320.0
            rings = 0.5 + 0.5 * math.sin(math.hypot(px, py) * 1.15)
            grid = 0.5 + 0.5 * math.sin(px * 1.35) * math.cos(py * 1.35)
            row.append(0.1 + 0.8 * (0.6 * rings + 0.4 * grid))
        g.append(row)
    return g

def rmse(a, b):
    s = n = 0
    for y in range(len(a)):
        for x in range(len(a[0])):
            d = a[y][x] - b[y][x]
            s += d * d
            n += 1
    return math.sqrt(s / n)

img_z, mz = load_out(sys.argv[1])
img_c, mc = load_out(sys.argv[2])
img_h, mh = load_out(sys.argv[3])
gt = make_gt()

assert mc['vs_jitter_px'] == mc['fsr_jitter_offset'], f'jitter sign mismatch: {mc}'
dx, dy = subpixel_shift_lk(img_c, gt)
rz, rc, rh = rmse(img_z, gt), rmse(img_c, gt), rmse(img_h, gt)
print(f'e2e_fsr_reg: const_shift_vs_gt=({dx:+.4f},{dy:+.4f})px gt_rmse=(z={rz:.5f}, c={rc:.5f}, h={rh:.5f})')
assert abs(dx) < 0.35 and abs(dy) < 0.35, f'constant jitter shifted FSR output vs GT: ({dx}, {dy})'
assert rc < 0.065, f'constant jitter blurred FSR output: rmse={rc}'
assert rh < rz, f'Halton FSR did not beat zero jitter: rmse={rh} vs {rz}'
PY

    # Regression: a fullscreen pass with depthTestEnable=VK_TRUE + sampled image + VS-interpolated
    # UV must NOT get VS jittered (otherwise sampling a jittered scene target shifts 2x).
    cat > '$work/fs_uv.vert' << 'GLSL'
#version 460
layout(location = 0) out vec2 out_uv;
void main() {
    vec2 pos = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2) * 2.0 - 1.0;
    gl_Position = vec4(pos, 0.0, 1.0);
    out_uv = pos * 0.5 + 0.5;
}
GLSL
    cat > '$work/fs_uv.frag' << 'GLSL'
#version 460
#extension GL_EXT_samplerless_texture_functions : require
layout(set = 2, binding = 0) uniform texture2D scene_tex;
layout(location = 0) in vec2 in_uv;
layout(location = 0) out vec4 out_color;
void main() {
    vec2 ndc = in_uv * 2.0 - 1.0;
    vec4 t = vec4(0.0);
    if (in_uv.x < -10.0) {
        t = texelFetch(scene_tex, ivec2(0), 0);
    }
    out_color = vec4(ndc, t.x * 0.0, 1.0);
}
GLSL
    glslangValidator -V --target-env vulkan1.3 -o '$work/fs_uv.vert.spv' '$work/fs_uv.vert'
    glslangValidator -V --target-env vulkan1.3 -o '$work/fs_uv.frag.spv' '$work/fs_uv.frag'
    mkdir -p '$work/spv_jitter_dump'
    env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
        -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
        -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u BINE_DRS_HIDE_DESCRIPTOR_HEAP \
        -u BINE_DRS_UI_FRAGMENT_SHADERS \
        HOME='$work/home' XDG_DATA_HOME='$work/data' XDG_RUNTIME_DIR='$work/runtime' \
        DISABLE_MANGOHUD=1 MANGOHUD=0 \
        VK_ADD_IMPLICIT_LAYER_PATH='$work/implicit' \
        VK_LAYER_PATH=\"\$vvl_layer_dir\" \
        VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
        BINE_FRAME_PIPELINE_PLUGIN='$out/libbine_upscaler.so' \
        BINE_SCALE_MODE=drs_viewport \
        BINE_RENDER_SCALE=0.5 \
        BINE_UPSCALER_JITTER_MODE=projection \
        BINE_DRS_DUMP_JITTER_SPV='$work/spv_jitter_dump' \
        BINE_SHADER_MODS_LOG='$work/layer_fs_dt.log' \
        BINE_MODS_CONFIG_DIR='$work/conf' \
        '$work/test_drs_proj_jitter' \
        '$work/scene.vert.spv' '$work/scene.frag.spv' '$work/fs_uv.vert.spv' '$work/fs_uv.frag.spv' \
        --fs-depth-test > '$work/out_fs_dt.txt' 2> '$work/vvl_fs_dt.err'
    if grep -qiE 'VUID-|Validation Error' '$work/out_fs_dt.txt' '$work/vvl_fs_dt.err'; then
        echo 'ERROR: Validation errors in fs_depth_test:'
        cat '$work/out_fs_dt.txt' '$work/vvl_fs_dt.err'
        exit 1
    fi
    python3 - '$work/out_fs_dt.txt' '$work/spv_jitter_dump' << 'PY'
import glob, os, re, sys
txt = open(sys.argv[1]).read()
m = re.search(r'recon_px=\(([^,]+),([^,]+),', txt)
assert m, f'missing recon_px: {txt}'
rx, ry = float(m.group(1)), float(m.group(2))
assert abs(rx - 1.0 / 640.0) < 0.0004 and abs(ry - 1.0 / 360.0) < 0.0004, (
    f'fullscreen pass with depthTestEnable=TRUE was VS-jittered! recon_px=({rx}, {ry})'
)
spvs = glob.glob(os.path.join(sys.argv[2], 'drs_patched_heap_vs_jitter_*.spv'))
assert len(spvs) == 1, f'expected exactly 1 VS jitter dump (scene_pipe only), got {spvs}'
print(f'fs_depth_test regression OK: recon_px=({rx:.6f},{ry:.6f}) jitter_dumps={len(spvs)} (0 VUID)')
PY

    # Regression: fullscreen pass with depthAttachmentFormat=D32_SFLOAT, depthWriteEnable=FALSE,
    # depthCompareOp=NOT_EQUAL, sampled image, and OpTypeMatrix in VS must NOT get VS jittered.
    cat > '$work/fs_mat.vert' << 'GLSL'
#version 460
layout(set = 2, binding = 0) uniform Cam { mat4 m; } cam;
layout(location = 0) out vec2 out_uv;
void main() {
    vec2 pos = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2) * 2.0 - 1.0;
    gl_Position = vec4(pos, 0.0, 1.0) + cam.m[0] * 0.0;
    out_uv = pos * 0.5 + 0.5;
}
GLSL
    glslangValidator -V --target-env vulkan1.3 -o '$work/fs_mat.vert.spv' '$work/fs_mat.vert'
    rm -rf '$work/spv_jitter_dump_mat' && mkdir -p '$work/spv_jitter_dump_mat'
    env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
        -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
        -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u BINE_DRS_HIDE_DESCRIPTOR_HEAP \
        -u BINE_DRS_UI_FRAGMENT_SHADERS \
        HOME='$work/home' XDG_DATA_HOME='$work/data' XDG_RUNTIME_DIR='$work/runtime' \
        DISABLE_MANGOHUD=1 MANGOHUD=0 \
        VK_ADD_IMPLICIT_LAYER_PATH='$work/implicit' \
        VK_LAYER_PATH=\"\$vvl_layer_dir\" \
        VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
        BINE_FRAME_PIPELINE_PLUGIN='$out/libbine_upscaler.so' \
        BINE_SCALE_MODE=drs_viewport \
        BINE_RENDER_SCALE=0.5 \
        BINE_UPSCALER_JITTER_MODE=projection \
        BINE_DRS_DUMP_JITTER_SPV='$work/spv_jitter_dump_mat' \
        BINE_SHADER_MODS_LOG='$work/layer_fs_mat.log' \
        BINE_MODS_CONFIG_DIR='$work/conf' \
        '$work/test_drs_proj_jitter' \
        '$work/scene.vert.spv' '$work/scene.frag.spv' '$work/fs_mat.vert.spv' '$work/fs_uv.frag.spv' \
        --fs-depth-att-matrix > '$work/out_fs_mat.txt' 2> '$work/vvl_fs_mat.err'
    if grep -qiE 'VUID-|Validation Error' '$work/out_fs_mat.txt' '$work/vvl_fs_mat.err'; then
        echo 'ERROR: Validation errors in fs_depth_att_matrix:'
        cat '$work/out_fs_mat.txt' '$work/vvl_fs_mat.err'
        exit 1
    fi
    python3 - '$work/out_fs_mat.txt' '$work/spv_jitter_dump_mat' << 'PY'
import glob, os, re, sys
txt = open(sys.argv[1]).read()
m = re.search(r'recon_px=\(([^,]+),([^,]+),', txt)
assert m, f'missing recon_px: {txt}'
rx, ry = float(m.group(1)), float(m.group(2))
assert abs(rx - 1.0 / 640.0) < 0.0004 and abs(ry - 1.0 / 360.0) < 0.0004, (
    f'fullscreen pass with depth_att + matrix was VS-jittered! recon_px=({rx}, {ry})'
)
spvs = glob.glob(os.path.join(sys.argv[2], 'drs_patched_heap_vs_jitter_*.spv'))
assert len(spvs) == 1, f'expected exactly 1 VS jitter dump (scene_pipe only), got {spvs}'
print(f'fs_depth_att_matrix regression OK: recon_px=({rx:.6f},{ry:.6f}) jitter_dumps={len(spvs)} (0 VUID)')
PY

    # 1600-draw CPU cost benchmark (no VVL).
    env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
        -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
        -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u BINE_DRS_HIDE_DESCRIPTOR_HEAP \
        -u BINE_DRS_UI_FRAGMENT_SHADERS \
        HOME='$work/home' XDG_DATA_HOME='$work/data' XDG_RUNTIME_DIR='$work/runtime' \
        DISABLE_MANGOHUD=1 MANGOHUD=0 \
        VK_ADD_IMPLICIT_LAYER_PATH='$work/implicit' \
        BINE_FRAME_PIPELINE_PLUGIN='$out/libbine_upscaler.so' \
        BINE_SCALE_MODE=drs_viewport \
        BINE_RENDER_SCALE=0.5 \
        BINE_UPSCALER_JITTER_MODE=projection \
        BINE_DRS_PROFILE=1 \
        BINE_SHADER_MODS_LOG='$work/layer_bench.log' \
        BINE_MODS_CONFIG_DIR='$work/conf' \
        '$work/test_drs_proj_jitter' \
        '$work/scene.vert.spv' '$work/scene.frag.spv' '$work/fs.vert.spv' '$work/fs.frag.spv' \
        --bench --skip-mem-check > '$work/out_bench.txt'
    cat '$work/out_bench.txt'
    grep 'prof ' '$work/layer_bench.log' || true
"
