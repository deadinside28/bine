#!/usr/bin/env bash
# End-to-end test for stage 6b projection-matrix jitter (`jitter_mode=projection`).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/../../../out/layers}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

cp -r "$out/implicit" "$work/implicit"
mkdir -p "$work/conf" "$work/runtime/bine"
DXVK_VK_INC=/home/deadinside/Games/dxvk-upstream/include/vulkan/include

nix-shell -p gcc glslang spirv-tools vulkan-loader vulkan-validation-layers python3 --run "
    set -euo pipefail
    glslangValidator -V --target-env vulkan1.3 -o '$work/scene.vert.spv' '$here/shaders/proj_jitter_scene.vert' &&
    glslangValidator -V --target-env vulkan1.3 -o '$work/scene.frag.spv' '$here/shaders/proj_jitter_scene.frag' &&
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

    # Runtime jitter_off and drs_force_off must produce 0 shader jitter and no CPU patch.
    touch '$work/runtime/bine/jitter_off'
    run_case joff projection
    rm -f '$work/runtime/bine/jitter_off'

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

# (b) Full-screen reconstruction using shared P matches scene_px.
assert abs(pr_rb[2] - pr_rb[0]) < 2e-5 and abs(pr_rb[3] - pr_rb[1]) < 2e-5, pr_rb

# (c) 6c: shared cam.p patched once per frame, per-object CBVs NOT written!
assert abs(pr_mem[0] - pr_rb[4]) < 1e-5 and abs(pr_mem[1] - pr_rb[5]) < 1e-5, (pr_mem, pr_rb)
assert abs(pr_mem[4]) < 1e-6 and abs(pr_mem[5]) < 1e-6 and abs(pr_mem[6]) < 1e-6, f'per-object CBV modified in 6c: {pr_mem}'
assert abs(pr_mem[2]) < 1e-6, f'invP modified: {pr_mem}'

# 6b fallback (projection_cpu) still patches both cam.p and per-object CBVs.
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
    run_case transposed_pinvp projection '' --transposed-pinvp --frames 3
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
