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

nix-shell -p gcc glslang vulkan-loader vulkan-validation-layers python3 --run "
    set -euo pipefail
    glslangValidator -V --target-env vulkan1.3 -o '$work/scene.vert.spv' '$here/shaders/proj_jitter_scene.vert' &&
    glslangValidator -V --target-env vulkan1.3 -o '$work/scene.frag.spv' '$here/shaders/proj_jitter_scene.frag' &&
    glslangValidator -V --target-env vulkan1.3 -o '$work/fs.vert.spv' '$here/shaders/proj_jitter_fs.vert' &&
    glslangValidator -V --target-env vulkan1.3 -o '$work/fs.frag.spv' '$here/shaders/proj_jitter_fs.frag' &&
    g++ -std=c++20 -O2 -Wall -Wextra -Wno-missing-field-initializers \
        -I'$DXVK_VK_INC' '$here/test_drs_proj_jitter.cpp' -lvulkan -o '$work/test_drs_proj_jitter' &&
    vvl_dir=\$(echo \"\$buildInputs\" | tr ' ' '\n' | grep 'vulkan-validation-layers' | head -1) &&
    vvl_layer_dir=\"\${vvl_dir}/share/vulkan/explicit_layer.d\" &&

    run_case() {
        local tag=\$1 jmode=\$2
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
            BINE_SHADER_MODS_LOG=\"$work/layer_\${tag}.log\" \
            BINE_MODS_CONFIG_DIR='$work/conf' \
            '$work/test_drs_proj_jitter' \
            '$work/scene.vert.spv' '$work/scene.frag.spv' '$work/fs.vert.spv' '$work/fs.frag.spv' \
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

    # Fixed Halton phase 2 for both viewport and projection modes.
    echo 2 > '$work/runtime/bine/jitter_debug'
    run_case vp viewport
    run_case proj projection

    # Runtime jitter_off must leave matrices untouched.
    touch '$work/runtime/bine/jitter_off'
    run_case joff projection
    rm -f '$work/runtime/bine/jitter_off' '$work/runtime/bine/jitter_debug'

    python3 - \"$work/out_vp.txt\" \"$work/out_proj.txt\" \"$work/out_joff.txt\" <<'PY'
import re, sys

def parse(path):
    txt = open(path).read()
    m_mem = re.search(r'mem cam_p_20=([-\d.eE]+) cam_p_21=([-\d.eE]+) cam_invp_20=([-\d.eE]+) cam_v0_00=([-\d.eE]+) obj0_curr_20=([-\d.eE]+) obj0_prev_20=([-\d.eE]+)', txt)
    m_rb = re.search(r'readback scene_px=\(([-\d.eE]+),([-\d.eE]+),[-\d.eE]+,[-\d.eE]+\) recon_px=\(([-\d.eE]+),([-\d.eE]+),([-\d.eE]+),([-\d.eE]+)\)', txt)
    assert m_mem and m_rb, f'parse failed for {path}:\n{txt}'
    return [float(x) for x in m_mem.groups()], [float(x) for x in m_rb.groups()]

vp_mem, vp_rb = parse(sys.argv[1])
pr_mem, pr_rb = parse(sys.argv[2])
jo_mem, jo_rb = parse(sys.argv[3])

# (a) Rasterized geometry shift in projection mode matches viewport mode.
assert abs(pr_rb[0] - vp_rb[0]) < 2e-5 and abs(pr_rb[1] - vp_rb[1]) < 2e-5, (vp_rb, pr_rb)
assert abs(pr_rb[0] - jo_rb[0]) > 1e-4, 'projection jitter did not shift geometry!'

# (b) Full-screen reconstruction using shared P matches scene_px.
assert abs(pr_rb[2] - pr_rb[0]) < 2e-5 and abs(pr_rb[3] - pr_rb[1]) < 2e-5, pr_rb

# (c) Memory patched once per frame: cam.p, obj0.curr_vp, obj0.prev_vp all have exact jx_ndc.
assert abs(pr_mem[0] - pr_rb[4]) < 1e-5 and abs(pr_mem[1] - pr_rb[5]) < 1e-5, (pr_mem, pr_rb)
assert abs(pr_mem[4] - pr_mem[0]) < 1e-6 and abs(pr_mem[5] - pr_mem[0]) < 1e-6, pr_mem
assert abs(pr_mem[2]) < 1e-6, f'invP modified: {pr_mem}'

# (d) jitter_off leaves memory untouched.
assert all(abs(x) < 1e-6 for x in (jo_mem[0], jo_mem[1], jo_mem[4], jo_mem[5])), jo_mem
assert abs(vp_mem[0]) < 1e-6 and abs(vp_mem[1]) < 1e-6, vp_mem

print(f'proj_jitter verify OK: scene_vp=({vp_rb[0]:.6f},{vp_rb[1]:.6f}) scene_proj=({pr_rb[0]:.6f},{pr_rb[1]:.6f}) recon=({pr_rb[2]:.6f},{pr_rb[3]:.6f}) cam_p_20={pr_mem[0]:.6f} (0 VUID)')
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
