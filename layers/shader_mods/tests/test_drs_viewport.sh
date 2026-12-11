#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: MIT
#
# test_drs_viewport.sh [LAYER_DIR]: Wave 5.3 E2E test for universal DRS (`scale_mode=drs_viewport`
# and `scale_mode=swapchain_upscale`) through the real Vulkan loader and VK_LAYER_KHRONOS_validation.
#
#   1. e2e (scale_mode=drs_viewport, render_scale=0.5, 640x360 -> 320x180):
#      - 3D scene pass + post-FX sampling pass (2D UV + textureSize + 3D LUT + 2D shadow Dref) +
#        pre-UI compute post-FX dispatch stay strictly inside (0..320, 0..180); pixels outside
#        (x >= 320 || y >= 180) are untouched.
#      - All DRS-patched SPIR-V modules pass `spirv-val`.
#      - libbine_upscaler.so executes strictly before ui_2d, and upscaled PSNR beats CPU bilinear
#        across all 4 frames (initial, camera cut, stable history, continuous camera pan).
#      - 1-pixel UI lines (x=48, y=48) and HUD in ui_2d match 1:1 native 640x360 with zero blur.
#      - 0 VUID under VK_LAYER_KHRONOS_validation.
#   2. jitter (scale_mode=drs_viewport, render_scale=0.5, jitter_mode=viewport):
#      - Hardware VkViewport.(x,y) on the 3D scene pass carries the exact Halton(2,3) sub-pixel
#        jitter in [-0.5, 0.5] reported in the upscaler contract's jitter_px.
#      - 0 VUID under VK_LAYER_KHRONOS_validation.
#   3. swapchain (scale_mode=swapchain_upscale, render_scale=0.5):
#      - Virtual 320x180 swapchain images -> 640x360 real headless swapchain upscale in
#        vkQueuePresentKHR with 0 VUID under VK_LAYER_KHRONOS_validation.
export BINE_CLEAR_RECT_MAP=1  # synthetic DRS passes: spec-correct clear-rect mapping
set -euo pipefail
mkdir -p /tmp/opencode
here=$(cd "$(dirname "$0")" && pwd)
layer_dir=${1:-$here/../../out/layers}
if [[ ! -f $layer_dir/libbine_upscaler.so ||
      ! -f $layer_dir/implicit/VkLayer_bine_implicit.json ]]; then
    echo "no upscaler build in $layer_dir; run: bash layers/shader_mods/build.sh" >&2
    exit 2
fi
work=$(mktemp -d /tmp/opencode/bine-drs-viewport.XXXXXX)
trap 'if [[ ${KEEP_WORK:-0} = 1 ]]; then echo WORKDIR=$work; else rm -rf "$work"; fi' EXIT
mkdir -p "$work/spv" "$work/home" "$work/data" "$work/conf" "$work/implicit" "$work/dump"
cp "$layer_dir/implicit/VkLayer_bine_implicit.json" "$work/implicit/"
plugin="$layer_dir/libbine_upscaler.so"
client="$work/test_drs_viewport"

nix-shell -p gcc glslang python3 spirv-tools vulkan-headers vulkan-loader vulkan-validation-layers mesa --run "
    glslangValidator -V '$here/shaders/drs_scene.vert' -o '$work/spv/drs_scene.vert.spv' >/dev/null &&
    glslangValidator -V '$here/shaders/drs_scene.frag' -o '$work/spv/drs_scene.frag.spv' >/dev/null &&
    glslangValidator -V '$here/shaders/drs_postfx.frag' -o '$work/spv/drs_postfx.frag.spv' >/dev/null &&
    glslangValidator -V '$here/shaders/drs_compute.comp' -o '$work/spv/drs_compute.comp.spv' >/dev/null &&
    glslangValidator -V '$here/shaders/drs_ui.frag' -o '$work/spv/drs_ui.frag.spv' >/dev/null &&
    glslangValidator -V '$here/shaders/drs_mrt.frag' -o '$work/spv/drs_mrt.frag.spv' >/dev/null &&
    glslangValidator -V '$here/shaders/drs_tonemap.frag' -o '$work/spv/drs_tonemap.frag.spv' >/dev/null &&
    glslangValidator -V '$here/shaders/drs_bloom.frag' -o '$work/spv/drs_bloom.frag.spv' >/dev/null &&
    glslangValidator -V '$here/shaders/drs_alpha.frag' -o '$work/spv/drs_alpha.frag.spv' >/dev/null &&
    glslangValidator -V '$here/shaders/drs_sep_sampler.frag' -o '$work/spv/drs_sep_sampler.frag.spv' >/dev/null &&
    glslangValidator -V '$here/shaders/drs_blend2d.frag' -o '$work/spv/drs_blend2d.frag.spv' >/dev/null &&
    g++ -std=c++20 -O1 -Wall -Wextra -I'$here/../../../include' \
        '$here/test_drs_viewport.cpp' '$here/../drs_spirv.cpp' -lvulkan -o '$client'"

vvl_dir=$(nix-shell -p vulkan-validation-layers --run 'python3 -c "
import os, pathlib
for p in os.environ.get(\"XDG_DATA_DIRS\", \"\").split(\":\") + os.environ.get(\"buildInputs\", \"\").split():
    cand = pathlib.Path(p) / \"share/vulkan/explicit_layer.d\"
    if (cand / \"VkLayer_khronos_validation.json\").is_file():
        print(cand)
        break
    cand2 = pathlib.Path(p) / \"vulkan/explicit_layer.d\"
    if (cand2 / \"VkLayer_khronos_validation.json\").is_file():
        print(cand2)
        break
"')
if [[ -z $vvl_dir || ! -f $vvl_dir/VkLayer_khronos_validation.json ]]; then
    echo "VK_LAYER_KHRONOS_validation manifest not found" >&2
    exit 2
fi

check_no_vuid() {
    local log_file=$1
    local label=$2
    if grep -E "VUID-|Validation Error:|UNASSIGNED-CoreValidation" "$log_file" >&2; then
        echo "test_drs_viewport ($label): validation layer reported VUID error(s)" >&2
        exit 1
    fi
}

# 1. E2E scale_mode=drs_viewport + render_scale=0.5
: > "$work/e2e.jsonl"
cat > "$work/conf/exe_test_drs_viewport.conf" <<CONF
enabled=1
plugin=$plugin
plugin_mode=replace
intercept_roles=upscaler
scenario=synthesized
upscaler_role=synthesized
scale_mode=drs_viewport
render_scale=0.5
camera_ubo=0:5:0
hints=skinning,cel_shading
shader_dump=$work/dump
shader_frames=1:40
shader_catalog=$work/e2e.jsonl
CONF

env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
    -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
    -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u SteamAppId -u SteamGameId \
    -u XDG_CONFIG_HOME -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
    -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG -u BINE_UPSCALER_BACKEND \
    -u BINE_FSR4_ASSETS_DIR -u BINE_CAMERA_UBO -u BINE_UPSCALER_ROLE -u BINE_UPSCALER_JITTER_MODE \
    -u BINE_UPSCALER_HINTS -u BINE_FRAME_SCENARIO_HINT -u BINE_SCALE_MODE -u BINE_RENDER_SCALE \
    HOME="$work/home" XDG_DATA_HOME="$work/data" \
    DISABLE_MANGOHUD=1 MANGOHUD=0 \
    VK_ADD_IMPLICIT_LAYER_PATH="$work/implicit" VK_LAYER_PATH="$vvl_dir" \
    BINE_ENABLE_VALIDATION=1 \
    BINE_MODS_CONFIG_DIR="$work/conf" \
    BINE_SHADER_FRAMES_SWAPCHAIN=last BINE_SHADER_MODS_LOG="$work/layer-e2e.log" \
    "$client" e2e "$work/spv/drs_scene.vert.spv" "$work/spv/drs_scene.frag.spv" \
    "$work/spv/drs_postfx.frag.spv" "$work/spv/drs_compute.comp.spv" \
    "$work/spv/drs_ui.frag.spv" > "$work/e2e.out" 2> "$work/e2e.err"

check_no_vuid "$work/e2e.out" "e2e stdout"
check_no_vuid "$work/e2e.err" "e2e stderr"

# Validate all DRS-patched SPIR-V modules with spirv-val.
patched_count=0
for spv in "$work/dump"/drs_patched_*.spv; do
    if [[ -f $spv ]]; then
        nix-shell -p spirv-tools --run "spirv-val '$spv'"
        patched_count=$((patched_count + 1))
    fi
done
if (( patched_count < 2 )); then
    echo "expected at least 2 DRS-patched SPIR-V modules (postfx frag + compute), got $patched_count" >&2
    exit 1
fi
echo "drs_viewport: spirv-val passed on $patched_count patched SPIR-V modules"

python3 - "$work/e2e.out" "$work/e2e.jsonl" <<'PY'
import json, re, sys
out_path, catalog_path = sys.argv[1:]
text = open(out_path).read()
bounds = re.search(
    r'drs_viewport bounds: scene_subregion=(\w+) compute_subregion=(\w+) hud=(\w+) ui_1px_line=(\w+)',
    text,
)
assert bounds, text
assert bounds.group(1) == 'ok', f'3D scene buffer pixels outside (0..320,0..180) were modified: {text}'
assert bounds.group(2) == 'ok', f'Pre-UI compute buffer pixels outside (0..320,0..180) were modified: {text}'
assert bounds.group(3) == 'ok', f'HUD rectangle altered: {text}'
assert bounds.group(4) == 'ok', f'1-pixel UI lines were blurred or altered: {text}'

f1 = re.search(r'e2e frame1: plugin_psnr=([0-9.]+) bilinear_psnr=([0-9.]+)', text)
f2 = re.search(r'e2e frame2 camera-cut: plugin_psnr=([0-9.]+) bilinear_psnr=([0-9.]+)', text)
f3 = re.search(r'e2e frame3 stable: plugin_psnr=([0-9.]+) bilinear_psnr=([0-9.]+)', text)
f4 = re.search(r'e2e frame4 pan: plugin_psnr=([0-9.]+) bilinear_psnr=([0-9.]+)', text)
assert f1 and f2 and f3 and f4, text
p1, b1 = float(f1.group(1)), float(f1.group(2))
p2, b2 = float(f2.group(1)), float(f2.group(2))
p3, b3 = float(f3.group(1)), float(f3.group(2))
p4, b4 = float(f4.group(1)), float(f4.group(2))
assert p1 > b1 + 0.4 and p1 > 24.0, (p1, b1)
assert p2 > b2 + 0.4, (p2, b2)
assert p3 > b3 + 0.4, (p3, b3)
assert p4 > b4 + 0.4, (p4, b4)
print(f'drs_viewport: frame1 plugin {p1:.3f} dB vs bilinear {b1:.3f} dB')
print(f'drs_viewport: frame2 cut    plugin {p2:.3f} dB vs bilinear {b2:.3f} dB')
print(f'drs_viewport: frame3 stable plugin {p3:.3f} dB vs bilinear {b3:.3f} dB')
print(f'drs_viewport: frame4 pan    plugin {p4:.3f} dB vs bilinear {b4:.3f} dB')

contracts = []
for line in open(catalog_path):
    line = line.strip()
    if not line:
        continue
    rec = json.loads(line)
    if rec.get('type') == 'frame_contract':
        contracts.append(rec)

pre_ui = [c for c in contracts
          if c.get('scale_mode') == 'drs_viewport'
          and c.get('drs_insertion') == 'before_ui_2d'
          and c.get('active_role') == 1
          and c.get('plugin_status') == 'executed']
assert len(pre_ui) >= 4, contracts
for c in pre_ui:
    assert c.get('render_extent') == [320, 180], c
    assert c.get('display_extent') == [640, 360], c
    assert c.get('drs_active') is True, c
    assert int(c.get('drs_patched_shaders', 0)) >= 2, c
    assert int(c.get('drs_passes', 0)) >= 2, c
    assert c.get('camera_quality') == 'exact', c

# Verify that after the pre-UI upscaler executes, ui_2d runs at 1:1 native [640, 360] with DRS off.
first_upscale_idx = min(i for i, c in enumerate(contracts) if c.get('drs_insertion') == 'before_ui_2d')
post_ui = [c for c in contracts[first_upscale_idx + 1:]
           if c.get('frame') == contracts[first_upscale_idx].get('frame')
           and c.get('kind') == 'graphics']
assert post_ui, contracts
for c in post_ui:
    assert c.get('render_extent') == [640, 360], c
    assert c.get('display_extent') == [640, 360], c
    assert c.get('drs_active') is False, c
print('drs_viewport: pre-UI insertion, 1:1 native ui_2d and 0 VUID OK')
PY

# 2. Halton(2,3) viewport jitter injection (jitter_mode=viewport)
: > "$work/jitter.jsonl"
cat > "$work/conf/exe_test_drs_viewport.conf" <<CONF
enabled=1
plugin=$plugin
plugin_mode=replace
intercept_roles=upscaler
scenario=synthesized
upscaler_role=synthesized
scale_mode=drs_viewport
render_scale=0.5
jitter_mode=viewport
camera_ubo=0:5:0
shader_frames=1:40
shader_catalog=$work/jitter.jsonl
CONF

env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
    -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
    -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u SteamAppId -u SteamGameId \
    -u XDG_CONFIG_HOME -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
    -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG -u BINE_UPSCALER_BACKEND \
    -u BINE_FSR4_ASSETS_DIR -u BINE_CAMERA_UBO -u BINE_UPSCALER_ROLE -u BINE_UPSCALER_JITTER_MODE \
    -u BINE_UPSCALER_HINTS -u BINE_FRAME_SCENARIO_HINT -u BINE_SCALE_MODE -u BINE_RENDER_SCALE \
    HOME="$work/home" XDG_DATA_HOME="$work/data" \
    DISABLE_MANGOHUD=1 MANGOHUD=0 \
    VK_ADD_IMPLICIT_LAYER_PATH="$work/implicit" VK_LAYER_PATH="$vvl_dir" \
    BINE_ENABLE_VALIDATION=1 \
    BINE_MODS_CONFIG_DIR="$work/conf" \
    BINE_SHADER_FRAMES_SWAPCHAIN=last BINE_SHADER_MODS_LOG="$work/layer-jitter.log" \
    "$client" jitter "$work/spv/drs_scene.vert.spv" "$work/spv/drs_scene.frag.spv" \
    "$work/spv/drs_postfx.frag.spv" "$work/spv/drs_compute.comp.spv" \
    "$work/spv/drs_ui.frag.spv" > "$work/jitter.out" 2> "$work/jitter.err"

check_no_vuid "$work/jitter.out" "jitter stdout"
check_no_vuid "$work/jitter.err" "jitter stderr"

python3 - "$work/jitter.out" "$work/jitter.jsonl" <<'PY'
import json, re, sys
out_text = open(sys.argv[1]).read()
pat = r'jitter frame%d: vp_jitter=([-0-9.]+),([-0-9.]+) nodepth=([-0-9.]+),([-0-9.]+) alt_depth=([-0-9.]+),([-0-9.]+) alt_nodepth=([-0-9.]+),([-0-9.]+)'
m1 = re.search(pat % 1, out_text)
m2 = re.search(pat % 2, out_text)
assert m1 and m2, out_text
vp1 = (float(m1.group(1)), float(m1.group(2)))
vp2 = (float(m2.group(1)), float(m2.group(2)))
for m, vp in ((m1, vp1), (m2, vp2)):
    nd1 = (float(m.group(3)), float(m.group(4)))
    d2 = (float(m.group(5)), float(m.group(6)))
    nd2 = (float(m.group(7)), float(m.group(8)))
    assert abs(nd1[0]) < 1e-3 and abs(nd1[1]) < 1e-3, ('depth_test_off draw1 got jittered', nd1)
    assert abs(d2[0] - vp[0]) < 1e-3 and abs(d2[1] - vp[1]) < 1e-3, ('alternating depth draw2 mismatch', d2, vp)
    assert abs(nd2[0]) < 1e-3 and abs(nd2[1]) < 1e-3, ('alternating depth_test_off draw3 got jittered', nd2)
assert -0.5 <= vp1[0] <= 0.5 and -0.5 <= vp1[1] <= 0.5, vp1
assert -0.5 <= vp2[0] <= 0.5 and -0.5 <= vp2[1] <= 0.5, vp2
assert (abs(vp1[0]) > 1e-3 or abs(vp1[1]) > 1e-3), vp1
assert (abs(vp1[0] - vp2[0]) > 1e-3 or abs(vp1[1] - vp2[1]) > 1e-3), (vp1, vp2)

pre_ui = []
for line in open(sys.argv[2]):
    line = line.strip()
    if not line:
        continue
    rec = json.loads(line)
    if rec.get('type') == 'frame_contract' and rec.get('drs_insertion') == 'before_ui_2d':
        pre_ui.append(rec)
assert len(pre_ui) >= 2, pre_ui
c1_jitter = pre_ui[0].get('jitter_px', [0.0, 0.0])
c2_jitter = pre_ui[1].get('jitter_px', [0.0, 0.0])
# The contract reports the jitter as the geometry offset itself (FSR 3.1 convention, ffb20cbe).

assert abs(vp1[0] - c1_jitter[0]) < 5e-3 and abs(vp1[1] - c1_jitter[1]) < 5e-3, (vp1, c1_jitter)
assert abs(vp2[0] - c2_jitter[0]) < 5e-3 and abs(vp2[1] - c2_jitter[1]) < 5e-3, (vp2, c2_jitter)
print(f'drs_viewport: Halton(2,3) viewport jitter frame1={vp1} frame2={vp2} (depth_test_off=0, alternating OK) matches contract OK')
PY

# 3. Smoke test of scale_mode=swapchain_upscale + render_scale=0.5
: > "$work/swapchain.jsonl"
cat > "$work/conf/exe_test_drs_viewport.conf" <<CONF
enabled=1
scale_mode=swapchain_upscale
render_scale=0.5
shader_frames=1:10
shader_catalog=$work/swapchain.jsonl
CONF

env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
    -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
    -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u SteamAppId -u SteamGameId \
    -u XDG_CONFIG_HOME -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
    -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG -u BINE_UPSCALER_BACKEND \
    -u BINE_FSR4_ASSETS_DIR -u BINE_CAMERA_UBO -u BINE_UPSCALER_ROLE -u BINE_UPSCALER_JITTER_MODE \
    -u BINE_UPSCALER_HINTS -u BINE_FRAME_SCENARIO_HINT -u BINE_SCALE_MODE -u BINE_RENDER_SCALE \
    HOME="$work/home" XDG_DATA_HOME="$work/data" \
    DISABLE_MANGOHUD=1 MANGOHUD=0 \
    VK_ADD_IMPLICIT_LAYER_PATH="$work/implicit" VK_LAYER_PATH="$vvl_dir" \
    BINE_ENABLE_VALIDATION=1 \
    BINE_MODS_CONFIG_DIR="$work/conf" \
    BINE_SHADER_MODS_LOG="$work/layer-swapchain.log" \
    "$client" swapchain "$work/spv/drs_scene.vert.spv" "$work/spv/drs_scene.frag.spv" \
    "$work/spv/drs_postfx.frag.spv" "$work/spv/drs_compute.comp.spv" \
    "$work/spv/drs_ui.frag.spv" > "$work/swapchain.out" 2> "$work/swapchain.err"

check_no_vuid "$work/swapchain.out" "swapchain stdout"
check_no_vuid "$work/swapchain.err" "swapchain stderr"
grep -q "swapchain_upscale: presented 2 frames (320x180 -> 640x360) OK" "$work/swapchain.out"

python3 - "$work/swapchain.jsonl" <<'PY'
import json, sys
contracts = []
for line in open(sys.argv[1]):
    line = line.strip()
    if not line:
        continue
    rec = json.loads(line)
    if rec.get('type') == 'frame_contract':
        contracts.append(rec)
sc_contracts = [c for c in contracts
                if c.get('scale_mode') == 'swapchain_upscale'
                and c.get('render_extent') == [320, 180]
                and c.get('display_extent') == [640, 360]]
assert sc_contracts, contracts
print('swapchain_upscale: virtual 320x180 -> real 640x360 swapchain contract and 0 VUID OK')
PY

# 4. Edge cases: multi-frame-in-flight, letterbox 1920x1080 in 2560x1080 swapchain,
#    VK_FORMAT_D32_SFLOAT_S8_UINT + vkCmdBeginRendering + TRANSIENT_ATTACHMENT_BIT +
#    DXVK negative viewport height (-1080) + WithCount->static pipeline + HDR LOAD_OP_LOAD +
#    f16 sample coordinates in drs_spirv + spirv-val.
: > "$work/edge.jsonl"
cat > "$work/conf/exe_test_drs_viewport.conf" <<CONF
enabled=1
plugin=$plugin
plugin_mode=replace
intercept_roles=upscaler
scenario=synthesized
upscaler_role=synthesized
scale_mode=drs_viewport
render_scale=0.5
camera_ubo=0:5:0
shader_dump=$work/dump
shader_frames=1:1
shader_catalog=$work/edge.jsonl
CONF

env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
    -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
    -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u SteamAppId -u SteamGameId \
    -u XDG_CONFIG_HOME -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
    -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG -u BINE_UPSCALER_BACKEND \
    -u BINE_FSR4_ASSETS_DIR -u BINE_CAMERA_UBO -u BINE_UPSCALER_ROLE -u BINE_UPSCALER_JITTER_MODE \
    -u BINE_UPSCALER_HINTS -u BINE_FRAME_SCENARIO_HINT -u BINE_SCALE_MODE -u BINE_RENDER_SCALE \
    HOME="$work/home" XDG_DATA_HOME="$work/data" \
    DISABLE_MANGOHUD=1 MANGOHUD=0 \
    VK_ADD_IMPLICIT_LAYER_PATH="$work/implicit" VK_LAYER_PATH="$vvl_dir" \
    BINE_ENABLE_VALIDATION=1 \
    BINE_F16_DUMP_DIR="$work/dump" \
    BINE_MODS_CONFIG_DIR="$work/conf" \
    BINE_SHADER_MODS_LOG="$work/layer-edge.log" \
    "$client" edge "$work/spv/drs_scene.vert.spv" "$work/spv/drs_scene.frag.spv" \
    "$work/spv/drs_postfx.frag.spv" "$work/spv/drs_compute.comp.spv" \
    "$work/spv/drs_ui.frag.spv" > "$work/edge.out" 2> "$work/edge.err"

check_no_vuid "$work/edge.out" "edge stdout"
check_no_vuid "$work/edge.err" "edge stderr"
grep -q "drs_viewport edge: multi-frame-in-flight + letterbox 1920x1080 in 2560x1080" "$work/edge.out"

if [[ ! -f $work/dump/drs_patched_f16_coord.spv ]]; then
    echo "expected drs_patched_f16_coord.spv in $work/dump" >&2
    exit 1
fi
nix-shell -p spirv-tools --run "spirv-val '$work/dump/drs_patched_f16_coord.spv'"
echo "drs_viewport: spirv-val passed on f16-coordinate patched SPIR-V module"

python3 - "$work/edge.jsonl" <<'PY'
import json, sys
contracts = []
for line in open(sys.argv[1]):
    line = line.strip()
    if not line:
        continue
    rec = json.loads(line)
    if rec.get('type') == 'frame_contract':
        contracts.append(rec)
# shader_frames=1:1 restricts frame_contract JSONL output to frame 1 only (while frame 2 still
# executes DRS and pre-UI upscale on the GPU, verified by f1_scene_ok and f1_upscaled_ok above).
assert contracts and all(c.get('frame') == 1 for c in contracts), contracts
pre_ui = [c for c in contracts
          if c.get('scale_mode') == 'drs_viewport'
          and c.get('drs_insertion') == 'before_ui_2d'
          and c.get('active_role') == 1
          and c.get('plugin_status') == 'executed'
          and c.get('render_extent') == [960, 540]
          and c.get('display_extent') == [1920, 1080]]
assert len(pre_ui) == 1, contracts
# neg_static_pipe and hdr_load_pipe share the same postfx_frag VkShaderModule (1 cached patch).
# The ui_frag pipeline is no longer patched: shader variants are created lazily from the DRS
# bindings a draw actually samples, and a ui_2d pass never samples a DRS image.
assert int(pre_ui[0].get('drs_patched_shaders', 0)) == 1, pre_ui[0]
print('drs_viewport: edge cases (multi-frame-in-flight, letterbox 960x540->1920x1080, D32S8, BeginRendering, Y-flip, WithCount, f16, module cache) and 0 VUID OK')
PY

# 5. Wave 5.3c Metaphor fixes:
#    (a) Depth-only Z-prepass + HDR color+depth (depth_load=LOAD, VK_COMPARE_OP_EQUAL)
#    (b) Spatial compute upscale in libbine_upscaler.so without camera_ubo and without 2D MVs
#    (c) Cross-CB (3D DRS scene in cb1, ui_2d + post-UI in cb2) + oversized 1280x720 rejection
#    (d) shader_frames=2:2 window (4 frames presented, only frames 2 and 3 in JSONL)
#    (e) SPIR-V module cache (3 pipelines with postfx_frag -> patched once); the UI pass never
#        samples a DRS image, so its shader gets no variant -> drs_patched_shaders == 1.
: > "$work/metaphor.jsonl"
cat > "$work/conf/exe_test_drs_viewport.conf" <<CONF
enabled=1
plugin=$plugin
plugin_mode=replace
intercept_roles=upscaler
scenario=synthesized
upscaler_role=synthesized
scale_mode=drs_viewport
render_scale=0.5
shader_frames=2:2
shader_catalog=$work/metaphor.jsonl
CONF

env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
    -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
    -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u SteamAppId -u SteamGameId \
    -u XDG_CONFIG_HOME -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
    -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG -u BINE_UPSCALER_BACKEND \
    -u BINE_FSR4_ASSETS_DIR -u BINE_CAMERA_UBO -u BINE_UPSCALER_ROLE -u BINE_UPSCALER_JITTER_MODE \
    -u BINE_UPSCALER_HINTS -u BINE_FRAME_SCENARIO_HINT -u BINE_SCALE_MODE -u BINE_RENDER_SCALE \
    HOME="$work/home" XDG_DATA_HOME="$work/data" \
    DISABLE_MANGOHUD=1 MANGOHUD=0 \
    VK_ADD_IMPLICIT_LAYER_PATH="$work/implicit" VK_LAYER_PATH="$vvl_dir" \
    BINE_ENABLE_VALIDATION=1 \
    BINE_MODS_CONFIG_DIR="$work/conf" \
    BINE_SHADER_MODS_LOG="$work/layer-metaphor.log" \
    "$client" metaphor "$work/spv/drs_scene.vert.spv" "$work/spv/drs_scene.frag.spv" \
    "$work/spv/drs_postfx.frag.spv" "$work/spv/drs_compute.comp.spv" \
    "$work/spv/drs_ui.frag.spv" > "$work/metaphor.out" 2> "$work/metaphor.err"

check_no_vuid "$work/metaphor.out" "metaphor stdout"
check_no_vuid "$work/metaphor.err" "metaphor stderr"

python3 - "$work/metaphor.out" "$work/metaphor.jsonl" <<'PY'
import json, re, sys
out_text = open(sys.argv[1]).read()
m = re.search(
    r'drs_viewport metaphor: zprepass_equal=(\w+) oversized_skip=(\w+) hud=(\w+) ui_1px_line=(\w+) spatial_psnr=([0-9.]+) bilinear_psnr=([0-9.]+)',
    out_text,
)
assert m, out_text
assert m.group(1) == 'ok', f'Z-prepass + HDR depth_load=LOAD VK_COMPARE_OP_EQUAL failed: {out_text}'
assert m.group(2) == 'ok', f'Oversized 1280x720 target was erroneously scaled by DRS: {out_text}'
assert m.group(3) == 'ok', f'HUD altered in cross-CB metaphor mode: {out_text}'
assert m.group(4) == 'ok', f'1px UI line altered in cross-CB metaphor mode: {out_text}'
spatial_psnr, bilinear_psnr = float(m.group(5)), float(m.group(6))
assert spatial_psnr > bilinear_psnr + 0.4 and spatial_psnr > 24.0, (spatial_psnr, bilinear_psnr)
print(f'drs_viewport metaphor: spatial upscale {spatial_psnr:.3f} dB vs bilinear {bilinear_psnr:.3f} dB')

contracts = []
frames_seen = set()
for line in open(sys.argv[2]):
    line = line.strip()
    if not line:
        continue
    rec = json.loads(line)
    if rec.get('type') == 'frame_contract':
        contracts.append(rec)
        frames_seen.add(rec.get('frame'))

# (d) shader_frames=2:2 over 4 presented frames -> only frames 2 and 3 may appear in frame_contract!
assert frames_seen == {2, 3}, f'expected frame_contract only for frames {{2, 3}}, got {frames_seen}'

for f in (2, 3):
    f_contracts = [c for c in contracts if c.get('frame') == f]
    pre_ui = [c for c in f_contracts if c.get('drs_insertion') == 'before_ui_2d']
    # (c) Cross-CB: pre-UI upscale must trigger exactly 1 time per frame before ui_2d in cb2!
    assert len(pre_ui) == 1, f_contracts
    u = pre_ui[0]
    # (b) No camera_ubo and no 2D motion vectors -> spatial compute upscale returns EXECUTED!
    assert u.get('plugin_status') == 'executed', u
    assert u.get('camera_quality') == 'missing', u
    assert u.get('render_extent') == [320, 180], u
    assert u.get('display_extent') == [640, 360], u
    assert u.get('drs_active') is True, u
    # (a) Z-prepass + HDR color+depth + post-FX = 3 DRS passes in cb1
    assert int(u.get('drs_passes', 0)) == 3, u
    # (e) 3 pipelines sharing postfx_frag -> cached and patched once. The UI pipeline never samples
    # a DRS image, so it contributes no patched module under per-binding variants.
    assert int(u.get('drs_patched_shaders', 0)) == 1, u

    # Post-UI passes in cb2 must have DRS off (1:1 native [640, 360]).
    u_idx = f_contracts.index(u)
    post_ui = [c for c in f_contracts[u_idx + 1:] if c.get('kind') == 'graphics']
    assert len(post_ui) >= 2, f_contracts
    for c in post_ui:
        assert c.get('drs_active') is False, c
        assert c.get('render_extent') == [640, 360], c
        assert c.get('display_extent') == [640, 360], c

print('drs_viewport metaphor: Z-prepass, spatial upscale EXECUTED, cross-CB, oversized skip, shader_frames=2:2, module cache and 0 VUID OK')
PY

# 6. Safety vkCmdBlitImage fallback in TryRunSynthesizedUpscalerBeforeUi when the plugin returns
#    FALLBACK_NATIVE before recording any command (BINE_UPSCALER_TEST_FORCE_FALLBACK test hook).
#    Unlike plugin_mode=observe this isolates the blit path: no spatial_upscale compute may run.
cat > "$work/conf/exe_test_drs_viewport.conf" <<CONF
enabled=1
plugin=$plugin
plugin_mode=replace
intercept_roles=upscaler
scenario=synthesized
upscaler_role=synthesized
scale_mode=drs_viewport
render_scale=0.5
CONF

env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
    -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
    -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u SteamAppId -u SteamGameId \
    -u XDG_CONFIG_HOME -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
    -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG -u BINE_UPSCALER_BACKEND \
    -u BINE_FSR4_ASSETS_DIR -u BINE_CAMERA_UBO -u BINE_UPSCALER_ROLE -u BINE_UPSCALER_JITTER_MODE \
    -u BINE_UPSCALER_HINTS -u BINE_FRAME_SCENARIO_HINT -u BINE_SCALE_MODE -u BINE_RENDER_SCALE \
    HOME="$work/home" XDG_DATA_HOME="$work/data" \
    DISABLE_MANGOHUD=1 MANGOHUD=0 \
    VK_ADD_IMPLICIT_LAYER_PATH="$work/implicit" VK_LAYER_PATH="$vvl_dir" \
    BINE_ENABLE_VALIDATION=1 \
    BINE_UPSCALER_TEST_FORCE_FALLBACK=1 \
    BINE_MODS_CONFIG_DIR="$work/conf" \
    BINE_SHADER_MODS_LOG="$work/layer-blit-fallback.log" \
    "$client" metaphor "$work/spv/drs_scene.vert.spv" "$work/spv/drs_scene.frag.spv" \
    "$work/spv/drs_postfx.frag.spv" "$work/spv/drs_compute.comp.spv" \
    "$work/spv/drs_ui.frag.spv" > "$work/blit-fallback.out" 2> "$work/blit-fallback.err"

check_no_vuid "$work/blit-fallback.out" "blit-fallback stdout"
check_no_vuid "$work/blit-fallback.err" "blit-fallback stderr"
grep -q "fallback linear blit executed" "$work/layer-blit-fallback.log"
if grep -q "upscaler executed" "$work/layer-blit-fallback.log"; then
    echo "blit-fallback: plugin recorded an upscale before the blit fallback" >&2
    exit 1
fi
python3 - "$work/blit-fallback.out" <<'PY'
import re, sys
text = open(sys.argv[1]).read()
m = re.search(
    r'drs_viewport metaphor: zprepass_equal=ok oversized_skip=ok hud=ok ui_1px_line=ok spatial_psnr=([0-9.]+) bilinear_psnr=([0-9.]+)',
    text,
)
assert m, text
blit_psnr = float(m.group(1))
assert blit_psnr > 23.0, (blit_psnr, text)
print(f'drs_viewport: true FALLBACK_NATIVE vkCmdBlitImage fallback ({blit_psnr:.3f} dB) and 0 VUID OK')
PY

# 7. Pass-extent predicate: 1280x720 3D scene inside a 1920x1080 display (the live Metaphor
#    capture) must be selected for DRS compression; shadow maps, probes and oversized buffers must
#    not. Pure unit test, no Vulkan device needed.
"$client" target "$work/spv/drs_scene.vert.spv" "$work/spv/drs_scene.frag.spv" \
    "$work/spv/drs_postfx.frag.spv" "$work/spv/drs_compute.comp.spv" \
    "$work/spv/drs_ui.frag.spv" > "$work/target.out" 2> "$work/target.err"
grep -q "scene-sized 1280x720 in 1920x1080" "$work/target.out"

# 8. Synthetic DXVK-shaped regression scenarios (no game-specific code): multi-submit frame,
#    MRT G-buffer + separate tonemap, half-resolution bloom reading the DRS scene, a material
#    shader with a DRS image + an ordinary alpha mask, and a blended no-depth-write pass in the
#    middle of the 3D scene. Contracts must show exactly one pre-UI insertion per frame with the
#    expected DRS pass count, and the pixel probes prove per-binding UV scaling.
: > "$work/synthetic.jsonl"
cat > "$work/conf/exe_test_drs_viewport.conf" <<CONF
enabled=1
plugin=$plugin
plugin_mode=replace
intercept_roles=upscaler
scenario=synthesized
upscaler_role=synthesized
scale_mode=drs_viewport
render_scale=0.5
shader_frames=1:40
shader_catalog=$work/synthetic.jsonl
CONF

env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
    -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
    -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u SteamAppId -u SteamGameId \
    -u XDG_CONFIG_HOME -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
    -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG -u BINE_UPSCALER_BACKEND \
    -u BINE_FSR4_ASSETS_DIR -u BINE_CAMERA_UBO -u BINE_UPSCALER_ROLE -u BINE_UPSCALER_JITTER_MODE \
    -u BINE_UPSCALER_HINTS -u BINE_FRAME_SCENARIO_HINT -u BINE_SCALE_MODE -u BINE_RENDER_SCALE \
    HOME="$work/home" XDG_DATA_HOME="$work/data" \
    DISABLE_MANGOHUD=1 MANGOHUD=0 \
    VK_ADD_IMPLICIT_LAYER_PATH="$work/implicit" VK_LAYER_PATH="$vvl_dir" \
    BINE_ENABLE_VALIDATION=1 \
    BINE_MODS_CONFIG_DIR="$work/conf" \
    BINE_SHADER_MODS_LOG="$work/layer-synthetic.log" \
    "$client" synthetic "$work/spv/drs_scene.vert.spv" "$work/spv/drs_scene.frag.spv" \
    "$work/spv/drs_mrt.frag.spv" "$work/spv/drs_tonemap.frag.spv" \
    "$work/spv/drs_bloom.frag.spv" "$work/spv/drs_alpha.frag.spv" \
    "$work/spv/drs_blend2d.frag.spv" "$work/spv/drs_ui.frag.spv" \
    > "$work/synthetic.out" 2> "$work/synthetic.err"

check_no_vuid "$work/synthetic.out" "synthetic stdout"
check_no_vuid "$work/synthetic.err" "synthetic stderr"
grep -q "pre-UI upscale skipped at an MRT boundary" "$work/layer-synthetic.log"
# The alpha pass pushes both descriptors through an update template; if the layer cannot
# attribute that path it falls back to scaling every 2D sample (and the alpha mask check fails).
if grep -q "no tracked image descriptors" "$work/layer-synthetic.log"; then
    echo "test_drs_viewport: push-descriptor template was not attributed" >&2
    exit 1
fi

python3 - "$work/synthetic.out" "$work/synthetic.jsonl" <<'PY'
import json, re, sys
text = open(sys.argv[1]).read()
m = re.search(
    r'drs_viewport synthetic: multi_submit=(\w+) mrt_tonemap=(\w+) bloom=(\w+) '
    r'alpha_mask=(\w+) blended_mid3d=(\w+) mrt_boundary=(\w+) ui_after_mrt=(\w+) '
    r'ui_1px=(\w+) push_template=(\w+)',
    text,
)
assert m, text
for name, value in zip(('multi_submit', 'mrt_tonemap', 'bloom', 'alpha_mask', 'blended_mid3d',
                        'mrt_boundary', 'ui_after_mrt', 'ui_1px'), m.groups()[:8]):
    assert value == 'ok', f'{name}: {text}'
assert m.group(9) in ('ok', 'skip'), text

contracts = []
for line in open(sys.argv[2]):
    line = line.strip()
    if line:
        rec = json.loads(line)
        if rec.get('type') == 'frame_contract':
            contracts.append(rec)
frames = {}
for c in contracts:
    frames.setdefault(c.get('frame'), []).append(c)
# Present 1 is the first captured frame (shader_frames=1:40): frames 1..5.
assert set(frames) == {1, 2, 3, 4, 5}, f'expected frames 1..5, got {sorted(frames)}'
# One pre-UI insertion per frame: a second one means a false boundary or a multi-submit reset.
expected_passes = {1: 1, 2: 2, 3: 1, 4: 3}
for frame, passes in expected_passes.items():
    pre_ui = [c for c in frames[frame] if c.get('drs_insertion') == 'before_ui_2d']
    assert len(pre_ui) == 1, f'frame {frame}: {frames[frame]}'
    u = pre_ui[0]
    assert u.get('render_extent') == [320, 180], u
    assert u.get('display_extent') == [640, 360], u
    assert u.get('drs_active') is True, u
    assert int(u.get('drs_passes', 0)) == passes, f'frame {frame}: {u}'
    # Nothing after the pre-UI insertion may re-enter DRS: that is the false "next frame" reset.
    later = frames[frame][frames[frame].index(u) + 1:]
    for c in later:
        assert c.get('drs_active') is False, f'frame {frame}: DRS re-entered after pre-UI: {c}'
# MRT boundary: the scene and the G-buffer are compressed, but the stale single-target colour
# must not become an in-place upscale source before ui_2d.
assert not [c for c in frames[5] if c.get('drs_insertion') == 'before_ui_2d'], frames[5]
mrt_ui = [c for c in frames[5] if c.get('kind') == 'graphics']
assert len(mrt_ui) == 3, frames[5]
mrt_gbuffer = [c for c in frames[5] if c.get('role') == 'gbuffer']
assert len(mrt_gbuffer) == 1 and int(mrt_gbuffer[0].get('drs_passes', 0)) == 2, frames[5]
# Multi-submit: the late 3D pass of the same frame must stay 1:1 display-sized.
late = [c for c in frames[1]
        if c.get('kind') == 'graphics' and c.get('drs_active') is False
        and c.get('render_extent') == [640, 360]]
assert late, f'multi-submit late pass was compressed: {frames[1]}'
# Blended no-depth-write pass mid-3D: it carries a secondary ui_2d guess but stays a DRS pass and
# the second 3D pass after it is still compressed (drs_passes == 3 before the boundary).
blended = [c for c in frames[4] if c.get('kind') == 'graphics'
           and any(r.get('role') == 'ui_2d' for r in c.get('roles', []))]
assert blended and blended[0].get('drs_active') is True, f'blended pass left DRS: {frames[4]}'
print('drs_viewport synthetic: multi-submit, MRT+tonemap, half-res bloom, alpha mask, blended '
      'mid-3D, MRT boundary skip, 1px UI and 0 VUID OK')
PY

# 8. DXVK generic fixes regression (depth=1 ui_2d mid-3D after MRT, negative viewport height,
#    VK_EXT_graphics_pipeline_library + LUT unscaled, bine_upscaler pre-UI executed).
: > "$work/dxvk_generic.jsonl"
cat > "$work/conf/exe_test_drs_viewport.conf" <<CONF
enabled=1
plugin=$plugin
plugin_mode=replace
intercept_roles=upscaler
upscaler_role=synthesized
scale_mode=drs_viewport
render_scale=0.5
shader_frames=1:40
shader_catalog=$work/dxvk_generic.jsonl
CONF

env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
    -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
    -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u SteamAppId -u SteamGameId \
    -u XDG_CONFIG_HOME -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
    -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG -u BINE_UPSCALER_BACKEND \
    -u BINE_FSR4_ASSETS_DIR -u BINE_CAMERA_UBO -u BINE_UPSCALER_ROLE -u BINE_UPSCALER_JITTER_MODE \
    -u BINE_UPSCALER_HINTS -u BINE_FRAME_SCENARIO_HINT -u BINE_SCALE_MODE -u BINE_RENDER_SCALE \
    HOME="$work/home" XDG_DATA_HOME="$work/data" \
    DISABLE_MANGOHUD=1 MANGOHUD=0 \
    VK_ADD_IMPLICIT_LAYER_PATH="$work/implicit" VK_LAYER_PATH="$vvl_dir" \
    BINE_ENABLE_VALIDATION=1 \
    BINE_MODS_CONFIG_DIR="$work/conf" \
    BINE_SHADER_FRAMES_SWAPCHAIN=last BINE_SHADER_MODS_LOG="$work/layer-dxvk-generic.log" \
    "$client" dxvk_generic "$work/spv/drs_scene.vert.spv" "$work/spv/drs_scene.frag.spv" \
    "$work/spv/drs_mrt.frag.spv" "$work/spv/drs_tonemap.frag.spv" \
    "$work/spv/drs_alpha.frag.spv" "$work/spv/drs_blend2d.frag.spv" \
    "$work/spv/drs_ui.frag.spv" "$work/spv/drs_sep_sampler.frag.spv" > "$work/dxvk_generic.out" 2> "$work/dxvk_generic.err"

check_no_vuid "$work/dxvk_generic.out" "dxvk_generic stdout"
check_no_vuid "$work/dxvk_generic.err" "dxvk_generic stderr"
if grep -q "output is not display-sized" "$work/layer-dxvk-generic.log"; then
    echo "test_drs_viewport: bine_upscaler hit output is not display-sized" >&2
    exit 1
fi
if grep -q "falling back to scaling every eligible 2D sample" "$work/layer-dxvk-generic.log"; then
    echo "test_drs_viewport: unsafe all-bindings fallback still active" >&2
    exit 1
fi
python3 - "$work/dxvk_generic.out" "$work/dxvk_generic.jsonl" <<'PY'
import json, re, sys
out = open(sys.argv[1]).read()
m = re.search(r'drs_viewport dxvk_generic: neg_vp=(\w+) mid3d_depth_mrt=(\w+) gpl_lut=(\w+) m5_push_tmpl=(\w+)', out)
assert m, out
assert m.group(1) == 'ok' and m.group(2) == 'ok', out
assert m.group(3) in ('ok', 'skip'), out
assert m.group(4) in ('ok', 'skip'), out
contracts = [json.loads(line) for line in open(sys.argv[2]) if line.strip()]
pre_ui = [c for c in contracts if c.get('type') == 'frame_contract' and c.get('drs_insertion') == 'before_ui_2d']
assert len(pre_ui) == 1, contracts
assert pre_ui[0].get('plugin_status') == 'executed' and pre_ui[0].get('replace') is True, pre_ui[0]
print(f'drs_viewport dxvk_generic: neg_vp=ok mid3d_depth_mrt=ok gpl_lut={m.group(3)} m5_push_tmpl={m.group(4)} pre_ui=executed and 0 VUID OK')
PY

# 9. Fail-safe DRS verdict (F1-F5) + VK_EXT_descriptor_heap hiding.
cat > "$work/conf/exe_test_drs_viewport.conf" <<CONF
enabled=1
plugin=$plugin
plugin_mode=replace
intercept_roles=upscaler
upscaler_role=synthesized
scale_mode=drs_viewport
render_scale=0.5
CONF

env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
    -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
    -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u SteamAppId -u SteamGameId \
    -u XDG_CONFIG_HOME -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
    -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG -u BINE_UPSCALER_BACKEND \
    -u BINE_FSR4_ASSETS_DIR -u BINE_CAMERA_UBO -u BINE_UPSCALER_ROLE -u BINE_UPSCALER_JITTER_MODE \
    -u BINE_UPSCALER_HINTS -u BINE_FRAME_SCENARIO_HINT -u BINE_SCALE_MODE -u BINE_RENDER_SCALE \
    -u BINE_DRS_UNRESOLVED_VETO -u BINE_DRS_HIDE_DESCRIPTOR_HEAP \
    HOME="$work/home" XDG_DATA_HOME="$work/data" \
    DISABLE_MANGOHUD=1 MANGOHUD=0 \
    VK_ADD_IMPLICIT_LAYER_PATH="$work/implicit" VK_LAYER_PATH="$vvl_dir" \
    BINE_ENABLE_VALIDATION=1 \
    BINE_MODS_CONFIG_DIR="$work/conf" \
    BINE_SHADER_MODS_LOG="$work/layer-verdict.log" \
    "$client" verdict "$work/spv/drs_scene.vert.spv" "$work/spv/drs_scene.frag.spv" \
    "$work/spv/drs_mrt.frag.spv" "$work/spv/drs_ui.frag.spv" \
    > "$work/verdict.out" 2> "$work/verdict.err"

check_no_vuid "$work/verdict.out" "verdict stdout"
check_no_vuid "$work/verdict.err" "verdict stderr"
grep -q "drs_viewport verdict: desc_buffer_hidden=ok pre_swapchain=ok mrt_veto=ok fmt_veto=ok" "$work/verdict.out"
grep -q "drs veto enabled for 60 frames (reason=mrt_boundary" "$work/layer-verdict.log"
grep -q "drs veto enabled for 60 frames (reason=ineligible_chain_break" "$work/layer-verdict.log"
grep -q "vkCreateDevice extensions:" "$work/layer-verdict.log"

# 9b. Compressible R16G16_SFLOAT, sRGB final scene upscaling with display_staging blit, & swapchain veto reset.
env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
    -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
    -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u SteamAppId -u SteamGameId \
    -u XDG_CONFIG_HOME -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
    -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG -u BINE_UPSCALER_BACKEND \
    -u BINE_FSR4_ASSETS_DIR -u BINE_CAMERA_UBO -u BINE_UPSCALER_ROLE -u BINE_UPSCALER_JITTER_MODE \
    -u BINE_UPSCALER_HINTS -u BINE_FRAME_SCENARIO_HINT -u BINE_SCALE_MODE -u BINE_RENDER_SCALE \
    -u BINE_DRS_UNRESOLVED_VETO -u BINE_DRS_HIDE_DESCRIPTOR_HEAP \
    HOME="$work/home" XDG_DATA_HOME="$work/data" \
    DISABLE_MANGOHUD=1 MANGOHUD=0 \
    VK_ADD_IMPLICIT_LAYER_PATH="$work/implicit" VK_LAYER_PATH="$vvl_dir" \
    BINE_ENABLE_VALIDATION=1 \
    BINE_MODS_CONFIG_DIR="$work/conf" \
    BINE_SHADER_MODS_LOG="$work/layer-metaphor-formats.log" \
    "$client" metaphor_formats "$work/spv/drs_scene.vert.spv" "$work/spv/drs_scene.frag.spv" \
    "$work/spv/drs_mrt.frag.spv" "$work/spv/drs_ui.frag.spv" \
    > "$work/metaphor-formats.out" 2> "$work/metaphor-formats.err"

check_no_vuid "$work/metaphor-formats.out" "metaphor_formats stdout"
check_no_vuid "$work/metaphor-formats.err" "metaphor_formats stderr"
grep -q "drs_viewport metaphor_formats: rg16f=ok srgb_upscale=ok swapchain_reset=ok" "$work/metaphor-formats.out"
if grep -q "ineligible_chain_break" "$work/layer-metaphor-formats.log"; then
    echo "test_drs_viewport: unexpected ineligible_chain_break on R16G16_SFLOAT / R8G8B8A8_SRGB" >&2
    exit 1
fi
grep -Eq "drs veto (reset on swapchain change|cleared on 3D scene return)" "$work/layer-metaphor-formats.log"

env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
    -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
    -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u SteamAppId -u SteamGameId \
    -u XDG_CONFIG_HOME -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
    -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG -u BINE_UPSCALER_BACKEND \
    -u BINE_FSR4_ASSETS_DIR -u BINE_CAMERA_UBO -u BINE_UPSCALER_ROLE -u BINE_UPSCALER_JITTER_MODE \
    -u BINE_UPSCALER_HINTS -u BINE_FRAME_SCENARIO_HINT -u BINE_SCALE_MODE -u BINE_RENDER_SCALE \
    HOME="$work/home" XDG_DATA_HOME="$work/data" \
    DISABLE_MANGOHUD=1 MANGOHUD=0 \
    VK_ADD_IMPLICIT_LAYER_PATH="$work/implicit" VK_LAYER_PATH="$vvl_dir" \
    BINE_ENABLE_VALIDATION=1 \
    BINE_DRS_UNRESOLVED_VETO=0 \
    BINE_MODS_CONFIG_DIR="$work/conf" \
    BINE_SHADER_MODS_LOG="$work/layer-no-veto.log" \
    "$client" verdict_no_veto "$work/spv/drs_scene.vert.spv" "$work/spv/drs_scene.frag.spv" \
    "$work/spv/drs_mrt.frag.spv" "$work/spv/drs_ui.frag.spv" \
    > "$work/no-veto.out" 2> "$work/no-veto.err"

check_no_vuid "$work/no-veto.out" "no_veto stdout"
check_no_vuid "$work/no-veto.err" "no_veto stderr"
grep -q "drs_viewport verdict: desc_buffer_hidden=ok pre_swapchain=ok mrt_veto=ok fmt_veto=ok" "$work/no-veto.out"
if grep -q "drs veto enabled" "$work/layer-no-veto.log"; then
    echo "test_drs_viewport: BINE_DRS_UNRESOLVED_VETO=0 still enabled veto" >&2
    exit 1
fi

# Direct unit test of Hidden::Is / Hidden::ClearFeatures for VK_EXT_descriptor_heap & VK_EXT_descriptor_buffer.
cat > "$work/test_hidden_ext.cpp" <<'CPP'
#include <cassert>
#include <cstdlib>
#include "hidden_extensions.h"
int main() {
    using namespace BineShaderMods::Hidden;
    unsetenv("BINE_DRS_HIDE_DESCRIPTOR_HEAP");
    unsetenv("BINE_DRS_HIDE_DESCRIPTOR_BUFFER");
    assert(!Is("VK_EXT_descriptor_heap", true));
    assert(Is("VK_EXT_descriptor_buffer", true));
    assert(Is(VK_EXT_SHADER_MODULE_IDENTIFIER_EXTENSION_NAME, true));
    assert(!Is("VK_EXT_descriptor_buffer", false));
    assert(Is(VK_EXT_SHADER_MODULE_IDENTIFIER_EXTENSION_NAME, false));
    setenv("BINE_DRS_HIDE_DESCRIPTOR_HEAP", "1", 1);
    assert(Is("VK_EXT_descriptor_heap", true));
    assert(!Is("VK_EXT_descriptor_heap", false));
    setenv("BINE_DRS_HIDE_DESCRIPTOR_HEAP", "0", 1);
    assert(!Is("VK_EXT_descriptor_heap", true));
    setenv("BINE_DRS_HIDE_DESCRIPTOR_BUFFER", "0", 1);
    assert(!Is("VK_EXT_descriptor_buffer", true));
    setenv("BINE_DRS_HIDE_DESCRIPTOR_BUFFER", "1", 1);
    assert(Is("VK_EXT_descriptor_buffer", true));
    return 0;
}
CPP
nix-shell -p gcc vulkan-headers --run \
    "g++ -std=c++20 -O1 -Wall -Wextra -I'$here/..' '$work/test_hidden_ext.cpp' '$here/../hidden_extensions.cpp' -o '$work/test_hidden_ext' && '$work/test_hidden_ext'"
echo "drs_viewport verdict: MRT veto, unsupported-format veto, pre-swapchain skip, BINE_DRS_UNRESOLVED_VETO=0, descriptor_buffer=0/1 & heap hiding, R16G16_SFLOAT, sRGB upscale and 0 VUID OK"

# 10. Metaphor P1.3 + P2 regressions: is_ui secondary DRS sampling, offscreen CLEAR SDR non-boundary, passive 3D return.
env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
    -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
    -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u SteamAppId -u SteamGameId \
    -u XDG_CONFIG_HOME -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
    -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG -u BINE_UPSCALER_BACKEND \
    -u BINE_FSR4_ASSETS_DIR -u BINE_CAMERA_UBO -u BINE_UPSCALER_ROLE -u BINE_UPSCALER_JITTER_MODE \
    -u BINE_UPSCALER_HINTS -u BINE_FRAME_SCENARIO_HINT -u BINE_SCALE_MODE -u BINE_RENDER_SCALE \
    -u BINE_DRS_UNRESOLVED_VETO -u BINE_DRS_HIDE_DESCRIPTOR_HEAP \
    HOME="$work/home" XDG_DATA_HOME="$work/data" \
    DISABLE_MANGOHUD=1 MANGOHUD=0 \
    VK_ADD_IMPLICIT_LAYER_PATH="$work/implicit" VK_LAYER_PATH="$vvl_dir" \
    BINE_ENABLE_VALIDATION=1 \
    BINE_MODS_CONFIG_DIR="$work/conf" \
    BINE_SHADER_MODS_LOG="$work/layer-metaphor-p1-p2.log" \
    "$client" metaphor_p1_p2 "$work/spv/drs_scene.vert.spv" "$work/spv/drs_scene.frag.spv" \
    "$work/spv/drs_mrt.frag.spv" "$work/spv/drs_ui.frag.spv" \
    > "$work/metaphor-p1-p2.out" 2> "$work/metaphor-p1-p2.err"

check_no_vuid "$work/metaphor-p1-p2.out" "metaphor_p1_p2 stdout"
check_no_vuid "$work/metaphor-p1-p2.err" "metaphor_p1_p2 stderr"
grep -q "drs_viewport metaphor_p1_p2: offscreen_clear_native=ok ui_sec_scaled=ok menu_stays_vetoed=ok passive_3d_return=ok" "$work/metaphor-p1-p2.out"
grep -q "drs veto cleared on 3D scene return" "$work/layer-metaphor-p1-p2.log"

# 11. Metaphor MRT / multi-frame-in-flight / letterboxed swapchain & diagnostics > 0 logging.
env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
    -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
    -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u SteamAppId -u SteamGameId \
    -u XDG_CONFIG_HOME -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
    -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG -u BINE_UPSCALER_BACKEND \
    -u BINE_FSR4_ASSETS_DIR -u BINE_CAMERA_UBO -u BINE_UPSCALER_ROLE -u BINE_UPSCALER_JITTER_MODE \
    -u BINE_UPSCALER_HINTS -u BINE_FRAME_SCENARIO_HINT -u BINE_SCALE_MODE -u BINE_RENDER_SCALE \
    -u BINE_DRS_UNRESOLVED_VETO -u BINE_DRS_HIDE_DESCRIPTOR_HEAP \
    HOME="$work/home" XDG_DATA_HOME="$work/data" \
    DISABLE_MANGOHUD=1 MANGOHUD=0 \
    VK_ADD_IMPLICIT_LAYER_PATH="$work/implicit" VK_LAYER_PATH="$vvl_dir" \
    BINE_ENABLE_VALIDATION=1 \
    BINE_MODS_CONFIG_DIR="$work/conf" \
    BINE_UPSCALER_DIAGNOSTICS=1 \
    BINE_SHADER_MODS_LOG="$work/layer-metaphor-mrt-diag.log" \
    "$client" metaphor_mrt_diag "$work/spv/drs_scene.vert.spv" "$work/spv/drs_scene.frag.spv" \
    "$work/spv/drs_mrt.frag.spv" "$work/spv/drs_ui.frag.spv" \
    > "$work/metaphor-mrt-diag.out" 2> "$work/metaphor-mrt-diag.err"

check_no_vuid "$work/metaphor-mrt-diag.out" "metaphor_mrt_diag stdout"
check_no_vuid "$work/metaphor-mrt-diag.err" "metaphor_mrt_diag stderr"
grep -q "drs_viewport metaphor_mrt_diag: aux_mrt=ok swapchain_extent_mrt=ok mff_overlap=ok menu_no_pingpong=ok" "$work/metaphor-mrt-diag.out"
grep -q "drs_viewport: diag unresolved reason=mrt_boundary" "$work/layer-metaphor-mrt-diag.log"
grep -q "drs_viewport: diag frame=.*patched=" "$work/layer-metaphor-mrt-diag.log"

# 12. Metaphor early-next-frame rollover: [0] sw=1 -> [1..3] shadow -> [4..5] HDR(d=0) -> [6] MRT(d=1)
#     -> OnPresent(N) -> [7] single-HDR -> [8] sw=1 -> OnPresent(N+1) (cross-CB, same-CB, 2-in-flight).
env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
    -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
    -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u SteamAppId -u SteamGameId \
    -u XDG_CONFIG_HOME -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
    -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG -u BINE_UPSCALER_BACKEND \
    -u BINE_FSR4_ASSETS_DIR -u BINE_CAMERA_UBO -u BINE_UPSCALER_ROLE -u BINE_UPSCALER_JITTER_MODE \
    -u BINE_UPSCALER_HINTS -u BINE_FRAME_SCENARIO_HINT -u BINE_SCALE_MODE -u BINE_RENDER_SCALE \
    -u BINE_DRS_UNRESOLVED_VETO -u BINE_DRS_HIDE_DESCRIPTOR_HEAP \
    HOME="$work/home" XDG_DATA_HOME="$work/data" \
    DISABLE_MANGOHUD=1 MANGOHUD=0 \
    VK_ADD_IMPLICIT_LAYER_PATH="$work/implicit" VK_LAYER_PATH="$vvl_dir" \
    BINE_ENABLE_VALIDATION=1 \
    BINE_MODS_CONFIG_DIR="$work/conf" \
    BINE_UPSCALER_DIAGNOSTICS=1 \
    BINE_SHADER_MODS_LOG="$work/layer-metaphor-early-next-frame.log" \
    "$client" metaphor_early_next_frame "$work/spv/drs_scene.vert.spv" "$work/spv/drs_scene.frag.spv" \
    "$work/spv/drs_mrt.frag.spv" "$work/spv/drs_ui.frag.spv" \
    > "$work/metaphor-early-next-frame.out" 2> "$work/metaphor-early-next-frame.err"

check_no_vuid "$work/metaphor-early-next-frame.out" "metaphor_early_next_frame stdout"
check_no_vuid "$work/metaphor-early-next-frame.err" "metaphor_early_next_frame stderr"
grep -q "drs_viewport metaphor_early_next_frame: cross_cb=ok same_cb=ok two_in_flight=ok late_submit=ok concurrent_present=ok" "$work/metaphor-early-next-frame.out"
! grep -q "reason=boundary_failed" "$work/layer-metaphor-early-next-frame.log"
! grep -q "reason=mrt_boundary" "$work/layer-metaphor-early-next-frame.log"
! grep -q "drs veto enabled" "$work/layer-metaphor-early-next-frame.log"

# 13. Pre-swapchain GPL fragment library + VK_KHR_maintenance5 VkPipelineCreateFlags2CreateInfoKHR.
: > "$work/gpl_maint5.jsonl"
cat > "$work/conf/exe_test_drs_viewport.conf" <<CONF
enabled=1
plugin=$plugin
plugin_mode=replace
intercept_roles=upscaler
scenario=synthesized
upscaler_role=synthesized
scale_mode=drs_viewport
render_scale=0.5
shader_frames=1:10
shader_catalog=$work/gpl_maint5.jsonl
CONF

env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
    -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
    -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u SteamAppId -u SteamGameId \
    -u XDG_CONFIG_HOME -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
    -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG -u BINE_UPSCALER_BACKEND \
    -u BINE_FSR4_ASSETS_DIR -u BINE_CAMERA_UBO -u BINE_UPSCALER_ROLE -u BINE_UPSCALER_JITTER_MODE \
    -u BINE_UPSCALER_HINTS -u BINE_FRAME_SCENARIO_HINT -u BINE_SCALE_MODE -u BINE_RENDER_SCALE \
    HOME="$work/home" XDG_DATA_HOME="$work/data" \
    DISABLE_MANGOHUD=1 MANGOHUD=0 \
    VK_ADD_IMPLICIT_LAYER_PATH="$work/implicit" VK_LAYER_PATH="$vvl_dir" \
    BINE_ENABLE_VALIDATION=1 \
    BINE_MODS_CONFIG_DIR="$work/conf" \
    BINE_SHADER_MODS_LOG="$work/layer-gpl-maint5.log" \
    "$client" gpl_maint5 "$work/spv/drs_scene.vert.spv" "$work/spv/drs_scene.frag.spv" \
    "$work/spv/drs_tonemap.frag.spv" "$work/spv/drs_ui.frag.spv" \
    > "$work/gpl-maint5.out" 2> "$work/gpl-maint5.err"

check_no_vuid "$work/gpl-maint5.out" "gpl_maint5 stdout"
check_no_vuid "$work/gpl-maint5.err" "gpl_maint5 stderr"
grep -q "drs_viewport gpl_maint5: pre_swapchain_gpl=ok maint5_flags2=ok" "$work/gpl-maint5.out"

python3 - "$work/gpl_maint5.jsonl" <<'PY'
import json, sys
contracts = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
pre_ui = [c for c in contracts if c.get('type') == 'frame_contract' and c.get('drs_insertion') == 'before_ui_2d']
assert len(pre_ui) == 1, contracts
u = pre_ui[0]
assert u.get('drs_active') is True, u
assert u.get('plugin_status') == 'executed', u
assert int(u.get('drs_patched_shaders', 0)) >= 3, u
print(f"drs_viewport gpl_maint5: pre_swapchain_gpl=ok maint5_flags2=ok patched={u.get('drs_patched_shaders')} and 0 VUID OK")
PY

# 14. PASS_END draw statistics + manual trace_dump trigger.
mkdir -p "$work/runtime/bine"
env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
    -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
    -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u SteamAppId -u SteamGameId \
    -u XDG_CONFIG_HOME -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
    -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG -u BINE_UPSCALER_BACKEND \
    -u BINE_FSR4_ASSETS_DIR -u BINE_CAMERA_UBO -u BINE_UPSCALER_ROLE -u BINE_UPSCALER_JITTER_MODE \
    -u BINE_UPSCALER_HINTS -u BINE_FRAME_SCENARIO_HINT -u BINE_SCALE_MODE -u BINE_RENDER_SCALE \
    HOME="$work/home" XDG_DATA_HOME="$work/data" XDG_RUNTIME_DIR="$work/runtime" \
    BINE_TEST_TRACE_DUMP_PATH="$work/runtime/bine/trace_dump" \
    DISABLE_MANGOHUD=1 MANGOHUD=0 \
    VK_ADD_IMPLICIT_LAYER_PATH="$work/implicit" VK_LAYER_PATH="$vvl_dir" \
    BINE_ENABLE_VALIDATION=1 \
    BINE_MODS_CONFIG_DIR="$work/conf" \
    BINE_UPSCALER_DIAGNOSTICS=1 \
    BINE_SHADER_MODS_LOG="$work/layer-pass-end-diag.log" \
    "$client" pass_end_diag "$work/spv/drs_scene.vert.spv" "$work/spv/drs_scene.frag.spv" \
    > "$work/pass-end-diag.out" 2> "$work/pass-end-diag.err"

check_no_vuid "$work/pass-end-diag.out" "pass_end_diag stdout"
check_no_vuid "$work/pass-end-diag.err" "pass_end_diag stderr"
grep -q "drs_viewport pass_end_diag: ok" "$work/pass-end-diag.out"
if [[ -e "$work/runtime/bine/trace_dump" ]]; then
    echo "test_drs_viewport (pass_end_diag): trace_dump was not deleted" >&2
    exit 1
fi
grep -q "trace begin why=manual" "$work/layer-pass-end-diag.log"
grep -qE "PASS_END .*draws=6 dt_off=3 dw_off=3 blend0=3 ui=0 ui2d=[0-9]+ pipes=2 first_ui=2 vs=[0-9a-f]{16} fs=[0-9a-f]{16} cat=[1-9][0-9]*" "$work/layer-pass-end-diag.log"

# 15. UI-only frame (no depth -> no shrink, no upscale, identical to layer-off) and
#     3D frame + offscreen UI-element pass with partial clear (not shrunk, clear not mapped, 3D upscaled).
: > "$work/ui-only.jsonl"
cat > "$work/conf/exe_test_drs_viewport.conf" <<CONF
enabled=1
plugin=$plugin
plugin_mode=replace
intercept_roles=upscaler
scenario=synthesized
upscaler_role=synthesized
scale_mode=drs_viewport
render_scale=0.5
shader_frames=1:10
shader_catalog=$work/ui-only.jsonl
CONF

env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
    -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
    -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u SteamAppId -u SteamGameId \
    -u XDG_CONFIG_HOME -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
    -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG -u BINE_UPSCALER_BACKEND \
    -u BINE_FSR4_ASSETS_DIR -u BINE_CAMERA_UBO -u BINE_UPSCALER_ROLE -u BINE_UPSCALER_JITTER_MODE \
    -u BINE_UPSCALER_HINTS -u BINE_FRAME_SCENARIO_HINT -u BINE_SCALE_MODE -u BINE_RENDER_SCALE \
    HOME="$work/home" XDG_DATA_HOME="$work/data" \
    DISABLE_MANGOHUD=1 MANGOHUD=0 \
    VK_ADD_IMPLICIT_LAYER_PATH="$work/implicit" VK_LAYER_PATH="$vvl_dir" \
    BINE_ENABLE_VALIDATION=1 \
    BINE_MODS_CONFIG_DIR="$work/conf" \
    BINE_UPSCALER_DIAGNOSTICS=1 \
    BINE_SHADER_MODS_LOG="$work/layer-ui-only.log" \
    "$client" ui_only "$work/spv/drs_scene.vert.spv" "$work/spv/drs_scene.frag.spv" \
    "$work/spv/drs_ui.frag.spv" \
    > "$work/ui-only.out" 2> "$work/ui-only.err"

check_no_vuid "$work/ui-only.out" "ui_only stdout"
check_no_vuid "$work/ui-only.err" "ui_only stderr"
grep -q "drs_viewport ui_only: ok" "$work/ui-only.out"
! grep -q '"drs_insertion":"before_ui_2d"' "$work/ui-only.jsonl"

env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
    -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
    -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u SteamAppId -u SteamGameId \
    -u XDG_CONFIG_HOME -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
    -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG -u BINE_UPSCALER_BACKEND \
    -u BINE_FSR4_ASSETS_DIR -u BINE_CAMERA_UBO -u BINE_UPSCALER_ROLE -u BINE_UPSCALER_JITTER_MODE \
    -u BINE_UPSCALER_HINTS -u BINE_FRAME_SCENARIO_HINT -u BINE_SCALE_MODE -u BINE_RENDER_SCALE \
    HOME="$work/home" XDG_DATA_HOME="$work/data" \
    DISABLE_MANGOHUD=1 MANGOHUD=0 \
    BINE_SHADER_MODS_LAYER_DISABLE=1 \
    "$client" ui_only "$work/spv/drs_scene.vert.spv" "$work/spv/drs_scene.frag.spv" \
    "$work/spv/drs_ui.frag.spv" \
    > "$work/ui-only-off.out" 2> "$work/ui-only-off.err"
diff -u "$work/ui-only-off.out" "$work/ui-only.out"

: > "$work/offscreen-ui-clear.jsonl"
cat > "$work/conf/exe_test_drs_viewport.conf" <<CONF
enabled=1
plugin=$plugin
plugin_mode=replace
intercept_roles=upscaler
scenario=synthesized
upscaler_role=synthesized
scale_mode=drs_viewport
render_scale=0.5
shader_frames=1:10
shader_catalog=$work/offscreen-ui-clear.jsonl
CONF

env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
    -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
    -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u SteamAppId -u SteamGameId \
    -u XDG_CONFIG_HOME -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
    -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG -u BINE_UPSCALER_BACKEND \
    -u BINE_FSR4_ASSETS_DIR -u BINE_CAMERA_UBO -u BINE_UPSCALER_ROLE -u BINE_UPSCALER_JITTER_MODE \
    -u BINE_UPSCALER_HINTS -u BINE_FRAME_SCENARIO_HINT -u BINE_SCALE_MODE -u BINE_RENDER_SCALE \
    HOME="$work/home" XDG_DATA_HOME="$work/data" \
    DISABLE_MANGOHUD=1 MANGOHUD=0 \
    VK_ADD_IMPLICIT_LAYER_PATH="$work/implicit" VK_LAYER_PATH="$vvl_dir" \
    BINE_ENABLE_VALIDATION=1 \
    BINE_MODS_CONFIG_DIR="$work/conf" \
    BINE_SHADER_MODS_LOG="$work/layer-offscreen-ui-clear.log" \
    "$client" offscreen_ui_clear "$work/spv/drs_scene.vert.spv" "$work/spv/drs_scene.frag.spv" \
    "$work/spv/drs_ui.frag.spv" \
    > "$work/offscreen-ui-clear.out" 2> "$work/offscreen-ui-clear.err"

check_no_vuid "$work/offscreen-ui-clear.out" "offscreen_ui_clear stdout"
check_no_vuid "$work/offscreen-ui-clear.err" "offscreen_ui_clear stderr"
grep -q "drs_viewport offscreen_ui_clear: ok" "$work/offscreen-ui-clear.out"
python3 - "$work/offscreen-ui-clear.jsonl" <<'PY'
import json, sys
contracts = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
pre_ui = [c for c in contracts if c.get('type') == 'frame_contract' and c.get('drs_insertion') == 'before_ui_2d']
assert len(pre_ui) == 2, contracts
assert all(c.get('drs_active') is True and c.get('plugin_status') == 'executed' for c in pre_ui), pre_ui
print("drs_viewport offscreen_ui_clear: 3D upscaled, offscreen UI native & clear unmapped, 0 VUID OK")
PY

# 16. Metaphor city shape + menu->scene transition:
#     6 menu frames (no depth writes) -> 10 city frames ([4] HDR d=0 -> [5] MRT d=1 -> [7] MRT d=1
#     reusing hdr_a & depth -> [16] HDR d=0 -> [29] HDR d=1 -> UI). All 5 scene passes must be
#     shrunk and upscaled=1 across >= 8 city frames, with 0 boundary_failed / 0 veto.
: > "$work/metaphor-city.jsonl"
cat > "$work/conf/exe_test_drs_viewport.conf" <<CONF
enabled=1
plugin=$plugin
plugin_mode=replace
intercept_roles=upscaler
scenario=synthesized
upscaler_role=synthesized
scale_mode=drs_viewport
render_scale=0.5
shader_frames=1:20
shader_catalog=$work/metaphor-city.jsonl
CONF

env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
    -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
    -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u SteamAppId -u SteamGameId \
    -u XDG_CONFIG_HOME -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
    -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG -u BINE_UPSCALER_BACKEND \
    -u BINE_FSR4_ASSETS_DIR -u BINE_CAMERA_UBO -u BINE_UPSCALER_ROLE -u BINE_UPSCALER_JITTER_MODE \
    -u BINE_UPSCALER_HINTS -u BINE_FRAME_SCENARIO_HINT -u BINE_SCALE_MODE -u BINE_RENDER_SCALE \
    HOME="$work/home" XDG_DATA_HOME="$work/data" \
    DISABLE_MANGOHUD=1 MANGOHUD=0 \
    VK_ADD_IMPLICIT_LAYER_PATH="$work/implicit" VK_LAYER_PATH="$vvl_dir" \
    BINE_ENABLE_VALIDATION=1 \
    BINE_MODS_CONFIG_DIR="$work/conf" \
    BINE_UPSCALER_DIAGNOSTICS=1 \
    BINE_SHADER_MODS_LOG="$work/layer-metaphor-city.log" \
    "$client" metaphor_city_transition "$work/spv/drs_scene.vert.spv" "$work/spv/drs_scene.frag.spv" \
    "$work/spv/drs_mrt.frag.spv" "$work/spv/drs_ui.frag.spv" \
    > "$work/metaphor-city.out" 2> "$work/metaphor-city.err"

check_no_vuid "$work/metaphor-city.out" "metaphor_city_transition stdout"
check_no_vuid "$work/metaphor-city.err" "metaphor_city_transition stderr"
grep -q "drs_viewport metaphor_city_transition: ok" "$work/metaphor-city.out"
! grep -q "reason=boundary_failed" "$work/layer-metaphor-city.log"
! grep -q "drs veto enabled" "$work/layer-metaphor-city.log"
grep -q "drs_gate=" "$work/layer-metaphor-city.log"
python3 - "$work/metaphor-city.jsonl" <<'PY'
import json, sys
contracts = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
pre_ui = [c for c in contracts if c.get('type') == 'frame_contract' and c.get('drs_insertion') == 'before_ui_2d']
assert len(pre_ui) >= 9, f'expected >= 9 upscaled city frames after menu, got {len(pre_ui)}: {pre_ui}'
assert all(c.get('drs_active') is True and c.get('plugin_status') == 'executed' for c in pre_ui), pre_ui
assert all(c.get('drs_passes') == 5 for c in pre_ui), pre_ui
print(f"drs_viewport metaphor_city_transition: {len(pre_ui)} city frames upscaled=1 drs_passes=5, 0 VUID OK")
PY

# 15. Regression test: 634x356 depth snapshot + distinct 1920x1080 game depth attachment + depth-tested UI split draw.
: > "$work/split-depth-copyback.jsonl"
cat > "$work/conf/exe_test_drs_viewport.conf" <<CONF
enabled=1
plugin=$plugin
plugin_mode=replace
intercept_roles=upscaler
scenario=synthesized
upscaler_role=synthesized
scale_mode=drs_viewport
render_scale=0.33
shader_frames=1:4
shader_catalog=$work/split-depth-copyback.jsonl
CONF

env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
    -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
    -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u SteamAppId -u SteamGameId \
    -u XDG_CONFIG_HOME -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
    -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG -u BINE_UPSCALER_BACKEND \
    -u BINE_FSR4_ASSETS_DIR -u BINE_CAMERA_UBO -u BINE_UPSCALER_ROLE -u BINE_UPSCALER_JITTER_MODE \
    -u BINE_UPSCALER_HINTS -u BINE_FRAME_SCENARIO_HINT -u BINE_SCALE_MODE -u BINE_RENDER_SCALE \
    HOME="$work/home" XDG_DATA_HOME="$work/data" \
    DISABLE_MANGOHUD=1 MANGOHUD=0 \
    VK_ADD_IMPLICIT_LAYER_PATH="$work/implicit" VK_LAYER_PATH="$vvl_dir" \
    BINE_ENABLE_VALIDATION=1 \
    BINE_MODS_CONFIG_DIR="$work/conf" \
    BINE_SHADER_MODS_LOG="$work/layer-split-depth-copyback.log" \
    "$client" split_depth_copyback "$work/spv/drs_scene.vert.spv" "$work/spv/drs_scene.frag.spv" \
    "$work/spv/drs_ui.frag.spv" \
    > "$work/split-depth-copyback.out" 2> "$work/split-depth-copyback.err"

check_no_vuid "$work/split-depth-copyback.out" "split_depth_copyback stdout"
check_no_vuid "$work/split-depth-copyback.err" "split_depth_copyback stderr"
grep -q "drs_viewport split_depth_copyback: ok" "$work/split-depth-copyback.out"
python3 - "$work/split-depth-copyback.jsonl" <<'PY'
import json, sys
contracts = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
pre_ui = [c for c in contracts if c.get('type') == 'frame_contract' and c.get('drs_insertion') == 'before_ui_2d']
assert len(pre_ui) >= 3, f'expected >= 3 upscaled split-depth frames, got {len(pre_ui)}: {pre_ui}'
assert all(c.get('drs_active') is True and c.get('plugin_status') == 'executed' for c in pre_ui), pre_ui
print(f"drs_viewport split_depth_copyback: {len(pre_ui)} frames upscaled with 634x356 snapshot + 1920x1080 depth, 0 VUID OK")
PY

echo "test_drs_viewport: OK"
