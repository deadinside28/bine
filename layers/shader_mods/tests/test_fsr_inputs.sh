#!/usr/bin/env bash
# End-to-end test for stage 7c FSR inputs (object MV discovery, transparent mask, camera params).
export BINE_CLEAR_RECT_MAP=1  # synthetic DRS passes: map clear rects into the shrunk render area
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/../../../out/layers}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

cp -r "$out/implicit" "$work/implicit"
mkdir -p "$work/conf" "$work/runtime/bine" "$work/spv_dump"
DXVK_VK_INC=${DXVK_UPSTREAM:-$HOME/Games/dxvk-upstream}/include/vulkan/include

nix-shell -p gcc glslang spirv-tools vulkan-loader vulkan-validation-layers python3 --run "
    set -euo pipefail
    glslangValidator -V --target-env vulkan1.3 -o '$work/mrt.vert.spv' '$here/shaders/fsr_mv_mrt.vert' &&
    glslangValidator -V --target-env vulkan1.3 -o '$work/mrt.frag.spv' '$here/shaders/fsr_mv_mrt.frag' &&
    glslangValidator -V --target-env vulkan1.3 -DTEST_SKINNING -o '$work/skin.vert.spv' '$here/shaders/fsr_mv_mrt.vert' &&
    glslangValidator -V --target-env vulkan1.1 -DTEST_ALPHA_TEST -o '$work/cutout.frag.spv' '$here/shaders/fsr_mv_mrt.frag' &&
    glslangValidator -V --target-env vulkan1.3 -o '$work/trans.frag.spv' '$here/shaders/fsr_trans.frag' &&
    glslangValidator -V --target-env vulkan1.3 -o '$work/camera_mv.spv' '$here/../plugins/upscaler/shaders/camera_mv.comp' &&
    g++ -std=c++20 -O2 -Wall -Wextra -Wno-missing-field-initializers \
        -I'$DXVK_VK_INC' '$here/test_fsr_inputs.cpp' -lvulkan -o '$work/test_fsr_inputs' &&
    vvl_dir=\$(echo \"\$buildInputs\" | tr ' ' '\n' | grep 'vulkan-validation-layers' | head -1) &&
    vvl_layer_dir=\"\${vvl_dir}/share/vulkan/explicit_layer.d\" &&

    run_case() {
        local tag=\$1 mv_mode=\$2 dump_dir=\${3:-}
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
            BINE_UPSCALER_JITTER_MODE=projection \
            BINE_FSR_MOTION_TARGET=\"\$mv_mode\" \
            BINE_UPSCALER_DIAGNOSTICS=1 \
            BINE_SHADER_DUMP=\"\$dump_dir\" \
            BINE_SHADER_MODS_LOG=\"$work/layer_\${tag}.log\" \
            BINE_MODS_CONFIG_DIR='$work/conf' \
            '$work/test_fsr_inputs' '$work/mrt.vert.spv' '$work/mrt.frag.spv' '$work/trans.frag.spv' \"\$@\" \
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

    run_case auto auto '$work/spv_dump'
    run_case forced R16G16_SFLOAT@1
    run_case mismatch R16G16_SNORM@1
    BINE_FSR_OBJECT_MV=0 run_case off off

    # Generated reactive mask: additive quad (ONE/ONE) over the opaque floor -> the R8 mask is
    # non-zero only on the quad, zero on opaque pixels, and the layer forwards it to the backend.
    mkdir -p '$work/cap_reactive'
    BINE_FSR_CAPTURE_DIR='$work/cap_reactive' BINE_FSR_CAPTURE=4 \
        run_case reactive off '' --reactive-probe
    python3 - '$work/cap_reactive' <<'PY'
import glob, os, sys

dirs = sorted(glob.glob(os.path.join(sys.argv[1], 'fsr_*')))
assert len(dirs) >= 1, f'no capture dirs in {sys.argv[1]}'
path = os.path.join(dirs[-1], 'reactive.raw')
assert os.path.exists(path), f'missing {path}: the layer did not pass dispatch.reactive'
raw = open(path, 'rb').read()
w, h = 320, 180
assert len(raw) == w * h, f'unexpected reactive.raw size {len(raw)}, expected {w * h}'
# Additive quad: view x = -1.2 at z = 2 -> NDC x = -0.3375 -> render x = 106; y = 90; 18x18 px.
x0, x1, y0, y1 = 94, 119, 77, 103
inside = [raw[y * w + x] for y in range(y0, y1) for x in range(x0, x1)]
peak = max(inside)
assert peak > 120, f'reactive mask on the additive quad too low: peak={peak}'
# Background/opaque floor and the opaque box must not be marked reactive.
for x, y in ((30, 30), (300, 160), (280, 40), (143, 90)):
    assert raw[y * w + x] == 0, f'reactive mask non-zero on opaque pixel ({x},{y}): {raw[y*w+x]}'
outside = [raw[y * w + x] for y in range(h) for x in range(w)
           if not (x0 <= x < x1 and y0 <= y < y1)]
bad = [v for v in outside if v != 0]
assert not bad, f'{len(bad)} non-zero reactive pixels outside the additive quad (max={max(bad)})'
print(f'reactive mask OK: peak={peak} on the additive quad, 0 on floor/opaque (0 VUID)')
PY

    # Standard alpha blend keeps half the previous weight; 0 restores the previous policy.
    mkdir -p '$work/cap_alpha' '$work/cap_alpha_legacy' '$work/cap_reactive_off'
    BINE_FSR_CAPTURE_DIR='$work/cap_alpha' BINE_FSR_CAPTURE=4 BINE_FSR_REACTIVE_SPLIT=1 \
        run_case reactive_alpha off '' --reactive-alpha-probe
    BINE_FSR_CAPTURE_DIR='$work/cap_alpha_legacy' BINE_FSR_CAPTURE=4 BINE_FSR_REACTIVE_SPLIT=0 \
        run_case reactive_alpha_legacy off '' --reactive-alpha-probe
    BINE_FSR_CAPTURE_DIR='$work/cap_reactive_off' BINE_FSR_CAPTURE=4 BINE_FSR_REACTIVE=0 \
        run_case reactive_off off '' --reactive-alpha-probe
    python3 - '$work' <<'PY'
from pathlib import Path
import sys

work = Path(sys.argv[1])
for capture, expected in (('cap_alpha', 63), ('cap_alpha_legacy', 127), ('cap_reactive_off', 0)):
    frames = sorted((work / capture).glob('fsr_*'))
    assert frames, f'no frames in {capture}'
    mask = frames[-1] / 'reactive.raw'
    raw = mask.read_bytes() if mask.exists() else b''
    if expected:
        assert len(raw) == 320 * 180, f'{capture}: invalid mask size {len(raw)}'
    peak = max(raw, default=0)
    assert peak == expected, f'{capture}: expected {expected}, got {peak}'
print('reactive alpha OK: split=63, legacy=127, off=0 (0 VUID)')
PY

    mkdir -p '$work/cap_skinning' '$work/cap_skinning_legacy' '$work/dump_skinning'
    BINE_FSR_OBJECT_MV=0 BINE_FSR_REACTIVE_SPLIT=1 BINE_FSR_CAPTURE=4 \
        BINE_FSR_CAPTURE_DIR='$work/cap_skinning' run_case skinning off '$work/dump_skinning' \
        --reactive-skinning-probe '$work/skin.vert.spv' '$work/cutout.frag.spv'
    BINE_FSR_OBJECT_MV=0 BINE_FSR_REACTIVE_SPLIT=0 BINE_FSR_CAPTURE=4 \
        BINE_FSR_CAPTURE_DIR='$work/cap_skinning_legacy' run_case skinning_legacy off '' \
        --reactive-skinning-probe '$work/skin.vert.spv' '$work/cutout.frag.spv'
    for spv in '$work/dump_skinning'/drs_patched_heap_frag_reactive*.spv; do
        spirv-val --target-env vulkan1.3 "\$spv"
    done
    python3 - '$work' <<'PY'
from pathlib import Path
import sys

work = Path(sys.argv[1])
for capture, expected in (('cap_skinning', (0, 191)), ('cap_skinning_legacy', (255, 255))):
    frames = sorted((work / capture).glob('fsr_*'))
    assert frames, f'no frames in {capture}'
    raw = (frames[-1] / 'reactive.raw').read_bytes()
    assert len(raw) == 320 * 180, f'{capture}: invalid mask size {len(raw)}'
    floor = raw[30 * 320 + 30]
    box = max(raw[90 * 320 + 125:90 * 320 + 165])
    assert (floor, box) == expected, f'{capture}: expected {expected}, got {(floor, box)}'
print('reactive skinning OK: static cutout=0, moving palette=191, legacy=255 (0 VUID)')
PY

    mkdir -p '$work/cap_obj_mv'
    BINE_FSR_CAPTURE_DIR='$work/cap_obj_mv' BINE_FSR_CAPTURE=16 \
        BINE_FSR_OBJECT_MV=1 run_case obj_mv off '$work/spv_dump'
    python3 - '$work/cap_obj_mv' <<'PY'
import glob, os, struct, sys

def half_to_float(h):
    s = (h & 0x8000) << 16
    e = (h >> 10) & 0x1f
    m = h & 0x3ff
    if e == 0:
        if m == 0:
            f = s
        else:
            mm = m << 13
            ee = 127 - 14
            while (mm & 0x00800000) == 0:
                mm <<= 1
                ee -= 1
            f = s | (ee << 23) | (mm & 0x007fffff)
    elif e == 31:
        f = s | 0x7f800000 | (m << 13)
    else:
        f = s | ((e + 127 - 15) << 23) | (m << 13)
    return struct.unpack('<f', struct.pack('<I', f))[0]

dirs = sorted(glob.glob(os.path.join(sys.argv[1], 'fsr_*')))
assert len(dirs) >= 4, f'expected >=4 capture dirs in {sys.argv[1]}, got {len(dirs)}'
raw = open(os.path.join(dirs[-1], 'motion.raw'), 'rb').read()
w, h = 320, 180
assert len(raw) == w * h * 4, f'unexpected motion.raw size {len(raw)}'
def mv_at(x, y):
    off = (y * w + x) * 4
    hx, hy = struct.unpack_from('<HH', raw, off)
    return half_to_float(hx), half_to_float(hy)

# Frame 15: box center ~(187, 90) has net +3.60 px/frame; static floor (30, 30) has -0.36 px/frame.
box_mx, box_my = mv_at(187, 90)
flr_mx, flr_my = mv_at(30, 30)
print(f'layer_object_mv capture: box_mv=({box_mx:.3f},{box_my:.3f}) floor_mv=({flr_mx:.3f},{flr_my:.3f})')
assert abs(box_mx - 3.60) < 0.25 and abs(box_my) < 0.15, f'unexpected box MV: ({box_mx},{box_my})'
assert abs(flr_mx - (-0.36)) < 0.25 and abs(flr_my) < 0.15, f'unexpected floor MV: ({flr_mx},{flr_my})'
PY
    '$out/bine-fsr-replay' --capture '$work/cap_obj_mv' --mode replay --use-captured-mv --jitter-scale 1 \
        > '$work/replay_obj_mv.txt'
    cat '$work/replay_obj_mv.txt'

    # Per-scene SceneObjectMvInfoSlot ring isolation: a second 512x384 negative-viewport pass in
    # the same command buffer must not overwrite stride=320 / render_h=180 / y_flipped=false of the
    # 320x180 scene pass, and PreUI copy must preserve bufferRowLength == stride (0 VUID).
    mkdir -p '$work/cap_obj_mv_ring'
    BINE_FSR_CAPTURE_DIR='$work/cap_obj_mv_ring' BINE_FSR_CAPTURE=16 \
        BINE_FSR_OBJECT_MV=1 run_case obj_mv_ring off '' --obj-mv-ring
    python3 - '$work/cap_obj_mv_ring' <<'PY'
import glob, os, struct, sys

def half_to_float(h):
    s = (h & 0x8000) << 16
    e = (h >> 10) & 0x1f
    m = h & 0x3ff
    f = s if (e == 0 and m == 0) else (
        (s | ((127 - 14) << 23) | (m << 13)) if e == 0 else (
            (s | 0x7f800000 | (m << 13)) if e == 31 else (s | ((e + 127 - 15) << 23) | (m << 13))))
    return struct.unpack('<f', struct.pack('<I', f))[0]

dirs = sorted(glob.glob(os.path.join(sys.argv[1], 'fsr_*')))
assert len(dirs) >= 4, f'expected >=4 ring capture dirs, got {len(dirs)}'
raw = open(os.path.join(dirs[-1], 'motion.raw'), 'rb').read()
w, h = 320, 180
assert len(raw) == w * h * 4, f'unexpected motion.raw size {len(raw)}'
def mv_at(x, y):
    hx, hy = struct.unpack_from('<HH', raw, (y * w + x) * 4)
    return half_to_float(hx), half_to_float(hy)

box_mx, box_my = mv_at(187, 90)
flr_mx, flr_my = mv_at(30, 30)
print(f'obj_mv_ring capture: box_mv=({box_mx:.3f},{box_my:.3f}) floor_mv=({flr_mx:.3f},{flr_my:.3f})')
assert abs(box_mx - 3.60) < 0.25 and abs(box_my) < 0.15, f'stride/yflip race corrupted box MV: ({box_mx},{box_my})'
assert abs(flr_mx - (-0.36)) < 0.25 and abs(flr_my) < 0.15, f'stride/yflip race corrupted floor MV: ({flr_mx},{flr_my})'
PY

    # P0.1: Pre-clear scene depth copy before 0-draw LOAD_OP_CLEAR pass.
    mkdir -p '$work/cap_preclear'
    BINE_FSR_CAPTURE_DIR='$work/cap_preclear' BINE_FSR_CAPTURE=4 \
        run_case preclear off '' --preclear-depth
    python3 - '$work/cap_preclear' <<'PY'
import glob, os, struct, sys
dirs = sorted(glob.glob(os.path.join(sys.argv[1], 'fsr_*')))
assert len(dirs) >= 1, f'no capture dirs in {sys.argv[1]}'
raw = open(os.path.join(dirs[-1], 'depth.raw'), 'rb').read()
vals = struct.unpack(f'<{len(raw)//4}f', raw)
min_d = min(vals)
assert min_d < 0.99, f'P0.1 FAIL: depth.raw was cleared to {min_d}'
print(f'P0.1 preclear depth OK: min_depth={min_d:.6f} (preserved before clear)')
PY

    # End-of-pass depth snapshot: Pass A writes depth, Pass B clears via vkCmdClearAttachments
    # (loadOp=LOAD, 0 draws), then vkCmdClearDepthStencilImage outside passes, then UI_SPLIT.
    mkdir -p '$work/cap_clear_ai'
    BINE_FSR_CAPTURE_DIR='$work/cap_clear_ai' BINE_FSR_CAPTURE=4 \
        run_case clear_ai off '' --clear-attach-and-image
    python3 - '$work/cap_clear_ai' '$work/layer_clear_ai.log' '$work/out_clear_ai.txt' <<'PY'
import glob, os, re, struct, sys
dirs = sorted(glob.glob(os.path.join(sys.argv[1], 'fsr_*')))
assert len(dirs) >= 1, f'no capture dirs in {sys.argv[1]}'
raw = open(os.path.join(dirs[-1], 'depth.raw'), 'rb').read()
vals = struct.unpack(f'<{len(raw)//4}f', raw)
min_d = min(vals)
assert min_d < 0.99, f'clear_ai FAIL: depth.raw was cleared to {min_d}'
log = open(sys.argv[2]).read()
m = re.search(r'depth_diag .*?saved=(\d+) .*?clears_attach=(\d+) clears_image=(\d+) after_writes=(\d+)', log)
assert m, f'missing depth_diag with clear counters in {sys.argv[2]}:\n{log}'
saved, ca, ci, aw = map(int, m.groups())
assert saved == 1 and ca >= 1 and ci >= 1 and aw == 1, f'unexpected depth_diag: {m.group(0)}'
out = open(sys.argv[3]).read()
um = re.search(r'depth_copy_960x540_d32s8_us=([0-9.]+)', out)
assert um, f'missing copy timing in {sys.argv[3]}'
print(f'clear_attach_and_image OK: min_depth={min_d:.6f} saved={saved} clears_attach={ca} '
      f'clears_image={ci} after_writes={aw} d32s8_copy_us={um.group(1)} (0 VUID)')
PY

    # P0.4: Numeric GPU test for camera_mv.comp jitter sign & FSR MV sign.
    run_case cmv_gpu off '' --camera-mv-sign '$work/camera_mv.spv'
    grep -q 'camera_mv_gpu_test:' '$work/out_cmv_gpu.txt'

    # P2.1: 100 0-draw clear-only menu frames after 1 3D frame must not increment dup counter.
    run_case menu_clear off '' --menu-clear-only
    if grep -qE 'dup=[1-9]' '$work/layer_menu_clear.log'; then
        echo 'P2.1 FAIL: dup counter incremented on 0-draw clear-only menu frames:'
        grep 'dup=' '$work/layer_menu_clear.log'
        exit 1
    fi
    echo 'P2.1 menu clear-only dup=0 OK'

    spv_count=0
    for f in '$work/spv_dump'/*.spv; do
        [ -e \"\$f\" ] || continue
        spirv-val --target-env vulkan1.3 \"\$f\"
        spv_count=\$((spv_count + 1))
    done
    [ \"\$spv_count\" -gt 0 ] || { echo 'ERROR: no patched SPIR-V dumped'; exit 1; }
    echo \"spirv-val PASS on \$spv_count patched modules (including transparent mask)\"

    grep -q 'fsr_motion_census.*selected=R16G16_SFLOAT reason=auto_mrt' \"$work/layer_auto.log\" || {
        echo 'ERROR: auto motion census did not select R16G16_SFLOAT@1'; cat \"$work/layer_auto.log\"; exit 1; }
    grep -q 'fsr_motion_census.*selected=R16G16_SFLOAT reason=forced' \"$work/layer_forced.log\" || {
        echo 'ERROR: forced motion census failed'; cat \"$work/layer_forced.log\"; exit 1; }
    grep -q 'fsr_motion_census.*selected=none reason=forced_not_found' \"$work/layer_mismatch.log\" || {
        echo 'ERROR: mismatch motion census did not reject wrong format'; cat \"$work/layer_mismatch.log\"; exit 1; }

    python3 - \"$work/out_auto.txt\" \"$work/out_forced.txt\" \"$work/out_off.txt\" \"$work/out_obj_mv.txt\" <<'PY'
import re, sys

def parse(path):
    txt = open(path).read()
    m = re.search(r'trail_max_err=([0-9.]+)\s+trail_mean_err=([0-9.]+)', txt)
    assert m, f'missing trail output in {path}: {txt}'
    return float(m.group(1)), float(m.group(2))

auto_max, auto_mean = parse(sys.argv[1])
forced_max, forced_mean = parse(sys.argv[2])
off_max, off_mean = parse(sys.argv[3])
obj_max, obj_mean = parse(sys.argv[4])
print(f'fsr_inputs e2e: auto(max={auto_max:.6f}, mean={auto_mean:.6f}) '
      f'forced(max={forced_max:.6f}, mean={forced_mean:.6f}) '
      f'layer_obj_mv(max={obj_max:.6f}, mean={obj_mean:.6f}) '
      f'camera_only(max={off_max:.6f}, mean={off_mean:.6f}) (0 VUID)')
assert auto_max < 0.08, f'auto object MV trail too high: {auto_max}'
assert forced_max < 0.08, f'forced object MV trail too high: {forced_max}'
assert obj_max < 0.08, f'layer object MV trail too high: {obj_max}'
assert off_mean > auto_mean * 1.25, f'camera-only mean error ({off_mean}) not noticeably worse than object MV ({auto_mean})'
assert off_mean > obj_mean * 1.25, f'camera-only mean error ({off_mean}) not noticeably worse than layer object MV ({obj_mean})'
PY
"
echo "test_fsr_inputs: OK"
