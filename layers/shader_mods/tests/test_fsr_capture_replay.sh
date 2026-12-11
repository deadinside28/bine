#!/usr/bin/env bash
# test_fsr_capture_replay.sh [LAYER_DIR]: tests synthetic capture -> bine-fsr-replay
# (sub-pixel phase correlation + FSR sign comparison) and live one-shot capture under VVL.
set -euo pipefail
mkdir -p /tmp/opencode
here=$(cd "$(dirname "$0")" && pwd)
layer_dir=${1:-$here/../../out/layers}
layer_dir=$(cd "$layer_dir" 2>/dev/null && pwd) || layer_dir=${1:-$here/../../out/layers}
if [[ ! -x $layer_dir/bine-fsr-replay || ! -f $layer_dir/libbine_upscaler.so ]]; then
    echo "missing bine-fsr-replay or libbine_upscaler.so in $layer_dir; run build.sh" >&2
    exit 2
fi
work=$(mktemp -d /tmp/opencode/bine-caprep.XXXXXX)
trap 'rm -rf "$work"' EXIT
bin="$work/test_fsr_capture_replay"
synth="$work/synth_cap"
rt_dir="$work/rt"
cache_dir="$work/cache"
mkdir -p "$rt_dir" "$cache_dir"

nix-shell -p gcc vulkan-headers vulkan-loader vulkan-validation-layers python3 --run "
    set -euo pipefail
    vvl_dir=\$(printf '%s\n' \$buildInputs | grep vulkan-validation-layers | head -1)
    export VK_LAYER_PATH=\"\$vvl_dir/share/vulkan/explicit_layer.d\"
    export VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation
    g++ -std=c++20 -O2 -Wall -Wextra -I'$here/../../../include' \
        '$here/test_fsr_capture_replay.cpp' -lvulkan -ldl -o '$bin' &&
    '$bin' write-synth '$synth' &&
    '$layer_dir/bine-fsr-replay' --capture '$synth' --mode shift --jitter-source contract \
        2>&1 | tee '$work/shift.log' &&
    '$layer_dir/bine-fsr-replay' --capture '$synth' --mode replay --plugin '$layer_dir/libbine_upscaler.so' \
        --out-dir '$work/png_good' --jitter-sign-x 1 --jitter-sign-y -1 --write-pngs last \
        2>&1 | tee '$work/good.log' &&
    '$layer_dir/bine-fsr-replay' --capture '$synth' --mode replay --plugin '$layer_dir/libbine_upscaler.so' \
        --out-dir '$work/png_bad' --jitter-sign-x -1 --jitter-sign-y 1 --write-pngs none \
        2>&1 | tee '$work/bad.log' &&
    '$bin' live-capture \
        '$layer_dir/libbine_upscaler.so' '$rt_dir' '$cache_dir' 2>&1 | tee '$work/live.log' &&
    '$layer_dir/bine-fsr-replay' --capture '$cache_dir/bine/captures' --mode replay \
        --plugin '$layer_dir/libbine_upscaler.so' --out-dir '$work/png_live' --write-pngs last \
        2>&1 | tee '$work/live_replay.log' &&
    python3 - '$work/good.log' '$work/bad.log' '$cache_dir/bine/captures' <<'PY'
import json, re, struct, sys
def parse(path):
    txt = open(path).read()
    m = re.search(r'settled_sharpness=([0-9.]+)\s+settled_consistency_rmse=([0-9.]+)', txt)
    assert m, f'missing metrics in {path}: {txt}'
    return float(m.group(1)), float(m.group(2))
gs, gc = parse(sys.argv[1])
bs, bc = parse(sys.argv[2])
print(f'metrics good=({gs:.6f}, rmse={gc:.6f}) bad=({bs:.6f}, rmse={bc:.6f})')
assert gs > 0.0 and bs > 0.0
cap_root = sys.argv[3]
for f in range(4):
    d = f'{cap_root}/fsr_{f:06d}'
    meta = json.load(open(f'{d}/meta.json'))
    assert meta['frame_index'] == f, f'frame_index mismatch: {meta["frame_index"]} != {f}'
    raw = open(f'{d}/color.raw', 'rb').read()
    r = struct.unpack('<e', raw[:2])[0]
    exp = (f + 1) * 0.25
    assert abs(r - exp) < 1e-3, f'P1.1 ring race: frame {f} color.r={r} expected {exp}'
print('P1.1 ring race check OK: 4 frames matched exact frame_index')
PY
"

grep -q 'axis_x:.*recommend jitter_sign=+1' "$work/shift.log" || {
    echo "FAIL: expected axis_x +1 recommendation" >&2
    cat "$work/shift.log" >&2
    exit 1
}
grep -q 'axis_y:.*recommend jitter_sign=-1' "$work/shift.log" || {
    echo "FAIL: expected axis_y -1 recommendation" >&2
    cat "$work/shift.log" >&2
    exit 1
}
test -s "$work/png_good/out_000015.png" || {
    echo "FAIL: missing replay PNG" >&2
    exit 1
}
cap_count=$(ls -d "$cache_dir/bine/captures"/fsr_* | wc -l)
test "$cap_count" = "4" || {
    echo "FAIL: expected 4 live captured frames, got $cap_count" >&2
    exit 1
}
for f in color.raw depth.raw motion.raw output.raw meta.json; do
    test -s "$cache_dir/bine/captures/fsr_000000/$f" || {
        echo "FAIL: missing $f in live capture" >&2
        exit 1
    }
done
if grep -nE 'Validation Error:|VUID-' "$work/"*.log; then
    echo "FAIL: VUID in capture or replay" >&2
    exit 1
fi
echo "test_fsr_capture_replay: 0 VUID OK"
