#!/usr/bin/env bash
# test_semantic_frame.sh [LAYER_DIR]: runs a realistic headless game frame
# (half-res HDR G-buffer -> compute upscaler dispatch -> 3D-LUT HDR->SDR tonemap ->
# final blended 2D UI quad batch) through the real Vulkan layer and checks frame roles.
set -euo pipefail
mkdir -p /tmp/opencode
here=$(cd "$(dirname "$0")" && pwd)
layer_dir=${1:-$here/../../out/layers}
if [[ ! -f $layer_dir/VkLayer_bine_shader_mods.json || ! -f $layer_dir/libbine_shader_mods.so ]]; then
    echo "no layer build in $layer_dir; run: bash layers/shader_mods/build.sh" >&2
    exit 2
fi
work=$(mktemp -d /tmp/opencode/bine-shader-semantic-frame.XXXXXX)
trap 'rm -rf "$work"' EXIT

commands=""
for shader in fullscreen.vert gbuffer.frag upscale.comp tonemap_lut.frag ui.vert ui.frag; do
    commands+="glslangValidator -V -o '$work/$shader.spv' '$here/shaders/$shader' >/dev/null && "
done
nix-shell -p gcc glslang vulkan-headers vulkan-loader mesa --run "
    ${commands} \
    g++ -std=c++20 -O1 -Wall -Wextra -Wno-missing-field-initializers \
        '$here/test_semantic_frame.cpp' -lvulkan -o '$work/test_semantic_frame' && \
    VK_LAYER_PATH='$layer_dir' BINE_SHADER_CATALOG='$work/catalog.jsonl' \
        BINE_SHADER_FRAMES='1:1' BINE_SHADER_FRAMES_SWAPCHAIN='last' \
        '$work/test_semantic_frame' '$work/fullscreen.vert.spv' '$work/gbuffer.frag.spv' \
        '$work/upscale.comp.spv' '$work/tonemap_lut.frag.spv' \
        '$work/ui.vert.spv' '$work/ui.frag.spv' >/dev/null"

nix-shell -p python3 --run "python3 '$here/check_json.py' '$work/catalog.jsonl'"
"$layer_dir/bine-shader-catalog" --summary "$work/catalog.jsonl" > "$work/summary.txt"

nix-shell -p python3 --run "python3 - '$work/catalog.jsonl' '$work/summary.txt' <<'PY'
import json
import sys

catalog_path, summary_path = sys.argv[1], sys.argv[2]
rows = [json.loads(line) for line in open(catalog_path, encoding='utf-8') if line.strip()]
summary = open(summary_path, encoding='utf-8').read()

frame_pipes = [r for r in rows if r.get('type') == 'frame_pipeline']
frame_dispatches = [r for r in rows if r.get('type') == 'frame_dispatch']

def role_conf(obj, name):
    for role in obj.get('roles', []):
        if role.get('role') == name:
            return role.get('confidence', 0.0)
    return 0.0

assert len(frame_pipes) == 3, f'expected 3 frame_pipeline lines, got {len(frame_pipes)}'
assert len(frame_dispatches) == 1, f'expected 1 frame_dispatch line, got {len(frame_dispatches)}'

p1 = [p for p in frame_pipes if p.get('pass') == 1]
p2 = [p for p in frame_pipes if p.get('pass') == 2]
p3 = [p for p in frame_pipes if p.get('pass') == 3]
assert len(p1) == 1 and role_conf(p1[0], 'gbuffer') >= 0.85, p1

d = frame_dispatches[0]
assert d.get('after_pass') == 1, d
assert d.get('extent') == [1920, 1088], d
assert role_conf(d, 'compute_upscaler') >= 0.85, d

assert len(p2) == 1 and role_conf(p2[0], 'tonemap') >= 0.85, p2
assert len(p3) == 1
assert p3[0].get('final') is True, p3[0]
assert p3[0].get('draws') == 8, p3[0]
assert p3[0].get('indices') == 48, p3[0]
assert role_conf(p3[0], 'ui_2d') >= 0.85, p3[0]

assert 'after pass 1/3' in summary, summary
assert '-> 1920,1088' in summary, summary
print('semantic_frame: 3 frame_pipelines, 1 frame_dispatch, roles & summary OK')
PY"

echo "test_semantic_frame: OK"
