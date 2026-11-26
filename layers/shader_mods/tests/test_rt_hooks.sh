#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: MIT
#
# test_rt_hooks.sh [LAYER_DIR]: E2E test for VK_KHR_ray_tracing_pipeline interception
# (vkCreateRayTracingPipelinesKHR, vkCmdTraceRaysKHR, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR)
# under VK_LAYER_KHRONOS_validation with 0 VUIDs.
set -euo pipefail
mkdir -p /tmp/opencode
here=$(cd "$(dirname "$0")" && pwd)
layer_dir=${1:-$here/../../out/layers}
if [[ ! -f $layer_dir/VkLayer_bine_shader_mods.json || ! -f $layer_dir/libbine_shader_mods.so ]]; then
    echo "no layer build in $layer_dir; run: bash layers/shader_mods/build.sh" >&2
    exit 2
fi
work=$(mktemp -d /tmp/opencode/bine-rt-hooks.XXXXXX)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/spv" "$work/mods" "$work/home"

cat > "$work/rt_exec.rgen" <<'GLSL'
#version 460
#extension GL_EXT_ray_tracing : require
layout(set = 0, binding = 0, rgba16f) uniform image2D outImage;
void main() {
    imageStore(outImage, ivec2(gl_LaunchIDEXT.xy), vec4(0.25, 0.5, 0.75, 1.0));
}
GLSL

cat > "$work/rt_miss.rmiss" <<'GLSL'
#version 460
#extension GL_EXT_ray_tracing : require
layout(location = 0) rayPayloadInEXT vec4 payload;
void main() {
    payload = vec4(0.0, 0.0, 0.0, 1.0);
}
GLSL

nix-shell -p gcc glslang python3 vulkan-headers vulkan-loader vulkan-validation-layers mesa --run "
    glslangValidator -V --target-env vulkan1.2 '$here/shaders/rt_trace.rgen' \
        -o '$work/spv/rt_trace.rgen.spv' >/dev/null &&
    glslangValidator -V --target-env vulkan1.2 '$work/rt_exec.rgen' \
        -o '$work/spv/rt_exec.rgen.spv' >/dev/null &&
    glslangValidator -V --target-env vulkan1.2 '$work/rt_miss.rmiss' \
        -o '$work/spv/rt_miss.rmiss.spv' >/dev/null &&
    g++ -std=c++20 -O1 -Wall -Wextra -I'$here/..' \
        '$here/test_rt_hooks.cpp' '$here/../spirv_info.cpp' -lvulkan -ldl -o '$work/test_rt_hooks'"

cp "$work/spv/rt_miss.rmiss.spv" "$work/mods/rt_inline_miss.spv"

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

# 1. Frames::Enabled() == false check: vkCmdTraceRays* must return the raw driver function pointer.
env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
    -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_MODS_CONFIG_DIR \
    -u SteamAppId -u SteamGameId -u XDG_CONFIG_HOME -u DISABLE_BINE_MODS \
    -u BINE_SHADER_MODS_LAYER_DISABLE -u VK_ADD_IMPLICIT_LAYER_PATH -u BINE_SHADER_FRAMES \
    HOME="$work/home" DISABLE_MANGOHUD=1 MANGOHUD=0 \
    VK_LAYER_PATH="$layer_dir:$vvl_dir" \
    VK_INSTANCE_LAYERS="VK_LAYER_BINE_shader_mods:VK_LAYER_KHRONOS_validation" \
    BINE_ENABLE_VALIDATION=1 \
    BINE_SHADER_CATALOG="$work/no_frames.jsonl" \
    "$work/test_rt_hooks" --no-frames > "$work/no_frames.out" 2> "$work/no_frames.err"

if grep -E "VUID-|Validation Error:|UNASSIGNED-CoreValidation" "$work/no_frames.out" "$work/no_frames.err" >&2; then
    echo "test_rt_hooks: validation layer reported VUID error(s) in --no-frames mode" >&2
    exit 1
fi

# 2. Full RT pipeline library + deferredOperation + inline stage + TraceRays run.
env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
    -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_MODS_CONFIG_DIR \
    -u SteamAppId -u SteamGameId -u XDG_CONFIG_HOME -u DISABLE_BINE_MODS \
    -u BINE_SHADER_MODS_LAYER_DISABLE -u VK_ADD_IMPLICIT_LAYER_PATH \
    HOME="$work/home" DISABLE_MANGOHUD=1 MANGOHUD=0 \
    VK_LAYER_PATH="$layer_dir:$vvl_dir" \
    VK_INSTANCE_LAYERS="VK_LAYER_BINE_shader_mods:VK_LAYER_KHRONOS_validation" \
    BINE_ENABLE_VALIDATION=1 \
    BINE_SHADER_MODS="$work/mods" \
    BINE_SHADER_CATALOG="$work/rt.jsonl" \
    BINE_SHADER_FRAMES="1:1" \
    BINE_SHADER_FRAMES_SWAPCHAIN="last" \
    "$work/test_rt_hooks" "$work/spv/rt_trace.rgen.spv" "$work/spv/rt_exec.rgen.spv" \
    "$work/spv/rt_miss.rmiss.spv" > "$work/rt.out" 2> "$work/rt.err"

if grep -E "VUID-|Validation Error:|UNASSIGNED-CoreValidation" "$work/rt.out" "$work/rt.err" >&2; then
    echo "test_rt_hooks: validation layer reported VUID error(s)" >&2
    exit 1
fi

if grep -q "rt_inline_miss.*replaced (" "$work/rt.out" "$work/rt.err"; then
    echo "test_rt_hooks: deferred inline stage logged a false 'replaced' message" >&2
    exit 1
fi

grep -q "test_rt_hooks: no-extension gdpa nullptr check OK" "$work/rt.out"

if grep -q "test_rt_hooks: live RT pipeline + vkCmdTraceRaysKHR OK" "$work/rt.out"; then
    grep -q "test_rt_hooks: Frames::Enabled()==false raw driver ptr check OK" "$work/no_frames.out"
    nix-shell -p python3 --run "python3 '$here/check_json.py' '$work/rt.jsonl'"
    nix-shell -p python3 --run "python3 - '$work/rt.jsonl' <<'PY'
import json
import sys

rows = [json.loads(line) for line in open(sys.argv[1], encoding='utf-8') if line.strip()]
modules = [r for r in rows if r.get('kind') == 'module']
pipelines = [r for r in rows if r.get('kind') == 'pipeline' and r.get('pipeline_type') == 'ray_tracing']
dispatches = [r for r in rows if r.get('type') == 'frame_dispatch' and r.get('pipeline_type') == 'ray_tracing']
contracts = [r for r in rows if r.get('type') == 'frame_contract']

assert len(modules) >= 3, f'expected >= 3 RT modules, got {modules}'
assert any(m.get('stage') == 'raygen' and m.get('ray_tracing') is True and
           m.get('ops', {}).get('trace_rays') == 1 for m in modules), modules
assert any(m.get('stage') == 'miss' and m.get('ray_tracing') is True for m in modules), modules
assert not any(m.get('replaced') is True for m in modules), f'deferred stage must not be marked replaced: {modules}'
assert len(pipelines) == 3, f'expected 3 ray_tracing pipelines (direct, deferred library, linked pLibraryInfo), got {pipelines}'
linked = pipelines[2]
assert 'stages' not in linked, f'expected linked pipeline to have no own stages, got {linked}'
lib_stages = {s.get('stage') for s in linked.get('library_stages', [])}
assert lib_stages == {'raygen', 'miss'}, f'expected library_stages {{raygen, miss}} from pLibraryInfo, got {linked}'
linked_roles = {r.get('role') for r in linked.get('roles', [])}
assert 'rt_raygen' in linked_roles and 'rt_hit' in linked_roles, f'expected inherited RT roles on linked pipeline, got {linked}'
assert len(dispatches) == 3, f'expected 3 ray_tracing frame_dispatches (linked direct, linked indirect, deferred direct), got {dispatches}'
assert dispatches[0].get('groups') == [16, 16, 2], dispatches[0]
assert dispatches[0].get('extent') == [16, 16], dispatches[0]
assert {s.get('stage') for s in dispatches[0].get('library_stages', [])} == {'raygen', 'miss'}, dispatches[0]
assert dispatches[1].get('indirect') is True, dispatches[1]
dispatch_roles = {r.get('role') for r in dispatches[0].get('roles', [])}
assert 'rt_raygen' in dispatch_roles and 'rt_hit' in dispatch_roles, dispatches[0]
assert dispatches[2].get('unknown_pipeline') is True, dispatches[2]
assert dispatches[2].get('groups') == [16, 16, 1], dispatches[2]
assert dispatches[2].get('extent') == [16, 16], dispatches[2]
assert len(contracts) == 3, f'expected 3 frame_contracts, got {contracts}'
assert contracts[0].get('role') == 'rt_raygen', contracts[0]
assert contracts[1].get('role') == 'rt_raygen', contracts[1]
assert contracts[0].get('channel_quality', {}).get('output_color') == 'exact', contracts[0]
assert contracts[2].get('role') == '', f'deferred RT dispatch without snapshot must not become upscaler: {contracts[2]}'
assert contracts[2].get('render_extent') == [16, 16], f'expected 16x16 render_extent on deferred RT dispatch: {contracts[2]}'
print('test_rt_hooks: JSONL catalog (modules, ray_tracing pipelines, pLibraryInfo, dispatch, contract) OK')
PY"
fi

echo "test_rt_hooks: OK"
