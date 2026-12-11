#!/usr/bin/env bash
# test_descriptor_advanced.sh [LAYER_DIR]: the VKD3D-Proton descriptor paths.
#
#   A. unit: descriptor_bindings.h under a 16k bindless array (binary-search updates, bounded
#      sampling that reaches the last element) and DescriptorBufferTracker with a fake BDA/mapping
#      (opaque bytes -> XXH3 -> VkImageView), plus a live VK_EXT_descriptor_buffer run when the
#      host GPU/driver supports it;
#   B. headless through the real layer: the frame pipeline client writes its descriptors with
#      vkCreateDescriptorUpdateTemplate/vkUpdateDescriptorSetWithTemplate instead of
#      vkUpdateDescriptorSets. The contract must keep its EXACT channels and the plugin must
#      replace the denoiser/upscaler passes (42/43 readback).
set -euo pipefail
mkdir -p /tmp/opencode
here=$(cd "$(dirname "$0")" && pwd)
layer_dir=${1:-$here/../../out/layers}
if [[ ! -f $layer_dir/VkLayer_bine_shader_mods.json || ! -f $layer_dir/libbine_shader_mods.so ]]; then
    echo "no layer build in $layer_dir; run: bash layers/shader_mods/build.sh" >&2
    exit 2
fi
work=$(mktemp -d /tmp/opencode/bine-descriptor.XXXXXX)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/spv"

nix-shell -p gcc xxhash vulkan-headers vulkan-loader mesa --run "
    g++ -std=c++20 -O2 -Wall -Wextra -I'$here/..' '$here/test_descriptor_advanced.cpp' \
        '$here/../descriptor_buffer_tracker.cpp' '$here/../implicit_profile.cpp' \
        '$here/../log.cpp' -lxxhash -lvulkan \
        -o '$work/test_descriptor_advanced'"
env -u VK_LAYER_PATH -u VK_ADD_IMPLICIT_LAYER_PATH -u BINE_SHADER_MODS_LAYER \
    "$work/test_descriptor_advanced"

shaders=(fullscreen.vert gbuffer.frag denoiser_ray.comp upscale.comp tonemap_lut.frag ui.vert
         ui.frag)
commands=""
for shader in "${shaders[@]}"; do
    commands+="glslangValidator -V -o '$work/spv/$shader.spv' '$here/shaders/$shader' >/dev/null && "
done
nix-shell -p gcc glslang vulkan-headers vulkan-loader mesa --run "
    ${commands} \
    g++ -std=c++20 -O1 -Wall -Wextra -Wno-missing-field-initializers \
        -I'$here/../../../include' '$here/test_frame_pipeline_sdk.cpp' -lvulkan \
        -o '$work/test_frame_pipeline_sdk' && \
    g++ -std=c++20 -O1 -Wall -Wextra -fPIC -shared -I'$here/../../../include' \
        '$here/dummy_frame_plugin.cpp' -o '$work/libdummy_frame_plugin.so'"

spv=("$work/spv/fullscreen.vert.spv" "$work/spv/gbuffer.frag.spv"
     "$work/spv/denoiser_ray.comp.spv" "$work/spv/upscale.comp.spv" "$work/spv/tonemap_lut.frag.spv"
     "$work/spv/ui.vert.spv" "$work/spv/ui.frag.spv")

run_client() { # catalog output plugin_log
    local catalog=$1 output=$2 plugin_log=$3
    shift 3
    env -u BINE_MODS_CONFIG_DIR -u SteamAppId -u SteamGameId \
        VK_LAYER_PATH="$layer_dir" \
        BINE_SHADER_CATALOG="$catalog" BINE_SHADER_FRAMES=1:1 \
        BINE_SHADER_FRAMES_SWAPCHAIN=last \
        BINE_FRAME_PIPELINE_PLUGIN="$work/libdummy_frame_plugin.so" \
        BINE_FRAME_PLUGIN_MODE=replace BINE_FRAME_INTERCEPT_ROLES=denoiser,upscaler \
        BINE_DUMMY_PLUGIN_MODE=executed BINE_DUMMY_PLUGIN_LOG="$plugin_log" \
        BINE_TEST_UPDATE_TEMPLATE=1 "$work/test_frame_pipeline_sdk" upscaler "$@" > "$output"
}

run_client "$work/template.jsonl" "$work/template.out" "$work/template.plugin" "${spv[@]}"
grep -q "denoiser_output=42.0" "$work/template.out"
grep -q "upscaler_output=43.0" "$work/template.out"
grep -q "evaluate role=denoiser .*status=executed" "$work/template.plugin"
grep -q "evaluate role=upscaler .*status=executed" "$work/template.plugin"

nix-shell -p python3 --run "python3 - '$work' <<'PY'
import json
import os
import sys

work = sys.argv[1]
rows = [json.loads(line) for line in open(os.path.join(work, 'template.jsonl'),
                                          encoding='utf-8') if line.strip()]
contracts = [row for row in rows if row.get('type') == 'frame_contract']
assert contracts, 'no frame_contract with update templates'
by_role = {}
for row in contracts:
    by_role.setdefault(row.get('role'), []).append(row)

def quality(row, channel):
    return row.get('channel_quality', {}).get(channel, 'missing')

denoiser = by_role.get('denoiser', [])
assert denoiser, by_role.keys()
last = denoiser[-1]
assert last.get('plugin_status') == 'executed', last
assert last.get('replace') is True, last
for channel in ('depth', 'normals_roughness', 'denoised_output'):
    assert quality(last, channel) == 'exact', (channel, last)
upscaler = by_role.get('compute_upscaler', [])
assert upscaler, by_role.keys()
last = upscaler[-1]
assert last.get('plugin_status') == 'executed', last
for channel in ('color_unresolved', 'depth', 'motion_vectors', 'output_color'):
    assert quality(last, channel) == 'exact', (channel, last)
print('descriptor_advanced: update-template channels stay EXACT and the plugin replaced both passes')
PY"

echo "test_descriptor_advanced: OK"
