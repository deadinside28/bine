#!/usr/bin/env bash
# test_frame_pipeline_sdk.sh [LAYER_DIR]: headless frame pipeline SDK test through the real
# VK_LAYER_BINE_shader_mods. It builds the dummy plugin, records the four frame scenarios and
# checks the frame_contract log, channel qualities and the plugin suppression/fallback readback:
#
#   GAME_UPSCALER           G-buffer -> denoiser_ray.comp -> upscale.comp -> tonemap -> UI
#   GAME_TAA                G-buffer -> taa.comp -> tonemap -> UI
#   TRANSLATOR_AUGMENTED    the TAA frame with BINE_FRAME_CAMERA_META
#   SYNTHESIZED_LAYER       fullscreen+flat -> UI (legacy renderer, no temporal roles)
#   plugin-only             the upscaler frame twice, with neither BINE_SHADER_CATALOG nor
#                           BINE_SHADER_FRAMES: the plugin must intercept every frame in memory
#
# A wrong key, a missing channel or a lost fallback shows up as a readback mismatch (42/43 when the
# plugin replaced the pass, 7.0 when the native denoiser shader ran).
set -euo pipefail
mkdir -p /tmp/opencode
here=$(cd "$(dirname "$0")" && pwd)
layer_dir=${1:-$here/../../out/layers}
if [[ ! -f $layer_dir/VkLayer_bine_shader_mods.json || ! -f $layer_dir/libbine_shader_mods.so ||
    ! -x $layer_dir/bine-shader-catalog ]]; then
    echo "no layer build in $layer_dir; run: bash layers/shader_mods/build.sh" >&2
    exit 2
fi
work=$(mktemp -d /tmp/opencode/bine-frame-pipeline.XXXXXX)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/spv"

shaders=(fullscreen.vert gbuffer.frag denoiser_ray.comp upscale.comp taa.comp tonemap_lut.frag
         flat.frag ui.vert ui.frag)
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
        '$here/dummy_frame_plugin.cpp' -o '$work/libdummy_frame_plugin.so' && \
    g++ -std=c++20 -O1 -Wall -Wextra -I'$here/../../../include' -I'$here/..' \
        '$here/test_frame_contract.cpp' '$here/../frame_contract.cpp' \
        '$here/../synthesized_upscale.cpp' \
        '$here/../shader_json.cpp' '$here/../shader_roles.cpp' '$here/../spirv_info.cpp' \
        '$here/../implicit_profile.cpp' '$here/../overlay_model.cpp' '$here/../log.cpp' \
        -o '$work/test_frame_contract'"

# The ABI header must stay valid C11 and C++20. The C11 program also checks the caps protocol:
# unknown channel bits, a required missing channel and out-of-range channel indices must be
# rejected without reading past the channel table. UBSan runs the same program.
cat > "$work/c11_check.c" <<'C'
#include <bine/frame_pipeline_sdk.h>

int main(void) {
    bine_frame_contract_t contract;
    bine_frame_plugin_caps_t caps;
    bine_frame_contract_init(&contract);
    bine_frame_plugin_caps_init(&caps);
    if (contract.struct_size != sizeof(contract) ||
        contract.abi_version != BINE_FRAME_PIPELINE_SDK_VERSION ||
        caps.struct_size != sizeof(caps)) {
        return 1;
    }
    if (bine_frame_contract_has_channel(&contract, BINE_FRAME_CHANNEL_DEPTH)) {
        return 2;
    }
    if (BINE_FRAME_PLUGIN_CAPS_MIN_V1_SIZE != 36u ||
        BINE_FRAME_PLUGIN_CAPS_MIN_V1_SIZE >= sizeof(caps)) {
        return 3;
    }
    /* Every image channel starts MISSING and carries this build's struct_size/abi_version. */
    for (unsigned int channel = 0; channel < BINE_FRAME_CHANNEL_IMAGE_COUNT; ++channel) {
        const bine_frame_image_slot_t* slot =
            bine_frame_contract_channel_const(&contract, (bine_frame_channel_t)channel);
        if (slot == NULL || slot->quality != BINE_CHANNEL_MISSING ||
            slot->struct_size != sizeof(*slot) ||
            slot->abi_version != BINE_FRAME_PIPELINE_SDK_VERSION ||
            slot->image != VK_NULL_HANDLE || slot->view != VK_NULL_HANDLE) {
            return 4;
        }
    }
    if (bine_frame_channel_bit((bine_frame_channel_t)200) != 0u) {
        return 5;
    }
    contract.active_role = BINE_FRAME_ROLE_DENOISER;
    caps.roles = BINE_FRAME_ROLE_DENOISER;
    /* Unknown channel bits (any bit at or above BINE_FRAME_CHANNEL_COUNT) are not satisfiable. */
    caps.required_channels = ((uint64_t)1u) << 63;
    if (bine_frame_plugin_caps_accept(&caps, &contract)) {
        return 6;
    }
    caps.required_channels = BINE_FRAME_KNOWN_CHANNELS_MASK | (((uint64_t)1u) << 40);
    if (bine_frame_plugin_caps_accept(&caps, &contract)) {
        return 7;
    }
    /* No requirement is acceptable; a known required channel that is MISSING is not. */
    caps.required_channels = 0u;
    if (!bine_frame_plugin_caps_accept(&caps, &contract)) {
        return 8;
    }
    caps.required_channels = bine_frame_channel_bit(BINE_FRAME_CHANNEL_COLOR_UNRESOLVED);
    if (bine_frame_plugin_caps_accept(&caps, &contract)) {
        return 9;
    }
    /* The same channel at ESTIMATED passes only when the plugin accepts estimates. */
    bine_frame_image_slot_t* colour = bine_frame_contract_channel(
        &contract, BINE_FRAME_CHANNEL_COLOR_UNRESOLVED);
    colour->quality = BINE_CHANNEL_ESTIMATED;
    caps.accept_estimated = 1u;
    if (!bine_frame_plugin_caps_accept(&caps, &contract)) {
        return 10;
    }
    caps.accept_estimated = 0u;
    if (bine_frame_plugin_caps_accept(&caps, &contract)) {
        return 11;
    }
    /* A different role means the caps do not apply to this contract. */
    contract.active_role = BINE_FRAME_ROLE_TAA;
    if (bine_frame_plugin_caps_accept(&caps, &contract)) {
        return 12;
    }
    return 0;
}
C
nix-shell -p gcc vulkan-headers --run "
    gcc -std=c11 -Wall -Wextra -Werror -I'$here/../../../include' '$work/c11_check.c' \
        -o '$work/c11_check' && '$work/c11_check' && \
    gcc -std=c11 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all \
        -I'$here/../../../include' '$work/c11_check.c' -o '$work/c11_check_ubsan' && \
        '$work/c11_check_ubsan' && \
    gcc -std=c99 -pedantic -Wall -Wextra -Werror -I'$here/../../../include' -fsyntax-only -x c \
        '$here/../../../include/bine/frame_plugin.h' && \
    g++ -std=c++20 -Wall -Wextra -Werror -I'$here/../../../include' -fsyntax-only -x c++ \
        '$here/../../../include/bine/frame_plugin.h' && \
    g++ -std=c++20 -Wall -Wextra -Werror -I'$here/../../../include' -fsyntax-only -x c++ \
        '$here/../../../include/bine/frame_pipeline_sdk.h'"

cat > "$work/meta_unit.txt" <<'META'
dt=0.02
jitter=0.25,-0.25
prev_jitter=0.25,-0.25
mv_scale=1,-1
near=0.05
far=250
pre_exposure=3.0
flags=reversed_z,jitter_ndc,camera_cut
view=2,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1
proj=1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1
inv_view_proj=1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1
prev_view_proj=1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1
META
: > "$work/meta_empty.txt"
cat > "$work/meta_garbage.txt" <<'META'
flags=reversed_z,unknown_flag
jitter=garbage
dt=soon
near=
META

# FrameContractBuilder unit test: IN_RENDER_PASS, denoised_output from a fragment denoiser,
# COLOR_UNRESOLVED not replaced by a sampled texture, format widths, role bits, and broken vs
# valid translator metadata (each mode in its own process because the layer resolves env once).
"$work/test_frame_contract"
env -u BINE_FRAME_CAMERA_META -u BINE_FRAME_SCENARIO_HINT \
    BINE_FRAME_CAMERA_META="$work/does-not-exist.txt" "$work/test_frame_contract" broken
env -u BINE_FRAME_SCENARIO_HINT BINE_FRAME_CAMERA_META="$work/meta_unit.txt" \
    "$work/test_frame_contract" valid
# A readable but empty file must not become translator metadata; a file with one recognized
# field and broken values must stay ESTIMATED with its known flags only.
env -u BINE_FRAME_CAMERA_META -u BINE_FRAME_SCENARIO_HINT \
    BINE_FRAME_CAMERA_META="$work/meta_empty.txt" "$work/test_frame_contract" empty
env -u BINE_FRAME_SCENARIO_HINT BINE_FRAME_CAMERA_META="$work/meta_garbage.txt" \
    "$work/test_frame_contract" garbage
env -u BINE_FRAME_CAMERA_META BINE_FRAME_SCENARIO_HINT=translator \
    "$work/test_frame_contract" hint
# Scenario 4 camera hooks: dynamic UBO offsets and per-device ForgetDevice.
env -u BINE_FRAME_CAMERA_META -u BINE_FRAME_SCENARIO_HINT BINE_UPSCALER_ROLE=synthesized \
    "$work/test_frame_contract" hooks
# IsInsertionPoint with the UI veto on (default) and lifted (ui_bypass=0): separate processes, the
# layer resolves the profile once.
env -u BINE_FRAME_CAMERA_META -u BINE_FRAME_SCENARIO_HINT -u BINE_UPSCALER_UI_BYPASS \
    BINE_UPSCALER_ROLE=synthesized "$work/test_frame_contract" ui_on
env -u BINE_FRAME_CAMERA_META -u BINE_FRAME_SCENARIO_HINT BINE_UPSCALER_ROLE=synthesized \
    BINE_UPSCALER_UI_BYPASS=0 "$work/test_frame_contract" ui_off
# Scenario 4 pillarbox: a deferred graphics composite with a 1440x1080 region inside 2560x1080,
# scene fallback channels and a render-resolution HUD pass before the composite.
env -u BINE_FRAME_CAMERA_META -u BINE_FRAME_SCENARIO_HINT -u BINE_UPSCALER_UI_BYPASS \
    BINE_UPSCALER_ROLE=synthesized "$work/test_frame_contract" pillarbox
env -u BINE_FRAME_CAMERA_META -u BINE_FRAME_SCENARIO_HINT -u BINE_UPSCALER_UI_BYPASS \
    BINE_UPSCALER_ROLE=synthesized BINE_SCALE_MODE=drs_viewport BINE_RENDER_SCALE=0.5 \
    BINE_UPSCALER_JITTER_MODE=projection BINE_UPSCALER_BACKEND=fsr3 \
    "$work/test_frame_contract" jitter_native_aa
env -u BINE_FRAME_CAMERA_META -u BINE_FRAME_SCENARIO_HINT -u BINE_UPSCALER_UI_BYPASS \
    BINE_UPSCALER_ROLE=synthesized BINE_SCALE_MODE=drs_viewport BINE_RENDER_SCALE=1.0 \
    BINE_UPSCALER_JITTER_MODE=projection BINE_UPSCALER_BACKEND=spatial \
    "$work/test_frame_contract" native_aa_spatial

# The offline catalog is the same role table: denoiser_ray.comp must be a confident denoiser,
# not a temporal upscaler.
"$layer_dir/bine-shader-catalog" "$work/classify.jsonl" "$work/spv" > "$work/classify.txt"
nix-shell -p python3 --run "python3 - '$work/classify.jsonl' <<'PY'
import json
import sys
rows = [json.loads(line) for line in open(sys.argv[1], encoding='utf-8') if line.strip()]
module = next(row for row in rows if row.get('name') == 'denoiser_ray.comp')
roles = {role['role']: role['confidence'] for role in module.get('roles', [])}
assert roles.get('denoiser', 0.0) >= 0.85, roles
assert roles.get('compute_upscaler', 0.0) < 0.80, roles
print('offline classify: denoiser %.2f' % roles['denoiser'])
PY"

cat > "$work/meta.txt" <<'META'
dt=0.016
jitter=0.25,-0.25
prev_jitter=0.25,-0.25
mv_scale=1,-1
near=0.1
far=500
pre_exposure=2.0
flags=reversed_z,jitter_ndc
view=1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1
proj=1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1
inv_view_proj=1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1
prev_view_proj=1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1
META

plugin=$work/libdummy_frame_plugin.so
run_client() { # catalog plugin plugin_mode dummy_mode dummy_require hint meta log -- shaders...
    local catalog=$1 plugin_path=$2 plugin_mode=$3 dummy_mode=$4 dummy_require=$5
    local hint=$6 meta=$7 log=$8
    shift 8
    env VK_LAYER_PATH="$layer_dir" \
        BINE_TEST_BIND_SETS_FIRST="${BINE_TEST_BIND_SETS_FIRST:-}" \
        BINE_SHADER_CATALOG="$catalog" BINE_SHADER_FRAMES=1:1 \
        BINE_SHADER_FRAMES_SWAPCHAIN=last \
        BINE_FRAME_PIPELINE_PLUGIN="$plugin_path" BINE_FRAME_PLUGIN_MODE="$plugin_mode" \
        BINE_FRAME_SCENARIO_HINT="$hint" BINE_FRAME_CAMERA_META="$meta" \
        BINE_DUMMY_PLUGIN_MODE="$dummy_mode" BINE_DUMMY_PLUGIN_LOG="$log" \
        BINE_DUMMY_PLUGIN_REQUIRE="$dummy_require" \
        "$work/test_frame_pipeline_sdk" "$@"
}

# A plugin-only run: no BINE_SHADER_CATALOG and no BINE_SHADER_FRAMES. The layer must capture
# every frame in memory, call the plugin on each one and suppress the native dispatch. reset=1
# resets the command/descriptor pools between frames and re-allocates the descriptor sets.
run_plugin_only_client() { # log frames reset shaders...
    local log=$1
    local frames=$2
    local reset=$3
    shift 3
    env -u BINE_SHADER_CATALOG -u BINE_SHADER_FRAMES \
        VK_LAYER_PATH="$layer_dir" BINE_SHADER_FRAMES_SWAPCHAIN=last \
        BINE_FRAME_PIPELINE_PLUGIN="$plugin" BINE_FRAME_PLUGIN_MODE=replace \
        BINE_FRAME_INTERCEPT_ROLES= BINE_FRAME_SCENARIO_HINT= BINE_FRAME_CAMERA_META= \
        BINE_DUMMY_PLUGIN_MODE=executed BINE_DUMMY_PLUGIN_LOG="$log" \
        BINE_DUMMY_PLUGIN_REQUIRE= BINE_TEST_FRAMES="$frames" \
        BINE_TEST_RESET_POOLS="$reset" \
        "$work/test_frame_pipeline_sdk" "$@"
}

upscaler_shaders=("$work/spv/fullscreen.vert.spv" "$work/spv/gbuffer.frag.spv"
                  "$work/spv/denoiser_ray.comp.spv" "$work/spv/upscale.comp.spv"
                  "$work/spv/tonemap_lut.frag.spv" "$work/spv/ui.vert.spv"
                  "$work/spv/ui.frag.spv")
taa_shaders=("$work/spv/fullscreen.vert.spv" "$work/spv/gbuffer.frag.spv"
             "$work/spv/taa.comp.spv" "$work/spv/tonemap_lut.frag.spv"
             "$work/spv/ui.vert.spv" "$work/spv/ui.frag.spv")
legacy_shaders=("$work/spv/fullscreen.vert.spv" "$work/spv/flat.frag.spv"
                "$work/spv/ui.vert.spv" "$work/spv/ui.frag.spv")

run_client "$work/exec.jsonl" "$plugin" replace executed "" "" "" "$work/exec.plugin" \
    upscaler "${upscaler_shaders[@]}" > "$work/exec.out"
run_plugin_only_client "$work/plugin_only.plugin" 2 0 upscaler "${upscaler_shaders[@]}" \
    > "$work/plugin_only.out"
run_client "$work/fallback.jsonl" "$plugin" replace fallback "" "" "" "$work/fallback.plugin" \
    upscaler "${upscaler_shaders[@]}" > "$work/fallback.out"
# The legal Vulkan order vkCmdBindDescriptorSets(layoutB) -> vkCmdBindPipeline(pipeB): the sets
# bound for the upscaler layout must survive the pipeline bind, keep the channels EXACT and let
# the plugin replace the pass instead of falling back with a cleared descriptor state.
BINE_TEST_BIND_SETS_FIRST=1 run_client "$work/bind_first.jsonl" "$plugin" replace executed "" "" \
    "" "$work/bind_first.plugin" upscaler "${upscaler_shaders[@]}" > "$work/bind_first.out"
run_client "$work/skip.jsonl" "$plugin" replace executed exposure "" "" "$work/skip.plugin" \
    upscaler "${upscaler_shaders[@]}" > "$work/skip.out"
run_client "$work/taa.jsonl" "" "" "" "" "" "" "" taa "${taa_shaders[@]}" > "$work/taa.out"
run_client "$work/translator.jsonl" "" "" "" "" translator "$work/meta.txt" "" taa \
    "${taa_shaders[@]}" > "$work/translator.out"
run_client "$work/legacy.jsonl" "" "" "" "" "" "" "" legacy "${legacy_shaders[@]}" \
    > "$work/legacy.out"
# query_caps negative paths: a mismatched caps ABI, a truncated caps struct and an unknown channel
# bit must be rejected before init/evaluate; the native pass must run and write its 7.0 marker.
BINE_DUMMY_PLUGIN_CAPS_ABI=2 run_client "$work/caps_abi.jsonl" "$plugin" replace executed "" "" \
    "" "$work/caps_abi.plugin" upscaler "${upscaler_shaders[@]}" > "$work/caps_abi.out"
BINE_DUMMY_PLUGIN_CAPS_SIZE=12 run_client "$work/caps_size.jsonl" "$plugin" replace executed "" \
    "" "" "$work/caps_size.plugin" upscaler "${upscaler_shaders[@]}" > "$work/caps_size.out"
BINE_DUMMY_PLUGIN_CAPS_UNKNOWN=63 run_client "$work/caps_unknown.jsonl" "$plugin" replace \
    executed "" "" "" "$work/caps_unknown.plugin" upscaler "${upscaler_shaders[@]}" \
    > "$work/caps_unknown.out"
# Reset the command/descriptor pools between the two plugin-only frames: the plugin must still
# replace both frames, and the layer's pool bookkeeping must survive re-allocated descriptor sets.
run_plugin_only_client "$work/plugin_reset.plugin" 2 1 upscaler "${upscaler_shaders[@]}" \
    > "$work/plugin_reset.out"

nix-shell -p python3 --run "python3 - '$work' <<'PY'
import json
import os
import sys

work = sys.argv[1]

def load(name):
    path = os.path.join(work, name)
    with open(path, encoding='utf-8') as catalog:
        return [json.loads(line) for line in catalog if line.strip()]

def contracts(rows):
    return [row for row in rows if row.get('type') == 'frame_contract']

def by_role(rows, role):
    found = [row for row in contracts(rows) if row.get('role') == role]
    assert found, f'no frame_contract for role {role}: {rows}'
    return found[-1]

def quality(row, channel):
    return row.get('channel_quality', {}).get(channel, 'missing')

def expect(row, **fields):
    for key, value in fields.items():
        assert row.get(key) == value, f'{key} = {row.get(key)!r}, expected {value!r}: {row}'

# 1. GAME_UPSCALER: both dispatches replaced by the plugin and suppressed in the command buffer.
exec_rows = load('exec.jsonl')
exec_out = open(os.path.join(work, 'exec.out'), encoding='utf-8').read()
assert 'denoiser_output=42.0' in exec_out, exec_out
assert 'upscaler_output=43.0' in exec_out, exec_out
denoiser = by_role(exec_rows, 'denoiser')
expect(denoiser, scenario='game_upscaler', plugin_status='executed', replace=True)
assert quality(denoiser, 'depth') == 'exact', denoiser
assert quality(denoiser, 'normals_roughness') == 'exact', denoiser
assert quality(denoiser, 'denoised_output') == 'exact', denoiser
upscaler = by_role(exec_rows, 'compute_upscaler')
expect(upscaler, scenario='game_upscaler', plugin_status='executed', replace=True)
for channel in ('color_unresolved', 'depth', 'motion_vectors', 'output_color'):
    assert quality(upscaler, channel) == 'exact', (channel, upscaler)
gbuffer = by_role(exec_rows, 'gbuffer')
for channel in ('color_unresolved', 'normals_roughness', 'motion_vectors', 'depth'):
    assert quality(gbuffer, channel) == 'exact', (channel, gbuffer)

# 1b. BindDescriptorSets(layoutB) -> BindPipeline(pipeB): the layout switch must not clear the
# sets bound for pipeB. A cleared state would move the upscaler channels to missing, make the
# plugin decline and leave the native 7.0 marker instead of 42/43.
bind_rows = load('bind_first.jsonl')
bind_out = open(os.path.join(work, 'bind_first.out'), encoding='utf-8').read()
assert 'denoiser_output=42.0' in bind_out, bind_out
assert 'upscaler_output=43.0' in bind_out, bind_out
bind_upscaler = by_role(bind_rows, 'compute_upscaler')
expect(bind_upscaler, scenario='game_upscaler', plugin_status='executed', replace=True)
for channel in ('color_unresolved', 'depth', 'motion_vectors', 'output_color'):
    assert quality(bind_upscaler, channel) == 'exact', (channel, bind_upscaler)

# 2. FALLBACK_NATIVE: the original denoiser dispatch runs and writes its 7.0 marker.
fallback_rows = load('fallback.jsonl')
fallback_out = open(os.path.join(work, 'fallback.out'), encoding='utf-8').read()
assert 'denoiser_output=7.0' in fallback_out, fallback_out
denoiser = by_role(fallback_rows, 'denoiser')
expect(denoiser, scenario='game_upscaler', plugin_status='fallback', replace=False)
plugin_log = open(os.path.join(work, 'fallback.plugin'), encoding='utf-8').read()
assert 'evaluate role=denoiser' in plugin_log and 'status=fallback' in plugin_log, plugin_log

# 3. Missing required channel: the layer does not call evaluate and the native pass runs.
skip_rows = load('skip.jsonl')
skip_out = open(os.path.join(work, 'skip.out'), encoding='utf-8').read()
assert 'denoiser_output=7.0' in skip_out, skip_out
denoiser = by_role(skip_rows, 'denoiser')
expect(denoiser, plugin_status='skipped_channels', replace=False)
skip_log = open(os.path.join(work, 'skip.plugin'), encoding='utf-8').read()
assert 'evaluate role=denoiser' not in skip_log, skip_log

# 4. GAME_TAA: exact temporal inputs, an estimated jitter, missing exposure.
taa_rows = load('taa.jsonl')
taa = by_role(taa_rows, 'taa')
expect(taa, scenario='game_taa', plugin_status='off')
for channel in ('color_unresolved', 'depth', 'motion_vectors', 'history_color',
                'output_color'):
    assert quality(taa, channel) == 'exact', (channel, taa)
assert quality(taa, 'exposure') == 'missing', taa
assert taa.get('jitter_quality') == 'estimated', taa
assert taa.get('camera_quality') == 'estimated', taa

# 5. TRANSLATOR_AUGMENTED: the same frame plus exact translator metadata.
translator_rows = load('translator.jsonl')
translated = contracts(translator_rows)
assert translated and all(row.get('scenario') == 'translator_augmented'
                          for row in translated), translated
taa = by_role(translator_rows, 'taa')
assert taa.get('jitter_quality') == 'exact', taa
assert taa.get('camera_quality') == 'exact', taa
assert (taa.get('flags', 0) & 1) and (taa.get('flags', 0) & 4), taa

# 6. SYNTHESIZED_LAYER: a legacy frame with no temporal/upscaler/denoiser role.
legacy_rows = load('legacy.jsonl')
legacy = contracts(legacy_rows)
assert legacy and all(row.get('scenario') == 'synthesized_layer' for row in legacy), legacy
flat = by_role(legacy_rows, 'fullscreen_vertex')
assert quality(flat, 'output_color') == 'exact', flat
assert quality(flat, 'depth') == 'missing', flat
assert quality(flat, 'exposure') == 'missing', flat
ui = by_role(legacy_rows, 'ui_2d')
assert quality(ui, 'ui_overlay') == 'exact', ui
print('frame_pipeline_sdk: 4 scenarios, suppression/fallback and channel qualities OK')

# 7. Plugin-only continuous mode: no BINE_SHADER_CATALOG and no BINE_SHADER_FRAMES. The layer
#    must capture every frame, call the plugin on both recorded frames and suppress the native
#    dispatch each time; the last frame's readback proves the replacement.
plugin_only_out = open(os.path.join(work, 'plugin_only.out'), encoding='utf-8').read()
assert 'denoiser_output=42.0' in plugin_only_out, plugin_only_out
assert 'upscaler_output=43.0' in plugin_only_out, plugin_only_out
plugin_only_log = open(os.path.join(work, 'plugin_only.plugin'), encoding='utf-8').read()
plugin_only_lines = plugin_only_log.splitlines()
for role in ('denoiser', 'upscaler'):
    calls = [line for line in plugin_only_lines
             if line.startswith(f'evaluate role={role} ') and 'status=executed' in line]
    assert len(calls) == 2, (role, plugin_only_lines)
    frames = {part for line in calls for part in line.split() if part.startswith('frame=')}
    assert frames == {'frame=1', 'frame=2'}, (role, frames, plugin_only_lines)
    assert all('scenario=game_upscaler' in line for line in calls), (role, plugin_only_lines)
print('frame_pipeline_sdk: plugin-only continuous mode replaced 2/2 frames OK')

# 8. query_caps rejection: a mismatched caps ABI, a truncated struct and an unknown channel bit
#    must leave the plugin unusable and the native pass running (7.0), with no evaluate() call.
for name in ('caps_abi', 'caps_size', 'caps_unknown'):
    out = open(os.path.join(work, name + '.out'), encoding='utf-8').read()
    assert 'denoiser_output=7.0' in out, (name, out)
    log_path = os.path.join(work, name + '.plugin')
    log = open(log_path, encoding='utf-8').read() if os.path.exists(log_path) else ''
    assert 'evaluate' not in log and 'init ' not in log, (name, log)
print('frame_pipeline_sdk: caps ABI/size/unknown-bit rejection OK')

# 9. Pool resets between frames: both frames still replaced, no stale command/descriptor state.
reset_out = open(os.path.join(work, 'plugin_reset.out'), encoding='utf-8').read()
assert 'denoiser_output=42.0' in reset_out, reset_out
assert 'upscaler_output=43.0' in reset_out, reset_out
reset_log = open(os.path.join(work, 'plugin_reset.plugin'), encoding='utf-8').read()
for role in ('denoiser', 'upscaler'):
    calls = [line for line in reset_log.splitlines()
             if line.startswith(f'evaluate role={role} ') and 'status=executed' in line]
    frames = {part for line in calls for part in line.split() if part.startswith('frame=')}
    assert frames == {'frame=1', 'frame=2'}, (role, reset_log)
print('frame_pipeline_sdk: command/descriptor pool resets between frames OK')
PY"

for catalog in exec bind_first fallback skip taa translator legacy caps_abi caps_size caps_unknown; do
    nix-shell -p python3 --run "python3 '$here/check_json.py' '$work/$catalog.jsonl'"
done

# Test 1: 72-byte v1 plugin (without query_required_vk_extensions) must be accepted by the host.
cat > "$work/v1_72_plugin.cpp" <<'CPP'
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vulkan/vulkan.h>
#include "bine/frame_plugin.h"

namespace {
struct Vtable72 {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_FRAME_PTR_FIELD(const char *, name);
    uint32_t plugin_version;
    uint32_t reserved;
    BINE_FRAME_PTR_FIELD(BineFramePluginInitFn, init);
    BINE_FRAME_PTR_FIELD(BineFramePluginShutdownFn, shutdown);
    BINE_FRAME_PTR_FIELD(BineFramePluginQueryCapsFn, query_caps);
    BINE_FRAME_PTR_FIELD(BineFramePluginDispatchUpscalerFn, dispatch_upscaler);
    BINE_FRAME_PTR_FIELD(BineFramePluginDispatchDenoiserFn, dispatch_denoiser);
    BINE_FRAME_PTR_FIELD(BineFramePluginDispatchFrameGenFn, dispatch_frame_gen);
};
static_assert(sizeof(Vtable72) == BINE_FRAME_PLUGIN_VTABLE_MIN_V1_SIZE,
              "Vtable72 must be 72 bytes");

struct State {
    PFN_vkCmdClearColorImage cmd_clear = nullptr;
};
State& GetState() { static State s; return s; }
void LogLine(const std::string& line) {
    if (const char* p = std::getenv("BINE_DUMMY_PLUGIN_LOG"); p && *p) {
        std::ofstream f(p, std::ios::app);
        f << line << '\n';
    }
}
int32_t QueryCaps(BineFramePluginCaps* caps) {
    bine_frame_plugin_caps_vtable_init(caps);
    caps->roles = BINE_FRAME_ROLE_UPSCALER | BINE_FRAME_ROLE_RT_DENOISER;
    caps->supported_tiers_mask = 0x1eu;
    caps->accept_estimated = 1;
    return VK_SUCCESS;
}
int32_t Init(const BineFrameHostInfo* host, void** out_ctx) {
    GetState().cmd_clear = reinterpret_cast<PFN_vkCmdClearColorImage>(
        host->get_device_proc_addr(host->device, "vkCmdClearColorImage"));
    *out_ctx = &GetState();
    LogLine("init v1_72");
    return GetState().cmd_clear ? VK_SUCCESS : VK_ERROR_INITIALIZATION_FAILED;
}
void Shutdown(void*) { LogLine("shutdown v1_72"); }
BineFrameEvalStatus ClearImg(State* s, VkCommandBuffer cmd, const BineFrameImage& out, float v) {
    VkClearColorValue c{};
    c.float32[0] = c.float32[1] = c.float32[2] = v;
    c.float32[3] = 1.0f;
    VkImageSubresourceRange r{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageLayout l = out.layout_before != VK_IMAGE_LAYOUT_UNDEFINED
                          ? static_cast<VkImageLayout>(out.layout_before)
                          : VK_IMAGE_LAYOUT_GENERAL;
    s->cmd_clear(cmd, out.image, l, &c, 1, &r);
    return BINE_FRAME_EVAL_EXECUTED;
}
BineFrameEvalStatus DispUp(void* ctx, const BineUpscalerDispatchDesc* d) {
    LogLine("evaluate upscaler v1_72");
    return ClearImg(static_cast<State*>(ctx), d->command_buffer, d->output_colour, 43.0f);
}
BineFrameEvalStatus DispDen(void* ctx, const BineRtDenoiserDispatchDesc* d) {
    LogLine("evaluate denoiser v1_72");
    return ClearImg(static_cast<State*>(ctx), d->command_buffer, d->denoised_out, 42.0f);
}
} // namespace
extern "C" BINE_FRAME_PLUGIN_EXPORT const BineFramePluginVtable* BineFramePluginGetVtable(void) {
    static const Vtable72 v = [] {
        Vtable72 t{};
        t.struct_size = sizeof(t);
        t.abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
        t.name = "v1_72_plugin";
        t.plugin_version = 1;
        t.init = Init;
        t.shutdown = Shutdown;
        t.query_caps = QueryCaps;
        t.dispatch_upscaler = DispUp;
        t.dispatch_denoiser = DispDen;
        return t;
    }();
    return reinterpret_cast<const BineFramePluginVtable*>(&v);
}
CPP

# Test 2: 80-byte v1.1 plugin with query_required_vk_extensions called before vkCreateDevice
# and sharpness forwarded from BINE_SHARPNESS.
cat > "$work/v11_ext_plugin.cpp" <<'CPP'
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vulkan/vulkan.h>
#include "bine/frame_plugin.h"

namespace {
struct State {
    PFN_vkCmdClearColorImage cmd_clear = nullptr;
};
State& GetState() { static State s; return s; }
void LogLine(const std::string& line) {
    if (const char* p = std::getenv("BINE_DUMMY_PLUGIN_LOG"); p && *p) {
        std::ofstream f(p, std::ios::app);
        f << line << '\n';
    }
}
int32_t QueryVkExts(BineFramePluginVkExtensions* ext) {
    if (ext == nullptr || ext->struct_size < sizeof(*ext) ||
        ext->abi_version != BINE_FRAME_PLUGIN_ABI_VERSION) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const bool need_inst =
        ext->instance_extensions != nullptr && ext->instance_extension_count >= 1;
    const bool need_dev =
        ext->device_extensions != nullptr && ext->device_extension_count >= 1;
    ext->instance_extension_count = 1;
    ext->device_extension_count = 1;
    if (need_inst) {
        ext->instance_extensions[0] = "VK_KHR_get_physical_device_properties2";
        LogLine("query_required_vk_extensions instance");
    }
    if (need_dev) {
        ext->device_extensions[0] = "VK_KHR_create_renderpass2";
        LogLine("query_required_vk_extensions device");
    }
    return VK_SUCCESS;
}
int32_t QueryCaps(BineFramePluginCaps* caps) {
    bine_frame_plugin_caps_vtable_init(caps);
    caps->roles = BINE_FRAME_ROLE_UPSCALER | BINE_FRAME_ROLE_RT_DENOISER;
    caps->supported_tiers_mask = 0x1eu;
    caps->accept_estimated = 1;
    return VK_SUCCESS;
}
int32_t Init(const BineFrameHostInfo* host, void** out_ctx) {
    GetState().cmd_clear = reinterpret_cast<PFN_vkCmdClearColorImage>(
        host->get_device_proc_addr(host->device, "vkCmdClearColorImage"));
    *out_ctx = &GetState();
    LogLine("init v11_ext");
    return GetState().cmd_clear ? VK_SUCCESS : VK_ERROR_INITIALIZATION_FAILED;
}
void Shutdown(void*) { LogLine("shutdown v11_ext"); }
BineFrameEvalStatus ClearImg(State* s, VkCommandBuffer cmd, const BineFrameImage& out, float v) {
    VkClearColorValue c{};
    c.float32[0] = c.float32[1] = c.float32[2] = v;
    c.float32[3] = 1.0f;
    VkImageSubresourceRange r{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageLayout l = out.layout_before != VK_IMAGE_LAYOUT_UNDEFINED
                          ? static_cast<VkImageLayout>(out.layout_before)
                          : VK_IMAGE_LAYOUT_GENERAL;
    s->cmd_clear(cmd, out.image, l, &c, 1, &r);
    return BINE_FRAME_EVAL_EXECUTED;
}
BineFrameEvalStatus DispUp(void* ctx, const BineUpscalerDispatchDesc* d) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "evaluate upscaler sharpness=%.2f",
                  static_cast<double>(d->inputs.sharpness));
    LogLine(buf);
    if (const char* m = std::getenv("BINE_DUMMY_PLUGIN_MODE");
        m != nullptr && std::strcmp(m, "fallback") == 0) {
        return BINE_FRAME_EVAL_FALLBACK_NATIVE;
    }
    return ClearImg(static_cast<State*>(ctx), d->command_buffer, d->output_colour, 43.0f);
}
BineFrameEvalStatus DispDen(void* ctx, const BineRtDenoiserDispatchDesc* d) {
    LogLine("evaluate denoiser v11_ext");
    if (const char* m = std::getenv("BINE_DUMMY_PLUGIN_MODE");
        m != nullptr && std::strcmp(m, "fallback") == 0) {
        return BINE_FRAME_EVAL_FALLBACK_NATIVE;
    }
    return ClearImg(static_cast<State*>(ctx), d->command_buffer, d->denoised_out, 42.0f);
}
} // namespace
extern "C" BINE_FRAME_PLUGIN_EXPORT const BineFramePluginVtable* BineFramePluginGetVtable(void) {
    static const BineFramePluginVtable v = [] {
        BineFramePluginVtable t{};
        t.struct_size = sizeof(t);
        t.abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
        t.name = "v11_ext_plugin";
        t.plugin_version = 1;
        t.init = Init;
        t.shutdown = Shutdown;
        t.query_caps = QueryCaps;
        t.dispatch_upscaler = DispUp;
        t.dispatch_denoiser = DispDen;
        t.query_required_vk_extensions = QueryVkExts;
        return t;
    }();
    return &v;
}
CPP

nix-shell -p gcc vulkan-headers --run "
    g++ -std=c++20 -O1 -Wall -Wextra -fPIC -shared -I'$here/../../../include' \
        '$work/v1_72_plugin.cpp' -o '$work/libv1_72_plugin.so' && \
    g++ -std=c++20 -O1 -Wall -Wextra -fPIC -shared -I'$here/../../../include' \
        '$work/v11_ext_plugin.cpp' -o '$work/libv11_ext_plugin.so'"

run_client "$work/v1_72.jsonl" "$work/libv1_72_plugin.so" replace executed "" "" "" \
    "$work/v1_72.plugin" upscaler "${upscaler_shaders[@]}" > "$work/v1_72.out"

BINE_OVERLAY=1 BINE_SHARPNESS=0.35 \
    BINE_TEST_CHECK_INSTANCE_PROC=vkGetPhysicalDeviceProperties2KHR \
    BINE_TEST_CHECK_DEVICE_PROC=vkCreateRenderPass2KHR \
    BINE_TEST_CHECK_PRESENT_SHARPNESS=1 \
    run_client "$work/v11_ext.jsonl" "$work/libv11_ext_plugin.so" replace executed "" "" "" \
    "$work/v11_ext.plugin" upscaler "${upscaler_shaders[@]}" > "$work/v11_ext.out"

BINE_OVERLAY=1 BINE_SHARPNESS=0.35 BINE_TEST_CHECK_PRESENT_SHARPNESS=1 \
    run_client "$work/v11_fallback_sharp.jsonl" "$work/libv11_ext_plugin.so" replace fallback "" \
    "" "" "$work/v11_fallback_sharp.plugin" upscaler "${upscaler_shaders[@]}" \
    > "$work/v11_fallback_sharp.out"

nix-shell -p python3 --run "python3 - '$work' <<'PY'
import os
import sys

work = sys.argv[1]

v1_out = open(os.path.join(work, 'v1_72.out'), encoding='utf-8').read()
assert 'denoiser_output=42.0' in v1_out, v1_out
assert 'upscaler_output=43.0' in v1_out, v1_out
v1_log = open(os.path.join(work, 'v1_72.plugin'), encoding='utf-8').read()
assert 'init v1_72' in v1_log and 'evaluate upscaler v1_72' in v1_log, v1_log
print('frame_pipeline_sdk: 72-byte v1 plugin accepted OK')

v11_out = open(os.path.join(work, 'v11_ext.out'), encoding='utf-8').read()
assert 'instance_proc=vkGetPhysicalDeviceProperties2KHR present=1' in v11_out, v11_out
assert 'device_proc=vkCreateRenderPass2KHR present=1' in v11_out, v11_out
assert 'denoiser_output=42.0' in v11_out, v11_out
assert 'upscaler_output=43.0' in v11_out, v11_out
assert 'present_rcas_applied=0' in v11_out, v11_out
v11_log = open(os.path.join(work, 'v11_ext.plugin'), encoding='utf-8').read()
lines = v11_log.splitlines()
assert 'query_required_vk_extensions instance' in lines, lines
assert 'query_required_vk_extensions device' in lines, lines
assert 'init v11_ext' in lines, lines
assert (lines.index('query_required_vk_extensions instance') <
        lines.index('query_required_vk_extensions device') <
        lines.index('init v11_ext')), lines
assert 'evaluate upscaler sharpness=0.35' in lines, lines
fb_out = open(os.path.join(work, 'v11_fallback_sharp.out'), encoding='utf-8').read()
assert 'present_rcas_applied=1' in fb_out, fb_out
print('frame_pipeline_sdk: v1.1 instance/device ext + double-sharpness suppression OK')
PY"

echo "test_frame_pipeline_sdk: OK"
