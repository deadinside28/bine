#!/usr/bin/env bash
# test_rt_denoiser.sh [LAYER_DIR]: the cross-vendor compute RT denoiser plugin
# (out/layers/libbine_rt_denoiser.so) through the real Vulkan loader.
#
#   1. profile: VkLayer_bine_implicit.json + exe_<basename>.conf (no BINE_FRAME_PIPELINE_PLUGIN
#      and no other layer variable in the environment). Four synthetic frames with per-frame Monte
#      Carlo noise: the plugin replaces the game's denoiser; the readback must show >= 4x lower
#      per-region stddev and >= 80% of the step contrast.
#   2. environment mode, same client: the old explicit workflow still reaches the plugin.
#   3. fallback: the depth channel uses D24_UNORM_S8_UINT, which the plugin does not accept. The
#      layer must run the game's own denoiser (the 7.0 readback marker).
#   4. direct: no layer; dlopen the plugin and drive contracts with BINE_FRAME_FLAG_CAMERA_CUT and
#      a contract without normals_roughness. Camera cut must reset the history instead of keeping
#      the previous (dark) frame; the missing channel must return FALLBACK_NATIVE with no command
#      recorded.
set -euo pipefail
mkdir -p /tmp/opencode
here=$(cd "$(dirname "$0")" && pwd)
layer_dir=${1:-$here/../../out/layers}
if [[ ! -f $layer_dir/libbine_rt_denoiser.so ||
      ! -f $layer_dir/implicit/VkLayer_bine_implicit.json ]]; then
    echo "no layer/plugin build in $layer_dir; run: bash layers/shader_mods/build.sh" >&2
    exit 2
fi
work=$(mktemp -d /tmp/opencode/bine-rt-denoiser.XXXXXX)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/spv" "$work/home" "$work/conf" "$work/implicit"
cp "$layer_dir/implicit/VkLayer_bine_implicit.json" "$work/implicit/"
plugin="$layer_dir/libbine_rt_denoiser.so"
client="$work/test_rt_denoiser"

nix-shell -p gcc glslang vulkan-headers vulkan-loader mesa --run "
    glslangValidator -V '$here/shaders/rt_scene.comp' -o '$work/spv/rt_scene.spv' >/dev/null &&
    glslangValidator -V '$here/shaders/rt_game_denoiser.comp' \
        -o '$work/spv/rt_game_denoiser.spv' >/dev/null &&
    g++ -std=c++20 -O1 -Wall -Wextra -I'$here/../../../include' \
        '$here/test_rt_denoiser.cpp' -lvulkan -ldl -o '$client'"

# 1. Profile activation: the loader sees only the implicit manifest; the profile names the plugin.
cat > "$work/conf/exe_test_rt_denoiser.conf" <<CONF
# RT denoiser test profile
enabled=1
plugin=$plugin
plugin_mode=replace
intercept_roles=denoiser
CONF
env -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
    -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u BINE_MODS_CONFIG_DIR -u SteamAppId \
    -u SteamGameId -u XDG_CONFIG_HOME -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
    -u VK_LAYER_PATH -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG \
    HOME="$work/home" VK_ADD_IMPLICIT_LAYER_PATH="$work/implicit" \
    BINE_MODS_CONFIG_DIR="$work/conf" BINE_TEST_LAYER=implicit \
    BINE_SHADER_MODS_LOG="$work/profile.log" \
    "$client" e2e "$work/spv/rt_scene.spv" "$work/spv/rt_game_denoiser.spv" "$plugin" \
    > "$work/profile.out"
grep -q "profile .*exe_test_rt_denoiser.conf: layer active" "$work/profile.log"
grep -q "test_rt_denoiser: e2e OK" "$work/profile.out"
echo "rt_denoiser: implicit profile -> denoised frame OK"

# 2. Environment mode: the classic explicit workflow (no profile directory).
env -u BINE_MODS_CONFIG_DIR -u SteamAppId -u SteamGameId -u XDG_CONFIG_HOME \
    -u VK_ADD_IMPLICIT_LAYER_PATH -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
    HOME="$work/home" VK_LAYER_PATH="$layer_dir" \
    BINE_FRAME_PIPELINE_PLUGIN="$plugin" BINE_FRAME_PLUGIN_MODE=replace \
    BINE_FRAME_INTERCEPT_ROLES=denoiser \
    "$client" e2e "$work/spv/rt_scene.spv" "$work/spv/rt_game_denoiser.spv" "$plugin" \
    > "$work/env.out"
grep -q "test_rt_denoiser: e2e OK" "$work/env.out"
echo "rt_denoiser: environment mode -> denoised frame OK"

# 3. A required channel with an unsupported format: FALLBACK_NATIVE and the native 7.0 marker.
env -u BINE_MODS_CONFIG_DIR -u SteamAppId -u SteamGameId -u XDG_CONFIG_HOME \
    -u VK_ADD_IMPLICIT_LAYER_PATH -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
    HOME="$work/home" VK_LAYER_PATH="$layer_dir" \
    BINE_FRAME_PIPELINE_PLUGIN="$plugin" BINE_FRAME_PLUGIN_MODE=replace \
    BINE_FRAME_INTERCEPT_ROLES=denoiser \
    "$client" fallback "$work/spv/rt_scene.spv" "$work/spv/rt_game_denoiser.spv" "$plugin" \
    > "$work/fallback.out"
grep -q "fallback: native denoiser marker=7.0" "$work/fallback.out"
grep -q "test_rt_denoiser: fallback OK" "$work/fallback.out"
echo "rt_denoiser: unsupported required channel -> FALLBACK_NATIVE OK"

# 4. Direct plugin calls: camera cut and a contract without normals_roughness.
env -u VK_LAYER_PATH -u VK_ADD_IMPLICIT_LAYER_PATH -u VK_INSTANCE_LAYERS \
    -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_MODS_CONFIG_DIR -u SteamAppId -u SteamGameId \
    -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
    BINE_TEST_LAYER=none \
    "$client" direct "$work/spv/rt_scene.spv" "$work/spv/rt_game_denoiser.spv" "$plugin" \
    > "$work/direct.out"
# The client asserts the value tolerance itself (mean > 0.7 after the cut); this only proves the
# step ran. A fixed "mean=0.9" grep was wrong because the client prints %.4f.
grep -q "direct camera-cut-b: mean=" "$work/direct.out"
grep -q "direct fallback: recorded nothing" "$work/direct.out"
grep -q "test_rt_denoiser: direct OK" "$work/direct.out"
echo "rt_denoiser: camera cut resets history, missing normals falls back OK"

echo "test_rt_denoiser: OK"
