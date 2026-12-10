#!/usr/bin/env bash
# test_overlay_model.sh [LAYER_DIR]: unit test for the Insert menu's model and draw list.
#
# No Vulkan device and no game: the model is compiled together with implicit_profile.cpp into a
# small binary, an isolated BINE_MODS_CONFIG_DIR supplies the profile, and libbine_upscaler.so is
# copied next to the binary so the "bundled upscaler" path resolves exactly as in the layer.
set -euo pipefail
mkdir -p /tmp/opencode
here=$(cd "$(dirname "$0")" && pwd)
layer_dir=${1:-$here/../../../out/layers}
if [[ ! -f $layer_dir/libbine_upscaler.so ]]; then
    echo "no upscaler build in $layer_dir; run: bash layers/shader_mods/build.sh" >&2
    exit 2
fi
work=$(mktemp -d /tmp/opencode/bine-overlay-model.XXXXXX)
trap 'if [[ ${KEEP_WORK:-0} = 1 ]]; then echo WORKDIR=$work; else rm -rf "$work"; fi' EXIT
cp "$layer_dir/libbine_upscaler.so" "$work/"

nix-shell -p gcc vulkan-headers --run "
    g++ -std=c++20 -O1 -g -Wall -Wextra -Werror -I'$here/..' \
        '$here/test_overlay_model.cpp' '$here/../overlay_model.cpp' \
        '$here/../overlay_ui.cpp' '$here/../implicit_profile.cpp' '$here/../log.cpp' \
        -ldl -o '$work/test_overlay_model'"

clean_env=(-u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG
    -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u SteamGameId -u XDG_CONFIG_HOME
    -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE -u BINE_OVERLAY -u BINE_OVERLAY_KEY
    -u BINE_SHARPNESS -u BINE_RENDER_SCALE -u BINE_SCALE_MODE -u BINE_UPSCALER_BACKEND
    -u BINE_OVERLAY_CTL -u BINE_OVERLAY_STATUS -u BINE_OVERLAY_UPSCALER)
env "${clean_env[@]}" HOME="$work" "$work/test_overlay_model" "$work"
# A second process on the profile "scale_only" saved: an untouched menu must not write
# overlay_upscaler=off, which would disable the profile's scale_mode on the next launch.
env "${clean_env[@]}" HOME="$work" "$work/test_overlay_model" "$work" scale_only
env "${clean_env[@]}" HOME="$work" "$work/test_overlay_model" "$work" scale_saved
# A third-party frame plugin (a denoiser) must not be replaced or suppressed by the menu.
env "${clean_env[@]}" HOME="$work" "$work/test_overlay_model" "$work" denoiser
env "${clean_env[@]}" HOME="$work" "$work/test_overlay_model" "$work" hidden_menu
env "${clean_env[@]}" HOME="$work" "$work/test_overlay_model" "$work" hidden_menu_off
echo "test_overlay_model: OK"
