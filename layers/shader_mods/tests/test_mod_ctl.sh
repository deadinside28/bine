#!/usr/bin/env bash
# test_mod_ctl.sh [LAYER_DIR]: exercises layers/shader_mods/tools/bine-mod-ctl in an isolated
# $HOME / XDG / fake Steam root. No real Steam library, prefix or game is touched.
#
#   1. install-layer / uninstall-layer: only the implicit manifest is installed, with an absolute
#      library path; the explicit manifest never lands in implicit_layer.d; --portable resolves a
#      manifest that sits next to the .so files.
#   2. discover-steam: libraryfolders.vdf + appmanifest_*.acf -> appid/name/installdir/pfx (JSON).
#   3. profile set/enable/disable/list/show, written atomically to the XDG config directory.
#   3b. overlay: command file for the Insert menu (validated values, status, --ctl), atomically
#       written; the layer replays exactly one command per file change.
#   4. proton-dll: add/list/remove round-trip with WINE REGISTRY Version 2 and every other section
#      preserved, immutable user.reg.bine.orig, refreshed user.reg.bine.bak.
#   5. Refusals: protected DLLs (dxgi, d3d11, ntdll) and non-canonical override values.
#   6. Refusal while a wineserver owns the prefix (fake server-* dir and an inherited open fd),
#      with --force as the explicit escape hatch.
#   7. --scan-dir skips d3d11/dxgi/VKD3D and finds custom_mod.dll; --apply writes native,builtin.
set -euo pipefail
mkdir -p /tmp/opencode
here=$(cd "$(dirname "$0")" && pwd)
tool=$here/../tools/bine-mod-ctl
layer_dir=${1:-$here/../../out/layers}
if [[ ! -x $tool ]]; then
    echo "bine-mod-ctl is not executable: $tool" >&2
    exit 2
fi
if [[ ! -f $layer_dir/implicit/VkLayer_bine_implicit.json ||
      ! -f $layer_dir/libbine_shader_mods.so ]]; then
    echo "no layer build in $layer_dir; run: bash layers/shader_mods/build.sh" >&2
    exit 2
fi
work=$(mktemp -d /tmp/opencode/bine-modctl.XXXXXX)
trap 'rm -rf "$work"' EXIT

export HOME="$work/home"
export XDG_CONFIG_HOME="$work/config"
export XDG_DATA_HOME="$work/data"
export BINE_MODS_CONFIG_DIR="$work/config/bine/games"
export BINE_WINE_TMPDIR="$work/wine"
unset BINE_LAYER_DIR 2>/dev/null || true
mkdir -p "$HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$BINE_WINE_TMPDIR"
implicit_d="$XDG_DATA_HOME/vulkan/implicit_layer.d"

layer_dir=$(cd "$layer_dir" && pwd)
real_lib=$layer_dir/libbine_shader_mods.so

# 1. install-layer: implicit manifest only, absolute and existing library path.
"$tool" install-layer --out-dir "$layer_dir" > "$work/install.out"
[[ -f $implicit_d/VkLayer_bine_implicit.json ]]
[[ -f $implicit_d/VkLayer_bine_implicit.x86.json ]]
[[ ! -e $implicit_d/VkLayer_bine_shader_mods.json ]]
[[ ! -e $implicit_d/VkLayer_bine_shader_mods.x86.json ]]
[[ -d $BINE_MODS_CONFIG_DIR ]]
# An unrelated manifest must survive uninstall-layer.
printf '{"file_format_version":"1.2.1","layer":{"name":"VK_LAYER_UNRELATED"}}\n' \
    > "$implicit_d/VkLayer_unrelated.json"
python3 - "$implicit_d/VkLayer_bine_implicit.json" "$real_lib" "$implicit_d/VkLayer_bine_implicit.x86.json" <<'PY'
import json, sys
manifest, library, manifest32 = sys.argv[1:]
for path in (manifest, manifest32):
    data = json.load(open(path))
    layer = data['layer']
    assert layer['name'] == 'VK_LAYER_BINE_implicit', layer
    assert layer['library_path'].startswith('/'), layer
    assert layer['library_path'].endswith('.so'), layer
    assert layer['type'] == 'GLOBAL', layer
assert json.load(open(manifest))['layer']['library_path'] == library
PY
# The .x86 manifest must point at the 32-bit library, not the 64-bit one.
python3 - "$implicit_d/VkLayer_bine_implicit.x86.json" "$layer_dir/libbine_shader_mods.x86.so" <<'PY'
import json, sys
manifest, library = sys.argv[1:]
assert json.load(open(manifest))['layer']['library_path'] == library
PY
"$tool" uninstall-layer > "$work/uninstall.out"
[[ ! -e $implicit_d/VkLayer_bine_implicit.json ]]
[[ ! -e $implicit_d/VkLayer_bine_implicit.x86.json ]]
[[ -f $implicit_d/VkLayer_unrelated.json ]]
echo "mod_ctl: install-layer/uninstall-layer OK"

# 1b. --portable: a self-contained bundle with the manifest next to the .so files.
mkdir -p "$work/bundle"
ln -s "$real_lib" "$work/bundle/libbine_shader_mods.so"
python3 - "$layer_dir/implicit/VkLayer_bine_implicit.json" "$work/bundle/VkLayer_bine_implicit.json" <<'PY'
import json, sys
source, destination = sys.argv[1:]
data = json.load(open(source))
data['layer']['library_path'] = 'libbine_shader_mods.so'
open(destination, 'w').write(json.dumps(data, indent=4) + '\n')
PY
"$tool" install-layer --portable --out-dir "$work/bundle" > "$work/portable.out"
grep -q "portable bundle" "$work/portable.out"
python3 - "$implicit_d/VkLayer_bine_implicit.json" "$work/bundle/libbine_shader_mods.so" <<'PY'
import json, os, sys
manifest, library = sys.argv[1:]
assert json.load(open(manifest))['layer']['library_path'] == os.path.realpath(library)
PY
"$tool" uninstall-layer > /dev/null
if "$tool" install-layer --portable --out-dir "$work/empty-bundle" 2> "$work/portable.err"; then
    echo "install-layer accepted a bundle without a manifest" >&2; exit 1
fi
grep -q "no VkLayer_bine_implicit.json" "$work/portable.err"
echo "mod_ctl: portable bundle OK"

# 2. discover-steam: two libraries, one game, Proton prefix in the second library.
steam="$work/steam"
library2="$work/library2"
mkdir -p "$steam/steamapps" "$library2/steamapps/compatdata/424242/pfx/drive_c" \
    "$library2/steamapps/common/MetaphorReFantazio"
printf 'WINE REGISTRY Version 2\n' > "$library2/steamapps/compatdata/424242/pfx/user.reg"
cat > "$steam/steamapps/libraryfolders.vdf" <<VDF
"libraryfolders"
{
	"0"
	{
		"path"		"$steam"
		"label"		""
		"apps" { "424242" "4096" }
	}
	"1"
	{
		"path"		"$library2"
		"apps" { "424242" "4096" }
	}
	"contentstatsid"		"1234"
}
VDF
cat > "$library2/steamapps/appmanifest_424242.acf" <<ACF
"AppState"
{
	"appid"		"424242"
	"name"		"Metaphor: ReFantazio"
	"StateFlags"		"4"
	"installdir"		"MetaphorReFantazio"
}
ACF
"$tool" discover-steam --steam-root "$steam" --json > "$work/steam.json"
python3 - "$work/steam.json" "$library2" <<'PY'
import json, sys
document = json.load(open(sys.argv[1]))
library = sys.argv[2]
games = {game['appid']: game for game in document['games']}
game = games['424242']
assert game['name'] == 'Metaphor: ReFantazio', game
assert game['installdir'] == 'MetaphorReFantazio', game
assert game['library_path'] == library, game
assert game['compatdata_pfx'] == library + '/steamapps/compatdata/424242/pfx', game
assert document['steam_roots'], document
PY
"$tool" discover-steam --steam-root "$steam" > "$work/steam.txt"
grep -q "appid=424242" "$work/steam.txt"
grep -q "pfx=.*compatdata/424242/pfx" "$work/steam.txt"
echo "mod_ctl: discover-steam (VDF/ACF/Proton prefix) OK"

# 3. profile set/enable/disable/list/show.
"$tool" profile set steam:424242 enabled=1 plugin=/opt/bine/libbine_upscaler.so \
    intercept_roles=upscaler jitter_mode=viewport > "$work/profile_set.out"
profile="$BINE_MODS_CONFIG_DIR/steam_424242.conf"
[[ -f $profile ]]
grep -q '^enabled=1$' "$profile"
grep -q '^plugin=/opt/bine/libbine_upscaler.so$' "$profile"
# set keeps unrelated keys and comments.
printf '# keep me\nplugin=/tmp/other.so\n' >> "$profile"
"$tool" profile set steam:424242 camera_ubo=0:5:0 > /dev/null
grep -q '^# keep me$' "$profile"
grep -q '^plugin=/tmp/other.so$' "$profile" # the earlier value survives the second set
"$tool" profile disable steam:424242 > /dev/null
grep -q '^enabled=0$' "$profile"
"$tool" profile enable steam:424242 > /dev/null
grep -q '^enabled=1$' "$profile"
"$tool" profile show steam:424242 > "$work/profile_show.out"
grep -q '^camera_ubo=0:5:0$' "$work/profile_show.out"
"$tool" profile list > "$work/profile_list.out"
grep -q "steam_424242.conf: enabled=1" "$work/profile_list.out"
# `profile list` must agree with the layer's ParseEnabled(): only 1/true/yes/on (case-sensitive)
# turn it on; a typo or unknown word leaves the layer off.
for word in on yes true Yes maybe; do
    printf 'enabled=%s\n' "$word" > "$BINE_MODS_CONFIG_DIR/exe_enabled_$word.conf"
done
"$tool" profile list > "$work/profile_list2.out"
for word in on yes true; do
    grep -q "exe_enabled_$word.conf: enabled=1" "$work/profile_list2.out"
done
for word in Yes maybe; do
    grep -q "exe_enabled_$word.conf: enabled=0" "$work/profile_list2.out"
done
rm -f "$BINE_MODS_CONFIG_DIR"/exe_enabled_*.conf
"$tool" profile set exe:game.exe plugin=/tmp/exe.so scale_mode=drs_viewport render_scale=0.5 > /dev/null
[[ -f $BINE_MODS_CONFIG_DIR/exe_game.exe.conf ]]
grep -q '^scale_mode=drs_viewport$' "$BINE_MODS_CONFIG_DIR/exe_game.exe.conf"
grep -q '^render_scale=0.5$' "$BINE_MODS_CONFIG_DIR/exe_game.exe.conf"
"$tool" profile set exe:game.exe scale_mode=swapchain_upscale render_scale=0.25 > /dev/null
grep -q '^scale_mode=swapchain_upscale$' "$BINE_MODS_CONFIG_DIR/exe_game.exe.conf"
"$tool" profile set exe:game.exe scale_mode=native_split render_scale=1.0 > /dev/null
grep -q '^scale_mode=native_split$' "$BINE_MODS_CONFIG_DIR/exe_game.exe.conf"
if "$tool" profile set exe:game.exe scale_mode=bogus 2> "$work/scale_mode.err"; then
    echo "profile set accepted invalid scale_mode" >&2; exit 1
fi
grep -q "invalid scale_mode" "$work/scale_mode.err"
for bad_scale in 0.1 1.5 abc; do
    if "$tool" profile set exe:game.exe "render_scale=$bad_scale" 2> "$work/render_scale.err"; then
        echo "profile set accepted invalid render_scale=$bad_scale" >&2; exit 1
    fi
    grep -q "invalid render_scale" "$work/render_scale.err"
done
# Atomic writes leave no temp files behind.
if compgen -G "$BINE_MODS_CONFIG_DIR/.*.tmp.*" > /dev/null; then
    echo "profile writer left a temp file" >&2; exit 1
fi
echo "mod_ctl: profile set/enable/disable/list/show OK"

# 3b. overlay: one command per file, validated, read back through status.
export BINE_OVERLAY_CTL="$work/overlay.ctl"
export BINE_OVERLAY_STATUS="$work/overlay.status"
"$tool" overlay toggle > /dev/null
[[ "$(cat "$BINE_OVERLAY_CTL")" = "toggle" ]]
"$tool" overlay preset=quality > /dev/null
[[ "$(cat "$BINE_OVERLAY_CTL")" = "preset=quality" ]]
"$tool" overlay preset=0.59 > /dev/null
[[ "$(cat "$BINE_OVERLAY_CTL")" = "preset=0.59" ]]
"$tool" overlay sharpness=0.55 > /dev/null
[[ "$(cat "$BINE_OVERLAY_CTL")" = "sharpness=0.55" ]]
"$tool" overlay render_scale=0.67 > /dev/null
[[ "$(cat "$BINE_OVERLAY_CTL")" = "render_scale=0.67" ]]
"$tool" overlay upscaler=external > /dev/null
[[ "$(cat "$BINE_OVERLAY_CTL")" = "upscaler=external" ]]
"$tool" overlay scale_mode=swapchain_upscale > /dev/null
[[ "$(cat "$BINE_OVERLAY_CTL")" = "scale_mode=swapchain_upscale" ]]
# The layer replays every line of the file, so a command must replace the previous one.
[[ "$(wc -l < "$BINE_OVERLAY_CTL")" -eq 1 ]]
for bad in preset=bogus preset=0.1 sharpness=1.5 sharpness=abc render_scale=2.0 \
           upscaler=nope scale_mode=stretched nonsense; do
    if "$tool" overlay "$bad" 2> "$work/overlay_bad.err"; then
        echo "overlay accepted invalid command $bad" >&2; exit 1
    fi
done
# status without a running game is an environment error, not a silent success.
if "$tool" overlay status > "$work/overlay_status.out" 2> "$work/overlay_status.err"; then
    echo "overlay status succeeded without an overlay.status file" >&2; exit 1
fi
grep -q "no overlay status" "$work/overlay_status.err"
printf 'open=1\npreset=0.50\nrender_scale=0.50\nsharpness=0.25\n' > "$BINE_OVERLAY_STATUS"
"$tool" overlay status > "$work/overlay_status.out"
grep -q '^render_scale=0.50$' "$work/overlay_status.out"
grep -q '^sharpness=0.25$' "$work/overlay_status.out"
# --ctl overrides the environment; the default path follows XDG_RUNTIME_DIR.
"$tool" overlay --ctl "$work/other.ctl" close > /dev/null
[[ "$(cat "$work/other.ctl")" = "close" ]]
env -u BINE_OVERLAY_CTL XDG_RUNTIME_DIR="$work/run" "$tool" overlay escape > /dev/null
[[ "$(cat "$work/run/bine/overlay.ctl")" = "escape" ]]
if compgen -G "$work/.*.tmp.*" > /dev/null; then
    echo "overlay writer left a temp file" >&2; exit 1
fi
echo "mod_ctl: overlay commands, validation, status and --ctl OK"

# 4. proton-dll add/list/remove with a realistic user.reg (CRLF, other sections).
pfx="$work/pfx"
mkdir -p "$pfx/drive_c"
reg="$pfx/user.reg"
printf 'WINE REGISTRY Version 2\r\n;; All keys relative to \\\\User\\\\S-1-5-21-0-0-0-1000\r\n\r\n[Software\\\\Wine\\\\AppDefaults\\\\other.exe\\\\DllOverrides] 1700000000\r\n"winmm"="native"\r\n\r\n[Software\\\\Other\\\\Key]\r\n"kept"="yes"\r\n' > "$reg"
cp "$reg" "$work/user.reg.snapshot"
"$tool" proton-dll "$pfx" --exe game.exe --add custom_mod=native,builtin > "$work/add.out"
grep -q '"custom_mod"="native,builtin"' "$reg"
grep -q '^WINE REGISTRY Version 2' "$reg"
grep -q '"winmm"="native"' "$reg"
grep -q '"kept"="yes"' "$reg"
cmp -s "$pfx/user.reg.bine.orig" "$work/user.reg.snapshot"
cmp -s "$pfx/user.reg.bine.bak" "$work/user.reg.snapshot"
# Second edit: .orig stays the first snapshot, .bak becomes the state before this edit.
cp "$reg" "$work/user.reg.before_second"
"$tool" proton-dll "$pfx" --exe game.exe --add second_mod=builtin > /dev/null
cmp -s "$pfx/user.reg.bine.orig" "$work/user.reg.snapshot"
cmp -s "$pfx/user.reg.bine.bak" "$work/user.reg.before_second"
"$tool" proton-dll "$pfx" --list > "$work/list.out"
grep -q 'custom_mod=native,builtin' "$work/list.out"
grep -q 'second_mod=builtin' "$work/list.out"
"$tool" proton-dll "$pfx" --exe game.exe --remove second_mod > /dev/null
"$tool" proton-dll "$pfx" --exe game.exe --remove custom_mod > /dev/null
# The added DllOverrides section is gone again; the rest of the registry is intact.
if grep -q 'game.exe' "$reg"; then
    echo "remove left the game.exe DllOverrides section behind" >&2; cat "$reg" >&2; exit 1
fi
cmp -s "$reg" "$work/user.reg.snapshot"
echo "mod_ctl: proton-dll add/list/remove round-trip, .orig/.bak and headers OK"

# 5. Protected DLLs and invalid override values.
for dll in dxgi d3d11 ntdll; do
    if "$tool" proton-dll "$pfx" --exe game.exe --add "$dll=native" 2> "$work/protected.err"; then
        echo "protected DLL $dll was accepted without --allow-protected" >&2; exit 1
    fi
    grep -q "protected" "$work/protected.err"
    grep -q "$dll" "$work/protected.err"
done
if "$tool" proton-dll "$pfx" --exe game.exe --add dxgi=whatever --allow-protected \
        2> "$work/invalid.err"; then
    echo "invalid override value was accepted" >&2; exit 1
fi
grep -q "invalid DllOverride" "$work/invalid.err"
"$tool" proton-dll "$pfx" --exe game.exe --add dxgi=native --allow-protected > /dev/null
grep -q '"dxgi"="native"' "$reg"
"$tool" proton-dll "$pfx" --exe game.exe --remove dxgi --allow-protected > /dev/null
cmp -s "$reg" "$work/user.reg.snapshot"
echo "mod_ctl: protected DLL and override validation OK"

# 6. Active wineserver: a fake server socket directory and a process holding an open prefix file.
read -r dev ino < <(python3 -c 'import os,sys; s=os.stat(sys.argv[1]); print(s.st_dev, s.st_ino)' "$pfx")
mkdir -p "$BINE_WINE_TMPDIR/.wine-$(id -u)/server-$dev-$ino"
if "$tool" proton-dll "$pfx" --exe game.exe --add socket_mod=native 2> "$work/server.err"; then
    echo "proton-dll wrote the registry while a wineserver socket dir existed" >&2; exit 1
fi
grep -q "in use" "$work/server.err"
"$tool" proton-dll "$pfx" --exe game.exe --add socket_mod=native --force > /dev/null
"$tool" proton-dll "$pfx" --exe game.exe --remove socket_mod --force > /dev/null
rm -rf "$BINE_WINE_TMPDIR/.wine-$(id -u)"
# A live process that has a prefix file open (what wineserver and the game itself do).
( exec 9<"$reg"; env WINEPREFIX="$pfx" sleep 30 & echo $! > "$work/sleeper.pid" )
sleep 0.2
if "$tool" proton-dll "$pfx" --exe game.exe --add fd_mod=native 2> "$work/fd.err"; then
    echo "proton-dll wrote the registry while a process held the prefix open" >&2; exit 1
fi
grep -q "in use" "$work/fd.err"
"$tool" proton-dll "$pfx" --exe game.exe --add fd_mod=native --force > /dev/null
# Still held open: removing the key must also need the explicit --force.
"$tool" proton-dll "$pfx" --exe game.exe --remove fd_mod --force > /dev/null
"$tool" proton-dll "$pfx" --exe game.exe --add fd_mod=native --force > /dev/null
kill "$(cat "$work/sleeper.pid")" 2>/dev/null || true
sleep 0.1
"$tool" proton-dll "$pfx" --exe game.exe --remove fd_mod > /dev/null
cmp -s "$reg" "$work/user.reg.snapshot"
echo "mod_ctl: active wineserver refusal and --force OK"

# 7. --scan-dir: ignore protected/DXVK/VKD3D, find the user mod.
scan="$work/scan"
mkdir -p "$scan"
# Minimal PE images: MZ, e_lfanew = 64 at offset 60, then "PE\0\0". Real mods always have this
# header; --scan-dir must ignore anything else that merely ends in .dll.
python3 - "$scan" <<'PYEOF'
import pathlib, sys
root = pathlib.Path(sys.argv[1])
pe = b"MZ" + b"\0" * 58 + (64).to_bytes(4, "little") + b"PE\0\0" + b"\0" * 20
for name in ("custom_mod.dll", "d3d11.dll", "dxgi.dll", "d3dcompiler_47.dll", "libvkd3d-1.dll"):
    (root / name).write_bytes(pe)
(root / "fake_text.dll").write_bytes(b"not a portable executable\n")
(root / "mz_only.dll").write_bytes(b"MZ" + b"\0" * 100)  # no PE signature at e_lfanew
(root / "empty.dll").write_bytes(b"")
(root / "readme.txt").write_text("readme")
PYEOF
"$tool" proton-dll "$pfx" --exe game.exe --scan-dir "$scan" > "$work/scan.out"
grep -q 'candidate custom_mod' "$work/scan.out"
if grep -Eq 'candidate (d3d11|dxgi|d3dcompiler_47|libvkd3d-1)' "$work/scan.out"; then
    echo "--scan-dir proposed a protected/DXVK/VKD3D DLL" >&2; cat "$work/scan.out" >&2; exit 1
fi
if grep -Eq 'candidate (fake_text|mz_only|empty)' "$work/scan.out"; then
    echo "--scan-dir proposed a non-PE .dll" >&2; cat "$work/scan.out" >&2; exit 1
fi
# A read-only scan must not rewrite the registry.
cp "$reg" "$work/user.reg.before_scan"
"$tool" proton-dll "$pfx" --exe game.exe --scan-dir "$scan" --apply > "$work/scan_apply.out"
grep -q '"custom_mod"="native,builtin"' "$reg"
if grep -Eq '"(d3d11|dxgi|d3dcompiler_47|libvkd3d-1)"' "$reg"; then
    echo "--scan-dir --apply wrote a protected/DXVK/VKD3D override" >&2; exit 1
fi
"$tool" proton-dll "$pfx" --exe game.exe --remove custom_mod > /dev/null
cmp -s "$reg" "$work/user.reg.snapshot"
echo "mod_ctl: --scan-dir candidates and --apply OK"

echo "test_mod_ctl: OK"
