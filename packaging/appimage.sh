#!/usr/bin/env bash
# SPDX-License-Identifier: LGPL-3.0-or-later
# Builds dist/bine-x86_64.AppImage: the GTK4 / libadwaita launcher, Python 3 and the prebuilt Vulkan
# layer (run `bash layers/shader_mods/build.sh out/layers` first), bundled with their Nix closure
# (nix-appimage: the AppImage mounts its /nix/store with user namespaces, available on SteamOS and
# most desktops). On first use the launcher copies the layer into the portable root's layers/ folder
# and registers the implicit Vulkan manifests (launcher/layer_install.py).
# No proprietary DLLs and no FSR 4.1.1 model data are bundled.
set -euo pipefail
export LC_ALL=C
cd -- "$(dirname -- "$0")/.."
layers_out=${BINE_LAYERS_OUT:-out/layers}
for f in libbine_shader_mods.so libbine_upscaler.so libbine_upscaler_fsr3.so libbine_upscaler_fsr4.so; do
    [[ -f $layers_out/$f ]] || { echo "Build the layer first: bash layers/shader_mods/build.sh $layers_out ($f missing)" >&2; exit 1; }
done
# Stage only the files install needs, outside the Nix source tree. The layer was built in a nix
# shell, so its RUNPATH names build-time store paths that do not exist on other hosts (and would pull
# the whole compiler into the closure): drop the RUNPATH, the loader then uses the host's libraries.
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
stage=$work/layers
mkdir -p "$stage"
for f in libbine_shader_mods.so libbine_shader_mods.x86.so libbine_upscaler.so libbine_upscaler_fsr3.so \
         libbine_upscaler_fsr4.so libbine_rt_denoiser.so bine-shader-catalog; do
    [[ -f $layers_out/$f ]] && install -m755 "$layers_out/$f" "$stage/$f"
done
# Keep only the RUNPATH directories that hold a library the file really needs (glibc, libstdc++,
# xxhash): built in a nix shell the RUNPATH lists the whole build environment (the full GCC,
# headers, ...), which would pull hundreds of MB into the closure. Hosts without those store
# paths fall back to their own system libraries.
needed_dirs() {
    local elf=$1 lib dir
    local -a rpath
    mapfile -t rpath < <(readelf -d "$elf" | sed -n 's/.*R\{0,1\}U\{0,1\}N\{0,1\}PATH.*\[\(.*\)\]/\1/p' | tr ':' '\n')
    for lib in $(readelf -d "$elf" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p'); do
        for dir in "${rpath[@]}"; do
            [[ $dir == /nix/store/* && -e $dir/$lib ]] && { echo "$dir"; break; }
        done
    done | sort -u | paste -sd:
}
for f in "$stage"/*; do
    [[ $(readelf -h "$f" 2>/dev/null | grep -c ELF) -gt 0 ]] || continue
    rp=$(needed_dirs "$f")
    if [[ -n $rp ]]; then
        nix-shell -p patchelf --run "patchelf --set-rpath '$rp' '$f'"
    fi
done
# FSR 4.1.1 model data and vendor DLLs must never ship in a public build.
if compgen -G "$stage/*fsr4_411*" >/dev/null || compgen -G "$stage/*.dll" >/dev/null; then
    echo 'Proprietary FSR 4.1.1 data / DLLs in the layer folder: refusing to bundle' >&2
    exit 1
fi
licenses=$work/licenses
mkdir -p "$licenses/bine"
for f in LICENSE COPYING COPYING.LESSER NOTICE ADDITIONAL_TERMS.md AUTHORS.md; do
    [[ -f $f ]] && install -m644 "$f" "$licenses/bine/$f"
done
root=$PWD
expr="import $root/packaging { layers = $stage; licenses = $licenses; }"
# Pin to 6cdc3f8 (right before 3f60392/a75cdc5, where the overlay fallback on SteamOS hosts
# without /nix/store bind-mounted appdir/nix onto mountroot/nix/store instead of mountroot/nix).
(cd "$work" && nix bundle --impure --bundler github:ralismark/nix-appimage/6cdc3f8faa6e37ba2c5d745803b16125688b6b88 \
    --expr "$expr")
appimage=$(find "$work" -maxdepth 1 -name '*.AppImage' -print -quit)
[[ -n $appimage ]] || { echo 'nix bundle produced no AppImage' >&2; exit 1; }
mkdir -p dist
install -m755 "$appimage" dist/bine-x86_64.AppImage
ls -lh dist/bine-x86_64.AppImage
