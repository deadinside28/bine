# SPDX-License-Identifier: LGPL-3.0-or-later
# bine launcher package: the GTK4 / libadwaita launcher with Python 3, its whole Nix closure and
# the prebuilt Vulkan layer binaries (BINE_BUNDLED_LAYERS_DIR). `bash packaging/appimage.sh` turns
# it into dist/bine-x86_64.AppImage; `nix-build packaging --arg layers ...` gives result/bin/bine.
{ pkgs ? import <nixpkgs> { }
  # Directory with the prebuilt layer files, staged by appimage.sh from out/layers (the .so files
  # and bine-shader-catalog). Required: the package is useless without the layer.
, layers
  # Licence tree collected by appimage.sh (optional; falls back to this repository's files).
, licenses ? null
}:
let
  lib = pkgs.lib;
  root = ./..;
  # Only what the launcher needs at run time. No proprietary DLLs, no FSR 4.1.1 data.
  wanted = [
    "VERSION" "LICENSE" "NOTICE" "AUTHORS.md" "ADDITIONAL_TERMS.md"
    "LICENSES" "LICENSES/GPL-3.0-or-later.txt"
    "layers" "layers/shader_mods" "layers/shader_mods/VkLayer_bine_implicit.json.in"
    "layers/shader_mods/VkLayer_bine_shader_mods.json.in"
    "layers/shader_mods/tools" "layers/shader_mods/tools/bine-mod-ctl"
  ];
  src = builtins.path {
    name = "bine-src";
    path = root;
    filter = path: type:
      let rel = lib.removePrefix (toString root + "/") (toString path);
      in builtins.elem rel wanted
        || (lib.hasPrefix "launcher/" rel && !(lib.hasInfix "__pycache__" rel))
        || rel == "launcher";
  };
  python = pkgs.python3.withPackages (ps: [ ps.pygobject3 ]);
  # The launcher's GTK without GStreamer (video playback), printing and the search indexer, which
  # it never uses; libadwaita on top of it. Same overrides as the other bine packages, so the
  # Nix store (and a binary cache) is shared.
  gtk4 = (pkgs.gtk4.override { cupsSupport = false; trackerSupport = false; }).overrideAttrs (old: {
    buildInputs = lib.filter (p: !(lib.hasPrefix "gst-" (p.pname or ""))) old.buildInputs;
    mesonFlags = old.mesonFlags ++ [ "-Dmedia-gstreamer=disabled" ];
    postInstall = (old.postInstall or "") + ''
      rm -f $out/share/applications/org.gtk.*.desktop $out/share/metainfo/org.gtk.*.xml
    '';
  });
  libadwaita = pkgs.libadwaita.override { inherit gtk4; };
  # Bundled DejaVu and Adwaita plus the host's usual font directories, but not the host's
  # /etc/fonts (on NixOS it names fonts in a /nix/store the AppImage may hide).
  fontsConf = pkgs.writeText "bine-fonts.conf" ''
    <?xml version="1.0"?>
    <!DOCTYPE fontconfig SYSTEM "urn:fontconfig:fonts.dtd">
    <fontconfig>
      <dir>${pkgs.dejavu_fonts}/share/fonts</dir>
      <dir>${pkgs.adwaita-fonts}/share/fonts</dir>
      <dir>/usr/share/fonts</dir>
      <dir>/usr/local/share/fonts</dir>
      <dir prefix="xdg">fonts</dir>
      <cachedir prefix="xdg">bine/fontconfig</cachedir>
      <include ignore_missing="yes">${pkgs.fontconfig.out}/etc/fonts/conf.d</include>
    </fontconfig>
  '';
  licenseInstall = if licenses != null then ''
    mkdir -p $out/share/licenses
    cp -r ${licenses}/. $out/share/licenses/
  '' else ''
    install -Dm644 LICENSE $out/share/licenses/bine/LICENSE
    install -Dm644 LICENSES/GPL-3.0-or-later.txt $out/share/licenses/bine/LICENSES/GPL-3.0-or-later.txt
    install -Dm644 ADDITIONAL_TERMS.md $out/share/licenses/bine/ADDITIONAL_TERMS.md
    install -Dm644 NOTICE $out/share/licenses/bine/NOTICE
    install -Dm644 AUTHORS.md $out/share/licenses/bine/AUTHORS.md
  '';
  layerSrc = builtins.path { name = "bine-layers"; path = layers; };
in
pkgs.stdenv.mkDerivation {
  pname = "bine";
  version = lib.removeSuffix "\n" (builtins.readFile (root + "/VERSION"));
  inherit src;
  # The hook adds our GTK to the wrapper (typelibs, schemas), not nixpkgs' with GStreamer.
  nativeBuildInputs = [ pkgs.makeShellWrapper (pkgs.wrapGAppsHook3.override { gtk3 = gtk4; }) pkgs.gobject-introspection ];
  buildInputs = [ gtk4 libadwaita pkgs.adwaita-icon-theme pkgs.librsvg ];
  dontBuild = true;
  dontConfigure = true;
  dontPatchELF = true; # preserve prebuilt Vulkan layer RUNPATH (e.g. libxxhash.so.0)
  dontWrapGApps = true; # wrapped once below, together with the launcher's own variables
  installPhase = ''
    runHook preInstall
    d=$out/share/bine
    mkdir -p $d $out/bin
    cp VERSION LICENSE NOTICE ADDITIONAL_TERMS.md AUTHORS.md $d/
    cp -r LICENSES $d/
    ${licenseInstall}
    cp -r launcher layers $d/
    find $d -name __pycache__ -type d -prune -exec rm -rf {} +
    # Prebuilt layer binaries: BINE_BUNDLED_LAYERS_DIR. The first run copies them into the
    # portable root's layers/ and registers the implicit Vulkan manifests.
    chmod -R u+w $d/layers
    cp -r ${layerSrc}/. $d/layers/
    mkdir -p $out/share/applications $out/share/metainfo
    cat > $out/share/applications/bine.desktop <<'DESKTOP'
    [Desktop Entry]
    Type=Application
    Name=bine
    Comment=Cross-platform meta-engine: PC game profiles, DRS and upscalers for Vulkan games
    Exec=bine
    Terminal=false
    Categories=Game;
    StartupWMClass=bine
    DESKTOP
    sed -i 's/^    //' $out/share/applications/bine.desktop
    cat > $out/share/metainfo/bine.appdata.xml <<'METAINFO'
    <?xml version="1.0" encoding="UTF-8"?>
    <component type="desktop-application">
      <id>bine</id>
      <name>bine</name>
      <summary>Cross-platform meta-engine and translation layer: PC game profiles, DRS and upscalers</summary>
      <metadata_license>CC0-1.0</metadata_license>
      <description>
        <p>bine installs its Vulkan layer on first use and gives verified PC games dynamic
        resolution scaling and FSR upscaling with zero Steam launch options.</p>
      </description>
      <launchable type="desktop-id">bine.desktop</launchable>
      <categories><category>Game</category></categories>
    </component>
    METAINFO
    sed -i 's/^    //' $out/share/metainfo/bine.appdata.xml
    runHook postInstall
  '';
  postFixup = ''
    # bin/bine is a static program that clears the host's LD_PRELOAD (Steam's overlay) and similar
    # before the wrapper's own dynamic programs start.
    mkdir -p $out/libexec
    gcc -O2 -Wall -Werror -static -L${pkgs.glibc.static}/lib -DTARGET="\"$out/libexec/bine\"" \
      ${./bine-entry.c} -o $out/bin/bine
    makeShellWrapper ${python}/bin/python3 $out/libexec/bine \
      "''${gappsWrapperArgs[@]}" \
      --prefix XDG_DATA_DIRS : ${pkgs.adwaita-icon-theme}/share:${pkgs.hicolor-icon-theme}/share:${gtk4}/share/gsettings-schemas/${gtk4.name} \
      --set-default GDK_PIXBUF_MODULE_FILE ${pkgs.librsvg}/${pkgs.gdk-pixbuf.moduleDir}.cache \
      --set-default FONTCONFIG_FILE ${fontsConf} \
      --set-default LC_ALL C.UTF-8 \
      --prefix LD_LIBRARY_PATH : ${lib.makeLibraryPath [ pkgs.libglvnd pkgs.libx11 pkgs.libxext ]} \
      --prefix PATH : ${lib.makeBinPath [ pkgs.coreutils pkgs.xdg-utils ]} \
      --prefix PYTHONPATH : $out/share/bine \
      --set PYTHONDONTWRITEBYTECODE 1 \
      --set BINE_BUNDLED_LAYERS_DIR $out/share/bine/layers \
      --add-flags "-m launcher.bine_launcher"
    # The same environment for python tooling (smoke checks, `bine-python -c ...`).
    makeShellWrapper ${python}/bin/python3 $out/bin/bine-python \
      "''${gappsWrapperArgs[@]}" \
      --prefix PYTHONPATH : $out/share/bine \
      --set PYTHONDONTWRITEBYTECODE 1 \
      --set BINE_BUNDLED_LAYERS_DIR $out/share/bine/layers
  '';
  meta.mainProgram = "bine";
}
