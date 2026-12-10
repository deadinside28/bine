<!-- SPDX-License-Identifier: LGPL-3.0-or-later -->

# bine desktop launcher

Run from the `bine` checkout with `bash launcher/bine-launcher.sh`. The launcher follows the
system color scheme and selects Russian or English from the environment. It uses Python 3.10 or later,
PyGObject, GTK 4.10 or later, and libadwaita 1.4 or later. The wrapper falls back to the
repository's `shell.nix` when the host Python lacks the desktop dependencies.

## Portable layout

The launcher is portable and keeps its data in visible folders. It never touches
`~/.local/share/bine` or `~/.config/bine`. The portable root is chosen in this order:

1. `--home <DIR>` command-line flag;
2. the `BINE_HOME` environment variable (when non-empty);
3. the directory containing the `.AppImage` file (when `APPIMAGE` is set);
4. otherwise the directory next to the binary — the checkout root when started from the sources.

```
<portable_root>/
├── modules/            unpacked modules, e.g. modules/bine-ps4/bine_module.json + libraries
├── upscalers/          loaded upscaler backends: upscalers/<id>/ (.so plugins, .spv shaders)
└── config/
    ├── modules.json    registry of connected modules
    ├── pc_games.json   manually added PC games
    ├── module_games.json  per-game options of module games
    └── games/          Vulkan layer game profiles (*.conf)
```

`modules/`, `upscalers/` and `config/` are created on first start. If the chosen AppImage or binary folder is
read-only, the launcher falls back to `~/bine-data` (still visible, not hidden) and shows a
notice in the window; pass `--home` or set `BINE_HOME` to choose another place. Copying or
moving the whole folder keeps the setup intact: paths inside the portable root are stored
relative to `config/`.

The Vulkan layer is an implicit layer, so Steam games need no launch options: saved profiles live in
`<portable_root>/config/games` and the launcher links them into the layer's default profile folder.
Games the launcher starts itself get `BINE_MODS_CONFIG_DIR=<portable_root>/config/games`.

## Upscalers

The **Upscalers** tab (above Modules and About) lists the built-in FSR 3.1 and loadable backends
(FSR 4.0 v07, FSR 4.1.1, XeSS, DLSS, custom `frame_plugin.h` `.so` plugins or `.spv` folders).
**Load…** unpacks an archive (zip-slip safe), folder or `.so` into `<portable_root>/upscalers/<id>/`;
**Open folder** shows it and **Delete** removes a loaded upscaler. The game settings dropdown lists
the built-in upscaler plus the ones really loaded.

## PC library

The launcher reads Steam's library folders, app manifests and cached covers. **Add game…**
adds a local executable. Manual entries are saved in
`<portable_root>/config/pc_games.json`. Use the game's settings page to save a
Vulkan profile (upscaler, preset, DRS, overlay) or start a local executable. Windows executables
added manually use `wine` from PATH.

Run the following command after building bine to register the Vulkan layer for your account.

```sh
bash layers/shader_mods/tools/bine-mod-ctl install-layer --out-dir "$PWD/out/layers"
```

Profiles are stored in `<portable_root>/config/games/` (an explicit `BINE_MODS_CONFIG_DIR`
still takes precedence). The launcher updates compatible existing profiles
and preserves comments and unrelated keys. FSR 3.1 uses the layer's sibling FSR 3 backend.
FSR 4 uses a compatible external backend. Set `BINE_LAUNCHER_FSR4_BACKEND` to its absolute
path when it is installed outside `bine/layers` under `<portable_root>/layers` or `out/layers`
in the checkout. The layer accepts the optional `fsr4_assets_dir` profile key and
`BINE_FSR4_ASSETS_DIR` environment variable.

## Frontend modules

Open **Modules** to see the portable modules folder (`<portable_root>/modules`, with an
**Open folder** button) and the connected modules, each with an enable switch and a remove
button. **Connect module…** accepts a module archive (`.tar.zst`, `.tar.gz`, `.zip`) or a module
directory. The launcher checks `bine_module.json` and its optional integer `abi_version`
(currently `1`), then unpacks or copies the module to `<portable_root>/modules/<id>/`.
Removing a module deletes that folder. A bare manifest, shared library or AppImage can still be
connected in place. **Find modules** looks in `<portable_root>/modules` and the system data
directories (`/usr/share/bine/modules`) and asks each registered provider for local
installations. The registry lives in `<portable_root>/config/modules.json`.
Connecting or enabling a module adds its library to the sidebar immediately.

This `bine_module.json` manifest defines a minimal data-driven module.

```json
{
  "id": "example",
  "name": "Example frontend",
  "tab_title": {"en": "Example Games", "ru": "Игры Example"},
  "icon": "applications-games-symbolic",
  "version": "1.0",
  "kind": "frontend",
  "provider": "catalog",
  "library_path": "./libexample.so",
  "launcher_cmd": ["./example", "--game", "{game_path}"],
  "games_dir": "./library"
}
```

In this example, `library/games.json` contains an array of objects with `id`, `title`, `path`,
and optional `cover` fields. Relative game paths and covers are resolved from `games_dir`.
Relative manifest paths are resolved beside the manifest. Use `./` for executables beside the
manifest or a bare name for an executable on PATH. The launcher passes commands as argument
arrays, substitutes `{game_path}`, `{game_id}`, and `{profile}` in manifest arguments, and
starts a process only after **Play**. A game can override the command and add arguments.
Per-game options live in `<portable_root>/config/module_games.json`.

A provider implements `ModuleProvider` and registers its ID in `launcher/modules.py`. The
`ps4` provider reads `sce_sys/param.sfo` and local artwork. It accepts a bine-ps4 checkout
directory, a recognized AppImage, or its shared library. Choose the root containing the
unpacked games on the module page. A checkout can match the title ID to its installed
`games/*/game.env` profiles. For an AppImage, enter a profile name supported by that build
or set a per-game command for the frontend you use. The provider passes the selected folder
as `BB_GAME_DIR`.
