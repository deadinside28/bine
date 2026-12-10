<!-- SPDX-License-Identifier: LGPL-3.0-or-later -->

# bine desktop launcher

Run from the `bine` checkout with `bash launcher/bine-launcher.sh`. The launcher follows the
system color scheme and selects Russian or English from the environment. It uses Python 3.10 or later,
PyGObject, GTK 4.10 or later, and libadwaita 1.4 or later. The wrapper falls back to the
repository's `shell.nix` when the host Python lacks the desktop dependencies.

## PC library

The launcher reads Steam's library folders, app manifests and cached covers. **Add game…**
adds a local executable. Manual entries are saved in
`${XDG_DATA_HOME:-~/.local/share}/bine/pc_games.json`. Use the game's settings page to save a
Vulkan profile, copy the Steam launch options, or start a local executable. Windows executables
added manually use `wine` from PATH.

Run the following command after building bine to register the Vulkan layer for your account.

```sh
bash layers/shader_mods/tools/bine-mod-ctl install-layer --out-dir "$PWD/out/layers"
```

Profiles use the layer's `BINE_MODS_CONFIG_DIR` override or
`${XDG_CONFIG_HOME:-~/.config}/bine/games/`. The launcher updates compatible existing profiles
and preserves comments and unrelated keys. FSR 3.1 uses the layer's sibling FSR 3 backend.
FSR 4 uses a compatible external backend. Set `BINE_LAUNCHER_FSR4_BACKEND` to its absolute
path when it is installed outside `bine/layers` under the XDG data directory or `out/layers`
in the checkout. The layer accepts the optional `fsr4_assets_dir` profile key and
`BINE_FSR4_ASSETS_DIR` environment variable.

## Frontend modules

Open **Modules** to connect a manifest, a directory containing it, or its adjacent shared
library. **Find modules** looks in the XDG data directories and asks each registered provider
for local installations. A bare shared library can be recognized by a provider. Other libraries
need an adjacent manifest. The registry lives in `${XDG_CONFIG_HOME:-~/.config}/bine/modules.json`.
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
Per-game options live in `${XDG_CONFIG_HOME:-~/.config}/bine/module_games.json`.

A provider implements `ModuleProvider` and registers its ID in `launcher/modules.py`. The
`ps4` provider reads `sce_sys/param.sfo` and local artwork. It accepts a bine-ps4 checkout
directory, a recognized AppImage, or its shared library. Choose the root containing the
unpacked games on the module page. A checkout can match the title ID to its installed
`games/*/game.env` profiles. For an AppImage, enter a profile name supported by that build
or set a per-game command for the frontend you use. The provider passes the selected folder
as `BB_GAME_DIR`.
