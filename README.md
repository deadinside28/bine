# bine — blood is a not emulator

A private project: running PS4 games natively on PC (Linux, Windows) without emulating the CPU.
The game's own x86-64 code runs directly; the PS4 system libraries are replaced by our runtime
(`src/runtime_*.c`), and the GPU command stream is translated to Vulkan (`gpu/`, built on
shadPS4's video core).

It grew out of [bbport](https://github.com/deadinside28/bloodborne_pc) (the Bloodborne port, 0.7)
and keeps its code and names for now (`bb-probe`, `BB_*` variables, `bbport.ini`).

**Players:** install and run the release AppImage with [README-PLAYER.md](README-PLAYER.md).

## Games

| Game | Title id | State | Start |
|---|---|---|---|
| Bloodborne 1.09 | CUSA03173 (+ other regions) | playable, the main target | `./run.sh` (`BB_GAME_DIR=...`) |
| LEGO Dimensions | CUSA01176 | runs; Toy Pad emulated (menu), DLC packs mount | `games/run.sh lego-dimensions` |
| inFAMOUS Second Son 1.07 | CUSA00004 | runs (tested to 2026-10-15) | `games/run.sh infamous-second-son` |

Bloodborne has its own launcher, patches and game-specific hooks (`gpu/games/bloodborne*`,
`gpu/shim/bbport_frame_rate.cpp`, `patches/Bloodborne.xml`). Other games run with
`games/run.sh <game>`: `games/<game>/game.env` names the title id and the game's settings; saves
and the prepared image live in `games/<game>/data/` (not in git).

## Layout

- `src/` — loader (`probe.c`) and the PS4 system runtime: kernel, files, memory, audio (AJM,
  NGS2), pad, Toy Pad (USB), save data, trophies, net, compat stubs other games need.
- `gpu/` — GCN shader recompiler, command processor, Vulkan renderer, upscalers (FSR/DLSS/XeSS),
  overlay menu (`gpu/shim/bbport_overlay*.cpp`), per-game code in `gpu/games/`.
- `scripts/` — game image preparation (`prepare.py`, `link_libc.py`, `link_modules.py`,
  `content_profile.py`), patches, mods.
- `launcher/`, `packaging/` — the Bloodborne launcher and release packages.
- `recompiler/` — experimental static recompilation of the eboot (AArch64), not used by the port.
- `docs/` — notes; `docs/bloodborne/README*.md` is the bbport user README, `docs/ENVIRONMENT.md`
  lists every `BB_*` variable.

## Build (Linux)

```sh
./build.sh            # nix-shell shell.nix is entered automatically when present
```

Third-party code (imgui, LibAtrac9, sirit, FSR-Vulkan with our changes) is vendored in
`third_party/` and `gpu/third_party/`: no submodules.

Windows: `packaging/windows/` (MSYS2 CLANG64 native build or cross build).

Game files are never in the repository: put dumps next to the checkout in `../game_files/<title id>`
or point `BB_GAME_DIR` at them.
