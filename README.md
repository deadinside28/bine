# bine — blood is a not emulator

A private project: running PS4 games natively on PC (Linux, Windows) without emulating the CPU.
The game's own x86-64 code runs directly; the PS4 system libraries are replaced by our runtime
(`src/runtime_*.c`), and the game's libGnm calls / GPU command stream are translated to Vulkan
(`gpu/`: own v2 GCN → SPIR-V translator, draws recorded on the game's own threads; the old
shadPS4-derived command processor is still the fallback path).

It grew out of [bbport](https://github.com/deadinside28/bloodborne_pc) (the Bloodborne port, 0.7)
and keeps its code and names for now (`bb-probe`, `BB_*` variables, `bbport.ini`).

**Players:** install and run the release AppImage with [README-PLAYER.md](README-PLAYER.md).

## Games

| Game | Title id | State | Start |
|---|---|---|---|
| Bloodborne 1.09 | CUSA03173 (+ other regions) | playable, the main target | `./run.sh` (`BB_GAME_DIR=...`) |
| LEGO Dimensions | CUSA01176 | runs; Toy Pad emulated (menu), DLC packs mount | `games/run.sh lego-dimensions` |
| inFAMOUS Second Son 1.07 | CUSA00004 | runs; work on it is paused until the bine release | `games/run.sh infamous-second-son` |

Bloodborne has its own launcher, patches and game-specific hooks (`gpu/games/bloodborne*`,
`gpu/shim/bbport_frame_rate.cpp`, `patches/Bloodborne.xml`). Other games run with
`games/run.sh <game>`: `games/<game>/game.env` names the title id and the game's settings; saves
and the prepared image live in `games/<game>/data/` (not in git).

## Where we are (2026-11-29)

**Frame path today (Bloodborne, default `BB_V2_READY=full BB_GAME_VK_DIRECT=1`, "D1"):**

```
game thread (GXWorker / GXRenderThread)
  libGnm draw call → our hook → Vulkan secondary command buffer ("span"), right there
  (libGnm still writes its PM4 into the DCB as usual)
bb:GpuComm (command processor, the old "stage A")
  walks the whole PM4 stream; on a covered range it takes the span and executes it into the
  primary command buffer; everything else (dispatches, CE, events, labels, waits, DMA,
  draws that missed a span, submits) it still does itself
bb:VkRecorder → vkQueueSubmit → GPU
```

- Shaders read their own resources like GCN does (V2Ready); ~95 % of draws are recorded on game
  threads; the old stage B thread is gone.
- Done recently: Deck regression + perf fixes (TLS, IB range, fences), full LTO pipeline
  precompile (cold start ~20 min → 211 s), CP/GpuComm/CPU profilers (all off by default),
  Metaphor layer (DRS, FSR jitter/motion vectors/reactive mask).

**Measured CPU budget, Steam Deck, Bloodborne reference scene, D1 (~36.5 FPS, GPU ~1005 MHz):**

| Thread(s) | CPU ms / frame | cores |
|---|---:|---:|
| GXWorker ×5 (our hooks + draw recording) | 50.9 | 1.7 |
| bb:GpuComm (command processor) | 24.6 | 0.83 |
| game main thread | 21.0 | 0.7 |
| GXRenderThread | 9.2 | 0.3 |
| bb:VkRecorder (submit) | 5.8 | 0.2 |
| rest of the game (physics, audio, characters…) | ~12 | 0.4 |
| **total** | **126.5** | **4.2 of 4C/8T** |

The Deck is CPU-full at its ~15 W budget, so the GPU stays at ~1000 MHz instead of 1300–1490.
Inside the game-thread share: draw recording `record_draw` ~24 µs/draw = 36.6 ms/frame; the
PM4 re-walk around it ~13 ms/frame. Inside GpuComm: PM4 switch, 137 span executions, 101
dispatches, ~100 draws that missed a span, CE dump/waits, submits.

## What's next: drop the command-processor thread

Goal: libGnm hooks drive Vulkan directly; PM4 is only the automatic fallback and the verifier.
Moving GpuComm's work onto game threads without removing work gains nothing (the Deck has no
spare cores), so every step must cut total CPU, not just one thread. Full plan:
[docs/ZERO_CP_PLAN.md](docs/repo-split/bine-ps4/ZERO_CP_PLAN.md).

1. **Finish `BB_GAME_VK_DIRECT_HOOK_DIRECT`** (state from hook arguments, no PM4 re-walk: already
   cuts the game-thread walk 10×, verify 0 mismatches) — hook coverage of DCB bytes to ≥ 99.9 %,
   stop draws falling off spans onto the CP (upscaler scale check), then default on.
2. **Non-draw records on game threads** (dispatch, events, end-of-pipe labels, waitOnAddress,
   DMA, CE markers) as plain 32-byte records, shadow mode with verify against the CP.
3. **Submit-hook assembler, dry run**: build the primary command buffer plan from spans +
   records, compare with what the CP executed, measure its cost.
4. **Switch**: the CP skips fully covered submissions; anything uncovered (unknown packet, IB,
   CondExec) sends the whole submission to the CP.
5. **Make the rest cheaper**: record draws cheaper (pipeline lookup on program change, cached
   prep rows, more dynamic state), join spans at record time (≥ 10 draws per secondary).
6. Fresh PGO, Deck measurement without a fixed GPU clock, port to bbport.

Rules for every step: behind a `BB_*` flag (default 0), verify 0 mismatches, look at the frames
(verify alone missed visual bugs before), A/B in interleaved pairs on the Deck, keep the code
game-agnostic (game specifics only in profiles). Bloodborne is the only test game until the
bine release.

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
