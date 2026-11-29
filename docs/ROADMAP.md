# `bine` Roadmap

> **Russian version:** [ROADMAP.ru.md](ROADMAP.ru.md)

All items below reflect planned engineering work; items not yet implemented or not yet enabled by default are explicitly marked as **Planned** or **Experimental (flag-gated)**.

---

## Phase 1: Three-Repository Release & Proven Defaults

1. **Repository Split & Licensing Finalization:**
   - Publish `bine` (`LGPL-3.0-or-later` + GPLv3 §7(b)/§7(e) + Mod Exception + CLA/DCO), `bine-ps4` (`MPL-2.0`), and `bine-sdk` (`0BSD`).
   - Ship full git history (`git filter-repo`, without squashing) so human and multi-model AI authorship (`Co-Authored-By:`) remains completely transparent.
   - Physically decouple `RegisterModel` and `ResourceBindingDesc` in `gpu/shader/v2/` so `bine` core compiles with zero `#include "gcn/..."`.
2. **Proven `D1` / `FSR4` Defaults & Fresh Bloodborne Deck PGO (Shipped 2026-11-26):**
   - 11 proven optimizations enabled by default (`default 1`), paired with fresh `LTO + BB-Deck PGO` (A/B 3 pairs `A B B A A B`):
     - **Base (`640×400 → 1280×800`, 15 W):** `FPS_MEDIAN6` **`47.2 FPS`** (`.sum` **`46.85 FPS`**, peak **`47.9 FPS`**), vs `44.7` / `42.60 FPS` without PGO (`+5.6%` / `+10.0%`).
     - **FSR 3.1:** **`46.95 FPS`**.
     - **FSR 4.1.2 `lite_lossy`:** **`41.30 FPS`** median (**`42.9 FPS`** peak) with PGO; **`38.30 base / ~76.6 presented FPS`** with Frame Generation (`BB_FG_OPTICAL_FLOW=0`).

---

## Post-Release Step #1: `bine-upscalers` Extraction

- **Extract Upscaler & Frame Generation Wrapper (`bine-upscalers`):**
  - Move the upscaler and Frame Generation integration layer (`gpu/upscale/`, `gpu/dlss_bridge/`, FSR 3.1 / 4.1.2 `lite_exact` & `lite_lossy` wrappers, Frame Generation pipeline) into a dedicated **`bine-upscalers`** module with a clean ABI boundary.
  - Keep `bine` core lean and allow independent updates/testing of upscaling backends across `bine`, `VkLayer_bine_shader_mods`, and external frontends.

---

## Phase 2: Path to 45+ FPS on Steam Deck 15 W (Bloodborne + FSR 4.1.2 Lite)

With fresh `LTO + BB-Deck PGO` and `lite_lossy`, Bloodborne reaches **`47.2 FPS`** (`FPS_MEDIAN6`, `.sum` **`46.85 FPS`**, peak **`47.9 FPS`**), **`46.95 FPS`** on FSR 3.1, and **`41.30 FPS`** (peak **`42.9 FPS`**) on FSR 4.1.2 `lite_lossy`. Reaching **45+ FPS** on FSR 4.1.2 targets:

1. **Eliminate Remaining `ready_flat_prep` (~0.55 ms/frame):**
   - Close the last `not_hp` / `multi` chunks so `ready_flat_prep.comp` drops near `0 ms` on steady frames.
2. **Eliminate the 35 Pulled-Vertex Twins (`HW_VFETCH`):**
   - Remove the remaining `twin_handle` vertex-pulling overhead in D1 so all hardware-fetchable pipelines use native vertex input (`−42%` vertex-fetch cycles on affected draws).
3. **RDNA2 Occupancy & SALU Optimization in `v2`:**
   - Reduce SGPR/VGPR pressure and `v_cndmask` / SALU tax in translated fragment shaders (building on `exec_lift` Phases 2–3) to unlock higher wave occupancy on 8-CU RDNA2 without the `−1.36%` `Wave32` regression.
4. **Pre/Post FSR 4.1.2 Lite Pipeline Optimization:**
   - Further reduce the `~2.2 ms` non-model overhead inside the extended FSR 4 pipeline (`prepass 0.85 ms`, `postpass 0.99 ms`, `rcas 0.27 ms`) and `0.38 ms` external wrapper cost.

---

## Phase 3: Direct Path for Compute & `DrawIndexIndirect` in D1

- **D1 Compute Dispatch (`~920/frame` in inFAMOUS):** Route `DispatchDirect` / `DispatchIndirect` through the D1 direct recording path (`GameVkDirect`) instead of falling back to Stage B (`gpu:GpuComm`).
- **D1 `DrawIndexIndirect` (`rec_indirect = 31k/120f` in inFAMOUS):** Support indirect draw recording directly in D1 to eliminate `~260` draws/frame of Stage B fallback on the inFAMOUS bridge.
- **Unify `HOOK_DIRECT` Gap-Fallback:** Fix the `walk_cursor` / `stream.shadow` desynchronization on non-`OnGnmDraw` paths so `HOOK_DIRECT` can be safely enabled across all games.

---

## Phase 4: Full Shader Precompilation & Frame Generation Improvements

1. **Full Shader Precompilation (GPL Shipped 2026-11-26; Next — `VK_EXT_shader_object`):**
   - **Shipped (`BB_SHADER_PRECOMPILE_GPL=1` by default):** 4-part `VK_EXT_graphics_pipeline_library` (`LinkFast ~5.5–9.3 µs`), `V2FrontEndCache`, `v2_stage_synth`, `ShaderScanner`, `gpl_spirv_cache.bin` (`1.28 s` warm startup, `0` in-level compiles), and non-blocking background cold scan.
   - **Planned:** `VK_EXT_shader_object` backend for drivers without GPL and further first-cold-scan speedups.
2. **Frame Generation Without Optical Flow:**
   - Replace expensive Optical Flow (~44% of FG budget) with clean motion vectors for particles and translucent geometry plus a dedicated HUD-less render target for FG input.

---

## Phase 5: Codebase Cleanup & Ecosystem Expansion

1. **Retire Legacy `v1` Translator & Dead Code:**
   - Execute the 5-phase cleanup (~13,222 lines of dead/losing `v2`/`Ready`/pass-pool code, moving 4,486 lines of diagnostics to `tools/`, and removing `gpu/shader/` `v1` once fallback parity is complete).
2. **New Lower Translator Backends (`IR → Backend`):**
   - Add **Metal** and **DXIL** backends behind the unified `ir/` + `cfg/` core without touching frontends.
3. **New Frontends (`bine-sdk`):**
   - Expand external Vulkan/D3D frontends (`frontends/frame_host/`, `frontends/d3d/`) and universal `VkLayer_bine_shader_mods` support.
