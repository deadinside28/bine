# Modular Shader Translator (`v2`)

> **Russian version:** [MODULAR_TRANSLATOR.ru.md](MODULAR_TRANSLATOR.ru.md)

## 1. Architecture Overview

The `v2` shader translator (`gpu/shader/v2/`) is designed as a three-stage compiler pipeline: an **external platform frontend** (e.g. GCN in `bine-ps4`) feeds a **platform-neutral unified core** (`cfg/`, `ir/`, `inject`), which in turn emits code through a **modular backend layer** (`IR → Backend`, currently Vulkan SPIR-V 1.3).

```mermaid
flowchart LR
    subgraph FE["External Frontend (e.g. bine-ps4 / GCN)"]
        D["decode/\nISA Decoder & Formats"]
        M["mem/\nBuffer, Image, Shared, Export Lowering"]
        P["plan/ & abi_v2/\nSRT / V# / T# / S# Tracer & Ready Plan"]
    end

    subgraph CORE["bine Unified Translator Core"]
        CFG["cfg/\nBasic Blocks, Dominators, Loops,\nStructurizer & exec_lift"]
        IR["ir/\nSSA IR with Explicit\nUniform / Varying Classes"]
        OPT["Core Passes\nPhi, Ordering, Ballot Elimination"]
        INJ["inject/\nMod DSL & Live Params"]
    end

    subgraph BE["Modular Backend Layer (IR -> Backend)"]
        SPV["spirv/\nVulkan SPIR-V 1.3 Emitter\n+ spirv-val"]
        FUT["Future Backends\n(e.g. Metal / DXIL)"]
    end

    D --> CFG
    M --> IR
    P --> SPV
    CFG --> IR --> OPT --> INJ --> SPV
    INJ -.-> FUT
```

### Key Properties of the v2 Core

- **Explicit Uniform vs. Varying SSA IR:** Every value in `ir/` is tagged as `Uniform` (wave-uniform / scalar) or `Varying` (per-lane / vector), enabling subgroup-aware lowering without guessing divergence at the backend.
- **Control-Flow Structuring & `exec_lift`:** `cfg/` builds the dominator tree, natural loops, and reducible structure tree (with a `state_machine.cpp` fallback for irreducible flow). Under `BB_V2_STRUCTURED_EXEC=1` (Phase 2) and `BB_V2_STRUCTURED_EXEC_LOOP=1` (Phase 3), `exec_lift` lifts divergent `if`, `if-else`, early `Demote`, and canonical divergent loops into structured control flow.
- **Mod Injection DSL (`inject.cpp` / `inject_eval.cpp`):** A small GLSL-like expression language operating on clip position, `vertex_pos`, `mod_params[0..3]`, and a frame clock, compiled directly into the IR/SPIR-V without recompiling guest shaders from source.
- **Modular Backend Layer (`IR → Backend`):** The current backend targets Vulkan SPIR-V 1.3 (`spirv/`). Because the IR and structured CFG carry no Vulkan-specific types, additional backends (such as Metal or DXIL) can be attached behind the IR interface without rewriting the core or frontends.

---

## 2. Current Codebase Status & Validation (November 2026)

| Metric | Measured Value |
|---|---|
| **`gpu/shader/` total size** | **179 files / 39,183 lines** (core + PS4/GCN parts before physical split) |
| **Offline corpus validation (Bloodborne + inFAMOUS)** | **20,221 programs** scanned (`BB_V2_READY=full` + nested SRT + R1 Phase 2/3): **20,114 valid** at `subgroup_size = 64` (**100.00%** generated), **20,112 valid** at `subgroup_size = 32` (**100.00%** generated), **`0` `spirv-val` errors** |
| **Ready path validation** | **11,422** Ready programs (`10,953` valid, **`0` invalid**) |
| **`v2 Ready` shader compression (2026-11-26)** | `ps bb10e440`: **`6,633 → 1,154`** instr (`29.0 → 6.3 KiB`, branches **`319 → 2`**); 309 PS: **`801k → 255k`** instr (**`−68%`**); `>32 KiB` shaders: **`54 → 3`** |
| **Runtime `DIRECT=verify` (Bloodborne)** | `165,530` pipeline checks, `0` mismatches; `flat_mismatch=0` |

### Honest State of the Physical Boundary

At the current stage of the 3-repository split:
- **Already isolated:** `decode/` (GCN ISA table-driven decoder) and `gpu/gcn/` are structurally separate, and `cfg/` (except `exec.*`), SSA `ir/` (except `var.cpp`), `spirv/` ALU/control/interface/inject/motion are already ~35% platform-neutral (~21,895 lines in `gpu/shader/`).
- **Remaining work for a full physical cut:**
  1. **Decouple `ir/` and `cfg/` from GCN register names (`VarKind`):** `gpu/shader/v2/ir/program.h` currently hardcodes `VarKind::{Sgpr, Vgpr, Vcc, Exec, Scc, M0}`, `SgprCount = 104`, `VgprCount = 256`, and 64-bit `Exec`. Replacing these with a platform-supplied `RegisterModel` (register classes, bit widths, wave size) removes GCN assumptions from the core.
  2. **Abstract descriptor & flat-buffer inputs to `spirv/`:** `plan/plan.h` and `spirv_ready*.cpp` currently reference `Gcn::Buffer`, `Gcn::Sampler`, `Gcn::DataFormat`, and 4/8-dword SRTs. Introducing `ResourceBindingDesc` (`VkFormat`, `VkComponentMapping`, usage flags) and `IPlatformResourceModel` isolates `spirv_ready*.cpp` (4,735 lines), `plan/`, and `srt_walker.*` inside `bine-ps4`.

---

## 3. Refactoring Plan: Boundary Cut & Removing `v1` / Dead Code

A codebase audit (`files.csv` across 368 files / 123,401 lines in `gpu/shader/` and the `gpu/render/` translator/Ready/D1 scope) established a concrete cleanup and split plan once D1 reaches ≥99% coverage:

| Phase | Action | Code Impact |
|---|---|---|
| **1. Remove losing `v2`/`Ready` experiments** | Delete `v2_table.{h,cpp}`, `spirv_opt.{h,cpp}`, `stage_memo.{h,cpp}`, `v2_ready_hook_traps.{h,cpp}`, `ready_draw_pool.{h,cpp}`, `pass_record.*`, `pass_light.*`, `pass_pool*`, and losing `BB_V2_READY_*` branches | **~13,222 lines** removed (36 whole files + flag branches), **−47% to −70% flags** |
| **2. Move diagnostics out of hot path** | Move 26 census/dump files (`*_census*`, `ir/dump*`, `plan/stats`, `shader_stats`, `shader_capture`) to `tools/` or behind `#ifdef BB_ENABLE_DIAGNOSTICS` | **4,486 lines** moved out of `libbbgpu` |
| **3. Decouple `RegisterModel` & `ResourceBindingDesc`** | Remove `VarKind`/GCN register counts from `ir/program.h`; replace raw `Gcn::*` descriptors in `plan.h` with `VkFormat` + `VkComponentMapping`; verify byte-for-byte SPIR-V determinism | Restructures ~6,000 lines |
| **4. Move PS4 frontend behind `IPlatformShaderFrontend`** | Move `v2/decode/`, `v2/mem/`, `v2/ir/{scalar,vector,vopc,interp}*`, `srt_walker.*`, `v2/spirv/spirv_ready*.cpp` to `bine-ps4`; verify `bine` core compiles with zero `#include "gcn/..."` | **~16,600 lines** moved to `bine-ps4` |
| **5. Remove legacy `v1` translator** | Retire `gpu/shader/recompiler.*`, `frontend/{fetch,copy}_shader.*`, `ir/{attribute,reg,type}.*`, and `spirv/` v1 path once all stages and fallback paths run on `v2` | Eliminates dual-translator maintenance |
