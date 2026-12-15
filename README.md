<p align="left">
  <a href="https://discord.gg/hgdauHFrM">
    <img src="https://img.shields.io/badge/Discord-Join%20the%20Server-5865F2?style=for-the-badge&logo=discord&logoColor=white" alt="Join our Discord" height="36" />
  </a>
</p>

# `bine` — Cross-Platform Meta-Engine & Translation Layer

> **Russian version:** [README.ru.md](README.ru.md)

## 1. What is `bine`?

`bine` is a cross-platform meta-engine and graphics translation layer. Vulkan is its first and current graphics backend.

The project brings together a modular shader translator, a universal PC graphics layer, and a portable launcher with pluggable frontends. The first frontend, [`bine-ps4`](https://github.com/deadinside28/bine-ps4), executes x86-64 code directly and connects through the [`bine-sdk`](https://github.com/deadinside28/bine-sdk) C99 ABI.

### Demo — Universal PC Layer (*Metaphor: ReFantazio*, live `Spatial` ↔ `FSR 4` toggle)

[![Metaphor: ReFantazio — Bine Layer live upscaler toggle (Spatial ↔ FSR 4)](https://github.com/deadinside28/bine/releases/download/v0.1.0/metaphor-upscaler-demo.webp)](https://github.com/deadinside28/bine/releases/download/v0.1.0/metaphor-upscaler-demo.mp4)

<sub>Live in-game `Insert` overlay (`Metaphor_ReFantazio.conf`, DRS `960×540 → 2560×1080`). Click the preview to open the full 60 FPS MP4 recording.</sub>

### Engineering Documentation Index

- **[PC Vulkan Layer Architecture (`docs/PC_VULKAN_LAYER.md`)](docs/PC_VULKAN_LAYER.md):** Dual-slot explicit/implicit interception, RADV `VK_EXT_descriptor_heap` BDA DRS (`DrsHeap` + `DrsSpirv::RewriteHeapTable`), *Metaphor: ReFantazio* DX11/DXVK case study, and PC game profile template.
- **[Upscaler Integration Paths (`docs/UPSCALER_INTEGRATION_PATHS.md`)](docs/UPSCALER_INTEGRATION_PATHS.md):** Upscaling integration paths and their input data requirements.
- **[Frame Pipeline & Unified C99 Plugin ABI (`docs/FRAME_PIPELINE_AND_PLUGIN_API.md`)](docs/FRAME_PIPELINE_AND_PLUGIN_API.md):** Contract specification for `include/bine/frame_plugin.h` and `include/bine/upscaler_backend_abi.h`.
- **[Modular Shader Translator v2 (`docs/MODULAR_TRANSLATOR.md`)](docs/MODULAR_TRANSLATOR.md):** Completed physical core/frontend split over `include/bine/shader_frontend_abi.h`, `V2Ready`, and 4-cache GPL precompilation.
- **[Status & Capabilities — December 2026 (`docs/STATUS_AND_CAPABILITIES.md`)](docs/STATUS_AND_CAPABILITIES.md):** Verified Desktop PC & Steam Deck benchmarks, D1/Zero-CP status, and current contributor bottlenecks.

Core subsystems provided by `bine`:

- **Guest Memory Import & Coherence Model:** Virtual memory range tracking, chunked/paged host import into Vulkan, buffer/texture caches, fault scanning, and epoch coherence (`gpu/memory/`, `gpu/buffers/`, `gpu/textures/`, `gpu/resources/`).
- **Render Synchronization, GPL & Bindless Primitives:** Secondary command buffer pooling (`vk_game_secondaries.cpp`), bindless descriptor arrays (`bindless.cpp`), 4-part `GplManager` (`LinkFast` + `LinkOptimized`), and persistent disk caches (`gpu/render/`).
- **Universal PC graphics layer (`layers/shader_mods/`):** DRS (`drs_viewport`, `VK_EXT_descriptor_heap`), FSR 3.1 and FSR 4 injection, the in-game `Insert` overlay, and built-in game profile templates.
- **Integrated Upscalers & Frame Generation (`gpu/upscale/`):** Portable Vulkan FSR 3.1 (`TemporalUpscaler`), FSR 4 / FSR 4.1.1 (`Fsr4Upscaler`, `Fsr411::Upscaler` FP8/INT8/INT8-Lite), DLSS bridge (`gpu/dlss_bridge/`), SMAA, VBAO, and Frame Generation.
- **Modular Shader Translator (`v2`, `gpu/shader/`):** Platform-neutral CFG structurizer (`exec_lift`), `Uniform`/`Varying` SSA IR (`BineShaderRegisterModel`), mod injection DSL, and Vulkan SPIR-V 1.3 backend (`bine_shader_core`) with zero GCN/PS4 dependencies.

---

## Roadmap

### Implemented / Working today

- Modular shader translator `v2` and full graphics pipeline precompilation with `VK_EXT_graphics_pipeline_library`.
- Universal PC graphics layer on Vulkan with DRS (`drs_viewport` and `VK_EXT_descriptor_heap`), FSR 3.1 / FSR 4 injection, an in-game `Insert` overlay, and built-in game profile templates.
- The portable GTK4 launcher (`bine-x86_64.AppImage`) installs the layer on first run with zero game launch options. Its module loader uses the pure C99 `bine-sdk` ABI. The first frontend module is `bine-ps4`.

### Near-term / In progress

- Stabilize PC game profiles and expand coverage.
- Polish `bine-ps4` and expand multi-game support.
- Polish installation and launch workflows on Windows and SteamOS.

### Planned / Looking for contributors

- Upscaler replacement for games with built-in upscalers.
- RT denoiser integration and validation in games. The layer has a standalone `libbine_rt_denoiser.so` prototype and a Vulkan test.
- Additional graphics backends, including Metal for macOS and iOS, and support for Android.
- Additional platform frontends.

---

## 2. Three-Repository Architecture & Physical C99 ABI Isolation

As of December 2026, the physical 3-repository split is complete and enforced by linker version scripts (`cmake/bine_core.map` and `cmake/bine_ps4.map`):

```mermaid
flowchart LR
    subgraph SDK["bine-sdk (ccb63cf, 0BSD — 14 Pure C99 Headers)"]
        H1["base.h · sdk.h · mod_api.h\ndev_inspector.h · dev_module.h"]
        H2["frontend.h · shader_frontend_abi.h\nframe_plugin.h · upscaler_backend_abi.h\nframe_pipeline_sdk.h"]
        H3["gpu_vulkan_abi.h · gpu_resources_abi.h\ngpu_upscale_abi.h · gpu_render_abi.h"]
    end

    subgraph CORE["bine (db88b7b, LGPL-3.0-or-later + MIT Layer)"]
        LIB["libbine_core.so (15 C exports via cmake/bine_core.map)\nVulkan · Resources · Upscale · Render · Shader Core · VMA (5)"]
        SH["bine_shader_core (gpu/shader/)\nCFG · SSA IR · Mod DSL · SPIR-V 1.3"]
        LAY["VkLayer_bine_shader_mods (layers/shader_mods/, MIT)\nDRS Heap/Viewport · libbine_upscaler.so · FSR 3.1 / FSR 4"]
        HOST["bine-host · bine-replay · bb-gpu-capabilities"]
    end

    subgraph PS4["bine-ps4 (2b544cb, GPL-3.0-or-later)"]
        FE["libbine_ps4.so (4 C exports via cmake/bine_ps4.map)\nBineFrontendGetModule + 3 bine_dev_* symbols"]
        ORB["Orbis ELF/SELF Loader · HLE · libGnm · Zero-CP / D1"]
        GCN["gpu/gcn/ & gpu/platforms/ps4/shader/v2/\nGCN Decoder · SRT Plan · V2Ready"]
    end

    CORE -->|"compile-time #include"| SDK
    PS4 -->|"compile-time #include ONLY\n(ZERO bine C++ headers)"| SDK
    HOST -.->|"dlopen / LoadLibrary\nBineFrontendGetModule()"| FE
    FE -.->|"Pure C99 Vtables\nbine_gpu_*_get_api / bine_shader_core_get_api"| LIB
```

### Boundary & Symbol-Isolation Rules

1. **`bine-sdk` (`ccb63cf`, `0BSD`):** Ships **14 pure C99 ABI headers** in `include/bine/` (`base.h`, `sdk.h`, `mod_api.h`, `dev_inspector.h`, `dev_module.h`, `frontend.h`, `frame_plugin.h`, `frame_pipeline_sdk.h`, `upscaler_backend_abi.h`, `shader_frontend_abi.h`, `gpu_vulkan_abi.h`, `gpu_resources_abi.h`, `gpu_upscale_abi.h`, `gpu_render_abi.h`). Zero dependencies on `bine` or `bine-ps4`.
2. **`bine` (`db88b7b`, `LGPL-3.0-or-later`; `layers/shader_mods/` `MIT`):** Builds standalone (`libbine_core.so`, `bine_shader_core`, `bine-host`, `bine-replay`, `bb-gpu-capabilities`, `VkLayer_bine_shader_mods`) without `bine-ps4`. Enforced by `cmake/bine_core.map`, `libbine_core.so` exports **only 15 C symbols** (zero mangled `_Z*` C++ symbols):
   - 5 subsystem API getters: `bine_gpu_vulkan_get_api`, `bine_gpu_resources_get_api`, `bine_gpu_upscale_get_api`, `bine_gpu_render_get_api`, `bine_shader_core_get_api`;
   - 5 host bridge hooks: `bine_core_host_register_guest_memory`, `bine_core_host_register_mod_host`, `bine_core_host_register_game_hints`, `bine_core_host_register_runtime_services`, `bine_core_host_ensure_standalone_core_api`;
   - 5 VMA C functions operating on `BineGpuVmaAllocator`: `vmaCreateBuffer`, `vmaCreateImage`, `vmaDestroyBuffer`, `vmaDestroyImage`, `vmaInvalidateAllocation`.
3. **`bine-ps4` (`2b544cb`, `GPL-3.0-or-later`):** Translation-layer frontend for PlayStation 4 / Orbis. Includes **zero** `bine` C++ headers (`#include` is restricted strictly to `0BSD` `bine-sdk` C99 headers and `bine-ps4` internal directories). Enforced by `cmake/bine_ps4.map`, `libbine_ps4.so` exports **only 4 C symbols**: `BineFrontendGetModule`, `bine_dev_register_module`, `bine_dev_register_export`, and `bine_dev_log_stub`.

---

## 3. Licensing Model

The full license texts are in [LICENSE](LICENSE) (LGPLv3) and [LICENSES/GPL-3.0-or-later.txt](LICENSES/GPL-3.0-or-later.txt) (GPLv3, incorporated by LGPLv3). See [ADDITIONAL_TERMS.md](ADDITIONAL_TERMS.md) for the additional terms.

| Repository | License | Additional Terms & Governance |
|---|---|---|
| **`bine`** | `LGPL-3.0-or-later` (`layers/shader_mods/` `MIT`) | GPLv3 §7(b) attribution preservation (`AUTHORS.md` / contributor registry), GPLv3 §7(e) protection of the `bine` name (`ADDITIONAL_TERMS.md`), and an explicit **Mod Exception** permitting closed/proprietary or open mods using the documented Mod API (`bine-sdk`) to be distributed under any license. |
| **`bine-ps4`** | `GPL-3.0-or-later` | GNU General Public License v3.0 or later with section 7 attribution/name terms (`ADDITIONAL_TERMS.md`). Independent PS4/Orbis translation-layer frontend connecting exclusively through `bine-sdk` (`0BSD`). |
| **`bine-sdk`** | `0BSD` | Permissive zero-clause BSD (14 C99 ABI headers, minimal frontend example, mod examples) so mod authors, frontend integrators, and third-party frame plugins can include the headers without license friction. |

*(Optional GPL-licensed modules, when used by third parties, remain isolated behind the `0BSD` C99 ABI or in separate repositories and processes.)*

---

## 4. Core Module Map (`bine`)

| Area in `bine` | Responsibility |
|---|---|
| `include/bine/`, `cmake/bine_core.map` | Vendored `0BSD` C99 SDK headers (14 files) and strict 15-symbol ELF version script for `libbine_core.so` |
| `gpu/vulkan/` | Vulkan 1.3 instance/device creation, swapchain, timeline semaphores, command/staging pools, descriptor heap, `NvEmulation`, and `gpu_vulkan_c_abi.cpp` |
| `gpu/memory/`, `gpu/buffers/`, `gpu/textures/`, `gpu/resources/` | Chunk epochs, coherence tracking, VMA buffers, GPU fault scanner, host images, blitter/tiler, texture replacement, and `gpu_resources_c_abi.cpp` |
| `gpu/render/` | Bindless descriptor pools, `GplManager` (`LinkFast` / `LinkOptimized`), `gpl_spirv_cache.cpp`, `gpl_pipeline_cache.cpp`, secondary command buffers, and `gpu_render_c_abi.cpp` |
| `gpu/upscale/`, `gpu/dlss_bridge/`, `gpu/third_party/fsr-vulkan/` | `TemporalUpscaler` (FSR 3.1 / TAA / FSR 1), `Fsr4Upscaler`, `Fsr411::Upscaler`, `FsrAmd`, `Dlss`, `FrameGeneration`, `CameraMotion`, `ObjectMotion`, `SceneTargets`, `Smaa`, `Vbao`, and `gpu_upscale_c_abi.cpp` |
| `gpu/shader/core/`, `gpu/shader/v2/` | `bine_shader_core`: C99 shader bridge (`shader_c_abi.cpp`), CFG structurizer & `exec_lift`, `Uniform`/`Varying` SSA IR, mod injection DSL, and SPIR-V 1.3 emitter |
| `layers/shader_mods/` | Universal PC Vulkan layer (`VkLayer_bine_shader_mods` / `VK_LAYER_BINE_implicit`), `DrsHeap`, `DrsViewport`, `DrsSpirv`, `libbine_upscaler.so`, `libbine_upscaler_fsr3.so`, and `layers/shader_mods/tools/bine-mod-ctl` |
| `gpu/shim/`, `gpu/capture/`, `gpu/common/`, `tools/` | Frontend loader (`bine_frontend_loader.cpp`), host bridge (`bine_host_bridge.cpp`), `.binecap` capture/replay, `tools/bine_host.cpp`, `tools/bine_replay.cpp`, and `tools/gpu_capabilities.c` |

---

## 5. Key Architectural Principle: Pure C99 ABI Across All Subsystems

Every interaction between `bine`, translation-layer frontends (`bine-ps4`), and external frame/upscaler plugins passes exclusively through versioned C99 `struct_size` / `abi_version` POD tables in `include/bine/`:

- **Vulkan, Resources, Render & Upscale C99 Vtables:** `gpu_vulkan_abi.h` (`bine_gpu_vulkan_get_api`), `gpu_resources_abi.h` (`bine_gpu_resources_get_api`), `gpu_render_abi.h` (`bine_gpu_render_get_api`), and `gpu_upscale_abi.h` (`bine_gpu_upscale_get_api`) expose opaque handles (`BineGpuInstanceHandle`, `BineTemporalUpscalerHandle`, `BineGplManagerHandle`, etc.) with zero C++ class layout coupling.
- **Host Services & Guest Memory Bridges:** `BineGuestMemoryOps`, `BineModHostOps`, `BineGameHints`, and `BineRuntimeServicesOps` (`include/bine/frontend.h`, `gpu/shim/bine_host_bridge.cpp`) register guest VMA trap/read callbacks and runtime Knowledge Profiles without linker dependencies on frontend symbols.
- **Shader Translator C99 Boundary:** Frontends decode guest ISA into `bine_shader_core` exclusively via `include/bine/shader_frontend_abi.h` (`BineShaderFrontendGetVtable` ↔ `bine_shader_core_get_api` and `BineSpirvCustomEmitterVtable`; see [docs/MODULAR_TRANSLATOR.md](docs/MODULAR_TRANSLATOR.md)).
- **Frame & Upscaler Plugin C99 Boundary:** `include/bine/frame_plugin.h` (`BineFramePluginGetVtable`) and `include/bine/upscaler_backend_abi.h` (`bine_upscaler_backend_get_v1`) isolate external upscalers (FSR 3.1.4, FSR 4, XeSS) from core LGPL binaries (see [docs/PC_VULKAN_LAYER.md](docs/PC_VULKAN_LAYER.md) and [docs/UPSCALER_INTEGRATION_PATHS.md](docs/UPSCALER_INTEGRATION_PATHS.md)).

---

## 6. Contributors & AI Attribution

### Maintainer & AI Assistants

| Contributor | Role |
|---|---|
| [@deadinside28](https://github.com/deadinside28) | Project author & lead maintainer |
| [@claude](https://github.com/claude) (`Claude Opus 5.5 / Sonnet 5.5`) | Architecture, deep audits, shader translator v2, code review |
| [Gemini 4](https://github.com/apps/gemini-code-assist) (`gemini-code-assist[bot]`) | Orchestration, GPU/CPU optimization, verification, SDK & packaging |
| [DeepSeek](https://github.com/deepseek-ai) | Implementation, optimization passes, test suites |
| [OpenAI Codex](https://github.com/apps/chatgpt-codex-connector) (`chatgpt-codex-connector[bot]`) | Implementation and tooling |

*(Full AI methodology and real commit statistics: [docs/AI_WORKFLOW.md](docs/AI_WORKFLOW.md).)*

### Community & `bbport` Contributors

Many fixes, features, translations, and ideas from `bbport` pull requests and community forks directly shaped `bine`:

| Contributor | Key contributions |
|---|---|
| [@AndiMajore](https://github.com/AndiMajore) | `fsr4cap`, private ImGui in `libbbgpu.so`, GX heap 1 MiB, FIFO Relaxed, SnormNz |
| [@whp199](https://github.com/whp199) | Detiler VRAM tiling, swapchain-recreate submit guard, guest hooks, occlusion guard |
| [@unTanana](https://github.com/unTanana) | Linux DLSS Super Resolution, add-on folder detection, FSR 4.1.1 AppImage, retail profiles |
| [@SrShadowy](https://github.com/SrShadowy) | Engine & buffer-cache guards, shader catalog, input/UX and Linux fixes |
| [@ayozetr](https://github.com/ayozetr) | Image checks, 60 FPS eboot, FPU state, high-FPS fixes, SRT walker zero-fill |
| [@adds39939](https://github.com/adds39939) | DLSS Frame Generation and NVIDIA Reflex |
| [@Supermedo](https://github.com/Supermedo) | Windows launcher package layout and Windows fork improvements |
| [@Awakenchan](https://github.com/Awakenchan) | Async-pipeline ideas and upstream runtime research |
| [@andrR89](https://github.com/andrR89) | Swapchain retirement via `oldSwapchain` (NVIDIA Wayland crash fix) |
| [@msisovic](https://github.com/msisovic) | Guest thread handles `< 40 bits`, loading deadlock fixes |
| [@axpico](https://github.com/axpico) | Evicted-texture wait before full-VRAM failure |
| [@iannitram](https://github.com/iannitram) | Keep FSR 3.1 out of protected memory |
| [@wheat32](https://github.com/wheat32) | Larger graphics heaps for texture packs |
| [@Aryxa](https://github.com/Aryxa), [@Obrikash](https://github.com/Obrikash), [@guitaripod](https://github.com/guitaripod) | DLSS `libcuda` / optional-extensions fixes, FSR 4 stats pipeline (`BB_FSR4_STATS`) |
| [@SaeedShow](https://github.com/SaeedShow), [@Bainianzzz](https://github.com/Bainianzzz), [@ArenaMMORPG](https://github.com/ArenaMMORPG), [@lapothecary](https://github.com/lapothecary) | Native mouse look, Souls-like bindings, per-controller dead zones, mouse auto-rotation |
| [@guutol](https://github.com/guutol) | Trophies runtime and `trophies.jsonl` |
| [@SrDeTs](https://github.com/SrDeTs), [@IgorWarzocha](https://github.com/IgorWarzocha), [@Qiming-Liu](https://github.com/Qiming-Liu), [@AyrtonSanabio](https://github.com/AyrtonSanabio), [@Sarxzer](https://github.com/Sarxzer), [@hideoneric](https://github.com/hideoneric), [@JuanraCM](https://github.com/JuanraCM), [@itachi-re](https://github.com/itachi-re) | Launcher translations (PT-BR, ZH-CN, FR), language selector, log export, `nix-shell` fixes |
| [@Teefpyre](https://github.com/Teefpyre), [@nick24051998](https://github.com/nick24051998), [@PabloVSouza](https://github.com/PabloVSouza), [@godlyfast](https://github.com/godlyfast), [@GoncaloLobo0](https://github.com/GoncaloLobo0), [@CharlExMachina](https://github.com/CharlExMachina), `ethan`, `Carlos Eduardo Pérez Villanueva`, `Tobias Winkler` | Community fork core/render, graphics/UX, and high-FPS fixes |

See [AUTHORS.md](AUTHORS.md) for the complete contributor and upstream attribution table (`shadPS4`, `FreeBSD`, `yuzu`, `RPCS3`, `sirit`, `VMA`, `AMD FidelityFX`, `Khronos`).

---

## Community

- **Discord:** https://discord.gg/hgdauHFrM

## Support the Project

If you would like to support ongoing development of `bine`:

- **Boosty:** https://boosty.to/deadinside_28/donate
- **Lava.top:** https://app.lava.top/1588995932?tabId=donate
- **Tribute (Telegram):** https://web.tribute.tg/d/U8u
