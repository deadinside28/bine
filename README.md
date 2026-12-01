# `bine` — Cross-Platform Vulkan Meta-Engine

> **Russian version:** [README.ru.md](README.ru.md)

## 1. What is `bine`?

`bine` is a cross-platform Vulkan **meta-engine**: a modular graphics runtime, shader translation core, universal upscaler/denoiser replacement layer, and modding platform. It operates across two complementary domains through a single architecture:

1. **Native Execution & Pluggable Frontends** (starting with PlayStation 4 via [`bine-ps4`](https://github.com/deadinside28/bine-ps4) over the `0BSD` C ABI in [`bine-sdk`](https://github.com/deadinside28/bine-sdk), extensible to other console/graphics frontends) — executing guest x86-64 binaries natively without CPU emulation.
2. **Universal Vulkan Layer for Regular PC Games (non-PS4: Vulkan / DXVK / VKD3D-Proton — *in active development*):** an independent implicit Vulkan layer (`VkLayer_bine_shader_mods`) bringing `bine`'s frame-plugin architecture, **upscaler replacement/injection** (`libbine_upscaler.so`), **RT denoiser replacement** (`libbine_rt_denoiser.so`), shader mods, and live `Insert` overlay to ordinary PC titles without modifying game binaries.

Core subsystems provided by `bine`:

- **Guest Memory Import & Coherence Model:** Virtual memory tracking, chunked/paged host-import into Vulkan, buffer/texture caches, and write-trap/epoch coherence.
- **Pass Pipeline & D1 Direct Executor:** High-throughput Vulkan command recording (`GameVkDirect`) with secondary command buffer pooling, flat descriptor preparation (`HostPrep` / `Ready`), and fallback compatibility.
- **Universal PC Vulkan Layer (`layers/shader_mods/`, *WIP*):** (see [docs/FRAME_PIPELINE_AND_PLUGIN_API.md](docs/FRAME_PIPELINE_AND_PLUGIN_API.md))
  - **Upscaler replacement & injection for non-PS4 PC games (`libbine_upscaler.so`):** replaces existing upscalers or injects a synthesized pre-UI temporal upscaler (FSR 3.1 / FSR 4 / DLSS) using dynamic resolution viewport/UV rewriting (`drs_viewport` / `swapchain_upscale`), viewport jitter, `VK_EXT_graphics_pipeline_library`, `VK_KHR_maintenance5`, and fail-safe frame verdict veto.
  - **Ray-Tracing denoiser replacement (`libbine_rt_denoiser.so`, *WIP*):** intercepts RT denoiser passes in PC Vulkan/DXVK/VKD3D games via role classification (`intercept_roles`, `shader_catalog`, `bine-shader-catalog`) to swap built-in denoisers with alternative or lighter implementations.
- **Integrated Upscalers & Frame Generation:** Built-in FSR 3.1, FSR 4.1.x (including INT8 Lite for handhelds), DLSS bridge, and Frame Generation.
- **Modular Shader Translator (v2):** Platform-neutral SSA IR, control-flow structurizer, mod injection DSL, and pluggable backend code generation (currently Vulkan SPIR-V 1.3).
- **Mod System, Overlay & Launcher:** TOML mod manifests, Lua scripting, Ed25519 package signatures, ImGui overlay with Frame Debugger (`F8`), and desktop launcher.

---

## 2. Three-Repository Architecture & Clean C ABI

The project is split into three repositories with strict compile-time and runtime isolation:

```mermaid
flowchart LR
    subgraph SDK["bine-sdk (0BSD)"]
        H1["include/bine/sdk.h\ninclude/bine/mod_api.h"]
        H2["include/bine/dev_inspector.h\ninclude/bine/dev_module.h"]
        H3["include/bine/frame_plugin.h\ninclude/bine/upscaler_backend_abi.h"]
        H4["include/bine/frontend.h\nframe_pipeline_sdk.h (legacy)"]
    end

    subgraph CORE["bine (LGPL-3.0-or-later)"]
        R["Renderer & D1 Executor"]
        M["Memory & Coherence"]
        V["Vulkan Backend & Layer"]
        U["Upscalers (FSR3/4, DLSS) & FG"]
        T["Translator v2 Core & SPIR-V Backend"]
        MOD["Mod Runtime & Overlay"]
    end

    subgraph PS4["bine-ps4 (GPL-3.0-or-later)"]
        L["Orbis ELF/SELF Loader & HLE"]
        G["libGnm (42/42) & PM4 CP"]
        F["GCN Decoder, mem/ & SRT Plan"]
        P["PS4 Game Profiles & Patches"]
    end

    CORE -->|"compile-time #include"| SDK
    PS4 -->|"compile-time #include ONLY"| SDK
    CORE -.->|"dlopen / LoadLibrary\nBineFrontendGetModule()"| PS4
```

### Boundary Rules

1. **`bine-sdk` (`0BSD`):** Contains only pure C99 headers (`<stdint.h>`, `<stddef.h>`, optional `vulkan.h`), a minimal frontend example, mod examples, and Ed25519 signing/packaging tools. It has zero dependencies on `bine` or `bine-ps4`.
2. **`bine-ps4` (`GPL-3.0-or-later`):** At compile time, `bine-ps4` sees **only** `bine-sdk/include` and its own internal directories. Direct `#include` of `bine` C++ headers (`LGPL-3.0-or-later`) in `bine-ps4` is strictly forbidden.
3. **`bine` (`LGPL-3.0-or-later`):** Builds standalone core targets (`libbine_core.so`, `bine_shader_core`, `bine-replay`, `bb-gpu-capabilities`, `VkLayer_bine_shader_mods`) without `bine-ps4` and loads `libbine_ps4.so` / `bine_ps4.dll` dynamically (`dlopen` / `LoadLibrary`) via `BineFrontendGetModule` from `include/bine/frontend.h` (while monorepo `build.sh` still builds `bb-probe` + `libbbgpu.so` alongside `libbine_ps4.so`).

> **`v0.1.0` Split Note:** In `v0.1.0`, `bine` ships the platform-neutral shader core (`BineCore`), `bine-host`, `bine-replay`, and `VkLayer_bine_shader_mods`, while the full PS4 runtime and GCN/Vulkan renderer (`libbbgpu.so` + `bb-probe`) live in `bine-ps4` linking against `BineCore` + `BineSdk`.

---

## 3. Licensing Model

| Repository | License | Additional Terms & Governance |
|---|---|---|
| **`bine`** | `LGPL-3.0-or-later` | GPLv3 §7(b) attribution preservation (`AUTHORS.md` / contributor registry), GPLv3 §7(e) protection of the `bine` name, and an explicit **Mod Exception** permitting closed/proprietary or open mods using the documented Mod API (`bine-sdk`) to be distributed under any license. Contributions require **CLA + DCO**. |
| **`bine-ps4`** | `GPL-3.0-or-later` | GNU General Public License v3.0 or later with section 7 attribution/name terms (`ADDITIONAL_TERMS.md`). Independent PS4/Orbis frontend module connecting exclusively through `bine-sdk` (`0BSD`). |
| **`bine-sdk`** | `0BSD` | Permissive zero-clause BSD (C99 ABI headers, minimal frontend example, mod examples) so mod authors, frontend integrators (e.g. DXVK/D3D), and proprietary/open plugins can include the headers without license friction. |

*(Optional GPL-licensed modules, if used by third parties, remain in separate repositories and separate processes.)*

---

## 4. Core Module Map (Target Layout)

| Area in `bine` | Responsibility |
|---|---|
| `gpu/layer/`, `gpu/memory/`, `gpu/buffers/` | Guest memory import, page-watch, chunk epochs, buffer cache, and coherence model |
| `gpu/textures/`, `gpu/render/` | Texture cache, pass pipeline, `PipelineCache`, `Bindless`, `GameVkDirectory` / `GameVkExecute` |
| `gpu/vulkan/`, `layers/shader_mods/` | Vulkan device/swapchain/command primitives and universal Vulkan mod/DRS layer |
| `gpu/upscale/`, `gpu/dlss_bridge/`, `gpu/patches/fsr-vulkan/` | Temporal upscalers (FSR 3.1, FSR 4.1.1 Lite/Quality, DLSS) and Frame Generation |
| `gpu/shader/v2/` (core + backends) | Neutral CFG structurizer, `exec_lift`, SSA IR (`Uniform`/`Varying`), optimizations, `inject`, and SPIR-V 1.3 backend |
| `gpu/shim/` (core subset), `gpu/capture/`, `gpu/common/` | SDL3 window, ImGui overlay, Frame Debugger, `.binecap` capture, TOML knowledge profiles |
| `frontends/frame_host/`, `launcher/`, `packaging/` | External Vulkan frontend host (`libbine_frame.so`), desktop launcher, AppImage / Windows packaging |

---

## 5. Key Architectural Principle: Clean C ABI

Every cross-repository interaction goes through flat C99 POD structs and function-pointer tables in `bine-sdk`:

- **Memory & Traps:** `BineGuestMemoryOps` abstracts guest memory read/write, VMA clamping, and page protection traps so `bine` never calls `runtime_memory_*` directly by linker symbol.
- **Game Hints & Knowledge Profiles:** Platform-specific game profiles (`bine-ps4`) pass runtime hints via `BineCoreApi::set_game_hints`, while the generic TOML knowledge-profile parser (`Lookup`, `ResolveShaderAlias`) lives in `bine` so shader injections and Lua mods work across all frontends.
- **Shader Translator Boundary:** Frontends decode guest ISA into a neutral IR + resource plan via the upcoming C ABI boundary (detailed in [docs/MODULAR_TRANSLATOR.md](docs/MODULAR_TRANSLATOR.md)).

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
| [@Aryxa](https://github.com/Aryxa), [@Obrikash](https://github.com/Obrikash), [@guitaripod](https://github.com/guitaripod) | DLSS `libcuda` / optional-extensions fixes, FSR 4 stats pipeline |
| [@SaeedShow](https://github.com/SaeedShow), [@Bainianzzz](https://github.com/Bainianzzz), [@ArenaMMORPG](https://github.com/ArenaMMORPG), [@lapothecary](https://github.com/lapothecary) | Native mouse look, Souls-like bindings, per-controller dead zones, mouse auto-rotation |
| [@guutol](https://github.com/guutol) | Trophies runtime and `trophies.jsonl` |
| [@SrDeTs](https://github.com/SrDeTs), [@IgorWarzocha](https://github.com/IgorWarzocha), [@Qiming-Liu](https://github.com/Qiming-Liu), [@AyrtonSanabio](https://github.com/AyrtonSanabio), [@Sarxzer](https://github.com/Sarxzer), [@hideoneric](https://github.com/hideoneric), [@JuanraCM](https://github.com/JuanraCM), [@itachi-re](https://github.com/itachi-re) | Launcher translations (PT-BR, ZH-CN, FR), language selector, log export, nix-shell fixes |
| [@Teefpyre](https://github.com/Teefpyre), [@nick24051998](https://github.com/nick24051998), [@PabloVSouza](https://github.com/PabloVSouza), [@godlyfast](https://github.com/godlyfast), [@GoncaloLobo0](https://github.com/GoncaloLobo0), [@CharlExMachina](https://github.com/CharlExMachina), `ethan`, `Carlos Eduardo Pérez Villanueva`, `Tobias Winkler` | Community fork core/render, graphics/UX, and high-FPS fixes |

See [AUTHORS.md](AUTHORS.md) for the complete contributor and upstream attribution table (`shadPS4`, `FreeBSD`, `yuzu`, `RPCS3`, `sirit`, `VMA`, `AMD FidelityFX`, `Khronos`).

---

## Support the Project

If you would like to support ongoing development of `bine`:

- **Boosty:** https://boosty.to/deadinside_28/donate
- **Lava.top:** https://app.lava.top/1588995932?tabId=donate
- **Tribute (Telegram):** https://web.tribute.tg/d/U8u
