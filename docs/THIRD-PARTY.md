# Third-Party Notices (`bine`)

This document lists third-party headers, libraries, and specifications referenced or linked by
the `bine` core repository (`LGPL-3.0-or-later` with `ADDITIONAL_TERMS.md`), as cited in `LICENSE`
and `NOTICE`.

## 1. Public C ABI Boundary (`include/bine/*.h`)

- **License**: `0BSD` (Zero-Clause BSD)
- **Scope**: `include/bine/frontend.h`, `include/bine/shader_abi.h`, `include/bine/mod_api.h`, and
  companion headers mirrored identically across `bine-sdk`, `bine`, and frontend modules so
  independent frontends and mods compile and link without copyleft propagation across the C ABI.

## 2. External Libraries & Specifications

| Component | Role in `bine` | License |
| --- | --- | --- |
| Khronos `Vulkan-Headers` & `SPIRV-Headers` | Vulkan 1.3 and SPIR-V 1.3 definitions | `Apache-2.0` / `MIT` |
| Khronos `SPIRV-Tools` & `glslang` | Offline/runtime shader validation & internal compute shaders | `Apache-2.0` / `BSD-3-Clause` |
| `sirit` (`gpu/third_party/sirit`) | Runtime SPIR-V binary module emission in `bine_shader_core` | `BSD-3-Clause` |
| `SDL3` | Windowing, input, audio, and display capability probing | `Zlib` |
| `Dear ImGui` | In-engine debug overlay and frame inspector | `MIT` |
| `fmt` | Text and log formatting | `MIT` |
| `Boost` (header-only containers) | Small-buffer `static_vector` and intrusive utilities | `BSL-1.0` |
| `tsl::robin_map` | Fast hash tables in pipeline/resource caches | `MIT` |
| `xxHash` | Non-cryptographic state & shader hashing | `BSD-2-Clause` |
| AMD FidelityFX SDK (`fsr-vulkan`) | Temporal upscaling & frame generation shaders | `MIT` |

## 3. Separation from Platform Modules

`bine` contains zero Sony SDK material and zero GPL-only emulator code. Platform-specific frontend
plugins such as `bine-ps4` (`GPL-3.0-or-later`, see `bine-ps4/NOTICE` for `shadPS4` heritage) live
in separate repositories and interact with `bine` strictly via the `0BSD` `bine-sdk` C ABI.
