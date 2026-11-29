# Статус и возможности (ноябрь 2026)

> **English version:** [STATUS_AND_CAPABILITIES.md](STATUS_AND_CAPABILITIES.md)

Честный инженерный срез состояния `bine` на ноябрь 2026 года: что уже работает, что не оправдало ожиданий или остаётся под экспериментальными флагами, и что поддерживается прямо сейчас.

---

## 1. Что получилось и работает сейчас

### Bloodborne на Steam Deck (15 Вт TDP, от сети, 26.11.2026)
- **Производительность (`640×400 → 1280×800`, 11 оптимизаций в `default 1`):**
  - `LTO` без PGO: **`44,7 FPS`** (`FPS_MEDIAN6`, `.sum` **`42,60 FPS`**).
  - Со свежим **`LTO + BB-Deck PGO`** (A/B 3 пары `A B B A A B`):
    - **База `FPS_MEDIAN6`:** **`47,2 FPS`** (`.sum` **`46,85 FPS`**, пик **`47,9 FPS`**; **`+5,6 %`** / **`+10,0 %`** к сборке без PGO).
    - **FSR 3.1:** **`46,95 FPS`**.
    - **FSR 4.1.2 `lite_lossy`:** медиана **`41,30 FPS`** (пик **`42,9 FPS`**).
    - **FSR 4.1.2 `lite_lossy` + Frame Generation (`BB_FG_OPTICAL_FLOW=0`):** **`38,30 base / ~76,6 presented FPS`**.
- **Прямой исполнитель D1 (`BB_GAME_VK_DIRECT=1`):** покрывает **95,7 %–96,9 %** draw в Bloodborne без fallback на Stage A/B, с `0` расхождений под `DIRECT=verify` и `0` `GPU_RESET`.
- **Сжатие шейдеров `v2 Ready`:** `ps bb10e440` сокращён с **`6 633 → 1 154` инструкций** (`29,0 → 6,3 КиБ`, ветки **`319 → 2`**); по 309 PS: **`801k → 255k` инструкций (`−68 %`)**, шейдеров `>32 КиБ`: **`54 → 3`**.
- **HostPrep v2 (`BB_GAME_VK_DIRECT_HOST_PREP_V2=1`) и DrawCacheOpt:** снижает время compute-диспатча `ready_flat_prep` (`cs fefebf9f`) на **52 %–83 %** (`1,12–3,56 мс → 0,55–0,60 мс/кадр`), сокращает промахи `DrawCache` на **64,2 %** (`75,3 % → 91,2 %`) и ускоряет `record_draw` на **`−2,1 мкс/draw`**.

### inFAMOUS Second Son (Steam Deck и ПК)
- **Транслятор шейдеров v2:** просканировано **10 374** программы inFAMOUS; **100 %** валидного SPIR-V при `subgroup_size=64` (AMD) и `subgroup_size=32` (NVIDIA) с **`0` ошибок `spirv-val`**.
- **Steam Deck (мост, 13k draw/кадр):** **`6,3 FPS`** (жёсткий CPU-упор).
- **Vulkan Validation, NVIDIA Turing и DCC (ПК):** на ПК проходит `VK_LAYER_KHRONOS_validation` с **`0` VUID** и эмуляцию NVIDIA Turing (`BB_EMULATE_NV_LIMITS=turing`) с **`0` ошибок**. `BB_IMAGE_DCC_RT=1` даёт **100 % DCC (`48/48`)** на `960×540` и **`35/43`** на `1280×720`.
- **Разгрузка CPU на ПК:** стек из 9 флагов без `HOOK_DIRECT` (`NOHOOK_9`) снижает нагрузку потока `bb:GpuComm` на **−11,3…−12,2 п.п.** (`73,8 %–80,2 % → 62,5 %–68,0 %`).
- *(Подробный аудит тоннеля и моста inFAMOUS см. в [GAMES_INFAMOUS.ru.md](https://github.com/deadinside28/bine-ps4/blob/main/docs/GAMES_INFAMOUS.ru.md).)*

### Mod SDK (`v1..v2`) и инструменты разработчика
- **C99 SDK (`bine-sdk`):** `include/bine/{sdk,mod_api,dev_inspector,dev_module,frame_plugin,upscaler_backend_abi,frontend}.h` (и legacy `frame_pipeline_sdk.h`, `0BSD`) для внешних HLE-модулей (`BB_DEV_MODULES`), запросов семантики draw, живых параметров инъекций шейдеров, единых плагинов кадра и динамической `dlopen`/`LoadLibrary`-загрузки автономной `libbine_ps4.so` через `BineFrontendGetModule`.
- **Система модов:** TOML-манифесты (`mod.toml` / `enabled.toml`), замена текстур, пользовательские пост-проходы (`mod_passes`), DSL-инъекции шейдеров v2 (`*.inject.glsl` с `vertex_pos` и `mod_params[0..3]`), Lua-скриптинг и подпись пакетов Ed25519.
- **Оверлей и отладчик кадра (`F8`):** просмотр draw, бейджей семантики (`[Scene3D]`, `[Skinned]`, `[Instanced]`, `[Translucent]`, `[SurfaceUV]`) и экспорт шаблона мода.

### Универсальный Vulkan-слой для ПК-игр (`VkLayer_bine_shader_mods`, не-PS4 — *WIP*)
- **Подмена и инъекция апскейлеров (`libbine_upscaler.so`, *в активной разработке*):** работает независимо от PS4-фронтенда в обычных ПК-играх на Vulkan / DXVK / VKD3D-Proton. Поддерживает моды шейдеров, переписывание DRS viewport/UV, отрицательную высоту viewport DXVK `(0, H, W, -H)`, `VK_EXT_graphics_pipeline_library` (вложенные и смешанные пайплайны), `VK_KHR_maintenance5` (inline `VkShaderModuleCreateInfo`), `vkCmdPushDescriptorSetWithTemplate*`, fail-safe вето кадра (`BINE_DRS_UNRESOLVED_VETO=1`) и скрытие `VK_EXT_descriptor_heap` при DRS.
- **Подмена RT-денойзеров (`libbine_rt_denoiser.so`, *в активной разработке*):** использует тот же конвейер плагинов кадра и каталогизации шейдеров (`bine-shader-catalog` / `intercept_roles`) для перехвата и замены встроенных денойзеров трассировки лучей в ПК-играх.
- **Проверка:** все регрессионные тесты слоя (`test_drs_viewport` включая режим `verdict`, `test_classify`, `test_layer_catalog`, `test_descriptor_advanced`, `test_upscaler_metaphor`, `test_frame_pipeline_sdk`) проходят под `VK_LAYER_KHRONOS_validation` с **`0` VUID**; живая доводка на реальных DXVK/VKD3D-играх идёт прямо сейчас.

### Прекомпиляция шейдеров на GPL (`VK_EXT_graphics_pipeline_library`, `BB_SHADER_PRECOMPILE_GPL=1` по умолчанию)
- **Без `shader_recipes.bin`:** 4-частные библиотеки `GplManager` (`LinkFast ~5,5–9,3 мкс`), `V2FrontEndCache`, game-agnostic синтез `v2_stage_synth` и сканер `ShaderScanner` с кэшами `gpl_spirv_cache.bin` + `gpl_states.bin` (периодический неблокирующий flush каждые 5 с).
- **Bloodborne на Steam Deck (чистый кэш без рецептов):** неблокирующий фоновый холодный скан (`BB_SHADER_PRECOMPILE_SYNC=0`, ~53–56 с на 9 847 программ); **тёплый прогрев за `1,28 с`** (2 642 записи, ускорение ~40× относительно холодного скана), **`0` компиляций шейдеров/пайплайнов в уровне**, `0` `GPU_RESET`.
- **inFAMOUS Second Son (ПК):** `0` новых VUID под `VK_LAYER_KHRONOS_validation`, асинхронный старт без рецептов и корректный сброс `gpl_states.bin`.

### Кросс-компиляция под Windows (`x86_64-w64-mingw32`)
- **Чистая сборка:** `bb-probe.exe` собирается чисто через `x86_64-w64-mingw32` (**`0` Linux-зависимостей**).

---

## 2. Что НЕ получилось и текущие ограничения

| Область | Честный статус / ограничение |
|---|---|
| **Выборочный `Wave32` на RDNA2 (Steam Deck)** | `BB_V2_STRUCTURED_EXEC` + `BB_V2_STRUCTURED_EXEC_LOOP` + `BB_V2_AUTO_WAVE32_SELECTIVE` дают 100 % валидный SPIR-V на 20 221 шейдере, но на RDNA2 Deck (Bloodborne, `1600 МГц`) `Wave32` всё ещё на **−1,36 %** медленнее (`36,80 → 36,30 FPS`). Оставлен `default 0` для RDNA2; полезен для NVIDIA (`subgroup_size=32`). |
| **Optical Flow в Frame Generation** | FSR 3.1 Optical Flow забирал значительную часть бюджета FG (до **~44 %** бюджета FG в ранних замерах; `~0,39 мс/кадр` на ПК 720p→1080p). Отключён через `BB_FG_OPTICAL_FLOW=0` без визуальных потерь; для FG нужны векторы движения частиц/прозрачных и HUD-less вывод. |
| **Compute и `DrawIndexIndirect` в D1** | Пока не переведены на прямой путь D1. Compute-диспатчи (~920/кадр на мосту inFAMOUS) и `DrawIndexIndirect` (`rec_indirect = 31k` за 120 кадров на мосту inFAMOUS) уходят в Stage B fallback. |
| **`HOOK_DIRECT` (`BB_GAME_VK_DIRECT_HOOK_DIRECT`)** | Отлично работает в Bloodborne (`100 %` direct, `−51,4 п.п.` `TOTAL CPU`, `−0,45 Вт`), а на inFAMOUS `no_ab` восстановлен до `94,0 %`; оставлен **`default 0`** до проверки на большем числе игр. |
| **Универсальный ПК-слой (апскейлеры и RT-денойзеры — *WIP*)** | Идёт активная стабилизация на реальных DXVK/VKD3D-играх. При неотслеженных дескрипторах (`sampled.empty()`) 2D-выборки не масштабируются, а `BINE_DRS_UNRESOLVED_VETO=1` чисто откатывает кадр в натив; полные MRT/R11G11B10 DRS-цепочки и профили подмены RT-денойзеров находятся в активной доработке. |
| **Прекомпиляция шейдеров (GPL)** | Включена по умолчанию (`BB_SHADER_PRECOMPILE_GPL=1`) для драйверов с `VK_EXT_graphics_pipeline_library` (тёплый прогрев `1,28 с`, `0` компиляций в уровне). На самом первом холодном запуске фоновый скан занимает ~53–56 с на Steam Deck; путь на `VK_EXT_shader_object` для драйверов без GPL остаётся в роадмапе. |

---

## 3. Поддерживаемое оборудование и платформы

- **Linux (ПК и Steam Deck / SteamOS):** основная платформа (`RADV` / Mesa Vulkan 1.3, SDL3, упаковка AppImage).
- **GPU NVIDIA:** проверено через `BB_EMULATE_NV_LIMITS=turing` (`subgroup_size=32`, `VK_KHR_fragment_shader_barycentric`, без расширений `VK_AMD_*`); поддерживается DLSS-мост.
- **Windows:** поддерживаемая цель сборки (`gpu/vulkan/win32/`, лаунчер и упаковка).
