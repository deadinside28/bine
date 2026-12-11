# Статус и возможности (декабрь 2026)

> **English version:** [STATUS_AND_CAPABILITIES.md](STATUS_AND_CAPABILITIES.md)

Инженерный срез состояния графического мета-движка и экосистемы прослойки трансляции `bine` на **декабрь 2026 года**: завершённая физическая C99 ABI-изоляция трёх репозиториев, верифицированные бенчмарки на настольном ПК и Steam Deck, активные подсистемы D1 / Zero-CP / GPL и актуальные ограничения для контрибьюторов.

---

## 1. Что работает сейчас

### 1.1. Завершённая C99 ABI-изоляция 3 репозиториев (декабрь 2026)
- **`bine-sdk` (`ccb63cf`, `0BSD`):** 14 чистых C99 ABI-заголовков в `include/bine/` (`base.h`, `sdk.h`, `mod_api.h`, `dev_inspector.h`, `dev_module.h`, `frontend.h`, `frame_plugin.h`, `frame_pipeline_sdk.h`, `upscaler_backend_abi.h`, `shader_frontend_abi.h`, `gpu_vulkan_abi.h`, `gpu_resources_abi.h`, `gpu_upscale_abi.h`, `gpu_render_abi.h`).
- **`bine` (`db88b7b`, `LGPL-3.0-or-later`; `layers/shader_mods/` — `MIT`):** автономное GPU-ядро, ядро транслятора шейдеров (`bine_shader_core`) и универсальный ПК-слой Vulkan. Через `cmake/bine_core.map` библиотека `libbine_core.so` экспортирует **ровно 15 C-символов** (`bine_gpu_{vulkan,resources,upscale,render}_get_api`, `bine_shader_core_get_api`, `bine_core_host_register_{guest_memory,mod_host,game_hints,runtime_services}`, `bine_core_host_ensure_standalone_core_api` и 5 C-функций VMA `vmaCreateBuffer`, `vmaCreateImage`, `vmaDestroyBuffer`, `vmaDestroyImage`, `vmaInvalidateAllocation`) и **ноль манглированных `_Z*` C++-символов**.
- **`bine-ps4` (`2b544cb`, `GPL-3.0-or-later`):** фронтенд прослойки трансляции PS4 с прямым нативным запуском x86-64 кода. Через `cmake/bine_ps4.map` библиотека `libbine_ps4.so` экспортирует **ровно 4 C-символа** (`BineFrontendGetModule`, `bine_dev_register_module`, `bine_dev_register_export`, `bine_dev_log_stub`) и собирается с **нулём `#include` C++-заголовков `bine`**.

### 1.2. Верифицированные замеры производительности (декабрь 2026, сборка поверх C99 ABI)

#### Настольный ПК (`Ryzen 7 5700X3D + Radeon RX 7800 XT`, нативное `2560×1080`, LTO)
- ***Bloodborne*:** **`86,4–87,9 FPS`** (`1% low` **`65,9 FPS`**, покрытие прямого пути **D1 `93,1 %`**, **`0`** компиляций шейдеров/пайплайнов в установившемся режиме; холодный → тёплый старт **`+86 с → +50 с`**).
- ***inFAMOUS: Second Son* (сцена на мосту, `12,3k` draw/кадр):** чистый запуск и рендер со всеми слоями HUD и `0` VUID валидации (холодный → тёплый старт **`+73 с → +26 с`**; текущее узкое место в динамике — шторм перекомпиляций из-за `PA_CL_UCP_0` в `stage_state_hash`).

#### Steam Deck (`1280×800`, FSR 3)
- ***Bloodborne*:** **`40,7 FPS`** (LTO) → **`42,8 FPS`** (пик **`43,0 FPS`**, LTO + PGO, **`91,7 мкс/draw`**, **`−37,4 %` CPU/draw**).
- ***inFAMOUS: Second Son* (сцена на мосту, `12,3k` draw/кадр):** **`5,2 FPS`**, чистое изображение и полный HUD, **`0`** GPU faults и ресетов.

### 1.3. Прямое исполнение D1 / R2 / Zero-CP и `V2Ready`

Пункты о D1 и `V2Ready` относятся к фронтенду `bine-ps4`.

- **Быстрый путь Zero-CP / D1 (`BB_GAME_VK_DIRECT=1`):** упреждающая подготовка дескрипторов и плоских аргументов (`PREDISPATCH` lookahead и compact во фронтенде `bine-ps4`), склейка проходов без закрытия render pass между предзаписанными вторичными командными буферами (`keep_open` через `Scheduler::CanAppendPreRecordedSecondaries`), обновление BDA-таблицы страниц Set 2 и GPU хэш-таблиц `T#`/`S#` в `V2Ready::PreparePass`, а также автоматический бесшовный откат на конвейер PM4 Stage A/B для неподдерживаемых пакетов.
- **Сжатие и валидация `V2Ready`:** корпус из **20 221** шейдера (*Bloodborne* + *inFAMOUS*) компилируется в **100 % валидный SPIR-V** (`0` ошибок `spirv-val`) при `subgroup_size=64` (AMD) и `subgroup_size=32` (NVIDIA); на 309 пиксельных шейдерах *Bloodborne* число инструкций сокращено на **`−68 %`** (`801k → 255k`).

### 1.4. 4-кэшевая GPL-прекомпиляция шейдеров (`BB_SHADER_PRECOMPILE_GPL=1`)
- **Архитектура из 4 дисковых кэшей:** `ShaderScanner` (`gpu/platforms/ps4/render/shader_scanner.cpp`) и `GplManager` (`gpu/render/pipeline_gpl.cpp`) ведут четыре специализированных файла кэша без предсобранного `shader_recipes.bin`:
  1. `gpl_spirv_cache.bin` — SPIR-V модули фонового сканера (`gpu/render/gpl_spirv_cache.cpp`);
  2. `gpl_spirv_runtime.bin` — специализированные в рантайме варианты SPIR-V;
  3. `gpl_states.bin` — зафиксированные кортежи состояний вершин/фрагментов/форматов GPL (`gpu/platforms/ps4/render/gpl_state_cache.cpp`);
  4. `gpl_pipelines.bin` — бинарные блобы драйверного кэша пайплайнов (`gpu/render/gpl_pipeline_cache.cpp`).
- **Двухуровневая линковка:** в кадре пайплайны собираются за микросекунды через `GplManager::LinkFast` (`0` статтеров в уровне), после чего фоновые потоки прозрачно заменяют горячие связки на полностью оптимизированные через `GplManager::LinkOptimized`.

### 1.5. Универсальный ПК-слой Vulkan (`VkLayer_bine_shader_mods` / `VK_LAYER_BINE_implicit`)
- **DRS поверх RADV `VK_EXT_descriptor_heap` (`DrsHeap` + `DrsSpirv::RewriteHeapTable`):** полноценное динамическое масштабирование разрешения в современных связках DXVK/VKD3D-Proton + RADV `VK_EXT_descriptor_heap` без скрытия расширения кучи — с FNV-1a хэшированием слов дескрипторов в двойную 64-слотовую **PRE/POST** BDA-таблицу `TableBuffer` (`layers/shader_mods/drs_heap.cpp`), алиасингом через синтетические `std140` UBO (`layers/shader_mods/drs_spirv.cpp`), отрицательным mip bias (`DrsHeap::MipBiasAddress`), патчингом проекционного джиттера в mapped-UBO (`DrsProjJitter::SubmitAndPatch`) и восстановлением состояния `DrsHeap::RestoreAppHeapState`.
- **Поддержка реальных ПК-игр:** сквозная работа проверена на конвейере DX11 → DXVK → RADV `VK_EXT_descriptor_heap` (*Metaphor: ReFantazio*, `layers/shader_mods/tests/test_upscaler_metaphor.cpp`) с `libbine_upscaler.so` + `libbine_upscaler_fsr3.so` (FSR 3.1.4), нативным 1:1 рендером многослойного интерфейса (`drs_ui_layers_native`) и `0` VUID под `VK_LAYER_KHRONOS_validation`. Подробнее: [PC_VULKAN_LAYER.ru.md](PC_VULKAN_LAYER.ru.md) и [UPSCALER_INTEGRATION_PATHS.ru.md](UPSCALER_INTEGRATION_PATHS.ru.md).

### 1.6. Mod SDK, инструменты и кросс-компиляция под Windows
- **Система модов и оверлей:** TOML-манифесты, подмена текстур (`gpu/textures/texture_replace.cpp`), DSL-инъекции в шейдеры V2 (`gpu/shader/v2/inject.cpp`), Lua-скрипты, подпись пакетов Ed25519 (`gpu/shim/bbport_mod_sig.cpp`) и живой отладчик кадра (`F8` / `Insert`).
- **Сборка под Windows:** чистая кросс-компиляция через `x86_64-w64-mingw32` (`0` Linux-специфичных зависимостей).

---

## 2. Текущие ограничения и приоритетные точки входа для контрибьюторов

| Область | Текущий статус / ограничение |
|---|---|
| **Шторм компиляций `PA_CL_UCP_0..5` в `stage_state_hash`** | `VertexStageHash` (`gpu/platforms/ps4/render/stage_state_hash.h`) сейчас включает уравнения пользовательских плоскостей отсечения (`PA_CL_UCP_0..5`) прямо в `stage_state_hash`. В *inFAMOUS: Second Son* покадровое обновление плоскостей порождает непрерывный поток новых вариантов VS SPIR-V. Вынос уравнений в динамический UBO или блок push-констант — главный резерв роста FPS в *inFAMOUS*. |
| **Динамические дескрипторы `plan_dynamic`** | Read-only динамические буферы и константы работают в Ready через `BB_V2_READY_DYNAMIC_BDA` (`default 1`), но записываемые и нелинейные динамические обращения (`plan_dynamic` в `gpu/render/shader_v2.cpp`) пока отклоняются `V2Ready`. |
| **`sampler:vgpr` в вершинных шейдерах** | Вершинные шейдеры, индексирующие дескриптор сэмплера `S#` из векторного регистра (`sampler:vgpr` в `gpu/platforms/ps4/shader/v2/plan/build.cpp`), не проходят в `V2Ready`; требуется понижение через `readfirstlane`-цикл по подгруппе или bindless-индексацию сэмплеров. |
| **Compute и `DrawIndexIndirect` в D1** | Прямая запись compute-диспатчей (~920/кадр на мосту *inFAMOUS*) и `DrawIndexIndirect` (`rec_indirect`) во вторичные буферы D1 ещё не реализована — они уходят в PM4 Stage B fallback. |
| **Выборочный `Wave32` на RDNA2 (Steam Deck)** | Генерирует 100 % валидный SPIR-V на 20 221 шейдере и используется для NVIDIA (`subgroup_size=32`), но на RDNA2 Steam Deck даёт `−1,36 %` к FPS; оставлен `default 0` на RDNA2. |
| **Оптический поток в Frame Generation** | Шейдер `gpu/upscale/shaders/ffx/of_v5.comp` занимает заметную долю бюджета FG на портативных устройствах и по умолчанию отключён (`BB_FG_OPTICAL_FLOW=0`) без потери качества; внешние плагины оптического потока подключаются через `BINE_FRAME_CHANNEL_OPTICAL_FLOW_HINT`. |

---

## 3. Поддерживаемое оборудование и платформы

- **Linux (настольные ПК и Steam Deck / SteamOS):** основная целевая платформа (Mesa `RADV` Vulkan 1.3+, `VK_EXT_graphics_pipeline_library`, `VK_EXT_descriptor_heap`, SDL3, упаковка AppImage).
- **GPU NVIDIA:** верифицировано под профилем лимитов NVIDIA Turing (`BB_EMULATE_NV_LIMITS=turing` в `gpu/vulkan/nv_emulation.cpp`: `subgroup_size=32`, `VK_KHR_fragment_shader_barycentric`, без расширений `VK_AMD_*`) с поддержкой моста DLSS Super Resolution и Frame Generation (`gpu/dlss_bridge/`).
- **Windows:** поддерживаемая цель сборки (`gpu/vulkan/platform.cpp`, десктопный лаунчер и упаковка).
