# Универсальный Vulkan-слой для ПК, конвейер кадра и единый C99 ABI плагинов (`include/bine/frame_plugin.h`)

> **English version:** [FRAME_PIPELINE_AND_PLUGIN_API.md](FRAME_PIPELINE_AND_PLUGIN_API.md)
> **Подробные инженерные руководства:** [PC_VULKAN_LAYER.ru.md](PC_VULKAN_LAYER.ru.md) · [UPSCALER_INTEGRATION_PATHS.ru.md](UPSCALER_INTEGRATION_PATHS.ru.md)

Этот документ описывает C99-контракт плагинов кадра в [`include/bine/frame_plugin.h`](../include/bine/frame_plugin.h), построение контракта кадра в универсальном ПК-слое `bine` (`VkLayer_bine_shader_mods` / `VK_LAYER_BINE_implicit`) по 4 сценариям входных данных и актуальный статус реализации на **декабрь 2026 года**.

---

## 1. Архитектура универсального Vulkan-слоя (`VkLayer_bine_shader_mods`)

`VkLayer_bine_shader_mods` (`layers/shader_mods/`, MIT) — независимый неявный/явный Vulkan-слой для обычных ПК-игр (Vulkan / DXVK / VKD3D-Proton), работающий без модификации исполняемых файлов игры и без консольных фронтендов. Если профиль игры (`$BINE_MODS_CONFIG_DIR`, `$XDG_CONFIG_HOME/bine/games` или `~/.config/bine/games`) не найден и переменные `BINE_*` не заданы (либо выставлено `DISABLE_BINE_MODS=1`), слой возвращает приложению прямые указатели функций нижележащего драйвера (`!ImplicitProfile::Active()`).

> **Внутреннее устройство слоя и настройка профилей:** двухслотовая изоляция явного и неявного режимов (`kLayerSlotExplicit` / `kLayerSlotImplicit`), архитектура DRS поверх RADV `VK_EXT_descriptor_heap` (BDA-таблицы **PRE/POST** `TableBuffer` в `DrsHeap` и `DrsSpirv::RewriteHeapTable`), практический разбор *Metaphor: ReFantazio* (DX11/DXVK) и шаблон `.conf`-профилей подробно описаны в **[PC_VULKAN_LAYER.ru.md](PC_VULKAN_LAYER.ru.md)**.

```mermaid
flowchart LR
    GAME["ПК-игра\n(Vulkan / DXVK / VKD3D-Proton)"] --> LAYER["VkLayer_bine_shader_mods\n(Implicit / Explicit Layer)"]

    subgraph LAYER_CORE["Инспекция и переписывание в слое"]
        direction TB
        CAT["Каталог шейдеров и роли\n(shader_roles, shader_catalog)"]
        DESC["Трекер дескрипторов и куч\n(DrsHeap VK_EXT_descriptor_heap,\ndescriptor_buffer, update_template,\nbindless, GPL, maintenance5)"]
        DRS["DRS Viewport, BDA кучи и SPIR-V рерайтер\n(drs_viewport, drs_heap, drs_spirv,\ndrs_proj_jitter, drs_frame_verdict)"]
    end

    LAYER --> LAYER_CORE
    LAYER_CORE -->|"Сборка контракта кадра\nи выбор сценария (1..4)"| HOST["Хост плагинов кадра\n(frame_contract, frame_plugin_host)"]

    subgraph PLUGINS["C99-плагины кадра (include/bine/frame_plugin.h)"]
        UP["Плагин апскейлера\n(libbine_upscaler.so +\nlibbine_upscaler_fsr3.so / upscaler_backend_abi.h)"]
        RT["Плагин RT-денойзера\n(libbine_rt_denoiser.so)"]
        FG["Плагин генерации кадров\n(BINE_FRAME_ROLE_FRAME_GEN)"]
    end

    HOST -->|"dispatch_upscaler"| UP
    HOST -->|"dispatch_denoiser"| RT
    HOST -->|"dispatch_frame_gen"| FG

    UP & RT & FG -->|"EXECUTED / FALLBACK_NATIVE"| DRV["Vulkan ICD / Драйвер GPU"]
```

### Возможности слоя
- **Поддержка API и моделей дескрипторов:** нативный Vulkan, D3D8–11 через DXVK (включая отрицательную высоту viewport `(0, H, W, -H)`), D3D12 через VKD3D-Proton (`vkUpdateDescriptorSetWithTemplate*`, `VK_EXT_descriptor_buffer` через `DescriptorBufferTracker`, бинарный поиск по `VK_EXT_descriptor_indexing`, `VK_EXT_mutable_descriptor_type`), а также **RADV `VK_EXT_descriptor_heap`** (FNV-1a хэширование слов дескрипторов в двойную 64-слотовую **PRE/POST** BDA-таблицу `DrsHeap::TableBuffer` в связке с `DrsSpirv::RewriteHeapTable` и `DrsHeap::RestoreAppHeapState`).
- **Современные конвейеры:** поддержка `VK_EXT_graphics_pipeline_library` (вложенные и смешанные stage/library пайплайны), `VK_KHR_maintenance5` (встроенные `VkShaderModuleCreateInfo`) и скрытие `VK_EXT_shader_module_identifier` (`layers/shader_mods/hidden_extensions.cpp`), гарантирующее доступность SPIR-V для анализа и DRS-патчинга.
- **Классификация ролей:** структурное определение проходов `upscaler`, `compute_upscaler`, `taa`, `denoiser` и `ui_2d` по SPIR-V и графу кадра (`layers/shader_mods/shader_roles.cpp`, `bine-shader-catalog`).

---

## 2. Матрица 4 входных сценариев данных (`BineFrameInputTier`)

Игры отдают Vulkan-слою разный объём темпоральных и геометрических данных. `VkLayer_bine_shader_mods` классифицирует каждый кадр по одному из 4 сценариев (`BineFrameInputTier` в `include/bine/frame_plugin.h`).

> **Детальный разбор всех 4 путей интеграции:** архитектурные схемы и кейсы интеграции апскейлеров как в ядре `bine` (*Bloodborne*, *inFAMOUS: Second Son*), так и в ПК-слое (*Metaphor: ReFantazio*) приведены в **[UPSCALER_INTEGRATION_PATHS.ru.md](UPSCALER_INTEGRATION_PATHS.ru.md)**.

| Сценарий | Enum (`BineFrameInputTier`) | Что перехватывается у игры | Что делает слой и что синтезирует | Fail-safe вето / откат |
|---|---|---|---|---|
| **1. Штатный апскейлер** | `BINE_INPUT_TIER_NATIVE_UPSCALER` | Colour + Depth + Motion Vectors + Jitter + Reactive Mask (штатный проход FSR/DLSS/XeSS) | Перехватывает штатный проход апскейлера, извлекает точные хэндлы из дескрипторов/вложений (`EXACT`) и вызывает плагин в режиме `BINE_FRAME_PLUGIN_MODE=replace`. | При несовпадении форматов/размеров возвращает `BINE_FRAME_EVAL_FALLBACK_NATIVE`, и выполняется родной проход игры. |
| **2. Только TAA** | `BINE_INPUT_TIER_TAA_REPLACE` | Colour + Depth + Motion Vectors + Jitter (штатный TAA без апскейлера) | Перехватывает проход TAA, передаёт точные каналы Colour/Depth/MV/Jitter и подменяет TAA апскейлером или плагином сглаживания (опционально вместе с `scale_mode=drs_viewport`). | Откат к родному TAA при отсутствии обязательных каналов или при `IN_RENDER_PASS`, запрещающем compute-диспатч. |
| **3. Частичные данные** | `BINE_INPUT_TIER_PARTIAL_SYNTH` | Colour + Depth + UBO камеры, но нет Motion Vectors и/или Jitter | Синтезирует пиксельные камерные MV (`camera_mv.comp`), опциональные объектные MV (`DrsSpirv::RewritePreRastObjectMv`), реактивную маску (`reactive_mask.comp`) и субпиксельный Halton(2,3) вьюпортный/проекционный jitter (`DrsProjJitter::SubmitAndPatch`). | Если матрицы камеры не найдены и `MV_IS_3D` не удаётся разрешить — переход на пространственный путь или `FALLBACK_NATIVE`. |
| **4. Чистый рендер (DRS)** | `BINE_INPUT_TIER_SYNTHESIZED_DRS` | Чистый 3D-рендер без апскейлера, TAA, MV и jitter | **`BINE_SCALE_MODE=drs_viewport`:** сохраняет полноразмерные `VkImage`, сжимает pre-UI `renderArea` / `VkViewport` / `VkRect2D` scissor до `(render_w, render_h)`, переписывает UV и `OpImageQuerySize*` (включая **PRE/POST** BDA-таблицы RADV `VK_EXT_descriptor_heap` через `DrsSpirv::RewriteHeapTable` и отрицательный mip bias `DrsHeap::MipBiasAddress`), запускает `libbine_upscaler.so` (`libbine_upscaler_fsr3.so` или `spatial_upscale.comp`) строго до `ui_2d` и рисует UI 1:1.<br>**`BINE_SCALE_MODE=swapchain_upscale`:** виртуальный swapchain `render_w × render_h` с апскейлом в `vkQueuePresentKHR`. | **Fail-safe вето (`BINE_DRS_UNRESOLVED_VETO=1`):** `DrsViewport::Verdict` отслеживает `MrtBoundary`, `IneligibleChainBreak`, `BlindConsumer`, `BoundaryFailed`, `MixedResolution` и `HeapUnsupported`. При неразрешимом условии DRS на устройстве отключается, ограничивая эффект максимум одним переходным кадром. |

---

## 3. Единое C99 Plugin ABI (`include/bine/frame_plugin.h`)

[`include/bine/frame_plugin.h`](../include/bine/frame_plugin.h) — автономный заголовок на чистом C99 под лицензией **`0BSD`** (`<stdint.h>`, `<stddef.h>`, опционально `<vulkan/vulkan.h>` или минимальные forward-declarations), не зависящий от C++ и внутренних заголовков `bine`. Каждая структура начинается с `struct_size` и `abi_version` (`BINE_FRAME_PLUGIN_ABI_VERSION = 1`), а все enum/bitmask хранятся в полях `uint32_t`.

### Роли и точка входа
- **Точка входа:** `const BineFramePluginVtable *BineFramePluginGetVtable(void);` (`BINE_FRAME_PLUGIN_ENTRY_POINT`)
- **Маска ролей (`BineFrameRoleBits`):**
  - `BINE_FRAME_ROLE_UPSCALER` (`1u << 0`)
  - `BINE_FRAME_ROLE_FRAME_GEN` (`1u << 1`)
  - `BINE_FRAME_ROLE_RT_DENOISER` (`1u << 2`, алиас `BINE_FRAME_ROLE_DENOISER`)
  - `BINE_FRAME_ROLE_TAA` (`1u << 3`)

### Жизненный цикл плагина (`BineFramePluginVtable`)

| Функция | Назначение |
|---|---|
| `init` | `int32_t (*init)(const BineFrameHostInfo *host, void **out_user_ctx)` — получает `VkInstance`, `VkPhysicalDevice`, `VkDevice`, `VkQueue`, указатели `get_instance_proc_addr` / `get_device_proc_addr` (разрешённые ниже слоя), логгер и настройки `upscaler_backend` / `upscaler_assets_dir`. |
| `query_caps` | `int32_t (*query_caps)(BineFramePluginCaps *out_caps)` — сообщает поддерживаемые роли (`roles`), маску поддерживаемых сценариев (`supported_tiers_mask`) и допуск `ESTIMATED`-каналов (`accept_estimated`). |
| `dispatch_upscaler` | `BineFrameEvalStatus (*dispatch_upscaler)(void *user_ctx, const BineUpscalerDispatchDesc *desc)` — запись команд апскейлинга. |
| `dispatch_denoiser` | `BineFrameEvalStatus (*dispatch_denoiser)(void *user_ctx, const BineRtDenoiserDispatchDesc *desc)` — запись команд RT-денойзинга. |
| `dispatch_frame_gen` | `BineFrameEvalStatus (*dispatch_frame_gen)(void *user_ctx, const BineFrameGenDispatchDesc *desc)` — запись команд генерации кадров. |
| `shutdown` | `void (*shutdown)(void *user_ctx)` — освобождение ресурсов до разрушения `VkDevice`. |
| `query_required_vk_extensions` *(опциональный v1)* | `int32_t (*query_required_vk_extensions)(BineFramePluginVkExtensions *out_extensions)` — опциональный append-only хук v1, вызываемый до `vkCreateInstance` (`instance_extensions`) и до `vkCreateDevice` (`device_extensions`). |

#### Опциональный запрос расширений Vulkan (`BineFramePluginVkExtensions`)
- **Двухпроходный протокол:** Хост заполняет `struct_size = sizeof(BineFramePluginVkExtensions)` и `abi_version = BINE_FRAME_PLUGIN_ABI_VERSION`, передаёт ёмкости массивов в `instance_extension_count` / `device_extension_count` (`0` и `NULL` при первом вызове для получения требуемого числа расширений), а при втором вызове передаёт выделенные буферы `const char **`.
- **Этапы `vkCreateInstance` и `vkCreateDevice`:** Плагин может запрашивать как расширения экземпляра (`instance_extensions` до `vkCreateInstance`), так и расширения устройства (`device_extensions` до `vkCreateDevice`).
- **Обратная совместимость:** Старые v1-плагины без поля `query_required_vk_extensions` сохраняют совместимость через `BINE_FRAME_PLUGIN_VTABLE_MIN_V1_SIZE` (`72` байта). Хост обязан проверять `vtable->struct_size >= offsetof(BineFramePluginVtable, query_required_vk_extensions) + sizeof(vtable->query_required_vk_extensions)` (`80` байт) и `vtable->query_required_vk_extensions != NULL` перед вызовом.

### Структуры входных и выходных ресурсов по ролям

| Роль | Структуры | Основные поля |
|---|---|---|
| **Upscaler** | `BineUpscalerInputs`<br>`BineUpscalerDispatchDesc` | `colour`, `depth`, `motion_vectors`, `reactive_mask`, `exposure` (`BineFrameImage`), `jitter_x`/`y`, `prev_jitter_x`/`y`, `mv_scale_x`/`y`, `render_width`/`height`, `display_width`/`height`, `sharpness`, `reset`, `flags`, `output_colour`, `output_region_{x,y,width,height}`. |
| **RT Denoiser** | `BineRtDenoiserInputs`<br>`BineRtDenoiserDispatchDesc` | `noisy_signal`, `guide_albedo`, `guide_specular_albedo`, `guide_normal_roughness`, `depth`, `motion_vectors`, `hit_distance`, `signal_kind` (`BineRtSignalKind`: `DIFFUSE`, `SPECULAR`, `SHADOW`, `AO`, `GI`), `width`/`height`, `jitter_x`/`y`, `reset`, `flags`, `denoised_out`. |
| **Frame Generation** | `BineFrameGenInputs`<br>`BineFrameGenDispatchDesc` | `curr_colour`, `prev_colour`, `depth`, `motion_vectors`, `hudless_colour`, `ui_overlay`, `optical_flow_hint`, `width`/`height`, `optical_flow_enabled`, `frame_index`, `dt_seconds`, `reset`, `flags`, `output_colour`, `interpolated_t`. |

*(Примечание: хост `layers/shader_mods/frame_plugin_host.cpp`, `libbine_upscaler.so`, `libbine_upscaler_fsr3.so` и `libbine_rt_denoiser.so` работают через единый `0BSD` ABI `include/bine/frame_plugin.h` (`BineFramePluginGetVtable`) и `include/bine/upscaler_backend_abi.h` (`bine_upscaler_backend_get_v1`); для старых плагинов `bine_frame_plugin_get_v1` из `include/bine/frame_pipeline_sdk.h` сохранён deprecated compatibility fallback.)*

---

## 4. Текущий статус (декабрь 2026)

| Подсистема / задача | Статус | Подробности |
|---|---|---|
| **Валидация и регрессионные тесты слоя** | **Реализовано; тесты проходят** | `0` VUID под `VK_LAYER_KHRONOS_validation`; проходят `test_drs_viewport`, `test_drs_heap`, `test_drs_proj_jitter`, `test_upscaler_fsr3`, `test_upscaler_metaphor`, `test_rt_denoiser`, `test_frame_pipeline_sdk`, `test_classify`, `test_layer_catalog`, `test_descriptor_advanced`. |
| **DRS поверх RADV `VK_EXT_descriptor_heap`** | **Реализовано; тесты проходят** | Двойная 64-слотовая **PRE/POST** BDA-таблица `TableBuffer` (`DrsHeap::TableAddress`), FNV-1a поиск по синтетическим UBO в SPIR-V (`DrsSpirv::RewriteHeapTable`), отрицательный LOD bias (`DrsHeap::MipBiasAddress` / `DrsSpirv::RewriteFragMipBias`), проекционный джиттер (`DrsProjJitter::SubmitAndPatch`) и `DrsHeap::RestoreAppHeapState`. |
| **Современные расширения Vulkan и защитное вето** | **Реализовано; тесты проходят** | `VK_EXT_graphics_pipeline_library` (GPL), `VK_KHR_maintenance5` (inline-модули шейдеров), `VK_EXT_mutable_descriptor_type`, `VK_EXT_descriptor_buffer`, `VK_KHR_descriptor_update_template`, скрытие `VK_EXT_shader_module_identifier` и вето `DrsViewport::Verdict`. |
| **Единое `0BSD` C99 ABI (`frame_plugin.h` и `upscaler_backend_abi.h`)** | **Реализовано** | Проходит `gcc -std=c99 -Wall -Wextra -Werror -fsyntax-only` как с `<vulkan/vulkan.h>`, так и без него; поставляется портативный бэкенд FSR 3.1.4 (`libbine_upscaler_fsr3.so`) и мост для внешних FSR 4 / XeSS / кастомных `.so`. |
| **DRS + апскейл на реальных DXVK-играх** | **Работает (*Metaphor: ReFantazio* верифицирован; расширение охвата игр)** | Сквозной конвейер DX11 → DXVK → RADV `VK_EXT_descriptor_heap` DRS + FSR 3.1.4 с нативным 1:1 рендером многослойного UI (`drs_ui_layers_native`) подтверждён; продолжается стабилизация на других DXVK/VKD3D-движках. |
| **Плагины RT-денойзера и Frame Generation** | **В разработке** | Темпоральный + 3-проходный à-trous денойзер `libbine_rt_denoiser.so` проходит E2E-тесты, идёт профилирование современных RT-игр; контракт `BineFrameGenInputs` (`optical_flow_hint`) стабилизирован в `include/bine/frame_plugin.h`. |
