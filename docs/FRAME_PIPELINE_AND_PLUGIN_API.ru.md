# Универсальный Vulkan-слой для ПК, конвейер кадра и единый C99 ABI плагинов (`include/bine/frame_plugin.h`)

> **English version:** [FRAME_PIPELINE_AND_PLUGIN_API.md](FRAME_PIPELINE_AND_PLUGIN_API.md)

Этот документ описывает архитектуру универсального Vulkan-слоя `bine` (`VkLayer_bine_shader_mods`) для обычных ПК-игр (Vulkan / DXVK / VKD3D-Proton), матрицу 4 сценариев входных данных для апскейлинга и денойзинга, единый `0BSD` C99 ABI в [`include/bine/frame_plugin.h`](../include/bine/frame_plugin.h) и честный статус реализации на ноябрь 2026 года.

---

## 1. Архитектура универсального Vulkan-слоя (`VkLayer_bine_shader_mods`)

`VkLayer_bine_shader_mods` — независимый неявный/явный Vulkan-слой (`layers/shader_mods/`), работающий с обычными ПК-играми без модификации исполняемых файлов игры и без PS4-фронтенда. Если профиль игры (`$XDG_CONFIG_HOME/bine/games/steam_*.conf` или `exe_*.conf`) не найден и переменные `BINE_*` не заданы (либо выставлено `DISABLE_BINE_MODS=1`), горячие команды Vulkan уходят напрямую в следующий слой или драйвер (passthrough).

```mermaid
flowchart LR
    GAME["ПК-игра\n(Vulkan / DXVK / VKD3D-Proton)"] --> LAYER["VkLayer_bine_shader_mods\n(Implicit / Explicit Layer)"]

    subgraph LAYER_CORE["Инспекция и переписывание в слое"]
        direction TB
        CAT["Каталог шейдеров и роли\n(shader_roles, shader_catalog)"]
        DESC["Трекер дескрипторов и образов\n(descriptor_buffer, update_template,\nbindless, GPL, maintenance5)"]
        DRS["DRS Viewport и переписывание SPIR-V\n(drs_viewport, drs_spirv,\ndrs_frame_verdict)"]
    end

    LAYER --> LAYER_CORE
    LAYER_CORE -->|"Сборка контракта кадра\nи выбор сценария (1..4)"| HOST["Хост плагинов кадра\n(frame_contract, frame_plugin_host)"]

    subgraph PLUGINS["C99-плагины кадра (include/bine/frame_plugin.h)"]
        UP["Плагин апскейлера\n(libbine_upscaler.so\n+ upscaler_backend_abi.h)"]
        RT["Плагин RT-денойзера\n(libbine_rt_denoiser.so)"]
        FG["Плагин генерации кадров\n(BINE_FRAME_ROLE_FRAME_GEN)"]
    end

    HOST -->|"dispatch_upscaler"| UP
    HOST -->|"dispatch_denoiser"| RT
    HOST -->|"dispatch_frame_gen"| FG

    UP & RT & FG -->|"EXECUTED / FALLBACK_NATIVE"| DRV["Vulkan ICD / Драйвер GPU"]
```

### Ключевые возможности слоя
- **Поддержка API:** нативный Vulkan, D3D8–11 через DXVK (включая отрицательную высоту viewport `(0, H, W, -H)`), а также D3D12 через VKD3D-Proton (`vkUpdateDescriptorSetWithTemplate*`, `VK_EXT_descriptor_buffer`, `VK_EXT_descriptor_indexing` с бинарным поиском диапазонов, `VK_EXT_mutable_descriptor_type`).
- **Современные конвейеры:** поддержка `VK_EXT_graphics_pipeline_library` (вложенные и смешанные stage/library pipeline) и `VK_KHR_maintenance5` (встроенные `VkShaderModuleCreateInfo`).
- **Классификация ролей:** определение проходов `upscaler`, `compute_upscaler`, `taa`, `denoiser` и `ui_2d` по анализу SPIR-V и `shader_catalog` / `bine-shader-catalog`.

---

## 2. Матрица 4 входных сценариев данных (`BineFrameInputTier`)

Игры отдают Vulkan-слою разный объём темпоральных и геометрических данных. `VkLayer_bine_shader_mods` классифицирует каждый кадр по одному из 4 сценариев (`BineFrameInputTier` в `include/bine/frame_plugin.h`):

| Сценарий | Enum (`BineFrameInputTier`) | Что перехватывается у игры | Что делает слой и что синтезирует | Fail-safe вето / откат |
|---|---|---|---|---|
| **1. Штатный апскейлер** | `BINE_INPUT_TIER_NATIVE_UPSCALER` | Colour + Depth + Motion Vectors + Jitter + Reactive Mask (штатный проход FSR/DLSS/XeSS) | Перехватывает штатный проход апскейлера, извлекает точные хэндлы из дескрипторов/вложений (`EXACT`) и вызывает плагин в режиме `BINE_FRAME_PLUGIN_MODE=replace`. | При несовпадении форматов/размеров возвращает `BINE_FRAME_EVAL_FALLBACK_NATIVE`, и выполняется родной проход игры. |
| **2. Только TAA** | `BINE_INPUT_TIER_TAA_REPLACE` | Colour + Depth + Motion Vectors + Jitter (штатный TAA без апскейлера) | Перехватывает проход TAA, передаёт точные каналы Colour/Depth/MV/Jitter и подменяет TAA внешним или встроенным апскейлером. | Откат к родному TAA при отсутствии обязательных каналов или при `IN_RENDER_PASS`, запрещающем compute-диспатч. |
| **3. Частичные данные** | `BINE_INPUT_TIER_PARTIAL_SYNTH` | Colour + Depth, но нет Motion Vectors или Jitter | Синтезирует пиксельные векторы движения (`camera_mv.comp`) из глубины и `inv_view_proj`/`prev_view_proj` (из `BINE_CAMERA_UBO` или эвристики UBO) и при необходимости задаёт субпиксельный Halton(2,3) jitter (`BINE_UPSCALER_JITTER_MODE=viewport`, качество `ESTIMATED`). | Если матрицы камеры не найдены или `MV_IS_3D` не удаётся разрешить — возвращается `FALLBACK_NATIVE`. |
| **4. Ничего нет (чистый рендер)** | `BINE_INPUT_TIER_SYNTHESIZED_DRS` | Чистый 3D-рендер без апскейлера, TAA, MV и jitter | **`BINE_SCALE_MODE=drs_viewport`:** сохраняет полноразмерные `VkImage`, сжимает `renderArea`, `VkViewport` и `VkRect2D` scissor до `(render_w, render_h)`, переписывает UV и `OpImageQuerySize*` в pre-UI SPIR-V (`drs_spirv`), вставляет апскейлер строго до `ui_2d` и возвращает 1:1 разрешение для UI.<br>**`BINE_SCALE_MODE=swapchain_upscale`:** виртуальный swapchain `render_w × render_h` с апскейлом в `vkQueuePresentKHR`. | **Fail-safe вето (`BINE_DRS_UNRESOLVED_VETO=1`):** `DrsViewport::Verdict` отслеживает `MrtBoundary`, `IneligibleChainBreak`, `BlindConsumer` и `BoundaryFailed`. При неразрешимом условии DRS на устройстве отключается, чтобы сломаться мог максимум один кадр вместо постоянной порчи 3D-сцены. |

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

*(Примечание: хост `layers/shader_mods/frame_plugin_host.cpp`, `libbine_upscaler.so` и `libbine_rt_denoiser.so` работают через единый `0BSD` ABI `include/bine/frame_plugin.h` (`BineFramePluginGetVtable`) и `include/bine/upscaler_backend_abi.h`; для старых плагинов `bine_frame_plugin_get_v1` из `frame_pipeline_sdk.h` сохранён deprecated compatibility fallback.)*

---

## 4. Честная таблица текущего статуса (ноябрь 2026)

| Подсистема / задача | Статус | Подробности |
|---|---|---|
| **Валидация и регрессионные тесты слоя** | **Реализовано и зелёное** | `0` VUID под `VK_LAYER_KHRONOS_validation`; проходят `test_drs_viewport` (12 режимов, включая `verdict`, `jitter`, `swapchain`), `test_rt_denoiser`, `test_frame_pipeline_sdk`, `test_classify`, `test_layer_catalog`, `test_descriptor_advanced`, `test_upscaler_metaphor`. |
| **Современные расширения Vulkan в слое** | **Реализовано и зелёное** | `VK_EXT_graphics_pipeline_library` (GPL), `VK_KHR_maintenance5` (inline-модули шейдеров), `VK_EXT_mutable_descriptor_type`, `VK_EXT_descriptor_buffer`, `VK_KHR_descriptor_update_template` и fail-safe вето `drs_frame_verdict`. |
| **Единое `0BSD` C99 ABI (`frame_plugin.h`)** | **Реализовано** | Проходит автономную проверку `gcc -std=c99 -Wall -Wextra -Werror -fsyntax-only` как с `<vulkan/vulkan.h>`, так и без него. |
| **DRS + апскейл на реальных DXVK-играх** | **Живая доводка до релиза** | Стабилизация на реальных DXVK-проектах (включая *Metaphor: ReFantazio*): доработка полных цепочек MRT / `R11G11B10` и «слепых» потребителей дескрипторов без срабатывания защитного вето `drs_frame_verdict`. |
| **Живая подмена RT-денойзера на современных RT-играх** | **Живая доводка до релиза** | Профилирование ролей и живая подмена проходов денойзинга на современных RT-играх (вроде *Pragmata*, *Crimson Desert*, *Requiem*) через `libbine_rt_denoiser.so` и `shader_catalog`. |
| **Плагин Frame Generation через общее ABI** | **В разработке** | Контракт `BineFrameGenInputs` / `BineFrameGenDispatchDesc` зафиксирован в `include/bine/frame_plugin.h`; реализация отдельного FG-плагина для слоя находится в работе. |
