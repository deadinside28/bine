# Универсальный Vulkan-слой для ПК-игр (`VkLayer_bine_shader_mods`)

> **English version:** [PC_VULKAN_LAYER.md](PC_VULKAN_LAYER.md)
> **Связанные документы:** [UPSCALER_INTEGRATION_PATHS.ru.md](UPSCALER_INTEGRATION_PATHS.ru.md) · [FRAME_PIPELINE_AND_PLUGIN_API.ru.md](FRAME_PIPELINE_AND_PLUGIN_API.ru.md)

`VkLayer_bine_shader_mods` (`layers/shader_mods/`, лицензия MIT) — автономный Vulkan-слой перехвата, динамического масштабирования разрешения (DRS), шейдерных модов и C99-плагинов кадра из состава `bine` для обычных ПК-игр. Слой работает напрямую поверх нативного Vulkan, а также прослоек трансляции DXVK (D3D8–D3D11) и VKD3D-Proton (D3D12), полностью независим от консольных фронтендов и не требует модификации исполняемых файлов игры.

---

## 1. Архитектура перехвата (`layers/shader_mods/bine_shader_mods.cpp`)

Слой встраивается в стандартную цепочку загрузчика Khronos Vulkan между приложением (или прослойкой трансляции D3D→Vulkan) и драйвером GPU (ICD). На лету анализируя SPIR-V модули, состояние графических и вычислительных конвейеров, render pass / dynamic rendering и привязки дескрипторов, слой классифицирует проходы кадра и внедряет C99-плагины (`libbine_upscaler.so`, `libbine_rt_denoiser.so`) либо подменяет SPIR-V.

```mermaid
flowchart TB
    APP["ПК-игра / Прослойка трансляции\n(Нативный Vulkan, DXVK D3D8-11, VKD3D-Proton D3D12)"]
    LOADER["Загрузчик Vulkan\n(Явный слот 0 vs Неявный слот 1)"]

    subgraph LAYER["VkLayer_bine_shader_mods (layers/shader_mods/)"]
        direction TB
        PROF["ImplicitProfile и двухслотовая диспетчеризация\n(kLayerSlotExplicit / kLayerSlotImplicit,\nResolveGipa<Slot>, ResolveGdpa<Slot>)"]
        EXT["Фильтр расширений (hidden_extensions.cpp)\nСкрывает VK_EXT_shader_module_identifier"]
        TRACK["Трекеры пайплайнов и дескрипторов\n(DescriptorBufferTracker, UpdateTemplates,\nBindless-диапазоны, GPL, maintenance5, DrsHeap)"]
        ROLES["Классификатор SPIR-V и проходов\n(spirv_info.cpp, shader_roles.cpp, shader_frames.cpp)"]
        DRS["DRS Viewport и рерайтер SPIR-V\n(drs_viewport.cpp, drs_heap.cpp, drs_spirv.cpp,\ndrs_proj_jitter.cpp, drs_frame_verdict.cpp)"]
        HOST["Хост FramePipeline\n(frame_contract.cpp, frame_intercept.cpp,\nframe_plugin_host.cpp)"]
    end

    PLUG["C99-плагины кадра (include/bine/frame_plugin.h)\nlibbine_upscaler.so -> libbine_upscaler_fsr3.so / FSR 4 / Custom\nlibbine_rt_denoiser.so"]
    ICD["Нижележащий слой / Драйвер Vulkan ICD (RADV, NVIDIA, ANV)"]

    APP --> LOADER --> PROF
    PROF -->|"!ImplicitProfile::Active()\nПрямой указатель драйвера"| ICD
    PROF -->|"Active()"| EXT --> TRACK --> ROLES
    ROLES --> DRS --> HOST
    HOST -->|"BineFramePluginGetVtable"| PLUG
    HOST --> ICD
    PLUG -->|"Разрешённые ниже слоя GIPA/GDPA"| ICD
```

### 1.1. Явный манифест и неявный режим без параметров запуска (Zero-Launch-Options)

Одна и та же библиотека (`libVkLayer_bine_shader_mods.so`) публикуется через два отдельных JSON-манифеста, генерируемых скриптом `layers/shader_mods/build.sh`:

| Свойство | Явный манифест (Explicit) | Неявный манифест (Implicit Zero-Launch-Options) |
|---|---|---|
| **Шаблон** | `layers/shader_mods/VkLayer_bine_shader_mods.json.in` | `layers/shader_mods/VkLayer_bine_implicit.json.in` |
| **Имя слоя** | `VK_LAYER_BINE_shader_mods` | `VK_LAYER_BINE_implicit` |
| **Активация** | `VK_INSTANCE_LAYERS=VK_LAYER_BINE_shader_mods` или `BINE_SHADER_MODS_LAYER=1` | Загружается автоматически загрузчиком Vulkan; включается точечно через `ImplicitProfile` (`layers/shader_mods/implicit_profile.cpp`) |
| **Отключение** | `BINE_SHADER_MODS_LAYER_DISABLE=1` | `DISABLE_BINE_MODS=1` (или `BINE_SHADER_MODS_LAYER_DISABLE=1`) |
| **Точки входа** | `vkGetInstanceProcAddr` / `vkGetDeviceProcAddr` | `bine_implicit_GetInstanceProcAddr` / `bine_implicit_GetDeviceProcAddr` |
| **Установка** | Каталог сборки (`out/layers/`) | `${XDG_DATA_HOME:-~/.local/share}/vulkan/implicit_layer.d/` через `layers/shader_mods/tools/bine-mod-ctl` `install-layer` |

Утилита `layers/shader_mods/tools/bine-mod-ctl` (`install-layer`) устанавливает в `~/.local/share/vulkan/implicit_layer.d/` **только** неявные 64- и 32-битные манифесты (из шаблона `layers/shader_mods/VkLayer_bine_implicit.json.in`) с абсолютными путями `library_path`, никогда не смешивая их в одном каталоге с явными манифестами.

### 1.2. Двухслотовая изоляция диспетчеризации и нулевые накладные расходы в Passthrough

Если неявный слой установлен глобально в системе, а пользователь одновременно запускает игру с `BINE_SHADER_MODS_LAYER=1` или `VK_INSTANCE_LAYERS=VK_LAYER_BINE_shader_mods`, загрузчик Vulkan вставляет один и тот же `.so` в цепочку дважды. При общей таблице указателей `next_gipa` / `next_gdpa` вторая вставка затёрла бы указатель на нижележащий драйвер и вызвала бесконечную рекурсию.

В `layers/shader_mods/bine_shader_mods.cpp` эта проблема решена статической двухслотовой изоляцией:

1. **Таблицы диспетчеризации по слотам (`kLayerSlotExplicit = 0`, `kLayerSlotImplicit = 1`):** шаблоны `GetInstanceProcAddrImpl<Slot>` и `GetDeviceProcAddrImpl<Slot>` разводят явные точки входа в слот `0`, а `bine_implicit_*` — в слот `1`. Указатели следующего звена хранятся раздельно по ключу `(handle, Slot)` и разрешаются через `ResolveGipa<Slot>(instance, name)` и `ResolveGdpa<Slot>(device, name)`.
2. **Защита от двойной вставки:** если при `vkCreateInstance` или `vkCreateDevice` обнаруживается одновременная активация обоих слотов в одном процессе, вызывается `ImplicitProfile::DisableDuplicateInsertion()`, переводящий дублирующий слот в чистый passthrough.
3. **Нулевой оверхед без профиля (`!ImplicitProfile::Active()`):** `ImplicitProfile::Initialize()` один раз за процесс проверяет `DISABLE_BINE_MODS=1`, переменные `BINE_*` и наличие `.conf`-профиля игры. Если `ImplicitProfile::Active() == false`, `GetDeviceProcAddrImpl<Slot>` возвращает приложению прямые указатели функций драйвера для всех горячих вызовов (`vkCmdDraw*`, `vkCmdDispatch*`, `vkCmdBind*`, `vkUpdateDescriptorSets`, `vkQueueSubmit*`). Посторонние Vulkan-приложения не платят ни одного лишнего такта на draw или dispatch.

### 1.3. Поддержка нативного Vulkan, DXVK и VKD3D-Proton

Слой приводит все современные способы подачи команд и дескрипторов в единую внутреннюю модель кадра:

- **Нативный Vulkan и DXVK (D3D8–D3D11):**
  - Отслеживаются как классические `VkRenderPass` (`vkCreateRenderPass`, `vkCreateRenderPass2`, `vkCmdBeginRenderPass*`), так и `VK_KHR_dynamic_rendering` (`vkCmdBeginRendering*`).
  - Корректно обрабатывается отрицательная высота вьюпорта DXVK `(0, H, W, -H)` из `VK_KHR_maintenance1`: сжатие DRS сохраняет знак высоты и передаёт флаг `y_flipped` в синтез векторов движения, проекционный джиттер и реактивные маски.
- **Расширения дескрипторов и пайплайнов VKD3D-Proton (D3D12):**
  - **Шаблоны обновления дескрипторов:** перехват `vkCreateDescriptorUpdateTemplate` / `vkCreateDescriptorUpdateTemplateKHR`, `vkUpdateDescriptorSetWithTemplate` / `vkUpdateDescriptorSetWithTemplateKHR` и `vkCmdPushDescriptorSetWithTemplate*` с разбором памяти по `pData + entry.offset + k * entry.stride`.
  - **`VK_EXT_descriptor_buffer` (`DescriptorBufferTracker`):** реализован в `layers/shader_mods/descriptor_buffer_tracker.h` и `layers/shader_mods/descriptor_buffer_tracker.cpp`. Перехватывает `vkGetDescriptorEXT` (хэшируя opaque-байты дескриптора драйвера через XXH3-64 и связывая их с `VkImageView` / `VkDescriptorAddressInfoEXT`), `vkGetBufferDeviceAddress*`, `vkMapMemory`, `vkCmdBindDescriptorBuffersEXT` и `vkCmdSetDescriptorBufferOffsetsEXT`, восстанавливая ресурсы по смещению `base + set_offset + binding_offset`.
  - **`VK_EXT_descriptor_indexing` и `VK_EXT_mutable_descriptor_type`:** хранит крупные bindless-массивы в отсортированных интервалах (`layers/shader_mods/descriptor_bindings.h`) с бинарным поиском (`UpsertDescriptorBinding` / `RemoveDescriptorBindingRange`) и отслеживает смену активного типа в mutable-дескрипторах.
  - **`VK_EXT_graphics_pipeline_library` (GPL) и `VK_KHR_maintenance5`:** объединяет метаданные стадий между 4 подбиблиотеками GPL (включая вложенную линковку библиотек) и извлекает встроенные `VkShaderModuleCreateInfo` прямо из цепочки `VkPipelineShaderStageCreateInfo::pNext`.
  - **Скрытие `VK_EXT_shader_module_identifier` (`layers/shader_mods/hidden_extensions.cpp`):** при наличии `VK_EXT_shader_module_identifier` DXVK и VKD3D-Proton перестают передавать SPIR-V при прогретом кэше, подставляя 32-байтный хэш драйвера. `Hidden::Is` вырезает это расширение из `vkEnumerateDeviceExtensionProperties`, а `Hidden::ClearFeatures` обнуляет `shaderModuleIdentifier` в `VkPhysicalDeviceShaderModuleIdentifierFeaturesEXT`, гарантируя постоянную доступность SPIR-V для анализа и DRS-патчинга.

---

## 2. DRS поверх RADV `VK_EXT_descriptor_heap` (`layers/shader_mods/drs_heap.h`, `layers/shader_mods/drs_spirv.h`)

На драйвере Mesa RADV с расширением `VK_EXT_descriptor_heap` DXVK и VKD3D-Proton полностью отказываются от `VkDescriptorSet` и `VkDescriptorBuffer`: сырые аппаратные слова дескрипторов записываются процессором напрямую в отображённую память через `vkWriteResourceDescriptorsEXT`, а на командном буфере привязываются единые кучи `vkCmdBindResourceHeapEXT` / `vkCmdBindSamplerHeapEXT` и корневые смещения `vkCmdPushDataEXT`. На этапе `vkCreateGraphicsPipelines` невозможно статически узнать, какой `set:binding` в конкретном draw указывает на сжатый DRS-буфер сцены, а какой — на обычную текстуру материала или LUT.

Модули `BineShaderMods::DrsHeap` (`layers/shader_mods/drs_heap.h`, `layers/shader_mods/drs_heap.cpp`) и `BineShaderMods::DrsSpirv` (`layers/shader_mods/drs_spirv.h`, `layers/shader_mods/drs_spirv.cpp`) решают эту задачу через GPU-таблицу FNV-1a хэшей аппаратных слов дескрипторов в BDA-памяти (`PhysicalStorageBuffer`).

```mermaid
flowchart LR
    subgraph CPU["CPU / Хуки слоя (drs_heap.cpp)"]
        IMG["vkCreateImage\nNoteImage(can_be_drs_target)"]
        WR["vkWriteResourceDescriptorsEXT\nNoteWrittenResourceDescriptors()\nFNV-1a HashDescriptorWords64"]
        RT["Начало прохода / Апскейл\nNoteDrsRenderTargets()\nNoteUpscaledSource()"]
        BUF["HOST_VISIBLE | HOST_COHERENT\nBDA-буфер устройства\nPRE TableBuffer | POST TableBuffer | MipBias"]
    end

    subgraph GPU["Пропатченный SPIR-V (DrsSpirv::RewriteHeapTable)"]
        UBO["Синтетический std140 UBO\n(synth_set, synth_binding_base + i)\nАлиасинг слов дескриптора в куче"]
        FNV["FNV-1a хэш на входе в шейдер\nПоиск в PRE или POST TableBuffer по BDA\nПо умолчанию scale = (1.0, 1.0)"]
        OP["Масштаб 2D UV в OpImageSample* / OpImageGather\nМасштаб OpImageQuerySize*\nДобавление MipBiasAddress при scale == 1.0"]
    end

    IMG --> WR --> RT --> BUF
    BUF -.->|"TableAddress(dev, false/true)\nMipBiasAddress(dev)"| FNV
    UBO --> FNV --> OP
```

### 2.1. Перехват записи дескрипторов, привязки куч и BDA

1. **Предварительная фильтрация образов (`DrsHeap::NoteImage`):** при `vkCreateImage` каждый образ классифицируется флагом `can_be_drs_target`. Текстуры без флагов color/depth/storage/input-attachment, MSAA-образы, transient-вложения и ресурсы без `TRANSFER_SRC` получают `can_be_drs_target = false`, благодаря чему `vkWriteResourceDescriptorsEXT` мгновенно пропускает миллионы статических текстур материалов без хэширования.
2. **Хэширование дескрипторов ресурсов (`DrsHeap::NoteWrittenResourceDescriptors`):** перехватывает `vkWriteResourceDescriptorsEXT`, определяет `VkImage` для подходящих `VkImageView` и вычисляет FNV-1a по 32-битным little-endian словам дескриптора в `VkHostAddressRangeEXT` (`DrsHeap::HashDescriptorWords64` при наличии `shaderInt64`, иначе 32-битный `DrsHeap::HashDescriptorWords`).
3. **Теневое отслеживание куч и push-данных:** быстрые хуки `DrsHeap::NoteBindResourceHeapFast` (`vkCmdBindResourceHeapEXT`), `DrsHeap::NoteBindSamplerHeapFast` (`vkCmdBindSamplerHeapEXT`) и `DrsHeap::NotePushDataFast` (`vkCmdPushDataEXT`) сохраняют базовые BDA-адреса куч и активные push-смещения для каждого `VkCommandBuffer`.
4. **Карта интервалов BDA и разрешение UBO в куче:** функции `NoteBuffer`, `NoteBufferAddress`, `NoteBufferMemory` и `NoteMemoryMap` позволяют отображать произвольные GPU-адреса и push-индексы кучи обратно в mapped-память хоста (`ResolveBufferAddresses`, `ReadHeapPushOffsets`, `ResolveHeapUboDescriptors`, `ResolveAndMapHeapUboDescriptors`) для поиска камеры и проекционного джиттера.

### 2.2. Двойная 64-слотовая BDA-таблица: PRE и POST (`TableBuffer`)

Для каждого `VkDevice` выделяется единый `HOST_VISIBLE | HOST_COHERENT` BDA-буфер, содержащий две таблицы `DrsHeap::TableBuffer` по 64 записи (`kMaxTableEntries = 64`), а также скалярные слоты (`MipBiasAddress`, `TransparentMaskAddress`, `ObjectMvAddress`, `ReactiveMaskAddress`). Пересборка на CPU происходит **только при изменении набора активных DRS-таргетов** (`NoteDrsRenderTargets`, `NoteNonDrsImageWrites`, `NoteUpscaledSource`).

```text
HOST_VISIBLE | HOST_COHERENT BDA-буфер устройства (drs_heap.h)
+-------------------------------------------------------------------------+
| PRE TableBuffer  -> DrsHeap::TableAddress(device, /*post_upscale=*/false)|
|   TableHeader (16 Б): { uint32 count, uint32 generation, pad0, pad1 }   |
|   TableEntry[0..63] (64 x 16 Б = 1024 Б):                               |
|     { uint64 fnv1a_hash, float scale_x, float scale_y }                 |
|     (или TableEntry32: { uint32 hash, float scale_x, float scale_y, 0 })|
+-------------------------------------------------------------------------+
| POST TableBuffer -> DrsHeap::TableAddress(device, /*post_upscale=*/true) |
|   Тот же формат: записи PRE МИНУС образы из NoteUpscaledSource()        |
+-------------------------------------------------------------------------+
| Слот Mip LOD Bias -> DrsHeap::MipBiasAddress(device) (float32, 4 Б)     |
+-------------------------------------------------------------------------+
```

- **Таблица PRE (`TableAddress(device, false)`):** используется всеми 3D- и post-FX-проходами до точки врезки апскейлера и включает все активные DRS-сжатые рендер-таргеты.
- **Таблица POST (`TableAddress(device, true)`):** когда pre-UI апскейлер восстанавливает основной цветовой буфер сцены до полного размера `display_w × display_h` на месте и вызывает `DrsHeap::NoteUpscaledSource(device, image)`, этот образ исключается из POST-таблицы (оставаясь в PRE для ранних проходов). Все последующие проходы UI и финального композита читают уже апскейленный буфер в масштабе `(1.0, 1.0)`, сохраняя сжатый масштаб для прочих вспомогательных DRS-буферов.

### 2.3. Пасс `DrsSpirv::RewriteHeapTable` и `RestoreAppHeapState`

Поскольку в SPIR-V непрозрачный `OpTypeImage` нельзя привести к массиву целых чисел, `DrsSpirv::RewriteHeapTable` применяет алиасинг дескрипторной памяти через синтетический UBO:

1. **Синтетический `std140` UBO:** для каждого подходящего 2D `sampled_image` в `(orig_set, orig_binding)` в SPIR-V добавляется `Uniform`-блок в `(synth_set, synth_binding_base + i)` из `descriptor_words` (`DrsHeap::DescriptorWords`) 32-битных слов, который в layout пайплайна указывает ровно на те же байты в RADV resource heap.
2. **Входной FNV-1a и чтение BDA:** в прологе `main` шейдер вычисляет FNV-1a по словам синтетического UBO и сканирует `header.count` записей по адресу `table_bda` через `PhysicalStorageBuffer` (при отсутствии совпадения возвращается `(1.0, 1.0)`).
3. **Масштабирование UV, `OpImageQuerySize*` и отрицательный Mip Bias:**
   - Нормированные 2D-координаты в `OpImageSampleImplicitLod`, `OpImageSampleExplicitLod`, `OpImageGather` и `OpImageSampleProj*` умножаются на `(scale_x, scale_y)` с учётом `frag_coord_is_render_space`.
   - Результаты `OpImageQuerySize` и `OpImageQuerySizeLod` умножаются на `(scale_x, scale_y)`.
   - Целочисленные `OpImageFetch`, `OpImageRead`, `OpImageWrite`, `gl_FragCoord`, не-2D ресурсы (3D LUT, cubemap, массивы) и теневые сравнения (`Depth=1` / `*Dref*`) не изменяются.
   - При `mip_bias_bda != 0` (`DrsHeap::MipBiasAddress(device)`) фрагментные шейдеры читают отрицательное смещение уровня детализации (`log2(render_scale)`) и добавляют `Bias` к implicit-LOD выборкам **только** для текстур материалов (`scale == 1.0`), не затрагивая DRS-таргеты. Для 3D-шейдеров без обычных 2D-текстур (например, только `2DArray`/`Cube`) применяется отдельный пасс `DrsSpirv::RewriteFragMipBias`.
4. **Восстановление состояния кучи (`DrsHeap::RestoreAppHeapState`):** после выполнения compute-диспатчей `libbine_upscaler.so` вызов `DrsHeap::RestoreAppHeapState(cmd)` восстанавливает на командном буфере привязки `vkCmdBindResourceHeapEXT`, `vkCmdBindSamplerHeapEXT`, `vkCmdPushDataEXT`, активные пайплайны и viewport/scissor приложения.

---

## 3. Перенаправление рендер-таргетов, Viewport и Scissor + кейс *Metaphor: ReFantazio*

### 3.1. `scale_mode=drs_viewport` и `scale_mode=swapchain_upscale`

Для ПК-игр без собственного сплита разрешений или встроенного темпорального апскейлера слой реализует два режима снижения внутреннего разрешения:

- **`scale_mode=drs_viewport`** (`layers/shader_mods/drs_viewport.cpp`, `layers/shader_mods/drs_pass_common.cpp`, `layers/shader_mods/drs_target_pool.cpp`, `layers/shader_mods/drs_scene_target.h`):
  - **Сохранение физических размеров `VkImage`:** `DrsViewport::AdjustImageCreateInfo` оставляет аллокации `VkImage` в полном разрешении `display_w × display_h` (добавляя при необходимости `TRANSFER_SRC` / `STORAGE`), поэтому фреймбуферы движка, mip-цепочки и `vkCmdCopyImage` остаются полностью валидными.
  - **Сжатие активной области:** для всех pre-`ui_2d` проходов, прошедших предикат `DrsViewport::IsFullSceneTargetExtent`, слой сжимает `renderArea`, статические и динамические `VkViewport` / `VkRect2D` scissor, очистки вложений и экранные compute-группы `(groupCountX, groupCountY)` в верхний левый прямоугольник `(0, 0, render_w, render_h)`.
  - **Три режима субпиксельного джиттера Halton(2,3):**
    1. `jitter_mode=viewport`: сдвигает `VkViewport` `(x, y)` на `±0.5` рендер-пикселя на 3D-проходах с буфером глубины.
    2. Pre-raster push-джиттер (`kLayerJitterPushOffset = 248`): `DrsSpirv::RewritePreRastPositionJitter` добавляет `jitter_ndc.xy * Position.w` перед `OpReturn` / `OpEmitVertex` (`DrsHeap::SetLayerJitterPush`).
    3. `jitter_mode=projection`: `DrsProjJitter::SubmitAndPatch` (`layers/shader_mods/drs_proj_jitter.cpp`) патчит матрицы перспективы (`P`, `VP`, `world*VP` — одновременно текущие и прошлокадровые копии, чтобы джиттер взаимно сокращался в собственных MV игры) прямо в mapped-срезах UBO на этапе `vkQueueSubmit`.
  - **Пул внутренних таргетов и нативный UI 1:1:** перед первым `ui_2d`-проходом `layers/shader_mods/drs_target_pool.cpp` копирует субрегион `(0, 0, render_w, render_h)` цвета и глубины в пул `render_w × render_h` образов (`InternalImage`, 4 слота в полёте), запускает апскейлер через `FramePipeline::Intercept` в полный буфер `display_w × display_h`, выключает DRS до конца кадра и рисует весь интерфейс (включая внеэкранные слои `drs_ui_layers_native` / `BINE_DRS_UI_LAYERS_NATIVE`) в нативном разрешении 1:1.
  - **Защитное вето кадра (`DrsViewport::Verdict`, `BINE_DRS_UNRESOLVED_VETO=1`):** `layers/shader_mods/drs_frame_verdict.cpp` отслеживает причины `Reason::{MrtBoundary, IneligibleChainBreak, BlindConsumer, BoundaryFailed, MixedResolution, HeapUnsupported}`. При несовместимой конфигурации графа проходов DRS-сжатие на устройстве немедленно блокируется, исключая длительную порчу 3D-изображения.
- **`scale_mode=swapchain_upscale`** (`layers/shader_mods/swapchain_upscale.cpp`):
  - Создаёт реальный swapchain в `display_w × display_h`, отдаёт игре виртуальные `VkImage` размера `render_w × render_h` из `vkGetSwapchainImagesKHR` и масштабирует итоговый кадр (вместе с UI) при вызове `vkQueuePresentKHR`.

### 3.2. Практический разбор: *Metaphor: ReFantazio* (DX11 → DXVK → RADV `VK_EXT_descriptor_heap`)

*Metaphor: ReFantazio* работает на собственном гибридном D3D11-движке без DLSS, FSR, XeSS и TAA, транслируемом через DXVK поверх RADV `VK_EXT_descriptor_heap`. Инъекция полноценного темпорального апскейлера (FSR 3.1.4) реализована исключительно **универсальными C++-эвристиками** (без зашитых имён игры или хэшей шейдеров):

1. **Внутренние 720p и letterbox/pillarbox буферы сцены (`DrsViewport::IsFullSceneTargetExtent`):** движок может рендерить 3D-сцену как в размер окна, так и в `16:9` буфер внутри `21:9`/`16:10` swapchain либо во внутренний буфер (`>= 640×360`, не меньше половины экрана, не квадратный, с допуском аспекта `1/16` и наличием depth/HDR). `IsFullSceneTargetExtent` (`layers/shader_mods/drs_scene_target.h`) точно выделяет 3D-цепочку, отсекая квадратные теневые атласы и мелкие буферы эффектов.
2. **Сквозные вершинные шейдеры и поиск UBO камеры:** post-FX проходы используют pass-through VS, а 3D-геометрия читает общий CBV камеры через push-смещения кучи RADV. `DrsProjJitter::SubmitAndPatch` сканирует не более `kMaxCameraProbeRefs = 8` UBO за кадр, находит и кэширует ключ `SharedCameraKey (pipeline, set, binding)` с матрицами вида/проекции (либо берёт явный `camera_ubo=set:binding:offset`), после чего в установившемся режиме читает всего 1–2 дескриптора за кадр.
3. **Джиттер и чёткость текстур:** поддерживаются `jitter_mode=viewport` и `jitter_mode=projection`, а отрицательный LOD bias через `DrsHeap::MipBiasAddress` сохраняет резкость текстур и контуров при сниженном рендер-разрешении.
4. **Внеэкранные нативные слои HUD и меню (`drs_ui_layers_native`):** стилизованный интерфейс игры собирается через несколько промежуточных буферов. Разделение **PRE/POST** таблиц в `DrsHeap` (`NoteUpscaledSource`) в паре с `drs_ui_layers_native=1` гарантирует, что все слои интерфейса рендерятся и композитятся строго в 1:1 `display_w × display_h`.
5. **Синтез векторов движения и реактивной маски для cel-shading:** `camera_mv.comp` восстанавливает пиксельные векторы движения камеры из глубины и `inv_view_proj`/`prev_view_proj`, опциональные `DrsSpirv::RewritePreRastObjectMv` + `DrsSpirv::RewriteFragObjectMv` дописывают объектные `RG16F` векторы в `DrsHeap::ObjectMvAddress`, а `reactive_mask.comp` (вместе с `DrsSpirv::RewriteFragReactiveMask` и `hints=skinning,cel_shading`) защищает контуры персонажей и полупрозрачные спецэффекты от шлейфов.
6. **Автоматическая E2E-верификация:** тесты `layers/shader_mods/tests/test_upscaler_metaphor.cpp` и `layers/shader_mods/tests/test_upscaler_metaphor.sh` (а также `layers/shader_mods/tests/test_drs_heap.cpp` и `layers/shader_mods/tests/test_drs_proj_jitter.cpp`) проверяют весь конвейер через реальный загрузчик Vulkan под `VK_LAYER_KHRONOS_validation` (`0` VUID), контролируя прирост PSNR относительно билинейного фильтра, попиксельную чистоту HUD 1:1, сброс по `CAMERA_CUT`, вызов внешнего бэкенда и безопасный `FALLBACK_NATIVE` при отсутствии глубины.

---

## 4. Инъекция апскейлера и плагины бэкендов (`include/bine/frame_plugin.h`, `include/bine/upscaler_backend_abi.h`)

Слой отделяет перехват кадра от алгоритмов реконструкции двумя чистыми `0BSD` C99 ABI-границами, обеспечивая лицензионную чистоту и горячую замену бэкендов:

```text
FramePipeline::Intercept / InterceptDeferred (layers/shader_mods/frame_intercept.cpp)
  └─> FramePipeline::Evaluate (layers/shader_mods/frame_plugin_host.cpp)
        ├─> BineFramePluginGetVtable() [include/bine/frame_plugin.h]
        │     ├─> libbine_upscaler.so (layers/shader_mods/plugins/upscaler/upscaler_plugin.cpp)
        │     │     ├─> camera_mv.comp и reactive_mask.comp (синтез недостающих каналов)
        │     │     ├─> bine_upscaler_backend_get_v1() [include/bine/upscaler_backend_abi.h]
        │     │     │     ├─> libbine_upscaler_fsr3.so (fsr3_backend.cpp, FidelityFX FSR 3.1.4)
        │     │     │     └─> Внешний FSR 4 / XeSS / Custom .so (upscaler_backend + fsr4_assets_dir)
        │     │     └─> Встроенный резерв: temporal_upscale.comp (YCoCg) или spatial_upscale.comp
        │     └─> libbine_rt_denoiser.so (layers/shader_mods/plugins/rt_denoiser/rt_denoiser_plugin.cpp)
        │           └─> rt_denoise_temporal.comp + 3 итерации 5x5 rt_denoise_atrous.comp
        └─> Возвращает EXECUTED (подавляет родной проход в режиме replace) или FALLBACK_NATIVE
```

- **Вызовы Vulkan строго ниже слоя:** структуры `BineFrameHostInfo` (`include/bine/frame_plugin.h`) и `bine_upscaler_host_v1_t` (`include/bine/upscaler_backend_abi.h`) передают указатели `get_instance_proc_addr` и `get_device_proc_addr`, уже разрешённые *ниже* `VkLayer_bine_shader_mods`. Плагины не линкуются с `libvulkan.so` и никогда повторно не входят в хуки слоя.
- **Штатный бэкенд FSR 3.1.4 (`libbine_upscaler_fsr3.so`):** реализован в `layers/shader_mods/plugins/upscaler/fsr3_backend.cpp` поверх `gpu/third_party/fsr-vulkan` (`FfxVkPortableUpscaleContext`) с отложенным освобождением контекстов на 4 кадра в полёте (`kFramesInFlight = 4`).
- **Внешние `.so`-бэкенды (FSR 4, XeSS, собственные):** подключаются через `upscaler_backend=/path/to/backend.so` (`BINE_UPSCALER_BACKEND`) и `fsr4_assets_dir=/path/to/assets` (`BINE_FSR4_ASSETS_DIR`). Все проверки (`struct_size`, `abi_version`, форматы, размеры, состояние render pass) выполняются до записи первого барьера; при `BINE_UPSCALER_RESULT_FALLBACK` управление переходит встроенному апскейлеру, а при несовместимости входных буферов возвращается `BINE_FRAME_EVAL_FALLBACK_NATIVE` без единой записанной команды.

---

## 5. Шаблон и рабочий процесс добавления профилей новых ПК-игр

### 5.1. Правила поиска профилей

`ImplicitProfile` (`layers/shader_mods/implicit_profile.cpp`) проверяет первый существующий каталог конфигурации в следующем порядке:

1. `$BINE_MODS_CONFIG_DIR`
2. `$XDG_CONFIG_HOME/bine/games`
3. `~/.config/bine/games`

В найденном каталоге последовательно ищутся:
1. `steam_<AppId>.conf` (по переменным `SteamAppId` или `SteamGameId`, выставляемым Steam / Proton),
2. `exe_<basename>.conf` (по имени `/proc/self/exe`, а для процессов `wine*` / `proton*` / `preloader*` — по имени целевого `.exe` из `/proc/self/cmdline`).

Явные переменные окружения `BINE_*` всегда имеют приоритет над соответствующими ключами `.conf` через `ImplicitProfile::Lookup(env_name, profile_key)`.

### 5.2. Пошаговый алгоритм настройки новой игры

1. **Соберите и один раз установите неявный слой:**
   ```bash
   bash layers/shader_mods/build.sh out/layers
   layers/shader_mods/tools/bine-mod-ctl install-layer --out-dir "$PWD/out/layers"
   layers/shader_mods/tools/bine-mod-ctl discover-steam
   ```
2. **Снимите каталог шейдеров и трассу 3 кадров в 3D-сцене:**
   ```bash
   layers/shader_mods/tools/bine-mod-ctl profile set steam:2679460 \
     enabled=1 shader_catalog=/tmp/game_catalog.jsonl shader_frames=120:3
   ```
   Запустите игру из Steam обычной кнопкой Play (без параметров запуска), зайдите в геймплей и изучите `/tmp/game_catalog.jsonl` (при необходимости разобрав дампы `.spv` офлайн-утилитой `bine-shader-catalog` из `layers/shader_mods/catalog_main.cpp`).
3. **Выберите путь интеграции по ролям `frame_pass` / `frame_dispatch`** (подробнее в [UPSCALER_INTEGRATION_PATHS.ru.md](UPSCALER_INTEGRATION_PATHS.ru.md)):
   - В кадре уже есть `compute_upscaler` / `upscaler` → Путь 1 (`intercept_roles=upscaler`).
   - Есть только проход `taa` в разрешении сцены → Путь 2 (`intercept_roles=taa,upscaler`, при необходимости с `scale_mode=drs_viewport`).
   - Нет ни апскейлера, ни TAA → Пути 3/4 (`upscaler_role=synthesized`, `scale_mode=drs_viewport`, `render_scale=0.67`, `jitter_mode=viewport` или `projection`).
4. **Диагностика и живая подстройка:** при необходимости добавьте `diagnostics=60` (`BINE_UPSCALER_DIAGNOSTICS=60`) для логирования причин `not_target` и вердиктов `DrsViewport::Verdict`, либо нажмите `Insert` прямо в игре для настройки `render_scale` и `sharpness` через живой оверлей (`layers/shader_mods/overlay_ui.cpp`).

### 5.3. Полный аннотированный шаблон `.conf`

```ini
# ~/.config/bine/games/steam_<AppId>.conf  (или exe_<GameExecutable.exe>.conf)
# Управляется через `bine-mod-ctl profile set steam:<AppId> key=value` или вручную.

# Главный переключатель неявной активации (0 или 1)
enabled=1

# Основной C99-плагин кадра (`libbine_upscaler.so` или `libbine_rt_denoiser.so`)
plugin=/usr/local/lib/bine/layers/libbine_upscaler.so

# Режим работы плагина: replace (подавлять родной проход при EXECUTED) | observe | off
plugin_mode=replace

# Перехватываемые роли через запятую: upscaler, taa, denoiser, frame_gen
intercept_roles=upscaler

# Включение синтезированного pre-UI апскейла для игр без штатного апскейлера
upscaler_role=synthesized

# Стратегия снижения разрешения:
#   native_split      - игра сама рендерит 3D ниже разрешения экрана
#   drs_viewport      - сжатие pre-UI viewport/scissor + переписывание SPIR-V UV и таблицы кучи
#   swapchain_upscale - виртуальный swapchain низкого разрешения с апскейлом в vkQueuePresentKHR
scale_mode=drs_viewport

# Коэффициент внутреннего 3D-разрешения (0.25..1.0) или явные размеры WxH
render_scale=0.67
# render_resolution=1280x720
# display_resolution=1920x1080

# Сохранение HUD/UI в нативном разрешении экрана 1:1
ui_bypass=1
drs_ui_layers_native=1

# Инъекция субпиксельного джиттера Halton(2,3): viewport | projection | off
jitter_mode=viewport

# Явный адрес UBO камеры (`set:binding:offset`); если не задан — ищется автоматически
# camera_ubo=0:3:0

# Подсказки шейдинга для reactive_mask.comp: skinning, cel_shading
hints=skinning,cel_shading

# Внешний бэкенд апскейлера (`upscaler_backend_abi.h`): по умолчанию libbine_upscaler_fsr3.so
# upscaler_backend=/usr/local/lib/bine/layers/libbine_upscaler_fsr3.so
# fsr4_assets_dir=/usr/local/share/bine/fsr4

# Контрастно-адаптивная резкость RCAS/CAS на выходе (0.0..1.0)
sharpness=0.25

# Опциональный каталог SPIR-V шейдерных модов
# shader_mods=~/bine/mods/game_spv
# Диагностика (закомментировать при обычной игре)
# diagnostics=60
# shader_catalog=/tmp/bine_catalog.jsonl
# shader_frames=300:2
```
