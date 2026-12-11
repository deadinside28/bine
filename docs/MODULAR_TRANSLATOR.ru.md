# Модульный транслятор шейдеров (`v2`, декабрь 2026)

> **English version:** [MODULAR_TRANSLATOR.md](MODULAR_TRANSLATOR.md)
> **Связанные документы:** [STATUS_AND_CAPABILITIES.ru.md](STATUS_AND_CAPABILITIES.ru.md) · [UPSCALER_INTEGRATION_PATHS.ru.md](UPSCALER_INTEGRATION_PATHS.ru.md)

## 1. Завершённый физический разрез и C99 ABI-граница (`include/bine/shader_frontend_abi.h`)

По состоянию на **декабрь 2026 года** физическое разделение платформенно-нейтрального ядра компилятора шейдеров в `bine` (`LGPL-3.0-or-later`) и фронтенда PlayStation 4 / GCN в `bine-ps4` (`GPL-3.0-or-later`) **полностью завершено**:

- **`gpu/shader/` в `bine` (`bine_shader_core`):** платформенно-нейтральный структуризатор CFG, `Uniform`/`Varying` SSA IR, оптимизирующие проходы, DSL инъекций модов и бэкенд Vulkan SPIR-V 1.3 (86 файлов C/C++ на диске / 81 файл цели `SHADER_CORE_SOURCES`, **ноль `#include` заголовков GCN или PS4**).
- **`gpu/gcn/` (20 файлов) + `gpu/platforms/ps4/shader/v2/` (88 файлов C/C++) в `bine-ps4`:** табличный декодер GCN ISA (`gpu/platforms/ps4/shader/v2/decode/`), преобразование GCN в IR (`gpu/platforms/ps4/shader/v2/ir/`, `gpu/platforms/ps4/shader/v2/mem/`), трассировщик ресурсов SRT / `V#` / `T#` / `S#` (`gpu/platforms/ps4/shader/v2/plan/`) и PS4-специфичный генератор обращений к памяти SPIR-V (`gpu/platforms/ps4/shader/v2/spirv/ps4_spirv_emitter.cpp`, `gpu/platforms/ps4/shader/v2/spirv/spirv_ready.cpp`).
- **Строгий `0BSD` C99-мост (`include/bine/shader_frontend_abi.h`):** всё взаимодействие проходит через плоские версионированные таблицы указателей на функции — `BineShaderFrontendGetVtable` (`BineShaderFrontendVtable`) на стороне фронтенда, `bine_shader_core_get_api` (`BineShaderCoreApi`, `gpu/shader/core/shader_c_abi.cpp`) на стороне ядра и `BineSpirvCustomEmitterVtable` для платформенных дескрипторных и Ready-операций.

```mermaid
flowchart LR
    subgraph PS4["Фронтенд bine-ps4 (GPL-3.0-or-later)"]
        GCN["gpu/gcn/ (20 файлов)\nТаблицы ISA, форматы, Sharp-ы и регистры"]
        DEC["gpu/platforms/ps4/shader/v2/decode/\nТабличный декодер GCN и\nGcnRegisterModel"]
        LOW["v2/ir/ и v2/mem/\nТрансляция Scalar/Vector/Export в IR,\nAtomicOp и ImageQueryOp"]
        PLN["v2/plan/\nТрассировка SRT / V# / T# / S#,\nReadyRootSpans и Wave32"]
        EM["v2/spirv/ps4_spirv_emitter.cpp\nspirv_ready*.cpp · spirv_paged.cpp\nspirv_vertex_pull.cpp · spirv_tess.cpp"]
    end

    subgraph ABI["bine-sdk C99 ABI (0BSD)\ninclude/bine/shader_frontend_abi.h"]
        VT1["BineShaderFrontendGetVtable()\nget_register_model · describe_stage\ntranslate_to_ir"]
        VT2["bine_shader_core_get_api()\nПостроитель CFG / IR · MotionPlan\nКомпиляция SPIR-V 1.3"]
        VT3["BineSpirvCustomEmitterVtable\nПлатформенные хуки памяти и образов\nReady / BDA / Bindless"]
    end

    subgraph CORE["bine_shader_core (gpu/shader/, LGPL-3.0-or-later)"]
        CFG["v2/cfg/\nДоминаторы, естественные циклы, SCC,\nструктуризатор, state_machine и exec_lift"]
        IR["v2/ir/\nBineShaderRegisterModel\nUniform / Varying SSA IR и проходы"]
        INJ["v2/inject.cpp и v2/plan/\nDSL модов, MotionPlan и UpscaleHints"]
        SPV["v2/spirv/\nГенератор Vulkan SPIR-V 1.3\n+ spirv-val (validate.cpp)"]
    end

    GCN --> DEC --> LOW --> PLN
    DEC & LOW --> VT1 --> VT2
    VT2 --> CFG --> IR --> INJ --> SPV
    PLN --> EM <--> VT3 <--> SPV
```

### 1.1. Конвейер трансляции `GCN → V2 IR → SPIR-V`

```text
Гостевой бинарник GCN (VS / PS / CS / GS / HS / LS / ES)
  1. Фронтенд `describe_stage` + `get_register_model` -> заполняет `BineShaderRegisterModel`
     (регистровые банки, разрядность, размер волны 64/32; в ядре нет зашитых GCN VarKind)
  2. Фронтенд `decode/` + `GcnCfgAdapter` -> строит граф через `BineShaderCoreApi` (`v2/cfg/build.cpp`)
  3. Ядро `v2/cfg/` -> строит дерево доминаторов, SCC, циклы, дерево структуры (`structure_tree.cpp`,
     резерв `state_machine.cpp`) и поднимает дивергентные маски EXEC (`exec_lift.cpp`)
  4. Фронтенд `translate_to_ir` (`v2/ir/`, `v2/mem/`) -> порождает `Uniform`/`Varying` SSA-узлы через
     `BineShaderFrontendBuildContext` (переводя обороты `V_SIN_F32`/`V_COS_F32` в радианы и заполняя
     явные поля `AtomicOp` / `ImageQueryOp` в `MemInfo`)
  5. Проходы SSA и оптимизаций ядра (`v2/ir/phi.cpp`, `rename.cpp`, `opt.cpp`, `local_predicate.cpp`,
     `integer_interpolation.cpp`) + `MotionPlan` (`v2/plan/motion_plan.cpp`) + DSL модов (`v2/inject.cpp`)
  6. Бэкенд SPIR-V 1.3 (`v2/spirv/spirv_generate.cpp`) <-> `BineSpirvCustomEmitterVtable`
     (`ps4_spirv_emitter.cpp` / `spirv_ready*.cpp`) -> валидированный SPIR-V модуль
```

---

Пути к реализации `V2Ready` и сканеру гостевых шейдеров далее относятся к `bine-ps4`. Общие кэши GPL и компоновщик пайплайнов находятся в `bine`.

## 2. Исполнительная архитектура `V2Ready` (Bindless + BDA)

Классическое выделение `VkDescriptorSet` на каждый draw и обход деревьев SRT на CPU становятся главным узким местом в консольных играх с десятками тысяч вызовов отрисовки за кадр. Архитектура `V2Ready` (`gpu/render/v2_ready.h`, `gpu/render/v2_ready.cpp`, `gpu/platforms/ps4/shader/abi_v2/ready.h`) компилирует шейдеры под **единый общий `VkPipelineLayout`**, позволяя переиспользовать пайплайны без перепривязки дескрипторных наборов:

| Слот Layout | Ресурс | Роль в `V2Ready` |
|---|---|---|
| **Set 1** | Глобальные Bindless-массивы (`gpu/render/bindless.cpp`) | Постоянные массивы `VK_EXT_descriptor_indexing` для `VkImageView` и `VkSampler` с безопасным освобождением слотов по тику timeline-семафора (`gpu/render/bindless_index_pool.cpp`). |
| **Set 2** | BDA-таблица страниц + GPU хэш-таблицы `T#`/`S#` (`V2Ready::PreparePass`) | Таблица страниц гостевой памяти для произвольных виртуальных адресов, а также GPU-таблицы поиска дескрипторов образов `T#` и сэмплеров `S#`, обновляемые на границе прохода (`gpu/render/v2_ready_gpu_prep.cpp`, `gpu/render/shaders/ready_flat_prep.comp`). |
| **Push Constants (`240 Б`)** | `ReadyPushData` (`gpu/platforms/ps4/shader/abi_v2/ready.h`) | Поля `0..11` (`168 Б` `ReadyBasePushBytes`): сырые `vs_ud[16]`, `ps_ud[16]`, параметры вьюпорта, `motion_param`, `scene_size`, `zero_bda`, `table_epoch`, `table_masks`.<br>Поля `12..27` (`232 Б` `ReadyIndexPushBytes`): 16 упакованных `u16` bindless-индексов `image_index` и `sampler_index` (`0xFFFF` переключает чтение на GPU хэш-таблицу Set 2).<br>Поля `28..29` (`240 Б` `ReadyFlatPushBytes`): 64-битный BDA (`flat_bda_lo`/`hi`) строки `ReadyFlatArgs` текущего draw. |
| **Строка BDA-кольца** | `ReadyFlatArgs` (`gpu/render/v2_flat_ring.cpp`) | Разрешённые на CPU прямые BDA-адреса буферов и границы чтения (`ReadyFlatBufferSlot` `d1_tag`, до `64 МиБ - 4` на слот `V#` плюс корни вложенных SRT), исключающие обход таблицы страниц на горячих буферных чтениях с прозрачным откатом на Set 2 при промахе тега. |

**Мемоизация и сжатие кода:** корневые диапазоны SRT (`gpu/platforms/ps4/shader/v2/plan/ready_root_spans.cpp`), кортежи материалов (`gpu/render/v2_material_memo.cpp`) и ключи draw кэшируются между вызовами. На 309 пиксельных шейдерах *Bloodborne* `V2Ready` сокращает объём SPIR-V инструкций на **`−68 %`** (`801k → 255k`; `ps bb10e440` сжат с `6 633 → 1 154` инструкций и с `319 → 2` ветвлений), а на корпусе из **20 221** шейдера (*Bloodborne* + *inFAMOUS: Second Son*) даёт **100 % валидный SPIR-V** (`0` ошибок `spirv-val`) при `subgroup_size=64` и `subgroup_size=32`.

---

## 3. 4-кэшевая прекомпиляция шейдеров на GPL (`BB_SHADER_PRECOMPILE_GPL=1`)

Подсистема прекомпиляции на базе `VK_EXT_graphics_pipeline_library` включена по умолчанию и устраняет статтеры компиляции во время игры без поставки предсобранных файлов `shader_recipes.bin`:

1. **Фоновый сканер гостевой памяти и ELF (`gpu/platforms/ps4/render/shader_scanner.cpp`):** асинхронно сканирует загруженные кодовые сегменты на заголовки шейдеров GCN (`BB_SHADER_PRECOMPILE_SYNC=0`), транслирует найденные стадии через `bine_shader_core` и заранее компилирует подбиблиотеки стадий GPL.
2. **Четыре специализированных дисковых кэша:**
   - `gpl_spirv_cache.bin` (`gpu/render/gpl_spirv_cache.cpp`) — скомпилированные SPIR-V модули фонового сканера `ShaderScanner` со стандартными синтезированными интерфейсами стадий.
   - `gpl_spirv_runtime.bin` (`gpu/render/gpl_spirv_cache.cpp`, `gpu/platforms/ps4/render/shader_scanner.cpp`) — специализированные в рантайме варианты SPIR-V по ключу `(stage, pgm_hash, stage_state_hash, subgroup_size)`.
   - `gpl_states.bin` (`gpu/platforms/ps4/render/gpl_state_cache.cpp`) — реально встреченные в игре комбинации вершинных входов, состояний растеризации и форматов вложений (неблокирующий сброс на диск каждые 5 секунд).
   - `gpl_pipelines.bin` (`gpu/render/gpl_pipeline_cache.cpp`) — сериализованный драйверный кэш пайплайнов (`VkPipelineCache`) для мгновенного тёплого старта.
3. **Двухуровневая линковка `GplManager` (`gpu/render/pipeline_gpl.h`, `gpu/render/pipeline_gpl.cpp`):**
   - **`GplManager::LinkFast`:** связывает 4 готовые GPL-подбиблиотеки (`vi`, `pre_raster`, `fs`, `fo`) за **~5,5–9,3 мкс** прямо в потоке подготовки кадра без флага LTO, исключая фризы.
   - **`GplManager::LinkOptimized`:** фоновые рабочие потоки пересобирают активные пайплайны с полной межстадийной оптимизацией драйвера (`VK_PIPELINE_CREATE_LINK_TIME_OPTIMIZATION_BIT_EXT`) и атомарно подменяют дескриптор `VkPipeline` на лету.

---

## 4. Точки входа и актуальные задачи для контрибьюторов

Разработчикам, желающим внести ощутимый вклад в `bine_shader_core` (`gpu/shader/`) или PS4-фронтенд (`gpu/platforms/ps4/shader/v2/`), рекомендуется начать со следующих трёх задач:

1. **Вынос `PA_CL_UCP_0..5` из `stage_state_hash` (главный резерв ускорения *inFAMOUS: Second Son*):**
   - **Где в коде:** `VertexStageHash` в `gpu/platforms/ps4/render/stage_state_hash.h` и генерация плоскостей отсечения в `gpu/platforms/ps4/shader/v2/spirv/ps4_spirv_emitter.cpp`.
   - **Суть проблемы:** сейчас `VertexStageHash` хэширует все 6 уравнений пользовательских плоскостей отсечения (`info.user_clip_planes[0..5]` из регистров `PA_CL_UCP_0_X..PA_CL_UCP_5_W`) прямо в `stage_state_hash`. Когда движок плавно двигает плоскость отражения или отсечения в каждом кадре, все затронутые вершинные шейдеры непрерывно перекомпилируются.
   - **Решение:** передавать 6 векторов `vec4` уравнений плоскостей через динамический BDA uniform-буфер или push-блок, а маску активных `gl_ClipDistance[i]` специализировать по битовой маске включения, чтобы `stage_state_hash` не зависел от float-коэффициентов плоскости.
2. **Расширение покрытия `plan_dynamic` в `V2Ready`:**
   - **Где в коде:** `gpu/platforms/ps4/shader/v2/plan/trace.cpp`, `gpu/platforms/ps4/shader/v2/plan/build.cpp` и `gpu/render/shader_v2.cpp`.
   - **Суть проблемы:** динамические read-only буферы уже поддерживаются в `V2Ready` под флагом `BB_V2_READY_DYNAMIC_BDA` (`default 1`), однако шейдеры с записываемыми динамическими `V#`, нелинейной адресной арифметикой (`DynamicReason::NonLinear`) или многоступенчатыми цепочками указателей (`DynamicReason::Chain`) всё ещё отклоняются с причиной `"plan_dynamic"`.
   - **Решение:** интегрировать запись через динамические BDA-адреса с уведомлением трекера когерентности страниц и расширить свёртку аффинных цепочек в `TraceDwords` (`trace.cpp`).
3. **Трансляция дивергентной индексации `sampler:vgpr` в вершинных шейдерах:**
   - **Где в коде:** `gpu/platforms/ps4/shader/v2/plan/build.cpp` (`ResourceKind::Sampler` + `DynamicReason::Vgpr`, в статистике `gpu/platforms/ps4/shader/v2/plan/stats.cpp` — `sampler:vgpr`) и `gpu/platforms/ps4/shader/v2/spirv/spirv_ready_index.cpp`.
   - **Суть проблемы:** вершинные шейдеры, выбирающие дескриптор сэмплера `S#` по индексу из векторного регистра VGPR, сейчас не допускаются в `V2Ready`.
   - **Решение:** генерировать подгрупповой waterfall-цикл (`OpGroupNonUniformBroadcastFirst` / `readfirstlane`) с разрешением `S#` через хэш-таблицу Set 2 в глобальный bindless-массив сэмплеров Set 1 (`shaderSampledImageArrayNonUniformIndexing`).
