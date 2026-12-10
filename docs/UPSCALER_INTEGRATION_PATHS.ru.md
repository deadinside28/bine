# Пути интеграции апскейлеров в `bine` и `VkLayer_bine_shader_mods`

> **English version:** [UPSCALER_INTEGRATION_PATHS.md](UPSCALER_INTEGRATION_PATHS.md)
> **Связанные документы:** [PC_VULKAN_LAYER.ru.md](PC_VULKAN_LAYER.ru.md) · [FRAME_PIPELINE_AND_PLUGIN_API.ru.md](FRAME_PIPELINE_AND_PLUGIN_API.ru.md)

Игры, запускаемые через фронтенды прослойки трансляции `bine` (например, `bine-ps4`) либо через универсальный ПК-слой Vulkan (`VkLayer_bine_shader_mods` поверх нативного Vulkan, DXVK или VKD3D-Proton), предоставляют принципиально разный объём темпоральных и геометрических метаданных. Вместо попыток подавать ненадёжные синтетические данные в буфер истории там, где нет данных для репроекции, архитектура `bine` делит интеграцию апскейлеров на **четыре детерминированных пути**, напрямую отражённых в `BineFrameInputTier` (`include/bine/frame_plugin.h`) и модулях `gpu/upscale/`.

---

## 1. Архитектурная матрица 4 путей интеграции апскейлеров

```mermaid
flowchart TD
    START["Анализ графа рендера кадра\n(Размеры проходов, вложения, роли SPIR-V и UBO)"]
    Q1{"Есть штатный темпоральный апскейлер?\n(DLSS / FSR / XeSS / TAAU\nextent >= 1.12 * scene)"}
    Q2{"Есть штатный проход TAA?\n(Colour + Depth + MV + Jitter\nв масштабе 1:1 со сценой)"}
    Q3{"Есть Depth + извлекаемые матрицы камеры?\n(Глубина сцены + UBO камеры / V2 MotionPlan)"}

    P1["Путь 1: Замена штатного апскейлера\nBINE_INPUT_TIER_NATIVE_UPSCALER\nТочные каналы, подавление родного dispatch,\nнулевое вмешательство в граф рендера"]
    P2["Путь 2: Перехват прохода TAA\nBINE_INPUT_TIER_TAA_REPLACE\nОтключение родного TAA, конверсия MV/LDR,\nапскейл + перенаправление UI (InfTaaFsr)"]
    P3["Путь 3: Частичные данные / Гибридный синтез\nBINE_INPUT_TIER_PARTIAL_SYNTH\nSceneTargets / DRS + CameraMotion + ObjectMotion\n+ V2JitterShader / DrsProjJitter + Smart MipBias"]
    P4["Путь 4: Полное отсутствие темпоральных данных\nBINE_INPUT_TIER_SYNTHESIZED_DRS (Spatial)\nFSR 1 (EASU+RCAS) / spatial_upscale.comp /\nSwapchainUpscale + CAS + SMAA + VBAO"]

    START --> Q1
    Q1 -->|"Да"| P1
    Q1 -->|"Нет"| Q2
    Q2 -->|"Да"| P2
    Q2 -->|"Нет"| Q3
    Q3 -->|"Да"| P3
    Q3 -->|"Нет"| P4
```

### 1.1. Сравнительная таблица 4 путей интеграции

| Характеристика | Путь 1: Штатный апскейлер | Путь 2: Только TAA | Путь 3: Частичные данные / Гибрид | Путь 4: Ноль темпоральных данных |
|---|---|---|---|---|
| **Уровень ABI (`include/bine/frame_plugin.h`)** | `BINE_INPUT_TIER_NATIVE_UPSCALER` | `BINE_INPUT_TIER_TAA_REPLACE` | `BINE_INPUT_TIER_PARTIAL_SYNTH` (и темпоральный `SYNTHESIZED_DRS`) | `BINE_INPUT_TIER_SYNTHESIZED_DRS` (пространственный режим) |
| **Что даёт сама игра** | Цвет, Глубина, MV, Jitter, Exposure, Reactive Mask | Цвет, Глубина, MV, Jitter (в разрешении 1:1 со сценой) | Цвет + Глубина + UBO камеры (нет MV и/или Jitter) | Только цвет (либо глубина без извлекаемых матриц камеры) |
| **Что синтезирует `bine`** | Ничего (`EXACT`-привязки) | Опциональный Halton-джиттер, линейный мост LDR↔HDR, перенаправление UI | Камерные MV (`camera_motion.comp` / `camera_mv.comp`), объектные MV, Halton(2,3) jitter, reactive mask, smart mip bias | DRS-сжатие вьюпорта или виртуальный swapchain + пространственное ядро без шлейфов |
| **Эталонная игра / модуль** | ПК-игры с FSR/DLSS/XeSS (`frame_contract.cpp`) | *inFAMOUS: Second Son* (`gpu/upscale/inf_taa_fsr.cpp`) и ПК-проходы `"taa"` | *Bloodborne* (`gpu/upscale/`) и *Metaphor: ReFantazio* (`layers/shader_mods/`) | Классические 2D/3D игры без буфера скорости (`RecordEasu`, `spatial_upscale.comp`, `swapchain_upscale.cpp`) |
| **Защитный откат** | `BINE_FRAME_EVAL_FALLBACK_NATIVE` запускает родной проход | Откат на родной draw TAA | `FALLBACK_NATIVE` или вето `DrsViewport::Verdict` | Вето `DrsViewport::Verdict` (`BINE_DRS_UNRESOLVED_VETO=1`) или натив 1:1 |

### 1.2. Встроенные бэкенды ядра и внешние `0BSD` C99-плагины

Архитектура `bine` чётко разделяет встроенные апскейлеры ядра (`gpu/upscale/`, `LGPL-3.0-or-later`) и внешние C99-плагины (`0BSD`-заголовки в `include/bine/`):

```text
Встроенные бэкенды ядра (gpu/upscale/, экспортируются через include/bine/gpu_upscale_abi.h)
  ├─ TemporalUpscaler          (gpu/upscale/vk_temporal_upscaler.h) — Portable Vulkan FSR 3.1 + Native AA / TAA / FSR 1 EASU
  ├─ BineCore::Upscale::Fsr4Upscaler (gpu/upscale/vk_fsr4.h)        — граф модели INT8/DOT4 (фоновая компиляция)
  ├─ Fsr411::Upscaler          (gpu/upscale/fsr411/fsr411.h)        — 29-проходный Vulkan-реплей FSR 4.1.1 (FP8, INT8, INT8-Lite)
  ├─ BineCore::Upscale::FsrAmd (gpu/upscale/vk_fsr_amd.h)           — нативный мост AMD FSR 4 DLL на RDNA4
  └─ BineCore::Upscale::Dlss   (gpu/upscale/vk_dlss.h)              — динамический мост DLSS Super Resolution и FG (gpu/dlss_bridge/)

Внешние C99-плагины (ПК-слой и внешние хосты, без правки LGPL-ядра)
  ├─ include/bine/frame_plugin.h         -> BineFramePluginGetVtable()   (libbine_upscaler.so, libbine_rt_denoiser.so, внешние плагины)
  └─ include/bine/upscaler_backend_abi.h -> bine_upscaler_backend_get_v1() (libbine_upscaler_fsr3.so, FSR 4, XeSS, кастомные .so/.dll)
```

> **Сторонние и вендорские бэкенды (XeSS, закрытые SDK):** сторонние темпоральные апскейлеры (например, Intel XeSS) подключаются как внешние динамические библиотеки через чистый C99-контракт `bine_upscaler_backend_get_v1` (`include/bine/upscaler_backend_abi.h`) или `BineFramePluginGetVtable` (`include/bine/frame_plugin.h`). Благодаря лицензии `0BSD` на заголовки `bine-sdk`, подключение таких плагинов не требует модификации или перелинковки `LGPL-3.0-or-later` бинарников ядра.

---

## 2. Путь 1: В игре уже есть штатный темпоральный апскейлер (`BINE_INPUT_TIER_NATIVE_UPSCALER`)

Когда ПК-игра уже содержит встроенный темпоральный апскейлер (FSR 2/3, DLSS через трансляционные обёртки, XeSS или движковый compute-TAAU), сам движок рендерит 3D-сцену в `render_w × render_h`, накладывает субпиксельный джиттер проекции, пишет точные векторы движения (включая скиннинг, частицы и шейдерную анимацию), а интерфейс рисует после апскейла в `display_w × display_h`.

1. **Вендор-нейтральное структурное обнаружение (`layers/shader_mods/shader_roles.cpp`, `layers/shader_mods/shader_frames.cpp`):**
   - `shader_roles.cpp` выделяет роли `compute_upscaler` (2D compute-шейдер, не являющийся SPD-пирамидой мипов, читающий `>= 3` 2D-образов или выполняющий gather/clamp-ядро с записью в 2D storage image) и `upscaler` (полноэкранный фрагментный проход без блендинга с `>= 3` `OpImageGather` и neighborhood clamp).
   - `shader_frames.cpp` подтверждает точку врезки при росте разрешения цели относительно активной 3D-сцены (`extent >= 1.12 * scene`) до начала `ui_2d`. Хэши конкретных вендорских шейдеров не используются.
2. **Точное (`EXACT`) извлечение каналов (`layers/shader_mods/frame_contract.cpp`):**
   - Разрешает привязанные `VkImageView` через обычные `VkDescriptorSet`, `vkUpdateDescriptorSetWithTemplate*`, `DescriptorBufferTracker` (`VK_EXT_descriptor_buffer`), отсортированные массивы `VK_EXT_descriptor_indexing` и `DrsHeap` (`VK_EXT_descriptor_heap`).
   - Заполняет `color_unresolved`, `depth`, `motion_vectors`, `jitter`, `exposure`, `reactive_mask`, `transparency_compose_mask` и `output_color` с меткой качества `EXACT`.
3. **Подавление родного прохода без вмешательства в рендер (`FramePipeline::Intercept`):**
   - В режиме `plugin_mode=replace` `FramePipeline::Intercept` (`layers/shader_mods/frame_intercept.cpp`) вызывает `FramePipeline::Evaluate` (`layers/shader_mods/frame_plugin_host.cpp`) и передаёт управление `BineFramePluginVtable::dispatch_upscaler`.
   - Сжатие вьюпортов DRS и переписывание SPIR-V не требуются: граф разрешений игры уже разделён.
   - При любом несовпадении форматов или размеров до записи первого барьера возвращается `BINE_FRAME_EVAL_FALLBACK_NATIVE`, и штатный апскейлер игры отрабатывает без изменений.

---

## 3. Путь 2: Игры только с TAA без апскейлера (`BINE_INPUT_TIER_TAA_REPLACE`)

Многие игры консольного поколения и ПК рендерят сцену в едином внутреннем разрешении и применяют темпоральное сглаживание (TAA) без выделенного апскейлера. Поскольку для TAA игра уже подготовила цвет, глубину, буфер скоростей и джиттер камеры, перехват прохода TAA позволяет заменить устаревшее сглаживание современным темпоральным апскейлером.

### 3.1. Эталонная реализация на PS4: *inFAMOUS: Second Son* (`Vulkan::InfTaaFsr`)

Модуль `Vulkan::InfTaaFsr` (`gpu/upscale/inf_taa_fsr.h`, `gpu/upscale/inf_taa_fsr.cpp` в `bine-ps4`) заменяет фрагментный TAA-резолв *inFAMOUS: Second Son* на **FSR 3.1** (`BB_INF_TAA_FSR=1`) либо на 29-проходный нейросетевой апскейлер **FSR 4.1.1** `Fsr411::Upscaler` (`BB_INF_TAA_FSR=4` / `BB_INF_TAA_FSR_KIND=fsr4lite`), масштабируя рендер 720p/540p в чистые `1920×1080`:

1. **Захват reversed-Z глубины на G-buffer (`InfTaaFsr::OnGBuffer`):** на проходе G-buffer (5+ цветовых таргетов) `OnGBuffer` запоминает `ImageId` буфера глубины `D32S8` (reversed-Z: `0.0` на бесконечности) и завершает перенаправление UI прошлого кадра до переиспользования гостевых адресов.
2. **Перехват draw TAA и конверсия MV / цветовых пространств (`IsTaaResolve`, `OnTaaDraw`):**
   - При обнаружении пиксельного шейдера TAA игры (`InfTaaFsr::IsTaaResolve(ps_hash)`) метод `InfTaaFsr::OnTaaDraw` отменяет родной фрагментный draw и записывает compute-апскейлер.
   - Переводит игровые `RG16F` векторы скорости из UV-смещений `(current - previous)` в пиксельные смещения `(previous - current)` рендер-разрешения.
   - Для `Fsr411::Upscaler` (работающего в `RGBA16F`) декодирует тонмапленный `RGBA8` LDR-цвет в линейное пространство перед `RecordFsr4` и кодирует результат обратно через `gpu/upscale/shaders/inf_taa_fsr_store.comp`.
3. **Извлечение 2-фазного джиттера камеры или инъекция Halton(2,3) (`ObserveCameraMatrix`, `BB_INF_TAA_JITTER`):**
   - В режиме `BB_INF_TAA_JITTER=game` (режим `5`) `InfTaaFsr::ObserveCameraMatrix` анализирует 240-байтный UBO камеры (первые 16 `float` — объединённая матрица view-projection), вычисляет экранный сдвиг между двумя чередующимися фазами проекции игры и синхронно продвигает фазу через `AdvanceGameJitter` без дополнительного сдвига геометрии.
   - В режиме `BB_INF_TAA_JITTER=1` Stage A применяет многофазный субпиксельный вьюпорт-сдвиг Halton(2,3) ко всем геометрическим draw сцены (включая инстансированные MVP-шейдеры, не читающие общий UBO камеры) и передаёт точный `jitter_phase` пакета в `OnTaaDraw`.
4. **Перенаправление последующих проходов UI (`RedirectColor`, `RedirectDepth`, `RedirectSampled`):**
   - Поскольку *inFAMOUS* рисует интерфейс прямо поверх выходного таргета TAA в рендер-разрешении перед финальным выводом, `InfTaaFsr` выделяет хостовый буфер `ui_image` выходного размера (`1920×1080`) и прозрачно перенаправляет туда последующие привязки цвета (`RedirectColor`), глубины (`RedirectDepth`) и сэмплирования (`RedirectSampled`) с масштабированием вьюпортов вплоть до `OnDisplayPassDrawn()`.

### 3.2. Перехват TAA в ПК-слое и `TemporalUpscaler::RecordTaa`

- **ПК-слой (`BINE_INPUT_TIER_TAA_REPLACE` и `BINE_FRAME_ROLE_TAA`):** `layers/shader_mods/shader_roles.cpp` классифицирует проходы `"taa"` (`extent ≈ scene`, 3–6 2D-входов, выборки истории и `clamps`, `<= 8` циклов). Плагин с ролью `BINE_FRAME_ROLE_TAA` может заменить сглаживание в масштабе 1:1 (`DLAA` / `FSR Native AA`), либо в паре с `scale_mode=drs_viewport` и `libbine_upscaler.so` сжать 3D-рендер и входы TAA до `(render_w, render_h)` и выполнить полноценный апскейл до `(display_w, display_h)` перед `ui_2d`.
- **Нативное темпоральное сглаживание ядра (`TemporalUpscaler::RecordTaa`):** реализовано в `gpu/upscale/vk_temporal_upscaler.cpp` (`gpu/upscale/shaders/taa.comp`) для режима 1:1 без изменения разрешения.

---

## 4. Путь 3: Частичные данные и гибридная реконструкция (`BINE_INPUT_TIER_PARTIAL_SYNTH` и `gpu/upscale/`)

Движки, созданные до эпохи темпоральных апскейлеров — такие как *Bloodborne* на PS4 или *Metaphor: ReFantazio* на ПК (DX11) — имеют буфер глубины и константный буфер камеры, **но не генерируют ни векторов движения, ни субпиксельного джиттера**. `bine` синтезирует все недостающие сигналы на GPU без модификации кода игры.

```mermaid
flowchart LR
    subgraph SCENE["1. Рендер сцены в сниженном разрешении"]
        PROXY["SceneTargets (vk_scene_resolution.cpp)\nПрокси render_w x render_h <-> 1920x1080 гостя\ndepth_resample.frag при Runtime::Transit"]
        OBJ["ObjectMotion (vk_object_motion.cpp)\nPrepareDraw / PrepareInstancedDraw\nНеджиттеренный RG16F через spirv_motion.cpp"]
        JIT["V2JitterShader (v2_jitter_shader.cpp)\n64-битный BDA BufferAddress()\ngl_Position.xy += ndc * w ПОСЛЕ ObjectMotion"]
        MIP["Smart MipBias (upscaler_hints.cpp)\nSceneMipBias() = log2(render/out) - 1.0\nResourceAppliesSceneMipBias (только 3D)"]
    end

    subgraph SYNTH["2. Синтез скоростей и реактивности"]
        CAM["CameraMotion (vk_camera_motion.cpp)\n864 Б OnConstants / V2 OnUniversalCamera\nCameraCut() + PrepareObjectMotion()"]
        COMP["camera_motion.comp\nРепроекция глубины + ObjectMotion::PrepareRead\nКомпозит пиксельной скорости"]
    end

    subgraph UP["3. Темпоральный апскейл и UI 1:1"]
        BACK["TemporalUpscaler / Fsr4Upscaler /\nFsr411::Upscaler / Dlss"]
        UI["Композиция UI 1:1 в разрешении вывода\n+ опциональный FrameGeneration"]
    end

    PROXY --> OBJ --> JIT
    MIP --> PROXY
    PROXY --> CAM
    OBJ -->|"PrepareRead()"| CAM --> COMP --> BACK --> UI
```

### 4.1. Инженерный разбор на реальном кейсе *Bloodborne* (`gpu/upscale/`)

1. **Когерентные прокси-буферы `SceneTargets` (`gpu/upscale/vk_scene_resolution.h`, `gpu/upscale/vk_scene_resolution.cpp`):**
   - Гостевые таргеты логически остаются `1920×1080`, чтобы дескрипторы и фиксированная пиксельная математика движка не ломались, тогда как 3D-растеризация идёт в хостовые прокси сниженного разрешения (`render_w × render_h`, например `640×400` на Steam Deck).
   - При любом обращении немодифицированного гостевого compute-шейдера, целочисленной загрузки, копирования или чтения CPU метод `Runtime::Transit` синхронизирует прокси и нативный образ (пересэмплируя глубину и трафарет через `gpu/upscale/shaders/depth_resample.frag`).
2. **`CameraMotion` и репроекция глубины (`gpu/upscale/vk_camera_motion.h`, `gpu/upscale/vk_camera_motion.cpp`, `gpu/upscale/v2_camera_tracker.h`):**
   - Извлекает матрицы камеры каждого кадра либо из 864-байтного константного буфера сцены *Bloodborne* (`CameraMotion::OnConstants`, размер переопределяется через `BB_CAMERA_UBO_SIZE`), либо универсальным трекером матриц транслятора V2 (`MotionPlan` → `CameraMotion::OnUniversalCamera` в `gpu/upscale/v2_camera_tracker.cpp`).
   - Детектирует склейки и телепорты камеры через `CameraCut()` для мгновенного сброса истории и запускает `gpu/upscale/shaders/camera_motion.comp`, репроецирующий пиксели глубины через `inv_view_proj` и `prev_view_proj`.
3. **Векторы движения динамических объектов (`ObjectMotion::PrepareRead` / `CameraMotion::PrepareObjectMotion`) (`gpu/upscale/vk_object_motion.h`, `gpu/upscale/vk_object_motion.cpp`, `gpu/upscale/motion_history.h`):**
   - Одна лишь камерная репроекция оставляет шлейфы за движущимися персонажами, боссами, взмахами оружия и колышущейся травой.
   - `ObjectMotion::PrepareDraw` сопоставляет динамические draw между соседними кадрами по вершинным/индексным потокам и базовым смещениям, а `ObjectMotion::PrepareInstancedDraw` (`BB_V2_INSTANCE_MOTION`, включён по умолчанию) хэширует матрицы отдельных инстансов, сохраняя привязку даже после переупаковки буфера culling-системой.
   - Генератор `gpu/shader/v2/spirv/spirv_motion.cpp` записывает неджиттеренные `cur_clip` и `prev_clip` во вложение объектных скоростей `RG16F`. Перед запуском `camera_motion.comp` метод `CameraMotion::PrepareObjectMotion` вызывает `ObjectMotion::PrepareRead`, переводя буфер в режим чтения для точного слияния объектных и камерных векторов.
4. **Инъекция субпиксельного джиттера (`Vulkan::V2JitterShader`) (`gpu/render/v2_jitter_shader.h`, `gpu/render/v2_jitter_shader.cpp`):**
   - Выделяет 64-битный BDA uniform-буфер (`V2JitterShader::BufferAddress()`), обновляемый на границах проходов методом `V2JitterShader::UpdatePassJitter` по расчёту `V2JitterShader::ComputeNdcJitter`.
   - Вершинные шейдеры V2 с ролями `Scene3D` и `Skybox` (`!clip_disabled`) читают `vec2 ndc` по BDA-адресу и сдвигают `gl_Position.xy += ndc * gl_Position.w` **строго после того**, как `spirv_motion.cpp` зафиксировал неджиттеренную позицию для `ObjectMotion`. Это исключает паразитное дрожание в векторах скорости и не меняет `stage_state_hash` между кадрами.
5. **Умное управление `mip_bias` (`TemporalUpscaler::SceneMipBias`, `UpscalerHints::SmartMipBias`):**
   - При рендере в `render_w < out_w` аппаратные производные (`dFdx`/`dFdy`) выбирают завышенные (размытые) уровни мип-пирамиды.
   - `TemporalUpscaler::SceneMipBias()` (`Motion::UpscalerMipBias` в `gpu/upscale/motion_history.h`) вычисляет $\text{bias} = \log_2(\text{render\_w} / \text{out\_w}) + \text{mip\_bias\_offset}$ (по умолчанию `mip_bias_offset = -1.0f`, настраивается через `BB_SCENE_MIP_BIAS_OFFSET`).
   - Глобальный отрицательный LOD bias испортил бы карты теней, пирамиды bloom/post-FX, 3D LUT и атласы UI. Поэтому `UpscalerHints::SmartMipBias()` (`gpu/upscale/upscaler_hints.cpp`, `BB_V2_SMART_MIP_BIAS`) через предикат `ResourceAppliesSceneMipBias` (`gpu/platforms/ps4/shader/v2/spirv/spirv.h`) включает смещение **только** для сэмплеров поверхностей 3D-сцены, оставляя тени, пост-обработку и интерфейс без муара и звона.
6. **Аналогичный гибридный синтез в ПК-слое (`layers/shader_mods/synthesized_upscale.cpp`):**
   - На DXVK/VKD3D/Vulkan повторяет ту же цепочку: сжатие проходов `DrsViewport` + поиск общего UBO камеры и проекционный/вьюпортный джиттер `DrsProjJitter::SubmitAndPatch` + репроекция глубины `camera_mv.comp` + объектные скорости `DrsSpirv::RewritePreRastObjectMv` / `RewriteFragObjectMv` + реактивная маска `DrsSpirv::RewriteFragReactiveMask` / `reactive_mask.comp` + избирательный отрицательный mip bias через `DrsHeap::MipBiasAddress` в `DrsSpirv::RewriteHeapTable` и `DrsSpirv::RewriteFragMipBias`.

---

## 5. Путь 4: Полное отсутствие темпоральных метаданных (нет TAA, нет MV, нет Jitter, нет матриц камеры)

Когда игра рендерит чистую 2D/изометрическую сцену, использует предвычисленную или ортографическую геометрию без буфера глубины и матриц камеры либо попадает в неразрешимую конфигурацию рендер-графа, любая попытка темпорального накопления приводит к артефактам и шлейфам. Для таких случаев Путь 4 использует честную пространственную реконструкцию и пост-сглаживание без буфера истории:

### 5.1. Пространственный апскейлинг и защитное вето

- **Встроенный FSR 1 ядра (`BINE_UPSCALER_KIND_FSR1` в `include/bine/gpu_upscale_abi.h`):**
  - Определяется через `TemporalUpscaler::IsSpatialKind` (`gpu/upscale/vk_temporal_upscaler.h`). Выполняет однокадровую адаптивную к граням пространственную реконструкцию (`TemporalUpscaler::RecordEasu`, шейдер `gpu/upscale/shaders/fsr1_easu.comp`) и контрастно-адаптивное повышение резкости (`TemporalUpscaler::ExtraSharpen`, шейдер `gpu/upscale/shaders/taa_sharpen.comp`).
  - Также применяется в `Vulkan::InfDisplayFsr1` (`gpu/platforms/ps4/render/inf_display_fsr1.h`, `gpu/platforms/ps4/render/inf_display_fsr1.cpp`) для двухпроходного EASU + RCAS масштабирования вывода без истории.
- **16-выборочный Catmull-Rom + RCAS в ПК-слое (`spatial_upscale.comp`):**
  - Внутри `libbine_upscaler.so` (`layers/shader_mods/plugins/upscaler/upscaler_plugin.cpp`) при отсутствии как игровых MV, так и матриц камеры (`spatial_only = (!use_game_motion && !has_camera)`) плагин автоматически отключает темпоральное накопление и запускает `layers/shader_mods/plugins/upscaler/shaders/spatial_upscale.comp` (16-выборочный бикубический фильтр Catmull-Rom с подавлением ореолов и встроенным RCAS).
- **Масштабирование виртуального Swapchain (`SwapchainUpscale`):**
  - Режим `scale_mode=swapchain_upscale` (`layers/shader_mods/swapchain_upscale.h`, `layers/shader_mods/swapchain_upscale.cpp`) выдаёт игре виртуальные буферы `render_w × render_h` и пространственно масштабирует готовый кадр в реальный `display_w × display_h` swapchain внутри `vkQueuePresentKHR`.
- **Защитное вето `DrsViewport::Verdict` (`BINE_DRS_UNRESOLVED_VETO=1`):**
  - При обнаружении неразрешимого разрыва цепочки MRT или форматов (`layers/shader_mods/drs_frame_verdict.cpp`) сжатие `drs_viewport` безопасно отключается с возвратом к нативному рендеру.

### 5.2. Контрастно-адаптивная резкость и пост-обработка

- **Финальный 5-точечный CAS (`layers/shader_mods/overlay_shaders/sharpness.comp`):** управляется через `BINE_SHARPNESS` (`sharpness=` в профиле или ползунком оверлея по `Insert`) и синхронизирован с `FramePipeline::ConsumeUpscalerSharpnessApplied`, исключая двойной шарпенинг после RCAS апскейлера.
- **3-проходное морфологическое сглаживание `BineCore::Upscale::Smaa`:** реализовано в `gpu/upscale/vk_smaa.h` и `gpu/upscale/vk_smaa.cpp` (`gpu/upscale/shaders/smaa.comp`: выделение граней → расчёт весов → смешивание окрестности) для устранения «лесенок» без темпоральной истории.
- **Экранное затенение `BineCore::Upscale::Vbao`:** реализовано в `gpu/upscale/vk_vbao.h` и `gpu/upscale/vk_vbao.cpp` (`gpu/upscale/shaders/vbao.comp`, `gpu/upscale/shaders/vbao_blur.comp`, `gpu/upscale/shaders/vbao_view.comp`) для улучшения контактного AO независимо от темпорального апскейла.

### 5.3. Оптический поток и оценка движения (точное поведение в коде)

В кодовой базе `bine` оптический поток имеет строго очерченную область применения:

1. **Оптический поток внутри Frame Generation (`of_v5.comp`):** шейдер `gpu/upscale/shaders/ffx/of_v5.comp` (регистрируемый через `FfxShaders::Install` для `EffectOpticalflow = 19` в `gpu/upscale/ffx_shaders.cpp`) оценивает крупноблочное движение **исключительно** внутри генератора промежуточных кадров `BineCore::Upscale::FrameGeneration` (`gpu/upscale/vk_frame_generation.cpp`) для интерполятора `gpu/upscale/shaders/ffx/fi_interpolation.comp`. Он управляется переменной `BB_FG_OPTICAL_FLOW` и отключается флагом `FFX_VK_PORTABLE_CONTEXT_NO_OPTICAL_FLOW` при `BB_FG_OPTICAL_FLOW=0`; для синтеза попиксельных векторов движения супер-разрешения блочный оптический поток не используется во избежание субпиксельного мерцания.
2. **Канал оптического потока в C99 Plugin ABI (`BINE_FRAME_CHANNEL_OPTICAL_FLOW_HINT`):** для внешних C99-плагинов оценки движения и генерации кадров при отсутствии движковых MV заголовок `include/bine/frame_plugin.h` (и `include/bine/frame_pipeline_sdk.h`) предоставляет канал `BINE_FRAME_CHANNEL_OPTICAL_FLOW_HINT` и поле `BineFrameGenInputs::optical_flow_hint` (в паре с `optical_flow_enabled` в `layers/shader_mods/frame_plugin_host.cpp`).
