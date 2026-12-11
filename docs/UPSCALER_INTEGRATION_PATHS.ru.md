# Пути интеграции апскейлеров в `bine` и `VkLayer_bine_shader_mods`

> **English version:** [UPSCALER_INTEGRATION_PATHS.md](UPSCALER_INTEGRATION_PATHS.md)
> **Связанные документы:** [PC_VULKAN_LAYER.ru.md](PC_VULKAN_LAYER.ru.md) · [FRAME_PIPELINE_AND_PLUGIN_API.ru.md](FRAME_PIPELINE_AND_PLUGIN_API.ru.md)

Фронтенды `bine` и ПК-слой Vulkan (`VkLayer_bine_shader_mods` для Vulkan, DXVK и VKD3D-Proton) могут использовать как готовые темпоральные данные игры, так и обычные проходы 3D-рендера. Четыре пути интеграции соответствуют сценариям `BineFrameInputTier` из `include/bine/frame_plugin.h`.

---

## 1. Архитектурная матрица 4 путей интеграции апскейлеров

```mermaid
flowchart TD
    START["Анализ графа рендера кадра\n(Размеры проходов, вложения, роли SPIR-V и UBO)"]
    Q1{"Есть штатный темпоральный апскейлер?\n(DLSS / FSR / XeSS / TAAU\nextent >= 1.12 * scene)"}
    Q2{"Есть штатный проход TAA?\n(Цвет + глубина + MV + джиттер\nв масштабе 1:1 со сценой)"}
    Q3{"Игра уже передаёт часть данных для репроекции?\n(например, часть векторов движения)"}
    Q4{"Доступны глубина 3D-сцены и матрицы проекции?\nDRS прошёл проверку?"}

    P1["Путь 1: Замена штатного апскейлера (в планах)"]
    P2["Путь 2: Перехват входных данных TAA"]
    P3["Путь 3: Повторное использование данных и синтез недостающих"]
    P4["Путь 4: Полный синтез по данным 3D-рендера"]
    TEMP["Темпоральный апскейл\nFSR 3.1 / FSR 4 / DLSS"]
    SAFE["Защитный режим\nПространственный апскейл или нативный рендер"]

    START --> Q1
    Q1 -->|"Да"| P1
    Q1 -->|"Нет"| Q2
    Q2 -->|"Да"| P2 --> TEMP
    Q2 -->|"Нет"| Q3
    Q3 -->|"Да"| P3 --> TEMP
    Q3 -->|"Нет"| Q4
    Q4 -->|"Да"| P4 --> TEMP
    Q4 -->|"Нет"| SAFE
```

### 1.1. Сравнительная таблица 4 путей интеграции

| Путь | Что предоставляет игра | Что делает `bine` | Результат |
|---|---|---|---|
| **1. Штатный апскейлер** (`BINE_INPUT_TIER_NATIVE_UPSCALER`) | Встроенный темпоральный FSR, DLSS или XeSS | Подмена штатного апскейлера | В [дорожной карте](../README.ru.md#дорожная-карта) |
| **2. TAA** (`BINE_INPUT_TIER_TAA_REPLACE`) | TAA с глубиной, векторами движения (MV) и джиттером | Перехватывает и преобразует входные данные TAA | FSR 3.1 / FSR 4 / DLSS |
| **3. Частичные данные** (`BINE_INPUT_TIER_PARTIAL_SYNTH`) | Например, глубина и доступные матрицы камеры либо неполные MV, без полноценного TAA | Переиспользует готовые данные и синтезирует недостающие | FSR 3.1 / FSR 4 / DLSS |
| **4. Полный синтез** (`BINE_INPUT_TIER_SYNTHESIZED_DRS`) | Обычный 3D-рендер с FXAA, SMAA или без сглаживания. Штатного апскейлера, TAA, MV и джиттера нет. | Анализирует и инструментирует шейдеры, извлекает матрицы камеры и данные геометрии, захватывает глубину, добавляет джиттер и строит камерные и объектные MV и реактивную маску | FSR 3.1 / FSR 4 / DLSS. Крайний защитный вариант при отсутствии пригодной 3D-глубины или проекции — FSR 1 либо Catmull-Rom + RCAS. При вето DRS возвращается нативный рендер. |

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
  ├─ include/bine/frame_plugin.h         -> BineFramePluginGetVtable()   (libbine_upscaler.so, внешние плагины)
  └─ include/bine/upscaler_backend_abi.h -> bine_upscaler_backend_get_v1() (libbine_upscaler_fsr3.so, FSR 4, XeSS, кастомные .so/.dll)
```

> **Сторонние и вендорские бэкенды (XeSS, закрытые SDK):** сторонние темпоральные апскейлеры (например, Intel XeSS) подключаются как внешние динамические библиотеки через чистый C99-контракт `bine_upscaler_backend_get_v1` (`include/bine/upscaler_backend_abi.h`) или `BineFramePluginGetVtable` (`include/bine/frame_plugin.h`). Благодаря лицензии `0BSD` на заголовки `bine-sdk`, подключение таких плагинов не требует модификации или перелинковки `LGPL-3.0-or-later` бинарников ядра.

---

## 2. Путь 1: В игре уже есть штатный темпоральный апскейлер (`BINE_INPUT_TIER_NATIVE_UPSCALER`)

Замена штатного апскейлера описана в [дорожной карте](../README.ru.md#дорожная-карта).

---

## 3. Путь 2: Игры только с TAA без апскейлера (`BINE_INPUT_TIER_TAA_REPLACE`)

Многие игры консольного поколения и ПК рендерят сцену в едином внутреннем разрешении и применяют темпоральное сглаживание (TAA) без выделенного апскейлера. Поскольку для TAA игра уже подготовила цвет, глубину, буфер скоростей и джиттер камеры, перехват прохода TAA позволяет заменить устаревшее сглаживание современным темпоральным апскейлером.

### 3.1. Эталонная реализация на PS4: *inFAMOUS: Second Son* (`Vulkan::InfTaaFsr`)

Модуль `Vulkan::InfTaaFsr` (`gpu/upscale/inf_taa_fsr.h`, `gpu/upscale/inf_taa_fsr.cpp` в `bine-ps4`) заменяет фрагментный TAA-резолв *inFAMOUS: Second Son* на **FSR 3.1** (`BB_INF_TAA_FSR=1`) либо на 29-проходный нейросетевой апскейлер **FSR 4.1.1** `Fsr411::Upscaler` (`BB_INF_TAA_FSR=4` / `BB_INF_TAA_FSR_KIND=fsr4lite`), масштабируя рендер 720p/540p в чистые `1920×1080`:

1. **Захват reversed-Z глубины на G-buffer (`InfTaaFsr::OnGBuffer`):** на проходе G-buffer (5+ цветовых таргетов) `OnGBuffer` запоминает `ImageId` буфера глубины `D32S8` (reversed-Z: `0.0` на бесконечности) и завершает перенаправление UI прошлого кадра до переиспользования гостевых адресов.
2. **Перехват draw TAA и конверсия MV / цветовых пространств (`IsTaaResolve`, `OnTaaDraw`):**
   - При обнаружении пиксельного шейдера TAA игры (`InfTaaFsr::IsTaaResolve(ps_hash)`) метод `InfTaaFsr::OnTaaDraw` отменяет родной фрагментный draw и записывает compute-апскейлер.
   - Переводит игровые `RG16F` векторы скорости из UV-смещений `(current - previous)` в пиксельные смещения `(previous - current)` рендер-разрешения.
   - Для `Fsr411::Upscaler` (работающего в `RGBA16F`) декодирует тонмапленный `RGBA8` LDR-цвет в линейное пространство перед `RecordFsr4` и кодирует результат обратно через `gpu/upscale/shaders/inf_taa_fsr_store.comp` во фронтенде `bine-ps4`.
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

Движок может предоставлять часть входных данных для репроекции, например глубину и доступные матрицы камеры или неполный буфер скоростей, без полноценного TAA. `bine` переиспользует доступные данные и достраивает остальные. Ниже показаны общие компоненты синтеза на примерах Пути 4 — *Bloodborne* и *Metaphor: ReFantazio*.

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
4. **Инъекция субпиксельного джиттера (`Vulkan::V2JitterShader`) (`gpu/render/v2_jitter_shader.h`, `gpu/render/v2_jitter_shader.cpp` во фронтенде `bine-ps4`):**
   - Выделяет 64-битный BDA uniform-буфер (`V2JitterShader::BufferAddress()`), обновляемый на границах проходов методом `V2JitterShader::UpdatePassJitter` по расчёту `V2JitterShader::ComputeNdcJitter`.
   - Вершинные шейдеры V2 с ролями `Scene3D` и `Skybox` (`!clip_disabled`) читают `vec2 ndc` по BDA-адресу и сдвигают `gl_Position.xy += ndc * gl_Position.w` **строго после того**, как `spirv_motion.cpp` зафиксировал неджиттеренную позицию для `ObjectMotion`. Это исключает паразитное дрожание в векторах скорости и не меняет `stage_state_hash` между кадрами.
5. **Умное управление `mip_bias` (`TemporalUpscaler::SceneMipBias`, `UpscalerHints::SmartMipBias`):**
   - При рендере в `render_w < out_w` аппаратные производные (`dFdx`/`dFdy`) выбирают завышенные (размытые) уровни мип-пирамиды.
   - `TemporalUpscaler::SceneMipBias()` (`Motion::UpscalerMipBias` в `gpu/upscale/motion_history.h`) вычисляет $\text{bias} = \log_2(\text{render\_w} / \text{out\_w}) + \text{mip\_bias\_offset}$ (по умолчанию `mip_bias_offset = -1.0f`, настраивается через `BB_SCENE_MIP_BIAS_OFFSET`).
   - Глобальный отрицательный LOD bias испортил бы карты теней, пирамиды bloom/post-FX, 3D LUT и атласы UI. Поэтому `UpscalerHints::SmartMipBias()` (`gpu/upscale/upscaler_hints.cpp`, `BB_V2_SMART_MIP_BIAS`) через предикат `ResourceAppliesSceneMipBias` (`gpu/platforms/ps4/shader/v2/spirv/spirv.h` во фронтенде `bine-ps4`) включает смещение **только** для сэмплеров поверхностей 3D-сцены, оставляя тени, пост-обработку и интерфейс без муара и звона.
6. **Аналогичный гибридный синтез в ПК-слое (`layers/shader_mods/synthesized_upscale.cpp`):**
   - На DXVK/VKD3D/Vulkan повторяет ту же цепочку: сжатие проходов `DrsViewport` + поиск общего UBO камеры и проекционный/вьюпортный джиттер `DrsProjJitter::SubmitAndPatch` + репроекция глубины `camera_mv.comp` + объектные скорости `DrsSpirv::RewritePreRastObjectMv` / `RewriteFragObjectMv` + реактивная маска `DrsSpirv::RewriteFragReactiveMask` / `reactive_mask.comp` + избирательный отрицательный mip bias через `DrsHeap::MipBiasAddress` в `DrsSpirv::RewriteHeapTable` и `DrsSpirv::RewriteFragMipBias`.

---

## 5. Путь 4. Полный синтез темпоральных данных из 3D-рендера

*Bloodborne* и *Metaphor: ReFantazio* показывают, как `bine` добавляет темпоральный апскейл в 3D-игры без штатного апскейлера, TAA, векторов движения и джиттера. undefined геометрию и пишет глубину. Транслятор `v2` и инструментация SPIR-V в ПК-слое строят необходимые входные данные по этим проходам.

1. Анализ вершинных шейдеров и привязок константных буферов (CBV/UBO) выявляет матрицы вида и проекции камеры, а также преобразования объектов. `bine` захватывает цвет и глубину 3D-сцены до отрисовки интерфейса.
2. `V2JitterShader` во фронтенде и `DrsProjJitter` (`layers/shader_mods/drs_proj_jitter.cpp`) в ПК-слое добавляют субпиксельный джиттер проекции, сохраняя исходные преобразования для расчёта скоростей.
3. `CameraMotion` или `camera_mv.comp` репроецирует глубину с матрицами текущего и предыдущего кадров. `ObjectMotion` или инструментация SPIR-V в ПК-слое добавляет векторы движения отдельных объектов.
4. Апскейлер строит реактивную маску по цвету сцены, а ПК-слой также может учитывать альфа-смешивание прозрачных проходов до отрисовки интерфейса. Цвет, глубина, джиттер, скорости и реактивная маска подаются в темпоральный апскейлер FSR 3.1 или FSR 4. DLSS доступен через мост ядра на поддерживаемых конфигурациях и получает входы согласно своему интерфейсу. ПК-слой поставляет плагин FSR 3.1 и может загружать совместимый внешний бэкенд.

### 5.1. Пространственный апскейл как крайняя мера и защитное вето

Пространственный режим служит последней мерой для сцен без пригодной 3D-глубины или восстанавливаемой проекции, например для чисто двумерных и изометрических игр с отрисовкой спрайтов. Если `DrsViewport::Verdict` запрещает DRS, слой отключает сжатие области рендера и возвращается к нативному разрешению. Отдельно настроенный `SwapchainUpscale` может масштабировать готовый кадр пространственным фильтром. Одного отсутствия TAA, MV и джиттера в 3D-игре для перехода на пространственный режим недостаточно.

- **Встроенный FSR 1 ядра (`BINE_UPSCALER_KIND_FSR1` в `include/bine/gpu_upscale_abi.h`):**
  - Определяется через `TemporalUpscaler::IsSpatialKind` (`gpu/upscale/vk_temporal_upscaler.h`). Выполняет однокадровую адаптивную к граням пространственную реконструкцию (`TemporalUpscaler::RecordEasu`, шейдер `gpu/upscale/shaders/fsr1_easu.comp`) и контрастно-адаптивное повышение резкости (`TemporalUpscaler::ExtraSharpen`, шейдер `gpu/upscale/shaders/taa_sharpen.comp`).
  - Также применяется в `Vulkan::InfDisplayFsr1` (`gpu/platforms/ps4/render/inf_display_fsr1.h`, `gpu/platforms/ps4/render/inf_display_fsr1.cpp` во фронтенде `bine-ps4`) для двухпроходного EASU + RCAS масштабирования вывода без истории.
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
