# Слой модов шейдеров `VK_LAYER_BINE_shader_mods`

Один слой Vulkan для всех фронтендов, которые отдают драйверу SPIR-V: DXVK (D3D8–11),
vkd3d-proton (D3D12) и собственный PS4-путь bine. Слой не патчит игру и фронтенд: он видит
шейдерные модули и pipeline, которые те создают. Сборка — `layers/shader_mods/build.sh`,
исходники — рядом с этим файлом.

## Переменные

| Переменная | Что делает |
|---|---|
| `BINE_SHADER_DUMP=dir` | выгружает каждый SPIR-V один раз: `dir/<имя>.spv`, при отсутствии имени — `dir/<hash>.spv` (XXH3-64) |
| `BINE_SHADER_MODS=dir` | если есть `dir/<имя>.spv` или `dir/<hash>.spv`, модуль заменяется этим файлом |
| `BINE_SHADER_MODS_RELOAD=1` | изменённые файлы модов подхватываются на ходу (pipeline пересоздаётся) |
| `BINE_SHADER_MODS_VERBOSE=1` | первые pipeline и их стадии — как их видит слой (диагностика) |
| `BINE_SHADER_MODS_LOG=file` | сообщения слоя в файл (Wine может не передать stderr игры) |
| `BINE_SHADER_CATALOG=file.jsonl` | каталог: строка на шейдерный модуль и строка на pipeline (см. ниже) |
| `BINE_SHADER_FRAMES=N[:K]` | записывает K кадров (по умолчанию 1), начиная с N-го `vkQueuePresentKHR`: строки `frame_pass`, `frame_pipeline`, `frame_dispatch` в файл `BINE_SHADER_CATALOG`; без плагина и без `BINE_SHADER_CATALOG` окно выключается |
| `BINE_SHADER_FRAMES_SWAPCHAIN=last` | только для headless-теста: без swapchain последний проход считается финальным, кадр закрывается на `vkQueueSubmit` |
| `BINE_DESC_BUFFER_STATS=1` | диагностика `VK_EXT_descriptor_buffer`: счётчики get/bind/offsets/push и причины промахов `DescriptorBufferImages` в stderr (или `BINE_SHADER_MODS_LOG`) в конце окна захвата или при destroy — итоговая строка плюс до 4 сэмплов push/mutable; по умолчанию выключено |
| `BINE_FRAME_PIPELINE_PLUGIN=/path/plugin.so` | внешний плагин кадра: контракт на каждый распознанный проход, подмена `vkCmdDispatch`/`vkCmdDraw*` (см. `docs/FRAME_PIPELINE_AND_PLUGIN_API.md`) |
| `BINE_FRAME_PLUGIN_MODE=replace\|observe\|off` | `replace` (по умолчанию при заданном плагине) подавляет оригинальный проход после `EXECUTED`; `observe` только показывает контракт (плагин не должен писать команды — слой их не отменяет); `off` не грузит плагин; неизвестное значение — `off` с предупреждением |
| `BINE_FRAME_INTERCEPT_ROLES=denoiser,taa,...` | сузить роли, которые плагин перехватывает (по умолчанию — роли из его caps) |
| `BINE_FRAME_SCENARIO_HINT=translator\|upscaler\|taa\|synthesized` | принудительный сценарий кадра для стенда |
| `BINE_FRAME_CAMERA_META=file` | метаданные транслятора (jitter, матрицы, dt, near/far, flags); делает jitter/камеру `EXACT` |
| `BINE_UPSCALER_ROLE=synthesized\|layer\|on` | включает Scenario 4 (split-resolution) без `scenario=`-ключа профиля |
| `BINE_SCALE_MODE=native_split\|drs_viewport\|swapchain_upscale` | режим снижения внутреннего разрешения Scenario 4: `native_split` (по умолчанию, игра сама рендерит 3D в `render_w×render_h`), `drs_viewport` (сжатие viewport/scissor/renderArea + SPIR-V UV/QuerySize rewrite до `ui_2d` при полноразмерных `VkImage`), `swapchain_upscale` (виртуальный swapchain `render_w×render_h` с апскейлом в `vkQueuePresentKHR`) |
| `BINE_RENDER_SCALE=0.25..1.0` | коэффициент масштаба `render_w = even(round(display_w * scale))`, `render_h = even(round(display_h * scale))` (явный `BINE_RENDER_RESOLUTION=WxH` имеет приоритет) |
| `BINE_RENDER_RESOLUTION=WxH`, `BINE_DISPLAY_RESOLUTION=WxH` | переопределяют render/display extents Scenario 4 |
| `BINE_UPSCALER_UI_BYPASS=0` | разрешает апскейлеру взять и `ui_2d`/финальный проход (по умолчанию UI не трогается) |
| `BINE_UPSCALER_JITTER_MODE=viewport` | слой передаёт предложенную Halton-последовательность (контракт `jitter_quality=ESTIMATED`; projection/viewport игры не меняются) |
| `BINE_CAMERA_UBO=set:binding:offset` | ключ UBO камеры; без него слой ищет 4×4 view/proj в привязанных UBO |
| `BINE_UPSCALER_HINTS=skinning,cel_shading` | поднимает `SKINNING_HINT`/`CEL_SHADING_HINT` в контракте |
| `BINE_UPSCALER_BACKEND=/path/lib.so` | внешний апскейлер-бэкенд через открытый ABI `upscaler_backend_abi.h` |
| `BINE_FSR_REACTIVE=0` | отключает реактивную маску, которую строит слой из шейдеров сцены (профиль `fsr_reactive`) |
| `BINE_FSR_REACTIVE_SPLIT=0` | возвращает прежние правила реактивной маски (профиль `fsr_reactive_split`). По умолчанию статичный alpha-test сохраняет историю, alpha-blend получает меньший вес, скиннинг без векторов движения костей получает защиту от шлейфов |
| `BINE_FSR4_ASSETS_DIR=dir` | каталог ресурсов внешнего бэкенда (передаётся в `init` и `dispatch`) |
| `DISABLE_BINE_MODS=1` / `BINE_SHADER_MODS_LAYER_DISABLE=1` | слой выключается целиком, включая implicit-манифест |
| `BINE_MODS_CONFIG_DIR=dir` | каталог профилей вместо `$XDG_CONFIG_HOME/bine/games` / `~/.config/bine/games` |

`BINE_SHADER_DUMP` и `BINE_SHADER_MODS` должны быть **разными** каталогами: выгрузка пишет
оригинал по тому же имени, по которому ищется мод.

## Zero launch options: implicit layer и профили

`VkLayer_bine_implicit.json` (и `.x86.json` для 32 бит) — тот же слой без обязательных
переменных окружения; сборка кладёт эти манифесты в подкаталог `out/layers/implicit/` (явные
`VkLayer_bine_shader_mods*.json` остаются в `out/layers/`). Так один путь поиска загрузчика
никогда не видит оба манифеста и слой не вставляется дважды. Новый загрузчик подхватывает
манифесты из `VK_ADD_IMPLICIT_LAYER_PATH=$PWD/out/layers/implicit`, старый — из системного
каталога implicit-слоёв. Без профиля и без `BINE_*` слой работает как passthrough: горячие
`vkCmdDraw*`, `vkCmdDispatch*`, `vkUpdateDescriptorSets`, `vkBind*` отдаются следующему
слою/драйверу напрямую, плагин не грузится, каталог и кадры не пишутся. `DISABLE_BINE_MODS=1`
выключает слой даже при наличии профиля.

Профиль — `key=value` (`#` — комментарий) в `$BINE_MODS_CONFIG_DIR`, иначе
`$XDG_CONFIG_HOME/bine/games`, иначе `$HOME/.config/bine/games`. Ищется
`steam_<SteamAppId|SteamGameId>.conf`, затем `exe_<basename>.conf` (для `wine*`/`proton*`/
`preloader*` — ещё и basename `argv[0]` из `/proc/self/cmdline`, без путей). Ключи: `enabled`,
`plugin`, `plugin_mode`, `intercept_roles`, `scenario`, `shader_mods`, `shader_catalog`,
`shader_frames`, `shader_dump`, `camera_meta`, а для Scenario 4 — `upscaler_role`,
`render_resolution`, `display_resolution`, `ui_bypass`, `jitter_mode`, `camera_ubo`, `hints`,
`upscaler_backend`, `fsr4_assets_dir`. Явная переменная окружения всегда перекрывает
профиль, поэтому старый env-режим сохраняется.

```ini
# ~/.config/bine/games/steam_123456.conf
enabled=1
plugin=/path/libbine_rt_denoiser.so
plugin_mode=replace
intercept_roles=denoiser
```

## VKD3D-Proton: update templates и descriptor buffer

D3D12 через vkd3d-proton редко вызывает `vkUpdateDescriptorSets` для основных ресурсов, поэтому
слой понимает оба пути:

- `vkCreateDescriptorUpdateTemplate{,KHR}` сохраняет `VkDescriptorUpdateTemplateEntry[]`;
  `vkUpdateDescriptorSetWithTemplate{,KHR}` читает `VkDescriptorImageInfo` по
  `pData + entry.offset + k * entry.stride` и обновляет карту привязок набора. Неизвестный
  шаблон или тип не `DESCRIPTOR_SET` — консервативный сброс набора, как раньше.
- `VK_EXT_descriptor_buffer`: отслеживаются буферы с `RESOURCE`/`SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT`,
  `vkGetBufferDeviceAddress{,KHR,EXT}`, `vkBindBufferMemory{,2}`, `vkMapMemory`/
  `vkUnmapMemory{,2}`, layout'ы с `DESCRIPTOR_BUFFER_BIT_EXT`. `vkGetDescriptorEXT` хэширует
  opaque-байты (`XXH3_64`) и запоминает `VkImageView`/layout; при
  `vkCmdBindDescriptorBuffersEXT` + `vkCmdSetDescriptorBufferOffsetsEXT` слой читает байты из
  mapped-буфера по `base + set_offset + binding_offset` и восстанавливает вид для контракта.
  Кэш ограничен; без расширения или без `vkGetDescriptorEXT` путь не активируется.
- Крупные bindless-массивы (`VK_EXT_descriptor_indexing`) хранятся отсортированными:
  `UpsertDescriptorBinding`/`RemoveDescriptorBindingRange` ищут диапазон бинарным поиском, а
  контракт для массива >64 элементов сэмплирует ограниченное число непустых view, а не
  сканирует все 64k.

## RT-денойзер

`out/layers/libbine_rt_denoiser.so` — отдельный frame-плагин
(`layers/shader_mods/plugins/rt_denoiser/`, MIT) поверх `include/bine/frame_pipeline_sdk.h`.
Просит роль `denoiser` и каналы `COLOR_UNRESOLVED`/`NOISY_DIFFUSE`, `DEPTH`,
`NORMALS_ROUGHNESS`, `DENOISED_OUTPUT`/`OUTPUT_COLOR`; `MOTION_VECTORS` опционален. Проход 1
(`rt_denoise_temporal.comp`) репроецирует историю и моменты яркости, отсеивает дизокклюзии по
глубине/нормалям и считает локальную дисперсию; проход 2 (`rt_denoise_atrous.comp`) — три
итерации 5×5 à-trous (`step = 1, 2, 4`) с edge-stopping по глубине, нормалям, дисперсии и
roughness. SPIR-V встроен в `.so`, внешних файлов плагин не требует. При `IN_RENDER_PASS`,
неподдерживаемом формате обязательного канала или его отсутствии плагин возвращает
`FALLBACK_NATIVE`, не записывая команд; `CAMERA_CUT` (или отсутствие motion vectors) сбрасывает
историю. Плагин подключается профилем или `BINE_FRAME_PIPELINE_PLUGIN`.

Ограничения плагина: одна история на устройство (не на проход); depth/normals должны быть
single-sample с `TRANSFER_SRC` (история копируется `vkCmdCopyImage`, ABI не отдаёт usage);
4 набора дескрипторов рассчитаны на один queue и ≤4 кадров в полёте; старый frame при смене
разрешения живёт до `shutdown`; motion-векторы считаются UV-смещением (`motion * resolution`),
а при `BINE_FRAME_FLAG_MV_IS_PIXEL_SPACE` — уже пиксельным смещением; знак везде
`motion = current - previous`, история читается в `previous = current - motion * mv_scale`; `MV_IS_3D` и NDC-масштаб
плагин не пересчитывает.

Имена. Порядок: имя debug-utils (в цепочке `pNext` стадии или
`vkSetDebugUtilsObjectNameEXT` на модуле) → файл из `OpSource` (DXVK пишет туда
`VS_/FS_/CS_<SHA-1 DXBC>`) → хеш SPIR-V. У vkd3d-proton имени в `OpSource` нет; в `OpString`
лежит имя DXIL (`<hash>.dxil`), слой его пока только показывает в каталоге (`strings`), но не
использует для поиска мода — для DX12 мод пока адресуется хешем SPIR-V.

## Scenario 4: апскейлер и открытый ABI внешнего бэкенда

`out/layers/libbine_upscaler.so` — отдельный MIT frame-плагин
(`layers/shader_mods/plugins/upscaler/`) поверх `include/bine/frame_pipeline_sdk.h`. Включается
профилем (`plugin=/path/libbine_upscaler.so`, при необходимости `plugin_mode=replace`,
`intercept_roles=upscaler`) или `BINE_FRAME_PIPELINE_PLUGIN`. Сам слой для Scenario 4
(`layers/shader_mods/synthesized_upscale.cpp`) только заполняет контракт: split render/display,
точка врезки до `ui_2d`, Halton(2,3) jitter как оценка (`ESTIMATED`: слой не меняет
projection/viewport игры), камера из UBO/эвристики, `CAMERA_CUT`, хинты.

Плагин просит роль `upscaler` и обязательные `COLOR_UNRESOLVED`/`DEPTH`/`OUTPUT_COLOR`;
`MOTION_VECTORS`, `REACTIVE_MASK` и `HISTORY_COLOR` — желаемые. Встроенные compute-шейдеры: `camera_mv.comp` (пиксельные motion
vectors из depth + `inv_view_proj`/`prev_view_proj`, `REVERSED_Z`, сброс по `CAMERA_CUT`),
`reactive_mask.comp` (R8 по градиентам цвета/глубины и `SKINNING_HINT`/`CEL_SHADING_HINT`) и
`temporal_upscale.comp` (temporal-накопление истории в YCoCg с neighborhood clamp и reactive mask;
jitter уходит только внешнему бэкенду, встроенная история сэмплы не сдвигает). Знак
motion-векторов: `motion = current - previous`, история читается в
`previous = current - motion * mv_scale` (синтез `camera_mv.comp` пишет пиксельные векторы и
передаёт `mv_scale = {1, 1}`). Игровой
motion-канал используется, если он 2D: `mv_scale` применяется, UV-векторы переводятся в пиксели
(без `MV_IS_PIXEL_SPACE`); при `MV_IS_3D` плагин заменяет его синтезом `camera_mv.comp`, а без
камеры уходит в `FALLBACK_NATIVE`. SPIR-V встроен в `.so`, внешних файлов плагин не требует.

Если задан `upscaler_backend=...` (env `BINE_UPSCALER_BACKEND`), плагин грузит внешний `.so`
через `dlopen`, проверяет `struct_size`/`abi_version`/`status` и вызывает
`bine_upscaler_backend_v1_t` из `include/bine/upscaler_backend_abi.h` (MIT, C11/C++20, стабильная
раскладка x86-64/x86-32). Бэкенд получает command buffer, colour/depth/motion/reactive/output,
render/display extents, `jitter_px`/`prev_jitter_px`, `mv_scale`, флаги, `reset` и
`fsr4_assets_dir` (env `BINE_FSR4_ASSETS_DIR`). Никаких весов, вендорских DLL и расширений в
репозитории нет: это открытый мост к пользовательскому/системному бэкенду. Несовместимый ABI,
`status != READY`, ошибка `init` или `BINE_UPSCALER_RESULT_FALLBACK` переводят кадр на встроенный
temporal-апскейлер. Все проверки (render pass, форматы, размеры, обязательные каналы) — до первого
барьера; при несоответствии плагин возвращает `BINE_FRAME_EVAL_FALLBACK_NATIVE` без команд.

Ключи профиля Scenario 4: `upscaler_role=synthesized`, `scale_mode=native_split|drs_viewport|swapchain_upscale`,
`render_scale=0.25..1.0`, `render_resolution=960x540`, `display_resolution=1280x800`,
`ui_bypass=1`, `jitter_mode=viewport|off`, `camera_ubo=set:binding:offset`,
`hints=skinning,cel_shading`.

### Как слой находит точку апскейла

Правило одно и не зависит от игры: **точка врезки — проход, который читает сцену в
render-разрешении (цвет + глубину) и переносит её в display-разрешение**. Имена шейдеров, хеши
SPIR-V и название игры в выборе не участвуют; решение строится на структуре кадра.

- **Compute-путь** (`IsInsertionPoint`): dispatch до первого `ui_2d`/final/swapchain-прохода,
  который читает render-размерный цвет и пишет display-размерный storage image. Так выглядит
  собственный апскейлер игры; его dispatch заменяется вызовом плагина.
- **Graphics-путь** (`GraphicsCompositeCandidate`, Scenario 4): полноэкранный
  triangle/quad-draw (3–4 вершины, 1 инстанс) внутри render pass, который пишет
  display-размерный таргет, читает цвет (sampled image, input attachment или bindless
  descriptor) и имеет глубину. Слой не может записать dispatch внутрь чужого render pass,
  поэтому команды плагина пишутся в secondary command buffer и исполняются сразу после
  `vkCmdEndRendering`/`vkCmdEndRenderPass` (deferred). Если проход только рендерит геометрию в
  display-разрешении и не читает цвет, это не композит и кандидатом не считается.
- **Источник сцены**: если композит не отдаёт слой сэмплируемое изображение (bindless,
  descriptor buffer), цвет и глубина берутся из последнего scene-прохода кадра; контракт
  помечает цвет как `COLOR_UNRESOLVED` с точным размером.
- **HUD**: `ui_bypass=1` запрещает врезку после нативного UI в display-разрешении, но HUD,
  нарисованный в render-разрешении до композита, входит в сцену и апскейлится вместе с ней.
  Один synthesized-апскейл на кадр: все последующие проходы читают уже готовое изображение.

Аспект кадра не обязан совпадать с аспектом сцены. Область вывода берётся из scissor, а если он
полноэкранный — из viewport того прохода, который переносит сцену в кадр; поэтому pillarbox
(16:9 в 21:9) и letterbox (21:9 в 16:9) сохраняются как чёрные полосы, без растяжения. Если
viewport/scissor неизвестны или покрывают весь кадр, а аспект сцены отличается от кадра, слой
вписывает аспект сцены в кадр по центру (полосы, закодированные шейдером/clear, тоже остаются).
Область уходит в контракт (`output_region`, флаг `OUTPUT_REGION`), и плагин исполняет апскейл
только по ней; история и temporal-накопление остаются на весь кадр. Внешний backend при
частичной области не вызывается: старый ABI не знает `output_*` и залил бы полосы растянутой
сценой, поэтому работает встроенный temporal-апскейлер. Для compute-врезки область не
выставляется: dispatch владеет своим storage-таргетом целиком.

Три класса игр покрываются без кода под игру:

1. игра сама делает split-resolution и вызывает свой compute-апскейлер — заменяется его dispatch;
2. игра рисует сцену в низком разрешении, а в кадр переносит graphics-композитом/tonemap —
   заменяется этот draw (deferred);
3. игра рисует всё сразу в display-разрешении — нужен `scale_mode=drs_viewport` или
   `swapchain_upscale` (см. ниже), врезка по split-эвристике не сработает.

Если движок не подходит под правило, сначала включается диагностика:
`BINE_UPSCALER_DIAGNOSTICS=<N>` (или `diagnostics=<N>` в профиле) пишет в лог `not_target` с
причиной по каждому проходу не чаще раза в N кадров (по умолчанию 60, `0` выключает). Причину
надо разбирать по структурным полям (`no resolution split`, `no depth channel`,
`pass consumes an already upscaled image`, `first draw is not a full-screen triangle/quad`), а
не по имени игры; новый случай закрепляется синтетическим контрактом в
`test_frame_contract`/`test_upscaler_metaphor`, чтобы правило оставалось общим.

### Универсальный DRS (`scale_mode=drs_viewport` и `scale_mode=swapchain_upscale`)

Для игр без встроенного сплита разрешений (например, DX11/DXVK, где все 3D-, post-FX- и UI-проходы
рисуются сразу в `display_w×display_h`), слой поддерживает два универсальных режима:

- **`scale_mode=drs_viewport`** (`drs_viewport.cpp`, `drs_spirv.cpp`):
  - Полноразмерные `VkImage` сохраняют физический размер `display_w×display_h` — `vkCreateImage`,
    `vkCmdCopyImage`, фреймбуферы и mip-цепочки не ломаются.
  - На 3D- и post-FX-проходах строго до начала `ui_2d`/final/swapchain слой сжимает `renderArea`,
    статические `pViewports`/`pScissors` в `vkCreateGraphicsPipelines` и динамические
    `vkCmdSetViewport{,WithCount}` / `vkCmdSetScissor{,WithCount}` в верхний левый прямоугольник
    `(0, 0, render_w, render_h)` (мелкие shadow maps, LUT и атласы другого размера не трогаются).
  - При `jitter_mode=viewport` на основном 3D/scene-проходе (с depth-буфером) в `VkViewport`
    (`x, y`) инжектится Halton(2,3) субпиксельный джиттер в пределах `±0.5` пикселя
    `render_w×render_h`, согласованный с `(jitter_px, prev_jitter_px)` в контракте апскейлера.
  - Таргеты сжатых проходов помечаются как DRS-scaled. Модульный SPIR-V рерайтер (`drs_spirv.cpp`)
    клонирует и патчит fragment/compute-шейдеры, читающие DRS-буферы: нормированные 2D UV в
    `OpImageSample*` (`ImplicitLod`, `ExplicitLod`, `Gather`, `Proj*`) умножаются на
    `vec2(scale_x, scale_y)`, а результаты `OpImageQuerySize`/`OpImageQuerySizeLod` масштабируются
    в `(render_w, render_h)`; пиксельные `OpImageFetch`/`OpImageRead`/`OpImageWrite`/`gl_FragCoord`,
    shadow maps (`Depth=1`/`*Dref*`), cubemaps и 3D LUT (`Dim != 2D`) не затрагиваются.
  - Для pre-`ui_2d` compute-проходов, работающих по размеру экрана, `(groupCountX, groupCountY)`
    масштабируются пропорционально `(render_w/display_w, render_h/display_h)`.
  - Непосредственно перед первым `ui_2d`/swapchain/final-проходом слой вызывает
    `libbine_upscaler.so`: субрегион `(0, 0, render_w, render_h)` DRS-цвета и DRS-глубины
    апскейлится в полноразмерный `display_w×display_h` буфер, после чего DRS-сжатие в кадре
    выключается и `ui_2d` рисуется в нативном 1:1 `display_w×display_h`.
- **`scale_mode=swapchain_upscale`** (`swapchain_upscale.cpp`):
  - При `vkCreateSwapchainKHR` реальный swapchain создаётся в `display_w×display_h`, а приложению
    через `vkGetSwapchainImagesKHR` выдаются виртуальные memory-backed `VkImage` размера
    `render_w×render_h`. В `vkQueuePresentKHR` виртуальный кадр переводится в реальный swapchain
    image (`display_w×display_h`) с корректной синхронизацией семафоров и layout'ов.

В JSONL-каталоге строка `frame_contract` дополняется полями `scale_mode`, `drs_active`,
`drs_patched_shaders`, `drs_passes` и `drs_insertion` (`before_ui_2d`). E2E-тест
`test_drs_viewport.sh` проверяет рендер сцены без встроенного сплита (`640x360` при
`render_scale=0.5` -> `320x180`), валидность пропатченного SPIR-V через `spirv-val`, врезку
`libbine_upscaler.so` до `ui_2d`, PSNR выше bilinear, пиксельную точность 1px UI-линий, 0 VUID под
`VK_LAYER_KHRONOS_validation` и smoke-проверку `scale_mode=swapchain_upscale`.

Известные ограничения универсальных режимов (проверены по коду, не покрыты E2E):

- `drs_viewport` активируется только при заданном frame-плагине (`plugin=`/`upscaler_backend=`):
  без апскейлера сжатие кадра оставило бы сцену в левом верхнем субрегионе. Если плагин не
  поддерживает формат цветового/глубинного таргета, апскейл перед UI вернёт fallback, и кадр
  останется сжатым — режим рассчитан на HDR `R16G16B16A16_SFLOAT`/`R8G8B8A8_UNORM` + поддерживаемую
  глубину.
- DRS-вариант шейдера патчит все подходящие 2D-выборки модуля, а не только чтения DRS-изображений:
  pre-UI post-FX, сэмплящий несвязанные 2D-текстуры (bloom, noise, полуразмерная history) через
  `OpImageSample*`, получит для них масштабированные UV. Для таких игр нужен отбор по дескрипторам.
- Secondary command buffers не отслеживаются (`vkCmdExecuteCommands`), а цепочки
  `vkCmdCopyImage`/`vkCmdBlitImage` между DRS-буферами не распространяют признак DRS на приёмник.
- Внутренние cropped-пары рециклируются по 4 слотам без fence/timeline: предполагается не более
  4 кадров в полёте (обычные 2–3).
- DRS-варианты пайплайнов фиксируют `scale_x/scale_y` на момент создания; смена размера swapchain
  требует пересоздания пайплайнов (DXVK обычно это делает, но не гарантируется).

```ini
# ~/.config/bine/games/steam_<appid>.conf
enabled=1
plugin=/path/libbine_upscaler.so
intercept_roles=upscaler
upscaler_role=synthesized
camera_ubo=0:3:0
jitter_mode=viewport
hints=skinning,cel_shading
# upscaler_backend=/path/libmy_backend.so
# fsr4_assets_dir=/path/assets
```

E2E `test_upscaler_metaphor.sh` гоняет сцену `320x180 → 640x360` через настоящий загрузчик:
врезка до `ui_2d`, HUD 1:1, ненулевые motion vectors/reactive mask, PSNR выше bilinear, сброс по
`CAMERA_CUT`, вызов dummy-бэкенда и `FALLBACK_NATIVE` без depth.

## Zero-config CLI: `bine-mod-ctl`

`layers/shader_mods/tools/bine-mod-ctl` — один Python 3 stdlib-файл (MIT, `chmod +x`). Запускается
из дерева напрямую; `install-layer` умеет работать с `out/layers`.

```bash
bash layers/shader_mods/tools/bine-mod-ctl install-layer --out-dir "$PWD/out/layers"
bash layers/shader_mods/tools/bine-mod-ctl discover-steam --json
bash layers/shader_mods/tools/bine-mod-ctl profile set steam:123456 upscaler_role=synthesized
bash layers/shader_mods/tools/bine-mod-ctl profile enable steam:123456
bash layers/shader_mods/tools/bine-mod-ctl proton-dll 123456 --exe game.exe --add custom_mod=native,builtin
bash layers/shader_mods/tools/bine-mod-ctl proton-dll 123456 --exe game.exe --scan-dir "/games/Game" --apply
```

- `install-layer [--out-dir DIR] [--portable]` ставит в
  `${XDG_DATA_HOME:-~/.local/share}/vulkan/implicit_layer.d/` **только** implicit-манифесты
  (`VkLayer_bine_implicit.json` и `.x86.json`), делает `library_path` абсолютным, проверяет
  наличие библиотеки и никогда не кладёт рядом explicit-манифест (иначе duplicate insertion);
  `uninstall-layer` удаляет только bine-манифесты. `--portable` — бандл, где манифест лежит рядом
  с `.so`. `--out-dir` по умолчанию `out/layers` (или `BINE_LAYER_DIR`).
- `discover-steam [--steam-root DIR] [--json]` разбирает `libraryfolders.vdf`/`appmanifest_*.acf`,
  отдаёт `appid`, `name`, `installdir`, `library_path`, `compatdata_pfx`; ищет Steam и Flatpak.
- `profile set|enable|disable|list|show` пишет `steam_<id>.conf`/`exe_<name>.conf` в
  `$BINE_MODS_CONFIG_DIR`/XDG атомарно (temp + `fsync` + `os.replace` + fsync каталога).
- `proton-dll <pfx|appid> --exe EXE (--add DLL=OVR | --remove DLL | --list | --scan-dir DIR
  [--apply]) [--force] [--allow-protected]` правит
  `[Software\Wine\AppDefaults\<exe>\DllOverrides]` в `user.reg`. Три защиты: активный
  `wineserver`/процесс с открытым файлом префикса — отказ (код 4, обход `--force`; socket-каталоги
  `/tmp/.wine-<uid>/server-*`, тестовый корень `BINE_WINE_TMPDIR`); защищённые DLL и неканонические
  значения override — отказ (код 3, только с `--allow-protected`); `user.reg.bine.orig` создаётся
  один раз, `user.reg.bine.bak` обновляется перед каждой правкой, запись атомарная с сохранением
  заголовка `WINE REGISTRY Version 2`, прочих секций, кодировки и переносов. `--scan-dir`
  игнорирует защищённые/DXVK/VKD3D DLL, `--apply` добавляет найденным `native,builtin`.

## Запуск

Запуск (старый загрузчик Vulkan 1.3.239 не знает `VK_ADD_IMPLICIT_LAYER_PATH`):

```bash
bash layers/shader_mods/build.sh out/layers        # 64 и 32 бита
# zero launch options: профиль игры в ~/.config/bine/games/steam_<id>.conf
VK_ADD_IMPLICIT_LAYER_PATH=$PWD/out/layers/implicit <игра>
# классический env-режим (явный манифест)
VK_LAYER_PATH=$PWD/out/layers VK_INSTANCE_LAYERS=VK_LAYER_BINE_shader_mods \
BINE_SHADER_DUMP=/tmp/dump BINE_SHADER_CATALOG=/tmp/catalog.jsonl <игра>
```

## Каталог

Включается только `BINE_SHADER_CATALOG`; без переменной слой ничего не разбирает. Файл
открывается на дозапись — перед чистым прогоном его нужно удалить. Формат — JSON Lines.

Строка модуля (поля сокращены):

```json
{"kind":"module","hash":"c2dcfc90bf967356","name":"FS_0091ce...","stage":"fragment",
 "entry":"main","source_language":"GLSL","source_file":"FS_0091ce...",
 "inputs":[{"location":0,"name":"vFog","type":"float","width":32},
           {"builtin":"FragCoord","name":"ps_frag_coord","type":"vec4","width":32}],
 "outputs":[{"location":0,"name":"oC0","type":"vec4","width":32}],
 "descriptors":[{"set":0,"binding":0,"kind":"sampled_image","dim":"2d","name":"s0_2d"},
                {"set":1,"binding":0,"kind":"uniform_buffer","size":3840,"members":2,"name":"c"}],
 "push_bytes":28,"colors":1,"inputs_with_location":7,"frag_coord":true,
 "ops":{"total":976,"samples":6,"image_reads":0,"image_writes":0,"dot":4,"matrix":0,
        "discard":1,"derivatives":0,"atomics":0,"barriers":0,"loops":0,"branches":29,
        "exp_log":2,"subgroup":0},
 "roles":[{"role":"lighting_composite","confidence":0.65,
           "reasons":["full-screen pass","6 texture samples","one colour output"]}]}
```

- `descriptors`: `sampled_image`, `storage_image`, `texel_buffer`, `sampler`, `uniform_buffer`,
  `storage_buffer`, `input_attachment`, `acceleration_structure`; `dim` — `1d`/`2d`/`3d`/`cube`/
  `rect`/`buffer`/`subpass`; `depth` — depth-образ; `format` (`rgba16f`, `r11f_g11f_b10f` и т.п.);
  `readonly`/`writeonly`; `reads`/`writes` — статическое число обращений к дескриптору;
  `array`/`runtime_array` — массив дескрипторов.
- `ops` — гистограмма инструкций: выборки текстур (`samples`, отдельно `fetches`, `gathers`,
  `image_queries`), `OpImageRead/Write`, `OpDot`, матрицы, `discard`, производные, атомики,
  барьеры, циклы, ветвления, `Pow/Exp/Log` из GLSL.std.450, `min/max/clamp` (`clamps`).
- `local_size` и `workgroup_bytes` (LDS) — для compute; `push_bytes`/`push_members` — push-константы.
- `roles` — до четырёх ролей, лучшая первой; `confidence` и `reasons` — почему.
- `replaced:true` — в этом прогоне модуль заменён модом.

Позднее имя (debug-utils после создания модуля) добавляет отдельную строку
`{"kind":"module_name","hash":"...","name":"..."}`; при разборе побеждает последнее имя.

Строка pipeline (в игре, не в офлайн-инструменте):

```json
{"kind":"pipeline","id":17,"pipeline_type":"graphics",
 "stages":[{"stage":"vertex","hash":"...","name":"VS_..."},
           {"stage":"fragment","hash":"...","name":"FS_..."}],
 "color_formats":["R11G11B10_UFLOAT"],"depth_format":"D32_SFLOAT",
 "depth_test":true,"depth_write":true,"depth_compare":"less_or_equal",
 "blend":[false],"topology":"triangle_list","samples":1,
 "roles":[{"role":"hdr_scene","confidence":0.60,"reasons":["fragment: HDR colour target ..."]}]}
```

Связь модуль↔pipeline — по `hash` в `stages` (и `library_stages` для pipeline libraries);
факты библиотек (GPL) подмешиваются в линкованный pipeline. Форматы и состояние берутся из
`VkPipelineRenderingCreateInfo` либо из render pass, который слой запомнил при
`vkCreateRenderPass`/`vkCreateRenderPass2` (по subpass, на который ссылается pipeline).
Динамические состояния (`depth_test`, `depth_write`, топология, blend) помечаются
(`depth_dynamic`, `blend_dynamic`); `depth_test`/`depth_write`/`depth_compare` в JSON есть только
когда статическое состояние действительно известно, иначе их не выдумывают.

## Роли

Таблица правил — `shader_roles.cpp` (массив `rules`); новую роль добавляют туда одной строкой.
Одна и та же роль может быть у нескольких стадий; в строке модуля причин pipeline ещё нет, в
строке pipeline роли уточнены форматами и состоянием.

| Роль | Что это | Основные признаки |
|---|---|---|
| `fullscreen_vertex` | полноэкранный треугольник/квад | VS без вершинных входов, пишет `Position`, часто `VertexIndex` |
| `depth_only` | проход только глубины | FS без выходов цвета; `FragDepth` — если реально пишет |
| `shadow` | теневой проход | pipeline: depth-формат, нет цветовых вложений, depth test/write |
| `gbuffer` | G-buffer | FS с 3+ (уверенно) или 2 (слабо) цветовыми выходами |
| `lighting_composite` | освещение/композит | полноэкранный FS, ≥4 выборок текстуры, 1 выход цвета |
| `tonemap` | тонмап / цветокоррекция | полноэкранный или single-UV FS / 2D compute, 1 выход, ≤3 2D-входов + `Pow/Exp/Log` или 3D LUT |
| `postfx` | пост-эффект/блит | полноэкранный FS, 1 выход, ≤3 выборок |
| `ui_2d` | UI/2D | 1 blended-таргет без depth (0.75–0.80, усиление по SDR) или 2D-атрибуты `vec2`+`vec4` без производных (0.35–0.55) |
| `particles` | частицы | point-list + запись `PointSize`; blended FS с discard без depth write; compute с атомиками и SSBO |
| `compute_resample` | размытие/даунсэмпл | compute 2D-workgroup, читает образ и пишет storage image, без атомиков |
| `compute_upscaler` | compute-апскейлер (FSR/TAAU/RCAS) | compute (не SPD mip-пирамида), ≥3 2D sampled image или gather/clamp-ядро (EASU/RCAS) -> 2D storage |
| `upscaler` | fragment-апскейлер | полноэкранный / single-UV FS (не blend), ≥3 `textureGather` + ≥4 clamp или апскейл по кадру |
| `taa` | временное сглаживание (TAA) | compute/FS (3–6 2D-входов, 1–3 выхода, `clamps`/выборки истории, ≤8 циклов) при том же разрешении |
| `compute_buffer` | скиннинг/копирование/каллинг | compute только по SSBO, без образов |
| `compute_pass` | прочий compute | запасная роль 0.35 |
| `hdr_scene` | HDR-сцена | pipeline: `R16G16B16A16_SFLOAT`, `R32G32B32A32_SFLOAT`, `B10G11R11_UFLOAT_PACK32` и т.п. |
| `unknown` | не распознан | ни одно правило не сработало |

Уверенность — не вероятность: 0.9 у MRT ≥3 и теневого pipeline, 0.35–0.45 у догадок вроде
«похоже на UI» или «похоже на апскейлер». Причины в `reasons` важнее ярлыка.

## Кадры: как шейдер используется

`BINE_SHADER_FRAMES=N[:K]` записывает K кадров, начиная с N-го present, в тот же
`BINE_SHADER_CATALOG` (для JSONL нужны обе переменные; файл перед чистым прогоном удалить).
По умолчанию захват выключен. Отдельно от этого, заданный `BINE_FRAME_PIPELINE_PLUGIN` (и
`BINE_FRAME_PLUGIN_MODE` != `off`) включает непрерывный захват **без** `BINE_SHADER_FRAMES` и
**без** `BINE_SHADER_CATALOG`: контракты собираются на каждом кадре, факты о модулях/пайплайнах
живут в памяти, JSONL не пишется, а per-frame векторы проходов очищаются после каждого кадра
(между кадрами остаётся только сводка сцены). Пишутся три типа строк:

```json
{"type":"frame_pass","frame":3,"pass":2,"passes":5,"kind":"render_pass",
 "color_count":3,"colors":["R16G16B16A16_SFLOAT","R16G16B16A16_SFLOAT","R16G16B16A16_SFLOAT"],
 "depth":"D32_SFLOAT","depth_count":1,"load":["clear","clear","clear"],
 "store":["store","store","store"],"depth_load":"clear","depth_store":"store",
 "extent":[960,540],"swapchain_extent":[1920,1080],"scale":[0.500,0.500],
 "square":false,"power_of_two":false,"swapchain":false,"final":false,"formats_known":true,
 "draws":42,"vertices":12000,"indices":0,"instances":42,
 "indexed":false,"indirect":false,"fullscreen_triangle":false}
{"type":"frame_pipeline","frame":3,"pass":2,"passes":5,"pipeline":17,
 "pipeline_type":"graphics",
 "stages":[{"stage":"fragment","hash":"c2dc...","name":"FS_..."}],
 "draws":42,"vertices":12000,"indices":0,"instances":42,
 "indexed":false,"indirect":false,"fullscreen_triangle":false,
 "swapchain":false,"final":false,"pass_draws":64,"extent":[960,540],"scale":[0.500,0.500],
 "roles":[{"role":"gbuffer","confidence":0.90,"reasons":["fragment: frame pass 2/5 has 3 colour attachments (G-buffer)"]}]}
{"type":"frame_dispatch","frame":3,"after_pass":3,"passes":5,"pipeline":5,"pipeline_type":"compute",
 "stages":[{"stage":"compute","hash":"af05...","name":"CS_..."}],
 "groups":[120,68,1],"extent":[960,544],"scale":[0.500,0.504],
 "roles":[{"role":"compute_resample","confidence":0.65,"reasons":["..."]}]}
```

- `pass` — номер прохода в кадре (с 1), `passes` — сколько графических проходов всего.
- `extent` — размер цели (для `frame_dispatch`: `groups * local_size` по осям X/Y); `scale` — доля от swapchain по каждой оси (1.0, 0.5 и т.п.);
  `square`/`power_of_two` — для теней и других квадратных целей.
- `swapchain` — цель (color/depth) является образом из `vkGetSwapchainImagesKHR`; `final` —
  последний такой проход. Если swapchain-образов нет и задан
  `BINE_SHADER_FRAMES_SWAPCHAIN=last` (тест), финальным считается последний проход.
- `vertices` — сумма `vertexCount` только неиндексированных draw; для индексированных
  считается `indices`; `instances` — всегда. У `indirect`-draw вершины/индексы не читаются:
  `indirect:true`, суммы не выдумываются; для `vkCmdDrawIndirect(drawCount)` число `draws`
  равно `drawCount`, у `*IndirectCount` — по одному на вызов.
- `fullscreen_triangle` — был draw из 3 вершин/индексов при 1 экземпляре и без вершинных
  буферов.
- `frame_dispatch` пишется для dispatch вне проходов (`after_pass` — после какого по счёту
  графического прохода он вызван); у indirect-варианта `groups` и `extent` нет.

Правила ролей кадра — в той же `shader_roles.cpp` (те же роли, другая причина). Они добавляют
или усиливают роль по месту в кадре:

| Роль | Признак кадра |
|---|---|
| `ui_2d` | финальный swapchain-проход или финальный blended full-res проход без depth (много draw `≥8` или 2D-вершины) |
| `compute_upscaler` / `upscaler` | поздний compute-dispatch или полноэкранный FS при росте разрешения цели относительно активной 3D-сцены (`extent ≥ 1.12×scene`) |
| `taa` | поздний compute-dispatch или полноэкранный FS с 3–6 2D-входами, выборками истории/`clamps` при сохранении разрешения (`extent ≈ scene`) |
| `tonemap` | полноэкранный треугольник (или поздний LDR compute) после HDR-сцены в HDR-цель (`Pow/Exp/Log`/3D LUT) или в SDR/swapchain-цель (в т.ч. рациональная кривая без `Pow/Exp/Log`) |
| `postfx` | то же в HDR-цель, но без `Pow/Exp/Log` — композит/блит |
| `shadow` | квадратная цель степени двойки, только глубина (D32 и т.п.), без цвета |
| `gbuffer` | у прохода 3+ цветовых вложения |
| `particles` | ≥16 draw в цели примерно до 0.55 размера swapchain (половина с запасом на округление), не финальный swapchain-проход |

В `reasons` таких ролей есть `frame pass N/M`, формат/размер или число draw — по ним видно,
почему роль появилась. Одна и та же роль из статики и кадра не дублируется: остаётся большая
уверенность, причины складываются.

Сводная таблица «шейдер → роль(и) + где в кадре» (офлайн, без игры):

```bash
out/layers/bine-shader-catalog --summary /tmp/catalog.jsonl
# shader                         stage     roles                         frame placement
# FS_ab (c2dc...)                fragment  postfx 0.70, tonemap 0.85     frame 3 pass 5/5 (final, swapchain, 1920,1080)
```

`--summary` читает module, module_name, frame_pipeline и frame_dispatch строки (роли в таблице
отсортированы по имени); если frame-строк нет, печатает подсказку про `BINE_SHADER_FRAMES`.
Для быстрого поиска без таблицы:

```bash
grep '"type":"frame_pipeline"' /tmp/catalog.jsonl | grep '"role":"tonemap"'
grep '"type":"frame_pass"' /tmp/catalog.jsonl | grep '"swapchain":true'
```

## Как найти и заменить нужный шейдер

1. Запустить игру с `BINE_SHADER_DUMP`, `BINE_SHADER_CATALOG` и (для ролей по кадру)
   `BINE_SHADER_FRAMES=2:1` (пропустить первые кадры загрузки). Каталог перед прогоном удалить.
2. Найти роль: `grep '"role":"tonemap"' /tmp/catalog.jsonl`, `... '"role":"ui_2d"'`,
   `... '"role":"shadow"'`, либо `bine-shader-catalog --summary /tmp/catalog.jsonl`. В frame-
   строке видно `frame`/`pass`/`passes`, размер и `swapchain`/`final`; в static-строке —
   `name`/`hash`, `reasons`, `colors`, `ops`.
3. Понять, где он используется: `grep '"hash":"<hash>"' /tmp/catalog.jsonl` — строки pipeline
   с форматами вложений, blend, depth и соседними стадиями; frame_pipeline — проход и draw.
4. Взять оригинал `dump/<имя>.spv` (или `<hash>.spv`), положить в каталог модов тем же именем,
   править SPIR-V (spirv-dis/spirv-as, glslangValidator, собственный инструмент). Для проверки
   «этот ли шейдер» удобно сначала заменить его на заведомо красный/зелёный.
5. С `BINE_SHADER_MODS_RELOAD=1` изменения применяются без перезапуска (pipeline пересоздаются
   на ближайшем present).

Важно: роль по кадру — контекст, а не свойство модуля. Один шейдер может быть `depth_only` в
теневом проходе и `gbuffer` в MRT-проходе; заменяйте по `hash`/`name` из нужной frame-строки,
а не по одному ярлыку.

Офлайн, без игры (тот же парсер и та же таблица ролей, что в слое):

```bash
out/layers/bine-shader-catalog /tmp/catalog.jsonl /tmp/dump
# stdout: сколько модулей, стадии, роли; в файл — те же строки module, что пишет слой

out/layers/bine-shader-catalog --summary /tmp/catalog.jsonl
# таблица shader -> roles + frame placement по строкам, которые записал слой
```

Имена в офлайн-режиме берутся из имени файла, а для файлов `<hash>.spv` — из `OpSource`
(поэтому выгрузки DXVK, названные хешами, получают имена `FS_...`).

## Frame pipeline SDK

`include/bine/frame_pipeline_sdk.h` — MIT-заголовок на чистом C11 (и C++20) для внешнего плагина
кадра. Слой собирает `bine_frame_contract_t` на каждый проход: сценарий (`GAME_UPSCALER`,
`GAME_TAA`, `TRANSLATOR_AUGMENTED`, `SYNTHESIZED_LAYER`), роль (`upscaler`, `denoiser`, `taa`,
`frame_gen`), каналы с качеством `EXACT`/`ESTIMATED`/`MISSING` и привязанные
`VkImage`/`VkImageView`/форматы/размеры. Плагин (`BINE_FRAME_PIPELINE_PLUGIN`) получает контракт в
`evaluate()` и либо пишет свои команды (`EXECUTED` — оригинальный dispatch/draw подавляется), либо
возвращает `FALLBACK_NATIVE` — тогда слой гарантированно выполняет оригинальный проход.

Для обычной игры достаточно одного `BINE_FRAME_PIPELINE_PLUGIN`: слой работает на каждом кадре
без `BINE_SHADER_CATALOG` и `BINE_SHADER_FRAMES` (непрерывный режим). `BINE_SHADER_FRAMES=N[:K]` —
необязательное тестовое окно. Строка `frame_contract` дописывается в `BINE_SHADER_CATALOG`
только если файл действительно задан; в ней есть `scenario`, `role`, `plugin_status`, `replace`,
`channel_quality`, `jitter_quality`/`camera_quality` и статистика `exact`/`estimated`/`missing`.
Полная спецификация ABI, каналов, metadata-качеств и fallback — `docs/FRAME_PIPELINE_AND_PLUGIN_API.md`.

Роль `denoiser` распознаётся отдельно от `taa`, `compute_upscaler` и `blur`: compute/fragment с
набором вспомогательных входов (depth, normals/roughness, hit-distance, noisy colour, history,
shadow sampler), фильтрацией окрестности (вложенные циклы/много taps) и edge-stopping весами
(clamps + ветвления). `DenoiserKernel` исключает такой проход из frame-правил `taa` и
`compute_upscaler`, поэтому поздний денойзер не перебивается ими; fragment-денойзер пишет
`denoised_output` из своего colour attachment.

ABI-поля-перечисления хранятся как `uint32_t`, явные `caps_flags`/`reserved` фиксируют раскладку
на x86-64 и x86-32 (проверяется `static_assert` в заголовке и `-m32`-сборкой `build.sh`).
`query_caps` — протокол с вместимостью: слой передаёт `struct_size = sizeof(caps)`, плагин
возвращает заполненный размер в `[BINE_FRAME_PLUGIN_CAPS_MIN_V1_SIZE, sizeof(caps)]`; чужая
`abi_version`, усечённый размер и неизвестные биты каналов отвергаются до `init`. Для draw
контракт несёт `IN_RENDER_PASS` (внутри pass'а нельзя записывать dispatch/clear/переходы
layout'ов). Биндинги дескрипторов хранятся отсортированными по `(binding, array_element)`,
обновления заменяют диапазон на месте, а `vkResetCommandPool`/`vkResetDescriptorPool` очищают
карты детей пула.

## Ограничения

- Разбор статический: слой не знает, какие дескрипторы реально привязаны и какие ветки
  исполняются; роли — эвристики, а не факты.
- Форматы pipeline известны на момент создания; при динамическом rendering без
  `VkPipelineRenderingCreateInfo` и без render pass они пусты.
- `VK_EXT_shader_module_identifier` слой скрывает от фронтенда, иначе vkd3d-proton создавал бы
  pipeline по драйверному ключу без SPIR-V.
- Модули, созданные самим слоем (пересоздание при hot reload), в каталог не попадают.
- Разобранные `ModuleInfo` живут до конца процесса (нужны, когда позже создаётся pipeline); на
  игре с десятками тысяч вариантов это единицы–десятки МБ. Строки каталога дописываются и
  сбрасываются на диск сразу, чтобы не потерять их при падении.
- У vkd3d-proton нет стабильного имени в `OpSource`; `strings` содержит `<hash>.dxil` из
  `OpString`, но слой пока не использует его для поиска мода (нужна проверка стабильности между
  версиями Proton).
- Захват кадра без `BINE_FRAME_PIPELINE_PLUGIN` по-прежнему требует `BINE_SHADER_CATALOG` (строки
  дописываются в его файл) и пишет ровно K кадров. С плагином захват непрерывен, но JSONL
  пишется только при заданном каталоге; per-frame записи кадра очищаются на каждом present.
  Команды собираются по одному primary command buffer. Secondary command buffers, несколько
  очередей и несколько swapchain дают приближение: кадр — это отправки между двумя present.
  Command buffer, начатый раньше чем за два present до N, в окно не попадает (фронтенд с 3+
  кадрами в полёте).
- `vkCmdCopyDescriptorSet` отдельной командой не перехватывается, но `pDescriptorCopies` в
  `vkUpdateDescriptorSets` учитывается: скопированные привязки попадают в карту целевого набора,
  включая `srcSet == dstSet`. `vkUpdateDescriptorSetWithTemplate{,KHR}` разбирается для
  `VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET`; push-шаблоны и неизвестные типы
  сбрасывают набор (`ForgetDescriptorSet`). Для `VK_EXT_descriptor_buffer` известны только
  дескрипторы, прошедшие через `vkGetDescriptorEXT`; байты, записанные в буфер вручную, слой
  не восстанавливает.
  Resolve-вложения и input attachments subpass'а не становятся каналами контракта.
  Push descriptors обновляют только запушенные binding'и, остальные привязки набора сохраняются.
- Подмена graphics-прохода ограничена compute-путём (`vkCmdDispatch`): контракт не отдаёт
  `VkRenderPass`/`VkFramebuffer`, а `evaluate` для draw вызывается внутри уже начатого pass'а
  (подробнее — `docs/FRAME_PIPELINE_AND_PLUGIN_API.md`, раздел «Ограничения»).
- Render pass с несколькими subpass пока считается одним проходом: форматы и load/store берутся
  у subpass 0; `vkCmdNextSubpass` не переключает запись.
- Форматы dynamic rendering берутся из `VkPipelineRenderingCreateInfo` graphics-pipeline,
  привязанного к моменту `vkCmdBeginRendering` (он может быть привязан ещё в предыдущем
  проходе); если внутри прохода привязан другой pipeline, его форматы заменяют предзаполненные
  (последний bind побеждает; pipeline, неизвестный каталогу, форматы не заменяет). Без такого
  pipeline `formats_known:false`, `colors` пуст. Пустые (`VK_NULL_HANDLE`) цветовые вложения не
  считаются целями.
- Признак swapchain у цели — через `vkCreateImageView`/`vkCreateFramebuffer`; если фронтенд
  создаёт их нестандартно, финальный проход можно не увидеть (для headless-теста есть
  `BINE_SHADER_FRAMES_SWAPCHAIN=last`; в этом режиме кадр закрывается на каждом submit).
- У indirect-draw вершины/индексы не читаются из GPU-буфера: `indirect:true`, а `draws` для
  `vkCmdDrawIndirect(drawCount)` равен `drawCount`; для `*IndirectCount` число draw неизвестно и
  считается по одному на вызов.
- Роли по кадру — эвристики по месту прохода; `frame pass N/M` и размеры в `reasons` важнее
  ярлыка. Замена шейдера проверяется глазами/скриншотом, как и раньше.
- `fullscreen_triangle` — это состояние привязок вершинных буферов в командном буфере: если
  фронтенд не отвязывает старые буферы, полноэкранный draw без собственных VBO может не
  распознаться (роль `tonemap`/`postfx` тогда не появится).
- Если `vkQueuePresentKHR` не вызывается (headless без fallback), кадр не закрывается, а
  записи submit'ов копятся до конца процесса — в том числе в непрерывном режиме плагина; для
  такого клиента есть `BINE_SHADER_FRAMES_SWAPCHAIN=last`.
- Состояние захвата общее для процесса: при уничтожении любого `VkDevice` до вызова
  `vkDestroyDevice` вызываются `Frames::ForgetDevice(device)` и
  `FramePipeline::ForgetDevice(device)` (уничтожаемый `VkDevice` корректно вызывает `shutdown`
  своего инстанса плагина, пока handle ещё валиден, не выгружая плагин другого живого
  устройства), а полный сброс каталога и захвата происходит только при уничтожении последнего
  устройства (тогда при новом устройстве счёт present начинается с 1). При нескольких
  устройствах счётчик, command buffer'ы и карты образов общие; для одного устройства это не
  влияет.

## Сборка и тест

```bash
bash layers/shader_mods/build.sh                 # out/layers: .so 64/32 бита, каталог, RT-плагин, апскейлер
BINE_LAYER_32=0 bash layers/shader_mods/build.sh # только 64 бита
BINE_LAYER_PORTABLE=1 bash layers/shader_mods/build.sh # -static-libstdc++/libgcc для SteamOS
# portable всё ещё требует libxxhash.so.0 на целевой системе; RUNPATH nix-обёртки остаётся,
# но несуществующие на SteamOS каталоги загрузчик просто игнорирует
BINE_FRAME_SDK_CHECK=1 bash layers/shader_mods/build.sh # + проверка SDK/upscaler ABI как C11/C++20 и -m32
bash layers/shader_mods/tests/test_classify.sh out/layers
bash layers/shader_mods/tests/test_layer_catalog.sh out/layers
bash layers/shader_mods/tests/test_semantic_frame.sh out/layers
bash layers/shader_mods/tests/test_frame_pipeline_sdk.sh out/layers
bash layers/shader_mods/tests/test_implicit_profile.sh out/layers
bash layers/shader_mods/tests/test_descriptor_advanced.sh out/layers
bash layers/shader_mods/tests/test_rt_denoiser.sh out/layers
bash layers/shader_mods/tests/test_upscaler_metaphor.sh out/layers
bash layers/shader_mods/tests/test_mod_ctl.sh out/layers
```

`test_classify.sh` компилирует девятнадцать маленьких шейдеров (полноэкранный VS, MRT, только
глубина, UI, struct-IO UI, tonemap, 3D-LUT tonemap, 8×8 blur, blur с `-g`, апскейлер, TAA,
денойзер с вспомогательными поверхностями, SPD mip-пирамида, скининг, частицы), проверяет
JSON-валидность каждой строки, гоняет офлайн-инструмент и проверяет стадии, признаки и роли;
отдельно проверяет, что данные pipeline превращают «фрагмент без цвета» в теневой проход, MRT в
HDR-таргете — в G-buffer, а один blended-таргет без глубины — в UI. `test_pipeline_roles` там
же проверяет роли по `FrameFacts` (shadow, gbuffer, tonemap, ui_2d, particles).

`test_layer_catalog.sh` — headless Vulkan-клиент через настоящий слой (Mesa ICD, без игры):
создаёт render pass с цветом и глубиной, чисто depth-pass, 4×RGBA16F, dynamic rendering и
compute pipeline, затем записывает и отправляет командный буфер с теневым render-pass и
depth-only dynamic-проходом D32 1024², G-buffer 3×RGBA16F 960×540, dispatch и финальным
полноэкранным проходом 1920×1080; с
`BINE_SHADER_FRAMES=1:1` проверяет строки `frame_pass`/`frame_pipeline`/`frame_dispatch`
(форматы, размеры, `scale`, `swapchain`/`final`, роли) и прежние строки каталога.

`test_semantic_frame.sh` прогоняет реалистичный кадр (half-res HDR G-buffer → compute upscaler →
3D-LUT tonemap → UI) и проверяет роли и `--summary`. `test_frame_pipeline_sdk.sh` собирает
`denoiser_ray.comp`, `libdummy_frame_plugin.so` и headless-клиент, проверяет заголовок SDK как
C11/C++20, классификацию денойзера (`denoiser_ray.comp`; fragment с shadow sampler —
`denoiser_frag.frag` в `test_classify.sh`), все четыре сценария,
fallback, отрицательные `query_caps` (ABI/размер/неизвестный бит) и непрерывный режим: тот же
upscaler-кадр записывается и отправляется дважды в одном процессе без
`BINE_SHADER_CATALOG`/`BINE_SHADER_FRAMES`, а лог плагина показывает `frame=1`, `frame=2` и
`status=executed` на обоих кадрах (readback 42/43 подтверждает, что оригинальные dispatch'и
подавлены). Второй прогон с `BINE_TEST_RESET_POOLS=1` сбрасывает пулы команд и дескрипторов между
кадрами и заново аллоцирует наборы. `test_frame_contract` (там же) проверяет `IN_RENDER_PASS`,
`denoised_output` fragment-денойзера, форматы и битые metadata; `test_descriptor_bindings`
(в `test_classify.sh`) — сортировку/upsert привязок.

`test_implicit_profile.sh` проверяет zero-launch-options путь: passthrough без профиля и env,
`DISABLE_BINE_MODS=1`, активацию dummy-плагина профилем `steam_<id>.conf`/`exe_<basename>.conf`
(без `BINE_FRAME_PIPELINE_PLUGIN`) и приоритет явной переменной над профилем.
`test_descriptor_advanced.sh` — 16k bindless-массив и разрежение выборки, unit
`DescriptorBufferTracker` (BDA/map/XXH3/offsets), живой `VK_EXT_descriptor_buffer` и
headless-прогон через слой с обновлением дескрипторов только через
`vkUpdateDescriptorSetWithTemplate` (каналы `EXACT`, подмена 42/43).
`test_rt_denoiser.sh` — четыре режима RT-плагина: implicit-профиль, env, fallback и direct;
порог — stddev шума ниже более чем в 4 раза, ≥80% контраста границы, сброс истории по
`CAMERA_CUT`, `FALLBACK_NATIVE` без команд при нехватке канала.

`test_upscaler_metaphor.sh` — E2E Scenario 4 и открытого ABI: сцена `320x180 → 640x360` через
настоящий загрузчик (врезка до `ui_2d`, HUD 1:1, motion vectors/reactive mask, PSNR выше bilinear,
`CAMERA_CUT`, dummy-бэкенд через `bine_upscaler_backend_v1_t`, fallback без depth).

`test_mod_ctl.sh` — все подкоманды `bine-mod-ctl` в изолированных `HOME`/XDG: install/uninstall и
portable, `discover-steam --json`, профили, `proton-dll` round-trip с `.bine.orig`/`.bine.bak`,
отказы на защищённые DLL/невалидные значения/активный `wineserver`, `--force`, `--scan-dir`.
