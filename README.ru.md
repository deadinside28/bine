<p align="left">
  <a href="https://discord.gg/hgdauHFrM">
    <img src="https://img.shields.io/badge/Discord-%D0%9D%D0%B0%D1%88%20%D1%81%D0%B5%D1%80%D0%B2%D0%B5%D1%80-5865F2?style=for-the-badge&logo=discord&logoColor=white" alt="Наш Discord-сервер" height="36" />
  </a>
</p>

# `bine` — кроссплатформенный мета-движок и прослойка трансляции

> **English version:** [README.md](README.md)

## 1. Что такое `bine`?

`bine` — кроссплатформенный мета-движок и прослойка трансляции. Vulkan — первый и текущий графический бэкенд.

Проект объединяет модульный транслятор шейдеров, универсальный графический слой для ПК и портативный лаунчер с подключаемыми фронтендами. Первый фронтенд, [`bine-ps4`](https://github.com/deadinside28/bine-ps4), запускает код x86-64 нативно и подключается через C99 ABI [`bine-sdk`](https://github.com/deadinside28/bine-sdk).

### Демонстрация — универсальный ПК-слой (*Metaphor: ReFantazio*, переключение `Spatial` ↔ `FSR 4` на лету)

[![Metaphor: ReFantazio — переключение апскейлера на лету в слое bine (Spatial ↔ FSR 4)](https://github.com/deadinside28/bine/releases/download/v0.1.0/metaphor-upscaler-demo.webp)](https://github.com/deadinside28/bine/releases/download/v0.1.0/metaphor-upscaler-demo.mp4)

<sub>Внутриигровой оверлей по `Insert` (`Metaphor_ReFantazio.conf`, DRS `960×540 → 2560×1080`). Нажмите на превью, чтобы открыть полное видео в 60 FPS (MP4).</sub>

### Навигация по инженерной документации

- **[Архитектура ПК-слоя Vulkan (`docs/PC_VULKAN_LAYER.ru.md`)](docs/PC_VULKAN_LAYER.ru.md):** двухслотовый явный/неявный перехват, DRS на RADV `VK_EXT_descriptor_heap` (`DrsHeap` + `DrsSpirv::RewriteHeapTable`), кейс *Metaphor: ReFantazio* (DX11/DXVK) и шаблон профилей ПК-игр.
- **[Пути интеграции апскейлеров (`docs/UPSCALER_INTEGRATION_PATHS.ru.md`)](docs/UPSCALER_INTEGRATION_PATHS.ru.md):** Схемы интеграции апскейлинга и источники входных данных.
- **[Конвейер кадра и единый C99 Plugin ABI (`docs/FRAME_PIPELINE_AND_PLUGIN_API.ru.md`)](docs/FRAME_PIPELINE_AND_PLUGIN_API.ru.md):** спецификация контрактов `include/bine/frame_plugin.h` и `include/bine/upscaler_backend_abi.h`.
- **[Модульный транслятор шейдеров v2 (`docs/MODULAR_TRANSLATOR.ru.md`)](docs/MODULAR_TRANSLATOR.ru.md):** завершённое физическое разделение ядра и фронтенда через `include/bine/shader_frontend_abi.h`, `V2Ready` и 4-кэшевая GPL-прекомпиляция.
- **[Статус и возможности — декабрь 2026 (`docs/STATUS_AND_CAPABILITIES.ru.md`)](docs/STATUS_AND_CAPABILITIES.ru.md):** актуальные замеры на ПК и Steam Deck, статус D1 / Zero-CP и текущие задачи для контрибьюторов.

Основные подсистемы `bine`:

- **Импорт гостевой памяти и модель когерентности:** отслеживание диапазонов виртуальной памяти, чанковый/страничный импорт в Vulkan, кэши буферов и текстур, GPU-сканер отказов и эпохи когерентности (`gpu/memory/`, `gpu/buffers/`, `gpu/textures/`, `gpu/resources/`).
- **Примитивы рендера, GPL и Bindless:** пул вторичных командных буферов (`vk_game_secondaries.cpp`), глобальные bindless-массивы (`bindless.cpp`), 4-частный `GplManager` (`LinkFast` + `LinkOptimized`) и дисковые кэши (`gpu/render/`).
- **Универсальный графический слой для ПК (`layers/shader_mods/`):** DRS (`drs_viewport`, `VK_EXT_descriptor_heap`), инъекция FSR 3.1 и FSR 4, игровой оверлей по `Insert` и встроенные шаблоны профилей игр.
- **Встроенные апскейлеры и генерация кадров (`gpu/upscale/`):** портативный Vulkan FSR 3.1 (`TemporalUpscaler`), FSR 4 / FSR 4.1.1 (`Fsr4Upscaler`, `Fsr411::Upscaler` FP8/INT8/INT8-Lite), мост DLSS (`gpu/dlss_bridge/`), SMAA, VBAO и Frame Generation.
- **Модульный транслятор шейдеров (`v2`, `gpu/shader/`):** платформенно-нейтральный структуризатор CFG (`exec_lift`), `Uniform`/`Varying` SSA IR (`BineShaderRegisterModel`), DSL инъекций модов и генератор Vulkan SPIR-V 1.3 (`bine_shader_core`) с нулём зависимостей от GCN/PS4.

---

## Дорожная карта

### Реализовано

- Модульный транслятор шейдеров `v2` и полная предварительная компиляция графических конвейеров через `VK_EXT_graphics_pipeline_library`.
- Универсальный графический слой для ПК на Vulkan с DRS (`drs_viewport` и `VK_EXT_descriptor_heap`), инъекцией FSR 3.1 / FSR 4, игровым оверлеем по `Insert` и встроенными шаблонами профилей.
- Портативный лаунчер GTK4 (`bine-x86_64.AppImage`) устанавливает слой при первом запуске без дополнительных параметров запуска игр. Загрузчик подключает модули через чистый C99 ABI `bine-sdk`. Первый фронтенд — `bine-ps4`.

### Ближайшие задачи и текущая работа

- Стабилизация и расширение набора профилей ПК-игр.
- Доработка `bine-ps4` и поддержка большего числа игр.
- Доработка установки и запуска на Windows и SteamOS.

### В планах, ищем участников

- Замена встроенных апскейлеров в играх.
- Интеграция и проверка RT-денойзинга в играх. Есть отдельный прототип плагина `libbine_rt_denoiser.so` и тест Vulkan.
- Дополнительные графические бэкенды, включая Metal для macOS и iOS, и поддержка Android.
- Фронтенды для других платформ.

---

## 2. Архитектура 3 репозиториев и физическая C99 ABI-изоляция

По состоянию на декабрь 2026 года физический разрез на 3 репозитория полностью завершён и жёстко контролируется version-скриптами линковщика (`cmake/bine_core.map` и `cmake/bine_ps4.map`):

```mermaid
flowchart LR
    subgraph SDK["bine-sdk (ccb63cf, 0BSD — 14 заголовков C99)"]
        H1["base.h · sdk.h · mod_api.h\ndev_inspector.h · dev_module.h"]
        H2["frontend.h · shader_frontend_abi.h\nframe_plugin.h · upscaler_backend_abi.h\nframe_pipeline_sdk.h"]
        H3["gpu_vulkan_abi.h · gpu_resources_abi.h\ngpu_upscale_abi.h · gpu_render_abi.h"]
    end

    subgraph CORE["bine (db88b7b, LGPL-3.0-or-later + MIT слой)"]
        LIB["libbine_core.so (15 C-символов через cmake/bine_core.map)\nVulkan · Resources · Upscale · Render · Shader Core · VMA (5)"]
        SH["bine_shader_core (gpu/shader/)\nCFG · SSA IR · Mod DSL · SPIR-V 1.3"]
        LAY["VkLayer_bine_shader_mods (layers/shader_mods/, MIT)\nDRS Heap/Viewport · libbine_upscaler.so · FSR 3.1 / FSR 4"]
        HOST["bine-host · bine-replay · bb-gpu-capabilities"]
    end

    subgraph PS4["bine-ps4 (2b544cb, GPL-3.0-or-later)"]
        FE["libbine_ps4.so (4 C-символа через cmake/bine_ps4.map)\nBineFrontendGetModule + 3 символа bine_dev_*"]
        ORB["Загрузчик Orbis ELF/SELF · HLE · libGnm · Zero-CP / D1"]
        GCN["gpu/gcn/ и gpu/platforms/ps4/shader/v2/\nДекодер GCN · План SRT · V2Ready"]
    end

    CORE -->|"компиляция: #include"| SDK
    PS4 -->|"компиляция: ТОЛЬКО #include\n(НОЛЬ C++-заголовков bine)"| SDK
    HOST -.->|"dlopen / LoadLibrary\nBineFrontendGetModule()"| FE
    FE -.->|"Чистые C99-таблицы\nbine_gpu_*_get_api / bine_shader_core_get_api"| LIB
```

### Правила границ и изоляции символов

1. **`bine-sdk` (`ccb63cf`, `0BSD`):** содержит **14 чистых C99 ABI-заголовков** в `include/bine/` (`base.h`, `sdk.h`, `mod_api.h`, `dev_inspector.h`, `dev_module.h`, `frontend.h`, `frame_plugin.h`, `frame_pipeline_sdk.h`, `upscaler_backend_abi.h`, `shader_frontend_abi.h`, `gpu_vulkan_abi.h`, `gpu_resources_abi.h`, `gpu_upscale_abi.h`, `gpu_render_abi.h`). Не зависит ни от `bine`, ни от `bine-ps4`.
2. **`bine` (`db88b7b`, `LGPL-3.0-or-later`; `layers/shader_mods/` `MIT`):** собирается полностью автономно (`libbine_core.so`, `bine_shader_core`, `bine-host`, `bine-replay`, `bb-gpu-capabilities`, `VkLayer_bine_shader_mods`) без `bine-ps4`. Согласно `cmake/bine_core.map`, библиотека `libbine_core.so` экспортирует **ровно 15 C-символов** (ноль манглированных `_Z*` C++-символов):
   - 5 точек получения C99 API подсистем: `bine_gpu_vulkan_get_api`, `bine_gpu_resources_get_api`, `bine_gpu_upscale_get_api`, `bine_gpu_render_get_api`, `bine_shader_core_get_api`;
   - 5 функций регистрации мостов хоста: `bine_core_host_register_guest_memory`, `bine_core_host_register_mod_host`, `bine_core_host_register_game_hints`, `bine_core_host_register_runtime_services`, `bine_core_host_ensure_standalone_core_api`;
   - 5 функций C API аллокатора VMA над `BineGpuVmaAllocator`: `vmaCreateBuffer`, `vmaCreateImage`, `vmaDestroyBuffer`, `vmaDestroyImage`, `vmaInvalidateAllocation`.
3. **`bine-ps4` (`2b544cb`, `GPL-3.0-or-later`):** фронтенд прослойки трансляции PlayStation 4 / Orbis. Содержит **ноль** `#include` C++-заголовков `bine` (на этапе сборки видит исключительно `0BSD` C99-заголовки `bine-sdk` и собственные каталоги). Согласно `cmake/bine_ps4.map`, `libbine_ps4.so` экспортирует **ровно 4 C-символа**: `BineFrontendGetModule`, `bine_dev_register_module`, `bine_dev_register_export` и `bine_dev_log_stub`.

---

## 3. Лицензионная модель

Полные тексты лицензий приведены в [LICENSE](LICENSE) (LGPLv3) и [LICENSES/GPL-3.0-or-later.txt](LICENSES/GPL-3.0-or-later.txt) (GPLv3, на которую ссылается LGPLv3). Дополнительные условия приведены в [ADDITIONAL_TERMS.md](ADDITIONAL_TERMS.md).

| Репозиторий | Лицензия | Дополнительные условия и управление |
|---|---|---|
| **`bine`** | `LGPL-3.0-or-later` (`layers/shader_mods/` — `MIT`) | GPLv3 §7(b) — сохранение таблицы атрибуции (`AUTHORS.md`), GPLv3 §7(e) — защита имени `bine` (`ADDITIONAL_TERMS.md`), а также явное **исключение для закрытых модов (Mod Exception)**: пользовательские моды, использующие документированный Mod API (`bine-sdk`), могут распространяться под любой лицензией. |
| **`bine-ps4`** | `GPL-3.0-or-later` | GNU General Public License v3.0 или новее с дополнительными условиями ст. 7 по сохранению атрибуции и имени (`ADDITIONAL_TERMS.md`). Независимый PS4/Orbis фронтенд прослойки трансляции, подключаемый строго через `bine-sdk` (`0BSD`). |
| **`bine-sdk`** | `0BSD` | Разрешительная лицензия Zero-Clause BSD (14 C99 ABI-заголовков, минимальный пример фронтенда, примеры модов), позволяющая авторам модов, разработчикам фронтендов и сторонних плагинов кадра подключать заголовки без лицензионных барьеров. |

*(Опциональные GPL-модули при использовании сторонними разработчиками изолированы за границей `0BSD` C99 ABI либо живут в отдельных репозиториях и отдельных процессах.)*

---

## 4. Карта модулей ядра `bine`

| Каталог / область в `bine` | Назначение |
|---|---|
| `include/bine/`, `cmake/bine_core.map` | 14 `0BSD` C99-заголовков SDK и строгий скрипт экспорта 15 C-символов `libbine_core.so` |
| `gpu/vulkan/` | Устройство/экземпляр Vulkan 1.3, swapchain, timeline-семафоры, пулы команд и staging, descriptor heap, `NvEmulation` и `gpu_vulkan_c_abi.cpp` |
| `gpu/memory/`, `gpu/buffers/`, `gpu/textures/`, `gpu/resources/` | Эпохи чанков, когерентность памяти, буферы VMA, GPU-сканер отказов, хостовые образы, блиттер/тайлер, подмена текстур и `gpu_resources_c_abi.cpp` |
| `gpu/render/` | Пулы bindless-дескрипторов, `GplManager` (`LinkFast` / `LinkOptimized`), `gpl_spirv_cache.cpp`, `gpl_pipeline_cache.cpp`, вторичные командные буферы и `gpu_render_c_abi.cpp` |
| `gpu/upscale/`, `gpu/dlss_bridge/`, `gpu/third_party/fsr-vulkan/` | `TemporalUpscaler` (FSR 3.1 / TAA / FSR 1), `Fsr4Upscaler`, `Fsr411::Upscaler`, `FsrAmd`, `Dlss`, `FrameGeneration`, `CameraMotion`, `ObjectMotion`, `SceneTargets`, `Smaa`, `Vbao` и `gpu_upscale_c_abi.cpp` |
| `gpu/shader/core/`, `gpu/shader/v2/` | `bine_shader_core`: C99-мост (`shader_c_abi.cpp`), структуризатор CFG и `exec_lift`, `Uniform`/`Varying` SSA IR, DSL инъекций модов и генератор SPIR-V 1.3 |
| `layers/shader_mods/` | Универсальный ПК-слой Vulkan (`VkLayer_bine_shader_mods` / `VK_LAYER_BINE_implicit`), `DrsHeap`, `DrsViewport`, `DrsSpirv`, `libbine_upscaler.so`, `libbine_upscaler_fsr3.so` и `layers/shader_mods/tools/bine-mod-ctl` |
| `gpu/shim/`, `gpu/capture/`, `gpu/common/`, `tools/` | Загрузчик фронтендов (`bine_frontend_loader.cpp`), мост хоста (`bine_host_bridge.cpp`), захват/реплей `.binecap`, `tools/bine_host.cpp`, `tools/bine_replay.cpp` и `tools/gpu_capabilities.c` |

---

## 5. Ключевой принцип архитектуры: чистый C99 ABI между всеми подсистемами

Любое взаимодействие между ядром `bine`, фронтендами прослойки трансляции (`bine-ps4`) и внешними плагинами кадра/апскейлеров проходит исключительно через версионированные C99 POD-таблицы (`struct_size` / `abi_version`) из `include/bine/`:

- **C99-таблицы Vulkan, ресурсов, рендера и апскейла:** `gpu_vulkan_abi.h` (`bine_gpu_vulkan_get_api`), `gpu_resources_abi.h` (`bine_gpu_resources_get_api`), `gpu_render_abi.h` (`bine_gpu_render_get_api`) и `gpu_upscale_abi.h` (`bine_gpu_upscale_get_api`) работают через непрозрачные дескрипторы (`BineGpuInstanceHandle`, `BineTemporalUpscalerHandle`, `BineGplManagerHandle` и др.) без зависимости от раскладки C++-классов.
- **Сервисы хоста и мосты гостевой памяти:** структуры `BineGuestMemoryOps`, `BineModHostOps`, `BineGameHints` и `BineRuntimeServicesOps` (`include/bine/frontend.h`, `gpu/shim/bine_host_bridge.cpp`) регистрируют ловушки страниц гостевой памяти и профили знаний игр без прямой линковки ядра к символам фронтенда.
- **Граница транслятора шейдеров:** фронтенды декодируют гостевую ISA в `bine_shader_core` строго через `include/bine/shader_frontend_abi.h` (`BineShaderFrontendGetVtable` ↔ `bine_shader_core_get_api` и `BineSpirvCustomEmitterVtable`; подробнее в [docs/MODULAR_TRANSLATOR.ru.md](docs/MODULAR_TRANSLATOR.ru.md)).
- **Граница плагинов кадра и бэкендов апскейлеров:** `include/bine/frame_plugin.h` (`BineFramePluginGetVtable`) и `include/bine/upscaler_backend_abi.h` (`bine_upscaler_backend_get_v1`) изолируют внешние апскейлеры (FSR 3.1.4, FSR 4, XeSS) от LGPL-бинарников ядра (см. [docs/PC_VULKAN_LAYER.ru.md](docs/PC_VULKAN_LAYER.ru.md) и [docs/UPSCALER_INTEGRATION_PATHS.ru.md](docs/UPSCALER_INTEGRATION_PATHS.ru.md)).

---

## 6. Авторы, AI-ассистенты и контрибьюторы

### Автор проекта и AI-ассистенты

| Участник | Роль |
|---|---|
| [@deadinside28](https://github.com/deadinside28) | Автор проекта и ведущий мейнтейнер |
| [@claude](https://github.com/claude) (`Claude Opus 5.5 / Sonnet 5.5`) | Архитектура, глубокие аудиты, транслятор v2, код-ревью |
| [Gemini 4](https://github.com/apps/gemini-code-assist) (`gemini-code-assist[bot]`) | Оркестрация, оптимизации GPU/CPU, верификация, SDK и упаковка |
| [DeepSeek](https://github.com/deepseek-ai) | Реализация, проходы оптимизации, тесты |
| [OpenAI Codex](https://github.com/apps/chatgpt-codex-connector) (`chatgpt-codex-connector[bot]`) | Реализация и инструменты |

*(Подробная методология и статистика коммитов: [AI_WORKFLOW.ru.md](docs/AI_WORKFLOW.ru.md).)*

### Контрибьюторы `bbport` и форков сообщества

Множество исправлений, идей, переводов и доработок из PR и форков `bbport` напрямую помогли `bine`:

| Контрибьютор | Ключевой вклад |
|---|---|
| [@AndiMajore](https://github.com/AndiMajore) | `fsr4cap`, изоляция ImGui в `libbbgpu.so`, GX-хип 1 MiB, FIFO Relaxed, SnormNz |
| [@whp199](https://github.com/whp199) | Detiler в VRAM, защита сабмитов при пересоздании swapchain, гостевые хуки, occlusion guard |
| [@unTanana](https://github.com/unTanana) | DLSS Super Resolution на Linux, поиск DLC, FSR 4.1.1 AppImage, retail-профили |
| [@SrShadowy](https://github.com/SrShadowy) | Движковые и buffer-cache защиты, каталог шейдеров, UX/ввод и Linux-фиксы |
| [@ayozetr](https://github.com/ayozetr) | Проверки образа игры, 60 FPS eboot, FPU state, фиксы высокого FPS, zero-fill SRT |
| [@adds39939](https://github.com/adds39939) | DLSS Frame Generation и NVIDIA Reflex |
| [@Supermedo](https://github.com/Supermedo) | Раскладка Windows-лаунчера и улучшения из Windows-форка |
| [@Awakenchan](https://github.com/Awakenchan) | Идеи асинхронного пайплайна и исследования рантайма |
| [@andrR89](https://github.com/andrR89) | Корректное закрытие swapchain через `oldSwapchain` (фикс краша NVIDIA Wayland) |
| [@msisovic](https://github.com/msisovic) | Дескрипторы гостевых потоков `< 40 бит`, исправление дедлоков загрузки |
| [@axpico](https://github.com/axpico) | Ожидание вытесненных текстур при заполнении VRAM |
| [@iannitram](https://github.com/iannitram) | Запрет размещения FSR 3.1 в защищённой памяти |
| [@wheat32](https://github.com/wheat32) | Увеличенные графические хипы под текстур-паки |
| [@Aryxa](https://github.com/Aryxa), [@Obrikash](https://github.com/Obrikash), [@guitaripod](https://github.com/guitaripod) | `libcuda` и опциональные расширения DLSS, фикс `BB_FSR4_STATS` |
| [@SaeedShow](https://github.com/SaeedShow), [@Bainianzzz](https://github.com/Bainianzzz), [@ArenaMMORPG](https://github.com/ArenaMMORPG), [@lapothecary](https://github.com/lapothecary) | Нативный обзор мышью, раскладка, мёртвые зоны стиков, NOP авто-поворота камеры |
| [@guutol](https://github.com/guutol) | Рантайм трофеев и `trophies.jsonl` |
| [@SrDeTs](https://github.com/SrDeTs), [@IgorWarzocha](https://github.com/IgorWarzocha), [@Qiming-Liu](https://github.com/Qiming-Liu), [@AyrtonSanabio](https://github.com/AyrtonSanabio), [@Sarxzer](https://github.com/Sarxzer), [@hideoneric](https://github.com/hideoneric), [@JuanraCM](https://github.com/JuanraCM), [@itachi-re](https://github.com/itachi-re) | Переводы лаунчера (PT-BR, ZH-CN, FR), выбор языка, экспорт логов, `nix-shell` |
| [@Teefpyre](https://github.com/Teefpyre), [@nick24051998](https://github.com/nick24051998), [@PabloVSouza](https://github.com/PabloVSouza), [@godlyfast](https://github.com/godlyfast), [@GoncaloLobo0](https://github.com/GoncaloLobo0), [@CharlExMachina](https://github.com/CharlExMachina), `ethan`, `Carlos Eduardo Pérez Villanueva`, `Tobias Winkler` | Фиксы ядра/рендера, графики/UX и высокого FPS из форков сообщества |

Полная таблица авторов и upstream-проектов (`shadPS4`, `FreeBSD`, `yuzu`, `RPCS3`, `sirit`, `VMA`, `AMD FidelityFX`, `Khronos`) — в [AUTHORS.md](AUTHORS.md).

---

## Сообщество

- **Discord:** https://discord.gg/hgdauHFrM

## Поддержать проект

Если вы хотите поддержать разработку `bine`:

- **Boosty:** https://boosty.to/deadinside_28/donate
- **Lava.top:** https://app.lava.top/1588995932?tabId=donate
- **Tribute (Telegram):** https://web.tribute.tg/d/U8u
