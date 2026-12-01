# `bine` — кроссплатформенный Vulkan мета-движок

> **English version:** [README.md](README.md)

## 1. Что такое `bine`?

`bine` — кроссплатформенный графический Vulkan **мета-движок (meta-engine)**: модульный графический рантайм, ядро трансляции шейдеров, универсальный слой подмены апскейлеров и RT-денойзеров, а также платформа моддинга. Он работает сразу в двух направлениях на базе единой архитектуры:

1. **Нативное исполнение и подключаемые фронтенды** (первый — PlayStation 4 через [`bine-ps4`](https://github.com/deadinside28/bine-ps4) поверх `0BSD` C ABI из [`bine-sdk`](https://github.com/deadinside28/bine-sdk), с расширением под другие консольные и графические фронтенды) — прямой запуск x86-64 кода без эмуляции CPU.
2. **Универсальный Vulkan-слой для обычных ПК-игр (не-PS4: Vulkan / DXVK / VKD3D-Proton — *в активной разработке*):** независимый неявный Vulkan-слой (`VkLayer_bine_shader_mods`), который переносит плагинную архитектуру кадра `bine`, **подмену и инъекцию апскейлеров** (`libbine_upscaler.so`), **подмену RT-денойзеров** (`libbine_rt_denoiser.so`), шейдерные моды и живой оверлей по `Insert` в обычные ПК-игры без правки их бинарников.

Основные подсистемы `bine`:

- **Импорт гостевой памяти и модель когерентности:** отслеживание виртуальной памяти, чанковый/страничный импорт в Vulkan, кэши буферов и текстур, ловушки записи и эпохи когерентности.
- **Конвейер проходов и исполнитель D1:** быстрая запись Vulkan-команд (`GameVkDirect`) с пулом secondary command buffers, плоской подготовкой дескрипторов (`HostPrep` / `Ready`) и совместимым fallback-путём.
- **Универсальный Vulkan-слой для ПК-игр (`layers/shader_mods/`, *WIP*):** (см. [FRAME_PIPELINE_AND_PLUGIN_API.ru.md](docs/FRAME_PIPELINE_AND_PLUGIN_API.ru.md))
  - **Подмена и инъекция апскейлеров в обычные ПК-игры (`libbine_upscaler.so`):** замена штатных апскейлеров либо инъекция синтезированного pre-UI темпорального апскейлера (FSR 3.1 / FSR 4 / DLSS) через переписывание DRS viewport/UV (`drs_viewport` / `swapchain_upscale`), вьюпорт-джиттер, `VK_EXT_graphics_pipeline_library`, `VK_KHR_maintenance5` и fail-safe вето кадра.
  - **Подмена RT-денойзеров (`libbine_rt_denoiser.so`, *WIP*):** перехват проходов денойзинга трассировки лучей в ПК-играх на Vulkan/DXVK/VKD3D через классификацию ролей (`intercept_roles`, `shader_catalog`, `bine-shader-catalog`) для замены встроенных денойзеров на альтернативные или облегчённые реализации.
- **Встроенные апскейлеры и генерация кадров:** FSR 3.1, FSR 4.1.x (включая INT8 Lite для портативных устройств), DLSS-мост и Frame Generation.
- **Модульный транслятор шейдеров (v2):** платформенно-нейтральный SSA IR, структуризатор потока управления, DSL инъекций модов и подключаемые бэкенды генерации кода (сейчас — Vulkan SPIR-V 1.3).
- **Система модов, оверлей и лаунчер:** TOML-манифесты модов, Lua SDK, подпись пакетов Ed25519, ImGui-оверлей с отладчиком кадра (`F8`) и десктопный лаунчер.

---

## 2. Архитектура 3 репозиториев и принцип чистого C ABI

Проект разделяется на три самостоятельных репозитория со строгой изоляцией на этапе сборки и исполнения:

```mermaid
flowchart LR
    subgraph SDK["bine-sdk (0BSD)"]
        H1["include/bine/sdk.h\ninclude/bine/mod_api.h"]
        H2["include/bine/dev_inspector.h\ninclude/bine/dev_module.h"]
        H3["include/bine/frame_plugin.h\ninclude/bine/upscaler_backend_abi.h"]
        H4["include/bine/frontend.h\nframe_pipeline_sdk.h (legacy)"]
    end

    subgraph CORE["bine (LGPL-3.0-or-later)"]
        R["Рендерер и D1-исполнитель"]
        M["Память и когерентность"]
        V["Vulkan-бэкенд и слой"]
        U["Апскейлеры (FSR3/4, DLSS) и FG"]
        T["Ядро транслятора v2 и бэкенд SPIR-V"]
        MOD["Рантайм модов и оверлей"]
    end

    subgraph PS4["bine-ps4 (GPL-3.0-or-later)"]
        L["Загрузчик Orbis ELF/SELF и HLE"]
        G["libGnm (42/42) и PM4 CP"]
        F["GCN-декодер, mem/ и SRT-план"]
        P["Профили и патчи игр PS4"]
    end

    CORE -->|"компиляция: #include"| SDK
    PS4 -->|"компиляция: ТОЛЬКО #include"| SDK
    CORE -.->|"dlopen / LoadLibrary\nBineFrontendGetModule()"| PS4
```

### Правила границ

1. **`bine-sdk` (`0BSD`):** содержит только чистые C99-заголовки (`<stdint.h>`, `<stddef.h>`, опционально `vulkan.h`), минимальный пример фронтенда, примеры модов и инструменты подписи/упаковки Ed25519. Не зависит ни от `bine`, ни от `bine-ps4`.
2. **`bine-ps4` (`GPL-3.0-or-later`):** на этапе компиляции видит **только** `bine-sdk/include` и собственные каталоги. Любой прямой `#include` C++-заголовков `bine` (`LGPL-3.0-or-later`) в `bine-ps4` строго запрещён.
3. **`bine` (`LGPL-3.0-or-later`):** собирает автономные цели ядра (`libbine_core.so`, `bine_shader_core`, `bine-replay`, `bb-gpu-capabilities`, `VkLayer_bine_shader_mods`) без `bine-ps4` и загружает `libbine_ps4.so` / `bine_ps4.dll` динамически (`dlopen` / `LoadLibrary`) по контракту `BineFrontendGetModule` из `include/bine/frontend.h` (при этом монорепо-скрипт `build.sh` по-прежнему собирает `bb-probe` + `libbbgpu.so` вместе с `libbine_ps4.so`).

> **Примечание по границе `v0.1.0`:** В `v0.1.0` репозиторий `bine` поставляет платформенно-нейтральное ядро транслятора (`BineCore`), `bine-host`, `bine-replay` и `VkLayer_bine_shader_mods`, тогда как полный PS4-рантайм и GCN/Vulkan-рендерер (`libbbgpu.so` + `bb-probe`) живут в `bine-ps4` и линкуются с `BineCore` + `BineSdk`.

---

## 3. Лицензионная модель

| Репозиторий | Лицензия | Дополнительные условия и управление |
|---|---|---|
| **`bine`** | `LGPL-3.0-or-later` | GPLv3 §7(b) — сохранение таблицы атрибуции (`AUTHORS.md`), GPLv3 §7(e) — защита имени `bine`, а также явное **исключение для закрытых модов**: пользовательские моды, использующие документированный Mod API (`bine-sdk`), могут распространяться под любой лицензией. Вклад принимается по **CLA + DCO**. |
| **`bine-ps4`** | `GPL-3.0-or-later` | GNU General Public License v3.0 или новее с дополнительными условиями ст. 7 по сохранению атрибуции и имени (`ADDITIONAL_TERMS.md`). Независимый PS4/Orbis фронтенд-модуль, подключаемый строго через `bine-sdk` (`0BSD`). |
| **`bine-sdk`** | `0BSD` | Разрешительная лицензия Zero-Clause BSD (C99 ABI, минимальный пример фронтенда, примеры модов), позволяющая авторам модов, разработчикам фронтендов (DXVK/D3D) и любых плагинов подключать заголовки без лицензионных барьеров. |

*(Опциональные GPL-модули при использовании сторонними разработчиками живут в отдельных репозиториях и отдельных процессах.)*

---

## 4. Карта модулей ядра `bine` (целевая структура)

| Каталог / область в `bine` | Назначение |
|---|---|
| `gpu/layer/`, `gpu/memory/`, `gpu/buffers/` | Импорт гостевой памяти, `page_watch`, эпохи чанков, кэш буферов, модель когерентности |
| `gpu/textures/`, `gpu/render/` | Кэш текстур, конвейер проходов, `PipelineCache`, `Bindless`, `GameVkDirectory` / `GameVkExecute` |
| `gpu/vulkan/`, `layers/shader_mods/` | Примитивы Vulkan (device/swapchain/commands) и универсальный Vulkan-слой модов/DRS |
| `gpu/upscale/`, `gpu/dlss_bridge/`, `gpu/patches/fsr-vulkan/` | Темпоральные апскейлеры (FSR 3.1, FSR 4.1.1 Lite/Quality, DLSS) и Frame Generation |
| `gpu/shader/v2/` (ядро + бэкенды) | Нейтральный CFG-структуризатор, `exec_lift`, SSA IR (`Uniform`/`Varying`), оптимизации, `inject` и бэкенд SPIR-V 1.3 |
| `gpu/shim/` (ядровая часть), `gpu/capture/`, `gpu/common/` | Окно SDL3, ImGui-оверлей, отладчик кадра, захват `.binecap`, TOML-профили знаний |
| `frontends/frame_host/`, `launcher/`, `packaging/` | Хост внешних Vulkan-фронтендов (`libbine_frame.so`), лаунчер, сборка AppImage / Windows |

---

## 5. Принцип чистого C ABI

Любое взаимодействие между репозиториями идёт через плоские C99 POD-структуры и таблицы указателей на функции из `bine-sdk`:

- **Память и ловушки:** `BineGuestMemoryOps` абстрагирует чтение/запись гостевой памяти, клампинг VMA и защиту страниц, чтобы ядро `bine` не зависело от символов `runtime_memory_*` при линковке.
- **Подсказки игр и профили знаний:** специфичные для PS4-игр параметры (`bine-ps4`) передаются в ядро через `BineCoreApi::set_game_hints`, а универсальный TOML-парсер профилей знаний (`Lookup`, `ResolveShaderAlias`) переносится в `bine`, чтобы инъекции шейдеров и Lua-моды работали на всех фронтендах.
- **Граница транслятора шейдеров:** фронтенды декодируют гостевую ISA в нейтральный IR и план ресурсов через C ABI границу (подробнее в [MODULAR_TRANSLATOR.ru.md](docs/MODULAR_TRANSLATOR.ru.md)).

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

## Поддержать проект

Если вы хотите поддержать разработку `bine`:

- **Boosty:** https://boosty.to/deadinside_28/donate
- **Lava.top:** https://app.lava.top/1588995932?tabId=donate
- **Tribute (Telegram):** https://web.tribute.tg/d/U8u
