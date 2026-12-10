# SPDX-License-Identifier: LGPL-3.0-or-later
"""Launcher labels and localized manifest titles."""

import os

ABOUT_DESCRIPTION = (
    "bine is a translation layer. Its three repositories provide the translation core, "
    "Vulkan layer and launcher (bine), the platform frontend, and public interfaces "
    "and examples (bine-sdk)."
)

RU = {
    "PC Games": "ПК игры",
    "Modules": "Модули",
    "About": "О программе",
    "Libraries": "Библиотеки",
    "Refresh": "Обновить",
    "Search games": "Поиск игр",
    "Add game…": "Добавить игру…",
    "Choose a game executable": "Выберите исполняемый файл игры",
    "No games found": "Игры не найдены",
    "Add an executable or install a game in Steam, then refresh.": "Добавьте исполняемый файл или установите игру в Steam, затем обновите список.",
    "Set a games folder in Modules and refresh the library.": "Укажите папку игр в разделе «Модули» и обновите библиотеку.",
    "No matching games": "Нет подходящих игр",
    "Vulkan layer": "Слой Vulkan",
    "Enable bine": "Включить bine",
    "Upscaler": "Апскейлер",
    "Off": "Выключен",
    "Quality preset": "Пресет качества",
    "Quality": "Качество",
    "Balanced": "Баланс",
    "Performance": "Производительность",
    "Ultra Performance": "Максимальная производительность",
    "Custom": "Пользовательский",
    "DRS viewport": "DRS (область рендеринга)",
    "In-game overlay": "Игровой оверлей",
    "Sharpness": "Резкость",
    "Install the Vulkan layer to use these settings.": "Установите слой Vulkan, чтобы применить эти настройки.",
    "FSR 4 requires an installed compatible backend.": "Для FSR 4 требуется установленный совместимый бэкенд.",
    "Launch": "Запуск",
    "Launch command": "Команда запуска",
    "Extra arguments": "Дополнительные аргументы",
    "Frontend profile": "Профиль фронтенда",
    "Set a frontend profile or enter a launch command.": "Укажите профиль фронтенда или команду запуска.",
    "Set a launch command for this game.": "Укажите команду запуска этой игры.",
    "Save": "Сохранить",
    "Play": "Запустить",
    "Saved": "Сохранено",
    "Steam launch options": "Параметры запуска Steam",
    "Copy": "Копировать",
    "Copied": "Скопировано",
    "Connect module…": "Подключить модуль…",
    "Find modules": "Найти модули",
    "Manifest, library or AppImage…": "Манифест, библиотека или AppImage…",
    "Module directory…": "Директория модуля…",
    "Module archive…": "Архив модуля (.tar.zst, .tar.gz, .zip)…",
    "Choose a module archive": "Выберите архив модуля",
    "Modules folder": "Папка модулей",
    "Portable modules folder": "Портативная папка модулей",
    "Open folder": "Открыть папку",
    "Module installed": "Модуль установлен",
    "Using {used} because {readonly} is read-only. Move bine to a writable folder or use --home / BINE_HOME.": "Используется {used}: каталог {readonly} доступен только для чтения. Перенесите bine в папку с правом записи или задайте --home / BINE_HOME.",
    "Choose a module": "Выберите модуль",
    "Choose a module directory": "Выберите директорию модуля",
    "No modules connected": "Модули не подключены",
    "Connect a module to add its game library to the sidebar.": "Подключите модуль, чтобы добавить его библиотеку в боковую панель.",
    "Found locally": "Найдены на компьютере",
    "No new modules found": "Новых модулей не найдено",
    "Connect": "Подключить",
    "Enable module": "Включить модуль",
    "Choose games folder…": "Выбрать папку игр…",
    "Games folder": "Папка игр",
    "Games folder unset": "Папка игр не задана",
    "Remove": "Удалить",
    "Contributors": "Участники",
    "Licenses": "Лицензии",
    "Active modules": "Активные модули",
    "No active modules": "Нет активных модулей",
    "Version {version}": "Версия {version}",
    ABOUT_DESCRIPTION: (
        "bine — прослойка трансляции. В трёх репозиториях находятся ядро трансляции, "
        "слой Vulkan и лаунчер (bine), фронтенд платформы и публичные интерфейсы "
        "с примерами (bine-sdk)."
    ),
    "Open sidebar": "Открыть боковую панель",
    "Operation failed": "Не удалось выполнить действие",
    "Game process exited with status {status}": "Процесс игры завершился с кодом {status}",
    "Could not read the library": "Не удалось прочитать библиотеку",
}


def language():
    locale = os.environ.get("LC_ALL") or os.environ.get("LC_MESSAGES") or os.environ.get("LANG", "")
    return "ru" if locale.lower().split(".")[0].split("_")[0].split("-")[0] == "ru" else "en"


def tr(message, **values):
    text = RU.get(message, message) if language() == "ru" else message
    return text.format(**values) if values else text


def localized(text):
    return text if isinstance(text, str) else (
        text.get(language()) or text.get("en") or next(iter(text.values()))
    )
