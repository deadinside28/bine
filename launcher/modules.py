# SPDX-License-Identifier: LGPL-3.0-or-later
"""Module manifests, discovery and the persistent registry."""

from dataclasses import asdict, replace
import os
from pathlib import Path
import re
import shlex

from .module_provider import LaunchOptions, Module, ModuleProvider
from .providers.catalog import CatalogProvider
from .providers.ps4 import Ps4Provider
from .storage import config_dir, data_dir, read_json, write_json

MANIFEST = "bine_module.json"
PROVIDERS: dict[str, ModuleProvider] = {provider.id: provider for provider in (CatalogProvider(), Ps4Provider())}


def _text(entry, key, default=""):
    value = entry.get(key, default)
    if not isinstance(value, str) or "\0" in value:
        raise ValueError(f"{key}: expected text")
    return value


def _path(value, base):
    return str((base / Path(value).expanduser()).resolve()) if value else ""


def _module(entry, base):
    if not isinstance(entry, dict):
        raise ValueError("Module manifest must be a JSON object")
    identifier = _text(entry, "id")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", identifier) or identifier == "pc":
        raise ValueError("id: expected a unique lowercase module identifier")
    kind = _text(entry, "kind", "frontend")
    provider = _text(entry, "provider", "catalog")
    if kind != "frontend" or provider not in PROVIDERS:
        raise ValueError(f"Unsupported module kind or provider: {kind}/{provider}")
    titles = entry.get("tab_title", identifier)
    if not (isinstance(titles, str) and titles or isinstance(titles, dict) and titles
            and all(isinstance(title, str) and title.strip() for title in titles.values())):
        raise ValueError("tab_title: expected text or a locale-to-title object")
    if isinstance(titles, dict):
        titles = {key.lower(): value for key, value in titles.items()}
    command = entry.get("launcher_cmd", [])
    if isinstance(command, str):
        command = shlex.split(command)
    if not isinstance(command, list) or not all(isinstance(arg, str) and "\0" not in arg
                                                for arg in command):
        raise ValueError("launcher_cmd: expected an argument array or a command line")
    if command and not command[0]:
        raise ValueError("launcher_cmd: expected an executable")
    if command and "/" in command[0]:
        command[0] = _path(command[0], base)
    enabled = entry.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError("enabled: expected a boolean")
    return Module(identifier, _text(entry, "name", identifier), titles,
                  _text(entry, "icon", "applications-games-symbolic"), _text(entry, "version"),
                  kind, provider, _path(_text(entry, "library_path"), base), tuple(command),
                  _path(_text(entry, "games_dir"), base), enabled, _text(entry, "source"))


def load_manifest(path):
    path = Path(path).resolve()
    entry = read_json(path, None)
    if entry is None:
        raise FileNotFoundError(path)
    return replace(_module(entry, path.parent), source=str(path))


def module_from_path(path):
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.casefold() == ".json" and path.is_file():
        return load_manifest(path)
    manifest = path / MANIFEST if path.is_dir() else path.with_name(MANIFEST)
    if manifest.is_file():
        module = load_manifest(manifest)
        if path.suffix.casefold() == ".so":
            if module.library_path and Path(module.library_path) != path:
                raise ValueError("The adjacent manifest describes another library")
            module = replace(module, library_path=str(path))
        return module
    for provider in PROVIDERS.values():
        if module := provider.attach(path):
            return module
    raise ValueError(f"Expected {MANIFEST} or a supported frontend: {path.name}")


def discover_modules():
    roots = [data_dir() / "modules"]
    roots.extend(Path(root) / "bine/modules"
                 for root in (os.environ.get("XDG_DATA_DIRS") or "/usr/local/share:/usr/share").split(":")
                 if root)
    found = {}
    for root in roots:
        for path in [root / MANIFEST, *sorted(root.glob(f"*/{MANIFEST}"))]:
            if path.is_file():
                try:
                    module = load_manifest(path)
                except (OSError, ValueError):
                    continue
                found.setdefault(module.id, module)
    for provider in PROVIDERS.values():
        for module in provider.detect():
            found.setdefault(module.id, module)
    return list(found.values())


class ModuleRegistry:
    def __init__(self, path=None):
        self.path = Path(path) if path is not None else config_dir() / "modules.json"
        entries = read_json(self.path, [])
        if not isinstance(entries, list):
            raise ValueError("modules.json: expected a list of modules")
        modules = [_module(entry, self.path.parent) for entry in entries]
        self.modules = {module.id: module for module in modules}

    @property
    def active(self):
        return [module for module in self.modules.values() if module.enabled]

    def _save(self, modules):
        write_json(self.path, [asdict(module) for module in modules.values()])
        self.modules = modules

    def connect(self, source):
        module = source if isinstance(source, Module) else module_from_path(source)
        module = replace(module, enabled=True)
        self._save({**self.modules, module.id: module})
        return module

    def update(self, module_id, **changes):
        module = replace(self.modules[module_id], **changes)
        self._save({**self.modules, module_id: module})

    def remove(self, module_id):
        self._save({key: value for key, value in self.modules.items() if key != module_id})


class ModuleGameSettings:
    def __init__(self, path=None):
        self.path = Path(path) if path is not None else config_dir() / "module_games.json"

    def _entries(self):
        entries = read_json(self.path, {})
        if not isinstance(entries, dict) or not all(isinstance(item, dict) for item in entries.values()):
            raise ValueError("module_games.json: expected game options grouped by module")
        return entries

    def load(self, module, game):
        options = self._entries().get(module.id, {}).get(game.id, {})
        if not isinstance(options, dict) or not all(isinstance(value, str) for value in options.values()):
            raise ValueError("module_games.json: expected text options")
        return LaunchOptions(**options)

    def save(self, module, game, options):
        entries = self._entries()
        entries.setdefault(module.id, {})[game.id] = asdict(options)
        write_json(self.path, entries)
