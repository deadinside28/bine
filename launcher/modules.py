# SPDX-License-Identifier: LGPL-3.0-or-later
"""Module manifests, discovery and the persistent registry."""

from dataclasses import asdict, replace
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import zipfile

from .module_provider import LaunchOptions, Module, ModuleProvider
from .providers.catalog import CatalogProvider
from .providers.ps4 import Ps4Provider
from .storage import config_dir, modules_dir, portable_root, read_json, write_json

MANIFEST = "bine_module.json"
MODULE_ABI_VERSION = 1  # BINE_DEV_MODULE_ABI_VERSION in include/bine/dev_module.h
ARCHIVE_SUFFIXES = (".tar.zst", ".tar.gz", ".tgz", ".zip")
PROVIDERS: dict[str, ModuleProvider] = {provider.id: provider for provider in (CatalogProvider(), Ps4Provider())}


def _text(entry, key, default=""):
    value = entry.get(key, default)
    if not isinstance(value, str) or "\0" in value:
        raise ValueError(f"{key}: expected text")
    return value


def _path(value, base):
    return str((base / Path(value).expanduser()).resolve()) if value else ""


def _authors(entry):
    """`authors` (or `credits`) of a manifest: a text or a list of texts, as a tuple."""
    value = entry.get("authors", entry.get("credits", ()))
    if isinstance(value, str):
        value = (value,)
    if not isinstance(value, (list, tuple)) or not all(isinstance(item, str) and "\0" not in item
                                                       for item in value):
        raise ValueError("authors: expected text or a list of texts")
    return tuple(item.strip() for item in value if item.strip())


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
                  _path(_text(entry, "games_dir"), base), enabled, _text(entry, "source"), _authors(entry))


def check_abi(manifest_path):
    """Reject manifests built for another module ABI; a missing field means the current one."""
    entry = read_json(Path(manifest_path), None)
    abi = entry.get("abi_version", MODULE_ABI_VERSION) if isinstance(entry, dict) else None
    if abi is not None and (type(abi) is not int or abi != MODULE_ABI_VERSION):
        raise ValueError(f"Unsupported module ABI version {abi!r} (launcher supports {MODULE_ABI_VERSION})")


def is_archive(path):
    return Path(path).name.casefold().endswith(ARCHIVE_SUFFIXES)


def _extract(archive, destination):
    name = Path(archive).name.casefold()
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive) as bundle:
            root = destination.resolve()
            for member in bundle.namelist():
                if not (destination / member).resolve().is_relative_to(root):
                    raise ValueError(f"Unsafe path in archive: {member}")
            bundle.extractall(destination)
    elif name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(archive) as bundle:
            root = destination.resolve()
            for member in bundle.getmembers():
                if Path(member.name).is_absolute() or ".." in Path(member.name).parts:
                    raise ValueError(f"Unsafe path in archive: {member.name}")
                if not (destination / member.name).resolve().is_relative_to(root):
                    raise ValueError(f"Unsafe path in archive: {member.name}")
            # Allow internal symlinks (e.g. /nix/store/... inside unpacked Nix module bundles)
            # while member paths themselves are strictly validated above.
            bundle.extractall(destination, filter="fully_trusted")
    elif name.endswith(".tar.zst"):
        # Stdlib tarfile has no zstd before Python 3.14; the system tar handles it.
        listing = subprocess.run(["tar", "--zstd", "-tf", str(archive)], capture_output=True, text=True)
        if listing.returncode:
            raise ValueError(f"Cannot read archive: {listing.stderr.strip() or archive}")
        for member in listing.stdout.splitlines():
            if Path(member).is_absolute() or ".." in Path(member).parts:
                raise ValueError(f"Unsafe path in archive: {member}")
        unpack = subprocess.run(["tar", "--zstd", "-xf", str(archive), "-C", str(destination),
                                 "--no-same-owner", "--no-same-permissions"],
                                capture_output=True, text=True)
        if unpack.returncode:
            raise ValueError(f"Cannot unpack archive: {unpack.stderr.strip()}")
    else:
        raise ValueError(f"Unsupported archive: {Path(archive).name}")


def _manifest_root(directory):
    if (directory / MANIFEST).is_file():
        return directory
    children = [child for child in directory.iterdir() if not child.name.startswith(".")]
    if len(children) == 1 and (children[0] / MANIFEST).is_file():
        return children[0]
    raise ValueError(f"The module has no {MANIFEST}")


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
    roots = [modules_dir()]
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

    def _portable(self, value):
        """Store paths inside the portable root relative to the registry, so the folder can move."""
        root = portable_root().resolve()
        if value and Path(value).is_absolute() and Path(value).is_relative_to(root):
            return os.path.relpath(value, self.path.parent.resolve())
        return value

    def _entry(self, module):
        entry = asdict(module)
        for key in ("library_path", "games_dir"):
            entry[key] = self._portable(entry[key])
        command = list(entry["launcher_cmd"])
        if command and "/" in command[0]:
            command[0] = self._portable(command[0])
        entry["launcher_cmd"] = command
        return entry

    def _save(self, modules):
        write_json(self.path, [self._entry(module) for module in modules.values()])
        self.modules = modules

    def install(self, source, target_dir=None):
        """Unpack an archive or copy a module directory into <portable_root>/modules/<id>/."""
        source = Path(source).expanduser().resolve()
        if not source.exists():
            raise FileNotFoundError(source)
        if not (source.is_dir() or is_archive(source)):
            raise ValueError("Expected a module archive (.tar.zst, .tar.gz, .zip) or a directory")
        modules = Path(target_dir) if target_dir is not None else modules_dir()
        modules.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".incoming-", dir=modules) as scratch:
            staged = Path(scratch) / "module"
            if source.is_dir():
                if not (source / MANIFEST).is_file():
                    raise ValueError(f"The module has no {MANIFEST}")
                shutil.copytree(source, staged, symlinks=True)
            else:
                staged.mkdir()
                _extract(source, staged)
                staged = _manifest_root(staged)
            check_abi(staged / MANIFEST)
            module = load_manifest(staged / MANIFEST)
            destination = modules / module.id
            if destination.exists():
                if not destination.is_dir() or destination.is_symlink():
                    raise ValueError(f"{destination} is not a module directory")
                shutil.rmtree(destination)
            shutil.move(str(staged), str(destination))
        module = load_manifest(destination / MANIFEST)
        return self.connect(module)

    def connect(self, source):
        module = source if isinstance(source, Module) else module_from_path(source)
        module = replace(module, enabled=True)
        self._save({**self.modules, module.id: module})
        return module

    def update(self, module_id, **changes):
        module = replace(self.modules[module_id], **changes)
        self._save({**self.modules, module_id: module})

    def remove(self, module_id, target_dir=None):
        """Unregister a module and delete its files only when they live in <portable_root>/modules."""
        modules = (Path(target_dir) if target_dir is not None else modules_dir()).resolve()
        folder = modules / module_id
        self._save({key: value for key, value in self.modules.items() if key != module_id})
        if folder.is_dir() and not folder.is_symlink() and folder.resolve().parent == modules:
            shutil.rmtree(folder)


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
