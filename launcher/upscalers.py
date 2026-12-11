# SPDX-License-Identifier: LGPL-3.0-or-later
"""Upscaler registry: built-in FSR 3.1 plus backends loaded into <portable_root>/upscalers/."""

from dataclasses import dataclass
from fnmatch import fnmatchcase
import os
import re
import shutil
import tempfile
from pathlib import Path

from .modules import _extract, is_archive
from .storage import ROOT, data_dir, upscalers_dir

BUILTIN, EXTERNAL, CUSTOM = "builtin", "external", "custom"
FSR4_LIBRARY = "libbine_upscaler_fsr4.so"
PLUGIN_SUFFIXES = (".so", ".dll", ".spv")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,63}")

# (id, title, settings backend key). FSR 4.0 keeps the profile key "fsr4" of earlier profiles.
KNOWN = (
    ("fsr4", "FSR 4.0 (v07)"),
    ("fsr411", "FSR 4.1.1"),
    ("xess", "XeSS"),
    ("dlss", "DLSS"),
)


# DLL file name patterns -> slot id (matched case-insensitively against the file name).
DLL_SLOTS = (
    ("dlss", ("nvngx_dlss*.dll",)),
    ("xess", ("libxess*.dll", "xess*.dll")),
    ("fsr4", ("amd_fidelityfx*", "ffx_fsr4*")),
)

# Short hint shown under each registry row (English source text; translated by tr()).
HINTS = {
    "fsr31": "Built into bine",
    "fsr4": "Built into bine (FSR 4.0); model shaders load at runtime",
    "fsr411": "Needs your own FSR 4.1.1 DLL or shaders (not shipped)",
    "xess": "Requires libxess.dll",
    "dlss": "Requires nvngx_dlss.dll",
}


def detect_slot(name):
    """Upscaler slot id for a vendor DLL file name, or None when it is not recognised."""
    lowered = Path(name).name.casefold()
    for slot, patterns in DLL_SLOTS:
        if any(fnmatchcase(lowered, pattern) for pattern in patterns):
            return slot
    return None


@dataclass(frozen=True)
class Upscaler:
    id: str
    title: str
    kind: str
    connected: bool
    path: Path = None

    @property
    def removable(self):
        return self.kind != BUILTIN and (upscalers_dir() / self.id).is_dir()

    @property
    def status(self):
        return "Built in" if self.kind == BUILTIN else "Installed" if self.connected else "Not added"

    @property
    def hint(self):
        return HINTS.get(self.id, "Custom plugin")


def _payload(folder):
    """Files that make a folder a usable upscaler (plugin .so or .spv shaders)."""
    if not folder.is_dir():
        return []
    return sorted(path for path in folder.rglob("*") if path.is_file()
                  and path.suffix.casefold() in PLUGIN_SUFFIXES)


def _layer_dirs():
    """Where the built-in backend libraries live: installed layers, the AppImage bundle, a dev build."""
    dirs = [data_dir() / "layers"]
    bundled = os.environ.get("BINE_BUNDLED_LAYERS_DIR", "").strip()
    if bundled:
        dirs.append(Path(bundled).expanduser())
    return [*dirs, ROOT / "out/layers"]


def builtin_library(name):
    """A backend .so shipped with the layer (e.g. libbine_upscaler_fsr3.so), or None."""
    return next((d / name for d in _layer_dirs() if (d / name).is_file()), None)


def library_path(upscaler_id):
    """Absolute path of the backend library for an upscaler id, or None."""
    folder = upscalers_dir() / upscaler_id
    payload = _payload(folder)
    libs = [path for path in payload if path.suffix.casefold() == ".so"]
    if upscaler_id == "fsr4":
        preferred = [path for path in libs if path.name == FSR4_LIBRARY]
        libs = preferred or libs
        if not libs and not any(path.suffix.casefold() == ".dll" for path in payload):
            for directory in _layer_dirs():
                if (directory / FSR4_LIBRARY).is_file():
                    return directory / FSR4_LIBRARY
    libs = libs or [path for path in payload if path.suffix.casefold() == ".dll"]
    return libs[0] if libs else (folder if payload else None)


def registry():
    """Built-in + known external + user plugins, in display order."""
    result = [Upscaler("fsr31", "FSR 3.1", BUILTIN, True)]
    known = {key for key, _title in KNOWN}
    for key, title in KNOWN:
        path = library_path(key)
        result.append(Upscaler(key, title, EXTERNAL, path is not None, path))
    root = upscalers_dir()
    if root.is_dir():
        for folder in sorted(root.iterdir(), key=lambda item: item.name.casefold()):
            if folder.is_dir() and folder.name not in known and not folder.name.startswith("."):
                path = library_path(folder.name)
                result.append(Upscaler(folder.name, folder.name, CUSTOM, path is not None, path))
    return result


def available():
    """Upscalers selectable in a game profile: built-in plus really loaded ones."""
    return [item for item in registry() if item.connected]


def available_ids():
    return {item.id for item in available()}


def profile_choices(backend):
    """(id, title) dropdown entries for a profile backend: selectable ones, plus the standard
    FSR 3.1 / FSR 4 entries for the profile's own backend even when its library is not found yet
    (shown as a standard entry, never as "Custom"). Returns (choices, is_custom)."""
    choices = [(item.id, item.title) for item in available()]
    known = {"fsr31": "FSR 3.1", **dict(KNOWN)}
    if backend == "off" or backend in dict(choices):
        return choices, False
    if backend in known:
        return [*choices, (backend, known[backend])], False
    return choices, True


def backend_id(value):
    """Map a profile's upscaler_backend path back to a registry id (None when foreign)."""
    try:
        resolved = Path(value).expanduser().resolve()
    except (OSError, RuntimeError):
        return None
    root = upscalers_dir().resolve()
    if resolved.is_relative_to(root) and len(resolved.relative_to(root).parts) >= 1:
        return resolved.relative_to(root).parts[0]
    return None


def _safe_id(name):
    stem = re.sub(r"(\.tar\.(gz|zst)|\.tgz|\.zip|\.so|\.dll)$", "", name, flags=re.I)
    stem = re.sub(r"[^A-Za-z0-9._+-]+", "_", stem).strip("._-") or "upscaler"
    return stem[:64]


def _check_tree(folder):
    root = folder.resolve()
    for path in folder.rglob("*"):
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError(f"Unsafe path in archive: {path.relative_to(folder)}")


def load(source, upscaler_id=None):
    """Install an archive, folder, vendor .dll or plugin .so into upscalers/<id>/; returns the id."""
    source = Path(source).expanduser()
    if not source.exists():
        raise FileNotFoundError(source)
    chosen = upscaler_id or (source.is_file() and source.suffix.casefold() == ".dll"
                             and detect_slot(source.name)) or _safe_id(source.name)
    if not _ID.fullmatch(chosen) or ".." in chosen:
        raise ValueError(f"Invalid upscaler id: {chosen}")
    root = upscalers_dir()
    root.mkdir(parents=True, exist_ok=True)
    target = root / chosen
    with tempfile.TemporaryDirectory(dir=root, prefix=".incoming-") as scratch:
        staging = Path(scratch) / "payload"
        staging.mkdir()
        if source.is_dir():
            shutil.copytree(source, staging, symlinks=False, dirs_exist_ok=True)
        elif is_archive(source):
            _extract(source, staging)
        elif source.suffix.casefold() in PLUGIN_SUFFIXES:
            shutil.copy2(source, staging / source.name)
        else:
            raise ValueError("Expected an upscaler archive (.zip, .tar.gz, .tar.zst), folder, .dll or .so plugin")
        _check_tree(staging)
        if not _payload(staging):
            raise ValueError("No .dll, .so plugin or .spv shaders found in the upscaler")
        # A lone top-level folder inside an archive is unwrapped.
        children = [child for child in staging.iterdir()]
        if len(children) == 1 and children[0].is_dir():
            staging = children[0]
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(staging), str(target))
    return chosen


def remove(upscaler_id):
    if not _ID.fullmatch(upscaler_id) or upscaler_id == "fsr31":
        raise ValueError(f"Cannot remove: {upscaler_id}")
    target = (upscalers_dir() / upscaler_id)
    if target.resolve().parent != upscalers_dir().resolve() or not target.is_dir():
        raise ValueError(f"Not an installed upscaler: {upscaler_id}")
    shutil.rmtree(target)
