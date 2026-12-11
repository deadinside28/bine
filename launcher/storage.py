# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared launcher paths and atomic storage."""

from functools import cache
import json
import os
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[1]


@cache
def layer_tools():
    # Keep Steam parsing and atomic file writes aligned with the bundled layer CLI.
    return runpy.run_path(str(ROOT / "layers/shader_mods/tools/bine-mod-ctl"))


# --- Portable layout -------------------------------------------------------------------------
# Everything the launcher stores lives in plain, visible folders under one portable root:
#   <root>/modules/  unpacked frontend modules      <root>/config/  launcher settings, game profiles
#   <root>/upscalers/  loaded upscaler backends and plugins
# Nothing is written to ~/.local/share/bine or ~/.config/bine, and nothing is created until the user
# presses "Create folder" or saves a config/module.

HOME_DIRNAME = "bine"  # visible ~/bine for a regular launch
APPIMAGE_DIRNAME = "bine-data"  # next to the .AppImage
_home_override = None
_resolved = None  # (root, notice)


def set_home(path):
    """Apply the --home CLI flag (highest priority) and forget the cached root."""
    global _home_override
    _home_override = str(path) if path else None
    reset()


def split_home(argv):
    """Remove --home <DIR> / --home=<DIR> from argv (GApplication rejects unknown options)."""
    rest, home, index = [argv[0]], None, 1
    while index < len(argv):
        arg = argv[index]
        if arg == "--home" and index + 1 < len(argv):
            home, index = argv[index + 1], index + 2
            continue
        if arg.startswith("--home="):
            home = arg.partition("=")[2]
        else:
            rest.append(arg)
        index += 1
    return rest, home


def reset():
    global _resolved
    _resolved = None


def _can_create(directory):
    """True if directory exists and is writable, or can be created below an existing parent."""
    directory = Path(directory)
    while not directory.exists():
        if directory.parent == directory:
            return False
        directory = directory.parent
    return directory.is_dir() and os.access(directory, os.W_OK | os.X_OK)


def resolve_root():
    """Return (portable_root, notice).

    Priority: --home, BINE_HOME, <AppImage dir>/bine-data (when writable), then the visible ~/bine.
    """
    explicit = _home_override or os.environ.get("BINE_HOME", "").strip()
    if explicit:
        return Path(explicit).expanduser().resolve(), None
    visible = Path.home() / HOME_DIRNAME
    appimage = os.environ.get("APPIMAGE")
    if appimage:
        base = Path(appimage).expanduser().resolve().parent
        if _can_create(base):
            return base / APPIMAGE_DIRNAME, None
        return visible, f"{base}\0{visible}"
    return visible, None


def portable_root():
    global _resolved
    if _resolved is None:
        _resolved = resolve_root()
    return _resolved[0]


def fallback_notice():
    """(read_only_dir, used_dir) when the preferred root was read-only, else None."""
    portable_root()
    return tuple(_resolved[1].split("\0")) if _resolved[1] else None


def modules_dir():
    return portable_root() / "modules"


def upscalers_dir():
    return portable_root() / "upscalers"


def config_dir():
    return portable_root() / "config"


def games_profiles_dir():
    return config_dir() / "games"


def data_dir():
    """Launcher data (layers, game files) also stays inside the portable root."""
    return portable_root()


def ensure_layout():
    """Create modules/, upscalers/ and config/ when missing (raises OSError if the root is not writable)."""
    for directory in (modules_dir(), upscalers_dir(), config_dir()):
        directory.mkdir(parents=True, exist_ok=True)


def folder_exists(path):
    return Path(path).is_dir()


def create_folder(path):
    """Create a launcher folder on explicit user request; returns True when it was newly created."""
    path = Path(path)
    existed = path.is_dir()
    path.mkdir(parents=True, exist_ok=True)
    return not existed


def display_path(path):
    """Path with the home directory abbreviated to ~."""
    path = Path(path)
    try:
        return "~/" + path.relative_to(Path.home()).as_posix()
    except ValueError:
        return str(path)


def read_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def write_json(path, value):
    data = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    layer_tools()["atomic_write"](path, data.encode("utf-8"), 0o600)


def atomic_write_bytes(path, data, mode=0o600):
    """Atomic write of raw bytes (creates parent folders) through the layer CLI helper."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    layer_tools()["atomic_write"](path, data, mode)
