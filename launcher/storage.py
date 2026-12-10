# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared launcher paths and atomic storage."""

from functools import cache
import json
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]


@cache
def layer_tools():
    # Keep Steam parsing and atomic file writes aligned with the bundled layer CLI.
    return runpy.run_path(str(ROOT / "layers/shader_mods/tools/bine-mod-ctl"))


# --- Portable layout -------------------------------------------------------------------------
# Everything the launcher stores lives in plain, visible folders under one portable root:
#   <root>/modules/  unpacked frontend modules      <root>/config/  launcher settings, game profiles
#   <root>/upscalers/  loaded upscaler backends and plugins
# Nothing is written to ~/.local/share/bine or ~/.config/bine.

FALLBACK_DIRNAME = "bine-data"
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


def _default_base():
    appimage = os.environ.get("APPIMAGE")
    if appimage:
        return Path(appimage).expanduser().resolve().parent
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return ROOT


def resolve_root():
    """Return (portable_root, notice). Priority: --home, BINE_HOME, AppImage dir, binary dir."""
    explicit = _home_override or os.environ.get("BINE_HOME", "").strip()
    if explicit:
        return Path(explicit).expanduser().resolve(), None
    base = _default_base()
    if _can_create(base) and (_can_create(base / "modules") and _can_create(base / "config")):
        return base, None
    fallback = Path.home() / FALLBACK_DIRNAME
    return fallback, f"{base}\0{fallback}"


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


def read_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def write_json(path, value):
    data = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    layer_tools()["atomic_write"](path, data.encode("utf-8"), 0o600)
