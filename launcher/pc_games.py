# SPDX-License-Identifier: LGPL-3.0-or-later
"""Steam and manual libraries and the Vulkan layer's game profiles."""

from dataclasses import dataclass, replace
import hashlib
import math
import os
from pathlib import Path
import re

from .game import Game
from . import layer_install, upscalers
from .storage import ROOT, config_dir, data_dir, games_profiles_dir, layer_tools, read_json, write_json

TEMPLATES_DIR = Path(__file__).resolve().parent / "game_profiles"
PRESETS = {"native": 1.0, "quality": .67, "balanced": .59, "performance": .50, "ultra": .33}
FSR4_LIBRARY = "libbine_upscaler_fsr4.so"


# Vertical 2:3 posters first (Steam library art); the wide header is only a last-resort fallback.
POSTER_NAMES = ("library_600x900", "library_600x900_2x", "library_capsule", "p")
FALLBACK_NAMES = ("header", "library_hero")


def steam_cover(caches, appid):
    for names in (POSTER_NAMES, FALLBACK_NAMES):
        for cache in caches:
            for name in names:
                candidates = [cache / f"{appid}_{name}.jpg", cache / f"{appid}_{name}.png",
                              cache / appid / f"{name}.jpg", cache / appid / f"{name}.png"]
                candidates.extend(sorted((cache / appid).glob(f"*/{name}.jpg")))
                candidates.extend(sorted((cache / appid).glob(f"*/{name}.png")))
                if cover := next((path for path in candidates if path.is_file()), None):
                    return cover
    return None


STEAM_TOOL_PREFIXES = (
    "proton",
    "steam linux runtime",
    "steamworks common redistributables",
)


def is_steam_tool(name):
    low = name.strip().casefold()
    return any(low == prefix or low.startswith(f"{prefix} ") or low.startswith(f"{prefix}-")
               for prefix in STEAM_TOOL_PREFIXES)


def discover_steam_games(roots=None):
    cli = layer_tools()
    roots = cli["steam_roots"](None) if roots is None else list(map(Path, roots))
    caches = [root / "appcache/librarycache" for root in roots]
    return [
        Game(f"steam:{appid}", entry["name"], Path(entry["game_path"] or entry["library_path"]),
             steam_cover(caches, appid), f"Steam AppID {appid}", appid)
        for entry in cli["discover_games"](roots)
        if (appid := entry["appid"]).isascii() and appid.isdecimal()
        and entry["name"] and not is_steam_tool(entry["name"])
    ]


class PcLibrary:
    def __init__(self, path=None):
        self.path = Path(path) if path is not None else config_dir() / "pc_games.json"

    def manual_games(self):
        for entry in read_json(self.path, []):
            path = Path(entry["path"])
            key = hashlib.sha256(os.fsencode(path)).hexdigest()[:16]
            yield Game(f"local:{key}", entry["title"], path,
                       Path(entry["cover"]) if entry.get("cover") else None)

    def games(self):
        return sorted([*discover_steam_games(), *self.manual_games()],
                      key=lambda game: game.title.casefold())

    def add(self, path, title=None, cover=None):
        path = Path(path).expanduser().resolve()
        entries = read_json(self.path, [])
        entries = [entry for entry in entries if Path(entry["path"]) != path]
        entries.append({"path": str(path), "title": title or path.stem,
                        "cover": str(cover) if cover else ""})
        write_json(self.path, entries)


def _values(path):
    result = {}
    for line in layer_tools()["read_profile_lines"](path):
        key = layer_tools()["profile_key"](line)
        if key:
            # The layer implements last-assignment-wins.
            result[key] = line.partition("=")[2].strip()
    return result


def _matches(values, keys, target):
    return any(target in [item.strip().replace("\\", "/").rsplit("/", 1)[-1].casefold()
                          for item in values.get(key, "").split(",")] for key in keys)


def profiles_dir():
    """Portable profile folder; the layer is pointed at it via BINE_MODS_CONFIG_DIR."""
    override = os.environ.get("BINE_MODS_CONFIG_DIR")
    return Path(override) if override else games_profiles_dir()


def _layer_folder():
    try:
        return Path(layer_tools()["profiles_dir"]())
    except (OSError, KeyError):
        return None


def builtin_template(game):
    """Verified baseline profile shipped with bine for this game (matched by steam_id or exe), or None."""
    if not TEMPLATES_DIR.is_dir():
        return None
    for path in sorted(TEMPLATES_DIR.glob("*.conf")):
        values = _values(path)
        if game.steam_id:
            hit = _matches(values, ("steam_id", "match_steam_id", "steam_app_id"), game.steam_id)
        else:
            hit = _matches(values, ("exe", "match_exe"), game.path.name.casefold())
        if hit:
            return path
    return None


def _stem(game):
    stem = f"steam_{game.steam_id}" if game.steam_id else f"exe_{game.path.name}"
    # Vulkan's implicit profile lookup rejects a filename with special characters.
    if not re.fullmatch(r"[A-Za-z0-9._+-]+", stem) or ".." in stem or len(stem) > 195:
        stem = game.id.replace(":", "_")
    return stem


def profile_path(game, folder=None, layer_folder=None):
    """Existing profile of the game, searched in the portable folder and in the layer's own folder.

    A hand-made profile (e.g. Metaphor_ReFantazio.conf) always wins over a bare generated
    steam_<id>.conf, so saving never creates a competing second profile for the same game.
    """
    if folder is None:
        folder, layer_folder = profiles_dir(), layer_folder or _layer_folder()
    folder = Path(folder)
    folders = [folder]
    if layer_folder is not None and Path(layer_folder) != folder:
        folders.append(Path(layer_folder))
    stem = _stem(game)
    canonical = folder / f"{stem}.conf"
    found = []
    for directory in folders:
        if not directory.is_dir():
            continue
        if not game.steam_id:
            legacy = directory / f"{game.path.stem}.conf"
            if re.fullmatch(r"[A-Za-z0-9._+-]+", game.path.stem) and legacy.is_file():
                found.append(legacy)
        for path in sorted(directory.glob("*.conf")):
            if not path.is_file():
                continue
            values = _values(path)
            if game.steam_id:
                hit = _matches(values, ("steam_id", "match_steam_id", "steam_app_id"), game.steam_id)
            else:
                hit = any(_matches(values, ("exe", "match_exe"), name.casefold())
                          for name in (game.path.name, game.path.stem))
            if hit:
                found.append(path)
    real = [path for path in found if path.name != f"{stem}.conf"]
    if real:
        return real[0]
    if found:
        return found[0]
    template = builtin_template(game)
    return folder / template.name if template else canonical


def drop_duplicate_links(game, path, layer_folder=None):
    """Remove a stale generated steam_<id>.conf symlink that would shadow a real profile."""
    path = Path(path)
    stem = _stem(game)
    if path.name == f"{stem}.conf":
        return
    layer_folder = layer_folder or _layer_folder()
    if layer_folder is None:
        return
    link = Path(layer_folder) / f"{stem}.conf"
    try:
        if link.is_symlink():
            link.unlink()
    except OSError:
        pass


# Slot id -> backend name understood by the layer when no native Linux .so plugin is available.
BACKEND_NAMES = {"fsr31": "fsr3", "fsr3": "fsr3", "fsr4": "fsr4", "fsr40": "fsr4", "fsr411": "fsr4",
                 "xess": "xess", "dlss": "dlss"}


def backend_value(backend):
    """upscaler_backend value: a path only for a native .so plugin, never a Windows .dll."""
    lib = upscalers.library_path(backend)
    if lib is not None and lib.is_file() and lib.suffix.casefold() == ".so":
        return str(lib)
    if backend in BACKEND_NAMES:
        return BACKEND_NAMES[backend]
    return None


def overlay_mode(backend, value):
    if backend == "off":
        return "off"
    if value == "fsr3" or value.endswith(".so"):
        return "external"
    # Named vendor slot without a loadable Linux backend: keep the layer's built-in path.
    return "builtin"


def fsr4_backend():
    override = os.environ.get("BINE_LAUNCHER_FSR4_BACKEND")
    if override:
        return str(Path(override).expanduser().resolve())
    path = upscalers.library_path("fsr4")
    return str(path) if path and path.suffix.casefold() == ".so" else "fsr4"


def _boolean(values, key, default):
    return values.get(key, default).casefold() in ("1", "on", "yes", "true")


def _number(values, key, default):
    try:
        number = float(values.get(key, default))
        return number if math.isfinite(number) else default
    except ValueError:
        return default


@dataclass(frozen=True)
class PcSettings:
    enabled: bool = False
    backend: str = "off"
    scale: float = .67
    drs: bool = False
    overlay: bool = True
    sharpness: float = 0


def auto_drs(backend, scale, enabled=True):
    """DRS is never user-visible: on for any upscaler preset below native, off otherwise."""
    return bool(enabled and backend != "off" and scale < 1.0)


def load_settings(path):
    path = Path(path)
    values = _values(path)
    if not values:
        return PcSettings()
    backend = values.get("upscaler_backend", "")
    mode = values.get("overlay_upscaler", "").lower()
    if mode in ("off", "none", "0") or backend in ("off", "none", "spatial"):
        backend = "off"
    elif backend in ("fsr3", "fsr31", ""):
        configured = mode or values.get("upscaler_role") in ("synthesized", "layer", "on", "1")
        configured = configured or "upscaler" in values.get("plugin", "")
        backend = "fsr31" if backend or configured else "off"
    elif (chosen := values.get("launcher_upscaler")) and BACKEND_NAMES.get(chosen) == backend:
        backend = chosen
    elif backend in BACKEND_NAMES:
        backend = {"fsr40": "fsr4"}.get(backend, backend)
    elif backend_id := upscalers.backend_id(backend):
        backend = backend_id
    elif "fsr4" in Path(backend).name.lower():
        backend = "fsr4"
    return PcSettings(_boolean(values, "enabled", "1"), backend,
                      min(1., max(.25, _number(values, "render_scale", .67))),
                      values.get("scale_mode") in ("drs_viewport", "drs"),
                      _boolean(values, "overlay", "1"),
                      min(1., max(0., _number(values, "sharpness", 0.))))


def save_settings(game, path, settings, previous=None):
    path = Path(path)
    new = not path.is_file()
    previous = load_settings(path) if previous is None else previous
    settings = replace(settings, drs=auto_drs(settings.backend, settings.scale))
    fields = {
        "enabled": ("enabled", str(int(settings.enabled))),
        "overlay": ("overlay", str(int(settings.overlay))),
        "sharpness": ("sharpness", f"{settings.sharpness:.2f}"),
        "render_scale": ("scale", f"{settings.scale:.3g}"),
    }
    values = {key: value for key, (field, value) in fields.items()
              if new or getattr(settings, field) != getattr(previous, field)}
    template = builtin_template(game) if new else None
    source = template or path
    existing = _values(source)
    if "overlay_key" not in existing:
        values["overlay_key"] = "Insert"
    if new or settings.backend != previous.backend:
        value = {"off": "none", "fsr31": "fsr3"}.get(settings.backend)
        if value is None and settings.backend == "fsr4":
            value = fsr4_backend()
        elif value is None:
            value = backend_value(settings.backend)
        if value is not None:
            values["upscaler_backend"] = value
            values["overlay_upscaler"] = overlay_mode(settings.backend, value)
            values["upscaler_role"] = "off" if settings.backend == "off" else "synthesized"
            if settings.backend in BACKEND_NAMES:
                values["launcher_upscaler"] = settings.backend
    if new or settings.drs != previous.drs or settings.backend != previous.backend \
            or settings.scale != previous.scale:
        values["scale_mode"] = ("drs_viewport" if settings.drs and settings.backend != "off"
                                else "native_split")
    plugin = layer_install.installed_upscaler_plugin()
    if plugin is not None and not (existing.get("plugin") and Path(existing["plugin"]).expanduser().exists()):
        values["plugin"] = str(plugin)
    if new and not template:
        values["name"] = " ".join(game.title.splitlines())
        if game.steam_id:
            values["steam_id"] = game.steam_id
        else:
            values["exe"] = game.path.name
    if any("\n" in value or "\r" in value for value in values.values()):
        raise ValueError("Invalid line break in profile value")
    if not values:
        return settings
    cli = layer_tools()
    lines = []
    remaining = dict(values)
    for line in cli["read_profile_lines"](source):
        key = cli["profile_key"](line)
        if key in values:
            if key in remaining:
                lines.append(f"{key}={remaining.pop(key)}")
        else:
            lines.append(line)
    lines.extend(f"{key}={value}" for key, value in remaining.items())
    cli["atomic_write"](path, ("\n".join(lines) + "\n").encode("utf-8"), 0o600)
    return settings


def pc_launch(game, settings, profile=None):
    if not game.path.is_file():
        raise FileNotFoundError(game.path)
    command = (str(game.path),)
    if game.path.suffix.casefold() == ".exe":
        command = ("wine", *command)
    # Point the layer at the folder that really holds this game's profile.
    folder = Path(profile).parent if profile is not None and Path(profile).is_file() else profiles_dir()
    env = {"BINE_MODS_CONFIG_DIR": str(folder)}
    if not settings.enabled:
        env["DISABLE_BINE_MODS"] = "1"
    return command, env


def link_layer_profile(path):
    """Expose a saved portable profile to the implicit Vulkan layer's default lookup folder.

    The layer reads <config>/bine/games when BINE_MODS_CONFIG_DIR is unset, so a symlink there
    lets Steam-started games pick the portable profile up without any manual launch options.
    Never replaces a regular file; returns the link path or None (best effort).
    """
    path = Path(path).resolve()
    try:
        folder = Path(layer_tools()["profiles_dir"]())
        link = folder / path.name
        if folder.resolve() == path.parent:
            return None
        folder.mkdir(parents=True, exist_ok=True)
        if link.is_symlink():
            if link.resolve() == path:
                return link
            link.unlink()
        elif link.exists():
            return None
        link.symlink_to(path)
        return link
    except OSError:
        return None
