# SPDX-License-Identifier: LGPL-3.0-or-later
"""Optional adapter for locally installed bine-ps4 frontends."""

from dataclasses import replace
import os
from pathlib import Path
import re
import shutil
import struct

from ..game import Game
from ..module_provider import Module, ModuleProvider
from ..storage import data_dir

LIBRARY_NAME = "libbine_ps4.so"


def parse_param_sfo(data: bytes):
    if len(data) < 20:
        raise ValueError("Truncated SFO header")
    magic, _version, keys, values, count = struct.unpack_from("<4s4I", data)
    if magic != b"\x00PSF" or not 20 + count * 16 <= keys <= values <= len(data):
        raise ValueError("Invalid SFO tables")
    result = {}
    for entry in range(count):
        key, kind, size, capacity, offset = struct.unpack_from("<HHIII", data, 20 + entry * 16)
        start = values + offset
        end = data.find(b"\0", keys + key, values)
        if end == -1 or size > capacity or start + capacity > len(data):
            raise ValueError("Invalid SFO entry")
        name = data[keys + key:end].decode("ascii")
        field = data[start:start + size]
        if kind in (0x0204, 0x0004):
            result[name] = field.rstrip(b"\0").decode("utf-8", errors="replace")
        elif kind == 0x0404 and size == 4:
            result[name] = struct.unpack("<I", field)[0]
    return result


def scan_games(folder):
    root = Path(folder)
    if not root.is_dir():
        return []
    # Accept a game directory, a collection, or a collection grouped into one level.
    folders = [root]
    if not (root / "sce_sys/param.sfo").is_file():
        for child in root.iterdir():
            if child.is_dir():
                folders.append(child)
                if not (child / "sce_sys/param.sfo").is_file():
                    folders.extend(child.glob("*/"))
    games = {}
    for candidate in folders:
        try:
            sfo = candidate / "sce_sys/param.sfo"
            if sfo.stat().st_size > 1024 * 1024:
                continue
            fields = parse_param_sfo(sfo.read_bytes())
        except (OSError, ValueError):
            continue
        path = candidate.resolve()
        if path in games:
            continue
        title_id = str(fields.get("TITLE_ID", "")).strip()
        title = str(fields.get("TITLE", "")).strip() or path.name
        cover = next((candidate / name for name in ("sce_sys/icon0.png", "cover.png", "cover.jpg",
                                                   "sce_sys/pic1.png")
                      if (candidate / name).is_file()), None)
        games[path] = Game(str(path), title, path, cover, title_id)
    return list(games.values())


class Ps4Provider(ModuleProvider):
    id = "ps4"
    uses_profile = True

    def games(self, module):
        return scan_games(module.games_dir) if module.games_dir else []

    def environment(self, game):
        return {"BB_GAME_DIR": str(game.path)}

    def default_profile(self, module, game):
        source = Path(module.source)
        root = source if source.is_dir() else source.parent
        for profile in sorted((root / "games").glob("*/game.env")):
            try:
                match = re.search(r'^TITLE_ID=["\']?([A-Za-z0-9]+)', profile.read_text(), re.M)
            except (OSError, UnicodeError):
                continue
            if match and match[1] == game.detail:
                return profile.parent.name
        return ""

    def launcher(self, module, game, profile):
        if any("{profile}" in arg for arg in module.launcher_cmd) and not profile:
            return ()
        return super().launcher(module, game, profile)

    def attach(self, path):
        if path.is_dir():
            frontend = next((candidate for candidate in (path / "launcher/bb-launcher.sh",
                                                           path / "bine.sh")
                             if candidate.is_file()), None)
            if frontend is None:
                return None
            command = (str(frontend), "--game", "{profile}")
            library = next(iter(path.glob("out/**/" + LIBRARY_NAME)), None)
            version_path = path / "VERSION"
            version = version_path.read_text().strip() if version_path.is_file() else ""
            roots = (path / "game_files", path.parent / "game_files")
        elif path.name == LIBRARY_NAME:
            for parent in path.parents[:4]:
                if (frontend := self.attach(parent)) is not None:
                    return replace(frontend, library_path=str(path))
            command, library, version, roots = (), path, "", ()
        elif path.is_file() and (path.name in ("bine-ps4", "bine-x86_64.AppImage") or
                                path.name.casefold().startswith("bine-ps4") and
                                path.suffix.casefold() == ".appimage"):
            command, library, version, roots = (str(path), "--game", "{profile}"), None, "", ()
        else:
            return None
        games = next((root for root in (*roots, data_dir() / "game_files") if root.is_dir()), "")
        return Module("bine-ps4", "bine-ps4", {"en": "PS4 Games", "ru": "Игры PS4"},
                      version=version, provider=self.id, launcher_cmd=command,
                      library_path=str(library) if library else "", games_dir=str(games),
                      source=str(path))

    def detect(self):
        data = data_dir()
        roots = (data / "modules/bine-ps4", data / "bine-ps4",
                 Path.home() / ".local/opt/bine-ps4", Path("/opt/bine-ps4"))
        executable = shutil.which("bine-ps4")
        candidates = [Path(executable)] if executable else []
        candidates.extend(roots)
        for directory in (Path.home() / "Applications", Path.home() / "Downloads",
                          Path.home() / ".local/bin", Path("/opt"), *roots):
            candidates.extend(sorted(directory.glob("bine*.AppImage")))
        candidates.extend(directory / LIBRARY_NAME for directory in
                          (Path.home() / ".local/lib", Path("/usr/local/lib"), Path("/usr/lib"))
                          if (directory / LIBRARY_NAME).is_file())
        for path in candidates:
            if module := self.attach(path):
                return [module]
        return []
