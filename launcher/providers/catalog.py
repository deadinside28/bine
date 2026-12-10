# SPDX-License-Identifier: LGPL-3.0-or-later
"""Data-driven frontend provider for modules with a JSON game catalog."""

from pathlib import Path

from ..game import Game
from ..module_provider import ModuleProvider
from ..storage import read_json


class CatalogProvider(ModuleProvider):
    id = "catalog"

    def games(self, module):
        if not module.games_dir:
            return []
        root = Path(module.games_dir)
        entries = read_json(root / "games.json", [])
        if not isinstance(entries, list):
            raise ValueError("games.json: expected a list of games")
        games = {}
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("games.json: expected a game object")
            if not all(isinstance(entry.get(key), str) and entry[key]
                       for key in ("id", "title", "path")):
                raise ValueError("games.json: each game needs id, title and path")
            cover = entry.get("cover", "")
            if not isinstance(cover, str):
                raise ValueError("games.json: cover must be a path")
            game = Game(entry["id"], entry["title"], root / entry["path"],
                        root / cover if cover else None, entry["id"])
            games[game.id] = game
        return list(games.values())
