# SPDX-License-Identifier: LGPL-3.0-or-later
"""The UI-facing contract implemented by game library providers."""

from dataclasses import dataclass, field
from pathlib import Path
import re
import shlex

from .game import Game


@dataclass(frozen=True)
class Module:
    id: str
    name: str
    tab_title: str | dict[str, str]
    icon: str = "applications-games-symbolic"
    version: str = ""
    kind: str = "frontend"
    provider: str = "catalog"
    library_path: str = ""
    launcher_cmd: tuple[str, ...] = ()
    games_dir: str = ""
    enabled: bool = True
    source: str = ""
    authors: tuple[str, ...] = ()  # attribution/credits shown on the About page


@dataclass(frozen=True)
class LaunchOptions:
    command: str = ""
    arguments: str = ""
    profile: str = ""


@dataclass(frozen=True)
class Launch:
    argv: tuple[str, ...]
    env: dict[str, str] = field(default_factory=dict)
    cwd: Path | None = None

    def preview(self):
        variables = [f"{key}={value}" for key, value in self.env.items()]
        return shlex.join(["env", *variables, *self.argv] if variables else self.argv)


class ModuleProvider:
    id: str
    uses_profile = False

    def games(self, module: Module) -> list[Game]:
        raise NotImplementedError

    def default_profile(self, module: Module, game: Game) -> str:
        return ""

    def launcher(self, module: Module, game: Game, profile: str) -> tuple[str, ...]:
        values = {"game_path": str(game.path), "game_id": game.id, "profile": profile}
        return tuple(re.sub(r"\{(game_path|game_id|profile)\}", lambda match: values[match[1]], arg)
                     for arg in module.launcher_cmd)

    def launch(self, module: Module, game: Game, options: LaunchOptions) -> Launch | None:
        profile = options.profile or self.default_profile(module, game)
        override = tuple(shlex.split(options.command))
        command = override or self.launcher(module, game, profile)
        if not command:
            return None
        return Launch((*command, *shlex.split(options.arguments)), self.environment(game),
                      game.path if game.path.is_dir() else game.path.parent)

    def environment(self, game: Game) -> dict[str, str]:
        return {}

    def detect(self) -> list[Module]:
        return []

    def attach(self, path: Path) -> Module | None:
        return None
