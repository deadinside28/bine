# SPDX-License-Identifier: LGPL-3.0-or-later
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Game:
    id: str
    title: str
    path: Path
    cover: Path | None = None
    detail: str = ""
    steam_id: str = ""
