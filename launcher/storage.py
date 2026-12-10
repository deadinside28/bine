# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared launcher paths and atomic storage."""

from functools import cache
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[1]


@cache
def layer_tools():
    # Keep Steam parsing and atomic file writes aligned with the bundled layer CLI.
    return runpy.run_path(str(ROOT / "layers/shader_mods/tools/bine-mod-ctl"))


def config_dir():
    return layer_tools()["config_home"]() / "bine"


def data_dir():
    return layer_tools()["data_home"]() / "bine"


def read_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def write_json(path, value):
    data = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    layer_tools()["atomic_write"](path, data.encode("utf-8"), 0o600)
