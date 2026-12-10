#!/usr/bin/env bash
# SPDX-License-Identifier: LGPL-3.0-or-later
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
cmd=(python3 -m launcher.bine_launcher "$@")
if python3 -c '
import sys
import gi
gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gtk
sys.exit(sys.version_info < (3, 10) or not (hasattr(Gtk, "FileDialog") and hasattr(Adw, "SpinRow")))
' 2>/dev/null; then
    exec "${cmd[@]}"
fi
if command -v nix-shell >/dev/null 2>&1; then
    printf -v quoted '%q ' "${cmd[@]}"
    exec nix-shell "$root/shell.nix" --run "$quoted"
fi
printf '%s\n' 'The bine launcher requires Python 3.10+, PyGObject, GTK 4.10+ and libadwaita 1.4+.' >&2
exit 1
