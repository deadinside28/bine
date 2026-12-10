# SPDX-License-Identifier: LGPL-3.0-or-later
"""Run the desktop launcher with python3 -m launcher.bine_launcher."""

import sys

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
gi.require_version("GdkPixbuf", "2.0")

from gi.repository import Adw, Gdk, Gtk

from .storage import ROOT, set_home, split_home
from .views.main_window import MainWindow


class Application(Adw.Application):
    def __init__(self):
        super().__init__(application_id="io.github.bine.Launcher")

    def do_startup(self):
        Adw.Application.do_startup(self)
        css = Gtk.CssProvider()
        css.load_from_path(str(ROOT / "launcher/style.css"))
        Gtk.StyleContext.add_provider_for_display(Gdk.Display.get_default(), css,
                                                  Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)

    def do_activate(self):
        window = self.get_active_window() or MainWindow(self)
        window.present()


def main(argv=None):
    argv, home = split_home(list(sys.argv if argv is None else argv))
    if home:
        set_home(home)
    return Application().run(argv)


if __name__ == "__main__":
    sys.exit(main())
