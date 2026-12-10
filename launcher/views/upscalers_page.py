# SPDX-License-Identifier: LGPL-3.0-or-later
"""Upscalers tab: built-in and loaded upscaler backends under <portable_root>/upscalers/."""

from gi.repository import Adw, Gio, Gtk

from .. import upscalers
from ..i18n import tr
from ..storage import upscalers_dir
from .common import (button, choose_path, content_box, icon_button, message, preferences_group,
                     scroll)


class UpscalersPage:
    def __init__(self, window, changed=None):
        self.window, self.changed = window, changed
        self.body = content_box()
        actions = Gtk.Box(spacing=8)
        menu = Gtk.MenuButton(label=tr("Load…"), css_classes=["suggested-action"])
        popover = Gtk.Popover()
        options = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4,
                          margin_start=6, margin_end=6, margin_top=6, margin_bottom=6)
        for label, folder, title in (("Archive (.zip, .tar.gz, .tar.zst)…", False, "Choose an upscaler archive"),
                                     ("Folder…", True, "Choose an upscaler folder"),
                                     ("Plugin (.so)…", False, "Choose an upscaler plugin")):
            def select(folder=folder, title=title):
                popover.popdown()
                choose_path(window, title, self.load, folder=folder)

            options.append(button(label, select, "flat"))
        popover.set_child(options)
        menu.set_popover(popover)
        actions.append(menu)
        actions.append(button("Open folder", self._open_folder))
        self.body.append(actions)
        where = preferences_group("Portable upscalers folder")
        where.add(Adw.ActionRow(title=tr("Upscalers folder"), subtitle=str(upscalers_dir()),
                                subtitle_selectable=True))
        self.body.append(where)
        self.rows = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=16)
        self.body.append(self.rows)
        self.widget = scroll(Adw.Clamp(maximum_size=740, child=self.body))
        self.refresh()

    def refresh(self):
        while child := self.rows.get_first_child():
            self.rows.remove(child)
        group = preferences_group("Upscalers")
        group.set_description(tr("Loaded upscalers appear in each game's settings."))
        for item in upscalers.registry():
            row = Adw.ActionRow(title=item.title, subtitle=item.id if item.kind == upscalers.CUSTOM else "")
            pill = Gtk.Label(label=tr(item.status), valign=Gtk.Align.CENTER,
                             css_classes=["status-pill", *(["connected"] if item.connected else [])])
            row.add_suffix(pill)
            if item.removable:
                row.add_suffix(icon_button("user-trash-symbolic", "Delete",
                                           lambda item=item: self._remove(item)))
            group.add(row)
        self.rows.append(group)

    def load(self, source):
        try:
            upscalers.load(source)
        except (OSError, ValueError) as error:
            message(self.window, "Operation failed", str(error))
            return
        self._done()

    def _remove(self, item):
        try:
            upscalers.remove(item.id)
        except (OSError, ValueError) as error:
            message(self.window, "Operation failed", str(error))
            return
        self._done()

    def _done(self):
        if self.changed:
            self.changed()
        self.refresh()

    def _open_folder(self):
        try:
            upscalers_dir().mkdir(parents=True, exist_ok=True)
        except OSError as error:
            message(self.window, "Operation failed", str(error))
            return
        Gtk.FileLauncher.new(Gio.File.new_for_path(str(upscalers_dir()))).launch(self.window, None, None, None)
