# SPDX-License-Identifier: LGPL-3.0-or-later
"""Upscalers tab: built-in and added upscaler backends under <portable_root>/upscalers/."""

from gi.repository import Adw, Gtk

from .. import upscalers
from ..i18n import tr
from ..storage import upscalers_dir
from .common import FolderCard, button, choose_path, content_box, message, preferences_group, scroll


class UpscalersPage:
    def __init__(self, window, changed=None):
        self.window, self.changed = window, changed
        self.body = content_box()
        actions = Gtk.Box(spacing=8)
        menu = Gtk.MenuButton(label=tr("Add DLL / plugin…"), css_classes=["suggested-action"])
        popover = Gtk.Popover()
        options = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4,
                          margin_start=6, margin_end=6, margin_top=6, margin_bottom=6)
        for label, action in (("DLL file (.dll)…", lambda: self.choose("Choose a DLL file")),
                              ("Plugin (.so)…", lambda: self.choose("Choose an upscaler plugin")),
                              ("Archive / folder…", self.choose_archive_or_folder)):
            def select(action=action):
                popover.popdown()
                action()

            options.append(button(label, select, "flat"))
        popover.set_child(options)
        menu.set_popover(popover)
        actions.append(menu)
        self.body.append(actions)
        self.card = FolderCard(window, "Upscalers folder", upscalers_dir)
        self.body.append(self.card.group)
        self.rows = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=16)
        self.body.append(self.rows)
        self.widget = scroll(Adw.Clamp(maximum_size=740, child=self.body))
        self.refresh()

    def choose(self, title, slot=None, folder=False):
        choose_path(self.window, title, lambda path: self.load(path, slot), folder=folder)

    def choose_archive_or_folder(self, slot=None):
        dialog = Adw.AlertDialog(heading=tr("Add an archive or folder"),
                                 body=tr("Choose what to add to the upscalers folder."))
        dialog.add_response("cancel", tr("Cancel"))
        dialog.add_response("archive", tr("Archive…"))
        dialog.add_response("folder", tr("Folder…"))
        dialog.set_close_response("cancel")

        def answered(_dialog, response):
            if response == "archive":
                self.choose("Choose an upscaler archive", slot)
            elif response == "folder":
                self.choose("Choose an upscaler folder", slot, folder=True)

        dialog.connect("response", answered)
        dialog.present(self.window)

    def refresh(self):
        self.card.refresh()
        while child := self.rows.get_first_child():
            self.rows.remove(child)
        group = preferences_group("Upscalers")
        group.set_description(tr("Added upscalers appear in each game's settings."))
        for item in upscalers.registry():
            subtitle = tr(upscalers.HINTS.get(item.id, "Custom plugin"))
            if item.kind == upscalers.CUSTOM:
                subtitle = f"{item.id} · {subtitle}"
            row = Adw.ActionRow(title=item.title, subtitle=subtitle, use_markup=False)
            state = "builtin" if item.kind == upscalers.BUILTIN else "installed" if item.connected else "missing"
            row.add_suffix(Gtk.Label(label=tr(item.status), valign=Gtk.Align.CENTER,
                                     css_classes=["status-pill", state]))
            if item.removable:
                remove = button("Remove", lambda item=item: self._remove(item), "destructive-action")
                remove.add_css_class("compact-action")
                remove.set_valign(Gtk.Align.CENTER)
                row.add_suffix(remove)
            elif item.kind == upscalers.EXTERNAL:
                add = button("Add…", lambda item=item: self._add_to(item), "compact-action")
                add.set_valign(Gtk.Align.CENTER)
                row.add_suffix(add)
            group.add(row)
        self.rows.append(group)

    def _add_to(self, item):
        """Pick a file for a specific slot (DLL, plugin or shaders); archives go through the menu."""
        self.choose("Choose an upscaler file", item.id)

    def load(self, source, slot=None):
        try:
            upscalers.load(source, slot)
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
