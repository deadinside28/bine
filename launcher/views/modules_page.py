# SPDX-License-Identifier: LGPL-3.0-or-later
"""Connect, discover and configure frontend modules."""

from pathlib import Path
import threading

from gi.repository import Adw, GLib, Gtk, Pango

from ..i18n import localized, tr
from ..modules import MANIFEST, discover_modules, is_archive
from ..storage import modules_dir
from .common import FolderCard, button, choose_path, content_box, icon_button, message, preferences_group, scroll


class ModulesPage:
    def __init__(self, window, registry, changed):
        self.window, self.registry, self.changed = window, registry, changed
        self.found = None
        self.body = content_box()
        actions = Gtk.Box(spacing=8)
        menu = Gtk.MenuButton(label=tr("Connect module…"))
        menu.add_css_class("suggested-action")
        popover = Gtk.Popover()
        options = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4,
                          margin_start=6, margin_end=6, margin_top=6, margin_bottom=6)
        for label, folder, title in (("Module archive…", False, "Choose a module archive"),
                                     ("Module directory…", True, "Choose a module directory"),
                                     ("Manifest, library or AppImage…", False, "Choose a module")):
            def select(folder=folder, title=title):
                popover.popdown()
                choose_path(window, title, self._connect, folder=folder)

            options.append(button(label, select, "flat"))
        popover.set_child(options)
        menu.set_popover(popover)
        self.connect_menu = menu
        actions.append(menu)
        actions.append(button("Find modules", self._discover))
        self.install_spinner = Gtk.Spinner(visible=False)
        self.install_label = Gtk.Label(xalign=0, visible=False)
        self.install_label.add_css_class("dim-label")
        actions.append(self.install_spinner)
        actions.append(self.install_label)
        self._installing = False
        self.body.append(actions)
        self.card = FolderCard(window, "Modules folder", modules_dir)
        self.body.append(self.card.group)
        self.rows = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=16)
        self.body.append(self.rows)
        self.widget = scroll(Adw.Clamp(maximum_size=740, child=self.body))
        self._refresh()

    def _refresh(self):
        self.card.refresh()
        while child := self.rows.get_first_child():
            self.rows.remove(child)
        if not self.registry.modules:
            empty = Adw.StatusPage(title=tr("No modules connected"),
                                   description=tr("Connect a module to add its game library to the sidebar."),
                                   icon_name="application-x-addon-symbolic")
            empty.add_css_class("compact")
            self.rows.append(empty)
        for module in self.registry.modules.values():
            group = preferences_group(module.name)
            switch = Adw.SwitchRow(title=tr("Enable module"), active=module.enabled,
                                   subtitle=" · ".join(filter(None, (localized(module.tab_title),
                                                                      module.version))))
            switch.connect("notify::active", self._toggle, module.id)
            group.add(switch)
            row = Adw.ActionRow(title=tr("Games folder"),
                                subtitle=module.games_dir or tr("Games folder unset"))
            row.add_suffix(icon_button("folder-open-symbolic", "Choose games folder…",
                                       lambda module=module: self._choose_games(module)))
            group.add(row)
            remove = Adw.ActionRow(title=tr("Remove"))
            remove.add_suffix(icon_button("user-trash-symbolic", "Remove",
                                          lambda module=module: self._remove(module.id)))
            group.add(remove)
            self.rows.append(group)
        if self.found is not None:
            self._show_discovered()

    def _show_discovered(self):
        group = preferences_group("Found locally")
        self.rows.append(group)
        candidates = [module for module in self.found if module.id not in self.registry.modules]
        if not candidates:
            group.set_description(tr("No new modules found"))
        for module in candidates:
            row = Adw.ActionRow(title=module.name, subtitle=module.source or localized(module.tab_title))
            row.add_suffix(button("Connect", lambda module=module: self._connect(module)))
            group.add(row)

    def _set_installing(self, active, label=""):
        self._installing = active
        self.connect_menu.set_sensitive(not active)
        self.install_spinner.set_visible(active)
        self.install_label.set_visible(active)
        if active:
            self.install_spinner.start()
            self.install_label.set_text(label or tr("Installing module…"))
        else:
            self.install_spinner.stop()
            self.install_label.set_text("")

    def _connect(self, source):
        if self._installing:
            return
        # Archives and directories are unpacked into <portable_root>/modules/<id>/ on a worker thread
        # so the GTK4 window never freezes while extracting large bundles.
        installed = is_archive(source) or (
            isinstance(source, (str, Path)) and Path(source).is_dir() and (Path(source) / MANIFEST).is_file()
        )
        if not installed:
            try:
                self.registry.connect(source)
            except (OSError, ValueError) as error:
                message(self.window, "Operation failed", str(error))
                return
            self.changed()
            self._refresh()
            return

        name = Path(source).name
        self._set_installing(True, tr("Installing module…") + f" ({name})")

        def worker():
            error_text = None
            try:
                self.registry.install(source)
            except (OSError, ValueError) as error:
                error_text = str(error)

            def done():
                self._set_installing(False)
                if error_text is not None:
                    message(self.window, "Operation failed", error_text)
                else:
                    self.changed()
                    self._refresh()
                    message(self.window, "Module installed", name)
                return False

            GLib.idle_add(done)

        threading.Thread(target=worker, daemon=True).start()

    def _discover(self):
        try:
            self.found = discover_modules()
        except (OSError, ValueError) as error:
            message(self.window, "Operation failed", str(error))
            return
        self._refresh()

    def _toggle(self, switch, _property, module_id):
        enabled = switch.get_active()
        if self.registry.modules[module_id].enabled == enabled:
            return
        try:
            self.registry.update(module_id, enabled=enabled)
        except OSError as error:
            switch.set_active(not enabled)
            message(self.window, "Operation failed", str(error))
            return
        self.changed()

    def _choose_games(self, module):
        def selected(path):
            if module.id in self.registry.modules:
                self.registry.update(module.id, games_dir=path)
                self.changed()
                self._refresh()

        choose_path(self.window, "Choose games folder…", selected, folder=True)

    def _remove(self, module_id):
        try:
            self.registry.remove(module_id)
        except OSError as error:
            message(self.window, "Operation failed", str(error))
            return
        self.changed()
        self._refresh()
