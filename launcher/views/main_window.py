# SPDX-License-Identifier: LGPL-3.0-or-later
"""Window, live sidebar and navigation stack."""

from gi.repository import Adw, Gtk, Pango

from ..i18n import localized, tr
from ..modules import ModuleGameSettings, ModuleRegistry, PROVIDERS
from ..pc_games import PcLibrary
from ..storage import ensure_layout, fallback_notice
from .about_page import about_page
from .common import choose_path, icon_button, message
from .game_settings_page import ModuleSettingsPage, PcSettingsPage
from .games_grid import GamesGrid
from .modules_page import ModulesPage
from .upscalers_page import UpscalersPage


class MainWindow(Adw.ApplicationWindow):
    def __init__(self, app):
        super().__init__(application=app, title="bine", default_width=1080, default_height=710)
        self.set_size_request(350, 380)
        self.startup_error = None
        try:
            ensure_layout()
        except OSError as error:
            self.startup_error = str(error)
        try:
            self.registry = ModuleRegistry()
            registry_error = None
        except (OSError, ValueError) as error:
            # Keep the PC library accessible and surface the error when modules are opened.
            self.registry, registry_error = None, str(error)
        self.registry_error = registry_error
        self.pc = PcLibrary()
        self.module_settings = ModuleGameSettings()
        self.current = ("pc", "")
        self.toasts = Adw.ToastOverlay()
        self.split = Adw.OverlaySplitView(sidebar_width_fraction=.23, min_sidebar_width=210,
                                          max_sidebar_width=250, show_sidebar=True)
        self.toasts.set_child(self.split)
        self.set_content(self.toasts)

        self.nav = Adw.NavigationView()
        self.nav.set_animate_transitions(True)
        self.split.set_content(self.nav)
        self.root_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        self.root_header = Adw.HeaderBar()
        self.root_header.pack_start(icon_button("sidebar-show-symbolic", "Open sidebar",
                                                self._toggle_sidebar))
        self.root_box.append(self.root_header)
        self.root = Adw.NavigationPage(child=self.root_box, title=tr("PC Games"))
        self.nav.add(self.root)
        self.root_content = None

        self.split.set_sidebar(self._sidebar())
        breakpoint = Adw.Breakpoint.new(Adw.BreakpointCondition.parse("max-width: 700sp"))
        breakpoint.add_setter(self.split, "collapsed", True)
        breakpoint.add_setter(self.split, "show-sidebar", False)
        self.add_breakpoint(breakpoint)
        self.split.connect("notify::show-sidebar", self._sync_header)
        self.split.connect("notify::collapsed", self._sync_header)
        self._sync_header()
        self._rebuild_sidebar()
        self._show(("pc", ""))
        if notice := fallback_notice():
            self.toasts.add_toast(Adw.Toast(title=tr("Using {used} because {readonly} is read-only. Move bine to a writable folder or use --home / BINE_HOME.",
                                                     used=notice[1], readonly=notice[0]),
                                            timeout=0))
        if self.startup_error:
            message(self, "Operation failed", self.startup_error)

    def _sidebar(self):
        sidebar = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, css_classes=["launcher-sidebar"])
        header = Adw.HeaderBar(show_end_title_buttons=False)
        header.set_title_widget(Adw.WindowTitle(title="bine"))
        sidebar.append(header)
        title = Gtk.Label(label=tr("Libraries"), xalign=0, margin_start=16, margin_top=13,
                          margin_bottom=6, css_classes=["heading", "dim-label"])
        sidebar.append(title)

        self.libraries = Gtk.ListBox(css_classes=["navigation-sidebar"])
        self.footer = Gtk.ListBox(css_classes=["navigation-sidebar"])
        self.libraries.connect("row-activated", self._activated, self.footer)
        self.footer.connect("row-activated", self._activated, self.libraries)
        scrolling = Gtk.ScrolledWindow(vexpand=True, hscrollbar_policy=Gtk.PolicyType.NEVER,
                                        child=self.libraries)
        sidebar.append(scrolling)
        sidebar.append(self.footer)
        self.footer.append(self._row(("upscalers", ""), tr("Upscalers"), "view-fullscreen-symbolic"))
        self.footer.append(self._row(("modules", ""), tr("Modules"), "application-x-addon-symbolic"))
        self.footer.append(self._row(("about", ""), tr("About"), "help-about-symbolic"))
        return sidebar

    @staticmethod
    def _row(key, title, icon):
        row = Gtk.ListBoxRow()
        row.key = key
        box = Gtk.Box(spacing=10, margin_top=4, margin_bottom=4, margin_start=5, margin_end=5)
        box.append(Gtk.Image(icon_name=icon))
        box.append(Gtk.Label(label=title, xalign=0, ellipsize=Pango.EllipsizeMode.END))
        row.set_child(box)
        return row

    def _rebuild_sidebar(self):
        while row := self.libraries.get_first_child():
            self.libraries.remove(row)
        rows = [self._row(("pc", ""), tr("PC Games"), "computer-symbolic")]
        if self.registry:
            for module in self.registry.active:
                rows.append(self._row(("module", module.id), localized(module.tab_title), module.icon))
        for row in rows:
            self.libraries.append(row)
        if self.current[0] in ("pc", "module"):
            selected = next((row for row in rows if row.key == self.current), None)
            self.libraries.select_row(selected or rows[0])
            if selected is None:
                self._show(("pc", ""))

    def _sync_header(self, *_args):
        sidebar_owns_buttons = self.split.get_show_sidebar() and not self.split.get_collapsed()
        self.root_header.set_show_start_title_buttons(not sidebar_owns_buttons)

    def _toggle_sidebar(self):
        self.split.set_show_sidebar(not self.split.get_show_sidebar())

    def _activated(self, _list, row, other):
        other.unselect_all()
        self._show(row.key)
        if self.split.get_collapsed():
            self.split.set_show_sidebar(False)

    def _show(self, key):
        self.current = key
        if self.nav.get_visible_page() != self.root:
            self.nav.pop_to_page(self.root)
        section, identifier = key
        if section == "pc":
            title = tr("PC Games")
            self.grid = GamesGrid(self, self.pc.games, self._open_pc, self._add_pc)
            widget = self.grid
        elif section == "module":
            module = self.registry.modules[identifier]
            provider = PROVIDERS[module.provider]
            title = localized(module.tab_title)
            widget = GamesGrid(self, lambda: provider.games(module),
                               lambda game: self._open_module(module, provider, game))
        elif section == "upscalers":
            title = tr("Upscalers")
            widget = UpscalersPage(self).widget
        elif section == "modules":
            title = tr("Modules")
            widget = (ModulesPage(self, self.registry, self._rebuild_sidebar).widget if self.registry
                      else Adw.StatusPage(title=tr("Operation failed"), description=self.registry_error))
        else:
            title = tr("About")
            widget = about_page(self.registry.active if self.registry else ())
        self.root.set_title(title)
        if self.root_content is not None:
            self.root_box.remove(self.root_content)
        self.root_content = widget
        self.root_box.append(widget)
        widget.set_vexpand(True)

    def _add_pc(self):
        def selected(path):
            self.pc.add(path)
            self.grid.refresh()

        choose_path(self, "Choose a game executable", selected)

    def _push_game(self, game, widget):
        layout = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        header = Adw.HeaderBar()
        header.set_show_start_title_buttons(self.root_header.get_show_start_title_buttons())
        self.root_header.bind_property("show-start-title-buttons", header, "show-start-title-buttons")
        layout.append(header)
        layout.append(widget)
        self.nav.push(Adw.NavigationPage(child=layout, title=game.title))

    def _open_pc(self, game):
        try:
            self._push_game(game, PcSettingsPage(self, game).widget)
        except (OSError, ValueError) as error:
            message(self, "Operation failed", str(error))

    def _open_module(self, module, provider, game):
        try:
            self._push_game(game, ModuleSettingsPage(self, module, provider, game,
                                                     self.module_settings).widget)
        except (OSError, ValueError, TypeError) as error:
            message(self, "Operation failed", str(error))
