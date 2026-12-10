# SPDX-License-Identifier: LGPL-3.0-or-later
"""Searchable adaptive game grid shared by all libraries."""

from gi.repository import Adw, Gtk, Pango

from ..i18n import tr
from .common import content_box, cover_widget, icon_button, scroll


POSTER_WIDTH, POSTER_HEIGHT = 150, 225  # 2:3, like the Steam library


class GamesGrid(Gtk.Box):
    def __init__(self, window, load_games, open_game, add=None):
        super().__init__(orientation=Gtk.Orientation.VERTICAL)
        self.window, self.load_games, self.open_game = window, load_games, open_game
        self.empty_description = ("Add an executable or install a game in Steam, then refresh."
                                  if add else "Set a games folder in Modules and refresh the library.")
        actions = content_box()
        actions.set_margin_bottom(12)
        self.append(actions)
        toolbar = Gtk.Box(spacing=8)
        actions.append(toolbar)

        self.search = Gtk.SearchEntry(hexpand=True, placeholder_text=tr("Search games"))
        toolbar.append(self.search)
        toolbar.append(icon_button("view-refresh-symbolic", "Refresh", self.refresh))
        if add:
            toolbar.append(icon_button("list-add-symbolic", "Add game…", add))

        self.stack = Gtk.Stack(vexpand=True)
        self.empty = Adw.StatusPage(icon_name="applications-games-symbolic")
        self.grid = Gtk.FlowBox(selection_mode=Gtk.SelectionMode.NONE, homogeneous=True,
                                min_children_per_line=2, max_children_per_line=12,
                                row_spacing=10, column_spacing=8, valign=Gtk.Align.START,
                                halign=Gtk.Align.CENTER, margin_start=14, margin_end=14, margin_bottom=18)
        self.grid.set_filter_func(self._matches)
        self.grid.connect("child-activated", lambda _box, child: self.open_game(child.game))
        self.search.connect("search-changed", lambda _entry: self._filter())
        self.stack.add_named(self.empty, "empty")
        self.stack.add_named(scroll(self.grid), "games")
        self.append(self.stack)
        self.games = []
        self.refresh()

    def _query(self):
        return self.search.get_text().strip().casefold()

    def _matches(self, child):
        return self._query() in child.search_text

    def _filter(self):
        self.grid.invalidate_filter()
        if any(self._query() in child.search_text for child in self.games):
            self.stack.set_visible_child_name("games")
        else:
            self.empty.set_title(tr("No matching games" if self.games else "No games found"))
            self.empty.set_description("" if self.games else tr(self.empty_description))
            self.stack.set_visible_child_name("empty")

    def refresh(self):
        try:
            games = sorted(self.load_games(), key=lambda game: game.title.casefold())
        except (OSError, ValueError, TypeError, KeyError) as error:
            self.empty.set_title(tr("Could not read the library"))
            self.empty.set_description(str(error))
            self.stack.set_visible_child_name("empty")
            return

        for child in self.games:
            self.grid.remove(child)
        self.games = []
        for game in games:
            child = Gtk.FlowBoxChild()
            child.add_css_class("game-card")
            child.set_overflow(Gtk.Overflow.HIDDEN)
            child.game = game
            child.search_text = f"{game.title} {game.detail} {game.path}".casefold()
            child.set_tooltip_text(game.title)
            child.update_property([Gtk.AccessibleProperty.LABEL], [game.title])
            box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0, width_request=POSTER_WIDTH)
            box.append(cover_widget(game, POSTER_WIDTH, POSTER_HEIGHT))
            caption = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=1, css_classes=["game-caption"])
            title = Gtk.Label(label=game.title, ellipsize=Pango.EllipsizeMode.END, xalign=0,
                              max_width_chars=1, css_classes=["game-title"])
            caption.append(title)
            if game.detail:
                detail = Gtk.Label(label=game.detail, ellipsize=Pango.EllipsizeMode.END, xalign=0,
                                   max_width_chars=1, css_classes=["dim-label", "caption"])
                caption.append(detail)
            box.append(caption)
            child.set_child(box)
            self.games.append(child)
            self.grid.append(child)
        self._filter()
