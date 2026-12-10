# SPDX-License-Identifier: LGPL-3.0-or-later
"""Game header and settings editors for the PC layer and frontend modules."""

from pathlib import Path

from gi.repository import Adw, Gtk, Pango

from ..i18n import tr
from ..module_provider import Launch, LaunchOptions
from ..pc_games import (PRESETS, PcSettings, fsr4_backend, load_settings, pc_launch,
                        profile_path, save_settings, steam_launch_options)
from ..storage import layer_tools
from .common import (button, content_box, copy_text, cover_widget, launch_process, message,
                     preferences_group, scroll)


def game_body(game):
    body = content_box()
    header = Gtk.Box(spacing=18)
    header.append(cover_widget(game, 102, 132))
    info = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6, valign=Gtk.Align.CENTER)
    title = Gtk.Label(label=game.title, wrap=True, xalign=0)
    title.add_css_class("title-1")
    info.append(title)
    for text in (game.detail, str(game.path)):
        if text:
            label = Gtk.Label(label=text, xalign=0, wrap=True, wrap_mode=Pango.WrapMode.WORD_CHAR,
                              selectable=True)
            label.add_css_class("dim-label")
            info.append(label)
    header.append(info)
    body.append(header)
    clamp = Adw.Clamp(maximum_size=740, tightening_threshold=520, child=body)
    return body, scroll(clamp)


def _combo(group, title, items, selected):
    labels = Gtk.StringList.new([label for _key, label in items])
    row = Adw.ComboRow(title=tr(title), model=labels, selected=selected)
    group.add(row)
    return row


def _switch(group, title, active):
    row = Adw.SwitchRow(title=tr(title), active=active)
    group.add(row)
    return row


class PcSettingsPage:
    def __init__(self, window, game):
        self.window, self.game = window, game
        self.path = profile_path(game)
        self.saved = load_settings(self.path)
        body, self.widget = game_body(game)
        group = preferences_group("Vulkan layer")
        manifests = layer_tools()["layer_install_dir"]()
        if not (manifests / "VkLayer_bine_implicit.json").is_file():
            group.set_description(tr("Install the Vulkan layer to use these settings."))
        body.append(group)
        self.enabled = _switch(group, "Enable bine", self.saved.enabled)
        self.backends = [("off", tr("Off")), ("fsr31", "FSR 3.1"), ("fsr4", "FSR 4")]
        if self.saved.backend not in dict(self.backends):
            self.backends.append((self.saved.backend, f"{tr('Custom')} · {self.saved.backend}"))
        self.backend = _combo(group, "Upscaler", self.backends,
                              list(dict(self.backends)).index(self.saved.backend))
        self.presets = [(scale, tr(title)) for scale, title in
                        zip(PRESETS.values(), ("Quality", "Balanced", "Performance", "Ultra Performance"))]
        if self.saved.scale not in dict(self.presets):
            self.presets.append((self.saved.scale, f"{tr('Custom')} · {self.saved.scale:g}"))
        self.preset = _combo(group, "Quality preset", self.presets,
                             list(dict(self.presets)).index(self.saved.scale))
        self.drs = _switch(group, "DRS viewport", self.saved.drs)
        self.overlay = _switch(group, "In-game overlay", self.saved.overlay)
        self.overlay.set_subtitle("Insert")
        self.sharpness = Adw.SpinRow.new_with_range(0, 1, .05)
        self.sharpness.set_title(tr("Sharpness"))
        self.sharpness.set_digits(2)
        self.sharpness.set_value(self.saved.sharpness)
        group.add(self.sharpness)

        launch = preferences_group("Steam launch options" if game.steam_id else "Launch")
        body.append(launch)
        if game.steam_id:
            self.preview = Adw.ActionRow()
            self.preview.add_suffix(button("Copy", self._copy))
            launch.add(self.preview)
        actions = Gtk.Box(spacing=8, halign=Gtk.Align.END)
        actions.append(button("Save", self._save, "suggested-action"))
        if not game.steam_id:
            actions.append(button("Play", self._play))
        body.append(actions)
        self.backend.connect("notify::selected", lambda *_args: self._sync())
        self.enabled.connect("notify::active", lambda *_args: self._sync())
        self._sync()

    def _settings(self):
        return PcSettings(self.enabled.get_active(), self.backends[self.backend.get_selected()][0],
                          self.presets[self.preset.get_selected()][0], self.drs.get_active(),
                          self.overlay.get_active(), self.sharpness.get_value())

    def _sync(self):
        settings = self._settings()
        scalable = settings.enabled and settings.backend != "off"
        self.backend.set_sensitive(settings.enabled)
        self.preset.set_sensitive(scalable)
        self.drs.set_sensitive(scalable)
        self.overlay.set_sensitive(settings.enabled)
        self.sharpness.set_sensitive(scalable)
        self.backend.set_subtitle(tr("FSR 4 requires an installed compatible backend.")
                                  if settings.backend == "fsr4" and not Path(fsr4_backend()).is_file()
                                  else "")
        if self.game.steam_id:
            self.preview.set_title(steam_launch_options(settings, self.path))

    def _save(self, announce=True):
        try:
            self.saved = save_settings(self.game, self.path, self._settings(), self.saved)
        except (OSError, ValueError) as error:
            message(self.window, "Operation failed", str(error))
            return False
        if announce:
            message(self.window, "Saved")
        return True

    def _copy(self):
        if self._save(announce=False):
            copy_text(self.window, steam_launch_options(self.saved, self.path))

    def _play(self):
        if self._save(announce=False):
            try:
                argv, env = pc_launch(self.game, self.saved)
                launch_process(self.window, Launch(argv, env, self.game.path.parent))
            except OSError as error:
                message(self.window, "Operation failed", str(error))


class ModuleSettingsPage:
    def __init__(self, window, module, provider, game, settings):
        self.window, self.module, self.provider, self.game = window, module, provider, game
        self.store = settings
        options = self.store.load(module, game)
        body, self.widget = game_body(game)
        group = preferences_group("Launch")
        body.append(group)
        self.profile = Adw.EntryRow(title=tr("Frontend profile"))
        self.profile.set_text(options.profile or provider.default_profile(module, game))
        if provider.uses_profile:
            group.add(self.profile)
        self.command = Adw.EntryRow(title=tr("Launch command"), text=options.command)
        self.arguments = Adw.EntryRow(title=tr("Extra arguments"), text=options.arguments)
        group.add(self.command)
        group.add(self.arguments)
        self.preview = Gtk.Label(wrap=True, wrap_mode=Pango.WrapMode.WORD_CHAR, xalign=0,
                                 selectable=True, css_classes=["dim-label", "monospace"])
        body.append(self.preview)
        actions = Gtk.Box(spacing=8, halign=Gtk.Align.END)
        actions.append(button("Copy", self._copy))
        actions.append(button("Save", self._save, "suggested-action"))
        self.play = button("Play", self._play)
        actions.append(self.play)
        body.append(actions)
        for row in (self.profile, self.command, self.arguments):
            row.connect("changed", lambda _row: self._sync())
        self._sync()

    def _options(self):
        return LaunchOptions(self.command.get_text(), self.arguments.get_text(),
                             self.profile.get_text())

    def _spec(self):
        return self.provider.launch(self.module, self.game, self._options())

    def _sync(self):
        try:
            spec = self._spec()
        except ValueError as error:
            self.preview.set_text(str(error))
            self.play.set_sensitive(False)
            return
        self.play.set_sensitive(spec is not None)
        if spec:
            self.preview.set_text(spec.preview())
        else:
            prompt = ("Set a frontend profile or enter a launch command."
                      if self.provider.uses_profile else "Set a launch command for this game.")
            self.preview.set_text(tr(prompt))

    def _save(self, announce=True):
        try:
            self._spec()
            self.store.save(self.module, self.game, self._options())
        except (OSError, ValueError) as error:
            message(self.window, "Operation failed", str(error))
            return False
        if announce:
            message(self.window, "Saved")
        return True

    def _copy(self):
        try:
            if spec := self._spec():
                copy_text(self.window, spec.preview())
        except ValueError as error:
            message(self.window, "Operation failed", str(error))

    def _play(self):
        if self._save(announce=False) and (spec := self._spec()):
            launch_process(self.window, spec)
