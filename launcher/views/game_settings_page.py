# SPDX-License-Identifier: LGPL-3.0-or-later
"""Game header and settings editors for the PC layer and frontend modules."""

from gi.repository import Adw, GLib, Gtk, Pango

from ..i18n import tr
from ..module_provider import Launch, LaunchOptions
from .. import layer_install, upscalers
from ..pc_games import (PRESETS, drop_duplicate_links, PcSettings, auto_drs, link_layer_profile, load_settings, pc_launch,
                        profile_path, save_settings)
from ..storage import layer_tools
from .common import (button, content_box, copy_text, cover_widget, launch_process, message,
                     preferences_group, scroll)


def game_body(game):
    body = content_box()
    header = Gtk.Box(spacing=18)
    header.append(cover_widget(game, 88, 132))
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
        # Synced with the upscaler registry: built-in plus really loaded backends.
        choices, custom = upscalers.profile_choices(self.saved.backend)
        self.backends = [("off", tr("Off")), *choices]
        if custom:
            self.backends.append((self.saved.backend, f"{tr('Custom')} · {self.saved.backend}"))
        self.backend = _combo(group, "Upscaler", self.backends,
                              list(dict(self.backends)).index(self.saved.backend))
        self.presets = [(scale, tr(title)) for scale, title in
                        zip(PRESETS.values(), ("Native (Native AA)", "Quality", "Balanced", "Performance", "Ultra Performance"))]
        if self.saved.scale not in dict(self.presets):
            self.presets.append((self.saved.scale, f"{tr('Custom')} · {self.saved.scale:g}"))
        self.preset = _combo(group, "Quality preset", self.presets,
                             list(dict(self.presets)).index(self.saved.scale))
        self.overlay = _switch(group, "In-game overlay", self.saved.overlay)
        self.overlay.set_subtitle("Insert")
        self.sharpness = Adw.SpinRow.new_with_range(0, 1, .05)
        self.sharpness.set_title(tr("Sharpness"))
        self.sharpness.set_digits(2)
        self.sharpness.set_value(self.saved.sharpness)
        group.add(self.sharpness)

        actions = Gtk.Box(spacing=8, halign=Gtk.Align.END)
        actions.append(button("Save", self._save, "suggested-action"))
        if not game.steam_id:
            actions.append(button("Play", self._play))
        body.append(actions)
        self._last_backend = self.saved.backend
        self.backend.connect("notify::selected", lambda *_args: self._backend_changed())
        self.enabled.connect("notify::active", lambda *_args: self._sync())
        self._sync()

    def _settings(self):
        # DRS has no switch: it follows the upscaler and preset (off for Off/Native, on otherwise).
        backend = self.backends[self.backend.get_selected()][0]
        scale = self.presets[self.preset.get_selected()][0]
        return PcSettings(self.enabled.get_active(), backend, scale, auto_drs(backend, scale),
                          self.overlay.get_active(), self.sharpness.get_value())

    def _backend_changed(self):
        backend = self.backends[self.backend.get_selected()][0]
        self._last_backend = backend
        self._sync()

    def _sync(self):
        settings = self._settings()
        scalable = settings.enabled and settings.backend != "off"
        self.backend.set_sensitive(settings.enabled)
        self.preset.set_sensitive(scalable)
        self.overlay.set_sensitive(settings.enabled)
        self.sharpness.set_sensitive(scalable)
        backend = settings.backend
        missing = backend not in ("off", "fsr31") and upscalers.library_path(backend) is None
        note = ""
        if missing and backend == "fsr411":
            note = tr("FSR 4.1.1 needs your own DLL/assets. Add them in the Upscalers tab.")
        elif missing:
            note = tr("This upscaler is not loaded. Add it in the Upscalers tab.")
        self.backend.set_subtitle(note)

    def _save(self, announce=True):
        try:
            layer_install.ensure_layer_installed()
            self.saved = save_settings(self.game, self.path, self._settings(), self.saved)
            drop_duplicate_links(self.game, self.path)
            link_layer_profile(self.path)
        except (OSError, ValueError) as error:
            message(self.window, "Operation failed", str(error))
            return False
        if announce:
            message(self.window, "Saved")
        return True

    def _play(self):
        if self._save(announce=False):
            try:
                argv, env = pc_launch(self.game, self.saved, self.path)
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
        self.launch_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4, visible=False)
        self.launch_label = Gtk.Label(label=tr("Launching…"), xalign=0)
        self.launch_label.add_css_class("dim-label")
        self.launch_progress = Gtk.ProgressBar(pulse_step=0.12)
        self.launch_box.append(self.launch_label)
        self.launch_box.append(self.launch_progress)
        body.append(self.launch_box)
        self._launch_pulse_id = 0
        self._launch_stop_id = 0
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

    def _stop_launch_indicator(self):
        if self._launch_pulse_id:
            GLib.source_remove(self._launch_pulse_id)
            self._launch_pulse_id = 0
        if self._launch_stop_id:
            GLib.source_remove(self._launch_stop_id)
            self._launch_stop_id = 0
        self.launch_box.set_visible(False)
        self._sync()
        return False

    def _start_launch_indicator(self):
        self._stop_launch_indicator()
        self.launch_label.set_text(tr("Launching…") + f" ({self.game.title})")
        self.launch_box.set_visible(True)
        self.play.set_sensitive(False)
        self.launch_progress.pulse()

        def pulse():
            if not self.launch_box.get_visible():
                self._launch_pulse_id = 0
                return False
            self.launch_progress.pulse()
            return True

        self._launch_pulse_id = GLib.timeout_add(80, pulse)
        self._launch_stop_id = GLib.timeout_add_seconds(8, self._stop_launch_indicator)

    def _play(self):
        if self._save(announce=False) and (spec := self._spec()):
            self._start_launch_indicator()
            launch_process(self.window, spec, on_exit=self._stop_launch_indicator)
