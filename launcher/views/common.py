# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared widgets, file selection and child process handling."""

from gi.repository import Adw, Gdk, GdkPixbuf, Gio, GLib, Gtk

from ..i18n import tr
from ..storage import create_folder, display_path, folder_exists


def button(label, callback, style=None):
    widget = Gtk.Button(label=tr(label))
    if style:
        widget.add_css_class(style)
    widget.connect("clicked", lambda _button: callback())
    return widget


def icon_button(icon, label, callback):
    widget = Gtk.Button(icon_name=icon, tooltip_text=tr(label))
    widget.update_property([Gtk.AccessibleProperty.LABEL], [tr(label)])
    widget.connect("clicked", lambda _button: callback())
    return widget


def cover_widget(game, width, height):
    cover = Gtk.Box(css_classes=["game-cover"])
    cover.set_size_request(width, height)
    cover.set_overflow(Gtk.Overflow.HIDDEN)  # clips the poster to the rounded corners
    if game.cover:
        try:
            pixbuf = GdkPixbuf.Pixbuf.new_from_file_at_scale(str(game.cover), 2 * width, 2 * height, True)
            # Poster art is 2:3; a wide header fallback is cropped by ContentFit.COVER below
            picture = Gtk.Picture(paintable=Gdk.Texture.new_for_pixbuf(pixbuf), can_shrink=True,
                                  content_fit=Gtk.ContentFit.COVER, hexpand=True, vexpand=True)
            cover.append(picture)
            return cover
        except GLib.Error:
            pass
    icon = Gtk.Image(icon_name="applications-games-symbolic", pixel_size=40,
                     hexpand=True, vexpand=True)
    cover.append(icon)
    return cover


def scroll(child):
    scroller = Gtk.ScrolledWindow(hscrollbar_policy=Gtk.PolicyType.NEVER, vexpand=True)
    scroller.set_child(child)
    return scroller


def content_box(spacing=18):
    return Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=spacing,
                   margin_start=22, margin_end=22, margin_top=18, margin_bottom=22)


def preferences_group(title):
    return Adw.PreferencesGroup(title=tr(title))


def message(window, title, detail=None):
    toast = Adw.Toast(title=tr(title), timeout=5)
    if detail:
        toast.set_use_markup(False)
        toast.set_title(f"{tr(title)}\n{detail}")
    window.toasts.add_toast(toast)


def choose_path(window, title, callback, folder=False):
    dialog = Gtk.FileDialog(title=tr(title))
    finish = dialog.select_folder_finish if folder else dialog.open_finish

    def selected(_dialog, result):
        try:
            file = finish(result)
        except GLib.Error as error:
            if not error.matches(Gtk.dialog_error_quark(), Gtk.DialogError.DISMISSED):
                message(window, "Operation failed", error.message)
            return
        if not file.get_path():
            message(window, "Operation failed", file.get_uri())
            return
        try:
            callback(file.get_path())
        except (OSError, ValueError) as error:
            message(window, "Operation failed", str(error))

    start = dialog.select_folder if folder else dialog.open
    start(window, None, selected)


def copy_text(window, text):
    window.get_clipboard().set(text)
    message(window, "Copied")


def launch_process(window, spec):
    launcher = Gio.SubprocessLauncher()
    if spec.cwd:
        launcher.set_cwd(str(spec.cwd))
    for key, value in spec.env.items():
        launcher.setenv(key, value, True)
    try:
        process = launcher.spawnv(spec.argv)
    except GLib.Error as error:
        message(window, "Operation failed", error.message)
        return

    def exited(child, result):
        if child.wait_finish(result) and not child.get_successful():
            message(window, tr("Game process exited with status {status}", status=child.get_status()
                               if child.get_if_signaled() else child.get_exit_status()))

    process.wait_async(None, exited)


class FolderCard:
    """Catalog card: folder icon, path and the "Create folder" / "Open folder" buttons.

    The folder is never created silently; only the buttons (or a later save/install) create it.
    """

    def __init__(self, window, title, path_fn, changed=None):
        self.window, self.path_fn, self.changed = window, path_fn, changed
        self.group = preferences_group(title)
        self.row = Adw.ActionRow(title=tr(title), subtitle_selectable=True)
        self.row.add_prefix(Gtk.Image(icon_name="folder-symbolic"))
        self.create = Gtk.Button(valign=Gtk.Align.CENTER)
        self.create.connect("clicked", lambda _button: self.make())
        self.open = button("Open folder", self.open_folder)
        self.open.set_valign(Gtk.Align.CENTER)
        self.row.add_suffix(self.create)
        self.row.add_suffix(self.open)
        self.group.add(self.row)
        self.refresh()

    def refresh(self):
        path = self.path_fn()
        exists = folder_exists(path)
        self.row.set_subtitle(display_path(path))
        self.create.set_label(tr("Created ✓") if exists else tr("Create folder"))
        self.create.set_sensitive(not exists)
        for css, on in (("flat", exists), ("suggested-action", not exists)):
            (self.create.add_css_class if on else self.create.remove_css_class)(css)

    def make(self):
        """Create the folder, toast and update the button state; True on success."""
        try:
            create_folder(self.path_fn())
        except OSError as error:
            message(self.window, "Operation failed", str(error))
            return False
        message(self.window, "Folder created")
        self.refresh()
        if self.changed:
            self.changed()
        return True

    def open_folder(self):
        path = self.path_fn()
        if not folder_exists(path) and not self.make():
            return
        Gtk.FileLauncher.new(Gio.File.new_for_path(str(path))).launch(self.window, None, None, None)
