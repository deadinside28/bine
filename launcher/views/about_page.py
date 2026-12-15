# SPDX-License-Identifier: LGPL-3.0-or-later
"""Version, description, active modules and structured, collapsed attribution."""

from gi.repository import Adw, Gtk, Pango

from ..i18n import ABOUT_DESCRIPTION, LICENSE_ID, localized, tr
from ..storage import ROOT
from .common import content_box, preferences_group, scroll

AUTHOR = "deadinside28"

# Libraries the bine core really uses (name, license/purpose). Module-specific credits belong to
# the module card (`authors` in bine_module.json), never here.
LIBRARIES = (
    ("Khronos / Vulkan", "Vulkan-Headers, SPIRV-Headers — MIT / Apache-2.0"),
    ("AMD FidelityFX (MIT)", "FSR shaders and headers — MIT"),
    ("Vulkan Memory Allocator", "GPUOpen — MIT"),
    ("fmt", "Formatting library — MIT"),
    ("xxHash", "Fast hashing — BSD-2-Clause"),
    ("miniz", "Zip / deflate — MIT"),
    ("tsl::robin_map", "Fast hash tables — MIT"),
    ("GTK4 / libadwaita", "Launcher UI — LGPL-2.1-or-later"),
    ("Mesa", "GCN register / ACO opcode tables — MIT"),
    ("Valve", "Mesa ACO contributions — MIT"),
    ("NVIDIA", "DLSS SDK (optional, not distributed) — NVIDIA RTX SDK license"),
)


def version():
    path = ROOT / "VERSION"
    return path.read_text(encoding="utf-8").strip() if path.is_file() else "unknown"


def assistants():
    """AI assistant names from AUTHORS.md (a separate line, never mixed with the author)."""
    path = ROOT / "AUTHORS.md"
    if not path.is_file():
        return []
    names, section = [], False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            section = line[3:].strip() == "AI coding assistants"
        elif section and line.startswith("|"):
            cell = line.strip("|").split("|")[0].strip()
            if cell != "Assistant" and not cell.startswith("---"):
                names.append(cell.partition(" (`")[0])
    return names


def _text(label, heading=None):
    box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4, margin_start=12, margin_end=12,
                  margin_top=10, margin_bottom=10)
    if heading:
        title = Gtk.Label(label=tr(heading), xalign=0, css_classes=["heading"])
        box.append(title)
    box.append(Gtk.Label(label=label, wrap=True, selectable=True, xalign=0,
                         wrap_mode=Pango.WrapMode.WORD_CHAR))
    return box


def _expander(title, subtitle=None):
    expander = Adw.ExpanderRow(title=tr(title), expanded=False)
    if subtitle:
        expander.set_subtitle(subtitle)
    return expander


def _hero():
    hero = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8, halign=Gtk.Align.CENTER,
                   margin_top=6)
    hero.append(Gtk.Image(icon_name="applications-games-symbolic", pixel_size=64))
    hero.append(Gtk.Label(label="bine", css_classes=["title-1"]))
    hero.append(Gtk.Label(label=version(), halign=Gtk.Align.CENTER, css_classes=["version-pill"]))
    hero.append(Gtk.Label(label=tr(ABOUT_DESCRIPTION), wrap=True, justify=Gtk.Justification.CENTER,
                          wrap_mode=Pango.WrapMode.WORD_CHAR))
    hero.append(Gtk.Label(label=LICENSE_ID, css_classes=["dim-label", "caption"]))
    return hero


def about_page(active_modules):
    body = content_box()
    body.append(_hero())

    author = preferences_group("Author")
    author.add(Adw.ActionRow(title=AUTHOR, subtitle=tr("Main author"), use_markup=False))
    body.append(author)
    ai_names = assistants()
    if ai_names:
        body.append(Gtk.Label(label=f"{tr('AI development assistants')}: {' · '.join(ai_names)}",
                              wrap=True, xalign=0, css_classes=["dim-label", "caption"],
                              wrap_mode=Pango.WrapMode.WORD_CHAR, selectable=True))

    modules = preferences_group("Active modules")
    if not active_modules:
        modules.set_description(tr("No active modules"))
    for module in active_modules:
        row = Adw.ExpanderRow(title=module.name, expanded=False, use_markup=False)
        row.set_subtitle(" · ".join(filter(None, (localized(module.tab_title), module.version))))
        row.add_prefix(Gtk.Image(icon_name="application-x-addon-symbolic"))
        if module.authors:
            for name in module.authors:
                row.add_row(Adw.ActionRow(title=name, use_markup=False))
        else:
            row.add_row(Adw.ActionRow(title=tr("No attribution in the module manifest"),
                                      use_markup=False))
        modules.add(row)
    body.append(modules)

    group = Adw.PreferencesGroup()
    body.append(group)
    libraries = _expander("Third-party libraries and licenses")
    for name, detail in LIBRARIES:
        row = Adw.ActionRow(title=name, subtitle=detail, use_markup=False)
        row.set_subtitle_lines(0)
        libraries.add_row(row)
    group.add(libraries)
    page = scroll(Adw.Clamp(maximum_size=740, child=body))
    page.expanders = (libraries,)
    return page
