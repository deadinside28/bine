# SPDX-License-Identifier: LGPL-3.0-or-later
"""Version, description, active modules and structured, collapsed attribution."""

from gi.repository import Adw, Gtk, Pango

from ..i18n import ABOUT_DESCRIPTION, LICENSE_ID, localized, tr
from ..storage import ROOT
from .common import content_box, preferences_group, scroll

AUTHORS_SECTIONS = {
    "project": "Project",
    "assistants": "AI coding assistants",
    "community": "Pull requests and community forks",
    "upstream": "Upstream projects and core authors",
    "libraries": "Bundled and linked third-party libraries",
}


def version():
    return (ROOT / "VERSION").read_text(encoding="utf-8").strip()


def authors_tables():
    """AUTHORS.md tables by section: {section_key: [cells, ...]} (nothing is dropped)."""
    titles = {value: key for key, value in AUTHORS_SECTIONS.items()}
    tables, section = {key: [] for key in AUTHORS_SECTIONS}, None
    for line in (ROOT / "AUTHORS.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            section = titles.get(line[3:].strip())
        elif section and line.startswith("|"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if cells[0] in ("Handle", "Assistant") or cells[0].startswith("---"):
                continue
            tables[section].append(cells)
    return tables


def display_name(cells):
    return cells[1] if len(cells) >= 4 else cells[0].partition(" (`")[0]


def contributors():
    """Every attributed name, in AUTHORS.md order (kept for tests and tooling)."""
    for rows in authors_tables().values():
        for cells in rows:
            yield display_name(cells)


def _names(rows):
    return " · ".join(dict.fromkeys(display_name(cells) for cells in rows))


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
    tables = authors_tables()

    modules = preferences_group("Active modules")
    if not active_modules:
        modules.set_description(tr("No active modules"))
    for module in active_modules:
        modules.add(Adw.ActionRow(title=module.name, subtitle=localized(module.tab_title)))
    body.append(modules)

    group = Adw.PreferencesGroup()
    body.append(group)

    authors = _expander("Authors and development")
    for cells in tables["project"]:
        authors.add_row(Adw.ActionRow(title=display_name(cells), subtitle=tr("Main author"), use_markup=False))
    authors.add_row(_text(_names(tables["assistants"]), "AI assistants"))
    group.add(authors)

    credits = _expander("Contributors and upstream projects")
    credits.add_row(_text(_names(tables["community"]), "Community contributors"))
    credits.add_row(_text(_names(tables["upstream"]), "Upstream projects and core authors"))
    group.add(credits)

    libraries = _expander("Third-party libraries and licenses")
    for cells in tables["libraries"]:
        detail = " — ".join(cell for cell in cells[2:4] if cell)
        row = Adw.ActionRow(title=display_name(cells), subtitle=detail, use_markup=False)
        row.set_subtitle_lines(0)
        libraries.add_row(row)
    group.add(libraries)
    page = scroll(Adw.Clamp(maximum_size=740, child=body))
    page.expanders = (authors, credits, libraries)
    return page
