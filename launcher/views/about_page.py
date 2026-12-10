# SPDX-License-Identifier: LGPL-3.0-or-later
"""Version, repository roles, credits and active modules."""

from gi.repository import Adw, Gtk, Pango

from ..i18n import ABOUT_DESCRIPTION, localized, tr
from ..storage import ROOT
from .common import content_box, preferences_group, scroll


def contributors():
    for line in (ROOT / "AUTHORS.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("|"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if cells[0] in ("Handle", "Assistant") or cells[0].startswith("---"):
                continue
            yield cells[1] if len(cells) >= 4 else cells[0].partition(" (`")[0]


def about_page(active_modules):
    body = content_box()
    version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    hero = Adw.StatusPage(title="bine", icon_name="applications-games-symbolic",
                          description=tr("Version {version}", version=version))
    hero.add_css_class("compact")
    body.append(hero)
    description = Gtk.Label(wrap=True, xalign=0, wrap_mode=Pango.WrapMode.WORD_CHAR,
                            label=tr(ABOUT_DESCRIPTION))
    body.append(description)

    licenses = preferences_group("Licenses")
    licenses.add(Adw.ActionRow(title="LGPL-3.0-or-later", subtitle="bine"))
    licenses.add(Adw.ActionRow(title="0BSD", subtitle="bine-sdk"))
    body.append(licenses)

    modules = preferences_group("Active modules")
    if not active_modules:
        modules.set_description(tr("No active modules"))
    for module in active_modules:
        modules.add(Adw.ActionRow(title=module.name, subtitle=localized(module.tab_title)))
    body.append(modules)

    credits = Adw.ExpanderRow(title=tr("Contributors"))
    names = Gtk.Label(label=" · ".join(dict.fromkeys(contributors())), wrap=True, selectable=True,
                      wrap_mode=Pango.WrapMode.WORD_CHAR, xalign=0, margin_start=12, margin_end=12,
                      margin_top=12, margin_bottom=12)
    credits.add_row(names)
    group = Adw.PreferencesGroup()
    group.add(credits)
    body.append(group)
    return scroll(Adw.Clamp(maximum_size=740, child=body))
