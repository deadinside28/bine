# SPDX-License-Identifier: LGPL-3.0-or-later
"""Integration fixtures for the launcher without launching any game process."""

from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from launcher.game import Game
from launcher.i18n import localized, tr
from launcher.module_provider import LaunchOptions
from launcher.modules import ModuleGameSettings, ModuleRegistry, PROVIDERS, discover_modules, module_from_path
from launcher.pc_games import (PcLibrary, PcSettings, discover_steam_games, load_settings,
                               profile_path, save_settings, steam_launch_options)
from launcher.providers.ps4 import parse_param_sfo, scan_games


def fixture_sfo():
    fields = ((b"TITLE", b"Fixture Adventure\0"), (b"TITLE_ID", b"CUSA12345\0"))
    keys, values, entries = bytearray(), bytearray(), bytearray()
    for key, value in fields:
        entries.extend(struct.pack("<HHIII", len(keys), 0x0204, len(value), len(value), len(values)))
        keys.extend(key + b"\0")
        values.extend(value)
    key_start = 20 + len(entries)
    header = struct.pack("<4s4I", b"\x00PSF", 0x101, key_start, key_start + len(keys), len(fields))
    return header + entries + keys + values


class LauncherTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def write(self, name, data):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, bytes):
            path.write_bytes(data)
        else:
            path.write_text(data, encoding="utf-8")
        return path

    def manifest(self):
        return self.write("frontend/bine_module.json", json.dumps({
            "id": "sample-frontend", "name": "Fixture frontend",
            "tab_title": {"en": "PS4 Games", "ru": "Игры PS4"}, "provider": "ps4",
            "kind": "frontend", "version": "2", "games_dir": "../games",
            "launcher_cmd": ["./frontend.AppImage", "--game", "{profile}"],
        }))

    def test_steam_libraries_and_covers(self):
        steam, library = self.root / "steam", self.root / "second library"
        self.write("steam/steamapps/libraryfolders.vdf",
                   f'"libraryfolders" {{ "0" {{ "path" "{steam}" }} "1" "{library}" }}')
        self.write("steam/steamapps/appmanifest_10.acf",
                   '"AppState" { "appid" "10" "name" "Home" "installdir" "Home" }')
        self.write("second library/steamapps/appmanifest_20.acf",
                   '"AppState" { "appid" "20" "name" "Away" "installdir" "Away" }')
        self.write("second library/steamapps/appmanifest_10.acf",
                   '"AppState" { "appid" "10" "name" "Duplicate" "installdir" "Copy" }')
        cover = self.write("steam/appcache/librarycache/20/artwork/library_600x900.jpg", b"cover")
        games = {game.steam_id: game for game in discover_steam_games([steam])}
        self.assertEqual(set(games), {"10", "20"})
        self.assertEqual(games["10"].title, "Home")
        self.assertEqual(games["20"].path, library / "steamapps/common/Away")
        self.assertEqual(games["20"].cover, cover)

    def test_module_registry_and_localized_tabs(self):
        manifest = self.manifest()
        registry_path = self.root / "config/modules.json"
        registry = ModuleRegistry(registry_path)
        self.assertEqual(registry.active, [])
        connected = registry.connect(manifest.parent)
        with patch.dict(os.environ, {"LANG": "ru_RU.UTF-8", "LC_ALL": "", "LC_MESSAGES": ""}):
            self.assertEqual([localized(m.tab_title) for m in registry.active], ["Игры PS4"])
            self.assertEqual(tr("Modules"), "Модули")
        with patch.dict(os.environ, {"LANG": "ru_RU.UTF-8", "LC_ALL": "en_US.UTF-8"}):
            self.assertEqual(localized(connected.tab_title), "PS4 Games")
        self.assertEqual(connected.games_dir, str(self.root / "games"))
        self.assertEqual(connected.launcher_cmd[0], str(manifest.parent / "frontend.AppImage"))
        self.assertEqual(ModuleRegistry(registry_path).active, [connected])
        registry.update(connected.id, enabled=False)
        self.assertEqual(ModuleRegistry(registry_path).active, [])
        registry.update(connected.id, enabled=True)
        self.assertEqual(registry.active, [connected])
        registry.remove(connected.id)
        self.assertEqual(ModuleRegistry(registry_path).modules, {})
        library = self.write("frontend/libmodule.so", b"fixture")
        self.assertEqual(module_from_path(library).library_path, str(library))

    def test_manual_games_and_layer_profile(self):
        path = self.write("a game/Game.exe", b"fixture")
        library = PcLibrary(self.root / "pc_games.json")
        library.add(path, "My Game")
        library.add(path, "My Game")
        game, = library.manual_games()
        self.assertEqual(game.path, path)
        self.assertEqual(game.title, "My Game")
        steam = Game("steam:123", "Fixture", self.root / "steam", steam_id="123")
        profile = self.write("profiles/Old_Profile.conf",
                             "# Keep me\nsteam_id=123\nplugin=/example/custom.so\n"
                             "enabled=1\nenabled=0\noverlay_key=Home\ndiagnostics=1\n")
        self.assertEqual(profile_path(steam, profile.parent), profile)
        self.assertFalse(load_settings(profile).enabled)
        settings = PcSettings(True, "fsr31", .59, True, False, .35)
        self.assertEqual(save_settings(steam, profile, settings), settings)
        self.assertEqual(load_settings(profile), settings)
        result = profile.read_text()
        self.assertIn("upscaler_backend=fsr3\n", result)
        self.assertIn("scale_mode=drs_viewport\n", result)
        self.assertIn("# Keep me\n", result)
        self.assertIn("plugin=/example/custom.so\n", result)
        self.assertIn("overlay_key=Home\n", result)
        self.assertEqual(result.count("enabled="), 1)
        self.assertEqual(steam_launch_options(settings, profile),
                         "BINE_UPSCALER_DIAGNOSTICS=1 %command%")
        self.assertEqual(steam_launch_options(replace(settings, enabled=False)),
                         "DISABLE_BINE_MODS=1 %command%")
        local_profile = profile_path(game, profile.parent)
        save_settings(game, local_profile, PcSettings())
        self.assertEqual(local_profile.name, "exe_Game.exe.conf")
        self.assertIn("exe=Game.exe\n", local_profile.read_text())
        self.assertIn("overlay_key=Insert\n", local_profile.read_text())

    def test_discovery_and_generic_catalog(self):
        manifest = self.write("data/bine/modules/example/bine_module.json", json.dumps({
            "id": "example", "name": "Example frontend", "games_dir": "library",
            "launcher_cmd": ["tool", "{game_path}", "{game_id}"],
        }))
        self.write("data/bine/modules/example/library/games.json", json.dumps([
            {"id": "demo", "title": "Demo", "path": "local game", "cover": "cover.jpg"},
        ]))
        with patch.dict(os.environ, {"XDG_DATA_HOME": str(self.root / "data"),
                                     "XDG_DATA_DIRS": str(self.root / "system")}):
            self.write("data/bine/bine-ps4/launcher/bb-launcher.sh", "#!/bin/sh\n")
            found = {module.id: module for module in discover_modules()}
        self.assertIn("bine-ps4", found)
        module = found["example"]
        self.assertEqual(module.source, str(manifest))
        provider = PROVIDERS[module.provider]
        game, = provider.games(module)
        self.assertEqual(game.cover, manifest.parent / "library/cover.jpg")
        spec = provider.launch(module, game, LaunchOptions())
        self.assertEqual(spec.argv, ("tool", str(game.path), "demo"))

    def test_ps4_sfo_and_launch_options(self):
        sfo = fixture_sfo()
        self.assertEqual(parse_param_sfo(sfo), {"TITLE": "Fixture Adventure", "TITLE_ID": "CUSA12345"})
        with self.assertRaises(ValueError):
            parse_param_sfo(sfo[:-1])
        self.write("games/Adventure/sce_sys/param.sfo", sfo)
        self.write("games/Broken/sce_sys/param.sfo", b"bad")
        cover = self.write("games/Adventure/sce_sys/icon0.png", b"image")
        game, = scan_games(self.root / "games")
        self.assertEqual(game.cover, cover)
        self.assertEqual(game.detail, "CUSA12345")
        self.assertEqual(scan_games(game.path), [game])
        module = ModuleRegistry(self.root / "modules.json").connect(self.manifest())
        provider = PROVIDERS[module.provider]
        self.assertIsNone(provider.launch(module, game, LaunchOptions()))
        options = LaunchOptions(arguments='--flag "two words"', profile="example-game")
        store = ModuleGameSettings(self.root / "module_games.json")
        store.save(module, game, options)
        self.assertEqual(store.load(module, game), options)
        spec = provider.launch(module, game, options)
        self.assertEqual(spec.argv[1:], ("--game", "example-game", "--flag", "two words"))
        self.assertEqual(spec.env, {"BB_GAME_DIR": str(game.path)})

    def test_gtk_import(self):
        if importlib.util.find_spec("gi") is None:
            self.skipTest("PyGObject is unavailable")
        import gi
        try:
            gi.require_version("Gtk", "4.0")
            gi.require_version("Adw", "1")
        except ValueError as error:
            self.skipTest(str(error))
        from launcher.bine_launcher import Application
        from gi.repository import Adw
        self.assertTrue(issubclass(Application, Adw.Application))

    @unittest.skipUnless(os.environ.get("BINE_LAUNCHER_UI_SMOKE") == "1", "requires a display")
    def test_gtk_navigation(self):
        from launcher.bine_launcher import Application
        from gi.repository import Gio, GLib

        self.write("games/Adventure/sce_sys/param.sfo", fixture_sfo())
        env = {"XDG_CONFIG_HOME": str(self.root / "config"), "XDG_DATA_HOME": str(self.root / "data"),
               "LC_ALL": "en_US.UTF-8"}
        with patch.dict(os.environ, env):
            PcLibrary().add(self.write("Game.bin", b"fixture"), "PC Fixture")
            with patch("launcher.pc_games.discover_steam_games", return_value=[]):
                app = Application()
                app.set_flags(Gio.ApplicationFlags.NON_UNIQUE)
                self.assertTrue(app.register())
                app.activate()
                window = app.get_active_window()
                self.assertEqual(window.root.get_title(), "PC Games")
                self.assertIsNone(window.libraries.get_row_at_index(1))
                window.grid.search.set_text("unmatched")
                window.grid._filter()
                self.assertEqual(window.grid.stack.get_visible_child_name(), "empty")
                window.grid.search.set_text("")
                window.grid._filter()
                window.grid.grid.emit("child-activated", window.grid.games[0])
                self.assertEqual(window.nav.get_visible_page().get_title(), "PC Fixture")
                self.assertTrue(window.nav.pop())

                body = window.root_box
                window.footer.emit("row-activated", window.footer.get_row_at_index(0))
                self.assertEqual(window.root.get_title(), "Modules")
                module = window.registry.connect(self.manifest())
                window._rebuild_sidebar()
                row = window.libraries.get_row_at_index(1)
                self.assertIsNotNone(row)
                window.libraries.emit("row-activated", row)
                self.assertEqual(window.root.get_title(), "PS4 Games")
                grid = body.get_last_child()
                grid.grid.emit("child-activated", grid.games[0])
                self.assertEqual(window.nav.get_visible_page().get_title(), "Fixture Adventure")
                self.assertTrue(window.nav.pop())
                window.registry.update(module.id, enabled=False)
                window._rebuild_sidebar()
                self.assertIsNone(window.libraries.get_row_at_index(1))
                window.footer.emit("row-activated", window.footer.get_row_at_index(1))
                self.assertEqual(window.root.get_title(), "About")
                while GLib.MainContext.default().pending():
                    GLib.MainContext.default().iteration(False)
                window.destroy()


if __name__ == "__main__":
    unittest.main()
