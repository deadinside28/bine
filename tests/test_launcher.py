# SPDX-License-Identifier: LGPL-3.0-or-later
"""Integration fixtures for the launcher without launching any game process."""

from dataclasses import replace
import importlib.util
import json
import os
import re
from pathlib import Path
import struct
import sys
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from launcher import pc_games, storage, upscalers
from launcher.game import Game
from launcher.i18n import localized, tr
from launcher.module_provider import LaunchOptions
from launcher.modules import ModuleGameSettings, ModuleRegistry, PROVIDERS, discover_modules, module_from_path
from launcher.pc_games import (PcLibrary, PcSettings, discover_steam_games, load_settings,
                               profile_path, save_settings)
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
        self.root = Path(directory.name).resolve()  # macOS: /var is a link to /private/var
        # Never let a test see or touch the real portable root.
        home = patch.dict(os.environ, {"BINE_HOME": str(self.root / "portable")})
        home.start()
        self.addCleanup(home.stop)
        # Hermetic: a locally built out/layers or an exported bundle must not change the registry.
        isolated = patch.object(upscalers, "ROOT", self.root / "no-repo")
        isolated.start()
        self.addCleanup(isolated.stop)
        bundled = patch.dict(os.environ, {"BINE_BUNDLED_LAYERS_DIR": ""})
        bundled.start()
        self.addCleanup(bundled.stop)
        storage.reset()
        self.addCleanup(storage.reset)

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
        import launcher.pc_games as pc_games
        self.assertFalse(hasattr(pc_games, "steam_launch_options"))
        local_profile = profile_path(game, profile.parent)
        save_settings(game, local_profile, PcSettings())
        self.assertEqual(local_profile.name, "exe_Game.exe.conf")
        self.assertIn("exe=Game.exe\n", local_profile.read_text())
        self.assertIn("overlay_key=Insert\n", local_profile.read_text())

    def test_discovery_and_generic_catalog(self):
        manifest = self.write("portable/modules/example/bine_module.json", json.dumps({
            "id": "example", "name": "Example frontend", "games_dir": "library",
            "launcher_cmd": ["tool", "{game_path}", "{game_id}"],
        }))
        self.write("portable/modules/example/library/games.json", json.dumps([
            {"id": "demo", "title": "Demo", "path": "local game", "cover": "cover.jpg"},
        ]))
        with patch.dict(os.environ, {"XDG_DATA_DIRS": str(self.root / "system")}):
            self.write("portable/modules/bine-ps4/launcher/bb-launcher.sh", "#!/bin/sh\n")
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
        env = {"BINE_HOME": str(self.root / "portable"), "LC_ALL": "en_US.UTF-8"}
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
                self.assertEqual(window.footer.get_row_at_index(0).key, ("upscalers", ""))
                window.footer.emit("row-activated", window.footer.get_row_at_index(0))
                self.assertEqual(window.root.get_title(), "Upscalers")
                self.assertFalse((self.root / "portable/upscalers").exists())  # not created silently
                page = window.upscalers_page
                self.assertTrue(page.card.create.get_sensitive())
                page.card.make()
                self.assertTrue((self.root / "portable/upscalers").is_dir())
                self.assertFalse(page.card.create.get_sensitive())
                self.assertEqual(page.card.create.get_label(), "Created ✓")
                window.footer.emit("row-activated", window.footer.get_row_at_index(1))
                self.assertEqual(window.root.get_title(), "Modules")
                self.assertEqual(window.footer.get_row_at_index(2).key, ("about", ""))
                self.assertIsNone(window.footer.get_row_at_index(3))
                self.assertFalse((self.root / "portable/modules").exists())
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
                window.footer.emit("row-activated", window.footer.get_row_at_index(2))
                self.assertEqual(window.root.get_title(), "About")
                page = window.root_content
                self.assertEqual(len(page.expanders), 1)
                self.assertFalse(any(row.get_expanded() for row in page.expanders))
                while GLib.MainContext.default().pending():
                    GLib.MainContext.default().iteration(False)
                window.destroy()


class PolishTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        patcher = patch.dict(os.environ, {"BINE_HOME": str(self.root / "portable")})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)
        # Hermetic: a locally built out/layers must not change the upscaler registry.
        for target in (patch.object(upscalers, "ROOT", self.root / "no-repo"),
                       patch.dict(os.environ, {"BINE_BUNDLED_LAYERS_DIR": ""})):
            target.start()
            self.addCleanup(target.stop)
        self.addCleanup(storage.reset)
        storage.reset()

    def test_version_is_0_1_0(self):
        self.assertEqual((storage.ROOT / "VERSION").read_text().strip(), "0.1.0")
        self.assertIn("0.1.0", (storage.ROOT / "CMakeLists.txt").read_text().split("LANGUAGES")[0])

    def test_poster_covers_prefer_vertical_art(self):
        cache = self.root / "librarycache"
        for name in ("header", "library_capsule"):
            (cache / "7").mkdir(parents=True, exist_ok=True)
            (cache / "7" / f"{name}.jpg").write_bytes(b"x")
        self.assertEqual(pc_games.steam_cover([cache], "7").name, "library_capsule.jpg")
        (cache / "7_library_600x900.jpg").write_bytes(b"x")
        self.assertEqual(pc_games.steam_cover([cache], "7").name, "7_library_600x900.jpg")
        (cache / "8").mkdir()
        (cache / "8" / "header.jpg").write_bytes(b"x")
        self.assertEqual(pc_games.steam_cover([cache], "8").name, "header.jpg")
        self.assertIsNone(pc_games.steam_cover([cache], "9"))

    def test_grid_uses_2x3_posters(self):
        source = (storage.ROOT / "launcher/views/games_grid.py").read_text()
        match = re.search(r"POSTER_WIDTH, POSTER_HEIGHT = (\d+), (\d+)", source)
        self.assertEqual(int(match[1]) * 3, int(match[2]) * 2)
        self.assertLessEqual(int(match[1]), 160)

    def test_no_steam_launch_options_in_settings_page(self):
        source = (storage.ROOT / "launcher/views/game_settings_page.py").read_text()
        class_source = source.split("class ModuleSettingsPage")[0]
        for text in ("Steam launch", "%command%", "steam_launch_options", "_copy"):
            self.assertNotIn(text, class_source)

    def test_upscaler_registry_and_load(self):
        storage.ensure_layout()
        self.assertTrue(storage.upscalers_dir().is_dir())
        items = {item.id: item for item in upscalers.registry()}
        self.assertEqual(items["fsr31"].status, "Built in")
        self.assertFalse(items["xess"].connected)
        self.assertEqual([item.id for item in upscalers.available()], ["fsr31"])
        plugin = self.root / "libvendor.so"
        plugin.write_bytes(b"\x7fELF")
        self.assertEqual(upscalers.load(plugin), "libvendor")
        folder = self.root / "xess_pkg"
        folder.mkdir()
        (folder / "libxess.so").write_bytes(b"\x7fELF")
        self.assertEqual(upscalers.load(folder, "xess"), "xess")
        archive = self.root / "fsr411.zip"
        with zipfile.ZipFile(archive, "w") as bundle:
            bundle.writestr("pack/shaders/a.spv", b"spv")
        self.assertEqual(upscalers.load(archive, "fsr411"), "fsr411")
        self.assertTrue((storage.upscalers_dir() / "fsr411/shaders/a.spv").is_file())
        ids = [item.id for item in upscalers.available()]
        self.assertEqual(ids, ["fsr31", "fsr411", "xess", "libvendor"])
        self.assertEqual(upscalers.backend_id(str(upscalers.library_path("xess"))), "xess")
        evil = self.root / "evil.zip"
        with zipfile.ZipFile(evil, "w") as bundle:
            bundle.writestr("../../escape.so", b"x")
        with self.assertRaises(ValueError):
            upscalers.load(evil)
        self.assertFalse((self.root / "escape.so").exists())
        with self.assertRaises(ValueError):
            upscalers.load(self.root / "libvendor.so", "../bad")
        upscalers.remove("libvendor")
        self.assertNotIn("libvendor", [item.id for item in upscalers.available()])

    def test_profile_roundtrip_with_loaded_upscaler(self):
        folder = self.root / "xess_pkg"
        folder.mkdir()
        (folder / "libxess.so").write_bytes(b"\x7fELF")
        upscalers.load(folder, "xess")
        game = Game("steam:5", "G", self.root, steam_id="5")
        path = self.root / "p.conf"
        pc_games.save_settings(game, path, PcSettings(True, "xess", .59, True, True, 0))
        self.assertEqual(pc_games.load_settings(path).backend, "xess")
        self.assertIn("libxess.so", path.read_text())

    def test_about_page_is_core_only(self):
        from launcher.views import about_page
        self.assertEqual(about_page.AUTHOR, "deadinside28")
        names = [name for name, _detail in about_page.LIBRARIES]
        for expected in ("Khronos / Vulkan", "AMD FidelityFX (MIT)", "Vulkan Memory Allocator", "fmt",
                         "xxHash", "miniz", "tsl::robin_map", "GTK4 / libadwaita", "Mesa", "Valve", "NVIDIA"):
            self.assertIn(expected, names)
        source = (storage.ROOT / "launcher/views/about_page.py").read_text()
        for text in ("bloodborne-native", "pera-bloodborne", "bbhost", "RPCS3", "yuzu", "Skyline",
                     "shadPS4", "Upstream projects", "core authors"):
            self.assertNotIn(text, source + " ".join(names))
        self.assertTrue(about_page.assistants())
        with patch.object(about_page, "ROOT", self.root):
            self.assertEqual(about_page.assistants(), [])

    def test_steam_tools_filtered(self):
        for tool in ("Proton 11.0", "Proton Experimental", "Proton Hotfix",
                     "Steam Linux Runtime 3.0 (sniper)", "Steamworks Common Redistributables"):
            self.assertTrue(pc_games.is_steam_tool(tool), tool)
        for game in ("Deadlock", "Need for Speed Heat", "Metaphor: ReFantazio", "ProtonMail"):
            self.assertFalse(pc_games.is_steam_tool(game), game)

    def test_module_authors_from_manifest(self):
        folder = self.root / "m"
        folder.mkdir()
        (folder / "bine_module.json").write_text(json.dumps(
            {"id": "bine-ps4", "name": "PS4", "authors": ["A", "B"]}))
        self.assertEqual(module_from_path(folder / "bine_module.json").authors, ("A", "B"))
        (folder / "bine_module.json").write_text(json.dumps({"id": "x", "credits": "C"}))
        self.assertEqual(module_from_path(folder / "bine_module.json").authors, ("C",))

    def test_save_keeps_existing_profile_and_creates_no_duplicate(self):
        config = self.root / "xdg"
        with patch.dict(os.environ, {"XDG_CONFIG_HOME": str(config)}):
            layer_dir = config / "bine/games"
            layer_dir.mkdir(parents=True)
            original = layer_dir / "Metaphor_ReFantazio.conf"
            original.write_text(
                "# Metaphor\nsteam_id=2679460\nplugin=/x/libbine_upscaler.so\nui_bypass=1\n"
                "ui_fragment_shaders=a,b\njitter_mode=projection\ndrs_native_fs=c\n"
                "drs_display_noise=1\nintercept_roles=ui\nunknown_key=keep\n", encoding="utf-8")
            game = Game("steam:2679460", "Metaphor: ReFantazio", self.root, steam_id="2679460")
            path = pc_games.profile_path(game)
            self.assertEqual(path, original)
            pc_games.save_settings(game, path, PcSettings(True, "fsr31", .59, True, True, .2))
            pc_games.drop_duplicate_links(game, path)
            self.assertIsNone(pc_games.link_layer_profile(path))
            text = original.read_text()
            for line in ("# Metaphor", "steam_id=2679460", "plugin=/x/libbine_upscaler.so",
                         "ui_bypass=1", "ui_fragment_shaders=a,b", "jitter_mode=projection",
                         "drs_native_fs=c", "drs_display_noise=1", "intercept_roles=ui",
                         "unknown_key=keep", "render_scale=0.59", "scale_mode=drs_viewport"):
                self.assertIn(line + "\n", text)
            self.assertEqual(text.count("steam_id="), 1)
            self.assertEqual(sorted(p.name for p in layer_dir.iterdir()),
                             ["Metaphor_ReFantazio.conf"])
            self.assertFalse((storage.games_profiles_dir() / "steam_2679460.conf").exists())
            # A stale generated symlink from older launchers is removed, the real profile stays.
            bare = self.root / "bare/steam_2679460.conf"
            bare.parent.mkdir()
            bare.write_text("steam_id=2679460\n")
            (layer_dir / "steam_2679460.conf").symlink_to(bare)
            self.assertEqual(pc_games.profile_path(game), original)
            pc_games.drop_duplicate_links(game, original)
            self.assertFalse((layer_dir / "steam_2679460.conf").is_symlink())

    def test_backend_never_windows_dll_path(self):
        game = Game("steam:9", "G", self.root, steam_id="9")
        dll = self.root / "amd_fidelityfx_upscaler_dx12.dll"
        dll.write_bytes(b"MZ")
        self.assertEqual(upscalers.load(dll, "fsr411"), "fsr411")
        self.assertIn("fsr411", [item.id for item in upscalers.available()])
        path = self.root / "p.conf"
        settings = PcSettings(True, "fsr411", .59, True, True, 0)
        pc_games.save_settings(game, path, settings)
        values = pc_games._values(path)
        self.assertEqual(values["upscaler_backend"], "fsr4")
        self.assertNotEqual(values["overlay_upscaler"], "external")
        self.assertNotIn(".dll", path.read_text())
        self.assertEqual(pc_games.load_settings(path).backend, "fsr411")
        for slot, name in (("xess", "xess"), ("dlss", "dlss")):
            lone = self.root / f"{slot}.dll"
            lone.write_bytes(b"MZ")
            upscalers.load(lone, slot)
            other = self.root / f"{slot}.conf"
            pc_games.save_settings(game, other, PcSettings(True, slot, .59, True, True, 0))
            self.assertEqual(pc_games._values(other)["upscaler_backend"], name)
        plugin = self.root / "custom_plugin.so"
        plugin.write_bytes(b"\x7fELF")
        upscalers.load(plugin)
        native = self.root / "native.conf"
        pc_games.save_settings(game, native, PcSettings(True, "custom_plugin", .59, True, True, 0))
        values = pc_games._values(native)
        self.assertEqual(Path(values["upscaler_backend"]).name, "custom_plugin.so")
        self.assertEqual(values["overlay_upscaler"], "external")

    def test_dll_slots_and_load(self):
        for name, slot in (("nvngx_dlss.dll", "dlss"), ("NVNGX_DLSS_3.7.dll", "dlss"),
                           ("libxess.dll", "xess"), ("xess_fg.dll", "xess"),
                           ("amd_fidelityfx_dx12.dll", "fsr4"), ("ffx_fsr4_x.dll", "fsr4"),
                           ("other.dll", None)):
            self.assertEqual(upscalers.detect_slot(name), slot, name)
        dll = self.root / "nvngx_dlss.dll"
        dll.write_bytes(b"MZ")
        self.assertEqual(upscalers.load(dll), "dlss")
        self.assertTrue((storage.upscalers_dir() / "dlss/nvngx_dlss.dll").is_file())
        self.assertIn("dlss", [item.id for item in upscalers.available()])
        items = {item.id: item for item in upscalers.registry()}
        self.assertEqual(items["dlss"].status, "Installed")
        self.assertEqual(items["xess"].status, "Not added")
        self.assertEqual(items["dlss"].hint, "Requires nvngx_dlss.dll")
        self.assertEqual(upscalers.backend_id(str(upscalers.library_path("dlss"))), "dlss")
        slot = self.root / "weird.dll"
        slot.write_bytes(b"MZ")
        self.assertEqual(upscalers.load(slot, "xess"), "xess")  # explicit slot choice
        self.assertEqual(upscalers.load(slot), "weird")

    def test_presets_and_automatic_drs(self):
        self.assertEqual(list(pc_games.PRESETS)[0], "native")
        game = Game("steam:6", "G", self.root, steam_id="6")
        expected = {"native": "native_split", "quality": "drs_viewport", "balanced": "drs_viewport",
                    "performance": "drs_viewport", "ultra": "drs_viewport"}
        for key, scale in pc_games.PRESETS.items():
            path = self.root / f"{key}.conf"
            # The caller's drs flag is ignored: the saved value follows backend + preset.
            saved = pc_games.save_settings(game, path, PcSettings(True, "fsr31", scale, key == "native", True, 0))
            self.assertIn(f"scale_mode={expected[key]}", path.read_text(), key)
            self.assertEqual(saved.drs, key != "native")
            self.assertEqual(pc_games.load_settings(path).drs, key != "native")
        path = self.root / "off.conf"
        pc_games.save_settings(game, path, PcSettings(True, "off", .5, True, True, 0))
        self.assertIn("scale_mode=native_split", path.read_text())
        # Switching an existing profile from Quality to Native turns DRS off.
        path = self.root / "switch.conf"
        pc_games.save_settings(game, path, PcSettings(True, "fsr31", .67, False, True, 0))
        pc_games.save_settings(game, path, PcSettings(True, "fsr31", 1.0, True, True, 0))
        self.assertFalse(pc_games.load_settings(path).drs)
        self.assertEqual(pc_games.load_settings(path).scale, 1.0)

    def test_settings_page_hides_drs_and_lists_native_first(self):
        source = (storage.ROOT / "launcher/views/game_settings_page.py").read_text()
        class_source = source.split("class ModuleSettingsPage")[0]
        self.assertNotIn("DRS (render", class_source)
        self.assertNotIn("self.drs", class_source)
        self.assertLess(class_source.index("Native (Native AA)"), class_source.index('"Quality"'))


class PortableLayoutTest(unittest.TestCase):
    """Portable root resolution and storage; HOME and XDG are redirected to a sandbox."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.home = self.root / "home"
        self.home.mkdir()
        env = {key: value for key, value in os.environ.items()
               if key not in ("BINE_HOME", "APPIMAGE", "BINE_MODS_CONFIG_DIR")}
        env.update(HOME=str(self.home), XDG_CONFIG_HOME=str(self.home / ".config"),
                   XDG_DATA_HOME=str(self.home / ".local/share"), XDG_DATA_DIRS=str(self.root / "sys"))
        patcher = patch.dict(os.environ, env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        storage.set_home(None)
        self.addCleanup(storage.set_home, None)

    def assertNoHiddenData(self):
        self.assertFalse((self.home / ".local/share/bine").exists())
        self.assertFalse((self.home / ".config/bine").exists())

    def module_dir(self, name="mod", module_id="bine-ps4", **extra):
        folder = self.root / name
        folder.mkdir(parents=True, exist_ok=True)
        manifest = {"id": module_id, "name": "PS4", "tab_title": {"en": "PS4 Games", "ru": "Игры PS4"},
                    "launcher_cmd": ["./run.sh", "{game_path}"], **extra}
        (folder / "bine_module.json").write_text(json.dumps(manifest))
        (folder / "run.sh").write_text("#!/bin/sh\n")
        (folder / "lib").mkdir(exist_ok=True)
        (folder / "lib/libmod.so").write_bytes(b"elf")
        return folder

    def test_default_root_is_visible_home_bine(self):
        self.assertEqual(storage.portable_root(), self.home / "bine")
        self.assertEqual(storage.modules_dir(), self.home / "bine/modules")
        self.assertEqual(storage.upscalers_dir(), self.home / "bine/upscalers")
        self.assertEqual(storage.config_dir(), self.home / "bine/config")
        self.assertIsNone(storage.fallback_notice())
        self.assertFalse(storage.portable_root().name.startswith("."))
        self.assertFalse(storage.portable_root().is_relative_to(storage.ROOT))
        self.assertFalse((self.home / "bine").exists())  # reading never creates it
        self.assertEqual(storage.display_path(storage.upscalers_dir()), "~/bine/upscalers")

    def test_create_folder_on_request_only(self):
        target = storage.upscalers_dir()
        self.assertFalse(storage.folder_exists(target))
        self.assertTrue(storage.create_folder(target))
        self.assertTrue(storage.folder_exists(target))
        self.assertFalse(storage.create_folder(target))
        self.assertNoHiddenData()

    def test_priority_cli_env_appimage(self):
        appimage = self.root / "apps/bine-x86_64.AppImage"
        appimage.parent.mkdir()
        os.environ["APPIMAGE"] = str(appimage)
        storage.reset()
        self.assertEqual(storage.portable_root(), appimage.parent / "bine-data")
        self.assertEqual(storage.modules_dir(), appimage.parent / "bine-data/modules")
        os.environ["BINE_HOME"] = str(self.root / "env")
        storage.reset()
        self.assertEqual(storage.portable_root(), self.root / "env")
        os.environ["BINE_HOME"] = "  "
        storage.reset()
        self.assertEqual(storage.portable_root(), appimage.parent / "bine-data")
        os.environ["BINE_HOME"] = str(self.root / "env")
        storage.set_home(self.root / "cli")
        self.assertEqual(storage.portable_root(), self.root / "cli")
        self.assertEqual(storage.config_dir(), self.root / "cli/config")

    def test_cli_flag_parsing(self):
        from launcher.storage import split_home
        self.assertEqual(split_home(["x", "--home", "/a", "--foo"]), (["x", "--foo"], "/a"))
        self.assertEqual(split_home(["x", "--home=/b"]), (["x"], "/b"))
        self.assertEqual(split_home(["x"]), (["x"], None))

    def test_read_only_appimage_dir_falls_back_visibly(self):
        appimage = self.root / "ro/bine.AppImage"
        appimage.parent.mkdir()
        os.environ["APPIMAGE"] = str(appimage)
        with patch("launcher.storage.os.access", return_value=False):
            storage.reset()
            root = storage.portable_root()
            notice = storage.fallback_notice()
        self.assertEqual(root, self.home / "bine")
        self.assertEqual(notice, (str(appimage.parent), str(root)))
        self.assertFalse(root.name.startswith("."))

    def test_layout_is_created_and_nothing_hidden_is_written(self):
        os.environ["BINE_HOME"] = str(self.root / "portable")
        storage.reset()
        storage.ensure_layout()
        self.assertTrue((self.root / "portable/modules").is_dir())
        self.assertTrue((self.root / "portable/config").is_dir())
        registry = ModuleRegistry()
        self.assertEqual(registry.path, self.root / "portable/config/modules.json")
        registry.install(self.module_dir())
        PcLibrary().add(self.root / "game.bin", "Game")
        ModuleGameSettings().save(registry.modules["bine-ps4"], Game("g", "G", self.root),
                                  LaunchOptions(arguments="--x"))
        self.assertTrue((self.root / "portable/config/pc_games.json").is_file())
        self.assertTrue((self.root / "portable/config/module_games.json").is_file())
        self.assertEqual(profile_path(Game("steam:1", "S", self.root, steam_id="1")).parent,
                         self.root / "portable/config/games")
        self.assertNoHiddenData()

    def test_install_directory_and_remove(self):
        os.environ["BINE_HOME"] = str(self.root / "portable")
        storage.reset()
        registry = ModuleRegistry()
        module = registry.install(self.module_dir())
        target = self.root / "portable/modules/bine-ps4"
        self.assertEqual(module.launcher_cmd[0], str(target / "run.sh"))
        self.assertTrue((target / "lib/libmod.so").is_file())
        self.assertEqual([m.id for m in registry.active], ["bine-ps4"])
        # The registry stores relative paths, so the whole folder can be moved.
        stored = json.loads((self.root / "portable/config/modules.json").read_text())
        self.assertEqual(stored[0]["launcher_cmd"][0], "../modules/bine-ps4/run.sh")
        moved = self.root / "moved"
        (self.root / "portable").rename(moved)
        os.environ["BINE_HOME"] = str(moved)
        storage.reset()
        self.assertEqual(ModuleRegistry().modules["bine-ps4"].launcher_cmd[0],
                         str(moved / "modules/bine-ps4/run.sh"))
        registry = ModuleRegistry()
        registry.remove("bine-ps4")
        self.assertFalse((moved / "modules/bine-ps4").exists())
        self.assertEqual(ModuleRegistry().modules, {})
        self.assertNoHiddenData()

    def test_install_archives(self):
        os.environ["BINE_HOME"] = str(self.root / "portable")
        storage.reset()
        source = self.module_dir("src")
        zipped = self.root / "mod.zip"
        with zipfile.ZipFile(zipped, "w") as bundle:
            for path in source.rglob("*"):
                bundle.write(path, Path("wrapped") / path.relative_to(source))
        tarball = self.root / "mod.tar.gz"
        with tarfile.open(tarball, "w:gz") as bundle:
            bundle.add(source, arcname=".")
        archives = [zipped, tarball]
        if shutil.which("zstd") and shutil.which("tar"):
            zst = self.root / "mod.tar.zst"
            subprocess.run(["tar", "--zstd", "-cf", str(zst), "-C", str(source), "."], check=True)
            archives.append(zst)
        for archive in archives:
            with self.subTest(archive=archive.name):
                registry = ModuleRegistry()
                self.assertEqual(registry.install(archive).id, "bine-ps4")
                self.assertTrue((self.root / "portable/modules/bine-ps4/lib/libmod.so").is_file())
                registry.remove("bine-ps4")
        self.assertEqual(os.listdir(self.root / "portable/modules"), [])
        self.assertNoHiddenData()

    def test_install_rejects_bad_modules(self):
        os.environ["BINE_HOME"] = str(self.root / "portable")
        storage.reset()
        registry = ModuleRegistry()
        with self.assertRaisesRegex(ValueError, "ABI"):
            registry.install(self.module_dir("future", abi_version=99))
        (self.root / "empty").mkdir()
        with self.assertRaisesRegex(ValueError, "bine_module.json"):
            registry.install(self.root / "empty")
        evil = self.root / "evil.zip"
        with zipfile.ZipFile(evil, "w") as bundle:
            bundle.writestr("../escape.txt", "x")
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            registry.install(evil)
        self.assertFalse((self.root / "portable/escape.txt").exists())
        self.assertEqual(registry.modules, {})
        ok = self.module_dir("current", abi_version=1, module_id="abi-ok")
        self.assertEqual(registry.install(ok).id, "abi-ok")

    def test_discovery_reads_portable_modules(self):
        os.environ["BINE_HOME"] = str(self.root / "portable")
        storage.reset()
        shutil.copytree(self.module_dir(module_id="found-me"), self.root / "portable/modules/found-me")
        self.assertIn("found-me", {module.id for module in discover_modules()})


if __name__ == "__main__":
    unittest.main()
