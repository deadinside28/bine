# SPDX-License-Identifier: LGPL-3.0-or-later
"""First-run layer install, built-in game profile templates and built-in FSR backend mapping."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from launcher import layer_install, pc_games, storage, upscalers
from launcher.game import Game
from launcher.pc_games import PcSettings

BUNDLE = ("libbine_shader_mods.so", "libbine_shader_mods.x86.so", "libbine_upscaler.so",
          "libbine_upscaler_fsr3.so", "libbine_upscaler_fsr4.so", "libbine_rt_denoiser.so",
          "bine-shader-catalog")


class CleanHomeTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.home = Path(directory.name) / "home"
        self.home.mkdir()
        self.bundle = Path(directory.name) / "bundle"
        self.bundle.mkdir()
        for name in BUNDLE:
            (self.bundle / name).write_bytes(b"\x7fELF" + name.encode())
        env = {"HOME": str(self.home), "BINE_BUNDLED_LAYERS_DIR": str(self.bundle)}
        patcher = patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)
        for key in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "BINE_HOME", "BINE_MODS_CONFIG_DIR", "APPIMAGE"):
            os.environ.pop(key, None)
        storage.reset()
        self.addCleanup(storage.reset)
        self.layers = self.home / "bine/layers"
        self.manifests = self.home / ".local/share/vulkan/implicit_layer.d"

    def test_ensure_layer_installed_on_empty_home(self):
        result = layer_install.ensure_layer_installed()
        self.assertTrue(result.ok)
        self.assertEqual(sorted(result.copied), sorted(BUNDLE))
        for name in BUNDLE:
            self.assertEqual((self.layers / name).read_bytes(), (self.bundle / name).read_bytes())
        for name, library in (("VkLayer_bine_implicit.json", "libbine_shader_mods.so"),
                              ("VkLayer_bine_implicit.x86.json", "libbine_shader_mods.x86.so")):
            text = (self.manifests / name).read_text()
            data = json.loads(text)
            layer = data["layer"]
            self.assertEqual(layer["library_path"], str(self.layers / library))
            self.assertEqual(layer["name"], "VK_LAYER_BINE_implicit")
            self.assertEqual(layer["type"], "GLOBAL")
            self.assertEqual(layer["disable_environment"], {"DISABLE_BINE_MODS": "1"})
            self.assertEqual(data["file_format_version"], "1.2.1")
            self.assertNotIn("@", text)
            self.assertNotIn("deadinside", text)
        self.assertEqual(json.loads((self.manifests / "VkLayer_bine_implicit.json").read_text())
                         ["layer"]["library_arch"], "64")
        self.assertEqual(json.loads((self.manifests / "VkLayer_bine_implicit.x86.json").read_text())
                         ["layer"]["library_arch"], "32")

    def test_second_run_copies_nothing_and_updates_changed_files(self):
        layer_install.ensure_layer_installed()
        again = layer_install.ensure_layer_installed()
        self.assertEqual((again.copied, again.manifests), ([], []))
        (self.bundle / "libbine_upscaler.so").write_bytes(b"\x7fELF-new-and-longer")
        self.assertEqual(layer_install.ensure_layer_installed().copied, ["libbine_upscaler.so"])

    def test_no_x86_manifest_without_32bit_library(self):
        (self.bundle / "libbine_shader_mods.x86.so").unlink()
        layer_install.ensure_layer_installed()
        self.assertTrue((self.manifests / "VkLayer_bine_implicit.json").is_file())
        self.assertFalse((self.manifests / "VkLayer_bine_implicit.x86.json").exists())

    def test_manifest_matches_build_script_template(self):
        template = (ROOT / "layers/shader_mods/VkLayer_bine_implicit.json.in").read_text()
        self.assertEqual(layer_install.manifest_text("/L/libx.so", "64"),
                         template.replace("@LIBRARY@", "/L/libx.so").replace("@ARCH@", "64"))

    def test_metaphor_template_seeding_on_clean_home(self):
        game = Game("steam:2679460", "Metaphor: ReFantazio", self.home / "METAPHOR.exe", steam_id="2679460")
        layer_install.ensure_layer_installed()
        path = pc_games.profile_path(game)
        self.assertEqual(path, self.home / "bine/config/games/Metaphor_ReFantazio.conf")
        self.assertFalse(path.exists())
        pc_games.save_settings(game, path, PcSettings(True, "fsr31", .67, True, True, .25))
        pc_games.drop_duplicate_links(game, path)
        link = pc_games.link_layer_profile(path)
        values = pc_games._values(path)
        self.assertEqual(values["ui_fragment_shaders"], "26cfff10e9ff4ce3 decf14fe9f2a43b2 07ceb6d865a9a9a5")
        self.assertEqual(values["drs_native_fs"], "840cf1028b3ce639 6acddf415e3298fb")
        self.assertEqual(values["jitter_mode"], "projection")
        self.assertEqual(values["name"], "Metaphor: ReFantazio")
        self.assertEqual(values["plugin"], str(self.home / "bine/layers/libbine_upscaler.so"))
        self.assertEqual((values["enabled"], values["render_scale"], values["sharpness"], values["overlay"]),
                         ("1", "0.67", "0.25", "1"))
        self.assertEqual(values["upscaler_backend"], "fsr3")
        self.assertEqual(path.read_text().count("steam_id="), 1)
        games = self.home / ".config/bine/games"
        self.assertEqual(link, games / "Metaphor_ReFantazio.conf")
        self.assertTrue(link.is_symlink() and link.resolve() == path.resolve())
        self.assertEqual(sorted(p.name for p in games.iterdir()), ["Metaphor_ReFantazio.conf"])
        self.assertFalse((self.home / "bine/config/games/steam_2679460.conf").exists())

    def test_exe_match_and_unknown_game_get_no_template(self):
        by_exe = Game("local:1", "Metaphor", self.home / "METAPHOR.exe")
        self.assertEqual(pc_games.builtin_template(by_exe).name, "Metaphor_ReFantazio.conf")
        other = Game("steam:1", "Other", self.home / "other.exe", steam_id="1")
        self.assertIsNone(pc_games.builtin_template(other))
        self.assertEqual(pc_games.profile_path(other).name, "steam_1.conf")

    def test_existing_user_profile_is_not_reseeded_and_dead_plugin_is_replaced(self):
        folder = self.home / ".config/bine/games"
        folder.mkdir(parents=True)
        mine = folder / "mine.conf"
        mine.write_text("steam_id=2679460\nplugin=/gone/libbine_upscaler.so\ncustom_key=keep\n")
        game = Game("steam:2679460", "Metaphor: ReFantazio", self.home / "METAPHOR.exe", steam_id="2679460")
        layer_install.ensure_layer_installed()
        self.assertEqual(pc_games.profile_path(game), mine)
        pc_games.save_settings(game, mine, PcSettings(True, "fsr31", .59, True, True, 0))
        values = pc_games._values(mine)
        self.assertEqual(values["custom_key"], "keep")
        self.assertNotIn("ui_fragment_shaders", values)
        self.assertEqual(values["plugin"], str(self.layers / "libbine_upscaler.so"))
        # A plugin that exists is kept.
        existing = self.home / "my_plugin.so"
        existing.write_bytes(b"x")
        mine.write_text(f"steam_id=2679460\nplugin={existing}\n")
        pc_games.save_settings(game, mine, PcSettings(True, "fsr31", .59, True, True, 0))
        self.assertEqual(pc_games._values(mine)["plugin"], str(existing))

    def test_fsr4_profile_maps_to_standard_entry_not_custom(self):
        layer_install.ensure_layer_installed()
        game = Game("steam:7", "G", self.home / "g.exe", steam_id="7")
        path = self.home / "g.conf"
        pc_games.save_settings(game, path, PcSettings(True, "fsr4", .59, True, True, 0))
        saved = pc_games.load_settings(path)
        self.assertEqual(saved.backend, "fsr4")
        choices, custom = upscalers.profile_choices(saved.backend)
        self.assertFalse(custom)
        self.assertIn(("fsr4", "FSR 4.0 (v07)"), choices)
        self.assertIn("fsr31", [key for key, _ in choices])
        self.assertTrue(upscalers.available_ids() >= {"fsr31", "fsr4"})
        # Even before the library is found the profile's own backend is a standard entry.
        for item in (self.layers / "libbine_upscaler_fsr4.so", self.bundle / "libbine_upscaler_fsr4.so"):
            item.unlink()
        choices, custom = upscalers.profile_choices("fsr4")
        self.assertFalse(custom)
        self.assertIn("fsr4", dict(choices))
        self.assertTrue(upscalers.profile_choices("some-vendor-plugin")[1])

    def test_bundled_fsr3_fsr4_libraries_are_found(self):
        self.assertEqual(upscalers.builtin_library("libbine_upscaler_fsr3.so"),
                         self.bundle / "libbine_upscaler_fsr3.so")
        self.assertEqual(upscalers.library_path("fsr4"), self.bundle / "libbine_upscaler_fsr4.so")


if __name__ == "__main__":
    unittest.main()
