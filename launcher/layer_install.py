# SPDX-License-Identifier: LGPL-3.0-or-later
"""First-run installation of the bundled Vulkan layer and its implicit manifests.

The AppImage (or a dev checkout) carries prebuilt layer binaries. They are synced into
<portable_root>/layers and registered with the Vulkan loader through implicit manifests in
$XDG_DATA_HOME/vulkan/implicit_layer.d, so a game started from Steam needs no launch options.
"""

from dataclasses import dataclass, field
import os
from pathlib import Path
import shutil

from .storage import ROOT, atomic_write_bytes, data_dir, layer_tools

LAYER_LIBRARY = "libbine_shader_mods.so"
LAYER_LIBRARY_X86 = "libbine_shader_mods.x86.so"
UPSCALER_LIBRARY = "libbine_upscaler.so"
# Prebuilt binaries copied from the bundle when present (the 32-bit layer and the catalog tool are optional).
BUNDLED_FILES = (LAYER_LIBRARY, LAYER_LIBRARY_X86, UPSCALER_LIBRARY, "libbine_upscaler_fsr3.so",
                 "libbine_upscaler_fsr4.so", "libbine_rt_denoiser.so", "bine-shader-catalog")
MANIFEST_TEMPLATE = ROOT / "layers/shader_mods/VkLayer_bine_implicit.json.in"
MANIFESTS = ((LAYER_LIBRARY, "VkLayer_bine_implicit.json", "64"),
             (LAYER_LIBRARY_X86, "VkLayer_bine_implicit.x86.json", "32"))


@dataclass
class InstallResult:
    layers_dir: Path
    copied: list = field(default_factory=list)
    manifests: list = field(default_factory=list)

    @property
    def ok(self):
        return (self.layers_dir / LAYER_LIBRARY).is_file()


def bundled_layers_dir():
    """Folder with prebuilt layer binaries: BINE_BUNDLED_LAYERS_DIR, else <repo>/out/layers (dev)."""
    override = os.environ.get("BINE_BUNDLED_LAYERS_DIR", "").strip()
    for candidate in ([Path(override).expanduser()] if override else []) + [ROOT / "out/layers"]:
        if (candidate / LAYER_LIBRARY).is_file():
            return candidate
    return None


def layers_dir():
    return data_dir() / "layers"


def installed_upscaler_plugin():
    path = layers_dir() / UPSCALER_LIBRARY
    return path if path.is_file() else None


def _stale(source, target):
    try:
        old, new = target.stat(), source.stat()
    except FileNotFoundError:
        return True
    return old.st_size != new.st_size or new.st_mtime > old.st_mtime + 1e-6


def _sync(source, target):
    """Copy atomically (a running game may have the old .so mapped), keeping mtime/mode."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        shutil.copy2(source, temp)
        os.chmod(temp, 0o755)
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)


def manifest_text(library, arch):
    text = MANIFEST_TEMPLATE.read_text(encoding="utf-8")
    return text.replace("@LIBRARY@", str(library)).replace("@ARCH@", arch)


def ensure_layer_installed(bundled=None, target=None):
    """Sync bundled binaries into <portable_root>/layers and write the implicit manifests.

    Only changed files are touched, so repeated calls are instant. Returns an InstallResult;
    result.ok is False when no layer is bundled or installed (nothing is registered then).
    """
    target = Path(target) if target else layers_dir()
    result = InstallResult(target)
    source = Path(bundled) if bundled else bundled_layers_dir()
    if source is not None and source.resolve() != target.resolve():
        for name in BUNDLED_FILES:
            if (source / name).is_file() and _stale(source / name, target / name):
                _sync(source / name, target / name)
                result.copied.append(name)
    manifest_dir = Path(layer_tools()["layer_install_dir"]())
    for library, name, arch in MANIFESTS:
        if not (target / library).is_file():
            continue
        text = manifest_text(os.path.abspath(target / library), arch).encode("utf-8")
        manifest = manifest_dir / name
        try:
            if manifest.read_bytes() == text:
                continue
        except OSError:
            pass
        atomic_write_bytes(manifest, text, 0o644)
        result.manifests.append(manifest)
    return result
