"""Ubuntu/Linux desktop launcher & icon installer for RxnForge."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
ICON_SVG_SRC = ASSETS_DIR / "rxnforge.svg"
ICON_PNG_SRC = ASSETS_DIR / "rxnforge_256.png"


def _make_executable(path: Path) -> None:
    mode = path.stat().st_mode
    path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _run_best_effort(cmd: list[str]) -> bool:
    if not shutil.which(cmd[0]):
        return False
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


def install_desktop_launcher(
    *,
    home_dir: Path | None = None,
    python_executable: str | None = None,
    refresh_caches: bool = True,
) -> dict[str, str]:
    """Install `~/.local/bin/rxnforge-app`, icons, and `.desktop` entries."""
    home = (home_dir or Path.home()).expanduser().resolve()
    py_exe = str(Path(python_executable or sys.executable).resolve())
    py_bin_dir = str(Path(py_exe).parent)

    local_bin = home / ".local" / "bin"
    apps_dir = home / ".local" / "share" / "applications"
    icon_svg_dir = home / ".local" / "share" / "icons" / "hicolor" / "scalable" / "apps"
    icon_png_dir = home / ".local" / "share" / "icons" / "hicolor" / "256x256" / "apps"

    for d in (local_bin, apps_dir, icon_svg_dir, icon_png_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Executable wrapper script (no conda/micromamba activate needed)
    #    Optionally sources ~/.config/rxnforge/env for custom tool paths
    #    (e.g., OPENEYE_DIR, OE_LICENSE, PLANTS_BIN, UNIDOCK_BIN).
    wrapper_path = local_bin / "rxnforge-app"
    wrapper_content = "\n".join(
        [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f'export PATH="{py_bin_dir}:{local_bin}:$HOME/bin:$PATH"',
            'if [ -f "$HOME/.config/rxnforge/env" ]; then',
            "  # shellcheck disable=SC1091",
            '  . "$HOME/.config/rxnforge/env"',
            "fi",
            f'exec "{py_exe}" -m rxnforge.gui "$@"',
            "",
        ]
    )
    wrapper_path.write_text(wrapper_content, encoding="utf-8")
    _make_executable(wrapper_path)

    # 2. Install SVG and 256x256 PNG icons
    installed_svg = icon_svg_dir / "rxnforge.svg"
    installed_png = icon_png_dir / "rxnforge.png"
    if ICON_SVG_SRC.is_file():
        shutil.copy2(ICON_SVG_SRC, installed_svg)
    if ICON_PNG_SRC.is_file():
        shutil.copy2(ICON_PNG_SRC, installed_png)

    icon_entry = str(installed_png if installed_png.is_file() else installed_svg)

    # 3. Write Freedesktop .desktop file
    desktop_content = "\n".join(
        [
            "[Desktop Entry]",
            "Version=1.0",
            "Type=Application",
            "Name=RxnForge",
            "GenericName=De Novo Drug Design Workbench",
            "Comment=Synthesis-Aware De Novo Drug Design Workbench",
            f"Exec={wrapper_path}",
            f"Icon={icon_entry}",
            "Terminal=false",
            "Categories=Science;Chemistry;Education;",
            "Keywords=drug design;docking;GFlowNet;RxnFlow;Uni-Dock;chemistry;",
            "StartupWMClass=RxnForge",
            "StartupNotify=true",
            "",
        ]
    )
    app_desktop = apps_dir / "rxnforge.desktop"
    app_desktop.write_text(desktop_content, encoding="utf-8")
    _make_executable(app_desktop)

    # 4. Create ~/Desktop/RxnForge.desktop shortcut if Desktop exists
    desktop_dir = home / "Desktop"
    desktop_shortcut_str = ""
    if desktop_dir.is_dir():
        shortcut = desktop_dir / "RxnForge.desktop"
        shortcut.write_text(desktop_content, encoding="utf-8")
        _make_executable(shortcut)
        desktop_shortcut_str = str(shortcut)
        if refresh_caches and os.environ.get("DISPLAY"):
            _run_best_effort(["gio", "set", str(shortcut), "metadata::trusted", "true"])
        elif refresh_caches:
            _run_best_effort(["gio", "set", str(shortcut), "metadata::trusted", "true"])

    # 5. Refresh desktop and icon caches (best-effort)
    if refresh_caches:
        _run_best_effort(["update-desktop-database", str(apps_dir)])
        _run_best_effort(
            [
                "gtk-update-icon-cache",
                "-f",
                "-t",
                str(home / ".local" / "share" / "icons" / "hicolor"),
            ]
        )

    return {
        "wrapper": str(wrapper_path),
        "app_desktop": str(app_desktop),
        "desktop_shortcut": desktop_shortcut_str,
        "icon_svg": str(installed_svg) if installed_svg.is_file() else "",
        "icon_png": str(installed_png) if installed_png.is_file() else "",
    }


def uninstall_desktop_launcher(*, home_dir: Path | None = None) -> list[str]:
    """Remove installed RxnForge desktop launcher, shortcut, and icons."""
    home = (home_dir or Path.home()).expanduser().resolve()
    targets = [
        home / ".local" / "bin" / "rxnforge-app",
        home / ".local" / "share" / "applications" / "rxnforge.desktop",
        home / "Desktop" / "RxnForge.desktop",
        home
        / ".local"
        / "share"
        / "icons"
        / "hicolor"
        / "scalable"
        / "apps"
        / "rxnforge.svg",
        home
        / ".local"
        / "share"
        / "icons"
        / "hicolor"
        / "256x256"
        / "apps"
        / "rxnforge.png",
    ]
    removed: list[str] = []
    for path in targets:
        if path.exists() or path.is_symlink():
            path.unlink()
            removed.append(str(path))

    apps_dir = home / ".local" / "share" / "applications"
    if apps_dir.is_dir():
        _run_best_effort(["update-desktop-database", str(apps_dir)])
    return removed
