"""Preflight environment, dependency, and hardware verification."""

from __future__ import annotations

import importlib
import shutil
import subprocess
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from rxnforge.config import HardwareInfo, detect_hardware
from rxnforge.docking import get_docking_engine

warnings.filterwarnings("ignore", category=DeprecationWarning, module="MDAnalysis")

RequirementLevel = Literal["required", "preferred", "optional"]


@dataclass
class CheckResult:
    name: str
    level: RequirementLevel
    installed: bool
    detail: str
    install_hint: str


def _check_python_module(
    module_name: str,
    display_name: str,
    level: RequirementLevel,
    install_hint: str,
    attr_check: str | None = None,
) -> CheckResult:
    try:
        mod = importlib.import_module(module_name)
        if attr_check and not hasattr(mod, attr_check):
            return CheckResult(
                name=display_name,
                level=level,
                installed=False,
                detail=f"missing expected API '{attr_check}'",
                install_hint=install_hint,
            )
        ver = getattr(mod, "__version__", "installed")
        return CheckResult(
            name=display_name,
            level=level,
            installed=True,
            detail=f"v{ver}" if str(ver)[0:1].isdigit() else str(ver),
            install_hint=install_hint,
        )
    except Exception:
        return CheckResult(
            name=display_name,
            level=level,
            installed=False,
            detail="not installed",
            install_hint=install_hint,
        )


_BROKEN_WRAPPER_MARKERS = (
    "is a directory",
    "modulenotfounderror",
    "traceback (most recent call last)",
    "cannot execute",
    "no such file or directory",
)


def _check_cli_binary(
    binary: str,
    display_name: str,
    level: RequirementLevel,
    install_hint: str,
    version_flag: str = "--version",
) -> CheckResult:
    path = shutil.which(binary)
    if not path:
        return CheckResult(
            name=display_name,
            level=level,
            installed=False,
            detail="not found on PATH",
            install_hint=install_hint,
        )
    try:
        proc = subprocess.run(
            [binary, version_flag],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        combined = "\n".join(
            part for part in (proc.stdout or "", proc.stderr or "") if part.strip()
        )
        combined_lower = combined.lower()
        first_line = combined.strip().splitlines()[0][:52] if combined.strip() else ""
        has_error_marker = any(m in combined_lower for m in _BROKEN_WRAPPER_MARKERS)
        if proc.returncode != 0 or has_error_marker:
            reason = first_line or f"exit code {proc.returncode}"
            return CheckResult(
                name=display_name,
                level=level,
                installed=False,
                detail=f"BROKEN wrapper ({reason}) [{path}]",
                install_hint=install_hint,
            )
        version_str = f"{first_line} ({path})" if first_line else path
    except Exception as exc:
        return CheckResult(
            name=display_name,
            level=level,
            installed=False,
            detail=f"BROKEN ({exc}) [{path}]",
            install_hint=install_hint,
        )
    return CheckResult(
        name=display_name,
        level=level,
        installed=True,
        detail=version_str,
        install_hint=install_hint,
    )


def _check_aizynthfinder() -> CheckResult:
    """Detect AiZynthFinder via isolated ``aizynthcli`` binary or Python import."""
    hint = (
        "micromamba create -n aizynth python=3.10 && pip install aizynthfinder "
        "&& download_public_data ~/aizynth_data"
    )
    cli_candidates = [
        Path(p) if (p := shutil.which("aizynthcli")) else None,
        Path.home() / "micromamba" / "envs" / "rxnforge-aizynth" / "bin" / "aizynthcli",
        Path.home() / "miniconda3" / "envs" / "rxnforge-aizynth" / "bin" / "aizynthcli",
        Path.home() / "micromamba" / "envs" / "aizynth" / "bin" / "aizynthcli",
        Path.home() / "miniconda3" / "envs" / "aizynth" / "bin" / "aizynthcli",
        Path.home() / ".local" / "bin" / "aizynthcli",
    ]
    cli_path = next((p for p in cli_candidates if p is not None and p.is_file()), None)
    cfg_candidates = [
        Path.home() / "aizynth_data" / "config.yml",
        Path.home() / "aizynth_data" / "config.yaml",
    ]
    cfg_path = next((p for p in cfg_candidates if p.is_file()), None)

    if cli_path is not None:
        try:
            proc = subprocess.run(
                [str(cli_path), "--help"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if proc.returncode == 0:
                cfg_note = (
                    f"config={cfg_path}"
                    if cfg_path
                    else "missing ~/aizynth_data/config.yml"
                )
                return CheckResult(
                    name="AiZynthFinder (route audit)",
                    level="optional",
                    installed=bool(cfg_path),
                    detail=f"aizynthcli ({cli_path}) | {cfg_note}",
                    install_hint=hint,
                )
        except Exception:
            pass

    return _check_python_module(
        "aizynthfinder",
        "AiZynthFinder (route audit)",
        "optional",
        hint,
    )


def run_preflight_checks(
    project_dir: str | Path | None = None,
) -> tuple[HardwareInfo, list[CheckResult]]:
    """Run all hardware, required, preferred, and optional tool checks."""
    hw = detect_hardware()
    py_ok = sys.version_info >= (3, 10)
    results: list[CheckResult] = [
        CheckResult(
            name="Python >= 3.10",
            level="required",
            installed=py_ok,
            detail=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            install_hint="Install Python >= 3.10 via mamba/conda.",
        ),
        _check_python_module(
            "rxnflow",
            "RxnFlow v2",
            "required",
            "git clone https://github.com/SeonghwanSeo/RxnFlow "
            "&& pip install -e ./RxnFlow",
            attr_check="RxnFlowTrainer",
        ),
        _check_python_module(
            "torch",
            "PyTorch",
            "required",
            "pip install torch --index-url https://download.pytorch.org/whl/cu124",
        ),
        _check_python_module(
            "rdkit",
            "RDKit",
            "required",
            "mamba install -c conda-forge rdkit",
        ),
        _check_cli_binary(
            "unidock",
            "Uni-Dock (GPU)",
            "required",
            "mamba install -c conda-forge unidock  # or build from https://github.com/dptech-corp/Uni-Dock",
        ),
        _check_python_module(
            "Bio",
            "Biopython",
            "required",
            "pip install biopython",
        ),
        _check_python_module(
            "rich",
            "Rich",
            "required",
            "pip install rich",
        ),
        _check_python_module(
            "yaml",
            "PyYAML",
            "required",
            "pip install PyYAML",
        ),
        _check_python_module(
            "matplotlib",
            "Matplotlib",
            "required",
            "pip install matplotlib",
        ),
        _check_python_module(
            "pandas",
            "Pandas",
            "required",
            "pip install pandas",
        ),
        _check_python_module(
            "requests",
            "Requests",
            "required",
            "pip install requests",
        ),
        # Preferred tools with built-in fallbacks
        _check_python_module(
            "questionary",
            "Questionary (arrow menus)",
            "preferred",
            "pip install questionary",
        ),
        _check_python_module(
            "meeko",
            "Meeko (PDBQT prep)",
            "preferred",
            "pip install meeko",
        ),
        _check_cli_binary(
            "pdbfixer",
            "PDBFixer CLI (receptor repair)",
            "preferred",
            "mamba install -c conda-forge pdbfixer openmm",
            version_flag="--help",
        ),
        _check_cli_binary(
            "obabel",
            "Open Babel (pH 7.4 / fallback)",
            "preferred",
            "mamba install -c conda-forge openbabel",
            version_flag="-V",
        ),
        _check_python_module(
            "spyrmsd",
            "spyrmsd (symmetry RMSD)",
            "preferred",
            "pip install spyrmsd",
        ),
        _check_python_module(
            "posebusters",
            "PoseBusters (Stage 5 QC)",
            "preferred",
            "pip install posebusters",
        ),
        _check_python_module(
            "prolif",
            "ProLIF (interaction maps)",
            "preferred",
            "pip install prolif",
        ),
        # Optional docking engines (AD4, PLANTS, OpenEye FRED)
        *[
            CheckResult(
                name=f"Engine: {av.display_name}",
                level="optional",
                installed=av.ready,
                detail=av.detail,
                install_hint=av.missing_hint or "Ready",
            )
            for av in (
                get_docking_engine("unidock_ad4").detect_availability(),
                get_docking_engine("plants_chemplp").detect_availability(),
                get_docking_engine("openeye_fred").detect_availability(),
            )
        ],
        # Optional enhancements
        _check_cli_binary(
            "gnina",
            "Gnina (CNN rescoring)",
            "optional",
            "Download static binary from https://github.com/gnina/gnina/releases",
        ),
        _check_python_module(
            "plip",
            "PLIP (interaction profiler)",
            "optional",
            "pip install --no-build-isolation --no-deps plip==2.4.0",
        ),
        _check_aizynthfinder(),
        _check_cli_binary(
            "pymol",
            "PyMOL (3D visualization)",
            "optional",
            "mamba install -c conda-forge pymol-open-source  # or symlink env pymol",
            version_flag="-cq",
        ),
    ]

    if project_dir is not None:
        p = Path(project_dir)
        target = p if p.exists() else p.parent if p.parent.exists() else Path.cwd()
        usage = shutil.disk_usage(target)
        free_gb = usage.free / (1024**3)
        results.append(
            CheckResult(
                name="Disk space (>= 2 GiB free)",
                level="preferred",
                installed=free_gb >= 2.0,
                detail=f"{free_gb:.1f} GiB free at {target}",
                install_hint=(
                    "Free up disk space or choose a project directory on a larger volume."
                ),
            )
        )

    return hw, results


def render_preflight_report(
    console: Console,
    hw: HardwareInfo,
    results: list[CheckResult],
) -> bool:
    """Display preflight tables and install hints; return True if required pass."""
    gpu_desc = (
        f"[bold green]{hw.gpu_name}[/] "
        f"({hw.gpu_vram_free_mb:,} / {hw.gpu_vram_total_mb:,} MiB free)"
        if hw.gpu_name
        else "[bold red]No NVIDIA GPU detected[/]"
    )
    cuda_badge = "[green]CUDA Ready[/]" if hw.cuda_available else "[yellow]CPU Only[/]"
    ram_warn = (
        " [yellow](conservative worker default recommended)[/]"
        if hw.ram_available_gb < 8.0 or hw.ram_total_gb <= 16.0
        else ""
    )

    hw_text = (
        f"[bold cyan]CPU Cores:[/] {hw.cpu_cores}  |  "
        f"[bold cyan]RAM:[/] {hw.ram_available_gb:.1f} / "
        f"{hw.ram_total_gb:.1f} GiB available{ram_warn}\n"
        f"[bold cyan]GPU:[/] {gpu_desc}  |  [bold cyan]PyTorch:[/] {cuda_badge}\n"
        f"[bold cyan]Auto Recommendations:[/] CPU workers = "
        f"[bold]{hw.recommended_workers}[/], "
        f"Stage 3 VRAM cap = [bold]{hw.recommended_stage3_gpu_mb} MB[/], "
        f"Stage 1/5 VRAM cap = [bold]{hw.recommended_standalone_gpu_mb} MB[/]"
    )
    console.print(
        Panel(hw_text, title="[bold]System Hardware Profile[/]", border_style="cyan")
    )

    table = Table(
        title="Dependency & Toolchain Preflight Check",
        show_header=True,
        header_style="bold magenta",
        expand=True,
    )
    table.add_column("Component", style="bold", width=28)
    table.add_column("Tier", width=11)
    table.add_column("Status", width=10)
    table.add_column("Version / Details")

    missing_hints: list[CheckResult] = []
    required_ok = True

    for item in results:
        if item.installed:
            status = "[bold green]PASS[/]"
        elif item.level == "required":
            status = "[bold red]MISSING[/]"
            required_ok = False
            missing_hints.append(item)
        elif item.level == "preferred":
            status = "[bold yellow]FALLBACK[/]"
            missing_hints.append(item)
        elif item.detail.startswith("BROKEN"):
            status = "[bold red]BROKEN[/]"
            missing_hints.append(item)
        else:
            status = "[dim]OPTIONAL[/]"
            missing_hints.append(item)

        tier_color = {
            "required": "[red]Required[/]",
            "preferred": "[yellow]Preferred[/]",
            "optional": "[cyan]Optional[/]",
        }[item.level]
        table.add_row(item.name, tier_color, status, item.detail)

    console.print(table)

    if missing_hints:
        lines = []
        for item in missing_hints:
            tag = (
                "[red]REQUIRED[/]"
                if item.level == "required"
                else "[yellow]PREFERRED[/]"
                if item.level == "preferred"
                else "[cyan]OPTIONAL[/]"
            )
            lines.append(f"• {tag} [bold]{item.name}[/]: [dim]{item.install_hint}[/]")
        console.print(
            Panel(
                "\n".join(lines),
                title="[bold yellow]Install Commands for Missing / Optional Tools[/]",
                border_style="yellow",
            )
        )

    return required_ok
