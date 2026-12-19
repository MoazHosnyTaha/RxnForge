"""Interactive colorful CLI entry point for RxnForge."""

from __future__ import annotations

import argparse
import logging
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rxnforge import __version__
from rxnforge.config import (
    STAGE_NAMES,
    HardwareInfo,
    PipelineState,
    StudioConfig,
    configure_pipeline_logging,
    detect_hardware,
    resolve_data_dir,
)
from rxnforge.preflight import render_preflight_report, run_preflight_checks
from rxnforge.stages.stage1_target import run_stage1
from rxnforge.stages.stage2_env import run_stage2
from rxnforge.stages.stage3_train import run_stage3
from rxnforge.stages.stage4_filter import run_stage4
from rxnforge.stages.stage5_redock import run_stage5
from rxnforge.ui import (
    console,
    error_panel,
    info_panel,
    is_tty_interactive,
    prompt_confirm,
    prompt_select,
    prompt_text,
    render_dashboard,
)

logger = logging.getLogger(__name__)

StageRunner = Callable[..., dict[str, Any]]
STAGE_RUNNERS: dict[int, StageRunner] = {
    1: run_stage1,
    2: run_stage2,
    3: run_stage3,
    4: run_stage4,
    5: run_stage5,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rxnforge",
        description=(
            "RxnForge — Publication-ready, synthesis-aware de novo drug design "
            "pipeline powered by RxnFlow v2 and GPU Uni-Dock (Stages 1–5)."
        ),
    )
    parser.add_argument("--version", action="version", version=f"rxnforge {__version__}")
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=None,
        help=(
            "Project output directory (default: runs/default_project or runs/smoke_test)"
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Load an existing run_config.yaml",
    )
    parser.add_argument(
        "--stage",
        type=int,
        choices=(1, 2, 3, 4, 5),
        default=None,
        help="Run or re-run a single pipeline stage (1–5)",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run full pipeline Stages 1 through 5",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume pipeline from the first incomplete stage",
    )
    parser.add_argument(
        "--sample-from-checkpoint",
        action="store_true",
        help=(
            "Skip remaining Stage 3 training steps and sample directly from the "
            "saved Stage 3 checkpoint, then continue to Stages 4–5"
        ),
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help=(
            "Run fast end-to-end verification preset "
            "(PDB 1KE6 + example_5k.smi + 20 steps)"
        ),
    )
    parser.add_argument(
        "--pdb-id",
        type=str,
        default=None,
        help=(
            "Override Stage 1 target 4-character PDB ID (default for --smoke-test: 1KE6)"
        ),
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Disable interactive prompts and run using loaded/preset defaults",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Run hardware & dependency preflight report and exit",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch the RxnForge Desktop GUI & 3D Pose Studio",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host for --gui mode (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="TCP port for --gui mode (default: 0 = auto free port)",
    )
    parser.add_argument(
        "--browser",
        action="store_true",
        help="With --gui, open in default web browser tab instead of Chrome app window",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="With --gui, start local server without opening a window",
    )
    parser.add_argument(
        "--export-docx",
        type=Path,
        default=None,
        metavar="PROJECT_DIR",
        help="Generate publication Word report (.docx) and references.bib for a project",
    )
    parser.add_argument(
        "--generate-figures",
        type=Path,
        default=None,
        metavar="PROJECT_DIR",
        help="Generate full publication figure suite (Fig 1–8 + 2D maps + ZIP bundle)",
    )
    parser.add_argument(
        "--install-desktop",
        action="store_true",
        help="Install Ubuntu/Linux desktop icon, app-menu launcher, and Desktop shortcut",
    )
    parser.add_argument(
        "--uninstall-desktop",
        action="store_true",
        help="Remove installed Ubuntu/Linux desktop launcher and icon",
    )
    parser.add_argument(
        "--setup-assets",
        action="store_true",
        help=(
            "Verify bundled reaction templates and 5k demo catalog and sync a "
            "user-writable copy into ~/.local/share/rxnforge/assets"
        ),
    )
    return parser


def _load_or_init_project(
    project_dir: Path,
    hw: HardwareInfo,
    config_override: Path | None = None,
) -> tuple[StudioConfig, PipelineState]:
    if config_override is not None:
        cfg = StudioConfig.load_yaml(config_override)
        if project_dir != Path("runs/default_project"):
            cfg.project_dir = str(project_dir)
    else:
        existing_cfg = project_dir / "run_config.yaml"
        if existing_cfg.is_file():
            cfg = StudioConfig.load_yaml(existing_cfg)
            cfg.project_dir = str(project_dir)
        else:
            cfg = StudioConfig.with_hardware_defaults(project_dir=project_dir, hw=hw)
    state = PipelineState.load(cfg.project_dir)
    configure_pipeline_logging(cfg.project_dir)
    return cfg, state


def _run_stages(
    stage_nums: list[int],
    config: StudioConfig,
    state: PipelineState,
    *,
    interactive: bool,
) -> int:
    """Run requested stages sequentially; returns 0 (ok), 130 (paused), or 1 (error)."""
    for num in stage_nums:
        runner = STAGE_RUNNERS[num]
        try:
            runner(config, state, interactive=interactive)
        except KeyboardInterrupt:
            console.print(
                f"\n[bold yellow]Stage {num} paused by user.[/] State saved to "
                f"[cyan]{state.state_path()}[/]."
            )
            return 130
        except Exception:
            return 1
    return 0


def _interactive_loop(
    config: StudioConfig,
    state: PipelineState,
    hw: HardwareInfo,
) -> int:
    while True:
        hw = detect_hardware()
        render_dashboard(hw, config, state)

        next_stage = state.next_stage_to_run()
        resume_label = (
            f"Resume from Stage {next_stage}: {STAGE_NAMES[next_stage]}"
            if next_stage is not None
            else "Resume (all 5 stages completed — select single stage to re-run)"
        )

        action = prompt_select(
            "What would you like to do?",
            [
                ("Run Full Pipeline (Stages 1 → 5)", "full"),
                (resume_label, "resume"),
                ("Run / Re-run a Single Stage (1–5)", "single"),
                ("Quick Smoke Test (PDB 1KE6 + example_5k.smi + 20 steps)", "smoke"),
                ("Launch Desktop GUI & Interactive 3D Pose Studio", "gui"),
                ("Generate Publication Figure Suite (Fig 1–8 + 2D Maps + ZIP)", "figs"),
                ("Export Publication Word Report (.docx) & BibTeX", "docx"),
                ("Load Existing run_config.yaml / Switch Project Directory", "load"),
                ("Run Preflight Hardware & Dependency Check", "preflight"),
                ("Exit", "exit"),
            ],
            default="resume" if next_stage and next_stage > 1 else "full",
            interactive=True,
        )

        if action == "exit":
            console.print(
                "[cyan]Goodbye! All progress is saved in pipeline_state.json.[/]"
            )
            return 0

        if action == "preflight":
            hw_now, checks = run_preflight_checks(config.project_dir)
            render_preflight_report(console, hw_now, checks)
            continue

        if action == "gui":
            from rxnforge.gui.launcher import launch_gui

            launch_gui(project_dir=config.project_dir)
            continue

        if action == "figs":
            from rxnforge.reporting.figures import generate_publication_figures

            try:
                manifest = generate_publication_figures(config.project_dir)
                n_figs = len(manifest.get("figures") or [])
                n_i2d = len(manifest.get("interactions_2d") or {})
                info_panel(
                    "Publication Figure Suite Generated",
                    f"Figures Created: [green]{n_figs}[/] (PNG + SVG + PDF)\n"
                    f"2D Interaction Maps: [green]{n_i2d}[/] molecules\n"
                    f"ZIP Bundle: [cyan]{manifest.get('bundle_zip')}[/]",
                    border_style="green",
                )
            except Exception as exc:
                error_panel("Figure Generation Failed", str(exc))
            continue

        if action == "docx":
            from rxnforge.reporting.docx_report import generate_docx_report

            try:
                docx_path, bib_path = generate_docx_report(config.project_dir)
                info_panel(
                    "Publication Report Exported",
                    f"Word Report: [green]{docx_path}[/]\n"
                    f"BibTeX File: [cyan]{bib_path}[/]",
                    border_style="green",
                )
            except Exception as exc:
                error_panel("Report Export Failed", str(exc))
            continue

        if action == "load":
            mode = prompt_select(
                "Switch workspace by:",
                [
                    ("Load an existing run_config.yaml", "yaml"),
                    ("Create / open a project directory", "dir"),
                ],
                default="yaml",
                interactive=True,
            )
            if mode == "yaml":
                yaml_str = prompt_text(
                    "Path to run_config.yaml:",
                    default=str(Path(config.project_dir) / "run_config.yaml"),
                    validator=lambda p: (
                        None if Path(p).is_file() else f"File not found: {p}"
                    ),
                    interactive=True,
                )
                config = StudioConfig.load_yaml(yaml_str)
                state = PipelineState.load(config.project_dir)
                configure_pipeline_logging(config.project_dir)
                console.print(f"[green]Loaded configuration from {yaml_str}[/]")
            else:
                dir_str = prompt_text(
                    "Project directory path:",
                    default=config.project_dir,
                    interactive=True,
                )
                config, state = _load_or_init_project(Path(dir_str), hw)
                console.print(
                    f"[green]Switched project directory to {config.project_dir}[/]"
                )
            continue

        if action == "smoke":
            smoke_dir = prompt_text(
                "Smoke-test output directory:",
                default="runs/smoke_test",
                interactive=True,
            )
            pdb_id = prompt_text(
                "Smoke-test PDB ID:",
                default="1KE6",
                validator=lambda v: (
                    None
                    if len(v.strip()) == 4 and v.strip().isalnum()
                    else "4-char PDB ID required."
                ),
                interactive=True,
            ).upper()
            smoke_cfg = StudioConfig.smoke_test_preset(
                project_dir=smoke_dir, pdb_id=pdb_id, hw=hw
            )
            smoke_state = PipelineState.load(smoke_cfg.project_dir)
            configure_pipeline_logging(smoke_cfg.project_dir)
            smoke_cfg.save_yaml()
            rc = _run_stages([1, 2, 3, 4, 5], smoke_cfg, smoke_state, interactive=False)
            if rc == 0:
                config, state = smoke_cfg, smoke_state
                rep_md = smoke_state.get_stage(5).artifacts.get("final_report_md")
                info_panel(
                    "Smoke Test Passed",
                    f"End-to-end Stages 1–5 succeeded in [cyan]{smoke_dir}[/].\n"
                    f"Report: [green]{rep_md}[/]",
                    border_style="green",
                )
            continue

        if action == "full":
            if Path(config.project_dir) == Path("runs/default_project"):
                proj = prompt_text(
                    "Enter project directory for this pipeline run:",
                    default=config.project_dir,
                    interactive=True,
                )
                if proj != config.project_dir:
                    config, state = _load_or_init_project(Path(proj), hw)
            _run_stages([1, 2, 3, 4, 5], config, state, interactive=True)
            continue

        if action == "resume":
            if next_stage is None:
                console.print("[green]All 5 stages are already completed![/]")
                continue
            _run_stages(list(range(next_stage, 6)), config, state, interactive=True)
            continue

        if action == "single":
            stage_num = prompt_select(
                "Select stage to run or re-run:",
                [
                    (f"Stage {i}: {STAGE_NAMES[i]} [{state.get_stage(i).status}]", i)
                    for i in range(1, 6)
                ],
                default=next_stage or 1,
                interactive=True,
            )
            _run_stages([int(stage_num)], config, state, interactive=True)
            if int(stage_num) < 5 and prompt_confirm(
                f"Stage {stage_num} finished. "
                f"Continue automatically to Stage {int(stage_num) + 1}?",
                default=False,
                interactive=True,
            ):
                _run_stages(
                    list(range(int(stage_num) + 1, 6)), config, state, interactive=True
                )
            continue


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    hw = detect_hardware()

    if args.preflight:
        hw_now, checks = run_preflight_checks(args.project_dir)
        ok = render_preflight_report(console, hw_now, checks)
        return 0 if ok else 1

    if args.install_desktop:
        from rxnforge.desktop_install import install_desktop_launcher

        installed = install_desktop_launcher()
        shortcut_disp = installed["desktop_shortcut"] or "(no ~/Desktop)"
        icon_disp = installed["icon_png"] or installed["icon_svg"]
        lines = [
            f"Launcher Script:  [cyan]{installed['wrapper']}[/]",
            f"App Menu Entry:   [cyan]{installed['app_desktop']}[/]",
            f"Desktop Shortcut: [cyan]{shortcut_disp}[/]",
            f"Icon (PNG/SVG):   [cyan]{icon_disp}[/]",
        ]
        info_panel(
            "Ubuntu Desktop Launcher Installed",
            "\n".join(lines),
            border_style="green",
        )
        return 0

    if args.uninstall_desktop:
        from rxnforge.desktop_install import uninstall_desktop_launcher

        removed = uninstall_desktop_launcher()
        body = (
            "\n".join(f"Removed: [yellow]{p}[/]" for p in removed)
            if removed
            else "No installed RxnForge desktop launcher files were found."
        )
        info_panel("Desktop Launcher Uninstalled", body, border_style="yellow")
        return 0

    if args.setup_assets:
        src_data = resolve_data_dir()
        dest_dir = Path.home() / ".local" / "share" / "rxnforge" / "assets"
        dest_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("templates", "building_blocks"):
            s = src_data / sub
            d = dest_dir / sub
            if s.is_dir() and s.resolve() != d.resolve():
                shutil.copytree(s, d, dirs_exist_ok=True)
        tpls = sorted(
            p.parent.name for p in (dest_dir / "templates").glob("*/config.yaml")
        )
        smi_p = dest_dir / "building_blocks" / "example_5k.smi"
        info_panel(
            "RxnForge Bundled Assets Ready",
            f"Bundled Source: [cyan]{src_data}[/]\n"
            f"User Assets Dir: [green]{dest_dir}[/]\n"
            f"Templates: [bold]{', '.join(tpls) or 'none'}[/]\n"
            f"Demo 5k Catalog: [cyan]{smi_p}[/] "
            f"({'OK' if smi_p.is_file() else 'missing'})",
            border_style="green",
        )
        return 0

    if args.generate_figures is not None:
        from rxnforge.reporting.figures import generate_publication_figures

        try:
            manifest = generate_publication_figures(args.generate_figures)
        except Exception as exc:
            error_panel("Publication Figure Generation Error", str(exc))
            return 1
        n_figs = len(manifest.get("figures") or [])
        n_i2d = len(manifest.get("interactions_2d") or {})
        zip_p = Path(manifest.get("bundle_zip", ""))
        zip_kb = f"{zip_p.stat().st_size / 1024:.1f} KB" if zip_p.is_file() else "N/A"
        info_panel(
            "Publication Figure Suite Generated",
            f"Figures Created: [green]{n_figs}[/] (PNG + SVG + PDF)\n"
            f"2D Interaction Diagrams: [green]{n_i2d}[/] molecules\n"
            f"Figures Folder: [cyan]{manifest.get('figures_dir')}[/]\n"
            f"Submission ZIP: [green]{zip_p}[/] ({zip_kb})",
            border_style="green",
        )
        return 0

    if args.export_docx is not None:
        from rxnforge.reporting.docx_report import generate_docx_report

        try:
            docx_path, bib_path = generate_docx_report(args.export_docx)
        except Exception as exc:
            error_panel("Word Report Export Error", str(exc))
            return 1
        info_panel(
            "Publication Report Exported",
            f"Word Report: [green]{docx_path}[/] "
            f"({docx_path.stat().st_size / 1024:.1f} KB)\n"
            f"BibTeX File: [cyan]{bib_path}[/] "
            f"({bib_path.stat().st_size / 1024:.1f} KB)",
            border_style="green",
        )
        return 0

    if args.gui:
        from rxnforge.gui.launcher import launch_gui

        return launch_gui(
            host=args.host,
            port=args.port,
            project_dir=args.project_dir,
            use_browser=args.browser,
            no_open=args.no_open,
        )

    # Smoke-test CLI mode
    if args.smoke_test:
        proj_dir = args.project_dir or Path("runs/smoke_test")
        pdb_id = (args.pdb_id or "1KE6").upper()
        cfg = StudioConfig.smoke_test_preset(project_dir=proj_dir, pdb_id=pdb_id, hw=hw)
        state = PipelineState.load(cfg.project_dir)
        configure_pipeline_logging(cfg.project_dir)
        cfg.save_yaml()
        render_dashboard(hw, cfg, state)
        return _run_stages([1, 2, 3, 4, 5], cfg, state, interactive=False)

    proj_dir = args.project_dir or Path("runs/default_project")
    try:
        config, state = _load_or_init_project(proj_dir, hw, config_override=args.config)
    except Exception as exc:
        error_panel("Configuration Error", str(exc))
        return 1

    if args.pdb_id:
        config.stage1.pdb_id = args.pdb_id.upper()
    if args.sample_from_checkpoint:
        config._sample_only_once = True  # type: ignore[attr-defined]

    interactive = (not args.non_interactive) and is_tty_interactive()

    if args.stage is not None:
        return _run_stages([args.stage], config, state, interactive=interactive)

    if args.resume:
        nxt = state.next_stage_to_run()
        if nxt is None:
            console.print("[bold green]All 5 stages are already completed.[/]")
            return 0
        return _run_stages(list(range(nxt, 6)), config, state, interactive=interactive)

    if args.full:
        return _run_stages([1, 2, 3, 4, 5], config, state, interactive=interactive)

    if not interactive:
        parser.print_help()
        return 0

    try:
        return _interactive_loop(config, state, hw)
    except KeyboardInterrupt:
        console.print("\n[yellow]Exited RxnForge.[/]")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
