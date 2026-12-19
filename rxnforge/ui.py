"""Rich + Questionary interactive UI helpers, banners, and parameter prompts."""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table
from rich.text import Text

from rxnforge import __version__
from rxnforge.config import STAGE_NAMES, HardwareInfo, PipelineState, StudioConfig

try:
    import questionary
    from questionary import Choice, Style

    _Q_STYLE = Style(
        [
            ("qmark", "fg:#00d7ff bold"),
            ("question", "bold"),
            ("answer", "fg:#5fff87 bold"),
            ("pointer", "fg:#ffaf00 bold"),
            ("highlighted", "fg:#ffaf00 bold"),
            ("selected", "fg:#5fff87"),
            ("instruction", "fg:#8a8a8a"),
        ]
    )
    HAS_QUESTIONARY = True
except Exception:
    questionary = None  # type: ignore[assignment]
    Choice = None  # type: ignore[assignment]
    _Q_STYLE = None
    HAS_QUESTIONARY = False

console = Console()
T = TypeVar("T")


@dataclass(frozen=True)
class PresetOption:
    """One selectable curated preset for a parameter prompt."""

    label: str
    value: Any
    tradeoff: str


def is_tty_interactive() -> bool:
    return bool(sys.stdin.isatty() and sys.stdout.isatty())


def render_banner() -> None:
    title = Text()
    title.append("  RXNFLOW STUDIO ", style="bold white on blue")
    title.append(f" v{__version__}  ", style="bold cyan")
    title.append(
        "Synthesis-Aware De Novo Drug Design Pipeline (RxnFlow v2 + GPU Uni-Dock)",
        style="bold white",
    )
    console.print(Panel(title, border_style="bright_blue", padding=(0, 1)))


def stage_banner(stage_num: int, title: str, subtitle: str) -> None:
    colors = {1: "cyan", 2: "magenta", 3: "green", 4: "yellow", 5: "bright_blue"}
    color = colors.get(stage_num, "cyan")
    body = f"[bold {color}]STAGE {stage_num}: {title}[/]\n[dim]{subtitle}[/]"
    console.print()
    console.rule(f"[bold {color}]Stage {stage_num} / 5[/]", style=color)
    console.print(Panel(body, border_style=color, padding=(0, 2)))


def info_panel(title: str, body: str, border_style: str = "cyan") -> None:
    console.print(Panel(body, title=f"[bold]{title}[/]", border_style=border_style))


def error_panel(title: str, message: str, tips: list[str] | None = None) -> None:
    parts = [f"[bold red]{message}[/]"]
    if tips:
        parts.append("\n[bold yellow]Troubleshooting Tips:[/]")
        parts.extend(f"  • {t}" for t in tips)
    console.print(
        Panel(
            "\n".join(parts),
            title=f"[bold red]{title}[/]",
            border_style="red",
        )
    )


def render_dashboard(
    hw: HardwareInfo,
    config: StudioConfig,
    state: PipelineState,
) -> None:
    """Display the color-coded hardware, project, and Stage 1–5 completion dashboard."""
    render_banner()
    gpu_str = (
        f"[green]{hw.gpu_name}[/] "
        f"({hw.gpu_vram_free_mb:,}/{hw.gpu_vram_total_mb:,} MiB free)"
        if hw.gpu_name
        else "[red]No GPU[/]"
    )
    ph_lbl = config.ligand_ph if config.protonate_ligands else "Neutral"
    proj_panel = (
        f"[bold cyan]Project Dir:[/] {Path(config.project_dir).resolve()}\n"
        f"[bold cyan]Hardware:[/] {hw.cpu_cores} CPU cores | "
        f"{hw.ram_available_gb:.1f}/{hw.ram_total_gb:.1f} GiB RAM free | "
        f"GPU: {gpu_str}\n"
        f"[bold cyan]Compute Config:[/] workers=[bold]{config.num_workers}[/] | "
        f"Stage 3 VRAM cap=[bold]{config.max_gpu_memory_mb} MB[/] | "
        f"Ligand pH=[bold]{ph_lbl}[/]"
    )
    console.print(
        Panel(
            proj_panel, title="[bold]Workspace & System Dashboard[/]", border_style="cyan"
        )
    )

    table = Table(
        show_header=True,
        header_style="bold white",
        expand=True,
        title="Pipeline Progress (Stages 1–5)",
    )
    table.add_column("#", width=3, justify="center")
    table.add_column("Stage", style="bold", width=42)
    table.add_column("Status", width=13, justify="center")
    table.add_column("Key Summary")

    status_styles = {
        "completed": "[bold green]COMPLETED[/]",
        "in_progress": "[bold cyan]RUNNING[/]",
        "failed": "[bold red]FAILED[/]",
        "interrupted": "[bold yellow]PAUSED[/]",
        "pending": "[dim]PENDING[/]",
    }

    for num in range(1, 6):
        rec = state.get_stage(num)
        summary_str = (
            " | ".join(f"{k}={v}" for k, v in rec.summary.items()) if rec.summary else "—"
        )
        if rec.error:
            summary_str = f"[red]{rec.error[:70]}[/]"
        table.add_row(
            str(num),
            STAGE_NAMES[num],
            status_styles.get(rec.status, rec.status),
            summary_str,
        )

    console.print(table)


def prompt_select(
    message: str,
    choices: list[tuple[str, Any]],
    default: Any = None,
    *,
    interactive: bool = True,
) -> Any:
    """Single-choice selection menu using Questionary with Rich fallback."""
    if not choices:
        raise ValueError("choices must be non-empty")
    if not interactive or not is_tty_interactive():
        return default if default is not None else choices[0][1]

    if HAS_QUESTIONARY and questionary is not None and Choice is not None:
        q_choices = [Choice(title=label, value=val) for label, val in choices]
        default_choice = None
        for qc in q_choices:
            if qc.value == default:
                default_choice = qc
                break
        ans = questionary.select(
            message,
            choices=q_choices,
            default=default_choice,
            style=_Q_STYLE,
        ).ask()
        if ans is None:
            raise KeyboardInterrupt
        return ans

    console.print(f"[bold cyan]{message}[/]")
    default_idx = 1
    for idx, (label, val) in enumerate(choices, start=1):
        marker = " *" if val == default else ""
        console.print(f"  [{idx}] {label}{marker}")
        if val == default:
            default_idx = idx
    while True:
        raw = Prompt.ask("Enter option number", default=str(default_idx))
        try:
            picked = int(raw)
            if 1 <= picked <= len(choices):
                return choices[picked - 1][1]
        except ValueError:
            pass
        console.print("[red]Invalid selection; enter a valid number.[/]")


def prompt_checkbox(
    message: str,
    choices: list[tuple[str, Any, bool]],
    *,
    interactive: bool = True,
) -> list[Any]:
    """Multi-select checkbox prompt. Each choice is (label, value, checked_by_default)."""
    if not interactive or not is_tty_interactive():
        return [val for _, val, checked in choices if checked]

    if HAS_QUESTIONARY and questionary is not None and Choice is not None:
        q_choices = [
            Choice(title=label, value=val, checked=checked)
            for label, val, checked in choices
        ]
        ans = questionary.checkbox(message, choices=q_choices, style=_Q_STYLE).ask()
        if ans is None:
            raise KeyboardInterrupt
        return list(ans)

    console.print(f"[bold cyan]{message}[/]")
    defaults = []
    for idx, (label, _val, checked) in enumerate(choices, start=1):
        mark = "x" if checked else " "
        console.print(f"  [{idx}] [{mark}] {label}")
        if checked:
            defaults.append(str(idx))
    raw = Prompt.ask(
        "Enter comma-separated numbers (or 'none')",
        default=",".join(defaults) if defaults else "none",
    )
    if raw.strip().lower() in ("", "none"):
        return []
    selected: list[Any] = []
    for token in raw.split(","):
        try:
            idx = int(token.strip())
            if 1 <= idx <= len(choices):
                selected.append(choices[idx - 1][1])
        except ValueError:
            continue
    return selected


def prompt_confirm(
    message: str,
    default: bool = True,
    *,
    interactive: bool = True,
) -> bool:
    if not interactive or not is_tty_interactive():
        return default
    if HAS_QUESTIONARY and questionary is not None:
        ans = questionary.confirm(message, default=default, style=_Q_STYLE).ask()
        if ans is None:
            raise KeyboardInterrupt
        return bool(ans)
    return Confirm.ask(message, default=default)


def prompt_text(
    message: str,
    default: str = "",
    *,
    validator: Callable[[str], str | None] | None = None,
    interactive: bool = True,
) -> str:
    if not interactive or not is_tty_interactive():
        return default
    while True:
        if HAS_QUESTIONARY and questionary is not None:
            ans = questionary.text(message, default=default, style=_Q_STYLE).ask()
            if ans is None:
                raise KeyboardInterrupt
            val = ans.strip()
        else:
            val = Prompt.ask(message, default=default).strip()
        if validator is not None:
            err = validator(val)
            if err:
                console.print(f"[bold red]Invalid input:[/] {err}")
                continue
        return val


def prompt_preset_param(
    title: str,
    explanation: str,
    presets: list[PresetOption],
    default_value: T,
    parser: Callable[[str], T],
    *,
    validator: Callable[[T], str | None] | None = None,
    custom_hint: str = "Enter custom value",
    interactive: bool = True,
) -> T:
    """Self-explaining prompt: guidance card, curated presets, and custom value."""
    if not interactive or not is_tty_interactive():
        return default_value

    lines = [f"[white]{explanation}[/]", ""]
    for p in presets:
        lines.append(f"  • [bold cyan]{p.label}[/]: [dim]{p.tradeoff}[/]")
    console.print(
        Panel(
            "\n".join(lines),
            title=f"[bold yellow]{title}[/]  [dim](default: {default_value})[/]",
            border_style="blue",
            padding=(0, 1),
        )
    )

    sentinel = "__CUSTOM__"
    menu_choices: list[tuple[str, Any]] = [
        (f"{p.label} — {p.tradeoff}", p.value) for p in presets
    ]
    menu_choices.append((f"Custom value... ({custom_hint})", sentinel))

    # Match default preset if present
    default_choice: Any = sentinel
    for p in presets:
        if p.value == default_value:
            default_choice = p.value
            break

    picked = prompt_select(
        f"Select {title}:",
        menu_choices,
        default=default_choice,
        interactive=True,
    )
    if picked != sentinel:
        return picked  # type: ignore[return-value]

    while True:
        raw = prompt_text(
            f"{custom_hint} ({title})",
            default=str(default_value),
            interactive=True,
        )
        try:
            parsed = parser(raw)
        except Exception as exc:
            console.print(f"[bold red]Could not parse value:[/] {exc}")
            continue
        if validator is not None:
            err = validator(parsed)
            if err:
                console.print(f"[bold red]Validation error:[/] {err}")
                continue
        return parsed
