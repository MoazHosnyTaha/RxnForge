#!/usr/bin/env python3
"""Resumable ChemRxiv Preprint Benchmark Suite for RxnForge.

Orchestrates four modular, checkpointed experiments across five strictly public
PDB targets (1KE6, 3MXF, 6W63, 3ERT, 1M17) with atomic state persistence,
graceful Ctrl+C / SIGTERM checkpoint pausing, exFAT-safe shared Stage 2 reuse,
peak VRAM/RAM telemetry, and publication-ready table and figure aggregation.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import platform
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rxnforge import __version__ as RXNFORGE_VERSION  # noqa: E402
from rxnforge.config import (  # noqa: E402
    PipelineState,
    StudioConfig,
    detect_hardware,
    resolve_data_dir,
)
from rxnforge.docking import (  # noqa: E402
    LigandInput,
    get_docking_engine,
    list_docking_engines,
)
from rxnforge.reporting.citations import CITATIONS  # noqa: E402
from rxnforge.stages.stage3_train import inspect_stage3_checkpoint  # noqa: E402
from rxnforge.utils.docking import (  # noqa: E402
    compute_safe_gpu_memory_mb,
    compute_symmetry_rmsd,
    parse_unidock_pdbqt,
    prepare_ligand_3d_mol,
    run_unidock_batch,
)

console = Console()

# ---------------------------------------------------------------------------
# Public Benchmark Manifest (strictly classic non-covalent PDB complexes)
# ---------------------------------------------------------------------------

ALL_FIVE_ENGINES: tuple[str, ...] = (
    "unidock_vina",
    "unidock_vinardo",
    "unidock_ad4",
    "plants_chemplp",
    "openeye_fred",
)

ENGINE_SHORT_LABELS: dict[str, str] = {
    "unidock_vina": "Uni-Dock Vina",
    "unidock_vinardo": "Uni-Dock Vinardo",
    "unidock_ad4": "Uni-Dock AD4",
    "plants_chemplp": "PLANTS CHEMPLP",
    "openeye_fred": "OpenEye FRED",
}

MACROCYCLE_OFFENDER_SMILES = "CCCN1CC[C@H](N(C(=O)CCC(=O)OCC(=O)NC)C2COCCOC2)C1"


@dataclass(frozen=True)
class PublicTarget:
    """Metadata for a classic public non-covalent PDB benchmark target."""

    pdb_id: str
    name: str
    family: str
    uniprot_id: str
    chain_id: str
    ligand_resname: str
    resolution_a: float


PUBLIC_TARGETS: tuple[PublicTarget, ...] = (
    PublicTarget("1KE6", "CDK2", "Ser/Thr kinase", "P24941", "A", "LS2", 2.00),
    PublicTarget("3MXF", "BRD4 BD1", "Epigenetic reader", "O60885", "A", "JQ1", 1.60),
    PublicTarget(
        "6W63", "SARS-CoV-2 Mpro", "Viral Cys protease", "P0DTD1", "A", "X77", 2.10
    ),
    PublicTarget("3ERT", "ER-alpha LBD", "Nuclear receptor", "P03372", "A", "OHT", 1.90),
    PublicTarget("1M17", "EGFR", "Receptor Tyr kinase", "P00533", "A", "AQ4", 2.60),
)
TARGETS_BY_PDB: dict[str, PublicTarget] = {t.pdb_id: t for t in PUBLIC_TARGETS}


@dataclass(frozen=True)
class CampaignSpec:
    """Specification for a Stage 1-5 de novo campaign in Exp 2 or Exp 3."""

    task_id: str
    experiment: str
    pdb_id: str
    primary_engine: str
    reward_min: float
    reward_max: float
    mode_threshold: float
    is_oracle_ablation: bool = False


EXP2_CAMPAIGNS: tuple[CampaignSpec, ...] = (
    CampaignSpec(
        task_id="exp2_cdk2_1ke6_full",
        experiment="exp2",
        pdb_id="1KE6",
        primary_engine="unidock_vina",
        reward_min=-6.0,
        reward_max=-12.0,
        mode_threshold=-8.0,
    ),
    CampaignSpec(
        task_id="exp2_brd4_3mxf_full",
        experiment="exp2",
        pdb_id="3MXF",
        primary_engine="unidock_vina",
        reward_min=-6.0,
        reward_max=-12.0,
        mode_threshold=-8.0,
    ),
)

EXP3_CAMPAIGNS: tuple[CampaignSpec, ...] = (
    CampaignSpec(
        task_id="exp3_1ke6_oracle_vina",
        experiment="exp3",
        pdb_id="1KE6",
        primary_engine="unidock_vina",
        reward_min=-6.0,
        reward_max=-12.0,
        mode_threshold=-8.0,
        is_oracle_ablation=True,
    ),
    CampaignSpec(
        task_id="exp3_1ke6_oracle_vinardo",
        experiment="exp3",
        pdb_id="1KE6",
        primary_engine="unidock_vinardo",
        reward_min=-4.0,
        reward_max=-9.5,
        mode_threshold=-6.0,
        is_oracle_ablation=True,
    ),
    CampaignSpec(
        task_id="exp3_1ke6_oracle_ad4",
        experiment="exp3",
        pdb_id="1KE6",
        primary_engine="unidock_ad4",
        reward_min=-6.0,
        reward_max=-14.0,
        mode_threshold=-9.0,
        is_oracle_ablation=True,
    ),
)
ALL_CAMPAIGNS: dict[str, CampaignSpec] = {
    c.task_id: c for c in (*EXP2_CAMPAIGNS, *EXP3_CAMPAIGNS)
}


@dataclass(frozen=True)
class TaskDef:
    """Single ordered unit of work in the resumable benchmark queue."""

    task_id: str
    experiment: str
    kind: str
    uses_gpu: bool
    description: str
    pdb_id: str | None = None
    engine_id: str | None = None


def build_task_queue() -> list[TaskDef]:
    """Construct the canonical ordered task list across Experiments 1-4."""
    tasks: list[TaskDef] = []
    for tgt in PUBLIC_TARGETS:
        tasks.append(
            TaskDef(
                task_id=f"exp1_prep_{tgt.pdb_id.lower()}",
                experiment="exp1",
                kind="exp1_prep",
                uses_gpu=True,
                description=f"Exp1 Stage 1 receptor prep: {tgt.pdb_id} ({tgt.name})",
                pdb_id=tgt.pdb_id,
            )
        )
        for eid in ALL_FIVE_ENGINES:
            tasks.append(
                TaskDef(
                    task_id=f"exp1_{tgt.pdb_id.lower()}_{eid}",
                    experiment="exp1",
                    kind="exp1_redock",
                    uses_gpu=eid.startswith("unidock_"),
                    description=(
                        f"Exp1 redock {tgt.pdb_id} ({tgt.ligand_resname}) via {eid}"
                    ),
                    pdb_id=tgt.pdb_id,
                    engine_id=eid,
                )
            )
    tasks.append(
        TaskDef(
            task_id="exp1_meeko_macrocycle_ablation",
            experiment="exp1",
            kind="exp1_ablation",
            uses_gpu=True,
            description=(
                "Exp1 Meeko 7-membered ring rigid_macrocycles=False vs True ablation"
            ),
            pdb_id="1KE6",
            engine_id="unidock_vina",
        )
    )
    tasks.append(
        TaskDef(
            task_id="shared_stage2_env",
            experiment="shared",
            kind="shared_stage2",
            uses_gpu=False,
            description="Shared Stage 2 RxnFlow v2 synthesis environment (built once)",
        )
    )
    for camp in (*EXP2_CAMPAIGNS, *EXP3_CAMPAIGNS):
        tgt = TARGETS_BY_PDB[camp.pdb_id]
        tasks.append(
            TaskDef(
                task_id=camp.task_id,
                experiment=camp.experiment,
                kind="campaign",
                uses_gpu=True,
                description=(
                    f"{camp.experiment.upper()} full campaign: "
                    f"{tgt.pdb_id} ({tgt.name}) / {camp.primary_engine}"
                ),
                pdb_id=camp.pdb_id,
                engine_id=camp.primary_engine,
            )
        )
    tasks.append(
        TaskDef(
            task_id="exp4_aggregate_and_figures",
            experiment="exp4",
            kind="exp4_aggregate",
            uses_gpu=False,
            description="Exp4 aggregate tables (CSV/MD/TeX) & publication figures",
        )
    )
    return tasks


# ---------------------------------------------------------------------------
# Environment, Utilities & Signal-Safe Sleep Inhibitor
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_rxnforge_zenodo_doi() -> str:
    """Read Zenodo DOI dynamically from rxnforge.reporting.citations."""
    cit = CITATIONS.get("rxnforge")
    if cit is not None and cit.doi:
        return str(cit.doi)
    return "10.5281/zenodo.25449357"


def get_git_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "unknown"


def load_local_rxnforge_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return child env with env bin on PATH and ~/.config/rxnforge/env sourced."""
    env = dict(base_env if base_env is not None else os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env_bin = str(Path(sys.executable).resolve().parent)
    extra_path = [env_bin, str(Path.home() / ".local" / "bin"), str(Path.home() / "bin")]
    cur_path = env.get("PATH", "")
    parts = [p for p in extra_path if p not in cur_path.split(":")]
    env["PATH"] = ":".join(parts + ([cur_path] if cur_path else []))

    cfg_env = Path.home() / ".config" / "rxnforge" / "env"
    if cfg_env.is_file():
        try:
            for raw in cfg_env.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export ") :].strip()
                if "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip()
                if not key or not key.replace("_", "").isalnum():
                    continue
                try:
                    parsed = shlex.split(val)
                    val_str = parsed[0] if parsed else ""
                except ValueError:
                    val_str = val.strip("\"'")
                val_str = os.path.expandvars(os.path.expanduser(val_str))
                env[key] = val_str
        except OSError:
            pass
    return env


def file_sha256_and_lines(path: Path) -> tuple[str, int]:
    """Compute SHA-256 hex digest and non-empty line count without loading whole file."""
    h = hashlib.sha256()
    n_lines = 0
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
            n_lines += chunk.count(b"\n")
    return h.hexdigest(), n_lines


def query_gpu_vram_used_mb() -> float | None:
    """Return current NVIDIA GPU memory used in MiB, or None if unavailable."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            vals = [
                float(x.strip()) for x in proc.stdout.strip().splitlines() if x.strip()
            ]
            if vals:
                return max(vals)
    except Exception:
        pass
    return None


def _read_proc_tree_ram_mb(root_pid: int) -> float:
    """Sum VmRSS (or VmHWM for root) across a process and its direct children."""
    pids = {root_pid}
    try:
        children_glob = Path(f"/proc/{root_pid}/task").glob("*/children")
        for cfile in children_glob:
            with contextlib.suppress(OSError):
                for tok in cfile.read_text(encoding="utf-8", errors="ignore").split():
                    if tok.isdigit():
                        pids.add(int(tok))
    except OSError:
        pass

    total_kb = 0.0
    for pid in pids:
        status_p = Path(f"/proc/{pid}/status")
        try:
            text = status_p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rss_kb = 0.0
        hwm_kb = 0.0
        for line in text.splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    rss_kb = float(parts[1])
            elif line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    hwm_kb = float(parts[1])
        total_kb += max(rss_kb, hwm_kb) if pid == root_pid else rss_kb
    return round(total_kb / 1024.0, 1)


def check_resource_guard(
    out_dir: Path,
    *,
    uses_gpu: bool,
    min_disk_gb: float = 5.0,
    max_external_vram_mb: float = 4096.0,
) -> tuple[bool, str]:
    """Verify free disk space and GPU VRAM headroom before starting a task."""
    probe = out_dir
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(str(probe))
    free_gb = usage.free / (1024**3)
    if free_gb < min_disk_gb:
        return (
            False,
            f"Low disk space on {probe}: {free_gb:.2f} GiB free "
            f"(minimum required: {min_disk_gb:.1f} GiB). "
            "Free space and re-run to resume.",
        )
    if uses_gpu:
        vram_used = query_gpu_vram_used_mb()
        if vram_used is not None and vram_used > max_external_vram_mb:
            return (
                False,
                f"GPU currently has {vram_used:.0f} MiB VRAM occupied "
                f"(threshold: {max_external_vram_mb:.0f} MiB). Wait for the other "
                "GPU job to finish, then re-run to resume.",
            )
    return True, f"disk={free_gb:.1f} GiB free"


class SleepInhibitor:
    """Signal-safe background systemd-inhibit lock (never intercepts runner SIGINT)."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled and bool(shutil.which("systemd-inhibit"))
        self._proc: subprocess.Popen[str] | None = None

    def __enter__(self) -> SleepInhibitor:
        if not self.enabled:
            return self
        try:
            self._proc = subprocess.Popen(
                [
                    "systemd-inhibit",
                    "--what=sleep:idle",
                    "--mode=block",
                    "--who=RxnForge",
                    "--why=Preprint benchmark",
                    "sleep",
                    "infinity",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                text=True,
            )
            console.print(
                "[dim]Sleep inhibitor active (systemd-inhibit background lock).[/]"
            )
        except Exception as exc:
            console.print(f"[yellow]Could not start systemd-inhibit: {exc}[/]")
            self._proc = None
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._proc is None:
            return
        with contextlib.suppress(Exception):
            if self._proc.poll() is None:
                os.killpg(os.getpgid(self._proc.pid), signal.SIGTERM)
                self._proc.wait(timeout=3)
        with contextlib.suppress(Exception):
            if self._proc.poll() is None:
                os.killpg(os.getpgid(self._proc.pid), signal.SIGKILL)
        self._proc = None


# ---------------------------------------------------------------------------
# Atomic State Persistence (<out_dir>/benchmark_state.json)
# ---------------------------------------------------------------------------


@dataclass
class TaskRecord:
    """Persisted status and telemetry for one benchmark task."""

    task_id: str
    experiment: str
    status: str = "pending"
    current_stage: int | None = None
    checkpoint_step: int | None = None
    target_steps: int | None = None
    started_at: str | None = None
    finished_at: str | None = None
    elapsed_sec: float = 0.0
    peak_vram_mb: float | None = None
    peak_ram_mb: float | None = None
    log_path: str | None = None
    error: str | None = None
    metrics: dict[str, Any] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskRecord:
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in valid})


class BenchmarkState:
    """Atomic JSON state store supporting pause/resume across arbitrary sessions."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = Path(out_dir).resolve()
        self.state_path = self.out_dir / "benchmark_state.json"
        self.meta: dict[str, Any] = {}
        self.tasks: dict[str, TaskRecord] = {}
        self.load()

    def load(self) -> None:
        if not self.state_path.is_file():
            return
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.meta = dict(raw.get("meta") or {})
            for tid, rec in (raw.get("tasks") or {}).items():
                if isinstance(rec, dict):
                    self.tasks[tid] = TaskRecord.from_dict(rec)
        except Exception as exc:
            console.print(f"[yellow]Warning: could not parse {self.state_path}: {exc}[/]")

    def ensure_task(
        self, task_def: TaskDef, *, target_steps: int | None = None
    ) -> TaskRecord:
        if task_def.task_id not in self.tasks:
            self.tasks[task_def.task_id] = TaskRecord(
                task_id=task_def.task_id,
                experiment=task_def.experiment,
                target_steps=target_steps,
            )
        rec = self.tasks[task_def.task_id]
        if target_steps is not None:
            rec.target_steps = target_steps
        return rec

    def save(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "1.0",
            "updated_at": _utc_now(),
            "meta": self.meta,
            "tasks": {tid: asdict(rec) for tid, rec in self.tasks.items()},
        }
        fd, tmp_name = tempfile.mkstemp(
            prefix=".benchmark_state_", suffix=".tmp", dir=str(self.out_dir)
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
                fh.write("\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self.state_path)
        finally:
            tmp_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Subprocess Execution with Live Streaming, Telemetry & 45s Graceful Pause
# ---------------------------------------------------------------------------


class BenchmarkPausedError(KeyboardInterrupt):
    """Raised when the user requests graceful Ctrl+C / SIGTERM pause."""


@dataclass
class SubprocessOutcome:
    returncode: int
    paused: bool
    elapsed_sec: float
    peak_vram_mb: float | None
    peak_ram_mb: float | None
    tail_error: str | None = None


class GracefulPauseController:
    """Captures SIGINT/SIGTERM and forwards SIGTERM cleanly to the active child."""

    def __init__(self, grace_sec: float = 45.0, pg_grace_sec: float = 10.0) -> None:
        self.grace_sec = float(grace_sec)
        self.pg_grace_sec = float(pg_grace_sec)
        self.pause_requested = threading.Event()
        self._lock = threading.Lock()
        self._active_proc: subprocess.Popen[str] | None = None
        self._forward_started = False

    def set_active(self, proc: subprocess.Popen[str] | None) -> None:
        with self._lock:
            self._active_proc = proc
            self._forward_started = False

    def handle_signal(self, signum: int, _frame: Any) -> None:
        sig_name = signal.Signals(signum).name
        if not self.pause_requested.is_set():
            self.pause_requested.set()
            sys.stdout.write(
                f"\n[PAUSE] Graceful stop requested ({sig_name}) — forwarding "
                f"SIGTERM to active RxnForge process (up to {int(self.grace_sec)} s "
                "grace window for checkpoint save to disk)...\n"
            )
            sys.stdout.flush()
            self._forward_sigterm_to_lead()
        else:
            sys.stdout.write(
                "\n[PAUSE] Second stop signal received — waiting for child exit...\n"
            )
            sys.stdout.flush()

    def _forward_sigterm_to_lead(self) -> None:
        with self._lock:
            proc = self._active_proc
            if proc is None or proc.poll() is not None or self._forward_started:
                return
            self._forward_started = True
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.send_signal(signal.SIGTERM)

    def wait_with_grace(self, proc: subprocess.Popen[str]) -> int:
        """Wait for an interrupted child with 45s lead SIGTERM -> 10s pg -> SIGKILL."""
        self._forward_sigterm_to_lead()
        deadline = time.monotonic() + self.grace_sec
        while time.monotonic() < deadline:
            rc = proc.poll()
            if rc is not None:
                return int(rc)
            time.sleep(0.25)

        sys.stdout.write(
            "[PAUSE] Lead process still active after grace window — sending "
            f"process-group SIGTERM ({int(self.pg_grace_sec)} s)...\n"
        )
        sys.stdout.flush()
        with contextlib.suppress(ProcessLookupError, OSError):
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)

        pg_deadline = time.monotonic() + self.pg_grace_sec
        while time.monotonic() < pg_deadline:
            rc = proc.poll()
            if rc is not None:
                return int(rc)
            time.sleep(0.25)

        sys.stdout.write(
            "[PAUSE] Escalating to SIGKILL on remaining child process group...\n"
        )
        sys.stdout.flush()
        with contextlib.suppress(ProcessLookupError, OSError):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        return int(proc.wait(timeout=5))


def run_monitored_subprocess(
    cmd: list[str],
    *,
    log_path: Path,
    pause_ctrl: GracefulPauseController,
    env: dict[str, str],
    cwd: Path | None = None,
    poll_interval_sec: float = 2.0,
) -> SubprocessOutcome:
    """Run one subprocess with live stdout/file tee, VRAM/RAM polling & pause hook."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    peak_vram: list[float] = []
    peak_ram: list[float] = []
    tail_lines: list[str] = []
    stop_poll = threading.Event()

    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    pause_ctrl.set_active(proc)

    def _telemetry_loop() -> None:
        while not stop_poll.is_set() and proc.poll() is None:
            vram = query_gpu_vram_used_mb()
            if vram is not None:
                peak_vram.append(vram)
            ram = _read_proc_tree_ram_mb(proc.pid)
            if ram > 0:
                peak_ram.append(ram)
            stop_poll.wait(poll_interval_sec)

    tel_thread = threading.Thread(target=_telemetry_loop, daemon=True)
    tel_thread.start()

    def _drain_stream(log_fh: Any) -> None:
        assert proc.stdout is not None
        for line in iter(proc.stdout.readline, ""):
            if not line:
                break
            sys.stdout.write(line)
            sys.stdout.flush()
            log_fh.write(line)
            log_fh.flush()
            clean = line.strip()
            if clean:
                tail_lines.append(clean)
                if len(tail_lines) > 25:
                    tail_lines.pop(0)

    try:
        with log_path.open("a", encoding="utf-8") as log_fh:
            log_fh.write(f"\n=== [{_utc_now()}] CMD: {' '.join(cmd)} ===\n")
            log_fh.flush()
            reader = threading.Thread(target=_drain_stream, args=(log_fh,), daemon=True)
            reader.start()

            while proc.poll() is None:
                if pause_ctrl.pause_requested.is_set():
                    rc = pause_ctrl.wait_with_grace(proc)
                    break
                time.sleep(0.2)
            else:
                rc = int(proc.returncode or 0)

            reader.join(timeout=5.0)
    finally:
        stop_poll.set()
        tel_thread.join(timeout=2.0)
        pause_ctrl.set_active(None)
        if proc.stdout is not None:
            with contextlib.suppress(Exception):
                proc.stdout.close()

    elapsed = round(time.monotonic() - t0, 2)
    paused = pause_ctrl.pause_requested.is_set() or rc == 130
    err_msg = None
    if rc != 0 and not paused:
        err_msg = " | ".join(tail_lines[-5:]) if tail_lines else f"Exit code {rc}"
    return SubprocessOutcome(
        returncode=int(rc),
        paused=paused,
        elapsed_sec=elapsed,
        peak_vram_mb=round(max(peak_vram), 1) if peak_vram else None,
        peak_ram_mb=round(max(peak_ram), 1) if peak_ram else None,
        tail_error=err_msg,
    )


def _merge_peak(old: float | None, new: float | None) -> float | None:
    if old is None:
        return new
    if new is None:
        return old
    return round(max(old, new), 1)


# ---------------------------------------------------------------------------
# Internal Subprocess Workers (Exp 1 Engine Redocking & Macrocycle Ablation)
# ---------------------------------------------------------------------------


def _worker_exp1_redock(
    prep_dir: Path,
    pdb_id: str,
    engine_id: str,
    out_json: Path,
    *,
    num_modes: int,
    workers: int,
    standalone_gpu_mb: int,
    mode: str = "balance",
) -> int:
    """Dock the prepared Stage 1 crystal ligand with one engine and compute RMSD."""
    s1_dir = prep_dir / "stage1_target"
    val_path = s1_dir / "stage1_validation.json"
    val = json.loads(val_path.read_text(encoding="utf-8"))
    rec_clean = s1_dir / "receptor_clean.pdb"
    rec_pdbqt = s1_dir / "receptor.pdbqt"
    ref_sdf = s1_dir / "ref_ligand_crystal.sdf"
    ref_pdbqt = s1_dir / "ref_ligand.pdbqt"
    ref_smiles = str(val.get("ref_smiles") or "")
    box_center = [float(x) for x in val["box_center"]]
    box_size = [float(x) for x in val["box_size"]]

    adapter = get_docking_engine(engine_id)
    avail = adapter.detect_availability()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    if not avail.ready:
        payload = {
            "pdb_id": pdb_id,
            "engine_id": engine_id,
            "status": "SKIPPED_UNAVAILABLE",
            "error": avail.detail,
            "score_unit": adapter.score_unit,
        }
        out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        console.print(f"[yellow]Skipping {pdb_id}/{engine_id}: {avail.detail}[/]")
        return 0

    cfg = StudioConfig.with_hardware_defaults(project_dir=prep_dir)
    cfg.num_workers = workers
    cfg.standalone_gpu_memory_mb = standalone_gpu_mb
    cfg.docking.primary_engine = engine_id  # type: ignore[assignment]

    eng_dir = s1_dir / "bench_engines" / engine_id
    eng_dir.mkdir(parents=True, exist_ok=True)

    t_prep0 = time.monotonic()
    rec_art = adapter.prepare_receptor(
        rec_clean,
        ref_sdf,
        box_center,
        box_size,
        eng_dir / "receptor",
        cfg=cfg,
        receptor_pdbqt=rec_pdbqt,
    )
    prep_sec = round(time.monotonic() - t_prep0, 3)

    t_dock0 = time.monotonic()
    res_map = adapter.dock_batch(
        [
            LigandInput(
                mol_id=f"REF_{pdb_id}",
                smiles=ref_smiles,
                sdf_path=ref_sdf,
                pdbqt_path=ref_pdbqt if ref_pdbqt.is_file() else None,
            )
        ],
        rec_art,
        eng_dir / "dock",
        mode=mode,
        num_modes=num_modes,
        workers=workers,
        cfg=cfg.docking,
        seed=42,
        ph=7.4,
        max_gpu_memory_mb=standalone_gpu_mb,
        export_poses=True,
        stage_context="stage1",
    )
    dock_sec = round(time.monotonic() - t_dock0, 3)
    dres = res_map.get(f"REF_{pdb_id}")

    ref_mol = next(
        (m for m in Chem.SDMolSupplier(str(ref_sdf), removeHs=True) if m is not None),
        None,
    )
    rmsd_a: float | None = None
    best_mode_rmsd: float | None = None
    if dres and dres.success and ref_mol is not None:
        if dres.top_pose_sdf_path and Path(dres.top_pose_sdf_path).is_file():
            pose_mol = next(
                (
                    m
                    for m in Chem.SDMolSupplier(
                        str(dres.top_pose_sdf_path), removeHs=True
                    )
                    if m is not None
                ),
                None,
            )
            if pose_mol is not None:
                rmsd_a = round(float(compute_symmetry_rmsd(ref_mol, pose_mol)), 3)
        if dres.multi_pose_sdf_path and Path(dres.multi_pose_sdf_path).is_file():
            mode_rmsds: list[float] = []
            for m in Chem.SDMolSupplier(str(dres.multi_pose_sdf_path), removeHs=True):
                if m is not None:
                    with contextlib.suppress(Exception):
                        mode_rmsds.append(float(compute_symmetry_rmsd(ref_mol, m)))
            if mode_rmsds:
                best_mode_rmsd = round(min(mode_rmsds), 3)

    pass_2a = bool(rmsd_a is not None and rmsd_a < 2.0)
    # Reproducibility provenance. --max_gpu_memory is clamped against LIVE free
    # VRAM at dock time, so the effective value differs between otherwise
    # identical runs and is a genuine source of Uni-Dock run-to-run variance; it
    # was previously not recorded anywhere. receptor_backends is copied forward
    # from Stage 1 so an Exp 1 result is self-describing about which
    # PDBFixer/Open Babel/Meeko path produced its receptor.
    effective_gpu_mb = compute_safe_gpu_memory_mb(int(standalone_gpu_mb))
    _rb = val.get("receptor_backends")
    receptor_backends = _rb if isinstance(_rb, dict) else {}
    payload = {
        "pdb_id": pdb_id,
        "target_name": TARGETS_BY_PDB[pdb_id].name,
        "ligand": TARGETS_BY_PDB[pdb_id].ligand_resname,
        "engine_id": engine_id,
        "engine_label": ENGINE_SHORT_LABELS.get(engine_id, engine_id),
        "prep_sec": prep_sec,
        "dock_sec": dock_sec,
        "requested_max_gpu_memory_mb": int(standalone_gpu_mb),
        "effective_max_gpu_memory_mb": int(effective_gpu_mb),
        "receptor_backends": receptor_backends,
        "search_mode": mode,
        "seed": 42,
        "n_modes": len(dres.modes) if dres else 0,
        "best_score": (
            round(float(dres.best_score), 3)
            if (dres and dres.best_score is not None)
            else None
        ),
        "score_unit": adapter.score_unit,
        "symmetry_rmsd_angstrom": rmsd_a,
        "best_any_mode_rmsd_angstrom": best_mode_rmsd,
        "pass_2A": pass_2a,
        "status": "PASS"
        if (dres and dres.success and pass_2a)
        else ("WARN_HIGH_RMSD" if (dres and dres.success) else "FAILED"),
        "error": None if (dres and dres.success) else (dres.error if dres else "no res"),
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    console.print(
        f"[cyan]{pdb_id}[/] / [bold]{engine_id}[/]: "
        f"score={payload['best_score']} {payload['score_unit']} | "
        f"RMSD={rmsd_a} Å | modes={payload['n_modes']} | "
        f"prep={prep_sec}s dock={dock_sec}s -> [bold]{payload['status']}[/]"
    )
    return 0 if (dres and dres.success) else 1


def _worker_meeko_ablation(
    prep_dir: Path,
    out_dir: Path,
    *,
    standalone_gpu_mb: int,
    workers: int,
) -> int:
    """Compare Meeko rigid_macrocycles=False vs True on the 7-membered ring offender."""
    from meeko import MoleculePreparation, PDBQTWriterLegacy  # type: ignore[import-untyped]

    s1_dir = prep_dir / "stage1_target"
    val = json.loads((s1_dir / "stage1_validation.json").read_text(encoding="utf-8"))
    rec_pdbqt = s1_dir / "receptor.pdbqt"
    box_center = [float(x) for x in val["box_center"]]
    box_size = [float(x) for x in val["box_size"]]

    out_dir.mkdir(parents=True, exist_ok=True)
    mol_3d, _ = prepare_ligand_3d_mol(MACROCYCLE_OFFENDER_SMILES, seed=42, ph=7.4)
    if mol_3d is None:
        raise RuntimeError("Failed to prepare 3D conformer for macrocycle offender.")

    rows: list[dict[str, Any]] = []
    for rigid_flag in (False, True):
        label = "rigid_macrocycles_true" if rigid_flag else "rigid_macrocycles_false"
        sub = out_dir / label
        sub.mkdir(parents=True, exist_ok=True)
        pdbqt_p = sub / f"{label}.pdbqt"

        prep = MoleculePreparation(rigid_macrocycles=rigid_flag)
        setups = prep.prepare(mol_3d)
        pdbqt_str, is_ok, err = PDBQTWriterLegacy.write_string(setups[0])
        if not is_ok or not pdbqt_str:
            rows.append(
                {
                    "setting": f"rigid_macrocycles={rigid_flag}",
                    "rigid_macrocycles": rigid_flag,
                    "meeko_ok": False,
                    "error": str(err),
                }
            )
            continue
        pdbqt_p.write_text(pdbqt_str, encoding="utf-8")

        cg0_count = 0
        g0_count = 0
        total_atoms = 0
        for line in pdbqt_str.splitlines():
            if line.startswith(("ATOM", "HETATM")):
                total_atoms += 1
                toks = line.split()
                atom_type = toks[-1] if toks else ""
                if atom_type == "CG0" or "CG0" in line[12:16]:
                    cg0_count += 1
                elif atom_type == "G0" or line[12:16].strip().startswith("G0"):
                    g0_count += 1

        t0 = time.monotonic()
        dock_res = run_unidock_batch(
            receptor_pdbqt=rec_pdbqt,
            ligand_pdbqts={label: pdbqt_p},
            box_center=box_center,
            box_size=box_size,
            out_dir=sub / "dock",
            scoring="vina",
            search_mode="balance",
            num_modes=9,
            max_gpu_memory_mb=standalone_gpu_mb,
            seed=42,
            cpu=workers,
        )
        dock_sec = round(time.monotonic() - t0, 3)
        raw_score = dock_res.scores_kcal.get(label)
        out_pdbqt = dock_res.output_pdbqts.get(label)
        poses = parse_unidock_pdbqt(out_pdbqt) if out_pdbqt else []
        artifact = bool(
            raw_score is not None and (raw_score < -25.0 or not math.isfinite(raw_score))
        )
        rows.append(
            {
                "setting": f"rigid_macrocycles={rigid_flag}",
                "rigid_macrocycles": rigid_flag,
                "meeko_ok": True,
                "pdbqt_atoms": total_atoms,
                "cg0_pseudoatoms": cg0_count,
                "g0_pseudoatoms": g0_count,
                "glue_pseudoatoms_total": cg0_count + g0_count,
                "vina_score_kcal": (
                    round(float(raw_score), 3) if raw_score is not None else None
                ),
                "n_modes": len(poses),
                "dock_sec": dock_sec,
                "unphysical_artifact": artifact,
            }
        )

    result = {
        "smiles": MACROCYCLE_OFFENDER_SMILES,
        "target_pdb": "1KE6",
        "rows": rows,
    }
    out_json = out_dir / "ablation_result.json"
    out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for r in rows:
        console.print(
            f"[magenta]Meeko Ablation[/] {r['setting']}: "
            f"CG0={r.get('cg0_pseudoatoms')}, G0={r.get('g0_pseudoatoms')}, "
            f"Vina={r.get('vina_score_kcal')} kcal/mol, "
            f"artifact={r.get('unphysical_artifact')}"
        )
    return 0


# ---------------------------------------------------------------------------
# Campaign Config Builders & exFAT-Safe Shared Stage 2 Linking
# ---------------------------------------------------------------------------


def _configure_stage1_target(cfg: StudioConfig, tgt: PublicTarget) -> None:
    cfg.stage1.input_mode = "pdb_id"
    cfg.stage1.pdb_id = tgt.pdb_id
    cfg.stage1.selected_chains = [tgt.chain_id]
    cfg.stage1.ref_ligand_resname = tgt.ligand_resname
    cfg.stage1.ref_ligand_chain = tgt.chain_id
    cfg.stage1.ph = 7.4
    cfg.stage1.redock_search_mode = "balance"
    cfg.stage1.redock_num_modes = 9


def _link_shared_stage2_into_campaign(
    shared_stage2_project: Path,
    campaign_dir: Path,
    cfg: StudioConfig,
) -> Path:
    """Attach prebuilt shared Stage 2 env without symlinks (100% exFAT-safe)."""
    shared_state = PipelineState.load(shared_stage2_project)
    s2_rec = shared_state.get_stage(2)
    env_dir_raw = s2_rec.artifacts.get("env_dir")
    if not env_dir_raw or not (Path(env_dir_raw) / "signature.json").is_file():
        raise FileNotFoundError(
            f"Shared Stage 2 environment not ready under {shared_stage2_project}. "
            "Run shared_stage2_env first."
        )
    shared_env_dir = Path(env_dir_raw).resolve()
    shared_specs_path = shared_stage2_project / "stage2_env" / "chemical_space_specs.json"
    local_s2_dir = campaign_dir / "stage2_env"
    local_s2_dir.mkdir(parents=True, exist_ok=True)
    local_specs_path = local_s2_dir / "chemical_space_specs.json"
    specs_dict: dict[str, Any] = {}
    if shared_specs_path.is_file():
        shutil.copyfile(shared_specs_path, local_specs_path)
        specs_dict = json.loads(local_specs_path.read_text(encoding="utf-8"))

    cfg.stage2.env_dir = str(shared_env_dir)
    cfg.save_yaml()

    camp_state = PipelineState.load(campaign_dir)
    camp_state.mark_completed(
        2,
        artifacts={
            "env_dir": str(shared_env_dir),
            "chemical_space_specs_json": str(local_specs_path.resolve()),
            "specs": specs_dict,
            "shared_from": str(shared_stage2_project.resolve()),
        },
        summary=dict(s2_rec.summary) or {"SharedEnv": shared_env_dir.name},
    )
    return shared_env_dir


def _build_campaign_config(
    spec: CampaignSpec,
    campaign_dir: Path,
    catalog_path: Path,
    *,
    steps: int,
    samples: int,
    gpu_mb: int,
    standalone_gpu_mb: int,
    workers: int,
    smoke_mode: bool = False,
) -> StudioConfig:
    """Create or refresh a campaign StudioConfig while preserving Stage 2 env_dir."""
    existing = campaign_dir / "run_config.yaml"
    if existing.is_file():
        cfg = StudioConfig.load_yaml(existing)
        cfg.project_dir = str(campaign_dir.resolve())
        cfg.max_gpu_memory_mb = int(gpu_mb)
        cfg.standalone_gpu_memory_mb = int(standalone_gpu_mb)
        cfg.num_workers = int(workers)
        cfg.stage3.num_steps = int(steps)
        cfg.stage3.resume_from_checkpoint = True
        cfg.save_yaml()
        return cfg

    hw = detect_hardware()
    cfg = StudioConfig.with_hardware_defaults(project_dir=campaign_dir, hw=hw)
    cfg.project_dir = str(campaign_dir.resolve())
    cfg.num_workers = int(workers)
    cfg.max_gpu_memory_mb = int(gpu_mb)
    cfg.standalone_gpu_memory_mb = int(standalone_gpu_mb)
    cfg.seed = 42
    cfg.protonate_ligands = True
    cfg.ligand_ph = 7.4

    cfg.docking.primary_engine = spec.primary_engine  # type: ignore[assignment]
    _configure_stage1_target(cfg, TARGETS_BY_PDB[spec.pdb_id])

    cfg.stage2.block_smi_path = str(catalog_path.resolve())
    cfg.stage2.template_set = "explore"
    cfg.stage2.max_reactions = 2
    cfg.stage2.max_synthons = 3

    cfg.stage3.num_steps = int(steps)
    cfg.stage3.batch_size = 4 if smoke_mode else 32
    cfg.stage3.num_replay = 4 if smoke_mode else 32
    cfg.stage3.checkpoint_every = 2 if smoke_mode else 50
    cfg.stage3.resume_from_checkpoint = True
    cfg.stage3.log_every = 1 if smoke_mode else 10
    cfg.stage3.search_mode = "fast" if smoke_mode else "balance"
    cfg.stage3.vina_min_kcal = float(spec.reward_min)
    cfg.stage3.vina_max_kcal = float(spec.reward_max)
    cfg.stage3.mode_docking_threshold_kcal = float(spec.mode_threshold)
    cfg.stage3.num_samples = int(samples)
    cfg.stage3.sample_batch_size = 16 if smoke_mode else 64
    cfg.stage3.trainer_num_workers = 1

    cfg.stage4.use_pains = True
    cfg.stage4.use_brenk = True
    cfg.stage4.use_nih = not smoke_mode
    cfg.stage4.min_qed = 0.25 if smoke_mode else 0.50
    cfg.stage4.min_ligand_efficiency = 0.10 if smoke_mode else 0.25
    cfg.stage4.max_lipinski_violations = 1
    cfg.stage4.apply_veber = True
    cfg.stage4.cluster_tanimoto_cutoff = 0.50
    cfg.stage4.novelty_source_mode = "skip" if smoke_mode else "auto"
    cfg.stage4.novelty_mode = "flag" if smoke_mode else "filter"
    cfg.stage4.max_known_tanimoto = 0.45
    cfg.stage4.top_n_candidates = 6 if smoke_mode else 30
    cfg.stage4.run_aizynthfinder = not smoke_mode

    ready_engines = [av.engine_id for av in list_docking_engines() if av.ready]
    if smoke_mode:
        cfg.stage5.consensus_engines = ["unidock_vina", "unidock_vinardo"]
        cfg.stage5.redock_search_mode = "balance"
        cfg.stage5.redock_num_modes = 3
        cfg.stage5.run_gnina = False
    else:
        cfg.stage5.consensus_engines = [
            e for e in ALL_FIVE_ENGINES if e in ready_engines
        ] or ["unidock_vina", "unidock_vinardo"]
        cfg.stage5.redock_search_mode = "detail"
        cfg.stage5.redock_num_modes = 9
        cfg.stage5.run_gnina = True
    cfg.stage5.run_posebusters = True
    cfg.stage5.interaction_backend = "plip"
    cfg.stage5.num_top_leads = 3

    cfg.save_yaml()
    return cfg


# ---------------------------------------------------------------------------
# Exp 4: Aggregation Tables (CSV / MD / LaTeX) & Publication Figures
# ---------------------------------------------------------------------------


def _write_table_trio(
    df: pd.DataFrame,
    out_dir: Path,
    stem: str,
    *,
    title: str,
    latex_label: str,
) -> dict[str, str]:
    """Write a DataFrame to .csv, .md, and booktabs .tex files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_p = out_dir / f"{stem}.csv"
    md_p = out_dir / f"{stem}.md"
    tex_p = out_dir / f"{stem}.tex"

    df.to_csv(csv_p, index=False)

    # Markdown table
    cols = list(df.columns)
    md_lines = [f"# {title}\n", "| " + " | ".join(cols) + " |"]
    md_lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
    for _, row in df.iterrows():
        vals = [
            "—" if pd.isna(row[c]) or str(row[c]) == "" else str(row[c]) for c in cols
        ]
        md_lines.append("| " + " | ".join(vals) + " |")
    md_p.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Clean LaTeX booktabs table
    def _esc(val: Any) -> str:
        s = "--" if (pd.isna(val) or str(val) == "") else str(val)
        for ch, rep in (
            ("\\", r"\textbackslash{}"),
            ("&", r"\&"),
            ("%", r"\%"),
            ("_", r"\_"),
            ("#", r"\#"),
            ("Å", r"\AA"),
        ):
            s = s.replace(ch, rep)
        return s

    col_fmt = "l" + "r" * max(0, len(cols) - 1)
    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{_esc(title)}}}",
        f"\\label{{{latex_label}}}",
        f"\\begin{{tabular}}{{{col_fmt}}}",
        r"\toprule",
        " & ".join(f"\\textbf{{{_esc(c)}}}" for c in cols) + r" \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        tex_lines.append(" & ".join(_esc(row[c]) for c in cols) + r" \\")
    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    tex_p.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    return {"csv": str(csv_p), "md": str(md_p), "tex": str(tex_p)}


def _safe_read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _extract_murcko_scaffolds(smiles_list: list[str]) -> set[str]:
    scaffolds: set[str] = set()
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        with contextlib.suppress(Exception):
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
            if scaf:
                scaffolds.add(scaf)
    return scaffolds


def _apply_bench_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _render_bench_fig1(df1: pd.DataFrame, out_dir: Path) -> dict[str, str]:
    """Render bench_fig1_5engine_redocking (RMSD with 2.0 Å line + Runtime panel)."""
    _apply_bench_pub_style()
    palette = {
        "unidock_vina": "#0F766E",
        "unidock_vinardo": "#2563EB",
        "unidock_ad4": "#7C3AED",
        "plants_chemplp": "#D97706",
        "openeye_fred": "#DC2626",
    }
    targets = [t.pdb_id for t in PUBLIC_TARGETS]
    engines = list(ALL_FIVE_ENGINES)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8), dpi=300)
    x = np.arange(len(targets))
    w = 0.15

    for idx, eid in enumerate(engines):
        offset = (idx - (len(engines) - 1) / 2.0) * w
        rmsd_vals: list[float] = []
        time_vals: list[float] = []
        for pdb in targets:
            sub = df1[(df1["pdb_id"] == pdb) & (df1["engine_id"] == eid)]
            if not sub.empty and pd.notna(sub.iloc[0]["symmetry_rmsd_angstrom"]):
                rmsd_vals.append(float(sub.iloc[0]["symmetry_rmsd_angstrom"]))
            else:
                rmsd_vals.append(np.nan)
            if not sub.empty and pd.notna(sub.iloc[0]["dock_sec"]):
                time_vals.append(float(sub.iloc[0]["dock_sec"]))
            else:
                time_vals.append(np.nan)

        label = ENGINE_SHORT_LABELS[eid]
        bars1 = ax1.bar(
            x + offset,
            [0.0 if np.isnan(v) else v for v in rmsd_vals],
            width=w * 0.92,
            color=palette[eid],
            alpha=0.90,
            label=label,
            edgecolor="#1E293B",
            linewidth=0.4,
        )
        for b, v in zip(bars1, rmsd_vals, strict=True):
            if not np.isnan(v):
                ax1.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 0.06,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    rotation=90,
                )

        ax2.bar(
            x + offset,
            [0.0 if np.isnan(v) else v for v in time_vals],
            width=w * 0.92,
            color=palette[eid],
            alpha=0.90,
            label=label,
            edgecolor="#1E293B",
            linewidth=0.4,
        )

    ax1.axhline(2.0, color="#DC2626", linestyle="--", linewidth=1.3, label="2.0 Å PASS")
    ax1.axhspan(0.0, 2.0, color="#10B981", alpha=0.08, zorder=0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{t.pdb_id}\n({t.name})" for t in PUBLIC_TARGETS], fontsize=8.5)
    ax1.set_ylabel("Symmetry-Corrected Heavy-Atom RMSD (Å)")
    ax1.set_title("A. Co-Crystal Redocking Accuracy (5 Targets × 5 Engines)")
    valid_rmsds = df1["symmetry_rmsd_angstrom"].dropna()
    ax1.set_ylim(
        0, max(3.2, float(valid_rmsds.max()) * 1.25) if len(valid_rmsds) else 3.2
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{t.pdb_id}\n({t.name})" for t in PUBLIC_TARGETS], fontsize=8.5)
    ax2.set_ylabel("Docking Wall-Clock Time (s)")
    ax2.set_title("B. Per-Target Redocking Runtime (9 Modes, Balance)")
    valid_times = df1["dock_sec"].dropna()
    if len(valid_times) and float(valid_times.max()) > 0:
        ax2.set_ylim(0, float(valid_times.max()) * 1.2)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=6,
        frameon=False,
        fontsize=8.2,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))

    paths: dict[str, str] = {}
    for ext, dpi in (("png", 600), ("svg", None), ("pdf", None)):
        p = out_dir / f"bench_fig1_5engine_redocking.{ext}"
        fig.savefig(p, dpi=dpi)
        paths[ext] = str(p)
    plt.close(fig)
    return paths


def _render_bench_fig2(
    oracle_dfs: dict[str, pd.DataFrame],
    oracle_scaffolds: dict[str, set[str]],
    out_dir: Path,
) -> dict[str, str]:
    """Scale-safe faceted 6-engine distributions, Spearman heatmap & Murcko overlap."""
    _apply_bench_pub_style()
    fig = plt.figure(figsize=(14.0, 8.2), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], width_ratios=[1.2, 1.0])

    # Top block: 2x3 scale-safe faceted mini-axes (one per scoring engine)
    gs_top = gs[0, :].subgridspec(2, 3, hspace=0.48, wspace=0.28)
    oracle_order = [
        ("exp3_1ke6_oracle_vina", "Vina Oracle", "#0F766E"),
        ("exp3_1ke6_oracle_vinardo", "Vinardo Oracle", "#2563EB"),
        ("exp3_1ke6_oracle_ad4", "AD4 Oracle", "#7C3AED"),
    ]
    metric_specs = [
        ("vina_kcal", "Uni-Dock Vina (kcal/mol)"),
        ("vinardo_kcal", "Uni-Dock Vinardo (kcal/mol)"),
        ("unidock_ad4_score", "Uni-Dock AD4 (kcal/mol)"),
        ("plants_chemplp_score", "PLANTS CHEMPLP (score)"),
        ("openeye_fred_score", "OpenEye FRED (Chemgauss4)"),
        ("gnina_cnn_affinity", "GNINA CNNaffinity (pKd)"),
    ]

    for m_idx, (col_name, axis_title) in enumerate(metric_specs):
        ax = fig.add_subplot(gs_top[m_idx // 3, m_idx % 3])
        box_data: list[list[float]] = []
        box_labels: list[str] = []
        box_colors: list[str] = []
        for tid, olabel, ocolor in oracle_order:
            odf = oracle_dfs.get(tid)
            if odf is not None and col_name in odf.columns:
                vals = pd.to_numeric(odf[col_name], errors="coerce").dropna().tolist()
            else:
                vals = []
            box_data.append(vals)
            box_labels.append(olabel.replace(" Oracle", ""))
            box_colors.append(ocolor)

        has_any = any(len(v) > 0 for v in box_data)
        if has_any:
            all_vals = [x for sub_v in box_data for x in sub_v]
            y_lo = float(min(all_vals))
            y_hi = float(max(all_vals))
            y_span = max(y_hi - y_lo, 0.5)
            positions = list(range(1, len(box_data) + 1))
            for pos, vals, col in zip(positions, box_data, box_colors, strict=True):
                if vals:
                    bp = ax.boxplot(
                        [vals],
                        positions=[pos],
                        widths=0.52,
                        patch_artist=True,
                        manage_ticks=False,
                    )
                    for patch in bp["boxes"]:
                        patch.set_facecolor(col)
                        patch.set_alpha(0.65)
                    for med in bp["medians"]:
                        med.set_color("#0F172A")
                        med.set_linewidth(1.5)
                    y_label = float(max(vals)) + 0.045 * y_span
                    ax.text(
                        pos,
                        y_label,
                        f"{np.median(vals):.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=6.9,
                        fontweight="bold",
                        color="#0F172A",
                        bbox={
                            "boxstyle": "round,pad=0.14",
                            "facecolor": "#FFFFFF",
                            "edgecolor": col,
                            "linewidth": 0.75,
                            "alpha": 0.95,
                        },
                        zorder=5,
                    )
            ax.set_ylim(y_lo - 0.07 * y_span, y_hi + 0.25 * y_span)
            ax.set_xticks(positions)
            ax.set_xticklabels(box_labels, fontsize=8.0)
        else:
            ax.text(
                0.5,
                0.5,
                "PENDING",
                ha="center",
                va="center",
                transform=ax.transAxes,
                color="#64748B",
                fontsize=9.5,
                fontweight="bold",
            )
            ax.set_xticks([])
        ax.set_title(axis_title, fontsize=8.8)

    fig.text(
        0.015,
        0.975,
        "A. Orthogonal Cross-Docking Score Distributions (Independent Engine Scales)",
        fontsize=10.5,
        fontweight="bold",
    )

    # Bottom-left: Pairwise Spearman rank-correlation matrix across pooled Exp3 leads
    ax_corr = fig.add_subplot(gs[1, 0])
    pooled_frames = [df for df in oracle_dfs.values() if df is not None and not df.empty]
    pooled = (
        pd.concat(pooled_frames, ignore_index=True) if pooled_frames else pd.DataFrame()
    )
    corr_cols = [
        (c, lbl.split(" (")[0].replace("Uni-Dock ", ""))
        for c, lbl in metric_specs
        if c in pooled.columns
        and pd.to_numeric(pooled[c], errors="coerce").notna().sum() >= 3
    ]
    if len(corr_cols) >= 2:
        n_c = len(corr_cols)
        mat = np.full((n_c, n_c), np.nan)
        for i in range(n_c):
            for j in range(n_c):
                if i == j:
                    mat[i, j] = 1.0
                else:
                    ci = pd.to_numeric(pooled[corr_cols[i][0]], errors="coerce")
                    cj = pd.to_numeric(pooled[corr_cols[j][0]], errors="coerce")
                    mask = ci.notna() & cj.notna()
                    if int(mask.sum()) >= 3:
                        # Invert GNINA (higher=better) so positive rho = agreement
                        si = (
                            -ci[mask]
                            if corr_cols[i][0] == "gnina_cnn_affinity"
                            else ci[mask]
                        )
                        sj = (
                            -cj[mask]
                            if corr_cols[j][0] == "gnina_cnn_affinity"
                            else cj[mask]
                        )
                        rho, _ = spearmanr(si, sj)
                        mat[i, j] = float(rho) if np.isfinite(rho) else np.nan
        im = ax_corr.imshow(mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
        # Make the GNINA sign inversion visible ON THE PLOT, not just in code:
        # CNNaffinity is higher-is-better, so it is negated before Spearman to put
        # every metric on a lower-is-better scale and make positive rho mean
        # agreement. An un-annotated axis label would imply the raw metric.
        axis_labels = [
            f"−{lbl} (inv.)" if col == "gnina_cnn_affinity" else lbl
            for col, lbl in corr_cols
        ]
        ax_corr.set_xticks(range(n_c))
        ax_corr.set_yticks(range(n_c))
        ax_corr.set_xticklabels(axis_labels, rotation=30, ha="right", fontsize=8)
        ax_corr.set_yticklabels(axis_labels, fontsize=8)
        for i in range(n_c):
            for j in range(n_c):
                if not np.isnan(mat[i, j]):
                    ax_corr.text(
                        j,
                        i,
                        f"{mat[i, j]:.2f}",
                        ha="center",
                        va="center",
                        fontsize=7.5,
                        color="white" if abs(mat[i, j]) > 0.55 else "#0F172A",
                    )
        fig.colorbar(im, ax=ax_corr, fraction=0.046, pad=0.04, label="Spearman ρ")
    else:
        ax_corr.text(
            0.5,
            0.5,
            "PENDING (need >=2 engines & >=3 molecules)",
            ha="center",
            va="center",
            transform=ax_corr.transAxes,
            color="#64748B",
        )
        ax_corr.set_xticks([])
        ax_corr.set_yticks([])
    ax_corr.set_title(
        "B. Cross-Engine Spearman Rank Agreement (Pooled Leads)\n"
        "GNINA CNNaffinity sign-inverted (−) to a lower-is-better scale; "
        "ρ > 0 = agreement",
        fontsize=9.0,
    )

    # Bottom-right: Murcko scaffold uniqueness & pairwise overlap breakdown
    ax_scaf = fig.add_subplot(gs[1, 1])
    s_vina = oracle_scaffolds.get("exp3_1ke6_oracle_vina", set())
    s_vin = oracle_scaffolds.get("exp3_1ke6_oracle_vinardo", set())
    s_ad4 = oracle_scaffolds.get("exp3_1ke6_oracle_ad4", set())
    if s_vina or s_vin or s_ad4:
        cats = [
            "Vina\nOnly",
            "Vinardo\nOnly",
            "AD4\nOnly",
            "Vina ∩\nVinardo",
            "Vina ∩\nAD4",
            "Vinardo ∩\nAD4",
            "All 3\nShared",
        ]
        counts = [
            len(s_vina - s_vin - s_ad4),
            len(s_vin - s_vina - s_ad4),
            len(s_ad4 - s_vina - s_vin),
            len((s_vina & s_vin) - s_ad4),
            len((s_vina & s_ad4) - s_vin),
            len((s_vin & s_ad4) - s_vina),
            len(s_vina & s_vin & s_ad4),
        ]
        colors = [
            "#0F766E",
            "#2563EB",
            "#7C3AED",
            "#0EA5E9",
            "#8B5CF6",
            "#6366F1",
            "#F59E0B",
        ]
        bars = ax_scaf.bar(
            range(len(cats)), counts, color=colors, edgecolor="#1E293B", linewidth=0.5
        )
        for b, c in zip(bars, counts, strict=True):
            ax_scaf.text(
                b.get_x() + b.get_width() / 2.0,
                c + 0.15,
                str(c),
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
            )
        ax_scaf.set_xticks(range(len(cats)))
        ax_scaf.set_xticklabels(cats, fontsize=7.5)
        ax_scaf.set_ylabel("Unique Bemis–Murcko Scaffolds")
        ax_scaf.set_ylim(0, max(3, max(counts) * 1.25))
    else:
        ax_scaf.text(
            0.5,
            0.5,
            "PENDING",
            ha="center",
            va="center",
            transform=ax_scaf.transAxes,
            color="#64748B",
        )
        ax_scaf.set_xticks([])
    ax_scaf.set_title("C. Bemis–Murcko Scaffold Partition Across Oracles")

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    paths: dict[str, str] = {}
    for ext, dpi in (("png", 600), ("svg", None), ("pdf", None)):
        p = out_dir / f"bench_fig2_oracle_cross_docking.{ext}"
        fig.savefig(p, dpi=dpi)
        paths[ext] = str(p)
    plt.close(fig)
    return paths


def _summarize_campaign_dir(
    spec: CampaignSpec,
    camp_dir: Path,
    state_rec: TaskRecord | None,
) -> tuple[dict[str, Any], pd.DataFrame | None, set[str]]:
    """Extract Stage 1-5 quantitative metrics from a campaign directory."""
    status = state_rec.status if state_rec else "pending"
    val = _safe_read_json(camp_dir / "stage1_target" / "stage1_validation.json")
    s4_nov = _safe_read_json(camp_dir / "stage4_filter" / "stage4_novelty_summary.json")
    metrics_csv = camp_dir / "stage3_train" / "training_metrics.csv"
    funnel_csv = camp_dir / "stage4_filter" / "funnel_attrition.csv"
    cons_csv = camp_dir / "stage5_redock" / "consensus_docking.csv"

    steps_done: int | None = None
    top10_train: float | None = None
    diverse_modes: int | None = None
    if metrics_csv.is_file() and metrics_csv.stat().st_size > 0:
        with contextlib.suppress(Exception):
            mdf = pd.read_csv(metrics_csv)
            if not mdf.empty:
                steps_done = int(mdf["step"].iloc[-1])
                top10_train = round(float(mdf["top10_docking"].iloc[-1]), 3)
                diverse_modes = int(mdf["diverse_modes"].iloc[-1])

    raw_samples: int | None = None
    if funnel_csv.is_file():
        with contextlib.suppress(Exception):
            fdf = pd.read_csv(funnel_csv)
            if not fdf.empty:
                raw_samples = int(fdf["surviving"].iloc[0])

    lead_df: pd.DataFrame | None = None
    scaffolds: set[str] = set()
    n_final: int | None = None
    pb_pass_pct: float | None = None
    az_solve_pct: float | None = None
    novel_pct: float | None = None
    pb_evaluated_n: int = 0
    az_evaluated_n: int = 0
    novel_evaluated_n: int = 0
    best_vina: float | None = None
    best_vinardo: float | None = None
    best_ad4: float | None = None
    best_plants: float | None = None
    best_fred: float | None = None
    best_gnina_aff: float | None = None
    mean_qed: float | None = None
    mean_sa: float | None = None

    if cons_csv.is_file():
        with contextlib.suppress(Exception):
            cdf = pd.read_csv(cons_csv)
            if "is_reference" in cdf.columns:
                lead_df = cdf[cdf["is_reference"] != True].copy()  # noqa: E712
            else:
                lead_df = cdf.copy()
            if lead_df is not None and not lead_df.empty:
                n_final = len(lead_df)
                if "canon_smiles" in lead_df.columns:
                    scaffolds = _extract_murcko_scaffolds(
                        lead_df["canon_smiles"].dropna().astype(str).tolist()
                    )
                # Each percentage below is computed over the leads for which the
                # check actually produced a verdict, which is NOT necessarily
                # every generated lead: PoseBusters returns None for a missing
                # pose file or an internal error, AiZynthFinder returns None when
                # the CLI is absent or times out, and novelty is None when it was
                # never verified. The evaluated denominator is therefore reported
                # alongside every percentage instead of being left implicit.
                if "posebusters_pass" in lead_df.columns:
                    pb_s = lead_df["posebusters_pass"].dropna()
                    pb_evaluated_n = int(len(pb_s))
                    if pb_evaluated_n:
                        pb_pass_pct = round(100.0 * float(pb_s.astype(bool).mean()), 1)
                if "aizynth_solved" in lead_df.columns:
                    az_s = lead_df["aizynth_solved"].dropna()
                    az_evaluated_n = int(len(az_s))
                    if az_evaluated_n:
                        az_solve_pct = round(100.0 * float(az_s.astype(bool).mean()), 1)
                if "is_novel" in lead_df.columns:
                    nv_s = lead_df["is_novel"].dropna()
                    novel_evaluated_n = int(len(nv_s))
                    if novel_evaluated_n:
                        novel_pct = round(100.0 * float(nv_s.astype(bool).mean()), 1)

                def _min_col(col: str) -> float | None:
                    if col not in lead_df.columns:
                        return None
                    s = pd.to_numeric(lead_df[col], errors="coerce").dropna()
                    return round(float(s.min()), 3) if len(s) else None

                def _max_col(col: str) -> float | None:
                    if col not in lead_df.columns:
                        return None
                    s = pd.to_numeric(lead_df[col], errors="coerce").dropna()
                    return round(float(s.max()), 3) if len(s) else None

                def _mean_col(col: str) -> float | None:
                    if col not in lead_df.columns:
                        return None
                    s = pd.to_numeric(lead_df[col], errors="coerce").dropna()
                    return round(float(s.mean()), 3) if len(s) else None

                best_vina = _min_col("vina_kcal")
                best_vinardo = _min_col("vinardo_kcal")
                best_ad4 = _min_col("unidock_ad4_score")
                best_plants = _min_col("plants_chemplp_score")
                best_fred = _min_col("openeye_fred_score")
                best_gnina_aff = _max_col("gnina_cnn_affinity")
                mean_qed = _mean_col("qed")
                mean_sa = _mean_col("sa_score")

    chembl_actives: int | None = None
    for key in ("unique_known_actives", "total_unique_actives"):
        raw_act = s4_nov.get(key)
        if raw_act is not None:
            with contextlib.suppress(TypeError, ValueError):
                val_act = int(raw_act)
                if val_act > 0:
                    chembl_actives = val_act
                    break
    if chembl_actives is None:
        meta_p = camp_dir / "stage4_filter" / "chembl_known_actives.meta.json"
        if meta_p.is_file():
            meta_d = _safe_read_json(meta_p)
            with contextlib.suppress(TypeError, ValueError):
                val_act = int(meta_d.get("unique_count") or 0)
                if val_act > 0:
                    chembl_actives = val_act
    if chembl_actives is None:
        smi_p = camp_dir / "stage4_filter" / "chembl_known_actives.smi"
        if smi_p.is_file():
            with contextlib.suppress(OSError):
                n_lines = sum(
                    1
                    for ln in smi_p.read_text(
                        encoding="utf-8", errors="ignore"
                    ).splitlines()
                    if ln.strip()
                )
                if n_lines > 0:
                    chembl_actives = n_lines

    # ------------------------------------------------------------------
    # Novelty gating & ChEMBL cap transparency.
    #
    # Stage 4 marks every candidate is_novel=None when it retrieved zero known
    # actives, so novel_pct is already None for runs produced by RxnForge >=
    # 1.0.2. Campaigns written by 1.0.1 recorded is_novel=True in that case,
    # which an unguarded mean turns into a confident "100.0% novel" for a check
    # that never ran. Gate explicitly on the reference-set size so both old and
    # new campaign directories report '—' rather than a fabricated 100%.
    # ------------------------------------------------------------------
    novelty_verified = s4_nov.get("novelty_verified")
    if novelty_verified is None:
        # Backward compatibility with v1.0.1 campaign directories.
        novelty_verified = bool(chembl_actives)
    if not novelty_verified or not chembl_actives:
        novel_pct = None
        novel_evaluated_n = 0

    chembl_truncated: bool | None = None
    chembl_cap: int | None = None
    chembl_total_available: int | None = None
    for src in (
        s4_nov,
        _safe_read_json(
            camp_dir / "stage4_filter" / "chembl_known_actives.meta.json"
        ),
    ):
        if chembl_truncated is None and "truncated" in src:
            chembl_truncated = bool(src.get("truncated"))
        if chembl_cap is None and src.get("max_molecules_cap") is not None:
            with contextlib.suppress(TypeError, ValueError):
                chembl_cap = int(src["max_molecules_cap"])
        if (
            chembl_total_available is None
            and src.get("total_records_available") is not None
        ):
            with contextlib.suppress(TypeError, ValueError):
                chembl_total_available = int(src["total_records_available"])
    if chembl_truncated is None and chembl_cap is not None and chembl_actives:
        # Older metadata without an explicit flag: sitting exactly on the cap is
        # itself evidence of truncation.
        chembl_truncated = chembl_actives >= chembl_cap

    row = {
        "campaign": spec.task_id,
        "pdb_id": spec.pdb_id,
        "target": TARGETS_BY_PDB[spec.pdb_id].name,
        "oracle": spec.primary_engine,
        "status": status.upper(),
        "stage1_rmsd_A": val.get("rmsd_angstrom"),
        "steps_completed": steps_done,
        "top10_train_score": top10_train,
        "diverse_modes": diverse_modes,
        "sampled_molecules": raw_samples,
        "final_leads_n": n_final,
        "unique_scaffolds": len(scaffolds) if lead_df is not None else None,
        "novel_pct": novel_pct,
        "novel_evaluated_n": novel_evaluated_n,
        "chembl_actives": chembl_actives,
        "chembl_actives_truncated": chembl_truncated,
        "chembl_actives_cap": chembl_cap,
        "chembl_actives_total_available": chembl_total_available,
        "aizynth_solved_pct": az_solve_pct,
        "aizynth_evaluated_n": az_evaluated_n,
        "posebusters_pass_pct": pb_pass_pct,
        "posebusters_evaluated_n": pb_evaluated_n,
        "mean_qed": mean_qed,
        "mean_sa": mean_sa,
        "best_vina_kcal": best_vina,
        "best_vinardo_kcal": best_vinardo,
        "best_ad4_kcal": best_ad4,
        "best_plants_score": best_plants,
        "best_fred_score": best_fred,
        "best_gnina_cnnaff": best_gnina_aff,
        "elapsed_min": (
            round(state_rec.elapsed_sec / 60.0, 2)
            if (state_rec and state_rec.elapsed_sec > 0)
            else None
        ),
    }
    return row, lead_df, scaffolds


def run_exp4_aggregation(
    out_dir: Path,
    state: BenchmarkState,
    *,
    catalog_path: Path | None = None,
    exp4_start_monotonic: float | None = None,
) -> dict[str, Any]:
    """Aggregate all completed/partial results into tables, figures & summary report."""
    t_agg0 = (
        exp4_start_monotonic if exp4_start_monotonic is not None else time.monotonic()
    )
    summary_dir = out_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    # Table 1: 5 targets x 5 engines redocking
    t1_rows: list[dict[str, Any]] = []
    for tgt in PUBLIC_TARGETS:
        for eid in ALL_FIVE_ENGINES:
            tid = f"exp1_{tgt.pdb_id.lower()}_{eid}"
            res_p = (
                out_dir
                / "exp1_redocking"
                / tgt.pdb_id
                / "stage1_target"
                / "bench_engines"
                / eid
                / "result.json"
            )
            data = _safe_read_json(res_p)
            rec = state.tasks.get(tid)
            if data:
                t1_rows.append(
                    {
                        "pdb_id": tgt.pdb_id,
                        "target": tgt.name,
                        "ligand": tgt.ligand_resname,
                        "engine_id": eid,
                        "engine": ENGINE_SHORT_LABELS[eid],
                        "prep_sec": data.get("prep_sec"),
                        "dock_sec": data.get("dock_sec"),
                        "n_modes": data.get("n_modes"),
                        "best_score": data.get("best_score"),
                        "score_unit": data.get("score_unit"),
                        "symmetry_rmsd_angstrom": data.get("symmetry_rmsd_angstrom"),
                        "pass_2A": data.get("pass_2A"),
                        "peak_vram_mb": rec.peak_vram_mb if rec else None,
                        "status": data.get("status", "COMPLETED"),
                    }
                )
            else:
                t1_rows.append(
                    {
                        "pdb_id": tgt.pdb_id,
                        "target": tgt.name,
                        "ligand": tgt.ligand_resname,
                        "engine_id": eid,
                        "engine": ENGINE_SHORT_LABELS[eid],
                        "prep_sec": None,
                        "dock_sec": None,
                        "n_modes": None,
                        "best_score": None,
                        "score_unit": None,
                        "symmetry_rmsd_angstrom": None,
                        "pass_2A": None,
                        "peak_vram_mb": rec.peak_vram_mb if rec else None,
                        "status": (rec.status.upper() if rec else "PENDING"),
                    }
                )
    df1 = pd.DataFrame(t1_rows)
    t1_files = _write_table_trio(
        df1,
        summary_dir,
        "table1_redocking_5engines",
        title=(
            "Table 1. Five-Engine Co-Crystal Redocking Benchmark "
            "Across Five Public PDB Targets"
        ),
        latex_label="tab:redocking_5engines",
    )

    # Table 2: Exp 2 full de novo case studies
    t2_rows: list[dict[str, Any]] = []
    for spec in EXP2_CAMPAIGNS:
        row, _, _ = _summarize_campaign_dir(
            spec, out_dir / "exp2_denovo" / spec.task_id, state.tasks.get(spec.task_id)
        )
        t2_rows.append(row)
    df2 = pd.DataFrame(t2_rows)
    t2_files = _write_table_trio(
        df2,
        summary_dir,
        "table2_denovo_case_studies",
        title=(
            "Table 2. End-to-End De Novo Design Case Studies "
            "on CDK2 (1KE6) and BRD4 BD1 (3MXF)"
        ),
        latex_label="tab:denovo_case_studies",
    )

    # Table 3: Exp 3 matched-budget oracle ablation on 1KE6
    t3_rows: list[dict[str, Any]] = []
    oracle_dfs: dict[str, pd.DataFrame] = {}
    oracle_scaffolds: dict[str, set[str]] = {}
    for spec in EXP3_CAMPAIGNS:
        row, lead_df, scafs = _summarize_campaign_dir(
            spec,
            out_dir / "exp3_oracles" / spec.task_id,
            state.tasks.get(spec.task_id),
        )
        t3_rows.append(row)
        if lead_df is not None:
            oracle_dfs[spec.task_id] = lead_df
        oracle_scaffolds[spec.task_id] = scafs
    df3 = pd.DataFrame(t3_rows)
    t3_files = _write_table_trio(
        df3,
        summary_dir,
        "table3_oracle_comparison",
        title="Table 3. Pluggable In-Loop Docking Oracle Ablation on CDK2 (1KE6)",
        latex_label="tab:oracle_comparison",
    )

    # Table 5: Meeko 7-membered ring macrocycle ablation
    abl_json = _safe_read_json(
        out_dir / "exp1_redocking" / "meeko_ablation" / "ablation_result.json"
    )
    abl_rows = list(abl_json.get("rows") or [])
    if not abl_rows:
        abl_rows = [
            {"setting": "rigid_macrocycles=False", "status": "PENDING"},
            {"setting": "rigid_macrocycles=True", "status": "PENDING"},
        ]
    df5 = pd.DataFrame(abl_rows)
    t5_files = _write_table_trio(
        df5,
        summary_dir,
        "table5_meeko_macrocycle_ablation",
        title=(
            "Table 5. Meeko 7-Membered Ring Macrocycle "
            "Glue-Atom Artifact Ablation (1KE6)"
        ),
        latex_label="tab:meeko_ablation",
    )

    # Publication figures
    fig1_paths = _render_bench_fig1(df1, summary_dir)
    fig2_paths = _render_bench_fig2(oracle_dfs, oracle_scaffolds, summary_dir)

    # Mark exp4_aggregate_and_figures COMPLETED before writing Table 4, JSON & report
    queue = build_task_queue()
    exp4_tdef = next(
        (t for t in queue if t.task_id == "exp4_aggregate_and_figures"), None
    )
    if exp4_tdef is not None:
        exp4_rec = state.ensure_task(exp4_tdef)
        if exp4_rec.started_at is None:
            exp4_rec.started_at = _utc_now()
        exp4_rec.status = "completed"
        exp4_rec.finished_at = _utc_now()
        exp4_rec.elapsed_sec = round(max(0.1, time.monotonic() - t_agg0), 2)

    # Table 4: Runtime & VRAM / RAM profile across all tasks
    t4_rows: list[dict[str, Any]] = []
    for tdef in queue:
        rec = state.tasks.get(tdef.task_id)
        t4_rows.append(
            {
                "task_id": tdef.task_id,
                "experiment": tdef.experiment,
                "status": rec.status.upper() if rec else "PENDING",
                "checkpoint_step": (
                    f"{rec.checkpoint_step}/{rec.target_steps}"
                    if (rec and rec.checkpoint_step is not None and rec.target_steps)
                    else ("—" if not rec else rec.checkpoint_step)
                ),
                "elapsed_sec": round(rec.elapsed_sec, 1) if rec else 0.0,
                "peak_vram_mb": rec.peak_vram_mb if rec else None,
                "peak_ram_mb": rec.peak_ram_mb if rec else None,
            }
        )
    df4 = pd.DataFrame(t4_rows)
    t4_files = _write_table_trio(
        df4,
        summary_dir,
        "table4_runtime_vram_profile",
        title="Table 4. Wall-Clock Runtime, Peak GPU VRAM, and Peak CPU RAM Telemetry",
        latex_label="tab:runtime_vram",
    )

    # Provenance & summary JSON/MD
    hw = detect_hardware()
    cat_info: dict[str, Any] = {}
    if catalog_path and catalog_path.is_file():
        sha, n_lines = file_sha256_and_lines(catalog_path)
        cat_info = {
            "filename": catalog_path.name,
            "sha256": sha,
            "block_count": n_lines,
        }
    elif state.meta.get("catalog"):
        cat_info = dict(state.meta["catalog"])

    summary_payload = {
        "generated_at": _utc_now(),
        "rxnforge_version": RXNFORGE_VERSION,
        "git_sha": get_git_sha(),
        "zenodo_doi": get_rxnforge_zenodo_doi(),
        "seed": 42,
        "hardware": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_cores": hw.cpu_cores,
            "ram_total_gb": hw.ram_total_gb,
            "gpu_name": hw.gpu_name,
            "gpu_vram_total_mb": hw.gpu_vram_total_mb,
        },
        "engines_detected": [av.to_dict() for av in list_docking_engines()],
        "catalog": cat_info,
        "tables": {
            "table1": t1_files,
            "table2": t2_files,
            "table3": t3_files,
            "table4": t4_files,
            "table5": t5_files,
        },
        "figures": {
            "bench_fig1": fig1_paths,
            "bench_fig2": fig2_paths,
        },
        "completed_tasks": sum(
            1 for r in state.tasks.values() if r.status == "completed"
        ),
        "total_tasks": len(build_task_queue()),
    }
    summary_json_p = summary_dir / "benchmark_summary.json"
    summary_json_p.write_text(
        json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
    )

    pass_count = sum(
        1 for v in df1["pass_2A"].tolist() if pd.notna(v) and bool(v)
    )
    eval_count = int(df1["symmetry_rmsd_angstrom"].notna().sum())
    report_lines = [
        "# RxnForge ChemRxiv Preprint Benchmark Report",
        "",
        f"- **Generated:** {summary_payload['generated_at']}",
        f"- **Software:** RxnForge `v{RXNFORGE_VERSION}` "
        f"(git `{summary_payload['git_sha']}`, "
        f"Zenodo DOI `{summary_payload['zenodo_doi']}`)",
        f"- **Hardware:** {hw.cpu_cores} CPU cores, {hw.ram_total_gb:.1f} GiB RAM, "
        f"{hw.gpu_name or 'CPU-only'} ({hw.gpu_vram_total_mb or 0} MiB VRAM)",
        f"- **Catalog:** {cat_info.get('filename', 'N/A')} "
        f"({cat_info.get('block_count', 'N/A')} blocks, "
        f"SHA-256 `{str(cat_info.get('sha256', ''))[:16]}...`)",
        f"- **Task Progress:** {summary_payload['completed_tasks']} / "
        f"{summary_payload['total_tasks']} tasks completed",
        "",
        "## Experiment 1 — Five-Engine Redocking Summary",
        f"- Completed evaluations: **{eval_count} / 25** | "
        f"Passing (< 2.0 Å symmetry RMSD): **{pass_count} / {eval_count}**",
        "",
        Path(t1_files["md"]).read_text(encoding="utf-8"),
        "## Experiment 1B — Meeko 7-Membered Ring Macrocycle Ablation",
        Path(t5_files["md"]).read_text(encoding="utf-8"),
        "## Experiment 2 — Full De Novo Case Studies (CDK2 & BRD4)",
        Path(t2_files["md"]).read_text(encoding="utf-8"),
        "## Experiment 3 — Pluggable Docking Oracle Ablation (1KE6)",
        Path(t3_files["md"]).read_text(encoding="utf-8"),
        "## Experiment 4 — Runtime & Resource Telemetry",
        Path(t4_files["md"]).read_text(encoding="utf-8"),
    ]
    report_md_p = summary_dir / "benchmark_report.md"
    report_md_p.write_text("\n".join(report_lines), encoding="utf-8")
    console.print(f"[bold green]Exp 4 aggregation complete ->[/] [cyan]{summary_dir}[/]")
    return summary_payload


# ---------------------------------------------------------------------------
# Status Display & Dry-Run Inspection
# ---------------------------------------------------------------------------


def print_status_table(out_dir: Path, state: BenchmarkState) -> None:
    """Render a zero-GPU Rich summary table of all benchmark tasks."""
    tbl = Table(
        title=f"RxnForge Preprint Benchmark Status — {out_dir}",
        header_style="bold cyan",
    )
    tbl.add_column("Task ID", style="bold", no_wrap=True)
    tbl.add_column("Exp")
    tbl.add_column("Status")
    tbl.add_column("Stage / Step", justify="right")
    tbl.add_column("Elapsed", justify="right")
    tbl.add_column("Peak VRAM", justify="right")
    tbl.add_column("Key Metric")

    style_map = {
        "completed": "bold green",
        "in_progress": "bold cyan",
        "paused": "bold yellow",
        "failed": "bold red",
        "pending": "dim",
    }

    for tdef in build_task_queue():
        rec = state.tasks.get(tdef.task_id)
        status = rec.status if rec else "pending"
        st_cell = f"[{style_map.get(status, '')}]{status.upper()}[/]"
        step_str = "—"
        if rec:
            if rec.checkpoint_step is not None and rec.target_steps:
                step_str = (
                    f"S{rec.current_stage or 3} "
                    f"({rec.checkpoint_step}/{rec.target_steps})"
                )
            elif rec.current_stage is not None:
                step_str = f"Stage {rec.current_stage}"
        el_str = (
            f"{rec.elapsed_sec / 60.0:.1f}m"
            if (rec and rec.elapsed_sec >= 60.0)
            else (f"{rec.elapsed_sec:.1f}s" if (rec and rec.elapsed_sec > 0) else "—")
        )
        vram_str = (
            f"{rec.peak_vram_mb:.0f} MB"
            if (rec and rec.peak_vram_mb is not None)
            else "—"
        )
        metric_str = "—"
        if rec and rec.metrics:
            if "rmsd" in rec.metrics:
                metric_str = (
                    f"RMSD {rec.metrics['rmsd']} Å "
                    f"({rec.metrics.get('score')} {rec.metrics.get('unit', '')})"
                )
            elif "summary" in rec.metrics:
                metric_str = str(rec.metrics["summary"])
        elif rec and rec.error:
            metric_str = f"[red]{rec.error[:48]}[/]"
        tbl.add_row(
            tdef.task_id, tdef.experiment, st_cell, step_str, el_str, vram_str, metric_str
        )

    console.print(tbl)


def print_dry_run(
    tasks: list[TaskDef],
    out_dir: Path,
    catalog_path: Path | None,
    args: argparse.Namespace,
) -> None:
    """Display resolved engines, catalog check, disk space, and planned task queue."""
    env_loaded = load_local_rxnforge_env()
    os.environ.update(
        {
            k: v
            for k, v in env_loaded.items()
            if k in ("PATH", "OPENEYE_DIR", "OE_LICENSE", "PLANTS_BIN")
        }
    )
    ok_res, res_msg = check_resource_guard(out_dir, uses_gpu=False, min_disk_gb=0.0)
    eng_lines = []
    for av in list_docking_engines():
        badge = "[green]READY[/]" if av.ready else f"[yellow]MISSING ({av.detail})[/]"
        eng_lines.append(f"  • {av.engine_id}: {badge}")

    cat_line = "[yellow]Not specified (required for exp2 / exp3)[/]"
    if catalog_path:
        if catalog_path.is_file():
            sha, n_lines = file_sha256_and_lines(catalog_path)
            cat_line = (
                f"[green]{catalog_path}[/] ({n_lines:,} lines, SHA-256 {sha[:12]}...)"
            )
        else:
            cat_line = f"[red]NOT FOUND: {catalog_path}[/]"

    console.print(
        Panel(
            f"[bold]Output Dir:[/] {out_dir.resolve()} ({res_msg}, guard={ok_res})\n"
            f"[bold]Catalog:[/] {cat_line}\n"
            f"[bold]Budgets:[/] Exp2={args.steps} steps / {args.samples} samples | "
            f"Exp3={args.oracle_steps} steps / {args.oracle_samples} samples | "
            f"GPU cap={args.gpu_mb} MB (Stage 3), "
            f"{args.standalone_gpu_mb} MB (Stage 1/5) | "
            f"Workers={args.workers}\n"
            f"[bold]Zenodo DOI:[/] {get_rxnforge_zenodo_doi()} (git {get_git_sha()})\n"
            f"[bold]Docking Engines:[/]\n" + "\n".join(eng_lines),
            title="RxnForge Preprint Benchmark — Dry Run",
            border_style="cyan",
        )
    )
    for idx, tdef in enumerate(tasks, 1):
        console.print(
            f"  {idx:02d}. [bold]{tdef.task_id}[/] "
            f"[{tdef.experiment}] — {tdef.description}"
        )


# ---------------------------------------------------------------------------
# Main Task Orchestrator
# ---------------------------------------------------------------------------


def _select_tasks(
    all_tasks: list[TaskDef],
    *,
    only_raw: str | None,
    skip_raw: str | None,
) -> list[TaskDef]:
    selected = list(all_tasks)
    if only_raw:
        tokens = {t.strip().lower() for t in only_raw.split(",") if t.strip()}
        selected = [
            t
            for t in selected
            if t.task_id.lower() in tokens or t.experiment.lower() in tokens
        ]
        # Auto-include dependencies when running exp2/exp3 without explicit shared_stage2
        need_shared = any(t.kind == "campaign" for t in selected)
        if need_shared and not any(t.task_id == "shared_stage2_env" for t in selected):
            shared_def = next(t for t in all_tasks if t.task_id == "shared_stage2_env")
            first_camp_idx = next(
                i for i, t in enumerate(selected) if t.kind == "campaign"
            )
            selected.insert(first_camp_idx, shared_def)
    if skip_raw:
        skip_tokens = {t.strip().lower() for t in skip_raw.split(",") if t.strip()}
        selected = [
            t
            for t in selected
            if t.task_id.lower() not in skip_tokens
            and t.experiment.lower() not in skip_tokens
        ]
    return selected


def _execute_campaign_task(
    spec: CampaignSpec,
    out_dir: Path,
    catalog_path: Path,
    state: BenchmarkState,
    rec: TaskRecord,
    pause_ctrl: GracefulPauseController,
    env: dict[str, str],
    *,
    steps: int,
    samples: int,
    gpu_mb: int,
    standalone_gpu_mb: int,
    workers: int,
    smoke_mode: bool = False,
) -> None:
    """Execute Stages 1 -> shared-2 -> 3 -> 4 -> 5 with stage & step resume."""
    sub_root = "exp2_denovo" if spec.experiment == "exp2" else "exp3_oracles"
    camp_dir = (out_dir / sub_root / spec.task_id).resolve()
    camp_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "logs" / f"{spec.task_id}.log"
    rec.log_path = str(log_path)

    cfg = _build_campaign_config(
        spec,
        camp_dir,
        catalog_path,
        steps=steps,
        samples=samples,
        gpu_mb=gpu_mb,
        standalone_gpu_mb=standalone_gpu_mb,
        workers=workers,
        smoke_mode=smoke_mode,
    )

    shared_stage2_project = (out_dir / "shared_stage2").resolve()

    for stage_num in (1, 2, 3, 4, 5):
        camp_state = PipelineState.load(camp_dir)
        if camp_state.get_stage(stage_num).status == "completed":
            console.print(
                f"[dim]  [{spec.task_id}] Stage {stage_num} "
                "already completed — skipping.[/]"
            )
            continue

        rec.current_stage = stage_num
        rec.status = "in_progress"
        state.save()

        if stage_num == 2:
            t0 = time.monotonic()
            shared_env = _link_shared_stage2_into_campaign(
                shared_stage2_project, camp_dir, cfg
            )
            rec.elapsed_sec = round(rec.elapsed_sec + (time.monotonic() - t0), 2)
            console.print(
                f"[green]  [{spec.task_id}] Linked shared Stage 2 env (exFAT-safe): "
                f"{shared_env.name}[/]"
            )
            state.save()
            continue

        # Refresh run_config.yaml before launching Stage 3/4/5
        cfg.save_yaml()
        cmd = [
            sys.executable,
            "-m",
            "rxnforge",
            "--project-dir",
            str(camp_dir),
            "--stage",
            str(stage_num),
            "--non-interactive",
        ]
        console.print(
            f"[bold cyan]▶ [{spec.task_id}] Running Stage {stage_num} "
            f"({spec.pdb_id} / {spec.primary_engine})...[/]"
        )
        outcome = run_monitored_subprocess(
            cmd,
            log_path=log_path,
            pause_ctrl=pause_ctrl,
            env=env,
        )
        rec.elapsed_sec = round(rec.elapsed_sec + outcome.elapsed_sec, 2)
        rec.peak_vram_mb = _merge_peak(rec.peak_vram_mb, outcome.peak_vram_mb)
        rec.peak_ram_mb = _merge_peak(rec.peak_ram_mb, outcome.peak_ram_mb)

        if stage_num == 3:
            ckpt = inspect_stage3_checkpoint(camp_dir, target_steps=steps)
            if ckpt.get("step") is not None:
                rec.checkpoint_step = int(ckpt["step"])

        if outcome.paused:
            rec.status = "paused"
            rec.error = None
            state.save()
            raise BenchmarkPausedError(
                f"Paused cleanly during {spec.task_id} Stage {stage_num}"
            )

        if outcome.returncode != 0:
            rec.status = "failed"
            rec.error = f"Stage {stage_num} failed: {outcome.tail_error}"
            state.save()
            raise RuntimeError(rec.error)

        state.save()

    rec.status = "completed"
    rec.finished_at = _utc_now()
    rec.error = None
    row, _, _ = _summarize_campaign_dir(spec, camp_dir, rec)
    rec.metrics = {
        "summary": (
            f"leads={row.get('final_leads_n')}, "
            f"Vina={row.get('best_vina_kcal')}, "
            f"PB={row.get('posebusters_pass_pct')}%"
        )
    }
    state.save()


def run_benchmark_queue(
    args: argparse.Namespace,
    *,
    smoke_mode: bool = False,
) -> int:
    """Execute the selected benchmark tasks with full pause/resume support."""
    out_dir = Path(args.out_dir).resolve()
    state = BenchmarkState(out_dir)

    all_tasks = build_task_queue()
    if args.status:
        print_status_table(out_dir, state)
        return 0

    selected = _select_tasks(all_tasks, only_raw=args.only, skip_raw=args.skip)
    catalog_path = Path(args.catalog).expanduser().resolve() if args.catalog else None

    if args.dry_run:
        print_dry_run(selected, out_dir, catalog_path, args)
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)

    # Validate catalog upfront if any Stage 2 / campaign task is scheduled
    needs_catalog = any(t.kind in ("shared_stage2", "campaign") for t in selected)
    if needs_catalog:
        if catalog_path is None:
            catalog_path = resolve_data_dir() / "building_blocks" / "example_5k.smi"
            console.print(
                f"[yellow]No --catalog supplied; defaulting to bundled {catalog_path}[/]"
            )
        if not catalog_path.is_file():
            console.print(f"[bold red]Catalog file not found:[/] {catalog_path}")
            return 1
        sha, n_lines = file_sha256_and_lines(catalog_path)
        state.meta["catalog"] = {
            "filename": catalog_path.name,
            "sha256": sha,
            "block_count": n_lines,
        }
        state.save()

    env = load_local_rxnforge_env()
    os.environ.update(
        {
            k: v
            for k, v in env.items()
            if k in ("PATH", "OPENEYE_DIR", "OE_LICENSE", "PLANTS_BIN")
        }
    )

    pause_ctrl = GracefulPauseController(grace_sec=45.0, pg_grace_sec=10.0)
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, pause_ctrl.handle_signal)
    signal.signal(signal.SIGTERM, pause_ctrl.handle_signal)

    use_inhibit = (
        bool(args.inhibit_sleep)
        and not smoke_mode
        and any(t.kind != "exp4_aggregate" for t in selected)
    )

    try:
        with SleepInhibitor(enabled=use_inhibit):
            for tdef in selected:
                target_steps: int | None = None
                if tdef.task_id in ALL_CAMPAIGNS:
                    spec = ALL_CAMPAIGNS[tdef.task_id]
                    target_steps = (
                        args.oracle_steps if spec.is_oracle_ablation else args.steps
                    )
                rec = state.ensure_task(tdef, target_steps=target_steps)

                if tdef.kind != "exp4_aggregate":
                    if rec.status == "completed":
                        console.print(
                            f"[dim]✓ Skipping completed task: {tdef.task_id}[/]"
                        )
                        continue
                    if rec.status == "failed" and not args.retry_failed:
                        console.print(
                            f"[yellow]⚠ Skipping previously failed task {tdef.task_id} "
                            "(pass --retry-failed to re-run).[/]"
                        )
                        continue

                ok_guard, guard_msg = check_resource_guard(
                    out_dir,
                    uses_gpu=tdef.uses_gpu,
                    min_disk_gb=1.0 if smoke_mode else 5.0,
                )
                if not ok_guard:
                    console.print(f"[bold yellow][RESOURCE GUARD][/] {guard_msg}")
                    return 2

                if rec.started_at is None:
                    rec.started_at = _utc_now()
                rec.status = "in_progress"
                rec.error = None
                log_path = out_dir / "logs" / f"{tdef.task_id}.log"
                rec.log_path = str(log_path)
                state.save()

                try:
                    if tdef.kind == "exp1_prep":
                        assert tdef.pdb_id is not None
                        tgt = TARGETS_BY_PDB[tdef.pdb_id]
                        prep_dir = (out_dir / "exp1_redocking" / tgt.pdb_id).resolve()
                        prep_dir.mkdir(parents=True, exist_ok=True)
                        cfg = StudioConfig.with_hardware_defaults(project_dir=prep_dir)
                        cfg.num_workers = int(args.workers)
                        cfg.standalone_gpu_memory_mb = int(args.standalone_gpu_mb)
                        cfg.docking.primary_engine = "unidock_vina"
                        _configure_stage1_target(cfg, tgt)
                        cfg.save_yaml()
                        cmd = [
                            sys.executable,
                            "-m",
                            "rxnforge",
                            "--project-dir",
                            str(prep_dir),
                            "--stage",
                            "1",
                            "--non-interactive",
                        ]
                        console.print(
                            f"[bold cyan]▶ [{tdef.task_id}] Preparing {tgt.pdb_id} "
                            f"({tgt.name}, chain {tgt.chain_id}, "
                            f"{tgt.ligand_resname})...[/]"
                        )
                        outc = run_monitored_subprocess(
                            cmd, log_path=log_path, pause_ctrl=pause_ctrl, env=env
                        )
                        rec.elapsed_sec = round(rec.elapsed_sec + outc.elapsed_sec, 2)
                        rec.peak_vram_mb = _merge_peak(
                            rec.peak_vram_mb, outc.peak_vram_mb
                        )
                        rec.peak_ram_mb = _merge_peak(rec.peak_ram_mb, outc.peak_ram_mb)
                        if outc.paused:
                            rec.status = "paused"
                            state.save()
                            raise BenchmarkPausedError(f"Paused {tdef.task_id}")
                        if outc.returncode != 0:
                            raise RuntimeError(outc.tail_error or "Stage 1 prep failed")
                        rec.status = "completed"
                        rec.finished_at = _utc_now()
                        state.save()

                    elif tdef.kind == "exp1_redock":
                        assert tdef.pdb_id is not None and tdef.engine_id is not None
                        prep_dir = (out_dir / "exp1_redocking" / tdef.pdb_id).resolve()
                        res_json = (
                            prep_dir
                            / "stage1_target"
                            / "bench_engines"
                            / tdef.engine_id
                            / "result.json"
                        )
                        cmd = [
                            sys.executable,
                            str(Path(__file__).resolve()),
                            "--_worker-exp1-redock",
                            str(prep_dir),
                            tdef.pdb_id,
                            tdef.engine_id,
                            str(res_json),
                            "--workers",
                            str(args.workers),
                            "--standalone-gpu-mb",
                            str(args.standalone_gpu_mb),
                        ]
                        console.print(
                            f"[bold cyan]▶ [{tdef.task_id}] Redocking {tdef.pdb_id} "
                            f"with {tdef.engine_id}...[/]"
                        )
                        outc = run_monitored_subprocess(
                            cmd, log_path=log_path, pause_ctrl=pause_ctrl, env=env
                        )
                        rec.elapsed_sec = round(rec.elapsed_sec + outc.elapsed_sec, 2)
                        rec.peak_vram_mb = _merge_peak(
                            rec.peak_vram_mb, outc.peak_vram_mb
                        )
                        rec.peak_ram_mb = _merge_peak(rec.peak_ram_mb, outc.peak_ram_mb)
                        if outc.paused:
                            rec.status = "paused"
                            state.save()
                            raise BenchmarkPausedError(f"Paused {tdef.task_id}")
                        if outc.returncode != 0:
                            raise RuntimeError(outc.tail_error or "Redock failed")
                        rj = _safe_read_json(res_json)
                        rec.metrics = {
                            "rmsd": rj.get("symmetry_rmsd_angstrom"),
                            "score": rj.get("best_score"),
                            "unit": rj.get("score_unit"),
                            "status": rj.get("status"),
                        }
                        rec.status = "completed"
                        rec.finished_at = _utc_now()
                        state.save()

                    elif tdef.kind == "exp1_ablation":
                        prep_dir = (out_dir / "exp1_redocking" / "1KE6").resolve()
                        abl_dir = (
                            out_dir / "exp1_redocking" / "meeko_ablation"
                        ).resolve()
                        cmd = [
                            sys.executable,
                            str(Path(__file__).resolve()),
                            "--_worker-meeko-ablation",
                            str(prep_dir),
                            str(abl_dir),
                            "--workers",
                            str(args.workers),
                            "--standalone-gpu-mb",
                            str(args.standalone_gpu_mb),
                        ]
                        console.print(
                            f"[bold cyan]▶ [{tdef.task_id}] Running Meeko 7-membered "
                            "ring macrocycle ablation on 1KE6...[/]"
                        )
                        outc = run_monitored_subprocess(
                            cmd, log_path=log_path, pause_ctrl=pause_ctrl, env=env
                        )
                        rec.elapsed_sec = round(rec.elapsed_sec + outc.elapsed_sec, 2)
                        rec.peak_vram_mb = _merge_peak(
                            rec.peak_vram_mb, outc.peak_vram_mb
                        )
                        rec.peak_ram_mb = _merge_peak(rec.peak_ram_mb, outc.peak_ram_mb)
                        if outc.paused:
                            rec.status = "paused"
                            state.save()
                            raise BenchmarkPausedError(f"Paused {tdef.task_id}")
                        if outc.returncode != 0:
                            raise RuntimeError(outc.tail_error or "Ablation failed")
                        rec.status = "completed"
                        rec.finished_at = _utc_now()
                        rec.metrics = {"summary": "rigid_macrocycles False vs True"}
                        state.save()

                    elif tdef.kind == "shared_stage2":
                        assert catalog_path is not None
                        s2_proj = (out_dir / "shared_stage2").resolve()
                        s2_proj.mkdir(parents=True, exist_ok=True)
                        cfg = StudioConfig.with_hardware_defaults(project_dir=s2_proj)
                        cfg.num_workers = int(args.workers)
                        cfg.stage2.block_smi_path = str(catalog_path)
                        cfg.stage2.template_set = "explore"
                        cfg.stage2.max_reactions = 2
                        cfg.stage2.max_synthons = 3
                        cfg.save_yaml()
                        cmd = [
                            sys.executable,
                            "-m",
                            "rxnforge",
                            "--project-dir",
                            str(s2_proj),
                            "--stage",
                            "2",
                            "--non-interactive",
                        ]
                        console.print(
                            f"[bold cyan]▶ [{tdef.task_id}] Preparing shared Stage 2 "
                            f"environment ({catalog_path.name})...[/]"
                        )
                        outc = run_monitored_subprocess(
                            cmd, log_path=log_path, pause_ctrl=pause_ctrl, env=env
                        )
                        rec.elapsed_sec = round(rec.elapsed_sec + outc.elapsed_sec, 2)
                        rec.peak_ram_mb = _merge_peak(rec.peak_ram_mb, outc.peak_ram_mb)
                        if outc.paused:
                            rec.status = "paused"
                            state.save()
                            raise BenchmarkPausedError(f"Paused {tdef.task_id}")
                        if outc.returncode != 0:
                            raise RuntimeError(outc.tail_error or "Stage 2 failed")
                        rec.status = "completed"
                        rec.finished_at = _utc_now()
                        rec.metrics = {"summary": catalog_path.name}
                        state.save()

                    elif tdef.kind == "campaign":
                        assert catalog_path is not None
                        spec = ALL_CAMPAIGNS[tdef.task_id]
                        c_steps = (
                            args.oracle_steps if spec.is_oracle_ablation else args.steps
                        )
                        c_samples = (
                            args.oracle_samples
                            if spec.is_oracle_ablation
                            else args.samples
                        )
                        _execute_campaign_task(
                            spec,
                            out_dir,
                            catalog_path,
                            state,
                            rec,
                            pause_ctrl,
                            env,
                            steps=int(c_steps),
                            samples=int(c_samples),
                            gpu_mb=int(args.gpu_mb),
                            standalone_gpu_mb=int(args.standalone_gpu_mb),
                            workers=int(args.workers),
                            smoke_mode=smoke_mode,
                        )

                    elif tdef.kind == "exp4_aggregate":
                        t0 = time.monotonic()
                        summary = run_exp4_aggregation(
                            out_dir,
                            state,
                            catalog_path=catalog_path,
                            exp4_start_monotonic=t0,
                        )
                        rec.elapsed_sec = round(max(0.1, time.monotonic() - t0), 2)
                        rec.status = "completed"
                        rec.finished_at = _utc_now()
                        rec.metrics = {
                            "summary": (
                                f"{summary['completed_tasks']}/"
                                f"{summary['total_tasks']} tasks"
                            )
                        }
                        state.save()

                except BenchmarkPausedError:
                    console.print(
                        f"\n[bold yellow]Benchmark paused cleanly at '{tdef.task_id}'. "
                        "Re-run the exact same command to resume "
                        "from the saved checkpoint.[/]"
                    )
                    return 130
                except Exception as exc:
                    rec.status = "failed"
                    rec.error = str(exc)
                    state.save()
                    console.print(
                        f"[bold red]Task '{tdef.task_id}' failed:[/] {exc}\n"
                        f"[dim]See log: {log_path} "
                        "(fix and re-run with --retry-failed)[/]"
                    )
                    return 1

                if args.stop_after and tdef.task_id == args.stop_after:
                    console.print(
                        f"[bold green]Stopped cleanly after '{tdef.task_id}' "
                        "as requested by --stop-after.[/]"
                    )
                    return 0

            print_status_table(out_dir, state)
            return 0
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)


# ---------------------------------------------------------------------------
# End-to-End Pause/Resume Self-Test (--smoke)
# ---------------------------------------------------------------------------


def run_smoke_verification(args: argparse.Namespace) -> int:
    """Prove exp1 redocking, real SIGTERM Stage 3 pause/resume, and exp4 aggregation."""
    keep_dir = bool(args.out_dir and args.out_dir != "./benchmark_runs")
    smoke_root = (
        Path(args.out_dir).resolve()
        if keep_dir
        else Path(tempfile.mkdtemp(prefix="rxnforge_bench_smoke_")).resolve()
    )
    smoke_root.mkdir(parents=True, exist_ok=True)
    console.print(
        Panel(
            "Running isolated end-to-end pause/resume smoke test in:\n"
            f"[cyan]{smoke_root}[/]",
            title="RxnForge Benchmark Smoke Verification",
            border_style="magenta",
        )
    )

    try:
        # Build a fast 150-block subset from bundled example_5k.smi
        bundled = resolve_data_dir() / "building_blocks" / "example_5k.smi"
        mini_smi = smoke_root / "mini_150.smi"
        lines = bundled.read_text(encoding="utf-8").splitlines()[:150]
        mini_smi.write_text("\n".join(lines) + "\n", encoding="utf-8")

        base_cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--out-dir",
            str(smoke_root),
            "--catalog",
            str(mini_smi),
            "--oracle-steps",
            "4",
            "--oracle-samples",
            "16",
            "--gpu-mb",
            "1500",
            "--standalone-gpu-mb",
            "2000",
            "--workers",
            "2",
            "--no-inhibit-sleep",
            "--_smoke-internal",
        ]

        # 1. Run exp1 prep + 1KE6 Vina redock + Meeko ablation + shared Stage 2
        console.print(
            "[bold]Smoke Phase 1/4:[/] Exp1 1KE6 redocking + Meeko ablation + Stage 2..."
        )
        p1 = subprocess.run(
            [
                *base_cmd,
                "--only",
                "exp1_prep_1ke6,exp1_1ke6_unidock_vina,"
                "exp1_meeko_macrocycle_ablation,shared_stage2_env",
            ],
            check=False,
        )
        if p1.returncode != 0:
            raise RuntimeError(f"Smoke Phase 1 failed (rc={p1.returncode})")

        # 2. Launch exp3_1ke6_oracle_vina (4 steps) and send real SIGTERM after Step 2
        console.print(
            "[bold]Smoke Phase 2/4:[/] Launching 4-step Stage 3 & "
            "sending real SIGTERM after Step 2..."
        )
        camp_dir = smoke_root / "exp3_oracles" / "exp3_1ke6_oracle_vina"
        metrics_csv = camp_dir / "stage3_train" / "training_metrics.csv"
        p2 = subprocess.Popen(
            [*base_cmd, "--only", "exp3_1ke6_oracle_vina"],
            start_new_session=True,
        )
        sent_sig = False
        deadline = time.monotonic() + 240.0
        while p2.poll() is None and time.monotonic() < deadline:
            if not sent_sig and metrics_csv.is_file():
                with contextlib.suppress(Exception):
                    rows = [
                        ln
                        for ln in metrics_csv.read_text(encoding="utf-8").splitlines()
                        if ln.strip()
                    ]
                    if len(rows) >= 3:  # header + step 1 + step 2
                        console.print(
                            "[yellow][SMOKE] Detected Step 2 written — "
                            "sending SIGTERM to runner...[/]"
                        )
                        p2.send_signal(signal.SIGTERM)
                        sent_sig = True
            time.sleep(0.5)

        rc2 = p2.wait(timeout=70)
        if not sent_sig:
            raise RuntimeError(f"Smoke Phase 2 finished before SIGTERM (rc={rc2})")
        if rc2 != 130:
            raise RuntimeError(f"Expected exit code 130 on graceful pause, got {rc2}")

        st_paused = BenchmarkState(smoke_root)
        rec_p = st_paused.tasks.get("exp3_1ke6_oracle_vina")
        if rec_p is None or rec_p.status != "paused":
            raise RuntimeError(
                f"Expected paused status in benchmark_state.json, got {rec_p}"
            )
        ckpt_p = camp_dir / "stage3_train" / "run_001" / "checkpoints" / "latest.ckpt"
        if not ckpt_p.is_file():
            raise RuntimeError(f"Missing emergency checkpoint: {ckpt_p}")
        console.print(
            f"[bold green]✓ Pause verified:[/] status={rec_p.status}, "
            f"checkpoint_step={rec_p.checkpoint_step}, latest.ckpt exists!"
        )

        # 3. Resume the exact same command -> completes Steps 2->4 + Stage 4 + Stage 5
        console.print(
            "[bold]Smoke Phase 3/4:[/] Resuming exp3_1ke6_oracle_vina "
            "from checkpoint to completion..."
        )
        p3 = subprocess.run([*base_cmd, "--only", "exp3_1ke6_oracle_vina"], check=False)
        if p3.returncode != 0:
            raise RuntimeError(f"Smoke Phase 3 resume failed (rc={p3.returncode})")

        mdf = pd.read_csv(metrics_csv)
        steps_list = [int(x) for x in mdf["step"].tolist()]
        if steps_list != [1, 2, 3, 4]:
            raise RuntimeError(
                f"Expected continuous steps [1, 2, 3, 4], got {steps_list}"
            )
        console.print(
            f"[bold green]✓ Resume verified:[/] training_metrics.csv steps={steps_list} "
            "(zero duplicates) & Stage 4/5 completed!"
        )

        # 4. Run exp4 aggregation and verify all outputs
        console.print(
            "[bold]Smoke Phase 4/4:[/] Running exp4 aggregation & verifying outputs..."
        )
        p4 = subprocess.run(
            [*base_cmd, "--only", "exp4_aggregate_and_figures"], check=False
        )
        if p4.returncode != 0:
            raise RuntimeError(f"Smoke Phase 4 failed (rc={p4.returncode})")

        summary_dir = smoke_root / "summary"
        expected = [
            "table1_redocking_5engines.csv",
            "table1_redocking_5engines.md",
            "table1_redocking_5engines.tex",
            "table2_denovo_case_studies.csv",
            "table3_oracle_comparison.csv",
            "table4_runtime_vram_profile.csv",
            "table5_meeko_macrocycle_ablation.csv",
            "bench_fig1_5engine_redocking.png",
            "bench_fig1_5engine_redocking.svg",
            "bench_fig1_5engine_redocking.pdf",
            "bench_fig2_oracle_cross_docking.png",
            "bench_fig2_oracle_cross_docking.svg",
            "bench_fig2_oracle_cross_docking.pdf",
            "benchmark_summary.json",
            "benchmark_report.md",
        ]
        for fname in expected:
            fp = summary_dir / fname
            if not fp.is_file() or fp.stat().st_size == 0:
                raise RuntimeError(f"Missing or empty exp4 output: {fp}")

        console.print(
            Panel(
                "All 4 smoke phases passed:\n"
                "• Exp1 1KE6 redocking + Meeko macrocycle ablation\n"
                "• Real SIGTERM pause -> checkpoints/latest.ckpt "
                "+ status='paused' (rc=130)\n"
                "• Seamless resume -> continuous steps [1, 2, 3, 4] + Stage 4/5\n"
                "• Exp4 tables (CSV/MD/TeX), bench_fig1/2 (PNG/SVG/PDF) & report",
                title="SMOKE VERIFICATION PASSED",
                border_style="green",
            )
        )
        return 0
    finally:
        if not keep_dir:
            shutil.rmtree(smoke_root, ignore_errors=True)


# ---------------------------------------------------------------------------
# CLI Argument Parser & Entry Point
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_preprint_benchmark.py",
        description=(
            "Resumable, pause-and-continue-anytime ChemRxiv preprint benchmark "
            "suite for RxnForge (5 classic public PDB targets)."
        ),
    )
    parser.add_argument(
        "--out-dir",
        default="./benchmark_runs",
        help=(
            "External output directory for benchmark artifacts "
            "(default: ./benchmark_runs)"
        ),
    )
    parser.add_argument(
        "--catalog",
        default=None,
        help="Path to commercial building-block .smi catalog for Exp 2 & Exp 3",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=750,
        help="Stage 3 training steps for Exp 2 case studies (default: 750)",
    )
    parser.add_argument(
        "--oracle-steps",
        type=int,
        default=350,
        help="Stage 3 training steps for Exp 3 oracle ablation (default: 350)",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=5000,
        help="Post-training EMA samples for Exp 2 (default: 5000)",
    )
    parser.add_argument(
        "--oracle-samples",
        type=int,
        default=2000,
        help="Post-training EMA samples for Exp 3 (default: 2000)",
    )
    parser.add_argument(
        "--gpu-mb",
        type=int,
        default=2000,
        help="Stage 3 Uni-Dock --max_gpu_memory cap in MB (default: 2000)",
    )
    parser.add_argument(
        "--standalone-gpu-mb",
        type=int,
        default=3500,
        help="Stage 1/5 standalone Uni-Dock --max_gpu_memory cap in MB (default: 3500)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="CPU worker count (default: 4)",
    )
    parser.add_argument(
        "--only",
        default=None,
        help="Comma-separated experiment names (exp1,exp2,exp3,exp4) or exact task IDs",
    )
    parser.add_argument(
        "--skip",
        default=None,
        help="Comma-separated experiment names or exact task IDs to skip",
    )
    parser.add_argument(
        "--stop-after",
        default=None,
        help="Stop cleanly right after completing the named task ID",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Re-queue tasks marked failed while preserving all completed tasks",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Print Rich progress table from benchmark_state.json (zero GPU use)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Inspect engines, catalog, disk space, and planned task queue "
            "without running"
        ),
    )
    parser.add_argument(
        "--inhibit-sleep",
        dest="inhibit_sleep",
        action="store_true",
        default=True,
        help="Hold background systemd-inhibit sleep lock while running (default: ON)",
    )
    parser.add_argument(
        "--no-inhibit-sleep",
        dest="inhibit_sleep",
        action="store_false",
        help="Disable background systemd-inhibit sleep lock",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run fast isolated end-to-end pause/resume verification in a temp directory",
    )
    # Internal hidden hooks for uniform subprocess isolation & smoke testing
    parser.add_argument("--_smoke-internal", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--_worker-exp1-redock",
        nargs=4,
        metavar=("PREP", "PDB", "ENG", "OUT"),
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--_worker-meeko-ablation",
        nargs=2,
        metavar=("PREP", "OUT"),
        help=argparse.SUPPRESS,
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args._worker_exp1_redock:
        prep_s, pdb_s, eng_s, out_s = args._worker_exp1_redock
        return _worker_exp1_redock(
            Path(prep_s),
            pdb_s,
            eng_s,
            Path(out_s),
            num_modes=9,
            workers=int(args.workers),
            standalone_gpu_mb=int(args.standalone_gpu_mb),
        )

    if args._worker_meeko_ablation:
        prep_s, out_s = args._worker_meeko_ablation
        return _worker_meeko_ablation(
            Path(prep_s),
            Path(out_s),
            standalone_gpu_mb=int(args.standalone_gpu_mb),
            workers=int(args.workers),
        )

    if args.smoke:
        return run_smoke_verification(args)

    return run_benchmark_queue(args, smoke_mode=bool(args._smoke_internal))


if __name__ == "__main__":
    raise SystemExit(main())
