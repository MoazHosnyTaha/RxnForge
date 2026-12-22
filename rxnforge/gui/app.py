"""FastAPI backend for RxnForge desktop GUI & 3D Pose Studio."""

from __future__ import annotations

import asyncio
import csv
import importlib.metadata as importlib_metadata
import json
import logging
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from rxnforge import __version__
from rxnforge.config import (
    STAGE_NAMES,
    PipelineState,
    StudioConfig,
    detect_hardware,
    resolve_data_dir,
)
from rxnforge.docking import (
    LEGACY_SHORT_KEY,
    get_docking_engine,
    list_docking_engines,
    normalize_engine_id,
)
from rxnforge.docking.openeye_adapter import (
    find_openeye_binaries,
    find_openeye_license,
)
from rxnforge.preflight import run_preflight_checks
from rxnforge.reporting.citations import CITATIONS, CitationManager
from rxnforge.reporting.docx_report import generate_docx_report
from rxnforge.reporting.figures import (
    export_figures_zip,
    generate_publication_figures,
    render_pymol_3d_snapshots,
)
from rxnforge.reporting.interaction_2d import render_2d_interaction_diagram
from rxnforge.stages.stage1_target import (
    download_pdb_structure,
    fetch_rcsb_metadata,
    find_binding_site_waters,
    inspect_structure,
    load_structure,
)
from rxnforge.stages.stage3_train import inspect_stage3_checkpoint
from rxnforge.stages.stage4_filter import resolve_chembl_targets
from rxnforge.stages.stage5_redock import (
    ensure_pose_catalog,
    extract_interactions_3d_rdkit_geometric,
    profile_ligand_interactions_3d,
)
from rxnforge.utils.docking import extract_sdf_mode_block

logger = logging.getLogger(__name__)

GUI_DIR = Path(__file__).resolve().parent
STATIC_DIR = GUI_DIR / "static"
ASSETS_DIR = GUI_DIR.parent / "assets"

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SAFE_FOLDER_RE = re.compile(r"^[A-Za-z0-9._ -]+$")
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_SPINNER_ONLY_RE = re.compile(r"^[\s⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏|/\\\-─━•.]+$")
_SYSTEM_SKIP_DIRS = frozenset(
    {
        "lost+found",
        "$recycle.bin",
        "system volume information",
        ".trash-1000",
        "recovery",
    }
)
_FS_EXTS_BY_MODE: dict[str, tuple[str, ...]] = {
    "dir": (),
    "smi": (".smi", ".smiles", ".txt"),
    "actives": (".smi", ".sdf"),
    "oedu": (".oedu",),
}


def _validate_engine_param(engine: str) -> str:
    """Validate and canonicalize a docking engine query parameter."""
    try:
        return normalize_engine_id(engine)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported docking engine '{engine}'. Supported engines: "
                "unidock_vina (vina), unidock_vinardo (vinardo), unidock_ad4, "
                "plants_chemplp, openeye_fred."
            ),
        ) from exc


def _resolve_engine_modes_sdf(
    pdir: Path,
    clean_id: str,
    canon_eid: str,
    entry: dict[str, Any] | None = None,
) -> Path | None:
    """Locate multi-mode SDF for (mol_id, canon_eid), supporting legacy filenames."""
    all_dir = pdir / "stage5_redock" / "all_poses"
    if entry and isinstance(entry.get("engine_modes_sdf"), dict):
        rel = entry["engine_modes_sdf"].get(canon_eid)
        if rel:
            cand = _safe_project_file(pdir, pdir / str(rel))
            if cand.is_file():
                return cand
    candidates = [all_dir / f"{clean_id}_{canon_eid}_modes.sdf"]
    short = LEGACY_SHORT_KEY.get(canon_eid)
    if short:
        candidates.append(all_dir / f"{clean_id}_{short}_modes.sdf")
    for c in candidates:
        safe = _safe_project_file(pdir, c)
        if safe.is_file():
            return safe
    return None


def _resolve_engine_mode1_sdf(
    pdir: Path,
    clean_id: str,
    canon_eid: str,
) -> Path | None:
    """Locate fallback single mode-1 SDF for (mol_id, canon_eid)."""
    s5 = pdir / "stage5_redock"
    candidates = [s5 / f"poses_{canon_eid}" / f"{clean_id}.sdf"]
    short = LEGACY_SHORT_KEY.get(canon_eid)
    if short:
        candidates.append(s5 / f"poses_{short}" / f"{clean_id}.sdf")
    for c in candidates:
        safe = _safe_project_file(pdir, c)
        if safe.is_file():
            return safe
    return None


def _human_size(num_bytes: int) -> str:
    val = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            return f"{int(val)} B" if unit == "B" else f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{val:.1f} TB"


def _nearest_existing_dir(target: Path) -> Path:
    cur = target
    for _ in range(32):
        try:
            if cur.exists():
                return cur if cur.is_dir() else cur.parent
        except OSError:
            pass
        if cur.parent == cur:
            break
        cur = cur.parent
    return _workspace_root()


def _mount_label_for_path(target: Path) -> str:
    parts = target.parts
    if len(parts) >= 4 and parts[1] == "media":
        return parts[3]
    if len(parts) >= 5 and parts[1] == "run" and parts[2] == "media":
        return parts[4]
    if len(parts) >= 3 and parts[1] == "mnt":
        return parts[2]
    return "Local Disk"


def _parent_hint_for_path(pdir: Path, runs_root: Path) -> tuple[bool, str]:
    """Return ``(is_external, short_parent_hint)`` for Dashboard project cards."""
    try:
        rel = pdir.relative_to(runs_root)
        parent_s = str(rel.parent)
        return False, "runs/" if parent_s in ("", ".") else f"runs/{parent_s}"
    except ValueError:
        pass
    parts = pdir.parts
    if len(parts) >= 4 and parts[1] == "media":
        sub = "/".join(parts[3:-1]) if len(parts) > 4 else parts[3]
        return True, sub
    if len(parts) >= 5 and parts[1] == "run" and parts[2] == "media":
        sub = "/".join(parts[4:-1]) if len(parts) > 5 else parts[4]
        return True, sub
    if len(parts) >= 3 and parts[1] == "mnt":
        sub = "/".join(parts[2:-1]) if len(parts) > 3 else parts[2]
        return True, sub
    try:
        rel_h = pdir.parent.relative_to(Path.home())
        return True, f"~/{rel_h}" if str(rel_h) != "." else "~"
    except ValueError:
        return True, str(pdir.parent)


class RecentProjectsRegistry:
    """Persistent cross-drive recent projects registry (atomic JSON on disk)."""

    def __init__(self, registry_path: Path | None = None) -> None:
        self._allow_legacy_seed = False
        if registry_path is not None:
            self.path = Path(registry_path).expanduser()
        elif os.environ.get("RXNFORGE_RECENT_FILE"):
            self.path = Path(os.environ["RXNFORGE_RECENT_FILE"]).expanduser()
        elif os.environ.get("RXNFLOW_STUDIO_RECENT_FILE"):
            self.path = Path(os.environ["RXNFLOW_STUDIO_RECENT_FILE"]).expanduser()
        else:
            self.path = (
                Path.home() / ".local" / "share" / "rxnforge" / "recent_projects.json"
            )
            self._allow_legacy_seed = True
        self._lock = threading.Lock()

    def _read_unlocked(self) -> dict[str, Any]:
        src_path = self.path
        if not src_path.is_file() and self._allow_legacy_seed:
            legacy = (
                Path.home()
                / ".local"
                / "share"
                / "rxnflow-studio"
                / "recent_projects.json"
            )
            if legacy.is_file():
                src_path = legacy
        if not src_path.is_file():
            return {"last_active_project": None, "projects": []}
        try:
            raw = json.loads(src_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return {"last_active_project": None, "projects": []}
            projs = raw.get("projects")
            return {
                "last_active_project": raw.get("last_active_project"),
                "projects": projs if isinstance(projs, list) else [],
            }
        except Exception:
            return {"last_active_project": None, "projects": []}

    def _write_unlocked(self, payload: dict[str, Any]) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                dir=str(self.path.parent), prefix=".recent_", suffix=".json"
            )
            os.close(fd)
            tmp_p = Path(tmp_name)
            tmp_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_p, self.path)
        except Exception as exc:
            logger.debug("Could not persist recent_projects.json: %s", exc)

    def read(self) -> dict[str, Any]:
        with self._lock:
            return self._read_unlocked()

    def register(
        self,
        pdir: Path,
        *,
        target_pdb: str = "",
        set_last_active: bool = True,
    ) -> None:
        resolved = str(pdir.resolve())
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock:
            data = self._read_unlocked()
            existing = [
                e
                for e in data["projects"]
                if isinstance(e, dict) and str(e.get("path") or "") != resolved
            ]
            prev = next(
                (
                    e
                    for e in data["projects"]
                    if isinstance(e, dict) and str(e.get("path") or "") == resolved
                ),
                {},
            )
            pdb_val = (target_pdb or str(prev.get("target_pdb") or "")).strip().upper()
            entry = {
                "path": resolved,
                "name": pdir.name or resolved,
                "target_pdb": pdb_val,
                "last_opened": now_iso,
            }
            data["projects"] = [entry, *existing][:40]
            if set_last_active:
                data["last_active_project"] = resolved
            self._write_unlocked(data)

    def remove(self, raw_path: str) -> bool:
        raw_clean = str(raw_path or "").strip()
        if not raw_clean:
            return False
        candidates = {raw_clean}
        try:
            candidates.add(str(Path(raw_clean).expanduser().resolve()))
        except OSError:
            pass
        with self._lock:
            data = self._read_unlocked()
            before = len(data["projects"])
            data["projects"] = [
                e
                for e in data["projects"]
                if not (isinstance(e, dict) and str(e.get("path") or "") in candidates)
            ]
            if str(data.get("last_active_project") or "") in candidates:
                data["last_active_project"] = (
                    data["projects"][0]["path"] if data["projects"] else None
                )
            removed = len(data["projects"]) < before
            self._write_unlocked(data)
            return removed


def _detect_quick_roots() -> list[dict[str, Any]]:
    """Build quick-jump root list: Home, Workspace runs/, Demo Catalog, mounted drives."""
    roots: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add_root(label: str, kind: str, p: Path) -> None:
        try:
            if not p.is_dir():
                return
            rp = str(p.resolve())
            if rp in seen:
                return
            usage = shutil.disk_usage(rp)
            seen.add(rp)
            roots.append(
                {
                    "label": label,
                    "kind": kind,
                    "path": rp,
                    "free_gb": round(usage.free / (1024**3), 1),
                    "total_gb": round(usage.total / (1024**3), 1),
                }
            )
        except OSError:
            return

    _add_root("Home", "home", Path.home())
    ws = _workspace_root()
    runs_dir = ws / "runs"
    if runs_dir.is_dir():
        _add_root("Workspace runs/", "workspace", runs_dir)
    else:
        _add_root("Workspace", "workspace", ws)

    demo_dir = resolve_data_dir() / "building_blocks"
    if demo_dir.is_dir():
        _add_root("RxnForge Demo Catalog", "catalog", demo_dir)

    user = os.environ.get("USER") or Path.home().name
    mount_bases = [
        Path("/media") / user,
        Path("/run/media") / user,
        Path("/mnt"),
    ]
    for base in mount_bases:
        try:
            if not base.is_dir():
                continue
            for child in sorted(base.iterdir(), key=lambda x: x.name.lower()):
                name = child.name
                if name.startswith(".") or name.lower() in _SYSTEM_SKIP_DIRS:
                    continue
                try:
                    if not child.is_dir():
                        continue
                    # For /mnt, skip empty unused mountpoints unless actually mounted
                    if base == Path("/mnt") and not os.path.ismount(child):
                        try:
                            if not any(child.iterdir()):
                                continue
                        except OSError:
                            continue
                    _add_root(name, "drive", child)
                except OSError:
                    continue
        except OSError:
            continue

    return roots


def _clean_terminal_line(raw: str) -> str | None:
    """Strip ANSI codes and normalize CR progress updates cleanly."""
    stripped = _ANSI_RE.sub("", raw).rstrip("\n")
    if "\r" in stripped:
        parts = [p.strip() for p in stripped.split("\r") if p.strip()]
        if not parts:
            return None
        text = parts[-1]
    else:
        text = stripped.rstrip()
    if not text.strip():
        return None
    if _SPINNER_ONLY_RE.match(text):
        return None
    return text


def _resolve_abs_file_path(raw_path: str | None) -> str | None:
    if not raw_path or not str(raw_path).strip():
        return raw_path
    p = Path(str(raw_path).strip()).expanduser()
    if not p.is_absolute():
        p = _workspace_root() / p
    return str(p.resolve())


def _normalize_and_save_config(
    pdir: Path, raw_config: dict[str, Any]
) -> tuple[StudioConfig, Path]:
    """Resolve all config paths to absolute paths, validate, and save YAML."""
    payload = json.loads(json.dumps(raw_config))
    payload["project_dir"] = str(pdir.resolve())
    data_raw = str(
        payload.get("rxnflow_data_dir") or payload.get("rxnflow_repo_dir") or ""
    ).strip()
    if not data_raw or not Path(data_raw).expanduser().is_dir():
        resolved_dd = str(resolve_data_dir())
        payload["rxnflow_data_dir"] = resolved_dd
        payload["rxnflow_repo_dir"] = resolved_dd
    else:
        resolved_dd = str(Path(data_raw).expanduser().resolve())
        payload["rxnflow_data_dir"] = resolved_dd
        payload["rxnflow_repo_dir"] = resolved_dd

    s2 = payload.get("stage2")
    if isinstance(s2, dict) and s2.get("block_smi_path"):
        s2["block_smi_path"] = _resolve_abs_file_path(s2["block_smi_path"]) or ""
    s4 = payload.get("stage4")
    if isinstance(s4, dict) and s4.get("known_actives_path"):
        s4["known_actives_path"] = _resolve_abs_file_path(s4["known_actives_path"])
    s4 = payload.get("stage4")
    if isinstance(s4, dict):
        for key in ("admet_external_csv", "known_actives_path", "aizynth_config_path"):
            if s4.get(key):
                s4[key] = _resolve_abs_file_path(s4[key])

    cfg = StudioConfig.from_dict(payload)
    saved = cfg.save_yaml()
    return cfg, saved


def _workspace_root() -> Path:
    cwd = Path.cwd().resolve()
    if str(cwd) in ("/", "/usr", "/bin"):
        return Path.home().resolve()
    return cwd


def _resolve_project_dir(project_dir: str) -> Path:
    raw = (project_dir or "").strip()
    if not raw:
        raise HTTPException(status_code=400, detail="project_dir is required.")
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = _workspace_root() / p
    return p.resolve()


def _safe_project_file(project_root: Path, target: Path) -> Path:
    """Ensure ``target`` resolves strictly inside ``project_root``."""
    root_res = project_root.resolve()
    target_res = target.resolve()
    try:
        target_res.relative_to(root_res)
    except ValueError as exc:
        raise HTTPException(
            status_code=403,
            detail="Access denied: requested path escapes active project directory.",
        ) from exc
    return target_res


def _validate_safe_id(value: str, label: str = "identifier") -> str:
    cleaned = (value or "").strip()
    if not cleaned or ".." in cleaned or not _SAFE_ID_RE.match(cleaned):
        raise HTTPException(status_code=400, detail=f"Invalid {label}: {value!r}")
    return cleaned


def _read_json_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _read_csv_rows(path: Path, max_rows: int = 500) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader):
                if idx >= max_rows:
                    break
                parsed: dict[str, Any] = {}
                for k, v in row.items():
                    if k is None:
                        continue
                    if v is None or v == "":
                        parsed[k] = None
                    elif v in ("True", "False"):
                        parsed[k] = v == "True"
                    else:
                        try:
                            fv = float(v)
                            if fv.is_integer() and "." not in v and "e" not in v.lower():
                                parsed[k] = int(v)
                            else:
                                parsed[k] = fv
                        except ValueError:
                            parsed[k] = v
                rows.append(parsed)
    except Exception as exc:
        logger.warning("Failed reading CSV %s: %s", path, exc)
    return rows


def _tail_log_lines(log_path: Path, max_lines: int = 200) -> list[str]:
    if not log_path.is_file():
        return []
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return lines[-max_lines:]
    except Exception:
        return []


class PipelineRunner:
    """Manages a single background pipeline CLI subprocess with live log streaming."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.proc: subprocess.Popen[str] | None = None
        self.project_dir: str = ""
        self.mode: str = ""
        self.stage: int | None = None
        self.started_at: str | None = None
        self.finished_at: str | None = None
        self.returncode: int | None = None
        self.last_command: list[str] = []
        self.last_error: str | None = None
        self._cancel_requested: bool = False
        self._log_buffer: deque[tuple[int, str]] = deque(maxlen=4000)
        self._log_seq: int = 0
        self._last_line: str = ""
        self._reader_thread: threading.Thread | None = None

    # -- Cross-process run guard -------------------------------------------
    #
    # The pipeline child is spawned with start_new_session=True, so it SURVIVES
    # a GUI crash. With the PID tracked only in memory, a restarted GUI reported
    # "idle" and happily launched a second pipeline against the same project
    # directory - two concurrent writers to checkpoints/latest.ckpt and
    # oracle_cache.jsonl. Recording the PID on disk lets any GUI instance detect
    # a live run it does not own.

    @staticmethod
    def pid_file_for(project_dir: str | Path) -> Path:
        return Path(project_dir) / ".rxnforge_runner.pid"

    def _write_pid_file(self, project_dir: str | Path, pid: int) -> None:
        try:
            self.pid_file_for(project_dir).write_text(f"{pid}\n", encoding="utf-8")
        except OSError as exc:
            logger.warning("Could not write runner PID file: %s", exc)

    def _clear_pid_file(self) -> None:
        if not self.project_dir:
            return
        try:
            self.pid_file_for(self.project_dir).unlink(missing_ok=True)
        except OSError:
            pass

    @staticmethod
    def external_run_pid(project_dir: str | Path) -> int | None:
        """Return a LIVE pipeline PID recorded for this project, else ``None``.

        A stale PID file (process gone) is removed so a crashed run never blocks
        the project permanently.
        """
        pid_path = PipelineRunner.pid_file_for(project_dir)
        try:
            raw = pid_path.read_text(encoding="utf-8").strip()
        except (OSError, ValueError):
            return None
        try:
            pid = int(raw)
        except ValueError:
            pid_path.unlink(missing_ok=True)
            return None
        if pid <= 0:
            pid_path.unlink(missing_ok=True)
            return None
        try:
            os.kill(pid, 0)  # liveness probe only; does not signal the process
        except ProcessLookupError:
            pid_path.unlink(missing_ok=True)
            return None
        except PermissionError:
            # Exists but owned by another user: treat as live.
            return pid
        return pid

    def _append_log(self, line: str, log_file: Path | None = None) -> None:
        with self._lock:
            if line == self._last_line and (
                "%" in line or "it/s" in line or "Step " in line
            ):
                return
            self._last_line = line
            self._log_seq += 1
            self._log_buffer.append((self._log_seq, line))
        if log_file is not None:
            try:
                with log_file.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            except Exception:
                pass

    def _is_running_unlocked(self) -> bool:
        if self.proc is None:
            return False
        rc = self.proc.poll()
        if rc is not None:
            self.returncode = rc
            if self.finished_at is None:
                self.finished_at = datetime.now(timezone.utc).isoformat(
                    timespec="seconds"
                )
            return False
        return True

    def _status_dict_unlocked(self) -> dict[str, Any]:
        running = self._is_running_unlocked()
        return {
            "running": running,
            "pid": self.proc.pid if self.proc else None,
            "project_dir": self.project_dir,
            "mode": self.mode,
            "stage": self.stage,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "returncode": self.returncode,
            "command": " ".join(self.last_command),
            "last_error": self.last_error,
            "was_cancelled": bool(self._cancel_requested),
            "log_seq": self._log_seq,
        }

    def is_running(self) -> bool:
        with self._lock:
            return self._is_running_unlocked()

    def _stream_stdout(self, proc: subprocess.Popen[str], stdout_log: Path) -> None:
        tail_errors: deque[str] = deque(maxlen=8)
        try:
            assert proc.stdout is not None
            for raw_line in iter(proc.stdout.readline, ""):
                cleaned = _clean_terminal_line(raw_line)
                if cleaned is None:
                    continue
                self._append_log(cleaned, stdout_log)
                tail_errors.append(cleaned)
        except Exception as exc:
            self._append_log(f"[ERROR] Log stream interrupted: {exc}", stdout_log)
        finally:
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass
            rc = proc.wait()
            ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
            with self._lock:
                self.returncode = rc
                self.finished_at = ts
                # The run is over: drop the on-disk PID guard so the project
                # directory is immediately available again.
                self._clear_pid_file()
                was_paused = self._cancel_requested and rc in (0, 130, -15, 143)
                if rc != 0 and not was_paused:
                    summary_err = f"Pipeline exited with code {rc}." + (
                        f" Last output: {tail_errors[-1]}" if tail_errors else ""
                    )
                    self.last_error = summary_err
                else:
                    self.last_error = None
            if rc == 0:
                self._append_log(
                    f"[DONE] Pipeline completed cleanly (exit code 0) at {ts}.",
                    stdout_log,
                )
            elif was_paused:
                self._append_log(
                    f"[PAUSED] Pipeline paused cleanly (exit code {rc}) at {ts} — "
                    "checkpoint is ready to resume.",
                    stdout_log,
                )
            else:
                self._append_log(
                    f"[ERROR] Pipeline failed with exit code {rc} at {ts}.",
                    stdout_log,
                )

    def start(
        self,
        project_dir: Path,
        *,
        mode: str,
        stage: int | None = None,
        pdb_id: str | None = None,
        sample_only_from_checkpoint: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if self._is_running_unlocked():
                assert self.proc is not None
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"A pipeline job is already running (PID {self.proc.pid}, "
                        f"mode={self.mode}). Stop it first."
                    ),
                )

            abs_pdir = project_dir.resolve()

            # A detached pipeline from a previous (possibly crashed) GUI instance
            # may still own this project directory. Launching a second writer
            # would corrupt checkpoints/latest.ckpt and oracle_cache.jsonl.
            foreign_pid = self.external_run_pid(abs_pdir)
            if foreign_pid is not None:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"Another RxnForge pipeline (PID {foreign_pid}) is already "
                        f"running on this project directory, started by a different "
                        f"GUI session. Stop that process before starting a new run, "
                        f"or delete "
                        f"{self.pid_file_for(abs_pdir)} if you are certain it is stale."
                    ),
                )

            cmd = [
                sys.executable,
                "-m",
                "rxnforge",
                "--project-dir",
                str(abs_pdir),
                "--non-interactive",
            ]
            if mode == "smoke_test":
                cmd.append("--smoke-test")
                if pdb_id:
                    cmd.extend(["--pdb-id", pdb_id.upper()])
            elif mode == "full":
                cmd.append("--full")
            elif mode == "resume":
                cmd.append("--resume")
            elif mode == "stage":
                if stage not in (1, 2, 3, 4, 5):
                    raise HTTPException(
                        status_code=400, detail="stage must be 1..5 for mode='stage'."
                    )
                cmd.extend(["--stage", str(stage)])
            else:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported run mode '{mode}'.",
                )
            if sample_only_from_checkpoint:
                cmd.append("--sample-from-checkpoint")

            abs_pdir.mkdir(parents=True, exist_ok=True)
            stdout_log = abs_pdir / "gui_runner.log"
            now_ts = datetime.now().isoformat(timespec="seconds")

            self._log_buffer.clear()
            self._last_line = ""
            self.last_error = None
            self._cancel_requested = False
            self.project_dir = str(abs_pdir)
            self.mode = mode
            self.stage = stage
            self.started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            self.finished_at = None
            self.returncode = None
            self.last_command = cmd

            self._append_log(f"[CMD {now_ts}] {' '.join(cmd)}", stdout_log)

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["NO_COLOR"] = "1"
            env["TERM"] = "dumb"
            env["COLUMNS"] = "110"
            bin_dir = str(Path(sys.executable).resolve().parent)
            local_bin = str(Path.home() / ".local" / "bin")
            home_bin = str(Path.home() / "bin")
            extra_paths = [bin_dir, local_bin, home_bin]
            conda_pfx = os.environ.get("CONDA_PREFIX", "").strip()
            if conda_pfx:
                cbin = str(Path(conda_pfx) / "bin")
                if cbin not in extra_paths:
                    extra_paths.append(cbin)
            oe_bins = find_openeye_binaries()
            for bp in oe_bins.values():
                if bp:
                    p_dir = str(Path(bp).parent)
                    if p_dir not in extra_paths:
                        extra_paths.append(p_dir)
            oe_lic = find_openeye_license()
            if oe_lic and not env.get("OE_LICENSE"):
                env["OE_LICENSE"] = str(oe_lic)
            env["PATH"] = ":".join(extra_paths) + ":" + env.get("PATH", "")

            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(_workspace_root()),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    env=env,
                    start_new_session=True,
                )
            except Exception as exc:
                self.last_error = f"Failed to spawn pipeline subprocess: {exc}"
                self._append_log(f"[ERROR] {self.last_error}", stdout_log)
                raise HTTPException(status_code=500, detail=self.last_error) from exc

            self.proc = proc
            self._write_pid_file(abs_pdir, proc.pid)
            reader = threading.Thread(
                target=self._stream_stdout,
                args=(proc, stdout_log),
                daemon=True,
                name=f"rxnflow-log-reader-{proc.pid}",
            )
            reader.start()
            self._reader_thread = reader
            logger.info(
                "Started pipeline subprocess PID=%d cwd=%s",
                proc.pid,
                _workspace_root(),
            )
            return self._status_dict_unlocked()

    def get_logs_since(
        self, since_seq: int, project_dir: Path | None = None
    ) -> tuple[list[str], int]:
        """Return incremental live console lines and next sequence cursor."""
        req_dir = str(project_dir.resolve()) if project_dir is not None else ""
        with self._lock:
            if self._log_buffer and (not req_dir or req_dir == self.project_dir):
                lines = [ln for seq, ln in self._log_buffer if seq > since_seq]
                return lines, self._log_seq

        # Fallback when viewing an idle/historical project
        if project_dir is not None and since_seq == 0:
            for candidate in (
                project_dir / "gui_runner.log",
                project_dir / "pipeline.log",
            ):
                if candidate.is_file():
                    tail = _tail_log_lines(candidate, 250)
                    return tail, len(tail)
        return [], since_seq

    def cancel(self) -> dict[str, Any]:
        """Stop the running pipeline, escalating SIGTERM -> group SIGTERM -> SIGKILL.

        The escalation waits up to ~40 s. It deliberately runs with ``self._lock``
        RELEASED: holding the lock across those waits froze every other call that
        takes it (``status_dict``, ``get_logs_since``), and because the log
        WebSocket polls those from the event loop, pressing Stop used to stall the
        entire Uvicorn event loop - the UI appeared hung exactly when the user most
        needed feedback. The lock is taken only to claim the cancel and again to
        record the outcome.
        """
        # --- Phase 1: claim the cancellation under the lock -------------------
        with self._lock:
            if not self._is_running_unlocked():
                return {"cancelled": False, "message": "No active pipeline run."}
            assert self.proc is not None
            proc = self.proc
            pid = proc.pid
            try:
                pgid = os.getpgid(pid)
            except ProcessLookupError:
                return {"cancelled": False, "message": "Process already exited."}
            if self._cancel_requested:
                return {
                    "cancelled": False,
                    "message": "Cancellation already in progress.",
                    "pid": pid,
                }

            self._cancel_requested = True
            logger.warning(
                "Requesting graceful stop for pipeline PID=%d (PGID=%d)", pid, pgid
            )
            self._append_log(
                f"[WARN] Graceful stop requested (PID {pid}) — allowing up to 30s "
                "for active step & checkpoint save to checkpoints/latest.ckpt...",
                Path(self.project_dir) / "gui_runner.log" if self.project_dir else None,
            )

        # --- Phase 2: escalate WITHOUT the lock -------------------------------
        # 1. Send SIGTERM to lead Python process only so an active GPU Uni-Dock
        #    batch finishes cleanly and StudioRxnFlowTrainer writes latest.ckpt.
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            time.sleep(0.2)

        # 2. If still running after 30s, send SIGTERM to entire process group (8s)
        if proc.poll() is None:
            logger.warning("Escalating SIGTERM to process group PGID=%d", pgid)
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            pg_deadline = time.monotonic() + 8.0
            while time.monotonic() < pg_deadline:
                if proc.poll() is not None:
                    break
                time.sleep(0.2)

        # 3. Final SIGKILL cleanup so no orphaned GPU/worker processes survive
        if proc.poll() is None:
            logger.warning("Escalating to SIGKILL for PGID=%d", pgid)
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass

        # --- Phase 3: record the outcome under the lock -----------------------
        with self._lock:
            self.returncode = proc.poll()
            self.finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            self._clear_pid_file()
            return {
                "cancelled": True,
                "pid": pid,
                "returncode": self.returncode,
            }

    def status_dict(self) -> dict[str, Any]:
        with self._lock:
            return self._status_dict_unlocked()


# ---------------------------------------------------------------------------
# Pydantic request schemas
# ---------------------------------------------------------------------------
class CreateProjectRequest(BaseModel):
    project_dir: str = Field(..., min_length=1)
    preset: str = Field(default="standard")
    pdb_id: str = Field(default="1KE6")


class SaveConfigRequest(BaseModel):
    project_dir: str = Field(..., min_length=1)
    config: dict[str, Any]


class InspectPdbRequest(BaseModel):
    pdb_id: str = Field(..., min_length=4, max_length=8)
    project_dir: str | None = None


class VerifySmiRequest(BaseModel):
    block_smi_path: str = Field(..., min_length=1)


class RunPipelineRequest(BaseModel):
    project_dir: str = Field(..., min_length=1)
    mode: str = Field(default="resume")
    stage: int | None = None
    pdb_id: str | None = None
    config: dict[str, Any] | None = None
    sample_only_from_checkpoint: bool = False


class GenerateDocxRequest(BaseModel):
    project_dir: str = Field(..., min_length=1)
    title: str | None = None
    author: str | None = None
    affiliation: str | None = None


class OpenPyMolRequest(BaseModel):
    project_dir: str = Field(..., min_length=1)


class GenerateFiguresRequest(BaseModel):
    project_dir: str = Field(..., min_length=1)
    render_pymol: bool = Field(default=False)


class VerifyChemblRequest(BaseModel):
    project_dir: str | None = None
    mode: str = Field(default="auto")
    uniprot_id: str | None = None
    chembl_ids: str | None = None
    include_complexes: bool = Field(default=False)
    pchembl_cutoff: float = Field(default=6.0, ge=0.0, le=14.0)
    pdb_id: str | None = None
    selected_chains: list[str] = Field(default_factory=list)


class RemoveRecentRequest(BaseModel):
    project_dir: str = Field(..., min_length=1)


class MkdirRequest(BaseModel):
    parent_path: str = Field(..., min_length=1)
    folder_name: str = Field(..., min_length=1, max_length=120)


# ---------------------------------------------------------------------------
# FastAPI app factory
# ---------------------------------------------------------------------------
#: Hostnames accepted in the ``Host`` header. Anything else is a DNS-rebinding
#: attempt: an attacker-controlled domain that resolves to 127.0.0.1 would
#: otherwise become same-origin with this server and gain read access to
#: /api/fs/browse (a whole-filesystem lister) and every pose/report reader.
#: "testserver" is Starlette's TestClient default and is accepted so the test
#: suite exercises the real middleware rather than bypassing it.
_ALLOWED_HOSTNAMES = frozenset(
    {"127.0.0.1", "localhost", "::1", "[::1]", "testserver"}
)
#: Methods that change server-side state and therefore require an Origin check.
_MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def _hostname_of(raw_host: str) -> str:
    """Strip the optional ``:port`` suffix from a Host/Origin authority."""
    host = raw_host.strip().lower()
    if host.startswith("["):  # bracketed IPv6 literal, e.g. [::1]:8000
        end = host.find("]")
        if end != -1:
            return host[: end + 1]
        return host
    return host.rsplit(":", 1)[0] if ":" in host else host


def _origin_hostname(origin: str) -> str | None:
    """Extract the hostname from an Origin/Referer URL, or None if unparseable."""
    raw = origin.strip()
    if not raw or raw == "null":
        return None
    if "//" not in raw:
        return None
    authority = raw.split("//", 1)[1].split("/", 1)[0]
    return _hostname_of(authority) if authority else None


def install_localhost_guard(app: FastAPI) -> None:
    """Block DNS rebinding and cross-origin CSRF against the local GUI server.

    The GUI ships with no authentication because it binds to loopback, but two
    classes of attack survive that:

    * **DNS rebinding** - a page on ``evil.example`` whose DNS is re-pointed at
      127.0.0.1 becomes same-origin with this server, so every GET (including
      ``/api/fs/browse`` and the pose/report file readers) is readable by the
      attacker. Rejecting unexpected ``Host`` headers closes this.
    * **Cross-origin CSRF** - FastAPI's JSON endpoints are incidentally
      protected because a cross-origin ``application/json`` POST triggers a
      preflight that no CORS policy answers. Bodyless POSTs
      (``/api/shutdown``, ``/api/pipeline/cancel``) and the ``multipart/form-data``
      upload (``/api/stage4/upload-admet``) are CORS-"simple" requests that need
      no preflight, so any page the user visits could kill a multi-day GPU
      campaign or write an attacker-controlled CSV. Requiring a same-origin
      ``Origin``/``Referer`` on state-changing methods closes this.
    """

    @app.middleware("http")
    async def _localhost_guard(request: Request, call_next: Any) -> Any:
        host_header = request.headers.get("host", "")
        if host_header and _hostname_of(host_header) not in _ALLOWED_HOSTNAMES:
            return JSONResponse(
                status_code=403,
                content={
                    "detail": (
                        "Host header not permitted. RxnForge's GUI only accepts "
                        "loopback hostnames (127.0.0.1 / localhost / [::1]). "
                        "This request was blocked as a possible DNS-rebinding "
                        "attempt."
                    )
                },
            )

        if request.method.upper() in _MUTATING_METHODS:
            origin = request.headers.get("origin") or request.headers.get("referer")
            if origin:
                origin_host = _origin_hostname(origin)
                if origin_host is None or origin_host not in _ALLOWED_HOSTNAMES:
                    return JSONResponse(
                        status_code=403,
                        content={
                            "detail": (
                                "Cross-origin state-changing request blocked. "
                                "RxnForge's GUI only accepts same-origin "
                                "requests from the local workbench UI."
                            )
                        },
                    )

        return await call_next(request)


def create_app(
    *,
    default_project_dir: str | Path | None = None,
    shutdown_callback: Callable[[], None] | None = None,
    recent_registry_path: str | Path | None = None,
) -> FastAPI:
    """Create and configure the RxnForge FastAPI web/desktop application."""
    app = FastAPI(
        title="RxnForge",
        version=__version__,
        description="Synthesis-Aware De Novo Drug Design Workbench & 3D Pose Studio",
    )
    install_localhost_guard(app)
    runner = PipelineRunner()
    registry = RecentProjectsRegistry(
        Path(recent_registry_path) if recent_registry_path else None
    )
    app.state.runner = runner
    app.state.registry = registry
    default_proj = (
        str(Path(default_project_dir).expanduser().resolve())
        if default_project_dir
        else ""
    )

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    if ASSETS_DIR.is_dir():
        app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        idx_file = STATIC_DIR / "index.html"
        if not idx_file.is_file():
            raise HTTPException(status_code=500, detail="GUI index.html not found.")
        return FileResponse(idx_file)

    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "workspace_root": str(_workspace_root()),
            "default_project_dir": default_proj,
            "stage_names": STAGE_NAMES,
        }

    @app.get("/api/hardware")
    def api_hardware(project_dir: str | None = Query(default=None)) -> dict[str, Any]:
        hw = detect_hardware()
        if project_dir and project_dir.strip():
            try:
                p_req = _resolve_project_dir(project_dir)
            except HTTPException:
                p_req = _workspace_root()
            disk_target = _nearest_existing_dir(p_req)
        else:
            disk_target = _workspace_root()
        try:
            usage = shutil.disk_usage(str(disk_target))
        except OSError:
            disk_target = _workspace_root()
            usage = shutil.disk_usage(str(disk_target))
        data = asdict(hw)
        data["disk_total_gb"] = round(usage.total / (1024**3), 2)
        data["disk_free_gb"] = round(usage.free / (1024**3), 2)
        data["disk_mount_label"] = _mount_label_for_path(disk_target)
        data["disk_checked_path"] = str(disk_target)
        return data

    @app.get("/api/docking/engines")
    def api_docking_engines() -> dict[str, Any]:
        """Return live availability and metadata for all 5 docking engines."""
        engines = [av.to_dict() for av in list_docking_engines()]
        return {"engines": engines}

    @app.get("/api/about")
    def api_about() -> dict[str, Any]:
        def _pkg_ver(name: str) -> str:
            try:
                return importlib_metadata.version(name)
            except Exception:
                return "—"

        ob_ver = "—"
        try:
            from openbabel import openbabel as ob  # type: ignore[import-untyped]

            ob_ver = str(ob.OBReleaseVersion())
        except Exception:
            pass

        pb_ver = "—"
        try:
            import posebusters  # type: ignore[import-untyped]

            pb_ver = str(getattr(posebusters, "__version__", "installed"))
        except Exception:
            pass

        rd_ver = "—"
        try:
            import rdkit  # type: ignore[import-untyped]

            rd_ver = str(rdkit.__version__)
        except Exception:
            pass

        eng_av = {av.engine_id: av for av in list_docking_engines()}
        tools = [
            {"name": "RxnForge", "version": f"v{__version__}"},
            {"name": "Python", "version": platform.python_version()},
            {"name": "RxnFlow", "version": _pkg_ver("rxnflow")},
            {"name": "PyTorch", "version": _pkg_ver("torch")},
            {"name": "RDKit", "version": rd_ver},
            {"name": "Meeko", "version": _pkg_ver("meeko")},
            {"name": "Open Babel", "version": ob_ver},
            {"name": "PoseBusters", "version": pb_ver},
            {"name": "PLIP", "version": _pkg_ver("plip")},
            {"name": "ProLIF", "version": _pkg_ver("prolif")},
            {
                "name": "Uni-Dock (Vina / Vinardo)",
                "version": eng_av["unidock_vina"].version
                if eng_av["unidock_vina"].ready
                else "not found",
            },
            {
                "name": "AutoGrid4 / Uni-Dock AD4",
                "version": eng_av["unidock_ad4"].version
                if eng_av["unidock_ad4"].ready
                else "not found",
            },
            {
                "name": "PLANTS (CHEMPLP)",
                "version": eng_av["plants_chemplp"].version
                if eng_av["plants_chemplp"].ready
                else "not found",
            },
            {
                "name": "OpenEye FRED",
                "version": eng_av["openeye_fred"].version
                if eng_av["openeye_fred"].ready
                else "not found",
            },
            {
                "name": "GNINA",
                "version": "installed" if shutil.which("gnina") else "not found",
            },
        ]
        cm = CitationManager()
        cm.cite(
            "rxnforge",
            "rxnflow",
            "unidock",
            "vina2021",
            "vinardo",
            "gnina",
            "posebusters",
            "plip2025",
            "3dmol",
        )
        bibtex = cm.render_bibtex()
        summary = (
            f"De novo synthesis-aware drug design was performed using RxnForge "
            f"v{__version__} integrating RxnFlow v2 ({_pkg_ver('rxnflow')}), "
            f"multi-engine docking (GPU Uni-Dock Vina/Vinardo/AD4, optional "
            f"PLANTS & OpenEye FRED), GNINA CNN rescoring, PoseBusters ({pb_ver}), "
            f"PLIP ({_pkg_ver('plip')}), RDKit ({rd_ver}), and 3Dmol.js."
        )
        rxn_cit = CITATIONS["rxnforge"]
        return {
            "version": __version__,
            "author": "Moaz Hosny Taha",
            "author_orcid": rxn_cit.author_orcid,
            "repository_url": rxn_cit.url,
            "doi": rxn_cit.doi,
            "tools": tools,
            "bibtex": bibtex,
            "software_summary": summary,
        }

    # ------------------------------------------------------------------
    # Visual Filesystem & External Drive Browser
    # ------------------------------------------------------------------
    @app.get("/api/fs/browse")
    def api_fs_browse(
        path: str | None = Query(default=None),
        mode: str = Query(default="dir"),
    ) -> dict[str, Any]:
        mode_clean = str(mode or "dir").strip().lower()
        if mode_clean not in _FS_EXTS_BY_MODE:
            raise HTTPException(
                status_code=400,
                detail="mode must be 'dir', 'smi', 'actives', or 'oedu'.",
            )

        note = ""
        if path and path.strip():
            req_p = Path(path.strip()).expanduser()
            if not req_p.is_absolute():
                req_p = _workspace_root() / req_p
            if not req_p.exists():
                cur = _nearest_existing_dir(req_p)
                note = f"Path not found; showing nearest existing folder: {cur}"
            elif req_p.is_file():
                cur = req_p.parent.resolve()
            else:
                cur = req_p.resolve()
        else:
            cur = Path.home().resolve()

        exts = _FS_EXTS_BY_MODE[mode_clean]
        directories: list[dict[str, Any]] = []
        files: list[dict[str, Any]] = []
        try:
            for entry in cur.iterdir():
                name = entry.name
                if name.startswith(".") or name.lower() in _SYSTEM_SKIP_DIRS:
                    continue
                try:
                    st = entry.stat()
                    mod_iso = datetime.fromtimestamp(
                        st.st_mtime, tz=timezone.utc
                    ).strftime("%Y-%m-%d %H:%M")
                    if entry.is_dir():
                        directories.append(
                            {
                                "name": name,
                                "path": str(entry.resolve()),
                                "modified": mod_iso,
                            }
                        )
                    elif exts and entry.is_file() and entry.suffix.lower() in exts:
                        files.append(
                            {
                                "name": name,
                                "path": str(entry.resolve()),
                                "size_bytes": int(st.st_size),
                                "size_human": _human_size(int(st.st_size)),
                                "modified": mod_iso,
                            }
                        )
                except OSError:
                    # Silently skip permission-denied or broken symlink entries
                    continue
        except OSError as exc:
            note = f"Could not read folder contents: {exc}"

        directories.sort(key=lambda x: x["name"].lower())
        files.sort(key=lambda x: x["name"].lower())

        # Clickable breadcrumbs from filesystem root to current path
        breadcrumbs: list[dict[str, str]] = []
        acc = Path(cur.anchor) if cur.anchor else Path("/")
        breadcrumbs.append({"name": cur.anchor or "/", "path": str(acc)})
        for part in cur.parts[1:]:
            acc = acc / part
            breadcrumbs.append({"name": part, "path": str(acc)})

        parent_path = str(cur.parent) if cur.parent != cur else None
        return {
            "current_path": str(cur),
            "parent_path": parent_path,
            "breadcrumbs": breadcrumbs,
            "quick_roots": _detect_quick_roots(),
            "directories": directories,
            "files": files,
            "mode": mode_clean,
            "note": note,
        }

    @app.post("/api/fs/mkdir")
    def api_fs_mkdir(req: MkdirRequest) -> dict[str, Any]:
        fname = req.folder_name.strip()
        if (
            not fname
            or fname.startswith(".")
            or fname in (".", "..")
            or "/" in fname
            or "\\" in fname
            or ".." in fname
            or not _SAFE_FOLDER_RE.match(fname)
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    "Invalid folder name. Use letters, digits, spaces, '.', '_', or '-' "
                    "(cannot start with '.' or contain path separators or '..')."
                ),
            )
        parent = Path(req.parent_path.strip()).expanduser()
        if not parent.is_absolute():
            parent = _workspace_root() / parent
        try:
            parent_res = parent.resolve()
        except OSError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not parent_res.is_dir():
            raise HTTPException(
                status_code=404, detail=f"Parent directory not found: {parent_res}"
            )
        dest = (parent_res / fname).resolve()
        if dest.parent != parent_res:
            raise HTTPException(
                status_code=403, detail="Folder path escapes parent directory."
            )
        try:
            dest.mkdir(parents=False, exist_ok=True)
        except OSError as exc:
            raise HTTPException(
                status_code=500, detail=f"Could not create folder: {exc}"
            ) from exc
        return {"path": str(dest), "name": dest.name}

    @app.get("/api/preflight")
    def api_preflight(project_dir: str | None = None) -> dict[str, Any]:
        pdir = _resolve_project_dir(project_dir) if project_dir else None
        hw, checks = run_preflight_checks(pdir)
        return {
            "hardware": asdict(hw),
            "checks": [asdict(c) for c in checks],
            "passed": sum(1 for c in checks if c.installed),
            "total": len(checks),
        }

    @app.post("/api/shutdown")
    def api_shutdown() -> dict[str, Any]:
        runner.cancel()
        if shutdown_callback is not None:
            threading.Timer(0.25, shutdown_callback).start()
        return {"status": "shutting_down"}

    # ------------------------------------------------------------------
    # Projects & Configuration (Workspace + External Drive Registry)
    # ------------------------------------------------------------------
    def _summarize_project_dir(
        pdir: Path,
        *,
        last_opened: str = "",
        is_running: bool = False,
    ) -> dict[str, Any]:
        runs_root = (_workspace_root() / "runs").resolve()
        is_external, parent_hint = _parent_hint_for_path(pdir, runs_root)
        state = PipelineState.load(pdir)
        cfg_file = pdir / "run_config.yaml"
        pdb_id = ""
        if cfg_file.is_file():
            try:
                cfg = StudioConfig.load_yaml(cfg_file)
                pdb_id = cfg.stage1.pdb_id
            except Exception:
                pass
        stages_summary = {
            str(i): {
                "name": STAGE_NAMES[i],
                "status": state.get_stage(i).status,
                "summary": state.get_stage(i).summary,
            }
            for i in range(1, 6)
        }
        completed = sum(
            1 for i in range(1, 6) if state.get_stage(i).status == "completed"
        )
        try:
            rel_label = str(pdir.relative_to(_workspace_root()))
        except ValueError:
            rel_label = str(pdir)
        sort_ts = max(str(state.updated_at or ""), str(last_opened or ""))
        ckpt_info = inspect_stage3_checkpoint(pdir)
        return {
            "name": pdir.name,
            "project_dir": str(pdir),
            "label": rel_label,
            "pdb_id": pdb_id,
            "updated_at": sort_ts,
            "last_opened": last_opened,
            "completed_stages": completed,
            "stages": stages_summary,
            "has_stage5": (pdir / "stage5_redock" / "consensus_docking.csv").is_file(),
            "has_docx": (pdir / "stage5_redock" / "final_report.docx").is_file(),
            "is_external": is_external,
            "mounted": True,
            "parent_hint": parent_hint,
            "is_running": is_running,
            "stage3_checkpoint": ckpt_info,
        }

    @app.get("/api/projects")
    def api_projects() -> dict[str, Any]:
        runs_root = (_workspace_root() / "runs").resolve()
        reg_data = registry.read()
        last_active = reg_data.get("last_active_project")
        reg_by_path: dict[str, dict[str, Any]] = {}
        for entry in reg_data.get("projects") or []:
            if isinstance(entry, dict) and entry.get("path"):
                reg_by_path[str(entry["path"])] = entry

        running_dir = ""
        r_status = runner.status_dict()
        if r_status.get("running") and r_status.get("project_dir"):
            running_dir = str(Path(r_status["project_dir"]).resolve())

        merged_paths: dict[str, Path] = {}
        # 1. Active running project & explicit CLI default
        for special in (running_dir, default_proj):
            if special:
                sp = Path(special)
                if sp.is_dir():
                    merged_paths[str(sp.resolve())] = sp.resolve()

        # 2. Persistent recent registry (including external mounts)
        unmounted_items: list[dict[str, Any]] = []
        for raw_p, rec in reg_by_path.items():
            p_obj = Path(raw_p)
            try:
                exists = p_obj.is_dir()
            except OSError:
                exists = False
            if exists:
                rp = str(p_obj.resolve())
                merged_paths[rp] = p_obj.resolve()
            else:
                _, parent_hint = _parent_hint_for_path(p_obj, runs_root)
                unmounted_items.append(
                    {
                        "name": str(rec.get("name") or p_obj.name or raw_p),
                        "project_dir": raw_p,
                        "label": raw_p,
                        "pdb_id": str(rec.get("target_pdb") or ""),
                        "updated_at": str(rec.get("last_opened") or ""),
                        "last_opened": str(rec.get("last_opened") or ""),
                        "completed_stages": 0,
                        "stages": {},
                        "has_stage5": False,
                        "has_docx": False,
                        "is_external": True,
                        "mounted": False,
                        "parent_hint": parent_hint,
                        "is_running": False,
                    }
                )

        # 3. Workspace runs/ directory
        if runs_root.is_dir():
            for child in sorted(runs_root.iterdir()):
                try:
                    if child.is_dir() and (
                        (child / "run_config.yaml").is_file()
                        or (child / "pipeline_state.json").is_file()
                    ):
                        rp = str(child.resolve())
                        merged_paths[rp] = child.resolve()
                except OSError:
                    continue

        items: list[dict[str, Any]] = []
        for rp, p_obj in merged_paths.items():
            rec = reg_by_path.get(rp, {})
            summary = _summarize_project_dir(
                p_obj,
                last_opened=str(rec.get("last_opened") or ""),
                is_running=(rp == running_dir),
            )
            summary["is_last_active"] = bool(last_active and rp == last_active)
            items.append(summary)

        for u_item in unmounted_items:
            u_item["is_last_active"] = bool(
                last_active and u_item["project_dir"] == last_active
            )
            items.append(u_item)

        items.sort(
            key=lambda x: (
                1 if x.get("is_running") else 0,
                1 if x.get("mounted") else 0,
                x.get("updated_at") or "",
            ),
            reverse=True,
        )
        return {
            "projects": items,
            "runs_root": str(runs_root),
            "last_active_project": last_active,
        }

    @app.post("/api/projects/remove-recent")
    def api_projects_remove_recent(req: RemoveRecentRequest) -> dict[str, Any]:
        removed = registry.remove(req.project_dir)
        return {"removed": removed, "project_dir": req.project_dir}

    @app.post("/api/projects/create")
    def api_projects_create(req: CreateProjectRequest) -> dict[str, Any]:
        pdir = _resolve_project_dir(req.project_dir)
        hw = detect_hardware()
        pdb_id = req.pdb_id.strip().upper() or "1KE6"

        if req.preset == "smoke_test":
            cfg = StudioConfig.smoke_test_preset(project_dir=pdir, pdb_id=pdb_id, hw=hw)
        elif req.preset == "thorough":
            cfg = StudioConfig.with_hardware_defaults(project_dir=pdir, hw=hw)
            cfg.stage1.pdb_id = pdb_id
            cfg.stage1.redock_search_mode = "detail"
            cfg.stage2.max_reactions = 3
            cfg.stage3.num_steps = 2500
            cfg.stage3.search_mode = "balance"
            cfg.stage3.num_samples = 10000
            cfg.stage4.top_n_candidates = 50
            cfg.stage5.redock_search_mode = "detail"
            cfg.stage5.redock_num_modes = 9
        else:
            cfg = StudioConfig.with_hardware_defaults(project_dir=pdir, hw=hw)
            cfg.stage1.pdb_id = pdb_id

        pdir.mkdir(parents=True, exist_ok=True)
        cfg.save_yaml()
        state = PipelineState.load(pdir)
        state.save()
        registry.register(pdir, target_pdb=cfg.stage1.pdb_id, set_last_active=True)
        return {
            "project_dir": str(pdir),
            "config": cfg.to_dict(),
            "summary": _summarize_project_dir(pdir),
        }

    @app.get("/api/projects/load")
    def api_projects_load(project_dir: str = Query(...)) -> dict[str, Any]:
        pdir = _resolve_project_dir(project_dir)
        if not pdir.exists():
            # Guard against unmounted external drive paths (never fake-load them)
            parts = pdir.parts
            if len(parts) >= 3 and parts[1] in ("media", "mnt"):
                raise HTTPException(
                    status_code=404,
                    detail=f"External drive or folder is not mounted: {pdir}",
                )
        hw = detect_hardware()
        cfg_file = pdir / "run_config.yaml"
        if cfg_file.is_file():
            cfg = StudioConfig.load_yaml(cfg_file)
            cfg.project_dir = str(pdir)
        else:
            cfg = StudioConfig.with_hardware_defaults(project_dir=pdir, hw=hw)
        state = PipelineState.load(pdir)
        if pdir.is_dir():
            registry.register(pdir, target_pdb=cfg.stage1.pdb_id, set_last_active=True)

        s1_val = _read_json_safe(pdir / "stage1_target" / "stage1_validation.json")
        s2_specs = _read_json_safe(pdir / "stage2_env" / "chemical_space_specs.json")
        s3_metrics = _read_csv_rows(pdir / "stage3_train" / "training_metrics.csv", 2000)
        s4_funnel = _read_csv_rows(pdir / "stage4_filter" / "funnel_attrition.csv", 100)
        s5_consensus = _read_csv_rows(
            pdir / "stage5_redock" / "consensus_docking.csv", 200
        )
        s5_inter = _read_csv_rows(pdir / "stage5_redock" / "interaction_matrix.csv", 300)

        artifacts = {
            "has_pose_catalog": (pdir / "stage5_redock" / "pose_catalog.json").is_file()
            or (pdir / "stage5_redock" / "consensus_docking.csv").is_file(),
            "has_convergence": (
                pdir / "stage3_train" / "convergence_curves.png"
            ).is_file(),
            "has_docx": (pdir / "stage5_redock" / "final_report.docx").is_file(),
            "has_md": (pdir / "stage5_redock" / "final_report.md").is_file(),
            "has_bib": (pdir / "stage5_redock" / "references.bib").is_file(),
            "has_tex": (pdir / "stage4_filter" / "funnel_attrition.tex").is_file(),
            "has_top_csv": (pdir / "stage4_filter" / "top_candidates.csv").is_file(),
            "has_pymol_pml": (
                pdir / "stage5_redock" / "visualize_top_leads.pml"
            ).is_file(),
            "has_admet_smi": (pdir / "stage4_filter" / "admetlab3_upload.smi").is_file(),
            "has_swiss_smi": (pdir / "stage4_filter" / "swissadme_upload.smi").is_file(),
            "has_figures_manifest": (
                pdir / "stage5_redock" / "figures" / "figures_manifest.json"
            ).is_file(),
            "has_figures_zip": (
                pdir / "stage5_redock" / "figures" / "figures_bundle.zip"
            ).is_file(),
        }

        s3_ckpt = inspect_stage3_checkpoint(pdir, target_steps=cfg.stage3.num_steps)
        return {
            "project_dir": str(pdir),
            "config": cfg.to_dict(),
            "state": {
                "project_dir": str(pdir),
                "updated_at": state.updated_at,
                "next_stage": state.next_stage_to_run(),
                "stages": {
                    str(i): {
                        "name": STAGE_NAMES[i],
                        **asdict(state.get_stage(i)),
                    }
                    for i in range(1, 6)
                },
            },
            "stage1_validation": s1_val,
            "stage2_specs": s2_specs,
            "stage3_checkpoint": s3_ckpt,
            "training_metrics": s3_metrics,
            "funnel_attrition": s4_funnel,
            "consensus_docking": s5_consensus,
            "interaction_matrix": s5_inter,
            "artifacts": artifacts,
            "runner": runner.status_dict(),
        }

    @app.post("/api/projects/config")
    def api_projects_save_config(req: SaveConfigRequest) -> dict[str, Any]:
        pdir = _resolve_project_dir(req.project_dir)
        try:
            cfg, saved = _normalize_and_save_config(pdir, req.config)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        registry.register(pdir, target_pdb=cfg.stage1.pdb_id, set_last_active=True)
        return {"saved": str(saved), "config": cfg.to_dict()}

    @app.post("/api/stage2/verify-smi")
    def api_verify_smi(req: VerifySmiRequest) -> dict[str, Any]:
        resolved = Path(_resolve_abs_file_path(req.block_smi_path) or "")
        if not resolved.is_file():
            return {
                "exists": False,
                "valid": False,
                "resolved_path": str(resolved),
                "line_count": 0,
                "valid_sample_count": 0,
                "sample_checked": 0,
                "is_demo_5k": False,
                "catalog_label": "File not found",
                "error": f"Building-block .smi file not found: {resolved}",
            }

        from rdkit import Chem

        line_count = 0
        sample_checked = 0
        valid_sample = 0
        try:
            with resolved.open("r", encoding="utf-8", errors="ignore") as fh:
                for raw in fh:
                    ln = raw.strip()
                    if not ln or ln.startswith("#"):
                        continue
                    line_count += 1
                    if sample_checked < 25:
                        sample_checked += 1
                        smi = ln.split()[0]
                        if Chem.MolFromSmiles(smi) is not None:
                            valid_sample += 1
        except Exception as exc:
            return {
                "exists": True,
                "valid": False,
                "resolved_path": str(resolved),
                "line_count": 0,
                "valid_sample_count": 0,
                "sample_checked": 0,
                "is_demo_5k": False,
                "catalog_label": "Unreadable file",
                "error": str(exc),
            }

        is_demo = resolved.name == "example_5k.smi" or (
            "building_blocks/example_5k" in str(resolved).replace("\\", "/")
        )
        valid = line_count > 0 and valid_sample > 0
        label = (
            f"Demo 5k Catalog ({line_count:,} blocks)"
            if is_demo
            else f"Custom Catalog ({line_count:,} blocks)"
        )
        return {
            "exists": True,
            "valid": valid,
            "resolved_path": str(resolved),
            "line_count": line_count,
            "valid_sample_count": valid_sample,
            "sample_checked": sample_checked,
            "is_demo_5k": is_demo,
            "catalog_label": label,
            "error": None if valid else "No valid SMILES detected in first 25 rows.",
        }

    # ------------------------------------------------------------------
    # Stage 1 Interactive PDB Inspector & Stage 4 External ADMET Upload
    # ------------------------------------------------------------------
    @app.post("/api/stage1/inspect-pdb")
    def api_inspect_pdb(req: InspectPdbRequest) -> dict[str, Any]:
        pid = req.pdb_id.strip().upper()
        if len(pid) != 4 or not pid.isalnum():
            raise HTTPException(
                status_code=400, detail="PDB ID must be a 4-character alphanumeric code."
            )
        if req.project_dir:
            raw_dir = _resolve_project_dir(req.project_dir) / "stage1_target" / "raw"
        else:
            raw_dir = _workspace_root() / "runs" / "_pdb_cache"
        try:
            meta = fetch_rcsb_metadata(pid)
            struct_path = download_pdb_structure(pid, raw_dir)
            structure = load_structure(struct_path)
            summary = inspect_structure(
                structure, ligand_names=meta.get("ligand_names", {})
            )
            waters: list[dict[str, Any]] = []
            if summary.ligands:
                top_lig = summary.ligands[0]
                sel_chains = [top_lig.chain_id]
                w_list = find_binding_site_waters(
                    structure, top_lig, sel_chains, cutoff_angstrom=4.5
                )
                waters = [
                    {
                        "key": w.key,
                        "chain_id": w.chain_id,
                        "resseq": w.resseq,
                        "min_dist": w.min_dist_to_ligand,
                    }
                    for w in w_list[:20]
                ]
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return {
            "pdb_id": pid,
            "metadata": meta,
            "chains": [asdict(c) for c in summary.chains],
            "ligands": [{**asdict(lig), "key": lig.key} for lig in summary.ligands],
            "metals_cofactors": [
                {**asdict(m), "key": m.key} for m in summary.metals_cofactors
            ],
            "pocket_waters": waters,
            "solvents_ignored": summary.solvents_ignored,
            "water_count": summary.water_count,
        }

    @app.post("/api/stage4/upload-admet")
    async def api_upload_admet(
        project_dir: Annotated[str, Form(...)],
        file: Annotated[UploadFile, File(...)],
    ) -> dict[str, Any]:
        pdir = _resolve_project_dir(project_dir)
        fname = Path(file.filename or "admet_results.csv").name
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", fname)
        if not safe_name.lower().endswith(".csv"):
            raise HTTPException(status_code=400, detail="Only .csv files are supported.")

        dest = _safe_project_file(
            pdir, pdir / "stage4_filter" / "external_admet" / safe_name
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        content = await file.read()
        if len(content) > 50 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="CSV file exceeds 50 MB limit.")
        dest.write_bytes(content)

        cfg_file = pdir / "run_config.yaml"
        if cfg_file.is_file():
            cfg = StudioConfig.load_yaml(cfg_file)
            cfg.stage4.admet_external_csv = str(dest)
            cfg.save_yaml()

        preview = _read_csv_rows(dest, max_rows=5)
        return {
            "saved_path": str(dest),
            "filename": safe_name,
            "preview_rows": len(preview),
            "columns": list(preview[0].keys()) if preview else [],
        }

    @app.post("/api/stage4/verify-chembl")
    def api_verify_chembl(req: VerifyChemblRequest) -> dict[str, Any]:
        mode = str(req.mode or "auto").strip().lower()
        if mode not in ("auto", "uniprot", "chembl", "local_file", "skip"):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported novelty source mode: {req.mode}",
            )
        if mode in ("local_file", "skip"):
            return {
                "resolution_source": mode,
                "queried_uniprot_ids": [],
                "resolved_targets": [],
                "candidates": [],
                "total_activity_records": 0,
                "pchembl_cutoff": req.pchembl_cutoff,
                "warning": "",
            }

        uniprot_ids: list[str] = []
        if mode == "auto":
            pdb_id = (req.pdb_id or "").strip().upper()
            sel_chains = [str(c).strip() for c in req.selected_chains if str(c).strip()]
            if req.project_dir:
                try:
                    pdir = _resolve_project_dir(req.project_dir)
                    val_p = pdir / "stage1_target" / "stage1_validation.json"
                    if val_p.is_file():
                        vd = json.loads(val_p.read_text(encoding="utf-8"))
                        for key in ("selected_chain_uniprot_ids", "entry_uniprot_ids"):
                            for u in vd.get(key) or []:
                                us = str(u or "").strip().upper()
                                if us and us not in uniprot_ids:
                                    uniprot_ids.append(us)
                        if not pdb_id and vd.get("pdb_id"):
                            pdb_id = str(vd["pdb_id"]).strip().upper()
                        if not sel_chains and vd.get("selected_chains"):
                            sel_chains = [str(c) for c in vd["selected_chains"]]
                    cfg_p = pdir / "run_config.yaml"
                    if cfg_p.is_file():
                        cfg = StudioConfig.load_yaml(cfg_p)
                        if not pdb_id and cfg.stage1.pdb_id:
                            pdb_id = cfg.stage1.pdb_id.strip().upper()
                        if not sel_chains and cfg.stage1.selected_chains:
                            sel_chains = list(cfg.stage1.selected_chains)
                        if cfg.stage1.uniprot_id and not uniprot_ids:
                            uniprot_ids.append(cfg.stage1.uniprot_id.strip().upper())
                except Exception:
                    pass

            # Enrich live from RCSB + PDBe SIFTS if PDB ID is set without multi-UniProt
            if pdb_id and len(pdb_id) == 4 and pdb_id.isalnum() and len(uniprot_ids) <= 1:
                try:
                    meta = fetch_rcsb_metadata(pdb_id)
                    c2u = meta.get("chains_to_uniprots") or {}
                    live_ups: list[str] = []
                    for ch in sel_chains:
                        for u in c2u.get(ch) or []:
                            if u not in live_ups:
                                live_ups.append(u)
                    if not live_ups:
                        live_ups = list(meta.get("uniprot_ids") or [])
                    for u in live_ups:
                        us = str(u or "").strip().upper()
                        if us and us not in uniprot_ids:
                            uniprot_ids.append(us)
                except Exception as exc:
                    logger.debug(
                        "Live PDB metadata enrich skipped for %s: %s", pdb_id, exc
                    )

        try:
            res = resolve_chembl_targets(
                uniprot_ids,
                mode=mode,
                manual_uniprot=req.uniprot_id,
                manual_chembl_ids=req.chembl_ids,
                include_complexes=req.include_complexes,
                min_pchembl=req.pchembl_cutoff,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=502, detail=f"ChEMBL API lookup failed: {exc}"
            ) from exc

        total_records = sum(
            int(t.get("active_count", 0)) for t in (res.get("resolved_targets") or [])
        )
        return {
            **res,
            "total_activity_records": total_records,
            "pchembl_cutoff": req.pchembl_cutoff,
        }

    # ------------------------------------------------------------------
    # Pipeline Execution, Cancellation & Live Log Streaming (WS + HTTP)
    # ------------------------------------------------------------------
    @app.post("/api/pipeline/run")
    def api_pipeline_run(req: RunPipelineRequest) -> dict[str, Any]:
        pdir = _resolve_project_dir(req.project_dir)
        pdir.mkdir(parents=True, exist_ok=True)
        pdb_reg = req.pdb_id or ""
        if req.config is not None and req.mode != "smoke_test":
            try:
                saved_cfg, _ = _normalize_and_save_config(pdir, req.config)
                pdb_reg = saved_cfg.stage1.pdb_id
            except Exception as exc:
                raise HTTPException(
                    status_code=422,
                    detail=f"Invalid configuration before run: {exc}",
                ) from exc
        elif req.mode != "smoke_test" and not (pdir / "run_config.yaml").is_file():
            hw = detect_hardware()
            cfg = StudioConfig.with_hardware_defaults(project_dir=pdir, hw=hw)
            if req.pdb_id:
                cfg.stage1.pdb_id = req.pdb_id.strip().upper()
            cfg.save_yaml()
            pdb_reg = cfg.stage1.pdb_id
        elif (pdir / "run_config.yaml").is_file():
            try:
                pdb_reg = StudioConfig.load_yaml(pdir / "run_config.yaml").stage1.pdb_id
            except Exception:
                pass

        registry.register(pdir, target_pdb=pdb_reg, set_last_active=True)
        return runner.start(
            pdir,
            mode=req.mode,
            stage=req.stage,
            pdb_id=req.pdb_id,
            sample_only_from_checkpoint=req.sample_only_from_checkpoint,
        )

    @app.get("/api/pipeline/logs")
    def api_pipeline_logs(
        project_dir: str = Query(...),
        since: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        pdir = _resolve_project_dir(project_dir)
        lines, next_since = runner.get_logs_since(since, pdir)
        state = PipelineState.load(pdir)
        return {
            "lines": lines,
            "next_since": next_since,
            "runner": runner.status_dict(),
            "stages": {
                str(i): {
                    "name": STAGE_NAMES[i],
                    **asdict(state.get_stage(i)),
                }
                for i in range(1, 6)
            },
            "stage3_checkpoint": inspect_stage3_checkpoint(pdir),
            "training_metrics": _read_csv_rows(
                pdir / "stage3_train" / "training_metrics.csv", 2000
            ),
        }

    @app.get("/api/pipeline/status")
    def api_pipeline_status(project_dir: str | None = None) -> dict[str, Any]:
        target_str = project_dir or runner.project_dir
        payload: dict[str, Any] = {"runner": runner.status_dict()}
        if target_str:
            pdir = _resolve_project_dir(target_str)
            state = PipelineState.load(pdir)
            payload["stages"] = {
                str(i): {
                    "name": STAGE_NAMES[i],
                    **asdict(state.get_stage(i)),
                }
                for i in range(1, 6)
            }
            payload["stage3_checkpoint"] = inspect_stage3_checkpoint(pdir)
            lines, next_since = runner.get_logs_since(0, pdir)
            payload["log_tail"] = lines[-150:]
            payload["next_since"] = next_since
            payload["training_metrics"] = _read_csv_rows(
                pdir / "stage3_train" / "training_metrics.csv", 2000
            )
        return payload

    @app.post("/api/pipeline/cancel")
    def api_pipeline_cancel() -> dict[str, Any]:
        return runner.cancel()

    @app.websocket("/ws/logs")
    async def ws_logs(websocket: WebSocket, project_dir: str = Query(...)) -> None:
        await websocket.accept()
        try:
            pdir = _resolve_project_dir(project_dir)
        except HTTPException:
            await websocket.close(code=1008)
            return

        # Every item below touches a lock or the disk (PipelineState.load,
        # inspect_stage3_checkpoint, and a up-to-2000-row CSV read). Running them
        # inline in this coroutine blocked the Uvicorn event loop on every 0.6 s
        # tick, and blocked it for the full ~40 s cancel escalation whenever the
        # user pressed Stop. Gather each snapshot in one worker thread instead.
        def _snapshot(since: int, *, include_stages: bool) -> dict[str, Any]:
            lines, next_cursor = runner.get_logs_since(since, pdir)
            payload: dict[str, Any] = {
                "lines": lines,
                "next_since": next_cursor,
                "runner": runner.status_dict(),
                "stage3_checkpoint": inspect_stage3_checkpoint(pdir),
                "training_metrics": _read_csv_rows(
                    pdir / "stage3_train" / "training_metrics.csv", 2000
                ),
            }
            if include_stages:
                state = PipelineState.load(pdir)
                payload["stages"] = {
                    str(i): {
                        "name": STAGE_NAMES[i],
                        "status": state.get_stage(i).status,
                        "summary": state.get_stage(i).summary,
                        "error": state.get_stage(i).error,
                    }
                    for i in range(1, 6)
                }
            return payload

        try:
            snap = await run_in_threadpool(_snapshot, 0, include_stages=False)
            cursor = int(snap["next_since"])
            snap["lines"] = snap["lines"][-250:]
            await websocket.send_json({"type": "init", **snap})
            while True:
                await asyncio.sleep(0.6)
                snap = await run_in_threadpool(_snapshot, cursor, include_stages=True)
                cursor = int(snap["next_since"])
                await websocket.send_json({"type": "tick", **snap})
        except WebSocketDisconnect:
            return
        except Exception:
            return

    # ------------------------------------------------------------------
    # 3D Pose Studio Endpoints
    # ------------------------------------------------------------------
    @app.get("/api/poses/catalog")
    def api_pose_catalog(project_dir: str = Query(...)) -> JSONResponse:
        pdir = _resolve_project_dir(project_dir)
        try:
            catalog_path = ensure_pose_catalog(pdir)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        safe_path = _safe_project_file(pdir, catalog_path)
        data = json.loads(safe_path.read_text(encoding="utf-8"))
        return JSONResponse(content=data)

    @app.get("/api/poses/receptor")
    def api_pose_receptor(project_dir: str = Query(...)) -> PlainTextResponse:
        pdir = _resolve_project_dir(project_dir)
        rec = _safe_project_file(pdir, pdir / "stage1_target" / "receptor_clean.pdb")
        if not rec.is_file():
            raise HTTPException(status_code=404, detail="receptor_clean.pdb not found.")
        return PlainTextResponse(rec.read_text(encoding="utf-8", errors="replace"))

    @app.get("/api/poses/reference")
    def api_pose_reference(project_dir: str = Query(...)) -> PlainTextResponse:
        pdir = _resolve_project_dir(project_dir)
        ref = _safe_project_file(pdir, pdir / "stage1_target" / "ref_ligand_crystal.sdf")
        if not ref.is_file():
            raise HTTPException(
                status_code=404, detail="ref_ligand_crystal.sdf not found."
            )
        return PlainTextResponse(ref.read_text(encoding="utf-8", errors="replace"))

    _render_locks_guard = threading.Lock()
    _render_locks: dict[str, threading.Lock] = {}

    def _get_render_lock(cache_key: str) -> threading.Lock:
        with _render_locks_guard:
            lk = _render_locks.get(cache_key)
            if lk is None:
                lk = threading.Lock()
                _render_locks[cache_key] = lk
            return lk

    def _get_pose_sdf_and_contacts(
        pdir: Path,
        clean_id: str,
        engine: str,
        mode: int,
    ) -> dict[str, Any]:
        """Resolve exact 3D pose SDF and pocket contacts for any (mol_id, engine, mode).

        - Primary engine Mode 1: returns precomputed PLIP/ProLIF contacts from
          ``pose_catalog.json``.
        - Any orthogonal engine Mode 1: runs PLIP 2.4.0 (cached JSON) to match
          primary Mode 1 precision.
        - Modes 2..N (any engine): runs fast geometric 3D contact extraction.
        Works identically for generated hits and Co-Crystal Reference (REF_*) entries.
        """
        canon_eid = _validate_engine_param(engine)
        adapter = get_docking_engine(canon_eid)

        catalog_data: dict[str, Any] = {}
        try:
            cat_path = ensure_pose_catalog(pdir)
            catalog_data = json.loads(cat_path.read_text(encoding="utf-8"))
        except Exception:
            catalog_data = {}

        primary_eid = normalize_engine_id(
            catalog_data.get("primary_engine") or "unidock_vina"
        )
        entries = catalog_data.get("entries") or []
        ref_entry = next((e for e in entries if e.get("is_reference")), None)
        ref_res_set = set((ref_entry or {}).get("interactions", {}).keys())
        entry = next((e for e in entries if e.get("mol_id") == clean_id), None)

        # Resolve per-mode score from pose_catalog.json (multi-engine + legacy keys)
        mode_score: float | None = None
        if entry is not None:
            eng_modes_map = entry.get("engine_modes") or {}
            modes_list = eng_modes_map.get(canon_eid)
            if not modes_list:
                short = LEGACY_SHORT_KEY.get(canon_eid)
                if short:
                    modes_list = entry.get(f"{short}_modes") or []
            if modes_list and 1 <= mode <= len(modes_list):
                m_rec = modes_list[mode - 1]
                raw_sc = m_rec.get("score")
                if raw_sc is None:
                    raw_sc = m_rec.get("affinity_kcal")
                if raw_sc is not None:
                    mode_score = float(raw_sc)
            if mode_score is None and mode == 1:
                eng_sc = (entry.get("engine_scores") or {}).get(canon_eid)
                if eng_sc is not None:
                    mode_score = float(eng_sc)
                elif canon_eid == "unidock_vina" and entry.get("vina_kcal") is not None:
                    mode_score = float(entry["vina_kcal"])
                elif (
                    canon_eid == "unidock_vinardo"
                    and entry.get("vinardo_kcal") is not None
                ):
                    mode_score = float(entry["vinardo_kcal"])

        # Canonical primary engine Mode 1 fast path
        if (
            canon_eid == primary_eid
            and mode == 1
            and entry
            and "interactions_3d" in entry
        ):
            sdf_path: Path | None = None
            if entry.get("is_reference") and catalog_data.get("ref_crystal_sdf"):
                cand = _safe_project_file(pdir, pdir / catalog_data["ref_crystal_sdf"])
                if cand.is_file():
                    sdf_path = cand
            if sdf_path is None:
                sdf_path = _resolve_engine_mode1_sdf(pdir, clean_id, canon_eid)
            if sdf_path is None:
                multi = _resolve_engine_modes_sdf(pdir, clean_id, canon_eid, entry)
                if multi is not None:
                    blk = extract_sdf_mode_block(multi, 1)
                    if blk is not None:
                        return {
                            "mol_id": clean_id,
                            "engine": canon_eid,
                            "mode": mode,
                            "entry": entry,
                            "catalog": catalog_data,
                            "sdf_path": None,
                            "sdf_block": blk,
                            "affinity_kcal": mode_score,
                            "score": mode_score,
                            "score_unit": adapter.score_unit,
                            "source": catalog_data.get("interaction_backend", "plip"),
                            "interactions": entry.get("interactions", {}),
                            "interactions_3d": entry.get("interactions_3d", []),
                            "ref_interaction_recovery_pct": entry.get(
                                "ref_interaction_recovery_pct"
                            ),
                        }
            return {
                "mol_id": clean_id,
                "engine": canon_eid,
                "mode": mode,
                "entry": entry,
                "catalog": catalog_data,
                "sdf_path": sdf_path,
                "sdf_block": None,
                "affinity_kcal": mode_score,
                "score": mode_score,
                "score_unit": adapter.score_unit,
                "source": catalog_data.get("interaction_backend", "plip"),
                "interactions": entry.get("interactions", {}),
                "interactions_3d": entry.get("interactions_3d", []),
                "ref_interaction_recovery_pct": entry.get("ref_interaction_recovery_pct"),
            }

        rec_pdb = _safe_project_file(pdir, pdir / "stage1_target" / "receptor_clean.pdb")
        if not rec_pdb.is_file():
            raise HTTPException(status_code=404, detail="receptor_clean.pdb not found.")

        all_poses_sdf = _resolve_engine_modes_sdf(pdir, clean_id, canon_eid, entry)
        block = (
            extract_sdf_mode_block(all_poses_sdf, mode)
            if all_poses_sdf is not None and all_poses_sdf.is_file()
            else None
        )
        if block is None and mode == 1:
            single = _resolve_engine_mode1_sdf(pdir, clean_id, canon_eid)
            if single is not None and single.is_file():
                block = single.read_text(encoding="utf-8", errors="replace")
        if block is None:
            raise HTTPException(
                status_code=404,
                detail=f"Pose SDF not found for {clean_id} ({canon_eid} mode {mode}).",
            )

        cache_dir = _safe_project_file(
            pdir, pdir / "stage5_redock" / "figures" / "interactions_2d" / "cache"
        )

        # Orthogonal engine Mode 1: run PLIP 2.4.0 (cached JSON) to match Mode 1 precision
        if mode == 1:
            c_cache = _safe_project_file(
                pdir, cache_dir / f"{clean_id}_{canon_eid}_m1_contacts.json"
            )
            # Also check legacy vinardo cache filename
            if not c_cache.is_file() and canon_eid == "unidock_vinardo":
                legacy_cache = _safe_project_file(
                    pdir, cache_dir / f"{clean_id}_vinardo_m1_contacts.json"
                )
                if legacy_cache.is_file():
                    c_cache = legacy_cache
            if c_cache.is_file():
                try:
                    cached = json.loads(c_cache.read_text(encoding="utf-8"))
                    return {
                        "mol_id": clean_id,
                        "engine": canon_eid,
                        "mode": mode,
                        "entry": entry,
                        "catalog": catalog_data,
                        "sdf_path": None,
                        "sdf_block": block,
                        "affinity_kcal": mode_score,
                        "score": mode_score,
                        "score_unit": adapter.score_unit,
                        "source": cached.get("source", "plip"),
                        "interactions": cached.get("interactions", {}),
                        "interactions_3d": cached.get("interactions_3d", []),
                        "ref_interaction_recovery_pct": cached.get(
                            "ref_interaction_recovery_pct"
                        ),
                    }
                except Exception:
                    pass

            cache_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".sdf", encoding="utf-8", delete=False
            ) as tmp:
                tmp.write(block)
                tmp_path = Path(tmp.name)
            try:
                inter_map, contacts_3d, used_src = profile_ligand_interactions_3d(
                    rec_pdb,
                    tmp_path,
                    backend="plip",
                    scratch_dir=cache_dir,
                )
            except Exception:
                inter_map, contacts_3d = extract_interactions_3d_rdkit_geometric(
                    rec_pdb, tmp_path
                )
                used_src = "geometric_live"
            finally:
                tmp_path.unlink(missing_ok=True)

            tagged_3d = [
                {**c, "shared_with_ref": bool(c.get("residue") in ref_res_set)}
                for c in contacts_3d
            ]
            inter_sorted = {
                res: sorted(types) for res, types in sorted(inter_map.items())
            }
            rec_pct = (
                round(
                    100.0 * len(ref_res_set & set(inter_map.keys())) / len(ref_res_set), 1
                )
                if ref_res_set
                else None
            )
            cache_payload = {
                "source": used_src,
                "interactions": inter_sorted,
                "interactions_3d": tagged_3d,
                "ref_interaction_recovery_pct": rec_pct,
            }
            try:
                c_write = _safe_project_file(
                    pdir, cache_dir / f"{clean_id}_{canon_eid}_m1_contacts.json"
                )
                tmp_json = c_write.with_suffix(".json.tmp")
                tmp_json.write_text(json.dumps(cache_payload, indent=2), encoding="utf-8")
                os.replace(tmp_json, c_write)
            except Exception:
                pass
            return {
                "mol_id": clean_id,
                "engine": canon_eid,
                "mode": mode,
                "entry": entry,
                "catalog": catalog_data,
                "sdf_path": None,
                "sdf_block": block,
                "affinity_kcal": mode_score,
                "score": mode_score,
                "score_unit": adapter.score_unit,
                "source": used_src,
                "interactions": inter_sorted,
                "interactions_3d": tagged_3d,
                "ref_interaction_recovery_pct": rec_pct,
            }

        # Modes 2..N (any engine): fast geometric 3D contact extraction
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".sdf", encoding="utf-8", delete=False
        ) as tmp:
            tmp.write(block)
            tmp_path = Path(tmp.name)
        try:
            inter_map, contacts_3d = extract_interactions_3d_rdkit_geometric(
                rec_pdb, tmp_path
            )
        finally:
            tmp_path.unlink(missing_ok=True)

        tagged_3d = [
            {**c, "shared_with_ref": bool(c.get("residue") in ref_res_set)}
            for c in contacts_3d
        ]
        inter_sorted = {res: sorted(types) for res, types in sorted(inter_map.items())}
        rec_pct = (
            round(100.0 * len(ref_res_set & set(inter_map.keys())) / len(ref_res_set), 1)
            if ref_res_set
            else None
        )
        return {
            "mol_id": clean_id,
            "engine": canon_eid,
            "mode": mode,
            "entry": entry,
            "catalog": catalog_data,
            "sdf_path": None,
            "sdf_block": block,
            "affinity_kcal": mode_score,
            "score": mode_score,
            "score_unit": adapter.score_unit,
            "source": "geometric_live",
            "interactions": inter_sorted,
            "interactions_3d": tagged_3d,
            "ref_interaction_recovery_pct": rec_pct,
        }

    @app.get("/api/poses/contacts")
    def api_pose_contacts(
        project_dir: str = Query(...),
        mol_id: str = Query(...),
        engine: str = Query(default="unidock_vina"),
        mode: int = Query(default=1, ge=1, le=50),
    ) -> dict[str, Any]:
        pdir = _resolve_project_dir(project_dir)
        clean_id = _validate_safe_id(mol_id, "mol_id")
        canon_eid = _validate_engine_param(engine)
        res = _get_pose_sdf_and_contacts(pdir, clean_id, canon_eid, mode)
        return {
            "mol_id": res["mol_id"],
            "engine": res["engine"],
            "mode": res["mode"],
            "score": res.get("score"),
            "score_unit": res.get("score_unit"),
            "source": res["source"],
            "interactions": res["interactions"],
            "interactions_3d": res["interactions_3d"],
            "ref_interaction_recovery_pct": res["ref_interaction_recovery_pct"],
        }

    @app.get("/api/poses/interaction-2d/{mol_id}")
    def api_pose_interaction_2d(
        mol_id: str,
        project_dir: str = Query(...),
        engine: str = Query(default="unidock_vina"),
        mode: int = Query(default=1, ge=1, le=50),
        fmt: str = Query(default="svg"),
    ) -> FileResponse:
        pdir = _resolve_project_dir(project_dir)
        clean_id = _validate_safe_id(mol_id, "mol_id")
        canon_eid = _validate_engine_param(engine)
        adapter = get_docking_engine(canon_eid)
        if fmt not in ("svg", "png", "pdf"):
            raise HTTPException(
                status_code=400, detail="fmt must be 'svg', 'png', or 'pdf'."
            )

        primary_eid = "unidock_vina"
        try:
            cat_p = pdir / "stage5_redock" / "pose_catalog.json"
            if cat_p.is_file():
                cat_d = json.loads(cat_p.read_text(encoding="utf-8"))
                primary_eid = normalize_engine_id(
                    cat_d.get("primary_engine") or "unidock_vina"
                )
        except Exception:
            pass

        fig_dir = pdir / "stage5_redock" / "figures" / "interactions_2d"
        is_canonical_primary_m1 = canon_eid == primary_eid and mode == 1
        cache_eng = LEGACY_SHORT_KEY.get(canon_eid, canon_eid)
        if is_canonical_primary_m1:
            out_stem = fig_dir / f"{clean_id}_2d_interactions"
        else:
            out_stem = fig_dir / "cache" / f"{clean_id}_{cache_eng}_m{mode}"

        target = _safe_project_file(pdir, out_stem.with_suffix(f".{fmt}"))

        if not target.is_file():
            lock_key = f"{pdir}:{clean_id}:{canon_eid}:{mode}"
            with _get_render_lock(lock_key):
                if not target.is_file():
                    try:
                        res = _get_pose_sdf_and_contacts(pdir, clean_id, canon_eid, mode)
                        entry = res["entry"] or {}
                        role = (
                            "Co-Crystal Reference"
                            if entry.get("is_reference")
                            else f"Rank #{entry.get('consensus_rank', '—')}"
                        )
                        eng_lbl = adapter.short_label
                        unit_sfx = " kcal/mol" if adapter.is_kcal_energy else ""
                        aff = res["score"]
                        rec_pct = res["ref_interaction_recovery_pct"]

                        if is_canonical_primary_m1:
                            title = f"{clean_id} ({role})"
                            sub_parts: list[str] = []
                            if aff is not None:
                                sub_parts.append(f"{eng_lbl}: {aff:.2f}{unit_sfx}")
                            if entry.get("gnina_cnn_affinity") is not None:
                                sub_parts.append(
                                    f"CNNaff: {float(entry['gnina_cnn_affinity']):.2f}"
                                )
                            if rec_pct is not None:
                                sub_parts.append(f"Ref Rec: {float(rec_pct):.1f}%")
                            subtitle = " | ".join(sub_parts)
                            render_fmts: tuple[str, ...] = ("png", "svg", "pdf")
                        else:
                            t_parts = [f"{eng_lbl} M{mode}"]
                            if aff is not None:
                                t_parts[0] += f": {aff:.2f}{unit_sfx}"
                            if rec_pct is not None:
                                t_parts.append(f"Ref Rec: {float(rec_pct):.1f}%")
                            title = f"{clean_id} — " + " | ".join(t_parts)
                            src_raw = str(res["source"] or "")
                            src_lbl = (
                                "PLIP"
                                if src_raw.lower() == "plip"
                                else "ProLIF"
                                if src_raw.lower() == "prolif"
                                else "Geometric 3D"
                            )
                            subtitle = f"{role} ({src_lbl})"
                            render_fmts = (
                                ("svg", "png", "pdf") if fmt == "pdf" else ("svg", "png")
                            )

                        sdf_path = res["sdf_path"]
                        tmp_sdf: Path | None = None
                        if sdf_path is None:
                            if not res["sdf_block"]:
                                raise HTTPException(
                                    status_code=404,
                                    detail=(
                                        f"3D SDF missing for {clean_id} "
                                        f"({canon_eid} M{mode})."
                                    ),
                                )
                            with tempfile.NamedTemporaryFile(
                                mode="w", suffix=".sdf", encoding="utf-8", delete=False
                            ) as tmp:
                                tmp.write(res["sdf_block"])
                                tmp_sdf = Path(tmp.name)
                            sdf_path = tmp_sdf

                        try:
                            render_2d_interaction_diagram(
                                sdf_path,
                                res["interactions_3d"],
                                out_stem,
                                title=title,
                                subtitle=subtitle,
                                dpi=600,
                                formats=render_fmts,
                            )
                        finally:
                            if tmp_sdf is not None:
                                tmp_sdf.unlink(missing_ok=True)
                    except HTTPException:
                        raise
                    except Exception as exc:
                        raise HTTPException(status_code=500, detail=str(exc)) from exc

        media_map = {
            "svg": "image/svg+xml",
            "png": "image/png",
            "pdf": "application/pdf",
        }
        dl_eng = LEGACY_SHORT_KEY.get(canon_eid, canon_eid)
        return FileResponse(
            target,
            media_type=media_map[fmt],
            filename=f"{clean_id}_{dl_eng}_mode{mode}_2d.{fmt}",
        )

    @app.get("/api/poses/{mol_id}")
    def api_pose_sdf(
        mol_id: str,
        project_dir: str = Query(...),
        engine: str = Query(default="unidock_vina"),
        mode: int = Query(default=1, ge=0, le=50),
    ) -> PlainTextResponse:
        pdir = _resolve_project_dir(project_dir)
        clean_id = _validate_safe_id(mol_id, "mol_id")
        canon_eid = _validate_engine_param(engine)

        all_poses_sdf = _resolve_engine_modes_sdf(pdir, clean_id, canon_eid)
        if all_poses_sdf is None:
            # Attempt lazy backfill if consensus exists
            try:
                ensure_pose_catalog(pdir)
            except Exception:
                pass
            all_poses_sdf = _resolve_engine_modes_sdf(pdir, clean_id, canon_eid)

        if all_poses_sdf is not None and all_poses_sdf.is_file():
            if mode == 0:
                return PlainTextResponse(
                    all_poses_sdf.read_text(encoding="utf-8", errors="replace")
                )
            block = extract_sdf_mode_block(all_poses_sdf, mode)
            if block is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Mode {mode} not found in {all_poses_sdf.name}.",
                )
            return PlainTextResponse(block)

        # Fallback to mode-1 single SDF
        if mode == 1:
            single = _resolve_engine_mode1_sdf(pdir, clean_id, canon_eid)
            if single is not None and single.is_file():
                return PlainTextResponse(
                    single.read_text(encoding="utf-8", errors="replace")
                )

        raise HTTPException(
            status_code=404,
            detail=f"Pose SDF not found for {clean_id} ({canon_eid} mode {mode}).",
        )

    # ------------------------------------------------------------------
    # Figures, Route Diagrams, Word Report & Downloads
    # ------------------------------------------------------------------
    @app.get("/api/files/route/{mol_id}")
    def api_route_image(
        mol_id: str,
        project_dir: str = Query(...),
        fmt: str = Query(default="svg"),
    ) -> FileResponse:
        pdir = _resolve_project_dir(project_dir)
        clean_id = _validate_safe_id(mol_id, "mol_id")
        if fmt not in ("svg", "png"):
            raise HTTPException(status_code=400, detail="fmt must be 'svg' or 'png'.")
        target = _safe_project_file(
            pdir, pdir / "stage4_filter" / "routes" / f"{clean_id}_route.{fmt}"
        )
        if not target.is_file():
            raise HTTPException(
                status_code=404, detail=f"Route diagram not found for {clean_id}."
            )
        media = "image/svg+xml" if fmt == "svg" else "image/png"
        return FileResponse(target, media_type=media)

    @app.get("/api/files/convergence")
    def api_convergence_image(project_dir: str = Query(...)) -> FileResponse:
        pdir = _resolve_project_dir(project_dir)
        target = _safe_project_file(
            pdir, pdir / "stage3_train" / "convergence_curves.png"
        )
        if not target.is_file():
            raise HTTPException(
                status_code=404, detail="convergence_curves.png not found."
            )
        return FileResponse(target, media_type="image/png")

    @app.post("/api/report/docx")
    def api_generate_docx(req: GenerateDocxRequest) -> dict[str, Any]:
        pdir = _resolve_project_dir(req.project_dir)
        if not pdir.is_dir():
            raise HTTPException(status_code=404, detail=f"Project not found: {pdir}")
        try:
            docx_path, bib_path = generate_docx_report(
                pdir,
                title=(req.title or "").strip() or None,
                author=(req.author or "").strip() or None,
                affiliation=(req.affiliation or "").strip() or None,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {
            "docx_path": str(docx_path),
            "docx_size_kb": round(docx_path.stat().st_size / 1024, 1),
            "bib_path": str(bib_path),
            "bib_size_kb": round(bib_path.stat().st_size / 1024, 1),
        }

    @app.get("/api/report/download/{kind}")
    def api_download_report(kind: str, project_dir: str = Query(...)) -> FileResponse:
        pdir = _resolve_project_dir(project_dir)
        file_map: dict[str, tuple[Path, str, str]] = {
            "docx": (
                pdir / "stage5_redock" / "final_report.docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                f"{pdir.name}_final_report.docx",
            ),
            "md": (
                pdir / "stage5_redock" / "final_report.md",
                "text/markdown",
                f"{pdir.name}_final_report.md",
            ),
            "bib": (
                pdir / "stage5_redock" / "references.bib",
                "application/x-bibtex",
                f"{pdir.name}_references.bib",
            ),
            "tex": (
                pdir / "stage4_filter" / "funnel_attrition.tex",
                "application/x-tex",
                f"{pdir.name}_funnel_attrition.tex",
            ),
            "csv": (
                pdir / "stage4_filter" / "top_candidates.csv",
                "text/csv",
                f"{pdir.name}_top_candidates.csv",
            ),
            "consensus_csv": (
                pdir / "stage5_redock" / "consensus_docking.csv",
                "text/csv",
                f"{pdir.name}_consensus_docking.csv",
            ),
            "config": (
                pdir / "run_config.yaml",
                "application/x-yaml",
                f"{pdir.name}_run_config.yaml",
            ),
            "admet_smi": (
                pdir / "stage4_filter" / "admetlab3_upload.smi",
                "text/plain",
                f"{pdir.name}_admetlab3_upload.smi",
            ),
            "swiss_smi": (
                pdir / "stage4_filter" / "swissadme_upload.smi",
                "text/plain",
                f"{pdir.name}_swissadme_upload.smi",
            ),
        }
        if kind not in file_map:
            raise HTTPException(status_code=400, detail=f"Unknown download kind: {kind}")
        raw_target, media_type, dl_name = file_map[kind]
        safe_target = _safe_project_file(pdir, raw_target)
        if not safe_target.is_file():
            raise HTTPException(
                status_code=404, detail=f"Requested file not found: {safe_target.name}"
            )
        return FileResponse(safe_target, media_type=media_type, filename=dl_name)

    @app.get("/api/figures/manifest")
    def api_figures_manifest(project_dir: str = Query(...)) -> dict[str, Any]:
        pdir = _resolve_project_dir(project_dir)
        m_path = _safe_project_file(
            pdir, pdir / "stage5_redock" / "figures" / "figures_manifest.json"
        )
        if not m_path.is_file():
            return {"figures": [], "interactions_2d": {}, "exists": False}
        data = json.loads(m_path.read_text(encoding="utf-8"))
        data["exists"] = True
        return data

    @app.post("/api/figures/generate")
    def api_figures_generate(req: GenerateFiguresRequest) -> dict[str, Any]:
        pdir = _resolve_project_dir(req.project_dir)
        if not pdir.is_dir():
            raise HTTPException(status_code=404, detail=f"Project not found: {pdir}")
        try:
            manifest = generate_publication_figures(pdir, render_pymol=req.render_pymol)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return manifest

    @app.post("/api/figures/pymol-snapshots")
    def api_figures_pymol_snapshots(req: OpenPyMolRequest) -> dict[str, Any]:
        pdir = _resolve_project_dir(req.project_dir)
        if not pdir.is_dir():
            raise HTTPException(status_code=404, detail=f"Project not found: {pdir}")
        result = render_pymol_3d_snapshots(pdir)
        export_figures_zip(pdir)
        return result

    @app.get("/api/figures/bundle.zip")
    def api_figures_bundle_zip(project_dir: str = Query(...)) -> FileResponse:
        pdir = _resolve_project_dir(project_dir)
        zip_path = _safe_project_file(
            pdir, pdir / "stage5_redock" / "figures" / "figures_bundle.zip"
        )
        if not zip_path.is_file():
            zip_path = export_figures_zip(pdir)
        return FileResponse(
            zip_path,
            media_type="application/zip",
            filename=f"{pdir.name}_publication_figures.zip",
        )

    @app.get("/api/figures/file/{rel_path:path}")
    def api_figures_file(
        rel_path: str,
        project_dir: str = Query(...),
        download: bool = Query(default=False),
    ) -> FileResponse:
        pdir = _resolve_project_dir(project_dir)
        fig_root = pdir / "stage5_redock" / "figures"
        safe_target = _safe_project_file(fig_root, fig_root / rel_path)
        if not safe_target.is_file():
            raise HTTPException(
                status_code=404, detail=f"Figure file not found: {rel_path}"
            )
        ext = safe_target.suffix.lower()
        media = (
            "image/svg+xml"
            if ext == ".svg"
            else "image/png"
            if ext == ".png"
            else "application/pdf"
            if ext == ".pdf"
            else "application/octet-stream"
        )
        if download:
            return FileResponse(safe_target, media_type=media, filename=safe_target.name)
        return FileResponse(safe_target, media_type=media)

    @app.post("/api/pymol/open")
    def api_open_pymol(req: OpenPyMolRequest) -> dict[str, Any]:
        pdir = _resolve_project_dir(req.project_dir)
        pml = _safe_project_file(pdir, pdir / "stage5_redock" / "visualize_top_leads.pml")
        if not pml.is_file():
            raise HTTPException(
                status_code=404,
                detail="visualize_top_leads.pml not found. Complete Stage 5 first.",
            )
        pymol_bin = shutil.which("pymol")
        if not pymol_bin:
            raise HTTPException(
                status_code=404,
                detail="PyMOL binary not found on PATH.",
            )
        subprocess.Popen(
            [pymol_bin, pml.name],
            cwd=str(pml.parent),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        return {"launched": True, "pymol": pymol_bin, "script": str(pml)}

    return app
