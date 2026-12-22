"""Stage 3: GFlowNet Training with GPU Uni-Dock Oracle, Sampling & Convergence Plots."""

from __future__ import annotations

import contextlib
import copy
import csv
import heapq
import io
import json
import logging
import math
import os
import re
import signal
import tempfile
import threading
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from numpy.typing import NDArray
from omegaconf import OmegaConf
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, Descriptors, rdFingerprintGenerator
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rxnflow import Config as RxnFlowConfig
from rxnflow import RewardFunction, RxnFlowSampler, RxnFlowTrainer
from rxnflow.config import (
    GenerationConfig,
    RewardConfig,
    SubsamplingConfig,
    TrainingConfig,
    parse_distribution,
)
from rxnflow.trainer import init_logger as _rxnflow_init_logger

from rxnforge.config import PipelineState, StudioConfig
from rxnforge.docking import LigandInput, get_docking_engine, normalize_engine_id
from rxnforge.ui import (
    PresetOption,
    console,
    error_panel,
    info_panel,
    prompt_confirm,
    prompt_preset_param,
    stage_banner,
)
from rxnforge.utils.docking import (
    batch_prepare_ligands_pdbqt,
    run_unidock_batch,
)

logger = logging.getLogger(__name__)
RDLogger.DisableLog("rdApp.*")

REWARD_FLOOR = 1e-4
UNPHYSICAL_VINA_LIMIT_KCAL = -25.0
_ECFP4_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_RUN_DIR_RE = re.compile(r"^run_(\d+)$")
_STEP_CKPT_RE = re.compile(r"^step_(\d+)\.ckpt$")
_CKPT_STEP_CACHE: dict[tuple[str, int, int], int] = {}
_RUNTIME_ONLY_TRAINING_KEYS = frozenset({"checkpoint_every", "log_every", "num_steps"})
_RUNTIME_ONLY_REWARD_SETTING_KEYS = frozenset(
    {"max_gpu_memory_mb", "num_workers", "oracle_cache_path"}
)


class _GracefulStopInterrupt(KeyboardInterrupt):
    """Raised when Stage 3 receives SIGTERM/SIGINT and pauses cleanly."""

    def __init__(
        self,
        message: str = "Stage 3 paused cleanly.",
        *,
        saved_step: int | None = None,
        checkpoint_path: str | None = None,
    ) -> None:
        super().__init__(message)
        self.saved_step = saved_step
        self.checkpoint_path = checkpoint_path


def _read_last_metrics_step(metrics_csv: Path) -> int | None:
    """Fast read-only tail read of the final integer ``step`` in training_metrics.csv."""
    if not metrics_csv.is_file():
        return None
    try:
        size = metrics_csv.stat().st_size
        if size <= 0:
            return None
        with metrics_csv.open("rb") as fh:
            fh.seek(max(0, size - 4096))
            chunk = fh.read().decode("utf-8", errors="ignore")
        for line in reversed(chunk.splitlines()):
            s = line.strip()
            if not s or s.lower().startswith("step,"):
                continue
            first = s.split(",", 1)[0].strip()
            if first.isdigit():
                return int(first)
    except OSError:
        return None
    return None


def _read_ckpt_step_cpu_cached(ckpt_path: Path) -> int | None:
    """Read ``step`` from a PyTorch checkpoint on CPU only (cached by stat)."""
    try:
        st = ckpt_path.stat()
    except OSError:
        return None
    cache_key = (str(ckpt_path.resolve()), int(st.st_mtime_ns), int(st.st_size))
    if cache_key in _CKPT_STEP_CACHE:
        return _CKPT_STEP_CACHE[cache_key]
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        step_val = (
            int(ckpt["step"]) if isinstance(ckpt, dict) and "step" in ckpt else None
        )
        del ckpt
    except Exception:
        return None
    if step_val is not None:
        if len(_CKPT_STEP_CACHE) >= 64:
            _CKPT_STEP_CACHE.clear()
        _CKPT_STEP_CACHE[cache_key] = step_val
    return step_val


def inspect_stage3_checkpoint(
    project_dir: str | Path,
    *,
    target_steps: int | None = None,
) -> dict[str, Any]:
    """Read-only, VRAM-free inspection of Stage 3 saved checkpoint progress.

    Resolves the exact saved step without loading GPU tensors (and without even
    reading the full checkpoint file when ``checkpoint_meta.json`` or a matching
    ``step_XXXXXX.ckpt`` is present).
    """
    pdir = Path(project_dir)
    stage_dir = pdir / "stage3_train"
    metrics_last = _read_last_metrics_step(stage_dir / "training_metrics.csv")

    resolved_target = int(target_steps) if target_steps is not None else None
    if resolved_target is None:
        cfg_file = pdir / "run_config.yaml"
        if cfg_file.is_file():
            try:
                raw_cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
                if isinstance(raw_cfg, dict):
                    s3_raw = raw_cfg.get("stage3")
                    if isinstance(s3_raw, dict) and s3_raw.get("num_steps") is not None:
                        resolved_target = int(s3_raw["num_steps"])
            except Exception:
                pass

    empty: dict[str, Any] = {
        "exists": False,
        "step": None,
        "metrics_last_step": metrics_last,
        "target_steps": resolved_target,
        "run_dir": None,
        "path": None,
        "step_checkpoints": [],
        "size_mb": None,
        "updated_at": None,
    }
    if not stage_dir.is_dir():
        return empty

    run_candidates: list[tuple[int, Path]] = []
    try:
        for child in stage_dir.iterdir():
            if not child.is_dir():
                continue
            m = _RUN_DIR_RE.match(child.name)
            if m:
                run_candidates.append((int(m.group(1)), child))
    except OSError:
        return empty

    # Prefer the highest-numbered run_NNN that actually has a checkpoint
    run_candidates.sort(key=lambda item: item[0], reverse=True)

    for _, rdir in run_candidates:
        ckpt_dir = rdir / "checkpoints"
        if not ckpt_dir.is_dir():
            continue

        step_files: list[tuple[int, Path]] = []
        try:
            for f in ckpt_dir.iterdir():
                if not f.is_file():
                    continue
                sm = _STEP_CKPT_RE.match(f.name)
                if sm:
                    step_files.append((int(sm.group(1)), f))
        except OSError:
            continue
        step_files.sort(key=lambda x: x[0])

        latest_p = ckpt_dir / "latest.ckpt"
        has_latest = latest_p.is_file()
        if not has_latest and not step_files:
            continue

        chosen_ckpt = latest_p if has_latest else step_files[-1][1]
        try:
            chosen_st = chosen_ckpt.stat()
        except OSError:
            continue

        saved_step: int | None = None
        if has_latest:
            # 1. Fast path: sidecar checkpoint_meta.json written by StudioRxnFlowTrainer
            meta_p = ckpt_dir / "checkpoint_meta.json"
            if meta_p.is_file():
                try:
                    meta = json.loads(meta_p.read_text(encoding="utf-8"))
                    if (
                        isinstance(meta, dict)
                        and meta.get("step") is not None
                        and int(meta.get("latest_size", -1)) == int(chosen_st.st_size)
                        and int(meta.get("latest_mtime_ns", -1))
                        == int(chosen_st.st_mtime_ns)
                    ):
                        saved_step = int(meta["step"])
                except Exception:
                    pass

            # 2. Fast path: highest step_XXXXXX.ckpt matches latest.ckpt exact byte size
            if saved_step is None and step_files:
                top_step, top_path = step_files[-1]
                try:
                    if top_path.stat().st_size == chosen_st.st_size:
                        saved_step = int(top_step)
                except OSError:
                    pass

            # 3. Cached CPU-only fallback if latest.ckpt differs from step_*.ckpt
            if saved_step is None:
                saved_step = _read_ckpt_step_cpu_cached(chosen_ckpt)
                if saved_step is None and step_files:
                    saved_step = int(step_files[-1][0])
        else:
            saved_step = int(step_files[-1][0])

        return {
            "exists": True,
            "step": saved_step,
            "metrics_last_step": metrics_last,
            "target_steps": resolved_target,
            "run_dir": str(rdir.resolve()),
            "path": str(chosen_ckpt.resolve()),
            "step_checkpoints": [s for s, _ in step_files],
            "size_mb": round(chosen_st.st_size / (1024 * 1024), 2),
            "updated_at": datetime.fromtimestamp(
                chosen_st.st_mtime, tz=timezone.utc
            ).isoformat(timespec="seconds"),
        }

    return empty


def _truncate_stage3_logs_to_step(
    stage_dir: Path, run_dir: Path, saved_step: int
) -> dict[str, Any]:
    """Atomically trim Stage 3 metrics and JSONL logs to ``1 <= step <= saved_step``.

    Preserves ``oracle_cache.jsonl`` completely so already-docked SMILES are reused.
    """
    info: dict[str, Any] = {
        "retained_metric_rows": 0,
        "last_oracle_calls": None,
        "last_unique": None,
        "last_modes": None,
    }

    metrics_csv = stage_dir / "training_metrics.csv"
    if metrics_csv.is_file():
        kept_rows: list[dict[str, str]] = []
        fieldnames: list[str] = []
        with metrics_csv.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
            reader = csv.DictReader(fh)
            fieldnames = list(reader.fieldnames or [])
            for row in reader:
                raw_step = str(row.get("step", "")).strip()
                if not raw_step.isdigit():
                    continue
                step_i = int(raw_step)
                if 1 <= step_i <= saved_step:
                    kept_rows.append(row)

        if fieldnames:
            fd, tmp_name = tempfile.mkstemp(
                dir=str(metrics_csv.parent), prefix=".metrics_", suffix=".tmp"
            )
            os.close(fd)
            tmp_p = Path(tmp_name)
            try:
                with tmp_p.open("w", encoding="utf-8", newline="") as out:
                    writer = csv.DictWriter(out, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(kept_rows)
                os.replace(tmp_p, metrics_csv)
            finally:
                tmp_p.unlink(missing_ok=True)

        info["retained_metric_rows"] = len(kept_rows)
        if kept_rows:
            last = kept_rows[-1]
            for src_k, dst_k in (
                ("oracle_calls", "last_oracle_calls"),
                ("unique_molecules", "last_unique"),
                ("diverse_modes", "last_modes"),
            ):
                val = str(last.get(src_k, "")).strip()
                if val.isdigit():
                    info[dst_k] = int(val)

    for jsonl_name in ("training.jsonl", "sample.jsonl"):
        jpath = run_dir / jsonl_name
        if not jpath.is_file():
            continue
        fd, tmp_name = tempfile.mkstemp(
            dir=str(jpath.parent), prefix=f".{jsonl_name}_", suffix=".tmp"
        )
        os.close(fd)
        tmp_p = Path(tmp_name)
        try:
            with (
                jpath.open("r", encoding="utf-8", errors="ignore") as src,
                tmp_p.open("w", encoding="utf-8") as dst,
            ):
                for line in src:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        rec = json.loads(s)
                        step_val = int(rec.get("step", 0))
                    except Exception:
                        continue
                    if 1 <= step_val <= saved_step:
                        dst.write(s + "\n")
            os.replace(tmp_p, jpath)
        finally:
            tmp_p.unlink(missing_ok=True)

    return info


def _diff_checkpoint_configs(
    saved_cfg: dict[str, Any], desired_cfg: dict[str, Any]
) -> list[str]:
    """Compare checkpoint config vs desired config ignoring safe runtime-only keys."""

    def _strip_runtime(cfg: dict[str, Any]) -> dict[str, Any]:
        clean = copy.deepcopy(cfg)
        tr = clean.get("training")
        if isinstance(tr, dict):
            tr.setdefault("replay_sample_priority", "uniform")
            for k in _RUNTIME_ONLY_TRAINING_KEYS:
                tr.pop(k, None)
        rw = clean.get("reward")
        if isinstance(rw, dict) and isinstance(rw.get("settings"), dict):
            for k in _RUNTIME_ONLY_REWARD_SETTING_KEYS:
                rw["settings"].pop(k, None)
        return clean

    a = _strip_runtime(saved_cfg)
    b = _strip_runtime(desired_cfg)
    mismatches: list[str] = []

    def _walk(prefix: str, left: Any, right: Any) -> None:
        if isinstance(left, dict) and isinstance(right, dict):
            for key in sorted(set(left.keys()) | set(right.keys())):
                sub = f"{prefix}.{key}" if prefix else str(key)
                if key not in left:
                    mismatches.append(
                        f"{sub} (missing in checkpoint, current={right[key]!r})"
                    )
                elif key not in right:
                    mismatches.append(
                        f"{sub} (checkpoint={left[key]!r}, missing in current)"
                    )
                else:
                    _walk(sub, left[key], right[key])
        elif left != right:
            mismatches.append(f"{prefix} (checkpoint={left!r} vs current={right!r})")

    _walk("", a, b)
    return mismatches


def is_plausible_vina_score(score_kcal: float | None) -> bool:
    """Return True iff score is finite and within physically plausible Vina bounds."""
    return (
        score_kcal is not None
        and math.isfinite(score_kcal)
        and UNPHYSICAL_VINA_LIMIT_KCAL <= score_kcal < 0.0
    )


def normalize_vina_score(
    score_kcal: float | None,
    *,
    vina_min_kcal: float = -6.0,
    vina_max_kcal: float = -12.0,
    floor: float = REWARD_FLOOR,
) -> float:
    """Map raw Uni-Dock Vina affinity (kcal/mol) to ``[floor, 1.0]``.

    Repulsive/positive scores (>= 0 kcal/mol), unphysical numerical artifacts
    (< -25 kcal/mol), NaN, inf, or failed dockings clamp cleanly to ``floor``.
    """
    if not is_plausible_vina_score(score_kcal):
        return float(floor)
    assert score_kcal is not None
    denom = vina_min_kcal - vina_max_kcal
    if denom <= 0:
        return float(floor)
    raw = (vina_min_kcal - score_kcal) / denom
    return float(min(1.0, max(floor, raw)))


def soft_window_multiplier(
    value: float,
    low: float,
    high: float,
    *,
    sigma: float = 1.0,
) -> float:
    """Smooth flat-top Gaussian penalty: 1.0 inside [low, high], decaying outside."""
    if low <= value <= high:
        return 1.0
    excess = (low - value) if value < low else (value - high)
    return float(max(REWARD_FLOOR, math.exp(-0.5 * (excess / max(1e-6, sigma)) ** 2)))


class UniDockQEDReward(RewardFunction):
    """RxnFlow v2 multi-objective reward supporting all 5 docking engines + RDKit QED.

    Native heavy-atom limits and MW/TPSA upper bounds are enforced ONCE by RxnFlow's
    built-in ``generation.max_atoms`` and ``property_penalty`` (no double penalties).
    Only non-additive cLogP window shaping (when enabled) is applied here.
    Class name ``UniDockQEDReward`` is preserved for exact checkpoint compatibility
    with existing RxnFlow v2 checkpoints; ``DockingQEDReward`` is provided as an alias.
    """

    objectives = ("docking", "qed")

    def __init__(
        self,
        receptor_pdbqt: str,
        box_center: Sequence[float],
        box_size: Sequence[float],
        *,
        search_mode: str = "fast",
        max_gpu_memory_mb: int = 2000,
        num_workers: int = 4,
        vina_min_kcal: float = -6.0,
        vina_max_kcal: float = -12.0,
        protonate_ligands: bool = True,
        ligand_ph: float = 7.4,
        enable_clogp_window: bool = False,
        clogp_min: float = -0.5,
        clogp_max: float = 5.0,
        seed: int = 42,
        oracle_cache_path: str | None = None,
        engine_id: str = "unidock_vina",
        receptor_artifacts: dict[str, Any] | None = None,
        docking_cfg: Any | None = None,
    ) -> None:
        self.engine_id = normalize_engine_id(engine_id)
        self.adapter = get_docking_engine(self.engine_id)
        self.receptor_pdbqt = str(Path(receptor_pdbqt).resolve())
        self.box_center = [float(x) for x in box_center]
        self.box_size = [float(x) for x in box_size]
        self.receptor_artifacts: dict[str, Any] = (
            dict(receptor_artifacts)
            if receptor_artifacts is not None
            else {
                "receptor_pdbqt": self.receptor_pdbqt,
                "box_center": self.box_center,
                "box_size": self.box_size,
            }
        )
        self.docking_cfg = docking_cfg
        self.search_mode = search_mode
        self.max_gpu_memory_mb = int(max_gpu_memory_mb)
        self.num_workers = max(1, int(num_workers))
        self.vina_min_kcal = float(vina_min_kcal)
        self.vina_max_kcal = float(vina_max_kcal)
        self.protonate_ligands = bool(protonate_ligands)
        self.ligand_ph = float(ligand_ph)
        self.enable_clogp_window = bool(enable_clogp_window)
        self.clogp_min = float(clogp_min)
        self.clogp_max = float(clogp_max)
        self.seed = int(seed)
        self.oracle_cache_path = Path(oracle_cache_path) if oracle_cache_path else None

        # Sidecar raw oracle metrics keyed by SMILES for the ACTIVE engine_id
        # (indexed by (engine_id, smiles) to prevent cross-scale cache reuse)
        self._cache_by_engine: dict[tuple[str, str], dict[str, Any]] = {}
        self.raw_metrics: dict[str, dict[str, Any]] = {}
        self.total_oracle_calls: int = 0
        self._batch_counter: int = 0
        self.stop_check: Callable[[], bool] | None = None

        if self.oracle_cache_path and self.oracle_cache_path.is_file():
            self._load_existing_cache()

    def _load_existing_cache(self) -> None:
        assert self.oracle_cache_path is not None
        loaded = 0
        with self.oracle_cache_path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    smi = rec.get("smiles")
                    if not smi:
                        continue
                    rec_eng = normalize_engine_id(rec.get("engine") or "unidock_vina")
                    self._cache_by_engine[(rec_eng, smi)] = rec
                    if rec_eng == self.engine_id:
                        self.raw_metrics[smi] = rec
                        loaded += 1
                except (json.JSONDecodeError, ValueError):
                    continue
        if loaded:
            logger.info(
                "Loaded %d cached %s oracle evaluations from %s",
                loaded,
                self.engine_id,
                self.oracle_cache_path,
            )

    def _append_cache(self, records: list[dict[str, Any]]) -> None:
        if not self.oracle_cache_path or not records:
            return
        self.oracle_cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.oracle_cache_path.open("a", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec) + "\n")

    def score(
        self,
        smiles_list: list[str],
        cond_list: list[dict[str, Any]] | None = None,
    ) -> NDArray[np.float32]:
        """Score unique uncached SMILES via parallel CPU prep + single GPU Uni-Dock."""
        del cond_list  # Condition-independent docking + QED reward
        n = len(smiles_list)
        rewards = np.full((n, 2), REWARD_FLOOR, dtype=np.float32)
        if n == 0:
            return rewards

        self._batch_counter += 1
        batch_seed = self.seed + self._batch_counter * 1009

        # Separate already-disk-cached SMILES from molecules needing fresh docking
        to_dock_indices: list[int] = []
        mol_props: dict[int, dict[str, float]] = {}

        for idx, smi in enumerate(smiles_list):
            if smi in self.raw_metrics:
                rec = self.raw_metrics[smi]
                rewards[idx, 0] = float(rec["norm_dock"])
                rewards[idx, 1] = float(rec["qed_reward"])
                continue

            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                self.raw_metrics[smi] = {
                    "smiles": smi,
                    "vina_kcal": None,
                    "norm_dock": REWARD_FLOOR,
                    "qed": 0.0,
                    "qed_reward": REWARD_FLOOR,
                    "n_heavy": 0,
                    "mw": 0.0,
                    "clogp": 0.0,
                    "tpsa": 0.0,
                    "status": "invalid_smiles",
                }
                continue

            qed_val = float(QED.qed(mol))
            mol_props[idx] = {
                "qed": qed_val,
                "n_heavy": float(mol.GetNumHeavyAtoms()),
                "mw": float(Descriptors.ExactMolWt(mol)),
                "clogp": float(Descriptors.MolLogP(mol)),
                "tpsa": float(Descriptors.TPSA(mol)),
            }
            to_dock_indices.append(idx)

        if not to_dock_indices:
            return rewards

        new_records: list[dict[str, Any]] = []
        ph_val = self.ligand_ph if self.protonate_ligands else None

        # Temporary directory cleaned immediately on exit so disk usage stays bounded
        with tempfile.TemporaryDirectory(prefix=f"rxnflow_{self.engine_id}_") as tmp_str:
            tmp_dir = Path(tmp_str)
            lig_in_dir = tmp_dir / "ligs"
            dock_out_dir = tmp_dir / "out"

            lig_pairs = [(f"lig_{idx}", smiles_list[idx]) for idx in to_dock_indices]
            dock_scores: dict[str, float] = {}
            prep_failed_ids: set[str] = set()

            if self.engine_id == "unidock_vina":
                prep_results = batch_prepare_ligands_pdbqt(
                    lig_pairs,
                    lig_in_dir,
                    num_workers=self.num_workers,
                    seed=batch_seed,
                    ph=ph_val,
                )
                valid_pdbqts: dict[str, Path] = {}
                for pr in prep_results:
                    if pr.success and pr.pdbqt_path:
                        valid_pdbqts[pr.mol_id] = Path(pr.pdbqt_path)
                    else:
                        prep_failed_ids.add(pr.mol_id)
                        logger.debug(
                            "Ligand prep failed for %s (%s): %s",
                            pr.mol_id,
                            pr.smiles,
                            pr.error,
                        )
                if valid_pdbqts:
                    if self.stop_check is not None and self.stop_check():
                        raise _GracefulStopInterrupt(
                            "Stop signal received before launching Uni-Dock batch."
                        )
                    try:
                        dock_res = run_unidock_batch(
                            receptor_pdbqt=self.receptor_pdbqt,
                            ligand_pdbqts=valid_pdbqts,
                            box_center=self.box_center,
                            box_size=self.box_size,
                            out_dir=dock_out_dir,
                            scoring="vina",
                            search_mode=self.search_mode,
                            num_modes=1,
                            max_gpu_memory_mb=self.max_gpu_memory_mb,
                            seed=batch_seed,
                            cpu=self.num_workers,
                        )
                        dock_scores = dock_res.scores_kcal
                        self.total_oracle_calls += len(valid_pdbqts)
                    except _GracefulStopInterrupt:
                        raise
                    except Exception as exc:
                        if self.stop_check is not None and self.stop_check():
                            raise _GracefulStopInterrupt(
                                "Uni-Dock batch interrupted by stop signal."
                            ) from exc
                        logger.warning(
                            "Uni-Dock batch %d raised an exception "
                            "(assigning floor rewards): %s",
                            self._batch_counter,
                            exc,
                        )
            else:
                if self.stop_check is not None and self.stop_check():
                    raise _GracefulStopInterrupt(
                        f"Stop signal received before launching {self.engine_id} batch."
                    )
                lig_inputs = [
                    LigandInput(mol_id=mid, smiles=smi) for mid, smi in lig_pairs
                ]
                try:
                    res_map = self.adapter.dock_batch(
                        lig_inputs,
                        self.receptor_artifacts,
                        dock_out_dir,
                        mode=self.search_mode,
                        num_modes=1,
                        workers=self.num_workers,
                        cfg=self.docking_cfg,
                        seed=batch_seed,
                        ph=ph_val,
                        max_gpu_memory_mb=self.max_gpu_memory_mb,
                        export_poses=False,
                        stage_context="stage3",
                    )
                    for mid, dres in res_map.items():
                        if dres.success and dres.best_score is not None:
                            dock_scores[mid] = float(dres.best_score)
                        elif dres.error and "prep" in dres.error:
                            prep_failed_ids.add(mid)
                    self.total_oracle_calls += len(lig_inputs)
                except _GracefulStopInterrupt:
                    raise
                except Exception as exc:
                    if self.stop_check is not None and self.stop_check():
                        raise _GracefulStopInterrupt(
                            f"{self.engine_id} batch interrupted by stop signal."
                        ) from exc
                    logger.warning(
                        "%s batch %d raised an exception (assigning floor rewards): %s",
                        self.adapter.display_name,
                        self._batch_counter,
                        exc,
                    )

            unphys_limit = float(self.adapter.unphysical_score_limit)
            for idx in to_dock_indices:
                mol_id = f"lig_{idx}"
                smi = smiles_list[idx]
                props = mol_props[idx]
                qed_reward = float(max(REWARD_FLOOR, min(1.0, props["qed"])))
                raw_score = dock_scores.get(mol_id)

                if raw_score is not None and math.isfinite(raw_score):
                    if raw_score < unphys_limit:
                        logger.warning(
                            "Clamping unphysical %s score %.2f for %s",
                            self.adapter.display_name,
                            raw_score,
                            smi,
                        )
                        norm_dock = REWARD_FLOOR
                        raw_score = None
                        status = "artifact_score"
                    else:
                        norm_dock = self.adapter.normalize_score(
                            raw_score,
                            score_min=self.vina_min_kcal,
                            score_max=self.vina_max_kcal,
                            floor=REWARD_FLOOR,
                        )
                        if self.enable_clogp_window:
                            norm_dock = max(
                                REWARD_FLOOR,
                                norm_dock
                                * soft_window_multiplier(
                                    props["clogp"],
                                    self.clogp_min,
                                    self.clogp_max,
                                    sigma=1.0,
                                ),
                            )
                        status = "ok"
                else:
                    norm_dock = REWARD_FLOOR
                    status = (
                        "prep_failed" if mol_id in prep_failed_ids else "docking_failed"
                    )

                rewards[idx, 0] = norm_dock
                rewards[idx, 1] = qed_reward

                rounded_score = round(raw_score, 4) if raw_score is not None else None
                rec = {
                    "engine": self.engine_id,
                    "smiles": smi,
                    "primary_score": rounded_score,
                    "vina_kcal": rounded_score,
                    "norm_dock": round(norm_dock, 6),
                    "qed": round(props["qed"], 5),
                    "qed_reward": round(qed_reward, 5),
                    "n_heavy": int(props["n_heavy"]),
                    "mw": round(props["mw"], 3),
                    "clogp": round(props["clogp"], 3),
                    "tpsa": round(props["tpsa"], 3),
                    "status": status,
                }
                self._cache_by_engine[(self.engine_id, smi)] = rec
                self.raw_metrics[smi] = rec
                new_records.append(rec)

        self._append_cache(new_records)
        # Final defensive guarantee for RxnFlow RewardFunction contract
        rewards = np.nan_to_num(
            rewards, nan=REWARD_FLOOR, posinf=1.0, neginf=REWARD_FLOOR
        )
        rewards = np.clip(rewards, REWARD_FLOOR, 1.0).astype(np.float32)
        return rewards


# Canonical multi-engine alias (preserving UniDockQEDReward class name for checkpoints)
DockingQEDReward = UniDockQEDReward


class _DiverseModeTracker:
    """Incremental greedy ECFP4 leader clustering for high-scoring diverse modes."""

    def __init__(
        self,
        docking_threshold_kcal: float = -8.0,
        tanimoto_cutoff: float = 0.50,
        unphysical_limit: float = UNPHYSICAL_VINA_LIMIT_KCAL,
    ) -> None:
        self.docking_threshold_kcal = float(docking_threshold_kcal)
        self.tanimoto_cutoff = float(tanimoto_cutoff)
        self.unphysical_limit = float(unphysical_limit)
        self._seen_smiles: set[str] = set()
        self._mode_fps: list[Any] = []
        # Max-heap of (-score, smiles) kept at size 10 for O(1) top-10 mean tracking
        self._top10_scores: list[
            float
        ] = []  # stores -score (min-heap of top 10 affinities)

    @property
    def unique_count(self) -> int:
        return len(self._seen_smiles)

    @property
    def diverse_modes_count(self) -> int:
        return len(self._mode_fps)

    @property
    def top10_mean_docking(self) -> float | None:
        if not self._top10_scores:
            return None
        return float(-np.mean(self._top10_scores))

    def update(self, smiles: str, vina_kcal: float | None) -> None:
        if not smiles or smiles in self._seen_smiles:
            return
        self._seen_smiles.add(smiles)
        if (
            vina_kcal is None
            or not math.isfinite(vina_kcal)
            or not (self.unphysical_limit <= vina_kcal < 0.0)
        ):
            return
        assert vina_kcal is not None

        neg_score = -vina_kcal  # larger = stronger binding
        if len(self._top10_scores) < 10:
            heapq.heappush(self._top10_scores, neg_score)
        elif neg_score > self._top10_scores[0]:
            heapq.heapreplace(self._top10_scores, neg_score)

        if vina_kcal <= self.docking_threshold_kcal:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return
            fp = _ECFP4_GEN.GetFingerprint(mol)
            if self._mode_fps:
                sims = DataStructs.BulkTanimotoSimilarity(fp, self._mode_fps)
                if max(sims) >= self.tanimoto_cutoff:
                    return
            self._mode_fps.append(fp)

    def seed_from_history(
        self,
        sample_jsonl: Path,
        raw_metrics: dict[str, dict[str, Any]],
        *,
        max_step: int,
    ) -> None:
        """Restore unique counts, top-10 heap, and diverse modes up to ``max_step``."""
        if sample_jsonl.is_file():
            with sample_jsonl.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        rec = json.loads(s)
                        step_val = int(rec.get("step", 0))
                    except Exception:
                        continue
                    if step_val > max_step:
                        break
                    if step_val < 1 or not rec.get("valid"):
                        continue
                    smi = rec.get("final_smiles")
                    if not smi:
                        continue
                    vina = raw_metrics.get(smi, {}).get("vina_kcal")
                    self.update(smi, vina)
        elif raw_metrics:
            for smi, rec in raw_metrics.items():
                self.update(smi, rec.get("vina_kcal"))


class StudioRxnFlowTrainer(RxnFlowTrainer):
    """RxnFlowTrainer subclass with Rich progress, in-place resume & graceful stop."""

    def __init__(
        self,
        *args: Any,
        metrics_csv_path: Path,
        pipeline_log_path: Path,
        mode_threshold_kcal: float = -8.0,
        progress: Progress | None = None,
        progress_task_id: Any = None,
        allow_existing_dir: bool = False,
        **kwargs: Any,
    ) -> None:
        self._metrics_csv_path = metrics_csv_path
        self._pipeline_log_path = pipeline_log_path
        self._mode_tracker = _DiverseModeTracker(
            docking_threshold_kcal=mode_threshold_kcal
        )
        self._progress = progress
        self._progress_task_id = progress_task_id
        self._csv_initialized = (
            metrics_csv_path.is_file() and metrics_csv_path.stat().st_size > 0
        )
        self._stop_requested: bool = False
        self._stop_signal_count: int = 0
        self._last_saved_step: int = -1
        self._last_checkpoint_path: Path | None = None
        self._legacy_reward_class_override: str | None = None

        out_dir_arg = kwargs.get("output_dir")
        if allow_existing_dir and out_dir_arg is not None and Path(out_dir_arg).exists():
            self._init_in_existing_dir(*args, **kwargs)
        else:
            super().__init__(*args, **kwargs)

        if hasattr(self.reward, "stop_check"):
            self.reward.stop_check = lambda: self._stop_requested
        if hasattr(self.reward, "adapter"):
            self._mode_tracker.unphysical_limit = float(
                self.reward.adapter.unphysical_score_limit
            )
        self._redirect_trainer_logger()

    def _init_in_existing_dir(
        self,
        config: RxnFlowConfig,
        reward: RewardFunction,
        *,
        seed: int = 1,
        output_dir: str | Path,
        device: str | torch.device = "cuda",
        num_workers: int = 4,
        conditioning: Any = None,
    ) -> None:
        """Initialize trainer in an existing ``run_NNN`` dir without overwriting logs."""
        config.validate()
        if num_workers < 0:
            raise ValueError("num_workers must be non-negative")
        self.config = config
        self.num_workers = num_workers

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        cfg_yaml = self.output_dir / "config.yaml"
        if not cfg_yaml.is_file():
            self.config.save(cfg_yaml)
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.checkpoint_dir.mkdir(exist_ok=True)
        self.sample_path = self.output_dir / "sample.jsonl"
        self.log_file = self.output_dir / "training.log"
        _rxnflow_init_logger(self.log_file)

        self.device = torch.device(device)
        self.seed = seed
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)

        rxn_logger = logging.getLogger("rxnflow.trainer")
        rxn_logger.info(
            "Resuming trainer in-place: output_dir=%s, device=%s, num_workers=%d",
            self.output_dir,
            device,
            num_workers,
        )
        rxn_logger.info(
            "Resume Config:\n%s",
            OmegaConf.to_yaml(OmegaConf.create(config.to_file_dict())).rstrip(),
        )

        self.conditioning = conditioning
        self.reward = reward
        self.objectives = tuple(reward.objectives)
        self.num_objectives = len(self.objectives)
        if not self.objectives or len(set(self.objectives)) != len(self.objectives):
            raise ValueError("reward.objectives must contain unique objective names")

        self.setup()

    def save_checkpoint(self, path: str | Path | None = None) -> Path:
        """Save atomic checkpoint via upstream trainer plus ``checkpoint_meta.json``."""
        destination = super().save_checkpoint(path)
        self._last_saved_step = int(self.step)
        self._last_checkpoint_path = destination
        latest = self.checkpoint_dir / "latest.ckpt"
        try:
            st = latest.stat() if latest.is_file() else destination.stat()
            meta = {
                "step": int(self.step),
                "filename": destination.name,
                "latest_size": int(st.st_size),
                "latest_mtime_ns": int(st.st_mtime_ns),
                "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            meta_dest = self.checkpoint_dir / "checkpoint_meta.json"
            fd, tmp_name = tempfile.mkstemp(
                dir=str(self.checkpoint_dir), prefix=".ckpt_meta_", suffix=".tmp"
            )
            os.close(fd)
            tmp_p = Path(tmp_name)
            try:
                tmp_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
                os.replace(tmp_p, meta_dest)
            finally:
                tmp_p.unlink(missing_ok=True)
        except OSError as exc:
            logger.debug("Could not write checkpoint_meta.json: %s", exc)
        return destination

    def _reward_class_name(self) -> str:
        if self._legacy_reward_class_override:
            return self._legacy_reward_class_override
        return super()._reward_class_name()

    def load_checkpoint(self, path: str | Path) -> None:
        """Load checkpoint, reconciling runtime-only config & legacy module names."""
        desired_cfg = self.config
        # Support seamless resume of checkpoints saved under legacy rxnflow_studio
        _LEGACY_REWARD_ALIASES = frozenset(
            {
                "rxnflow_studio.stages.stage3_train.UniDockQEDReward",
                "rxnforge.stages.stage3_train.UniDockQEDReward",
            }
        )
        try:
            ckpt_peek = torch.load(path, map_location="cpu", weights_only=False)
            saved_rc = str(ckpt_peek.get("reward_class") or "")
            del ckpt_peek
            if (
                saved_rc
                and saved_rc != super()._reward_class_name()
                and saved_rc in _LEGACY_REWARD_ALIASES
                and super()._reward_class_name() in _LEGACY_REWARD_ALIASES
            ):
                logger.info(
                    "Reconciling legacy Stage 3 checkpoint reward_class '%s' -> '%s'",
                    saved_rc,
                    super()._reward_class_name(),
                )
                self._legacy_reward_class_override = saved_rc
        except Exception:
            self._legacy_reward_class_override = None

        try:
            try:
                super().load_checkpoint(path)
            except ValueError as exc:
                if "restart configuration differs" not in str(exc):
                    raise
                ckpt_raw = torch.load(path, map_location="cpu", weights_only=False)
                saved_cfg_dict = ckpt_raw.get("config")
                del ckpt_raw
                if not isinstance(saved_cfg_dict, dict):
                    raise
                mismatches = _diff_checkpoint_configs(
                    saved_cfg_dict, desired_cfg.to_dict()
                )
                if mismatches:
                    details = "; ".join(mismatches[:8])
                    raise ValueError(
                        "Cannot resume Stage 3 checkpoint because immutable "
                        f"training/reward settings changed ({details}). Revert these "
                        "parameters to resume, or disable 'Auto-Resume from Saved "
                        "Checkpoint' to start a fresh run."
                    ) from exc

                # Only runtime-only settings differed (e.g. checkpoint_every, log_every,
                # num_workers, max_gpu_memory_mb). Temporarily match saved config so
                # upstream validation & tensor restoration execute identically.
                saved_norm = copy.deepcopy(saved_cfg_dict)
                if isinstance(saved_norm.get("training"), dict):
                    saved_norm["training"].setdefault("replay_sample_priority", "uniform")
                self.config = RxnFlowConfig.from_dict(saved_norm)
                super().load_checkpoint(path)

                # Re-apply desired runtime-only overrides cleanly
                self.config.training.checkpoint_every = (
                    desired_cfg.training.checkpoint_every
                )
                self.config.training.log_every = desired_cfg.training.log_every
                if isinstance(self.config.reward.settings, dict) and isinstance(
                    desired_cfg.reward.settings, dict
                ):
                    for rk in _RUNTIME_ONLY_REWARD_SETTING_KEYS:
                        if rk in desired_cfg.reward.settings:
                            self.config.reward.settings[rk] = desired_cfg.reward.settings[
                                rk
                            ]
                try:
                    self.config.save(self.output_dir / "config.yaml")
                except OSError:
                    pass
                logger.info(
                    "Reconciled runtime-only config updates on resume "
                    "(checkpoint_every=%d, log_every=%d).",
                    self.config.training.checkpoint_every,
                    self.config.training.log_every,
                )
        finally:
            self._legacy_reward_class_override = None

        self._last_saved_step = int(self.step)
        self._last_checkpoint_path = Path(path)

    def request_graceful_stop(self, reason: str = "Stop signal") -> None:
        """Signal the training loop to save a checkpoint and exit cleanly."""
        self._stop_signal_count += 1
        self._stop_requested = True
        msg = (
            f"[STOP] {reason} received — finishing active step and saving checkpoint "
            "to checkpoints/latest.ckpt before exit..."
        )
        logger.warning(msg)
        console.print(f"[bold yellow]{msg}[/]")
        if self._stop_signal_count >= 2:
            raise _GracefulStopInterrupt(
                f"Immediate stop requested ({reason} ×2).",
                saved_step=int(self.step),
            )

    def run(
        self,
        num_steps: int,
        *,
        resume_from_checkpoint: str | Path | None = None,
    ) -> Path:
        """Run training with SIGTERM/SIGINT emergency checkpointing on pause."""
        orig_sample = self.condition_sampler.sample

        def _guarded_condition_sample(*args: Any, **kwargs: Any) -> Any:
            if self._stop_requested:
                raise _GracefulStopInterrupt(
                    f"Paused cleanly at step {self.step}.",
                    saved_step=int(self.step),
                )
            return orig_sample(*args, **kwargs)

        self.condition_sampler.sample = _guarded_condition_sample  # type: ignore[method-assign]

        in_main_thread = threading.current_thread() is threading.main_thread()
        prev_sigterm = None
        prev_sigint = None

        def _sig_handler(signum: int, _frame: Any) -> None:
            sig_name = signal.Signals(signum).name
            self.request_graceful_stop(sig_name)

        if in_main_thread:
            prev_sigterm = signal.getsignal(signal.SIGTERM)
            prev_sigint = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGTERM, _sig_handler)
            signal.signal(signal.SIGINT, _sig_handler)

        try:
            return super().run(
                num_steps,
                resume_from_checkpoint=resume_from_checkpoint,
            )
        except (_GracefulStopInterrupt, KeyboardInterrupt) as exc:
            # Upstream RxnFlowTrainer.close() releases env workers while model,
            # sampling_model, optimizer, lr_scheduler, replay, and RNG remain intact.
            if self.step > 0 and self.step != self._last_saved_step:
                console.print(
                    f"[yellow]Saving emergency checkpoint at step {self.step} "
                    f"to {self.checkpoint_dir / 'latest.ckpt'}...[/]"
                )
                try:
                    self.save_checkpoint()
                except Exception as save_exc:
                    logger.error(
                        "Failed to write emergency checkpoint at step %d: %s",
                        self.step,
                        save_exc,
                    )
            ckpt_str = (
                str((self.checkpoint_dir / "latest.ckpt").resolve())
                if (self.checkpoint_dir / "latest.ckpt").is_file()
                else (
                    str(self._last_checkpoint_path.resolve())
                    if self._last_checkpoint_path
                    else None
                )
            )
            raise _GracefulStopInterrupt(
                f"Stage 3 paused cleanly at step {self.step} (checkpoint saved).",
                saved_step=int(self.step),
                checkpoint_path=ckpt_str,
            ) from exc
        finally:
            self.condition_sampler.sample = orig_sample  # type: ignore[method-assign]
            if in_main_thread:
                if prev_sigterm is not None:
                    signal.signal(signal.SIGTERM, prev_sigterm)
                if prev_sigint is not None:
                    signal.signal(signal.SIGINT, prev_sigint)

    def _redirect_trainer_logger(self) -> None:
        """Keep rxnflow.trainer logs in files so Rich terminal UI stays clean."""
        t_logger = logging.getLogger("rxnflow.trainer")
        for handler in list(t_logger.handlers):
            if isinstance(handler, logging.StreamHandler) and not isinstance(
                handler, logging.FileHandler
            ):
                t_logger.removeHandler(handler)
                handler.close()
        # Also mirror into <project_dir>/pipeline.log
        pipe_handler = logging.FileHandler(
            self._pipeline_log_path, mode="a", encoding="utf-8"
        )
        pipe_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s [%(levelname)s] rxnflow.trainer: %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        t_logger.addHandler(pipe_handler)

    def _write_samples(self, trajectories: list[Any]) -> None:
        super()._write_samples(trajectories)
        reward_fn = self.reward
        raw_map = getattr(reward_fn, "raw_metrics", {})
        oracle_calls = int(getattr(reward_fn, "total_oracle_calls", 0))

        step_docking: list[float] = []
        step_qeds: list[float] = []
        step_rewards: list[float] = []

        for traj in trajectories:
            step_rewards.append(float(traj.reward))
            if not traj.valid or not traj.final_smiles:
                continue
            smi = traj.final_smiles
            rec = raw_map.get(smi, {})
            vina = rec.get("vina_kcal")
            if vina is not None and math.isfinite(vina):
                step_docking.append(float(vina))
            qed = rec.get("qed")
            if qed is not None:
                step_qeds.append(float(qed))
            self._mode_tracker.update(smi, vina)

        mean_dock = float(np.mean(step_docking)) if step_docking else float("nan")
        top10_dock = self._mode_tracker.top10_mean_docking
        mean_qed = float(np.mean(step_qeds)) if step_qeds else 0.0
        mean_rew = float(np.mean(step_rewards)) if step_rewards else 0.0

        row = {
            "step": self.step,
            "oracle_calls": oracle_calls,
            "mean_docking": round(mean_dock, 4) if math.isfinite(mean_dock) else "",
            "top10_docking": round(top10_dock, 4) if top10_dock is not None else "",
            "mean_qed": round(mean_qed, 4),
            "mean_reward": round(mean_rew, 5),
            "unique_molecules": self._mode_tracker.unique_count,
            "diverse_modes": self._mode_tracker.diverse_modes_count,
        }

        self._metrics_csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not self._csv_initialized
        with self._metrics_csv_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
                self._csv_initialized = True
            writer.writerow(row)

        if self._progress is not None and self._progress_task_id is not None:
            dock_txt = f"{mean_dock:.2f}" if math.isfinite(mean_dock) else "N/A"
            top10_txt = f"{top10_dock:.2f}" if top10_dock is not None else "N/A"
            self._progress.update(
                self._progress_task_id,
                advance=1,
                description=(
                    f"[green]Step {self.step}[/] | "
                    f"Vina={dock_txt} (Top10={top10_txt}) | "
                    f"QED={mean_qed:.2f} | Modes={self._mode_tracker.diverse_modes_count}"
                ),
            )


def generate_convergence_plots(metrics_csv: Path, out_dir: Path) -> tuple[Path, Path]:
    """Generate 300 DPI publication-ready convergence plots (.png and .pdf)."""
    df = pd.read_csv(metrics_csv)
    png_path = out_dir / "convergence_curves.png"
    pdf_path = out_dir / "convergence_curves.pdf"

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), dpi=300)
    x = df["oracle_calls"].to_numpy()
    xlabel = "Cumulative Uni-Dock Oracle Calls"

    # Panel A: Docking affinity (lower = better)
    ax = axes[0, 0]
    mean_d = pd.to_numeric(df["mean_docking"], errors="coerce")
    top10_d = pd.to_numeric(df["top10_docking"], errors="coerce")
    if mean_d.notna().any():
        ax.plot(x, mean_d, color="#2b6cb0", lw=1.8, alpha=0.85, label="Batch Mean Vina")
    if top10_d.notna().any():
        ax.plot(x, top10_d, color="#c53030", lw=2.2, label="Running Top-10 Mean")
    ax.set_title("A. Docking Affinity Optimization")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Uni-Dock Vina Score (kcal/mol)")
    ax.invert_yaxis()
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best")

    # Panel B: Mean QED
    ax = axes[0, 1]
    ax.plot(x, df["mean_qed"], color="#2f855a", lw=2.0, label="Batch Mean QED")
    ax.set_title("B. Drug-Likeness (QED)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Mean QED")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best")

    # Panel C: Composite Reward
    ax = axes[1, 0]
    ax.plot(x, df["mean_reward"], color="#805ad5", lw=2.0, label="Mean Scalarized Reward")
    ax.set_title("C. Composite Multi-Objective Reward")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Mean Composite Reward")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best")

    # Panel D: Unique molecules & diverse modes
    ax = axes[1, 1]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l1 = ax.plot(
        x, df["unique_molecules"], color="#d69e2e", lw=2.0, label="Unique Molecules"
    )
    l2 = ax2.plot(
        x,
        df["diverse_modes"],
        color="#dd6b20",
        lw=2.0,
        linestyle="--",
        label="Diverse Modes (ECFP4 < 0.5)",
    )
    ax.set_title("D. Chemical Space Exploration & Modes")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Cumulative Unique Molecules", color="#b7791f")
    ax2.set_ylabel("Diverse High-Scoring Modes", color="#c05621")
    ax.grid(True, linestyle="--", alpha=0.35)
    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax.legend(lines, labels, loc="upper left")

    fig.suptitle(
        "RxnFlow v2 GFlowNet Training Convergence", fontsize=13, fontweight="bold"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    return png_path, pdf_path


def _build_rxnflow_config(
    config: StudioConfig,
    env_dir: str,
    reward_settings: dict[str, Any],
    source_block_count: int,
) -> RxnFlowConfig:
    """Construct exact RxnFlow v2 ``Config`` with zero duplicate property penalties."""
    s2 = config.stage2
    s3 = config.stage3

    if s3.use_dirichlet_preference:
        moo_pref = parse_distribution("dirichlet(1.5)")
    else:
        moo_pref = parse_distribution(f"fixed({s3.docking_weight},{s3.qed_weight})")

    # Native RxnFlow property_penalty (MW/TPSA upper bounds only; never duplicated)
    prop_penalty: dict[str, float] = {}
    if s3.native_max_mw is not None and s3.native_max_mw > 0:
        prop_penalty["mw"] = float(s3.native_max_mw)
    if s3.native_max_tpsa is not None and s3.native_max_tpsa > 0:
        prop_penalty["tpsa"] = float(s3.native_max_tpsa)

    # Small libraries benefit from a larger subsampling ratio (per mw_logp.yaml)
    sampling_ratio = 0.2 if source_block_count <= 10_000 else 0.1

    rxn_cfg = RxnFlowConfig(
        env_dir=env_dir,
        reward=RewardConfig(
            beta=parse_distribution(str(s3.beta)),
            moo_preference=moo_pref,
            moo_scalarization=s3.moo_scalarization,
            property_penalty_ratio=float(s3.heavy_atom_penalty_ratio),
            settings=reward_settings,
        ),
        property_penalty=prop_penalty,
        subsampling=SubsamplingConfig(sampling_ratio=sampling_ratio),
        generation=GenerationConfig(
            max_atoms=int(s3.max_heavy_atoms),
            min_synthons=int(s2.min_synthons),
            max_synthons=int(s2.max_synthons),
            min_reactions=int(s2.min_reactions),
            max_reactions=int(s2.max_reactions),
        ),
        training=TrainingConfig(
            log_every=int(s3.log_every),
            checkpoint_every=int(s3.checkpoint_every),
            num_online=int(s3.batch_size),
            num_replay=int(s3.num_replay),
        ),
    )
    rxn_cfg.validate()
    return rxn_cfg


def _score_sampled_molecules(
    samples_jsonl: Path,
    scored_jsonl: Path,
    reward_fn: UniDockQEDReward,
    chunk_size: int = 256,
) -> dict[str, Any]:
    """Attach Uni-Dock Vina scores & descriptors to sampled routes using cache."""
    records: list[dict[str, Any]] = []
    with samples_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    unique_smiles = list(dict.fromkeys(r["smiles"] for r in records if r.get("smiles")))
    uncached = [s for s in unique_smiles if s not in reward_fn.raw_metrics]

    if uncached:
        with Progress(
            SpinnerColumn(),
            TextColumn("[cyan]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(
                f"Batch-docking {len(uncached):,} newly sampled unique molecules...",
                total=len(uncached),
            )
            for start in range(0, len(uncached), chunk_size):
                chunk = uncached[start : start + chunk_size]
                reward_fn.score(chunk)
                progress.update(task, advance=len(chunk))

    scored_count = 0
    best_vina: float | None = None
    with scored_jsonl.open("w", encoding="utf-8") as out:
        for rec in records:
            smi = rec.get("smiles", "")
            m = reward_fn.raw_metrics.get(smi, {})
            vina = m.get("vina_kcal")
            if vina is not None and math.isfinite(vina):
                scored_count += 1
                if best_vina is None or vina < best_vina:
                    best_vina = float(vina)
            enriched = {
                **rec,
                "vina_kcal": vina,
                "qed": m.get("qed"),
                "n_heavy": m.get("n_heavy"),
                "mw": m.get("mw"),
                "clogp": m.get("clogp"),
                "tpsa": m.get("tpsa"),
                "norm_dock": m.get("norm_dock"),
            }
            out.write(json.dumps(enriched) + "\n")

    return {
        "total_valid_samples": len(records),
        "unique_sampled_smiles": len(unique_smiles),
        "newly_docked_samples": len(uncached),
        "scored_records": scored_count,
        "best_sampled_vina_kcal": round(best_vina, 3) if best_vina is not None else None,
    }


def run_stage3(
    config: StudioConfig,
    state: PipelineState,
    *,
    interactive: bool = True,
) -> dict[str, Any]:
    """Execute Stage 3: GFlowNet training, sampling & convergence plotting."""
    stage_banner(
        3,
        "GFlowNet Training & Sampling (GPU Uni-Dock Oracle)",
        "Train RxnFlow v2 with multi-objective Uni-Dock + QED rewards, "
        "sample trajectories, and plot convergence.",
    )
    state.mark_started(3)
    s3 = config.stage3
    stage_dir = Path(config.project_dir) / "stage3_train"
    stage_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Verify Stage 1 & Stage 2 outputs exist
        s1_art = state.get_stage(1).artifacts
        s2_art = state.get_stage(2).artifacts
        receptor_pdbqt = s1_art.get("receptor_pdbqt")
        box_center = s1_art.get("box_center") or config.stage1.box_center
        box_size = s1_art.get("box_size") or config.stage1.box_size
        env_dir = s2_art.get("env_dir") or config.stage2.env_dir
        source_block_count = int(s2_art.get("specs", {}).get("source_block_count", 5000))

        if not receptor_pdbqt or not Path(receptor_pdbqt).is_file():
            raise RuntimeError("Stage 1 receptor.pdbqt is missing. Run Stage 1 first.")
        if not box_center or not box_size:
            raise RuntimeError(
                "Stage 1 docking box center/size is missing. Run Stage 1 first."
            )
        if not env_dir or not (Path(env_dir) / "signature.json").is_file():
            raise RuntimeError(
                "Stage 2 prepared synthesis environment is missing. Run Stage 2 first."
            )

        # 0. Reward-window / engine-scale guard.
        #
        # stage3.vina_min_kcal / vina_max_kcal are fed verbatim to
        # normalize_score() for EVERY engine, but the engines do not share a
        # score scale (CHEMPLP is ~10x larger than kcal/mol). A stale kcal window
        # on a non-kcal engine saturates the normalized reward at 1.0 for nearly
        # every molecule and silently removes the docking gradient, so realign it
        # to the primary engine's own default window before anything else. This
        # runs on the interactive and non-interactive paths alike.
        _reward_adapter = get_docking_engine(config.docking.primary_engine)
        if config.sync_reward_window_to_engine():
            console.print(
                f"[yellow]Reward window realigned to "
                f"[bold]{_reward_adapter.short_label}[/]'s score scale: "
                f"[bold]{s3.vina_min_kcal:g} -> {s3.vina_max_kcal:g}[/] "
                f"({_reward_adapter.score_unit}). The previous window was on a "
                f"different engine's scale and would have saturated the docking "
                f"reward.[/]"
            )

        # 1. Interactive parameter configuration with full guidance cards
        if interactive:
            s3.num_steps = prompt_preset_param(
                "GFlowNet Training Steps",
                "Number of Trajectory-Balance policy update iterations. Each step "
                "generates a fresh batch of molecules, docks them on GPU, and updates "
                "the GFlowNet.",
                [
                    PresetOption(
                        "Quick Smoke Test (100 steps)",
                        100,
                        "Fast sanity check (~5–15 min)",
                    ),
                    PresetOption(
                        "Balanced Standard (1,000 steps) [Recommended]",
                        1000,
                        "Strong affinity & mode discovery",
                    ),
                    PresetOption(
                        "Deep Publication Run (2,500 steps)",
                        2500,
                        "Maximum potency and Pareto diversity",
                    ),
                ],
                default_value=s3.num_steps,
                parser=int,
                validator=lambda v: None if v >= 1 else "Must be >= 1.",
                custom_hint="Enter integer training steps",
                interactive=True,
            )

            s3.batch_size = prompt_preset_param(
                "Online Batch Size (Molecules per Step)",
                "New molecules generated and docked with GPU Uni-Dock per update. "
                "32–64 saturates GPU batching without overloading 6 GB VRAM / 11 GiB.",
                [
                    PresetOption(
                        "Compact (16)", 16, "Lowest memory footprint; faster per step"
                    ),
                    PresetOption(
                        "Balanced (32) [Recommended for 6 GB VRAM]",
                        32,
                        "Good GPU utilization + safe RAM",
                    ),
                    PresetOption(
                        "Large Batch (64)", 64, "Lower gradient variance; slower per step"
                    ),
                ],
                default_value=s3.batch_size,
                parser=int,
                validator=lambda v: None if v >= 4 else "Must be >= 4.",
                custom_hint="Enter online batch size",
                interactive=True,
            )
            s3.num_replay = s3.batch_size

            s3.search_mode = prompt_preset_param(
                "In-Loop Uni-Dock Search Mode",
                "Exhaustiveness of GPU docking inside the GFlowNet loop. 'fast' is "
                "ideal for high-throughput RL; Stage 5 re-docks top hits with 'detail'.",
                [
                    PresetOption(
                        "fast [Recommended]",
                        "fast",
                        "3–5× faster training; refined later in Stage 5",
                    ),
                    PresetOption(
                        "balance",
                        "balance",
                        "Higher in-loop pose accuracy at extra runtime",
                    ),
                ],
                default_value=s3.search_mode,
                parser=str,
                validator=lambda v: (
                    None if v in ("fast", "balance") else "Use 'fast' or 'balance'."
                ),
                interactive=True,
            )

            config.max_gpu_memory_mb = prompt_preset_param(
                "Stage 3 Uni-Dock GPU Memory Cap (--max_gpu_memory, MB)",
                "Caps Uni-Dock CUDA memory while PyTorch GFlowNet shares the GPU. "
                "Also guarded dynamically via torch.cuda.mem_get_info() against OOM.",
                [
                    PresetOption(
                        "Safe 6 GB GPU (2000 MB) [Recommended]",
                        2000,
                        "Safe co-residency on RTX 3050 6 GB",
                    ),
                    PresetOption(
                        "Conservative (1500 MB)",
                        1500,
                        "Extra headroom if desktop uses VRAM",
                    ),
                    PresetOption(
                        "High-VRAM GPU (4096 MB)", 4096, "For 12+ GB workstation GPUs"
                    ),
                ],
                default_value=config.max_gpu_memory_mb,
                parser=int,
                validator=lambda v: None if v >= 512 else "Must be >= 512 MB.",
                custom_hint="Enter VRAM limit in MB",
                interactive=True,
            )

            # Presets are derived from the PRIMARY ENGINE's own default reward
            # window so the offered values are always on the right score scale
            # (kcal/mol for Vina/Vinardo/AD4/FRED, CHEMPLP units for PLANTS).
            _rw_hi = config.docking.default_reward_window()[1]
            _unit = _reward_adapter.score_unit
            s3.vina_max_kcal = prompt_preset_param(
                f"Target High-Affinity {_reward_adapter.short_label} Ceiling ({_unit})",
                f"{_reward_adapter.short_label} scores map linearly from "
                "[floor, target] -> [0, 1]. Set target slightly stronger than your "
                "co-crystal ligand's score.",
                [
                    PresetOption(
                        f"Moderate Pocket ({_rw_hi * 0.833:.4g} {_unit})",
                        round(_rw_hi * 0.833, 4),
                        "Good for shallow/polar pockets",
                    ),
                    PresetOption(
                        f"Standard Target ({_rw_hi:.4g} {_unit}) [Recommended]",
                        round(_rw_hi, 4),
                        "Ideal for kinases/proteases",
                    ),
                    PresetOption(
                        f"Deep Hydrophobic Pocket ({_rw_hi * 1.167:.4g} {_unit})",
                        round(_rw_hi * 1.167, 4),
                        "Prevents early reward saturation",
                    ),
                ],
                default_value=s3.vina_max_kcal,
                parser=float,
                validator=lambda v: (
                    None if v < s3.vina_min_kcal else f"Must be < {s3.vina_min_kcal}."
                ),
                custom_hint=f"Enter target {_unit} (e.g. {_rw_hi:g})",
                interactive=True,
            )

            s3.docking_weight = prompt_preset_param(
                "Docking vs. QED Objective Weight (Docking Fraction)",
                "Relative importance of docking affinity vs. QED drug-likeness "
                "(QED weight = 1 - docking weight).",
                [
                    PresetOption(
                        "Potency-Focused (0.80 Dock / 0.20 QED)",
                        0.80,
                        "Prioritizes stronger Vina scores",
                    ),
                    PresetOption(
                        "Balanced (0.70 Dock / 0.30 QED) [Recommended]",
                        0.70,
                        "Strong binders with good drug-likeness",
                    ),
                    PresetOption(
                        "Drug-Likeness Balanced (0.50 / 0.50)",
                        0.50,
                        "Equal emphasis on QED and binding",
                    ),
                ],
                default_value=s3.docking_weight,
                parser=float,
                validator=lambda v: None if 0.0 < v < 1.0 else "Must be between 0 and 1.",
                custom_hint="Enter docking weight in (0, 1)",
                interactive=True,
            )
            s3.qed_weight = round(1.0 - s3.docking_weight, 3)

            s3.max_heavy_atoms = prompt_preset_param(
                "Heavy-Atom Cap (RxnFlow native generation.max_atoms)",
                "Single source of truth preventing Vina size reward-hacking "
                "(no duplicate penalty). Molecules above this count are masked/penalized "
                "natively by RxnFlow.",
                [
                    PresetOption(
                        "Lead-Like Strict (34 heavy atoms)",
                        34,
                        "Compact ligands with high LE",
                    ),
                    PresetOption(
                        "Standard Drug-Like (38 heavy atoms) [Recommended]",
                        38,
                        "Prevents Vina size inflation (~500 Da)",
                    ),
                    PresetOption(
                        "Extended (42 heavy atoms)",
                        42,
                        "Permits larger peptidomimetic/macro-scaffolds",
                    ),
                ],
                default_value=s3.max_heavy_atoms,
                parser=int,
                validator=lambda v: None if 15 <= v <= 70 else "Must be in [15, 70].",
                custom_hint="Enter max heavy atoms",
                interactive=True,
            )

            s3.heavy_atom_penalty_ratio = prompt_preset_param(
                "Heavy-Atom & Property Penalty Mode",
                "Controls RxnFlow's native property_penalty_ratio. 0.2 smoothly decays "
                "rewards beyond the cap; 0.0 applies a strict hard zero penalty.",
                [
                    PresetOption(
                        "Soft Decay (ratio = 0.2) [Recommended]",
                        0.2,
                        "Smooth gradient near boundary",
                    ),
                    PresetOption(
                        "Strict Hard Cap (ratio = 0.0)",
                        0.0,
                        "Zero reward for any size/MW/TPSA violation",
                    ),
                ],
                default_value=s3.heavy_atom_penalty_ratio,
                parser=float,
                validator=lambda v: None if v >= 0.0 else "Must be >= 0.0.",
                interactive=True,
            )

            s3.enable_clogp_window = prompt_confirm(
                f"Apply optional soft cLogP window ({s3.clogp_min:.1f} to "
                f"{s3.clogp_max:.1f}) inside docking reward? "
                "(RxnFlow handles MW/TPSA/heavy-atoms natively; cLogP is optional)",
                default=s3.enable_clogp_window,
                interactive=True,
            )

            s3.checkpoint_every = prompt_preset_param(
                "Checkpoint Interval (Steps)",
                "How often to save resumable checkpoints (model, optimizer, replay).",
                [
                    PresetOption(
                        "Every 100 steps [Recommended]", 100, "Frequent recovery points"
                    ),
                    PresetOption("Every 200 steps", 200, "Balanced I/O and safety"),
                    PresetOption("Every 500 steps", 500, "Minimal disk I/O on long runs"),
                ],
                default_value=min(s3.checkpoint_every, s3.num_steps),
                parser=int,
                validator=lambda v: None if v >= 1 else "Must be >= 1.",
                interactive=True,
            )

            s3.num_samples = prompt_preset_param(
                "Post-Training Sampling Count",
                "Synthesis trajectories sampled from the trained EMA policy after "
                "training for downstream Stage 4 filtering and diversity clustering.",
                [
                    PresetOption(
                        "Quick (1,000 samples)", 1000, "Fast screening (~1–3 min scoring)"
                    ),
                    PresetOption(
                        "Standard (5,000 samples) [Recommended]",
                        5000,
                        "Rich scaffold diversity for Stage 4",
                    ),
                    PresetOption(
                        "Publication Deep (10,000 samples)",
                        10000,
                        "Maximum mode coverage before clustering",
                    ),
                ],
                default_value=s3.num_samples,
                parser=int,
                validator=lambda v: None if v >= 10 else "Must be >= 10.",
                custom_hint="Enter integer sample count",
                interactive=True,
            )

            config.seed = prompt_preset_param(
                "Random Seed",
                "Controls PyTorch, NumPy, RDKit ETKDGv3, and Uni-Dock reproducibility.",
                [
                    PresetOption(
                        "Seed 42 [Recommended]", 42, "Standard deterministic seed"
                    ),
                    PresetOption("Seed 1", 1, "Alternate replicate seed"),
                    PresetOption("Seed 2026", 2026, "Alternate replicate seed"),
                ],
                default_value=config.seed,
                parser=int,
                interactive=True,
            )

        config.save_yaml()

        # Detect any existing Stage 3 checkpoint (read-only, VRAM-free)
        ckpt_info = inspect_stage3_checkpoint(
            config.project_dir, target_steps=s3.num_steps
        )
        sample_only = bool(s3.sample_only_from_checkpoint) or bool(
            getattr(config, "_sample_only_once", False)
        )
        resume_ckpt: Path | None = None
        resume_saved_step: int = 0
        run_dir: Path

        oracle_cache_path = stage_dir / "oracle_cache.jsonl"
        metrics_csv_path = stage_dir / "training_metrics.csv"

        if sample_only:
            if not ckpt_info["exists"] or not ckpt_info["path"]:
                raise RuntimeError(
                    "sample_only_from_checkpoint=True was requested, but no saved "
                    f"Stage 3 checkpoint was found under {stage_dir}."
                )
            resume_ckpt = Path(ckpt_info["path"])
            resume_saved_step = int(ckpt_info["step"] or 0)
            run_dir = Path(ckpt_info["run_dir"] or resume_ckpt.parents[1])
            console.print(
                f"[bold cyan]Early-Finish Mode:[/] Skipping remaining training and "
                f"sampling directly from checkpoint step {resume_saved_step} "
                f"([cyan]{resume_ckpt}[/])."
            )
        elif ckpt_info["exists"] and ckpt_info["path"]:
            found_ckpt = Path(ckpt_info["path"])
            found_step = int(ckpt_info["step"] or 0)
            found_run_dir = Path(ckpt_info["run_dir"] or found_ckpt.parents[1])
            should_resume = bool(s3.resume_from_checkpoint)
            if interactive:
                if found_step < s3.num_steps:
                    should_resume = prompt_confirm(
                        f"Found Stage 3 checkpoint at step {found_step}/{s3.num_steps} "
                        f"({found_ckpt}). Resume in-place from step {found_step}?",
                        default=should_resume,
                        interactive=True,
                    )
                else:
                    should_resume = prompt_confirm(
                        f"Found Stage 3 checkpoint already at step {found_step} >= "
                        f"target {s3.num_steps} ({found_ckpt}). Reuse it for sampling?",
                        default=should_resume,
                        interactive=True,
                    )
            if should_resume:
                resume_ckpt = found_ckpt
                resume_saved_step = found_step
                run_dir = found_run_dir
            else:
                run_idx = 1
                while (stage_dir / f"run_{run_idx:03d}").exists():
                    run_idx += 1
                run_dir = stage_dir / f"run_{run_idx:03d}"
        else:
            run_idx = 1
            while (stage_dir / f"run_{run_idx:03d}").exists():
                run_idx += 1
            run_dir = stage_dir / f"run_{run_idx:03d}"

        if resume_ckpt is None and metrics_csv_path.exists():
            # Archive previous metrics only when intentionally starting a fresh run
            prev_idx = 1
            while (stage_dir / f"training_metrics_prev_{prev_idx:03d}.csv").exists():
                prev_idx += 1
            metrics_csv_path.rename(
                stage_dir / f"training_metrics_prev_{prev_idx:03d}.csv"
            )

        primary_engine = config.docking.primary_engine
        primary_adapter = get_docking_engine(primary_engine)
        rec_art_map = dict(s1_art.get("receptor_artifacts_by_engine") or {})
        primary_rec_art = rec_art_map.get(primary_engine)
        if not primary_rec_art:
            rec_clean = Path(
                s1_art.get("receptor_clean_pdb")
                or Path(config.project_dir) / "stage1_target" / "receptor_clean.pdb"
            )
            ref_sdf_raw = s1_art.get("ref_ligand_crystal_sdf")
            ref_sdf_p = Path(ref_sdf_raw) if ref_sdf_raw else None
            primary_rec_art = primary_adapter.prepare_receptor(
                rec_clean,
                ref_sdf_p,
                box_center,
                box_size,
                Path(config.project_dir) / "stage1_target" / "engine_receptors",
                cfg=config,
                receptor_pdbqt=Path(receptor_pdbqt),
            )

        reward_settings: dict[str, Any] = {
            "receptor_pdbqt": str(receptor_pdbqt),
            "box_center": [float(x) for x in box_center],
            "box_size": [float(x) for x in box_size],
            "search_mode": s3.search_mode,
            "max_gpu_memory_mb": int(config.max_gpu_memory_mb),
            "num_workers": int(config.num_workers),
            "vina_min_kcal": float(s3.vina_min_kcal),
            "vina_max_kcal": float(s3.vina_max_kcal),
            "protonate_ligands": bool(config.protonate_ligands),
            "ligand_ph": float(config.ligand_ph),
            "enable_clogp_window": bool(s3.enable_clogp_window),
            "clogp_min": float(s3.clogp_min),
            "clogp_max": float(s3.clogp_max),
            "seed": int(config.seed),
            "oracle_cache_path": str(oracle_cache_path),
        }
        # Only attach non-Vina engine keys when switching engines so legacy Vina
        # checkpoints (like De_Novo) match saved_config == config.to_dict() identically.
        if primary_engine != "unidock_vina":
            reward_settings["engine_id"] = primary_engine
            reward_settings["receptor_artifacts"] = primary_rec_art

        rxn_cfg = _build_rxnflow_config(
            config=config,
            env_dir=str(env_dir),
            reward_settings=reward_settings,
            source_block_count=source_block_count,
        )
        reward_fn = DockingQEDReward(
            **rxn_cfg.reward.settings,
            docking_cfg=config.docking if primary_engine != "unidock_vina" else None,
        )

        remaining_steps = (
            0
            if sample_only
            else (
                max(0, int(s3.num_steps) - resume_saved_step)
                if resume_ckpt is not None
                else int(s3.num_steps)
            )
        )
        mode_summary = (
            f"Sample-only from Step {resume_saved_step} checkpoint"
            if sample_only
            else (
                f"Resuming in-place Step {resume_saved_step} → {s3.num_steps} "
                f"({remaining_steps} left; {len(reward_fn.raw_metrics):,} cached SMILES)"
                if resume_ckpt is not None and remaining_steps > 0
                else (
                    f"Checkpoint already at Step {resume_saved_step} >= {s3.num_steps} "
                    "(proceeding to EMA sampling)"
                    if resume_ckpt is not None
                    else f"Fresh run 0 → {s3.num_steps}"
                )
            )
        )

        info_panel(
            "Stage 3 Training Configuration Summary",
            f"[bold]Run Directory:[/] {run_dir}\n"
            f"[bold]Execution Mode:[/] {mode_summary}\n"
            f"[bold]Steps × Batch:[/] {s3.num_steps} × {s3.batch_size} | "
            f"[bold]Checkpoint Every:[/] {s3.checkpoint_every} steps | "
            f"[bold]Uni-Dock Mode:[/] {s3.search_mode} "
            f"(VRAM cap {config.max_gpu_memory_mb} MB, live-guarded)\n"
            f"[bold]Objectives:[/] Docking (w={s3.docking_weight:.2f}, "
            f"range [{s3.vina_min_kcal}, {s3.vina_max_kcal}]) + "
            f"QED (w={s3.qed_weight:.2f}) | "
            f"[bold]Native max_atoms:[/] {s3.max_heavy_atoms} "
            f"(ratio={s3.heavy_atom_penalty_ratio})\n"
            f"[bold]Workers:[/] Reward CPU pool={config.num_workers} (spawn) | "
            f"Retrosynthesis workers={s3.trainer_num_workers} "
            "(low to avoid RAM stacking)",
            border_style="green",
        )

        pipeline_log = Path(config.project_dir) / "pipeline.log"

        if sample_only or (resume_ckpt is not None and remaining_steps == 0):
            assert resume_ckpt is not None
            checkpoint_path = resume_ckpt
            console.print(
                f"[bold green]Using checkpoint at step {resume_saved_step}:[/] "
                f"[cyan]{checkpoint_path}[/]"
            )
        else:
            resuming_in_place = resume_ckpt is not None
            if resuming_in_place:
                trim_info = _truncate_stage3_logs_to_step(
                    stage_dir, run_dir, resume_saved_step
                )
                retained_calls = trim_info.get("last_oracle_calls")
                reward_fn.total_oracle_calls = (
                    int(retained_calls)
                    if retained_calls is not None
                    else len(reward_fn.raw_metrics)
                )
                reward_fn._batch_counter = int(resume_saved_step)
                logger.info(
                    "Resuming Stage 3 in-place inside %s from step %d "
                    "(remaining=%d, oracle_calls=%d, cached_smiles=%d).",
                    run_dir,
                    resume_saved_step,
                    remaining_steps,
                    reward_fn.total_oracle_calls,
                    len(reward_fn.raw_metrics),
                )

            with Progress(
                SpinnerColumn(),
                TextColumn("{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
                console=console,
            ) as progress:
                init_desc = (
                    f"[green]Resuming GFlowNet from step {resume_saved_step}..."
                    if resuming_in_place
                    else "[green]Initializing RxnFlow v2 GFlowNet..."
                )
                task_id = progress.add_task(
                    init_desc,
                    total=s3.num_steps,
                    completed=resume_saved_step if resuming_in_place else 0,
                )
                trainer = StudioRxnFlowTrainer(
                    rxn_cfg,
                    reward_fn,
                    seed=config.seed,
                    output_dir=run_dir,
                    device=config.device,
                    num_workers=s3.trainer_num_workers,
                    metrics_csv_path=metrics_csv_path,
                    pipeline_log_path=pipeline_log,
                    mode_threshold_kcal=s3.mode_docking_threshold_kcal,
                    progress=progress,
                    progress_task_id=task_id,
                    allow_existing_dir=resuming_in_place,
                )
                if resuming_in_place:
                    trainer._mode_tracker.seed_from_history(
                        run_dir / "sample.jsonl",
                        reward_fn.raw_metrics,
                        max_step=resume_saved_step,
                    )
                    logger.info(
                        "Restored mode tracker up to step %d: unique=%d, modes=%d.",
                        resume_saved_step,
                        trainer._mode_tracker.unique_count,
                        trainer._mode_tracker.diverse_modes_count,
                    )
                checkpoint_path = trainer.run(
                    remaining_steps,
                    resume_from_checkpoint=resume_ckpt,
                )

            console.print(
                f"[bold green]Training complete![/] Checkpoint saved to "
                f"[cyan]{checkpoint_path}[/]"
            )

        # 2. Generate 300 DPI convergence figures (when training_metrics.csv exists)
        png_path = stage_dir / "convergence_curves.png"
        pdf_path = stage_dir / "convergence_curves.pdf"
        if metrics_csv_path.is_file() and metrics_csv_path.stat().st_size > 0:
            png_path, pdf_path = generate_convergence_plots(metrics_csv_path, stage_dir)
            console.print(f"[green]Convergence curves saved:[/] {png_path} & {pdf_path}")

        # 3. Post-training sampling via RxnFlowSampler
        samples_jsonl = stage_dir / "samples.jsonl"
        samples_scored_jsonl = stage_dir / "samples_scored.jsonl"

        with console.status(
            f"[green]Sampling {s3.num_samples:,} trajectories from trained EMA policy "
            f"({config.device})...[/]"
        ):
            sampler_stdout = io.StringIO()
            with contextlib.redirect_stdout(sampler_stdout):
                sampler = RxnFlowSampler(
                    checkpoint_path,
                    device=config.device,
                    env_dir=env_dir,
                )
                results = sampler.sample(
                    num_samples=s3.num_samples,
                    batch_size=s3.sample_batch_size,
                    softmax_temperature=s3.softmax_temperature,
                    seed=config.seed,
                )
                sampler.write(results, samples_jsonl, output_format="jsonl")
            if sampler_stdout.getvalue().strip():
                logger.info(
                    "RxnFlowSampler output:\n%s", sampler_stdout.getvalue().strip()
                )

        console.print(
            f"[green]Sampled {len(results):,} valid molecules with full routes →[/] "
            f"{samples_jsonl}"
        )

        # 4. Score newly sampled molecules with GPU Uni-Dock (reusing oracle cache)
        score_stats = _score_sampled_molecules(
            samples_jsonl=samples_jsonl,
            scored_jsonl=samples_scored_jsonl,
            reward_fn=reward_fn,
        )

        # Display final Stage 3 summary table
        last: dict[str, Any]
        if metrics_csv_path.is_file() and metrics_csv_path.stat().st_size > 0:
            df_m = pd.read_csv(metrics_csv_path)
            if not df_m.empty:
                last = df_m.iloc[-1].to_dict()
            else:
                last = {
                    "step": resume_saved_step,
                    "oracle_calls": reward_fn.total_oracle_calls,
                    "top10_docking": score_stats["best_sampled_vina_kcal"],
                    "mean_qed": 0.0,
                    "unique_molecules": len(reward_fn.raw_metrics),
                    "diverse_modes": 0,
                }
        else:
            last = {
                "step": resume_saved_step,
                "oracle_calls": reward_fn.total_oracle_calls,
                "top10_docking": score_stats["best_sampled_vina_kcal"],
                "mean_qed": 0.0,
                "unique_molecules": len(reward_fn.raw_metrics),
                "diverse_modes": 0,
            }

        tbl = Table(
            title="Stage 3 Training & Sampling Summary", header_style="bold green"
        )
        tbl.add_column("Metric", style="bold")
        tbl.add_column("Value")
        tbl.add_row(
            "Final Step / Total Oracle Calls",
            f"{int(last['step'])} / {int(last['oracle_calls']):,}",
        )
        tbl.add_row("Top-10 Mean Training Vina (kcal/mol)", str(last["top10_docking"]))
        tbl.add_row("Final Batch Mean QED", f"{float(last['mean_qed']):.3f}")
        tbl.add_row(
            "Unique Molecules / Diverse Modes",
            f"{int(last['unique_molecules']):,} / {int(last['diverse_modes'])}",
        )
        tbl.add_row(
            "Valid Sampled / Unique Sampled",
            f"{score_stats['total_valid_samples']:,} / "
            f"{score_stats['unique_sampled_smiles']:,}",
        )
        tbl.add_row(
            "Best Sampled Vina Score (kcal/mol)",
            str(score_stats["best_sampled_vina_kcal"]),
        )
        console.print(tbl)

        artifacts = {
            "run_dir": str(run_dir.resolve()),
            "checkpoint_path": str(checkpoint_path.resolve()),
            "training_metrics_csv": str(metrics_csv_path.resolve()),
            "convergence_png": str(png_path.resolve()),
            "convergence_pdf": str(pdf_path.resolve()),
            "samples_jsonl": str(samples_jsonl.resolve()),
            "samples_scored_jsonl": str(samples_scored_jsonl.resolve()),
            "oracle_cache_jsonl": str(oracle_cache_path.resolve()),
            "sampling_stats": score_stats,
        }
        summary_dict = {
            "Steps": str(int(last["step"])),
            "Top10Vina": str(last["top10_docking"]),
            "Modes": str(int(last["diverse_modes"])),
            "Samples": f"{score_stats['unique_sampled_smiles']:,}",
        }
        state.mark_completed(3, artifacts=artifacts, summary=summary_dict)
        return artifacts

    except (_GracefulStopInterrupt, KeyboardInterrupt) as exc:
        latest_info = inspect_stage3_checkpoint(
            config.project_dir, target_steps=s3.num_steps
        )
        paused_step = getattr(exc, "saved_step", None) or latest_info.get("step")
        ckpt_saved = getattr(exc, "checkpoint_path", None) or latest_info.get("path")
        rec = state.get_stage(3)
        if ckpt_saved:
            rec.artifacts["checkpoint_path"] = str(ckpt_saved)
        if latest_info.get("run_dir"):
            rec.artifacts["run_dir"] = str(latest_info["run_dir"])
        if paused_step is not None:
            rec.summary["PausedAtStep"] = f"{paused_step}/{s3.num_steps}"
            pause_msg = (
                f"Paused cleanly at step {paused_step}/{s3.num_steps} (checkpoint saved)"
            )
        else:
            pause_msg = "Interrupted by user"
        state.mark_failed(3, pause_msg, interrupted=True)
        console.print(f"[bold yellow]{pause_msg}[/]")
        raise
    except Exception as exc:
        logger.exception("Stage 3 failed")
        state.mark_failed(3, str(exc))
        error_panel(
            "Stage 3 Failed",
            str(exc),
            tips=[
                "If CUDA OOM occurred, reduce --max_gpu_memory (e.g. 1500 MB) "
                "or online batch size (16).",
                "Check that Stage 1 receptor.pdbqt and Stage 2 env_dir are valid.",
                f"See full traceback in {Path(config.project_dir) / 'pipeline.log'}.",
            ],
        )
        raise
