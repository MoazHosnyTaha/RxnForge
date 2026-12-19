"""End-to-end tests for Stage 3 checkpoint pause, graceful stop, resume & early finish."""

from __future__ import annotations

import json
import os
import signal
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

from rxnforge.config import PipelineState, StudioConfig, resolve_data_dir
from rxnforge.gui.app import create_app
from rxnforge.stages import stage3_train as s3_mod
from rxnforge.stages.stage2_env import run_stage2
from rxnforge.stages.stage3_train import (
    _GracefulStopInterrupt,
    inspect_stage3_checkpoint,
    run_stage3,
)
from rxnforge.utils.docking import BatchDockingResult, LigandPrepResult


@pytest.fixture(scope="module")
def prepared_mini_env_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build a tiny self-contained Stage 2 explore env from bundled RxnForge data."""
    root = tmp_path_factory.mktemp("rxnforge_mini_s2")
    data_dir = resolve_data_dir()
    src_smi = data_dir / "building_blocks" / "example_5k.smi"
    mini_smi = root / "mini_150.smi"
    lines = src_smi.read_text(encoding="utf-8").splitlines()[:150]
    mini_smi.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cfg = StudioConfig.smoke_test_preset(project_dir=root / "proj")
    cfg.stage2.block_smi_path = str(mini_smi)
    cfg.stage2.min_library_size = 2
    cfg.num_workers = 2
    state = PipelineState.load(cfg.project_dir)
    art = run_stage2(cfg, state, interactive=False)
    return Path(art["env_dir"])


def _install_fast_docking_mocks(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Mock ligand 3D prep + Uni-Dock so real GFlowNet training runs fast on CPU."""
    stats = {"dock_calls": 0, "docked_ligands": 0}

    def _fake_prep(
        lig_pairs: list[tuple[str, str]],
        out_dir: Path,
        **kwargs: Any,
    ) -> list[LigandPrepResult]:
        del kwargs
        out_dir.mkdir(parents=True, exist_ok=True)
        results: list[LigandPrepResult] = []
        for mid, smi in lig_pairs:
            p = out_dir / f"{mid}.pdbqt"
            p.write_text("REMARK MOCK\n", encoding="utf-8")
            results.append(
                LigandPrepResult(
                    mol_id=mid,
                    smiles=smi,
                    protonated_smiles=smi,
                    pdbqt_path=str(p),
                    success=True,
                    backend="mock",
                )
            )
        return results

    def _fake_dock(
        *,
        ligand_pdbqts: dict[str, Path],
        out_dir: Path,
        **kwargs: Any,
    ) -> BatchDockingResult:
        del kwargs
        out_dir.mkdir(parents=True, exist_ok=True)
        stats["dock_calls"] += 1
        stats["docked_ligands"] += len(ligand_pdbqts)
        scores = {
            mid: round(-7.5 - 0.12 * (idx % 12), 3)
            for idx, mid in enumerate(ligand_pdbqts)
        }
        return BatchDockingResult(
            scores_kcal=scores,
            poses={},
            output_pdbqts={},
            failed_ids=[],
            effective_gpu_memory_mb=0,
        )

    monkeypatch.setattr(s3_mod, "batch_prepare_ligands_pdbqt", _fake_prep)
    monkeypatch.setattr(s3_mod, "run_unidock_batch", _fake_dock)
    return stats


def _make_stage3_project(
    tmp_path: Path, env_dir: Path, *, num_steps: int = 4, checkpoint_every: int = 2
) -> tuple[StudioConfig, PipelineState]:
    pdir = tmp_path / "s3_ckpt_proj"
    (pdir / "stage1_target").mkdir(parents=True, exist_ok=True)
    rec = pdir / "stage1_target" / "receptor.pdbqt"
    rec.write_text(
        "ATOM      1  C   ALA A   1       0.000   0.000   0.000\n", encoding="utf-8"
    )

    cfg = StudioConfig.smoke_test_preset(project_dir=pdir, pdb_id="1KE6")
    cfg.device = "cpu"
    cfg.num_workers = 1
    cfg.stage2.env_dir = str(env_dir)
    cfg.stage3.num_steps = num_steps
    cfg.stage3.batch_size = 4
    cfg.stage3.num_replay = 4
    cfg.stage3.checkpoint_every = checkpoint_every
    cfg.stage3.log_every = 1
    cfg.stage3.num_samples = 6
    cfg.stage3.sample_batch_size = 4
    cfg.stage3.trainer_num_workers = 0
    cfg.stage3.resume_from_checkpoint = True
    cfg.stage3.sample_only_from_checkpoint = False
    cfg.save_yaml()

    state = PipelineState.load(pdir)
    state.mark_completed(
        1,
        {
            "receptor_pdbqt": str(rec),
            "box_center": [0.0, 0.0, 0.0],
            "box_size": [20.0, 20.0, 20.0],
        },
        {"status": "PASS"},
    )
    state.mark_completed(
        2,
        {"env_dir": str(env_dir), "specs": {"source_block_count": 5000}},
        {"blocks": 5000},
    )
    return cfg, state


def test_stage3_config_backward_compat() -> None:
    legacy = StudioConfig().to_dict()
    legacy["stage3"].pop("resume_from_checkpoint", None)
    legacy["stage3"].pop("sample_only_from_checkpoint", None)
    legacy["stage3"]["checkpoint_every"] = 200
    loaded = StudioConfig.from_dict(legacy)
    assert loaded.stage3.checkpoint_every == 200
    assert loaded.stage3.resume_from_checkpoint is True
    assert loaded.stage3.sample_only_from_checkpoint is False


def test_stage3_checkpoint_resume_4_to_8_steps_and_runtime_reconciliation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prepared_mini_env_dir: Path,
) -> None:
    env_dir = prepared_mini_env_dir
    _install_fast_docking_mocks(monkeypatch)
    cfg, state = _make_stage3_project(tmp_path, env_dir, num_steps=4, checkpoint_every=2)
    pdir = Path(cfg.project_dir)

    # 1. Run initial 4 steps
    art1 = run_stage3(cfg, state, interactive=False)
    run_001 = pdir / "stage3_train" / "run_001"
    assert run_001.is_dir()
    assert (run_001 / "checkpoints" / "latest.ckpt").is_file()
    assert (run_001 / "checkpoints" / "step_000004.ckpt").is_file()
    assert (run_001 / "checkpoints" / "checkpoint_meta.json").is_file()
    assert Path(art1["samples_scored_jsonl"]).is_file()

    metrics_csv = pdir / "stage3_train" / "training_metrics.csv"
    df1 = pd.read_csv(metrics_csv)
    assert df1["step"].tolist() == [1, 2, 3, 4]

    cache_path = pdir / "stage3_train" / "oracle_cache.jsonl"
    cached_before = [
        json.loads(ln)["smiles"]
        for ln in cache_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(cached_before) > 0

    # Simulate an uncheckpointed trailing Step 5 crash row in metrics & JSONLs
    with metrics_csv.open("a", encoding="utf-8") as fh:
        fh.write("5,9999,-9.99,-9.99,0.9,0.9,9999,999\n")
    with (run_001 / "training.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"step": 5, "loss": 0.1}) + "\n")
    with (run_001 / "sample.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"step": 5, "valid": True, "final_smiles": "CCO"}) + "\n")

    # Also simulate a legacy rxnflow_studio checkpoint reward_class string to prove
    # 100% backward-compatible resume of pre-rebrand campaigns (e.g. De_Novo)
    latest_ckpt = run_001 / "checkpoints" / "latest.ckpt"
    raw_ckpt = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
    raw_ckpt["reward_class"] = "rxnflow_studio.stages.stage3_train.UniDockQEDReward"
    torch.save(raw_ckpt, latest_ckpt)

    # 2. Resume in-place from Step 4 -> Step 8 while changing runtime-only fields
    cfg.stage3.num_steps = 8
    cfg.stage3.checkpoint_every = 3
    cfg.num_workers = 2
    run_stage3(cfg, state, interactive=False)

    resumed_ckpt = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
    assert resumed_ckpt["reward_class"] == "rxnforge.stages.stage3_train.UniDockQEDReward"

    assert not (pdir / "stage3_train" / "run_002").exists()
    df2 = pd.read_csv(metrics_csv)
    assert df2["step"].tolist() == [1, 2, 3, 4, 5, 6, 7, 8]
    # Monotonic cumulative oracle calls & unique counts (no drop at Step 5)
    assert df2["oracle_calls"].is_monotonic_increasing
    assert df2["unique_molecules"].is_monotonic_increasing

    tr_steps = [
        json.loads(ln)["step"]
        for ln in (run_001 / "training.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert tr_steps == [1, 2, 3, 4, 5, 6, 7, 8]

    cached_after = {
        json.loads(ln)["smiles"]
        for ln in cache_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    assert set(cached_before).issubset(cached_after)

    # 3. Changing an immutable parameter raises a clear field-level ValueError
    cfg.stage3.num_steps = 10
    cfg.stage3.max_heavy_atoms = 44
    with pytest.raises(ValueError, match="generation\\.max_atoms"):
        run_stage3(cfg, state, interactive=False)


def test_stage3_graceful_sigterm_and_early_finish_from_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prepared_mini_env_dir: Path,
) -> None:
    env_dir = prepared_mini_env_dir
    _install_fast_docking_mocks(monkeypatch)
    cfg, state = _make_stage3_project(
        tmp_path, env_dir, num_steps=10, checkpoint_every=100
    )
    pdir = Path(cfg.project_dir)

    # Send SIGTERM right after Step 2 completes _write_samples()
    orig_write = s3_mod.StudioRxnFlowTrainer._write_samples
    sent = {"done": False}

    def _trigger_sigterm_at_step_2(self: Any, trajectories: list[Any]) -> None:
        orig_write(self, trajectories)
        if self.step == 2 and not sent["done"]:
            sent["done"] = True
            os.kill(os.getpid(), signal.SIGTERM)

    monkeypatch.setattr(
        s3_mod.StudioRxnFlowTrainer, "_write_samples", _trigger_sigterm_at_step_2
    )

    with pytest.raises(_GracefulStopInterrupt):
        run_stage3(cfg, state, interactive=False)

    # Emergency checkpoint must be saved at Step 2 despite checkpoint_every=100
    ckpt_info = inspect_stage3_checkpoint(pdir, target_steps=10)
    assert ckpt_info["exists"] is True
    assert ckpt_info["step"] == 2
    assert ckpt_info["target_steps"] == 10
    assert Path(ckpt_info["path"]).is_file()
    assert state.get_stage(3).status == "interrupted"
    assert state.get_stage(3).summary.get("PausedAtStep") == "2/10"

    # Verify GUI API reports stage3_checkpoint accurately without modifying files
    reg_file = tmp_path / "recent.json"
    app = create_app(recent_registry_path=reg_file)
    client = TestClient(app)

    load_res = client.get("/api/projects/load", params={"project_dir": str(pdir)})
    assert load_res.status_code == 200
    assert load_res.json()["stage3_checkpoint"]["exists"] is True
    assert load_res.json()["stage3_checkpoint"]["step"] == 2
    assert load_res.json()["stage3_checkpoint"]["target_steps"] == 10

    stat_res = client.get("/api/pipeline/status", params={"project_dir": str(pdir)})
    assert stat_res.status_code == 200
    assert stat_res.json()["stage3_checkpoint"]["step"] == 2

    # Remove sidecar meta to test size-matched step_XXXXXX.ckpt detection path
    meta_p = Path(ckpt_info["run_dir"]) / "checkpoints" / "checkpoint_meta.json"
    meta_p.unlink()
    ckpt_no_meta = inspect_stage3_checkpoint(pdir, target_steps=10)
    assert ckpt_no_meta["exists"] is True and ckpt_no_meta["step"] == 2

    # Early Finish mode: sample directly from Step 2 checkpoint without more training
    monkeypatch.setattr(s3_mod.StudioRxnFlowTrainer, "_write_samples", orig_write)
    cfg.stage3.sample_only_from_checkpoint = True
    art_early = run_stage3(cfg, state, interactive=False)
    assert state.get_stage(3).status == "completed"
    assert Path(art_early["samples_jsonl"]).is_file()
    assert Path(art_early["samples_scored_jsonl"]).is_file()
    df_final = pd.read_csv(pdir / "stage3_train" / "training_metrics.csv")
    assert df_final["step"].tolist() == [1, 2]
