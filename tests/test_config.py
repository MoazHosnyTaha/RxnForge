"""Unit tests for StudioConfig, YAML serialization, and PipelineState resumability."""

from __future__ import annotations

from pathlib import Path

import pytest

from rxnforge.config import HardwareInfo, PipelineState, StudioConfig


def test_config_yaml_roundtrip(tmp_path: Path) -> None:
    hw = HardwareInfo(
        cpu_cores=12,
        ram_total_gb=11.0,
        ram_available_gb=4.1,
        gpu_name="RTX 3050",
        gpu_vram_total_mb=6144,
        gpu_vram_free_mb=5200,
        cuda_available=True,
        recommended_workers=4,
        recommended_stage3_gpu_mb=2000,
        recommended_standalone_gpu_mb=3500,
    )
    cfg = StudioConfig.with_hardware_defaults(project_dir=tmp_path / "proj", hw=hw)
    assert cfg.num_workers == 4
    assert cfg.max_gpu_memory_mb == 2000
    assert cfg.stage3.trainer_num_workers == 1
    assert cfg.protonate_ligands is True
    assert cfg.ligand_ph == 7.4

    saved = cfg.save_yaml()
    loaded = StudioConfig.load_yaml(saved)
    assert loaded.to_dict() == cfg.to_dict()


def test_smoke_test_preset_defaults(tmp_path: Path) -> None:
    cfg = StudioConfig.smoke_test_preset(project_dir=tmp_path / "smoke")
    assert cfg.stage1.pdb_id == "1KE6"
    assert cfg.stage3.num_steps == 20
    assert cfg.stage3.trainer_num_workers == 1
    cfg.validate()


def test_config_validation_rejects_bad_vina_range(tmp_path: Path) -> None:
    cfg = StudioConfig.with_hardware_defaults(project_dir=tmp_path)
    cfg.stage3.vina_min_kcal = -10.0
    cfg.stage3.vina_max_kcal = -6.0
    with pytest.raises(ValueError, match="more negative"):
        cfg.validate()


def test_pipeline_state_resume_progression(tmp_path: Path) -> None:
    state = PipelineState.load(tmp_path)
    assert state.next_stage_to_run() == 1

    state.mark_started(1)
    assert state.get_stage(1).status == "in_progress"

    state.mark_completed(
        1, artifacts={"receptor_pdbqt": "rec.pdbqt"}, summary={"PDB": "1KE6"}
    )
    reloaded = PipelineState.load(tmp_path)
    assert reloaded.get_stage(1).status == "completed"
    assert reloaded.get_stage(1).artifacts["receptor_pdbqt"] == "rec.pdbqt"
    assert reloaded.next_stage_to_run() == 2

    reloaded.mark_failed(2, "interrupted", interrupted=True)
    reloaded2 = PipelineState.load(tmp_path)
    assert reloaded2.get_stage(2).status == "interrupted"
    assert reloaded2.next_stage_to_run() == 2
