"""Configuration schema, hardware auto-detection, logging, and resumable state."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import yaml

SCHEMA_VERSION = "1.0"
STAGE_NAMES: dict[int, str] = {
    1: "Target Prep & Oracle Validation",
    2: "Synthesis Environment",
    3: "GFlowNet Training & Sampling",
    4: "Filtering, Diversity, Novelty & Route Audit",
    5: "High-Precision Re-Docking, Rescoring & QC",
}


@dataclass
class HardwareInfo:
    """Detected host CPU, RAM, disk, and GPU capabilities."""

    cpu_cores: int
    ram_total_gb: float
    ram_available_gb: float
    gpu_name: str | None
    gpu_vram_total_mb: int
    gpu_vram_free_mb: int
    cuda_available: bool
    recommended_workers: int
    recommended_stage3_gpu_mb: int
    recommended_standalone_gpu_mb: int


def _read_meminfo_gb() -> tuple[float, float]:
    """Read total and available RAM in GiB on Linux, falling back safely."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        values: dict[str, int] = {}
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                try:
                    values[parts[0][:-1]] = int(parts[1])
                except ValueError:
                    continue
        total_kb = values.get("MemTotal", 0)
        avail_kb = values.get("MemAvailable", values.get("MemFree", 0))
        if total_kb > 0:
            return round(total_kb / (1024 * 1024), 2), round(avail_kb / (1024 * 1024), 2)
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        total_gb = round((pages * page_size) / (1024**3), 2)
        return total_gb, round(total_gb * 0.5, 2)
    except (ValueError, OSError, AttributeError):
        return 8.0, 4.0


def _query_nvidia_smi() -> tuple[str | None, int, int]:
    """Return (gpu_name, total_vram_mb, free_vram_mb) via nvidia-smi."""
    if not shutil.which("nvidia-smi"):
        return None, 0, 0
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if len(parts) >= 3:
                return parts[0], int(float(parts[1])), int(float(parts[2]))
    except Exception:
        pass
    return None, 0, 0


def detect_hardware() -> HardwareInfo:
    """Inspect system CPU, RAM, and GPU to derive safe pipeline defaults."""
    cpu_cores = max(1, os.cpu_count() or 1)
    ram_total_gb, ram_avail_gb = _read_meminfo_gb()
    gpu_name, vram_total_mb, vram_free_mb = _query_nvidia_smi()

    cuda_available = False
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available and gpu_name is None:
            gpu_name = torch.cuda.get_device_name(0)
            free_b, total_b = torch.cuda.mem_get_info()
            vram_total_mb = int(total_b // (1024 * 1024))
            vram_free_mb = int(free_b // (1024 * 1024))
    except Exception:
        cuda_available = False

    # Guard against RAM contention on laptops/workstations with <= 16 GiB RAM
    if ram_avail_gb < 8.0 or ram_total_gb <= 16.0:
        rec_workers = min(4, max(1, cpu_cores - 2))
    else:
        rec_workers = max(1, cpu_cores - 2)

    # Guard GPU VRAM when PyTorch GFlowNet and Uni-Dock share the GPU
    if vram_total_mb <= 0:
        rec_s3_gpu = 2000
        rec_standalone_gpu = 3000
    elif vram_total_mb <= 8192:
        rec_s3_gpu = min(2000, max(512, vram_free_mb - 1200))
        rec_standalone_gpu = min(3500, max(1024, vram_free_mb - 800))
    else:
        rec_s3_gpu = min(4096, max(2000, vram_free_mb // 2))
        rec_standalone_gpu = min(8192, max(3000, vram_free_mb - 1500))

    return HardwareInfo(
        cpu_cores=cpu_cores,
        ram_total_gb=ram_total_gb,
        ram_available_gb=ram_avail_gb,
        gpu_name=gpu_name,
        gpu_vram_total_mb=vram_total_mb,
        gpu_vram_free_mb=vram_free_mb,
        cuda_available=cuda_available,
        recommended_workers=rec_workers,
        recommended_stage3_gpu_mb=rec_s3_gpu,
        recommended_standalone_gpu_mb=rec_standalone_gpu,
    )


def resolve_data_dir(explicit_dir: str | Path | None = None) -> Path:
    """Locate the RxnFlow reaction templates & demo building-blocks directory.

    Resolution order:
    1. Explicit ``explicit_dir`` (supports both ``<dir>/templates/...`` and
       legacy ``<dir>/data/templates/...`` layouts).
    2. Bundled ``rxnforge/data/`` packaged directly inside RxnForge.
    3. User assets directory ``~/.local/share/rxnforge/assets``.
    4. Installed ``rxnflow`` package directory (if it ships ``data/templates``).
    5. Current working directory (if it contains ``data/templates``).
    """
    candidates: list[Path] = []
    if explicit_dir and str(explicit_dir).strip():
        exp = Path(str(explicit_dir).strip()).expanduser()
        candidates.extend([exp, exp / "data"])
    pkg_data = Path(__file__).resolve().parent / "data"
    candidates.append(pkg_data)
    candidates.append(Path.home() / ".local" / "share" / "rxnforge" / "assets")
    try:
        import rxnflow  # type: ignore[import-untyped]

        rf_root = Path(rxnflow.__file__).resolve().parents[2]
        candidates.extend([rf_root / "data", rf_root])
    except Exception:
        pass
    candidates.extend([Path.cwd() / "data", Path.cwd()])

    for cand in candidates:
        if (cand / "templates" / "explore" / "config.yaml").is_file():
            return cand.resolve()
    return pkg_data.resolve()


def detect_rxnflow_repo_dir() -> Path:
    """Backward-compatible alias returning the resolved RxnForge data directory."""
    return resolve_data_dir()


@dataclass
class Stage1Config:
    """Stage 1: Target preparation and Uni-Dock redocking validation."""

    input_mode: Literal["pdb_id", "local_file"] = "pdb_id"
    pdb_id: str = "1KE6"
    local_structure_path: str | None = None
    selected_chains: list[str] = field(default_factory=list)
    ref_ligand_resname: str | None = None
    ref_ligand_chain: str | None = None
    ref_ligand_resseq: int | None = None
    keep_waters: list[str] = field(default_factory=list)
    keep_metals_cofactors: list[str] = field(default_factory=list)
    ph: float = 7.4
    add_missing_residues: bool = False
    box_padding: float = 8.0
    box_min_size: float = 20.0
    box_max_size: float = 26.0
    box_center: list[float] | None = None
    box_size: list[float] | None = None
    redock_search_mode: Literal["fast", "balance", "detail"] = "detail"
    redock_num_modes: int = 9
    uniprot_id: str | None = None

    def validate(self) -> None:
        if self.input_mode not in ("pdb_id", "local_file"):
            raise ValueError("stage1.input_mode must be 'pdb_id' or 'local_file'")
        if not 0.0 <= self.ph <= 14.0:
            raise ValueError("stage1.ph must be between 0 and 14")
        if self.box_padding < 0:
            raise ValueError("stage1.box_padding must be non-negative")
        if self.box_min_size <= 0 or self.box_max_size < self.box_min_size:
            raise ValueError("stage1 box size bounds are invalid")
        if self.redock_search_mode not in ("fast", "balance", "detail"):
            raise ValueError("stage1.redock_search_mode must be fast, balance, or detail")
        if self.redock_num_modes < 1:
            raise ValueError("stage1.redock_num_modes must be >= 1")


@dataclass
class Stage2Config:
    """Stage 2: RxnFlow v2 synthesis environment preparation."""

    block_smi_path: str = ""
    template_set: Literal["explore", "explore-expanded", "cgflow"] = "explore"
    max_reactions: int = 2
    min_reactions: int = 1
    min_synthons: int = 2
    max_synthons: int = 3
    synthon_max_atoms: int = 30
    min_library_size: int = 10
    druglikeness_threshold: float | None = None
    env_dir: str = ""

    def validate(self) -> None:
        if self.template_set not in ("explore", "explore-expanded", "cgflow"):
            raise ValueError(
                "stage2.template_set must be explore, explore-expanded, or cgflow"
            )
        if not 1 <= self.min_reactions <= self.max_reactions <= 5:
            raise ValueError("stage2 requires 1 <= min_reactions <= max_reactions <= 5")
        if not 1 <= self.min_synthons <= self.max_synthons:
            raise ValueError("stage2 requires 1 <= min_synthons <= max_synthons")
        if self.min_synthons > self.max_reactions + 1:
            raise ValueError("stage2.min_synthons cannot exceed max_reactions + 1")
        if self.synthon_max_atoms < 5:
            raise ValueError("stage2.synthon_max_atoms must be >= 5")
        if self.min_library_size < 1:
            raise ValueError("stage2.min_library_size must be >= 1")


@dataclass
class Stage3Config:
    """Stage 3: GFlowNet training with GPU Uni-Dock oracle and sampling."""

    num_steps: int = 1000
    batch_size: int = 32
    num_replay: int = 32
    checkpoint_every: int = 100
    resume_from_checkpoint: bool = True
    sample_only_from_checkpoint: bool = False
    log_every: int = 10
    search_mode: Literal["fast", "balance"] = "fast"
    beta: str = "32"
    moo_scalarization: Literal["mul", "sum"] = "mul"
    docking_weight: float = 0.7
    qed_weight: float = 0.3
    use_dirichlet_preference: bool = False
    vina_min_kcal: float = -6.0
    vina_max_kcal: float = -12.0
    # Native RxnFlow generation.max_atoms (single source of truth for heavy-atom ceiling)
    max_heavy_atoms: int = 38
    heavy_atom_penalty_ratio: float = 0.2  # 0.0 = strict hard cutoff; 0.2 = smooth decay
    # Native RxnFlow property_penalty upper bounds (empty/None disables)
    native_max_mw: float | None = 550.0
    native_max_tpsa: float | None = 140.0
    # Optional soft cLogP window applied ONLY inside UniDockQEDReward (never duplicated)
    enable_clogp_window: bool = False
    clogp_min: float = -0.5
    clogp_max: float = 5.0
    # Post-training sampling
    num_samples: int = 5000
    sample_batch_size: int = 64
    softmax_temperature: float = 1.0
    # Retrosynthesis worker count for RxnFlowTrainer (kept low to avoid stacking pools)
    trainer_num_workers: int = 1
    mode_docking_threshold_kcal: float = -8.0

    def validate(self) -> None:
        if self.num_steps < 1:
            raise ValueError("stage3.num_steps must be >= 1")
        if self.batch_size < 1:
            raise ValueError("stage3.batch_size must be >= 1")
        if self.num_replay < 0:
            raise ValueError("stage3.num_replay must be >= 0")
        if self.checkpoint_every < 1 or self.log_every < 1:
            raise ValueError("stage3.checkpoint_every and log_every must be >= 1")
        if self.search_mode not in ("fast", "balance"):
            raise ValueError("stage3.search_mode must be fast or balance")
        if self.moo_scalarization not in ("mul", "sum"):
            raise ValueError("stage3.moo_scalarization must be mul or sum")
        if self.docking_weight < 0 or self.qed_weight < 0:
            raise ValueError("stage3 objective weights must be non-negative")
        if self.docking_weight + self.qed_weight <= 0:
            raise ValueError("stage3 objective weights must sum to > 0")
        if self.vina_max_kcal >= self.vina_min_kcal:
            raise ValueError(
                "stage3.vina_max_kcal (e.g. -12) must be more negative than "
                "vina_min_kcal (e.g. -6)"
            )
        if self.max_heavy_atoms < 10:
            raise ValueError("stage3.max_heavy_atoms must be >= 10")
        if self.heavy_atom_penalty_ratio < 0:
            raise ValueError("stage3.heavy_atom_penalty_ratio must be >= 0")
        if self.num_samples < 1:
            raise ValueError("stage3.num_samples must be >= 1")
        if self.trainer_num_workers < 0:
            raise ValueError("stage3.trainer_num_workers must be >= 0")


@dataclass
class Stage4Config:
    """Stage 4: Parallel filtering, diversity, novelty, ADMET & route audit."""

    use_pains: bool = True
    use_brenk: bool = True
    use_nih: bool = False
    min_qed: float = 0.5
    max_lipinski_violations: int = 1
    apply_veber: bool = True
    mw_min: float = 150.0
    mw_max: float = 500.0
    logp_min: float = -1.0
    logp_max: float = 5.0
    tpsa_min: float = 20.0
    tpsa_max: float = 140.0
    min_ligand_efficiency: float = 0.25
    cluster_tanimoto_cutoff: float = 0.50
    novelty_source: Literal["chembl_auto", "local_file", "skip"] = "chembl_auto"
    novelty_source_mode: Literal["auto", "uniprot", "chembl", "local_file", "skip"] = (
        "auto"
    )
    novelty_uniprot_id: str | None = None
    novelty_chembl_ids: str | None = None
    novelty_include_complexes: bool = False
    chembl_target_id: str | None = None
    chembl_min_pchembl: float = 6.0
    known_actives_path: str | None = None
    max_known_tanimoto: float = 0.45
    novelty_mode: Literal["filter", "flag"] = "filter"
    admet_external_csv: str | None = None
    admet_herg_max: float = 0.7
    admet_ames_max: float = 0.7
    admet_dili_max: float = 0.7
    top_n_candidates: int = 30
    run_aizynthfinder: bool = False
    aizynth_config_path: str | None = None
    aizynth_timeout_sec: int = 900

    def sync_novelty_fields(self) -> None:
        """Keep legacy ``novelty_source`` synchronized with ``novelty_source_mode``."""
        if self.novelty_source_mode == "local_file":
            self.novelty_source = "local_file"
        elif self.novelty_source_mode == "skip":
            self.novelty_source = "skip"
        else:
            self.novelty_source = "chembl_auto"

    def validate(self) -> None:
        if not 0.0 <= self.min_qed <= 1.0:
            raise ValueError("stage4.min_qed must be in [0, 1]")
        if self.max_lipinski_violations < 0:
            raise ValueError("stage4.max_lipinski_violations must be >= 0")
        if self.mw_min >= self.mw_max:
            raise ValueError("stage4.mw_min must be < mw_max")
        if self.logp_min >= self.logp_max:
            raise ValueError("stage4.logp_min must be < logp_max")
        if self.tpsa_min >= self.tpsa_max:
            raise ValueError("stage4.tpsa_min must be < tpsa_max")
        if not 0.0 < self.cluster_tanimoto_cutoff <= 1.0:
            raise ValueError("stage4.cluster_tanimoto_cutoff must be in (0, 1]")
        if not 0.0 < self.max_known_tanimoto <= 1.0:
            raise ValueError("stage4.max_known_tanimoto must be in (0, 1]")
        if self.novelty_source_mode not in (
            "auto",
            "uniprot",
            "chembl",
            "local_file",
            "skip",
        ):
            raise ValueError(
                "stage4.novelty_source_mode must be auto, uniprot, chembl, "
                "local_file, or skip"
            )
        if self.novelty_source not in ("chembl_auto", "local_file", "skip"):
            raise ValueError(
                "stage4.novelty_source must be chembl_auto, local_file, or skip"
            )
        self.sync_novelty_fields()
        if self.novelty_mode not in ("filter", "flag"):
            raise ValueError("stage4.novelty_mode must be filter or flag")
        if self.top_n_candidates < 1:
            raise ValueError("stage4.top_n_candidates must be >= 1")
        if self.aizynth_timeout_sec < 1:
            raise ValueError("stage4.aizynth_timeout_sec must be >= 1")


DockingEngineId = Literal[
    "unidock_vina",
    "unidock_vinardo",
    "unidock_ad4",
    "plants_chemplp",
    "openeye_fred",
]
_VALID_ENGINE_IDS = frozenset(
    {
        "unidock_vina",
        "unidock_vinardo",
        "unidock_ad4",
        "plants_chemplp",
        "openeye_fred",
    }
)
_ENGINE_DEFAULT_REWARD_WINDOW: dict[str, tuple[float, float]] = {
    "unidock_vina": (-6.0, -12.0),
    "unidock_vinardo": (-6.0, -12.0),
    "unidock_ad4": (-6.0, -14.0),
    "plants_chemplp": (-60.0, -120.0),
    "openeye_fred": (-6.0, -15.0),
}
_ENGINE_SCORE_UNITS: dict[str, str] = {
    "unidock_vina": "kcal/mol",
    "unidock_vinardo": "kcal/mol",
    "unidock_ad4": "kcal/mol",
    "plants_chemplp": "CHEMPLP score (arbitrary units)",
    "openeye_fred": "kcal/mol",
}


@dataclass
class DockingConfig:
    """Multi-engine docking backend selection and engine-specific settings."""

    primary_engine: DockingEngineId = "unidock_vina"
    plants_scoring: Literal["chemplp", "plp"] = "chemplp"
    plants_stage3_speed: Literal["speed4", "speed2", "speed1"] = "speed4"
    plants_stage5_speed: Literal["speed1", "speed2"] = "speed1"
    plants_binary_path: str | None = None
    spores_binary_path: str | None = None
    fred_stage3_resolution: Literal["Standard", "High"] = "Standard"
    fred_stage5_resolution: Literal["High", "Standard"] = "High"
    fred_stage3_max_confs: int = 50
    fred_stage5_max_confs: int = 200
    openeye_oedu_path: str | None = None

    def default_reward_window(self) -> tuple[float, float]:
        return _ENGINE_DEFAULT_REWARD_WINDOW.get(self.primary_engine, (-6.0, -12.0))

    def validate(self) -> None:
        if self.primary_engine not in _VALID_ENGINE_IDS:
            raise ValueError(
                f"docking.primary_engine must be one of {sorted(_VALID_ENGINE_IDS)}"
            )
        if self.plants_scoring not in ("chemplp", "plp"):
            raise ValueError("docking.plants_scoring must be 'chemplp' or 'plp'")
        if self.plants_stage3_speed not in ("speed4", "speed2", "speed1"):
            raise ValueError(
                "docking.plants_stage3_speed must be speed4, speed2, or speed1"
            )
        if self.plants_stage5_speed not in ("speed1", "speed2"):
            raise ValueError("docking.plants_stage5_speed must be speed1 or speed2")
        if self.fred_stage3_resolution not in ("Standard", "High"):
            raise ValueError("docking.fred_stage3_resolution must be Standard or High")
        if self.fred_stage5_resolution not in ("High", "Standard"):
            raise ValueError("docking.fred_stage5_resolution must be High or Standard")
        if self.fred_stage3_max_confs < 1 or self.fred_stage5_max_confs < 1:
            raise ValueError("docking FRED max_confs must be >= 1")


@dataclass
class Stage5Config:
    """Stage 5: High-precision re-docking, orthogonal rescoring & geometry QC."""

    redock_search_mode: Literal["balance", "detail"] = "detail"
    redock_num_modes: int = 9
    consensus_engines: list[str] = field(default_factory=list)
    run_vinardo: bool = True
    run_gnina: bool = False
    gnina_mode: Literal["score_only", "minimize"] = "score_only"
    run_posebusters: bool = True
    filter_posebusters_fail: bool = False
    num_top_leads: int = 3
    interaction_backend: Literal["auto", "plip", "prolif", "rdkit"] = "auto"

    def validate(self) -> None:
        if self.redock_search_mode not in ("balance", "detail"):
            raise ValueError("stage5.redock_search_mode must be balance or detail")
        if self.redock_num_modes < 1:
            raise ValueError("stage5.redock_num_modes must be >= 1")
        for eid in self.consensus_engines:
            if eid not in _VALID_ENGINE_IDS:
                raise ValueError(
                    f"stage5.consensus_engines contains unknown engine '{eid}'"
                )
        if self.gnina_mode not in ("score_only", "minimize"):
            raise ValueError("stage5.gnina_mode must be score_only or minimize")
        if self.num_top_leads < 1:
            raise ValueError("stage5.num_top_leads must be >= 1")
        if self.interaction_backend not in ("auto", "plip", "prolif", "rdkit"):
            raise ValueError(
                "stage5.interaction_backend must be auto, plip, prolif, or rdkit"
            )


@dataclass
class StudioConfig:
    """Master configuration persisted to ``<project_dir>/run_config.yaml``."""

    schema_version: str = SCHEMA_VERSION
    project_dir: str = "runs/default_project"
    rxnflow_data_dir: str = ""
    rxnflow_repo_dir: str = ""  # Legacy alias preserved for backward-compat YAMLs
    num_workers: int = 4
    max_gpu_memory_mb: int = 2000
    standalone_gpu_memory_mb: int = 3500
    device: str = "cuda"
    seed: int = 42
    protonate_ligands: bool = True
    ligand_ph: float = 7.4
    docking: DockingConfig = field(default_factory=DockingConfig)
    stage1: Stage1Config = field(default_factory=Stage1Config)
    stage2: Stage2Config = field(default_factory=Stage2Config)
    stage3: Stage3Config = field(default_factory=Stage3Config)
    stage4: Stage4Config = field(default_factory=Stage4Config)
    stage5: Stage5Config = field(default_factory=Stage5Config)

    def reward_window_matches_engine(self) -> bool:
        """Is the Stage 3 reward window on the right scale for the primary engine?

        ``stage3.vina_min_kcal`` / ``vina_max_kcal`` are consumed verbatim by
        ``DockingEngineAdapter.normalize_score`` for *every* engine, but the
        engines do not share a scale: Vina/Vinardo/AD4/FRED report kcal/mol
        (roughly -4 to -15) while PLANTS CHEMPLP reports arbitrary units an order
        of magnitude larger (roughly -40 to -140). Leaving a kcal window in place
        for CHEMPLP maps essentially every molecule to a normalized reward of 1.0,
        which silently removes the docking gradient from the GFlowNet objective
        and leaves QED as the only effective reward.

        The window is accepted when its magnitude is within a 4x factor of the
        engine's own default window, which permits ordinary tuning while
        rejecting a cross-engine scale mismatch.
        """
        _, hi_default = self.docking.default_reward_window()
        hi_cfg = float(self.stage3.vina_max_kcal)
        if hi_default == 0.0 or hi_cfg == 0.0:
            return True
        ratio = abs(hi_cfg) / abs(hi_default)
        return 0.25 <= ratio <= 4.0

    def sync_reward_window_to_engine(self, *, force: bool = False) -> bool:
        """Reset the Stage 3 reward window to the primary engine's default window.

        Returns ``True`` when the window was changed. With ``force=False`` the
        window is only replaced when it is on the wrong scale for the engine, so
        a deliberate engine-appropriate custom window is preserved.
        """
        if not force and self.reward_window_matches_engine():
            return False
        lo, hi = self.docking.default_reward_window()
        if (self.stage3.vina_min_kcal, self.stage3.vina_max_kcal) == (lo, hi):
            return False
        self.stage3.vina_min_kcal = lo
        self.stage3.vina_max_kcal = hi
        return True

    def resolved_stage5_engines(self) -> list[str]:
        """Return deduplicated Stage 5 engine list with primary engine first."""
        primary = self.docking.primary_engine
        out: list[str] = [primary]
        if self.stage5.consensus_engines:
            for eid in self.stage5.consensus_engines:
                if eid in _VALID_ENGINE_IDS and eid not in out:
                    out.append(eid)
        elif self.stage5.run_vinardo and "unidock_vinardo" not in out:
            out.append("unidock_vinardo")
        return out

    def __post_init__(self) -> None:
        explicit = self.rxnflow_data_dir or self.rxnflow_repo_dir
        resolved_data = resolve_data_dir(explicit)
        if not self.rxnflow_data_dir:
            self.rxnflow_data_dir = str(resolved_data)
        if not self.rxnflow_repo_dir or not Path(self.rxnflow_repo_dir).exists():
            self.rxnflow_repo_dir = str(resolved_data)
        if not self.stage2.block_smi_path:
            default_smi = resolved_data / "building_blocks" / "example_5k.smi"
            self.stage2.block_smi_path = str(default_smi)
        elif (
            Path(self.stage2.block_smi_path).name == "example_5k.smi"
            and not Path(self.stage2.block_smi_path).is_file()
        ):
            # Auto-heal portable configs moved across machines / legacy RxnFlow paths
            bundled_smi = resolved_data / "building_blocks" / "example_5k.smi"
            if bundled_smi.is_file():
                self.stage2.block_smi_path = str(bundled_smi)

    @classmethod
    def with_hardware_defaults(
        cls,
        project_dir: str | Path = "runs/default_project",
        hw: HardwareInfo | None = None,
    ) -> StudioConfig:
        hw = hw or detect_hardware()
        data_dir = str(resolve_data_dir())
        cfg = cls(
            project_dir=str(project_dir),
            rxnflow_data_dir=data_dir,
            rxnflow_repo_dir=data_dir,
            num_workers=hw.recommended_workers,
            max_gpu_memory_mb=hw.recommended_stage3_gpu_mb,
            standalone_gpu_memory_mb=hw.recommended_standalone_gpu_mb,
            device="cuda" if hw.cuda_available else "cpu",
        )
        cfg.stage3.trainer_num_workers = 1 if hw.ram_total_gb <= 16.0 else 2
        cfg.stage5.run_gnina = bool(shutil.which("gnina"))
        return cfg

    @classmethod
    def smoke_test_preset(
        cls,
        project_dir: str | Path = "runs/smoke_test",
        pdb_id: str = "1KE6",
        hw: HardwareInfo | None = None,
    ) -> StudioConfig:
        """Fast end-to-end verification preset (PDB 1KE6 + example_5k.smi + 20 steps)."""
        cfg = cls.with_hardware_defaults(project_dir=project_dir, hw=hw)
        cfg.stage1.pdb_id = pdb_id.upper()
        cfg.stage1.redock_search_mode = "balance"
        cfg.stage1.redock_num_modes = 5

        cfg.stage2.template_set = "explore"
        cfg.stage2.max_reactions = 2
        cfg.stage2.max_synthons = 3

        cfg.stage3.num_steps = 20
        cfg.stage3.batch_size = 16
        cfg.stage3.num_replay = 16
        cfg.stage3.checkpoint_every = 20
        cfg.stage3.log_every = 5
        cfg.stage3.search_mode = "fast"
        cfg.stage3.num_samples = 80
        cfg.stage3.sample_batch_size = 32
        cfg.stage3.trainer_num_workers = 1

        cfg.stage4.min_qed = 0.35
        cfg.stage4.min_ligand_efficiency = 0.15
        cfg.stage4.max_lipinski_violations = 1
        cfg.stage4.novelty_mode = "flag"
        cfg.stage4.top_n_candidates = 10
        aizynth_cfg = Path.home() / "aizynth_data" / "config.yml"
        has_aizynth = bool(
            shutil.which("aizynthcli")
            or (Path.home() / "micromamba/envs/aizynth/bin/aizynthcli").is_file()
        )
        cfg.stage4.run_aizynthfinder = bool(has_aizynth and aizynth_cfg.is_file())

        cfg.stage5.redock_search_mode = "balance"
        cfg.stage5.redock_num_modes = 9
        cfg.stage5.num_top_leads = 3
        return cfg

    def validate(self) -> None:
        if self.num_workers < 1:
            raise ValueError("num_workers must be >= 1")
        if self.max_gpu_memory_mb < 0 or self.standalone_gpu_memory_mb < 0:
            raise ValueError("GPU memory limits must be >= 0")
        if not 0.0 <= self.ligand_ph <= 14.0:
            raise ValueError("ligand_ph must be in [0, 14]")
        self.docking.validate()
        self.stage1.validate()
        self.stage2.validate()
        self.stage3.validate()
        self.stage4.validate()
        self.stage5.validate()
        # Cross-field: the Stage 3 reward window must be on the primary engine's
        # own score scale, or the docking objective silently saturates.
        if not self.reward_window_matches_engine():
            lo, hi = self.docking.default_reward_window()
            raise ValueError(
                f"stage3 reward window [{self.stage3.vina_min_kcal}, "
                f"{self.stage3.vina_max_kcal}] is on the wrong scale for "
                f"docking.primary_engine='{self.docking.primary_engine}', whose "
                f"scores are reported in "
                f"'{_ENGINE_SCORE_UNITS.get(self.docking.primary_engine, 'score')}'. "
                f"Every molecule would normalize to a near-constant reward, "
                f"removing the docking gradient from the GFlowNet objective. "
                f"Use the engine's default window "
                f"vina_min_kcal={lo}, vina_max_kcal={hi} "
                f"(or call StudioConfig.sync_reward_window_to_engine())."
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_yaml(self, path: str | Path | None = None) -> Path:
        self.validate()
        dest = (
            Path(path) if path is not None else Path(self.project_dir) / "run_config.yaml"
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(
            yaml.safe_dump(self.to_dict(), sort_keys=False, default_flow_style=False),
            encoding="utf-8",
        )
        return dest

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> StudioConfig:
        data = dict(raw)
        dock = DockingConfig(**data.pop("docking", {}))
        s1 = Stage1Config(**data.pop("stage1", {}))
        s2 = Stage2Config(**data.pop("stage2", {}))
        s3 = Stage3Config(**data.pop("stage3", {}))
        s4_raw = dict(data.pop("stage4", {}))
        # Backward-compat migration for older run_config.yaml without novelty_source_mode
        if "novelty_source_mode" not in s4_raw and "novelty_source" in s4_raw:
            legacy_src = s4_raw.get("novelty_source")
            s4_raw["novelty_source_mode"] = (
                "local_file"
                if legacy_src == "local_file"
                else "skip"
                if legacy_src == "skip"
                else "auto"
            )
        s4 = Stage4Config(**s4_raw)
        s5 = Stage5Config(**data.pop("stage5", {}))
        cfg = cls(
            **data,
            docking=dock,
            stage1=s1,
            stage2=s2,
            stage3=s3,
            stage4=s4,
            stage5=s5,
        )
        cfg.validate()
        return cfg

    @classmethod
    def load_yaml(cls, path: str | Path) -> StudioConfig:
        src = Path(path)
        raw = yaml.safe_load(src.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid YAML configuration in {src}")
        return cls.from_dict(raw)


RxnForgeConfig = StudioConfig


StageStatus = Literal["pending", "in_progress", "completed", "failed", "interrupted"]


@dataclass
class StageRecord:
    """Persisted execution status and output paths for one pipeline stage."""

    status: StageStatus = "pending"
    started_at: str | None = None
    completed_at: str | None = None
    artifacts: dict[str, Any] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass
class PipelineState:
    """Resumable pipeline execution state stored in ``pipeline_state.json``."""

    project_dir: str
    updated_at: str = ""
    stages: dict[str, StageRecord] = field(
        default_factory=lambda: {str(i): StageRecord() for i in range(1, 6)}
    )

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    def state_path(self) -> Path:
        return Path(self.project_dir) / "pipeline_state.json"

    def get_stage(self, stage_num: int) -> StageRecord:
        key = str(stage_num)
        if key not in self.stages:
            self.stages[key] = StageRecord()
        return self.stages[key]

    def mark_started(self, stage_num: int) -> None:
        rec = self.get_stage(stage_num)
        rec.status = "in_progress"
        rec.started_at = self._now_iso()
        rec.error = None
        self.save()

    def mark_completed(
        self,
        stage_num: int,
        artifacts: dict[str, Any],
        summary: dict[str, Any] | None = None,
    ) -> None:
        rec = self.get_stage(stage_num)
        rec.status = "completed"
        rec.completed_at = self._now_iso()
        rec.artifacts = artifacts
        rec.summary = summary or {}
        rec.error = None
        self.save()

    def mark_failed(
        self, stage_num: int, error: str, *, interrupted: bool = False
    ) -> None:
        rec = self.get_stage(stage_num)
        rec.status = "interrupted" if interrupted else "failed"
        rec.error = error
        self.save()

    def next_stage_to_run(self) -> int | None:
        """Return first incomplete stage (1..5), or None when all stages finished."""
        for i in range(1, 6):
            if self.get_stage(i).status != "completed":
                return i
        return None

    def save(self) -> Path:
        self.updated_at = self._now_iso()
        dest = self.state_path()
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "project_dir": self.project_dir,
            "updated_at": self.updated_at,
            "stages": {k: asdict(v) for k, v in self.stages.items()},
        }
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(dest)
        return dest

    @classmethod
    def load(cls, project_dir: str | Path) -> PipelineState:
        pdir = Path(project_dir)
        path = pdir / "pipeline_state.json"
        if not path.is_file():
            return cls(project_dir=str(pdir))
        raw = json.loads(path.read_text(encoding="utf-8"))
        stages_raw = raw.get("stages", {})
        stages = {
            str(i): StageRecord(**stages_raw[str(i)])
            if str(i) in stages_raw
            else StageRecord()
            for i in range(1, 6)
        }
        return cls(
            project_dir=str(pdir),
            updated_at=raw.get("updated_at", ""),
            stages=stages,
        )


def configure_pipeline_logging(project_dir: str | Path) -> Path:
    """Route structured logs to ``<project_dir>/pipeline.log`` cleanly."""
    log_path = Path(project_dir) / "pipeline.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger("rxnforge")
    root.setLevel(logging.DEBUG)
    root.propagate = False
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()

    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    root.addHandler(file_handler)

    # Also route rxnflow.* logs to pipeline.log and silence noisy third-party stderr
    rxn_logger = logging.getLogger("rxnflow")
    rxn_logger.setLevel(logging.INFO)
    rxn_logger.propagate = False
    for handler in list(rxn_logger.handlers):
        rxn_logger.removeHandler(handler)
        handler.close()
    rxn_logger.addHandler(file_handler)

    for noisy in ("urllib3", "MDAnalysis", "prolif", "matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    return log_path
