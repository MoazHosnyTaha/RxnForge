"""Pluggable docking engine adapter base classes, dataclasses, and registry."""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rdkit import Chem
from rdkit.Chem import AllChem

from rxnforge.utils.docking import _heavy_atom_centroid, compute_symmetry_rmsd

logger = logging.getLogger(__name__)

ENGINE_ORDER: tuple[str, ...] = (
    "unidock_vina",
    "unidock_vinardo",
    "unidock_ad4",
    "plants_chemplp",
    "openeye_fred",
)

LEGACY_ENGINE_ALIASES: dict[str, str] = {
    "vina": "unidock_vina",
    "unidock": "unidock_vina",
    "unidock_vina": "unidock_vina",
    "vinardo": "unidock_vinardo",
    "unidock_vinardo": "unidock_vinardo",
    "ad4": "unidock_ad4",
    "autodock4": "unidock_ad4",
    "unidock_ad4": "unidock_ad4",
    "plants": "plants_chemplp",
    "chemplp": "plants_chemplp",
    "plants_chemplp": "plants_chemplp",
    "fred": "openeye_fred",
    "openeye": "openeye_fred",
    "openeye_fred": "openeye_fred",
}

LEGACY_SHORT_KEY: dict[str, str] = {
    "unidock_vina": "vina",
    "unidock_vinardo": "vinardo",
}


def normalize_engine_id(engine: str | None, *, default: str = "unidock_vina") -> str:
    """Resolve canonical 5-engine ID from canonical or legacy short alias."""
    raw = str(engine or "").strip().lower()
    if not raw:
        return default
    if raw in LEGACY_ENGINE_ALIASES:
        return LEGACY_ENGINE_ALIASES[raw]
    raise ValueError(
        f"Unknown docking engine '{engine}'. Supported engines: {', '.join(ENGINE_ORDER)}"
    )


@dataclass
class EngineAvailability:
    """Live availability and capability status for one docking backend."""

    engine_id: str
    display_name: str
    short_label: str
    scoring_name: str
    score_unit: str
    uses_gpu: bool
    installed: bool
    license_ok: bool = True
    version: str = ""
    binary_paths: dict[str, str] = field(default_factory=dict)
    detail: str = ""
    missing_hint: str = ""
    default_reward_min: float = -6.0
    default_reward_max: float = -12.0
    unphysical_score_limit: float = -25.0

    @property
    def ready(self) -> bool:
        return bool(self.installed and self.license_ok)

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine_id": self.engine_id,
            "display_name": self.display_name,
            "short_label": self.short_label,
            "scoring_name": self.scoring_name,
            "score_unit": self.score_unit,
            "uses_gpu": self.uses_gpu,
            "installed": self.installed,
            "license_ok": self.license_ok,
            "ready": self.ready,
            "version": self.version,
            "binary_paths": dict(self.binary_paths),
            "detail": self.detail,
            "missing_hint": self.missing_hint,
            "default_reward_min": self.default_reward_min,
            "default_reward_max": self.default_reward_max,
            "unphysical_score_limit": self.unphysical_score_limit,
        }


@dataclass
class LigandInput:
    """Single ligand queued for batch docking."""

    mol_id: str
    smiles: str
    protonated_smiles: str | None = None
    sdf_path: Path | None = None
    pdbqt_path: Path | None = None


@dataclass
class PoseMode:
    """Canonical metadata for one docked pose mode (1-indexed)."""

    mode: int
    score: float
    rmsd_lb: float = 0.0
    rmsd_ub: float = 0.0
    rmsd_to_mode1: float = 0.0
    centroid: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])

    def to_catalog_dict(self) -> dict[str, Any]:
        return {
            "mode": int(self.mode),
            "mode_index": int(self.mode),
            "score": round(float(self.score), 3),
            # Retain legacy affinity_kcal key so existing GUI/report code works seamlessly
            "affinity_kcal": round(float(self.score), 3),
            "rmsd_lb": round(float(self.rmsd_lb), 3),
            "rmsd_ub": round(float(self.rmsd_ub), 3),
            "rmsd_to_mode1": round(float(self.rmsd_to_mode1), 3),
            "centroid": list(self.centroid),
        }


@dataclass
class DockingResult:
    """Normalized docking outcome for one ligand from any docking backend."""

    mol_id: str
    engine_id: str
    best_score: float | None = None
    modes: list[PoseMode] = field(default_factory=list)
    multi_pose_sdf_path: Path | None = None
    top_pose_sdf_path: Path | None = None
    raw_output_path: Path | None = None
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.best_score is not None and math.isfinite(self.best_score)


def restore_bond_orders_safe(mol: Chem.Mol, template_smiles: str | None) -> Chem.Mol:
    """Restore exact bond orders on a 3D pose from SMILES without breaking coords."""
    if not template_smiles:
        return mol
    tmpl = Chem.MolFromSmiles(template_smiles)
    if tmpl is None:
        return mol
    try:
        no_h = Chem.RemoveHs(Chem.Mol(mol), sanitize=False)
        fixed = AllChem.AssignBondOrdersFromTemplate(tmpl, no_h)
        Chem.SanitizeMol(fixed)
        return Chem.AddHs(fixed, addCoords=True)
    except Exception:
        return mol


def write_canonical_modes_sdf(
    mols: Sequence[Chem.Mol],
    scores: Sequence[float | None],
    *,
    out_multi_sdf: Path,
    out_top_sdf: Path | None = None,
    engine_id: str,
    scoring_name: str,
    score_unit: str,
    mol_id: str,
    template_smiles: str | None = None,
    rmsd_lbs: Sequence[float] | None = None,
    rmsd_ubs: Sequence[float] | None = None,
) -> list[PoseMode]:
    """Write normalized multi-mode + optional top-1 SDFs with standardized SD tags."""
    if not mols:
        return []

    out_multi_sdf.parent.mkdir(parents=True, exist_ok=True)
    if out_top_sdf is not None:
        out_top_sdf.parent.mkdir(parents=True, exist_ok=True)

    prepared_mols: list[Chem.Mol] = []
    for m in mols:
        m_copy = Chem.Mol(m)
        if template_smiles:
            m_copy = restore_bond_orders_safe(m_copy, template_smiles)
        prepared_mols.append(m_copy)

    mode1_mol = prepared_mols[0]
    writer_all = Chem.SDWriter(str(out_multi_sdf))
    writer_top = Chem.SDWriter(str(out_top_sdf)) if out_top_sdf is not None else None
    modes: list[PoseMode] = []

    for idx, mol in enumerate(prepared_mols):
        mode_num = idx + 1
        sc = scores[idx] if idx < len(scores) else None
        sc_val = float(sc) if (sc is not None and math.isfinite(float(sc))) else 0.0
        lb = float(rmsd_lbs[idx]) if (rmsd_lbs and idx < len(rmsd_lbs)) else 0.0
        ub = float(rmsd_ubs[idx]) if (rmsd_ubs and idx < len(rmsd_ubs)) else 0.0

        if idx == 0:
            rmsd_m1 = 0.0
        else:
            try:
                rmsd_m1 = round(compute_symmetry_rmsd(mode1_mol, mol), 3)
            except Exception:
                rmsd_m1 = round(lb, 3)

        mol.SetProp("_Name", f"{mol_id}_{engine_id}_mode{mode_num}")
        mol.SetProp("MODE", str(mode_num))
        mol.SetProp("ENGINE", engine_id)
        mol.SetProp("SCORING_ENGINE", scoring_name)
        mol.SetProp("SCORE", f"{sc_val:.3f}")
        mol.SetProp("SCORE_UNIT", score_unit)
        if score_unit == "kcal/mol":
            mol.SetProp("AFFINITY_KCAL", f"{sc_val:.3f}")
        mol.SetProp("RMSD_LB", f"{lb:.3f}")
        mol.SetProp("RMSD_UB", f"{ub:.3f}")
        mol.SetProp("RMSD_TO_MODE1", f"{rmsd_m1:.3f}")
        writer_all.write(mol)

        if idx == 0 and writer_top is not None:
            top_copy = Chem.Mol(mol)
            top_copy.SetProp("_Name", mol_id)
            writer_top.write(top_copy)

        modes.append(
            PoseMode(
                mode=mode_num,
                score=round(sc_val, 3),
                rmsd_lb=round(lb, 3),
                rmsd_ub=round(ub, 3),
                rmsd_to_mode1=rmsd_m1,
                centroid=_heavy_atom_centroid(mol),
            )
        )

    writer_all.close()
    if writer_top is not None:
        writer_top.close()
    return modes


class DockingEngineAdapter(ABC):
    """Abstract base class implemented by every RxnForge docking backend."""

    engine_id: str = ""
    display_name: str = ""
    short_label: str = ""
    scoring_name: str = ""
    score_unit: str = "kcal/mol"
    default_reward_min: float = -6.0
    default_reward_max: float = -12.0
    unphysical_score_limit: float = -25.0
    uses_gpu: bool = False
    citation_keys: tuple[str, ...] = ()

    @property
    def is_kcal_energy(self) -> bool:
        return self.score_unit == "kcal/mol"

    def is_plausible_score(self, score: float | None) -> bool:
        """Return True iff score is finite, attractive (< 0), and above artifact floor."""
        return (
            score is not None
            and math.isfinite(score)
            and self.unphysical_score_limit <= score < 0.0
        )

    def normalize_score(
        self,
        score: float | None,
        *,
        score_min: float | None = None,
        score_max: float | None = None,
        floor: float = 1e-4,
    ) -> float:
        """Map raw docking score linearly from [score_min, score_max] -> [floor, 1.0]."""
        if not self.is_plausible_score(score):
            return float(floor)
        assert score is not None
        lo = self.default_reward_min if score_min is None else float(score_min)
        hi = self.default_reward_max if score_max is None else float(score_max)
        denom = lo - hi
        if denom <= 0:
            return float(floor)
        raw = (lo - score) / denom
        return float(min(1.0, max(floor, raw)))

    def format_score_label(self, include_unit: bool = True) -> str:
        if include_unit and self.score_unit and self.score_unit != "score":
            return f"{self.scoring_name} ({self.score_unit})"
        return f"{self.scoring_name} Score"

    @abstractmethod
    def detect_availability(self, cfg: Any | None = None) -> EngineAvailability:
        """Check binary/license presence without modifying files or touching VRAM."""

    @abstractmethod
    def prepare_receptor(
        self,
        receptor_clean_pdb: Path,
        ref_ligand_sdf: Path | None,
        box_center: Sequence[float],
        box_size: Sequence[float],
        out_dir: Path,
        cfg: Any | None = None,
        *,
        receptor_pdbqt: Path | None = None,
    ) -> dict[str, Any]:
        """Build and return engine-specific receptor artifacts (JSON-serializable)."""

    @abstractmethod
    def dock_batch(
        self,
        ligands: Sequence[LigandInput],
        receptor_artifacts: dict[str, Any],
        out_dir: Path,
        *,
        mode: str = "fast",
        num_modes: int = 1,
        workers: int = 4,
        cfg: Any | None = None,
        seed: int = 42,
        ph: float | None = 7.4,
        max_gpu_memory_mb: int = 2000,
        export_poses: bool = True,
        stage_context: str = "stage3",
    ) -> dict[str, DockingResult]:
        """Dock a batch of ligands and return normalized ``DockingResult`` per mol_id."""


class DockingEngineRegistry:
    """Central registry of all docking engine adapters."""

    def __init__(self) -> None:
        self._adapters: dict[str, DockingEngineAdapter] = {}

    def register(self, adapter: DockingEngineAdapter) -> None:
        self._adapters[adapter.engine_id] = adapter

    def get(self, engine_id: str | None) -> DockingEngineAdapter:
        canonical = normalize_engine_id(engine_id)
        if canonical not in self._adapters:
            raise KeyError(f"Docking engine '{canonical}' is not registered.")
        return self._adapters[canonical]

    def list_ids(self) -> list[str]:
        ordered = [eid for eid in ENGINE_ORDER if eid in self._adapters]
        extras = [eid for eid in self._adapters if eid not in ordered]
        return ordered + extras

    def list_adapters(self) -> list[DockingEngineAdapter]:
        return [self._adapters[eid] for eid in self.list_ids()]

    def list_availabilities(self, cfg: Any | None = None) -> list[EngineAvailability]:
        return [a.detect_availability(cfg) for a in self.list_adapters()]
