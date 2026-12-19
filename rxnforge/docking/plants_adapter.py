"""PLANTS (Protein-Ligand ANT System) docking adapter with CHEMPLP / PLP scoring."""

from __future__ import annotations

import csv
import logging
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rdkit import Chem

from rxnforge.docking.base import (
    DockingEngineAdapter,
    DockingResult,
    EngineAvailability,
    LigandInput,
    PoseMode,
    restore_bond_orders_safe,
    write_canonical_modes_sdf,
)
from rxnforge.utils.docking import prepare_ligand_3d_mol
from rxnforge.utils.parallel import parallel_map

logger = logging.getLogger(__name__)

_PLANTS_NAMES = ("PLANTS", "PLANTS1.2", "PLANTS1.2_64bit", "plants")
_SPORES_NAMES = ("SPORES", "SPORES_64bit", "spores")

_MODE_TO_PLANTS_SPEED: dict[str, str] = {
    "fast": "speed4",
    "balance": "speed2",
    "detail": "speed1",
    "speed4": "speed4",
    "speed2": "speed2",
    "speed1": "speed1",
}


def find_plants_binary(override: str | Path | None = None) -> Path | None:
    """Auto-discover PLANTS from override, $PLANTS_BIN, PATH, conda, or ~/bin."""
    for raw in (override, os.environ.get("PLANTS_BIN", "").strip() or None):
        if raw:
            p = Path(raw).expanduser()
            if p.is_file():
                return p.resolve()
    conda_pfx = os.environ.get("CONDA_PREFIX", "").strip()
    search_dirs = [
        Path(sys.executable).resolve().parent,
        *([Path(conda_pfx) / "bin"] if conda_pfx else []),
        Path.home() / "bin",
        Path.home() / ".local" / "bin",
        Path("/usr/local/bin"),
        Path("/usr/bin"),
    ]
    for name in _PLANTS_NAMES:
        if hit := shutil.which(name):
            return Path(hit).resolve()
    for sdir in search_dirs:
        if not sdir.is_dir():
            continue
        for name in _PLANTS_NAMES:
            cand = sdir / name
            if cand.is_file():
                return cand.resolve()
    return None


def find_spores_binary(override: str | Path | None = None) -> Path | None:
    """Auto-discover optional SPORES structure-typing executable."""
    if override:
        p = Path(override).expanduser()
        if p.is_file():
            return p.resolve()
    search_dirs = [
        Path.home() / "bin",
        Path.home() / ".local" / "bin",
        Path("/usr/local/bin"),
    ]
    for name in _SPORES_NAMES:
        if hit := shutil.which(name):
            return Path(hit).resolve()
    for sdir in search_dirs:
        if not sdir.is_dir():
            continue
        for name in _SPORES_NAMES:
            cand = sdir / name
            if cand.is_file():
                return cand.resolve()
    return None


def compute_plants_binding_radius(box_size: Sequence[float]) -> float:
    """Derive spherical PLANTS binding-site radius (Å) clamped to [8.0, 18.0] Å."""
    max_dim = max(float(x) for x in box_size) if box_size else 20.0
    return round(min(18.0, max(8.0, max_dim / 2.0)), 3)


def build_plants_config(
    *,
    protein_mol2: Path,
    ligand_mol2: Path,
    output_dir: Path,
    center: Sequence[float],
    radius: float,
    scoring_function: str = "chemplp",
    search_speed: str = "speed4",
    num_modes: int = 9,
    cluster_rmsd: float = 2.0,
) -> str:
    """Build a clean PLANTS ``plantsconfig`` text file."""
    scoring = scoring_function.strip().lower()
    if scoring not in ("chemplp", "plp", "plp95"):
        scoring = "chemplp"
    speed = _MODE_TO_PLANTS_SPEED.get(search_speed.strip().lower(), "speed4")
    lines = [
        f"scoring_function {scoring}",
        f"search_speed {speed}",
        f"protein_file {protein_mol2.resolve()}",
        f"ligand_file {ligand_mol2.resolve()}",
        f"output_dir {output_dir.resolve()}",
        (
            f"bindingsite_center {float(center[0]):.3f} "
            f"{float(center[1]):.3f} {float(center[2]):.3f}"
        ),
        f"bindingsite_radius {float(radius):.3f}",
        f"cluster_structures {max(1, int(num_modes))}",
        f"cluster_rmsd {float(cluster_rmsd):.2f}",
        "write_multi_mol2 1",
        "flip_amide_bonds 0",
        "flip_planar_n 1",
        "force_flipped_bonds_planarity 0",
        "flip_ring_corners 0",
    ]
    return "\n".join(lines) + "\n"


def parse_plants_bestranking(csv_path: Path) -> list[tuple[str, float]]:
    """Parse ``bestranking.csv`` (or ``ranking.csv``) into sorted ``[(entry, score)]``."""
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        return []
    rows: list[tuple[str, float]] = []
    with csv_path.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
        reader = csv.DictReader(fh)
        for rec in reader:
            entry = (
                rec.get("LIGAND_ENTRY")
                or rec.get("ligand_entry")
                or next(iter(rec.values()), "")
            )
            score_raw = rec.get("TOTAL_SCORE") or rec.get("total_score")
            if score_raw is None:
                continue
            try:
                sc = float(str(score_raw).strip())
            except ValueError:
                continue
            rows.append((str(entry or "").strip(), sc))
    rows.sort(key=lambda item: item[1])
    return rows


def mol2_multi_to_rdkit_mols(
    mol2_path: Path,
    *,
    template_smiles: str | None = None,
) -> list[Chem.Mol]:
    """Convert a PLANTS multi-record ``.mol2`` file into RDKit Mols with bond orders."""
    if not mol2_path.is_file() or mol2_path.stat().st_size == 0:
        return []

    mols: list[Chem.Mol] = []
    # 1. Preferred: Open Babel multi-MOL2 -> SDF handles PLANTS/Sybyl atom types cleanly
    if shutil.which("obabel"):
        tmp_sdf = mol2_path.with_suffix(".tmp_plants.sdf")
        try:
            proc = subprocess.run(
                ["obabel", "-imol2", str(mol2_path), "-osdf", "-O", str(tmp_sdf)],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if proc.returncode == 0 and tmp_sdf.is_file():
                suppl = Chem.SDMolSupplier(str(tmp_sdf), removeHs=False, sanitize=False)
                for m in suppl:
                    if m is None:
                        continue
                    try:
                        Chem.SanitizeMol(m)
                    except Exception:
                        pass
                    mols.append(restore_bond_orders_safe(m, template_smiles))
        finally:
            tmp_sdf.unlink(missing_ok=True)

    if mols:
        return mols

    # 2. Fallback: split by @<TRIPOS>MOLECULE and parse directly in RDKit
    raw = mol2_path.read_text(encoding="utf-8", errors="ignore")
    chunks = re.split(r"(?=@<TRIPOS>MOLECULE)", raw)
    for chunk in chunks:
        if "@<TRIPOS>MOLECULE" not in chunk:
            continue
        m = Chem.MolFromMol2Block(chunk, sanitize=False, removeHs=False)
        if m is None:
            continue
        try:
            Chem.SanitizeMol(m)
        except Exception:
            pass
        mols.append(restore_bond_orders_safe(m, template_smiles))
    return mols


def _convert_pdb_to_mol2(
    src_pdb: Path, dst_mol2: Path, spores_bin: Path | None = None
) -> str:
    """Convert receptor PDB -> MOL2 via SPORES (preferred) or Open Babel fallback."""
    dst_mol2.parent.mkdir(parents=True, exist_ok=True)
    if spores_bin is not None and spores_bin.is_file():
        proc = subprocess.run(
            [str(spores_bin), "--mode", "settypes", str(src_pdb), str(dst_mol2)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if (
            proc.returncode == 0
            and dst_mol2.is_file()
            and "@<TRIPOS>ATOM" in dst_mol2.read_text(encoding="utf-8", errors="ignore")
        ):
            return "spores"

    obabel = shutil.which("obabel")
    if not obabel:
        raise FileNotFoundError(
            "Neither SPORES nor Open Babel ('obabel') is available to build PLANTS .mol2."
        )
    proc = subprocess.run(
        [obabel, "-ipdb", str(src_pdb), "-omol2", "-O", str(dst_mol2)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if (
        proc.returncode != 0
        or not dst_mol2.is_file()
        or "@<TRIPOS>ATOM" not in dst_mol2.read_text(encoding="utf-8", errors="ignore")
    ):
        raise RuntimeError(
            f"Open Babel failed converting {src_pdb} to MOL2: {proc.stderr[-300:]}"
        )
    return "obabel"


def _ligand_mol_to_mol2(
    mol: Chem.Mol, dst_mol2: Path, spores_bin: Path | None = None
) -> bool:
    """Write RDKit 3D Mol -> .mol2 via Open Babel (+ optional SPORES typing)."""
    obabel = shutil.which("obabel")
    if not obabel:
        return False
    dst_mol2.parent.mkdir(parents=True, exist_ok=True)
    tmp_sdf = dst_mol2.with_suffix(".tmp_in.sdf")
    tmp_raw_mol2 = dst_mol2.with_suffix(".tmp_raw.mol2")
    try:
        w = Chem.SDWriter(str(tmp_sdf))
        w.write(mol)
        w.close()
        target = tmp_raw_mol2 if (spores_bin and spores_bin.is_file()) else dst_mol2
        proc = subprocess.run(
            [obabel, "-isdf", str(tmp_sdf), "-omol2", "-O", str(target)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0 or not target.is_file() or target.stat().st_size == 0:
            return False
        if spores_bin and spores_bin.is_file():
            p2 = subprocess.run(
                [str(spores_bin), "--mode", "settypes", str(target), str(dst_mol2)],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if p2.returncode != 0 or not dst_mol2.is_file():
                shutil.copyfile(target, dst_mol2)
        return dst_mol2.is_file() and dst_mol2.stat().st_size > 0
    finally:
        tmp_sdf.unlink(missing_ok=True)
        tmp_raw_mol2.unlink(missing_ok=True)


def _plants_dock_one_worker(args: tuple[Any, ...]) -> dict[str, Any]:
    """Top-level spawn-safe worker docking one ligand in an isolated temp folder."""
    (
        mol_id,
        smiles,
        sdf_path_str,
        receptor_mol2_str,
        center,
        radius,
        work_dir_str,
        sdf_out_dir_str,
        plants_bin_str,
        spores_bin_str,
        scoring_fn,
        search_speed,
        num_modes,
        seed,
        ph,
        export_poses,
    ) = args

    work_dir = Path(work_dir_str)
    work_dir.mkdir(parents=True, exist_ok=True)
    sdf_out_dir = Path(sdf_out_dir_str)
    spores_bin = Path(spores_bin_str) if spores_bin_str else None

    mol = None
    if sdf_path_str and Path(sdf_path_str).is_file():
        suppl = Chem.SDMolSupplier(str(sdf_path_str), removeHs=False)
        cand = next((m for m in suppl if m is not None), None)
        if cand is not None and cand.GetNumConformers() > 0:
            mol = (
                cand
                if any(a.GetAtomicNum() == 1 for a in cand.GetAtoms())
                else Chem.AddHs(cand, addCoords=True)
            )
    if mol is None:
        mol, _ = prepare_ligand_3d_mol(smiles, seed=seed, ph=ph)
    if mol is None:
        return {"mol_id": mol_id, "error": "3d_conformer_failed"}
    mol.SetProp("_Name", mol_id)

    lig_mol2 = work_dir / f"{mol_id}.mol2"
    if not _ligand_mol_to_mol2(mol, lig_mol2, spores_bin=spores_bin):
        return {"mol_id": mol_id, "error": "mol2_prep_failed"}

    plants_out = work_dir / "results"
    # PLANTS requires output_dir not to pre-exist in some versions
    if plants_out.exists():
        shutil.rmtree(plants_out, ignore_errors=True)

    cfg_text = build_plants_config(
        protein_mol2=Path(receptor_mol2_str),
        ligand_mol2=lig_mol2,
        output_dir=plants_out,
        center=center,
        radius=radius,
        scoring_function=scoring_fn,
        search_speed=search_speed,
        num_modes=num_modes,
    )
    cfg_path = work_dir / "plantsconfig"
    cfg_path.write_text(cfg_text, encoding="utf-8")

    proc = subprocess.run(
        [plants_bin_str, "--mode", "screen", str(cfg_path)],
        cwd=str(work_dir),
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    ranking_csv = plants_out / "ranking.csv"
    best_csv = plants_out / "bestranking.csv"
    ranked = parse_plants_bestranking(ranking_csv) or parse_plants_bestranking(best_csv)
    if not ranked:
        return {
            "mol_id": mol_id,
            "error": (
                f"plants_failed(rc={proc.returncode}): "
                f"{(proc.stderr or proc.stdout)[-240:]}"
            ),
        }

    ranked = ranked[: max(1, int(num_modes))]
    best_score = float(ranked[0][1])
    docked_mol2 = plants_out / "docked_ligands.mol2"
    multi_sdf_str: str | None = None
    top_sdf_str: str | None = None
    modes_dicts: list[dict[str, Any]] = []

    if export_poses and docked_mol2.is_file():
        mols = mol2_multi_to_rdkit_mols(docked_mol2, template_smiles=smiles)
        if mols:
            mols = mols[: len(ranked)]
            scores = [sc for _, sc in ranked[: len(mols)]]
            multi_sdf = sdf_out_dir / f"{mol_id}_plants_chemplp_modes.sdf"
            top_sdf = sdf_out_dir / f"{mol_id}_top1.sdf"
            scoring_label = scoring_fn.upper()
            pmodes = write_canonical_modes_sdf(
                mols,
                scores,
                out_multi_sdf=multi_sdf,
                out_top_sdf=top_sdf,
                engine_id="plants_chemplp",
                scoring_name=scoring_label,
                score_unit="score",
                mol_id=mol_id,
                template_smiles=smiles,
            )
            multi_sdf_str = str(multi_sdf)
            top_sdf_str = str(top_sdf)
            modes_dicts = [pm.to_catalog_dict() for pm in pmodes]

    if not modes_dicts:
        modes_dicts = [
            PoseMode(mode=i + 1, score=sc).to_catalog_dict()
            for i, (_, sc) in enumerate(ranked)
        ]

    return {
        "mol_id": mol_id,
        "best_score": best_score,
        "modes": modes_dicts,
        "multi_pose_sdf_path": multi_sdf_str,
        "top_pose_sdf_path": top_sdf_str,
        "raw_output_path": str(docked_mol2) if docked_mol2.is_file() else None,
        "error": None,
    }


class PlantsAdapter(DockingEngineAdapter):
    """PLANTS (Protein-Ligand ANT System) docking adapter with CHEMPLP/PLP."""

    engine_id = "plants_chemplp"
    display_name = "PLANTS (CHEMPLP)"
    short_label = "PLANTS"
    scoring_name = "CHEMPLP"
    score_unit = "score"
    default_reward_min = -60.0
    default_reward_max = -120.0
    unphysical_score_limit = -250.0
    uses_gpu = False
    citation_keys = ("plants",)

    def detect_availability(self, cfg: Any | None = None) -> EngineAvailability:
        dock_cfg = getattr(cfg, "docking", cfg)
        p_ov = getattr(dock_cfg, "plants_binary_path", None) if dock_cfg else None
        s_ov = getattr(dock_cfg, "spores_binary_path", None) if dock_cfg else None
        plants_bin = find_plants_binary(p_ov)
        spores_bin = find_spores_binary(s_ov)
        bins: dict[str, str] = {}
        if plants_bin:
            bins["plants"] = str(plants_bin)
        if spores_bin:
            bins["spores"] = str(spores_bin)

        if plants_bin is None:
            return EngineAvailability(
                engine_id=self.engine_id,
                display_name=self.display_name,
                short_label=self.short_label,
                scoring_name=self.scoring_name,
                score_unit=self.score_unit,
                uses_gpu=self.uses_gpu,
                installed=False,
                binary_paths=bins,
                detail="PLANTS binary not found (checked PATH, ~/bin, ~/.local/bin)",
                missing_hint=(
                    "Place PLANTS1.2 in ~/bin/PLANTS1.2 or ~/.local/bin/PLANTS "
                    "(academic license: http://www.tcd.uni-konstanz.de/plants_download/)"
                ),
                default_reward_min=self.default_reward_min,
                default_reward_max=self.default_reward_max,
                unphysical_score_limit=self.unphysical_score_limit,
            )

        ver = "PLANTS 1.2"
        try:
            proc = subprocess.run(
                [str(plants_bin), "--help"],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            txt = (proc.stdout or "") + "\n" + (proc.stderr or "")
            m = re.search(r"version\s+([0-9.]+)", txt, re.IGNORECASE)
            if m:
                ver = f"PLANTS {m.group(1)}"
        except Exception:
            pass

        spores_note = f"SPORES={spores_bin.name}" if spores_bin else "obabel .mol2 prep"
        return EngineAvailability(
            engine_id=self.engine_id,
            display_name=self.display_name,
            short_label=self.short_label,
            scoring_name=self.scoring_name,
            score_unit=self.score_unit,
            uses_gpu=self.uses_gpu,
            installed=True,
            license_ok=True,
            version=ver,
            binary_paths=bins,
            detail=f"{ver} ({plants_bin}; {spores_note})",
            default_reward_min=self.default_reward_min,
            default_reward_max=self.default_reward_max,
            unphysical_score_limit=self.unphysical_score_limit,
        )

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
        del ref_ligand_sdf, receptor_pdbqt
        dock_cfg = getattr(cfg, "docking", cfg)
        s_ov = getattr(dock_cfg, "spores_binary_path", None) if dock_cfg else None
        spores_bin = find_spores_binary(s_ov)
        plants_dir = out_dir / "plants_receptor"
        rec_mol2 = plants_dir / "receptor.mol2"
        prep_backend = _convert_pdb_to_mol2(
            Path(receptor_clean_pdb), rec_mol2, spores_bin=spores_bin
        )
        radius = compute_plants_binding_radius(box_size)
        return {
            "receptor_mol2": str(rec_mol2.resolve()),
            "prep_backend": prep_backend,
            "box_center": [float(x) for x in box_center],
            "box_size": [float(x) for x in box_size],
            "binding_radius": radius,
        }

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
        del max_gpu_memory_mb
        dock_cfg = getattr(cfg, "docking", cfg)
        p_ov = getattr(dock_cfg, "plants_binary_path", None) if dock_cfg else None
        s_ov = getattr(dock_cfg, "spores_binary_path", None) if dock_cfg else None
        plants_bin = find_plants_binary(p_ov)
        if plants_bin is None:
            raise FileNotFoundError("PLANTS binary not found on host.")
        spores_bin = find_spores_binary(s_ov)

        scoring_fn = str(getattr(dock_cfg, "plants_scoring", "chemplp") or "chemplp")
        if stage_context == "stage3":
            speed = str(
                getattr(dock_cfg, "plants_stage3_speed", None)
                or _MODE_TO_PLANTS_SPEED.get(mode, "speed4")
            )
        elif stage_context in ("stage1", "stage5"):
            speed = str(
                getattr(dock_cfg, "plants_stage5_speed", None)
                or _MODE_TO_PLANTS_SPEED.get(mode, "speed1")
            )
        else:
            speed = _MODE_TO_PLANTS_SPEED.get(mode, "speed2")

        rec_mol2 = Path(receptor_artifacts["receptor_mol2"])
        if not rec_mol2.is_file():
            raise FileNotFoundError(f"PLANTS receptor.mol2 missing: {rec_mol2}")

        center = receptor_artifacts["box_center"]
        radius = float(
            receptor_artifacts.get("binding_radius")
            or compute_plants_binding_radius(
                receptor_artifacts.get("box_size") or [22.0, 22.0, 22.0]
            )
        )

        out_dir.mkdir(parents=True, exist_ok=True)
        work_root = out_dir / "work"
        sdf_out_dir = out_dir / "sdf_poses"
        sdf_out_dir.mkdir(parents=True, exist_ok=True)

        tasks = [
            (
                lig.mol_id,
                lig.smiles,
                (
                    str(lig.sdf_path)
                    if (lig.sdf_path and Path(lig.sdf_path).is_file())
                    else None
                ),
                str(rec_mol2),
                center,
                radius,
                str(work_root / f"lig_{idx}_{lig.mol_id}"),
                str(sdf_out_dir),
                str(plants_bin),
                str(spores_bin) if spores_bin else None,
                scoring_fn,
                speed,
                num_modes,
                seed + idx,
                ph,
                export_poses,
            )
            for idx, lig in enumerate(ligands)
        ]

        raw_out = parallel_map(_plants_dock_one_worker, tasks, num_workers=workers)
        results: dict[str, DockingResult] = {}
        for rec in raw_out:
            mid = rec["mol_id"]
            if rec.get("error"):
                results[mid] = DockingResult(
                    mol_id=mid, engine_id=self.engine_id, error=str(rec["error"])
                )
                continue
            pmodes = [
                PoseMode(
                    mode=int(m["mode"]),
                    score=float(m["score"]),
                    rmsd_lb=float(m.get("rmsd_lb", 0.0)),
                    rmsd_ub=float(m.get("rmsd_ub", 0.0)),
                    rmsd_to_mode1=float(m.get("rmsd_to_mode1", 0.0)),
                    centroid=list(m.get("centroid") or [0.0, 0.0, 0.0]),
                )
                for m in (rec.get("modes") or [])
            ]
            results[mid] = DockingResult(
                mol_id=mid,
                engine_id=self.engine_id,
                best_score=float(rec["best_score"]),
                modes=pmodes,
                multi_pose_sdf_path=(
                    Path(rec["multi_pose_sdf_path"])
                    if rec.get("multi_pose_sdf_path")
                    else None
                ),
                top_pose_sdf_path=(
                    Path(rec["top_pose_sdf_path"])
                    if rec.get("top_pose_sdf_path")
                    else None
                ),
                raw_output_path=(
                    Path(rec["raw_output_path"]) if rec.get("raw_output_path") else None
                ),
            )
        return results
