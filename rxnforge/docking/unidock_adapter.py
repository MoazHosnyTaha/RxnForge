"""GPU Uni-Dock adapters: Vina, Vinardo, and AutoDock4 (with AutoGrid4 maps)."""

from __future__ import annotations

import logging
import math
import os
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
    write_canonical_modes_sdf,
)
from rxnforge.utils.docking import (
    batch_prepare_ligands_pdbqt,
    compute_safe_gpu_memory_mb,
    mol_to_pdbqt,
    parse_unidock_pdbqt,
    pdbqt_to_rdkit_mols,
    run_unidock_batch,
)

logger = logging.getLogger(__name__)

# Stock AutoGrid 4.2.6 organic ligand atom types (13 types — deliberately excludes
# Boron 'B', which is absent from stock AutoGrid4's default parameter table and
# causes autogrid4 to abort). Respects AutoGrid4's 14-type-per-.gpf ceiling.
AD4_STOCK_LIGAND_TYPES: tuple[str, ...] = (
    "C",
    "A",
    "N",
    "NA",
    "OA",
    "SA",
    "S",
    "HD",
    "F",
    "Cl",
    "Br",
    "I",
    "P",
)

# Valid built-in AutoGrid 4.2.6 receptor/metal atom types
_AD4_KNOWN_TYPES = frozenset(
    {
        "H",
        "HD",
        "HS",
        "C",
        "A",
        "N",
        "NA",
        "NS",
        "OA",
        "OS",
        "F",
        "Mg",
        "MG",
        "P",
        "SA",
        "S",
        "Cl",
        "CL",
        "Ca",
        "CA",
        "Mn",
        "MN",
        "Fe",
        "FE",
        "Zn",
        "ZN",
        "Br",
        "BR",
        "I",
    }
)


def find_unidock_binary() -> Path | None:
    """Locate the GPU ``unidock`` executable on PATH, env override, or conda bin."""
    env_bin = os.environ.get("UNIDOCK_BIN", "").strip()
    conda_pfx = os.environ.get("CONDA_PREFIX", "").strip()
    candidates: list[Path | None] = [
        Path(env_bin).expanduser() if env_bin else None,
        Path(p) if (p := shutil.which("unidock")) else None,
        Path(sys.executable).resolve().parent / "unidock",
        (Path(conda_pfx) / "bin" / "unidock") if conda_pfx else None,
        Path.home() / ".local" / "bin" / "unidock",
        Path.home() / "bin" / "unidock",
        Path("/usr/local/bin/unidock"),
    ]
    for p in candidates:
        if p is not None and p.is_file():
            return p.resolve()
    return None


def find_autogrid4_binary() -> Path | None:
    """Locate ``autogrid4`` on PATH, conda env bin, or standard Linux locations."""
    conda_pfx = os.environ.get("CONDA_PREFIX", "").strip()
    candidates: list[Path | None] = [
        Path(p) if (p := shutil.which("autogrid4")) else None,
        Path(sys.executable).resolve().parent / "autogrid4",
        (Path(conda_pfx) / "bin" / "autogrid4") if conda_pfx else None,
        Path("/usr/bin/autogrid4"),
        Path("/usr/local/bin/autogrid4"),
        Path.home() / ".local" / "bin" / "autogrid4",
        Path.home() / "bin" / "autogrid4",
    ]
    for p in candidates:
        if p is not None and p.is_file():
            return p.resolve()
    return None


def _probe_binary_version(binary: Path, flag: str = "--version") -> str:
    try:
        proc = subprocess.run(
            [str(binary), flag],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        out = "\n".join(
            part.strip()
            for part in (proc.stdout or "", proc.stderr or "")
            if part.strip()
        )
        return out.splitlines()[0].strip()[:64] if out else binary.name
    except Exception:
        return binary.name


def extract_pdbqt_atom_types(pdbqt_path: Path) -> set[str]:
    """Extract unique AutoDock4 atom-type tokens from a receptor or ligand PDBQT."""
    types: set[str] = set()
    if not pdbqt_path.is_file():
        return types
    for line in pdbqt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        tok = line[77:79].strip() if len(line) >= 78 else ""
        if not tok:
            parts = line.split()
            if parts:
                tok = parts[-1].strip()
        if tok:
            types.add(tok)
    return types


def _normalize_ad4_receptor_type(tok: str) -> str | None:
    """Normalize receptor PDBQT atom type to stock AutoGrid4 case (e.g. ZN -> Zn)."""
    if tok in _AD4_KNOWN_TYPES:
        case_map = {
            "MG": "Mg",
            "CL": "Cl",
            "CA": "Ca",
            "MN": "Mn",
            "FE": "Fe",
            "ZN": "Zn",
            "BR": "Br",
        }
        return case_map.get(tok, tok)
    return None


def _even_grid_points(length_angstrom: float, spacing: float = 0.375) -> int:
    raw = int(math.ceil(max(1.0, float(length_angstrom)) / float(spacing)))
    even = raw if raw % 2 == 0 else raw + 1
    return max(40, min(126, even))


def generate_autogrid4_gpf(
    receptor_pdbqt: Path,
    box_center: Sequence[float],
    box_size: Sequence[float],
    gpf_path: Path,
    *,
    map_prefix: str = "receptor",
    ligand_types: Sequence[str] = AD4_STOCK_LIGAND_TYPES,
    spacing: float = 0.375,
) -> tuple[Path, list[str], list[int]]:
    """Write a stock AutoGrid 4.2.6 ``.gpf`` file respecting the 14-type limit.

    Returns ``(gpf_path, final_ligand_types, npts)``.
    """
    lig_types = list(dict.fromkeys(ligand_types))[:14]
    raw_rec_types = extract_pdbqt_atom_types(receptor_pdbqt)
    rec_types = sorted(
        {
            norm
            for tok in raw_rec_types
            if (norm := _normalize_ad4_receptor_type(tok)) is not None
        }
    )
    if not rec_types:
        rec_types = ["A", "C", "HD", "N", "NA", "OA", "SA"]

    npts = [_even_grid_points(box_size[i], spacing=spacing) for i in range(3)]
    rec_name = receptor_pdbqt.name

    lines = [
        f"npts {npts[0]} {npts[1]} {npts[2]}",
        f"gridfld {map_prefix}.maps.fld",
        f"spacing {spacing:.3f}",
        f"receptor_types {' '.join(rec_types)}",
        f"ligand_types {' '.join(lig_types)}",
        f"receptor {rec_name}",
        (
            f"gridcenter {float(box_center[0]):.3f} "
            f"{float(box_center[1]):.3f} {float(box_center[2]):.3f}"
        ),
        "smooth 0.5",
    ]
    for lt in lig_types:
        lines.append(f"map {map_prefix}.{lt}.map")
    lines.extend(
        [
            f"elecmap {map_prefix}.e.map",
            f"dsolvmap {map_prefix}.d.map",
            "dielectric -0.1465",
        ]
    )

    gpf_path.parent.mkdir(parents=True, exist_ok=True)
    gpf_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return gpf_path, lig_types, npts


def has_nonzero_pdbqt_charges(
    pdbqt_path: Path, tol: float = 1e-4
) -> tuple[bool, float]:
    """Verify receptor PDBQT contains non-zero partial charges (max(|q|) > tol)."""
    max_abs = 0.0
    if not pdbqt_path.is_file():
        return False, 0.0
    for line in pdbqt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        q_val: float | None = None
        if len(line) >= 76:
            with_slice = line[70:76].strip()
            try:
                q_val = float(with_slice)
            except ValueError:
                q_val = None
        if q_val is None:
            parts = line.split()
            if len(parts) >= 2:
                try:
                    q_val = float(parts[-2])
                except ValueError:
                    q_val = None
        if q_val is not None and math.isfinite(q_val):
            max_abs = max(max_abs, abs(q_val))
    return (max_abs > tol), round(max_abs, 6)


def ensure_charged_receptor_pdbqt(
    receptor_pdbqt: Path,
    out_dir: Path,
    *,
    receptor_clean_pdb: Path | None = None,
) -> Path:
    """Copy receptor PDBQT to out_dir, regenerating non-zero charges if all 0.000."""
    out_dir.mkdir(parents=True, exist_ok=True)
    local_rec = out_dir / receptor_pdbqt.name

    has_q, max_q = has_nonzero_pdbqt_charges(receptor_pdbqt)
    if has_q:
        if receptor_pdbqt.resolve() != local_rec.resolve():
            shutil.copyfile(receptor_pdbqt, local_rec)
        return local_rec

    logger.warning(
        "Receptor PDBQT %s has zero partial charges (max(|q|)=%.6f); "
        "regenerating charged PDBQT for AutoGrid4 in %s.",
        receptor_pdbqt,
        max_q,
        out_dir,
    )

    clean_src = (
        Path(receptor_clean_pdb)
        if (receptor_clean_pdb and Path(receptor_clean_pdb).is_file())
        else None
    )
    if clean_src is None:
        sibling_clean = receptor_pdbqt.parent / "receptor_clean.pdb"
        if sibling_clean.is_file():
            clean_src = sibling_clean

    # Attempt 1: Meeko on receptor_clean.pdb (preferred, yields AMBER/Gasteiger charges)
    mk_rec = shutil.which("mk_prepare_receptor.py")
    if mk_rec and clean_src is not None:
        proc = subprocess.run(
            [
                mk_rec,
                "--read_pdb",
                str(clean_src),
                "-p",
                str(local_rec),
                "--default_altloc",
                "A",
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        ok_q, _ = has_nonzero_pdbqt_charges(local_rec)
        if proc.returncode == 0 and ok_q:
            logger.info("Repaired receptor partial charges via Meeko: %s", local_rec)
            return local_rec

    # Attempt 2: Open Babel with explicit Gasteiger partial charges
    ob_bin = shutil.which("obabel")
    if ob_bin:
        in_fmt, in_path = (
            ("-ipdb", str(clean_src))
            if clean_src is not None
            else ("-ipdbqt", str(receptor_pdbqt))
        )
        proc = subprocess.run(
            [
                ob_bin,
                in_fmt,
                in_path,
                "-opdbqt",
                "-O",
                str(local_rec),
                "-xr",
                "--partialcharge",
                "gasteiger",
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        ok_q, new_max = has_nonzero_pdbqt_charges(local_rec)
        if proc.returncode == 0 and ok_q:
            logger.info(
                "Repaired receptor partial charges via obabel Gasteiger "
                "(max(|q|)=%.3f): %s",
                new_max,
                local_rec,
            )
            return local_rec

    raise RuntimeError(
        f"Receptor PDBQT {receptor_pdbqt} has zero partial charges and automatic "
        "charge regeneration via Meeko / Open Babel (--partialcharge gasteiger) failed."
    )


def _prepare_pdbqt_from_sdf(
    sdf_path: Path, out_pdbqt: Path
) -> tuple[bool, str | None]:
    """Convert an existing 3D SDF molecule directly to PDBQT preserving ring pucker."""
    try:
        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False)
        mol = next((m for m in suppl if m is not None), None)
        if mol is None or mol.GetNumConformers() == 0:
            return False, "sdf_load_failed"
        if not any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()):
            mol = Chem.AddHs(mol, addCoords=True)
        ok, _backend, err = mol_to_pdbqt(mol, out_pdbqt)
        return ok, err
    except Exception as exc:
        return False, str(exc)


def build_ad4_maps(
    receptor_pdbqt: Path,
    box_center: Sequence[float],
    box_size: Sequence[float],
    maps_dir: Path,
    *,
    map_prefix: str = "receptor",
    spacing: float = 0.375,
    receptor_clean_pdb: Path | None = None,
) -> dict[str, Any]:
    """Run ``autogrid4`` to build AD4 affinity maps for Uni-Dock ``--scoring ad4``."""
    ag_bin = find_autogrid4_binary()
    if ag_bin is None:
        raise FileNotFoundError(
            "autogrid4 binary not found. Install via: sudo apt install autogrid "
            "or mamba install -c conda-forge autodock"
        )

    maps_dir.mkdir(parents=True, exist_ok=True)
    local_rec = ensure_charged_receptor_pdbqt(
        receptor_pdbqt,
        maps_dir,
        receptor_clean_pdb=receptor_clean_pdb,
    )

    gpf_path = maps_dir / f"{map_prefix}.gpf"
    glg_path = maps_dir / f"{map_prefix}.glg"
    _, lig_types, npts = generate_autogrid4_gpf(
        local_rec,
        box_center,
        box_size,
        gpf_path,
        map_prefix=map_prefix,
        spacing=spacing,
    )

    proc = subprocess.run(
        [str(ag_bin), "-p", gpf_path.name, "-l", glg_path.name],
        cwd=str(maps_dir),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    fld_path = maps_dir / f"{map_prefix}.maps.fld"
    if proc.returncode != 0 or not fld_path.is_file():
        glg_tail = (
            glg_path.read_text(encoding="utf-8", errors="ignore")[-500:]
            if glg_path.is_file()
            else ""
        )
        raise RuntimeError(
            f"autogrid4 failed (rc={proc.returncode}). "
            f"stderr={proc.stderr[-300:]} glg={glg_tail}"
        )

    missing_maps = [
        lt for lt in lig_types if not (maps_dir / f"{map_prefix}.{lt}.map").is_file()
    ]
    if missing_maps or not (maps_dir / f"{map_prefix}.e.map").is_file():
        raise RuntimeError(
            f"autogrid4 finished without required map files (missing={missing_maps})."
        )

    return {
        "receptor_pdbqt": str(receptor_pdbqt.resolve()),
        "maps_dir": str(maps_dir.resolve()),
        "maps_prefix": str((maps_dir / map_prefix).resolve()),
        "maps_fld": str(fld_path.resolve()),
        "gpf_path": str(gpf_path.resolve()),
        "ligand_types": lig_types,
        "npts": npts,
        "spacing": spacing,
        "box_center": [float(x) for x in box_center],
        "box_size": [float(x) for x in box_size],
    }


def build_unidock_ad4_command(
    *,
    unidock_bin: str,
    maps_prefix: str | Path,
    ligand_index: str | Path,
    out_dir: str | Path,
    search_mode: str = "fast",
    num_modes: int = 1,
    max_gpu_memory_mb: int = 2000,
    seed: int = 42,
    cpu: int = 4,
) -> list[str]:
    """Assemble exact Uni-Dock AD4 CLI flags using ``--scoring ad4 --maps <prefix>``."""
    cmd = [
        str(unidock_bin),
        "--scoring",
        "ad4",
        "--maps",
        str(Path(maps_prefix).resolve()),
        "--ligand_index",
        str(Path(ligand_index).resolve()),
        "--num_modes",
        str(max(1, int(num_modes))),
        "--search_mode",
        str(search_mode),
        "--seed",
        str(int(seed)),
        "--cpu",
        str(max(1, int(cpu))),
        "--verbosity",
        "1",
        "--dir",
        str(Path(out_dir).resolve()),
    ]
    if max_gpu_memory_mb > 0:
        cmd.extend(["--max_gpu_memory", str(int(max_gpu_memory_mb))])
    return cmd


class _UniDockBaseAdapter(DockingEngineAdapter):
    """Shared base for Uni-Dock Vina and Vinardo GPU adapters."""

    _unidock_scoring: str = "vina"
    score_unit: str = "kcal/mol"
    default_reward_min: float = -6.0
    default_reward_max: float = -12.0
    unphysical_score_limit: float = -25.0
    uses_gpu: bool = True

    def detect_availability(self, cfg: Any | None = None) -> EngineAvailability:
        del cfg
        ub = find_unidock_binary()
        if ub is None:
            return EngineAvailability(
                engine_id=self.engine_id,
                display_name=self.display_name,
                short_label=self.short_label,
                scoring_name=self.scoring_name,
                score_unit=self.score_unit,
                uses_gpu=self.uses_gpu,
                installed=False,
                detail="unidock binary not found on PATH",
                missing_hint="mamba install -c conda-forge unidock",
                default_reward_min=self.default_reward_min,
                default_reward_max=self.default_reward_max,
                unphysical_score_limit=self.unphysical_score_limit,
            )
        ver = _probe_binary_version(ub, "--version")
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
            binary_paths={"unidock": str(ub)},
            detail=f"{ver} ({ub})",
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
        del ref_ligand_sdf, cfg
        if receptor_pdbqt is None or not Path(receptor_pdbqt).is_file():
            raise FileNotFoundError(
                f"{self.display_name} requires a prepared receptor.pdbqt "
                f"(derived from {receptor_clean_pdb})."
            )
        out_dir.mkdir(parents=True, exist_ok=True)
        return {
            "receptor_pdbqt": str(Path(receptor_pdbqt).resolve()),
            "box_center": [float(x) for x in box_center],
            "box_size": [float(x) for x in box_size],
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
        del cfg, stage_context
        out_dir.mkdir(parents=True, exist_ok=True)
        lig_in_dir = out_dir / "input_pdbqts"
        dock_out_dir = out_dir / "raw_out"
        sdf_out_dir = out_dir / "sdf_poses"

        pdbqt_map: dict[str, Path] = {}
        need_prep: list[tuple[str, str]] = []
        lig_by_id = {lig.mol_id: lig for lig in ligands}

        for lig in ligands:
            if lig.pdbqt_path and Path(lig.pdbqt_path).is_file():
                pdbqt_map[lig.mol_id] = Path(lig.pdbqt_path)
            elif lig.sdf_path and Path(lig.sdf_path).is_file():
                sdf_pdbqt = lig_in_dir / f"{lig.mol_id}.pdbqt"
                lig_in_dir.mkdir(parents=True, exist_ok=True)
                ok_sdf, _ = _prepare_pdbqt_from_sdf(Path(lig.sdf_path), sdf_pdbqt)
                if ok_sdf:
                    pdbqt_map[lig.mol_id] = sdf_pdbqt
                else:
                    need_prep.append((lig.mol_id, lig.smiles))
            else:
                need_prep.append((lig.mol_id, lig.smiles))

        prep_errors: dict[str, str] = {}
        if need_prep:
            prep_res = batch_prepare_ligands_pdbqt(
                need_prep,
                lig_in_dir,
                num_workers=workers,
                seed=seed,
                ph=ph,
            )
            for pr in prep_res:
                if pr.success and pr.pdbqt_path:
                    pdbqt_map[pr.mol_id] = Path(pr.pdbqt_path)
                else:
                    prep_errors[pr.mol_id] = pr.error or "ligand_prep_failed"

        batch_res = run_unidock_batch(
            receptor_pdbqt=receptor_artifacts["receptor_pdbqt"],
            ligand_pdbqts=pdbqt_map,
            box_center=receptor_artifacts["box_center"],
            box_size=receptor_artifacts["box_size"],
            out_dir=dock_out_dir,
            scoring=self._unidock_scoring,
            search_mode=mode,
            num_modes=num_modes,
            max_gpu_memory_mb=max_gpu_memory_mb,
            seed=seed,
            cpu=workers,
        )

        results: dict[str, DockingResult] = {}
        for lig in ligands:
            mid = lig.mol_id
            if mid not in batch_res.scores_kcal:
                results[mid] = DockingResult(
                    mol_id=mid,
                    engine_id=self.engine_id,
                    error=prep_errors.get(mid, "docking_failed"),
                )
                continue

            raw_pdbqt = batch_res.output_pdbqts[mid]
            parsed_poses = batch_res.poses.get(mid, [])
            best_score = float(batch_res.scores_kcal[mid])
            multi_sdf: Path | None = None
            top_sdf: Path | None = None
            pose_modes: list[PoseMode] = []

            if export_poses:
                mols = pdbqt_to_rdkit_mols(
                    raw_pdbqt,
                    best_only=(num_modes == 1),
                    template_smiles=lig_by_id[mid].smiles,
                )
                if mols:
                    multi_sdf = sdf_out_dir / f"{mid}_{self.engine_id}_modes.sdf"
                    top_sdf = sdf_out_dir / f"{mid}_top1.sdf"
                    pose_modes = write_canonical_modes_sdf(
                        mols,
                        [p.affinity_kcal for p in parsed_poses],
                        out_multi_sdf=multi_sdf,
                        out_top_sdf=top_sdf,
                        engine_id=self.engine_id,
                        scoring_name=self.scoring_name,
                        score_unit=self.score_unit,
                        mol_id=mid,
                        template_smiles=lig_by_id[mid].smiles,
                        rmsd_lbs=[p.rmsd_lb for p in parsed_poses],
                        rmsd_ubs=[p.rmsd_ub for p in parsed_poses],
                    )
            else:
                pose_modes = [
                    PoseMode(
                        mode=p.mode,
                        score=p.affinity_kcal,
                        rmsd_lb=p.rmsd_lb,
                        rmsd_ub=p.rmsd_ub,
                    )
                    for p in parsed_poses
                ]

            results[mid] = DockingResult(
                mol_id=mid,
                engine_id=self.engine_id,
                best_score=best_score,
                modes=pose_modes,
                multi_pose_sdf_path=multi_sdf,
                top_pose_sdf_path=top_sdf,
                raw_output_path=raw_pdbqt,
            )

        return results


class UniDockVinaAdapter(_UniDockBaseAdapter):
    """GPU Uni-Dock with AutoDock Vina scoring function."""

    engine_id = "unidock_vina"
    display_name = "Uni-Dock (Vina)"
    short_label = "Vina"
    scoring_name = "Vina"
    _unidock_scoring = "vina"
    citation_keys = ("unidock", "vina2010", "vina2021")


class UniDockVinardoAdapter(_UniDockBaseAdapter):
    """GPU Uni-Dock with Vinardo scoring function."""

    engine_id = "unidock_vinardo"
    display_name = "Uni-Dock (Vinardo)"
    short_label = "Vinardo"
    scoring_name = "Vinardo"
    _unidock_scoring = "vinardo"
    citation_keys = ("unidock", "vinardo")


class UniDockAD4Adapter(DockingEngineAdapter):
    """GPU Uni-Dock with AutoDock4.2 scoring function and AutoGrid4 maps."""

    engine_id = "unidock_ad4"
    display_name = "Uni-Dock (AD4)"
    short_label = "AD4"
    scoring_name = "AutoDock4"
    score_unit = "kcal/mol"
    default_reward_min = -6.0
    default_reward_max = -14.0
    unphysical_score_limit = -30.0
    uses_gpu = True
    citation_keys = ("unidock", "autodock4")

    def detect_availability(self, cfg: Any | None = None) -> EngineAvailability:
        del cfg
        ub = find_unidock_binary()
        ag = find_autogrid4_binary()
        missing: list[str] = []
        bins: dict[str, str] = {}
        if ub is None:
            missing.append("unidock")
        else:
            bins["unidock"] = str(ub)
        if ag is None:
            missing.append("autogrid4")
        else:
            bins["autogrid4"] = str(ag)

        if missing:
            return EngineAvailability(
                engine_id=self.engine_id,
                display_name=self.display_name,
                short_label=self.short_label,
                scoring_name=self.scoring_name,
                score_unit=self.score_unit,
                uses_gpu=self.uses_gpu,
                installed=False,
                binary_paths=bins,
                detail=f"Missing: {', '.join(missing)}",
                missing_hint="sudo apt install autogrid  # plus GPU unidock on PATH",
                default_reward_min=self.default_reward_min,
                default_reward_max=self.default_reward_max,
                unphysical_score_limit=self.unphysical_score_limit,
            )

        assert ub is not None and ag is not None
        ag_ver = _probe_binary_version(ag, "-v")
        return EngineAvailability(
            engine_id=self.engine_id,
            display_name=self.display_name,
            short_label=self.short_label,
            scoring_name=self.scoring_name,
            score_unit=self.score_unit,
            uses_gpu=self.uses_gpu,
            installed=True,
            license_ok=True,
            version=ag_ver,
            binary_paths=bins,
            detail=f"{ag_ver} + GPU unidock ({ag})",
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
        del ref_ligand_sdf, cfg
        if receptor_pdbqt is None or not Path(receptor_pdbqt).is_file():
            raise FileNotFoundError(
                f"Uni-Dock AD4 requires a prepared receptor.pdbqt "
                f"(derived from {receptor_clean_pdb})."
            )
        maps_dir = out_dir / "ad4_maps"
        return build_ad4_maps(
            Path(receptor_pdbqt),
            box_center,
            box_size,
            maps_dir,
            map_prefix="receptor",
            receptor_clean_pdb=(
                Path(receptor_clean_pdb) if Path(receptor_clean_pdb).is_file() else None
            ),
        )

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
        del cfg, stage_context
        unidock_bin = find_unidock_binary()
        if unidock_bin is None:
            raise FileNotFoundError("Uni-Dock binary ('unidock') not found.")

        maps_prefix = Path(receptor_artifacts["maps_prefix"])
        fld_path = Path(receptor_artifacts.get("maps_fld") or f"{maps_prefix}.maps.fld")
        if not fld_path.is_file():
            raise FileNotFoundError(
                f"AutoGrid4 maps file missing: {fld_path}. Prepare AD4 maps first."
            )

        mapped_types = set(
            receptor_artifacts.get("ligand_types") or AD4_STOCK_LIGAND_TYPES
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        lig_in_dir = out_dir / "input_pdbqts"
        dock_out_dir = out_dir / "raw_out"
        sdf_out_dir = out_dir / "sdf_poses"
        dock_out_dir.mkdir(parents=True, exist_ok=True)

        pdbqt_map: dict[str, Path] = {}
        need_prep: list[tuple[str, str]] = []
        lig_by_id = {lig.mol_id: lig for lig in ligands}

        for lig in ligands:
            if lig.pdbqt_path and Path(lig.pdbqt_path).is_file():
                pdbqt_map[lig.mol_id] = Path(lig.pdbqt_path)
            elif lig.sdf_path and Path(lig.sdf_path).is_file():
                sdf_pdbqt = lig_in_dir / f"{lig.mol_id}.pdbqt"
                lig_in_dir.mkdir(parents=True, exist_ok=True)
                ok_sdf, _ = _prepare_pdbqt_from_sdf(Path(lig.sdf_path), sdf_pdbqt)
                if ok_sdf:
                    pdbqt_map[lig.mol_id] = sdf_pdbqt
                else:
                    need_prep.append((lig.mol_id, lig.smiles))
            else:
                need_prep.append((lig.mol_id, lig.smiles))

        skip_errors: dict[str, str] = {}
        if need_prep:
            prep_res = batch_prepare_ligands_pdbqt(
                need_prep,
                lig_in_dir,
                num_workers=workers,
                seed=seed,
                ph=ph,
            )
            for pr in prep_res:
                if pr.success and pr.pdbqt_path:
                    pdbqt_map[pr.mol_id] = Path(pr.pdbqt_path)
                else:
                    skip_errors[pr.mol_id] = pr.error or "ligand_prep_failed"

        # Filter ligands containing atom types absent from the generated AutoGrid4 maps
        valid_entries: list[tuple[str, Path]] = []
        for mid, lpath in pdbqt_map.items():
            ltypes = extract_pdbqt_atom_types(lpath)
            unmapped = sorted(t for t in ltypes if t not in mapped_types)
            if unmapped:
                logger.warning(
                    "Skipping ligand %s in Uni-Dock AD4 batch: unmapped AD4 atom "
                    "type(s) %s (available: %s).",
                    mid,
                    unmapped,
                    sorted(mapped_types),
                )
                skip_errors[mid] = f"unmapped_ad4_types:{','.join(unmapped)}"
                continue
            valid_entries.append((mid, lpath.resolve()))

        if valid_entries:
            index_path = dock_out_dir / "ligand_index.txt"
            index_path.write_text(
                "\n".join(str(p) for _, p in valid_entries) + "\n",
                encoding="utf-8",
            )
            safe_gpu_mb = compute_safe_gpu_memory_mb(max_gpu_memory_mb)
            cmd = build_unidock_ad4_command(
                unidock_bin=str(unidock_bin),
                maps_prefix=maps_prefix,
                ligand_index=index_path,
                out_dir=dock_out_dir,
                search_mode=mode,
                num_modes=num_modes,
                max_gpu_memory_mb=safe_gpu_mb,
                seed=seed,
                cpu=workers,
            )
            logger.debug("Executing Uni-Dock AD4: %s", " ".join(cmd))
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=1800,
                check=False,
            )
            if proc.returncode != 0:
                logger.warning(
                    "Uni-Dock AD4 exited with code %d. stderr=%s stdout=%s",
                    proc.returncode,
                    proc.stderr[-500:],
                    proc.stdout[-400:],
                )

        valid_path_by_id = dict(valid_entries)
        results: dict[str, DockingResult] = {}
        for lig in ligands:
            mid = lig.mol_id
            if mid not in valid_path_by_id:
                results[mid] = DockingResult(
                    mol_id=mid,
                    engine_id=self.engine_id,
                    error=skip_errors.get(mid, "ligand_prep_failed"),
                )
                continue

            lpath = valid_path_by_id[mid]
            out_pdbqt = dock_out_dir / f"{lpath.stem}_out.pdbqt"
            poses = parse_unidock_pdbqt(out_pdbqt) if out_pdbqt.is_file() else []
            if not poses:
                results[mid] = DockingResult(
                    mol_id=mid,
                    engine_id=self.engine_id,
                    error="ad4_docking_failed",
                )
                continue

            best_score = float(poses[0].affinity_kcal)
            multi_sdf: Path | None = None
            top_sdf: Path | None = None
            pose_modes: list[PoseMode] = []

            if export_poses:
                mols = pdbqt_to_rdkit_mols(
                    out_pdbqt,
                    best_only=(num_modes == 1),
                    template_smiles=lig_by_id[mid].smiles,
                )
                if mols:
                    multi_sdf = sdf_out_dir / f"{mid}_{self.engine_id}_modes.sdf"
                    top_sdf = sdf_out_dir / f"{mid}_top1.sdf"
                    pose_modes = write_canonical_modes_sdf(
                        mols,
                        [p.affinity_kcal for p in poses],
                        out_multi_sdf=multi_sdf,
                        out_top_sdf=top_sdf,
                        engine_id=self.engine_id,
                        scoring_name=self.scoring_name,
                        score_unit=self.score_unit,
                        mol_id=mid,
                        template_smiles=lig_by_id[mid].smiles,
                        rmsd_lbs=[p.rmsd_lb for p in poses],
                        rmsd_ubs=[p.rmsd_ub for p in poses],
                    )
            else:
                pose_modes = [
                    PoseMode(
                        mode=p.mode,
                        score=p.affinity_kcal,
                        rmsd_lb=p.rmsd_lb,
                        rmsd_ub=p.rmsd_ub,
                    )
                    for p in poses
                ]

            results[mid] = DockingResult(
                mol_id=mid,
                engine_id=self.engine_id,
                best_score=best_score,
                modes=pose_modes,
                multi_pose_sdf_path=multi_sdf,
                top_pose_sdf_path=top_sdf,
                raw_output_path=out_pdbqt,
            )

        return results
