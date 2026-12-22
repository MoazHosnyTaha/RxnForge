"""Stage 5: High-Precision Re-Docking, Rescoring, PoseBusters QC & Final Report."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import subprocess
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rich.table import Table

from rxnforge.config import PipelineState, StudioConfig, detect_hardware
from rxnforge.docking import (
    LEGACY_SHORT_KEY,
    LigandInput,
    get_docking_engine,
    normalize_engine_id,
)
from rxnforge.ui import (
    PresetOption,
    console,
    error_panel,
    info_panel,
    prompt_confirm,
    prompt_preset_param,
    prompt_select,
    stage_banner,
)
from rxnforge.utils.docking import (
    batch_prepare_ligands_pdbqt,
    compute_symmetry_rmsd,
    export_all_modes_sdf,
)
from rxnforge.utils.parallel import parallel_map

logger = logging.getLogger(__name__)
RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="MDAnalysis")

_GNINA_CNN_SCORE_RE = re.compile(r"CNNscore:\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE)
_GNINA_CNN_AFF_RE = re.compile(r"CNNaffinity:\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE)

# Publication colorblind-friendly palette for PyMOL leads
_PYMOL_LEAD_COLORS = ["teal", "salmon", "gold", "violet", "forest", "marine", "orange"]


def compute_consensus_rankings(
    df: pd.DataFrame,
    *,
    include_gnina_score_in_consensus: bool = False,
) -> pd.DataFrame:
    """Compute transparent mean-rank consensus across all active scoring engines.

    Lower-is-better docking score columns considered when present and non-null:
      - ``vina_kcal``, ``vinardo_kcal``, ``unidock_ad4_score``,
        ``plants_chemplp_score``, ``openeye_fred_score``
    Higher-is-better CNN columns considered when present and non-null:
      - ``gnina_cnn_affinity``, ``gnina_cnn_score``

    Three properties this function guarantees, each of which a naive mean-rank
    consensus gets wrong:

    1. **No partial-engine inflation.** A molecule that an engine failed to dock
       is imputed the *worst* rank (``n_leads + 1``) for that engine instead of
       being averaged over a smaller denominator. Averaging only the engines that
       happened to succeed silently rewards failure, because a molecule scored by
       one lenient engine can outrank a molecule scored honestly by five. The
       per-row count of genuinely scored engines is reported in
       ``engines_scored_n`` so partial coverage stays visible.
    2. **No GNINA double-weighting.** GNINA emits two strongly correlated heads
       (``CNNscore`` and ``CNNaffinity``). Only ``CNNaffinity`` enters the
       consensus mean by default, so GNINA carries the same weight as any single
       docking engine; ``rank_gnina_score`` is still computed and exported for
       tables, figures and ``pose_catalog.json``. Pass
       ``include_gnina_score_in_consensus=True`` to restore the legacy
       double-counted behaviour.
    3. **The co-crystallized reference never shifts lead ranks.** Rows flagged
       ``is_reference`` are excluded from the ranking population, so generated
       leads rank cleanly 1..N. The reference keeps an informative *insertion*
       rank in every ``rank_*`` column and in ``consensus_mean_rank`` (where it
       would fall among the leads), is given ``consensus_rank = 0`` to mark it as
       not a ranked lead, and its integer insertion position is reported in
       ``reference_rank``.
    """
    out = df.copy()
    if out.empty:
        return out

    if "is_reference" in out.columns:
        ref_mask = out["is_reference"].fillna(False).astype(bool).to_numpy()
    else:
        ref_mask = np.zeros(len(out), dtype=bool)
    lead_mask = ~ref_mask
    n_leads = int(lead_mask.sum())
    if n_leads == 0:
        # Degenerate frame (reference rows only): rank everything together.
        lead_mask = np.ones(len(out), dtype=bool)
        ref_mask = np.zeros(len(out), dtype=bool)
        n_leads = len(out)
    worst_rank = float(n_leads + 1)

    scored_cols: list[str] = []
    rank_cols: list[str] = []

    def _rank_one(col: str, rcol: str, *, ascending: bool) -> None:
        """Rank ``col`` over leads only; give the reference an insertion rank."""
        lead_vals = out.loc[lead_mask, col]
        out[rcol] = np.nan
        out.loc[lead_mask, rcol] = lead_vals.rank(ascending=ascending, method="min")
        for idx in out.index[ref_mask]:
            v = out.at[idx, col]
            if pd.isna(v):
                continue
            better = (lead_vals < v) if ascending else (lead_vals > v)
            out.at[idx, rcol] = float(int(better.sum()) + 1)
        scored_cols.append(col)
        rank_cols.append(rcol)

    lower_better_cols = (
        ("vina_kcal", "rank_vina"),
        ("vinardo_kcal", "rank_vinardo"),
        ("unidock_ad4_score", "rank_ad4"),
        ("plants_chemplp_score", "rank_plants"),
        ("openeye_fred_score", "rank_fred"),
    )
    for col, rcol in lower_better_cols:
        if col in out.columns and out[col].notna().any():
            _rank_one(col, rcol, ascending=True)

    if (
        not rank_cols
        and "primary_score" in out.columns
        and out["primary_score"].notna().any()
    ):
        _rank_one("primary_score", "rank_primary", ascending=True)

    if "gnina_cnn_affinity" in out.columns and out["gnina_cnn_affinity"].notna().any():
        _rank_one("gnina_cnn_affinity", "rank_gnina_aff", ascending=False)
    if "gnina_cnn_score" in out.columns and out["gnina_cnn_score"].notna().any():
        # Computed and exported for display, but excluded from the consensus mean
        # by default so GNINA is not weighted twice against each docking engine.
        _rank_one("gnina_cnn_score", "rank_gnina_score", ascending=False)
        if not include_gnina_score_in_consensus:
            rank_cols.remove("rank_gnina_score")
            scored_cols.remove("gnina_cnn_score")

    # Engines that produced a real score for this molecule, before imputation.
    if scored_cols:
        out["engines_scored_n"] = (
            out[scored_cols].notna().sum(axis=1).astype(int)
        )
    else:
        out["engines_scored_n"] = 0

    if rank_cols:
        # Impute the WORST rank for every active engine that failed on a molecule,
        # so a shrinking denominator can never inflate a candidate's mean rank.
        imputed = out[rank_cols].fillna(worst_rank)
        out["consensus_mean_rank"] = imputed.mean(axis=1).round(2)
        lead_means = out.loc[lead_mask, "consensus_mean_rank"]
        out["consensus_rank"] = 0
        out.loc[lead_mask, "consensus_rank"] = (
            lead_means.rank(ascending=True, method="min").astype(int)
        )
        out["consensus_rank"] = out["consensus_rank"].astype(int)
        if ref_mask.any():
            out["reference_rank"] = 0
            for idx in out.index[ref_mask]:
                rv = out.at[idx, "consensus_mean_rank"]
                out.at[idx, "reference_rank"] = (
                    int((lead_means < rv).sum()) + 1 if pd.notna(rv) else 0
                )
            out["reference_rank"] = out["reference_rank"].astype(int)
    else:
        out["consensus_mean_rank"] = 1.0
        out["consensus_rank"] = np.where(ref_mask, 0, 1).astype(int)

    tie_col = (
        "primary_score"
        if "primary_score" in out.columns and out["primary_score"].notna().any()
        else "vina_kcal"
    )
    sort_cols = ["consensus_mean_rank"] + ([tie_col] if tie_col in out.columns else [])
    return out.sort_values(
        by=sort_cols,
        ascending=[True] * len(sort_cols),
        na_position="last",
    ).reset_index(drop=True)


def _parse_gnina_output(out_txt: str) -> tuple[float | None, float | None]:
    """Parse ``CNNscore`` and ``CNNaffinity`` from Gnina stdout/stderr."""
    m_score = _GNINA_CNN_SCORE_RE.search(out_txt)
    m_aff = _GNINA_CNN_AFF_RE.search(out_txt)
    return (
        round(float(m_score.group(1)), 4) if m_score else None,
        round(float(m_aff.group(1)), 4) if m_aff else None,
    )


def _run_gnina_rescore_one(
    receptor_pdb: Path,
    ligand_sdf: Path,
    *,
    mode: str = "score_only",
    force_cpu: bool = False,
    cpu: int = 4,
) -> tuple[float | None, float | None, bool]:
    """Run Gnina CNN rescoring on canonical SDF pose with automatic ``--no_gpu`` fallback.

    Returns ``(cnn_score, cnn_affinity, used_cpu_fallback)``.
    """
    gnina_bin = shutil.which("gnina")
    if not gnina_bin or not ligand_sdf.is_file():
        return None, None, force_cpu

    base_cmd = [
        gnina_bin,
        "-r",
        str(receptor_pdb),
        "-l",
        str(ligand_sdf),
        "--minimize" if mode == "minimize" else "--score_only",
    ]

    if not force_cpu:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        try:
            proc = subprocess.run(
                base_cmd,
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
            out_txt = (proc.stdout or "") + "\n" + (proc.stderr or "")
            cnn_s, cnn_a = _parse_gnina_output(out_txt)
            if proc.returncode == 0 and (cnn_s is not None or cnn_a is not None):
                return cnn_s, cnn_a, False
            logger.info(
                "Gnina GPU execution failed for %s (rc=%d); retrying with --no_gpu.",
                ligand_sdf.name,
                proc.returncode,
            )
        except Exception as exc:
            logger.info(
                "Gnina GPU raised %s for %s; retrying with --no_gpu.",
                exc,
                ligand_sdf.name,
            )

    # Automatic CPU fallback with explicit --cpu thread count
    cpu_cmd = [*base_cmd, "--no_gpu", "--cpu", str(max(1, int(cpu)))]
    try:
        proc = subprocess.run(
            cpu_cmd,
            capture_output=True,
            text=True,
            timeout=240,
            check=False,
        )
        out_txt = (proc.stdout or "") + "\n" + (proc.stderr or "")
        cnn_s, cnn_a = _parse_gnina_output(out_txt)
        if proc.returncode != 0 and cnn_s is None and cnn_a is None:
            logger.warning(
                "Gnina --no_gpu failed for %s (rc=%d): %s",
                ligand_sdf.name,
                proc.returncode,
                out_txt[-300:],
            )
        return cnn_s, cnn_a, True
    except Exception as exc:
        logger.warning("Gnina --no_gpu rescoring failed for %s: %s", ligand_sdf.name, exc)
        return None, None, True


def _posebusters_worker(args: tuple[str, str, str]) -> dict[str, Any]:
    """Parallel CPU worker running PoseBusters (dock) on one canonical Vina SDF."""
    mol_id, pose_sdf_str, receptor_pdb_str = args
    pose_path = Path(pose_sdf_str)
    rec_path = Path(receptor_pdb_str)
    if not pose_path.is_file() or not rec_path.is_file():
        return {
            "mol_id": mol_id,
            "posebusters_pass": None,
            "pb_checks_passed": 0,
            "pb_checks_total": 0,
            "pb_failed_checks": "missing_files",
        }
    try:
        from posebusters import PoseBusters

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            buster = PoseBusters(config="dock")
            res_df = buster.bust(mol_pred=pose_path, mol_cond=rec_path, full_report=False)
        if res_df is None or res_df.empty:
            return {
                "mol_id": mol_id,
                "posebusters_pass": False,
                "pb_checks_passed": 0,
                "pb_checks_total": 0,
                "pb_failed_checks": "empty_report",
            }
        row = res_df.iloc[0]
        bool_cols = [
            col for col in res_df.columns if isinstance(row[col], (bool, np.bool_))
        ]
        failed = [col for col in bool_cols if not bool(row[col])]
        passed_n = len(bool_cols) - len(failed)
        return {
            "mol_id": mol_id,
            "posebusters_pass": len(failed) == 0 and len(bool_cols) > 0,
            "pb_checks_passed": passed_n,
            "pb_checks_total": len(bool_cols),
            "pb_failed_checks": "; ".join(failed),
        }
    except Exception as exc:
        return {
            "mol_id": mol_id,
            "posebusters_pass": None,
            "pb_checks_passed": 0,
            "pb_checks_total": 0,
            "pb_failed_checks": f"error: {str(exc)[:80]}",
        }


def _round_xyz(coords: Any) -> list[float]:
    return [
        round(float(coords[0]), 3),
        round(float(coords[1]), 3),
        round(float(coords[2]), 3),
    ]


def extract_interactions_3d_rdkit_geometric(
    receptor_pdb: Path,
    ligand_sdf: Path,
) -> tuple[dict[str, set[str]], list[dict[str, Any]]]:
    """Pure-RDKit/NumPy geometric interaction detector with exact 3D atom-pair coords."""
    interactions: dict[str, set[str]] = {}
    contacts_3d: list[dict[str, Any]] = []
    suppl = Chem.SDMolSupplier(str(ligand_sdf), removeHs=True)
    if len(suppl) == 0 or suppl[0] is None:
        return interactions, contacts_3d
    lig = suppl[0]
    lig_conf = lig.GetConformer()

    # Classify ligand heavy atoms
    lig_atoms: list[
        tuple[np.ndarray, int, bool, int]
    ] = []  # (xyz, atomic_num, aromatic, formal_charge)
    for atom in lig.GetAtoms():
        idx = atom.GetIdx()
        pos = lig_conf.GetAtomPosition(idx)
        lig_atoms.append(
            (
                np.array([pos.x, pos.y, pos.z], dtype=float),
                atom.GetAtomicNum(),
                atom.GetIsAromatic(),
                atom.GetFormalCharge(),
            )
        )
    if not lig_atoms:
        return interactions, contacts_3d
    lig_xyz = np.array([a[0] for a in lig_atoms])

    # Parse receptor heavy atoms from PDB
    rec_residues: dict[str, list[tuple[np.ndarray, str, str]]] = {}
    for line in receptor_pdb.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.startswith(("ATOM  ", "HETATM")) or len(line) < 54:
            continue
        atom_name = line[12:16].strip()
        resname = line[17:20].strip()
        chain = line[21:22].strip() or "A"
        resseq = line[22:26].strip()
        elem = (line[76:78].strip() or atom_name[0]).upper()
        if elem == "H":
            continue
        try:
            xyz = np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                dtype=float,
            )
        except ValueError:
            continue
        res_key = f"{resname}{resseq}.{chain}"
        rec_residues.setdefault(res_key, []).append((xyz, elem, atom_name))

    arom_resnames = {"PHE", "TYR", "TRP", "HIS", "HID", "HIE", "HIP"}
    charged_pos = {"LYS", "ARG", "HIP"}
    charged_neg = {"ASP", "GLU"}

    for res_key, r_atoms in rec_residues.items():
        resname = res_key[:3]
        r_xyz = np.array([a[0] for a in r_atoms])
        dmat = np.linalg.norm(r_xyz[:, None, :] - lig_xyz[None, :, :], axis=-1)
        if float(dmat.min()) > 5.2:
            continue

        # Track closest atom pair per interaction type on this residue
        best_pair: dict[str, tuple[float, np.ndarray, np.ndarray]] = {}

        def _record(
            itype: str,
            dist: float,
            l_pos: np.ndarray,
            p_pos: np.ndarray,
            store: dict[str, tuple[float, np.ndarray, np.ndarray]] = best_pair,
        ) -> None:
            prev = store.get(itype)
            if prev is None or dist < prev[0]:
                store[itype] = (dist, l_pos, p_pos)

        for r_i, (r_pos, r_elem, _) in enumerate(r_atoms):
            for l_i, (l_pos, l_z, l_arom, l_chg) in enumerate(lig_atoms):
                dist = float(dmat[r_i, l_i])
                if dist <= 3.5 and r_elem in ("N", "O") and l_z in (7, 8):
                    _record("HBond", dist, l_pos, r_pos)
                if dist <= 4.0 and r_elem == "C" and l_z == 6:
                    _record("Hydrophobic", dist, l_pos, r_pos)
                if dist <= 4.5 and resname in arom_resnames and r_elem == "C" and l_arom:
                    _record("PiStacking", dist, l_pos, r_pos)
                if dist <= 4.0 and l_z in (17, 35, 53) and r_elem in ("O", "N", "S"):
                    _record("HalogenBond", dist, l_pos, r_pos)
                if dist <= 4.5 and (
                    (resname in charged_pos and r_elem == "N" and l_chg < 0)
                    or (resname in charged_neg and r_elem == "O" and l_chg > 0)
                ):
                    _record("SaltBridge", dist, l_pos, r_pos)

        if best_pair:
            interactions[res_key] = set(best_pair.keys())
            for itype, (dist, l_pos, p_pos) in sorted(best_pair.items()):
                contacts_3d.append(
                    {
                        "type": itype,
                        "residue": res_key,
                        "ligand_xyz": _round_xyz(l_pos),
                        "protein_xyz": _round_xyz(p_pos),
                        "distance_angstrom": round(dist, 2),
                    }
                )

    return interactions, contacts_3d


def extract_interactions_rdkit_geometric(
    receptor_pdb: Path,
    ligand_sdf: Path,
) -> dict[str, set[str]]:
    """Pure-RDKit/NumPy geometric interaction detector (guaranteed fallback)."""
    interactions, _ = extract_interactions_3d_rdkit_geometric(receptor_pdb, ligand_sdf)
    return interactions


def extract_interactions_prolif(
    receptor_pdb: Path,
    ligand_sdf: Path,
) -> dict[str, set[str]]:
    """Extract protein–ligand interactions via ProLIF + MDAnalysis."""
    import MDAnalysis as mda
    import prolif as plf

    suppl = Chem.SDMolSupplier(str(ligand_sdf), removeHs=False)
    if len(suppl) == 0 or suppl[0] is None:
        return {}
    rd_lig = suppl[0]
    if rd_lig.GetNumAtoms() == Chem.RemoveHs(rd_lig).GetNumAtoms():
        rd_lig = Chem.AddHs(rd_lig, addCoords=True)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        u = mda.Universe(str(receptor_pdb), guess_bonds=True)
        prot_mol = plf.Molecule.from_mda(u)
        lig_mol = plf.Molecule.from_rdkit(rd_lig)
        fp = plf.Fingerprint(
            [
                "HBDonor",
                "HBAcceptor",
                "Hydrophobic",
                "PiStacking",
                "PiCation",
                "CationPi",
                "Anionic",
                "Cationic",
                "XBAcceptor",
                "XBDonor",
            ]
        )
        fp.run_from_iterable([lig_mol], prot_mol, progress=False)
        df = fp.to_dataframe()

    result: dict[str, set[str]] = {}
    if df.empty:
        return result

    label_map = {
        "HBDonor": "HBond",
        "HBAcceptor": "HBond",
        "Hydrophobic": "Hydrophobic",
        "PiStacking": "PiStacking",
        "PiCation": "PiCation",
        "CationPi": "PiCation",
        "Anionic": "SaltBridge",
        "Cationic": "SaltBridge",
        "XBAcceptor": "HalogenBond",
        "XBDonor": "HalogenBond",
    }
    row = df.iloc[0]
    for col, present in row.items():
        if not bool(present):
            continue
        # MultiIndex columns: (ligand, protein_residue, interaction)
        if isinstance(col, tuple) and len(col) >= 3:
            res_str = str(col[1])
            itype = label_map.get(str(col[2]), str(col[2]))
            result.setdefault(res_str, set()).add(itype)
    return result


def extract_interactions_3d_plip(
    receptor_pdb: Path,
    ligand_sdf: Path,
    tmp_complex_pdb: Path,
) -> tuple[dict[str, set[str]], list[dict[str, Any]]]:
    """Extract interactions + exact 3D atom/ring coordinates via PLIP."""
    from plip.structure.preparation import PDBComplex  # type: ignore[import-not-found]

    write_complex_pdb(receptor_pdb, ligand_sdf, tmp_complex_pdb)
    mol_cpx = PDBComplex()
    mol_cpx.load_pdb(str(tmp_complex_pdb))
    mol_cpx.analyze()

    result: dict[str, set[str]] = {}
    contacts_3d: list[dict[str, Any]] = []
    seen_hydro: dict[str, dict[str, Any]] = {}

    for _bsid, inter in mol_cpx.interaction_sets.items():
        for hb in list(inter.hbonds_pdon) + list(inter.hbonds_ldon):
            res_key = f"{hb.restype}{hb.resnr}.{hb.reschain}"
            result.setdefault(res_key, set()).add("HBond")
            p_xyz = hb.d.coords if hb.protisdon else hb.a.coords
            l_xyz = hb.a.coords if hb.protisdon else hb.d.coords
            contacts_3d.append(
                {
                    "type": "HBond",
                    "residue": res_key,
                    "ligand_xyz": _round_xyz(l_xyz),
                    "protein_xyz": _round_xyz(p_xyz),
                    "distance_angstrom": round(float(hb.distance_ad), 2),
                }
            )
        for hc in inter.hydrophobic_contacts:
            res_key = f"{hc.restype}{hc.resnr}.{hc.reschain}"
            result.setdefault(res_key, set()).add("Hydrophobic")
            dist = round(float(hc.distance), 2)
            prev = seen_hydro.get(res_key)
            if prev is None or dist < prev["distance_angstrom"]:
                seen_hydro[res_key] = {
                    "type": "Hydrophobic",
                    "residue": res_key,
                    "ligand_xyz": _round_xyz(hc.ligatom.coords),
                    "protein_xyz": _round_xyz(hc.bsatom.coords),
                    "distance_angstrom": dist,
                }
        for ps in inter.pistacking:
            res_key = f"{ps.restype}{ps.resnr}.{ps.reschain}"
            result.setdefault(res_key, set()).add("PiStacking")
            contacts_3d.append(
                {
                    "type": "PiStacking",
                    "residue": res_key,
                    "ligand_xyz": _round_xyz(ps.ligandring.center),
                    "protein_xyz": _round_xyz(ps.proteinring.center),
                    "distance_angstrom": round(float(ps.distance), 2),
                }
            )
        for pc in list(inter.pication_laro) + list(inter.pication_paro):
            res_key = f"{pc.restype}{pc.resnr}.{pc.reschain}"
            result.setdefault(res_key, set()).add("PiCation")
            p_xyz = pc.charge.center if pc.protcharged else pc.ring.center
            l_xyz = pc.ring.center if pc.protcharged else pc.charge.center
            contacts_3d.append(
                {
                    "type": "PiCation",
                    "residue": res_key,
                    "ligand_xyz": _round_xyz(l_xyz),
                    "protein_xyz": _round_xyz(p_xyz),
                    "distance_angstrom": round(float(pc.distance), 2),
                }
            )
        for sb in list(inter.saltbridge_lneg) + list(inter.saltbridge_pneg):
            res_key = f"{sb.restype}{sb.resnr}.{sb.reschain}"
            result.setdefault(res_key, set()).add("SaltBridge")
            p_xyz = sb.positive.center if sb.protispos else sb.negative.center
            l_xyz = sb.negative.center if sb.protispos else sb.positive.center
            contacts_3d.append(
                {
                    "type": "SaltBridge",
                    "residue": res_key,
                    "ligand_xyz": _round_xyz(l_xyz),
                    "protein_xyz": _round_xyz(p_xyz),
                    "distance_angstrom": round(float(sb.distance), 2),
                }
            )
        for xb in inter.halogen_bonds:
            res_key = f"{xb.restype}{xb.resnr}.{xb.reschain}"
            result.setdefault(res_key, set()).add("HalogenBond")
            contacts_3d.append(
                {
                    "type": "HalogenBond",
                    "residue": res_key,
                    "ligand_xyz": _round_xyz(xb.don.coords),
                    "protein_xyz": _round_xyz(xb.acc.coords),
                    "distance_angstrom": round(float(xb.distance), 2),
                }
            )

    contacts_3d.extend(seen_hydro.values())
    return result, contacts_3d


def extract_interactions_plip(
    receptor_pdb: Path,
    ligand_sdf: Path,
    tmp_complex_pdb: Path,
) -> dict[str, set[str]]:
    """Extract interactions via PLIP if installed."""
    res, _ = extract_interactions_3d_plip(receptor_pdb, ligand_sdf, tmp_complex_pdb)
    return res


def profile_ligand_interactions_3d(
    receptor_pdb: Path,
    ligand_sdf: Path,
    *,
    backend: str = "auto",
    scratch_dir: Path | None = None,
) -> tuple[dict[str, set[str]], list[dict[str, Any]], str]:
    """Profile interactions + exact 3D coordinates with automatic fallback."""
    order = ["plip", "prolif", "rdkit"] if backend == "auto" else [backend, "rdkit"]
    for choice in order:
        if choice == "plip":
            try:
                tmp_cpx = (
                    scratch_dir or ligand_sdf.parent
                ) / f"_plip_{ligand_sdf.stem}.pdb"
                res, c3d = extract_interactions_3d_plip(receptor_pdb, ligand_sdf, tmp_cpx)
                tmp_cpx.unlink(missing_ok=True)
                if res:
                    return res, c3d, "plip"
            except Exception as exc:
                logger.debug("PLIP interaction profiling unavailable/failed: %s", exc)
        elif choice == "prolif":
            try:
                res = extract_interactions_prolif(receptor_pdb, ligand_sdf)
                if res:
                    _, geo_3d = extract_interactions_3d_rdkit_geometric(
                        receptor_pdb, ligand_sdf
                    )
                    filtered_3d = [c for c in geo_3d if c["residue"] in res] or geo_3d
                    return res, filtered_3d, "prolif"
            except Exception as exc:
                logger.debug(
                    "ProLIF interaction profiling failed (%s); trying fallback", exc
                )
        elif choice == "rdkit":
            res, c3d = extract_interactions_3d_rdkit_geometric(receptor_pdb, ligand_sdf)
            return res, c3d, "rdkit_geometric"
    return {}, [], "none"


def profile_ligand_interactions(
    receptor_pdb: Path,
    ligand_sdf: Path,
    *,
    backend: str = "auto",
    scratch_dir: Path | None = None,
) -> tuple[dict[str, set[str]], str]:
    """Profile protein–ligand interactions with automatic backend selection & fallback."""
    res, _, bname = profile_ligand_interactions_3d(
        receptor_pdb, ligand_sdf, backend=backend, scratch_dir=scratch_dir
    )
    return res, bname


def write_complex_pdb(
    receptor_pdb: Path,
    ligand_sdf: Path,
    out_complex_pdb: Path,
    *,
    out_ligand_pdb: Path | None = None,
) -> Path:
    """Merge clean receptor PDB and canonical ligand SDF into a complex PDB."""
    suppl = Chem.SDMolSupplier(str(ligand_sdf), removeHs=False)
    if len(suppl) == 0 or suppl[0] is None:
        raise ValueError(f"Could not read ligand pose SDF: {ligand_sdf}")
    mol = suppl[0]

    # Set clean PDB residue metadata (LIG, chain L, resnum 1)
    for atom in mol.GetAtoms():
        info = Chem.AtomPDBResidueInfo()
        info.SetName(f" {atom.GetSymbol():<3s}"[:4])
        info.SetResidueName("LIG")
        info.SetChainId("L")
        info.SetResidueNumber(1)
        info.SetIsHeteroAtom(True)
        atom.SetMonomerInfo(info)

    lig_pdb_block = Chem.MolToPDBBlock(mol)
    lig_lines = [
        ln
        for ln in lig_pdb_block.splitlines()
        if ln.startswith(("HETATM", "ATOM  ", "CONECT"))
    ]
    if out_ligand_pdb is not None:
        out_ligand_pdb.parent.mkdir(parents=True, exist_ok=True)
        out_ligand_pdb.write_text("\n".join(lig_lines) + "\nEND\n", encoding="utf-8")

    rec_lines = [
        ln
        for ln in receptor_pdb.read_text(encoding="utf-8", errors="ignore").splitlines()
        if not ln.startswith("END")
    ]
    out_complex_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_complex_pdb.write_text(
        "\n".join(rec_lines) + "\nTER\n" + "\n".join(lig_lines) + "\nEND\n",
        encoding="utf-8",
    )
    return out_complex_pdb


def generate_pymol_script(
    script_path: Path,
    receptor_pdb: Path,
    ref_sdf: Path | None,
    lead_entries: list[tuple[str, Path]],
) -> Path:
    """Write publication-styled PyMOL script (``visualize_top_leads.pml``)."""
    base = script_path.parent

    def _rel(p: Path) -> str:
        return os.path.relpath(p.resolve(), base.resolve())

    lines = [
        "# RxnForge — Publication 3D Visualization Script",
        "reinitialize",
        "bg_color white",
        "set ray_opaque_background, on",
        "set antialias, 2",
        "set ray_shadows, 0",
        "set stick_radius, 0.16",
        "set dash_gap, 0.25",
        "set dash_width, 2.2",
        "set cartoon_fancy_helices, 1",
        "set cartoon_transparency, 0.15",
        "",
        f"load {_rel(receptor_pdb)}, receptor",
        "hide everything, receptor",
        "show cartoon, receptor",
        "color gray85, receptor",
        "show surface, receptor",
        "set transparency, 0.78, receptor",
        "color white, receptor and elem C",
        "",
    ]

    if ref_sdf and ref_sdf.is_file():
        lines.extend(
            [
                f"load {_rel(ref_sdf)}, ref_ligand",
                "show sticks, ref_ligand",
                "util.cbag ref_ligand",
                "color slate, ref_ligand and elem C",
                "select pocket_ref, byres (receptor within 5.0 of ref_ligand)",
                "show sticks, pocket_ref and not hydro",
                "color gray65, pocket_ref and elem C",
                "distance hbonds_ref, ref_ligand, receptor, mode=2, cutoff=3.5",
                "color gray40, hbonds_ref",
                "hide labels, hbonds_ref",
                "",
            ]
        )

    lead_names: list[str] = []
    for idx, (lead_id, sdf_path) in enumerate(lead_entries):
        color = _PYMOL_LEAD_COLORS[idx % len(_PYMOL_LEAD_COLORS)]
        obj = f"lead_{idx + 1}_{lead_id}"
        lead_names.append(obj)
        lines.extend(
            [
                f"load {_rel(sdf_path)}, {obj}",
                f"show sticks, {obj}",
                f"util.cbac {obj}",
                f"color {color}, {obj} and elem C",
                f"select pocket_{obj}, byres (receptor within 5.0 of {obj})",
                f"show sticks, pocket_{obj} and not hydro",
                f"color gray70, pocket_{obj} and elem C",
                f"distance hbonds_{obj}, {obj}, receptor, mode=2, cutoff=3.5",
                f"color yelloworange, hbonds_{obj}",
                f"hide labels, hbonds_{obj}",
                "",
            ]
        )

    focus_target = (
        lead_names[0] if lead_names else ("ref_ligand" if ref_sdf else "receptor")
    )
    lines.extend(
        [
            f"zoom {focus_target}, 8",
            "scene scene_overview, store",
            "",
        ]
    )

    if ref_sdf and ref_sdf.is_file():
        disable_leads = "\n".join(f"disable {n} hbonds_{n}" for n in lead_names)
        lines.extend(
            [
                disable_leads,
                "enable ref_ligand hbonds_ref",
                "zoom ref_ligand, 6",
                "scene scene_reference, store",
                "",
            ]
        )

    for idx, obj in enumerate(lead_names, start=1):
        others = [n for n in lead_names if n != obj]
        lines.append(f"enable {obj} hbonds_{obj}")
        for o in others:
            lines.append(f"disable {o} hbonds_{o}")
        lines.extend(
            [
                f"zoom {obj}, 6",
                f"scene scene_lead_{idx}, store",
                "",
            ]
        )

    lines.extend(
        [
            "scene scene_overview, recall",
            "# Uncomment below to render publication 300-DPI figures:",
            "# ray 2400, 1800",
            "# png overview_leads.png, dpi=300",
        ]
    )
    script_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return script_path


def generate_final_report(
    report_path: Path,
    config: StudioConfig,
    state: PipelineState,
    consensus_df: pd.DataFrame,
    interaction_df: pd.DataFrame,
    interaction_backend: str,
    lead_records: list[dict[str, Any]],
) -> Path:
    """Write comprehensive publication-ready ``final_report.md``."""
    hw = detect_hardware()
    s1 = state.get_stage(1).artifacts
    s2 = state.get_stage(2).artifacts
    s3 = state.get_stage(3).artifacts
    s4 = state.get_stage(4).artifacts
    val = s1.get("validation", {})
    specs = s2.get("specs", {})

    chains_str = ", ".join(config.stage1.selected_chains)
    uniprot_str = s1.get("uniprot_id") or "N/A"
    ph_policy = (
        f"pH {config.ligand_ph} (consistent across Stages 1, 3, 5)"
        if config.protonate_ligands
        else "Neutral SMILES"
    )
    tpl_name = specs.get("template_set", config.stage2.template_set)
    rxn_n = specs.get("reaction_rules_total", "N/A")
    src_bb = specs.get("source_building_blocks", config.stage2.block_smi_path)
    ret_bb = specs.get("retained_block_count", "N/A")
    tot_bb = specs.get("source_block_count", "N/A")
    syn_libs = specs.get("synthon_library_count", "N/A")
    syn_tot = specs.get("total_oriented_synthons", "N/A")
    s3_cfg = config.stage3
    s5_cfg = config.stage5

    prim_eid = normalize_engine_id(
        val.get("primary_engine") or config.docking.primary_engine
    )
    prim_adapter = get_docking_engine(prim_eid)
    prim_unit = (
        f" {prim_adapter.score_unit}" if prim_adapter.score_unit == "kcal/mol" else ""
    )
    ref_redock_sc = (
        val.get("redock_primary_score")
        if val.get("redock_primary_score") is not None
        else val.get("redock_vina_kcal")
    )
    exec_eids = config.resolved_stage5_engines()
    exec_names = ", ".join(get_docking_engine(e).display_name for e in exec_eids)

    lines = [
        f"# RxnForge De Novo Drug Design Report — `{config.stage1.pdb_id}`",
        "",
        f"*Generated UTC: {datetime.now(timezone.utc).isoformat(timespec='seconds')}*",
        "",
        "## 1. Executive Summary & Compute Environment",
        "",
        f"- **Target PDB / UniProt**: `{config.stage1.pdb_id}` / `{uniprot_str}` "
        f"(Chains: `{chains_str}`)",
        f"- **Primary Docking Engine**: `{prim_adapter.display_name}` "
        f"({prim_adapter.scoring_name})",
        f"- **Stage 5 Consensus Engines**: `{exec_names}`",
        f"- **Reference Ligand**: `{val.get('ref_ligand') or 'Apo'}` | "
        f"Redocking RMSD: **`{val.get('rmsd_angstrom')} Å`** (`{val.get('status')}`) | "
        f"Redock {prim_adapter.short_label}: **`{ref_redock_sc}{prim_unit}`**",
        f"- **Ligand Protonation Policy**: `{ph_policy}`",
        f"- **Hardware**: {hw.cpu_cores} CPU cores, {hw.ram_total_gb:.1f} GiB RAM, "
        f"GPU: `{hw.gpu_name or 'CPU'}` ({hw.gpu_vram_total_mb} MiB VRAM)",
        "",
        "## 2. Stage 2 — Synthesis Chemical Space Specifications (Methods)",
        "",
        "| Parameter | Value |",
        "|---|---|",
        f"| Template Set | `{tpl_name}` ({rxn_n} reaction rules) |",
        f"| Building-Block Catalog | `{src_bb}` |",
        f"| Retained / Source Blocks | {ret_bb} / {tot_bb} |",
        f"| Synthon Libraries / Total Oriented Synthons | {syn_libs} / {syn_tot} |",
        f"| Max Reaction Steps / Max Synthons | "
        f"{config.stage2.max_reactions} / {config.stage2.max_synthons} |",
        f"| Environment SHA-256 | `{str(specs.get('content_sha256', ''))[:16]}` |",
        "",
        "## 3. Stage 3 — GFlowNet Training Convergence",
        "",
        f"- **Training Setup**: {s3_cfg.num_steps} steps × {s3_cfg.batch_size} online "
        f"batch, Oracle: `{prim_adapter.display_name}` (`{s3_cfg.search_mode}`), "
        f"objectives: Docking (w={s3_cfg.docking_weight:.2f}, range "
        f"`[{s3_cfg.vina_min_kcal}, {s3_cfg.vina_max_kcal}]`) + QED "
        f"(w={s3_cfg.qed_weight:.2f}), native `max_atoms={s3_cfg.max_heavy_atoms}`.",
        f"- **Convergence Figures**: `{s3.get('convergence_png', '')}` and "
        f"`{s3.get('convergence_pdf', '')}`",
        "",
        "## 4. Stage 4 — Virtual Screening Funnel Attrition",
        "",
    ]

    funnel_md_path = s4.get("funnel_md")
    if funnel_md_path and Path(funnel_md_path).is_file():
        lines.append(Path(funnel_md_path).read_text(encoding="utf-8").strip())
    res_chembl = s4.get("resolved_chembl_targets") or []
    known_n_s4 = int(s4.get("known_actives_count") or 0)
    if res_chembl or s4.get("chembl_target_id"):
        if res_chembl:
            t_desc = ", ".join(
                f"`{t['chembl_id']}` ({t.get('pref_name') or t.get('organism')})"
                for t in res_chembl
                if isinstance(t, dict) and t.get("chembl_id")
            )
        else:
            t_desc = f"`{s4.get('chembl_target_id')}`"
        src_s4 = s4.get("novelty_resolution_source") or "auto"
        lines.append("")
        lines.append(
            f"- **ChEMBL Novelty Reference** (`{src_s4}`): {t_desc} — "
            f"**{known_n_s4:,}** unique known actives "
            f"(pChEMBL >= {config.stage4.chembl_min_pchembl:.1f})"
        )
    az_sum = s4.get("aizynth_summary") or {}
    if az_sum.get("evaluated"):
        lines.append("")
        lines.append(
            f"- **AiZynthFinder Independent Route Audit**: "
            f"**{az_sum['solved']}/{az_sum['evaluated']}** solved "
            f"({az_sum['solve_rate_pct']:.1f}%) using `{az_sum.get('config_path', '')}`"
        )
    lines.append("")

    lines.extend(
        [
            "## 5. Stage 5 — High-Precision Consensus Re-Docking & PoseBusters QC",
            "",
            "*Canonical pose for PoseBusters, interaction profiling, and MD/DFT "
            f"export: **Top {prim_adapter.display_name} pose (mode 1)** "
            f"(`search_mode={s5_cfg.redock_search_mode}`, "
            f"`num_modes={s5_cfg.redock_num_modes}`).*",
            "",
        ]
    )

    has_vina = bool(
        "vina_kcal" in consensus_df.columns and consensus_df["vina_kcal"].notna().any()
    )
    has_primary = bool(
        "primary_score" in consensus_df.columns
        and consensus_df["primary_score"].notna().any()
    )
    has_le = bool(
        "vina_le" in consensus_df.columns and consensus_df["vina_le"].notna().any()
    )
    cols: list[tuple[str, str]] = [
        ("consensus_rank", "Rank"),
        ("mol_id", "ID"),
    ]
    if prim_eid == "unidock_vina" and has_vina:
        cols.extend([("vina_kcal", "Vina"), ("delta_vina_vs_ref", "ΔRef")])
        if has_le:
            cols.append(("vina_le", "LE"))
    elif has_primary:
        cols.extend(
            [
                ("primary_score", prim_adapter.short_label),
                ("delta_primary_vs_ref", "ΔRef"),
            ]
        )
        if has_le and not has_vina:
            cols.append(("vina_le", "LE"))
    elif has_vina:
        cols.extend([("vina_kcal", "Vina"), ("delta_vina_vs_ref", "ΔRef")])
        if has_le:
            cols.append(("vina_le", "LE"))

    if has_vina and prim_eid != "unidock_vina":
        cols.append(("vina_kcal", "Vina"))
        if has_le:
            cols.append(("vina_le", "LE(Vina)"))
    if (
        prim_eid != "unidock_vinardo"
        and "vinardo_kcal" in consensus_df.columns
        and consensus_df["vinardo_kcal"].notna().any()
    ):
        cols.append(("vinardo_kcal", "Vinardo"))
    if (
        prim_eid != "unidock_ad4"
        and "unidock_ad4_score" in consensus_df.columns
        and consensus_df["unidock_ad4_score"].notna().any()
    ):
        cols.append(("unidock_ad4_score", "AD4"))
    if (
        prim_eid != "plants_chemplp"
        and "plants_chemplp_score" in consensus_df.columns
        and consensus_df["plants_chemplp_score"].notna().any()
    ):
        cols.append(("plants_chemplp_score", "PLANTS"))
    if (
        prim_eid != "openeye_fred"
        and "openeye_fred_score" in consensus_df.columns
        and consensus_df["openeye_fred_score"].notna().any()
    ):
        cols.append(("openeye_fred_score", "FRED"))
    cols.append(("vina_vinardo_rmsd_A", "PoseRMSD(Å)"))
    if (
        "gnina_cnn_score" in consensus_df.columns
        and consensus_df["gnina_cnn_score"].notna().any()
    ):
        cols.extend([("gnina_cnn_score", "CNNscore"), ("gnina_cnn_affinity", "CNNaff")])
    cols.extend(
        [
            ("posebusters_pass", "PoseBusters"),
            ("qed", "QED"),
            ("max_tanimoto_known", "MaxSim"),
            ("route_steps", "Steps"),
        ]
    )

    header = "| " + " | ".join(h for _, h in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines.extend([header, sep])
    for _, row in consensus_df.iterrows():
        row_is_ref = bool(row.get("is_reference", False))
        vals = []
        for col_key, _ in cols:
            v = row.get(col_key)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                vals.append("—")
            elif isinstance(v, bool):
                vals.append("PASS" if v else "FAIL")
            elif col_key in ("delta_vina_vs_ref", "delta_primary_vs_ref"):
                vals.append(f"{float(v):+.2f}")
            elif col_key == "consensus_rank" and row_is_ref:
                # Excluded from the ranking population (consensus_rank == 0).
                vals.append("REF")
            elif col_key in ("consensus_rank", "route_steps"):
                vals.append(str(int(round(float(v)))))
            elif isinstance(v, float):
                vals.append(f"{v:.2f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    lines.append("")

    ib_low = str(interaction_backend or "").strip().lower()
    ib_lbl = (
        "PLIP"
        if ib_low == "plip"
        else "ProLIF"
        if ib_low == "prolif"
        else "RDKit"
        if ib_low in ("rdkit", "rdkit_geometric", "geometric")
        else interaction_backend
    )
    lines.extend(
        [
            f"## 6. Protein–Ligand Interaction Matrix ({ib_lbl})",
            "",
        ]
    )
    if not interaction_df.empty:
        ic = list(interaction_df.columns)
        lines.append("| " + " | ".join(str(c) for c in ic) + " |")
        lines.append("| " + " | ".join("---" for _ in ic) + " |")
        for _, r in interaction_df.iterrows():
            lines.append(
                "| " + " | ".join(str(r[c]) if pd.notna(r[c]) else "—" for c in ic) + " |"
            )
    else:
        lines.append("_No interactions detected._")
    lines.append("")

    lines.extend(
        [
            "## 7. Top Selected Leads & Synthesis Routes",
            "",
        ]
    )
    for idx, lead in enumerate(lead_records, start=1):
        v_s = lead.get("vina_kcal")
        vdo_s = lead.get("vinardo_kcal")
        rmsd_s = lead.get("vina_vinardo_rmsd_A")
        rec_pct = lead.get("ref_interaction_recovery_pct", "N/A")
        r_steps = lead.get("route_steps")
        if r_steps is not None and not (
            isinstance(r_steps, float) and math.isnan(r_steps)
        ):
            n_st = int(round(float(r_steps)))
            step_str = f"{n_st} step" if n_st == 1 else f"{n_st} steps"
        else:
            step_str = "N/A"
        rxns = lead.get("reactions", "N/A")
        lines.extend(
            [
                f"### Lead {idx}: `{lead['mol_id']}`",
                f"- **SMILES**: `{lead['canon_smiles']}`",
                f"- **Vina / Vinardo / Pose Consensus RMSD**: `{v_s}` kcal/mol / "
                f"`{vdo_s}` kcal/mol / `{rmsd_s}` Å",
                f"- **QED / MW / cLogP / SA / PoseBusters**: `{lead.get('qed')}` / "
                f"`{lead.get('mw')}` Da / `{lead.get('clogp')}` / "
                f"`{lead.get('sa_score')}` / `{lead.get('posebusters_pass')}`",
                f"- **Reference Contact Recovery**: `{rec_pct}%`",
                f"- **Synthesis Route ({step_str})**: `{rxns}`",
                f"- **Building Blocks**: `{lead.get('building_block_ids', 'N/A')}`",
                f"- **MD/DFT Complex PDB**: `{lead.get('complex_pdb', '')}`",
                f"- **2D Route Diagram**: `{lead.get('route_diagram_png', '')}`",
                "",
            ]
        )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def _clean_json_val(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if math.isnan(float(v)) else float(v)
    return v


def _rel_or_str(path: Path | None, root: Path) -> str:
    if path is None or not path.exists():
        return ""
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def write_pose_catalog(
    *,
    project_dir: Path,
    config: StudioConfig,
    consensus_df: pd.DataFrame,
    receptor_clean_pdb: Path,
    ref_crystal_sdf: Path | None,
    ref_mol_id: str | None,
    box_center: list[float],
    box_size: list[float],
    interaction_backend: str,
    vina_modes_meta: dict[str, list[dict[str, Any]]],
    vinardo_modes_meta: dict[str, list[dict[str, Any]]],
    vina_modes_sdf_map: dict[str, Path],
    vinardo_modes_sdf_map: dict[str, Path],
    interaction_profiles: dict[str, dict[str, set[str]]],
    recovery_by_id: dict[str, float | None],
    interactions_3d_by_id: dict[str, list[dict[str, Any]]] | None = None,
    engine_modes_meta: dict[str, dict[str, list[dict[str, Any]]]] | None = None,
    engine_modes_sdf_map: dict[str, dict[str, Path]] | None = None,
    executed_engines: list[str] | None = None,
    primary_engine: str | None = None,
) -> Path:
    """Write ``stage5_redock/pose_catalog.json`` indexing all hits, engines & contacts."""
    pdir = project_dir.resolve()
    out_path = pdir / "stage5_redock" / "pose_catalog.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    primary_eid = normalize_engine_id(primary_engine or config.docking.primary_engine)
    eng_modes_all: dict[str, dict[str, list[dict[str, Any]]]] = {
        normalize_engine_id(k): v for k, v in (engine_modes_meta or {}).items()
    }
    eng_sdfs_all: dict[str, dict[str, Path]] = {
        normalize_engine_id(k): v for k, v in (engine_modes_sdf_map or {}).items()
    }
    if vina_modes_meta and "unidock_vina" not in eng_modes_all:
        eng_modes_all["unidock_vina"] = vina_modes_meta
    if vinardo_modes_meta and "unidock_vinardo" not in eng_modes_all:
        eng_modes_all["unidock_vinardo"] = vinardo_modes_meta
    if vina_modes_sdf_map and "unidock_vina" not in eng_sdfs_all:
        eng_sdfs_all["unidock_vina"] = vina_modes_sdf_map
    if vinardo_modes_sdf_map and "unidock_vinardo" not in eng_sdfs_all:
        eng_sdfs_all["unidock_vinardo"] = vinardo_modes_sdf_map

    avail_ids: list[str] = []
    for eid in executed_engines or list(eng_modes_all.keys()):
        ceid = normalize_engine_id(eid)
        if ceid not in avail_ids and (eng_modes_all.get(ceid) or eng_sdfs_all.get(ceid)):
            avail_ids.append(ceid)
    if not avail_ids:
        avail_ids = [primary_eid]

    available_engines_meta = []
    for eid in avail_ids:
        ad = get_docking_engine(eid)
        available_engines_meta.append(
            {
                "id": eid,
                "engine_id": eid,
                "legacy_key": LEGACY_SHORT_KEY.get(eid, eid),
                "label": ad.display_name,
                "short_label": ad.short_label,
                "scoring_name": ad.scoring_name,
                "unit": ad.score_unit,
                "uses_gpu": ad.uses_gpu,
            }
        )

    ref_res_set = (
        set(interaction_profiles.get(ref_mol_id, {}).keys()) if ref_mol_id else set()
    )
    i3d_map = interactions_3d_by_id or {}

    score_col_map = {
        "unidock_vina": "vina_kcal",
        "unidock_vinardo": "vinardo_kcal",
        "unidock_ad4": "unidock_ad4_score",
        "plants_chemplp": "plants_chemplp_score",
        "openeye_fred": "openeye_fred_score",
    }

    entries: list[dict[str, Any]] = []
    for _, row in consensus_df.iterrows():
        mid = str(row["mol_id"])
        inter_raw = interaction_profiles.get(mid, {})
        inter_sorted = {res: sorted(types) for res, types in sorted(inter_raw.items())}
        raw_3d = i3d_map.get(mid, [])
        tagged_3d = [
            {
                **c,
                "shared_with_ref": bool(c.get("residue") in ref_res_set),
            }
            for c in raw_3d
        ]
        route_svg = pdir / "stage4_filter" / "routes" / f"{mid}_route.svg"
        route_png = pdir / "stage4_filter" / "routes" / f"{mid}_route.png"

        per_eng_scores: dict[str, Any] = {}
        per_eng_rmsds: dict[str, Any] = {}
        per_eng_modes: dict[str, list[dict[str, Any]]] = {}
        per_eng_sdfs: dict[str, str] = {}
        for eid in avail_ids:
            sc_col = score_col_map.get(eid, f"{eid}_score")
            val = _clean_json_val(row.get(sc_col))
            if val is None and eid == primary_eid:
                val = _clean_json_val(row.get("primary_score"))
            per_eng_scores[eid] = val
            rmsd_val = _clean_json_val(row.get(f"{eid}_rmsd_to_primary_A"))
            if rmsd_val is None and eid == "unidock_vinardo":
                rmsd_val = _clean_json_val(row.get("vina_vinardo_rmsd_A"))
            per_eng_rmsds[eid] = rmsd_val
            per_eng_modes[eid] = eng_modes_all.get(eid, {}).get(mid, [])
            per_eng_sdfs[eid] = _rel_or_str(eng_sdfs_all.get(eid, {}).get(mid), pdir)

        primary_score_val = _clean_json_val(row.get("primary_score"))
        if primary_score_val is None:
            primary_score_val = per_eng_scores.get(primary_eid)
        if primary_score_val is None:
            primary_score_val = _clean_json_val(row.get("vina_kcal"))

        entry: dict[str, Any] = {
            "mol_id": mid,
            "is_reference": bool(row.get("is_reference", False)),
            "consensus_rank": _clean_json_val(row.get("consensus_rank")),
            "consensus_mean_rank": _clean_json_val(row.get("consensus_mean_rank")),
            "canon_smiles": str(row.get("canon_smiles") or ""),
            "primary_engine": primary_eid,
            "primary_score": primary_score_val,
            "delta_primary_vs_ref": _clean_json_val(
                row.get("delta_primary_vs_ref")
                if row.get("delta_primary_vs_ref") is not None
                else row.get("delta_vina_vs_ref")
            ),
            "vina_kcal": _clean_json_val(row.get("vina_kcal")),
            "delta_vina_vs_ref": _clean_json_val(row.get("delta_vina_vs_ref")),
            "vina_le": _clean_json_val(row.get("vina_le")),
            "vinardo_kcal": _clean_json_val(row.get("vinardo_kcal")),
            "delta_vinardo_vs_ref": _clean_json_val(row.get("delta_vinardo_vs_ref")),
            "vina_vinardo_rmsd_A": _clean_json_val(row.get("vina_vinardo_rmsd_A")),
            "unidock_ad4_score": _clean_json_val(row.get("unidock_ad4_score")),
            "plants_chemplp_score": _clean_json_val(row.get("plants_chemplp_score")),
            "openeye_fred_score": _clean_json_val(row.get("openeye_fred_score")),
            "gnina_cnn_score": _clean_json_val(row.get("gnina_cnn_score")),
            "gnina_cnn_affinity": _clean_json_val(row.get("gnina_cnn_affinity")),
            "posebusters_pass": _clean_json_val(row.get("posebusters_pass")),
            "pb_checks_passed": _clean_json_val(row.get("pb_checks_passed")),
            "pb_checks_total": _clean_json_val(row.get("pb_checks_total")),
            "pb_failed_checks": str(row.get("pb_failed_checks") or ""),
            "qed": _clean_json_val(row.get("qed")),
            "mw": _clean_json_val(row.get("mw")),
            "clogp": _clean_json_val(row.get("clogp")),
            "sa_score": _clean_json_val(row.get("sa_score")),
            "esol_logs": _clean_json_val(row.get("esol_logs")),
            "max_tanimoto_known": _clean_json_val(row.get("max_tanimoto_known")),
            "nearest_known_id": str(row.get("nearest_known_id") or ""),
            "aizynth_solved": _clean_json_val(row.get("aizynth_solved")),
            "aizynth_steps": _clean_json_val(row.get("aizynth_steps")),
            "aizynth_score": _clean_json_val(row.get("aizynth_score")),
            "route_steps": _clean_json_val(row.get("route_steps")),
            "reactions": str(row.get("reactions") or ""),
            "building_block_ids": str(row.get("building_block_ids") or ""),
            "route_diagram_svg": _rel_or_str(route_svg, pdir),
            "route_diagram_png": _rel_or_str(route_png, pdir),
            "vina_modes_sdf": _rel_or_str(
                eng_sdfs_all.get("unidock_vina", {}).get(mid), pdir
            ),
            "vinardo_modes_sdf": _rel_or_str(
                eng_sdfs_all.get("unidock_vinardo", {}).get(mid), pdir
            ),
            "vina_modes": eng_modes_all.get("unidock_vina", {}).get(mid, []),
            "vinardo_modes": eng_modes_all.get("unidock_vinardo", {}).get(mid, []),
            "engine_scores": per_eng_scores,
            "engine_rmsd_to_primary": per_eng_rmsds,
            "engine_modes": per_eng_modes,
            "engine_modes_sdf": per_eng_sdfs,
            "interactions": inter_sorted,
            "interactions_3d": tagged_3d,
            "ref_interaction_recovery_pct": recovery_by_id.get(mid),
        }
        entries.append(entry)

    payload = {
        "schema_version": "1.2",
        "pdb_id": config.stage1.pdb_id,
        "uniprot_id": config.stage1.uniprot_id,
        "primary_engine": primary_eid,
        "available_engines": available_engines_meta,
        "receptor_pdb": _rel_or_str(receptor_clean_pdb, pdir),
        "ref_crystal_sdf": _rel_or_str(ref_crystal_sdf, pdir),
        "ref_mol_id": ref_mol_id,
        "box_center": box_center,
        "box_size": box_size,
        "interaction_backend": interaction_backend,
        "entries": entries,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path


def ensure_pose_catalog(
    project_dir: str | Path,
    *,
    force_refresh: bool = False,
) -> Path:
    """Return ``pose_catalog.json``, backfilling modes or 3D contacts if missing."""
    pdir = Path(project_dir).resolve()
    stage5_dir = pdir / "stage5_redock"
    catalog_path = stage5_dir / "pose_catalog.json"
    if catalog_path.is_file() and not force_refresh:
        try:
            existing = json.loads(catalog_path.read_text(encoding="utf-8"))
            entries = existing.get("entries") or []
            if entries and all("interactions_3d" in e for e in entries):
                return catalog_path
        except Exception:
            pass

    consensus_csv = stage5_dir / "consensus_docking.csv"
    if not consensus_csv.is_file():
        raise FileNotFoundError(
            f"Stage 5 consensus_docking.csv not found in {stage5_dir}"
        )

    cfg_path = pdir / "run_config.yaml"
    config = (
        StudioConfig.load_yaml(cfg_path)
        if cfg_path.is_file()
        else StudioConfig.with_hardware_defaults(project_dir=pdir)
    )
    state = PipelineState.load(pdir)
    s1_art = state.get_stage(1).artifacts

    rec_pdb = Path(
        s1_art.get("receptor_clean_pdb") or pdir / "stage1_target" / "receptor_clean.pdb"
    )
    ref_sdf_raw = s1_art.get("ref_ligand_crystal_sdf")
    ref_sdf = (
        Path(ref_sdf_raw)
        if ref_sdf_raw
        else pdir / "stage1_target" / "ref_ligand_crystal.sdf"
    )
    if not ref_sdf.is_file():
        ref_sdf = None

    box_center = s1_art.get("box_center") or config.stage1.box_center or [0.0, 0.0, 0.0]
    box_size = s1_art.get("box_size") or config.stage1.box_size or [20.0, 20.0, 20.0]

    consensus_df = pd.read_csv(consensus_csv)
    all_poses_dir = stage5_dir / "all_poses"
    all_poses_dir.mkdir(parents=True, exist_ok=True)

    vina_modes_meta: dict[str, list[dict[str, Any]]] = {}
    vinardo_modes_meta: dict[str, list[dict[str, Any]]] = {}
    vina_modes_sdf_map: dict[str, Path] = {}
    vinardo_modes_sdf_map: dict[str, Path] = {}
    engine_modes_meta: dict[str, dict[str, list[dict[str, Any]]]] = {}
    engine_modes_sdf_map: dict[str, dict[str, Path]] = {}
    interaction_profiles: dict[str, dict[str, set[str]]] = {}
    interactions_3d_by_id: dict[str, list[dict[str, Any]]] = {}
    ref_mol_id: str | None = None
    used_backend = config.stage5.interaction_backend
    primary_eid = normalize_engine_id(config.docking.primary_engine)

    for _, row in consensus_df.iterrows():
        mid = str(row["mol_id"])
        smi = str(row.get("canon_smiles") or "") or None
        if bool(row.get("is_reference", False)):
            ref_mol_id = mid

        vina_pdbqt = stage5_dir / "unidock_vina" / f"{mid}_out.pdbqt"
        vina_sdf = all_poses_dir / f"{mid}_vina_modes.sdf"
        if vina_pdbqt.is_file():
            modes = export_all_modes_sdf(
                vina_pdbqt,
                vina_sdf,
                scoring_engine="vina",
                mol_id=mid,
                template_smiles=smi,
            )
            if vina_sdf.is_file():
                vina_modes_meta[mid] = modes
                vina_modes_sdf_map[mid] = vina_sdf

        vdo_pdbqt = stage5_dir / "unidock_vinardo" / f"{mid}_out.pdbqt"
        vdo_sdf = all_poses_dir / f"{mid}_vinardo_modes.sdf"
        if vdo_pdbqt.is_file():
            vmodes = export_all_modes_sdf(
                vdo_pdbqt,
                vdo_sdf,
                scoring_engine="vinardo",
                mol_id=mid,
                template_smiles=smi,
            )
            if vdo_sdf.is_file():
                vinardo_modes_meta[mid] = vmodes
                vinardo_modes_sdf_map[mid] = vdo_sdf

        # Also preserve any pre-exported canonical engine SDFs (AD4, PLANTS, FRED, etc.)
        for extra_eid in ("unidock_ad4", "plants_chemplp", "openeye_fred"):
            esdf = all_poses_dir / f"{mid}_{extra_eid}_modes.sdf"
            if esdf.is_file():
                suppl = Chem.SDMolSupplier(str(esdf), removeHs=False, sanitize=False)
                emodes: list[dict[str, Any]] = []
                for idx_m, m in enumerate(suppl, start=1):
                    if m is None:
                        continue
                    sc_val = None
                    for tag in ("SCORE", "AFFINITY_KCAL"):
                        if m.HasProp(tag):
                            try:
                                sc_val = float(m.GetProp(tag))
                                break
                            except Exception:
                                pass
                    rmsd_v = 0.0 if idx_m == 1 else None
                    if m.HasProp("RMSD_TO_MODE1"):
                        try:
                            rmsd_v = float(m.GetProp("RMSD_TO_MODE1"))
                        except Exception:
                            pass
                    emodes.append(
                        {
                            "mode_index": idx_m,
                            "score": sc_val,
                            "affinity_kcal": sc_val,
                            "rmsd_lb": rmsd_v,
                            "rmsd_ub": rmsd_v,
                            "rmsd_to_mode1": rmsd_v,
                        }
                    )
                if emodes:
                    engine_modes_meta.setdefault(extra_eid, {})[mid] = emodes
                    engine_modes_sdf_map.setdefault(extra_eid, {})[mid] = esdf

        pose1 = stage5_dir / f"poses_{primary_eid}" / f"{mid}.sdf"
        if not pose1.is_file():
            pose1 = stage5_dir / "poses_vina" / f"{mid}.sdf"
        target_sdf = (
            ref_sdf
            if (bool(row.get("is_reference", False)) and ref_sdf is not None)
            else pose1
        )
        if rec_pdb.is_file() and target_sdf is not None and target_sdf.is_file():
            prof, c3d, bname = profile_ligand_interactions_3d(
                rec_pdb,
                target_sdf,
                backend=config.stage5.interaction_backend,
                scratch_dir=stage5_dir,
            )
            if used_backend == "auto":
                used_backend = bname
            interaction_profiles[mid] = prof
            interactions_3d_by_id[mid] = c3d

    ref_contacts = (
        set(interaction_profiles.get(ref_mol_id, {}).keys()) if ref_mol_id else set()
    )
    recovery_by_id: dict[str, float | None] = {}
    for mid, prof in interaction_profiles.items():
        if ref_contacts:
            recovery_by_id[mid] = round(
                100.0 * len(ref_contacts & set(prof.keys())) / len(ref_contacts), 1
            )
        else:
            recovery_by_id[mid] = None

    return write_pose_catalog(
        project_dir=pdir,
        config=config,
        consensus_df=consensus_df,
        receptor_clean_pdb=rec_pdb,
        ref_crystal_sdf=ref_sdf,
        ref_mol_id=ref_mol_id,
        box_center=[float(x) for x in box_center],
        box_size=[float(x) for x in box_size],
        interaction_backend=used_backend,
        vina_modes_meta=vina_modes_meta,
        vinardo_modes_meta=vinardo_modes_meta,
        vina_modes_sdf_map=vina_modes_sdf_map,
        vinardo_modes_sdf_map=vinardo_modes_sdf_map,
        engine_modes_meta=engine_modes_meta or None,
        engine_modes_sdf_map=engine_modes_sdf_map or None,
        primary_engine=primary_eid,
        interaction_profiles=interaction_profiles,
        recovery_by_id=recovery_by_id,
        interactions_3d_by_id=interactions_3d_by_id,
    )


def run_stage5(
    config: StudioConfig,
    state: PipelineState,
    *,
    interactive: bool = True,
) -> dict[str, Any]:
    """Execute Stage 5: Re-docking, orthogonal rescoring, PoseBusters & final report."""
    stage_banner(
        5,
        "High-Precision Re-Docking, Orthogonal Rescoring & Geometry QC",
        "Evaluate top hits + reference under identical detail settings, "
        "run PoseBusters QC, map interactions, export PyMOL & final report.",
    )
    state.mark_started(5)
    s5 = config.stage5
    stage_dir = Path(config.project_dir) / "stage5_redock"
    stage_dir.mkdir(parents=True, exist_ok=True)
    poses_vina_dir = stage_dir / "poses_vina"
    poses_vinardo_dir = stage_dir / "poses_vinardo"
    all_poses_dir = stage_dir / "all_poses"
    leads_dir = stage_dir / "final_leads"
    for d in (poses_vina_dir, poses_vinardo_dir, all_poses_dir, leads_dir):
        d.mkdir(parents=True, exist_ok=True)

    try:
        s1_art = state.get_stage(1).artifacts
        s4_art = state.get_stage(4).artifacts
        receptor_pdbqt = Path(s1_art["receptor_pdbqt"])
        receptor_clean_pdb = Path(s1_art["receptor_clean_pdb"])
        box_center = s1_art.get("box_center") or config.stage1.box_center
        box_size = s1_art.get("box_size") or config.stage1.box_size
        ref_smiles = s1_art.get("ref_smiles") or ""
        ref_resname = s1_art.get("ref_resname") or "REF"
        ref_crystal_sdf = (
            Path(s1_art["ref_ligand_crystal_sdf"])
            if s1_art.get("ref_ligand_crystal_sdf")
            else None
        )
        top_jsonl_path = Path(s4_art["top_candidates_jsonl"])

        if not receptor_pdbqt.is_file() or not receptor_clean_pdb.is_file():
            raise RuntimeError("Stage 1 receptor files missing. Run Stage 1 first.")
        if not top_jsonl_path.is_file():
            raise RuntimeError("Stage 4 top_candidates.jsonl missing. Run Stage 4 first.")
        assert box_center is not None and box_size is not None

        candidates: list[dict[str, Any]] = [
            json.loads(line)
            for line in top_jsonl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not candidates:
            raise RuntimeError("Stage 4 produced 0 candidates to re-dock.")

        has_gnina = bool(shutil.which("gnina"))

        # 1. Interactive configuration with guidance cards
        if interactive:
            s5.redock_search_mode = prompt_preset_param(
                "Stage 5 Re-Docking Exhaustiveness (--search_mode)",
                "High-precision GPU docking mode applied identically to all top "
                "candidates AND the reference ligand.",
                [
                    PresetOption(
                        "Detail [Recommended]",
                        "detail",
                        "Publication-grade exhaustiveness & pose convergence",
                    ),
                    PresetOption("Balance", "balance", "Faster verification run"),
                ],
                default_value=s5.redock_search_mode,
                parser=str,
                validator=lambda v: (
                    None if v in ("balance", "detail") else "Use balance or detail."
                ),
                interactive=True,
            )
            s5.redock_num_modes = prompt_preset_param(
                "Binding Modes per Ligand (--num_modes)",
                "Maximum poses saved per ligand during Vina & Vinardo re-docking.",
                [
                    PresetOption(
                        "9 modes [Recommended]", 9, "Standard AutoDock Vina pose ensemble"
                    ),
                    PresetOption("5 modes", 5, "Faster pose post-processing"),
                ],
                default_value=s5.redock_num_modes,
                parser=int,
                validator=lambda v: None if 1 <= v <= 20 else "Must be 1–20.",
                interactive=True,
            )
            s5.run_vinardo = prompt_confirm(
                "Run orthogonal Uni-Dock Vinardo re-docking & compute "
                "Vina–Vinardo Pose Consensus RMSD? [Recommended]",
                default=s5.run_vinardo,
                interactive=True,
            )
            if has_gnina:
                s5.run_gnina = prompt_confirm(
                    "Gnina detected! Run Gnina CNN rescoring on canonical Vina poses?",
                    default=True,
                    interactive=True,
                )
            else:
                s5.run_gnina = False
            s5.num_top_leads = prompt_preset_param(
                "Final Top Leads to Export for MD/DFT & PyMOL",
                "Top consensus hits exported with complex PDBs, interaction matrix, "
                "and PyMOL visualization scenes.",
                [
                    PresetOption(
                        "Top 3 Leads [Recommended]",
                        3,
                        "Clean manuscript figure & MD/DFT suite",
                    ),
                    PresetOption("Top 5 Leads", 5, "Broader lead backup series"),
                ],
                default_value=min(s5.num_top_leads, len(candidates)),
                parser=int,
                validator=lambda v: None if v >= 1 else "Must be >= 1.",
                interactive=True,
            )
            s5.filter_posebusters_fail = prompt_confirm(
                "Require PoseBusters PASS when selecting Final Top Leads? "
                "(Recommended: Yes if >= K pass)",
                default=s5.filter_posebusters_fail,
                interactive=True,
            )
            s5.interaction_backend = prompt_select(
                "Select protein–ligand interaction profiler backend:",
                [
                    ("Auto (PLIP → ProLIF → RDKit fallback) [Recommended]", "auto"),
                    ("PLIP (crystallographic geometric rules)", "plip"),
                    ("ProLIF (RDKit/MDAnalysis interaction fingerprints)", "prolif"),
                    ("RDKit geometric distance fallback", "rdkit"),
                ],
                default=s5.interaction_backend,
                interactive=True,
            )

        config.save_yaml()

        # Build unified docking input list (Stage 4 candidates + Stage 1 reference ligand)
        eval_items: list[dict[str, Any]] = [
            dict(c, is_reference=False) for c in candidates
        ]
        ref_id: str | None = None
        if ref_smiles:
            ref_id = f"REF_{ref_resname}"
            ref_mol = Chem.MolFromSmiles(ref_smiles)
            eval_items.append(
                {
                    "mol_id": ref_id,
                    "canon_smiles": ref_smiles,
                    "n_heavy": ref_mol.GetNumHeavyAtoms() if ref_mol else 0,
                    "qed": None,
                    "mw": None,
                    "clogp": None,
                    "sa_score": None,
                    "max_tanimoto_known": None,
                    "route_steps": 0,
                    "reactions": "Co-crystal Reference",
                    "building_block_ids": ref_resname,
                    "is_reference": True,
                }
            )

        # 2. Resolve Stage 5 consensus engine suite & lazily prepare receptor artifacts
        requested_engines = config.resolved_stage5_engines()
        primary_engine = requested_engines[0]
        executed_engines: list[str] = []
        rec_art_by_engine: dict[str, Any] = dict(
            s1_art.get("receptor_artifacts_by_engine") or {}
        )
        eng_rec_dir = Path(config.project_dir) / "stage1_target" / "engine_receptors"

        for eid in requested_engines:
            ad = get_docking_engine(eid)
            av = ad.detect_availability(config)
            if not av.ready:
                msg = (
                    f"Skipping Stage 5 engine '{ad.display_name}': {av.detail} "
                    f"({av.missing_hint})"
                )
                if eid == primary_engine:
                    raise RuntimeError(msg)
                logger.warning(msg)
                console.print(f"[yellow]Warning:[/] {msg}")
                continue
            if eid not in rec_art_by_engine:
                with console.status(
                    f"[bright_blue]Lazily preparing {ad.display_name} receptor "
                    "artifacts for Stage 5...[/]"
                ):
                    rec_art_by_engine[eid] = ad.prepare_receptor(
                        receptor_clean_pdb,
                        ref_crystal_sdf,
                        box_center,
                        box_size,
                        eng_rec_dir,
                        cfg=config,
                        receptor_pdbqt=receptor_pdbqt,
                    )
            executed_engines.append(eid)

        if not executed_engines:
            raise RuntimeError("No available docking engine could run in Stage 5.")

        # 3. Pre-prepare shared PDBQTs once if any Uni-Dock engine is enabled
        lig_in_dir = stage_dir / "input_pdbqts"
        ph_val = config.ligand_ph if config.protonate_ligands else None
        lig_pdbqts: dict[str, Path] = {}
        needs_pdbqt = any(e.startswith("unidock_") for e in executed_engines)
        if needs_pdbqt:
            with console.status(
                f"[bright_blue]Preparing {len(eval_items)} ligands "
                f"(consistent pH={ph_val or 'neutral'}) in parallel...[/]"
            ):
                prep_res = batch_prepare_ligands_pdbqt(
                    [(item["mol_id"], item["canon_smiles"]) for item in eval_items],
                    lig_in_dir,
                    num_workers=config.num_workers,
                    seed=config.seed,
                    ph=ph_val,
                )
            lig_pdbqts = {
                pr.mol_id: Path(pr.pdbqt_path)
                for pr in prep_res
                if pr.success and pr.pdbqt_path
            }

        lig_inputs = [
            LigandInput(
                mol_id=item["mol_id"],
                smiles=item["canon_smiles"],
                pdbqt_path=lig_pdbqts.get(item["mol_id"]),
            )
            for item in eval_items
        ]

        # 4. Execute primary + orthogonal consensus docking engines
        engine_scores: dict[str, dict[str, float]] = {}
        engine_modes_meta: dict[str, dict[str, list[dict[str, Any]]]] = {}
        engine_modes_sdf_map: dict[str, dict[str, Path]] = {}
        engine_top_mol_map: dict[str, dict[str, Chem.Mol]] = {}
        engine_top_sdf_map: dict[str, dict[str, Path]] = {}
        engine_rmsd_to_primary: dict[str, dict[str, float]] = {}

        for eid in executed_engines:
            ad = get_docking_engine(eid)
            with console.status(
                f"[bright_blue]Running exhaustive {ad.display_name} "
                f"(mode={s5.redock_search_mode}, modes={s5.redock_num_modes})...[/]"
            ):
                res_map = ad.dock_batch(
                    lig_inputs,
                    rec_art_by_engine[eid],
                    stage_dir / f"engine_{eid}",
                    mode=s5.redock_search_mode,
                    num_modes=s5.redock_num_modes,
                    workers=config.num_workers,
                    cfg=config,
                    seed=config.seed,
                    ph=ph_val,
                    max_gpu_memory_mb=config.standalone_gpu_memory_mb,
                    export_poses=True,
                    stage_context="stage5",
                )

            sc_map: dict[str, float] = {}
            m_meta: dict[str, list[dict[str, Any]]] = {}
            m_sdf: dict[str, Path] = {}
            t_mol: dict[str, Chem.Mol] = {}
            t_sdf: dict[str, Path] = {}

            for mid, dres in res_map.items():
                if not dres.success or dres.best_score is None:
                    continue
                sc_map[mid] = float(dres.best_score)
                m_meta[mid] = [pm.to_catalog_dict() for pm in dres.modes]

                if dres.multi_pose_sdf_path and dres.multi_pose_sdf_path.is_file():
                    canon_all = all_poses_dir / f"{mid}_{eid}_modes.sdf"
                    shutil.copyfile(dres.multi_pose_sdf_path, canon_all)
                    m_sdf[mid] = canon_all
                    # Mirror legacy filenames so existing tools/tests stay 100% compatible
                    if eid == "unidock_vina":
                        shutil.copyfile(
                            canon_all, all_poses_dir / f"{mid}_vina_modes.sdf"
                        )
                        shutil.copyfile(
                            canon_all, poses_vina_dir / f"{mid}_all_modes.sdf"
                        )
                    elif eid == "unidock_vinardo":
                        shutil.copyfile(
                            canon_all, all_poses_dir / f"{mid}_vinardo_modes.sdf"
                        )

                if dres.top_pose_sdf_path and dres.top_pose_sdf_path.is_file():
                    eng_pose_dir = (
                        poses_vina_dir
                        if eid == "unidock_vina"
                        else poses_vinardo_dir
                        if eid == "unidock_vinardo"
                        else (stage_dir / f"poses_{eid}")
                    )
                    eng_pose_dir.mkdir(parents=True, exist_ok=True)
                    dest_top = eng_pose_dir / f"{mid}.sdf"
                    shutil.copyfile(dres.top_pose_sdf_path, dest_top)
                    t_sdf[mid] = dest_top
                    suppl = Chem.SDMolSupplier(str(dest_top), removeHs=False)
                    if len(suppl) > 0 and suppl[0] is not None:
                        t_mol[mid] = suppl[0]

            engine_scores[eid] = sc_map
            engine_modes_meta[eid] = m_meta
            engine_modes_sdf_map[eid] = m_sdf
            engine_top_mol_map[eid] = t_mol
            engine_top_sdf_map[eid] = t_sdf

        canonical_sdf_map = engine_top_sdf_map.get(primary_engine, {})
        canonical_mol_map = engine_top_mol_map.get(primary_engine, {})
        vina_sdf_map = canonical_sdf_map
        vina_modes_meta = engine_modes_meta.get("unidock_vina", {})
        vinardo_modes_meta = engine_modes_meta.get("unidock_vinardo", {})
        vina_modes_sdf_map = engine_modes_sdf_map.get("unidock_vina", {})
        vinardo_modes_sdf_map = engine_modes_sdf_map.get("unidock_vinardo", {})

        # Compute symmetry-corrected Mode-1 Pose Consensus RMSD vs Primary Engine
        for eid in executed_engines:
            if eid == primary_engine:
                continue
            rmsd_map: dict[str, float] = {}
            for mid, orth_mol in engine_top_mol_map.get(eid, {}).items():
                if mid in canonical_mol_map:
                    try:
                        rmsd_map[mid] = round(
                            compute_symmetry_rmsd(canonical_mol_map[mid], orth_mol), 3
                        )
                    except Exception as exc:
                        logger.debug(
                            "%s vs %s RMSD failed for %s: %s",
                            primary_engine,
                            eid,
                            mid,
                            exc,
                        )
            engine_rmsd_to_primary[eid] = rmsd_map

        # Legacy Vina-Vinardo RMSD (or primary-vs-first-orthogonal fallback)
        first_orth = next((e for e in executed_engines if e != primary_engine), None)
        pose_consensus_rmsds = engine_rmsd_to_primary.get(
            "unidock_vinardo",
            engine_rmsd_to_primary.get(first_orth, {}) if first_orth else {},
        )

        # 5. Optional Gnina CNN orthogonal rescoring on canonical primary poses
        gnina_scores: dict[str, tuple[float | None, float | None]] = {}
        if s5.run_gnina and has_gnina:
            gnina_force_cpu = False
            with console.status(
                "[bright_blue]Running Gnina CNN rescoring on canonical poses...[/]"
            ):
                for mid, sdf_path in canonical_sdf_map.items():
                    g_s, g_a, used_cpu = _run_gnina_rescore_one(
                        receptor_clean_pdb,
                        sdf_path,
                        mode=s5.gnina_mode,
                        force_cpu=gnina_force_cpu,
                        cpu=config.num_workers,
                    )
                    if used_cpu and not gnina_force_cpu:
                        gnina_force_cpu = True
                        logger.info(
                            "Switching remaining Stage 5 Gnina batch to --no_gpu "
                            "(CUDA/cuDNN compatibility fallback)."
                        )
                    gnina_scores[mid] = (g_s, g_a)
            if gnina_force_cpu:
                console.print(
                    "[yellow]Note:[/] Gnina used automatic CPU fallback "
                    f"(--no_gpu --cpu {config.num_workers}) for CUDA 13 compatibility."
                )

        # 6. Parallel PoseBusters QC on canonical top poses
        pb_results: dict[str, dict[str, Any]] = {}
        if s5.run_posebusters and canonical_sdf_map:
            pb_tasks = [
                (mid, str(sdf_p), str(receptor_clean_pdb))
                for mid, sdf_p in canonical_sdf_map.items()
            ]
            with console.status(
                f"[bright_blue]Running PoseBusters QC in parallel "
                f"({config.num_workers} workers)...[/]"
            ):
                pb_list = parallel_map(
                    _posebusters_worker, pb_tasks, num_workers=config.num_workers
                )
            pb_results = {r["mol_id"]: r for r in pb_list}

        # 7. Assemble multi-engine consensus table
        primary_scores = engine_scores.get(primary_engine, {})
        vina_scores = engine_scores.get("unidock_vina", {})
        vinardo_scores = engine_scores.get("unidock_vinardo", {})
        ad4_scores = engine_scores.get("unidock_ad4", {})
        plants_scores = engine_scores.get("plants_chemplp", {})
        fred_scores = engine_scores.get("openeye_fred", {})

        ref_primary = primary_scores.get(ref_id) if ref_id else None
        ref_vina = vina_scores.get(ref_id) if ref_id else None
        ref_vinardo = vinardo_scores.get(ref_id) if ref_id else None
        primary_adapter = get_docking_engine(primary_engine)

        rows: list[dict[str, Any]] = []
        for item in eval_items:
            mid = item["mol_id"]
            p_score = primary_scores.get(mid)
            v_score = vina_scores.get(mid)
            vdo_score = vinardo_scores.get(mid)
            ad4_sc = ad4_scores.get(mid)
            pl_sc = plants_scores.get(mid)
            fr_sc = fred_scores.get(mid)
            n_ha = int(item.get("n_heavy") or 0)
            # Keep vina_le populated for kcal/mol primary or Vina scores
            le_src = (
                v_score
                if v_score is not None
                else (p_score if primary_adapter.is_kcal_energy else None)
            )
            v_le = round(-le_src / n_ha, 4) if (le_src is not None and n_ha > 0) else None
            dp_ref = (
                round(p_score - ref_primary, 3)
                if (p_score is not None and ref_primary is not None)
                else None
            )
            dv_ref = (
                round(v_score - ref_vina, 3)
                if (v_score is not None and ref_vina is not None)
                else None
            )
            dvdo_ref = (
                round(vdo_score - ref_vinardo, 3)
                if (vdo_score is not None and ref_vinardo is not None)
                else None
            )
            g_score, g_aff = gnina_scores.get(mid, (None, None))
            pb = pb_results.get(mid, {})
            row_dict: dict[str, Any] = {
                **item,
                "primary_engine": primary_engine,
                "primary_score": round(p_score, 3) if p_score is not None else None,
                "delta_primary_vs_ref": dp_ref,
                "vina_kcal": round(v_score, 3) if v_score is not None else None,
                "delta_vina_vs_ref": dv_ref,
                "vina_le": v_le,
                "vinardo_kcal": round(vdo_score, 3) if vdo_score is not None else None,
                "delta_vinardo_vs_ref": dvdo_ref,
                "vina_vinardo_rmsd_A": pose_consensus_rmsds.get(mid),
                "unidock_ad4_score": round(ad4_sc, 3) if ad4_sc is not None else None,
                "plants_chemplp_score": round(pl_sc, 3) if pl_sc is not None else None,
                "openeye_fred_score": round(fr_sc, 3) if fr_sc is not None else None,
                "gnina_cnn_score": g_score,
                "gnina_cnn_affinity": g_aff,
                "posebusters_pass": pb.get("posebusters_pass"),
                "pb_checks_passed": pb.get("pb_checks_passed"),
                "pb_checks_total": pb.get("pb_checks_total"),
                "pb_failed_checks": pb.get("pb_failed_checks", ""),
                "canonical_pose_sdf": (
                    str(canonical_sdf_map[mid]) if mid in canonical_sdf_map else ""
                ),
            }
            for orth_eid, rmap in engine_rmsd_to_primary.items():
                row_dict[f"{orth_eid}_rmsd_to_primary_A"] = rmap.get(mid)
            rows.append(row_dict)

        consensus_df = compute_consensus_rankings(pd.DataFrame(rows))
        consensus_csv = stage_dir / "consensus_docking.csv"
        consensus_df.to_csv(consensus_csv, index=False)

        # Print colorful Stage 5 consensus leaderboard
        lb = Table(
            title="Stage 5 Consensus Re-Docking & PoseBusters Leaderboard",
            header_style="bold bright_blue",
        )
        lb_cols: list[tuple[str, str, str]] = [
            ("consensus_rank", "Rank", "right"),
            ("mol_id", "ID", "left"),
        ]
        has_vina_lb = bool(consensus_df["vina_kcal"].notna().any())
        has_le_lb = bool(consensus_df["vina_le"].notna().any())
        if primary_engine == "unidock_vina" and has_vina_lb:
            lb_cols.append(("vina_kcal", "Vina", "right"))
            lb_cols.append(("delta_vina_vs_ref", "ΔRef", "right"))
            if has_le_lb:
                lb_cols.append(("vina_le", "LE", "right"))
        elif consensus_df["primary_score"].notna().any():
            lb_cols.append(("primary_score", primary_adapter.short_label, "right"))
            lb_cols.append(("delta_primary_vs_ref", "ΔRef", "right"))
            if has_le_lb and not has_vina_lb:
                lb_cols.append(("vina_le", "LE", "right"))
        if primary_engine != "unidock_vina" and has_vina_lb:
            lb_cols.append(("vina_kcal", "Vina", "right"))
            if has_le_lb:
                lb_cols.append(("vina_le", "LE(Vina)", "right"))
        if (
            primary_engine != "unidock_vinardo"
            and consensus_df["vinardo_kcal"].notna().any()
        ):
            lb_cols.append(("vinardo_kcal", "Vinardo", "right"))
        if (
            primary_engine != "unidock_ad4"
            and consensus_df["unidock_ad4_score"].notna().any()
        ):
            lb_cols.append(("unidock_ad4_score", "AD4", "right"))
        if (
            primary_engine != "plants_chemplp"
            and consensus_df["plants_chemplp_score"].notna().any()
        ):
            lb_cols.append(("plants_chemplp_score", "PLANTS", "right"))
        if (
            primary_engine != "openeye_fred"
            and consensus_df["openeye_fred_score"].notna().any()
        ):
            lb_cols.append(("openeye_fred_score", "FRED", "right"))
        lb_cols.append(("vina_vinardo_rmsd_A", "PoseRMSD", "right"))
        if s5.run_gnina and has_gnina:
            lb_cols.append(("gnina_cnn_affinity", "CNNaff", "right"))
        lb_cols.append(("posebusters_pass", "PoseBusters", "center"))
        lb_cols.append(("qed", "QED", "right"))

        for key, title_txt, just in lb_cols:
            if key == "consensus_rank":
                lb.add_column(title_txt, justify=just, width=4)
            elif key == "mol_id":
                lb.add_column(title_txt, style="bold")
            else:
                lb.add_column(title_txt, justify=just)

        for _, r in consensus_df.iterrows():
            is_ref = bool(r.get("is_reference", False))
            row_vals: list[str] = []
            for key, _, _ in lb_cols:
                v = r.get(key)
                if key == "consensus_rank":
                    # The reference is deliberately unranked (consensus_rank == 0)
                    # so it cannot shift generated-lead ranks 1..N.
                    row_vals.append("[dim]REF[/]" if is_ref else str(int(v)))
                elif key == "mol_id":
                    row_vals.append(f"[bold magenta]{v} (REF)[/]" if is_ref else str(v))
                elif key == "posebusters_pass":
                    row_vals.append(
                        "[bold green]PASS[/]"
                        if v is True
                        else "[bold red]FAIL[/]"
                        if v is False
                        else "[dim]N/A[/]"
                    )
                elif key == "vina_vinardo_rmsd_A":
                    row_vals.append(
                        f"[green]{float(v):.2f}Å[/]"
                        if pd.notna(v) and float(v) <= 2.0
                        else f"[yellow]{float(v):.2f}Å[/]"
                        if pd.notna(v)
                        else "—"
                    )
                elif key in ("delta_vina_vs_ref", "delta_primary_vs_ref"):
                    row_vals.append(f"{float(v):+.2f}" if pd.notna(v) else "—")
                else:
                    row_vals.append(f"{float(v):.2f}" if pd.notna(v) else "—")
            lb.add_row(*row_vals)
        console.print(lb)

        # 8. Select Top K Leads (excluding ref, optionally filtering PoseBusters)
        non_ref_df = consensus_df[~consensus_df["is_reference"].astype(bool)].copy()
        non_ref_df = non_ref_df[
            non_ref_df["canonical_pose_sdf"].astype(str).str.len() > 0
        ]

        if s5.filter_posebusters_fail:
            pb_ok = non_ref_df[non_ref_df["posebusters_pass"].eq(True)]
            selected_df = (
                pb_ok.head(s5.num_top_leads)
                if len(pb_ok) >= 1
                else non_ref_df.head(s5.num_top_leads)
            )
        else:
            # Prefer PoseBusters-passing leads while preserving consensus ranking
            selected_df = non_ref_df.head(s5.num_top_leads)

        lead_records: list[dict[str, Any]] = []
        pymol_leads: list[tuple[str, Path]] = []

        for _, row in selected_df.iterrows():
            rec = row.to_dict()
            mid = str(rec["mol_id"])
            src_sdf = Path(rec["canonical_pose_sdf"])
            lead_sdf = leads_dir / f"{mid}_pose.sdf"
            lead_pdb = leads_dir / f"{mid}_pose.pdb"
            complex_pdb = leads_dir / f"{mid}_complex.pdb"
            shutil.copyfile(src_sdf, lead_sdf)
            write_complex_pdb(
                receptor_clean_pdb,
                lead_sdf,
                complex_pdb,
                out_ligand_pdb=lead_pdb,
            )
            rec["lead_sdf"] = str(lead_sdf.resolve())
            rec["lead_pdb"] = str(lead_pdb.resolve())
            rec["complex_pdb"] = str(complex_pdb.resolve())
            lead_records.append(rec)
            pymol_leads.append((mid, lead_sdf))

        # 9. Profile pocket interactions + exact 3D coordinates for ALL candidates
        interaction_profiles: dict[str, dict[str, set[str]]] = {}
        interactions_3d_by_id: dict[str, list[dict[str, Any]]] = {}
        used_backend = s5.interaction_backend

        ref_sdf_for_inter: Path | None = None
        if ref_crystal_sdf and ref_crystal_sdf.is_file():
            ref_sdf_for_inter = ref_crystal_sdf
        elif ref_id and ref_id in vina_sdf_map:
            ref_sdf_for_inter = vina_sdf_map[ref_id]

        with console.status(
            "[bright_blue]Profiling pocket interactions for all candidates...[/]"
        ):
            if ref_sdf_for_inter is not None:
                ref_inter, ref_3d, used_backend = profile_ligand_interactions_3d(
                    receptor_clean_pdb,
                    ref_sdf_for_inter,
                    backend=s5.interaction_backend,
                    scratch_dir=stage_dir,
                )
                interaction_profiles[ref_id or "REF"] = ref_inter
                interactions_3d_by_id[ref_id or "REF"] = ref_3d

            for mid, sdf_path in vina_sdf_map.items():
                if mid == ref_id and (ref_id or "REF") in interaction_profiles:
                    continue
                l_inter, l_3d, b_name = profile_ligand_interactions_3d(
                    receptor_clean_pdb,
                    sdf_path,
                    backend=s5.interaction_backend,
                    scratch_dir=stage_dir,
                )
                if used_backend == "auto":
                    used_backend = b_name
                interaction_profiles[mid] = l_inter
                interactions_3d_by_id[mid] = l_3d

        # Compute Reference interaction recovery % for every profiled candidate
        ref_key = ref_id or "REF"
        ref_contacts = set(interaction_profiles.get(ref_key, {}).keys())
        recovery_by_id: dict[str, float | None] = {}
        for mid, prof in interaction_profiles.items():
            if ref_contacts:
                rec_pct = 100.0 * len(ref_contacts & set(prof.keys())) / len(ref_contacts)
                recovery_by_id[mid] = round(rec_pct, 1)
            else:
                recovery_by_id[mid] = None
        for lead in lead_records:
            lead["ref_interaction_recovery_pct"] = recovery_by_id.get(lead["mol_id"])

        # Publication interaction matrix focuses on Reference vs. Top K leads
        top_inter_keys = ([ref_key] if ref_key in interaction_profiles else []) + [
            ld["mol_id"] for ld in lead_records
        ]
        all_residues = sorted(
            {res for k in top_inter_keys for res in interaction_profiles.get(k, {})},
            key=lambda r: (
                int(re.search(r"\d+", r).group(0)) if re.search(r"\d+", r) else 99999,
                r,
            ),
        )
        matrix_rows = []
        col_order = top_inter_keys
        for res in all_residues:
            mrow: dict[str, str] = {"Residue": res}
            for col_id in col_order:
                itypes = sorted(interaction_profiles.get(col_id, {}).get(res, set()))
                mrow[col_id] = ", ".join(itypes) if itypes else "—"
            matrix_rows.append(mrow)

        interaction_df = pd.DataFrame(matrix_rows)
        interaction_csv = stage_dir / "interaction_matrix.csv"
        interaction_df.to_csv(interaction_csv, index=False)

        # Write pose_catalog.json indexing all candidates, engines, modes 1..N & contacts
        pose_catalog_path = write_pose_catalog(
            project_dir=Path(config.project_dir),
            config=config,
            consensus_df=consensus_df,
            receptor_clean_pdb=receptor_clean_pdb,
            ref_crystal_sdf=ref_sdf_for_inter,
            ref_mol_id=ref_id,
            box_center=[float(x) for x in box_center],
            box_size=[float(x) for x in box_size],
            interaction_backend=used_backend,
            vina_modes_meta=vina_modes_meta,
            vinardo_modes_meta=vinardo_modes_meta,
            vina_modes_sdf_map=vina_modes_sdf_map,
            vinardo_modes_sdf_map=vinardo_modes_sdf_map,
            interaction_profiles=interaction_profiles,
            recovery_by_id=recovery_by_id,
            interactions_3d_by_id=interactions_3d_by_id,
            engine_modes_meta=engine_modes_meta,
            engine_modes_sdf_map=engine_modes_sdf_map,
            executed_engines=executed_engines,
        )

        if not interaction_df.empty:
            itbl = Table(
                title=f"Pocket Interaction Comparison Matrix ({used_backend})",
                header_style="bold cyan",
            )
            for c in interaction_df.columns:
                itbl.add_column(str(c), style="bold" if c == "Residue" else "")
            for _, r in interaction_df.head(20).iterrows():
                itbl.add_row(*[str(r[c]) for c in interaction_df.columns])
            console.print(itbl)

        # 10. Generate publication PyMOL visualization script & final Markdown report
        pymol_script = generate_pymol_script(
            stage_dir / "visualize_top_leads.pml",
            receptor_clean_pdb,
            ref_sdf_for_inter,
            pymol_leads,
        )
        report_md = generate_final_report(
            stage_dir / "final_report.md",
            config=config,
            state=state,
            consensus_df=consensus_df,
            interaction_df=interaction_df,
            interaction_backend=used_backend,
            lead_records=lead_records,
        )

        # Save Stage 5 state before generating Word report so .docx sees full metadata
        pb_pass_count = (
            int(consensus_df["posebusters_pass"].eq(True).sum())
            if "posebusters_pass" in consensus_df
            else 0
        )
        best_lead = lead_records[0] if lead_records else {}

        artifacts = {
            "primary_engine": primary_engine,
            "executed_engines": executed_engines,
            "consensus_docking_csv": str(consensus_csv.resolve()),
            "interaction_matrix_csv": str(interaction_csv.resolve()),
            "interaction_backend": used_backend,
            "all_poses_dir": str(all_poses_dir.resolve()),
            "pose_catalog_json": str(pose_catalog_path.resolve()),
            "final_leads_dir": str(leads_dir.resolve()),
            "pymol_script": str(pymol_script.resolve()),
            "final_report_md": str(report_md.resolve()),
            "final_report_docx": "",
            "references_bib": "",
            "top_leads": [
                {
                    "mol_id": ld["mol_id"],
                    "primary_score": ld.get("primary_score"),
                    "vina_kcal": ld.get("vina_kcal"),
                    "vinardo_kcal": ld.get("vinardo_kcal"),
                    "unidock_ad4_score": ld.get("unidock_ad4_score"),
                    "plants_chemplp_score": ld.get("plants_chemplp_score"),
                    "openeye_fred_score": ld.get("openeye_fred_score"),
                    "vina_vinardo_rmsd_A": ld.get("vina_vinardo_rmsd_A"),
                    "posebusters_pass": ld.get("posebusters_pass"),
                    "complex_pdb": ld.get("complex_pdb"),
                }
                for ld in lead_records
            ],
        }
        summary_dict = {
            "Engine": primary_adapter.short_label,
            "Leads": str(len(lead_records)),
            "TopScore": str(
                best_lead.get("primary_score", best_lead.get("vina_kcal", "N/A"))
            ),
            "PBPass": f"{pb_pass_count}/{len(consensus_df)}",
            "Interactions": used_backend,
        }
        state.mark_completed(5, artifacts=artifacts, summary=summary_dict)

        # Generate full Publication Figure Suite (Fig 1–Fig 8 + 2D interaction maps + ZIP)
        fig_dir_str = ""
        fig_zip_str = ""
        try:
            from rxnforge.reporting.figures import generate_publication_figures

            with console.status(
                "[bright_blue]Generating publication figure suite (Fig 1–Fig 8)...[/]"
            ):
                fig_manifest = generate_publication_figures(
                    Path(config.project_dir), render_pymol=False
                )
            fig_dir_str = str(fig_manifest.get("figures_dir", ""))
            fig_zip_str = str(fig_manifest.get("bundle_zip", ""))
            artifacts["figures_dir"] = fig_dir_str
            artifacts["figures_manifest"] = str(
                Path(fig_dir_str) / "figures_manifest.json"
            )
            artifacts["figures_zip"] = fig_zip_str
            state.mark_completed(5, artifacts=artifacts, summary=summary_dict)
        except Exception as exc:
            logger.warning("Publication figure suite generation skipped: %s", exc)

        # Generate publication Word (.docx) report + BibTeX references
        docx_path_str = ""
        bib_path_str = ""
        try:
            from rxnforge.reporting.docx_report import generate_docx_report

            docx_p, bib_p = generate_docx_report(Path(config.project_dir))
            docx_path_str = str(docx_p.resolve())
            bib_path_str = str(bib_p.resolve())
            artifacts["final_report_docx"] = docx_path_str
            artifacts["references_bib"] = bib_path_str
            state.mark_completed(5, artifacts=artifacts, summary=summary_dict)
        except Exception as exc:
            logger.warning("Word (.docx) report generation skipped: %s", exc)

        info_panel(
            "Stage 5 Complete — Publication Deliverables Ready",
            f"[bold green]Top Lead:[/] {best_lead.get('mol_id', 'N/A')} "
            f"(Vina={best_lead.get('vina_kcal')} kcal/mol, "
            f"Vinardo={best_lead.get('vinardo_kcal')} kcal/mol, "
            f"PoseRMSD={best_lead.get('vina_vinardo_rmsd_A')} Å)\n"
            f"[bold cyan]PoseBusters Pass Rate:[/] "
            f"{pb_pass_count}/{len(consensus_df)} poses\n"
            f"[bold cyan]Multi-Pose Catalog:[/] {pose_catalog_path}\n"
            f"[bold cyan]Publication Figures:[/] {fig_dir_str or 'N/A'}\n"
            f"[bold cyan]Figures ZIP Bundle:[/] {fig_zip_str or 'N/A'}\n"
            f"[bold cyan]MD/DFT Complexes:[/] {leads_dir}\n"
            f"[bold cyan]PyMOL Script:[/] {pymol_script}\n"
            f"[bold cyan]Markdown Report:[/] {report_md}\n"
            f"[bold cyan]Word Report (.docx):[/] {docx_path_str or 'N/A'}",
            border_style="bright_blue",
        )
        return artifacts

    except KeyboardInterrupt:
        state.mark_failed(5, "Interrupted by user", interrupted=True)
        raise
    except Exception as exc:
        logger.exception("Stage 5 failed")
        state.mark_failed(5, str(exc))
        error_panel(
            "Stage 5 Failed",
            str(exc),
            tips=[
                "Verify Stage 1 receptor and Stage 4 top_candidates.jsonl are intact.",
                f"See detailed traceback in {Path(config.project_dir) / 'pipeline.log'}.",
            ],
        )
        raise
