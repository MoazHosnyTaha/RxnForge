"""Reusable GPU Uni-Dock wrapper, pH 7.4 protonation, 3D prep, and PDBQT/SDF helpers."""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from rxnforge.utils.parallel import parallel_map

logger = logging.getLogger(__name__)
RDLogger.DisableLog("rdApp.*")

_RESULT_RE = re.compile(
    r"^REMARK\s+(?:VINA|VINARDO|AD4|\w+)\s+RESULT:\s+([-+]?\d+(?:\.\d+)?)\s+"
    r"([-+]?\d+(?:\.\d+)?)\s+([-+]?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


@dataclass
class DockedPose:
    """Single parsed pose from a Uni-Dock output PDBQT file."""

    mode: int
    affinity_kcal: float
    rmsd_lb: float = 0.0
    rmsd_ub: float = 0.0
    pdbqt_block: str = ""


@dataclass
class LigandPrepResult:
    """Outcome of preparing one ligand into 3D PDBQT."""

    mol_id: str
    smiles: str
    protonated_smiles: str
    pdbqt_path: str | None
    success: bool
    backend: str = ""
    error: str | None = None


@dataclass
class BatchDockingResult:
    """Batch GPU Uni-Dock run outcome keyed by ligand ID."""

    scores_kcal: dict[str, float] = field(default_factory=dict)
    poses: dict[str, list[DockedPose]] = field(default_factory=dict)
    output_pdbqts: dict[str, Path] = field(default_factory=dict)
    failed_ids: list[str] = field(default_factory=list)
    effective_gpu_memory_mb: int = 0


def compute_safe_gpu_memory_mb(
    user_limit_mb: int,
    *,
    reserve_mb: int = 600,
    min_mb: int = 512,
) -> int:
    """Dynamically guard ``--max_gpu_memory`` using live CUDA free VRAM."""
    if user_limit_mb <= 0:
        return 0
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            free_bytes, _total_bytes = torch.cuda.mem_get_info()
            free_mb = int(free_bytes // (1024 * 1024))
            safe_mb = min(user_limit_mb, max(min_mb, free_mb - reserve_mb))
            if safe_mb < user_limit_mb:
                logger.info(
                    "Clamping Uni-Dock --max_gpu_memory from %d MB to %d MB "
                    "(live CUDA free: %d MB, reserve: %d MB)",
                    user_limit_mb,
                    safe_mb,
                    free_mb,
                    reserve_mb,
                )
            return safe_mb
    except Exception as exc:
        logger.debug("Could not query torch.cuda.mem_get_info(): %s", exc)
    return user_limit_mb


def protonate_smiles_at_ph(smiles: str, ph: float | None = 7.4) -> str:
    """Protonate a SMILES string at physiological pH via Open Babel.

    Returns the original SMILES unchanged if ``ph is None`` or protonation fails
    or produces an RDKit-invalid molecule.
    """
    if ph is None:
        return smiles

    # Preferred fast in-process Open Babel Python bindings
    try:
        from openbabel import openbabel as ob

        ob.obErrorLog.SetOutputLevel(0)
        conv = ob.OBConversion()
        if conv.SetInAndOutFormats("smi", "smi"):
            ob_mol = ob.OBMol()
            if conv.ReadString(ob_mol, smiles):
                ob_mol.AddHydrogens(False, True, float(ph))
                out = conv.WriteString(ob_mol).strip().split()[0]
                if out and Chem.MolFromSmiles(out) is not None:
                    return out
    except Exception:
        pass

    # Fallback: obabel CLI
    if shutil.which("obabel"):
        try:
            proc = subprocess.run(
                ["obabel", f"-:{smiles}", "-osmi", "-p", f"{ph:.2f}"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                out = proc.stdout.strip().split()[0]
                if out and Chem.MolFromSmiles(out) is not None:
                    return out
        except Exception:
            pass

    return smiles


def prepare_ligand_3d_mol(
    smiles: str,
    *,
    seed: int = 42,
    ph: float | None = 7.4,
    max_iters: int = 200,
) -> tuple[Chem.Mol | None, str]:
    """Optionally protonate at pH, embed 3D conformer (ETKDGv3), and MMFF94-minimize."""
    prot_smi = protonate_smiles_at_ph(smiles, ph=ph)
    mol = Chem.MolFromSmiles(prot_smi)
    if mol is None:
        mol = Chem.MolFromSmiles(smiles)
        prot_smi = smiles
    if mol is None:
        return None, smiles

    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.useSmallRingTorsions = True
    params.maxIterations = 200

    res = AllChem.EmbedMolecule(mol_h, params)
    if res != 0:
        params.useRandomCoords = True
        res = AllChem.EmbedMolecule(mol_h, params)
    if res != 0:
        return None, prot_smi

    try:
        if AllChem.MMFFHasAllMoleculeParams(mol_h):
            AllChem.MMFFOptimizeMolecule(mol_h, maxIters=max_iters)
        else:
            AllChem.UFFOptimizeMolecule(mol_h, maxIters=max_iters)
    except Exception:
        try:
            AllChem.UFFOptimizeMolecule(mol_h, maxIters=max_iters)
        except Exception:
            pass

    return mol_h, prot_smi


def mol_to_pdbqt(mol: Chem.Mol, out_pdbqt: Path) -> tuple[bool, str, str | None]:
    """Write an RDKit 3D Mol (with hydrogens) to PDBQT using Meeko (fallback: obabel)."""
    out_pdbqt.parent.mkdir(parents=True, exist_ok=True)
    # 1. Preferred: fast in-process Meeko Python API.
    # rigid_macrocycles=True prevents CG0/G0 glue pseudo-atoms on 7+ membered rings,
    # which Uni-Dock's CUDA Vina kernel mis-scores as severe -200 kcal/mol artifacts.
    try:
        from meeko import MoleculePreparation, PDBQTWriterLegacy

        prep = MoleculePreparation(rigid_macrocycles=True)
        mol_setups = prep.prepare(mol)
        if mol_setups:
            pdbqt_str, is_ok, err_msg = PDBQTWriterLegacy.write_string(mol_setups[0])
            if is_ok and pdbqt_str.strip():
                out_pdbqt.write_text(pdbqt_str, encoding="utf-8")
                return True, "meeko", None
            meeko_err = str(err_msg)
        else:
            meeko_err = "Meeko produced no molecule setups"
    except Exception as exc:
        meeko_err = str(exc)

    # 2. Fallback: Open Babel CLI
    if shutil.which("obabel"):
        tmp_sdf = out_pdbqt.with_suffix(".tmp_ob.sdf")
        try:
            writer = Chem.SDWriter(str(tmp_sdf))
            writer.write(mol)
            writer.close()
            proc = subprocess.run(
                ["obabel", "-isdf", str(tmp_sdf), "-opdbqt", "-O", str(out_pdbqt)],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if (
                proc.returncode == 0
                and out_pdbqt.is_file()
                and out_pdbqt.stat().st_size > 0
            ):
                return True, "obabel", None
            return False, "obabel", proc.stderr.strip() or meeko_err
        except Exception as exc:
            return False, "obabel", f"{meeko_err}; obabel: {exc}"
        finally:
            tmp_sdf.unlink(missing_ok=True)

    return False, "none", meeko_err


def _prep_one_ligand_worker(
    args: tuple[str, str, str, int, float | None],
) -> LigandPrepResult:
    """Top-level picklable worker function for spawn ProcessPoolExecutor."""
    mol_id, smiles, out_dir_str, seed, ph = args
    out_pdbqt = Path(out_dir_str) / f"{mol_id}.pdbqt"
    mol, prot_smi = prepare_ligand_3d_mol(smiles, seed=seed, ph=ph)
    if mol is None:
        return LigandPrepResult(
            mol_id=mol_id,
            smiles=smiles,
            protonated_smiles=prot_smi,
            pdbqt_path=None,
            success=False,
            error="3D conformer generation failed",
        )
    mol.SetProp("_Name", mol_id)
    ok, backend, err = mol_to_pdbqt(mol, out_pdbqt)
    return LigandPrepResult(
        mol_id=mol_id,
        smiles=smiles,
        protonated_smiles=prot_smi,
        pdbqt_path=str(out_pdbqt) if ok else None,
        success=ok,
        backend=backend,
        error=err,
    )


def batch_prepare_ligands_pdbqt(
    ligands: Sequence[tuple[str, str]],
    out_dir: Path,
    *,
    num_workers: int = 4,
    seed: int = 42,
    ph: float | None = 7.4,
) -> list[LigandPrepResult]:
    """Prepare ``[(mol_id, smiles), ...]`` into 3D PDBQT files in parallel."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (mol_id, smi, str(out_dir), seed + idx, ph)
        for idx, (mol_id, smi) in enumerate(ligands)
    ]
    return parallel_map(_prep_one_ligand_worker, tasks, num_workers=num_workers)


def parse_unidock_pdbqt(pdbqt_path: str | Path) -> list[DockedPose]:
    """Parse all docked poses and affinities (kcal/mol) from a Uni-Dock output PDBQT."""
    path = Path(pdbqt_path)
    if not path.is_file() or path.stat().st_size == 0:
        return []

    text = path.read_text(encoding="utf-8", errors="ignore")
    poses: list[DockedPose] = []
    current_lines: list[str] = []
    current_affinity: float | None = None
    current_lb = 0.0
    current_ub = 0.0
    in_model = False

    for raw_line in text.splitlines():
        line = raw_line.rstrip("\r\n")
        if line.startswith("MODEL"):
            in_model = True
            current_lines = [line]
            current_affinity = None
            current_lb = 0.0
            current_ub = 0.0
            continue

        match = _RESULT_RE.match(line)
        if match:
            current_affinity = float(match.group(1))
            current_lb = float(match.group(2))
            current_ub = float(match.group(3))

        if in_model:
            current_lines.append(line)
            if line.startswith("ENDMDL"):
                if current_affinity is not None:
                    poses.append(
                        DockedPose(
                            mode=len(poses) + 1,
                            affinity_kcal=current_affinity,
                            rmsd_lb=current_lb,
                            rmsd_ub=current_ub,
                            pdbqt_block="\n".join(current_lines) + "\n",
                        )
                    )
                in_model = False
                current_lines = []
                current_affinity = None
        else:
            current_lines.append(line)

    # Single-pose PDBQT without MODEL/ENDMDL markers
    if not poses and current_affinity is not None:
        poses.append(
            DockedPose(
                mode=1,
                affinity_kcal=current_affinity,
                rmsd_lb=current_lb,
                rmsd_ub=current_ub,
                pdbqt_block="\n".join(current_lines) + "\n",
            )
        )

    poses.sort(key=lambda p: p.affinity_kcal)
    return poses


def run_unidock_batch(
    receptor_pdbqt: str | Path,
    ligand_pdbqts: dict[str, Path],
    box_center: Sequence[float],
    box_size: Sequence[float],
    out_dir: str | Path,
    *,
    scoring: str = "vina",
    search_mode: str = "fast",
    num_modes: int = 1,
    max_gpu_memory_mb: int = 2000,
    seed: int = 42,
    cpu: int = 4,
    score_only: bool = False,
    local_only: bool = False,
    timeout_sec: int = 1800,
) -> BatchDockingResult:
    """Invoke GPU Uni-Dock in batch mode via ``--ligand_index`` and parse all outputs."""
    result = BatchDockingResult()
    if not ligand_pdbqts:
        return result

    unidock_bin = shutil.which("unidock")
    if not unidock_bin:
        raise FileNotFoundError(
            "Uni-Dock binary ('unidock') not found on PATH. Run preflight check."
        )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    index_path = out_path / "ligand_index.txt"

    valid_entries: list[tuple[str, Path]] = []
    for mol_id, lig_path in ligand_pdbqts.items():
        if lig_path.is_file() and lig_path.stat().st_size > 0:
            valid_entries.append((mol_id, lig_path.resolve()))
        else:
            result.failed_ids.append(mol_id)

    if not valid_entries:
        return result

    index_path.write_text(
        "\n".join(str(p) for _, p in valid_entries) + "\n",
        encoding="utf-8",
    )

    safe_gpu_mb = compute_safe_gpu_memory_mb(max_gpu_memory_mb)
    result.effective_gpu_memory_mb = safe_gpu_mb

    cmd = [
        unidock_bin,
        "--receptor",
        str(Path(receptor_pdbqt).resolve()),
        "--ligand_index",
        str(index_path.resolve()),
        "--center_x",
        f"{float(box_center[0]):.3f}",
        "--center_y",
        f"{float(box_center[1]):.3f}",
        "--center_z",
        f"{float(box_center[2]):.3f}",
        "--size_x",
        f"{float(box_size[0]):.3f}",
        "--size_y",
        f"{float(box_size[1]):.3f}",
        "--size_z",
        f"{float(box_size[2]):.3f}",
        "--scoring",
        scoring,
        "--num_modes",
        str(num_modes),
        "--seed",
        str(seed),
        "--cpu",
        str(max(1, cpu)),
        "--verbosity",
        "1",
        "--dir",
        str(out_path.resolve()),
    ]
    if safe_gpu_mb > 0:
        cmd.extend(["--max_gpu_memory", str(safe_gpu_mb)])
    if score_only:
        cmd.append("--score_only")
    elif local_only:
        cmd.append("--local_only")
    else:
        cmd.extend(["--search_mode", search_mode])

    logger.debug("Executing Uni-Dock command: %s", " ".join(cmd))
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode != 0:
        logger.warning(
            "Uni-Dock exited with code %d. stderr=%s stdout=%s",
            proc.returncode,
            proc.stderr[-600:],
            proc.stdout[-400:],
        )

    for mol_id, lig_path in valid_entries:
        # Uni-Dock writes <stem>_out.pdbqt in --dir
        expected_out = out_path / f"{lig_path.stem}_out.pdbqt"
        if not expected_out.is_file():
            alt_out = out_path / f"{lig_path.stem}_out.sdf"
            if alt_out.is_file():
                expected_out = alt_out
        if expected_out.is_file():
            poses = parse_unidock_pdbqt(expected_out)
            if poses:
                result.poses[mol_id] = poses
                result.scores_kcal[mol_id] = poses[0].affinity_kcal
                result.output_pdbqts[mol_id] = expected_out
                continue
        result.failed_ids.append(mol_id)

    return result


def pdbqt_to_rdkit_mols(
    pdbqt_path: str | Path,
    *,
    best_only: bool = True,
    template_smiles: str | None = None,
) -> list[Chem.Mol]:
    """Convert docked PDBQT to RDKit Mol(s) via Meeko (fallback: obabel)."""
    path = Path(pdbqt_path)
    if not path.is_file():
        return []

    pdbqt_text = path.read_text(encoding="utf-8", errors="ignore")
    mols: list[Chem.Mol] = []

    # 1. Preferred: Meeko PDBQTMolecule -> RDKitMolCreate (keeps bond orders & charges)
    try:
        from meeko import PDBQTMolecule, RDKitMolCreate

        pmol = PDBQTMolecule(pdbqt_text, skip_typing=True)
        rd_mols = RDKitMolCreate.from_pdbqt_mol(pmol)
        for m in rd_mols:
            if m is None:
                continue
            n_confs = m.GetNumConformers()
            if n_confs <= 1 or best_only:
                single = Chem.Mol(m)
                if n_confs > 1:
                    conf0 = Chem.Conformer(m.GetConformer(0))
                    single.RemoveAllConformers()
                    single.AddConformer(conf0, assignId=True)
                mols.append(single)
                if best_only:
                    break
            else:
                for cid in range(n_confs):
                    single = Chem.Mol(m)
                    conf = Chem.Conformer(m.GetConformer(cid))
                    single.RemoveAllConformers()
                    single.AddConformer(conf, assignId=True)
                    mols.append(single)
    except Exception as exc:
        logger.debug("Meeko PDBQT->RDKit conversion failed for %s: %s", path.name, exc)

    # 2. Fallback: Open Babel PDBQT -> SDF
    if not mols and shutil.which("obabel"):
        tmp_sdf = path.with_suffix(".tmp_conv.sdf")
        try:
            proc = subprocess.run(
                ["obabel", "-ipdbqt", str(path), "-osdf", "-O", str(tmp_sdf)],
                capture_output=True,
                text=True,
                timeout=30,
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
                    if template_smiles:
                        tmpl = Chem.MolFromSmiles(template_smiles)
                        if tmpl is not None:
                            try:
                                no_h = Chem.RemoveHs(m)
                                fixed = AllChem.AssignBondOrdersFromTemplate(tmpl, no_h)
                                m = Chem.AddHs(fixed, addCoords=True)
                            except Exception:
                                pass
                    mols.append(m)
                    if best_only:
                        break
        finally:
            tmp_sdf.unlink(missing_ok=True)

    return mols


def pdbqt_to_sdf(
    pdbqt_path: str | Path,
    sdf_path: str | Path,
    *,
    best_only: bool = True,
    mol_name: str | None = None,
    props: dict[str, object] | None = None,
    template_smiles: str | None = None,
) -> bool:
    """Convert docked PDBQT pose(s) to an SDF file with optional SD properties."""
    mols = pdbqt_to_rdkit_mols(
        pdbqt_path,
        best_only=best_only,
        template_smiles=template_smiles,
    )
    if not mols:
        return False
    out = Path(sdf_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(out))
    for idx, mol in enumerate(mols):
        if mol_name:
            mol.SetProp(
                "_Name", mol_name if len(mols) == 1 else f"{mol_name}_mode{idx + 1}"
            )
        if props:
            for k, v in props.items():
                mol.SetProp(str(k), str(v))
        writer.write(mol)
    writer.close()
    return out.is_file() and out.stat().st_size > 0


def compute_symmetry_rmsd(mol_ref: Chem.Mol, mol_probe: Chem.Mol) -> float:
    """Compute in-place symmetry-corrected heavy-atom RMSD (Å) without superposition."""
    ref_no_h = Chem.RemoveHs(Chem.Mol(mol_ref))
    probe_no_h = Chem.RemoveHs(Chem.Mol(mol_probe))

    # 1. Preferred: spyrmsd.rmsd.symmrmsd (graph-isomorphism symmetry aware, in-place)
    try:
        from spyrmsd import molecule as spymol
        from spyrmsd import rmsd as spyrmsd_mod

        m1 = spymol.Molecule.from_rdkit(ref_no_h)
        m2 = spymol.Molecule.from_rdkit(probe_no_h)
        val = spyrmsd_mod.symmrmsd(
            m1.coordinates,
            m2.coordinates,
            m1.atomicnums,
            m2.atomicnums,
            m1.adjacency_matrix,
            m2.adjacency_matrix,
            minimize=False,
        )
        if isinstance(val, (list, tuple)):
            val = float(val[0])
        return float(val)
    except Exception as exc:
        logger.debug("spyrmsd failed (%s); falling back to RDKit CalcRMS", exc)

    # 2. Fallback: RDKit in-place CalcRMS (no alignment)
    from rdkit.Chem import rdMolAlign

    return float(rdMolAlign.CalcRMS(probe_no_h, ref_no_h))


def _heavy_atom_centroid(mol: Chem.Mol) -> list[float]:
    """Return [x, y, z] heavy-atom centroid for a 3D RDKit Mol."""
    no_h = Chem.RemoveHs(Chem.Mol(mol))
    if no_h.GetNumConformers() == 0 or no_h.GetNumAtoms() == 0:
        return [0.0, 0.0, 0.0]
    conf = no_h.GetConformer(0)
    xs, ys, zs = [], [], []
    for idx in range(no_h.GetNumAtoms()):
        p = conf.GetAtomPosition(idx)
        xs.append(float(p.x))
        ys.append(float(p.y))
        zs.append(float(p.z))
    n = float(len(xs))
    return [round(sum(xs) / n, 3), round(sum(ys) / n, 3), round(sum(zs) / n, 3)]


def export_all_modes_sdf(
    pdbqt_path: str | Path,
    out_sdf: str | Path,
    *,
    scoring_engine: str,
    mol_id: str,
    template_smiles: str | None = None,
) -> list[dict[str, Any]]:
    """Export all docked modes (1..N) to a multi-record SDF and return mode metadata."""
    poses = parse_unidock_pdbqt(pdbqt_path)
    mols = pdbqt_to_rdkit_mols(
        pdbqt_path,
        best_only=False,
        template_smiles=template_smiles,
    )
    if not mols:
        return []

    out = Path(out_sdf)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(out))
    modes_meta: list[dict[str, Any]] = []
    mode1_mol = mols[0]

    for idx, mol in enumerate(mols):
        mode_num = idx + 1
        pose_info = poses[idx] if idx < len(poses) else None
        affinity = round(pose_info.affinity_kcal, 3) if pose_info is not None else None
        rmsd_lb = round(pose_info.rmsd_lb, 3) if pose_info is not None else 0.0
        rmsd_ub = round(pose_info.rmsd_ub, 3) if pose_info is not None else 0.0

        if idx == 0:
            rmsd_m1 = 0.0
        else:
            try:
                rmsd_m1 = round(compute_symmetry_rmsd(mode1_mol, mol), 3)
            except Exception:
                rmsd_m1 = rmsd_lb

        mol.SetProp("_Name", f"{mol_id}_{scoring_engine}_mode{mode_num}")
        mol.SetProp("MODE", str(mode_num))
        mol.SetProp("SCORING_ENGINE", scoring_engine)
        if affinity is not None:
            mol.SetProp("AFFINITY_KCAL", f"{affinity:.3f}")
        mol.SetProp("RMSD_LB", f"{rmsd_lb:.3f}")
        mol.SetProp("RMSD_UB", f"{rmsd_ub:.3f}")
        mol.SetProp("RMSD_TO_MODE1", f"{rmsd_m1:.3f}")
        writer.write(mol)

        modes_meta.append(
            {
                "mode": mode_num,
                "mode_index": mode_num,
                "affinity_kcal": affinity,
                "rmsd_lb": rmsd_lb,
                "rmsd_ub": rmsd_ub,
                "rmsd_to_mode1": rmsd_m1,
                "centroid": _heavy_atom_centroid(mol),
            }
        )

    writer.close()
    return modes_meta


def extract_sdf_mode_block(multi_sdf_path: str | Path, mode_index: int = 1) -> str | None:
    """Extract the 1-indexed single pose SDF block from a multi-mode SDF file."""
    path = Path(multi_sdf_path)
    if not path.is_file() or mode_index < 1:
        return None
    raw = path.read_text(encoding="utf-8", errors="ignore")
    records = [chunk.strip("\r\n") for chunk in raw.split("$$$$") if chunk.strip()]
    if mode_index > len(records):
        return None
    return records[mode_index - 1] + "\n$$$$\n"
