"""OpenEye FRED (Chemgauss4) docking adapter with Spruce and OMEGA integration."""

from __future__ import annotations

import logging
import math
import os
import re
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rdkit import Chem
from rdkit.Chem import AllChem

from rxnforge.docking.base import (
    DockingEngineAdapter,
    DockingResult,
    EngineAvailability,
    LigandInput,
    PoseMode,
    write_canonical_modes_sdf,
)
from rxnforge.utils.docking import protonate_smiles_at_ph

logger = logging.getLogger(__name__)

_OE_SUFFIX_RE = re.compile(r"_\d+$")
_OE_LICENSE_ERROR_MARKERS = (
    "no license",
    "license expired",
    "could not find a valid",
    "unable to find license",
    "invalid license",
    "missing license",
)


def _openeye_search_dirs() -> list[Path]:
    """Portable OpenEye binary directories (env var, standard system & user roots)."""
    dirs: list[Path] = []
    seen: set[str] = set()

    def _add(p: Path) -> None:
        if p.is_dir():
            rp = str(p.resolve())
            if rp not in seen:
                seen.add(rp)
                dirs.append(Path(rp))

    oe_env = os.environ.get("OPENEYE_DIR", "").strip()
    if oe_env:
        base = Path(oe_env).expanduser()
        _add(base / "bin")
        _add(base / "openeye" / "bin")
        _add(base)

    conda_pfx = os.environ.get("CONDA_PREFIX", "").strip()
    if conda_pfx:
        _add(Path(conda_pfx) / "bin")

    for opt_root in (
        Path("/opt/openeye"),
        Path("/usr/local/openeye"),
        Path.home() / "openeye",
    ):
        if opt_root.is_dir():
            for b in sorted(opt_root.glob("*/openeye/bin"), reverse=True):
                _add(b)
            _add(opt_root / "openeye" / "bin")
            _add(opt_root / "bin")
    return dirs


def find_openeye_binaries() -> dict[str, Path]:
    """Locate ``fred``, ``oeomega``, and ``spruce`` on PATH or OpenEye install dirs."""
    found: dict[str, Path] = {}
    extra_dirs = _openeye_search_dirs()
    for tool in ("fred", "oeomega", "spruce"):
        if hit := shutil.which(tool):
            found[tool] = Path(hit).resolve()
            continue
        for bdir in extra_dirs:
            cand = bdir / tool
            if cand.is_file():
                found[tool] = cand.resolve()
                break
    return found


def find_openeye_license(oe_bin_dir: Path | None = None) -> Path | None:
    """Locate readable ``oe_license.txt`` via OE_LICENSE env or OpenEye bin dir."""
    env_lic = os.environ.get("OE_LICENSE", "").strip()
    candidates: list[Path] = []
    if env_lic:
        candidates.append(Path(env_lic).expanduser())
    if oe_bin_dir is not None:
        candidates.append(oe_bin_dir / "oe_license.txt")
    for bdir in _openeye_search_dirs():
        candidates.append(bdir / "oe_license.txt")
    candidates.extend(
        [
            Path.home() / "oe_license.txt",
            Path.home() / ".openeye" / "oe_license.txt",
        ]
    )
    for p in candidates:
        try:
            if p.is_file() and p.stat().st_size > 0:
                return p.resolve()
        except OSError:
            continue
    return None


def build_openeye_subprocess_env(
    oe_bin_dir: Path | None = None,
    license_path: Path | None = None,
) -> dict[str, str]:
    """Build subprocess environment injecting OE_LICENSE and prepending OpenEye bin."""
    env = os.environ.copy()
    if license_path is not None:
        env["OE_LICENSE"] = str(license_path.resolve())
    if oe_bin_dir is not None:
        env["PATH"] = f"{oe_bin_dir.resolve()}:{env.get('PATH', '')}"
    return env


def _nearest_protein_site_residue(
    receptor_pdb: Path, box_center: Sequence[float]
) -> str | None:
    """Find nearest standard residue to ``box_center`` for ``spruce -site_residue``."""
    cx, cy, cz = (float(box_center[0]), float(box_center[1]), float(box_center[2]))
    best_d2: float | None = None
    best_key: str | None = None
    for line in receptor_pdb.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.startswith("ATOM  ") or len(line) < 54:
            continue
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue
        d2 = (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2
        if best_d2 is None or d2 < best_d2:
            best_d2 = d2
            resn = line[17:20].strip()
            chain = line[21:22].strip() or "A"
            resseq = line[22:26].strip()
            best_key = f"{resn}:{resseq}: :{chain}"
    return best_key


def _write_spruce_complex_pdb(
    receptor_clean_pdb: Path,
    ref_ligand_sdf: Path,
    out_complex_pdb: Path,
    *,
    lig_resname: str = "LIG",
) -> Path:
    """Merge clean receptor PDB + reference crystal SDF for Spruce receptor build."""
    suppl = Chem.SDMolSupplier(str(ref_ligand_sdf), removeHs=False)
    if len(suppl) == 0 or suppl[0] is None:
        raise ValueError(f"Could not read reference SDF for Spruce: {ref_ligand_sdf}")
    mol = Chem.Mol(suppl[0])
    for idx, atom in enumerate(mol.GetAtoms(), start=1):
        info = Chem.AtomPDBResidueInfo()
        sym = atom.GetSymbol()
        aname = f"{sym}{idx}"[:4].rjust(4)
        info.SetName(aname)
        info.SetResidueName(lig_resname[:3].upper())
        info.SetChainId("L")
        info.SetResidueNumber(1)
        info.SetIsHeteroAtom(True)
        atom.SetMonomerInfo(info)

    lig_block = Chem.MolToPDBBlock(mol)
    lig_lines = [
        ln
        for ln in lig_block.splitlines()
        if ln.startswith(("HETATM", "ATOM  ", "CONECT"))
    ]
    rec_lines = [
        ln
        for ln in receptor_clean_pdb.read_text(
            encoding="utf-8", errors="ignore"
        ).splitlines()
        if not ln.startswith("END")
    ]
    out_complex_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_complex_pdb.write_text(
        "\n".join(rec_lines) + "\nTER\n" + "\n".join(lig_lines) + "\nEND\n",
        encoding="utf-8",
    )
    return out_complex_pdb


def build_fred_command(
    *,
    fred_bin: str | Path,
    receptor_oedu: str | Path,
    dbase_path: str | Path,
    docked_sdf: str | Path,
    score_file: str | Path,
    num_modes: int = 1,
    dock_resolution: str = "Standard",
) -> list[str]:
    """Assemble exact OpenEye FRED CLI command."""
    res_clean = "High" if str(dock_resolution).strip().lower() == "high" else "Standard"
    return [
        str(fred_bin),
        "-receptor",
        str(Path(receptor_oedu).resolve()),
        "-dbase",
        str(Path(dbase_path).resolve()),
        "-docked_molecule_file",
        str(Path(docked_sdf).resolve()),
        "-score_file",
        str(Path(score_file).resolve()),
        "-num_poses",
        str(max(1, int(num_modes))),
        "-dock_resolution",
        res_clean,
        "-hitlist_size",
        "0",
        "-no_dots",
    ]


def _generate_rdkit_multiconf_sdf(
    ligands: Sequence[tuple[str, str]],
    out_sdf: Path,
    *,
    max_confs: int = 50,
    seed: int = 42,
) -> Path:
    """Fallback RDKit ETKDGv3 multi-conformer SDF generator when ``oeomega`` is absent."""
    out_sdf.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(out_sdf))
    n_conf = max(5, min(200, int(max_confs)))
    for idx, (mol_id, smi) in enumerate(ligands):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        mol_h = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = int(seed) + idx
        params.pruneRmsThresh = 0.5
        cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=n_conf, params=params))
        if not cids:
            params.useRandomCoords = True
            cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=5, params=params))
        for cid in cids:
            try:
                AllChem.MMFFOptimizeMolecule(mol_h, confId=cid, maxIters=100)
            except Exception:
                pass
            single = Chem.Mol(mol_h)
            conf = Chem.Conformer(mol_h.GetConformer(cid))
            single.RemoveAllConformers()
            single.AddConformer(conf, assignId=True)
            single.SetProp("_Name", mol_id)
            writer.write(single)
    writer.close()
    return out_sdf


def _parse_fred_scores_txt(score_file: Path) -> dict[str, list[float]]:
    """Parse fallback ``scores.txt`` output from FRED."""
    scores: dict[str, list[float]] = {}
    if not score_file.is_file():
        return scores
    for line in score_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.lower().startswith("title"):
            continue
        parts = s.split()
        if len(parts) < 2:
            continue
        try:
            val = float(parts[-1])
        except ValueError:
            continue
        title = parts[0]
        scores.setdefault(title, []).append(val)
    return scores


def parse_fred_docked_sdf(
    docked_sdf: Path,
    *,
    known_mol_ids: set[str] | None = None,
    score_file: Path | None = None,
) -> dict[str, list[tuple[Chem.Mol, float]]]:
    """Parse multi-pose FRED docked SDF grouped by canonical ``mol_id``."""
    grouped: dict[str, list[tuple[Chem.Mol, float]]] = {}
    if not docked_sdf.is_file() or docked_sdf.stat().st_size == 0:
        return grouped

    fallback_scores = (
        _parse_fred_scores_txt(score_file) if score_file and score_file.is_file() else {}
    )
    known = known_mol_ids or set()
    suppl = Chem.SDMolSupplier(str(docked_sdf), removeHs=False, sanitize=False)
    for mol in suppl:
        if mol is None:
            continue
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            pass
        raw_name = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else "unknown"
        # Resolve exact mol_id (handling OpenEye conformer/pose warts like _1, _2)
        if raw_name in known or not known:
            mol_id = raw_name
        else:
            stripped = _OE_SUFFIX_RE.sub("", raw_name)
            mol_id = stripped if stripped in known else raw_name

        # Locate Chemgauss4 score tag case-insensitively
        score_val: float | None = None
        props = mol.GetPropsAsDict()
        for k, v in props.items():
            kl = str(k).lower()
            if "chemgauss4" in kl or ("fred" in kl and "score" in kl):
                try:
                    score_val = float(v)
                    break
                except (TypeError, ValueError):
                    continue
        if (
            score_val is None
            and raw_name in fallback_scores
            and fallback_scores[raw_name]
        ):
            score_val = fallback_scores[raw_name].pop(0)
        elif score_val is None and mol_id in fallback_scores and fallback_scores[mol_id]:
            score_val = fallback_scores[mol_id].pop(0)

        if score_val is None or not math.isfinite(score_val):
            continue
        grouped.setdefault(mol_id, []).append((mol, float(score_val)))

    for mid in grouped:
        grouped[mid].sort(key=lambda pair: pair[1])
    return grouped


class OpenEyeFredAdapter(DockingEngineAdapter):
    """OpenEye FRED (Chemgauss4) docking adapter with Spruce & OMEGA."""

    engine_id = "openeye_fred"
    display_name = "OpenEye FRED (Chemgauss4)"
    short_label = "FRED"
    scoring_name = "Chemgauss4"
    score_unit = "score"
    default_reward_min = -6.0
    default_reward_max = -15.0
    unphysical_score_limit = -35.0
    uses_gpu = False
    citation_keys = ("openeye_fred", "openeye_fred_2012", "openeye_omega")

    def detect_availability(self, cfg: Any | None = None) -> EngineAvailability:
        del cfg
        bins = find_openeye_binaries()
        fred_bin = bins.get("fred")
        oe_dir = fred_bin.parent if fred_bin else None
        lic_path = find_openeye_license(oe_dir)
        bin_strs = {k: str(v) for k, v in bins.items()}
        if lic_path:
            bin_strs["OE_LICENSE"] = str(lic_path)

        if fred_bin is None:
            return EngineAvailability(
                engine_id=self.engine_id,
                display_name=self.display_name,
                short_label=self.short_label,
                scoring_name=self.scoring_name,
                score_unit=self.score_unit,
                uses_gpu=self.uses_gpu,
                installed=False,
                license_ok=bool(lic_path),
                binary_paths=bin_strs,
                detail="OpenEye 'fred' binary not found on PATH or OpenEye install dirs",
                missing_hint=(
                    "Install OpenEye OEDocking/OMEGA/Spruce and set OE_LICENSE "
                    "(academic/commercial license from https://www.eyesopen.com)"
                ),
                default_reward_min=self.default_reward_min,
                default_reward_max=self.default_reward_max,
                unphysical_score_limit=self.unphysical_score_limit,
            )

        env = build_openeye_subprocess_env(oe_dir, lic_path)
        ver = "FRED"
        license_ok = bool(lic_path)
        expiry_note = ""
        try:
            proc = subprocess.run(
                [str(fred_bin), "--help"],
                capture_output=True,
                text=True,
                timeout=10,
                env=env,
                check=False,
            )
            txt = (proc.stdout or "") + "\n" + (proc.stderr or "")
            tl = txt.lower()
            if m_ver := re.search(r"Version:\s*([0-9.]+)", txt):
                ver = f"FRED {m_ver.group(1)}"
            if m_exp := re.search(r"License expires on\s+([^\n]+)", txt):
                expiry_note = f"license valid until {m_exp.group(1).strip().rstrip('.')}"
                license_ok = True
            if any(marker in tl for marker in _OE_LICENSE_ERROR_MARKERS):
                license_ok = False
        except Exception as exc:
            license_ok = False
            expiry_note = str(exc)

        helpers = [t for t in ("oeomega", "spruce") if t in bins]
        helper_str = "+".join(helpers) if helpers else "RDKit confs / manual .oedu"
        detail = (
            f"{ver} ({helper_str}; {expiry_note or 'licensed'})"
            if license_ok
            else f"{ver} found at {fred_bin}, but OE_LICENSE is missing or invalid"
        )
        return EngineAvailability(
            engine_id=self.engine_id,
            display_name=self.display_name,
            short_label=self.short_label,
            scoring_name=self.scoring_name,
            score_unit=self.score_unit,
            uses_gpu=self.uses_gpu,
            installed=True,
            license_ok=license_ok,
            version=ver,
            binary_paths=bin_strs,
            detail=detail,
            missing_hint="Set OE_LICENSE=/path/to/oe_license.txt"
            if not license_ok
            else "",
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
        del receptor_pdbqt
        dock_cfg = getattr(cfg, "docking", cfg)
        manual_oedu = getattr(dock_cfg, "openeye_oedu_path", None) if dock_cfg else None
        oe_dir_out = out_dir / "openeye_receptor"
        oe_dir_out.mkdir(parents=True, exist_ok=True)
        dest_oedu = oe_dir_out / "receptor.oedu"

        if manual_oedu and Path(manual_oedu).expanduser().is_file():
            src_oedu = Path(manual_oedu).expanduser().resolve()
            if src_oedu != dest_oedu.resolve():
                shutil.copyfile(src_oedu, dest_oedu)
            return {
                "receptor_oedu": str(dest_oedu.resolve()),
                "source": "user_oedu",
                "box_center": [float(x) for x in box_center],
                "box_size": [float(x) for x in box_size],
            }

        bins = find_openeye_binaries()
        spruce_bin = bins.get("spruce")
        if spruce_bin is None:
            raise FileNotFoundError(
                "OpenEye 'spruce' binary not found and no openeye_oedu_path provided."
            )
        lic_path = find_openeye_license(spruce_bin.parent)
        if lic_path is None:
            raise RuntimeError(
                "OpenEye OE_LICENSE file not found. Set OE_LICENSE before running FRED."
            )
        env = build_openeye_subprocess_env(spruce_bin.parent, lic_path)

        spruce_cmd: list[str]
        if ref_ligand_sdf is not None and Path(ref_ligand_sdf).is_file():
            cpx_pdb = _write_spruce_complex_pdb(
                Path(receptor_clean_pdb),
                Path(ref_ligand_sdf),
                oe_dir_out / "complex_for_spruce.pdb",
                lig_resname="LIG",
            )
            spruce_cmd = [
                str(spruce_bin),
                "-in",
                str(cpx_pdb),
                "-out",
                str(dest_oedu),
                "-ligand_names",
                "LIG",
                "-add_receptors",
                "true",
                "-warts",
                "false",
            ]
        else:
            site_res = _nearest_protein_site_residue(Path(receptor_clean_pdb), box_center)
            spruce_cmd = [
                str(spruce_bin),
                "-in",
                str(Path(receptor_clean_pdb).resolve()),
                "-out",
                str(dest_oedu),
                "-add_receptors",
                "true",
                "-warts",
                "false",
            ]
            if site_res:
                spruce_cmd.extend(["-site_residue", site_res])

        logger.debug("Running OpenEye Spruce: %s", " ".join(spruce_cmd))
        proc = subprocess.run(
            spruce_cmd,
            cwd=str(oe_dir_out),
            capture_output=True,
            text=True,
            timeout=300,
            env=env,
            check=False,
        )

        # Spruce may write receptor.oedu or a warted *.oedu depending on input chains
        chosen_oedu: Path | None = None
        if dest_oedu.is_file() and dest_oedu.stat().st_size > 0:
            chosen_oedu = dest_oedu
        else:
            oedu_files = sorted(
                (p for p in oe_dir_out.glob("*.oedu") if p.stat().st_size > 0),
                key=lambda p: p.stat().st_size,
                reverse=True,
            )
            if oedu_files:
                chosen_oedu = oedu_files[0]

        if chosen_oedu is None:
            raise RuntimeError(
                f"OpenEye Spruce failed to produce a receptor .oedu "
                f"(rc={proc.returncode}): {(proc.stderr or proc.stdout)[-500:]}"
            )

        return {
            "receptor_oedu": str(chosen_oedu.resolve()),
            "source": "spruce",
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
        del workers, max_gpu_memory_mb
        bins = find_openeye_binaries()
        fred_bin = bins.get("fred")
        if fred_bin is None:
            raise FileNotFoundError("OpenEye 'fred' binary not found.")
        lic_path = find_openeye_license(fred_bin.parent)
        if lic_path is None:
            raise RuntimeError("OpenEye OE_LICENSE file not found.")
        env = build_openeye_subprocess_env(fred_bin.parent, lic_path)

        oedu_path = Path(receptor_artifacts["receptor_oedu"])
        if not oedu_path.is_file():
            raise FileNotFoundError(f"OpenEye receptor .oedu missing: {oedu_path}")

        dock_cfg = getattr(cfg, "docking", cfg)
        if stage_context == "stage3":
            resolution = str(
                getattr(dock_cfg, "fred_stage3_resolution", "Standard") or "Standard"
            )
            max_confs = int(getattr(dock_cfg, "fred_stage3_max_confs", 50) or 50)
        elif stage_context in ("stage1", "stage5"):
            resolution = str(
                getattr(dock_cfg, "fred_stage5_resolution", "High") or "High"
            )
            max_confs = int(getattr(dock_cfg, "fred_stage5_max_confs", 200) or 200)
        else:
            resolution = "High" if mode == "detail" else "Standard"
            max_confs = 200 if mode == "detail" else 50

        out_dir.mkdir(parents=True, exist_ok=True)
        sdf_out_dir = out_dir / "sdf_poses"
        smi_path = out_dir / "input_ligands.smi"
        prot_pairs: list[tuple[str, str]] = []
        lig_by_id = {lig.mol_id: lig for lig in ligands}

        for lig in ligands:
            p_smi = lig.protonated_smiles or protonate_smiles_at_ph(lig.smiles, ph=ph)
            prot_pairs.append((lig.mol_id, p_smi))

        smi_path.write_text(
            "\n".join(f"{smi} {mid}" for mid, smi in prot_pairs) + "\n",
            encoding="utf-8",
        )

        # 1. Conformer ensemble via oeomega pose (fallback: RDKit ETKDGv3 multi-conf SDF)
        dbase_path: Path | None = None
        omega_bin = bins.get("oeomega")
        if omega_bin is not None:
            oeb_confs = out_dir / "confs.oeb.gz"
            omega_cmd = [
                str(omega_bin),
                "pose",
                "-in",
                str(smi_path),
                "-out",
                str(oeb_confs),
                "-maxConfs",
                str(max(5, max_confs)),
                "-strictStereo",
                "false",
                "-prefix",
                "omega_batch",
            ]
            logger.debug("Running OpenEye OMEGA: %s", " ".join(omega_cmd))
            oproc = subprocess.run(
                omega_cmd,
                cwd=str(out_dir),
                capture_output=True,
                text=True,
                timeout=900,
                env=env,
                check=False,
            )
            if oeb_confs.is_file() and oeb_confs.stat().st_size > 0:
                dbase_path = oeb_confs
            else:
                logger.warning(
                    "oeomega failed (rc=%d), falling back to RDKit multi-conf SDF: %s",
                    oproc.returncode,
                    (oproc.stderr or oproc.stdout)[-300:],
                )

        if dbase_path is None:
            dbase_path = _generate_rdkit_multiconf_sdf(
                prot_pairs,
                out_dir / "confs_rdkit.sdf",
                max_confs=max_confs,
                seed=seed,
            )

        # 2. Batched FRED docking
        docked_sdf = out_dir / "fred_docked.sdf"
        score_file = out_dir / "fred_scores.txt"
        fred_cmd = build_fred_command(
            fred_bin=fred_bin,
            receptor_oedu=oedu_path,
            dbase_path=dbase_path,
            docked_sdf=docked_sdf,
            score_file=score_file,
            num_modes=num_modes,
            dock_resolution=resolution,
        )
        logger.debug("Running OpenEye FRED: %s", " ".join(fred_cmd))
        fproc = subprocess.run(
            fred_cmd,
            cwd=str(out_dir),
            capture_output=True,
            text=True,
            timeout=1800,
            env=env,
            check=False,
        )
        if fproc.returncode != 0 and not docked_sdf.is_file():
            logger.warning(
                "FRED exited with code %d: %s",
                fproc.returncode,
                (fproc.stderr or fproc.stdout)[-400:],
            )

        parsed = parse_fred_docked_sdf(
            docked_sdf,
            known_mol_ids=set(lig_by_id.keys()),
            score_file=score_file,
        )

        results: dict[str, DockingResult] = {}
        for lig in ligands:
            mid = lig.mol_id
            pairs = parsed.get(mid) or []
            if not pairs:
                results[mid] = DockingResult(
                    mol_id=mid,
                    engine_id=self.engine_id,
                    error="fred_docking_failed",
                )
                continue

            pairs = pairs[: max(1, int(num_modes))]
            mols = [m for m, _ in pairs]
            scores = [sc for _, sc in pairs]
            best_score = float(scores[0])
            multi_sdf: Path | None = None
            top_sdf: Path | None = None
            pose_modes: list[PoseMode] = []

            if export_poses:
                multi_sdf = sdf_out_dir / f"{mid}_{self.engine_id}_modes.sdf"
                top_sdf = sdf_out_dir / f"{mid}_top1.sdf"
                pose_modes = write_canonical_modes_sdf(
                    mols,
                    scores,
                    out_multi_sdf=multi_sdf,
                    out_top_sdf=top_sdf,
                    engine_id=self.engine_id,
                    scoring_name=self.scoring_name,
                    score_unit=self.score_unit,
                    mol_id=mid,
                    template_smiles=lig.smiles,
                )
            else:
                pose_modes = [
                    PoseMode(mode=i + 1, score=sc) for i, sc in enumerate(scores)
                ]

            results[mid] = DockingResult(
                mol_id=mid,
                engine_id=self.engine_id,
                best_score=best_score,
                modes=pose_modes,
                multi_pose_sdf_path=multi_sdf,
                top_pose_sdf_path=top_sdf,
                raw_output_path=docked_sdf if docked_sdf.is_file() else None,
            )

        return results
