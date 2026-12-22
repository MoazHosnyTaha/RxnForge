"""Stage 1: Automated Target Prep, Box Definition & Uni-Dock Redocking Validation."""

from __future__ import annotations

import json
import logging
import math
import shutil
import subprocess
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import requests
from Bio.PDB import PDBIO, MMCIFParser, PDBParser, Select
from Bio.PDB.PDBExceptions import PDBConstructionWarning
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rich.panel import Panel
from rich.table import Table

from rxnforge.config import PipelineState, StudioConfig
from rxnforge.docking import LigandInput, get_docking_engine
from rxnforge.ui import (
    PresetOption,
    console,
    error_panel,
    info_panel,
    prompt_checkbox,
    prompt_confirm,
    prompt_preset_param,
    prompt_select,
    prompt_text,
    stage_banner,
)
from rxnforge.utils.docking import (
    compute_safe_gpu_memory_mb,
    compute_symmetry_rmsd,
    mol_to_pdbqt,
    protonate_smiles_at_ph,
)

logger = logging.getLogger(__name__)
RDLogger.DisableLog("rdApp.*")

# Common crystallization solvents, buffers, salts, and cryoprotectants to ignore
SOLVENT_BUFFER_RESNAMES: frozenset[str] = frozenset(
    {
        "HOH",
        "WAT",
        "DOD",
        "SOL",
        "DMS",
        "DMSO",
        "GOL",
        "EDO",
        "PEG",
        "PGE",
        "PG4",
        "1PE",
        "2PE",
        "P6G",
        "PE4",
        "PE8",
        "SO4",
        "PO4",
        "SUL",
        "CL",
        "NA",
        "K",
        "IOD",
        "BR",
        "F",
        "NO3",
        "ACT",
        "ACY",
        "FMT",
        "CIT",
        "MES",
        "EPE",
        "HEP",
        "TRS",
        "MPD",
        "BME",
        "IPA",
        "EOH",
        "MOH",
        "ACE",
        "SCN",
        "TAR",
        "TLA",
        "BOG",
        "LDA",
        "UNX",
        "UNL",
        "BU1",
        "PG0",
        "MRD",
        "BCT",
        "FLC",
        "MLI",
        "AZI",
        "NHE",
        "IMD",
        "PCA",
    }
)

METAL_COFACTOR_RESNAMES: frozenset[str] = frozenset(
    {
        "ZN",
        "MG",
        "MN",
        "FE",
        "FE2",
        "CA",
        "CU",
        "CU1",
        "CO",
        "NI",
        "CD",
        "HG",
        "MO",
        "W",
        "HEM",
        "HEC",
        "HEA",
        "FAD",
        "FMN",
        "NAD",
        "NAP",
        "NDP",
        "NAI",
        "ATP",
        "ADP",
        "AMP",
        "GTP",
        "GDP",
        "ANP",
        "ACP",
        "GNP",
        "SAM",
        "SAH",
        "PLP",
        "COA",
        "ACO",
        "TPP",
        "SF4",
        "FES",
        "F3S",
    }
)

MODIFIED_AA_RESNAMES: frozenset[str] = frozenset(
    {"MSE", "SEP", "TPO", "PTR", "CSO", "CSD", "CME", "MLY", "KCX", "HYP", "LLP", "ALY"}
)


@dataclass
class ChainInfo:
    chain_id: str
    residue_count: int
    atom_count: int


@dataclass
class LigandInfo:
    resname: str
    chain_id: str
    resseq: int
    icode: str
    heavy_atom_count: int
    centroid: list[float]
    category: str  # "ligand" | "metal_cofactor" | "solvent"
    ccd_name: str = ""

    @property
    def key(self) -> str:
        return f"{self.chain_id}:{self.resname}:{self.resseq}"


@dataclass
class WaterInfo:
    chain_id: str
    resseq: int
    min_dist_to_ligand: float

    @property
    def key(self) -> str:
        return f"{self.chain_id}:{self.resseq}"


@dataclass
class StructureSummary:
    chains: list[ChainInfo] = field(default_factory=list)
    ligands: list[LigandInfo] = field(default_factory=list)
    metals_cofactors: list[LigandInfo] = field(default_factory=list)
    solvents_ignored: int = 0
    water_count: int = 0


def _fetch_pdbe_sifts_uniprots(
    pdb_id: str,
) -> tuple[dict[str, list[str]], set[str]]:
    """Query PDBe SIFTS for all UniProt accessions mapped by PDB author ``chain_id``.

    Returns ``(chains_to_uniprots, human_accessions)``. Strictly uses author
    ``chain_id`` (not ``struct_asym_id``) so keys match BioPython / Stage 1 chains.
    """
    pid_low = pdb_id.lower().strip()
    chains_map: dict[str, list[str]] = {}
    human_accs: set[str] = set()
    try:
        resp = requests.get(
            f"https://www.ebi.ac.uk/pdbe/api/mappings/uniprot/{pid_low}",
            timeout=8,
        )
        if resp.status_code != 200:
            return chains_map, human_accs
        u_dict = resp.json().get(pid_low, {}).get("UniProt", {}) or {}
        for acc_raw, info in u_dict.items():
            acc = str(acc_raw).strip().upper()
            if not acc or not isinstance(info, dict):
                continue
            name_str = str(info.get("name") or "").upper()
            if name_str.endswith("_HUMAN"):
                human_accs.add(acc)
            for mapping in info.get("mappings") or []:
                ch = str(mapping.get("chain_id") or "").strip()
                if not ch:
                    continue
                lst = chains_map.setdefault(ch, [])
                if acc not in lst:
                    lst.append(acc)
    except Exception as exc:
        logger.debug("PDBe SIFTS UniProt lookup skipped for %s: %s", pdb_id, exc)
    return chains_map, human_accs


def fetch_rcsb_metadata(pdb_id: str) -> dict[str, Any]:
    """Query RCSB REST + PDBe SIFTS for title, resolution, UniProt IDs, and ligands."""
    pid = pdb_id.upper().strip()
    meta: dict[str, Any] = {
        "pdb_id": pid,
        "title": "",
        "method": "",
        "resolution": None,
        "uniprot_ids": [],
        "chains_to_uniprot": {},
        "chains_to_uniprots": {},
        "ligand_names": {},
    }
    chains_acc: dict[str, list[str]] = {}
    all_accs: list[str] = []
    human_accs: set[str] = set()

    def _add_acc(acc: str, chains: list[str]) -> None:
        u = str(acc or "").strip().upper()
        if not u:
            return
        if u not in all_accs:
            all_accs.append(u)
        for ch in chains:
            lst = chains_acc.setdefault(ch, [])
            if u not in lst:
                lst.append(u)

    try:
        resp = requests.get(
            f"https://data.rcsb.org/rest/v1/core/entry/{pid}",
            timeout=15,
        )
        if resp.status_code == 200:
            data = resp.json()
            meta["title"] = data.get("struct", {}).get("title", "")
            exptl = data.get("exptl", [])
            if exptl:
                meta["method"] = exptl[0].get("method", "")
            res_list = data.get("rcsb_entry_info", {}).get("resolution_combined")
            if isinstance(res_list, list) and res_list:
                meta["resolution"] = float(res_list[0])

            info = data.get("rcsb_entry_info", {})
            n_poly = int(info.get("polymer_entity_count", 0) or 0)
            for idx in range(1, min(n_poly, 12) + 1):
                p_resp = requests.get(
                    f"https://data.rcsb.org/rest/v1/core/polymer_entity/{pid}/{idx}",
                    timeout=10,
                )
                if p_resp.status_code != 200:
                    continue
                p_data = p_resp.json()
                strands_raw = p_data.get("entity_poly", {}).get("pdbx_strand_id", "")
                strands = [s.strip() for s in strands_raw.split(",") if s.strip()]

                cid_blk = (
                    p_data.get("rcsb_polymer_entity_container_identifiers", {}) or {}
                )
                ent_uids: list[str] = list(cid_blk.get("uniprot_ids") or [])
                for ref_i in cid_blk.get("reference_sequence_identifiers") or []:
                    if str(
                        ref_i.get("database_name") or ""
                    ).lower() == "uniprot" and ref_i.get("database_accession"):
                        ent_uids.append(str(ref_i["database_accession"]))
                for aln in p_data.get("rcsb_polymer_entity_align") or []:
                    if str(
                        aln.get("reference_database_name") or ""
                    ).lower() == "uniprot" and aln.get("reference_database_accession"):
                        ent_uids.append(str(aln["reference_database_accession"]))

                # Check if entity is exclusively Homo sapiens to prioritize human accs
                src_orgs = [
                    str(o.get("ncbi_scientific_name") or "").lower()
                    for o in (p_data.get("rcsb_entity_source_organism") or [])
                ]
                is_pure_human = bool(src_orgs) and all(
                    "homo sapiens" in o for o in src_orgs
                )
                for uid in ent_uids:
                    _add_acc(uid, strands)
                    if is_pure_human:
                        human_accs.add(uid.strip().upper())

            n_nonpoly = int(info.get("nonpolymer_entity_count", 0) or 0)
            for idx in range(1, min(n_nonpoly, 20) + 1):
                np_resp = requests.get(
                    f"https://data.rcsb.org/rest/v1/core/nonpolymer_entity/{pid}/{idx}",
                    timeout=10,
                )
                if np_resp.status_code != 200:
                    continue
                np_data = np_resp.json()
                comp_id = np_data.get("pdbx_entity_nonpoly", {}).get("comp_id", "")
                comp_name = np_data.get("pdbx_entity_nonpoly", {}).get("name", "")
                if comp_id:
                    meta["ligand_names"][comp_id.upper()] = comp_name
    except Exception as exc:
        logger.warning("RCSB metadata query failed for %s: %s", pid, exc)

    # Merge PDBe SIFTS mappings (captures chimeric UniProt IDs omitted by RCSB, e.g. 5IJ7)
    sifts_chains, sifts_human = _fetch_pdbe_sifts_uniprots(pid)
    human_accs.update(sifts_human)
    for ch, acc_list in sifts_chains.items():
        for acc in acc_list:
            _add_acc(acc, [ch])

    # Prioritize human accessions first while preserving deterministic order
    def _prioritize(uids: list[str]) -> list[str]:
        return sorted(uids, key=lambda u: (0 if u in human_accs else 1, uids.index(u)))

    meta["uniprot_ids"] = _prioritize(all_accs)
    for ch, u_list in chains_acc.items():
        ordered = _prioritize(u_list)
        meta["chains_to_uniprots"][ch] = ordered
        if ordered:
            meta["chains_to_uniprot"][ch] = ordered[0]
    return meta


def download_pdb_structure(pdb_id: str, out_dir: Path) -> Path:
    """Download ``{PDB_ID}.pdb`` from RCSB, falling back to ``.cif`` if unavailable."""
    pid = pdb_id.upper().strip()
    out_dir.mkdir(parents=True, exist_ok=True)
    pdb_path = out_dir / f"{pid}.pdb"
    if pdb_path.is_file() and pdb_path.stat().st_size > 200:
        return pdb_path

    url_pdb = f"https://files.rcsb.org/download/{pid}.pdb"
    resp = requests.get(url_pdb, timeout=30)
    if resp.status_code == 200 and len(resp.text) > 200 and "ATOM" in resp.text:
        pdb_path.write_text(resp.text, encoding="utf-8")
        return pdb_path

    cif_path = out_dir / f"{pid}.cif"
    url_cif = f"https://files.rcsb.org/download/{pid}.cif"
    resp_cif = requests.get(url_cif, timeout=30)
    if resp_cif.status_code == 200 and len(resp_cif.text) > 200:
        cif_path.write_text(resp_cif.text, encoding="utf-8")
        return cif_path

    raise RuntimeError(
        f"Failed to download PDB/mmCIF structure for '{pid}' from RCSB "
        f"(HTTP PDB={resp.status_code}, CIF={resp_cif.status_code})."
    )


def load_structure(struct_path: Path) -> Any:
    """Load a ``.pdb`` or ``.cif`` file with BioPython (silencing benign warnings)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PDBConstructionWarning)
        if struct_path.suffix.lower() in (".cif", ".mmcif"):
            parser = MMCIFParser(QUIET=True)
        else:
            parser = PDBParser(QUIET=True)
        return parser.get_structure(struct_path.stem, str(struct_path))


def _resolve_atom_best_altloc(atom: Any) -> Any:
    """Return the deterministic highest-occupancy altloc atom if disordered."""
    if not atom.is_disordered():
        return atom
    if hasattr(atom, "disordered_get_list"):
        candidates = list(atom.disordered_get_list())
    else:
        # BioPython PDBIO.save() unpacks DisorderedAtom and passes child Atom
        # objects whose is_disordered() is True without disordered_get_list().
        parent = atom.get_parent()
        if parent is not None and atom.get_name() in parent:
            container = parent[atom.get_name()]
            if hasattr(container, "disordered_get_list"):
                candidates = list(container.disordered_get_list())
            else:
                return atom
        else:
            return atom
    if not candidates:
        return atom
    candidates.sort(
        key=lambda a: (
            -(float(a.get_occupancy()) if a.get_occupancy() is not None else 0.0),
            str(a.get_altloc() or " "),
        )
    )
    return candidates[0]


def inspect_structure(
    structure: Any,
    ligand_names: dict[str, str] | None = None,
) -> StructureSummary:
    """Detect polymer chains, co-crystal organic ligands, metals/cofactors, and waters."""
    model = next(iter(structure.get_models()))
    summary = StructureSummary()
    names = ligand_names or {}

    for chain in model:
        poly_res = 0
        poly_atoms = 0
        for res in chain:
            hetflag, resseq, icode = res.id
            resname = res.get_resname().strip().upper()
            if hetflag == " ":
                poly_res += 1
                poly_atoms += sum(1 for _ in res.get_atoms())
                continue

            if resname in ("HOH", "WAT", "DOD", "SOL"):
                summary.water_count += 1
                continue

            if resname in MODIFIED_AA_RESNAMES:
                poly_res += 1
                poly_atoms += sum(1 for _ in res.get_atoms())
                continue

            coords = []
            for atom in res.get_atoms():
                best = _resolve_atom_best_altloc(atom)
                elem = (best.element or "").strip().upper()
                if elem != "H":
                    coords.append(best.get_coord())
            heavy_n = len(coords)
            if heavy_n == 0:
                continue
            centroid = np.mean(np.asarray(coords, dtype=float), axis=0).tolist()

            if resname in METAL_COFACTOR_RESNAMES:
                summary.metals_cofactors.append(
                    LigandInfo(
                        resname=resname,
                        chain_id=chain.id,
                        resseq=int(resseq),
                        icode=str(icode).strip(),
                        heavy_atom_count=heavy_n,
                        centroid=[round(x, 3) for x in centroid],
                        category="metal_cofactor",
                        ccd_name=names.get(resname, ""),
                    )
                )
            elif resname in SOLVENT_BUFFER_RESNAMES:
                summary.solvents_ignored += 1
            elif heavy_n >= 6:
                summary.ligands.append(
                    LigandInfo(
                        resname=resname,
                        chain_id=chain.id,
                        resseq=int(resseq),
                        icode=str(icode).strip(),
                        heavy_atom_count=heavy_n,
                        centroid=[round(x, 3) for x in centroid],
                        category="ligand",
                        ccd_name=names.get(resname, ""),
                    )
                )
            else:
                summary.solvents_ignored += 1

        if poly_res > 0:
            summary.chains.append(
                ChainInfo(
                    chain_id=chain.id,
                    residue_count=poly_res,
                    atom_count=poly_atoms,
                )
            )

    summary.ligands.sort(key=lambda x: (-x.heavy_atom_count, x.chain_id, x.resseq))
    return summary


def find_binding_site_waters(
    structure: Any,
    ref_ligand: LigandInfo,
    selected_chains: list[str],
    cutoff_angstrom: float = 4.0,
) -> list[WaterInfo]:
    """Find crystallographic waters within ``cutoff_angstrom`` of the reference ligand."""
    model = next(iter(structure.get_models()))
    lig_coords = []
    if ref_ligand.chain_id in model:
        for res in model[ref_ligand.chain_id]:
            if (
                res.id[0] != " "
                and res.get_resname().strip().upper() == ref_ligand.resname
                and int(res.id[1]) == ref_ligand.resseq
            ):
                for atom in res.get_atoms():
                    best = _resolve_atom_best_altloc(atom)
                    if (best.element or "").strip().upper() != "H":
                        lig_coords.append(best.get_coord())
    if not lig_coords:
        return []
    lig_arr = np.asarray(lig_coords, dtype=float)

    waters: list[WaterInfo] = []
    chain_set = set(selected_chains)
    for chain in model:
        if chain_set and chain.id not in chain_set:
            continue
        for res in chain:
            if res.get_resname().strip().upper() not in ("HOH", "WAT", "DOD"):
                continue
            w_coords = [
                _resolve_atom_best_altloc(a).get_coord()
                for a in res.get_atoms()
                if (_resolve_atom_best_altloc(a).element or "").strip().upper() != "H"
            ]
            if not w_coords:
                continue
            dists = np.linalg.norm(
                lig_arr[:, None, :] - np.asarray(w_coords, dtype=float)[None, :, :],
                axis=-1,
            )
            min_d = float(dists.min())
            if min_d <= cutoff_angstrom:
                waters.append(
                    WaterInfo(
                        chain_id=chain.id,
                        resseq=int(res.id[1]),
                        min_dist_to_ligand=round(min_d, 2),
                    )
                )
    waters.sort(key=lambda w: w.min_dist_to_ligand)
    return waters


_HEAVY_HD_ELEMENTS: frozenset[str] = frozenset(
    {"HG", "HF", "HO", "HE", "HS", "DY", "DB", "DS"}
)


def _is_hydrogen_atom(atom: Any) -> bool:
    """Safely detect deposited H/D atoms without stripping HETATM metals (e.g. HG)."""
    el = (getattr(atom, "element", None) or "").strip().upper()
    if el:
        return el in ("H", "D")
    name = (atom.get_name() or "").strip().upper()
    stripped = name.lstrip("0123456789")
    if not stripped:
        return False
    parent = atom.get_parent()
    is_het = bool(parent is not None and getattr(parent, "id", (" ",))[0] != " ")
    if is_het and stripped[:2] in _HEAVY_HD_ELEMENTS:
        return False
    return stripped.startswith(("H", "D"))


class _ReceptorSelect(Select):
    """BioPython selector keeping chosen chains, metals, waters, and best altlocs."""

    def __init__(
        self,
        chains: set[str],
        keep_metals: set[str],
        keep_waters: set[str],
        exclude_ligand_key: str | None = None,
    ) -> None:
        self.chains = chains
        self.keep_metals = keep_metals
        self.keep_waters = keep_waters
        self.exclude_ligand_key = exclude_ligand_key

    def accept_model(self, model: Any) -> int:
        return 1 if model.id == 0 else 0

    def accept_chain(self, chain: Any) -> int:
        return 1 if chain.id in self.chains else 0

    def accept_residue(self, residue: Any) -> int:
        hetflag, resseq, _ = residue.id
        resname = residue.get_resname().strip().upper()
        chain_id = residue.get_parent().id
        key = f"{chain_id}:{resname}:{int(resseq)}"
        if self.exclude_ligand_key and key == self.exclude_ligand_key:
            return 0
        if hetflag == " " or resname in MODIFIED_AA_RESNAMES:
            return 1
        if key in self.keep_metals:
            return 1
        if (
            resname in ("HOH", "WAT", "DOD")
            and f"{chain_id}:{int(resseq)}" in self.keep_waters
        ):
            return 1
        return 0

    def accept_atom(self, atom: Any) -> int:
        if _is_hydrogen_atom(atom):
            return 0
        if not atom.is_disordered():
            return 1
        best = _resolve_atom_best_altloc(atom)
        return 1 if (atom is best or atom.get_altloc() == best.get_altloc()) else 0


class _SingleLigandSelect(Select):
    """BioPython selector extracting a single reference ligand with best altlocs."""

    def __init__(self, chain_id: str, resname: str, resseq: int) -> None:
        self.chain_id = chain_id
        self.resname = resname.upper()
        self.resseq = int(resseq)

    def accept_model(self, model: Any) -> int:
        return 1 if model.id == 0 else 0

    def accept_chain(self, chain: Any) -> int:
        return 1 if chain.id == self.chain_id else 0

    def accept_residue(self, residue: Any) -> int:
        hetflag, resseq, _ = residue.id
        return int(
            hetflag != " "
            and residue.get_resname().strip().upper() == self.resname
            and int(resseq) == self.resseq
        )

    def accept_atom(self, atom: Any) -> int:
        if _is_hydrogen_atom(atom):
            return 0
        if not atom.is_disordered():
            return 1
        best = _resolve_atom_best_altloc(atom)
        return 1 if (atom is best or atom.get_altloc() == best.get_altloc()) else 0


def _strip_altloc_column(pdb_path: Path) -> None:
    """Clear altloc indicators in ATOM/HETATM records so PDBFixer/Meeko read cleanly."""
    lines = pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    cleaned = []
    for line in lines:
        if line.startswith(("ATOM  ", "HETATM")) and len(line) > 16 and line[16] != " ":
            line = line[:16] + " " + line[17:]
        cleaned.append(line)
    pdb_path.write_text("\n".join(cleaned) + "\n", encoding="utf-8")


def _sanitize_clashing_oxt(
    pdb_path: Path,
    *,
    min_ca_oxt_dist: float = 1.95,
    min_o_oxt_dist: float = 1.85,
) -> list[tuple[str, str]]:
    """Remove PDBFixer-placed C-terminal OXT/HXT atoms that clash with CA or O."""
    lines = pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    ca_coords: dict[tuple[str, str], tuple[float, float, float]] = {}
    o_coords: dict[tuple[str, str], tuple[float, float, float]] = {}
    oxt_coords: dict[tuple[str, str], tuple[float, float, float]] = {}

    for line in lines:
        if not line.startswith("ATOM  ") or len(line) < 54:
            continue
        aname = line[12:16].strip().upper()
        if aname not in ("CA", "O", "OXT"):
            continue
        key = (line[21], line[22:27].strip())
        try:
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError:
            continue
        if aname == "CA":
            ca_coords[key] = xyz
        elif aname == "O":
            o_coords[key] = xyz
        else:
            oxt_coords[key] = xyz

    clashing_keys: set[tuple[str, str]] = set()
    for key, (ox, oy, oz) in oxt_coords.items():
        if key in ca_coords:
            cx, cy, cz = ca_coords[key]
            d_ca = math.sqrt((ox - cx) ** 2 + (oy - cy) ** 2 + (oz - cz) ** 2)
            if d_ca < min_ca_oxt_dist:
                clashing_keys.add(key)
                logger.warning(
                    "Removing clashing PDBFixer C-terminal OXT on %s:%s "
                    "(dist(CA,OXT)=%.3f Å < %.2f Å).",
                    key[0],
                    key[1],
                    d_ca,
                    min_ca_oxt_dist,
                )
                continue
        if key in o_coords:
            bx, by, bz = o_coords[key]
            d_o = math.sqrt((ox - bx) ** 2 + (oy - by) ** 2 + (oz - bz) ** 2)
            if d_o < min_o_oxt_dist:
                clashing_keys.add(key)
                logger.warning(
                    "Removing clashing PDBFixer C-terminal OXT on %s:%s "
                    "(dist(O,OXT)=%.3f Å < %.2f Å).",
                    key[0],
                    key[1],
                    d_o,
                    min_o_oxt_dist,
                )

    if not clashing_keys:
        return []

    filtered: list[str] = []
    for line in lines:
        if line.startswith("ATOM  ") and len(line) >= 27:
            aname = line[12:16].strip().upper()
            key = (line[21], line[22:27].strip())
            if key in clashing_keys and aname in ("OXT", "HXT"):
                continue
        filtered.append(line)
    pdb_path.write_text("\n".join(filtered) + "\n", encoding="utf-8")
    return sorted(clashing_keys)


def prepare_receptor_files(
    structure: Any,
    out_dir: Path,
    *,
    selected_chains: list[str],
    keep_metals: list[str],
    keep_waters: list[str],
    exclude_ligand_key: str | None,
    ph: float = 7.4,
    add_missing_residues: bool = False,
) -> tuple[Path, Path, dict[str, str]]:
    """Clean, repair, protonate, and write ``receptor_clean.pdb`` + ``receptor.pdbqt``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_pdb = out_dir / "receptor_raw.pdb"
    clean_pdb = out_dir / "receptor_clean.pdb"
    receptor_pdbqt = out_dir / "receptor.pdbqt"

    io = PDBIO()
    io.set_structure(structure)
    io.save(
        str(raw_pdb),
        _ReceptorSelect(
            chains=set(selected_chains),
            keep_metals=set(keep_metals),
            keep_waters=set(keep_waters),
            exclude_ligand_key=exclude_ligand_key,
        ),
    )
    _strip_altloc_column(raw_pdb)

    backends: dict[str, str] = {"repair": "raw", "pdbqt": "none"}

    # Step A: Repair heavy atoms & add hydrogens at physiological pH
    pdbfixer_bin = shutil.which("pdbfixer")
    repaired = False
    if pdbfixer_bin:
        cmd = [
            pdbfixer_bin,
            str(raw_pdb),
            f"--output={clean_pdb}",
            "--add-atoms=all",
            "--keep-heterogens=all",
            "--replace-nonstandard",
            f"--ph={ph:.2f}",
        ]
        if add_missing_residues:
            cmd.append("--add-residues")
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=180, check=False
        )
        if (
            proc.returncode == 0
            and clean_pdb.is_file()
            and clean_pdb.stat().st_size > 200
        ):
            _sanitize_clashing_oxt(clean_pdb)
            repaired = True
            backends["repair"] = "pdbfixer"
        else:
            logger.warning(
                "pdbfixer failed (rc=%d): %s", proc.returncode, proc.stderr[-400:]
            )

    if not repaired and shutil.which("obabel"):
        proc = subprocess.run(
            [
                "obabel",
                "-ipdb",
                str(raw_pdb),
                "-opdb",
                "-O",
                str(clean_pdb),
                "-p",
                f"{ph:.2f}",
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if (
            proc.returncode == 0
            and clean_pdb.is_file()
            and clean_pdb.stat().st_size > 200
        ):
            repaired = True
            backends["repair"] = "obabel"
        else:
            logger.warning("obabel receptor protonation failed: %s", proc.stderr[-300:])

    if not repaired:
        shutil.copyfile(raw_pdb, clean_pdb)
        backends["repair"] = "biopython_unrepaired"

    # Step B: Convert receptor to PDBQT (Meeko preferred with safe fallbacks, then obabel)
    pdbqt_ok = False
    mk_rec = shutil.which("mk_prepare_receptor.py")
    has_retained_het = bool(keep_metals or keep_waters)

    if mk_rec:
        attempts: list[list[str]] = [
            [
                mk_rec,
                "--read_pdb",
                str(clean_pdb),
                "-p",
                str(receptor_pdbqt),
                "--default_altloc",
                "A",
            ],
        ]
        if not has_retained_het:
            # Use -x (--delete_bad_res) only when no metals/waters are retained
            attempts.append(
                [
                    mk_rec,
                    "--read_pdb",
                    str(clean_pdb),
                    "-p",
                    str(receptor_pdbqt),
                    "--default_altloc",
                    "A",
                    "-x",
                ]
            )
            attempts.append(
                [
                    mk_rec,
                    "--read_pdb",
                    str(clean_pdb),
                    "-p",
                    str(receptor_pdbqt),
                    "--default_altloc",
                    "A",
                    "-x",
                    "--forgive_extra_bonds",
                ]
            )
        for idx, cmd in enumerate(attempts):
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=120, check=False
            )
            if (
                proc.returncode == 0
                and receptor_pdbqt.is_file()
                and receptor_pdbqt.stat().st_size > 200
            ):
                pdbqt_ok = True
                backends["pdbqt"] = "meeko" if idx == 0 else "meeko_safe_fallback"
                break
            logger.warning(
                "mk_prepare_receptor.py attempt %d failed (rc=%d): %s",
                idx + 1,
                proc.returncode,
                (proc.stderr or proc.stdout)[-400:],
            )

    if not pdbqt_ok and shutil.which("obabel"):
        proc = subprocess.run(
            [
                "obabel",
                "-ipdb",
                str(clean_pdb),
                "-opdbqt",
                "-O",
                str(receptor_pdbqt),
                "-xr",
                "--partialcharge",
                "gasteiger",
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if (
            proc.returncode == 0
            and receptor_pdbqt.is_file()
            and receptor_pdbqt.stat().st_size > 200
        ):
            pdbqt_ok = True
            backends["pdbqt"] = "obabel"
        else:
            logger.error("obabel receptor PDBQT fallback failed: %s", proc.stderr[-400:])

    if not pdbqt_ok:
        raise RuntimeError(
            "Failed to convert receptor to PDBQT with both Meeko and Open Babel. "
            "Check pipeline.log for details."
        )

    return clean_pdb, receptor_pdbqt, backends


def fetch_ccd_template_mol(ccd_id: str) -> tuple[Chem.Mol | None, str | None]:
    """Fetch ideal SMILES or SDF from RCSB CCD for ligand bond-order repair."""
    cid = ccd_id.upper().strip()
    try:
        resp = requests.get(
            f"https://data.rcsb.org/rest/v1/core/chemcomp/{cid}",
            timeout=15,
        )
        if resp.status_code == 200:
            desc = resp.json().get("rcsb_chem_comp_descriptor", {})
            smi = desc.get("smilesstereo") or desc.get("smiles")
            if smi:
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:
                    return mol, Chem.MolToSmiles(mol, isomericSmiles=True)
    except Exception as exc:
        logger.debug("RCSB chemcomp SMILES fetch failed for %s: %s", cid, exc)

    try:
        resp = requests.get(
            f"https://files.rcsb.org/ligands/download/{cid}_ideal.sdf",
            timeout=15,
        )
        if resp.status_code == 200 and "M  END" in resp.text:
            mol = Chem.MolFromMolBlock(resp.text, removeHs=True)
            if mol is not None:
                return mol, Chem.MolToSmiles(mol, isomericSmiles=True)
    except Exception as exc:
        logger.debug("RCSB ideal SDF fetch failed for %s: %s", cid, exc)

    return None, None


def prepare_reference_ligand(
    structure: Any,
    ref_ligand: LigandInfo,
    out_dir: Path,
    *,
    protonate_ligands: bool = True,
    ph: float = 7.4,
) -> tuple[Path, Path, Chem.Mol, str]:
    """Extract reference ligand, repair CCD bond orders, protonate, write SDF/PDBQT."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_pdb = out_dir / "ref_ligand_raw.pdb"
    crystal_sdf = out_dir / "ref_ligand_crystal.sdf"
    ref_pdbqt = out_dir / "ref_ligand.pdbqt"

    io = PDBIO()
    io.set_structure(structure)
    io.save(
        str(raw_pdb),
        _SingleLigandSelect(ref_ligand.chain_id, ref_ligand.resname, ref_ligand.resseq),
    )
    _strip_altloc_column(raw_pdb)

    pdb_mol = Chem.MolFromPDBFile(str(raw_pdb), removeHs=True, sanitize=False)
    tmpl_mol, ccd_smi = fetch_ccd_template_mol(ref_ligand.resname)

    repaired: Chem.Mol | None = None
    if pdb_mol is not None and tmpl_mol is not None:
        try:
            repaired = AllChem.AssignBondOrdersFromTemplate(tmpl_mol, pdb_mol)
            Chem.SanitizeMol(repaired)
            logger.info(
                "Repaired reference ligand %s bond orders from RCSB CCD.",
                ref_ligand.resname,
            )
        except Exception as exc:
            logger.warning(
                "AssignBondOrdersFromTemplate failed for %s (%s); "
                "trying obabel perception.",
                ref_ligand.resname,
                exc,
            )
            repaired = None

    if repaired is None and shutil.which("obabel"):
        tmp_ob_sdf = out_dir / "ref_ligand_ob.sdf"
        cmd = ["obabel", "-ipdb", str(raw_pdb), "-osdf", "-O", str(tmp_ob_sdf)]
        if protonate_ligands:
            cmd.extend(["-p", f"{ph:.2f}"])
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=30, check=False
        )
        if proc.returncode == 0 and tmp_ob_sdf.is_file():
            suppl = Chem.SDMolSupplier(str(tmp_ob_sdf), removeHs=True)
            if len(suppl) > 0 and suppl[0] is not None:
                repaired = suppl[0]
        tmp_ob_sdf.unlink(missing_ok=True)

    if repaired is None:
        if pdb_mol is None:
            raise RuntimeError(
                f"Could not parse extracted reference ligand {ref_ligand.key}."
            )
        Chem.SanitizeMol(pdb_mol)
        repaired = pdb_mol

    neutral_smi = Chem.MolToSmiles(Chem.RemoveHs(repaired), isomericSmiles=True)

    # Consistent pH 7.4 ionization preserving crystallographic 3D heavy-atom coords
    final_mol = repaired
    final_smi = neutral_smi
    if protonate_ligands:
        prot_smi = protonate_smiles_at_ph(neutral_smi, ph=ph)
        prot_tmpl = Chem.MolFromSmiles(prot_smi)
        if prot_tmpl is not None:
            try:
                final_mol = AllChem.AssignBondOrdersFromTemplate(
                    prot_tmpl, Chem.RemoveHs(repaired)
                )
                Chem.SanitizeMol(final_mol)
                final_smi = prot_smi
                logger.info(
                    "Applied consistent pH %.1f protonation to reference ligand.", ph
                )
            except Exception as exc:
                logger.debug(
                    "Template pH charge transfer skipped for %s (%s); "
                    "keeping neutral 3D graph.",
                    ref_ligand.resname,
                    exc,
                )

    mol_h = Chem.AddHs(final_mol, addCoords=True)
    mol_h.SetProp("_Name", f"REF_{ref_ligand.resname}")
    mol_h.SetProp("SMILES", final_smi)
    if ccd_smi:
        mol_h.SetProp("CCD_SMILES", ccd_smi)

    writer = Chem.SDWriter(str(crystal_sdf))
    writer.write(mol_h)
    writer.close()

    ok, backend, err = mol_to_pdbqt(mol_h, ref_pdbqt)
    if not ok:
        raise RuntimeError(
            f"Failed to convert reference ligand to PDBQT ({backend}): {err}"
        )

    return crystal_sdf, ref_pdbqt, mol_h, final_smi


def compute_box_from_mol(
    mol: Chem.Mol,
    *,
    padding: float = 8.0,
    min_size: float = 20.0,
    max_size: float = 26.0,
) -> tuple[list[float], list[float]]:
    """Compute docking box center and clamped dimensions from a 3D ligand Mol."""
    no_h = Chem.RemoveHs(mol)
    conf = no_h.GetConformer()
    coords = np.array(
        [list(conf.GetAtomPosition(i)) for i in range(no_h.GetNumAtoms())],
        dtype=float,
    )
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    center = ((mins + maxs) / 2.0).tolist()
    span = maxs - mins
    size = np.clip(span + float(padding), float(min_size), float(max_size)).tolist()
    return [round(x, 3) for x in center], [round(x, 3) for x in size]


def run_stage1(
    config: StudioConfig,
    state: PipelineState,
    *,
    interactive: bool = True,
) -> dict[str, Any]:
    """Execute Stage 1: Target Prep, Box Calculation & Uni-Dock Redocking Validation."""
    stage_banner(
        1,
        "Target Preparation & Oracle Validation",
        "Fetch structure, clean/protonate receptor & ligand, "
        "define grid box, and verify redocking RMSD.",
    )
    state.mark_started(1)
    s1 = config.stage1
    stage_dir = Path(config.project_dir) / "stage1_target"
    stage_dir.mkdir(parents=True, exist_ok=True)

    try:
        # 1. Input source (PDB ID or local structure)
        if interactive:
            s1.input_mode = prompt_select(
                "How would you like to supply the target receptor structure?",
                [
                    (
                        "Download from RCSB PDB by 4-character PDB ID (Recommended)",
                        "pdb_id",
                    ),
                    ("Use a local .pdb or .cif file", "local_file"),
                ],
                default=s1.input_mode,
                interactive=True,
            )
            if s1.input_mode == "pdb_id":
                s1.pdb_id = prompt_text(
                    "Enter 4-character RCSB PDB ID (e.g., 1KE6, 4WKQ, 1M17):",
                    default=s1.pdb_id or "1KE6",
                    validator=lambda v: (
                        None
                        if len(v.strip()) == 4 and v.strip().isalnum()
                        else "Must be a 4-character alphanumeric PDB ID."
                    ),
                    interactive=True,
                ).upper()
            else:
                s1.local_structure_path = prompt_text(
                    "Enter path to local .pdb or .cif structure:",
                    default=s1.local_structure_path or "",
                    validator=lambda v: (
                        None if Path(v).is_file() else f"File not found: {v}"
                    ),
                    interactive=True,
                )

        # Fetch / load structure + metadata
        metadata: dict[str, Any] = {}
        if s1.input_mode == "pdb_id":
            with console.status(
                f"[cyan]Fetching PDB {s1.pdb_id} & metadata from RCSB...[/]"
            ):
                struct_path = download_pdb_structure(s1.pdb_id, stage_dir)
                metadata = fetch_rcsb_metadata(s1.pdb_id)
            res_str = (
                f"{metadata['resolution']:.2f} Å" if metadata.get("resolution") else "N/A"
            )
            u_str = ", ".join(metadata.get("uniprot_ids") or []) or "N/A"
            info_panel(
                f"RCSB Structure Metadata: {s1.pdb_id}",
                f"[bold]Title:[/] {metadata.get('title') or 'N/A'}\n"
                f"[bold]Method:[/] {metadata.get('method') or 'N/A'}  |  "
                f"[bold]Resolution:[/] {res_str}  |  "
                f"[bold]UniProt ID(s):[/] [green]{u_str}[/]",
                border_style="cyan",
            )
        else:
            assert s1.local_structure_path is not None
            struct_path = Path(s1.local_structure_path).resolve()
            if not struct_path.is_file():
                raise FileNotFoundError(f"Local structure file not found: {struct_path}")
            s1.pdb_id = struct_path.stem.upper()

        structure = load_structure(struct_path)
        summary = inspect_structure(structure, metadata.get("ligand_names"))

        # Display detected chains, candidate ligands, and metals/cofactors
        chain_tbl = Table(title="Detected Polymer Chains", header_style="bold cyan")
        chain_tbl.add_column("Chain", style="bold")
        chain_tbl.add_column("Residues", justify="right")
        chain_tbl.add_column("Atoms", justify="right")
        chain_tbl.add_column("UniProt")
        for ch in summary.chains:
            ch_ups = metadata.get("chains_to_uniprots", {}).get(ch.chain_id)
            up_disp = (
                ", ".join(ch_ups)
                if ch_ups
                else metadata.get("chains_to_uniprot", {}).get(ch.chain_id, "—")
            )
            chain_tbl.add_row(
                ch.chain_id,
                str(ch.residue_count),
                str(ch.atom_count),
                up_disp,
            )
        console.print(chain_tbl)

        if summary.ligands:
            lig_tbl = Table(
                title=(
                    "Detected Co-Crystal Ligands "
                    f"({summary.solvents_ignored} solvent/buffer residues ignored)"
                ),
                header_style="bold green",
            )
            lig_tbl.add_column("Key", style="bold")
            lig_tbl.add_column("Resname")
            lig_tbl.add_column("Chain")
            lig_tbl.add_column("Heavy Atoms", justify="right")
            lig_tbl.add_column("CCD Chemical Name")
            for lig in summary.ligands:
                lig_tbl.add_row(
                    lig.key,
                    lig.resname,
                    lig.chain_id,
                    str(lig.heavy_atom_count),
                    lig.ccd_name[:55] or "—",
                )
            console.print(lig_tbl)

        if summary.metals_cofactors:
            mc_tbl = Table(
                title="Detected Metals & Cofactors", header_style="bold yellow"
            )
            mc_tbl.add_column("Key", style="bold")
            mc_tbl.add_column("Resname")
            mc_tbl.add_column("Chain")
            mc_tbl.add_column("Heavy Atoms", justify="right")
            for mc in summary.metals_cofactors:
                mc_tbl.add_row(mc.key, mc.resname, mc.chain_id, str(mc.heavy_atom_count))
            console.print(mc_tbl)

        # 2. Chain selection
        if not summary.chains:
            raise RuntimeError("No polymer protein chains detected in structure.")

        default_chains = (
            s1.selected_chains if s1.selected_chains else [summary.chains[0].chain_id]
        )
        if interactive and len(summary.chains) > 1:
            picked_chains = prompt_checkbox(
                "Select target polymer chain(s) to keep in the receptor:",
                [
                    (
                        f"Chain {c.chain_id} ({c.residue_count} residues)",
                        c.chain_id,
                        c.chain_id in default_chains,
                    )
                    for c in summary.chains
                ],
                interactive=True,
            )
            s1.selected_chains = picked_chains or [summary.chains[0].chain_id]
        else:
            s1.selected_chains = default_chains

        # Collect ALL UniProt IDs across selected chains (handles chimeric PDBs like 5IJ7)
        selected_chain_uniprot_ids: list[str] = []
        chains_to_u_multi = metadata.get("chains_to_uniprots") or {}
        chains_to_u_single = metadata.get("chains_to_uniprot") or {}
        for ch_id in s1.selected_chains:
            u_list = chains_to_u_multi.get(ch_id) or (
                [chains_to_u_single[ch_id]] if ch_id in chains_to_u_single else []
            )
            for uid in u_list:
                if uid and uid not in selected_chain_uniprot_ids:
                    selected_chain_uniprot_ids.append(uid)
        entry_uniprot_ids: list[str] = list(metadata.get("uniprot_ids") or [])
        if selected_chain_uniprot_ids:
            s1.uniprot_id = selected_chain_uniprot_ids[0]
        elif not s1.uniprot_id and entry_uniprot_ids:
            s1.uniprot_id = entry_uniprot_ids[0]

        # 3. Reference ligand selection (preferring ligands on selected chains)
        chain_ligs = [
            lig for lig in summary.ligands if lig.chain_id in s1.selected_chains
        ]
        candidate_ligs = chain_ligs or summary.ligands
        chosen_ligand: LigandInfo | None = None

        if candidate_ligs:
            # Match existing config if set
            for lig in candidate_ligs:
                if (
                    s1.ref_ligand_resname
                    and lig.resname == s1.ref_ligand_resname.upper()
                    and (
                        s1.ref_ligand_chain is None or lig.chain_id == s1.ref_ligand_chain
                    )
                ):
                    chosen_ligand = lig
                    break
            if chosen_ligand is None:
                chosen_ligand = candidate_ligs[0]

            if interactive:
                lig_choices: list[tuple[str, Any]] = [
                    (
                        f"{lig.key} ({lig.heavy_atom_count} heavy atoms) "
                        f"{lig.ccd_name[:40]}",
                        lig,
                    )
                    for lig in candidate_ligs
                ]
                lig_choices.append(
                    ("Apo / Manual docking box coordinates (no reference ligand)", None)
                )
                chosen_ligand = prompt_select(
                    "Select co-crystallized reference ligand for "
                    "box definition & redocking validation:",
                    lig_choices,
                    default=chosen_ligand,
                    interactive=True,
                )

        if chosen_ligand is not None:
            s1.ref_ligand_resname = chosen_ligand.resname
            s1.ref_ligand_chain = chosen_ligand.chain_id
            s1.ref_ligand_resseq = chosen_ligand.resseq
        else:
            s1.ref_ligand_resname = None
            s1.ref_ligand_chain = None
            s1.ref_ligand_resseq = None

        # 4. Optional retention of catalytic metals/cofactors and binding-site waters
        chain_metals = [
            m for m in summary.metals_cofactors if m.chain_id in s1.selected_chains
        ]
        if interactive and chain_metals:
            info_panel(
                "Catalytic Metals & Cofactors Guidance",
                "Retain catalytic metal ions (e.g., Zn²⁺, Mg²⁺) or obligate cofactors "
                "(NAD/FAD/HEM) if they directly coordinate the ligand "
                "or define the binding pocket.",
                border_style="yellow",
            )
            s1.keep_metals_cofactors = prompt_checkbox(
                "Select metals/cofactors to RETAIN in receptor (unchecked = strip):",
                [
                    (
                        f"{m.key} ({m.ccd_name or m.resname})",
                        m.key,
                        m.key in s1.keep_metals_cofactors,
                    )
                    for m in chain_metals
                ],
                interactive=True,
            )

        if interactive and chosen_ligand is not None:
            pocket_waters = find_binding_site_waters(
                structure, chosen_ligand, s1.selected_chains, cutoff_angstrom=4.0
            )
            if pocket_waters:
                info_panel(
                    "Binding-Site Structural Waters",
                    f"Detected {len(pocket_waters)} water molecule(s) within 4.0 Å "
                    f"of {chosen_ligand.key}. Strip all waters by default unless a "
                    "conserved bridging water mediates key H-bonds.",
                    border_style="yellow",
                )
                s1.keep_waters = prompt_checkbox(
                    "Select any bridging structural waters to RETAIN (default: none):",
                    [
                        (
                            f"HOH {w.key} (min dist: {w.min_dist_to_ligand:.2f} Å)",
                            w.key,
                            w.key in s1.keep_waters,
                        )
                        for w in pocket_waters[:15]
                    ],
                    interactive=True,
                )

        # 5. Physiological pH & protonation policy
        if interactive:
            s1.ph = prompt_preset_param(
                "Physiological pH (Receptor & Ligand Protonation)",
                "Sets protonation/tautomer state for PDBFixer receptor hydrogens and "
                "Open Babel ligand ionization across Stages 1, 3, and 5 so reference "
                "and generated molecules match.",
                [
                    PresetOption(
                        "Physiological pH 7.4 [Recommended]",
                        7.4,
                        "Standard blood/cytosolic pH",
                    ),
                    PresetOption(
                        "Neutral pH 7.0",
                        7.0,
                        "Standard buffer / slightly more neutral His",
                    ),
                    PresetOption(
                        "Acidic pH 6.0", 6.0, "Tumor microenvironment / endosomal pocket"
                    ),
                ],
                default_value=s1.ph,
                parser=float,
                validator=lambda v: (
                    None if 0.0 <= v <= 14.0 else "pH must be between 0 and 14."
                ),
                custom_hint="Enter pH (0.0–14.0)",
                interactive=True,
            )
            config.ligand_ph = s1.ph
            config.protonate_ligands = prompt_confirm(
                f"Apply consistent pH {s1.ph:.1f} ligand protonation (via Open Babel) "
                "across Stages 1, 3, and 5? (Choose No to dock neutral SMILES)",
                default=config.protonate_ligands,
                interactive=True,
            )
            s1.add_missing_residues = prompt_confirm(
                "Rebuild missing internal/terminal loops with PDBFixer (--add-residues)? "
                "(Recommended: No unless active-site loop atoms are missing)",
                default=s1.add_missing_residues,
                interactive=True,
            )

        # 6. Prepare receptor
        with console.status(
            "[cyan]Preparing receptor (cleaning, PDBFixer repair, PDBQT conversion)...[/]"
        ):
            clean_pdb, receptor_pdbqt, rec_backends = prepare_receptor_files(
                structure,
                stage_dir,
                selected_chains=s1.selected_chains,
                keep_metals=s1.keep_metals_cofactors,
                keep_waters=s1.keep_waters,
                exclude_ligand_key=chosen_ligand.key if chosen_ligand else None,
                ph=s1.ph,
                add_missing_residues=s1.add_missing_residues,
            )
        console.print(
            f"[green]Receptor prepared:[/] {receptor_pdbqt} "
            f"(repair=[bold]{rec_backends['repair']}[/], "
            f"pdbqt=[bold]{rec_backends['pdbqt']}[/])"
        )

        # 7. Prepare reference ligand & compute docking box
        crystal_sdf: Path | None = None
        ref_pdbqt: Path | None = None
        crystal_mol: Chem.Mol | None = None
        ref_smiles: str = ""

        if chosen_ligand is not None:
            with console.status(
                f"[cyan]Extracting reference ligand {chosen_ligand.key} & "
                "repairing bond orders from RCSB CCD...[/]"
            ):
                crystal_sdf, ref_pdbqt, crystal_mol, ref_smiles = (
                    prepare_reference_ligand(
                        structure,
                        chosen_ligand,
                        stage_dir,
                        protonate_ligands=config.protonate_ligands,
                        ph=config.ligand_ph,
                    )
                )

            if interactive:
                s1.box_padding = prompt_preset_param(
                    "Docking Box Padding (Å)",
                    "Extra margin around the co-crystal ligand's 3D bounding span, "
                    f"clamped to [{s1.box_min_size:.0f}, {s1.box_max_size:.0f}] Å "
                    "per axis. Larger boxes cover adjacent sub-pockets but expand "
                    "search space.",
                    [
                        PresetOption(
                            "Tight Pocket (6.0 Å)",
                            6.0,
                            "Focused on co-crystal sub-pocket; fastest",
                        ),
                        PresetOption(
                            "Balanced Standard (8.0 Å) [Recommended]",
                            8.0,
                            "Standard 20–26 Å cube for de novo growth",
                        ),
                        PresetOption(
                            "Broad Exploration (10.0 Å)",
                            10.0,
                            "Allows larger scaffold hops into adjacent pockets",
                        ),
                    ],
                    default_value=s1.box_padding,
                    parser=float,
                    validator=lambda v: (
                        None if 0.0 <= v <= 20.0 else "Padding must be in [0, 20] Å."
                    ),
                    custom_hint="Enter padding in Å",
                    interactive=True,
                )

            auto_center, auto_size = compute_box_from_mol(
                crystal_mol,
                padding=s1.box_padding,
                min_size=s1.box_min_size,
                max_size=s1.box_max_size,
            )
            s1.box_center = auto_center
            s1.box_size = auto_size

            info_panel(
                "Auto-Calculated Docking Grid Box",
                f"[bold cyan]Center (Å):[/] x={auto_center[0]:.3f}, "
                f"y={auto_center[1]:.3f}, z={auto_center[2]:.3f}\n"
                f"[bold cyan]Size (Å):[/]   x={auto_size[0]:.3f}, "
                f"y={auto_size[1]:.3f}, z={auto_size[2]:.3f}",
                border_style="green",
            )
            if interactive and prompt_confirm(
                "Override docking box center/size manually?",
                default=False,
                interactive=True,
            ):
                c_raw = prompt_text(
                    "Enter box center 'x,y,z':",
                    default=",".join(f"{x:.3f}" for x in auto_center),
                    interactive=True,
                )
                s_raw = prompt_text(
                    "Enter box size 'x,y,z':",
                    default=",".join(f"{x:.3f}" for x in auto_size),
                    interactive=True,
                )
                s1.box_center = [float(x.strip()) for x in c_raw.split(",")]
                s1.box_size = [float(x.strip()) for x in s_raw.split(",")]
        else:
            # Apo manual box
            if s1.box_center is None or s1.box_size is None:
                if not interactive:
                    raise ValueError(
                        "No co-crystal ligand found and no manual "
                        "box_center/box_size supplied."
                    )
                c_raw = prompt_text(
                    "Enter manual box center 'x,y,z' (Å):",
                    default="0.0,0.0,0.0",
                    interactive=True,
                )
                s_raw = prompt_text(
                    "Enter manual box size 'x,y,z' (Å):",
                    default="22.0,22.0,22.0",
                    interactive=True,
                )
                s1.box_center = [float(x.strip()) for x in c_raw.split(",")]
                s1.box_size = [float(x.strip()) for x in s_raw.split(",")]

        assert s1.box_center is not None and s1.box_size is not None

        # 7b. Prepare primary docking engine receptor artifacts
        primary_engine = config.docking.primary_engine
        adapter = get_docking_engine(primary_engine)
        eng_rec_dir = stage_dir / "engine_receptors"
        with console.status(
            f"[cyan]Preparing {adapter.display_name} receptor artifacts...[/]"
        ):
            primary_rec_art = adapter.prepare_receptor(
                clean_pdb,
                crystal_sdf,
                s1.box_center,
                s1.box_size,
                eng_rec_dir,
                cfg=config,
                receptor_pdbqt=receptor_pdbqt,
            )
        receptor_artifacts_by_engine: dict[str, Any] = {
            "unidock_vina": {
                "receptor_pdbqt": str(receptor_pdbqt.resolve()),
                "box_center": [float(x) for x in s1.box_center],
                "box_size": [float(x) for x in s1.box_size],
            },
            primary_engine: primary_rec_art,
        }

        # 8. Automated Redocking Validation (Active Primary Engine)
        validation: dict[str, Any] = {
            "pdb_id": s1.pdb_id,
            "uniprot_id": s1.uniprot_id,
            "selected_chain_uniprot_ids": selected_chain_uniprot_ids,
            "entry_uniprot_ids": entry_uniprot_ids,
            "selected_chains": s1.selected_chains,
            "ref_ligand": chosen_ligand.key if chosen_ligand else None,
            "ref_smiles": ref_smiles,
            "ph": s1.ph,
            "protonate_ligands": config.protonate_ligands,
            "receptor_backends": rec_backends,
            "primary_engine": primary_engine,
            "primary_engine_label": adapter.display_name,
            "primary_score_name": adapter.scoring_name,
            "primary_score_unit": adapter.score_unit,
            "box_center": s1.box_center,
            "box_size": s1.box_size,
            "redocking_performed": False,
            "redock_best_score": None,
            "redock_vina_kcal": None,
            "rmsd_angstrom": None,
            "redock_modes": [],
            "status": "SKIPPED_APO",
        }

        redocked_sdf: Path | None = None
        redocked_modes_sdf: Path | None = None
        if (
            ref_pdbqt is not None
            and crystal_mol is not None
            and chosen_ligand is not None
        ):
            if interactive:
                s1.redock_search_mode = prompt_preset_param(
                    f"Redocking Validation Exhaustiveness ({adapter.display_name})",
                    "Controls search depth when validating that the selected docking "
                    "oracle reproduces the crystallographic binding pose.",
                    [
                        PresetOption(
                            "Detail [Recommended]",
                            "detail",
                            "Highest accuracy for oracle validation",
                        ),
                        PresetOption(
                            "Balance",
                            "balance",
                            "Faster validation with slightly lower exhaustiveness",
                        ),
                        PresetOption("Fast", "fast", "Quick smoke-test check"),
                    ],
                    default_value=s1.redock_search_mode,
                    parser=str,
                    validator=lambda v: (
                        None
                        if v in ("fast", "balance", "detail")
                        else "Use fast, balance, or detail."
                    ),
                    interactive=True,
                )

            redock_dir = stage_dir / "redock_validation"
            ph_val = config.ligand_ph if config.protonate_ligands else None
            with console.status(
                f"[cyan]Running {adapter.display_name} redocking validation "
                f"(mode={s1.redock_search_mode}, modes={s1.redock_num_modes})...[/]"
            ):
                dock_map = adapter.dock_batch(
                    [
                        LigandInput(
                            mol_id="ref_ligand",
                            smiles=ref_smiles,
                            pdbqt_path=ref_pdbqt,
                        )
                    ],
                    primary_rec_art,
                    redock_dir,
                    mode=s1.redock_search_mode,
                    num_modes=s1.redock_num_modes,
                    workers=config.num_workers,
                    cfg=config,
                    seed=config.seed,
                    ph=ph_val,
                    max_gpu_memory_mb=config.standalone_gpu_memory_mb,
                    export_poses=True,
                    stage_context="stage1",
                )

            ref_res = dock_map.get("ref_ligand")
            if (
                ref_res is None
                or not ref_res.success
                or ref_res.top_pose_sdf_path is None
            ):
                err_txt = ref_res.error if ref_res else "no_result"
                raise RuntimeError(
                    f"{adapter.display_name} redocking failed to produce a pose "
                    f"for reference ligand ({err_txt})."
                )

            best_score = float(ref_res.best_score)  # type: ignore[arg-type]
            redocked_sdf = stage_dir / "ref_redocked.sdf"
            shutil.copyfile(ref_res.top_pose_sdf_path, redocked_sdf)
            if ref_res.multi_pose_sdf_path and ref_res.multi_pose_sdf_path.is_file():
                redocked_modes_sdf = stage_dir / "ref_redocked_modes.sdf"
                shutil.copyfile(ref_res.multi_pose_sdf_path, redocked_modes_sdf)

            suppl = Chem.SDMolSupplier(
                str(redocked_modes_sdf or redocked_sdf), removeHs=False
            )
            redocked_mols = [m for m in suppl if m is not None]
            if not redocked_mols:
                raise RuntimeError(
                    "Could not parse redocked reference ligand SDF pose into RDKit."
                )

            rmsd_val = compute_symmetry_rmsd(crystal_mol, redocked_mols[0])
            redock_mode_rows: list[dict[str, Any]] = []
            for idx_m, pose_m in enumerate(redocked_mols):
                m_sc = (
                    ref_res.modes[idx_m].score
                    if idx_m < len(ref_res.modes)
                    else best_score
                )
                try:
                    m_rmsd = round(compute_symmetry_rmsd(crystal_mol, pose_m), 3)
                except Exception:
                    m_rmsd = None
                redock_mode_rows.append(
                    {
                        "mode": idx_m + 1,
                        "score": round(float(m_sc), 3),
                        "rmsd_angstrom": m_rmsd,
                    }
                )

            if rmsd_val < 2.0:
                val_status = "PASS"
                border = "green"
                badge = "[bold green]PASS (< 2.0 Å)[/]"
                advice = (
                    f"Docking box, receptor protonation, and {adapter.display_name} "
                    "accurately reproduce the crystal pose."
                )
            elif rmsd_val <= 2.5:
                val_status = "CAUTION"
                border = "yellow"
                badge = "[bold yellow]CAUTION (2.0–2.5 Å)[/]"
                advice = (
                    "Pose is borderline. Consider checking binding-site waters, "
                    "ligand/His protonation state, or tightening box dimensions."
                )
            else:
                val_status = "FAIL"
                border = "red"
                badge = "[bold red]FAIL (> 2.5 Å)[/]"
                advice = (
                    "Oracle did not reproduce crystal pose cleanly. Troubleshooting:\n"
                    "  • Check if ligand is covalent or has flexible solvent tails.\n"
                    "  • Retain bridging structural waters or metals (Zn²⁺/Mg²⁺).\n"
                    "  • Inspect receptor His/Asp/Glu protonation and grid box."
                )

            validation.update(
                {
                    "redocking_performed": True,
                    "redock_search_mode": s1.redock_search_mode,
                    "redock_num_modes": int(s1.redock_num_modes),
                    "redock_seed": int(config.seed),
                    # --max_gpu_memory is clamped against LIVE free VRAM at dock
                    # time, so the effective value varies between otherwise
                    # identical runs. Recording it makes Stage 1 redocking RMSD
                    # differences between runs attributable rather than mysterious.
                    "redock_requested_max_gpu_memory_mb": int(
                        config.standalone_gpu_memory_mb
                    ),
                    "redock_effective_max_gpu_memory_mb": int(
                        compute_safe_gpu_memory_mb(
                            int(config.standalone_gpu_memory_mb)
                        )
                    ),
                    "redock_best_score": round(best_score, 3),
                    "redock_vina_kcal": (
                        round(best_score, 3) if adapter.is_kcal_energy else None
                    ),
                    "rmsd_angstrom": round(rmsd_val, 3),
                    "redock_modes": redock_mode_rows,
                    "status": val_status,
                }
            )
            lig_label = chosen_ligand.ccd_name or chosen_ligand.resname
            unit_suffix = (
                f" {adapter.score_unit}" if adapter.score_unit != "score" else ""
            )
            console.print(
                Panel(
                    f"[bold]Reference Ligand:[/] {chosen_ligand.key} ({lig_label})\n"
                    f"[bold]Primary Engine:[/] {adapter.display_name}\n"
                    f"[bold]Best {adapter.scoring_name}:[/] "
                    f"[cyan]{best_score:.2f}{unit_suffix}[/]\n"
                    f"[bold]Heavy-Atom RMSD:[/] [bold]{rmsd_val:.3f} Å[/] → {badge}\n\n"
                    f"{advice}",
                    title="[bold]Stage 1 Oracle Redocking Validation[/]",
                    border_style=border,
                )
            )

        val_json = stage_dir / "stage1_validation.json"
        val_json.write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
        config.save_yaml()

        artifacts = {
            "structure_path": str(struct_path),
            "receptor_clean_pdb": str(clean_pdb),
            "receptor_pdbqt": str(receptor_pdbqt),
            "primary_engine": primary_engine,
            "receptor_artifacts_by_engine": receptor_artifacts_by_engine,
            "ref_ligand_crystal_sdf": str(crystal_sdf) if crystal_sdf else None,
            "ref_ligand_pdbqt": str(ref_pdbqt) if ref_pdbqt else None,
            "ref_redocked_sdf": str(redocked_sdf) if redocked_sdf else None,
            "ref_redocked_modes_sdf": (
                str(redocked_modes_sdf) if redocked_modes_sdf else None
            ),
            "ref_smiles": ref_smiles,
            "ref_resname": chosen_ligand.resname if chosen_ligand else None,
            "box_center": s1.box_center,
            "box_size": s1.box_size,
            "uniprot_id": s1.uniprot_id,
            "selected_chain_uniprot_ids": selected_chain_uniprot_ids,
            "entry_uniprot_ids": entry_uniprot_ids,
            "validation_json": str(val_json),
            "validation": validation,
        }
        score_summary_key = adapter.short_label
        summary_dict = {
            "PDB": s1.pdb_id,
            "Engine": adapter.short_label,
            "Ligand": chosen_ligand.resname if chosen_ligand else "Apo",
            "RMSD": (
                f"{validation['rmsd_angstrom']:.2f}Å ({validation['status']})"
                if validation["rmsd_angstrom"] is not None
                else "Apo"
            ),
            score_summary_key: (
                f"{validation['redock_best_score']:.2f}"
                if validation["redock_best_score"] is not None
                else "N/A"
            ),
        }
        state.mark_completed(1, artifacts=artifacts, summary=summary_dict)
        return artifacts

    except KeyboardInterrupt:
        state.mark_failed(1, "Interrupted by user", interrupted=True)
        raise
    except Exception as exc:
        logger.exception("Stage 1 failed")
        state.mark_failed(1, str(exc))
        error_panel(
            "Stage 1 Failed",
            str(exc),
            tips=[
                "Verify network access to rcsb.org or provide a local .pdb/.cif file.",
                "Verify 'unidock' and 'obabel' / 'meeko' are healthy via --preflight.",
                f"See detailed traceback in {Path(config.project_dir) / 'pipeline.log'}.",
            ],
        )
        raise
