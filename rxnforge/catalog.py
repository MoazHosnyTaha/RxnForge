"""Commercial building-block download and RDKit curation CLI (``rxnforge-catalog``).

Supports:
- ``fetch --source zinc-bb``: Streams ZINC20/22 in-stock building blocks
  (``files.docking.org/bb/current/bb_{10,20,30,40,50}.smi.gz``).
- ``fetch --source emolecules``: Dynamically discovers the latest monthly release
  on ``downloads.emolecules.com/free/`` and streams ``version.smi.gz`` with
  optional reactive-handle SMARTS filtering and sampling stride.
- ``curate --input <file>``: Curates local vendor catalogs (``.smi``, ``.sdf``,
  ``.sdf.gz``, ``.zip`` containing ``.sdf``/``.smi``, ``.csv``, ``.tsv``) into
  RxnFlow-ready headerless ``SMILES<TAB>ID`` format.
- ``verify <file.smi>``: Validates SMILES syntax, tab formatting, and SHA-256.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import re
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rich.table import Table

from rxnforge.stages.stage2_env import validate_building_block_smi
from rxnforge.ui import console, error_panel, info_panel

RDLogger.DisableLog("rdApp.*")

ALLOWED_ORGANIC_ATOMIC_NUMS = frozenset({1, 5, 6, 7, 8, 9, 15, 16, 17, 35, 53})

ZINC_BB_BASE_URL = "https://files.docking.org/bb/current"
EMOLECULES_FREE_INDEX_URL = "https://downloads.emolecules.com/free/"

# Reactive functional-group handles matching RxnFlow v2 Stage 2 reaction templates
REACTIVE_HANDLE_SMARTS: dict[str, str] = {
    "amine_primary_secondary": "[NX3;H2,H1;!$(NC=O);!$(NS(=O)=O)]",
    "carboxylic_acid": "[CX3](=O)[OX2H1]",
    "alcohol_phenol": "[OX2H1][#6;!$(C=O)]",
    "aryl_alkyl_halide": "[#6;!$(C=O)][F,Cl,Br,I]",
    "boronic_acid_ester": "[BX3]([OX2])[OX2]",
    "nitrile": "[CX2]#[NX1]",
    "aldehyde_ketone": "[#6][CX3](=O)[#6,#1]",
    "sulfonyl_halide": "[SX4](=O)(=O)[F,Cl,Br]",
    "terminal_alkyne": "[CX2]#[CX2;H1]",
    "ester": "[CX3](=O)[OX2][#6]",
}

_COMPILED_HANDLES: list[Chem.Mol] = [
    m
    for sm in REACTIVE_HANDLE_SMARTS.values()
    if (m := Chem.MolFromSmarts(sm)) is not None
]
_LARGEST_FRAG = rdMolStandardize.LargestFragmentChooser()


@dataclass
class CurationStats:
    """Summary counters produced by building-block catalog curation."""

    scanned: int = 0
    kept: int = 0
    invalid_smiles: int = 0
    element_rejected: int = 0
    size_rejected: int = 0
    handle_rejected: int = 0
    duplicates_skipped: int = 0
    output_path: str = ""
    sha256: str = ""


def has_reactive_handle(mol: Chem.Mol) -> bool:
    """Return True if ``mol`` matches at least one Stage 2 synthesis handle SMARTS."""
    return any(mol.HasSubstructMatch(pat) for pat in _COMPILED_HANDLES)


def curate_single_mol(
    mol: Chem.Mol | None,
    *,
    min_heavy_atoms: int = 4,
    max_heavy_atoms: int = 25,
    strip_stereo: bool = False,
    require_reactive_handle: bool = False,
) -> tuple[str | None, str]:
    """Standardize, desalt, and filter a building-block RDKit Mol.

    Returns ``(canonical_smiles, reason)`` where ``reason == "ok"`` on acceptance.
    """
    if mol is None:
        return None, "invalid"
    try:
        mol_clean = Chem.RemoveHs(mol)
        if mol_clean is None:
            return None, "invalid"
        if len(Chem.GetMolFrags(mol_clean)) > 1:
            mol_clean = _LARGEST_FRAG.choose(mol_clean)
        Chem.SanitizeMol(mol_clean)
    except Exception:
        return None, "invalid"

    n_heavy = mol_clean.GetNumHeavyAtoms()
    if n_heavy < min_heavy_atoms or n_heavy > max_heavy_atoms:
        return None, "size"

    if any(
        atom.GetAtomicNum() not in ALLOWED_ORGANIC_ATOMIC_NUMS
        for atom in mol_clean.GetAtoms()
    ):
        return None, "element"

    if require_reactive_handle and not has_reactive_handle(mol_clean):
        return None, "handle"

    if strip_stereo:
        Chem.RemoveStereochemistry(mol_clean)

    canon = Chem.MolToSmiles(mol_clean, canonical=True, isomericSmiles=not strip_stereo)
    if not canon or "." in canon:
        return None, "invalid"
    return canon, "ok"


def discover_latest_emolecules_url(
    index_url: str = EMOLECULES_FREE_INDEX_URL,
    timeout: int = 20,
) -> str:
    """Discover the most recent ``YYYY-MM-DD/version.smi.gz`` URL on eMolecules."""
    resp = requests.get(index_url, timeout=timeout)
    resp.raise_for_status()
    dates = sorted(set(re.findall(r'href="(\d{4}-\d{2}-\d{2})/"', resp.text)))
    if not dates:
        raise RuntimeError(f"Could not find dated release directories at {index_url}.")
    latest = dates[-1]
    return f"{index_url.rstrip('/')}/{latest}/version.smi.gz"


def resolve_zinc_bb_url(tier: int = 50) -> str:
    """Return ZINC20/22 building-block URL for price/availability tier (10..50)."""
    if tier not in (10, 20, 30, 40, 50):
        raise ValueError("ZINC building-block tier must be one of 10, 20, 30, 40, 50.")
    return f"{ZINC_BB_BASE_URL}/bb_{tier}.smi.gz"


def _iter_smi_lines(
    lines: Iterable[str], *, id_prefix: str = "BB"
) -> Iterator[tuple[Chem.Mol | None, str]]:
    idx = 0
    for raw in lines:
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split("\t") if "\t" in s else s.split()
        if not parts:
            continue
        smi = parts[0].strip()
        if smi.lower() in ("smiles", "isosmiles", "canonical_smiles"):
            continue
        idx += 1
        mol_id = (
            parts[1].strip()
            if len(parts) >= 2 and parts[1].strip()
            else f"{id_prefix}_{idx:07d}"
        )
        yield Chem.MolFromSmiles(smi), mol_id


def _iter_sdf_bytes(
    data: bytes, *, id_field: str | None = None, id_prefix: str = "BB"
) -> Iterator[tuple[Chem.Mol | None, str]]:
    suppl = Chem.ForwardSDMolSupplier(io.BytesIO(data), sanitize=True, removeHs=True)
    for idx, mol in enumerate(suppl, start=1):
        if mol is None:
            yield None, f"{id_prefix}_{idx:07d}"
            continue
        mol_id = ""
        if id_field and mol.HasProp(id_field):
            mol_id = mol.GetProp(id_field).strip()
        if not mol_id:
            for cand_prop in (
                "CatalogID",
                "catalog_id",
                "ID",
                "id",
                "IDNUMBER",
                "zinc_id",
                "_Name",
            ):
                if mol.HasProp(cand_prop) and mol.GetProp(cand_prop).strip():
                    mol_id = mol.GetProp(cand_prop).strip()
                    break
        if not mol_id:
            mol_id = f"{id_prefix}_{idx:07d}"
        yield mol, mol_id


def iter_local_catalog(
    input_path: Path,
    *,
    id_field: str | None = None,
    smiles_col: str | None = None,
    id_col: str | None = None,
) -> Iterator[tuple[Chem.Mol | None, str]]:
    """Stream ``(mol, mol_id)`` tuples from ``.smi/.sdf/.sdf.gz/.zip/.csv`` files."""
    p = input_path.resolve()
    name_low = p.name.lower()

    if name_low.endswith(".zip"):
        with zipfile.ZipFile(p, "r") as zf:
            members = sorted(
                m
                for m in zf.namelist()
                if not m.endswith("/") and not Path(m).name.startswith(".")
            )
            for member in members:
                m_low = member.lower()
                if m_low.endswith(".sdf"):
                    yield from _iter_sdf_bytes(zf.read(member), id_field=id_field)
                elif m_low.endswith(".sdf.gz"):
                    yield from _iter_sdf_bytes(
                        gzip.decompress(zf.read(member)), id_field=id_field
                    )
                elif m_low.endswith((".smi", ".smiles", ".txt")):
                    txt = zf.read(member).decode("utf-8", errors="ignore")
                    yield from _iter_smi_lines(txt.splitlines())
                elif m_low.endswith(".smi.gz"):
                    txt = gzip.decompress(zf.read(member)).decode(
                        "utf-8", errors="ignore"
                    )
                    yield from _iter_smi_lines(txt.splitlines())
        return

    if name_low.endswith(".sdf.gz"):
        with gzip.open(p, "rb") as fh:
            yield from _iter_sdf_bytes(fh.read(), id_field=id_field)
        return

    if name_low.endswith(".sdf"):
        suppl = Chem.SDMolSupplier(str(p), sanitize=True, removeHs=True)
        for idx, mol in enumerate(suppl, start=1):
            if mol is None:
                yield None, f"BB_{idx:07d}"
                continue
            mol_id = ""
            if id_field and mol.HasProp(id_field):
                mol_id = mol.GetProp(id_field).strip()
            if not mol_id:
                for cand_prop in (
                    "CatalogID",
                    "catalog_id",
                    "ID",
                    "id",
                    "IDNUMBER",
                    "_Name",
                ):
                    if mol.HasProp(cand_prop) and mol.GetProp(cand_prop).strip():
                        mol_id = mol.GetProp(cand_prop).strip()
                        break
            yield mol, mol_id or f"BB_{idx:07d}"
        return

    if name_low.endswith((".csv", ".tsv")):
        delim = "\t" if name_low.endswith(".tsv") else ","
        with p.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delim)
            fnames = reader.fieldnames or []
            s_col = smiles_col or next(
                (c for c in fnames if "smiles" in c.lower()), fnames[0] if fnames else ""
            )
            i_col = (
                id_col
                or id_field
                or next(
                    (
                        c
                        for c in fnames
                        if c.lower()
                        in ("id", "catalog_id", "catalogid", "mol_id", "zinc_id", "name")
                    ),
                    "",
                )
            )
            for idx, row in enumerate(reader, start=1):
                smi = (row.get(s_col) or "").strip()
                if not smi:
                    continue
                mid = (row.get(i_col) or "").strip() if i_col else ""
                yield Chem.MolFromSmiles(smi), mid or f"BB_{idx:07d}"
        return

    if name_low.endswith(".gz"):
        with gzip.open(p, "rt", encoding="utf-8", errors="ignore") as fh:
            yield from _iter_smi_lines(fh)
        return

    with p.open("r", encoding="utf-8", errors="ignore") as fh:
        yield from _iter_smi_lines(fh)


def curate_stream_to_smi(
    records: Iterable[tuple[Chem.Mol | None, str]],
    out_path: Path,
    *,
    max_blocks: int | None = None,
    stride: int = 1,
    min_heavy_atoms: int = 4,
    max_heavy_atoms: int = 25,
    strip_stereo: bool = False,
    require_reactive_handle: bool = False,
) -> CurationStats:
    """Filter, deduplicate, and stream building blocks into ``SMILES<TAB>ID`` file."""
    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stride = max(1, int(stride))

    stats = CurationStats(output_path=str(out_path))
    seen_smiles: set[str] = set()
    hasher = hashlib.sha256()

    with out_path.open("w", encoding="utf-8") as out_fh:
        for raw_idx, (mol, raw_id) in enumerate(records):
            if stride > 1 and (raw_idx % stride) != 0:
                continue
            stats.scanned += 1
            canon, reason = curate_single_mol(
                mol,
                min_heavy_atoms=min_heavy_atoms,
                max_heavy_atoms=max_heavy_atoms,
                strip_stereo=strip_stereo,
                require_reactive_handle=require_reactive_handle,
            )
            if canon is None:
                if reason == "size":
                    stats.size_rejected += 1
                elif reason == "element":
                    stats.element_rejected += 1
                elif reason == "handle":
                    stats.handle_rejected += 1
                else:
                    stats.invalid_smiles += 1
                continue

            if canon in seen_smiles:
                stats.duplicates_skipped += 1
                continue
            seen_smiles.add(canon)
            clean_id = re.sub(
                r"\s+", "_", str(raw_id or f"BB_{stats.kept + 1:07d}").strip()
            )
            line = f"{canon}\t{clean_id}\n"
            out_fh.write(line)
            hasher.update(line.encode("utf-8"))
            stats.kept += 1
            if max_blocks is not None and stats.kept >= max_blocks:
                break

    stats.sha256 = hasher.hexdigest()
    return stats


def _stream_remote_gz_smi(
    url: str, timeout: int = 60
) -> Iterator[tuple[Chem.Mol | None, str]]:
    """Stream a remote gzipped ``.smi.gz`` catalog line by line without loading RAM."""
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        resp.raw.decode_content = False
        with gzip.GzipFile(fileobj=resp.raw) as gz:
            text_stream = io.TextIOWrapper(gz, encoding="utf-8", errors="ignore")
            yield from _iter_smi_lines(text_stream)


def _print_stats_table(title: str, stats: CurationStats) -> None:
    tbl = Table(title=title, header_style="bold cyan")
    tbl.add_column("Metric", style="bold")
    tbl.add_column("Value", justify="right")
    tbl.add_row("Scanned Records", f"{stats.scanned:,}")
    tbl.add_row("Curated Blocks Kept", f"[bold green]{stats.kept:,}[/]")
    tbl.add_row("Duplicates Skipped", f"{stats.duplicates_skipped:,}")
    tbl.add_row("Size Filtered", f"{stats.size_rejected:,}")
    tbl.add_row("Element Filtered", f"{stats.element_rejected:,}")
    tbl.add_row("No Reactive Handle", f"{stats.handle_rejected:,}")
    tbl.add_row("Invalid SMILES", f"{stats.invalid_smiles:,}")
    tbl.add_row("Output File", stats.output_path)
    tbl.add_row("SHA-256 (prefix)", stats.sha256[:16])
    console.print(tbl)


def build_catalog_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rxnforge-catalog",
        description=(
            "RxnForge Building-Block Catalog Utility — download, filter, and curate "
            "commercial building blocks into RxnFlow-ready SMILES<TAB>ID libraries."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser(
        "fetch",
        help="Download and curate public ZINC20/22 or eMolecules building blocks",
    )
    p_fetch.add_argument(
        "--source",
        choices=("zinc-bb", "emolecules"),
        default="zinc-bb",
        help="Catalog source (default: zinc-bb in-stock building blocks)",
    )
    p_fetch.add_argument(
        "--tier",
        type=int,
        choices=(10, 20, 30, 40, 50),
        default=50,
        help="ZINC building-block availability/price tier (default: 50)",
    )
    p_fetch.add_argument(
        "--max-blocks",
        type=int,
        default=80000,
        help="Maximum curated building blocks to retain (default: 80000)",
    )
    p_fetch.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Sample every Nth input line for broader diversity (default: 1)",
    )
    p_fetch.add_argument("--min-heavy-atoms", type=int, default=4)
    p_fetch.add_argument("--max-heavy-atoms", type=int, default=25)
    p_fetch.add_argument("--strip-stereo", action="store_true")
    p_fetch.add_argument(
        "--require-reactive-handle",
        action="store_true",
        default=None,
        help="Keep molecules with Stage 2 synthetic handles (default: ON for emolecules)",
    )
    p_fetch.add_argument(
        "--no-reactive-handle",
        action="store_true",
        help="Disable reactive-handle SMARTS filtering",
    )
    p_fetch.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Destination .smi path (e.g., ~/catalogs/zinc_bb_80k.smi)",
    )

    p_cur = sub.add_parser(
        "curate",
        help="Curate a local vendor catalog (.smi, .sdf, .sdf.gz, .zip, .csv, .tsv)",
    )
    p_cur.add_argument("--input", type=Path, required=True, help="Input vendor file")
    p_cur.add_argument("--out", type=Path, required=True, help="Output .smi file")
    p_cur.add_argument("--id-field", type=str, default=None, help="SDF/CSV ID field name")
    p_cur.add_argument(
        "--smiles-col", type=str, default=None, help="CSV/TSV SMILES column"
    )
    p_cur.add_argument("--max-blocks", type=int, default=None)
    p_cur.add_argument("--stride", type=int, default=1)
    p_cur.add_argument("--min-heavy-atoms", type=int, default=4)
    p_cur.add_argument("--max-heavy-atoms", type=int, default=25)
    p_cur.add_argument("--strip-stereo", action="store_true")
    p_cur.add_argument("--require-reactive-handle", action="store_true")

    p_ver = sub.add_parser("verify", help="Validate an existing building-block .smi file")
    p_ver.add_argument("path", type=Path, help="Path to .smi catalog")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_catalog_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "verify":
            res: dict[str, Any] = validate_building_block_smi(args.path)
            info_panel(
                "Building-Block Catalog Verified",
                f"Path: [cyan]{res['path']}[/]\n"
                f"Total Blocks: [bold green]{res['line_count']:,}[/]\n"
                f"Malformed Lines: {res['malformed_lines']} | "
                f"Invalid Sampled: "
                f"{res['sampled_invalid_smiles']}/{res['sampled_checked']}\n"
                f"Tab-Delimited Ratio: {res['tab_delimited_ratio']:.3f} | "
                f"Sample IDs: {', '.join(res['sample_ids'])}\n"
                f"SHA-256: [dim]{res['sha256'][:24]}...[/]",
                border_style="green",
            )
            return 0

        if args.command == "fetch":
            if args.source == "emolecules":
                url = discover_latest_emolecules_url()
                req_handle = (
                    False
                    if args.no_reactive_handle
                    else (
                        True
                        if args.require_reactive_handle is None
                        else bool(args.require_reactive_handle)
                    )
                )
            else:
                url = resolve_zinc_bb_url(args.tier)
                req_handle = (
                    bool(args.require_reactive_handle) and not args.no_reactive_handle
                )

            console.print(f"[cyan]Streaming catalog:[/] {url}")
            stats = curate_stream_to_smi(
                _stream_remote_gz_smi(url),
                args.out,
                max_blocks=args.max_blocks,
                stride=args.stride,
                min_heavy_atoms=args.min_heavy_atoms,
                max_heavy_atoms=args.max_heavy_atoms,
                strip_stereo=args.strip_stereo,
                require_reactive_handle=req_handle,
            )
            _print_stats_table(f"Fetched & Curated ({args.source})", stats)
            return 0

        if args.command == "curate":
            stats = curate_stream_to_smi(
                iter_local_catalog(
                    args.input,
                    id_field=args.id_field,
                    smiles_col=args.smiles_col,
                ),
                args.out,
                max_blocks=args.max_blocks,
                stride=args.stride,
                min_heavy_atoms=args.min_heavy_atoms,
                max_heavy_atoms=args.max_heavy_atoms,
                strip_stereo=args.strip_stereo,
                require_reactive_handle=args.require_reactive_handle,
            )
            _print_stats_table("Curated Local Vendor Catalog", stats)
            return 0
    except Exception as exc:
        error_panel("Catalog Error", str(exc))
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
