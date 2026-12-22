"""Stage 4: Parallel Filtering, Diversity Clustering, Novelty, ADMET & Route Audit."""

from __future__ import annotations

import contextlib
import gzip
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from rdkit import Chem, DataStructs, RDConfig, RDLogger
from rdkit.Chem import (
    QED,
    AllChem,
    Descriptors,
    Draw,
    FilterCatalog,
    Lipinski,
    rdFingerprintGenerator,
    rdMolDescriptors,
)
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.ML.Cluster import Butina
from rich.table import Table

from rxnforge.config import PipelineState, StudioConfig, detect_hardware
from rxnforge.docking import get_docking_engine
from rxnforge.ui import (
    PresetOption,
    console,
    error_panel,
    info_panel,
    prompt_confirm,
    prompt_preset_param,
    prompt_select,
    prompt_text,
    stage_banner,
)
from rxnforge.utils.parallel import parallel_map

logger = logging.getLogger(__name__)
RDLogger.DisableLog("rdApp.*")

_SASCORER_MOD: Any = None


def _get_sascorer() -> Any:
    global _SASCORER_MOD
    if _SASCORER_MOD is not None:
        return _SASCORER_MOD
    sa_dir = os.path.join(RDConfig.RDContribDir, "SA_Score")
    if sa_dir not in sys.path and os.path.isdir(sa_dir):
        sys.path.append(sa_dir)
    try:
        import sascorer  # type: ignore[import-not-found]

        _SASCORER_MOD = sascorer
    except Exception:
        _SASCORER_MOD = False
    return _SASCORER_MOD


@dataclass
class FunnelStep:
    step_order: int
    stage_label: str
    criterion: str
    surviving: int
    removed: int
    pct_of_initial: float
    pct_of_previous: float


class FunnelTracker:
    """Tracks exact molecule attrition across Stage 4 filters and exports CSV/MD/LaTeX."""

    def __init__(self) -> None:
        self.steps: list[FunnelStep] = []
        self._initial: int | None = None
        self._prev: int | None = None

    def record(self, stage_label: str, surviving: int, criterion: str) -> None:
        if self._initial is None:
            self._initial = surviving
            self._prev = surviving
            removed = 0
            pct_init = 100.0 if surviving > 0 else 0.0
            pct_prev = 100.0 if surviving > 0 else 0.0
        else:
            prev = self._prev if self._prev is not None else surviving
            removed = max(0, prev - surviving)
            pct_init = (100.0 * surviving / self._initial) if self._initial > 0 else 0.0
            pct_prev = (100.0 * surviving / prev) if prev > 0 else 0.0
            self._prev = surviving

        self.steps.append(
            FunnelStep(
                step_order=len(self.steps) + 1,
                stage_label=stage_label,
                criterion=criterion,
                surviving=surviving,
                removed=removed,
                pct_of_initial=round(pct_init, 2),
                pct_of_previous=round(pct_prev, 2),
            )
        )

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(s) for s in self.steps])

    def to_markdown(self) -> str:
        lines = [
            "| # | Filtering Step | Criterion | Surviving | Removed "
            "| % of Initial | % Retained |",
            "|---:|---|---|---:|---:|---:|---:|",
        ]
        for s in self.steps:
            lines.append(
                f"| {s.step_order} | {s.stage_label} | {s.criterion} | "
                f"{s.surviving:,} | {s.removed:,} "
                f"| {s.pct_of_initial:.1f}% | {s.pct_of_previous:.1f}% |"
            )
        return "\n".join(lines) + "\n"

    def to_latex(self) -> str:
        lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{Stage 4 Virtual Screening Funnel Attrition Summary.}",
            r"\begin{tabular}{rlrrl}",
            r"\toprule",
            r"\# & Step & Surviving & \% Initial & Criterion \\",
            r"\midrule",
        ]
        for s in self.steps:
            label = (
                s.stage_label.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
            )
            crit = (
                s.criterion.replace("&", r"\&")
                .replace("%", r"\%")
                .replace("_", r"\_")
                .replace("<=", r"$\le$")
                .replace(">=", r"$\ge$")
            )
            lines.append(
                f"{s.step_order} & {label} & {s.surviving:,} "
                f"& {s.pct_of_initial:.1f}\\% & {crit} \\\\"
            )
        lines.extend(
            [
                r"\bottomrule",
                r"\end{tabular}",
                r"\end{table}",
            ]
        )
        return "\n".join(lines) + "\n"

    def render_rich(self) -> None:
        tbl = Table(title="Stage 4 Funnel Attrition Summary", header_style="bold yellow")
        tbl.add_column("#", justify="right", width=3)
        tbl.add_column("Step", style="bold")
        tbl.add_column("Criterion", style="dim")
        tbl.add_column("Surviving", justify="right", style="bold green")
        tbl.add_column("Removed", justify="right", style="red")
        tbl.add_column("% Initial", justify="right")
        for s in self.steps:
            tbl.add_row(
                str(s.step_order),
                s.stage_label,
                s.criterion,
                f"{s.surviving:,}",
                f"{s.removed:,}",
                f"{s.pct_of_initial:.1f}%",
            )
        console.print(tbl)

    def save_all(self, out_dir: Path) -> dict[str, Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_p = out_dir / "funnel_attrition.csv"
        md_p = out_dir / "funnel_attrition.md"
        tex_p = out_dir / "funnel_attrition.tex"
        self.to_dataframe().to_csv(csv_p, index=False)
        md_p.write_text(self.to_markdown(), encoding="utf-8")
        tex_p.write_text(self.to_latex(), encoding="utf-8")
        return {"csv": csv_p, "md": md_p, "tex": tex_p}


def _evaluate_candidate_worker(
    args: tuple[int, str, float | None, bool, bool, bool],
) -> dict[str, Any] | None:
    """Parallel worker: standardize SMILES, alerts, descriptors & ADMET proxies."""
    idx, smiles, vina_kcal, use_pains, use_brenk, use_nih = args
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        lfc = rdMolStandardize.LargestFragmentChooser()
        uncharger = rdMolStandardize.Uncharger()
        mol = uncharger.uncharge(lfc.choose(mol))
        Chem.SanitizeMol(mol)
        canon_smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception:
        return None

    # Build requested structural alert catalog
    params = FilterCatalog.FilterCatalogParams()
    if use_pains:
        params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    if use_brenk:
        params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    if use_nih:
        params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.NIH)
    alerts: list[str] = []
    if use_pains or use_brenk or use_nih:
        catalog = FilterCatalog.FilterCatalog(params)
        for entry in catalog.GetMatches(mol):
            alerts.append(entry.GetDescription())

    mw = float(Descriptors.ExactMolWt(mol))
    clogp = float(Descriptors.MolLogP(mol))
    tpsa = float(Descriptors.TPSA(mol))
    hbd = int(Lipinski.NumHDonors(mol))
    hba = int(Lipinski.NumHAcceptors(mol))
    rot_b = int(Lipinski.NumRotatableBonds(mol))
    n_heavy = int(mol.GetNumHeavyAtoms())
    qed_val = float(QED.qed(mol))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))

    # Delaney ESOL LogS proxy
    n_arom = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())
    arom_prop = n_arom / max(1, n_heavy)
    esol_logs = 0.16 - 0.63 * clogp - 0.0062 * mw + 0.066 * rot_b - 0.74 * arom_prop

    # BOILED-Egg GI absorption & BBB permeability proxies
    gi_high = bool(tpsa <= 131.6 and -2.3 <= clogp <= 6.8)
    bbb_perm = bool(tpsa <= 79.0 and 0.4 <= clogp <= 6.0)

    # Lipinski Ro5 violations & Veber rules
    ro5_viol = int(mw > 500.0) + int(clogp > 5.0) + int(hbd > 5) + int(hba > 10)
    veber_ok = bool(rot_b <= 10 and tpsa <= 140.0)

    # SA Score (1 = easy, 10 = hard)
    sas = _get_sascorer()
    sa_score = float(sas.calculateScore(mol)) if sas else float("nan")

    le = (
        round(-float(vina_kcal) / n_heavy, 4)
        if (vina_kcal is not None and math.isfinite(vina_kcal) and n_heavy > 0)
        else None
    )

    return {
        "orig_idx": idx,
        "canon_smiles": canon_smi,
        "vina_kcal": round(float(vina_kcal), 4)
        if vina_kcal is not None and math.isfinite(vina_kcal)
        else None,
        "ligand_efficiency": le,
        "qed": round(qed_val, 4),
        "mw": round(mw, 2),
        "clogp": round(clogp, 3),
        "tpsa": round(tpsa, 2),
        "hbd": hbd,
        "hba": hba,
        "rot_bonds": rot_b,
        "n_heavy": n_heavy,
        "fsp3": round(fsp3, 3),
        "sa_score": round(sa_score, 3) if math.isfinite(sa_score) else None,
        "esol_logs": round(esol_logs, 3),
        "boiled_egg_gi": "High" if gi_high else "Low",
        "boiled_egg_bbb": "Yes" if bbb_perm else "No",
        "lipinski_violations": ro5_viol,
        "veber_pass": veber_ok,
        "alert_pass": len(alerts) == 0,
        "alerts": "; ".join(alerts[:5]),
    }


def _compute_ecfp4_worker(smiles: str) -> bytes | None:
    """Compute ECFP4 (radius=2, 2048-bit) fingerprint serialized as bit-string bytes."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp = gen.GetFingerprint(mol)
    return fp.ToBitString().encode("ascii")


def _bitstring_to_fp(bs: bytes) -> DataStructs.ExplicitBitVect:
    return DataStructs.CreateFromBitString(bs.decode("ascii"))


def butina_cluster_best_reps(
    records: list[dict[str, Any]],
    *,
    tanimoto_cutoff: float = 0.50,
    num_workers: int = 4,
) -> list[dict[str, Any]]:
    """Cluster by ECFP4 Butina and keep the best-scoring representative per cluster."""
    if not records:
        return []

    # Sort best-first, tie-breaking on highest QED.
    #
    # The score consulted here is the PRIMARY ENGINE's score in that engine's own
    # units (kcal/mol for unidock_vina/vinardo/ad4 and openeye_fred, arbitrary
    # CHEMPLP units for plants_chemplp), carried under the historical 'vina_kcal'
    # key; 'primary_score' is preferred when a caller supplies it. Every supported
    # engine is lower-is-better, so plain ascending order is correct for all of
    # them, and the 999.0 sentinel correctly sorts unscored molecules last
    # regardless of engine scale.
    def _sort_key(r: dict[str, Any]) -> tuple[float, float]:
        v = r.get("primary_score")
        if v is None:
            v = r.get("vina_kcal")
        v_val = float(v) if v is not None and math.isfinite(v) else 999.0
        return (v_val, -float(r.get("qed", 0.0)))

    ordered = sorted(records, key=_sort_key)
    smiles_list = [r["canon_smiles"] for r in ordered]
    fp_bytes = parallel_map(_compute_ecfp4_worker, smiles_list, num_workers=num_workers)
    fps = [_bitstring_to_fp(b) for b in fp_bytes if b is not None]
    valid_ordered = [r for r, b in zip(ordered, fp_bytes, strict=True) if b is not None]

    n = len(fps)
    if n <= 1:
        for r in valid_ordered:
            r["cluster_id"] = 0
            r["cluster_size"] = 1
        return valid_ordered

    dists: list[float] = []
    for i in range(1, n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        dists.extend(1.0 - s for s in sims)

    dist_thresh = 1.0 - float(tanimoto_cutoff)
    clusters = Butina.ClusterData(dists, n, dist_thresh, isDistData=True)

    reps: list[dict[str, Any]] = []
    for cid, member_indices in enumerate(clusters):
        # Pick best-scoring member inside this cluster
        best_idx = min(member_indices, key=lambda idx: _sort_key(valid_ordered[idx]))
        rep = dict(valid_ordered[best_idx])
        rep["cluster_id"] = cid
        rep["cluster_size"] = len(member_indices)
        reps.append(rep)

    reps.sort(key=_sort_key)
    return reps


_CHEMBL_ID_RE = re.compile(r"^CHEMBL\d+$", re.IGNORECASE)


def parse_chembl_id_list(raw: str | None) -> list[str]:
    """Parse comma/whitespace-separated ChEMBL target IDs and validate format."""
    if not raw:
        return []
    tokens = [
        tok.strip().upper() for tok in re.split(r"[\s,;]+", str(raw)) if tok.strip()
    ]
    seen: list[str] = []
    for tok in tokens:
        if not _CHEMBL_ID_RE.match(tok):
            raise ValueError(
                f"Invalid ChEMBL Target ID '{tok}'. Expected format like 'CHEMBL2189110'."
            )
        if tok not in seen:
            seen.append(tok)
    return seen


def _query_chembl_targets_for_uniprot(uniprot_id: str) -> list[dict[str, Any]]:
    """Return raw ChEMBL target records linked to one UniProt accession."""
    url = "https://www.ebi.ac.uk/chembl/api/data/target.json"
    params = {
        "target_components__accession": uniprot_id.strip().upper(),
        "format": "json",
        "limit": 30,
    }
    last_exc: Exception | None = None
    for _attempt in range(2):
        try:
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            return list(resp.json().get("targets", []) or [])
        except Exception as exc:
            last_exc = exc
    assert last_exc is not None
    raise last_exc


def _query_chembl_target_meta(chembl_id: str) -> dict[str, Any]:
    """Fetch metadata for one explicit ChEMBL target ID."""
    tid = chembl_id.strip().upper()
    url = f"https://www.ebi.ac.uk/chembl/api/data/target/{tid}.json"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    t = resp.json()
    return {
        "chembl_id": str(t.get("target_chembl_id") or tid),
        "pref_name": str(t.get("pref_name") or ""),
        "organism": str(t.get("organism") or ""),
        "target_type": str(t.get("target_type") or ""),
    }


def _query_chembl_activity_count(chembl_id: str, min_pchembl: float = 6.0) -> int:
    """Query ChEMBL ``page_meta.total_count`` of activity records at cutoff."""
    url = "https://www.ebi.ac.uk/chembl/api/data/activity.json"
    params = {
        "target_chembl_id": chembl_id.strip().upper(),
        "pchembl_value__gte": f"{min_pchembl:.2f}",
        "limit": 1,
        "format": "json",
    }
    try:
        resp = requests.get(url, params=params, timeout=25)
        resp.raise_for_status()
        return int(resp.json().get("page_meta", {}).get("total_count", 0) or 0)
    except Exception as exc:
        logger.debug("ChEMBL activity count lookup failed for %s: %s", chembl_id, exc)
        return 0


def resolve_chembl_targets(
    uniprot_ids: list[str] | None = None,
    *,
    mode: str = "auto",
    manual_uniprot: str | None = None,
    manual_chembl_ids: str | None = None,
    include_complexes: bool = False,
    min_pchembl: float = 6.0,
) -> dict[str, Any]:
    """Resolve one or more ChEMBL target(s) with human & active-count prioritization.

    Handles chimeric PDBs (multiple UniProt accessions on one chain such as 5IJ7),
    non-human orthologs (skipping 0-active entries), multi-subunit complexes
    (``include_complexes=True``), and explicit manual UniProt / ChEMBL overrides.
    """
    mode_clean = str(mode or "auto").strip().lower()
    if mode_clean in ("local_file", "skip"):
        return {
            "resolution_source": mode_clean,
            "queried_uniprot_ids": [],
            "resolved_targets": [],
            "candidates": [],
            "warning": "",
        }

    # 1. Explicit manual ChEMBL target ID(s)
    if mode_clean == "chembl":
        tids = parse_chembl_id_list(manual_chembl_ids)
        if not tids:
            return {
                "resolution_source": "manual_chembl",
                "queried_uniprot_ids": [],
                "resolved_targets": [],
                "candidates": [],
                "warning": (
                    "Manual ChEMBL mode selected, but no ChEMBL Target ID(s) were "
                    "provided (e.g., CHEMBL2189110)."
                ),
            }
        resolved: list[dict[str, Any]] = []
        for tid in tids:
            meta = _query_chembl_target_meta(tid)
            meta["active_count"] = _query_chembl_activity_count(tid, min_pchembl)
            resolved.append(meta)
        total_cnt = sum(int(t["active_count"]) for t in resolved)
        warn = (
            f"0 activity records found at pChEMBL >= {min_pchembl:.1f} for "
            f"{', '.join(tids)}. Check the Target ID(s) or lower the pChEMBL cutoff."
            if total_cnt == 0
            else ""
        )
        return {
            "resolution_source": "manual_chembl",
            "queried_uniprot_ids": [],
            "resolved_targets": resolved,
            "candidates": resolved,
            "warning": warn,
        }

    # 2. Manual UniProt override or Smart Auto-Detect across all chain/entry UniProt IDs
    if mode_clean == "uniprot":
        raw_ups = (
            [manual_uniprot.strip().upper()]
            if manual_uniprot and manual_uniprot.strip()
            else []
        )
        res_src = "manual_uniprot"
    else:
        raw_ups = []
        for u in uniprot_ids or []:
            u_clean = str(u or "").strip().upper()
            if u_clean and u_clean not in raw_ups:
                raw_ups.append(u_clean)
        res_src = "auto"

    if not raw_ups:
        return {
            "resolution_source": res_src,
            "queried_uniprot_ids": [],
            "resolved_targets": [],
            "candidates": [],
            "warning": (
                "No UniProt ID available for ChEMBL lookup. Enter a Manual UniProt ID "
                "(e.g., Q15910) or Manual ChEMBL Target ID(s) in Stage 4."
            ),
        }

    by_tid: dict[str, dict[str, Any]] = {}
    for uid in raw_ups:
        try:
            targets = _query_chembl_targets_for_uniprot(uid)
        except Exception as exc:
            logger.warning("ChEMBL target query failed for UniProt %s: %s", uid, exc)
            continue
        for t in targets:
            tid = str(t.get("target_chembl_id") or "").strip().upper()
            if not tid or tid in by_tid:
                continue
            by_tid[tid] = {
                "chembl_id": tid,
                "pref_name": str(t.get("pref_name") or ""),
                "organism": str(t.get("organism") or ""),
                "target_type": str(t.get("target_type") or ""),
                "source_uniprot": uid,
            }

    if not by_tid:
        return {
            "resolution_source": res_src,
            "queried_uniprot_ids": raw_ups,
            "resolved_targets": [],
            "candidates": [],
            "warning": (
                f"No ChEMBL targets found for UniProt {', '.join(raw_ups)}. "
                "For chimeric PDBs, non-human orthologs, or protein complexes, enter a "
                "Manual human UniProt ID or Manual ChEMBL Target ID(s) in Stage 4."
            ),
        }

    # Filter to SINGLE PROTEIN (+ PROTEIN COMPLEX if enabled), falling back if empty
    allowed_types = {"SINGLE PROTEIN"}
    if include_complexes:
        allowed_types.add("PROTEIN COMPLEX")
    pool = [t for t in by_tid.values() if t["target_type"] in allowed_types]
    if not pool:
        pool = list(by_tid.values())

    # Query activity record counts at pChEMBL >= min_pchembl for every candidate
    for item in pool:
        item["active_count"] = _query_chembl_activity_count(
            item["chembl_id"], min_pchembl
        )

    def _rank_key(item: dict[str, Any]) -> tuple[int, int, int, int]:
        cnt = int(item.get("active_count", 0))
        is_human = 1 if "homo sapiens" in item.get("organism", "").lower() else 0
        is_single = 1 if item.get("target_type") == "SINGLE PROTEIN" else 0
        return (1 if cnt > 0 else 0, is_human, is_single, cnt)

    ranked = sorted(pool, key=_rank_key, reverse=True)
    selected: list[dict[str, Any]] = [ranked[0]]
    if include_complexes:
        # Also include active PROTEIN COMPLEX targets (preferring Homo sapiens, cap +3)
        complexes = [
            item
            for item in ranked[1:]
            if item["target_type"] == "PROTEIN COMPLEX"
            and int(item.get("active_count", 0)) > 0
        ]
        complexes.sort(
            key=lambda x: (
                1 if "homo sapiens" in x.get("organism", "").lower() else 0,
                int(x.get("active_count", 0)),
            ),
            reverse=True,
        )
        selected.extend(complexes[:3])

    total_cnt = sum(int(t.get("active_count", 0)) for t in selected)
    warn = ""
    if total_cnt == 0:
        warn = (
            f"0 ChEMBL activity records found at pChEMBL >= {min_pchembl:.1f} across "
            f"UniProt {', '.join(raw_ups)}. For chimeric PDBs (e.g., 5IJ7), non-human "
            "orthologs, or multi-subunit complexes, specify a Manual human UniProt ID "
            "or Manual ChEMBL Target ID(s) in Stage 4."
        )

    return {
        "resolution_source": res_src,
        "queried_uniprot_ids": raw_ups,
        "resolved_targets": selected,
        "candidates": ranked,
        "warning": warn,
    }


def resolve_chembl_target_from_uniprot(uniprot_id: str) -> tuple[str | None, str]:
    """Map one UniProt accession -> best ChEMBL Target ID via smart ChEMBL ranking."""
    res = resolve_chembl_targets(
        [uniprot_id],
        mode="uniprot",
        manual_uniprot=uniprot_id,
        include_complexes=False,
    )
    targets = res.get("resolved_targets") or []
    if not targets:
        return None, ""
    top = targets[0]
    return top.get("chembl_id"), str(top.get("pref_name") or "")


CHEMBL_ACTIVITY_URL = "https://www.ebi.ac.uk/chembl/api/data/activity.json"


def _fetch_chembl_activity_page(
    target_id: str,
    *,
    min_pchembl: float,
    offset: int,
    limit: int,
) -> tuple[dict[str, Any], int]:
    """Fetch one ChEMBL activity page with retry/backoff.

    Returns ``(payload, effective_limit)``. ``effective_limit`` is the page size the
    successful request actually used, so the caller advances ``offset`` by exactly the
    number of records that page could contain. Raises the last exception if all
    attempts fail.
    """
    last_exc: Exception | None = None
    for attempt in range(4):
        page_limit = limit if attempt < 2 else min(limit, 250)
        params = {
            "target_chembl_id": target_id,
            "pchembl_value__gte": f"{min_pchembl:.2f}",
            "limit": page_limit,
            "offset": offset,
            "format": "json",
        }
        headers = {"Connection": "close"} if attempt >= 1 else None
        try:
            resp = requests.get(
                CHEMBL_ACTIVITY_URL, params=params, headers=headers, timeout=60
            )
            resp.raise_for_status()
            return resp.json(), page_limit
        except Exception as exc:
            last_exc = exc
            wait_s = 1.5 * (2**attempt)
            logger.warning(
                "ChEMBL page fetch failed for %s (offset=%d, attempt %d/4): "
                "%s; retrying in %.1fs...",
                target_id,
                offset,
                attempt + 1,
                exc,
                wait_s,
            )
            time.sleep(wait_s)
    assert last_exc is not None
    raise last_exc


def fetch_chembl_known_actives(
    chembl_target_id: str | list[str],
    out_smi: Path,
    *,
    min_pchembl: float = 6.0,
    max_molecules: int = 3000,
) -> list[tuple[str, str]]:
    """Download & deduplicate known actives (pChEMBL >= cutoff) across ChEMBL targets.

    Multi-target fairness: each target first receives an equal quota of the global
    ``max_molecules`` budget, so a single large target (e.g. CDK2) can never starve
    the remaining targets of representation. A second pass then redistributes any
    unused budget to targets that still have records available.

    Truncation transparency: ``<out_smi>.meta.json`` always records ``truncated``,
    ``max_molecules_cap``, ``total_records_available`` (from ChEMBL ``page_meta``)
    and per-target counts, so a reported active count of exactly ``max_molecules``
    can never be mistaken for an exhaustive census of the target's actives.
    """
    target_ids = (
        [chembl_target_id.strip().upper()]
        if isinstance(chembl_target_id, str)
        else [str(t).strip().upper() for t in chembl_target_id if str(t).strip()]
    )
    actives: dict[str, str] = {}
    n_targets = max(1, len(target_ids))
    per_target_counts: dict[str, int] = dict.fromkeys(target_ids, 0)
    total_available: dict[str, int] = dict.fromkeys(target_ids, 0)
    cursor: dict[str, int] = dict.fromkeys(target_ids, 0)
    exhausted: dict[str, bool] = dict.fromkeys(target_ids, False)

    def _drain_target(tid: str, budget: int) -> None:
        """Consume up to ``budget`` newly-unique actives for one target."""
        if budget <= 0 or exhausted[tid]:
            return
        gained = 0
        limit = 500
        while gained < budget and len(actives) < max_molecules:
            payload, limit = _fetch_chembl_activity_page(
                tid,
                min_pchembl=min_pchembl,
                offset=cursor[tid],
                limit=limit,
            )
            page_meta = payload.get("page_meta") or {}
            with contextlib.suppress(TypeError, ValueError):
                total_available[tid] = int(page_meta.get("total_count") or 0)
            rows = payload.get("activities", [])
            if not rows:
                exhausted[tid] = True
                return
            for act in rows:
                raw_smi = act.get("canonical_smiles")
                cid = act.get("molecule_chembl_id", "CHEMBL")
                if not raw_smi:
                    continue
                mol = Chem.MolFromSmiles(raw_smi)
                canon = (
                    Chem.MolToSmiles(mol, canonical=True) if mol is not None else raw_smi
                )
                if canon not in actives:
                    actives[canon] = cid
                    per_target_counts[tid] += 1
                    gained += 1
                    if gained >= budget or len(actives) >= max_molecules:
                        break
            cursor[tid] += limit
            if not page_meta.get("next"):
                exhausted[tid] = True
                return

    # Pass 1: equal per-target quota so no target is starved by an earlier one.
    quota = max(1, math.ceil(max_molecules / n_targets))
    for tid in target_ids:
        if len(actives) >= max_molecules:
            break
        _drain_target(tid, min(quota, max_molecules - len(actives)))

    # Pass 2: redistribute unused budget to targets that still have records.
    for tid in target_ids:
        remaining = max_molecules - len(actives)
        if remaining <= 0:
            break
        if not exhausted[tid]:
            _drain_target(tid, remaining)

    pairs = [(smi, cid) for smi, cid in actives.items()]
    total_records_available = sum(total_available.values()) or None
    truncated = len(pairs) >= max_molecules and not all(exhausted.values())

    out_smi.parent.mkdir(parents=True, exist_ok=True)
    out_smi.write_text(
        "\n".join(f"{smi}\t{cid}" for smi, cid in pairs) + ("\n" if pairs else ""),
        encoding="utf-8",
    )
    meta_path = out_smi.with_suffix(".meta.json")
    meta_path.write_text(
        json.dumps(
            {
                "target_ids": target_ids,
                "min_pchembl": round(float(min_pchembl), 3),
                "unique_count": len(pairs),
                "max_molecules_cap": int(max_molecules),
                "truncated": bool(truncated),
                "total_records_available": total_records_available,
                "per_target_unique_counts": per_target_counts,
                "per_target_total_available": total_available,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if truncated:
        logger.warning(
            "ChEMBL known-actives download hit the %d-molecule cap for %s "
            "(ChEMBL reports %s total matching records); novelty was assessed "
            "against a TRUNCATED reference set.",
            max_molecules,
            ", ".join(target_ids),
            total_records_available
            if total_records_available
            else "an unknown number of",
        )
        console.print(
            f"[bold yellow]Warning:[/] ChEMBL actives truncated at the "
            f"[bold]{max_molecules:,}[/]-molecule cap"
            + (
                f" (ChEMBL reports {total_records_available:,} total matching records)"
                if total_records_available
                else ""
            )
            + ". Novelty is assessed against a truncated reference set; "
            "reported novelty percentages are an upper bound."
        )
    return pairs


def load_known_actives_file(path: Path) -> list[tuple[str, str]]:
    """Load known actives from a local ``.smi`` or ``.sdf`` file."""
    pairs: list[tuple[str, str]] = []
    if path.suffix.lower() == ".sdf":
        suppl = Chem.SDMolSupplier(str(path), removeHs=True)
        for idx, mol in enumerate(suppl):
            if mol is None:
                continue
            smi = Chem.MolToSmiles(mol, canonical=True)
            name = mol.GetProp("_Name") if mol.HasProp("_Name") else f"ACTIVE_{idx + 1}"
            pairs.append((smi, name))
    else:
        for idx, line in enumerate(
            path.read_text(encoding="utf-8", errors="ignore").splitlines()
        ):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t") if "\t" in line else line.split()
            smi = parts[0]
            cid = parts[1] if len(parts) > 1 else f"ACTIVE_{idx + 1}"
            if Chem.MolFromSmiles(smi) is not None:
                pairs.append((smi, cid))
    return pairs


def _max_tanimoto_chunk_worker(
    args: tuple[list[str], list[bytes], list[str]],
) -> list[tuple[float, str]]:
    """Compute max ECFP4 Tanimoto similarity of query SMILES against known-active fps."""
    query_smiles, known_fp_bytes, known_ids = args
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    known_fps = [_bitstring_to_fp(b) for b in known_fp_bytes]
    results: list[tuple[float, str]] = []
    for smi in query_smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None or not known_fps:
            results.append((0.0, ""))
            continue
        qfp = gen.GetFingerprint(mol)
        sims = DataStructs.BulkTanimotoSimilarity(qfp, known_fps)
        best_i = int(np.argmax(sims))
        results.append((round(float(sims[best_i]), 4), known_ids[best_i]))
    return results


def compute_novelty_against_known(
    records: list[dict[str, Any]],
    known_actives: list[tuple[str, str]],
    *,
    num_workers: int = 4,
) -> None:
    """Annotate records in-place with ``max_tanimoto_known`` & ``nearest_known_id``."""
    if not records or not known_actives:
        for r in records:
            r["max_tanimoto_known"] = None
            r["nearest_known_id"] = ""
        return

    known_smis = [s for s, _ in known_actives]
    known_ids_raw = [cid for _, cid in known_actives]
    fp_bytes_raw = parallel_map(
        _compute_ecfp4_worker, known_smis, num_workers=num_workers
    )
    known_fp_bytes: list[bytes] = []
    known_ids: list[str] = []
    for b, cid in zip(fp_bytes_raw, known_ids_raw, strict=True):
        if b is not None:
            known_fp_bytes.append(b)
            known_ids.append(cid)

    if not known_fp_bytes:
        for r in records:
            r["max_tanimoto_known"] = None
            r["nearest_known_id"] = ""
        return

    queries = [r["canon_smiles"] for r in records]
    chunk_size = max(1, math.ceil(len(queries) / max(1, num_workers)))
    chunks = [
        (queries[i : i + chunk_size], known_fp_bytes, known_ids)
        for i in range(0, len(queries), chunk_size)
    ]
    chunk_results = parallel_map(
        _max_tanimoto_chunk_worker, chunks, num_workers=num_workers
    )
    flat = [item for sub in chunk_results for item in sub]
    for rec, (max_sim, nearest_id) in zip(records, flat, strict=True):
        rec["max_tanimoto_known"] = max_sim
        rec["nearest_known_id"] = nearest_id


def merge_external_admet_csv(
    records: list[dict[str, Any]],
    csv_path: Path,
    *,
    herg_max: float = 0.7,
    ames_max: float = 0.7,
    dili_max: float = 0.7,
) -> tuple[list[dict[str, Any]], int]:
    """Merge ADMETlab 3.0 or SwissADME CSV by canonical SMILES/ID and filter flags."""
    ext_df = pd.read_csv(csv_path)
    cols_lower = {c.lower().strip(): c for c in ext_df.columns}

    smi_col = next(
        (
            cols_lower[k]
            for k in ("smiles", "canonical smiles", "canon_smiles", "smi")
            if k in cols_lower
        ),
        None,
    )
    id_col = next(
        (cols_lower[k] for k in ("id", "mol_id", "name", "molecule") if k in cols_lower),
        None,
    )
    herg_col = next((c for k, c in cols_lower.items() if "herg" in k), None)
    ames_col = next((c for k, c in cols_lower.items() if "ames" in k), None)
    dili_col = next((c for k, c in cols_lower.items() if "dili" in k), None)

    by_smi: dict[str, dict[str, Any]] = {}
    by_id: dict[str, dict[str, Any]] = {}
    for _, row in ext_df.iterrows():
        row_dict = row.to_dict()
        if smi_col and pd.notna(row.get(smi_col)):
            mol = Chem.MolFromSmiles(str(row[smi_col]))
            key = (
                Chem.MolToSmiles(mol, canonical=True)
                if mol is not None
                else str(row[smi_col]).strip()
            )
            by_smi[key] = row_dict
        if id_col and pd.notna(row.get(id_col)):
            by_id[str(row[id_col]).strip()] = row_dict

    def _parse_risk(val: Any) -> float | None:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return None
        s = str(val).strip().lower()
        if s in ("+++", "high", "positive", "yes", "true", "toxic"):
            return 1.0
        if s in ("---", "low", "negative", "no", "false", "non-toxic"):
            return 0.0
        try:
            return float(s)
        except ValueError:
            return None

    kept: list[dict[str, Any]] = []
    matched = 0
    for rec in records:
        ext = by_smi.get(rec["canon_smiles"]) or by_id.get(rec.get("mol_id", ""))
        red_flags: list[str] = []
        if ext is not None:
            matched += 1
            for name, col, cutoff in (
                ("hERG", herg_col, herg_max),
                ("Ames", ames_col, ames_max),
                ("DILI", dili_col, dili_max),
            ):
                if col and col in ext:
                    val = _parse_risk(ext[col])
                    rec[f"admet_{name.lower()}"] = val
                    if val is not None and val >= cutoff:
                        red_flags.append(f"{name}={val:.2f}")
        rec["admet_red_flags"] = "; ".join(red_flags)
        if not red_flags:
            kept.append(rec)
    return kept, matched


def parse_rxnflow_trajectory(traj: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Parse an RxnFlow v2 trajectory into building blocks, reactions & step count."""
    if not traj:
        return {
            "step_count": 0,
            "reactions": [],
            "building_blocks": [],
            "steps_detail": [],
        }

    reactions: list[str] = []
    building_blocks: list[dict[str, str]] = []
    steps_detail: list[dict[str, Any]] = []

    for action in traj:
        atype = action.get("action_type", "")
        rxn_name = action.get("reaction", "")
        prod_smi = action.get("product_smiles", "")
        bbs = action.get("building_blocks") or []
        bb_pick = bbs[0] if bbs else None

        if bb_pick and isinstance(bb_pick, dict):
            bb_entry = {
                "id": str(bb_pick.get("id", action.get("synthon_id", "BB"))),
                "smiles": str(bb_pick.get("smiles", action.get("synthon_smiles", ""))),
            }
            building_blocks.append(bb_entry)
        else:
            bb_entry = None

        if atype != "FIRST_SYNTHON" and rxn_name and rxn_name != "first_synthon":
            reactions.append(rxn_name)

        steps_detail.append(
            {
                "action_type": atype,
                "reaction": rxn_name,
                "building_block": bb_entry,
                "product_smiles": prod_smi,
            }
        )

    return {
        "step_count": len(reactions),
        "reactions": reactions,
        "building_blocks": building_blocks,
        "steps_detail": steps_detail,
    }


_SYNTHON_DETAG_SMARTS_EXPLORE: tuple[tuple[int, str], ...] = (
    (1, "[#7:1]-[1*]>>[#7:1]"),
    (2, "[#7:1]-[2*]>>[#7:1]-C(=O)OC(C)(C)C"),
    (3, "[#6:1]-[3*]>>[#6:1]-C(=O)O"),
    (4, "[#6:1]-[4*]>>[#6:1]-C(=O)Cl"),
    (5, "[#6:1]-[5*]>>[#6:1]-C(=O)OC"),
    (6, "[#6:1]-[6*]>>[#6:1]-C(=O)OCC"),
    (7, "[#6:1]-[7*]>>[#6:1]-C=O"),
    (8, "[#6:1]-[8*]>>[#6:1]-C=O"),
    (9, "[#6:1]=[9*]>>[#6:1]=O"),
    (10, "[#6:1]-[10*]>>[#6:1]-O"),
    (11, "[#6:1]-[11*]>>[#6:1]-O"),
    (12, "[#6:1]-[12*]>>[#6:1]-O"),
    (13, "[#6:1]-[13*]>>[#6:1]-S(=O)(=O)Cl"),
    (14, "[#6:1]-[NH1:2]-[14*]>>[#6:1]-[N:2]=C=O"),
    (15, "[#6:1]-[15*]>>[#6:1]-Br"),
    (16, "[#6:1]-[16*]>>[#6:1]-Br"),
    (17, "[#6:1]-[17*]>>[#6:1]-F"),
    (18, "[#6:1]-[18*]>>[#6:1]-B(O)O"),
    (19, "[#6:1]-[19*]>>[#6:1]-C#C"),
    (20, "[#6:1]-[20*]>>[#6:1]-N=[N+]=[N-]"),
    (21, "[#6:1]-[21*]>>[#6:1]-C#N"),
    (22, "[22*]-c1[n:1][c:2][c:3][n:4]1>>[NH2:1][c:2][c:3][NH2:4]"),
    (23, "[23*]-c1[n:1][c:2][c:3][o:4]1>>[NH2:1][c:2][c:3][OH:4]"),
    (24, "[#6:6]-[CH1:4]=[CH0:5]-[24*]>>[#6:6]-[C:4](=O)-[CH1:5]-Br"),
    (25, "[#6:6]-[C:2](=[N:1])-[N:3]-[25*]>>[#6:6]-[C:2](=[N:1])-[N:3]"),
    (26, "[#6:6]-[C:2](=[N:1])-[N:3]-[26*]>>[#6:6]-[C:2](=[N:1])-[N:3]"),
    (27, "[#6:6]-[CH1:4]=[CH1:5]-[27*]>>[#6:6]-[C:4](=O)-[CH2:5]-Br"),
    (28, "[28*]-[N:2]-[C:3](=[S:4])-[#6:6]>>[N:2]-[C:3](=[S:4])-[#6:6]"),
)

_SYNTHON_DETAG_SMARTS_CGFLOW: tuple[tuple[int, str], ...] = (
    (1, "[#7:1]-[1*]>>[#7:1]"),
    (2, "[#6:1]-[*:2]-[2*]>>[#6:1]-[*:2]"),
    (3, "[#6:1]-[3*]>>[#6:1]-C(=O)O"),
    (4, "[#6:1]-[4*]>>[#6:1]-C=O"),
    (5, "[#6:1]-[5*]>>[#6:1]-C(=O)OC"),
    (6, "[#6:1]-[6*]>>[#6:1]-C(=O)NN"),
    (7, "[#6:1]=[7*]>>[#6:1]=O"),
    (8, "[#6:1]-[8*]>>[#6:1]-Br"),
    (9, "[#6:1]-[9*]>>[#6:1]-NN"),
    (10, "[#6:1]-[10*]>>[#6:1]-N=[N+]=[N-]"),
    (11, "[#6:1]-[11*]>>[#6:1]-C#N"),
    (12, "[#6:1]-[12*]>>[#6:1]-C#C"),
    (13, "[#6:1]-[13*]>>[#6:1]-S(=O)(=O)Cl"),
    (14, "[#6:1]-[14*]>>[#6:1]-N"),
    (15, "[#6:1]-[15*]>>[#6:1]-O"),
    (16, "[#6:1]-[16*]>>[#6:1]-S"),
    (17, "[#6:1]-[17*]>>[#6:1]-Br"),
    (18, "[#6:1]-[18*]>>[#6:1]-Cl"),
    (19, "[#6:1]-[19*]>>[#6:1]-Br"),
    (20, "[20*]-[#6:1]-[#6:2]-[OH:3]>>[#6:1]1[O:3][#6:2]1"),
    (21, "[#6:1]-[21*]>>[#6:1]-Br"),
    (22, "[#6:1]-[22*]>>[#6:1]-O"),
    (23, "[#6:1]-[23*]>>[#6:1]-B(O)O"),
    (33, "[#7:1]-[33*]>>[#7:1]-C(=O)OC(C)(C)C"),
    (34, "[#6:1]-[34*]>>[#6:1]-C(=O)OC"),
    (35, "[#6:1]-[35*]>>[#6:1]-C(=O)OCC"),
)

_COMPILED_DETAG_CACHE: dict[str, dict[int, Any]] = {}


def _get_detag_reactions(template_set: str = "explore") -> dict[int, Any]:
    key = "cgflow" if "cgflow" in str(template_set).lower() else "explore"
    if key not in _COMPILED_DETAG_CACHE:
        table = (
            _SYNTHON_DETAG_SMARTS_CGFLOW
            if key == "cgflow"
            else _SYNTHON_DETAG_SMARTS_EXPLORE
        )
        _COMPILED_DETAG_CACHE[key] = {
            iso: AllChem.ReactionFromSmarts(smarts) for iso, smarts in table
        }
    return _COMPILED_DETAG_CACHE[key]


def detag_synthon_smiles(smiles: str, template_set: str = "explore") -> str:
    """Restore RxnFlow synthon-tagged SMILES (e.g. ``[3*]`` -> ``-COOH``).

    Applies reverse synthon SMARTS iteratively so bifunctional intermediates carrying
    multiple tags are fully restored while preserving stereochemistry. Any unrecognized
    dummy atom is stripped cleanly so ``*`` / ``3*`` never appears in rendered routes.
    """
    raw = str(smiles or "").strip()
    if not raw or "*" not in raw:
        return raw
    mol = Chem.MolFromSmiles(raw)
    if mol is None:
        return raw

    rxn_map = _get_detag_reactions(template_set)
    for _ in range(10):
        dummy_isos = sorted(
            {a.GetIsotope() for a in mol.GetAtoms() if a.GetAtomicNum() == 0}
        )
        if not dummy_isos:
            break
        progressed = False
        for iso in dummy_isos:
            rxn = rxn_map.get(iso)
            if rxn is None:
                continue
            try:
                prods = rxn.RunReactants((mol,))
            except Exception:
                prods = ()
            if prods and prods[0]:
                cand = prods[0][0]
                try:
                    Chem.SanitizeMol(cand)
                    mol = cand
                    progressed = True
                    break
                except Exception:
                    continue
        if not progressed:
            break

    # Final defensive safety net: strip any residual atomic_num==0 dummy atoms
    if any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
        rw = Chem.RWMol(mol)
        for idx in sorted(
            [a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0],
            reverse=True,
        ):
            rw.RemoveAtom(idx)
        cleaned = rw.GetMol()
        try:
            Chem.SanitizeMol(cleaned)
            mol = cleaned
        except Exception:
            pass

    return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)


def _plural_steps(n: int) -> str:
    return f"{n} step" if n == 1 else f"{n} steps"


def render_synthesis_route_diagram(
    mol_id: str,
    final_smiles: str,
    route_info: dict[str, Any],
    out_dir: Path,
    *,
    template_set: str = "explore",
    show_suptitle: bool = True,
    out_stem: Path | None = None,
) -> tuple[Path, Path]:
    """Render a 2D synthesis pathway diagram (.png & .svg) with RDKit + Matplotlib."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_stem if out_stem is not None else (out_dir / f"{mol_id}_route")
    stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = stem.with_suffix(".png")
    svg_path = stem.with_suffix(".svg")

    # Collect nodes left-to-right: building blocks, chemical intermediates, final product
    nodes: list[tuple[str, str, str]] = []  # (smiles, title, reaction_arrow_label_before)
    steps = route_info.get("steps_detail") or []
    for step in steps:
        atype = step.get("action_type", "")
        rxn = step.get("reaction", "")
        bb = step.get("building_block")
        prod = step.get("product_smiles", "")
        if atype == "FIRST_SYNTHON" and bb and bb.get("smiles"):
            nodes.append(
                (detag_synthon_smiles(bb["smiles"], template_set), f"BB1: {bb['id']}", "")
            )
        elif atype in ("BIRXN_BRICK", "BIRXN_LINKER"):
            if bb and bb.get("smiles"):
                nodes.append(
                    (
                        detag_synthon_smiles(bb["smiles"], template_set),
                        f"+ BB: {bb['id']}",
                        "+",
                    )
                )
            if prod:
                clean_prod = detag_synthon_smiles(prod, template_set)
                nodes.append((clean_prod, "Intermediate", rxn))
        elif atype in ("UNIRXN_TRANSFORM", "UNIRXN_TERMINAL") and prod:
            clean_prod = detag_synthon_smiles(prod, template_set)
            nodes.append((clean_prod, "Intermediate", rxn))

    if not nodes:
        nodes = [
            (detag_synthon_smiles(final_smiles, template_set), f"Product: {mol_id}", "")
        ]
    else:
        # Label the final node clearly as the final product
        nodes[-1] = (
            detag_synthon_smiles(final_smiles, template_set),
            f"Product: {mol_id}",
            nodes[-1][2],
        )

    n_nodes = len(nodes)
    fig_h = 3.4 if show_suptitle else 2.85
    fig, axes = plt.subplots(
        1, n_nodes, figsize=(max(4.0, 3.2 * n_nodes), fig_h), dpi=200, facecolor="#ffffff"
    )
    if n_nodes == 1:
        axes = [axes]

    for idx, (smi, label, arrow_lbl) in enumerate(nodes):
        ax = axes[idx]
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            img = Draw.MolToImage(mol, size=(320, 260))
            ax.imshow(img)
        else:
            ax.text(0.5, 0.5, smi[:28], ha="center", va="center", fontsize=8)
        ax.set_title(label, fontsize=9, fontweight="bold", pad=6)
        ax.axis("off")

        if idx > 0 and arrow_lbl:
            ax.annotate(
                "",
                xy=(-0.02, 0.5),
                xytext=(-0.22, 0.5),
                xycoords="axes fraction",
                textcoords="axes fraction",
                arrowprops={"arrowstyle": "->", "lw": 1.6, "color": "#2b6cb0"},
            )
            ax.text(
                -0.12,
                0.58,
                arrow_lbl.replace("_", "\n"),
                transform=ax.transAxes,
                ha="center",
                va="bottom",
                fontsize=7,
                color="#1a365d",
                bbox={
                    "boxstyle": "round,pad=0.2",
                    "facecolor": "#ebf8ff",
                    "edgecolor": "#90cdf4",
                },
            )

    rxn_summary = " → ".join(route_info.get("reactions") or ["direct"])
    n_steps = int(route_info.get("step_count", 0))
    if show_suptitle:
        fig.suptitle(
            f"{mol_id} Synthesis Route ({_plural_steps(n_steps)}: {rxn_summary})",
            fontsize=10,
            fontweight="bold",
        )
        fig.tight_layout(rect=(0, 0, 1, 0.90))
    else:
        fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(png_path, dpi=200, facecolor="#ffffff")
    fig.savefig(svg_path, facecolor="#ffffff")
    plt.close(fig)
    # Keep mpatches referenced to avoid unused import warnings if customized later
    _ = mpatches
    return png_path, svg_path


def find_aizynthcli() -> Path | None:
    """Locate ``aizynthcli`` on PATH or in standard isolated conda/micromamba envs."""
    candidates: list[Path | None] = [
        Path(p) if (p := shutil.which("aizynthcli")) else None,
        Path.home() / "micromamba" / "envs" / "rxnforge-aizynth" / "bin" / "aizynthcli",
        Path.home() / "miniconda3" / "envs" / "rxnforge-aizynth" / "bin" / "aizynthcli",
        Path.home() / "micromamba" / "envs" / "aizynth" / "bin" / "aizynthcli",
        Path.home() / "miniconda3" / "envs" / "aizynth" / "bin" / "aizynthcli",
        Path.home() / ".local" / "bin" / "aizynthcli",
    ]
    for path in candidates:
        if path is not None and path.is_file():
            return path
    return None


def find_aizynth_config(configured_path: str | None = None) -> Path | None:
    """Auto-discover AiZynthFinder ``config.yml`` (``~/aizynth_data/config.yml``)."""
    candidates: list[Path] = []
    if configured_path:
        candidates.append(Path(configured_path).expanduser())
    candidates.extend(
        [
            Path.home() / "aizynth_data" / "config.yml",
            Path.home() / "aizynth_data" / "config.yaml",
            Path.cwd() / "aizynth_data" / "config.yml",
        ]
    )
    for path in candidates:
        if path.is_file():
            return path.resolve()
    return None


def _canonical_or_raw(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol, canonical=True) if mol is not None else smiles.strip()


def parse_aizynth_output(
    output_path: Path,
    smiles_list: list[str],
) -> list[dict[str, Any]]:
    """Parse ``aizynthcli`` JSON/JSON.GZ (``orient='table'``) and align to input order."""
    if not output_path.is_file():
        return [
            {
                "aizynth_solved": None,
                "aizynth_steps": None,
                "aizynth_score": None,
            }
            for _ in smiles_list
        ]

    if output_path.suffix == ".gz":
        with gzip.open(output_path, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
    else:
        payload = json.loads(output_path.read_text(encoding="utf-8"))

    rows: list[dict[str, Any]]
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        rows = payload["data"]
    elif isinstance(payload, list):
        rows = payload
    else:
        rows = []

    by_raw: dict[str, dict[str, Any]] = {}
    by_canon: dict[str, dict[str, Any]] = {}
    by_index: dict[int, dict[str, Any]] = {}

    for pos, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        idx_val = row.get("index", pos)
        if isinstance(idx_val, int):
            by_index[idx_val] = row
        tgt = str(row.get("target", "")).strip()
        if tgt:
            by_raw[tgt] = row
            by_canon[_canonical_or_raw(tgt)] = row

    aligned: list[dict[str, Any]] = []
    for idx, smi in enumerate(smiles_list):
        row = by_raw.get(smi) or by_canon.get(_canonical_or_raw(smi)) or by_index.get(idx)
        if row is None:
            aligned.append(
                {
                    "aizynth_solved": None,
                    "aizynth_steps": None,
                    "aizynth_score": None,
                }
            )
            continue
        score_raw = row.get("top_score")
        steps_raw = row.get("number_of_steps")
        aligned.append(
            {
                "aizynth_solved": bool(row.get("is_solved", False)),
                "aizynth_steps": int(steps_raw) if steps_raw is not None else None,
                "aizynth_score": (
                    round(float(score_raw), 4) if score_raw is not None else None
                ),
            }
        )
    return aligned


def run_aizynthcli_batch(
    smiles_list: list[str],
    config_path: Path,
    out_dir: Path,
    *,
    num_workers: int = 2,
    aizynthcli_bin: Path | None = None,
    timeout_sec: int = 900,
) -> list[dict[str, Any]]:
    """Run isolated ``aizynthcli`` in one batched call with capped ONNX worker count."""
    cli_bin = aizynthcli_bin or find_aizynthcli()
    if cli_bin is None or not smiles_list:
        return [
            {
                "aizynth_solved": None,
                "aizynth_steps": None,
                "aizynth_score": None,
            }
            for _ in smiles_list
        ]

    out_dir.mkdir(parents=True, exist_ok=True)
    # Plain one-SMILES-per-line input (no ID column) as expected by aizynthcli
    smi_file = out_dir / "aizynth_targets.smi"
    smi_file.write_text("\n".join(smiles_list) + "\n", encoding="utf-8")
    out_gz = out_dir / "aizynth_output.json.gz"
    out_gz.unlink(missing_ok=True)

    # Each aizynthcli worker loads zinc_stock.hdf5 (~2.5-3.5 GiB RAM in memory).
    # On <=16 GiB / low-free-RAM hosts, omit --nproc completely so aizynthcli runs
    # directly in a single process (passing --nproc 1 still forks a worker process).
    hw = detect_hardware()
    max_safe_procs = 1 if (hw.ram_total_gb <= 16.0 or hw.ram_available_gb < 10.0) else 2
    nproc = max(1, min(int(num_workers), max_safe_procs))
    cmd = [
        str(cli_bin),
        "--smiles",
        str(smi_file),
        "--config",
        str(config_path),
        "--output",
        str(out_gz),
    ]
    if nproc > 1:
        cmd.extend(["--nproc", str(nproc)])
    logger.info("Executing AiZynthFinder CLI: %s", " ".join(cmd))
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        # A slow retrosynthesis batch must never discard the whole stage: Stage 4's
        # filtering, clustering, novelty and ADMET work is already complete by now.
        # Degrade to "route audit unavailable" exactly as a missing binary does.
        logger.warning(
            "aizynthcli exceeded its %d s timeout for %d SMILES; "
            "returning unresolved route records.",
            timeout_sec,
            len(smiles_list),
        )
        console.print(
            f"[bold yellow]Warning:[/] AiZynthFinder exceeded its "
            f"{timeout_sec} s timeout for {len(smiles_list)} molecules. "
            "Route audit is reported as unavailable (not as unsolved); the rest of "
            "Stage 4 is unaffected. Raise stage4.aizynth_timeout_sec or lower "
            "stage4.top_n_candidates to complete the audit."
        )
        return [
            {
                "aizynth_solved": None,
                "aizynth_steps": None,
                "aizynth_score": None,
            }
            for _ in smiles_list
        ]
    if proc.returncode != 0:
        oom_note = (
            " (likely OOM-killed by OS; close heavy apps or reduce batch size)"
            if proc.returncode in (-9, 137)
            else ""
        )
        tail_msg = (proc.stderr or proc.stdout)[-500:].strip()
        logger.warning(
            "aizynthcli exited with code %d%s: %s",
            proc.returncode,
            oom_note,
            tail_msg,
        )
        console.print(
            f"[bold yellow]Warning:[/] AiZynthFinder CLI exited with code "
            f"{proc.returncode}{oom_note}."
        )
    return parse_aizynth_output(out_gz, smiles_list)


def run_stage4(
    config: StudioConfig,
    state: PipelineState,
    *,
    interactive: bool = True,
) -> dict[str, Any]:
    """Execute Stage 4: QC, clustering, novelty, ADMET export/merge & route audit."""
    stage_banner(
        4,
        "Filtering, Diversity, Novelty, ADMET & Route Audit",
        "Sanitize & strip alerts, filter drug-likeness/LE, cluster scaffolds, "
        "verify ChEMBL novelty, and audit synthesis routes.",
    )
    state.mark_started(4)
    s4 = config.stage4
    stage_dir = Path(config.project_dir) / "stage4_filter"
    stage_dir.mkdir(parents=True, exist_ok=True)
    routes_dir = stage_dir / "routes"
    ext_admet_dir = stage_dir / "external_admet"
    ext_admet_dir.mkdir(parents=True, exist_ok=True)

    try:
        s3_art = state.get_stage(3).artifacts
        scored_path_str = s3_art.get("samples_scored_jsonl") or s3_art.get(
            "samples_jsonl"
        )
        if not scored_path_str or not Path(scored_path_str).is_file():
            raise RuntimeError(
                "Stage 3 sampled molecules file not found. Run Stage 3 first."
            )
        samples_path = Path(scored_path_str)

        # 1. Interactive parameter configuration with guidance cards
        if interactive:
            s4.min_qed = prompt_preset_param(
                "Minimum QED Drug-Likeness Threshold",
                "Quantitative Estimate of Drug-likeness (0–1). Rejects overly polar, "
                "heavy, or non-drug-like scaffolds.",
                [
                    PresetOption(
                        "Permissive (QED >= 0.40)",
                        0.40,
                        "Keeps larger/complex natural-product-like hits",
                    ),
                    PresetOption(
                        "Balanced Standard (QED >= 0.50) [Recommended]",
                        0.50,
                        "Standard medicinal chemistry bar",
                    ),
                    PresetOption(
                        "Strict Oral Lead-Like (QED >= 0.65)",
                        0.65,
                        "Highest oral drug-likeness; fewer hits",
                    ),
                ],
                default_value=s4.min_qed,
                parser=float,
                validator=lambda v: None if 0.0 <= v <= 1.0 else "Must be in [0, 1].",
                interactive=True,
            )

            s4.max_lipinski_violations = prompt_preset_param(
                "Max Lipinski Rule-of-5 Violations",
                "Counts violations of MW <= 500, cLogP <= 5, HBD <= 5, HBA <= 10.",
                [
                    PresetOption(
                        "Strict Ro5 (0 violations)", 0, "Strict oral small-molecule space"
                    ),
                    PresetOption(
                        "Standard Ro5 (<= 1 violation) [Recommended]",
                        1,
                        "Standard Lipinski definition",
                    ),
                    PresetOption(
                        "Beyond-Ro5 (<= 2 violations)",
                        2,
                        "For PPI / large kinase pockets",
                    ),
                ],
                default_value=s4.max_lipinski_violations,
                parser=int,
                validator=lambda v: None if 0 <= v <= 4 else "Must be 0–4.",
                interactive=True,
            )

            s4.min_ligand_efficiency = prompt_preset_param(
                "Minimum Ligand Efficiency (LE = -Vina / N_heavy)",
                "Binding energy per heavy atom (kcal/mol/HA). Prevents large, greasy "
                "binders from dominating over compact, efficient scaffolds "
                "(typical drug leads: 0.25–0.35).",
                [
                    PresetOption(
                        "Permissive (LE >= 0.20)",
                        0.20,
                        "Retains larger hits in wide pockets",
                    ),
                    PresetOption(
                        "Standard (LE >= 0.25) [Recommended]",
                        0.25,
                        "Balanced efficiency filter",
                    ),
                    PresetOption(
                        "High Efficiency (LE >= 0.30)",
                        0.30,
                        "Fragment/lead-like potency per atom",
                    ),
                ],
                default_value=s4.min_ligand_efficiency,
                parser=float,
                validator=lambda v: None if 0.0 <= v <= 1.5 else "Must be in [0, 1.5].",
                interactive=True,
            )

            s4.cluster_tanimoto_cutoff = prompt_preset_param(
                "ECFP4 Butina Diversity Clustering Cutoff (Tanimoto)",
                "Molecules with ECFP4 Tanimoto >= cutoff are grouped into one series, "
                "keeping ONLY the highest-affinity representative per cluster.",
                [
                    PresetOption(
                        "High Diversity (0.40)",
                        0.40,
                        "Very distinct scaffolds; fewer total clusters",
                    ),
                    PresetOption(
                        "Standard Series Cutoff (0.50) [Recommended]",
                        0.50,
                        "Balanced series diversity",
                    ),
                    PresetOption(
                        "Fine Analogs (0.65)", 0.65, "Retains close SAR analogs"
                    ),
                ],
                default_value=s4.cluster_tanimoto_cutoff,
                parser=float,
                validator=lambda v: (
                    None if 0.1 <= v <= 0.99 else "Must be in [0.1, 0.99]."
                ),
                interactive=True,
            )

            info_panel(
                "ChEMBL Novelty Reference Guidance",
                "Auto-Detect queries ALL UniProt accessions on your selected PDB "
                "chain(s) (merging RCSB + PDBe SIFTS) and selects the human ChEMBL "
                "target with the most actives.\n"
                "Use Manual UniProt ID or Manual ChEMBL Target ID(s) when working "
                "with chimeric constructs (e.g., 5IJ7 EZH2), non-human orthologs, "
                "or multi-subunit complexes (e.g., PRC2).",
                border_style="cyan",
            )
            s4.novelty_source_mode = prompt_select(
                "How should novelty be verified against known actives?",
                [
                    (
                        "Auto-Detect from PDB (Smart, prefers human target with "
                        "most actives) [Recommended]",
                        "auto",
                    ),
                    ("Enter Manual UniProt ID (e.g., Q15910)", "uniprot"),
                    (
                        "Enter Manual ChEMBL Target ID(s) (e.g., CHEMBL2189110)",
                        "chembl",
                    ),
                    ("Use Local Known Actives File (.smi/.sdf)", "local_file"),
                    ("Skip Novelty Check", "skip"),
                ],
                default=s4.novelty_source_mode,
                interactive=True,
            )
            s4.sync_novelty_fields()
            if s4.novelty_source_mode == "local_file":
                s4.known_actives_path = prompt_text(
                    "Path to local known actives (.smi or .sdf):",
                    default=s4.known_actives_path or "",
                    validator=lambda p: (
                        None if Path(p).is_file() else f"File not found: {p}"
                    ),
                    interactive=True,
                )
            elif s4.novelty_source_mode == "uniprot":
                s4.novelty_uniprot_id = (
                    prompt_text(
                        "Enter manual UniProt accession (e.g., Q15910):",
                        default=s4.novelty_uniprot_id or "",
                        validator=lambda s: None if s.strip() else "UniProt ID required.",
                        interactive=True,
                    )
                    .strip()
                    .upper()
                )
            elif s4.novelty_source_mode == "chembl":
                s4.novelty_chembl_ids = (
                    prompt_text(
                        "Enter ChEMBL Target ID or comma-separated list "
                        "(e.g., CHEMBL2189110,CHEMBL6066550):",
                        default=s4.novelty_chembl_ids or s4.chembl_target_id or "",
                        validator=lambda s: (
                            None if parse_chembl_id_list(s) else "Enter valid CHEMBL IDs."
                        ),
                        interactive=True,
                    )
                    .strip()
                    .upper()
                )

            if s4.novelty_source_mode in ("auto", "uniprot"):
                s4.novelty_include_complexes = prompt_confirm(
                    "Also include ChEMBL PROTEIN COMPLEX targets containing this "
                    "UniProt accession (useful for multi-subunit targets like PRC2)?",
                    default=s4.novelty_include_complexes,
                    interactive=True,
                )

            if s4.novelty_source_mode != "skip":
                s4.max_known_tanimoto = prompt_preset_param(
                    "Novelty Similarity Cutoff (Max ECFP4 Tanimoto to Known Actives)",
                    "Candidates with similarity >= cutoff to any known active "
                    "are filtered or flagged as non-novel.",
                    [
                        PresetOption(
                            "Strict Scaffold-Hop (< 0.40)",
                            0.40,
                            "Demands deeply novel chemotypes",
                        ),
                        PresetOption(
                            "Standard Novelty (< 0.45) [Recommended]",
                            0.45,
                            "Publication-standard novelty cutoff",
                        ),
                        PresetOption(
                            "Moderate Analog (< 0.55)",
                            0.55,
                            "Allows closer patent-busting analogs",
                        ),
                    ],
                    default_value=s4.max_known_tanimoto,
                    parser=float,
                    validator=lambda v: (
                        None if 0.1 <= v <= 0.99 else "Must be in [0.1, 0.99]."
                    ),
                    interactive=True,
                )
                s4.novelty_mode = prompt_select(
                    "Action for candidates exceeding the similarity cutoff:",
                    [
                        ("Filter out (remove non-novel hits) [Recommended]", "filter"),
                        ("Flag only (keep in table with similarity annotation)", "flag"),
                    ],
                    default=s4.novelty_mode,
                    interactive=True,
                )

            s4.top_n_candidates = prompt_preset_param(
                "Top Diverse Candidates to Advance to Stage 5",
                "Top-ranked diverse candidates carried forward for high-precision "
                "Vina/Vinardo re-docking and PoseBusters QC.",
                [
                    PresetOption(
                        "Compact (20 candidates)", 20, "Fastest Stage 5 turnaround"
                    ),
                    PresetOption(
                        "Balanced Standard (30 candidates) [Recommended]",
                        30,
                        "Ideal candidate pool for lead triage",
                    ),
                    PresetOption(
                        "Comprehensive (50 candidates)",
                        50,
                        "Broader Stage 5 consensus pool",
                    ),
                ],
                default_value=s4.top_n_candidates,
                parser=int,
                validator=lambda v: None if v >= 1 else "Must be >= 1.",
                interactive=True,
            )

        config.save_yaml()

        # 2. Load sampled molecules
        raw_samples: list[dict[str, Any]] = []
        with samples_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    raw_samples.append(json.loads(line))

        funnel = FunnelTracker()
        funnel.record(
            "Raw Sampled Trajectories",
            len(raw_samples),
            "Valid RxnFlow v2 routes from Stage 3",
        )

        primary_engine = config.docking.primary_engine
        primary_adapter = get_docking_engine(primary_engine)
        enforce_le = primary_adapter.is_kcal_energy

        # 3. Parallel RDKit standardization, structural alerts & descriptor evaluation
        eval_tasks = [
            (
                idx,
                rec.get("smiles", ""),
                (
                    rec.get("primary_score")
                    if rec.get("primary_score") is not None
                    else rec.get("vina_kcal")
                ),
                s4.use_pains,
                s4.use_brenk,
                s4.use_nih,
            )
            for idx, rec in enumerate(raw_samples)
        ]
        with console.status(
            f"[yellow]Evaluating {len(eval_tasks):,} molecules in parallel "
            f"({config.num_workers} CPU workers)...[/]"
        ):
            evaluated = parallel_map(
                _evaluate_candidate_worker,
                eval_tasks,
                num_workers=config.num_workers,
            )

        # Deduplicate by canonical SMILES (keep best score / shortest route)
        dedup_map: dict[str, dict[str, Any]] = {}
        for ev in evaluated:
            if ev is None:
                continue
            orig = raw_samples[ev["orig_idx"]]
            route_info = parse_rxnflow_trajectory(orig.get("traj"))
            ev["traj"] = orig.get("traj") or []
            ev["route_steps"] = route_info["step_count"]
            ev["reactions"] = "; ".join(route_info["reactions"])
            ev["building_block_ids"] = "; ".join(
                bb["id"] for bb in route_info["building_blocks"]
            )
            ev["route_info"] = route_info

            csmi = ev["canon_smiles"]
            if csmi not in dedup_map:
                dedup_map[csmi] = ev
            else:
                prev = dedup_map[csmi]
                cur_v = ev["vina_kcal"] if ev["vina_kcal"] is not None else 999.0
                old_v = prev["vina_kcal"] if prev["vina_kcal"] is not None else 999.0
                if (cur_v, ev["route_steps"]) < (old_v, prev["route_steps"]):
                    dedup_map[csmi] = ev

        survivors = list(dedup_map.values())
        funnel.record(
            "Sanitized & Deduplicated",
            len(survivors),
            "Parent standardized + unique canonical SMILES",
        )

        # 4. Structural alerts filter (PAINS / Brenk / NIH)
        alert_labels = [
            name
            for name, flag in (
                ("PAINS", s4.use_pains),
                ("Brenk", s4.use_brenk),
                ("NIH", s4.use_nih),
            )
            if flag
        ]
        survivors = [r for r in survivors if r["alert_pass"]]
        funnel.record(
            "Structural Alerts Clean",
            len(survivors),
            f"Zero {' + '.join(alert_labels) or 'none'} alerts",
        )

        # 5. Physicochemical, Drug-Likeness & Ligand Efficiency filter
        def _passes_physchem(r: dict[str, Any]) -> bool:
            if r["qed"] < s4.min_qed:
                return False
            if r["lipinski_violations"] > s4.max_lipinski_violations:
                return False
            if s4.apply_veber and not r["veber_pass"]:
                return False
            if not (s4.mw_min <= r["mw"] <= s4.mw_max):
                return False
            if not (s4.logp_min <= r["clogp"] <= s4.logp_max):
                return False
            if not (s4.tpsa_min <= r["tpsa"] <= s4.tpsa_max):
                return False
            if (
                enforce_le
                and r["ligand_efficiency"] is not None
                and r["ligand_efficiency"] < s4.min_ligand_efficiency
            ):
                return False
            return True

        physchem_survivors = [r for r in survivors if _passes_physchem(r)]
        # Graceful relaxation warning if smoke-test or strict thresholds empty the pool
        if not physchem_survivors and survivors:
            logger.warning(
                "Strict Stage 4 physchem filters yielded 0 molecules; "
                "retaining top QED/%s molecules with warning.",
                primary_adapter.scoring_name,
            )
            console.print(
                "[bold yellow]Warning:[/] Physicochemical filters eliminated all "
                "candidates; relaxing to top-scoring alert-clean molecules so "
                "pipeline can report results."
            )
            physchem_survivors = sorted(
                survivors,
                key=lambda r: (
                    r["vina_kcal"] if r["vina_kcal"] is not None else 999.0,
                    -r["qed"],
                ),
            )[: max(s4.top_n_candidates, 10)]
        survivors = physchem_survivors
        le_crit = (
            f"LE>={s4.min_ligand_efficiency}"
            if enforce_le
            else f"LE gate skipped ({primary_adapter.scoring_name} non-kcal/mol)"
        )
        funnel.record(
            "Drug-Likeness & LE Filter",
            len(survivors),
            f"QED>={s4.min_qed}, Ro5<={s4.max_lipinski_violations}, "
            f"Veber={s4.apply_veber}, {le_crit}",
        )

        # 6. Parallel ECFP4 Scaffold Diversity Clustering (Butina)
        with console.status(
            f"[yellow]Running parallel ECFP4 Butina clustering "
            f"(Tanimoto >= {s4.cluster_tanimoto_cutoff:.2f})...[/]"
        ):
            survivors = butina_cluster_best_reps(
                survivors,
                tanimoto_cutoff=s4.cluster_tanimoto_cutoff,
                num_workers=config.num_workers,
            )
        funnel.record(
            "Scaffold Diversity (Butina)",
            len(survivors),
            f"ECFP4 Tanimoto cutoff={s4.cluster_tanimoto_cutoff:.2f} (best rep/cluster)",
        )

        # Assign clean sequential IDs
        for idx, rec in enumerate(survivors, start=1):
            rec["mol_id"] = f"RXN_{idx:03d}"

        # 7. Novelty Verification (Smart ChEMBL Auto / Manual Override / Local File)
        known_actives: list[tuple[str, str]] = []
        chembl_tid: str | None = None
        resolved_targets: list[dict[str, Any]] = []
        novelty_res_source = s4.novelty_source_mode
        novelty_warning = ""
        known_smi_cache = stage_dir / "chembl_known_actives.smi"
        known_meta_cache = known_smi_cache.with_suffix(".meta.json")

        # Determine effective mode (respecting legacy Stage 4 configs)
        eff_mode = s4.novelty_source_mode
        if eff_mode == "auto" and s4.novelty_source in ("local_file", "skip"):
            eff_mode = s4.novelty_source

        if eff_mode in ("auto", "uniprot", "chembl"):
            s1_art = state.get_stage(1).artifacts
            s1_val_path = (
                Path(config.project_dir) / "stage1_target" / "stage1_validation.json"
            )
            s1_val_data: dict[str, Any] = {}
            if s1_val_path.is_file():
                try:
                    s1_val_data = json.loads(s1_val_path.read_text(encoding="utf-8"))
                except Exception:
                    s1_val_data = {}

            candidate_uniprots: list[str] = []
            for src_list in (
                s1_art.get("selected_chain_uniprot_ids"),
                s1_val_data.get("selected_chain_uniprot_ids"),
                s1_art.get("entry_uniprot_ids"),
                s1_val_data.get("entry_uniprot_ids"),
            ):
                if isinstance(src_list, list):
                    for u in src_list:
                        u_s = str(u or "").strip().upper()
                        if u_s and u_s not in candidate_uniprots:
                            candidate_uniprots.append(u_s)
            single_up = s1_art.get("uniprot_id") or config.stage1.uniprot_id
            if single_up and str(single_up).strip().upper() not in candidate_uniprots:
                candidate_uniprots.append(str(single_up).strip().upper())

            # Legacy Stage 1 runs without selected_chain_uniprot_ids: enrich via SIFTS
            if (
                eff_mode == "auto"
                and not s1_val_data.get("selected_chain_uniprot_ids")
                and config.stage1.pdb_id
            ):
                try:
                    from rxnforge.stages.stage1_target import fetch_rcsb_metadata

                    enriched = fetch_rcsb_metadata(config.stage1.pdb_id)
                    sel_ch = (
                        s1_val_data.get("selected_chains")
                        or config.stage1.selected_chains
                        or []
                    )
                    c2u = enriched.get("chains_to_uniprots") or {}
                    extra_ups: list[str] = []
                    for ch in sel_ch:
                        extra_ups.extend(c2u.get(ch) or [])
                    if not extra_ups:
                        extra_ups = list(enriched.get("uniprot_ids") or [])
                    for u in extra_ups:
                        u_s = str(u or "").strip().upper()
                        if u_s and u_s not in candidate_uniprots:
                            candidate_uniprots.append(u_s)
                except Exception:
                    pass

            try:
                with console.status(
                    f"[yellow]Resolving ChEMBL target(s) ({eff_mode}, "
                    f"pChEMBL >= {s4.chembl_min_pchembl:.1f})...[/]"
                ):
                    resolution = resolve_chembl_targets(
                        candidate_uniprots,
                        mode=eff_mode,
                        manual_uniprot=s4.novelty_uniprot_id,
                        manual_chembl_ids=s4.novelty_chembl_ids or s4.chembl_target_id,
                        include_complexes=s4.novelty_include_complexes,
                        min_pchembl=s4.chembl_min_pchembl,
                    )
                resolved_targets = list(resolution.get("resolved_targets") or [])
                novelty_res_source = str(resolution.get("resolution_source") or eff_mode)
                novelty_warning = str(resolution.get("warning") or "")
                target_ids = [
                    t["chembl_id"] for t in resolved_targets if t.get("chembl_id")
                ]

                if target_ids:
                    chembl_tid = ", ".join(target_ids)
                    s4.chembl_target_id = chembl_tid
                    cache_hit = False
                    if (
                        known_smi_cache.is_file()
                        and known_smi_cache.stat().st_size > 20
                        and known_meta_cache.is_file()
                    ):
                        try:
                            cm = json.loads(known_meta_cache.read_text(encoding="utf-8"))
                            if (
                                cm.get("target_ids") == target_ids
                                and abs(
                                    float(cm.get("min_pchembl", -1))
                                    - float(s4.chembl_min_pchembl)
                                )
                                < 1e-2
                            ):
                                cache_hit = True
                        except Exception:
                            cache_hit = False

                    with console.status(
                        f"[yellow]Loading known ChEMBL actives for "
                        f"{', '.join(target_ids)}...[/]"
                    ):
                        if cache_hit:
                            known_actives = load_known_actives_file(known_smi_cache)
                        else:
                            known_actives = fetch_chembl_known_actives(
                                target_ids,
                                known_smi_cache,
                                min_pchembl=s4.chembl_min_pchembl,
                            )

                    t_summary = "; ".join(
                        f"{t['chembl_id']} ({t.get('pref_name') or t.get('organism')})"
                        for t in resolved_targets
                    )
                    if known_actives:
                        console.print(
                            f"[green]ChEMBL target(s):[/] {t_summary} → loaded "
                            f"[bold]{len(known_actives):,}[/] unique known actives."
                        )
                    else:
                        msg = novelty_warning or (
                            f"0 unique known actives retrieved for {chembl_tid} at "
                            f"pChEMBL >= {s4.chembl_min_pchembl:.1f}. Specify a "
                            "Manual human UniProt ID or ChEMBL Target ID(s) in Stage 4."
                        )
                        novelty_warning = msg
                        logger.warning(msg)
                        console.print(f"[bold yellow]Warning:[/] {msg}")
                else:
                    msg = novelty_warning or (
                        "No ChEMBL target could be resolved automatically. Enter a "
                        "Manual human UniProt ID or ChEMBL Target ID(s) in Stage 4."
                    )
                    novelty_warning = msg
                    logger.warning(msg)
                    console.print(f"[bold yellow]Warning:[/] {msg}")
            except Exception as exc:
                novelty_warning = (
                    f"ChEMBL API unavailable ({exc}); novelty check skipped."
                )
                logger.warning(
                    "ChEMBL novelty download failed (skipping gracefully): %s", exc
                )
                console.print(f"[yellow]{novelty_warning}[/]")
        elif eff_mode == "local_file" and s4.known_actives_path:
            novelty_res_source = "local_file"
            kp = Path(s4.known_actives_path)
            if kp.is_file():
                known_actives = load_known_actives_file(kp)
                console.print(
                    f"[green]Loaded {len(known_actives):,} local known actives "
                    f"from {kp.name}.[/]"
                )

        novelty_summary_path = stage_dir / "stage4_novelty_summary.json"
        novelty_summary_payload: dict[str, Any] = {
            "resolution_source": novelty_res_source,
            "include_complexes": bool(s4.novelty_include_complexes),
            "min_pchembl": float(s4.chembl_min_pchembl),
            "chembl_target_id": chembl_tid,
            "resolved_targets": resolved_targets,
            "unique_known_actives": len(known_actives),
            # novelty_verified is the single authoritative flag downstream reporting
            # must gate on: when False, 'is_novel' is unknown (None) for every
            # candidate and no novelty percentage may be reported.
            "novelty_verified": bool(known_actives),
            "warning": novelty_warning,
        }
        # Propagate the ChEMBL download cap / truncation state so a reported active
        # count of exactly max_molecules can never be read as an exhaustive census.
        if known_meta_cache.is_file():
            try:
                known_meta = json.loads(known_meta_cache.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                known_meta = {}
            for key in (
                "max_molecules_cap",
                "truncated",
                "total_records_available",
                "per_target_unique_counts",
                "per_target_total_available",
            ):
                if key in known_meta:
                    novelty_summary_payload[key] = known_meta[key]
        novelty_summary_path.write_text(
            json.dumps(novelty_summary_payload, indent=2) + "\n", encoding="utf-8"
        )

        if known_actives:
            with console.status(
                "[yellow]Computing parallel ECFP4 novelty similarities...[/]"
            ):
                compute_novelty_against_known(
                    survivors, known_actives, num_workers=config.num_workers
                )
            for rec in survivors:
                sim = rec.get("max_tanimoto_known")
                rec["is_novel"] = bool(sim is None or sim < s4.max_known_tanimoto)
            if s4.novelty_mode == "filter":
                novel_list = [r for r in survivors if r["is_novel"]]
                if novel_list:
                    survivors = novel_list
                else:
                    console.print(
                        "[yellow]All hits exceeded novelty cutoff; "
                        "switching to flag-only mode.[/]"
                    )
                funnel.record(
                    "Novelty vs. Known Actives",
                    len(survivors),
                    f"Max ECFP4 < {s4.max_known_tanimoto:.2f} "
                    f"vs {len(known_actives):,} actives",
                )
            else:
                n_novel = sum(1 for r in survivors if r["is_novel"])
                funnel.record(
                    "Novelty Annotated (Flag Mode)",
                    len(survivors),
                    f"{n_novel}/{len(survivors)} strictly novel "
                    f"(< {s4.max_known_tanimoto:.2f})",
                )
        else:
            # No reference actives were retrieved, so novelty is UNKNOWN, not True.
            # Writing None (-> empty cell / NaN in CSV) keeps unverified candidates out
            # of every downstream novelty percentage instead of silently reporting 100%.
            for rec in survivors:
                rec["max_tanimoto_known"] = None
                rec["nearest_known_id"] = ""
                rec["is_novel"] = None
            funnel.record(
                "Novelty Check", len(survivors), "Skipped / no known actives available"
            )
            console.print(
                "[bold yellow]Warning:[/] Novelty was NOT verified "
                "(0 known actives available); 'is_novel' is recorded as unknown for "
                "all candidates and novelty percentages will be reported as '—'."
            )

        # 8. Built-in ADMET export (ADMETlab 3.0 / SwissADME) + optional CSV merge
        admet_smi = stage_dir / "admetlab3_upload.smi"
        swiss_smi = stage_dir / "swissadme_upload.smi"
        admet_csv = stage_dir / "admetlab3_upload.csv"
        smi_lines = [f"{r['canon_smiles']}\t{r['mol_id']}" for r in survivors]
        admet_smi.write_text(
            "\n".join(smi_lines) + ("\n" if smi_lines else ""), encoding="utf-8"
        )
        swiss_smi.write_text(
            "\n".join(f"{r['canon_smiles']} {r['mol_id']}" for r in survivors)
            + ("\n" if survivors else ""),
            encoding="utf-8",
        )
        pd.DataFrame(
            [{"ID": r["mol_id"], "SMILES": r["canon_smiles"]} for r in survivors]
        ).to_csv(admet_csv, index=False)

        ext_csv_path: Path | None = (
            Path(s4.admet_external_csv)
            if s4.admet_external_csv and Path(s4.admet_external_csv).is_file()
            else None
        )
        if interactive and ext_csv_path is None:
            info_panel(
                "External ADMET Consensus Hook (ADMETlab 3.0 / SwissADME)",
                f"Batch upload files exported:\n"
                f"  • [cyan]{admet_csv}[/] (ADMETlab 3.0)\n"
                f"  • [cyan]{swiss_smi}[/] (SwissADME)\n"
                f"You may upload them now, drop the downloaded CSV into "
                f"[cyan]{ext_admet_dir}[/], and merge severe hERG/Ames/DILI red-flag "
                "filtering now — or continue with built-in RDKit ADMET proxies.",
                border_style="yellow",
            )
            if prompt_confirm(
                "Import a downloaded ADMETlab 3.0 / SwissADME CSV now?",
                default=False,
                interactive=True,
            ):
                found_csvs = sorted(ext_admet_dir.glob("*.csv"))
                default_ext = str(found_csvs[0]) if found_csvs else ""
                picked = prompt_text(
                    "Path to downloaded ADMET CSV:",
                    default=default_ext,
                    validator=lambda p: (
                        None if Path(p).is_file() else f"CSV not found: {p}"
                    ),
                    interactive=True,
                )
                ext_csv_path = Path(picked)
                s4.admet_external_csv = str(ext_csv_path)

        if ext_csv_path is not None:
            survivors, matched_n = merge_external_admet_csv(
                survivors,
                ext_csv_path,
                herg_max=s4.admet_herg_max,
                ames_max=s4.admet_ames_max,
                dili_max=s4.admet_dili_max,
            )
            funnel.record(
                "External ADMET Red-Flag Filter",
                len(survivors),
                f"Merged {matched_n} rows; hERG<{s4.admet_herg_max}, "
                f"Ames<{s4.admet_ames_max}, DILI<{s4.admet_dili_max}",
            )
        else:
            funnel.record(
                "Built-in ADMET Proxies",
                len(survivors),
                "ESOL LogS, BOILED-Egg GI/BBB, SA Score, Fsp3 annotated",
            )

        # 9. Select Top-N Diverse Candidates
        top_candidates = survivors[: s4.top_n_candidates]
        funnel.record(
            f"Top-{s4.top_n_candidates} Diverse Selection",
            len(top_candidates),
            f"Ranked by {primary_adapter.display_name} score & QED",
        )

        # 10. Synthesis Route Audit + 2D Pathway Diagrams + Optional AiZynthFinder
        with console.status(
            f"[yellow]Rendering 2D synthesis diagrams for "
            f"{len(top_candidates)} candidates...[/]"
        ):
            for rec in top_candidates:
                png_p, svg_p = render_synthesis_route_diagram(
                    mol_id=rec["mol_id"],
                    final_smiles=rec["canon_smiles"],
                    route_info=rec["route_info"],
                    out_dir=routes_dir,
                    template_set=config.stage2.template_set,
                )
                rec["route_diagram_png"] = str(png_p)
                rec["route_diagram_svg"] = str(svg_p)

        # Optional independent AiZynthFinder retrosynthesis cross-check (isolated CLI)
        az_cli = find_aizynthcli()
        az_cfg = find_aizynth_config(s4.aizynth_config_path)
        az_solve_summary: dict[str, Any] = {}

        if az_cli is not None and az_cfg is not None:
            s4.aizynth_config_path = str(az_cfg)
            should_run_az = s4.run_aizynthfinder or (
                interactive
                and prompt_confirm(
                    f"AiZynthFinder detected ({az_cfg}). Run independent "
                    "retrosynthesis cross-check on top candidates?",
                    default=True,
                    interactive=True,
                )
            )
            if should_run_az:
                s4.run_aizynthfinder = True
                az_dir = stage_dir / "aizynthfinder"
                with console.status(
                    "[yellow]Running AiZynthFinder retrosynthesis cross-check "
                    f"on {len(top_candidates)} candidates...[/]"
                ):
                    az_res = run_aizynthcli_batch(
                        [r["canon_smiles"] for r in top_candidates],
                        config_path=az_cfg,
                        out_dir=az_dir,
                        num_workers=config.num_workers,
                        aizynthcli_bin=az_cli,
                        timeout_sec=s4.aizynth_timeout_sec,
                    )
                for rec, az in zip(top_candidates, az_res, strict=True):
                    rec.update(az)
                evaluated_n = sum(
                    1 for r in top_candidates if r.get("aizynth_solved") is not None
                )
                solved_n = sum(
                    1 for r in top_candidates if r.get("aizynth_solved") is True
                )
                solve_pct = round(100.0 * solved_n / max(1, evaluated_n), 1)
                az_solve_summary = {
                    "evaluated": evaluated_n,
                    "solved": solved_n,
                    "solve_rate_pct": solve_pct,
                    "config_path": str(az_cfg),
                }
                console.print(
                    f"[green]AiZynthFinder cross-check:[/] "
                    f"[bold]{solved_n}/{evaluated_n}[/] routes solved ({solve_pct:.1f}%)"
                )

        # 11. Save Funnel & Top Candidates tables
        funnel_files = funnel.save_all(stage_dir)
        funnel.render_rich()

        top_csv = stage_dir / "top_candidates.csv"
        top_jsonl = stage_dir / "top_candidates.jsonl"

        flat_cols = [
            "mol_id",
            "canon_smiles",
            "vina_kcal",
            "ligand_efficiency",
            "qed",
            "mw",
            "clogp",
            "tpsa",
            "hbd",
            "hba",
            "rot_bonds",
            "n_heavy",
            "fsp3",
            "sa_score",
            "esol_logs",
            "boiled_egg_gi",
            "boiled_egg_bbb",
            "lipinski_violations",
            "cluster_id",
            "cluster_size",
            "max_tanimoto_known",
            "nearest_known_id",
            "is_novel",
            "route_steps",
            "reactions",
            "building_block_ids",
            "aizynth_solved",
            "aizynth_steps",
            "aizynth_score",
            "route_diagram_png",
        ]
        df_top = pd.DataFrame([{k: r.get(k) for k in flat_cols} for r in top_candidates])
        df_top.to_csv(top_csv, index=False)

        with top_jsonl.open("w", encoding="utf-8") as out:
            for r in top_candidates:
                out.write(json.dumps(r) + "\n")

        # Rich preview of Top 10 candidates
        preview = Table(
            title=f"Top Diverse Candidates (showing up to 10 of {len(top_candidates)})",
            header_style="bold green",
        )
        preview.add_column("ID", style="bold")
        preview.add_column(primary_adapter.short_label, justify="right")
        preview.add_column("LE", justify="right")
        preview.add_column("QED", justify="right")
        preview.add_column("SA", justify="right")
        preview.add_column("LogS", justify="right")
        preview.add_column("MaxSim", justify="right")
        preview.add_column("Steps", justify="center")
        preview.add_column("Reactions")
        for r in top_candidates[:10]:
            sim_str = (
                f"{r['max_tanimoto_known']:.2f}"
                if r.get("max_tanimoto_known") is not None
                else "—"
            )
            sa_str = f"{r['sa_score']:.2f}" if r.get("sa_score") is not None else "—"
            v_str = f"{r['vina_kcal']:.2f}" if r.get("vina_kcal") is not None else "—"
            le_str = (
                f"{r['ligand_efficiency']:.2f}"
                if r.get("ligand_efficiency") is not None
                else "—"
            )
            preview.add_row(
                r["mol_id"],
                v_str,
                le_str,
                f"{r['qed']:.2f}",
                sa_str,
                f"{r['esol_logs']:.2f}",
                sim_str,
                str(r["route_steps"]),
                str(r["reactions"])[:34],
            )
        console.print(preview)

        config.save_yaml()

        artifacts = {
            "top_candidates_csv": str(top_csv.resolve()),
            "top_candidates_jsonl": str(top_jsonl.resolve()),
            "funnel_csv": str(funnel_files["csv"].resolve()),
            "funnel_md": str(funnel_files["md"].resolve()),
            "funnel_tex": str(funnel_files["tex"].resolve()),
            "routes_dir": str(routes_dir.resolve()),
            "admetlab3_csv": str(admet_csv.resolve()),
            "swissadme_smi": str(swiss_smi.resolve()),
            "chembl_target_id": chembl_tid,
            "resolved_chembl_targets": resolved_targets,
            "novelty_resolution_source": novelty_res_source,
            "stage4_novelty_summary_json": str(novelty_summary_path.resolve()),
            "known_actives_count": len(known_actives),
            "aizynth_summary": az_solve_summary,
            "funnel": [asdict(s) for s in funnel.steps],
        }
        summary_dict = {
            "Initial": f"{len(raw_samples):,}",
            "TopDiverse": str(len(top_candidates)),
            "ChEMBL": chembl_tid or "Skipped",
        }
        if az_solve_summary:
            summary_dict["AiZynth"] = (
                f"{az_solve_summary['solved']}/{az_solve_summary['evaluated']}"
            )
        state.mark_completed(4, artifacts=artifacts, summary=summary_dict)
        return artifacts

    except KeyboardInterrupt:
        state.mark_failed(4, "Interrupted by user", interrupted=True)
        raise
    except Exception as exc:
        logger.exception("Stage 4 failed")
        state.mark_failed(4, str(exc))
        error_panel(
            "Stage 4 Failed",
            str(exc),
            tips=[
                "Verify Stage 3 completed and generated samples_scored.jsonl.",
                f"Inspect traceback in {Path(config.project_dir) / 'pipeline.log'}.",
            ],
        )
        raise
