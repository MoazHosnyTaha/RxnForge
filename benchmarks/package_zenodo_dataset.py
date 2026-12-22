#!/usr/bin/env python3
"""Package, sanitize, audit, and optionally stage-upload a Zenodo benchmark dataset.

Builds a compact, publication-ready Zenodo dataset bundle from a completed
RxnForge preprint benchmark directory while:
  1. Preserving top-level previewable tables, figures, and summary report.
  2. Creating organized, reproducible ZIP archives (excluding large model
     checkpoints, synthon pickles, raw logs, and license/env files).
  3. Recursively stripping local machine paths, external binary/license paths,
     and license expiration dates across plain text, JSON, YAML, CSV, SVG,
     gzipped JSONL, and Office Open XML (.docx) archives.
  4. Running a mandatory 0-hit privacy, license, and scope audit across every
     top-level file and every archive member before emitting checksums or
     uploading a Zenodo draft deposition.

Usage:
    python benchmarks/package_zenodo_dataset.py \\
        --benchmark-dir /path/to/RxnForge_Preprint_Benchmark \\
        --bundle-dir /path/to/RxnForge_v1.0.1_Benchmark_Zenodo_Bundle \\
        --upload-draft
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import sys
import time
import zipfile
import zlib
from datetime import datetime, timezone
from http.client import RemoteDisconnected
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pandas as pd
import requests
from urllib3.exceptions import ProtocolError

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rxnforge import __version__ as RXNFORGE_VERSION  # noqa: E402
from rxnforge.reporting.citations import AUTHOR_ORCID, CITATIONS  # noqa: E402

CONCEPT_SOFTWARE_DOI = "10.5281/zenodo.25418414"
GITHUB_REPO_URL = "https://github.com/MoazHosnyTaha/RxnForge"
ZENODO_DEPOSITIONS_API = "https://zenodo.org/api/deposit/depositions"

EXP1_TARGETS = ("1KE6", "3MXF", "6W63", "3ERT", "1M17")
EXP1_ENGINES = (
    "unidock_vina",
    "unidock_vinardo",
    "unidock_ad4",
    "plants_chemplp",
    "openeye_fred",
)
EXP2_CAMPAIGNS = ("exp2_cdk2_1ke6_full", "exp2_brd4_3mxf_full")
EXP3_CAMPAIGNS = (
    "exp3_1ke6_oracle_vina",
    "exp3_1ke6_oracle_vinardo",
    "exp3_1ke6_oracle_ad4",
)

TEXT_SUFFIXES = {
    ".json",
    ".yaml",
    ".yml",
    ".csv",
    ".tsv",
    ".md",
    ".txt",
    ".tex",
    ".bib",
    ".smi",
    ".pdb",
    ".pdbqt",
    ".sdf",
    ".pml",
    ".svg",
    ".xml",
    ".rels",
    ".jsonl",
}

_GENERIC_DESKTOP_PROG_RE = re.compile(
    r"/(?:home|Users)/[A-Za-z0-9._-]+/Desktop/Programs/[^\s\"'`,;)\]}]+"
)
_GENERIC_MEDIA_RE = re.compile(
    r"/(?:media|mnt)/[A-Za-z0-9._-]+/[A-Za-z0-9._-]+(?=/|\b)"
)
_GENERIC_HOME_RE = re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+(?=/|\b)")
_LICENSE_VALID_RE = re.compile(
    r";\s*license\s+valid\s+until\s+[^)]+", flags=re.IGNORECASE
)
# Must cover every root the SANITIZER rewrites, or the audit silently passes a
# path the sanitizer was supposed to scrub. '/mnt/' was previously missing even
# though _GENERIC_MEDIA_RE rewrites it, and Windows 'C:\Users\<name>' was not
# covered at all.
_ABS_PRIVACY_RE = re.compile(
    r"(?:/(?:home|Users|media|mnt)/[A-Za-z0-9._-]+/)"
    r"|(?:[A-Za-z]:\\+Users\\+[A-Za-z0-9._-]+)",
    flags=re.IGNORECASE,
)
_SVG_DATA_URI_RE = re.compile(
    r"data:image/[A-Za-z0-9.+-]+;base64,[A-Za-z0-9+/=\s]+"
)
_PUBLIC_GITHUB_URL_RE = re.compile(
    re.escape(GITHUB_REPO_URL) + r"(?:\.git)?", flags=re.IGNORECASE
)


def _software_doi() -> str:
    cit = CITATIONS.get("rxnforge")
    if cit and cit.doi:
        return str(cit.doi)
    return "10.5281/zenodo.25449357"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class PathSanitizer:
    """Deterministic scrubber replacing local machine paths and license dates."""

    def __init__(self, benchmark_dir: Path, repo_root: Path) -> None:
        bench_str = str(benchmark_dir.resolve())
        bench_parent = str(benchmark_dir.resolve().parent)
        repo_str = str(repo_root.resolve())
        home_str = str(Path.home().resolve())
        # Ordered longest-first so nested prefixes resolve to the most specific token
        pairs: list[tuple[str, str]] = [
            (f"{bench_parent}/RxnFlow_Data/building_blocks", "<CATALOG_DIR>"),
            (f"{bench_parent}/RxnFlow_Data", "<DATA_DIR>"),
            (bench_str, "<BENCHMARK_DIR>"),
            (f"{repo_str}/rxnforge/data", "<RXNFORGE_DATA_DIR>"),
            (repo_str, "<RXNFORGE_DIR>"),
            (f"{home_str}/aizynth_data", "<AIZYNTH_DATA_DIR>"),
            (f"{home_str}/micromamba/envs/rxnforge", "<CONDA_ENV>"),
            (f"{home_str}/bin", "<LOCAL_BIN>"),
            (home_str, "<HOME_DIR>"),
        ]
        self._replacements = sorted(pairs, key=lambda kv: len(kv[0]), reverse=True)

    def sanitize_text(self, text: str) -> str:
        out = text
        for old, new in self._replacements:
            if old in out:
                out = out.replace(old, new)
        out = _GENERIC_DESKTOP_PROG_RE.sub("<EXTERNAL_TOOL_DIR>", out)
        out = _GENERIC_MEDIA_RE.sub("<EXTERNAL_STORAGE>", out)
        out = _GENERIC_HOME_RE.sub("<HOME_DIR>", out)
        out = _LICENSE_VALID_RE.sub("; license verified", out)
        return out

    def sanitize_docx_bytes(self, docx_path: Path) -> bytes:
        """Return sanitized .docx bytes with all XML/rels members scrubbed."""
        buf = io.BytesIO()
        with zipfile.ZipFile(docx_path, "r") as zin, zipfile.ZipFile(
            buf, "w", compression=zipfile.ZIP_DEFLATED
        ) as zout:
            for item in zin.infolist():
                raw = zin.read(item.filename)
                if item.filename.lower().endswith((".xml", ".rels")):
                    text = raw.decode("utf-8", errors="replace")
                    cleaned = self.sanitize_text(text)
                    zout.writestr(item, cleaned.encode("utf-8"))
                else:
                    zout.writestr(item, raw)
        return buf.getvalue()

    def sanitize_benchmark_summary(self, raw_summary: dict[str, Any]) -> dict[str, Any]:
        """Return a publication-safe copy of summary/benchmark_summary.json."""
        data = json.loads(json.dumps(raw_summary))
        clean_engines: list[dict[str, Any]] = []
        for eng in data.get("engines_detected") or []:
            eid = str(eng.get("engine_id") or "")
            ver = str(eng.get("version") or "").strip()
            if eid == "openeye_fred":
                detail = f"{ver} (Spruce + OMEGA; licensed)" if ver else "OpenEye FRED"
            elif eid == "plants_chemplp":
                detail = f"{ver} (obabel .mol2 prep)" if ver else "PLANTS"
            elif eid == "unidock_ad4":
                detail = f"{ver} + GPU Uni-Dock" if ver else "AutoGrid4 + GPU Uni-Dock"
            else:
                detail = ver or str(eng.get("display_name") or eid)
            clean_engines.append(
                {
                    "engine_id": eid,
                    "display_name": eng.get("display_name"),
                    "short_label": eng.get("short_label"),
                    "scoring_name": eng.get("scoring_name"),
                    "score_unit": eng.get("score_unit"),
                    "uses_gpu": bool(eng.get("uses_gpu", False)),
                    "installed": bool(eng.get("installed", False)),
                    "license_ok": bool(eng.get("license_ok", False)),
                    "ready": bool(eng.get("ready", False)),
                    "version": ver,
                    "detail": self.sanitize_text(detail),
                    "default_reward_min": eng.get("default_reward_min"),
                    "default_reward_max": eng.get("default_reward_max"),
                    "unphysical_score_limit": eng.get("unphysical_score_limit"),
                }
            )
        data["engines_detected"] = clean_engines

        # Normalize table & figure paths to clean relative paths
        for tbl_map in (data.get("tables") or {}).values():
            if isinstance(tbl_map, dict):
                for fmt, val in list(tbl_map.items()):
                    if isinstance(val, str):
                        tbl_map[fmt] = f"summary/{Path(val).name}"
        for fig_map in (data.get("figures") or {}).values():
            if isinstance(fig_map, dict):
                for fmt, val in list(fig_map.items()):
                    if isinstance(val, str):
                        fig_map[fmt] = f"summary/{Path(val).name}"

        # Final recursive string sweep
        serialized = self.sanitize_text(json.dumps(data, indent=2))
        return json.loads(serialized)


def _write_sanitized_into_zip(
    zf: zipfile.ZipFile,
    src_path: Path,
    arcname: str,
    sanitizer: PathSanitizer,
) -> None:
    """Add one file to an open ZipFile with automatic text/.docx sanitization."""
    suf = src_path.suffix.lower()
    if suf == ".docx":
        zf.writestr(arcname, sanitizer.sanitize_docx_bytes(src_path))
    elif suf in TEXT_SUFFIXES:
        txt = src_path.read_text(encoding="utf-8", errors="replace")
        zf.writestr(arcname, sanitizer.sanitize_text(txt).encode("utf-8"))
    else:
        zf.write(src_path, arcname=arcname)


def _write_gzipped_jsonl_into_zip(
    zf: zipfile.ZipFile,
    src_jsonl: Path,
    arcname_gz: str,
    sanitizer: PathSanitizer,
    *,
    max_gz_mb: float = 50.0,
) -> None:
    """Sanitize and gzip a Stage 3 samples_scored.jsonl file into a ZIP archive."""
    raw_txt = src_jsonl.read_text(encoding="utf-8", errors="replace")
    clean_txt = sanitizer.sanitize_text(raw_txt)
    gz_bytes = gzip.compress(clean_txt.encode("utf-8"), compresslevel=6)
    if len(gz_bytes) <= int(max_gz_mb * 1024 * 1024):
        zf.writestr(arcname_gz, gz_bytes)
        return
    # Fallback compact CSV summary if ever > 50 MB gzipped
    rows: list[dict[str, Any]] = []
    for ln in clean_txt.splitlines():
        if not ln.strip():
            continue
        try:
            rec = json.loads(ln)
            rows.append(
                {
                    "smiles": rec.get("smiles"),
                    "docking_score": rec.get("docking_score", rec.get("vina_kcal")),
                    "qed": rec.get("qed"),
                    "reward": rec.get("reward"),
                }
            )
        except json.JSONDecodeError:
            continue
    csv_buf = io.StringIO()
    pd.DataFrame(rows).to_csv(csv_buf, index=False)
    fallback_name = arcname_gz.replace(".jsonl.gz", "_summary.csv")
    zf.writestr(fallback_name, csv_buf.getvalue().encode("utf-8"))


def _add_campaign_to_zip(
    zf: zipfile.ZipFile,
    camp_dir: Path,
    prefix: str,
    sanitizer: PathSanitizer,
) -> None:
    """Populate a ZIP archive with clean, reproducible outputs for one campaign."""
    direct_rel_files = [
        "run_config.yaml",
        "stage1_target/stage1_validation.json",
        "stage1_target/receptor_clean.pdb",
        "stage1_target/ref_ligand_crystal.sdf",
        "stage2_env/chemical_space_specs.json",
        "stage3_train/training_metrics.csv",
        "stage4_filter/funnel_attrition.csv",
        "stage4_filter/funnel_attrition.md",
        "stage4_filter/funnel_attrition.tex",
        "stage4_filter/top_candidates.csv",
        "stage4_filter/stage4_novelty_summary.json",
        "stage5_redock/consensus_docking.csv",
        "stage5_redock/interaction_matrix.csv",
        "stage5_redock/pose_catalog.json",
        "stage5_redock/visualize_top_leads.pml",
        "stage5_redock/final_report.md",
        "stage5_redock/final_report.docx",
        "stage5_redock/references.bib",
        "stage5_redock/figures/figures_manifest.json",
    ]
    for rel in direct_rel_files:
        p = camp_dir / rel
        if p.is_file():
            _write_sanitized_into_zip(zf, p, f"{prefix}{rel}", sanitizer)

    # Gzipped Stage 3 scored samples (<= 50 MB)
    scored_jsonl = camp_dir / "stage3_train" / "samples_scored.jsonl"
    if scored_jsonl.is_file():
        _write_gzipped_jsonl_into_zip(
            zf,
            scored_jsonl,
            f"{prefix}stage3_train/samples_scored.jsonl.gz",
            sanitizer,
        )

    # Top MD/DFT-ready lead complexes & poses
    leads_dir = camp_dir / "stage5_redock" / "final_leads"
    if leads_dir.is_dir():
        for p in sorted(leads_dir.iterdir()):
            if p.is_file():
                _write_sanitized_into_zip(
                    zf, p, f"{prefix}stage5_redock/final_leads/{p.name}", sanitizer
                )

    # Publication figures (fig01..fig08 in PNG, SVG, PDF)
    fig_dir = camp_dir / "stage5_redock" / "figures"
    if fig_dir.is_dir():
        for p in sorted(fig_dir.iterdir()):
            if (
                p.is_file()
                and p.name.startswith("fig0")
                and p.suffix.lower() in {".png", ".svg", ".pdf"}
            ):
                _write_sanitized_into_zip(
                    zf, p, f"{prefix}stage5_redock/figures/{p.name}", sanitizer
                )


def _build_exp1_zip(
    benchmark_dir: Path,
    dest_zip: Path,
    sanitizer: PathSanitizer,
) -> None:
    exp1_dir = benchmark_dir / "exp1_redocking"
    with zipfile.ZipFile(dest_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for pdb_id in EXP1_TARGETS:
            s1 = exp1_dir / pdb_id / "stage1_target"
            if not s1.is_dir():
                continue
            for fname in (
                "stage1_validation.json",
                "receptor_clean.pdb",
                "ref_ligand_crystal.sdf",
                "ref_redocked_modes.sdf",
            ):
                fp = s1 / fname
                if fp.is_file():
                    _write_sanitized_into_zip(zf, fp, f"{pdb_id}/{fname}", sanitizer)

            for eid in EXP1_ENGINES:
                ed = s1 / "bench_engines" / eid
                res_p = ed / "result.json"
                if res_p.is_file():
                    _write_sanitized_into_zip(
                        zf, res_p, f"{pdb_id}/engines/{eid}/result.json", sanitizer
                    )
                # Include compact multi-pose SDFs if present
                dock_sdf_dir = ed / "dock" / "sdf_poses"
                if dock_sdf_dir.is_dir():
                    for sdf_p in sorted(dock_sdf_dir.glob("*.sdf")):
                        _write_sanitized_into_zip(
                            zf,
                            sdf_p,
                            f"{pdb_id}/engines/{eid}/{sdf_p.name}",
                            sanitizer,
                        )

        abl_dir = exp1_dir / "meeko_ablation"
        abl_json = abl_dir / "ablation_result.json"
        if abl_json.is_file():
            _write_sanitized_into_zip(
                zf, abl_json, "meeko_ablation/ablation_result.json", sanitizer
            )
        for sub in ("rigid_macrocycles_false", "rigid_macrocycles_true"):
            sub_dir = abl_dir / sub
            if sub_dir.is_dir():
                for fp in sorted(sub_dir.glob("*.pdbqt")):
                    _write_sanitized_into_zip(
                        zf, fp, f"meeko_ablation/{sub}/{fp.name}", sanitizer
                    )


def _build_summary_all_formats_zip(
    benchmark_dir: Path,
    dest_zip: Path,
    clean_summary_json: dict[str, Any],
    sanitizer: PathSanitizer,
) -> None:
    sum_dir = benchmark_dir / "summary"
    with zipfile.ZipFile(dest_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(sum_dir.iterdir()):
            if not p.is_file():
                continue
            if p.name == "benchmark_summary.json":
                zf.writestr(
                    f"summary/{p.name}",
                    (json.dumps(clean_summary_json, indent=2) + "\n").encode("utf-8"),
                )
            else:
                _write_sanitized_into_zip(zf, p, f"summary/{p.name}", sanitizer)


def _compute_telemetry_totals(benchmark_dir: Path) -> dict[str, float]:
    t4 = pd.read_csv(benchmark_dir / "summary" / "table4_runtime_vram_profile.csv")
    tot_sec = float(pd.to_numeric(t4["elapsed_sec"], errors="coerce").fillna(0).sum())
    max_vram_mb = float(
        pd.to_numeric(t4["peak_vram_mb"], errors="coerce").dropna().max()
    )
    max_ram_mb = float(pd.to_numeric(t4["peak_ram_mb"], errors="coerce").dropna().max())
    return {
        "total_sec": round(tot_sec, 1),
        "total_hr": round(tot_sec / 3600.0, 2),
        "peak_vram_mb": round(max_vram_mb, 1),
        "peak_vram_gb": round(max_vram_mb / 1024.0, 2),
        "peak_ram_mb": round(max_ram_mb, 1),
        "peak_ram_gb": round(max_ram_mb / 1024.0, 2),
    }


def _render_dataset_readme(
    summary: dict[str, Any],
    telemetry: dict[str, float],
    file_entries: list[tuple[str, str, int]],
) -> str:
    sw_doi = _software_doi()
    hw = summary.get("hardware") or {}
    cat = summary.get("catalog") or {}
    manifest_rows = "\n".join(
        f"| `{fname}` | {desc} | {size_b / (1024 * 1024):.2f} MB |"
        for fname, desc, size_b in file_entries
    )
    readme_lines = [
        f"# RxnForge v{RXNFORGE_VERSION} ChemRxiv Preprint Benchmark Dataset",
        "",
        "Companion benchmark dataset for the **RxnForge** ChemRxiv preprint, "
        "containing all quantitative tables, publication figures, sanitized "
        "configurations, Stage 3 GFlowNet training trajectories and scored samples, "
        "Stage 4 cheminformatics/ChEMBL novelty/AiZynthFinder audits, Stage 5 "
        "multi-engine consensus docking results, PoseBusters QC, PLIP interaction "
        "maps, and MD/DFT-ready top lead complexes.",
        "",
        "## Provenance & Identifiers",
        "",
        "- **Author:** Moaz Hosny Taha — Faculty of Pharmacy, Sinai University, "
        f"El Qantara El Sharqiya, Ismailia, Egypt "
        f"([ORCID: 0009-0001-1389-9305]({AUTHOR_ORCID}))",
        f"- **Software Version:** RxnForge "
        f"`v{summary.get('rxnforge_version', RXNFORGE_VERSION)}` "
        f"(git `{summary.get('git_sha', '')}`)",
        f"- **Software Version DOI:** [`{sw_doi}`](https://doi.org/{sw_doi})",
        f"- **Software Concept DOI (All Versions):** "
        f"[`{CONCEPT_SOFTWARE_DOI}`](https://doi.org/{CONCEPT_SOFTWARE_DOI})",
        f"- **Source Code Repository:** {GITHUB_REPO_URL}",
        "- **Dataset License:** Creative Commons Attribution 4.0 International "
        "(`CC-BY-4.0`)",
        f"- **Random Seed:** `{summary.get('seed', 42)}`",
        f"- **Benchmark Completion:** `{summary.get('completed_tasks', 38)} / "
        f"{summary.get('total_tasks', 38)}` tasks completed",
        f"- **Hardware:** {hw.get('cpu_cores', 12)} CPU cores, "
        f"{hw.get('ram_total_gb', 11.5):.1f} GiB RAM, "
        f"{hw.get('gpu_name', 'NVIDIA GeForce RTX 3050 6GB Laptop GPU')} "
        f"({hw.get('gpu_vram_total_mb', 6144)} MiB VRAM)",
        f"- **Measured Compute Envelope:** {telemetry['total_hr']:.2f} h total "
        f"wall-clock across all 38 tasks; peak GPU VRAM = "
        f"{telemetry['peak_vram_mb']:.0f} MiB ({telemetry['peak_vram_gb']:.2f} GiB "
        f"≤ 3.98 GB); peak CPU RAM = {telemetry['peak_ram_mb']:.0f} MiB "
        f"({telemetry['peak_ram_gb']:.2f} GiB)",
        f"- **Building-Block Catalog:** "
        f"`{cat.get('filename', 'emolecules_2026-12-01_bb_80k.smi')}` "
        f"({cat.get('block_count', 80000):,} curated eMolecules blocks, "
        f"SHA-256 `{cat.get('sha256', '')}`)",
        "",
        "## Benchmark Scope (Strictly Public PDB Benchmarks)",
        "",
        "1. **Experiment 1 — Five-Engine Co-Crystal Redocking & Meeko Macrocycle "
        "Ablation (`exp1_redocking_5engines.zip`):**",
        "   - Five distinct public non-covalent targets (`1KE6` CDK2/LS2, `3MXF` "
        "BRD4 BD1/JQ1, `6W63` SARS-CoV-2 Mpro/X77, `3ERT` ER-alpha LBD/OHT, `1M17` "
        "EGFR/AQ4) evaluated across all 5 docking engines (`unidock_vina`, "
        "`unidock_vinardo`, `unidock_ad4`, `plants_chemplp`, `openeye_fred`; 9 modes, "
        "balance mode; 25/25 evaluations completed, 16/25 < 2.0 Å symmetry-corrected "
        "RMSD).",
        "   - Controlled Meeko `rigid_macrocycles=False` vs. `True` ablation "
        "demonstrating elimination of `CG0`/`G0` glue pseudoatoms on 7-membered ring "
        "scaffolds (`+1.817` → `-7.184 kcal/mol`).",
        "2. **Experiment 2 — End-to-End De Novo Design Case Studies "
        "(`exp2_cdk2_1ke6_full.zip`, `exp2_brd4_3mxf_full.zip`):**",
        "   - 750-step GFlowNet optimization (5,000 EMA samples each) on CDK2 "
        "(`1KE6`, 1,815 ChEMBL `CHEMBL301` actives) and BRD4 BD1 (`3MXF`, 3,000 "
        "ChEMBL `CHEMBL1163125` actives) with full Stage 1–5 consensus docking "
        "(5 engines + GNINA 1.3 CNN rescoring), PoseBusters QC, PLIP interaction "
        "mapping, AiZynthFinder 4.0 retrosynthesis audit, Figures 1–8, and "
        "Word/Markdown reports.",
        "3. **Experiment 3 — Matched-Budget Pluggable-Oracle Ablation "
        "(`exp3_oracle_ablation_1ke6.zip`):**",
        "   - 350-step matched-budget GFlowNet runs (2,000 EMA samples each) on "
        "CDK2 (`1KE6`) swapping only the in-loop GPU docking oracle (`unidock_vina`, "
        "`unidock_vinardo`, `unidock_ad4`) followed by complete 5-engine + GNINA "
        "cross-docking and Bemis–Murcko scaffold partition analysis.",
        "",
        "## Archive Manifest",
        "",
        "| File | Description | Size |",
        "|---|---|---|",
        manifest_rows,
        "",
        "> **Note on Excluded Artifacts:** Large PyTorch checkpoint files (`*.ckpt`, "
        "~82 MB each), serialized Stage 2 synthon library pickles, machine-specific "
        "execution logs, and commercial license/environment files are omitted to keep "
        "the archive compact, portable, and strictly free of local paths or "
        "credentials. All file paths in JSON/YAML/CSV/Markdown/DOCX metadata have "
        "been normalized to portable placeholders (`<BENCHMARK_DIR>`, "
        "`<CATALOG_DIR>`, `<RXNFORGE_DIR>`).",
        "",
        "## Reproduction Command",
        "",
        "```bash",
        f"git clone {GITHUB_REPO_URL}.git",
        "cd RxnForge",
        f"git checkout v{RXNFORGE_VERSION}",
        "bash install.sh --with-gnina --with-aizynth",
        "",
        "# Curate an 80,000-block eMolecules building-block catalog",
        "rxnforge-catalog fetch --source emolecules \\",
        "  --max-blocks 80000 -o data/emolecules_bb_80k.smi",
        "",
        "# Execute the full resumable benchmark suite (Ctrl+C pause & resume)",
        "python benchmarks/run_preprint_benchmark.py \\",
        "  --out-dir ./benchmark_out \\",
        "  --catalog data/emolecules_bb_80k.smi \\",
        "  --steps 750 --oracle-steps 350 \\",
        "  --samples 5000 --oracle-samples 2000 \\",
        "  --gpu-mb 2000 --workers 4",
        "```",
        "",
        "## Verification",
        "",
        "Verify integrity of all downloaded files with:",
        "",
        "```bash",
        "sha256sum -c SHA256SUMS.txt",
        "```",
        "",
    ]
    return "\n".join(readme_lines)


def _build_zenodo_metadata(telemetry: dict[str, float]) -> dict[str, Any]:
    sw_doi = _software_doi()
    description_html = (
        f"<p>Complete, sanitized companion benchmark dataset for the <strong>RxnForge "
        f"v{RXNFORGE_VERSION}</strong> ChemRxiv preprint, documenting synthesis-aware "
        "<em>de novo</em> drug design powered by RxnFlow v2 GFlowNets and a 5-engine "
        "pluggable molecular docking architecture (Uni-Dock Vina, Uni-Dock Vinardo, "
        "Uni-Dock AutoDock4, PLANTS CHEMPLP, and OpenEye FRED Chemgauss4) with "
        "GNINA 1.3 3D CNN rescoring, PoseBusters geometry auditing, PLIP interaction "
        "profiling, and AiZynthFinder 4.0 retrosynthetic validation.</p>"
        "<h3>Included Experiments (38/38 Tasks Completed)</h3>"
        "<ul>"
        "<li><strong>Experiment 1 — Five-Engine Redocking &amp; Meeko Ablation "
        "(<code>exp1_redocking_5engines.zip</code>):</strong> Co-crystal redocking "
        "across five public non-covalent PDB targets (1KE6 CDK2, 3MXF BRD4 BD1, "
        "6W63 SARS-CoV-2 Mpro, 3ERT ER-alpha LBD, and 1M17 EGFR) × 5 docking engines "
        "(25 evaluations; 16/25 passing &lt; 2.0 Å symmetry-corrected heavy-atom RMSD), "
        "plus a controlled Meeko <code>rigid_macrocycles=False</code> vs. "
        "<code>True</code> 7-membered-ring glue-atom ablation (+1.817 vs. -7.184 "
        "kcal/mol).</li>"
        "<li><strong>Experiment 2 — Full De Novo Case Studies "
        "(<code>exp2_cdk2_1ke6_full.zip</code>, <code>exp2_brd4_3mxf_full.zip</code>):"
        "</strong> 750-step GFlowNet campaigns (5,000 EMA samples each; 80,000 curated "
        "eMolecules building blocks) targeting CDK2 (1KE6; 1,815 ChEMBL CHEMBL301 "
        "actives; 96.7% PoseBusters pass; 46.7% AiZynthFinder solved) and BRD4 BD1 "
        "(3MXF; 3,000 ChEMBL CHEMBL1163125 actives; 90.0% PoseBusters pass; 20.0% "
        "AiZynthFinder solved).</li>"
        "<li><strong>Experiment 3 — Matched-Budget Pluggable-Oracle Ablation "
        "(<code>exp3_oracle_ablation_1ke6.zip</code>):</strong> 350-step matched-budget "
        "GFlowNet campaigns (2,000 EMA samples each) on CDK2 (1KE6) comparing in-loop "
        "Uni-Dock Vina, Vinardo, and AutoDock4 oracles with complete 5-engine + GNINA "
        "cross-docking and Bemis–Murcko scaffold partition analysis.</li>"
        "</ul>"
        "<h3>Hardware Telemetry &amp; Archive Contents</h3>"
        f"<p>Executed on a single consumer workstation (12 CPU cores, 11.5 GiB RAM, "
        f"NVIDIA GeForce RTX 3050 6 GB Laptop GPU) in "
        f"<strong>{telemetry['total_hr']:.2f} hours</strong> total wall-clock time "
        f"while staying within <strong>≤ {telemetry['peak_vram_gb']:.2f} GiB "
        f"VRAM</strong> ({telemetry['peak_vram_mb']:.0f} MiB, ≤ 3.98 GB). Top-level "
        "previewable CSV tables, PNG figures, Markdown/JSON summaries, SHA-256 "
        "checksums, and organized ZIP archives containing sanitized configs, Stage 3 "
        "training/sample logs, Stage 4 triage/novelty/retrosynthesis tables, Stage 5 "
        "multi-engine consensus tables, pose catalogs, MD/DFT-ready top lead "
        "complexes, publication Figures 1–8 (PNG/SVG/PDF), Word/Markdown reports, "
        "and BibTeX references are provided.</p>"
    )
    return {
        "metadata": {
            "title": (
                f"RxnForge v{RXNFORGE_VERSION} Preprint Benchmark Dataset: "
                "Multi-Engine Redocking, De Novo Case Studies (CDK2, BRD4), "
                "and Pluggable-Oracle Ablation"
            ),
            "upload_type": "dataset",
            "publication_date": "2026-12-20",
            "version": RXNFORGE_VERSION,
            "access_right": "open",
            "license": "cc-by-4.0",
            "creators": [
                {
                    "name": "Taha, Moaz Hosny",
                    "affiliation": (
                        "Faculty of Pharmacy, Sinai University, "
                        "El Qantara El Sharqiya, Ismailia, Egypt"
                    ),
                    "orcid": "0009-0001-1389-9305",
                }
            ],
            "keywords": [
                "de novo drug design",
                "GFlowNet",
                "RxnFlow",
                "molecular docking",
                "Uni-Dock",
                "PLANTS",
                "OpenEye FRED",
                "GNINA",
                "PoseBusters",
                "cheminformatics",
                "CDK2",
                "BRD4",
                "benchmark dataset",
            ],
            "related_identifiers": [
                {
                    "identifier": sw_doi,
                    "relation": "isSupplementTo",
                    "resource_type": "software",
                },
                {
                    "identifier": CONCEPT_SOFTWARE_DOI,
                    "relation": "isDerivedFrom",
                    "resource_type": "software",
                },
                {
                    "identifier": GITHUB_REPO_URL,
                    "relation": "isSupplementTo",
                    "resource_type": "software",
                },
            ],
            "prereserve_doi": True,
            "description": description_html,
        }
    }


def _scan_text_for_violations(
    text: str,
    location: str,
    forbidden_lower: list[str],
    *,
    is_svg: bool = False,
) -> list[str]:
    hits: list[str] = []
    scan_txt = _SVG_DATA_URI_RE.sub("", text) if is_svg else text
    # Mask the intentional public repository URL before checking local username
    scan_no_repo = _PUBLIC_GITHUB_URL_RE.sub("", scan_txt)
    low = scan_no_repo.lower()
    local_user = Path.home().name
    if local_user and local_user in scan_no_repo:
        hits.append(f"{location}: local username '{local_user}'")
    for term in forbidden_lower:
        if term in low:
            hits.append(f"{location}: forbidden token '{term}'")
    m = _ABS_PRIVACY_RE.search(scan_no_repo)
    if m is not None:
        hits.append(f"{location}: absolute local path '{m.group(0)}'")
    return hits


#: Binary figure formats whose embedded metadata can carry local paths. PNG text
#: chunks (tEXt/iTXt/zTXt) and PDF DocInfo are written by matplotlib and PyMOL and
#: are NOT touched by the text sanitizer, so they must be audited explicitly.
_BINARY_META_SUFFIXES = {".png", ".pdf"}


def _png_metadata_text(data: bytes) -> str:
    """Return all PNG text-chunk content (tEXt/iTXt/zTXt), decompressed."""
    try:
        from PIL import Image  # noqa: PLC0415  (optional, audit-only dependency)
    except ImportError:
        print(
            "  WARNING: Pillow is unavailable; PNG text chunks could not be "
            "audited for embedded local paths."
        )
        return ""
    parts: list[str] = []
    try:
        with Image.open(io.BytesIO(data)) as im:
            # Pillow surfaces tEXt/iTXt and zlib-decompressed zTXt chunks here.
            for key, val in (getattr(im, "text", None) or {}).items():
                parts.append(f"{key}: {val}")
            for key, val in (im.info or {}).items():
                if isinstance(val, str):
                    parts.append(f"{key}: {val}")
                elif isinstance(val, bytes):
                    parts.append(f"{key}: {val.decode('utf-8', errors='replace')}")
    except Exception as exc:  # unreadable/corrupt PNG - report, do not crash
        print(f"  WARNING: could not parse PNG metadata: {exc}")
    return "\n".join(parts)


def _pdf_metadata_text(data: bytes, *, max_streams: int = 400) -> str:
    """Return PDF text content: raw objects plus inflated FlateDecode streams.

    PDF DocInfo (``/Creator``, ``/Producer``, ``/Title``) is usually stored
    uncompressed, but object streams may be deflated, so compressed segments are
    inflated and scanned too.
    """
    parts: list[str] = [data.decode("latin-1", errors="replace")]
    pos = 0
    inflated = 0
    while inflated < max_streams:
        start = data.find(b"stream", pos)
        if start == -1:
            break
        body_start = start + len(b"stream")
        if data[body_start : body_start + 2] == b"\r\n":
            body_start += 2
        elif data[body_start : body_start + 1] in (b"\n", b"\r"):
            body_start += 1
        end = data.find(b"endstream", body_start)
        if end == -1:
            break
        try:
            parts.append(
                zlib.decompress(data[body_start:end]).decode(
                    "latin-1", errors="replace"
                )
            )
        except zlib.error:
            pass  # not Flate-compressed, or not a self-contained stream
        inflated += 1
        pos = end + len(b"endstream")
    return "\n".join(parts)


def _binary_metadata_text(data: bytes, suffix: str) -> str:
    if suffix == ".png":
        return _png_metadata_text(data)
    if suffix == ".pdf":
        return _pdf_metadata_text(data)
    return ""


def audit_bundle(
    upload_files: list[Path],
    extra_forbidden: list[str] | None = None,
) -> tuple[int, list[str]]:
    """Recursively audit all top-level files, ZIPs, gzipped JSONLs, and DOCX XMLs.

    Binary figure members (``.png``, ``.pdf``) are audited for embedded metadata
    as well: the text sanitizer copies them through byte-for-byte, so a local path
    recorded in a PNG text chunk or PDF DocInfo entry would otherwise ship
    unnoticed.
    """
    forbidden = [
        Path.home().name.lower(),
        "oe_license",
        "desktop/programs",
        "valid until",
    ]
    for tok in extra_forbidden or []:
        t = tok.strip().lower()
        if t and t not in forbidden:
            forbidden.append(t)

    scanned_members = 0
    violations: list[str] = []

    for fp in upload_files:
        suf = fp.suffix.lower()
        if suf == ".zip":
            with zipfile.ZipFile(fp, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    mname = info.filename
                    msuf = Path(mname).suffix.lower()
                    loc = f"{fp.name}!{mname}"
                    if msuf == ".docx":
                        raw_docx = zf.read(mname)
                        with zipfile.ZipFile(io.BytesIO(raw_docx), "r") as dzf:
                            for dinfo in dzf.infolist():
                                if dinfo.filename.lower().endswith((".xml", ".rels")):
                                    scanned_members += 1
                                    dtxt = dzf.read(dinfo.filename).decode(
                                        "utf-8", errors="replace"
                                    )
                                    violations.extend(
                                        _scan_text_for_violations(
                                            dtxt, f"{loc}!{dinfo.filename}", forbidden
                                        )
                                    )
                    elif mname.lower().endswith(".jsonl.gz"):
                        scanned_members += 1
                        txt = gzip.decompress(zf.read(mname)).decode(
                            "utf-8", errors="replace"
                        )
                        violations.extend(
                            _scan_text_for_violations(txt, loc, forbidden)
                        )
                    elif msuf in TEXT_SUFFIXES:
                        scanned_members += 1
                        txt = zf.read(mname).decode("utf-8", errors="replace")
                        violations.extend(
                            _scan_text_for_violations(
                                txt, loc, forbidden, is_svg=(msuf == ".svg")
                            )
                        )
                    elif msuf in _BINARY_META_SUFFIXES:
                        scanned_members += 1
                        meta_txt = _binary_metadata_text(zf.read(mname), msuf)
                        if meta_txt:
                            violations.extend(
                                _scan_text_for_violations(
                                    meta_txt, f"{loc} (embedded metadata)", forbidden
                                )
                            )
        elif suf in TEXT_SUFFIXES:
            scanned_members += 1
            txt = fp.read_text(encoding="utf-8", errors="replace")
            violations.extend(
                _scan_text_for_violations(
                    txt, fp.name, forbidden, is_svg=(suf == ".svg")
                )
            )
        elif suf in _BINARY_META_SUFFIXES:
            scanned_members += 1
            meta_txt = _binary_metadata_text(fp.read_bytes(), suf)
            if meta_txt:
                violations.extend(
                    _scan_text_for_violations(
                        meta_txt, f"{fp.name} (embedded metadata)", forbidden
                    )
                )

    return scanned_members, violations


def _write_upload_guide(
    guide_path: Path,
    bundle_dir: Path,
    meta_payload: dict[str, Any],
    upload_files: list[Path],
) -> None:
    meta = meta_payload["metadata"]
    lines = [
        "====================================================================",
        f"RxnForge v{RXNFORGE_VERSION} Benchmark Dataset — Zenodo Upload Guide",
        "====================================================================",
        "",
        "OPTION A: 2-Minute Manual Upload via Zenodo Web UI",
        "--------------------------------------------------------------------",
        "1. Open https://zenodo.org/uploads/new (signed into your Zenodo account).",
        f"2. Drag-and-drop ONLY the {len(upload_files)} top-level files from:",
        f"     {bundle_dir}",
        "   (Do NOT upload the 'metadata_do_not_upload/' folder!):",
    ]
    for fp in upload_files:
        lines.append(f"     - {fp.name} ({fp.stat().st_size / (1024 * 1024):.2f} MB)")
    lines.extend(
        [
            "",
            "3. Paste these exact form fields:",
            f"   - Resource type:     Dataset ({meta['upload_type']})",
            f"   - Title:             {meta['title']}",
            f"   - Publication date:  {meta['publication_date']}",
            f"   - Version:           {meta['version']}",
            "   - Creator:           Taha, Moaz Hosny | ORCID 0009-0001-1389-9305",
            f"                        {meta['creators'][0]['affiliation']}",
            f"   - Access / License:  Open Access · {meta['license'].upper()}",
            f"   - Keywords:          {', '.join(meta['keywords'])}",
            "   - Related works:",
        ]
    )
    for rel in meta["related_identifiers"]:
        lines.append(
            f"       * {rel['identifier']} ({rel['relation']}, {rel['resource_type']})"
        )
    lines.extend(
        [
            "   - Description:       Copy HTML from "
            "metadata_do_not_upload/zenodo_metadata.json",
            "4. Click 'Get a DOI now!' (pre-reserve) -> Save draft -> Review -> Publish.",
            "",
            "OPTION B: 1-Line API Draft Upload (Stops Before Publishing)",
            "--------------------------------------------------------------------",
            "1. Create a Zenodo personal access token "
            "(scopes: deposit:write + deposit:actions)",
            "   and save it securely (chmod 600 ~/.config/rxnforge/zenodo_token).",
            "2. Run:",
            "   python benchmarks/package_zenodo_dataset.py \\",
            "     --benchmark-dir <BENCHMARK_DIR> \\",
            "     --bundle-dir <BUNDLE_DIR> \\",
            "     --upload-draft",
            "",
        ]
    )
    guide_path.write_text("\n".join(lines), encoding="utf-8")


def _resolve_zenodo_token(token_file: Path | None) -> str | None:
    env_tok = os.environ.get("ZENODO_TOKEN", "").strip()
    if env_tok:
        return env_tok
    cand = token_file or (Path.home() / ".config" / "rxnforge" / "zenodo_token")
    if cand.is_file():
        tok = cand.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    return None


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_md5(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    return s[4:] if s.startswith("md5:") else s


def upload_zenodo_draft(
    upload_files: list[Path],
    meta_payload: dict[str, Any],
    token: str,
    *,
    deposition_id: int | str | None = None,
    max_retries: int = 4,
) -> dict[str, Any]:
    """Create or resume a Zenodo DRAFT deposition via streaming Bucket PUT.

    Stops strictly before publishing so the user can visually inspect the draft
    and pre-reserved DOI on Zenodo.
    """
    base_headers = {
        "Authorization": f"Bearer {token}",
        "User-Agent": f"RxnForge-Dataset/{RXNFORGE_VERSION}",
    }
    retry_excs = (
        requests.exceptions.ConnectionError,
        requests.exceptions.Timeout,
        requests.exceptions.ChunkedEncodingError,
        ProtocolError,
        RemoteDisconnected,
    )

    # 1. Create a new empty draft OR load an existing draft for resume
    existing_files: dict[str, dict[str, Any]] = {}
    if deposition_id is not None:
        dep_url = f"{ZENODO_DEPOSITIONS_API}/{deposition_id}"
        print(
            f"[Zenodo] Resuming existing draft deposition {deposition_id}...",
            file=sys.stderr,
            flush=True,
        )
        r_dep = requests.get(dep_url, headers=base_headers, timeout=(30, 60))
        if r_dep.status_code != 200:
            raise RuntimeError(
                f"Failed to fetch Zenodo draft {deposition_id} "
                f"(HTTP {r_dep.status_code}): {r_dep.text[:800]}"
            )
        dep = r_dep.json()
        if dep.get("submitted"):
            raise RuntimeError(
                f"Zenodo deposition {deposition_id} is already published "
                "(cannot upload files)."
            )
        for item in dep.get("files") or []:
            fname = str(item.get("filename") or item.get("key") or "")
            if fname:
                existing_files[fname] = {
                    "filesize": item.get("filesize", item.get("size")),
                    "checksum": _normalize_md5(item.get("checksum")),
                }
    else:
        r_create: requests.Response | None = None
        for attempt in range(max_retries):
            try:
                r_create = requests.post(
                    ZENODO_DEPOSITIONS_API,
                    json={},
                    headers=base_headers,
                    timeout=(30, 60),
                )
                if r_create.status_code >= 500 or r_create.status_code == 429:
                    raise requests.exceptions.ConnectionError(
                        f"HTTP {r_create.status_code}: {r_create.text[:300]}"
                    )
                break
            except retry_excs as exc:
                if attempt + 1 >= max_retries:
                    raise RuntimeError(
                        f"Zenodo draft creation failed after {max_retries} attempts: "
                        f"{exc}"
                    ) from exc
                wait_s = 2.0 * (2**attempt)
                print(
                    f"[Zenodo] Draft create attempt {attempt + 1}/{max_retries} "
                    f"failed ({exc}); retrying in {wait_s:.0f}s...",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(wait_s)
        assert r_create is not None
        if r_create.status_code not in (200, 201):
            raise RuntimeError(
                f"Zenodo draft creation failed (HTTP {r_create.status_code}): "
                f"{r_create.text[:800]}"
            )
        dep = r_create.json()
        print(
            f"[Zenodo] Created draft deposition {dep['id']} "
            f"(resume with --deposition-id {dep['id']} if interrupted)",
            file=sys.stderr,
            flush=True,
        )

    dep_id = dep["id"]
    bucket_url = str((dep.get("links") or {}).get("bucket") or "").strip()
    files_url = f"{ZENODO_DEPOSITIONS_API}/{dep_id}/files"
    mode_lbl = "Bucket PUT" if bucket_url else "Legacy POST"

    # 2. Stream-upload each file via Bucket PUT (with retry + resume skip)
    uploaded: list[dict[str, Any]] = []
    n_files = len(upload_files)
    for idx, fp in enumerate(upload_files, start=1):
        fsize = fp.stat().st_size
        size_mb = fsize / (1024 * 1024)
        local_md5 = _md5_file(fp)

        prev = existing_files.get(fp.name)
        if prev is not None and (
            (prev.get("checksum") and prev["checksum"] == local_md5)
            or (not prev.get("checksum") and prev.get("filesize") == fsize)
        ):
            print(
                f"[Zenodo] [{idx}/{n_files}] Skipping {fp.name} "
                f"({size_mb:.2f} MB) — already uploaded (MD5 match)",
                file=sys.stderr,
                flush=True,
            )
            uploaded.append(
                {
                    "filename": fp.name,
                    "filesize": fsize,
                    "checksum": prev.get("checksum") or local_md5,
                    "skipped_existing": True,
                }
            )
            continue

        print(
            f"[Zenodo] [{idx}/{n_files}] Uploading {fp.name} "
            f"({size_mb:.2f} MB) via {mode_lbl}...",
            file=sys.stderr,
            flush=True,
        )
        r_up: requests.Response | None = None
        for attempt in range(max_retries):
            req_headers = dict(base_headers)
            if attempt >= 1:
                req_headers["Connection"] = "close"
            try:
                with fp.open("rb") as fh:
                    if bucket_url:
                        put_url = f"{bucket_url.rstrip('/')}/{quote(fp.name)}"
                        r_up = requests.put(
                            put_url,
                            data=fh,
                            headers=req_headers,
                            timeout=(30, 300),
                        )
                    else:
                        r_up = requests.post(
                            files_url,
                            headers=req_headers,
                            data={"name": fp.name},
                            files={"file": (fp.name, fh)},
                            timeout=(30, 300),
                        )
                if r_up.status_code >= 500 or r_up.status_code == 429:
                    raise requests.exceptions.ConnectionError(
                        f"HTTP {r_up.status_code}: {r_up.text[:300]}"
                    )
                break
            except retry_excs as exc:
                if attempt + 1 >= max_retries:
                    raise RuntimeError(
                        f"Zenodo file upload failed for {fp.name} after "
                        f"{max_retries} attempts (resume with "
                        f"--deposition-id {dep_id}): {exc}"
                    ) from exc
                wait_s = 2.0 * (2**attempt)
                print(
                    f"[Zenodo]   Retry {attempt + 1}/{max_retries - 1} for "
                    f"{fp.name} after {type(exc).__name__}; waiting {wait_s:.0f}s...",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(wait_s)

        assert r_up is not None
        if r_up.status_code not in (200, 201):
            raise RuntimeError(
                f"Zenodo file upload failed for {fp.name} "
                f"(HTTP {r_up.status_code}; resume with "
                f"--deposition-id {dep_id}): {r_up.text[:800]}"
            )
        up_json = r_up.json()
        uploaded.append(
            {
                "filename": fp.name,
                "filesize": up_json.get("size", up_json.get("filesize", fsize)),
                "checksum": _normalize_md5(up_json.get("checksum")) or local_md5,
            }
        )

    # 3. PUT metadata with prereserve_doi=True (and STOP before publishing)
    r_meta: requests.Response | None = None
    for attempt in range(max_retries):
        try:
            r_meta = requests.put(
                f"{ZENODO_DEPOSITIONS_API}/{dep_id}",
                json=meta_payload,
                headers=base_headers,
                timeout=(30, 60),
            )
            if r_meta.status_code >= 500 or r_meta.status_code == 429:
                raise requests.exceptions.ConnectionError(
                    f"HTTP {r_meta.status_code}: {r_meta.text[:300]}"
                )
            break
        except retry_excs as exc:
            if attempt + 1 >= max_retries:
                raise RuntimeError(
                    f"Zenodo metadata PUT failed after {max_retries} attempts "
                    f"(resume with --deposition-id {dep_id}): {exc}"
                ) from exc
            wait_s = 2.0 * (2**attempt)
            time.sleep(wait_s)
    assert r_meta is not None
    if r_meta.status_code not in (200, 201):
        raise RuntimeError(
            f"Zenodo metadata PUT failed (HTTP {r_meta.status_code}): "
            f"{r_meta.text[:1000]}"
        )
    final_dep = r_meta.json()
    preres = (final_dep.get("metadata") or {}).get("prereserve_doi") or {}
    links = final_dep.get("links") or {}
    draft_url = (
        links.get("html")
        or links.get("self_html")
        or f"https://zenodo.org/uploads/{dep_id}"
    )
    print(
        f"[Zenodo] Draft ready (UNPUBLISHED): {draft_url} | "
        f"Pre-reserved DOI: {preres.get('doi')}",
        file=sys.stderr,
        flush=True,
    )
    return {
        "deposition_id": dep_id,
        "state": final_dep.get("state", "unsubmitted"),
        "submitted": bool(final_dep.get("submitted", False)),
        "draft_url": draft_url,
        "prereserved_doi": preres.get("doi"),
        "prereserved_recid": preres.get("recid"),
        "uploaded_files": uploaded,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def package_dataset(
    benchmark_dir: Path,
    bundle_dir: Path,
    *,
    extra_forbidden: list[str] | None = None,
    upload_draft: bool = False,
    token_file: Path | None = None,
    deposition_id: int | str | None = None,
) -> dict[str, Any]:
    """Build sanitized bundle, run strict audit, and optionally upload Zenodo draft."""
    bdir = benchmark_dir.resolve()
    out_dir = bundle_dir.resolve()
    meta_dir = out_dir / "metadata_do_not_upload"
    meta_json_path = meta_dir / "zenodo_metadata.json"

    expected_upload_names = [
        "README_DATASET.md",
        "benchmark_report.md",
        "benchmark_summary.json",
        "table1_redocking_5engines.csv",
        "table2_denovo_case_studies.csv",
        "table3_oracle_comparison.csv",
        "table4_runtime_vram_profile.csv",
        "table5_meeko_macrocycle_ablation.csv",
        "bench_fig1_5engine_redocking.png",
        "bench_fig2_oracle_cross_docking.png",
        "summary_all_formats.zip",
        "exp1_redocking_5engines.zip",
        "exp2_cdk2_1ke6_full.zip",
        "exp2_brd4_3mxf_full.zip",
        "exp3_oracle_ablation_1ke6.zip",
        "SHA256SUMS.txt",
    ]
    can_reuse_existing = (
        deposition_id is not None
        and meta_json_path.is_file()
        and all((out_dir / n).is_file() for n in expected_upload_names)
    )

    if can_reuse_existing:
        print(
            "[Bundle] Reusing existing bundle files so MD5 checksums match "
            f"Zenodo draft {deposition_id}...",
            file=sys.stderr,
            flush=True,
        )
        upload_files = [out_dir / n for n in expected_upload_names]
        meta_payload = json.loads(meta_json_path.read_text(encoding="utf-8"))
        telemetry = _compute_telemetry_totals(bdir)
    else:
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta_dir.mkdir(parents=True, exist_ok=True)

        sanitizer = PathSanitizer(bdir, REPO_ROOT)
        sum_dir = bdir / "summary"

        # 1. Sanitized benchmark_summary.json & benchmark_report.md
        raw_summary = json.loads(
            (sum_dir / "benchmark_summary.json").read_text(encoding="utf-8")
        )
        clean_summary = sanitizer.sanitize_benchmark_summary(raw_summary)
        (out_dir / "benchmark_summary.json").write_text(
            json.dumps(clean_summary, indent=2) + "\n", encoding="utf-8"
        )
        rep_txt = (sum_dir / "benchmark_report.md").read_text(encoding="utf-8")
        (out_dir / "benchmark_report.md").write_text(
            sanitizer.sanitize_text(rep_txt), encoding="utf-8"
        )

        # 2. Top-level previewable CSV tables & PNG figures
        top_copy_specs = [
            (
                "table1_redocking_5engines.csv",
                "Exp 1 five-engine redocking table (CSV)",
            ),
            (
                "table2_denovo_case_studies.csv",
                "Exp 2 CDK2 & BRD4 case studies table (CSV)",
            ),
            (
                "table3_oracle_comparison.csv",
                "Exp 3 pluggable-oracle ablation table (CSV)",
            ),
            (
                "table4_runtime_vram_profile.csv",
                "Exp 4 runtime, VRAM & RAM telemetry (CSV)",
            ),
            (
                "table5_meeko_macrocycle_ablation.csv",
                "Exp 1B Meeko 7-membered ring ablation (CSV)",
            ),
            (
                "bench_fig1_5engine_redocking.png",
                "Benchmark Figure 1: 5-engine redocking accuracy & runtime (PNG)",
            ),
            (
                "bench_fig2_oracle_cross_docking.png",
                "Benchmark Figure 2: Cross-docking, Spearman & scaffolds (PNG)",
            ),
        ]
        for fname, _ in top_copy_specs:
            src = sum_dir / fname
            if src.suffix.lower() in TEXT_SUFFIXES:
                txt = src.read_text(encoding="utf-8", errors="replace")
                (out_dir / fname).write_text(
                    sanitizer.sanitize_text(txt), encoding="utf-8"
                )
            else:
                shutil.copyfile(src, out_dir / fname)

        # 3. Organized ZIP archives
        _build_summary_all_formats_zip(
            bdir, out_dir / "summary_all_formats.zip", clean_summary, sanitizer
        )
        _build_exp1_zip(bdir, out_dir / "exp1_redocking_5engines.zip", sanitizer)

        for camp_name in EXP2_CAMPAIGNS:
            camp_dir = bdir / "exp2_denovo" / camp_name
            with zipfile.ZipFile(
                out_dir / f"{camp_name}.zip", "w", compression=zipfile.ZIP_DEFLATED
            ) as zf:
                _add_campaign_to_zip(zf, camp_dir, f"{camp_name}/", sanitizer)

        with zipfile.ZipFile(
            out_dir / "exp3_oracle_ablation_1ke6.zip",
            "w",
            compression=zipfile.ZIP_DEFLATED,
        ) as zf:
            for camp_name in EXP3_CAMPAIGNS:
                camp_dir = bdir / "exp3_oracles" / camp_name
                _add_campaign_to_zip(zf, camp_dir, f"{camp_name}/", sanitizer)

        # 4. README_DATASET.md & SHA256SUMS.txt
        telemetry = _compute_telemetry_totals(bdir)
        ordered_manifest: list[tuple[str, str]] = [
            (
                "README_DATASET.md",
                "Dataset overview, provenance, manifest & reproduction",
            ),
            (
                "benchmark_report.md",
                "Complete Markdown benchmark summary report (v1.0.1)",
            ),
            (
                "benchmark_summary.json",
                "Sanitized provenance, hardware, engine & catalog metadata",
            ),
            *top_copy_specs,
            (
                "summary_all_formats.zip",
                "Summary tables (CSV/MD/LaTeX .tex) & figures (PNG/SVG/PDF)",
            ),
            (
                "exp1_redocking_5engines.zip",
                "Exp 1 five-target × five-engine redocking & Meeko ablation",
            ),
            (
                "exp2_cdk2_1ke6_full.zip",
                "Exp 2 CDK2 (1KE6) 750-step outputs, leads, Figures & reports",
            ),
            (
                "exp2_brd4_3mxf_full.zip",
                "Exp 2 BRD4 BD1 (3MXF) 750-step outputs, leads, Figures & reports",
            ),
            (
                "exp3_oracle_ablation_1ke6.zip",
                "Exp 3 CDK2 (1KE6) Vina/Vinardo/AD4 ablation outputs & reports",
            ),
        ]
        pre_entries = [
            (
                fname,
                desc,
                (out_dir / fname).stat().st_size if (out_dir / fname).is_file() else 8192,
            )
            for fname, desc in ordered_manifest
        ]
        (out_dir / "README_DATASET.md").write_text(
            _render_dataset_readme(clean_summary, telemetry, pre_entries),
            encoding="utf-8",
        )

        upload_files = [out_dir / fname for fname, _ in ordered_manifest]
        sha_lines = [f"{_sha256_file(fp)}  {fp.name}" for fp in upload_files]
        sha_path = out_dir / "SHA256SUMS.txt"
        sha_path.write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
        upload_files.append(sha_path)

        # 5. External Zenodo API metadata + manual upload cheat sheet
        meta_payload = _build_zenodo_metadata(telemetry)
        meta_json_path.write_text(
            json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8"
        )
        guide_path = meta_dir / "ZENODO_UPLOAD_GUIDE.txt"
        _write_upload_guide(guide_path, out_dir, meta_payload, upload_files)

    # 6. Mandatory strict privacy, license & scope audit (upload files + Zenodo metadata)
    scanned_n, violations = audit_bundle(
        [*upload_files, meta_json_path], extra_forbidden=extra_forbidden
    )
    total_bytes = sum(fp.stat().st_size for fp in upload_files)

    result: dict[str, Any] = {
        "bundle_dir": str(out_dir),
        "metadata_dir": str(meta_dir),
        "file_count": len(upload_files),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "files": [
            {
                "name": fp.name,
                "size_mb": round(fp.stat().st_size / (1024 * 1024), 3),
                "size_bytes": fp.stat().st_size,
            }
            for fp in upload_files
        ],
        "audit_scanned_members": scanned_n,
        "audit_violations": violations,
        "telemetry": telemetry,
        "zenodo_draft": None,
    }
    if violations:
        raise RuntimeError(
            f"Privacy/scope audit FAILED with {len(violations)} violation(s):\n"
            + "\n".join(f"  - {v}" for v in violations[:25])
        )
    if len(upload_files) > 20:
        raise RuntimeError(
            f"Bundle has {len(upload_files)} top-level files (limit <= 20)."
        )

    # 7. Optional Zenodo Draft Upload (never publishes automatically)
    if upload_draft:
        tok = _resolve_zenodo_token(token_file)
        if tok:
            draft_info = upload_zenodo_draft(
                upload_files,
                meta_payload,
                tok,
                deposition_id=deposition_id,
            )
            (meta_dir / "zenodo_draft_receipt.json").write_text(
                json.dumps(draft_info, indent=2) + "\n", encoding="utf-8"
            )
            result["zenodo_draft"] = draft_info

    return result


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Package, sanitize, audit & optionally draft-upload Zenodo dataset."
    )
    p.add_argument(
        "--benchmark-dir",
        type=Path,
        required=True,
        help="Path to completed RxnForge preprint benchmark output directory",
    )
    p.add_argument(
        "--bundle-dir",
        type=Path,
        required=True,
        help="Output directory for sanitized Zenodo upload bundle",
    )
    p.add_argument(
        "--forbidden-terms",
        default="",
        help="Comma-separated extra case-insensitive terms that must have 0 matches",
    )
    p.add_argument(
        "--upload-draft",
        action="store_true",
        help="Upload bundle to Zenodo API as an UNPUBLISHED DRAFT if token exists",
    )
    p.add_argument(
        "--token-file",
        type=Path,
        default=None,
        help="Optional path to Zenodo API token file (~/.config/rxnforge/zenodo_token)",
    )
    p.add_argument(
        "--deposition-id",
        default=None,
        help="Resume an existing unpublished Zenodo draft ID (skips uploaded files)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    extra_forb = [t.strip() for t in args.forbidden_terms.split(",") if t.strip()]
    res = package_dataset(
        args.benchmark_dir,
        args.bundle_dir,
        extra_forbidden=extra_forb,
        upload_draft=args.upload_draft,
        token_file=args.token_file,
        deposition_id=args.deposition_id,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
