"""Publication-ready Word (.docx) manuscript & BibTeX report generator."""

from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

from rxnforge import __version__
from rxnforge.config import PipelineState, StudioConfig, detect_hardware
from rxnforge.docking import get_docking_engine, normalize_engine_id
from rxnforge.reporting.citations import CitationManager

logger = logging.getLogger(__name__)

_NAVY_HEX = "1B365D"
_SLATE_HEX = "2C5282"
_ZEBRA_HEX = "F7FAFC"
_BORDER_HEX = "CBD5E0"
_REF_HIGHLIGHT_HEX = "FEFCE8"
_LEAD_HIGHLIGHT_HEX = "ECFDF5"
_CALLOUT_BG_HEX = "EDF2F7"

_NAVY_RGB = RGBColor(0x1B, 0x36, 0x5D)
_SLATE_RGB = RGBColor(0x2C, 0x52, 0x82)
_TEXT_RGB = RGBColor(0x2D, 0x37, 0x48)
_MUTED_RGB = RGBColor(0x64, 0x74, 0x8B)
_WHITE_RGB = RGBColor(0xFF, 0xFF, 0xFF)


def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(
    cell: Any, top: int = 60, bottom: int = 60, left: int = 90, right: int = 90
) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def _set_table_borders(table: Any, color_hex: str = _BORDER_HEX) -> None:
    tbl_pr = table._tbl.tblPr
    borders = parse_xml(
        f"<w:tblBorders {nsdecls('w')}>"
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{_NAVY_HEX}"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="{_NAVY_HEX}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color_hex}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tbl_pr.append(borders)


def _mark_row_header_and_no_split(row: Any, *, is_header: bool = False) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:cantSplit"))
    if is_header:
        tr_pr.append(OxmlElement("w:tblHeader"))


def _add_page_number_footer(section: Any, project_label: str) -> None:
    header = section.header
    hp = header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hrun = hp.add_run(f"RxnForge v{__version__}  |  {project_label}")
    hrun.font.name = "Calibri"
    hrun.font.size = Pt(8.5)
    hrun.font.color.rgb = _MUTED_RGB

    footer = section.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER

    def _add_field(par: Any, field_name: str) -> None:
        run = par.add_run()
        run.font.name = "Calibri"
        run.font.size = Pt(8.5)
        run.font.color.rgb = _MUTED_RGB
        fld_begin = OxmlElement("w:fldChar")
        fld_begin.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = f" {field_name} "
        fld_sep = OxmlElement("w:fldChar")
        fld_sep.set(qn("w:fldCharType"), "separate")
        fld_end = OxmlElement("w:fldChar")
        fld_end.set(qn("w:fldCharType"), "end")
        run._r.extend([fld_begin, instr, fld_sep, fld_end])

    r1 = fp.add_run("Page ")
    r1.font.name = "Calibri"
    r1.font.size = Pt(8.5)
    r1.font.color.rgb = _MUTED_RGB
    _add_field(fp, "PAGE")
    r2 = fp.add_run(" of ")
    r2.font.name = "Calibri"
    r2.font.size = Pt(8.5)
    r2.font.color.rgb = _MUTED_RGB
    _add_field(fp, "NUMPAGES")


def _add_section_heading(doc: Any, text: str, level: int = 1) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    p.paragraph_format.space_after = Pt(5 if level == 1 else 3)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.font.name = "Calibri"
    run.font.bold = True
    if level == 1:
        run.font.size = Pt(14)
        run.font.color.rgb = _NAVY_RGB
        p_pr = p._p.get_or_add_pPr()
        p_bdr = parse_xml(
            f"<w:pBdr {nsdecls('w')}>"
            f'<w:bottom w:val="single" w:sz="10" w:space="3" w:color="{_NAVY_HEX}"/>'
            f"</w:pBdr>"
        )
        p_pr.append(p_bdr)
    else:
        run.font.size = Pt(11.5)
        run.font.color.rgb = _SLATE_RGB


def _add_body_para(
    doc: Any,
    text: str,
    *,
    bold_prefix: str = "",
    space_after: float = 5.5,
    italic: bool = False,
    font_size: float = 10.0,
) -> Any:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.font.name = "Calibri"
        rb.font.size = Pt(font_size)
        rb.font.bold = True
        rb.font.color.rgb = _NAVY_RGB
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(font_size)
    r.font.italic = italic
    r.font.color.rgb = _TEXT_RGB
    return p


def _add_callout_box(doc: Any, title: str, lines: list[str]) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    _set_cell_shading(cell, _CALLOUT_BG_HEX)
    _set_cell_margins(cell, top=100, bottom=100, left=160, right=140)
    borders = parse_xml(
        f"<w:tcBorders {nsdecls('w')}>"
        f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{_NAVY_HEX}"/>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{_BORDER_HEX}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{_BORDER_HEX}"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{_BORDER_HEX}"/>'
        f"</w:tcBorders>"
    )
    cell._tc.get_or_add_tcPr().append(borders)
    _mark_row_header_and_no_split(tbl.rows[0])

    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(4)
    rt = p0.add_run(title)
    rt.font.name = "Calibri"
    rt.font.size = Pt(10.5)
    rt.font.bold = True
    rt.font.color.rgb = _NAVY_RGB

    for ln in lines:
        p = cell.add_paragraph()
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.12
        r = p.add_run(ln)
        r.font.name = "Calibri"
        r.font.size = Pt(9.5)
        r.font.color.rgb = _TEXT_RGB


def _add_styled_table(
    doc: Any,
    headers: list[str],
    rows: list[list[str]],
    *,
    caption: str = "",
    row_highlights: dict[int, str] | None = None,
    font_size: float = 8.5,
) -> None:
    if caption:
        cp = doc.add_paragraph()
        cp.paragraph_format.space_before = Pt(8)
        cp.paragraph_format.space_after = Pt(3)
        cp.paragraph_format.keep_with_next = True
        cr = cp.add_run(caption)
        cr.font.name = "Calibri"
        cr.font.size = Pt(9.5)
        cr.font.bold = True
        cr.font.color.rgb = _SLATE_RGB

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(tbl)

    # Header row
    hdr_row = tbl.rows[0]
    _mark_row_header_and_no_split(hdr_row, is_header=True)
    for col_i, h_text in enumerate(headers):
        cell = hdr_row.cells[col_i]
        _set_cell_shading(cell, _NAVY_HEX)
        _set_cell_margins(cell, top=65, bottom=65, left=75, right=75)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(str(h_text))
        r.font.name = "Calibri"
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = _WHITE_RGB

    highlights = row_highlights or {}
    for row_i, row_vals in enumerate(rows):
        tr = tbl.rows[row_i + 1]
        _mark_row_header_and_no_split(tr)
        bg = highlights.get(row_i)
        if bg is None and row_i % 2 == 1:
            bg = _ZEBRA_HEX
        for col_i, val in enumerate(row_vals):
            cell = tr.cells[col_i]
            if bg:
                _set_cell_shading(cell, bg)
            _set_cell_margins(cell, top=50, bottom=50, left=75, right=75)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            r.font.name = "Calibri"
            r.font.size = Pt(font_size)
            if row_i in highlights and col_i <= 1:
                r.font.bold = True
            r.font.color.rgb = _TEXT_RGB

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)


def _add_figure(
    doc: Any,
    img_path: Path,
    caption: str,
    width_inches: float = 6.3,
) -> None:
    if not img_path.is_file():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_inches))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    rc.font.name = "Calibri"
    rc.font.size = Pt(9.0)
    rc.font.italic = True
    rc.font.color.rgb = _MUTED_RGB


def _fmt(val: Any, decimals: int = 2) -> str:
    if val is None:
        return "—"
    if isinstance(val, bool):
        return "PASS" if val else "FAIL"
    if isinstance(val, (int, float)):
        if isinstance(val, float) and math.isnan(val):
            return "—"
        if isinstance(val, int):
            return str(val)
        return f"{val:.{decimals}f}"
    text = str(val).strip()
    return text if text and text.lower() != "nan" else "—"


def _fmt_signed(val: Any, decimals: int = 2) -> str:
    if val is None or isinstance(val, bool):
        return "—"
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return _fmt(val, decimals)
    if math.isnan(fv):
        return "—"
    return f"{fv:+.{decimals}f}"


def _plural(n: Any, singular: str, plural: str | None = None) -> str:
    if n is None or isinstance(n, bool):
        return "N/A"
    try:
        fv = float(n)
    except (TypeError, ValueError):
        return str(n)
    if math.isnan(fv):
        return "N/A"
    n_int = int(round(fv))
    word = singular if n_int == 1 else (plural or f"{singular}s")
    return f"{n_int} {word}"


def _format_backend_name(raw: str | None) -> str:
    low = str(raw or "").strip().lower()
    if low == "plip":
        return "PLIP"
    if low == "prolif":
        return "ProLIF"
    if low in ("rdkit", "rdkit_geometric", "geometric", "geometric_live"):
        return "RDKit"
    return str(raw or "PLIP").strip()


def _safe_read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def generate_docx_report(
    project_dir: str | Path,
    *,
    title: str | None = None,
    author: str | None = None,
    affiliation: str | None = None,
    out_docx: str | Path | None = None,
    out_bib: str | Path | None = None,
) -> tuple[Path, Path]:
    """Generate publication-ready ``final_report.docx`` and ``references.bib``."""
    pdir = Path(project_dir).resolve()
    cfg_path = pdir / "run_config.yaml"
    config = (
        StudioConfig.load_yaml(cfg_path)
        if cfg_path.is_file()
        else StudioConfig.with_hardware_defaults(project_dir=pdir)
    )
    state = PipelineState.load(pdir)
    hw = detect_hardware()

    s1_art = state.get_stage(1).artifacts
    s2_art = state.get_stage(2).artifacts
    s3_art = state.get_stage(3).artifacts
    s4_art = state.get_stage(4).artifacts
    s5_art = state.get_stage(5).artifacts

    val_data = _safe_read_json(pdir / "stage1_target" / "stage1_validation.json")
    if not val_data:
        val_data = s1_art.get("validation", {})
    specs = _safe_read_json(pdir / "stage2_env" / "chemical_space_specs.json")
    if not specs:
        specs = s2_art.get("specs", {})
    pose_catalog = _safe_read_json(pdir / "stage5_redock" / "pose_catalog.json")

    stage5_dir = pdir / "stage5_redock"
    stage5_dir.mkdir(parents=True, exist_ok=True)
    docx_dest = Path(out_docx) if out_docx else stage5_dir / "final_report.docx"
    bib_dest = Path(out_bib) if out_bib else stage5_dir / "references.bib"

    consensus_csv = stage5_dir / "consensus_docking.csv"
    consensus_df = (
        pd.read_csv(consensus_csv) if consensus_csv.is_file() else pd.DataFrame()
    )
    funnel_csv = pdir / "stage4_filter" / "funnel_attrition.csv"
    funnel_df = pd.read_csv(funnel_csv) if funnel_csv.is_file() else pd.DataFrame()
    inter_csv = stage5_dir / "interaction_matrix.csv"
    inter_df = pd.read_csv(inter_csv) if inter_csv.is_file() else pd.DataFrame()
    top_jsonl = pdir / "stage4_filter" / "top_candidates.jsonl"
    top_cand_map: dict[str, dict[str, Any]] = {}
    if top_jsonl.is_file():
        for ln in top_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                if rec.get("mol_id"):
                    top_cand_map[rec["mol_id"]] = rec

    pdb_id = val_data.get("pdb_id") or config.stage1.pdb_id or "TARGET"
    uniprot_id = val_data.get("uniprot_id") or config.stage1.uniprot_id or "N/A"
    chains_str = ", ".join(
        val_data.get("selected_chains") or config.stage1.selected_chains or ["A"]
    )
    ref_lig = val_data.get("ref_ligand") or "Apo"
    rmsd_val = val_data.get("rmsd_angstrom")
    val_status = val_data.get("status", "N/A")
    prim_eid = normalize_engine_id(
        val_data.get("primary_engine")
        or pose_catalog.get("primary_engine")
        or config.docking.primary_engine
    )
    prim_adapter = get_docking_engine(prim_eid)
    prim_unit_sfx = " kcal/mol" if prim_adapter.is_kcal_energy else ""
    redock_primary = (
        val_data.get("redock_primary_score")
        if val_data.get("redock_primary_score") is not None
        else val_data.get("redock_vina_kcal")
    )
    rec_backends = val_data.get("receptor_backends") or {}

    has_gnina_scores = bool(
        "gnina_cnn_affinity" in consensus_df.columns
        and consensus_df["gnina_cnn_affinity"].notna().any()
    )
    has_vina_scores = bool(
        "vina_kcal" in consensus_df.columns and consensus_df["vina_kcal"].notna().any()
    )
    has_vinardo_scores = bool(
        "vinardo_kcal" in consensus_df.columns
        and consensus_df["vinardo_kcal"].notna().any()
    )
    has_ad4_scores = bool(
        "unidock_ad4_score" in consensus_df.columns
        and consensus_df["unidock_ad4_score"].notna().any()
    )
    has_plants_scores = bool(
        "plants_chemplp_score" in consensus_df.columns
        and consensus_df["plants_chemplp_score"].notna().any()
    )
    has_fred_scores = bool(
        "openeye_fred_score" in consensus_df.columns
        and consensus_df["openeye_fred_score"].notna().any()
    )
    executed_eids: list[str] = []
    for eid_chk, flag in (
        ("unidock_vina", has_vina_scores),
        ("unidock_vinardo", has_vinardo_scores),
        ("unidock_ad4", has_ad4_scores),
        ("plants_chemplp", has_plants_scores),
        ("openeye_fred", has_fred_scores),
    ):
        if flag:
            executed_eids.append(eid_chk)
    if not executed_eids:
        raw_exec = s5_art.get("executed_engines") or config.resolved_stage5_engines()
        executed_eids = [normalize_engine_id(e) for e in raw_exec]
    if prim_eid in executed_eids:
        executed_eids = [prim_eid, *[e for e in executed_eids if e != prim_eid]]
    exec_engine_names = ", ".join(
        get_docking_engine(e).display_name for e in executed_eids
    )
    has_pb = bool(
        "posebusters_pass" in consensus_df.columns
        and consensus_df["posebusters_pass"].notna().any()
    )
    inter_backend = (
        pose_catalog.get("interaction_backend")
        or s5_art.get("interaction_backend")
        or "prolif"
    )
    az_sum = s4_art.get("aizynth_summary") or {}
    nov_sum = _safe_read_json(pdir / "stage4_filter" / "stage4_novelty_summary.json")
    resolved_chembl = (
        s4_art.get("resolved_chembl_targets") or nov_sum.get("resolved_targets") or []
    )
    chembl_res_source = str(
        s4_art.get("novelty_resolution_source")
        or nov_sum.get("resolution_source")
        or config.stage4.novelty_source_mode
    )
    chembl_tid = (
        s4_art.get("chembl_target_id")
        or nov_sum.get("chembl_target_id")
        or config.stage4.chembl_target_id
    )
    known_n = int(
        s4_art.get("known_actives_count") or nov_sum.get("unique_known_actives") or 0
    )
    if resolved_chembl:
        chembl_targets_full = ", ".join(
            f"{t['chembl_id']} ({t['pref_name']})"
            if t.get("pref_name")
            else str(t["chembl_id"])
            for t in resolved_chembl
            if isinstance(t, dict) and t.get("chembl_id")
        )
        chembl_ids_only = ", ".join(
            str(t["chembl_id"])
            for t in resolved_chembl
            if isinstance(t, dict) and t.get("chembl_id")
        )
    else:
        chembl_targets_full = str(chembl_tid or "")
        chembl_ids_only = str(chembl_tid or "")

    cm = CitationManager()
    doc = Document()

    # Page layout
    for sec in doc.sections:
        sec.top_margin = Inches(0.8)
        sec.bottom_margin = Inches(0.8)
        sec.left_margin = Inches(0.85)
        sec.right_margin = Inches(0.85)
        _add_page_number_footer(sec, f"Target {pdb_id}")

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10)
    normal_style.font.color.rgb = _TEXT_RGB

    # ------------------------------------------------------------------
    # Title & Provenance Block
    # ------------------------------------------------------------------
    report_title = title or (
        f"Synthesis-Aware De Novo Drug Design Report: Target {pdb_id}"
    )
    tp = doc.add_paragraph()
    tp.paragraph_format.space_before = Pt(2)
    tp.paragraph_format.space_after = Pt(4)
    tr = tp.add_run(report_title)
    tr.font.name = "Calibri"
    tr.font.size = Pt(20)
    tr.font.bold = True
    tr.font.color.rgb = _NAVY_RGB

    sub = doc.add_paragraph()
    sub.paragraph_format.space_before = Pt(0)
    sub.paragraph_format.space_after = Pt(8)
    sr = sub.add_run(
        f"Automated RxnFlow v2 GFlowNet Generation, {prim_adapter.display_name} "
        "Multi-Engine Re-Docking, Cheminformatics Triage & Structural Quality Control"
    )
    sr.font.name = "Calibri"
    sr.font.size = Pt(11)
    sr.font.italic = True
    sr.font.color.rgb = _SLATE_RGB

    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    prov_rows = [
        ["Target PDB ID / UniProt", f"{pdb_id} (Chains: {chains_str}) / {uniprot_id}"],
        [
            "Co-Crystal Reference",
            f"{ref_lig} (Redock RMSD: {_fmt(rmsd_val)} Å [{val_status}])",
        ],
        [
            "Docking Engines",
            f"Primary: {prim_adapter.display_name} | Consensus: {exec_engine_names}",
        ],
        ["Generated On / Software", f"{now_str}  |  RxnForge v{__version__}"],
        [
            "Compute Provenance",
            f"{hw.cpu_cores} CPU cores, {hw.ram_total_gb:.1f} GiB RAM, "
            f"GPU: {hw.gpu_name or 'CPU'} ({hw.gpu_vram_total_mb} MiB VRAM)",
        ],
    ]
    if author:
        prov_rows.insert(0, ["Author(s)", author])
    if affiliation:
        prov_rows.insert(1 if author else 0, ["Affiliation", affiliation])
    _add_styled_table(doc, ["Report Metadata", "Details"], prov_rows, font_size=9.0)

    # ------------------------------------------------------------------
    # 1. Executive Summary
    # ------------------------------------------------------------------
    _add_section_heading(doc, "1. Executive Summary", level=1)
    pb_pass = int(consensus_df["posebusters_pass"].eq(True).sum()) if has_pb else 0
    pb_total = len(consensus_df)
    initial_n = int(funnel_df.iloc[0]["surviving"]) if not funnel_df.empty else 0
    final_cand_n = int(funnel_df.iloc[-1]["surviving"]) if not funnel_df.empty else 0

    non_ref_df = (
        consensus_df[~consensus_df["is_reference"].astype(bool)].copy()
        if ("is_reference" in consensus_df.columns and not consensus_df.empty)
        else consensus_df.copy()
    )
    top3_df = non_ref_df.head(config.stage5.num_top_leads)

    novel_note = (
        f"Novelty was benchmarked against {known_n:,} unique known actives from "
        f"{chembl_ids_only}."
        if (chembl_ids_only and known_n > 0)
        else (
            f"Novelty was benchmarked against {known_n:,} local known actives."
            if known_n > 0
            else "ChEMBL novelty lookup was skipped or unavailable."
        )
    )
    az_note = (
        f" Independent AiZynthFinder retrosynthesis solved "
        f"{az_sum['solved']}/{az_sum['evaluated']} ({az_sum['solve_rate_pct']:.1f}%) "
        f"nominated routes."
        if az_sum.get("evaluated")
        else ""
    )

    raw_blocks_exec = specs.get("retained_block_count", specs.get("building_block_count"))
    exec_blocks_txt = (
        f"{int(raw_blocks_exec):,}"
        if isinstance(raw_blocks_exec, (int, float))
        else "N/A"
    )
    exec_rules = specs.get(
        "reaction_rules_total", specs.get("total_reaction_rules", "N/A")
    )
    _add_body_para(
        doc,
        f"An automated five-stage synthesis-aware de novo design campaign was executed "
        f"against target structure {pdb_id} (UniProt: {uniprot_id}) using "
        f"{prim_adapter.display_name} as the primary docking oracle. Docking oracle "
        f"validation reproduced the crystallographic pose of {ref_lig} with a "
        f"symmetry-corrected heavy-atom RMSD of {_fmt(rmsd_val)} Å ({val_status}; "
        f"{prim_adapter.short_label} = {_fmt(redock_primary)}{prim_unit_sfx}). The "
        f"prepared RxnFlow v2 chemical space comprised {exec_blocks_txt} building "
        f"blocks and {exec_rules} reaction templates "
        f"('{specs.get('template_set', config.stage2.template_set)}'). Following "
        f"{config.stage3.num_steps:,} GFlowNet optimization steps, {initial_n:,} "
        f"valid synthesis trajectories were triaged to {final_cand_n} diverse hits. "
        f"{novel_note}{az_note} In Stage 5 high-precision consensus re-docking "
        f"({exec_engine_names}), {pb_pass}/{pb_total} evaluated poses passed all "
        f"PoseBusters geometry and steric-clash checks.",
    )

    if not top3_df.empty:
        callout_lines = []
        for idx, (_, row) in enumerate(top3_df.iterrows(), start=1):
            p_sc = (
                row.get("primary_score")
                if pd.notna(row.get("primary_score"))
                else row.get("vina_kcal")
            )
            p_delta = (
                row.get("delta_primary_vs_ref")
                if pd.notna(row.get("delta_primary_vs_ref"))
                else row.get("delta_vina_vs_ref")
            )
            orth_parts: list[str] = []
            if has_vina_scores and prim_eid != "unidock_vina":
                orth_parts.append(f"Vina={_fmt(row.get('vina_kcal'))} kcal/mol")
            if has_vinardo_scores and prim_eid != "unidock_vinardo":
                orth_parts.append(f"Vinardo={_fmt(row.get('vinardo_kcal'))} kcal/mol")
            if has_ad4_scores and prim_eid != "unidock_ad4":
                orth_parts.append(f"AD4={_fmt(row.get('unidock_ad4_score'))} kcal/mol")
            if has_plants_scores and prim_eid != "plants_chemplp":
                orth_parts.append(f"PLANTS={_fmt(row.get('plants_chemplp_score'))}")
            if has_fred_scores and prim_eid != "openeye_fred":
                orth_parts.append(f"FRED={_fmt(row.get('openeye_fred_score'))}")
            if has_gnina_scores:
                orth_parts.append(f"CNNaff={_fmt(row.get('gnina_cnn_affinity'))}")
            orth_str = f", {', '.join(orth_parts)}" if orth_parts else ""
            le_lbl = (
                "LE(Vina)"
                if (has_vina_scores and prim_eid != "unidock_vina")
                else "LE"
            )
            le_part = (
                f", {le_lbl}={_fmt(row.get('vina_le'))}"
                if pd.notna(row.get("vina_le"))
                else ""
            )
            callout_lines.append(
                f"Lead {idx}: {row['mol_id']} — {prim_adapter.short_label}="
                f"{_fmt(p_sc)}{prim_unit_sfx} (ΔRef={_fmt_signed(p_delta)})"
                f"{orth_str}{le_part}, QED={_fmt(row.get('qed'))}, "
                f"PoseBusters={_fmt(row.get('posebusters_pass'))}"
            )
        _add_callout_box(doc, "Nominated Top Leads Summary", callout_lines)

    # ------------------------------------------------------------------
    # 2. Materials and Methods (Publication Draft with Inline Citations)
    # ------------------------------------------------------------------
    _add_section_heading(doc, "2. Materials and Methods", level=1)

    # 2.1 Target Prep
    _add_section_heading(
        doc, "2.1 Target Preparation and Docking Oracle Validation", level=2
    )
    c_pdb = cm.cite("rcsb_pdb")
    repair_tool = rec_backends.get("repair", "pdbfixer")
    c_repair = cm.cite("pdbfixer") if "pdbfixer" in repair_tool else cm.cite("openbabel")
    c_meeko_ob = cm.cite("meeko", "openbabel")
    c_rdkit = cm.cite("rdkit")
    c_prim_engine = cm.cite(*prim_adapter.citation_keys)
    c_spyrmsd = cm.cite("spyrmsd")
    box_c = val_data.get("box_center") or config.stage1.box_center or [0, 0, 0]
    box_s = val_data.get("box_size") or config.stage1.box_size or [20, 20, 20]
    ph_txt = (
        f"pH {config.ligand_ph:.1f} using Open Babel {cm.cite('openbabel')}"
        if config.protonate_ligands
        else "neutral SMILES"
    )
    ph_table_txt = (
        f"pH {config.ligand_ph:.1f} (Open Babel)"
        if config.protonate_ligands
        else "Neutral SMILES"
    )
    if prim_eid == "unidock_ad4":
        engine_prep_clause = (
            f"AutoGrid4 affinity grid maps (0.375 Å spacing covering 13 stock organic "
            f"atom types) were precomputed for GPU-accelerated Uni-Dock AutoDock4 "
            f"scoring {c_prim_engine}."
        )
    elif prim_eid == "plants_chemplp":
        engine_prep_clause = (
            "The receptor and ligand were converted to Tripos MOL2 format for "
            f"spherical binding-site docking with PLANTS "
            f"({config.docking.plants_scoring.upper()}) {c_prim_engine}."
        )
    elif prim_eid == "openeye_fred":
        engine_prep_clause = (
            "An OpenEye Design Unit (.oedu) receptor was constructed with Spruce, "
            "multi-conformer ligand ensembles were generated via OMEGA, and "
            f"rigid-receptor docking used OpenEye FRED (Chemgauss4) {c_prim_engine}."
        )
    else:
        engine_prep_clause = (
            f"Redocking validation was performed using GPU-accelerated "
            f"{prim_adapter.display_name} ({prim_adapter.scoring_name}) {c_prim_engine}."
        )
    _add_body_para(
        doc,
        f"The crystal structure of {pdb_id} was retrieved from the RCSB Protein Data "
        f"Bank {c_pdb}, retaining polymer chain(s) {chains_str} and resolving "
        f"alternate atom locations by highest occupancy. Non-structural crystallization "
        f"solvents and buffer ions were stripped, missing heavy atoms were rebuilt, "
        f"and hydrogens were added at pH {config.stage1.ph:.1f} via {repair_tool} "
        f"{c_repair}. The receptor was converted to PDBQT format with Meeko/Open Babel "
        f"{c_meeko_ob}. The co-crystallized reference ligand ({ref_lig}) had its bond "
        f"orders restored from the RCSB Chemical Component Dictionary template using "
        f"RDKit {c_rdkit} and was ionized consistently at {ph_txt}. "
        f"A docking grid box centered at ({box_c[0]:.2f}, {box_c[1]:.2f}, "
        f"{box_c[2]:.2f}) Å with dimensions {box_s[0]:.1f} × {box_s[1]:.1f} × "
        f"{box_s[2]:.1f} Å was defined around the reference ligand. "
        f"{engine_prep_clause} Symmetry-corrected heavy-atom RMSD against the crystal "
        f"pose was computed using spyrmsd {c_spyrmsd}.",
    )

    # 2.2 Synthesis Space & GFlowNet Training
    _add_section_heading(
        doc, "2.2 Synthesis-Aware Chemical Space and GFlowNet Training", level=2
    )
    c_rxn = cm.cite("rxnforge", "rxnflow")
    c_qed = cm.cite("qed")
    s3 = config.stage3
    raw_blocks = specs.get("retained_block_count", specs.get("building_block_count"))
    blocks_txt = f"{int(raw_blocks):,}" if isinstance(raw_blocks, (int, float)) else "N/A"
    raw_syn = specs.get("total_oriented_synthons")
    syn_txt = f"{int(raw_syn):,}" if isinstance(raw_syn, (int, float)) else "N/A"
    bb_src = specs.get("source_building_blocks", config.stage2.block_smi_path)
    bb_name = Path(str(bb_src)).name
    bi_rxns = specs.get(
        "bimolecular_reactions", specs.get("bimolecular_reaction_count", "N/A")
    )
    uni_rxns = specs.get(
        "unimolecular_reactions", specs.get("unimolecular_reaction_count", "N/A")
    )
    _add_body_para(
        doc,
        f"A reaction-governed synthesis environment was constructed using RxnFlow v2 "
        f"{c_rxn} from {blocks_txt} building blocks ({bb_name}) "
        f"and the '{specs.get('template_set', config.stage2.template_set)}' template "
        f"set comprising {bi_rxns} bimolecular and {uni_rxns} unimolecular reaction "
        f"rules (maximum {config.stage2.max_reactions} reaction steps, "
        f"{syn_txt} oriented synthons across "
        f"{specs.get('synthon_library_count', 'N/A')} libraries; environment SHA-256: "
        f"{str(specs.get('content_sha256', ''))[:16]}). A Trajectory-Balance GFlowNet "
        f"was trained for {s3.num_steps:,} steps (online batch size {s3.batch_size}, "
        f"replay batch size {s3.num_replay}, reward exponent β={s3.beta}, random seed "
        f"{config.seed}) using a composite multi-objective reward combining normalized "
        f"{prim_adapter.display_name} docking scores (weight {s3.docking_weight:.2f}, "
        f"linearly mapped from {s3.vina_min_kcal:.1f} to {s3.vina_max_kcal:.1f}"
        f"{prim_unit_sfx}, search mode '{s3.search_mode}') and Quantitative Estimate "
        f"of Drug-likeness (QED, weight {s3.qed_weight:.2f}) {c_qed}. To prevent size "
        f"reward-hacking without duplicating penalties, heavy-atom capacity was "
        f"enforced natively via RxnFlow's generation.max_atoms={s3.max_heavy_atoms} "
        f"(property_penalty_ratio={s3.heavy_atom_penalty_ratio}). Every candidate "
        f"SMILES was protonated at {ph_txt} and prepared in 3D for batch oracle "
        f"scoring. Post-training, {s3.num_samples:,} trajectories were sampled from "
        f"the exponential moving average (EMA) policy.",
    )

    # 2.3 Filtering, Novelty & Route Audit
    _add_section_heading(
        doc, "2.3 Cheminformatics Triage, Diversity, Novelty and Route Audit", level=2
    )
    c_alerts = cm.cite("pains", "brenk")
    c_lipinski = cm.cite("lipinski")
    c_veber = cm.cite("veber")
    c_sa_esol = cm.cite("sa_score", "esol", "boiled_egg")
    c_butina = cm.cite("butina")
    s4 = config.stage4
    src_desc = (
        "manual ChEMBL override"
        if chembl_res_source == "manual_chembl"
        else "manual UniProt override"
        if chembl_res_source == "manual_uniprot"
        else "automated PDB/SIFTS-to-ChEMBL resolution"
    )
    chembl_sentence = (
        f" Chemical novelty was assessed against {known_n:,} unique known actives "
        f"(pChEMBL ≥ {s4.chembl_min_pchembl:.1f}) retrieved from ChEMBL "
        f"{cm.cite('chembl')} for {chembl_targets_full} ({src_desc}) using a max "
        f"ECFP4 Tanimoto cutoff of {s4.max_known_tanimoto:.2f} "
        f"(mode: {s4.novelty_mode})."
        if (chembl_targets_full and known_n > 0)
        else ""
    )
    az_sentence = (
        f" Independent retrosynthetic cross-validation was performed on nominated "
        f"candidates using AiZynthFinder 4.0 {cm.cite('aizynthfinder')} with public "
        f"USPTO policy/filter neural models and the ZINC building-block stock."
        if az_sum.get("evaluated")
        else ""
    )
    le_clause = (
        f", and Ligand Efficiency (LE = −{prim_adapter.short_label}/N_heavy) ≥ "
        f"{s4.min_ligand_efficiency:.2f}"
        if prim_adapter.is_kcal_energy
        else (
            " (the kcal/mol Ligand Efficiency cutoff was bypassed automatically for "
            f"{prim_adapter.display_name}, while score-per-heavy-atom ratios "
            "were recorded)"
        )
    )
    _add_body_para(
        doc,
        f"Sampled molecules were standardized to parent structures, deduplicated by "
        f"canonical SMILES, and screened against PAINS and Brenk structural alerts "
        f"{c_alerts} in RDKit. Surviving candidates were filtered for QED ≥ "
        f"{s4.min_qed:.2f}, Lipinski Rule-of-5 violations ≤ "
        f"{s4.max_lipinski_violations} {c_lipinski}, Veber compliance "
        f"({s4.apply_veber}) {c_veber}, MW {s4.mw_min:.0f}–{s4.mw_max:.0f} Da, "
        f"cLogP {s4.logp_min:.1f}–{s4.logp_max:.1f}, TPSA "
        f"{s4.tpsa_min:.0f}–{s4.tpsa_max:.0f} Å²{le_clause}. Synthetic "
        f"Accessibility (SA) scores and Delaney ESOL aqueous solubility (LogS) were "
        f"annotated alongside BOILED-Egg proxies {c_sa_esol}. Scaffold diversity was "
        f"enforced via Butina clustering {c_butina} on 2048-bit ECFP4 fingerprints "
        f"(Tanimoto cutoff {s4.cluster_tanimoto_cutoff:.2f}), retaining the "
        f"highest-scoring representative per series.{chembl_sentence}{az_sentence}",
    )

    # 2.4 Re-Docking, Rescoring, QC & Visualization
    _add_section_heading(
        doc,
        "2.4 High-Precision Re-Docking, Orthogonal Rescoring, QC and Visualization",
        level=2,
    )
    s5 = config.stage5
    orth_eids = [e for e in executed_eids if e != prim_eid]
    orth_clauses: list[str] = []
    for oeid in orth_eids:
        oad = get_docking_engine(oeid)
        c_o = cm.cite(*oad.citation_keys)
        orth_clauses.append(f"{oad.display_name} ({oad.scoring_name}) {c_o}")
    if orth_clauses:
        orth_sentence = (
            f" Orthogonal re-docking was performed with {', '.join(orth_clauses)}, "
            f"and pose consensus relative to {prim_adapter.display_name} Mode 1 was "
            f"quantified by symmetry-corrected heavy-atom RMSD."
        )
    else:
        orth_sentence = ""
    gnina_clause = (
        f" Canonical Mode 1 poses were rescored with GNINA 1.3 {cm.cite('gnina')} "
        f"(--{s5.gnina_mode}) to obtain deep-learning CNNscore and CNNaffinity "
        f"predictions."
        if has_gnina_scores
        else ""
    )
    pb_clause = (
        f" All canonical poses underwent physical plausibility and steric-clash "
        f"auditing with PoseBusters {cm.cite('posebusters')}."
        if has_pb
        else ""
    )
    if inter_backend == "plip":
        inter_clause = (
            f" Protein–ligand non-covalent interactions were profiled using PLIP "
            f"{cm.cite('plip2025', 'plip2015')}."
        )
    elif inter_backend == "prolif":
        inter_clause = (
            f" Protein–ligand non-covalent interactions were profiled using ProLIF "
            f"{cm.cite('prolif')}."
        )
    else:
        inter_clause = " Protein–ligand contacts were profiled geometrically via RDKit."

    c_vis = cm.cite("3dmol", "pymol")
    _add_body_para(
        doc,
        f"The top {final_cand_n} diverse candidates and the reference inhibitor were "
        f"re-docked identically with {prim_adapter.display_name} (search mode "
        f"'{s5.redock_search_mode}', up to {s5.redock_num_modes} modes), preserving "
        f"all docked modes in multi-pose SDF catalogs while designating Mode 1 as the "
        f"canonical pose.{orth_sentence}{gnina_clause}{pb_clause}{inter_clause} "
        f"Hits were ranked by transparent mean consensus rank across active scoring "
        f"functions. Interactive 3D pose inspection and publication rendering were "
        f"supported by 3Dmol.js and PyMOL {c_vis}.",
    )

    # ------------------------------------------------------------------
    # 3. Results
    # ------------------------------------------------------------------
    _add_section_heading(doc, "3. Results", level=1)

    # Load (or lazily build) Publication Figure Suite manifest (Fig 1–Fig 8)
    fig_dir = stage5_dir / "figures"
    fig_manifest = _safe_read_json(fig_dir / "figures_manifest.json")
    if not fig_manifest.get("figures") and not consensus_df.empty:
        try:
            from rxnforge.reporting.figures import generate_publication_figures

            fig_manifest = generate_publication_figures(pdir, render_pymol=False)
        except Exception as exc:
            logger.debug("Lazy figure generation inside docx_report skipped: %s", exc)

    fig_by_id: dict[str, dict[str, Any]] = {
        str(f.get("id")): f for f in (fig_manifest.get("figures") or []) if f.get("id")
    }
    fig_num = 1

    def _has_manifest_fig(fid: str) -> bool:
        meta = fig_by_id.get(fid)
        if not meta:
            return False
        rel_png = (meta.get("files") or {}).get("png")
        if not rel_png:
            return False
        img_p = (fig_dir / rel_png) if not Path(rel_png).is_absolute() else Path(rel_png)
        return img_p.is_file()

    def _embed_manifest_fig(fid: str, *, width: float = 6.4) -> bool:
        nonlocal fig_num
        meta = fig_by_id.get(fid)
        if not meta:
            return False
        rel_png = (meta.get("files") or {}).get("png")
        if not rel_png:
            return False
        img_p = (fig_dir / rel_png) if not Path(rel_png).is_absolute() else Path(rel_png)
        if not img_p.is_file():
            return False
        _add_figure(
            doc,
            img_p,
            f"Figure {fig_num}. {meta.get('caption', meta.get('title', ''))}",
            width_inches=width,
        )
        fig_num += 1
        return True

    # Stage 1 Validation — Narrative prose BEFORE Table 1 & Figure 1
    fig1_ref = (
        f" and Figure {fig_num}" if _has_manifest_fig("fig01_target_validation") else ""
    )
    _add_body_para(
        doc,
        f"Target preparation and docking oracle validation metrics for {pdb_id} "
        f"({ref_lig}) using {prim_adapter.display_name} are summarized in Table 1"
        f"{fig1_ref}. Redocking reproduced the crystallographic binding mode with a "
        f"heavy-atom RMSD of {_fmt(rmsd_val, 3)} Å ({val_status}; "
        f"{prim_adapter.short_label} = {_fmt(redock_primary)}{prim_unit_sfx}), "
        f"confirming that the pocket definition and receptor preparation accurately "
        f"capture native recognition.",
    )

    # Table 1: Stage 1 Validation Summary (no inline citations inside cells)
    val_rows = [
        ["Target PDB ID / Chains", f"{pdb_id} / {chains_str}"],
        ["UniProt Accession", str(uniprot_id)],
        ["Reference Ligand", str(ref_lig)],
        [
            "Primary Docking Engine",
            f"{prim_adapter.display_name} ({prim_adapter.scoring_name})",
        ],
        [
            "Physiological pH / Protonation",
            f"pH {config.stage1.ph:.1f} (ligands: {ph_table_txt})",
        ],
        [
            "Receptor Prep Backends",
            f"Repair: {rec_backends.get('repair', 'N/A')} | "
            f"PDBQT: {rec_backends.get('pdbqt', 'N/A')}",
        ],
        [
            "Docking Box Center / Size (Å)",
            f"({box_c[0]:.2f}, {box_c[1]:.2f}, {box_c[2]:.2f}) / "
            f"{box_s[0]:.1f} × {box_s[1]:.1f} × {box_s[2]:.1f}",
        ],
        [
            f"Redocking Best {prim_adapter.short_label} Score",
            f"{_fmt(redock_primary)}{prim_unit_sfx}",
        ],
        ["Redocking Heavy-Atom RMSD", f"{_fmt(rmsd_val, 3)} Å ({val_status})"],
    ]
    _add_styled_table(
        doc,
        ["Validation Metric", "Observed Value"],
        val_rows,
        caption=(
            "Table 1. Stage 1 Target Preparation and Redocking Oracle Validation Summary."
        ),
        font_size=9.0,
    )

    # Figure 1: Stage 1 Target Validation (modes vs RMSD)
    _embed_manifest_fig("fig01_target_validation", width=5.6)

    # Figure 2: Stage 3 GFlowNet Convergence — prose BEFORE Figure 2
    conv_png = Path(
        s3_art.get("convergence_png") or pdir / "stage3_train" / "convergence_curves.png"
    )
    has_fig2 = _has_manifest_fig("fig02_gflownet_convergence") or conv_png.is_file()
    if has_fig2:
        _add_body_para(
            doc,
            f"During Stage 3 generative optimization ({config.stage3.num_steps:,} "
            f"steps), the RxnFlow v2 Trajectory-Balance policy steadily improved "
            f"{prim_adapter.display_name} docking scores and drug-likeness while "
            f"discovering diverse synthesizable scaffolds, as tracked in "
            f"Figure {fig_num}.",
        )
        if not _embed_manifest_fig("fig02_gflownet_convergence", width=6.4):
            _add_figure(
                doc,
                conv_png,
                f"Figure {fig_num}. Stage 3 RxnFlow v2 GFlowNet training convergence "
                f"(Mean & Top-10 {prim_adapter.display_name} score, QED, scalarized "
                f"reward, unique molecules, and diverse modes vs. cumulative oracle "
                f"calls).",
                width_inches=6.4,
            )
            fig_num += 1

    # Figure 3: Chemical Space PCA & Property Profiles — prose BEFORE Figure 3
    if _has_manifest_fig("fig03_chemical_space_properties"):
        _add_body_para(
            doc,
            f"Chemical space coverage relative to known actives and physicochemical "
            f"property enrichment from raw Stage 3 samples to Stage 4 filtered "
            f"candidates across MW, cLogP, TPSA, QED, SA score, and ligand efficiency "
            f"are illustrated in Figure {fig_num}.",
        )
        _embed_manifest_fig("fig03_chemical_space_properties", width=6.4)

    # Stage 4 Funnel, Novelty, Templates & BOILED-Egg — prose BEFORE Table 2 & Figure 4
    if not funnel_df.empty or _has_manifest_fig("fig04_funnel_novelty_admet"):
        fig4_ref = (
            f" and Figure {fig_num}"
            if _has_manifest_fig("fig04_funnel_novelty_admet")
            else ""
        )
        _add_body_para(
            doc,
            f"Cheminformatics triage reduced {initial_n:,} sampled trajectories to "
            f"{final_cand_n} structurally diverse, alert-free candidates (Table 2"
            f"{fig4_ref}), detailing per-filter retention, scaffold novelty against "
            f"known actives, reaction template usage, and BOILED-Egg gastrointestinal "
            f"and blood–brain barrier permeation profiles.",
        )

    # Table 2: Stage 4 Funnel Attrition
    if not funnel_df.empty:
        f_headers = [
            "#",
            "Filtering Step",
            "Criterion",
            "Surviving",
            "Removed",
            "% Initial",
        ]
        f_rows = [
            [
                str(int(r["step_order"])),
                str(r["stage_label"]),
                str(r["criterion"]),
                f"{int(r['surviving']):,}",
                f"{int(r['removed']):,}",
                f"{float(r['pct_of_initial']):.1f}%",
            ]
            for _, r in funnel_df.iterrows()
        ]
        _add_styled_table(
            doc,
            f_headers,
            f_rows,
            caption="Table 2. Stage 4 Virtual Screening Funnel Attrition Summary.",
            font_size=8.5,
        )

    # Figure 4: Funnel, Novelty, Templates & BOILED-Egg ADMET
    _embed_manifest_fig("fig04_funnel_novelty_admet", width=6.4)

    # Stage 5 Consensus Re-Docking — prose BEFORE Table 3 & Figure 5
    if not consensus_df.empty:
        ref_rank_note = ""
        if "is_reference" in consensus_df.columns:
            ref_rows_c = consensus_df[consensus_df["is_reference"].astype(bool)]
            if not ref_rows_c.empty:
                ref_row_c = ref_rows_c.iloc[0]
                # The reference is excluded from the ranking population so that
                # generated leads rank cleanly 1..N; 'reference_rank' reports
                # where it WOULD fall among them.
                r_ins = ref_row_c.get("reference_rank")
                if pd.notna(r_ins) and int(r_ins) > 0:
                    ref_rank_note = (
                        f" The co-crystallized reference inhibitor is excluded from "
                        f"the ranking population, so nominated de novo lead ranks "
                        f"run 1..N over generated molecules only; on the same "
                        f"consensus criteria the reference would place "
                        f"#{int(r_ins)} among them."
                    )
                else:
                    ref_rank_note = (
                        " The co-crystallized reference inhibitor is excluded from "
                        "the ranking population, so nominated de novo lead ranks "
                        "run 1..N over generated molecules only."
                    )
        fig5_ref = (
            f" and Figure {fig_num}"
            if _has_manifest_fig("fig05_consensus_docking")
            else ""
        )
        _add_body_para(
            doc,
            f"High-precision re-docking, orthogonal rescoring, PoseBusters geometry "
            f"QC, and Modes 1–{config.stage5.redock_num_modes} binding-energy funnels "
            f"are reported in Table 3{fig5_ref}.{ref_rank_note}",
        )

        has_le = bool(
            "vina_le" in consensus_df.columns and consensus_df["vina_le"].notna().any()
        )
        has_primary_col = bool(
            "primary_score" in consensus_df.columns
            and consensus_df["primary_score"].notna().any()
        )
        c_cols: list[tuple[str, str]] = [
            ("consensus_rank", "Rank"),
            ("mol_id", "ID"),
        ]
        # Primary engine score + ΔRef always appear first
        if prim_eid == "unidock_vina" and has_vina_scores:
            c_cols.append(("vina_kcal", "Vina"))
            c_cols.append(("delta_vina_vs_ref", "ΔRef"))
            if has_le:
                c_cols.append(("vina_le", "LE"))
        elif has_primary_col:
            c_cols.append(("primary_score", prim_adapter.short_label))
            c_cols.append(("delta_primary_vs_ref", "ΔRef"))
            if has_le and not has_vina_scores:
                c_cols.append(("vina_le", "LE"))
        elif has_vina_scores:
            c_cols.append(("vina_kcal", "Vina"))
            c_cols.append(("delta_vina_vs_ref", "ΔRef"))
            if has_le:
                c_cols.append(("vina_le", "LE"))

        # Orthogonal engines (strictly excluding primary engine so zero duplicates)
        if has_vina_scores and prim_eid != "unidock_vina":
            c_cols.append(("vina_kcal", "Vina"))
            if has_le:
                c_cols.append(("vina_le", "LE(Vina)"))
        if has_vinardo_scores and prim_eid != "unidock_vinardo":
            c_cols.append(("vinardo_kcal", "Vinardo"))
        if has_ad4_scores and prim_eid != "unidock_ad4":
            c_cols.append(("unidock_ad4_score", "AD4"))
        if has_plants_scores and prim_eid != "plants_chemplp":
            c_cols.append(("plants_chemplp_score", "PLANTS"))
        if has_fred_scores and prim_eid != "openeye_fred":
            c_cols.append(("openeye_fred_score", "FRED"))
        if (
            "vina_vinardo_rmsd_A" in consensus_df.columns
            and consensus_df["vina_vinardo_rmsd_A"].notna().any()
        ):
            c_cols.append(("vina_vinardo_rmsd_A", "PoseRMSD"))
        if has_gnina_scores:
            c_cols.extend(
                [("gnina_cnn_score", "CNNscore"), ("gnina_cnn_affinity", "CNNaff")]
            )
        if has_pb:
            c_cols.append(("posebusters_pass", "PB"))
        c_cols.extend([("qed", "QED"), ("max_tanimoto_known", "MaxSim")])

        c_headers = [lbl for _, lbl in c_cols]
        c_rows: list[list[str]] = []
        highlights: dict[int, str] = {}
        top_lead_ids = set(top3_df["mol_id"].astype(str).tolist())

        for row_idx, (_, r) in enumerate(consensus_df.iterrows()):
            is_ref = bool(r.get("is_reference", False))
            mid = str(r.get("mol_id", ""))
            if is_ref:
                highlights[row_idx] = _REF_HIGHLIGHT_HEX
            elif mid in top_lead_ids:
                highlights[row_idx] = _LEAD_HIGHLIGHT_HEX

            vals = []
            for key, _ in c_cols:
                v = r.get(key)
                if key == "consensus_rank" and pd.notna(v):
                    # The reference carries consensus_rank == 0 because it is
                    # excluded from the ranking population (see §2.1).
                    vals.append("REF" if is_ref else str(int(v)))
                elif key == "mol_id" and is_ref:
                    vals.append(f"{mid} (REF)")
                elif key in ("delta_vina_vs_ref", "delta_primary_vs_ref") and pd.notna(v):
                    vals.append(_fmt_signed(v, 2))
                elif key == "posebusters_pass":
                    vals.append(_fmt(v))
                else:
                    vals.append(_fmt(v, 2))
            c_rows.append(vals)

        _add_styled_table(
            doc,
            c_headers,
            c_rows,
            caption=(
                "Table 3. Stage 5 High-Precision Consensus Re-Docking, Orthogonal "
                "Rescoring, and PoseBusters QC Leaderboard (amber = reference; "
                "mint = nominated top leads)."
            ),
            row_highlights=highlights,
            font_size=8.0,
        )

    # Figure 5: Consensus Docking, Orthogonal Rescoring & Mode Funnel
    _embed_manifest_fig("fig05_consensus_docking", width=6.5)

    # Pocket Interactions — prose BEFORE Table 4, Figure 6 & Figure 7
    inter_backend_fmt = _format_backend_name(inter_backend)
    has_fig6 = _has_manifest_fig("fig06_interaction_heatmap")
    has_fig7 = _has_manifest_fig("fig07_2d_interactions_plate")
    if not inter_df.empty or has_fig6 or has_fig7:
        fig_refs_inter: list[str] = []
        next_n = fig_num
        if has_fig6:
            fig_refs_inter.append(f"Figure {next_n}")
            next_n += 1
        if has_fig7:
            fig_refs_inter.append(f"Figure {next_n}")
        fig_clause = f" ({' and '.join(fig_refs_inter)})" if fig_refs_inter else ""
        _add_body_para(
            doc,
            f"Binding-pocket protein–ligand interactions profiled with "
            f"{inter_backend_fmt} are compared against the co-crystallized reference "
            f"in Table 4{fig_clause}, quantifying reference contact recovery across "
            f"the full hit panel and mapping atom-level non-covalent interactions "
            f"for the Top 3 consensus leads.",
        )

    # Table 4: Pocket Interaction Comparison Matrix
    if not inter_df.empty:
        i_headers = [str(c) for c in inter_df.columns]
        i_rows = [
            [str(r[c]) if pd.notna(r[c]) else "—" for c in inter_df.columns]
            for _, r in inter_df.iterrows()
        ]
        _add_styled_table(
            doc,
            i_headers,
            i_rows,
            caption=(
                f"Table 4. Binding-Pocket Protein–Ligand Interaction Comparison Matrix "
                f"(Profiled with {inter_backend_fmt})."
            ),
            font_size=8.5,
        )

    # Figure 6: Binding-Pocket Interaction Heatmap & Reference Contact Recovery
    _embed_manifest_fig("fig06_interaction_heatmap", width=6.3)

    # Figure 7: Native 2x2 2D Protein–Ligand Interaction Plate (Ref + Top 3 Leads)
    _embed_manifest_fig("fig07_2d_interactions_plate", width=6.5)

    # Section 3.1: Nominated Top Leads & Synthesis Routes — prose BEFORE Figure 8 & cards
    if not top3_df.empty:
        _add_section_heading(doc, "3.1 Nominated Top Leads & Synthesis Routes", level=2)
        lead_rank_strs = [
            f"{row['mol_id']} (Rank #{int(row['consensus_rank'])})"
            if pd.notna(row.get("consensus_rank"))
            else str(row["mol_id"])
            for _, row in top3_df.iterrows()
        ]
        has_fig8 = _has_manifest_fig("fig08_synthesis_routes_plate")
        fig8_clause = (
            f" Their complete RxnFlow v2 building-block pathways and reaction "
            f"sequences are illustrated in Figure {fig_num}."
            if has_fig8
            else ""
        )
        _add_body_para(
            doc,
            f"The top {len(top3_df)} de novo leads selected from the non-reference "
            f"consensus leaderboard are {', '.join(lead_rank_strs)} (consensus ranks "
            f"run 1..N over generated leads only; the co-crystallized reference "
            f"inhibitor is excluded from the ranking population and is shown in "
            f"Table 3 as REF).{fig8_clause}",
        )

        # Figure 8: Combined Top 3 Synthesis Routes Plate
        has_routes_plate = _embed_manifest_fig("fig08_synthesis_routes_plate", width=6.4)

        cat_by_id = {
            e["mol_id"]: e for e in pose_catalog.get("entries", []) if e.get("mol_id")
        }
        for idx, (_, row) in enumerate(top3_df.iterrows(), start=1):
            mid = str(row["mol_id"])
            c_meta = top_cand_map.get(mid, {})
            p_meta = cat_by_id.get(mid, {})
            smi = str(row.get("canon_smiles") or c_meta.get("canon_smiles") or "")
            rxns = str(row.get("reactions") or c_meta.get("reactions") or "N/A")
            bbs = str(
                row.get("building_block_ids") or c_meta.get("building_block_ids") or "N/A"
            )
            r_steps = row.get("route_steps", c_meta.get("route_steps"))
            az_solved = p_meta.get("aizynth_solved", c_meta.get("aizynth_solved"))
            az_steps = p_meta.get("aizynth_steps", c_meta.get("aizynth_steps"))
            rec_pct = p_meta.get("ref_interaction_recovery_pct")
            rk_val = row.get("consensus_rank")
            rk_lbl = (
                f" (Consensus Rank #{int(rk_val)})"
                if (rk_val is not None and pd.notna(rk_val))
                else ""
            )

            dock_parts: list[str] = []
            if prim_eid == "unidock_vina" and has_vina_scores:
                dock_parts.append(
                    f"Vina = {_fmt(row.get('vina_kcal'))} kcal/mol "
                    f"(ΔRef = {_fmt_signed(row.get('delta_vina_vs_ref'))}, "
                    f"LE = {_fmt(row.get('vina_le'))})"
                )
            elif pd.notna(row.get("primary_score")):
                d_ref_s = _fmt_signed(row.get("delta_primary_vs_ref"))
                dock_parts.append(
                    f"{prim_adapter.short_label} = {_fmt(row.get('primary_score'))}"
                    f"{prim_unit_sfx} (ΔRef = {d_ref_s})"
                )
            elif has_vina_scores:
                dock_parts.append(
                    f"Vina = {_fmt(row.get('vina_kcal'))} kcal/mol "
                    f"(ΔRef = {_fmt_signed(row.get('delta_vina_vs_ref'))}, "
                    f"LE = {_fmt(row.get('vina_le'))})"
                )
            if has_vina_scores and prim_eid != "unidock_vina":
                le_s = (
                    f" (LE(Vina) = {_fmt(row.get('vina_le'))})"
                    if pd.notna(row.get("vina_le"))
                    else ""
                )
                dock_parts.append(
                    f"Vina = {_fmt(row.get('vina_kcal'))} kcal/mol{le_s}"
                )
            if has_vinardo_scores and prim_eid != "unidock_vinardo":
                dock_parts.append(f"Vinardo = {_fmt(row.get('vinardo_kcal'))} kcal/mol")
            if has_ad4_scores and prim_eid != "unidock_ad4":
                dock_parts.append(f"AD4 = {_fmt(row.get('unidock_ad4_score'))} kcal/mol")
            if has_plants_scores and prim_eid != "plants_chemplp":
                dock_parts.append(f"PLANTS = {_fmt(row.get('plants_chemplp_score'))}")
            if has_fred_scores and prim_eid != "openeye_fred":
                dock_parts.append(f"FRED = {_fmt(row.get('openeye_fred_score'))}")
            dock_parts.append(
                f"Pose Consensus RMSD = {_fmt(row.get('vina_vinardo_rmsd_A'))} Å"
            )

            card_lines = [
                f"Canonical SMILES: {smi}",
                "Docking: " + " | ".join(dock_parts),
                (
                    f"Deep-Learning & QC: CNNscore = {_fmt(row.get('gnina_cnn_score'))}, "
                    f"CNNaffinity = {_fmt(row.get('gnina_cnn_affinity'))} | "
                    f"PoseBusters = {_fmt(row.get('posebusters_pass'))} | "
                    f"Ref Contact Recovery = {_fmt(rec_pct, 1)}%"
                ),
                (
                    f"Drug-Likeness & Novelty: QED = {_fmt(row.get('qed'))} | "
                    f"MW = {_fmt(row.get('mw'), 1)} Da | "
                    f"cLogP = {_fmt(row.get('clogp'))} | "
                    f"SA = {_fmt(row.get('sa_score'))} | "
                    f"ESOL LogS = {_fmt(row.get('esol_logs'))} | "
                    f"ChEMBL MaxSim = {_fmt(row.get('max_tanimoto_known'))}"
                ),
                (
                    f"RxnFlow Route ({_plural(r_steps, 'step')}): {rxns}  |  "
                    f"Building Blocks: {bbs}"
                ),
            ]
            if az_solved is True:
                az_step_str = _plural(az_steps, "step")
                az_detail = f" ({az_step_str})" if az_step_str != "N/A" else ""
                card_lines.append(f"AiZynthFinder Cross-Check: SOLVED{az_detail}")
            elif az_solved is False:
                card_lines.append("AiZynthFinder Cross-Check: UNSOLVED")
            _add_callout_box(doc, f"Lead {idx}: {mid}{rk_lbl}", card_lines)

            if not has_routes_plate:
                route_png_raw = row.get("route_diagram_png") or c_meta.get(
                    "route_diagram_png"
                )
                route_png = (
                    Path(str(route_png_raw))
                    if route_png_raw
                    else pdir / "stage4_filter" / "routes" / f"{mid}_route.png"
                )
                if not route_png.is_file():
                    route_png = pdir / "stage4_filter" / "routes" / f"{mid}_route.png"
                if route_png.is_file():
                    _add_figure(
                        doc,
                        route_png,
                        f"Figure {fig_num}. Two-dimensional synthesis pathway "
                        f"diagram for nominated lead {mid} ({rxns}).",
                        width_inches=6.0,
                    )
                    fig_num += 1

    # ------------------------------------------------------------------
    # 4. Reproducibility & Recommended Next Steps
    # ------------------------------------------------------------------
    _add_section_heading(doc, "4. Reproducibility & Recommended Next Steps", level=1)
    _add_body_para(
        doc,
        f"All parameters were archived in run_config.yaml (random seed = {config.seed}, "
        f"environment SHA-256 = {str(specs.get('content_sha256', ''))[:16]}). "
        f"All multi-mode docked poses (modes 1–{config.stage5.redock_num_modes}) are "
        f"indexed in stage5_redock/pose_catalog.json and MD/DFT-ready protein–ligand "
        f"complexes are saved under stage5_redock/final_leads/. Prior to wet-lab "
        f"synthesis or procurement, we recommend: (i) replicate explicit-solvent "
        f"molecular dynamics (e.g., 3 × 100 ns) with MM-PBSA/MM-GBSA free-energy "
        f"rescoring on the exported complex PDBs to verify binding stability and "
        f"hinge/pocket H-bond occupancy, (ii) implicit-solvent DFT conformational "
        f"strain-energy checks on bioactive docked geometries, and (iii) commercial "
        f"availability confirmation of listed building-block IDs.",
    )

    # ------------------------------------------------------------------
    # 5. References (Dynamic & Ordered by First Appearance)
    # ------------------------------------------------------------------
    _add_section_heading(doc, "5. References", level=1)
    for num, ref_text in cm.render_numbered_references():
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.32)
        p.paragraph_format.first_line_indent = Inches(-0.32)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.1
        rn = p.add_run(f"[{num}] ")
        rn.font.name = "Calibri"
        rn.font.size = Pt(9.0)
        rn.font.bold = True
        rn.font.color.rgb = _NAVY_RGB
        rt = p.add_run(ref_text)
        rt.font.name = "Calibri"
        rt.font.size = Pt(9.0)
        rt.font.color.rgb = _TEXT_RGB

    docx_dest.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(docx_dest))
    cm.export_bibtex(bib_dest)
    logger.info("Generated Word report: %s and BibTeX: %s", docx_dest, bib_dest)
    return docx_dest, bib_dest
