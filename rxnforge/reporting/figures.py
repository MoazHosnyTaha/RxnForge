"""Complete journal-grade Publication Figure Suite (Fig 1–Fig 8) for RxnForge.

Generates all publication figures in PNG (300–600 DPI), vector SVG, and vector
PDF using only already-installed scientific Python libraries (RDKit, Matplotlib,
NumPy, SciPy, Pandas, Pillow, PLIP/ProLIF), plus ``figures_manifest.json``,
``figures_bundle.zip``, and optional headless PyMOL 3D snapshots.
"""

from __future__ import annotations

import json
import logging
import math
import re
import shutil
import subprocess
import tempfile
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from PIL import Image
from rdkit import Chem, DataStructs
from rdkit.Chem import QED, AllChem, Crippen, Descriptors, rdMolDescriptors

from rxnforge.config import PipelineState, StudioConfig
from rxnforge.docking import get_docking_engine, normalize_engine_id
from rxnforge.reporting.interaction_2d import (
    render_2d_interaction_diagram,
    render_2d_interactions_plate,
)
from rxnforge.stages.stage4_filter import (
    _get_sascorer,
    render_synthesis_route_diagram,
)
from rxnforge.stages.stage5_redock import ensure_pose_catalog
from rxnforge.utils.docking import (
    compute_symmetry_rmsd,
    parse_unidock_pdbqt,
    pdbqt_to_rdkit_mols,
)

logger = logging.getLogger(__name__)

# Colorblind-safe publication palette (Okabe–Ito + slate/navy accents)
PALETTE = {
    "navy": "#1b365d",
    "teal": "#0d9488",
    "sky": "#0284c7",
    "emerald": "#16a34a",
    "amber": "#d97706",
    "orange": "#ea580c",
    "crimson": "#dc2626",
    "purple": "#7c3aed",
    "slate": "#475569",
    "muted": "#94a3b8",
    "light_bg": "#f8fafc",
}

_LEAD_COLORS = ["#dc2626", "#d97706", "#7c3aed", "#0284c7"]


def apply_pub_style() -> None:
    """Apply unified journal-grade Matplotlib styling."""
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "savefig.facecolor": "#ffffff",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.labelweight": "semibold",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.85,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "legend.fontsize": 8.2,
            "legend.frameon": True,
            "legend.facecolor": "#ffffff",
            "legend.edgecolor": "#cbd5e1",
            "grid.color": "#e2e8f0",
            "grid.linewidth": 0.7,
            "grid.linestyle": "--",
        }
    )


def _panel_tag(ax: plt.Axes, letter: str, x: float = -0.10, y: float = 1.07) -> None:
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
        va="bottom",
        ha="left",
    )


def _save_pub_figure(
    fig: plt.Figure,
    out_stem: Path,
    *,
    dpi: int = 300,
) -> dict[str, str]:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png_p = out_stem.with_suffix(".png")
    svg_p = out_stem.with_suffix(".svg")
    pdf_p = out_stem.with_suffix(".pdf")
    fig.savefig(png_p, dpi=dpi, bbox_inches="tight", facecolor="#ffffff")
    fig.savefig(svg_p, bbox_inches="tight", facecolor="#ffffff")
    fig.savefig(pdf_p, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    return {"png": str(png_p), "svg": str(svg_p), "pdf": str(pdf_p)}


def _rel_to(path: str | Path, root: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(root.resolve()))
    except ValueError:
        return str(Path(path).resolve())


def _safe_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _ecfp4_bit_matrix(
    smiles_list: list[str],
    *,
    radius: int = 2,
    nbits: int = 2048,
) -> tuple[np.ndarray, list[int]]:
    """Compute memory-safe float32 ECFP4 matrix (N x nbits) + kept indices."""
    rows: list[np.ndarray] = []
    kept: list[int] = []
    try:
        from rdkit.Chem import rdFingerprintGenerator

        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=nbits)

        def _fp_arr(m: Chem.Mol) -> np.ndarray:
            return gen.GetFingerprintAsNumPy(m).astype(np.float32, copy=False)
    except Exception:

        def _fp_arr(m: Chem.Mol) -> np.ndarray:
            bv = AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=nbits)
            arr = np.zeros((nbits,), dtype=np.float32)
            DataStructs.ConvertToNumpyArray(bv, arr)
            return arr

    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi or ""))
        if mol is None:
            continue
        rows.append(_fp_arr(mol))
        kept.append(idx)

    if not rows:
        return np.zeros((0, nbits), dtype=np.float32), []
    return np.vstack(rows).astype(np.float32, copy=False), kept


def _pca_2d_covariance(X: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    """Memory-safe 2D PCA via 2048x2048 covariance eigendecomposition."""
    n, d = X.shape
    if n < 2:
        return np.zeros((n, 2), dtype=np.float32), (0.0, 0.0)
    mean = X.mean(axis=0, dtype=np.float64)
    Xc = (X.astype(np.float64) - mean).astype(np.float32)
    cov = (Xc.T @ Xc).astype(np.float64) / max(1, n - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx_desc = np.argsort(eigvals)[::-1]
    top_vals = np.maximum(eigvals[idx_desc[:2]], 0.0)
    total_var = float(np.maximum(eigvals, 0.0).sum()) or 1.0
    var_pct = (
        round(100.0 * float(top_vals[0]) / total_var, 1),
        round(100.0 * float(top_vals[1]) / total_var, 1),
    )
    proj = (Xc @ eigvecs[:, idx_desc[:2]].astype(np.float32)).astype(np.float32)
    return proj, var_pct


def _plural(n: int | float, singular: str, plural: str | None = None) -> str:
    n_int = int(round(float(n)))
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


def _smart_label_offsets(
    pts: list[tuple[float, float]],
    x_span: float,
    y_span: float,
    *,
    avoid_points: list[tuple[float, float]] | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
) -> list[tuple[float, float]]:
    """Compute clean non-overlapping text offsets avoiding points, labels, and borders."""
    if not pts:
        return []
    # Rich radial candidate grid (normalized fractions of x_span, y_span)
    candidates: list[tuple[float, float]] = []
    for r_x, r_y in ((0.11, 0.10), (0.16, 0.14), (0.21, 0.18)):
        for deg in (45, 135, -45, -135, 90, -90, 0, 180, 22, 158, -22, -158):
            rad = math.radians(deg)
            candidates.append((r_x * math.cos(rad), r_y * math.sin(rad)))

    all_obstacles = list(avoid_points) if avoid_points is not None else list(pts)
    x_lo = min(xlim) if xlim is not None else None
    x_hi = max(xlim) if xlim is not None else None
    y_lo = min(ylim) if ylim is not None else None
    y_hi = max(ylim) if ylim is not None else None

    placed: list[tuple[float, float]] = []
    offsets: list[tuple[float, float]] = []
    xs = max(x_span, 1e-6)
    ys = max(y_span, 1e-6)

    for px, py in pts:
        best_off = (0.08 * xs, 0.08 * ys)
        best_score = -1e9
        for ox_f, oy_f in candidates:
            lx = px + ox_f * xs
            ly = py + oy_f * ys

            # Distance to all plotted scatter points (box-aware clearance)
            min_pt_d = 10.0
            for qx, qy in all_obstacles:
                # Anisotropic box-aware clearance
                dx_n = abs(lx - qx) / (0.13 * xs)
                dy_n = abs(ly - qy) / (0.075 * ys)
                d_box = max(dx_n, dy_n)
                if d_box < min_pt_d:
                    min_pt_d = d_box

            # Distance to previously placed label centers
            min_lbl_d = 10.0
            for qx, qy in placed:
                dx_n = abs(lx - qx) / (0.20 * xs)
                dy_n = abs(ly - qy) / (0.10 * ys)
                d_lbl = max(dx_n, dy_n)
                if d_lbl < min_lbl_d:
                    min_lbl_d = d_lbl

            # Keep cleanly inside plot borders (with extra margin for label width)
            border_pen = 0.0
            if x_lo is not None and x_hi is not None:
                margin_x = 0.11 * (x_hi - x_lo)
                if lx < x_lo + margin_x:
                    border_pen += 8.0 * ((x_lo + margin_x - lx) / xs + 0.5)
                if lx > x_hi - margin_x:
                    border_pen += 8.0 * ((lx - (x_hi - margin_x)) / xs + 0.5)
            if y_lo is not None and y_hi is not None:
                margin_y = 0.08 * (y_hi - y_lo)
                if ly < y_lo + margin_y:
                    border_pen += 8.0 * ((y_lo + margin_y - ly) / ys + 0.5)
                if ly > y_hi - margin_y:
                    border_pen += 8.0 * ((ly - (y_hi - margin_y)) / ys + 0.5)

            # Prefer crisp, short callout leaders once clearance > 1.15 box radii
            leader_len = math.hypot(ox_f, oy_f)
            score = (
                min(min_pt_d, 2.2) * 2.5
                + min(min_lbl_d, 2.2) * 2.2
                - 1.4 * leader_len
                - border_pen
            )
            if score > best_score:
                best_score = score
                best_off = (ox_f * xs, oy_f * ys)
        placed.append((px + best_off[0], py + best_off[1]))
        offsets.append(best_off)
    return offsets


# ---------------------------------------------------------------------------
# Figure 1: Stage 1 Target Validation (Redocking Modes vs. RMSD)
# ---------------------------------------------------------------------------
def _make_fig01_target_validation(pdir: Path, fig_dir: Path) -> dict[str, Any] | None:
    s1_dir = pdir / "stage1_target"
    val = _safe_json(s1_dir / "stage1_validation.json")
    if not val:
        return None

    pdb_id = val.get("pdb_id", "TARGET")
    ref_lig = val.get("ref_ligand", "REF")
    prim_eid = normalize_engine_id(val.get("primary_engine") or "unidock_vina")
    prim_adapter = get_docking_engine(prim_eid)
    unit_sfx = " kcal/mol" if prim_adapter.is_kcal_energy else ""
    ref_sdf = s1_dir / "ref_ligand_crystal.sdf"
    redock_pdbqt = s1_dir / "redock_validation" / "ref_ligand_out.pdbqt"

    modes: list[tuple[int, float, float]] = []
    # Prefer engine-agnostic Stage 1 redock_modes array when available
    raw_modes = val.get("redock_modes")
    if isinstance(raw_modes, list) and raw_modes:
        for idx, m in enumerate(raw_modes, start=1):
            sc = m.get("score")
            rmsd_v = m.get("rmsd_to_crystal_A")
            if rmsd_v is None and idx == 1:
                rmsd_v = val.get("rmsd_angstrom")
            if rmsd_v is None:
                rmsd_v = m.get("rmsd_to_mode1")
            if sc is not None and rmsd_v is not None:
                modes.append(
                    (int(m.get("mode_index", idx)), float(sc), round(float(rmsd_v), 3))
                )

    if not modes and redock_pdbqt.is_file() and ref_sdf.is_file():
        ref_suppl = Chem.SDMolSupplier(str(ref_sdf), removeHs=False)
        ref_mol = ref_suppl[0] if len(ref_suppl) > 0 else None
        poses = parse_unidock_pdbqt(redock_pdbqt)
        mols = pdbqt_to_rdkit_mols(
            redock_pdbqt,
            best_only=False,
            template_smiles=val.get("ref_smiles"),
        )
        for idx, pose in enumerate(poses):
            if idx == 0 and val.get("rmsd_angstrom") is not None:
                rmsd_v = float(val["rmsd_angstrom"])
            elif ref_mol is not None and idx < len(mols):
                try:
                    rmsd_v = float(compute_symmetry_rmsd(ref_mol, mols[idx]))
                except Exception:
                    rmsd_v = float(pose.rmsd_lb)
            else:
                rmsd_v = float(pose.rmsd_lb)
            modes.append((idx + 1, float(pose.affinity_kcal), round(rmsd_v, 3)))

    if not modes and val.get("rmsd_angstrom") is not None:
        m1_sc = val.get("redock_primary_score")
        if m1_sc is None:
            m1_sc = val.get("redock_vina_kcal")
        modes.append(
            (
                1,
                float(m1_sc if m1_sc is not None else -8.0),
                float(val["rmsd_angstrom"]),
            )
        )
    if not modes:
        return None

    apply_pub_style()
    fig, ax = plt.subplots(figsize=(6.8, 4.6))

    rmsds = [m[2] for m in modes]
    affs = [m[1] for m in modes]
    xmax = max(3.2, max(rmsds) * 1.18)
    aff_span = max(max(affs) - min(affs), 0.35)
    # Inverted y-axis: weaker (less negative) baseline at bottom, stronger at top
    y_strong_top = min(affs) - max(0.35, 0.45 * aff_span)
    y_weak_base = max(affs) + max(0.85, 1.35 * aff_span)

    ax.axvspan(
        0.0, 2.0, color="#dcfce7", alpha=0.55, zorder=0, label="PASS zone (< 2.0 Å)"
    )
    ax.axvline(2.0, color=PALETTE["emerald"], linestyle="--", linewidth=1.2, zorder=1)
    ax.grid(True, alpha=0.55, zorder=0)

    # Lollipop stems anchored solidly to bottom x-axis baseline (y_weak_base)
    placed_lbls: list[tuple[float, float]] = []
    for m_idx, aff, r_val in modes:
        is_m1 = m_idx == 1
        col = (
            PALETTE["emerald"]
            if r_val < 2.0
            else PALETTE["amber"]
            if r_val <= 2.5
            else PALETTE["crimson"]
        )
        ax.vlines(
            r_val,
            y_weak_base,
            aff,
            color=col,
            linewidth=2.0 if is_m1 else 1.2,
            alpha=0.80 if is_m1 else 0.50,
            zorder=2,
        )
        ax.scatter(
            [r_val],
            [aff],
            s=125 if is_m1 else 64,
            color=col,
            edgecolor="#0f172a",
            linewidth=1.25 if is_m1 else 0.75,
            zorder=4 if is_m1 else 3,
        )
        # Avoid overlapping mode labels when two poses have close RMSD & affinity
        dx_pt, dy_pt = (7, 6) if is_m1 else (6, 5)
        for pr, pa in placed_lbls:
            if abs(r_val - pr) < 0.14 and abs(aff - pa) < 0.14:
                dx_pt, dy_pt = (-20, -10)
                break
        placed_lbls.append((r_val, aff))
        ax.annotate(
            f"M{m_idx}",
            (r_val, aff),
            textcoords="offset points",
            xytext=(dx_pt, dy_pt),
            fontsize=8.6 if is_m1 else 7.8,
            fontweight="bold" if is_m1 else "normal",
            color="#0f172a",
            zorder=5,
        )

    m1_aff, m1_rmsd = modes[0][1], modes[0][2]
    status = val.get("status", "PASS" if m1_rmsd < 2.0 else "FAIL")
    badge_fc = (
        "#dcfce7" if status == "PASS" else "#fef3c7" if status == "CAUTION" else "#fee2e2"
    )
    badge_ec = (
        PALETTE["emerald"]
        if status == "PASS"
        else PALETTE["amber"]
        if status == "CAUTION"
        else PALETTE["crimson"]
    )
    ax.text(
        0.97,
        0.06,
        f"Mode 1 (Best Pose)\n{prim_adapter.short_label}: {m1_aff:.2f}{unit_sfx}\n"
        f"RMSD: {m1_rmsd:.3f} Å  [{status}]",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.6,
        fontweight="semibold",
        color="#0f172a",
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": badge_fc,
            "edgecolor": badge_ec,
            "linewidth": 1.2,
        },
    )

    ax.set_xlim(0.0, xmax)
    ax.set_ylim(y_weak_base, y_strong_top)
    ax.set_xlabel("Symmetry-Corrected Heavy-Atom RMSD vs. Crystal Pose (Å)")
    y_unit_txt = (
        f"{prim_adapter.display_name} ({prim_adapter.score_unit}, higher = stronger)"
    )
    ax.set_ylabel(y_unit_txt)
    ax.set_title(f"Stage 1 Docking Oracle Validation — {pdb_id} ({ref_lig})")
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()

    files = _save_pub_figure(fig, fig_dir / "fig01_target_validation")
    return {
        "id": "fig01_target_validation",
        "number": 1,
        "title": "Stage 1 Target Redocking Validation",
        "caption": (
            f"{prim_adapter.display_name} redocking validation of co-crystallized "
            f"reference ligand {ref_lig} in target {pdb_id} (Modes 1–{len(modes)}). "
            f"Mode 1 achieved a score of {m1_aff:.2f}{unit_sfx} and heavy-atom RMSD of "
            f"{m1_rmsd:.3f} Å ({status}; shaded green indicates the < 2.0 Å PASS zone)."
        ),
        "files": {k: _rel_to(v, fig_dir) for k, v in files.items()},
    }


# ---------------------------------------------------------------------------
# Figure 2: Stage 3 GFlowNet Training Convergence (4-Panel)
# ---------------------------------------------------------------------------
def _make_fig02_convergence(pdir: Path, fig_dir: Path) -> dict[str, Any] | None:
    metrics_csv = pdir / "stage3_train" / "training_metrics.csv"
    if not metrics_csv.is_file():
        return None
    df = pd.read_csv(metrics_csv)
    if df.empty:
        return None

    val = _safe_json(pdir / "stage1_target" / "stage1_validation.json")
    cfg_p = pdir / "run_config.yaml"
    cfg_obj = StudioConfig.load_yaml(cfg_p) if cfg_p.is_file() else None
    prim_eid = normalize_engine_id(
        (cfg_obj.docking.primary_engine if cfg_obj else None)
        or val.get("primary_engine")
        or "unidock_vina"
    )
    prim_adapter = get_docking_engine(prim_eid)
    ref_score = (
        val.get("redock_primary_score")
        if val.get("redock_primary_score") is not None
        else val.get("redock_vina_kcal")
    )

    x = (
        df["oracle_calls"].to_numpy(dtype=float)
        if "oracle_calls" in df.columns
        else df["step"].to_numpy(dtype=float)
    )
    xlabel = (
        f"Cumulative {prim_adapter.short_label} Oracle Calls"
        if "oracle_calls" in df.columns
        else "Training Step"
    )

    apply_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.0))

    # Panel A: Docking scores + Reference benchmark
    ax = axes[0, 0]
    _panel_tag(ax, "A")
    ax.plot(
        x,
        df["mean_docking"],
        color=PALETTE["sky"],
        lw=1.9,
        marker="o",
        ms=3.2,
        label=f"Batch Mean {prim_adapter.short_label}",
    )
    ax.plot(
        x,
        df["top10_docking"],
        color=PALETTE["navy"],
        lw=2.3,
        marker="s",
        ms=3.4,
        label=f"Running Top-10 {prim_adapter.short_label}",
    )
    if ref_score is not None:
        ax.axhline(
            float(ref_score),
            color=PALETTE["emerald"],
            linestyle="--",
            lw=1.5,
            label=f"Co-Crystal Ref ({float(ref_score):.2f})",
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(
        f"{prim_adapter.display_name} ({prim_adapter.score_unit})"
        if prim_adapter.is_kcal_energy
        else f"{prim_adapter.display_name} Score"
    )
    ax.set_title("Docking Score Optimization")
    ax.grid(True, alpha=0.55)
    ax.legend(loc="best")

    # Panel B: QED
    ax = axes[0, 1]
    _panel_tag(ax, "B")
    ax.plot(
        x,
        df["mean_qed"],
        color=PALETTE["teal"],
        lw=2.2,
        marker="o",
        ms=3.2,
        label="Batch Mean QED",
    )
    ax.axhline(
        0.5,
        color=PALETTE["amber"],
        linestyle="--",
        lw=1.3,
        label="Drug-likeness cutoff (0.50)",
    )
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("QED Score")
    ax.set_title("Drug-Likeness (QED) Trajectory")
    ax.grid(True, alpha=0.55)
    ax.legend(loc="best")

    # Panel C: Scalarized reward
    ax = axes[1, 0]
    _panel_tag(ax, "C")
    ax.plot(
        x,
        df["mean_reward"],
        color=PALETTE["purple"],
        lw=2.2,
        marker="o",
        ms=3.2,
        label="Composite Reward",
    )
    ax.fill_between(x, 0, df["mean_reward"], color=PALETTE["purple"], alpha=0.10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Mean Scalarized Reward")
    ax.set_title("Multi-Objective GFlowNet Reward")
    ax.grid(True, alpha=0.55)
    ax.legend(loc="best")

    # Panel D: Unique molecules & diverse modes
    ax = axes[1, 1]
    _panel_tag(ax, "D")
    l1 = ax.plot(
        x, df["unique_molecules"], color=PALETTE["navy"], lw=2.2, label="Unique Molecules"
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Cumulative Unique Molecules", color=PALETTE["navy"])
    ax.grid(True, alpha=0.55)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(PALETTE["orange"])
    l2 = ax2.plot(
        x,
        df["diverse_modes"],
        color=PALETTE["orange"],
        lw=2.1,
        linestyle="--",
        label="Diverse High-Affinity Modes",
    )
    ax2.set_ylabel("Diverse Modes (Tanimoto < 0.5)", color=PALETTE["orange"])
    ax2.tick_params(axis="y", colors=PALETTE["orange"])
    ax.set_title("Chemical Space Exploration & Mode Discovery")
    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper left")

    fig.suptitle(
        f"RxnFlow v2 GFlowNet Convergence ({prim_adapter.display_name} Oracle)",
        fontsize=12.5,
        fontweight="bold",
        color="#0f172a",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    files = _save_pub_figure(fig, fig_dir / "fig02_gflownet_convergence")
    return {
        "id": "fig02_gflownet_convergence",
        "number": 2,
        "title": "Stage 3 GFlowNet Training Convergence",
        "caption": (
            "Stage 3 Trajectory-Balance GFlowNet optimization metrics versus cumulative "
            f"{prim_adapter.display_name} oracle calls: (A) batch mean and running "
            f"Top-10 {prim_adapter.short_label} score benchmarked against the "
            "co-crystallized reference, (B) mean QED trajectory, (C) scalarized "
            "multi-objective reward, and (D) cumulative unique molecules and diverse "
            "scaffold modes discovered."
        ),
        "files": {k: _rel_to(v, fig_dir) for k, v in files.items()},
    }


# ---------------------------------------------------------------------------
# Figure 3: Chemical Space PCA (Memory-Safe float32 Covariance) & Properties
# ---------------------------------------------------------------------------
def _compute_basic_props(
    smiles_list: list[str], vina_list: list[float | None]
) -> pd.DataFrame:
    sas = _get_sascorer()
    rows: list[dict[str, Any]] = []
    for smi, vina in zip(smiles_list, vina_list, strict=False):
        mol = Chem.MolFromSmiles(str(smi or ""))
        if mol is None:
            continue
        nh = mol.GetNumHeavyAtoms()
        le = (
            (-float(vina) / nh)
            if (vina is not None and nh > 0 and math.isfinite(vina))
            else np.nan
        )
        sa_v = np.nan
        if sas is not None:
            try:
                sa_v = float(sas.calculateScore(mol))
            except Exception:
                sa_v = np.nan
        rows.append(
            {
                "mw": float(Descriptors.MolWt(mol)),
                "clogp": float(Crippen.MolLogP(mol)),
                "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
                "qed": float(QED.qed(mol)),
                "sa_score": sa_v,
                "le": le,
            }
        )
    return pd.DataFrame(rows)


def _make_fig03_chemical_space(pdir: Path, fig_dir: Path) -> dict[str, Any] | None:
    scored_jsonl = pdir / "stage3_train" / "samples_scored.jsonl"
    samples_jsonl = (
        scored_jsonl
        if scored_jsonl.is_file()
        else (pdir / "stage3_train" / "samples.jsonl")
    )
    top_csv = pdir / "stage4_filter" / "top_candidates.csv"
    cons_csv = pdir / "stage5_redock" / "consensus_docking.csv"
    chembl_smi = pdir / "stage4_filter" / "chembl_known_actives.smi"
    val = _safe_json(pdir / "stage1_target" / "stage1_validation.json")

    if not top_csv.is_file() and not cons_csv.is_file():
        return None

    rng = np.random.default_rng(42)

    # 1. Load & deterministically subsample ChEMBL known actives (<= 2,500)
    chembl_smiles: list[str] = []
    if chembl_smi.is_file():
        raw_c = [
            ln.strip().split()[0]
            for ln in chembl_smi.read_text(encoding="utf-8", errors="ignore").splitlines()
            if ln.strip() and not ln.startswith("#")
        ]
        if len(raw_c) > 2500:
            idxs = rng.choice(len(raw_c), size=2500, replace=False)
            chembl_smiles = [raw_c[int(i)] for i in sorted(idxs)]
        else:
            chembl_smiles = raw_c

    # 2. Load & deterministically subsample Stage 3 raw samples (<= 2,500)
    raw_smiles: list[str] = []
    raw_vinas: list[float | None] = []
    if samples_jsonl.is_file():
        all_s: list[tuple[str, float | None]] = []
        for ln in samples_jsonl.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
                s = rec.get("smiles") or rec.get("canon_smiles")
                v = rec.get("vina_kcal", rec.get("docking_score"))
                if s:
                    all_s.append((str(s), float(v) if v is not None else None))
            except Exception:
                continue
        if len(all_s) > 2500:
            idxs = rng.choice(len(all_s), size=2500, replace=False)
            all_s = [all_s[int(i)] for i in sorted(idxs)]
        raw_smiles = [x[0] for x in all_s]
        raw_vinas = [x[1] for x in all_s]

    # 3. Always retain 100% of Stage 4 candidates, Reference, and Top 3 Leads
    cand_df = pd.read_csv(top_csv) if top_csv.is_file() else pd.DataFrame()
    cons_df = pd.read_csv(cons_csv) if cons_csv.is_file() else pd.DataFrame()
    cand_smiles = (
        cand_df["canon_smiles"].dropna().astype(str).tolist()
        if "canon_smiles" in cand_df.columns
        else []
    )

    ref_smiles = str(val.get("ref_smiles") or "")
    ref_row = None
    top3_rows = pd.DataFrame()
    if not cons_df.empty:
        if "is_reference" in cons_df.columns:
            ref_sub = cons_df[cons_df["is_reference"].astype(bool)]
            if not ref_sub.empty:
                ref_row = ref_sub.iloc[0]
                if not ref_smiles and pd.notna(ref_row.get("canon_smiles")):
                    ref_smiles = str(ref_row["canon_smiles"])
            non_ref = cons_df[~cons_df["is_reference"].astype(bool)]
        else:
            non_ref = cons_df
        top3_rows = non_ref.head(3)

    top3_smiles = (
        top3_rows["canon_smiles"].dropna().astype(str).tolist()
        if "canon_smiles" in top3_rows.columns
        else []
    )
    top3_ids = (
        top3_rows["mol_id"].astype(str).tolist() if "mol_id" in top3_rows.columns else []
    )

    # Build combined float32 ECFP4 matrix
    groups: list[tuple[str, list[str]]] = [
        ("chembl", chembl_smiles),
        ("raw", raw_smiles),
        ("cand", cand_smiles),
        ("ref", [ref_smiles] if ref_smiles else []),
        ("top3", top3_smiles),
    ]
    all_pca_smiles: list[str] = []
    group_tags: list[str] = []
    for tag, slist in groups:
        for s in slist:
            all_pca_smiles.append(s)
            group_tags.append(tag)

    X_f32, kept_idx = _ecfp4_bit_matrix(all_pca_smiles)
    if len(X_f32) < 3:
        return None
    kept_tags = [group_tags[i] for i in kept_idx]
    proj, (v1, v2) = _pca_2d_covariance(X_f32)

    apply_pub_style()
    fig = plt.figure(figsize=(13.0, 9.6))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.15, 1.0], hspace=0.30, figure=fig)

    # Panel A: 2D ECFP4 PCA Chemical Space
    ax_pca = fig.add_subplot(outer[0])
    _panel_tag(ax_pca, "A", x=-0.05, y=1.04)

    def _pts(tag: str) -> np.ndarray:
        idx = [i for i, t in enumerate(kept_tags) if t == tag]
        return proj[idx] if idx else np.zeros((0, 2), dtype=np.float32)

    p_chembl = _pts("chembl")
    p_raw = _pts("raw")
    p_cand = _pts("cand")
    p_ref = _pts("ref")
    p_top3 = _pts("top3")

    if len(p_chembl):
        ax_pca.scatter(
            p_chembl[:, 0],
            p_chembl[:, 1],
            s=14,
            color="#cbd5e1",
            alpha=0.45,
            label=f"Known ChEMBL Actives (n={len(p_chembl):,})",
            zorder=1,
        )
    if len(p_raw):
        ax_pca.scatter(
            p_raw[:, 0],
            p_raw[:, 1],
            s=18,
            color="#38bdf8",
            alpha=0.45,
            label=f"Stage 3 GFlowNet Sampled (n={len(p_raw):,})",
            zorder=2,
        )
    if len(p_cand):
        ax_pca.scatter(
            p_cand[:, 0],
            p_cand[:, 1],
            s=44,
            color=PALETTE["teal"],
            edgecolor="#ffffff",
            linewidth=0.6,
            alpha=0.92,
            label=f"Stage 4 Diverse Candidates (n={len(p_cand)})",
            zorder=3,
        )
    if len(p_ref):
        ax_pca.scatter(
            p_ref[:, 0],
            p_ref[:, 1],
            s=145,
            marker="D",
            color=PALETTE["emerald"],
            edgecolor="#0f172a",
            linewidth=1.2,
            label="Co-Crystal Reference",
            zorder=5,
        )
    x_min_p, x_max_p = float(proj[:, 0].min()), float(proj[:, 0].max())
    y_min_p, y_max_p = float(proj[:, 1].min()), float(proj[:, 1].max())
    x_span = max(x_max_p - x_min_p, 1.0)
    y_span = max(y_max_p - y_min_p, 1.0)
    x_lim_a = (x_min_p - 0.08 * x_span, x_max_p + 0.08 * x_span)
    y_lim_a = (y_min_p - 0.10 * y_span, y_max_p + 0.24 * y_span)
    ax_pca.set_xlim(*x_lim_a)
    ax_pca.set_ylim(*y_lim_a)

    if len(p_top3):
        ax_pca.scatter(
            p_top3[:, 0],
            p_top3[:, 1],
            s=210,
            marker="*",
            color=PALETTE["crimson"],
            edgecolor="#0f172a",
            linewidth=0.9,
            label="Top 3 Nominated Leads",
            zorder=6,
        )
        star_pts = [
            (float(p_top3[i, 0]), float(p_top3[i, 1])) for i in range(len(p_top3))
        ]
        ref_pts = [(float(p_ref[i, 0]), float(p_ref[i, 1])) for i in range(len(p_ref))]
        x_lim_span = x_lim_a[1] - x_lim_a[0]
        y_lim_span = y_lim_a[1] - y_lim_a[0]
        offs = _smart_label_offsets(
            star_pts,
            x_lim_span,
            y_lim_span,
            avoid_points=star_pts + ref_pts,
            xlim=x_lim_a,
            ylim=y_lim_a,
        )
        # Clamp callout positions strictly inside plot margins so titles never clip
        lx_min = x_lim_a[0] + 0.09 * x_lim_span
        lx_max = x_lim_a[1] - 0.09 * x_lim_span
        ly_min = y_lim_a[0] + 0.09 * y_lim_span
        ly_max = y_lim_a[1] - 0.15 * y_lim_span
        for i, (px, py) in enumerate(star_pts):
            lbl = top3_ids[i] if i < len(top3_ids) else f"Lead {i + 1}"
            ox, oy = offs[i]
            lx = max(lx_min, min(lx_max, px + ox))
            ly = max(ly_min, min(ly_max, py + oy))
            ax_pca.annotate(
                lbl,
                xy=(px, py),
                xytext=(lx, ly),
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color="#0f172a",
                bbox={
                    "boxstyle": "round,pad=0.2",
                    "facecolor": "#fffbeb",
                    "edgecolor": PALETTE["amber"],
                    "lw": 0.9,
                },
                arrowprops={"arrowstyle": "-", "color": "#64748b", "lw": 0.8},
                zorder=7,
            )

    ax_pca.set_xlabel(f"ECFP4 Principal Component 1 ({v1:.1f}% variance)")
    ax_pca.set_ylabel(f"ECFP4 Principal Component 2 ({v2:.1f}% variance)")
    ax_pca.set_title("Chemical Space Coverage (2D PCA on 2048-bit ECFP4 Fingerprints)")
    ax_pca.grid(True, alpha=0.5)
    ax_pca.legend(loc="best", ncol=2, frameon=True)

    # Panel B: 2x3 Property Distributions
    prop_grid = gridspec.GridSpecFromSubplotSpec(
        2, 3, subplot_spec=outer[1], wspace=0.28, hspace=0.45
    )
    raw_props = (
        _compute_basic_props(raw_smiles, raw_vinas) if raw_smiles else pd.DataFrame()
    )

    # Compute complete Reference properties including SA score & LE
    ref_mol = Chem.MolFromSmiles(ref_smiles) if ref_smiles else None
    sas_mod = _get_sascorer()
    ref_sa: float | None = None
    if ref_row is not None and pd.notna(ref_row.get("sa_score")):
        ref_sa = float(ref_row["sa_score"])
    elif ref_mol is not None and sas_mod is not None:
        try:
            ref_sa = float(sas_mod.calculateScore(ref_mol))
        except Exception:
            ref_sa = None

    ref_le: float | None = None
    if ref_row is not None and pd.notna(ref_row.get("vina_le")):
        ref_le = float(ref_row["vina_le"])
    elif ref_mol is not None and val.get("redock_vina_kcal") is not None:
        nh_r = ref_mol.GetNumHeavyAtoms()
        if nh_r > 0:
            ref_le = -float(val["redock_vina_kcal"]) / nh_r

    ref_prop_vals: dict[str, float | None] = {
        "mw": float(Descriptors.MolWt(ref_mol)) if ref_mol else None,
        "clogp": float(Crippen.MolLogP(ref_mol)) if ref_mol else None,
        "tpsa": float(rdMolDescriptors.CalcTPSA(ref_mol)) if ref_mol else None,
        "qed": float(QED.qed(ref_mol)) if ref_mol else None,
        "sa_score": ref_sa,
        "le": ref_le,
    }

    prop_specs = [
        ("mw", "Molecular Weight (Da)", (150.0, 500.0)),
        ("clogp", "Calculated LogP (cLogP)", (-1.0, 5.0)),
        ("tpsa", "TPSA (Å²)", (20.0, 140.0)),
        ("qed", "QED Score", (0.5, 1.0)),
        ("sa_score", "Synthetic Accessibility (SA)", (1.0, 4.5)),
        ("ligand_efficiency", "Ligand Efficiency (LE)", (0.25, 0.65)),
    ]

    for p_idx, (col, title, fav_band) in enumerate(prop_specs):
        ax_p = fig.add_subplot(prop_grid[p_idx // 3, p_idx % 3])
        if p_idx == 0:
            _panel_tag(ax_p, "B", x=-0.20, y=1.12)

        ax_p.axhspan(fav_band[0], fav_band[1], color="#ecfdf5", alpha=0.75, zorder=0)
        raw_col = "le" if col == "ligand_efficiency" else col
        raw_vals = (
            raw_props[raw_col].dropna().to_numpy(dtype=float)
            if (not raw_props.empty and raw_col in raw_props.columns)
            else np.array([])
        )
        cand_col = (
            col
            if col in cand_df.columns
            else ("vina_le" if "vina_le" in cand_df.columns else col)
        )
        cand_vals = (
            cand_df[cand_col].dropna().to_numpy(dtype=float)
            if (not cand_df.empty and cand_col in cand_df.columns)
            else np.array([])
        )

        plot_data = []
        plot_labels = []
        plot_cols = []
        if len(raw_vals) >= 2:
            plot_data.append(raw_vals)
            plot_labels.append("Sampled")
            plot_cols.append("#93c5fd")
        if len(cand_vals) >= 1:
            plot_data.append(cand_vals)
            plot_labels.append("Filtered")
            plot_cols.append("#5eead4")

        if plot_data:
            bp = ax_p.boxplot(
                plot_data,
                positions=list(range(1, len(plot_data) + 1)),
                widths=0.46,
                patch_artist=True,
                showfliers=False,
                medianprops={"color": "#0f172a", "linewidth": 1.6},
                whiskerprops={"color": "#475569", "linewidth": 1.0},
                capprops={"color": "#475569", "linewidth": 1.0},
            )
            for patch, fc in zip(bp["boxes"], plot_cols, strict=False):
                patch.set_facecolor(fc)
                patch.set_alpha(0.75)
                patch.set_edgecolor("#334155")
            # Overlay filtered strip points
            cand_x = len(plot_data)
            if len(cand_vals):
                jitter = rng.uniform(-0.14, 0.14, size=len(cand_vals))
                ax_p.scatter(
                    np.full(len(cand_vals), cand_x) + jitter,
                    cand_vals,
                    s=18,
                    color=PALETTE["teal"],
                    alpha=0.75,
                    zorder=3,
                )
            ax_p.set_xticks(list(range(1, len(plot_labels) + 1)))
            ax_p.set_xticklabels(plot_labels)

        # Reference & Top-3 markers
        ref_key = "le" if col == "ligand_efficiency" else col
        rv = ref_prop_vals.get(ref_key)
        if rv is not None and math.isfinite(rv):
            ax_p.axhline(rv, color=PALETTE["emerald"], linestyle="--", lw=1.2, zorder=4)
        if not top3_rows.empty:
            t_col = (
                "vina_le"
                if (col == "ligand_efficiency" and "vina_le" in top3_rows.columns)
                else col
            )
            if t_col in top3_rows.columns:
                t_vals = top3_rows[t_col].dropna().to_numpy(dtype=float)
                if len(t_vals):
                    x_pos = len(plot_data) if plot_data else 1
                    ax_p.scatter(
                        np.full(len(t_vals), x_pos),
                        t_vals,
                        s=58,
                        marker="*",
                        color=PALETTE["crimson"],
                        edgecolor="#0f172a",
                        lw=0.6,
                        zorder=5,
                    )
        ax_p.set_title(title, fontsize=9.2)
        ax_p.grid(True, axis="y", alpha=0.45)

    # Compact shared legend below Panel B explaining bands, boxes, Reference & Top 3 Leads
    b_handles = [
        mpatches.Patch(
            facecolor="#93c5fd",
            edgecolor="#334155",
            alpha=0.75,
            label="Sampled (Stage 3)",
        ),
        mpatches.Patch(
            facecolor="#5eead4",
            edgecolor="#334155",
            alpha=0.75,
            label="Filtered (Stage 4)",
        ),
        mpatches.Patch(
            facecolor="#ecfdf5", edgecolor="#a7f3d0", label="Drug-like window"
        ),
        Line2D(
            [0],
            [0],
            color=PALETTE["emerald"],
            linestyle="--",
            lw=1.4,
            label="Co-Crystal Reference",
        ),
        Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor=PALETTE["crimson"],
            markeredgecolor="#0f172a",
            markersize=9,
            label="Top 3 Leads",
        ),
    ]
    fig.legend(
        handles=b_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=5,
        fontsize=8.2,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
    )
    fig.subplots_adjust(bottom=0.09)

    files = _save_pub_figure(fig, fig_dir / "fig03_chemical_space_properties")
    return {
        "id": "fig03_chemical_space_properties",
        "number": 3,
        "title": "Chemical Space PCA & Physicochemical Property Profiles",
        "caption": (
            f"Chemical space and physicochemical analysis: (A) 2D PCA on 2048-bit ECFP4 "
            f"fingerprints (PC1 = {v1:.1f}%, PC2 = {v2:.1f}% variance) comparing known "
            f"ChEMBL actives, Stage 3 GFlowNet samples, Stage 4 diverse candidates, the "
            f"co-crystal reference (green diamond), and Top 3 nominated leads (crimson "
            f"stars); (B) physicochemical distributions across MW, cLogP, TPSA, QED, SA "
            f"score, and ligand efficiency (shaded mint = drug-like window; green dashed "
            f"line = reference; crimson stars = Top 3 leads)."
        ),
        "files": {k: _rel_to(v, fig_dir) for k, v in files.items()},
    }


# ---------------------------------------------------------------------------
# Figure 4: Stage 4 Funnel, Novelty, Templates & BOILED-Egg ADMET
# ---------------------------------------------------------------------------
def _make_fig04_funnel_novelty_admet(pdir: Path, fig_dir: Path) -> dict[str, Any] | None:
    funnel_csv = pdir / "stage4_filter" / "funnel_attrition.csv"
    top_csv = pdir / "stage4_filter" / "top_candidates.csv"
    cons_csv = pdir / "stage5_redock" / "consensus_docking.csv"
    if not funnel_csv.is_file() and not top_csv.is_file():
        return None

    funnel_df = pd.read_csv(funnel_csv) if funnel_csv.is_file() else pd.DataFrame()
    cand_df = pd.read_csv(top_csv) if top_csv.is_file() else pd.DataFrame()
    cons_df = pd.read_csv(cons_csv) if cons_csv.is_file() else pd.DataFrame()
    val = _safe_json(pdir / "stage1_target" / "stage1_validation.json")
    state = PipelineState.load(pdir)
    s4_art = state.get_stage(4).artifacts

    apply_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6))

    # Panel A: Horizontal Funnel Attrition
    ax = axes[0, 0]
    _panel_tag(ax, "A", x=-0.16, y=1.05)
    if not funnel_df.empty:
        labels = funnel_df["stage_label"].astype(str).tolist()[::-1]
        counts = funnel_df["surviving"].astype(int).tolist()[::-1]
        pcts = funnel_df["pct_of_initial"].astype(float).tolist()[::-1]
        y_pos = np.arange(len(labels))
        colors = plt.cm.GnBu(np.linspace(0.35, 0.85, len(labels)))
        bars = ax.barh(
            y_pos, counts, color=colors, edgecolor="#1e293b", linewidth=0.7, height=0.68
        )
        xmax = max(counts) if counts else 1
        ax.set_xlim(0, xmax * 1.28)
        for bar, cnt, pct in zip(bars, counts, pcts, strict=False):
            ax.text(
                bar.get_width() + xmax * 0.02,
                bar.get_y() + bar.get_height() / 2.0,
                f"{cnt:,} ({pct:.1f}%)",
                va="center",
                ha="left",
                fontsize=8.2,
                fontweight="semibold",
                color="#0f172a",
            )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.3)
        ax.set_xlabel("Surviving Molecules")
        ax.grid(True, axis="x", alpha=0.5)
    else:
        ax.text(0.5, 0.5, "Funnel attrition CSV unavailable", ha="center", va="center")
    ax.set_title("Stage 4 Virtual Screening Funnel")

    # Panel B: ChEMBL Novelty Distribution
    ax = axes[0, 1]
    _panel_tag(ax, "B", x=-0.12, y=1.05)
    sims = (
        cand_df["max_tanimoto_known"].dropna().to_numpy(dtype=float)
        if ("max_tanimoto_known" in cand_df.columns)
        else np.array([])
    )
    if len(sims) > 0:
        ax.axvspan(
            0.0, 0.45, color="#dcfce7", alpha=0.5, zorder=0, label="Novel zone (< 0.45)"
        )
        bins = np.linspace(0.0, 1.0, 21)
        ax.hist(
            sims,
            bins=bins,
            color=PALETTE["sky"],
            edgecolor="#0f172a",
            linewidth=0.7,
            alpha=0.85,
            zorder=2,
        )
        ax.axvline(
            0.45,
            color=PALETTE["crimson"],
            linestyle="--",
            lw=1.4,
            label="Novelty cutoff (0.45)",
            zorder=3,
        )
        n_nov = int(np.sum(sims < 0.45))
        nov_sum = _safe_json(pdir / "stage4_filter" / "stage4_novelty_summary.json")
        res_targets = (
            s4_art.get("resolved_chembl_targets") or nov_sum.get("resolved_targets") or []
        )
        raw_tid = str(
            s4_art.get("chembl_target_id") or nov_sum.get("chembl_target_id") or ""
        ).strip()
        tid_list = [
            str(t.get("chembl_id")).strip()
            for t in res_targets
            if isinstance(t, dict) and t.get("chembl_id")
        ]
        if not tid_list and raw_tid:
            tid_list = [x.strip() for x in re.split(r"[\s,;]+", raw_tid) if x.strip()]
        if len(tid_list) > 1:
            extra_n = len(tid_list) - 1
            tid_label = f"{tid_list[0]} (+{extra_n} target{'s' if extra_n > 1 else ''})"
        elif tid_list:
            tid_label = tid_list[0]
        else:
            tid_label = "ChEMBL"
        nov_pct = 100.0 * n_nov / len(sims)
        ax.text(
            0.97,
            0.94,
            f"Target: {tid_label}\nNovel (<0.45): {n_nov}/{len(sims)} "
            f"({nov_pct:.0f}%)\nMean MaxSim: {sims.mean():.2f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.3,
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": "#f8fafc",
                "edgecolor": "#cbd5e1",
            },
        )
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("Max ECFP4 Tanimoto Similarity to Known Actives")
        ax.set_ylabel("Candidate Count")
        ax.grid(True, axis="y", alpha=0.5)
        ax.legend(loc="lower right")
    else:
        ax.text(
            0.5,
            0.5,
            "Offline / ChEMBL novelty lookup skipped",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=9.5,
            style="italic",
            color="#64748b",
        )
        ax.axis("off")
    ax.set_title("Scaffold Novelty vs. Known Actives")

    # Panel C: Top Reaction Templates + AiZynthFinder Solve Badge
    ax = axes[1, 0]
    _panel_tag(ax, "C", x=-0.16, y=1.05)
    rxn_counts: Counter[str] = Counter()
    if "reactions" in cand_df.columns:
        for val_str in cand_df["reactions"].dropna().astype(str):
            for part in re.split(r"[;,→>]+", val_str):
                name = part.strip()
                if name and name.lower() != "nan":
                    rxn_counts[name] += 1
    if rxn_counts:
        top_rxns = rxn_counts.most_common(8)[::-1]

        def _short_rxn(raw: str, max_len: int = 31) -> str:
            return raw if len(raw) <= max_len else f"{raw[:15]}…{raw[-(max_len - 16) :]}"

        r_names = [_short_rxn(x[0]) for x in top_rxns]
        r_vals = [x[1] for x in top_rxns]
        y_p = np.arange(len(r_names))
        ax.barh(
            y_p, r_vals, color=PALETTE["teal"], edgecolor="#0f172a", lw=0.7, height=0.65
        )
        ax.set_yticks(y_p)
        ax.set_yticklabels(r_names, fontsize=8.2)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("Usage Count Across Nominated Hits")
        ax.grid(True, axis="x", alpha=0.5)
    else:
        ax.text(
            0.5,
            0.5,
            "No reaction templates recorded",
            ha="center",
            va="center",
            color="#64748b",
        )

    az_sum = s4_art.get("aizynth_summary") or {}
    if az_sum.get("evaluated"):
        az_s = az_sum["solved"]
        az_e = az_sum["evaluated"]
        az_p = az_sum["solve_rate_pct"]
        ax.text(
            0.97,
            0.08,
            f"AiZynthFinder Cross-Check\nSolved: {az_s}/{az_e} ({az_p:.1f}%)",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.3,
            fontweight="semibold",
            color="#065f46",
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": "#dcfce7",
                "edgecolor": PALETTE["emerald"],
                "lw": 1.1,
            },
        )
    ax.set_title("Synthetic Reaction Template Usage & Retrosynthesis")

    # Panel D: Canonical BOILED-Egg ADMET Plot (Daina & Zoete, ChemMedChem 2016)
    ax = axes[1, 1]
    _panel_tag(ax, "D", x=-0.12, y=1.05)
    ax.set_facecolor("#e2e8f0")

    # White (HIA / GI Absorption) & Yolk (BBB Permeation) ellipses
    hia_ell = mpatches.Ellipse(
        xy=(71.051, 2.292),
        width=142.081,
        height=8.740,
        angle=-1.031,
        facecolor="#ffffff",
        edgecolor="#64748b",
        linewidth=1.3,
        zorder=1,
        label="HIA / GI Absorption (White)",
    )
    bbb_ell = mpatches.Ellipse(
        xy=(38.117, 3.177),
        width=82.061,
        height=5.557,
        angle=-0.172,
        facecolor="#fef08a",
        edgecolor="#ca8a04",
        linewidth=1.3,
        zorder=2,
        label="BBB Permeation (Yolk)",
    )
    ax.add_patch(hia_ell)
    ax.add_patch(bbb_ell)

    if not cand_df.empty and {"tpsa", "clogp"}.issubset(cand_df.columns):
        ax.scatter(
            cand_df["tpsa"],
            cand_df["clogp"],
            s=42,
            color=PALETTE["teal"],
            edgecolor="#0f172a",
            linewidth=0.6,
            alpha=0.88,
            zorder=4,
            label="Stage 4 Candidates",
        )

    # Reference diamond
    ref_smi = str(val.get("ref_smiles") or "")
    ref_mol = Chem.MolFromSmiles(ref_smi) if ref_smi else None
    if ref_mol is not None:
        r_tpsa = float(rdMolDescriptors.CalcTPSA(ref_mol))
        r_logp = float(Crippen.MolLogP(ref_mol))
        ax.scatter(
            [r_tpsa],
            [r_logp],
            s=120,
            marker="D",
            color=PALETTE["emerald"],
            edgecolor="#0f172a",
            lw=1.1,
            zorder=5,
            label="Co-Crystal Reference",
        )

    # Top 3 Lead stars with non-overlapping annotations
    if not cons_df.empty:
        non_ref = (
            cons_df[~cons_df["is_reference"].astype(bool)]
            if "is_reference" in cons_df.columns
            else cons_df
        )
        top3 = non_ref.head(3)
        if {"tpsa", "clogp"}.issubset(top3.columns):
            pts_t3: list[tuple[float, float]] = []
            ids_t3: list[str] = []
            for _, row in top3.iterrows():
                if pd.notna(row["tpsa"]) and pd.notna(row["clogp"]):
                    pts_t3.append((float(row["tpsa"]), float(row["clogp"])))
                    ids_t3.append(str(row["mol_id"]))
            if pts_t3:
                ax.scatter(
                    [p[0] for p in pts_t3],
                    [p[1] for p in pts_t3],
                    s=175,
                    marker="*",
                    color=PALETTE["crimson"],
                    edgecolor="#0f172a",
                    lw=0.8,
                    zorder=6,
                    label="Top 3 Leads",
                )
                offs = _smart_label_offsets(pts_t3, 180.0, 10.5)
                for (px, py), mid, (ox, oy) in zip(pts_t3, ids_t3, offs, strict=False):
                    ax.annotate(
                        mid,
                        xy=(px, py),
                        xytext=(px + ox, py + oy),
                        fontsize=8.0,
                        fontweight="bold",
                        color="#0f172a",
                        bbox={
                            "boxstyle": "round,pad=0.18",
                            "facecolor": "#ffffff",
                            "edgecolor": PALETTE["crimson"],
                            "lw": 0.8,
                        },
                        arrowprops={"arrowstyle": "-", "color": "#475569", "lw": 0.75},
                        zorder=7,
                    )

    ax.set_xlim(-8, 175)
    ax.set_ylim(-3.2, 7.6)
    ax.set_xlabel("Topological Polar Surface Area — TPSA (Å²)")
    ax.set_ylabel("WLOGP")
    ax.set_title("BOILED-Egg ADMET Permeation Map")
    ax.grid(True, alpha=0.45, color="#cbd5e1")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=3,
        fontsize=7.6,
        columnspacing=0.9,
        frameon=True,
    )

    fig.tight_layout(h_pad=2.0)
    fig.subplots_adjust(bottom=0.14)
    files = _save_pub_figure(fig, fig_dir / "fig04_funnel_novelty_admet")
    return {
        "id": "fig04_funnel_novelty_admet",
        "number": 4,
        "title": "Virtual Screening Funnel, Novelty, Templates & BOILED-Egg ADMET",
        "caption": (
            "Stage 4 cheminformatics triage and ADMET profiling: (A) virtual screening "
            "funnel attrition counts and retention percentages, (B) ECFP4 Tanimoto "
            "novelty distribution against known ChEMBL actives (dashed cutoff = 0.45), "
            "(C) most frequent RxnFlow reaction templates with AiZynthFinder cross-check "
            "solve rate, and (D) canonical BOILED-Egg WLOGP vs. TPSA permeation map "
            "(white ellipse = high GI absorption; yellow yolk = BBB permeation)."
        ),
        "files": {k: _rel_to(v, fig_dir) for k, v in files.items()},
    }


# ---------------------------------------------------------------------------
# Figure 5: Stage 5 Consensus Re-Docking, Orthogonal Rescoring & Energy Funnel
# ---------------------------------------------------------------------------
def _make_fig05_consensus_docking(
    pdir: Path, fig_dir: Path, catalog: dict[str, Any]
) -> dict[str, Any] | None:
    cons_csv = pdir / "stage5_redock" / "consensus_docking.csv"
    if not cons_csv.is_file():
        return None
    df = pd.read_csv(cons_csv)
    if df.empty:
        return None

    # Reference + Top 10 candidates
    is_ref_col = (
        df["is_reference"].astype(bool)
        if "is_reference" in df.columns
        else pd.Series([False] * len(df))
    )
    ref_df = df[is_ref_col]
    hits_df = df[~is_ref_col].head(10)
    sub = pd.concat([ref_df, hits_df], ignore_index=True)

    prim_eid = normalize_engine_id(
        catalog.get("primary_engine")
        or (
            str(sub["primary_engine"].dropna().iloc[0])
            if "primary_engine" in sub.columns and sub["primary_engine"].notna().any()
            else "unidock_vina"
        )
    )
    prim_adapter = get_docking_engine(prim_eid)

    # Collect all active consensus scoring series dynamically
    # Each entry: (col_name, legend_lbl, short_2line_hdr, engine_key, color, neg, plants)
    candidate_series: list[tuple[str, str, str, str, str, bool, bool]] = [
        (
            "vina_kcal",
            "|Vina| (kcal/mol)",
            "Vina\n(kcal/mol)",
            "unidock_vina",
            PALETTE["navy"],
            True,
            False,
        ),
        (
            "vinardo_kcal",
            "|Vinardo| (kcal/mol)",
            "Vinardo\n(kcal/mol)",
            "unidock_vinardo",
            PALETTE["teal"],
            True,
            False,
        ),
        (
            "unidock_ad4_score",
            "|AD4| (kcal/mol)",
            "AD4\n(kcal/mol)",
            "unidock_ad4",
            PALETTE["sky"],
            True,
            False,
        ),
        (
            "plants_chemplp_score",
            "|PLANTS CHEMPLP|",
            "PLANTS\n(CHEMPLP)",
            "plants_chemplp",
            PALETTE["purple"],
            True,
            True,
        ),
        (
            "openeye_fred_score",
            "|FRED Chemgauss4|",
            "FRED\n(CG4)",
            "openeye_fred",
            PALETTE["crimson"],
            True,
            False,
        ),
        (
            "gnina_cnn_affinity",
            "GNINA CNNaffinity",
            "GNINA\n(CNNaff)",
            "gnina",
            PALETTE["amber"],
            False,
            False,
        ),
    ]
    active_series: list[tuple[str, str, str, str, str, bool, bool]] = [
        spec
        for spec in candidate_series
        if spec[0] in sub.columns and sub[spec[0]].notna().any()
    ]
    if (
        not active_series
        and "primary_score" in sub.columns
        and sub["primary_score"].notna().any()
    ):
        active_series = [
            (
                "primary_score",
                f"|{prim_adapter.short_label}|",
                f"{prim_adapter.short_label}\n({prim_adapter.score_unit})",
                prim_eid,
                PALETTE["navy"],
                True,
                prim_eid == "plants_chemplp",
            )
        ]

    apply_pub_style()
    use_heatmap = len(active_series) >= 4
    fig = plt.figure(figsize=(17.0, 6.5))
    gs = gridspec.GridSpec(
        1, 3, width_ratios=[1.42, 1.12, 1.05], wspace=0.48, figure=fig
    )

    # Panel A: Annotated Heatmap Matrix (4+ engines) or Grouped Bars (<=3 engines)
    ax = fig.add_subplot(gs[0])
    _panel_tag(ax, "A", x=-0.18, y=1.10)

    def _row_labels(frame: pd.DataFrame) -> list[str]:
        out_lbls: list[str] = []
        for _, r in frame.iterrows():
            pb_mark = (
                " ✓"
                if r.get("posebusters_pass") is True
                else (" ✗" if r.get("posebusters_pass") is False else "")
            )
            tag = (
                f"{r['mol_id']} (REF)"
                if bool(r.get("is_reference", False))
                else str(r["mol_id"])
            )
            out_lbls.append(f"{tag}{pb_mark}")
        return out_lbls

    use_normalized = False
    if use_heatmap:
        n_rows = len(sub)
        n_cols = len(active_series)
        raw_mat = np.full((n_rows, n_cols), np.nan, dtype=float)
        norm_mat = np.full((n_rows, n_cols), np.nan, dtype=float)
        prim_col_idx: int | None = None
        col_headers: list[str] = []

        for c_i, (col_name, _, hdr_2l, eng_key, _, negate, _) in enumerate(active_series):
            raw_arr = sub[col_name].to_numpy(dtype=float)
            mag_arr = np.where(
                np.isfinite(raw_arr), (-raw_arr if negate else raw_arr), np.nan
            )
            mag_arr = np.where(np.isfinite(mag_arr), np.maximum(mag_arr, 0.0), np.nan)
            pos_vals = mag_arr[np.isfinite(mag_arr) & (mag_arr > 0)]
            col_max = float(np.max(pos_vals)) if len(pos_vals) else 1.0
            raw_mat[:, c_i] = raw_arr
            norm_mat[:, c_i] = np.where(
                np.isfinite(mag_arr), 100.0 * mag_arr / max(col_max, 1e-6), np.nan
            )
            if eng_key == prim_eid:
                prim_col_idx = c_i
                col_headers.append(f"★ {hdr_2l}")
            else:
                col_headers.append(hdr_2l)

        cmap_hm = plt.get_cmap("YlGnBu").copy()
        cmap_hm.set_bad("#f1f5f9")
        im_hm = ax.imshow(
            norm_mat,
            cmap=cmap_hm,
            vmin=45.0,
            vmax=100.0,
            aspect="auto",
            interpolation="nearest",
        )
        # Crisp white cell separators
        ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
        ax.grid(which="minor", color="#ffffff", linestyle="-", linewidth=1.6)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.grid(which="major", visible=False)

        for r_i in range(n_rows):
            is_ref_r = bool(sub.iloc[r_i].get("is_reference", False))
            for c_i in range(n_cols):
                rv = raw_mat[r_i, c_i]
                nv = norm_mat[r_i, c_i]
                if np.isfinite(rv):
                    txt_col = "#ffffff" if (np.isfinite(nv) and nv >= 78.0) else "#0f172a"
                    ax.text(
                        c_i,
                        r_i,
                        f"{rv:.1f}",
                        ha="center",
                        va="center",
                        fontsize=7.6,
                        fontweight=(
                            "bold" if (c_i == prim_col_idx or is_ref_r) else "medium"
                        ),
                        color=txt_col,
                    )
                else:
                    ax.text(
                        c_i,
                        r_i,
                        "—",
                        ha="center",
                        va="center",
                        fontsize=7.5,
                        color="#94a3b8",
                    )

        # Subtle highlight frame around the active primary oracle column
        if prim_col_idx is not None:
            rect = mpatches.Rectangle(
                (prim_col_idx - 0.49, -0.49),
                0.98,
                n_rows - 0.02,
                fill=False,
                edgecolor=PALETTE["amber"],
                linewidth=2.0,
                zorder=5,
            )
            ax.add_patch(rect)

        ax.set_xticks(np.arange(n_cols))
        ax.set_xticklabels(col_headers, fontsize=7.5, ha="center")
        if prim_col_idx is not None:
            ax.get_xticklabels()[prim_col_idx].set_fontweight("bold")
            ax.get_xticklabels()[prim_col_idx].set_color("#0f172a")
        ax.set_yticks(np.arange(n_rows))
        ax.set_yticklabels(_row_labels(sub), fontsize=7.9)
        for sp in ("top", "right", "bottom", "left"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_color("#cbd5e1")
            ax.spines[sp].set_linewidth(0.8)
        ax.set_title("Multi-Engine Consensus & PoseBusters QC", pad=10)
        cb_hm = fig.colorbar(
            im_hm, ax=ax, orientation="horizontal", pad=0.17, fraction=0.048, aspect=26
        )
        cb_hm.set_label(
            "Relative Score (% of Best per Engine; raw scores shown; ★ = Primary)",
            fontsize=7.5,
        )
        cb_hm.ax.tick_params(labelsize=7.2)
    else:
        sub_rev = sub.iloc[::-1].reset_index(drop=True)
        y = np.arange(len(sub_rev))
        n_series = max(1, len(active_series))
        bh = min(0.28, 0.78 / n_series)
        offsets = np.linspace(
            -(n_series - 1) * bh / 2, (n_series - 1) * bh / 2, n_series
        )

        series_mags: list[np.ndarray] = []
        series_raws: list[np.ndarray] = []
        max_per_series: list[float] = []
        med_per_series: list[float] = []
        for col_name, _, _, _, _, negate, _ in active_series:
            raw_arr = sub_rev[col_name].to_numpy(dtype=float)
            mag_arr = np.where(
                np.isfinite(raw_arr), (-raw_arr if negate else raw_arr), 0.0
            )
            mag_arr = np.maximum(mag_arr, 0.0)
            series_raws.append(raw_arr)
            series_mags.append(mag_arr)
            pos_vals = mag_arr[mag_arr > 0]
            max_per_series.append(float(np.max(pos_vals)) if len(pos_vals) else 1.0)
            med_per_series.append(float(np.median(pos_vals)) if len(pos_vals) else 1.0)

        has_plants = any(spec[6] for spec in active_series)
        scale_ratio = (
            max(max_per_series) / max(min(med_per_series), 1e-3)
            if len(max_per_series) > 1
            else 1.0
        )
        use_normalized = len(active_series) > 1 and (has_plants or scale_ratio > 2.5)

        for s_i, (_col_name, lbl, _, _, col_hex, _, _) in enumerate(active_series):
            mag_arr = series_mags[s_i]
            raw_arr = series_raws[s_i]
            denom = max(max_per_series[s_i], 1e-6)
            bar_vals = (100.0 * mag_arr / denom) if use_normalized else mag_arr
            ax.barh(
                y + offsets[s_i],
                bar_vals,
                height=bh,
                color=col_hex,
                label=lbl,
            )
            if use_normalized:
                for row_j, (bv, rv) in enumerate(zip(bar_vals, raw_arr, strict=False)):
                    if np.isfinite(rv):
                        ax.text(
                            bv + 1.4,
                            y[row_j] + offsets[s_i],
                            f"{rv:.1f}",
                            va="center",
                            ha="left",
                            fontsize=6.8,
                            color="#1e293b",
                        )

        ax.set_yticks(y)
        ax.set_yticklabels(_row_labels(sub_rev), fontsize=8.0)
        if use_normalized:
            ax.set_xlim(0.0, 124.0)
            ax.set_xlabel("Relative Score (% of Best per Engine; raw scores labeled)")
        else:
            ax.set_xlabel("Favorable Score Magnitude (Higher = Stronger)")
        ax.set_title("Multi-Engine Consensus & PoseBusters QC", pad=10)
        ax.grid(True, axis="x", alpha=0.5)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.48, -0.17),
            ncol=min(3, len(active_series)),
            fontsize=7.3,
            columnspacing=0.8,
            handlelength=1.3,
            frameon=True,
        )

    # Panel B: Quadrant scatter (Primary Engine vs. GNINA CNNscore or Orthogonal Engine)
    ax = fig.add_subplot(gs[1])
    _panel_tag(ax, "B", x=-0.16, y=1.10)
    prim_col = (
        "primary_score"
        if ("primary_score" in sub.columns and sub["primary_score"].notna().any())
        else (
            "vina_kcal"
            if "vina_kcal" in sub.columns and sub["vina_kcal"].notna().any()
            else active_series[0][0]
        )
    )
    orth_candidates = [
        ("gnina_cnn_score", "GNINA CNNscore (Higher = Better)"),
        ("vinardo_kcal", "Vinardo Score (kcal/mol)"),
        ("unidock_ad4_score", "Uni-Dock AD4 Score (kcal/mol)"),
        ("openeye_fred_score", "OpenEye FRED Chemgauss4 Score"),
        ("plants_chemplp_score", "PLANTS CHEMPLP Score"),
        ("vina_kcal", "Uni-Dock Vina Score (kcal/mol)"),
        ("vina_le", "Ligand Efficiency"),
    ]
    y_col, y_lbl = "vina_le", "Ligand Efficiency"
    for c_name, c_lbl in orth_candidates:
        if c_name != prim_col and c_name in sub.columns and sub[c_name].notna().any():
            y_col, y_lbl = c_name, c_lbl
            break

    valid_b = sub[sub[prim_col].notna() & sub[y_col].notna()].copy()
    if not valid_b.empty:
        rmsd_vals = (
            valid_b["vina_vinardo_rmsd_A"].fillna(3.0).to_numpy(dtype=float)
            if "vina_vinardo_rmsd_A" in valid_b.columns
            else np.full(len(valid_b), 2.0)
        )
        qed_sizes = (valid_b["qed"].fillna(0.6).to_numpy(dtype=float) * 180.0) + 45.0
        sc = ax.scatter(
            valid_b[prim_col],
            valid_b[y_col],
            s=qed_sizes,
            c=rmsd_vals,
            cmap="viridis_r",
            vmin=0.0,
            vmax=max(4.0, float(np.nanmax(rmsd_vals))),
            edgecolor="#0f172a",
            linewidth=0.8,
            alpha=0.9,
            zorder=4,
        )
        cb = fig.colorbar(sc, ax=ax, pad=0.03, fraction=0.046)
        cb.set_label("Pose Consensus RMSD (Å)", fontsize=8.0, labelpad=6)

        # Reference crosshairs
        ref_b = (
            valid_b[valid_b["is_reference"].astype(bool)]
            if "is_reference" in valid_b.columns
            else pd.DataFrame()
        )
        if not ref_b.empty:
            rx = float(ref_b.iloc[0][prim_col])
            ry = float(ref_b.iloc[0][y_col])
            ax.axvline(rx, color=PALETTE["emerald"], linestyle="--", lw=1.1, zorder=2)
            ax.axhline(ry, color=PALETTE["emerald"], linestyle="--", lw=1.1, zorder=2)
            ax.scatter(
                [rx],
                [ry],
                s=135,
                marker="D",
                color=PALETTE["emerald"],
                edgecolor="#0f172a",
                lw=1.1,
                zorder=6,
            )

        x_vals = valid_b[prim_col].to_numpy(dtype=float)
        x_min_v, x_max_v = float(np.min(x_vals)), float(np.max(x_vals))
        x_sp = max(x_max_v - x_min_v, 1.0)
        y_vals = valid_b[y_col].to_numpy(dtype=float)
        y_min_v, y_max_v = float(np.min(y_vals)), float(np.max(y_vals))
        y_sp = max(y_max_v - y_min_v, 0.2)
        x_lim_b = (x_max_v + 0.14 * x_sp, x_min_v - 0.16 * x_sp)
        y_lim_b = (y_min_v - 0.10 * y_sp, y_max_v + 0.18 * y_sp)
        ax.set_xlim(*x_lim_b)  # Inverted: right = stronger
        ax.set_ylim(*y_lim_b)

        # Label Top 3 Leads — repel from ALL scatter points, borders & colorbar
        top3_ids = set(hits_df.head(3)["mol_id"].astype(str).tolist())
        t3_b = valid_b[valid_b["mol_id"].astype(str).isin(top3_ids)]
        if not t3_b.empty:
            all_scatter_pts = [
                (float(r[prim_col]), float(r[y_col])) for _, r in valid_b.iterrows()
            ]
            pts = [(float(r[prim_col]), float(r[y_col])) for _, r in t3_b.iterrows()]
            offs = _smart_label_offsets(
                pts,
                x_sp,
                y_sp,
                avoid_points=all_scatter_pts,
                xlim=x_lim_b,
                ylim=y_lim_b,
            )
            for (px, py), mid, (ox, oy) in zip(
                pts, t3_b["mol_id"].astype(str), offs, strict=False
            ):
                ax.annotate(
                    mid,
                    xy=(px, py),
                    xytext=(px + ox, py + oy),
                    ha="center",
                    va="center",
                    fontsize=8.0,
                    fontweight="bold",
                    color="#0f172a",
                    bbox={
                        "boxstyle": "round,pad=0.16",
                        "facecolor": "#fffbeb",
                        "edgecolor": PALETTE["amber"],
                        "lw": 0.8,
                    },
                    arrowprops={"arrowstyle": "-", "color": "#475569", "lw": 0.75},
                    zorder=7,
                )
    prim_x_unit = f" ({prim_adapter.score_unit}, right = stronger)"
    ax.set_xlabel(f"{prim_adapter.display_name}{prim_x_unit}")
    ax.set_ylabel(y_lbl)
    ax.set_title("Orthogonal Rescoring Quadrant (Size = QED)", pad=10)
    ax.grid(True, alpha=0.5)

    # Panel C: Binding-Mode Energy Funnel (Modes 1–N for primary engine)
    ax = fig.add_subplot(gs[2])
    _panel_tag(ax, "C", x=-0.18, y=1.10)
    entries = {e["mol_id"]: e for e in catalog.get("entries", []) if e.get("mol_id")}
    plot_ids: list[tuple[str, bool]] = []
    if not ref_df.empty:
        plot_ids.append((str(ref_df.iloc[0]["mol_id"]), True))
    for mid in hits_df.head(3)["mol_id"].astype(str).tolist():
        plot_ids.append((mid, False))

    lead_c_i = 0
    for mid, is_r in plot_ids:
        entry = entries.get(mid, {})
        eng_modes = (entry.get("engine_modes") or {}).get(prim_eid)
        modes = eng_modes or entry.get("vina_modes") or []
        if not modes:
            continue
        mx = [int(m.get("mode_index", m.get("mode", i + 1))) for i, m in enumerate(modes)]
        my = [
            float(m["score"] if m.get("score") is not None else m["affinity_kcal"])
            for m in modes
            if (m.get("score") is not None or m.get("affinity_kcal") is not None)
        ]
        if len(my) != len(mx):
            continue
        col = PALETTE["emerald"] if is_r else _LEAD_COLORS[lead_c_i % len(_LEAD_COLORS)]
        if not is_r:
            lead_c_i += 1
        ax.plot(
            mx,
            my,
            marker="D" if is_r else "o",
            ms=5.0,
            lw=2.1 if is_r else 1.8,
            linestyle="--" if is_r else "-",
            color=col,
            label=f"{mid} (REF)" if is_r else mid,
        )
    ax.set_xlabel("Docked Pose Mode Rank")
    ax.set_ylabel(
        f"{prim_adapter.display_name} ({prim_adapter.score_unit})"
        if prim_adapter.is_kcal_energy
        else f"{prim_adapter.display_name} Score"
    )
    ax.set_title("Binding-Mode Energy Funnel", pad=10)
    ax.grid(True, alpha=0.5)
    ax.legend(loc="best", fontsize=7.8)

    fig.subplots_adjust(left=0.09, right=0.98, top=0.84, bottom=0.19)
    files = _save_pub_figure(fig, fig_dir / "fig05_consensus_docking")
    series_names_txt = ", ".join(s[1] for s in active_series)
    norm_note = (
        " Cells are shaded by column-normalized relative score (normalized to 0–100% "
        "of best per engine) with exact raw scores centered in every cell (★ denotes "
        "the active primary oracle)."
        if use_heatmap
        else (
            " Bars are normalized to 0–100% per engine to preserve readability across "
            "heterogeneous scoring scales, with exact raw scores annotated on every bar."
            if use_normalized
            else ""
        )
    )
    return {
        "id": "fig05_consensus_docking",
        "number": 5,
        "title": "Stage 5 Consensus Re-Docking, Orthogonal Rescoring & Mode Funnel",
        "caption": (
            f"Stage 5 high-precision re-docking and orthogonal rescoring benchmark: "
            f"(A) multi-engine comparison ({series_names_txt}) annotated with "
            f"PoseBusters pass status (✓).{norm_note} (B) orthogonal rescoring "
            f"quadrant ({prim_adapter.display_name} vs. {y_lbl}) sized by QED and "
            f"colored by pose consensus RMSD (emerald crosshairs = co-crystal "
            f"reference), and (C) {prim_adapter.display_name} binding-mode energy "
            f"funnels across docked poses for Top 3 leads vs. reference."
        ),
        "files": {k: _rel_to(v, fig_dir) for k, v in files.items()},
    }


# ---------------------------------------------------------------------------
# Figure 6: Binding-Pocket Residue × Ligand Interaction Heatmap
# ---------------------------------------------------------------------------
def _make_fig06_interaction_heatmap(
    fig_dir: Path, catalog: dict[str, Any]
) -> dict[str, Any] | None:
    entries = catalog.get("entries") or []
    if not entries:
        return None

    ref_entries = [e for e in entries if e.get("is_reference")]
    hit_entries = [e for e in entries if not e.get("is_reference")][:10]
    ordered = ref_entries + hit_entries
    if not ordered:
        return None

    ref_res_set = (
        set((ref_entries[0].get("interactions") or {}).keys()) if ref_entries else set()
    )
    all_res = sorted(
        {res for e in ordered for res in (e.get("interactions") or {}).keys()},
        key=lambda r: (
            int(re.search(r"\d+", r).group(0)) if re.search(r"\d+", r) else 99999,
            r,
        ),
    )
    if not all_res:
        return None

    # 0=None, 1=Hydrophobic, 2=HalogenBond, 3=PiStacking/PiCation, 4=SaltBridge, 5=HBond
    type_code = {
        "Hydrophobic": 1,
        "HalogenBond": 2,
        "PiStacking": 3,
        "PiCation": 3,
        "SaltBridge": 4,
        "HBond": 5,
    }
    mat = np.zeros((len(all_res), len(ordered)), dtype=int)
    multi = np.zeros((len(all_res), len(ordered)), dtype=bool)
    for col_i, e in enumerate(ordered):
        inter = e.get("interactions") or {}
        for row_i, res in enumerate(all_res):
            types = inter.get(res) or []
            if not types:
                continue
            codes = [type_code.get(t, 1) for t in types]
            mat[row_i, col_i] = max(codes)
            multi[row_i, col_i] = len(types) > 1

    apply_pub_style()
    fig_h = max(5.6, 0.34 * len(all_res) + 2.4)
    fig_w = max(8.2, 0.68 * len(ordered) + 2.6)
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = gridspec.GridSpec(
        2, 1, height_ratios=[1.0, max(2.8, len(all_res) * 0.24)], hspace=0.06, figure=fig
    )

    # Top bar chart: % Reference Contact Recovery
    ax_top = fig.add_subplot(gs[0])
    recs = [float(e.get("ref_interaction_recovery_pct") or 0.0) for e in ordered]
    bar_cols = [
        PALETTE["emerald"] if e.get("is_reference") else PALETTE["teal"] for e in ordered
    ]
    xs = np.arange(len(ordered))
    bars = ax_top.bar(xs, recs, color=bar_cols, edgecolor="#0f172a", lw=0.7, width=0.62)
    for b, rv in zip(bars, recs, strict=False):
        ax_top.text(
            b.get_x() + b.get_width() / 2.0,
            rv + 3.0,
            f"{rv:.0f}%",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="semibold",
            color="#0f172a",
        )
    ax_top.set_ylim(0, 118)
    ax_top.set_xlim(-0.5, len(ordered) - 0.5)
    ax_top.set_xticks([])
    ax_top.set_ylabel("Ref Recovery (%)")
    iback = _format_backend_name(catalog.get("interaction_backend", "PLIP"))
    ax_top.set_title(f"Binding-Pocket Protein–Ligand Interaction Fingerprint ({iback})")
    ax_top.grid(True, axis="y", alpha=0.45)

    # Bottom Heatmap
    ax_hm = fig.add_subplot(gs[1])
    cmap = ListedColormap(
        ["#f8fafc", "#94a3b8", "#0891b2", "#9333ea", "#ea580c", "#16a34a"]
    )
    ax_hm.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=5, interpolation="nearest")

    # Crisp cell gridlines + multi-contact '+' markers
    ax_hm.set_xticks(np.arange(-0.5, len(ordered), 1), minor=True)
    ax_hm.set_yticks(np.arange(-0.5, len(all_res), 1), minor=True)
    ax_hm.grid(which="minor", color="#ffffff", linestyle="-", linewidth=1.4)
    ax_hm.tick_params(which="minor", bottom=False, left=False)

    for r_i in range(len(all_res)):
        for c_i in range(len(ordered)):
            if multi[r_i, c_i]:
                ax_hm.text(
                    c_i,
                    r_i,
                    "+",
                    ha="center",
                    va="center",
                    color="#ffffff",
                    fontsize=9.5,
                    fontweight="bold",
                )

    x_labels = [
        f"{e['mol_id']}\n(REF)" if e.get("is_reference") else str(e["mol_id"])
        for e in ordered
    ]
    y_labels = [f"★ {r}" if r in ref_res_set else r for r in all_res]
    ax_hm.set_xticks(xs)
    ax_hm.set_xticklabels(x_labels, rotation=32, ha="right", fontsize=8.2)
    ax_hm.set_yticks(np.arange(len(all_res)))
    ax_hm.set_yticklabels(y_labels, fontsize=8.2)
    for sp in ax_hm.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#cbd5e1")

    legend_handles = [
        mpatches.Patch(facecolor="#16a34a", edgecolor="#334155", label="H-Bond"),
        mpatches.Patch(facecolor="#ea580c", edgecolor="#334155", label="Salt Bridge"),
        mpatches.Patch(facecolor="#9333ea", edgecolor="#334155", label="π-Stack / π-Cat"),
        mpatches.Patch(facecolor="#0891b2", edgecolor="#334155", label="Halogen Bond"),
        mpatches.Patch(facecolor="#94a3b8", edgecolor="#334155", label="Hydrophobic"),
        mpatches.Patch(
            facecolor="#f8fafc", edgecolor="#cbd5e1", label="No Contact (+ = Multi-Type)"
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=6,
        fontsize=7.6,
        frameon=True,
    )

    files = _save_pub_figure(fig, fig_dir / "fig06_interaction_heatmap")
    return {
        "id": "fig06_interaction_heatmap",
        "number": 6,
        "title": "Binding-Pocket Residue × Ligand Interaction Matrix",
        "caption": (
            f"Protein–ligand contact matrix profiled with {iback} across the "
            f"co-crystallized reference and Top {len(hit_entries)} candidates. "
            f"Top bars report percentage recovery of reference pocket contacts; "
            f"cells are color-coded by primary contact type ('+' indicates "
            f"multi-type interaction; ★ marks reference-engaged residues)."
        ),
        "files": {k: _rel_to(v, fig_dir) for k, v in files.items()},
    }


# ---------------------------------------------------------------------------
# Figure 7: Individual 2D Interaction Diagrams & 2x2 Publication Plate
# ---------------------------------------------------------------------------
def _resolve_entry_sdf(
    pdir: Path, entry: dict[str, Any], catalog: dict[str, Any]
) -> Path | None:
    mid = str(entry.get("mol_id") or "")
    if entry.get("is_reference"):
        ref_rel = catalog.get("ref_crystal_sdf")
        if ref_rel:
            p = (pdir / ref_rel) if not Path(ref_rel).is_absolute() else Path(ref_rel)
            if p.is_file():
                return p
    prim_eid = normalize_engine_id(
        entry.get("primary_engine") or catalog.get("primary_engine") or "unidock_vina"
    )
    cand_dirs = []
    if prim_eid == "unidock_vina":
        cand_dirs.append(pdir / "stage5_redock" / "poses_vina" / f"{mid}.sdf")
    elif prim_eid == "unidock_vinardo":
        cand_dirs.append(pdir / "stage5_redock" / "poses_vinardo" / f"{mid}.sdf")
    else:
        cand_dirs.append(pdir / "stage5_redock" / f"poses_{prim_eid}" / f"{mid}.sdf")
    cand_dirs.append(pdir / "stage5_redock" / "poses_vina" / f"{mid}.sdf")
    for p in cand_dirs:
        if p.is_file():
            return p
    return None


def _entry_subtitle(entry: dict[str, Any], catalog: dict[str, Any] | None = None) -> str:
    prim_eid = normalize_engine_id(
        entry.get("primary_engine")
        or ((catalog or {}).get("primary_engine"))
        or "unidock_vina"
    )
    prim_adapter = get_docking_engine(prim_eid)
    unit_sfx = " kcal/mol" if prim_adapter.is_kcal_energy else ""
    parts = []
    p_sc = entry.get("primary_score")
    if p_sc is not None:
        parts.append(f"{prim_adapter.short_label}: {float(p_sc):.2f}{unit_sfx}")
    elif entry.get("vina_kcal") is not None:
        parts.append(f"Vina: {float(entry['vina_kcal']):.2f} kcal/mol")
    if entry.get("gnina_cnn_affinity") is not None:
        parts.append(f"CNNaff: {float(entry['gnina_cnn_affinity']):.2f}")
    if entry.get("ref_interaction_recovery_pct") is not None:
        parts.append(f"Ref Rec: {float(entry['ref_interaction_recovery_pct']):.1f}%")
    return " | ".join(parts)


def _make_fig07_2d_interactions(
    pdir: Path, fig_dir: Path, catalog: dict[str, Any]
) -> tuple[dict[str, Any] | None, dict[str, dict[str, str]]]:
    entries = catalog.get("entries") or []
    if not entries:
        return None, {}

    i2d_dir = fig_dir / "interactions_2d"
    i2d_dir.mkdir(parents=True, exist_ok=True)
    per_mol_files: dict[str, dict[str, str]] = {}

    for entry in entries:
        mid = str(entry.get("mol_id") or "")
        sdf = _resolve_entry_sdf(pdir, entry, catalog)
        if not mid or sdf is None:
            continue
        role = (
            "Co-Crystal Reference"
            if entry.get("is_reference")
            else f"Rank #{entry.get('consensus_rank', '—')}"
        )
        title = f"{mid} ({role})"
        subtitle = _entry_subtitle(entry, catalog)
        try:
            out_files = render_2d_interaction_diagram(
                sdf,
                entry.get("interactions_3d") or [],
                i2d_dir / f"{mid}_2d_interactions",
                title=title,
                subtitle=subtitle,
                dpi=600,
            )
            per_mol_files[mid] = {k: _rel_to(v, fig_dir) for k, v in out_files.items()}
        except Exception as exc:
            logger.warning("2D interaction diagram failed for %s: %s", mid, exc)

    # 2x2 Publication Plate: Panel A = Reference, Panels B-D = Top 3 Leads
    ref_e = [e for e in entries if e.get("is_reference")][:1]
    top3_e = [e for e in entries if not e.get("is_reference")][:3]
    plate_entries = ref_e + top3_e
    panel_specs = []
    for e in plate_entries:
        sdf = _resolve_entry_sdf(pdir, e, catalog)
        if sdf is None:
            continue
        role = (
            "Co-Crystal Reference"
            if e.get("is_reference")
            else f"Lead — Rank #{e.get('consensus_rank', '—')}"
        )
        panel_specs.append(
            {
                "ligand_sdf": str(sdf),
                "interactions_3d": e.get("interactions_3d") or [],
                "title": f"{e['mol_id']} ({role})",
                "subtitle": _entry_subtitle(e, catalog),
            }
        )

    if not panel_specs:
        return None, per_mol_files

    plate_files = render_2d_interactions_plate(
        panel_specs, fig_dir / "fig07_2d_interactions_plate", dpi=350
    )
    meta = {
        "id": "fig07_2d_interactions_plate",
        "number": 7,
        "title": "2D Protein–Ligand Interaction Maps (Reference vs. Top 3 Leads)",
        "caption": (
            "Two-dimensional protein–ligand interaction diagrams generated from exact "
            "3D binding-pocket coordinates for (A) the co-crystallized reference ligand "
            "and (B–D) the Top 3 consensus leads. Residue pills are tinted by amino-acid "
            "physicochemical class; gold double-borders with ★ denote residues shared "
            "with the reference complex; dashed lines denote H-bonds (green), salt "
            "bridges (orange), π-interactions (purple), halogen bonds (cyan), and "
            "peripheral hydrophobic contacts (slate)."
        ),
        "files": {k: _rel_to(v, fig_dir) for k, v in plate_files.items()},
    }
    return meta, per_mol_files


# ---------------------------------------------------------------------------
# Figure 8: Top 3 Synthesis Routes Publication Plate
# ---------------------------------------------------------------------------
def _make_fig08_synthesis_routes(
    pdir: Path, fig_dir: Path, catalog: dict[str, Any]
) -> dict[str, Any] | None:
    entries = [e for e in (catalog.get("entries") or []) if not e.get("is_reference")][:3]
    specs = _safe_json(pdir / "stage2_env" / "chemical_space_specs.json")
    template_set = str(specs.get("template_set") or "explore")

    # Load full trajectories so we can refresh clean detagged routes & title-free crops
    top_jsonl = pdir / "stage4_filter" / "top_candidates.jsonl"
    cand_by_id: dict[str, dict[str, Any]] = {}
    if top_jsonl.is_file():
        for ln in top_jsonl.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
                if rec.get("mol_id"):
                    cand_by_id[str(rec["mol_id"])] = rec
            except Exception:
                continue

    routes_dir = pdir / "stage4_filter" / "routes"
    # Refresh all nominated Stage 4 routes on disk so any legacy 3* intermediates vanish
    for mid_all, rec_all in cand_by_id.items():
        if rec_all.get("route_info") and rec_all.get("canon_smiles"):
            try:
                render_synthesis_route_diagram(
                    mol_id=mid_all,
                    final_smiles=str(rec_all["canon_smiles"]),
                    route_info=rec_all["route_info"],
                    out_dir=routes_dir,
                    template_set=template_set,
                    show_suptitle=True,
                )
            except Exception as exc:
                logger.debug("Route refresh skipped for %s: %s", mid_all, exc)

    panels: list[tuple[dict[str, Any], np.ndarray]] = []
    with tempfile.TemporaryDirectory(prefix="rxn_fig08_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        for e in entries:
            mid = str(e.get("mol_id") or "")
            rec = cand_by_id.get(mid)
            img_path: Path | None = None
            if rec and rec.get("route_info") and rec.get("canon_smiles"):
                try:
                    crop_png, _ = render_synthesis_route_diagram(
                        mol_id=mid,
                        final_smiles=str(rec["canon_smiles"]),
                        route_info=rec["route_info"],
                        out_dir=tmp_path,
                        template_set=template_set,
                        show_suptitle=False,
                        out_stem=tmp_path / f"{mid}_clean",
                    )
                    img_path = crop_png
                except Exception:
                    img_path = None
            if img_path is None:
                fallback = routes_dir / f"{mid}_route.png"
                if fallback.is_file():
                    img_path = fallback
            if img_path is not None and img_path.is_file():
                panels.append((e, np.asarray(Image.open(img_path).convert("RGB"))))

    if not panels:
        return None

    apply_pub_style()
    n = len(panels)
    fig, axes = plt.subplots(n, 1, figsize=(11.5, 3.15 * n + 0.35), facecolor="#ffffff")
    ax_list = list(np.atleast_1d(axes).ravel())
    letters = ["A", "B", "C", "D"]

    for idx, (ax, (entry, img_arr)) in enumerate(zip(ax_list, panels, strict=False)):
        ax.imshow(img_arr)
        ax.axis("off")

        mid = entry["mol_id"]
        az = entry.get("aizynth_solved")
        az_steps = entry.get("aizynth_steps")
        if az is True:
            az_txt = (
                f"AiZynth: SOLVED ({_plural(az_steps, 'step')})"
                if (
                    az_steps is not None
                    and not (isinstance(az_steps, float) and math.isnan(az_steps))
                )
                else "AiZynth: SOLVED"
            )
        elif az is False:
            az_txt = "AiZynth: Unsolved"
        else:
            az_txt = ""

        rxns = str(entry.get("reactions") or "N/A")
        bbs = str(entry.get("building_block_ids") or "N/A")
        prim_eid_f8 = normalize_engine_id(
            entry.get("primary_engine")
            or catalog.get("primary_engine")
            or "unidock_vina"
        )
        prim_ad_f8 = get_docking_engine(prim_eid_f8)
        unit_f8 = " kcal/mol" if prim_ad_f8.is_kcal_energy else ""
        sc_v = (
            entry.get("primary_score")
            if entry.get("primary_score") is not None
            else entry.get("vina_kcal")
        )
        sc_txt = f"{float(sc_v):.2f}" if sc_v is not None else "—"
        qed_v = entry.get("qed")
        qed_txt = f"{float(qed_v):.3f}" if qed_v is not None else "—"
        r_steps = entry.get("route_steps")
        step_txt = (
            _plural(r_steps, "step")
            if (
                r_steps is not None
                and not (isinstance(r_steps, float) and math.isnan(r_steps))
            )
            else "N/A"
        )
        header = (
            f"{letters[idx]}.  Rank #{entry.get('consensus_rank', idx + 1)} — {mid}  |  "
            f"{prim_ad_f8.short_label}: {sc_txt}{unit_f8}  |  QED: {qed_txt}"
            + (f"  |  {az_txt}" if az_txt else "")
        )
        sub = f"Reactions ({step_txt}): {rxns}   •   Building Blocks: {bbs}"
        ax.set_title(
            f"{header}\n{sub}",
            fontsize=9.2,
            fontweight="bold",
            loc="left",
            color="#0f172a",
            pad=5,
        )
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#cbd5e1")
            sp.set_linewidth(0.8)

    fig.tight_layout(h_pad=1.2)
    files = _save_pub_figure(fig, fig_dir / "fig08_synthesis_routes_plate")
    return {
        "id": "fig08_synthesis_routes_plate",
        "number": 8,
        "title": "Synthesizable Pathways for Nominated Top 3 Leads",
        "caption": (
            "Multi-step RxnFlow v2 synthesis pathways for the Top 3 consensus leads "
            "(Panels A–C), annotated with building-block catalog identifiers, reaction "
            "templates, docking affinities, QED scores, and independent AiZynthFinder "
            "retrosynthesis verification status."
        ),
        "files": {k: _rel_to(v, fig_dir) for k, v in files.items()},
    }


# ---------------------------------------------------------------------------
# Optional Headless 3D PyMOL Snapshots (45 s timeout PER molecule)
# ---------------------------------------------------------------------------
def render_pymol_3d_snapshots(
    project_dir: str | Path,
    *,
    per_molecule_timeout_s: int = 45,
) -> dict[str, Any]:
    """Render white-background 1200x900 (300 DPI) 3D PyMOL snapshots per top lead."""
    pdir = Path(project_dir).resolve()
    pymol_bin = shutil.which("pymol")
    if not pymol_bin:
        return {"rendered": [], "skipped": [], "error": "PyMOL binary not found on PATH."}

    cat_path = ensure_pose_catalog(pdir)
    catalog = json.loads(cat_path.read_text(encoding="utf-8"))
    rec_pdb = pdir / "stage1_target" / "receptor_clean.pdb"
    ref_sdf = pdir / "stage1_target" / "ref_ligand_crystal.sdf"
    if not rec_pdb.is_file():
        return {"rendered": [], "skipped": [], "error": "receptor_clean.pdb not found."}

    out_dir = pdir / "stage5_redock" / "figures" / "poses_3d"
    out_dir.mkdir(parents=True, exist_ok=True)

    entries = catalog.get("entries") or []
    targets = [e for e in entries if e.get("is_reference")][:1] + [
        e for e in entries if not e.get("is_reference")
    ][:3]

    rendered: list[str] = []
    skipped: list[dict[str, str]] = []

    for e in targets:
        mid = str(e.get("mol_id") or "")
        lig_sdf = _resolve_entry_sdf(pdir, e, catalog)
        if not mid or lig_sdf is None or not lig_sdf.is_file():
            continue
        out_png = out_dir / f"{mid}_3d.png"
        is_ref = bool(e.get("is_reference"))
        lig_col = "forest" if is_ref else "cyan"

        pml_lines = [
            "reinitialize",
            "bg_color white",
            "set ray_opaque_background, on",
            "set antialias, 2",
            "set ray_shadows, 0",
            "set stick_radius, 0.16",
            "set cartoon_transparency, 0.20",
            f"load {rec_pdb}, receptor",
            "hide everything, receptor",
            "show cartoon, receptor",
            "color gray85, receptor",
            f"load {lig_sdf}, ligand",
            "show sticks, ligand",
            "util.cbac ligand",
            f"color {lig_col}, ligand and elem C",
            "select pocket, byres (receptor within 5.0 of ligand)",
            "show sticks, pocket and not hydro",
            "color gray65, pocket and elem C",
            "distance hbonds, ligand, receptor, mode=2, cutoff=3.5",
            "color yelloworange, hbonds",
            "hide labels, hbonds",
        ]
        if not is_ref and ref_sdf.is_file():
            pml_lines.extend(
                [
                    f"load {ref_sdf}, crystal_ref",
                    "show sticks, crystal_ref",
                    "color palegreen, crystal_ref and elem C",
                    "set stick_transparency, 0.45, crystal_ref",
                ]
            )
        pml_lines.extend(
            [
                "zoom ligand, 6.5",
                "ray 1200, 900",
                f"png {out_png}, width=1200, height=900, dpi=300, ray=1",
                "quit",
            ]
        )

        with tempfile.NamedTemporaryFile("w", suffix=".pml", delete=False) as tf:
            tf.write("\n".join(pml_lines) + "\n")
            pml_tmp = Path(tf.name)
        try:
            proc = subprocess.run(
                [pymol_bin, "-cq", str(pml_tmp)],
                capture_output=True,
                text=True,
                timeout=per_molecule_timeout_s,
                check=False,
            )
            if (
                proc.returncode == 0
                and out_png.is_file()
                and out_png.stat().st_size > 1000
            ):
                rendered.append(str(out_png))
            else:
                reason = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[
                    :180
                ]
                skipped.append({"mol_id": mid, "reason": reason})
        except subprocess.TimeoutExpired:
            skipped.append(
                {"mol_id": mid, "reason": f"Exceeded {per_molecule_timeout_s}s timeout"}
            )
        except Exception as exc:
            skipped.append({"mol_id": mid, "reason": str(exc)})
        finally:
            pml_tmp.unlink(missing_ok=True)

    return {"rendered": rendered, "skipped": skipped, "error": None}


# ---------------------------------------------------------------------------
# Master Suite Orchestrator & ZIP Bundle Exporter
# ---------------------------------------------------------------------------
def export_figures_zip(project_dir: str | Path) -> Path:
    """Package all PNG + SVG + PDF figures and manifest into ``figures_bundle.zip``."""
    pdir = Path(project_dir).resolve()
    fig_dir = pdir / "stage5_redock" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    zip_path = fig_dir / "figures_bundle.zip"

    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(fig_dir.rglob("*")):
            if not f.is_file() or f.name == "figures_bundle.zip":
                continue
            if f.suffix.lower() in (".png", ".svg", ".pdf", ".json"):
                zf.write(f, arcname=str(f.relative_to(fig_dir)))
    return zip_path


def generate_publication_figures(
    project_dir: str | Path,
    *,
    render_pymol: bool = False,
) -> dict[str, Any]:
    """Generate full Fig 1–Fig 8 publication suite, manifest JSON, and ZIP bundle."""
    pdir = Path(project_dir).resolve()
    fig_dir = pdir / "stage5_redock" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    catalog: dict[str, Any] = {}
    try:
        cat_path = ensure_pose_catalog(pdir)
        catalog = json.loads(cat_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        catalog = {}

    cfg_path = pdir / "run_config.yaml"
    pdb_id = ""
    if cfg_path.is_file():
        try:
            pdb_id = StudioConfig.load_yaml(cfg_path).stage1.pdb_id
        except Exception:
            pass

    figures_list: list[dict[str, Any]] = []
    interactions_2d_map: dict[str, dict[str, str]] = {}

    for maker in (
        lambda: _make_fig01_target_validation(pdir, fig_dir),
        lambda: _make_fig02_convergence(pdir, fig_dir),
        lambda: _make_fig03_chemical_space(pdir, fig_dir),
        lambda: _make_fig04_funnel_novelty_admet(pdir, fig_dir),
        lambda: _make_fig05_consensus_docking(pdir, fig_dir, catalog),
        lambda: _make_fig06_interaction_heatmap(fig_dir, catalog),
    ):
        try:
            item = maker()
            if item is not None:
                figures_list.append(item)
        except Exception as exc:
            logger.warning("Figure generation step skipped due to error: %s", exc)

    try:
        fig07, interactions_2d_map = _make_fig07_2d_interactions(pdir, fig_dir, catalog)
        if fig07 is not None:
            figures_list.append(fig07)
    except Exception as exc:
        logger.warning("Fig 7 (2D interactions) generation failed: %s", exc)

    try:
        fig08 = _make_fig08_synthesis_routes(pdir, fig_dir, catalog)
        if fig08 is not None:
            figures_list.append(fig08)
    except Exception as exc:
        logger.warning("Fig 8 (synthesis routes plate) generation failed: %s", exc)

    pymol_result: dict[str, Any] = {"rendered": [], "skipped": [], "error": None}
    if render_pymol:
        pymol_result = render_pymol_3d_snapshots(pdir)

    manifest = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "project_dir": str(pdir),
        "pdb_id": pdb_id or catalog.get("pdb_id", ""),
        "figures_dir": str(fig_dir),
        "figures": figures_list,
        "interactions_2d": interactions_2d_map,
        "pymol_snapshots": {
            "rendered": [_rel_to(p, fig_dir) for p in pymol_result["rendered"]],
            "skipped": pymol_result["skipped"],
            "error": pymol_result["error"],
        },
    }
    manifest_path = fig_dir / "figures_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    zip_path = export_figures_zip(pdir)
    manifest["bundle_zip"] = str(zip_path)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
