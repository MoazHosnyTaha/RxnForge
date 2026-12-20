"""Native publication-grade 2D protein–ligand interaction diagram engine.

Renders LigPlot+ / Discovery Studio style 2D interaction maps directly using
RDKit + Matplotlib (vector SVG/PDF and 600 DPI PNG) with zero external
dependencies. Maps exact PLIP/RDKit 3D contact coordinates back to ligand
atoms or aromatic ring centroids and uses iterative bounding-box repulsion
for collision-free residue placement.
"""

from __future__ import annotations

import logging
import math
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from rdkit import Chem
from rdkit.Chem import AllChem, rdDepictor

logger = logging.getLogger(__name__)

# Priority order: polar / electrostatic / pi / halogen contacts outrank hydrophobic
_INTERACTION_PRIORITY: dict[str, int] = {
    "HBond": 0,
    "SaltBridge": 1,
    "PiStacking": 2,
    "PiCation": 3,
    "HalogenBond": 4,
    "Hydrophobic": 5,
}

# High-contrast publication palette on crisp white background
INTERACTION_STYLE: dict[str, dict[str, Any]] = {
    "HBond": {
        "color": "#16a34a",
        "ls": (0, (4.5, 2.8)),
        "lw": 2.0,
        "label": "H-Bond",
        "show_dist": True,
    },
    "SaltBridge": {
        "color": "#ea580c",
        "ls": (0, (5.0, 2.2)),
        "lw": 2.1,
        "label": "Salt Bridge",
        "show_dist": True,
    },
    "PiStacking": {
        "color": "#9333ea",
        "ls": (0, (3.5, 2.4)),
        "lw": 1.9,
        "label": "π-Stacking",
        "show_dist": True,
    },
    "PiCation": {
        "color": "#7c3aed",
        "ls": (0, (3.5, 2.4)),
        "lw": 1.9,
        "label": "π-Cation",
        "show_dist": True,
    },
    "HalogenBond": {
        "color": "#0891b2",
        "ls": (0, (4.0, 2.4)),
        "lw": 1.9,
        "label": "Halogen Bond",
        "show_dist": True,
    },
    "Hydrophobic": {
        "color": "#94a3b8",
        "ls": (0, (2.0, 2.6)),
        "lw": 1.15,
        "label": "Hydrophobic",
        "show_dist": False,
    },
}

# Amino-acid physicochemical classes -> (facecolor, edgecolor, textcolor)
_AA_CLASS_STYLE: dict[str, tuple[str, str, str]] = {
    "hydrophobic": ("#f1f5f9", "#64748b", "#334155"),
    "aromatic": ("#f3e8ff", "#9333ea", "#581c87"),
    "polar": ("#ccfbf1", "#0d9488", "#115e59"),
    "acidic": ("#fee2e2", "#dc2626", "#991b1b"),
    "basic": ("#dbeafe", "#2563eb", "#1e40af"),
}

_AA_TO_CLASS: dict[str, str] = {
    "ALA": "hydrophobic",
    "VAL": "hydrophobic",
    "ILE": "hydrophobic",
    "LEU": "hydrophobic",
    "MET": "hydrophobic",
    "PRO": "hydrophobic",
    "GLY": "hydrophobic",
    "PHE": "aromatic",
    "TYR": "aromatic",
    "TRP": "aromatic",
    "SER": "polar",
    "THR": "polar",
    "ASN": "polar",
    "GLN": "polar",
    "CYS": "polar",
    "HIS": "polar",
    "HID": "polar",
    "HIE": "polar",
    "HIP": "basic",
    "ASP": "acidic",
    "GLU": "acidic",
    "LYS": "basic",
    "ARG": "basic",
}

_ATOM_COLORS: dict[int, str] = {
    6: "#1e293b",  # C
    7: "#2563eb",  # N
    8: "#dc2626",  # O
    9: "#16a34a",  # F
    15: "#ea580c",  # P
    16: "#ca8a04",  # S
    17: "#15803d",  # Cl
    35: "#991b1b",  # Br
    53: "#7c3aed",  # I
}

_SHARED_GOLD = "#d97706"


@dataclass
class MappedResidueContact:
    """Single deduplicated residue pill anchored to its highest-priority contact."""

    residue: str
    resname: str
    aa_class: str
    primary_type: str
    secondary_types: list[str] = field(default_factory=list)
    distance_angstrom: float | None = None
    shared_with_ref: bool = False
    anchor_kind: str = "atom"  # "atom" | "ring" | "group"
    anchor_atoms: list[int] = field(default_factory=list)
    anchor_xy: tuple[float, float] = (0.0, 0.0)
    pill_xy: tuple[float, float] = (0.0, 0.0)
    pill_w: float = 0.72
    pill_h: float = 0.28


def _parse_resname(residue_key: str) -> str:
    m = re.match(r"^([A-Za-z]{2,4})", str(residue_key or "").strip())
    return m.group(1).upper() if m else "UNK"


def _format_residue_label(residue_key: str, shared: bool, secondary: list[str]) -> str:
    clean = str(residue_key or "").strip()
    # Keep chain suffix only if not default ".A" to keep pills super crisp
    if clean.endswith(".A"):
        clean = clean[:-2]
    prefix = "★ " if shared else ""
    if secondary:
        short_map = {
            "HBond": "HB",
            "SaltBridge": "SB",
            "PiStacking": "π",
            "PiCation": "π+",
            "HalogenBond": "XB",
            "Hydrophobic": "Hy",
        }
        tags = ",".join(short_map.get(t, t[:2]) for t in secondary[:2])
        return f"{prefix}{clean} ({tags})"
    return f"{prefix}{clean}"


def _prepare_clean_2d_mol(mol_3d: Chem.Mol) -> tuple[Chem.Mol, np.ndarray]:
    """Build clean, undistorted heavy-atom 2D coordinates normalized to [-1, 1]."""
    mol_noh = Chem.RemoveHs(Chem.Mol(mol_3d))
    try:
        Chem.SanitizeMol(mol_noh)
    except Exception:
        pass

    mol_2d = Chem.Mol(mol_noh)
    use_3d_match = False

    if mol_noh.GetNumConformers() > 0 and mol_noh.GetNumBonds() > 0:
        try:
            trial = Chem.Mol(mol_noh)
            AllChem.GenerateDepictionMatching3DStructure(trial, mol_noh)
            conf = trial.GetConformer(0)
            pts = np.array(
                [
                    [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y]
                    for i in range(trial.GetNumAtoms())
                ],
                dtype=float,
            )
            blens = [
                float(np.linalg.norm(pts[b.GetBeginAtomIdx()] - pts[b.GetEndAtomIdx()]))
                for b in trial.GetBonds()
            ]
            med = float(np.median(blens)) if blens else 1.5
            if med > 1e-4:
                ratios = [bl / med for bl in blens]
                bonds_ok = min(ratios) >= 0.65 and max(ratios) <= 1.45
                # Check non-bonded heavy-atom clearance
                n_at = len(pts)
                bonded = {
                    (
                        min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
                        max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
                    )
                    for b in trial.GetBonds()
                }
                min_nb = 999.0
                for i in range(n_at):
                    for j in range(i + 1, n_at):
                        if (i, j) not in bonded:
                            d = float(np.linalg.norm(pts[i] - pts[j]))
                            if d < min_nb:
                                min_nb = d
                if bonds_ok and min_nb >= 0.45 * med:
                    mol_2d = trial
                    use_3d_match = True
        except Exception:
            use_3d_match = False

    if not use_3d_match:
        mol_2d.RemoveAllConformers()
        rdDepictor.SetPreferCoordGen(True)
        rdDepictor.Compute2DCoords(mol_2d, canonOrient=True)

    try:
        Chem.Kekulize(mol_2d, clearAromaticFlags=False)
    except Exception:
        pass

    conf2d = mol_2d.GetConformer(0)
    coords = np.array(
        [
            [conf2d.GetAtomPosition(i).x, conf2d.GetAtomPosition(i).y]
            for i in range(mol_2d.GetNumAtoms())
        ],
        dtype=float,
    )
    if len(coords) == 0:
        return mol_2d, np.zeros((0, 2), dtype=float)

    center = 0.5 * (coords.min(axis=0) + coords.max(axis=0))
    coords -= center
    half_span = float(np.max(np.abs(coords)))
    scale = 1.0 / max(half_span, 1e-3)
    coords *= scale
    return mol_2d, coords


def map_contacts_to_ligand_2d(
    mol_3d: Chem.Mol,
    mol_2d: Chem.Mol,
    coords_2d: np.ndarray,
    interactions_3d: list[dict[str, Any]],
) -> list[MappedResidueContact]:
    """Map 3D contact coordinates to ligand 2D atom/ring anchors, 1 pill per residue."""
    mol_noh = Chem.RemoveHs(Chem.Mol(mol_3d))
    n_heavy = mol_noh.GetNumAtoms()
    if n_heavy == 0 or mol_noh.GetNumConformers() == 0 or not interactions_3d:
        return []

    conf3d = mol_noh.GetConformer(0)
    xyz_3d = np.array(
        [
            [
                conf3d.GetAtomPosition(i).x,
                conf3d.GetAtomPosition(i).y,
                conf3d.GetAtomPosition(i).z,
            ]
            for i in range(n_heavy)
        ],
        dtype=float,
    )

    # Precompute aromatic ring 3D centroids
    arom_rings: list[tuple[list[int], np.ndarray]] = []
    ri = mol_noh.GetRingInfo()
    for ring in ri.AtomRings():
        if all(mol_noh.GetAtomWithIdx(idx).GetIsAromatic() for idx in ring):
            c3d = xyz_3d[list(ring)].mean(axis=0)
            arom_rings.append((list(ring), c3d))

    # Group contacts per residue
    by_residue: dict[str, list[dict[str, Any]]] = {}
    for c in interactions_3d:
        res = str(c.get("residue") or "").strip()
        if not res:
            continue
        by_residue.setdefault(res, []).append(c)

    mapped: list[MappedResidueContact] = []
    for res, items in sorted(by_residue.items()):
        # Sort so highest-priority interaction (HBond > SaltBridge > Pi > XB > Hydro)
        # and shortest distance wins primary anchor for this residue
        items_sorted = sorted(
            items,
            key=lambda x: (
                _INTERACTION_PRIORITY.get(str(x.get("type", "Hydrophobic")), 9),
                float(x.get("distance_angstrom") or 99.0),
            ),
        )
        primary = items_sorted[0]
        p_type = str(primary.get("type") or "Hydrophobic")
        p_dist = (
            round(float(primary["distance_angstrom"]), 2)
            if primary.get("distance_angstrom") is not None
            else None
        )
        shared = any(bool(it.get("shared_with_ref", False)) for it in items_sorted)

        # Collect distinct secondary interaction types (excluding primary)
        sec_types: list[str] = []
        for it in items_sorted[1:]:
            t = str(it.get("type") or "")
            if t and t != p_type and t not in sec_types:
                sec_types.append(t)

        # Match primary ligand_xyz -> exact heavy atom or aromatic ring
        lig_xyz_raw = primary.get("ligand_xyz")
        anchor_kind = "atom"
        anchor_atoms: list[int] = [0]

        if lig_xyz_raw is not None and len(lig_xyz_raw) == 3:
            target_xyz = np.array([float(v) for v in lig_xyz_raw], dtype=float)
            if p_type in ("PiStacking", "PiCation") and arom_rings:
                ring_dists = [
                    (float(np.linalg.norm(c3d - target_xyz)), r_atoms)
                    for r_atoms, c3d in arom_rings
                ]
                ring_dists.sort(key=lambda x: x[0])
                if ring_dists[0][0] <= 1.5:
                    anchor_kind = "ring"
                    anchor_atoms = ring_dists[0][1]
                else:
                    anchor_atoms = [
                        int(np.argmin(np.linalg.norm(xyz_3d - target_xyz, axis=1)))
                    ]
            else:
                dists = np.linalg.norm(xyz_3d - target_xyz, axis=1)
                order = np.argsort(dists)
                best_i = int(order[0])
                # For SaltBridge charge centroids equidistant between 2 atoms (e.g. -COO-)
                if (
                    p_type == "SaltBridge"
                    and len(order) >= 2
                    and dists[best_i] > 0.65
                    and abs(float(dists[order[1]] - dists[best_i])) < 0.35
                ):
                    anchor_kind = "group"
                    anchor_atoms = [best_i, int(order[1])]
                else:
                    anchor_kind = "atom"
                    anchor_atoms = [best_i]

        valid_idxs = [i for i in anchor_atoms if 0 <= i < len(coords_2d)]
        if not valid_idxs:
            valid_idxs = [0]
        anchor_xy_arr = coords_2d[valid_idxs].mean(axis=0)
        resname = _parse_resname(res)
        aa_class = _AA_TO_CLASS.get(resname, "hydrophobic")

        mapped.append(
            MappedResidueContact(
                residue=res,
                resname=resname,
                aa_class=aa_class,
                primary_type=p_type,
                secondary_types=sec_types,
                distance_angstrom=p_dist,
                shared_with_ref=shared,
                anchor_kind=anchor_kind,
                anchor_atoms=valid_idxs,
                anchor_xy=(float(anchor_xy_arr[0]), float(anchor_xy_arr[1])),
            )
        )

    return mapped


def _layout_residue_pills(
    contacts: list[MappedResidueContact],
    coords_2d: np.ndarray,
    *,
    compact: bool = False,
) -> None:
    """Place residue pills radially around ligand with iterative box repulsion."""
    if not contacts:
        return

    pill_h = 0.25 if compact else 0.28
    char_w = 0.044 if compact else 0.048
    base_w = 0.34 if compact else 0.38

    # Initial outward placement along ray from ligand center through anchor,
    # with line-to-non-target-atom clearance optimization for polar/salt/pi contacts
    n = len(contacts)
    angles: list[float] = [0.0] * n
    for idx, c in enumerate(contacts):
        lbl = _format_residue_label(c.residue, c.shared_with_ref, c.secondary_types)
        c.pill_w = max(0.62 if compact else 0.68, base_w + char_w * len(lbl))
        c.pill_h = pill_h

        ax, ay = c.anchor_xy
        norm = math.hypot(ax, ay)
        if norm < 0.18:
            theta = (2.0 * math.pi * idx) / max(1, n) + 0.35
        else:
            theta = math.atan2(ay, ax)
        angles[idx] = theta

    def _segment_non_target_penalty(
        a_xy: tuple[float, float],
        p_xy: tuple[float, float],
        anchor_atoms: set[int],
    ) -> float:
        if len(coords_2d) == 0:
            return 0.0
        sx, sy = a_xy
        vx = p_xy[0] - sx
        vy = p_xy[1] - sy
        seg_len2 = vx * vx + vy * vy
        if seg_len2 < 1e-6:
            return 0.0
        pen = 0.0
        for k in range(len(coords_2d)):
            if k in anchor_atoms:
                continue
            rx = float(coords_2d[k, 0]) - sx
            ry = float(coords_2d[k, 1]) - sy
            t = (rx * vx + ry * vy) / seg_len2
            if 0.12 < t < 1.02:
                cx = sx + t * vx
                cy = sy + t * vy
                d = math.hypot(float(coords_2d[k, 0]) - cx, float(coords_2d[k, 1]) - cy)
                if d < 0.44:
                    pen += ((0.44 - d) ** 2) * 32.0
        return pen

    def _ang_diff(a1: float, a2: float) -> float:
        d = abs((a1 - a2 + math.pi) % (2.0 * math.pi) - math.pi)
        return d

    # Optimize angles of polar/salt/pi/halogen contacts first so they route into
    # clear outward space without cutting across unrelated moieties (e.g. nitriles)
    chosen_polar_angles: list[float] = []
    polar_indices = [i for i, c in enumerate(contacts) if c.primary_type != "Hydrophobic"]
    for i in polar_indices:
        c = contacts[i]
        base_theta = angles[i]
        anchor_set = set(c.anchor_atoms)
        best_theta = base_theta
        best_cost = float("inf")
        for deg in (
            0,
            -15,
            15,
            -30,
            30,
            -45,
            45,
            -60,
            60,
            -75,
            75,
            -90,
            90,
            -110,
            110,
        ):
            delta = math.radians(deg)
            cand = base_theta + delta
            ux, uy = math.cos(cand), math.sin(cand)
            if len(coords_2d) > 0:
                proj = coords_2d[:, 0] * ux + coords_2d[:, 1] * uy
                max_proj = max(0.75, float(np.max(proj)))
            else:
                max_proj = 1.0
            r_cand = max_proj + 0.68
            px, py = ux * r_cand, uy * r_cand
            end_xy = _clip_line_to_pill_edge(c.anchor_xy, (px, py), c.pill_w, c.pill_h)
            cost = _segment_non_target_penalty(c.anchor_xy, end_xy, anchor_set)
            # Mild preference for staying near radial angle & avoiding sibling bunching
            cost += 0.22 * (delta * delta)
            for prev_a in chosen_polar_angles:
                ad = _ang_diff(cand, prev_a)
                if ad < 0.50:
                    cost += 0.55 / (ad + 0.14)
            # Small penalty if pill itself sits right on top of a ligand atom
            if len(coords_2d) > 0:
                d_lig = np.hypot(coords_2d[:, 0] - px, coords_2d[:, 1] - py)
                min_d = float(np.min(d_lig))
                if min_d < 0.55:
                    cost += ((0.55 - min_d) ** 2) * 18.0
            if cost < best_cost:
                best_cost = cost
                best_theta = cand
        angles[i] = best_theta
        chosen_polar_angles.append(best_theta)

    # Sort contacts by angle to minimize line crossings and break identical angles
    order = sorted(range(n), key=lambda i: angles[i])
    min_sep_ang = (2.0 * math.pi) / max(n + 2, 10)
    for k in range(1, len(order)):
        prev_i = order[k - 1]
        cur_i = order[k]
        if angles[cur_i] - angles[prev_i] < min_sep_ang * 0.45:
            angles[cur_i] = angles[prev_i] + min_sep_ang * 0.45

    positions = np.zeros((n, 2), dtype=float)
    base_radii = np.zeros(n, dtype=float)
    for i, c in enumerate(contacts):
        ux, uy = math.cos(angles[i]), math.sin(angles[i])
        # Compute ligand projection along this ray so pill starts outside molecule
        if len(coords_2d) > 0:
            proj = coords_2d[:, 0] * ux + coords_2d[:, 1] * uy
            max_proj = max(0.75, float(np.max(proj)))
        else:
            max_proj = 1.0
        extra = 0.68 if c.primary_type != "Hydrophobic" else 0.60
        r0 = max_proj + extra
        base_radii[i] = r0
        positions[i] = [ux * r0, uy * r0]

    # Iterative bounding-box repulsion (pills vs pills, and pills vs ligand atoms)
    pad_box = 0.09 if compact else 0.11
    lig_clearance = 0.44 if compact else 0.50
    for _ in range(110):
        moved = False
        # 1. Pairwise pill-pill repulsion
        for i in range(n):
            for j in range(i + 1, n):
                dx = positions[j, 0] - positions[i, 0]
                dy = positions[j, 1] - positions[i, 1]
                req_x = 0.5 * (contacts[i].pill_w + contacts[j].pill_w) + pad_box
                req_y = 0.5 * (contacts[i].pill_h + contacts[j].pill_h) + pad_box
                ov_x = req_x - abs(dx)
                ov_y = req_y - abs(dy)
                if ov_x > 0 and ov_y > 0:
                    moved = True
                    # Push along axis of smaller overlap + gentle angular nudge
                    if ov_x < ov_y:
                        sgn = 1.0 if dx >= 0 else -1.0
                        if abs(dx) < 1e-4:
                            sgn = 1.0 if (i % 2 == 0) else -1.0
                        shift = 0.52 * ov_x * sgn
                        positions[i, 0] -= shift
                        positions[j, 0] += shift
                    else:
                        sgn = 1.0 if dy >= 0 else -1.0
                        if abs(dy) < 1e-4:
                            sgn = 1.0 if (i % 2 == 0) else -1.0
                        shift = 0.52 * ov_y * sgn
                        positions[i, 1] -= shift
                        positions[j, 1] += shift

        # 2. Pill vs ligand heavy-atom hull clearance
        if len(coords_2d) > 0:
            for i in range(n):
                hw = 0.5 * contacts[i].pill_w
                hh = 0.5 * contacts[i].pill_h
                cx, cy = positions[i]
                # Closest point on pill rectangle to each ligand atom
                clx = np.clip(coords_2d[:, 0], cx - hw, cx + hw)
                cly = np.clip(coords_2d[:, 1], cy - hh, cy + hh)
                diff = np.stack([cx - coords_2d[:, 0], cy - coords_2d[:, 1]], axis=1)
                d_rect = np.hypot(coords_2d[:, 0] - clx, coords_2d[:, 1] - cly)
                min_idx = int(np.argmin(d_rect))
                if d_rect[min_idx] < lig_clearance:
                    moved = True
                    vx, vy = diff[min_idx]
                    vnorm = math.hypot(vx, vy)
                    if vnorm < 1e-4:
                        vx, vy = math.cos(angles[i]), math.sin(angles[i])
                    else:
                        vx, vy = vx / vnorm, vy / vnorm
                    push = (lig_clearance - float(d_rect[min_idx])) * 0.65
                    positions[i, 0] += vx * push
                    positions[i, 1] += vy * push

        # 3. Gentle spring back toward ideal radial ring so pills don't drift away
        for i in range(n):
            target = np.array(
                [math.cos(angles[i]) * base_radii[i], math.sin(angles[i]) * base_radii[i]]
            )
            delta = target - positions[i]
            positions[i] += 0.03 * delta

        if not moved:
            break

    # For hydrophobic contacts whose matched atom lies deep in the interior,
    # re-anchor to the closest heavy carbon facing the pill so dotted lines
    # stay clean and peripheral instead of cutting across the molecule core.
    for i, c in enumerate(contacts):
        c.pill_xy = (float(positions[i, 0]), float(positions[i, 1]))
        if c.primary_type == "Hydrophobic" and len(coords_2d) > 0:
            px, py = c.pill_xy
            d_to_pill = np.hypot(coords_2d[:, 0] - px, coords_2d[:, 1] - py)
            cur_d = math.hypot(c.anchor_xy[0] - px, c.anchor_xy[1] - py)
            nearest_i = int(np.argmin(d_to_pill))
            if float(d_to_pill[nearest_i]) + 0.25 < cur_d:
                c.anchor_xy = (
                    float(coords_2d[nearest_i, 0]),
                    float(coords_2d[nearest_i, 1]),
                )


def _box_overlap_area(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    """Return overlap area between two axis-aligned boxes (xmin, ymin, xmax, ymax)."""
    ox = min(a[2], b[2]) - max(a[0], b[0])
    oy = min(a[3], b[3]) - max(a[1], b[1])
    if ox <= 0.0 or oy <= 0.0:
        return 0.0
    return ox * oy


def _place_distance_label(
    start_xy: tuple[float, float],
    end_xy: tuple[float, float],
    pill_boxes: list[tuple[float, float, float, float]],
    atom_label_boxes: list[tuple[float, float, float, float]],
    coords_2d: np.ndarray,
    placed_dist_boxes: list[tuple[float, float, float, float]],
    *,
    compact: bool = False,
) -> tuple[float, float, tuple[float, float, float, float]]:
    """Choose a collision-free position for a polar distance pill along/near a contact.

    Checks exact AABB clearance against all residue pills (including gold double borders),
    ligand heteroatom labels, heavy atoms, and previously placed distance pills so text
    never clips.
    """
    sx, sy = start_xy
    ex, ey = end_xy
    seg_dx = ex - sx
    seg_dy = ey - sy
    seg_len = math.hypot(seg_dx, seg_dy)
    if seg_len < 1e-5:
        nx, ny = 0.0, 1.0
    else:
        nx, ny = -seg_dy / seg_len, seg_dx / seg_len

    dw = 0.44 if compact else 0.50
    dh = 0.21 if compact else 0.24
    hw = 0.5 * dw
    hh = 0.5 * dh

    best_xy = (sx + 0.52 * seg_dx, sy + 0.52 * seg_dy)
    best_box = (best_xy[0] - hw, best_xy[1] - hh, best_xy[0] + hw, best_xy[1] + hh)
    best_cost = 1e18

    t_grid = (0.50, 0.44, 0.56, 0.38, 0.62, 0.32, 0.68, 0.26, 0.74)
    perp_grid = (0.0, 0.16, -0.16, 0.28, -0.28, 0.40, -0.40)

    for perp_off in perp_grid:
        for t_cand in t_grid:
            cx = sx + t_cand * seg_dx + nx * perp_off
            cy = sy + t_cand * seg_dy + ny * perp_off
            cand_box = (cx - hw, cy - hh, cx + hw, cy + hh)
            # Padded clearance box so pills never visually kiss neighboring borders
            pad = 0.055 if compact else 0.065
            clr_box = (cx - hw - pad, cy - hh - pad, cx + hw + pad, cy + hh + pad)

            cost = 0.0
            # Heavy penalty for overlapping any residue pill
            for pb in pill_boxes:
                ov = _box_overlap_area(clr_box, pb)
                if ov > 0.0:
                    cost += 220.0 * (ov + 0.04)
            # Heavy penalty for overlapping any ligand heteroatom text box
            for ab in atom_label_boxes:
                ov = _box_overlap_area(clr_box, ab)
                if ov > 0.0:
                    cost += 200.0 * (ov + 0.04)
            # Heavy penalty for overlapping sibling distance pills
            for db in placed_dist_boxes:
                ov = _box_overlap_area(clr_box, db)
                if ov > 0.0:
                    cost += 240.0 * (ov + 0.04)
            # Moderate penalty for sitting right on top of a ligand heavy atom vertex
            if len(coords_2d) > 0:
                clx = np.clip(coords_2d[:, 0], cx - hw, cx + hw)
                cly = np.clip(coords_2d[:, 1], cy - hh, cy + hh)
                min_d = float(
                    np.min(np.hypot(coords_2d[:, 0] - clx, coords_2d[:, 1] - cly))
                )
                if min_d < 0.14:
                    cost += 35.0 * ((0.14 - min_d) + 0.04)

            # Tie-breaker: prefer centered on the dashed line (t ~ 0.50, perp = 0)
            cost += 1.4 * abs(t_cand - 0.50) + 4.5 * abs(perp_off)

            if cost < best_cost:
                best_cost = cost
                best_xy = (cx, cy)
                best_box = cand_box

    return best_xy[0], best_xy[1], best_box


def _clip_line_to_pill_edge(
    start_xy: tuple[float, float],
    pill_xy: tuple[float, float],
    pill_w: float,
    pill_h: float,
) -> tuple[float, float]:
    """Return intersection point where ray start -> pill_center meets the pill box."""
    sx, sy = start_xy
    px, py = pill_xy
    dx = px - sx
    dy = py - sy
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return pill_xy
    hw = 0.5 * pill_w + 0.02
    hh = 0.5 * pill_h + 0.02
    tx = (abs(dx) - hw) / abs(dx) if abs(dx) > 1e-6 else 1.0
    ty = (abs(dy) - hh) / abs(dy) if abs(dy) > 1e-6 else 1.0
    t = max(0.0, min(1.0, max(tx, ty)))
    return (sx + t * dx, sy + t * dy)


def _atom_display_label(atom: Chem.Atom) -> str:
    z = atom.GetAtomicNum()
    if z == 6:
        return ""
    sym = atom.GetSymbol()
    nh = atom.GetTotalNumHs()
    chg = atom.GetFormalCharge()
    h_part = "" if nh == 0 else ("H" if nh == 1 else f"H{nh}")
    if chg == 1:
        c_part = "+"
    elif chg == -1:
        c_part = "−"
    elif chg > 1:
        c_part = f"{chg}+"
    elif chg < -1:
        c_part = f"{abs(chg)}−"
    else:
        c_part = ""
    return f"{sym}{h_part}{c_part}"


def _draw_2d_ligand(
    ax: plt.Axes,
    mol_2d: Chem.Mol,
    coords: np.ndarray,
    pi_ring_sets: list[set[int]],
    *,
    compact: bool = False,
) -> None:
    """Render clean ACS-style 2D ligand bonds, rings, wedges, and heteroatoms."""
    if len(coords) == 0:
        return

    lw_bond = 1.65 if compact else 2.1
    dbl_off = 0.036 if compact else 0.042
    atom_fs = 8.0 if compact else 9.8

    # Ring centroids for inward double-bond offsetting & pi-ring subtle halos
    ri = mol_2d.GetRingInfo()
    ring_centers: list[tuple[set[int], np.ndarray]] = []
    for ring in ri.AtomRings():
        r_set = set(ring)
        rc = coords[list(ring)].mean(axis=0)
        ring_centers.append((r_set, rc))
        if any(r_set == ps for ps in pi_ring_sets):
            poly = mpatches.Polygon(
                coords[list(ring)],
                closed=True,
                facecolor="#f3e8ff",
                edgecolor="#a855f7",
                linewidth=0.9,
                linestyle="--",
                alpha=0.55,
                zorder=1.5,
            )
            ax.add_patch(poly)
            ax.scatter(
                [rc[0]],
                [rc[1]],
                s=22 if compact else 32,
                color="#9333ea",
                zorder=5,
            )

    for bond in mol_2d.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        p1 = coords[i]
        p2 = coords[j]
        a1 = mol_2d.GetAtomWithIdx(i)
        a2 = mol_2d.GetAtomWithIdx(j)
        c1 = _ATOM_COLORS.get(a1.GetAtomicNum(), "#1e293b")
        c2 = _ATOM_COLORS.get(a2.GetAtomicNum(), "#1e293b")
        btype = bond.GetBondType()
        bdir = bond.GetBondDir()

        vec = p2 - p1
        blen = float(np.linalg.norm(vec))
        if blen < 1e-6:
            continue
        perp = np.array([-vec[1] / blen, vec[0] / blen])

        def _draw_split(
            q1: np.ndarray,
            q2: np.ndarray,
            lw: float,
            col1: str = c1,
            col2: str = c2,
        ) -> None:
            if col1 == col2:
                ax.plot(
                    [q1[0], q2[0]],
                    [q1[1], q2[1]],
                    color=col1,
                    linewidth=lw,
                    solid_capstyle="round",
                    zorder=3,
                )
            else:
                mid = 0.5 * (q1 + q2)
                ax.plot(
                    [q1[0], mid[0]],
                    [q1[1], mid[1]],
                    color=col1,
                    linewidth=lw,
                    solid_capstyle="round",
                    zorder=3,
                )
                ax.plot(
                    [mid[0], q2[0]],
                    [mid[1], q2[1]],
                    color=col2,
                    linewidth=lw,
                    solid_capstyle="round",
                    zorder=3,
                )

        if btype == Chem.BondType.SINGLE and bdir == Chem.BondDir.BEGINWEDGE:
            w = 0.045 if compact else 0.055
            tri = mpatches.Polygon(
                [p1, p2 + perp * w, p2 - perp * w],
                closed=True,
                facecolor=c1,
                edgecolor=c1,
                linewidth=0.4,
                zorder=3,
            )
            ax.add_patch(tri)
        elif btype == Chem.BondType.SINGLE and bdir == Chem.BondDir.BEGINDASH:
            w = 0.045 if compact else 0.055
            for frac in np.linspace(0.18, 0.92, 5):
                pt = p1 + frac * vec
                hw = w * frac
                ax.plot(
                    [pt[0] - perp[0] * hw, pt[0] + perp[0] * hw],
                    [pt[1] - perp[1] * hw, pt[1] + perp[1] * hw],
                    color=c1,
                    linewidth=1.1,
                    zorder=3,
                )
        elif btype == Chem.BondType.DOUBLE:
            # Offset inward if part of a ring
            ring_c = None
            for r_set, rc in ring_centers:
                if i in r_set and j in r_set:
                    ring_c = rc
                    break
            if ring_c is not None:
                mid = 0.5 * (p1 + p2)
                if float(np.dot(perp, ring_c - mid)) < 0:
                    perp = -perp
                _draw_split(p1, p2, lw_bond)
                shrink = 0.14 * vec
                _draw_split(
                    p1 + shrink + perp * (dbl_off * 1.45),
                    p2 - shrink + perp * (dbl_off * 1.45),
                    lw_bond * 0.85,
                )
            else:
                _draw_split(p1 + perp * dbl_off, p2 + perp * dbl_off, lw_bond * 0.9)
                _draw_split(p1 - perp * dbl_off, p2 - perp * dbl_off, lw_bond * 0.9)
        elif btype == Chem.BondType.TRIPLE:
            _draw_split(p1, p2, lw_bond * 0.9)
            _draw_split(
                p1 + perp * (dbl_off * 1.5),
                p2 + perp * (dbl_off * 1.5),
                lw_bond * 0.8,
            )
            _draw_split(
                p1 - perp * (dbl_off * 1.5),
                p2 - perp * (dbl_off * 1.5),
                lw_bond * 0.8,
            )
        else:
            _draw_split(p1, p2, lw_bond)

    # Heteroatom labels with clean opaque white backing
    for idx in range(mol_2d.GetNumAtoms()):
        atom = mol_2d.GetAtomWithIdx(idx)
        lbl = _atom_display_label(atom)
        if not lbl:
            continue
        col = _ATOM_COLORS.get(atom.GetAtomicNum(), "#1e293b")
        ax.text(
            coords[idx, 0],
            coords[idx, 1],
            lbl,
            ha="center",
            va="center",
            fontsize=atom_fs,
            fontweight="bold",
            color=col,
            bbox={
                "boxstyle": "round,pad=0.12",
                "facecolor": "#ffffff",
                "edgecolor": "none",
                "alpha": 0.96,
            },
            zorder=6,
        )


def draw_2d_interaction_on_ax(
    ax: plt.Axes,
    mol_3d: Chem.Mol,
    interactions_3d: list[dict[str, Any]],
    *,
    title: str = "",
    subtitle: str = "",
    compact: bool = False,
) -> list[MappedResidueContact]:
    """Draw a complete 2D protein–ligand interaction diagram onto an existing Axes."""
    ax.set_facecolor("#ffffff")
    ax.set_aspect("equal")
    ax.axis("off")

    mol_2d, coords_2d = _prepare_clean_2d_mol(mol_3d)
    contacts = map_contacts_to_ligand_2d(mol_3d, mol_2d, coords_2d, interactions_3d)
    _layout_residue_pills(contacts, coords_2d, compact=compact)

    pi_rings = [
        set(c.anchor_atoms)
        for c in contacts
        if c.anchor_kind == "ring" and c.primary_type in ("PiStacking", "PiCation")
    ]
    _draw_2d_ligand(ax, mol_2d, coords_2d, pi_rings, compact=compact)

    pill_fs = 7.3 if compact else 8.6
    dist_fs = 6.7 if compact else 7.8

    # Build obstacle bounding boxes for collision-free polar distance pill placement
    pill_boxes: list[tuple[float, float, float, float]] = []
    for c in contacts:
        px, py = c.pill_xy
        extra_b = 0.055 if c.shared_with_ref else 0.025
        hw = 0.5 * c.pill_w + extra_b
        hh = 0.5 * c.pill_h + extra_b
        pill_boxes.append((px - hw, py - hh, px + hw, py + hh))

    atom_label_boxes: list[tuple[float, float, float, float]] = []
    for idx in range(mol_2d.GetNumAtoms()):
        lbl = _atom_display_label(mol_2d.GetAtomWithIdx(idx))
        if not lbl:
            continue
        ax_x, ax_y = float(coords_2d[idx, 0]), float(coords_2d[idx, 1])
        char_w = 0.11 if compact else 0.13
        ahw = 0.5 * (len(lbl) * char_w + 0.10)
        ahh = 0.12 if compact else 0.14
        atom_label_boxes.append((ax_x - ahw, ax_y - ahh, ax_x + ahw, ax_y + ahh))

    placed_dist_boxes: list[tuple[float, float, float, float]] = []

    # Draw dashed interaction lines & distance labels first (behind pills, above bonds)
    for c in contacts:
        st = INTERACTION_STYLE.get(c.primary_type, INTERACTION_STYLE["Hydrophobic"])
        end_xy = _clip_line_to_pill_edge(c.anchor_xy, c.pill_xy, c.pill_w, c.pill_h)
        is_hydro = c.primary_type == "Hydrophobic"

        ax.plot(
            [c.anchor_xy[0], end_xy[0]],
            [c.anchor_xy[1], end_xy[1]],
            color=st["color"],
            linestyle=st["ls"],
            linewidth=st["lw"] * (0.88 if compact else 1.0),
            alpha=0.72 if is_hydro else 0.95,
            zorder=4,
        )

        # Soft halo behind contacting ligand atom so heteroatom labels remain 100% crisp
        if not is_hydro and c.anchor_kind != "ring":
            has_label = bool(
                c.anchor_atoms
                and _atom_display_label(mol_2d.GetAtomWithIdx(c.anchor_atoms[0]))
            )
            halo_sz = (
                (115 if has_label else 46) if compact else (155 if has_label else 64)
            )
            ax.scatter(
                [c.anchor_xy[0]],
                [c.anchor_xy[1]],
                s=halo_sz,
                facecolors=st["color"],
                alpha=0.18,
                edgecolors=st["color"],
                linewidths=1.2,
                zorder=5.2,
            )

        # Boxed distance label strictly for polar/salt-bridge/pi/halogen contacts,
        # placed with bounding-box clearance against pills, heteroatoms, and siblings
        if st["show_dist"] and c.distance_angstrom is not None:
            mx, my, dist_box = _place_distance_label(
                c.anchor_xy,
                end_xy,
                pill_boxes,
                atom_label_boxes,
                coords_2d,
                placed_dist_boxes,
                compact=compact,
            )
            placed_dist_boxes.append(dist_box)
            ax.text(
                mx,
                my,
                f"{c.distance_angstrom:.1f} Å",
                ha="center",
                va="center",
                fontsize=dist_fs,
                fontweight="bold",
                color=st["color"],
                bbox={
                    "boxstyle": "round,pad=0.15",
                    "facecolor": "#ffffff",
                    "edgecolor": st["color"],
                    "linewidth": 0.7,
                    "alpha": 0.97,
                },
                zorder=8,
            )

    # Draw collision-free color-coded residue pills
    for c in contacts:
        fc, ec, tc = _AA_CLASS_STYLE.get(c.aa_class, _AA_CLASS_STYLE["hydrophobic"])
        px, py = c.pill_xy
        hw, hh = 0.5 * c.pill_w, 0.5 * c.pill_h

        # Outer gold double-border halo for residues shared with Reference
        if c.shared_with_ref:
            outer = mpatches.FancyBboxPatch(
                (px - hw - 0.028, py - hh - 0.028),
                c.pill_w + 0.056,
                c.pill_h + 0.056,
                boxstyle="round,pad=0.02,rounding_size=0.11",
                facecolor="none",
                edgecolor=_SHARED_GOLD,
                linewidth=1.9 if not compact else 1.5,
                zorder=8.5,
            )
            ax.add_patch(outer)

        pill = mpatches.FancyBboxPatch(
            (px - hw, py - hh),
            c.pill_w,
            c.pill_h,
            boxstyle="round,pad=0.02,rounding_size=0.09",
            facecolor=fc,
            edgecolor=_SHARED_GOLD if c.shared_with_ref else ec,
            linewidth=1.3 if not compact else 1.1,
            zorder=9,
        )
        ax.add_patch(pill)

        lbl = _format_residue_label(c.residue, c.shared_with_ref, c.secondary_types)
        ax.text(
            px,
            py,
            lbl,
            ha="center",
            va="center",
            fontsize=pill_fs,
            fontweight="bold" if c.shared_with_ref else "semibold",
            color=tc,
            zorder=10,
        )

    # Compute exact bounding box over ligand + all pills + distance boxes
    xs = list(coords_2d[:, 0]) if len(coords_2d) > 0 else [0.0]
    ys = list(coords_2d[:, 1]) if len(coords_2d) > 0 else [0.0]
    for c in contacts:
        xs.extend([c.pill_xy[0] - 0.5 * c.pill_w, c.pill_xy[0] + 0.5 * c.pill_w])
        ys.extend([c.pill_xy[1] - 0.5 * c.pill_h, c.pill_xy[1] + 0.5 * c.pill_h])
    for db in placed_dist_boxes:
        xs.extend([db[0], db[2]])
        ys.extend([db[1], db[3]])

    pad = 0.28 if compact else 0.34
    xmin, xmax = min(xs) - pad, max(xs) + pad
    ymin, ymax = min(ys) - pad, max(ys) + pad
    # Keep a balanced minimum frame
    if xmax - xmin < 3.0:
        cx = 0.5 * (xmin + xmax)
        xmin, xmax = cx - 1.5, cx + 1.5
    if ymax - ymin < 2.6:
        cy = 0.5 * (ymin + ymax)
        ymin, ymax = cy - 1.3, cy + 1.3
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    if title:
        full_title = f"{title}\n{subtitle}" if subtitle else title
        ax.set_title(
            full_title,
            fontsize=9.2 if compact else 11.2,
            fontweight="bold",
            color="#0f172a",
            pad=8 if compact else 10,
        )

    if not contacts:
        ax.text(
            0.5,
            0.04,
            "No pocket contacts detected within cutoff",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=8.5,
            style="italic",
            color="#64748b",
        )

    return contacts


def _add_shared_interaction_legend(fig: plt.Figure, *, y_pos: float = 0.015) -> None:
    """Attach a crisp horizontal bottom legend (Interaction lines + AA classes + ★)."""
    handles: list[Any] = []
    for key in ("HBond", "SaltBridge", "PiStacking", "HalogenBond", "Hydrophobic"):
        st = INTERACTION_STYLE[key]
        handles.append(
            Line2D(
                [0],
                [0],
                color=st["color"],
                linestyle=st["ls"],
                linewidth=st["lw"],
                label=st["label"],
            )
        )
    for cls_key, lbl in (
        ("hydrophobic", "Hydrophobic res"),
        ("aromatic", "Aromatic res"),
        ("polar", "Polar res"),
        ("acidic", "Acidic res"),
        ("basic", "Basic res"),
    ):
        fc, ec, _ = _AA_CLASS_STYLE[cls_key]
        handles.append(
            mpatches.Patch(facecolor=fc, edgecolor=ec, linewidth=1.1, label=lbl)
        )
    handles.append(
        mpatches.Patch(
            facecolor="#fffbeb",
            edgecolor=_SHARED_GOLD,
            linewidth=1.8,
            label="★ Shared w/ Ref",
        )
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, y_pos),
        ncol=6,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        fontsize=7.6,
        handlelength=2.2,
        columnspacing=1.1,
    )


def _atomic_savefig(fig: plt.Figure, dest: Path, **kwargs: Any) -> None:
    """Write Matplotlib output atomically via temp file + os.replace."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(dest.parent),
        prefix=f".{dest.stem}_",
        suffix=dest.suffix,
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        fig.savefig(tmp_path, **kwargs)
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def render_2d_interaction_from_mol(
    mol_3d: Chem.Mol,
    interactions_3d: list[dict[str, Any]],
    out_stem: Path,
    *,
    title: str = "",
    subtitle: str = "",
    dpi: int = 600,
    formats: tuple[str, ...] = ("png", "svg", "pdf"),
) -> dict[str, str]:
    """Render one 3D RDKit Mol's 2D interaction diagram atomically."""
    fig, ax = plt.subplots(figsize=(7.6, 6.4), facecolor="#ffffff")
    draw_2d_interaction_on_ax(
        ax, mol_3d, interactions_3d, title=title, subtitle=subtitle, compact=False
    )
    _add_shared_interaction_legend(fig, y_pos=0.012)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.89, bottom=0.13)

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}
    for ext in formats:
        ext_clean = ext.lstrip(".").lower()
        target = out_stem.with_suffix(f".{ext_clean}")
        save_kw: dict[str, Any] = {"facecolor": "#ffffff"}
        if ext_clean == "png":
            save_kw["dpi"] = dpi
        _atomic_savefig(fig, target, **save_kw)
        saved[ext_clean] = str(target)
    plt.close(fig)
    return saved


def render_2d_interaction_diagram(
    ligand_sdf: Path,
    interactions_3d: list[dict[str, Any]],
    out_stem: Path,
    *,
    title: str = "",
    subtitle: str = "",
    dpi: int = 600,
    formats: tuple[str, ...] = ("png", "svg", "pdf"),
) -> dict[str, str]:
    """Render one molecule's 2D interaction diagram to .png (600 DPI), .svg, and .pdf."""
    suppl = Chem.SDMolSupplier(str(ligand_sdf), removeHs=False)
    if len(suppl) == 0 or suppl[0] is None:
        raise ValueError(f"Could not load 3D ligand SDF: {ligand_sdf}")
    return render_2d_interaction_from_mol(
        suppl[0],
        interactions_3d,
        out_stem,
        title=title,
        subtitle=subtitle,
        dpi=dpi,
        formats=formats,
    )


def render_2d_interactions_plate(
    panel_specs: list[dict[str, Any]],
    out_stem: Path,
    *,
    dpi: int = 350,
) -> dict[str, str]:
    """Render 2×2 vector publication plate (Panel A: Reference + B–D: Top 3 Leads)."""
    panels = panel_specs[:4]
    n_p = len(panels)
    if n_p == 0:
        return {}

    ncols = 2 if n_p > 1 else 1
    nrows = 2 if n_p > 2 else 1
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(7.2 * ncols, 6.0 * nrows + 0.70),
        facecolor="#ffffff",
    )
    ax_list = list(np.atleast_1d(axes).ravel())
    labels = ["A", "B", "C", "D"]

    for idx, ax in enumerate(ax_list):
        if idx >= n_p:
            ax.axis("off")
            continue
        spec = panels[idx]
        sdf = Path(spec["ligand_sdf"])
        suppl = Chem.SDMolSupplier(str(sdf), removeHs=False)
        if len(suppl) == 0 or suppl[0] is None:
            ax.axis("off")
            continue
        draw_2d_interaction_on_ax(
            ax,
            suppl[0],
            spec.get("interactions_3d") or [],
            title=spec.get("title", ""),
            subtitle=spec.get("subtitle", ""),
            compact=True,
        )
        # Bold panel letter badge cleanly separated above top-left of panel title
        ax.text(
            -0.02,
            1.11,
            labels[idx],
            transform=ax.transAxes,
            fontsize=14,
            fontweight="bold",
            color="#0f172a",
            va="bottom",
            ha="left",
        )
        # Subtle panel frame border
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#e2e8f0")
            sp.set_linewidth(0.8)

    _add_shared_interaction_legend(fig, y_pos=0.012)
    fig.subplots_adjust(
        left=0.04, right=0.97, top=0.90, bottom=0.10, wspace=0.12, hspace=0.28
    )

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_stem.with_suffix(".png")
    svg_path = out_stem.with_suffix(".svg")
    pdf_path = out_stem.with_suffix(".pdf")
    fig.savefig(png_path, dpi=dpi, facecolor="#ffffff")
    fig.savefig(svg_path, facecolor="#ffffff")
    fig.savefig(pdf_path, facecolor="#ffffff")
    plt.close(fig)
    return {"png": str(png_path), "svg": str(svg_path), "pdf": str(pdf_path)}
