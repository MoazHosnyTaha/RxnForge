"""Tests for native 2D interaction engine, publication figure suite, DOCX, & GUI API."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from fastapi.testclient import TestClient
from PIL import Image
from rdkit import Chem
from rdkit.Chem import AllChem

from rxnforge.config import PipelineState, StudioConfig
from rxnforge.gui.app import create_app
from rxnforge.reporting.docx_report import generate_docx_report
from rxnforge.reporting.figures import (
    _pca_2d_covariance,
    generate_publication_figures,
)
from rxnforge.reporting.interaction_2d import (
    map_contacts_to_ligand_2d,
    render_2d_interaction_diagram,
    render_2d_interactions_plate,
)
from rxnforge.stages.stage4_filter import (
    detag_synthon_smiles,
    render_synthesis_route_diagram,
)
from rxnforge.stages.stage5_redock import ensure_pose_catalog
from rxnforge.utils.docking import mol_to_pdbqt


def _write_mol_sdf(smiles: str, dest: Path) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
    AllChem.MMFFOptimizeMolecule(mol)
    dest.parent.mkdir(parents=True, exist_ok=True)
    w = Chem.SDWriter(str(dest))
    w.write(mol)
    w.close()
    return mol


def _make_rich_project(tmp_path: Path) -> Path:
    """Build a synthetic Stages 1–5 project populated for all 8 publication figures."""
    pdir = tmp_path / "pub_proj"
    for sub in (
        "stage1_target/redock_validation",
        "stage2_env",
        "stage3_train",
        "stage4_filter/routes",
        "stage5_redock/unidock_vina",
        "stage5_redock/unidock_vinardo",
        "stage5_redock/poses_vina",
        "stage5_redock/final_leads",
    ):
        (pdir / sub).mkdir(parents=True, exist_ok=True)

    cfg = StudioConfig.smoke_test_preset(project_dir=pdir, pdb_id="1KE6")
    cfg.stage1.uniprot_id = "P24941"
    cfg.stage5.run_gnina = True
    cfg.stage5.redock_num_modes = 3
    cfg.save_yaml()

    rec_pdb = pdir / "stage1_target" / "receptor_clean.pdb"
    rec_pdb.write_text(
        "ATOM      1  N   LEU A  83       1.000   1.000   1.000  1.00 20.00           N\n"
        "ATOM      2  CA  LEU A  83       2.200   1.000   1.000  1.00 20.00           C\n"
        "ATOM      3  O   ASP A 145      -2.000  -1.000   0.500  1.00 20.00           O\n"
        "ATOM      4  CG  PHE A  80       0.500   2.500   0.000  1.00 20.00           C\n"
        "END\n",
        encoding="utf-8",
    )

    ref_smi = "Oc1ccc(cc1)c2nnc(N)s2"
    ref_mol = _write_mol_sdf(ref_smi, pdir / "stage1_target" / "ref_ligand_crystal.sdf")

    # Stage 1 multi-mode redocking PDBQT
    tmp_p = pdir / "stage1_target" / "_tmp.pdbqt"
    mol_to_pdbqt(ref_mol, tmp_p)
    body = [
        ln
        for ln in tmp_p.read_text(encoding="utf-8").splitlines()
        if not ln.startswith(("MODEL", "ENDMDL"))
    ]
    tmp_p.unlink(missing_ok=True)
    redock_lines = [
        "MODEL 1",
        "REMARK VINA RESULT:   -8.55      0.000      0.000",
        *body,
        "ENDMDL",
        "MODEL 2",
        "REMARK VINA RESULT:   -7.90      1.800      2.600",
        *body,
        "ENDMDL",
        "MODEL 3",
        "REMARK VINA RESULT:   -7.45      2.400      3.100",
        *body,
        "ENDMDL",
    ]
    (pdir / "stage1_target" / "redock_validation" / "ref_ligand_out.pdbqt").write_text(
        "\n".join(redock_lines) + "\n", encoding="utf-8"
    )
    (pdir / "stage1_target" / "stage1_validation.json").write_text(
        json.dumps(
            {
                "pdb_id": "1KE6",
                "uniprot_id": "P24941",
                "selected_chains": ["A"],
                "ref_ligand": "A:LS2:299",
                "ref_smiles": ref_smi,
                "rmsd_angstrom": 1.11,
                "redock_vina_kcal": -8.55,
                "status": "PASS",
                "box_center": [0.0, 0.0, 0.0],
                "box_size": [20.0, 20.0, 20.0],
            }
        ),
        encoding="utf-8",
    )

    # Stage 2 specs
    (pdir / "stage2_env" / "chemical_space_specs.json").write_text(
        json.dumps(
            {
                "template_set": "explore",
                "retained_block_count": 5000,
                "bimolecular_reactions": 26,
                "unimolecular_reactions": 4,
                "reaction_rules_total": 30,
                "total_oriented_synthons": 12000,
                "synthon_library_count": 30,
                "content_sha256": "deadbeef12345678",
            }
        ),
        encoding="utf-8",
    )

    # Stage 3 metrics & sampled trajectories
    pd.DataFrame(
        [
            {
                "step": s,
                "oracle_calls": s * 16,
                "mean_docking": -6.5 - 0.1 * s,
                "top10_docking": -7.8 - 0.12 * s,
                "mean_qed": 0.55 + 0.01 * s,
                "mean_reward": 0.40 + 0.02 * s,
                "unique_molecules": s * 14,
                "diverse_modes": max(1, s // 2),
            }
            for s in range(1, 11)
        ]
    ).to_csv(pdir / "stage3_train" / "training_metrics.csv", index=False)

    sample_smiles = [
        "COc1ccc(NC(=O)c2ccncc2)cc1",
        "Cc1ccc(C(=O)Nc2cccc(F)c2)cc1",
        "O=C(Nc1ccc(Cl)cc1)c2ccco2",
        "CC(C)Nc1nc(N)nc2ccccc12",
        "Fc1ccc(CNc2ncnc3[nH]ccc23)cc1",
    ]
    (pdir / "stage3_train" / "samples_scored.jsonl").write_text(
        "\n".join(
            json.dumps({"smiles": s, "vina_kcal": -7.5 - 0.2 * i})
            for i, s in enumerate(sample_smiles)
        )
        + "\n",
        encoding="utf-8",
    )

    # Stage 4 ChEMBL actives, funnel, candidates & route PNGs
    (pdir / "stage4_filter" / "chembl_known_actives.smi").write_text(
        "\n".join(f"{s} CHEMBL{i}" for i, s in enumerate(sample_smiles)) + "\n",
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {
                "step_order": 1,
                "stage_label": "Raw generated",
                "criterion": "All sampled",
                "surviving": 80,
                "removed": 0,
                "pct_of_initial": 100.0,
                "pct_of_previous": 100.0,
            },
            {
                "step_order": 2,
                "stage_label": "Diverse Top-N",
                "criterion": "Butina + QED",
                "surviving": 3,
                "removed": 77,
                "pct_of_initial": 3.75,
                "pct_of_previous": 3.75,
            },
        ]
    ).to_csv(pdir / "stage4_filter" / "funnel_attrition.csv", index=False)

    lead_smiles = sample_smiles[:3]
    route_img = Image.new("RGB", (600, 220), (255, 255, 255))
    cand_rows = []
    cons_rows = []
    for idx, smi in enumerate(lead_smiles, start=1):
        mid = f"RXN_{idx:03d}"
        m3d = _write_mol_sdf(smi, pdir / "stage5_redock" / "poses_vina" / f"{mid}.sdf")
        route_img.save(pdir / "stage4_filter" / "routes" / f"{mid}_route.png")
        mol_to_pdbqt(m3d, tmp_p)
        b_lines = [
            ln
            for ln in tmp_p.read_text(encoding="utf-8").splitlines()
            if not ln.startswith(("MODEL", "ENDMDL"))
        ]
        tmp_p.unlink(missing_ok=True)
        s1 = -9.1 + 0.3 * idx
        s2 = -8.3 + 0.3 * idx
        s3 = -7.8 + 0.3 * idx
        for eng in ("unidock_vina", "unidock_vinardo"):
            (pdir / "stage5_redock" / eng / f"{mid}_out.pdbqt").write_text(
                "\n".join(
                    [
                        "MODEL 1",
                        f"REMARK VINA RESULT:  {s1:6.2f}      0.000      0.000",
                        *b_lines,
                        "ENDMDL",
                        "MODEL 2",
                        f"REMARK VINA RESULT:  {s2:6.2f}      1.400      2.100",
                        *b_lines,
                        "ENDMDL",
                        "MODEL 3",
                        f"REMARK VINA RESULT:  {s3:6.2f}      2.100      2.900",
                        *b_lines,
                        "ENDMDL",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
        row = {
            "mol_id": mid,
            "canon_smiles": smi,
            "vina_kcal": -9.1 + 0.3 * idx,
            "ligand_efficiency": 0.36 - 0.02 * idx,
            "vina_le": 0.36 - 0.02 * idx,
            "qed": 0.78 - 0.04 * idx,
            "mw": 310.0 + 18.0 * idx,
            "clogp": 2.4 + 0.3 * idx,
            "tpsa": 62.0 + 9.0 * idx,
            "sa_score": 2.1 + 0.2 * idx,
            "esol_logs": -3.1 - 0.2 * idx,
            "max_tanimoto_known": 0.30 + 0.04 * idx,
            "nearest_known_id": f"CHEMBL{idx}",
            "route_steps": 1 if idx != 2 else 2,
            "reactions": "amide_coupling"
            if idx != 2
            else "deprotection_methyl_ester; amide_coupling",
            "building_block_ids": f"BB_{idx}A; BB_{idx}B",
            "aizynth_solved": idx != 2,
            "aizynth_steps": 3.0 if idx == 1 else (4.0 if idx == 2 else 1.0),
            "aizynth_score": 0.99 if idx != 2 else 0.42,
            "route_diagram_png": str(
                pdir / "stage4_filter" / "routes" / f"{mid}_route.png"
            ),
        }
        cand_rows.append(row)
        cons_rows.append(
            {
                **row,
                "is_reference": False,
                "consensus_rank": idx,
                "consensus_mean_rank": float(idx),
                "delta_vina_vs_ref": (-9.1 + 0.3 * idx) - (-8.55),
                "vinardo_kcal": -6.2 + 0.2 * idx,
                "delta_vinardo_vs_ref": -0.3 + 0.1 * idx,
                "vina_vinardo_rmsd_A": 1.2 + 0.4 * idx,
                "gnina_cnn_score": 0.72 - 0.05 * idx,
                "gnina_cnn_affinity": 7.3 - 0.2 * idx,
                "posebusters_pass": True,
                "pb_checks_passed": 24,
                "pb_checks_total": 24,
                "pb_failed_checks": "",
            }
        )

    # Reference entry in Stage 5
    for eng in ("unidock_vina", "unidock_vinardo"):
        (pdir / "stage5_redock" / eng / "REF_LS2_out.pdbqt").write_text(
            "\n".join(redock_lines) + "\n", encoding="utf-8"
        )
    cons_rows.append(
        {
            "mol_id": "REF_LS2",
            "is_reference": True,
            "consensus_rank": 4,
            "consensus_mean_rank": 4.0,
            "canon_smiles": ref_smi,
            "vina_kcal": -8.55,
            "delta_vina_vs_ref": 0.0,
            "vina_le": 0.32,
            "vinardo_kcal": -5.90,
            "delta_vinardo_vs_ref": 0.0,
            "vina_vinardo_rmsd_A": 1.1,
            "gnina_cnn_score": 0.65,
            "gnina_cnn_affinity": 6.9,
            "posebusters_pass": True,
            "pb_checks_passed": 24,
            "pb_checks_total": 24,
            "pb_failed_checks": "",
            "qed": 0.64,
            "mw": 270.0,
            "clogp": 2.1,
            "tpsa": 78.0,
            "sa_score": 2.4,
            "esol_logs": -2.9,
            "max_tanimoto_known": 1.0,
            "route_steps": None,
            "reactions": "",
            "building_block_ids": "",
        }
    )

    pd.DataFrame(cand_rows).to_csv(
        pdir / "stage4_filter" / "top_candidates.csv", index=False
    )
    pd.DataFrame(cons_rows).to_csv(
        pdir / "stage5_redock" / "consensus_docking.csv", index=False
    )

    state = PipelineState.load(pdir)
    state.mark_completed(
        1,
        {
            "receptor_clean_pdb": str(rec_pdb),
            "ref_ligand_crystal_sdf": str(
                pdir / "stage1_target" / "ref_ligand_crystal.sdf"
            ),
            "box_center": [0.0, 0.0, 0.0],
            "box_size": [20.0, 20.0, 20.0],
        },
        {"rmsd": 1.11},
    )
    state.mark_completed(2, {}, {"blocks": 5000})
    state.mark_completed(3, {}, {"samples": 5})
    state.mark_completed(
        4,
        {
            "chembl_target_id": "CHEMBL301",
            "known_actives_count": 5,
            "aizynth_summary": {"solved": 3, "evaluated": 3, "solve_rate_pct": 100.0},
        },
        {"top_n": 3},
    )
    state.mark_completed(5, {"interaction_backend": "rdkit_geometric"}, {"pb": "4/4"})
    ensure_pose_catalog(pdir, force_refresh=True)
    return pdir


def test_native_2d_interaction_engine_and_deduplication(tmp_path: Path) -> None:
    sdf = tmp_path / "lig.sdf"
    mol = _write_mol_sdf("COc1ccc(NC(=O)c2ccncc2)cc1", sdf)
    conf = Chem.RemoveHs(mol).GetConformer(0)
    p0 = conf.GetAtomPosition(0)
    p5 = conf.GetAtomPosition(5)

    # Deliberately supply duplicate contact types on LEU83.A to verify 1 pill per residue
    contacts_3d = [
        {
            "type": "HBond",
            "residue": "LEU83.A",
            "ligand_xyz": [p0.x, p0.y, p0.z],
            "protein_xyz": [p0.x + 2.8, p0.y, p0.z],
            "distance_angstrom": 2.81,
            "shared_with_ref": True,
        },
        {
            "type": "Hydrophobic",
            "residue": "LEU83.A",
            "ligand_xyz": [p0.x, p0.y, p0.z],
            "protein_xyz": [p0.x + 3.6, p0.y, p0.z],
            "distance_angstrom": 3.60,
            "shared_with_ref": True,
        },
        {
            "type": "PiStacking",
            "residue": "PHE80.A",
            "ligand_xyz": [p5.x, p5.y, p5.z],
            "protein_xyz": [p5.x, p5.y + 3.9, p5.z],
            "distance_angstrom": 3.92,
            "shared_with_ref": False,
        },
        {
            "type": "SaltBridge",
            "residue": "ASP145.A",
            "ligand_xyz": [p0.x, p0.y, p0.z],
            "protein_xyz": [p0.x - 3.2, p0.y, p0.z],
            "distance_angstrom": 3.25,
            "shared_with_ref": False,
        },
    ]

    mapped = map_contacts_to_ligand_2d(
        mol,
        Chem.RemoveHs(mol),
        np.zeros((Chem.RemoveHs(mol).GetNumAtoms(), 2)),
        contacts_3d,
    )
    assert len(mapped) == 3  # exactly 1 pill per unique residue
    leu = next(m for m in mapped if m.residue == "LEU83.A")
    assert leu.primary_type == "HBond"
    assert leu.secondary_types == ["Hydrophobic"]
    assert leu.shared_with_ref is True

    files = render_2d_interaction_diagram(
        sdf,
        contacts_3d,
        tmp_path / "test_2d",
        title="TEST_001 (Rank #1)",
        subtitle="Vina: -9.1 kcal/mol",
        dpi=150,
    )
    for fmt in ("png", "svg", "pdf"):
        p = Path(files[fmt])
        assert p.is_file() and p.stat().st_size > 1000

    plate = render_2d_interactions_plate(
        [{"ligand_sdf": str(sdf), "interactions_3d": contacts_3d, "title": "REF"}],
        tmp_path / "plate_2d",
        dpi=150,
    )
    assert Path(plate["png"]).is_file() and Path(plate["svg"]).is_file()


def test_memory_safe_pca_covariance() -> None:
    rng = np.random.default_rng(0)
    X = rng.integers(0, 2, size=(40, 2048)).astype(np.float32)
    proj, (v1, v2) = _pca_2d_covariance(X)
    assert proj.shape == (40, 2)
    assert proj.dtype == np.float32
    assert v1 >= v2 >= 0.0


def test_full_publication_figure_suite_docx_and_gui_api(tmp_path: Path) -> None:
    pdir = _make_rich_project(tmp_path)
    manifest = generate_publication_figures(pdir, render_pymol=False)

    fig_ids = {f["id"] for f in manifest["figures"]}
    assert "fig01_target_validation" in fig_ids
    assert "fig02_gflownet_convergence" in fig_ids
    assert "fig03_chemical_space_properties" in fig_ids
    assert "fig04_funnel_novelty_admet" in fig_ids
    assert "fig05_consensus_docking" in fig_ids
    assert "fig07_2d_interactions_plate" in fig_ids
    assert "fig08_synthesis_routes_plate" in fig_ids

    zip_p = Path(manifest["bundle_zip"])
    assert zip_p.is_file()
    with zipfile.ZipFile(zip_p, "r") as zf:
        names = zf.namelist()
        assert "figures_manifest.json" in names
        assert any(n.endswith(".svg") for n in names)
        assert any(n.endswith(".pdf") for n in names)
        assert any(n.endswith(".png") for n in names)

    # Upgraded Word report embeds all generated figures + classic citations + clean prose
    docx_p, bib_p = generate_docx_report(pdir)
    doc = Document(str(docx_p))
    assert len(doc.inline_shapes) >= 6
    bib_text = bib_p.read_text(encoding="utf-8")
    for key in (
        "daina2016boiledegg",
        "lipinski2001ro5",
        "veber2002bioavailability",
        "brenk2008filters",
        "butina1999clustering",
    ):
        assert key in bib_text, f"Missing expected BibTeX key: {key}"

    all_doc_text = "\n".join(p.text for p in doc.paragraphs)
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                all_doc_text += "\n" + cell.text
    assert "step[s]" not in all_doc_text
    assert ".0 step" not in all_doc_text
    assert "SOLVED (3 steps)" in all_doc_text
    assert "AiZynthFinder Cross-Check: UNSOLVED" in all_doc_text
    assert "UNSOLVED (" not in all_doc_text

    # Table 1 (Stage 1 Validation) must have zero inline citation brackets inside cells
    val_tbl = next(
        t
        for t in doc.tables
        if any("Validation Metric" in c.text for c in t.rows[0].cells)
    )
    for row in val_tbl.rows[1:]:
        for cell in row.cells:
            assert "[4]" not in cell.text and "using Open Babel [" not in cell.text

    # GUI FastAPI figure + dynamic multi-mode/engine 2D endpoints + traversal rejection
    app = create_app(default_project_dir=pdir)
    client = TestClient(app)

    m_res = client.get("/api/figures/manifest", params={"project_dir": str(pdir)})
    assert m_res.status_code == 200 and m_res.json()["exists"] is True

    f_res = client.get(
        "/api/figures/file/fig04_funnel_novelty_admet.png",
        params={"project_dir": str(pdir)},
    )
    assert f_res.status_code == 200 and len(f_res.content) > 5000

    z_res = client.get("/api/figures/bundle.zip", params={"project_dir": str(pdir)})
    assert z_res.status_code == 200 and len(z_res.content) > 5000

    i2d_res = client.get(
        "/api/poses/interaction-2d/RXN_001",
        params={"project_dir": str(pdir), "engine": "vina", "mode": 1, "fmt": "svg"},
    )
    assert i2d_res.status_code == 200 and "<svg" in i2d_res.text
    assert "RXN_001_vina_mode1_2d.svg" in i2d_res.headers.get("content-disposition", "")

    # Dynamic Vinardo Mode 1 & Vina Mode 3 for hit + Reference ligand dynamic modes
    cache_dir = pdir / "stage5_redock" / "figures" / "interactions_2d" / "cache"
    for mid, eng, mode_n, expected_hdr in (
        ("RXN_001", "vinardo", 1, "Vinardo M1"),
        ("RXN_001", "vina", 3, "Vina M3"),
        ("REF_LS2", "vinardo", 1, "Vinardo M1"),
        ("REF_LS2", "vina", 2, "Vina M2"),
    ):
        r_dyn = client.get(
            f"/api/poses/interaction-2d/{mid}",
            params={
                "project_dir": str(pdir),
                "engine": eng,
                "mode": mode_n,
                "fmt": "svg",
            },
        )
        assert r_dyn.status_code == 200 and "<svg" in r_dyn.text
        assert expected_hdr in r_dyn.text
        assert f"{mid}_{eng}_mode{mode_n}_2d.svg" in r_dyn.headers.get(
            "content-disposition", ""
        )
        assert (cache_dir / f"{mid}_{eng}_m{mode_n}.svg").is_file()

    # Path traversal rejected strictly
    bad_res = client.get(
        "/api/figures/file/..%2F..%2Frun_config.yaml",
        params={"project_dir": str(pdir)},
    )
    assert bad_res.status_code in (400, 403, 404)


def test_detag_synthon_smiles_and_route_diagram_zero_dummy_atoms(tmp_path: Path) -> None:
    # Single-tag RXN_002 intermediate ([3*] -> -COOH, preserving stereochemistry)
    detagged = detag_synthon_smiles("[3*][C@]1(C)CC[C@H](O)CC1", template_set="explore")
    assert "*" not in detagged
    mol = Chem.MolFromSmiles(detagged)
    assert mol is not None
    assert mol.HasSubstructMatch(Chem.MolFromSmarts("C(=O)[OH]"))
    assert "@" in detagged  # stereocenters preserved

    # Multi-tag bifunctional intermediate ([5*] methyl ester + [2*] Boc amine)
    bifunc = detag_synthon_smiles("[5*]c1ccc([NH1]-[2*])cc1", template_set="explore")
    assert "*" not in bifunc
    bmol = Chem.MolFromSmiles(bifunc)
    assert bmol is not None
    assert bmol.HasSubstructMatch(Chem.MolFromSmarts("C(=O)OC"))
    assert bmol.HasSubstructMatch(Chem.MolFromSmarts("NC(=O)OC(C)(C)C"))

    # Full 2-step route diagram must contain zero 3* or * dummy atoms
    route_info = {
        "step_count": 2,
        "reactions": [
            "deprotection_methyl_ester",
            "cyclization_124_oxadiazole_nitrile_r2",
        ],
        "steps_detail": [
            {
                "action_type": "FIRST_SYNTHON",
                "reaction": None,
                "building_block": {
                    "id": "ZINCch0000002yYs",
                    "smiles": "COC(=O)[C@]1(C)CC[C@H](O)CC1",
                },
                "product_smiles": "[5*][C@]1(C)CC[C@H](O)CC1",
            },
            {
                "action_type": "UNIRXN_TRANSFORM",
                "reaction": "deprotection_methyl_ester",
                "building_block": None,
                "product_smiles": "[3*][C@]1(C)CC[C@H](O)CC1",
            },
            {
                "action_type": "BIRXN_BRICK",
                "reaction": "cyclization_124_oxadiazole_nitrile_r2",
                "building_block": {
                    "id": "ZINCel000000WvGa",
                    "smiles": "N#CCC1CN([C@@H]2CC[C@@H](C#N)C2)C1",
                },
                "product_smiles": (
                    "C[C@]1(c2nc(CC3CN([C@@H]4CC[C@@H](C#N)C4)C3)no2)CC[C@@H](O)CC1"
                ),
            },
        ],
    }
    png_p, svg_p = render_synthesis_route_diagram(
        mol_id="RXN_002",
        final_smiles="C[C@]1(c2nc(CC3CN([C@@H]4CC[C@@H](C#N)C4)C3)no2)CC[C@@H](O)CC1",
        route_info=route_info,
        out_dir=tmp_path,
        template_set="explore",
        show_suptitle=False,
    )
    assert png_p.is_file() and png_p.stat().st_size > 2000
    svg_txt = svg_p.read_text(encoding="utf-8")
    assert "3*" not in svg_txt and "[3*]" not in svg_txt


def test_non_vina_primary_engine_docx_table3_and_fig05_heatmap(tmp_path: Path) -> None:
    for prim_eid, expected_col, unexpected_dup in (
        ("unidock_ad4", "AD4", None),
        ("unidock_vinardo", "Vinardo", "Vinardo"),
    ):
        pdir = _make_rich_project(tmp_path / f"proj_{prim_eid}")
        cfg = StudioConfig.load_yaml(pdir / "run_config.yaml")
        cfg.docking.primary_engine = prim_eid  # type: ignore[assignment]
        cfg.stage5.consensus_engines = [
            "unidock_vina",
            "unidock_vinardo",
            "unidock_ad4",
            "plants_chemplp",
            "openeye_fred",
        ]
        cfg.save_yaml()

        # Patch stage1_validation.json & consensus_docking.csv with all 6 score series
        val_p = pdir / "stage1_target" / "stage1_validation.json"
        val_d = json.loads(val_p.read_text(encoding="utf-8"))
        val_d["primary_engine"] = prim_eid
        val_d["redock_primary_score"] = -9.4 if prim_eid == "unidock_ad4" else -5.8
        val_p.write_text(json.dumps(val_d, indent=2), encoding="utf-8")

        cons_p = pdir / "stage5_redock" / "consensus_docking.csv"
        cdf = pd.read_csv(cons_p)
        cdf["primary_engine"] = prim_eid
        cdf["unidock_ad4_score"] = [-9.4, -11.2, -10.8, -10.5][: len(cdf)]
        cdf["plants_chemplp_score"] = [-84.0, -96.5, -91.2, -89.8][: len(cdf)]
        cdf["openeye_fred_score"] = [-11.5, -15.1, -14.2, -13.7][: len(cdf)]
        prim_series = (
            cdf["unidock_ad4_score"]
            if prim_eid == "unidock_ad4"
            else cdf["vinardo_kcal"]
        )
        cdf["primary_score"] = prim_series
        cdf["delta_primary_vs_ref"] = prim_series - float(prim_series.iloc[0])
        cdf.to_csv(cons_p, index=False)

        cat_p = pdir / "stage5_redock" / "pose_catalog.json"
        cat_d = json.loads(cat_p.read_text(encoding="utf-8"))
        cat_d["primary_engine"] = prim_eid
        for entry in cat_d.get("entries", []):
            entry["primary_engine"] = prim_eid
            entry["primary_score"] = -11.0
        cat_p.write_text(json.dumps(cat_d, indent=2), encoding="utf-8")

        manifest = generate_publication_figures(pdir, render_pymol=False)
        fig_by_id = {f["id"]: f for f in manifest["figures"]}
        # Figure 2 caption must reference the active primary engine, not hardcoded Vina
        fig2_cap = fig_by_id["fig02_gflownet_convergence"]["caption"]
        assert expected_col in fig2_cap
        assert (
            "Top-10 Vina score" not in fig2_cap
            and "Top-10 Vina affinity" not in fig2_cap
        )
        # Figure 5 must render 6-engine heatmap note & valid PNG
        fig5_cap = fig_by_id["fig05_consensus_docking"]["caption"]
        assert "column-normalized" in fig5_cap
        assert (
            pdir / "stage5_redock" / "figures" / "fig05_consensus_docking.png"
        ).is_file()

        docx_p, _ = generate_docx_report(pdir)
        doc = Document(str(docx_p))
        # Locate consensus leaderboard Table 3 (header starts with Rank, ID)
        t3_headers = next(
            [c.text.strip() for c in t.rows[0].cells]
            for t in doc.tables
            if len(t.rows) > 0
            and len(t.rows[0].cells) >= 6
            and t.rows[0].cells[0].text.strip() == "Rank"
            and t.rows[0].cells[1].text.strip() == "ID"
        )
        assert t3_headers[2] == expected_col
        assert t3_headers[3] == "ΔRef"
        assert "Vina" in t3_headers
        assert "LE(Vina)" in t3_headers
        assert t3_headers.index("LE(Vina)") == t3_headers.index("Vina") + 1
        assert t3_headers.count(expected_col) == 1
        if unexpected_dup is not None:
            assert t3_headers.count(unexpected_dup) == 1


def test_interaction_2d_distance_label_clears_pills_and_heteroatoms() -> None:
    from rxnforge.reporting.interaction_2d import _box_overlap_area, _place_distance_label

    # Segment from (0, 0) to (0, 2.0) with a heteroatom box near (0, 0.2)
    # and a residue pill edge right across the midpoint (0, 1.0)
    pill_boxes = [(-0.5, 0.85, 0.5, 1.25)]
    atom_boxes = [(-0.15, -0.1, 0.15, 0.35)]
    coords = np.array([[0.0, 0.0], [0.5, 0.0]], dtype=float)
    placed: list[tuple[float, float, float, float]] = []

    mx, my, dbox = _place_distance_label(
        (0.0, 0.0),
        (0.0, 2.0),
        pill_boxes,
        atom_boxes,
        coords,
        placed,
        compact=True,
    )
    assert np.isfinite(mx) and np.isfinite(my)
    for pb in pill_boxes:
        assert _box_overlap_area(dbox, pb) == 0.0
    for ab in atom_boxes:
        assert _box_overlap_area(dbox, ab) == 0.0
