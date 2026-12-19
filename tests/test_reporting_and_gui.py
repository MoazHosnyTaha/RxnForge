"""Tests for multi-pose export, DOCX/BibTeX reporting, GUI API, and desktop install."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from docx import Document
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image
from rdkit import Chem
from rdkit.Chem import AllChem

from rxnforge.config import PipelineState, StudioConfig
from rxnforge.desktop_install import (
    install_desktop_launcher,
    uninstall_desktop_launcher,
)
from rxnforge.gui.app import (
    _clean_terminal_line,
    _safe_project_file,
    create_app,
)
from rxnforge.reporting.citations import CITATIONS, CitationManager
from rxnforge.reporting.docx_report import generate_docx_report
from rxnforge.stages.stage5_redock import ensure_pose_catalog
from rxnforge.utils.docking import (
    export_all_modes_sdf,
    extract_sdf_mode_block,
    mol_to_pdbqt,
)


def _write_two_mode_pdbqt(dest: Path, smiles: str = "c1ccccc1O") -> None:
    """Create a valid 2-model Uni-Dock style PDBQT with translated second pose."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
    AllChem.MMFFOptimizeMolecule(mol)
    single_pdbqt = dest.parent / "_single.pdbqt"
    mol_to_pdbqt(mol, single_pdbqt)
    body = [
        ln
        for ln in single_pdbqt.read_text(encoding="utf-8").splitlines()
        if not ln.startswith(("MODEL", "ENDMDL"))
    ]
    single_pdbqt.unlink(missing_ok=True)

    # Shift coordinates slightly for MODEL 2 so RMSD > 0
    body2: list[str] = []
    for ln in body:
        if ln.startswith(("ATOM  ", "HETATM")) and len(ln) >= 54:
            x = float(ln[30:38]) + 1.5
            ln = f"{ln[:30]}{x:8.3f}{ln[38:]}"
        body2.append(ln)

    content = "\n".join(
        [
            "MODEL 1",
            "REMARK VINA RESULT:   -8.70      0.000      0.000",
            *body,
            "ENDMDL",
            "MODEL 2",
            "REMARK VINA RESULT:   -8.10      1.500      2.100",
            *body2,
            "ENDMDL",
            "",
        ]
    )
    dest.write_text(content, encoding="utf-8")


def _make_sample_project(tmp_path: Path) -> Path:
    """Build a minimal complete Stages 1–5 project directory for report & GUI tests."""
    pdir = tmp_path / "demo_proj"
    for sub in (
        "stage1_target",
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
    cfg.stage4.run_aizynthfinder = True
    cfg.stage5.run_gnina = True
    cfg.stage5.redock_num_modes = 2
    cfg.save_yaml()

    # Minimal receptor PDB (two pocket residues near origin)
    rec_pdb = pdir / "stage1_target" / "receptor_clean.pdb"
    rec_pdb.write_text(
        "ATOM      1  N   LEU A  83       1.000   1.000   1.000  1.00 20.00           N\n"
        "ATOM      2  CA  LEU A  83       2.200   1.000   1.000  1.00 20.00           C\n"
        "ATOM      3  O   LEU A  83       2.800   2.100   1.000  1.00 20.00           O\n"
        "END\n",
        encoding="utf-8",
    )

    # Crystal reference SDF
    ref_mol = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1O"))
    AllChem.EmbedMolecule(ref_mol, AllChem.ETKDGv3())
    ref_sdf = pdir / "stage1_target" / "ref_ligand_crystal.sdf"
    w = Chem.SDWriter(str(ref_sdf))
    w.write(ref_mol)
    w.close()

    # Stage 1 validation JSON
    (pdir / "stage1_target" / "stage1_validation.json").write_text(
        json.dumps(
            {
                "pdb_id": "1KE6",
                "title": "CDK2 Kinase Test Structure",
                "method": "X-RAY DIFFRACTION",
                "resolution": 2.0,
                "uniprot_id": "P24941",
                "rmsd_angstrom": 1.12,
                "redock_score_kcal": -8.45,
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
                "building_block_count": 5000,
                "bimolecular_reaction_count": 26,
                "unimolecular_reaction_count": 4,
                "total_reaction_rules": 30,
                "max_reactions": 2,
                "content_sha256": "abc1234567890abcdef",
            }
        ),
        encoding="utf-8",
    )

    # Stage 3 convergence PNG + metrics CSV
    img = Image.new("RGB", (320, 200), (245, 248, 255))
    img.save(pdir / "stage3_train" / "convergence_curves.png")
    pd.DataFrame(
        [
            {"step": 5, "mean_docking": -7.1, "top10_docking": -8.0, "mean_qed": 0.65},
            {"step": 20, "mean_docking": -7.9, "top10_docking": -8.7, "mean_qed": 0.72},
        ]
    ).to_csv(pdir / "stage3_train" / "training_metrics.csv", index=False)

    # Stage 4 funnel + route diagrams
    pd.DataFrame(
        [
            {
                "step_order": 1,
                "stage_label": "Raw generated",
                "criterion": "All sampled trajectories",
                "surviving": 80,
                "removed": 0,
                "pct_of_initial": 100.0,
            },
            {
                "step_order": 2,
                "stage_label": "Final diverse top-N",
                "criterion": "Top-N diverse",
                "surviving": 1,
                "removed": 79,
                "pct_of_initial": 1.25,
            },
        ]
    ).to_csv(pdir / "stage4_filter" / "funnel_attrition.csv", index=False)
    img.save(pdir / "stage4_filter" / "routes" / "RXN_001_route.png")
    (pdir / "stage4_filter" / "routes" / "RXN_001_route.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="50"></svg>',
        encoding="utf-8",
    )

    # Stage 5 PDBQTs (for backfill test), mode-1 SDF, consensus CSV & interaction matrix
    for mid in ("REF_LS2", "RXN_001"):
        _write_two_mode_pdbqt(
            pdir / "stage5_redock" / "unidock_vina" / f"{mid}_out.pdbqt"
        )
        _write_two_mode_pdbqt(
            pdir / "stage5_redock" / "unidock_vinardo" / f"{mid}_out.pdbqt"
        )
        w1 = Chem.SDWriter(str(pdir / "stage5_redock" / "poses_vina" / f"{mid}.sdf"))
        w1.write(ref_mol)
        w1.close()

    pd.DataFrame(
        [
            {
                "mol_id": "RXN_001",
                "is_reference": False,
                "consensus_rank": 1,
                "consensus_mean_rank": 1.0,
                "canon_smiles": "c1ccccc1O",
                "vina_kcal": -8.70,
                "delta_vina_vs_ref": -0.35,
                "vina_le": 0.45,
                "vinardo_kcal": -7.90,
                "delta_vinardo_vs_ref": -0.20,
                "vina_vinardo_rmsd_A": 0.62,
                "gnina_cnn_score": 0.88,
                "gnina_cnn_affinity": 7.15,
                "posebusters_pass": True,
                "pb_checks_passed": 24,
                "pb_checks_total": 24,
                "pb_failed_checks": "",
                "qed": 0.78,
                "mw": 312.4,
                "clogp": 2.4,
                "sa_score": 2.1,
                "esol_logs": -3.1,
                "max_tanimoto_known": 0.31,
                "nearest_known_id": "CHEMBL123",
                "aizynth_solved": True,
                "aizynth_steps": 1,
                "aizynth_score": 0.99,
                "route_steps": 1,
                "reactions": "amide_coupling",
                "building_block_ids": "BB_001; BB_002",
            },
            {
                "mol_id": "REF_LS2",
                "is_reference": True,
                "consensus_rank": 2,
                "consensus_mean_rank": 2.0,
                "canon_smiles": "c1ccccc1O",
                "vina_kcal": -8.35,
                "delta_vina_vs_ref": 0.0,
                "vina_le": 0.41,
                "vinardo_kcal": -7.70,
                "delta_vinardo_vs_ref": 0.0,
                "vina_vinardo_rmsd_A": 0.44,
                "gnina_cnn_score": 0.84,
                "gnina_cnn_affinity": 6.90,
                "posebusters_pass": True,
                "pb_checks_passed": 24,
                "pb_checks_total": 24,
                "pb_failed_checks": "",
                "qed": 0.62,
                "mw": 298.1,
                "clogp": 2.1,
                "sa_score": 2.5,
                "esol_logs": -2.8,
                "max_tanimoto_known": 1.0,
                "nearest_known_id": "REF",
                "aizynth_solved": None,
                "aizynth_steps": None,
                "aizynth_score": None,
                "route_steps": None,
                "reactions": "",
                "building_block_ids": "",
            },
        ]
    ).to_csv(pdir / "stage5_redock" / "consensus_docking.csv", index=False)

    pd.DataFrame(
        [{"Residue": "LEU83.A", "REF_LS2": "HBond", "RXN_001": "HBond, Hydrophobic"}]
    ).to_csv(pdir / "stage5_redock" / "interaction_matrix.csv", index=False)

    state = PipelineState.load(pdir)
    state.mark_completed(
        1,
        {
            "receptor_clean_pdb": str(rec_pdb),
            "ref_ligand_crystal_sdf": str(ref_sdf),
            "box_center": [0.0, 0.0, 0.0],
            "box_size": [20.0, 20.0, 20.0],
        },
        {"rmsd_angstrom": 1.12, "status": "PASS"},
    )
    state.mark_completed(2, {}, {"blocks": 5000})
    state.mark_completed(3, {}, {"samples": 80})
    state.mark_completed(
        4,
        {
            "chembl_target_id": "CHEMBL301",
            "known_actives_count": 1815,
            "aizynth_summary": {"solved": 1, "evaluated": 1, "solve_rate_pct": 100.0},
        },
        {"top_n": 1},
    )
    state.mark_completed(
        5,
        {"interaction_backend": "plip", "gnina_ran": True, "vinardo_ran": True},
        {"posebusters_pass": "2/2"},
    )
    return pdir


def test_multipose_export_and_catalog_backfill(tmp_path: Path) -> None:
    pdbqt = tmp_path / "test_out.pdbqt"
    _write_two_mode_pdbqt(pdbqt)
    out_sdf = tmp_path / "test_vina_modes.sdf"

    modes = export_all_modes_sdf(
        pdbqt, out_sdf, scoring_engine="vina", mol_id="TEST1", template_smiles="c1ccccc1O"
    )
    assert out_sdf.is_file()
    assert len(modes) == 2
    assert modes[0]["mode_index"] == 1
    assert modes[0]["affinity_kcal"] == pytest.approx(-8.70)
    assert modes[1]["mode_index"] == 2
    assert modes[1]["rmsd_to_mode1"] > 0.5

    block2 = extract_sdf_mode_block(out_sdf, 2)
    assert block2 is not None
    assert "<MODE>" in block2 and "\n2\n" in block2
    assert extract_sdf_mode_block(out_sdf, 99) is None

    # Test lazy backfill on project without pose_catalog.json
    pdir = _make_sample_project(tmp_path)
    cat_path = ensure_pose_catalog(pdir)
    assert cat_path.is_file()
    cat = json.loads(cat_path.read_text(encoding="utf-8"))
    assert len(cat["entries"]) == 2
    rxn = next(e for e in cat["entries"] if e["mol_id"] == "RXN_001")
    assert len(rxn["vina_modes"]) == 2
    assert len(rxn["vinardo_modes"]) == 2


def test_citation_manager_dynamic_order_and_bibtex(tmp_path: Path) -> None:
    assert "3dmol" in CITATIONS
    assert "pymol" in CITATIONS
    assert "rxnflow" in CITATIONS

    cm = CitationManager()
    assert cm.cite("rcsb_pdb") == "[1]"
    assert cm.cite("unidock", "vina2010", "vinardo") == "[2–4]"
    assert cm.cite("rcsb_pdb") == "[1]"  # stable numbering on repeat
    assert cm.cite("3dmol", "pymol") == "[5,6]"

    refs = cm.render_numbered_references()
    assert len(refs) == 6
    assert "Rego N, Koes D" in refs[4][1]
    assert ".." not in refs[1][1]  # no double periods after journal abbreviations
    assert "gnina" not in set(cm.cited_keys)

    bib = cm.export_bibtex(tmp_path / "references.bib")
    bib_text = bib.read_text(encoding="utf-8")
    assert "@article{rego2015_3dmol" in bib_text
    assert "@misc{pymol_schrodinger" in bib_text
    assert "mcnutt2025gnina13" not in bib_text


def test_docx_report_generation(tmp_path: Path) -> None:
    pdir = _make_sample_project(tmp_path)
    ensure_pose_catalog(pdir)
    docx_path, bib_path = generate_docx_report(
        pdir,
        title="Custom CDK2 Manuscript Report",
        author="Dr. Tester",
        affiliation="Unit Test Institute",
    )
    assert docx_path.is_file() and docx_path.stat().st_size > 10_000
    assert bib_path.is_file()

    doc = Document(str(docx_path))
    table_text = "\n".join(
        cell.text for tbl in doc.tables for row in tbl.rows for cell in row.cells
    )
    full_text = "\n".join(p.text for p in doc.paragraphs) + "\n" + table_text
    assert "Custom CDK2 Manuscript Report" in full_text
    assert "Dr. Tester" in full_text
    assert "Unit Test Institute" in full_text
    assert "1. Executive Summary" in full_text
    assert "2. Materials and Methods" in full_text
    assert "5. References" in full_text
    assert "Rego N, Koes D" in full_text
    assert "GNINA" in full_text
    assert "AiZynthFinder" in full_text
    assert len(doc.tables) >= 4
    # Convergence plot + route diagram embedded
    assert len(doc.inline_shapes) >= 2


def test_fastapi_gui_endpoints_and_security(tmp_path: Path) -> None:
    pdir = _make_sample_project(tmp_path)
    app = create_app(default_project_dir=pdir)
    client = TestClient(app)

    assert client.get("/").status_code == 200
    assert client.get("/static/vendor/3Dmol-min.js").status_code == 200

    health = client.get("/api/health").json()
    assert health["status"] == "ok"

    hw = client.get("/api/hardware").json()
    assert hw["cpu_cores"] >= 1

    loaded = client.get("/api/projects/load", params={"project_dir": str(pdir)})
    assert loaded.status_code == 200
    assert loaded.json()["config"]["stage1"]["pdb_id"] == "1KE6"

    cat = client.get("/api/poses/catalog", params={"project_dir": str(pdir)})
    assert cat.status_code == 200
    assert len(cat.json()["entries"]) == 2

    rec = client.get("/api/poses/receptor", params={"project_dir": str(pdir)})
    assert rec.status_code == 200 and "ATOM" in rec.text

    pose1 = client.get(
        "/api/poses/RXN_001",
        params={"project_dir": str(pdir), "engine": "vina", "mode": 1},
    )
    assert pose1.status_code == 200 and "<MODE>" in pose1.text and "\n1\n" in pose1.text

    pose2 = client.get(
        "/api/poses/RXN_001",
        params={"project_dir": str(pdir), "engine": "vina", "mode": 2},
    )
    assert pose2.status_code == 200 and "<MODE>" in pose2.text and "\n2\n" in pose2.text

    rep = client.post(
        "/api/report/docx",
        json={"project_dir": str(pdir), "title": "API Generated Report"},
    )
    assert rep.status_code == 200
    assert rep.json()["docx_size_kb"] > 10

    dl = client.get("/api/report/download/docx", params={"project_dir": str(pdir)})
    assert dl.status_code == 200 and len(dl.content) > 10_000

    # Path traversal security tests
    bad = client.get(
        "/api/poses/..%2F..%2Fetc%2Fpasswd",
        params={"project_dir": str(pdir)},
    )
    assert bad.status_code in (400, 403, 404)

    with pytest.raises(HTTPException):
        _safe_project_file(pdir, tmp_path / "outside.txt")


def test_desktop_launcher_install_and_uninstall(tmp_path: Path) -> None:
    (tmp_path / "Desktop").mkdir()
    result = install_desktop_launcher(
        home_dir=tmp_path,
        python_executable="/opt/cabs/bin/python",
        refresh_caches=False,
    )
    wrapper = Path(result["wrapper"])
    desktop = Path(result["app_desktop"])
    shortcut = Path(result["desktop_shortcut"])

    assert wrapper.is_file()
    assert "/opt/cabs/bin/python" in wrapper.read_text(encoding="utf-8")
    assert desktop.is_file()
    d_text = desktop.read_text(encoding="utf-8")
    assert "Name=RxnForge" in d_text
    assert "StartupWMClass=RxnForge" in d_text
    assert shortcut.is_file()
    assert Path(result["icon_png"]).is_file()
    assert Path(result["icon_svg"]).is_file()

    removed = uninstall_desktop_launcher(home_dir=tmp_path)
    assert len(removed) == 5
    assert not wrapper.exists()
    assert not desktop.exists()
    assert not shortcut.exists()


def test_verify_smi_and_clean_terminal_line(tmp_path: Path) -> None:
    assert _clean_terminal_line("\x1b[32mStep 1\x1b[0m\n") == "Step 1"
    assert _clean_terminal_line("⠋ Loading\rStage 1 Done\n") == "Stage 1 Done"
    assert _clean_terminal_line("   ⠋  \n") is None

    app = create_app()
    client = TestClient(app)

    custom_smi = tmp_path / "custom.smi"
    custom_smi.write_text("CCO BB1\nc1ccccc1O BB2\n", encoding="utf-8")

    ok_res = client.post(
        "/api/stage2/verify-smi", json={"block_smi_path": str(custom_smi)}
    )
    assert ok_res.status_code == 200
    body = ok_res.json()
    assert body["exists"] and body["valid"]
    assert body["line_count"] == 2
    assert body["is_demo_5k"] is False

    miss_res = client.post(
        "/api/stage2/verify-smi",
        json={"block_smi_path": str(tmp_path / "does_not_exist.smi")},
    )
    assert miss_res.status_code == 200
    assert miss_res.json()["exists"] is False


def test_interactions_3d_catalog_and_live_mode_contacts(tmp_path: Path) -> None:
    pdir = _make_sample_project(tmp_path)
    cat_path = ensure_pose_catalog(pdir, force_refresh=True)
    cat = json.loads(cat_path.read_text(encoding="utf-8"))
    assert cat["schema_version"] == "1.2"
    rxn = next(e for e in cat["entries"] if e["mol_id"] == "RXN_001")
    assert "interactions_3d" in rxn

    app = create_app(default_project_dir=pdir)
    client = TestClient(app)

    c1 = client.get(
        "/api/poses/contacts",
        params={
            "project_dir": str(pdir),
            "mol_id": "RXN_001",
            "engine": "vina",
            "mode": 1,
        },
    )
    assert c1.status_code == 200
    assert "interactions_3d" in c1.json()

    c2 = client.get(
        "/api/poses/contacts",
        params={
            "project_dir": str(pdir),
            "mol_id": "RXN_001",
            "engine": "vina",
            "mode": 2,
        },
    )
    assert c2.status_code == 200
    assert c2.json()["source"] == "geometric_live"


def test_pipeline_run_from_external_cwd_streams_logs_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulate Ubuntu desktop launch (cwd != repo root) and verify no deadlock."""
    import time

    outside_cwd = tmp_path / "simulated_home"
    outside_cwd.mkdir()
    monkeypatch.chdir(outside_cwd)

    proj_dir = tmp_path / "ext_proj"
    app = create_app()
    client = TestClient(app)

    # 1. Invalid config must fail loudly with 422
    bad_cfg = StudioConfig.with_hardware_defaults(project_dir=proj_dir).to_dict()
    bad_cfg["stage3"]["vina_max_kcal"] = -2.0  # invalid (>= vina_min_kcal=-6.0)
    bad_res = client.post(
        "/api/pipeline/run",
        json={
            "project_dir": str(proj_dir),
            "mode": "stage",
            "stage": 1,
            "config": bad_cfg,
        },
    )
    assert bad_res.status_code == 422

    # 2. Valid run with relative block_smi_path auto-saves absolute paths & returns fast
    good_cfg = StudioConfig.with_hardware_defaults(project_dir=proj_dir).to_dict()
    good_cfg["stage2"]["block_smi_path"] = "data/building_blocks/example_5k.smi"
    # Stage 5 without Stage 4 finishes fast with a clear non-zero exit & logged error
    run_res = client.post(
        "/api/pipeline/run",
        json={
            "project_dir": str(proj_dir),
            "mode": "stage",
            "stage": 5,
            "config": good_cfg,
        },
    )
    assert run_res.status_code == 200
    assert run_res.json()["pid"] is not None

    saved_cfg = StudioConfig.load_yaml(proj_dir / "run_config.yaml")
    assert Path(saved_cfg.project_dir).is_absolute()
    assert Path(saved_cfg.stage2.block_smi_path).is_absolute()

    # Wait briefly for subprocess output and verify both HTTP polling and WebSocket
    deadline = time.monotonic() + 8.0
    collected: list[str] = []
    since = 0
    while time.monotonic() < deadline:
        poll = client.get(
            "/api/pipeline/logs",
            params={"project_dir": str(proj_dir), "since": since},
        )
        assert poll.status_code == 200
        data = poll.json()
        collected.extend(data["lines"])
        since = data["next_since"]
        if not data["runner"]["running"] and len(collected) >= 2:
            break
        time.sleep(0.25)

    assert len(collected) >= 2
    assert any("[CMD " in ln for ln in collected)

    with client.websocket_connect(f"/ws/logs?project_dir={proj_dir}") as ws:
        init_msg = ws.receive_json()
        assert init_msg["type"] == "init"
        assert len(init_msg["lines"]) >= 1

    client.post("/api/pipeline/cancel")


def test_external_project_registry_unmounted_and_remove(tmp_path: Path) -> None:
    reg_file = tmp_path / "recent_projects.json"
    ext_root = tmp_path / "ext_drive"
    ext_root.mkdir()
    ext_proj = _make_sample_project(ext_root)
    ext_proj_resolved = str(ext_proj.resolve())

    app = create_app(recent_registry_path=reg_file)
    client = TestClient(app)

    # Load external project -> registers in recent_projects.json & persists last_active
    load_res = client.get("/api/projects/load", params={"project_dir": str(ext_proj)})
    assert load_res.status_code == 200
    assert reg_file.is_file()
    reg_data = json.loads(reg_file.read_text(encoding="utf-8"))
    assert reg_data["last_active_project"] == ext_proj_resolved

    # Verify external project appears in GET /api/projects with is_external=True
    list_res = client.get("/api/projects")
    assert list_res.status_code == 200
    body = list_res.json()
    assert body["last_active_project"] == ext_proj_resolved
    ext_entry = next(p for p in body["projects"] if p["project_dir"] == ext_proj_resolved)
    assert ext_entry["is_external"] is True
    assert ext_entry["mounted"] is True
    assert ext_entry["pdb_id"] == "1KE6"

    # Serve files from external project cleanly
    rec = client.get("/api/poses/receptor", params={"project_dir": str(ext_proj)})
    assert rec.status_code == 200 and "ATOM" in rec.text

    # Inject an unmounted external drive path into recent_projects.json
    offline_path = "/media/fakeuser/OFFLINE_DISK/OldCampaign"
    reg_data["projects"].append(
        {
            "path": offline_path,
            "name": "OldCampaign",
            "target_pdb": "5IJ7",
            "last_opened": "2026-01-01T00:00:00+00:00",
        }
    )
    reg_file.write_text(json.dumps(reg_data, indent=2), encoding="utf-8")

    list_res2 = client.get("/api/projects")
    assert list_res2.status_code == 200
    offline_entry = next(
        p for p in list_res2.json()["projects"] if p["project_dir"] == offline_path
    )
    assert offline_entry["mounted"] is False
    assert offline_entry["is_external"] is True

    # Loading an unmounted external path fails cleanly (404) & keeps last_active intact
    bad_load = client.get("/api/projects/load", params={"project_dir": offline_path})
    assert bad_load.status_code == 404
    reg_after_bad = json.loads(reg_file.read_text(encoding="utf-8"))
    assert reg_after_bad["last_active_project"] == ext_proj_resolved

    # Remove external project from recent list WITHOUT deleting disk files
    rem_res = client.post(
        "/api/projects/remove-recent",
        json={"project_dir": str(ext_proj)},
    )
    assert rem_res.status_code == 200
    assert rem_res.json()["removed"] is True
    assert (ext_proj / "run_config.yaml").is_file()

    list_res3 = client.get("/api/projects")
    assert all(
        p["project_dir"] != ext_proj_resolved for p in list_res3.json()["projects"]
    )


def test_hardware_active_mount_and_about_endpoint(tmp_path: Path) -> None:
    reg_file = tmp_path / "recent_projects.json"
    app = create_app(recent_registry_path=reg_file)
    client = TestClient(app)

    nested_future_dir = tmp_path / "not_created_yet" / "campaign_1"
    hw_res = client.get("/api/hardware", params={"project_dir": str(nested_future_dir)})
    assert hw_res.status_code == 200
    hw = hw_res.json()
    assert hw["disk_free_gb"] > 0
    assert hw["disk_total_gb"] > 0
    assert hw["disk_mount_label"]
    assert Path(hw["disk_checked_path"]) == tmp_path.resolve()

    about_res = client.get("/api/about")
    assert about_res.status_code == 200
    about = about_res.json()
    assert about["version"] == "1.0.0"
    assert isinstance(about["tools"], list)
    assert any(t["name"] == "RDKit" for t in about["tools"])
    assert "@article{" in about["bibtex"]
    assert "RxnForge" in about["software_summary"]


def test_fs_browse_and_mkdir_safety(tmp_path: Path) -> None:
    reg_file = tmp_path / "recent_projects.json"
    browse_root = tmp_path / "browse_root"
    browse_root.mkdir()
    (browse_root / "Campaigns").mkdir()
    (browse_root / ".hidden_dir").mkdir()
    (browse_root / "lost+found").mkdir()
    (browse_root / "$RECYCLE.BIN").mkdir()
    (browse_root / "System Volume Information").mkdir()
    (browse_root / "enamine_10k.smi").write_text("CCO BB1\n", encoding="utf-8")
    (browse_root / "actives.sdf").write_text("$$$$\n", encoding="utf-8")
    (browse_root / "notes.txt").write_text("c1ccccc1 BB2\n", encoding="utf-8")
    (browse_root / "ignore.log").write_text("log\n", encoding="utf-8")
    (browse_root / ".hidden.smi").write_text("C BB0\n", encoding="utf-8")

    app = create_app(recent_registry_path=reg_file)
    client = TestClient(app)

    # mode=smi filters dotfiles, system dirs, and non-.smi/.txt files
    res_smi = client.get(
        "/api/fs/browse", params={"path": str(browse_root), "mode": "smi"}
    )
    assert res_smi.status_code == 200
    data_smi = res_smi.json()
    dir_names = [d["name"] for d in data_smi["directories"]]
    file_names = [f["name"] for f in data_smi["files"]]
    assert dir_names == ["Campaigns"]
    assert set(file_names) == {"enamine_10k.smi", "notes.txt"}
    assert all(f["size_human"] for f in data_smi["files"])
    assert len(data_smi["quick_roots"]) >= 1
    assert len(data_smi["breadcrumbs"]) >= 1

    # mode=actives includes .smi and .sdf only
    res_act = client.get(
        "/api/fs/browse", params={"path": str(browse_root), "mode": "actives"}
    )
    assert res_act.status_code == 200
    assert {f["name"] for f in res_act.json()["files"]} == {
        "enamine_10k.smi",
        "actives.sdf",
    }

    # mode=dir lists directories only
    res_dir = client.get(
        "/api/fs/browse", params={"path": str(browse_root), "mode": "dir"}
    )
    assert res_dir.status_code == 200
    assert res_dir.json()["files"] == []
    assert [d["name"] for d in res_dir.json()["directories"]] == ["Campaigns"]

    # mkdir creates safe subfolder and rejects traversal/invalid names
    mk_ok = client.post(
        "/api/fs/mkdir",
        json={"parent_path": str(browse_root), "folder_name": "New_Campaign_01"},
    )
    assert mk_ok.status_code == 200
    assert (browse_root / "New_Campaign_01").is_dir()

    for bad_name in ("../escape", "a/b", ".hidden", "", ".."):
        mk_bad = client.post(
            "/api/fs/mkdir",
            json={"parent_path": str(browse_root), "folder_name": bad_name},
        )
        assert mk_bad.status_code in (400, 422)
