"""Comprehensive tests for the 5-engine pluggable docking architecture."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from rdkit import Chem
from rdkit.Chem import AllChem

from rxnforge.config import PipelineState, StudioConfig
from rxnforge.docking import (
    ENGINE_ORDER,
    get_docking_engine,
    list_docking_engines,
    normalize_engine_id,
)
from rxnforge.docking.base import write_canonical_modes_sdf
from rxnforge.docking.openeye_adapter import (
    build_fred_command,
    build_openeye_subprocess_env,
    parse_fred_docked_sdf,
)
from rxnforge.docking.plants_adapter import (
    build_plants_config,
    compute_plants_binding_radius,
    parse_plants_bestranking,
)
from rxnforge.docking.unidock_adapter import (
    AD4_STOCK_LIGAND_TYPES,
    UniDockAD4Adapter,
    build_unidock_ad4_command,
    extract_pdbqt_atom_types,
    generate_autogrid4_gpf,
)
from rxnforge.gui.app import create_app
from rxnforge.reporting.docx_report import generate_docx_report
from rxnforge.reporting.figures import _make_fig05_consensus_docking
from rxnforge.stages.stage3_train import UniDockQEDReward
from rxnforge.stages.stage5_redock import (
    compute_consensus_rankings,
    write_pose_catalog,
)


def _make_3d_mol(smiles: str, name: str = "LIG") -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
    mol.SetProp("_Name", name)
    return mol


def test_registry_and_aliases() -> None:
    assert ENGINE_ORDER == (
        "unidock_vina",
        "unidock_vinardo",
        "unidock_ad4",
        "plants_chemplp",
        "openeye_fred",
    )
    assert normalize_engine_id("vina") == "unidock_vina"
    assert normalize_engine_id("vinardo") == "unidock_vinardo"
    assert normalize_engine_id("ad4") == "unidock_ad4"
    assert normalize_engine_id("plants") == "plants_chemplp"
    assert normalize_engine_id("fred") == "openeye_fred"
    with pytest.raises(ValueError):
        normalize_engine_id("unknown_engine")

    av_list = list_docking_engines()
    assert [a.engine_id for a in av_list] == list(ENGINE_ORDER)
    assert get_docking_engine("plants_chemplp").is_kcal_energy is False
    assert get_docking_engine("openeye_fred").is_kcal_energy is False
    assert get_docking_engine("unidock_ad4").is_kcal_energy is True


def test_graceful_unavailable_degradation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "rxnforge.docking.plants_adapter.find_plants_binary",
        lambda custom=None: None,
    )
    monkeypatch.setattr(
        "rxnforge.docking.openeye_adapter.find_openeye_binaries",
        lambda: {"fred": None, "oeomega": None, "spruce": None},
    )
    monkeypatch.setattr(
        "rxnforge.docking.openeye_adapter.find_openeye_license",
        lambda oe_bin_dir=None: None,
    )
    pl_av = get_docking_engine("plants_chemplp").detect_availability()
    fr_av = get_docking_engine("openeye_fred").detect_availability()
    assert pl_av.ready is False
    assert pl_av.missing_hint
    assert fr_av.ready is False
    assert fr_av.license_ok is False
    assert fr_av.missing_hint


def test_ad4_gpf_stock_types_and_cli_and_boron_guard(tmp_path: Path) -> None:
    # Safeguard #1: 13 stock AutoGrid4 types, strictly NO Boron 'B', <= 14 limit
    assert "B" not in AD4_STOCK_LIGAND_TYPES
    assert len(AD4_STOCK_LIGAND_TYPES) <= 14

    rec_pdbqt = tmp_path / "receptor.pdbqt"
    rec_pdbqt.write_text(
        "ATOM      1  CA  ALA A   1       1.000   2.000   3.000"
        "  1.00  0.00     0.000 C \n"
        "ATOM      2  NZ  LYS A   2       2.000   3.000   4.000"
        "  1.00  0.00     0.000 N \n"
        "ATOM      3  O   ALA A   1       3.000   2.000   1.000"
        "  1.00  0.00     0.000 OA\n",
        encoding="utf-8",
    )
    assert extract_pdbqt_atom_types(rec_pdbqt) == {"C", "N", "OA"}

    gpf_path = tmp_path / "receptor.gpf"
    generate_autogrid4_gpf(
        rec_pdbqt,
        [10.5, -2.0, 5.25],
        [20.0, 22.0, 18.0],
        gpf_path,
    )
    gpf_txt = gpf_path.read_text(encoding="utf-8")
    assert "gridcenter 10.500 -2.000 5.250" in gpf_txt
    assert "spacing 0.375" in gpf_txt
    assert "ligand_types " + " ".join(AD4_STOCK_LIGAND_TYPES) in gpf_txt
    assert " B " not in gpf_txt

    # Verify Uni-Dock AD4 CLI uses --scoring ad4 and --maps (NOT --receptor)
    cmd = build_unidock_ad4_command(
        unidock_bin="unidock",
        maps_prefix=tmp_path / "receptor",
        ligand_index=tmp_path / "ligs.txt",
        out_dir=tmp_path / "out",
        search_mode="balance",
        num_modes=5,
        max_gpu_memory_mb=1500,
    )
    assert "--scoring" in cmd and cmd[cmd.index("--scoring") + 1] == "ad4"
    assert "--maps" in cmd
    assert "--receptor" not in cmd

    # Verify boron-containing PDBQT is detected as unmapped atom type
    boron_pdbqt = tmp_path / "boron.pdbqt"
    boron_pdbqt.write_text(
        "ATOM      1  B1  UNL     1       0.000   0.000   0.000"
        "  0.00  0.00     0.000 B \n",
        encoding="utf-8",
    )
    unmapped = set(extract_pdbqt_atom_types(boron_pdbqt)) - set(AD4_STOCK_LIGAND_TYPES)
    assert unmapped == {"B"}
    assert isinstance(get_docking_engine("unidock_ad4"), UniDockAD4Adapter)


def test_plants_config_and_bestranking_parsing(tmp_path: Path) -> None:
    assert compute_plants_binding_radius([20.0, 22.0, 18.0]) == 11.0
    assert compute_plants_binding_radius([10.0, 10.0, 10.0]) == 8.0
    assert compute_plants_binding_radius([50.0, 50.0, 50.0]) == 18.0

    cfg_txt = build_plants_config(
        protein_mol2=tmp_path / "receptor.mol2",
        ligand_mol2=tmp_path / "lig.mol2",
        output_dir=tmp_path / "results",
        center=[1.5, -2.5, 3.0],
        radius=11.0,
        scoring_function="chemplp",
        search_speed="speed2",
        num_modes=5,
    )
    assert "scoring_function chemplp" in cfg_txt
    assert "search_speed speed2" in cfg_txt
    assert "cluster_structures 5" in cfg_txt
    assert "bindingsite_center 1.500 -2.500 3.000" in cfg_txt
    assert "bindingsite_radius 11.000" in cfg_txt

    br_csv = tmp_path / "bestranking.csv"
    br_csv.write_text(
        "LIGAND_ENTRY,TOTAL_SCORE,SCORE_RB_PEN,SCORE_NORM_HEVATOMS\n"
        "lig_entry_00001_conf_01,-94.32,0.5,-3.14\n"
        "lig_entry_00001_conf_02,-88.15,0.4,-2.93\n",
        encoding="utf-8",
    )
    parsed = parse_plants_bestranking(br_csv)
    assert len(parsed) == 2
    assert parsed[0] == ("lig_entry_00001_conf_01", pytest.approx(-94.32))
    assert parsed[1] == ("lig_entry_00001_conf_02", pytest.approx(-88.15))


def test_openeye_env_cli_and_sdf_parsing(tmp_path: Path) -> None:
    # Safeguard #2: OE_LICENSE & OpenEye bin/ injected into subprocess env
    fake_bin = tmp_path / "openeye" / "bin"
    fake_bin.mkdir(parents=True)
    fake_lic = tmp_path / "openeye" / "oe_license.txt"
    fake_lic.write_text("# test license\n", encoding="utf-8")

    env = build_openeye_subprocess_env(
        oe_bin_dir=fake_bin,
        license_path=fake_lic,
    )
    assert env["OE_LICENSE"] == str(fake_lic)
    assert str(fake_bin) in env["PATH"].split(":")

    cmd = build_fred_command(
        fred_bin=str(fake_bin / "fred"),
        receptor_oedu=tmp_path / "receptor.oedu",
        dbase_path=tmp_path / "confs.oeb.gz",
        docked_sdf=tmp_path / "docked.sdf",
        score_file=tmp_path / "scores.txt",
        num_modes=5,
        dock_resolution="High",
    )
    assert "-receptor" in cmd
    assert "-num_poses" in cmd and cmd[cmd.index("-num_poses") + 1] == "5"
    assert "-dock_resolution" in cmd and cmd[cmd.index("-dock_resolution") + 1] == "High"

    # Multi-pose FRED SDF parsing with Chemgauss4 SD tags
    m1 = _make_3d_mol("c1ccccc1C(=O)N", "RXN_001")
    m1.SetProp("FRED Chemgauss4 score", "-11.42")
    m2 = _make_3d_mol("c1ccccc1C(=O)N", "RXN_001")
    m2.SetProp("FRED Chemgauss4 score", "-10.18")
    m3 = _make_3d_mol("CCO", "RXN_002")
    m3.SetProp("FRED Chemgauss4 score", "-6.25")
    docked_sdf = tmp_path / "fred_out.sdf"
    w = Chem.SDWriter(str(docked_sdf))
    for m in (m1, m2, m3):
        w.write(m)
    w.close()

    grouped = parse_fred_docked_sdf(docked_sdf)
    assert set(grouped.keys()) == {"RXN_001", "RXN_002"}
    assert len(grouped["RXN_001"]) == 2
    assert grouped["RXN_001"][0][1] == pytest.approx(-11.42)
    assert grouped["RXN_001"][1][1] == pytest.approx(-10.18)
    assert grouped["RXN_002"][0][1] == pytest.approx(-6.25)


def test_engine_namespaced_oracle_cache_backward_compat(tmp_path: Path) -> None:
    cache_path = tmp_path / "oracle_cache.jsonl"
    # Legacy entry without "engine" field (must be treated as unidock_vina)
    # plus a PLANTS entry for the same SMILES
    cache_path.write_text(
        json.dumps({"smiles": "c1ccccc1", "vina_kcal": -7.5})
        + "\n"
        + json.dumps({"engine": "plants_chemplp", "smiles": "c1ccccc1", "score": -85.4})
        + "\n",
        encoding="utf-8",
    )

    vina_reward = UniDockQEDReward(
        receptor_pdbqt=str(tmp_path / "rec.pdbqt"),
        box_center=[0.0, 0.0, 0.0],
        box_size=[20.0, 20.0, 20.0],
        engine_id="unidock_vina",
        oracle_cache_path=str(cache_path),
    )
    assert vina_reward.raw_metrics["c1ccccc1"]["vina_kcal"] == pytest.approx(-7.5)

    plants_reward = UniDockQEDReward(
        receptor_pdbqt=str(tmp_path / "rec.pdbqt"),
        box_center=[0.0, 0.0, 0.0],
        box_size=[20.0, 20.0, 20.0],
        engine_id="plants_chemplp",
        oracle_cache_path=str(cache_path),
    )
    assert plants_reward.raw_metrics["c1ccccc1"]["score"] == pytest.approx(-85.4)

    ad4_reward = UniDockQEDReward(
        receptor_pdbqt=str(tmp_path / "rec.pdbqt"),
        box_center=[0.0, 0.0, 0.0],
        box_size=[20.0, 20.0, 20.0],
        engine_id="unidock_ad4",
        oracle_cache_path=str(cache_path),
    )
    assert ad4_reward.raw_metrics == {}


def test_multi_engine_consensus_gui_fig05_and_dynamic_citations(tmp_path: Path) -> None:
    pdir = tmp_path / "multi_engine_proj"
    s1 = pdir / "stage1_target"
    s5 = pdir / "stage5_redock"
    all_dir = s5 / "all_poses"
    fig_dir = s5 / "figures"
    for d in (s1, s5, all_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Minimal receptor PDB + crystal ligand SDF
    (s1 / "receptor_clean.pdb").write_text(
        "ATOM      1  N   LEU A  83       1.000   1.000   1.000  1.00 20.00           N\n"
        "ATOM      2  CA  LEU A  83       2.200   1.000   1.000  1.00 20.00           C\n"
        "ATOM      3  C   LEU A  83       2.800   2.300   1.000  1.00 20.00           C\n"
        "ATOM      4  O   LEU A  83       2.100   3.300   1.000  1.00 20.00           O\n"
        "END\n",
        encoding="utf-8",
    )
    ref_mol = _make_3d_mol("c1ccccc1C(=O)N", "REF_LIG")
    w = Chem.SDWriter(str(s1 / "ref_ligand_crystal.sdf"))
    w.write(ref_mol)
    w.close()

    val_payload = {
        "pdb_id": "1KE6",
        "uniprot_id": "P24941",
        "selected_chains": ["A"],
        "ref_ligand": "A:LS2:299",
        "ref_smiles": "c1ccccc1C(=O)N",
        "primary_engine": "plants_chemplp",
        "redock_primary_score": -96.5,
        "redock_vina_kcal": None,
        "rmsd_angstrom": 0.92,
        "status": "PASS",
        "box_center": [1.0, 1.0, 1.0],
        "box_size": [20.0, 20.0, 20.0],
        "redock_modes": [
            {"mode_index": 1, "score": -96.5, "rmsd_to_crystal_A": 0.92},
            {"mode_index": 2, "score": -88.2, "rmsd_to_crystal_A": 2.15},
        ],
    }
    (s1 / "stage1_validation.json").write_text(json.dumps(val_payload), encoding="utf-8")

    cfg = StudioConfig.with_hardware_defaults(project_dir=pdir)
    cfg.stage1.pdb_id = "1KE6"
    cfg.docking.primary_engine = "plants_chemplp"
    # CHEMPLP scores are ~10x larger in magnitude than kcal/mol, so the reward
    # window must be realigned to the engine's own scale. Leaving the kcal
    # default in place saturates normalize_score() at 1.0 for every molecule.
    cfg.sync_reward_window_to_engine()
    assert (cfg.stage3.vina_min_kcal, cfg.stage3.vina_max_kcal) == (-60.0, -120.0)
    cfg.stage5.consensus_engines = ["plants_chemplp", "unidock_vina", "openeye_fred"]
    cfg.save_yaml(pdir / "run_config.yaml")

    state = PipelineState.load(pdir)
    state.mark_completed(1, summary={"rmsd": 0.92}, artifacts={"validation": val_payload})
    state.mark_completed(
        5,
        summary={"primary_engine": "plants_chemplp"},
        artifacts={
            "primary_engine": "plants_chemplp",
            "executed_engines": ["plants_chemplp", "unidock_vina", "openeye_fred"],
        },
    )

    df_raw = pd.DataFrame(
        [
            {
                "mol_id": "REF_LS2",
                "is_reference": True,
                "canon_smiles": "c1ccccc1C(=O)N",
                "primary_engine": "plants_chemplp",
                "primary_score": -96.5,
                "delta_primary_vs_ref": 0.0,
                "vina_kcal": -8.4,
                "delta_vina_vs_ref": 0.0,
                "vina_le": 0.36,
                "plants_chemplp_score": -96.5,
                "openeye_fred_score": -10.8,
                "vina_vinardo_rmsd_A": 1.1,
                "gnina_cnn_score": 0.81,
                "gnina_cnn_affinity": 7.1,
                "posebusters_pass": True,
                "qed": 0.72,
            },
            {
                "mol_id": "RXN_001",
                "is_reference": False,
                "canon_smiles": "Cc1ccccc1C(=O)N",
                "primary_engine": "plants_chemplp",
                "primary_score": -104.2,
                "delta_primary_vs_ref": -7.7,
                "vina_kcal": -9.1,
                "delta_vina_vs_ref": -0.7,
                "vina_le": 0.41,
                "plants_chemplp_score": -104.2,
                "openeye_fred_score": -11.9,
                "vina_vinardo_rmsd_A": 0.95,
                "gnina_cnn_score": 0.88,
                "gnina_cnn_affinity": 7.6,
                "posebusters_pass": True,
                "qed": 0.81,
                "route_steps": 2,
                "reactions": "amide_coupling",
            },
        ]
    )
    cons_df = compute_consensus_rankings(df_raw)
    cons_df.to_csv(s5 / "consensus_docking.csv", index=False)
    assert list(cons_df["mol_id"]) == ["RXN_001", "REF_LS2"]

    # Write canonical multi-mode SDFs for plants_chemplp and openeye_fred
    eng_modes_meta: dict[str, dict[str, list[dict[str, object]]]] = {}
    eng_modes_sdf: dict[str, dict[str, Path]] = {}
    for eid, sc_ref, sc_hit in (
        ("plants_chemplp", -96.5, -104.2),
        ("unidock_vina", -8.4, -9.1),
        ("openeye_fred", -10.8, -11.9),
    ):
        eng_modes_meta[eid] = {}
        eng_modes_sdf[eid] = {}
        for mid, smi, sc_val in (
            ("REF_LS2", "c1ccccc1C(=O)N", sc_ref),
            ("RXN_001", "Cc1ccccc1C(=O)N", sc_hit),
        ):
            m1 = _make_3d_mol(smi, mid)
            m2 = _make_3d_mol(smi, mid)
            ad = get_docking_engine(eid)
            sdf_p = all_dir / f"{mid}_{eid}_modes.sdf"
            modes = write_canonical_modes_sdf(
                [m1, m2],
                [sc_val, sc_val + 1.5],
                out_multi_sdf=sdf_p,
                engine_id=eid,
                scoring_name=ad.scoring_name,
                score_unit=ad.score_unit,
                mol_id=mid,
            )
            eng_modes_meta[eid][mid] = [m.to_catalog_dict() for m in modes]
            eng_modes_sdf[eid][mid] = sdf_p

    cat_path = write_pose_catalog(
        project_dir=pdir,
        config=cfg,
        consensus_df=cons_df,
        receptor_clean_pdb=s1 / "receptor_clean.pdb",
        ref_crystal_sdf=s1 / "ref_ligand_crystal.sdf",
        ref_mol_id="REF_LS2",
        box_center=[1.0, 1.0, 1.0],
        box_size=[20.0, 20.0, 20.0],
        interaction_backend="rdkit",
        vina_modes_meta=eng_modes_meta["unidock_vina"],
        vinardo_modes_meta={},
        vina_modes_sdf_map=eng_modes_sdf["unidock_vina"],
        vinardo_modes_sdf_map={},
        engine_modes_meta=eng_modes_meta,
        engine_modes_sdf_map=eng_modes_sdf,
        primary_engine="plants_chemplp",
        interaction_profiles={
            "REF_LS2": {"LEU83.A": {"HBond"}},
            "RXN_001": {"LEU83.A": {"HBond"}},
        },
        recovery_by_id={"REF_LS2": 100.0, "RXN_001": 100.0},
        interactions_3d_by_id={"REF_LS2": [], "RXN_001": []},
    )
    cat_data = json.loads(cat_path.read_text(encoding="utf-8"))
    assert cat_data["primary_engine"] == "plants_chemplp"
    assert [e["engine_id"] for e in cat_data["available_engines"]] == [
        "plants_chemplp",
        "unidock_vina",
        "openeye_fred",
    ]

    # Safeguard #3: Mixed-scale fig05 (PLANTS ~100 + Vina ~9 + FRED ~12 + GNINA ~7)
    fig5_meta = _make_fig05_consensus_docking(pdir, fig_dir, cat_data)
    assert fig5_meta is not None
    assert "normalized to 0–100%" in fig5_meta["caption"]
    assert (fig_dir / fig5_meta["files"]["png"]).is_file()

    # Dynamic citations: PLANTS + FRED + Vina cited; AD4 & Vinardo omitted
    docx_p, bib_p = generate_docx_report(pdir)
    assert docx_p.is_file() and bib_p.is_file()
    bib_txt = bib_p.read_text(encoding="utf-8")
    assert "korb2009plants" in bib_txt
    assert "mcgann2011fred" in bib_txt
    assert "hawkins2010omega" in bib_txt
    assert "yu2023unidock" in bib_txt
    assert "morris2009autodock4" not in bib_txt
    assert "quiroga2016vinardo" not in bib_txt

    # FastAPI endpoints for multi-engine discovery, poses, contacts, and 2D maps
    app = create_app(recent_registry_path=tmp_path / "recent.json")
    client = TestClient(app)

    r_eng = client.get("/api/docking/engines")
    assert r_eng.status_code == 200
    assert len(r_eng.json()["engines"]) == 5

    r_pose = client.get(
        "/api/poses/RXN_001",
        params={"project_dir": str(pdir), "engine": "plants_chemplp", "mode": 2},
    )
    assert r_pose.status_code == 200
    assert "$$$$" in r_pose.text

    r_fred_c = client.get(
        "/api/poses/contacts",
        params={
            "project_dir": str(pdir),
            "engine": "openeye_fred",
            "mol_id": "RXN_001",
            "mode": 2,
        },
    )
    assert r_fred_c.status_code == 200
    assert r_fred_c.json()["engine"] == "openeye_fred"

    r_2d = client.get(
        "/api/poses/interaction-2d/RXN_001",
        params={
            "project_dir": str(pdir),
            "engine": "openeye_fred",
            "mode": 2,
            "fmt": "svg",
        },
    )
    assert r_2d.status_code == 200
    assert "<svg" in r_2d.text


def test_build_ad4_maps_repairs_zero_charge_receptor_pdbqt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Zero-charge receptor PDBQT must be auto-repaired before calling autogrid4."""
    from rxnforge.docking import unidock_adapter as ua

    zero_rec = tmp_path / "receptor.pdbqt"
    pdbqt_lines = [
        "ATOM      1  N   ALA A   1       1.000   2.000   3.000  1.00  0.00    +0.000 N ",
        "ATOM      2  CA  ALA A   1       2.450   2.000   3.000  1.00  0.00    +0.000 C ",
        "ATOM      3  C   ALA A   1       3.000   3.400   3.000  1.00  0.00    +0.000 C ",
        "ATOM      4  O   ALA A   1       2.300   4.400   3.000  1.00  0.00    +0.000 OA",
        "TER",
    ]
    zero_rec.write_text("\n".join(pdbqt_lines) + "\n", encoding="utf-8")
    ok_before, max_before = ua.has_nonzero_pdbqt_charges(zero_rec)
    assert ok_before is False
    assert max_before == 0.0

    # Stub autogrid4 so we verify build_ad4_maps repairs charges BEFORE calling autogrid4
    maps_dir = tmp_path / "ad4_maps"
    seen_charged: list[bool] = []

    def _fake_ag4(cmd, cwd=None, **_kwargs):
        if Path(cmd[0]).name == "autogrid4":
            local_rec = Path(cwd) / "receptor.pdbqt"
            has_q, max_q = ua.has_nonzero_pdbqt_charges(local_rec)
            seen_charged.append(has_q and max_q > 1e-4)
            # Write stub map files expected by build_ad4_maps
            (Path(cwd) / "receptor.maps.fld").write_text("# fld\n", encoding="utf-8")
            for lt in (*ua.AD4_STOCK_LIGAND_TYPES, "e", "d"):
                (Path(cwd) / f"receptor.{lt}.map").write_text("map\n", encoding="utf-8")

            class _Res:
                returncode = 0
                stdout = ""
                stderr = ""

            return _Res()
        return real_run(cmd, cwd=cwd, **_kwargs)

    import subprocess as _sp

    real_run = _sp.run
    monkeypatch.setattr(ua, "find_autogrid4_binary", lambda: Path("/usr/bin/autogrid4"))
    monkeypatch.setattr(ua.subprocess, "run", _fake_ag4)

    res = ua.build_ad4_maps(
        zero_rec,
        box_center=[2.0, 2.5, 3.0],
        box_size=[20.0, 20.0, 20.0],
        maps_dir=maps_dir,
    )
    assert seen_charged == [True]
    assert Path(res["maps_fld"]).is_file()
    ok_after, max_after = ua.has_nonzero_pdbqt_charges(maps_dir / "receptor.pdbqt")
    assert ok_after is True and max_after > 1e-4
