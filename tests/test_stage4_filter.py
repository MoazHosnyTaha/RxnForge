"""Unit tests for Stage 4 filtering, clustering, novelty, ADMET, funnel & routes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from rxnforge.config import StudioConfig
from rxnforge.gui.app import create_app
from rxnforge.stages import stage4_filter as s4_mod
from rxnforge.stages.stage4_filter import (
    FunnelTracker,
    _evaluate_candidate_worker,
    butina_cluster_best_reps,
    compute_novelty_against_known,
    fetch_chembl_known_actives,
    find_aizynth_config,
    merge_external_admet_csv,
    parse_aizynth_output,
    parse_chembl_id_list,
    parse_rxnflow_trajectory,
    render_synthesis_route_diagram,
    resolve_chembl_targets,
)


def test_evaluate_candidate_alerts_and_physchem() -> None:
    # Clean drug-like molecule (caffeine — zero PAINS/Brenk alerts)
    clean = _evaluate_candidate_worker(
        (0, "Cn1cnc2c1c(=O)n(C)c(=O)n2C", -8.2, True, True, False)
    )
    assert clean is not None
    assert clean["alert_pass"] is True
    assert clean["ligand_efficiency"] is not None and clean["ligand_efficiency"] > 0.5
    assert clean["qed"] > 0.5

    # Rhodanine PAINS alert molecule
    pains = _evaluate_candidate_worker(
        (1, "O=C1NC(=S)S/C1=C\\c2ccccc2", -8.5, True, True, False)
    )
    assert pains is not None
    assert pains["alert_pass"] is False
    assert pains["alerts"]


def test_butina_clustering_retains_best_scoring_representative() -> None:
    records = [
        {"canon_smiles": "Cc1ccc(C(=O)Nc2ccccc2)cc1", "vina_kcal": -8.0, "qed": 0.8},
        {"canon_smiles": "CCc1ccc(C(=O)Nc2ccccc2)cc1", "vina_kcal": -9.5, "qed": 0.78},
        {"canon_smiles": "O=C(O)c1ccnc(N2CCOCC2)c1", "vina_kcal": -7.2, "qed": 0.85},
    ]
    reps = butina_cluster_best_reps(records, tanimoto_cutoff=0.50, num_workers=1)
    assert len(reps) == 2
    assert reps[0]["vina_kcal"] == -9.5
    assert reps[0]["cluster_size"] == 2


def test_novelty_and_external_admet_merge(tmp_path: Path) -> None:
    records = [
        {
            "mol_id": "RXN_001",
            "canon_smiles": "Cc1ccc(C(=O)Nc2ccccc2)cc1",
            "vina_kcal": -9.0,
        },
        {"mol_id": "RXN_002", "canon_smiles": "CN1CCN(c2ncccn2)CC1", "vina_kcal": -8.5},
    ]
    known = [("Cc1ccc(C(=O)Nc2ccccc2)cc1", "CHEMBL1")]
    compute_novelty_against_known(records, known, num_workers=1)
    assert records[0]["max_tanimoto_known"] == 1.0
    assert records[1]["max_tanimoto_known"] < 0.45

    admet_csv = tmp_path / "admetlab3.csv"
    pd.DataFrame(
        [
            {
                "ID": "RXN_001",
                "SMILES": "Cc1ccc(C(=O)Nc2ccccc2)cc1",
                "hERG": 0.92,
                "AMES": 0.1,
                "DILI": 0.2,
            },
            {
                "ID": "RXN_002",
                "SMILES": "CN1CCN(c2ncccn2)CC1",
                "hERG": 0.15,
                "AMES": 0.1,
                "DILI": 0.2,
            },
        ]
    ).to_csv(admet_csv, index=False)

    kept, matched = merge_external_admet_csv(records, admet_csv, herg_max=0.7)
    assert matched == 2
    assert [r["mol_id"] for r in kept] == ["RXN_002"]


def test_funnel_tracker_accounting_and_exports(tmp_path: Path) -> None:
    funnel = FunnelTracker()
    funnel.record("Initial", 1000, "Raw samples")
    funnel.record("Deduplicated", 800, "Canonical SMILES")
    funnel.record("Alerts Clean", 600, "PAINS+Brenk")
    files = funnel.save_all(tmp_path)

    df = funnel.to_dataframe()
    assert list(df["surviving"]) == [1000, 800, 600]
    assert list(df["removed"]) == [0, 200, 200]
    assert list(df["pct_of_initial"]) == [100.0, 80.0, 60.0]
    assert files["csv"].is_file()
    assert "| 3 | Alerts Clean |" in files["md"].read_text(encoding="utf-8")
    assert r"\begin{tabular}" in files["tex"].read_text(encoding="utf-8")


def test_parse_rxnflow_v2_trajectory_and_render_route(tmp_path: Path) -> None:
    traj = [
        {
            "action_type": "FIRST_SYNTHON",
            "reaction": "first_synthon",
            "product_smiles": "CC(=O)[1*]",
            "synthon_id": "S1",
            "building_blocks": [{"id": "ZINC001", "smiles": "CC(=O)O"}],
        },
        {
            "action_type": "BIRXN_BRICK",
            "reaction": "amide_coupling",
            "product_smiles": "CC(=O)Nc1ccccc1",
            "synthon_id": "S2",
            "building_blocks": [{"id": "ZINC002", "smiles": "Nc1ccccc1"}],
        },
    ]
    info = parse_rxnflow_trajectory(traj)
    assert info["step_count"] == 1
    assert info["reactions"] == ["amide_coupling"]
    assert [b["id"] for b in info["building_blocks"]] == ["ZINC001", "ZINC002"]

    png_p, svg_p = render_synthesis_route_diagram(
        "RXN_001", "CC(=O)Nc1ccccc1", info, tmp_path
    )
    assert png_p.is_file() and png_p.stat().st_size > 500
    assert svg_p.is_file() and svg_p.stat().st_size > 500


def test_aizynth_config_discovery_and_table_json_gz_parsing(tmp_path: Path) -> None:
    import gzip
    import json

    cfg = tmp_path / "config.yml"
    cfg.write_text("stock:\n  zinc: zinc_stock.hdf5\n", encoding="utf-8")
    assert find_aizynth_config(str(cfg)) == cfg.resolve()

    out_gz = tmp_path / "out.json.gz"
    table_payload = {
        "schema": {"fields": [{"name": "index"}, {"name": "target"}]},
        "data": [
            {
                "index": 0,
                "target": "CC(=O)Nc1ccccc1",
                "is_solved": True,
                "number_of_steps": 1,
                "top_score": 0.9941,
            },
            {
                "index": 1,
                "target": "CN1CCN(c2ncccn2)CC1",
                "is_solved": False,
                "number_of_steps": 3,
                "top_score": 0.42,
            },
        ],
    }
    with gzip.open(out_gz, "wt", encoding="utf-8") as fh:
        json.dump(table_payload, fh)

    parsed = parse_aizynth_output(out_gz, ["CC(=O)Nc1ccccc1", "CN1CCN(c2ncccn2)CC1"])
    assert len(parsed) == 2
    assert parsed[0]["aizynth_solved"] is True
    assert parsed[0]["aizynth_steps"] == 1
    assert parsed[0]["aizynth_score"] == 0.9941
    assert parsed[1]["aizynth_solved"] is False
    assert parsed[1]["aizynth_steps"] == 3


def test_stage4_config_novelty_backward_compat(tmp_path: Path) -> None:
    cfg = StudioConfig.smoke_test_preset(project_dir=tmp_path)
    raw = cfg.to_dict()
    # Simulate an older run_config.yaml without novelty_source_mode
    raw["stage4"].pop("novelty_source_mode", None)
    raw["stage4"].pop("novelty_uniprot_id", None)
    raw["stage4"].pop("novelty_chembl_ids", None)
    raw["stage4"].pop("novelty_include_complexes", None)
    raw["stage4"]["novelty_source"] = "local_file"

    loaded = StudioConfig.from_dict(raw)
    assert loaded.stage4.novelty_source_mode == "local_file"
    assert loaded.stage4.novelty_source == "local_file"
    assert loaded.stage4.novelty_include_complexes is False

    raw["stage4"]["novelty_source"] = "chembl_auto"
    loaded_auto = StudioConfig.from_dict(raw)
    assert loaded_auto.stage4.novelty_source_mode == "auto"


def test_resolve_chembl_targets_chimeric_auto_and_complexes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Mock ChEMBL API: G1KPH4 has 0 targets; Q15910 has SINGLE PROTEIN + PROTEIN COMPLEX
    def fake_get(url: str, params: dict[str, Any] | None = None, **_: Any) -> Any:
        params = params or {}

        class _Resp:
            status_code = 200

            def __init__(self, payload: dict[str, Any]) -> None:
                self._p = payload

            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict[str, Any]:
                return self._p

        if url.endswith("/target.json"):
            acc = params.get("target_components__accession")
            if acc == "G1KPH4":
                return _Resp(
                    {
                        "targets": [
                            {
                                "target_chembl_id": "CHEMBL9999999",
                                "pref_name": "EZH2 ortholog",
                                "organism": "Anolis carolinensis",
                                "target_type": "SINGLE PROTEIN",
                            }
                        ]
                    }
                )
            if acc == "Q15910":
                return _Resp(
                    {
                        "targets": [
                            {
                                "target_chembl_id": "CHEMBL2189110",
                                "pref_name": "Histone-lysine N-methyltransferase EZH2",
                                "organism": "Homo sapiens",
                                "target_type": "SINGLE PROTEIN",
                            },
                            {
                                "target_chembl_id": "CHEMBL3137286",
                                "pref_name": "EZH2/SUZ12/EED complex",
                                "organism": "Homo sapiens",
                                "target_type": "PROTEIN COMPLEX",
                            },
                            {
                                "target_chembl_id": "CHEMBL6066550",
                                "pref_name": "PRC2 5-subunit complex",
                                "organism": "Homo sapiens",
                                "target_type": "PROTEIN COMPLEX",
                            },
                        ]
                    }
                )
            return _Resp({"targets": []})

        if url.endswith("/activity.json"):
            tid = params.get("target_chembl_id")
            counts = {
                "CHEMBL9999999": 0,
                "CHEMBL2189110": 1976,
                "CHEMBL3137286": 1126,
                "CHEMBL6066550": 377,
            }
            return _Resp({"page_meta": {"total_count": counts.get(tid, 0)}})

        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(s4_mod.requests, "get", fake_get)

    # Auto mode skips 0-active G1KPH4 and picks human CHEMBL2189110
    res = resolve_chembl_targets(
        ["G1KPH4", "Q15910"],
        mode="auto",
        include_complexes=False,
        min_pchembl=6.0,
    )
    assert res["resolution_source"] == "auto"
    assert len(res["resolved_targets"]) == 1
    assert res["resolved_targets"][0]["chembl_id"] == "CHEMBL2189110"
    assert res["resolved_targets"][0]["active_count"] == 1976
    assert res["warning"] == ""

    # Enabling include_complexes also brings in active human PROTEIN COMPLEX targets
    res_cx = resolve_chembl_targets(
        ["G1KPH4", "Q15910"],
        mode="auto",
        include_complexes=True,
        min_pchembl=6.0,
    )
    cx_ids = [t["chembl_id"] for t in res_cx["resolved_targets"]]
    assert cx_ids == ["CHEMBL2189110", "CHEMBL3137286", "CHEMBL6066550"]


def test_manual_uniprot_and_multi_chembl_merge_deduplicate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert parse_chembl_id_list("chembl2189110, CHEMBL6066550; CHEMBL2189110") == [
        "CHEMBL2189110",
        "CHEMBL6066550",
    ]
    with pytest.raises(ValueError):
        parse_chembl_id_list("NOT_A_CHEMBL_ID")

    def fake_get(url: str, params: dict[str, Any] | None = None, **_: Any) -> Any:
        params = params or {}

        class _Resp:
            status_code = 200

            def __init__(self, payload: dict[str, Any]) -> None:
                self._p = payload

            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict[str, Any]:
                return self._p

        if "/target/CHEMBL2189110.json" in url:
            return _Resp(
                {
                    "target_chembl_id": "CHEMBL2189110",
                    "pref_name": "EZH2",
                    "organism": "Homo sapiens",
                    "target_type": "SINGLE PROTEIN",
                }
            )
        if "/target/CHEMBL6066550.json" in url:
            return _Resp(
                {
                    "target_chembl_id": "CHEMBL6066550",
                    "pref_name": "PRC2 Complex",
                    "organism": "Homo sapiens",
                    "target_type": "PROTEIN COMPLEX",
                }
            )
        if url.endswith("/target.json"):
            return _Resp(
                {
                    "targets": [
                        {
                            "target_chembl_id": "CHEMBL2189110",
                            "pref_name": "EZH2",
                            "organism": "Homo sapiens",
                            "target_type": "SINGLE PROTEIN",
                        }
                    ]
                }
            )
        if url.endswith("/activity.json"):
            tid = params.get("target_chembl_id")
            if params.get("limit") == 1:
                return _Resp({"page_meta": {"total_count": 2}})
            if tid == "CHEMBL2189110":
                return _Resp(
                    {
                        "activities": [
                            {"canonical_smiles": "CCO", "molecule_chembl_id": "CHEMBL1"},
                            {
                                "canonical_smiles": "c1ccccc1",
                                "molecule_chembl_id": "CHEMBL2",
                            },
                        ],
                        "page_meta": {"next": None},
                    }
                )
            return _Resp(
                {
                    "activities": [
                        # Non-canonical duplicate of CCO -> must deduplicate!
                        {"canonical_smiles": "OCC", "molecule_chembl_id": "CHEMBL1_DUP"},
                        {"canonical_smiles": "CCN", "molecule_chembl_id": "CHEMBL3"},
                    ],
                    "page_meta": {"next": None},
                }
            )
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(s4_mod.requests, "get", fake_get)

    res_u = resolve_chembl_targets(mode="uniprot", manual_uniprot="Q15910")
    assert res_u["resolution_source"] == "manual_uniprot"
    assert res_u["resolved_targets"][0]["chembl_id"] == "CHEMBL2189110"

    res_c = resolve_chembl_targets(
        mode="chembl", manual_chembl_ids="CHEMBL2189110, CHEMBL6066550"
    )
    assert res_c["resolution_source"] == "manual_chembl"
    tids = [t["chembl_id"] for t in res_c["resolved_targets"]]
    assert tids == ["CHEMBL2189110", "CHEMBL6066550"]

    out_smi = tmp_path / "known.smi"
    pairs = fetch_chembl_known_actives(tids, out_smi, min_pchembl=6.0)
    assert len(pairs) == 3  # CCO + c1ccccc1 + CCN (OCC deduplicated)
    meta = json.loads(out_smi.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert meta["target_ids"] == ["CHEMBL2189110", "CHEMBL6066550"]
    assert meta["unique_count"] == 3


def test_api_verify_chembl_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_resolve(*args: Any, **kwargs: Any) -> dict[str, Any]:
        mode = kwargs.get("mode", "auto")
        if mode == "chembl" and kwargs.get("manual_chembl_ids") == "BAD_ID":
            raise ValueError("Invalid ChEMBL Target ID 'BAD_ID'.")
        return {
            "resolution_source": "manual_uniprot" if mode == "uniprot" else "auto",
            "queried_uniprot_ids": ["Q15910"],
            "resolved_targets": [
                {
                    "chembl_id": "CHEMBL2189110",
                    "pref_name": "Histone-lysine N-methyltransferase EZH2",
                    "organism": "Homo sapiens",
                    "target_type": "SINGLE PROTEIN",
                    "active_count": 1976,
                }
            ],
            "candidates": [],
            "warning": "",
        }

    from rxnforge.gui import app as gui_app_mod

    monkeypatch.setattr(gui_app_mod, "resolve_chembl_targets", fake_resolve)
    app = create_app(default_project_dir=tmp_path)
    client = TestClient(app)

    r_ok = client.post(
        "/api/stage4/verify-chembl",
        json={"mode": "uniprot", "uniprot_id": "Q15910", "pchembl_cutoff": 6.0},
    )
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["total_activity_records"] == 1976
    assert body["resolved_targets"][0]["chembl_id"] == "CHEMBL2189110"

    r_bad = client.post(
        "/api/stage4/verify-chembl",
        json={"mode": "chembl", "chembl_ids": "BAD_ID"},
    )
    assert r_bad.status_code == 400
