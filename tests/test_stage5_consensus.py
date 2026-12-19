"""Unit tests for Stage 5 consensus ranking, geometric contacts, PyMOL & report."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

from rxnforge.config import PipelineState, StudioConfig
from rxnforge.preflight import _check_cli_binary
from rxnforge.stages.stage5_redock import (
    _run_gnina_rescore_one,
    compute_consensus_rankings,
    extract_interactions_rdkit_geometric,
    generate_final_report,
    generate_pymol_script,
)


def test_consensus_ranking_with_and_without_gnina() -> None:
    df = pd.DataFrame(
        [
            {
                "mol_id": "A",
                "vina_kcal": -9.5,
                "vinardo_kcal": -7.5,
                "gnina_cnn_affinity": 7.0,
                "gnina_cnn_score": 0.8,
            },
            {
                "mol_id": "B",
                "vina_kcal": -9.0,
                "vinardo_kcal": -8.8,
                "gnina_cnn_affinity": 8.2,
                "gnina_cnn_score": 0.9,
            },
            {
                "mol_id": "REF",
                "vina_kcal": -8.0,
                "vinardo_kcal": -7.0,
                "gnina_cnn_affinity": 6.5,
                "gnina_cnn_score": 0.7,
            },
        ]
    )
    ranked = compute_consensus_rankings(df)
    assert ranked.iloc[0]["mol_id"] == "B"
    assert ranked.iloc[-1]["mol_id"] == "REF"

    # Without Gnina columns populated
    df_no_g = df.drop(columns=["gnina_cnn_affinity", "gnina_cnn_score"])
    ranked_no_g = compute_consensus_rankings(df_no_g)
    assert set(ranked_no_g["consensus_rank"]) == {
        1,
        3,
    }  # A and B tied at mean rank 1.5, REF at 3


def test_rdkit_geometric_interactions_and_pymol_report(tmp_path: Path) -> None:
    rec_pdb = tmp_path / "receptor_clean.pdb"
    rec_pdb.write_text(
        "ATOM      1  N   LEU A  83       0.000   0.000   2.900  1.00 20.00           N\n"
        "ATOM      2  CD1 LEU A  83       2.500   0.000   2.900  1.00 20.00           C\n"
        "END\n",
        encoding="utf-8",
    )

    mol = Chem.MolFromSmiles("CO")
    mol_h = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol_h, AllChem.ETKDGv3())
    conf = mol_h.GetConformer()
    # Place C at (2.5, 0, 0) and O at (0, 0, 0) to guarantee HBond + Hydrophobic contact
    conf.SetAtomPosition(0, (2.5, 0.0, 0.0))
    conf.SetAtomPosition(1, (0.0, 0.0, 0.0))
    lig_sdf = tmp_path / "lead.sdf"
    w = Chem.SDWriter(str(lig_sdf))
    w.write(mol_h)
    w.close()

    inter = extract_interactions_rdkit_geometric(rec_pdb, lig_sdf)
    assert "LEU83.A" in inter
    assert "HBond" in inter["LEU83.A"]
    assert "Hydrophobic" in inter["LEU83.A"]

    pml = generate_pymol_script(
        tmp_path / "vis.pml", rec_pdb, lig_sdf, [("RXN_001", lig_sdf)]
    )
    txt = pml.read_text(encoding="utf-8")
    assert "scene_overview" in txt and "lead_1_RXN_001" in txt

    cfg = StudioConfig.smoke_test_preset(project_dir=tmp_path)
    state = PipelineState.load(tmp_path)
    c_df = compute_consensus_rankings(
        pd.DataFrame(
            [
                {
                    "mol_id": "RXN_001",
                    "vina_kcal": -9.1,
                    "vinardo_kcal": -8.2,
                    "vina_vinardo_rmsd_A": 0.9,
                }
            ]
        )
    )
    rep = generate_final_report(
        tmp_path / "final_report.md",
        config=cfg,
        state=state,
        consensus_df=c_df,
        interaction_df=pd.DataFrame([{"Residue": "LEU83.A", "RXN_001": "HBond"}]),
        interaction_backend="rdkit_geometric",
        lead_records=[{"mol_id": "RXN_001", "canon_smiles": "CO", "vina_kcal": -9.1}],
    )
    assert "PoseRMSD(Å)" in rep.read_text(encoding="utf-8")


def test_gnina_auto_cpu_fallback_on_cuda_error(tmp_path: Path, monkeypatch) -> None:
    import subprocess

    rec = tmp_path / "rec.pdb"
    lig = tmp_path / "lig.sdf"
    rec.write_text("END\n", encoding="utf-8")
    lig.write_text("$$$$\n", encoding="utf-8")

    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(list(cmd))
        if "--no_gpu" not in cmd:
            return subprocess.CompletedProcess(
                cmd, 1, stdout="", stderr="cuDNN initialization failed"
            )
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout="CNNscore: 0.8123\nCNNaffinity: 7.4567\n",
            stderr="",
        )

    monkeypatch.setattr("shutil.which", lambda name: "/fake/gnina")
    monkeypatch.setattr("subprocess.run", fake_run)

    cnn_s, cnn_a, used_cpu = _run_gnina_rescore_one(rec, lig, mode="score_only", cpu=4)
    assert used_cpu is True
    assert cnn_s == 0.8123
    assert cnn_a == 7.4567
    assert len(calls) == 2
    assert "--no_gpu" in calls[1]
    assert "--cpu" in calls[1]


def test_preflight_flags_broken_cli_wrapper(tmp_path: Path) -> None:
    broken_bin = tmp_path / "broken_pymol.sh"
    broken_bin.write_text(
        "#!/bin/sh\n"
        "echo 'broken_pymol.sh: line 4: .: /home/user/.pymol: is a directory' >&2\n"
        "exit 1\n",
        encoding="utf-8",
    )
    broken_bin.chmod(0o755)
    res = _check_cli_binary(
        str(broken_bin),
        "Broken PyMOL",
        "optional",
        "fix it",
        version_flag="-cq",
    )
    assert res.installed is False
    assert res.detail.startswith("BROKEN")
