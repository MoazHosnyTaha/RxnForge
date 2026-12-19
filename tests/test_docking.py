"""Unit tests for Uni-Dock parsing, pH 7.4 protonation, PDBQT prep, and reward guard."""

from __future__ import annotations

import math
from pathlib import Path

from rxnforge.stages.stage3_train import REWARD_FLOOR, normalize_vina_score
from rxnforge.utils.docking import (
    compute_symmetry_rmsd,
    mol_to_pdbqt,
    parse_unidock_pdbqt,
    pdbqt_to_rdkit_mols,
    prepare_ligand_3d_mol,
    protonate_smiles_at_ph,
)


def test_parse_unidock_vina_and_vinardo_outputs(tmp_path: Path) -> None:
    sample_pdbqt = """MODEL 1
REMARK VINA RESULT:    -9.420      0.000      0.000
ATOM      1  C   UNL     1       1.000   2.000   3.000  1.00  0.00     0.000 C
ENDMDL
MODEL 2
REMARK VINA RESULT:    -8.110      1.542      2.911
ATOM      1  C   UNL     1       1.500   2.200   3.100  1.00  0.00     0.000 C
ENDMDL
"""
    p = tmp_path / "lig_out.pdbqt"
    p.write_text(sample_pdbqt, encoding="utf-8")
    poses = parse_unidock_pdbqt(p)
    assert len(poses) == 2
    assert poses[0].affinity_kcal == -9.42
    assert poses[1].affinity_kcal == -8.11

    vinardo_p = tmp_path / "vdo_out.pdbqt"
    vinardo_p.write_text(
        "MODEL 1\nREMARK VINARDO RESULT:   -7.850   0.000   0.000\nENDMDL\n",
        encoding="utf-8",
    )
    vposes = parse_unidock_pdbqt(vinardo_p)
    assert len(vposes) == 1
    assert vposes[0].affinity_kcal == -7.85


def test_protonate_smiles_at_ph_74_and_neutral() -> None:
    acid = protonate_smiles_at_ph("CC(=O)O", ph=7.4)
    amine = protonate_smiles_at_ph("CCN", ph=7.4)
    neutral = protonate_smiles_at_ph("CC(=O)O", ph=None)
    assert "[O-]" in acid
    assert "[NH3+]" in amine
    assert neutral == "CC(=O)O"


def test_3d_prep_meeko_pdbqt_and_self_rmsd_roundtrip(tmp_path: Path) -> None:
    mol_h, prot_smi = prepare_ligand_3d_mol("Cc1ccc(C(=O)Nc2ccccc2)cc1", seed=42, ph=7.4)
    assert mol_h is not None
    assert prot_smi
    pdbqt_path = tmp_path / "test_lig.pdbqt"
    ok, backend, err = mol_to_pdbqt(mol_h, pdbqt_path)
    assert ok, f"PDBQT conversion failed: {err}"
    assert backend in ("meeko", "obabel")

    mols_back = pdbqt_to_rdkit_mols(pdbqt_path, best_only=True)
    assert len(mols_back) == 1
    rmsd = compute_symmetry_rmsd(mol_h, mols_back[0])
    assert rmsd < 0.05


def test_normalize_vina_score_clamps_repulsive_and_nan() -> None:
    assert normalize_vina_score(None) == REWARD_FLOOR
    assert normalize_vina_score(float("nan")) == REWARD_FLOOR
    assert normalize_vina_score(float("inf")) == REWARD_FLOOR
    assert normalize_vina_score(5.2) == REWARD_FLOOR
    assert normalize_vina_score(0.0) == REWARD_FLOOR
    assert normalize_vina_score(-202.3) == REWARD_FLOOR
    assert (
        normalize_vina_score(-5.0, vina_min_kcal=-6.0, vina_max_kcal=-12.0)
        == REWARD_FLOOR
    )
    assert math.isclose(
        normalize_vina_score(-9.0, vina_min_kcal=-6.0, vina_max_kcal=-12.0),
        0.5,
        abs_tol=1e-6,
    )
    assert normalize_vina_score(-15.0, vina_min_kcal=-6.0, vina_max_kcal=-12.0) == 1.0


def test_meeko_seven_membered_ring_has_no_glue_pseudoatoms(tmp_path: Path) -> None:
    smi = "CCCN1CC[C@H](N(C(=O)CCC(=O)OCC(=O)NC)C2COCCOC2)C1"
    mol_h, _ = prepare_ligand_3d_mol(smi, seed=42, ph=7.4)
    assert mol_h is not None
    out_pdbqt = tmp_path / "ring7.pdbqt"
    ok, backend, err = mol_to_pdbqt(mol_h, out_pdbqt)
    assert ok, f"PDBQT conversion failed ({backend}): {err}"
    txt = out_pdbqt.read_text(encoding="utf-8")
    assert "CG0" not in txt
    assert " G0" not in txt
