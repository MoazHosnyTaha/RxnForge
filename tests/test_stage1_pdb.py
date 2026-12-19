"""Unit tests for Stage 1 PDB parsing, ligand/solvent typing, and box calculation."""

from __future__ import annotations

from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem

from rxnforge.stages.stage1_target import (
    compute_box_from_mol,
    find_binding_site_waters,
    inspect_structure,
    load_structure,
)

SYNTHETIC_PDB = """\
ATOM      1  N   ALA A   1      10.000  10.000  10.000  1.00 20.00           N
ATOM      2  CA  ALA A   1      11.458  10.000  10.000  1.00 20.00           C
ATOM      3  C   ALA A   1      12.009  11.420  10.000  1.00 20.00           C
ATOM      4  O   ALA A   1      11.251  12.400  10.000  1.00 20.00           O
HETATM    5  C1  LIG A 201      15.000  15.000  15.000  1.00 15.00           C
HETATM    6  C2  LIG A 201      16.400  15.000  15.000  1.00 15.00           C
HETATM    7  C3  LIG A 201      17.100  16.200  15.000  1.00 15.00           C
HETATM    8  C4  LIG A 201      16.400  17.400  15.000  1.00 15.00           C
HETATM    9  C5  LIG A 201      15.000  17.400  15.000  1.00 15.00           C
HETATM   10  C6  LIG A 201      14.300  16.200  15.000  1.00 15.00           C
HETATM   11  O1  LIG A 201      17.100  13.800  15.000  1.00 15.00           O
HETATM   12 ZN    ZN A 301      12.000  15.000  15.000  1.00 10.00          ZN
HETATM   13  O   DMS A 302      25.000  25.000  25.000  1.00 30.00           O
HETATM   14  O   HOH A 401      15.000  15.000  17.800  1.00 25.00           O
HETATM   15  O   HOH A 402      35.000  35.000  35.000  1.00 25.00           O
END
"""


def test_inspect_pdb_classifies_chains_ligands_metals_solvents_and_waters(
    tmp_path: Path,
) -> None:
    pdb_file = tmp_path / "mini.pdb"
    pdb_file.write_text(SYNTHETIC_PDB, encoding="utf-8")

    struct = load_structure(pdb_file)
    summary = inspect_structure(struct, ligand_names={"LIG": "Test Inhibitor"})

    assert [c.chain_id for c in summary.chains] == ["A"]
    assert len(summary.ligands) == 1
    assert summary.ligands[0].resname == "LIG"
    assert summary.ligands[0].heavy_atom_count == 7
    assert summary.ligands[0].ccd_name == "Test Inhibitor"
    assert len(summary.metals_cofactors) == 1
    assert summary.metals_cofactors[0].resname == "ZN"
    assert summary.solvents_ignored == 1
    assert summary.water_count == 2

    waters = find_binding_site_waters(
        struct, summary.ligands[0], ["A"], cutoff_angstrom=4.0
    )
    assert len(waters) == 1
    assert waters[0].key == "A:401"
    assert waters[0].min_dist_to_ligand < 3.0


def test_compute_box_from_mol_clamps_to_cube_bounds() -> None:
    mol = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1"))
    AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
    center, size = compute_box_from_mol(mol, padding=8.0, min_size=20.0, max_size=26.0)
    assert len(center) == 3
    assert all(20.0 <= s <= 26.0 for s in size)


def test_pdbio_save_disordered_altlocs_deterministic_tiebreak(tmp_path: Path) -> None:
    """Regression test for PDB 6G37 alternate conformations during PDBIO.save()."""
    from Bio.PDB import PDBIO

    from rxnforge.stages.stage1_target import _ReceptorSelect

    pdb_text = (
        "ATOM      1  CA ASER A  10       1.000   2.000   3.000  0.50 15.00           C\n"
        "ATOM      2  CA BSER A  10       1.500   2.000   3.000  0.50 15.00           C\n"
        "ATOM      3  OG AVAL A  11       4.000   2.000   3.000  0.30 15.00           O\n"
        "ATOM      4  OG BVAL A  11       4.500   2.000   3.000  0.70 15.00           O\n"
        "END\n"
    )
    src = tmp_path / "altloc.pdb"
    src.write_text(pdb_text, encoding="utf-8")
    struct = load_structure(src)

    out_pdb = tmp_path / "clean.pdb"
    io = PDBIO()
    io.set_structure(struct)
    io.save(
        str(out_pdb),
        _ReceptorSelect(
            chains={"A"},
            exclude_ligand_key=None,
            keep_metals=set(),
            keep_waters=set(),
        ),
    )

    atom_lines = [
        ln
        for ln in out_pdb.read_text(encoding="utf-8").splitlines()
        if ln.startswith("ATOM")
    ]
    # Exactly 2 atoms written (no duplicates), deterministic A on 0.50/0.50 tie,
    # and higher-occupancy B (0.70) on residue 11
    assert len(atom_lines) == 2
    assert "1.000" in atom_lines[0]
    assert "4.500" in atom_lines[1]


def test_strip_deposited_hydrogens_preserves_hetatm_metals_and_sanitizes_oxt(
    tmp_path: Path,
) -> None:
    """Verify H/D & legacy 1HB stripping preserves HG metal and drops clashing OXT/HXT."""
    from Bio.PDB import PDBIO

    from rxnforge.stages.stage1_target import (
        _ReceptorSelect,
        _sanitize_clashing_oxt,
    )

    pdb_text = (
        "ATOM      1  N   PHE A 305      11.263  28.467 -36.891  1.00 50.00           N\n"
        "ATOM      2  CA  PHE A 305      10.653  27.515 -37.838  1.00 50.00           C\n"
        "ATOM      3 1HB  PHE A 305       9.113  26.101 -38.077  1.00 50.00            \n"
        "ATOM      4  H   PHE A 305      10.944  29.606 -37.006  1.00 50.00           H\n"
        "ATOM      5  C   PHE A 305      10.370  28.183 -39.185  1.00 50.00           C\n"
        "ATOM      6  O   PHE A 305      10.992  27.851 -40.203  1.00 50.00           O\n"
        "ATOM      7  OXT PHE A 305       9.537  28.753 -38.432  1.00 50.00           O\n"
        "ATOM      8  HXT PHE A 305       9.100  29.100 -38.900  1.00 50.00           H\n"
        "ATOM      9  CA  ALA A 306       0.000   0.000   0.000  1.00 50.00           C\n"
        "ATOM     10  C   ALA A 306       1.500   0.000   0.000  1.00 50.00           C\n"
        "ATOM     11  O   ALA A 306       2.100   1.100   0.000  1.00 50.00           O\n"
        "ATOM     12  OXT ALA A 306       2.100  -1.100   0.000  1.00 50.00           O\n"
        "HETATM   13 HG    HG A 500       5.000   5.000   5.000  1.00 20.00            \n"
        "END\n"
    )
    src = tmp_path / "test_h_oxt.pdb"
    src.write_text(pdb_text, encoding="utf-8")
    struct = load_structure(src)

    # 1. Verify _ReceptorSelect strips H, 1HB, HXT while retaining mercury HETATM HG
    out_raw = tmp_path / "raw_stripped.pdb"
    io = PDBIO()
    io.set_structure(struct)
    io.save(
        str(out_raw),
        _ReceptorSelect(
            chains={"A"},
            exclude_ligand_key=None,
            keep_metals={"A:HG:500"},
            keep_waters=set(),
        ),
    )
    raw_txt = out_raw.read_text(encoding="utf-8")
    assert "1HB" not in raw_txt
    assert " HXT " not in raw_txt
    assert "HETATM" in raw_txt and "HG" in raw_txt

    # 2. Verify _sanitize_clashing_oxt drops PHE A:305 OXT+HXT and keeps ALA 306 OXT
    oxt_pdb = tmp_path / "oxt_check.pdb"
    oxt_pdb.write_text(pdb_text, encoding="utf-8")
    dropped = _sanitize_clashing_oxt(oxt_pdb)
    assert dropped == [("A", "305")]
    after = oxt_pdb.read_text(encoding="utf-8")
    assert "OXT PHE A 305" not in after
    assert "HXT PHE A 305" not in after
    assert "OXT ALA A 306" in after
