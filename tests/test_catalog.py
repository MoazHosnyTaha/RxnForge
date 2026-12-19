"""Unit tests for rxnforge-catalog building-block curation and standalone resolution."""

from __future__ import annotations

import zipfile
from pathlib import Path

from rdkit import Chem

from rxnforge.catalog import (
    curate_single_mol,
    curate_stream_to_smi,
    discover_latest_emolecules_url,
    has_reactive_handle,
    iter_local_catalog,
    resolve_zinc_bb_url,
)
from rxnforge.config import StudioConfig, resolve_data_dir


def test_standalone_bundled_data_dir_resolves_without_parent_repo(tmp_path: Path) -> None:
    data_dir = resolve_data_dir()
    assert (data_dir / "templates" / "explore" / "config.yaml").is_file()
    assert (data_dir / "building_blocks" / "example_5k.smi").is_file()

    # Legacy config pointing to a non-existent machine's example_5k.smi auto-heals
    legacy_yaml = tmp_path / "run_config.yaml"
    legacy_yaml.write_text(
        "project_dir: /tmp/legacy_proj\n"
        "rxnflow_repo_dir: /nonexistent/old/RxnFlow\n"
        "stage2:\n"
        "  block_smi_path: /nonexistent/old/data/building_blocks/example_5k.smi\n",
        encoding="utf-8",
    )
    cfg = StudioConfig.load_yaml(legacy_yaml)
    assert Path(cfg.stage2.block_smi_path).is_file()
    assert Path(cfg.rxnflow_data_dir).is_dir()


def test_reactive_handle_filter_and_curation() -> None:
    # Aniline (primary amine) -> reactive handle present
    aniline = Chem.MolFromSmiles("Nc1ccccc1")
    assert aniline is not None and has_reactive_handle(aniline)
    smi_ok, reason = curate_single_mol(aniline, require_reactive_handle=True)
    assert reason == "ok" and smi_ok == "Nc1ccccc1"

    # Plain cyclohexane (no synthetic handle) -> rejected when handle required
    alkane = Chem.MolFromSmiles("C1CCCCC1")
    assert alkane is not None and not has_reactive_handle(alkane)
    smi_no, reason_no = curate_single_mol(alkane, require_reactive_handle=True)
    assert smi_no is None and reason_no == "handle"

    # Hydrochloride salt -> desalted to free parent amine
    salt = Chem.MolFromSmiles("Nc1ccccc1.Cl")
    smi_desalt, r_desalt = curate_single_mol(salt, require_reactive_handle=True)
    assert r_desalt == "ok" and smi_desalt == "Nc1ccccc1"

    # Metal-containing organometallic -> rejected by element filter
    fe_mol = Chem.MolFromSmiles("[Fe+2].Nc1ccccc1.Nc1ccccc1")
    assert fe_mol is not None
    # Largest fragment is organic aniline, so test covalently bound metal directly:
    si_mol = Chem.MolFromSmiles("C[Si](C)(C)c1ccccc1")
    smi_si, r_si = curate_single_mol(si_mol)
    assert smi_si is None and r_si == "element"


def test_curate_zip_sdf_archive_and_stride(tmp_path: Path) -> None:
    # Build a synthetic Enamine-style .zip containing an .sdf file
    sdf_path = tmp_path / "enamine_stock.sdf"
    writer = Chem.SDWriter(str(sdf_path))
    mols_in = [
        ("Nc1ccc(F)cc1", "EN_001"),
        ("O=C(O)c1ccccc1", "EN_002"),
        ("O=C(O)c1ccccc1", "EN_002_DUP"),  # duplicate SMILES
        ("C1CCCCC1", "EN_ALKANE"),  # no reactive handle
        ("Brc1ccncc1", "EN_003"),
    ]
    for smi, cid in mols_in:
        m = Chem.MolFromSmiles(smi)
        assert m is not None
        m.SetProp("CatalogID", cid)
        writer.write(m)
    writer.close()

    zip_path = tmp_path / "enamine_stock.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(sdf_path, arcname="enamine_stock.sdf")

    out_smi = tmp_path / "curated.smi"
    stats = curate_stream_to_smi(
        iter_local_catalog(zip_path, id_field="CatalogID"),
        out_smi,
        require_reactive_handle=True,
    )
    assert stats.kept == 3
    assert stats.duplicates_skipped == 1
    assert stats.handle_rejected == 1
    lines = out_smi.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    assert all("\t" in ln for ln in lines)
    assert any("EN_001" in ln for ln in lines)
    assert any("EN_003" in ln for ln in lines)

    # Verify stride sampling
    out_stride = tmp_path / "curated_stride.smi"
    stats_s = curate_stream_to_smi(
        iter_local_catalog(zip_path),
        out_stride,
        stride=2,
        require_reactive_handle=False,
    )
    assert stats_s.scanned == 3  # indices 0, 2, 4


def test_discover_emolecules_and_zinc_urls(monkeypatch) -> None:
    class _FakeResp:
        text = (
            '<a href="2026-10-01/">2026-10-01/</a><a href="2026-12-01/">2026-12-01/</a>'
        )

        def raise_for_status(self) -> None:
            return None

    monkeypatch.setattr("rxnforge.catalog.requests.get", lambda *a, **k: _FakeResp())
    url = discover_latest_emolecules_url()
    assert url == "https://downloads.emolecules.com/free/2026-12-01/version.smi.gz"
    assert resolve_zinc_bb_url(50).endswith("/bb_50.smi.gz")
