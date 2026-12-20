"""Unit tests for benchmarks/run_preprint_benchmark.py."""

from __future__ import annotations

import importlib.util
import json
import signal
import sys
import threading
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_SCRIPT = REPO_ROOT / "benchmarks" / "run_preprint_benchmark.py"


def _load_bench_module():
    spec = importlib.util.spec_from_file_location("run_preprint_benchmark", BENCH_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_preprint_benchmark"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_public_targets_strict_scope_and_task_queue() -> None:
    bench = _load_bench_module()
    pdbs = {t.pdb_id for t in bench.PUBLIC_TARGETS}
    assert pdbs == {"1KE6", "3MXF", "6W63", "3ERT", "1M17"}
    # Strictly verify reserved discovery targets are absent everywhere in manifest
    src_text = BENCH_SCRIPT.read_text(encoding="utf-8")
    for forbidden in (
        "5IJ7",
        "4QTC",
        "6G37",
        "12GT",
        "12GR",
        "3ZCW",
        "1X88",
        "6G6Y",
        "2X7C",
    ):
        assert forbidden not in src_text

    queue = bench.build_task_queue()
    tids = [t.task_id for t in queue]
    assert "exp1_prep_1ke6" in tids
    assert "exp1_1ke6_unidock_vina" in tids
    assert "exp1_meeko_macrocycle_ablation" in tids
    assert "shared_stage2_env" in tids
    assert "exp2_cdk2_1ke6_full" in tids
    assert "exp3_1ke6_oracle_vinardo" in tids
    assert tids[-1] == "exp4_aggregate_and_figures"

    # Verify calibrated Exp3 oracle windows & thresholds
    vin_spec = bench.ALL_CAMPAIGNS["exp3_1ke6_oracle_vinardo"]
    assert (vin_spec.reward_min, vin_spec.reward_max, vin_spec.mode_threshold) == (
        -4.0,
        -9.5,
        -6.0,
    )
    ad4_spec = bench.ALL_CAMPAIGNS["exp3_1ke6_oracle_ad4"]
    assert (ad4_spec.reward_min, ad4_spec.reward_max, ad4_spec.mode_threshold) == (
        -6.0,
        -14.0,
        -9.0,
    )
    assert bench.get_rxnforge_zenodo_doi().startswith("10.5281/zenodo.")


def test_atomic_state_persistence_status_and_dry_run(tmp_path: Path) -> None:
    bench = _load_bench_module()
    out_dir = tmp_path / "bench_out"
    st = bench.BenchmarkState(out_dir)
    tdef = bench.build_task_queue()[0]
    rec = st.ensure_task(tdef)
    rec.status = "paused"
    rec.elapsed_sec = 42.5
    rec.checkpoint_step = 50
    rec.target_steps = 350
    st.save()

    st2 = bench.BenchmarkState(out_dir)
    assert st2.tasks[tdef.task_id].status == "paused"
    assert st2.tasks[tdef.task_id].elapsed_sec == 42.5
    assert st2.tasks[tdef.task_id].checkpoint_step == 50

    # Zero-GPU --status and --dry-run CLI paths must return 0
    assert bench.main(["--out-dir", str(out_dir), "--status"]) == 0
    assert (
        bench.main(["--out-dir", str(out_dir), "--only", "exp1,exp4", "--dry-run"]) == 0
    )


def test_graceful_sigterm_forwarding_marks_paused_and_exits_130(tmp_path: Path) -> None:
    bench = _load_bench_module()
    log_path = tmp_path / "child.log"
    ctrl = bench.GracefulPauseController(grace_sec=5.0, pg_grace_sec=2.0)

    # Child installs SIGTERM handler that simulates flushing checkpoint then exiting 130
    child_code = (
        "import signal, sys, time\n"
        "def h(s, f):\n"
        "    print('CHECKPOINT_FLUSHED', flush=True)\n"
        "    sys.exit(130)\n"
        "signal.signal(signal.SIGTERM, h)\n"
        "print('CHILD_READY', flush=True)\n"
        "time.sleep(30)\n"
    )

    def _trigger_pause() -> None:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if log_path.is_file() and "CHILD_READY" in log_path.read_text(
                encoding="utf-8"
            ):
                ctrl.handle_signal(signal.SIGTERM, None)
                return
            time.sleep(0.05)

    t = threading.Thread(target=_trigger_pause, daemon=True)
    t.start()
    outcome = bench.run_monitored_subprocess(
        [sys.executable, "-c", child_code],
        log_path=log_path,
        pause_ctrl=ctrl,
        env=bench.load_local_rxnforge_env(),
        poll_interval_sec=0.2,
    )
    t.join(timeout=3.0)
    assert outcome.paused is True
    assert outcome.returncode == 130
    assert "CHECKPOINT_FLUSHED" in log_path.read_text(encoding="utf-8")


def test_partial_exp4_aggregation_tables_and_scale_safe_figures(tmp_path: Path) -> None:
    bench = _load_bench_module()
    out_dir = tmp_path / "bench_partial"
    st = bench.BenchmarkState(out_dir)

    # Populate 2 completed exp1 redocking entries (mixed scales: Vina & PLANTS)
    for eid, score, unit, rmsd in (
        ("unidock_vina", -9.01, "kcal/mol", 1.11),
        ("plants_chemplp", -90.93, "score", 1.36),
    ):
        rp = (
            out_dir
            / "exp1_redocking"
            / "1KE6"
            / "stage1_target"
            / "bench_engines"
            / eid
            / "result.json"
        )
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(
            json.dumps(
                {
                    "pdb_id": "1KE6",
                    "engine_id": eid,
                    "prep_sec": 0.1,
                    "dock_sec": 2.0,
                    "n_modes": 9,
                    "best_score": score,
                    "score_unit": unit,
                    "symmetry_rmsd_angstrom": rmsd,
                    "pass_2A": True,
                    "status": "PASS",
                }
            ),
            encoding="utf-8",
        )

    # Populate synthetic Exp 3 consensus_docking.csv for 2 oracles with mixed scales
    for tid, smiles_set, plants_shift in (
        (
            "exp3_1ke6_oracle_vina",
            ["c1ccccc1NC(=O)C", "c1ccncc1NC(=O)CC", "c1ccc2ccccc2c1O", "c1cnccn1C(=O)N"],
            0.0,
        ),
        (
            "exp3_1ke6_oracle_ad4",
            ["c1ccccc1NC(=O)C", "c1ccc(F)cc1NC(=O)C", "c1ccc(Cl)cc1O", "c1ccoc1C(=O)NC"],
            -6.0,
        ),
    ):
        s5 = out_dir / "exp3_oracles" / tid / "stage5_redock"
        s5.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            [
                {
                    "mol_id": f"RXN_{i:03d}",
                    "canon_smiles": smi,
                    "is_reference": False,
                    "vina_kcal": -8.5 - 0.3 * i,
                    "vinardo_kcal": -6.0 - 0.2 * i,
                    "unidock_ad4_score": -9.8 - 0.3 * i,
                    "plants_chemplp_score": -82.0 + plants_shift - 2.5 * i,
                    "openeye_fred_score": -11.2 - 0.4 * i,
                    "gnina_cnn_affinity": 6.8 + 0.2 * i,
                    "posebusters_pass": True,
                    "aizynth_solved": True,
                    "is_novel": True,
                    "qed": 0.72,
                    "sa_score": 3.1,
                }
                for i, smi in enumerate(smiles_set, 1)
            ]
        ).to_csv(s5 / "consensus_docking.csv", index=False)

    summary = bench.run_exp4_aggregation(out_dir, st)
    assert summary["zenodo_doi"].startswith("10.5281/zenodo.")

    sdir = out_dir / "summary"
    for stem in (
        "table1_redocking_5engines",
        "table2_denovo_case_studies",
        "table3_oracle_comparison",
        "table4_runtime_vram_profile",
        "table5_meeko_macrocycle_ablation",
    ):
        for ext in ("csv", "md", "tex"):
            assert (sdir / f"{stem}.{ext}").is_file()

    # Incomplete tasks should be gracefully labeled PENDING
    t1 = pd.read_csv(sdir / "table1_redocking_5engines.csv")
    assert len(t1) == 25
    assert "PENDING" in set(t1["status"].astype(str))
    assert (t1["status"] == "PASS").sum() == 2

    for fig_stem in ("bench_fig1_5engine_redocking", "bench_fig2_oracle_cross_docking"):
        for ext in ("png", "svg", "pdf"):
            fp = sdir / f"{fig_stem}.{ext}"
            assert fp.is_file() and fp.stat().st_size > 1000

    assert (sdir / "benchmark_summary.json").is_file()
    assert (sdir / "benchmark_report.md").is_file()


def test_exp4_reads_unique_known_actives_and_marks_self_completed(tmp_path: Path) -> None:
    bench = _load_bench_module()
    out_dir = tmp_path / "bench_complete_meta"
    st = bench.BenchmarkState(out_dir)

    # Mark all 37 non-exp4 tasks completed and exp4 initially in_progress
    queue = bench.build_task_queue()
    for tdef in queue:
        rec = st.ensure_task(tdef)
        if tdef.task_id == "exp4_aggregate_and_figures":
            rec.status = "in_progress"
        else:
            rec.status = "completed"
            rec.elapsed_sec = 10.0

    # Write realistic Stage 4 novelty summary using RxnForge's actual key
    s4_dir = out_dir / "exp2_denovo" / "exp2_cdk2_1ke6_full" / "stage4_filter"
    s4_dir.mkdir(parents=True, exist_ok=True)
    (s4_dir / "stage4_novelty_summary.json").write_text(
        json.dumps(
            {
                "resolution_source": "auto",
                "chembl_target_id": "CHEMBL301",
                "unique_known_actives": 1815,
            }
        ),
        encoding="utf-8",
    )

    summary = bench.run_exp4_aggregation(out_dir, st)
    assert summary["completed_tasks"] == len(queue)
    assert summary["total_tasks"] == len(queue)

    t2 = pd.read_csv(out_dir / "summary" / "table2_denovo_case_studies.csv")
    cdk2_row = t2[t2["campaign"] == "exp2_cdk2_1ke6_full"].iloc[0]
    assert int(cdk2_row["chembl_actives"]) == 1815

    t4 = pd.read_csv(out_dir / "summary" / "table4_runtime_vram_profile.csv")
    exp4_row = t4[t4["task_id"] == "exp4_aggregate_and_figures"].iloc[0]
    assert str(exp4_row["status"]) == "COMPLETED"
    assert float(exp4_row["elapsed_sec"]) > 0.0

    rep_md = (out_dir / "summary" / "benchmark_report.md").read_text(encoding="utf-8")
    assert f"{len(queue)} / {len(queue)} tasks completed" in rep_md
    assert "IN_PROGRESS" not in rep_md


def test_zenodo_dataset_sanitizer_and_audit(tmp_path: Path) -> None:
    import zipfile

    pkg_path = REPO_ROOT / "benchmarks" / "package_zenodo_dataset.py"
    spec = importlib.util.spec_from_file_location("package_zenodo_dataset", pkg_path)
    assert spec is not None and spec.loader is not None
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["package_zenodo_dataset"] = pkg
    spec.loader.exec_module(pkg)

    bdir = tmp_path / "bench"
    bdir.mkdir()
    sanitizer = pkg.PathSanitizer(bdir, REPO_ROOT)

    raw_summary = {
        "rxnforge_version": "1.0.1",
        "engines_detected": [
            {
                "engine_id": "openeye_fred",
                "display_name": "OpenEye FRED (Chemgauss4)",
                "version": "FRED 4.1.2.1",
                "binary_paths": {
                    "fred": "/home/alice/Desktop/Programs/openeye/bin/fred",
                    "OE_LICENSE": "/home/alice/Desktop/Programs/openeye/oe_license.txt",
                },
                "detail": (
                    "FRED 4.1.2.1 (oeomega+spruce; license valid until June 10, 2027)"
                ),
            }
        ],
        "tables": {"table1": {"csv": f"{bdir}/summary/table1.csv"}},
        "figures": {"bench_fig1": {"png": f"{bdir}/summary/fig1.png"}},
    }
    clean = sanitizer.sanitize_benchmark_summary(raw_summary)
    assert "binary_paths" not in clean["engines_detected"][0]
    assert "valid until" not in clean["engines_detected"][0]["detail"].lower()
    assert clean["tables"]["table1"]["csv"] == "summary/table1.csv"

    # Verify .docx XML sanitization + recursive ZIP audit passes cleanly
    docx_src = tmp_path / "sample.docx"
    with zipfile.ZipFile(docx_src, "w") as zf:
        zf.writestr(
            "word/document.xml",
            f"<w:t>{bdir}/stage1 and /home/alice/Desktop/Programs/foo</w:t>",
        )
    clean_docx = sanitizer.sanitize_docx_bytes(docx_src)
    bundle_zip = tmp_path / "archive.zip"
    with zipfile.ZipFile(bundle_zip, "w") as zf:
        zf.writestr("report/final_report.docx", clean_docx)
        zf.writestr(
            "report/references.bib",
            f"url = {{{pkg.GITHUB_REPO_URL}}},\n",
        )

    scanned, violations = pkg.audit_bundle([bundle_zip], extra_forbidden=["SECRET_PDB"])
    assert scanned == 2
    assert violations == []


def test_zenodo_bucket_put_retry_and_deposition_resume(
    tmp_path: Path, monkeypatch
) -> None:
    from http.client import RemoteDisconnected

    pkg_path = REPO_ROOT / "benchmarks" / "package_zenodo_dataset.py"
    spec = importlib.util.spec_from_file_location("package_zenodo_dataset", pkg_path)
    assert spec is not None and spec.loader is not None
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["package_zenodo_dataset"] = pkg
    spec.loader.exec_module(pkg)

    f1 = tmp_path / "already_there.csv"
    f2 = tmp_path / "needs_upload.zip"
    f1.write_text("a,b\n1,2\n", encoding="utf-8")
    f2.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
    f1_md5 = pkg._md5_file(f1)
    f2_md5 = pkg._md5_file(f2)

    class _FakeResp:
        def __init__(self, code: int, payload: dict):
            self.status_code = code
            self._payload = payload
            self.text = json.dumps(payload)

        def json(self) -> dict:
            return self._payload

    calls: list[tuple[str, str]] = []
    put_attempts = {"count": 0}

    def _fake_get(url: str, **kwargs):
        del kwargs
        calls.append(("GET", url))
        return _FakeResp(
            200,
            {
                "id": 999001,
                "submitted": False,
                "links": {"bucket": "https://zenodo.org/api/files/bucket-xyz"},
                "files": [
                    {
                        "filename": f1.name,
                        "filesize": f1.stat().st_size,
                        "checksum": f1_md5,
                    }
                ],
            },
        )

    def _fake_put(url: str, **kwargs):
        calls.append(("PUT", url))
        if "/api/files/bucket-xyz/" in url:
            assert kwargs["timeout"] == (30, 300)
            put_attempts["count"] += 1
            if put_attempts["count"] == 1:
                raise RemoteDisconnected("Remote end closed connection")
            # Confirm stream was rewound cleanly on retry
            raw = kwargs["data"].read()
            assert raw == f2.read_bytes()
            return _FakeResp(
                200, {"size": len(raw), "checksum": f"md5:{f2_md5}"}
            )
        return _FakeResp(
            200,
            {
                "id": 999001,
                "state": "unsubmitted",
                "submitted": False,
                "links": {"html": "https://zenodo.org/uploads/999001"},
                "metadata": {
                    "prereserve_doi": {
                        "doi": "10.5281/zenodo.999001",
                        "recid": 999001,
                    }
                },
            },
        )

    monkeypatch.setattr(pkg.requests, "get", _fake_get)
    monkeypatch.setattr(pkg.requests, "put", _fake_put)
    monkeypatch.setattr(pkg.time, "sleep", lambda _s: None)

    out = pkg.upload_zenodo_draft(
        [f1, f2],
        {"metadata": {"title": "Test", "prereserve_doi": True}},
        token="fake-token",
        deposition_id=999001,
    )
    assert out["deposition_id"] == 999001
    assert out["prereserved_doi"] == "10.5281/zenodo.999001"
    assert put_attempts["count"] == 2  # 1 failure + 1 retry success
    # f1 was skipped (never PUT to bucket), f2 was PUT via Bucket API
    bucket_puts = [u for m, u in calls if m == "PUT" and "/api/files/" in u]
    assert all(f1.name not in u for u in bucket_puts)
    assert any(f2.name in u for u in bucket_puts)



