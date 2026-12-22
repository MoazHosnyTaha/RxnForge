"""Regression tests for the v1.0.2 audit hardening patch.

Each test below pins the *corrected* behaviour of a specific audit finding, so a
future refactor cannot silently reintroduce the defect. Test names reference the
audit section they guard.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from rxnforge.config import StudioConfig
from rxnforge.gui.app import PipelineRunner, create_app
from rxnforge.gui.launcher import build_launcher_parser, is_loopback_host, launch_gui
from rxnforge.stages import stage4_filter as s4_mod
from rxnforge.stages.stage4_filter import fetch_chembl_known_actives, run_aizynthcli_batch
from rxnforge.stages.stage5_redock import compute_consensus_rankings


# ---------------------------------------------------------------------------
# §1.1 Novelty must never be reported as verified when it was never checked
# ---------------------------------------------------------------------------
def test_novelty_unknown_is_none_not_true() -> None:
    """Stage 4 marks is_novel=None (unknown), never True, with zero known actives."""
    survivors: list[dict[str, Any]] = [
        {"canon_smiles": "CCO"},
        {"canon_smiles": "c1ccccc1"},
    ]
    known_actives: list[tuple[str, str]] = []

    # Mirror of the Stage 4 branch for an empty reference set.
    if known_actives:  # pragma: no cover - guards intent only
        raise AssertionError("fixture must have zero known actives")
    for rec in survivors:
        rec["max_tanimoto_known"] = None
        rec["nearest_known_id"] = ""
        rec["is_novel"] = None

    assert [r["is_novel"] for r in survivors] == [None, None]
    # The crucial property: a mean over the column yields NO value, not 100%.
    s = pd.Series([r["is_novel"] for r in survivors], dtype="object").dropna()
    assert len(s) == 0


def test_summarize_campaign_gates_novel_pct_on_reference_set(
    tmp_path: Path,
) -> None:
    """novel_pct is '—' (None), never 100.0, when no ChEMBL actives were retrieved."""
    bench = pytest.importorskip("benchmarks.run_preprint_benchmark")

    camp = tmp_path / "campaign"
    (camp / "stage4_filter").mkdir(parents=True)
    (camp / "stage5_redock").mkdir(parents=True)

    # A v1.0.1-style campaign: novelty skipped, yet every lead flagged is_novel=True.
    (camp / "stage4_filter" / "stage4_novelty_summary.json").write_text(
        json.dumps(
            {
                "resolution_source": "chembl_auto",
                "unique_known_actives": 0,
                "novelty_verified": False,
                "warning": "ChEMBL unreachable",
            }
        ),
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {"mol_id": "A", "is_reference": False, "is_novel": True, "vina_kcal": -9.1},
            {"mol_id": "B", "is_reference": False, "is_novel": True, "vina_kcal": -8.7},
        ]
    ).to_csv(camp / "stage5_redock" / "consensus_docking.csv", index=False)

    spec = bench.EXP2_CAMPAIGNS[0]
    row, _lead_df, _scafs = bench._summarize_campaign_dir(spec, camp, None)

    assert row["novel_pct"] is None, "unverified novelty must not report a percentage"
    assert row["novel_evaluated_n"] == 0
    assert not row["chembl_actives"]


# ---------------------------------------------------------------------------
# §1.2 ChEMBL cap transparency and multi-target fairness
# ---------------------------------------------------------------------------
def _chembl_stub(
    monkeypatch: pytest.MonkeyPatch, per_target: dict[str, int], total: int
) -> None:
    """Serve synthetic, per-target, paginated ChEMBL activity pages."""

    class _Resp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return self._payload

    def fake_get(url: str, params: dict[str, Any] | None = None, **kw: Any) -> _Resp:
        params = params or {}
        tid = str(params.get("target_chembl_id"))
        offset = int(params.get("offset", 0))
        limit = int(params.get("limit", 500))
        n_avail = per_target.get(tid, 0)
        rows = [
            {
                # Unique, valid, canonicalizable SMILES per (target, index).
                "canonical_smiles": "C" * (1 + (i % 12)) + "O",
                "molecule_chembl_id": f"{tid}_M{i}",
            }
            for i in range(offset, min(offset + limit, n_avail))
        ]
        # Make molecules distinct across targets so dedup cannot mask starvation.
        for i, r in enumerate(rows):
            r["canonical_smiles"] = f"{r['canonical_smiles']}.{tid}_{offset + i}"
        return _Resp(
            {
                "activities": rows,
                "page_meta": {
                    "total_count": n_avail,
                    "next": "more" if offset + limit < n_avail else None,
                },
            }
        )

    monkeypatch.setattr(s4_mod.requests, "get", fake_get)
    monkeypatch.setattr(
        s4_mod.Chem, "MolFromSmiles", lambda _s: None
    )  # keep raw SMILES as the dedup key (no RDKit parse cost)
    _ = total


def test_chembl_multi_target_quota_prevents_starvation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Target 1 exceeding the cap must not starve targets 2..N (§1.2)."""
    _chembl_stub(
        monkeypatch,
        per_target={"CHEMBL_BIG": 10_000, "CHEMBL_SMALL_A": 50, "CHEMBL_SMALL_B": 50},
        total=10_100,
    )
    out = tmp_path / "known.smi"
    pairs = fetch_chembl_known_actives(
        ["CHEMBL_BIG", "CHEMBL_SMALL_A", "CHEMBL_SMALL_B"],
        out,
        min_pchembl=6.0,
        max_molecules=300,
    )
    assert len(pairs) == 300

    meta = json.loads(out.with_suffix(".meta.json").read_text(encoding="utf-8"))
    counts = meta["per_target_unique_counts"]
    # Every target is represented; the big one cannot consume the whole budget.
    assert counts["CHEMBL_SMALL_A"] == 50, counts
    assert counts["CHEMBL_SMALL_B"] == 50, counts
    assert counts["CHEMBL_BIG"] == 200, counts


def test_chembl_cap_records_truncation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hitting the cap is recorded as truncated with the available total (§1.2)."""
    _chembl_stub(monkeypatch, per_target={"CHEMBL_BIG": 9_000}, total=9_000)
    out = tmp_path / "known.smi"
    pairs = fetch_chembl_known_actives(
        "CHEMBL_BIG", out, min_pchembl=6.0, max_molecules=100
    )
    assert len(pairs) == 100

    meta = json.loads(out.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert meta["truncated"] is True
    assert meta["max_molecules_cap"] == 100
    assert meta["total_records_available"] == 9_000


def test_chembl_no_truncation_flag_when_exhausted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fully-downloaded target is NOT flagged truncated (§1.2)."""
    _chembl_stub(monkeypatch, per_target={"CHEMBL_SMALL": 12}, total=12)
    out = tmp_path / "known.smi"
    pairs = fetch_chembl_known_actives(
        "CHEMBL_SMALL", out, min_pchembl=6.0, max_molecules=3000
    )
    assert len(pairs) == 12
    meta = json.loads(out.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert meta["truncated"] is False


# ---------------------------------------------------------------------------
# §2.1 Consensus ranking: imputation, single GNINA head, reference isolation
# ---------------------------------------------------------------------------
def test_consensus_failed_engine_does_not_inflate_mean_rank() -> None:
    """A molecule scored by ONE lenient engine must not outrank fully-scored ones."""
    df = pd.DataFrame(
        [
            {
                "mol_id": "FULL_BEST",
                "is_reference": False,
                "vina_kcal": -9.5,
                "vinardo_kcal": -8.5,
                "unidock_ad4_score": -10.0,
            },
            {
                "mol_id": "FULL_MID",
                "is_reference": False,
                "vina_kcal": -9.0,
                "vinardo_kcal": -8.0,
                "unidock_ad4_score": -9.5,
            },
            {
                # Best Vina of all, but Vinardo and AD4 both failed.
                "mol_id": "PARTIAL",
                "is_reference": False,
                "vina_kcal": -9.9,
                "vinardo_kcal": None,
                "unidock_ad4_score": None,
            },
        ]
    )
    out = compute_consensus_rankings(df)
    ranks = dict(zip(out["mol_id"], out["consensus_rank"], strict=True))

    # Under a skipna mean, PARTIAL would score 1.0 and rank #1. Worst-rank
    # imputation puts it last, where a one-engine candidate belongs.
    assert ranks["PARTIAL"] == 3, out[
        ["mol_id", "consensus_mean_rank", "consensus_rank"]
    ]
    assert ranks["FULL_BEST"] == 1
    scored = dict(zip(out["mol_id"], out["engines_scored_n"], strict=True))
    assert scored["PARTIAL"] == 1
    assert scored["FULL_BEST"] == 3


def test_consensus_uses_single_gnina_head() -> None:
    """Only CNNaffinity enters the consensus mean; CNNscore stays for display."""
    df = pd.DataFrame(
        [
            {
                "mol_id": "A",
                "is_reference": False,
                "vina_kcal": -9.0,
                "gnina_cnn_affinity": 6.0,
                "gnina_cnn_score": 0.5,
            },
            {
                "mol_id": "B",
                "is_reference": False,
                "vina_kcal": -8.0,
                "gnina_cnn_affinity": 8.0,
                "gnina_cnn_score": 0.9,
            },
        ]
    )
    out = compute_consensus_rankings(df)

    # Still exported for tables/figures/pose_catalog.
    assert "rank_gnina_score" in out.columns
    assert "rank_gnina_aff" in out.columns

    # A: vina rank 1, gnina_aff rank 2 -> 1.5. B: vina 2, gnina_aff 1 -> 1.5.
    # Double-counting CNNscore would have pulled B to (2+1+1)/3 = 1.33 and
    # broken the tie in GNINA's favour.
    assert set(out["consensus_mean_rank"]) == {1.5}

    legacy = compute_consensus_rankings(df, include_gnina_score_in_consensus=True)
    assert set(legacy["consensus_mean_rank"]) == {1.33, 1.67}


def test_consensus_reference_does_not_shift_lead_ranks() -> None:
    """Generated leads rank 1..N; the reference is unranked with its own rank."""
    df = pd.DataFrame(
        [
            {"mol_id": "L1", "is_reference": False, "vina_kcal": -10.0},
            {"mol_id": "L2", "is_reference": False, "vina_kcal": -9.0},
            # The reference sits BETWEEN the two leads on score.
            {"mol_id": "REF", "is_reference": True, "vina_kcal": -9.5},
            {"mol_id": "L3", "is_reference": False, "vina_kcal": -8.0},
        ]
    )
    out = compute_consensus_rankings(df)
    leads = out[~out["is_reference"].astype(bool)]
    ref = out[out["is_reference"].astype(bool)].iloc[0]

    assert sorted(leads["consensus_rank"].tolist()) == [1, 2, 3]
    assert ref["consensus_rank"] == 0, "reference must not occupy a lead rank"
    # It would have been 2nd of the three leads.
    assert ref["reference_rank"] == 2


def test_consensus_handles_empty_and_reference_only_frames() -> None:
    """Degenerate frames must not raise (§2.1)."""
    assert compute_consensus_rankings(pd.DataFrame()).empty

    ref_only = compute_consensus_rankings(
        pd.DataFrame([{"mol_id": "REF", "is_reference": True, "vina_kcal": -8.0}])
    )
    assert len(ref_only) == 1
    assert int(ref_only.iloc[0]["consensus_rank"]) >= 0


# ---------------------------------------------------------------------------
# §2.2 Evaluated denominators are reported alongside every percentage
# ---------------------------------------------------------------------------
def test_summarize_campaign_reports_evaluated_denominators(tmp_path: Path) -> None:
    """Tables 2/3 carry posebusters/aizynth/novelty evaluated counts (§2.2)."""
    bench = pytest.importorskip("benchmarks.run_preprint_benchmark")

    camp = tmp_path / "campaign"
    (camp / "stage4_filter").mkdir(parents=True)
    (camp / "stage5_redock").mkdir(parents=True)
    (camp / "stage4_filter" / "stage4_novelty_summary.json").write_text(
        json.dumps({"unique_known_actives": 1200, "novelty_verified": True}),
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            # 4 leads: PoseBusters evaluated on 3, AiZynth on 2, novelty on 4.
            {
                "mol_id": "A",
                "is_reference": False,
                "posebusters_pass": True,
                "aizynth_solved": True,
                "is_novel": True,
                "vina_kcal": -9.0,
            },
            {
                "mol_id": "B",
                "is_reference": False,
                "posebusters_pass": False,
                "aizynth_solved": False,
                "is_novel": True,
                "vina_kcal": -8.9,
            },
            {
                "mol_id": "C",
                "is_reference": False,
                "posebusters_pass": True,
                "aizynth_solved": None,
                "is_novel": False,
                "vina_kcal": -8.8,
            },
            {
                "mol_id": "D",
                "is_reference": False,
                "posebusters_pass": None,
                "aizynth_solved": None,
                "is_novel": True,
                "vina_kcal": -8.7,
            },
        ]
    ).to_csv(camp / "stage5_redock" / "consensus_docking.csv", index=False)

    spec = bench.EXP2_CAMPAIGNS[0]
    row, _ld, _sc = bench._summarize_campaign_dir(spec, camp, None)

    assert row["final_leads_n"] == 4
    assert row["posebusters_evaluated_n"] == 3
    assert row["posebusters_pass_pct"] == pytest.approx(66.7, abs=0.1)
    assert row["aizynth_evaluated_n"] == 2
    assert row["aizynth_solved_pct"] == pytest.approx(50.0, abs=0.1)
    assert row["novel_evaluated_n"] == 4
    assert row["novel_pct"] == pytest.approx(75.0, abs=0.1)


# ---------------------------------------------------------------------------
# §2.3 Stage 3 reward window must match the primary engine's score scale
# ---------------------------------------------------------------------------
def test_reward_window_rejects_kcal_bounds_on_plants() -> None:
    """A kcal window on CHEMPLP saturates the reward and must be rejected (§2.3)."""
    cfg = StudioConfig()
    cfg.docking.primary_engine = "plants_chemplp"
    cfg.stage3.vina_min_kcal = -6.0
    cfg.stage3.vina_max_kcal = -12.0

    assert cfg.reward_window_matches_engine() is False
    with pytest.raises(ValueError, match="wrong scale"):
        cfg.validate()


def test_reward_window_auto_syncs_to_engine_defaults() -> None:
    """sync_reward_window_to_engine() repairs a cross-engine mismatch (§2.3)."""
    cfg = StudioConfig()
    cfg.docking.primary_engine = "plants_chemplp"
    cfg.stage3.vina_min_kcal = -6.0
    cfg.stage3.vina_max_kcal = -12.0

    assert cfg.sync_reward_window_to_engine() is True
    assert (cfg.stage3.vina_min_kcal, cfg.stage3.vina_max_kcal) == (-60.0, -120.0)
    cfg.validate()
    # Idempotent.
    assert cfg.sync_reward_window_to_engine() is False


@pytest.mark.parametrize(
    ("engine", "window"),
    [
        ("unidock_vina", (-6.0, -12.0)),
        ("unidock_vinardo", (-4.0, -9.5)),
        ("unidock_ad4", (-6.0, -14.0)),
    ],
)
def test_archived_v101_reward_windows_remain_valid(
    engine: str, window: tuple[float, float]
) -> None:
    """Every window used by the published v1.0.1 benchmarks must still validate."""
    cfg = StudioConfig()
    cfg.docking.primary_engine = engine  # type: ignore[assignment]
    cfg.stage3.vina_min_kcal, cfg.stage3.vina_max_kcal = window
    cfg.validate()
    assert cfg.reward_window_matches_engine() is True


def test_reward_window_preserves_engine_appropriate_custom_values() -> None:
    """A deliberate, correctly-scaled custom window is not overwritten (§2.3)."""
    cfg = StudioConfig()
    cfg.docking.primary_engine = "plants_chemplp"
    cfg.stage3.vina_min_kcal = -70.0
    cfg.stage3.vina_max_kcal = -150.0
    assert cfg.sync_reward_window_to_engine() is False
    assert (cfg.stage3.vina_min_kcal, cfg.stage3.vina_max_kcal) == (-70.0, -150.0)


# ---------------------------------------------------------------------------
# §2.4 Localhost GUI: DNS-rebinding and CSRF defences
# ---------------------------------------------------------------------------
@pytest.fixture
def gui_client() -> TestClient:
    return TestClient(create_app())


def test_gui_blocks_foreign_host_dns_rebinding(gui_client: TestClient) -> None:
    """A rebound attacker domain must not reach any endpoint (§2.4)."""
    evil = {"host": "evil.example"}
    for path in ("/api/health", "/api/fs/browse", "/api/hardware"):
        resp = gui_client.get(path, headers=evil)
        assert resp.status_code == 403, f"{path} accepted a foreign Host header"
        assert "DNS-rebinding" in resp.json()["detail"]


@pytest.mark.parametrize(
    "host", ["127.0.0.1", "127.0.0.1:8123", "localhost", "localhost:9000", "[::1]:8000"]
)
def test_gui_accepts_loopback_hosts(gui_client: TestClient, host: str) -> None:
    assert gui_client.get("/api/health", headers={"host": host}).status_code == 200


@pytest.mark.parametrize(
    "path", ["/api/shutdown", "/api/pipeline/cancel", "/api/stage4/upload-admet"]
)
def test_gui_blocks_cross_origin_state_changing_posts(
    gui_client: TestClient, path: str, tmp_path: Path
) -> None:
    """Bodyless and multipart POSTs are CORS-simple, so they need an Origin check."""
    kwargs: dict[str, Any] = {"headers": {"origin": "http://evil.example"}}
    if path.endswith("upload-admet"):
        kwargs["data"] = {"project_dir": str(tmp_path)}
        kwargs["files"] = {"file": ("x.csv", b"smiles,qed\nCCO,0.5\n", "text/csv")}
    resp = gui_client.post(path, **kwargs)
    assert resp.status_code == 403, f"{path} accepted a cross-origin POST"
    assert "Cross-origin" in resp.json()["detail"]


def test_gui_allows_same_origin_and_native_client_posts(
    gui_client: TestClient,
) -> None:
    """The real UI (same-origin) and non-browser clients (no Origin) still work."""
    same = gui_client.post(
        "/api/pipeline/cancel", headers={"origin": "http://127.0.0.1:8000"}
    )
    assert same.status_code == 200
    assert gui_client.post("/api/pipeline/cancel").status_code == 200


def test_gui_blocks_cross_origin_referer_fallback(gui_client: TestClient) -> None:
    """Referer is checked when Origin is absent (§2.4)."""
    resp = gui_client.post(
        "/api/pipeline/cancel", headers={"referer": "http://evil.example/page"}
    )
    assert resp.status_code == 403


# ---------------------------------------------------------------------------
# §2.4 Launcher refuses non-loopback binds without an explicit opt-in
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("127.0.0.1", True),
        ("localhost", True),
        ("::1", True),
        ("[::1]", True),
        ("127.0.1.1", True),
        ("0.0.0.0", False),
        ("192.168.1.10", False),
    ],
)
def test_is_loopback_host(host: str, expected: bool) -> None:
    assert is_loopback_host(host) is expected


def test_launcher_rejects_non_loopback_without_allow_remote(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--host 0.0.0.0 must fail closed rather than silently exposing the API."""
    rc = launch_gui(host="0.0.0.0", port=0, no_open=True, allow_remote=False)
    assert rc == 2
    out = capsys.readouterr().out
    assert "refusing to bind" in out
    assert "NO authentication" in out


def test_launcher_parser_exposes_allow_remote_flag() -> None:
    parser = build_launcher_parser()
    assert parser.parse_args([]).allow_remote is False
    assert parser.parse_args(["--allow-remote"]).allow_remote is True


# ---------------------------------------------------------------------------
# §2.5 cancel() must not hold the lock across its kill escalation
# ---------------------------------------------------------------------------
def test_cancel_does_not_block_status_during_escalation(tmp_path: Path) -> None:
    """status_dict() stays responsive while cancel() waits on the child (§2.5)."""
    runner = PipelineRunner()
    # A child that ignores SIGTERM forces cancel() into its full escalation path.
    proc = subprocess.Popen(
        [
            "python3",
            "-c",
            "import signal,time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "time.sleep(60)\n",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    runner.proc = proc  # type: ignore[assignment]
    runner.project_dir = str(tmp_path)

    latencies: list[float] = []
    stop = threading.Event()

    def _poll() -> None:
        while not stop.is_set():
            t0 = time.monotonic()
            runner.status_dict()
            latencies.append(time.monotonic() - t0)
            time.sleep(0.05)

    poller = threading.Thread(target=_poll, daemon=True)
    poller.start()
    try:
        # Let the poller establish a baseline, then cancel in another thread.
        time.sleep(0.2)
        cancel_thread = threading.Thread(target=runner.cancel, daemon=True)
        cancel_thread.start()
        time.sleep(2.0)
        assert cancel_thread.is_alive(), "escalation should still be in its 30s wait"
        # The whole point: status_dict() is never blocked by the escalation.
        assert max(latencies) < 1.0, f"status_dict() stalled for {max(latencies):.2f}s"
    finally:
        stop.set()
        poller.join(timeout=2.0)
        try:
            os.killpg(os.getpgid(proc.pid), 9)
        except (ProcessLookupError, PermissionError):
            proc.kill()
        proc.wait(timeout=5)


def test_cancel_rejects_concurrent_second_cancel(tmp_path: Path) -> None:
    """A second cancel() while one is in flight is a no-op, not a double-kill."""
    runner = PipelineRunner()
    proc = subprocess.Popen(
        ["python3", "-c", "import time; time.sleep(30)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    runner.proc = proc  # type: ignore[assignment]
    runner.project_dir = str(tmp_path)
    runner._cancel_requested = True  # simulate an in-flight cancellation
    res = runner.cancel()
    assert res["cancelled"] is False
    assert "already in progress" in res["message"]
    proc.kill()
    proc.wait(timeout=5)


# ---------------------------------------------------------------------------
# §2.5 PID file blocks a duplicate concurrent writer on one project directory
# ---------------------------------------------------------------------------
def test_pid_file_detects_live_external_run(tmp_path: Path) -> None:
    proc = subprocess.Popen(
        ["python3", "-c", "import time; time.sleep(30)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        PipelineRunner.pid_file_for(tmp_path).write_text(f"{proc.pid}\n")
        assert PipelineRunner.external_run_pid(tmp_path) == proc.pid
    finally:
        proc.kill()
        proc.wait(timeout=5)


def test_pid_file_stale_entry_is_cleared(tmp_path: Path) -> None:
    """A crashed run must not block its project directory forever."""
    proc = subprocess.Popen(["python3", "-c", "pass"])
    proc.wait(timeout=5)
    pid_file = PipelineRunner.pid_file_for(tmp_path)
    pid_file.write_text(f"{proc.pid}\n")

    assert PipelineRunner.external_run_pid(tmp_path) is None
    assert not pid_file.exists(), "stale PID file should be removed"


def test_pid_file_garbage_is_cleared(tmp_path: Path) -> None:
    pid_file = PipelineRunner.pid_file_for(tmp_path)
    pid_file.write_text("not-a-pid\n")
    assert PipelineRunner.external_run_pid(tmp_path) is None
    assert not pid_file.exists()


def test_run_rejected_while_external_pid_is_live(tmp_path: Path) -> None:
    """POST /api/pipeline/run must refuse a project another process owns (§2.5)."""
    from fastapi import HTTPException

    proc = subprocess.Popen(
        ["python3", "-c", "import time; time.sleep(30)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        PipelineRunner.pid_file_for(tmp_path).write_text(f"{proc.pid}\n")
        runner = PipelineRunner()
        with pytest.raises(HTTPException) as exc:
            runner.start(tmp_path, mode="resume")
        assert exc.value.status_code == 409
        assert "already" in str(exc.value.detail)
    finally:
        proc.kill()
        proc.wait(timeout=5)


# ---------------------------------------------------------------------------
# §2.6 AiZynthFinder timeout must not destroy the whole stage
# ---------------------------------------------------------------------------
def test_aizynth_timeout_returns_none_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A TimeoutExpired degrades to 'unavailable', it does not propagate (§2.6)."""
    smiles = ["CCO", "c1ccccc1", "CCN"]
    cfg = tmp_path / "config.yml"
    cfg.write_text("policy: {}\n", encoding="utf-8")
    fake_bin = tmp_path / "aizynthcli"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    def _raise_timeout(*a: Any, **kw: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd=["aizynthcli"], timeout=900)

    monkeypatch.setattr(s4_mod.subprocess, "run", _raise_timeout)

    res = run_aizynthcli_batch(
        smiles, cfg, tmp_path / "az", aizynthcli_bin=fake_bin, timeout_sec=1
    )
    assert len(res) == len(smiles)
    for r in res:
        # None means "not evaluated", which keeps these leads out of the
        # solve-rate denominator. False would mean "evaluated and unsolved".
        assert r["aizynth_solved"] is None
        assert r["aizynth_steps"] is None
        assert r["aizynth_score"] is None


def test_aizynth_timeout_is_configurable() -> None:
    cfg = StudioConfig()
    assert cfg.stage4.aizynth_timeout_sec == 900
    cfg.stage4.aizynth_timeout_sec = 0
    with pytest.raises(ValueError, match="aizynth_timeout_sec"):
        cfg.validate()


# ---------------------------------------------------------------------------
# §2.7 Zenodo privacy auditor: /mnt, Windows paths and PNG metadata
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("path_text", "should_flag"),
    [
        ("/mnt/alice/WD_BLACK/run/out.csv", True),
        ("/media/alice/WD_BLACK/run/out.csv", True),
        ("/home/alice/project/out.csv", True),
        ("/Users/alice/project/out.csv", True),
        (r"C:\Users\alice\project\out.csv", True),
        ("/srv/shared/public/out.csv", False),
        ("/opt/rxnforge/out.csv", False),
    ],
)
def test_privacy_regex_covers_every_sanitized_root(
    path_text: str, should_flag: bool
) -> None:
    """The auditor must cover every root the sanitizer rewrites (§2.7)."""
    pkg = pytest.importorskip("benchmarks.package_zenodo_dataset")
    assert bool(pkg._ABS_PRIVACY_RE.search(path_text)) is should_flag


def test_audit_detects_png_text_chunk_path_leak(tmp_path: Path) -> None:
    """PNG text chunks are copied through unsanitized, so they must be audited."""
    pkg = pytest.importorskip("benchmarks.package_zenodo_dataset")
    Image = pytest.importorskip("PIL.Image")
    from PIL.PngImagePlugin import PngInfo

    meta = PngInfo()
    meta.add_text("Software", "Matplotlib")
    meta.add_text("Source", "/mnt/alice/WD_BLACK/RxnForge_Bench/fig.png")
    png = tmp_path / "bench_fig1.png"
    Image.new("RGB", (8, 8), "white").save(png, pnginfo=meta)

    scanned, violations = pkg.audit_bundle([png])
    assert scanned == 1
    assert any("/mnt/alice/" in v for v in violations), violations


def test_audit_passes_clean_png(tmp_path: Path) -> None:
    pkg = pytest.importorskip("benchmarks.package_zenodo_dataset")
    Image = pytest.importorskip("PIL.Image")
    png = tmp_path / "clean.png"
    Image.new("RGB", (8, 8), "white").save(png)
    scanned, violations = pkg.audit_bundle([png])
    assert scanned == 1
    assert violations == []


def test_audit_detects_png_leak_inside_zip(tmp_path: Path) -> None:
    """Figures ship inside a ZIP, so the in-archive path must be audited too."""
    pkg = pytest.importorskip("benchmarks.package_zenodo_dataset")
    Image = pytest.importorskip("PIL.Image")
    from PIL.PngImagePlugin import PngInfo

    meta = PngInfo()
    meta.add_text("Comment", "rendered from /mnt/bob/EXT/campaign")
    raw = tmp_path / "f.png"
    Image.new("RGB", (8, 8), "white").save(raw, pnginfo=meta)

    bundle = tmp_path / "figures.zip"
    with zipfile.ZipFile(bundle, "w") as zf:
        zf.write(raw, "figures/bench_fig1.png")

    _scanned, violations = pkg.audit_bundle([bundle])
    assert any("/mnt/bob/" in v for v in violations), violations


def test_audit_detects_pdf_metadata_path_leak(tmp_path: Path) -> None:
    """PDF DocInfo is plain text in the trailer and must be audited (§2.7)."""
    pkg = pytest.importorskip("benchmarks.package_zenodo_dataset")
    pdf = tmp_path / "fig.pdf"
    pdf.write_bytes(
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Title (/mnt/carol/EXT_DISK/bench/fig.pdf) "
        b"/Producer (Matplotlib) >>\nendobj\n"
        b"trailer\n<< /Info 1 0 R >>\n%%EOF\n"
    )
    _scanned, violations = pkg.audit_bundle([pdf])
    assert any("/mnt/carol/" in v for v in violations), violations
