# RxnForge Preprint Benchmark Suite

Reproducible, pause-and-resume-anytime benchmark orchestrator ([run_preprint_benchmark.py](run_preprint_benchmark.py)) covering four modular experiments across five strictly public, non-covalent PDB targets (`1KE6`, `3MXF`, `6W63`, `3ERT`, `1M17`):

| Experiment | Scope | Key Outputs |
|---|---|---|
| **Exp 1 (`exp1`)** | 5 public PDB targets × 5 docking engines (`unidock_vina`, `unidock_vinardo`, `unidock_ad4`, `plants_chemplp`, `openeye_fred`) + Meeko 7-membered-ring `rigid_macrocycles` ablation | `table1_redocking_5engines.{csv,md,tex}`, `table5_meeko_macrocycle_ablation.{csv,md,tex}`, `bench_fig1_5engine_redocking.{png,svg,pdf}` |
| **Exp 2 (`exp2`)** | Full Stage 1→5 de novo campaigns on **CDK2 (`1KE6`)** and **BRD4 BD1 (`3MXF`)** sharing one prepared Stage 2 environment | `table2_denovo_case_studies.{csv,md,tex}`, per-campaign `final_report.docx`, `references.bib`, and `fig01`–`fig08` |
| **Exp 3 (`exp3`)** | Matched-budget pluggable-oracle ablation on `1KE6` comparing `unidock_vina`, `unidock_vinardo`, and `unidock_ad4` with all-5-engine + GNINA cross-docking | `table3_oracle_comparison.{csv,md,tex}`, `bench_fig2_oracle_cross_docking.{png,svg,pdf}` |
| **Exp 4 (`exp4`)** | Safe re-runnable aggregation (handles partial runs gracefully with `PENDING` rows) | All 5 table trios, both benchmark figures, `table4_runtime_vram_profile.{csv,md,tex}`, `benchmark_summary.json`, `benchmark_report.md` |

---

## Prerequisites

1. Activate the `rxnforge` environment (`micromamba activate rxnforge`).
2. Optional engines (`OPENEYE_DIR`, `OE_LICENSE`, `PLANTS_BIN`) declared in `~/.config/rxnforge/env` are automatically sourced for all child processes.
3. Have a commercial building-block `.smi` catalog ready (e.g., an 80k eMolecules or ZINC catalog prepared via `rxnforge-catalog`).

---

## Common Commands

### 1. Dry-Run Pre-Flight Check (Zero GPU Use)
Inspect resolved engines, catalog SHA-256/block count, free disk space, and the ordered task queue:

```bash
python benchmarks/run_preprint_benchmark.py \
  --out-dir /path/to/external/RxnForge_Preprint_Benchmark \
  --catalog /path/to/catalog_80k.smi \
  --dry-run
```

### 2. Launch Full Benchmark (Pause & Resume Anytime)

```bash
python benchmarks/run_preprint_benchmark.py \
  --out-dir /path/to/external/RxnForge_Preprint_Benchmark \
  --catalog /path/to/catalog_80k.smi \
  --steps 750 \
  --oracle-steps 350 \
  --samples 5000 \
  --oracle-samples 2000 \
  --gpu-mb 2000 \
  --workers 4
```

### 3. Pause Cleanly (`Ctrl+C`)
Press **`Ctrl+C` once** at any time:
- The orchestrator forwards `SIGTERM` to the active `rxnforge` process and waits up to **45 seconds** for Stage 3 to write an atomic emergency checkpoint (`checkpoints/latest.ckpt`).
- `benchmark_state.json` records `status: "paused"`, accumulated `elapsed_sec`, and the exact saved `checkpoint_step`, then exits cleanly with code `130`.
- Re-running the **exact same command** skips completed tasks/stages and resumes Stage 3 in-place from the saved step.

### 4. Check Live Progress (Zero GPU Use)

```bash
python benchmarks/run_preprint_benchmark.py \
  --out-dir /path/to/external/RxnForge_Preprint_Benchmark \
  --status
```

### 5. Selective Execution, Partial Aggregation & Retrying Failures

```bash
# Run only Experiment 1 (5 targets x 5 engines + Meeko ablation)
python benchmarks/run_preprint_benchmark.py --out-dir /path/to/bench --only exp1

# Stop cleanly right after Exp 2 CDK2 finishes
python benchmarks/run_preprint_benchmark.py --out-dir /path/to/bench --catalog /path/to/catalog.smi --stop-after exp2_cdk2_1ke6_full

# Regenerate partial or final tables & figures at any time (zero GPU use)
python benchmarks/run_preprint_benchmark.py --out-dir /path/to/bench --only exp4

# Re-run any previously failed tasks while keeping all completed tasks intact
python benchmarks/run_preprint_benchmark.py --out-dir /path/to/bench --catalog /path/to/catalog.smi --retry-failed
```

### 6. Fast Self-Test (`--smoke`)
Verifies Exp 1 redocking, real `SIGTERM` Stage 3 pause/resume, and Exp 4 table/figure generation in an isolated temporary directory (~2 min):

```bash
python benchmarks/run_preprint_benchmark.py --smoke --no-inhibit-sleep
```
