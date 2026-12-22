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

---

## 7. Methodological Notes & Dataset Data Dictionary

Points a reader needs in order to interpret the published tables and figures
correctly. Each is a property of the methodology, not a defect.

### (a) GNINA `CNNaffinity` is sign-inverted for rank correlation
GNINA reports `CNNaffinity` on a **higher-is-better** scale, while every docking
engine reports **lower-is-better** scores. Before computing Spearman ρ,
`CNNaffinity` is negated so that a positive ρ always means *agreement* between
two metrics. In `bench_fig2` Panel B the affected axis label is written
`−GNINA CNNaff (inv.)`, and the panel subtitle states the inversion. `CNNscore`
is not inverted (it is a 0–1 pose-quality probability, used for display only).

### (b) Experiment 1 and campaign Stage 1 redocking can differ slightly
Both paths use the identical reference ligand PDBQT, `search_mode="balance"`,
`num_modes=9` and `seed=42`, so they are *configured* identically. Three
mechanisms still produce small run-to-run differences in redocking RMSD:

1. **Independent receptor preparation.** Exp 1 prepares the receptor under
   `exp1_redocking/<PDB>/`, while every campaign re-runs Stage 1 inside its own
   directory. PDBFixer's missing-atom rebuild is not bitwise deterministic, so
   the two `receptor.pdbqt` files differ marginally. The backend chain that
   produced each receptor is recorded in `stage1_validation.json`
   (`receptor_backends`) and copied into each Exp 1 `result.json`.
2. **Live VRAM clamping of `--max_gpu_memory`.** `compute_safe_gpu_memory_mb()`
   clamps the requested limit against *free* CUDA memory at dock time, so the
   effective value depends on what else was on the GPU. Both the requested and
   the effective value are now recorded
   (`requested_max_gpu_memory_mb` / `effective_max_gpu_memory_mb` in Exp 1
   `result.json`, and `redock_*_max_gpu_memory_mb` in `stage1_validation.json`).
3. **CUDA Monte-Carlo sampling.** Uni-Dock is seed-deterministic only for a fixed
   GPU model, driver version and batch configuration.

These are expected stochastic/environmental variance, not a scoring discrepancy.

### (c) Per-engine search volumes are not identical
| Engine | Search region | Note |
|---|---|---|
| Uni-Dock Vina / Vinardo | Axis-aligned **cube**, 20–26 Å per side | `compute_box_from_mol()`: ligand extent + 8 Å padding, clamped to [20, 26] Å |
| Uni-Dock AD4 | Same cube, rounded **up** to an even AutoGrid point count at 0.375 Å spacing | Up to ~0.4 Å larger per axis than the Vina box |
| PLANTS CHEMPLP | **Sphere**, radius = max(box)/2 clamped to [8, 18] Å | A 22 Å cube (≈10 650 Å³) becomes r = 11 Å (≈5 575 Å³), roughly half the volume |
| OpenEye FRED | Cube, via the Spruce receptor design unit | — |

A five-engine comparison is therefore matched on *binding site*, not on exact
search volume.

### (d) `vina_kcal` means two different things across stages
| File | `vina_kcal` holds | Units |
|---|---|---|
| `stage4_filter/top_candidates.csv` | The **primary engine's** score, whatever engine that is | That engine's own units |
| `stage5_redock/consensus_docking.csv` | The actual **Uni-Dock Vina** score | kcal/mol |

Stage 4 carries the primary engine's score under the historical `vina_kcal`
column name, so for a `plants_chemplp` campaign that column contains CHEMPLP
units. Use `primary_score` plus `primary_score_unit`
(`stage1_validation.json`) when reanalysing. `ligand_efficiency` is computed
only when the primary engine reports kcal/mol (`adapter.is_kcal_energy`).

### (e) `sampled_molecules` is a pre-deduplication count
`sampled_molecules` in Tables 2 and 3 is funnel row 0, *Raw Sampled
Trajectories* — the number of valid RxnFlow routes emitted by Stage 3, which
includes duplicate molecules. The unique-molecule count is funnel row 1,
*Sanitized & Deduplicated*, in `stage4_filter/funnel.csv`.

### (f) Scaffold counts exclude acyclic leads
`unique_scaffolds` counts distinct non-empty Bemis–Murcko scaffolds. A lead with
no ring system yields an empty scaffold and is omitted from the numerator while
still counted in `final_leads_n`, so the two columns have slightly different
populations.

### (g) Pass-rate denominators are reported explicitly
`posebusters_pass_pct`, `aizynth_solved_pct` and `novel_pct` are computed over
the leads for which that check actually returned a verdict, which is not
necessarily every generated lead: PoseBusters yields no verdict for a missing
pose file or an internal error, and AiZynthFinder yields none when its CLI is
absent or times out. Tables 2 and 3 therefore carry the matching
`posebusters_evaluated_n`, `aizynth_evaluated_n` and `novel_evaluated_n`
columns.

### (h) Novelty is gated on a non-empty reference set
`novel_pct` is reported as `—` (not `100.0`) whenever no ChEMBL known actives
were retrieved, and `stage4_novelty_summary.json` carries `novelty_verified`.
The known-actives download is capped at `max_molecules` (default 3000) and
spreads that budget evenly across resolved targets; `truncated`,
`max_molecules_cap` and `total_records_available` are recorded in both
`chembl_known_actives.meta.json` and `stage4_novelty_summary.json`, and Tables 2
and 3 carry `chembl_actives_truncated`. When truncation occurred, the novelty
filter ran against a subset of the target's actives and the reported novelty
percentage is an **upper bound**.

### (i) Consensus mean rank
`consensus_mean_rank` averages one rank per active scoring engine. Engines that
failed on a molecule are imputed the **worst** rank rather than dropped, so a
partially scored candidate cannot outrank a fully scored one; `engines_scored_n`
records how many engines genuinely produced a score. GNINA contributes a single
rank head (`CNNaffinity`) so it is weighted equally with each docking engine,
while `CNNscore` remains in the tables for display. The co-crystallized
reference is excluded from the ranking population — generated leads rank
cleanly 1..N, the reference carries `consensus_rank = 0`, and `reference_rank`
reports where it would fall among the leads.
