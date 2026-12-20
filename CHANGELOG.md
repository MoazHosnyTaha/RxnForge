# Changelog

All notable changes to **RxnForge** are documented in this file.

## [1.0.1] - 2026-12-20

### Fixed & Hardened
- **Receptor & Ligand Prep Hardening:** Added metal-safe deposited H/D atom stripping (preserving HETATM metals such as `HG`/`HF`/`HO`), a PDBFixer clashing C-terminal `OXT`/`HXT` sanitizer, Open Babel `--partialcharge gasteiger` fallback charges + AutoGrid4 zero-charge PDBQT auto-repair, and crystal 3D SDF/PDBQT conformer preservation across multi-engine redocking.
- **Stage 4 Reliability:** Added 4-attempt exponential-backoff ChEMBL pagination retries (with `Connection: close` and page-size fallback) for 10k+ active targets and switched single-worker `aizynthcli` execution to in-process mode (omitting `--nproc 1`) to avoid fork memory overhead and OOM kills.
- **Non-Vina Primary Engine Reporting:** Fixed Stage 5 Table 3 (`.docx`, `.md`, and Rich console) and Lead Cards so the active primary engine + `ΔRef` always appear first alongside `LE(Vina)` immediately after `Vina` with zero duplicate columns; updated Stage 4 Step 8 funnel text and Figure 2/7/8 labels dynamically.
- **Publication Figure Polish:** Upgraded `fig05` Panel A to a column-normalized annotated heatmap matrix (`11 × 6`) when 4+ scoring engines are active (with `★` primary-engine highlighting, PoseBusters `✓`/`✗`, and widened horizontal spacing), added AABB collision-free 2D distance-pill placement (`interaction_2d.py`), clamped `fig03` PCA callouts inside plot headroom, and elevated `bench_fig2` boxplot median pills cleanly above whiskers/outliers.

### Added
- **Resumable ChemRxiv Preprint Benchmark Suite** (`benchmarks/run_preprint_benchmark.py` and `benchmarks/README.md`) covering 5-engine redocking across 5 public PDB targets, Meeko macrocycle glue-atom ablation, full de novo case studies, pluggable-oracle ablation, graceful `SIGTERM` pause/resume, and automated CSV/Markdown/LaTeX table + figure aggregation (64 passing unit tests).

## [1.0.0] - 2026-12-19

### Added
- **Standalone `rxnforge` Package (`v1.0.0`)** with bundled MIT reaction templates (`explore`, `explore-expanded`, `cgflow`) and 5,000-block demo catalog (`example_5k.smi`), eliminating any dependency on a local parent `RxnFlow` checkout.
- **5-Engine Pluggable Docking Architecture** (`unidock_vina`, `unidock_vinardo`, `unidock_ad4` via AutoGrid4, `plants_chemplp`, and `openeye_fred` with Spruce + OMEGA) unified across Stages 1, 3, and 5, Desktop GUI, 3D/2D Pose Studio, figures, and dynamic Word/BibTeX citations.
- **One-Command Self-Contained Installer** (`environment.yml` + `install.sh`) supporting `micromamba` / `mamba` / `conda`, GPU/CPU auto-detection, conda-forge GPU `unidock` & `autogrid4`, optional `--with-gnina` (with GPU cuDNN wrapper), `--with-aizynth` (isolated environment + USPTO/ZINC models), and `--with-desktop`.
- **Commercial Building-Block Utility (`rxnforge-catalog`)** for streaming ZINC20/22 in-stock building blocks, auto-discovering the latest eMolecules monthly release (with reactive-handle SMARTS filtering & sampling stride), and curating local vendor `.smi`/`.sdf`/`.sdf.gz`/`.zip`/`.csv` catalogs.
- **Mid-Stage-3 Checkpoint Pause, Graceful `SIGTERM` Stop & In-Place Resume** with legacy `rxnflow_studio` checkpoint compatibility and early EMA sampling finish mode.
- **Desktop Workbench & Interactive 3D + Synced 2D Pose Studio** (`rxnforge-gui`) with multi-pose inspection (Modes 1–9), dashed 3D interaction lines, visual cross-drive File & Folder Browser, external-drive recent projects registry, and active-mount disk telemetry.
- **Publication Figure Suite (Figures 1–8)** in PNG (300–600 DPI), SVG, and PDF, native 2D protein–ligand interaction engine, scale-safe mixed-engine consensus charts, and automated publication-draft Word (`.docx`) + `references.bib` generator.
- **Smart ChEMBL Novelty Resolution** combining RCSB + PDBe SIFTS UniProt mapping, human-ortholog ranking, protein-complex support, and manual UniProt/ChEMBL overrides.
