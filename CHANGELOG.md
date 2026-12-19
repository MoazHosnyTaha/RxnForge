# Changelog

All notable changes to **RxnForge** are documented in this file.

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
