<p align="center">
  <img src="rxnforge/assets/rxnforge.svg" width="110" alt="RxnForge Logo" />
</p>

<h1 align="center">RxnForge</h1>

<p align="center">
  <strong>A Synthesis-Aware, Multi-Engine De Novo Drug Design Workbench</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white" alt="Python 3.10" />
  <img src="https://img.shields.io/badge/License-MIT-10B981" alt="MIT License" />
  <img src="https://img.shields.io/badge/Platform-Linux%20%7C%20Ubuntu-E95420?logo=ubuntu&logoColor=white" alt="Linux / Ubuntu" />
  <img src="https://img.shields.io/badge/Version-1.0.1-1B365D" alt="Version 1.0.1" />
  <a href="https://github.com/MoazHosnyTaha/RxnForge/actions/workflows/ci.yml"><img src="https://github.com/MoazHosnyTaha/RxnForge/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://doi.org/10.5281/zenodo.25418414"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25418414.svg" alt="DOI" /></a>
  <a href="https://orcid.org/0009-0001-1389-9305"><img src="https://img.shields.io/badge/ORCID-0009--0001--1389--9305-A6CE39?logo=orcid&logoColor=white" alt="ORCID 0009-0001-1389-9305" /></a>
</p>

---

**RxnForge** automates an end-to-end, publication-ready, synthesis-aware *de novo* drug design workflow powered by **RxnFlow v2** GFlowNets and a **5-engine pluggable docking layer** — delivered as both an interactive colorful CLI (`rxnforge`) and a native Linux desktop workbench (`rxnforge-gui`) with an embedded **3D + Synced 2D Molecular Pose Studio**.

## Key Highlights

- **5-Stage End-to-End Pipeline:**
  1. **Target Prep & Oracle Validation:** RCSB PDB + PDBe SIFTS metadata, deterministic altloc handling, PDBFixer missing-atom repair & physiological pH protonation, CCD bond-order restoration, automatic grid definition, and symmetry-corrected redocking validation (`spyrmsd`).
  2. **Synthesis Chemical Space:** Bundled MIT-licensed RxnFlow v2 reaction templates (`explore`, `explore-expanded`, `cgflow`) and 5k demo catalog (`example_5k.smi`), plus `rxnforge-catalog` for fetching 80k–100k commercial building blocks.
  3. **GFlowNet Training & Mid-Run Checkpoint Pause/Resume:** GPU/CPU multi-objective optimization (Docking + QED) with VRAM OOM guarding, engine-namespaced oracle caching, graceful `SIGTERM` emergency checkpointing, in-place resume, and early EMA sampling finish mode.
  4. **Cheminformatics Triage, ChEMBL Novelty & Route Audit:** Parallel RDKit PAINS/Brenk/Lipinski/Veber filtering, ECFP4 Butina clustering, smart RCSB+SIFTS ChEMBL novelty (handling chimeric PDBs, orthologs, and protein complexes), external ADMETlab/SwissADME merge, optional AiZynthFinder cross-check, and dummy-atom-free 2D synthesis route diagrams.
  5. **Consensus Re-Docking, Orthogonal Rescoring & Geometry QC:** Multi-engine consensus ranking across up to 5 docking engines + optional GNINA 3D CNN rescoring, PoseBusters geometry auditing, PLIP/ProLIF interaction profiling, multi-pose SDF catalogs (Modes 1–9), and MD/DFT-ready `final_leads/`.
- **Interactive Desktop Workbench (`rxnforge-gui`):** Persistent 3Dmol.js scene with instant keyboard (`←`/`→`) pose stepping across all engines & modes, color-coded 3D dashed interaction lines, on-demand cached 2D interaction diagrams, visual cross-drive File & Folder Browser, and live convergence streaming.
- **Publication-Grade Reporting:** One-click 8-figure journal suite (PNG 300–600 DPI, SVG, PDF + submission ZIP) and dynamically cited Word (`.docx`) manuscript draft + `references.bib`.

---

## Quick Installation (Linux / Ubuntu)

```bash
git clone https://github.com/MoazHosnyTaha/RxnForge.git
cd RxnForge
bash install.sh --with-desktop
```

After installation:

```bash
micromamba activate rxnforge   # or: conda activate rxnforge
rxnforge-gui                   # Launch the Desktop Workbench & 3D Pose Studio
```

### Optional Installer Flags

| Flag | Description |
|---|---|
| `--with-gnina` | Downloads the latest official Linux static GNINA binary with an automatic GPU cuDNN `LD_LIBRARY_PATH` wrapper |
| `--with-aizynth` | Creates an isolated `rxnforge-aizynth` environment + downloads public USPTO neural models & ZINC stock into `~/aizynth_data` |
| `--with-desktop` | Installs `~/.local/bin/rxnforge-app`, app-menu entry, custom SVG/PNG icon, and `~/Desktop/RxnForge.desktop` |
| `--prefix <path>` | Installs the environment into a custom folder or external drive |
| `--cpu-only` | Installs CPU-only PyTorch and skips GPU Uni-Dock |
| `--cuda <12.1\|12.4\|12.8>` | Overrides auto-detected CUDA wheel index |
| `--dry-run` | Prints every resolved command without modifying disk |
| `--yes` | Non-interactive installation |

Verify your environment at any time:

```bash
rxnforge --preflight
```

### Python Version & Platform Notes

RxnForge v1.0.x pins **Python 3.10** (`environment.yml`) because the full
scientific stack — RDKit, OpenMM/PDBFixer, Open Babel, Meeko, AiZynthFinder and
the pinned RxnFlow v2 commit — is validated together on that interpreter, and
all published v1.0.1 benchmarks were produced on it (Python 3.10.22,
`torch 2.11.0+cu128`). Python 3.10 reached upstream end-of-life in October 2026
and no longer receives security fixes, so **migration to Python 3.11+ is planned
for v1.1.0**, once every pinned dependency is revalidated. `pyproject.toml`
declares `requires-python = ">=3.10"` and RxnForge's own code is 3.11-compatible;
the constraint is the dependency set, not the package.

`install.sh` installs `torch>=2.1,<3.0` with an upper bound so a future major
PyTorch release cannot silently break a fresh install against the pinned RxnFlow
commit.

---

## Supported Docking Engines

RxnForge supports **5 pluggable docking engines** selectable as your primary oracle (Stages 1, 3, and 5) and freely combinable in Stage 5 consensus re-docking:

| Engine ID | Software / Scoring | Compute | Availability |
|---|---|---|---|
| `unidock_vina` | **Uni-Dock** — AutoDock Vina (`kcal/mol`) | GPU | Installed by default (`conda-forge`) |
| `unidock_vinardo` | **Uni-Dock** — Vinardo (`kcal/mol`) | GPU | Installed by default (`conda-forge`) |
| `unidock_ad4` | **Uni-Dock + AutoGrid4** — AutoDock4 (`kcal/mol`) | GPU + CPU maps | Installed by default (`conda-forge`) |
| `plants_chemplp` | **PLANTS** — `CHEMPLP` / `PLP` (`score`) | CPU parallel | Optional (place binary in `~/bin/PLANTS1.2` or set `PLANTS_BIN`) |
| `openeye_fred` | **OpenEye FRED** — `Chemgauss4` + Spruce/OMEGA (`score`) | CPU parallel | Optional commercial/academic license (`OPENEYE_DIR` & `OE_LICENSE`) |

### Custom Local Tool Paths for Desktop Launches (`~/.config/rxnforge/env`)

When launching from Ubuntu's desktop icon (`~/.local/bin/rxnforge-app`), optional tool paths can be declared cleanly in `~/.config/rxnforge/env` (sourced automatically if present):

```bash
# Optional ~/.config/rxnforge/env
export OPENEYE_DIR="/opt/openeye/OpenEye-applications"
export OE_LICENSE="$HOME/.openeye/oe_license.txt"
export PLANTS_BIN="$HOME/bin/PLANTS1.2"
```

---

## Quick Start

### 1. Run a 2-Minute End-to-End Smoke Test (PDB `1KE6`)

Works standalone from **any** directory using bundled reaction templates and `example_5k.smi`:

```bash
rxnforge --smoke-test --project-dir ./runs/smoke_1ke6 --non-interactive
```

### 2. Fetch a Commercial Building-Block Catalog (`rxnforge-catalog`)

```bash
# Stream & curate 80,000 ZINC20/22 in-stock building blocks
rxnforge-catalog fetch --source zinc-bb --tier 50 --max-blocks 80000 --out ~/catalogs/zinc_bb_80k.smi

# Stream & curate 100,000 reactive-handle building blocks from latest eMolecules release
rxnforge-catalog fetch --source emolecules --max-blocks 100000 --stride 5 --out ~/catalogs/emolecules_100k.smi

# Curate a local Enamine Stock .zip/.sdf/.smi/.csv archive
rxnforge-catalog curate --input Enamine_Stock_BB.zip --id-field CatalogID --require-reactive-handle --out ~/catalogs/enamine_curated.smi

# Verify any .smi building-block catalog
rxnforge-catalog verify ~/catalogs/zinc_bb_80k.smi
```

### 3. External-Drive Campaign Workflow & Checkpoint Pause/Resume

Large production campaigns (10,000+ sampled molecules, multi-gigabyte synthesis environments, and checkpoints) run natively on external drives (e.g., `/media/$USER/EXTERNAL_DRIVE/Campaigns/MyTarget`):

- Use **`📁 Browse…`** in the Dashboard or Stage 2 to jump directly to mounted external drives and create new campaign folders inline.
- Click **`■ Stop Run`** during Stage 3 to write a clean atomic checkpoint (`checkpoints/latest.ckpt`); resume later with **`↻ Resume`** or jump straight to sampling via **`⚡ Finish from Checkpoint`** (`rxnforge --resume --sample-from-checkpoint`).

---

## Publication Outputs

Every completed campaign writes:

- `stage5_redock/final_report.docx` & `references.bib` — Complete manuscript-ready report with dynamically numbered citations matching only the tools actually executed.
- `stage5_redock/figures/` (`fig01`–`fig08` in PNG 300–600 DPI, SVG, PDF + `figures_bundle.zip`):
  - **Fig 1:** Stage 1 Target Redocking Validation (Modes vs. Symmetry RMSD)
  - **Fig 2:** Stage 3 GFlowNet Convergence Curves (Docking Score, QED, Reward, Diverse Modes)
  - **Fig 3:** Chemical Space 2D ECFP4 PCA & 6-Property Enrichment Profiles
  - **Fig 4:** Virtual Screening Funnel, ChEMBL Novelty, Reaction Templates & BOILED-Egg ADMET Map
  - **Fig 5:** Multi-Engine Consensus Re-Docking (scale-safe normalized bars when mixing scoring scales), Orthogonal Quadrant & Binding-Mode Funnel
  - **Fig 6:** Binding-Pocket Residue × Ligand Interaction Heatmap & Reference Contact Recovery
  - **Fig 7:** Native 2×2 2D Protein–Ligand Interaction Plate (Co-Crystal Reference + Top 3 Leads)
  - **Fig 8:** Clean 2D Multi-Step Synthesis Pathway Plate (Top 3 Leads)
- `stage5_redock/final_leads/` — MD/DFT-ready `*_complex.pdb`, `*_pose.sdf`, `*_pose.pdb`, and `visualize_top_leads.pml`.

---

## How to Cite

**Author:** Moaz Hosny Taha — Faculty of Pharmacy, Sinai University ([ORCID: 0009-0001-1389-9305](https://orcid.org/0009-0001-1389-9305))

**Zenodo DOIs:** v1.0.1 Version DOI [`10.5281/zenodo.25449357`](https://doi.org/10.5281/zenodo.25449357) · All-Versions Concept DOI [`10.5281/zenodo.25418414`](https://doi.org/10.5281/zenodo.25418414)

If you use **RxnForge** in your publications, please cite RxnForge alongside upstream **RxnFlow v2** and the docking/QC tools used in your campaign (all automatically formatted inside `references.bib` and `CITATION.cff`):

```bibtex
@misc{taha2026rxnforge,
  author = {Taha, Moaz Hosny},
  title = {{RxnForge: A Synthesis-Aware, Multi-Engine De Novo Drug Design Workbench}},
  howpublished = {Faculty of Pharmacy, Sinai University (v1.0.1)},
  year = {2026},
  publisher = {Zenodo},
  doi = {10.5281/zenodo.25449357},
  url = {https://github.com/MoazHosnyTaha/RxnForge},
}

@inproceedings{seo2025rxnflow,
  author = {Seo, Seonghwan and Kim, Minsu and Shen, Tony and Ester, Martin and Park, Jinkyoo and Ahn, Sungsoo and Kim, Woo Youn},
  title = {{Generative Flows on Synthetic Pathway for Drug Design}},
  booktitle = {Thirteenth International Conference on Learning Representations (ICLR)},
  year = {2025},
  url = {https://arxiv.org/abs/2410.04542},
}
```

## License

**RxnForge** is released under the [MIT License](LICENSE). See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for upstream software and bundled asset attributions.

RxnForge itself ships **no GPL-licensed source code**. Some of the external
scientific tools it orchestrates are GPL-2.0 — **AutoGrid4** (separate process),
**Open Babel** and **PLIP** (optional in-process Python imports) — and are
installed separately into your own environment by `install.sh` or
`environment.yml`. A *running environment* that imports PLIP or the Open Babel
bindings forms a combined work governed by the upstream GPL-2.0 terms in
addition to RxnForge's MIT license; this matters if you **redistribute** such an
environment (for example as a container image). Running RxnForge locally, or
selecting the ProLIF (Apache-2.0) or built-in RDKit interaction backends, is
unaffected. See the
[GPL-Licensed Dependencies & Combined-Work Notice](THIRD_PARTY_LICENSES.md#gpl-licensed-dependencies--combined-work-notice).
