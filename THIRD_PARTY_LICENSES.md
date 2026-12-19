# Third-Party Licenses & Upstream Attributions

**RxnForge** is released under the MIT License (`LICENSE`). It bundles lightweight MIT/BSD assets and orchestrates open-source (and optional academic/commercial) scientific engines listed below.

## Bundled Assets

1. **RxnFlow v2 Reaction Templates & Demo Building-Block Catalog** (`rxnforge/data/templates/` and `rxnforge/data/building_blocks/example_5k.smi`)
   - **Upstream Project:** [SeonghwanSeo/RxnFlow](https://github.com/SeonghwanSeo/RxnFlow)
   - **Copyright:** Copyright (c) 2024 Seonghwan Seo
   - **License:** MIT License
   - **Citation:** Seo S, Kim M, Shen T, Ester M, Park J, Ahn S, Kim WY. *Generative Flows on Synthetic Pathway for Drug Design*. ICLR 2025.

2. **3Dmol.js** (`rxnforge/gui/static/vendor/3Dmol-min.js`)
   - **Upstream Project:** [3dmol/3Dmol.js](https://github.com/3dmol/3Dmol.js)
   - **License:** BSD 3-Clause License
   - **Citation:** Rego N, Koes D. *3Dmol.js: molecular visualization with WebGL*. Bioinformatics 2015;31(8):1322–1324.

## External & Installed Scientific Dependencies

| Software / Library | License | Role in RxnForge |
|---|---|---|
| **RxnFlow v2** (`rxnflow`) | MIT | Reaction-governed GFlowNet synthesis environment, training & EMA sampling |
| **Uni-Dock** (`unidock`) | Apache-2.0 | GPU-accelerated Vina, Vinardo, and AutoDock4 docking |
| **AutoGrid4** (`autogrid`) | GPL-2.0 | AutoDock4 affinity grid map generation for `unidock_ad4` |
| **RDKit** | BSD 3-Clause | Cheminformatics, ETKDGv3 conformers, PAINS/Brenk, ECFP4 clustering, 2D depictions |
| **Open Babel** | GPL-2.0 | Physiological pH protonation, format conversions, MOL2/PDBQT fallback |
| **PDBFixer / OpenMM** | MIT / LGPL-3.0 | Receptor missing-atom repair & physiological pH protonation |
| **Meeko** | LGPL-2.1 | Receptor & ligand PDBQT preparation and multi-pose SDF reconstruction |
| **GNINA** (optional) | Apache-2.0 / GPL-2.0 | Deep-learning 3D CNN pose rescoring (`CNNscore`, `CNNaffinity`) |
| **PoseBusters** | BSD 3-Clause | Physical geometry, bond-length, ring-planarity & steric-clash auditing |
| **PLIP** | Apache-2.0 | Protein–ligand non-covalent interaction profiling |
| **ProLIF** | Apache-2.0 | Protein–ligand interaction fingerprinting |
| **AiZynthFinder** (optional) | MIT | Independent neural MCTS retrosynthesis cross-check |
| **spyrmsd** | MIT | Symmetry-corrected heavy-atom RMSD calculations |
| **PyMOL (Open-Source)** | Custom Permissive (BSD-like) | 3D visualization scripts & optional headless publication renders |
| **PLANTS** (optional external) | Academic Freeware | Optional `CHEMPLP` / `PLP` CPU docking backend (user-supplied binary) |
| **OpenEye FRED / OMEGA / Spruce** (optional external) | Commercial / Academic License | Optional `Chemgauss4` docking backend (user-supplied binaries & `OE_LICENSE`) |
