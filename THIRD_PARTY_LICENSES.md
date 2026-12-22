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
| **PLIP** | GPL-2.0 | Protein–ligand non-covalent interaction profiling |
| **ProLIF** | Apache-2.0 | Protein–ligand interaction fingerprinting |
| **AiZynthFinder** (optional) | MIT | Independent neural MCTS retrosynthesis cross-check |
| **spyrmsd** | MIT | Symmetry-corrected heavy-atom RMSD calculations |
| **PyMOL (Open-Source)** | Custom Permissive (BSD-like) | 3D visualization scripts & optional headless publication renders |
| **PLANTS** (optional external) | Academic Freeware | Optional `CHEMPLP` / `PLP` CPU docking backend (user-supplied binary) |
| **OpenEye FRED / OMEGA / Spruce** (optional external) | Commercial / Academic License | Optional `Chemgauss4` docking backend (user-supplied binaries & `OE_LICENSE`) |

## GPL-Licensed Dependencies & Combined-Work Notice

RxnForge itself is MIT-licensed and **contains, vendors, or redistributes no GPL-licensed
source code**. The GPL-licensed tools listed above are never shipped inside this repository
or inside the RxnForge wheel/sdist; they are installed separately by the user into the
user's own environment (via `environment.yml`, `install.sh`, or the user's package manager).

How RxnForge reaches each GPL tool:

| Tool | License | Invocation | Notes |
|---|---|---|---|
| **AutoGrid4** | GPL-2.0 | Separate process (`subprocess.run(["autogrid4", ...])`) | Arm's-length invocation of an independent executable; no linking or combined work. |
| **Open Babel** | GPL-2.0 | Separate process (`obabel`) **and** in-process Python bindings (`from openbabel import openbabel`) | The in-process import is optional and guarded, with a `subprocess` fallback on every call site. |
| **PLIP** | GPL-2.0 | In-process Python import (`from plip.structure.preparation import PDBComplex`) | Optional Stage 5 interaction backend; RxnForge falls back to ProLIF (Apache-2.0) or its built-in RDKit geometric profiler when PLIP is absent. |

**Consequence for users.** A *running environment* in which RxnForge imports PLIP and/or the
Open Babel Python bindings in-process constitutes a combined work, and that combined work is
governed by the upstream GPL-2.0 terms in addition to RxnForge's MIT license. Users who
intend to **redistribute** such an environment (for example as a container image, a bundled
appliance, or a derived product) are responsible for complying with GPL-2.0 for the combined
work. Users who merely run RxnForge locally, and users who select the ProLIF or RDKit
interaction backends and avoid the Open Babel bindings, are unaffected.

Distributing RxnForge's own source code, under MIT alone, remains unaffected in all cases.
