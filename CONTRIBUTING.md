# Contributing to RxnForge

Contributions, bug reports, new docking engine adapters, and workflow improvements are warmly welcomed!

## Development Setup

```bash
git clone https://github.com/MoazHosnyTaha/RxnForge.git
cd RxnForge
bash install.sh --yes
```

## Code Quality Checks

Before opening a pull request, run:

```bash
bash -n install.sh
node --check rxnforge/gui/static/app.js
ruff format --line-length 90 rxnforge tests
ruff check rxnforge tests
pytest -v tests/
```

## Adding a New Docking Engine Adapter

1. Subclass `DockingEngineAdapter` in `rxnforge/docking/`.
2. Implement `detect_availability()`, `prepare_receptor()`, and `dock_batch()`, writing normalized multi-mode SDFs via `write_canonical_modes_sdf()`.
3. Register the adapter in `rxnforge/docking/__init__.py` and add its verified citation key(s) to `rxnforge/reporting/citations.py`.
4. Add unit tests covering availability degradation, command/config generation, and output parsing in `tests/test_docking_engines.py`.
