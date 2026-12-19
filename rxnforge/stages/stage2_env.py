"""Stage 2: RxnFlow v2 Synthesis Environment Preparation."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from rdkit import Chem, RDLogger
from rich.table import Table

from rxnforge.config import PipelineState, StudioConfig, resolve_data_dir
from rxnforge.ui import (
    PresetOption,
    console,
    error_panel,
    info_panel,
    prompt_confirm,
    prompt_preset_param,
    prompt_select,
    prompt_text,
    stage_banner,
)

logger = logging.getLogger(__name__)
RDLogger.DisableLog("rdApp.*")

TEMPLATE_DESCRIPTIONS: dict[str, str] = {
    "explore": (
        "26 bimolecular + 4 unimolecular reactions WITH compatibility exclusions "
        "(Recommended for realistic synthesis)"
    ),
    "explore-expanded": (
        "Same reactions WITHOUT compatibility exclusions "
        "(broader chemical space, lower synthetic stringency)"
    ),
    "cgflow": (
        "38 bimolecular + 4 unimolecular CGFlow templates (broadest reaction diversity)"
    ),
}


def validate_building_block_smi(smi_path: Path, sample_check: int = 50) -> dict[str, Any]:
    """Validate headerless ``SMILES<TAB>ID`` building-block catalog and count entries."""
    if not smi_path.is_file():
        raise FileNotFoundError(f"Building-block .smi file not found: {smi_path}")

    total_lines = 0
    malformed = 0
    invalid_smiles = 0
    checked = 0
    tab_delimited = 0
    sample_ids: list[str] = []

    with smi_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            total_lines += 1
            parts = line.split("\t") if "\t" in line else line.split()
            if "\t" in line:
                tab_delimited += 1
            if len(parts) < 2:
                malformed += 1
                continue
            if checked < sample_check:
                checked += 1
                mol = Chem.MolFromSmiles(parts[0])
                if mol is None:
                    invalid_smiles += 1
                elif len(sample_ids) < 3:
                    sample_ids.append(parts[1])

    if total_lines == 0:
        raise ValueError(f"Building-block catalog is empty: {smi_path}")

    digest = hashlib.sha256()
    with smi_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)

    return {
        "path": str(smi_path.resolve()),
        "line_count": total_lines,
        "malformed_lines": malformed,
        "sampled_checked": checked,
        "sampled_invalid_smiles": invalid_smiles,
        "tab_delimited_ratio": round(tab_delimited / max(1, total_lines), 3),
        "sample_ids": sample_ids,
        "sha256": digest.hexdigest(),
    }


def _resolve_template_config(data_dir: Path, template_set: str) -> Path:
    candidates = [
        data_dir / "templates" / template_set / "config.yaml",
        data_dir / "data" / "templates" / template_set / "config.yaml",
        resolve_data_dir() / "templates" / template_set / "config.yaml",
    ]
    for cfg_path in candidates:
        if cfg_path.is_file():
            return cfg_path.resolve()
    raise FileNotFoundError(
        f"RxnFlow template config not found for '{template_set}': {candidates[0]}"
    )


def _summarize_prepared_env(
    env_dir: Path,
    smi_stats: dict[str, Any],
    template_set: str,
    max_reactions: int,
    max_synthons: int,
    synthon_max_atoms: int,
    min_library_size: int,
    druglikeness_threshold: float | None,
) -> dict[str, Any]:
    """Inspect RxnFlow v2 prepared environment outputs for publication Methods export."""
    sig_path = env_dir / "signature.json"
    sig = json.loads(sig_path.read_text(encoding="utf-8")) if sig_path.is_file() else {}

    rxn_path = env_dir / "reaction.yaml"
    rxn_data = (
        yaml.safe_load(rxn_path.read_text(encoding="utf-8")) if rxn_path.is_file() else {}
    )
    if isinstance(rxn_data, dict):
        birxn_count = len(
            rxn_data.get(
                "BiReaction",
                rxn_data.get("birxn", rxn_data.get("bimolecular", [])),
            )
        )
        unirxn_count = len(
            rxn_data.get(
                "UniReaction",
                rxn_data.get("unirxn", rxn_data.get("unimolecular", [])),
            )
        )
        total_rxns = (
            birxn_count + unirxn_count if (birxn_count or unirxn_count) else len(rxn_data)
        )
    elif isinstance(rxn_data, list):
        birxn_count = sum(
            1
            for r in rxn_data
            if isinstance(r, dict) and r.get("type", "").startswith("bi")
        )
        unirxn_count = len(rxn_data) - birxn_count
        total_rxns = len(rxn_data)
    else:
        birxn_count = unirxn_count = total_rxns = 0

    action_space_path = env_dir / "action_space.json"
    action_space = (
        json.loads(action_space_path.read_text(encoding="utf-8"))
        if action_space_path.is_file()
        else {}
    )

    synthon_dir = env_dir / "synthons"
    synthon_files = sorted(synthon_dir.glob("*.tsv")) if synthon_dir.is_dir() else []
    total_synthons = 0
    for tsv in synthon_files:
        # Subtract 1 if header line present
        lines = [
            ln
            for ln in tsv.read_text(encoding="utf-8", errors="ignore").splitlines()
            if ln.strip()
        ]
        total_synthons += max(
            0, len(lines) - (1 if lines and "smiles" in lines[0].lower() else 0)
        )

    bb_kept_path = env_dir / "building_blocks.smi"
    kept_blocks = (
        sum(
            1
            for ln in bb_kept_path.read_text(
                encoding="utf-8", errors="ignore"
            ).splitlines()
            if ln.strip()
        )
        if bb_kept_path.is_file()
        else smi_stats["line_count"]
    )

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rxnflow_version": sig.get("rxnflow_version", "2.x"),
        "env_dir": str(env_dir.resolve()),
        "source_building_blocks": smi_stats["path"],
        "source_block_count": smi_stats["line_count"],
        "retained_block_count": kept_blocks,
        "template_set": template_set,
        "template_description": TEMPLATE_DESCRIPTIONS.get(template_set, ""),
        "reaction_rules_total": total_rxns,
        "bimolecular_reactions": birxn_count,
        "unimolecular_reactions": unirxn_count,
        "synthon_library_count": len(synthon_files),
        "total_oriented_synthons": total_synthons,
        "action_space_keys": len(action_space) if isinstance(action_space, dict) else 0,
        "max_reaction_steps": max_reactions,
        "max_synthons": max_synthons,
        "synthon_max_atoms": synthon_max_atoms,
        "min_library_size": min_library_size,
        "druglikeness_threshold": druglikeness_threshold,
        "content_sha256": sig.get("content_sha256", ""),
    }


def run_stage2(
    config: StudioConfig,
    state: PipelineState,
    *,
    interactive: bool = True,
) -> dict[str, Any]:
    """Execute Stage 2: Build or Reuse RxnFlow v2 Synthesis Environment."""
    stage_banner(
        2,
        "Synthesis Environment Construction",
        "Convert building-block catalog and curated reaction templates into an "
        "indexed RxnFlow v2 synthon action space.",
    )
    state.mark_started(2)
    s2 = config.stage2
    data_dir = resolve_data_dir(config.rxnflow_data_dir or config.rxnflow_repo_dir)
    stage_dir = Path(config.project_dir) / "stage2_env"
    stage_dir.mkdir(parents=True, exist_ok=True)

    try:
        bundled_smi = data_dir / "building_blocks" / "example_5k.smi"
        if not s2.block_smi_path:
            s2.block_smi_path = str(bundled_smi)

        # 1. Interactive parameter configuration with guidance cards
        if interactive:
            bb_choice = prompt_select(
                "Select building-block catalog (headerless SMILES<TAB>ID lines):",
                [
                    (
                        "Bundled RxnFlow example_5k.smi (5,000 ZINC blocks — fast) "
                        f"[{bundled_smi.name}]",
                        "bundled",
                    ),
                    (
                        "Custom commercial catalog (.smi from Enamine / eMolecules)",
                        "custom",
                    ),
                ],
                default="bundled"
                if Path(s2.block_smi_path).resolve() == bundled_smi.resolve()
                else "custom",
                interactive=True,
            )
            if bb_choice == "bundled":
                s2.block_smi_path = str(bundled_smi)
            else:
                s2.block_smi_path = prompt_text(
                    "Path to custom building-block .smi file:",
                    default=s2.block_smi_path,
                    validator=lambda p: (
                        None if Path(p).is_file() else f"File not found: {p}"
                    ),
                    interactive=True,
                )

            s2.template_set = prompt_preset_param(
                "Reaction Template Set",
                "Defines medicinal chemistry reaction rules and reactant compatibility "
                "filters governing synthetic accessibility.",
                [
                    PresetOption(
                        "explore [Recommended]",
                        "explore",
                        TEMPLATE_DESCRIPTIONS["explore"],
                    ),
                    PresetOption(
                        "explore-expanded",
                        "explore-expanded",
                        TEMPLATE_DESCRIPTIONS["explore-expanded"],
                    ),
                    PresetOption("cgflow", "cgflow", TEMPLATE_DESCRIPTIONS["cgflow"]),
                ],
                default_value=s2.template_set,
                parser=str,
                validator=lambda v: (
                    None
                    if v in TEMPLATE_DESCRIPTIONS
                    else "Choose explore, explore-expanded, or cgflow."
                ),
                interactive=True,
            )

            s2.max_reactions = prompt_preset_param(
                "Maximum Reaction Steps",
                "Maximum sequential chemical transformations per molecule. "
                "2 steps mirrors Enamine REAL (fast, high wet-lab success); "
                "3 steps expands diversity.",
                [
                    PresetOption(
                        "2 steps [Recommended]",
                        2,
                        "Enamine REAL-like; fastest & most reliably synthesizable",
                    ),
                    PresetOption(
                        "3 steps (Thorough)",
                        3,
                        "Larger chemical diversity; longer synthesis routes",
                    ),
                ],
                default_value=s2.max_reactions,
                parser=int,
                validator=lambda v: None if 1 <= v <= 5 else "Must be between 1 and 5.",
                custom_hint="Enter integer steps (1–5)",
                interactive=True,
            )
            s2.max_synthons = min(
                s2.max_reactions + 1, max(s2.min_synthons, s2.max_reactions + 1)
            )

            config.num_workers = prompt_preset_param(
                "CPU Parallel Workers",
                "Number of CPU workers for synthon conversion, feature preprocessing, "
                "and parallel RDKit/Meeko/PoseBusters tasks. Higher counts speed up "
                "CPU work but increase RAM usage (~300–500 MB per worker).",
                [
                    PresetOption(
                        "Conservative (4 workers) [Recommended for <=16 GiB RAM]",
                        4,
                        "Low RAM contention",
                    ),
                    PresetOption(
                        "Balanced (8 workers)", 8, "Faster CPU prep if >=16 GiB RAM free"
                    ),
                    PresetOption(
                        "Max Safe (cores - 2)",
                        max(1, (shutil.os.cpu_count() or 4) - 2),
                        "Highest CPU throughput",
                    ),
                ],
                default_value=config.num_workers,
                parser=int,
                validator=lambda v: None if 1 <= v <= 64 else "Must be between 1 and 64.",
                custom_hint="Enter CPU worker count",
                interactive=True,
            )

        # 2. Validate building-block .smi before running prepare.py
        smi_path = Path(s2.block_smi_path).resolve()
        with console.status(
            f"[cyan]Validating building-block catalog {smi_path.name}...[/]"
        ):
            smi_stats = validate_building_block_smi(smi_path)

        info_panel(
            "Building-Block Catalog Validation",
            f"[bold]File:[/] {smi_stats['path']}\n"
            f"[bold]Total Blocks:[/] [green]{smi_stats['line_count']:,}[/]  |  "
            f"[bold]Malformed Lines:[/] {smi_stats['malformed_lines']}  |  "
            f"[bold]Sampled Invalid SMILES:[/] "
            f"{smi_stats['sampled_invalid_smiles']}/{smi_stats['sampled_checked']}\n"
            f"[bold]Sample IDs:[/] {', '.join(smi_stats['sample_ids']) or '—'}",
            border_style="green" if smi_stats["malformed_lines"] == 0 else "yellow",
        )
        if smi_stats["line_count"] < 500 and s2.min_library_size > 1:
            logger.info(
                "Small catalog detected (<500 blocks); setting min_library_size=1."
            )
            s2.min_library_size = 1

        template_cfg_path = _resolve_template_config(data_dir, s2.template_set)

        # Deterministic env fingerprint so identical configs can reuse cleanly
        prep_manifest = {
            "smi_sha256": smi_stats["sha256"],
            "template_set": s2.template_set,
            "synthon_max_atoms": s2.synthon_max_atoms,
            "min_library_size": s2.min_library_size,
            "druglikeness_threshold": s2.druglikeness_threshold,
        }
        manifest_hash = hashlib.sha256(
            json.dumps(prep_manifest, sort_keys=True).encode()
        ).hexdigest()[:10]
        env_dir = stage_dir / f"env_{s2.template_set}_{manifest_hash}"
        manifest_path = env_dir / "studio_prep_manifest.json"
        sig_path = env_dir / "signature.json"

        reuse_existing = False
        if sig_path.is_file() and manifest_path.is_file():
            try:
                old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if old_manifest == prep_manifest:
                    if interactive:
                        reuse_existing = prompt_confirm(
                            f"Matching prepared environment already exists at {env_dir}. "
                            "Reuse it?",
                            default=True,
                            interactive=True,
                        )
                    else:
                        reuse_existing = True
            except Exception:
                reuse_existing = False

        if reuse_existing:
            console.print(f"[green]Reusing verified prepared environment:[/] {env_dir}")
        else:
            if env_dir.exists():
                shutil.rmtree(env_dir)
            from rxnflow.envs.prepare.main import prepare_environment

            with console.status(
                f"[magenta]Building RxnFlow v2 environment ({s2.template_set}, "
                f"{smi_stats['line_count']:,} blocks, {config.num_workers} workers)...[/]"
            ):
                prepare_environment(
                    building_blocks=smi_path,
                    env_dir=env_dir,
                    config_path=template_cfg_path,
                    num_workers=config.num_workers,
                    min_library_size=s2.min_library_size,
                    max_atoms=s2.synthon_max_atoms,
                    druglikeness_threshold=s2.druglikeness_threshold,
                    druglikeness_device=config.device,
                )
            manifest_path.write_text(
                json.dumps(prep_manifest, indent=2) + "\n", encoding="utf-8"
            )

        s2.env_dir = str(env_dir.resolve())
        config.save_yaml()

        specs = _summarize_prepared_env(
            env_dir=env_dir,
            smi_stats=smi_stats,
            template_set=s2.template_set,
            max_reactions=s2.max_reactions,
            max_synthons=s2.max_synthons,
            synthon_max_atoms=s2.synthon_max_atoms,
            min_library_size=s2.min_library_size,
            druglikeness_threshold=s2.druglikeness_threshold,
        )
        specs_path = stage_dir / "chemical_space_specs.json"
        specs_path.write_text(json.dumps(specs, indent=2) + "\n", encoding="utf-8")

        tbl = Table(
            title="Prepared Chemical Space Specifications", header_style="bold magenta"
        )
        tbl.add_column("Metric", style="bold")
        tbl.add_column("Value")
        tbl.add_row(
            "Template Set",
            f"{specs['template_set']} ({specs['reaction_rules_total']} reactions)",
        )
        tbl.add_row(
            "Building Blocks (retained / source)",
            f"{specs['retained_block_count']:,} / {specs['source_block_count']:,}",
        )
        tbl.add_row("Synthon Libraries", f"{specs['synthon_library_count']:,}")
        tbl.add_row("Total Oriented Synthons", f"{specs['total_oriented_synthons']:,}")
        tbl.add_row(
            "Max Reaction Steps / Synthons",
            f"{specs['max_reaction_steps']} / {specs['max_synthons']}",
        )
        tbl.add_row(
            "Environment Signature (SHA-256)", specs["content_sha256"][:16] + "..."
        )
        console.print(tbl)

        artifacts = {
            "env_dir": str(env_dir.resolve()),
            "chemical_space_specs_json": str(specs_path),
            "specs": specs,
        }
        summary_dict = {
            "Template": s2.template_set,
            "Blocks": f"{specs['retained_block_count']:,}",
            "Synthons": f"{specs['total_oriented_synthons']:,}",
            "MaxSteps": str(s2.max_reactions),
        }
        state.mark_completed(2, artifacts=artifacts, summary=summary_dict)
        return artifacts

    except KeyboardInterrupt:
        state.mark_failed(2, "Interrupted by user", interrupted=True)
        raise
    except Exception as exc:
        logger.exception("Stage 2 failed")
        state.mark_failed(2, str(exc))
        error_panel(
            "Stage 2 Failed",
            str(exc),
            tips=[
                "Verify building-block .smi has headerless 'SMILES<TAB>ID' lines.",
                "If using a small custom catalog (<500 blocks), set min_library_size=1.",
                f"Check full logs in {Path(config.project_dir) / 'pipeline.log'}.",
            ],
        )
        raise
