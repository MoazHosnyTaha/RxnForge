"""Pluggable multi-engine docking registry for RxnForge."""

from __future__ import annotations

from typing import Any

from rxnforge.docking.base import (
    ENGINE_ORDER,
    LEGACY_ENGINE_ALIASES,
    LEGACY_SHORT_KEY,
    DockingEngineAdapter,
    DockingEngineRegistry,
    DockingResult,
    EngineAvailability,
    LigandInput,
    PoseMode,
    normalize_engine_id,
    restore_bond_orders_safe,
    write_canonical_modes_sdf,
)
from rxnforge.docking.openeye_adapter import OpenEyeFredAdapter
from rxnforge.docking.plants_adapter import PlantsAdapter
from rxnforge.docking.unidock_adapter import (
    AD4_STOCK_LIGAND_TYPES,
    UniDockAD4Adapter,
    UniDockVinaAdapter,
    UniDockVinardoAdapter,
)

REGISTRY = DockingEngineRegistry()
REGISTRY.register(UniDockVinaAdapter())
REGISTRY.register(UniDockVinardoAdapter())
REGISTRY.register(UniDockAD4Adapter())
REGISTRY.register(PlantsAdapter())
REGISTRY.register(OpenEyeFredAdapter())


def get_docking_engine(engine_id: str | None) -> DockingEngineAdapter:
    """Look up a docking adapter by canonical ID or legacy short alias."""
    return REGISTRY.get(engine_id)


def list_docking_engines(cfg: Any | None = None) -> list[EngineAvailability]:
    """Return live availability records for all 5 supported docking engines."""
    return REGISTRY.list_availabilities(cfg)


__all__ = [
    "AD4_STOCK_LIGAND_TYPES",
    "ENGINE_ORDER",
    "LEGACY_ENGINE_ALIASES",
    "LEGACY_SHORT_KEY",
    "REGISTRY",
    "DockingEngineAdapter",
    "DockingEngineRegistry",
    "DockingResult",
    "EngineAvailability",
    "LigandInput",
    "OpenEyeFredAdapter",
    "PlantsAdapter",
    "PoseMode",
    "UniDockAD4Adapter",
    "UniDockVinaAdapter",
    "UniDockVinardoAdapter",
    "get_docking_engine",
    "list_docking_engines",
    "normalize_engine_id",
    "restore_bond_orders_safe",
    "write_canonical_modes_sdf",
]
