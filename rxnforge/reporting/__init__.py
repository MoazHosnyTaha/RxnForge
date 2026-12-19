"""Publication reporting, verified citations, 2D interaction engine & figure suite."""

from __future__ import annotations

from rxnforge.reporting.citations import CITATIONS, CitationManager
from rxnforge.reporting.docx_report import generate_docx_report
from rxnforge.reporting.figures import (
    export_figures_zip,
    generate_publication_figures,
    render_pymol_3d_snapshots,
)
from rxnforge.reporting.interaction_2d import (
    render_2d_interaction_diagram,
    render_2d_interactions_plate,
)

__all__ = [
    "CITATIONS",
    "CitationManager",
    "export_figures_zip",
    "generate_docx_report",
    "generate_publication_figures",
    "render_2d_interaction_diagram",
    "render_2d_interactions_plate",
    "render_pymol_3d_snapshots",
]
