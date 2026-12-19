"""Shared pytest fixtures for rxnforge test isolation."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_recent_projects_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ensure pytest runs never touch the user's real recent_projects.json."""
    monkeypatch.setenv(
        "RXNFORGE_RECENT_FILE",
        str(tmp_path / "_pytest_recent_projects.json"),
    )
