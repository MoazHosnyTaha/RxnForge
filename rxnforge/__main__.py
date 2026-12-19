"""Module entry point for ``python -m rxnforge``."""

from __future__ import annotations

import sys

from rxnforge.cli import main

if __name__ == "__main__":
    sys.exit(main())
