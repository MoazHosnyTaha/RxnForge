"""Safe spawn-based multiprocessing utilities compatible with PyTorch CUDA."""

from __future__ import annotations

import logging
import multiprocessing
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")
R = TypeVar("R")


def _worker_init() -> None:
    """Silence verbose C++ logs from RDKit and Open Babel inside spawned workers."""
    try:
        from rdkit import RDLogger

        RDLogger.DisableLog("rdApp.*")
    except Exception:
        pass
    try:
        from openbabel import openbabel as ob

        ob.obErrorLog.SetOutputLevel(0)
    except Exception:
        pass


def parallel_map(
    fn: Callable[[T], R],
    items: Iterable[T],
    num_workers: int = 4,
    *,
    progress_callback: Callable[[int, int], None] | None = None,
) -> list[R]:
    """Execute ``fn`` over ``items`` using ``spawn`` (CUDA-safe), preserving order.

    Falls back to sequential execution when ``num_workers <= 1`` or ``len(items) <= 2``.
    Handles ``KeyboardInterrupt`` cleanly without leaving orphaned worker processes.
    """
    item_list = list(items)
    total = len(item_list)
    if total == 0:
        return []

    if num_workers <= 1 or total <= 2:
        _worker_init()
        results: list[R] = []
        for idx, item in enumerate(item_list, start=1):
            results.append(fn(item))
            if progress_callback is not None:
                progress_callback(idx, total)
        return results

    workers = min(num_workers, total)
    # Explicitly use 'spawn' (never 'fork') to prevent CUDA/OpenMP deadlocks.
    mp_ctx = multiprocessing.get_context("spawn")
    ordered_results: list[R | None] = [None] * total

    executor = ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp_ctx,
        initializer=_worker_init,
    )
    try:
        future_to_idx = {
            executor.submit(fn, item): idx for idx, item in enumerate(item_list)
        }
        completed = 0
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            ordered_results[idx] = future.result()
            completed += 1
            if progress_callback is not None:
                progress_callback(completed, total)
    except KeyboardInterrupt:
        logger.warning("KeyboardInterrupt received; shutting down worker pool cleanly.")
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    except Exception:
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)

    return ordered_results  # type: ignore[return-value]
