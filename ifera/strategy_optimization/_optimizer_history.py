"""Manage the dedicated history directory for iterative optimization."""

from __future__ import annotations

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .optimizer import StrategyOptimizationResult
    from .strike_optimizer import StrikeOptimizationResult


def prepare_optimizer_history(
    output_csv: Path, *, protected_paths: tuple[Path, ...] = ()
) -> Path:
    """Create an empty history directory beside the final CSV."""
    history = output_csv.parent / "_optimizer_history"
    if history.is_symlink() or (history.exists() and not history.is_dir()):
        raise ValueError(f"Optimizer history must be a regular directory: {history}")
    resolved_history = history.resolve()
    if any(
        path.resolve().is_relative_to(resolved_history)
        or path.absolute().is_relative_to(history.absolute())
        for path in (output_csv, *protected_paths)
    ):
        raise ValueError(
            "Optimizer history must not contain protected inputs or outputs"
        )
    if history.exists():
        shutil.rmtree(history)
    history.mkdir(parents=True)
    return history


def save_optimizer_history(
    iteration_folder: Path,
    strike: StrikeOptimizationResult,
    entry_filter: StrategyOptimizationResult | None,
) -> None:
    """Save a full-precision iteration, with no entry result for the baseline."""
    destination = iteration_folder / "results.pt"
    with TemporaryDirectory(dir=iteration_folder) as staging_folder:
        staged = Path(staging_folder) / destination.name
        torch.save((strike, entry_filter), staged)
        staged.replace(destination)
