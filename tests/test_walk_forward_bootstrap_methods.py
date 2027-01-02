"""Check block resampling across walk-forward training and support replay."""

from datetime import date

import polars as pl
import pytest
import torch

from ifera.allocation import (
    capital_allocation,
    walk_forward_capital_allocation_from_csv,
)
from ifera.settings import settings


@pytest.mark.parametrize(
    "method,block_size,selection",
    [
        ("calendar_week", 2, False),
        ("calendar_week", None, True),
        ("stationary", 3, True),
    ],
)
def test_walk_forward_samples_training_sessions_and_replays_fold_draws(
    tmp_path, monkeypatch, method, block_size, selection
):
    """Two overlapping training windows have different holidays and winning supports."""
    monkeypatch.setattr(settings, "DATA_FOLDER", str(tmp_path))
    directory = tmp_path / "results" / "portfolios" / "weekly"
    directory.mkdir(parents=True)
    dates = ["2025-01-06", "2025-01-13", "2025-01-21", "2025-01-27", "2025-02-07"]
    for name, profits in (("alpha", [8, 1, 1, 2, 1]), ("beta", [1, 1, 8, 1, 2])):
        pl.DataFrame(
            {"Opened": [f"{day} 10:00:00" for day in dates], "ROR": profits}
        ).write_csv(directory / f"{name}.csv")

    calls = []
    optimize = capital_allocation.find_optimal_capital_allocation
    score = capital_allocation._allocation_scores

    def record_optimizer(returns, **kwargs):
        assert kwargs["bootstrap_method"] == method
        if block_size is not None:
            assert kwargs["bootstrap_block_size"] == block_size
        calls.append((kwargs, []))
        return optimize(returns, **kwargs)

    def record_score(*args, **kwargs):
        calls[-1][1].append(kwargs["bootstrap_indices"].clone())
        return score(*args, **kwargs)

    monkeypatch.setattr(
        capital_allocation, "find_optimal_capital_allocation", record_optimizer
    )
    monkeypatch.setattr(capital_allocation, "_allocation_scores", record_score)
    result = walk_forward_capital_allocation_from_csv(
        "weekly",
        alpha=0.1,
        grid_increment=1.0,
        training_weeks=2,
        embargo_weeks=1,
        simulation_weeks=1,
        device="cpu",
        bootstrap_on=True,
        bootstrap_runs=8,
        bootstrap_length=17,
        bootstrap_method=method,
        bootstrap_block_size=block_size,
        max_strategies=1 if selection else None,
        allocation_alpha=0.5,
        show_plot=False,
    )

    assert len(result.folds) == 2
    assert result.statistics.bootstrap_average_drawdown is None
    assert len(calls) == (4 if selection else 2)
    # January 9 and 20 were exchange holidays. Idle sessions still belong to the sample.
    training_days = (
        (6, 7, 8, 10, 13, 14, 15, 16, 17),
        (13, 14, 15, 16, 17, 21, 22, 23, 24),
    )
    for i, (options, batches) in enumerate(calls):
        if method == "calendar_week":
            assert list(options["bootstrap_dates"]) == [
                date(2025, 1, day) for day in training_days[i % 2]
            ]
        assert batches and batches[0].shape == (8, 17)
        assert all(torch.equal(indices, calls[i % 2][1][0]) for indices in batches)
    if selection:
        seeds = [options["bootstrap_seed"] for options, _ in calls]
        assert None not in seeds and seeds[0] != seeds[1]
        assert seeds[2:] == seeds[:2]
