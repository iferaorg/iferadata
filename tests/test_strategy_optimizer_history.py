"""Exercise history cleanup and full-precision result snapshots."""

from datetime import date
from pathlib import Path

import polars as pl
import pytest
import torch

from ifera.algorithms.evolutionary_dnf import DNFOptimizationResult
from ifera.strategy_optimization._evaluation import OptimizationMode
from ifera.strategy_optimization._optimizer_history import (
    prepare_optimizer_history,
    save_optimizer_history,
)
from ifera.strategy_optimization._reporting import strategy_statistics
from ifera.strategy_optimization._strike_config import StrikeMethod
from ifera.strategy_optimization._strike_selection import StrikeStrategyType
from ifera.strategy_optimization.optimizer import StrategyOptimizationResult
from ifera.strategy_optimization.strike_optimizer import StrikeOptimizationResult


def test_prepare_optimizer_history_clears_only_previous_history(tmp_path: Path):
    output = tmp_path / "run" / "winner.csv"
    history = prepare_optimizer_history(output)
    assert history == output.parent / "_optimizer_history"
    old = history / "iteration_001"
    old.mkdir()
    (old / "strike.csv").write_text("previous run", encoding="utf-8")
    output.write_text("previous winner", encoding="utf-8")

    assert prepare_optimizer_history(output) == history
    assert list(history.iterdir()) == []
    assert output.read_text(encoding="utf-8") == "previous winner"


@pytest.mark.parametrize("kind", ["file", "symlink"])
def test_prepare_optimizer_history_requires_a_regular_directory(
    tmp_path: Path, kind: str
):
    history = tmp_path / "_optimizer_history"
    outside = tmp_path / "outside"
    outside.mkdir()
    preserved = outside / "keep.csv"
    preserved.write_text("keep", encoding="utf-8")
    if kind == "file":
        history.write_text("keep history file", encoding="utf-8")
    else:
        history.symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="regular directory"):
        prepare_optimizer_history(tmp_path / "winner.csv")

    assert history.exists()
    assert preserved.read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize("linked_input", [False, True])
def test_prepare_optimizer_history_preserves_protected_files(
    tmp_path: Path, linked_input: bool
):
    output = tmp_path / "winner.csv"
    history = prepare_optimizer_history(output)
    original = history / "original.csv"
    original.write_text("keep", encoding="utf-8")
    protected = original
    if linked_input:
        protected = tmp_path / "alias.csv"
        protected.symlink_to(original)

    with pytest.raises(ValueError, match="protected"):
        prepare_optimizer_history(output, protected_paths=(protected,))

    assert original.read_text(encoding="utf-8") == "keep"


def test_save_optimizer_history_preserves_full_result_objects(tmp_path: Path):
    trade_day = date(2024, 1, 8)
    trades = pl.DataFrame({"ROR": [12.34567]})
    daily, statistics = strategy_statistics(
        (trade_day,), torch.tensor([12.34567]), torch.tensor([True])
    )
    strike = StrikeOptimizationResult(
        strategy_type=StrikeStrategyType.LONG_CALL,
        first_leg=StrikeMethod("delta", 0.5),
        second_leg=None,
        stop_loss=None,
        profit_target=50.0,
        objective_value=2.0,
        trades=trades,
        daily_results=daily,
        valid_strike_selections=1,
        evaluated=1,
        output_csv=tmp_path / "strike.csv",
    )
    entry_filter = StrategyOptimizationResult(
        mode=OptimizationMode.ENTRY_FILTER,
        optimization=DNFOptimizationResult(
            bounds=torch.tensor([[[0.0, 1.0]]]),
            active_conjunctions=torch.tensor([True]),
            objective_value=2.0,
            fitness=2.0,
            boolean_conditions=0,
            continuous_conditions=0,
            population_size=2,
            generations=0,
            evaluations=2,
        ),
        features=(),
        conditions="Entry filter: TRUE",
        trades=trades,
        daily_results=daily,
        statistics=statistics,
        objective_history=(2.0,),
        fitness_history=(2.0,),
        output_csv=tmp_path / "entry_filter.csv",
        figure=None,
    )

    save_optimizer_history(tmp_path, strike, entry_filter)

    snapshot = tmp_path / "results.pt"
    assert list(tmp_path.iterdir()) == [snapshot]
    saved_strike, saved_filter = torch.load(snapshot, weights_only=False)
    assert isinstance(saved_strike, StrikeOptimizationResult)
    assert saved_strike.output_csv == strike.output_csv
    assert saved_strike.trades.equals(trades)
    assert isinstance(saved_filter, StrategyOptimizationResult)
    assert saved_filter.output_csv == entry_filter.output_csv
    assert saved_filter.daily_results.equals(daily)
    torch.testing.assert_close(
        saved_filter.optimization.bounds, entry_filter.optimization.bounds
    )
