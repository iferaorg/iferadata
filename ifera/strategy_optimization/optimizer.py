"""Optimize and report one CSV options strategy using evolutionary DNFs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
import sys
from typing import Any, Protocol

import matplotlib.pyplot as plt
import polars as pl
import torch
from matplotlib.figure import Figure
from torch import Tensor
from tqdm.auto import tqdm

from ifera.algorithms.evolutionary_dnf import (
    DNFOptimizationResult,
    EvolutionaryDNFOptimizer,
    _Population,
)
from ifera.allocation._portfolio_returns import validate_fees_per_leg
from ifera.allocation.portfolio_allocation import PortfolioStatistics

from ._conditions import SavedConditions, save_conditions
from ._data import (
    MarketData,
    OracleMarketDataSource,
    StrategyData,
    load_strategy,
    validate_lookback_days,
)
from ._date_window import select_strategy_dates
from ._evaluation import OptimizationMode, StrategyEvaluator
from ._features import FeatureSpec, load_features
from ._output import (
    format_conditions,
    save_strategy,
    strategy_output_path,
    winning_trades,
)
from ._preparation import PreparedStrategy, prepare_strategy, validate_slippage
from ._reporting import (
    allocated_strategy_statistics,
    plot_objective_history,
    print_strategy_statistics,
)
from ._thresholds import ThresholdRounder
from .metrics import annualized_return

StrategyMetric = Callable[[Tensor], Tensor]


class _StrategyDNFOptimizer(EvolutionaryDNFOptimizer):
    """Initialize exit predicates and score effective rounded rules."""

    def __init__(
        self,
        features: tuple[FeatureSpec, ...],
        *,
        mode: OptimizationMode | str = OptimizationMode.ENTRY_FILTER,
        missing_exit_only_penalty: float = 1.0,
        initial_dnf: DNFOptimizationResult | None = None,
        **parameters: Any,
    ) -> None:
        if (
            isinstance(missing_exit_only_penalty, bool)
            or not isinstance(missing_exit_only_penalty, (int, float))
            or not 1 <= missing_exit_only_penalty <= sys.float_info.max
        ):
            raise ValueError("missing_exit_only_penalty must be finite and at least 1")
        if "initial_required_features" in parameters:
            raise ValueError(
                "Initial feature requirements are determined by strategy mode"
            )
        boolean_count = sum(feature.kind == "bool" for feature in features)
        super().__init__(
            num_boolean_features=boolean_count,
            num_continuous_features=len(features) - boolean_count,
            **parameters,
        )
        self._initial_dnf = initial_dnf
        self._round_bounds = ThresholdRounder(features, self.device)
        selected_mode = OptimizationMode(mode)
        if selected_mode == OptimizationMode.ENTRY_FILTER:
            self._exit_start = self.max_conjunctions
        elif selected_mode == OptimizationMode.COMBINED:
            self._exit_start = (self.max_conjunctions + 1) // 2
        else:
            self._exit_start = 0
        self._missing_exit_only_penalty = float(missing_exit_only_penalty)
        exit_only = [feature.category == "exit" for feature in features]
        self._exit_only = torch.tensor(exit_only, dtype=torch.bool, device=self.device)
        self._exit_applicable = torch.tensor(
            [feature.category in ("any", "exit") for feature in features],
            dtype=torch.bool,
            device=self.device,
        )
        if self._exit_start < self.max_conjunctions and any(exit_only):
            slots = torch.arange(self.max_conjunctions, device=self.device)
            self._set_initial_required_features(
                (slots >= self._exit_start)[:, None] & self._exit_only
            )

    def _initial_population(self, size: int, generator: torch.Generator) -> _Population:
        """Seed the previous winner for evaluation with the current trades."""
        population = super()._initial_population(size, generator)
        if self._initial_dnf is not None:
            population.bounds[-1].copy_(self._initial_dnf.bounds)
            population.active[-1].copy_(self._initial_dnf.active_conjunctions)
        return population

    def _initial_restrictions(self, bounds: Tensor) -> Tensor:
        """Require an exit atom that remains restricted after rounding."""
        return super()._initial_restrictions(self._round_bounds(bounds))

    def complexity(
        self, bounds: Tensor, active_conjunctions: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Count restrictions after rounding, including newly unrestricted tails."""
        return super().complexity(self._round_bounds(bounds), active_conjunctions)

    def fitness(
        self, objective_values: Tensor, bounds: Tensor, active_conjunctions: Tensor
    ) -> Tensor:
        """Divide fitness once when an active exit clause lacks an exit-only atom."""
        if (
            self._missing_exit_only_penalty == 1.0
            or self._exit_start == bounds.shape[1]
        ):
            return super().fitness(objective_values, bounds, active_conjunctions)
        rounded = self._round_bounds(bounds)
        boolean, continuous = super().complexity(rounded, active_conjunctions)
        scores = self._complexity_adjusted_fitness(
            objective_values, boolean, continuous
        )
        return self._apply_missing_exit_only_penalty(
            scores, rounded, active_conjunctions
        )

    def _fitness_without_complexity(
        self, objective_values: Tensor, bounds: Tensor, active_conjunctions: Tensor
    ) -> Tensor:
        """Keep the exit rule penalty when complexity penalties are suspended."""
        scores = super()._fitness_without_complexity(
            objective_values, bounds, active_conjunctions
        )
        if (
            self._missing_exit_only_penalty == 1.0
            or self._exit_start == bounds.shape[1]
        ):
            return scores
        return self._apply_missing_exit_only_penalty(
            scores, self._round_bounds(bounds), active_conjunctions
        )

    def _apply_missing_exit_only_penalty(
        self, scores: Tensor, rounded: Tensor, active_conjunctions: Tensor
    ) -> Tensor:
        """Divide scores for effective exit clauses that lack an exit-only atom."""
        exit_bounds = rounded[:, self._exit_start :]
        restricted = (exit_bounds[..., 0] > 0) | (exit_bounds[..., 1] < 1)
        deficient = (
            active_conjunctions[:, self._exit_start :]
            & (restricted & self._exit_applicable).any(dim=-1)
            & ~(restricted & self._exit_only).any(dim=-1)
        ).any(dim=-1)
        return torch.where(deficient, scores / self._missing_exit_only_penalty, scores)

    def _simplification_bounds(self, bounds: Tensor) -> Tensor:
        """Simplify only restrictions that remain after threshold rounding."""
        return self._round_bounds(bounds)


class MarketDataSource(Protocol):
    """Allow offline data or a caller-owned SQLAlchemy source to be supplied."""

    def load(self, data: StrategyData, lookback_days: int = 400) -> MarketData:
        """Return underlying history and minute option quotes for these trades."""
        ...


@dataclass(frozen=True)
class StrategyOptimizationResult:
    """Winning trades, allocated daily performance, capital fraction, and progress."""

    mode: OptimizationMode
    optimization: DNFOptimizationResult
    features: tuple[FeatureSpec, ...]
    conditions: str
    trades: pl.DataFrame
    daily_results: pl.DataFrame
    statistics: PortfolioStatistics
    objective_history: tuple[float, ...]
    fitness_history: tuple[float, ...]
    output_csv: Path
    figure: Figure | None
    allocation: float = 1.0

    @property
    def conditions_yaml(self) -> Path:
        """Return the sidecar containing reproducible entry/exit predicates."""
        return self.output_csv.with_suffix(".conditions.yaml")


def _load_market(
    data: StrategyData,
    source: MarketDataSource | None,
    lookback_days: int,
    fill_daily_history: bool,
    features: tuple[FeatureSpec, ...] = (),
    mode: OptimizationMode | None = None,
) -> MarketData:
    """Dispose only connections owned by this facade, including on failure."""
    if source is not None:
        return source.load(data, lookback_days=lookback_days)
    gex_options: dict[str, Any] = {}
    if any(feature.needs_gex for feature in features):
        gex_options = {
            "load_gex": True,
            "gex_strikes": max(
                value
                for feature in features
                if feature.needs_gex
                for name, value in feature.parameters.items()
                if name.startswith("strikes")
            ),
        }
        if mode == OptimizationMode.ENTRY_FILTER:
            gex_options["gex_entry_only"] = True
    with OracleMarketDataSource(
        fill_daily_history=fill_daily_history, **gex_options
    ) as oracle:
        return oracle.load(data, lookback_days=lookback_days)


def _evolve(
    prepared: PreparedStrategy,
    mode: OptimizationMode,
    metric: StrategyMetric,
    parameters: Mapping[str, Any] | None,
    observation_batch_size: int | None,
    show_progress: bool,
    *,
    initial_dnf: DNFOptimizationResult | None = None,
) -> tuple[
    DNFOptimizationResult, StrategyEvaluator, tuple[float, ...], tuple[float, ...]
]:
    """Collect generation statistics without retaining population storage."""
    options = dict(parameters or {})
    if {"num_boolean_features", "num_continuous_features"} & options.keys():
        raise ValueError("Feature counts are determined by the selected feature file")
    max_population = options.pop("max_population", 1024)
    generations = options.pop("generations", 100)
    options.setdefault("objective_batch_size", 32)
    options["simplify"] = True
    optimizer = _StrategyDNFOptimizer(
        prepared.features, mode=mode, initial_dnf=initial_dnf, **options
    )
    evaluator = StrategyEvaluator(
        prepared.tensors.to(optimizer.device),
        prepared.features,
        mode,
        observation_batch_size,
    )
    objective_history: list[float] = []
    fitness_history: list[float] = []

    def objective(bounds: Tensor, active: Tensor) -> Tensor:
        values = metric(evaluator.evaluate(bounds, active).daily_ror)
        if (
            not isinstance(values, Tensor)
            or values.shape != (bounds.shape[0],)
            or not values.is_floating_point()
            or values.device != bounds.device
        ):
            raise ValueError(
                "metric must return a floating (batch,) tensor on the input device"
            )
        if not torch.isfinite(values).all():
            raise ValueError("metric must return finite values")
        return values.clamp_min(1e-6)

    with tqdm(
        total=generations, desc="Strategy optimization", disable=not show_progress
    ) as progress:

        def observe(
            generation: int,
            _bounds: Tensor,
            _active: Tensor,
            objectives: Tensor,
            fitness: Tensor,
        ) -> None:
            objective_history.append(float(objectives.max().item()))
            fitness_history.append(float(fitness.max().item()))
            if generation:
                progress.update(1)
            progress.set_postfix(
                objective=objective_history[-1], fitness=fitness_history[-1]
            )

        optimizer.set_evaluation_callback(observe)
        result = optimizer.optimize(
            objective, max_population=max_population, generations=generations
        )
        objective_history[-1] = result.objective_value
        fitness_history[-1] = result.fitness
        progress.set_postfix(objective=result.objective_value, fitness=result.fitness)
    result = replace(result, bounds=evaluator.round_bounds(result.bounds))
    return result, evaluator, tuple(objective_history), tuple(fitness_history)


def optimize_strategy_from_csv(
    portfolio_name: str,
    strategy_name: str,
    mode: OptimizationMode | str = OptimizationMode.ENTRY_FILTER,
    *,
    optimizer_parameters: Mapping[str, Any] | None = None,
    features_file: Path | str | None = None,
    metric: StrategyMetric = annualized_return,
    exit_slippage: float = 0.0,
    fees_per_leg: float = 0.0,
    output_csv: Path | str | None = None,
    market_data_source: MarketDataSource | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    lookback_days: int = 400,
    observation_batch_size: int | None = None,
    show_progress: bool = True,
    show_plot: bool = True,
    print_report: bool = True,
) -> StrategyOptimizationResult:
    """Evolve an entry filter, early exit rule, or both for one 0DTE strategy.

    Reads ``DATA_FOLDER/results/portfolios/{portfolio_name}/{strategy_name}.csv``.
    ``optimizer_parameters`` accepts EvolutionaryDNFOptimizer constructor options
    except feature counts and initial feature requirements, plus ``generations``,
    ``max_population``, and ``missing_exit_only_penalty``. Its device
    defaults to CUDA when available. Final greedy simplification is always
    enabled, including when options request ``simplify=False``. Combined mode
    assigns the first ceil(C/2)
    conjunction slots to entry and the remainder to exits; irrelevant categories
    are ignored within each phase. Empty/inactive DNFs evaluate false.

    Exit clauses start with an effective exit-only restriction when such a
    feature is configured. The optional ``missing_exit_only_penalty`` is a finite
    divisor of at least 1. It divides fitness once if any active exit clause
    has an effective restriction but none on an exit-only feature. The default
    1.0 leaves fitness unaffected.

    ``metric`` receives percentage RoR shaped (candidates, all market days), with
    zero for no-trade days. Slippage is an adverse number of option price points
    applied once to the complete combination, independent of its number of legs.
    Earlier exits are evaluated strictly after entry and before the original
    close. Original closes preserve their recorded prices and status.
    ``fees_per_leg`` is a nonnegative dollar fee per leg, contract, and side.
    Expired trades incur entry fees only. Fees reduce P/L before calculating
    return features, objective values and exported returns on the original risk.
    Optional inclusive ``start_date``/``end_date`` restrict the input calendar
    explicitly, for example when Oracle covers only part of the backtest.

    The final report allocates capital to the winner using alpha=0, a 0.001 grid
    increment, historical ADD_limit=-0.1, no bootstrap, and no refinement. The
    returned daily results/statistics use this allocation; ``allocation`` stores
    the chosen fraction. Metric inputs and exported trades retain trade-level RoR.

    The CSV lists the latest openings first and writes floats to two decimal places.
    The default export is outside the source portfolio, under
    ``DATA_FOLDER/results/strategy_optimization/{portfolio_name}``. Callers may
    supply a data source for reproducible offline evaluation. The returned graph
    is available when ``show_plot=True``; histories are always retained. Their
    final entries describe the simplified winner, with ``generations + 1`` values.
    """
    return _optimize_strategy_data(
        lambda: load_strategy(portfolio_name, strategy_name),
        portfolio_name,
        mode,
        optimizer_parameters=optimizer_parameters,
        features_file=features_file,
        metric=metric,
        exit_slippage=exit_slippage,
        fees_per_leg=fees_per_leg,
        output_csv=output_csv,
        market_data_source=market_data_source,
        start_date=start_date,
        end_date=end_date,
        lookback_days=lookback_days,
        observation_batch_size=observation_batch_size,
        show_progress=show_progress,
        show_plot=show_plot,
        print_report=print_report,
    )


def _optimize_strategy_data(
    data: StrategyData | Callable[[], StrategyData],
    portfolio_name: str,
    mode: OptimizationMode | str = OptimizationMode.ENTRY_FILTER,
    *,
    optimizer_parameters: Mapping[str, Any] | None = None,
    features_file: Path | str | None = None,
    metric: StrategyMetric = annualized_return,
    exit_slippage: float = 0.0,
    fees_per_leg: float = 0.0,
    output_csv: Path | str | None = None,
    market_data_source: MarketDataSource | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    lookback_days: int = 400,
    observation_batch_size: int | None = None,
    show_progress: bool = True,
    show_plot: bool = True,
    print_report: bool = True,
    save_output: bool = True,
    initial_dnf: DNFOptimizationResult | None = None,
) -> StrategyOptimizationResult:
    """Evolve rules against a supplied strategy ledger and calendar."""
    selected_mode = OptimizationMode(mode)
    validate_slippage(exit_slippage)
    fee = validate_fees_per_leg(fees_per_leg)
    if not callable(metric):
        raise TypeError("metric must be callable")
    validate_lookback_days(lookback_days)
    features = tuple(
        feature
        for feature in load_features(features_file)
        if selected_mode == OptimizationMode.COMBINED
        or feature.category
        in (
            "any",
            "entry" if selected_mode == OptimizationMode.ENTRY_FILTER else "exit",
        )
    )
    data = select_strategy_dates(
        data() if callable(data) else data, start_date, end_date
    )
    destination = strategy_output_path(
        output_csv, portfolio_name, f"{data.path.stem}_{selected_mode.value}.csv"
    )
    if destination.resolve() == data.path.resolve():
        raise ValueError("output_csv must differ from the source backtest CSV")
    if (
        features_file is not None
        and destination.resolve() == Path(features_file).resolve()
    ):
        raise ValueError("output_csv must differ from the input feature YAML")
    conditions_path = destination.with_suffix(".conditions.yaml")
    protected = (Path(features_file),) if features_file is not None else ()
    if conditions_path.resolve() in {
        path.resolve() for path in (data.path, destination, *protected)
    }:
        raise ValueError("condition YAML must differ from source and output files")
    market = _load_market(
        data,
        market_data_source,
        lookback_days,
        any(feature.needs_daily_history for feature in features),
        features,
        selected_mode,
    )
    prepared = prepare_strategy(
        data,
        market,
        features,
        selected_mode,
        exit_slippage,
        feature_device=(optimizer_parameters or {}).get("device"),
        fees_per_leg=fee,
    )
    best, evaluator, objectives, fitness = _evolve(
        prepared,
        selected_mode,
        metric,
        optimizer_parameters,
        observation_batch_size,
        show_progress,
        initial_dnf=initial_dnf,
    )
    evaluation = evaluator.evaluate(best.bounds[None], best.active_conjunctions[None])
    entered = evaluation.entered[0]
    active = torch.zeros(len(data.dates), dtype=torch.bool, device=entered.device)
    active.scatter_(0, evaluator.tensors.trade_days, entered)
    daily, statistics, allocation = allocated_strategy_statistics(
        data.dates, evaluation.daily_ror[0], active
    )
    trades = winning_trades(prepared, evaluation)
    conditions = format_conditions(
        best.bounds, best.active_conjunctions, features, selected_mode
    )
    result = StrategyOptimizationResult(
        selected_mode,
        best,
        features,
        conditions,
        trades,
        daily,
        statistics,
        objectives,
        fitness,
        destination,
        None,
        allocation,
    )
    if save_output:
        _save_strategy_conditions(
            result,
            data,
            exit_slippage=exit_slippage,
            lookback_days=lookback_days,
            fees_per_leg=fee,
            protected_paths=protected,
        )
        save_strategy(result.trades, destination, data.path, format_csv=True)
    if show_plot:
        result = replace(result, figure=plot_objective_history(objectives))
    if print_report:
        _print_strategy_report(
            portfolio_name, data.path.stem, destination, statistics, allocation, result
        )
    if show_plot:
        plt.show()
    return result


def _save_strategy_conditions(
    result: StrategyOptimizationResult,
    data: StrategyData,
    *,
    exit_slippage: float = 0.0,
    lookback_days: int = 400,
    fees_per_leg: float = 0.0,
    protected_paths: tuple[Path, ...] = (),
) -> None:
    """Save the winning conditions against the calendar used for evolution."""
    protected = (data.path, *protected_paths)
    if result.output_csv.resolve() in {path.resolve() for path in protected}:
        raise ValueError("output_csv must differ from protected input files")
    save_conditions(
        SavedConditions(
            mode=result.mode,
            features=result.features,
            bounds=result.optimization.bounds,
            active=result.optimization.active_conjunctions,
            exit_slippage=float(exit_slippage),
            lookback_days=lookback_days,
            start_date=data.dates[0],
            end_date=data.dates[-1],
            fees_per_leg=fees_per_leg,
            format_csv=True,
        ),
        result.conditions_yaml,
        protected_paths=(result.output_csv, *protected),
    )


def _print_strategy_report(
    portfolio_name: str,
    strategy_stem: str,
    output_csv: Path,
    statistics: PortfolioStatistics,
    allocation: float,
    rules: StrategyOptimizationResult | None,
) -> None:
    """Print the final ledger's statistics and any rules used to select its trades."""
    print(f"Strategy: {portfolio_name}/{strategy_stem}")
    if rules is not None:
        print(rules.conditions)
    print(f"Capital allocation: {allocation:.2%}")
    print_strategy_statistics(statistics)
    print(f"Optimized trades saved to: {output_csv}")
    if rules is not None:
        print(f"Winning conditions saved to: {rules.conditions_yaml}")
