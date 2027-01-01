"""Alternate strike selection and entry filtering on one trade calendar."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch
from tqdm.auto import tqdm

from ._data import StrategyData, load_strategy_frame
from ._evaluation import OptimizationMode
from ._optimizer_history import prepare_optimizer_history, save_optimizer_history
from ._output import save_strategy, strategy_output_path
from ._reporting import allocated_strategy_statistics, plot_objective_history
from ._strike_config import ExitThreshold, StrikeMethod
from ._strike_data import StrikeMarketDataSource
from ._strike_selection import (
    StrikeLedger,
    load_strike_ledger,
    select_strike_ledger_trades,
)
from .metrics import annualized_return
from .optimizer import (
    MarketDataSource,
    StrategyMetric,
    StrategyOptimizationResult,
    _optimize_strategy_data,
    _print_strategy_report,
    _save_strategy_conditions,
)
from .strike_optimizer import (
    StrikeGridConfiguration,
    StrikeOptimizationResult,
    _optimize_strike_ledger,
    _recalculate_strike_trades,
    _save_strike_result,
)


def _format_exit(threshold: ExitThreshold) -> str:
    """Keep the basis visible when reporting a named exit."""
    if threshold is None:
        return "off"
    if isinstance(threshold, StrikeMethod):
        value = str(threshold.value).removesuffix(".0")
        return f"{threshold.method}({value}%)"
    return str(threshold).removesuffix(".0") + "%"


def _format_strike_selection(
    configuration: StrikeGridConfiguration | StrikeOptimizationResult,
    *,
    compact: bool = False,
) -> str:
    """Describe the selected legs and the exit thresholds in percentage points."""
    legs = [
        (leg.method, str(leg.value).removesuffix(".0"))
        for leg in (configuration.first_leg, configuration.second_leg)
        if leg is not None
    ]
    stop = _format_exit(configuration.stop_loss)
    target = _format_exit(configuration.profit_target)
    if compact:
        methods = "/".join(f"{name}({value})" for name, value in legs)
        return f"{methods} SL={stop} PT={target}"
    methods = ", ".join(
        f"leg {index} {name}={value}" for index, (name, value) in enumerate(legs, 1)
    )
    return f"{methods}, stop loss={stop}, profit target={target}"


def _update_iteration_progress(
    progress: tqdm,
    iteration: int,
    best: float | None,
    *,
    stage: str,
    strike: str | None = None,
    entry: float | None = None,
) -> None:
    """Show the best completed strike objective separately from the entry score."""
    description = f"Iteration {iteration}: {stage}"
    if best is not None:
        description += f" (best={best:.6g})"
    progress.set_description_str(description, refresh=False)
    postfix = {}
    if strike is not None:
        postfix["strike"] = strike
    if entry is not None:
        postfix["entry"] = f"{entry:.6g}"
    progress.set_postfix(postfix)


def _shared_optimizer_parameters(
    optimizer_parameters: Mapping[str, Any] | None,
    device: torch.device | str | None,
    memory_fraction: float | None,
) -> dict[str, Any]:
    """Resolve the device and memory fraction once for both optimizers."""
    parameters = dict(optimizer_parameters or {})
    parameter_device = parameters.get("device")
    if (
        device is not None
        and parameter_device is not None
        and torch.device(device) != torch.device(parameter_device)
    ):
        raise ValueError("device must match optimizer_parameters['device']")
    parameters["device"] = torch.device(
        device
        if device is not None
        else parameter_device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if memory_fraction is not None:
        if parameters.get("memory_fraction", memory_fraction) != memory_fraction:
            raise ValueError(
                "memory_fraction must match optimizer_parameters['memory_fraction']"
            )
        parameters["memory_fraction"] = memory_fraction
    parameters.setdefault("memory_fraction", 0.5)
    return parameters


def _save_iteration(
    folder: Path,
    source: Path,
    strike: StrikeOptimizationResult,
    entry: StrategyOptimizationResult | None,
    data: StrategyData | None,
    lookback_days: int,
    inputs: tuple[Path, ...],
) -> None:
    """Save the strike winner and any entry search that preceded it."""
    strike = _save_strike_result(strike, folder / "strike.csv", source)
    if entry is not None and data is not None:
        save_strategy(data.raw, folder / "entry_input.csv", source)
        entry = replace(entry, output_csv=folder / "entry_filter.csv")
        _save_strategy_conditions(
            entry, data, lookback_days=lookback_days, protected_paths=inputs
        )
        save_strategy(entry.trades, entry.output_csv, source, format_csv=True)
    save_optimizer_history(folder, strike, entry)


def _run_iterations(
    ledger: StrikeLedger,
    portfolio_name: str,
    *,
    max_iterations: int,
    strike_options: dict[str, Any],
    entry_options: dict[str, Any],
    preserve_best_filters: bool,
    history: Path | None,
    inputs: tuple[Path, ...],
) -> tuple[
    StrikeOptimizationResult, StrategyOptimizationResult | None, StrategyData | None
]:
    """Establish the strike baseline, then score each entry search with a new strike search."""
    strike_ledger = ledger
    strike: StrikeOptimizationResult | None = None
    entry: StrategyOptimizationResult | None = None
    data: StrategyData | None = None
    iteration = 1
    with tqdm(
        total=max_iterations,
        desc="Optimizer iterations",
        disable=not strike_options["show_progress"],
    ) as progress:
        while True:
            previous_score = None
            if strike is not None:
                previous_score = strike.objective_value
                _update_iteration_progress(
                    progress, iteration, previous_score, stage="entry filter"
                )
                entry_trades = strike.trades
                if strike_ledger.trades.height != ledger.trades.height:
                    configuration = StrikeGridConfiguration(
                        strike.first_leg,
                        strike.second_leg,
                        strike.stop_loss,
                        strike.profit_target,
                    )
                    entry_trades = _recalculate_strike_trades(
                        ledger, configuration, **strike_options
                    )
                candidate_data = load_strategy_frame(
                    entry_trades, ledger.path, dates=ledger.dates
                )
                candidate = _optimize_strategy_data(
                    candidate_data,
                    portfolio_name,
                    OptimizationMode.ENTRY_FILTER,
                    initial_dnf=(
                        entry.optimization
                        if preserve_best_filters and entry is not None
                        else None
                    ),
                    **entry_options,
                )
                if candidate.trades.is_empty():
                    _update_iteration_progress(
                        progress, iteration, previous_score, stage="no entries"
                    )
                    break
                entry, data = candidate, candidate_data
                strike_ledger = select_strike_ledger_trades(ledger, entry.trades)

            entry_score = (
                entry.optimization.objective_value if entry is not None else None
            )
            _update_iteration_progress(
                progress,
                iteration,
                previous_score,
                stage="strike selection",
                entry=entry_score,
            )
            strike = _optimize_strike_ledger(strike_ledger, **strike_options)
            score = strike.objective_value
            _update_iteration_progress(
                progress,
                iteration,
                score if previous_score is None else max(previous_score, score),
                stage="strike selection",
                strike=_format_strike_selection(strike, compact=True),
                entry=entry_score,
            )
            progress.update(1)
            if history is not None:
                _save_iteration(
                    history / f"iteration_{iteration:03d}",
                    ledger.path,
                    strike,
                    entry,
                    data,
                    entry_options["lookback_days"],
                    inputs,
                )
            if iteration == max_iterations or (
                previous_score is not None and score <= previous_score
            ):
                break
            iteration += 1
    return strike, entry, data


def optimize_iterative_strategy_from_csv(
    portfolio_name: str,
    strategy_name: str,
    *,
    max_iterations: int = 5,
    config_file: Path | str | None = None,
    features_file: Path | str | None = None,
    optimizer_parameters: Mapping[str, Any] | None = None,
    metric: StrategyMetric = annualized_return,
    start_date: date | None = None,
    end_date: date | None = None,
    min_mid_price: float = 0.1,
    max_mid_price: float | None = None,
    max_risk: float | None = None,
    max_bid_ask_spread: float = 2.0,
    max_invalid_fraction: float = 0.20,
    min_win_rate: float | None = None,
    max_win_rate: float | None = None,
    entry_slippage: float = 0.0,
    stop_loss_slippage: float = 0.0,
    profit_taking_slippage: float = 0.0,
    profit_target_limit: bool = True,
    fees_per_leg: float = 0.0,
    strike_market_data_source: StrikeMarketDataSource | None = None,
    strategy_market_data_source: MarketDataSource | None = None,
    device: torch.device | str | None = None,
    batch_size: int | None = None,
    memory_fraction: float | None = None,
    lookback_days: int = 400,
    observation_batch_size: int | None = None,
    output_csv: Path | str | None = None,
    ignore_fees_for_output: bool = False,
    preserve_best_filters: bool = False,
    preserve_history: bool = False,
    show_progress: bool = True,
    show_plot: bool = False,
    print_report: bool = True,
) -> tuple[StrikeOptimizationResult, StrategyOptimizationResult | None]:
    """Return the strike and entry results of the last completed iteration.

    Iteration one runs only strike selection on all original openings. Its
    objective is the baseline and its entry result is None. Each later
    iteration filters the original openings repriced with the previous strike
    and exit settings, then searches strikes on the accepted openings. Both
    stages retain the original calendar and charge fees once. Stop when the
    strike objective fails to improve or the iteration limit is reached.
    An empty entry selection leaves the previous completed iteration in effect.

    With ``preserve_best_filters=True``, seed the next entry population with
    the previous iteration's winning DNF. Device and memory fraction are shared
    by both stages and can also be supplied via ``optimizer_parameters``.
    The default memory fraction is 0.5.

    The final CSV and report use the last strike winner's prices. When present,
    the entry result and its condition sidecar describe the preceding filter.
    With an explicit ``output_csv``, ``ignore_fees_for_output=True`` exports
    P/L and ROR before fees. Optimization, results, reports and history still
    use ``fees_per_leg``.
    The default CSV is under ``results/strategy_optimization/{portfolio_name}``.
    With ``preserve_history=True``, supply an explicit ``output_csv``. Every
    completed iteration has its CSVs and result snapshot in ``_optimizer_history``
    beside the final CSV. A new run replaces that history directory's contents.
    """
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
        raise TypeError("max_iterations must be a positive integer")
    if max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    if preserve_history and output_csv is None:
        raise ValueError("preserve_history requires an explicit output_csv")

    parameters = _shared_optimizer_parameters(
        optimizer_parameters, device, memory_fraction
    )
    strike_options: dict[str, Any] = {
        "config_file": config_file,
        "metric": metric,
        "min_mid_price": min_mid_price,
        "max_mid_price": max_mid_price,
        "max_risk": max_risk,
        "max_bid_ask_spread": max_bid_ask_spread,
        "max_invalid_fraction": max_invalid_fraction,
        "min_win_rate": min_win_rate,
        "max_win_rate": max_win_rate,
        "entry_slippage": entry_slippage,
        "stop_loss_slippage": stop_loss_slippage,
        "profit_taking_slippage": profit_taking_slippage,
        "profit_target_limit": profit_target_limit,
        "fees_per_leg": fees_per_leg,
        "market_data_source": strike_market_data_source,
        "device": parameters["device"],
        "batch_size": batch_size,
        "memory_fraction": parameters["memory_fraction"],
        "show_progress": show_progress,
    }

    ledger = load_strike_ledger(portfolio_name, strategy_name, start_date, end_date)
    destination = strategy_output_path(
        output_csv, portfolio_name, f"{ledger.path.stem}_iterative.csv"
    )
    inputs = (ledger.path,) + tuple(
        Path(path) for path in (config_file, features_file) if path is not None
    )
    conditions_path = destination.with_suffix(".conditions.yaml")
    outputs = {destination.resolve(), conditions_path.resolve()}
    if len(outputs) != 2 or not outputs.isdisjoint(path.resolve() for path in inputs):
        raise ValueError(
            "The output CSV and conditions YAML must differ from the inputs"
        )
    history = (
        prepare_optimizer_history(
            destination, protected_paths=(*inputs, conditions_path)
        )
        if preserve_history
        else None
    )

    strike, entry, data = _run_iterations(
        ledger,
        portfolio_name,
        max_iterations=max_iterations,
        strike_options=strike_options,
        entry_options={
            "optimizer_parameters": parameters,
            "features_file": features_file,
            "metric": metric,
            "output_csv": destination,
            "market_data_source": strategy_market_data_source,
            "lookback_days": lookback_days,
            "observation_batch_size": observation_batch_size,
            "show_progress": show_progress,
            "show_plot": False,
            "print_report": False,
            "save_output": False,
        },
        preserve_best_filters=preserve_best_filters,
        history=history,
        inputs=inputs,
    )
    if entry is not None and data is not None:
        _save_strategy_conditions(
            entry, data, lookback_days=lookback_days, protected_paths=inputs
        )
    strike = _save_strike_result(
        strike,
        destination,
        ledger.path,
        ignore_fees=ignore_fees_for_output
        and output_csv is not None
        and fees_per_leg != 0.0,
    )
    if print_report:
        daily = strike.daily_results
        _, statistics, allocation = allocated_strategy_statistics(
            ledger.dates,
            torch.tensor(
                daily["ror_pct"].to_list(),
                dtype=torch.float64,
                device=parameters["device"],
            ),
            torch.tensor(
                daily["traded"].to_list(), dtype=torch.bool, device=parameters["device"]
            ),
        )
        print(f"Winning strike selection: {_format_strike_selection(strike)}")
        _print_strategy_report(
            portfolio_name, ledger.path.stem, destination, statistics, allocation, entry
        )
    if show_plot and entry is not None:
        entry = replace(entry, figure=plot_objective_history(entry.objective_history))
        plt.show()
    return strike, entry
