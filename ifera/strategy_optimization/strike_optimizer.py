"""Grid search for fresh 0DTE option entries, stops and profit targets."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterator, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from itertools import accumulate
from numbers import Real
from pathlib import Path
import sys
from typing import TYPE_CHECKING, overload

import numpy as np
from numpy.typing import NDArray
import polars as pl
import torch
from torch import Tensor
from tqdm.auto import tqdm

from ._output import save_strategy
from ._strike_config import StrikeGrid, StrikeMethod, load_strike_grid
from ._strike_data import OracleStrikeMarketDataSource, StrikeMarketDataSource
from ._strike_scoring import ExitGridWinner, StrikePaths, score_exit_grid
from ._strike_selection import (
    EntryFilters,
    FloatArray,
    IndexArray,
    SelectedStrikes,
    StrikeLedger,
    StrikePair,
    StrikeStrategyType,
    entry_prices,
    load_strike_ledger,
    select_strikes,
)
from .metrics import annualized_return

if TYPE_CHECKING:
    from .optimizer import StrategyMetric

_OPEN_MINUTE = 9 * 60 + 30
_SESSION_MINUTES = 390
_PATH_BATCH_SIZE = 4096
_EXIT_NAMES = ("expiration", "stop_loss", "profit_target")


@dataclass(frozen=True, slots=True)
class StrikeGridConfiguration:
    """One strike, stop-loss and profit-target configuration."""

    first_leg: StrikeMethod
    second_leg: StrikeMethod | None
    stop_loss: float | None
    profit_target: float | None


class _WinningConfigurations(Sequence[StrikeGridConfiguration]):
    """Keep grid ties as compact indices and decode settings on access."""

    def __init__(
        self, groups: list[tuple[StrikePair, NDArray[np.int64]]], grid: StrikeGrid
    ) -> None:
        self._groups = tuple(groups)
        self._ends = tuple(accumulate(indices.size for _, indices in groups))
        self._stops = grid.stop_losses
        self._targets = grid.profit_targets

    def _decode(self, pair: StrikePair, exit_index: int) -> StrikeGridConfiguration:
        """Look up the two exit thresholds for a stop-major index."""
        stop, target = divmod(exit_index, len(self._targets))
        return StrikeGridConfiguration(*pair, self._stops[stop], self._targets[target])

    def __len__(self) -> int:
        return self._ends[-1] if self._ends else 0

    def __iter__(self) -> Iterator[StrikeGridConfiguration]:
        for pair, indices in self._groups:
            for index in indices:
                yield self._decode(pair, int(index))

    @overload
    def __getitem__(self, index: int) -> StrikeGridConfiguration: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[StrikeGridConfiguration, ...]: ...

    def __getitem__(
        self, index: int | slice
    ) -> StrikeGridConfiguration | tuple[StrikeGridConfiguration, ...]:
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError("Winning configuration index out of range")
        group = bisect_right(self._ends, index)
        start = self._ends[group - 1] if group else 0
        pair, indices = self._groups[group]
        return self._decode(pair, int(indices[index - start]))

    def __repr__(self) -> str:
        return f"Winning configurations ({len(self)})"


@dataclass(frozen=True)
class StrikeOptimizationResult:
    """Winning configurations and trade accounting for the first in grid order."""

    strategy_type: StrikeStrategyType
    first_leg: StrikeMethod
    second_leg: StrikeMethod | None
    stop_loss: float | None
    profit_target: float | None
    objective_value: float
    trades: pl.DataFrame
    daily_results: pl.DataFrame
    valid_strike_selections: int
    evaluated: int
    output_csv: Path | None
    winning_configurations: Sequence[StrikeGridConfiguration] = ()


@dataclass(frozen=True)
class _ExitSettings:
    """Execution slippage and resource controls for the stop and target grid."""

    stop_loss_slippage: float
    profit_taking_slippage: float
    device: torch.device
    batch_size: int | None
    memory_fraction: float
    min_win_rate: float | None
    max_win_rate: float | None


@dataclass(frozen=True)
class _MinuteMarks:
    """Dense minute midpoints for only the requested contracts."""

    mids: FloatArray
    quote_rows: IndexArray

    def for_legs(self, first: IndexArray, second: IndexArray) -> FloatArray:
        """Return the simultaneous first-leg minus second-leg mark for each trade."""
        if not self.mids.shape[1]:
            return np.empty((first.size, 0), dtype=np.float64)
        marks = self.mids[self.quote_rows[first]]
        paired = second >= 0
        marks[paired] -= self.mids[self.quote_rows[second[paired]]]
        return marks


def _load_minute_marks(
    ledger: StrikeLedger,
    selected: SelectedStrikes,
    grid: StrikeGrid,
    source: StrikeMarketDataSource,
) -> _MinuteMarks:
    """Batch the option reads and map exact observed timestamps onto session minutes."""
    quote_rows = np.full(selected.chain.height, -1, dtype=np.int32)
    if grid.stop_losses == (None,) and grid.profit_targets == (None,):
        return _MinuteMarks(np.empty((0, 0), dtype=np.float64), quote_rows)
    contracts = selected.contracts(ledger).with_row_index("path_index")
    quote_rows[contracts["quote_index"].to_numpy()] = contracts["path_index"].to_numpy()
    mids = np.full((contracts.height, _SESSION_MINUTES), np.nan)
    for requests in contracts.iter_slices(_PATH_BATCH_SIZE):
        paths = source.load_paths(
            requests.select("trade_index", "opened", "symbol", "right", "strike")
        )
        if paths.is_empty():
            continue
        aligned = paths.join(
            requests.select("trade_index", "strike", "opened", "path_index"),
            on=["trade_index", "strike"],
            how="inner",
            validate="m:1",
        ).filter(
            (pl.col("datetime") == pl.col("datetime").dt.truncate("1m"))
            & (pl.col("datetime").dt.date() == pl.col("opened").dt.date())
            & (pl.col("datetime") > pl.col("opened"))
            & (pl.col("datetime").dt.time() < time(16))
        )
        if aligned.select("path_index", "datetime").is_duplicated().any():
            raise ValueError(
                "Option paths contain duplicate quotes for a contract minute"
            )
        valid = aligned.filter(
            pl.col("bid").is_finite()
            & pl.col("ask").is_finite()
            & (pl.col("bid") >= 0)
            & (pl.col("ask") >= pl.col("bid"))
        )
        indices, minutes, prices = valid.select(
            "path_index",
            (
                pl.col("datetime").dt.hour().cast(pl.Int32) * 60
                + pl.col("datetime").dt.minute().cast(pl.Int32)
                - _OPEN_MINUTE
            ).alias("minute"),
            ((pl.col("bid") + pl.col("ask")) / 2).alias("mid"),
        ).get_columns()
        mids[indices.to_numpy(), minutes.to_numpy()] = prices.to_numpy()
    return _MinuteMarks(mids, quote_rows)


@dataclass(frozen=True)
class _PricedTrades:
    """One strike pair's accepted trades and their computed entry economics."""

    trade_indices: NDArray[np.intp]
    first: IndexArray
    second: IndexArray
    first_strike: FloatArray
    second_strike: FloatArray
    net_bid: FloatArray
    net_ask: FloatArray
    entry: FloatArray
    risk: FloatArray
    max_profit: FloatArray
    intrinsic: FloatArray


@dataclass(frozen=True)
class _Search:
    """Keep entry data and mark storage reusable across strike pairs."""

    ledger: StrikeLedger
    selected: SelectedStrikes
    grid: StrikeGrid
    paths: _MinuteMarks
    filters: EntryFilters
    settings: _ExitSettings

    def price(
        self, index: int, strikes: FloatArray, bid: FloatArray, ask: FloatArray
    ) -> _PricedTrades:
        """Build valid entry premiums, maximum loss, and intrinsic settlement."""
        included = np.flatnonzero(self.selected.first[index] >= 0)
        first = self.selected.first[index, included]
        second = self.selected.second[index, included]
        first_strike = strikes[first]
        second_strike = np.where(second >= 0, strikes[second], np.nan)
        net_bid, net_ask, mid = entry_prices(bid, ask, first, second)
        credit = self.ledger.option_type.credit
        entry = mid + (
            -self.filters.entry_slippage if credit else self.filters.entry_slippage
        )
        width = abs(first_strike - second_strike)
        settlement = self.selected.settlement[included]
        sign = 1 if self.ledger.option_type.right == "call" else -1
        first_intrinsic = np.maximum(sign * (settlement - first_strike), 0.0)
        second_intrinsic = np.maximum(sign * (settlement - second_strike), 0.0)
        intrinsic = first_intrinsic - np.where(second >= 0, second_intrinsic, 0.0)
        return _PricedTrades(
            included,
            first,
            second,
            first_strike,
            second_strike,
            net_bid,
            net_ask,
            entry,
            width - entry if credit else entry,
            entry if credit else width - entry,
            intrinsic,
        )

    def score(
        self, priced: _PricedTrades, trade_days: Tensor, metric: StrategyMetric
    ) -> ExitGridWinner | None:
        """Stage one strike selection on the chosen device and run its exit grid."""
        device = self.settings.device
        paths = StrikePaths(
            torch.as_tensor(
                self.paths.for_legs(priced.first, priced.second), device=device
            ),
            torch.as_tensor(priced.entry, device=device),
            torch.as_tensor(priced.risk, device=device),
            torch.as_tensor(priced.intrinsic, device=device),
            trade_days[priced.trade_indices],
            len(self.ledger.dates),
            self.ledger.option_type.credit,
        )
        return score_exit_grid(
            paths,
            self.grid.stop_losses,
            self.grid.profit_targets,
            metric,
            stop_loss_slippage=self.settings.stop_loss_slippage,
            profit_taking_slippage=self.settings.profit_taking_slippage,
            batch_size=self.settings.batch_size,
            memory_fraction=self.settings.memory_fraction,
            min_win_rate=self.settings.min_win_rate,
            max_win_rate=self.settings.max_win_rate,
        )


def _winning_ledger(
    ledger: StrikeLedger,
    selected: SelectedStrikes,
    priced: _PricedTrades,
    winner: ExitGridWinner,
) -> pl.DataFrame:
    """Produce a new one-contract backtest ledger from the winning fills."""
    opens, symbols = (
        ledger.trades[priced.trade_indices].select("opened", "symbol").get_columns()
    )
    reasons = winner.exit_reason.cpu().tolist()
    exits = winner.exit_indices.cpu().tolist()
    close_times = [
        (
            datetime.combine(opened.date(), time(16))
            if minute < 0
            else datetime.combine(opened.date(), time(9, 30))
            + timedelta(minutes=minute)
        )
        for opened, minute in zip(opens, exits, strict=True)
    ]
    option_type = ledger.option_type
    side = "short" if option_type.credit else "long"
    wing = "long" if option_type.credit else "short"
    legs = [
        f"{side} {option_type.right} {a:g}"
        + (f" / {wing} {option_type.right} {b:g}" if option_type.spread else "")
        for a, b in zip(priced.first_strike, priced.second_strike, strict=True)
    ]
    return pl.DataFrame(
        {
            "Opened": opens,
            "Closed": close_times,
            "Symbol": symbols,
            "Exp": opens.dt.date(),
            "Type": [option_type.value] * len(opens),
            "Legs": legs,
            "Quantity": [1] * len(opens),
            "Status": ["expired" if reason == 0 else "closed" for reason in reasons],
            "Exit Reason": [_EXIT_NAMES[reason] for reason in reasons],
            "P/L": (winner.profit.cpu().numpy() * 100),
            "Risk": priced.risk * 100,
            "ROR": winner.ror.cpu().numpy(),
            "Premium": priced.entry * 100,
            "Reward/Risk": (priced.max_profit / priced.risk * 100),
            "Open Price": priced.entry,
            "Open Bid Price": priced.net_bid,
            "Open Ask Price": priced.net_ask,
            "Close Price": winner.exit_price.cpu().numpy(),
            "Max Loss": priced.risk * 100,
            "Max Profit": priced.max_profit * 100,
            "Price at Open": selected.spot[priced.trade_indices],
            "Price at Close": [
                float(selected.settlement[index]) if reason == 0 else None
                for index, reason in zip(priced.trade_indices, reasons, strict=True)
            ],
        }
    ).with_columns(
        pl.col("Opened", "Closed").dt.strftime("%Y-%m-%d %H:%M:%S"),
        pl.col("Max Profit", "Reward/Risk").fill_nan(None),
    )


def _finite_setting(name: str, value: float, minimum: float, maximum: float) -> float:
    """Require a finite numeric setting within its closed range."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not minimum <= value <= maximum
    ):
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return float(value)


def _search_grid(
    search: _Search, metric: StrategyMetric, show_progress: bool, output: Path | None
) -> StrikeOptimizationResult:
    """Retain all top configurations and accounting for the first one."""
    ledger, selected = search.ledger, search.selected
    candidates = np.flatnonzero(selected.valid_pairs)
    dates = {day: i for i, day in enumerate(ledger.dates)}
    trade_days = torch.tensor(
        [dates[opened.date()] for opened in ledger.trades["opened"]],
        dtype=torch.long,
        device=search.settings.device,
    )
    strikes, bid, ask = (
        selected.chain[column].cast(pl.Float64).to_numpy()
        for column in ("strike", "bid", "ask")
    )
    best: tuple[int, _PricedTrades, ExitGridWinner] | None = None
    tied_groups: list[tuple[StrikePair, NDArray[np.int64]]] = []
    evaluated = 0
    for index in tqdm(candidates, desc="Strike selections", disable=not show_progress):
        priced = search.price(int(index), strikes, bid, ask)
        result = search.score(priced, trade_days, metric)
        if result is None:
            continue
        evaluated += result.evaluated
        if best is None or result.objective_value > best[2].objective_value:
            best = int(index), priced, result
            tied_groups.clear()
        if result.objective_value == best[2].objective_value:
            tied_groups.append((selected.pairs[index], result.tied_indices.numpy()))
    if best is None:
        raise ValueError("No strike and exit path satisfies the win-rate bounds")
    index, priced, winner = best
    trades = _winning_ledger(ledger, selected, priced, winner)
    traded = np.zeros(len(ledger.dates), dtype=np.bool_)
    traded[trade_days[priced.trade_indices].cpu().numpy()] = True
    first, second = selected.pairs[index]
    return StrikeOptimizationResult(
        ledger.option_type,
        first,
        second,
        winner.stop_loss,
        winner.profit_target,
        winner.objective_value,
        trades,
        pl.DataFrame(
            {
                "date": ledger.dates,
                "ror_pct": winner.daily_ror.cpu().numpy(),
                "traded": traded,
            }
        ),
        len(candidates),
        evaluated,
        None if output is None else save_strategy(trades, output, ledger.path),
        winning_configurations=_WinningConfigurations(tied_groups, search.grid),
    )


@torch.no_grad()
def optimize_strike_selection_from_csv(
    portfolio_name: str,
    strategy_name: str,
    *,
    config_file: Path | str | None = None,
    metric: StrategyMetric = annualized_return,
    min_mid_price: float = 0.1,
    max_mid_price: float = 100.0,
    max_bid_ask_spread: float = 2.0,
    max_invalid_fraction: float = 0.20,
    min_win_rate: float | None = None,
    max_win_rate: float | None = None,
    entry_slippage: float = 0.0,
    stop_loss_slippage: float = 0.0,
    profit_taking_slippage: float = 0.0,
    market_data_source: StrikeMarketDataSource | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    device: torch.device | str | None = None,
    batch_size: int | None = None,
    memory_fraction: float = 0.5,
    show_progress: bool = True,
    output_csv: Path | str | None = None,
) -> StrikeOptimizationResult:
    """Optimize strike methods, stop losses and targets for fresh 0DTE trades.

    The source CSV supplies Opened, Symbol and Type. The metric receives batches
    of daily percentage return on risk with zeros for sessions without a trade.
    The position midpoint before slippage must exceed ``min_mid_price`` and
    be at most ``max_mid_price``, both in option price points.
    Stop and target percentages are relative to the filled entry premium.
    Slippage values are adverse option points for the whole position.
    The optional win-rate bounds are inclusive fractions in [0, 1]. A win is
    a filled trade with positive realized profit after slippage. Only paths
    within both bounds are scored.
    Every configuration with the highest score is returned in
    ``winning_configurations``. Trade accounting uses the first in grid order.
    """
    if not callable(metric):
        raise TypeError("metric must be callable")
    if min_win_rate is not None:
        min_win_rate = _finite_setting("min_win_rate", min_win_rate, 0.0, 1.0)
    if max_win_rate is not None:
        max_win_rate = _finite_setting("max_win_rate", max_win_rate, 0.0, 1.0)
    if (
        min_win_rate is not None
        and max_win_rate is not None
        and min_win_rate > max_win_rate
    ):
        raise ValueError("min_win_rate must not exceed max_win_rate")
    filters = EntryFilters(
        _finite_setting("min_mid_price", min_mid_price, 0, sys.float_info.max),
        _finite_setting("max_mid_price", max_mid_price, 0, sys.float_info.max),
        _finite_setting(
            "max_bid_ask_spread", max_bid_ask_spread, 0, sys.float_info.max
        ),
        _finite_setting("max_invalid_fraction", max_invalid_fraction, 0.0, 1.0),
        _finite_setting("entry_slippage", entry_slippage, 0, sys.float_info.max),
    )
    if filters.max_mid_price <= filters.min_mid_price:
        raise ValueError("max_mid_price must exceed min_mid_price")
    compute_device = torch.device(
        device if device is not None else "cuda" if torch.cuda.is_available() else "cpu"
    )
    if compute_device.type not in ("cuda", "cpu"):
        raise ValueError("device must be CPU or CUDA")
    if batch_size is not None and (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 1
    ):
        raise ValueError("batch_size must be a positive integer or None")
    fraction = _finite_setting("memory_fraction", memory_fraction, 0.0, 1.0)
    if not 0 < fraction < 1:
        raise ValueError("memory_fraction must be strictly between 0 and 1")
    execution = _ExitSettings(
        _finite_setting(
            "stop_loss_slippage", stop_loss_slippage, 0, sys.float_info.max
        ),
        _finite_setting(
            "profit_taking_slippage", profit_taking_slippage, 0, sys.float_info.max
        ),
        compute_device,
        batch_size,
        fraction,
        min_win_rate,
        max_win_rate,
    )
    ledger = load_strike_ledger(portfolio_name, strategy_name, start_date, end_date)
    output = None if output_csv is None else Path(output_csv)
    if output is not None and (
        output.resolve() == ledger.path.resolve()
        or (config_file is not None and output.resolve() == Path(config_file).resolve())
    ):
        raise ValueError("output_csv must differ from the input ledger and grid config")
    grid = load_strike_grid(
        config_file, credit=ledger.option_type.credit, spread=ledger.option_type.spread
    )
    source_context = (
        OracleStrikeMarketDataSource()
        if market_data_source is None
        else nullcontext(market_data_source)
    )
    with source_context as source:
        entries = source.load_entries(
            ledger.trades,
            needs_daily_closes=any(method.method == "std30" for method in grid.first),
        )
        selected = select_strikes(ledger, entries, grid, filters)
        if not selected.valid_pairs.any():
            raise ValueError("No strike selection passed the entry sanity filters")
        paths = _load_minute_marks(ledger, selected, grid, source)
    return _search_grid(
        _Search(ledger, selected, grid, paths, filters, execution),
        metric,
        show_progress,
        output,
    )
