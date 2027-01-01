"""Grid search for fresh 0DTE option entries, stops and profit targets."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta
from itertools import accumulate
from numbers import Real
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any, overload

import numpy as np
from numpy.typing import NDArray
import polars as pl
import torch
from torch import Tensor
from tqdm.auto import tqdm

from ifera.allocation._portfolio_returns import validate_fees_per_leg

from ._output import save_strategy
from ._strike_config import (
    ExitThreshold,
    StrikeGrid,
    StrikeMethod,
    load_strike_grid,
    single_strike_grid,
)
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
    position_risk,
    select_strikes,
)
from .metrics import annualized_return

if TYPE_CHECKING:
    from .optimizer import StrategyMetric

_OPEN_MINUTE = 9 * 60 + 30
_SESSION_MINUTES = 390
_PATH_BATCH_SIZE = 4096
_SPREAD_MARK_ROUNDOFF = 1e-9
_EXIT_NAMES = ("expiration", "stop_loss", "profit_target")


@dataclass(frozen=True, slots=True)
class StrikeGridConfiguration:
    """One strike and exit configuration. Numeric exits use premium percentages."""

    first_leg: StrikeMethod
    second_leg: StrikeMethod | None
    stop_loss: ExitThreshold
    profit_target: ExitThreshold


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
    """Filtered winning configurations and accounting for the first retained winner."""

    strategy_type: StrikeStrategyType
    first_leg: StrikeMethod
    second_leg: StrikeMethod | None
    stop_loss: ExitThreshold
    profit_target: ExitThreshold
    objective_value: float
    trades: pl.DataFrame
    daily_results: pl.DataFrame
    valid_strike_selections: int
    evaluated: int
    output_csv: Path | None
    winning_configurations: Sequence[StrikeGridConfiguration] = ()


@dataclass(frozen=True)
class _ExitSettings:
    """Execution costs and resource controls for the stop and target grid."""

    stop_loss_slippage: float
    profit_taking_slippage: float
    profit_target_limit: bool
    fees_per_leg: float
    device: torch.device
    batch_size: int | None
    memory_fraction: float
    min_win_rate: float | None
    max_win_rate: float | None


@dataclass(frozen=True)
class _MinuteMarks:
    """Contract midpoints and optional underlying prices by minute."""

    mids: FloatArray
    quote_rows: IndexArray
    spots: FloatArray | None = None

    def for_legs(
        self, first: IndexArray, second: IndexArray, spread_width: FloatArray | None
    ) -> FloatArray:
        """Return simultaneous marks, treating infeasible spread mids as missing."""
        if not self.mids.shape[1]:
            return np.empty((first.size, 0), dtype=np.float64)
        marks = self.mids[self.quote_rows[first]]
        if spread_width is not None:
            marks -= self.mids[self.quote_rows[second]]
            upper = spread_width[:, None]
            invalid = (marks < -_SPREAD_MARK_ROUNDOFF) | (
                marks > upper + _SPREAD_MARK_ROUNDOFF
            )
            marks[invalid] = np.nan
            # Clip only the remaining roundoff at the interval endpoints.
            np.clip(marks, 0.0, upper, out=marks)
        return marks

    def underlying_prices(
        self, priced: _PricedTrades, *, spread: bool
    ) -> FloatArray | None:
        """Use only the selected contracts so replay sees the same spot observations."""
        if self.spots is None:
            return None
        spots = self.spots[self.quote_rows[priced.first]]
        if spread:
            wing = self.spots[self.quote_rows[priced.second]]
            np.copyto(spots, wing, where=np.isnan(spots))
        return spots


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
    needs_spot = any(
        isinstance(level, StrikeMethod) and level.method == "moneyness"
        for level in grid.stop_losses
    )
    spots = np.full_like(mids, np.nan) if needs_spot else None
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
        ).with_columns(
            (
                pl.col("datetime").dt.hour().cast(pl.Int32) * 60
                + pl.col("datetime").dt.minute().cast(pl.Int32)
                - _OPEN_MINUTE
            ).alias("minute"),
        )
        indices = valid["path_index"].to_numpy()
        minutes = valid["minute"].to_numpy()
        mids[indices, minutes] = ((valid["bid"] + valid["ask"]) / 2).to_numpy()
        if spots is not None:
            if "underlying_price" not in valid:
                raise ValueError(
                    "Moneyness stops require underlying_price in option paths"
                )
            prices = valid["underlying_price"].cast(pl.Float64).to_numpy()
            known = np.isfinite(prices) & (prices > 0)
            spots[indices[known], minutes[known]] = prices[known]
    return _MinuteMarks(mids, quote_rows, spots)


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

    def trade_days(self) -> Tensor:
        """Map opening dates to columns of the full market calendar."""
        dates = {day: i for i, day in enumerate(self.ledger.dates)}
        return torch.tensor(
            [dates[opened.date()] for opened in self.ledger.trades["opened"]],
            dtype=torch.long,
            device=self.settings.device,
        )

    def entry_quotes(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return strikes and entry quotes for repeated pricing."""
        strikes, bid, ask = (
            self.selected.chain[column].cast(pl.Float64).to_numpy()
            for column in ("strike", "bid", "ask")
        )
        return strikes, bid, ask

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
            position_risk(entry, width, credit=credit),
            entry if credit else width - entry,
            intrinsic,
        )

    def score(
        self, priced: _PricedTrades, trade_days: Tensor, metric: StrategyMetric
    ) -> ExitGridWinner | None:
        """Stage one strike selection on the chosen device and run its exit grid."""
        device = self.settings.device
        spread_width = (
            abs(priced.first_strike - priced.second_strike)
            if self.ledger.option_type.spread
            else None
        )
        moneyness = self.paths.underlying_prices(
            priced, spread=spread_width is not None
        )
        if moneyness is not None:
            # Entry validation requires the first leg to be the most ITM leg of a spread.
            strikes = priced.first_strike[:, None]
            moneyness -= strikes
            moneyness *= 100.0 if self.ledger.option_type.right == "call" else -100.0
            moneyness /= strikes
        paths = StrikePaths(
            torch.as_tensor(
                self.paths.for_legs(priced.first, priced.second, spread_width),
                device=device,
            ),
            torch.as_tensor(priced.entry, device=device),
            torch.as_tensor(priced.risk, device=device),
            torch.as_tensor(priced.intrinsic, device=device),
            trade_days[priced.trade_indices],
            len(self.ledger.dates),
            self.ledger.option_type.credit,
            fees_per_side=self.settings.fees_per_leg
            * (2 if self.ledger.option_type.spread else 1),
            moneyness=(
                None if moneyness is None else torch.as_tensor(moneyness, device=device)
            ),
        )
        return score_exit_grid(
            paths,
            self.grid.stop_losses,
            self.grid.profit_targets,
            metric,
            stop_loss_slippage=self.settings.stop_loss_slippage,
            profit_taking_slippage=self.settings.profit_taking_slippage,
            profit_target_limit=self.settings.profit_target_limit,
            batch_size=self.settings.batch_size,
            memory_fraction=self.settings.memory_fraction,
            min_win_rate=self.settings.min_win_rate,
            max_win_rate=self.settings.max_win_rate,
            filter_ties=True,
        )


def _winning_ledger(
    search: _Search,
    priced: _PricedTrades,
    winner: ExitGridWinner,
) -> pl.DataFrame:
    """Produce a new one-contract backtest ledger from the winning fills."""
    ledger, selected = search.ledger, search.selected
    opens, symbols = (
        ledger.trades[priced.trade_indices].select("opened", "symbol").get_columns()
    )
    reasons = winner.exit_reason.cpu().tolist()
    exits = winner.exit_indices.cpu().numpy()
    early = exits >= 0
    closing_spots = selected.settlement[priced.trade_indices]
    spots = search.paths.underlying_prices(priced, spread=ledger.option_type.spread)
    closing_spots[early] = np.nan if spots is None else spots[early, exits[early]]
    close_times = [
        (
            datetime.combine(opened.date(), time(16))
            if minute < 0
            else datetime.combine(opened.date(), time(9, 30))
            + timedelta(minutes=int(minute))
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
            "Price at Close": closing_spots,
        }
    ).with_columns(
        pl.col("Opened", "Closed").dt.strftime("%Y-%m-%d %H:%M:%S"),
        pl.col("Max Profit", "Reward/Risk", "Price at Close").fill_nan(None),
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
    search: _Search, metric: StrategyMetric, show_progress: bool
) -> StrikeOptimizationResult:
    """Collect filtered exit ties for every strike pair with the best score."""
    ledger, selected = search.ledger, search.selected
    candidates = np.flatnonzero(selected.valid_pairs)
    trade_days = search.trade_days()
    quotes = search.entry_quotes()
    best: tuple[int, _PricedTrades, ExitGridWinner] | None = None
    tied_groups: list[tuple[StrikePair, NDArray[np.int64]]] = []
    evaluated = 0
    for index in tqdm(candidates, desc="Strike selections", disable=not show_progress):
        priced = search.price(int(index), *quotes)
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
    trades = _winning_ledger(search, priced, winner)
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
        output_csv=None,
        winning_configurations=_WinningConfigurations(tied_groups, search.grid),
    )


def _save_strike_result(
    result: StrikeOptimizationResult,
    output: Path,
    source: Path,
    *,
    ignore_fees: bool = False,
) -> StrikeOptimizationResult:
    """Export the winning fills while retaining the scored ledger in the result."""
    trades = result.trades
    if ignore_fees:
        # The full-precision fills already include entry and exit slippage.
        side = -1 if result.strategy_type.credit else 1
        profit = side * (pl.col("Close Price") - pl.col("Open Price")) * 100.0
        trades = trades.with_columns(
            profit.alias("P/L"),
            (profit / pl.col("Risk") * 100.0).alias("ROR"),
        )
    path = save_strategy(trades, output, source, format_csv=True)
    return replace(result, output_csv=path)


def optimize_strike_selection_from_csv(
    portfolio_name: str,
    strategy_name: str,
    *,
    config_file: Path | str | None = None,
    metric: StrategyMetric = annualized_return,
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
    market_data_source: StrikeMarketDataSource | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    device: torch.device | str | None = None,
    batch_size: int | None = None,
    memory_fraction: float = 0.5,
    show_progress: bool = True,
    output_csv: Path | str | None = None,
    ignore_fees_for_output: bool = False,
) -> StrikeOptimizationResult:
    """Optimize strike methods, stop losses and targets for fresh 0DTE trades.

    The source CSV supplies Opened, Symbol and Type. The metric receives batches
    of daily percentage return on risk with zeros for sessions without a trade.
    The position midpoint before slippage must exceed ``min_mid_price``.
    Optional inclusive caps are ``max_mid_price`` in option price points and
    ``max_risk`` in dollars using the filled entry premium before fees.
    Exit methods use the filled entry premium (percent) or maximum loss (ror).
    A moneyness stop triggers when the most ITM leg reaches its signed
    percentage threshold, measured relative to its strike.
    Slippage values are adverse option points for the whole position.
    With ``profit_target_limit=True``, a target fills at its exact trigger
    price without slippage. Set it to False to fill at the triggering
    midpoint adjusted by ``profit_taking_slippage``.
    ``fees_per_leg`` is a dollar charge for each contract leg on each
    transaction side. Expirations incur entry fees and earlier closes incur
    entry and exit fees. Fees reduce realized P/L while risk and trigger prices
    use the execution prices.
    The optional win-rate bounds are inclusive fractions in [0, 1]. A win is
    a filled trade with positive realized profit after costs. Only paths
    within both bounds are scored.
    For exact ties that differ only in one exit, ``winning_configurations``
    keeps the disabled choice if tied, otherwise the lowest and highest
    tied values per method. Both filters use the original ties. Trade
    accounting uses the first retained configuration in grid order.
    The CSV lists the latest openings first and writes floats to two decimal places.
    Set ``ignore_fees_for_output=True`` to export P/L and ROR before fees.
    The optimization and returned results still use ``fees_per_leg``.
    """
    return _optimize_strike_ledger(
        lambda: load_strike_ledger(portfolio_name, strategy_name, start_date, end_date),
        config_file=config_file,
        metric=metric,
        min_mid_price=min_mid_price,
        max_mid_price=max_mid_price,
        max_risk=max_risk,
        max_bid_ask_spread=max_bid_ask_spread,
        max_invalid_fraction=max_invalid_fraction,
        min_win_rate=min_win_rate,
        max_win_rate=max_win_rate,
        entry_slippage=entry_slippage,
        stop_loss_slippage=stop_loss_slippage,
        profit_taking_slippage=profit_taking_slippage,
        profit_target_limit=profit_target_limit,
        fees_per_leg=fees_per_leg,
        market_data_source=market_data_source,
        device=device,
        batch_size=batch_size,
        memory_fraction=memory_fraction,
        show_progress=show_progress,
        output_csv=output_csv,
        ignore_fees_for_output=ignore_fees_for_output,
    )


def _strike_settings(
    *,
    metric: StrategyMetric,
    min_mid_price: float,
    max_mid_price: float | None,
    max_risk: float | None,
    max_bid_ask_spread: float,
    max_invalid_fraction: float,
    min_win_rate: float | None,
    max_win_rate: float | None,
    entry_slippage: float,
    stop_loss_slippage: float,
    profit_taking_slippage: float,
    profit_target_limit: bool,
    fees_per_leg: float,
    device: torch.device | str | None,
    batch_size: int | None = None,
    memory_fraction: float = 0.5,
) -> tuple[EntryFilters, _ExitSettings]:
    """Validate entry and execution settings before loading market data."""
    if not callable(metric):
        raise TypeError("metric must be callable")
    fees = validate_fees_per_leg(fees_per_leg)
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
        (
            None
            if max_mid_price is None
            else _finite_setting("max_mid_price", max_mid_price, 0, sys.float_info.max)
        ),
        (
            None
            if max_risk is None
            else _finite_setting("max_risk", max_risk, 0, sys.float_info.max)
        ),
        _finite_setting(
            "max_bid_ask_spread", max_bid_ask_spread, 0, sys.float_info.max
        ),
        _finite_setting("max_invalid_fraction", max_invalid_fraction, 0.0, 1.0),
        _finite_setting("entry_slippage", entry_slippage, 0, sys.float_info.max),
    )
    if (
        filters.max_mid_price is not None
        and filters.max_mid_price <= filters.min_mid_price
    ):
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
        profit_target_limit,
        fees,
        compute_device,
        batch_size,
        fraction,
        min_win_rate,
        max_win_rate,
    )
    return filters, execution


class _StrikeFiltered(ValueError):
    """A valid strike configuration was excluded by the selection rules."""


def _load_search(
    ledger: StrikeLedger,
    grid: StrikeGrid,
    filters: EntryFilters,
    execution: _ExitSettings,
    market_data_source: StrikeMarketDataSource | None,
    *,
    explain_rejection: bool = False,
) -> _Search:
    """Load entry prices and the paths for contracts that pass entry filters."""
    source_context = (
        OracleStrikeMarketDataSource()
        if market_data_source is None
        else nullcontext(market_data_source)
    )
    rejections: Counter[str] | None = Counter() if explain_rejection else None
    with source_context as source:
        entries = source.load_entries(
            ledger.trades,
            needs_daily_closes=any(method.method == "std30" for method in grid.first),
        )
        selected = select_strikes(ledger, entries, grid, filters, rejections=rejections)
        if not selected.valid_pairs.any():
            message = "No strike selection passed the entry sanity filters"
            if rejections is not None:
                total = ledger.trades.height
                skipped = sum(rejections.values())
                reasons = ", ".join(
                    f"{reason} ({count})"
                    for reason, count in rejections.most_common()
                    if count
                )
                message = (
                    f"{skipped} of {total} openings failed entry checks ({reasons})"
                )
                if skipped / total > filters.max_invalid_fraction:
                    message += f". Exceeds max_invalid_fraction={filters.max_invalid_fraction:g}"
            raise _StrikeFiltered(message)
        paths = _load_minute_marks(ledger, selected, grid, source)
    return _Search(ledger, selected, grid, paths, filters, execution)


@torch.no_grad()
def evaluate_strike_selection_from_csv(
    portfolio_name: str,
    strategy_name: str,
    configuration: StrikeGridConfiguration,
    *,
    metric: StrategyMetric = annualized_return,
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
    market_data_source: StrikeMarketDataSource | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    device: torch.device | str | None = None,
) -> float | None:
    """Print and return one configuration's score, or explain its rejection.

    Pass a ``StrikeGridConfiguration`` directly or use one of an optimization
    result's ``winning_configurations``. Filters, execution costs, and metric
    inputs follow ``optimize_strike_selection_from_csv``. A filtered
    configuration returns None. Invalid arguments or market data raise errors.
    """
    filters, execution = _strike_settings(
        metric=metric,
        min_mid_price=min_mid_price,
        max_mid_price=max_mid_price,
        max_risk=max_risk,
        max_bid_ask_spread=max_bid_ask_spread,
        max_invalid_fraction=max_invalid_fraction,
        min_win_rate=min_win_rate,
        max_win_rate=max_win_rate,
        entry_slippage=entry_slippage,
        stop_loss_slippage=stop_loss_slippage,
        profit_taking_slippage=profit_taking_slippage,
        profit_target_limit=profit_target_limit,
        fees_per_leg=fees_per_leg,
        device=device,
    )
    ledger = load_strike_ledger(portfolio_name, strategy_name, start_date, end_date)
    grid = single_strike_grid(
        configuration.first_leg,
        configuration.second_leg,
        configuration.stop_loss,
        configuration.profit_target,
        credit=ledger.option_type.credit,
        spread=ledger.option_type.spread,
    )
    if not grid.second_for(grid.first[0]):
        print("Filtered out because the first- and second-leg methods are incompatible")
        return None
    try:
        search = _load_search(
            ledger, grid, filters, execution, market_data_source, explain_rejection=True
        )
    except _StrikeFiltered as error:
        print(f"Filtered out. {error}")
        return None

    priced = search.price(0, *search.entry_quotes())
    result = search.score(priced, search.trade_days(), metric)
    if result is None:
        print(
            "Filtered out by the win-rate bounds "
            f"(min_win_rate={execution.min_win_rate}, max_win_rate={execution.max_win_rate})"
        )
        return None
    print(f"Metric value = {result.objective_value}")
    return result.objective_value


@torch.no_grad()
def _optimize_strike_ledger(
    ledger: StrikeLedger | Callable[[], StrikeLedger],
    *,
    config_file: Path | str | None = None,
    configuration: StrikeGridConfiguration | None = None,
    metric: StrategyMetric = annualized_return,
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
    market_data_source: StrikeMarketDataSource | None = None,
    device: torch.device | str | None = None,
    batch_size: int | None = None,
    memory_fraction: float = 0.5,
    show_progress: bool = True,
    output_csv: Path | str | None = None,
    ignore_fees_for_output: bool = False,
) -> StrikeOptimizationResult:
    """Validate search settings, then optimize the supplied openings."""
    filters, execution = _strike_settings(
        metric=metric,
        min_mid_price=min_mid_price,
        max_mid_price=max_mid_price,
        max_risk=max_risk,
        max_bid_ask_spread=max_bid_ask_spread,
        max_invalid_fraction=max_invalid_fraction,
        min_win_rate=min_win_rate,
        max_win_rate=max_win_rate,
        entry_slippage=entry_slippage,
        stop_loss_slippage=stop_loss_slippage,
        profit_taking_slippage=profit_taking_slippage,
        profit_target_limit=profit_target_limit,
        fees_per_leg=fees_per_leg,
        device=device,
        batch_size=batch_size,
        memory_fraction=memory_fraction,
    )
    if callable(ledger):
        ledger = ledger()
    output = None if output_csv is None else Path(output_csv)
    if output is not None and (
        output.resolve() == ledger.path.resolve()
        or (config_file is not None and output.resolve() == Path(config_file).resolve())
    ):
        raise ValueError("output_csv must differ from the input ledger and grid config")
    grid = (
        load_strike_grid(
            config_file,
            credit=ledger.option_type.credit,
            spread=ledger.option_type.spread,
        )
        if configuration is None
        else single_strike_grid(
            configuration.first_leg,
            configuration.second_leg,
            configuration.stop_loss,
            configuration.profit_target,
            credit=ledger.option_type.credit,
            spread=ledger.option_type.spread,
        )
    )
    search = _load_search(ledger, grid, filters, execution, market_data_source)
    result = _search_grid(search, metric, show_progress)
    if output is None:
        return result
    return _save_strike_result(
        result,
        output,
        ledger.path,
        ignore_fees=ignore_fees_for_output and execution.fees_per_leg != 0.0,
    )


def _recalculate_strike_trades(
    ledger: StrikeLedger, configuration: StrikeGridConfiguration, **strike_options: Any
) -> pl.DataFrame:
    """Execute a fixed configuration over all fillable openings in the ledger."""
    options = strike_options | {
        "metric": lambda daily: daily.new_zeros(daily.shape[0]),
        "max_invalid_fraction": 1.0,
        "min_win_rate": None,
        "max_win_rate": None,
        "output_csv": None,
        "show_progress": False,
    }
    return _optimize_strike_ledger(
        ledger, configuration=configuration, **options
    ).trades
