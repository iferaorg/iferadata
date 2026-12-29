"""Select and validate entry strikes without consulting any later option marks."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta
from enum import Enum
from itertools import pairwise
from pathlib import Path
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray
import polars as pl

from ifera.allocation._portfolio_blocking import _datetime_expression
from ifera.allocation.portfolio_allocation import _nyse_market_dates, _portfolio_path

from ._daily_history import _required_sessions
from ._data import _required
from ._strike_config import StrikeGrid, StrikeMethod
from ._strike_data import _STD30_CLOSE_COUNT, StrikeEntryMarket

FloatArray: TypeAlias = NDArray[np.float64]
IndexArray: TypeAlias = NDArray[np.int32]
StrikePair: TypeAlias = tuple[StrikeMethod, StrikeMethod | None]


class StrikeStrategyType(str, Enum):
    """Supported single-leg and vertical option positions."""

    SHORT_PUT_SPREAD = "shortputspread"
    SHORT_CALL_SPREAD = "shortcallspread"
    LONG_PUT_SPREAD = "longputspread"
    LONG_CALL_SPREAD = "longcallspread"
    LONG_PUT = "longput"
    LONG_CALL = "longcall"

    @property
    def credit(self) -> bool:
        """Indicate whether entry receives a credit."""
        return self.value.startswith("short")

    @property
    def spread(self) -> bool:
        """Indicate whether a second leg is required."""
        return self.value.endswith("spread")

    @property
    def right(self) -> str:
        """Return the option right for both legs."""
        return "put" if "put" in self.value else "call"


@dataclass(frozen=True)
class StrikeLedger:
    """Full-day entry requests and all market sessions in the selected range."""

    path: Path
    trades: pl.DataFrame
    dates: tuple[date, ...]
    option_type: StrikeStrategyType


@dataclass(frozen=True)
class EntryFilters:
    """Entry price limits in option points and position risk in dollars."""

    min_mid_price: float
    max_mid_price: float | None
    max_risk: float | None
    max_bid_ask_spread: float
    max_invalid_fraction: float
    entry_slippage: float


@dataclass(frozen=True)
class SelectedStrikes:
    """Quote-row indices per grid entry and trade, with -1 for failed entries."""

    pairs: tuple[StrikePair, ...]
    first: IndexArray
    second: IndexArray
    valid_pairs: NDArray[np.bool_]
    chain: pl.DataFrame
    spot: FloatArray
    settlement: FloatArray

    def contracts(self, ledger: StrikeLedger) -> pl.DataFrame:
        """Request each valid dated option contract once across the strike grid."""
        used = np.zeros(self.chain.height, dtype=np.bool_)
        for index in np.flatnonzero(self.valid_pairs):
            for legs in (self.first[index], self.second[index]):
                used[legs[legs >= 0]] = True
        return (
            self.chain.select("trade_index", "strike")
            .with_row_index("quote_index")
            .filter(pl.Series(used))
            .join(ledger.trades, on="trade_index", how="inner", validate="m:1")
        )


def load_strike_ledger(
    portfolio: str, strategy: str, start_date: date | None, end_date: date | None
) -> StrikeLedger:
    """Read only Opened, Symbol and Type, keeping idle and half-day metric dates."""
    if (
        not isinstance(strategy, str)
        or not strategy
        or strategy in (".", "..")
        or "/" in strategy
        or "\\" in strategy
    ):
        raise ValueError("strategy_name must be a single nonempty filename stem")
    for name, value in (("start_date", start_date), ("end_date", end_date)):
        if value is not None and (
            not isinstance(value, date) or isinstance(value, datetime)
        ):
            raise TypeError(f"{name} must be a date or None")
    if start_date is not None and end_date is not None and start_date > end_date:
        raise ValueError("start_date must not be after end_date")
    name = strategy if strategy.endswith(".csv") else f"{strategy}.csv"
    path = _portfolio_path(portfolio) / name
    header = pl.read_csv(path, n_rows=0, infer_schema=False)
    opened, symbol, kind = (
        _required(header, field, path) for field in ("Opened", "Symbol", "Type")
    )
    rows = pl.read_csv(path, columns=[opened, symbol, kind], infer_schema=False).select(
        _datetime_expression(opened).alias("opened"),
        pl.col(symbol).str.strip_chars().str.to_uppercase().alias("symbol"),
        pl.col(kind)
        .str.to_lowercase()
        .str.replace_all(r"[\s_-]+", "")
        .alias("option_type"),
    )
    if rows.is_empty() or rows["opened"].null_count():
        raise ValueError(f"{path.name} requires valid Opened timestamps")
    rows = rows.with_columns(pl.col("opened").dt.date().alias("date"))
    first = min(rows["date"]) if start_date is None else start_date
    last = max(rows["date"]) if end_date is None else end_date
    if first > last:
        raise ValueError("The selected date range contains no strategy trades")
    sessions = _required_sessions(first, last)
    dates = tuple(sessions["date"].to_list())
    rows = rows.filter(pl.col("date").is_between(first, last))
    if not set(rows["date"].to_list()) <= set(dates):
        raise ValueError("Strategy contains a non-market trade date")
    trades = rows.join(sessions, on="date", how="inner", validate="m:1").filter(
        pl.col("expected_minutes") == 390
    )
    if trades.is_empty():
        raise ValueError("The selected date range contains no full-session trades")
    if trades["date"].n_unique() != trades.height:
        raise ValueError("Only one trade per market day is supported")
    if trades.filter(
        pl.col("symbol").is_null()
        | (pl.col("symbol") == "")
        | ~pl.col("opened").dt.time().is_between(time(9, 30), time(16), closed="left")
    ).height:
        raise ValueError(
            f"{path.name} requires a symbol and an entry during each full session"
        )
    kinds = trades["option_type"].unique().to_list()
    if len(kinds) != 1:
        raise ValueError("Strike optimization requires a single option strategy Type")
    try:
        option_type = StrikeStrategyType(kinds[0])
    except ValueError as error:
        raise ValueError(f"Unsupported option strategy Type: {kinds[0]!r}") from error
    return StrikeLedger(
        path,
        trades.select("opened", "symbol", pl.lit(option_type.right).alias("right"))
        .sort("opened")
        .with_row_index("trade_index")
        .cast({"trade_index": pl.Int64}),
        dates,
        option_type,
    )


def select_strike_ledger_trades(
    ledger: StrikeLedger, accepted: pl.DataFrame
) -> StrikeLedger:
    """Carry accepted openings into the next search on the original calendar."""
    opened = _datetime_expression(_required(accepted, "Opened", ledger.path))
    timestamps = accepted.select(opened).to_series()
    trades = ledger.trades.filter(
        pl.col("opened").is_in(timestamps.implode())
    ).with_columns(pl.int_range(pl.len(), dtype=pl.Int64).alias("trade_index"))
    return replace(ledger, trades=trades)


def _previous_return_std(
    ledger: StrikeLedger, daily_closes: pl.DataFrame
) -> FloatArray:
    """Calculate sample deviation of 30 completed close-to-close returns."""
    if daily_closes.select("symbol", "date").is_duplicated().any():
        raise ValueError("Daily close history has duplicate symbol and date keys")
    prices = {
        (symbol, day): close
        for symbol, day, close in daily_closes.select(
            "symbol", "date", "close"
        ).iter_rows()
        if close is not None and np.isfinite(close) and close > 0
    }
    dates = _nyse_market_dates(ledger.dates[0] - timedelta(days=90), ledger.dates[-1])[
        "date"
    ].to_list()
    result = np.full(ledger.trades.height, np.nan)
    for index, (opened, symbol) in enumerate(
        ledger.trades.select("opened", "symbol").iter_rows()
    ):
        stop = bisect_left(dates, opened.date())
        if stop >= _STD30_CLOSE_COUNT:
            closes = np.asarray(
                [
                    prices.get((symbol, day), np.nan)
                    for day in dates[stop - _STD30_CLOSE_COUNT : stop]
                ],
                dtype=np.float64,
            )
            returns = closes[1:] / closes[:-1] - 1.0
            result[index] = np.std(returns, ddof=1)
    return result


def _nearest_sorted(
    strikes: FloatArray, target: FloatArray, exact: bool = False
) -> IndexArray:
    """Find nearest strikes with lower-strike ties and optional exact matching."""
    right = np.searchsorted(strikes, target).clip(0, strikes.size - 1)
    left = (right - 1).clip(0)
    nearest = np.where(target - strikes[left] <= strikes[right] - target, left, right)
    valid = np.isfinite(target)
    if exact:
        valid &= strikes[nearest] == target
    return np.where(valid, nearest, -1).astype(np.int32)


def _nearest_delta(deltas: FloatArray, targets: FloatArray) -> IndexArray:
    """Use chain order (ascending strike) to break closest-delta ties."""
    valid = np.isfinite(deltas)
    if not valid.any():
        return np.full(len(targets), -1, dtype=np.int32)
    distances = abs(targets[:, None] - deltas)
    distances[:, ~valid] = np.inf
    minimum = distances.min(axis=1, keepdims=True)
    return (
        np.isclose(distances, minimum, rtol=0, atol=1e-15)
        .argmax(axis=1)
        .astype(np.int32)
    )


@dataclass(frozen=True)
class _MethodGrid:
    """Method selectors packed by family for repeated use across entry dates."""

    first: tuple[StrikeMethod, ...]
    pairs: tuple[StrikePair, ...]
    first_for_pair: IndexArray
    first_values: FloatArray
    second_values: FloatArray
    first_methods: NDArray[np.str_]
    second_methods: NDArray[np.str_]

    @classmethod
    def from_grid(cls, grid: StrikeGrid) -> _MethodGrid:
        """Expand compatible pairs and index reusable first-leg calculations."""
        pairs = tuple(
            (first, second) for first in grid.first for second in grid.second_for(first)
        )
        positions = {method: index for index, method in enumerate(grid.first)}
        return cls(
            grid.first,
            pairs,
            np.asarray([positions[first] for first, _ in pairs], dtype=np.int32),
            np.asarray([first.value for first in grid.first]),
            np.asarray([second.value if second else np.nan for _, second in pairs]),
            np.asarray([first.method for first in grid.first]),
            np.asarray([second.method if second else "" for _, second in pairs]),
        )

    def select(
        self,
        strikes: FloatArray,
        deltas: FloatArray,
        spot: float,
        return_std: float,
        sign: int,
    ) -> tuple[IndexArray, IndexArray]:
        """Resolve targets for a session with no adjustment for entry filters."""
        first = np.full(len(self.first), -1, dtype=np.int32)
        delta = self.first_methods == "delta"
        percent = self.first_methods == "percent"
        std30 = self.first_methods == "std30"
        signed_std = sign * return_std
        first[delta] = _nearest_delta(deltas, sign * self.first_values[delta])
        first[percent] = _nearest_sorted(
            strikes, spot * (1 + sign * self.first_values[percent] / 100)
        )
        first[std30] = _nearest_sorted(
            strikes, spot * (1 + self.first_values[std30] * signed_std)
        )
        first = first[self.first_for_pair]
        second = np.full(len(self.pairs), -1, dtype=np.int32)
        delta = self.second_methods == "delta"
        second[delta] = _nearest_delta(deltas, sign * self.second_values[delta])
        std30 = self.second_methods == "std30"
        second[std30] = _nearest_sorted(
            strikes, spot * (1 + self.second_values[std30] * signed_std)
        )
        for method, scale in (("percent", spot / 100), ("offset", 1.0)):
            selected = (self.second_methods == method) & (first >= 0)
            target = (
                strikes[first[selected]] + sign * scale * self.second_values[selected]
            )
            second[selected] = _nearest_sorted(
                strikes, target, exact=method == "offset"
            )
        return first, second


def entry_prices(
    bid: FloatArray, ask: FloatArray, first: IndexArray, second: IndexArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Price the more-in-the-money leg minus its wing in positive premium units."""
    paired = second >= 0
    net_bid = bid[first] - np.where(paired, ask[second], 0.0)
    net_ask = ask[first] - np.where(paired, bid[second], 0.0)
    return net_bid, net_ask, (net_bid + net_ask) / 2


def position_risk(
    premium: FloatArray, width: FloatArray, *, credit: bool
) -> FloatArray:
    """Return the maximum loss in option points at the filled entry price."""
    return width - premium if credit else premium


def _valid_entries(
    first: IndexArray,
    second: IndexArray,
    strikes: FloatArray,
    bid: FloatArray,
    ask: FloatArray,
    option_type: StrikeStrategyType,
    filters: EntryFilters,
    rejections: Counter[str] | None,
) -> NDArray[np.bool_]:
    """Apply quote, spread-ordering and executable-premium checks at each entry."""
    quote_valid = np.isfinite(bid) & np.isfinite(ask) & (bid > 0) & (ask >= bid)
    net_bid, net_ask, mid = entry_prices(bid, ask, first, second)
    premium = mid + (
        -filters.entry_slippage if option_type.credit else filters.entry_slippage
    )
    checks = [
        ("first-leg strike unavailable", first >= 0),
        ("invalid first-leg quote", quote_valid[first]),
    ]
    risk = premium
    if option_type.spread:
        sign = 1 if option_type.right == "call" else -1
        width = sign * (strikes[second] - strikes[first])
        checks.extend(
            (
                ("second-leg strike unavailable", second >= 0),
                ("invalid second-leg quote", quote_valid[second]),
                ("spread bid must be positive", net_bid > 0),
                ("spread width must exceed the filled premium", width > premium),
            )
        )
        if filters.max_risk is not None:
            risk = position_risk(premium, width, credit=option_type.credit)
    checks.extend(
        (
            ("min_mid_price", mid > filters.min_mid_price),
            ("max_bid_ask_spread", net_ask - net_bid <= filters.max_bid_ask_spread),
            (
                "invalid premium after entry slippage",
                np.isfinite(premium) & (premium > 0),
            ),
        )
    )
    if filters.max_mid_price is not None:
        checks.append(("max_mid_price", mid <= filters.max_mid_price))
    if filters.max_risk is not None:
        checks.append(("max_risk", risk * 100 <= filters.max_risk))

    valid = np.ones(first.shape, dtype=np.bool_)
    for reason, passed in checks:
        if rejections is not None:
            rejections[reason] += int(np.count_nonzero(valid & ~passed))
        valid &= passed
    return valid


def select_strikes(
    ledger: StrikeLedger,
    market: StrikeEntryMarket,
    grid: StrikeGrid,
    filters: EntryFilters,
    *,
    rejections: Counter[str] | None = None,
) -> SelectedStrikes:
    """Resolve the strike grid in vectorized per-session batches and count failures."""
    methods = _MethodGrid.from_grid(grid)
    if not methods.pairs:
        raise ValueError("The strike grid contains no compatible leg selections")
    chain = (
        market.chain.select(
            "trade_index", "strike", "bid", "ask", "delta", "underlying_price"
        )
        .filter(pl.col("strike").is_finite() & (pl.col("strike") > 0))
        .sort("trade_index", "strike")
    )
    if chain.select("trade_index", "strike").is_duplicated().any():
        raise ValueError("Entry chain contains duplicate trade and strike quotes")
    settlements = (
        ledger.trades.select("trade_index")
        .join(
            market.settlements.select("trade_index", "price"),
            on="trade_index",
            how="left",
            validate="1:1",
            maintain_order="left",
        )["price"]
        .cast(pl.Float64)
        .to_numpy()
    )
    stocks = chain["underlying_price"].cast(pl.Float64).to_numpy()
    strikes, bid, ask, delta = (
        chain[name].cast(pl.Float64).to_numpy()
        for name in ("strike", "bid", "ask", "delta")
    )
    count = ledger.trades.height
    shape = (len(methods.pairs), count)
    first = np.full(shape, -1, dtype=np.int32)
    second = np.full(shape, -1, dtype=np.int32)
    spot = np.full(count, np.nan)
    return_std = (
        _previous_return_std(ledger, market.daily_closes)
        if "std30" in methods.first_methods
        else np.full(count, np.nan)
    )
    ends = np.searchsorted(chain["trade_index"].to_numpy(), np.arange(count + 1))
    sign = 1 if ledger.option_type.right == "call" else -1
    for index, (start, end) in enumerate(pairwise(ends)):
        if start == end:
            if rejections is not None:
                rejections["missing entry chain"] += 1
            continue
        if not (np.isfinite(settlements[index]) and settlements[index] > 0):
            if rejections is not None:
                rejections["missing or invalid settlement price"] += 1
            continue
        block = slice(start, end)
        available = stocks[block]
        valid_spot = available[np.isfinite(available) & (available > 0)]
        if not valid_spot.size:
            if rejections is not None:
                rejections["missing or invalid entry underlying price"] += 1
            continue
        spot[index] = valid_spot[0]
        a, b = methods.select(
            strikes[block], delta[block], spot[index], return_std[index], sign
        )
        valid = _valid_entries(
            a,
            b,
            strikes[block],
            bid[block],
            ask[block],
            ledger.option_type,
            filters,
            rejections,
        )
        first[valid, index] = a[valid] + start
        paired = valid & (b >= 0)
        second[paired, index] = b[paired] + start
    accepted = np.count_nonzero(first >= 0, axis=1)
    valid_pairs = (accepted > 0) & (
        (count - accepted) / count <= filters.max_invalid_fraction
    )
    return SelectedStrikes(
        methods.pairs, first, second, valid_pairs, chain, spot, settlements
    )
