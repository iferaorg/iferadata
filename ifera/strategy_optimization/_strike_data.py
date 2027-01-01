"""Load 0DTE chain snapshots and minute paths for selected option contracts."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
import json
from typing import Any, Protocol

import polars as pl
from sqlalchemy.engine import Engine

from ._daily_history import _required_sessions
from ._data import (
    _UNDERLYING_SCHEMA,
    _configured_oracle_engine,
    _fetch_frame,
    _oracle_cursor,
)
from ._yahoo_history import fetch_daily_history

_STD30_CLOSE_COUNT = 31

_ENTRY_SCHEMA = pl.Schema(
    {
        "trade_index": pl.Int64,
        "strike": pl.Float64,
        "bid": pl.Float64,
        "ask": pl.Float64,
        "delta": pl.Float64,
        "underlying_price": pl.Float64,
    }
)
_PATH_SCHEMA = pl.Schema(
    {
        "trade_index": pl.Int64,
        "datetime": pl.Datetime("us"),
        "strike": pl.Float64,
        "bid": pl.Float64,
        "ask": pl.Float64,
        "underlying_price": pl.Float64,
    }
)
_CLOSE_SCHEMA = pl.Schema({"symbol": pl.String, "date": pl.Date, "close": pl.Float64})
_SETTLEMENT_SCHEMA = pl.Schema({"trade_index": pl.Int64, "price": pl.Float64})

_ENTRY_SQL = """
WITH requests AS (
    SELECT j.*
    FROM JSON_TABLE(:requests, '$[*]' COLUMNS (
        trade_index NUMBER PATH '$.trade_index' ERROR ON ERROR,
        symbol VARCHAR2(10) PATH '$.symbol' ERROR ON ERROR,
        option_right VARCHAR2(1) PATH '$.right' ERROR ON ERROR,
        expiration DATE PATH '$.expiration' ERROR ON ERROR,
        stamp TIMESTAMP PATH '$.stamp' ERROR ON ERROR
    )) j
)
SELECT /*+ LEADING(r s g) USE_NL(s g) INDEX(g TDO_GREEKS_ALL_1M_RAW_PK) */
       r.trade_index, g.strike, g.bid, g.ask, g.delta, g.underlying_price
FROM requests r
JOIN OPT_SYMBOL s ON s.underlying_symbol = r.symbol
JOIN TDO_GREEKS_ALL_1M_RAW g ON g.symbol = s.symbol
                         AND g.datetime = r.stamp
                         AND g.exp_date = r.expiration
                         AND g.right = r.option_right
ORDER BY r.trade_index, g.strike
"""

_PATH_SQL = """
WITH requests AS (
    SELECT j.*
    FROM JSON_TABLE(:requests, '$[*]' COLUMNS (
        trade_index NUMBER PATH '$.trade_index' ERROR ON ERROR,
        symbol VARCHAR2(10) PATH '$.symbol' ERROR ON ERROR,
        option_right VARCHAR2(1) PATH '$.right' ERROR ON ERROR,
        expiration DATE PATH '$.expiration' ERROR ON ERROR,
        strike NUMBER PATH '$.strike' ERROR ON ERROR,
        stamp TIMESTAMP PATH '$.stamp' ERROR ON ERROR,
        minutes NUMBER PATH '$.minutes' ERROR ON ERROR
    )) j
), minute_offsets AS (
    SELECT LEVEL - 1 AS minute_offset
    FROM dual
    CONNECT BY LEVEL <= 389
), requested_minutes AS (
    SELECT r.trade_index, s.symbol AS option_symbol, r.option_right,
           r.expiration, r.strike,
           r.stamp + NUMTODSINTERVAL(n.minute_offset, 'MINUTE') AS stamp
    FROM requests r
    JOIN OPT_SYMBOL s ON s.underlying_symbol = r.symbol
    JOIN minute_offsets n ON n.minute_offset < r.minutes
)
SELECT /*+ LEADING(r) USE_NL(g) INDEX(g TDO_GREEKS_ALL_1M_RAW_PK) */
       r.trade_index, g.datetime, g.strike, g.bid, g.ask, g.underlying_price
FROM requested_minutes r
JOIN TDO_GREEKS_ALL_1M_RAW g ON g.symbol = r.option_symbol
                         AND g.datetime = r.stamp
                         AND g.exp_date = r.expiration
                         AND g.strike = r.strike
                         AND g.right = r.option_right
ORDER BY r.trade_index, g.strike, g.datetime
"""

_CLOSE_SQL = """
WITH requests AS (
    SELECT j.*
    FROM JSON_TABLE(:requests, '$[*]' COLUMNS (
        symbol VARCHAR2(10) PATH '$.symbol' ERROR ON ERROR,
        stamp TIMESTAMP PATH '$.stamp' ERROR ON ERROR
    )) j
)
SELECT r.symbol, r.stamp,
       (SELECT /*+ NO_UNNEST LEADING(s g) USE_NL(g) INDEX(g TDO_GREEKS_ALL_1M_RAW_PK) */
               g.underlying_price
        FROM OPT_SYMBOL s
        JOIN TDO_GREEKS_ALL_1M_RAW g ON g.symbol = s.symbol
                                    AND g.datetime = r.stamp
        WHERE s.underlying_symbol = r.symbol
          AND g.underlying_price > 0
          AND ROWNUM = 1) AS price
FROM requests r
ORDER BY r.symbol, r.stamp
"""


@dataclass(frozen=True)
class StrikeEntryMarket:
    """Entry chains, exact 16:00 settlement spots, and prior daily closes.

    Chain rows identify a contract by (trade_index, strike), with bid, ask,
    delta, and underlying_price. Settlement rows have trade_index and price.
    Daily history has symbol, date, and close, all in nominal price units.
    Timestamps and session dates refer to New York market time.
    """

    chain: pl.DataFrame
    settlements: pl.DataFrame
    daily_closes: pl.DataFrame


class StrikeMarketDataSource(Protocol):
    """Provide two-stage market data for a strike selection grid."""

    def load_entries(
        self, trades: pl.DataFrame, *, needs_daily_closes: bool
    ) -> StrikeEntryMarket:
        """Load entry chains and settlement data for each trade row."""
        ...

    def load_paths(self, contracts: pl.DataFrame) -> pl.DataFrame:
        """Return trade_index, datetime, strike, bid and ask for selected contracts.

        Moneyness stops also require underlying_price at the same minute.
        """
        ...


def _contract_requests(rows: pl.DataFrame, *, paths: bool) -> str:
    """Encode same-expiry chain or contract windows as one bound JSON array."""
    columns = ["trade_index", "opened", "symbol", "right"]
    if paths:
        columns.append("strike")
    requests = []
    for row in rows.select(columns).unique(maintain_order=True).iter_rows(named=True):
        opened = row["opened"]
        stamp = opened.replace(second=0, microsecond=0)
        request = {
            "trade_index": row["trade_index"],
            "symbol": row["symbol"],
            "right": row["right"][0].upper(),
            "expiration": opened.date().isoformat(),
        }
        if paths:
            stamp += timedelta(minutes=1)
            close = datetime.combine(opened.date(), time(16))
            minutes = (close - stamp) // timedelta(minutes=1)
            if minutes <= 0:
                continue
            request.update(strike=row["strike"], minutes=minutes)
        request["stamp"] = stamp.isoformat(timespec="microseconds")
        requests.append(request)
    return json.dumps(requests, allow_nan=False, separators=(",", ":"))


def _history_stamps(trades: pl.DataFrame) -> pl.DataFrame:
    """Request the union of the 31 completed sessions needed for each entry."""
    stamps = []
    trade_dates = (
        trades.select("symbol", pl.col("opened").dt.date().alias("date"))
        .unique()
        .sort("symbol", "date")
    )
    for (symbol,), group in trade_dates.partition_by("symbol", as_dict=True).items():
        trade_days = group["date"].to_list()
        calendar = _required_sessions(
            trade_days[0] - timedelta(days=90), trade_days[-1] - timedelta(days=1)
        )
        dates = calendar["date"].to_list()
        prior_sessions: set[int] = set()
        for trade_day in trade_days:
            end = bisect_left(dates, trade_day)
            if end < _STD30_CLOSE_COUNT:
                raise ValueError(
                    f"Fewer than {_STD30_CLOSE_COUNT} prior market sessions "
                    f"for {symbol} on {trade_day}"
                )
            prior_sessions.update(range(end - _STD30_CLOSE_COUNT, end))
        stamps.extend(
            (
                symbol,
                datetime.combine(dates[index], time(9, 30))
                + timedelta(minutes=calendar["expected_minutes"][index]),
            )
            for index in sorted(prior_sessions)
        )
    return pl.DataFrame(
        stamps,
        schema={"symbol": pl.String, "datetime": pl.Datetime("us")},
        orient="row",
    )


def _close_requests(stamps: pl.DataFrame) -> str:
    """Bind each distinct symbol and closing minute once."""
    requests = [
        {"symbol": symbol, "stamp": stamp.isoformat(timespec="microseconds")}
        for symbol, stamp in stamps.unique(maintain_order=True).iter_rows()
    ]
    return json.dumps(requests, allow_nan=False, separators=(",", ":"))


def _historical_closes(
    expected: pl.DataFrame, prices: pl.DataFrame, fill_daily_history: bool
) -> pl.DataFrame:
    """Keep Oracle close snapshots and fill missing prior sessions from daily bars."""
    history = (
        expected.join(prices, on=["symbol", "datetime"], how="left", validate="1:1")
        .select("symbol", pl.col("datetime").dt.date().alias("date"), "price")
        .rename({"price": "close"})
    )
    valid = (
        pl.col("close").is_not_null()
        & pl.col("close").is_finite()
        & (pl.col("close") > 0)
    )
    if not fill_daily_history:
        # Keep gaps in the lookback window when no replacement is requested.
        return history.with_columns(
            pl.when(valid).then(pl.col("close")).alias("close")
        ).sort("symbol", "date")
    replacements = [history.filter(valid)]
    for (symbol,), missing in (
        history.filter(~valid.fill_null(False))
        .partition_by("symbol", as_dict=True)
        .items()
    ):
        dates: list[date] = missing["date"].to_list()
        replacements.append(
            fetch_daily_history(symbol, dates)
            .filter(pl.col("date").is_in(dates))
            .select(pl.lit(symbol).alias("symbol"), "date", "close")
        )
    return pl.concat(replacements).sort("symbol", "date")


class OracleStrikeMarketDataSource:
    """Load strike selection data with Oracle batch queries.

    Supply a SQLAlchemy engine or configure the existing IFERA database settings.
    The default fills missing prior-session closes from nominal daily history.
    Expiration settlement always uses the exact 16:00 underlying observation.
    """

    def __init__(
        self, engine: Engine | None = None, *, fill_daily_history: bool = True
    ) -> None:
        if not isinstance(fill_daily_history, bool):
            raise ValueError("fill_daily_history must be Boolean")
        self._owns_engine = engine is None
        self.engine = _configured_oracle_engine() if engine is None else engine
        self._fill_daily_history = fill_daily_history

    def __enter__(self) -> OracleStrikeMarketDataSource:
        return self

    def __exit__(self, *_exception: Any) -> None:
        self.close()

    def close(self) -> None:
        """Dispose only an engine created and owned by this source."""
        if self._owns_engine:
            self.engine.dispose()

    def load_entries(
        self, trades: pl.DataFrame, *, needs_daily_closes: bool
    ) -> StrikeEntryMarket:
        """Load requested entry chain snapshots and relevant closing prices."""
        if trades.is_empty():
            return StrikeEntryMarket(
                pl.DataFrame(schema=_ENTRY_SCHEMA),
                pl.DataFrame(schema=_SETTLEMENT_SCHEMA),
                pl.DataFrame(schema=_CLOSE_SCHEMA),
            )
        close_stamps = trades.select(
            "trade_index",
            "symbol",
            (pl.col("opened").dt.truncate("1d") + pl.duration(hours=16))
            .cast(pl.Datetime("us"))
            .alias("datetime"),
        )
        history_stamps = (
            _history_stamps(trades) if needs_daily_closes else close_stamps.head(0)
        ).select("symbol", "datetime")
        close_requests = pl.concat(
            (close_stamps.select("symbol", "datetime"), history_stamps)
        )
        with _oracle_cursor(self.engine) as (connection, cursor):
            chain = _fetch_frame(
                connection,
                cursor,
                _ENTRY_SQL,
                _contract_requests(trades, paths=False),
                _ENTRY_SCHEMA,
            )
            prices = _fetch_frame(
                connection,
                cursor,
                _CLOSE_SQL,
                _close_requests(close_requests),
                _UNDERLYING_SCHEMA,
            )
        settlements = close_stamps.join(
            prices,
            on=["symbol", "datetime"],
            how="left",
            validate="m:1",
            maintain_order="left",
        ).select("trade_index", "price")
        daily_closes = _historical_closes(
            history_stamps, prices, self._fill_daily_history
        )
        return StrikeEntryMarket(chain, settlements, daily_closes)

    def load_paths(self, contracts: pl.DataFrame) -> pl.DataFrame:
        """Load prices only after entry and strictly before the 16:00 close."""
        requests = _contract_requests(contracts, paths=True)
        if requests == "[]":
            return pl.DataFrame(schema=_PATH_SCHEMA)
        with _oracle_cursor(self.engine) as (connection, cursor):
            return _fetch_frame(connection, cursor, _PATH_SQL, requests, _PATH_SCHEMA)
