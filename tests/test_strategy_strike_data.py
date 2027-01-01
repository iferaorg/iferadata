"""Read-only batched Oracle strike data and close-history boundaries."""

from datetime import date, datetime, time, timedelta
from decimal import Decimal
import os
from unittest.mock import MagicMock

from polars.testing import assert_frame_equal
import polars as pl
import pytest

from ifera.strategy_optimization import _strike_data
from ifera.strategy_optimization._strike_data import OracleStrikeMarketDataSource
from tests.test_strategy_optimization_data import _engine


def _trades(*opened, symbol="SPX", right="put"):
    return pl.DataFrame(
        {
            "trade_index": list(range(len(opened))),
            "opened": list(opened),
            "symbol": [symbol] * len(opened),
            "right": [right] * len(opened),
        },
        schema={
            "trade_index": pl.Int64,
            "opened": pl.Datetime("us"),
            "symbol": pl.String,
            "right": pl.String,
        },
    )


@pytest.mark.parametrize("count", [1, 300])
def test_source_batches_entry_chains_and_exact_settlements(count, monkeypatch):
    opened = datetime(2024, 7, 5, 9, 30, 31, 2345)
    trades = _trades(*(opened + timedelta(days=day) for day in range(count)))
    engine, cursor, dbapi = _engine([], [], fetch_limit=2)
    cursor.rows[_strike_data._ENTRY_SQL] = [
        (index, Decimal("4975"), Decimal("1.3"), Decimal("1.5"), -0.2, 5030.0)
        for index in range(count)
    ]
    cursor.rows[_strike_data._CLOSE_SQL] = [
        ("SPX", datetime.combine(opened.date(), time(16)), 5031.0)
    ]
    fallback = MagicMock(side_effect=AssertionError("unused daily fallback"))
    monkeypatch.setattr(_strike_data, "fetch_daily_history", fallback)

    with OracleStrikeMarketDataSource(engine) as source:
        output = source.load_entries(trades, needs_daily_closes=False)

    assert output.chain.schema == _strike_data._ENTRY_SCHEMA
    assert output.chain.height == count
    assert output.chain["bid"].to_list() == [1.3] * count
    assert output.settlements["price"].to_list() == [5031.0] + [None] * (count - 1)
    assert output.daily_closes.is_empty()
    fallback.assert_not_called()
    engine.connect.assert_called_once()
    engine.dispose.assert_not_called()
    assert cursor.closed
    assert dbapi.createlob.call_count == 2
    assert [record["statement"] for record in cursor.executions] == [
        _strike_data._ENTRY_SQL,
        _strike_data._CLOSE_SQL,
    ]
    assert cursor.executions[0]["requests"][0] == {
        "trade_index": 0,
        "symbol": "SPX",
        "right": "P",
        "expiration": "2024-07-05",
        "stamp": "2024-07-05T09:30:00.000000",
    }
    assert cursor.executions[1]["requests"][0] == {
        "symbol": "SPX",
        "stamp": "2024-07-05T16:00:00.000000",
    }
    for call in cursor.executions:
        assert len(call["requests"]) == count
    if count == 300:
        assert len(cursor.executions[0]["payload"].encode()) > 32767


def test_prior_close_requests_use_nyse_early_close_and_union_of_31_close_windows(
    monkeypatch,
):
    friday = datetime(2024, 7, 5, 10, 1, 5)
    monday = datetime(2024, 7, 8, 13)
    trades = _trades(friday, monday).reverse()
    history = _strike_data._history_stamps(trades)
    early_close = datetime(2024, 7, 3, 13)
    assert history.height == 32
    assert history["datetime"][0] == datetime(2024, 5, 20, 16)
    assert history["datetime"].tail(2).to_list() == [
        early_close,
        datetime(2024, 7, 5, 16),
    ]
    assert (
        history["datetime"]
        .dt.date()
        .filter(history["datetime"].dt.date() == date(2024, 7, 4))
        .is_empty()
    )

    engine, cursor, _ = _engine([], [])
    cursor.rows[_strike_data._ENTRY_SQL] = []
    cursor.rows[_strike_data._CLOSE_SQL] = [
        (symbol, stamp, 5035.0)
        for symbol, stamp in history.iter_rows()
        if stamp != early_close
    ]
    fallback = MagicMock(
        return_value=pl.DataFrame({"date": [early_close.date()], "close": [4991.0]})
    )
    monkeypatch.setattr(_strike_data, "fetch_daily_history", fallback)

    output = OracleStrikeMarketDataSource(engine).load_entries(
        trades, needs_daily_closes=True
    )

    assert output.settlements.sort("trade_index")["price"].to_list() == [5035.0, None]
    assert output.daily_closes.height == 32
    assert output.daily_closes["close"].tail(2).to_list() == [4991.0, 5035.0]
    fallback.assert_called_once_with("SPX", [early_close.date()])
    requested = cursor.executions[1]["requests"]
    assert (
        len(requested) == 33
    )  # Friday close is needed for both settlement and history.
    assert {"symbol": "SPX", "stamp": "2024-07-03T13:00:00.000000"} in requested
    assert {"symbol": "SPX", "stamp": "2024-07-08T16:00:00.000000"} in requested


def test_paths_deduplicate_contracts_and_exclude_entry_and_expiration():
    left = datetime(2024, 7, 5, 9, 30, 0, 1)
    right = datetime(2024, 7, 8, 15, 59, 59)
    contracts = _trades(left, right, right="call").with_columns(
        pl.Series("strike", [5000.0, 5005.0])
    )
    contracts = pl.concat((contracts, contracts.head(1)))
    engine, cursor, _ = _engine([], [])
    cursor.rows[_strike_data._PATH_SQL] = [
        (0, left.replace(minute=31, microsecond=0), 5000.0, 0.0, 0.05, 4999.5),
        (0, left.replace(hour=15, minute=59, microsecond=0), 5000.0, None, None, None),
    ]
    source = OracleStrikeMarketDataSource(engine)

    paths = source.load_paths(contracts)

    assert paths.schema == _strike_data._PATH_SCHEMA
    assert paths["bid"].to_list() == [0.0, None]
    assert paths["underlying_price"].to_list() == [4999.5, None]
    assert "g.underlying_price" in cursor.executions[0]["statement"]
    assert len(cursor.executions) == 1
    assert cursor.executions[0]["requests"] == [
        {
            "trade_index": 0,
            "symbol": "SPX",
            "right": "C",
            "expiration": "2024-07-05",
            "strike": 5000.0,
            "minutes": 389,
            "stamp": "2024-07-05T09:31:00.000000",
        }
    ]
    assert cursor.closed
    assert_frame_equal(
        source.load_paths(contracts.filter(pl.col("trade_index") == 1)), paths.clear()
    )
    engine.connect.assert_called_once()


def test_loader_database_error_closes_cursor_and_owned_engine(monkeypatch):
    engine, cursor, _ = _engine([], [])
    monkeypatch.setattr(
        cursor, "execute", MagicMock(side_effect=RuntimeError("query failed"))
    )
    monkeypatch.setattr(_strike_data, "_configured_oracle_engine", lambda: engine)
    with pytest.raises(RuntimeError, match="query failed"):
        with OracleStrikeMarketDataSource() as source:
            source.load_entries(
                _trades(datetime(2024, 7, 5, 13)), needs_daily_closes=False
            )
    assert cursor.closed
    engine.dispose.assert_called_once()


def test_missing_dates_stay_in_the_lookback_when_fallback_is_disabled():
    previous = datetime(2024, 7, 3, 13)
    missing = datetime(2024, 7, 5, 16)
    recent = datetime(2024, 7, 8, 16)
    expected = pl.DataFrame(
        {"symbol": ["SPX"] * 3, "datetime": [previous, missing, recent]}
    )
    prices = pl.DataFrame(
        {
            "symbol": ["SPX"] * 2,
            "datetime": [previous, recent],
            "price": [5040.0, 5045.0],
        }
    )

    closes = _strike_data._historical_closes(expected, prices, False)

    assert closes["date"].to_list() == [
        stamp.date() for stamp in (previous, missing, recent)
    ]
    assert closes["close"].to_list() == [5040.0, None, 5045.0]


def test_history_is_never_requested_for_empty_trade_set():
    engine = MagicMock()
    output = OracleStrikeMarketDataSource(engine).load_entries(
        _trades(), needs_daily_closes=True
    )
    assert output.chain.is_empty()
    assert output.settlements.is_empty()
    assert output.daily_closes.is_empty()
    engine.connect.assert_not_called()


@pytest.mark.skipif(
    not os.getenv("IFERA_ORACLE_TEST_DSN"), reason="requires live Oracle"
)
def test_live_oracle_fetches_0dte_chain_and_exact_session_close(monkeypatch):
    """Verify static SQL against one local, read-only development session."""
    from ifera.settings import settings

    monkeypatch.setattr(settings, "IFERA_DSN", os.environ["IFERA_ORACLE_TEST_DSN"])
    monkeypatch.setattr(settings, "IFERA_DB_USER", os.environ["IFERA_DB_USER"])
    monkeypatch.setattr(settings, "IFERA_DB_PASSWORD", os.environ["IFERA_DB_PASSWORD"])
    opened = datetime(2026, 11, 12, 13)
    trades = _trades(opened)
    with OracleStrikeMarketDataSource(fill_daily_history=False) as source:
        market = source.load_entries(trades, needs_daily_closes=False)
        assert market.chain.height > 40
        assert market.settlements["price"][0] > 0
        strike = (
            market.chain.filter(pl.col("delta").is_finite())
            .sort((pl.col("delta") + 0.3).abs())["strike"]
            .first()
        )
        paths = source.load_paths(trades.with_columns(pl.lit(strike).alias("strike")))

    assert paths.height > 0
    assert (paths["underlying_price"] > 0).any()
    assert paths["strike"].unique().to_list() == [strike]
    assert paths["datetime"].min() > opened
    assert paths["datetime"].max() < opened.replace(hour=16)
