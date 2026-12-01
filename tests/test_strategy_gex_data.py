"""Conditional bulk Oracle GEX loading and read-only SQL edge-case validation."""

from datetime import datetime, timedelta
from decimal import Decimal
import json
import os

import oracledb
import polars as pl
import pytest
from unittest.mock import MagicMock

from ifera.strategy_optimization import _data, _oracle_queries
from tests.test_strategy_optimization_data import (
    _engine,
    _market_rows,
    _strategy,
    isolated_daily_history,
    ledger,
)


def _gex_rows(data):
    rows = []
    for trade in data.trades.iter_rows(named=True):
        stamp = trade["opened"].replace(second=0, microsecond=0)
        rows.extend(
            [
                (
                    trade["symbol"],
                    stamp,
                    Decimal("4995"),
                    Decimal("1000000.25"),
                    Decimal("-2500000.50"),
                ),
                (trade["symbol"], stamp, Decimal("5000"), Decimal("0"), Decimal("0")),
            ]
        )
    return rows


def test_market_data_keeps_three_positional_fields_and_optional_gex():
    underlying, options, daily = (pl.DataFrame() for _ in range(3))
    market = _data.MarketData(underlying, options, daily)
    assert market.daily_history is daily
    assert market.gex is None
    gex = pl.DataFrame(schema=_data._GEX_SCHEMA)
    assert _data.MarketData(underlying, options, daily, gex).gex is gex


@pytest.mark.parametrize(
    "options",
    [
        {"load_gex": 1},
        {"gex_entry_only": 1},
        {"gex_strikes": 0},
        {"gex_strikes": -1},
        {"gex_strikes": True},
        {"gex_strikes": 1.5},
    ],
)
def test_invalid_gex_options_fail_before_connecting(options):
    engine = MagicMock()
    with pytest.raises(ValueError):
        _data.OracleMarketDataSource(engine, **options)
    engine.connect.assert_not_called()


def test_loader_without_gex_retains_two_queries_and_no_gex_frame(ledger):
    data = _strategy(ledger)
    engine, cursor, _ = _engine(*_market_rows(data))
    market = _data.OracleMarketDataSource(engine).load(data)
    assert market.gex is None
    assert len(cursor.executions) == 2


@pytest.mark.parametrize("trade_count", [1, 3, 300])
def test_gex_uses_one_extra_bulk_query_without_per_trade_roundtrips(
    ledger, trade_count
):
    data = _strategy(ledger, trade_count)
    engine, cursor, dbapi = _engine(*_market_rows(data), fetch_limit=5)
    cursor.rows[_oracle_queries.GEX_SQL] = list(reversed(_gex_rows(data)))

    market = _data.OracleMarketDataSource(engine, load_gex=True, gex_strikes=77).load(
        data, lookback_days=7
    )

    assert [call["statement"] for call in cursor.executions] == [
        _oracle_queries.UNDERLYING_SQL,
        _oracle_queries.OPTION_SQL,
        _oracle_queries.GEX_SQL,
    ]
    assert market.gex is not None
    assert market.gex.schema == _data._GEX_SCHEMA
    assert market.gex.height == 2 * trade_count
    assert market.gex["call_gex"].head(2).to_list() == [1000000.25, 0.0]
    assert market.gex["put_gex"].head(2).to_list() == [-2500000.50, 0.0]
    assert market.gex["datetime"][0].tzinfo is None
    assert cursor.closed
    assert dbapi.createlob.call_count == 3
    engine.connect.assert_called_once()
    payload = cursor.executions[2]
    assert len(payload["requests"]) == trade_count
    assert all(item["strikes"] == 77 for item in payload["requests"])
    assert all(item["start"][:10] == item["expiration"] for item in payload["requests"])
    assert payload["arraysize"] == 8192
    assert payload["prefetchrows"] == 8193
    assert "ALL_TAB_COLUMNS" not in payload["statement"].upper()
    assert "USER_SYNONYMS" not in payload["statement"].upper()
    if trade_count == 300:
        assert len(payload["payload"].encode()) > 32767


def test_gex_request_windows_use_floor_entry_original_close_and_zero_duration(ledger):
    data = _strategy(ledger)
    data.trades[0, "opened"] = datetime(2024, 1, 8, 13, 0, 45)
    data.trades[0, "closed"] = datetime(2024, 1, 8, 13, 0, 45)
    data.trades[1, "closed"] = data.trades[1, "opened"]

    requests = json.loads(_data._gex_requests(data, 25, False))

    assert len(requests) == data.trades.height
    assert requests[0] == {
        "symbol": "SPX",
        "expiration": "2024-01-08",
        "strikes": 25,
        "start": "2024-01-08T13:00:00.000000",
        "end": "2024-01-08T13:00:45.000000",
    }
    assert requests[1]["end"] == "2024-01-09T13:00:00.000001"


def test_entry_only_gex_loads_one_minute_without_changing_other_requests(ledger):
    data = _strategy(ledger)
    data.trades[0, "opened"] = datetime(2024, 1, 8, 13, 0, 45)
    engine, cursor, _ = _engine(*_market_rows(data))
    cursor.rows[_oracle_queries.GEX_SQL] = _gex_rows(data)
    expected_history, expected_options = _data._requests(data, 123)

    _data.OracleMarketDataSource(engine, load_gex=True, gex_entry_only=True).load(
        data, lookback_days=123
    )

    assert cursor.executions[0]["payload"] == expected_history
    assert cursor.executions[1]["payload"] == expected_options
    for request in cursor.executions[2]["requests"]:
        start = datetime.fromisoformat(request["start"])
        assert start.second == start.microsecond == 0
        assert datetime.fromisoformat(request["end"]) - start == timedelta(minutes=1)


def test_empty_and_nullable_gex_results_keep_schema_and_missing_values(ledger):
    data = _strategy(ledger)
    engine, cursor, _ = _engine(*_market_rows(data))
    cursor.rows[_oracle_queries.GEX_SQL] = []
    empty = _data.OracleMarketDataSource(engine, load_gex=True).load(data).gex
    assert empty is not None and empty.is_empty()
    assert empty.schema == _data._GEX_SCHEMA
    cursor.rows[_oracle_queries.GEX_SQL] = [
        ("SPX", datetime(2024, 1, 8, 13), 5000, None, -123.5)
    ]
    missing = _data.OracleMarketDataSource(engine, load_gex=True).load(data).gex
    assert missing is not None
    assert missing["call_gex"].to_list() == [None]
    assert missing["put_gex"].to_list() == [-123.5]


def test_gex_database_failure_still_closes_cursor_and_connection(ledger, monkeypatch):
    data = _strategy(ledger)
    engine, cursor, _ = _engine(*_market_rows(data))
    original = cursor.execute

    def execute(statement, parameters):
        if statement == _oracle_queries.GEX_SQL:
            raise RuntimeError("GEX query failed")
        original(statement, parameters)

    monkeypatch.setattr(cursor, "execute", execute)
    with pytest.raises(RuntimeError, match="GEX query failed"):
        _data.OracleMarketDataSource(engine, load_gex=True).load(data)
    assert cursor.closed
    engine.connect.return_value.__exit__.assert_called_once()


@pytest.mark.skipif(
    not os.getenv("IFERA_ORACLE_TEST_DSN"),
    reason="Requires explicit read-only Oracle test endpoint",
)
def test_static_gex_sql_on_read_only_oracle_synthetic_chain():
    """Shadow source tables with DUAL fixtures; execute the actual SQL without DDL."""
    stamp = "TIMESTAMP '2026-11-13 13:00:00'"
    expiry = "DATE '2026-11-13'"
    greeks = [
        (90, "C", "0.01"),
        (90, "P", "NULL"),
        (95, "C", "NULL"),
        (95, "P", "NULL"),
        (100, "C", "0.01"),
        (100, "P", "0.02"),
        (105, "C", "0.03"),
        (110, "C", "0.04"),
        (110, "P", "0.05"),
        (120, "C", "0.06"),
    ]
    gamma_rows = [
        f"SELECT 'SPXW', {stamp}, {expiry}, {strike}, '{right}', CAST({gamma} AS NUMBER), 100 FROM dual"
        for strike, right, gamma in greeks
    ]
    gamma_rows.append(
        f"SELECT 'SPXW', {stamp}, DATE '2026-11-14', 102, 'C', 999, 100 FROM dual"
    )
    interests = [
        (90, "C", 3),
        (95, "C", 0),
        (95, "P", 4),
        (100, "C", 2),
        (100, "P", 5),
        (105, "P", 7),
        (110, "C", 1),
        (110, "P", 2),
        (120, "C", 8),
    ]
    oi_rows = [
        f"SELECT 'SPXW', {expiry}, {expiry}, {strike}, '{right}', {interest} FROM dual"
        for strike, right, interest in interests
    ]
    oi_rows.append(
        f"SELECT 'SPXW', DATE '2026-11-12', {expiry}, 105, 'C', 999 FROM dual"
    )
    query = "WITH OPT_SYMBOL (symbol, underlying_symbol) AS (SELECT 'SPXW','SPX' FROM dual), " "TDO_GREEKS_ALL_1M_RAW (symbol,datetime,exp_date,strike,right,gamma,underlying_price) AS (" + " UNION ALL ".join(
        gamma_rows
    ) + "), TDO_OPEN_INTEREST_RAW (symbol,t_date,exp_date,strike,right,open_interest) AS (" + " UNION ALL ".join(
        oi_rows
    ) + "), " + _oracle_queries.GEX_SQL.removeprefix(
        "\nWITH "
    )
    payload = json.dumps(
        [
            {
                "symbol": "SPX",
                "expiration": "2026-11-13",
                "strikes": 1,
                "start": "2026-11-13T13:00:00.000000",
                "end": "2026-11-13T13:01:00.000000",
            }
        ]
    )
    with oracledb.connect(
        user=os.environ["IFERA_DB_USER"],
        password=os.environ["IFERA_DB_PASSWORD"],
        dsn=os.environ["IFERA_ORACLE_TEST_DSN"],
        tcp_connect_timeout=5,
    ) as connection:
        with connection.cursor() as cursor:
            request = connection.createlob(oracledb.DB_TYPE_CLOB)
            request.write(payload)
            cursor.execute(query, requests=request)
            rows = cursor.fetchall()
    assert [(row[2], row[3], row[4]) for row in rows] == [
        (95, 0, None),
        (100, 200, -1000),
        (105, 0, None),
    ]
