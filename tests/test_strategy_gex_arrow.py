"""GEX-only Arrow batches retain fixed schemas, row fallbacks, and resource lifetimes."""

from datetime import datetime
from decimal import Decimal
import gc

import oracledb
import polars as pl
import pytest

from ifera.strategy_optimization import _data, _oracle_queries
from tests.test_strategy_gex_data import _gex_rows
from tests.test_strategy_optimization_data import (
    _engine,
    _market_rows,
    _strategy,
    ledger,
)


class _Lob:
    def __init__(self):
        self.text = ""

    def write(self, text):
        self.text = text

    def close(self):
        raise AssertionError("An unopened temporary CLOB must not be closed")


class _Connection:
    def __init__(self):
        self.lob = _Lob()

    def createlob(self, kind):
        assert kind is oracledb.DB_TYPE_CLOB
        return self.lob


class _Batch:
    def __init__(self, frame):
        self.frame = frame

    def __arrow_c_stream__(self, requested_schema=None):
        return self.frame.__arrow_c_stream__(requested_schema)

    def num_rows(self):
        return self.frame.height


class _ArrowConnection(_Connection):
    def __init__(self, batches, fail=False):
        super().__init__()
        self.batches = batches
        self.fail = fail
        self.calls = []
        self.iterator_closed = False

    def fetch_df_batches(self, *, statement, parameters, size, fetch_decimals):
        self.calls.append((statement, parameters, size, fetch_decimals))
        try:
            yield from self.batches
            if self.fail:
                raise RuntimeError("fetch failed")
        finally:
            self.iterator_closed = True


class _RowCursor:
    def __init__(self, rows=()):
        self.rows = list(rows)
        self.calls = []
        self.fetches = 0

    def execute(self, query, parameters):
        self.calls.append((query, parameters))

    def fetchmany(self, size):
        assert size == 8192
        self.fetches += 1
        rows, self.rows = self.rows, []
        return rows


def _frame():
    return pl.DataFrame(
        {
            "SYMBOL": ["SPX", "SPX"],
            "DATETIME": [datetime(2026, 11, 13, 13, 1, 0, 123456), None],
            "STRIKE": [5000, 5010],
            "CALL_GEX": pl.Series(
                [Decimal("1234567890.0012345678"), None], dtype=pl.Decimal(25, 10)
            ),
            "PUT_GEX": [-123.5, None],
        }
    )


def test_gex_multiple_batches_match_rows_and_keep_large_clob_and_buffers_alive():
    frame = _frame()
    connection = _ArrowConnection([_Batch(frame.head(1)), _Batch(frame.tail(1))])
    cursor = _RowCursor()
    request = '{"padding":"' + "x" * 40000 + '"}'
    actual = _data._fetch_frame(
        connection,
        cursor,
        _oracle_queries.GEX_SQL,
        request,
        _data._GEX_SCHEMA,
        use_arrow=True,
    )
    expected = pl.DataFrame(
        frame.rows(), schema=_data._GEX_SCHEMA, orient="row", strict=False
    )
    connection.batches.clear()
    gc.collect()
    assert actual.equals(expected)
    assert actual.schema == _data._GEX_SCHEMA
    assert connection.lob.text == request
    assert connection.calls == [
        (_oracle_queries.GEX_SQL, {"requests": connection.lob}, 8192, False)
    ]
    assert connection.iterator_closed
    assert cursor.calls == []
    assert cursor.fetches == 0


@pytest.mark.parametrize("empty_batch", [False, True])
def test_empty_arrow_gex_retains_all_canonical_types(empty_batch):
    batches = [_Batch(_frame().head(0))] if empty_batch else []
    connection = _ArrowConnection(batches)
    result = _data._fetch_frame(
        connection,
        _RowCursor(),
        _oracle_queries.GEX_SQL,
        "[]",
        _data._GEX_SCHEMA,
        use_arrow=True,
    )
    assert result.is_empty()
    assert result.schema == _data._GEX_SCHEMA
    assert connection.iterator_closed


@pytest.mark.parametrize("failure", ["fetch", "width", "conversion"])
def test_arrow_failures_close_iterator_and_never_return_partial_rows(failure):
    if failure == "width":
        batch = _Batch(_frame().select("SYMBOL"))
        error, message = ValueError, "column count"
    elif failure == "conversion":
        batch = object()
        error, message = TypeError, "DataFrame"
    else:
        batch = _Batch(_frame())
        error, message = RuntimeError, "fetch failed"
    connection = _ArrowConnection([batch], fail=failure == "fetch")
    with pytest.raises(error, match=message):
        _data._fetch_frame(
            connection,
            _RowCursor(),
            _oracle_queries.GEX_SQL,
            "[]",
            _data._GEX_SCHEMA,
            use_arrow=True,
        )
    assert connection.iterator_closed


def test_arrow_importer_preserves_large_integer_and_microsecond_values():
    frame = pl.DataFrame(
        {
            "ID": [9007199254740993, -42],
            "TS": [datetime(2026, 11, 13, 13, 1, 0, 123456), None],
            "NULL": [None, None],
        }
    )
    schema = pl.Schema(
        {"identity": pl.Int64, "stamp": pl.Datetime("us"), "missing": pl.Float64}
    )
    result = _data._arrow_frame(iter([_Batch(frame)]), schema)
    assert result.schema == schema
    assert result["identity"].to_list() == [9007199254740993, -42]
    assert result["stamp"].to_list() == frame["TS"].to_list()
    assert result["missing"].null_count() == 2


@pytest.mark.parametrize("noncallable", [False, True])
def test_gex_without_an_arrow_capability_retains_the_existing_row_contract(noncallable):
    connection = _Connection()
    if noncallable:
        connection.fetch_df_batches = None
    cursor = _RowCursor([("SPX", None, 5000.0, 123.0, None)])
    actual = _data._fetch_frame(
        connection,
        cursor,
        _oracle_queries.GEX_SQL,
        "[]",
        _data._GEX_SCHEMA,
        use_arrow=True,
    )
    assert actual.equals(
        pl.DataFrame(
            [("SPX", None, 5000.0, 123.0, None)],
            schema=_data._GEX_SCHEMA,
            orient="row",
        )
    )
    assert cursor.calls == [(_oracle_queries.GEX_SQL, {"requests": connection.lob})]
    assert cursor.fetches == 2


@pytest.mark.parametrize(
    "query,schema",
    [
        (_oracle_queries.UNDERLYING_SQL, _data._UNDERLYING_SCHEMA),
        (_oracle_queries.OPTION_SQL, _data._OPTION_SCHEMA),
        ("custom SQL", _data._GEX_SCHEMA),
        (_oracle_queries.GEX_SQL, _data._UNDERLYING_SCHEMA),
    ],
)
def test_arrow_is_exclusive_to_the_static_gex_query_and_schema(query, schema):
    connection = _ArrowConnection([])
    cursor = _RowCursor()
    result = _data._fetch_frame(connection, cursor, query, "[]", schema, use_arrow=True)
    assert result.schema == schema
    assert cursor.calls == [(query, {"requests": connection.lob})]
    assert cursor.fetches == 1
    assert connection.calls == []


@pytest.mark.parametrize("failure", [False, True])
def test_owned_market_source_uses_only_one_arrow_query_and_closes_resources(
    ledger, monkeypatch, failure
):
    data = _strategy(ledger)
    engine, cursor, native = _engine(*_market_rows(data))
    frame = pl.DataFrame(_gex_rows(data), schema=_data._GEX_SCHEMA, orient="row")
    arrow = _ArrowConnection([_Batch(frame)], fail=failure)
    native.fetch_df_batches = arrow.fetch_df_batches
    monkeypatch.setattr(_data.settings, "IFERA_DB_USER", "user")
    monkeypatch.setattr(_data.settings, "IFERA_DB_PASSWORD", "password")
    monkeypatch.setattr(_data.settings, "IFERA_DSN", "IFERA1")
    monkeypatch.setattr(_data, "create_engine", lambda *_args, **_kwargs: engine)
    source = _data.OracleMarketDataSource(load_gex=True, fill_daily_history=False)
    if failure:
        with pytest.raises(RuntimeError, match="fetch failed"):
            source.load(data)
    else:
        market = source.load(data)
        assert market.gex.equals(frame.sort("symbol", "datetime", "strike"))
    assert [call["statement"] for call in cursor.executions] == [
        _oracle_queries.UNDERLYING_SQL,
        _oracle_queries.OPTION_SQL,
    ]
    assert len(arrow.calls) == 1
    assert arrow.calls[0][0] == _oracle_queries.GEX_SQL
    assert arrow.iterator_closed
    assert cursor.closed
    engine.connect.return_value.__exit__.assert_called_once()


def test_external_engine_gex_keeps_its_row_output_handler_result(ledger):
    data = _strategy(ledger)
    engine, cursor, native = _engine(*_market_rows(data))
    frame = pl.DataFrame(_gex_rows(data), schema=_data._GEX_SCHEMA, orient="row")
    transformed = frame.with_columns(pl.col("call_gex") * 2)
    cursor.rows[_oracle_queries.GEX_SQL] = transformed.rows()
    arrow = _ArrowConnection([_Batch(frame)])
    native.fetch_df_batches = arrow.fetch_df_batches
    with _data.OracleMarketDataSource(
        engine, load_gex=True, fill_daily_history=False
    ) as source:
        market = source.load(data)
    assert market.gex.equals(transformed.sort("symbol", "datetime", "strike"))
    assert [call["statement"] for call in cursor.executions] == [
        _oracle_queries.UNDERLYING_SQL,
        _oracle_queries.OPTION_SQL,
        _oracle_queries.GEX_SQL,
    ]
    assert arrow.calls == []
    assert cursor.closed
    engine.dispose.assert_not_called()
