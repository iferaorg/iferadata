"""Preparation benchmarks stop safely and preserve reusable reference inputs."""

from dataclasses import replace
from contextlib import ExitStack
from datetime import date
import json

import polars as pl
import pytest

from benchmarks import benchmark_strategy_preparation as benchmark
from ifera.strategy_optimization import optimizer
from ifera.strategy_optimization._data import MarketData
from ifera.strategy_optimization._date_window import select_strategy_dates
from ifera.strategy_optimization._features import FeatureSpec
from ifera.strategy_optimization._preparation import prepare_strategy
from tests.test_strategy_optimization import strategy_market


def _prepared(strategy_market):
    data, market = strategy_market
    features = (FeatureSpec("clock", "continuous", "any", "time", 0, 86400),)
    return prepare_strategy(data, market, features, "combined")


def test_timing_wrapper_preserves_results_and_counts_failed_calls():
    timing = benchmark.Timings()

    def function(value):
        if value < 0:
            raise ValueError("negative")
        return value * 2

    measured = timing.wrap("stage", function)
    assert measured(3) == 6
    with pytest.raises(ValueError, match="negative"):
        measured(-1)
    assert timing.stages["stage"]["calls"] == 2
    assert timing.stages["stage"]["seconds"] >= 0


def test_market_cache_roundtrip_preserves_optional_frames(strategy_market, tmp_path):
    _, market = strategy_market
    benchmark.save_market_cache(market, tmp_path)
    restored = benchmark.load_market_cache(tmp_path)
    assert restored.underlying.equals(market.underlying)
    assert restored.options.equals(market.options)
    assert restored.daily_history is None
    assert restored.gex is None
    populated = replace(market, daily_history=pl.DataFrame(), gex=pl.DataFrame())
    benchmark.save_market_cache(populated, tmp_path)
    restored = benchmark.load_market_cache(tmp_path)
    assert restored.daily_history is not None and restored.daily_history.is_empty()
    assert restored.gex is not None and restored.gex.is_empty()


def test_cached_source_remaps_option_indices_when_selecting_a_smaller_date_window(
    strategy_market,
):
    data, market = strategy_market
    selected = select_strategy_dates(data, date(2024, 1, 10), date(2024, 1, 10))
    actual = benchmark._CachedSource(market).load(selected)
    expected = market.options.filter(pl.col("trade_index") == 1).with_columns(
        pl.lit(0, dtype=pl.Int64).alias("trade_index")
    )
    assert actual.options.equals(expected)
    assert market.options["trade_index"].unique().sort().to_list() == [0, 1]


def test_indicator_timer_forwards_optional_context_keyword(monkeypatch):
    sentinel = object()

    def original(_observations, _history, _spec, *, context):
        return context

    monkeypatch.setattr(benchmark._features, "indicator_feature", original)
    timings = benchmark.Timings()
    feature = FeatureSpec("rsi", "continuous", "any", "rsi")
    with ExitStack() as stack:
        benchmark._instrument(stack, timings)
        actual = benchmark._features.indicator_feature(
            None, None, feature, context=sentinel
        )
    assert actual is sentinel
    assert timings.stages["features.indicator.rsi"]["calls"] == 1


def test_fetch_timer_forwards_owned_arrow_keyword_and_records_batches():
    from tests.test_strategy_gex_arrow import (
        _ArrowConnection,
        _Batch,
        _RowCursor,
        _frame,
    )

    frame = _frame()
    connection = _ArrowConnection([_Batch(frame.head(1)), _Batch(frame.tail(1))])
    timings = benchmark.Timings()
    with ExitStack() as stack:
        benchmark._instrument(stack, timings)
        result = benchmark._data._fetch_frame(
            connection,
            _RowCursor(),
            benchmark._data.GEX_SQL,
            "[]",
            benchmark._data._GEX_SCHEMA,
            use_arrow=True,
        )
    assert result.height == 2
    assert timings.rows == {"oracle.gex": 2}
    assert timings.stages["oracle.gex.execute"]["calls"] == 1
    assert timings.stages["oracle.gex.fetch"]["calls"] == 2
    assert timings.stages["oracle.gex.total"]["calls"] == 1
    assert connection.iterator_closed


def test_fetch_timer_preserves_row_fallback_when_arrow_api_is_unavailable():
    from tests.test_strategy_gex_arrow import _Connection, _RowCursor

    timings = benchmark.Timings()
    with ExitStack() as stack:
        benchmark._instrument(stack, timings)
        result = benchmark._data._fetch_frame(
            _Connection(),
            _RowCursor([("SPX", None, 5000.0, 123.0, None)]),
            benchmark._data.GEX_SQL,
            "[]",
            benchmark._data._GEX_SCHEMA,
            use_arrow=True,
        )
    assert result.height == 1
    assert timings.rows == {"oracle.gex": 1}
    assert timings.stages["oracle.gex.execute"]["calls"] == 1
    assert timings.stages["oracle.gex.fetch"]["calls"] == 2


@pytest.mark.parametrize("failure", [False, True])
def test_arrow_timer_closes_native_iterator_on_partial_or_failed_consumption(failure):
    from tests.test_strategy_gex_arrow import _ArrowConnection, _Batch, _frame

    connection = _ArrowConnection([_Batch(_frame())], fail=failure)
    timings = benchmark.Timings()
    proxy = benchmark._TimedConnection(connection, timings, "oracle.gex")
    assert proxy.lob is connection.lob
    batches = proxy.fetch_df_batches(
        statement="query", parameters={}, size=8192, fetch_decimals=False
    )
    assert next(batches).num_rows() == 2
    if failure:
        with pytest.raises(RuntimeError, match="fetch failed"):
            next(batches)
        assert timings.stages["oracle.gex.fetch"]["calls"] == 1
    else:
        batches.close()
    assert connection.iterator_closed
    assert timings.rows == {"oracle.gex": 2}


@pytest.mark.parametrize(
    "problem", ["missing_date", "ambiguous_index", "wrong_contract"]
)
def test_cached_source_rejects_incompatible_selected_trades(strategy_market, problem):
    data, market = strategy_market
    options = market.options
    if problem == "missing_date":
        options = options.filter(pl.col("trade_index") == 0)
        message = "cover every selected trade date"
    elif problem == "ambiguous_index":
        options = options.with_columns(pl.lit(0, dtype=pl.Int64).alias("trade_index"))
        message = "exactly one trade per date"
    else:
        options = options.with_columns((pl.col("strike") + 10).alias("strike"))
        message = "contracts differ"
    with pytest.raises(ValueError, match=message):
        benchmark._CachedSource(replace(market, options=options)).load(data)


@pytest.mark.parametrize(
    "metadata",
    [
        {"version": 2, "present": ["underlying", "options"]},
        {"version": 1, "present": ["underlying"]},
        {"version": 1, "present": ["underlying", "options", "../unexpected"]},
    ],
)
def test_market_cache_rejects_unknown_layout_without_reading_extra_paths(
    tmp_path, metadata
):
    (tmp_path / "market.json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported"):
        benchmark.load_market_cache(tmp_path)


def test_reference_roundtrip_preserves_all_tensors_and_accounting(
    strategy_market, tmp_path
):
    prepared = _prepared(strategy_market)
    benchmark.save_reference(prepared, tmp_path)
    comparison = benchmark.compare_reference(prepared, tmp_path)
    assert comparison["exit_accounting_equal"]
    assert all(value["exact"] for value in comparison["tensors"].values())


def test_reference_rejects_changed_masks_mappings_or_accounting(
    strategy_market, tmp_path
):
    prepared = _prepared(strategy_market)
    benchmark.save_reference(prepared, tmp_path)
    changed = replace(
        prepared,
        tensors=replace(
            prepared.tensors, entry_ignored=~prepared.tensors.entry_ignored
        ),
    )
    with pytest.raises(AssertionError):
        benchmark.compare_reference(changed, tmp_path)
    changed = replace(
        prepared,
        tensors=replace(prepared.tensors, trade_days=prepared.tensors.trade_days + 1),
    )
    with pytest.raises(AssertionError):
        benchmark.compare_reference(changed, tmp_path)
    changed = replace(
        prepared,
        exits=prepared.exits.with_columns((pl.col("profit") + 1).alias("profit")),
    )
    with pytest.raises(AssertionError, match="accounting"):
        benchmark.compare_reference(changed, tmp_path)


@pytest.mark.parametrize("stage", ["full", "prepare"])
def test_benchmark_uses_actual_preparation_and_never_calls_evolution(
    strategy_market, tmp_path, monkeypatch, stage
):
    _, market = strategy_market
    features_file = tmp_path / "features.yaml"
    features_file.write_text(
        "features:\n  clock:\n    template: time\n", encoding="utf-8"
    )

    def unexpected(*_args, **_kwargs):
        pytest.fail(
            "Evolutionary optimizer must never run during preparation benchmarks"
        )

    monkeypatch.setattr(optimizer, "_evolve", unexpected)
    result = benchmark.run_benchmark(
        portfolio="sample",
        strategy="strategy",
        stage=stage,
        features_file=features_file,
        device="cpu",
        market_data_source=benchmark._CachedSource(market),
        write_reference=tmp_path / "reference",
        save_market=tmp_path / "market",
    )
    assert result["evolution_started"] is False
    assert result["trades"] == 2
    assert result["features"] == 1
    assert result["observations"] == 6
    assert result["stages"]["prepare_strategy"]["calls"] == 1
    assert result["stages"]["trades.observations"]["calls"] == 2
    assert result["market_rows"]["options"] == market.options.height
    assert result["total_seconds"] > 0
    assert optimizer._evolve is unexpected


def test_prepare_stage_requires_reusable_market_data():
    with pytest.raises(ValueError, match="requires"):
        benchmark.run_benchmark(stage="prepare")


def test_bad_stage_or_ambiguous_sources_fail_before_loading(tmp_path):
    with pytest.raises(ValueError, match="stage"):
        benchmark.run_benchmark(stage="unknown")
    empty = MarketData(pl.DataFrame(), pl.DataFrame())
    with pytest.raises(ValueError, match="not both"):
        benchmark.run_benchmark(
            market_cache=tmp_path, market_data_source=benchmark._CachedSource(empty)
        )


def test_full_stage_requires_the_facade_to_reach_the_intercepted_boundary(
    strategy_market, tmp_path, monkeypatch
):
    _, market = strategy_market
    monkeypatch.setattr(optimizer, "optimize_strategy_from_csv", lambda *_a, **_k: None)
    with pytest.raises(AssertionError, match="evolution boundary"):
        benchmark.run_benchmark(
            market_data_source=benchmark._CachedSource(market),
            portfolio="sample",
            strategy="strategy",
            profile=tmp_path / "failed.prof",
        )


def test_cursor_proxy_counts_execute_and_fetch_without_changing_rows():
    class Cursor:
        def execute(self, query, parameters):
            assert query == "query" and parameters == {"requests": "json"}

        def fetchmany(self, size):
            assert size == 2
            return [(1,), (2,)]

    timings = benchmark.Timings()
    proxy = benchmark._TimedCursor(Cursor(), timings, "oracle.example")
    proxy.execute("query", {"requests": "json"})
    assert proxy.fetchmany(2) == [(1,), (2,)]
    assert timings.rows == {"oracle.example": 2}
    assert timings.stages["oracle.example.execute"]["calls"] == 1
    assert timings.stages["oracle.example.fetch"]["calls"] == 1
