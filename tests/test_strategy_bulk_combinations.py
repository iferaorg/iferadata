"""Bulk signed marks preserve per-trade accounting and validation ordering."""

from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from ifera.strategy_optimization import _preparation
from ifera.strategy_optimization._evaluation import OptimizationMode
from ifera.strategy_optimization._features import FeatureSpec
from ifera.strategy_optimization._preparation import (
    _combination_quotes,
    _prepare_combination_quotes,
    prepare_strategy,
)
from tests.test_strategy_optimization import strategy_market


def _clock():
    return (FeatureSpec("clock", "continuous", "any", "time", 0, 86400),)


def _delta():
    return (
        FeatureSpec(
            "delta", "continuous", "any", "leg_delta", -1, 1, {"leg": "short_put"}
        ),
    )


@pytest.mark.parametrize("leg_count", [2, 4, 6])
def test_bulk_marks_match_individual_helpers_with_variable_leg_counts(
    strategy_market, leg_count
):
    data, market = strategy_market
    metadata, quotes = [], []
    for trade in data.trades.iter_rows(named=True):
        count = leg_count + trade["trade_index"]
        stamps = (
            market.options.filter(pl.col("trade_index") == trade["trade_index"])[
                "datetime"
            ]
            .unique()
            .sort()
            .to_list()
        )
        for index in range(count):
            direction = "long" if index % 2 == 0 else "short"
            right = "put" if index % 3 else "call"
            strike = 4990.0 + index
            metadata.append(
                {
                    "trade_index": trade["trade_index"],
                    "direction": direction,
                    "right": right,
                    "strike": strike,
                }
            )
            for minute, instant in enumerate(stamps):
                midpoint = 2.0 + index * 0.125 + minute * 0.0625
                quotes.append(
                    {
                        "trade_index": trade["trade_index"],
                        "datetime": instant,
                        "direction": direction,
                        "right": right,
                        "strike": strike,
                        "bid": midpoint - 0.125,
                        "ask": midpoint + 0.125,
                        "mid": midpoint,
                        "delta": 0.125 * (index + 1) * (-1 if right == "put" else 1),
                    }
                )
    data = replace(data, legs=pl.DataFrame(metadata))
    quotes = pl.DataFrame(quotes)
    prepared = _prepare_combination_quotes(data, quotes)
    assert prepared is not None
    assert not prepared.errors
    for trade in data.trades.iter_rows(named=True):
        index = trade["trade_index"]
        expected = _combination_quotes(
            quotes.filter(pl.col("trade_index") == index), leg_count + index
        ).sort("datetime")
        actual = prepared.frames[(index,)].sort("datetime")
        assert actual.equals(expected)
        assert actual.columns == expected.columns
        assert actual.schema == expected.schema


def test_bulk_marks_preserve_missing_delta_and_absent_leg_type_zero(strategy_market):
    data, market = strategy_market
    options = market.options.with_columns(
        pl.when((pl.col("trade_index") == 0) & (pl.col("direction") == "long"))
        .then(None)
        .otherwise(pl.col("delta"))
        .alias("delta")
    )
    prepared = _prepare_combination_quotes(data, options)
    assert prepared is not None
    marks = prepared.frames[(0,)]
    assert marks["long_put_delta"].is_nan().all()
    assert marks["short_put_delta"].is_finite().all()
    assert marks["long_call_delta"].to_list() == [0.0] * marks.height
    assert marks["short_call_delta"].to_list() == [0.0] * marks.height
    assert marks.sort("datetime").equals(
        _combination_quotes(options.filter(pl.col("trade_index") == 0), 2).sort(
            "datetime"
        )
    )


@pytest.mark.parametrize(
    "leg_count,layout,chunk_size", [(4, "time", 17), (5, "leg", 19), (8, "time", 19)]
)
def test_fragmented_cancellation_sensitive_marks_match_the_individual_helper_exactly(
    strategy_market, leg_count, layout, chunk_size
):
    original, _market = strategy_market
    rows = []
    trade_count = 33
    for trade in range(trade_count):
        prices = (
            [1e16, 1.0, 1e16, 0.25] if trade % 2 == 0 else [123.45, 1.23, 124.665, 0.01]
        )
        for minute in range(17):
            for leg in range(leg_count):
                middle = prices[leg % 4] + minute * 0.00125
                right = "put" if leg % 2 else "call"
                rows.append(
                    {
                        "trade_index": trade,
                        "datetime": datetime(2024, 1, 2, 13)
                        + timedelta(days=trade, minutes=minute),
                        "direction": "long" if leg % 4 < 2 else "short",
                        "right": right,
                        "strike": 5000.0 + leg,
                        "bid": middle - 0.001,
                        "ask": middle + 0.001,
                        "mid": middle,
                        "delta": 0.137 * (leg + 1) * (-1 if right == "put" else 1),
                    }
                )
    quotes = pl.DataFrame(rows)
    quotes = quotes.sort(
        ["trade_index", "strike", "datetime"]
        if layout == "leg"
        else ["datetime", "strike"]
    )
    quotes = pl.concat(
        [
            quotes.slice(offset, chunk_size)
            for offset in range(0, quotes.height, chunk_size)
        ],
        rechunk=False,
    )
    assert quotes.n_chunks() > 1
    data = replace(
        original,
        trades=pl.DataFrame({"trade_index": range(trade_count)}),
        legs=pl.DataFrame(
            {
                "trade_index": [
                    trade for trade in range(trade_count) for _ in range(leg_count)
                ]
            }
        ),
    )
    prepared = _prepare_combination_quotes(data, quotes)
    assert prepared is not None
    assert not prepared.errors
    for trade in range(trade_count):
        expected = _combination_quotes(
            quotes.filter(pl.col("trade_index") == trade), leg_count
        ).sort("datetime")
        actual = prepared.frames[(trade,)].sort("datetime")
        assert actual.equals(expected)


def test_bulk_quotes_ignore_unrelated_trades_even_when_their_quotes_are_bad(
    strategy_market,
):
    data, market = strategy_market
    unrelated = market.options.head(1).with_columns(
        pl.lit(99, dtype=pl.Int64).alias("trade_index"), pl.lit(-1.0).alias("bid")
    )
    quotes = pl.concat((market.options, unrelated, unrelated))
    prepared = _prepare_combination_quotes(data, quotes)
    assert prepared is not None
    assert not prepared.errors
    assert set(prepared.frames) == {(0,), (1,)}


def test_extra_quote_columns_cannot_override_internal_counts_or_validation_flags(
    strategy_market,
):
    data, market = strategy_market
    quotes = market.options.with_columns(
        pl.lit(99).alias("__expected_legs"),
        pl.lit(True).alias("__invalid"),
        pl.lit(True).alias("__duplicate"),
        pl.lit(99).alias("leg_count"),
    )
    actual = _prepare_combination_quotes(data, quotes)
    expected = _prepare_combination_quotes(data, market.options)
    assert actual is not None and expected is not None
    assert not actual.errors
    for key in expected.frames:
        assert (
            actual.frames[key]
            .sort("datetime")
            .equals(expected.frames[key].sort("datetime"))
        )


@pytest.mark.parametrize("problem", ["invalid", "duplicate"])
def test_quote_errors_do_not_precede_an_earlier_missing_underlying_minute(
    strategy_market, problem
):
    data, market = strategy_market
    first = data.trades["opened"][0]
    underlying = market.underlying.filter(pl.col("datetime") != first)
    if problem == "invalid":
        options = market.options.with_columns(
            pl.when(pl.col("trade_index") == 1)
            .then(-1.0)
            .otherwise(pl.col("bid"))
            .alias("bid")
        )
    else:
        extra = market.options.filter(pl.col("trade_index") == 1).head(1)
        options = pl.concat((market.options, extra))
    with pytest.raises(ValueError, match="Missing underlying minute for trade 0"):
        prepare_strategy(
            data,
            replace(market, underlying=underlying, options=options),
            _clock(),
            "combined",
        )


def test_validation_uses_trade_order_and_price_errors_precede_duplicates(
    strategy_market,
):
    data, market = strategy_market
    first = market.options.filter(pl.col("trade_index") == 0).head(1)
    quotes = pl.concat((market.options, first)).with_columns(
        pl.when(pl.col("trade_index") == 1)
        .then(-1.0)
        .otherwise(pl.col("bid"))
        .alias("bid")
    )
    with pytest.raises(ValueError, match="Duplicate option leg quotes"):
        prepare_strategy(data, replace(market, options=quotes), _clock(), "combined")
    quotes = quotes.with_columns(pl.lit(-1.0).alias("bid"))
    with pytest.raises(ValueError, match="finite nonnegative bid/ask/mid"):
        prepare_strategy(data, replace(market, options=quotes), _clock(), "combined")


@pytest.mark.parametrize("problem", ["invalid", "duplicate"])
def test_unused_close_minute_quotes_still_receive_existing_validation(
    strategy_market, problem
):
    data, market = strategy_market
    extra = market.options.filter(
        (pl.col("trade_index") == 0) & (pl.col("datetime") == data.trades["closed"][0])
    ).head(1)
    assert extra.height == 1
    if problem == "invalid":
        options = market.options.with_columns(
            pl.when(
                (pl.col("trade_index") == 0)
                & (pl.col("datetime") == data.trades["closed"][0])
            )
            .then(-1.0)
            .otherwise(pl.col("bid"))
            .alias("bid")
        )
        message = "finite nonnegative bid/ask/mid"
    else:
        options = pl.concat((market.options, extra))
        message = "Duplicate option leg quotes"
    with pytest.raises(ValueError, match=message):
        prepare_strategy(data, replace(market, options=options), _clock(), "combined")


def test_entry_without_quote_features_does_not_prepare_or_validate_quotes(
    strategy_market, monkeypatch
):
    data, market = strategy_market

    def unexpected(*_args, **_kwargs):
        pytest.fail("Entry without quote features must skip combination preparation")

    monkeypatch.setattr(_preparation, "_prepare_combination_quotes", unexpected)
    options = market.options.with_columns(pl.lit(-1.0).alias("bid"))
    prepared = prepare_strategy(
        data, replace(market, options=options), _clock(), "entry_filter"
    )
    assert prepared.tensors.entry_features.shape == (2, 1)


@pytest.mark.parametrize("mode", list(OptimizationMode))
def test_missing_or_incomplete_marks_retain_entry_and_exit_behavior(
    strategy_market, mode
):
    data, market = strategy_market
    first = data.trades["opened"][0]
    options = market.options.filter(
        ~(
            (pl.col("trade_index") == 0)
            & (pl.col("datetime") == first)
            & (pl.col("direction") == "long")
        )
    )
    changed = replace(market, options=options)
    if mode == OptimizationMode.ENTRY_FILTER:
        prepared = prepare_strategy(data, changed, _delta(), mode)
        assert np.isnan(prepared.tensors.entry_features[0, 0].item())
    else:
        with pytest.raises(
            ValueError, match="Missing complete option minute for trade 0"
        ):
            prepare_strategy(data, changed, _delta(), mode)


def test_empty_quotes_keep_the_original_empty_combination_schema(strategy_market):
    data, market = strategy_market
    quotes = market.options.head(0)
    prepared = _prepare_combination_quotes(data, quotes)
    assert prepared is not None
    assert not prepared.frames
    assert not prepared.errors
    assert prepared.empty.equals(_combination_quotes(quotes, 2))


def test_noncanonical_key_dtype_falls_back_to_the_existing_helper(strategy_market):
    data, market = strategy_market
    options = market.options.with_columns(pl.col("trade_index").cast(pl.UInt32))
    assert _prepare_combination_quotes(data, options) is None
    actual = prepare_strategy(
        data, replace(market, options=options), _clock(), "combined"
    )
    expected = prepare_strategy(data, market, _clock(), "combined")
    assert actual.exits.equals(expected.exits)


def test_malformed_quote_schema_retains_missing_spot_error_precedence(strategy_market):
    data, market = strategy_market
    options = market.options.drop("delta")
    assert _prepare_combination_quotes(data, options) is None
    underlying = market.underlying.filter(
        pl.col("datetime") != data.trades["opened"][0]
    )
    with pytest.raises(ValueError, match="Missing underlying minute for trade 0"):
        prepare_strategy(
            data,
            replace(market, options=options, underlying=underlying),
            _clock(),
            "combined",
        )
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        prepare_strategy(data, replace(market, options=options), _clock(), "combined")
