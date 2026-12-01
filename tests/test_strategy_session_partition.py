"""Per-session minute joins retain global history, source order, and errors."""

from dataclasses import replace
from datetime import date, datetime

import polars as pl
import pytest
import torch

from ifera.strategy_optimization import _preparation
from ifera.strategy_optimization._data import load_strategy_csv
from ifera.strategy_optimization._evaluation import OptimizationMode
from ifera.strategy_optimization._features import FeatureSpec
from ifera.strategy_optimization._preparation import prepare_strategy
from tests.test_strategy_optimization import strategy_market


def _clock():
    return (FeatureSpec("clock", "continuous", "any", "time", 0.0, 86400.0),)


@pytest.mark.parametrize("mode", list(OptimizationMode))
def test_trade_joins_use_only_their_session_and_match_full_history_reference(
    strategy_market, monkeypatch, mode
):
    data, market = strategy_market
    trade_dates = frozenset(data.trades["opened"].dt.date().to_list())
    full_minute, _daily = _preparation._underlying_history(market, "SPX", trade_dates)
    original = _preparation._trade_observations
    observed = []

    def observations(
        trade, legs, source, minute, selected_mode, slippage, needs_quotes, **kwargs
    ):
        assert minute["date"].unique().to_list() == [trade["opened"].date()]
        assert minute.height < full_minute.height
        actual = original(
            trade, legs, source, minute, selected_mode, slippage, needs_quotes, **kwargs
        )
        expected = original(
            trade, legs, source, full_minute, selected_mode, slippage, needs_quotes
        )
        assert actual.equals(expected)
        observed.append(trade["trade_index"])
        return actual

    monkeypatch.setattr(_preparation, "_trade_observations", observations)
    prepared = prepare_strategy(data, market, _clock(), mode, exit_slippage=0.05)
    assert observed == data.trades["trade_index"].to_list()
    assert prepared.tensors.entry_features.shape == (2, 1)


@pytest.mark.parametrize("mode", list(OptimizationMode))
def test_session_partition_retains_descending_csv_trade_order(strategy_market, mode):
    original_data, market = strategy_market
    original_data.raw.reverse().write_csv(original_data.path)
    data = load_strategy_csv(original_data.path)
    options = market.options.with_columns(
        (1 - pl.col("trade_index")).alias("trade_index")
    )
    features = (
        FeatureSpec("premium", "continuous", "entry", "position_premium", 0, 1000),
    )
    prepared = prepare_strategy(data, replace(market, options=options), features, mode)

    torch.testing.assert_close(
        prepared.tensors.entry_features, torch.tensor([[0.6], [0.4]])
    )
    assert prepared.tensors.original_ror.tolist() == [-50.0, 25.0]
    if mode != OptimizationMode.ENTRY_FILTER:
        assert prepared.exits["datetime"].dt.date().to_list() == [
            date(2024, 1, 10),
            date(2024, 1, 10),
            date(2024, 1, 8),
            date(2024, 1, 8),
        ]


@pytest.mark.parametrize("missing", ["session", "entry", "exit"])
def test_missing_underlying_minutes_keep_the_original_trade_error(
    strategy_market, missing
):
    data, market = strategy_market
    instant = datetime(2024, 1, 8, 13, 1 if missing == "exit" else 0)
    retained = (
        pl.col("datetime").dt.date() != instant.date()
        if missing == "session"
        else pl.col("datetime") != instant
    )
    market = replace(market, underlying=market.underlying.filter(retained))
    with pytest.raises(ValueError, match="Missing underlying minute for trade 0"):
        prepare_strategy(data, market, _clock(), "combined")


def test_indicator_lookback_still_uses_daily_bars_outside_the_trade_session(
    strategy_market,
):
    data, market = strategy_market
    history = pl.DataFrame(
        {
            "symbol": ["SPX"],
            "datetime": [datetime(2024, 1, 5, 16)],
            "price": [4985.0],
        }
    )
    market = replace(
        market,
        underlying=pl.concat((history, market.underlying), how="vertical_relaxed"),
    )
    features = (
        FeatureSpec(
            "momentum",
            "continuous",
            "any",
            "momentum",
            -100,
            100,
            {"days": 1, "days_ago": 0},
        ),
    )
    prepared = prepare_strategy(data, market, features, "combined")
    # Jan8 compares its entry with Jan5 close; Jan10 compares with Jan8 close.
    torch.testing.assert_close(
        prepared.tensors.entry_features, torch.tensor([[0.575], [0.485]])
    )
