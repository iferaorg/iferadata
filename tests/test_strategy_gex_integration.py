"""GEX observations flow through preparation, optimization, and saved-rule replay."""

from dataclasses import replace

import polars as pl
import pytest
import torch

from ifera.strategy_optimization import apply_strategy_conditions
from ifera.strategy_optimization import _preparation, _replay
from ifera.strategy_optimization import optimizer as optimizer_module
from ifera.strategy_optimization._conditions import SavedConditions, save_conditions
from ifera.strategy_optimization._evaluation import OptimizationMode, StrategyEvaluator
from ifera.strategy_optimization._features import FeatureSpec
from ifera.strategy_optimization._output import winning_trades
from ifera.strategy_optimization._preparation import (
    _gex_observations,
    prepare_strategy,
)
from tests.test_strategy_optimization import strategy_market


@pytest.fixture
def gex_market(strategy_market):
    """A dated chain whose exposure increases each minute and differs by session."""
    data, market = strategy_market
    rows = []
    for trade_index, opened in enumerate(data.trades["opened"].to_list()):
        for minute in range(4):
            stamp = opened.replace(minute=minute)
            for strike, value in ((4990.0, 100.0), (5000.0, 200.0), (5010.0, 300.0)):
                rows.append(
                    {
                        "symbol": "SPX",
                        "datetime": stamp,
                        "strike": strike,
                        "call_gex": value + 20 * minute + 300 * trade_index,
                        "put_gex": -value / 2,
                    }
                )
    return data, replace(market, gex=pl.from_dicts(rows))


def _call_feature():
    return FeatureSpec(
        "near_call",
        "continuous",
        "any",
        "call_gex",
        0.0,
        1000.0,
        {"strikes": 1, "selection": "near"},
        granularity=1.0,
    )


@pytest.mark.parametrize("mode", list(OptimizationMode))
def test_gex_observations_include_only_evaluated_minutes(gex_market, mode):
    data, market = gex_market
    observations = _gex_observations(data, market, mode)
    expected = 2 if mode == OptimizationMode.ENTRY_FILTER else 6
    assert observations.height == expected
    assert observations.columns == ["symbol", "datetime", "underlying_price"]
    assert set(observations["datetime"].dt.hour()) == {13}
    assert set(observations["datetime"].dt.minute()) == (
        {0} if mode == OptimizationMode.ENTRY_FILTER else {0, 1, 2}
    )


def test_preparation_calculates_gex_once_before_evaluation(gex_market, monkeypatch):
    data, market = gex_market
    calls = []
    original = _preparation.gex_features

    def calculate(chain, observations, features, device=None):
        calls.append((observations.height, device))
        return original(chain, observations, features, device=device)

    monkeypatch.setattr(_preparation, "gex_features", calculate)
    prepared = prepare_strategy(
        data, market, (_call_feature(),), "early_exit", feature_device="cpu"
    )
    assert calls == [(6, "cpu")]
    torch.testing.assert_close(
        prepared.tensors.entry_features, torch.tensor([[0.20], [0.50]])
    )
    torch.testing.assert_close(
        prepared.tensors.exit_features, torch.tensor([[0.22], [0.24], [0.52], [0.54]])
    )
    evaluator = StrategyEvaluator(prepared.tensors, prepared.features, "early_exit")
    bounds = torch.tensor([[[[0.23, 1.0]]]])
    result = evaluator.evaluate(bounds, torch.ones(1, 1, dtype=torch.bool))
    assert result.exit_indices.tolist() == [[1, 2]]
    assert calls == [(6, "cpu")]


def test_preparation_without_gex_features_does_not_calculate_chain(
    strategy_market, monkeypatch
):
    data, market = strategy_market

    def unexpected(*_args, **_kwargs):
        pytest.fail("A non-GEX feature must not calculate gamma exposure")

    monkeypatch.setattr(_preparation, "gex_features", unexpected)
    prepared = prepare_strategy(
        data,
        market,
        (FeatureSpec("clock", "continuous", "any", "time", 0, 86400),),
        "entry_filter",
    )
    assert prepared.tensors.entry_features.shape == (2, 1)


def test_missing_chain_does_not_fabricate_zero_exposure(strategy_market):
    data, market = strategy_market
    prepared = prepare_strategy(data, market, (_call_feature(),), "entry_filter")
    assert torch.isnan(prepared.tensors.entry_features).all()
    evaluator = StrategyEvaluator(prepared.tensors, prepared.features, "entry_filter")
    active = torch.ones(1, 1, dtype=torch.bool)
    restricted = evaluator.evaluate(torch.tensor([[[[0.1, 1.0]]]]), active)
    unrestricted = evaluator.evaluate(torch.tensor([[[[0.0, 1.0]]]]), active)
    assert restricted.entered.tolist() == [[False, False]]
    assert unrestricted.entered.tolist() == [[True, True]]


@pytest.mark.parametrize("mode", list(OptimizationMode))
def test_saved_gex_conditions_recreate_modified_csv(gex_market, tmp_path, mode):
    data, market = gex_market
    feature = _call_feature()
    if mode == OptimizationMode.COMBINED:
        bounds = torch.tensor([[[0.4, 1.0]], [[0.53, 1.0]]])
    else:
        lower = 0.4 if mode == OptimizationMode.ENTRY_FILTER else 0.23
        bounds = torch.tensor([[[lower, 1.0]]])
    saved = SavedConditions(
        mode=mode,
        features=(feature,),
        bounds=bounds,
        active=torch.ones(bounds.shape[0], dtype=torch.bool),
    )
    artifact = tmp_path / "gex.conditions.yaml"
    save_conditions(saved, artifact)

    class OfflineSource:
        def load(self, _data, lookback_days=400):
            assert lookback_days == 400
            return market

    prepared = prepare_strategy(data, market, (feature,), mode, feature_device="cpu")
    evaluator = StrategyEvaluator(prepared.tensors, prepared.features, mode)
    expected = winning_trades(
        prepared, evaluator.evaluate(bounds[None], saved.active[None])
    )
    output = apply_strategy_conditions(
        data.path, artifact, market_data_source=OfflineSource(), device="cpu"
    )
    assert pl.read_csv(output).equals(expected)
    if mode == OptimizationMode.COMBINED:
        assert expected.height == 1
        assert expected["Closed"][0] == "2024-01-10 13:02:00"
    elif mode == OptimizationMode.ENTRY_FILTER:
        assert expected.equals(data.raw.slice(1))


@pytest.mark.parametrize("device", [None, "cpu"])
def test_replay_uses_default_gex_backend_unless_device_is_explicit(
    gex_market, tmp_path, monkeypatch, device
):
    data, market = gex_market
    saved = SavedConditions(
        mode=OptimizationMode.ENTRY_FILTER,
        features=(_call_feature(),),
        bounds=torch.tensor([[[0.4, 1.0]]]),
        active=torch.tensor([True]),
    )
    artifact = tmp_path / "device.conditions.yaml"
    save_conditions(saved, artifact)
    observed_devices = []
    original = _replay.prepare_strategy

    def prepare(*args, **kwargs):
        observed_devices.append(kwargs["feature_device"])
        return original(*args, **kwargs)

    class OfflineSource:
        def load(self, _data, lookback_days=400):
            assert lookback_days == 400
            return market

    monkeypatch.setattr(_replay, "prepare_strategy", prepare)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    apply_strategy_conditions(
        data.path, artifact, market_data_source=OfflineSource(), device=device
    )
    assert observed_devices == [device]


@pytest.mark.parametrize("mode", [None, *OptimizationMode])
def test_oracle_loads_enough_strikes_for_both_comparison_baskets(
    strategy_market, monkeypatch, mode
):
    data, market = strategy_market
    features = (
        _call_feature(),
        FeatureSpec(
            "above_vs_below",
            "bool",
            "any",
            "net_gex_comparison",
            parameters={
                "strikes1": 10,
                "selection1": "above",
                "strikes2": 75,
                "selection2": "below",
            },
        ),
    )
    created = []

    class OwnedOracle:
        def __init__(self, **options):
            created.append(options)

        def __enter__(self):
            return self

        def __exit__(self, *_error):
            return False

        def load(self, selected, lookback_days=400):
            assert selected is data
            assert lookback_days == 17
            return market

    monkeypatch.setattr(optimizer_module, "OracleMarketDataSource", OwnedOracle)
    assert (
        optimizer_module._load_market(data, None, 17, False, features, mode) is market
    )
    expected = {"fill_daily_history": False, "load_gex": True, "gex_strikes": 75}
    if mode == OptimizationMode.ENTRY_FILTER:
        expected["gex_entry_only"] = True
    assert created == [expected]
