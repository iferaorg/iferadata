"""Exercise transaction fees through evolutionary evaluation and trade exports."""

import polars as pl
import pytest
import torch

from ifera.strategy_optimization import optimize_strategy_from_csv
from ifera.strategy_optimization._evaluation import StrategyEvaluator
from ifera.strategy_optimization._features import FeatureSpec
from ifera.strategy_optimization._output import winning_trades
from ifera.strategy_optimization._preparation import prepare_strategy
from tests.test_strategy_optimization import _bounds, _time_feature, strategy_market


def test_evolution_scores_original_closes_after_their_actual_transaction_fees(
    strategy_market, tmp_path
):
    data, market = strategy_market
    raw = data.raw.with_columns(pl.Series("Status", [" EXPIRED ", "closed"]))
    raw.write_csv(data.path)
    original = data.path.read_bytes()
    features = tmp_path / "features.yaml"
    features.write_text("features:\n  clock:\n    template: time\n", encoding="utf-8")
    scored = []

    class OfflineSource:
        def load(self, _data, lookback_days=400):
            return market

    def metric(daily):
        scored.extend(daily.tolist())
        return daily[:, 0] - daily[:, 2] + 1.0

    result = optimize_strategy_from_csv(
        "sample",
        "strategy",
        fees_per_leg=1.25,
        features_file=features,
        metric=metric,
        market_data_source=OfflineSource(),
        optimizer_parameters={
            "device": "cpu",
            "max_population": 2,
            "generations": 0,
            "max_conjunctions": 3,
            "seed": 7,
        },
        show_progress=False,
        show_plot=False,
        print_report=False,
    )

    # The expired position has four entry contracts across its legs. The
    # closed position has six at entry and six more at exit.
    assert [24.6875, 0.0, -52.5] in scored
    assert result.optimization.objective_value == pytest.approx(78.1875)
    daily = result.daily_results["strategy_return"].to_list()
    assert daily[0] == pytest.approx(395 / 1600)
    assert daily[1] is None
    assert daily[2] == pytest.approx(-315 / 600)
    assert result.trades["P/L"].to_list() == pytest.approx([395, -315])
    assert result.trades["ROR"].to_list() == pytest.approx([24.6875, -52.5])
    assert result.trades["Return %"].to_list() == pytest.approx([98.75, -52.5])
    unchanged = [name for name in raw.columns if name not in {"P/L", "ROR", "Return %"}]
    assert result.trades.select(unchanged).equals(raw.select(unchanged))
    exported = pl.read_csv(result.output_csv, infer_schema=False)
    assert exported["Opened"].to_list() == raw["Opened"].reverse().to_list()
    assert exported["ROR"].to_list() == ["-52.50", "24.69"]
    assert data.path.read_bytes() == original


def test_evolution_projects_round_trip_fees_into_early_exit_returns(strategy_market):
    data, market = strategy_market
    features = (
        FeatureSpec("net_ror", "continuous", "exit", "ror_pct", -100.0, 100.0),
        FeatureSpec("net_return", "continuous", "exit", "return_pct", -100.0, 100.0),
    )
    prepared = prepare_strategy(
        data, market, features, "early_exit", exit_slippage=0.2, fees_per_leg=1.25
    )
    first = prepared.exits.filter(pl.col("datetime").dt.minute() == 1)

    # The first quoted closes gross $160 and $240 after slippage, and the
    # two-leg trades incur round-trip fees of $10 and $15.
    assert first["profit"].to_list() == pytest.approx([150, 225])
    assert first["liquidation_value"].to_list() == pytest.approx([-1.2, 2.8])
    torch.testing.assert_close(
        prepared.tensors.exit_features[[0, 2]],
        torch.tensor([[0.546875, 0.6875], [0.6875, 0.6875]]),
    )
    evaluation = StrategyEvaluator(prepared.tensors, features, "early_exit").evaluate(
        _bounds(1, 1, len(features)), torch.ones(1, 1, dtype=torch.bool)
    )
    torch.testing.assert_close(evaluation.daily_ror, torch.tensor([[9.375, 0.0, 37.5]]))
    exported = winning_trades(prepared, evaluation)
    assert exported["P/L"].to_list() == pytest.approx([150, 225])
    assert exported["ROR"].to_list() == pytest.approx([9.375, 37.5])
    assert exported["Return %"].to_list() == pytest.approx([37.5, 37.5])
    assert exported["Status"].to_list() == ["closed", "closed"]
    assert exported["Close Price"].to_list() == pytest.approx([1.2, 2.8])
    assert exported["Close Bid Price"].to_list() == pytest.approx([0.9, 2.9])
    assert exported["Close Ask Price"].to_list() == pytest.approx([1.1, 3.1])
    assert exported.select("Risk", "Premium").equals(data.raw.select("Risk", "Premium"))


def test_evolution_charges_no_fees_when_entry_filter_rejects_every_trade(
    strategy_market,
):
    data, market = strategy_market
    features = _time_feature()
    prepared = prepare_strategy(
        data, market, features, "entry_filter", fees_per_leg=1.25
    )
    evaluation = StrategyEvaluator(prepared.tensors, features, "entry_filter").evaluate(
        _bounds(1, 1, len(features)), torch.zeros(1, 1, dtype=torch.bool)
    )

    assert evaluation.daily_ror.tolist() == [[0.0, 0.0, 0.0]]
    exported = winning_trades(prepared, evaluation)
    assert exported.is_empty()
    assert exported.schema == data.raw.schema


def test_evolution_validates_negative_fees_before_loading_strategy():
    with pytest.raises(ValueError, match="fees_per_leg"):
        optimize_strategy_from_csv("missing", "missing", fees_per_leg=-0.01)
