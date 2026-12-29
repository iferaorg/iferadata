"""Exercise evaluation of a single strike configuration without a grid search."""

from datetime import date, datetime, time

import pytest

from ifera.strategy_optimization import (
    StrikeGridConfiguration,
    StrikeMethod,
    evaluate_strike_selection_from_csv,
)
from tests.test_strategy_strike_optimizer import _OfflineMarket, prepare_run


def test_evaluate_winning_strikes_loads_only_selected_paths(prepare_run, capsys):
    target_day, expiration_day = date(2024, 6, 3), date(2024, 6, 5)
    days = [target_day, expiration_day]
    market = _OfflineMarket(
        {day: [(100, 1.9, 2.1, 0.4), (105, 1.3, 1.5, 0.2)] for day in days},
        {target_day: 101.0, expiration_day: 106.0},
        [(datetime.combine(target_day, time(13, 1)), 100, 4.0, 4.0)],
    )
    execution = {
        "entry_slippage": 0.5,
        "profit_taking_slippage": 0.25,
        "fees_per_leg": 2.5,
    }
    winner = prepare_run(
        days,
        "Long Call",
        "debit",
        {"delta": [0.2, 0.4]},
        None,
        market,
        targets=(50, None),
        **execution,
    )
    market.path_requests.clear()
    capsys.readouterr()
    metric_calls = []

    def metric(daily_ror):
        metric_calls.append(daily_ror.tolist())
        return daily_ror.sum(dim=1)

    score = evaluate_strike_selection_from_csv(
        "sample",
        "option",
        winner.winning_configurations[0],
        metric=metric,
        market_data_source=market,
        device="cpu",
        **execution,
    )

    assert score == pytest.approx(187.0)
    assert score == pytest.approx(winner.objective_value)
    assert "187" in capsys.readouterr().out
    assert len(metric_calls) == len(metric_calls[0]) == 1
    assert metric_calls[0][0] == pytest.approx([48.0, 0.0, 139.0])
    assert [row["strike"] for row in market.path_requests] == [100.0, 100.0]


@pytest.mark.parametrize(
    "filters,reason",
    [
        ({"max_risk": 199.0}, "max_risk"),
        ({"max_risk": 250.0}, "max_invalid_fraction"),
        ({"min_win_rate": 0.75}, "min_win_rate"),
        ({"max_win_rate": 0.25}, "max_win_rate"),
    ],
)
def test_evaluate_rejected_configuration_prints_filter_reason(
    prepare_run, capsys, filters, reason
):
    loss, win = date(2024, 6, 3), date(2024, 6, 4)
    market = _OfflineMarket(
        {loss: [(100, 1.9, 2.1, 0.4)], win: [(100, 2.9, 3.1, 0.4)]},
        {loss: 101.0, win: 106.0},
    )
    winner = prepare_run(
        [loss, win], "Long Call", "debit", {"delta": [0.4]}, None, market
    )

    def metric(_daily_ror):
        pytest.fail("A filtered configuration must not invoke the metric")

    result = evaluate_strike_selection_from_csv(
        "sample",
        "option",
        winner.winning_configurations[0],
        metric=metric,
        market_data_source=market,
        device="cpu",
        **filters,
    )

    assert result is None
    message = capsys.readouterr().out.lower().replace("-", "_").replace(" ", "_")
    assert reason in message
    assert not market.path_requests


def test_evaluate_incompatible_configuration_skips_market_loading(prepare_run, capsys):
    day = date(2024, 6, 3)
    market = _OfflineMarket(
        {day: [(100, 2.9, 3.1, 0.4), (105, 0.9, 1.1, 0.2)]}, {day: 106.0}
    )
    prepare_run(
        [day], "Long Call Spread", "debit", {"delta": [0.4]}, {"offset": [5]}, market
    )
    market.entry_requests.clear()
    configuration = StrikeGridConfiguration(
        StrikeMethod("percent", 0.1), StrikeMethod("delta", 0.2), None, None
    )

    assert (
        evaluate_strike_selection_from_csv(
            "sample", "option", configuration, market_data_source=market, device="cpu"
        )
        is None
    )
    assert "incompatible" in capsys.readouterr().out.lower()
    assert not market.entry_requests
