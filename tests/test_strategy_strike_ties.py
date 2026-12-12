"""Keep all exactly tied strike and exit configurations in grid order."""

from datetime import date, datetime
from itertools import product

import pytest

from ifera.strategy_optimization import StrikeGridConfiguration, StrikeMethod
from tests.test_strategy_strike_optimizer import _OfflineMarket, prepare_run


def _parameters(configuration):
    return (
        configuration.first_leg,
        configuration.second_leg,
        configuration.stop_loss,
        configuration.profit_target,
    )


def test_tied_leg_methods_and_levels_survive_a_higher_score_in_a_later_strike(
    prepare_run,
):
    day = date(2024, 6, 3)
    market = _OfflineMarket(
        {day: [(100, 2.9, 3.1, 0.4), (105, 0.9, 1.1, 0.2), (110, 0.15, 0.35, 0.1)]},
        {day: 100},
    )
    result = prepare_run(
        [day],
        "Short Call Spread",
        "credit",
        {"delta": [0.2, 0.4], "percent": [0]},
        {"percent": [5], "offset": [5]},
        market,
        stops=(-50, -25, None),
    )

    expected = tuple(
        product(
            (StrikeMethod("delta", 0.4), StrikeMethod("percent", 0)),
            (StrikeMethod("percent", 5), StrikeMethod("offset", 5)),
            (-50, -25, None),
            (None,),
        )
    )
    assert tuple(map(_parameters, result.winning_configurations)) == expected
    assert len(result.winning_configurations) == len(expected)
    assert result.winning_configurations[0] == StrikeGridConfiguration(*expected[0])
    assert result.winning_configurations[-1] == StrikeGridConfiguration(*expected[-1])
    assert tuple(map(_parameters, result.winning_configurations[:2])) == expected[:2]
    assert _parameters(result) == expected[0]
    assert result.trades["Legs"].to_list() == ["short call 100 / long call 105"]
    assert result.objective_value == pytest.approx(200 / 3)
    assert result.valid_strike_selections == 6
    assert result.evaluated == 18


def test_tied_exit_settings_span_batches_and_keep_first_winner_ledger(prepare_run):
    day = date(2024, 6, 3)
    market = _OfflineMarket(
        {day: [(100, 1.9, 2.1, 0.4)]},
        {day: 104},
        [
            (datetime(2024, 6, 3, 13, minute), 100, mark, mark)
            for minute, mark in enumerate((0.0, 3.0, 4.0), 1)
        ],
    )
    result = prepare_run(
        [day],
        "Long Call",
        "debit",
        {"delta": [0.4]},
        None,
        market,
        stops=(-50, -25, None),
        targets=(50, 100, None),
    )

    assert tuple(
        (config.stop_loss, config.profit_target)
        for config in result.winning_configurations
    ) == (
        (None, 100),
        (None, None),
    )
    assert _parameters(result) == _parameters(result.winning_configurations[0])
    assert result.trades["Closed"].to_list() == ["2024-06-03 13:03:00"]
    assert result.trades["Exit Reason"].to_list() == ["profit_target"]
    assert result.objective_value == pytest.approx(100)


@pytest.mark.parametrize("min_win_rate", [None, 1.0])
def test_only_paths_passing_win_rate_bounds_can_join_a_tie(prepare_run, min_win_rate):
    days = [date(2024, 6, 3), date(2024, 6, 4)]
    market = _OfflineMarket(
        {day: [(100, 1.9, 2.1, 0.4)] for day in days},
        {days[0]: 101, days[1]: 105},
        [(datetime(2024, 6, day.day, 13, 1), 100, 3, 3) for day in days],
    )
    result = prepare_run(
        days,
        "Long Call",
        "debit",
        {"delta": [0.4]},
        None,
        market,
        stops=(-75, None),
        targets=(50, None),
        min_win_rate=min_win_rate,
    )

    expected = tuple(product((-75, None), (50,) if min_win_rate else (50, None)))
    assert (
        tuple(
            (config.stop_loss, config.profit_target)
            for config in result.winning_configurations
        )
        == expected
    )
    assert result.evaluated == len(expected)
    assert result.objective_value == pytest.approx(100)


def test_near_tie_keeps_only_the_exact_best_score(prepare_run):
    day = date(2024, 6, 3)
    market = _OfflineMarket(
        {day: [(100, 1.9, 2.1, 0.4)]},
        {day: 103.00000001},
        [(datetime(2024, 6, 3, 13, 1), 100, 3, 3)],
    )
    result = prepare_run(
        [day],
        "Long Call",
        "debit",
        {"delta": [0.4]},
        None,
        market,
        targets=(50, None),
    )

    assert tuple(map(_parameters, result.winning_configurations)) == (
        _parameters(result),
    )
    assert result.profit_target is None
    assert result.objective_value > 50
