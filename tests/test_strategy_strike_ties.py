"""Filter exact exit ties independently for each strike pair in grid order."""

from datetime import date, datetime
from itertools import product

import numpy as np
import pytest
import torch

from ifera.strategy_optimization import StrikeGridConfiguration, StrikeMethod
from ifera.strategy_optimization import _strike_scoring
from tests.test_strategy_strike_optimizer import _OfflineMarket, prepare_run


def _parameters(configuration):
    return (
        configuration.first_leg,
        configuration.second_leg,
        configuration.stop_loss,
        configuration.profit_target,
    )


def test_tied_leg_methods_survive_a_higher_score_in_a_later_strike(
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
            (None,),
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


def test_ties_across_batches_use_first_retained_winner_for_ledger(prepare_run):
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
    ) == ((None, None),)
    assert _parameters(result) == _parameters(result.winning_configurations[0])
    assert result.trades["Closed"].to_list() == ["2024-06-03 16:00:00"]
    assert result.trades["Exit Reason"].to_list() == ["expiration"]
    assert result.evaluated == 9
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

    assert tuple(
        (config.stop_loss, config.profit_target)
        for config in result.winning_configurations
    ) == ((None, 50 if min_win_rate else None),)
    assert result.evaluated == (2 if min_win_rate else 4)
    assert result.daily_results["ror_pct"].to_list() == (
        [50.0, 50.0] if min_win_rate else [-50.0, 150.0]
    )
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


def test_numeric_exit_ties_keep_only_the_outer_winning_values(prepare_run):
    day = date(2024, 6, 3)
    market = _OfflineMarket({day: [(100, 1.9, 2.1, 0.4)]}, {day: 103.0})
    result = prepare_run(
        [day],
        "Long Call",
        "debit",
        {"delta": [0.4]},
        None,
        market,
        stops=(-75, -50, -25),
        targets=(25, 50, 75),
    )
    assert result.evaluated == 9
    assert [
        (c.stop_loss, c.profit_target) for c in result.winning_configurations
    ] == list(product((-75, -25), (25, 75)))


def test_partial_ties_use_the_original_groups_for_both_axes():
    # Stop -50 is interior for target 10. Target 20 is interior for stop -50
    # even though the first target for that stop will also be removed.
    ties = torch.tensor([0, 4, 5, 6, 7, 8])
    kept = _strike_scoring._filter_exit_ties(ties, (-75, -50, -25), (10, 20, 30, 40))
    assert kept.tolist() == [0, 7, 8]


def test_endpoints_use_tied_values_and_treat_numeric_levels_as_percent():
    levels = (-90, -25, StrikeMethod("percent", -50), -75, -10, None)
    varying = np.array([1, 2, 3, 3, 5])
    fixed = np.array([0, 0, 0, 1, 1])
    with np.errstate(invalid="raise"):
        kept = _strike_scoring._keep_exit_levels(levels, varying, fixed, 2)
    assert kept.tolist() == [True, False, True, False, True]


def test_disabled_choices_only_dominate_with_the_same_opposite_exit():
    stops = (StrikeMethod("percent", -50), StrikeMethod("ror", -50), None)
    targets = (StrikeMethod("percent", 50), StrikeMethod("ror", 50), None)
    ties = torch.tensor([0, 1, 2, 3, 4, 6])
    kept = _strike_scoring._filter_exit_ties(ties, stops, targets)
    assert kept.tolist() == [2, 4, 6]
