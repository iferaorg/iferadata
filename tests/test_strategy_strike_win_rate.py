"""Cover completed-trade win-rate filters across strike and exit candidates."""

from datetime import date, datetime, time

import pytest
import torch

from ifera.strategy_optimization import StrikeMethod
from ifera.strategy_optimization._strike_scoring import StrikePaths, score_exit_grid
from tests.test_strategy_strike_optimizer import _OfflineMarket, prepare_run


@pytest.mark.parametrize(
    "filters,target,score",
    [
        ({}, None, 350.0),
        ({"min_win_rate": 1.0}, 50, 100.0),
        ({"max_win_rate": 0.5}, None, 350.0),
        ({"min_win_rate": 0.5, "max_win_rate": 0.5}, None, 350.0),
    ],
)
def test_win_rate_filters_each_exit_candidate_before_ranking(
    prepare_run, filters, target, score
):
    days = [date(2024, 6, 3), date(2024, 6, 5)]
    market = _OfflineMarket(
        {day: [(100, 1.9, 2.1, 0.4)] for day in days},
        {days[0]: 101, days[1]: 110},
        [(datetime.combine(day, time(13, 1)), 100, 3, 3) for day in days],
    )

    result = prepare_run(
        days,
        "Long Call",
        "debit",
        {"delta": [0.4]},
        None,
        market,
        targets=(50, None),
        **filters,
    )

    assert result.profit_target == target
    assert result.objective_value == pytest.approx(score)


def test_win_rate_excludes_skipped_and_idle_days_and_counts_breakeven_as_nonwin(
    prepare_run,
):
    win, flat, skipped = date(2024, 6, 3), date(2024, 6, 5), date(2024, 6, 6)
    market = _OfflineMarket(
        {
            win: [(100, 1.9, 2.1, 0.4)],
            flat: [(100, 1.9, 2.1, 0.4)],
            skipped: [(100, 0, 2, 0.4)],
        },
        {win: 105, flat: 101, skipped: 110},
        [(datetime(2024, 6, 5, 13, 1), 100, 3, 3)],
    )

    result = prepare_run(
        [win, flat, skipped],
        "Long Call",
        "debit",
        {"delta": [0.4]},
        None,
        market,
        targets=(50,),
        profit_taking_slippage=1.0,
        profit_target_limit=False,
        max_invalid_fraction=0.5,
        min_win_rate=0.5,
        max_win_rate=0.5,
    )

    assert result.trades["P/L"].to_list() == [300.0, 0.0]
    assert result.daily_results["traded"].to_list() == [True, False, True, False]


def test_grid_continues_when_a_strike_has_no_qualifying_exit(prepare_run):
    day = date(2024, 6, 3)
    market = _OfflineMarket(
        {day: [(100, 1.9, 2.1, 0.4), (105, 0.9, 1.1, 0.2)]},
        {day: 104},
    )

    result = prepare_run(
        [day],
        "Long Call",
        "debit",
        {"delta": [0.2, 0.4]},
        None,
        market,
        min_win_rate=1.0,
    )

    assert result.first_leg == StrikeMethod("delta", 0.4)
    assert result.trades["P/L"].to_list() == [200.0]
    assert result.valid_strike_selections == 2
    assert result.evaluated == 1


def test_win_rate_filter_reports_when_no_candidate_qualifies(prepare_run):
    day = date(2024, 6, 3)
    market = _OfflineMarket({day: [(100, 1.9, 2.1, 0.4)]}, {day: 103})

    with pytest.raises(ValueError, match=r"(?i)win.rate"):
        prepare_run(
            [day],
            "Long Call",
            "debit",
            {"delta": [0.4]},
            None,
            market,
            max_win_rate=0.0,
        )


@pytest.mark.parametrize(
    "bounds",
    [
        {"min_win_rate": -0.01},
        {"max_win_rate": 1.01},
        {"min_win_rate": float("nan")},
        {"max_win_rate": float("inf")},
        {"min_win_rate": True},
        {"max_win_rate": "0.5"},
        {"min_win_rate": 0.7, "max_win_rate": 0.3},
    ],
)
def test_invalid_win_rate_bounds_fail_before_loading_source(prepare_run, bounds):
    day = date(2024, 6, 3)
    market = _OfflineMarket({day: [(100, 1.9, 2.1, 0.4)]}, {day: 103})

    with pytest.raises(ValueError, match=r"win_rate"):
        prepare_run(
            [day], "Long Call", "debit", {"delta": [0.4]}, None, market, **bounds
        )

    assert not market.entry_requests


@pytest.mark.parametrize("bound", [0.0, 0.5])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_win_rate_filter_sends_only_qualifying_paths_to_metric(bound, batch_size):
    paths = StrikePaths(
        minute_marks=torch.tensor([[3.0], [3.0]]),
        entry_price=torch.tensor([2.0, 2.0]),
        risk=torch.tensor([2.0, 2.0]),
        expiration_price=torch.tensor([1.0, 10.0]),
        trade_days=torch.tensor([0, 2]),
        market_days=3,
        credit=False,
    )
    calls = []

    def metric(daily_ror):
        calls.append(daily_ror.tolist())
        return daily_ror.sum(dim=1)

    result = score_exit_grid(
        paths, (None,), (50, None), metric, batch_size=batch_size, max_win_rate=bound
    )

    if bound == 0.0:
        assert not calls
        assert result is None
    else:
        assert calls == [[[-50.0, 0.0, 400.0]]]
        assert result is not None
        assert result.profit_target is None
        assert result.evaluated == 1


def test_win_rate_filter_includes_exact_decimal_bound():
    paths = StrikePaths(
        minute_marks=torch.empty(50, 0),
        entry_price=torch.full((50,), 2.0),
        risk=torch.full((50,), 2.0),
        expiration_price=torch.tensor([3.0] * 7 + [1.0] * 43),
        trade_days=torch.arange(50),
        market_days=50,
        credit=False,
    )

    result = score_exit_grid(
        paths,
        (None,),
        (None,),
        lambda daily: daily.sum(dim=1),
        min_win_rate=0.14,
        max_win_rate=0.14,
    )

    assert result is not None
    assert result.objective_value == pytest.approx(-1800)
