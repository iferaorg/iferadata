"""Invalid vertical quotes cannot trigger an exit or change its score."""

from datetime import date, datetime, time

import pytest

from tests.test_strategy_strike_optimizer import _OfflineMarket, prepare_run


def test_oracle_wide_quotes_cannot_create_impossible_spread_profit(prepare_run):
    day = date(2025, 4, 9)
    instant = datetime.combine(day, time(13, 28))
    market = _OfflineMarket(
        {day: [(5165, 5.8, 6.0, 0.1067), (5170, 5.4, 5.6, 0.1002)]},
        {day: 5456.9},
        [(instant, 5165, 34.3, 1511.1), (instant, 5170, 4.5, 221.0)],
        spot=5016.71,
    )

    result = prepare_run(
        [day],
        "Long Call Spread",
        "debit",
        {"delta": [0.1067]},
        {"offset": [5]},
        market,
        targets=(1100,),
        entry_slippage=0.05,
        fees_per_leg=0.8,
    )

    assert result.trades["Exit Reason"].to_list() == ["expiration"]
    assert result.trades["Close Price"].to_list() == [5.0]
    assert result.trades["P/L"].to_list() == pytest.approx([453.4])
    assert result.objective_value == pytest.approx(453.4 / 45.0 * 100)


@pytest.mark.parametrize(
    "bad_long_mark,valid_spread_mark,exit_reason",
    [(0.5, 0.0, "stop_loss"), (7.0, 5.0, "profit_target")],
)
def test_invalid_spread_mark_cannot_trigger_before_a_valid_boundary(
    prepare_run, bad_long_mark, valid_spread_mark, exit_reason
):
    day = date(2024, 6, 3)
    invalid = datetime.combine(day, time(13, 1))
    valid = datetime.combine(day, time(13, 2))
    market = _OfflineMarket(
        {day: [(100, 2.9, 3.1, 0.4), (105, 0.9, 1.1, 0.2)]},
        {day: 103.0},
        [
            (invalid, 100, bad_long_mark, bad_long_mark),
            (invalid, 105, 1.0, 1.0),
            (valid, 100, valid_spread_mark, valid_spread_mark),
            (valid, 105, 0.0, 0.0),
        ],
    )

    result = prepare_run(
        [day],
        "Long Call Spread",
        "debit",
        {"delta": [0.4]},
        {"offset": [5]},
        market,
        stops=(-50,),
        targets=(150,),
    )

    assert result.trades["Closed"].to_list() == ["2024-06-03 13:02:00"]
    assert result.trades["Exit Reason"].to_list() == [exit_reason]
    assert result.trades["Close Price"].to_list() == [valid_spread_mark]
