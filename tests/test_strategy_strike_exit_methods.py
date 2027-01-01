"""Method-specific exits survive grid search, tie decoding and replay."""

from datetime import date, datetime, time
from itertools import product

import polars as pl
import pytest

from ifera.strategy_optimization import StrikeMethod, evaluate_strike_selection_from_csv
from tests.test_strategy_strike_optimizer import _OfflineMarket, prepare_run


class _SpotMarket(_OfflineMarket):
    """Add the observed underlying price to each minute's synthetic midpoint."""

    def __init__(self, chains, settlement, paths, **kwargs):
        super().__init__(
            chains,
            settlement,
            [(stamp, strike, mid, mid) for stamp, strike, mid, _ in paths],
            **kwargs,
        )
        self.spots = {(stamp, strike): spot for stamp, strike, _, spot in paths}

    def load_paths(self, contracts):
        paths = super().load_paths(contracts)
        keys = paths.select("datetime", "strike").iter_rows()
        return paths.with_columns(
            pl.Series("underlying_price", [self.spots[key] for key in keys])
        )


def test_ties_prefer_disabled_exits_across_all_methods(prepare_run):
    day = date(2024, 6, 3)
    market = _SpotMarket(
        {day: [(100, 1.9, 2.1, 0.4)]},
        {day: 102.0},
        [(datetime.combine(day, time(13, 1)), 100, 2.0, 100.0)],
    )
    result = prepare_run(
        [day],
        "Long Call",
        "debit",
        {"delta": [0.4]},
        None,
        market,
        stops={"percent": [-50, None], "ror": [-50, None], "moneyness": [0.1]},
        targets={"percent": [50, None], "ror": [50, None]},
    )

    assert result.evaluated == 12
    assert (result.stop_loss, result.profit_target) == (None, None)
    assert [(c.stop_loss, c.profit_target) for c in result.winning_configurations] == [
        (None, None)
    ]


def test_ties_keep_the_lowest_and_highest_winner_per_method(prepare_run):
    day = date(2024, 6, 3)
    market = _SpotMarket(
        {day: [(100, 1.9, 2.1, 0.4)]},
        {day: 102.0},
        [(datetime.combine(day, time(13, 1)), 100, 2.0, 99.0)],
    )
    result = prepare_run(
        [day],
        "Long Call",
        "debit",
        {"delta": [0.4]},
        None,
        market,
        stops={"percent": [-75, -50, -25], "ror": [-50], "moneyness": [-0.1, 0, 0.1]},
        targets={"percent": [25, 50, 75], "ror": [25, 50, 75]},
    )
    stops = (
        StrikeMethod("percent", -75),
        StrikeMethod("percent", -25),
        StrikeMethod("ror", -50),
        StrikeMethod("moneyness", -0.1),
        StrikeMethod("moneyness", 0.1),
    )
    targets = tuple(
        StrikeMethod(method, value)
        for method in ("percent", "ror")
        for value in (25, 75)
    )
    assert result.evaluated == 42
    assert (result.stop_loss, result.profit_target) == (stops[0], targets[0])
    assert [
        (c.stop_loss, c.profit_target) for c in result.winning_configurations
    ] == list(product(stops, targets))


def test_credit_winner_replays_moneyness_stop_and_ror_limit_above_100(prepare_run):
    days = [date(2024, 6, 3), date(2024, 6, 4)]
    # A four-point credit on a five-point spread leaves one point at risk.
    market = _SpotMarket(
        {day: [(100, 4.9, 5.1, 0.4), (105, 0.9, 1.1, 0.2)] for day in days},
        dict.fromkeys(days, 106.0),
        [
            (datetime.combine(day, time(13, 1)), strike, mid, spot)
            for day, price, spot in [(days[0], 3.25, 99.0), (days[1], 5.5, 100.5)]
            for strike, mid in [(100, price), (105, 1.0)]
        ],
    )
    result = prepare_run(
        days,
        "Short Call Spread",
        "credit",
        {"delta": [0.4]},
        {"offset": [5]},
        market,
        stops={"ror": [-95], "moneyness": [0.2]},
        targets={"percent": [50], "ror": [150]},
    )

    assert result.stop_loss == StrikeMethod("moneyness", 0.2)
    assert result.profit_target == StrikeMethod("ror", 150)
    assert result.trades["Exit Reason"].to_list() == ["profit_target", "stop_loss"]
    assert result.trades["Close Price"].to_list() == [2.5, 4.5]
    assert result.trades["ROR"].to_list() == [150.0, -50.0]
    score = evaluate_strike_selection_from_csv(
        "sample",
        "option",
        result.winning_configurations[0],
        market_data_source=market,
        metric=lambda daily: daily.sum(dim=1),
        device="cpu",
    )
    assert score == result.objective_value == 100.0


@pytest.mark.parametrize(
    "kind,sign,threshold,boundary",
    [
        ("Short Call Spread", 1, 0.2, 5010.0),
        ("Short Put Spread", -1, 0.2, 4990.0),
        ("Long Put", -1, -0.2, 5010.0),
    ],
)
def test_moneyness_uses_most_itm_strike_and_first_executable_crossing(
    prepare_run, kind, sign, threshold, boundary
):
    day = date(2024, 6, 3)
    spread = kind.endswith("Spread")
    wing = 5000 + sign * 25
    quotes = [(5000, 9.9, 10.1, sign * 0.4)]
    if spread:
        quotes.append((wing, 1.9, 2.1, sign * 0.2))
    spots = [0.0, float("inf"), boundary, boundary - sign, boundary]
    paths = []
    for minute, spot in enumerate(spots, 1):
        stamp = datetime.combine(day, time(13, minute))
        # Minute three crosses but has no simultaneous executable position mark.
        if spread or minute != 3:
            # On the last spread quote only the wing reports the underlying.
            first_spot = None if spread and minute == 5 else spot
            paths.append((stamp, 5000, 12.0, first_spot))
        if spread and minute != 3:
            paths.append((stamp, wing, 2.0, spot))
    result = prepare_run(
        [day],
        kind,
        "credit" if spread else "debit",
        {"delta": [0.4]},
        {"offset": [25]} if spread else None,
        _SpotMarket({day: quotes}, {day: 5000.0}, paths, spot=5000.0),
        stops={"moneyness": [threshold]},
        stop_loss_slippage=0.25,
    )

    assert result.trades["Exit Reason"].item() == "stop_loss"
    assert result.trades["Closed"].item() == "2024-06-03 13:05:00"
    assert result.trades["Price at Close"].item() == boundary
    assert result.trades["Close Price"].item() == (10.25 if spread else 11.75)


def test_moneyness_requires_underlying_price_on_nonempty_paths(prepare_run):
    day = date(2024, 6, 3)
    market = _OfflineMarket(
        {day: [(100, 1.9, 2.1, 0.4)]},
        {day: 102.0},
        [(datetime.combine(day, time(13, 1)), 100, 2.0, 2.0)],
    )
    with pytest.raises(ValueError, match="underlying_price"):
        prepare_run(
            [day],
            "Long Call",
            "debit",
            {"delta": [0.4]},
            None,
            market,
            stops={"moneyness": [0]},
        )


def test_moneyness_replay_is_independent_of_quotes_for_unselected_strikes(prepare_run):
    day = date(2024, 6, 3)
    stamp = datetime.combine(day, time(13, 1))
    market = _SpotMarket(
        {day: [(100, 1.9, 2.1, 0.4), (105, 0.9, 1.1, 0.2)]},
        {day: 101.0},
        [(stamp, 100, 4.0, None), (stamp, 105, 1.0, 100.5)],
    )
    result = prepare_run(
        [day],
        "Long Call",
        "debit",
        {"delta": [0.2, 0.4]},
        None,
        market,
        stops={"moneyness": [0]},
    )
    score = evaluate_strike_selection_from_csv(
        "sample",
        "option",
        result.winning_configurations[0],
        market_data_source=market,
        metric=lambda daily: daily.sum(dim=1),
        device="cpu",
    )
    assert result.objective_value == score == -50.0
