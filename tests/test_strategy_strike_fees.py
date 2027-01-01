"""Charge strike optimization fees by contract leg and transaction side."""

from datetime import date, datetime, time

import polars as pl
import pytest

from tests.test_strategy_strike_optimizer import _OfflineMarket, prepare_run


@pytest.mark.parametrize("spread", [False, True])
@pytest.mark.parametrize(
    "target_options,target_fill", [({}, 3.0), ({"profit_target_limit": False}, 3.25)]
)
def test_fees_reduce_trade_and_daily_returns_for_each_exit_reason(
    spread, target_options, target_fill, prepare_run, tmp_path
):
    days = [date(2024, 6, 3), date(2024, 6, 4), date(2024, 6, 6)]
    chain = (
        [(100, 2.875, 3.125, 0.4), (105, 0.875, 1.125, 0.2)]
        if spread
        else [(100, 1.875, 2.125, 0.4)]
    )
    paths = []
    for day, midpoint in zip(days[:2], (1.0, 3.5), strict=True):
        stamp = datetime.combine(day, time(13, 1))
        first_mid = midpoint + spread
        paths.append((stamp, 100, first_mid, first_mid))
        if spread:
            paths.append((stamp, 105, 1.0, 1.0))
    market = _OfflineMarket(
        dict.fromkeys(days, chain), dict.fromkeys(days, 104.0), paths
    )
    output = tmp_path / "net_strikes.csv"

    result = prepare_run(
        days,
        "Long Call Spread" if spread else "Long Call",
        "debit",
        {"delta": [0.4]},
        {"offset": [5]} if spread else None,
        market,
        stops=(-50,),
        targets=(50,),
        stop_loss_slippage=0.25,
        profit_taking_slippage=0.25,
        fees_per_leg=1.25,
        output_csv=output,
        **target_options,
    )

    side_fee = 1.25 * (2 if spread else 1)
    net_profit = [
        -125 - 2 * side_fee,
        (target_fill - 2.0) * 100 - 2 * side_fee,
        200 - side_fee,
    ]
    net_ror = [profit / 200 * 100 for profit in net_profit]
    assert result.trades["Exit Reason"].to_list() == [
        "stop_loss",
        "profit_target",
        "expiration",
    ]
    assert result.trades["Open Price"].to_list() == [2.0] * 3
    assert result.trades["Close Price"].to_list() == [0.75, target_fill, 4.0]
    assert result.trades["Premium"].to_list() == [200.0] * 3
    assert result.trades["Risk"].to_list() == [200.0] * 3
    assert result.trades["P/L"].to_list() == pytest.approx(net_profit)
    assert result.trades["ROR"].to_list() == pytest.approx(net_ror)
    assert result.daily_results["ror_pct"].to_list() == pytest.approx(
        [net_ror[0], net_ror[1], 0.0, net_ror[2]]
    )
    assert result.objective_value == pytest.approx(sum(net_ror))
    exported = pl.read_csv(output)
    assert exported["Close Price"].to_list() == [4.0, target_fill, 0.75]
    assert exported["P/L"].to_list() == pytest.approx(net_profit[::-1])


@pytest.mark.parametrize("fees_per_leg", [0.0, 1.2345])
def test_ignore_fees_for_output_matches_zero_fee_fills_only_in_csv(
    prepare_run, tmp_path, fees_per_leg
):
    days = [date(2024, 6, 3), date(2024, 6, 4), date(2024, 6, 6)]
    chain = [(100, 2.9, 3.1, 0.4), (105, 0.9, 1.1, 0.2)]
    paths = []
    for day, midpoint in zip(days[:2], (4.25, 0.75), strict=True):
        stamp = datetime.combine(day, time(13, 1))
        paths.extend([(stamp, 100, midpoint, midpoint), (stamp, 105, 0.25, 0.25)])
    market = _OfflineMarket(
        dict.fromkeys(days, chain), dict.fromkeys(days, 99.0), paths
    )
    args = (
        days,
        "Short Call Spread",
        "credit",
        {"delta": [0.4]},
        {"offset": [5]},
        market,
    )
    options = {
        "stops": (-100,),
        "targets": (50,),
        "entry_slippage": 0.2543,
        "stop_loss_slippage": 0.25,
    }
    zero_fee_csv = tmp_path / "zero_fee.csv"
    output = tmp_path / "winner.csv"
    prepare_run(*args, **options, output_csv=zero_fee_csv)
    net = prepare_run(*args, **options, fees_per_leg=fees_per_leg)
    result = prepare_run(
        *args,
        **options,
        fees_per_leg=fees_per_leg,
        ignore_fees_for_output=True,
        output_csv=output,
    )

    assert result.output_csv == output
    assert output.read_bytes() == zero_fee_csv.read_bytes()
    assert result.trades["Exit Reason"].to_list() == [
        "stop_loss",
        "profit_target",
        "expiration",
    ]
    assert result.trades.equals(net.trades)
    assert result.daily_results.equals(net.daily_results)
    assert result.objective_value == net.objective_value


def test_win_rate_uses_profit_after_fees(prepare_run, tmp_path):
    day = date(2024, 6, 3)
    market = _OfflineMarket(
        {day: [(100, 1.875, 2.125, 0.4)]},
        {day: 102.25},
        [(datetime(2024, 6, 3, 13, 1), 100, 2.25, 2.25)],
    )
    args = ([day], "Long Call", "debit", {"delta": [0.4]}, None, market)
    options = {"targets": (12.5, None), "min_win_rate": 1.0}
    gross = prepare_run(*args, **options)
    output = tmp_path / "winner.csv"
    net = prepare_run(
        *args,
        fees_per_leg=12.5,
        ignore_fees_for_output=True,
        output_csv=output,
        **options,
    )

    assert gross.profit_target is None
    assert gross.evaluated == 2
    assert len(gross.winning_configurations) == 1
    assert net.profit_target is None
    assert net.evaluated == len(net.winning_configurations) == 1
    assert net.trades["P/L"].to_list() == [12.5]
    assert pl.read_csv(output).select("Exit Reason", "P/L", "ROR").row(0) == (
        "expiration",
        25.0,
        12.5,
    )


@pytest.mark.parametrize(
    "fee,error", [(-1.0, ValueError), (float("inf"), ValueError), (True, TypeError)]
)
def test_invalid_strike_fees_fail_before_loading_market_data(prepare_run, fee, error):
    day = date(2024, 6, 3)
    market = _OfflineMarket({day: [(100, 1.875, 2.125, 0.4)]}, {day: 104.0})

    with pytest.raises(error, match="fees_per_leg"):
        prepare_run(
            [day],
            "Long Call",
            "debit",
            {"delta": [0.4]},
            None,
            market,
            fees_per_leg=fee,
        )

    assert not market.entry_requests
