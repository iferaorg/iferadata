"""Exercise the public strike search with a small reproducible option market."""

from datetime import date, datetime, timedelta

import polars as pl
import pytest
import yaml

from ifera.allocation.portfolio_allocation import _nyse_market_dates
from ifera.settings import settings
from ifera.strategy_optimization import (
    StrikeEntryMarket,
    StrikeMethod,
    optimize_strike_selection_from_csv,
)
from ifera.strategy_optimization._strike_selection import (
    StrikeLedger,
    StrikeStrategyType,
    select_strike_ledger_trades,
)

_DAILY_SCHEMA = {"symbol": pl.String, "date": pl.Date, "close": pl.Float64}


def test_select_strike_ledger_trades_remaps_indices_and_keeps_calendar(tmp_path):
    days = (date(2024, 6, 3), date(2024, 6, 4), date(2024, 6, 5))
    trades = pl.DataFrame(
        {
            "opened": [datetime(day.year, day.month, day.day, 13) for day in days],
            "symbol": ["SPX"] * 3,
            "right": ["call"] * 3,
            "trade_index": [0, 1, 2],
        }
    )
    ledger = StrikeLedger(
        tmp_path / "original.csv", trades, days, StrikeStrategyType.LONG_CALL
    )
    accepted = pl.DataFrame({"Opened": ["Jun 5, 2024 1:00PM", "2024-06-04 13:00:00"]})

    selected = select_strike_ledger_trades(ledger, accepted)

    assert selected.trades.equals(
        trades.slice(1).with_columns(pl.Series("trade_index", [0, 1]))
    )
    assert selected.dates == days
    assert selected.path == ledger.path
    assert selected.option_type == ledger.option_type


class _OfflineMarket:
    """Serve timestamp-keyed quotes and record the requested sessions and contracts."""

    def __init__(self, chains, settlement, paths=(), daily=(), *, spot=100.0):
        self.chains = chains
        self.settlement = settlement
        self.paths = paths
        self.daily = daily
        self.spot = spot
        self.entry_requests = []
        self.path_requests = []
        self.needs_daily = []

    def load_entries(self, trades, *, needs_daily_closes):
        self.needs_daily.append(needs_daily_closes)
        self.entry_requests.extend(trades.iter_rows(named=True))
        quotes, closes = [], []
        for index, opened in trades.select("trade_index", "opened").iter_rows():
            quotes.extend(
                (index, strike, bid, ask, delta, self.spot)
                for strike, bid, ask, delta in self.chains[opened.date()]
            )
            closes.append((index, self.settlement[opened.date()]))
        return StrikeEntryMarket(
            pl.DataFrame(
                quotes,
                schema={
                    "trade_index": pl.Int64,
                    "strike": pl.Float64,
                    "bid": pl.Float64,
                    "ask": pl.Float64,
                    "delta": pl.Float64,
                    "underlying_price": pl.Float64,
                },
                orient="row",
            ),
            pl.DataFrame(
                closes,
                schema={"trade_index": pl.Int64, "price": pl.Float64},
                orient="row",
            ),
            pl.DataFrame(self.daily, schema=_DAILY_SCHEMA, orient="row"),
        )

    def load_paths(self, contracts):
        self.path_requests.extend(contracts.iter_rows(named=True))
        indices = {
            (opened.date(), strike): index
            for index, opened, strike in contracts.select(
                "trade_index", "opened", "strike"
            ).iter_rows()
        }
        rows = [
            (indices[(stamp.date(), strike)], stamp, strike, bid, ask)
            for stamp, strike, bid, ask in self.paths
            if (stamp.date(), strike) in indices
        ]
        return pl.DataFrame(
            rows,
            schema={
                "trade_index": pl.Int64,
                "datetime": pl.Datetime("us"),
                "strike": pl.Float64,
                "bid": pl.Float64,
                "ask": pl.Float64,
            },
            orient="row",
        )


@pytest.fixture
def prepare_run(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA_FOLDER", str(tmp_path))
    source = tmp_path / "results" / "portfolios" / "sample" / "option.csv"
    source.parent.mkdir(parents=True)
    config = tmp_path / "grid.yaml"

    def run(
        days,
        kind,
        financing,
        first,
        second,
        market,
        *,
        stops=(None,),
        targets=(None,),
        **kwargs,
    ):
        pl.DataFrame(
            {
                "Opened": [f"{day} 13:00:00" for day in days],
                "Symbol": [" spx "] * len(days),
                "Type": [kind] * len(days),
                "Closed": ["ignored"] * len(days),
                "Exp": ["ignored"] * len(days),
                "Legs": ["ignored"] * len(days),
                "Quantity": [-9] * len(days),
            }
        ).write_csv(source)
        grid = {
            "first_leg": {financing: first},
            "stop_loss": stops if isinstance(stops, dict) else list(stops),
            "profit_target": targets if isinstance(targets, dict) else list(targets),
        }
        if second is not None:
            grid["second_leg"] = {financing: second}
        config.write_text(yaml.safe_dump(grid), encoding="utf-8")
        return optimize_strike_selection_from_csv(
            "sample",
            "option",
            config_file=config,
            market_data_source=market,
            metric=lambda daily: daily.sum(dim=1),
            device="cpu",
            batch_size=2,
            show_progress=False,
            **kwargs,
        )

    return run


@pytest.mark.parametrize(
    "kind,credit,spread,sign,method",
    [
        ("Short Put Spread", True, True, -1, "delta"),
        ("shortcallspread", True, True, 1, "delta"),
        ("Long Put Spread", False, True, -1, "percent"),
        ("Long Call Spread", False, True, 1, "percent"),
        ("Long Put", False, False, -1, "percent"),
        ("Long Call", False, False, 1, "percent"),
    ],
)
def test_all_six_strategy_types_price_selected_contracts_at_expiration(
    prepare_run, kind, credit, spread, sign, method
):
    day = date(2024, 6, 3)
    right = "call" if sign == 1 else "put"
    side = "short" if credit else "long"
    opposite = "long" if credit else "short"
    first_strike, wing = 100 + sign, 100 + 6 * sign
    market = _OfflineMarket(
        {
            day: [
                (100 + 3 * sign, 0.8, 1.0, 0.32 * sign),
                (wing, 0.4, 0.6, 0.2 * sign),
                (first_strike, 1.8, 2.2, 0.4 * sign),
                (100 - sign, 3.0, 3.2, 0.6 * sign),
            ]
        },
        {day: 100 + 4 * sign},
    )
    target = 0.4 if method == "delta" else 1
    result = prepare_run(
        [day],
        kind,
        "credit" if credit else "debit",
        {method: [target]},
        {"offset": [5]} if spread else None,
        market,
    )
    expected_legs = f"{side} {right} {first_strike}"
    if spread:
        expected_legs += f" / {opposite} {right} {wing}"
    entry = 1.5 if spread else 2.0
    risk = 5 - entry if credit else entry
    profit = entry - 3 if credit else 3 - entry

    assert result.first_leg == StrikeMethod(method, target)
    assert result.second_leg == (StrikeMethod("offset", 5) if spread else None)
    assert result.trades["Legs"].to_list() == [expected_legs]
    assert result.trades["Quantity"].to_list() == [1]
    assert result.trades["Closed"].to_list() == ["2024-06-03 16:00:00"]
    assert result.trades["Exit Reason"].to_list() == ["expiration"]
    assert result.trades["Open Price"].to_list() == pytest.approx([entry])
    assert result.trades["Close Price"].to_list() == pytest.approx([3.0])
    assert result.trades["P/L"].to_list() == pytest.approx([profit * 100])
    assert result.trades["Risk"].to_list() == pytest.approx([risk * 100])
    assert result.objective_value == pytest.approx(profit / risk * 100)
    assert result.valid_strike_selections == result.evaluated == 1
    assert market.needs_daily == [False]
    assert not market.path_requests


@pytest.mark.parametrize("right,sign,decoy", [("call", 1, 115.5), ("put", -1, 85.5)])
def test_wing_percentage_applies_to_underlying_and_moves_away_from_itm_leg(
    prepare_run, right, sign, decoy
):
    day = date(2024, 6, 3)
    first, wing = 100 + 10 * sign, 100 + 15 * sign
    market = _OfflineMarket(
        {
            day: [
                (first, 1.8, 2.2, 0.4 * sign),
                (wing, 0.4, 0.6, 0.2 * sign),
                (decoy, 0.5, 0.7, 0.2 * sign),
            ]
        },
        {day: 100 + 16 * sign},
    )
    result = prepare_run(
        [day],
        f"Long {right} Spread",
        "debit",
        {"percent": [10]},
        {"percent": [5]},
        market,
    )

    assert result.trades["Legs"].to_list() == [
        f"long {right} {first} / short {right} {wing}"
    ]
    assert result.trades["Close Price"].to_list() == pytest.approx([5.0])


def test_search_picks_stop_and_target_with_separate_slippage_and_ignores_stale_marks(
    prepare_run, tmp_path
):
    target_day, stop_day, expiration = (
        date(2024, 6, 3),
        date(2024, 6, 5),
        date(2024, 6, 6),
    )
    days = [target_day, stop_day, expiration]
    path_specs = [
        # Entry-time and fractional observations cannot trigger an exit.
        (target_day, 0, 0, 100, 0.25),
        (target_day, 0, 0, 105, 0.25),
        (target_day, 1, 30, 100, 0.25),
        (target_day, 1, 30, 105, 0.25),
        # A missing wing prevents a trigger on a single leg's quote.
        (target_day, 1, 0, 100, 0.25),
        (target_day, 2, 0, 100, 0.75),
        (target_day, 2, 0, 105, 0.25),
        (target_day, 3, 0, 100, 5.0),
        (target_day, 3, 0, 105, 0.25),
        (stop_day, 1, 0, 100, 4.25),
        (stop_day, 1, 0, 105, 0.25),
        # The 16:00 mark must be ignored in favor of intrinsic settlement.
        (expiration, 180, 0, 100, 5.0),
        (expiration, 180, 0, 105, 0.25),
    ]
    market = _OfflineMarket(
        {day: [(100, 2.9, 3.1, 0.4), (105, 0.9, 1.1, 0.2)] for day in days},
        {target_day: 110.0, stop_day: 110.0, expiration: 99.0},
        [
            (
                datetime.combine(day, datetime.min.time())
                + timedelta(hours=13, minutes=minute, seconds=second),
                strike,
                price,
                price,
            )
            for day, minute, second, strike, price in path_specs
        ],
    )
    output = tmp_path / "winning.csv"
    result = prepare_run(
        days,
        "Short Call Spread",
        "credit",
        {"delta": [0.4]},
        {"offset": [4, 5]},
        market,
        stops=(-100, None),
        targets=(50, None),
        entry_slippage=0.25,
        stop_loss_slippage=0.25,
        profit_taking_slippage=0.1,
        profit_target_limit=False,
        output_csv=output,
    )

    # Four-point offset fails exactly. The five-point spread credits 1.75 points.
    assert result.second_leg == StrikeMethod("offset", 5)
    assert (result.stop_loss, result.profit_target) == (-100, 50)
    assert result.valid_strike_selections == 1
    assert result.evaluated == 4
    assert result.trades["Closed"].to_list() == [
        "2024-06-03 13:02:00",
        "2024-06-05 13:01:00",
        "2024-06-06 16:00:00",
    ]
    assert result.trades["Exit Reason"].to_list() == [
        "profit_target",
        "stop_loss",
        "expiration",
    ]
    assert result.trades["Close Price"].to_list() == pytest.approx([0.6, 4.25, 0.0])
    assert result.trades["P/L"].to_list() == pytest.approx([115.0, -250.0, 175.0])
    assert result.trades["Risk"].to_list() == pytest.approx([325.0] * 3)
    expected = [115.0 / 325 * 100, 0.0, -250.0 / 325 * 100, 175.0 / 325 * 100]
    assert result.trades["ROR"].to_list() == pytest.approx(
        [expected[0], expected[2], expected[3]]
    )
    assert result.daily_results["ror_pct"].to_list() == pytest.approx(expected)
    assert result.daily_results["traded"].to_list() == [True, False, True, True]
    assert result.objective_value == pytest.approx(sum(expected))
    assert result.output_csv == output
    exported = pl.read_csv(output, infer_schema=False)
    assert exported["Legs"].to_list() == result.trades["Legs"].reverse().to_list()
    assert exported.select(
        "Opened", "Quantity", "Close Price", "P/L", "Risk", "ROR"
    ).rows() == [
        ("2024-06-06 13:00:00", "1", "0.00", "175.00", "325.00", "53.85"),
        ("2024-06-05 13:00:00", "1", "4.25", "-250.00", "325.00", "-76.92"),
        ("2024-06-03 13:00:00", "1", "0.60", "115.00", "325.00", "35.38"),
    ]
    assert {(row["trade_index"], row["strike"]) for row in market.path_requests} == {
        (index, strike) for index in range(3) for strike in (100, 105)
    }
    assert len(market.path_requests) == 6


@pytest.mark.parametrize(
    "failure,quotes",
    [
        ("zero_leg_bid", [(100, 1.8, 2.2, 0.4), (105, 0.0, 0.5, 0.2)]),
        ("negative_net_bid", [(100, 1.8, 2.2, 0.4), (105, 1.0, 1.9, 0.2)]),
        ("low_mid", [(100, 0.28, 0.30, 0.4), (105, 0.20, 0.22, 0.2)]),
        ("wide_spread", [(100, 1.0, 3.5, 0.4), (105, 0.2, 0.4, 0.2)]),
        ("inverted_strikes", [(100, 1.8, 2.2, 0.4), (95, 0.4, 0.6, 0.2)]),
    ],
)
def test_failed_entry_is_a_zero_day_and_failure_limit_is_inclusive(
    prepare_run, failure, quotes
):
    days = [date(2024, 6, day) for day in range(3, 8)]
    chains = {day: [(100, 1.8, 2.2, 0.4), (105, 0.4, 0.6, 0.2)] for day in days}
    chains[days[2]] = quotes
    market = _OfflineMarket(chains, dict.fromkeys(days, 99.0))
    args = (
        days,
        "Short Call Spread",
        "credit",
        {"delta": [0.4]},
        {"delta": [0.2]},
        market,
    )
    result = prepare_run(*args, max_invalid_fraction=0.20)

    assert result.trades.height == 4, failure
    assert result.daily_results["traded"].to_list() == [True, True, False, True, True]
    assert result.daily_results["ror_pct"][2] == 0.0
    with pytest.raises(ValueError, match="No strike selection passed"):
        prepare_run(*args, max_invalid_fraction=0.199)


def test_max_mid_price_limits_the_net_quote_before_entry_slippage(prepare_run):
    days = [date(2024, 6, 3), date(2024, 6, 4)]
    market = _OfflineMarket(
        {
            day: [(400, mid - 0.125, mid + 0.125, 0.4), (520, 0.875, 1.125, 0.2)]
            for day, mid in zip(days, (101, 102), strict=True)
        },
        dict.fromkeys(days, 515.0),
        spot=500.0,
    )
    args = (
        days,
        "Long Call Spread",
        "debit",
        {"delta": [0.4]},
        {"offset": [120]},
        market,
    )
    capped = prepare_run(
        *args, max_mid_price=100, max_invalid_fraction=0.5, entry_slippage=0.25
    )
    default = prepare_run(*args, entry_slippage=0.25)

    assert capped.daily_results["traded"].to_list() == [True, False]
    assert capped.trades["Open Price"].to_list() == [100.25]
    assert default.daily_results["traded"].to_list() == [True, True]
    assert default.trades["Open Price"].to_list() == [100.25, 101.25]


@pytest.mark.parametrize(
    "kind,financing,spread,second_mid,risk_cap",
    [
        ("Short Call Spread", "credit", True, 2.75, 325.0),
        ("Long Call Spread", "debit", True, 3.25, 225.0),
        ("Long Call", "debit", False, 3.25, 325.0),
    ],
)
def test_max_risk_caps_filled_dollar_risk_before_fees(
    prepare_run, kind, financing, spread, second_mid, risk_cap
):
    days = [date(2024, 6, 3), date(2024, 6, 4)]
    chains = {
        day: [(100, mid - 0.125, mid + 0.125, 0.4)]
        for day, mid in zip(days, (3.0, second_mid), strict=True)
    }
    if spread:
        for quotes in chains.values():
            quotes.append((105, 0.875, 1.125, 0.2))
    market = _OfflineMarket(chains, dict.fromkeys(days, 104.0))
    result = prepare_run(
        days,
        kind,
        financing,
        {"delta": [0.4]},
        {"offset": [5]} if spread else None,
        market,
        entry_slippage=0.25,
        fees_per_leg=0.4,
        max_invalid_fraction=0.5,
        max_risk=risk_cap,
    )

    assert result.daily_results["traded"].to_list() == [True, False]
    assert result.trades["Risk"].to_list() == [risk_cap]


@pytest.mark.parametrize(
    "limit,cap",
    [
        ("max_mid_price", -1.0),
        ("max_mid_price", float("inf")),
        ("max_mid_price", 0.1),
        ("max_risk", -1.0),
        ("max_risk", float("nan")),
    ],
)
def test_invalid_entry_caps_fail_before_loading_quotes(prepare_run, limit, cap):
    day = date(2024, 6, 3)
    market = _OfflineMarket({}, {})

    with pytest.raises(ValueError, match=limit):
        prepare_run(
            [day],
            "Long Call",
            "debit",
            {"delta": [0.4]},
            None,
            market,
            **{limit: cap},
        )
    assert not market.entry_requests


def test_half_day_is_never_loaded_but_remains_a_zero_market_session(prepare_run):
    wed, half, mon = date(2024, 11, 27), date(2024, 11, 29), date(2024, 12, 2)
    market = _OfflineMarket(
        {day: [(100, 0.9, 1.1, 0.5)] for day in (wed, mon)},
        {wed: 102.0, mon: 103.0},
    )
    result = prepare_run(
        [mon, half, wed], "Long Call", "debit", {"delta": [0.5]}, None, market
    )

    assert [row["opened"].date() for row in market.entry_requests] == [wed, mon]
    assert result.daily_results["date"].to_list() == [wed, half, mon]
    assert result.daily_results["ror_pct"].to_list() == pytest.approx(
        [100.0, 0.0, 200.0]
    )
    assert result.trades.height == 2


def _alternating_closes(dates):
    closes = []
    close = 1000.0
    for index, stamp in enumerate(dates):
        closes.append(("SPX", stamp, close))
        close *= 1.1 if index % 2 == 0 else 0.9
    return closes


@pytest.mark.parametrize("right,sign", [("call", 1), ("put", -1)])
def test_std30_offsets_the_spot_by_thirty_completed_returns(prepare_run, right, sign):
    day = date(2024, 6, 3)
    dates = _nyse_market_dates(date(2024, 3, 1), day)["date"].to_list()
    closes = _alternating_closes(dates[-32:-1])
    history = closes + [("SPX", dates[-33], 10000.0), ("SPX", day, 10000.0)]
    # Alternating +10% / -10% returns give about 10.17% sample deviation.
    strike = 200 + sign * 10
    market = _OfflineMarket(
        {
            day: [
                (candidate, 1.9, 2.1, sign * 0.5)
                for candidate in (170, 195, 200, 205, 230, strike)
            ]
        },
        {day: 200 + sign * 15},
        daily=history,
        spot=200.0,
    )
    args = ([day], f"Long {right}", "debit", {"std30": [0.5]}, None, market)
    result = prepare_run(*args)

    assert market.needs_daily == [True]
    assert result.trades["Legs"].to_list() == [f"long {right} {strike}"]
    assert result.trades["Close Price"].to_list() == pytest.approx([5.0])
    for missing in (dates[-32], dates[-10]):
        market.daily = [row for row in history if row[1] != missing]
        with pytest.raises(ValueError, match="No strike selection passed"):
            prepare_run(*args)


@pytest.mark.parametrize("right,sign", [("call", 1), ("put", -1)])
@pytest.mark.parametrize(
    "side,financing,first,second,first_offset,second_offset",
    [
        ("short", "credit", -0.5, -0.25, -10, -5),
        ("long", "debit", 0.5, 1.0, 10, 20),
    ],
)
def test_second_std30_uses_the_underlying_and_a_larger_multiplier(
    prepare_run,
    right,
    sign,
    side,
    financing,
    first,
    second,
    first_offset,
    second_offset,
):
    day = date(2024, 6, 3)
    dates = _nyse_market_dates(date(2024, 3, 1), day)["date"].to_list()
    first_strike = 200 + sign * first_offset
    second_strike = 200 + sign * second_offset
    relative_decoy = 200 + sign * (first_offset + second_offset)
    market = _OfflineMarket(
        {
            day: [
                (first_strike, 3.9, 4.1, sign * 0.5),
                (second_strike, 0.9, 1.1, sign * 0.3),
                (relative_decoy, 0.9, 1.1, sign * 0.2),
            ]
        },
        {day: 200 - sign * 25},
        daily=_alternating_closes(dates[-32:-1]),
        spot=200.0,
    )
    result = prepare_run(
        [day],
        f"{side} {right} spread",
        financing,
        {"std30": [first]},
        {"std30": [first - 0.01, first, second]},
        market,
    )

    wing = "long" if side == "short" else "short"
    assert result.trades["Legs"].to_list() == [
        f"{side} {right} {first_strike} / {wing} {right} {second_strike}"
    ]
    assert result.second_leg == StrikeMethod("std30", second)
    assert result.evaluated == 1
