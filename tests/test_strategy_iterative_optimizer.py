"""Run both optimization stages against a small offline option market."""

from dataclasses import replace
from datetime import date, datetime, time
from unittest.mock import Mock

import polars as pl
import pytest
import torch
import yaml

from ifera.settings import settings
from ifera.strategy_optimization import (
    StrikeMethod,
    iterative_optimizer,
    optimize_iterative_strategy_from_csv,
)
from ifera.strategy_optimization._data import MarketData
from ifera.strategy_optimization._evaluation import OptimizationMode
from ifera.strategy_optimization._strike_selection import load_strike_ledger
from ifera.strategy_optimization.iterative_optimizer import (
    _format_strike_selection,
    _shared_optimizer_parameters,
    _update_iteration_progress,
)
from ifera.strategy_optimization.optimizer import _StrategyDNFOptimizer
from ifera.strategy_optimization.strike_optimizer import (
    StrikeGridConfiguration,
    _recalculate_strike_trades,
)
from tests.test_strategy_optimization_simplification import _seed_population
from tests.test_strategy_strike_optimizer import _OfflineMarket

_MONDAY = date(2024, 6, 3)
_THURSDAY = date(2024, 6, 6)
_MARKET_DATES = tuple(date(2024, 6, day) for day in range(3, 7))
_ENTRY_SLIPPAGE = 0.0073
_FEE = 1.2367


class _EntryMarket:
    """Supply entry observations and record the cohorts sent to the filter."""

    def __init__(self):
        self.cohorts = []
        self.market = MarketData(
            pl.DataFrame(
                {
                    "symbol": ["SPX", "SPX"],
                    "datetime": [
                        datetime.combine(day, time(13)) for day in (_MONDAY, _THURSDAY)
                    ],
                    "price": [100.0, 100.0],
                }
            ),
            pl.DataFrame(schema={"trade_index": pl.Int64}),
        )

    def load(self, data, lookback_days=400):
        self.cohorts.append((data.trades["opened"].dt.date().to_list(), data.dates))
        return self.market


@pytest.fixture
def iterative_market(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA_FOLDER", str(tmp_path))
    source = tmp_path / "results" / "portfolios" / "sample" / "option.csv"
    source.parent.mkdir(parents=True)
    pl.DataFrame(
        {
            "Opened": [f"{_THURSDAY} 13:00:00", f"{_MONDAY} 13:00:00"],
            "Symbol": ["SPX", "SPX"],
            "Type": ["Long Call", "Long Call"],
        }
    ).write_csv(source)
    grid = tmp_path / "grid.yaml"
    grid.write_text(
        yaml.safe_dump(
            {
                "first_leg": {"debit": {"delta": [0.2, 0.4]}},
                "stop_loss": [None],
                "profit_target": [None],
            }
        ),
        encoding="utf-8",
    )
    features = tmp_path / "features.yaml"
    features.write_text(
        "features:\n  monday:\n    template: is_day\n    day: Monday\n"
        "  reward_risk:\n    template: position_reward_risk\n",
        encoding="utf-8",
    )
    chains = dict.fromkeys(
        (_MONDAY, _THURSDAY),
        [(100, 1.86851, 2.12251, 0.4), (101, 1.25123, 1.55123, 0.2)],
    )
    strike_market = _OfflineMarket(chains, {_MONDAY: 104.0, _THURSDAY: 100.5})
    entry_market = _EntryMarket()

    def metric(daily):
        assert daily.shape[1] == len(_MARKET_DATES)
        return daily.sum(dim=1) + 201

    def run(**overrides):
        options = {
            "config_file": grid,
            "features_file": features,
            "strike_market_data_source": strike_market,
            "strategy_market_data_source": entry_market,
            "optimizer_parameters": {
                "max_population": 2,
                "generations": 0,
                "max_conjunctions": 1,
            },
            "metric": metric,
            "entry_slippage": _ENTRY_SLIPPAGE,
            "fees_per_leg": _FEE,
            "device": "cpu",
            "show_progress": False,
            "show_plot": False,
        }
        return optimize_iterative_strategy_from_csv(
            "sample", "option", **(options | overrides)
        )

    return run, source, strike_market, entry_market


def test_iterative_optimizer_feeds_back_the_filtered_cohort_and_records_history(
    iterative_market, tmp_path, monkeypatch, capsys
):
    run, source, strike_market, entry_market = iterative_market
    source_bytes = source.read_bytes()
    _seed_population(
        monkeypatch, torch.tensor([[[1.0, 1.0], [0.0, 1.0]]]), torch.tensor([True])
    )
    destination = tmp_path / "output" / "winner.csv"
    history = destination.parent / "_optimizer_history"
    history.mkdir(parents=True)
    stale = history / "previous_run.csv"
    stale.write_text("stale", encoding="utf-8")

    strike, entry = run(
        max_iterations=5,
        output_csv=destination,
        preserve_history=True,
        show_progress=True,
        print_report=True,
    )

    assert entry_market.cohorts == [
        ([_MONDAY, _THURSDAY], _MARKET_DATES),
        ([_MONDAY, _THURSDAY], _MARKET_DATES),
    ]
    assert not stale.exists()
    rounds = sorted(history.iterdir())
    assert [path.name for path in rounds] == [
        "iteration_001",
        "iteration_002",
        "iteration_003",
    ]
    assert {path.name for path in rounds[0].iterdir()} == {"strike.csv", "results.pt"}
    for iteration in rounds[1:]:
        assert {path.name for path in iteration.iterdir()} == {
            "strike.csv",
            "entry_input.csv",
            "entry_filter.csv",
            "entry_filter.conditions.yaml",
            "results.pt",
        }
    first_strike, first_entry = torch.load(rounds[0] / "results.pt", weights_only=False)
    assert first_strike.first_leg.value == 0.4
    assert first_strike.trades.height == 2
    assert first_entry is None
    second_strike, second_entry = torch.load(
        rounds[1] / "results.pt", weights_only=False
    )
    assert second_entry.trades.height == 1
    assert second_entry.conditions == "Entry filter: (monday)"
    assert second_strike.objective_value > first_strike.objective_value
    assert second_strike.objective_value == strike.objective_value
    assert (
        second_entry.optimization.objective_value < entry.optimization.objective_value
    )
    assert pl.read_csv(rounds[0] / "strike.csv")["Opened"].to_list() == [
        f"{_THURSDAY} 13:00:00",
        f"{_MONDAY} 13:00:00",
    ]
    assert [row["opened"].date() for row in strike_market.entry_requests] == [
        _MONDAY,
        _THURSDAY,
        _MONDAY,
        _MONDAY,
        _THURSDAY,
        _MONDAY,
    ]
    assert strike.first_leg.value == 0.2
    assert entry.mode == OptimizationMode.ENTRY_FILTER
    assert entry.conditions == "Entry filter: (monday)"
    assert entry.trades["Reward/Risk"].null_count() == 1
    premium = (1.25123 + 1.55123) / 2 + _ENTRY_SLIPPAGE
    profit = (3.0 - premium) * 100 - _FEE
    assert strike.trades["Open Price"].item() == pytest.approx(premium)
    assert strike.trades["P/L"].item() == pytest.approx(profit)
    assert entry.trades["Open Price"].item() == pytest.approx(premium)
    assert entry.trades["P/L"].item() == pytest.approx(profit)
    entry_input = pl.read_csv(rounds[-1] / "entry_input.csv")
    assert entry_input.height == 2
    monday_input = entry_input.filter(pl.col("Opened").str.starts_with(str(_MONDAY)))
    assert monday_input["Open Price"].item() == pytest.approx(premium)
    assert monday_input["P/L"].item() == pytest.approx(profit)
    assert entry.daily_results["date"].to_list() == list(_MARKET_DATES)
    assert strike.daily_results["date"].to_list() == list(_MARKET_DATES)
    assert entry.daily_results["strategy_return"][0] == pytest.approx(
        profit / (premium * 100)
    )
    assert entry.statistics.market_days == len(_MARKET_DATES)
    assert strike.output_csv == destination
    assert entry.output_csv == destination
    assert entry.conditions_yaml.is_file()
    exported = pl.read_csv(destination, infer_schema=False)
    assert exported.select("Open Price", "P/L").row(0) == ("1.41", "157.91")
    assert destination.read_bytes() == (rounds[-1] / "strike.csv").read_bytes()
    assert source.read_bytes() == source_bytes
    captured = capsys.readouterr()
    assert captured.out.count("Combined portfolio statistics:") == 1
    assert captured.out.count("Strategy: sample/option") == 1
    assert captured.out.count("Winning strike selection:") == 1
    assert (
        "Winning strike selection: leg 1 delta=0.2, stop loss=off, profit target=off"
        in captured.out
    )
    assert "Strike selections" in captured.err
    assert "Strategy optimization" in captured.err
    assert "Iteration 3" in captured.err
    assert f"best={first_strike.objective_value:.6g}" in captured.err
    assert "Iteration 1: entry filter" not in captured.err
    updates = [line for line in captured.err.splitlines() if "Iteration " in line]
    assert any(
        "Iteration 1: strike selection" in line
        and "strike=delta(0.4) SL=off PT=off" in line
        and "entry=" not in line
        for line in updates
    )
    assert captured.err.index("Iteration 2: entry filter") < captured.err.index(
        "Iteration 2: strike selection"
    )
    assert "strike=delta(0.2) SL=off PT=off" in updates[-1]
    assert f"entry={entry.optimization.objective_value:.6g}" in updates[-1]
    assert all("strike=" not in line or "strike=delta(" in line for line in updates)


def test_strike_selection_summary_includes_both_legs_and_exit_percentages():
    winner = StrikeGridConfiguration(
        StrikeMethod("std30", -0.25), StrikeMethod("offset", 5.0), -50.0, 12.5
    )
    assert _format_strike_selection(winner) == (
        "leg 1 std30=-0.25, leg 2 offset=5, stop loss=-50%, profit target=12.5%"
    )
    assert _format_strike_selection(winner, compact=True) == (
        "std30(-0.25)/offset(5) SL=-50% PT=12.5%"
    )


def test_strike_selection_summary_names_the_exit_methods():
    winner = StrikeGridConfiguration(
        StrikeMethod("delta", 0.25),
        None,
        StrikeMethod("moneyness", -0.05),
        StrikeMethod("ror", 150.0),
    )
    assert _format_strike_selection(winner) == (
        "leg 1 delta=0.25, stop loss=moneyness(-0.05%), profit target=ror(150%)"
    )
    assert (
        _format_strike_selection(
            replace(winner, stop_loss=StrikeMethod("percent", -50.0)), compact=True
        )
        == "delta(0.25) SL=percent(-50%) PT=ror(150%)"
    )


def test_iteration_progress_keeps_strike_best_separate_from_current_entry_score():
    progress = Mock()
    _update_iteration_progress(progress, 2, best=3.5, stage="entry filter")
    progress.set_postfix.assert_called_once_with({})

    summary = "delta(0.3) SL=-50% PT=off"
    _update_iteration_progress(
        progress, 2, best=3.5, stage="strike selection", strike=summary, entry=4.25
    )
    progress.set_description_str.assert_called_with(
        "Iteration 2: strike selection (best=3.5)", refresh=False
    )
    progress.set_postfix.assert_called_with({"strike": summary, "entry": "4.25"})


def test_one_iteration_only_selects_strikes_and_reports_the_baseline(
    iterative_market, tmp_path, capsys
):
    run, _, strike_market, entry_market = iterative_market

    strike, entry = run(max_iterations=1, features_file=tmp_path / "missing.yaml")

    assert entry is None
    assert strike.first_leg.value == 0.4
    assert len(strike_market.entry_requests) == 2
    assert entry_market.cohorts == []
    assert pl.read_csv(strike.output_csv).height == 2
    assert not (strike.output_csv.parent / "_optimizer_history").exists()
    report = capsys.readouterr().out
    assert report.count("Combined portfolio statistics:") == 1
    assert report.count("Winning strike selection: leg 1 delta=0.4") == 1


def test_empty_entry_filter_returns_the_last_completed_iteration(
    iterative_market, tmp_path, monkeypatch, capsys
):
    run, _, strike_market, entry_market = iterative_market
    _seed_population(
        monkeypatch,
        torch.tensor([[[1.0, 1.0], [0.0, 1.0]]]),
        torch.tensor([False]),
    )

    strike, entry = run(
        output_csv=tmp_path / "winner.csv", preserve_history=True, print_report=False
    )

    assert strike.trades.height == 2
    assert entry is None
    assert len(strike_market.entry_requests) == 2
    assert len(entry_market.cohorts) == 1
    assert pl.read_csv(strike.output_csv).height == 2
    history = tmp_path / "_optimizer_history"
    assert list(history.iterdir()) == [history / "iteration_001"]
    assert capsys.readouterr().out == ""


def test_last_strike_sets_final_trades_and_report_after_entry_filtering(
    iterative_market, tmp_path, monkeypatch, capsys
):
    run, _, _, _ = iterative_market
    _seed_population(
        monkeypatch, torch.tensor([[[1.0, 1.0], [0.0, 1.0]]]), torch.tensor([True])
    )
    destination = tmp_path / "winner.csv"

    strike, entry = run(max_iterations=2, output_csv=destination, preserve_history=True)

    assert entry.trades["Open Price"].item() == pytest.approx(
        (1.86851 + 2.12251) / 2 + _ENTRY_SLIPPAGE
    )
    assert strike.first_leg.value == 0.2
    assert strike.objective_value > entry.optimization.objective_value
    assert strike.output_csv == destination
    folder = tmp_path / "_optimizer_history" / "iteration_002"
    assert destination.read_bytes() == (folder / "strike.csv").read_bytes()
    assert destination.read_bytes() != (folder / "entry_filter.csv").read_bytes()
    assert (
        entry.conditions_yaml.read_bytes()
        == (folder / "entry_filter.conditions.yaml").read_bytes()
    )
    report = capsys.readouterr().out
    assert entry.conditions in report
    assert f"Ending equity: {1 + strike.trades['ROR'].item() / 100:.4f}" in report


@pytest.mark.parametrize("max_iterations", [1, 2])
def test_ignore_fees_for_output_only_changes_the_explicit_final_csv(
    iterative_market, tmp_path, monkeypatch, capsys, max_iterations
):
    run, _, _, _ = iterative_market
    _seed_population(
        monkeypatch, torch.tensor([[[1.0, 1.0], [0.0, 1.0]]]), torch.tensor([True])
    )
    destination = tmp_path / "winner.csv"
    options = {
        "max_iterations": max_iterations,
        "output_csv": destination,
        "preserve_history": True,
    }
    net_strike, net_entry = run(**options)
    net_report = capsys.readouterr().out
    net_csv = destination.read_bytes()
    strike, entry = run(**options, ignore_fees_for_output=True)

    assert capsys.readouterr().out == net_report
    assert strike.trades.equals(net_strike.trades)
    assert strike.daily_results.equals(net_strike.daily_results)
    assert strike.objective_value == net_strike.objective_value
    if net_entry is None:
        assert entry is None
    else:
        assert entry.trades.equals(net_entry.trades)
        assert (
            entry.optimization.objective_value == net_entry.optimization.objective_value
        )
    history = tmp_path / "_optimizer_history" / f"iteration_{max_iterations:03d}"
    assert (history / "strike.csv").read_bytes() == net_csv
    exported = pl.read_csv(destination)
    gross_profit = strike.trades["P/L"] + _FEE
    gross_ror = gross_profit / strike.trades["Risk"] * 100
    assert exported["P/L"].to_list() == pytest.approx(
        gross_profit.reverse().to_list(), abs=0.005
    )
    assert exported["ROR"].to_list() == pytest.approx(
        gross_ror.reverse().to_list(), abs=0.005
    )


def test_ignore_fees_for_output_keeps_default_iterative_csv_net(iterative_market):
    run, _, _, _ = iterative_market
    strike, _ = run(max_iterations=1, print_report=False, ignore_fees_for_output=True)
    exported = pl.read_csv(strike.output_csv)
    assert exported["P/L"].to_list() == pytest.approx(
        strike.trades["P/L"].reverse().to_list(), abs=0.005
    )


def _seed_monday_then_thursday(monkeypatch):
    """Make each round's random population prefer a different session."""
    monday_values = iter((1.0, 0.0))

    def initialize(_optimizer, population, _generator):
        monday = next(monday_values, 0.0)
        bounds = population.bounds.new_tensor([[[monday, monday], [0.0, 1.0]]])
        population.bounds.copy_(bounds.expand_as(population.bounds))
        population.active.fill_(True)

    monkeypatch.setattr(_StrategyDNFOptimizer, "_initialize", initialize)


@pytest.mark.parametrize("preserve_best_filters", [False, True])
def test_iterative_optimizer_can_keep_the_previous_dnf_in_the_population(
    iterative_market, tmp_path, monkeypatch, preserve_best_filters
):
    run, _, _, _ = iterative_market
    _seed_monday_then_thursday(monkeypatch)
    destination = tmp_path / "winner.csv"
    options = {"preserve_best_filters": True} if preserve_best_filters else {}

    strike, entry = run(
        max_iterations=3,
        output_csv=destination,
        preserve_history=True,
        print_report=False,
        **options,
    )

    _, first_entry = torch.load(
        tmp_path / "_optimizer_history" / "iteration_002" / "results.pt",
        weights_only=False,
    )
    assert first_entry.conditions == "Entry filter: (monday)"
    if preserve_best_filters:
        assert strike.first_leg.value == 0.2
        torch.testing.assert_close(
            entry.optimization.bounds, first_entry.optimization.bounds
        )
        torch.testing.assert_close(
            entry.optimization.active_conjunctions,
            first_entry.optimization.active_conjunctions,
        )
        assert (
            entry.optimization.objective_value
            > first_entry.optimization.objective_value
        )
    else:
        assert entry.conditions != first_entry.conditions
        assert (
            entry.optimization.objective_value
            < first_entry.optimization.objective_value
        )


@pytest.mark.parametrize("scores", [(2, 2), (3, 2), (1, 3, 2), (1, 3, 3)])
def test_iterative_optimizer_continues_only_when_the_strike_objective_improves(
    iterative_market, tmp_path, monkeypatch, scores
):
    run, _, _, entry_market = iterative_market
    _seed_monday_then_thursday(monkeypatch)
    destination = tmp_path / "winner.csv"

    def metric(daily):
        traded = daily != 0
        return torch.where(
            traded.sum(dim=1) == 1,
            torch.where(traded[:, 0], 1.5, 2.0),
            1.0,
        )

    # Control the strike scores independently of the improving entry scores.
    optimize_strikes = iterative_optimizer._optimize_strike_ledger
    objectives = iter(scores)

    def search(ledger, **options):
        result = optimize_strikes(ledger, **options)
        return replace(result, objective_value=next(objectives))

    monkeypatch.setattr(iterative_optimizer, "_optimize_strike_ledger", search)

    strike, entry = run(
        metric=metric,
        max_iterations=5,
        output_csv=destination,
        preserve_history=True,
        print_report=False,
    )

    history = tmp_path / "_optimizer_history"
    rounds = len(scores)
    assert sorted(path.name for path in history.iterdir()) == [
        f"iteration_{number:03d}" for number in range(1, rounds + 1)
    ]
    assert len(entry_market.cohorts) == rounds - 1
    assert strike.objective_value == scores[-1]
    assert entry.optimization.objective_value == (2.0 if rounds == 3 else 1.5)
    searched = _THURSDAY if rounds == 3 else _MONDAY
    assert strike.trades["Opened"].to_list() == [f"{searched} 13:00:00"]
    assert pl.read_csv(destination)["Opened"].to_list() == [f"{searched} 13:00:00"]


def test_iterative_optimizer_requires_an_explicit_output_to_preserve_history(
    iterative_market,
):
    run, _, strike_market, _ = iterative_market

    with pytest.raises(ValueError, match="preserve_history requires.*output_csv"):
        run(preserve_history=True)

    assert strike_market.entry_requests == []


def test_shared_optimizer_parameters_keep_nested_options():
    nested = {"device": "cpu", "memory_fraction": 0.25, "generations": 2}

    parameters = _shared_optimizer_parameters(nested, None, None)

    assert parameters == nested | {"device": torch.device("cpu")}
    assert nested["device"] == "cpu"


@pytest.mark.parametrize(
    "device,memory_fraction,parameter",
    [("cuda", 0.25, "device"), ("cpu", 0.5, "memory_fraction")],
)
def test_shared_optimizer_parameters_reject_conflicting_values(
    device, memory_fraction, parameter
):
    with pytest.raises(
        ValueError, match=rf"{parameter} must match optimizer_parameters"
    ):
        _shared_optimizer_parameters(
            {"device": "cpu", "memory_fraction": 0.25}, device, memory_fraction
        )


def test_recalculating_a_fixed_strike_preserves_trade_limits_and_exit_settings(
    iterative_market,
):
    _, _, strike_market, _ = iterative_market
    strike_market.chains[_THURSDAY] = [(101, 1.0, 4.0, 0.2)]
    strike_market.paths = [(datetime.combine(_MONDAY, time(13, 1)), 101, 2.95, 3.05)]
    ledger = load_strike_ledger("sample", "option", None, None)
    configuration = StrikeGridConfiguration(StrikeMethod("delta", 0.2), None, -50, 50)

    trades = _recalculate_strike_trades(
        ledger,
        configuration,
        metric=lambda _: pytest.fail(
            "Fixed configuration should bypass the search metric"
        ),
        max_bid_ask_spread=2.0,
        max_invalid_fraction=0.0,
        max_win_rate=0.5,
        entry_slippage=_ENTRY_SLIPPAGE,
        fees_per_leg=_FEE,
        market_data_source=strike_market,
        device="cpu",
    )

    premium = (1.25123 + 1.55123) / 2 + _ENTRY_SLIPPAGE
    assert trades["Opened"].to_list() == [f"{_MONDAY} 13:00:00"]
    assert trades["Closed"].to_list() == [f"{_MONDAY} 13:01:00"]
    assert trades["Exit Reason"].item() == "profit_target"
    assert trades["P/L"].item() == pytest.approx(premium * 50 - 2 * _FEE)
