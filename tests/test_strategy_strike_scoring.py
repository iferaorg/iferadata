"""Stop/target grids honor temporal ordering, accounting, and batch boundaries."""

import math
from itertools import product

import pytest
import torch

from ifera.strategy_optimization._strike_config import StrikeMethod
from ifera.strategy_optimization._strike_scoring import (
    EXPIRED,
    PROFIT_TARGET,
    STOP_LOSS,
    StrikePaths,
    _first_hits,
    score_exit_grid,
)
from ifera.strategy_optimization.metrics import annualized_return


def _paths(
    marks,
    entries,
    expiration,
    trade_days,
    *,
    credit=False,
    risk=None,
    fees_per_side=0.0,
    moneyness=None,
):
    return StrikePaths(
        minute_marks=torch.tensor(marks, dtype=torch.float64),
        entry_price=torch.tensor(entries, dtype=torch.float64),
        risk=torch.tensor(risk if risk is not None else entries, dtype=torch.float64),
        expiration_price=torch.tensor(expiration, dtype=torch.float64),
        trade_days=torch.tensor(trade_days, dtype=torch.long),
        market_days=5,
        credit=credit,
        fees_per_side=fees_per_side,
        moneyness=(
            None if moneyness is None else torch.tensor(moneyness, dtype=torch.float64)
        ),
    )


def _assert_values(actual, expected):
    torch.testing.assert_close(actual, torch.as_tensor(expected, dtype=actual.dtype))


def test_debit_uses_first_available_trigger_and_expiration_without_slippage():
    paths = _paths(
        [[math.nan, 1.0, 4.0], [3.0, 0.5, 1.3], [1.1, math.nan, 1.2]],
        [2.0, 2.0, 1.0],
        [8.0, 0.0, 0.5],
        [0, 2, 3],
    )
    winner = score_exit_grid(
        paths,
        (-50.0,),
        (50.0,),
        lambda daily: daily.sum(dim=1),
        stop_loss_slippage=0.1,
        profit_taking_slippage=0.2,
        profit_target_limit=False,
    )

    _assert_values(winner.exit_price, [0.9, 2.8, 0.5])
    _assert_values(winner.profit, [-1.1, 0.8, -0.5])
    _assert_values(winner.ror, [-55.0, 40.0, -50.0])
    _assert_values(winner.daily_ror, [-55.0, 0.0, 40.0, -50.0, 0.0])
    _assert_values(winner.exit_indices, [1, 0, -1])
    _assert_values(winner.exit_reason, [STOP_LOSS, PROFIT_TARGET, EXPIRED])
    assert winner.objective_value == pytest.approx(-65.0)


def test_credit_thresholds_use_received_premium_and_ror_uses_spread_risk():
    paths = _paths(
        [[2.625, 0.5], [0.4, 2.0], [math.nan, 2.0]],
        [1.75, 0.8, 1.8],
        [0.0, 0.0, 5.0],
        [0, 1, 4],
        credit=True,
        risk=[3.25, 4.2, 3.2],
    )
    winner = score_exit_grid(
        paths,
        (-50.0,),
        (50.0,),
        annualized_return,
        stop_loss_slippage=0.125,
        profit_taking_slippage=0.2,
        profit_target_limit=False,
    )

    _assert_values(winner.exit_price, [2.75, 0.6, 5.0])
    _assert_values(winner.profit, [-1.0, 0.2, -3.2])
    _assert_values(winner.ror, [-100.0 / 3.25, 20.0 / 4.2, -100.0])
    _assert_values(winner.exit_reason, [STOP_LOSS, PROFIT_TARGET, EXPIRED])
    assert winner.objective_value == pytest.approx(
        annualized_return(winner.daily_ror[None]).item()
    )


@pytest.mark.parametrize("limit", [False, True])
def test_credit_ror_uses_individual_risks_and_can_target_above_100_before_fees(limit):
    paths = _paths(
        [[2.6, 2.25], [0.25, 0.0], [3.2, 3.5], [0.0, 1.0]],
        [4.0, 3.0, 2.0, 2.0],
        [0.0, 0.0, 0.0, 0.5],
        [0, 1, 2, 3],
        credit=True,
        risk=[1.0, 2.0, 3.0, 3.0],
        fees_per_side=2.0,
    )
    stop = StrikeMethod("ror", -50)
    target = StrikeMethod("ror", 150)
    winner = score_exit_grid(
        paths,
        (stop,),
        (target,),
        lambda daily: daily.sum(dim=1),
        stop_loss_slippage=0.125,
        profit_taking_slippage=0.2,
        profit_target_limit=limit,
    )

    assert (winner.stop_loss, winner.profit_target) == (stop, target)
    _assert_values(winner.exit_indices, [1, 1, 1, -1])
    _assert_values(
        winner.exit_reason, [PROFIT_TARGET, PROFIT_TARGET, STOP_LOSS, EXPIRED]
    )
    target_prices = [2.5, 0.0] if limit else [2.45, 0.2]
    _assert_values(winner.exit_price, [*target_prices, 3.625, 0.5])
    target_profits = [1.46, 2.96] if limit else [1.51, 2.76]
    _assert_values(winner.profit, [*target_profits, -1.665, 1.48])


def test_moneyness_stop_requires_valid_mark_and_wins_simultaneous_target():
    paths = _paths(
        [[math.nan, 2.8, 3.0], [2.8, 2.9, 4.0], [2.1, 2.2, 2.3]],
        [2.0] * 3,
        [1.0] * 3,
        [0, 1, 2],
        moneyness=[
            [0.2, math.nan, -0.1],
            [-0.2, -0.10001, -0.2],
            [math.inf, math.nan, -0.3],
        ],
    )
    stop = StrikeMethod("moneyness", -0.1)
    winner = score_exit_grid(
        paths,
        (stop,),
        (StrikeMethod("percent", 50),),
        lambda daily: daily.sum(dim=1),
        stop_loss_slippage=0.1,
    )

    assert winner.stop_loss == stop
    _assert_values(winner.exit_indices, [2, 2, -1])
    _assert_values(winner.exit_reason, [STOP_LOSS, PROFIT_TARGET, EXPIRED])
    _assert_values(winner.exit_price, [2.9, 3.0, 1.0])


def test_mixed_exit_methods_share_grid_axes_in_stop_major_order():
    paths = _paths(
        [[4.25, 4.5, 3.25, 3.0, 0.0]],
        [4.0],
        [2.0],
        [0],
        credit=True,
        risk=[1.0],
        moneyness=[[-0.1, 0.0, 0.1, 0.12, 0.2]],
    )
    stops = (
        StrikeMethod("percent", -50),
        StrikeMethod("ror", -50),
        StrikeMethod("moneyness", 0.1),
        None,
    )
    targets = (StrikeMethod("percent", 25), StrikeMethod("ror", 25), None)
    scores = []

    def metric(daily):
        scores.extend(daily[:, 0].tolist())
        return daily.sum(dim=1)

    winner = score_exit_grid(paths, stops, targets, metric, batch_size=5)

    assert scores == [100, 25, 200, -50, -50, -50, 75, 75, 75, 100, 25, 200]
    assert winner.evaluated == 12
    assert winner.tied_indices.tolist() == [2, 11]
    assert (winner.stop_loss, winner.profit_target) == (stops[0], None)


def test_debit_percent_and_ror_have_identical_triggers_and_limit_prices():
    paths = _paths([[1.5], [0.5]], [1.1, 1.1], [1.0, 1.0], [0, 1])
    stops = (StrikeMethod("percent", -50), StrikeMethod("ror", -50))
    targets = (StrikeMethod("percent", 10), StrikeMethod("ror", 10))
    winner = score_exit_grid(paths, stops, targets, lambda daily: daily.sum(dim=1))

    assert winner.tied_indices.tolist() == [0, 1, 2, 3]
    _assert_values(winner.exit_price, [1.21, 0.5])
    _assert_values(winner.exit_reason, [PROFIT_TARGET, STOP_LOSS])


def test_ror_includes_decimal_threshold_even_after_subtraction_roundoff():
    paths = _paths([[0.20001, 0.2]], [1.0], [0.0], [0], credit=True, risk=[4.0])
    winner = score_exit_grid(
        paths, (None,), (StrikeMethod("ror", 20),), lambda daily: daily.sum(dim=1)
    )

    _assert_values(winner.exit_indices, [1])
    _assert_values(winner.exit_price, [0.2])


def test_debit_exit_methods_include_identical_decimal_boundaries():
    paths = _paths([[1.20999, 1.21], [0.20001, 0.2]], [1.1, 1.0], [0.0, 0.0], [0, 1])
    stops = (-80, StrikeMethod("percent", -80), StrikeMethod("ror", -80))
    targets = (10, StrikeMethod("percent", 10), StrikeMethod("ror", 10))
    winner = score_exit_grid(paths, stops, targets, lambda daily: daily.sum(dim=1))

    assert winner.tied_indices.tolist() == list(range(9))
    _assert_values(winner.exit_indices, [1, 1])
    _assert_values(winner.exit_reason, [PROFIT_TARGET, STOP_LOSS])
    _assert_values(winner.exit_price, [1.21, 0.2])


def test_moneyness_requires_aligned_data_and_is_only_valid_as_a_stop():
    paths = _paths([[2.0]], [2.0], [2.0], [0])
    levels = (StrikeMethod("moneyness", 0.0),)
    with pytest.raises(ValueError, match="aligned"):
        _first_hits(paths, levels, stop=True, cache_bytes=0)
    with pytest.raises(ValueError, match="Unsupported exit method"):
        _first_hits(paths, levels, stop=False, cache_bytes=0)


@pytest.mark.parametrize("credit,risk", [(False, 2.0), (True, 3.0)])
def test_profit_target_fills_at_limit_before_fees(credit, risk):
    side = -1 if credit else 1
    paths = _paths(
        [
            [2.0 + 1.5 * side, 2.0 + 1.75 * side],
            [2.0 - 1.5 * side, 2.0 + 1.75 * side],
            [2.0 + 0.5 * side, 2.0 - 0.5 * side],
        ],
        [2.0, 2.0, 2.0],
        [2.0, 2.0, 2.0 - 0.5 * side],
        [0, 1, 3],
        credit=credit,
        risk=[risk] * 3,
        fees_per_side=2.0,
    )
    winner = score_exit_grid(
        paths,
        (-50.0,),
        (50.0,),
        lambda daily: daily.sum(dim=1),
        stop_loss_slippage=0.125,
        profit_taking_slippage=0.25,
    )

    _assert_values(winner.exit_indices, [0, 0, -1])
    _assert_values(winner.exit_reason, [PROFIT_TARGET, STOP_LOSS, EXPIRED])
    _assert_values(
        winner.exit_price, [2.0 + side, 2.0 - 1.625 * side, 2.0 - 0.5 * side]
    )
    _assert_values(winner.profit, [0.96, -1.665, -0.52])
    daily_ror = [96.0 / risk, -166.5 / risk, 0.0, -52.0 / risk, 0.0]
    _assert_values(winner.daily_ror, daily_ror)
    assert winner.objective_value == pytest.approx(sum(daily_ror))


def test_no_intraday_levels_can_settle_without_minute_quotes_and_hits_same_day_add():
    paths = _paths(
        [[], []],
        [2.0, 3.0],
        [3.0, 4.5],
        [1, 1],
    )
    winner = score_exit_grid(
        paths,
        (None,),
        (None,),
        lambda daily: daily.sum(dim=1),
        stop_loss_slippage=10,
        profit_taking_slippage=10,
    )

    assert winner.objective_value == 100.0
    _assert_values(winner.exit_indices, [-1, -1])
    _assert_values(winner.exit_price, [3.0, 4.5])
    _assert_values(winner.daily_ror, [0.0, 100.0, 0.0, 0.0, 0.0])


def _reference_grid(paths, stop_losses, profit_targets):
    """Independent scalar oracle for all candidate returns on permitted marks."""
    reference = []
    side = -1 if paths.credit else 1
    for stop, target in product(stop_losses, profit_targets):
        daily = [0.0] * paths.market_days
        for marks, opening, risk, closing, day in zip(
            paths.minute_marks.tolist(),
            paths.entry_price.tolist(),
            paths.risk.tolist(),
            paths.expiration_price.tolist(),
            paths.trade_days.tolist(),
            strict=True,
        ):
            for mark in marks:
                if not math.isfinite(mark):
                    continue
                if (
                    stop is not None
                    and side * mark <= side * opening + opening * stop / 100
                ):
                    closing = mark
                    break
                if (
                    target is not None
                    and side * mark >= side * opening + opening * target / 100
                ):
                    closing = opening * (1 + side * target / 100)
                    break
            daily[day] += side * (closing - opening) / risk * 100
        reference.append(daily)
    return torch.tensor(reference, dtype=paths.minute_marks.dtype)


@pytest.mark.parametrize("credit", [False, True])
@pytest.mark.parametrize("batch_size", [1, 4, 50])
def test_batched_grid_matches_scalar_reference_and_stable_first_winner(
    credit, batch_size
):
    paths = _paths(
        [[0.8, math.nan, 3.0, 3.1], [1.6, 1.3, 4.7, 0.2], [math.nan] * 4],
        [2.0, 2.2, 3.3],
        [3.3, 3.0, 1.8],
        [0, 2, 4],
        credit=credit,
        risk=[3.0, 2.8, 1.7] if credit else None,
    )
    stop_losses = (-80.0, -45.0, None)
    profit_targets = (20.0, 35.0, 45.0, None)
    expected = _reference_grid(paths, stop_losses, profit_targets)
    seen = []

    def metric(daily):
        seen.append(daily.clone())
        return daily.sum(dim=1)

    winner = score_exit_grid(
        paths, stop_losses, profit_targets, metric, batch_size=batch_size
    )

    torch.testing.assert_close(torch.cat(seen), expected)
    stop, target = divmod(int(expected.sum(1).argmax()), len(profit_targets))
    assert winner.stop_loss == stop_losses[stop]
    assert winner.profit_target == profit_targets[target]
    assert winner.evaluated == len(expected)
    assert max(len(batch) for batch in seen) <= batch_size
    torch.testing.assert_close(
        winner.daily_ror, expected[stop * len(profit_targets) + target]
    )


def test_lazy_threshold_lookup_matches_cached_lookup_and_none_cannot_trigger():
    paths = _paths(
        [[math.nan, 1.5, 2.5], [0.5, 2.2, math.nan]],
        [2.0, 2.0],
        [0.0, 0.0],
        [0, 1],
    )
    levels = (-75.0, -25.0, None)
    cached = _first_hits(paths, levels, stop=True, cache_bytes=1024)
    lazy = _first_hits(paths, levels, stop=True, cache_bytes=0)
    indices = torch.tensor([2, 0, 1, 0])

    assert cached.table is not None
    assert lazy.history is not None
    torch.testing.assert_close(lazy.find(indices), cached.find(indices))
    _assert_values(lazy.find(indices), [[3, 3], [3, 0], [1, 0], [3, 0]])


def test_mixed_stop_lookup_is_inclusive_and_matches_with_and_without_cache():
    paths = _paths(
        [[2.9, 3.2, 3.5], [math.inf, 0.0, 2.0]],
        [2.0, 2.0],
        [0.0, 0.0],
        [0, 1],
        credit=True,
        risk=[3.0, 3.0],
        moneyness=[[math.nan, -0.2, 100.1 - 100], [1.0, 0.11, 0.2]],
    )
    levels = (
        StrikeMethod("moneyness", 0.1),
        StrikeMethod("ror", -50),
        None,
        StrikeMethod("percent", -50),
    )
    cached = _first_hits(paths, levels, stop=True, cache_bytes=1024)
    lazy = _first_hits(paths, levels, stop=True, cache_bytes=0)
    indices = torch.tensor([3, 1, 0, 2, 0])

    assert cached.table is not None
    assert lazy.history is not None and lazy.moneyness_history is not None
    torch.testing.assert_close(lazy.find(indices), cached.find(indices))
    _assert_values(lazy.find(indices), [[1, 3], [2, 3], [2, 1], [3, 3], [2, 1]])


def test_grid_retries_metric_allocator_error_with_a_smaller_batch():
    paths = _paths([[2.5]], [2.0], [1.0], [0])
    attempts = []

    def metric(daily):
        attempts.append(len(daily))
        if len(daily) > 2:
            raise MemoryError("metric workspace exhausted")
        return daily.new_full((len(daily),), -2.0)

    winner = score_exit_grid(
        paths, (-75.0, None), (10.0, 20.0, None), metric, batch_size=6
    )

    assert attempts == [6, 3, 1, 1, 1, 1, 1, 1]
    assert winner.evaluated == 6
    assert winner.objective_value == -2.0
    assert (winner.stop_loss, winner.profit_target) == (-75.0, 10.0)


def test_stop_wins_a_coincident_trigger():
    paths = _paths([[2.0]], [2.0], [0.0], [0])
    winner = score_exit_grid(
        paths,
        (0.0,),
        (0.0,),
        lambda daily: daily.sum(dim=1),
        stop_loss_slippage=0.2,
        profit_taking_slippage=0.4,
    )
    _assert_values(winner.exit_reason, [STOP_LOSS])
    _assert_values(winner.exit_price, [1.8])


@pytest.mark.parametrize(
    "metric,detail",
    [
        (lambda daily: daily.sum(), "floating"),
        (lambda daily: daily.sum(dim=1).long(), "floating"),
        (lambda daily: daily.sum(dim=1) * math.inf, "finite"),
    ],
)
def test_grid_validates_custom_metric_output(metric, detail):
    paths = _paths([[2.5]], [2.0], [1.0], [0])
    with pytest.raises(ValueError, match=f"metric must return .*{detail}"):
        score_exit_grid(paths, (None,), (None,), metric)
