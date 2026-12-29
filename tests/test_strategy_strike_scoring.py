"""Stop/target grids honor temporal ordering, accounting, and batch boundaries."""

import math
from itertools import product

import pytest
import torch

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
