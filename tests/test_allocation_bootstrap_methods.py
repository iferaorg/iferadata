"""Coverage for shared time-row sampling in the allocation optimizer."""

from datetime import date, timedelta

import pytest
import torch

from ifera.allocation import (
    capital_allocation,
    find_optimal_capital_allocation_from_csv,
    walk_forward_capital_allocation_from_csv,
)
from ifera.allocation import _bootstrap
from ifera.allocation._capital_allocation_diagnostics import sample_bootstrap_indices

_DEVICES = [
    torch.device("cpu"),
    pytest.param(
        torch.device("cuda:0"),
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="CUDA unavailable"
        ),
    ),
]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("method,size", [("iid", None), ("iid", 1), ("stationary", 1)])
def test_independent_sampling_matches_original_seeded_draws(device, method, size):
    sampler = _bootstrap.make_bootstrap_sampler(
        method, size, None, 11, sample_bootstrap_indices
    )
    expected = torch.randint(
        11,
        (19, 23),
        device=device,
        generator=torch.Generator(device=device).manual_seed(31),
    )
    assert torch.equal(sampler(11, 19, 23, device, 31), expected)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("size", [None, 2, 4])
def test_calendar_weeks_keep_partial_and_holiday_weeks_and_wrap(device, size):
    # Dec 30 and Jan 2 belong to the same week. The first and last weeks are partial.
    days = [date(2024, 12, 26) + timedelta(days=i) for i in (0, 1, 4, 5, 7, 8, 11)]
    weeks = [[0, 1], [2, 3, 4, 5], [6]]
    sampler = _bootstrap.make_bootstrap_sampler(
        "calendar_week", size, days, len(days), sample_bootstrap_indices
    )
    indices = sampler(len(days), 32, 19, device, 71)
    assert indices.dtype == torch.int64
    assert indices.device == device
    assert indices.shape == (32, 19)
    assert set(indices[:, 0].tolist()) == {0, 2, 6}
    for row in indices.tolist():
        pos = 0
        while pos < len(row):
            first = [0, 2, 6].index(row[pos])
            block = []
            for j in range(size or 1):
                block.extend(weeks[(first + j) % len(weeks)])
            assert row[pos : pos + len(block)] == block[: len(row) - pos]
            pos += len(block)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("size", [None, 2, 10])
def test_stationary_bootstrap_randomly_restarts_otherwise_advances_one_day(
    device, size
):
    n = 17
    sampler = _bootstrap.make_bootstrap_sampler(
        "stationary", size, None, n, sample_bootstrap_indices
    )
    indices = sampler(n, 512, 128, device, 1234)
    assert indices.shape == (512, 128)
    assert indices.device == device
    assert indices.dtype == torch.int64
    assert indices.min() == 0 and indices.max() == n - 1
    previous = indices[:, :-1]
    follows = indices[:, 1:] == (previous + 1) % n
    # A uniform restart can also pick the next day by chance.
    expected = 1 - (1 - 1 / n) / (size or 5)
    assert follows.float().mean().item() == pytest.approx(expected, abs=0.01)
    assert follows[previous == n - 1].float().mean().item() == pytest.approx(
        expected, abs=0.05
    )


@pytest.mark.parametrize("method", ["calendar_week", "stationary"])
def test_replay_uses_local_generator_across_multiple_chunks(monkeypatch, method):
    monkeypatch.setattr(_bootstrap, "_CHUNK_ELEMENTS", 40)
    dates = [date(2025, 1, day) for day in (2, 3, 6, 7, 8, 9, 10, 13, 14)]
    sampler = _bootstrap.make_bootstrap_sampler(
        method, None, dates, len(dates), sample_bootstrap_indices
    )
    args = (len(dates), 7, 19, torch.device("cpu"))
    state = torch.get_rng_state()
    indices = sampler(*args, 71)
    assert torch.equal(indices, sampler(*args, 71))
    assert not torch.equal(indices, sampler(*args, 72))
    assert torch.equal(state, torch.get_rng_state())
    assert not torch.equal(indices[:2], indices[2:4])


@pytest.mark.parametrize("method", ["calendar_week", "stationary"])
def test_single_session_and_short_path(method):
    sampler = _bootstrap.make_bootstrap_sampler(
        method, 3, [date(2024, 12, 31)], 1, sample_bootstrap_indices
    )
    for length in (1, 6):
        batch = sampler(1, 3, length, torch.device("cpu"), None)
        assert torch.equal(batch, torch.zeros((3, length), dtype=torch.int64))


@pytest.mark.parametrize("limit", [None, -0.1])
def test_blocked_kelly_uses_same_calendar_sampler_for_diagnostics_and_constraint(limit):
    # The selected first strategy loses 1% on Tuesday. Each path repeats both sessions.
    diagnostics = capital_allocation.CapitalAllocationDiagnostics()
    weights = capital_allocation.find_optimal_capital_allocation(
        torch.tensor([[0.3, -0.99], [-0.01, -0.99]], dtype=torch.float64),
        alpha=0.0,
        device="cpu",
        # A blocker must cost at least 1% of capital to suppress Tuesday's loss.
        allocation_tolerance=0.01,
        block_list=[(1, 0, 1)],
        ADD_limit=limit,
        diagnostics=diagnostics,
        bootstrap_on=True,
        bootstrap_method="calendar_week",
        bootstrap_dates=[date(2025, 1, 6), date(2025, 1, 7)],
        bootstrap_runs=16,
        bootstrap_length=4,
        bootstrap_seed=42,
    )
    torch.testing.assert_close(weights, weights.new_tensor([1.0, 0.0]), atol=0, rtol=0)
    assert diagnostics.bootstrap_average_drawdown == pytest.approx(-0.01 / 2**0.5)


@pytest.mark.parametrize(
    "wrapper",
    [
        find_optimal_capital_allocation_from_csv,
        walk_forward_capital_allocation_from_csv,
        capital_allocation.find_optimal_capital_allocation_from_csv,
        capital_allocation.walk_forward_capital_allocation_from_csv,
    ],
)
@pytest.mark.parametrize(
    "method,size,error,field",
    [
        ("weekly", 1, ValueError, "bootstrap_method"),
        (None, 1, TypeError, "bootstrap_method"),
        ("iid", 3, ValueError, "bootstrap_block_size"),
        ("calendar_week", 1.5, TypeError, "bootstrap_block_size"),
        ("calendar_week", 0, ValueError, "bootstrap_block_size"),
        ("stationary", True, TypeError, "bootstrap_block_size"),
        ("stationary", -1, ValueError, "bootstrap_block_size"),
    ],
)
def test_validate_sampling_before_loading_csv(wrapper, method, size, error, field):
    with pytest.raises(error, match=field):
        wrapper(
            "unused",
            0.0,
            bootstrap_on=True,
            bootstrap_method=method,
            bootstrap_block_size=size,
        )


@pytest.mark.parametrize(
    "days,error",
    [
        (None, ValueError),
        ([date(2025, 1, 6)], ValueError),
        ([date(2025, 1, 6)] * 2, ValueError),
        ([date(2025, 1, 7), date(2025, 1, 6)], ValueError),
        (["2025-01-06", "2025-01-07"], TypeError),
    ],
)
def test_tensor_week_sampling_requires_one_ordered_date_per_row(days, error):
    with pytest.raises(error, match="bootstrap_dates"):
        capital_allocation.find_optimal_capital_allocation(
            torch.ones(2, 1),
            alpha=0.1,
            bootstrap_on=True,
            bootstrap_method="calendar_week",
            bootstrap_dates=days,
        )
