"""Fixed-risk ADD measures gaps in cumulative profit over every market day."""

import math

import pytest
import torch

import ifera.strategy_optimization as optimization
from ifera.strategy_optimization.metrics import (
    return_over_add_diff,
    return_over_add_diff_with_limit,
    with_scarcity_penalty,
)


def test_public_difference_metrics_are_available_to_optimizers():
    assert optimization.return_over_add_diff is return_over_add_diff
    assert (
        optimization.return_over_add_diff_with_limit is return_over_add_diff_with_limit
    )


def test_difference_includes_initial_zero_and_idle_days_and_allows_recovery():
    returns = torch.tensor(
        [
            [0.0, -10.0, -5.0, 0.0, 40.0],
            [20.0, -10.0, -5.0, 0.0, 20.0],
            [-100.0, -125.0, 0.0, 250.0, 0.0],
        ],
        dtype=torch.float64,
    )
    # The first two paths have the same gaps despite reaching different peaks.
    first = math.sqrt((10**2 + 15**2 + 15**2) / 5)
    # The peak stays at zero through two full losses and a day underwater.
    last = math.sqrt((100**2 + 225**2 + 225**2) / 5)
    expected = 1.0 + 25.0 / returns.new_tensor([first, first, last])
    torch.testing.assert_close(
        return_over_add_diff(returns, annualization_periods=5), expected
    )
    limited = return_over_add_diff_with_limit(1.0, annualization_periods=5)
    torch.testing.assert_close(limited(returns), expected)


def test_limit_floors_rms_after_averaging_without_a_jump_or_score_cap():
    # The same 0.25R profit with RMS gaps of 0, 0.05R, 0.125R and 0.25R.
    returns = torch.tensor(
        [[-loss, loss, 25.0, 0.0] for loss in (0.0, 10.0, 25.0, 50.0)],
        dtype=torch.float64,
    )
    limited = return_over_add_diff_with_limit(add_limit=12.5, annualization_periods=4)
    expected = returns.new_tensor([3.0, 3.0, 3.0, 2.0])
    torch.testing.assert_close(limited(returns), expected)
    scaled = return_over_add_diff_with_limit(25.0, annualization_periods=4)
    torch.testing.assert_close(scaled(returns * 2), expected)
    plain = return_over_add_diff(returns, annualization_periods=4)
    torch.testing.assert_close(
        plain, returns.new_tensor([1.0 + 25.0 / 1e-6, 6.0, 3.0, 2.0])
    )


def test_limited_metric_counts_idle_days_and_composes_with_scarcity():
    returns = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    metric = return_over_add_diff_with_limit(12.5)
    expected = 1.0 + 252 / 2 / 12.5
    torch.testing.assert_close(metric(returns), returns.new_tensor([expected, 1.0]))
    wrapped = with_scarcity_penalty(metric, 0.2, 0.4)
    torch.testing.assert_close(wrapped(returns), returns.new_tensor([expected, 1e-6]))


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_large_drawdowns_preserve_dtype_input_and_undivided_losses(dtype):
    returns = torch.tensor(
        [[-100.0, -100.0, -100.0, 400.0], [-0.5, 0.0, 0.0, 0.0]], dtype=dtype
    )
    original = returns.clone()
    rms = math.sqrt((100**2 + 200**2 + 300**2) / 4)
    expected = returns.new_tensor([1.0 + 100.0 / rms, 0.5])
    limited = return_over_add_diff_with_limit(12.5, annualization_periods=4)
    torch.testing.assert_close(
        return_over_add_diff(returns, annualization_periods=4), expected
    )
    torch.testing.assert_close(limited(returns), expected)
    torch.testing.assert_close(returns, original)


@pytest.mark.parametrize("limit", [True, "1", None])
def test_limit_requires_a_real_number(limit):
    with pytest.raises(TypeError, match="add_limit"):
        return_over_add_diff_with_limit(limit)


@pytest.mark.parametrize("limit", [0.0, -1.0, math.inf, -math.inf, math.nan])
def test_limit_is_finite_and_positive(limit):
    with pytest.raises(ValueError, match="add_limit"):
        return_over_add_diff_with_limit(limit)


@pytest.mark.parametrize("periods", [0, -1, 1.5, True])
def test_invalid_annualization_is_rejected(periods):
    with pytest.raises(ValueError, match="positive integer"):
        return_over_add_diff(torch.ones(1, 2), annualization_periods=periods)
    with pytest.raises(ValueError, match="positive integer"):
        return_over_add_diff_with_limit(12.5, annualization_periods=periods)


@pytest.mark.parametrize(
    "metric", [return_over_add_diff, return_over_add_diff_with_limit(12.5)]
)
def test_difference_metrics_validate_returns_and_preserve_empty_batches(metric):
    assert metric(torch.empty(0, 3)).shape == (0,)
    for invalid in (torch.ones(2), torch.empty(2, 0), torch.tensor([[math.nan]])):
        with pytest.raises(ValueError):
            metric(invalid)
    with pytest.raises(TypeError):
        metric(torch.tensor([[0, 1]]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_limited_cuda_matches_cpu_and_preserves_input_after_validation_error(dtype):
    metric = return_over_add_diff_with_limit(12.5, annualization_periods=4)
    with pytest.raises(ValueError, match="finite"):
        metric(torch.tensor([[math.inf]], device="cuda", dtype=dtype))
    returns = torch.tensor(
        [[-100.0, -125.0, 0.0, 250.0], [0.0, -10.0, 25.0, 0.0], [0.0] * 4],
        dtype=dtype,
    )
    resident = returns.cuda()
    scores = metric(resident)
    assert scores.device == resident.device
    torch.testing.assert_close(scores.cpu(), metric(returns))
    torch.testing.assert_close(resident.cpu(), returns)
