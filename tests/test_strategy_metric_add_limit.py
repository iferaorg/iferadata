"""Limited ADD metric factories preserve the strategy metric tensor contract."""

import math

import pytest
import torch

import ifera.strategy_optimization as optimization
from ifera.strategy_optimization import metrics
from ifera.strategy_optimization.metrics import (
    return_over_add_with_limit,
    with_scarcity_penalty,
)


def test_drawdown_below_or_at_limit_is_floored_and_only_above_is_penalized(
    monkeypatch,
):
    """Use exact ADD values to make the strict threshold boundary unambiguous."""

    def drawdown(log_returns, dim):
        assert dim == 1
        return log_returns.new_tensor([-0.01, -0.02, -0.03])

    monkeypatch.setattr(metrics, "negative_rms_drawdown", drawdown)
    metric = return_over_add_with_limit(2.0, 10.0, annualization_periods=2)
    returns = torch.tensor([[4.0, 0.0]] * 3, dtype=torch.float64)

    torch.testing.assert_close(
        metric(returns),
        returns.new_tensor([3.0, 3.0, 1.0 + 4.0 / 30.0]),
    )


def test_real_add_uses_compounded_equity_and_percentage_point_units():
    returns = torch.tensor([[20.0, -10.0, 10.0]], dtype=torch.float64)
    # Equity 1.2, 1.08, 1.188 gives drawdowns 0%, -10%, -1%.
    add_percent = math.sqrt((10.0**2 + 1.0**2) / 3.0)
    floored = return_over_add_with_limit(8.0, 5.0, annualization_periods=3)
    penalized = return_over_add_with_limit(4.0, 5.0, annualization_periods=3)

    assert floored(returns).item() == pytest.approx(1.0 + 20.0 / 8.0)
    assert penalized(returns).item() == pytest.approx(1.0 + 20.0 / (add_percent * 5.0))


def test_equal_return_candidates_with_smaller_add_share_the_same_score():
    # Each row sums to 2%, but only the latter two have any drawdown.
    returns = torch.tensor(
        [[1.0, 1.0, 0.0], [3.0, -1.0, 0.0], [4.0, -2.0, 0.0]],
        dtype=torch.float64,
    )
    metric = return_over_add_with_limit(3.0, 10.0, annualization_periods=3)

    torch.testing.assert_close(metric(returns), returns.new_full((3,), 1.0 + 2.0 / 3.0))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_zero_and_near_zero_drawdown_cannot_generate_extreme_scores(dtype):
    returns = torch.tensor(
        [[1.0, 1.0, 0.0], [1.0, -1e-8, 1.0 + 1e-8], [0.0, 0.0, 0.0]],
        dtype=dtype,
    )
    metric = return_over_add_with_limit(10.0, 25.0, annualization_periods=3)

    torch.testing.assert_close(metric(returns), returns.new_tensor([1.2, 1.2, 1.0]))


@pytest.mark.parametrize("add_limit,penalty", [(0.001, 1.0), (50.0, 100.0)])
def test_negative_annualized_return_is_never_divided(add_limit, penalty):
    returns = torch.tensor([[-0.1, 0.05], [-2.0, -1.0]], dtype=torch.float64)
    metric = return_over_add_with_limit(add_limit, penalty, annualization_periods=2)

    torch.testing.assert_close(metric(returns), returns.new_tensor([0.95, 1e-6]))


def test_zero_annualized_return_is_one_despite_drawdown():
    returns = torch.tensor([[-20.0, 20.0]], dtype=torch.float64)
    metric = return_over_add_with_limit(0.5, 100.0, annualization_periods=2)

    assert metric(returns).item() == 1.0


def test_bankruptcy_is_absorbing_but_numerator_retains_losses_beyond_risk():
    returns = torch.tensor([[-100.0, 200.0], [-125.0, 200.0]], dtype=torch.float64)
    metric = return_over_add_with_limit(10.0, 5.0, annualization_periods=2)
    # Both equity paths stay bankrupt after day one, so both have 100% ADD.
    torch.testing.assert_close(metric(returns), returns.new_tensor([1.2, 1.15]))


def test_unit_penalty_matches_existing_metric_when_limit_does_not_bind():
    returns = torch.tensor(
        [[20.0, -10.0, 10.0], [-0.1, 0.05, 0.0]], dtype=torch.float64
    )
    metric = return_over_add_with_limit(0.001, 1, annualization_periods=3)

    torch.testing.assert_close(
        metric(returns), metrics.return_over_add(returns, annualization_periods=3)
    )


def test_default_annualization_counts_all_market_days_including_idle_days():
    returns = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    metric = return_over_add_with_limit(add_limit=2, penalty_multiplier=10)

    assert metric(returns).item() == 64.0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("batch_size", [0, 1, 4])
def test_generated_metric_preserves_shape_dtype_device_and_original_input(
    dtype, batch_size
):
    returns = torch.tensor(
        [[2.0, -1.0, 0.0], [0.0, 0.0, 0.0], [-0.1, 0.05, 0.0], [-100.0, 200.0, 0.0]],
        dtype=dtype,
    )[:batch_size]
    original = returns.clone()
    metric = return_over_add_with_limit(2.0, 10.0)

    actual = metric(returns)

    assert actual.shape == (batch_size,)
    assert actual.dtype == dtype
    assert actual.device == returns.device
    assert torch.isfinite(actual).all()
    assert (actual > 0).all()
    torch.testing.assert_close(returns, original)


def test_factory_instances_capture_independent_parameters():
    returns = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    low_limit = return_over_add_with_limit(2.0, 10.0, annualization_periods=2)
    high_limit = return_over_add_with_limit(10.0, 100.0, annualization_periods=4)

    assert low_limit(returns).item() == 1.5
    assert high_limit(returns).item() == 1.2
    assert low_limit(returns).item() == 1.5


def test_factory_is_available_from_the_public_lazy_package():
    assert optimization.return_over_add_with_limit is return_over_add_with_limit
    assert "return_over_add_with_limit" in optimization.__all__
    assert "return_over_add_with_limit" in dir(optimization)


def test_limited_metric_composes_with_the_scarcity_wrapper():
    returns = torch.tensor([[1.0, 0.0], [0.0, 0.0]], dtype=torch.float64)
    metric = return_over_add_with_limit(2.0, 10.0, annualization_periods=2)
    wrapped = with_scarcity_penalty(metric, 0.2, 0.4)

    # The active row is above the upper threshold; the idle row is below lower.
    torch.testing.assert_close(wrapped(returns), returns.new_tensor([1.5, 1e-6]))


@pytest.mark.parametrize("field", ["add_limit", "penalty_multiplier"])
@pytest.mark.parametrize("value", [True, False, "2", None, 1 + 2j])
def test_factory_parameters_must_be_non_boolean_real_numbers(field, value):
    arguments = {"add_limit": 2.0, "penalty_multiplier": 10.0, field: value}
    with pytest.raises(TypeError):
        return_over_add_with_limit(**arguments)


@pytest.mark.parametrize("value", [0.0, -0.1, math.nan, math.inf, -math.inf])
def test_add_limit_must_be_finite_and_strictly_positive(value):
    with pytest.raises(ValueError):
        return_over_add_with_limit(value, 10.0)


@pytest.mark.parametrize("value", [0.0, -2.0, 0.99, math.nan, math.inf, -math.inf])
def test_penalty_multiplier_must_be_finite_and_at_least_one(value):
    with pytest.raises(ValueError):
        return_over_add_with_limit(2.0, value)


@pytest.mark.parametrize("periods", [0, -1, True, 2.5, None])
def test_factory_validates_annualization_before_returning_metric(periods):
    with pytest.raises(ValueError, match="positive integer"):
        return_over_add_with_limit(2.0, 10.0, annualization_periods=periods)


@pytest.mark.parametrize(
    "returns,error",
    [
        (torch.ones(2), ValueError),
        (torch.ones(2, 3, 1), ValueError),
        (torch.empty(2, 0), ValueError),
        (torch.tensor([[1, 2]]), TypeError),
        (torch.tensor([[math.nan]]), ValueError),
        (torch.tensor([[math.inf]]), ValueError),
        (torch.tensor([[-math.inf]]), ValueError),
    ],
)
def test_generated_metric_rejects_invalid_returns(returns, error):
    metric = return_over_add_with_limit(2.0, 10.0)
    with pytest.raises(error):
        metric(returns)


def test_finite_input_overflow_still_produces_a_finite_positive_score():
    returns = torch.tensor([[torch.finfo(torch.float32).max]])
    result = return_over_add_with_limit(2.0, 10.0)(returns)

    assert torch.isfinite(result).all()
    assert (result > 0.0).all()


@pytest.mark.parametrize("value", [1.0, math.nan, math.inf])
def test_configured_helper_fuses_finite_input_validation(value):
    returns = torch.tensor([[value, 0.0]], dtype=torch.float64)
    original = returns.clone()
    scores, valid = metrics._return_over_add_with_limit_with_validity(
        returns, 252, add_limit=2.0, penalty_multiplier=10.0
    )
    torch.testing.assert_close(
        scores,
        metrics._return_over_add_with_limit(
            returns, 252, add_limit=2.0, penalty_multiplier=10.0
        ),
    )
    assert valid.shape == ()
    assert valid.dtype == torch.bool
    assert bool(valid) == math.isfinite(value)
    torch.testing.assert_close(returns, original, equal_nan=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cuda_generated_metric_matches_cpu_and_preserves_storage(dtype):
    returns = torch.tensor(
        [[2.0, -1.0, 0.0], [0.0, 0.0, 0.0], [-0.1, 0.05, 0.0], [-125.0, 200.0, 0.0]],
        dtype=dtype,
    )
    metric = return_over_add_with_limit(2.0, 10.0)
    resident = returns.cuda()
    original = resident.clone()

    actual = metric(resident)

    assert actual.dtype == dtype
    assert actual.device == resident.device
    torch.testing.assert_close(actual.cpu(), metric(returns))
    torch.testing.assert_close(resident, original)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_validation_failure_does_not_poison_subsequent_metric_calls():
    metric = return_over_add_with_limit(2.0, 10.0)
    for value in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="finite"):
            metric(torch.tensor([[value]], device="cuda"))
    torch.testing.assert_close(
        metric(torch.zeros(2, 3, device="cuda")), torch.ones(2, device="cuda")
    )
