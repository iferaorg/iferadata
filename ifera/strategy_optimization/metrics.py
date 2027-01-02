"""Positive batched optimization metrics for daily return-on-risk percentages.

The input shape is ``(candidates, market_days)`` and a value of ``5`` means
five percent. All market days, including days without trades, belong in the
time dimension. Built-in metrics retain the input device and floating dtype;
wrappers preserve the child metric's output dtype.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
import math
from numbers import Real

import torch
from torch import Tensor

from ifera.allocation._capital_allocation_drawdown import negative_rms_drawdown

_MIN_OBJECTIVE = 1e-6


def _validate_returns_metadata(returns: Tensor) -> None:
    """Check shape and dtype without launching a tensor calculation."""
    if returns.ndim != 2 or returns.shape[1] == 0:
        raise ValueError("returns must have shape (batch, days) with at least one day")
    if not returns.is_floating_point():
        raise TypeError("returns must have a floating dtype")


def _validate_returns(returns: Tensor) -> None:
    """Require a nonempty day axis and finite floating percentage returns."""
    _validate_returns_metadata(returns)
    if not bool(torch.isfinite(returns).all()):
        raise ValueError("returns must contain only finite values")


def _validate_periods(annualization_periods: int) -> None:
    """Require a positive integer annualization period count."""
    if (
        isinstance(annualization_periods, bool)
        or not isinstance(annualization_periods, int)
        or annualization_periods <= 0
    ):
        raise ValueError("annualization_periods must be a positive integer")


def _validate(returns: Tensor, annualization_periods: int) -> None:
    """Require valid returns and a positive annualization period count."""
    _validate_returns(returns)
    _validate_periods(annualization_periods)


def _validate_add_limit(add_limit: float) -> float:
    """Require a finite positive denominator floor in the metric's own units."""
    if isinstance(add_limit, bool) or not isinstance(add_limit, Real):
        raise TypeError("add_limit must be a real number")
    limit = float(add_limit)
    if not math.isfinite(limit) or limit <= 0.0:
        raise ValueError("add_limit must be finite and positive")
    return limit


def _positive(value: Tensor) -> Tensor:
    """Shift a metric by one and keep overflow and losses finite and positive."""
    return torch.nan_to_num(
        value + 1.0,
        nan=_MIN_OBJECTIVE,
        posinf=torch.finfo(value.dtype).max,
        neginf=_MIN_OBJECTIVE,
    ).clamp_min(_MIN_OBJECTIVE)


def _annualized_numerator(returns: Tensor, annualization_periods: int) -> Tensor:
    """Keep small net gains and losses when float32 trades nearly cancel."""
    dtype = returns.dtype
    if dtype == torch.float32 and returns.device.type in ("cpu", "cuda"):
        dtype = torch.float64
    return (returns.mean(dim=1, dtype=dtype) * annualization_periods).to(returns.dtype)


def _positive_ratio(
    numerator: Tensor, denominator: Tensor, floor: float = _MIN_OBJECTIVE
) -> Tensor:
    """Keep negative returns undivided so greater risk cannot improve a loss."""
    return _positive(
        torch.where(
            numerator < 0.0, numerator, numerator / denominator.clamp_min(floor)
        )
    )


def _annualized_return(returns: Tensor, annualization_periods: int) -> Tensor:
    """Compute annualized return without repeating the public input validation."""
    return _positive(_annualized_numerator(returns, annualization_periods))


def _sortino(returns: Tensor, annualization_periods: int) -> Tensor:
    """Compute Sortino using only graph-compatible tensor arithmetic."""
    numerator = _annualized_numerator(returns, annualization_periods)
    denominator = returns.clamp_max(0.0).square().mean(dim=1).sqrt() * math.sqrt(
        annualization_periods
    )
    return _positive_ratio(numerator, denominator)


def _sharpe(returns: Tensor, annualization_periods: int) -> Tensor:
    """Compute Sharpe using only graph-compatible tensor arithmetic."""
    numerator = _annualized_numerator(returns, annualization_periods)
    denominator = returns.std(dim=1) * math.sqrt(annualization_periods)
    return _positive_ratio(numerator, denominator)


def _return_over_add(returns: Tensor, annualization_periods: int) -> Tensor:
    """Use only the numerical floor for the plain ADD ratio."""
    return _return_over_add_with_limit(
        returns,
        annualization_periods,
        add_limit=_MIN_OBJECTIVE,
        penalty_multiplier=1.0,
    )


def _return_over_add_with_limit(
    returns: Tensor,
    annualization_periods: int,
    *,
    add_limit: float,
    penalty_multiplier: float,
) -> Tensor:
    """Apply the configured ADD floor and jump using the shared drawdown routine."""
    numerator = _annualized_numerator(returns, annualization_periods)
    # The shared routine consumes its input in place. Clip only the equity path.
    log_returns = (returns / 100.0).clamp_min_(-1.0).log1p_()
    denominator = negative_rms_drawdown(log_returns, dim=1).abs() * 100.0
    if penalty_multiplier != 1.0:
        denominator = torch.where(
            denominator > add_limit, denominator * penalty_multiplier, denominator
        )
    return _positive_ratio(numerator, denominator, add_limit)


def _return_over_add_diff(
    returns: Tensor, annualization_periods: int, *, add_limit: float = _MIN_OBJECTIVE
) -> Tensor:
    """Measure RMS gaps below peak cumulative profit, including the initial zero."""
    numerator = _annualized_numerator(returns, annualization_periods)
    # Keep multi-loss gaps and their squares representable for half-precision inputs.
    dtype = (
        torch.float32
        if returns.dtype in (torch.float16, torch.bfloat16)
        else returns.dtype
    )
    profit = returns.cumsum(dim=1, dtype=dtype)
    peaks = profit.cummax(dim=1).values.clamp_min_(0.0)
    gaps = peaks.sub_(profit)
    denominator = gaps.square_().mean(dim=1).sqrt_().to(returns.dtype)
    return _positive_ratio(numerator, denominator, add_limit)


def _annualized_return_with_validity(
    returns: Tensor, annualization_periods: int
) -> tuple[Tensor, Tensor]:
    """Fuse the finite-input reduction with annualized-return arithmetic."""
    return (
        _annualized_return(returns, annualization_periods),
        torch.isfinite(returns).all(),
    )


def _sortino_with_validity(
    returns: Tensor, annualization_periods: int
) -> tuple[Tensor, Tensor]:
    """Fuse the finite-input reduction with Sortino arithmetic."""
    return _sortino(returns, annualization_periods), torch.isfinite(returns).all()


def _sharpe_with_validity(
    returns: Tensor, annualization_periods: int
) -> tuple[Tensor, Tensor]:
    """Fuse the finite-input reduction with Sharpe arithmetic."""
    return _sharpe(returns, annualization_periods), torch.isfinite(returns).all()


def _return_over_add_with_validity(
    returns: Tensor, annualization_periods: int
) -> tuple[Tensor, Tensor]:
    """Fuse the finite-input reduction with ADD arithmetic."""
    return (
        _return_over_add(returns, annualization_periods),
        torch.isfinite(returns).all(),
    )


def _return_over_add_with_limit_with_validity(
    returns: Tensor,
    annualization_periods: int,
    *,
    add_limit: float,
    penalty_multiplier: float,
) -> tuple[Tensor, Tensor]:
    """Fuse configured ADD arithmetic without altering the legacy compiled entry."""
    return (
        _return_over_add_with_limit(
            returns,
            annualization_periods,
            add_limit=add_limit,
            penalty_multiplier=penalty_multiplier,
        ),
        torch.isfinite(returns).all(),
    )


def _return_over_add_diff_with_validity(
    returns: Tensor, annualization_periods: int, *, add_limit: float = _MIN_OBJECTIVE
) -> tuple[Tensor, Tensor]:
    """Fuse the finite-input check with either difference-based ADD ratio."""
    return (
        _return_over_add_diff(returns, annualization_periods, add_limit=add_limit),
        torch.isfinite(returns).all(),
    )


# Report invalid inputs with recoverable Python errors after the fused reduction.
# The default graph-break policy permits eager fallback after many shape variants.
_compiled_annualized_return = torch.compile(
    _annualized_return_with_validity, dynamic=True
)
_compiled_sortino = torch.compile(_sortino_with_validity, dynamic=True)
_compiled_sharpe = torch.compile(_sharpe_with_validity, dynamic=True)
_compiled_return_over_add = torch.compile(_return_over_add_with_validity, dynamic=True)
_compiled_return_over_add_with_limit = torch.compile(
    _return_over_add_with_limit_with_validity, dynamic=True
)
_compiled_return_over_add_diff = torch.compile(
    _return_over_add_diff_with_validity, dynamic=True
)


def _compute_metric(
    returns: Tensor,
    annualization_periods: int,
    eager: Callable[[Tensor, int], Tensor],
    compiled: Callable[[Tensor, int], tuple[Tensor, Tensor]],
) -> Tensor:
    """Keep CPU validation eager and fuse finite checks into CUDA metric work."""
    if returns.device.type != "cuda":
        _validate(returns, annualization_periods)
        return eager(returns, annualization_periods)
    _validate_returns_metadata(returns)
    try:
        _validate_periods(annualization_periods)
    except ValueError:
        # Retain finite-input error precedence when both arguments are invalid.
        _validate_returns(returns)
        raise
    values, valid = compiled(returns, annualization_periods)
    if not bool(valid):
        raise ValueError("returns must contain only finite values")
    return values


def annualized_return(returns: Tensor, *, annualization_periods: int = 252) -> Tensor:
    """Return annualized sum of RoR percentages plus one, clamped positive."""
    return _compute_metric(
        returns, annualization_periods, _annualized_return, _compiled_annualized_return
    )


def sortino(returns: Tensor, *, annualization_periods: int = 252) -> Tensor:
    """Return annualized Sortino plus one, using zero as the target return.

    Downside deviation is the RMS of negative returns over *all* market days,
    annualized by ``sqrt(annualization_periods)``. A negative annualized numerator
    is used directly: dividing it would reward candidates with greater downside.
    A zero downside deviation is floored at ``1e-6`` percentage points.
    """
    return _compute_metric(returns, annualization_periods, _sortino, _compiled_sortino)


def sharpe(returns: Tensor, *, annualization_periods: int = 252) -> Tensor:
    """Return annualized Sharpe plus one, using zero as the risk-free rate."""
    return _compute_metric(returns, annualization_periods, _sharpe, _compiled_sharpe)


def return_over_add(returns: Tensor, *, annualization_periods: int = 252) -> Tensor:
    """Return annualized RoR divided by RMS drawdown percent, plus one.

    ADD uses the allocation package's compounded-equity implementation. Returns
    of -100% or less represent absorbing bankruptcy: equity becomes zero and
    stays zero. Only the equity calculation clips losses to -100%; the numerator
    retains the original returns, including losses beyond the initial risk.
    Negative numerators are not divided. Zero ADD is floored at ``1e-6`` percent.
    """
    return _compute_metric(
        returns, annualization_periods, _return_over_add, _compiled_return_over_add
    )


def return_over_add_with_limit(
    add_limit: float,
    penalty_multiplier: float,
    *,
    annualization_periods: int = 252,
) -> Callable[[Tensor], Tensor]:
    """Build a return/ADD metric with a drawdown floor and an over-limit penalty.

    ``add_limit`` must be finite and positive, in percentage points: 10 means
    10% ADD. ``penalty_multiplier`` must be finite and at least one. For absolute
    ADD at or below the limit, divide by the limit. Above it, divide by the
    actual absolute ADD times the multiplier. Equality does not incur a penalty.

    The returned callable accepts only a ``(batch, market_days)`` floating tensor
    of RoR percentages. Like return_over_add, it leaves negative annualized
    numerators undivided, adds one, and clamps to a finite positive objective.
    Output dtype/device follow the input; the input is never modified.
    """
    limit = _validate_add_limit(add_limit)
    if isinstance(penalty_multiplier, bool) or not isinstance(penalty_multiplier, Real):
        raise TypeError("penalty_multiplier must be a real number")
    multiplier = float(penalty_multiplier)
    if not math.isfinite(multiplier) or multiplier < 1.0:
        raise ValueError("penalty_multiplier must be finite and at least 1")
    _validate_periods(annualization_periods)
    eager = partial(
        _return_over_add_with_limit, add_limit=limit, penalty_multiplier=multiplier
    )
    compiled = partial(
        _compiled_return_over_add_with_limit,
        add_limit=limit,
        penalty_multiplier=multiplier,
    )

    def metric(returns: Tensor) -> Tensor:
        """Score a daily-return batch using the factory's fixed drawdown policy."""
        return _compute_metric(returns, annualization_periods, eager, compiled)

    return metric


def return_over_add_diff(
    returns: Tensor, *, annualization_periods: int = 252
) -> Tensor:
    """Return annualized arithmetic RoR divided by RMS drawdown in fixed risk units.

    Accumulate daily RoR percentages starting at zero. Each day's drawdown is
    the running peak minus cumulative profit, including idle days. A loss of
    100 represents one full risk unit and subsequent gains can recover it.
    The RMS denominator has a numerical floor of 1e-6 in input units. Negative
    numerators stay undivided. Scores are shifted by one and clamped positive.
    """
    return _compute_metric(
        returns,
        annualization_periods,
        _return_over_add_diff,
        _compiled_return_over_add_diff,
    )


def return_over_add_diff_with_limit(
    add_limit: float, *, annualization_periods: int = 252
) -> Callable[[Tensor], Tensor]:
    """Build a fixed-risk return/ADD metric with a minimum RMS denominator.

    The positive finite floor uses the same units as the input, where 100 is
    one trade's risk (1R). For example, 12.5 means 0.125R. For nonnegative
    returns the ratio uses max(RMS gap, add_limit) with no additional penalty.
    All other scoring rules match return_over_add_diff.
    """
    limit = _validate_add_limit(add_limit)
    _validate_periods(annualization_periods)
    eager = partial(_return_over_add_diff, add_limit=limit)
    compiled = partial(_compiled_return_over_add_diff, add_limit=limit)

    def metric(returns: Tensor) -> Tensor:
        """Score a batch with the fixed minimum gap."""
        return _compute_metric(returns, annualization_periods, eager, compiled)

    return metric


def with_scarcity_penalty(
    metric: Callable[[Tensor], Tensor],
    lower_threshold: float,
    upper_threshold: float,
) -> Callable[[Tensor], Tensor]:
    """Wrap a batched metric with a square-root trading-frequency penalty.

    Thresholds must satisfy ``0 <= lower_threshold < upper_threshold <= 1``.
    Frequency is the fraction of nonzero daily returns, counting gains and
    losses alike. A zero-return trade cannot be distinguished from a no-trade
    day by this metric's returns-only input contract.

    The child is evaluated once for the entire batch. Below the lower threshold,
    return 1e-6. Inside the interval, multiply the child by
    ``sqrt(1e-6 + (1 - 1e-6) * (frequency - lower) / (upper - lower))``.
    At or above the upper threshold, return the child unchanged. The wrapper
    does not add another objective floor; the optimizer applies its usual floor.
    Result dtype and device follow the child metric.
    """
    if not callable(metric):
        raise TypeError("metric must be callable")
    if any(
        isinstance(value, bool) or not isinstance(value, Real)
        for value in (lower_threshold, upper_threshold)
    ):
        raise TypeError("scarcity thresholds must be real numbers")
    lower = float(lower_threshold)
    upper = float(upper_threshold)
    if not 0.0 <= lower < upper <= 1.0:
        raise ValueError(
            "thresholds must satisfy 0 <= lower_threshold < upper_threshold <= 1"
        )

    def penalized(returns: Tensor) -> Tensor:
        """Evaluate the child before applying each candidate's scarcity penalty."""
        _validate_returns(returns)
        values = metric(returns)
        if (
            not isinstance(values, Tensor)
            or values.shape != (returns.shape[0],)
            or not values.is_floating_point()
            or values.device != returns.device
        ):
            raise ValueError(
                "child metric must return floating (batch,) scores on the input device"
            )
        if not bool(torch.isfinite(values).all()):
            raise ValueError("child metric must return finite scores")
        frequency = (
            returns.count_nonzero(dim=1).to(dtype=torch.float64) / returns.shape[1]
        )
        progress = ((frequency - lower) / (upper - lower)).clamp(0.0, 1.0)
        factor = (_MIN_OBJECTIVE + (1.0 - _MIN_OBJECTIVE) * progress).sqrt()
        scaled = values * factor.to(dtype=values.dtype)
        return torch.where(
            frequency < lower,
            torch.full_like(values, _MIN_OBJECTIVE),
            torch.where(frequency >= upper, values, scaled),
        )

    return penalized
