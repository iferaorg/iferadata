"""Aggregate minute 0DTE gamma exposure over spot-relative strike baskets.

The database supplies nonnegative call and nonpositive put exposure by distinct
strike. Selection uses strict above/below comparisons and breaks equal-distance
nearest-strike ties in favor of the lower strike. No future minute is consulted.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
import polars as pl
import torch

if TYPE_CHECKING:
    from ._features import FeatureSpec

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
Basket = tuple[int, str]
Aggregates = dict[Basket, tuple[FloatArray, FloatArray]]
_KEYS = ["symbol", "datetime"]
GEX_TEMPLATES = frozenset(
    ("call_gex", "put_gex", "net_gex", "total_abs_gex", "gex_ratio")
)
GEX_COMPARISON_TEMPLATES = frozenset(f"{name}_comparison" for name in GEX_TEMPLATES)
_TEMPLATES = GEX_TEMPLATES | GEX_COMPARISON_TEMPLATES
_MAX_RATIO = sys.float_info.max


def _basket(parameters: dict, suffix: str = "") -> Basket:
    """Read one validated positive-size strike selection from feature parameters."""
    count = parameters[f"strikes{suffix}"]
    selection = parameters[f"selection{suffix}"]
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("GEX strikes must be a positive integer")
    if selection not in ("near", "above", "below"):
        raise ValueError("GEX selection must be near, above, or below")
    return count, selection


def _observations(observations: pl.DataFrame) -> pl.DataFrame:
    """Keep one unambiguous spot per minute so subsequent joins stay one-to-one."""
    required = {*_KEYS, "underlying_price"}
    if not required <= set(observations.columns):
        raise ValueError(f"GEX observations require columns {sorted(required)}")
    values = observations.select(*_KEYS, "underlying_price")
    unique = values.unique(subset=_KEYS, keep="first", maintain_order=True)
    if unique.height != values.height:
        conflicts = values.group_by(_KEYS).agg(pl.col("underlying_price").n_unique())
        if conflicts.filter(pl.col("underlying_price") > 1).height:
            raise ValueError(
                "GEX observations contain conflicting spots for one minute"
            )
    return unique


def _sorted_unique_strikes(values: pl.DataFrame) -> bool:
    """Prove strict lexicographic key order with linear adjacent comparisons.

    A strictly increasing (symbol, minute, strike) key is both sorted and
    unique. Missing or nonfinite keys cannot establish this fast-path contract.
    """
    symbol, stamp, strike = (pl.col(name) for name in (*_KEYS, "strike"))
    same_symbol = symbol == symbol.shift(1)
    same_stamp = stamp == stamp.shift(1)
    increasing = (symbol > symbol.shift(1)) | (
        same_symbol
        & ((stamp > stamp.shift(1)) | (same_stamp & (strike > strike.shift(1))))
    )
    valid = (
        symbol.is_not_null()
        & stamp.is_not_null()
        & strike.is_not_null()
        & strike.is_finite()
    )
    return bool(values.select((valid & increasing.fill_null(True)).all()).item())


def _prefixes(gex: pl.DataFrame, observations: pl.DataFrame):
    """Build stable per-minute prefix sums once, including invalid-row counters."""
    required = {*_KEYS, "strike", "call_gex", "put_gex"}
    if not required <= set(gex.columns):
        raise ValueError(f"GEX data requires columns {sorted(required)}")
    values = gex.select(
        *_KEYS,
        pl.col("strike", "call_gex", "put_gex")
        .cast(pl.Float64)
        .fill_null(float("nan")),
    ).join(
        observations.select(_KEYS),
        on=_KEYS,
        how="semi",
        maintain_order="left",
    )
    if not _sorted_unique_strikes(values):
        values = (
            values.group_by(*_KEYS, "strike")
            .agg(pl.col("call_gex", "put_gex").sum())
            .sort(*_KEYS, "strike")
        )
    if values.select((~pl.col("strike").is_finite()).any()).item():
        raise ValueError("GEX strike values must be finite")
    invalid_sign = (pl.col("call_gex").is_finite() & (pl.col("call_gex") < 0)) | (
        pl.col("put_gex").is_finite() & (pl.col("put_gex") > 0)
    )
    if values.select(invalid_sign.any()).item():
        raise ValueError("GEX calls must be nonnegative and puts nonpositive")
    bad_call = ~pl.col("call_gex").is_finite()
    bad_put = ~pl.col("put_gex").is_finite()
    values = (
        values.with_columns(
            bad_call.cast(pl.Int64).alias("__bad_call"),
            bad_put.cast(pl.Int64).alias("__bad_put"),
            pl.when(bad_call).then(0.0).otherwise(pl.col("call_gex")).alias("call_gex"),
            pl.when(bad_put).then(0.0).otherwise(pl.col("put_gex")).alias("put_gex"),
        )
        .with_columns(
            pl.col("call_gex", "put_gex", "__bad_call", "__bad_put")
            .cum_sum()
            .over(_KEYS)
        )
        .with_row_index("__row")
    )
    groups = values.group_by(_KEYS, maintain_order=True).agg(
        pl.col("__row").first().alias("__start"), pl.len().alias("__count")
    )
    lookup = observations.join(groups, on=_KEYS, how="left", maintain_order="left")
    strikes = np.append(values["strike"].to_numpy(), 0.0)
    prefix = np.column_stack(
        (
            values.select("call_gex", "put_gex", "__bad_call", "__bad_put")
            .to_numpy()
            .T,
            np.zeros(4),
        )
    ).astype(np.float64)
    starts = lookup["__start"].fill_null(values.height).to_numpy().astype(np.int64)
    counts = lookup["__count"].fill_null(0).to_numpy().astype(np.int64)
    spots = lookup["underlying_price"].to_numpy().astype(np.float64)
    return strikes, prefix, starts, counts, spots


def _numpy_lower_bound(
    strikes: FloatArray, starts: IntArray, counts: IntArray, spots: FloatArray
) -> IntArray:
    """Search all ragged minute chains together without looping over minutes."""
    lower, upper = np.zeros_like(counts), counts.copy()
    for _ in range(int(counts.max(initial=0)).bit_length()):
        midpoint = (lower + upper) // 2
        indices = starts + np.minimum(midpoint, np.maximum(counts - 1, 0))
        active = lower < upper
        right = (strikes[indices] < spots) & active
        lower = np.where(right, midpoint + 1, lower)
        upper = np.where(active & ~right, midpoint, upper)
    return lower


def _numpy_near(
    strikes: FloatArray,
    starts: IntArray,
    counts: IntArray,
    spots: FloatArray,
    count: int,
) -> tuple[IntArray, IntArray]:
    """Find each nearest-N contiguous strike window, preferring lower ties."""
    size = np.minimum(counts, count)
    lower, upper = np.zeros_like(counts), counts - size
    for _ in range(int(counts.max(initial=0)).bit_length()):
        midpoint = (lower + upper) // 2
        first = strikes[starts + midpoint]
        last = strikes[starts + np.minimum(midpoint + size, np.maximum(counts - 1, 0))]
        active = lower < upper
        right = (spots - first > last - spots) & active
        lower = np.where(right, midpoint + 1, lower)
        upper = np.where(active & ~right, midpoint, upper)
    return lower, lower + size


def _numpy_baskets(
    strikes: FloatArray,
    prefix: FloatArray,
    starts: IntArray,
    counts: IntArray,
    spots: FloatArray,
    baskets: tuple[Basket, ...],
) -> Aggregates:
    """Use shared insertion positions and prefix sums for every requested basket."""
    insertion = _numpy_lower_bound(strikes, starts, counts, spots)
    indices = starts + np.minimum(insertion, np.maximum(counts - 1, 0))
    above = insertion + ((insertion < counts) & (strikes[indices] == spots))
    valid = (counts > 0) & np.isfinite(spots)
    result = {}
    for basket in baskets:
        count, selection = basket
        count = min(count, int(counts.max(initial=0)))
        if selection == "above":
            lower, upper = above, np.minimum(above + count, counts)
        elif selection == "below":
            lower, upper = np.maximum(insertion - count, 0), insertion
        else:
            lower, upper = _numpy_near(strikes, starts, counts, spots, count)
        ending = prefix[:, np.maximum(starts + upper - 1, 0)]
        beginning = prefix[:, np.maximum(starts + lower - 1, 0)]
        sums = np.where(upper[None] > 0, ending, 0.0) - np.where(
            lower[None] > 0, beginning, 0.0
        )
        result[basket] = (
            np.where(valid & (sums[2] == 0), sums[0], np.nan),
            np.where(valid & (sums[3] == 0), sums[1], np.nan),
        )
    return result


def _torch_lower_bound(
    strikes: torch.Tensor,
    starts: torch.Tensor,
    counts: torch.Tensor,
    spots: torch.Tensor,
    steps: int,
) -> torch.Tensor:
    """Search ragged CUDA chains with a fixed iteration count and no host reads."""
    lower, upper = torch.zeros_like(counts), counts.clone()
    for _ in range(steps):
        midpoint = (lower + upper) // 2
        indices = starts + torch.minimum(midpoint, (counts - 1).clamp_min(0))
        active = lower < upper
        right = (strikes[indices] < spots) & active
        lower = torch.where(right, midpoint + 1, lower)
        upper = torch.where(active & ~right, midpoint, upper)
    return lower


def _torch_near(
    strikes: torch.Tensor,
    starts: torch.Tensor,
    counts: torch.Tensor,
    spots: torch.Tensor,
    count: int,
    steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Find all CUDA nearest-N windows, preserving the lower-strike tie rule."""
    size = counts.clamp_max(count)
    lower, upper = torch.zeros_like(counts), counts - size
    for _ in range(steps):
        midpoint = (lower + upper) // 2
        first = strikes[starts + midpoint]
        last = strikes[
            starts + torch.minimum(midpoint + size, (counts - 1).clamp_min(0))
        ]
        active = lower < upper
        right = (spots - first > last - spots) & active
        lower = torch.where(right, midpoint + 1, lower)
        upper = torch.where(active & ~right, midpoint, upper)
    return lower, lower + size


def _torch_baskets(
    strikes: FloatArray,
    prefix: FloatArray,
    starts: IntArray,
    counts: IntArray,
    spots: FloatArray,
    baskets: tuple[Basket, ...],
    device: torch.device,
) -> Aggregates:
    """Transfer shared arrays once and return all CUDA aggregates in one copy."""
    maximum = int(counts.max(initial=0))
    steps = maximum.bit_length()
    strike_tensor, prefix_tensor, start_tensor, count_tensor, spot_tensor = (
        torch.from_numpy(array).to(device, non_blocking=True)
        for array in (strikes, prefix, starts, counts, spots)
    )
    insertion = _torch_lower_bound(
        strike_tensor, start_tensor, count_tensor, spot_tensor, steps
    )
    indices = start_tensor + torch.minimum(insertion, (count_tensor - 1).clamp_min(0))
    above = insertion + (
        (insertion < count_tensor) & (strike_tensor[indices] == spot_tensor)
    )
    valid = (count_tensor > 0) & torch.isfinite(spot_tensor)
    results = []
    for count, selection in baskets:
        count = min(count, maximum)
        if selection == "above":
            lower, upper = above, torch.minimum(above + count, count_tensor)
        elif selection == "below":
            lower, upper = (insertion - count).clamp_min(0), insertion
        else:
            lower, upper = _torch_near(
                strike_tensor, start_tensor, count_tensor, spot_tensor, count, steps
            )
        ending = prefix_tensor[:, (start_tensor + upper - 1).clamp_min(0)]
        beginning = prefix_tensor[:, (start_tensor + lower - 1).clamp_min(0)]
        sums = torch.where(upper[None] > 0, ending, 0.0) - torch.where(
            lower[None] > 0, beginning, 0.0
        )
        results.append(
            torch.stack(
                (
                    torch.where(valid & (sums[2] == 0), sums[0], torch.nan),
                    torch.where(valid & (sums[3] == 0), sums[1], torch.nan),
                )
            )
        )
    resident = torch.stack(results).cpu().numpy()
    return {
        basket: (resident[index, 0], resident[index, 1])
        for index, basket in enumerate(baskets)
    }


def _metric(name: str, call: FloatArray, put: FloatArray) -> FloatArray:
    """Derive signed exposure metrics, preserving undefined and one-sided ratios."""
    if name == "call_gex":
        return call
    if name == "put_gex":
        return put
    if name == "net_gex":
        return call + put
    if name == "total_abs_gex":
        return call - put
    absolute_put = np.abs(put)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ratio = np.where(call > absolute_put, call / absolute_put, put / call)
    ratio = np.nan_to_num(ratio, nan=np.nan, posinf=_MAX_RATIO, neginf=-_MAX_RATIO)
    return np.where(np.isfinite(call) & np.isfinite(put), ratio, np.nan)


def gex_features(
    gex: pl.DataFrame | None,
    observations: pl.DataFrame,
    features: tuple[FeatureSpec, ...],
    device: torch.device | str | None = None,
) -> pl.DataFrame:
    """Return unique minute keys and all selected ``__gex_<name>`` raw features.

    Baskets use at most the available distinct strikes. Empty above/below baskets
    have known zero exposure; absent chains or nonfinite selected exposure are
    unknown. Ratio is C/abs(P) when call dominance is strict, otherwise P/C.
    One-sided limits saturate at signed float64 maximum; both zero remain NaN.
    The default is vectorized CPU preparation. Explicit CUDA also includes input
    and output transfers; this preprocessing is independent of the GA device.
    """
    selected = tuple(feature for feature in features if feature.template in _TEMPLATES)
    values = _observations(observations)
    output = values.select(_KEYS)
    if len({feature.name for feature in selected}) != len(selected):
        raise ValueError("GEX feature names must be unique")
    baskets = {}
    for feature in selected:
        parameters = dict(feature.parameters)
        first = _basket(
            parameters, "1" if feature.template.endswith("_comparison") else ""
        )
        baskets[first] = None
        if feature.template.endswith("_comparison"):
            baskets[_basket(parameters, "2")] = None
    selected_device = torch.device("cpu" if device is None else device)
    if selected_device.type not in ("cpu", "cuda"):
        raise ValueError("GEX device must be CPU or CUDA")
    if not selected or values.is_empty():
        return output.with_columns(
            pl.Series(f"__gex_{feature.name}", [], dtype=pl.Float64)
            for feature in selected
        )
    if gex is None or gex.is_empty():
        return output.with_columns(
            pl.lit(float("nan")).alias(f"__gex_{feature.name}") for feature in selected
        )
    arrays = _prefixes(gex, values)
    if selected_device.type == "cuda":
        aggregate = _torch_baskets(*arrays, tuple(baskets), selected_device)
    else:
        aggregate = _numpy_baskets(*arrays, tuple(baskets))
    metrics = {}
    columns = []
    for feature in selected:
        parameters = dict(feature.parameters)
        comparison = feature.template.endswith("_comparison")
        name = feature.template.removesuffix("_comparison")
        first = _basket(parameters, "1" if comparison else "")
        if (name, first) not in metrics:
            metrics[name, first] = _metric(name, *aggregate[first])
        result = metrics[name, first]
        if comparison:
            second = _basket(parameters, "2")
            if (name, second) not in metrics:
                metrics[name, second] = _metric(name, *aggregate[second])
            other = metrics[name, second]
            result = np.where(
                np.isfinite(result) & np.isfinite(other), result > other, np.nan
            )
        columns.append(pl.Series(f"__gex_{feature.name}", result, dtype=pl.Float64))
    return output.with_columns(columns)
