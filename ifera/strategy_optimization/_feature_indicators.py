"""Calculate daily indicators with causal, independently replaceable last bars."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from . import _indicators

if TYPE_CHECKING:
    from ._features import FeatureSpec

_CALCULATORS: dict[str, Callable[..., _indicators.FloatArray]] = {
    "rsi": _indicators.rsi,
    "stoch": _indicators.stochastic,
    "cci": _indicators.cci,
    "adx": _indicators.adx,
    "momentum": _indicators.momentum,
    "macd": _indicators.macd,
    "stoch_rsi": _indicators.stoch_rsi,
    "williams_r": _indicators.williams_r,
    "ultimate": _indicators.ultimate,
    "mfi": _indicators.mfi,
    "chande": _indicators.chande,
}
BOOLEAN_INDICATORS = frozenset(
    ("underlying_above_ma", "ma_comparison", "macd_above_signal")
)
INDICATOR_TEMPLATES = frozenset(_CALCULATORS) | BOOLEAN_INDICATORS


def _above(left: _indicators.FloatArray, right: _indicators.FloatArray):
    """Keep missing Boolean indicators unknown instead of turning them false."""
    return np.where(np.isfinite(left) & np.isfinite(right), left > right, np.nan)


def _ma_values(bars: _indicators.FloatArray, template: str, arguments: dict[str, Any]):
    """Compare complete daily close histories with their moving averages."""
    kind = arguments["ma_type"]
    if template == "underlying_above_ma":
        return _above(
            bars[:, -1, 3],
            _indicators.moving_average(bars, arguments["days"], kind),
        )
    return _above(
        _indicators.moving_average(bars, arguments["days1"], kind),
        _indicators.moving_average(bars, arguments["days2"], kind),
    )


def _daily_values(
    bars: _indicators.FloatArray, template: str, arguments: dict[str, Any]
):
    """Dispatch complete-session kernels, preserving indicator missingness."""
    if template in ("underlying_above_ma", "ma_comparison"):
        return _ma_values(bars, template, arguments)
    if template == "macd_above_signal":
        values = _indicators.macd(bars, **arguments, component="histogram")
        return _above(values, np.zeros_like(values))
    return _CALCULATORS[template](bars, **arguments)


def _snapshot(
    history: _indicators.FloatArray,
    current: _indicators.FloatArray,
    template: str,
    arguments: dict[str, Any],
) -> _indicators.FloatArray:
    """Share recursive historical states across all minutes of a session."""
    if template == "adx":
        return _indicators.adx_snapshot(history, current, **arguments)
    if template in ("macd", "macd_above_signal"):
        options = {**arguments}
        if template == "macd_above_signal":
            options["component"] = "histogram"
        values = _indicators.macd_snapshot(history, current, **options)
        return (
            _above(values, np.zeros_like(values))
            if template == "macd_above_signal"
            else values
        )
    kind = arguments["ma_type"]
    if template == "underlying_above_ma":
        average = _indicators.moving_average_snapshot(
            history, current, arguments["days"], kind
        )
        return _above(current[:, 3], average)
    first = _indicators.moving_average_snapshot(
        history, current, arguments["days1"], kind
    )
    second = _indicators.moving_average_snapshot(
        history, current, arguments["days2"], kind
    )
    return _above(first, second)


def _window_size(template: str, arguments: dict[str, Any]) -> int:
    """Include the comparison bar and all nested smoothing warmup where needed."""
    if template == "ultimate":
        return max(arguments["short"], arguments["medium"], arguments["long"]) + 1
    size = arguments["days"]
    if template in ("momentum", "mfi", "chande"):
        size += 1
    if template in ("stoch", "stoch_rsi"):
        size += arguments["smooth_k"] - 1
        if arguments["component"] == "d":
            size += arguments["smooth_d"] - 1
    if template == "stoch_rsi":
        size += arguments["rsi_days"] - 1
    return size


class IndicatorContext:
    """Share immutable daily and minute input arrays across one feature build.

    Current OHLC and volume arrays are created lazily: completed-session-only
    features do not require intraday OHLC fields. MFI's volume column is kept
    separate from four-column indicator inputs.
    """

    def __init__(self, observations: pl.DataFrame, history: pl.DataFrame) -> None:
        required = {"date", "open", "high", "low", "close"}
        if not required <= set(history.columns):
            raise ValueError(
                f"Daily indicator history requires columns {sorted(required)}"
            )
        self._history = history.sort("date")
        if self._history["date"].n_unique() != self._history.height:
            raise ValueError("Daily indicator history must have unique session dates")
        self._observations = observations
        self._bars = (
            self._history.select("open", "high", "low", "close")
            .to_numpy()
            .astype(np.float64)
        )
        history_dates = np.asarray(
            self._history["date"].to_list(), dtype="datetime64[D]"
        )
        observation_dates = np.asarray(
            observations["datetime"].dt.date().to_list(), dtype="datetime64[D]"
        )
        self._groups = tuple(
            (
                np.flatnonzero(observation_dates == session),
                int(np.searchsorted(history_dates, session)),
            )
            for session in np.unique(observation_dates)
        )
        self._bars_with_volume: _indicators.FloatArray | None = None
        self._current: _indicators.FloatArray | None = None
        self._current_with_volume: _indicators.FloatArray | None = None

    def _history_bars(self, volume: bool) -> _indicators.FloatArray:
        """Add genuine historical volume only for calculators that require it."""
        if not volume:
            return self._bars
        if self._bars_with_volume is None:
            historical_volume = (
                self._history["volume"].to_numpy().astype(np.float64)
                if "volume" in self._history.columns
                else np.full(self._history.height, np.nan)
            )
            self._bars_with_volume = np.column_stack((self._bars, historical_volume))
        return self._bars_with_volume

    def _current_bars(self, volume: bool) -> _indicators.FloatArray:
        """Convert current partial bars once, leaving absent volume unknown."""
        if self._current is None:
            self._current = (
                self._observations.select(
                    "day_open", "day_high", "day_low", "underlying_price"
                )
                .to_numpy()
                .astype(np.float64)
            )
        if not volume:
            return self._current
        if self._current_with_volume is None:
            current_volume = (
                self._observations["day_volume"].to_numpy().astype(np.float64)
                if "day_volume" in self._observations.columns
                else np.full(self._observations.height, np.nan)
            )
            self._current_with_volume = np.column_stack((self._current, current_volume))
        return self._current_with_volume

    def calculate(self, spec: FeatureSpec) -> _indicators.FloatArray:
        """Advance the unchanged indicator kernels using shared causal inputs."""
        volume = spec.template == "mfi"
        bars = self._history_bars(volume)
        values = np.full(self._observations.height, np.nan)
        arguments = dict(spec.parameters)
        days_ago = arguments.pop("days_ago", 0)
        current_bars = (
            self._current_bars(volume)
            if not days_ago
            else np.empty((0, bars.shape[1]), dtype=np.float64)
        )
        recursive = spec.template in {"adx", "macd"} | BOOLEAN_INDICATORS
        for indices, prior_count in self._groups:
            if days_ago:
                end = max(0, prior_count - days_ago + 1)
                if end:
                    values[indices] = _daily_values(
                        bars[None, :end], spec.template, arguments
                    )[0]
                continue
            current = current_bars[indices]
            if recursive:
                values[indices] = _snapshot(
                    bars[:prior_count], current, spec.template, arguments
                )
                continue
            size = _window_size(spec.template, arguments)
            preceding = bars[max(0, prior_count - size + 1) : prior_count]
            previous = np.broadcast_to(preceding, (len(indices), *preceding.shape))
            combined = np.concatenate((previous, current[:, None]), axis=1)
            values[indices] = _daily_values(combined, spec.template, arguments)
        return values


def indicator_feature(
    observations: pl.DataFrame,
    history: pl.DataFrame,
    spec: FeatureSpec,
    *,
    context: IndicatorContext | None = None,
) -> _indicators.FloatArray:
    """Use completed prior sessions and only the current minute's partial OHLCV."""
    selected = (
        context if context is not None else IndicatorContext(observations, history)
    )
    return selected.calculate(spec)
