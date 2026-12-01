"""Shared indicator inputs retain independent, causal per-snapshot results."""

from dataclasses import replace
from datetime import datetime

import numpy as np
import polars as pl
import pytest

from ifera.strategy_optimization._feature_indicators import (
    INDICATOR_TEMPLATES,
    IndicatorContext,
    _daily_values,
    indicator_feature,
)
from ifera.strategy_optimization._features import build_features, load_features
from tests.test_strategy_optimization_features import _history, _observations

_INDICATORS = tuple(
    spec for spec in load_features() if spec.template in INDICATOR_TEMPLATES
)


def _reference(observations, history, spec):
    """Rebuild each complete history independently, without input/state sharing."""
    result = []
    arguments = dict(spec.parameters)
    days_ago = arguments.pop("days_ago", 0)
    fields = ["open", "high", "low", "close"]
    if spec.template == "mfi":
        if "volume" not in history.columns:
            history = history.with_columns(pl.lit(float("nan")).alias("volume"))
        fields.append("volume")
    for observation in observations.iter_rows(named=True):
        completed = history.filter(
            pl.col("date") < observation["datetime"].date()
        ).sort("date")
        bars = completed.select(fields).to_numpy().astype(np.float64)
        if days_ago:
            end = max(0, bars.shape[0] - days_ago + 1)
            if not end:
                result.append(float("nan"))
                continue
            bars = bars[:end]
        else:
            current = [
                observation["day_open"],
                observation["day_high"],
                observation["day_low"],
                observation["underlying_price"],
            ]
            if spec.template == "mfi":
                current.append(observation.get("day_volume", float("nan")))
            bars = np.concatenate(
                (bars, np.asarray(current, dtype=np.float64)[None]), axis=0
            )
        result.append(_daily_values(bars[None], spec.template, arguments)[0])
    return np.asarray(result)


@pytest.mark.parametrize(
    "spec,days_ago",
    [
        (spec, offset)
        for spec in _INDICATORS
        for offset in (0, 2)
        if offset == 0 or "days_ago" in spec.parameters
    ],
    ids=lambda value: value.name if hasattr(value, "name") else str(value),
)
def test_shared_context_matches_independently_rebuilt_full_histories(spec, days_ago):
    history = _history().with_columns(pl.lit(1000.0).alias("volume"))
    observations = _observations().with_columns(pl.lit(100.0).alias("day_volume"))
    if "days_ago" in spec.parameters:
        spec = replace(spec, parameters={**spec.parameters, "days_ago": days_ago})
    context = IndicatorContext(observations, history)

    np.testing.assert_allclose(
        context.calculate(spec),
        _reference(observations, history, spec),
        rtol=1e-11,
        atol=1e-11,
        equal_nan=True,
    )


@pytest.mark.parametrize("with_volume", [False, True])
def test_mfi_volume_does_not_leak_into_other_indicator_ohlc_columns(with_volume):
    history, observations = _history(), _observations()
    if with_volume:
        history = history.with_columns(pl.lit(1000.0).alias("volume"))
        observations = observations.with_columns(pl.lit(100.0).alias("day_volume"))
    original_history, original_observations = history.clone(), observations.clone()
    context = IndicatorContext(observations, history)
    cci = next(spec for spec in _INDICATORS if spec.template == "cci")
    mfi = next(spec for spec in _INDICATORS if spec.template == "mfi")

    before = context.calculate(cci)
    mfi_values = context.calculate(mfi)
    after = context.calculate(cci)

    np.testing.assert_array_equal(before, after)
    np.testing.assert_allclose(after, _reference(observations, history, cci))
    assert np.isfinite(mfi_values).all() if with_volume else np.isnan(mfi_values).all()
    assert history.equals(original_history)
    assert observations.equals(original_observations)


@pytest.mark.parametrize("template", ["rsi", "adx", "macd", "mfi"])
def test_completed_session_indicators_require_no_current_ohlc_fields(template):
    history = _history().with_columns(pl.lit(1000.0).alias("volume"))
    observations = _observations().select("datetime")
    original = next(spec for spec in _INDICATORS if spec.template == template)
    spec = replace(original, parameters={**original.parameters, "days_ago": 1})
    context = IndicatorContext(observations, history)

    np.testing.assert_allclose(
        context.calculate(spec),
        _reference(observations, history, spec),
        rtol=1e-11,
        atol=1e-11,
        equal_nan=True,
    )
    np.testing.assert_array_equal(
        indicator_feature(observations, history, spec), context.calculate(spec)
    )


def test_missing_current_volume_only_invalidates_its_own_snapshot():
    history = _history().with_columns(pl.lit(1000.0).alias("volume"))
    observations = _observations().with_columns(
        pl.Series("day_volume", [None, 100.0], dtype=pl.Float64)
    )
    context = IndicatorContext(observations, history)
    mfi = next(spec for spec in _INDICATORS if spec.template == "mfi")
    values = context.calculate(mfi)

    assert np.isnan(values[0])
    assert np.isfinite(values[1])
    np.testing.assert_allclose(
        values, _reference(observations, history, mfi), equal_nan=True
    )


def test_context_preserves_unsorted_observation_order_across_sessions():
    history = _history().reverse()
    observations = pl.concat(
        (
            _observations().tail(1),
            _observations()
            .head(1)
            .with_columns(pl.lit(datetime(2025, 3, 20, 12)).alias("datetime")),
            _observations().head(1),
        )
    )
    context = IndicatorContext(observations, history)
    for spec in _INDICATORS:
        np.testing.assert_allclose(
            context.calculate(spec),
            _reference(observations, history, spec),
            rtol=1e-11,
            atol=1e-11,
            equal_nan=True,
        )


def test_shared_feature_build_does_not_read_future_or_completed_current_day_bars():
    observations = _observations()
    history = _history(120)
    first_session = observations["datetime"][0].date()
    changed = history.with_columns(
        *[
            pl.when(pl.col("date") >= first_session)
            .then(pl.col(name) * 10)
            .otherwise(pl.col(name))
            .alias(name)
            for name in ("open", "high", "low", "close")
        ]
    )

    np.testing.assert_array_equal(
        build_features(observations, history, _INDICATORS).numpy(),
        build_features(observations, changed, _INDICATORS).numpy(),
    )


@pytest.mark.parametrize("count", [0, 5])
def test_shared_context_preserves_empty_results_and_indicator_warmup(count):
    observations, history = _observations(), _history(count)
    context = IndicatorContext(observations, history)
    for spec in _INDICATORS:
        np.testing.assert_array_equal(
            context.calculate(spec), indicator_feature(observations, history, spec)
        )
    empty = IndicatorContext(observations.head(0), history)
    for spec in _INDICATORS:
        assert empty.calculate(spec).shape == (0,)


def test_context_rejects_duplicate_session_dates_and_missing_history_fields():
    history, observations = _history(), _observations()
    with pytest.raises(ValueError, match="unique session dates"):
        IndicatorContext(observations, pl.concat((history, history.head(1))))
    with pytest.raises(ValueError, match="Daily indicator history requires"):
        IndicatorContext(observations, history.drop("close"))
