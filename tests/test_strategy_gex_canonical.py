"""Canonical GEX inputs bypass only proven redundant grouping and sorting."""

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from ifera.strategy_optimization import _gex
from ifera.strategy_optimization._features import load_features

_FIRST = datetime(2026, 11, 13, 10)
_LATER = _FIRST + timedelta(minutes=1)
_KEY_SCHEMA = {"symbol": pl.String, "datetime": pl.Datetime("us"), "strike": pl.Float64}


@pytest.mark.parametrize(
    "rows,expected",
    [
        ([], True),
        ([("SPX", _FIRST, 100.0)], True),
        (
            [
                ("NDX", _LATER, 100.0),
                ("SPX", _FIRST, 100.0),
                ("SPX", _FIRST, 110.0),
                ("SPX", _LATER, 90.0),
            ],
            True,
        ),
        ([("SPX", _FIRST, 100.0), ("SPX", _FIRST, 100.0)], False),
        (
            [("SPX", _FIRST, 100.0), ("SPX", _FIRST, 110.0), ("SPX", _FIRST, 100.0)],
            False,
        ),
        ([("SPX", _FIRST, 110.0), ("SPX", _FIRST, 100.0)], False),
        ([("SPX", _LATER, 100.0), ("SPX", _FIRST, 110.0)], False),
        ([("SPX", _FIRST, 100.0), ("NDX", _LATER, 110.0)], False),
        ([(None, _FIRST, 100.0)], False),
        ([("SPX", None, 100.0)], False),
        ([("SPX", _FIRST, None)], False),
        ([("SPX", _FIRST, float("nan"))], False),
        ([("SPX", _FIRST, float("inf"))], False),
        ([("SPX", _FIRST, -float("inf"))], False),
    ],
)
def test_canonical_guard_proves_sortedness_and_uniqueness_without_null_keys(
    rows, expected
):
    frame = pl.DataFrame(rows, schema=_KEY_SCHEMA, orient="row")
    assert _gex._sorted_unique_strikes(frame) is expected


def _ragged_inputs():
    gex = pl.DataFrame(
        {
            "symbol": ["NDX", "NDX", "SPX", "SPX", "SPX", "SPX"],
            "datetime": [_LATER, _LATER, _FIRST, _FIRST, _FIRST, _LATER],
            "strike": [100.0, 110.0, 99.0, 101.0, 102.0, 100.0],
            "call_gex": [1e30, 2e30, 1.0, None, 8.0, 2.0],
            "put_gex": [-1e30, -2e30, -4.0, -2.0, -7.0, None],
        },
        schema={**_KEY_SCHEMA, "call_gex": pl.Float64, "put_gex": pl.Float64},
    )
    observations = pl.DataFrame(
        {
            "symbol": ["SPX", "MISSING", "NDX", "SPX"],
            "datetime": [_LATER, _FIRST, _LATER, _FIRST],
            "underlying_price": [100.0, 100.0, 105.0, 100.0],
        }
    )
    return gex, observations


def test_canonical_fragmented_data_skips_duplicate_grouping_and_sorting(monkeypatch):
    gex, observations = _ragged_inputs()
    gex = pl.concat((gex.head(2), gex.slice(2, 3), gex.tail(1)), rechunk=False)
    assert gex.n_chunks() > 1
    original_group_by = pl.DataFrame.group_by

    def group_by(frame, *keys, **kwargs):
        if keys == ("symbol", "datetime", "strike"):
            pytest.fail("Canonical strike rows must skip duplicate aggregation")
        return original_group_by(frame, *keys, **kwargs)

    def unexpected_sort(*_args, **_kwargs):
        pytest.fail("Canonical strike rows must skip sorting")

    monkeypatch.setattr(pl.DataFrame, "group_by", group_by)
    monkeypatch.setattr(pl.DataFrame, "sort", unexpected_sort)
    arrays = _gex._prefixes(gex, observations)
    assert arrays[0].tolist() == [100.0, 110.0, 99.0, 101.0, 102.0, 100.0, 0.0]
    assert arrays[3].tolist() == [1, 0, 2, 3]


@pytest.mark.parametrize("layout", ["canonical", "reverse", "duplicate", "empty"])
def test_prefixes_exactly_match_the_original_aggregation_path(layout, monkeypatch):
    gex, observations = _ragged_inputs()
    if layout == "reverse":
        gex = gex.reverse()
    elif layout == "duplicate":
        gex = pl.concat((gex, gex.slice(2, 1))).sort("symbol", "datetime", "strike")
    elif layout == "empty":
        gex = gex.head(0)
    original = gex.clone()
    actual = _gex._prefixes(gex, observations)
    with monkeypatch.context() as patch:
        patch.setattr(_gex, "_sorted_unique_strikes", lambda _frame: False)
        expected = _gex._prefixes(gex, observations)
    for left, right in zip(actual, expected):
        np.testing.assert_array_equal(left, right)
        assert left.dtype == right.dtype
    assert gex.equals(original)
    if layout == "canonical":
        # The first small group follows a group of magnitude1e30; it must reset.
        assert actual[1][0, 2] == 1.0
        assert actual[3].tolist() == [1, 0, 2, 3]


def test_public_metrics_preserve_ragged_missing_right_and_symbol_semantics(monkeypatch):
    gex, observations = _ragged_inputs()
    features = tuple(feature for feature in load_features() if feature.needs_gex)
    actual = _gex.gex_features(gex, observations, features)
    with monkeypatch.context() as patch:
        patch.setattr(_gex, "_sorted_unique_strikes", lambda _frame: False)
        expected = _gex.gex_features(gex, observations, features)
    assert actual.equals(expected)


@pytest.mark.parametrize("column,value", [("call_gex", -1.0), ("put_gex", 1.0)])
def test_canonical_path_keeps_invalid_exposure_sign_errors(column, value):
    gex, observations = _ragged_inputs()
    gex = gex.with_columns(pl.lit(value).alias(column))
    with pytest.raises(
        ValueError, match="calls must be nonnegative and puts nonpositive"
    ):
        _gex._prefixes(gex, observations)


@pytest.mark.parametrize("strike", [None, float("nan"), float("inf")])
def test_invalid_selected_strikes_still_raise_the_original_error(strike):
    gex, observations = _ragged_inputs()
    gex = gex.with_columns(pl.lit(strike, dtype=pl.Float64).alias("strike"))
    with pytest.raises(ValueError, match="GEX strike values must be finite"):
        _gex._prefixes(gex, observations)


def test_duplicate_values_are_aggregated_before_sign_validation(monkeypatch):
    gex = pl.DataFrame(
        {
            "symbol": ["SPX", "SPX"],
            "datetime": [_FIRST, _FIRST],
            "strike": [100.0, 100.0],
            "call_gex": [-1.0, 5.0],
            "put_gex": [-2.0, -4.0],
        }
    )
    observations = pl.DataFrame(
        {"symbol": ["SPX"], "datetime": [_FIRST], "underlying_price": [100.0]}
    )
    actual = _gex._prefixes(gex, observations)
    assert actual[1][:, 0].tolist() == [4.0, -6.0, 0.0, 0.0]
    with monkeypatch.context() as patch:
        patch.setattr(_gex, "_sorted_unique_strikes", lambda _frame: False)
        expected = _gex._prefixes(gex, observations)
    for left, right in zip(actual, expected):
        np.testing.assert_array_equal(left, right)


def test_invalid_keys_outside_requested_minutes_do_not_affect_valid_groups():
    gex, observations = _ragged_inputs()
    extra = gex.head(1).with_columns(
        pl.lit("UNUSED").alias("symbol"), pl.lit(None, dtype=pl.Float64).alias("strike")
    )
    actual = _gex._prefixes(pl.concat((gex, extra)), observations)
    expected = _gex._prefixes(gex, observations)
    for left, right in zip(actual, expected):
        np.testing.assert_array_equal(left, right)
