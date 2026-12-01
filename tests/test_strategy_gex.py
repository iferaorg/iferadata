"""Ragged spot-relative GEX baskets preserve signed exposure and missingness."""

from datetime import datetime

import numpy as np
import polars as pl
import pytest
import torch

from ifera.strategy_optimization._features import FeatureSpec
from ifera.strategy_optimization._gex import gex_features


def _spec(metric, count=2, selection="near"):
    return FeatureSpec(
        metric,
        "continuous",
        "any",
        metric,
        parameters={"strikes": count, "selection": selection},
    )


@pytest.mark.parametrize("missing_side", ["call_gex", "put_gex"])
def test_missing_one_right_preserves_known_other_right_exposure(missing_side):
    instant = datetime(2026, 11, 13, 10)
    observations = pl.DataFrame(
        {"symbol": ["SPX"], "datetime": [instant], "underlying_price": [100.0]}
    )
    data = {
        "symbol": ["SPX", "SPX"],
        "datetime": [instant, instant],
        "strike": [99.0, 101.0],
        "call_gex": [3.0, 4.0],
        "put_gex": [-5.0, -6.0],
    }
    data[missing_side][1] = float("nan")
    features = tuple(
        _spec(name)
        for name in ("call_gex", "put_gex", "net_gex", "total_abs_gex", "gex_ratio")
    )

    actual = gex_features(pl.DataFrame(data), observations, features)

    known = "put_gex" if missing_side == "call_gex" else "call_gex"
    expected = -11.0 if known == "put_gex" else 7.0
    assert actual[f"__gex_{known}"][0] == expected
    for name in (missing_side, "net_gex", "total_abs_gex", "gex_ratio"):
        assert np.isnan(actual[f"__gex_{name}"][0])


def _chain(instant, spot=100.0, symbol="SPX"):
    gex = pl.DataFrame(
        {
            "symbol": [symbol] * 5,
            "datetime": [instant] * 5,
            "strike": [90.0, 95.0, 100.0, 105.0, 110.0],
            "call_gex": [1.0, 2.0, 3.0, 4.0, 5.0],
            "put_gex": [-5.0, -4.0, -3.0, -2.0, -1.0],
        }
    )
    observations = pl.DataFrame(
        {"symbol": [symbol], "datetime": [instant], "underlying_price": [spot]}
    )
    return gex, observations


@pytest.mark.parametrize(
    "selection,call,put",
    [("near", 5.0, -7.0), ("above", 9.0, -3.0), ("below", 3.0, -9.0)],
)
def test_spot_relative_baskets_derive_all_signed_metrics(selection, call, put):
    gex, observations = _chain(datetime(2026, 11, 13, 10))
    names = ("call_gex", "put_gex", "net_gex", "total_abs_gex", "gex_ratio")
    features = tuple(_spec(name, selection=selection) for name in names)
    actual = gex_features(gex, observations, features)
    ratio = call / -put if call > -put else put / call
    for name, expected in zip(names, (call, put, call + put, call - put, ratio)):
        assert actual[f"__gex_{name}"][0] == pytest.approx(expected)
    assert all(actual.schema[f"__gex_{name}"] == pl.Float64 for name in names)


@pytest.mark.parametrize("count,expected", [(1, 3.0), (2, 7.0)])
def test_nearest_ties_choose_lower_strike_before_higher(count, expected):
    gex, observations = _chain(datetime(2026, 11, 13, 10), spot=102.5)
    actual = gex_features(gex, observations, (_spec("call_gex", count),))
    assert actual["__gex_call_gex"][0] == expected


@pytest.mark.parametrize(
    "selection,expected", [("near", 15.0), ("above", 9.0), ("below", 3.0)]
)
@pytest.mark.parametrize("count", [100, 10**100])
def test_large_requested_baskets_use_only_available_distinct_strikes(
    selection, expected, count
):
    gex, observations = _chain(datetime(2026, 11, 13, 10))
    actual = gex_features(gex, observations, (_spec("call_gex", count, selection),))
    assert actual["__gex_call_gex"][0] == expected


def test_duplicate_contract_rows_are_aggregated_before_counting_distinct_strikes():
    instant = datetime(2026, 11, 13, 10)
    gex, observations = _chain(instant)
    split = gex.filter(pl.col("strike") == 100).with_columns(
        pl.col("call_gex", "put_gex") / 2
    )
    duplicated = pl.concat(
        (gex.filter(pl.col("strike") != 100), split, split)
    ).reverse()
    assert (
        gex_features(duplicated, observations, (_spec("call_gex"),))["__gex_call_gex"][
            0
        ]
        == 5
    )


@pytest.mark.parametrize("spot,selection", [(80.0, "below"), (120.0, "above")])
def test_empty_directional_baskets_are_known_zero_but_ratio_is_undefined(
    spot, selection
):
    gex, observations = _chain(datetime(2026, 11, 13, 10), spot=spot)
    features = tuple(
        _spec(name, selection=selection)
        for name in ("call_gex", "put_gex", "net_gex", "total_abs_gex", "gex_ratio")
    )
    actual = gex_features(gex, observations, features)
    assert actual["__gex_call_gex"][0] == actual["__gex_put_gex"][0] == 0
    assert actual["__gex_net_gex"][0] == actual["__gex_total_abs_gex"][0] == 0
    assert np.isnan(actual["__gex_gex_ratio"][0])


@pytest.mark.parametrize(
    "call,put,expected",
    [
        (2.0, -1.0, 2.0),
        (1.0, -2.0, -2.0),
        (1.0, -1.0, -1.0),
        (0.0, -1.0, -np.finfo(np.float64).max),
        (1.0, 0.0, np.finfo(np.float64).max),
        (0.0, 0.0, np.nan),
    ],
)
def test_signed_ratio_dominance_ties_and_one_sided_limits(call, put, expected):
    instant = datetime(2026, 11, 13, 10)
    gex, observations = _chain(instant)
    gex = gex.head(1).with_columns(
        pl.lit(call).alias("call_gex"), pl.lit(put).alias("put_gex")
    )
    actual = gex_features(gex, observations, (_spec("gex_ratio", 1),))[
        "__gex_gex_ratio"
    ][0]
    if np.isnan(expected):
        assert np.isnan(actual)
    else:
        assert actual == expected


@pytest.mark.parametrize(
    "metric,expected",
    [
        ("call_gex", 1.0),
        ("put_gex", 1.0),
        ("net_gex", 1.0),
        ("total_abs_gex", 0.0),
        ("gex_ratio", 1.0),
    ],
)
def test_comparisons_use_signed_metric_values(metric, expected):
    gex, observations = _chain(datetime(2026, 11, 13, 10))
    name = f"{metric}_comparison"
    spec = FeatureSpec(
        name,
        "bool",
        "any",
        name,
        parameters={
            "strikes1": 2,
            "selection1": "above",
            "strikes2": 2,
            "selection2": "below",
        },
    )
    # Above calls9>below3, puts-3>below-9, net6>-6, abs12==12, ratio3>-3.
    assert gex_features(gex, observations, (spec,))[f"__gex_{name}"][0] == expected


def test_ratio_comparison_preserves_undefined_baskets():
    gex, observations = _chain(datetime(2026, 11, 13, 10), spot=120)
    spec = FeatureSpec(
        "comparison",
        "bool",
        "any",
        "gex_ratio_comparison",
        parameters={
            "strikes1": 2,
            "selection1": "above",
            "strikes2": 2,
            "selection2": "below",
        },
    )
    assert np.isnan(gex_features(gex, observations, (spec,))["__gex_comparison"][0])


def test_absent_minutes_remain_missing_and_symbols_do_not_mix():
    instant = datetime(2026, 11, 13, 10)
    first, observations = _chain(instant)
    second, other_observations = _chain(instant, symbol="OTHER")
    second = second.with_columns(pl.col("call_gex") * 2, pl.col("put_gex") * 3)
    missing = observations.with_columns(pl.col("datetime") + pl.duration(minutes=1))
    all_observations = pl.concat((other_observations, observations, missing))
    actual = gex_features(
        pl.concat((first, second)), all_observations, (_spec("call_gex"),)
    )
    assert actual["symbol"].to_list() == ["OTHER", "SPX", "SPX"]
    assert actual["__gex_call_gex"][:2].to_list() == [10.0, 5.0]
    assert np.isnan(actual["__gex_call_gex"][2])


def test_group_prefixes_do_not_lose_small_exposure_after_a_large_previous_minute():
    instant = datetime(2026, 11, 13, 10)
    first, observations = _chain(instant)
    first = first.with_columns(pl.lit(1e20).alias("call_gex"))
    second = first.with_columns(
        pl.col("datetime") + pl.duration(minutes=1), pl.lit(1e-6).alias("call_gex")
    )
    observations = observations.with_columns(
        pl.col("datetime") + pl.duration(minutes=1)
    )
    assert gex_features(pl.concat((first, second)), observations, (_spec("call_gex"),))[
        "__gex_call_gex"
    ][0] == pytest.approx(2e-6, rel=1e-15)


def test_invalid_exposure_does_not_contaminate_other_baskets_or_minutes():
    instant = datetime(2026, 11, 13, 10)
    gex, observations = _chain(instant)
    bad = gex.with_columns(
        pl.when(pl.col("strike") == 90)
        .then(float("nan"))
        .otherwise(pl.col("call_gex"))
        .alias("call_gex")
    )
    future = gex.with_columns(pl.col("datetime") + pl.duration(minutes=1))
    next_observation = observations.with_columns(
        pl.col("datetime") + pl.duration(minutes=1)
    )
    features = (
        replace_spec("above", "call_gex", 2, "above"),
        replace_spec("below", "call_gex", 2, "below"),
        _spec("put_gex", 2, "below"),
    )
    result = gex_features(
        pl.concat((bad, future)), pl.concat((observations, next_observation)), features
    )
    assert result["__gex_above"].to_list() == [9, 9]
    assert np.isnan(result["__gex_below"][0])
    assert result["__gex_below"][1] == 3
    assert result["__gex_put_gex"].to_list() == [-9, -9]


def replace_spec(name, metric, count=2, selection="near"):
    return FeatureSpec(
        name,
        "continuous",
        "any",
        metric,
        parameters={"strikes": count, "selection": selection},
    )


def test_observations_are_unique_without_mutating_inputs_and_conflicts_are_rejected():
    gex, observations = _chain(datetime(2026, 11, 13, 10))
    duplicated = pl.concat((observations, observations))
    original_gex, original_observations = gex.clone(), duplicated.clone()
    actual = gex_features(gex, duplicated, (_spec("call_gex"),))
    assert actual.height == 1
    assert gex.equals(original_gex)
    assert duplicated.equals(original_observations)
    conflicted = pl.concat(
        (
            observations,
            observations.with_columns(pl.lit(101.0).alias("underlying_price")),
        )
    )
    with pytest.raises(ValueError, match="conflicting"):
        gex_features(gex, conflicted, (_spec("call_gex"),))


@pytest.mark.parametrize("data", [None, pl.DataFrame()])
def test_missing_chain_source_returns_float_nan_columns(data):
    _, observations = _chain(datetime(2026, 11, 13, 10))
    actual = gex_features(data, observations, (_spec("call_gex"),))
    assert actual.schema["__gex_call_gex"] == pl.Float64
    assert np.isnan(actual["__gex_call_gex"][0])


def test_empty_observations_and_unused_features_preserve_key_schema():
    gex, observations = _chain(datetime(2026, 11, 13, 10))
    empty = gex_features(gex, observations.head(0), (_spec("call_gex"),))
    assert empty.height == 0
    assert empty.schema["datetime"] == observations.schema["datetime"]
    assert gex_features(gex, observations, ()).columns == ["symbol", "datetime"]


@pytest.mark.parametrize(
    "count,selection",
    [
        (True, "near"),
        (0, "near"),
        (-1, "near"),
        (1.5, "near"),
        (2, "nearest"),
        (2, "invalid"),
    ],
)
def test_invalid_basket_parameters_raise_before_calculation(count, selection):
    gex, observations = _chain(datetime(2026, 11, 13, 10))
    with pytest.raises(ValueError, match="GEX"):
        gex_features(gex, observations, (_spec("call_gex", count, selection),))


@pytest.mark.parametrize(
    "column,value", [("strike", np.nan), ("call_gex", -1.0), ("put_gex", 1.0)]
)
def test_invalid_chain_contract_raises(column, value):
    gex, observations = _chain(datetime(2026, 11, 13, 10))
    gex = gex.with_columns(pl.lit(value).alias(column))
    with pytest.raises(ValueError, match="GEX"):
        gex_features(gex, observations, (_spec("call_gex"),))


def test_duplicate_feature_names_and_unsupported_device_are_rejected():
    gex, observations = _chain(datetime(2026, 11, 13, 10))
    spec = _spec("call_gex")
    with pytest.raises(ValueError, match="unique"):
        gex_features(gex, observations, (spec, spec))
    with pytest.raises(ValueError, match="CPU or CUDA"):
        gex_features(gex, observations, (spec,), device="mps")


def _reference_metric(name, call, put):
    if name == "call_gex":
        return call
    if name == "put_gex":
        return put
    if name == "net_gex":
        return call + put
    if name == "total_abs_gex":
        return call - put
    if call == put == 0:
        return np.nan
    if call > -put:
        return call / -put if put else np.finfo(np.float64).max
    return put / call if call else -np.finfo(np.float64).max


def _reference_basket(chain, spot, count, selection):
    strikes = list(chain)
    if selection == "near":
        selected = sorted(strikes, key=lambda strike: (abs(strike - spot), strike))[
            :count
        ]
    elif selection == "above":
        selected = sorted(strike for strike in strikes if strike > spot)[:count]
    else:
        selected = sorted(
            (strike for strike in strikes if strike < spot), reverse=True
        )[:count]
    # Sum a given set in the same order regardless of its selection spelling.
    return tuple(
        sum(chain[strike][side] for strike in sorted(selected)) for side in (0, 1)
    )


def test_random_ragged_chains_match_independent_sorting_reference_and_share_baskets(
    monkeypatch,
):
    from datetime import timedelta
    from ifera.strategy_optimization import _gex

    rng = np.random.default_rng(17)
    rows, minutes, chains = [], [], []
    for index in range(25):
        instant = datetime(2026, 11, 13, 10) + timedelta(minutes=index)
        spot = float(rng.uniform(75, 135))
        strikes = np.sort(
            rng.choice(
                np.arange(80.0, 130.0, 0.5),
                size=int(rng.integers(1, 40)),
                replace=False,
            )
        )
        chain = {}
        for strike in strikes:
            call, put = float(rng.uniform(0, 1e4)), -float(rng.uniform(0, 1e4))
            chain[float(strike)] = (call, put)
            rows.append(
                {
                    "symbol": "SPX",
                    "datetime": instant,
                    "strike": strike,
                    "call_gex": call,
                    "put_gex": put,
                }
            )
        minutes.append({"symbol": "SPX", "datetime": instant, "underlying_price": spot})
        chains.append(chain)
    features = tuple(
        replace_spec(f"{metric}_{count}_{selection}", metric, count, selection)
        for metric in ("call_gex", "put_gex", "net_gex", "total_abs_gex", "gex_ratio")
        for count in (1, 2, 5, 50)
        for selection in ("near", "above", "below")
    )
    calls = []
    original_near = _gex._numpy_near

    def count_near(*arguments):
        calls.append(arguments[-1])
        return original_near(*arguments)

    monkeypatch.setattr(_gex, "_numpy_near", count_near)
    actual = gex_features(
        pl.from_dicts(rows).reverse(), pl.from_dicts(minutes), features
    )

    assert sorted(calls) == [1, 2, 5, max(len(chain) for chain in chains)]
    for feature in features:
        expected = []
        for observation, chain in zip(minutes, chains):
            call, put = _reference_basket(
                chain,
                observation["underlying_price"],
                feature.parameters["strikes"],
                feature.parameters["selection"],
            )
            expected.append(_reference_metric(feature.template, call, put))
        np.testing.assert_allclose(
            actual[f"__gex_{feature.name}"].to_numpy(),
            expected,
            rtol=1e-12,
            atol=1e-8,
            equal_nan=True,
        )


def test_benchmark_fixture_and_small_cpu_run():
    from benchmarks.benchmark_gex import make_fixture, run_benchmark

    data, observations, features = make_fixture(3, 7)
    assert data.height == 21
    assert observations.height == 3
    assert len(features) == 10
    assert data["call_gex"].min() >= 0
    assert data["put_gex"].max() <= 0
    result = run_benchmark(minutes=3, strikes=7, repeats=1, warmups=0)
    assert result["device"] == "cpu"
    assert result["gex_rows"] == 21
    assert result["median_ms"] > 0
    assert np.isfinite(result["checksum"])
    with pytest.raises(ValueError, match="positive"):
        make_fixture(0, 7)
    with pytest.raises(ValueError, match="repeats"):
        run_benchmark(repeats=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_torch_ragged_baskets_match_numpy_with_missing_chains_and_rights(device):
    from benchmarks.benchmark_gex import make_fixture
    from ifera.strategy_optimization import _gex

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    data, observations, _features = make_fixture(9, 13)
    first_instant = observations["datetime"][0]
    data = data.with_columns(
        pl.when((pl.col("datetime") == first_instant) & (pl.col("strike") == 5000))
        .then(float("nan"))
        .otherwise(pl.col("put_gex"))
        .alias("put_gex")
    )
    observations = pl.concat(
        (
            observations,
            observations.tail(1).with_columns(
                pl.col("datetime") + pl.duration(minutes=1)
            ),
        )
    )
    arrays = _gex._prefixes(data, observations)
    baskets = ((50, "near"), (50, "above"), (50, "below"), (2, "near"), (1, "near"))
    expected = _gex._numpy_baskets(*arrays, baskets)

    actual = _gex._torch_baskets(*arrays, baskets, torch.device(device))

    for basket in baskets:
        for left, right in zip(actual[basket], expected[basket]):
            np.testing.assert_allclose(left, right, rtol=0, atol=0, equal_nan=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_public_feature_values_match_cpu_and_return_polars_columns():
    from benchmarks.benchmark_gex import make_fixture

    data, observations, features = make_fixture(25, 101)
    expected = gex_features(data, observations, features, device="cpu")

    actual = gex_features(data, observations, features, device="cuda")

    assert actual.columns == expected.columns
    assert actual.schema == expected.schema
    np.testing.assert_allclose(
        actual.select(pl.exclude("symbol", "datetime")).to_numpy(),
        expected.select(pl.exclude("symbol", "datetime")).to_numpy(),
        rtol=0,
        atol=0,
        equal_nan=True,
    )
