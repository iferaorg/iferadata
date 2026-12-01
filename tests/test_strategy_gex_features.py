"""Gamma-exposure schemas, prepared observations, and saved rule metadata."""

from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
import torch
import yaml

from ifera.strategy_optimization import _features
from ifera.strategy_optimization._conditions import (
    SavedConditions,
    load_conditions,
    save_conditions,
)
from ifera.strategy_optimization._evaluation import (
    OptimizationMode,
    StrategyEvaluator,
    StrategyTensors,
)
from ifera.strategy_optimization._features import (
    GEX_COMPARISON_TEMPLATES,
    GEX_TEMPLATES,
    FeatureSpec,
    build_features,
    load_features,
)

_ALL_GEX = sorted(GEX_TEMPLATES | GEX_COMPARISON_TEMPLATES)


def _parameters(template):
    if template in GEX_COMPARISON_TEMPLATES:
        return {
            "strikes1": 50,
            "selection1": "above",
            "strikes2": 50,
            "selection2": "below",
        }
    return {"strikes": 50, "selection": "near"}


def _selected(tmp_path, template, parameters):
    path = tmp_path / "selected.yaml"
    path.write_text(
        yaml.safe_dump(
            {"features": {"selected": {"template": template, **parameters}}}
        ),
        encoding="utf-8",
    )
    return load_features(path)[0]


def _gex_features():
    return tuple(feature for feature in load_features() if feature.needs_gex)


def _observations():
    first = datetime(2024, 1, 8, 13)
    return pl.DataFrame({"datetime": [first + timedelta(minutes=i) for i in range(3)]})


def test_default_gex_features_use_requested_baskets_and_boolean_first_order():
    features = load_features()
    assert len(features) == 65
    assert sum(feature.kind == "bool" for feature in features) == 29
    selected = _gex_features()
    assert len(selected) == 10
    assert {feature.template for feature in selected} == set(_ALL_GEX)
    for feature in selected:
        assert feature.category == "any"
        assert not feature.needs_daily_history
        assert feature.parameters == _parameters(feature.template)
        assert feature.kind == (
            "bool" if feature.template in GEX_COMPARISON_TEMPLATES else "continuous"
        )
    assert all(feature.kind == "bool" for feature in selected[:5])
    assert all(feature.kind == "continuous" for feature in selected[5:])


@pytest.mark.parametrize("template", _ALL_GEX)
def test_custom_gex_subset_resolves_package_owned_metadata(tmp_path, template):
    feature = _selected(tmp_path, template, _parameters(template))
    assert feature.needs_gex
    assert feature.name == "selected"
    assert feature.parameters == _parameters(template)


@pytest.mark.parametrize("template", _ALL_GEX)
@pytest.mark.parametrize("invalid", [0, -1, True, 1.5, "50"])
def test_gex_basket_size_must_be_positive_integer(tmp_path, template, invalid):
    parameters = _parameters(template)
    key = "strikes1" if template in GEX_COMPARISON_TEMPLATES else "strikes"
    parameters[key] = invalid
    with pytest.raises(ValueError, match=f"{key} must be an integer >= 1"):
        _selected(tmp_path, template, parameters)


@pytest.mark.parametrize("invalid", [0, -1, False, 2.5, "50"])
def test_second_comparison_basket_is_validated_independently(tmp_path, invalid):
    parameters = _parameters("call_gex_comparison")
    parameters["strikes2"] = invalid
    with pytest.raises(ValueError, match="strikes2 must be an integer >= 1"):
        _selected(tmp_path, "call_gex_comparison", parameters)


@pytest.mark.parametrize("template", _ALL_GEX)
@pytest.mark.parametrize("invalid", ["nearest", "up", None, True, []])
def test_gex_selection_must_name_supported_direction(tmp_path, template, invalid):
    parameters = _parameters(template)
    key = "selection1" if template in GEX_COMPARISON_TEMPLATES else "selection"
    parameters[key] = invalid
    with pytest.raises(ValueError, match=f"{key} must be near, above, or below"):
        _selected(tmp_path, template, parameters)


def test_second_comparison_direction_is_validated_independently(tmp_path):
    parameters = _parameters("net_gex_comparison")
    parameters["selection2"] = "up"
    with pytest.raises(ValueError, match="selection2 must be near, above, or below"):
        _selected(tmp_path, "net_gex_comparison", parameters)


@pytest.mark.parametrize("selection", ["near", "above", "below"])
def test_all_supported_gex_selections_load(tmp_path, selection):
    feature = _selected(tmp_path, "net_gex", {"strikes": 1, "selection": selection})
    assert feature.parameters == {"strikes": 1, "selection": selection}


def test_gex_parameters_do_not_accept_missing_or_unrelated_fields(tmp_path):
    with pytest.raises(ValueError, match="requires parameters"):
        _selected(tmp_path, "net_gex", {"selection": "near"})
    with pytest.raises(ValueError, match="requires parameters"):
        _selected(tmp_path, "net_gex", {"strikes": 50, "selection": "near", "days": 14})


def test_non_gex_features_do_not_require_option_chain_snapshots():
    assert not FeatureSpec("time", "continuous", "any", "time").needs_gex
    assert not FeatureSpec("delta", "continuous", "any", "leg_delta").needs_gex


def test_precomputed_gex_values_are_normalized_without_recomputing_baskets():
    features = _gex_features()
    observations = _observations().with_columns(
        *[
            pl.Series(
                f"__gex_{feature.name}",
                (
                    [0.0, 1.0, float("nan")]
                    if feature.kind == "bool"
                    else [
                        feature.min_value,
                        (feature.min_value + feature.max_value) / 2,
                        feature.max_value,
                    ]
                ),
            )
            for feature in features
        ]
    )
    original = observations.clone()

    actual = build_features(observations, pl.DataFrame(), features)

    expected = torch.tensor([[0.0, 1.0, float("nan")]] * 5 + [[0.0, 0.5, 1.0]] * 5).T
    torch.testing.assert_close(actual, expected, equal_nan=True)
    assert observations.equals(original)


def test_missing_precomputed_gex_preserves_unavailable_boolean_and_continuous_values():
    actual = build_features(_observations(), pl.DataFrame(), _gex_features())
    assert actual.shape == (3, 10)
    assert torch.isnan(actual).all()
    bounds = torch.tensor([[[[0.0, 0.0]]], [[[1.0, 1.0]]], [[[0.0, 1.0]]]])
    matches = StrategyEvaluator._matches(
        bounds,
        torch.ones(3, 1, dtype=torch.bool),
        actual[:, :1],
        torch.zeros(3, 1, dtype=torch.bool),
        torch.tensor([True]),
    )
    assert matches.tolist() == [[False] * 3, [False] * 3, [True] * 3]


def test_signed_ratio_extremes_remain_finite_and_clip_to_normalization_range():
    feature = next(
        feature for feature in _gex_features() if feature.template == "gex_ratio"
    )
    maximum = np.finfo(np.float64).max
    observations = _observations().with_columns(
        pl.Series(f"__gex_{feature.name}", [maximum, -maximum, float("nan")])
    )
    actual = build_features(observations, pl.DataFrame(), (feature,))
    torch.testing.assert_close(
        actual, torch.tensor([[1.0], [0.0], [float("nan")]]), equal_nan=True
    )


def test_saved_gex_snapshots_restore_calculators_baskets_and_phase_decisions(
    tmp_path, monkeypatch
):
    features = _gex_features()
    bounds = torch.zeros(5, len(features), 2)
    bounds[..., 1] = 1.0
    bounds[0, :5] = torch.tensor([1.0, 1.0])
    bounds[2, 5:] = torch.tensor([0.2, 0.8])
    bounds[3, :5] = torch.tensor([0.0, 0.0])
    bounds[3, 5:] = torch.tensor([0.4, 1.0])
    active = torch.tensor([True, False, True, True, False])
    saved = SavedConditions(OptimizationMode.COMBINED, features, bounds, active)
    path = save_conditions(saved, tmp_path / "gex.conditions.yaml")

    def unavailable_defaults(*_args, **_kwargs):
        raise AssertionError("Rule snapshots must not consult live feature YAML")

    monkeypatch.setattr(_features, "load_features", unavailable_defaults)
    restored = load_conditions(path)

    assert restored.features == features
    assert all(feature.needs_gex for feature in restored.features)
    assert restored.bounds.dtype == torch.float32
    assert restored.bounds.shape == (4, 10, 2)
    values = torch.tensor(
        [[1.0] * 5 + [0.5] * 5, [0.0] * 5 + [0.3] * 5, [0.0] * 5 + [0.9] * 5]
    )
    tensors = StrategyTensors(
        values,
        torch.tensor(
            [
                [0.0] * 5 + [0.3] * 5,
                [0.0] * 5 + [0.6] * 5,
                [1.0] * 5 + [0.8] * 5,
                [0.0] * 5 + [0.7] * 5,
                [0.0] * 5 + [0.9] * 5,
                [0.0] * 5 + [0.9] * 5,
            ]
        ),
        torch.zeros_like(values, dtype=torch.bool),
        torch.zeros(6, 10, dtype=torch.bool),
        torch.tensor([0, 0, 1, 1, 2, 2]),
        torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0, 60.0]),
        torch.tensor([5.0, -10.0, 15.0]),
        torch.tensor([0, 2, 3]),
        5,
    )
    expected = StrategyEvaluator(tensors, features, saved.mode).evaluate(
        bounds[None], active[None]
    )
    assert expected.exit_indices.tolist() == [[1, 3, -1]]
    actual = StrategyEvaluator(
        replace(tensors), restored.features, restored.mode
    ).evaluate(restored.bounds[None], restored.active[None])
    for field in ("entered", "exit_indices", "daily_ror"):
        torch.testing.assert_close(
            getattr(actual, field), getattr(expected, field), rtol=0, atol=0
        )
