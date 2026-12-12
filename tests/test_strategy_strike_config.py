"""Strike configuration expands, validates, and filters its grid dimensions."""

from collections import Counter

import pytest
import yaml

from ifera.strategy_optimization._strike_config import StrikeMethod, load_strike_grid


def _config(tmp_path, **changes):
    config = {
        "first_leg": {"credit": {"delta": [0.4]}, "debit": {"delta": [0.6]}},
        "second_leg": {
            "credit": {"delta": [0.2], "offset": [5]},
            "debit": {"delta": [0.8], "offset": [5]},
        },
        "stop_loss": [-25, None],
        "profit_target": [50, None],
        **changes,
    }
    path = tmp_path / "grid.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


@pytest.mark.parametrize("credit", [True, False])
def test_packaged_grid_includes_requested_methods_ranges_and_exclusions(credit):
    grid = load_strike_grid(credit=credit, spread=True)

    assert Counter(item.method for item in grid.first) == {
        "delta": 49,
        "percent": 50,
        "std30": 50,
    }
    first_deltas = tuple(item.value for item in grid.first if item.method == "delta")
    assert (first_deltas[0], first_deltas[-1]) == (
        (0.02, 0.5) if credit else (0.5, 0.98)
    )
    first_percent = tuple(item.value for item in grid.first if item.method == "percent")
    first_std = tuple(item.value for item in grid.first if item.method == "std30")
    assert first_percent == first_std
    assert (first_percent[0], first_percent[-1]) == (
        (-0.5, -0.01) if credit else (0.01, 0.5)
    )
    second = grid.second_for(StrikeMethod("delta", 0.5))
    second_delta = tuple(
        item.value for item in second if item and item.method == "delta"
    )
    assert len(second_delta) == 49
    assert (second_delta[0], second_delta[-1]) == (
        (0.01, 0.49) if credit else (0.51, 0.99)
    )
    assert tuple(item.value for item in second if item and item.method == "offset") == (
        5,
        10,
        15,
        20,
        25,
        30,
        35,
        40,
    )
    assert (grid.stop_losses[0], grid.stop_losses[-2:]) == (
        -500 if credit else -95,
        (-5, None),
    )
    assert (grid.profit_targets[0], grid.profit_targets[-2:]) == (
        5,
        (95 if credit else 1500, None),
    )


def test_ranges_have_inclusive_decimal_endpoints_and_merge_duplicate_choices(tmp_path):
    path = _config(
        tmp_path,
        first_leg={
            "credit": {
                "delta": [
                    {"start": 0.1, "stop": 0.3, "step": 0.1},
                    {"start": 0.3, "stop": 0.65, "step": 0.1},
                    0.3,
                    0.1,
                ]
            }
        },
        stop_loss=[
            None,
            {"start": -100, "stop": -50, "step": 25},
            {"start": -50, "stop": -25, "step": 5},
            None,
        ],
    )

    grid = load_strike_grid(path, credit=True, spread=True)

    assert tuple(item.value for item in grid.first) == (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
    assert grid.stop_losses == (-100, -75, -50, -45, -40, -35, -30, -25, None)


@pytest.mark.parametrize("credit,expected_delta", [(True, 0.2), (False, 0.8)])
def test_second_delta_targets_require_delta_first_and_correct_order(
    tmp_path, credit, expected_delta
):
    seconds = {"delta": [0.2, 0.5, 0.8], "percent": [0.2], "offset": [5]}
    path = _config(tmp_path, second_leg={"credit": seconds, "debit": seconds})
    grid = load_strike_grid(path, credit=credit, spread=True)

    offsets = (StrikeMethod("percent", 0.2), StrikeMethod("offset", 5))
    assert grid.second_for(StrikeMethod("delta", 0.5)) == (
        StrikeMethod("delta", expected_delta),
        *offsets,
    )
    assert grid.second_for(StrikeMethod("percent", 0.2)) == offsets
    assert grid.second_for(StrikeMethod("std30", 0.2)) == offsets


@pytest.mark.parametrize("credit", [True, False])
def test_second_std30_targets_require_a_lower_first_std30(tmp_path, credit):
    side = "credit" if credit else "debit"
    path = _config(
        tmp_path,
        first_leg={side: {"delta": [0.4], "percent": [0.1], "std30": [-0.2, 0, 0.2]}},
        second_leg={
            side: {
                "offset": [5],
                "std30": [{"start": -0.3, "stop": 0.3, "step": 0.1}],
            }
        },
    )
    grid = load_strike_grid(path, credit=credit, spread=True)

    offset = StrikeMethod("offset", 5)
    assert grid.second_for(StrikeMethod("std30", -0.2)) == (
        offset,
        *(StrikeMethod("std30", value) for value in (-0.1, 0, 0.1, 0.2, 0.3)),
    )
    assert grid.second_for(StrikeMethod("std30", 0.2)) == (
        offset,
        StrikeMethod("std30", 0.3),
    )
    assert grid.second_for(StrikeMethod("delta", 0.4)) == (offset,)
    assert grid.second_for(StrikeMethod("percent", 0.1)) == (offset,)


def test_single_leg_ignores_second_leg_and_filters_unreachable_debit_stops(tmp_path):
    path = _config(
        tmp_path,
        second_leg=None,
        stop_loss=[-150, -100, -99, None],
        profit_target=[100, 125, None],
    )

    grid = load_strike_grid(str(path), credit=False, spread=False)

    assert grid.second == grid.second_for(grid.first[0]) == (None,)
    assert grid.stop_losses == (-99, None)
    assert grid.profit_targets == (100, 125, None)


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"unknown": []}, "unknown fields"),
        ({"first_leg": {}}, "first_leg.credit"),
        ({"first_leg": {"credit": {"offset": [5]}}}, "unknown methods"),
        ({"first_leg": {"credit": {"delta": [1.1]}}}, "between 0 and 1"),
        ({"second_leg": {"credit": {"percent": [0]}}}, "must be positive"),
        ({"second_leg": {"credit": {"delta": [0.4, 0.6]}}}, "no compatible leg pairs"),
        ({"second_leg": {"credit": {"std30": [0.4]}}}, "no compatible leg pairs"),
        (
            {
                "first_leg": {"credit": {"std30": [0.2]}},
                "second_leg": {"credit": {"std30": [0.1, 0.2]}},
            },
            "no compatible leg pairs",
        ),
        ({"stop_loss": []}, "nonempty list"),
        ({"stop_loss": [True]}, "finite number"),
        ({"stop_loss": [float("-inf")]}, "finite number"),
        ({"stop_loss": [1]}, "must be negative"),
        ({"profit_target": [-1]}, "must be positive"),
        ({"profit_target": [100]}, "no applicable values"),
        ({"profit_target": [{"start": 5, "step": 2}]}, "require start, stop, and step"),
        (
            {"profit_target": [{"start": 5, "stop": 1, "step": 2}]},
            "positive step and start <= stop",
        ),
        (
            {"profit_target": [{"start": 5, "stop": 10, "step": 0}]},
            "positive step and start <= stop",
        ),
    ],
)
def test_invalid_or_empty_grid_dimensions_raise_clear_errors(
    tmp_path, changes, message
):
    with pytest.raises(ValueError, match=message):
        load_strike_grid(_config(tmp_path, **changes), credit=True, spread=True)
