"""Read and expand strike selection grid dimensions from YAML."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from pathlib import Path
from typing import Any

import yaml

from ._features import _mapping

_FIRST_METHODS = ("delta", "percent", "std30")
_SECOND_METHODS = ("delta", "percent", "offset", "std30")
_GRID_FIELDS = {"first_leg", "second_leg", "stop_loss", "profit_target"}
_RANGE_FIELDS = {"start", "stop", "step"}
_FINANCING = {"credit", "debit"}


@dataclass(frozen=True)
class StrikeMethod:
    """One strike-selection method and its configured target value."""

    method: str
    value: float


@dataclass(frozen=True)
class StrikeGrid:
    """Expanded dimensions with delta and std30 pair constraints."""

    first: tuple[StrikeMethod, ...]
    second: tuple[StrikeMethod | None, ...]
    stop_losses: tuple[float | None, ...]
    profit_targets: tuple[float | None, ...]
    credit: bool

    def second_for(self, first: StrikeMethod) -> tuple[StrikeMethod | None, ...]:
        """Keep ordered delta and std30 pairs and independent offset choices."""
        descending = self.credit and first.method == "delta"
        return tuple(
            second
            for second in self.second
            if second is None
            or second.method not in ("delta", "std30")
            or (
                second.method == first.method
                and (
                    second.value < first.value
                    if descending
                    else second.value > first.value
                )
            )
        )


def _exact_number(value: object, label: str) -> Fraction:
    """Read a finite YAML number using its decimal representation."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{label} must be a finite number")
    return Fraction(str(value))


def _expand_range(definition: dict[str, Any], label: str) -> set[float]:
    """Expand inclusive stepped ranges without binary rounding at shared endpoints."""
    if definition.keys() != _RANGE_FIELDS:
        raise ValueError(f"{label} ranges require start, stop, and step")
    start, stop, step = (
        _exact_number(definition[key], f"{label}.{key}")
        for key in ("start", "stop", "step")
    )
    if step <= 0 or start > stop:
        raise ValueError(f"{label} range requires a positive step and start <= stop")
    count = (stop - start) // step + 1
    if count > 1_000_000:
        raise ValueError(f"{label} range exceeds one million values")
    return {float(start + index * step) for index in range(count)}


def _expand_values(
    entries: object, label: str, *, allow_none: bool = False
) -> tuple[tuple[float, ...], bool]:
    """Collect sorted unique numeric values and track a separate null choice."""
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{label} must be a nonempty list of values or ranges")
    values: set[float] = set()
    has_none = False
    for entry in entries:
        if isinstance(entry, dict):
            values.update(_expand_range(entry, label))
        elif entry is None and allow_none:
            has_none = True
        else:
            values.add(float(_exact_number(entry, label)))
    return tuple(sorted(values)), has_none


def _strike_methods(
    config: object, leg: str, *, credit: bool
) -> tuple[StrikeMethod, ...]:
    """Expand supported strike methods for the requested leg and financing."""
    method_names = _FIRST_METHODS if leg == "first_leg" else _SECOND_METHODS
    groups = _mapping(config, leg)
    if extras := groups.keys() - _FINANCING:
        raise ValueError(f"{leg} contains unknown financing groups {sorted(extras)}")
    group = "credit" if credit else "debit"
    methods = _mapping(groups.get(group), f"{leg}.{group}")
    if extras := methods.keys() - set(method_names):
        raise ValueError(f"{leg}.{group} contains unknown methods {sorted(extras)}")
    expanded = []
    for method in method_names:
        if method not in methods:
            continue
        label = f"{leg}.{group}.{method}"
        values, _ = _expand_values(methods[method], label)
        if method == "delta" and any(not 0 <= value <= 1 for value in values):
            raise ValueError(f"{label} values must be between 0 and 1")
        if leg == "second_leg" and method in ("percent", "offset") and values[0] <= 0:
            raise ValueError(f"{label} values must be positive")
        expanded.extend(StrikeMethod(method, value) for value in values)
    if not expanded:
        raise ValueError(f"{leg}.{group} must contain at least one strike method")
    return tuple(expanded)


def _exit_thresholds(
    config: object, name: str, *, credit: bool
) -> tuple[float | None, ...]:
    """Drop stop or profit thresholds outside the supported premium range."""
    values, has_none = _expand_values(config, name, allow_none=True)
    thresholds: tuple[float | None, ...]
    if name == "stop_loss":
        if any(value >= 0 for value in values):
            raise ValueError("stop_loss values must be negative")
        thresholds = tuple(value for value in values if credit or value > -100)
    else:
        if any(value <= 0 for value in values):
            raise ValueError("profit_target values must be positive")
        thresholds = tuple(value for value in values if not credit or value < 100)
    if has_none:
        thresholds += (None,)
    if not thresholds:
        raise ValueError(f"{name} has no applicable values for the strategy")
    return thresholds


def load_strike_grid(
    path: Path | str | None = None, *, credit: bool, spread: bool
) -> StrikeGrid:
    """Load the selected grid and validate that it contains a usable combination.

    Each dimension accepts scalar numbers and inclusive ``{start, stop, step}``
    ranges. Percentages are percentage points, and only exit thresholds accept
    YAML null as an explicit disabled choice. Single-leg strategies use a single
    null second leg; their configuration may omit the second-leg dimension.
    """
    config_file = Path(__file__).with_name("default_strike_grid.yaml")
    with (config_file if path is None else Path(path)).open(encoding="utf-8") as stream:
        config = _mapping(yaml.safe_load(stream), "Strike configuration")
    if extras := config.keys() - _GRID_FIELDS:
        raise ValueError(
            f"Strike configuration contains unknown fields {sorted(extras)}"
        )
    first = _strike_methods(config.get("first_leg"), "first_leg", credit=credit)
    second = (
        _strike_methods(config.get("second_leg"), "second_leg", credit=credit)
        if spread
        else (None,)
    )
    grid = StrikeGrid(
        first,
        second,
        _exit_thresholds(config.get("stop_loss"), "stop_loss", credit=credit),
        _exit_thresholds(config.get("profit_target"), "profit_target", credit=credit),
        credit,
    )
    if not any(grid.second_for(method) for method in first):
        raise ValueError("Strike configuration has no compatible leg pairs")
    return grid


def single_strike_grid(
    first: StrikeMethod,
    second: StrikeMethod | None,
    stop_loss: float | None,
    profit_target: float | None,
    *,
    credit: bool,
    spread: bool,
) -> StrikeGrid:
    """Build a one-configuration grid using the YAML grid's value checks."""
    if spread != (second is not None):
        raise ValueError("Only vertical spreads require a second leg")
    group = "credit" if credit else "debit"
    return StrikeGrid(
        _strike_methods(
            {group: {first.method: [first.value]}}, "first_leg", credit=credit
        ),
        (
            (None,)
            if second is None
            else _strike_methods(
                {group: {second.method: [second.value]}}, "second_leg", credit=credit
            )
        ),
        _exit_thresholds([stop_loss], "stop_loss", credit=credit),
        _exit_thresholds([profit_target], "profit_target", credit=credit),
        credit,
    )
