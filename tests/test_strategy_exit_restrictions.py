"""Strategy evolution seeds and scores exit-only restrictions by phase."""

from datetime import date
from pathlib import Path

import polars as pl
import pytest
import torch

from ifera.strategy_optimization._data import StrategyData
from ifera.strategy_optimization._evaluation import OptimizationMode, StrategyTensors
from ifera.strategy_optimization._features import FeatureSpec
from ifera.strategy_optimization._preparation import PreparedStrategy
from ifera.strategy_optimization._thresholds import round_bounds
from ifera.strategy_optimization.optimizer import _StrategyDNFOptimizer, _evolve


def _clock(category, *, granularity=0.25):
    return FeatureSpec("clock", "continuous", category, "time", granularity=granularity)


@pytest.mark.parametrize("mode", ["early_exit", "combined"])
@pytest.mark.parametrize("fixed_active", [False, True])
def test_generation_zero_seeds_exit_only_restrictions_after_rounding(
    mode, fixed_active
):
    features = (
        _clock("any"),
        FeatureSpec(
            "held",
            "continuous",
            "exit",
            "minutes_since_open",
            0.2,
            0.8,
            granularity=1.0,
        ),
    )
    optimizer = _StrategyDNFOptimizer(
        features,
        mode=mode,
        device="cpu",
        max_conjunctions=5,
        seed=21,
        initial_atom_probability=0,
        initial_conjunction_probability=0,
        fixed_active_conjunctions=fixed_active,
    )
    seen = []

    def observe(generation, bounds, active, _objectives, _scores):
        seen.append(generation)
        split = 3 if mode == "combined" else 0
        rounded = round_bounds(bounds, features)
        restricted = (rounded[..., 0] > 0) | (rounded[..., 1] < 1)
        assert restricted[:, split:, 1].all()
        if fixed_active:
            assert active.all()
        else:
            assert not active[0].any()
            assert active[1].tolist() == [True, False, False, False, False]
        if split:
            # The unrestricted seed still has no predicates in its entry clauses.
            assert not restricted[1, :split].any()

    optimizer.set_evaluation_callback(observe)
    optimizer.optimize(lambda bounds, _: bounds.new_ones(len(bounds)), 40, 0)

    assert seen == [0]


@pytest.mark.parametrize("mode", ["early_exit", "combined", "entry_filter"])
def test_penalty_uses_only_effective_restrictions_in_active_exit_clauses(mode):
    features = (
        FeatureSpec("ready", "bool", "exit", "is_day", parameters={"day": "Monday"}),
        _clock("any"),
        FeatureSpec("risk", "continuous", "entry", "position_risk"),
        FeatureSpec(
            "held", "continuous", "exit", "minutes_since_open", granularity=0.25
        ),
    )
    options = {"mode": mode, "device": "cpu", "max_conjunctions": 5}
    baseline = _StrategyDNFOptimizer(features, **options)
    penalized = _StrategyDNFOptimizer(features, missing_exit_only_penalty=2, **options)
    bounds = torch.tensor([0.0, 1.0]).repeat(9, 5, 4, 1)
    active = torch.ones(9, 5, dtype=torch.bool)
    # An exit-only restriction in another clause does not exempt a deficient clause.
    bounds[1, 3, 0, 0] = 1.0
    bounds[1, 4, 1, 0] = 0.5
    # Two deficient clauses still incur one divisor.
    bounds[2, 3:, 1, 0] = 0.5
    # Entry-only predicates are ignored in exit clauses.
    bounds[3, 4, 2, 0] = 0.5
    # Ignore an inactive clause and a threshold that rounds back to the endpoint.
    bounds[4, 4, 1, 0] = 0.5
    active[4, 4] = False
    bounds[5, 4, 1, 0] = 0.01
    # A Boolean exit-only predicate satisfies the requirement.
    bounds[6, 4, 1, 0] = 0.5
    bounds[6, 4, 0, 0] = 1.0
    # The continuous exit-only predicate disappears after rounding.
    bounds[7, 4, 1, 0] = 0.5
    bounds[7, 4, 3, 1] = 0.99
    # This is an entry clause in combined mode.
    bounds[8, 2, 1, 0] = 0.5
    objectives = torch.arange(1.0, 10.0)

    original = baseline.fitness(objectives, bounds, active)
    actual = penalized.fitness(objectives, bounds, active)

    expected = original.clone()
    if mode != "entry_filter":
        expected[[1, 2, 7]] /= 2.0
    if mode == "early_exit":
        expected[8] /= 2.0
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(objectives, torch.arange(1.0, 10.0))


@pytest.mark.parametrize("mode,expected", [("early_exit", 0.5), ("combined", 1.0)])
def test_custom_features_without_exit_only_and_combined_without_exit_slots(
    mode, expected
):
    optimizer = _StrategyDNFOptimizer(
        (_clock("any"),),
        mode=mode,
        device="cpu",
        max_conjunctions=1,
        seed=21,
        missing_exit_only_penalty=2.0,
        continuous_complexity_penalty=0.0,
    )
    scores = optimizer.fitness(
        torch.ones(1),
        torch.tensor([[[[0.5, 1.0]]]]),
        torch.ones(1, 1, dtype=torch.bool),
    )
    optimizer.optimize(lambda bounds, _: bounds.new_ones(len(bounds)), 4, 0)

    assert scores.item() == expected


@pytest.mark.parametrize("divisor", [True, None, "2", -1, 0, 0.5, torch.inf, torch.nan])
def test_missing_exit_only_penalty_requires_finite_divisor_at_least_one(divisor):
    with pytest.raises((TypeError, ValueError), match="missing_exit_only_penalty"):
        _StrategyDNFOptimizer((_clock("any"),), missing_exit_only_penalty=divisor)


def test_exit_penalty_applies_before_complexity_penalties_begin(monkeypatch):
    features = (
        _clock("any"),
        FeatureSpec(
            "held", "continuous", "exit", "minutes_since_open", granularity=0.25
        ),
    )
    optimizer = _StrategyDNFOptimizer(
        features,
        mode="early_exit",
        device="cpu",
        max_conjunctions=1,
        seed=21,
        mutation_rate=0,
        conjunction_mutation_rate=0,
        crossover_rate=0,
        missing_exit_only_penalty=2,
        continuous_complexity_penalty=1,
        complexity_penalty_percentage=50,
    )
    observed = []

    def initialize(population, _generator):
        # The exit-only lower bound rounds to zero, leaving one effective atom.
        population.bounds.copy_(torch.tensor([[0.49, 1.0], [0.01, 1.0]]))
        population.active.fill_(True)

    def observe(generation, _bounds, _active, objectives, scores):
        assert objectives.tolist() == [8.0, 8.0]
        observed.append((generation, scores.tolist()))

    monkeypatch.setattr(optimizer, "_initialize", initialize)
    optimizer.set_evaluation_callback(observe)
    result = optimizer.optimize(
        lambda bounds, _: bounds.new_full((len(bounds),), 8), 2, 2
    )

    assert observed == [(0, [4.0, 4.0]), (1, [4.0, 4.0]), (2, [2.0, 2.0])]
    assert result.fitness == 2.0


def test_evolve_penalty_can_prevent_simplifying_away_last_exit_only_atom(monkeypatch):
    features = (
        _clock("any", granularity=None),
        FeatureSpec("held", "continuous", "exit", "minutes_since_open"),
    )
    tensors = StrategyTensors(
        entry_features=torch.tensor([[0.0, 0.0]]),
        exit_features=torch.tensor([[0.25, 0.75], [0.75, 0.75]]),
        entry_ignored=torch.zeros(1, 2, dtype=torch.bool),
        exit_ignored=torch.zeros(2, 2, dtype=torch.bool),
        exit_trades=torch.tensor([0, 0]),
        exit_ror=torch.tensor([-0.5, 9.0]),
        original_ror=torch.tensor([0.0]),
        trade_days=torch.tensor([0]),
        market_days=1,
    )
    data = StrategyData(
        pl.DataFrame(),
        pl.DataFrame(),
        pl.DataFrame(),
        (date(2024, 1, 8),),
        Path("exit-restriction-test.csv"),
    )
    prepared = PreparedStrategy(data, features, tensors, pl.DataFrame())

    def initialize(_optimizer, population, _generator):
        population.bounds.copy_(torch.tensor([[0.5, 1.0], [0.5, 1.0]]))
        population.active.fill_(True)

    monkeypatch.setattr(_StrategyDNFOptimizer, "_initialize", initialize)

    def run(**params):
        return _evolve(
            prepared,
            OptimizationMode.EARLY_EXIT,
            lambda values: values.sum(dim=-1) + 1.0,
            {
                "device": "cpu",
                "max_conjunctions": 1,
                "max_population": 2,
                "generations": 0,
                "continuous_complexity_penalty": 0.1,
                **params,
            },
            2,
            False,
        )

    baseline, _, baseline_objective, baseline_fitness = run()
    penalized, _, penalized_objective, penalized_fitness = run(
        missing_exit_only_penalty=2.0
    )

    assert baseline.simplification_steps == 1
    assert penalized.simplification_steps == 0
    assert baseline.bounds[0, 1, 0].item() == 0.0
    assert penalized.bounds[0, 1, 0].item() == 0.5
    assert baseline.objective_value == penalized.objective_value == 10.0
    assert baseline_objective == penalized_objective == (10.0,)
    assert baseline_fitness == pytest.approx((10.0 / 1.1,))
    assert penalized_fitness == pytest.approx((10.0 / 1.2,))
