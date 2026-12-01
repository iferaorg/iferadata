"""Conjunction activation can stay fixed while feature restrictions evolve."""

import pytest
import torch

from ifera.algorithms.evolutionary_dnf import EvolutionaryDNFOptimizer


@pytest.mark.parametrize(
    "boolean_count,continuous_count", [(2, 1), (2, 0), (0, 2), (0, 0)]
)
@pytest.mark.parametrize("generations", [0, 4])
def test_fixed_active_flags_remain_true_in_objectives_callbacks_and_results(
    boolean_count, continuous_count, generations
):
    """Initialization and both evolutionary operators honor pinned activation."""
    optimizer = EvolutionaryDNFOptimizer(
        boolean_count,
        continuous_count,
        max_conjunctions=3,
        fixed_active_conjunctions=True,
        initial_conjunction_probability=0,
        conjunction_mutation_rate=1,
        crossover_rate=1,
        fine_grained_crossover_probability=1,
        mutation_rate=0.75,
        objective_batch_size=5,
        device="cpu",
        seed=11,
    )
    evaluated = []
    observed_generations = []

    def objective(bounds, active):
        assert active.all()
        assert active.dtype == torch.bool
        assert active.device == bounds.device
        evaluated.append(bounds.shape[0])
        return 1.0 + 0.001 * bounds.sum((1, 2, 3))

    def observe(generation, bounds, active, objectives, scores):
        assert active.all()
        assert active.shape == bounds.shape[:2]
        assert objectives.shape == scores.shape == (bounds.shape[0],)
        observed_generations.append(generation)

    optimizer.set_evaluation_callback(observe)
    result = optimizer.optimize(objective, max_population=12, generations=generations)

    assert observed_generations == list(range(generations + 1))
    assert result.active_conjunctions.all()
    assert result.evaluations == sum(evaluated)


@pytest.mark.parametrize("fine_probability", [0.0, 1.0])
def test_fixed_active_crossover_copies_bounds_without_drawing_or_inheriting_flags(
    monkeypatch, fine_probability
):
    """Whole-clause and fine crossover still mix conditions with activation fixed."""
    optimizer = EvolutionaryDNFOptimizer(
        0,
        1,
        max_conjunctions=2,
        fixed_active_conjunctions=True,
        crossover_rate=1,
        fine_grained_crossover_probability=fine_probability,
        crossover_swap_probability=1,
        device="cpu",
    )
    bounds = torch.tensor([0.1, 0.9]).expand(4, 2, 1, 2).clone()
    other_bounds = torch.tensor([0.2, 0.7]).expand_as(bounds).clone()
    active = torch.zeros(4, 2, dtype=torch.bool)
    other_active = torch.zeros_like(active)
    random = torch.rand
    draws = []

    def record_rand(*sizes, **kwargs):
        shape = tuple(sizes[0]) if len(sizes) == 1 else tuple(sizes)
        draws.append(shape)
        return random(*sizes, **kwargs)

    monkeypatch.setattr(torch, "rand", record_rand)
    optimizer._crossover(
        bounds,
        active,
        other_bounds,
        other_active,
        torch.Generator().manual_seed(17),
    )

    torch.testing.assert_close(bounds, other_bounds)
    assert active.all()
    assert not other_active.any()
    assert draws.count(tuple(active.shape)) == 1


def test_fixed_active_mutation_changes_bounds_without_drawing_activation_flips(
    monkeypatch,
):
    optimizer = EvolutionaryDNFOptimizer(
        1,
        1,
        max_conjunctions=2,
        fixed_active_conjunctions=True,
        mutation_rate=1,
        atom_removal_probability=1,
        conjunction_mutation_rate=1,
        device="cpu",
    )
    bounds = torch.tensor([[1.0, 1.0], [0.2, 0.8]]).expand(4, 2, 2, 2).clone()
    active = torch.zeros(4, 2, dtype=torch.bool)
    random = torch.rand
    draws = []

    def record_rand(*sizes, **kwargs):
        shape = tuple(sizes[0]) if len(sizes) == 1 else tuple(sizes)
        draws.append(shape)
        return random(*sizes, **kwargs)

    monkeypatch.setattr(torch, "rand", record_rand)
    optimizer._mutate(bounds, active, torch.Generator().manual_seed(23))

    assert (bounds[..., 0] == 0).all()
    assert (bounds[..., 1] == 1).all()
    assert active.all()
    assert tuple(active.shape) not in draws


def test_default_and_explicit_false_preserve_evolving_flags_and_seeded_rng_behavior():
    """The optional mode leaves the default search and seeded masks unchanged."""

    def run(**extra):
        optimizer = EvolutionaryDNFOptimizer(
            1,
            1,
            max_conjunctions=3,
            initial_conjunction_probability=0,
            conjunction_mutation_rate=1,
            device="cpu",
            seed=19,
            **extra,
        )
        masks = []
        optimizer.set_evaluation_callback(
            lambda _generation, _bounds, active, _objectives, _scores: masks.append(
                active.clone()
            )
        )
        result = optimizer.optimize(
            lambda bounds, _active: torch.ones(bounds.shape[0]),
            max_population=8,
            generations=3,
        )
        return result, masks

    default, default_masks = run()
    explicit, explicit_masks = run(fixed_active_conjunctions=False)
    assert default_masks[0].any()
    assert not default_masks[0].all()
    assert len(default_masks) == len(explicit_masks) == 4
    for default_mask, explicit_mask in zip(default_masks, explicit_masks):
        torch.testing.assert_close(default_mask, explicit_mask)
    torch.testing.assert_close(default.bounds, explicit.bounds)
    torch.testing.assert_close(
        default.active_conjunctions, explicit.active_conjunctions
    )
    assert default.objective_value == explicit.objective_value
    assert default.fitness == explicit.fitness


@pytest.mark.parametrize("value", [0, 1, None, "true", [], 0.0])
def test_fixed_active_option_requires_a_boolean(value):
    with pytest.raises(ValueError, match="fixed_active_conjunctions"):
        EvolutionaryDNFOptimizer(1, 0, fixed_active_conjunctions=value, device="cpu")


def test_final_simplification_keeps_fixed_flags_true_for_all_neighbors():
    """Removing the final restrictions preserves pinned conjunction activation."""

    class RestrictedStart(EvolutionaryDNFOptimizer):
        """Keep real initialization flags but give all rows a restricted genome."""

        def _initialize(self, population, generator):
            super()._initialize(population, generator)
            population.bounds[..., 0] = 0.25
            population.bounds[..., 1] = 0.75

    optimizer = RestrictedStart(
        0,
        1,
        max_conjunctions=2,
        fixed_active_conjunctions=True,
        initial_conjunction_probability=0,
        conjunction_mutation_rate=1,
        simplify=True,
        device="cpu",
        seed=7,
    )
    evaluated = []

    def objective(bounds, active):
        assert active.all()
        evaluated.append(bounds.shape[0])
        return torch.ones(bounds.shape[0])

    result = optimizer.optimize(objective, max_population=4, generations=0)

    assert result.active_conjunctions.tolist() == [True, True]
    assert (result.bounds[..., 0] == 0).all()
    assert (result.bounds[..., 1] == 1).all()
    assert result.simplification_steps == 4
    assert result.simplification_evaluations == 10
    assert result.evaluations == sum(evaluated) == 14
