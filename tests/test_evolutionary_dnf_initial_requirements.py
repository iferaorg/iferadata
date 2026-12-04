"""Population initialization honors per-slot requirements without pinning atoms."""

import pytest
import torch

from ifera.algorithms.evolutionary_dnf import EvolutionaryDNFOptimizer


def _constant_objective(bounds, _active):
    return bounds.new_ones(bounds.shape[0])


@pytest.mark.parametrize("fixed_active", [False, True])
@pytest.mark.parametrize("atom_probability", [0.0, 1.0])
def test_initial_requirements_apply_to_all_candidates_and_slots(
    fixed_active, atom_probability
):
    required = torch.tensor(
        [[False, False, False], [False, True, False], [False, False, True]]
    )
    optimizer = EvolutionaryDNFOptimizer(
        2,
        1,
        max_conjunctions=3,
        fixed_active_conjunctions=fixed_active,
        initial_atom_probability=atom_probability,
        initial_conjunction_probability=0.0,
        initial_required_features=required,
        device="cpu",
        seed=57,
    )
    # A caller can reuse the input tensor without changing the requirement.
    required.zero_()
    observed = []

    def inspect(generation, bounds, active, _objective, _fitness):
        assert generation == 0
        restricted = (bounds[..., 0] > 0) | (bounds[..., 1] < 1)
        assert restricted[:, 1, 1].all()
        assert restricted[:, 2, 2].all()
        assert not restricted[1, 0].any()
        if atom_probability == 0:
            assert (restricted[:, 1:].sum(-1) == 1).all()
        if fixed_active:
            assert active.all()
        else:
            expected = torch.zeros_like(active)
            expected[1, 0] = True
            assert torch.equal(active, expected)
        observed.append(generation)

    optimizer.set_evaluation_callback(inspect)
    optimizer.optimize(_constant_objective, max_population=7, generations=0)
    assert observed == [0]


def test_eligible_initial_atom_survives_projection_even_with_coarse_granularity():
    class CoarseGridOptimizer(EvolutionaryDNFOptimizer):
        def _random_bounds(self, size, generator):
            del generator
            return torch.tensor([[0.2, 1.0], [0.8, 1.0]]).expand(size, 2, 2, 2).clone()

        def _initial_restrictions(self, bounds):
            return super()._initial_restrictions(bounds.round())

    optimizer = CoarseGridOptimizer(
        0,
        2,
        max_conjunctions=2,
        initial_atom_probability=0,
        initial_required_features=torch.tensor([[True, True], [True, False]]),
        device="cpu",
        seed=20,
    )

    def objective(bounds, active):
        first = bounds[:, 0]
        second = bounds[:, 1]
        # The first row has an eligible interval which survives projection.
        torch.testing.assert_close(first[:, 1, 0], bounds.new_full((len(bounds),), 0.8))
        # The second row must repair the only eligible interval to an exact endpoint.
        torch.testing.assert_close(second[:, 0], torch.zeros_like(second[:, 0]))
        assert (second[:, 1, 0] == 0).all()
        assert (second[:, 1, 1] == 1).all()
        return _constant_objective(bounds, active)

    optimizer.optimize(objective, max_population=5, generations=0)


def test_initial_requirements_allow_later_mutation_to_remove_required_atoms():
    optimizer = EvolutionaryDNFOptimizer(
        1,
        0,
        max_conjunctions=1,
        fixed_active_conjunctions=True,
        initial_required_features=torch.ones(1, 1, dtype=torch.bool),
        crossover_rate=0,
        mutation_rate=1,
        atom_removal_probability=1,
        device="cpu",
        seed=20,
    )

    initial = optimizer.optimize(_constant_objective, max_population=6, generations=0)
    evolved = optimizer.optimize(_constant_objective, max_population=6, generations=1)

    assert initial.boolean_conditions == 1
    assert evolved.boolean_conditions == 0
    assert evolved.fitness > initial.fitness


@pytest.mark.parametrize("num_features", [0, 2])
def test_all_false_initial_requirements_keep_the_same_seeded_population(num_features):
    def evaluate(required):
        optimizer = EvolutionaryDNFOptimizer(
            num_features,
            0,
            max_conjunctions=2,
            initial_required_features=required,
            device="cpu",
            seed=38,
        )
        population = []
        optimizer.set_evaluation_callback(
            lambda _gen, b, a, _obj, _score: population.append((b.clone(), a.clone()))
        )
        optimizer.optimize(_constant_objective, max_population=10, generations=1)
        return population

    unrestricted = evaluate(None)
    explicitly_unrestricted = evaluate(torch.zeros(2, num_features, dtype=torch.bool))

    for expected, actual in zip(unrestricted, explicitly_unrestricted, strict=True):
        assert all(torch.equal(x, y) for x, y in zip(expected, actual, strict=True))


@pytest.mark.parametrize(
    "required",
    [
        [[True]],
        torch.ones(2, 1, dtype=torch.bool),
        torch.ones(1, 2, dtype=torch.int64),
    ],
)
def test_initial_requirements_validate_shape_and_dtype(required):
    with pytest.raises(ValueError, match="initial_required_features.*Boolean tensor"):
        EvolutionaryDNFOptimizer(
            1, 1, max_conjunctions=1, initial_required_features=required, device="cpu"
        )
