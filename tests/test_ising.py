import itertools
import json

import numpy as np
import pytest

from spin_glass_qaoa.frustration import plaquette_frustration
from spin_glass_qaoa.instances import (
    chain,
    rectangular_lattice,
    sherrington_kirkpatrick,
    square_lattice,
    triangle,
)
from spin_glass_qaoa.ising import IsingModel, indices_to_spins


@pytest.mark.parametrize(
    ("model", "spectrum", "counts"),
    [
        (chain(2), [-1, 1], [2, 2]),
        (chain(2, "antiferromagnetic"), [-1, 1], [2, 2]),
        (square_lattice(2, "ferromagnetic"), [-4, 0, 4], [2, 12, 2]),
        (square_lattice(2, "antiferromagnetic"), [-4, 0, 4], [2, 12, 2]),
        (triangle(), [-1, 3], [6, 2]),
        (square_lattice(2, seed=0), [-2, 2], [8, 8]),
    ],
)
def test_small_model_energies(model, spectrum, counts):
    spins = indices_to_spins(np.arange(1 << model.n), model.n)
    energies = model.energies(spins)
    levels, frequencies = np.unique(energies, return_counts=True)
    np.testing.assert_array_equal(levels, spectrum)
    np.testing.assert_array_equal(frequencies, counts)
    np.testing.assert_array_equal(energies, energies[::-1])


def test_signed_interactions_and_batch_energies_with_fields():
    model = IsingModel(3, ((0, 1, 2.0), (2, 1, -0.5), (0, 2, 0.0)), (0.3, 0.0, -0.1))
    assert model.n_interactions == 2
    assert model.energy([1, 1, -1]) == pytest.approx(-2.9)
    assert chain(2).energy([1, 1]) == -1
    assert chain(2, "antiferromagnetic").energy([1, 1]) == 1
    spins = np.asarray(list(itertools.product([1, -1], repeat=3)))
    manual = [-2 * a * b + 0.5 * b * c - 0.3 * a + 0.1 * c for a, b, c in spins]
    np.testing.assert_allclose(model.energies(spins.reshape(2, 4, 3)), np.reshape(manual, (2, 4)))
    basis_spins = indices_to_spins(np.arange(8), 3)
    manual_basis = [-2 * a * b + 0.5 * b * c - 0.3 * a + 0.1 * c for a, b, c in basis_spins]
    np.testing.assert_allclose(model.energies(basis_spins), manual_basis)
    assert manual_basis[0] != manual_basis[-1]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n": 0},
        {"n": 2.5},
        {"edges": ((0, 0, 1),)},
        {"edges": ((0, 2, 1),)},
        {"edges": ((0.0, 1, 1),)},
        {"edges": ((1, 0, 0), (0, 1, 1))},
        {"edges": ((0, 1, float("inf")),)},
        {"edges": ((0, 1, "1"),)},
        {"fields": (0,)},
        {"fields": (0, float("nan"))},
        {"shape": (1, 3)},
    ],
)
def test_invalid_models(kwargs):
    with pytest.raises(ValueError):
        IsingModel(**({"n": 2} | kwargs))


@pytest.mark.parametrize("spins", ([0, 1], [1j, 1], [1, 2], ["1", "-1"], [1]))
def test_invalid_spins(spins):
    with pytest.raises(ValueError):
        chain(2).energy(spins)


def test_plaquette_frustration():
    zero = square_lattice(2, "antiferromagnetic")
    assert plaquette_frustration(zero).fraction == 0
    odd = square_lattice(2, seed=0)
    assert plaquette_frustration(odd).frustrated == ((0, 1, 3, 2),)
    assert plaquette_frustration(odd).fraction == 1
    assert plaquette_frustration(triangle()).fraction is None
    incomplete = IsingModel(4, ((0, 1, 1), (0, 2, -1), (1, 3, 1)), shape=(2, 2))
    assert plaquette_frustration(incomplete).fraction is None


def test_generation_and_serialization():
    lattice = rectangular_lattice(3, 4, q=0.7, seed=27)
    assert lattice == rectangular_lattice(3, 4, q=0.7, seed=27)
    assert lattice.edges != rectangular_lattice(3, 4, q=0.7, seed=1).edges
    assert len(lattice.edges) == 17
    assert all(w == 1 for _, _, w in rectangular_lattice(3, 4, q=0, seed=0).edges)
    assert all(w == -1 for _, _, w in rectangular_lattice(3, 4, q=1, seed=0).edges)
    assert IsingModel.from_dict(json.loads(json.dumps(lattice.to_dict()))) == lattice
    with pytest.raises(ValueError, match="seed"):
        rectangular_lattice(3, 4)


def test_sk_generation_is_seeded_fully_connected_and_normalised():
    n, seed = 12, 42
    instance = sherrington_kirkpatrick(n, seed=seed)
    assert instance == sherrington_kirkpatrick(n, seed=seed)
    assert instance.edges != sherrington_kirkpatrick(n, seed=43).edges
    assert instance.zero_field
    pairs, bonds = itertools.combinations(range(n), 2), 66
    assert [(i, j) for i, j, _ in instance.edges] == list(pairs)
    expected = np.random.default_rng(seed).standard_normal(bonds) / np.sqrt(n)
    np.testing.assert_allclose([weight for _, _, weight in instance.edges], expected)
    assert IsingModel.from_dict(json.loads(json.dumps(instance.to_dict()))) == instance
