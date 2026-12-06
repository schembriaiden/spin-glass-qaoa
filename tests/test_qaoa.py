import math

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import Statevector

from spin_glass_qaoa.backends import IdealSimulator, sample_counts
from spin_glass_qaoa.instances import chain, square_lattice, triangle
from spin_glass_qaoa.ising import (
    IsingModel,
    bitstring_to_index,
    index_to_bitstring,
    indices_to_spins,
    spins_to_indices,
)
from spin_glass_qaoa.metrics import bitstring_energy, measured_energies
from spin_glass_qaoa.qaoa import QAOACircuit, analytical_depth_one_angles, cost_hamiltonian


@pytest.fixture
def asymmetric():
    return IsingModel(3, ((0, 1, 0.7), (1, 2, -1.3)), (0.2, -0.1, 0.9))


def test_encoding_and_measured_bit_order(asymmetric):
    np.testing.assert_array_equal(indices_to_spins(1, 3), [-1, 1, 1])
    np.testing.assert_array_equal(indices_to_spins(4, 3), [1, 1, -1])
    config = Statevector.from_label("001")
    assert np.argmax(config.probabilities()) == 1
    spins = indices_to_spins(np.arange(8), 3)
    np.testing.assert_array_equal(spins_to_indices(spins), np.arange(8))
    assert bitstring_to_index("001", 3) == 1
    assert index_to_bitstring(1, 3) == "001"
    assert bitstring_energy(asymmetric, "001") == pytest.approx(1.4)
    assert bitstring_energy(asymmetric, "001") != bitstring_energy(asymmetric, "100")
    with pytest.raises(ValueError):
        bitstring_to_index("0 01", 3)

    measured = QuantumCircuit(3)
    measured.x(0)
    measured.measure_all()
    result = StatevectorSampler(seed=3).run([measured], shots=4).result()
    assert result[0].data.meas.get_counts() == {"001": 4}


def test_encoding_largest_supported_index():
    index = 2**63 - 1
    spins = indices_to_spins(index, np.int64(63))
    assert int(spins_to_indices(spins)) == index
    assert index_to_bitstring(index, 63) == "1" * 63
    with pytest.raises(ValueError):
        indices_to_spins(2**63, 63)


@pytest.mark.parametrize(
    "model",
    [
        chain(2),
        chain(2, "antiferromagnetic"),
        triangle(),
        square_lattice(2, "ferromagnetic"),
        square_lattice(2, "antiferromagnetic"),
        square_lattice(2, seed=0),
        IsingModel(3),
    ],
)
def test_sparse_hamiltonian_matches_all_basis_energies(model):
    operator = cost_hamiltonian(model)
    spins = indices_to_spins(np.arange(1 << model.n), model.n)
    for index, energy in enumerate(model.energies(spins)):
        basis = Statevector.from_int(index, 1 << model.n)
        assert basis.expectation_value(operator) == pytest.approx(energy, abs=1e-13)


def test_qaoa_against_independent_numpy(asymmetric):
    # Ordering in a ket label is (q2, q1, q0). These energies are evaluated
    # directly from the three terms in the field vector and the two bond terms.
    s0 = np.array([1, -1] * 4)
    s1 = np.tile([1, 1, -1, -1], 2)
    s2 = np.repeat([1, -1], 4)
    diagonal = -0.7 * s0 * s1 + 1.3 * s1 * s2 - 0.2 * s0 + 0.1 * s1 - 0.9 * s2
    operator = cost_hamiltonian(asymmetric)
    for index, energy in enumerate(diagonal):
        label = format(index, "03b")
        basis = Statevector.from_label(label)
        assert basis.expectation_value(operator) == pytest.approx(energy, abs=1e-13)

    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    identity = np.eye(2)
    mixer = (
        np.kron(x, np.kron(identity, identity))
        + np.kron(identity, np.kron(x, identity))
        + np.kron(identity, np.kron(identity, x))
    )
    mixer_eigenvalues, mixer_basis = np.linalg.eigh(mixer)
    angles = (0.39, -0.21, -0.45, 0.17)
    expected = np.ones(8, dtype=complex) / np.sqrt(8)
    for gamma, beta in zip(angles[::2], angles[1::2], strict=True):
        expected *= np.exp(-1j * gamma * diagonal)
        expected = mixer_basis @ (
            np.exp(-1j * beta * mixer_eigenvalues) * (mixer_basis.T @ expected)
        )

    simulator = IdealSimulator(QAOACircuit(asymmetric, 2))
    state = simulator.statevector(angles)
    np.testing.assert_allclose(state.data, expected, rtol=0, atol=1e-13)
    assert np.linalg.norm(state.data) == pytest.approx(1.0, abs=1e-13)
    expected_energy = np.abs(expected) ** 2 @ diagonal
    assert simulator.expectation(angles) == pytest.approx(expected_energy, abs=1e-13)
    assert state.expectation_value(operator) == pytest.approx(expected_energy, abs=1e-13)


def test_two_spin_analytic_expectation_and_zero_layer():
    model = chain(2)
    p1 = IdealSimulator(QAOACircuit(model, 1))
    p2 = IdealSimulator(QAOACircuit(model, 2))
    gamma, beta = 0.31, -0.23
    energy = math.sin(2 * gamma) * math.sin(4 * beta)
    assert p1.expectation([gamma, beta]) == pytest.approx(energy)
    assert p1.statevector([gamma, beta]).equiv(p2.statevector([gamma, beta, 0, 0]))
    with pytest.raises(ValueError):
        p2.probabilities([gamma, beta])


@pytest.mark.parametrize("seed", [0, 1, 4])
def test_analytic_angles_match_the_depth_one_square_energy(seed):
    model = square_lattice(3, seed=seed)
    simulator = IdealSimulator(QAOACircuit(model, 1))
    gamma, beta = analytical_depth_one_angles(model)
    assert gamma == pytest.approx(0.32517734)
    assert beta == pytest.approx(-math.pi / 8)
    assert simulator.expectation((gamma, beta)) == pytest.approx(-4.8389915689)


@pytest.mark.parametrize(
    ("model", "message"),
    [
        (triangle(), "triangle-free"),
        (IsingModel(2, ((0, 1, 1),), (1, 0)), "zero local fields"),
        (IsingModel(3, ((0, 1, 1), (1, 2, 2))), "equal-magnitude bonds"),
    ],
)
def test_analytic_angles_reject_models_outside_the_formula(model, message):
    with pytest.raises(ValueError, match=message):
        analytical_depth_one_angles(model)


@pytest.mark.parametrize(
    "model",
    [
        triangle(),
        chain(2),
        square_lattice(2, "antiferromagnetic"),
        IsingModel(3, fields=(0.4, 0.3, 0.0)),
    ],
)
def test_uniform_depth_zero_baseline(model):
    simulator = IdealSimulator(QAOACircuit(model, 0))
    probabilities = simulator.probabilities([])
    np.testing.assert_allclose(probabilities, np.full(1 << model.n, 2.0 ** (-model.n)))
    assert simulator.expectation([]) == pytest.approx(0, abs=1e-14)


def test_two_spin_optimal_angles_sample_both_aligned_configurations():
    simulator = IdealSimulator(QAOACircuit(chain(2), 1))
    probabilities = simulator.probabilities([math.pi / 4, -math.pi / 8])
    np.testing.assert_allclose(probabilities, [0.5, 0, 0, 0.5], atol=1e-14)
    assert simulator.expectation([math.pi / 4, -math.pi / 8]) == pytest.approx(-1)


def test_constant_cost_with_inactive_angles():
    ansatz = QAOACircuit(IsingModel(2), 2)
    simulator = IdealSimulator(ansatz)
    assert ansatz.n_parameters == 4
    assert simulator.expectation([0.5, 0.2, -0.6, -0.1]) == 0


def test_ideal_samples_are_seeded_and_sample_minimum_is_separate():
    model = chain(2)
    probabilities = [0.25] * 4
    counts = sample_counts(probabilities, 2, 32, seed=25)
    assert sum(counts.values()) == 32
    assert counts == sample_counts(probabilities, 2, 32, seed=25)
    metrics = measured_energies(model, counts)
    assert metrics["best_sampled_energy"] == -1
    assert sum(level["count"] for level in metrics["energy_distribution"]) == 32

    only_observed = measured_energies(model, {"01": 10, "00": 0})
    assert only_observed == {
        "best_sampled_energy": 1,
        "best_sampled_bitstring": "01",
        "best_sampled_bitstrings": ["01"],
        "mean_sampled_energy": 1,
        "unique_configurations": 1,
        "bitstring_energies": {"01": 1},
        "energy_distribution": [{"energy": 1, "count": 10}],
    }
    assert measured_energies(model, {})["best_sampled_energy"] is None
    with pytest.raises(ValueError):
        measured_energies(model, {"01": -1})
