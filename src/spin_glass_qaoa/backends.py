"""CPU statevector simulation and optional draws from ideal probabilities."""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray
from qiskit.quantum_info import SparsePauliOp, Statevector

from .ising import index_to_bitstring
from .qaoa import QAOACircuit, cost_hamiltonian

MAX_SIMULATION_SPINS = 20


def checked_probabilities(probabilities: ArrayLike, size: int) -> NDArray[np.float64]:
    """Validate a basis distribution and normalise away floating-point drift."""
    values = np.asarray(probabilities, dtype=np.float64)
    if values.shape != (size,) or not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("expected one finite non-negative probability per basis index")
    total = values.sum()
    if not np.isclose(total, 1.0, rtol=0, atol=1e-10):
        raise ValueError("probabilities must sum to one")
    return values / total


@dataclass(frozen=True, slots=True)
class IdealSimulator:
    """Reuse a parameterised circuit and its sparse Ising observable."""

    ansatz: QAOACircuit
    hamiltonian: SparsePauliOp = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.ansatz.model.n > MAX_SIMULATION_SPINS:
            raise ValueError(f"CPU simulation supports at most {MAX_SIMULATION_SPINS} spins")
        object.__setattr__(self, "hamiltonian", cost_hamiltonian(self.ansatz.model))

    def statevector(self, parameters: ArrayLike) -> Statevector:
        """Simulate the bound closed-system circuit from the all-zero basis state."""
        return Statevector.from_instruction(self.ansatz.bind(parameters))

    def probabilities(self, parameters: ArrayLike) -> NDArray[np.float64]:
        """Return exact probabilities in basis-index order."""
        return self.statevector(parameters).probabilities()

    def expectation(self, parameters: ArrayLike) -> float:
        """Evaluate ⟨ψ|H|ψ⟩ from the simulated state."""
        return float(self.statevector(parameters).expectation_value(self.hamiltonian).real)


def sample_counts(probabilities: ArrayLike, n: int, shots: int, *, seed: int) -> dict[str, int]:
    """Draw independent samples and format keys like single-register Qiskit counts."""
    if not isinstance(shots, int) or isinstance(shots, bool) or shots < 1:
        raise ValueError("shots must be a positive integer")
    if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= MAX_SIMULATION_SPINS:
        raise ValueError(f"sampling requires 1 to {MAX_SIMULATION_SPINS} spins")
    weights = checked_probabilities(probabilities, 1 << n)
    counts = np.random.default_rng(seed).multinomial(shots, weights)
    return {index_to_bitstring(i, n): int(counts[i]) for i in np.flatnonzero(counts)}
