"""Sparse Ising cost Hamiltonians, depth-one angles and explicit QAOA layers."""

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial
from numpy.typing import ArrayLike
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp

from .ising import IsingModel


def cost_hamiltonian(model: IsingModel) -> SparsePauliOp:
    """Build H_C using local qubit indices instead of reversed full Pauli strings."""
    terms = [("ZZ", [i, j], -coupling) for i, j, coupling in model.edges]
    terms.extend(("Z", [i], -h) for i, h in enumerate(model.fields) if h)
    return SparsePauliOp.from_sparse_list(terms, num_qubits=model.n)


def analytical_depth_one_angles(model: IsingModel) -> tuple[float, float]:
    """Minimise the ideal single-layer average energy for a supported Ising graph.

    With no fields, no triangles and equal bond magnitude J, the single-layer
    formula reduces to sin(4 beta) sin(2 J gamma) P(cos(2 J gamma)), where
    P(t) = sum_i d_i t**(d_i - 1) / 2 over vertices with degree d_i > 0.
    See Ozaeta et al., Eq. (15), https://arxiv.org/abs/2012.03421.
    """
    if not model.zero_field:
        raise ValueError("analytic initialisation requires zero local fields")
    if not model.edges:
        return 0.0, 0.0

    magnitude = abs(model.edges[0][2])
    neighbours: list[set[int]] = [set() for _ in range(model.n)]
    for i, j, coupling in model.edges:
        if abs(coupling) != magnitude:
            raise ValueError("analytic initialisation requires equal-magnitude bonds")
        neighbours[i].add(j)
        neighbours[j].add(i)
    if any(neighbours[i] & neighbours[j] for i, j, _ in model.edges):
        raise ValueError("analytic initialisation requires a triangle-free interaction graph")

    degrees = np.bincount([len(adjacent) for adjacent in neighbours])
    polynomial = Polynomial(degrees[1:] * np.arange(1, len(degrees)) / 2)
    # Non-negative coefficients let us maximise sqrt(1 - t**2) P(t) on [0, 1].
    stationary = Polynomial([1, 0, -1]) * polynomial.deriv() - Polynomial([0, 1]) * polynomial
    candidates = [
        0.0,
        1.0,
        *(
            float(root.real)
            for root in stationary.roots()
            if abs(root.imag) < 1e-10 and 0 < root.real < 1
        ),
    ]
    t = max(candidates, key=lambda x: math.sqrt(1 - x * x) * polynomial(x))
    return math.acos(t) / (2 * magnitude), -math.pi / 8


@dataclass(frozen=True, slots=True)
class QAOACircuit:
    """Reusable circuit with parameter order (γ₁, β₁, γ₂, β₂, …)."""

    model: IsingModel
    depth: int
    _template: QuantumCircuit = field(init=False, repr=False, compare=False)
    _angles: ParameterVector = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.depth, int) or isinstance(self.depth, bool) or self.depth < 0:
            raise ValueError("QAOA depth must be a non-negative integer")
        angles = ParameterVector("θ", self.n_parameters)
        circuit = QuantumCircuit(self.model.n)
        circuit.h(range(self.model.n))
        for gamma, beta in zip(angles[::2], angles[1::2], strict=True):
            for i, j, coupling in self.model.edges:
                circuit.rzz(-2 * coupling * gamma, i, j)
            for i, h in enumerate(self.model.fields):
                if h:
                    circuit.rz(-2 * h * gamma, i)
            circuit.rx(2 * beta, range(self.model.n))
        object.__setattr__(self, "_template", circuit)
        object.__setattr__(self, "_angles", angles)

    @property
    def n_parameters(self) -> int:
        """Number of variational coordinates, including inactive zero-cost angles."""
        return 2 * self.depth

    @property
    def circuit(self) -> QuantumCircuit:
        """A copy of the parameterized circuit for drawing or inspection."""
        return self._template.copy()

    def bind(self, parameters: ArrayLike) -> QuantumCircuit:
        """Bind in documented layer order, even if the Hamiltonian is zero."""
        values = np.asarray(parameters, dtype=np.float64)
        if values.shape != (self.n_parameters,) or not np.all(np.isfinite(values)):
            raise ValueError(f"expected {self.n_parameters} finite real parameters")
        bindings = dict(zip(self._angles, values, strict=True))
        active = {parameter: bindings[parameter] for parameter in self._template.parameters}
        return self._template.assign_parameters(active)


def export_diagram(circuit: QuantumCircuit, path: Path) -> None:
    """Write a text, PDF, or PNG circuit diagram to a new file."""
    extension = path.suffix.lower()
    if extension == ".txt":
        with path.open("x", encoding="utf-8") as stream:
            stream.write(str(circuit.draw(output="text", fold=-1)) + "\n")
        return
    if extension not in {".pdf", ".png"}:
        raise ValueError("circuit diagrams require a .txt, .pdf or .png extension")

    from .plotting import save_figure

    save_figure(circuit.draw(output="mpl", fold=-1), path)
