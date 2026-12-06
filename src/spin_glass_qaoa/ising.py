"""Classical Ising energies and the correspondence between spin and basis states."""

import math
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

type Edge = tuple[int, int, float]


def checked_spins(spins: ArrayLike, n: int) -> NDArray[np.int8]:
    """Validate the final spin axis and return signed integers."""
    values = np.asarray(spins)
    if values.ndim == 0 or values.shape[-1] != n:
        raise ValueError(f"expected a final spin axis of length {n}")
    if values.dtype.kind not in "iuf" or not np.all((values == 1) | (values == -1)):
        raise ValueError("spins must be +1 or -1")
    return values.astype(np.int8, copy=False)


def _coefficient(value: Real) -> float:
    if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError("Ising coefficients must be finite real numbers")
    return float(value)


@dataclass(frozen=True, slots=True)
class IsingModel:
    """Store E(s) = -Σ J_ij s_i s_j - Σ h_i s_i with each active edge once.

    Shape describes a row-major rectangular embedding with open boundaries.
    Zero-strength bonds are absent from the interaction graph.
    """

    n: int
    edges: tuple[Edge, ...] = ()
    fields: tuple[float, ...] | None = None
    geometry: str = "custom"
    shape: tuple[int, int] | None = None
    seed: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.n, Integral) or isinstance(self.n, bool) or self.n < 1:
            raise ValueError("n must be a positive integer")
        object.__setattr__(self, "n", int(self.n))
        fields = (0.0,) * self.n if self.fields is None else tuple(map(_coefficient, self.fields))
        if len(fields) != self.n:
            raise ValueError("one field is required per spin")
        object.__setattr__(self, "fields", fields)

        bonds = {}
        for i, j, coupling in self.edges:
            if any(
                not isinstance(v, Integral) or isinstance(v, bool) or not 0 <= v < self.n
                for v in (i, j)
            ):
                raise ValueError("edge endpoints must be valid spin indices")
            if i == j:
                raise ValueError("self-interactions are unsupported")
            key = tuple(sorted((int(i), int(j))))
            if key in bonds:
                raise ValueError(f"duplicate interaction {key}")
            bonds[key] = _coefficient(coupling)
        edges = tuple((i, j, weight) for (i, j), weight in sorted(bonds.items()) if weight != 0)
        object.__setattr__(self, "edges", edges)

        if not isinstance(self.geometry, str) or not self.geometry:
            raise ValueError("geometry must be a nonempty name")
        if self.shape is not None:
            shape = tuple(self.shape)
            if (
                len(shape) != 2
                or any(not isinstance(v, Integral) or isinstance(v, bool) or v < 1 for v in shape)
                or math.prod(shape) != self.n
            ):
                raise ValueError("shape must contain two positive dimensions with product n")
            object.__setattr__(self, "shape", tuple(map(int, shape)))

        if self.seed is not None:
            if not isinstance(self.seed, Integral) or isinstance(self.seed, bool) or self.seed < 0:
                raise ValueError("seed must be a non-negative integer")
            object.__setattr__(self, "seed", int(self.seed))

    @property
    def n_interactions(self) -> int:
        """Number of active bonds."""
        return len(self.edges)

    @property
    def zero_field(self) -> bool:
        """Whether global spin reversal preserves the Hamiltonian."""
        return not any(self.fields)

    def energies(self, spins: ArrayLike) -> NDArray[np.float64]:
        """Evaluate one energy per index of the leading batch dimensions."""
        values = checked_spins(spins, self.n)
        energies = np.zeros(values.shape[:-1], dtype=np.float64)
        for i, j, coupling in self.edges:
            energies -= coupling * (values[..., i] * values[..., j])
        for i, field in enumerate(self.fields):
            if field:
                energies -= field * values[..., i]
        return energies

    def energy(self, spins: ArrayLike) -> float:
        """Evaluate the energy of a single configuration."""
        if np.ndim(spins) != 1:
            raise ValueError("energy expects a single spin configuration")
        return float(self.energies(spins))

    def to_dict(self) -> dict:
        """Return a JSON-compatible record of the full instance."""
        return {
            "n": self.n,
            "edges": [list(edge) for edge in self.edges],
            "fields": list(self.fields),
            "geometry": self.geometry,
            "shape": None if self.shape is None else list(self.shape),
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, record: dict) -> Self:
        """Load and validate a serialized instance."""
        return cls(**record)


def _checked_n(n: int) -> int:
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or not 1 <= n <= 63:
        raise ValueError("basis encoding requires 1 to 63 spins")
    return int(n)


def indices_to_spins(indices: ArrayLike, n: int) -> NDArray[np.int8]:
    """Read bits from the least significant upwards, mapping 0 to +1 and 1 to -1."""
    n = _checked_n(n)
    positions = np.arange(n, dtype=np.uint64)
    values = np.asarray(indices)
    if values.dtype.kind not in "iu" or np.any(values < 0):
        raise ValueError("basis indices must be integers in [0, 2**n)")
    unsigned = values.astype(np.uint64, copy=False)
    if np.any(unsigned >= np.uint64(1 << n)):
        raise ValueError("basis indices must be integers in [0, 2**n)")
    bits = (unsigned[..., None] >> positions) & 1
    return 1 - 2 * bits.astype(np.int8)


def spins_to_indices(spins: ArrayLike) -> NDArray[np.uint64]:
    """Encode one or more spin vectors as integer basis indices."""
    values = np.asarray(spins)
    if values.ndim == 0:
        raise ValueError("expected a spin vector or batch of spin vectors")
    n = _checked_n(values.shape[-1])
    positions = np.arange(n, dtype=np.uint64)
    bits = (checked_spins(values, n) == -1).astype(np.uint64)
    return np.sum(bits << positions, axis=-1, dtype=np.uint64)


def bitstring_to_index(bitstring: str, n: int) -> int:
    """Decode a single Qiskit register where the rightmost bit is qubit 0."""
    n = _checked_n(n)
    if len(bitstring) != n or set(bitstring) - {"0", "1"}:
        raise ValueError(f"expected a single-register bitstring of length {n}")
    return int(bitstring, 2)


def index_to_bitstring(index: int, n: int) -> str:
    """Format a basis index in Qiskit's single-register measurement convention."""
    n = _checked_n(n)
    if (
        not isinstance(index, (int, np.integer))
        or isinstance(index, bool)
        or not 0 <= int(index) < 1 << n
    ):
        raise ValueError("basis index must be an integer in [0, 2**n)")
    return format(index, f"0{n}b")
