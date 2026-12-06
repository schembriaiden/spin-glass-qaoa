"""Generate Ising instances with reproducible couplings."""

from collections.abc import Iterable
from itertools import combinations
from typing import Literal

import numpy as np

from .ising import IsingModel

type Couplings = Literal["ferromagnetic", "antiferromagnetic", "random"]


def _positive_size(value: int) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
        raise ValueError("geometry dimensions must be positive integers")
    return int(value)


def sherrington_kirkpatrick(n: int, *, seed: int) -> IsingModel:
    """Draw independent Gaussian bonds with variance 1/N for all pairs."""
    n = _positive_size(n)
    if n < 2:
        raise ValueError("the SK model requires at least two spins")
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool) or seed < 0:
        raise ValueError("instance seed must be a non-negative integer")
    pairs = combinations(range(n), 2)
    weights = np.random.default_rng(seed).normal(0, 1 / np.sqrt(n), n * (n - 1) // 2)
    edges = tuple((i, j, float(weight)) for (i, j), weight in zip(pairs, weights, strict=True))
    return IsingModel(n, edges, geometry="sherrington-kirkpatrick", seed=seed)


def _rectangular_bonds(rows: int, columns: int) -> Iterable[tuple[int, int]]:
    for row in range(rows):
        for column in range(columns):
            i = row * columns + column
            if column + 1 < columns:
                yield i, i + 1
            if row + 1 < rows:
                yield i, i + columns


def _with_couplings(
    n: int,
    pairs: Iterable[tuple[int, int]],
    couplings: Couplings,
    q: float,
    seed: int | None,
    *,
    geometry: str,
    shape: tuple[int, int] | None = None,
) -> IsingModel:
    if not 0 <= q <= 1:
        raise ValueError("q must be between 0 and 1")
    pairs = tuple(pairs)
    if couplings == "random":
        if seed is None:
            raise ValueError("random couplings require an explicit seed")
        weights = np.where(np.random.default_rng(seed).random(len(pairs)) < q, -1, 1)
    elif couplings in ("ferromagnetic", "antiferromagnetic"):
        weight = 1 if couplings == "ferromagnetic" else -1
        weights = (weight,) * len(pairs)
    else:
        raise ValueError(f"unknown coupling distribution {couplings!r}")
    edges = tuple((i, j, float(w)) for (i, j), w in zip(pairs, weights, strict=True))
    return IsingModel(n, edges, geometry=geometry, shape=shape, seed=seed)


def chain(
    n: int, couplings: Couplings = "ferromagnetic", *, q: float = 0.5, seed: int | None = None
) -> IsingModel:
    """Generate a zero-field open chain."""
    n = _positive_size(n)
    return _with_couplings(
        n, ((i, i + 1) for i in range(n - 1)), couplings, q, seed, geometry="chain"
    )


def triangle(
    couplings: Couplings = "antiferromagnetic", *, q: float = 0.5, seed: int | None = None
) -> IsingModel:
    """Generate a zero-field three-spin cycle."""
    return _with_couplings(3, ((0, 1), (1, 2), (0, 2)), couplings, q, seed, geometry="triangle")


def rectangular_lattice(
    rows: int,
    columns: int,
    couplings: Couplings = "random",
    *,
    q: float = 0.5,
    seed: int | None = None,
) -> IsingModel:
    """Generate a zero-field open lattice with unit-magnitude nearest-neighbour bonds."""
    rows, columns = _positive_size(rows), _positive_size(columns)
    return _with_couplings(
        rows * columns,
        _rectangular_bonds(rows, columns),
        couplings,
        q,
        seed,
        geometry="rectangular",
        shape=(rows, columns),
    )


def square_lattice(
    side: int, couplings: Couplings = "random", *, q: float = 0.5, seed: int | None = None
) -> IsingModel:
    """Generate a square as a special case of the rectangular lattice."""
    return rectangular_lattice(side, side, couplings, q=q, seed=seed)
