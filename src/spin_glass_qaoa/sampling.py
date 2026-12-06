"""Finite-shot trials from an already optimised ideal state."""

from collections.abc import Iterator

import numpy as np
from numpy.typing import NDArray

from .backends import checked_probabilities
from .ising import index_to_bitstring

FloatArray = NDArray[np.float64]


def sample_trials(
    probabilities: FloatArray,
    energies: FloatArray,
    *,
    spins: int,
    shot_counts: list[int],
    repetitions: int,
    seed_parts: list[int],
    energy_threshold: float,
) -> Iterator[tuple[dict, list[int], list[int]]]:
    """Draw independent trials, returning statistics and sparse basis-index counts."""
    weights = checked_probabilities(probabilities, len(energies))
    cumulative = weights.cumsum()
    cumulative[-1] = 1.0
    exact = float(weights @ energies)
    exact_variance = float(weights @ (energies - exact) ** 2)
    for shots in sorted(shot_counts):
        for trial in range(1, repetitions + 1):
            seed = int(
                np.random.SeedSequence([*seed_parts, shots, trial]).generate_state(
                    1, dtype=np.uint64
                )[0]
            )
            draws = np.searchsorted(
                cumulative, np.random.default_rng(seed).random(shots), side="right"
            )
            indices, counts = np.unique(draws, return_counts=True)
            observed = energies[indices]
            minimum = float(observed.min())
            average = float(counts @ observed / shots)
            sem = (
                float(np.sqrt(counts @ (observed - average) ** 2 / (shots * (shots - 1))))
                if shots > 1
                else None
            )
            yield (
                {
                    "shots": shots,
                    "trial": trial,
                    "sampling_seed": seed,
                    "best_sampled_energy": minimum,
                    "best_bitstrings": [
                        index_to_bitstring(i, spins) for i in indices[observed == minimum]
                    ],
                    "mean_sampled_energy": average,
                    "exact_expected_energy": exact,
                    "sampled_mean_error": average - exact,
                    "sampled_mean_se": sem,
                    "predicted_mean_se": float(np.sqrt(exact_variance / shots)),
                    "unique_configurations": len(indices),
                    "low_energy_fraction": float(
                        counts[observed <= energy_threshold].sum() / shots
                    ),
                },
                indices.tolist(),
                counts.tolist(),
            )
