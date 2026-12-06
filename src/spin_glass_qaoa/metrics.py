"""Evaluate and summarise the energies of measured configurations."""

from collections import Counter
from collections.abc import Mapping
from math import fsum

from .ising import IsingModel, bitstring_to_index, indices_to_spins


def bitstring_energy(model: IsingModel, bitstring: str) -> float:
    """Return the energy of one measured single-register bitstring."""
    return model.energy(indices_to_spins(bitstring_to_index(bitstring, model.n), model.n))


def measured_energies(model: IsingModel, counts: Mapping[str, int]) -> dict:
    """Group observed results by energy and identify the best measured bitstring."""
    energies: Counter[float] = Counter()
    bitstring_energies = {}
    best = None
    for bitstring, count in counts.items():
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError("shot counts must be non-negative integers")
        if count:
            energy = bitstring_energy(model, bitstring)
            bitstring_energies[bitstring] = energy
            energies[energy] += count
            candidate = (energy, bitstring)
            if best is None or candidate < best:
                best = candidate

    shots = sum(energies.values())
    return {
        "best_sampled_energy": best[0] if best is not None else None,
        "best_sampled_bitstring": best[1] if best is not None else None,
        "best_sampled_bitstrings": sorted(
            bitstring
            for bitstring, energy in bitstring_energies.items()
            if best is not None and energy == best[0]
        ),
        "mean_sampled_energy": fsum(energy * count for energy, count in energies.items()) / shots
        if shots
        else None,
        "unique_configurations": len(bitstring_energies),
        "bitstring_energies": bitstring_energies,
        "energy_distribution": [
            {"energy": energy, "count": count} for energy, count in sorted(energies.items())
        ],
    }
