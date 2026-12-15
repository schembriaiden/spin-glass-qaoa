"""Post-process the archived 12-spin study without running the optimiser."""

import argparse
import csv
import gzip
import json
from itertools import groupby
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from .ising import IsingModel, index_to_bitstring, indices_to_spins

ATOL = 1e-10
COLOURS = {"COBYLA": "#0072B2", "Nelder-Mead": "#D55E00", "Powell": "#009E73"}


def normalised_residual(energy: float, minimum: float, maximum: float) -> float:
    """Map the full energy range of one Hamiltonian to [0, 1]."""
    if not np.isfinite([energy, minimum, maximum]).all() or maximum <= minimum:
        raise ValueError("normalisation requires finite energies and a nonzero spectral range")
    if not minimum - ATOL <= energy <= maximum + ATOL:
        raise ValueError("expected energy outside the spectrum")
    return float(np.clip((energy - minimum) / (maximum - minimum), 0, 1))


def ground_bitstrings(energies, n):
    indices = np.flatnonzero(energies <= energies.min() + ATOL)
    return [index_to_bitstring(i, n) for i in indices]


def state_metrics(levels, masses):
    """The archive combines probabilities of bitstrings with equal energy."""
    if (
        np.any(masses < 0)
        or not np.isclose(masses.sum(), 1, rtol=0, atol=ATOL)
        or not np.all(np.diff(levels) > 0)
    ):
        raise ValueError("invalid energy distribution")
    energy = float(levels @ masses)
    return {
        "expected_energy": energy,
        "normalised_residual": normalised_residual(energy, levels[0], levels[-1]),
        "ground_probability": float(masses[levels <= levels[0] + ATOL].sum()),
    }


def _key(row):
    return int(row["instance_seed"]), int(row["depth"]), row["optimiser"]


def read_study(instances, sampling):
    models = [IsingModel.from_dict(m) for m in json.loads(instances.read_text())]
    if sorted(m.seed for m in models) != list(range(20)) or any(
        m.n != 12 or not m.zero_field for m in models
    ):
        raise ValueError("expected the original 20 zero-field 12-spin instances")
    references = json.loads((sampling / "empirical_references.json").read_text())
    spins = indices_to_spins(np.arange(4096), 12)
    spectra, grounds = {}, {}
    for model in sorted(models, key=lambda m: m.seed):
        seed = model.seed
        energies = model.energies(spins)
        levels = spectra[seed] = np.unique(energies)
        bits = ground_bitstrings(energies, model.n)
        ref = references[str(seed)]["energy"]
        grounds[seed] = {
            "instance_seed": seed,
            "minimum_energy": float(levels[0]),
            "maximum_energy": float(levels[-1]),
            "degeneracy": len(bits),
            "ground_bitstrings": " ".join(bits),
            "empirical_reference": ref,
            "reference_matches": bool(abs(ref - levels[0]) <= ATOL),
        }

    with (sampling / "states.csv").open() as stream:
        archived = {_key(row): row for row in csv.DictReader(stream)}
    depths = sorted({p for _, p, _ in archived if p})
    if not depths or depths != list(range(1, depths[-1] + 1)):
        raise ValueError("expected consecutive archived depths from 1")
    expected = {(seed, p, m) for seed in grounds for p in depths for m in COLOURS}
    expected.update((seed, 0, "Uniform") for seed in grounds)
    if archived.keys() != expected:
        raise ValueError("incomplete or unexpected state archive")
    states = {}
    with gzip.open(sampling / "energy_distributions.csv.gz", "rt") as stream:
        for key, group in groupby(csv.DictReader(stream), _key):
            seed, p, method = key
            if key not in archived or key in states:
                raise ValueError(f"unexpected or repeated distribution {key}")
            levels, masses = np.array(
                [(float(r["energy"]), float(r["probability"])) for r in group]
            ).T
            if levels.shape != spectra[seed].shape or not np.allclose(
                levels, spectra[seed], atol=ATOL, rtol=0
            ):
                raise ValueError(f"spectrum mismatch for {key}")
            metrics = state_metrics(levels, masses)
            record = archived[key]
            if not np.isclose(
                metrics["expected_energy"],
                float(record["exact_expected_energy"]),
                atol=ATOL,
                rtol=0,
            ):
                raise ValueError(f"expected energy mismatch for {key}")
            if grounds[seed]["reference_matches"] and not np.isclose(
                metrics["ground_probability"],
                float(record["single_shot_hit_probability"]),
                atol=ATOL,
                rtol=0,
            ):
                raise ValueError(f"ground probability mismatch for {key}")
            states[key] = {"instance_seed": seed, "depth": p, "optimiser": method, **metrics}
    if states.keys() != expected:
        raise ValueError("missing energy distributions")
    return grounds, states


def ensemble(grounds, states):
    """Resample the same whole instances in every comparison."""
    indices = np.random.default_rng(2026).integers(len(grounds), size=(2000, len(grounds)))
    depths = sorted({p for _, p, _ in states if p})
    rows = []
    for p, method in [(0, "Uniform")] + [(p, m) for p in depths for m in COLOURS]:
        for metric in ("normalised_residual", "ground_probability"):
            values = np.array([states[seed, p, method][metric] for seed in grounds])
            lo, hi = np.percentile(values[indices].mean(axis=1), [2.5, 97.5])
            rows.append(
                {
                    "depth": p,
                    "optimiser": method,
                    "metric": metric,
                    "mean": values.mean(),
                    "ci_low": lo,
                    "ci_high": hi,
                    "minimum": values.min(),
                    "maximum": values.max(),
                }
            )
    return rows


def ensemble_plot(rows):
    depths = sorted({r["depth"] for r in rows if r["depth"]})
    fig = Figure(figsize=(10, 4.4), layout="constrained")
    left, right = fig.subplots(1, 2)
    for ax, metric in [(left, "normalised_residual"), (right, "ground_probability")]:
        data = [r for r in rows if r["metric"] == metric]
        for method, colour in COLOURS.items():
            series = [r for r in data if r["optimiser"] == method]
            ax.plot(depths, [r["mean"] for r in series], "o-", color=colour, label=method)
            ax.fill_between(
                depths,
                [r["ci_low"] for r in series],
                [r["ci_high"] for r in series],
                color=colour,
                alpha=0.15,
            )
        ax.axhline(data[0]["mean"], ls="--", color="0.35", label="Uniform")
        ax.set(xticks=list(depths), xlabel="QAOA depth $p$")
        ax.grid(axis="y", alpha=0.2)
    left.set(
        ylim=(0, 0.56), ylabel="Mean normalised residual energy", title="Energy above the minimum"
    )
    right.set(title="Probability of measuring a ground state", ylabel="Mean probability per shot")
    right.yaxis.set_major_formatter(PercentFormatter(1))
    fig.legend(
        *left.get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False
    )
    fig.suptitle("20 matched spin glasses · 95% bootstrap intervals", fontsize=11)
    return fig


def instance_plot(grounds, states):
    depths = sorted({p for _, p, _ in states if p})
    fig = Figure(figsize=(13, 12), layout="constrained")
    axes = fig.subplots(5, 4, sharex=True, sharey=True).flat
    for ax, (seed, g) in zip(axes, grounds.items(), strict=True):
        for method, colour in COLOURS.items():
            ys = [states[seed, p, method]["expected_energy"] for p in depths]
            ax.plot(depths, ys, "o-", color=colour, label=method, ms=4)
        ax.axhline(g["minimum_energy"], color="0.25", ls="--", label="Ground energy")
        ax.set(xticks=list(depths), title=f"Seed {seed}      $E_0$ = {g['minimum_energy']:.3f} J")
        ax.text(
            0.5,
            0.04,
            g["ground_bitstrings"],
            transform=ax.transAxes,
            ha="center",
            family="monospace",
            fontsize=9,
        )
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylim(bottom=min(g["minimum_energy"] for g in grounds.values()) - 1.4)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=4, frameon=False
    )
    fig.supxlabel(
        "QAOA depth $p$   ·   Each pair of bitstrings attains the dashed line", fontsize=11
    )
    fig.supylabel("Best expected energy / $J$")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--instances", type=Path, default=Path("results/sk-depths-1-10/instances.json")
    )
    parser.add_argument("--sampling", type=Path, default=Path("results/analysis/sampling"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    if output.exists():
        parser.error(f"choose a new output directory, {output} already exists")
    grounds, states = read_study(args.instances, args.sampling)
    summary = ensemble(grounds, states)
    output.mkdir(parents=True)
    for name, rows in [
        ("ground_states", list(grounds.values())),
        ("by_instance", list(states.values())),
        ("ensemble", summary),
    ]:
        with (output / f"{name}.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    for name, fig in [
        ("energy_and_fidelity", ensemble_plot(summary)),
        ("energy_by_instance", instance_plot(grounds, states)),
    ]:
        for ext in ("png", "pdf"):
            fig.savefig(output / f"{name}.{ext}", dpi=200)
    print(f"Checked {len(grounds)} Hamiltonians and {len(states)} distributions. Saved to {output}")


if __name__ == "__main__":
    main()
