"""Plots of optimisation traces, final bitstrings and SK couplings."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from .backends import IdealSimulator
from .ising import IsingModel, index_to_bitstring
from .metrics import bitstring_energy
from .qaoa import QAOACircuit

PLOTTED_BITSTRINGS = 16


def optimisation_figure(report: dict, *, title: str) -> Figure:
    """Plot the actual expected energy at each objective evaluation."""
    figure = Figure(figsize=(7.1, 4), layout="constrained")
    axes = figure.subplots()
    for index, start in enumerate(report["starts"]):
        energies = start.get("objective_energies")
        if energies is None:
            energies = [step["energy"] for step in start["history"]]
        values = np.asarray(energies, dtype=float)
        usable = np.count_nonzero(np.isfinite(values))
        if usable:
            selected = index == report.get("best_start")
            axes.plot(
                np.arange(1, len(values) + 1),
                values,
                marker="." if usable == 1 else None,
                label=f"Start {index + 1}" + (" (selected)" if selected else ""),
                linewidth=1.6 if selected else 1,
                alpha=1 if selected else 0.48,
                zorder=3 if selected else 2,
            )
    if axes.lines:
        axes.legend(frameon=False)
    else:
        axes.text(0.5, 0.5, "No usable evaluation", ha="center", transform=axes.transAxes)
    axes.set(xlabel="Circuit evaluations per start", ylabel="Expected energy / $J$", title=title)
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes.grid(alpha=0.25)
    return figure


def result_distribution_figure(
    model: IsingModel,
    bitstrings: list[str],
    probabilities: list[float],
    *,
    source: str,
) -> Figure:
    """Label each displayed bitstring's probability bar with its Ising energy."""
    energies = [bitstring_energy(model, bitstring) for bitstring in bitstrings]
    lowest = min(energies)
    colours = ["#674096" if energy == lowest else "#657789" for energy in energies]

    figure = Figure(figsize=(max(6, 0.58 * len(bitstrings)), 4.5), layout="constrained")
    axes = figure.subplots()
    positions = np.arange(len(bitstrings))
    bars = axes.bar(positions, probabilities, color=colours)
    axes.bar_label(bars, labels=[f"{energy:.3f}" for energy in energies], padding=3, fontsize=8)
    axes.set_xticks(
        positions, bitstrings, rotation=60, ha="right", fontsize=8, fontfamily="monospace"
    )
    axes.set(
        title=f"Final bitstring distribution · {source}",
        xlabel="Qiskit bitstring (qubit 0 at right)",
        ylabel="Probability",
        ylim=(0, max(probabilities) * 1.24),
    )
    axes.text(
        0.99,
        0.97,
        f"{sum(probabilities):.1%} of total probability shown\n"
        r"Bar labels show energy in $J$ · Purple marks the lowest shown",
        ha="right",
        va="top",
        fontsize=8,
        transform=axes.transAxes,
    )
    axes.yaxis.set_major_formatter(PercentFormatter(1))
    axes.set_axisbelow(True)
    axes.grid(axis="y", alpha=0.25)
    return figure


def save_run_figures(report: dict, ansatz: QAOACircuit, output_dir: Path) -> None:
    """Save both figures from a run report and its original circuit."""
    model = ansatz.model
    title = f"{model.n}-spin SK · Seed {model.seed} · p={ansatz.depth} · {report['optimiser']}"
    for suffix in ("png", "pdf"):
        save_figure(optimisation_figure(report, title=title), output_dir / f"energy_trace.{suffix}")
    if "best_start" not in report:
        return

    if sampling := report.get("sampling"):
        counts = sampling["counts"]
        bitstrings = sorted(counts, key=lambda bitstring: (-counts[bitstring], bitstring))
        bitstrings = bitstrings[:PLOTTED_BITSTRINGS]
        probabilities = [counts[bitstring] / sampling["shots"] for bitstring in bitstrings]
        source = f"{sampling['shots']:,} ideal shots"
    else:
        parameters = report["starts"][report["best_start"]]["parameters"]
        weights = IdealSimulator(ansatz).probabilities(parameters)
        indices = np.argsort(-weights, kind="stable")[:PLOTTED_BITSTRINGS]
        indices = indices[weights[indices] > 0]
        bitstrings = [index_to_bitstring(i, model.n) for i in indices]
        probabilities = [float(probability) for probability in weights[indices]]
        source = "Ideal statevector"

    for suffix in ("png", "pdf"):
        figure = result_distribution_figure(model, bitstrings, probabilities, source=source)
        save_figure(figure, output_dir / f"result_distribution.{suffix}")


def study_figure(methods: list[str], by_seed: list[list[float | None]], *, title: str) -> Figure:
    """Connect the QAOA energies by instance to show paired differences."""
    figure = Figure(figsize=(6.4, 4.2), layout="constrained")
    axes = figure.subplots()
    for energies in by_seed:
        axes.plot(
            methods,
            [np.nan if energy is None else energy for energy in energies],
            "o-",
            color="#767676",
            alpha=0.5,
        )
    complete = [energies for energies in by_seed if None not in energies]
    if complete:
        axes.plot(methods, np.mean(complete, axis=0), "D-", color="#0072B2", label="Paired mean")
        axes.legend(frameon=False)
    axes.set(ylabel="Best expected QAOA energy / $J$", title=title)
    axes.grid(axis="y", alpha=0.25)
    return figure


def coupling_figure(model: IsingModel) -> Figure:
    """Show the sign and magnitude of each pairwise coupling."""
    matrix = np.zeros((model.n, model.n))
    for i, j, coupling in model.edges:
        matrix[i, j] = matrix[j, i] = coupling
    limit = float(np.max(np.abs(matrix))) or 1.0

    figure = Figure(figsize=(5.4, 4.7), layout="constrained")
    axes = figure.subplots()
    image = axes.imshow(matrix, cmap="RdBu", vmin=-limit, vmax=limit)
    axes.set(title=f"SK couplings · seed {model.seed}", xlabel="Spin $j$", ylabel="Spin $i$")
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes.yaxis.set_major_locator(MaxNLocator(integer=True))
    figure.colorbar(image, ax=axes, label=r"$J_{ij}/J$")
    return figure


def save_figure(figure: Figure, path: Path) -> None:
    """Write a figure to a new PNG or PDF file and close it."""
    try:
        extension = path.suffix.lower()
        if extension not in {".pdf", ".png"}:
            raise ValueError("figures require a .pdf or .png extension")
        with path.open("xb") as stream:
            figure.savefig(stream, format=extension[1:], dpi=200, bbox_inches="tight")
    finally:
        plt.close(figure)
