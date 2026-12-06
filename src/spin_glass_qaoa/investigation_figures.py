"""Generate the eight dissertation figures from matched experimental results."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, NullFormatter, PercentFormatter

from .ising import index_to_bitstring
from .optimizers import METHODS
from .plotting import PLOTTED_BITSTRINGS, result_distribution_figure, save_figure

COLOURS = {"cobyla": "#0072B2", "nelder-mead": "#D55E00", "powell": "#009E73"}


def _line(ax, x, rows, method, *, band=True, marker=None):
    ax.plot(
        x,
        [row["mean"] for row in rows],
        label=METHODS[method],
        color=COLOURS[method],
        marker=marker,
    )
    if band:
        low = np.asarray([row["ci_low"] for row in rows], dtype=float)
        high = np.asarray([row["ci_high"] for row in rows], dtype=float)
        ax.fill_between(x, low, high, color=COLOURS[method], alpha=0.16)


def _depth_plot(summary, depths, methods, *, include_uniform=True):
    figure = Figure(figsize=(6.3, 4), layout="constrained")
    ax = figure.subplots()
    for method in methods:
        rows = [
            r
            for r in summary
            if r["metric"] == "best_expected_energy" and r["optimiser"] == METHODS[method]
        ]
        _line(ax, depths, rows, method, marker="o")
    ticks = depths
    if include_uniform and max(depths) > 3:
        ax.scatter(0, 0, color="0.25", marker="D", label="Uniform reference")
        ticks = [0, *depths]
    ax.set(xlabel="QAOA depth $p$", ylabel="Mean best expected energy / $J$", xticks=ticks)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.22)
    return figure


def _panels(depths, *, width=4):
    columns = min(len(depths), 3)
    rows = (len(depths) + columns - 1) // columns
    figure = Figure(figsize=(width * columns, 3.4 * rows), layout="constrained")
    axes = figure.subplots(rows, columns, squeeze=False).ravel()
    for ax in axes[len(depths) :]:
        ax.set_visible(False)
    return figure, axes[: len(depths)]


def _convergence_plot(data, depths, methods):
    figure, axes = _panels(depths)
    for ax, depth in zip(axes, depths, strict=True):
        for method in methods:
            rows = [r for r in data if r["depth"] == depth and r["optimiser"] == METHODS[method]]
            _line(ax, [r["evaluation_budget"] for r in rows], rows, method)
        ax.set(
            title=f"Depth {depth}",
            xlabel="Evaluation budget per start",
            ylabel="Mean running best energy / $J$",
        )
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", alpha=0.22)
    axes[0].legend(frameon=False)
    return figure


def _per_instance_plot(cases, depths, methods):
    figure, axes = _panels(depths)
    for ax, depth in zip(axes, depths, strict=True):
        for i, method in enumerate(methods, 1):
            values = [
                r["best_expected_energy"]
                for (_, p, m), r in cases.items()
                if (p, m) == (depth, method)
            ]
            box = ax.boxplot(
                values,
                positions=[i],
                widths=0.52,
                showfliers=False,
                patch_artist=True,
                manage_ticks=False,
            )
            box["boxes"][0].set(facecolor=COLOURS[method], alpha=0.22)
            jitter = np.linspace(-0.15, 0.15, len(values)) if len(values) > 1 else [0]
            ax.scatter(i + np.asarray(jitter), values, color=COLOURS[method], alpha=0.65, s=12)
        ax.set(
            title=f"Depth {depth}",
            ylabel="Best expected energy per instance / $J$",
            xticks=range(1, len(methods) + 1),
            xticklabels=[METHODS[m] for m in methods],
        )
        ax.grid(axis="y", alpha=0.22)
    return figure


def _initialisation_plot(cases, optim, starts, depths, methods, representative):
    seed, depth, _ = representative
    figure = Figure(figsize=(9, 3.8), layout="constrained")
    left, right = figure.subplots(1, 2)
    for method in methods:
        rows = [
            r
            for r in starts
            if r["instance_seed"] == seed
            and r["depth"] == depth
            and r["optimiser"] == METHODS[method]
        ]
        left.plot(
            [r["start"] for r in rows],
            [r["best_expected_energy"] for r in rows],
            "o",
            color=COLOURS[method],
            label=METHODS[method],
        )
        stats = [
            r
            for r in optim
            if r["metric"] == "range_across_starts" and r["optimiser"] == METHODS[method]
        ]
        _line(right, depths, stats, method, marker="o")
    left.set(
        title=f"Instance seed {seed}, depth {depth}",
        xlabel="Starting angle set",
        ylabel="Best expected energy / $J$",
    )
    left.xaxis.set_major_locator(MaxNLocator(integer=True))
    right.set(
        title=f"Across {len({key[0] for key in cases})} SK instances",
        xlabel="QAOA depth $p$",
        ylabel="Mean within-instance energy range / $J$",
        xticks=depths,
    )
    left.legend(frameon=False)
    for ax in (left, right):
        ax.grid(axis="y", alpha=0.22)
    return figure


def _shot_axis(ax, shots):
    ax.set(
        xscale="log",
        xlabel="Measurement shots",
        xticks=shots,
        xticklabels=[f"{n:,}" for n in shots],
    )
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis="y", alpha=0.22)


def _sample_minimum_plot(data, depths, methods):
    figure, axes = _panels(depths)
    for ax, depth in zip(axes, depths, strict=True):
        for method in methods:
            rows = [
                r
                for r in data
                if r["depth"] == depth
                and r["optimiser"] == METHODS[method]
                and r["metric"] == "mean_of_sampled_minima"
            ]
            shots = [r["shots"] for r in rows]
            _line(ax, shots, rows, method, marker="o")
        _shot_axis(ax, shots)
        ax.set(title=f"Depth {depth}", ylabel="Mean lowest observed energy / $J$")
    axes[0].legend(frameon=False)
    return figure


def _sample_mean_plot(data, trials, methods, representative):
    seed, depth, method = representative
    rows = [
        r
        for r in trials
        if r["instance_seed"] == seed and r["depth"] == depth and r["optimiser"] == METHODS[method]
    ]
    shots = sorted({r["shots"] for r in rows})
    groups = [[r["mean_sampled_energy"] for r in rows if r["shots"] == n] for n in shots]
    figure = Figure(figsize=(9, 3.8), layout="constrained")
    left, right = figure.subplots(1, 2)
    left.errorbar(
        shots,
        [np.mean(g) for g in groups],
        yerr=[np.std(g, ddof=1) if len(g) > 1 else 0 for g in groups],
        fmt="o-",
        color=COLOURS[method],
        capsize=3,
        label="Mean ± trial SD",
    )
    left.axhline(
        rows[0]["exact_expected_energy"],
        color="#333333",
        linestyle="--",
        label="Exact statevector expectation",
    )
    left.set(
        title=f"Seed {seed}, depth {depth}, {METHODS[method]}", ylabel="Sampled mean energy / $J$"
    )
    for m in methods:
        stats = [
            r
            for r in data
            if r["depth"] == depth
            and r["optimiser"] == METHODS[m]
            and r["metric"] == "rms_sampled_mean_error"
        ]
        _line(right, shots, stats, m, marker="o")
    right.set(
        title=f"Across instances at depth {depth}", ylabel="Mean RMS error of sampled mean / $J$"
    )
    for ax in (left, right):
        _shot_axis(ax, shots)
        ax.legend(frameon=False, fontsize=8)
    return figure


def _bitstring_plot(example):
    record, circuit, probabilities, _ = example
    order = np.argsort(-probabilities, kind="stable")[:PLOTTED_BITSTRINGS]
    order = order[probabilities[order] > 0]
    return result_distribution_figure(
        circuit.model,
        [index_to_bitstring(i, circuit.model.n) for i in order],
        probabilities[order].tolist(),
        source=f"Ideal statevector · Seed {circuit.model.seed} · p={circuit.depth} · {record['optimiser']}",
    )


def _energy_distribution_plot(example):
    record, circuit, probabilities, energies = example
    figure = Figure(figsize=(6.4, 4), layout="constrained")
    ax = figure.subplots()
    bins = np.histogram_bin_edges(energies, bins=32)
    reference, _ = np.histogram(energies, bins=bins)
    final, _ = np.histogram(energies, bins=bins, weights=probabilities)
    ax.stairs(
        reference / len(energies),
        bins,
        color="#666666",
        linestyle="--",
        label="Initial uniform superposition",
    )
    ax.stairs(final, bins, color="#0072B2", fill=True, alpha=0.35, label="Optimised statevector")
    ax.set(
        title=f"Seed {circuit.model.seed}, depth {circuit.depth}, {record['optimiser']}",
        xlabel="Ising energy / $J$",
        ylabel="Probability per energy bin",
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.22)
    return figure


def save_investigation_figures(
    output: Path,
    cases,
    optim,
    convergence,
    sampling,
    starts,
    trials,
    example,
    *,
    depths,
    methods,
    representative,
) -> None:
    factories = {
        "01_energy_vs_depth": lambda: _depth_plot(optim, depths, methods),
        "02_optimisation_convergence": lambda: _convergence_plot(convergence, depths, methods),
        "03_per_instance_energies": lambda: _per_instance_plot(cases, depths, methods),
        "04_starting_angle_sensitivity": lambda: _initialisation_plot(
            cases, optim, starts, depths, methods, representative
        ),
        "05_lowest_energy_vs_shots": lambda: _sample_minimum_plot(sampling, depths, methods),
        "06_sampled_mean_vs_shots": lambda: _sample_mean_plot(
            sampling, trials, methods, representative
        ),
        "07_bitstring_probabilities": lambda: _bitstring_plot(example),
        "08_energy_probabilities": lambda: _energy_distribution_plot(example),
    }
    for name, factory in factories.items():
        for suffix in ("pdf", "png"):
            save_figure(factory(), output / f"{name}.{suffix}")
