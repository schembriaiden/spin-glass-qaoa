"""Consolidate the fixed-budget results and measure objective cost by depth."""

from pathlib import Path
from statistics import median
from time import perf_counter

from matplotlib.figure import Figure

from .analysis import _ensemble_tables, _optimisation_tables, _write_table, summarise
from .backends import IdealSimulator
from .investigation import load_investigation, write_json
from .investigation_figures import (
    _convergence_plot,
    _depth_plot,
    _initialisation_plot,
    _per_instance_plot,
)
from .plotting import save_figure
from .qaoa import QAOACircuit


def analyse_depths(
    investigation: Path,
    output: Path,
    *,
    timing_repetitions: int,
) -> int:
    if timing_repetitions < 1:
        raise ValueError("use at least one timing repetition")
    started = perf_counter()
    manifest, seeds, depths, methods, models, records = load_investigation(investigation)
    output.mkdir(parents=True)
    cases, curves, starts = _optimisation_tables(records, manifest["optimiser_settings"], output)
    optim, convergence = _ensemble_tables(cases, curves, seeds, depths, methods, output)

    # Measure depths in both orders across instances, with a warm-up for each circuit.
    timings, timing_by_case = [], {}
    for i, seed in enumerate(seeds):
        for depth in depths if i % 2 == 0 else reversed(depths):
            simulator = IdealSimulator(QAOACircuit(models[seed], depth))
            angles = records[seed, depth, methods[0]]["starts"][0]["initial_parameters"]
            simulator.expectation(angles)
            seconds = []
            for repetition in range(1, timing_repetitions + 1):
                begin = perf_counter()
                simulator.expectation(angles)
                duration = perf_counter() - begin
                seconds.append(duration)
                timings.append(
                    {
                        "instance_seed": seed,
                        "depth": depth,
                        "repetition": repetition,
                        "objective_seconds": duration,
                    }
                )
            timing_by_case[seed, depth] = median(seconds)
    cost = []
    for depth in depths:
        settings = cases[seeds[0], depth, methods[0]]
        rows = [r for (seed, p, method), r in cases.items() if p == depth]
        cost.append(
            {
                "depth": depth,
                "parameters": settings["parameters"],
                "logical_gates": settings["logical_gates"],
                "two_qubit_gates": settings["two_qubit_gates"],
                "recorded_evaluations": sum(r["evaluations"] for r in rows),
                "recorded_optimisation_seconds": sum(r["seconds"] for r in rows),
                "starts_at_budget": sum(r["budget_hits"] for r in rows),
                "total_starts": len(rows) * manifest["optimiser_settings"]["starts"],
            }
            | summarise([1000 * timing_by_case[seed, depth] for seed in seeds])
        )
    _write_table(output, "objective_timings.csv", timings)
    _write_table(output, "cost_by_depth.csv", cost)

    representative = (seeds[0], max(depths), methods[0])
    factories = {
        "01_energy_vs_depth": lambda: _depth_plot(optim, depths, methods, include_uniform=False),
        "02_optimisation_convergence": lambda: _convergence_plot(convergence, depths, methods),
        "03_per_instance_energies": lambda: _per_instance_plot(cases, depths, methods),
        "04_starting_angle_sensitivity": lambda: _initialisation_plot(
            cases, optim, starts, depths, methods, representative
        ),
        "09_computational_cost_vs_depth": lambda: _cost_plot(cost),
    }
    captions = {
        "01_energy_vs_depth": "Bands show 95% instance-bootstrap intervals for the mean best-of-four energy",
        "02_optimisation_convergence": "Bands show 95% instance-bootstrap intervals after averaging starts",
        "04_starting_angle_sensitivity": "Bands show 95% instance-bootstrap intervals for the mean range",
    }
    for name, factory in factories.items():
        figure = factory()
        if name in captions:
            figure.suptitle(captions[name], fontsize=10)
        for extension in ("pdf", "png"):
            save_figure(figure, output / f"{name}.{extension}")
    write_json(
        output / "settings.json",
        {
            "investigation": str(investigation.resolve()),
            "timing_repetitions": timing_repetitions,
            "timing_protocol": "warm evaluation, then sequential timing at the shared first start",
            "cost_interval": "bootstrap of mean per-instance median times in milliseconds",
            "representative": representative,
            "analysis_seconds": perf_counter() - started,
        },
    )
    print(f"Saved fixed-budget optimisation tables and figures in {output}")
    return 0


def _cost_plot(cost):
    figure = Figure(figsize=(8, 3.6), layout="constrained")
    timing, gates = figure.subplots(1, 2)
    depths = [r["depth"] for r in cost]
    timing.plot(depths, [r["mean"] for r in cost], marker="o", color="#0072B2")
    if len(cost) > 0 and cost[0]["ci_low"] is not None:
        timing.fill_between(
            depths,
            [r["ci_low"] for r in cost],
            [r["ci_high"] for r in cost],
            color="#0072B2",
            alpha=0.16,
        )
    timing.set(ylabel="Mean per-instance median evaluation / ms")
    gates.plot(depths, [r["two_qubit_gates"] for r in cost], marker="o", color="#D55E00")
    gates.set(ylabel="Logical two-qubit gates")
    for ax in (timing, gates):
        ax.set(xlabel="QAOA depth $p$", xticks=depths)
        ax.grid(axis="y", alpha=0.22)
    figure.suptitle(
        "CPU statevector timing · Band shows a 95% instance-bootstrap interval", fontsize=10
    )
    return figure
