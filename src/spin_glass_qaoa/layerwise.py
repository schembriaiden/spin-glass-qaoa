"""Compare zero-layer warm starts with saved random starts at equal target-depth budgets."""

import math
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from .analysis import _write_table, summarise
from .backends import IdealSimulator
from .budgets import running_best_at_budgets
from .experiment import optimise_circuit, software_versions
from .investigation import case_name, load_investigation, write_json
from .investigation_figures import COLOURS
from .optimizers import METHODS, OptimiserSettings
from .plotting import save_figure
from .qaoa import QAOACircuit


def run_layerwise(
    investigation: Path,
    output: Path,
    *,
    seeds: list[int],
    depths: list[int],
    threshold_per_spin: float,
) -> int:
    manifest, available_seeds, available_depths, methods, models, records = load_investigation(
        investigation
    )
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or not set(seeds) <= set(available_seeds)
        or not depths
        or len(set(depths)) != len(depths)
        or any(depth < 2 or not {depth, depth - 1} <= set(available_depths) for depth in depths)
        or not math.isfinite(threshold_per_spin)
    ):
        raise ValueError(
            "use distinct saved seeds and depths with matching depth-minus-one records"
        )
    if manifest["software_versions"] != software_versions():
        raise ValueError("use the saved study's software versions for the layerwise comparison")

    output.mkdir(parents=True)
    (output / "runs").mkdir()
    write_json(
        output / "manifest.json",
        {
            "source": str(investigation.resolve()),
            "source_manifest": manifest,
            "instance_seeds": seeds,
            "depths": depths,
            "threshold_per_spin": threshold_per_spin,
            "strategy": "each shallower start's best angles with one appended zero-angle layer",
        },
    )
    rows, differences, curves = [], [], {}
    evaluations = np.arange(1, manifest["optimiser_settings"]["max_evaluations"] + 1)
    for seed in seeds:
        for depth in depths:
            simulator = IdealSimulator(QAOACircuit(models[seed], depth))
            parents = IdealSimulator(QAOACircuit(models[seed], depth - 1))
            for method in methods:
                key = {"instance_seed": seed, "depth": depth, "optimiser": METHODS[method]}
                shallow = records[seed, depth - 1, method]
                random = records[seed, depth, method]
                settings = OptimiserSettings(
                    **(manifest["optimiser_settings"] | {"method": method})
                )
                points = [(*start["parameters"], 0.0, 0.0) for start in shallow["starts"]]
                for parent, point in zip(shallow["starts"], points, strict=True):
                    old_state = parents.statevector(parent["parameters"])
                    new_state = simulator.statevector(point)
                    if not old_state.equiv(new_state, atol=1e-10, rtol=0):
                        raise ValueError(f"zero-angle layer changes the parent state for {key}")
                layerwise = optimise_circuit(
                    simulator, settings, initialisation="provided", initial_points=points
                )
                for parent, new in zip(shallow["starts"], layerwise["starts"], strict=True):
                    if (
                        new["energy"] is None
                        or not math.isclose(
                            new["initial_energy"], parent["energy"], abs_tol=1e-10, rel_tol=0
                        )
                        or any(step["energy"] is None for step in new["history"])
                    ):
                        raise ValueError(
                            f"failed layerwise run or inconsistent initial expectation for {key}"
                        )
                write_json(
                    output / "runs" / case_name(seed, depth, method),
                    layerwise
                    | {
                        "parents_from": str(
                            (investigation / "runs" / case_name(seed, depth - 1, method)).resolve()
                        ),
                        "parents": [
                            {field: parent[field] for field in ("energy", "evaluations", "seconds")}
                            for parent in shallow["starts"]
                        ],
                    },
                )
                threshold = models[seed].n * threshold_per_spin
                for strategy, case in (("random", random), ("layerwise", layerwise)):
                    curves[seed, depth, method, strategy] = np.mean(
                        [
                            running_best_at_budgets(
                                [e["energy"] for e in start["history"]], evaluations
                            )
                            for start in case["starts"]
                        ],
                        axis=0,
                    )
                    for number, start in enumerate(case["starts"], 1):
                        parent = shallow["starts"][number - 1] if strategy == "layerwise" else None
                        parent_evaluations = parent["evaluations"] if parent is not None else 0
                        parent_seconds = parent["seconds"] if parent is not None else 0
                        first_hit = next(
                            (
                                i
                                for i, step in enumerate(start["history"], 1)
                                if step["energy"] <= threshold
                            ),
                            None,
                        )
                        initial = start["history"][0]["energy"]
                        rows.append(
                            key
                            | {
                                "strategy": strategy,
                                "start": number,
                                "initial_energy": initial,
                                "best_energy": start["energy"],
                                "improvement": initial - start["energy"],
                                "evaluations": start["evaluations"],
                                "parent_evaluations": parent_evaluations,
                                "total_evaluations": start["evaluations"] + parent_evaluations,
                                "seconds": start["seconds"],
                                "parent_seconds": parent_seconds,
                                "total_seconds": start["seconds"] + parent_seconds,
                                "evaluations_to_threshold": first_hit,
                                "total_evaluations_to_threshold": (
                                    first_hit + parent_evaluations
                                    if first_hit is not None
                                    else None
                                ),
                                "budget_hit": start["evaluations"] == settings.max_evaluations,
                                "optimiser_success": start["success"],
                            }
                        )
                old_energies = [s["energy"] for s in random["starts"]]
                new_energies = [s["energy"] for s in layerwise["starts"]]
                differences.append(
                    key
                    | {
                        "random_best_energy": min(old_energies),
                        "layerwise_best_energy": min(new_energies),
                        "best_energy_difference": min(new_energies) - min(old_energies),
                        "random_mean_energy": float(np.mean(old_energies)),
                        "layerwise_mean_energy": float(np.mean(new_energies)),
                        "random_range": float(np.ptp(old_energies)),
                        "layerwise_range": float(np.ptp(new_energies)),
                    }
                )
                print(f"Layerwise seed {seed}, depth {depth}, {METHODS[method]}", flush=True)
    _write_table(output, "starts.csv", rows)
    _write_table(output, "paired_instances.csv", differences)
    _write_table(
        output,
        "paired_summary.csv",
        [
            {"depth": depth, "optimiser": METHODS[method]}
            | summarise(
                [
                    row["best_energy_difference"]
                    for row in differences
                    if (row["depth"], row["optimiser"]) == (depth, METHODS[method])
                ]
            )
            for depth in depths
            for method in methods
        ],
    )
    _figures(output, seeds, depths, methods, differences, curves, evaluations)
    print(f"Saved separate layerwise comparison in {output}")
    return 0


def _figures(output, seeds, depths, methods, cases, curves, evaluations):
    figure = Figure(figsize=(10.5, 3.2 * len(depths)), layout="constrained")
    axes = figure.subplots(len(depths), 3, squeeze=False)
    for (convergence, energies, ranges), depth in zip(axes, depths, strict=True):
        for i, method in enumerate(methods, 1):
            colour = COLOURS[method]
            rows = [r for r in cases if (r["depth"], r["optimiser"]) == (depth, METHODS[method])]
            for strategy, side, style, marker in (
                ("random", -1, "--", "o"),
                ("layerwise", 1, "-", "s"),
            ):
                mean = np.mean([curves[seed, depth, method, strategy] for seed in seeds], axis=0)
                convergence.plot(evaluations, mean, color=colour, linestyle=style)
                for ax, metric in ((energies, "best_energy"), (ranges, "range")):
                    values = [row[f"{strategy}_{metric}"] for row in rows]
                    ax.scatter(
                        i + side * 0.13 + np.linspace(-0.035, 0.035, len(rows)),
                        values,
                        color=colour,
                        marker=marker,
                        alpha=0.8,
                        s=22,
                    )
        convergence.set(
            xlabel="Target-depth evaluations per start",
            ylabel="Mean running best energy / $J$",
            title=f"Depth {depth} convergence",
        )
        energies.set(ylabel="Best energy per instance / $J$", title="Best of four starts")
        ranges.set(ylabel="Energy range across starts / $J$", title="Within-instance variability")
        for ax in (energies, ranges):
            ax.set(xticks=range(1, len(methods) + 1), xticklabels=[METHODS[m] for m in methods])
        for ax in (convergence, energies, ranges):
            ax.grid(axis="y", alpha=0.23)
    figure.suptitle(
        "Random starts (dashed lines, circles) and layerwise starts (solid lines, squares)",
        fontsize=11,
    )
    for extension in ("pdf", "png"):
        save_figure(figure, output / f"G_layerwise_initialisation.{extension}")
