"""Analyse the realised trajectories of the separate extended-budget experiment."""

import math
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from .analysis import _write_table, summarise
from .investigation import load_investigation, write_json
from .investigation_figures import _line
from .optimizers import METHODS
from .plotting import save_figure


def running_best_at_budgets(energies, budgets):
    """Report the best available point at each budget, including after an early stop."""
    running = np.minimum.accumulate(energies)
    return running[np.minimum(np.asarray(budgets), len(running)) - 1]


def _prefix_comparison(old, new):
    first_difference = None
    for evaluation, (a, b) in enumerate(zip(old, new, strict=False), 1):
        if not (
            np.allclose(a["parameters"], b["parameters"], atol=1e-10, rtol=0)
            and math.isclose(a["energy"], b["energy"], abs_tol=1e-10, rel_tol=0)
        ):
            first_difference = evaluation
            break
    return first_difference, min(len(old), len(new))


def analyse_budgets(original: Path, extended: Path, output: Path, budgets: list[int]) -> int:
    old_manifest, _, old_depths, old_methods, old_models, original_cases = load_investigation(
        original
    )
    manifest, seeds, depths, methods, models, cases = load_investigation(extended)
    old_settings, settings = (spec["optimiser_settings"] for spec in (old_manifest, manifest))
    cap = settings["max_evaluations"]
    original_cap = old_settings["max_evaluations"]
    if (
        settings | {"max_evaluations": original_cap} != old_settings
        or cap <= original_cap
        or manifest["objective_protocol"] != old_manifest["objective_protocol"]
        or not set(depths) <= set(old_depths)
        or methods != old_methods
        or any(seed not in old_models or models[seed] != old_models[seed] for seed in seeds)
    ):
        raise ValueError(
            "the extended study must match the original apart from its budget and subset"
        )
    if not budgets or min(budgets) < 1 or max(budgets) > cap or len(set(budgets)) != len(budgets):
        raise ValueError(f"specify distinct reporting budgets between 1 and {cap}")
    budgets = sorted(set(budgets) | {original_cap})
    evaluations = np.arange(1, cap + 1)
    per_start, comparisons, per_instance, curves = [], [], [], {}
    for (seed, depth, method), case in cases.items():
        key = {"instance_seed": seed, "depth": depth, "optimiser": METHODS[method]}
        old_case = original_cases[seed, depth, method]
        energies, elapsed, used, totals = [], [], [], []
        for number, (old, new) in enumerate(
            zip(old_case["starts"], case["starts"], strict=True), 1
        ):
            if (old["seed"], old["initial_parameters"]) != (new["seed"], new["initial_parameters"]):
                raise ValueError(f"incompatible initial point for {key}, start {number}")
            history, old_history = new["history"], old["history"]
            if not (1 <= len(history) == new["evaluations"] <= cap):
                raise ValueError(f"invalid extended evaluation count for {key}, start {number}")
            used.append(len(history))
            totals.append(new["seconds"])
            trajectory = running_best_at_budgets([r["energy"] for r in history], evaluations)
            energies.append(trajectory)
            seconds = np.cumsum([r["seconds"] for r in history])
            elapsed.append(seconds[np.minimum(evaluations, len(history)) - 1])
            difference, compared = _prefix_comparison(old_history, history)
            comparisons.append(
                key
                | {
                    "start": number,
                    "original_evaluations": len(old_history),
                    "extended_evaluations": len(history),
                    "shared_evaluations": compared,
                    "first_different_evaluation": difference,
                    "original_trajectory_reproduced": difference is None
                    and len(history) >= len(old_history),
                    "original_best": old["energy"],
                    "extended_best_at_original_cap": float(trajectory[original_cap - 1]),
                    "energy_difference_at_original_cap": float(
                        trajectory[original_cap - 1] - old["energy"]
                    ),
                }
            )
            for budget in budgets:
                j = budget - 1
                per_start.append(
                    key
                    | {
                        "start": number,
                        "budget": budget,
                        "best_energy": float(trajectory[j]),
                        "energy_change_from_original_cap": float(
                            trajectory[j] - trajectory[original_cap - 1]
                        ),
                        "actual_evaluations": min(budget, len(history)),
                        "reached_budget": len(history) >= budget,
                        "objective_seconds": float(elapsed[-1][j]),
                        "total_start_seconds": new["seconds"],
                        "termination": new["message"],
                        "optimiser_status": new.get("status"),
                        "optimiser_success": new["success"],
                    }
                )
        energies, elapsed, used = np.array(energies), np.array(elapsed), np.array(used)
        curves[seed, depth, method] = (energies.mean(axis=0), energies.min(axis=0))
        for budget in budgets:
            j = budget - 1
            per_instance.append(
                key
                | {
                    "budget": budget,
                    "best_of_starts": float(energies[:, j].min()),
                    "mean_of_starts": float(energies[:, j].mean()),
                    "range_across_starts": float(np.ptp(energies[:, j])),
                    "sd_across_starts": float(energies[:, j].std(ddof=1))
                    if len(used) > 1
                    else None,
                    "best_energy_change_from_original_cap": float(
                        energies[:, j].min() - energies[:, original_cap - 1].min()
                    ),
                    "actual_evaluations": int(np.minimum(used, budget).sum()),
                    "objective_seconds": float(elapsed[:, j].sum()),
                    "total_start_seconds": sum(totals),
                    "fraction_reaching_budget": float(np.mean(used >= budget)),
                    "fraction_terminating_before_budget": float(np.mean(used < budget)),
                }
            )
    output.mkdir(parents=True)
    write_json(
        output / "settings.json",
        {
            "original": str(original.resolve()),
            "extended": str(extended.resolve()),
            "budgets": budgets,
            "original_cap": original_cap,
            "extended_cap": cap,
            "prefix_tolerance": 1e-10,
            "bootstrap_unit": "SK instance",
        },
    )
    _write_table(output, "archived_prefix_comparison.csv", comparisons)
    _write_table(output, "starts_by_budget.csv", per_start)
    _write_table(output, "instances_by_budget.csv", per_instance)
    termination = Counter(
        (
            row["depth"],
            row["optimiser"],
            row["reached_budget"],
            row["optimiser_success"],
            row["optimiser_status"],
            row["termination"],
        )
        for row in per_start
        if row["budget"] == cap
    )
    _write_table(
        output,
        "termination_counts.csv",
        [
            {
                "depth": depth,
                "optimiser": method,
                "reached_cap": cap_hit,
                "optimiser_success": success,
                "optimiser_status": status,
                "termination": message,
                "starts": count,
            }
            for (depth, method, cap_hit, success, status, message), count in termination.items()
        ],
    )
    summary, curve_rows = [], []
    for depth in depths:
        for method in methods:
            common = {"depth": depth, "optimiser": METHODS[method]}
            for budget in budgets:
                rows = [
                    r
                    for r in per_instance
                    if r["depth"] == depth
                    and r["optimiser"] == METHODS[method]
                    and r["budget"] == budget
                ]
                for metric in rows[0].keys() - {"instance_seed", "budget", *common}:
                    data = [r[metric] for r in rows if r[metric] is not None]
                    if data:
                        summary.append(
                            common | {"budget": budget, "metric": metric} | summarise(data)
                        )
            for index, metric in enumerate(("mean_of_starts", "best_of_starts")):
                data = np.array([curves[seed, depth, method][index] for seed in seeds])
                curve_rows.extend(
                    common | {"budget": int(i), "metric": metric} | summarise(values)
                    for i, values in zip(evaluations, data.T, strict=True)
                )
    _write_table(output, "budget_summary.csv", summary)
    _write_table(output, "budget_curves.csv", curve_rows)
    paired = _paired_optimisers(per_instance, seeds, depths, methods, budgets, original_cap)
    if paired:
        _write_table(output, "paired_optimisers_by_budget.csv", paired)
    for depth in depths:
        figure = Figure(figsize=(9.4, 3.8), layout="constrained")
        axes = figure.subplots(1, 2, sharey=True)
        for ax, metric, title in zip(
            axes,
            ("mean_of_starts", "best_of_starts"),
            ("Mean across starts per instance", "Best across starts per instance"),
            strict=True,
        ):
            for method in methods:
                rows = [
                    r
                    for r in curve_rows
                    if (r["depth"], r["optimiser"], r["metric"]) == (depth, METHODS[method], metric)
                ]
                _line(ax, evaluations, rows, method)
            ax.axvline(original_cap, linestyle=":", color="0.45")
            ax.set(title=title, xlabel="Objective evaluation budget per start")
            ax.grid(alpha=0.22)
        axes[0].set_ylabel("Mean running best energy / $J$")
        axes[0].legend(frameon=False)
        figure.suptitle(f"Depth {depth} · Bands show 95% instance-bootstrap intervals", fontsize=10)
        for extension in ("pdf", "png"):
            save_figure(figure, output / f"B_optimisation_budgets_p{depth}.{extension}")
    for method in methods:
        prefixes = [
            c["original_trajectory_reproduced"]
            for c in comparisons
            if c["optimiser"] == METHODS[method]
        ]
        print(
            f"{METHODS[method]}: {sum(prefixes)}/{len(prefixes)} original trajectories reproduced"
        )
    print(f"Saved the separate extended-budget analysis in {output}")
    return 0


def _paired_optimisers(per_instance, seeds, depths, methods, budgets, original_cap):
    cases = {(r["instance_seed"], r["depth"], r["optimiser"], r["budget"]): r for r in per_instance}
    paired = []
    for depth in depths:
        for a, b in combinations((METHODS[method] for method in methods), 2):
            for metric in ("mean_of_starts", "best_of_starts"):
                reference = np.array(
                    [
                        cases[seed, depth, b, original_cap][metric]
                        - cases[seed, depth, a, original_cap][metric]
                        for seed in seeds
                    ]
                )
                for budget in budgets:
                    difference = np.array(
                        [
                            cases[seed, depth, b, budget][metric]
                            - cases[seed, depth, a, budget][metric]
                            for seed in seeds
                        ]
                    )
                    key = {
                        "depth": depth,
                        "budget": budget,
                        "optimiser_a": a,
                        "optimiser_b": b,
                        "aggregation": metric,
                    }
                    paired.extend(
                        (
                            key | {"metric": "energy_b_minus_a"} | summarise(difference),
                            key
                            | {"metric": "change_in_b_minus_a_from_original_cap"}
                            | summarise(difference - reference),
                        )
                    )
    return paired
