"""Write the principal dissertation tables from the completed CSV outputs."""

import csv
import json
from pathlib import Path

ROOT = Path("results/dissertation-sk-final")
DEPTH = ROOT / "fixed-budget"
BUDGET = ROOT / "optimisation-budget"
SAMPLES = ROOT / "sampling"
METHODS = ("COBYLA", "Nelder-Mead", "Powell")
DEPTHS = tuple(range(1, 6))
BUDGETS = (100, 200, 300, 500, 1000)


def read(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def mark_table(headers, rows):
    return "\n".join(
        "| " + " | ".join(map(str, row)) + " |"
        for row in [headers, ["---"] * len(headers), *rows]
    )


def ci(row, *, scale=1, digits=3):
    return (
        f"{scale * float(row['mean']):.{digits}f} "
        f"[{scale * float(row['ci_low']):.{digits}f}, {scale * float(row['ci_high']):.{digits}f}]"
    )


def main():
    depth = {
        (int(r["depth"]), r["optimiser"], r["metric"]): r
        for r in read(DEPTH / "optimisation_summary.csv")
    }
    delta = {
        (int(r["depth_a"]), int(r["depth_b"]), r["optimiser_a"]): r
        for r in read(DEPTH / "paired_differences.csv") if r["optimiser_a"] == r["optimiser_b"]
    }
    budget = {
        (int(r["budget"]), r["optimiser"], r["metric"]): r
        for r in read(BUDGET / "budget_summary.csv")
    }
    shot = {
        (int(r["depth"]), r["optimiser"], int(r["shots"]), r["metric"]): r
        for r in read(SAMPLES / "shot_summary.csv")
    }
    targets = {
        (int(r["depth"]), r["optimiser"], float(r["target_probability"])): r
        for r in read(SAMPLES / "measurement_requirements.csv")
    }
    cost = read(DEPTH / "cost_by_depth.csv")
    prefixes = read(BUDGET / "archived_prefix_comparison.csv")
    terminations = read(BUDGET / "termination_counts.csv")
    runtime = json.loads((ROOT / "runtime.json").read_text())
    sections = [
        "# Principal results tables",
        "All tables cover the 20 matched 12-spin SK instances unless a different sample size is shown. "
        "Intervals in brackets are 95% instance-bootstrap intervals.",
        "## Fixed budget of 300 objective calls per start",
        "Each energy is the ensemble mean of the lowest expected energy found across four starts "
        "per instance, in units of J.",
        mark_table(("Depth", *METHODS), [
            (p, *(ci(depth[p, method, "best_expected_energy"]) for method in METHODS))
            for p in DEPTHS
        ]),
        "Paired depth contrasts below use the deeper energy minus the shallower energy. "
        "Negative differences favour the deeper circuit.",
        mark_table(("Depth change", *METHODS), [
            (f"{p} → {p + 1}", *(ci(delta[p, p + 1, method]) for method in METHODS))
            for p in DEPTHS[:-1]
        ]),
        "The initialisation range is the difference between the best and worst of the four "
        "starts within each instance, averaged over the ensemble.",
        mark_table(("Depth", *METHODS), [
            (p, *(ci(depth[p, method, "range_across_starts"]) for method in METHODS)) for p in DEPTHS
        ]),
        "## Depth-3 evaluation-budget experiment",
        "Mean best-of-four expected energies in J from the separate 1,000-evaluation trajectories.",
        mark_table(("Evaluations per start", *METHODS), [
            (b, *(ci(budget[b, method, "best_of_starts"]) for method in METHODS))
            for b in BUDGETS
        ]),
        mark_table(
            ("Optimiser", "Paired change 300 → 1,000 / J", "Reproduced original prefixes", "Reached 1,000 calls"),
            [
                (
                    method,
                    ci(budget[1000, method, "best_energy_change_from_original_cap"]),
                    f"{sum(r['original_trajectory_reproduced'] == 'True' for r in prefixes if r['optimiser'] == method)}/80",
                    sum(int(r["starts"]) for r in terminations
                        if r["optimiser"] == method and r["reached_cap"] == "True"),
                )
                for method in METHODS
            ],
        ),
        "## Low-shot sampling against the empirical reference",
        "Probabilities are calculated per Hamiltonian then averaged. Shot requirements are medians "
        "of instance-specific requirements. The interval for a median uses the same whole-instance bootstrap.",
        mark_table(
            ("Depth", "Optimiser", "Analytical hit in 10 shots / %", "Recorded hits in 10 shots / %",
             "Analytical hit in 100 shots / %", "Shots for 95% probability"),
            [
                (
                    p, method,
                    ci(shot[p, method, 10, "analytical_hit_rate"], scale=100, digits=2),
                    ci(shot[p, method, 10, "empirical_hit_rate"], scale=100, digits=2),
                    ci(shot[p, method, 100, "analytical_hit_rate"], scale=100, digits=2),
                    (f"{float(t['median_shots']):g} "
                     f"[{float(t['median_ci_low']):g}, {float(t['median_ci_high']):g}]"
                     if t["median_ci_low"] else t["median_shots"]),
                )
                for p, method in [(0, "Uniform"), *((p, m) for p in DEPTHS for m in METHODS)]
                for t in (targets[p, method, 0.95],)
            ],
        ),
        "See [all four target levels](sampling/measurement_requirements.csv), "
        "[paired comparisons by depth](sampling/paired_sampling_depths.csv), "
        "[paired comparisons against uniform sampling](sampling/shot_summary.csv) and "
        "[measurement error exponents](sampling/sampling_error_scaling.csv).",
        "## Computational cost",
        "Each depth has 20 per-instance medians from five sequential timings. The time column is "
        "their mean with a 95% bootstrap interval. Logical gate counts precede hardware compilation. "
        "The evaluations and cap hits refer to the fixed-budget optimisation records.",
        mark_table(
            ("Depth", "Variational angles", "Logical two-qubit gates", "CPU time per objective / ms",
             "Recorded evaluations", "Starts at cap"),
            [(r["depth"], r["parameters"], r["two_qubit_gates"], ci(r, digits=2),
              r["recorded_evaluations"], f"{r['starts_at_budget']}/{r['total_starts']}") for r in cost],
        ),
        mark_table(("Work", "Wall time"), [
            (study, f"{max(v['elapsed_seconds'] for name, v in runtime['optimisation_execution']['shards'].items() if name.startswith(prefix)) / 60:.2f} min")
            for study, prefix in (("Depth-3 extended-budget workers", "budget-"),
                                  ("Depth-4 and depth-5 workers", "higher-depth-"))
        ] + [
            ("Both concurrent investigations and assembly",
             f"{runtime['optimisation_execution']['elapsed_seconds'] / 60:.2f} min"),
            ("Final analysis and figures", f"{runtime['analysis_wall_seconds'] / 60:.2f} min"),
        ]),
    ]
    with (ROOT / "PRINCIPAL_TABLES.md").open("x", encoding="utf-8") as file:
        file.write("\n\n".join(sections) + "\n")


if __name__ == "__main__":
    main()
