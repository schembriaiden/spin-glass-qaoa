"""Audit the assembled case grid and the measurements in the final analysis."""

import csv
import gzip
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path("results")
FINAL = ROOT / "dissertation-sk-final"
ARCHIVE = ROOT / "dissertation-sk-full-study"
BUDGET = ROOT / "sk-budget-full"
DEPTH = ROOT / "sk-higher-depth-full"
METHODS = ("cobyla", "nelder-mead", "powell")


def read(path):
    return json.loads(path.read_bytes())


def check_runs(path, depths, cap):
    cases = {}
    reused = Counter()
    marginal = Counter()
    for seed in range(20):
        for depth in depths:
            points = []
            for method in METHODS:
                run = read(path / "runs" / f"seed-{seed}-p{depth}-{method}.json")
                assert run["optimiser_settings"]["max_evaluations"] == cap
                assert len(run["starts"]) == 4
                assert all(1 <= len(s["history"]) == s["evaluations"] <= cap for s in run["starts"])
                marginal[method] += sum(s["evaluations"] for s in run["starts"])
                points.append([(s["seed"], s["initial_parameters"]) for s in run["starts"]])
                for s in run["starts"]:
                    assert s["energy"] == min(row["energy"] for row in s["history"])
                source = Path(run["reused_from"])
                reused[source.parent.parent.name] += 1
                source_run = read(source)
                assert {k: v for k, v in run.items() if k != "reused_from"} == {
                    k: v for k, v in source_run.items() if k != "reused_from"
                }
                if path == DEPTH and depth <= 3:
                    assert source.parent.parent.resolve() == ARCHIVE.resolve()
                cases[seed, depth, method] = points[-1]
            assert points[0] == points[1] == points[2]
    return cases, reused, marginal


def verify_measurements():
    sample = FINAL / "sampling"
    archive_refs = read(ROOT / "sk-low-energy-analysis" / "empirical_references.json")
    assert read(sample / "empirical_references.json") == archive_refs
    with (sample / "shots_by_state.csv").open(newline="", encoding="utf-8") as file:
        by_state = list(csv.DictReader(file))
    totals = Counter()
    expected = {}
    for row in by_state:
        totals[row["source"]] += int(row["trials"])
        if row["source"] == "new":
            key = (int(row["instance_seed"]), int(row["depth"]), row["optimiser"], int(row["shots"]))
            expected[key] = (int(row["trials"]), float(row["empirical_hit_rate"]))
    observed = Counter()
    hits = Counter()
    trial_seeds = set()
    with gzip.open(sample / "trials.jsonl.gz", "rt", encoding="utf-8") as file:
        for line in file:
            trial = json.loads(line)
            key = tuple(trial[k] for k in ("instance_seed", "depth", "optimiser", "shots"))
            observed[key] += 1
            index = trial["sampling_seed"]
            tens = trial["counts"]
            assert sum(v for _, v in tens) == trial["shots"] and all(
                0 <= i < 4096 and v > 0 for i, v in tens
            )
            assert index not in trial_seeds
            trial_seeds.add(index)
            reference = archive_refs[str(trial["instance_seed"])]["energy"]
            assert trial["empirical_reference_hit"] == (trial["best_sampled_energy"] <= reference + 1e-10)
            hits[key] += trial["empirical_reference_hit"]
    assert observed.keys() == expected.keys()
    for key, (trials, probability) in expected.items():
        assert observed[key] == trials
        assert math.isclose(hits[key] / trials, probability, abs_tol=1e-14)
    return totals


def main():
    budgets, budget_reuse, budget_calls = check_runs(BUDGET, (3,), 1000)
    depths, depth_reuse, depth_calls = check_runs(DEPTH, range(1, 6), 300)
    assert all(points == depths[key] for key, points in budgets.items())
    trials = verify_measurements()
    data = {
        "budget_cases": len(budgets), "depth_cases": len(depths),
        "budget_source_counts": dict(budget_reuse), "depth_source_counts": dict(depth_reuse),
        "budget_calls_by_optimiser": dict(budget_calls), "depth_calls_by_optimiser": dict(depth_calls),
        "measurement_trials": dict(trials),
        "checks": ["shared initial points", "objective budgets", "unchanged source records",
                   "frozen references", "counts and hit totals"],
    }
    out = FINAL / "validation.json"
    with out.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
