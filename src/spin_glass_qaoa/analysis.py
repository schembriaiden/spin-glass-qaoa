"""Analyse complete matched SK cases and regenerate their final-state measurements."""

import csv
import gzip
import json
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from .backends import IdealSimulator
from .experiment import software_versions
from .investigation import case_name, read_json, write_json
from .ising import IsingModel, indices_to_spins
from .optimizers import METHODS
from .qaoa import QAOACircuit
from .sampling import sample_trials


@lru_cache(maxsize=32)
def _bootstrap_indices(size: int):
    return np.random.default_rng(2026).integers(size, size=(2000, size))


def summarise(values) -> dict:
    """Summarise independent observations and bootstrap a mean interval."""
    data = np.asarray(values, dtype=float)
    quartiles = np.percentile(data, [25, 50, 75])
    bounds = (None, None)
    if len(data) > 1:
        indices = _bootstrap_indices(len(data))
        bounds = np.percentile(data[indices].mean(axis=1), [2.5, 97.5]).tolist()
    return {
        "n": len(data),
        "mean": float(data.mean()),
        "median": float(quartiles[1]),
        "std": float(data.std(ddof=1)) if len(data) > 1 else None,
        "iqr": float(quartiles[2] - quartiles[0]),
        "ci_low": bounds[0],
        "ci_high": bounds[1],
    }


def _write_table(output: Path, name: str, rows: list[dict]) -> None:
    with (output / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, next(iter(rows)).keys())
        writer.writeheader()
        writer.writerows(rows)


def _optimisation_tables(records: dict, settings: dict, output: Path):
    starts_table, cases = [], {}
    curves = {}
    for key, record in records.items():
        seed, depth, method = key
        identifiers = {"instance_seed": seed, "depth": depth, "optimiser": METHODS[method]}
        starts = record["starts"]
        ends = []
        start_curves = []
        for number, start in enumerate(starts, 1):
            energies = [step["energy"] for step in start["history"]]
            running = np.minimum.accumulate(energies)
            ends.append(start["energy"])
            start_curves.append(
                np.pad(running, (0, settings["max_evaluations"] - len(running)), mode="edge")
            )
            starts_table.append(
                identifiers
                | {
                    "start": number,
                    "start_seed": start["seed"],
                    "initial_angles": json.dumps(start["initial_parameters"]),
                    "initial_energy": energies[0],
                    "final_angles": json.dumps(start["final_parameters"])
                    if start.get("final_parameters") is not None
                    else None,
                    "final_energy": start.get("final_energy"),
                    "last_evaluated_energy": energies[-1],
                    "best_angles": json.dumps(start["parameters"]),
                    "best_expected_energy": start["energy"],
                    "evaluations": start["evaluations"],
                    "seconds": start["seconds"],
                    "converged": start["success"],
                    "status": start.get("status"),
                    "termination": start["message"],
                }
            )
        curves[key] = np.mean(start_curves, axis=0)
        counts = record.get("logical_gate_counts")
        if counts is None:
            counts = dict(
                QAOACircuit(IsingModel.from_dict(record["instance"]), depth).circuit.count_ops()
            )
        cases[key] = identifiers | {
            "best_expected_energy": min(ends),
            "best_energy_per_spin": min(ends) / record["instance"]["n"],
            "mean_across_starts": float(np.mean(ends)),
            "median_across_starts": float(np.median(ends)),
            "sd_across_starts": float(np.std(ends, ddof=1)) if len(ends) > 1 else None,
            "range_across_starts": max(ends) - min(ends),
            "worst_expected_energy": max(ends),
            "evaluations": sum(s["evaluations"] for s in starts),
            "seconds": sum(s["seconds"] for s in starts),
            "converged_starts": sum(s["success"] for s in starts),
            "budget_hits": sum(s["evaluations"] == settings["max_evaluations"] for s in starts),
            "parameters": 2 * depth,
            "logical_gates": sum(counts.values()),
            "two_qubit_gates": counts.get("rzz", 0),
            "reused_from": record.get("reused_from"),
        }
    _write_table(output, "starts.csv", starts_table)
    _write_table(output, "cases.csv", list(cases.values()))
    return cases, curves, starts_table


def _ensemble_tables(
    cases: dict, curves: dict, seeds: list[int], depths: list[int], methods: list[str], output: Path
):
    summaries, convergence, paired, paired_instances = [], [], [], []
    for depth in depths:
        for method in methods:
            common = {"depth": depth, "optimiser": METHODS[method]}
            data = [cases[seed, depth, method] for seed in seeds]
            for metric in (
                "best_expected_energy",
                "best_energy_per_spin",
                "sd_across_starts",
                "range_across_starts",
                "evaluations",
                "seconds",
            ):
                values = [row[metric] for row in data if row[metric] is not None]
                if values:
                    summaries.append(common | {"metric": metric} | summarise(values))
            lines = np.array([curves[seed, depth, method] for seed in seeds])
            for i, values in enumerate(lines.T, 1):
                convergence.append(common | {"evaluation_budget": i} | summarise(values))
    settings = list((depth, method) for depth in depths for method in methods)
    for a, b in combinations(settings, 2):
        if a[0] != b[0] and a[1] != b[1]:
            continue
        identifiers = {
            "depth_a": a[0],
            "optimiser_a": METHODS[a[1]],
            "depth_b": b[0],
            "optimiser_b": METHODS[b[1]],
        }
        differences = [
            cases[(seed, *b)]["best_expected_energy"] - cases[(seed, *a)]["best_expected_energy"]
            for seed in seeds
        ]
        for seed, delta in zip(seeds, differences, strict=True):
            paired_instances.append(
                identifiers | {"instance_seed": seed, "energy_b_minus_a": delta}
            )
        paired.append(identifiers | summarise(differences))
    _write_table(output, "optimisation_summary.csv", summaries)
    _write_table(output, "convergence.csv", convergence)
    if paired:
        _write_table(output, "paired_differences.csv", paired)
        _write_table(output, "paired_instances.csv", paired_instances)
    interactions = []
    for shallow, deep in combinations(depths, 2):
        for a, b in combinations(methods, 2):
            contrasts = [
                (
                    cases[seed, deep, b]["best_expected_energy"]
                    - cases[seed, deep, a]["best_expected_energy"]
                )
                - (
                    cases[seed, shallow, b]["best_expected_energy"]
                    - cases[seed, shallow, a]["best_expected_energy"]
                )
                for seed in seeds
            ]
            interactions.append(
                {
                    "shallow_depth": shallow,
                    "deep_depth": deep,
                    "optimiser_a": METHODS[a],
                    "optimiser_b": METHODS[b],
                }
                | summarise(contrasts)
            )
    if interactions:
        _write_table(output, "depth_optimiser_interactions.csv", interactions)
    return summaries, convergence


def _sample_ensemble(
    records: dict,
    instances: dict,
    output: Path,
    *,
    shot_counts: list[int],
    repetitions: int,
    measurement_seed: int,
    representative: tuple,
    threshold_per_spin: float,
):
    by_circuit, trial_rows = [], []
    representative_data = None
    with (
        gzip.open(output / "sampling_trials.jsonl.gz", "wt", encoding="utf-8") as raw,
        gzip.open(output / "sample_energies.jsonl.gz", "wt", encoding="utf-8") as lookup,
    ):
        for seed, model in instances.items():
            energies = model.energies(indices_to_spins(np.arange(1 << model.n), model.n))
            observed_indices = set()
            simulators = {}
            for key, record in records.items():
                if key[0] != seed:
                    continue
                _, depth, method = key
                if depth not in simulators:
                    simulators[depth] = IdealSimulator(QAOACircuit(model, depth))
                simulator = simulators[depth]
                selected = record["starts"][record["best_start"]]
                probabilities = simulator.probabilities(selected["parameters"])
                exact = float(probabilities @ energies)
                if not np.isclose(exact, record["expected_energy"], rtol=0, atol=1e-10):
                    raise ValueError(f"{key}: rebuilt final-state energy differs from saved energy")
                identifiers = {"instance_seed": seed, "depth": depth, "optimiser": METHODS[method]}
                if key == representative:
                    representative_data = (record, simulator.ansatz, probabilities, energies)
                per_shots = {}
                threshold = model.n * threshold_per_spin
                for metrics, indices, counts in sample_trials(
                    probabilities,
                    energies,
                    spins=model.n,
                    shot_counts=shot_counts,
                    repetitions=repetitions,
                    seed_parts=[measurement_seed, seed, depth, list(METHODS).index(method)],
                    energy_threshold=threshold,
                ):
                    observed_indices.update(indices)
                    row = identifiers | metrics
                    raw.write(
                        json.dumps(row | {"counts": list(zip(indices, counts, strict=True))}) + "\n"
                    )
                    trial_rows.append(row | {"best_bitstrings": " ".join(row["best_bitstrings"])})
                    per_shots.setdefault(row["shots"], []).append(row)
                for shots, rows in per_shots.items():
                    means = [row["mean_sampled_energy"] for row in rows]
                    by_circuit.append(
                        identifiers
                        | {
                            "shots": shots,
                            "exact_expected_energy": exact,
                            "mean_of_sampled_means": float(np.mean(means)),
                            "mean_sampled_error": float(np.mean(means) - exact),
                            "sampled_mean_sd": float(np.std(means, ddof=1))
                            if len(means) > 1
                            else None,
                            "predicted_mean_se": rows[0]["predicted_mean_se"],
                            "mean_of_sampled_minima": float(
                                np.mean([row["best_sampled_energy"] for row in rows])
                            ),
                            "sd_of_sampled_minima": float(
                                np.std([row["best_sampled_energy"] for row in rows], ddof=1)
                            )
                            if len(rows) > 1
                            else None,
                            "rms_sampled_mean_error": float(
                                np.sqrt(np.mean([row["sampled_mean_error"] ** 2 for row in rows]))
                            ),
                            "mean_unique_configurations": float(
                                np.mean([row["unique_configurations"] for row in rows])
                            ),
                            "exact_low_energy_probability": float(
                                probabilities[energies <= threshold].sum()
                            ),
                            "trial_low_energy_hit_rate": float(
                                np.mean([row["low_energy_fraction"] > 0 for row in rows])
                            ),
                        }
                    )
            lookup.write(
                json.dumps(
                    {
                        "instance_seed": seed,
                        "energies": [[i, float(energies[i])] for i in sorted(observed_indices)],
                    }
                )
                + "\n"
            )
    _write_table(output, "sampling_trials.csv", trial_rows)
    _write_table(output, "sampling_by_circuit.csv", by_circuit)
    return by_circuit, trial_rows, representative_data


def _sampling_summary(by_circuit: list[dict], output: Path) -> list[dict]:
    groups = {}
    for row in by_circuit:
        key = (row["depth"], row["optimiser"], row["shots"])
        groups.setdefault(key, []).append(row)
    summary = []
    for (depth, optimiser, shots), rows in groups.items():
        for metric in (
            "mean_of_sampled_minima",
            "mean_sampled_error",
            "rms_sampled_mean_error",
            "mean_unique_configurations",
            "exact_low_energy_probability",
            "trial_low_energy_hit_rate",
        ):
            summary.append(
                {"depth": depth, "optimiser": optimiser, "shots": shots, "metric": metric}
                | summarise([row[metric] for row in rows])
            )
    _write_table(output, "sampling_summary.csv", summary)
    return summary


def analyse_investigation(
    investigation: Path,
    output: Path,
    *,
    shots: list[int],
    repetitions: int,
    measurement_seed: int,
    representative_seed: int | None,
    representative_depth: int,
    representative_method: str,
    energy_per_spin_threshold: float,
) -> int:
    from .investigation_figures import save_investigation_figures

    started = perf_counter()
    if not shots or min(shots) < 1 or len(shots) != len(set(shots)):
        raise ValueError("shot counts must be distinct positive integers")
    if repetitions < 1 or measurement_seed < 0:
        raise ValueError("use a positive repetition count and non-negative measurement seed")
    if not np.isfinite(energy_per_spin_threshold):
        raise ValueError("energy threshold must be finite")
    manifest = read_json(investigation / "manifest.json")
    if manifest.get("schema") != 1 or manifest.get("model") != "SK":
        raise ValueError("the directory must contain a supported SK investigation manifest")
    seeds, depths, methods = [manifest[key] for key in ("instance_seeds", "depths", "methods")]
    depths = sorted(depths)
    representative = (
        min(seeds) if representative_seed is None else representative_seed,
        representative_depth,
        representative_method,
    )
    instances = {
        row["seed"]: IsingModel.from_dict(row)
        for row in read_json(investigation / "instances.json")
    }
    records = {}
    for seed in seeds:
        for depth in depths:
            for method in methods:
                key = (seed, depth, method)
                path = investigation / "runs" / case_name(*key)
                if not path.is_file():
                    raise ValueError(
                        f"finish the matched investigation before analysis; missing {path.name}"
                    )
                record = read_json(path)
                if (
                    record["instance"] != instances[seed].to_dict()
                    or record["depth"] != depth
                    or record["optimiser"] != METHODS[method]
                ):
                    raise ValueError(f"saved case does not match the manifest: {path.name}")
                records[key] = record
    if representative not in records:
        raise ValueError("representative seed, depth and optimiser must occur in the study")

    output.mkdir(parents=True)
    metadata = {
        "investigation": str(investigation.resolve()),
        "simulation": manifest,
        "software_versions": software_versions(),
        "shot_counts": sorted(shots),
        "repetitions": repetitions,
        "measurement_seed": measurement_seed,
        "representative": representative,
        "energy_per_spin_threshold": energy_per_spin_threshold,
        "bootstrap": {"seed": 2026, "replicates": 2000, "resampling_unit": "SK instance"},
    }
    write_json(output / "analysis_settings.json", metadata)
    cases, curves, starts_table = _optimisation_tables(
        records, manifest["optimiser_settings"], output
    )
    optim, convergence = _ensemble_tables(cases, curves, seeds, depths, methods, output)
    shot_rows, trial_rows, example = _sample_ensemble(
        records,
        instances,
        output,
        shot_counts=shots,
        repetitions=repetitions,
        measurement_seed=measurement_seed,
        representative=representative,
        threshold_per_spin=energy_per_spin_threshold,
    )
    sampling = _sampling_summary(shot_rows, output)
    save_investigation_figures(
        output,
        cases,
        optim,
        convergence,
        sampling,
        starts_table,
        trial_rows,
        example,
        depths=depths,
        methods=methods,
        representative=representative,
    )
    metadata["seconds"] = perf_counter() - started
    write_json(output / "analysis_settings.json", metadata)
    print(
        f"Analysed {len(records)} final circuits and {len(trial_rows)} sampling trials in "
        f"{metadata['seconds']:.1f} s. Saved tables and figures in {output}"
    )
    return 0
