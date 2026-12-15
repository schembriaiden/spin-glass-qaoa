"""Measure how much saved QAOA states improve on uniform basis sampling."""

import csv
import gzip
import json
import math
from contextlib import ExitStack
from hashlib import file_digest
from itertools import pairwise
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from .analysis import _bootstrap_indices, _write_table, summarise
from .backends import IdealSimulator, checked_probabilities
from .experiment import software_versions
from .investigation import load_investigation, read_json, write_json
from .investigation_figures import COLOURS
from .ising import indices_to_spins
from .optimizers import METHODS
from .plotting import save_figure
from .qaoa import QAOACircuit
from .sampling import sample_trials

ENERGY_ATOL = 1e-10
TARGETS = (0.50, 0.90, 0.95, 0.99)
DEFAULT_SHOTS = (1, 5, 10, 20, 50, 100, 500, 1000, 4096)


def hit_probability(q: float, shots: int) -> float:
    """Probability of at least one hit in independent measurements."""
    return 1.0 if q == 1 else -math.expm1(shots * math.log1p(-q))


def target_shots(q: float, target: float) -> int | None:
    """Smallest positive number of shots that reaches the target, if finite."""
    if q == 0:
        return None
    if q == 1:
        return 1
    return math.ceil(math.log1p(-target) / math.log1p(-q))


def expected_minimum(levels, cdf, shots: int) -> float:
    """Use P(min > E) = (1 - F(E))**shots to evaluate the mean sample minimum."""
    return float(levels[0] + np.diff(levels) @ (1 - cdf[:-1]) ** shots)


def _load_original_measurements(original: Path, manifest: dict, records: dict):
    settings = read_json(original / "analysis_settings.json")
    # The frozen references can come from a subset of the study's depths.
    original_run = settings["simulation"]
    archived_depths = set(original_run["depths"])
    if not archived_depths <= set(manifest["depths"]) or any(
        original_run.get(field) != manifest.get(field)
        for field in (original_run.keys() | manifest.keys()) - {"depths", "require_reuse_depths"}
    ):
        raise ValueError("the original sampling archive must match the source investigation")
    by_state, references = {}, {}
    archive = original / "sampling_trials.csv"
    with archive.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    with archive.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            seed, depth, shots, trial = (
                int(row[k]) for k in ("instance_seed", "depth", "shots", "trial")
            )
            state = (seed, depth, row["optimiser"])
            results = by_state.setdefault(state, {}).setdefault(shots, {})
            if trial in results:
                raise ValueError(f"duplicate archived trial for {state}, {shots} shots")
            for key, convert in (
                ("sampling_seed", int),
                ("best_sampled_energy", float),
                ("mean_sampled_energy", float),
                ("exact_expected_energy", float),
                ("low_energy_fraction", float),
            ):
                row[key] = convert(row[key])
            results[trial] = row
            value = row["best_sampled_energy"]
            if not math.isfinite(value):
                raise ValueError("archived minimum must be finite")
            if seed not in references or value < references[seed]["energy"]:
                references[seed] = {
                    "energy": value,
                    "depth": depth,
                    "optimiser": state[2],
                    "shots": shots,
                    "trial": trial,
                    "sampling_seed": row["sampling_seed"],
                    "bitstrings": row["best_bitstrings"],
                }
    expected = {
        (seed, depth, METHODS[method]): case
        for (seed, depth, method), case in records.items()
        if depth in archived_depths
    }
    if by_state.keys() != expected.keys():
        raise ValueError("the archived sampling states do not match the saved cases")
    for state, groups in by_state.items():
        if groups.keys() != set(settings["shot_counts"]):
            raise ValueError(f"incomplete archived shot groups for {state}")
        for trials in groups.values():
            if trials.keys() != set(range(1, settings["repetitions"] + 1)) or any(
                not math.isclose(
                    row["exact_expected_energy"],
                    expected[state]["expected_energy"],
                    abs_tol=ENERGY_ATOL,
                    rel_tol=0,
                )
                for row in trials.values()
            ):
                raise ValueError(f"incomplete or mismatched archived trials for {state}")
    return by_state, references, digest, settings


def _read_prior_sampling(prior: Path, settings: dict, references: dict):
    # Match the experimental inputs even when the archive has moved to another checkout.
    keys = (
        "original_sampling_sha256",
        "repetitions_for_new_trials",
        "measurement_seed",
        "software_versions",
        "threshold_per_spin",
        "energy_tolerance",
    )
    saved_settings = read_json(prior / "settings.json")
    if any(saved_settings[key] != settings[key] for key in keys) or read_json(
        prior / "empirical_references.json"
    ) != {str(k): v for k, v in references.items()}:
        raise ValueError(
            "prior samples must use the original states, settings and frozen references"
        )
    by_state = {}
    integer_columns = {"instance_seed", "depth", "shots", "trials"}
    with (prior / "shots_by_state.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            converted = {
                key: value
                if key in {"optimiser", "source"}
                else int(value)
                if key in integer_columns
                else float(value)
                if value
                else None
                for key, value in row.items()
            }
            state = (converted["instance_seed"], converted["depth"], converted["optimiser"])
            by_shots = by_state.setdefault(state, {})
            count = converted["shots"]
            expected_trials = (
                saved_settings["archive_repetitions"]
                if converted["source"] == "archive"
                else saved_settings["repetitions_for_new_trials"]
            )
            if count in by_shots or converted["trials"] != expected_trials:
                raise ValueError(f"invalid prior sampling group for {state}, {count} shots")
            by_shots[count] = converted
    return by_state, read_json(prior / "new_lows.json")


def analyse_low_energy(
    investigation: Path,
    original: Path,
    output: Path,
    *,
    shots: list[int],
    repetitions: int,
    measurement_seed: int,
    threshold_per_spin: float,
    prior_sampling: Path | None = None,
) -> int:
    if not shots or min(shots) < 1 or len(shots) != len(set(shots)):
        raise ValueError("provide distinct positive shot counts")
    if repetitions < 1 or measurement_seed < 0 or not math.isfinite(threshold_per_spin):
        raise ValueError(
            "use positive repetitions, a non-negative seed and finite energy threshold"
        )
    manifest, seeds, depths, methods, models, records = load_investigation(investigation)
    archived, references, digest, original_settings = _load_original_measurements(
        original, manifest, records
    )
    settings = {
        "investigation": str(investigation.resolve()),
        "prior_sampling": str(prior_sampling.resolve()) if prior_sampling is not None else None,
        "original_sampling": str((original / "sampling_trials.csv").resolve()),
        "original_sampling_sha256": digest,
        "software_versions": software_versions(),
        "shot_counts": sorted(shots),
        "repetitions_for_new_trials": repetitions,
        "measurement_seed": measurement_seed,
        "archive_repetitions": original_settings["repetitions"],
        "archive_shot_counts": original_settings["shot_counts"],
        "threshold_per_spin": threshold_per_spin,
        "energy_tolerance": ENERGY_ATOL,
        "bootstrap": {"seed": 2026, "replicates": 2000, "resampling_unit": "SK instance"},
    }
    prior_rows, prior_lows = (
        _read_prior_sampling(prior_sampling, settings, references) if prior_sampling else ({}, [])
    )
    output.mkdir(parents=True)
    write_json(output / "empirical_references.json", references)
    write_json(output / "settings.json", settings)
    state_rows, shot_rows = [], []
    new_lows = [
        row for row in prior_lows if row["instance_seed"] in seeds and row["shots"] in shots
    ]
    labels = [(0, "Uniform")] + [(depth, METHODS[m]) for depth in depths for m in methods]
    cdf_curves = {label: [] for label in labels}
    trial_files = {}
    with (
        ExitStack() as trial_streams,
        gzip.open(
            output / "energy_distributions.csv.gz", "wt", newline="", encoding="utf-8"
        ) as distribution_file,
    ):
        writer = csv.writer(distribution_file)
        writer.writerow(["instance_seed", "depth", "optimiser", "energy", "probability", "cdf"])
        distributions = []
        for seed in seeds:
            model = models[seed]
            size = 1 << model.n
            energies = model.energies(indices_to_spins(np.arange(size), model.n))
            levels, bin_indices = np.unique(energies, return_inverse=True)
            threshold = model.n * threshold_per_spin
            original_threshold = model.n * original_settings["energy_per_spin_threshold"]
            reference = references[seed]["energy"]
            if not np.any(np.isclose(energies, reference, rtol=0, atol=ENERGY_ATOL)):
                raise ValueError(
                    f"archived reference does not match the saved Hamiltonian for {seed}"
                )
            reference_mask = energies <= reference + ENERGY_ATOL
            states = {(0, "Uniform"): np.full(size, 1 / size)}
            for depth in depths:
                simulator = IdealSimulator(QAOACircuit(model, depth))
                for method in methods:
                    record = records[seed, depth, method]
                    selected = record["starts"][record["best_start"]]
                    weights = checked_probabilities(
                        simulator.probabilities(selected["parameters"]), size
                    )
                    if not math.isclose(
                        float(weights @ energies),
                        record["expected_energy"],
                        rel_tol=0,
                        abs_tol=ENERGY_ATOL,
                    ):
                        raise ValueError(f"rebuilt energy differs for {(seed, depth, method)}")
                    states[depth, METHODS[method]] = weights
            for state_index, ((depth, label), weights) in enumerate(states.items()):
                if not np.allclose(weights, weights[::-1], atol=ENERGY_ATOL, rtol=0):
                    raise ValueError(f"spin-flip probability mismatch for {(seed, depth, label)}")
                identifiers = {"instance_seed": seed, "depth": depth, "optimiser": label}
                exact = float(weights @ energies)
                q = (
                    1.0
                    if not np.any(weights[~reference_mask])
                    else float(np.clip(weights[reference_mask].sum(), 0, 1))
                )
                if not depth and not math.isclose(exact, 0, abs_tol=ENERGY_ATOL):
                    raise ValueError(f"non-zero uniform expectation for instance {seed}")
                masses = np.bincount(bin_indices, weights=weights, minlength=len(levels))
                cdf = np.minimum(masses.cumsum(), 1)
                cdf[-1] = 1.0
                writer.writerows(
                    (seed, depth, label, energy, mass, cumulative)
                    for energy, mass, cumulative in zip(levels, masses, cdf, strict=True)
                )
                distributions.append(((depth, label), levels, cdf))
                state_rows.append(
                    identifiers
                    | {
                        "exact_expected_energy": exact,
                        "empirical_reference": reference,
                        "single_shot_hit_probability": q,
                        "single_shot_threshold_probability": float(
                            weights[energies <= threshold].sum()
                        ),
                        **{
                            f"shots_for_{round(100 * target)}pct": target_shots(q, target)
                            for target in TARGETS
                        },
                    }
                )
                key = (seed, depth, label)
                old_counts = archived.get(key, {})
                previous = prior_rows.get(key, {})
                new_shots = [
                    count for count in shots if count not in old_counts and count not in previous
                ]
                new_trials = {}
                for row, indices, counts in sample_trials(
                    weights,
                    energies,
                    spins=model.n,
                    shot_counts=new_shots,
                    repetitions=repetitions,
                    seed_parts=[measurement_seed, seed, depth, state_index],
                    energy_threshold=threshold,
                ):
                    record = (
                        identifiers
                        | row
                        | {
                            "empirical_reference_hit": row["best_sampled_energy"]
                            <= reference + ENERGY_ATOL,
                            "counts": list(zip(indices, counts, strict=True)),
                        }
                    )
                    # Keep each new archive small enough to publish alongside the figures.
                    filename = f"trials-p{depth}.jsonl.gz"
                    if filename not in trial_files:
                        trial_files[filename] = trial_streams.enter_context(
                            gzip.open(output / filename, "wt", encoding="utf-8")
                        )
                    trial_files[filename].write(json.dumps(record) + "\n")
                    new_trials.setdefault(row["shots"], []).append(row)
                for count in sorted(shots):
                    if count in previous:
                        row = previous[count]
                        predictions = {
                            "analytical_hit_rate": hit_probability(q, count),
                            "exact_mean_sample_minimum": expected_minimum(levels, cdf, count),
                            "predicted_sampled_mean_se": float(
                                np.sqrt(weights @ (energies - exact) ** 2 / count)
                            ),
                        }
                        if any(
                            not math.isclose(row[field], value, rel_tol=0, abs_tol=ENERGY_ATOL)
                            for field, value in predictions.items()
                        ):
                            raise ValueError(
                                f"the prior measurement distribution differs for {key}"
                            )
                        source = "archive" if row["source"] == "archive" else "prior_analysis"
                        shot_rows.append(row | {"source": source})
                        continue
                    reused = count in old_counts
                    trials = list(old_counts[count].values()) if reused else new_trials[count]
                    minima = np.array([r["best_sampled_energy"] for r in trials])
                    means = np.array([r["mean_sampled_energy"] for r in trials])
                    shot_rows.append(
                        identifiers
                        | {
                            "shots": count,
                            "trials": len(trials),
                            "source": "archive" if reused else "new",
                            "mean_sampled_minimum": float(minima.mean()),
                            "sd_sampled_minimum": float(minima.std(ddof=1))
                            if len(minima) > 1
                            else None,
                            "exact_mean_sample_minimum": expected_minimum(levels, cdf, count),
                            "mean_sampled_energy": float(means.mean()),
                            "rms_sampled_mean_error": float(np.sqrt(np.mean((means - exact) ** 2))),
                            "predicted_sampled_mean_se": float(
                                np.sqrt(weights @ (energies - exact) ** 2 / count)
                            ),
                            "analytical_hit_rate": hit_probability(q, count),
                            "empirical_hit_rate": float(np.mean(minima <= reference + ENERGY_ATOL)),
                            "empirical_threshold_hit_rate": (
                                float(np.mean([r["low_energy_fraction"] > 0 for r in trials]))
                                if not reused or threshold == original_threshold
                                else None
                            ),
                        }
                    )
                    if np.any(minima < reference - ENERGY_ATOL):
                        best = trials[int(np.argmin(minima))]
                        new_lows.append(
                            identifiers
                            | {
                                "shots": count,
                                "trial": best["trial"],
                                "sampling_seed": best["sampling_seed"],
                                "energy": best["best_sampled_energy"],
                                "reference": reference,
                                "bitstrings": best["best_bitstrings"],
                            }
                        )
        grid = np.linspace(
            min(levels[0] for _, levels, _ in distributions),
            max(levels[-1] for _, levels, _ in distributions),
            500,
        )
        for label, levels, cdf in distributions:
            indices = np.searchsorted(levels, grid, side="right")
            cdf_curves[label].append(np.r_[0, cdf][indices])

    state_groups, shot_groups = {}, {}
    for row in state_rows:
        state_groups.setdefault((row["depth"], row["optimiser"]), []).append(row)
    for row in shot_rows:
        shot_groups.setdefault((row["depth"], row["optimiser"], row["shots"]), []).append(row)
    state_summary = [
        {"depth": depth, "optimiser": label, "metric": metric}
        | summarise([row[metric] for row in rows])
        for (depth, label), rows in state_groups.items()
        for metric in (
            "exact_expected_energy",
            "single_shot_hit_probability",
            "single_shot_threshold_probability",
        )
    ]
    baseline = {(row["instance_seed"], row["shots"]): row for row in shot_rows if row["depth"] == 0}
    shot_summary = []
    for (depth, label, count), rows in shot_groups.items():
        for metric in (
            "mean_sampled_minimum",
            "exact_mean_sample_minimum",
            "rms_sampled_mean_error",
            "predicted_sampled_mean_se",
            "analytical_hit_rate",
            "empirical_hit_rate",
        ):
            values = [row[metric] for row in rows]
            identifiers = {"depth": depth, "optimiser": label, "shots": count, "metric": metric}
            shot_summary.append(identifiers | summarise(values))
            if depth and metric in ("analytical_hit_rate", "exact_mean_sample_minimum"):
                differences = [
                    row[metric] - baseline[row["instance_seed"], count][metric] for row in rows
                ]
                shot_summary.append(
                    identifiers | {"metric": f"{metric}_minus_uniform"} | summarise(differences)
                )
    _write_table(output, "states.csv", state_rows)
    _write_table(output, "state_summary.csv", state_summary)
    _write_table(output, "measurement_requirements.csv", _measurement_requirements(state_groups))
    _write_table(output, "shots_by_state.csv", shot_rows)
    _write_table(output, "shot_summary.csv", shot_summary)
    if len(depths) > 1:
        _write_table(
            output,
            "paired_sampling_depths.csv",
            _paired_depths(shot_groups, depths, methods, shots),
        )
    if len(shots) > 1:
        scaling = _sampling_scaling(shot_rows)
        if scaling:
            _write_table(output, "sampling_error_scaling.csv", scaling)
    write_json(output / "new_lows.json", new_lows)
    _figures(output, shot_summary, depths, methods, sorted(shots), grid, cdf_curves)
    count_new = sum(r["trials"] for r in shot_rows if r["source"] == "new")
    count_old = sum(r["trials"] for r in shot_rows if r["source"] == "archive")
    count_prior = sum(r["trials"] for r in shot_rows if r["source"] == "prior_analysis")
    print(
        f"Analysed {len(state_rows)} states, {count_new:,} new trials, {count_old:,} original trials "
        f"and {count_prior:,} previously analysed trials"
    )
    print(f"Saved tables and figures in {output}")
    return 0


def _measurement_requirements(state_groups):
    rows = []
    for (depth, optimiser), states in state_groups.items():
        for target in TARGETS:
            key = f"shots_for_{round(100 * target)}pct"
            data = np.asarray([row[key] for row in states if row[key] is not None])
            bounds = (None, None)
            if len(data) > 1:
                resampled_medians = np.median(data[_bootstrap_indices(len(data))], axis=1)
                bounds = np.percentile(resampled_medians, [2.5, 97.5]).tolist()
            rows.append(
                {
                    "depth": depth,
                    "optimiser": optimiser,
                    "target_probability": target,
                    "instances": len(states),
                    "instances_reaching_target": len(data),
                    "median_shots": float(np.median(data)) if len(data) else None,
                    "minimum_shots": int(data.min()) if len(data) else None,
                    "maximum_shots": int(data.max()) if len(data) else None,
                    "median_ci_low": bounds[0],
                    "median_ci_high": bounds[1],
                }
            )
    return rows


def _paired_depths(shot_groups, depths, methods, shots):
    paired = []
    for shallower, deeper in pairwise(depths):
        for method in methods:
            for count in sorted(shots):
                optimiser = METHODS[method]
                old = {r["instance_seed"]: r for r in shot_groups[shallower, optimiser, count]}
                new = shot_groups[deeper, optimiser, count]
                for metric in ("analytical_hit_rate", "exact_mean_sample_minimum"):
                    delta = [r[metric] - old[r["instance_seed"]][metric] for r in new]
                    paired.append(
                        {
                            "shallower_depth": shallower,
                            "deeper_depth": deeper,
                            "optimiser": optimiser,
                            "shots": count,
                            "metric": metric,
                        }
                        | summarise(delta)
                    )
    return paired


def _sampling_scaling(shot_rows):
    per_state, slopes = {}, {}
    for row in shot_rows:
        per_state.setdefault((row["depth"], row["optimiser"], row["instance_seed"]), []).append(row)
    for (depth, optimiser, _), rows in per_state.items():
        x = np.asarray([r["shots"] for r in rows])
        y = np.asarray([r["rms_sampled_mean_error"] for r in rows])
        if np.all(y > 0):
            slope = float(np.polyfit(np.log(x), np.log(y), 1)[0])
            slopes.setdefault((depth, optimiser), []).append(slope)
    return [
        {"depth": p, "optimiser": label, "theoretical_slope": -0.5} | summarise(values)
        for (p, label), values in slopes.items()
    ]


def _figures(output, summary, depths, methods, shots, grid, cdf_curves):
    for name, ylabel, metric, comparison in (
        (
            "C_lowest_energy_vs_shots",
            "Mean lowest sampled energy / $J$",
            "mean_sampled_minimum",
            None,
        ),
        (
            "D_empirical_reference_hit",
            "Probability of reaching the reference",
            "analytical_hit_rate",
            "empirical_hit_rate",
        ),
        (
            "F_sampled_mean_error",
            "RMS sampled mean error / $J$",
            "rms_sampled_mean_error",
            "predicted_sampled_mean_se",
        ),
    ):
        columns = 2 if len(depths) == 10 else min(3, len(depths))
        rows = (len(depths) + columns - 1) // columns
        figure = Figure(figsize=(4.2 * columns, 2.7 * rows + 0.8), layout="constrained")
        axes = figure.subplots(rows, columns, sharex=True, sharey=True, squeeze=False).ravel()
        for ax in axes[len(depths) :]:
            ax.set_visible(False)
        for ax, depth in zip(axes[: len(depths)], depths, strict=True):
            for p, label, colour in [(0, "Uniform", "#444444")] + [
                (depth, METHODS[m], COLOURS[m]) for m in methods
            ]:
                rows = sorted(
                    (
                        r
                        for r in summary
                        if (r["depth"], r["optimiser"], r["metric"]) == (p, label, metric)
                    ),
                    key=lambda r: r["shots"],
                )
                ax.plot(shots, [r["mean"] for r in rows], color=colour, label=label)
                lo = np.array([r["ci_low"] for r in rows], dtype=float)
                hi = np.array([r["ci_high"] for r in rows], dtype=float)
                ax.fill_between(shots, lo, hi, color=colour, alpha=0.13)
                if comparison:
                    points = sorted(
                        (
                            r
                            for r in summary
                            if (r["depth"], r["optimiser"], r["metric"]) == (p, label, comparison)
                        ),
                        key=lambda r: r["shots"],
                    )
                    if comparison == "empirical_hit_rate":
                        ax.scatter(
                            shots,
                            [r["mean"] for r in points],
                            facecolors="none",
                            edgecolors=colour,
                            s=19,
                        )
                    else:
                        ax.plot(shots, [r["mean"] for r in points], linestyle="--", color=colour)
            ax.set(title=f"Depth {depth}", xscale="log")
            ax.grid(alpha=0.23)
            if comparison == "empirical_hit_rate":
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            if comparison == "predicted_sampled_mean_se":
                ax.set_yscale("log")
        figure.supylabel(ylabel)
        for ax in axes[len(depths) - columns : len(depths)]:
            ax.tick_params(labelbottom=True)
            ax.set_xlabel("Measurement shots")
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(
            handles,
            labels,
            loc="outside lower center",
            ncols=len(labels),
            frameon=False,
            fontsize="small",
        )
        note = {
            "empirical_hit_rate": " · Open markers show recorded trials",
            "predicted_sampled_mean_se": " · Dashed lines show the exact variance prediction",
        }.get(comparison, "")
        figure.suptitle("Bands show 95% instance-bootstrap intervals" + note, fontsize=10)
        for extension in ("pdf", "png"):
            save_figure(figure, output / f"{name}.{extension}")

    groups = [depths[i : i + 5] for i in range(0, len(depths), 5)]
    figure = Figure(figsize=(3.6 * len(methods), 5.4 * len(groups)), layout="constrained")
    panels = figure.subfigures(len(groups), 1, squeeze=False).ravel()
    for panel, group in zip(panels, groups, strict=True):
        if len(groups) > 1:
            panel.suptitle(f"Depths {group[0]}\N{EN DASH}{group[-1]}", fontsize=12, weight="bold")
        _energy_panel(panel, group, methods, grid, cdf_curves)
    for extension in ("pdf", "png"):
        save_figure(figure, output / f"E_energy_cdf.{extension}")


def _energy_panel(figure, depths, methods, grid, cdf_curves):
    density_axes, cdf_axes = figure.subplots(
        2, len(methods), sharex=True, sharey="row", squeeze=False
    )
    bin_edges = np.r_[grid[0], grid[9::10]]
    depth_colours = dict(
        zip(depths, colormaps["viridis"](np.linspace(0.06, 0.84, len(depths))), strict=True)
    )
    for (density, cumulative), method in zip(
        zip(density_axes, cdf_axes, strict=True), methods, strict=True
    ):
        for key, label, colour in [((0, "Uniform"), "Uniform", "#444444")] + [
            ((depth, METHODS[method]), f"Depth {depth}", depth_colours[depth]) for depth in depths
        ]:
            curve = np.mean(cdf_curves[key], axis=0)
            density.stairs(np.diff(np.r_[0, curve[9::10]]), bin_edges, color=colour, label=label)
            cumulative.plot(grid, curve, color=colour, label=label)
        density.set_title(METHODS[method])
        cumulative.set_xlabel("Energy / $J$")
        for ax in (density, cumulative):
            ax.grid(alpha=0.23)
    density_axes[0].set_ylabel("Mean probability per energy bin")
    cdf_axes[0].set_ylabel("Mean cumulative probability")
    for ax in (density_axes[0], cdf_axes[0]):
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    handles, labels = density_axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=len(labels), frameon=False)
