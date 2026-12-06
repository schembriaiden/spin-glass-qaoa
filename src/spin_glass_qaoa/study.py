"""Compare angle optimisers on the same small set of QAOA instances."""

import csv
import json
import sys
from dataclasses import replace
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from .experiment import run_experiment
from .instances import sherrington_kirkpatrick
from .optimizers import METHODS, OptimiserSettings
from .output import create_output_directory
from .plotting import save_figure, study_figure
from .progress import EvaluationProgress, format_duration


def run_study(
    spins: int,
    seeds: list[int],
    depth: int,
    settings: OptimiserSettings,
    output_dir: Path | None,
) -> int:
    """Run each method from the same angles with a shared budget on each instance."""
    started = perf_counter()
    if depth < 1:
        raise ValueError("the optimiser study requires depth p ≥ 1")
    if len(set(seeds)) != len(seeds) or not seeds or min(seeds) < 0:
        raise ValueError("provide distinct non-negative instance seeds")
    models = [sherrington_kirkpatrick(spins, seed=seed) for seed in seeds]

    output_dir = create_output_directory(
        f"sk-optimiser-study-{spins}-spins-depth-{depth}", output_dir
    )
    print(f"Saving optimiser study in {output_dir}", flush=True)

    methods = list(METHODS.values())
    (output_dir / "instances.json").write_text(
        json.dumps([model.to_dict() for model in models], indent=2) + "\n", encoding="utf-8"
    )
    by_seed = []
    records = []
    fields = (
        "instance_seed",
        "optimiser",
        "expected_energy",
        "evaluations",
        "optimisation_seconds",
        "converged_starts",
    )
    progress = EvaluationProgress(
        len(models) * len(methods) * settings.starts, settings.max_evaluations, label="Study"
    )
    with progress, (output_dir / "optimisers.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        for model in models:
            energies = []
            for method, name in METHODS.items():
                progress.label = f"Seed {model.seed} · {name}"
                if not progress.terminal:
                    print(f"Instance seed {model.seed} · {name}", flush=True)
                _, result = run_experiment(
                    model,
                    depth,
                    replace(settings, method=method),
                    include_history=True,
                    progress=progress.update,
                )
                (output_dir / f"seed-{model.seed}-{method}.json").write_text(
                    json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )
                starts = result["starts"]
                energy = result.get("expected_energy")
                record = {
                    "instance_seed": model.seed,
                    "optimiser": name,
                    "expected_energy": energy,
                    "evaluations": sum(start["evaluations"] for start in starts),
                    "optimisation_seconds": sum(start["seconds"] for start in starts),
                    "converged_starts": sum(start["success"] for start in starts),
                }
                writer.writerow(record)
                file.flush()
                records.append(record)
                energies.append(energy)
            by_seed.append(energies)

    title = f"{spins}-spin SK instances · QAOA depth {depth}"
    print("Saving study figures…", file=sys.stderr, flush=True)
    for suffix in ("png", "pdf"):
        save_figure(
            study_figure(methods, by_seed, title=title), output_dir / f"optimisers.{suffix}"
        )
    complete_seeds = {
        seed for seed, energies in zip(seeds, by_seed, strict=True) if None not in energies
    }
    lines = [
        title,
        f"Paired instances        {len(complete_seeds)}/{len(seeds)}",
        f"Budget per method       {settings.starts} starts, "
        f"{settings.max_evaluations} evaluations each",
    ]
    if complete_seeds:
        for name in methods:
            matched = [
                record
                for record in records
                if record["optimiser"] == name and record["instance_seed"] in complete_seeds
            ]
            energy = mean(record["expected_energy"] for record in matched)
            calls = median(record["evaluations"] for record in matched)
            lines.append(f"{name:<16} mean energy {energy:.6g} J, median {calls:g} evaluations")
    lines.append(f"Total runtime           {format_duration(perf_counter() - started)}")
    summary = "\n".join(lines) + "\n"
    (output_dir / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary, end="")
    return int(len(complete_seeds) != len(seeds))
