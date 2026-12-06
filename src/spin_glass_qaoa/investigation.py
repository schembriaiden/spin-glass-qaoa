"""Run and resume the paired depth and optimiser investigation."""

import json
from dataclasses import asdict, replace
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from statistics import median
from time import perf_counter

from .backends import MAX_SIMULATION_SPINS, IdealSimulator
from .experiment import optimise_circuit, software_versions
from .instances import sherrington_kirkpatrick
from .ising import IsingModel
from .optimizers import METHODS, OptimiserSettings, random_starts
from .qaoa import QAOACircuit


def _jsonable(value: object) -> object:
    return json.loads(json.dumps(value, allow_nan=False))


def write_json(path: Path, payload: object) -> None:
    """Publish a complete checkpoint with an atomic rename."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def case_name(seed: int, depth: int, method: str) -> str:
    return f"seed-{seed}-p{depth}-{method}.json"


def load_investigation(root: Path):
    """Read the complete matched case grid and check its saved Hamiltonians."""
    manifest = read_json(root / "manifest.json")
    if manifest.get("schema") != 1 or manifest.get("model") != "SK":
        raise ValueError("the directory must contain a supported SK investigation manifest")
    seeds, depths, methods = [manifest[key] for key in ("instance_seeds", "depths", "methods")]
    depths = sorted(depths)
    instances = {
        row["seed"]: IsingModel.from_dict(row) for row in read_json(root / "instances.json")
    }
    records = {}
    for seed in seeds:
        for depth in depths:
            for method in methods:
                key = (seed, depth, method)
                path = root / "runs" / case_name(*key)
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
    return manifest, seeds, depths, methods, instances, records


def _compatible(record: dict, simulator: IdealSimulator, settings: OptimiserSettings) -> bool:
    ansatz = simulator.ansatz
    if (
        record.get("instance") != ansatz.model.to_dict()
        or record.get("depth") != ansatz.depth
        or record.get("backend") != "qiskit.quantum_info.Statevector (CPU)"
        or record.get("initialisation") != "random"
        or record.get("optimiser_settings") != _jsonable(asdict(settings))
        or record.get("optimiser") != METHODS[settings.method]
    ):
        return False

    starts = record.get("starts", [])
    if len(starts) != settings.starts:
        return False
    expected = random_starts(settings, ansatz.depth, settings.starts)
    for start, (seed, parameters) in zip(starts, expected, strict=True):
        history = start.get("history", [])
        if (
            start.get("seed") != seed
            or start.get("initial_parameters") != list(parameters)
            or not 1 <= len(history) == start.get("evaluations", 0) <= settings.max_evaluations
            or any(step.get("energy") is None for step in history)
            or history[0]["parameters"] != list(parameters)
        ):
            return False
        best = min(history, key=lambda step: step["energy"])
        if (start.get("energy"), start.get("parameters")) != (best["energy"], best["parameters"]):
            return False
    chosen = min(range(len(starts)), key=lambda index: starts[index]["energy"])
    return (
        record.get("best_start") == chosen
        and record.get("expected_energy") == starts[chosen]["energy"]
    )


def _archive_candidates(root: Path, seed: int, depth: int, method: str):
    for directory in (root, root / "runs"):
        for name in (
            case_name(seed, depth, method),
            f"seed-{seed}-p{depth}-{method}-wide.json",
            f"seed-{seed}-{method}.json",
        ):
            path = directory / name
            if path.is_file():
                yield path


def _find_archive(archives, simulator: IdealSimulator, settings: OptimiserSettings) -> dict | None:
    model, depth = simulator.ansatz.model, simulator.ansatz.depth
    for archive in archives:
        for candidate in _archive_candidates(archive, model.seed, depth, settings.method):
            saved = read_json(candidate)
            if _compatible(saved, simulator, settings):
                return saved | {"reused_from": str(candidate.resolve())}
    return None


def run_investigation(
    output: Path,
    *,
    spins: int,
    seeds: list[int],
    depths: list[int],
    settings: OptimiserSettings,
    archives: list[Path],
    resume: bool,
    require_reuse_depths: list[int],
) -> int:
    if not 2 <= spins <= MAX_SIMULATION_SPINS:
        raise ValueError(f"number of spins must be from 2 to {MAX_SIMULATION_SPINS}")
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("provide distinct non-negative instance seeds")
    if not depths or len(set(depths)) != len(depths) or min(depths) < 1:
        raise ValueError("provide distinct positive QAOA depths")
    if not set(require_reuse_depths) <= set(depths):
        raise ValueError("required archive depths must occur in the investigation")
    for archive in archives:
        if not archive.is_dir():
            raise ValueError(f"archive directory does not exist: {archive}")
    models = [sherrington_kirkpatrick(spins, seed=seed) for seed in seeds]
    configuration = {
        "schema": 1,
        "model": "SK",
        "spins": spins,
        "instance_seeds": seeds,
        "depths": depths,
        "methods": list(METHODS),
        "initialisation": "random",
        "optimiser_settings": asdict(settings),
        "evaluation": "ideal CPU statevector expectation",
        "objective_protocol": "sk-statevector-scipy-v1",
        "software_versions": software_versions(),
    }
    if require_reuse_depths:
        configuration["require_reuse_depths"] = sorted(set(require_reuse_depths))
    configuration = _jsonable(configuration)
    if not resume and require_reuse_depths:
        # Check the whole required archive before running an unrelated depth.
        for model in models:
            for depth in sorted(set(require_reuse_depths)):
                simulator = IdealSimulator(QAOACircuit(model, depth))
                for method in METHODS:
                    if _find_archive(archives, simulator, replace(settings, method=method)) is None:
                        raise ValueError(
                            f"required compatible archive missing: {case_name(model.seed, depth, method)}"
                        )
    if not resume:
        output.mkdir(parents=True)
    with (output / ".lock").open("a") as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"another investigation is writing to {output}") from exc
        manifest = output / "manifest.json"
        if resume:
            if read_json(manifest) != configuration:
                raise ValueError("resume settings or software versions differ from the manifest")
            if read_json(output / "instances.json") != [model.to_dict() for model in models]:
                raise ValueError("resume Hamiltonians differ from the saved instances")
        else:
            write_json(output / "instances.json", [model.to_dict() for model in models])
            (output / "runs").mkdir()
            write_json(manifest, configuration)

        cases = len(models) * len(depths) * len(METHODS)
        completed = 0
        for model in models:
            for depth in depths:
                simulator = IdealSimulator(QAOACircuit(model, depth))
                for method in METHODS:
                    method_settings = replace(settings, method=method)
                    filename = case_name(model.seed, depth, method)
                    path = output / "runs" / filename
                    if path.exists():
                        if not _compatible(read_json(path), simulator, method_settings):
                            raise ValueError(f"incompatible or incomplete checkpoint: {path}")
                        completed += 1
                        continue

                    record = _find_archive(archives, simulator, method_settings)

                    if record is None:
                        if depth in require_reuse_depths:
                            raise ValueError(f"required compatible archive missing: {filename}")
                        if archives:
                            print(f"No compatible archive record for {filename}", flush=True)
                        record = optimise_circuit(simulator, method_settings)
                        if not _compatible(_jsonable(record), simulator, method_settings):
                            failed = output / f"failed-{filename}"
                            write_json(failed, record)
                            raise ValueError(
                                f"unusable objective evaluation; diagnostics saved in {failed}"
                            )
                    write_json(path, record)
                    completed += 1
                    provenance = "reused" if "reused_from" in record else "simulated"
                    print(f"[{completed}/{cases}] {filename} · {provenance}", flush=True)
    print(f"Saved {completed} matched cases in {output}")
    return 0


def benchmark(spins: list[int], depths: list[int], *, seed: int, repeats: int) -> int:
    if repeats < 1 or min(depths) < 1 or min(spins) < 2 or max(spins) > MAX_SIMULATION_SPINS:
        raise ValueError(
            "benchmark requires valid spin counts, positive depths and positive repeats"
        )
    for n in spins:
        model = sherrington_kirkpatrick(n, seed=seed)
        for depth in depths:
            simulator = IdealSimulator(QAOACircuit(model, depth))
            _, angles = next(iter(random_starts(OptimiserSettings(), depth, 1)))
            simulator.expectation(angles)
            seconds = []
            for _ in range(repeats):
                started = perf_counter()
                simulator.expectation(angles)
                seconds.append(perf_counter() - started)
            print(f"N={n}, p={depth}, median {median(seconds):.6g} s per evaluation", flush=True)
    return 0
