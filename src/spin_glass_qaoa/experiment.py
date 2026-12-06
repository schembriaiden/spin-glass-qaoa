"""Run QAOA and report its expected energy and optional ideal measurements."""

from collections.abc import Iterable
from dataclasses import asdict
from importlib.metadata import version
from platform import python_version

from numpy.typing import ArrayLike

from .backends import IdealSimulator, sample_counts
from .ising import IsingModel
from .metrics import measured_energies
from .optimizers import (
    METHODS,
    Initialisation,
    OptimiserSettings,
    ProgressUpdate,
    best_run,
    optimise,
)
from .qaoa import QAOACircuit


def run_experiment(
    model: IsingModel,
    depth: int,
    settings: OptimiserSettings,
    *,
    shots: int | None = None,
    measurement_seed: int = 43,
    include_history: bool = False,
    initialisation: Initialisation = "random",
    progress: ProgressUpdate | None = None,
) -> tuple[QAOACircuit, dict]:
    """Tune the circuit angles and evaluate the final circuit's measurements."""
    ansatz = QAOACircuit(model, depth)
    simulator = IdealSimulator(ansatz)
    return ansatz, optimise_circuit(
        simulator,
        settings,
        shots=shots,
        measurement_seed=measurement_seed,
        include_history=include_history,
        initialisation=initialisation,
        progress=progress,
    )


def software_versions() -> dict[str, str]:
    return {"python": python_version()} | {
        package: version(package) for package in ("qiskit", "numpy", "scipy", "matplotlib")
    }


def optimise_circuit(
    simulator: IdealSimulator,
    settings: OptimiserSettings,
    *,
    shots: int | None = None,
    measurement_seed: int = 43,
    include_history: bool = True,
    initialisation: Initialisation = "random",
    initial_points: Iterable[ArrayLike] = (),
    progress: ProgressUpdate | None = None,
) -> dict:
    """Optimise angles while reusing the constructed circuit and observable."""
    ansatz = simulator.ansatz
    model = ansatz.model
    starts = optimise(
        simulator,
        settings,
        initialisation=initialisation,
        initial_points=initial_points,
        progress=progress,
    )
    best = best_run(starts)

    start_records = []
    for start in starts:
        record = asdict(start)
        record["evaluations"] = start.evaluations
        if not include_history:
            del record["history"]
            record["objective_energies"] = [step.energy for step in start.history]
        start_records.append(record)

    result = {
        "instance": model.to_dict(),
        "backend": "qiskit.quantum_info.Statevector (CPU)",
        "depth": ansatz.depth,
        "parameters_per_circuit": ansatz.n_parameters,
        "logical_gate_counts": dict(ansatz.circuit.count_ops()),
        "software_versions": software_versions(),
        "optimiser": METHODS[settings.method],
        "optimiser_settings": asdict(settings),
        "initialisation": initialisation,
        "starts": start_records,
    }
    if best is not None:
        result["best_start"] = starts.index(best)
        result["expected_energy"] = best.energy

        if shots is not None:
            probabilities = simulator.probabilities(best.parameters)
            counts = sample_counts(probabilities, model.n, shots, seed=measurement_seed)
            result["sampling"] = {
                "shots": shots,
                "seed": measurement_seed,
                "counts": counts,
                **measured_energies(model, counts),
            }

    return result
