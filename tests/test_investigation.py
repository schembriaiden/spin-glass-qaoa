"""Regression tests for the revised experimental protocol."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from spin_glass_qaoa import investigation
from spin_glass_qaoa.backends import IdealSimulator
from spin_glass_qaoa.cli import main
from spin_glass_qaoa.experiment import run_experiment
from spin_glass_qaoa.instances import sherrington_kirkpatrick
from spin_glass_qaoa.ising import indices_to_spins
from spin_glass_qaoa.optimizers import OptimiserSettings
from spin_glass_qaoa.qaoa import QAOACircuit
from spin_glass_qaoa.sampling import sample_trials


def test_sk_statevector_normalisation_energy_and_identity_layer():
    model = sherrington_kirkpatrick(4, seed=11)
    assert IdealSimulator(QAOACircuit(model, 0)).expectation(()) == pytest.approx(0, abs=1e-14)
    simulator = IdealSimulator(QAOACircuit(model, 1))
    angles = (0.32, -0.15)
    state = simulator.statevector(angles)
    deeper = IdealSimulator(QAOACircuit(model, 2)).statevector((*angles, 0, 0))
    assert state.equiv(deeper, atol=1e-12)
    probabilities = state.probabilities()
    assert probabilities.sum() == pytest.approx(1)
    diagonal = model.energies(indices_to_spins(np.arange(16), 4))
    assert simulator.expectation(angles) == pytest.approx(probabilities @ diagonal)
    assert simulator.ansatz.circuit.count_ops()["rzz"] == 6


def test_sampling_is_reproducible_at_fixed_angles():
    model = sherrington_kirkpatrick(4, seed=0)
    settings = OptimiserSettings(starts=1, max_evaluations=12)
    _, short = run_experiment(model, 1, settings, shots=8)
    _, long = run_experiment(model, 1, settings, shots=32)
    assert short["expected_energy"] == long["expected_energy"]
    assert short["starts"][0]["parameters"] == long["starts"][0]["parameters"]
    probabilities, energies = np.array([0.75, 0.25]), np.array([-1.0, 2.0])
    kwargs = dict(spins=1, shot_counts=[5, 20], repetitions=2, seed_parts=[42], energy_threshold=0)
    trials = list(sample_trials(probabilities, energies, **kwargs))
    assert trials == list(sample_trials(probabilities, energies, **kwargs))
    assert len({metrics["sampling_seed"] for metrics, _, _ in trials}) == 4
    for metrics, indices, counts in trials:
        assert sum(counts) == metrics["shots"]
        assert metrics["mean_sampled_energy"] == pytest.approx(
            energies[indices] @ counts / sum(counts)
        )
        assert metrics["best_sampled_energy"] == energies[indices].min()
        assert metrics["exact_expected_energy"] == pytest.approx(-0.25)
        assert metrics["unique_configurations"] == len(indices)


def _settings(output: Path) -> list[str]:
    return [
        "investigate",
        "--spins",
        "3",
        "--depths",
        "1",
        "2",
        "3",
        "--instance-seeds",
        "0",
        "1",
        "--starts",
        "2",
        "--max-evaluations",
        "9",
        "--output-dir",
        str(output),
    ]


def test_investigation_resume_reuse_and_analysis(tmp_path, monkeypatch):
    original = tmp_path / "source"
    copy = tmp_path / "copy"
    assert main(_settings(original)) == 0
    files = sorted((original / "runs").glob("*.json"))
    assert len(files) == 18
    first = json.loads(files[0].read_text())
    for start in first["starts"]:
        assert len(start["history"]) == start["evaluations"] <= 9
        assert start["initial_energy"] == start["history"][0]["energy"]
        assert start["final_parameters"] is not None
        assert start["final_energy"] is not None
        assert start["energy"] == min(row["energy"] for row in start["history"])

    # Historical records keep the best point and the history, with final fields absent.
    for path in files:
        record = json.loads(path.read_text())
        for start in record["starts"]:
            for key in ("final_parameters", "final_energy", "initial_energy", "status"):
                del start[key]
        path.write_text(json.dumps(record))

    def unexpected(*args, **kwargs):
        pytest.fail("a completed case was simulated again")

    monkeypatch.setattr(investigation, "optimise_circuit", unexpected)
    commands = [*_settings(copy), "--reuse", str(original), "--require-reuse-depths", "1", "2", "3"]
    assert main(commands) == 0
    assert main([*commands, "--resume"]) == 0
    assert all("reused_from" in json.loads(p.read_text()) for p in (copy / "runs").glob("*.json"))
    rejected = tmp_path / "missing"
    with pytest.raises(SystemExit, match="2"):
        main([*_settings(rejected), "--require-reuse-depths", "2"])
    assert not rejected.exists()

    output = tmp_path / "analysis"
    assert (
        main(
            [
                "analyse",
                str(copy),
                "--output-dir",
                str(output),
                "--shots",
                "5",
                "20",
                "--repetitions",
                "2",
            ]
        )
        == 0
    )
    assert len(list(output.glob("*.pdf"))) == len(list(output.glob("*.png"))) == 8
    with (output / "starts.csv").open(newline="") as stream:
        starts = list(csv.DictReader(stream))
    assert len(starts) == 36 and all(row["final_energy"] == "" for row in starts)
    with gzip.open(output / "sampling_trials.jsonl.gz", "rt") as stream:
        trials = [json.loads(line) for line in stream]
    assert len(trials) == 72
    assert all(sum(count for _, count in row["counts"]) == row["shots"] for row in trials)
    assert len({row["sampling_seed"] for row in trials}) == 72
