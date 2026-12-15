"""Regression tests for the revised experimental protocol."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from spin_glass_qaoa import investigation, low_energy
from spin_glass_qaoa.backends import IdealSimulator
from spin_glass_qaoa.budgets import _paired_optimisers, running_best_at_budgets
from spin_glass_qaoa.cli import main
from spin_glass_qaoa.experiment import run_experiment
from spin_glass_qaoa.instances import sherrington_kirkpatrick
from spin_glass_qaoa.ising import indices_to_spins
from spin_glass_qaoa.low_energy import expected_minimum, hit_probability, target_shots
from spin_glass_qaoa.optimizers import OptimiserSettings
from spin_glass_qaoa.qaoa import QAOACircuit
from spin_glass_qaoa.sampling import sample_trials


@pytest.mark.parametrize("depth", [1, 4, 5, 10])
def test_sk_statevector_normalisation_energy_and_identity_layer(depth):
    model = sherrington_kirkpatrick(4, seed=11)
    uniform = IdealSimulator(QAOACircuit(model, 0))
    assert uniform.expectation(()) == pytest.approx(0, abs=1e-14)
    np.testing.assert_allclose(uniform.probabilities(()), np.full(16, 1 / 16))
    simulator = IdealSimulator(QAOACircuit(model, depth))
    angles = tuple(np.linspace(-0.2, 0.4, 2 * depth))
    state = simulator.statevector(angles)
    deeper = IdealSimulator(QAOACircuit(model, depth + 1)).statevector((*angles, 0, 0))
    assert state.equiv(deeper, atol=1e-12)
    probabilities = state.probabilities()
    assert probabilities.sum() == pytest.approx(1)
    diagonal = model.energies(indices_to_spins(np.arange(16), 4))
    np.testing.assert_allclose(diagonal, diagonal[::-1], atol=1e-14)
    np.testing.assert_allclose(probabilities, probabilities[::-1], atol=1e-14)

    # Apply the diagonal cost phase and analytic X rotations in basis-index order.
    indices = np.arange(16)
    expected = np.full(16, 0.25, dtype=complex)
    for gamma, beta in np.reshape(angles, (depth, 2)):
        expected *= np.exp(-1j * gamma * diagonal)
        for qubit in range(model.n):
            expected = (
                np.cos(beta) * expected - 1j * np.sin(beta) * expected[indices ^ (1 << qubit)]
            )
    np.testing.assert_allclose(state.data, expected, atol=1e-12, rtol=0)
    assert simulator.expectation(angles) == pytest.approx(probabilities @ diagonal)
    assert simulator.ansatz.circuit.count_ops()["rzz"] == 6 * depth


def test_running_best_at_intermediate_and_later_budgets():
    np.testing.assert_array_equal(
        running_best_at_budgets([1, 2, -2, -1], [1, 2, 3, 10]), [1, 1, -2, -2]
    )


def test_budget_differences_pair_the_same_instances():
    cases = [
        (0, 300, "COBYLA", -1),
        (0, 300, "Powell", -2),
        (1, 300, "COBYLA", -4),
        (1, 300, "Powell", -2),
        (1, 1000, "Powell", -5),
        (0, 1000, "COBYLA", -4),
        (1, 1000, "COBYLA", -6),
        (0, 1000, "Powell", -6),
    ]
    rows = [
        {
            "instance_seed": seed,
            "depth": 3,
            "budget": budget,
            "optimiser": method,
            "mean_of_starts": energy,
            "best_of_starts": energy,
        }
        for seed, budget, method, energy in cases
    ]
    paired = _paired_optimisers(rows, [0, 1], [3], ["cobyla", "powell"], [300, 1000], 300)
    final = [r for r in paired if r["budget"] == 1000 and r["aggregation"] == "best_of_starts"]
    assert {row["metric"]: row["mean"] for row in final} == {
        "energy_b_minus_a": -0.5,
        "change_in_b_minus_a_from_original_cap": -1.0,
    }
    assert all(row["n"] == 2 for row in paired)


def test_measurement_predictions_match_reproducible_trials():
    weights = np.array([0.25, 0.75])
    energies = np.array([-2.0, 1.0])
    rows = [
        r
        for r, _, _ in sample_trials(
            weights,
            energies,
            spins=1,
            shot_counts=[5],
            repetitions=3000,
            seed_parts=[42],
            energy_threshold=-2.0,
        )
    ]
    assert hit_probability(0, 1000) == 0
    assert hit_probability(1, 1) == 1
    assert target_shots(0, 0.95) is None
    assert target_shots(1, 0.95) == 1
    minimum = target_shots(0.25, 0.95)
    assert hit_probability(0.25, minimum) >= 0.95 > hit_probability(0.25, minimum - 1)
    assert np.mean([r["best_sampled_energy"] <= -2 for r in rows]) == pytest.approx(
        hit_probability(0.25, 5), abs=0.025
    )
    assert np.mean([r["best_sampled_energy"] for r in rows]) == pytest.approx(
        expected_minimum(energies, weights.cumsum(), 5), abs=0.075
    )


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
    monkeypatch.setattr(investigation, "IdealSimulator", unexpected)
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

    extension = tmp_path / "low-energy"
    assert (
        main(
            [
                "analyse-low-energy",
                str(copy),
                str(output),
                "--output-dir",
                str(extension),
                "--shots",
                "1",
                "5",
                "--repetitions",
                "3",
            ]
        )
        == 0
    )
    references = json.loads((extension / "empirical_references.json").read_text())
    for seed, reference in references.items():
        assert reference["energy"] == min(
            trial["best_sampled_energy"] for trial in trials if trial["instance_seed"] == int(seed)
        )
    with (extension / "shots_by_state.csv").open(newline="") as stream:
        shot_rows = list(csv.DictReader(stream))
    assert len(shot_rows) == 40
    for row in shot_rows:
        expected_source = "archive" if row["depth"] != "0" and row["shots"] == "5" else "new"
        assert row["source"] == expected_source
    with (extension / "states.csv").open(newline="") as stream:
        uniform = [r for r in csv.DictReader(stream) if r["depth"] == "0"]
    assert len(uniform) == 2
    assert all(float(row["exact_expected_energy"]) == pytest.approx(0) for row in uniform)

    # The completed groups are retained without producing any replacement draws.
    sample = low_energy.sample_trials

    def no_resampling(*args, **kwargs):
        assert not kwargs["shot_counts"]
        return sample(*args, **kwargs)

    monkeypatch.setattr(low_energy, "sample_trials", no_resampling)
    monkeypatch.setattr(low_energy, "_figures", lambda *args: None)
    reused = tmp_path / "low-energy-reused"
    assert (
        main(
            [
                "analyse-low-energy",
                str(copy),
                str(output),
                "--output-dir",
                str(reused),
                "--shots",
                "1",
                "5",
                "--repetitions",
                "3",
                "--reuse-sampling",
                str(extension),
            ]
        )
        == 0
    )
    assert (reused / "shot_summary.csv").read_bytes() == (
        extension / "shot_summary.csv"
    ).read_bytes()
    assert (reused / "empirical_references.json").read_bytes() == (
        extension / "empirical_references.json"
    ).read_bytes()


def test_load_matched_depths_without_building_circuits(tmp_path, monkeypatch):
    folder = tmp_path / "study"
    args = _settings(folder)
    args[args.index("--depths") + 1 : args.index("--instance-seeds")] = ["1", "10"]
    assert main(args) == 0

    def unexpected(*args, **kwargs):
        pytest.fail("reading checkpoints should not construct circuits")

    monkeypatch.setattr(investigation, "QAOACircuit", unexpected)
    manifest, seeds, depths, methods, _, cases = investigation.load_investigation(folder)
    assert depths == manifest["depths"] == [1, 10]
    assert set(cases) == {(s, p, m) for s in seeds for p in depths for m in methods}
    path = folder / "runs" / "seed-0-p10-cobyla.json"
    record = json.loads(path.read_text())
    record["starts"][0]["history"].pop()
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match=path.name):
        investigation.load_investigation(folder)


def test_sampling_reuses_original_depth_subset(tmp_path, monkeypatch):
    base, study = tmp_path / "original", tmp_path / "study"
    assert main(_settings(base)) == 0
    args = _settings(study)
    args[args.index("--instance-seeds") : args.index("--instance-seeds")] = ["4", "5"]
    assert main([*args, "--reuse", str(base), "--require-reuse-depths", "1", "2", "3"]) == 0
    analysis = tmp_path / "analysis"
    monkeypatch.setattr(low_energy, "_figures", lambda *args: None)
    from spin_glass_qaoa import investigation_figures

    monkeypatch.setattr(
        investigation_figures, "save_investigation_figures", lambda *args, **kwargs: None
    )
    options = ["--shots", "5", "--repetitions", "2"]
    assert main(["analyse", str(base), "--output-dir", str(analysis), *options]) == 0
    prior, combined = tmp_path / "prior", tmp_path / "combined"
    command = ["analyse-low-energy", str(base), str(analysis), *options]
    assert main([*command, "--output-dir", str(prior)]) == 0
    metadata = prior / "settings.json"
    archived = json.loads(metadata.read_text())
    archived["investigation"] = "/another/checkout/base"
    metadata.write_text(json.dumps(archived))
    assert (
        main(
            [
                "analyse-low-energy",
                str(study),
                str(analysis),
                *options,
                "--output-dir",
                str(combined),
                "--reuse-sampling",
                str(prior),
            ]
        )
        == 0
    )
    with (combined / "shots_by_state.csv").open() as stream:
        groups = list(csv.DictReader(stream))
    assert len(groups) == 2 * (1 + 5 * 3)
    assert {int(r["depth"]) for r in groups if r["source"] == "new"} == {4, 5}
    for depth in (4, 5):
        with gzip.open(combined / f"trials-p{depth}.jsonl.gz", "rt") as stream:
            trials = [json.loads(line) for line in stream]
        assert len(trials) == 2 * 3 * 2
        assert all(r["depth"] == depth for r in trials)

    assert (combined / "empirical_references.json").read_bytes() == (
        prior / "empirical_references.json"
    ).read_bytes()
    manifest, _, _, _, _, records = investigation.load_investigation(study)
    for mismatch in ({"depths": [2, 3, 4]}, {"instance_seeds": [1, 2]}):
        with pytest.raises(ValueError, match="match the source"):
            low_energy._load_original_measurements(analysis, manifest | mismatch, records)
