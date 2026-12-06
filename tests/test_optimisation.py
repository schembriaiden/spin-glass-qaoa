import csv
import json
import shlex
import sys
from io import StringIO

import pytest

from spin_glass_qaoa import progress
from spin_glass_qaoa.backends import IdealSimulator
from spin_glass_qaoa.cli import _ask_number, main
from spin_glass_qaoa.instances import chain, sherrington_kirkpatrick
from spin_glass_qaoa.optimizers import OptimiserSettings, best_run, optimise
from spin_glass_qaoa.plotting import optimisation_figure, result_distribution_figure
from spin_glass_qaoa.qaoa import QAOACircuit


def _pair_simulator(depth):
    model = chain(2)
    return IdealSimulator(QAOACircuit(model, depth))


def test_cobyla_finds_two_spin_optimum_and_repeats_seeded_histories():
    simulator = _pair_simulator(1)
    settings = OptimiserSettings(seed=42, starts=2, max_evaluations=180)
    first = optimise(simulator, settings)
    second = optimise(simulator, settings)
    assert len({run.seed for run in first}) == len(first) == 2
    for a, b in zip(first, second, strict=True):
        assert a.success and b.success
        assert a.initial_parameters == b.initial_parameters
        assert a.parameters == b.parameters
        assert a.evaluations == b.evaluations
        assert a.evaluations <= settings.max_evaluations
        assert [item.energy for item in a.history] == [item.energy for item in b.history]
    best = best_run(first)
    assert best.energy == pytest.approx(-1, abs=1e-10)
    assert simulator.expectation(best.parameters) == best.energy


def test_analytic_initialisation_replaces_one_start_and_preserves_its_budget():
    simulator = _pair_simulator(2)
    settings = OptimiserSettings(seed=42, starts=3, max_evaluations=30)
    random = optimise(simulator, settings)
    seeded = optimise(simulator, settings, initialisation="analytic")
    assert len(seeded) == settings.starts
    assert [run.initialisation for run in seeded] == ["random", "random", "analytic"]
    assert [run.initial_parameters for run in seeded[:2]] == [
        run.initial_parameters for run in random[:2]
    ]
    assert [run.seed for run in seeded[:2]] == [run.seed for run in random[:2]]
    assert seeded[2].seed is None
    assert seeded[2].initial_parameters[2:] == (0.0, 0.0)
    assert seeded[2].history[0].energy == pytest.approx(-1)
    assert all(run.evaluations <= settings.max_evaluations for run in seeded)


@pytest.mark.parametrize("method", ["cobyla", "nelder-mead", "powell"])
def test_budget_and_provided_initial_points_are_recorded(method):
    settings = OptimiserSettings(
        starts=1,
        max_evaluations=1,
        gamma_range=(0.2, 0.3),
        beta_range=(-0.5, -0.4),
        method=method,
    )
    random, provided = optimise(_pair_simulator(1), settings, initial_points=[[0.0, 0.0]])
    assert not random.success and not provided.success
    assert random.evaluations == provided.evaluations == 1
    gamma, beta = random.initial_parameters
    assert 0.2 <= gamma <= 0.3 and -0.5 <= beta <= -0.4
    assert random.energy is not None
    assert provided.initialisation == "provided"
    assert provided.seed is None
    assert provided.initial_parameters == (0.0, 0.0)


def test_failed_simulation_is_reported(monkeypatch):
    def fail(*_):
        raise RuntimeError("injected failure")

    monkeypatch.setattr(IdealSimulator, "expectation", fail)
    (run,) = optimise(_pair_simulator(1), OptimiserSettings(starts=1))
    assert not run.success
    assert run.message == "RuntimeError: injected failure"
    assert run.evaluations == 1
    assert run.energy is None
    assert run.history[0].energy is None
    assert best_run([run]) is None


def test_depth_zero_does_not_repeat_identical_optimisations():
    settings = OptimiserSettings(starts=4)
    (run,) = optimise(_pair_simulator(0), settings)
    assert run.success and run.initialisation == "fixed"
    assert run.parameters == ()
    assert run.evaluations == 1
    assert run.energy == 0


def test_cli_json_and_diagram(tmp_path, capsys):
    path = tmp_path / "bound.txt"
    output = tmp_path / "run"
    assert (
        main(
            [
                "run",
                "--depth",
                "0",
                "--spins",
                "2",
                "--history",
                "--shots",
                "24",
                "--output-dir",
                str(output),
                "--diagram",
                str(path),
            ]
        )
        == 0
    )
    captured = capsys.readouterr()
    summary = (output / "summary.txt").read_text()
    assert "Expected QAOA energy   0 J" in summary
    assert "Total runtime" in summary
    assert captured.out == summary + f"Saved figures and data in {output}\n"
    assert "0%  Simulating" in captured.err
    assert "100%  Simulating" in captured.err
    result = json.loads((output / "results.json").read_text())
    assert result["instance"]["n"] == 2
    assert len(result["instance"]["edges"]) == 1
    assert result["expected_energy"] == pytest.approx(0)
    assert result["elapsed_seconds"] > 0
    assert sum(result["sampling"]["counts"].values()) == 24
    assert sum(level["count"] for level in result["sampling"]["energy_distribution"]) == 24
    assert result["starts"][0]["history"][0]["parameters"] == []
    assert (output / "result_distribution.pdf").read_bytes().startswith(b"%PDF-")
    assert "H" in path.read_text()
    with pytest.raises(SystemExit, match="2"):
        main(["run", "--depth", "0", "--output-dir", str(output)])
    assert (output / "summary.txt").read_text() == summary


def test_exports_vector_and_raster_figures(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.chdir(tmp_path)
    png = tmp_path / "interactions.png"
    pdf = tmp_path / "interactions.pdf"
    circuit = tmp_path / "circuit.pdf"
    assert (
        main(
            [
                "run",
                "--depth",
                "0",
                "--spins",
                "4",
                "--graph",
                str(png),
                "--graph",
                str(pdf),
                "--diagram",
                str(circuit),
            ]
        )
        == 0
    )
    assert png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert pdf.read_bytes().startswith(b"%PDF-")
    assert circuit.read_bytes().startswith(b"%PDF-")
    output = tmp_path / "results" / "sk-4-spins-depth-0-seed-0-cobyla"
    for name in ("energy_trace", "result_distribution"):
        assert (output / f"{name}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert (output / f"{name}.pdf").read_bytes().startswith(b"%PDF-")


def test_failed_run_keeps_a_report_and_figure(tmp_path, monkeypatch):
    def fail(*_):
        raise RuntimeError("injected failure")

    monkeypatch.setattr(IdealSimulator, "expectation", fail)
    output = tmp_path / "failed"
    assert main(["run", "--starts", "1", "--output-dir", str(output)]) == 1
    assert "All starts failed" in (output / "summary.txt").read_text()
    result = json.loads((output / "results.json").read_text())
    assert result["starts"][0]["message"] == "RuntimeError: injected failure"
    assert "expected_energy" not in result
    assert (output / "energy_trace.png").is_file()
    assert not (output / "result_distribution.pdf").exists()


def test_run_saves_a_seeded_sk_result(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.chdir(tmp_path)
    previous = tmp_path / "results" / "sk-6-spins-depth-1-seed-27-cobyla"
    previous.mkdir(parents=True)
    previous_summary = previous / "summary.txt"
    previous_summary.write_text("Previous run", encoding="utf-8")
    assert (
        main(
            [
                "run",
                "--spins",
                "6",
                "--instance-seed",
                "27",
                "--seed",
                "12",
                "--starts",
                "1",
                "--shots",
                "32",
            ]
        )
        == 0
    )
    output = previous.with_name(f"{previous.name}-2")
    assert previous_summary.read_text(encoding="utf-8") == "Previous run"
    assert "6-spin SK instance" in capsys.readouterr().out
    result = json.loads((output / "results.json").read_text())
    assert result["command"] == "run"
    assert result["instance"] == sherrington_kirkpatrick(6, seed=27).to_dict()
    assert len(result["instance"]["edges"]) == 15
    assert result["optimiser_settings"]["seed"] == 12
    assert sum(result["sampling"]["counts"].values()) == 32
    assert (output / "summary.txt").is_file()
    for name in ("couplings", "energy_trace", "result_distribution"):
        assert (output / f"{name}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert (output / f"{name}.pdf").read_bytes().startswith(b"%PDF-")


def test_energy_trace_contains_each_objective_value():
    energies = [0.0, -0.5, 0.1, -0.9]
    report = {"best_start": 0, "starts": [{"objective_energies": energies}]}
    (axes,) = optimisation_figure(report, title="Expected energy").axes
    (line,) = axes.lines
    assert list(line.get_ydata()) == energies


def test_bitstring_bars_show_probability_and_label_the_energy():
    (axes,) = result_distribution_figure(
        chain(2), ["00", "01"], [0.3, 0.2], source="Ideal statevector"
    ).axes
    assert [bar.get_height() for bar in axes.patches] == [0.3, 0.2]
    assert [tick.get_text() for tick in axes.get_xticklabels()] == ["00", "01"]
    assert [label.get_text() for label in axes.texts[:2]] == ["-1.000", "1.000"]
    assert "50.0%" in axes.texts[-1].get_text()


def test_run_rejects_a_spin_count_above_the_simulation_limit(capsys):
    with pytest.raises(SystemExit, match="2"):
        main(["run", "--spins", "21"])
    assert "number of spins must be from 2 to 20" in capsys.readouterr().err


def test_interactive_run_uses_unicode_and_replays_resolved_inputs(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    answers = ["0", "4", "11", "", "", "17", "y", ""]
    monkeypatch.setattr(sys, "stdin", StringIO("\n".join(answers) + "\n"))
    output = tmp_path / "interactive"
    assert (
        main(
            [
                "run",
                "--interactive",
                "--spins",
                "2",
                "--depth",
                "0",
                "--shots",
                "16",
                "--output-dir",
                str(output),
            ]
        )
        == 0
    )

    stdout = capsys.readouterr().out
    assert "J/√N" in stdout
    assert "Number of spins N [2]" in stdout
    assert "QAOA depth p [0]" in stdout
    assert "Enter an integer from 2 to 20." in stdout
    report = json.loads((output / "results.json").read_text())
    assert report["instance"]["n"] == 4
    assert report["instance"]["seed"] == 11
    assert report["sampling"]["shots"] == 16
    assert report["sampling"]["seed"] == 17
    assert "history" in report["starts"][0]
    command = report["reproduce_command"]
    assert command in stdout

    replay = tmp_path / "replay"
    assert main([*shlex.split(command)[4:], "--output-dir", str(replay)]) == 0
    reproduced = json.loads((replay / "results.json").read_text())
    for field in ("instance", "expected_energy", "sampling"):
        assert reproduced[field] == report[field]


def test_interactive_eof_creates_no_run(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "stdin", StringIO())
    assert main(["run", "--interactive"]) == 130
    assert "QAOA operation cancelled" in capsys.readouterr().err
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize(("columns", "redraw"), [(100, True), (32, False)])
def test_interactive_retry_reuses_prompt_line_when_it_fits(columns, redraw, monkeypatch, capsys):
    stdin = StringIO("10\n3\n2\n")
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLUMNS", str(columns))

    assert _ask_number("Lattice columns L₂", 2, 1, 2) == 2
    output = capsys.readouterr().out
    if redraw:
        assert output.count("\x1b[F\x1b[2K") == 2
        assert output.count("Lattice columns L₂ [2] (Enter an integer from 1 to 2): ") == 2
        assert "Enter an integer from 1 to 2.\n" not in output
    else:
        assert "\x1b" not in output
        assert output.count("Enter an integer from 1 to 2.\n") == 2


def test_study_pairs_optimisers_on_identical_instances_and_angles(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "results" / "sk-optimiser-study-4-spins-depth-2"
    assert (
        main(
            [
                "study",
                "--spins",
                "4",
                "--instance-seeds",
                "9",
                "10",
                "--starts",
                "2",
                "--max-evaluations",
                "8",
            ]
        )
        == 0
    )

    with (output / "optimisers.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 6
    assert "Total runtime" in (output / "summary.txt").read_text()
    assert "100%  Seed 10 · Powell · start 12/12" in capsys.readouterr().err
    assert {row["optimiser"] for row in rows} == {"COBYLA", "Nelder-Mead", "Powell"}
    assert all(1 <= int(row["evaluations"]) <= 16 for row in rows)

    for seed in (9, 10):
        results = [
            json.loads((output / f"seed-{seed}-{method}.json").read_text())
            for method in ("cobyla", "nelder-mead", "powell")
        ]
        for result in results:
            assert result["instance"] == results[0]["instance"]
            assert result["instance"] == sherrington_kirkpatrick(4, seed=seed).to_dict()
            assert len(result["instance"]["edges"]) == 6
            assert [start["initial_parameters"] for start in result["starts"]] == [
                start["initial_parameters"] for start in results[0]["starts"]
            ]
            assert result["expected_energy"] == min(
                step["energy"] for start in result["starts"] for step in start["history"]
            )
    assert (output / "optimisers.pdf").read_bytes().startswith(b"%PDF-")


def test_terminal_progress_counts_early_stops_and_estimates_remaining_budget(monkeypatch):
    stream = StringIO()
    monkeypatch.setattr(sys, "stderr", stream)
    monkeypatch.setattr(stream, "isatty", lambda: True)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLUMNS", "100")
    clock = iter(range(6))
    monkeypatch.setattr(progress, "perf_counter", lambda: next(clock))

    with progress.EvaluationProgress(2, 10, label="Optimising") as display:
        display.update(2, False)
        display.update(2, True)
        display.update(4, False)
        display.update(4, True)

    initial, first, next_start, second, finished = stream.getvalue().split("\r")[1:]
    assert "0%  Optimising" in initial
    assert "10%  Optimising" in first
    assert "ETA 18.0 s" in first
    assert "50%  Optimising · start 2/2" in next_start
    assert "70%  Optimising" in second
    assert "100%  Optimising" in finished
    assert finished.endswith("\n")
