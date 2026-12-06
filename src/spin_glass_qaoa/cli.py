"""Run a local QAOA simulation and save its figures and data."""

import argparse
import json
import math
import os
import shlex
import sys
from collections.abc import Callable
from pathlib import Path
from shutil import get_terminal_size
from time import perf_counter

from .backends import MAX_SIMULATION_SPINS
from .experiment import run_experiment
from .instances import sherrington_kirkpatrick
from .optimizers import METHODS, OptimiserSettings
from .output import create_output_directory
from .progress import EvaluationProgress, format_duration
from .qaoa import QAOACircuit, export_diagram


def _instance_label(report: dict) -> str:
    return f"{report['instance']['n']}-spin SK instance"


def _summary(report: dict) -> str:
    lines = [
        f"QAOA at depth {report['depth']} · {_instance_label(report)}",
        f"Optimiser              {report['optimiser']}",
        f"Spin pairs             {len(report['instance']['edges'])}",
    ]
    if "expected_energy" not in report:
        lines.append("All starts failed before producing a usable objective value.")
    else:
        lines.append(f"Expected QAOA energy   {report['expected_energy']:.8g} J")
    starts = report["starts"]
    lines.append(f"Circuit evaluations    {sum(run['evaluations'] for run in starts):,}")
    lines.append(f"Converged starts       {sum(run['success'] for run in starts)}/{len(starts)}")
    if "best_start" in report:
        best = starts[report["best_start"]]
        if not best["success"]:
            lines.append(f"Selected start         {best['message']}")
    if "sampling" in report:
        sample = report["sampling"]
        lines.append(f"Mean sampled energy    {sample['mean_sampled_energy']:.8g} J")
        lines.append(
            f"Best sampled energy    {sample['best_sampled_energy']:.8g} J "
            f"({sample['shots']:,} ideal shots)"
        )
        lines.append(f"Best sampled bitstring {sample['best_sampled_bitstring']}")
    lines.append(f"Total runtime          {format_duration(report['elapsed_seconds'])}")
    return "\n".join(lines) + "\n"


def _save_report(
    report: dict, ansatz: QAOACircuit, output_dir: Path | None, started: float
) -> None:
    from .plotting import coupling_figure, save_figure, save_run_figures

    depth = report["depth"]
    instance = report["instance"]
    method = report["optimiser_settings"]["method"]
    stem = f"sk-{instance['n']}-spins-depth-{depth}-seed-{instance['seed']}-{method}"
    output_dir = create_output_directory(stem, output_dir)

    try:
        save_run_figures(report, ansatz, output_dir)
        for suffix in ("png", "pdf"):
            save_figure(coupling_figure(ansatz.model), output_dir / f"couplings.{suffix}")
    finally:
        report["elapsed_seconds"] = perf_counter() - started
        summary = _summary(report)
        (output_dir / "summary.txt").write_text(summary, encoding="utf-8")
        (output_dir / "results.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    print(summary, end="")
    print(f"Saved figures and data in {output_dir}")
    if "reproduce_command" in report:
        print(f"Reproduce this run with\n{report['reproduce_command']}")


def _settings(args: argparse.Namespace) -> OptimiserSettings:
    overrides = {
        key: value
        for key in ("tolerance", "gamma_range", "beta_range")
        if (value := getattr(args, key, None)) is not None
    }
    return OptimiserSettings(
        seed=args.seed,
        starts=args.starts,
        max_evaluations=args.max_evaluations,
        method=getattr(args, "optimiser", "cobyla"),
        **overrides,
    )


def _run(args: argparse.Namespace) -> int:
    started = perf_counter()
    if args.shots is not None and args.shots < 1:
        raise ValueError("shots must be a positive integer")
    if args.measurement_seed < 0:
        raise ValueError("measurement seed must be non-negative")
    model = sherrington_kirkpatrick(args.spins, seed=args.instance_seed)
    settings = _settings(args)
    starts, budget = (settings.starts, settings.max_evaluations) if args.depth else (1, 1)
    with EvaluationProgress(
        starts, budget, label="Optimising" if args.depth else "Simulating"
    ) as progress:
        ansatz, results = run_experiment(
            model,
            args.depth,
            settings,
            shots=args.shots,
            measurement_seed=args.measurement_seed,
            include_history=args.history,
            progress=progress.update,
        )

    print("Saving figures and data…", file=sys.stderr, flush=True)
    report = {"command": "run", **results}
    if args.interactive:
        report["reproduce_command"] = _reproduce_command(args)
    if "best_start" not in report:
        _save_report(report, ansatz, args.output_dir, started)
        return 1

    if args.diagram:
        parameters = report["starts"][report["best_start"]]["parameters"]
        circuit = ansatz.bind(parameters)
        for path in args.diagram:
            export_diagram(circuit, path)
    if args.graph:
        from .plotting import coupling_figure, save_figure

        for path in args.graph:
            save_figure(coupling_figure(model), path)
    _save_report(report, ansatz, args.output_dir, started)
    return 0


def _ask[T](label: str, default: str, parse: Callable[[str], T]) -> T:
    prompt = f"{label} [{default}]"
    displayed = prompt
    while True:
        answer = input(f"{displayed}: ")
        try:
            return parse(answer.strip())
        except ValueError as exc:
            message = str(exc)
        retry = f"{prompt} ({message.removesuffix('.')})"
        if (
            sys.stdin.isatty()
            and sys.stdout.isatty()
            and os.environ.get("TERM") not in (None, "dumb")
            and answer.isascii()
            and (not answer or answer.isprintable())
            and max(len(displayed) + len(answer), len(retry)) + 2 < get_terminal_size().columns
        ):
            # Move to the preceding prompt line and clear the echoed answer.
            print("\x1b[F\x1b[2K", end="", flush=True)
            displayed = retry
        else:
            print(message)
            displayed = prompt


def _ask_number[T: (int, float)](label: str, default: T, minimum: T, maximum: T | None = None) -> T:
    kind = "an integer" if isinstance(default, int) else "a finite number"
    bounds = f"from {minimum} to {maximum}" if maximum is not None else f"of at least {minimum}"
    error = f"Enter {kind} {bounds}."

    def parse(answer: str) -> T:
        try:
            value = type(default)(answer) if answer else default
        except ValueError as exc:
            raise ValueError(error) from exc
        if (
            (not isinstance(value, float) or math.isfinite(value))
            and value >= minimum
            and (maximum is None or value <= maximum)
        ):
            return value
        raise ValueError(error)

    return _ask(label, str(default), parse)


def _prompt_for_run(args: argparse.Namespace) -> None:
    print("All-to-all SK couplings Jᵢⱼ, drawn from a Gaussian with σ = J/√N and J = 1.")  # noqa: RUF001
    print("Press Enter to keep the value in brackets.")
    args.spins = _ask_number("Number of spins N", args.spins, 2, MAX_SIMULATION_SPINS)
    args.instance_seed = _ask_number("Coupling random seed", args.instance_seed, 0)
    args.depth = _ask_number("QAOA depth p", args.depth, 0)
    if args.depth:

        def parse_optimiser(answer: str) -> str:
            method = answer.lower() or args.optimiser
            if method in METHODS:
                return method
            raise ValueError(f"Choose {', '.join(METHODS)}.")

        args.optimiser = _ask("Angle optimiser", args.optimiser, parse_optimiser)
        args.seed = _ask_number("Optimiser random seed", args.seed, 0)
        args.starts = _ask_number("Optimiser starts", args.starts, 1)
        args.max_evaluations = _ask_number("Evaluations per start", args.max_evaluations, 1)
    args.shots = _ask_number("Measurement shots (0 turns sampling off)", args.shots or 0, 0) or None
    if args.shots is not None:
        args.measurement_seed = _ask_number("Measurement random seed", args.measurement_seed, 0)

    default_history = "yes" if args.history else "no"

    def parse_history(answer: str) -> bool:
        history = answer.lower() or default_history
        if history in {"yes", "y", "no", "n"}:
            return history in {"yes", "y"}
        raise ValueError("Enter yes or no.")

    def parse_directory(answer: str) -> Path | None:
        directory = Path(answer).expanduser() if answer else args.output_dir
        if directory is None or not directory.exists():
            return directory
        raise ValueError("Choose a new directory.")

    args.history = _ask("Save every objective evaluation", default_history, parse_history)
    args.output_dir = _ask("Output directory", str(args.output_dir or "automatic"), parse_directory)


def _reproduce_command(args: argparse.Namespace) -> str:
    command = ["nix", "run", "path:.", "--", "run"]
    for key in (
        "spins",
        "instance_seed",
        "depth",
        "optimiser",
        "seed",
        "starts",
        "max_evaluations",
    ):
        command.extend((f"--{key.replace('_', '-')}", str(getattr(args, key))))
    if args.shots is not None:
        command.extend(
            ("--shots", str(args.shots), "--measurement-seed", str(args.measurement_seed))
        )
    if args.history:
        command.append("--history")
    return shlex.join(command)


def _add_optimisation_options(command: argparse.ArgumentParser, *, depth: int) -> None:
    command.add_argument("--depth", type=int, default=depth, help="QAOA depth p")
    command.add_argument("--seed", type=int, default=42, help="optimiser seed")
    command.add_argument("--starts", type=int, default=4, help="number of starting angle sets")
    command.add_argument("--max-evaluations", type=int, default=300, help="budget per start")
    command.add_argument("--output-dir", type=Path, help="new directory (default: under results/)")


def _add_run_options(command: argparse.ArgumentParser) -> None:
    _add_optimisation_options(command, depth=1)
    command.add_argument("--optimiser", choices=tuple(METHODS), default="cobyla")
    command.add_argument(
        "--shots", type=int, help="draw this many samples from the ideal distribution"
    )
    command.add_argument("--measurement-seed", type=int, default=43)
    command.add_argument(
        "--history", action="store_true", help="include every objective evaluation"
    )
    command.add_argument("--diagram", type=Path, action="append", default=[], metavar="FILE")
    command.add_argument(
        "--graph",
        type=Path,
        action="append",
        default=[],
        metavar="FILE",
        help="also save the coupling matrix to this PNG or PDF",
    )


def main(argv: list[str] | None = None) -> int:
    """Run SK QAOA on one instance or compare its angle optimisers."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="simulate and optimise a seeded SK instance")
    run.add_argument("--spins", type=int, default=12, help="number of spins N")
    run.add_argument(
        "--instance-seed", type=int, default=0, help="random seed for the Gaussian couplings"
    )
    run.add_argument("--interactive", action="store_true", help="prompt for the simulation inputs")
    _add_run_options(run)

    study = commands.add_parser("study", help="compare angle optimisers on matched SK instances")
    study.add_argument("--spins", type=int, default=12, help="number of spins N")
    study.add_argument(
        "--instance-seeds",
        type=int,
        nargs="+",
        default=list(range(6)),
        help="seeds for the Gaussian couplings (default: 0 1 2 3 4 5)",
    )
    _add_optimisation_options(study, depth=2)

    investigation = commands.add_parser("investigate", help="run a paired SK depth investigation")
    investigation.add_argument("--spins", type=int, default=12)
    investigation.add_argument("--depths", type=int, nargs="+", required=True)
    investigation.add_argument("--instance-seeds", type=int, nargs="+", required=True)
    investigation.add_argument("--seed", type=int, default=42, help="optimiser seed")
    investigation.add_argument("--starts", type=int, default=4)
    investigation.add_argument("--max-evaluations", type=int, default=300)
    investigation.add_argument("--tolerance", type=float)
    investigation.add_argument("--gamma-range", type=float, nargs=2, metavar=("LOWER", "UPPER"))
    investigation.add_argument("--beta-range", type=float, nargs=2, metavar=("LOWER", "UPPER"))
    investigation.add_argument("--output-dir", type=Path, required=True)
    investigation.add_argument("--reuse", type=Path, action="append", default=[])
    investigation.add_argument("--require-reuse-depths", type=int, nargs="+", default=[])
    investigation.add_argument("--resume", action="store_true")

    analysis = commands.add_parser(
        "analyse", help="analyse saved runs and sample their final states"
    )
    analysis.add_argument("investigation", type=Path)
    analysis.add_argument("--output-dir", type=Path, required=True)
    analysis.add_argument("--shots", type=int, nargs="+", default=[100, 500, 1000, 4096])
    analysis.add_argument("--repetitions", type=int, default=30)
    analysis.add_argument("--measurement-seed", type=int, default=43)
    analysis.add_argument("--representative-seed", type=int)
    analysis.add_argument("--representative-depth", type=int, default=2)
    analysis.add_argument("--representative-optimiser", choices=tuple(METHODS), default="cobyla")
    analysis.add_argument("--energy-per-spin-threshold", type=float, default=-0.5)

    depth_analysis = commands.add_parser(
        "analyse-depth", help="consolidate fixed-budget energies and time objective evaluations"
    )
    depth_analysis.add_argument("investigation", type=Path)
    depth_analysis.add_argument("--output-dir", type=Path, required=True)
    depth_analysis.add_argument("--timing-repetitions", type=int, default=5)

    low_energy = commands.add_parser(
        "analyse-low-energy", help="compare uniform and optimised low-energy sampling"
    )
    low_energy.add_argument("investigation", type=Path)
    low_energy.add_argument("original_analysis", type=Path)
    low_energy.add_argument("--output-dir", type=Path, required=True)
    low_energy.add_argument("--shots", type=int, nargs="+")
    low_energy.add_argument("--repetitions", type=int, default=100)
    low_energy.add_argument("--measurement-seed", type=int, default=44)
    low_energy.add_argument("--energy-per-spin-threshold", type=float, default=-0.5)
    low_energy.add_argument("--extended-study", type=Path, help="include matched higher depths")
    low_energy.add_argument("--reuse-sampling", type=Path, help="reuse compatible low-shot trials")

    budgets = commands.add_parser("analyse-budgets", help="compare longer runs with saved prefixes")
    budgets.add_argument("original", type=Path)
    budgets.add_argument("extended", type=Path)
    budgets.add_argument("--output-dir", type=Path, required=True)
    budgets.add_argument("--budgets", type=int, nargs="+", default=[100, 200, 300, 500, 1000])

    layerwise = commands.add_parser("layerwise", help="compare saved random and layerwise starts")
    layerwise.add_argument("investigation", type=Path)
    layerwise.add_argument("--output-dir", type=Path, required=True)
    layerwise.add_argument("--instance-seeds", type=int, nargs="+", required=True)
    layerwise.add_argument("--depths", type=int, nargs="+", default=[3, 4])
    layerwise.add_argument("--energy-per-spin-threshold", type=float, default=-0.5)

    timing = commands.add_parser("benchmark", help="time ideal objective evaluations")
    timing.add_argument("--spins", type=int, nargs="+", required=True)
    timing.add_argument("--depths", type=int, nargs="+", required=True)
    timing.add_argument("--instance-seed", type=int, default=0)
    timing.add_argument("--repetitions", type=int, default=3)

    args = parser.parse_args(argv)
    try:
        if args.command == "investigate":
            from .investigation import run_investigation

            return run_investigation(
                args.output_dir,
                spins=args.spins,
                seeds=args.instance_seeds,
                depths=args.depths,
                settings=_settings(args),
                archives=args.reuse,
                resume=args.resume,
                require_reuse_depths=args.require_reuse_depths,
            )
        if args.command == "analyse":
            from .analysis import analyse_investigation

            return analyse_investigation(
                args.investigation,
                args.output_dir,
                shots=args.shots,
                repetitions=args.repetitions,
                measurement_seed=args.measurement_seed,
                representative_seed=args.representative_seed,
                representative_depth=args.representative_depth,
                representative_method=args.representative_optimiser,
                energy_per_spin_threshold=args.energy_per_spin_threshold,
            )
        if args.command == "analyse-depth":
            from .depth_results import analyse_depths

            return analyse_depths(
                args.investigation, args.output_dir, timing_repetitions=args.timing_repetitions
            )
        if args.command == "analyse-low-energy":
            from .low_energy import DEFAULT_SHOTS, analyse_low_energy

            return analyse_low_energy(
                args.investigation,
                args.original_analysis,
                args.output_dir,
                shots=args.shots or list(DEFAULT_SHOTS),
                repetitions=args.repetitions,
                measurement_seed=args.measurement_seed,
                threshold_per_spin=args.energy_per_spin_threshold,
                extended=args.extended_study,
                prior_sampling=args.reuse_sampling,
            )
        if args.command == "benchmark":
            from .investigation import benchmark

            return benchmark(
                args.spins, args.depths, seed=args.instance_seed, repeats=args.repetitions
            )
        if args.command == "analyse-budgets":
            from .budgets import analyse_budgets

            return analyse_budgets(args.original, args.extended, args.output_dir, args.budgets)
        if args.command == "layerwise":
            from .layerwise import run_layerwise

            return run_layerwise(
                args.investigation,
                args.output_dir,
                seeds=args.instance_seeds,
                depths=args.depths,
                threshold_per_spin=args.energy_per_spin_threshold,
            )
        if args.command == "run" and args.interactive:
            _prompt_for_run(args)
        if not 2 <= args.spins <= MAX_SIMULATION_SPINS:
            raise ValueError(f"number of spins must be from 2 to {MAX_SIMULATION_SPINS}")
        if args.command == "study":
            from .study import run_study

            return run_study(
                args.spins,
                args.instance_seeds,
                args.depth,
                _settings(args),
                args.output_dir,
            )
        return _run(args)
    except EOFError, KeyboardInterrupt:
        print("\nQAOA operation cancelled.", file=sys.stderr)
        return 130
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
