"""Reproducible multi-start optimisation of the QAOA energy expectation."""

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize

from .backends import IdealSimulator
from .qaoa import analytical_depth_one_angles

type Initialisation = Literal["random", "analytic", "provided"]
type ProgressUpdate = Callable[[int, bool], None]

METHODS = {"cobyla": "COBYLA", "nelder-mead": "Nelder-Mead", "powell": "Powell"}


@dataclass(frozen=True, slots=True)
class OptimiserSettings:
    """The angle ranges govern random initialisation only."""

    seed: int = 0
    starts: int = 4
    max_evaluations: int = 300
    tolerance: float = 1e-7
    gamma_range: tuple[float, float] = (-math.pi, math.pi)
    beta_range: tuple[float, float] = (-math.pi / 2, math.pi / 2)
    method: str = "cobyla"

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"optimiser must be one of {', '.join(METHODS)}")
        for value, minimum, name in (
            (self.seed, 0, "seed"),
            (self.starts, 1, "starts"),
            (self.max_evaluations, 1, "max_evaluations"),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not math.isfinite(self.tolerance) or self.tolerance <= 0:
            raise ValueError("tolerance must be finite and positive")
        for lower, upper in (self.gamma_range, self.beta_range):
            if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
                raise ValueError("initialisation ranges must be finite and increasing")


@dataclass(frozen=True, slots=True)
class Evaluation:
    """One objective call, with no energy if simulation failed."""

    parameters: tuple[float, ...]
    energy: float | None
    seconds: float


@dataclass(frozen=True, slots=True)
class OptimisationRun:
    """One start, its best evaluated point and its termination status."""

    initial_parameters: tuple[float, ...]
    initialisation: str
    seed: int | None
    parameters: tuple[float, ...] | None
    energy: float | None
    success: bool
    message: str
    seconds: float
    history: tuple[Evaluation, ...]
    initial_energy: float | None = None
    final_parameters: tuple[float, ...] | None = None
    final_energy: float | None = None
    status: int | None = None

    @property
    def evaluations(self) -> int:
        """Number of attempted objective evaluations."""
        return len(self.history)


class _BudgetExhausted(Exception):
    pass


def _run_start(
    simulator: IdealSimulator,
    settings: OptimiserSettings,
    initial: tuple[float, ...],
    initialisation: str,
    seed: int | None,
    progress: ProgressUpdate | None,
) -> OptimisationRun:
    started = perf_counter()
    history: list[Evaluation] = []
    final_parameters = final_energy = status = None

    def objective(values: ArrayLike) -> float:
        if len(history) >= settings.max_evaluations:
            raise _BudgetExhausted("objective evaluation budget exhausted")
        parameters = tuple(map(float, values))
        evaluation_started = perf_counter()
        energy = None
        try:
            expectation = simulator.expectation(parameters)
            if not math.isfinite(expectation):
                raise FloatingPointError("non-finite objective energy")
            energy = expectation
            return energy
        finally:
            history.append(Evaluation(parameters, energy, perf_counter() - evaluation_started))
            if progress is not None:
                progress(len(history), False)

    try:
        if initial:
            if settings.method == "cobyla":
                # PRIMA requires at least one more evaluation than its initial simplex.
                # The objective enforces the user's cap even when this minimum is higher.
                options = {"maxiter": max(settings.max_evaluations, len(initial) + 2)}
            else:
                options = {"maxfev": settings.max_evaluations}
            result = minimize(
                objective,
                initial,
                method=METHODS[settings.method],
                tol=settings.tolerance,
                options=options,
            )
            success, message = bool(result.success), str(result.message)
            if np.all(np.isfinite(result.x)) and math.isfinite(result.fun):
                final_parameters = tuple(map(float, result.x))
                final_energy = float(result.fun)
            status = int(result.status)
        else:
            final_energy = objective(initial)
            final_parameters = initial
            success, message = True, "p=0 provides a fixed reference circuit"
    except _BudgetExhausted as exc:
        success, message = False, str(exc)
    except Exception as exc:
        success, message = False, f"{type(exc).__name__}: {exc}"

    # A usable point can exist even when the stopping criterion was not reached.
    best = min(
        (evaluation for evaluation in history if evaluation.energy is not None),
        key=lambda evaluation: evaluation.energy,
        default=None,
    )
    run = OptimisationRun(
        initial,
        initialisation,
        seed,
        best.parameters if best is not None else None,
        best.energy if best is not None else None,
        success,
        message,
        perf_counter() - started,
        tuple(history),
        history[0].energy if history else None,
        final_parameters,
        final_energy,
        status,
    )
    if progress is not None:
        progress(run.evaluations, True)
    return run


def random_starts(
    settings: OptimiserSettings, depth: int, count: int
) -> Iterable[tuple[int, tuple[float, ...]]]:
    """Generate interleaved angles from the original per-start random streams."""
    ranges = np.asarray((settings.gamma_range, settings.beta_range)).T
    for child in np.random.SeedSequence(settings.seed).spawn(count):
        seed = int(child.generate_state(1, dtype=np.uint64)[0])
        initial = np.random.default_rng(seed).uniform(*ranges, size=(depth, 2))
        yield seed, tuple(map(float, initial.ravel()))


def optimise(
    simulator: IdealSimulator,
    settings: OptimiserSettings,
    *,
    initial_points: Iterable[ArrayLike] = (),
    initialisation: Initialisation = "random",
    progress: ProgressUpdate | None = None,
) -> tuple[OptimisationRun, ...]:
    """Run all independent starts, plus any explicitly supplied points.

    Analytic initialisation replaces the last random start with a depth-one
    optimum padded with zero angles. Explicit points are additional starts
    unless provided-only initialisation is selected.
    The fixed p=0 circuit is evaluated once.
    Progress receives the current start's evaluation count and whether it has finished.
    """
    depth = simulator.ansatz.depth
    if initialisation not in ("random", "analytic", "provided"):
        raise ValueError("initialisation must be random, analytic or provided")
    provided = []
    for point in initial_points:
        values = np.asarray(point, dtype=np.float64)
        if values.shape != (2 * depth,) or not np.all(np.isfinite(values)):
            raise ValueError(f"each supplied initial point must contain {2 * depth} finite angles")
        provided.append(tuple(map(float, values)))
    if initialisation == "provided":
        if depth == 0 or len(provided) != settings.starts:
            raise ValueError(
                "provided-only initialisation requires one point per positive-depth start"
            )
        return tuple(
            _run_start(simulator, settings, point, "provided", None, progress) for point in provided
        )
    if depth == 0:
        return (_run_start(simulator, settings, (), "fixed", None, progress),)

    analytic = None
    if initialisation == "analytic":
        angles = analytical_depth_one_angles(simulator.ansatz.model)
        analytic = angles + (0.0,) * (2 * depth - 2)

    runs = []
    count = settings.starts - int(analytic is not None)
    for seed, initial in random_starts(settings, depth, count):
        runs.append(_run_start(simulator, settings, initial, "random", seed, progress))
    if analytic is not None:
        runs.append(_run_start(simulator, settings, analytic, "analytic", None, progress))
    runs.extend(
        _run_start(simulator, settings, point, "provided", None, progress) for point in provided
    )
    return tuple(runs)


def best_run(runs: Iterable[OptimisationRun]) -> OptimisationRun | None:
    """Select by lowest evaluated energy while preserving the associated status."""
    return min(
        (run for run in runs if run.energy is not None),
        key=lambda run: run.energy,
        default=None,
    )
