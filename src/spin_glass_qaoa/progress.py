"""Display progress against the reserved circuit evaluation budget."""

import os
import sys
from datetime import timedelta
from shutil import get_terminal_size
from time import perf_counter
from typing import Self


def format_duration(seconds: float) -> str:
    """Format short runtimes in seconds and longer runtimes as hours:minutes:seconds."""
    return f"{seconds:.1f} s" if seconds < 60 else str(timedelta(seconds=round(seconds)))


class EvaluationProgress:
    """Count unused evaluations as complete when their start finishes."""

    def __init__(self, starts: int, budget_per_start: int, *, label: str) -> None:
        self.label = label
        self.starts = starts
        self.budget_per_start = budget_per_start
        self.completed_starts = 0
        self.completed_evaluations = 0
        self.stream = sys.stderr
        self.terminal = self.stream.isatty() and os.environ.get("TERM") != "dumb"
        self.last_update = float("-inf")

    def __enter__(self) -> Self:
        self.started = perf_counter()
        self._render(0, force=True)
        return self

    def __exit__(self, *_: object) -> None:
        if self.terminal:
            print(file=self.stream, flush=True)

    def update(self, evaluations: int, start_finished: bool) -> None:
        """Receive the evaluation count for the current start."""
        if start_finished:
            self.completed_starts += 1
            self.completed_evaluations += evaluations
            evaluations = 0
        self._render(evaluations, force=self.completed_starts == self.starts)

    def _render(self, evaluations: int, *, force: bool) -> None:
        now = perf_counter()
        interval = 0.25 if self.terminal else 10.0
        if not force and now - self.last_update < interval:
            return

        finished = self.completed_starts == self.starts
        total = self.starts * self.budget_per_start
        done = self.completed_starts * self.budget_per_start + evaluations
        percent = 100 if finished else min(99, 100 * done // total)
        actual = self.completed_evaluations + evaluations
        elapsed = now - self.started
        eta = format_duration(elapsed * (total - done) / actual) if actual else "estimating…"
        times = f"{format_duration(elapsed)} elapsed"
        if not finished:
            times += f" · ETA {eta}"

        width = 16
        filled = percent * width // 100
        bar = "#" * filled + "-" * (width - filled)
        start = min(self.completed_starts + 1, self.starts)
        line = f"[{bar}] {percent:3d}%  {self.label} · start {start}/{self.starts} · {times}"
        if self.terminal:
            columns = get_terminal_size().columns
            if len(line) >= columns:
                line = f"{percent:3d}%  {self.label} · {times}"
            if len(line) >= columns:
                line = f"{percent:3d}%  {times}"
            print("\r\x1b[K" + line[: columns - 1], end="", file=self.stream, flush=True)
        else:
            print(line, file=self.stream, flush=True)
        self.last_update = now
