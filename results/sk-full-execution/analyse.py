"""Generate the final result set after the matched optimisation runs complete."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("results")
EXECUTION = ROOT / "sk-full-execution"
FINAL = ROOT / "dissertation-sk-final"
ORIGINAL = ROOT / "dissertation-sk-full-study"
BUDGET = ROOT / "sk-budget-full"
DEPTH = ROOT / "sk-higher-depth-full"
PRIOR_SAMPLING = ROOT / "sk-low-energy-analysis"
COMMANDS = [
    (
        "fixed-budget",
        ["analyse-depth", str(DEPTH), "--timing-repetitions", "5"],
    ),
    (
        "optimisation-budget",
        ["analyse-budgets", str(ORIGINAL), str(BUDGET)],
    ),
    (
        "sampling",
        [
            "analyse-low-energy", str(ORIGINAL), str(ROOT / "dissertation-sk-full-study-analysis"),
            "--extended-study", str(DEPTH), "--reuse-sampling", str(PRIOR_SAMPLING),
        ],
    ),
]


def check_sources():
    repo = Path.cwd().parents[1]
    for name in ("original-sha256.txt", "reuse-input-sha256.txt"):
        subprocess.run(["sha256sum", "--quiet", "-c", str((EXECUTION / name).resolve())],
                       cwd=repo, check=True)


def main():
    timing_path = sorted(EXECUTION.glob("timing-*.json"))[-1]
    while True:
        try:
            execution = json.loads(timing_path.read_text())
        except json.JSONDecodeError:
            time.sleep(2)
            continue
        if any(case.get("return_code", 0) for case in execution["shards"].values()):
            raise SystemExit("A shard reported an error. Resume the studies before analysing.")
        if "elapsed_seconds" in execution:
            break
        time.sleep(5)

    check_sources()
    hamiltonians = (ORIGINAL / "instances.json").read_bytes()
    if any((path / "instances.json").read_bytes() != hamiltonians for path in (BUDGET, DEPTH)):
        raise SystemExit("The combined studies must retain the original 20 stored Hamiltonians.")

    FINAL.mkdir(parents=True, exist_ok=True)
    env = os.environ | {
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "RAYON_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1", "MPLCONFIGDIR": str(EXECUTION / ".matplotlib"),
    }
    durations = {"optimisation_execution": execution, "analysis_seconds": {}}
    started = time.monotonic()
    for name, args in COMMANDS:
        command = [sys.executable, "-m", "spin_glass_qaoa", *args, "--output-dir", str(FINAL / name)]
        print("Starting", name, flush=True)
        begin = time.monotonic()
        subprocess.run(command, env=env, check=True)
        durations["analysis_seconds"][name] = time.monotonic() - begin
    durations["analysis_wall_seconds"] = time.monotonic() - started
    check_sources()
    old = (PRIOR_SAMPLING / "empirical_references.json").read_bytes()
    if (FINAL / "sampling" / "empirical_references.json").read_bytes() != old:
        raise SystemExit("The frozen reference file differs from the completed investigation.")
    (FINAL / "runtime.json").write_text(json.dumps(durations, indent=2) + "\n")
    print("Completed and checked the final data and figures.", flush=True)


if __name__ == "__main__":
    main()
