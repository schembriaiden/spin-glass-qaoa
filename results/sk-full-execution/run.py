"""Run independent SK seed shards, then assemble validated, complete ensembles."""

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from spin_glass_qaoa.experiment import software_versions

ROOT = Path("results")
EXECUTION = ROOT / "sk-full-execution"
ORIGINAL = ROOT / "dissertation-sk-full-study"
OPTIMISERS = ("cobyla", "nelder-mead", "powell")
WORKERS_PER_STUDY = 3
SETTINGS = {
    "budget": ([3], 1000, ROOT / "sk-budget-pilot", ROOT / "sk-budget-full"),
    "higher-depth": ([4, 5], 300, ROOT / "sk-higher-depth-pilot", ROOT / "sk-higher-depth-full"),
}
ENVIRONMENT = {
    **os.environ,
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "RAYON_NUM_THREADS": "1",
}


def command(output, seeds, depths, cap, archives, require=()):
    arguments = [
        sys.executable, "-m", "spin_glass_qaoa", "investigate",
        "--spins", "12", "--seed", "42", "--starts", "4", "--tolerance", "1e-7",
        "--max-evaluations", str(cap), "--output-dir", str(output),
        "--depths", *map(str, depths), "--instance-seeds", *map(str, seeds),
    ]
    for path in archives:
        arguments.extend(("--reuse", str(path)))
    if require:
        arguments.extend(("--require-reuse-depths", *map(str, require)))
    if output.exists():
        arguments.append("--resume")
    return arguments


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    source = json.loads((ORIGINAL / "manifest.json").read_text())
    seeds = source["instance_seeds"]
    if source["software_versions"] != software_versions():
        raise SystemExit("The Nix shell versions differ from the original experiment.")
    for _, _, pilot, _ in SETTINGS.values():
        manifest = json.loads((pilot / "manifest.json").read_text())
        if manifest["software_versions"] != source["software_versions"]:
            raise SystemExit(f"The pilot software versions differ for {pilot}.")
    session = EXECUTION / f"timing-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    started = time.monotonic()
    metadata = {"start_utc": now(), "workers_per_study": WORKERS_PER_STUDY, "shards": {}}
    jobs = {}
    for study, (depths, cap, pilot, _) in SETTINGS.items():
        for i in range(WORKERS_PER_STUDY):
            assigned = seeds[i::WORKERS_PER_STUDY]
            label = f"{study}-{i + 1}"
            checkpoint = EXECUTION / label
            args = command(checkpoint, assigned, depths, cap, [pilot])
            with (EXECUTION / f"{label}.log").open("a", encoding="utf-8") as log:
                print(now(), *args, file=log, flush=True)
                jobs[label] = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                                               env=ENVIRONMENT)
            metadata["shards"][label] = {"seeds": assigned, "depths": depths}
    session.write_text(json.dumps(metadata, indent=2) + "\n")
    while jobs:
        for label, process in list(jobs.items()):
            status = process.poll()
            if status is not None:
                seconds = time.monotonic() - started
                metadata["shards"][label].update(return_code=status, elapsed_seconds=seconds)
                session.write_text(json.dumps(metadata, indent=2) + "\n")
                print(f"{label} exited {status} after {seconds:.1f} s", flush=True)
                del jobs[label]
        if jobs:
            time.sleep(2)

    if any(v["return_code"] for v in metadata["shards"].values()):
        raise SystemExit("One or more shards failed. Check the per-shard logs before resuming.")
    for study, (depths, cap, pilot, final) in SETTINGS.items():
        shards = [EXECUTION / f"{study}-{i + 1}" for i in range(WORKERS_PER_STUDY)]
        if study == "higher-depth":
            depths = [1, 2, 3, *depths]
        args = command(final, seeds, depths, cap, [ORIGINAL, pilot, *shards], require=depths)
        with (EXECUTION / f"{study}-assembly.log").open("a", encoding="utf-8") as log:
            print(now(), *args, file=log, flush=True)
            assembly_started = time.monotonic()
            subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, env=ENVIRONMENT, check=True)
            metadata[f"{study}_assembly_seconds"] = time.monotonic() - assembly_started
    metadata.update(end_utc=now(), elapsed_seconds=time.monotonic() - started)
    session.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Completed both ensembles. Timing metadata: {session}", flush=True)


if __name__ == "__main__":
    main()
