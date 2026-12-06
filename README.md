# Spin-glass QAOA

Simulate the Quantum Approximate Optimization Algorithm (QAOA) for fully connected Sherrington–Kirkpatrick (SK) spin glasses with zero external field. Qiskit evolves the statevector on the CPU. SciPy tunes the circuit angles using the ideal expected energy, then optional shots sample the optimised state. [Model and methods](METHODS.md)

## Run one instance

Run the commands from the directory containing `flake.nix`. The Nix flake provides Python 3.14 and the pinned dependencies.

```sh
nix run path:. -- run --spins 12 --depth 2 --instance-seed 0 --optimiser cobyla --shots 1024
```

Use `nix run path:. -- run --interactive` for prompts with defaults. Each run saves a text summary, a JSON record and PDF/PNG figures under `results/`. The figures show the optimisation trace, coupling matrix and up to 16 of the most probable or frequently sampled bitstrings, with their Ising energies.

## Dissertation results

The study compares COBYLA, Nelder–Mead and Powell on the same 20 seeded, 12-spin Hamiltonians, using four shared starting points for each instance and depth.

| Study | Design | Results |
| --- | --- | --- |
| Circuit depth | Depths 1–5, up to 300 objective evaluations per start | [Figures and tables](results/dissertation-sk-final/fixed-budget/) · [Raw runs](results/sk-higher-depth-full/) |
| Optimisation budget | Depth 3, up to 1,000 evaluations per start | [Figures and tables](results/dissertation-sk-final/optimisation-budget/) · [Raw runs](results/sk-budget-full/) |
| Measurement shots | Uniform-state baseline and optimised circuits at depths 1–5, from 1 to 4,096 shots | [Figures, tables and new trials](results/dissertation-sk-final/sampling/) |

Start with the [final report](results/dissertation-sk-final/RESULTS.md) and [principal tables](results/dissertation-sk-final/PRINCIPAL_TABLES.md). The [original depth 1–3 runs](results/dissertation-sk-full-study/), [original measurement records](results/dissertation-sk-full-study-analysis/) and [earlier low-shot trials](results/sk-low-energy-analysis/) provide the archived inputs. Each frozen energy reference comes from the lowest energy recorded for that instance in the original trials.

## Final analysis for the dissertation

Regenerate the figures and tables from the saved runs. These commands write to fresh directories under `reproduced/`. For a comparable CPU timing measurement, run the first command while the machine is otherwise idle.

```sh
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
  nix run path:. -- analyse-depth results/sk-higher-depth-full \
  --output-dir reproduced/fixed-budget

nix run path:. -- analyse-budgets results/dissertation-sk-full-study results/sk-budget-full \
  --output-dir reproduced/optimisation-budget

nix run path:. -- analyse-low-energy \
  results/dissertation-sk-full-study results/dissertation-sk-full-study-analysis \
  --extended-study results/sk-higher-depth-full --output-dir reproduced/sampling
```

The sampling command reuses the original high-shot trials, regenerates the earlier low-shot trials from their seeds, and samples the saved depth-4 and depth-5 circuits. Add `--reuse-sampling results/sk-low-energy-analysis` to reuse the earlier low-shot trials when the recorded source path and settings match.

## Run new investigations

`investigate` saves each completed instance–depth–optimiser case as a checkpoint. To reproduce the two dissertation configurations from the original 20 instances, run the following in Bash or Zsh.

```sh
nix run path:. -- investigate --spins 12 --depths 1 2 3 4 5 --instance-seeds {0..19} \
  --seed 42 --starts 4 --max-evaluations 300 --reuse results/dissertation-sk-full-study \
  --require-reuse-depths 1 2 3 --output-dir reproduced/depth-runs

nix run path:. -- investigate --spins 12 --depths 3 --instance-seeds {0..19} \
  --seed 42 --starts 4 --max-evaluations 1000 --output-dir reproduced/budget-runs
```

Repeat an interrupted command with `--resume`. For a smaller run, choose fewer instance seeds and a fresh output directory. Analyse a new study with `nix run path:. -- analyse STUDY --output-dir ANALYSIS`, replacing `STUDY` and `ANALYSIS` with your paths. Local pilot archives can be kept in the Git-ignored `archived-results/` directory.

## Command options

Use `nix run path:. -- COMMAND --help` for positional inputs and options accepted by a particular command.

| Optimisation option | Commands | Default or meaning |
| --- | --- | --- |
| `--spins N` | `run`, `study`, `investigate` | 12 spins. Accepts 2–20. |
| `--depth P` | `run`, `study` | 1 for `run` and 2 for `study`. Use 0 with `run` for the uniform state. |
| `--depths P ...` | `investigate`, `layerwise` | Required for `investigate`. Defaults to 3 and 4 for `layerwise`. |
| `--instance-seed N` | `run` | Seed for Gaussian couplings. Default 0. |
| `--instance-seeds N ...` | `study`, `investigate`, `layerwise` | Distinct coupling seeds. Defaults to 0–5 for `study` and is required for the others. |
| `--optimiser NAME` | `run` | `cobyla` by default. Also accepts `nelder-mead` and `powell`. |
| `--seed N`, `--starts N`, `--max-evaluations N` | `run`, `study`, `investigate` | Optimiser seed 42, four starting points and 300 objective evaluations per start. |
| `--tolerance VALUE` | `investigate` | SciPy stopping tolerance. Default `1e-7`. |
| `--gamma-range LOWER UPPER`, `--beta-range LOWER UPPER` | `investigate` | Uniform starting-angle ranges in radians. Defaults to $[-\pi,\pi]$ for $\gamma$ and $[-\pi/2,\pi/2]$ for $\beta$. |
| `--output-dir PATH` | All except `benchmark` | Choose a fresh directory. Optional for `run` and `study`. With `--resume`, use the existing study directory. |
| `--resume`, `--reuse PATH`, `--require-reuse-depths P ...` | `investigate` | Resume checkpoints, import compatible saved cases, or require saved cases for specified depths. |

| Analysis or display option | Commands | Default or meaning |
| --- | --- | --- |
| `--shots N` | `run` | Final sample count. Omit for an ideal probability plot. |
| `--shots N ...`, `--repetitions N` | `analyse` | 100, 500, 1,000 and 4,096 shots, with 30 trials per group. |
| `--shots N ...`, `--repetitions N` | `analyse-low-energy` | 1, 5, 10, 20, 50, 100, 500, 1,000 and 4,096 shots, with 100 trials per new group. |
| `--measurement-seed N` | `run`, `analyse`, `analyse-low-energy` | 44 for `analyse-low-energy` and 43 elsewhere. |
| `--representative-seed N`, `--representative-depth P`, `--representative-optimiser NAME` | `analyse` | Example circuit for figures. Defaults to the smallest instance seed, depth 2 and COBYLA. |
| `--energy-per-spin-threshold VALUE` | `analyse`, `analyse-low-energy`, `layerwise` | Supplementary energy cutoff. Default −0.5 $J$ per spin. |
| `--extended-study PATH`, `--reuse-sampling PATH` | `analyse-low-energy` | Include matched higher depths or reuse an earlier low-shot analysis. |
| `--budgets N ...` | `analyse-budgets` | Evaluation counts to summarise. Defaults to 100, 200, 300, 500 and 1,000. |
| `--timing-repetitions N` | `analyse-depth` | Sequential objective timings per instance and depth after one warm-up. Default 5. |
| `--history` | `run` | Include angles and timings for every objective evaluation. Energies are always retained. |
| `--diagram FILE`, `--graph FILE` | `run` | Export a bound circuit (TXT, PDF, PNG) or coupling matrix (PDF, PNG). Repeat a flag for multiple formats. |
| `--interactive` | `run` | Prompt for settings. |
| `--spins N ...`, `--depths P ...` | `benchmark` | Required lists of sizes and depths to time. |
| `--instance-seed N`, `--repetitions N` | `benchmark` | Coupling seed and number of timed evaluations. Defaults to 0 and 3. |

`study` compares the three optimisers at one depth. `layerwise` compares saved random starts with starts built from shallower circuits. `benchmark` times single objective evaluations.

## Development

```sh
nix develop path:. --command pytest
```

See the [circuit](src/spin_glass_qaoa/qaoa.py), [optimisation loop](src/spin_glass_qaoa/optimizers.py) and [analysis](src/spin_glass_qaoa/analysis.py).
