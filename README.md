# Spin-glass QAOA

Simulate the Quantum Approximate Optimization Algorithm (QAOA) for fully connected Sherrington–Kirkpatrick (SK) spin glasses with zero external field. Qiskit evolves the statevector on the CPU. SciPy tunes the circuit angles using the ideal expected energy, then optional shots sample the optimised state. [Model and methods](METHODS.md)

## Run one instance

Run the commands from the directory containing `flake.nix`. The Nix flake provides Python 3.14 and the pinned dependencies.

```sh
nix run path:. -- run --spins 12 --depth 2 --instance-seed 0 --optimiser cobyla --shots 1024
```

Use `nix run path:. -- run --interactive` for prompts with defaults. Each run saves a text summary, a JSON record and PDF/PNG figures under `results/`. The figures show the optimisation trace, coupling matrix and up to 16 of the most probable or frequently sampled bitstrings, with their Ising energies.

## Dissertation results

Start with the [illustrated summary](summary.md). The study compares COBYLA, Nelder–Mead and Powell on the same 20 seeded, 12-spin Hamiltonians. Each optimiser receives the same four starting points for each instance and depth.

| Saved data | Contents |
| --- | --- |
| [sk-depths-1-10](results/sk-depths-1-10/) | 600 cases at depths 1–10, up to 300 objective evaluations per start |
| [sk-budget-full](results/sk-budget-full/) | 60 cases at depth 3, up to 1,000 evaluations per start |
| [analysis](results/analysis/) | Figures, tables, timings, energy distributions and measurement trials |

Each raw study has a manifest, the 20 Hamiltonians in `instances.json` and one JSON checkpoint per instance, depth and optimiser in `runs/`. The checkpoints contain all four starts. Historical `reused_from` paths identify where a run originated. The analyses read the local checkpoints directly.

### Figures and tables

- [Fixed budget](results/analysis/fixed-budget/) covers expected energy, convergence, initial angles and CPU cost at depths 1–10.
- [Ground states](results/analysis/ground-states/) gives the normalised residual energy, ground-state probability and minimum-energy bitstrings for each instance.
- [Optimisation budget](results/analysis/optimisation-budget/) compares the depth-3 histories at 100, 200, 300, 500 and 1,000 evaluations per start.
- [Sampling](results/analysis/sampling/) compares the uniform state and the 600 optimised states at nine shot counts. The [original measurements](results/analysis/sampling/original/) determine the frozen references and include a [representative bitstring plot](results/analysis/sampling/original/07_bitstring_probabilities.pdf).

## Reproduce the analyses

These commands read the saved checkpoints and write to fresh directories under `reproduced/`. Run the depth analysis on an otherwise idle machine for comparable CPU timings.

```sh
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
  nix run path:. -- analyse-depth results/sk-depths-1-10 --output-dir reproduced/fixed-budget

nix run path:. -- analyse-budgets results/sk-depths-1-10 results/sk-budget-full \
  --output-dir reproduced/optimisation-budget

nix run path:. -- analyse-low-energy results/sk-depths-1-10 results/analysis/sampling/original \
  --reuse-sampling results/analysis/sampling --output-dir reproduced/sampling

nix develop path:. --command env PYTHONPATH=src python -m spin_glass_qaoa.ground_states \
  --output-dir reproduced/ground-states
```

The sampling command reconstructs the distributions and reuses the saved trial summaries. Omit `--reuse-sampling` to regenerate the 486,000 subsequent trials from their seeds. Both modes retain the 21,600 original trials at depths 1–3. The ground-state command reads all 620 saved distributions, including 20 uniform states. Add `--sampling reproduced/sampling` to analyse newly reproduced distributions.

## Run new investigations

The following commands repeat the full angle searches from scratch. To reproduce the figures alone, use the analysis commands above.

```sh
nix run path:. -- investigate --spins 12 --depths {1..10} --instance-seeds {0..19} \
  --seed 42 --starts 4 --max-evaluations 300 --output-dir reproduced/depth-runs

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
| `--reuse-sampling PATH` | `analyse-low-energy` | Reuse compatible measurements from a saved sampling analysis. |
| `--budgets N ...` | `analyse-budgets` | Evaluation counts to summarise. Defaults to 100, 200, 300, 500 and 1,000. |
| `--instances FILE`, `--sampling PATH` | `ground_states` module | Override the saved Hamiltonians and sampling directory. |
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
