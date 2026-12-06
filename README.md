# Spin-glass QAOA

This project studies how circuit depth, the classical optimiser, starting angles and measurement shots affect QAOA on finite Sherrington–Kirkpatrick (SK) spin glasses. Every pair of spins has a seeded Gaussian coupling with mean zero and variance $1/N$, where $N$ is the number of spins. Qiskit simulates the circuit on a CPU, and SciPy tunes its angles using the ideal expected energy. Optional shots sample the final circuit after optimisation. [Model and experimental methods](METHODS.md)

Run the commands below from the directory containing `flake.nix`. The flake pins Python 3.14 and the project dependencies.

## Run one instance

```sh
nix run path:. -- run --spins 12 --depth 2 --instance-seed 0 --optimiser cobyla --shots 1024
```

Use `nix run path:. -- run --interactive` for prompts with defaults. The progress bar shows the current optimiser start, elapsed time and estimated time remaining.

A run saves `summary.txt` and `results.json` in a directory such as `results/sk-12-spins-depth-2-seed-0-cobyla`. When the name is taken, the next run adds `-2`, `-3`, and so on. It also writes these figures as PDF and PNG.

- `energy_trace` shows the expected energy at each circuit evaluation, with the selected start highlighted.
- `result_distribution` shows up to 16 of the most probable bitstrings. Bar heights give probabilities or shot frequencies, and labels above the bars give Ising energies in units of $J$. Frequencies use all shots as the denominator.
- `couplings` shows the sign and magnitude of every bond.

## Run and analyse an investigation

`investigate` runs COBYLA, Nelder–Mead and Powell at each requested depth. The methods share the same SK instances, starting angles and evaluation cap. This example runs 20 instances at depths 1, 2 and 3. For a small pilot, use `--instance-seeds 0 1 --starts 2 --max-evaluations 45` with a different output directory.

```sh
nix run path:. -- investigate --spins 12 --depths 1 2 3 --instance-seeds {0..19} \
  --seed 42 --starts 4 --max-evaluations 300 --output-dir results/sk-depth-study
```

Each completed instance–depth–optimiser case is saved under `runs/`, alongside the study manifest and the SK couplings. To continue an interrupted investigation, repeat the same command with `--resume`. To import compatible results from an earlier study, add `--reuse PATH` for each archive. Adding `--require-reuse-depths 2` requires compatible records for every unfinished depth-two case.

`analyse` reads a completed investigation and samples each saved final circuit. The figures and tables cover depth, optimiser convergence, variation across starting angles, and the effect of shots. The analysis uses the saved angles, so it can run separately from optimisation.

```sh
nix run path:. -- analyse results/sk-depth-study \
  --shots 100 500 1000 4096 --repetitions 30 --measurement-seed 43 \
  --output-dir results/sk-depth-study-analysis
```

Start with `cases.csv` for one row per instance, depth and optimiser, `starts.csv` for individual starts, and `sampling_summary.csv` for shot statistics. The analysis saves paired comparisons, raw trial counts and eight figures in PDF and PNG. The sampling tables distinguish the ideal expected energy, the sampled mean and the lowest sampled energy. [Statistical methods and output formats](METHODS.md#optimisation-analysis)

## Other commands

- `nix run path:. -- study` runs a fixed-depth comparison of the three optimisers and saves `optimisers.csv`, per-case JSON files, a comparison plot and a runtime summary. By default it uses 12 spins, depth two and six instances with seeds 0–5.
- `nix run path:. -- benchmark --spins 12 16 --depths 1 2 3` times single objective evaluations at the requested sizes and depths.

## Command options

Use `nix run path:. -- COMMAND --help` for a command’s help.

### Optimisation settings

| Option | Commands | Default and meaning |
| --- | --- | --- |
| `--spins N` | `run`, `study`, `investigate` | 12 spins. Accepts 2–20. |
| `--depth P` | `run`, `study` | 1 for `run`, 2 for `study`. Depth 0 is available in `run` for the initial uniform state. |
| `--depths P ...` | `investigate` | Required list of distinct positive depths. Include 4 to study depth four. |
| `--instance-seed N` | `run` | Coupling seed. Default 0. |
| `--instance-seeds N ...` | `study`, `investigate` | Distinct non-negative coupling seeds. Defaults to 0–5 for `study` and is required for `investigate`. |
| `--optimiser NAME` | `run` | `cobyla` by default. Also accepts `nelder-mead` and `powell`. |
| `--seed N`, `--starts N`, `--max-evaluations N` | `run`, `study`, `investigate` | Optimiser seed 42, four starting angle sets, and 300 circuit evaluations per start. |
| `--tolerance VALUE` | `investigate` | SciPy stopping tolerance. Default `1e-7`. |
| `--gamma-range LOWER UPPER`, `--beta-range LOWER UPPER` | `investigate` | Uniform starting-angle ranges in radians. Defaults to $[-\pi,\pi]$ for gamma and $[-\pi/2,\pi/2]$ for beta. |
| `--output-dir PATH` | `run`, `study`, `investigate`, `analyse` | Choose a new directory. Required for `investigate` and `analyse`. With `--resume`, use the existing investigation directory. |

### Sampling and figures

| Option | Commands | Default and meaning |
| --- | --- | --- |
| `--shots N` | `run` | Sample count for the final circuit. Omit for an ideal probability plot. |
| `--shots N ...`, `--repetitions N` | `analyse` | Shot counts 100, 500, 1,000 and 4,096. Run 30 trials per count and circuit. |
| `--measurement-seed N` | `run`, `analyse` | Sampling seed. Default 43. |
| `--representative-seed N`, `--representative-depth P`, `--representative-optimiser NAME` | `analyse` | Select the example circuit for figures. Defaults to the smallest instance seed, depth 2 and COBYLA. |
| `--energy-per-spin-threshold VALUE` | `analyse` | Low-energy cutoff for hit-rate statistics. Default `-0.5` in units of $J$ per spin. |
| `--history` | `run` | Include angles and timings for every objective evaluation in the JSON. Energies are always retained. |
| `--diagram FILE`, `--graph FILE` | `run` | Export the bound circuit as TXT, PDF or PNG, or the coupling matrix as PDF or PNG. Repeat a flag to save multiple formats. |
| `--interactive` | `run` | Prompt for settings. |

### Archive and timing options

| Option | Commands | Meaning |
| --- | --- | --- |
| `--resume`, `--reuse PATH`, `--require-reuse-depths P ...` | `investigate` | Continue from checkpoints, import compatible cases from an archive, or require saved cases for the listed depths. |
| `--spins N ...`, `--depths P ...` | `benchmark` | Required lists of sizes and depths to time. |
| `--instance-seed N`, `--repetitions N` | `benchmark` | Coupling seed and number of timed evaluations. Defaults to 0 and 3. |

## Development

```sh
nix develop path:. --command pytest
```

The main entry points are [the circuit](src/spin_glass_qaoa/qaoa.py), [the optimisation loop](src/spin_glass_qaoa/optimizers.py), and [the analysis](src/spin_glass_qaoa/analysis.py).
