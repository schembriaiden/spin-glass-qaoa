# SK QAOA investigation

## Experimental design

The experiment keeps the physical model and system size fixed while varying circuit depth and the classical angle optimiser. Each instance has one seed and $N(N-1)/2$ independent Gaussian couplings with mean zero and variance $1/N$. Couplings are quenched and fixed throughout every run on that instance. The simulations use zero local fields and $J=1$ as the energy unit.

We use $H_C=-\sum_{i<j}J_{ij}Z_iZ_j$, $H_M=\sum_i X_i$, and start in $|+\rangle^{\otimes N}$. Each layer applies $R_{ZZ}(-2\gamma J_{ij})$ for each pair and $R_X(2\beta)$ for each spin. Angles are stored in radians in layer order $(\gamma_1,\beta_1,\ldots,\gamma_p,\beta_p)$. The rightmost bit of a Qiskit bitstring is qubit zero. Qubit value 0 maps to spin +1 and value 1 maps to spin −1.

The CPU statevector simulator binds a prepared circuit for each trial angle vector and evaluates its energy from a cached sparse Pauli observable. The main optimisation uses ideal expectations throughout. It represents the Hamiltonian as sparse Pauli terms and evolves the state gate by gate. On a zero-field SK instance, logical gate counts are $N$ Hadamards, $pN$ mixer rotations and $pN(N-1)/2$ two-qubit rotations. These are counts before hardware transpilation. Equal evaluation budgets control the number of objective calls, with more gates per evaluation at greater depth.

## Angle optimisation and original records

Use 20 coupling seeds from 0 to 19, depths 1–10 and four initial angle sets per case. Optimiser seed 42 produces four per-start seeds through NumPy `SeedSequence.spawn`. Each start independently draws interleaved angles from uniform ranges $[-\pi,\pi]$ for gamma and $[-\pi/2,\pi/2]$ for beta. The same seed stream is used for every instance and method. Draws at different depths share a prefix and differ in dimension. The gamma range specifies initial sampling only. The optimiser angles are unbounded.

The objective wrapper enforces a hard cap of 300 attempted evaluations per start. SciPy also receives `maxiter` for COBYLA and `maxfev` for Nelder–Mead and Powell. COBYLA's internal limit is raised to its minimum legal initial simplex budget when necessary, and the wrapper still enforces the requested cap. All three receive `tol=1e-7`. SciPy applies this to its method-specific controls, including COBYLA's trust-region tolerance, Nelder–Mead's `xatol` and `fatol`, and Powell's `xtol` and `ftol`. Their other settings use the pinned SciPy defaults. A start can terminate early. Histories and the recorded best point include every valid evaluation under the cap. The separate final fields store SciPy's return value when available. The final objective evaluation and the optimiser return value are separate measurements.

The archive importer checks the Hamiltonian, depth, simulator, optimiser settings, starting angles and seeds, and the best point against the retained objective histories. It copies compatible records into a fresh output directory with source provenance. Historical records can supply the initial, last evaluated and best energies. Where they lack a separate SciPy return value, the corresponding final fields are blank. Their package versions may also be unavailable. Reusing an archive is explicit. `--require-reuse-depths 2` requires all depth-two records and validates them before starting a fresh investigation.

The [fixed-budget study](results/sk-depths-1-10/) contains all 600 cases from the original 1–5 and 6–10 archives. The 180 cases from depths 1–3 also appeared in the original sampling study. Their optimisation histories and settings agreed exactly after excluding the archive location. Each case contributes once.

## Optimisation analysis

The experimental unit is the SK instance. The primary endpoint is the lowest expected energy found across the four starts for each instance, depth and optimiser. Report evaluation counts and time with energy. A budget exit records performance within the cap. The theoretical depth-$p+1$ ansatz contains depth $p$ by setting the last two angles to zero. A finite-budget search can return a higher energy at the greater depth.

- `cases.csv` records energy per instance, energy per spin, logical gates, total calls and runtime, and the mean, median, standard deviation and range of best energies across starts.
- `starts.csv` keeps each start's initial, last evaluated, solver-returned and best energies, as available. The JSONs keep every objective call and the angles at that call.
- `optimisation_summary.csv` aggregates per-instance outcomes. `paired_differences.csv` and `paired_instances.csv` compare depths within each optimiser and optimisers within each depth. `depth_optimiser_interactions.csv` summarises how the paired difference between two optimisers changes with depth.
- `convergence.csv` averages the running best curve across starts within each instance, then across instances. If a start finishes early, its best value carries forward when reporting performance at a larger allowed budget. Actual objective histories and evaluation counts retain their original lengths.

Mean intervals use a percentile bootstrap with 2,000 resamples of whole SK instances and seed 2026. Paired comparisons resample per-instance differences. Convergence intervals are pointwise. With very few instances, including the pilot, these intervals are descriptive. Initial-angle sensitivity measures reliability across the specified random starts and describes the chosen starting-angle distribution.

## Measurement analysis

The analysis selects the circuit with the lowest exact expected energy across starts in each instance/depth/optimiser case. It reconstructs that circuit once from the saved angles and validates its expected energy to an absolute tolerance of (10^{-10}J). It evaluates the diagonal classical energies once per instance for measurement analysis and the energy histogram. The optimiser itself uses a sparse Pauli observable and does not enumerate a table of classical energies. The separate ground-state analysis extracts the minimum after the optimisation is complete.

Use independent trials for each shot count, by default 30 trials at 100, 500, 1,000 and 4,096 shots. Each trial seed is derived from the measurement seed, instance seed, depth, optimiser index, shot count and trial number. Draws sample the same optimised state probabilities for every shot count. The sampled mean standard error uses the sample variance divided by shot count. The statevector prediction uses the variance of the energy distribution divided by shot count. In both cases the standard error is the square root of that quantity. Compare repeated trial averages within each circuit before aggregating across SK instances. Independent trials need not produce a monotonically falling observed minimum. The expected minimum over repeated draws can improve as the shot count grows.

Report statevector expectation, shot-based mean and lowest observed energy separately. The default low-energy event is $E/N\leq -0.5J$, a declared absolute threshold. It can be changed explicitly with `--energy-per-spin-threshold`. The output gives the state's exact probability at or below the threshold and the fraction of trials in which such a configuration was observed.

`sampling_trials.csv` stores trial metrics, all tied best bitstrings and sampling seeds. `sampling_trials.jsonl.gz` also stores sparse `[basis_index, count]` pairs, where the base-two representation padded to (N) bits is the Qiskit bitstring. `sample_energies.jsonl.gz` maps each observed basis index to its energy within its physical instance. `sampling_by_circuit.csv` groups independent trials, and `sampling_summary.csv` aggregates across instances.

Figures 1–8 are saved as PDF and PNG in the analysis directory. Figure 3 shows one best output per SK instance. Figure 4 also shows the individual starts of a preselected representative. Figure 6 uses a representative circuit's exact expectation as the reference and plots the ensemble mean RMS error in a separate panel. Figure 7 displays at most 16 bitstrings ordered by probability and reports the total probability included. Figure 8 compares the representative optimised state's energy distribution with the initial QAOA uniform superposition using common energy bins. The default representative uses the smallest study seed, depth two and COBYLA. Override these explicitly before inspecting outcomes if a different representative is needed.

This study addresses ideal finite-size QAOA under a fixed search budget. A structured warm-start method, different depths beyond the configured set, hardware noise and other physical models would be distinct experiments.

## Uniform reference and small-shot measurements

For the unoptimised reference at depth $p=0$, the Hadamards prepare $|+\rangle^{\otimes N}$. Each of the $2^N$ bitstrings has probability $2^{-N}$. Its energy expectation is zero because every $Z_iZ_j$ term has zero expectation in this state. No angle search is needed. The comparison uses the best expected-energy point from each saved optimiser case. Reconstructed probabilities must reproduce the archived expected energy to an absolute tolerance of $10^{-10}J$.

The original measurement table supplies a frozen empirical reference $E_{\mathrm{ref}}^{(i)}$ for each instance $i$. It is the smallest energy actually recorded in the original trials. It has no role in angle optimisation or state selection. The extension records the source trial, seed and bitstrings for each reference, and records any newly observed lower energies separately. For this reference, the single-shot hit probability is $q_i=\sum_{E_i(x)\le E_{\mathrm{ref}}^{(i)}}P_i(x)$, with a $10^{-10}J$ tolerance for energy ties. The probability of a hit within $m$ independent shots is $1-(1-q_i)^m$. For a target probability $P$, the required shots are $\lceil\log(1-P)/\log(1-q_i)\rceil$. At $q_i=0$ the target is unreachable, and at $q_i=1$ it takes one shot. All nonlinear calculations are performed for each instance before averaging. A median of the per-instance shot requirements describes a typical instance at the chosen target.

The new shot counts are 1, 5, 10, 20 and 50. Each new circuit–shot group uses 100 independent trials by default. The optimiser states reuse the 30 original trials at each original shot count. Uniform and newly simulated states use 100 trials at those counts as well. This difference changes the sampling precision of an empirical estimate. Analytical comparisons use the same exact distribution for every shot count. Full CDFs and probability masses are saved per instance. For a discrete energy with ordered levels $E_j$, the minimum of $m$ shots satisfies $\Pr(\min > E_j)=(1-F(E_j))^m$. This gives the analytical mean minimum by summing $E_1+\sum_j (E_{j+1}-E_j)(1-F(E_j))^m$. The analytical standard error of the sampled mean is $\sigma_E/\sqrt{m}$, with $\sigma_E$ computed from that state's exact energy variance. RMS estimates are calculated within each state before averaging over instances. Figures show the empirical RMS and analytical standard error on logarithmic axes, and label the whole-instance bootstrap intervals. The provisional cutoff $E/N\le -0.5J$ is a supplementary measure.

Global spin reversal sends $s_i$ to $-s_i$ and leaves every interaction $s_i s_j$ invariant. The corresponding operator $X^{\otimes N}$ fixes the uniform state and commutes with the cost and mixer Hamiltonians. Complementary bitstrings therefore share both their energies and their ideal probabilities. The extension checks this symmetry and uses the lowest sampled reference as an empirical comparison. The measured improvement describes the prepared state's distribution under ideal sampling.

## Optimisation budgets and higher depth

The original 300-evaluation study remains the primary fixed-budget comparison. The extension applies a hard limit of 1,000 actual evaluations to each matched depth-three start. Report the running minimum of each realised trajectory at 100, 200, 300, 500 and 1,000 evaluations. If a run stops early its best observed value is carried forward, and its actual evaluation count is retained. The prefix comparison checks both angles and energies against each original run to an absolute tolerance of $10^{-10}$. Agreement is checked independently of which curve reaches the best energy. Since the budget enters SciPy's stopping controls, prefix equivalence is an empirical finding for the tested starts. Treat differing trajectories as separate, matched trajectories.

The budget tables separate the mean and best of the four starts and keep each SK instance as the observational unit. At a per-start budget of 300, a best-of-four result can require 1,200 total evaluations. Cumulative objective runtime is measured from evaluation durations. Each extended run's wall-clock optimisation duration is reported separately. Reaching the cap describes resource use. It provides no evidence that a true minimum has been reached.

At every depth, the simulator uses the same $R_{ZZ}(-2\gamma J_{ij})$ and $R_X(2\beta)$ conventions, fixed Hamiltonians, shared seeded starts and 300-evaluation budget as the original comparison. Twelve fully connected spins give 66 logical $R_{ZZ}$ gates per layer, plus 12 mixer gates and 12 initial Hadamards. These counts describe the logical circuit before compiling to a machine's native gates or connectivity. Compare elapsed times separately from objective counts, because objective cost increases with depth.

## Layerwise angle initialisation

For each optimiser, the zero-layer strategy appends $(\gamma,\beta)=(0,0)$ to the best point of each matching shallower start. The appended cost and mixer gates both act as the identity. The simulation verifies equality up to global phase and agreement of the initial expected energies, then allows all angles to vary. Random and layerwise strategies have equal target-depth budgets, and each shallow optimisation's evaluation count and runtime are included in the end-to-end costs. The convergence figure reports only target-depth evaluations. Use the paired energy and cost tables to distinguish reusing previously available angles from spending the full optimisation cost to obtain them. The shallow parents are matched by optimiser and instance, so the resulting warm starts can differ between optimisers.

## Full-ensemble comparisons and timing

Both experiments use the same 20 stored Hamiltonians. In the fixed-budget experiment, depths 1–10 each retain the original limit of 300 objective calls per start. In the budget experiment, depth stays at 3 and the trajectories can use up to 1,000 calls per start. The final depth figures use the fixed-budget experiment. The budget figures and budget-dependent optimiser comparisons use the second experiment. For each optimiser contrast and depth contrast, form the difference within each instance before calculating its ensemble mean and 95% percentile bootstrap interval. Each bootstrap resamples the 20 complete matched instances. Shot-count targets are summarised with the median and its instance-bootstrap interval among states for which the target is reachable. The empirical sampling-error exponent is estimated by fitting log RMS error to log shot count separately for each instance and setting, then averaging the exponents across instances. These intervals describe variation over the sampled Hamiltonians. Use them as descriptive intervals for the tested comparisons.

The final cost figure compares a separate sequential CPU timing experiment. For each of the 20 instances and each depth, warm up the simulator and time five objective calls at the first saved starting point. Alternate the depth order across instances. Each point is the mean of the per-instance median times. This isolates objective cost from the optimisers' differing evaluation counts. The raw optimisation runtimes include SciPy overhead, and the [historical timing record](results/analysis/runtime-depths-4-5-and-budget.json) covers the original depth 4–5 and budget runs and their analyses. Concurrent elapsed times for individual starts can overlap, so their sum and the time it took the full study to finish are different measurements.

## Ground-state analysis of the fixed-budget circuits

The reference check takes place after the selection of the best expected-energy start, using the original 20 Hamiltonians, depths 1–10 and 300 evaluations per start.
For each saved Hamiltonian $H_i$, the Ising energy of each of the $2^{12}$ computational basis configurations gives its corresponding eigenvalue because the cost Hamiltonian is diagonal.
We check the sorted energy levels against the archived distributions, including the uniform baseline.
This finite-size enumeration scales exponentially in the number of spins and is separate from the angle search.

For each instance with a nonzero spectral range, define the normalised residual energy

$$
x_i = \frac{\langle H_i\rangle - E_{\min,i}}{E_{\max,i} - E_{\min,i}}.
$$

The expectation is a probability-weighted average of energies between the two extrema, so $0\leq x_i\leq1$.
For a single bitstring, substituting its Ising energy gives the corresponding configuration score.
The circuit score averages those configuration scores over the full state distribution.
The reported mean gives each Hamiltonian equal weight after normalisation.
When the entire spectrum is constant the denominator vanishes and the score is undefined.

Let $G_i$ contain all bitstrings at the ground energy, using an absolute tolerance of $10^{-10}J$ for numerical ties.
The degeneracy is $|G_i|$.
For the pure simulated state we use the squared overlap with the ground-state subspace,

$$
F_i=\langle\psi_i|\Pi_{G_i}|\psi_i\rangle
=\sum_{z\in G_i}|\langle z|\psi_i\rangle|^2.
$$

The archive already sums the probabilities of configurations with equal energies.
We sum the probability mass at the minimum, verify each expected energy and compare the probability with the original hit rate wherever the original reference equals the minimum.
The 95% intervals use 2,000 bootstrap resamples of the 20 matched systems with seed 2026.
The normalised residual and probability describe the selected states under ideal simulation. Neither the ground energies nor the probabilities determined the starting angles, the optimiser objective or the selected start.

## Interpreting the depth and sampling data

No angles from shallower optimisations are supplied to the main depth searches. Depth 10 has 20 adjustable angles and 660 logical two-qubit cost gates. The 95% intervals are pointwise across Hamiltonians. Selecting the lowest mean from ten depths is an exploratory comparison within this ensemble.

The ground-state analysis uses the same archived energy distributions for all ten depths. The sampling analysis reconstructs those distributions from the saved angles. The energy distribution figure separates depths 1–5 and 6–10 to keep the curves legible.

The [sampling archive](results/analysis/sampling/) contains 507,600 trials. Each trial belongs to one of the following groups.

| States | Shots per trial | Repetitions per group | Trial records |
| --- | --- | ---: | ---: |
| Depths 1–3, original measurements | 100, 500, 1,000, 4,096 | 30 | 21,600 |
| Depths 1–3, low-shot measurements | 1, 5, 10, 20, 50 | 100 | 90,000 |
| Uniform state and depths 4–10 | All nine shot counts | 100 | 396,000 |

The original trial counts and reference inputs are in `original/`. The remaining trials are stored in `trials-p0.jsonl.gz` through `trials-p10.jsonl.gz`, where depth 0 denotes uniform sampling. In the published `shots_by_state.csv`, the source column describes when each measurement group entered the analysis. The initial high-shot trials are labelled `archive`, earlier groups through depth 5 are labelled `prior_analysis`, and the depth 6–10 groups are labelled `new`. Reusing the published summaries labels all subsequent groups `prior_analysis` in the reproduced table.
