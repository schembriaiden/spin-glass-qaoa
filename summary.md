# QAOA for Sherrington–Kirkpatrick spin glasses

How close does QAOA come to the ground energy across different realisations of the same spin-glass model?
Across ten depths, COBYLA at **depth 8** achieved the lowest mean normalised residual energy and the highest mean probability of measuring a ground state.
Depth 7 gave similar results. Performance deteriorated at depths 9 and 10 under the same limit of 300 evaluations per start.

The study used ideal statevector simulations of 20 independent, fully connected, 12-spin systems with zero external field.
Each system had fixed Gaussian couplings drawn with mean zero and variance $1/N$.
For each system and depth, COBYLA, Nelder–Mead and Powell used the same four sets of starting angles.

The main comparison averages the best expected energy from four starts over the 20 systems.
Shaded bands show 95% bootstrap intervals obtained by resampling whole systems.
Paired comparisons use the energy or probability difference within each system.

## 1. Distance from the ground energy and ground-state probability

[Normalised energy and ground-state probability (PDF)](results/analysis/ground-states/energy_and_fidelity.pdf) · [Ensemble statistics](results/analysis/ground-states/ensemble.csv) · [Individual scores](results/analysis/ground-states/by_instance.csv)

![Mean normalised residual energy and ground-state probability versus depth](results/analysis/ground-states/energy_and_fidelity.png)

The 20 Hamiltonians have different energy ranges.
For each Hamiltonian $i$, we express the difference between the optimised expected energy and the ground energy as a fraction of its full energy range.

$$
x_i = \frac{\langle H_i\rangle-E_{\min,i}}{E_{\max,i}-E_{\min,i}},
\qquad
\bar{x} = \frac{1}{20}\sum_{i=1}^{20}x_i.
$$

A score of **0** means that all probability lies at the ground energy.
A score of **1** means that all probability lies at the highest energy.
The left panel shows the mean of the individual scores.
The mean score for COBYLA fell from 0.1474 at depth 5 to **0.1237 at depth 8** (95% interval 0.1146–0.1324), compared with 0.5014 for uniform sampling.
The depth-8 scores ranged from 0.0887 to 0.1505 across the 20 Hamiltonians.

| Depth | COBYLA | Nelder–Mead | Powell | COBYLA ground-state probability per shot |
|---:|---:|---:|---:|---:|
| 1 | 0.2656 | 0.2656 | 0.2656 | 1.98% |
| 2 | 0.2000 | 0.1872 | 0.2357 | 4.93% |
| 3 | 0.1857 | 0.1674 | 0.2100 | 6.32% |
| 4 | 0.1636 | 0.1537 | 0.1900 | 8.72% |
| 5 | 0.1474 | 0.1777 | 0.1687 | 10.75% |
| 6 | 0.1401 | 0.1623 | 0.1755 | 11.55% |
| 7 | 0.1254 | 0.1655 | 0.1807 | 13.76% |
| 8 | **0.1237** | 0.3077 | 0.2207 | **14.75%** |
| 9 | 0.1723 | 0.4799 | 0.4262 | 12.23% |
| 10 | 0.1942 | 0.4775 | 0.4394 | 10.22% |

The right panel measures the probability of obtaining any ground-state configuration in one measurement.
For a pure QAOA state, this is the sum of the squared overlaps with the ground-state bitstrings.
Depth-8 COBYLA gave a mean probability of **14.75%** (95% interval 11.24–18.43%), compared with 0.0488% for uniform sampling.

The two measures can rank instances differently.
At depth 5 with COBYLA, seed 17 had the smallest residual energy score (0.0951) but the lowest ground-state probability (5.34%).
Seed 9 had a larger score (0.1840) and the highest ground-state probability (27.73%).
The expectation depends on the entire energy distribution, while only the probability at its minimum contributes to ground-state recovery.

## 2. Ground-state configurations for each Hamiltonian

[All 20 Hamiltonians (PDF)](results/analysis/ground-states/energy_by_instance.pdf) · [Energy extrema, degeneracies and bitstrings](results/analysis/ground-states/ground_states.csv)

![Expected energy by depth for each of the 20 Hamiltonians, with both ground-state bitstrings and the exact ground energy](results/analysis/ground-states/energy_by_instance.png)

After optimisation we checked the energies of all 4,096 configurations for each Hamiltonian.
Each dashed line marks that system's minimum energy. The two bitstrings below it both attain that energy.
For example, seed 0 has ground energy −6.802582 J at `010000000010` and `101111111101`.

All 20 systems had exactly two ground-state configurations.
In zero external field, reversing every spin leaves each product $s_i s_j$ unchanged, so a configuration and its complement always have equal energy.
Counting the configurations at the minimum establishes the degeneracy. Their combined measurement probability gives the ground-state subspace fidelity.

## 3. Expected energy versus circuit depth (1–10)

[Expected energy at depths 1–10 (PDF)](results/analysis/fixed-budget/01_energy_vs_depth.pdf)

![Mean best expected energy at depths 1 to 10 for each optimiser](results/analysis/fixed-budget/01_energy_vs_depth.png)

At depth 1, each optimiser searched over just two angles, $\gamma$ and $\beta$.
For every Hamiltonian, all three found the same best expected energy to within $7.2\times10^{-14}J$ across their four starts.
The three curves therefore overlap at **−3.409835 J**.
Different angles can give the same energy. For example, reversing both angle signs complex conjugates the QAOA state, leaving its measurement probabilities unchanged.

The [individual searches](results/analysis/fixed-budget/starts.csv) differed.
Averaging the best energy from **every** start at depth 1 gave −2.791 J for COBYLA, −2.651 J for Nelder–Mead and −2.740 J for Powell.
The graph instead retains the best start on each Hamiltonian before averaging across the 20 Hamiltonians.

Nelder–Mead achieved the lowest mean energies at depths 2, 3 and 4. COBYLA led at depths 5–10.
The lowest mean best expected energy was **−5.487 J at depth 8** with COBYLA.
Depth 8 improved on depth 7 for ten Hamiltonians and performed worse for the other ten.
The paired mean difference of −0.041 J (95% interval −0.228 to +0.138 J) leaves the ordering of these two depths uncertain.

By depth 10 the mean energy with COBYLA had risen to −4.434 J, a paired increase of 1.054 J from depth 8 (95% interval 0.374 to 1.888 J).
Several instances contributed large increases. For seed 2, for example, the best expected energy rose from −6.47 J to −0.43 J.
Nelder–Mead and Powell reached mean energies of only −0.338 J and −0.898 J at depth 10.

Setting both angles in each extra layer to zero reproduces a shallower circuit, so the theoretical minimum cannot increase with depth.
At depth 10 the optimisers searched over 20 angles with the same budget available for two angles at depth 1.
All 1,200 starts at depths 6–10 used all 300 evaluations.
The results describe the search under these particular starting conditions and budget. They do not establish an optimal depth for QAOA in general.

[Paired comparisons](results/analysis/fixed-budget/paired_differences.csv) · [Convergence](results/analysis/fixed-budget/02_optimisation_convergence.pdf) · [Cost per evaluation](results/analysis/fixed-budget/09_computational_cost_vs_depth.pdf)

## 4. Optimisation budget at depth 3

[Depth-3 budget comparison (PDF)](results/analysis/optimisation-budget/B_optimisation_budgets_p3.pdf)

![Mean and best performance across four starts as the evaluation budget increases](results/analysis/optimisation-budget/B_optimisation_budgets_p3.png)

This separate experiment held the circuit depth at 3 and varied the evaluation budget.
The curves show the lowest expected energy reached so far as the evaluation budget increases.
The left panel averages the four starts for each system.
The right panel and the table below use the best of the four starts.

| Evaluations per start | COBYLA | Nelder–Mead | Powell |
|---:|---:|---:|---:|
| 100 | **−4.339 J** | −3.768 J | −3.590 J |
| 300 | −4.556 J | **−4.839 J** | −4.222 J |
| 1,000 | −4.747 J | **−5.075 J** | −4.684 J |

COBYLA led at 100 evaluations. At 1,000 evaluations, Nelder–Mead achieved a mean energy 0.328 J lower than COBYLA (paired 95% interval 0.134 to 0.539 J).
Powell gained the most from extending the budget from 300 to 1,000 evaluations, improving by 0.462 J.

## 5. Sensitivity to initial angles at depths 1–10

[Starting-angle sensitivity (PDF)](results/analysis/fixed-budget/04_starting_angle_sensitivity.pdf)

![Individual starts on one spin glass and the average energy range across starts for all 20 systems](results/analysis/fixed-budget/04_starting_angle_sensitivity.png)

For seed 0 at depth 10, COBYLA reached −4.984 J from the first starting point and −0.251 J from the third.
The right panel shows the difference between the best and worst starts within each system, averaged over the 20 systems.

A small range can also arise when all four searches perform poorly.
At depth 10, Nelder–Mead had a mean range of only 0.131 J, yet its mean best energy was close to the uniform expectation of zero.
The four seeded angle streams were shared across Hamiltonians, so the results may depend on those particular starting points.

## 6. Energy probability distributions at depths 1–10

[Energy distributions (PDF)](results/analysis/sampling/E_energy_cdf.pdf)

![Energy probability distributions and cumulative probabilities for uniform and optimised states](results/analysis/sampling/E_energy_cdf.png)

The initial uniform state assigns equal probability to all 4,096 spin configurations.
More configurations have energies near zero than at the extremes, so the grey energy distribution peaks near zero.
The first group of panels covers depths 1–5 and the second covers depths 6–10.
Each column represents one optimiser. In each group, the upper row shows how probability is distributed across energy intervals.

The lower row shows the cumulative probability of measuring an energy at or below a given threshold.
For example, the height of each curve at −5 J gives the mean probability of observing an energy of −5 J or lower in a single measurement.

## 7. Repeated sampling at depths 1–10

[Empirical reference hit probabilities (PDF)](results/analysis/sampling/D_empirical_reference_hit.pdf)

![Probability of reaching the fixed reference at least once as the number of shots increases](results/analysis/sampling/D_empirical_reference_hit.png)

Each system’s reference was the lowest energy observed in its original sampling trials.
These references remained fixed throughout the comparison. The subsequent check of all configurations confirmed that **all 20 original references matched their respective ground energies**.
The lines give the probability of observing that energy or lower at least once, calculated from the statevector.
Open circles show the frequencies recorded in repeated sampling trials.

| State | Predicted hit within 10 shots | Recorded hit within 10 shots | Predicted hit within 100 shots |
|---|---:|---:|---:|
| Uniform | 0.49% | 0.35% | 4.77% |
| Depth 4, Nelder–Mead | 59.91% | 59.90% | 99.73% |
| Depth 5, COBYLA | 63.39% | 62.90% | 99.94% |
| Depth 6, COBYLA | 66.52% | 66.85% | 99.97% |
| Depth 7, COBYLA | 71.33% | 71.10% | 99.94% |
| Depth 8, COBYLA | **72.14%** | **71.85%** | 99.91% |
| Depth 9, COBYLA | 61.23% | 61.85% | 90.09% |
| Depth 10, COBYLA | 56.71% | 56.30% | 85.71% |

If one shot has probability $q$ of hitting the target, the chance of at least one hit in $m$ independent shots is $1-(1-q)^m$.
We calculated this for each system before averaging.
The clearest separation occurs at low shot counts, before the strongest curves approach 100%.

At depth 8, COBYLA reached a ground state in 71.85% of the ten-shot trials, close to the statevector prediction of 72.14%.
The predicted probabilities ranged from 39.01% to 98.76% across the 20 Hamiltonians.
At depth 10 the corresponding mean fell to 56.71%.
The extension reused the original sampling results and added 100 independent trials per shot count for each selected state at depths 6–10.

[Sampling statistics](results/analysis/sampling/shot_summary.csv) · [Lowest energy versus shots](results/analysis/sampling/C_lowest_energy_vs_shots.pdf) · [Measurement uncertainty](results/analysis/sampling/F_sampled_mean_error.pdf)

These results describe the sampled 12-spin, zero-field Gaussian SK systems. They cannot establish success on every spin glass or at larger sizes.
The comparison with uniform sampling describes the measurement efficiency of the prepared states.
It excludes the cost of optimising the angles, so it cannot establish a computational speedup.

[Optimisation statistics](results/analysis/fixed-budget/optimisation_summary.csv) · [Budget statistics](results/analysis/optimisation-budget/budget_summary.csv) · [Methods](METHODS.md)
