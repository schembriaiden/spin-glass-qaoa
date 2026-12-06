# Final SK QAOA results

Both studies cover all 20 original, matched 12-spin Sherrington–Kirkpatrick Hamiltonians. Each optimiser received the same four starts for a given instance and depth. The depth comparison used 300 evaluations per start at depths 1–5. The separate budget comparison held depth at 3 and allowed 1,000 calls per start. Figures and tables select the lowest **expected** energy across the four starts for each instance, unless labelled as means across starts. A best-of-four result at the 300-call limit can use 1,200 objective evaluations.

[Principal quantitative tables](PRINCIPAL_TABLES.md) · [Measured runtimes](runtime.json) · [Data validation](validation.json) · [Methods](../../METHODS.md)

## Circuit depth and the classical search

The lowest ensemble mean at the fixed 300-call budget was **−5.134 J with depth-5 COBYLA**. At depth 4, Nelder–Mead had the lowest mean at **−5.037 J**. Moving from depth 4 to 5 improved COBYLA by **0.237 J** (95% paired interval for the improvement 0.125–0.367 J) and Powell by **0.318 J** (0.182–0.479 J). Nelder–Mead's mean energy rose by **0.339 J** (0.137–0.565 J). At depth 5, COBYLA's best-of-four energies were lower on average than those of Nelder–Mead by 0.436 J (0.232–0.652 J) and Powell by 0.311 J (0.205–0.409 J).

At greater depth the circuit can represent every solution available at the previous depth by appending an identity layer with both angles set to zero. Consequently, the theoretical minimum expectation is non-increasing with depth. The observed energy increases are features of the finite-budget optimisation. The number of angles increased from 2 to 10 and the logical two-qubit gate count from 66 to 330. All 240 starts at each of depths 4 and 5 reached the cap. The mean range across starting angles widened from depth 3 to depth 5 for all three optimisers. For COBYLA it rose from 4.06 J to 4.86 J. The combination of wider starting-angle sensitivity, greater per-call cost and the Nelder–Mead reversal supports an expressiveness–optimisation trade-off in this ensemble.

The controlled CPU benchmark used five timed objective calls after a warm-up for each instance and depth. Its mean per-instance median rose from **5.92 ms at depth 1** to **20.57 ms at depth 5**, about **3.47 times** the cost per call. The fixed-budget depth comparison contains 308,647 recorded calls, including the original results and the reused pilots.

[Depth comparison](fixed-budget/01_energy_vs_depth.pdf) · [Convergence](fixed-budget/02_optimisation_convergence.pdf) · [Per-instance energies](fixed-budget/03_per_instance_energies.pdf) · [Initialisation sensitivity](fixed-budget/04_starting_angle_sensitivity.pdf) · [CPU timing and gate counts](fixed-budget/09_computational_cost_vs_depth.pdf) · [Paired energy contrasts](fixed-budget/paired_differences.csv)

## Increasing the budget at depth 3

All **240 archived prefixes** reproduced within an absolute tolerance of $10^{-10}$ in both angles and energies. The comparison used all evaluations actually saved in the original prefix, including the one start that stopped before 300. The best-of-four means at 100 evaluations favoured COBYLA over Nelder–Mead by **0.572 J** (0.323–0.824 J). At 200 evaluations the mean ranking had switched, with a paired interval that still crossed zero. At 1,000 calls, Nelder–Mead led COBYLA by **0.328 J** (0.134–0.539 J) and Powell by **0.391 J** (0.272–0.522 J).

From 300 to 1,000 calls, the paired mean energy improved by **0.191 J** for COBYLA (0.058–0.359 J), **0.235 J** for Nelder–Mead (0.116–0.369 J), and **0.462 J** for Powell (0.295–0.635 J). Powell gained the most from extra evaluations. Its residual difference from COBYLA at 1,000 was 0.063 J, with a paired interval from −0.114 to +0.223 J. At 1,000 calls, COBYLA, Nelder–Mead and Powell reached the cap in 64, 45 and 33 starts out of 80, respectively. Their remaining starts met the respective SciPy stopping conditions. The extended study recorded 209,476 actual calls, including the reused pilot.

[Budget curves](optimisation-budget/B_optimisation_budgets_p3.pdf) · [Matched optimiser contrasts](optimisation-budget/paired_optimisers_by_budget.csv) · [Prefix comparison](optimisation-budget/archived_prefix_comparison.csv) · [Termination status](optimisation-budget/termination_counts.csv)

## Ideal measurement performance

The sampling analysis covered 320 states. It reused 21,600 original trials and 108,000 previously recorded low-shot trials. The 108,000 new trials sampled the optimised depth-4 and depth-5 circuits. The reference for each Hamiltonian is its lowest energy recorded in the original study. All 20 references are unchanged. The new trials produced no lower observations within the 10⁻¹⁰ J comparison tolerance.

With 10 shots, the mean probability of reaching the frozen reference was **63.39%** for depth-5 COBYLA, **59.91%** for depth-4 Nelder–Mead, and **0.49%** for uniform sampling. The paired depth-5 COBYLA improvement over uniform was **62.90 percentage points** (95% interval 56.35–69.46 points). Its margin over depth-4 Nelder–Mead was **3.48 points** (−1.23 to +8.10 points). The recorded 10-shot hit rates for these three settings were **62.90%**, **59.90%**, and **0.35%**, respectively. At 100 shots, depth-5 COBYLA and depth-4 Nelder–Mead each had an analytical hit rate above 99.7%, while uniform sampling was at 4.77%. The predicted mean lowest energy at 10 shots was −7.102 J for depth-5 COBYLA and −3.473 J for the uniform state.

At the 95% target, the uniform state required **6,134 shots** on each instance. For depth-5 COBYLA the per-instance requirements ranged from **10 to 55**, with a median of **36.5** and a median interval of 23.0–39.5 shots. For depth-4 Nelder–Mead the median was **35** (22–45) and the range was **14–87**. The median requirement and the ensemble mean hit rate answer different questions, and either can favour a different configuration.

The estimated slopes of log RMS sampled-mean error against log shots ranged from **−0.507 to −0.494** across the 16 settings, close to the ideal prediction of −0.5. Increasing shots makes the sampled mean more precise and gives more chances to see a low-energy bitstring. It leaves the prepared state and its exact expected energy fixed.

[Lowest energy versus shots](sampling/C_lowest_energy_vs_shots.pdf) · [Hit probability](sampling/D_empirical_reference_hit.pdf) · [Energy distributions](sampling/E_energy_cdf.pdf) · [Measurement-error scaling](sampling/F_sampled_mean_error.pdf) · [Shot requirements](sampling/measurement_requirements.csv) · [Frozen references](sampling/empirical_references.json) · [New lower observations](sampling/new_lows.json)

## Runtimes, provenance and limitations

The extended-budget workers finished in **17 min 54 s**, and the higher-depth workers in **17 min 22 s**. The studies ran concurrently in six independent checkpointed workers. Together with archive assembly they took **18 min 2 s**. The final analysis and figure export took approximately **2 min 6 s**. The new work comprised 188,667 objective calls for the extended budget and 129,600 for the higher depths. The original 180 optimisation cases and 18 compatible pilot cases were imported into the final ensembles. Original archive and pilot integrity were checked against their stored SHA-256 digests.

The results describe a finite ensemble of 12-spin, zero-field SK Hamiltonians in ideal CPU statevector simulation. Equal numbers of calls give deeper circuits more total simulation work. The original empirical energy reference is useful for comparisons within a Hamiltonian and was selected from measurements on these same instances. These calculations establish ideal measurement probabilities and empirical low-energy outcomes. Claims about true ground-state energies or end-to-end quantum speed would need independent evidence. Intervals use complete SK instances as the resampling unit and are descriptive for these comparisons.

All energy rankings and intervals above are from the full ensembles. The two-instance layerwise experiment remains an exploratory pilot.

[Depths 1–5 raw runs](../sk-higher-depth-full/runs/) · [Extended-budget raw runs](../sk-budget-full/runs/) · [New measurement trials](sampling/trials.jsonl.gz) · [Per-instance energy distributions](sampling/energy_distributions.csv.gz) · [Original measurements](../dissertation-sk-full-study-analysis/sampling_trials.jsonl.gz) · [Previously recorded low-shot trials](../sk-low-energy-analysis/trials.jsonl.gz) · [Execution logs and checkpoints](../sk-full-execution/) · [Nix commands](../../README.md#final-analysis-for-the-dissertation)

## Suggested Results and Discussion chapter

1. **Fixed-budget depth comparison.** Lead with energy versus depth and the paired depth contrasts. Use the per-instance distributions to show that the ensemble mean conceals substantial variation. Discuss the contrast between the nested theoretical ansatz and the optimiser-specific changes at depth 5.
2. **Classical optimisation and computational cost.** Use the depth-3 budget curves to show the COBYLA–Nelder–Mead reversal. Pair the curves with the depth-cost figure and the instance-level initial-angle ranges. Explain evaluation caps and distinguish SciPy termination from a variational optimum.
3. **Low-energy measurement.** Lead with the hit-probability figure and a small table of 10-shot rates and 95% shot requirements. Use the energy distribution figure to explain why uniform and optimised states differ, and the lowest-energy curve to explain saturation with more shots.
4. **Measurement uncertainty and limitations.** Use the RMS figure or its fitted exponent table, depending on space. Put the full convergence panels, per-instance distributions and secondary contrasts in the appendix. Close by distinguishing expected energy, minimum observed energy and the frozen empirical reference.
