# QAOA for Sherrington–Kirkpatrick spin glasses

Deeper QAOA circuits generally reached lower expected energies, but the improvement depended on the optimiser and the initial angles.
With 300 evaluations per start, **COBYLA at depth 5 achieved the lowest mean best expected energy of −5.134 J**.

The study used ideal statevector simulations of 20 independent, fully connected, 12-spin systems with zero external field.
Each system had fixed Gaussian couplings drawn with mean zero and variance $1/N$.
For each system and depth, COBYLA, Nelder–Mead and Powell used the same four sets of starting angles.

The main comparison averages the best expected energy from four starts over the 20 systems.
Shaded bands show 95% bootstrap intervals obtained by resampling whole systems.
Paired comparisons use the energy or probability difference within each system.

## 1. Expected energy versus circuit depth

[Expected energy versus depth (PDF)](results/dissertation-sk-final/fixed-budget/01_energy_vs_depth.pdf)

![Mean best expected energy at depths 1 to 5 for each optimiser](results/dissertation-sk-final/fixed-budget/01_energy_vs_depth.png)

Nelder–Mead achieved the lowest mean energies at depths 2, 3 and 4.
From depth 4 to 5, COBYLA and Powell lowered their mean energies by 0.237 J and 0.318 J respectively.
Nelder–Mead’s mean energy rose from −5.037 J to −4.698 J, an increase of **0.339 J** (paired 95% interval 0.137 to 0.565 J).

Setting both angles in the extra layer to zero reproduces the shallower circuit, so the best theoretically achievable energy can only stay the same or fall.
The numerical search still has to find good values for ten angles at depth 5, up from eight at depth 4.
Every start at both depths used all 300 evaluations.
The reversal is consistent with a harder search under a fixed budget.

## 2. Optimisation budget at depth 3

[Depth-3 budget comparison (PDF)](results/dissertation-sk-final/optimisation-budget/B_optimisation_budgets_p3.pdf)

![Mean and best performance across four starts as the evaluation budget increases](results/dissertation-sk-final/optimisation-budget/B_optimisation_budgets_p3.png)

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

## 3. Sensitivity to initial angles

[Starting-angle sensitivity (PDF)](results/dissertation-sk-final/fixed-budget/04_starting_angle_sensitivity.pdf)

![Individual starts on one spin glass and the average energy range across starts for all 20 systems](results/dissertation-sk-final/fixed-budget/04_starting_angle_sensitivity.png)

For the depth-5 system in the left panel, all three optimisers obtained their worst result from the third starting angle set.
On the same Hamiltonian, COBYLA reached −0.376 J from the third set and −4.970 J from the second.

The right panel shows the difference between the best and worst starts within each system, averaged over the 20 systems.
For COBYLA this gap grew from **2.474 J at depth 1 to 4.863 J at depth 5**.
All three optimisers showed greater sensitivity to their initial angles at depth 5 than at depth 1.

## 4. Energy probability distributions

[Energy distributions (PDF)](results/dissertation-sk-final/sampling/E_energy_cdf.pdf)

![Energy probability distributions and cumulative probabilities for uniform and optimised states](results/dissertation-sk-final/sampling/E_energy_cdf.png)

The initial uniform state assigns equal probability to all 4,096 spin configurations.
More configurations have energies near zero than at the extremes, so the grey energy distribution peaks near zero.
The upper panels show how QAOA shifts probability towards lower energies.

The lower panels show the cumulative probability of measuring an energy at or below a given threshold.
For example, the height of each curve at −5 J gives the mean probability of observing an energy of −5 J or lower in a single measurement.

## 5. Probability of reaching the empirical energy reference

[Empirical reference hit probabilities (PDF)](results/dissertation-sk-final/sampling/D_empirical_reference_hit.pdf)

![Probability of reaching the fixed reference at least once as the number of shots increases](results/dissertation-sk-final/sampling/D_empirical_reference_hit.png)

Each system’s reference was the lowest energy observed in its original sampling trials.
This reference remained fixed throughout the comparison.
The lines give the probability of observing that energy or lower at least once, calculated from the statevector.
Open circles show the frequencies recorded in repeated sampling trials.

| State | Predicted hit within 10 shots | Recorded hit within 10 shots | Predicted hit within 100 shots |
|---|---:|---:|---:|
| Uniform | 0.49% | 0.35% | 4.77% |
| Depth 4, Nelder–Mead | 59.91% | 59.90% | 99.73% |
| Depth 5, COBYLA | 63.39% | 62.90% | 99.94% |

If one shot has probability $q$ of hitting the target, the chance of at least one hit in $m$ independent shots is $1-(1-q)^m$.
We calculated this for each system before averaging.
The clearest separation occurs at low shot counts, before the strongest curves approach 100%.

At ten shots, depth-5 COBYLA improved on uniform sampling by **62.90 percentage points** (paired 95% interval 56.35 to 69.46).
Its smaller lead over depth-4 Nelder–Mead was uncertain (3.48 points, interval −1.23 to 8.10).

The empirical references have not been independently verified as ground-state energies.
The comparison with uniform sampling describes the measurement efficiency of the prepared states.
It excludes the cost of optimising the angles, so it cannot establish a computational speedup.

[Full results](results/dissertation-sk-final/RESULTS.md) · [Quantitative tables](results/dissertation-sk-final/PRINCIPAL_TABLES.md) · [Methods](METHODS.md)
