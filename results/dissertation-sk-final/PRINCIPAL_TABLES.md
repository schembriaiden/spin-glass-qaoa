# Principal results tables

All tables cover the 20 matched 12-spin SK instances unless a different sample size is shown. Intervals in brackets are 95% instance-bootstrap intervals.

## Fixed budget of 300 objective calls per start

Each energy is the ensemble mean of the lowest expected energy found across four starts per instance, in units of J.

| Depth | COBYLA | Nelder-Mead | Powell |
| --- | --- | --- | --- |
| 1 | -3.410 [-3.551, -3.279] | -3.410 [-3.551, -3.279] | -3.410 [-3.551, -3.279] |
| 2 | -4.368 [-4.573, -4.183] | -4.545 [-4.776, -4.346] | -3.837 [-4.060, -3.610] |
| 3 | -4.556 [-4.765, -4.323] | -4.839 [-5.121, -4.594] | -4.222 [-4.499, -3.942] |
| 4 | -4.897 [-5.147, -4.678] | -5.037 [-5.333, -4.781] | -4.505 [-4.788, -4.244] |
| 5 | -5.134 [-5.426, -4.891] | -4.698 [-5.061, -4.340] | -4.823 [-5.066, -4.602] |

Paired depth contrasts below use the deeper energy minus the shallower energy. Negative differences favour the deeper circuit.

| Depth change | COBYLA | Nelder-Mead | Powell |
| --- | --- | --- | --- |
| 1 → 2 | -0.958 [-1.070, -0.874] | -1.135 [-1.247, -1.036] | -0.427 [-0.611, -0.256] |
| 2 → 3 | -0.188 [-0.343, -0.014] | -0.295 [-0.437, -0.144] | -0.385 [-0.642, -0.105] |
| 3 → 4 | -0.341 [-0.532, -0.152] | -0.198 [-0.422, 0.013] | -0.282 [-0.447, -0.118] |
| 4 → 5 | -0.237 [-0.367, -0.125] | 0.339 [0.137, 0.565] | -0.318 [-0.479, -0.182] |

The initialisation range is the difference between the best and worst of the four starts within each instance, averaged over the ensemble.

| Depth | COBYLA | Nelder-Mead | Powell |
| --- | --- | --- | --- |
| 1 | 2.474 [1.806, 3.033] | 2.872 [2.286, 3.361] | 2.681 [2.052, 3.222] |
| 2 | 3.756 [3.207, 4.200] | 3.777 [3.150, 4.333] | 3.056 [2.418, 3.584] |
| 3 | 4.058 [3.585, 4.463] | 4.137 [3.525, 4.698] | 3.244 [2.603, 3.837] |
| 4 | 4.308 [3.828, 4.740] | 4.164 [3.536, 4.792] | 3.819 [3.233, 4.351] |
| 5 | 4.863 [4.611, 5.158] | 4.475 [4.123, 4.833] | 4.434 [4.092, 4.740] |

## Depth-3 evaluation-budget experiment

Mean best-of-four expected energies in J from the separate 1,000-evaluation trajectories.

| Evaluations per start | COBYLA | Nelder-Mead | Powell |
| --- | --- | --- | --- |
| 100 | -4.339 [-4.554, -4.116] | -3.768 [-4.123, -3.455] | -3.590 [-3.809, -3.394] |
| 200 | -4.472 [-4.688, -4.245] | -4.611 [-4.929, -4.319] | -4.038 [-4.301, -3.783] |
| 300 | -4.556 [-4.765, -4.323] | -4.839 [-5.121, -4.594] | -4.222 [-4.499, -3.942] |
| 500 | -4.713 [-4.907, -4.536] | -5.017 [-5.307, -4.768] | -4.438 [-4.686, -4.200] |
| 1000 | -4.747 [-4.937, -4.560] | -5.075 [-5.354, -4.834] | -4.684 [-4.951, -4.456] |

| Optimiser | Paired change 300 → 1,000 / J | Reproduced original prefixes | Reached 1,000 calls |
| --- | --- | --- | --- |
| COBYLA | -0.191 [-0.359, -0.058] | 80/80 | 64 |
| Nelder-Mead | -0.235 [-0.369, -0.116] | 80/80 | 45 |
| Powell | -0.462 [-0.635, -0.295] | 80/80 | 33 |

## Low-shot sampling against the empirical reference

Probabilities are calculated per Hamiltonian then averaged. Shot requirements are medians of instance-specific requirements. The interval for a median uses the same whole-instance bootstrap.

| Depth | Optimiser | Analytical hit in 10 shots / % | Recorded hits in 10 shots / % | Analytical hit in 100 shots / % | Shots for 95% probability |
| --- | --- | --- | --- | --- | --- |
| 0 | Uniform | 0.49 [0.49, 0.49] | 0.35 [0.15, 0.55] | 4.77 [4.77, 4.77] | 6134 [6134, 6134] |
| 1 | COBYLA | 17.95 [15.47, 20.69] | 17.60 [14.65, 20.75] | 83.23 [78.99, 87.33] | 155.5 [139.5, 188.5] |
| 1 | Nelder-Mead | 17.95 [15.47, 20.69] | 19.85 [16.75, 23.15] | 83.23 [78.99, 87.33] | 155.5 [139.5, 188.5] |
| 1 | Powell | 17.95 [15.47, 20.69] | 18.65 [15.90, 21.45] | 83.23 [78.99, 87.33] | 155.5 [139.5, 188.5] |
| 2 | COBYLA | 38.50 [33.38, 44.08] | 38.10 [33.00, 43.25] | 97.86 [96.51, 98.93] | 64.5 [56, 81] |
| 2 | Nelder-Mead | 44.31 [38.76, 50.65] | 45.60 [39.85, 51.45] | 99.03 [98.34, 99.54] | 56.5 [47.5, 65] |
| 2 | Powell | 25.88 [20.82, 31.68] | 25.95 [20.75, 31.90] | 89.92 [85.75, 93.53] | 128 [79, 146.5] |
| 3 | COBYLA | 45.87 [39.51, 52.63] | 45.55 [39.15, 52.10] | 98.38 [96.68, 99.53] | 54.5 [35.5, 64] |
| 3 | Nelder-Mead | 52.85 [45.88, 59.76] | 52.05 [45.70, 58.25] | 99.06 [98.01, 99.85] | 39 [31, 50.5] |
| 3 | Powell | 36.14 [29.25, 42.95] | 36.40 [30.05, 43.00] | 94.45 [90.37, 97.72] | 75.5 [52.5, 102] |
| 4 | COBYLA | 56.57 [50.43, 62.92] | 56.60 [49.50, 63.75] | 99.78 [99.60, 99.93] | 37 [29.5, 44] |
| 4 | Nelder-Mead | 59.91 [52.66, 67.09] | 59.90 [52.10, 67.70] | 99.73 [99.34, 99.95] | 35 [22, 45] |
| 4 | Powell | 44.47 [36.76, 52.28] | 43.85 [36.50, 51.40] | 96.61 [92.84, 99.48] | 56 [38.5, 67] |
| 5 | COBYLA | 63.39 [56.84, 69.95] | 62.90 [55.50, 70.40] | 99.94 [99.89, 99.98] | 36.5 [23, 39.5125] |
| 5 | Nelder-Mead | 52.17 [42.11, 61.98] | 52.75 [43.10, 62.15] | 96.41 [91.17, 99.55] | 37 [28.5, 70.5] |
| 5 | Powell | 54.66 [48.44, 60.72] | 55.30 [48.95, 61.45] | 99.68 [99.42, 99.89] | 40 [31.5, 51.5] |

See [all four target levels](sampling/measurement_requirements.csv), [paired comparisons by depth](sampling/paired_sampling_depths.csv), [paired comparisons against uniform sampling](sampling/shot_summary.csv) and [measurement error exponents](sampling/sampling_error_scaling.csv).

## Computational cost

Each depth has 20 per-instance medians from five sequential timings. The time column is their mean with a 95% bootstrap interval. Logical gate counts precede hardware compilation. The evaluations and cap hits refer to the fixed-budget optimisation records.

| Depth | Variational angles | Logical two-qubit gates | CPU time per objective / ms | Recorded evaluations | Starts at cap |
| --- | --- | --- | --- | --- | --- |
| 1 | 2 | 66 | 5.92 [5.88, 5.98] | 24607 | 1/240 |
| 2 | 4 | 132 | 9.61 [9.50, 9.74] | 68052 | 186/240 |
| 3 | 6 | 198 | 13.22 [13.10, 13.36] | 71988 | 239/240 |
| 4 | 8 | 264 | 17.04 [16.82, 17.29] | 72000 | 240/240 |
| 5 | 10 | 330 | 20.57 [20.30, 21.01] | 72000 | 240/240 |

| Work | Wall time |
| --- | --- |
| Depth-3 extended-budget workers | 17.90 min |
| Depth-4 and depth-5 workers | 17.37 min |
| Both concurrent investigations and assembly | 18.03 min |
| Final analysis and figures | 2.09 min |
