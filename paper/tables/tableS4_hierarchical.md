Table: The planned hierarchical fits of the model with offline learning. Read with caution: RI and warm-up could speed people up in these fits, and on average they did, so the gain is not what is left after recovery. Between-data-set SD of G60 (random effects, exploratory): τ = 0.15 [0.09, 0.25]; I² = 88% (normal approximation).

| Data set | Fit | G60, fraction [90% CrI] | Gain, ms [90% CrI] | 95% upper bound, ms | P(mean RI term < 0) | P(mean warm-up < 0) | ΔLOO ± SE |
|---|---|---|---|---|---|---|---|
| G&R 2024 | Laplace | 0.28 [0.15, 0.45] | 54 [28, 94] | 94 | 1.00 | 1.00 | 19.4 ± 77.7 † |
| G&R 2022 | Laplace | 0.35 [0.24, 0.47] | 84 [54, 122] | 122 | 1.00 | 1.00 | -50.1 ± 120.1 † |
| Das Exp. 1 | NUTS retry | 0.25 [0.14, 0.33] | 244 [128, 344] | 344 | 1.00 | 1.00 | 9.2 ± 9.2 |
| Das Exp. 2 | NUTS | 0.62 [0.55, 0.70] | 144 [117, 177] | 177 | 1.00 | 1.00 | 75.0 ± 31.8 |
| ds006502 | NUTS | 0.14 [0.01, 0.46] | 23 [1, 130] | 130 | 1.00 | 1.00 | -17.5 ± 12.5 † |

G60 as a fraction of the remaining skill gap, and as a gain over a 60 s rest in ms at each data set's own speed scale. CrI: credible interval; its upper end is the one-sided 95% upper bound. P(mean < 0): posterior probability that the average term speeds people up. ΔLOO: leave-one-participant-out difference in expected log predictive density, positive favours the model with offline learning. † LOO unreliable (more than 5 participants with Pareto-k > 0.7, or not all refitted). Laplace: NUTS failed its diagnostics twice and the planned Laplace approximation is used (Table S3).
