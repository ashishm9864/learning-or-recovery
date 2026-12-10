Table: Offline learning in five data sets: online model with two-timescale RI and restart terms against the same model plus offline learning. Calibrated likelihood-ratio test (Holm p < 0.05 in 3 of 5 data sets at the planned B), leave-one-participant-out comparison (positive favours offline learning) and the hierarchical estimate of the gain over a 60 s rest after the first block, with its one-sided 95% upper bound.

| Data set | N | LR | Null 95% | Holm p (B = 200) | Holm p, extension | ΔLOO ± SE | G60 gain, ms [90% CrI] | 95% bound, ms | Fit |
|---|---|---|---|---|---|---|---|---|---|
| G&R 2024 | 166 | 156.5 | 65.6 | 0.040 | 0.008 (B = 1000) | 19.4 ± 77.7 † | 54 [28, 94] | 94 | Laplace |
| G&R 2022 | 157 | 263.1 | 190.0 | 0.045 | 0.099 (B = 1000) | -50.1 ± 120.1 † | 84 [54, 122] | 122 | Laplace |
| Das Exp. 1 | 70 | 95.0 | 109.3 | 0.139 | – | 9.2 ± 9.2 | 244 [128, 344] | 344 | NUTS retry |
| Das Exp. 2 | 346 | 1,227.9 | 182.1 | 0.025 | 0.005 (B = 1000) | 75.0 ± 31.8 | 144 [117, 177] | 177 | NUTS |
| ds006502 | 30 | 166.6 | 522.0 | 0.358 | – | -17.5 ± 12.5 † | 23 [1, 130] | 130 | NUTS |
| Combined, common effect | 769 |  |  |  |  |  |  | 91 |  |
| Combined, random effects (mean) | 769 |  |  |  |  |  |  | 94 |  |

LR: observed likelihood ratio; Null 95%: 95th percentile of the LR in data simulated without offline learning. Extension: more bootstrap samples where p was near 0.05 (exploratory). † LOO unreliable (more than 5 participants with Pareto-k > 0.7, or not all refitted). CrI: credible interval. Gains in ms at each data set's own scale; combined bounds at the G&R 2024 scale assume one common effect, which the data sets do not support (see Results). Laplace: NUTS failed its diagnostics twice; the planned Laplace approximation is used.
