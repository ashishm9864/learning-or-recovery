Table: A model without offline learning against the same model with it, in five data sets (two-timescale RI and restart terms in both). Planned calibrated test: Holm p < 0.05 in 3 of 5 data sets at B = 200 simulated data sets; with B = 1,000 (exploratory), 2 stay below 0.05 at the Monte Carlo upper limit. A rejection shows that something is missing from the model, not what is missing.

| Data set | N | LR | Null 95% | Holm p, B = 200 (MC upper) | Holm p, B = 1,000 (MC upper) | Analyses that reject | Gain, ms: pooled fits | Gain, ms: hierarchical model |
|---|---|---|---|---|---|---|---|---|
| G&R 2024 | 166 | 156.5 | 60.0 | 0.040 (0.110) | 0.008 (0.022) | 6 of 10 | 91 [36, 194] | 49 [38, 63] |
| G&R 2022 | 157 | 263.1 | 219.6 | 0.045 (0.107) | 0.099 (0.135) | 5 of 10 | 54 [34, 113] | 64 [55, 76] |
| Das Exp. 1 | 70 | 95.0 | 102.4 | 0.139 (0.217) | 0.128 (0.160) | 1 of 9 | 190 [83, 323] | 288 [199, 402] |
| Das Exp. 2 | 346 | 1,227.9 | 175.9 | 0.025 (0.091) | 0.005 (0.018) | 9 of 9 | 279 [222, 313] | 304 [263, 350] |
| ds006502 | 30 | 166.6 | 522.0 | 0.358 (0.426) | 0.395 (0.425) | 0 of 9 | 582 [138, 1,593] | 90 [18, 322] |

LR: observed likelihood ratio. Null 95%: 95th percentile of the LR in data simulated without offline learning (larger B). MC upper: the Holm p at the upper end of the Clopper–Pearson 95% interval for the Monte Carlo error. Analyses that reject: of the extended test and the variants that change one modelling choice at a time (Table S6), the number with Holm p < 0.05. Gains: time saved over a 60 s rest after the first block, with 90% intervals, from two versions of the model with offline learning. Pooled fits: RI and warm-up can only slow each person, and the interval comes from resampling participants. Hierarchical model: RI and warm-up slow people on average (Laplace approximation). The planned version is in Table S4.
