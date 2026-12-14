Table: The unfinished hierarchical fits in which RI and warm-up can only slow each person, with offline learning (exploratory).

| Data set | Fit | Max R-hat, min ESS | G60 [90% CrI] | Gain, ms [90% CrI] | Slowing by RI, ms | Warm-up cost, ms | ΔLOO ± SE | Recovery check | Usable |
|---|---|---|---|---|---|---|---|---|---|
| G&R 2024 | Laplace (NUTS failed) | 1.015, 226 | 0.07 [0.05, 0.11] | 55 [37, 81] | 322 [284, 394] | 249 [171, 360] | – | not run | no |
| G&R 2022 | NUTS | 1.007, 915 | 0.06 [0.05, 0.07] | 50 [41, 59] | 359 [318, 398] | 395 [308, 493] | 41.5 ± 42.1 † | not run | no |

CrI: credible interval. Slowing by RI: average over the scored sequences. Warm-up cost: at the second sequence of a block. ΔLOO: leave-one-participant-out difference in expected log predictive density, positive favours the model with offline learning; † some participants have Pareto-k > 0.7 and were not refitted. A fit that failed its diagnostics uses a Laplace approximation and is not compared. The run was stopped early to save time, so there are no fits for the other three data sets and no recovery check. By the rule of the plan, no size in this table is usable.
