Table: Parameters of the models, their bounds in the pooled fits and their priors in the hierarchical model.

| Parameter | Meaning | Bounds in the fits | Prior in the hierarchical model |
|---|---|---|---|
| η | share of the gap closed per sequence (online learning) | 1e-9 to 0.5 | log-normal: median 0.02, log SD 1.5; 1e-4 to 0.5 |
| G60 | share of the gap closed by a 60 s rest (offline learning) | 0 to 0.998 | uniform, 0 to 0.998 |
| s | shape of the offline gain over time (0: immediate, 1: slowest) | 0 to 1 | uniform, 0 to 1 |
| a | build-up of RI per sequence | 0.001 to 0.95 | log-normal: median 0.02, log SD 1.5; 0.001 to 0.95 |
| τr | recovery time constant of RI, fast part (s) | 0.5 to 1000 | log-normal: median 20, log SD 2; 0.5 to 1000 |
| ρ | ratio of the slow to the fast recovery time constant | 1.5 to 1000 | log-normal: median 10, log SD 2; 1.5 to 1000 |
| φ | weight of the slow part of RI | 0 to 1 | uniform, 0 to 1 |
| λ | decay of the warm-up decrement (sequences) | 0.2 to 30 | log-normal: median 2, log SD 1.5; 0.2 to 30 |
| y∞ | floor (s) | free | population mean: normal(1, 1); SD: half-normal(1) |
| A | skill gap at the start (s) | ≥ 0, per person | population mean: normal(1, 1), ≥ 0; SD: half-normal(1); each person ≥ 0 |
| β | slowing at full RI (s) | ≥ 0, per person | population mean: normal(0, 2.5), ≥ 0; SD: half-normal(5); each person ≥ 0 |
| ω | warm-up decrement at the first sequence (s) | ≥ 0, per person | population mean: normal(0, 1), ≥ 0; SD: half-normal(1); each person ≥ 0 |
| π | preplanning: change of the first sequence (s) | free | not used (first sequences not scored) |
| σ | noise SD of one person (s) | from the weights | ln σ: normal(m, s) over people, m: normal(ln 0.3, 1), s: half-normal(1) |
| AR(1) | correlation of successive residuals in a block | working independence | uniform, -0.5 to 0.95 |

Dynamic parameters (top eight) are shared within a data set; the linear ones belong to a person. The correlations between the linear parameters have an LKJ(2) prior. The population means of y∞, A, β and ω are those before truncation to non-negative values.
