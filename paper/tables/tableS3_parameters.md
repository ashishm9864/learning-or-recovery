Table: Parameters of the models and their bounds in the pooled fits.

| Parameter | Meaning | Shared or per person | Bounds in the fits |
|---|---|---|---|
| η | share of the gap closed per sequence (online learning) | shared | 1e-9 to 0.5 |
| G60 | share of the gap closed by a 60 s rest (offline learning) | shared | 0 to 0.998 |
| s | shape of the offline gain over time (0: immediate, 1: slowest) | shared | 0 to 1 |
| a | build-up of RI per sequence | shared | 0.001 to 0.95 |
| τr | recovery time constant of RI, fast part (s) | shared | 0.5 to 1000 |
| ρ | ratio of the slow to the fast recovery time constant | shared | 1.5 to 1000 |
| φ | weight of the slow part of RI | shared | 0 to 1 |
| λ | decay of the warm-up decrement (sequences) | shared | 0.2 to 30 |
| y∞ | floor (s) | per person | free |
| A | skill gap at the start (s) | per person | ≥ 0 |
| β | slowing at full RI (s) | per person | ≥ 0 |
| ω | warm-up decrement at the first sequence (s) | per person | ≥ 0 |
| π | preplanning: change of the first sequence (s) | per person | free |

Dynamic parameters (top eight) are shared by the people of a data set; the linear ones belong to a person. Bounds marked ≥ 0 were removed for β and ω in the checks that allow either sign.
