# Analysis plan 01b: scoring first sequences with the outlier rule applied

Written on 9 Dec 2026 after the Task 1 results (`results/task1_report.md`, commit `5d4b638`) were seen. It is committed before any of the fits below are run.

## Status: sensitivity analysis, decided after seeing the data

- **Why it exists.** Task 1 §3b showed that scored first sequences have a long right tail. The slowest first sequence (2024) is 318.7 s, and 1.8% of first sequences are more than 3× the person's median. In the time-scale fits with first sequences scored, these extreme values decide the ranking.
- **Who decided.** The author (9 Dec 2026), as a CLAUDE.md §4 decision on an exclusion rule.
- **It is exploratory.** The paper must say this rule was chosen **after seeing the data**.
- **The primary analysis does not change.** It still uses first sequences not scored, the time scale and pooled fits, as fixed in `analysis_plan/01_models.md`.

## Question

When first sequences are scored but extreme ones are removed by the same rule already used for every other sequence, do these results change?

1. The planned comparison: ΔBIC(On_RI2_R1 − Hyb_RI2_R1).
2. The best model.
3. The effect of restart terms.
4. The forecast of the test after the 300 s rest.

## The rule (unchanged from `src/data_preprocess.py`, now applied to first sequences)

- A first sequence is scored only if all three conditions hold:
  - it does not follow an error;
  - it has exactly five correct keys;
  - it passes the 4-MAD rule.
- **The 4-MAD rule.** Let dev = log y − (median of log y over the same block's other scored sequences, that is positions ≥ 2 that are not flagged). The first sequence is removed if |dev| > 4 × 1.4826 × MAD.
  - The MAD is the median |dev| of those other sequences.
  - It is computed per participant and phase (training vs test), exactly as for later sequences.
- No new cut-off is chosen. The constant 4 is the one already used.
- The flag is computed in preprocessing on the full table, warm-up rows included, so it is identical to the existing rule. It is stored as `first_outlier`.

## Three versions, reported side by side

| Version | Label in results | Role |
|---|---|---|
| First sequences not scored | `first not scored` | **primary** (plan 01) |
| First sequences scored, no outlier rule on them | `first scored` | sensitivity (plan 01) |
| First sequences scored, 4-MAD rule applied to them | `first scored + rule` | sensitivity, **decided after seeing the data** (this plan) |

## Model set and fit levels

These are the same as in plan 01: the 22 new models plus the old Offline-only model, with identical search settings and seeds. The new version is run at these levels:

- **Pooled:** G&R 2024, G&R 2022 and Das Exp. 1, each on three scales (time, log time, keys/s), plus training-only fits on the time scale.
- **Group means:** 2024, per group and joint, on three scales. On the time scale this includes the training-only forecasts.
- **Individuals:** 2024 and 2022, time scale.

## Outputs

`results/task1_report.md` gains section **3c**, which shows the three versions side by side for each data set and scale:

- best model;
- primary ΔBIC and its verdict;
- ΔBIC(R0 − R1) for Hyb_RI2;
- mean first-test-block forecast error (joint group and pooled);
- individual fractions (offline favoured, offline not favoured, restart helps);
- the share of first sequences removed by the rule.

The numbers go to `results/paper_numbers.json`.

## Test and thresholds

These are unchanged: ΔBIC thresholds of ±10, uncalibrated.

The ranking-stability verdict of plan 01 §5 stays defined on its six pre-specified variants, and that verdict is not changed. Two further things are reported, both as exploratory:

- whether the "first scored + rule" variant agrees with the primary result in sign and best model;
- the stability verdict over all nine variants.

## What would change the conclusion

- **If the first-scored variant now agrees with the primary result.** That is, the variant matches the primary result in sign on the time scale for G&R 2024 and has ΔBIC ≥ +10 where the primary has ≥ +10. Then the Task 1 sign flip was driven by a few extreme first sequences, and the paper says so. The ranking is still called fragile if the log-time or keys/s variants keep disagreeing.
- **If the rule removes the flip but restart terms then help pooled BIC by ≥ 10 in G&R 2024.** Then the restart account gains support, and Task 3's design must include restart terms in every rival.
- **If nothing changes.** The fragility is not an outlier artefact, and the Task 1 conclusion stands.

## Addendum (9 Dec 2026, written after preprocessing and before any fit)

The rule applied exactly as written removes much more than the extreme tail. It removes:

| Data set | First sequences removed |
|---|---|
| G&R 2024 | 2,133 of 4,195 (51%) |
| G&R 2022 | 2,152 of 4,136 (52%) |
| Das Exp. 1 | 129 of 469 (28%) |

The removal shares are in `data/processed/qc_summary.json` (`pct_first_outlier_of_first`).

The reason: first sequences are systematically slower than the later sequences of their block (start latency, warm-up). The rule measures distance from the median of those later sequences, in units of their own narrow spread, so ordinary slow first sequences fail it.

The rule is therefore not a mild filter for extreme values. It drops the slower half of first sequences and keeps a sample biased towards fast first sequences, which shrinks any restart (warm-up) effect by construction.

The analysis is run as specified, and the results must be read with this in mind. No alternative rule is added without the author's decision.
