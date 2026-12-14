# Analysis plan 10: analyses added after an external review of the draft

Written on 13 Dec 2026, **after** the paper was complete (commit 7da5f21) and after the author obtained a critical review of it from an AI system (Gemini). Committed before any of the runs below. Because every choice here was made with the main results in view, **everything in this plan is exploratory** and is labelled so in the paper. The planned B = 200 tests of plan 04 stay in the paper as the planned result.

The point-by-point verdict on the review, including remarks that are wrong, is in `docs/review_response.md`.

Code: `src/boot_variants.py` (A, D), `src/design_review.py` (B), `src/hier_sign.py` (C).

---

## A. Calibrated tests on the human data

Pair throughout: On_RI2_R1 against Hyb_RI2_R1 (two-timescale RI, restart terms). Statistic: 2(ℓ_Hyb − ℓ_On). Null data sets, weights and optimiser as in plan 04 §3, except for the one thing each variant changes. The observed data are always analysed in exactly the same way as the null data.

| Code | What changes | Data sets | B | Holm over |
|---|---|---|---|---|
| A1 `primary` | nothing; the planned test extended to the same B everywhere (draws 1–200 are the planned ones) | all five | 1,000 | 5 |
| A2 `train` | test blocks after the 300 s rest removed (fit, null world and simulation use training blocks only) | G&R 2024, G&R 2022 | 1,000 | 2 |
| A3a `first_scored` | first sequence of each block scored (with the 4-MAD outlier rule), preplanning term π active | all five | 400 | 5 |
| A3b `free_start` | start-of-block term ω may have either sign for each person, so a start-of-block *benefit* that lasts several sequences can be absorbed by it | all five | 400 | 5 |
| A3c `first_free` | A3a and A3b together | all five | 400 | 5 |
| A4a, A4b `spread05`, `spread15` | SD of the person factors of η and τr multiplied by 0.5 and 1.5 | all five | 400 | 5 |
| A5a, A5b `logtime`, `rate` | response is log time, or sequences per second × 5 (keys/s) | all five | 400 | 5 |
| A6 `gls` | AR(1)-whitened likelihood in both fits; ρ is estimated from the residuals of a first unwhitened On fit, separately in every real and simulated data set | all five | 400 | 5 |

The zero-spread variant (B = 50) already exists from plan 04.

**Decision rules.**
- A data set is called *rejected* in a variant if its Holm p < 0.05, and *rejected beyond Monte Carlo error* if the Holm multiplier times the upper Clopper–Pearson limit is also < 0.05.
- A rejection is called *stable* only if the data set is rejected in A1 **and** in every variant that was run on it.
- If a data set rejected in A1 is not rejected in a variant, the paper names the variant and says that the rejection depends on that choice.
- If no rejection is stable, the abstract says so.
- A2 decides the open question about G&R 2024: if it is not rejected on training blocks alone, the paper says that its evidence comes from the test after the long rest.

## B. Simulations of designs

Engine: `src/design3.py` (realistic people). Group-mean analysis, primary pair only. The calibrated threshold is the 95th percentile of matched null studies. **The standard error of every power now includes the error of the threshold** (bootstrap over both null and alternative studies, 2,000 resamples). The earlier standard errors were binomial only and were too small.

- **B1. Precision.** Recommended design (truths T2 and W), D4 and D1L (truth T2): 2,000 null and 1,000 alternative studies (50 ms) at N = 40, 80, 120, 160; for the recommended design under T2 also 100 ms at N = 40, 60, 80. N80 by interpolation in log N, with a bootstrap interval. The new N80 replaces the old one everywhere, whatever it is.
- **B2. Between-person spread.** Recommended design, T2, spread × 0, 0.5 and 1.5: 1,000 null and 500 alternative studies at N = 80, 120, 160, 240. Reports N80. With spread 0, the median estimated gain at N = 160 against the true gain tests whether the spread causes the downward bias reported in the paper. Rule: the spread is called the cause if the bias with zero spread is less than a quarter of the bias with full spread.
- **B3. Another kind of consolidation.** In our models a rest closes a fraction of the *remaining gap*. Alternative: a rest stabilises what was *practised recently*. A trace T grows with each sequence (T ← T + a_T(1 − T), a_T = 0.1) and a rest converts T(1 − e^(−D/τc)) of it, after which T ← T e^(−D/τc).
  - P-gap: the converted trace closes the gap, U ← U(1 − κ T (1 − e^(−D/τc))).
  - P-add: the converted trace is added to performance as a fixed number of ms per unit.
  - Both are scaled so that a 60 s rest after a first block of 10 sequences gives 50 ms; τc = 30 s.
  - (i) Derivation: for P-add with a trace that grows by a fixed amount per sequence, converted + unconverted trace = number of sequences done, so the model is RI recovery plus a learning term that depends on the amount of practice only. No schedule can separate these. Checked numerically.
  - (ii) Power of the standard test in the recommended design at N = 80, 120, 160 (500 studies; thresholds from B1). "Drops sharply" = below 60% at N = 160.
  - (iii) If it drops sharply: noise-free T-criterion (smallest whitened distance from any On_RI2_R1 curve) for the recommended design and for versions of it with mixed block lengths (3/7, 2/8, 5/15 and 2/5/8 sequences), same practice and session limits, to see whether varying block length helps.
- **B4. No 2 s rests.** 21 of the 39 rests of the recommended design are 2 s long. Replace them by 5 s, shorten the session to 30 min if necessary by dropping the last blocks, refine by coordinate exchange over {5, 10, 20, 30, 60, 120, 300} s, and validate: 1,000 null and 500 alternative studies (50 ms) at N = 80, 120, 160, 240 (T2).
- **B5. Restart benefit as a false alarm.** Null world without offline learning but with a start-of-block *benefit*: −100 ms × e^(−(j−1)/2) at position j, the same after every rest. Share of studies in which the standard test rejects (thresholds from B1), recommended design, N = 80 and 160 (500 studies). If above 10%, the recommended analysis must use the free-sign start term, whose power is then simulated too.
- **B6. Whitened likelihood.** The B1 studies of the recommended design (T2) analysed also with the AR(1)-whitened likelihood. Reports power and N80.
- **B7. Intervals.** Profile likelihood of G60 for the recommended design, N = 40, true G60 = 0.13 and 0 (200 studies each), as for D1, D2, D4 and D5 before. The textbook cut-off 3.84 is checked: share of studies whose interval contains the truth, and the cut-off that would give 95%.

## C. Hierarchical model in which fatigue can only slow people

Same model, data, priors and quadrature as plan 04 §4, with one change: **each person's** A, β and ω must be ≥ 0. The population distribution is the planned multivariate normal truncated to that region, so person effects can still be integrated out (the marginal likelihood is the Gaussian one multiplied by a ratio of two orthant probabilities, computed by numerical integration and checked against simulation in the tests).

- Models On_RI2_R1 and Hyb_RI2_R1, all five data sets.
- Multi-start search for the mode (at least 24 starts), then NUTS with **4 chains**, 1,000 + 1,000 draws, started from the best mode with jitter. Pass rule as in plan 04: R̂ < 1.01, bulk ESS > 400, divergences < 1%. One retry with 2,000 + 2,000 draws. Fits that still fail are reported as failed, with the Laplace approximation at the best mode.
- Reported: G60 and the gain in ms (mean A over people), one-sided 95% upper bound, posterior mean RI and warm-up effects, leave-one-participant-out comparison (plan 04 §5 rule: |ΔELPD| > 4 and > 2 SE), the two planned posterior predictive statistics, and the Das control check.
- **Recovery check.** For each data set, 20 data sets simulated from each of three worlds, refitted by the Laplace approximation: (a) no gain, (b) the fitted gain, (c) the fitted gain with person spread in η and τr. This replaces the unfinished check of plan 09, which is reported as stopped.
- **Rule for the paper.** This fit replaces the mean-constrained fits of plan 09 as the hierarchical estimate. A size or an upper bound is called *usable* for a data set only if the fit passed and, in world (c), the 95% upper bound covered the truth in at least 18 of 20 data sets. Otherwise the paper keeps saying that the size is not established. The sign problem of the planned fits is kept as a short cautionary result.

## D. Das Experiments 3 and 4

Plan 01c, part B, fixed three questions for these data before any fit and said that a positive offline term in the Nonrepeating groups "must appear in the paper". It was computed but left out of the paper. The paper will now report it, with a calibrated version:

- Test of On_RI2_R1 against Hyb_RI2_R1 in each of the four groups (Exp. 3 and 4 × Repeating and Nonrepeating), first sequence scored with the outlier rule (as `first_scored`) and not scored (as `primary`), B = 1,000, Holm over the four groups within a scoring rule. With one rest length only the gain over 10 s is identified, so it is the reported size.
- If a Nonrepeating group is rejected, a positive "offline" term does not need a repeated sequence, so it is not evidence of sequence-specific consolidation. If only Repeating groups are rejected, that is (weak, small-sample) evidence for sequence-specific learning over rests.

## What would change the headline

1. A1: fewer than two data sets rejected beyond Monte Carlo error → the sentence on human data changes.
2. A2–A6: no stable rejection → the abstract says that the rejections depend on modelling choices.
3. B1: a new N80 → replaced everywhere.
4. B3: if the recommended design has little power for P-gap, or if P-add cannot be separated by any schedule → the abstract and title claim of "a design that can" is limited to consolidation that closes a fraction of the remaining gap.
5. C: a usable size or bound → reported, and the statement that the size is unknown is revised for that data set.

## Compute

Pilot first; ETA printed; checkpoints in `results/review_ckpt/` (git-ignored); logs in `results/logs/`. If the machine cannot finish, B for the 400-draw variants is cut to 200 in this order: A5b, A3c, A4a; any cut is recorded here.

---

## Addendum 1 (13 Dec 2026, about 21:40 IST, while the runs of A to C were in progress)

Two small additions. Neither is a test, and neither changes a rule above.

1. **Two predicted amounts per rest** (`src/neural_predictors.py`). The review asked what the recommended schedule offers to studies that record brain activity during the rests. For every rest the model predicts the time saved by offline learning and the slowing by RI that is released. A neural signal can be attributed to one of the two only if these predictions differ over rests. The module reports their correlation and the share of the variance of the first that the second and the order of the rests do not explain, for D1, D1L and the recommended design, at the reference truth. The numbers were looked at before this addendum was written, so this is descriptive and exploratory.
2. **Full Monte Carlo error of the older powers** (`src/power_errors.py`). The powers of plans 02 and 03 are unchanged; their standard errors are recomputed from the saved draws so that they include the error of the threshold, as B1 requires for all powers.

## Addendum 2 (14 Dec 2026, 08:57 IST), before any size estimate from part C was seen

**What happened.** In 3 of the 10 fits of part C (G&R 2022 hybrid, Das Exp. 2 both models) the search for the posterior mode ended at log posteriors of +10^5 to +10^14. These are not real. The population is a normal distribution cut off at zero. The search had moved the *location* μ of that normal far below zero in units of its spread, where almost no probability is left above zero. There the numerical integral for that probability is wrong by a large factor, and the likelihood divides by it. The sampler was stopped within a minute of starting, and its starting points were discarded. Only the log posterior values had been looked at, not the gains.

**Change.** The locations μ_A, μ_β and μ_ω of the population distribution must be ≥ 0, in addition to each person's values. A population in which hardly anyone slows down is still possible (μ = 0 with a small spread). This applies to all five data sets and to the recovery check.

**Extra check.** The probability integral is recomputed with many more nodes at the mode of every fit. If the log-likelihood changes by more than 1 unit in total, the number of nodes is raised until it does not, before sampling.

Everything else in part C stays as planned.

## Addendum 3 (14 Dec 2026, about 12:00 IST), before any size estimate from part C was seen

**Part C was stopped early to finish the paper.** The computer overheated and slept, and the whole of part C would have taken many more hours. 17 of the 40 chains had finished: all four chains of both models in Gupta and Rickard 2022 and 2024, and one chain in ds006502. This is a decision about time, taken without looking at any estimate of the gain.

**Not done:** the fits of Das Exp. 1, Das Exp. 2 and ds006502 (only the search for the mode and the accuracy check exist), the longer retry of fits that fail the diagnostics, the exact leave-one-out refits, and the whole recovery check.

**What follows from the rule of part C.** A size or bound is usable only if the recovery check was passed. It was not run, so no size or bound is usable for any data set, and the paper keeps saying that the size is not established. The constrained fits therefore do not replace the fits of plan 09 in the main table or figure. The finished fits of the two data sets are reported in the Supplement with their diagnostics, whatever they show, and are not used for any conclusion.
