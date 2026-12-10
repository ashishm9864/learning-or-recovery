# Analysis plan 04: calibrated inference, hierarchical model and upper bounds (Task 4)

Written 10 Dec 2026, before any analysis in this plan was run. When it was written, the Task 2 grid and the Task 3 library were still running. Code: `src/hier.py` (hierarchical model), `src/bootstrap4.py` (calibrated tests); report: `src/task4_report.py` → `results/task4_report.md`.

## 1. Questions

**Q1. Calibrated evidence.** The pooled likelihood ratio (LR) for G60 = 0 (On_RI2_R1 vs Hyb_RI2_R1) is large in several data sets: Task 1 ΔBIC up to +1,208 in Das Exp. 2. How surprising is that LR when there is **no** offline learning, given:
- person-to-person differences in dynamics;
- AR(1) residuals;
- the real schedules, missing data and N?

**Q2. Hierarchical estimates.** In a model with per-person random effects and population-level dynamics:
- what are G60 and G10 (in ms) in each data set?
- how well does each model predict held-out participants (leave-one-participant-out)?

**Q3. Upper bounds (the positive result).** What sizes of offline gain can each data set, and all of them together, rule out? What sizes can they not rule out?

**Q4. Das control group.** Das Exps 1–2 have a No-Breaks control group. Does the model predict the observed Breaks − No-Breaks difference at the post-training tests?

## 2. Data

| Data set | People analysed |
|---|---|
| Gupta & Rickard 2024 | 166 |
| Gupta & Rickard 2022 | 157 |
| Das 2025 Exp. 1 | 70 |
| Das 2025 Exp. 2 | 346 |
| OpenNeuro ds006502 | 30 |

- **Scoring and scale:** primary scoring (first sequences not scored, the Task 1 QC); time scale.
- **Das Exps 3–4** are not used. They have fixed 10 s rests and were added to study restart effects.
- **Gupta & Rickard 2026:** the data are not public (Task 0). The author is contacting the authors. Nothing is added here.

## 3. Calibrated tests: parametric bootstrap (Q1)

**Statistic.** For each data set: the pooled-fit LR of Hyb_RI2_R1 against On_RI2_R1 (primary) and of Hyb_RI1_R1 against On_RI1_R1 (secondary).
- Pooled fits have shared dynamics, per-person linear terms and the Task 1 precision weights.
- Fit settings are those of Task 2: 4 starts plus nested seeding.
- The observed LR is recomputed with the same settings.

**Null world.** The On_RI2_R1 (or On_RI1_R1) pooled fit to the same data set, giving the dynamics, each person's linear terms and residual SD. Each simulated person:
- is a resampled real person: their own block layout, their own scored/missing pattern, their linear terms and their SD;
- gets η and τr multiplied by log-normal person factors with the Task 2 spreads (SD of log: 1.12 and 0.82);
- has AR(1) residuals within blocks, with ρ estimated from the null fit's within-block residuals in that data set.

The simulated data set has the real N and is analysed exactly as the real one.

**Test.** B = 200 null data sets per data set and pair, so the smallest possible p is about 0.005. p = (1 + #{LR* ≥ LR_obs}) / (B + 1). Threshold 0.05, Holm-corrected over the 5 data sets (primary pair).

**Sensitivity:**
- the same bootstrap without person spread, which shows how much the spread matters;
- the uncalibrated χ² mixture threshold 2.71, for comparison.

## 4. Hierarchical model (Q2)

**Likelihood.** Person *i*, scored sequence *k*:

  y_ik = x_k(θ, schedule_i)ᵀ b_i + e_ik

- **x_k:** the Task 1 state vector (1, U, I, W). P is omitted because it is zero on scored sequences.
- **Shared dynamics θ:** η, G60, s, a, τr, ρ, φ, λ, as the model has them.
- **b_i:** per-person (y∞, A, β, ω) ~ N(μ, Σ) — start, asymptote, RI weight and warm-up. Without RI, β is dropped.
- **e_ik:** AR(1) within blocks, with shared ρ_ar. A gap of g sequences (dropped sequences) gives correlation ρ_ar^g, which is exact for an AR(1) process.
- **Per-person SD:** log σ_i ~ N(m_σ, s_σ).

b_i is integrated out analytically: the model is linear in b_i, and we use the Woodbury identity on the whitened data. σ_i is integrated out by 12-point Gauss–Hermite quadrature. So the sampler sees only population-level parameters, and the per-person marginal log-likelihood is available for leave-one-participant-out comparison. b_i is Gaussian and may be negative, unlike the non-negative constraints in the maximum-likelihood fits. This is stated as a difference.

**Priors** (stated, weakly informative, on the natural time scale in seconds):

| Parameter | Prior |
|---|---|
| G60 | Uniform(0, 0.998). Flat on the gain scale, so upper bounds are not pulled towards 0 by the prior. |
| s | Uniform(0, 1), i.e. τc log-uniform on [0.5, 2000] s |
| log η | N(log 0.02, 1.5), truncated to [log 10⁻⁴, log 0.5] |
| log a | N(log 0.02, 1.5), truncated to [log 10⁻³, log 0.95] |
| log τr | N(log 20, 2), truncated to [log 0.5, log 1000] |
| log ρ | N(log 10, 2), truncated to [log 1.5, log 1000] |
| φ | Uniform(0, 1) |
| log λ | N(log 2, 1.5), truncated to [log 0.2, log 30] |
| μ | y∞ ~ N(1, 2); A ~ N(1, 2); β ~ N(0, 5); ω ~ N(0, 2) |
| Σ | scales: half-normal(1) for y∞, A and ω, half-normal(5) for β; correlations LKJ(2) |
| m_σ, s_σ | m_σ ~ N(log 0.3, 1); s_σ ~ half-normal(1) |
| ρ_ar | Uniform(−0.5, 0.95) |

**Prior predictive check** (before any posterior fit):
- 500 prior draws, each simulating the G&R 2024 schedules for 40 people.
- Reported: quantiles of the group-mean sequence time in the first and last training blocks, the share of draws whose group mean is outside [0.2, 10] s, and the within-block slowing.
- **Rule:** if more than 20% of draws give a group mean outside [0.2, 10] s, the μ priors are halved in width once, and the change is recorded. No other prior is changed.

**Models:** On_RI2_R1, Hyb_RI2_R1, On_RI1_R1 and Hyb_RI1_R1, for each of the 5 data sets (20 fits).

**Sampler:** NUTS (NumPyro, CPU), 4 chains × 1000 warm-up + 1000 draws, target acceptance 0.9.
- **Diagnostics reported:** R-hat, bulk and tail ESS, divergences.
- **A fit passes if:** max R-hat < 1.01, min bulk ESS > 400 and divergences < 1% of draws.
- **If it fails:** rerun once with 2000/2000 draws and target acceptance 0.95. If it still fails, the fit is reported as failed, and a Laplace approximation (mode plus inverse Hessian) is reported instead, labelled as such.
- **If NUTS is too slow** (a projected > 3 h for all fits), use 2 chains, or fall back to SVI. Either change is recorded.

## 5. Model comparison and checks (Q2)

**PSIS-LOO over participants.** The pointwise log-likelihood is the per-person marginal (random effects and σ_i integrated).
- Reported: elpd_loo differences (Hyb − On, per RI form) with SE, and Pareto-k.
- **Pareto-k > 0.7:** up to 5 such participants per fit get exact leave-one-out refits (2 chains × 500/500). With more than 5, the comparison is flagged as unreliable.
- **Decision language:** a difference is "clear" if |Δelpd| > 2 SE. It is "decisive" only if it is clear in the same direction in at least 3 of the 5 data sets.

**Posterior predictive checks** (200 posterior draws; replicated data for the same people, drawing b_i and σ_i from their conditional posteriors):
1. The group mean of the first block after each long (≥ 300 s) rest, observed vs replicated (the G&R and Das tests).
2. Within-block slowing: the mean of positions 8–10 minus the mean of positions 2–4 within training blocks of ≥ 10 sequences. In data sets with shorter blocks: the last 2 positions minus positions 2–3.

Reported: the posterior predictive p-value and the observed and replicated values.

## 6. Upper bounds and equivalence (Q3)

**Gains in ms** (the Task 2 definition; the same in every design): the gain of a rest of D seconds after the first block of 10 sequences,

  G(D) × μ_A × U_1 × 1000, with D = 10 s (G10) and D = 60 s (G60).

**Per data set:** the one-sided 95% upper bound is the posterior 95th percentile, from Hyb_RI2_R1 (primary) and Hyb_RI1_R1 (secondary).

**Prior domination.** A bound is flagged "prior-dominated" if the posterior SD of G(D) is more than 0.8 × its prior SD. G60 in ds006502 (only 10 s rests) is expected to be flagged.

**Combined across data sets.** On the fraction scale, G(D):
- **(a) Common effect:** the product of the per-data-set posterior densities (kernel estimates reflected at 0). This is valid because every G60 prior is the same flat prior.
- **(b) Random effects:** G_k ~ N⁺(m, τ), with m ~ Uniform(0, 1) and τ ~ half-normal(0.1), by grid integration over the per-data-set likelihoods (the posterior kernels).

Reported: upper bounds for m and for a new study's G_new. They are converted to ms with the G&R 2024 posterior median of μ_A × U_1, and also with each data set's own scale.

**Equivalence statement.** For 25, 50 and 100 ms: "ruled out" if above the 95% upper bound, otherwise "not ruled out". This is given per data set and combined.

## 7. Das control group (Q4)

**Fit.** Das Exps 1 and 2 are fitted jointly: the Breaks and No-Breaks groups share dynamics. This is already how the hierarchical model handles their per-person schedules.

**Quantity.** The Breaks − No-Breaks difference in group-mean sequence time over the post-training test blocks (the blocks after the 303 s rests).
- **Observed:** with a 95% CI from a participant bootstrap (2,000 resamples).
- **Predicted:** the posterior predictive difference under Hyb_RI2_R1 and On_RI2_R1.

A model "fails" this check if the observed difference is outside its 95% posterior predictive interval.

## 8. What would change the conclusion

- **Calibrated p < 0.05 in a data set** (after Holm) for the primary pair: the data contain structure that the no-offline null with realistic heterogeneity does not produce. We would then say that, under these RI forms, an offline term is supported in that data set. If this happens in data sets other than Das 2, which is already large, the headline "existing data cannot show offline learning" is revised, and the author is asked (CLAUDE.md §4).
- **Calibrated p > 0.05 everywhere:** the large uncalibrated ΔBICs are explained by heterogeneity and misfit, and this is said plainly.
- **LOO "decisive" for Hyb** (§5): reported as evidence for the offline term; again the author is asked before the headline changes.
- **Upper bounds:** if the combined common-effect 95% bound on the 60 s gain is below 25 ms, the paper states that 60 s gains above 25 ms are ruled out (under the model), and so on for the other sizes.
- **The Das control check:** if Hyb_RI2_R1 fails it and On_RI2_R1 passes, this is evidence against offline learning in Das; and the reverse.

## 9. Labels

- Everything above is confirmatory, as planned here.
- The two-timescale RI form and the held-out-participant test remain exploratory in origin (CLAUDE.md §4). The paper says so where they appear.
- Any analysis added after seeing these results will be labelled exploratory.

## Addendum (10 Dec 2026, before the bootstrap and before any posterior was inspected)

1. **Prior predictive check (§4).**
   - At the planned μ widths, 37.8% of prior draws gave a group mean outside [0.2, 10] s, so the rule fired.
   - As planned, the μ widths were halved once: y∞ ~ N(1, 1), A ~ N(1, 1), β ~ N(0, 2.5), ω ~ N(0, 1).
   - After halving, 28.2% of draws are still outside. The rule allows only one change, so no further change was made.
   - Both checks are in `results/task4_prior_check.json`.
2. **Bootstrap size (§3), cut for compute.** A pooled fit pair takes 10–28 s on the busy machine, so the planned 2 × 5 × 200 refits (about 11 core-hours) do not fit next to the other Task 2–4 runs. The cut:
   - B = 200 for the primary pair (two-timescale RI), as planned;
   - B = 100 for the secondary pair (one-timescale RI);
   - B = 50 for the no-spread sensitivity check (primary pair only).

   For speed, every fit uses 2 random starts plus seeds, for the real data and for every bootstrap data set alike:
   - real data: seeded at the Task 1 pooled estimates;
   - bootstrap data: seeded at the null world's and the real-data hybrid's estimates.

   The same procedure is used on both sides, so the calibration stays valid. With B = 100 the smallest possible p is about 0.01.
3. **Sampler (§4), compute rule.** A pilot on the shared machine ran at 1–6 s per NUTS iteration in early warm-up. That projects to more than 3 h for the 20 fits at 4 chains, so the pre-specified fallback was used: **2 chains** × 1000 warm-up + 1000 draws. Retries also use 2 chains, with 2000/2000. The pass rule is unchanged (R-hat < 1.01, bulk ESS > 400, divergences < 1%). Fits run in this order: the primary pair (RI2) on all data sets, then the RI1 pair.
4. **Operational details fixed before any posterior was inspected.**
   - **Das control (§7):** the post-training test is the scored positions 2–10 of each block that follows a 303 s rest:
     - Breaks: blocks 6 and 11;
     - No-Breaks: blocks 3 and 5.

     Positions are capped at 10 because the No-Breaks block 3 runs for 17–28 sequences while Breaks block 6 has about 10. The first 10 sequences are comparable in both groups. Each person's mean over these positions is taken first; then the group difference (Breaks − No-Breaks). It is reported for each 303 s test and for their average (primary).
   - **Combined bound for G10 (§6a):** G60 has the same flat prior everywhere, so its common-effect posterior is the product of the per-data-set posteriors. G10 does not have a flat prior (it is derived from G60 and s). Its combined posterior is therefore Π_k post_k(g) / prior(g)^(K−1), with the prior density estimated from 20,000 prior draws. The same likelihood kernels post_k(g) / prior(g) are used in the random-effects combination (§6b).
5. **Retry initialisation (§4), fixed on 10 Dec after the first fit failed and before any other posterior was inspected.**
   - **What happened:** in Das Exp. 1 Hyb_RI2_R1 the two chains settled in different modes. The mean total log-likelihood was −722 in one chain and −798 in the other (100 divergences in the second). Max R-hat was 1.83.
   - **The rule:** the planned retry (2000/2000, target 0.95) starts **every chain at the draw of the first run with the highest total log-likelihood**. All other settings are as planned.
   - **What is reported:** if the first run found a second mode, its log-likelihood gap to the main mode is given next to the fit. The posterior is then the posterior around the main mode, and the report says so.
   - **If the retry still fails:** the Laplace fallback applies, as planned.
6. **Quadrature error found and fixed (10 Dec, before any posterior was used for inference).**
   - **The error:** the planned 12-point Gauss–Hermite quadrature over log σ_i used fixed nodes, m_σ + s_σ·√2·t_k. Each person's likelihood in σ_i is far narrower than the population spread s_σ, because a person has 100–500 scored sequences. So the fixed nodes missed the peak. On the first G&R 2024 fit, the log-likelihood was off by up to 3.8 units per person and 50–80 units in total, compared with a 4,001-point grid. The error varied with (m_σ, s_σ) and produced false modes: the two chains of G&R 2024 Hyb_RI2_R1 disagreed only on m_σ and s_σ.
   - **The fix:** adaptive Gauss–Hermite quadrature. For each person, the nodes are centred on the product of a Gaussian approximation to their likelihood in log σ_i (peak at the residual sum of squares after integrating b_i) and the population factor N(m_σ, s_σ). 8 nodes are used. Against the 4,001-point grid, the error is below 0.0005 log-units per person on real fits (G&R 2024, Das Exp. 1) and below 0.002 on the test cases (`tests/test_hier.py`). The integral is the same; only its numerical evaluation changed.
   - **What was rerun:** every hierarchical fit. The three first-run fits made with the old quadrature are kept in `results/task4_ckpt/hier_v1_quadrature_bug/` for the record and are not used.
7. **SVI fallback for the secondary pair (§4 compute rule).** The first runs took 35 min (G&R 2024) and a projected 5 h (G&R 2022) per fit on the shared machine. So the secondary pair (On_RI1_R1, Hyb_RI1_R1) is fitted with the planned SVI fallback, and the primary pair keeps NUTS.
   - **SVI settings:** a full-rank Gaussian guide in the unconstrained space; 10,000 steps of clipped Adam (step 0.005); 2 particles; best of 3 restarts; 2,000 posterior draws.
   - **Labelling:** SVI posteriors are labelled as such. Their LOO and bounds are approximate, and SVI tends to understate posterior width.
8. **Monte Carlo precision extension (decided after seeing the B = 200 results, so labelled exploratory).**
   - **Why.** With B = 200, the Holm-adjusted bootstrap p-values for the primary pair were:
     - Das Exp. 2: 0.025 (0 of 200 null LRs ≥ observed);
     - G&R 2024: 0.040 (1 of 200);
     - G&R 2022: 0.045 (2 of 200).

     These are within Monte Carlo error of 0.05. The Clopper–Pearson upper limits, after the same Holm multipliers, are 0.09–0.11.
   - **The extension.** For these three data sets only, B is extended to 1,000. The new draws use the same simulator, seeds scheme and fitting procedure, and the first 200 draws are reused. Das Exp. 1 and ds006502 keep B = 200, because their p-values (0.07 and 0.36 before Holm) are far from the threshold. The Holm rule is unchanged.
   - **Status.** The B = 200 result is the confirmatory one and is reported first. The B = 1,000 result is a check of Monte Carlo error.
   - **Before the extension:** the optimizer-effort check (`--check`) found that the light bootstrap search agreed with the full Task 1 search in 24 of 24 null data sets (`results/task4_bootstrap_optcheck.csv`).
9. **Reduced NUTS retry for G&R 2022 (§4 compute rule; 10 Dec, before any G&R 2022 posterior was used).**
   - **Why.** Both G&R 2022 primary fits failed the diagnostics at the first run:
     - On_RI2_R1: R-hat 1.029, bulk ESS 61;
     - Hyb_RI2_R1: R-hat 1.83, because the chains sat in different modes.

     The planned retry (2 sequential chains × 2000/2000, target 0.95) ran at 3–6 s per iteration on the shared machine. That projects to 12 h or more, well beyond the 3 h job limit.
   - **The reduced retry.** Same start as addendum 5 (every chain starts at the first run's best draw), with these changes:
     - 2 chains, each run as its own single-chain process with seeds 0 and 1, then joined (`--merge`). numpyro's parallel chain method failed at initialisation for this model;
     - 1000 warm-up and 1000 samples per chain;
     - target acceptance 0.9.
   - **Fallback.** If a reduced retry still fails the diagnostics, the plan's Laplace fallback is used and labelled.
   - **Unchanged.** The G&R 2024 retries keep the planned 2000/2000 setting, because they finish within the limit.

10. **Outcome of the NUTS retries and the Laplace fallback (10 Dec, 14:55 IST; recorded as it happened).**
    - G&R 2022 On_RI2_R1 (two single-chain runs, joined): max R-hat 1.12, min bulk ESS 17. G&R 2024 Hyb_RI2_R1 (2 chains, 2000/2000): max R-hat 1.063, min bulk ESS 68. Both fail the rule in §4, so both use the Laplace fallback, as planned.
    - In both fits the worst-mixing parameters are the slow-fatigue terms of two-timescale RI (φ, τr, ρ), not G60.
    - Because a Laplace approximation can be poor when nuisance parameters are weakly identified, the report adds an exploratory table: each Laplace-based bound next to the same bound from the NUTS draws that failed the diagnostics. Inference uses the Laplace numbers, as the plan says.

11. **Stop rule for the exact LOO refits (10 Dec, 15:05 IST; before any refit result was looked at).** About 45 exact refits remain (up to 5 per fit with Pareto-k > 0.7; fits that use the Laplace fallback have none). No new refit starts after 00:30 IST on 11 Dec. A participant whose refit did not run keeps the PSIS value, and the comparison is marked "less reliable" in the LOO table, as the report already does when more than 5 participants have k > 0.7. The stop time is in `results/logs/task4_loo_stop_at.txt`, which only this run writes; a clean clone runs every refit.

12. **Reporting decisions and an exploratory heterogeneity analysis (10 Dec, ~20:00 IST; decided by the author after seeing the Task 4 results).** Everything in this item was chosen after the results were known, so it is labelled exploratory, except where it only fixes how planned results are reported.
    - **Primary result.** The pre-planned calibrated test with B = 200 (Holm over the 5 data sets) is the primary result. The B = 1,000 run (addendum 8) is reported as an exploratory precision check. Both are given with their Monte Carlo uncertainty (Clopper–Pearson 95% interval of p, and the Holm-adjusted upper limit).
    - **Upper bounds.** The combined common-effect bound (91 ms) is not a headline number, because the data sets disagree. The paper reports the G60 estimate of each data set with its interval and a heterogeneity estimate.
    - **Heterogeneity (exploratory).** On the fraction scale of G60 (two-timescale RI, hybrid model):
      - τ, the between-data-set SD of the random-effects model already fitted in §6 (posterior median and 90% interval);
      - Cochran's Q and I², from a normal approximation of each data set's posterior (mean and SD), with inverse-variance weights. This is descriptive only: posteriors near 0 are skewed, and three fits use the Laplace fallback;
      - the fold range of the per-data-set medians in ms.
      No threshold and no test of a moderator: with 5 data sets a moderator analysis has no power. Candidate reasons (block type, lab vs online, countdown and preplanning) are tabulated as design features and discussed, not tested. Block type is read from the data (constant sequences per block = sequence-limited); setting and countdown come from the source papers.
    - **Wording.** The human-data conclusion is: "a model without offline learning is rejected in two data sets, but the missing process is not identified (it could be offline learning, slow fatigue or restart effects), and its size varies about tenfold between experiments." The paper does not claim offline consolidation.
