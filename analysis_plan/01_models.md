# Analysis plan 01: model upgrade (Task 1)

Written and committed on 9 Dec 2026, **before** any of the fits below were run. The Task 0 spot check refitted two existing models only to verify old numbers. Anything decided after seeing Task 1 results will be marked "exploratory" in the report and the paper.

## 1. Question

Gupta & Rickard's model fits the data best with offline learning added, but it has no restart effects, and its reactive inhibition (RI) has one recovery time constant. Once these are added, do the human data still need offline learning, and how large can it be?

Secondary questions:
- Does the model ranking survive changes in scoring, response scale and RI form?
- Which term, if any, explains why every earlier model underpredicts the improvement across the 300 s rest?
- Does describing offline learning by identifiable gains (G10, G60) remove the fits that sit at a parameter bound?

## 2. Model set

All models predict the time per correct sequence, y_k, for sequence k, the j-th sequence of its block (j = 1, 2, ...).

**Skill.** U = 1 − S, starting at U = 1.
- Each practised sequence: U ← (1 − η) U.
- A rest of D s: U ← U (1 − G(D)), with G(D) = κ (1 − e^{−D/τc}).

**Reactive inhibition.**
- I1 and I2 start at 0.
- Each sequence adds a (1 − I_i) to each.
- A rest multiplies I1 by e^{−D/τr1} and I2 by e^{−D/τr2}.
- The total is I = (1 − φ) I1 + φ I2, with τr2 = ρ τr1 and ρ ≥ 1.5, so the slow component is always slower (τr1 < τr2).
- One-timescale RI is φ = 0.

**Restart terms.** At every block start, including the first block of the session:
- (a) Preplanning offset: π added to the first k_p sequences of each block. k_p = 1 is primary, k_p = 2 a sensitivity check. π has free sign, because the first sequence also contains the start latency from block onset.
- (b) Warm-up decrement: ω e^{−(j−1)/λ} with ω ≥ 0. It fades over the first few sequences; λ is in sequences.

**Prediction.** y_k = y∞ + A U_k + β I_k + π P_k + ω W_k + ε_k, with A ≥ 0, β ≥ 0, ω ≥ 0 and ε ~ N(0, σ²/w). On the keys-per-second scale the U, I and W terms change sign.

**Offline learning reparameterised (W2).**
- Searched coordinates:
  - G60 = G(60 s), the fraction of the remaining skill gap closed by a 60 s rest, in [0, 0.998];
  - a shape coordinate s ∈ [0, 1] that places log τc linearly between 0.5 s and the largest τc compatible with κ ≤ 0.999 (capped at 2000 s).
- κ = G60 / (1 − e^{−60/τc}). G10 = κ (1 − e^{−10/τc}).
- **Unit:** a fraction of the remaining gap, reported in percent. It is also translated into ms per sequence at the end of training, for a typical participant.
- s = 0 is an instantaneous step (G10 = G60 = G300). s = 1 is the slowest admissible consolidation.

**Main family (12 models).** Learning {Online (G60 = 0), Offline (η = 0), Hybrid} × RI {one-timescale, two-timescale} × restart {off, on (k_p = 1)}. Names follow `Hyb_RI2_R1`.

**Descriptive baselines.** Power law U = (k + 1)^{−α} and exponential curve U = (1 − η)^k, each with restart off and on. Neither has RI or rests.

**Kept for continuity.**
- The old five: `M_Full` = `Hyb_RI1_R0`, `M_OnlineRI` = `On_RI1_R0`, `M_OfflineWithRI` = `Off_RI1_R0`, `M_OfflineOnly` = `Off_none_R0`, `M_Descriptive` = `Pow_R0`.
- They are fitted with the old (κ, τc) coordinates, to check that the new code reproduces the old maximum likelihoods.

**RI-form sensitivity.** Linear accrual (I ← I + 1, a fixed) for one- and two-timescale RI (`RI1lin`, `RI2lin`), in the Online and Hybrid models with restart on.

## 3. Data, scoring and scale

- **Data sets:** Gupta & Rickard 2024 (166 people), Gupta & Rickard 2022 (157), Das et al. 2025 Exp. 1 (70). Same files, QC and exclusions as before.
- **Primary scoring rule: unchanged.** The first sequence of each block is not scored, as in the source papers and the existing pipeline. Changing the primary outcome would require asking the author (CLAUDE.md §4). Scoring first sequences, now that they are modelled, is the key sensitivity analysis.
- **Primary response scale: unchanged,** time per sequence in seconds. Sensitivity: log time and keys per second (5 / y).

**Levels of analysis.**
- **Group means:** 2024 only, because only 2024 has equal block lengths. Per group, and jointly with shared dynamics and own linear terms per group.
- **Individuals:** 2024 and 2022. Das is not fitted individually because it has too few sequences per person.
- **Pooled:** all three data sets. Shared dynamics; per-person y∞, A, β, π, ω; per-person precision weights.
  - New: the weights are estimated without a model, from the spread of successive within-block differences of scored sequences (positions ≥ 2).
  - The same weights are used for every model within a scoring × scale variant, so likelihoods are comparable.
  - This replaces the old weights taken from M_Full residuals, which would favour that model's family. **Decided before seeing any Task 1 results.**

**Data used in each fit.**
- **All scored data** (training plus test) for the comparisons.
- **Training blocks only** for retention forecasts. Group joint, per group and pooled fits on training data forecast every scored sequence after the 300 s rest.

## 4. Primary comparison, test and threshold

- **Primary comparison:** `Hyb_RI2_R1` vs `On_RI2_R1`. Does adding offline learning to the richest online model improve the fit? Pooled fits, each data set, primary scoring, time scale.
- **Statistic:** ΔBIC = BIC(On) − BIC(Hyb).
- **Threshold.**
  - ΔBIC ≥ 10: offline learning favoured.
  - ΔBIC ≤ −10: offline learning not favoured.
  - Otherwise: inconclusive.
- **This BIC is not calibrated** (κ = 0 lies on a boundary, residuals are autocorrelated, W5). The Task 1 verdict is therefore provisional and is labelled "uncalibrated". The calibrated test is Task 4.

**Secondary comparisons, all reported.**
1. **Full ranking of the main family and baselines** per data set and level, by BIC (and AIC).
2. **Ranking stability.** Variants:
   - first sequences scored vs not;
   - time, log time and keys/s;
   - RI form (saturating one-timescale, saturating two-timescale, linear one- and two-timescale).

   Report:
   - the best model;
   - the rank of `Hyb_RI2_R1`;
   - ΔBIC(On − Hyb) within each RI form and restart setting.

   "Stable" means the same best model and the same sign of the primary ΔBIC in every variant.
3. **Restart terms.** ΔBIC(R0 − R1) within each learning × RI cell, with and without first sequences scored; also k_p = 2 for `Hyb_RI2_R1` and `On_RI2_R1`.
4. **Individuals.** Fraction of people for whom each model has the lowest BIC. Fraction with ΔBIC(On − Hyb) ≥ 10 and ≤ −10 within RI2_R1.
5. **Retention bias.** For each model, mean(predicted − observed) over scored test sequences, and over the first test block alone. Positive means the model underpredicts the improvement. Also the "no change" reference (mean of the last training blocks). A term "removes the underprediction" if adding it moves the mean bias over the first test block to within ±0.03 s of zero (about half the group-mean noise SD) in the joint group forecast.
6. **Bounds (W2).** Share of hybrid fits with any parameter at a bound, under the old (κ, τc) and new (G60, s) coordinates, split into:
   - "no offline gain" (G60 or κ at 0);
   - "consolidation speed unidentified" (s at 0 or 1; τc at a bound; κ at its upper bound);
   - "no online learning" (η at its lower bound);
   - nuisance parameters at bounds (a, τr, ρ, φ, λ).
7. **Size of offline learning.** G10 and G60, with the implied κ and τc, from `Hyb_RI2_R1` and `Hyb_RI1_R1` pooled fits, in % and in ms. Intervals are left to Task 4.

## 5. What would change the conclusion

- If `Hyb_RI2_R1` beats `On_RI2_R1` by ΔBIC ≥ 10 in all three pooled data sets and in every scoring and scale variant, the summary's statement that "adding κ never reliably helps" becomes "the in-sample fit favours offline learning even against richer RI and restart terms (uncalibrated)". Task 4 then decides.
- If the sign flips across variants, the in-sample ranking is fragile. The paper must say that no ranking-based conclusion about offline learning is robust.
- If two-timescale RI or restart terms remove the 300 s underprediction, that unexplained result (3.5 in the paper outline) gets an explanation. If no term removes it, it stays as an open result.
- If the reparameterisation does not reduce bound hits, report that. Offline-learning size is then summarised by bounds and intervals on G, not by point estimates.

## 6. Fitting details fixed in advance

- **Search.** Multi-start L-BFGS-B with exact gradients. Each model is seeded by the optima of every model nested in it. 12 starts (group, individuals) or 8 (pooled), 200 screened points. Retry with 5× the starts if fewer than 3 restarts agree.
- **Parameter counts.** AIC and BIC count:
  - only linear terms whose column is nonzero on scored observations (for example π is not counted when first sequences are not scored and k_p = 1);
  - the offline shape as zero parameters when the scored data contain one rest length.
- **Seeds:** fixed (`SEED`).
- **Exploratory labels.** Already exploratory from earlier work: two-timescale RI and the held-out-participant test.
