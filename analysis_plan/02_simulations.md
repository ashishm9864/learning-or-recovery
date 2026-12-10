# Analysis plan 02: simulation engine v2 (Task 2)

Written 9 Dec 2026, before any simulation in this plan was run. Code: `src/simulate2.py`; report: `src/task2_report.py` → `results/task2_report.md`.

## 1. Questions

**Q1. Headline check.** Benchmark 1 found that BIC picks "Offline only" in 78% of simulated group data sets when the truth is Online + RI. Does this survive realistic cohorts? Realistic here means:
- N different people;
- AR(1) noise;
- the real quality-control (QC) rules;
- restart terms.

Does it get better or worse as N grows?

**Q2. Identifiability under realistic conditions.**
- How well is G60 (the primary estimand) recovered?
- Is the gain in ms over a 60 s rest at the end of training recovered?
- Do profile intervals for G60 have an upper bound?

**Q3. Power.**
- What is the power to reject G60 = 0, by design and N, with a threshold calibrated by simulation to a 5% false-positive rate?
- What N is needed to detect a 60 s offline gain of 25, 50 or 100 ms?

**Q4. Slow fatigue as a rival (author decision 4).** Two-timescale RI whose slow component recovers over minutes can produce the extra gain after a 300 s rest without any offline learning.
- How often does an analysis that has only one-timescale RI misread it as offline learning?
- Can any design tell the two apart?

**Q5. Fair comparisons.** Designs compared at equal total rest and at equal session length.

## 2. How a simulated study is generated

**Calibration** (`results/task2_calibration.json`) uses Gupta & Rickard 2024 (166 people) with the primary scoring: first sequences not scored, time scale. Each model below is fitted pooled to these data. Each fit is one **world**:

| World | Meaning |
|---|---|
| Exp_R1 | online learning only |
| Off_none_R1 | offline learning only |
| On_RI1_R1 | online + RI |
| Off_RI1_R1 | offline + RI |
| Hyb_RI1_R1 | hybrid + RI |
| On_RI2_R1 | online + slow fatigue |
| Hyb_RI2_R1 | hybrid + slow fatigue |

Every world carries restart terms (R1), because the 01b trigger fired. Each world stores:
- its shared dynamics;
- the per-person linear terms (y∞, A, β, π, ω);
- the per-person residual SD.

**A simulated person** is drawn as follows.
1. **Linear terms and SD.** Resample one real person's linear terms and residual SD from the world, jointly.
2. **Dynamics.** Multiply the shared η and τr by log-normal person factors that keep the median. G60 > 0 gets a log-normal factor that keeps the mean, with the η spread, and is capped at 0.9. So the cell's G60 is the population mean.
3. **Size of the spreads.** The spreads are a method-of-moments empirical-Bayes estimate:
   - σ_between² = max(0, σ_observed² − σ_estimation²);
   - σ_observed is the robust SD (MAD) of the log of the per-person estimates in the Task 1 individual On_RI1_R1 fits, using fits not at a bound;
   - σ_estimation is the same robust SD when 100 simulated people all share identical true values. These people have the real schedules, real noise and real QC.
4. **Noise.** AR(1) within each block (it restarts at each block). The lag-1 autocorrelation ρ is estimated from the within-block residuals of the Hyb_RI2_R1 calibration fit.
5. **QC, as in the real pipeline.**
   - Sequences are dropped at random at the observed post-error plus bad-keys rate.
   - Outliers are added at the observed outlier rate, as slowdowns by a factor of e^(0.5 + |N(0, 0.5)|).
   - The 4-MAD rule is then applied on log time, using each person's block medians.
   - First sequences are not scored (primary).

**The truth grid** (Task 2.3; for Q2, Q3 and Q5):
- κ ∈ {0, 0.05, 0.10, 0.15, 0.25, 0.40};
- τc ∈ {5, 30, 120} s;
- τr ∈ {20, 50, 150} s;
- RI ∈ {one-timescale, two-timescale};
- restart on or off.

Each cell is reported with its true G60 = κ(1 − e^(−60/τc)) and its true gain in ms.

**The gain in ms** is the gain from a 60 s rest taken after the first block of 10 sequences: G60 × A × U₁ × 1000, where U₁ is the remaining gap after that block.
- Every design starts with the same first block, so this number does not depend on the design. It is also linear in G60.
- A gain measured at the end of training would not be linear: more offline learning leaves less gap to close, so the gain in ms there peaks at about 20 ms in D1, whatever G60 is.
- The targets 25, 50 and 100 ms correspond to G60 = 0.035, 0.070 and 0.14 (one-timescale RI), and 0.033, 0.067 and 0.13 (two-timescale RI). For comparison, the 2024 pooled fits give G60 = 0.12–0.17.

**Calibration values.** The calibration was run while this plan was being written. It refits only models already fitted in Task 1; the BICs match `results/task1_pooled_fits.csv`.
- AR(1) ρ = 0.42.
- Random-drop rate 0.095; outlier rate 0.037.
- Between-person SD of log η = 1.12 (observed 1.27; estimation noise alone 0.59).
- Between-person SD of log τr = 0.82 (observed 1.26; estimation noise alone 0.95).

How each cell is built:
- **Base world.** Hyb_RI1_R1 for one-timescale cells and Hyb_RI2_R1 for two-timescale cells. The base world supplies the linear terms, η, a, φ and λ; the cell's κ, τc and τr replace the rest.
- **Two-timescale cells.** The fast time constant is τr1 = τr from the grid. The slow time constant is τr2 = max(180 s, 1.5 τr). 180 s matches the slow component fitted to the 2024 data (175 s).
- **Restart off.** π = ω = 0.
- **κ = 0.** τc has no effect, so the three τc copies are one cell. That leaves 5 × 3 × 3 × 2 × 2 + 3 × 2 × 2 = **192 unique cells**.

**Designs.** Each has blocks of 10 sequences:

| Design | Rests | Notes |
|---|---|---|
| D1 | 11 × 10 s | |
| D1b | 11 × 27.3 s | same total rest as D4 |
| D1L | 10 s rests | as many blocks as fit in the session length of D4, using the median sequence time of the 2024 data |
| D2 | 10/30 s | + a 300 s test |
| D3 | 5/15/45/90 s | + a 300 s test |
| D4 | optimised | optimised against one-timescale RI |
| D4t | optimised (≤ 200 s) | + a 300 s test; same total rest as D2 |
| D5 | optimised (T-optimal) | optimised against one-timescale RI |

D4, D4t and D5 are taken unchanged from `results/benchmark2_designs.json`. Comparison sets:
- **Equal total rest:** {D1b, D4, D5}; and {D2, D4t}.
- **Equal session length:** {D1L, D4, D5}.

## 3. How a simulated study is analysed

**Group means (primary).**
- The mean over people at each block × position, weighted by the number of people contributing.
- Fits use 4 multistarts (40 screened points). This was cut from 6 after the pilot (see the addendum).
- Larger models also start from the optima of the models nested in them, so the likelihood ratio (LR) is always ≥ 0.

**Pooled fits (secondary; N ≤ 40 only, because of compute).**
- Shared dynamics with per-person linear terms.
- Precision weights as in `src/refit.py`.

**Test of offline learning.**
- LR = 2 × [NLL(On_RIx_R1) − NLL(Hyb_RIx_R1)].
- **Primary:** the two-timescale pair (x = 2). It contains the slow-fatigue rival, and the human data favour it.
- **Secondary:** the one-timescale pair (x = 1).

**The test is reported three ways:**
1. **Calibrated.** The threshold is the 95th percentile of LR in the matched null cell (κ = 0, same nuisance values, design and N). This is the best case, because it assumes the nuisance values are known. Power is reported against this threshold.
2. **Uncalibrated, likelihood ratio.** LR > 2.71, the 5% point of a 50:50 mixture of χ²₀ and χ²₁.
3. **Uncalibrated, BIC.** ΔBIC(On − Hyb) > 10, the Task 1 rule.

The false-positive rates of rules 2 and 3 are reported in every null cell.

**Model selection (Q1).** The models are the 7 worlds plus Pow_R1. The selected model is the one with the lowest BIC on group means.

**Profiles (Q2).** The profile of G60 for Hyb_RIx_R1, with x matched to the truth.
- Grid: G60 ∈ {0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.60, 0.80, 0.95}.
- 95% interval: the set where the profile LR < 3.84, read off the grid with linear interpolation.
- Reported: coverage, whether the interval is bounded above (it excludes 0.95), and whether it excludes 0.

## 4. Runs and Monte Carlo error

| Part | Cells | Designs | N | Reps |
|---|---|---|---|---|
| grid | 192 | all 8 | 10, 40, 160 | 500 in headline cells, 200 elsewhere |
| ss | effect at 60 s of 0, 25, 50, 100 ms; τc = 30, τr = 50, restart on; RI one- or two-timescale | all 8 | 10, 20, 40, 80, 160, 320 | 500 |
| conf | 7 worlds (+ i.i.d.-noise ablation of On_RI1_R1 under D1, N = 10/40/160, 500 reps) | D1; D2, D4, D5 | D1: 10–320; others: 10, 40, 160 | D1: 1000; others: 500 |
| prof | κ ∈ {0, 0.15, 0.40}, τc = 30, τr = 50, restart on, RI one- or two-timescale | D1, D2, D4, D5 | 40 | 200 |
| pooled | as ss | D1, D2, D4, D5 | 10, 20, 40 | 200 |

Notes on the table:
- **grid:** the headline cells are κ ∈ {0, 0.15}, τc = 30, τr = 50, restart on, both RI forms.
- **ss:** the target in ms is the population gain from a 60 s rest after the first block (τc = 30 s).
- **Monte Carlo error:** every percentage gets its binomial Monte Carlo SE. Calibrated thresholds also get a bootstrap SE.

**Cuts relative to TASKS.md, and why.**
- The grid uses N ∈ {10, 40, 160}, not all six values. All six are used for the sample-size curves (part ss), which answer the N question directly.
- Pooled fits are limited to N ≤ 40, because pooled cost grows with N.
- The hierarchical analysis waits for Task 4.

Seeds are fixed per unit: `default_rng([20260101, crc32(unit key)])`. Each unit is checkpointed in `results/task2_ckpt/` and logged in `results/logs/`.

## 5. What counts as held, weakened or failed

**Q1. The 78% headline**, under On_RI1_R1 truth, D1, N = 40, group means. "Offline" means any model with offline learning: Off_none, Off_RI1 or Hyb.
- **Held:** BIC picks a model with offline learning in ≥ 50% of studies.
- **Weakened:** 20–50%.
- **Failed:** < 20%.

The share for Off_none_R1 alone is also reported, along with how it changes with N.

**Q2. Recovery of G60** (Hyb_RI2_R1 truth, κ = 0.15, τc = 30, τr = 50, N = 40, group means). Pearson r between estimated and true G60 across the grid cells with κ > 0 (and likewise for the gain in ms). Judged against Benchmark 2's r = 0.38 for κ and r = 0.87 for the 60 s gain:
- **Held:** r within ±0.15 of the earlier value.
- **Weakened:** lower by more than 0.15.
- **Improved:** higher by more than 0.15.

**Q3. Ranking of designs.** Benchmark 2 found D4/D5 > D3 > D2 > D1. The ranking holds if calibrated power at the headline cell (N = 40) keeps this order, with each step larger than 2 Monte Carlo SE.

**Q4. Slow fatigue.** Rival explanation confirmed if, under null cells with two-timescale truth, the one-timescale analysis has an uncalibrated false-positive rate (LR > 2.71) above 10% at N = 40 in D2 or D3 (the designs with a 300 s test). A design tells slow fatigue and offline learning apart if its calibrated power (two-timescale analysis, two-timescale truth) at N = 40 and κ = 0.15 is ≥ 80%. Task 3 must then use that rival.

**What would change the paper's conclusion.**
- If calibrated power at realistic N is ≥ 80% for a fixed-rest design (D1 or D1b), then the claim "fixed rests cannot detect offline learning" is wrong and must be dropped.
- If the headline fails (Q1), the paper must stop saying that BIC is biased towards offline learning in these designs.

## 6. Exploratory or confirmatory

- **Confirmatory:** the questions and criteria above, fixed before the runs.
- **Already exploratory:** the choice of two-timescale RI (after seeing the human data), the restart terms (from the 01b trigger), and the slow-fatigue time constant (set from the 2024 fit).
- **Exploratory if added later:** any further cells or analyses added after seeing these results.

## Addendum (9 Dec 2026, after a timing pilot and before the real runs)

**The pilot.** 9 units per part were run with 6 multistarts. Only their run times were used; their results were deleted.

**Changes made because of the pilot.**
- **Multistarts.** Cut from 6 to 4 (and from 60 to 40 screened points) so that all parts finish overnight.
- **Why the LR stays valid.** Each larger model still starts from the optimum of the model nested in it, so LR ≥ 0. The calibrated threshold is computed from null studies fitted in exactly the same way, so calibrated power and false-positive rates remain valid.
- **Speed-up with no change in results.** In `src/models.py`, the free-parameter list is cached and an index is precomputed. The likelihood code is unchanged, and the full test suite passes.
- **Run order and timings.** The grid part is split into two jobs (one-timescale and two-timescale truths) to keep each job under about 3 h. Estimated times: conf about 60 min, ss about 100 min, prof about 5 min, pooled about 25 min, grid 2 × about 95 min.

## Addendum 2 (10 Dec 2026, 14:40 IST): cut of the two-timescale grid, recorded before any of its units ran

**Why.** The one-timescale half of the grid (768 units) was estimated at about 95 min but took about 15 h of wall time, because it shared the machine with the Task 3 validation and the Task 4 MCMC fits. The two-timescale half has the same 768 units. Run in full, it would not finish before the paper deadline, and it would break the 3 h rule for one job by a wide margin. No two-timescale grid unit has been run, so the cut cannot depend on its results.

**What runs, in this order** (all 8 designs and N ∈ {10, 40, 160} for every cell kept):
1. The two headline cells (κ ∈ {0, 0.15}, τc = 30 s, τr = 50 s, restart on): 16 units. Needed for Q3, Q4 (power) and the conclusion check.
2. The other five null cells (κ = 0, all τr and restart values): 40 units. Needed for Q4 (false positives) and as the matched nulls for calibration.
3. The other 14 offline-learning cells at τr = 50 s, restart on (κ ∈ {0.05, 0.10, 0.15, 0.25, 0.40} × τc ∈ {5, 30, 120}, minus the headline cell): 112 units. Needed for Q2 (recovery) and for power as a function of the size of offline learning.
4. The other five nuisance cells at κ = 0.15, τc = 30 s (τr ∈ {20, 150} with restart on; all three τr with restart off): 40 units. Needed for the sensitivity table.

**What is dropped.** The remaining 70 cells (560 units): κ ≠ 0.15 or τc ≠ 30 s combined with τr ≠ 50 s or restart off. For one-timescale truths these cells only feed the pooled recovery table (§5 of the report) and the full power grid file.

**Stop rule.** The units run in the order above. If the job is still running at 23:00 IST on 10 Dec, it is stopped, and the report uses the units that finished. The report lists which two-timescale cells are missing. The decision depends only on the clock, not on any result.

**Consequence for Q2.** For two-timescale truths, recovery is computed over the cells in groups 3–4 only (τr = 50 s, restart on, plus κ = 0.15 nuisance cells). This is a narrower range of nuisance values than for one-timescale truths, so the two recovery numbers are not directly comparable. The report says so.
