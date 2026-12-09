# PROGRESS.md

Each session appends an entry: date and time, task, what changed, key numbers with file paths, open problems, exact next step.

---

## 9 Dec 2026, session 1 (Tasks 0 and 1): plan

Written before starting work. The folder was not a git repository; `git init` and a baseline commit (`2c4bc09`) came first, so later changes can be traced.

### Task 0 plan (orientation, literature, data scan)

1. **Reproducibility plumbing (small, needed by every later task).**
   - Add `src/run_all.py` with `--smoke` and `--skip-download`. `python -m src.run_all` reproduces everything; `--smoke` runs every step with reduced counts and writes to `smoke/` (ignored by git) so it never overwrites real results. Target: under 10 minutes.
   - Move step logs to `results/logs/` (CLAUDE.md §4). Keep `run_all.py` at the top level as a thin wrapper.
   - Simulation counts and bootstrap counts read from `src/config.py`, so smoke and full runs use one code path.
2. **Map the code.** Write `docs/CODEBASE.md`: every model as implemented (equations, parameters, bounds), the likelihood and noise model, scoring and exclusion rules, design optimisation, and for each simulation where its count and runtime are set. Run the smoke pipeline and the test suite.
3. **Spot-check 5+ summary numbers from scratch.** `src/spot_check.py` recomputes, without the pipeline's fitting code where possible: (a) session counts from the raw files; (b) the group-mean noise SD; (c) the 78% "BIC picks Offline only" figure (recount from trial file plus a fresh rerun with new seeds); (d) D4 power 68%; (e) the joint-group LR of 82 against κ = 0 with an independent fitting implementation; (f) the Das held-out +212 interval. Output `results/task0_spot_check.json`; mismatches reported in PROGRESS.md.
4. **Literature check.** PubMed, bioRxiv and web searches for 2025–2026 work on micro-offline gains with identifiability, model recovery, optimal/adaptive design or reactive inhibition. Verify each listed paper (DOI resolves, title, first author, year, what it says). Write `docs/related_work.md` and flag overlap with our contribution.
5. **Data scan.** For G&R 2026, Das 2025 Exps 2–5, Bönstrup 2019/2020, Buch 2021, Fricke 2026 and any other data set with varied rests or a no-break control: availability, licence, format, what it would add. Write `docs/data_candidates.md`. No new data set is added without asking the author (CLAUDE.md §4).
6. **PLAN.md** for Tasks 1–8, with time estimates.
7. Commit.

### Task 1 plan (model upgrade and refit)

1. **Analysis plan first:** `analysis_plan/01_models.md`, committed before any refit. Primary scoring rule stays as in the source papers and the current pipeline (first sequence of each block not scored); scoring it is the key sensitivity analysis. Primary scale stays time per sequence (s). Keeping both unchanged avoids a stop-and-ask change of primary outcome.
2. **General kernel** in `src/models.py` (old kernel kept untouched for continuity, with a test that the new one reproduces it):
   - linear part per series: intercept, learning amplitude A ≥ 0, RI weight β ≥ 0, preplanning offset π (free sign), warm-up amplitude ω ≥ 0; solved exactly by enumerating active sets (variable projection);
   - dynamics: online rate η; offline gain parameterised by G60 (fraction of the remaining skill gap closed by a 60 s rest) and a shape coordinate for τc; RI with saturating accrual a, fast τr1, slow τr2 = τr1 × ratio (ratio ≥ 1.5 enforces τr1 < τr2), slow weight φ; warm-up fade λ (sequences);
   - restart terms: preplanning indicator on the first k sequences of every block (k = 1; k = 2 as sensitivity), warm-up decrement ω·exp(−(j−1)/λ) at position j of every block.
3. **Model family:** {Online, Offline, Hybrid} × {RI1, RI2} × {restart off, on} = 12 models; power law and exponential curve (each with restart off/on); old M_OfflineOnly; old five identified with their equivalents. Linear-accrual RI as the RI-form sensitivity.
4. **Tests:** gradient vs finite differences for every new model; new kernel equals old kernel when the new terms are off; G-reparameterisation round trip; ordering constraint; constrained linear solve equals a brute-force solver; simulate-then-fit recovers the truth in easy settings for every new model.
5. **Refit** (`src/refit.py`, timed pilot first, background run if over 20 min, checkpointed): group means (2024; per group and joint), individuals (2024, 2022), pooled fits (all three data sets) with per-person intercept, amplitude, RI weight and restart terms.
6. **Ranking stability:** first sequences scored vs not × {time, log time, keys/s} × RI form (one-timescale saturating, one-timescale linear, two-timescale).
7. **Retention forecast:** training-only fits (joint group, pooled) forecast the blocks after the 300 s rest; bias per model; which term, if any, removes the ~0.2 s underprediction.
8. **Bounds:** share of fits with a parameter at a bound, old (κ, τc) vs new (G60, shape) parameterisation, split by bound type ("no offline gain" vs ridge/shape vs other).
9. **Outputs:** `results/task1_*.csv`, `results/task1_report.md` generated by code (ranking-stability and retention-bias tables), audit extended and rerun, `docs/STUDY_GUIDE.md` section "The models", commit after each milestone.

---

## 9 Dec 2026, 13:50 IST, session 1 (Tasks 0 and 1): outcome

### Status
- **Task 0: done** (commit `8c2bba5`). `docs/CODEBASE.md`, `docs/related_work.md`, `docs/data_candidates.md` and `PLAN.md` are committed, and the tests pass.
- **Task 1: done** (commits `2b0fa54` plan, `9286f87` kernel, `5d4b638` refit and report). Every acceptance check passes:
  - `results/task1_report.md` exists, with a ranking-stability table (§3) and retention-bias tables (§7);
  - the audit was rerun: 32 pass, 11 flag, 0 fail (`results/audit.json`);
  - `docs/STUDY_GUIDE.md` §3 "The models" exists, and §4 covers the Task 1 results.

### What changed
- `src/run_all.py`: one command for everything (`python -m src.run_all`).
  - `--smoke` writes to `smoke/` and takes **1 min 14 s** for the whole pipeline.
  - Step logs go to `results/logs/`.
  - Counts are set in `src/config.py`.
- `src/spot_check.py`: 7 summary numbers recomputed from scratch, all match (`results/task0_spot_check.json`).
- `src/models.py`: a general kernel, kept alongside the old kernel, which is unchanged.
  - Restart terms: preplanning offset π on the first k sequences of a block, and warm-up ω·exp(−(j−1)/λ).
  - Offline learning is parameterised by G60 (the fraction of the remaining gap closed by a 60 s rest) and a shape s in [0, 1]. κ and τc are derived from these.
  - Two-timescale RI with τr2 = ρ·τr1, ρ ≥ 1.5.
  - Linear terms are solved exactly with sign constraints.
  - 22 models in total.
- Tests: `tests/test_gmodels.py` has 88 tests (gradients, equivalence with the old kernel, G60 round trip, bounded linear solve, parameter counts, nesting, and simulate-then-fit for all 22 models). All 181 tests pass.
- `src/refit.py` runs 676 checkpointed jobs, about 10 min on all cores:
  - pooled: 3 data sets × scoring × 3 scales, plus training-only fits;
  - group: 2024, joint and per group;
  - individuals: 2024 and 2022.

  Checkpoints go in `results/task1_ckpt/`, which git ignores. The log is `results/logs/refit.log`.
- `src/task1_report.py` writes `results/task1_report.md`, `results/task1_*.csv` and `results/task1_summary.json`.
- `src/audit.py` adds Task 1 checks: equivalence of old and new code, nesting, NLL and no-change error recomputed independently, and τ ordering.

### Key numbers (all in `results/task1_report.md`; BIC uncalibrated)
- **Continuity:** the joint 2024 M_Full NLL is −950.550 with both the old and new code (§1).
- **Primary comparison:** pooled ΔBIC(On_RI2_R1 − Hyb_RI2_R1), time scale, first sequence not scored (§2):
  - G&R 2024: +136.1;
  - G&R 2022: +242.2;
  - Das: +78.7;
  - joint 2024 group means: +31.4.
- **Ranking stability: fragile by the plan's rule (§3).**
  - The best model changes across variants in every data set.
  - The primary ΔBIC changes sign in G&R 2024 pooled: −6.8 on log time, −9.8 on keys/s, −18.8 with first sequences scored on the time scale.
  - Das is inconclusive on keys/s, and Das's best model is always a power or exponential curve.
  - G&R 2022 keeps its sign in all six variants.
- **First sequences (§3b):**
  - 2024: max 318.7 s; 1.76% are over 3× the person's median, against 0.06% at positions ≥ 2;
  - 2022: max 20.2 s;
  - Das: max 14.9 s.

  These outliers drive the first-scored time-scale fits.
- **Restart terms (§4, §6).** With first sequences not scored they never help pooled BIC (−255 to −1,662). With them scored they help in 2024 group means (+450 to +505) and 2022 pooled (about +18,000), and for 83% / 91% of individuals.
- **Retention (§7).** In the training-only joint forecast, every model's first-block error is about +0.15 s, close to the no-change reference (+0.143 s). The mean over all test blocks is +0.20 s.
  - No term meets the ≤ 0.03 s criterion.
  - Each term changes the error by < 0.001 s, because in training-only fits τr1 sits at its 0.5 s bound, φ = 0, and hybrid G60 ≤ 0.012.
  - Per-group forecasts are not identified: models within 10 BIC of the best give errors from −1.0 s to +0.25 s (§7c).
- **Bounds (§8).** The new coordinates do **not** reduce the share of fits at a bound. 2024 individuals: 97% for both the old and new coordinates. Where the shape is at a bound, G60 is interior in 97–100% of fits.
- **Offline gain size, pooled Hyb_RI2_R1 (§9):**
  - G&R 2024: G60 = 12.1%, about 3 ms at the end of training;
  - G&R 2022: 5.9%, about 3 ms;
  - Das: 16.4%, about 60 ms, with s = 0 (an instantaneous step: the same after a 3 s countdown as after a 10 s rest).
- **Individuals (§6):** offline favoured for 1% (2024) and 4% (2022) of people; disfavoured for 39% and 27%.

### Open problems
1. **Author decision (exclusion rule):** apply the outlier rule (> 3× the person's median) to first sequences too? It is not applied now, and changing it changes an exclusion rule. No such variant was run.
2. **Author decision (data):** see `docs/data_candidates.md`.
   - G&R 2026 data are not at the OSF link the paper gives, so getting them means emailing the authors.
   - Add Das Exps 3–4 (direct test of preplanning) and/or Exp. 2 (N = 358, needs ID stripping)?
   - Add OpenNeuro ds006502 (CC0)?
3. **Evidence is uncalibrated.** All ΔBIC values are uncalibrated (boundary, autocorrelated residuals); this is Task 4.
4. **Non-identification.** The 300 s forecast is not identified from training alone, and G60 is identified only at the trained rest length. Both feed the design argument in Tasks 2–3.
5. **Restart flags.** 246 of 15,827 individual fits have fewer than 3 agreeing restarts (FLAG). The old and new codes differ by > 0.01 NLL in 38 of 1,292 individual pairs (local optima).

### Exact next step
Task 2 (simulation engine v2), in this order:
1. Read the Task 2 section of TASKS.md.
2. Write `analysis_plan/02_simulation.md`.
3. Build the simulator on `M.gsimulate`, adding cohorts of N people, AR(1) residuals (lag-1 about 0.3) and several truths, including two-timescale RI and restart terms.
4. Time a pilot, then launch the big runs with nohup, logging to `results/logs/`.
