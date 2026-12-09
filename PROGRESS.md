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
