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

---

## Session 2 — 9 Dec 2026, evening (Tasks 1 follow-up and Task 2)

**Task.** Act on the author's four decisions (pasted 9 Dec):
1. first-sequence outlier rule as a sensitivity analysis only;
2. add Das Exps 2–4 and check OpenNeuro ds006502;
3. G60 is the primary estimand;
4. Task 2, with a slow fatigue rival.

### What changed
- **Decision 1 (plan 01b, commits before e2d57bc).**
  - The 4-MAD rule is applied to first sequences only in the version "first scored + rule"; the primary analysis is unchanged.
  - All three versions are reported in `results/task1_report.md` §3c and `results/task1_three_versions.csv`.
  - The rule removes about half of first sequences (51% / 52% / 28%).
  - The 01b trigger fired: restart terms help by +457.7 in 2024 pooled with the rule. So every rival in Tasks 2–3 carries restart terms.
- **Decision 2 (plan 01c, committed before fitting: 16e3f56 for parts A and B, dac317b for part C).**
  - Das Exp. 2: 346 of 358 people analysed. Privacy: anonymous file names (OSF file id hash) and a 4-column whitelist read by sheet position, so IDs and free text are never loaded or written.
  - Das Exps 3–4: no identifiers (checked). Fitted per experiment × group.
  - ds006502: CC0, same task, 36 × 10 s / 10 s rests. Only the day-1 events files (2.2 MB) are downloaded, checked against the MD5 of the pinned S3 version. 30 of 31 people analysed. Took about 20 min, under the 1 h limit.
  - Das Exp. 5 exists on the node but was not requested and not added.
  - Results: `results/task1_report.md` §11–12 (commit a3e3dc7).
- **Decision 3 (8a6b696).** G60 is the primary estimand in the report, PLAN.md, the study guide and paper numbers. κ and τc are labelled derived.
- **Decision 4 / Task 2.**
  - Plan `analysis_plan/02_simulations.md` (c59472f), committed before any run; addendum after the timing pilot (30a57c8).
  - Engine `src/simulate2.py`; report `src/task2_report.py`; tests `tests/test_simulate2.py` (7 tests).
  - Paper numbers and audit hooks (97f4e04).
  - Both steps added to `src/run_all.py`.

### Key numbers
- **Das Exp. 2,** ΔBIC(On − Hyb) by scoring version, time scale (`results/task1_report.md` §11; **uncalibrated**):

  | Version | ΔBIC |
  |---|---|
  | first not scored | +1207.8 |
  | first scored | +696.3 |
  | first scored + rule | +1367.2 |

  - Forecast error for the test after the 300 s rest: +0.036 s (Das Exp. 1: +0.188 s).
- **ds006502:**
  - ΔBIC +149.7 (time scale) and −12.6 (keys/s): the answer depends on the scale.
  - G10 = 25%; G60 is not identified (25–83% along the ridge).
- **Das Exps 3–4 (§12):**
  - Restart terms worsen BIC in 11 of 12 fits.
  - The offline term "wins" by 26.4 in Exp. 3 Nonrepeating with first sequences scored, where nothing sequence-specific can be consolidated: a warning that the offline term can absorb other effects.
  - The planned B2 test of π is uninformative, because π and ω are collinear (r = −1.00 in Exp. 4 Nonrepeating).
  - Exploratory model-free measure: the first sequence is relatively slower when the next sequence is hidden during the rest. Log ratio +0.108; p = 0.001 (Nonrepeating) and 0.006 (Repeating). This supports restart effect (c).
- **Task 2 calibration** (`results/task2_calibration.json`):
  - AR(1) ρ = 0.42; drops 9.5%; outliers 3.7%.
  - Between-person SD of log η = 1.12 and of log τr = 0.82.
  - The calibration worlds reproduce the Task 1 BICs exactly.
- **Effect sizes.** The gain in ms is now defined after the first block, because at the end of training it is not monotonic in G60. 25 / 50 / 100 ms correspond to G60 ≈ 0.035 / 0.07 / 0.14.
- **Audit:** 34 PASS, 12 FLAG, 0 FAIL. The new FLAG is "Task 2 report missing" until the runs finish. 188 tests pass.

### Running now (launched 20:19 with nohup)
`results/logs/run_task2.sh` runs these parts in order, each logged to `results/logs/task2_<part>.log`, with checkpoints in `results/task2_ckpt/` so that a restart resumes:

| Part | Estimated time |
|---|---|
| conf | ~35 min |
| ss | ~100 min |
| prof | ~5 min |
| pooled | ~25 min |
| grid, one-timescale truths | ~95 min |
| grid, two-timescale truths | ~95 min |

The chain then collects the raw rows and writes `results/task2_report.md`. When everything is done, `results/logs/task2_done.txt` appears.

### Open problems
1. The large Das Exp. 2 ΔBIC is uncalibrated. Task 2 (Q1) and Task 4 decide how much it means.
2. Restart terms in Exps 3–4: the per-person π and ω are not separately identified. A hierarchical model (Task 4) may help.
3. The between-person spread of G60 is assumed equal to that of η (it cannot be estimated individually). This is stated in plan 02.

### Exact next step
1. Check `results/logs/task2_done.txt`. If it is missing, read the last lines of each `results/logs/task2_*.log` and rerun `results/logs/run_task2.sh` (it resumes from the checkpoints).
2. When it exists, run `python -m src.paper_numbers`, `python -m src.audit` and `python -m src.summarise`.
3. Read `results/task2_report.md`, especially the verdict table. Update `docs/STUDY_GUIDE.md` §5 with the results, and commit the `results/task2_*` files (not `task2_raw/`).
4. If a verdict overturns a headline ("claim overturned", or Q1 failed), stop and ask the author (CLAUDE.md §4).
5. Then Task 3: design against the rival set including slow fatigue (two-timescale RI with τr2 ≈ 180 s) and restart terms.

---

## 10 Dec 2026, ~11:45 IST: Tasks 3–4 in progress (session cut by usage limit)

**Done and committed this stretch**
- **Hierarchical model:** the fixed 12-node quadrature over log σ_i was off by up to 3.8 log-units per person. It is replaced by adaptive Gauss–Hermite with 8 nodes, checked against a 4,001-point grid (tests pass). All fits are being rerun, and the old ones are kept in `results/task4_ckpt/hier_v1_quadrature_bug/`. See plan 04 addendum 6–7.
- **Plan 03 addendum:** practice budget, crossover variants, refinement criterion, validation compute.
- **Bootstrap B = 200** (`results/task4_bootstrap.csv`). Primary pair (two-timescale RI, with spread), Holm-adjusted p:
  - Das Exp. 2: 0.025
  - G&R 2024: 0.040
  - G&R 2022: 0.045
  - Das Exp. 1: 0.14
  - ds006502: 0.36

  **This triggers plan §8 and CLAUDE.md §4: the author must be asked before the headline changes.** The Monte Carlo upper limits after Holm are 0.09–0.11, so these p-values are not yet robust.
- **Optimizer check** (`results/task4_bootstrap_optcheck.csv`): the light and full searches agree in 24 of 24 null data sets.
- **Monte Carlo precision extension:** plan 04 addendum 8 extends B to 1,000 for Das 2 and G&R 2022/2024.
- **Docs:**
  - STUDY_GUIDE §6–7 (Task 3/4 methods);
  - CODEBASE §12–13;
  - `run_all` now includes the Task 3/4 steps.

**Running in the background (nohup; check the logs)**
- **Hierarchical fits:** `python -m src.hier --all --jobs 5` → `results/logs/task4_hier.log` and `task4_hier_<ds>_<model>.log`. 20 fits: the primary pair with NUTS first, then SVI for the RI1 pair.
- **Bootstrap extension:** `python -m src.bootstrap4 --extend --jobs 3` → `results/logs/task4_boot_ext.log`. It writes `results/task4_bootstrap_ext.csv`.
- **Refinement:** `python -m src.design3 --refine` → `results/logs/task3_refine.log`. Design 1 is done (worst-case N80 101 → 32.2); designs 2 and 3 are running.
- **Early validation:** refined design 1 + D1, D1L and D4 (128 units) → `results/logs/task3_validate_provisional.log`. The checkpoints are reused by `--validate`.
- **Task 2 grid: PAUSED with SIGSTOP.** 84 RI1 units are left, then 768 RI2 units. Resume with `kill -CONT 99532 1954 $(pgrep -P 1954)` once the Task 3/4 heavy runs finish. With the machine free, the RI2 grid should take about 2–3 h. If it would run past 3 h, cut it to the headline and Q2/Q4 cells first and record the cut in a plan 02 addendum.

**Exact next steps**
1. After the refinement finishes, run `python -m src.design3 --select`, then `--validate` (nohup), then `python -m src.task3_report`. Check `docs/recommended_protocol.md`, then commit the `results/task3_*` files.
2. After the hierarchical fits finish:
   - if any diagnostics are stale, run `python -m src.hier --refresh-diag`;
   - then `python -m src.hier --loo --jobs 5` (Laplace fallbacks plus at most 5 exact LOO refits per fit);
   - then add a B = 1000 block to the report (reading `task4_bootstrap_ext.csv`) and run `python -m src.task4_report`.
3. **Ask the author** about the bootstrap result (and about LOO, if it is "decisive" for Hyb) before changing the headline.
4. Run `python -m src.paper_numbers`, `python -m src.audit` and pytest; update STUDY_GUIDE with the Task 3/4 results; commit.

---

## 10 Dec 2026, ~19:45 IST: Tasks 2, 3 and 4 finished; Task 5 (figures and tables) done

**Task 2 (simulations): finished** (`results/task2_report.md`, `results/task2_verdicts.csv`)
- Full one-timescale grid (768 units) and the planned two-timescale cells (208 units: 26 of 96 cells; the cut was fixed before any ran, plan 02 addendum 2). The clock stop rule was not needed.
- Verdicts:
  - Q1 weakened: BIC picks an offline model in 21.6 ± 1.3% of no-offline studies (D1, N = 40), not 78%.
  - Q2 weakened: r(G60 estimate, truth) = 0.28 under D4 at N = 40 (two-timescale truth), not 0.87.
  - Q3 not held as stated: calibrated power at N = 40: D5 34%, D4 29%, D2 19%, D3 18%, D1 10%.
  - Q4 rival confirmed: a one-timescale analysis of slow-fatigue data gives up to 36% false positives (D3, LR > 2.71).
  - Main claim stands: fixed-rest designs reach at most 16.2% calibrated power at N = 40.

**Task 3 (design): finished** (`results/task3_report.md`, `docs/recommended_protocol.md`)
- Recommended `refined<latin4|menu|L5|P200>`: 40 blocks of 5 sequences, rests {2, 10, 30, 60, 120} s, 4 Latin-square arms, about 30 min.
- 50% ± 3 power at N = 40 for 50 ms; N80 = 127 (50 ms, truth T2), 109 (truth W), 52 (100 ms).
- **Bug fixed:** the report compared Fisher and simulation rankings by names that never matched, so they looked different. They agree (Spearman 1.00), but Fisher N80 is far too optimistic (32 vs 127).
- Audit of 7 published studies: none above 26% power at its own N.

**Task 4 (inference): finished** (`results/task4_report.md`)
- Calibrated tests (B = 200, Holm): p < 0.05 in 3 of 5 (Das Exp. 2 0.025, G&R 2024 0.040, G&R 2022 0.045). Exploratory B = 1,000: Das Exp. 2 0.005 and G&R 2024 0.008 robust to MC error; G&R 2022 0.099.
- Fits: 10 NUTS fits; 4 passed first, 3 on retry, 3 Laplace fallback (G&R 2022 On and Hyb, G&R 2024 Hyb; plan 04 addendum 10). Secondary pair SVI. Exploratory Laplace-vs-NUTS table: G10 disagrees for G&R 2022 (25 vs 69 ms).
- LOO: 44 exact refits (stop rule not needed; `--reverse` added so extra workers take the queue from the end). No decisive result; clear for the hybrid only in Das Exp. 2 (+75 ± 32). G&R and ds006502 comparisons flagged unreliable. ds006502 moved a lot with the refits (two-timescale +0.4 → −17.5 ± 12.5).
- G60 gain (ms, own scale, median [90% CrI]): G&R 2024 54 [28, 94], G&R 2022 84 [54, 122], Das 1 244 [128, 344], Das 2 144 [117, 177], ds006502 23 [1, 130]. Combined common-effect 95% bound 91 ms; random effects, new study 125 ms. The data sets disagree (Das estimates alone exceed the common bound).
- PPC: no model gets the 300 s rest right in G&R 2024 (online too fast, hybrid too slow). Das control does not separate the models.

**Task 5 (figures and tables): done**
- F1–F6 and S1–S6 regenerated with `python -m src.figs` and each checked by eye. Fixes today: F3 caption wording; F5 layout (panel c spacing, panels d–e, open symbols); F6 axis range and heterogeneity caption; S2 colour name; S3 now has both truths; S5 skips SVI rows; curve panels give N analysed (Das Exp. 2 Breaks said 172; it is 173).
- New `src/tables.py`: Tables 1–3 and S1–S2 in `paper/tables/` (Markdown for pandoc and booktabs LaTeX), captions with their numbers in `paper/tables/captions.json`. Run by `run_all` after the figures.
- `paper_numbers`: 1,304 numbers. Added data counts (via the new `results/data_summary.csv`), the Task 4 extension, medians, heterogeneity, Laplace check, PPC and fit counts; fixed a duplicate Task 2 key.
- Audit: 65 PASS, 13 FLAG, 0 FAIL (`results/audit_report.md`). Every FLAG now carries its reason in `audit.FLAG_EXPLAINED` (an unexplained FLAG fails). NaN/Inf allowed only in listed not-applicable columns. New checks: Task 5 figures (12, 300 dpi + PDF, captions, newer than results) and tables.
- pytest: 210 passed.
- **Smoke run repaired: `python -m src.run_all --smoke --skip-download` now takes 410 s and passes its audit (0 FAIL).** It was broken:
  - `design3` refinement looped over every rest position of 3 designs even in smoke mode (one design took 78 min). Smoke now refines 1 design at 2 positions (`C["refine_designs"]`, `C["refine_positions"]`; full run unchanged).
  - `task3_report` assumed N = 40 had been simulated; smoke runs only N = 10 (falls back to the largest N).
  - **Leak fixed:** smoke `task3_report` overwrote the real `docs/recommended_protocol.md` with its toy design. It now writes under `smoke/docs`. The real file was restored from git and regenerated identically by the full report.
  - `tables` and the audit now handle the parts that smoke skips (completeness checks are FLAG in smoke, with a standard reason).
- Task 3 working-figure PDFs are now written without timestamps, so reruns do not change them.

**Open problems**
1. **Stop-and-ask (CLAUDE.md §4): the headline.** The calibrated tests reject the no-offline model in 2 data sets (robustly) and LOO favours the hybrid in Das Exp. 2. That is more than "absence of evidence". Not changed without the author.
2. LaTeX and pandoc are not installed; Task 6 needs one of them to build `paper/main.pdf`.
3. Laplace fits for 3 primary fits; their G10 values are approximate.
4. D4 power is not monotone in N in either engine (Task 2: 17, 14, 10, 22, 27, 53% for N = 10…320). Likely Monte Carlo error in the calibrated threshold; treat D4 sample sizes as rough.
5. Task 3: three secondary candidates were not run at N = 160 (N80 known only as > 80).

**Exact next step**
1. Get the author's decision on the headline (open problem 1).
2. Task 6: install a TeX engine or pandoc, write `paper/main.tex` reading every number from `results/paper_numbers.json`, using `figures/main`, `figures/supp` and `paper/tables/*.tex`; add the number-check script.

---

## 10 Dec 2026, 22:10 IST: author's reporting decisions applied; Task 6 (manuscript) built

**Author decisions (message of 10 Dec), all applied** (`analysis_plan/04_inference.md`, addendum 12):
1. Primary result = the pre-planned B = 200 calibrated test: Holm p < 0.05 in 3 of 5 (Das Exp. 2 0.025, G&R 2024 0.040, G&R 2022 0.045), but **none** survives Monte Carlo error (Holm p at the Clopper–Pearson upper limit 0.091, 0.110, 0.107; `t4.boot.n_robust` = 0). B = 1,000 extension is an exploratory precision check: Das Exp. 2 0.005 (upper 0.018) and G&R 2024 0.008 (upper 0.022) robust; G&R 2022 0.099. Figure 5c now shows the B = 200 p as the main column and B = 1,000 as a grey exploratory column (`src/figs/f5_human.py`).
2. No combined 91 ms bound as a headline. Per-data-set G60 with 90% CrI (`results/task4_heterogeneity.csv`) and exploratory heterogeneity: τ = 0.15 [0.09, 0.25], I² = 88% (Q = 34.2, 4 df); **without Das Exp. 2 I² = 0%** (p = 0.62); medians 23–244 ms (largest/smallest 10.7). Candidate reasons discussed, not tested: block type, lab vs online, Das 3 s countdown (Task 1: G10 = G60, an instantaneous step).
3. Human-data wording used verbatim in Results and Discussion; offline consolidation is not claimed.
4. "G60 well recovered" removed everywhere: G60 is the better-defined estimand, r = 0.28 with realistic people; ~127 people needed; Fisher (32) too optimistic.
5. Table S3 lists the 3 Laplace-fallback fits (`paper/tables/tableS3_fallback_fits.*`).
6. STUDY_GUIDE and PLAIN_SUMMARY updated (78% and r = 0.87 now appear only as idealised-benchmark numbers next to the realistic ones).
7. Tectonic 0.17 installed at `.tools/bin/tectonic` (gitignored); README explains installation.
8. Title used as suggested.

**Task 6: manuscript**
- `paper/main.src.tex` (hand-written source) → `python -m src.manuscript` → `paper/main.tex` (generated) and `paper/main.pdf` (33 pages: main text, Methods, 6 figures, Tables 1–3, Figs S1–S6, Tables S1–S3). Rough count (`paper/wordcount.json`): abstract 244 words, main text 5,424, Methods 1,533.
- Every result is a placeholder read from `results/paper_numbers.json` (190 placeholders, 170 distinct keys); captions come from `figures/captions.json`. `python -m src.check_numbers` passes: 0 unknown keys, 0 bare numbers; hand-typed design constants are listed in `paper/number_check.md`.
- `paper/references.bib`: 38 entries, all DOIs resolved via Crossref/DataCite on 10 Dec (Holm 1979 via JSTOR); each has a "Cited for … Checked …" comment. Jacobacci 2020 rechecked on PubMed and the citing sentence corrected. Every entry is cited.
- New numbers in `src/paper_numbers.py` (1,759 total): Benchmarks 1–2, the Benchmark 3 held-out test (`b3.cv.*`), audit summaries (`t3.audit.max_power`, `n_one_rest`, …), `data.total_analysed_primary` (769).
- Pipeline: `run_all` now runs `check_numbers` and `manuscript` before the audit. New audit section `audit_manuscript` (placeholders, bare numbers, PDF freshness, length, annotated and cited references). Tables are wrapped in `adjustbox` so wide tables fit. Smoke-mode fixes: a missing Table S3 is a FLAG in smoke; `check_numbers` tolerates missing smoke keys.
- Audit (full): 72 PASS, 13 FLAG, 0 FAIL. Smoke audit: 0 FAIL. pytest: 216 passed (new `tests/test_manuscript.py`, 6 tests) after regenerating RESULTS_SUMMARY.md.

**Open problems**
1. Placeholders the author must fill: name, affiliation, e-mail (title page), GitHub URL and Zenodo DOI, acknowledgements.
2. "About tenfold" is on the ms scale (10.7×) and partly reflects speed differences; on the fraction scale the spread is driven by Das Exp. 2 alone, and the ds006502 interval is wide. The paper says both; the author should be comfortable defending it.
3. Figure numbers follow the order of first mention: the published-design audit (file `fig4_audit`) is Figure 3 and the design (`fig3_design`) is Figure 4 in the PDF.
4. Word counts are from a rough regex counter; a second count (e.g. texcount) would be good.
5. Three primary hierarchical fits use the Laplace fallback (Table S3).

**Exact next step**
Task 7 in a fresh session (TASKS.md): hostile review (`docs/review.md`), clean-clone reproducibility run, a second reference check, final study guide (5 derivations, 30 judge questions) and plain summary. Then the author reads the PDF end to end, fills the placeholders, makes the repository public, gets a Zenodo DOI and submits to bioRxiv.

---

## 10 Dec 2026, 22:17 IST: Task 7 (hostile review, reproducibility, references, study guide)

Commit `84c5c49` holds the work; this entry is committed separately.

**Hostile review** (`docs/review.md`). The paper was read as two reviewers: a micro-consolidation researcher and a statistician. Every point has its action. Fixed in `paper/main.src.tex`:
- **Restart vs rapid consolidation.** "Instant Das step = restart effect" was too strong: rapid consolidation (Bönstrup 2019) would also be complete within 3 s. It is hedged everywhere and cited.
- **Restart terms.** The R1 models have k_p = 1, so the preplanning term π touches no scored sequence and warm-up can only slow. Methods now say so, and Results reword the restart sentence.
- **G&R 2024 evidence.** Fitted to training only, the hybrid gives G60 ≤ `t1.retention.joint_train_only_max_G60_hybrid`. So the G&R 2024 rejection probably comes from the 300 s test that no model fits. Results and Discussion say this.
- **"Whatever its sample size"** is narrowed to G60 and the time course. Whether any gain exists at the trained rest length is separable only weakly (fixed-rest designs never reached 80% power).
- **Abstract.** Adds that 0 of the 3 B = 200 rejections are robust to Monte Carlo error. Last sentence: "experiments with a single short rest length cannot show offline consolidation". The abstract is now 245 words.
- **Smaller fixes.**
  - The Q1 explanation ("the mean of more people is less noisy").
  - The number of designs in the Spearman check (`t3.validation.fim_n_designs` = 7).
  - Optional continuation from B = 200 to 1,000 is stated, so those p values are not exact.
  - A heterogeneity caveat: the hierarchical model shares the dynamics, so its intervals are too narrow and I² too large.
  - The neural-evidence sentence (buch2021).
- **New Limitations paragraph:**
  - the remaining-gap form of offline learning;
  - restart terms;
  - the bootstrap's dependence on person spread: without spread, the observed LR beats every null LR in `t4.boot.nospread.n_obs_above_all` = 5 of 5 data sets;
  - shared dynamics in the hierarchical model;
  - oracle thresholds in the power simulations, so N80 = 127 is approximate and probably low; D4 power is non-monotone;
  - the response scale;
  - behaviour only.
- The title is unchanged (the author's choice). See open problem 2.

**References** (`paper/references.bib`). All 37 DOIs were resolved again through Crossref or DataCite (Holm 1979 via JSTOR). Title, first author and year match. Each citing sentence was checked against the abstract: 17 via PubMed and 3 via Crossref. Every comment now reads "Rechecked 10 Dec 2026 (Task 7)". Six citing sentences were corrected:
- **gupta2024** found that the *hybrid* model fitted best. It is no longer cited for "RI is sufficient"; gupta2022 is cited for that.
- **eysenck1965** includes consolidation in reminiscence.
- **psurek/fricke** moved to "harder to place".
- **vanroy2025** is cited only for the Parkinson's result.
- **rickard2008/pan2015** now support "apparent sleep gains disappeared once confounds were controlled".
- **bonstrup2020** is the shortened-practice result.

**Reproducibility.**
- **Clean clone of 568e962**, with `data/raw` copied in, run with `python -m src.run_all --smoke --skip-download`: every step passed except pytest, which had 4 failures.
- **Cause:** `run_all` set `BREAK_SMOKE=0` only for a step named "pytest", but the step is "pytest_q". So the tests read smoke results.
- **Fix:** `step_env()` in `src/run_all.py`, plus `tests/test_run_all.py`. With the fix, the clone gives 216 passed (217 with the new test).
- **Same output in the clone (full mode, byte-identical):**
  - preprocessing (processed data);
  - the noise calibration and Benchmark 1;
  - `paper_numbers.json`, the tables, `number_check.md` and `RESULTS_SUMMARY.md`, regenerated from the committed results.
- **What a clean clone cannot do:**
  - redraw Figures 2–3;
  - pass the full audit.
  Both need the gitignored `results/task*_raw/` and `results/task*_ckpt/` folders (about 570 MB). README now says this. The full pipeline was not rerun: it takes many hours.

**Study guide and plain summary.**
- `docs/STUDY_GUIDE.md`: new §11 summarises the review. New §12 has 5 hand derivations:
  - the κ–τc ridge, with a worked table;
  - a rank-deficient Fisher matrix, with the toy model y = ab·x;
  - BIC's ln n penalty vs the LR test and AIC, and why misspecification makes BIC pick bigger models;
  - LOO and the optimism 2kσ²/n;
  - upper bounds, Bayesian and classical.
- New §13 has 30 judge questions with short answers.
- Older passages were corrected:
  - the order of the Monte Carlo upper limits;
  - the rapid-consolidation hedge;
  - the title Q&A.
- `docs/PLAIN_SUMMARY.md`: "no amount of data" narrowed; the restart reading hedged; the G&R 2024 long-rest point added; jargon ("counterbalanced") removed. It is now 639 words.

**Checks.**
- `check_numbers`: PASS, 196 placeholders, 0 bare numbers.
- `paper/main.pdf` rebuilt: main text 6,220 words, Methods 1,594.
- Audit: 72 PASS, 13 FLAG (all explained in `audit.FLAG_EXPLAINED`), 0 FAIL.
- pytest: 217 passed.
- `RESULTS_SUMMARY.md` regenerated. `results/paper_numbers.json` now holds 1,762 numbers.

**Open problems**
1. **Placeholders the author must fill:**
   - name, affiliation and e-mail;
   - GitHub URL and Zenodo DOI;
   - acknowledgements.
2. **Title.** The author decides whether it should say "a single rest length" (or "from behaviour alone"). The abstract and Discussion already do.
3. **Open review items** (`docs/review.md`, "Open"). Each needs a plan in `analysis_plan/` and new runs:
   - the primary pair with a lasting preplanning term (k_p ≥ 2);
   - a practice-based offline model;
   - a bootstrap with spread per data set, or a spread sweep;
   - power with estimated null thresholds and an N80 interval;
   - the calibrated test on training blocks only;
   - random effects on the dynamics.
   These are listed under Limitations.
4. **Zenodo archive.** The archive should include `results/task*_raw/` and `results/task*_ckpt/`, so that a clean clone can redraw Figures 2–3 and pass the audit without the full run.
5. **Laplace fallback.** Three primary hierarchical fits still use it (Table S3).

**Exact next step**
1. The author reads `paper/main.pdf` and `docs/review.md` end to end, decides on the title (open problem 2) and fills the placeholders.
2. Then: make the repository public; archive it on Zenodo with the raw-simulation folders; rerun `python -m src.manuscript`; submit to bioRxiv.

## 11 Dec 2026, 08:50 IST: Task 8 (decisive-experiment kit) done

Part 1 is commit `533b384`; part 2 is the commit that adds this entry. No human data were collected, and no kit data are in the paper.

**What was built**
- **Browser task** (`kit/task/`, jsPsych 8.4.0 from a CDN with integrity hashes): 4 arms × 40 blocks of 5 sequences, read from the Task 3 design by `src/kit_build.py`. It logs every key press. `?demo=1` gives a short run. How to run it: `kit/README.md`.
- **Analysis** (`src/kit_analysis.py`): reads the task's CSV files, scores them by the project's rules and runs the calibrated test (B = 1,000, rising to 4,000 if p is within Monte Carlo error of 0.05).
- **Preregistration draft** (`docs/preregistration.md`, OSF template), generated from `docs/preregistration.src.md`.
- **Pilot-data loader** for guitar or keyboard onsets: `read_onsets_csv` in `src/data_preprocess.py`.
- **Checks:** `src/kit_simulate.py`, `src/kit_validate.py`, `tests/test_kit.py` (10 tests), and 4 kit checks in the audit.

**Validation** (exploratory, `analysis_plan/08_kit_validation.md`; `results/kit_validation_summary.json`): 100 synthetic studies per truth, N = 128.
- False positives: 5% (95% interval 1.6–11.3%). Passes.
- Power for a 50 ms gain: 79% (69.7–86.5%). Consistent with the 80% target, so N = 128 stands.
- The Mac restarted at about 08:06 on 11 Dec and killed the run after 72 of 200 studies. It resumed from checkpoints. `src/kit_analysis.py` had been edited 2 minutes after the first launch, so one saved study was recomputed with the current code: identical apart from run time.

**New finding: the estimated gain is too low** (exploratory)
- Kit validation: median estimate 31 ms for a true gain of 50 ms; 7 ms for no gain.
- Task 3 simulations, recommended design, N = 160 (`results/task3_validation_power.csv`): 46 ms is estimated as 34 ms, and 89 ms as 52 ms. More people do not fix it.
- The test is not affected (calibrated by simulation). The upper limit of the gain is: it cannot be read as a bound.
- The cause is not established.
- Changed as a result:
  - `docs/preregistration.src.md` no longer claims a bound when H1 is not supported (it did before);
  - `src/kit_analysis.py` report text, `kit/README.md` and `docs/recommended_protocol.md` carry the warning;
  - `paper/main.src.tex`: three sentences at the end of the recommended-design paragraph in Results.
- Not affected: the headline (power and N80), and the human-data G60 values, which come from a different (hierarchical) model. Whether that model has a similar bias was not checked.

**Other changes**
- `paper/main.src.tex`: Data and code availability mentions the kit.
- `docs/STUDY_GUIDE.md`: new §14. `docs/CODEBASE.md` §16, `README.md` and `RESULTS_SUMMARY.md` updated.

**Checks.** Audit 76 PASS, 13 FLAG (all explained), 0 FAIL. `check_numbers` PASS (200 placeholders). pytest 227 passed. `paper/main.pdf` rebuilt (main text 6,298 words).

**Open problems**
1. **Preregistration:** the **[AUTHOR: …]** items (names, platform, ethics approval, age range, pilot size, whether to add a corrected upper limit). Register on OSF before collecting any data.
2. **Task, online use:** the `KIT_ON_FINISH` upload hook is untested with a real server.
3. **2 s pauses:** a short pilot should check that people treat them as rests.
4. All Task 7 open problems still stand (paper placeholders, title, review items, Zenodo archive).

**Exact next step**
1. The author reads the new sentences in `paper/main.pdf` (end of the recommended-design paragraph) and fills the paper's placeholders.
2. Then, before 18:00 IST: make the repository public, archive it on Zenodo, rerun `python -m src.manuscript`, submit to bioRxiv.

## 11 Dec 2026, 10:12 IST: check of the human-data gain sizes (plan 09) - AUTHOR DECISION NEEDED

Plan: `analysis_plan/09_hier_bias.md` (exploratory; two addenda written before the main run). Code: `src/hier_check.py`, `analysis_plan/scripts_09/`. **The paper has not been changed yet and should not be submitted until the author decides.**

**Finding 1: RI has the wrong sign in the hierarchical fits.** Plan 04 let the RI weight β be negative. Its population mean is negative in all five Hyb_RI2_R1 fits (posterior probability 1.00): "inhibition" speeds people up during practice. G60 is then not the gain left after recovery. The paper does not say this.

**Finding 2: both G&R Hyb fits are at a local solution.** Better by 37 (2024) and 184 (2022) log units: G60 0.06 instead of 0.28, and 0.10 instead of 0.35 (`results/hier_check_real.csv`).

**The size depends on the model** (gain over 60 s, ms; posterior median or point estimate):

| Data set | Paper (β free) | Hierarchical, mean β ≥ 0 (`results/hier_check_pos.json`) | Pooled, β ≥ 0 for everyone (the fits behind the tests) |
|---|---|---|---|
| G&R 2024 | 54 | 49 | 91 |
| G&R 2022 | 84 | 64 | 54 |
| Das Exp. 1 | 244 | 288 | 190 |
| Das Exp. 2 | 144 | 304 | 279 |
| ds006502 | 23 | 90 | 582 |

The constrained hierarchical fits put mean β close to its limit of 0, so they are not a clean answer either. The pooled ms column was computed in a session command and is not yet in a results file.

**Simulation (plan 09 main run): paused at 92 of 600** (battery). Partial, G&R 2024 only, about 30 of 40 per world: realistic people, true 45 ms, mean estimate 36 ms, 90% intervals contain the truth 45% of the time; no gain, mean estimate 17 ms. Resume with `python -m src.hier_check --reps 40 --jobs 7` (about 75 min). Its truths come from the published fits, so it describes that estimator only.

**Not affected.** The calibrated tests: they use pooled fits with β ≥ 0, and 40 starts per model reproduce every one exactly (`results/pooled_starts_check.json`). Benchmarks, design and N80.

**Affected in the paper:** abstract ("varies about tenfold", 23-244 ms); Results "How large is the remaining effect" and the heterogeneity analysis (I², tau); Table 2 and Fig. 6 sizes and upper bounds; LOO and posterior predictive checks (same model); preregistration and study guide lines quoting 23-244 ms; the Limitations statement that warm-up can only slow (true of the pooled fits, not the hierarchical ones).

**Exact next step:** the author chooses how the paper handles the sizes.

---

## 11 Dec 2026, 10:34 IST: the paper now says the size of the gain cannot be pinned down (author approved)

### Task
Act on the plan 09 finding: the hierarchical estimates of the offline gain let "fatigue" speed people up. The author approved changing the paper ("Yes, change the paper").

### What changed
- **New code, all in `run_all`:** `src/gain_sizes.py` (every estimate of the 60 s gain side by side), `src/hier_pos.py` (hierarchical model with mean A, β, ω ≥ 0), `src/pooled_starts.py` (40-start check of the calibrated tests). The last two replace scripts in `analysis_plan/scripts_09/`. `src/hier_check.py` has `--collect` for an unfinished run.
- **Paper:**
  - Abstract: "varies about tenfold" is gone. It now says that estimates from three model versions differ 1.5- to 25-fold within a data set (248 words).
  - Results: a new paragraph on why the size cannot be pinned down; the long-rest section now uses fits without the problem.
  - Discussion, Limitations, Methods: no upper bound is given, and why; recommendation 4 says to let RI only slow people.
  - New Fig. 6 (`fig6_sizes`): three estimates per data set. Fig. 5 keeps panels a–c. `table2_human_evidence` shows the three sizes.
  - Supplement: a section with a warning holds the heterogeneity, leave-one-out and predictive checks, with Figs S7 (the old Fig. 6) and S8 (the old Fig. 5d, e) and Table S4 (including the planned upper bounds). Nothing was deleted.
- **Documents:** study guide (new section 7.6 and updated questions), plain summary, preregistration, protocol, review, CODEBASE, plan 09 addendum 3.

### Key numbers (`results/gain_sizes.csv`, `results/gain_sizes_summary.json`)
Gain over a 60 s rest, ms [90% interval]:

| Data set | Pooled fits (behind the tests) | Hierarchical, slowing only | Hierarchical, as planned |
|---|---|---|---|
| G&R 2024 | 91 [36, 194] | 49 [38, 63] | 54 [28, 94] |
| G&R 2022 | 54 [34, 113] | 64 [55, 76] | 84 [54, 122] |
| Das Exp. 1 | 190 [83, 323] | 288 [199, 402] | 244 [128, 344] |
| Das Exp. 2 | 279 [222, 313] | 304 [263, 350] | 144 [117, 177] |
| ds006502 | 582 [138, 1,593] | 90 [18, 322] | 23 [1, 130] |

- The mean RI term is negative in all five planned fits (posterior probability 1.00).
- The calibrated tests are unaffected: 40 starts give the same likelihood ratios in all five data sets (`results/pooled_starts_check.json`).
- Long rest, G&R 2024, pooled fits including the test: both models predict the first test block too fast in 4 of 4 groups (by 85 ms On, 90 ms Hyb). Fitted to training only, they predict it too slow.

### Checks
Audit 76 PASS, 13 FLAG, 0 FAIL. `check_numbers` PASS. Main text 6,256 words. Tests: 227 passed. The changed PDF pages were looked at.

### Open problems
- The plan 09 simulations stopped at 92 of 600 (all G&R 2024). The paper says so. They describe the planned model only, so finishing them would change no conclusion.
- The new steps were run in smoke mode one by one; the whole `--smoke` run was not repeated, because the Mac was on 6% battery.
- The paper has no clean estimate of the size and no upper bound (weakness W7 in CLAUDE.md is therefore not met). A proper fix needs a hierarchical model with person-level sign constraints.

### Exact next step
Author: read the abstract, the two new Results paragraphs and section 7.6 of the study guide, fill in the title-page placeholders, then submit before 18:00 IST. Optional once the Mac is charging: `python -m src.run_all --smoke`.

---

## 14 Dec 2026, 09:01 IST: review fixes, checkpoint (NOT finished)

**Task.** Fix the points of the second review (Gemini, 13 Dec). Point-by-point answers: `docs/review_response.md`.

**Done.** Plan 10 and all its analyses except the constrained hierarchical model; the text, figures and tables that depend on them; study guide section 11b.

**What happened today with the constrained hierarchical model (`src/hier_sign.py`).** The first searches ended in false solutions for 3 of 10 fits, because the probability integral fails when a population location is far below zero. Plan 10, addendum 2 (commit 9d0b27e) keeps the locations at or above zero. The old searches are in `results/review_ckpt/hier_mu_free` and are not used.

**If the Mac was shut down, restart with (from the project folder):**
`for s in modes nuts loo check summarise; do .venv/bin/python -m src.hier_sign --$s --jobs 9 >> results/logs/review_hier.log 2>&1; done` under `nohup ... &`. After `--modes`, run `hier_sign.node_check` for every fit (must agree within 1 log unit). Finished pieces are reused.

**Open.**
- `@@HIER@@` in `paper/main.src.tex` (Limitations) and in `docs/review_response.md` (3.1).
- Rewrite "The size of the remaining effect cannot be pinned down" with the constrained model. Main text must be at most 7,000 words.
- Table S8 and Fig. 6 need `results/review_hier.csv`.
- Full rebuild, audit, pytest, then look at every page of the PDF.
- Only the author can supply: name, affiliation, e-mail, repository link, Zenodo DOI, licence, approval of the new title, confirmation of the AI statement.

## 14 Dec 2026, about 12:30 IST: second review, paper finished without the constrained hierarchical model

- **Decision.** The author asked to finish fast. The sampling of plan 10 C was stopped after 17 of 40 chains (addendum 3, written before any size was seen). Only G&R 2022 and 2024 finished; 3 of 4 fits passed; the recovery check was not run, so no size is usable.
- **Changed.** Results (size of the gain), Limitations, Methods, Table 2 and Fig. 6 (back to the plan 09 estimates), Table S8 (unfinished fits), audit flags, study guide 7.6, review response 3.1.
- **Key numbers.** `results/review_hier.csv`, `results/review_hier.json`; audit counts in `results/audit.json`; word counts in `paper/wordcount.json`.
- **Open.** Full pytest not rerun since 11 Dec (only the manuscript, kit and review tests). The new PDF pages have not been looked at. The author must supply name, affiliation, e-mail, licence, code link, DOI and approve the title.
- **Next step.** Run `pytest`, look at the pages with Table 2, Fig. 6 and Table S8, then fill in the author details.

## 14 Dec 2026, about 17:50 IST: final checks

- **Done.** Full pytest: 260 passed. Audit: 82 PASS, 15 FLAG (explained), 0 FAIL. All 45 PDF pages looked at. Main text 6,996 words, abstract 248.
- **Fixed.** `src.run_all` (full) no longer starts the stopped hierarchical fits; the smoke run failed in `src.design_review` (design D1L missing) and now every step runs. The Methods name both stopped analyses as the exception to "one command reproduces everything".
- **Open, only the author can do it.** Name, affiliation, e-mail, code link, Zenodo DOI (the five lines near the top of `paper/main.src.tex`), licence, confirm the AI statement and the title.
- **Next step.** Fill these in, run `python -m src.manuscript`, upload `paper/main.pdf` to Zenodo (study guide, section 10).

## 14 Dec 2026: author details and AI statement

- Name and affiliation added; the "Use of AI tools" section replaced with the author's own wording. Audit 82 PASS, 15 FLAG, 0 FAIL.
- **Open.** E-mail, repository link, Zenodo DOI, licence.
- **Next step.** Fill these in near the top of `paper/main.src.tex`, then run `python -m src.manuscript`.

## 14 Dec 2026: e-mail and repository link

- E-mail added; Zenodo DOI removed from the text; repository link set to https://github.com/ashishm9864/learning-or-recovery (**does not exist yet**, the author will create it). Audit 82 PASS, 15 FLAG, 0 FAIL.
- **Next step.** Author creates the public repository with exactly that name and pushes the code before posting; choose a licence.

## 14 Dec 2026, evening: second critical review (plan 11)

- **Done.** New title and abstract; hierarchical size estimates cut from the paper; new Fig. 6 and Tables S4, S6 to S8; participant counts; licence, version, Zenodo DOI, funding and competing-interest statements. Reply: `docs/review2_response.md`. Study guide section 11c.
- **Key numbers.** The model with offline learning is rejected by at least one of three tests in 5 of 5 data sets, 3 of 5 after correction for all 15 (`results/review2_lof.csv`). The model without it: 2 of 5, or 5 of 5 with each data set's own spread (`results/review2_bootstrap.csv`). Power with the full analysis, 50 ms: 29% at N = 80, 46% at N = 160, no false alarm in 120 (`results/review2_pooled_power.csv`). Residuals favour speed over seconds (`results/review2_scales.csv`).
- **Checks.** Audit 87 PASS, 15 FLAG, 0 FAIL; pytest 272 passed; smoke run passes; all 40 pages looked at. Main text 6,989 words, abstract 249.
- **Open, only the author.** Create the public repository, publish the Zenodo record (the DOI gave 404 on 14 Dec), OSF preregistration, ORCID, confirm funding and competing interests.
- **Next step.** Post the PDF on PsyArXiv or bioRxiv once the two links work.

## 14 Dec 2026 (night) — last wording fixes, repository public
- **Task:** three text fixes asked for by the author; no analysis was rerun or changed.
- **AI-use statement** replaced with the author's new text (paper, README, study guide question 29).
- **Single-rest designs:** "detects nothing, whatever the size of the gain" claimed more than was tested. It now says that power did not exceed the false-alarm rate, beyond simulation error, for gains of 50 or 100 ms. The abstract agrees.
- **Das Exp. 1, own spread:** the text was wrong and the table right. The upper Monte Carlo limit of the Holm p is 0.0455 (Das Exp. 1) and 0.0459 (Das Exp. 2), both below 0.05 (`results/review2_bootstrap.csv`, variant `spread_own`). The text now says "only in the two Das experiments".
- **Checks:** audit 87 PASS, 15 FLAG, 0 FAIL; 272 tests passed; abstract 249 words, main text 6,996.
- **Repository:** https://github.com/ashishm9864/learning-or-recovery (public).
- **Open:** the Zenodo DOI still returns 404 until the author publishes the record.
- **Next step:** author publishes the Zenodo record, then posts the PDF.
