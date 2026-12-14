# CODEBASE.md: what the code actually does

Written in Task 0 (9 Dec 2026) by reading `src/` and `tests/` at commit `2c4bc09` plus the Task 0 plumbing changes. Section 8 lists the Task 1 additions. If the code and this file disagree, the code wins; please fix this file.

## 1. Pipeline and outputs

`python -m src.run_all` (or `python run_all.py`) runs these steps in order, each in its own process, logging to `results/logs/<step>.log`:

| Step | Module | Writes | Full-run time (10 cores) |
|---|---|---|---|
| Download | `src/data_fetch.py` | `data/raw/*`, `data/raw/manifest.json` (SHA-256 of every file, compared with the hash OSF reports) | ~15 s if files are present |
| Parse and QC | `src/data_preprocess.py` | `data/processed/sequences.csv`, `qc_summary.json` | ~5 s |
| Noise levels | `src/calibrate.py` | `results/noise_calibration.json` | ~5 s |
| Benchmark 1 | `src/rival_worlds.py` | `results/benchmark1_rival_worlds.json` | ~1 min |
| Benchmark 2 | `src/identifiability.py` | `results/benchmark2_*` | ~6 min |
| Benchmark 3 | `src/fit_and_eval.py` | `results/benchmark3_*` | ~9 min |
| Task 1 refit | `src/refit.py` | `results/task1_*` | see §8 |
| Figures | `src/plots.py` | `figures/fig1–4` (PNG 300 dpi + PDF) | ~10 s |
| Audit | `src/audit.py` | `results/audit.json`; exit 1 on any FAIL | ~1 min |
| Summary | `src/summarise.py` | `RESULTS_SUMMARY.md` | ~2 s |
| Task 1 report | `src/task1_report.py` | `results/task1_report.md` | ~2 s |
| Task 2 simulations | `src/simulate2.py` | `results/task2_calibration.json`, `results/task2_raw/*.csv.gz` (git-ignored) | ~6 h on 9 workers (see §11) |
| Task 2 report | `src/task2_report.py` | `results/task2_report.md`, `task2_*.csv`, `task2_summary.json` | ~1 min |
| Paper numbers | `src/paper_numbers.py` | `results/paper_numbers.json` | ~1 s |
| Tests | `pytest` | — | ~10 s |

`--smoke` sets `BREAK_SMOKE=1`: every step runs with the small counts in `src/config.py` (`COUNTS`) and writes to `smoke/results`, `smoke/figures`, `smoke/RESULTS_SUMMARY.md`, never to the real outputs (also `smoke/docs` and `smoke/paper`). The full smoke run takes about 7 minutes (410 s on 10 Dec; `hier --prior-check` is the slowest step at about 150 s). The test suite always runs on the real results.

## 2. Data, scoring and exclusion (`src/data_preprocess.py`, `src/human.py`)

**Sources.** Gupta & Rickard 2024 (OSF j3uc8, 4 CSV files), Gupta & Rickard 2022 (OSF khaqv, 4 CSV files), Das et al. 2025 Exp. 1 (OSF 5d6ew, view-only link, 85 `.mat` files). Das Exp. 2 is not fetched because its file names and columns contain Prolific IDs and free-text demographics.

**Unit of analysis.** One correctly completed 4-1-3-2-4 sequence. `scan_block` scans each block's keys left to right for non-overlapping correct sequences. `y` is the time from the preceding key (or block onset, for the first sequence) to the last key of the sequence, in seconds. For one 2024 file without a `keyPress` column the authors' `seqComp` labels are used.

**Sessions.** Gupta & Rickard IDs are random 4-digit numbers. If the trial counter restarts within an ID, the second run is a separate session and a separate participant.

**Flags.** A flagged sequence still counts as practice; it only leaves the likelihood.

| Flag | Rule |
|---|---|
| `first` | first correct sequence of a block (includes start latency and preplanning) |
| `post_error` | an error key immediately precedes it |
| `bad_keys` | the source labels do not give exactly five contiguous correct keys |
| `outlier` | \|log y − block median of log y\| > 4 × 1.4826 × MAD; the MAD is per participant and phase, so test data never affect training flags |

`use = not (first or post_error or bad_keys or outlier)` and not a warm-up block.

**Exclusion.** Participants with fewer than 40 usable training sequences (G&R) or 5 (Das) are dropped. Result: 2024 166 of 168 sessions, 2022 157 of 161, Das 70 of 85.

**Schedules.** `_gr_blocks` reconstructs G&R blocks from the task source: block 1 is a 10 s warm-up (dropped), then 12 (M) or 36 (S) training blocks with 10 or 30 s rests, then 300 s (an addition task), then 2 (M) or 6 (S) test blocks. 2022 adds a 10 s test warm-up, kept as practice but never scored. Das Exp. 1 schedules are hard-coded in `human.SCHEDULES`. `rest_vector` puts each block's rest before its first sequence; rests around blocks without sequences are summed.

**Response scales.** `time` (s), `logtime` (ln s), `rate` = 5 / y (keys per second). `load(keep_first=True)` also scores the first sequence of each block (sensitivity analysis).

**Group means.** `group_mean` averages over participants at each (block, position). It needs equal block lengths, so it is used only for 2024 (fixed sequences per block).

## 3. Models (`src/models.py`)

### 3.1 The latent-state models

Write U = 1 − S (remaining skill gap). Starting from U = 1, I = 0, for every sequence k (prediction made before the practice update):

- practice (k > 0): U ← (1 − η) U; I ← I + a (1 − I) (saturating) or I ← I + 1 (linear, `linear_ri`, with a fixed to 1)
- break of D s before sequence k: U ← U [1 − κ (1 − e^{−D/τc})] (or U ← U (1 − κ) if `instant`); I ← I e^{−D/τr}
- y_k = y∞ + A U_k + β I_k + ε_k, with A = y0 − y∞ ≥ 0 and β ≥ 0. On the `rate` scale U and I enter with a minus sign.

| Model | Free nonlinear parameters | Linear parameters per series |
|---|---|---|
| `M_Full` (hybrid) | η, κ, a, τr, τc | y∞, A, β |
| `M_OnlineRI` | η, a, τr | y∞, A, β |
| `M_OfflineWithRI` | κ, a, τr, τc | y∞, A, β |
| `M_OfflineOnly` | κ, τc | y∞, A |
| `M_Descriptive` (power law) | α: y = y∞ + A (k + 1)^{−α} | y∞, A |
| Variants | `M_FullInst`, `M_OfflineOnlyInst`, `M_OfflineWithRIInst` (instant offline step); `M_FullLinRI`, `M_OnlineLinRI`, `M_OfflineWithLinRI` (linear RI); `M_DescriptiveExp` (U = (1 − η)^k, no RI, no breaks) | |

Switched-off parameters take neutral values (η = 0, κ = 0). In the nested sense, `M_OnlineRI`, `M_OfflineWithRI` and `M_OfflineOnly` are all special cases of `M_Full` (η lower bound 1e-9).

**Bounds** (`BOUNDS`): η [1e-9, 0.5], κ [0, 0.999], a [1e-3, 0.95], τr [0.5, 1000] s, τc [0.5, 2000] s, α [1e-3, 5]. η, a, τr, τc, α are searched on the log scale. Random restarts are drawn from narrower ranges (`START`).

**Two-timescale RI control** (`TwoRI` in `src/fit_and_eval.py`, exploratory): linear accrual, I = (1 − φ) I_fast + φ I_slow with recovery times τ_fast, τ_slow, φ ∈ [0, 1]; `M_OnlineTwoRI` (η, τ_fast, τ_slow, φ) and `M_FullTwoRI` (+ κ, τc). It has its own multi-start L-BFGS-B fitter with numerical gradients. The ordering τ_fast < τ_slow is not enforced; the labels are sorted when reported.

### 3.2 Likelihood and noise model

ε_k ~ N(0, σ²/w_k), independent across sequences. Given the nonlinear parameters, the prediction is linear in (y∞, A, β), so these are solved exactly (variable projection): weighted least squares under A ≥ 0, β ≥ 0 and y∞ ≥ 0 (y∞ is free on the log scale), by enumerating all active sets (`_linear_fit`). σ is profiled out: NLL = (n/2)[log(2π RSS/n) + 1] − ½ Σ log w. Gradients for the nonlinear parameters are exact (forward sensitivities in `_states`, envelope theorem for the linear part) and tested against finite differences.

Weights: 1 for group means and individual fits. Pooled fits use per-participant precision weights estimated once from `M_Full` residuals (`weighted_series`) and shared by all models, so likelihoods stay comparable.

**Parameter count** k = (searched nonlinear) + 1 (σ) + per series (2 or 3 linear). If κ and τc are both free and the scored data contain only one distinct break length, k is reduced by 1 (they enter as one number K(D)).

**Not modelled:** autocorrelated residuals (lag-1 autocorrelation of individual residuals is about 0.3, `benchmark3_residual_checks.csv`), heteroscedasticity within a person, and random effects across people.

### 3.3 Fitting

`fit`: `n_screen` random points (default 200) are scored; half of the `n_starts` local searches start from the best screened points, half from unscreened random points, plus seeds (optima of nested models). Each local search is L-BFGS-B (maxiter 500, ftol 1e-12, gtol 1e-7). `fit_all` fits models smallest first and seeds each with its nested models' optima; `retry=True` refits with 5× the starts if fewer than 3 restarts reach within 1e-3 of the best NLL. `Fit.n_agree` reports that count.

## 4. Identifiability and design (`src/identifiability.py`)

- **Fisher information.** `jacobian` gives exact dŷ/dθ for `M_Full` (8 parameters, log-scaled where searched on the log scale). `fim_metrics` reports rank (relative singular-value tolerance 1e-9), condition number, log det, Cramér–Rao SEs, a prior-regularised SE for κ, and the SE of K(10) = κ(1 − e^{−10/τc}).
- **Profile likelihood** (`profile`): each grid point is a multi-start fit with the parameter fixed; neighbours seed each other in both directions; 95% ends by bisection at χ²₁ = 3.841.
- **Designs.** 12 blocks × 10 sequences; rests between 2 and 180 s; total rest ≤ 300 s (`D_MIN`, `D_MAX`, `BUDGET`). Fixed designs D1 (10 s), D1b (27.3 s), D2 (10/30 s + 300 s), D3 (5/15/45/90 s + 300 s). Optimised: D4 (compound: ½ log det/8 + ½ (−log Var κ)), D4d (D-optimal), D4k (κ-optimal), D4r (compound averaged over 40 prior draws), D4t (200 s + a 300 s test), all by differential evolution on repaired schedules then multi-start SLSQP. D5 (T-optimal): maximise the expected LR between the truth and the best-fitting `M_OnlineRI`, by `t_runs` independent DE + Nelder–Mead searches, each winner re-evaluated with 40 restarts.
- **Truth for all design work:** `TRUTH_FULL` in `src/config.py` (κ = 0.15, τc = 30 s, τr = 50 s, η = 0.01, a = 0.05, β = 0.30, y0 = 1.75, y∞ = 0.95). Noise: `sigma_group` and `sigma_individual` from `results/noise_calibration.json`.
- **Monte Carlo** (`_mc_job`): for each design × noise level × generator (`M_OnlineRI`, `M_OfflineOnly`, `M_Full`, `M_Full_wide` with κ ~ U(0.02, 0.6)), a participant is drawn around the truth (log-normal jitter, `SPREAD`), simulated with i.i.d. Gaussian noise, and the three models are fitted. Outputs: BIC/AIC choice, LR for κ = 0, parameter recovery. The detection threshold is the 95th percentile of the LR when `M_OnlineRI` is true.

## 5. Benchmark 1 (`src/rival_worlds.py`)

Three generating worlds (Online + RI, Full, Offline + RI) on design D1. Each rival is fitted to the noise-free curve (closest mimic, RMS gap) and to one noisy group-level data set (ΔBIC; **one data set only**, weakness W3). Jump distributions use `rival_draws` simulated data sets per world, compared by a KS test.

## 6. Human-data analyses (`src/fit_and_eval.py`)

- **Group level** (2024 group means): every model and variant per group and jointly (shared dynamics, own y∞, A, β per group), on three scales, and with first sequences scored (time scale). Blocked held-out CV (5 interleaved folds; block 1 always in training), a training-only forecast of the post-300 s test with both ends of the (κ, τc) ridge, a "no change" reference, κ profiles (all data and training only), and a cluster bootstrap (participants resampled within group).
- **Individual level** (2024, 2022): five models per participant, blocked CV and retention forecasts, paired Wilcoxon tests with Holm correction, residual checks on three scales.
- **Pooled level** (all three data sets): shared dynamics, per-participant y∞, A, β and precision weights; κ profiles, cluster bootstrap, and the 10-fold held-out-participant test (`participant_cv`; models scored on unseen participants with their own linear parameters).

## 7. Where each simulation's count and runtime are set

All counts live in `COUNTS` in `src/config.py` as (full, smoke) pairs; nothing else should hard-code them.

| Count | Full | Smoke | Used in | Rough cost in the full run |
|---|---|---|---|---|
| `rival_draws` | 200 | 10 | `rival_worlds.N_DRAWS` | seconds |
| `mc_reps` | 200 | 4 | `identifiability.run(n_mc)`: per design × noise × generator (5 × 2 × 4 = 8000 fits of 3 models) | ~3 min of the 6 |
| `profile_reps` | 40 | 2 | `identifiability.run(n_prof)`: per design (D1, D2, D4) | ~1 min |
| `design_maxiter` | 250 | 8 | DE generations in `optimise_design` and `_t_search` | ~1–2 min |
| `t_runs` | 10 | 2 | independent D5 searches | inside the above |
| `contour_kappa` | 34 | 4 | κ grid of the expected-LR contour (× 30 τr values × 3 designs) | ~30 s |
| `boot_group` | 500 | 4 | `fit_and_eval.run(n_boot_group)` | ~3 min of the 9 |
| `boot_pooled` | 200 | 3 | `fit_and_eval.run(n_boot_pooled)` | ~2 min |
| `cv_folds` | 10 | 3 | `participant_cv` | ~1 min |
| `individuals_per_cell` | all | 2 | participants per data set × condition in individual fits | ~2 min |
| `max_starts`, `max_screen` | no cap | 3, 30 | caps inside `models.fit` and `TwoRI.fit` | — |

Seeds: `SEED = 20260101` in `src/config.py`; every job derives its generator from `[SEED, rep, ...]`, so results do not depend on the number of cores.

## 8. Task 1 additions

See `analysis_plan/01_models.md` (the plan) and `results/task1_report.md` (the results). Summary of the code:

- **`src/models.py`, second half ("Task 1: general model family").**
  - `GModel(learn, ri, kp)` and `GFAMILY`, the 22 models, named `On_RI2_R1` and so on.
  - Kernel `_gstates`: design columns (1, U, I, P, W) and their derivatives for one series.
  - `_glinear`: exact constrained least squares over the 5 linear columns, by active-set enumeration.
  - `_grss`: all series in one numba call, giving the RSS, the gradient with respect to the natural parameters (η, κ, τc, a, τr1, τr2, φ, λ, α), and the coefficients.
  - `natural()`: maps the searched parameters (η, G60, s, a, τr, ρ, φ, λ, α) to the natural ones, with the Jacobian.
  - `offline_coords()` / `g_from_kappa()`: the G60 ↔ (κ, τc) maps. `gain(theta, D)` gives G(D).
  - `GObjective`, `gfit`, `gfit_all`: fitting. `gfit_all` seeds each model with the three best fitted models nested in it (`nested_in`).
  - `GFit.predict(data, j)` and `gpredict`, `gsimulate`.
  - `Data` gained a `pos` field (position within the block). The old kernel and old models are unchanged.
- **`src/refit.py`.** 676 checkpointed jobs (`results/task1_ckpt/*.pkl`), written to `results/task1_{group,individual,pooled}_fits.csv` and `results/task1_{group,pooled}_retention.csv`.
  - `--only group|individual|pooled` reruns one kind; `--collect` rebuilds the CSVs from the checkpoints.
  - Pooled precision weights come from successive within-block differences (no model involved).
  - Retention forecasts use training-only fits. Per-group fits are shown at both ends of the (G60, s) ridge.
- **`src/task1_report.py`.** Writes `results/task1_report.md` and its tables: `task1_ranking_stability.csv`, `task1_bic_primary.csv`, `task1_retention_bias*.csv`, `task1_retention_spread.csv`, `task1_bounds.csv`, `task1_offline_size.csv`, `task1_summary.json`.
- **`tests/test_gmodels.py`** (88 tests):
  - gradients against finite differences;
  - the new kernel reproduces the old one;
  - G60 round trip and Jacobian;
  - τ ordering;
  - least squares against BVLS;
  - parameter counts;
  - nesting;
  - simulate-then-fit recovery for every model.
- **`src/audit.py`, `audit_task1`.**
  - Files and report sections exist.
  - Finite parameters; τr1 < τr2.
  - Nested models never fit worse; old and new code agree on equivalent models.
  - One saved fit is recomputed from its parameters, and the no-change forecast is recomputed from raw group means.

## 9. Tests (`tests/`)

Kernel vs brute-force difference equations; closed forms; state invariants; monotonic break effects; gradients vs finite differences on three scales; noiseless parameter recovery; exact linear-RI symmetry; the single-break ridge; nested models never fit better; no leakage from masked observations; joint fits share dynamics; information criteria count model dimension; Jacobian vs finite differences; rank 7 with one break length and rank 8 with varied breaks; two-timescale RI contains one-timescale RI; ridge ends fit training equally; Holm correction; the summary file equals what the results produce; profile intervals contain the estimate; preprocessing rules. Task 1 tests are in `tests/test_gmodels.py`.

## 10. Audit (`src/audit.py`)

PASS / FLAG / FAIL checks over everything saved: no NaN or Inf in results (except the planned "not applicable" columns listed in `NOT_APPLICABLE`, each with its reason); raw files match the manifest and OSF hashes; at least 3 restarts agree (FLAG); AIC/BIC recomputed; nested models never fit worse; parameters inside bounds (FLAG); profile intervals contain their estimates; Task 2–4 completeness (every planned simulation and fit exists); paper figures (12, 300 dpi PNG and PDF, captions, newer than every results table); paper tables; paper numbers trace to existing files.

Every FLAG needs a reason in `FLAG_EXPLAINED` (matched by check-name prefix); an unexplained FLAG becomes a FAIL. Output: `results/audit.json` and the readable `results/audit_report.md`. In smoke mode the statistical and completeness checks are FLAG, with a standard reason.

## 11. Task 2: simulation engine v2 (`src/simulate2.py`, `src/task2_report.py`)

The plan is `analysis_plan/02_simulations.md` (committed before the runs, with an addendum after the timing pilot).

**Calibration** (`--calibrate`). Seven "worlds" are fitted pooled to Gupta & Rickard 2024 (first sequences not scored, time scale): Exp_R1, Off_none_R1, On_RI1_R1, Off_RI1_R1, Hyb_RI1_R1, On_RI2_R1, Hyb_RI2_R1. Their BICs equal those of Task 1. The calibration estimates:
- the AR(1) correlation of within-block residuals;
- the drop and outlier rates (from `qc_summary.json`);
- the between-person spreads of log η and log τr: observed spread² minus estimation-noise spread², where the estimation noise comes from 100 simulated people with identical true values.

**One simulated study** (`simulate`):
- N people, with linear terms and noise SD resampled jointly from a world;
- person factors on η and τr (keeping the median) and on G60 (keeping the mean);
- AR(1) noise that restarts at every block;
- random drops, slow outliers, the 4-MAD rule, and first sequences not scored.

**Analysis.**
- `group_data` gives group means weighted by the number of people contributing.
- `pooled_data` gives per-person series with the precision weights of `src.refit.weighted`.
- `test_pairs` fits On vs Hyb (RI1 and RI2, both with restart terms). It returns the LR, ΔBIC, the G60 estimate and the gain in ms.
- `selection` picks the lowest BIC among 8 models.
- `profile` profiles G60 over an 11-point grid.

**Parts** (`--part`):

| Part | What it runs |
|---|---|
| grid | 192 truth cells × 8 designs × N 10/40/160 |
| ss | sample size: 25/50/100 ms × N 10–320 |
| conf | model recovery |
| prof | profiles |
| pooled | pooled fits for N ≤ 40 |

Each unit is checkpointed in `results/task2_ckpt/<part>/`. `--collect` writes `results/task2_raw/<part>.csv.gz`. `--only` runs a subset of units: the grid is split into two jobs by RI form. The overnight chain is `results/logs/run_task2.sh`.

**Gain in ms.** The gain of a 60 s rest taken after the first block, G60 × A × U₁ × 1000. It does not depend on the design and is linear in G60.

**Tests** (`tests/test_simulate2.py`):
- AR(1) moments and the restart at each block;
- the scoring rules;
- the effect sizes hit their targets;
- the slow component of two-timescale truths;
- simulate-then-fit recovery in an easy case;
- profile intervals contain the estimate.

## 12. Task 3: robust design (`src/design3.py`, `src/task3_report.py`)

The plan is `analysis_plan/03_design.md`, committed before the runs. Its addendum records how the code differs from §3.

**Designs.** A design is a list of arms. Each arm has block lengths (`lens`) and rests (`rests`); people are split equally over arms. `feasible` checks:
- session ≤ 30 min at 1.5 s per sequence;
- every rest ≥ 2 s;
- block lengths in {5, 10, 15, 20}.

`library()` builds the families of plan §3 at training practice P ∈ {200, 300} sequences, each with and without probes, plus the Benchmark 2 designs.

**Criteria** (`Problem`, `evaluate`):
- **T-criterion.** On_RI2_R1 is fitted (least squares, several starts) to the noise-free Hyb_RI2_R1 means of every arm. Residuals are whitened for AR(1) and scaled by the per-person SD, and the linear terms are profiled out per arm. The criterion is λ₁ = the residual sum of squares, and N80_FIM = 6.18 / λ₁.
- **Fisher SD(G60).** Finite-difference Jacobian of the means in the dynamic parameters, plus the per-arm linear Jacobian. The SVD gives the rank. G60 counts as estimable only if it has no weight in the null space. The returned value is the SD at N = 1.
- Both criteria are computed at 32 Sobol prior draws (`prior_draws`), with G60 set for a 50 ms gain. Designs are ranked by the worst case.

**Refinement** (`refine`): coordinate exchange over the rest menu {2, 5, 10, 20, 30, 60, 120, 300} s, scored on the 8 hardest draws, at most 3 passes. The result is re-evaluated on all 32 draws.

**Validation** (`simulate_arm`, `simulate_design`, `run_units`). The general-layout copy of the Task 2 simulator produces group means per arm, which go to `S2.test_pairs`.
- Truth families T2 and W (`truth`).
- Calibration per (design, family, N) in `task3_report.calibrated`.
- Units are checkpointed in `results/task3_ckpt/<part>/` and collected to `results/task3_raw/<part>.csv.gz`.

**Audit** (`audit_designs`, `audit_units`, `audit_fim`). Published schedules are rebuilt from `src.human.SCHEDULES`, using the median sequences per block in the data. Each study is simulated at its own N with the T2 truth (power) and the W truth (BIC recovery among 8 models).

**Report.** `src/task3_report.py` writes:
- `results/task3_report.md`, `task3_summary.json`, `task3_validation_power.csv` and `task3_audit.csv`;
- `figures/task3_*.png/.pdf`;
- `docs/recommended_protocol.md`.

**Tests** (`tests/test_design3.py`): whitening; the T-criterion is about 0 for nested truths; fixed rests do not separate the models; finite-difference vs analytic dμ/dG60; Fisher SD is stable across step sizes; the general simulator matches the Task 2 simulator; easy-case recovery; constraints; the 2 s check.

## 13. Task 4: calibrated tests and the hierarchical model (`src/bootstrap4.py`, `src/hier.py`, `src/task4_report.py`)

The plan is `analysis_plan/04_inference.md`; addendum items 1–7 record every change.

**Bootstrap** (`bootstrap4.py`).
- `observed` refits the pooled On/Hyb pair to the real data and stores the null world: the On fit's dynamics, each person's linear terms and residual SD, and the within-block AR(1) ρ.
- `simulate_null` resamples real people with their layouts and masks. It applies the Task 2 log-normal spreads to η and τr, adds AR(1) noise, and recomputes the Task 1 precision weights (`reweight`).
- `_job` runs chunks of 5 bootstrap data sets, with checkpoints in `results/task4_ckpt/boot/`.
- `summarise` writes `results/task4_bootstrap.csv` (p = (1 + #{LR* ≥ LR})/(B + 1), Holm over data sets).
- `optimizer_check` refits 8 bootstrap data sets per data set with the full Task 1 search effort, to check that the light search of the bootstrap does not understate the null LRs (`results/task4_bootstrap_optcheck.csv`).

**Hierarchical model** (`hier.py`, NumPyro + JAX in float64).
- `prepare` builds padded per-person arrays with the same masking as the pooled fits.
- `states_fast` gives the latent states in closed form within blocks, with an associative scan across blocks.
- `suff_stats` whitens each person's design and data for AR(1), exactly for gaps (correlation ρ^g).
- `person_ll` gives each person's marginal log-likelihood:
  - the random effects b_i (y∞, A, β, ω) ~ N(μ, Σ) are integrated by Woodbury, using an unrolled 4×4 Cholesky;
  - log σ_i is integrated by **adaptive** Gauss–Hermite quadrature (`adaptive_nodes`, 8 nodes centred per person), which replaced the inaccurate fixed-node version (plan addendum 6).
- `nmodel` holds the priors of plan §4 (μ widths halved by the prior predictive rule).
- `fit`: NUTS with a dense mass matrix and 2 chains × 1000/1000. Retries use 2000/2000 at target 0.95, with every chain started at the first run's best draw.
- `svi_fit` is the SVI fallback for the one-timescale pair; `laplace` is the fallback for fits that fail twice.
- `pointwise_ll` gives per-person log-likelihood draws for PSIS-LOO; `run_fallbacks_and_loo` runs exact refits for Pareto-k > 0.7.
- `derived` gives G10 and G60 as fractions and in ms. `ppc` gives posterior predictive replicates for the same people.
- Fits are saved in `results/task4_ckpt/hier/<dataset>__<model>[__tag].pkl`.

**Report** (`task4_report.py`). Writes `results/task4_report.md`, `task4_summary.json`, `task4_{diagnostics,posteriors,loo,ppc,das_control,upper_bounds}.csv` and `figures/task4_{bootstrap,forest}.png/.pdf`. Combined bounds come from reflected-KDE posterior densities on a grid:
- common effect: the product of the posteriors divided by the prior^(K−1);
- random effects: G_k ~ N⁺(m, τ), by grid integration.

**Tests.**
- `tests/test_hier.py`: states vs the numpy kernel; fast vs scan states; Woodbury vs a brute-force multivariate normal; quadrature vs a 4,001-point grid; finite gradients.
- `tests/test_task4.py`: the bootstrap simulator (layouts, masks, AR(1) moments, easy-case refit); common and random-effects combinations; the reflected KDE.

**Size of the gain (plan 09, exploratory).** `src/gain_sizes.py` puts every estimate of the 60 s gain side by side in `results/gain_sizes.csv` (and a summary JSON): the pooled fits behind the tests (interval from resampling people; `--reuse` keeps them), the hierarchical model with mean A, β, ω ≥ 0 (`src/hier_pos.py`, which calls `hier.nmodel(..., pos=True)`), and the planned hierarchical fits, whose β may be negative. `src/hier_check.py --real` refits the planned model from 18 starts; without `--real` it runs the plan 09 simulations (unfinished: 92 of 600; `--collect` summarises the checkpoints).

## 14. Figures and tables (Task 5: `src/figs/`, `src/tables.py`)

**Figures.** One script per figure in `src/figs/` (`f1_…f6_` main, `s1_…s6_` supplementary; `not_in_paper/` holds the figures of the size estimates that were cut); `python -m src.figs [names]` draws all or some. `style.py` holds the Okabe–Ito palette, fonts and `save()` (300-dpi PNG plus a PDF without timestamps). `curves.py` computes the fitted group curves once and caches them in `results/figdata_group_curves.csv`; it runs first. Each script stores its caption with the numbers it quotes in `figures/captions.json`. In smoke mode a figure whose inputs were skipped is reported as "skipped in smoke mode" instead of failing.

**Tables.** `python -m src.tables` writes `paper/tables/<name>.md` (pandoc pipe table) and `<name>.tex` (booktabs), with captions in `paper/tables/captions.json`: Table 1 data sets (from `results/data_summary.csv`, written by `paper_numbers` from the QC summary, counts only), Table 2 human evidence (Task 4), Table 3 designs (Task 3 validation), S1 Task 2 verdicts, S2 published designs, S3 parameters, S4 variants of the calibrated test, S5 Das Exps 3 and 4, S6 the model with offline learning as the null, S7 spread between people, S8 the analysis plans with their commits (read from git).

**Order in `run_all`.** `task4_report` → `hier_check --real` → `hier_pos` → `pooled_starts` → `gain_sizes` → `paper_numbers` → `kit_build` → `plots` → `figs` → `tables` → `check_numbers` → `manuscript` → `audit` → `summarise` (and `kit_validate` after Task 3). The audit fails if a figure or table is older than any results table, so rerun `figs` and `tables` after changing results.

## 15. The manuscript (Task 6: `src/manuscript.py`, `src/check_numbers.py`, `paper/`)

**Source.** `paper/main.src.tex` is the only file edited by hand. A result is never typed: it is a placeholder `<<key|format>>` naming a key of `results/paper_numbers.json`. Formats: `.2f`-style Python formats (`+.1f` shows the sign), `pct`/`pct1` (×100), `ms`/`ms1` (×1000; `+ms` signed), `p` (3 decimals or "< 0.001"), `int`, `str`. Design constants (rest lengths, planned simulation counts, conventional thresholds) are written `\dc{...}`. Figure captions are `<<caption:figname>>` and come from `figures/captions.json` (written by the figure code); Greek letters and symbols are moved into math mode by `caption_tex`. Labels whose digits are names use macros: `\GRfour`, `\DasII`, `\Task{2}`, `\Exps{3}{4}`, `\li{1}`.

**Rendering.** `python -m src.manuscript` fills the placeholders into `paper/main.tex` (never edit it), writes `paper/wordcount.json` and `paper/numbers_used.json`, and builds `paper/main.pdf` with tectonic (`.tools/bin/tectonic`, gitignored, or tectonic on PATH; README explains how to install it). A missing key stops the full run; in smoke mode the PDF is skipped. `--no-pdf` renders only. Tables are `\input` from `paper/tables/` (wrapped in `adjustbox` so wide tables fit) and figures come from `figures/main` and `figures/supp`.

**Number check.** `python -m src.check_numbers` fails if a placeholder names an unknown key or if any bare number remains outside placeholders, `\dc{}`, display equations, single digits in inline math, names, citations and cross-references. It writes `paper/number_check.md`, which lists every hand-typed design constant.

**References.** `paper/references.bib`: every entry has a `% Cited for: ... Checked: ...` comment saying what it is cited for and how that was checked; DOIs were resolved through the Crossref/DataCite APIs (Holm 1979 has no DOI and was checked against its JSTOR record).

**Audit.** `audit_manuscript` checks: placeholders resolve, no bare numbers, the PDF is newer than its source, references and numbers, the length (abstract ≤ 250 words, main text 5,000–7,000 by a rough count), every bib entry annotated and cited, every citation present. Tests: `tests/test_manuscript.py`.

## 16. The decisive-experiment kit (Task 8: `kit/`, `src/kit_build.py`, `src/kit_analysis.py`, `src/kit_simulate.py`, `src/kit_validate.py`)

**Browser task (`kit/task/`).** Static jsPsych 8.4.0 page (CDN files pinned with SRI hashes). `kit.js` has the online sequence scanner (`SequenceScanner`, the twin of `scan_block`), the CSV writer and two plugins: `jsPsychTapBlock` (a block ends at the planned number of correct sequences or at `max_block_s`) and `jsPsychRest`. `experiment.js` builds the timeline from `schedule.js` and URL parameters (`arm`, `participant`, `demo`, `save`, `bar`). Every keydown is logged with `event.timeStamp` on the `performance.now()` clock; events from before a screen started are ignored (otherwise the space bar that starts block 1 is logged in it). Recruitment IDs are stored only as SHA-256 hashes.

**Generated files.** `python -m src.kit_build` writes `kit/task/schedule.js` from `results/task3_selected.json` (the design named in `task3_summary.json`) and renders `docs/preregistration.md` from `docs/preregistration.src.md` with `manuscript.render(..., tex=False)`; the numbers come from `paper_numbers.json`, the analysis defaults (`kit_analysis.DEFAULTS`) and `results/kit_validation_summary.json` (keys `kit.*`). In smoke mode both go under `smoke/`.

**Loading.** `data_preprocess.events_to_sequences` turns any event table (`EVENT_COLS`: participant, condition, block, event, key, t, rest_scheduled) into the standard sequence rows with `scan_block`; `rest_before` is the measured rest. `read_kit_csv` (browser files, task phase only) and `read_onsets_csv` (phone, guitar or MIDI onset logs) build the event table. `apply_qc` is the QC of `preprocess()`, factored out unchanged (processed data byte-identical).

**Analysis (`src/kit_analysis.py`).** `load_sessions` (first session per participant, drops demo and incomplete sessions, anonymous codes K001…) → `score` → per-person series on the arm grid → group mean per arm → `simulate2.test_pairs` (the Task 3 test). Null: pooled `On_RI2_R1` fit to every person (`null_fit`), then `bootstrap4.simulate_null` per arm and the same test; B = 1,000, raised to 4,000 if the Clopper–Pearson interval of p contains 0.05. Interval for G60 and the gain: participant resampling within arms. Parallel chunks with checkpoints under `OUT/ckpt/<data fingerprint>/`. Never writes to `data/` or `results/`.

**Synthetic data.** `kit_simulate.simulate_sessions` writes files in the browser format from a `design3.truth` (person spread, real linear terms and noise, AR(1), outliers, typing errors). `kit_validate` runs the full pipeline on 100 null and 100 50-ms studies of N = 128 (plan 08; the target before the sample size was recomputed) and writes `results/kit_validation.csv` and `_summary.json`. Tests: `tests/test_kit.py` (fixture `tests/fixtures/kit_demo_session.csv` comes from an automated demo run in a browser).

## 17. Analyses added after the first critical review (plan 10, all exploratory)

| Step | Code | Output |
|---|---|---|
| Bootstrap variants (A, D) | `src/boot_variants.py` | `results/review_bootstrap.csv` (one row per variant and data set), `review_bootstrap_draws.csv` |
| Design simulations (B) | `src/design_review.py` | `review_power.csv`, `review_n80.csv`, `review_profiles.csv`, `review_design.json`, `review_design_5s.json` |
| Full standard errors for the older power values | `src/power_errors.py` | `power_full_error.csv` |
| Hierarchical model with person effects that can only slow (C) | `src/hier_sign.py`, `src/hier_sign_report.py` | `review_hier.csv`, `review_hier.json`, `review_hier_check.csv` |
| Predicted signals for recordings | `src/neural_predictors.py` | `review_neural.json` |
| Plain names for the paper | `src/labels.py` | used by `src/figs/` and `src/tables.py` |

- **Checkpoints** are in `results/review_ckpt/` (git-ignored). Every step resumes from them.
- **Names in the results files.** `REC` is the recommended design and `REC5` the version with no rest shorter than 5 s. Family `pgap` means that a rest consolidates recent practice. Kind `benefit` is the world with a restart benefit and no offline learning.
- **Sample sizes** in the paper, the protocol, the preregistration and the kit come from `review_n80.csv` (keys `t10.n80.*`), not from the first validation (`t3.validation.*`).
- **Tests:** `tests/test_review.py` (variants, simulators, orthant probabilities against simulation, no internal names in the manuscript).
- **Not in the paper:** the hierarchical fits (C).

## 18. Analyses added after the second critical review (plan 11, all exploratory)

| Step | Code | Output |
|---|---|---|
| Hybrid model as the null model; signs free; data choices; own spread (A, B, D) | `src/boot_variants.py --plan 11` | `review2_bootstrap.csv`, `review2_lof.csv` (three lack-of-fit tests), `review2_lof_offsets.csv` (mean residuals), `review2_bootstrap_draws.csv` |
| Spread between people in each data set (D) | `src/spread_own.py` | `review2_spread.json` |
| Power with the analysis used on real data (C) | `src/pooled_power.py` | `review2_pooled_power.csv` |
| Single-rest designs again, response scales, why 50 ms, ranks (E to H) | `src/review2_checks.py` | `review2_checks.json`, `review2_single.csv`, `review2_scales.csv` |
| Who was excluded from Das Exp. 1 | `src/exclusions.py` | `review2_exclusions.json` |

- `spread_own` must run before `boot_variants --plan 11`. Checkpoints: `results/review_ckpt/`.
- Model names with the suffix `s` let the RI weight β take either sign, `f` the start-of-block term ω, `fs` both.
- Tests: `tests/test_review2.py`. Numbers for the paper: keys `t11.*`.
