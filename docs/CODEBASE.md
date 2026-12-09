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

`--smoke` sets `BREAK_SMOKE=1`: every step runs with the small counts in `src/config.py` (`COUNTS`) and writes to `smoke/results`, `smoke/figures`, `smoke/RESULTS_SUMMARY.md`, never to the real outputs. The smoke run of the pre-Task-1 pipeline took about 2 minutes. The test suite always runs on the real results.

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

PASS / FLAG / FAIL checks: no NaN or Inf in results; raw files match the manifest and OSF hashes; at least 3 restarts agree (FLAG); AIC/BIC recomputed; nested models never fit worse; Full-hybrid parameters inside bounds (FLAG); profile intervals contain their estimates; retention forecasts unchanged when test values are replaced by noise; stored retention scores reproducible; figures exist at 300 dpi and are newer than the results.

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
