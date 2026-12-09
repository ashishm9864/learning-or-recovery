# PLAN.md: concrete changes for Tasks 1–8

Written at the end of Task 0 (9 Dec 2026). Times are wall-clock estimates on this 10-core Mac. "Compute" is background time.

## What Task 0 changed in the plan

- **Smoke mode now exists.** `python -m src.run_all --smoke` takes about 2 min. Every count lives in `config.COUNTS`, so new simulations must add their counts there.
- **The 7 spot-checked numbers reproduce** (`results/task0_spot_check.json`): the 2024 session counts, σ_group, the joint LR of 81.7, the 78% (fresh seeds give 76%, within Monte Carlo error), D4 power of 68%, the Das +212 interval, and 97% at bounds. Gap in the record: the joint 2024 hybrid fit that gives LR 82 sits at **κ = 0.999 and τr = 0.5 s**. That is two bounds at once: RI vanishes completely in every break, and the offline process does all the across-break work. The "LR 82" is a contrast between two degenerate fits, which is one more reason to treat it as dependent on the RI form (W4). Task 1 must show what happens to it under two-timescale RI and restart terms.
- **The literature search found no competing identifiability or design paper.** Gupta & Rickard 2026 and Das et al. 2025 are the closest experimental work. Brooks et al. 2026 (Trends Cogn Sci) is the main opposing review and must be answered in the discussion.
- **Data.** No public data set with within-person varied rests was found. G&R 2026 would provide one, but its data are not at the stated OSF location. Das Exps 3–4 test preplanning directly. **Decisions for the author (stop-and-ask):** (a) e-mail Gupta & Rickard for the 2026 data? (b) add Das Exps 2–4? (c) add OpenNeuro ds006502? Until answered, Tasks 1–4 use the three current data sets.

## Author decisions, 9 Dec 2026 (evening)
1. **First-sequence outlier rule:** sensitivity analysis only (plan 01b); the primary analysis does not change. All three scoring versions are reported.
2. **Data:**
   - Das Exp. 2 added, with recruitment IDs and free text dropped in memory at load time.
   - Das Exps 3–4 added (they hold no identifiers).
   - OpenNeuro ds006502 added: the same 4-1-3-2-4 task with 10 s rests, CC0, under 1 h of work.
   - The author will contact Gupta & Rickard about the 2026 data. We contact no one.
   - Das Exp. 5 (a pre-planning study) exists on OSF but was not requested and was not added.
3. **G60 is the primary estimand everywhere** (the share of the remaining skill gap closed by a 60 s rest). κ and τc are reported only as derived values.
4. **Task 2:**
   - The simulations include a slow fatigue component that takes minutes to recover: two-timescale RI with a slow time constant in minutes. It is a rival explanation for the gain over the 300 s rest.
   - Task 3's design must be able to tell it apart from offline learning.
   - Because the 01b trigger fired, every rival in Tasks 2–3 also carries restart terms.

## Task 1: models (2–3 h work + ≤ 1 h compute)

- `analysis_plan/01_models.md` (commit first).
- `src/models.py`: general kernel with the linear part (y∞, A, β, π, ω), dynamics (η, G60 + shape for κ/τc, a, τr1, ρ for τr2 = ρτr1, φ, λ), exact gradients, and `GModel` with flags (learning type, RI type, restart k). Old kernel untouched.
- `src/refit.py`: group means (2024), individuals (2024, 2022), pooled (all three), with checkpoint files in `results/task1_ckpt/`; ranking stability (scoring × scale × RI form); retention forecasts; bounds table.
- `src/task1_report.py` writes `results/task1_report.md`.
- `tests/test_gmodels.py`.
- The audit gains checks on the Task 1 tables.
- Study guide section "The models".

## Task 2: simulation engine v2 (3 h work + overnight compute)

- `analysis_plan/02_simulations.md`.
- `src/simulate2.py`:
  - cohort simulator: per-person parameters from the Task 1 pooled fits (log-normal around the pooled estimates, with spreads from individual fits shrunk towards the pooled ones by a simple empirical-Bayes factor);
  - AR(1) noise with ρ estimated from residuals (lag-1 ≈ 0.3) and per-person σ;
  - the same QC: post-error and outlier drops simulated at the observed rates; first sequences handled by the restart model.
- Analysis of each simulated study through `src/refit.py` functions: group means and pooled fits.
- Grid:
  - κ × τc × τr × RI × restart = 6 × 3 × 3 × 2 × 2 = 216 cells;
  - power uses the full grid at N ∈ {10, 20, 40, 80, 160, 320};
  - profiles use a subset (κ ∈ {0, 0.15, 0.4}, τc = 30, τr = 50, both RI forms) with 200 data sets per design.
- Cost estimate: a pooled fit with N = 40 takes about 2 s for a 3-model set. With 216 cells × 6 N × 500 reps, that is 650k fits ≈ 36 core-hours, which is too much. **Planned cut:**
  - power uses group-mean analysis for N ≥ 80 (cheap) and pooled fits for N ≤ 40;
  - 500 reps only in the headline cells (κ ∈ {0, 0.15}, D1/D4/D5), 200 elsewhere;
  - total about 8 core-hours, so about 1 h on 10 cores.
  Record the cut in the plan.
- Benchmark 1 ΔBIC distribution over 500 data sets; D1b added to the power table; comparisons at equal total rest and at equal session length; Monte Carlo SE for every percentage (binomial).
- Launch with `nohup`, with a checkpoint per cell, log to `results/logs/`, print the ETA after a pilot.

## Task 3: robust design and audit of published designs (2–3 h)

- `analysis_plan/03_design.md`.
- `src/design2.py`:
  - designs optimised against the Task 1 model family: two-timescale RI and restart terms as rivals;
  - robust (maximin or prior-averaged) T-criterion over the Task 2 grid;
  - schedule constraints realistic for a 30–40 min session.
- Published-design audit (`results/task3_published.csv`): encode the schedules of Bönstrup 2019/2020, Buch 2021, G&R 2022/2024/2026, Das 2025 Exps 1–5, Van Roy 2025 and Fricke 2026 where reported. Compute FIM rank, expected LR against κ = 0, and power at the published N.
- Sample-size curves per design.

## Task 4: hierarchical model, calibrated tests, upper bounds (3–4 h + compute)

- `analysis_plan/04_inference.md`.
- Hierarchical model: per-person log-parameters ~ Normal(μ, Σ diagonal), fitted by Laplace-approximated marginal likelihood or by a stochastic-EM approach in numpy/scipy. No new heavy dependencies unless needed; check whether PyMC or NumPyro can be installed and still meet the reproducibility rules.
- Calibrated test of G60 = 0: a parametric bootstrap under the null (boundary and AR(1) respected), giving the null distribution of the LR, the calibrated p and the calibrated BIC difference.
- Upper bounds: one-sided 95% bounds on G10 and G60 (and in ms at a reference state) per data set, from the profile likelihood and from the bootstrap. Forest plot.
- Sampler or optimiser diagnostics.

## Task 5: figures and tables (2 h)

- One script per figure in `src/figures/`, reading only `results/`.
- Captions from `results/paper_numbers.json`.
- Okabe–Ito palette; check by eye.
- F1 concept, F2 rival worlds, F3 design, F4 published-design audit, F5 human data, F6 forest plot; supplementary figures.

## Task 6: manuscript (3–4 h)

- `paper/main.tex` (if LaTeX is available; otherwise Markdown and pandoc).
- `src/paper_numbers.py` writes `results/paper_numbers.json`; a check script verifies that every number in the text exists there.
- References only from `docs/related_work.md` entries, each re-verified.

## Task 7: hostile review and reproducibility (2–3 h, fresh session)

- `docs/review.md`.
- A clean clone plus full run, with every output compared.
- Pin expected SHA-256 checksums in a committed file (`src/data_checksums.json`) and verify downloads against it, not only against OSF's reported hash.
- Final study guide and plain summary.

## Task 8 (optional): experiment kit

- A jsPsych task with the recommended schedule, an analysis reader, `docs/preregistration.md`, and the guitar/keyboard loader in `src/data_preprocess.py`.
