# TASKS.md: 48-hour plan (Wed 9 Dec 13:00 IST to Fri 11 Dec 13:00 IST)

## How to start every session

Paste this into a NEW Claude Code session and change N:

> Read CLAUDE.md, PROGRESS.md and Task N in TASKS.md. Write your plan for Task N into PROGRESS.md. Then carry it out without waiting for my approval, except in the stop-and-ask cases in CLAUDE.md §4. Work until every acceptance check for Task N passes or you hit a real blocker. Commit after each milestone. Finish by updating PROGRESS.md and docs/STUDY_GUIDE.md.

If a session runs out of context or stops early, start a new session with the same prompt. PROGRESS.md carries the state over.

## Schedule (IST)

| When | Task | Notes |
|---|---|---|
| Wed 13:00–15:00 | Task 0: orientation, literature, data scan | |
| Wed 15:00–19:30 | Task 1: model upgrade + refit | |
| Wed 20:00 → overnight | Task 2: simulation engine v2 + big runs | Start the long runs in the background before you sleep. Keep the laptop plugged in and awake. |
| Thu 08:00–11:30 | Task 3: robust design + audit of published designs | First check the Task 2 logs. |
| Thu 12:00–16:00 | Task 4: hierarchical inference, calibrated tests, upper bounds | Can overlap with Task 3's validation runs if you use a separate git worktree. |
| Thu 16:00–19:00 | Task 5: figures and tables | |
| Thu 20:00–Fri 01:00 | Task 6: manuscript | |
| Fri 08:00–11:00 | Task 7: hostile review + reproducibility + study guide | Use a FRESH session. |
| Fri 11:00–13:00 | YOU | Read the paper end to end. Make the GitHub repo public and get a Zenodo DOI. Submit to bioRxiv. |
| Only if time remains | Task 8: experiment kit | Optional. |

---

## Task 0: Orientation, literature and data check (about 1–1.5 h)

**Goal:** know the codebase exactly, confirm the research gap is still open, and look for more human data.

1. **Map the code.**
   - Read `src/`, `results/` and the tests.
   - Run the smoke pipeline and the test suite.
   - Write `docs/CODEBASE.md` covering:
     - every model: the equations as actually implemented, the parameters and their bounds;
     - the likelihood and noise model;
     - the scoring and exclusion rules;
     - the design-optimisation code;
     - for each simulation: where its count and runtime are set.
2. **Spot-check the summary.** Recompute 5 numbers from the current summary from scratch. Report any that don't match.
3. **Literature check.** Use PubMed, bioRxiv and the web. Search for 2025–2026 work on micro-offline gains together with identifiability, model recovery, optimal or adaptive design, or reactive inhibition. Write `docs/related_work.md`, verifying every entry:
   - Bönstrup et al. 2019 (Curr Biol);
   - Buch et al. 2021 (Cell Rep);
   - Gupta & Rickard 2022 (npj Sci Learn), 2024 (Sci Rep) and 2026 (Sci Rep);
   - Das et al. 2025 (PNAS);
   - Fricke et al. 2026 (J Neurosci);
   - Ahmed et al. 2026 (J Neurophysiol);
   - Brooks et al. 2026 (Trends Cogn Sci);
   - the classic literature on reminiscence and warm-up decrement after massed practice.

   Flag anything that overlaps with our contribution.
4. **Data scan.** Check whether each of these is publicly available, under what licence, and in what format:
   - Gupta & Rickard 2026 (OSF);
   - Das et al. 2025, Exps 2–5;
   - Bönstrup 2019/2020;
   - Buch 2021;
   - Fricke 2026;
   - any other micro-offline data set with varied rest lengths or a no-break control.

   Write `docs/data_candidates.md` saying what each would add.
5. **Plan.** Write `PLAN.md`: the concrete code changes for Tasks 1–8, with time estimates, adjusted to what you found.

**Acceptance:**
- `CODEBASE.md`, `related_work.md` (every reference verified), `data_candidates.md` and `PLAN.md` are committed.
- The tests pass.

---

## Task 1: Model upgrade: restart effects, identifiable parameters, two-timescale RI (about 2–3 h)

**Goal:** fix W1, W2 and the main-model part of W4, then refit all the human data.

1. **Plan first.** Write and commit `analysis_plan/01_models.md`: the model set, the primary comparison, the primary scoring rule and the response scale.
2. **Restart effects.** Add two terms, nested so that each can be switched off:
   - (a) a preplanning boost on the first k sequences after any pause (k = 1 by default; k = 2 as a sensitivity check);
   - (b) a warm-up decrement that fades over the first few sequences after a pause.
3. **Reparameterise offline learning.** Use G10 and G60: the skill gain caused by a 10 s rest and by a 60 s rest. Pick one unit and document it. Derive κ and τc from these. Check whether this removes most of the fits that sit at a bound. If it doesn't, report that.
4. **Make two-timescale RI a main model.** Use a fast τr1 and a slow τr2, with an ordering constraint (τr1 < τr2).
5. **Main model family:**
   - {Online, Offline, Hybrid} × {RI, two-timescale RI} × {restart on, restart off};
   - Power law and exponential curve as descriptive baselines;
   - keep the old five models for continuity.
6. **Ranking stability.** Score the first sequences again, now that they are modelled. Test whether the ranking stays the same across:
   - first sequences scored vs not;
   - time, log time and keys per second;
   - RI form.
7. **Refit everything.**
   - Fit group means, individuals, and pooled fits with a per-person start, asymptote and RI weight, for all three data sets.
   - Rerun the forecast for the test after the 300 s rest. Which term, if any, removes the roughly 0.2 s underprediction?
8. **Tests.** For every new model, simulate data and fit it, and check the truth is recovered in easy settings.

**Acceptance:**
- Results files and `results/task1_report.md` exist. The report contains a ranking-stability table and a retention-bias table.
- The audit has been rerun.
- STUDY_GUIDE has a section "The models".

---

## Task 2: Simulation engine v2 and big runs (about 3 h, mostly compute; run overnight)

**Goal:** fix W3, and test whether the identifiability findings survive realistic conditions.

1. **Plan first.** Write and commit `analysis_plan/02_simulations.md`.
2. **Realistic cohorts.**
   - Simulate each participant separately.
   - Draw their parameters from the population distribution estimated in Task 1 (shrunk per-person fits).
   - Use AR(1) residual noise, with the autocorrelation ρ (about 0.3) and the per-person SD estimated from the data.
   - Apply the same error, exclusion and scoring rules as the real pipeline.
   - Analyse each simulated study exactly as a real one would be analysed: group means, pooled fits, and (after Task 4) the hierarchical model.
   - Report results as a function of N people, not as "group-mean noise".
3. **Grid of true values:**
   - κ ∈ {0, 0.05, 0.10, 0.15, 0.25, 0.40};
   - τc ∈ {5, 30, 120} s;
   - τr ∈ {20, 50, 150} s;
   - RI ∈ {one-timescale, two-timescale};
   - restart effects on or off.

   Use the full grid for power. Use a sensible subset for the expensive profile-likelihood runs.
4. **Run many more simulations.** Report Monte Carlo error for every percentage.
   - Model recovery: at least 500 simulated studies per cell, and at least 1000 for the headline cells.
   - Profile likelihood: at least 200 data sets per design (it was 40).
   - Benchmark 1 ΔBIC: a distribution over at least 500 data sets (it was 1).
   - Parameter recovery: at least 500 data sets per design.
5. **Check the headline holds up.** Does "BIC picks Offline only when the truth has no offline learning" (78%) survive realistic cohorts and AR(1) noise? Does it get better or worse as N grows?
6. **Make comparisons fair.**
   - Add D1b to the power table.
   - Compare designs at equal total rest and at equal session length.
7. **Sample-size curves.**
   - Compute power to detect a 60 s offline gain of 25, 50 and 100 ms.
   - Do this for N ∈ {10, 20, 40, 80, 160, 320} and every design.
   - Calibrate the threshold so that false positives are 5%.

**Acceptance:**
- `results/task2_report.md` exists, with:
  - recovery matrices, with their Monte Carlo error;
  - power curves;
  - a plain statement of which earlier findings held, which weakened and which failed.

---

## Task 3: Robust design and audit of published experiments (about 2–3 h)

**Goal:** fix W4 (design part) and W8. This is the constructive core of the paper.

1. **Plan first.** Write and commit `analysis_plan/03_design.md`.
2. **Re-optimise the schedules.**
   - Optimise against the hardest rival: Online + two-timescale RI, with restart effects. Slow fatigue can mimic consolidation.
   - Design variables:
     - rest lengths and block lengths;
     - post-training probe times, for example 30 s, 2 min and 5 min;
     - optionally a 24 h retest, flagged because it adds sleep effects;
     - counterbalanced order across participants (Latin square).
   - Objectives:
     - (a) separating Online + two-timescale RI from Hybrid + two-timescale RI (expected likelihood ratio, T-optimal);
     - (b) the precision of G60.
   - Make the design robust over a prior on the parameters, checking both the average case and the worst case.
   - Constraints: the session lasts at most 30 min, and the shortest rest is 2 s.
   - Check that 2 s "rests" behave differently from no rest at all.
3. **Validate the designs.** Validate the top 3 designs with the Task 2 engine (realistic cohorts), not only with Fisher information.
4. **Audit published designs.**
   - Rebuild, from their Methods sections, the designs of:
     - Bönstrup 2019;
     - Buch 2021;
     - Gupta & Rickard 2022 and 2024;
     - Das 2025, Exps 1 and 2;
     - any others found in Task 0.
   - For each design report:
     - the Fisher rank;
     - power to detect G60 = 50 ms at the study's actual N;
     - the model-recovery rate;
     - what it could and could not conclude.
   - Produce one table and one figure.
5. **Write the protocol.** Write `docs/recommended_protocol.md`, ready to turn into a pre-registration. It contains:
   - the schedule and counterbalancing;
   - the primary outcome (G60, not κ);
   - N for 80% power;
   - the analysis plan.

**Acceptance:**
- `results/task3_report.md`, the recommended protocol and the audit table are committed.

---

## Task 4: Inference a statistician will trust, plus more people (about 3 h)

**Goal:** fix W5, W6 and W7, and add data.

1. **Plan first.** Write and commit `analysis_plan/04_inference.md`.
2. **More people.**
   - Add any compatible public data found in Task 0, especially Das Exp 2 and Gupta & Rickard 2026.
   - Download them only if the authors posted them publicly.
   - Drop recruitment IDs and free-text columns in memory at load time, and never save them.
3. **Hierarchical model** (NumPyro or PyMC, on CPU).
   - Structure:
     - per-person start, asymptote and RI weight;
     - population-level dynamics;
     - AR(1) residuals.
   - Priors: state them and justify them, and run a prior predictive check.
   - Fit the 3–4 key models for each data set.
   - Report R-hat, ESS and divergences.
   - If NUTS is too slow, fall back to SVI or a Laplace approximation and say so.
4. **Model comparison.**
   - Use leave-one-participant-out predictive performance: PSIS-LOO with Pareto-k checks, or exact refits where k is bad.
   - Run posterior predictive checks, including the 300 s retention test and the slowing within blocks.
5. **Calibrated tests.**
   - Use a parametric bootstrap of the likelihood ratio for G60 = 0.
   - Simulate under the null with realistic cohorts, so that the boundary problem and autocorrelation are accounted for.
6. **The positive result.**
   - Give one-sided 95% upper bounds, in ms, on G10 and G60 for each data set, and combined across data sets (hierarchically if possible).
   - Add an equivalence statement: which sizes of offline gain can be ruled out, and which cannot.
7. **Das control group.**
   - Use the No-Breaks group in Das as a built-in control in a joint fit.
   - Compare the model's prediction for the post-training tests with the group difference actually observed.

**Acceptance:**
- `results/task4_report.md` exists, containing:
  - a forest plot of G60 across data sets;
  - the sampler diagnostics;
  - the upper-bound table.

---

## Task 5: Figures and tables (about 2 h)

**Main figures.**

- **Format:**
  - Vector PDF plus a 300-dpi PNG.
  - Colour-blind-safe palette.
  - One script per figure.
  - Captions use numbers read from results files.
- **F1, concept:** the three processes; example curves; why a single rest length merges κ and τc.
- **F2, rival worlds:**
  - curves of rival models mimicking each other;
  - ΔBIC distributions;
  - recovery matrices for a standard design vs an optimised one.
- **F3, design:**
  - power vs N for each design;
  - the recommended schedule drawn as a timeline;
  - profile likelihoods.
- **F4:** the audit of published designs.
- **F5, human data:**
  - fits for each group, including the 300 s retention test;
  - model comparison with uncertainty.
- **F6, how big can offline gains be?** A forest plot of G10 and G60, with upper bounds, across data sets.

**Supplementary figures.** Every sensitivity analysis, the diagnostics, and the scoring and scale checks.

**Acceptance:**
- All figures regenerate with one command.
- Every figure has been checked by eye for overlapping text, units and labels.

---

## Task 6: Write the manuscript (about 3–4 h)

- **Format:**
  - LaTeX if available, otherwise Markdown converted with pandoc.
  - Single column, line numbers, 11 pt.
  - Figures embedded.
  - Every number read from `results/paper_numbers.json`.
- **Structure:**
  - **Title.**
  - **Abstract:** 250 words at most.
  - **Introduction:**
    - the micro-offline debate;
    - the classic reminiscence and warm-up literature;
    - the gap Gupta & Rickard (2024) named;
    - our contributions, as 3–4 sentences.
  - **Results:**
    - 3.1 fixed rests cannot separate learning from recovery;
    - 3.2 what published designs could and could not conclude;
    - 3.3 designs that can, with sample size;
    - 3.4 what the human data sets show: online learning is needed, and how big offline gains could be;
    - 3.5 the long-rest improvement that no model explains.
  - **Discussion:**
    - what can and cannot be concluded;
    - recommendations for experimenters;
    - relevance to scheduling rest in rehabilitation;
    - limitations.
  - **Methods:**
    - full model equations;
    - fitting;
    - simulation;
    - design optimisation;
    - statistics.
  - **Data and code availability:** GitHub and a Zenodo DOI (placeholder for now).
  - **Ethics:** this is a secondary analysis of public, de-identified data.
  - **AI-use statement.**
  - **Acknowledgements and references.**
  - **Supplementary information.**
- **Length and labelling:**
  - The main text is 5,000–7,000 words.
  - Every claim matches a number.
  - Every exploratory analysis is labelled as exploratory.
- **Working title** (change it if the results change): "Learning or recovery? Why short-rest experiments cannot separate offline consolidation from reactive inhibition, and how to design one that can".

**Acceptance:**
- `paper/main.pdf` builds.
- A script checks that every number in the text exists in `paper_numbers.json`.

---

## Task 7: Hostile review, reproducibility, author ownership (about 2–3 h; use a FRESH session)

1. **Hostile review.**
   - Act as two reviewers:
     - a motor-learning expert from the micro-consolidation camp;
     - a statistician.
   - Write `docs/review.md` with major and minor issues.
   - Fix everything that can be fixed in about an hour, and list the rest under limitations.
2. **Reproducibility.**
   - Make a clean clone and run the full pipeline.
   - Compare every output with the committed results, and fix any drift.
3. **References.** Check every reference again: DOI, title, year, and whether it supports the claim.
4. **Final study guide** (`docs/STUDY_GUIDE.md`).
   - A plain-language explanation of every part of the project.
   - 5 derivations the author should do by hand:
     - why κ and τc merge when there is only one rest length;
     - what a rank-deficient Fisher matrix means;
     - why BIC favours smaller models;
     - what held-out prediction tests;
     - what an upper bound on an effect means.
   - 30 likely judge questions with short answers.
5. **Plain summary.** Write `docs/PLAIN_SUMMARY.md`: one page, no jargon.

**Acceptance:**
- The review is addressed and reproducibility is confirmed.
- The study guide and plain summary are complete.

---

## Task 8 (optional, only after Tasks 0–7): the decisive-experiment kit

- A browser task (jsPsych) that:
  - runs the recommended schedule with counterbalanced order;
  - logs every keypress;
  - comes with an analysis script that reads its output.
- `docs/preregistration.md`, in the OSF template format.
- The guitar or keyboard loader described in "Next steps" of the results summary.
- Do NOT put new human data in the preprint. Data from the author alone counts only as a software check.
