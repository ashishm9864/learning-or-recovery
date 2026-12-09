# CLAUDE.md: Is the break learning or recovery?

Read this file at the start of every session, then PROGRESS.md, then your task in TASKS.md.

## 1. The project in one paragraph

People practising a finger-tapping sequence are often faster right after a short rest than just before it. These are called "micro-offline gains". Three explanations compete:

- **(a) Learning during the rest.** This is offline consolidation, with size κ and time constant τc.
- **(b) Recovery from reactive inhibition (RI).** RI is a fatigue-like slowing that builds during practice and fades during rest.
- **(c) Restart effects.** These are planning the first movements during the rest, and the warm-up decrement after a pause.

This project does three things:

1. It works out which experiments can and cannot tell these apart (identifiability and optimal design).
2. It tests the models on public human data.
3. It gives a design and sample size for a decisive experiment.

The output is a bioRxiv preprint (Neuroscience) plus a public, reproducible repository, finished by **Fri 11 Dec 2026, 18:00 IST**. The author is a Class 11 student. They must be able to explain every equation, figure and number, so clarity matters as much as rigour.

## 2. Where things stand (9 Dec 2026, from the current results summary)

### Data
- **Gupta & Rickard 2024:** 168 sessions, 166 analysed.
- **Gupta & Rickard 2022:** 161 sessions, 157 analysed.
- **Das et al. 2025, Exp. 1:** 85 sessions, 70 analysed.
- All 93 raw files match the SHA-256 checksums published on OSF.
- The participant counts in the papers disagree with the files:
  - The 2024 text says 148; the files hold 168.
  - The 2022 abstract says 159; the files hold 160 IDs and 161 sessions.

### Benchmark 1: rival worlds
- **Design D1:** 12 blocks × 10 sequences with 10 s rests.
- **Noise:** group-mean noise SD 0.067 s; one-person noise SD 0.216 s.
- Rival models reproduce each other's data within 0–20 ms RMS. That is at most 0.3 × the group noise.
- When the truth is Online + RI, BIC picks "Offline only" in 78% of simulated group data sets.
- The ΔBIC values in the rival-worlds table each come from ONE noisy data set.

### Benchmark 2: identifiability and design
- Everything here was computed at one assumed truth: κ = 0.15, τc = 30 s, τr = 50 s.
- **With fixed rests:**
  - The Fisher information matrix has rank 7 of 8.
  - κ and τc enter as a single number.
- **Power to reject κ = 0:**
  - At group-mean noise: D1 16%, D2 19%, D3 38%, D4 68%, D5 74%.
  - For one person: 23% at most.
  - D1b (same total rest as D4) is missing from the power table.
- **Parameter recovery:**
  - κ itself is recovered poorly even under D4 (r = 0.38).
  - The gain over a 60 s rest is recovered well (r = 0.87).
- **Profile likelihood:**
  - Only 40 simulated data sets per design.
  - The profile is flat towards κ = 1.

### Benchmark 3: human data
- **Group means (2024), model ranking:**
  - Full hybrid has the lowest BIC of the five specified models.
  - Online + two-timescale RI beats it by 63.
  - Hybrid + two-timescale RI is better again by 44.
- **The ranking is fragile:**
  - It flips if the first sequence of each block is scored (Power law then wins).
  - It changes with the response scale.
- **Estimates of κ:**
  - From training alone, the 95% CI for κ is [0, 1].
  - Adding the test after the 300 s rest makes κ = 0 fit much worse (likelihood ratio 82). That result depends on the assumed form of RI.
- **The 300 s rest:** every model underestimates how much people improve over it, by about 0.09–0.29 s depending on group.
- **Individual fits:**
  - Full-hybrid parameters sit at a bound in 97% of fits.
  - Model selection for one person is unreliable.
- **Held-out participants:**
  - Adding κ never reliably improves prediction: 1 of 18 intervals excludes 0, and none survive Holm correction.
  - Removing ONLINE learning does hurt in Das: Full hybrid vs Offline + RI gives +212 [+115, +325] log-likelihood units, Holm p = 0.005.
- **Audit:** 15 checks passed and 6 were flagged. The flags are parameters at bounds and a few fits with fewer than 3 agreeing restarts.

## 3. Known weaknesses (what the next 48 hours must fix)

| ID | Weakness | Task |
|---|---|---|
| W1 | No restart term (preplanning boost, warm-up decrement). The choice to score or drop first sequences flips the model ranking. | 1 |
| W2 | κ sits at a bound in most fits. Reparameterise offline learning by quantities that can be identified (the gain over a 10 s rest and over a 60 s rest). | 1 |
| W3 | The simulations are too idealised and too few. See the list after this table. | 2 |
| W4 | Two-timescale RI fits the human data best, but it is not a rival in the design benchmark. D4/D5 were optimised against one-timescale RI only. | 1, 3 |
| W5 | The evidence is not calibrated. κ = 0 lies on a boundary and residuals are autocorrelated, so BIC and likelihood ratios overstate the evidence. | 4 |
| W6 | There is no hierarchical model. | 4 |
| W7 | The results show only "absence of evidence". There is no upper bound on how large offline gains could be. | 4 |
| W8 | There is no audit of published designs and no sample-size curve. | 2, 3 |
| W9 | The figures are preliminary, the paper is not written, and there is no study guide for the author. | 5–7 |

W3 in detail:
- There is only one assumed truth.
- The noise is i.i.d., but real residuals have lag-1 autocorrelation of about 0.3.
- "Group-mean noise" is used instead of simulated cohorts of N different people.
- There are only 40 profile data sets per design.
- Benchmark 1 ΔBIC comes from a single data set.

## 4. Rules

### Scientific integrity
- **Do not edit results by hand.** Never edit files in `results/` or the generated summaries. Every number in the paper must come from a results file through code. Write `results/paper_numbers.json` and have the manuscript read from it.
- **Plan before confirmatory analyses.** Before any new confirmatory analysis, write `analysis_plan/NN_<name>.md` and commit it, then run. The plan states:
  - the question;
  - the model set;
  - the test and its threshold;
  - what result would change the conclusion.
- **Label exploratory work.** Anything chosen after seeing results is called exploratory in the paper. Two things are already exploratory: the two-timescale RI model and the held-out-participant test.
- **Report everything.** Report every analysis that was run, including unflattering ones. Never drop a model, data set, participant or scoring rule because it weakens the story. If a result contradicts the headline, change the headline.
- **Calibrate by simulation.** Where textbook theory is doubtful (boundaries, autocorrelation, small N), calibrate tests by simulation.
- **Be honest about novelty.** Gupta & Rickard (2024) already reported poor recovery of their offline parameter and called for state-space models and discriminating designs. Say so plainly. This project extends that point and does not discover it.

### Reproducibility and compute
- **Reproducibility basics.**
  - Use fixed seeds and save package versions.
  - One command (`python -m src.run_all` or `make all`) reproduces everything.
  - `--smoke` reproduces everything in under 10 minutes.
- **Long runs.**
  - Time a small pilot first and print an estimated finish time.
  - Parallelise over all cores.
  - Checkpoint so that a crash or restart resumes where it stopped.
  - Log to `results/logs/`.
  - Launch anything longer than about 20 minutes as a background process (for example `nohup … &`) so it survives the end of the session. The next session checks the logs.
- **Time limits.** Keep any one job under about 3 hours. If the full plan does not fit, cut the grid sensibly and record what was cut and why.
- **Tests.** Add pytest tests for:
  - every new likelihood;
  - every simulator (simulate, then fit, recovers the truth in easy cases);
  - Fisher information (analytic or autodiff, checked against finite differences).
- **Commits.** Commit after every milestone with a clear message.
- **Effort.** Do not spend more than about 20% of a task on refactoring.

### Data
- Never commit raw data. Download scripts must verify SHA-256 checksums.
- Drop identifying columns (recruitment IDs, free-text answers) at load time, in memory. Never write them to disk.

### Writing
- Use plain, exact English. Avoid hype words ("novel", "groundbreaking", "first") unless they are checked and necessary.
- Verify every reference before it enters `paper/references.bib`:
  - the DOI resolves;
  - title, first author and year match;
  - the paper says what we cite it for.
- Add a comment to each bib entry saying how it was checked. Never invent a reference.
- Include an AI-use statement: code and analyses were developed with Claude (Anthropic) under the author's direction, and the author checked the results and approved the text. AI is not listed as an author.

### Handoff between sessions
- **Start of a session:** read CLAUDE.md, PROGRESS.md and the task.
- **End of a session:** append to PROGRESS.md:
  - date and time;
  - the task;
  - what changed;
  - key numbers, with file paths;
  - open problems;
  - the exact next step.
- Keep `docs/STUDY_GUIDE.md` up to date in simple language for the author. It covers every model, equation, figure and result, plus likely judge questions with answers.

### When to stop and ask the author
- A choice that changes the science, such as:
  - dropping a data set;
  - changing the primary outcome;
  - changing exclusion rules.
- Anything that needs an account or money, or that involves contacting people.
- A result that overturns the headline.

## 5. Definition of done (Fri 11 Dec, 12:00 IST)

- **Reproducibility:**
  - All analyses rerun from a clean clone with one command.
  - The audit passes, with every flag explained.
- **Figures and tables:**
  - 6 main figures and the supplementary figures.
  - All tables generated by code.
- **Manuscript:**
  - A PDF with about 5,000–7,000 words of main text.
  - Every number traceable to a results file.
  - Every reference verified.
  - Exploratory analyses labelled.
  - Honest limitations.
- **Documents for the author:**
  - `docs/STUDY_GUIDE.md`.
  - `docs/PLAIN_SUMMARY.md` (one page, no jargon).
- **Public repository, ready to open:**
  - README, licence and environment file.
  - A data download script.
  - No raw data.
