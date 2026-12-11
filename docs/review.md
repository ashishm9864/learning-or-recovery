# Hostile review of the manuscript (Task 7)

Date: 10 Dec 2026. Version reviewed: `paper/main.pdf` built from commit 568e962.

The review below was written by reading the PDF as two critical reviewers:

- **Reviewer 1** is a motor-learning researcher who believes micro-offline gains are rapid consolidation.
- **Reviewer 2** is a statistician.

After each point, **Action** says what was done:

- **Fixed**: the text of `paper/main.src.tex` was changed.
- **Limitation**: the point is now stated under Limitations in the paper.
- **Open**: not fixed. The reason is given, and the point is listed at the end.

Every number in this file comes from a results file. The file is named next to the number.

---

## Reviewer 1: motor-learning expert (micro-consolidation camp)

### Major

**1.1 A gain that is complete within 3 s is not only a restart signature.**
The paper says the Das offline gain is "an instantaneous step", and that this "is what a restart or preplanning effect looks like, not slow consolidation". The Discussion calls it "the signature of a restart effect". But the micro-offline account is itself about a *rapid* process. The first paper is titled "A rapid form of offline consolidation in skill learning" (Bönstrup et al. 2019). A consolidation process that finishes within seconds would also give G10 = G60. So the step cannot tell preplanning from fast consolidation, and the paper uses it as if it can.
**Action: Fixed.** The Results paragraph on the countdown, the third conclusion in the Discussion, the "What the rejection means" paragraph and the "Relation to earlier conclusions" paragraph now say the same thing: the step is what preplanning predicts, and it is also what consolidation finished within seconds would give, so it does not separate the two. The recommendation to manipulate or remove the countdown is kept, because that manipulation would separate them.

**1.2 The "no-offline" model cannot express a lasting start-of-block benefit.**
In the R1 models the preplanning term acts on the first sequence only (k_p = 1, `src/models.py`). The first sequence is never scored. So π affects no scored data and drops out of the fit (`src/models.py`, the parameter count). The only restart term left is warm-up, and its sign is fixed so that it can only make the start of a block *slower* (ω ≥ 0). A real preplanning benefit that lasts two or three sequences therefore has nowhere to go except the offline term. The paper says this in one sentence, but Methods never states k_p or that π drops out. A reader would think the primary pair contains a preplanning term that is active.
**Action: Fixed** (Methods now give k_p = 1 and its consequence). **Limitation** (the rejection of the no-offline model may partly reflect a lasting preplanning benefit). **Open:** refit the primary pair with a restart term that allows a lasting benefit. Task 1 fitted R2 variants (k_p = 2), but they are not in the calibrated test. That needs a new plan and new bootstrap runs.

**1.3 The form of offline learning is an assumption, and the design depends on it.**
Here offline learning closes a fraction of the *remaining skill gap*. Many consolidation accounts describe stabilising what was *just practised*. Under that account the offline gain would grow with the amount of practice in the preceding block, which is also how recovery from RI behaves. The design argument in the paper ("placing long rests early for some people and late for others separates the two processes") relies on the remaining-gap form. Under a practice-based form, the separation would have to come from the time course alone, and the power and sample size could be quite different.
**Action: Limitation** (stated explicitly). **Open:** simulate the recommended design under a practice-based offline model. This needs a new model, a new simulation plan and several hours of compute.

**1.4 Not scoring the first sequence removes the point where micro-offline gains are usually measured.**
Bönstrup et al. measure the gain from the end of one block to the start of the next. Dropping the first sequence of each block removes the start of the block. The paper itself shows that scoring it reverses the model ranking (Fig. S2).
**Action: Limitation** (added). The paper already reports both scoring rules (Fig. S2) and recommends reporting what was done (recommendation 3), so no further change was made.

**1.5 The neural evidence is waved away.**
In "Relation to earlier conclusions", the paper says the original demonstrations could not separate learning from recovery "whatever the neural correlates of the rests". Replay that is linked to the gains (Buch et al. 2021) is a different kind of evidence, and a behavioural model does not test it.
**Action: Fixed** (now "from behaviour alone", with a sentence saying that neural measures are a separate line of evidence that this analysis does not assess). **Limitation** (behaviour only).

**1.6 The last sentence of the abstract is too general.**
"Short-rest experiments cannot show offline consolidation." The argument concerns *behavioural* experiments with a *single* rest length. The Das and Gupta & Rickard experiments also have short rests, and the paper analyses them.
**Action: Fixed** (abstract). The title was chosen by the author and was not changed. **The author should decide whether the title needs the same qualification.**

**1.6b The paper leaves out the direct test of the fatigue account.**
Bönstrup et al. (2020) found that the gains were unchanged when practice periods were shortened, and they took this as evidence against recovery from fatigue. The paper cites that study only for "large crowdsourced samples". The review it cites (Brooks et al. 2026) goes further: it calls the neural evidence "incompatible with alternative interpretations".
**Action: Fixed** (the Introduction now reports the shortened-practice result and how its authors read it). Whether shorter practice should reduce the decrement depends on how fast RI builds up within a block. In our pooled fits the build-up rate *a* ranges from about 0.03 to 0.58 per sequence between fits and often sits at a bound (`results/task1_pooled_fits.csv`). So the paper makes no claim either way about whether that test is decisive.

### Minor

**1.7 G60 in ms is measured after the first block.** That is the largest offline gain in a session, so it is not comparable with gains averaged over a whole session.
**Action:** none needed. The definition is already in the Results ("taken after the first block") and in the Methods.

**1.8 "Fatigue" in 10 s blocks.** Reactive inhibition in blocks this short is not muscular fatigue.
**Action:** none. The paper calls it "fatigue-like" and tests only what it predicts.

**1.9 The 2 s pauses of the recommended design may not work as rests.**
**Action:** already a Limitation.

**1.10 The rehabilitation section is speculative.**
**Action:** none. It already says "Our results do not decide this".

**1.11 The last sentence of the Conclusion overclaims.** "Could decide whether the brain learns during a short rest": any decision would still depend on the model family.
**Action: Fixed** ("could test whether offline learning occurs during short rests").

---

## Reviewer 2: statistician

### Major

**2.1 The calibration depends on a nuisance parameter that was set once.**
The parametric bootstrap gives each simulated person their own learning rate and RI time constant. The spread of these values is the one estimated in Task 2 from Gupta & Rickard 2024 (`t2.calibration.sd_log_eta` 1.12 and `sd_log_tau_r` 0.82, `results/paper_numbers.json`). It was applied to all five data sets, and its uncertainty was not carried into the test. That spread came from individual fits that the paper itself calls unreliable: at least one parameter is at a bound in 99% of 2024 participants. The spread matters a great deal. The pre-planned variant without spread (B = 50) puts the observed likelihood ratio above every null value in all 5 data sets (`t4.boot.*.RI2.nospread.n_exceed` = 0, `results/task4_bootstrap.csv`). That includes ds006502, where the primary test gives p = 0.36 (unadjusted). If the true spread is smaller than assumed, the primary tests are conservative. If it is larger, they are anti-conservative.
**Action: Limitation** (with the no-spread result, read from the new keys `t4.boot.nospread.n_datasets` and `t4.boot.nospread.n_obs_above_all` in `src/paper_numbers.py`). **Open:** estimate the spread separately in each data set, or repeat the test over a range of spreads. Both need a plan and new bootstrap runs.

**2.2 The power simulations use thresholds calculated at the true values.**
In Tasks 2 and 3 the threshold for each simulated study came from null studies simulated at the *true* nuisance values. A real analysis must estimate those values, as the bootstrap of Task 4 does. That adds variance and usually costs power. So N80 = 127 is probably too small, not too large. It is also interpolated between simulated sample sizes, each with its own Monte Carlo error. Power for the recommended design at N = 20, 40, 80 and 160 was 33, 50, 62 and 89% (`results/task3_validation_power.csv`), so the interpolation is between 80 and 160. And power was not always monotone in N: for D4 it was 15, 18, 16 and 29% at the same N values (same file), which points to Monte Carlo error in the thresholds.
**Action: Limitation** (N80 is approximate and probably a lower bound). **Open:** a Monte Carlo interval for N80, and power with estimated thresholds.

**2.3 In G&R 2024 the evidence probably comes from the part of the data that no model fits.**
Fitted to the training blocks of the 2024 group means alone, the hybrid model gives G60 at most 0.012 (`t1.retention.joint_train_only_max_G60_hybrid`). The earlier benchmark found the same thing: κ = 0 fits much worse only once the test after the 300 s rest is added (CLAUDE.md §2, Benchmark 3). Yet the paper's most robust rejection is in G&R 2024. And the paper also shows that no model reproduces the 300 s rest: the two models miss it in opposite directions. A rejection driven by misfit at one point of the schedule shows that the model is wrong. It does not show that offline learning occurred. The paper lists the long-rest misfit as a reason for caution, but it does not connect it to where the G&R 2024 evidence comes from.
**Action: Fixed** ("What the rejection means" now says this, worded with "probably", because the training-only result comes from the group-mean fit, not the pooled fit used in the test). **Limitation** (added). **Open:** run the calibrated test on the training blocks only. This needs a plan addendum and new bootstrap runs.

**2.4 The hierarchical model shares the dynamics across people.**
Only the linear coefficients and the noise level vary between people. The learning rate, the RI time constants and G60 are shared within a data set. The bootstrap shows that between-person variation in exactly these dynamics drives the null distribution (point 2.1). So the credible intervals for G60 probably leave out a real source of uncertainty and are too narrow. Intervals that are too narrow inflate Q and I² (88%), and they also affect the LOO comparison.
**Action: Limitation**, plus a caveat in the heterogeneity paragraph of the Results. **Open:** random effects on the dynamic parameters (a substantial change to `src/hier.py`).

**2.5 "Whatever its sample size" is stronger than the Fisher result.**
Rank 7 of 8 loses one direction, κ against τc. Within the model, the offline gain *at the tested rest length* (G10) is still identified, and power at a fixed rest length rises slowly with N. So the Discussion's sentence, that a single-rest experiment cannot separate offline learning from recovery "whatever its sample size", holds for G60 and for the time course of offline learning. It does not hold for whether there is any offline gain under the assumed forms. There, the separation is weak and rests on assumed shapes.
**Action: Fixed** (Discussion, first conclusion; Introduction, first contribution).

**2.6 The extension to B = 1,000 is optional continuation.**
The extension was run *because* the planned p values were near 0.05. Continuing a test when the result is close is a data-dependent decision, so the extended p values are not exact. The paper labels the extension exploratory but does not say why that matters.
**Action: Fixed** (Methods, bootstrap paragraph) and **Limitation** (the existing sentence was extended).

**2.7 Laplace approximations for a bounded parameter.**
G60 lies in [0, 1]. Three primary fits, including both G&R Hyb·RI2 fits, use a Laplace approximation at the mode. These intervals feed the heterogeneity analysis.
**Action:** none further. This is already a Limitation, and Table S3 compares the Laplace fits with the unconverged sampler runs.

### Minor

**2.8 The explanation of the Task 2 Q1 trend is wrong.** The paper says the wrong BIC choice became rarer with more people "because realistic data contain information that the group-mean benchmark discarded". But Task 2 Q1 is also a group-mean analysis (`analysis_plan/02_simulation_v2.md`, "lowest BIC on group means"). The simpler reason is that the mean of more people is less noisy.
**Action: Fixed.**

**2.9 Spearman 1.00 without a sample size.**
**Action: Fixed** ("over 7 validated designs", from the new key `t3.validation.fim_n_designs`).

**2.10 The response scale.** The noise is Gaussian on the seconds scale. Task 1 found that the model ranking changes with the response scale (Fig. S2), but the main text does not say so.
**Action: Limitation.**

**2.11 The fraction scale of G60 depends on the fitted floor.** The skill gap is measured from y∞, which is extrapolated and differs between data sets of different length. So fractions are not obviously comparable between data sets either.
**Action: Limitation** (added to the heterogeneity sentence).

**2.12 Holm correction over dependent tests.** Holm is valid under any dependence.
**Action:** none needed.

**2.13 One G&R 2022 identifier has two sessions.** These are treated as two participants (161 sessions, 160 identifiers). This affects at most 1 of 157 analysed people.
**Action:** none. The Methods already say that each session was treated as one participant.

**2.14 The heterogeneity Q test uses normal approximations to skewed posteriors** (ds006502: 0.14 [0.01, 0.46]).
**Action:** none. It is already labelled exploratory and descriptive, and τ is also estimated from the full posteriors.

**2.15 The Monte Carlo robustness rule is a convention of this paper.** Holm p at the upper end of the Clopper–Pearson interval is conservative, not a standard test.
**Action:** none. The Methods state the rule exactly.

**2.16 The abstract leaves out that no rejection at B = 200 is robust.** The author's decision makes the B = 200 test the primary result, so this belongs in the abstract.
**Action: Fixed** (abstract and Discussion, using `t4.boot.n_robust`).

**2.17 Clumsy wording in the forecast paragraph** ("about 0.15 s for both … (0.15 s)").
**Action: Fixed.**

---

## Reference recheck (Task 7, step 3)

Method:
- **DOIs and metadata:** all 37 DOIs were resolved again through the Crossref API, or the DataCite API for ds006502 and the two arXiv records. A script compared the title, first author and year in each record with `paper/references.bib`. All matched; the only flag was a Unicode hyphen in Eysenck's title. Holm (1979) has no DOI; its JSTOR record was checked on 10 Dec.
- **Support for each citing sentence:** checked against the abstract, from PubMed for 17 entries and from Crossref for 3 that are not yet in PubMed (Ahmed 2026, Pan 2026, Eysenck 1965).
- **Older and standard papers:** the four pre-1970 papers without an online abstract, and the standard statistics papers, were checked by title and record only.

Each entry's comment in the bib file now records the check.

Six citing sentences were wrong or stronger than the source. All are fixed in `paper/main.src.tex`:

| Entry | Problem | Fix |
|---|---|---|
| gupta2024 | The Discussion said Gupta & Rickard 2022 *and 2024* "concluded that reactive inhibition is sufficient". The 2024 abstract says a **hybrid** model (with offline learning) fitted best. | The 2022 conclusion is now attributed to 2022 alone. The paper now says that our rejection of the no-offline model in G&R 2024 *agrees* with their own hybrid result. The Introduction also gives the hybrid result. |
| eysenck1965 | Cited for reminiscence as "recovery rather than learning". Eysenck's three-factor theory explicitly includes consolidation. | Ammons and Kimble are now cited for recovery, and Eysenck for "later accounts also included consolidation". |
| psurek2026, fricke2026 | Listed as work that "points the same way" (against offline learning). Psurek et al. read their null rTMS result as showing that premotor cortex is not needed for rapid consolidation. Fricke et al. is a measurement critique, and it also reports micro-offline learning as the main driver of later gains. | Both moved to a new sentence: "Some results are harder to place". |
| vanroy2025 | Cited for "the scheduling of rests becomes a lever for training and rehabilitation". The paper reports larger micro-offline gains in Parkinson's disease; it says nothing about rest scheduling. | Now cited only for the Parkinson's finding. |
| rickard2008, pan2015 | "Largely settled" overstates them. Pan & Rickard say the stabilising role of sleep "cannot be conclusively determined". | Now: the debate "turned on the same issue: apparent gains after sleep disappeared once confounds … were controlled". |
| bonstrup2020 | Cited only for sample size. Its main behavioural argument against fatigue was left out. | Added (point 1.6b). |

---

## What is still open (needs new analyses, each with an analysis plan first)

| Point | What to do | Why it was not done now |
|---|---|---|
| 1.2 | Primary pair with a restart term that allows a lasting start-of-block benefit, calibrated like the primary test | New bootstrap runs (hours); a confirmatory change needs a plan |
| 1.3 | Simulate the recommended design under a practice-based offline model | New model and simulation plan |
| 2.1 | Bootstrap with the spread estimated per data set, or a sweep over spreads | New bootstrap runs |
| 2.2 | Power with estimated (not true) null thresholds; Monte Carlo interval for N80 | New simulation runs |
| 2.3 | Calibrated test on training blocks only | New bootstrap runs |
| 2.4 | Random effects on the dynamic parameters in the hierarchical model | Substantial model change |

All six are now stated under Limitations in the paper, so the paper does not claim more than it shows.

## Added 11 Dec: a problem this review missed

Point 2.4 asked whether the hierarchical model's intervals are too narrow. Checking it (plan 09) turned up something worse. The model lets each person's RI weight take either sign, and the average came out negative in all five data sets, so "fatigue" speeds people up and G60 is not the gain left after recovery. For the two G&R data sets the published fit was also not the best solution of the model. Three versions of the model give sizes that differ by a factor of 1.5 to 25 within one data set (`results/gain_sizes.csv`).

Fix: the paper reports all three sizes, says the size cannot be pinned down, and gives no upper bound. The analyses that use those fits (heterogeneity, upper bounds, LOO, predictive checks) are in the Supplement with a warning. The calibrated tests and the design results do not use them.

## Checks on the claims the author must be able to defend

- The required wording is used: a model without offline learning "is rejected in two data sets, but the missing process is not identified". Offline consolidation is not claimed anywhere.
- G60 is never called "well recovered" for realistic people. The idealised r = 0.87 appears only next to the realistic r = 0.28.
- Every sample size comes from simulation (127, 109, 52). The Fisher value (32) is reported only as too optimistic.
- There is no upper bound in the main text. The size of the gain is given three ways and called not pinned down; the per-data-set bounds and the heterogeneity are in the Supplement with a warning (11 Dec).
