# Study guide

This guide is for the author. It explains every model, equation, figure and result in plain language, and lists questions a judge or reviewer might ask, with answers. It grows with each task. Numbers quoted here come from files in `results/`; the file is named next to each number so you can check it.

Contents:
1. The question in one page
2. The data
3. The models (Task 1)
4. Task 1 results (4.10: the new data sets)
5. Task 2: simulations
6. Task 3: designing a decisive experiment
7. Task 4: calibrated tests, hierarchical model and upper bounds
8. The figures
9. Likely questions and answers
10. The paper (Task 6)
11. The hostile review (Task 7)
12. Five derivations to do by hand
13. Thirty likely judge questions

---

## 1. The question in one page

People practise typing a short finger sequence (for example 4-1-3-2-4) as fast and accurately as they can, in short blocks with rests between them. Right after a rest they are often faster than just before it. This jump is called a **micro-offline gain**.

There are three explanations:
- **(a) Learning during the rest** ("offline consolidation"). The brain keeps improving the skill while the hands rest.
- **(b) Recovery from reactive inhibition (RI).** Typing builds up a temporary slowing, a bit like fatigue. Rest lets it fade, so you are faster again, but nothing new was learned.
- **(c) Restart effects.** During a rest you can plan the first movements (which makes the first sequence fast), and after a pause you may need a few sequences to get back into rhythm ("warm-up decrement", which makes the first sequences slow).

All three predict a jump after a rest. This project asks which experiments can tell them apart, tests the models on public data, and designs a decisive experiment.

---

## 2. The data

| Data set | People analysed | Design |
|---|---|---|
| Gupta & Rickard 2024 | 166 | Four groups: short (S) or long (M) blocks, with 10 s or 30 s rests (S10, S30, M10, M30). After training: a 300 s rest, then a test. |
| Gupta & Rickard 2022 | 157 | Same structure, from an earlier study. |
| Das et al. 2025, Exp. 1 | 70 | Training with 10 s rests ("Breaks") or without rests ("NoBreaks"), with 5-minute washouts and 20 s tests. |
| Das et al. 2025, Exp. 2 (added 9 Dec) | 346 | The same design as Exp. 1, run online. |
| Das et al. 2025, Exps 3 and 4 (added 9 Dec) | 18–24 per group | 10 trials of 10 s cued typing with 10 s rests. "Repeating" groups type one sequence again and again; "Nonrepeating" groups get a new sequence every trial, so there is no single sequence to consolidate. In Exp. 3 the next sequence is shown during the rest, so people can plan it; in Exp. 4 it is hidden (XXXXX). |
| OpenNeuro ds006502 (added 9 Dec) | 30 | 36 trials of 10 s typing (4-1-3-2-4) with 10 s rests; from the NIH lab that first described micro-offline gains. |

**Privacy (Das Exp. 2).** These files contain Prolific recruitment IDs, in the file names, the sheet names and some columns, plus free-text answers.
- The download script saves each file under a random-looking code made from its OSF file number, so the original file names never reach our disk.
- The loader reads only 4 named columns (block name, key times, the typed sequence, the group). Nothing else is ever loaded into memory.
- So no ID and no free text can reach any processed file or result.
- Exps 3–4 and ds006502 contain no identifiers. We checked.

**Why add data after seeing results?** The author decided to add them (9 Dec). For each new data set, the analysis plan (`analysis_plan/01c_new_das_data.md`) was committed before any model was fitted to it.

Words used throughout:
- A **sequence** is one complete typing of the 5-key pattern. Our measurement y is the time it took, in seconds.
- A **block** is a stretch of typing between two rests. Position j = 1 is the first sequence of a block.
- **Scoring rule.** In the source papers, the first sequence of each block is not used ("not scored") because its time includes the reaction to the start signal. We keep that as the main rule and repeat everything with first sequences scored.
- **Training** is everything before the 300 s rest. The **test** is everything after it.

---

## 3. The models (Task 1)

### 3.1 The big picture

Every model says that the time for sequence k is

  **y_k = y∞ + A·U_k + β·I_k + π·P_k + ω·W_k + noise**

Read it as a sum of five parts:

| Part | Meaning | Sign |
|---|---|---|
| y∞ | The best possible time (the "floor") | ≥ 0 |
| A·U_k | Time lost because the skill is not yet perfect. U is the **remaining skill gap**: 1 at the start, falling towards 0 with learning. A is the gap in seconds at the start. | A ≥ 0 |
| β·I_k | Time lost to **reactive inhibition** I (temporary slowing from typing). β is its cost in seconds when I is at its maximum of 1. | β ≥ 0 |
| π·P_k | **Preplanning**: P_k = 1 for the first k_p sequences of each block, 0 otherwise. π can be negative (planning during the rest makes them faster) or positive (the reaction to the start signal makes them slower). | any sign |
| ω·W_k | **Warm-up decrement**: W_k = exp(−(j−1)/λ) at position j. It is 1 at the start of a block and fades with each sequence. λ says how many sequences it takes to fade. | ω ≥ 0 |

"Noise" is random variation: Gaussian with standard deviation σ.

The five numbers y∞, A, β, π, ω enter the formula as plain multipliers. For any choice of the other parameters, the best values of these five can be found exactly by weighted least squares, with the sign rules in the table. This trick is called **variable projection**: the computer only has to search over the remaining "dynamic" parameters, which makes fitting fast and reliable.

### 3.2 Skill: online and offline learning

The skill gap U changes in two ways.

**Online learning (during typing).** After every sequence typed,

  U ← (1 − η)·U

so each sequence closes a fraction η of the remaining gap. With η = 0.01, each sequence closes 1% of what is left.

**Offline learning (during a rest of D seconds).**

  U ← U·(1 − G(D)),  with G(D) = κ·(1 − e^(−D/τc))

G(D) is the fraction of the remaining gap closed by the rest:
- κ is the largest possible gain from a very long rest (between 0 and 0.999);
- τc is the time constant in seconds: how quickly the gain builds up during the rest.

**The identifiability problem.** If an experiment only ever uses rests of one length, say 10 s, the data only show the single number G(10). Many pairs (κ, τc) give the same G(10): a large κ with slow build-up, or a small κ with fast build-up. These pairs form a **ridge**, so κ and τc cannot be estimated separately. That is why, in earlier fits, κ often sat at the edge of its allowed range.

**The fix (reparameterisation).** We search instead over:
- **G60** = G(60 s): the fraction of the remaining skill gap closed by a 60 s rest. **Unit: a fraction of the remaining gap, reported in percent.** G60 = 0.15 means a 60 s rest closes 15% of the remaining gap.
- **s**, a "shape" number between 0 and 1. s = 0 means the gain is instantaneous (any rest gives the full G60). s = 1 means the slowest build-up allowed. In between, log τc moves evenly between 0.5 s and the largest τc allowed.

From (G60, s) we compute κ and τc, and from those any G(D): G10, G300, and so on. To turn a gain into milliseconds: gain in ms = G × (remaining gap A·U at the end of training) × 1000.

Why this helps: when the data contain only one rest length, the gain at that length is pinned down even though the shape is not. The old (κ, τc) coordinates hid this; the new ones show which part is known (G at the trained rest length) and which is not (the shape s).

**G60 is the number we report (decision of 9 Dec 2026).** Everywhere in the project, "how big is offline learning?" is answered with G60, in percent of the remaining gap, and in milliseconds where the remaining gap is known. κ and τc appear only as values worked out from (G60, s). They are never a headline number, because the data cannot pin them down.

### 3.3 Reactive inhibition: one or two timescales

**Building up.** After every sequence typed, RI moves a fraction a of the way towards its maximum of 1:

  I ← I + a·(1 − I)   ("saturating accrual")

**Fading during a rest of D seconds:**

  I ← I·e^(−D/τr)

τr is the recovery time constant. After a rest of τr seconds about 63% of the inhibition has gone; after 3τr about 95%.

**Two timescales (RI2).** There may be a fast part that clears in a few seconds and a slow part that needs minutes. We keep two copies, I1 and I2, that build up the same way but fade with different time constants: τr1 for the fast part, τr2 for the slow part. The total is

  I = (1 − φ)·I1 + φ·I2

φ is the share of the slow part. To keep "fast" and "slow" from swapping places, we write τr2 = ρ·τr1 with ρ ≥ 1.5, so τr1 < τr2 always.

**Linear accrual (sensitivity check).** Instead of saturating, RI grows by the same amount after every sequence (I ← I + 1). Models with this form have "lin" in their name.

### 3.4 Restart effects

These are what happens at the start of every block, including the first block of the session.

- **Preplanning (π on the first k_p sequences).** k_p = 1 is the main version; k_p = 2 is a sensitivity check. When the first sequence of a block is not scored, k_p = 1 has no effect on the likelihood, and π is not counted as a parameter.
- **Warm-up decrement (ω, λ).** Extra time ω at position 1, fading as exp(−(j−1)/λ). With λ = 1.5, it falls to 51% at position 2 and 26% at position 3.

### 3.5 The model family and their names

| Part of the name | Meaning |
|---|---|
| `On` | Online learning only (G60 = 0) |
| `Off` | Offline learning only (η = 0) |
| `Hyb` | Both ("hybrid") |
| `RI1` / `RI2` | One / two RI timescales, saturating accrual |
| `RI1lin` / `RI2lin` | Same with linear accrual |
| `R0` | No restart terms |
| `R1` / `R2` | Restart terms with preplanning on the first 1 / 2 sequences |
| `Exp` | Exponential learning curve: online learning, no RI, ignores rests |
| `Pow` | Power-law learning curve U = (k+1)^(−α): ignores rests |

The 12 main models are {On, Off, Hyb} × {RI1, RI2} × {R0, R1}. There are also the baselines (Pow_R0, Pow_R1, Exp_R0, Exp_R1), linear-accrual versions (On/Hyb × RI1lin/RI2lin, with R1), and k_p = 2 versions (On_RI2_R2, Hyb_RI2_R2): 22 models in total.

The five old models are the same as some new ones, in old coordinates:
- M_Full = Hyb_RI1_R0;
- M_OnlineRI = On_RI1_R0;
- M_OfflineWithRI = Off_RI1_R0;
- M_Descriptive = Pow_R0;
- M_OfflineOnly = offline learning with no RI and no restart.

Equivalent models give the same best likelihood; this is checked by tests and by the audit.

**Nested models.** A model is "nested" in a bigger one if switching off a term in the bigger one gives the smaller one. For example, On_RI2_R1 is Hyb_RI2_R1 with G60 = 0. A bigger model can never fit worse than a model nested in it, and the fitting code makes sure of that by starting the bigger model at the smaller model's best fit.

### 3.6 How the models are fitted and compared

- **Likelihood.** For given parameters, the model predicts each y. The likelihood measures how probable the observed data are under the model, assuming Gaussian noise. We maximise it with a gradient-based search (L-BFGS-B) from many starting points ("multi-start"). The gradient is computed exactly. A fit is trusted more when at least 3 starting points reach the same best value.
- **Group means, individuals, pooled.**
  - Group means: average the 2024 participants at each block and position, then fit one curve per group, or all four groups together sharing the dynamics ("joint").
  - Individuals: one fit per person.
  - Pooled: all people of a data set share the dynamic parameters but each person has their own y∞, A, β, π, ω. Each person's noise level is estimated without any model, from how much successive sequences in the same block differ, and used as a weight.
- **AIC and BIC** reward good fit and penalise extra parameters:
  - BIC = 2·NLL + k·ln(n), where NLL is the negative log-likelihood, k the number of parameters and n the number of observations;
  - lower is better;
  - a BIC difference of 10 or more is conventionally "strong".

  We count only parameters that actually affect the scored data. When only one rest length is scored, the shape s is not counted, because it has no effect.
- **Why our BIC numbers are "uncalibrated".** BIC assumes that the parameter can move freely on both sides of the value being tested. But "no offline learning" means G60 = 0, which is at the edge of the allowed range (gains cannot be negative). Also, successive residuals are correlated (lag-1 autocorrelation about 0.3), while BIC assumes independent noise. Both make BIC overstate the evidence. Task 4 calibrates the test by simulation.

---

## 4. Task 1 results

All numbers are from `results/task1_report.md` (section numbers in brackets) and the CSV files next to it. BIC differences are **uncalibrated** (see 3.6).

**4.1 The new code reproduces the old models.** The old Full hybrid fitted to the 2024 group means has NLL −950.550 with the old code and −950.550 with the new code (§1). Equivalent models agree in all pooled fits and in 119 of 120 group pairs; in the one exception (an Offline + RI fit) the old code found a better optimum by 0.45 NLL units. In individual fits the two codes sometimes stop at different local optima (38 of 1,292 pairs differ by more than 0.01). This shows that one person's data often have several equally good-looking solutions.

**4.2 The planned main comparison favours offline learning, but it is not stable (§2, §3).** The planned test compares the richest online model (On_RI2_R1) with the same model plus offline learning (Hyb_RI2_R1), in pooled fits.

With the main scoring rule and the time scale, ΔBIC(online − hybrid) is:

| Data set | ΔBIC(On − Hyb) | Verdict |
|---|---|---|
| G&R 2024 | +136 | offline favoured |
| G&R 2022 | +242 | offline favoured |
| Das | +79 | offline favoured |

But the verdict changes with the analysis choices:
- **G&R 2024:** −7 on log time and −10 on keys per second (inconclusive), and −19 with first sequences scored on the time scale.
- **G&R 2022:** keeps the same sign in all six variants.
- **Das:** inconclusive on keys per second (−0.6 with first sequences not scored, +7 with them scored). In every variant the best model is a plain power-law or exponential curve. In the main variant the models with RI actually fit the data better (Online + RI has NLL 654 against 750 for the power law), but every one of them loses by at least 308 BIC points. The reason is that RI adds one coefficient per person, about 70 extra parameters, and BIC charges for each. So in Das the online-versus-hybrid comparison is between two models that BIC ranks below a plain curve.
- **The best model** differs between variants in every data set.

By the rule written in the plan, the ranking is **fragile**: no conclusion about offline learning should rest on which model has the lowest BIC.

**4.3 Why scoring first sequences matters so much (§3b).** First sequences include the reaction to the start signal and sometimes long pauses. The slowest first sequence in the 2024 data took 318.7 s. About 1.8% of first sequences are more than 3 times the person's median, against 0.06% of later sequences (`results/task1_first_sequence_times.csv`). On the time scale a handful of such values dominate the fit. On the keys-per-second scale they shrink to near zero, which is why the keys-per-second results look different. Whether to remove extreme first sequences is a change of exclusion rule, so the author decided it (9 Dec): see 4.3b.

**4.3b First sequences scored with the outlier rule (§3c; a sensitivity analysis decided after seeing the data).**

The author chose to apply the same 4-MAD rule used for all other sequences to first sequences. The rule compares each first sequence with the median of the later sequences in its block. First sequences are normally slower than those, so the rule removes about half of them: 51% (2024), 52% (2022) and 28% (Das). It is therefore not a mild filter for a few extreme values. It keeps the faster first sequences and so shrinks any warm-up effect.

With the rule:
- **On the time scale the sign flip disappears.** G&R 2024 pooled ΔBIC(On − Hyb) is +164, against −19 without the rule; the 2024 group means give +15.5, against −7. So the earlier flip was caused by a few extreme first sequences.
- **Log time and keys per second stay inconclusive for G&R 2024** (−0.6 and +0.5). The ranking is still fragile.
- **Restart terms now clearly help in G&R:** +458 for 2024 pooled on the time scale and +2,010 for 2022. They do not help in Das. As the plan says in advance, this means every rival in the Task 3 design must include restart terms.
- **The 300 s rest is still underpredicted.** The joint group forecast error is +0.13 s, against +0.15 s without scoring first sequences.

All numbers are in `results/task1_three_versions.csv` and `results/paper_numbers.json` (keys `t1b.*`).

**4.4 Restart terms (§4).**
- **First sequences not scored:** the restart terms do not help.
  - In the 2024 group means they change BIC by −33 to +5.
  - In every pooled fit they make BIC worse, by 255 (Das) to 1,662 (2024), because each person gets their own warm-up size ω and BIC charges for each one.
- **First sequences scored:**
  - they help a lot in the 2024 group means (+450 to +505);
  - they help even more in the 2022 pooled fits (about +18,000), because they capture how slow the first sequence is;
  - in the 2024 pooled fits they make BIC worse (by about 1,100–1,300). A likely reason is the few extreme first sequences (up to 318.7 s), which no restart term can fit;
  - in Das the result depends on the model (−484 to +85).
- **Single people (§6):** with first sequences scored, restart terms improve BIC by 10 or more for 83% (2024) and 91% (2022) of people. With first sequences not scored, they do so for about 1%. So restart effects are real and large, but they show up almost entirely in the first sequence of a block.
- **Preplanning over 2 sequences instead of 1** beats preplanning over 1 by 10 or more BIC points in 2 of 8 fits, both with first sequences scored.

**4.5 Two-timescale RI (§5, §6).**
- In the pooled fits of both Gupta & Rickard data sets, the best model in the main variant is Hyb_RI2_R0: hybrid learning, two RI timescales, no restart terms.
- The two timescales come out as a fast one at the lower bound (0.5 s: fully recovered in any rest) and a slow one of about 3 minutes for 2024 (τr2 = 176 s) and 6 minutes for 2022 (361 s) (`results/task1_pooled_fits.csv`).
- When only the training blocks are fitted (the group forecasts in 4.7), the slow component is switched off (φ = 0) in every fit.
- For single people, two timescales help in only 1–2% of cases.

This model is exploratory (it was suggested by an earlier fit).

**4.6 Individuals (§6).**
- In single-person fits (main scoring rule), offline learning is favoured for only 1% (2024) and 4% (2022) of people. It is disfavoured for 39% and 27%.
- The most common best models are the simplest ones: Online + RI (34–39% of people) and the exponential curve (24–30%).

**4.7 The 300 s rest is still unexplained (§7).**
- The models are fitted to training only and then asked to predict the test. In the joint group forecast every model predicts a first test block that is about **0.15 s slower** than what people actually did, averaged over the four groups (`results/task1_retention_bias.csv`). The figure is 0.20 s over all test blocks.
- Simply assuming "no change since the end of training" gives almost the same error (+0.14 s). The models predict hardly any extra improvement from a 300 s rest.
- Adding two-timescale RI, restart terms or offline learning changes the mean error by less than 0.001 s (§7b). **No term removes the underprediction.**
- Why: in the training-only fits, RI recovers within half a second (τr1 at its 0.5 s lower bound), the slow RI component is switched off, and the hybrid models' offline gain is tiny (G60 ≤ 0.012). So no model expects a 300 s rest to do anything that a 10–30 s rest does not already do. Training alone does not contain the information needed to forecast the long rest.
- Fits to a single group are worse still. Models that fit the training data about equally well (within 10 BIC) forecast anything from 1 s too fast to 0.25 s too slow (§7c). One group's training data cannot pin down what happens after a long rest.

**4.8 Parameters at bounds (§8).**
- The new coordinates did **not** reduce the share of fits with a parameter at a bound. In 2024 single-person fits it is 97% for the old Full hybrid and 97% for the same model in new coordinates.
- What they do show: where the shape sits at a bound, the gain G60 is strictly inside its range in 97–100% of fits. The data say how big the gain is at the trained rest length, but not how it builds up over time.
- Breakdown for the 2024 hybrid single-person fits:
  - G60 = 0 (no offline gain) in 31%;
  - shape at a bound in 46%;
  - η at its floor (no online learning) in 42%;
  - an RI parameter at a bound in 74%.

**4.9 How big would offline learning be? (§9).** Pooled Hyb_RI2_R1 fits, point estimates only (intervals come in Task 4):

| Data set | G60 | Gain at end of training | How it builds up |
|---|---|---|---|
| G&R 2024 | 12% of the remaining gap | about 3 ms per 60 s rest | builds up over about 40 s |
| G&R 2022 | 6% | about 3 ms | builds up over about 8 s |
| Das | 16% | about 60 ms | instantaneous (s = 0): the same gain after a 3 s countdown as after a 10 s rest |

For G&R the millisecond gains are small because little skill gap is left by the end of training.

The Das pattern, a full "offline" gain after even a 3 s pause, is what a restart or pause effect would look like, not slow consolidation. This is an interpretation, not a test.

**4.10 The new data sets (plan 01c; report §11–12).**

*Das Exp. 2 (346 people), first sequences not scored, time scale:*
- The planned comparison ΔBIC(On − Hyb) is +1208, so the hybrid model fits much better than online learning alone. On the other scales it is +856 (log time) and +337 (keys per second).
- The single best model is "Offline only" (time scale) or a descriptive curve (other scales).
- Read this with care. BIC is not calibrated yet, and with 346 people even a tiny misfit gives a huge BIC difference. Benchmark 1 also showed that BIC leans towards offline learning in fixed-rest designs. Task 2 checks this by simulation.
- The forecast of the test after the 300 s rest is much better than in Exp. 1: an error of +0.04 s instead of +0.19 s.

*ds006502 (30 people):*
- ΔBIC(On − Hyb) is +150 on the time scale.
- It is −13 on keys per second, so the answer depends on the scale again.
- With one rest length, only G10 (25% of the remaining gap closed by a 10 s rest) is identified. G60 could be anywhere from 25% to 83%.

*Das Exps 3–4 (part B):*
- **Restart terms:** they made BIC worse in 11 of 12 fits. The exception is Exp. 4 Repeating with first sequences scored (+292).
- **A warning sign:** in Exp. 3 Nonrepeating (a new sequence every trial, so nothing sequence-specific can be consolidated), the offline term still "wins" by 26 BIC when first sequences are scored. A model term called "offline learning" can absorb something that is not offline learning. In Exp. 4 Nonrepeating it loses (−12).
- **The planned preplanning test (B2) did not work.** It compared π, the first-sequence offset, between Exp. 3 and Exp. 4 (p = 0.08). The two first-position terms π and ω cannot be told apart per person: their correlation is −1.00 in Exp. 4 Nonrepeating. We say so openly.
- **What we did instead (exploratory, because it was chosen after seeing the data):** a model-free measure, how much slower the first sequence of a trial is than the rest of that trial.
  - When the next sequence was hidden during the rest (Exp. 4), the first sequence was relatively slower by about 11% (log ratio +0.108).
  - The difference holds in the Nonrepeating groups (p = 0.001) and the Repeating groups (p = 0.006).
  - This fits the idea that people plan the first sequence during the rest when they can see it. It is evidence for restart effect (c).

---

## 5. Task 2: simulations (run 9–10 Dec)

**Why.** The earlier simulations were too tidy:
- one "average person" with clean noise;
- one data set per comparison;
- only 40 profiles.

Task 2 simulates whole studies that look like the real ones:
- **N different people.** Each gets learning numbers drawn from the spread measured in the 2024 data. That spread was corrected for the part caused just by estimation noise, the "empirical-Bayes" step.
- **Noise that is correlated from one sequence to the next.** The lag-1 correlation is 0.42 within a block, as in the real residuals.
- **The same cleaning as the real data.** About 9.5% of sequences are dropped at random (errors). 3.7% are made very slow (outliers), then removed by the same 4-MAD rule. First sequences are not scored.

**The new rival: slow fatigue.** Two-timescale RI has a fast part and a slow part that takes minutes to recover (180 s, as fitted to the 2024 data). Without any learning, slow fatigue makes people faster after a long rest. That could explain the gain after the 300 s rest that no model predicted (§4.7). Task 2 asks how often an analysis that ignores slow fatigue misreads it as offline learning, and whether any design can tell the two apart.

**What is measured.** Every percentage comes with its Monte Carlo error (± one SE).
- **Q1.** Does BIC still pick an offline model when the truth has none (the old 78% result)?
- **Q2.** How well is G60 recovered?
- **Q3.** Power to detect offline learning by design and N. The threshold is set by simulation so that false alarms are exactly 5%.
- **Q4.** The slow-fatigue question above.
- **Q5.** Designs compared fairly, at the same total rest or the same session length.

**The gain in milliseconds.** We use the gain from a 60 s rest after the first block: G60 × A × U₁ × 1000. Early in practice there is still a lot to learn, so this is where offline gains could be large. It is also the same in every design.
- 25 ms needs G60 ≈ 0.035; 50 ms needs about 0.07; 100 ms needs about 0.14.
- The 2024 fits give G60 = 0.12–0.17, about 85–120 ms.

**The results (finished 10 Dec; `results/task2_report.md`).** We checked each earlier finding against a rule written down before the runs.
- **Q1, weakened.** With realistic people, BIC picks some offline model in 21.6% (± 1.3%) of simulated studies when there is no offline learning, not 78% as in Benchmark 1. Still far too often for comfort, but the old number came from the tidy "average person" simulation.
- **Q2, weakened.** How well G60 is recovered under D4 with 40 people and slow fatigue in the truth: correlation r = 0.28, not 0.87. The old number came from one assumed truth and no differences between people.
- **Q3, not held as stated.** The calibrated power at N = 40 (slow-fatigue truth): D5 34%, D4 29%, D2 19%, D3 18%, D1 10%. The long-rest designs still beat D1, but D2 and D3 are not different.
- **Q4, slow fatigue is a real rival.** When people have slow fatigue but no offline learning, an analysis that only knows fast fatigue (one-timescale RI) says "offline learning" up to 36% of the time (D3, uncalibrated test), against the nominal 5%. Adding the slow component to the analysis brings this down, and calibrating the threshold by simulation fixes it.
- **The main claim stands.** No fixed-rest design (D1 or D1b) gets above 16% calibrated power at N = 40. With only one rest length, the data cannot separate learning during the rest from recovery during the rest.
- **Fair comparisons.** At the same total rest (300 s) or the same session length, D4 and D5 reach 71–74% power with 160 people under slow fatigue; D1b and D1L stay at about 7%. So it is *where* the rests are, not how much rest, that matters.
- **What was cut.** The two-timescale truth was run for 26 of 96 parameter cells (the cut was decided before any ran; plan 02, addendum 2). All 26 finished. So two-timescale results cover τr = 50 s with restart on for every κ and τc, plus the nuisance cells at κ = 0 and at the headline cell.

---

## 6. Task 3: designing a decisive experiment

**The idea.** A good experiment makes the rival explanations predict *different* data. We search for a schedule of practice blocks and rests that does this, under a 30-minute session limit (at 1.5 s per sequence) and rests of at least 2 s. The plan is `analysis_plan/03_design.md`.

**Two scores for a design** (computed from the models' predicted means, without noise):
- **N80_FIM.** Fit the no-offline model (On_RI2_R1) as closely as possible to data made by the offline model (Hyb_RI2_R1). The leftover misfit, measured in units of the noise, is λ, the "noncentrality" for one person. 80% power needs λ × N ≈ 6.18, so N80_FIM = 6.18 / λ. A design where the rival can copy the offline model almost exactly has a tiny λ and an enormous N80.
- **SD(G60).** How precisely one person's data could pin down G60, from the Fisher information (the curvature of the likelihood). Divide by √N for N people.

**Robust, not lucky.** We do not know the true time constants. So each design is scored at 32 different plausible "truths" (a Sobol sample around the 2024 fit), and we rank designs by the *worst* of the 32 (the worst case), not the average.

**The search.**
1. A library of about 350 candidate designs (fixed rests, alternating short/long, three long rests early or late, balanced "menus" of rest lengths, probe blocks, and multi-arm versions).
2. The 3 best are improved one rest at a time ("coordinate exchange").
3. The best few are checked with the full Task 2 simulator: realistic people, correlated noise, missing data and the calibrated test. This step is the **validation**. Only power in this step counts for the recommendation.

**Why several arms?** In a single schedule, "learning during rest" and "recovery from fatigue during rest" both make people faster after long rests. If some people get the long rests early and others late (a crossover or Latin square), the two explanations predict different patterns across the groups, which helps tell them apart.

**Audit of published designs.** We rebuild the schedules of 7 published experiments and ask what power each had, at its own N, to detect a 50 ms offline gain.

**Why fixed rests cannot work.** If every rest is 10 s, the gain from "learning in 10 s" and from "recovering in 10 s" are two numbers that only ever appear added together. No amount of data separates them. This is the rank deficiency found in Benchmark 2.

The results are in `results/task3_report.md`, and the protocol for the decisive experiment is `docs/recommended_protocol.md` (both generated by code).

**The results (finished 10 Dec).**
- **Recommended design:** `refined<latin4|menu|L5|P200>`. That is 40 blocks of 5 sequences, with rests chosen from a "menu" of 2, 10, 30, 60 and 120 s, in 4 arms that put the long rests in different places (a Latin square). It takes about 30 minutes.
- **How many people?** With realistic simulated people and the calibrated test, it has 44% power at N = 40 for a 50 ms gain, and needs about **143 people for 80% power** (95% interval: 120 to more than 160; 112 in the "2024 world" truth). For a 100 ms gain, about 51 people. (The first, smaller validation gave 127, 109 and 52. The new numbers use 2,000 + 1,000 simulated studies instead of a few hundred, so they replace the old ones; section 11b.)
- **The old designs fail.** In the same simulation, D1 (10 s rests) stays at about 5% power even with 160 people. That is the false-alarm rate, so it means "no power at all". D4 reaches only 32%.
- **Fisher shortcut vs simulation.** The quick Fisher-information score ranked the 7 validated designs in exactly the same order as the slow, realistic simulation (rank correlation 1.00). But its sample sizes were far too optimistic: 32 people predicted against 143 simulated for the recommended design. So we use the shortcut only to *choose* designs, and every sample size comes from simulation. (A bug in the first version of the report made it look as if the two rankings disagreed; it compared names that never matched. Fixed on 10 Dec.)
- **Several arms help.** The best single-schedule design needs N80_FIM ≈ 201 in the worst case; the best counterbalanced one about 101.
- **Audit of 7 published studies.** None had more than 26% power to detect a 50 ms gain over 60 s at its own sample size. The three studies with only 10 s rests (Bönstrup 2019, Buch 2021, Dash 2025) cannot separate G60 at all, and BIC wrongly picks an offline model about half the time when there is no offline learning.
- **What was cut.** The three secondary candidates (all except the recommended design and the reference designs D1, D1L, D4) were not run at N = 160, to fit the time limit (plan 03, addendum 2). For them we only know that N80 is above 80.
- **What the design can and cannot test.** See section 11b: it tests learning that closes part of the whole remaining gap, and its sample size depends strongly on how much people differ.

---

## 7. Task 4: calibrated tests, a hierarchical model and upper bounds

The plan is `analysis_plan/04_inference.md`. Its dated addendum records every change made while running it.

**7.1 Calibrated tests (the parametric bootstrap).** The usual likelihood-ratio test assumes a textbook situation. Ours is not textbook:
- the effect is tested at a boundary (G60 cannot be negative);
- the noise is correlated;
- people differ from each other.

So we *simulate* the null hypothesis instead:
1. Fit the model without offline learning to the real data.
2. Make 200 fake data sets from that fit. Each fake person is a real person resampled, with their own schedule and missing data, their own speed, slightly different learning and fatigue rates, and correlated noise.
3. Analyse every fake data set exactly like the real one.

The p-value is the share of fake data sets with a likelihood ratio at least as large as the real one. If the real LR is far larger than anything the no-offline world produces, there is structure that the no-offline model cannot explain.

**7.2 The hierarchical model.** Instead of fitting each person separately (where parameters hit their bounds), everyone shares the learning and fatigue dynamics. Each person has their own:
- start speed, asymptote, fatigue weight and warm-up size, drawn from a population distribution (random effects);
- noise level.

These person-level numbers are "integrated out" with exact algebra (for the linear ones) and numerical integration (for the noise level). The sampler (NUTS, a form of Hamiltonian Monte Carlo) then only has to explore about 25 population numbers.
- **A bug we found and fixed.** The first version integrated over each person's noise level with 12 fixed points. Each person's data pin their noise level down very tightly, so 12 fixed points missed the peak. That gave errors of up to 4 log-likelihood units per person and fake "modes" that split the sampler's chains. The fix centres the integration points on each person (adaptive Gauss–Hermite quadrature). It is checked against a 4,001-point grid to better than 0.002 units.

**7.3 Leave-one-person-out comparison (LOO).** For each model: how well does it predict a whole new person it has not seen? PSIS-LOO estimates this from one fit. Where the estimate is unreliable (Pareto-k > 0.7), the model is refitted without that person.

**7.4 Upper bounds (planned, now in the Supplement only; see 7.6).** If we cannot prove offline learning exists, we can still say how big it could be. The 95% upper bound is the value that the posterior puts 95% of its weight below. Bounds are given per data set and combined across data sets in two ways:
- a common effect, the same in every data set;
- random effects, where each data set has its own effect drawn from a population.

**7.5 The Das control group.** Das Exps 1–2 had a No-Breaks group. Each model predicts how different the two groups should be after the 5-minute rests. A model whose prediction misses the observed difference fails this check.

Results: `results/task4_report.md` (generated by code). Table 2 in `paper/tables/` collects the main numbers, with the Monte Carlo upper limits of the p-values. Table S3 lists the 3 fits that used the Laplace fallback.

**The results (finished 10 Dec).**
- **Calibrated tests: the primary result.** The planned test (200 simulated data sets each) gives Holm p < 0.05 in 3 of 5 data sets: Das Exp. 2 (0.025), G&R 2024 (0.040) and G&R 2022 (0.045); not Das Exp. 1 (0.14) or ds006502 (0.36).
  - *Monte Carlo error.* A p-value from 200 simulations is itself uncertain. For each p we compute a 95% interval (Clopper–Pearson) and apply the Holm correction to its upper end. At 200 simulations, none of the three stays below 0.05 at that upper end (0.091, 0.110 and 0.107, in the same order). So the planned result is "3 of 5 below 0.05, but not securely".
  - *Precision check (exploratory).* Afterwards we ran 1,000 simulations in all five data sets. This was decided after seeing the first results, so it is exploratory. Then Das Exp. 2 (0.005; upper end 0.018) and G&R 2024 (0.008; upper end 0.022) stay below 0.05 even at the upper end, and G&R 2022 rises to 0.099: its planned rejection came from the small number of simulations.
  - *Does it depend on our choices?* We changed one modelling choice at a time (Table S6). Das Exp. 2 is rejected in all 9 analyses. G&R 2024 is rejected in 6 of 10: not on the log-time or speed scale, and not when the start of a block may be faster as well as slower. So only the Das Exp. 2 rejection is *stable*.
  - *What it means:* in two data sets the real data are very unusual for a world without offline learning, *as our no-offline model describes that world*. That is evidence that something is missing from the no-offline model. Offline learning is one candidate. A fatigue or restart process that our model gets wrong is another. The test cannot say which.
- **The hierarchical fits.** Of the 10 NUTS fits of the main pair, 4 passed the checks at once, 3 after a longer retry, and 3 failed twice (G&R 2022 both models, G&R 2024 hybrid). Those 3 use the planned Laplace approximation, which is less trustworthy. A check (exploratory) compares the Laplace answer with the unconverged NUTS answer: for G&R 2022 they disagree a lot on the 10 s gain (25 vs 69 ms). The one-timescale pair used the faster SVI method, as planned.
- **Predicting new people (LOO).** No decisive result. Adding offline learning clearly helps only in Das Exp. 2 (+75 ± 32). In the G&R data sets and ds006502 the LOO estimate is unreliable (many people with Pareto-k > 0.7, and Laplace fits cannot be refitted), so we do not draw conclusions from them.
- **How big is the gain over 60 s (G60)? We cannot say.** Three versions of the model give different answers. Section 7.6 explains why; learn that section well, because it is the newest and most likely to be asked about.
- **Do the data sets agree?** The planned hierarchical fits said no (I² = 88%, τ = 0.15 on the fraction scale, almost all from Das Exp. 2). These fits have the problem described in 7.6, so this comparison is in the Supplement with a warning and is no longer a result of the paper.
- **Why might the gains differ? (discussion, not tested).** With 5 data sets we cannot test a reason, only list candidates. The answer also depends on the scale:
  - *on the fraction scale* only Das Exp. 2 stands out (0.62 against 0.14–0.35);
  - *in ms* both Das studies are larger than the G&R studies, partly because Das participants are slower.

  Candidates:
  - *block type:* G&R 2024 ended each block after a fixed number of sequences; the others ended blocks after a fixed time. G&R 2022 (fixed time) and G&R 2024 (fixed number) give similar gains, so block type alone does not explain the spread.
  - *lab vs online:* Das Exp. 2 is the only study known to have run online (Das Exp. 1 and ds006502 were in the lab; G&R did not say). It is also the fraction-scale outlier. One online study cannot separate "online" from everything else about it.
  - *countdown and preplanning:* both Das studies had a 3 s countdown before each test (not before the training blocks), during which people can plan the first movements. In the Task 1 pooled fits of both Das experiments the offline step is instantaneous: the gain after a 3 s countdown equals the gain after a 10 s rest (G10 = G60: 16.4% and 16.4% in Exp. 1, 25.5% and 25.8% in Exp. 2). That is what a restart or preplanning effect predicts. But a consolidation process that is finished within seconds would look the same, and the micro-offline camp says consolidation is *rapid*, so this alone does not separate the two (Task 7 review, point 1.1). It does argue against a gain that builds up slowly. (The pooled fits are the ones behind the tests, so this result does not have the problem of 7.6.)
- **No upper bound.** The first draft gave a combined 95% bound of 91 ms, then bounds per data set. Because the size depends on the version of the model (7.6), the paper no longer gives any bound in the main text.
- **Do the models produce realistic fake data (PPC)?** Not fully. (Hierarchical fits again, so now in the Supplement.) In G&R 2024, the online model predicts people too fast after the 300 s rest (1.065 s against the observed 1.124 s) and the hybrid predicts them too slow (1.171 s). So *neither* model gets the long rest right. The main text makes the same point with fits that do not have the problem of 7.6: fitted to training only, every model predicts the test too slow; fitted to everything, both predict the first test block too fast (by 85 and 90 ms, in all 4 groups of G&R 2024). No single setting describes both. In Das Exp. 2 both models predict that people speed up within a block when in fact they do not.
- **The Das control group** does not separate the models: both predict the Breaks − No-Breaks difference about equally well (both miss Das Exp. 2 test 1).

**7.6 Why the paper gives no size for the gain (found 11 Dec, exploratory).**

*The problem in one sentence.* In the planned hierarchical model, "fatigue" was allowed to make people *faster*, and in all five data sets that is what the fit used it for.

*How it happened.* Each person has a fatigue weight β. The predicted time is (skill part) + β × (inhibition). Inhibition goes up while you type and down while you rest.
- If β is **positive**, you get slower as a block goes on and faster after a rest. That is what "reactive inhibition" means.
- If β is **negative**, you get faster as a block goes on and slower after a rest. That is not fatigue at all.

The fits behind the calibrated tests force β ≥ 0 for every person. The hierarchical model let β be anything, because that makes the algebra easy (a normal distribution). Plan 04 said so, but nobody asked what would happen. What happened: the average β came out negative in all five data sets (probability 1.00). Then the offline term has to do two jobs: produce the real gain, *and* cancel the fake slowing after each rest. So G60 from those fits is not "the gain left after recovery".

*A second problem.* For the two G&R data sets the published fit was not even the best fit of that model. Starting the search from more places found better ones (by 37 and 184 log units). Think of hill-climbing in fog: start in the wrong valley and you stop on a small hill.

*What the three versions say (gain over a 60 s rest, ms):*

| Data set | Fits behind the tests | Hierarchical, fatigue can only slow people on average | Hierarchical as planned |
|---|---|---|---|
| G&R 2024 | 91 [36, 194] | 49 [38, 63] | 54 [28, 94] |
| G&R 2022 | 54 [34, 113] | 64 [55, 76] | 84 [54, 122] |
| Das Exp. 1 | 190 [83, 323] | 288 [199, 402] | 244 [128, 344] |
| Das Exp. 2 | 279 [222, 313] | 304 [263, 350] | 144 [117, 177] |
| ds006502 | 582 [138, 1,593] | 90 [18, 322] | 23 [1, 130] |

Numbers: `results/gain_sizes.csv`. Within one data set the three differ by a factor of 1.5 to 25. So we report all three and say that the size cannot be pinned down.

*Why not just pick the middle column?* Because it is not clean either. When the average β is not allowed below zero, it goes almost *to* zero in most data sets. Then the model has hardly any fatigue left, and "learning or fatigue?" is no longer a real comparison.

*What is NOT affected:*
- the calibrated tests (they use β ≥ 0; a heavier search with 40 starts gave exactly the same likelihood ratios in all five data sets);
- the design results: the rank-7-of-8 result, the 143 people, the audit of published designs;
- the 3-second-countdown result in the Das data.

*What moved to the Supplement with a warning:* the comparison of sizes between data sets (τ, I²), the upper bounds, the LOO comparison and the predictive checks.

*What we did not finish.* Plan 09 was to simulate data from the planned hierarchical model and refit them, 600 times. It was stopped after 92, because the result would only describe a model we no longer interpret.

*A fourth version, not finished.* After the second review we built the version that makes most sense: fatigue and warm-up can only slow **each** person (`src/hier_sign.py`). We stopped the run on 14 Dec, before looking at any size, because it needed many more hours. Only the two G&R data sets were done (Table S8): about 50 ms for 2022 and 55 ms for 2024. The 2024 fit narrowly failed its quality check. We also never ran the test that shows whether the method finds a known gain. So we do not use these sizes. If asked, say: "It was not finished, the paper says so, and no conclusion depends on it."

**In one sentence (the author's wording of 10 Dec, updated 11 Dec).** A model without offline learning is rejected in two data sets, but the missing process is not identified (it could be offline learning, slow fatigue or restart effects), and its size cannot be pinned down. We do not claim offline consolidation.

**The headline stays on design** (author's decision, 10 Dec): short-rest experiments cannot separate offline consolidation from fatigue recovery, and the paper gives a design that can test one form of it. G60, the gain over a 60 s rest, is the better-defined quantity to estimate, but it is *not* well recovered in realistic simulations (r = 0.28 under D4 with 40 people), and detecting a 50 ms gain needs about 143 people under the recommended design. All sample sizes come from simulation; the Fisher-information shortcut predicted 32, which is far too optimistic.

---

## 8. The figures (Task 5)

All figures are drawn by code: one script per figure in `src/figs/`, and `python -m src.figs` draws them all. Main figures go to `figures/main/`, supplementary ones to `figures/supp/`, each as a PDF (for the paper) and a 300-dpi PNG. Every caption is stored in `figures/captions.json` with the numbers it quotes, read from the results files, so the caption and the figure cannot disagree.

**Colours.** We use the Okabe–Ito palette, which people with the common kinds of colour blindness can still tell apart. A computer check confirmed this for our order of colours. Every line also has its own dash pattern or marker, so the figures work in black and white too. A colour always means the same thing within a figure (for example, vermillion is always the model with offline learning in Figures 5 and 6).

**Figure 1 (concept).** Panel a shows the three processes in an invented session: the skill gap shrinking with practice (online learning, plus a step at each rest from offline learning), inhibition building up within a block and fading in the rest, and the restart effects at the start of each block. Panel b shows that each process alone makes people faster after a rest, so "faster after the rest" cannot tell them apart. Panel c is the identifiability point: three very different offline-learning curves (fast, medium, slow) all give the same gain after 10 s. A study with only 10 s rests measures that one number, G10, and cannot tell how big the gain would be after a longer rest.

**Figure 2 (rival worlds).** Panel a: we simulate a world with NO offline learning and fit two models that have offline learning but no online learning. They copy the curve to within about 10–15 ms, which is smaller than the noise in a group of 40 people. Panel b: in 1,000 simulated studies per world, how strongly BIC prefers the true model. Most bars sit inside ±10, which means "can't tell". Panels c and d are "confusion matrices": rows are the true world, columns the model BIC picked. With the standard design (c) many rows put most of their weight in the wrong column; with an optimised design (d) the diagonal is stronger but the two-timescale worlds are still confused.

**Figure 3 (design).** Panel a: power (the chance of detecting a 50 ms offline gain) against the number of people. The fixed-rest designs (D1, D1b) stay near 5% even with 320 people, and the Task 2 optimised designs reach about 50% at 320. The recommended design (orange-red stars) reaches 80% at around 140 people (exact number in the caption). Be careful: the recommended design uses a 30 min session with 200 sequences, while the Task 2 designs are 4–13 min; the legend shows each length. Panel b: the number of people needed for 80% power for gains of 25, 50 and 100 ms (arrows = not reached). Panel c: the recommended schedule as a timeline (orange-red = practice, grey = rests), in four orders (arms) for counterbalancing. Panel d: profile likelihoods, on a log axis. A curve above the cut-off means that value of G60 is ruled out. The dotted line is the textbook cut-off (3.84). The dashed line (5.7) is the cut-off that really gives 95% intervals for the recommended design with 40 people: with 3.84, only 86% of the intervals contained the truth. With D1 (10 s rests) the curve stays flat near 0, so nothing at all can be ruled out.

**Figure 4 (audit of published designs).** For each published study at its own sample size: the power to detect a 50 ms gain (all low), whether G60 is identified at all (not for 10-s-only designs), and how often BIC wrongly picks an offline model when there is none.

**Figure 5 (human data).** Panels a and b: group means with the two model fits (online only, and online plus offline). The two lines lie on top of each other, which is the visual version of "the data cannot tell". The grey bands mark the 300 s rests before the retention tests. Panel c: the calibrated test. For each data set, the blue bar is the range of likelihood ratios we get from simulated data with NO offline learning; the diamond is the real data. A diamond far to the right of the bar means the real data are unusual under "no offline learning".

**Figure 6 (the size cannot be pinned down).** One row per data set and three estimates of the gain over a 60 s rest: orange = the fits behind the tests, green = the hierarchical model in which fatigue can only slow people on average, grey = the hierarchical model as planned. Lines are 90% intervals. Panel a is in ms on a log axis (each step is ×10), panel b is the fraction of the skill still to be learned. The thing to notice: within a row, the three marks disagree, sometimes with intervals that do not overlap (Das Exp. 2). Section 7.6 explains why.

**Supplementary figures.** S1: the group fits for the other data sets. S2: the scoring and scale checks: the model comparison redone with the first sequence scored or not, and on the time, log-time and rate scales. The verdict changes with these choices, which is one reason we do not trust uncalibrated BIC. S3: the Task 2 sensitivity checks. Panels a and b: power against the true G60 for each design, when the truth has one-timescale (a) or two-timescale (b) fatigue. Panel c: how much power changes when we change the nuisance settings (the fatigue recovery time τr and whether restart effects exist); a long line means the design's power depends a lot on things we do not know. Panel d: false alarms of the uncalibrated test (LR > 2.71) when there is no offline learning but there is slow fatigue: a dot far right of the dashed 5% line means the test cries "offline learning" too often. Panels e and f: how well G60 is recovered (correlation between true and estimated). S4: the Task 3 validation. Panels a and b: power against N for the designs picked by the search, under two different "truths". Panel c: each row is a design, ordered by the Fisher-information shortcut. The open marker is the shortcut's N80, the filled marker the simulated N80 (an arrow means 80% was not reached). The order is the same, but the filled markers sit far to the right of the open ones: the shortcut is too optimistic, so we trust it to rank designs, never for the sample size. S5: the Task 4 checks of the hierarchical fits: (a) R-hat (should be below 1.01; it measures whether separate runs of the sampler agree), with which fit was finally used (the SVI fits of the secondary pair have no R-hat and are not drawn in a and b); (b) the effective sample size (should be above 400); (c) posterior predictive checks (does the fitted model make fake data that look like the real data on two chosen summaries?); (d) how many people had an unreliable leave-one-out estimate (Pareto-k > 0.7). S6: the bootstrap null distributions in detail, including the version without differences between people (much narrower, so it would give falsely small p-values), and the optimizer check (a heavier search gives the same likelihood ratios). S7 (the old Figure 6): the sizes from the planned hierarchical fits, with the spread between data sets. S8 (the old panels d and e of Figure 5): panel a, does adding offline learning help predict a new person; panel b, does each model predict the difference between the Breaks and No-Breaks groups in the Das data. Both S7 and S8 carry the warning of section 7.6.

**How to talk about a figure.** Say what is on the axes, what one point or line means, and then the one thing to notice. For example, for Figure 5c: "Each row is a data set. The bar shows what the test statistic looks like when there is no offline learning. The diamond is the real data. In Das Exp. 2 the diamond is far outside the bar, so the real data are hard to explain without offline learning, or without something else that our no-offline model misses."

## 9. Likely questions and answers

**Q: Why not just look at whether people are faster after the rest?**
A: All three explanations predict that. Only the pattern across different rest lengths, block lengths and positions in a block can separate them, and only if the experiment is designed for it.

**Q: What is G60, in one sentence?**
A: The fraction of the remaining skill gap that a 60-second rest closes through offline learning. For example 10% means that if you were 0.5 s from your best time, a 60 s rest would make you 0.05 s faster through learning alone.

**Q: Your Das Exp. 2 analysis gives ΔBIC of over 1,000 for offline learning. Isn't that decisive?**
A: No. With hundreds of people, BIC turns even a tiny systematic misfit into a large number. Our simulations show that BIC leans towards offline learning in fixed-rest designs even when there is none. Task 2 measures how far by simulation, and the calibrated test is in Task 4.

**Q: How did you protect the privacy of the online participants (Das Exp. 2)?**
A: The files carry Prolific IDs and free-text answers.
- The files are saved under anonymous codes.
- Only 4 named columns are read.
- So IDs and free text never enter memory, processed data or results.
- Raw data are never committed to the repository.

**Q: Why did you change from κ and τc to G60 and s?**
A: With one rest length the data determine only the gain at that rest length, not κ and τc separately. The new coordinates separate the part the data can determine (the gain) from the part they cannot (the shape).

**Q: Is two-timescale RI a real thing or did you add it because it fits better?**
A: We added it partly because an earlier, exploratory fit suggested it. So it is labelled exploratory. There is an independent reason: classic work on reminiscence found both fast and slow recovery after massed practice (for example Eysenck 1965, listed in `docs/related_work.md`). We do not claim that two timescales are proven.

**Q: Why keep the first sequence of each block out of the main analysis?**
A: The source papers did, and changing the main outcome after seeing the data would be a choice made with hindsight. Now that the restart terms model the first sequences, we also fit with them scored, as a planned sensitivity analysis.

**Q: Your main comparison favours offline learning in all three data sets. Isn't that evidence for consolidation?**
A: Not yet. The same comparison flips sign when the response is measured as log time or keys per second, or when first sequences are scored. In Das the plain curves beat every model with RI. BIC also overstates evidence here (boundary, correlated residuals). We call the in-sample ranking fragile and leave the verdict to the calibrated test in Task 4.

**Q: Did the new models explain the big improvement over the 300 s rest?**
A: No. All models fitted to training underpredict the first test block by about 0.15 s, about as much as assuming no change at all. Two-timescale RI, restart terms and offline learning each move the forecast by less than a millisecond. It remains an open result.

**Q: The reparameterisation was meant to fix parameters at bounds. Did it?**
A: No, and we report that. The share of fits at a bound is unchanged (97%). What it does show is which quantity is identified: the gain at the trained rest length (G60 is inside its range in 97–100% of those fits), not the shape of the build-up.

**Q: Are BIC differences of 50 or 100 decisive?**
A: Not on their own. BIC is not calibrated here (boundary at G60 = 0, correlated residuals) and its verdict changes with the scoring rule and response scale. The calibrated test is Task 4.

**Q: So what did the calibrated test say?**
A: The planned test (200 simulations per data set) gave Holm p < 0.05 in 3 of 5 data sets, but with 200 simulations none of the three is securely below 0.05 once the simulation error is allowed for. In the exploratory run with 1,000 simulations, two data sets (Das Exp. 2 and G&R 2024) stay below 0.05 even at the upper end of that error (Holm p = 0.005 and 0.008). In these two, the real likelihood ratio is larger than almost all ratios from simulated data without offline learning. This shows that the no-offline model misses something. It does not prove that the missing thing is learning during the rest: a fatigue or restart process that our model describes wrongly would do the same.

**Q: Then why not say offline learning is real?**
A: Three reasons. (1) The test only rejects our particular no-offline model. (2) Neither model gets the 5-minute rest right: fitted to training only, both predict the test too slow; fitted to everything, both predict it too fast. (3) We cannot even say how big the gain is: three versions of the model disagree (section 7.6). In the Das experiments the "offline" step is as big after a 3 s countdown as after a 10 s rest (Task 1), which is what a restart or preplanning effect predicts (though consolidation finished within seconds would look the same). Also, the G&R 2024 rejection disappears when we analyse log time or speed instead of time, or let the start of a block be faster as well as slower. (An earlier version of this guide said its evidence comes from the 300 s rest. We have now tested that, and it is wrong: the test also rejects on the training blocks alone, p = 0.002.)

**Q: Why do you trust the simulated power but not the Fisher-information numbers?**
A: The Fisher calculation assumes a large sample, a known noise level and no differences between people. The simulation includes all three, plus correlated noise, missing sequences and the calibrated threshold. On the recommended design the Fisher number was 32 people and the simulation 143. Both agree on which designs are better (same ranking), so we use Fisher to search and simulation to decide the sample size.

**Q: What is Monte Carlo error, and why does it matter for your p-values?**
A: Our p-value is the fraction of simulated "no offline learning" data sets whose likelihood ratio is at least as big as the real one. With 200 simulations, a true p of 0.01 could easily come out as 0.005 or 0.02 just by chance. We report a 95% interval for each p and apply the Holm correction to its upper end. At 200 simulations that upper end is above 0.05 for all three "significant" data sets, so we also ran 1,000 in every data set. It is the same idea as the error bar on a poll: more people asked (more simulations), smaller error.

**Q: Why don't you give an upper bound, or any size, for offline gains?**
A: We planned to. But the size depends on a choice inside the model: may "fatigue" make people faster? In the planned hierarchical model it could, and the fit used that freedom in all five data sets, so its gains are not what is left after recovery. Two other versions of the model give other sizes (section 7.6). A bound that changes when you change one assumption is not a bound. So we report all three and say the size cannot be pinned down.

**Q: Did you find that problem before or after writing the paper?**
A: After the draft, on the last day, while checking something else (whether the sizes were biased). Nothing in the design results or the calibrated tests uses those fits, so the headline did not change. Everything that did use them went into the Supplement with a warning, and the paper says when we found it.

**Q: Why did none of your convergence checks (R-hat) catch it?**
A: R-hat asks whether two runs of the sampler agree with each other. It cannot tell you that the model is allowed to do something silly, and if both runs start at the same point it cannot tell you that a better answer exists somewhere else. The check that caught it was simple: look at the sign of every fitted number and ask if it makes sense.

**Q: Why might the Das experiments give larger gains?**
A: In milliseconds both Das studies give larger gains than both G&R studies in all three versions of the model (section 7.6), partly because their participants are slower. We can only list candidates, because 5 data sets are too few to test them. Candidates are the 3 s countdown before each Das test (time to plan the first movements), the online setting of Das Exp. 2, and block type. The countdown fits a striking Task 1 result: in both Das experiments the gain appears instantly, the same after 3 s as after 10 s.

**Q: How do you know the simulation of power is accurate?**
A: Every power value carries its Monte Carlo standard error, and the false-alarm rate is checked to be 5% in every null cell. Two early runs of the same design (D4, N = 40) gave 10% and 18%. The reviewer asked why. The reason was noise: the threshold itself is estimated from simulated studies, and with a few hundred studies it wobbles. With 2,000 + 1,000 studies the answer is 15% ± 1%. The error bars now include the error of the threshold. Even so, read a sample size like 143 as approximate: its interval runs from 120 to more than 160.


## 10. The paper (Task 6)

**Where it is.** `paper/main.pdf`, built from `paper/main.src.tex` by `python -m src.manuscript`. About 7,000 words of main text plus about 2,900 words of Methods, 6 figures, 3 tables and supplementary figures S1–S9 and tables S1–S8.

**Title (proposed 14 Dec, for you to approve).** "Learning or recovery? Experiments with one short rest length cannot separate offline consolidation from fatigue recovery: what a better design could test, and what five data sets show." The old title promised "a design that can". The new simulations show that the design can test one form of consolidation but not every form (section 11b), so the title no longer promises that.

**How the paper is organised.**
- *Introduction:* micro-offline gains; the two older explanations (reactive inhibition, restart effects); the gap that Gupta & Rickard (2024) already named; our four contributions.
- *Results 2.1–2.2:* the model family; why one rest length cannot separate the accounts (Fisher rank 7 of 8; rival worlds within 11 ms; the realistic simulations: BIC picks offline wrongly in 22% of studies at N = 40, power at most 16%, G60 recovery r = 0.28).
- *Results 2.3:* the published designs (none above 26% power; single-rest designs cannot identify G60).
- *Results 2.4:* the recommended design (143 people for 50 ms; Fisher said 32, far too optimistic), what the sample size depends on, and which kind of consolidation the design can detect.
- *Results 2.5:* the human data. Primary: B = 200 bootstrap, 3 of 5 reject at Holm p < 0.05, but none robust to Monte Carlo error. Exploratory: B = 1,000, 2 robust (Das Exp. 2, G&R 2024). Then what the rejection means, why the size of the gain cannot be pinned down (three estimates), and the instant step in the Das data.
- *Results 2.6:* the long-rest improvement that no model explains.
- *Discussion:* what can and cannot be concluded; relation to earlier conclusions; what would change them; seven recommendations; rehabilitation; limitations.
- *Methods:* every equation, the fitting, the simulator, the design search, the bootstrap, the hierarchical model, heterogeneity.

**How every number gets into the paper.** You never type a result. In the source a number is written as a placeholder, for example `<<t9.size.GR2024.pooled.ms|.0f>>`, which means "take this key from `results/paper_numbers.json` and print it with no decimals". `python -m src.check_numbers` then checks that every key exists and that no other number is left in the text, except "design constants" such as "10 s rests", which are written as `\dc{10}` and listed in `paper/number_check.md`. If you change an analysis, rerun it, then `python -m src.paper_numbers` and `python -m src.manuscript`: the paper updates itself.

**How to post it on Zenodo.** Only you can do these steps.
1. *Read the paper once from start to end.* The AI statement says that you checked the results and approved the text. That must be true before you post.
2. *Decide:* the title (above); a licence for the paper (CC BY 4.0 is the usual choice for preprints) and one for the code (MIT is common); whether to thank anyone.
3. *Start a new upload on Zenodo and reserve a DOI* before publishing. This gives you the DOI while the upload is still a draft. If you are under 18, read the terms with a parent or teacher first.
4. *Check the four lines* near the top of `paper/main.src.tex`: `\AuthorName`, `\AuthorAffiliation`, `\AuthorEmail`, `\RepoURL`. The GitHub repository must exist at that address before you post. The paper no longer prints a Zenodo DOI. They appear nowhere else in the paper. If you do not want to make a code repository public yet, change the sentence in "Data and code availability", because it promises that the code is available.
5. *Rebuild* with `python -m src.manuscript` and look at the first page and at "Data and code availability".
6. *Upload* `paper/main.pdf`, choose the type "Preprint", copy the abstract, and publish. A published Zenodo record cannot simply be deleted; later changes are posted as a new version.

If you make the repository public, first decide whether `CLAUDE.md`, `PLAN.md`, `TASKS.md` and `PROGRESS.md` should be in it. They are working notes and say that you are in Class 11.

**Q: Your title says short-rest experiments "cannot" separate the accounts. Is that too strong?**
A: It is a statement about designs with a single rest length. One part is exact: with one rest length the Fisher information has rank 7 of 8, so the offline time course (and the gain over any *other* rest length, such as G60) cannot be estimated however many people are tested. The other part is a matter of degree: whether there is *any* offline gain at the tested rest length can in principle be separated from RI recovery, but only through the assumed shapes of the two processes and only weakly (models fit each other's data to within 11 ms; fixed-rest designs never reached 80% power in our simulations). The Task 7 review made the paper say exactly this. The title was chosen by you; if a judge pushes, say "single rest length" and "from behaviour alone". It does not say that offline learning does not exist.

**Q: Your abstract says a model without offline learning was rejected in 3 data sets, but later you say 2. Which is it?**
A: Both, at different precision. The planned test used 200 simulations per data set: 3 of 5 had Holm p < 0.05. But with 200 simulations a p value is uncertain, and at the upper end of its Monte Carlo interval none of the three stays below 0.05. With 1,000 simulations (an exploratory check decided after the planned run), 2 of 5 stay below 0.05 even allowing for that error. We report the planned result first, because changing the number of simulations after seeing the result is a choice that could bias it.

**Q: How do you know every number in the paper matches the analysis?**
A: The text contains no typed results. A script fills every number from `results/paper_numbers.json`, which is itself written by code from the results files, and a second script fails if any other number appears. The audit re-checks this on every run.

**Q: Why are some figures numbered differently from their file names?**
A: LaTeX numbers figures in the order the text first shows them. The published-design audit (file `fig4_audit`) comes before the recommended design (`fig3_design`) in the text, so in the PDF the audit is Figure 3 and the design Figure 4.

---

## 11. The hostile review (Task 7)

Before posting, the paper was read as two critical reviewers would read it: a motor-learning researcher who believes in micro-consolidation, and a statistician. Everything is in `docs/review.md`. Six problems need new analyses and could not be fixed in time, so the paper now lists them under Limitations. Know these points well, because a good judge may find them too.

**What changed in the paper:**
- **"Instant step = restart effect" was too strong.** The micro-offline camp says consolidation is *rapid* (Bönstrup 2019 is titled "A rapid form of offline consolidation"). A gain that is complete after 3 s is what preplanning predicts, but very fast consolidation would look the same. The paper now says so everywhere.
- **Our "restart terms" were weaker than they sounded.** Preplanning acts only on the first sequence of a block (k_p = 1), and that sequence is never scored. So in the main models the preplanning term does nothing; only warm-up (which can only make the start *slower*) acts. A preplanning *benefit* that lasts two or three sequences can only be absorbed by the offline term. Methods now say this.
- **Where the G&R 2024 evidence comes from.** This review suspected the test after the 300 s rest, because a hybrid fitted to the *group means* of training alone gives G60 of at most 0.012. *The second review (section 11b) tested this and it is not so:* fitted to everyone's training blocks, the no-offline model is still rejected.
- **The calibration depends on the assumed spread between people.** The bootstrap gives each fake person their own learning and fatigue rates, with a spread estimated once from G&R 2024. Without that spread, the real likelihood ratio beats every fake one in all 5 data sets (even ds006502, where the main test gives p = 0.36). So the p-values are only as good as that spread estimate.
- **The hierarchical model shares the dynamics.** In it, only speed, floor, fatigue weight, warm-up and noise vary between people. Learning rate, fatigue recovery and G60 are shared. So its intervals for G60 are probably too narrow. (A bigger problem with this model was found on 11 Dec: section 7.6.)
- **The sample sizes are probably too small, not too big.** The power simulations set each threshold using the *true* nuisance values. A real analysis has to estimate them, which costs power. So the sample size is approximate and probably a lower bound.
- **"Whatever its sample size"** is exact for G60 and the time course, but not for "is there any offline gain at 10 s?". That question is only weakly answerable, and only through the assumed shapes.
- **References.** All 37 DOIs were resolved again, and every citing sentence was checked against the abstract. Six sentences were corrected. The biggest: Gupta & Rickard **2024** did *not* conclude that reactive inhibition is sufficient. Their hybrid model (with offline learning) fitted best, which *agrees* with our G&R 2024 result. Also, Eysenck's 1965 theory of reminiscence *includes* consolidation, so he is no longer cited for "recovery, not learning".

**Was open then; now done in section 11b:** a restart term that allows a benefit; a "practice-based" offline model; the test with other spreads; the calibrated test on training only. **Still open:** power with estimated thresholds; random effects on the dynamics; a spread measured separately in each data set.

---

### 11b. The second review (Gemini, 13 Dec 2026)

You asked Gemini to criticise the finished draft. Every remark was checked before anything was changed. The full list, with what was right and what was wrong, is in `docs/review_response.md`. The plan for the new analyses is `analysis_plan/10_review_analyses.md`. All of these analyses are **exploratory**, because they were chosen after the main results were known.

**Three conclusions changed.**

**1. The new design needs about 143 people, not 127, and it tests only one form of consolidation.**
- *Why 143.* The old number came from a few hundred simulated studies. The new one comes from 3,000 per sample size, and it includes the error of the simulated threshold. The 95% interval runs from 120 to more than 160.
- *The spread between people matters most.* If people differ half as much in how fast they learn and recover, 80 people are enough. If they differ 1.5 times as much, 240 are not. So a real study must measure the spread in a pilot first.
- *Which consolidation?* Our model says a rest closes part of the **whole** gap that is left to learn. Another idea is that a rest strengthens only what was **just practised**. If a rest closes the gap in proportion to recent practice, power at 160 people falls from 83% to 55%. If it turns recent practice into a fixed gain, no rest schedule can help:

> Fatigue goes up with each sequence and fades during a rest. "Material waiting to be consolidated" also goes up with each sequence and is used up during a rest. Both follow the same equation. Getting rid of fatigue and gaining from waiting material give the same curve, except for a part that looks like ordinary learning during practice.

To separate those two, you must interfere with the rest itself, for example by disturbing the brain's replay. `tests/test_review.py` checks this equality with numbers.

**2. Only Das Exp. 2 is rejected whatever we change.** "Rejected" means that the model without offline learning does not fit. We repeated the test while changing one choice at a time (Table S6):

| Data set | Analyses that reject |
|---|---|
| Das Exp. 2 | 9 of 9 |
| G&R 2024 | 6 of 10 |
| G&R 2022 | 5 of 10 |
| Das Exp. 1 | 1 of 9 |
| ds006502 | 0 of 9 |

G&R 2024 is no longer rejected when the response is log time or speed, or when the start of a block is allowed to be *faster* than the rest. Why would the scale matter? If someone goes from 2.0 s to 1.5 s, and later from 1.0 s to 0.75 s, the gain in seconds halves but the gain in log time is the same. So "the gain shrinks as you learn" can be true on one scale and false on the other.

**3. The evidence in G&R 2024 does not come from the long rest.** The first draft said it probably did. We tested the training blocks alone, and both G&R data sets still reject (p = 0.002 and 0.013). That sentence of the draft was wrong and is gone.

**Other things you may be asked about.**
- *Das Exps 3 and 4* have groups who typed a new sequence every time, so there is nothing to consolidate. The test rejects in none of the four groups. The groups have only 17 to 24 people, so this says little.
- *Intervals.* The textbook rule for a 95% interval (cut-off 3.84) contains the truth in only 86% of simulated studies. The cut-off that works is about 5.7, so the paper uses that.
- *Rests of 2 s* may not feel like rests. A version with no rest under 5 s needs about 219 people.
- *Brain recordings.* With 10 s rests only, the predicted learning signal and recovery signal rise and fall together (correlation −0.99). With our design the correlation is 0.14 to 0.60, so a recording could tell them apart.

**Where Gemini was wrong.** It said that figure legends and table cells were cut off. They are not: it read the text taken out of the PDF, not the pages.

---

## 12. Five derivations to do by hand

Do each one on paper, without looking, until you can explain it at a whiteboard in two minutes.

### 12.1 Why κ and τc merge when there is only one rest length

The offline gain over a rest of D seconds is

  G(D) = κ·(1 − e^(−D/τc)).

Suppose every rest is 10 s. The data then only ever "see" one number, g = G(10). Now solve for κ:

  κ = g / (1 − e^(−10/τc)).

For **any** τc you choose, this κ gives exactly the same g. So every point on that curve in the (κ, τc) plane predicts identical data. Work it out for g = 0.05:

| τc (s) | 1 − e^(−10/τc) | κ | G(60) | G(300) |
|---|---|---|---|---|
| 5 | 0.865 | 0.058 | 0.058 | 0.058 |
| 30 | 0.283 | 0.176 | 0.153 | 0.176 |
| 120 | 0.080 | 0.625 | 0.246 | 0.574 |

Same 10 s gain, but the 60 s gain differs by a factor of 4, and the 300 s gain by a factor of 10. A 10-s-only experiment cannot tell these worlds apart, however many people it tests. That is why we report G60 and the shape s instead of κ and τc: with one rest length, the gain at *that* length is pinned down, and nothing else is.

*In terms of derivatives (links to 12.2):* the prediction depends on κ and τc only through g. So ∂y/∂κ = (∂y/∂g)(∂g/∂κ) and ∂y/∂τc = (∂y/∂g)(∂g/∂τc). These two columns are the same vector times two different numbers, so they are linearly dependent.

### 12.2 What a rank-deficient Fisher matrix means

With Gaussian noise of SD σ, the Fisher information matrix is F = JᵀJ / σ². J is the "sensitivity" matrix: one row per observation, one column per parameter, and each entry is ∂(prediction)/∂(parameter).

**Toy example.** Take the model y = (a·b)·x with two parameters a and b. Then ∂y/∂a = b·x and ∂y/∂b = a·x, so

  F = (Σx²/σ²) · [[b², ab], [ab, a²]],  and  det F = (Σx²/σ²)²·(a²b² − a²b²) = 0.

The matrix has rank 1, not 2. The direction v = (a, −b) has Fv = 0. Moving along v (a up by a·ε, b down by b·ε) leaves a·b unchanged to first order, so the likelihood is **flat** in that direction.

What follows:
- The Cramér–Rao bound says the variance of an estimate is at least the inverse of the Fisher information in that direction, here 1/0. No amount of data narrows it.
- *Rank 7 of 8* in our model (design D1) means exactly one such flat direction: the (κ, τc) direction of 12.1.
- *Full rank* (every varied-rest design) only says that the parameters can be estimated **in principle**. How *well* is a separate question: the information can be tiny, which is why we simulate power.

### 12.3 Why BIC favours smaller models

BIC = −2·ln L + k·ln n, where L is the maximised likelihood, k the number of parameters and n the number of observations. Lower is better.

Compare a small model with a big model that has one extra parameter:

  BIC_big − BIC_small = −LR + ln n,  where LR = 2·(ln L_big − ln L_small) ≥ 0.

So the big model wins only if **LR > ln n**. For comparison:
- The likelihood-ratio test asks for LR > 3.84 (or 2.71 when the null is on a boundary).
- AIC asks for LR > 2.
- BIC asks for ln n: 6.9 at n = 1,000 and 9.2 at n = 10,000. The bar rises with the amount of data.

Worked example: n = 2,000 sequences and LR = 5. The LR test and AIC pick the big model; BIC picks the small one (5 < 7.6).

*Why ln n?* BIC approximates −2 × the log of the model's **marginal likelihood**, its average fit over the prior. An extra parameter that the data pin down to a width of about 1/√n, inside a prior of width about 1, pays an "Occam factor" of about √n. That is −2 ln(1/√n) = ln n on the BIC scale.

*Two consequences for this project:*
1. If the truth is the small model, LR stays small (about χ²₁) while ln n grows. So with lots of data BIC picks the small model ("consistent").
2. If *both* models are wrong, for example because the noise is correlated and BIC assumes it is not, then LR grows in proportion to n, much faster than ln n. BIC then picks the bigger model. That is why a ΔBIC of 1,208 in Das Exp. 2 is not evidence on its own, and why we calibrate by simulation.

### 12.4 What held-out (leave-one-person-out) prediction tests

**The idea.** Fit the model to everyone except person i, then ask how probable person i's data are under that fit. Do this for every person and add up:

  elpd_LOO = Σᵢ log p(yᵢ | data without person i).

Compare two models by the difference, with SE = √N × (SD of the person-by-person differences).

**Why it automatically punishes overfitting (hand derivation).** Take a linear model with k free parameters, n data points and noise variance σ². On average:
- the error on the data used for fitting is σ²·(1 − k/n) per point;
- the error on fresh data from the same source is σ²·(1 + k/n).

The gap, 2kσ²/n per point, is the "optimism" of in-sample fit. A parameter that only fits noise lowers the first number but raises the second. Held-out prediction measures the second, so a useless parameter is penalised. (AIC's "+2k" is this same correction on the log-likelihood scale.)

**What it does and does not test here.** It asks: *does adding offline learning help predict a new person's data?* Not: *is offline learning real?* A real but tiny effect may not help prediction, and a wrong term can help if it soaks up a misfit. Result: it helped clearly only in Das Exp. 2 (+75 ± 32). Where many people have Pareto-k > 0.7, the shortcut (PSIS) is unreliable and needs exact refits.

### 12.5 What an upper bound on an effect means

*The paper ended up giving no upper bound in the main text (section 7.6). This derivation explains what one would mean, and caution 1 is exactly why we dropped it.*

**The Bayesian version (planned, now in Table S4).** U is a 95% upper bound for G60 if P(G60 ≤ U | data, model) = 0.95. The upper end of a *central* 90% interval is the 95th percentile, so it is a one-sided 95% upper bound. Example: in the planned hierarchical fit, G&R 2024 has G60 = 54 ms [28, 94]. The data and *that model* leave a 5% probability that the gain is above 94 ms.

**The classical version.** If the estimate is x̂ with standard error s, roughly normal, the one-sided 95% upper bound is x̂ + 1.645·s. Equivalently, it is the largest value not rejected by a one-sided test at 5%. On the profile-likelihood scale, that is where the LR curve crosses 2.71.

**Why it matters.** "We found no significant effect" does not mean "there is no effect". An upper bound turns a non-result into a statement about **size**: "gains larger than U are unlikely". That is what W7 in CLAUDE.md asked for (no more "absence of evidence" only).

*Three cautions:*
1. The bound is conditional on the model being right. This is the one that hurt us: changing one assumption (may fatigue speed people up?) changed the sizes by a factor of 1.5 to 25.
2. If the intervals are too narrow (review point 2.4), the bound is too low.
3. One combined bound for all data sets assumes they share one true effect. We had no reason to believe that, so we never reported one.

---

## 13. Thirty likely judge questions

Short answers you can give out loud. The numbers are in `results/paper_numbers.json`.

**The question and the idea**

1. **What is a micro-offline gain?** Being faster at the start of a block than at the end of the previous one, across a rest of a few seconds.
2. **What are the three explanations?** (a) Learning during the rest. (b) Recovery from a fatigue-like slowing (reactive inhibition) that builds while typing. (c) Restart effects: planning the first movements during the rest, and warming up again afterwards.
3. **Why can't you just measure the gain and decide?** All three predict a gain. They differ only in how the gain depends on the length of the rest, on the length of the block before it, and on how much is left to learn.
4. **What did you actually do?** Worked out which experiments can separate the explanations (maths and simulation), tested the models on 5 public data sets (769 people), and designed an experiment that can test one clear form of offline learning.
5. **Is this new?** Partly. Gupta & Rickard (2024) already found their offline parameter was poorly recovered and asked for better designs. We extend that: we show why, audit published designs, give a design with a simulated sample size, and add calibrated tests on more data.

**Models and identifiability**

6. **What is G60?** The fraction of the remaining skill gap that a 60 s rest closes through offline learning (also given in ms).
7. **Why G60 and not κ and τc?** With one rest length only one number about offline learning is visible, and κ and τc trade off (derivation 12.1).
8. **What does "Fisher rank 7 of 8" mean?** One combination of parameters (the offline time course) has no effect on the data at all, so no sample size can estimate it (12.2).
9. **Then why not just use varied rests?** We do. Full rank is necessary but not enough: the information is small, so you still need about 143 people for 80% power at 50 ms.
10. **What is reactive inhibition, really?** A temporary slowing that builds with continuous practice and fades with rest. We model it, but we do not claim it is muscle fatigue.
11. **Why two timescales of RI?** A fast part recovers in seconds and a slow part in minutes. It fitted best. It was added after seeing data, so it is labelled exploratory. One-timescale analyses of slow-fatigue data gave up to 36% false alarms.

**Simulations and design**

12. **Why simulate instead of using formulas?** The textbook formulas assume a large sample, no boundary and independent noise. Here the null sits on a boundary (G60 ≥ 0), the noise is correlated (AR(1), ρ ≈ 0.42), and people differ.
13. **What did the realistic simulations change?** BIC wrongly picks offline learning in 22% of studies (not 78%), and G60 is recovered poorly (r = 0.28, not 0.87). With fixed rests, power is at most 16%.
14. **How good are published designs?** None reaches more than 26% power for a 50 ms gain at its own sample size. Single-rest designs cannot identify G60 at all.
15. **What is your recommended design?** 4 counterbalanced arms of 40 blocks of 5 sequences, with rests of 2, 10, 30, 60 and 120 s, about 30 minutes. Power is 44% with 40 people; 80% needs about 143 (112 under another truth, 51 for a 100 ms gain, 219 if no rest may be shorter than 5 s). It depends strongly on how much people differ.
16. **Why does the order of rests matter?** Offline learning closes a fraction of what is left to learn, so it is bigger early. RI recovery depends on the block just practised, not on how much is learned. Long rests early for some people and late for others pull them apart.
17. **Why didn't you trust the Fisher sample size?** It said 32 people. Simulation says 143. Fisher ranks designs correctly (Spearman 1.00 over 7 designs) but ignores the boundary, person differences and correlated noise.

**Human data**

18. **What did the main test find?** With the planned 200 simulations: Holm p < 0.05 in 3 of 5 data sets, but none of these is secure once Monte Carlo error is allowed for. In an exploratory run with 1,000 simulations, 2 stay below 0.05 (Das Exp. 2 and G&R 2024). When one modelling choice at a time is changed, only Das Exp. 2 is rejected every time.
19. **So is offline consolidation real?** We do not claim it. A model without offline learning is rejected in two data sets, but the missing process is not identified. It could be offline learning, slow fatigue or restart effects.
20. **Why not?** Neither model fits the 5-minute rest. In G&R 2024 the rejection disappears on the log-time and speed scales. In Das the "offline" gain is complete after a 3 s countdown, as preplanning predicts. And we cannot say how big the gain is.
21. **Why is the calibrated test needed?** Under the null, the likelihood ratio exceeded the textbook threshold in 54–100% of fake data sets. The textbook test would almost always say "offline learning".
22. **What is a parametric bootstrap?** Fit the no-offline model, simulate many fake data sets from it (with real schedules, person differences and correlated noise), analyse each like the real data, and see how often the fake likelihood ratio beats the real one.
23. **What is the weakest point of that test?** It depends on the assumed spread of learning and fatigue rates between people. Without the spread, all 5 data sets look "significant". The spread was estimated once, from G&R 2024.
24. **How big is the gain, if it exists?** We cannot say. Three versions of the model give, for example, 49, 54 and 91 ms in G&R 2024, and 144, 279 and 304 ms in Das Exp. 2. They differ in whether fatigue is allowed to speed people up (section 7.6).
25. **What went wrong with the hierarchical model?** It let each person's fatigue weight be negative, so "fatigue" could make people faster. The fit used that in all five data sets. We found it on the last day, moved everything that used those fits to the Supplement with a warning, and checked that the main test does not have the problem.
26. **What does the 300 s rest show?** Fitted to training only, every model predicts people too slow after it. Fitted to everything, both main models predict the first test block too fast (by 85–90 ms in G&R 2024). No setting describes both, with or without offline learning, so something is missing.

**Integrity and method**

27. **How do you know you did not tune the analysis to get a result?** Each confirmatory step had a written plan committed before it ran. Later changes are dated addenda, and anything chosen after seeing results is labelled exploratory. We report the unflattering results, for example that the planned test is not robust to Monte Carlo error.
28. **How do you know the numbers in the paper are right?** No number is typed. Each is filled in by code from `results/paper_numbers.json`, a script fails if any other number appears, an audit re-checks the results, and the whole pipeline reruns from a clean copy of the repository.
29. **What did you do yourself and what did the AI do?** Answer this truthfully in your own words; the paper's statement must match. The paper says: Claude wrote the code, ran the analyses, drew the figures and drafted the text under my direction; a review by Gemini led to the last round of analyses; I chose the question, made the reporting decisions, and take responsibility for the content. AI is not an author.
30. **What would change your conclusion?** In the recommended design: a gain that keeps growing with rest length beyond what two-timescale recovery allows would support offline learning. A gain that is the same after 2 s and 120 s would point to restart effects. A gain that tracks the length of the previous block rather than the amount learned would point to recovery.

## 14. The experiment kit (Task 8)

**What it is.** The paper ends by recommending an experiment. The kit makes that experiment ready to run:
- a typing task that runs in a web browser (`kit/task/`);
- a script that analyses its files exactly as the preregistration says (`src/kit_analysis.py`);
- a draft preregistration in the standard OSF format (`docs/preregistration.md`).

No data collected with the kit are in the paper. If you try the task yourself, that is a software check, not data.

**What a participant does.** They type 4-1-3-2-4 again and again. A block ends after 5 correct sequences, or after 60 s if they keep making errors. Between blocks they rest for 2, 10, 30, 60 or 120 s. There are 40 blocks and the session takes about 30 minutes. The same rests come in 4 different orders (the "arms"), and each person gets one order.

**Why the order matters.** With one rest length, learning during the rest and recovering from fatigue during the rest move together, so they cannot be told apart. With mixed rests in rotated orders, long rests come early for some people and late for others. Recovery depends only on how long the rest is and how tired you are; learning depends on how much is still left to learn. Early and late long rests therefore pull the two accounts apart.

**What is recorded.** Every key press, with its time to a fraction of a millisecond, plus the start and end of every block and rest. A correct sequence is found in the key log by the same rule as for the published data (`scan_block`). The task uses that rule only to decide when a block is over; the analysis rescans the raw key log itself. A recruitment ID (for example from Prolific) is stored only as a scrambled code (a SHA-256 hash), and the analysis replaces even that with K001, K002, …

**How the analysis decides.** It is the same test the power numbers were computed for:
1. Average the sequence times of each arm at each block and position.
2. Fit the model with offline learning and the model without it.
3. Compare them with a likelihood ratio (LR).
4. Find out how big an LR can be by chance: simulate 1,000 experiments from the fitted model *without* offline learning, using realistic people, and analyse each one the same way.
5. p is the share of simulated experiments whose LR is at least as large as the real one.

If p is too close to 0.05 to call with 1,000 simulations, the script automatically runs 4,000. This rule is written into the preregistration because B = 200 was not precise enough in the paper's own tests.

**Checking the checker.** `src/kit_validate.py` makes 100 synthetic experiments with no offline learning and 100 with a 50 ms gain, each with 128 simulated people in the browser's file format. It then runs the whole analysis on each one (plan: `analysis_plan/08_kit_validation.md`). Results (`results/kit_validation_summary.json`):

| Simulated truth | Studies that rejected "no offline learning" | 95% interval | Median estimated gain |
|---|---|---|---|
| No gain | 5 of 100 (the target is 5%) | 1.6–11.3% | 7 ms |
| 50 ms gain | 79 of 100 (the target is 80%) | 69.7–86.5% | 31 ms |

So the test works as planned: few false alarms, and close to 80% power with 128 people.

**One warning: the estimated size is too low.** Look at the last column. When the true gain is 50 ms, the fit typically says 31 ms. The Task 3 simulations show the same thing with 160 people: a true average of 46 ms comes out as 34 ms, and 89 ms as 52 ms (`results/task3_validation_power.csv`). Adding people does not fix it. This is what *bias* means: an estimate that is wrong in the same direction every time. It differs from *noise*, which averages out. The test survives because the simulated "no learning" experiments go through the same biased fit, so the comparison is fair. The size does not survive, so the preregistration now says that the upper limit of the gain must not be read as a bound. We have not worked out the cause. One guess is that averaging people who learn at different speeds gives a curve that no single set of model parameters describes.

**Before anyone runs it (your decisions):**
- ethics approval and a consent text;
- the platform and payment;
- age range and handedness;
- the final sample size;
- a short pilot to check that people really rest during 2 s pauses;
- registering the preregistration on OSF before collecting any data.

**Likely questions**

**Q: Why does a block end after a number of correct sequences instead of after a fixed time?**
A: Then everyone has the same block layout (block 7, position 3 means the same thing for everyone), so arm averages are possible. Time-limited blocks give fast typists more sequences, and every person a different layout.

**Q: Why is there a 60 s limit on a block?**
A: So that someone who keeps making errors cannot get stuck in one block. Blocks that hit the limit just have empty cells for that person, and the averages use the people who have a value.

**Q: Why do you hash the participant ID?**
A: The project rule is that recruitment IDs are never written to disk. The hash lets the analysis notice if the same person did the task twice (only the first session counts), without storing who they are.

**Q: You tried the task yourself. Why is that not a pilot result?**
A: One person who knows the hypothesis is not a sample. The task brief says such runs only check that the software works.

**Q: Is 128 people enough?**
A: The check is consistent with that: 79% power, and the target of 80% lies inside the interval (70–86%). With only 100 simulated experiments we cannot tell 72% from 84%, so a careful author might add some people to be safe.

**Q: If the estimate is biased, why trust the test?**
A: The test never asks "how big is the gain?". It asks "is this likelihood ratio bigger than the ones we get when there is truly no gain?". Both sides of that comparison go through the same fit. And we checked it directly: with no gain, it rejected 5 times in 100.

**Q: If the experiment finds nothing, what can you say?**
A: "The data do not show offline learning", together with the estimate. Not "the gain is smaller than X ms", because X would come from the biased estimate.
