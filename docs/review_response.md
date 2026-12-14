# Response to the first critical review (Gemini, 13 Dec 2026)

> Table and figure numbers below are those of the draft of 14 Dec. The hierarchical size estimates (3.1, 3.9) were later removed from the paper: see `review2_response.md`.

The author asked an AI system (Gemini) to review the finished draft of 11 December critically. Every remark was checked against the paper, the code and the data before anything was changed. This file lists each remark, whether it was right, and what was done.

- The new analyses were planned in `analysis_plan/10_review_analyses.md`, committed before they were run. They were chosen with all main results in view, so **all of them are exploratory** and are labelled so in the paper.
- The planned tests (200 simulated data sets) stay in the paper as the planned result.
- Numbers are in `results/review_*.csv` and `results/review_*.json`.

**Summary.** Most remarks were right. Four were wrong, because the reviewer read text extracted from the PDF and not the PDF itself. Three remarks changed a conclusion:

1. The design needs about 143 people, not 127, and it can test only one form of consolidation.
2. Only one of the two robust rejections (Das Exp. 2) survives every change in the analysis.
3. The evidence in Gupta & Rickard 2024 does not come mainly from the test after the long rest, as the draft said. The training blocks alone give the same verdict.

---

## 1. Presentation and framing

| Remark | Right? | What was done |
|---|---|---|
| The paper shows traces of its making: "Task 1–4", "Benchmark 1–2", "plan 02, addendum 2", file names such as `docs/review.md` | Yes | All removed from the text, tables and figure captions. Code names of models and designs became plain names (`src/labels.py`). A test now fails if one comes back. |
| The role of AI is not described clearly | Yes | The statement now says what Claude did (code, analyses, figures, draft text), that this review was made by Gemini, and that the author is responsible. **The author must confirm that it is true.** |
| The computational-neuroscience side is undersold | Yes | The Introduction ties each process to the mechanisms proposed for it. The Discussion has a paragraph on using the design with brain recordings. A small calculation supports it: with only 10 s rests, the predicted learning signal and recovery signal have a correlation of −0.99 across rests, so a recording could not tell them apart. With the recommended design the correlation is 0.14 to 0.60. |

## 2. Placeholders, wording and figures

| Remark | Right? | What was done |
|---|---|---|
| Name, affiliation, e-mail, repository link, DOI and acknowledgements are still placeholders | Yes | They are now five lines at the top of `paper/main.src.tex`. **Only the author can fill them in.** |
| "We" and "the author" are mixed | Yes | "We" everywhere, except in the statement of responsibility. |
| Legends of Figures 3 and 4 are cut off | **No** | They are complete in the PDF. |
| Cells of Tables 3 and S4 are broken | **No** | They are complete in the PDF. The breaks came from text extraction. |
| "Of 20 fits …" adds up to 23 | Yes | The sentence mixed two sets of fits. The Methods now count them separately. |
| Captions say "red" for an orange-red colour | Yes | Changed to "orange-red". |
| A caption gives the wrong threshold for the effective sample size | **No** | The caption and the plan both say more than 400. |
| Figure S4 has undefined labels | Yes | Labels are spelled out. |
| Some references lack a DOI | Partly | Several of the DOIs named as missing were there. The rest were added and checked. |

## 3. Scientific points

### 3.1 In the hierarchical model, "fatigue" could speed people up
**Right.** The draft said so, but kept three sets of sizes side by side. We built a new model in which fatigue and warm-up can only slow each person (`src/hier_sign.py`).

**Not finished.** The run was stopped on 14 Dec to finish the paper: it was slow and the computer overheated. Only the two Gupta & Rickard data sets were done, one of those four fits narrowly failed its quality check, and the test of whether the method recovers a known gain was not run. By the rule fixed beforehand, none of these sizes can be used. The paper says this in the Methods, the Limitations and Table S8, and keeps its statement that the size of the gain is not established. The criticism is therefore answered by not relying on any size, not by a better estimate.

### 3.2 Use 1,000 simulations for all data sets, not only where p was near 0.05
**Right.** Done. Holm p: Das Exp. 2 0.005, G&R 2024 0.008, G&R 2022 0.099, Das Exp. 1 0.128, ds006502 0.395. The planned rejection of G&R 2022 came from the small number of simulations.

### 3.3 Test Gupta & Rickard on the training blocks alone
**Right, and it corrected the draft.** The draft suspected that the rejection in G&R 2024 came from the 300 s rest. Without the test blocks both G&R data sets still reject (Holm p 0.002 and 0.013). The sentence was removed.

### 3.4 The preplanning term does nothing, because the first sequence is not scored
**Right.** We repeated the test with the first sequences scored, with a start-of-block term that may be a benefit, and with both.
- Das Exp. 2 is rejected every time.
- G&R 2024 is rejected with the first sequences scored (0.012), but not when the start of a block may be a benefit (0.16).
- A restart benefit does not mislead the recommended design: with no offline learning, the test rejects in 5 to 6% of simulated studies.

### 3.5 Rests may consolidate recent practice, not the whole remaining gap
**Right, and it limits the main claim.**
- If a rest closes the gap in proportion to recent practice, the power of the recommended design with 160 people falls from 83% to 55%.
- If a rest turns recent practice into a fixed gain, the model is mathematically the same as one more component of fatigue recovery plus learning during practice. No schedule can tell them apart.
- The title, abstract, Results, Discussion and Conclusion now say that the design tests consolidation that closes part of the whole remaining gap.

### 3.6 The results depend on the assumed differences between people
**Right.**
- Human data: G&R 2022 is rejected with half the spread and not with 1.5 times the spread. Das Exp. 2 is always rejected.
- Design: at most 80 people are needed with half the spread. With 1.5 times the spread, even 240 people are not enough.
- The paper now tells readers to measure the spread in a pilot.

### 3.7 Test on log time and on speed as well
**Right, and it weakens the result for G&R 2024.** On both scales neither G&R data set is rejected. Das Exp. 2 still is (0.012). The paper says that only the Das Exp. 2 rejection holds in every analysis (Table S6).

### 3.8 Das Experiments 3 and 4 were fitted but not tested
**Right.** The calibrated test was run in all four groups (Table S7). None is rejected, but the groups are small (17 to 24 people), so this is not evidence against offline learning.

### 3.9 A simulation check was stopped after 92 of 600 runs
**Right.** The check belonged to a model we no longer interpret. A new check of the constrained model replaces it (3.1). The Methods still mention that the old one was stopped.

## 4. Consistency

| Remark | Right? | What was done |
|---|---|---|
| The power of design D4 at 40 people is 18% in one place and 10% in another; is 127 reliable? | Yes | Both were noisy estimates from a few hundred simulated studies. With 2,000 + 1,000 studies it is 15% ± 1%. The sample size was recomputed in the same way: **143** (95% interval: 120 to more than 160). Every standard error now includes the error of the simulated threshold. |
| The ranks 7 of 8, 9 of 12 and 23 of 24 are not explained | Yes | The text now names the combinations of parameters that cannot be estimated. |
| Design D1L is missing from Figure 4a, and the recommended design from Figure 4d | Yes | Both added, with the calibrated cut-off. The textbook interval contains the truth in only 86% of simulated studies. |
| The number of training and test blocks is unclear | Yes | Stated in the table of data sets (Table 2) and in the Methods. |
| Priors, starting values and fixed settings are missing | Yes | Added to the Methods and Table S5. |
| The estimated gain is too low even with 160 people | Yes | The cause is the spread between people. Without it the estimate is right (51 ms for a true gain of 50 ms); with it the estimate is 33 ms for 46 ms. |
| Pauses of 2 s may not feel like rests | Yes | We designed a version with no rest shorter than 5 s. It needs about 219 people. |

## What we did not do

- **Power with estimated thresholds.** The power simulations take the threshold from null studies at the true settings. A real analysis has to estimate them, so the sample sizes are probably a little too small.
- **A spread measured in each data set.** The spread comes from G&R 2024 only.
- **A start-of-block benefit that lasts a whole block.** In the Das experiments it cannot be told from an instant offline gain.
- **New data.** The design has not been tested in people.
