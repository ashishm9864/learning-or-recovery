# Analysis plan 01c: Das et al. 2025, Experiments 2, 3 and 4

Written on 9 Dec 2026, after these data were downloaded and preprocessed and **before any model was fitted to them**. The author decided to add the data on 9 Dec 2026 (CLAUDE.md §4).

## Data and privacy

| Experiment | Design | Analysed |
|---|---|---|
| Exp. 2 (online, Prolific) | Same design as Exp. 1: With Breaks (10 s practice / 10 s rest) vs No Breaks (continuous); 3 s countdowns; 5 min breaks; 20 s tests | 346 of 358 sessions (173 per group) |
| Exp. 3 (advance information) | Cued sequences, 10 trials of 10 s practice / 10 s rest. **Repeating** (4-1-3-2-4) vs **Nonrepeating** (a new sequence each time). The next sequence is shown during the rest. | 42 of 43 |
| Exp. 4 (no advance information) | As Exp. 3, but "XXXXX" is shown during the rest, so nothing can be planned ahead. | 35 of 35 |

- **Exclusions.** The same rule as Das Exp. 1: at least 5 usable training sequences. The same QC flags apply (first sequence, post-error, 4-MAD outliers).
- **Exp. 2 privacy.**
  - The spreadsheets are read through a whitelist of four columns. Prolific IDs, study and session IDs, free-text answers and dates are never loaded.
  - Sheet names contain Prolific IDs, so sheets are read by position.
  - Files are stored under anonymous names derived from the OSF file id.
  - See `src/data_fetch.py` and `src/data_preprocess.py`.
- **Exps 3–4.** They contain no names or recruitment IDs. Only keypress fields are read.
- **Check of the parser.** Exp. 2 sequence counts per block match PsychoPy's own counter in 88% of blocks and are within one sequence in 96.5%. The differences come from keys pressed during the countdown, which are excluded as in the authors' script.

## Part A: Das Exp. 2, a replication of plans 01 and 01b

The analysis is identical to the Das Exp. 1 analysis in plans 01 and 01b. Nothing is chosen after seeing Exp. 2 results.

- **Fits:** pooled fits with per-person linear terms and precision weights; dynamics shared by both groups.
  - Models: the 22-model family plus the old Offline-only model.
  - Three scoring versions: first not scored (primary), scored, and scored + rule (the rule version is exploratory, see 01b).
  - Three response scales.
  - Training-only fits with the forecast of the tests after the 300 s breaks.
- **Primary comparison:** ΔBIC(On_RI2_R1 − Hyb_RI2_R1), first not scored, time scale. Thresholds ±10, uncalibrated.
- **Estimand:** G60, the share of the remaining skill gap closed by a 60 s rest (author decision, 9 Dec 2026). κ and τc are reported only as derived values. Exp. 2 has rests of 3, 10 and 303 s, so G60 lies between trained rest lengths.
- **What would change the conclusion:**
  - If Exp. 2's primary ΔBIC has the opposite sign to Exp. 1's (+78.7), or is inconclusive, the Das evidence does not replicate, and the paper reports that.
  - If Exp. 2 makes the restart terms help where Exp. 1 did not, the restart account gains support in a large sample.

## Part B: Das Exps 3 and 4, a direct test of the restart (preplanning) term

### Questions

1. **B1.** Do restart terms improve the fit to cued practice, and does that depend on advance information?
2. **B2.** Is preplanning smaller when no advance information is given? Compare Nonrepeating, Exp. 4 vs Exp. 3. The authors' own prediction (Das et al. 2025) is a smaller first-sequence benefit in Exp. 4.
3. **B3.** In the Nonrepeating groups no sequence can be learned offline. Does the "offline learning" term still improve the fit? If it does, the offline term absorbs something that is not sequence-specific consolidation.

### Fits

- **Separate pooled fits for each experiment × group** (4 fits). Dynamics are not shared, because repeating and nonrepeating practice are different tasks.
  - Models: the 22-model family.
  - Scale: time.
  - Scoring versions: first sequence scored (**primary for Part B**, because the question is about the first sequence after a rest), not scored, and scored + rule.
- **There is only one rest length (10 s).** So only the gain over a 10 s rest is identified. G60 and the shape lie on a ridge. G60 is reported as the range over the two ridge ends (s = 0 and s = 1) with G10 held at its fitted value, and is labelled "not identified by this design".

### Tests (thresholds fixed now)

- **B1.** ΔBIC(Hyb_RI2_R0 − Hyb_RI2_R1) and ΔBIC(On_RI2_R0 − On_RI2_R1) for each of the 4 fits. "Restart terms favoured" means ≥ +10.
- **B2.** The per-person preplanning offset π from the On_RI2_R1 fits (first scored), Nonrepeating Exp. 3 vs Exp. 4.
  - Test: two-sided Welch t-test on the per-person π, α = 0.05, with the effect size (difference in means, s) and a 95% bootstrap CI (5,000 resamples of people, seed 11).
  - The same comparison for the Repeating groups is reported as secondary.
  - A negative π means the first sequence is faster.
- **B3.** ΔBIC(On_RI2_R1 − Hyb_RI2_R1) in each Nonrepeating fit. "Offline favoured" means ≥ +10. G10 is reported.

### What would change the conclusion

- **B2 shows less preplanning in Exp. 4.** The restart term measures what it is meant to measure, and the restart account is supported by an intervention, not only by model fit. The paper says so.
- **B3 favours offline learning in Nonrepeating groups.** A positive "offline" estimate is not evidence of sequence-specific consolidation. That weakens any reading of G60 as consolidation and must appear in the paper.
- **B1 or B2 finds nothing.** The groups are small (17–24 people), so this is weak evidence of absence. The paper reports the CIs.

## Reporting

- **Report:** `results/task1_report.md` gains section 11 (Part A rows also appear in sections 2, 3, 3c, 5, 7e, 8 and 9) and section 12 (Part B).
- **Paper numbers:** all numbers go to `results/paper_numbers.json`.
- **Exploratory labelling:**
  - Exp. 2 is a replication with a pre-specified analysis.
  - Exps 3–4 test pre-specified questions.
  - The rule version and any analysis added later are labelled exploratory.

## Part C: OpenNeuro ds006502 (added 9 Dec 2026, written before any fit to these data)

**Why it qualifies.** The author's condition was a comparable keypress task with real rests, added within 1 hour. ds006502 meets it:
- **Task:** the same 4-1-3-2-4 sequence, typed with the left hand on a four-key pad.
- **Rests:** day-1 training of 36 trials of 10 s practice with 10 s rests.
- **Licence:** CC0 (Bönstrup, Buch & Cohen, NIH).

**Data used.**
- Behaviour only: the keypress events of the day-1 training run, 2.2 MB in total.
- Checks: S3 MD5 of the pinned object version, plus a recorded SHA-256.
- Analysed: 30 of 31 people (the same ≥ 40 usable training sequences rule as Gupta & Rickard).

**Not used.** The day-2 and day-30 retests follow a night of sleep, which is a different process from a 5 min rest. They could be added later as an exploratory analysis.

**Analysis.**
- Pooled fits like the other pooled data sets: the 22-model family, three scoring versions and three scales.
- There is no test block, so there is no forecast.
- There is only one rest length (10 s), so G60 is not identified. It is reported as the range over the ridge ends.

**Primary comparison.** ΔBIC(On_RI2_R1 − Hyb_RI2_R1), first not scored, time scale, ±10.

**What would change the conclusion.** If this data set favours offline learning while the other fixed-rest data sets do not (or the reverse), the fixed-rest evidence is inconsistent across labs, and the paper says so.
