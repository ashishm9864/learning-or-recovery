# Preregistration (draft): rest-length experiment to separate offline learning from recovery from fatigue

Template: OSF Preregistration (the standard OSF template). This is a **draft for the author**: items marked **[AUTHOR: …]** must be decided or filled in before registration. Every number here is read from `results/paper_numbers.json` or from the kit (`src/kit_build.py`). The analysis described is implemented in `src/kit_analysis.py`, and the task in `kit/task/`. Register it on OSF before any data are collected. Do not change the analysis after seeing data; any later change must be reported as a deviation.

## Study information

### Title
Is the gain after a rest learning or recovery? A counterbalanced rest-length experiment in motor sequence learning.

### Authors
**[AUTHOR: name, affiliation, e-mail]**

### Description
People who practise a short typing sequence are often faster just after a short rest than just before it. Three accounts compete:
- learning during the rest (offline learning);
- recovery from a fatigue-like slowing that builds up during practice (reactive inhibition);
- effects of restarting after a pause.

Our modelling work (the preprint this kit accompanies) shows that experiments with a single rest length cannot estimate the time course of offline learning, however many people they test. Here we instead use rests of several lengths ({<<kit.rest_menu|str>>} s), placed in different orders in <<kit.n_arms|int>> counterbalanced arms. The design was chosen by simulation (`docs/recommended_protocol.md`) to separate offline learning from recovery with two time scales. It tests for offline learning that closes a fraction of the whole remaining skill gap. It has less power for learning that depends on what was practised just before the rest, and one form of that cannot be told from recovery by any schedule (preprint, Results).

### Hypotheses
- **H1 (primary).** The model with offline learning (Hyb_RI2_R1: online learning, two-timescale recovery from reactive inhibition, restart terms and offline learning) fits the group performance better than the same model without offline learning (On_RI2_R1), by more than chance allows. The test is one-sided by construction: the offline gain cannot be negative.
- **Estimand.** G60 is the offline gain over a 60 s rest, as a fraction of the gap that remains to be learned. It is also reported in milliseconds: the gain after the first block, G60 × A × U₁ × 1000. The test is the primary result. The estimate is descriptive, because in simulation it is too low (see *Sample size rationale*).
- **What each outcome would mean.**
  - If H1 is supported: performance after rests improves by more than online learning, two-timescale recovery and the restart terms explain. This is not by itself evidence of consolidation in the brain.
  - If H1 is not supported: we report that the data do not show offline learning, with the estimate and its interval as a description. We do not claim an upper bound on the gain, because the estimate is too low in simulation and its upper limit would be too. **[AUTHOR: if a bound is wanted, add a simulation-corrected upper limit before registering.]**

## Design plan

### Study type
Experiment: participants are randomly assigned to one of <<kit.n_arms|int>> orders of the same rests.

### Blinding
No blinding is involved: participants do not know that the arms differ, and the analysis is fully automated (`src/kit_analysis.py`).

### Study design
Each participant performs one session of <<kit.n_blocks|int>> blocks.
- **Blocks.** Each block ends after <<kit.seq_per_block|int>> correct sequences, or after <<kit.max_block_s|.0f>> s if that comes first. That makes <<kit.n_sequences|int>> correct sequences in all.
- **The sequence.** <<kit.pattern|str>>, typed on the keys 1–4 with the left hand, as fast and accurately as possible.
- **Rests.** A rest screen with a progress bar comes between blocks. The rests take <<kit.total_rest_min|.0f>> min in total, and the session lasts about <<t3.validation.recommended_session_min|.0f>> min.
- **Design.** The design is `<<t3.validation.recommended|str>>`. The rest before blocks 2 to <<kit.n_blocks|int>> in each arm is, in seconds:
  - Arm 1: <<kit.arm1|str>>
  - Arm 2: <<kit.arm2|str>>
  - Arm 3: <<kit.arm3|str>>
  - Arm 4: <<kit.arm4|str>>

The arms use the same rests, rotated, so that long rests fall early for some people and late for others. In the model, this variation in order is what separates offline learning from recovery.

### Randomization
The recruitment platform assigns arms in rotation (participant 1 → arm 1, 2 → arm 2, …) by passing `arm=` in the task URL. Arms therefore fill equally. If a link without `arm=` is used, the task draws an arm at random and records `arm_source = random`. **[AUTHOR: platform, e.g. Prolific with four study links, or a lab computer.]**

## Sampling plan

### Existing data
Registration before any data are collected. Software checks by the author on the author's own computer are not data and are never analysed.

### Explanation of existing data
Not applicable.

### Data collection procedures
- **Participants.** Adults with a physical computer keyboard, recruited online or in the lab. **[AUTHOR: age range, handedness, country, payment, ethics approval and consent text.]**
- **Session.** The task runs in the browser. Every key press is logged with its event time (ms), and so are the start and end of every block and rest.
- **What is stored.** No name or e-mail is collected. A recruitment ID is stored only as a SHA-256 hash, and the analysis replaces it with an anonymous code.

### Sample size
- **Target.** <<kit.n_total|int>> analysable participants, <<kit.n_per_arm|int>> per arm.
- **Replacements.** Participants excluded under the rules below are replaced until every arm has <<kit.n_per_arm|int>>.
- **Upper limit on recruitment.** **[AUTHOR: e.g. 1.5 × the target.]**

### Sample size rationale
- **Simulation result.** In simulations with realistic people, about <<t10.n80.prec.REC.T2.std.x1.50ms.standard.n80|.0f>> people (95% interval <<t10.n80.prec.REC.T2.std.x1.50ms.standard.lo|.0f>> to more than <<t10.n80.prec.REC.T2.std.x1.50ms.standard.n_max|int>>) give 80% power to detect a 50 ms gain over a 60 s rest, when the truth is two-timescale recovery. Other assumptions give different numbers:
  - <<t10.n80.prec.REC.W.std.x1.50ms.standard.n80|.0f>> people for the dynamics fitted to Gupta & Rickard (2024);
  - <<t10.n80.prec.REC.T2.std.x1.100ms.standard.n80|.0f>> people for a 100 ms gain;
  - <<t10.n80.rest5.REC5.T2.std.x1.50ms.standard.n80|.0f>> people if no rest may be shorter than 5 s (a different schedule).
- **The spread between people decides the number.** The simulations use one estimate of how much people differ in learning rate and recovery time. With half that spread, power is <<t10.power.spread.REC.T2.std.x0.5.50ms.standard.N80.power|pct>>% with 80 people. With 1.5 times the spread, it is only <<t10.power.spread.REC.T2.std.x1.5.50ms.standard.N240.power|pct>>% with 240 people. **[AUTHOR: measure the spread in a pilot, or choose a larger N.]**
- **The number is a lower bound.** It belongs to the likelihood ratio on group means, with a threshold from the true null model. When each simulated study was analysed with person-specific fits and a threshold from its own fitted null model, power for 50 ms was <<t11.pooled.N80.50ms.x1.share|pct>>% (95% interval <<t11.pooled.N80.50ms.x1.lo|pct>>–<<t11.pooled.N80.50ms.x1.hi|pct>>%) with 80 people and <<t11.pooled.N160.50ms.x1.share|pct>>% (<<t11.pooled.N160.50ms.x1.lo|pct>>–<<t11.pooled.N160.50ms.x1.hi|pct>>%) with 160.
- **Fisher information.** A Fisher-information calculation gave <<t3.validation.fim_n80_recommended|.0f>> people, which is far too optimistic. It is not used.
- **Check of the analysis itself.** The simulation used to choose N took its threshold from the true null model. The analysis below instead calibrates on the data. A separate check of the full kit pipeline on synthetic studies of <<kit.validation.n_people|int>> people, the target before the sample size was recomputed (exploratory; `analysis_plan/08_kit_validation.md`) gave:
  - power for a 50 ms gain: <<kit.validation.power_50|pct>>% (95% interval <<kit.validation.power_50_lo|pct>>–<<kit.validation.power_50_hi|pct>>%);
  - false-positive rate: <<kit.validation.fp|pct>>% (95% interval <<kit.validation.fp_lo|pct>>–<<kit.validation.fp_hi|pct>>%).
  <<kit.validation.sample_size_note|str>>
- **Bias of the estimate.** In the same check, the median estimated gain was <<kit.validation.gain_med_50|.0f>> ms when the true gain was set to 50 ms, and <<kit.validation.gain_med_0|.0f>> ms when there was none. More participants do not remove this bias: in simulations with 160 people, a mean true gain of <<t10.power.prec.REC.T2.std.x1.50ms.standard.N160.true_ms|.0f>> ms was estimated as <<t10.power.prec.REC.T2.std.x1.50ms.standard.N160.est_ms_median|.0f>> ms. The cause is the spread between people: without it, the bias disappears. The test is not affected, because it is calibrated by simulation.
- **Earlier estimates.** Five earlier data sets do not tell us how large the gain is: within one data set, three versions of the model gave estimates that differed by a factor of <<t9.fold_min|.1f>> to <<t9.fold_max|.0f>> (exploratory). The sample size is therefore based on the smallest gain we want to detect, not on an expected gain.

### Stopping rule
Data collection stops when every arm has <<kit.n_per_arm|int>> analysable participants. There are no interim analyses.

## Variables

### Manipulated variables
The order of rests (arm 1–4). The rest lengths themselves vary within each person.

### Measured variables
- The time of every key press.
- From these, the completion time of each correct sequence: from the previous key (or the go signal) to the last key of the sequence.
- The measured length of every rest.

### Indices
- **Sequences.** Sequences are found in the key log by the project's rule (`scan_block`): greedy, left to right, non-overlapping matches of <<kit.pattern|str>>.
- **Scoring.** As in the earlier data sets, these sequences are not scored:
  - the first sequence of each block;
  - a sequence that follows an error;
  - outliers: more than 4 scaled MADs from the block median on the log scale, with the MAD computed per participant.

  Unscored sequences still count as practice.
- **Group data.** The group mean of the scored sequence times is taken at each block and position, separately for each arm.

## Analysis plan

### Statistical models
- **Models.** Hyb_RI2_R1 and On_RI2_R1, as defined in the preprint (Methods), are fitted by maximum likelihood to the four arm means at once.
  - The dynamics are shared across arms.
  - The linear terms are separate for each arm.
  - Each cell is weighted by the share of people with a scored value.
  - The test statistic is the likelihood ratio (LR) between the two models.
  - The same routine was used for the power calculation (`src.simulate2.test_pairs`).
- **Null distribution.** The no-offline model is fitted to every participant's own series (shared dynamics, each person's own linear terms and noise level). New data sets are then simulated from it:
  - each simulated data set resamples participants within each arm;
  - it adds person spread in learning rate and RI time constant (the values used for the power calculation);
  - it adds within-block AR(1) noise with the estimated correlation;
  - it keeps each person's own pattern of unscored sequences.

  Each simulated data set is analysed exactly like the real one.
- **Estimate.** G60 and the gain in ms are taken from the Hyb_RI2_R1 fit. Their 95% interval, and the one-sided 95% upper limit of the gain (descriptive, not a bound; see *Sample size rationale*), come from <<kit.ci_n|int>> resamples of participants within arms.

### Transformations
None: sequence times are analysed in seconds.

### Inference criteria
- **p value.** p = (1 + number of simulated LRs ≥ the observed LR) / (B + 1), with B = <<kit.B|int>> simulated data sets.
- **Monte Carlo error.** The Monte Carlo 95% interval of p is a Clopper–Pearson interval. If it contains 0.05, B is raised to <<kit.B_max|int>>. This rule is fixed now, because in our earlier work B = 200 left p values within Monte Carlo error of 0.05.
- **Decision.** H1 is supported if p < 0.05 and the upper end of the Monte Carlo interval is below 0.05. It is not supported if the lower end is above 0.05. Otherwise the result is reported as undecided at this precision.
- **Secondary.** The same test with one-timescale recovery (Hyb_RI1_R1 against On_RI1_R1), with B = <<kit.B_ri1|int>> and no extension.

### Data exclusion
- **Sessions.**
  - Only the first session of a participant is analysed.
  - Sessions that did not complete all <<kit.n_blocks|int>> blocks are excluded.
  - Demo sessions are excluded.
- **Participants.** Participants with fewer than <<kit.min_usable|int>> scored sequences are excluded (the project's rule for training data).
- **Sequences.** The scoring rules above apply.

### Missing data
Unscored sequences and blocks that ended at the <<kit.max_block_s|.0f>> s limit leave cells empty for that person. The group means use the people with a value, weighted by their number.

### Exploratory analysis
These will be labelled exploratory:
- the same test of the model with offline learning against more flexible models (RI and start-of-block terms of either sign; free offsets per block and per position): if that model is rejected too, a supported H1 is not read as evidence for offline learning;
- a start-of-block term that can be a benefit as well as a cost (`free_start`);
- the speed scale (keys per second);
- scoring first sequences as well;
- the log-time scale: in earlier data some rejections were lost on the log-time and speed scales, so a supported H1 is called robust only if it holds on both;
- differences between arms;
- any analysis of error rates;
- a 24 h retest, if one is added.

## Other

### Other
- **Code.** The task, the analysis and the code that generated the design are in the project repository. **[AUTHOR: GitHub URL and Zenodo DOI.]**
- **Pilot.** The model assumes that participants treat 2 s pauses as rests. A short pilot (**[AUTHOR: size]**), not analysed for H1, should check that they do.
