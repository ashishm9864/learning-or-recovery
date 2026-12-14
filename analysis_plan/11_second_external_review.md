# Analysis plan 11: analyses added after a second external review

Written on 14 Dec 2026, after the paper was complete (commit 61d4614) and after the author received a second critical review. Committed before any of the runs below; only run times were looked at in the pilots. Every choice was made with the main results in view, so **everything here is exploratory** and is labelled so in the paper.

Code: `src/boot_variants.py --plan 11` (A, B), `src/spread_own.py` (D), `src/pooled_power.py` (C), `src/review2_checks.py` (E–H).

## A. Is the model with offline learning itself rejected?

**Question.** The calibrated test rejects the model without offline learning (On·RI2) in some data sets. That points to offline learning only if the model *with* it (Hyb·RI2) describes the data. Does it?

**Method.** The same parametric bootstrap with Hyb·RI2 as the null model (fitted to the real data; people differ in η, τr and G60; AR(1) noise; B = 400; all five data sets). Three statistics per data set:
1. `either sign`: likelihood ratio against the same model in which RI (β) and the start-of-block term (ω) may be negative for each person, so that people may speed up within a block and slow down after a rest;
2. `block offsets`: fall in chi-square when every condition × block gets its own free offset (other parameters held);
3. `position offsets`: the same for condition × position in the block.

**Threshold.** p < 0.05 after Holm correction over the five data sets, within each statistic.

**What would change the conclusion.** If Hyb·RI2 is rejected by any of the three statistics in a data set, the paper says that rejecting On·RI2 in that data set is not evidence for offline learning, only that a model known to be wrong was rejected. If it is rejected nowhere, the rejection of On·RI2 in Das Exp. 2 gains weight and the paper says so.

**`both_free`.** The On/Hyb test repeated with both signs allowed in both models (B = 400, five data sets). If a data set is no longer rejected, its rejection depended on the sign constraint.

## B. Choices about the data

B = 1,000. Where a variant concerns one or two data sets, the others enter the Holm family of five with their primary p.
- `countdown0`: in both Das experiments the 3 s countdown before a test counts as no rest (303 s becomes 300 s).
- `das1_all`: Das Exp. 1 with all 85 participants, without the minimum of five usable training sequences.
- `gr22_single`: G&R 2022 without the second session that is stored under an ID that already has one.

Rule: if a variant changes whether a data set is rejected at 5%, the paper says so next to the main result.

## C. Power with the analysis used on real data

**Question.** The sample size of the recommended design came from likelihood ratios on group means with a threshold from null studies at the true nuisance values. What is the power when each simulated study goes through the pipeline used on real data?

**Method.** Recommended design, 50 ms over 60 s (truth T2) and 0 ms, N = 80 and 160, 120 studies per cell. Each study: pooled fits with person-specific coefficients, a null world from its own fitted On model, 99 bootstrap data sets (stopped at the 5th exceedance), rejection if p ≤ 0.05. Two more cells at N = 80 in which the people differ 1.5 times as much as the bootstrap assumes. The group-mean likelihood ratio of the same studies is also recorded.

**Reporting.** Power and false-alarm rate with exact 95% intervals. Whatever the result, the old sample size is described as belonging to the group-mean analysis. If the pooled power at N = 160 is below 80%, the paper says that the design does not reach 80% at that size with this analysis.

## D. Person spread in each data set

On·RI1 fitted to every person in each data set, robust SD of log η and log τr among fits inside the bounds, minus the estimation variance (300 simulated people). The calibrated test is repeated with each data set's own spread (`spread_own`, B = 400). The paper reports the range of results over × 0.5, × 1, × 1.5 and own spread, not a single point.

## E. Powers below 5%

Two published designs with one rest length had simulated powers of 2% and 4%. The three such designs are simulated again with 4,000 studies at 0, 50 and 100 ms; half of the null studies set the threshold and the other half measure the false-alarm rate. The spread of the power when the threshold comes from only 400 null studies (as in the first audit) is computed. Reading: if the new powers lie near 5% at all effects, the test has no power there and the earlier values were Monte Carlo error.

## F. Response scale

Hyb·RI2 fitted on time, log time and speed with a residual SD per person. Compared: log-likelihood of the observed times (with the Jacobian), skewness of the residuals, and the ratio of the residual SD in the slowest to that in the fastest third of each person's predicted values. If seconds are not the best supported scale, the paper says so and does not call them the preferred scale.

## G. Why 50 ms

The published gain of Bönstrup et al. (2019), 2.69 keypresses/s over 10 rests, converted to ms per sequence at the early speed in ds006502 (same task and laboratory), next to what a 50 ms gain over 60 s means for a 10 s rest.

## H. Rank agreement

Spearman correlation between the Fisher ranking of the seven validated designs and their simulated power at 50 ms, at one fixed N, for both truths and their mean. It replaces the correlation of sample sizes, several of which were censored.

## Cut from the paper

The hierarchical size estimates (planned and constrained), their heterogeneity, leave-one-out and posterior predictive analyses leave the paper. One paragraph says that they were run, that they disagree or did not finish, and that the size of the gain is not identified. The code and results stay in the repository.
