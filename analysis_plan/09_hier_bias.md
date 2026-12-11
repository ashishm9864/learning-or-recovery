# Plan 09: are the human-data gain estimates biased? (check of Task 4)

Written 11 Dec 2026, before the simulations were run. **Exploratory**: the question came up after the kit validation (plan 08) showed that the group-level fit underestimates the gain. Before this plan was written, only one thing had been run: the fast estimator on the real data, to check that it agrees with the published fits (`results/hier_check_real.csv`). Its medians are 54, 85, 267, 143 and 35 ms, against the published 54, 84, 244, 144 and 23 ms (G&R 2024, G&R 2022, Das Exp. 1, Das Exp. 2, ds006502).

## Question

The paper reports the gain over a 60 s rest in five data sets, from the hierarchical model Hyb_RI2_R1. If the true gain were known, would this fit recover it? And what would the fit report if there were no gain at all?

## Design

Code: `src/hier_check.py`. For each data set, people are simulated on the real schedules, with the same number of people, block layouts and unscored sequences. The truths are draws from the posterior of the real fit. Three worlds, 40 simulated data sets each (5 × 3 × 40 = 600 fits):

1. **spread (primary).** Learning rate, RI time constant and G60 differ between people, with the Task 2 spreads. This is the same realistic assumption as in the power calculations and the calibrated tests.
2. **shared.** Everyone has the same dynamics, which is what the hierarchical model assumes. This separates a fault of the estimator from a fault of the model's assumption.
3. **null.** As "spread", but without offline learning. The truths come from the On_RI2_R1 posterior.

The true gain is the mean over simulated people of G60_i × A_i × (1 − η_i)^9, in ms.

**Estimator.** A Laplace approximation found with L-BFGS from three starts (the truth and two that do not know it), because the sampler takes 5–50 minutes per fit. The estimate is the posterior median; the interval is 5–95%, as in the paper.

## What is reported

Per data set and world:
- mean true gain and median estimated gain;
- bias: mean of (estimate − truth), with a 95% t interval;
- coverage: how often the 90% interval contains the truth, with a binomial 95% interval.

For the null world: the median estimate, and the share of simulated data sets whose estimate is at least as large as the published one.

## Rules, fixed now

- **Biased low (or high)** in a data set: in the "spread" world, the 95% interval of the bias lies wholly below (above) 0, **and** the bias is at least 10% of the mean true gain. Otherwise: no clear bias.
- **Not distinguishable from no gain by size:** more than 5% of null-world estimates are at least as large as the published one. This concerns the size only. The calibrated test (plan 04) remains the evidence on whether an offline term is needed.
- **Intervals too narrow:** the whole binomial interval of the coverage lies below 90%.

## What would change

- **Bias or narrow intervals:** the paper says so where it reports the gains, with the direction and rough size, labelled exploratory. The published estimates are not corrected, because the correction would depend on the assumed spread between people.
- **No clear bias:** the paper says that the check was run and found none.
- **The headline** (what designs can identify, and the calibrated tests) does not use these sizes, so it cannot change. If the null-world rule fires in a data set, the author is told first, because the abstract quotes the range of sizes.

## Addendum, 11 Dec 2026 (before the main run)

A check of the optimiser on ten simulated data sets showed that three starts can miss the best fit in G&R 2024 (in one null data set they gave 2 ms, against 37 ms for a fit that was better by 24 log units). Each fit therefore uses 18 starts: the truth, two generic starts, 10 random perturbations of the truth, and 5 posterior draws of the real fit. The pilot fits made with three starts were discarded. The real data were refitted in the same way (`results/hier_check_real.csv`).

## Addendum 2, 11 Dec 2026 (before the main run): two problems found while checking the estimator on the real data

1. **The published G&R fits are not the best fits.** They use the Laplace fallback, which starts from a single point. With many starts, another solution is better by 37 log units (G&R 2024) and 184 log units (G&R 2022). It gives G60 = 0.06 instead of 0.28, and 0.10 instead of 0.35. The sampler runs (Table S3) sat in yet other, worse solutions. Their R-hat could not show this, because both retry chains start at the same point.
2. **The weight of reactive inhibition is negative.** Plan 04 let each person's coefficients be negative, unlike the pooled fits (A, β, ω ≥ 0), and said so. The consequence was not noticed: the population mean of β is negative in all five Hyb_RI2_R1 fits (posterior probability 1.00). In these fits "inhibition" speeds people up as they practise and slows them after a rest, so the offline term also has to make up for that slowing. G60 is then not the gain that is left after recovery from inhibition.

The main run goes ahead as planned, because it answers the question as asked. Its truths inherit both problems, so its result describes the published estimator only.

**Added, exploratory:** the real data are refitted with the population means of A, β and ω constrained to be non-negative (`--real --pos`, 60 starts), and compared with the published sizes and with the sign-constrained pooled fits that the calibrated tests use.

## Addendum 3, 11 Dec 2026 (after the checks; the author decided)

The author was told that the sizes depend on the version of the model, and approved changing the paper: all three estimates are reported (`results/gain_sizes.csv`), no upper bound is given, and every analysis that uses the planned hierarchical fits moves to the Supplement with a warning. The main run was stopped at 92 of 600 simulated data sets (all G&R 2024; `results/hier_check_summary.json`), because it describes an estimator that the paper no longer interprets. The constrained refit is `src/hier_pos.py` (52 starts, not the 60 planned above; there is no `--pos` flag).
