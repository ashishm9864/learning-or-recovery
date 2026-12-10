# Plan 08: validation of the decisive-experiment kit (Task 8)

Written 10 Dec 2026, before the run. **Exploratory software validation**, not a confirmatory analysis of data. No human data are involved, and the results are not reported in the preprint.

## Question

Does the pre-registered analysis in `src/kit_analysis.py`, applied to files in exactly the format the browser task writes, behave as the plan assumes?

- **False positives:** under a world without offline learning, the calibrated test should reject in about 5% of studies.
- **Power:** at the planned sample size, it should reject in about 80% of studies when the true gain over a 60 s rest is 50 ms.

The Task 3 power figure (N80 = 127 for 50 ms, truth T2) was computed with a threshold taken from the true null model (an "oracle" threshold). The kit instead calibrates by simulating the null model fitted to the data. It also scores sequences from simulated keypresses, including typing errors and the 4-MAD rule. Either difference could lower power.

## Design

- **Studies:** synthetic studies from `src.kit_simulate`, with N = 128 (32 per arm) on the recommended design `refined<latin4|menu|L5|P200>`.
- **Truths** (`src.design3.truth`):
  - T2 with a 50 ms gain;
  - T2 with no gain (the null: On_RI2_R1).
- **Number of studies:** 100 per truth.
- **Analysis:** each study is analysed with `kit_analysis.analyse`:
  - primary test only;
  - B = 200, with no extension;
  - no interval bootstrap and no secondary test, to save time.
- **Seeds:** fixed (study r uses seed 1000 + r for the data and 2027 + r for the analysis).

## What is reported

- Rejection rate under each truth (p < 0.05), with its binomial 95% interval.
- The median estimated gain (ms) under each truth.

## Thresholds and what would change

- **False positives:** the check passes if the 95% interval of the false-positive rate includes 5%. If it lies wholly above 5%, the calibration is broken. In that case the kit is marked "not ready" in its README and in PROGRESS.md, and the cause is investigated before any use.
- **Power:** if the 95% interval of power at N = 128 lies wholly below 80%, the preregistration's sample-size section says so, gives the estimated power, and flags that N must be raised. Choosing the new N is the author's decision (CLAUDE.md §4), so no new N is chosen automatically.
- **Status of the number:** either way, the result is a property of the software and of the simulated worlds. It is not evidence about people.
