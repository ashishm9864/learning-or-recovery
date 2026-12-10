# Analysis plan 03: robust design and audit of published experiments (Task 3)

Written 10 Dec 2026, before any design search, validation run or audit run in this plan. The Task 2 grid was still running when this was written; Task 2 results already seen are the model-recovery part (`conf`) only. Code: `src/design3.py`; report: `src/task3_report.py` → `results/task3_report.md`; protocol: `docs/recommended_protocol.md`.

## 1. Questions

**Q1. Best schedule.** Within a 30 min session, which practice/rest schedule best separates
- **H0 (the hardest rival):** online learning + two-timescale RI (a fast and a slow, minutes-long fatigue component) + restart terms (`On_RI2_R1`), from
- **H1:** the same plus offline learning (`Hyb_RI2_R1`)?

And which schedule estimates G60 most precisely?

**Q2. Robustness.** Is the answer stable over a prior on the nuisance parameters? We check both the average case and the worst case.

**Q3. Validation.** Do the top designs still win when they are tested with the Task 2 engine (realistic cohorts, AR(1) noise, the real QC, a calibrated threshold), not only with Fisher information?

**Q4. Audit.** What could the published designs conclude about offline learning, at their actual N?

## 2. Model set

- **Test pair (primary):** On_RI2_R1 vs Hyb_RI2_R1 (likelihood ratio, LR). Restart terms are in both, as in Task 2.
- **Secondary pair:** On_RI1_R1 vs Hyb_RI1_R1 (the one-timescale analysis), reported in the validation.
- **Model recovery (audit only):** BIC selection among the 8 Task 2 models (`SELECT` in `src/simulate2.py`).
- **Scoring:** primary throughout (first sequence of each block not scored), time scale.

## 3. Design space and constraints

A design has one or more **arms**. Each arm is a sequence of blocks with given lengths (in sequences) and the rests between them. People are split equally over the arms. The analysis fits the group mean of each arm, with dynamics shared across arms and linear terms per arm (as for the four Gupta & Rickard groups).

Constraints:
- Session length ≤ 30 min. Length = practice time + rests. Practice time = sequences × 1.5 s. That is conservative: the 2024 median is 1.23 s per sequence.
- Every rest ≥ 2 s.
- Block length ∈ {5, 10, 15, 20} sequences.

Candidate library. Every family is crossed with the four block lengths, and the number of blocks is chosen to fill the 30 min session:
1. **Fixed rests:** all rests r ∈ {2, 10, 30, 60}.
2. **Alternating short/long:** s ∈ {2, 10}, l ∈ {30, 60, 120}.
3. **Long rests early or late:** short rests (10 s), with 3 long rests (120 s) placed at the start, the middle or the end of training.
4. **Balanced menus:** each rest from {2, 10, 30, 120} appears equally often, in a fixed pseudo-random order.
5. **Post-training probes:** any of the above plus probe blocks after rests of 30 s, 2 min and 5 min.
6. **Two-arm crossover:** families 2–4 with the second arm in reversed order, so that the long rests fall early in one arm and late in the other.
7. **Four-arm Latin square:** family 4 with the rest order rotated by a quarter of the session per arm.
8. **The Benchmark 2 designs:** D1, D1b, D2, D3, D4, D4t, D5 and D1L, unchanged.

**Local refinement.** We then refine the 3 best library designs by coordinate exchange. One rest at a time is changed to any value in {2, 5, 10, 20, 30, 60, 120, 300} s while the constraints hold. We stop after 3 passes or when nothing improves.

**24 h retest:** not optimised and not modelled, because it adds sleep effects. The protocol lists it as an optional, separately analysed add-on.

## 4. Objectives (computed without noise, from the model's predicted means)

**Prior on nuisance parameters.** 32 draws (Sobol, fixed seed), centred on the 2024 pooled Hyb_RI2_R1 world (`results/task2_calibration.json`):
- η, a, λ: log-normal around the world values, SD 0.5 (log scale);
- fast-RI time constant τr1: log-uniform on [0.5, 150] s;
- slow-RI time constant τr2: log-uniform on [max(120, 1.5 τr1), 600] s;
- φ: uniform on [0.1, 0.5];
- τc: log-uniform on [5, 120] s;
- linear terms: world means × log-normal(0, 0.2).

In each draw G60 is set so that the 60 s gain after the first block is **50 ms** (the Task 2 definition, which is the same for every design).

**Noise in the criteria.** Each arm mean has AR(1) residuals with ρ = 0.417 (Task 2 calibration) and variance σ²/n_arm, with σ = 0.223 s (the median per-person SD). The criteria use the whitened residuals, so the AR(1) correlation is respected.

**(a) T-criterion (separation).** λ(ξ, θ) is the smallest whitened weighted squared distance between the H1 means and any H0 means. That is H0 fitted, without noise, to the H1 prediction; the linear terms are unconstrained. λ is the noncentrality of the LR test. It is proportional to N, so we report

  N80_FIM = 6.18 / λ₁,

where λ₁ is λ at N = 1 and 6.18 = (1.645 + 0.842)² is the noncentrality that gives 80% power for a one-sided 5% test.

**(b) Precision of G60.** SD(Ĝ60) at N = 1 from the Fisher information of Hyb_RI2_R1. It is whitened, uses finite-difference derivatives, and treats the per-arm linear terms as nuisance parameters. We also report the Fisher rank (singular values > 10⁻⁹ × the largest, on the scaled matrix).

**Scores.**
- Primary score: worst-case N80_FIM over the 32 draws (smaller is better).
- Also reported: mean N80_FIM, mean and worst-case SD(Ĝ60).

## 5. Validation with the Task 2 engine (Q3)

**Designs.** The top 3 designs by the primary score, plus:
- the best design by worst-case SD(Ĝ60), if it is not already among them;
- D1, D1L and D4 for reference.

**Truths.** Two families:
- **T2 (standard):** Task 2 `effect_truth` with RI2: τr1 = 50 s, slow component 180 s, τc = 30 s, restart terms on;
- **W (world):** the 2024 Hyb_RI2_R1 / On_RI2_R1 world dynamics: τr1 = 0.5 s, τr2 ≈ 175 s. G60 is rescaled to the target ms.

Each truth uses gains of 0, 25, 50 and 100 ms.

**Cohorts.** N ∈ {20, 40, 80, 160}, simulated with the Task 2 person model, spreads, AR(1) noise and QC.

**Test.** The calibrated threshold is the 95th percentile of the LR in the matched null cell (same design, N and truth family).
- Replicates: 400 null studies and 300 studies per effect.
- Reported: power, with Monte Carlo SE, and N80, the smallest N with power ≥ 80% (linear interpolation on log N).

**Primary validation metric:** calibrated power at N = 40, 50 ms, truth family T2.

**Recommended design:** the validated design with the highest primary metric. If two are within 2 Monte Carlo SE, the shorter session wins.

## 6. Audit of published designs (Q4)

**Designs**, rebuilt from the Methods and from our data:

| Study | N | Design |
|---|---|---|
| Bönstrup 2019 | 27 | 36 × 10 s practice / 10 s rest |
| Buch 2021 | 33 | same design (checked in PMC8259719) |
| OpenNeuro ds006502 (Dash 2025) | 30 analysed | same design |
| Gupta & Rickard 2022 | 157 analysed | 4 arms |
| Gupta & Rickard 2024 | 166 analysed | 4 arms |
| Das 2025 Exp. 1 | 70 analysed | 2 arms: Breaks / NoBreaks |
| Das 2025 Exp. 2 | 346 analysed | 2 arms |

**Block lengths.** For the time-based designs (10 s of practice per trial), block lengths are the median number of sequences per block at each block position in the real data: ds006502 for the three NIH designs, and the study's own files for the others. This is an approximation: real block lengths vary with each person's speed.

**Reported per design:**
- the Fisher rank;
- the FIM-predicted N80;
- calibrated power to detect 50 ms at the actual N (truth family T2; 400 null and 300 alternative studies);
- the model-recovery rate: the share of 200 simulated studies in which BIC picks the true model, for the truths On_RI2_R1 world and Hyb_RI2_R1 world at 50 ms;
- one plain sentence on what the design could and could not conclude.

Output: one table (`results/task3_audit.csv`) and one figure.

## 7. Checks

**2 s rest vs no rest.** For the recommended design, compare the predicted means with 2 s rests against those with the same blocks merged (no rest). The comparison is split by component (restart terms, fast RI, offline learning). The model assumes that a 2 s pause resets the restart terms and lets the fast RI recover by exp(−2/τr1).

Empirical support: in Das Exps 1–2 (Task 1, §9), the fitted offline gain is a step (s = 0) that is the same after a 3 s countdown as after 10 s. The protocol tells a pilot to check this.

## 8. What would change the conclusion

- **No design reaches 80%.** If no validated design reaches 80% calibrated power at 50 ms with N ≤ 160, the protocol says that a 50 ms offline gain cannot be decided by behaviour alone in a 30 min session. It then gives N80 for 100 ms instead.
- **FIM and validation disagree.** If the validated ranking disagrees with the FIM ranking, both are reported and the recommendation follows the validation.
- **An unexpected audit result.** If the audit finds a published design with calibrated power ≥ 80% at 50 ms, the claim "existing designs cannot decide" is withdrawn for that design.
- **Counterbalancing does not help.** If the crossover and Latin-square arms do not improve the worst case over the best single-arm design, the protocol recommends a single arm. Counterbalancing is then kept only to control order effects.

## 9. Compute

- Library: about 300 candidates × 32 draws, each with one H0 fit and one Fisher matrix, run on all cores (minutes).
- Validation: about 7 designs × 2 truth families × 4 N × (400 + 3 × 300) studies, run with checkpoints and logs in `results/logs/task3_*.log`.
- Audit: 7 designs × (700 + 400) studies.

If the validation would take more than 3 h, we first drop N = 160 for the reference designs. Any cut is recorded in an addendum to this plan.

## Addendum (10 Dec 2026): how the code differs from §3, recorded before the validation was run

1. **Session filling.** §3 says the number of blocks is chosen to fill the 30 min session. The code fixes training practice at P = 200 or 300 sequences instead. The number of blocks is P / L, reduced until the design is feasible. So some candidates use less than 30 min; the library table reports each session length. Reason: designs that fill 30 min with very long rests would differ from the rest in total practice, which confounds the comparison. Probe variants take their probe blocks out of the same budget (for example, P = 155 instead of 200 with L = 5).
2. **Crossover variants.** Family 6 is implemented as:
   - the alternating family (6 short/long pairs), reversed in arm 2;
   - "long rests at the start" reversed into "long rests at the end";
   - the balanced menu, reversed.

   "Long rests in the middle" is unchanged by reversal, so it has no crossover. The Latin square (family 7) rotates the menu order by a quarter of the session per arm.
3. **Refinement criterion.** Coordinate exchange (§3) scores each candidate change on the 8 hardest of the 32 prior draws of the starting design, for speed. The refined design is then re-evaluated on all 32 draws, and that value is the one reported. Result for design 1 (computed before this addendum was written): worst-case N80_FIM fell from 101 to 32. Designs 2 and 3 are refined in the same way.
4. **Validation compute.** A pilot study took 0.2–1.0 s (single arm vs 4 arms) on the busy machine, so the full validation is about 10–11 core-hours. If that would take more than 3 h of wall time, the cut in §9 applies: N = 160 is dropped for the reference designs first. Any cut is reported in `results/task3_report.md`.

## Addendum 2 (10 Dec 2026, 14:40 IST): validation cut, recorded before the affected units ran

At 14:15 IST, 140 of 224 validation units were complete. This includes every unit of the recommended design (`refined<latin4|menu|L5|P200>`) and of the three reference designs (D1, D1L, D4). The remaining 84 units belong to three secondary candidates: `refined<crossover|menu|L5|P300>`, `refined<latin4|menu|L5|P200|probes>` and `latin4|menu|L5|P300|probes`. They were projected to take about 8 h of wall time because the machine is shared with the Task 4 MCMC fits. That breaks the 3 h rule.

The cut in §9 ("drop N = 160 for the reference designs first") no longer applies, because the reference designs are done. Instead:

1. **N = 160 is dropped for the three secondary candidates.** The primary metric (§5: calibrated power at N = 40, 50 ms, truth T2) and the recommendation rule use N = 40 only, so neither changes. N80 for these three designs is reported only if it is reached by N = 80; otherwise it is "> 80".
2. **N = 80 for the three secondary candidates runs last.** Units run in order of N. If the N = 80 units have not finished by 21:00 IST on 10 Dec, they are dropped too, and the power curves of these designs stop at N = 40.

Both rules depend only on compute time, not on results. The report lists the cut.
