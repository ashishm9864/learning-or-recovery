# Response to the second critical review (14 Dec 2026)

Every point was checked against the paper, the code, the data and the cited papers. New analyses were planned in `analysis_plan/11_second_external_review.md`, committed before they were run (commit a830ca3). They were chosen with all main results in view, so **all of them are exploratory** and are labelled so in the paper. Point numbers are those of the review (it has no point 8).

**What changed in the conclusions**

1. The model *with* offline learning is rejected too. So the rejections of the model without it are not evidence for offline learning.
2. Seconds is not the scale that the data support best. On the better scale (speed) only Das Exp. 2 rejects the model without offline learning.
3. The recommended design does not reach 80% power with 160 people when studies are analysed like the real data (46%). The earlier 143 is only an optimistic lower bound.
4. The paper gives no size for the offline gain.

## Must fix

| # | Point | Right? | What was done |
|---|---|---|---|
| 1 | The title says more than the results | Yes | New, shorter title, as suggested. "Cannot reliably separate" is also used in the abstract, headings and conclusion. |
| 2 | Remove or finish the stopped analyses | Yes | The hierarchical size estimates are out: old Fig. 6, the last column of the table of human evidence, the old Tables S3, S4 and S8, and three supplementary figures. One paragraph says that the size is not identified and why. The code and results stay in the repository. |
| 3 | The wrong-sign result means that the model is wrong | Yes | The proposed test was run with three more flexible models. The model with offline learning is rejected by at least one of them in all five data sets, and in three (both Gupta & Rickard data sets and Das Exp. 2) after correction for all 15 tests. New Fig. 6 and Table S6; stated plainly in the abstract and the Discussion. One detail differs from the review: the wrong sign goes beyond chance only in the two Gupta & Rickard data sets. In the others, data simulated from the model itself improve about as much when the sign is free. We also repeated the main test with free signs in both models: the model without offline learning is then rejected in four data sets, so the rejections do not come from the sign constraint. The paper reports this too. |
| 4 | 143 comes from another analysis than the one used on real data | Yes | The power analysis was rerun with the real pipeline (pooled fits with person-specific coefficients, then a bootstrap at the estimated values; 120 studies per cell). Power for 50 ms is 29% [21 to 38] with 80 people and 46% [37 to 55] with 160, against 63% and 83% in the simpler analysis. No false alarm in 120 studies at either size, so the test is cautious. 143 is no longer in the abstract and is called an optimistic lower bound. |
| 5 | The spread between people is the least reliable input | Mostly | It was estimated for each data set (Table S7) and the tests were repeated with those values. With each data set's own spread, the model without offline learning is rejected in all five data sets (Holm p 0.012 to 0.040; beyond simulation error only in the two Das experiments), against two with the old value. The paper reports this range. The range from fewer than 80 to more than 240 is now the main message about sample size. One correction: the spread does not come from the fits that sit at a bound 99% of the time. Those are fits of the full model. The spread comes from a simpler model, whose learning rate was inside its bounds in 97 to 100% of people. Its recovery time was inside in only 43 to 82%, so that part is indeed unreliable. |
| 6 | Participant counts and independence | Yes | Explained in the Methods, see below. |
| 7 | Three hierarchical variants | Yes | Gone with point 2. |

**Point 6 in detail.**
- *Gupta & Rickard 2024.* The text says 148, but its own group sizes add up to 168 and its degrees of freedom imply 168. The files hold 168. The 148 looks like a misprint. We exclude 2 sessions.
- *Gupta & Rickard 2022.* The authors recruited 162 and removed 3 for corrupted data: 159. The files hold 161, because two of the three are still in them. We exclude 4 sessions with fewer than 40 usable sequences: 157.
- *Independence.* One identifier in the 2022 data has two sessions. All others are unique. Without the second session the result is the same: G&R 2022 is not rejected (Holm p 0.11, against 0.10).
- *Das Exp. 1.* The 15 people left out had fewer than 5 usable training sequences. They were slower (median 4.5 s per correct sequence against 2.7 s) and made more errors. With all 85 people the verdict is the same: not rejected (Holm p 0.12, against 0.13).

## Should fix

| # | Point | Right? | What was done |
|---|---|---|---|
| 9 | Abstract | Yes | Rewritten in six sentences with few numbers. |
| 10 | Why 50 ms? | Yes | Bönstrup et al. (2019) reported gains that correspond to about 129 ms for each 10 s rest. A gain of 50 ms over 60 s means about 16 ms over 10 s, about 13% of that. So the design could detect offline learning that explains only a small part of the published gains. |
| 11 | "Spearman 1.00" is not well defined | Yes | Replaced by the rank correlation with power at N = 80: 0.99, or 0.89 under the other assumed truth. |
| 12 | Power below the false-alarm rate | Yes, it looked odd | It was simulation error. With 4,000 studies per cell the power of the three designs is 5 to 6% at 50 ms and 4 to 6% at 100 ms, the same as their false-alarm rate. For gains of this size the test has no power in these designs. |
| 13 | 20 ms is 0.30 or 0.59 of the noise? | Yes | The idealised benchmark uses 67 ms. The paper now says so. |
| 14 | The countdown as a rest | Yes | The text says outright that the term is in effect one for starting a test. With the countdown coded as no rest, the rejection in Das Exp. 2 stands (Holm p 0.005) and the gain is still complete after 10 s, so the result does not depend on that coding. The non-repeating groups have a more prominent paragraph. It reports both: 0.35 in one group and 0.00 in the other. |
| 15 | Justify seconds | Yes, and the data do not | The residuals favour speed over log time, and log time over seconds, in all five data sets. The paper says so. Seconds stays the planned primary analysis, but is not called the preferred scale. |
| 16 | Verifiable dates | Partly | Table S8 lists the commit of every plan. The paper says that a git history can be rewritten and that no third party recorded the plans. The archive and the registration are for the author (below). |

## References

All three references that the reviewer could not find resolve (Crossref and doi.org, 14 Dec 2026).
- Ahmed et al. 2026 is a journal article: J Neurophysiol 136(2), 625–632.
- Gupta & Rickard 2026 is a journal article: Sci Rep 16, 23602.
- Pan et al. 2026 is a bioRxiv preprint, and was already cited as one.
- Fricke et al.: the reviewer was right that our sentence was one-sided. It now gives the main finding first (gains during practice early in training, during rests later, stable personal preferences) and then the remark about measurement.

## Only the author can do this

- Publish the Zenodo record. On 14 Dec the DOI 10.5281/zenodo.25192144 was not yet found at doi.org.
- Create the public repository https://github.com/ashishm9864/learning-or-recovery and push the code, then link it to Zenodo.
- Put `docs/preregistration.md` on OSF, after filling in the fields marked AUTHOR.
- Post the paper on PsyArXiv or bioRxiv.
- Add an ORCID, if there is one.
- Confirm that the statements on funding (none) and competing interests (none) are true.

## What we did not do

- The design simulations were not repeated on the speed scale.
- We did not find a model that describes the data. That is the main open problem.
