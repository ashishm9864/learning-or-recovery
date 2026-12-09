# Data candidates (checked 9 Dec 2026)

**Question:** which public data sets could break the κ–τc ridge or test restart effects? Data sets do that if they have more than one rest length within a person, a no-break control, or a long rest followed by a common test.

**How each was checked:**
- the OSF API, Zenodo API, GitHub API or OpenNeuro, queried directly without downloading data files;
- the data-availability statements on publisher pages or PMC.

"Licence: none stated" means the repository shows no licence. Reuse terms are then unclear, and the original authors should be cited and, if possible, asked.

**No new data set has been added.** CLAUDE.md §4 says adding or dropping data is the author's decision. Any request to authors means contacting people, which needs the author's approval first.

## Already in use

| Data set | Source | Design | Status |
|---|---|---|---|
| Gupta & Rickard 2024 | OSF j3uc8, public, licence none stated, 4 CSV files of keypresses | 4 groups: 12 or 36 trials with 10 or 30 s breaks; 300 s rest; test | In use: 166/168 sessions |
| Gupta & Rickard 2022 | OSF khaqv, public, licence none stated, 4 CSV files | Same structure; 10 s test warm-up | In use: 157/161 |
| Das et al. 2025, Exp. 1 | OSF 5d6ew (view-only link from the paper; node not public), licence none stated, 85 `.mat` files | With breaks (3 × 10 s practice / 10 s rest) vs no breaks; 3 s countdowns; 300 s washouts; 20 s tests | In use: 70/85 |
| Das et al. 2025, Exp. 2 (online) | Same node; 358 `.xlsx` files | Same design as Exp. 1 (Prolific) | **Added 9 Dec 2026 (author decision).** Stored under anonymous names; read through a 4-column whitelist; IDs and free text never loaded. In use: 346 people. Plan 01c, part A. |
| Das et al. 2025, Exps 3–4 | Same node; `Finaldata#.mat` (no identifiers: checked) | 10 × 10 s practice / 10 s rest, cued; Repeating vs Nonrepeating; Exp. 3 shows the next sequence in the rest, Exp. 4 does not | **Added 9 Dec 2026.** Fitted per experiment × group. Plan 01c, part B. |
| OpenNeuro ds006502 (Bönstrup, Buch & Cohen) | CC0; only the day-1 training `events.tsv` files (2.2 MB of 95.8 GB); checked against the MD5 of the pinned S3 object version | 36 × 10 s practice / 10 s rest of 4-1-3-2-4 | **Added 9 Dec 2026.** Keypress events are present. In use: 30/31. Plan 01c, part C. Day-2/day-30 retests not used (sleep). |

## Candidates

| Data set | Where / format / licence | Design features that matter | What it would add | Problems | Recommendation |
|---|---|---|---|---|---|
| **Das et al. 2025, Exp. 2 (online)** | Same OSF node. 358 `.xlsx` files, 6.8 MB. Licence none stated. | Same design as Exp. 1, N = 358 (Prolific). | A much larger replication of the breaks vs no-breaks comparison. Pooled fits and the held-out-participant test would have 5× the people. | File names are long hexadecimal strings (Prolific-style IDs), and earlier inspection found Prolific IDs and free-text demographics in the columns. | **Worth adding, after asking the author.** It is allowed under CLAUDE.md if IDs are dropped in memory and never written to disk. The raw files would still sit in `data/raw/` (ignored by git). File names would need mapping to anonymous codes at load time. |
| **Das et al. 2025, Exps 3–4** | Same node. 43 and 35 files named `Finaldata#.mat` (no IDs in names). | 10 trials of 10 s practice / 10 s rest. Repeating vs non-repeating sequences, with (Exp. 3) or without (Exp. 4) the next sequence shown during the rest. | A direct test of the restart (preplanning) term: preplanning is blocked in Exp. 4. Non-repeating sequences give a world with no sequence-specific offline learning, in which the restart and RI terms alone must explain any jumps. | Discrete sequence production with cued keys, not free tapping. Only one rest length. Small groups (18–24). | **Good for Task 1 restart validation and Task 4.** Same licence and terms as Exp. 1, which we already use. Ask the author before adding. |
| **Das et al. 2025, Exp. 5** | Same node. 35 files `Finaldata#.mat`. | Within-person planning window 5 vs 1 key, alternating every 4 trials, non-repeating sequences. | Estimates the preplanning component directly. | Non-repeating sequences; one rest length. | Lower priority. |
| **Gupta & Rickard 2026 (Sci Rep)** | The paper says "All data are available at osf.io/ukwf9". The OSF API (9 Dec 2026) lists only one PDF (a manuscript draft): no data files, no child components, no linked nodes. | 2 experiments. Massed (25 or 12 sequences per trial, 10 s breaks) vs spaced (5 or 4 per trial, 30 s breaks); 15 min rest; then a **common test with 30 s breaks** for everyone. | The best candidate found. Massed groups see 10 s breaks in training and 30 s breaks at test: **two rest lengths within a person**, which breaks the single-rest ridge. The 15 min rest probes slow processes. Same lab, task and file format as our G&R data. | Data not found at the stated location. | **Ask the author whether to e-mail the authors** (contacting people requires approval). Re-check OSF before the final run. |
| **Bönstrup 2019 / Buch 2021 / Dash 2025 (NIH MEG study)** | OpenNeuro ds006502 v1.0.0, licence **CC0**, BIDS, 31 participants, 95.8 GB in total (behaviour is a small part). | 36 trials of 10 s practice / 10 s rest, day-2 retest. | An independent fixed-rest data set from the lab that proposed micro-consolidation, in keys per second. Good for replicating the "fixed rests cannot separate" result on real data and for testing restart terms. | One rest length. Whether keypress times are in the BIDS events files needs checking. | **Worth adding (CC0)** if keypress events are present. Ask the author first. |
| **Bönstrup et al. 2020 (crowdsourced)** | "Behavioral data are available upon request" (publisher page). Not public. | Exp. 1: 10 s / 10 s (N = 389). Exp. 2: a "no interference" group with 30 s rests. Exp. 3: 5 s practice / 10 s rest. Exp. 4: random 5–10 s practice. | Varied practice length (the RI accrual side) and one 30 s-rest group. Large N. | Requires contacting the authors. | Optional request, with the author's approval. |
| **Ahmed et al. 2025 (Sci Rep)** | GitHub `mfreedberg84/Rest_and_MOGS`: raw data zip (2.6 MB) plus MATLAB code. **No licence file.** | Three groups: rests filled with nothing, an associative task or a semantic task. | Tests whether "rest" must be empty. Not a rest-length manipulation. | No licence; one rest length. | Low priority. |
| **Ahmed et al. 2026 (J Neurophysiol)** | Not determined. | Fixed vs jittered pre-trial interval; preparation time measured. | Preparation-time data for the restart term. | Availability unknown. | Check the data statement by hand. |
| **Van Roy et al. 2025 (J Neurosci)** | Zenodo 10.5281/zenodo.15864553, CC-BY-4.0, one file `VanRoy_MicroPD_FigureData.xlsx` (110 kB). | 14 blocks of 60 keypresses, 25 s rests; Parkinson's disease vs controls. | Figure-level data only. | Not trial-level keypresses. | Not useful. |
| **Fricke et al. 2026 (J Neurosci)** | Not determined: no full text in PMC (publisher restriction), and the publisher page was not readable. | 5 pooled experiments, N = 146. | Possibly varied designs across the 5 experiments. | Unknown. | Check by hand. |
| **Brooks et al. 2024 (npj Sci Learn)** | Statement points to osf.io/4e3xr. The OSF API returned **401** (not public) on 9 Dec 2026. | Implicit serial reaction time task, 10 s / 10 s. | Different task. | Not accessible. | Skip. |
| **Cardellicchio & Borgomaneri 2025** | OSF xbdwu, public, licence none stated: `data.csv` of 2 kB (summary values) plus figures. | 16 participants. | Summary values only. | Not trial-level. | Skip. |

## Summary for planning

1. **Highest value: Gupta & Rickard 2026.** It has two rest lengths within the same people and a common test, but its data are not where the paper says. Getting it means contacting the authors, so the author must decide.
2. **Das Exps 2–4 and OpenNeuro ds006502 were added on 9 Dec 2026** (author decision; plan 01c).
3. **Not added: Das Exp. 5** (a planning-window study). It is available on the same node but was not requested.
4. **Gupta & Rickard 2026:** the author will contact the authors. We contact no one.
5. **None of the public data sets** has varied rest lengths within a person, except possibly G&R 2026. This supports the paper's main recommendation: the decisive experiment has not yet been run.
