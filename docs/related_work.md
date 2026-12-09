# Related work (checked 9 Dec 2026)

## How each entry was checked

- **DOI:** resolved through the Crossref API on 9 Dec 2026, which returned the title, first author and year listed here. The OpenNeuro data DOI is a DataCite DOI; doi.org redirected it to the dataset page.
- **PubMed:** PMIDs come from PubMed searches or citation lookups on 9 Dec 2026.
- **"What it says":**
  - For most papers, this comes from the PubMed abstract.
  - Where more than the abstract was read, the entry says so: "full text, PMC" or "publisher page".
  - Classic papers before 1970 were checked for DOI, title, author and year only. Their content is described from the title and from how later reviews summarise them. Read the original before citing any of them for a specific claim.
- **What "overlap" flags:** a flagged paper makes a claim close to one of ours, so the manuscript must cite it and say what we add.

Searches run:
- **PubMed:**
  - "micro-offline gains" (2025 onwards);
  - micro-consolidation / micro-offline / offline gains, combined with model(l)ing and sequence (2025 onwards);
  - reactive inhibition with motor sequence learning and rest (2024 onwards);
  - author searches for Gupta MW and Rickard TC, and for Brooks.
- **Web (Parallel search):** "micro-offline gains" combined with each of reactive inhibition, identifiability, model recovery, state-space model, optimal design, rest-duration manipulation and preplanning.
- **bioRxiv:** reached through the web search results.

**Result.** No paper or preprint found from 2025–2026 does what this project does. That is: formal structural or practical identifiability analysis of offline learning against reactive inhibition, Fisher information, optimal or T-optimal rest schedules, or simulation-calibrated sample sizes for this question. This is a statement about what our searches found, not proof that no such work exists.

## 1. The papers named in TASKS.md

| Paper | Identifiers | What it says (source) | Overlap with us |
|---|---|---|---|
| Bönstrup M et al. 2019. A rapid form of offline consolidation in skill learning. *Curr Biol* 29:1346–1351.e4 | doi:10.1016/j.cub.2019.02.049; PMID 30930043 | 27 people, 36 trials of 10 s practice and 10 s rest. Early gains appear across rests, not within practice. Frontoparietal beta activity predicts these "micro-offline gains" (abstract). Data available on request (publisher page). | None. This paper defined the phenomenon. |
| Buch ER et al. 2021. Consolidation of human skill linked to waking hippocampo-neocortical replay. *Cell Rep* 35:109193 | doi:10.1016/j.celrep.2021.109193; PMID 34107255 | MEG shows fast, roughly 20×-compressed replay of the trained sequence during the same 10 s rests. Replay predicts micro-offline gains (abstract). | None. Neural evidence that our behavioural analysis does not address. |
| Gupta MW, Rickard TC 2022. Dissipation of reactive inhibition is sufficient to explain post-rest improvements in motor sequence learning. *npj Sci Learn* 7 | doi:10.1038/s41539-022-00140-z; PMID 36202812 | Four groups (massed/spaced × 10/30 s breaks, stated N = 159). The post-rest improvement grows as the break-to-trial ratio shrinks, which is consistent with a model that has no offline learning (abstract). | **Overlap: we reuse its data and model idea.** |
| Gupta MW, Rickard TC 2024. Comparison of online, offline, and hybrid hypotheses of motor sequence learning using a quantitative model that incorporate reactive inhibition. *Sci Rep* 14:4661 | doi:10.1038/s41598-024-52726-9; PMID 38409296 | Model framework with reactive inhibition. A hybrid model fits best overall. The offline model without RI fits worst (abstract). The full text reports poor recovery of the offline parameter and calls for discriminating designs (read in the earlier session). | **Major overlap.** Our model family is theirs, extended. Weak recovery of the offline parameter is their finding; we formalise it (rank, ridge) and add designs and sample sizes. Say so plainly. |
| Gupta MW, Rickard TC 2026. Spaced practice and reactive inhibition have limited or no effects on motor sequence learning. *Sci Rep* 16:23602 | doi:10.1038/s41598-026-52702-5; PMID 42177224 | Two experiments. Massed training (25 sequences per trial with 10 s breaks, or 12 per trial with 10 s) is compared with spaced training (5 per trial with 30 s breaks, or 4 per trial with 30 s). Both groups then rest 15 min and take a common test with 30 s breaks. The spaced advantage in training vanishes at test. No evidence for "the most straightforward micro-consolidation account" (abstract and full text, PMC). Data said to be at osf.io/ukwf9. | **Overlap on the experimental side.** It is a design that varies break length and tests under equal conditions, and it concludes online learning. We add: which designs can identify offline learning and with what power. Its data would be valuable (see `data_candidates.md`). |
| Das A et al. 2025. Micro-offline gains do not reflect offline learning during early motor skill acquisition in humans. *PNAS* 122:e2509233122 | doi:10.1073/pnas.2509233122; PMID 41150724 | Five experiments. Training with breaks raises performance during training but not at tests 5 min later, compared with no breaks. Micro-offline gains persist for non-repeating sequences, so they are not sequence-specific. They shrink when preplanning is blocked. The authors conclude that the gains reflect slowing during practice plus preplanning (abstract and publisher page). | **Overlap.** Its no-break control and preplanning account are the empirical counterpart of our "restart" term (Task 1). We use its Exp. 1 data. |
| Fricke C et al. 2026. Micro-online and micro-offline learning reflect stable yet randomly distributed strategies in motor skill acquisition. *J Neurosci* 46:e0498262026 | doi:10.1523/JNEUROSCI.0498-26.2026; PMID 42810969 | Pools 5 experiments (N = 146; young and older adults, Parkinson's disease) with linear mixed models. Preferences for micro-online versus micro-offline learning are stable within a person. The negative correlation between the two is largely a by-product of how they are computed. The patterns may partly reflect measurement properties (abstract). PMC had no full text, so the data statement was not checked. | **Partial overlap.** Same theme: descriptive gain scores mislead. No identifiability or design analysis. |
| Ahmed NA et al. 2026. Incorporating motor preparation time transforms micro-offline gains into micro-offline losses. *J Neurophysiol* 136:625–632 | doi:10.1152/jn.00181.2026; PMID 42461591 (preprint doi:10.64898/2026.04.25.720821) | N = 30. When the preparation time before the first keypress is included, micro-offline gains turn negative (abstract). | **Overlap with W1.** Supports modelling the first sequence explicitly. In G&R data our first-sequence time already includes the latency from block onset, which is one reason first sequences behave differently. |
| Brooks E et al. 2026. Offline contributions to early skill learning. *Trends Cogn Sci* 30:1007–1020 | doi:10.1016/j.tics.2026.02.006; PMID 41820109 | Review. Micro-consolidation depends on task demands and may be influenced by attention, reactive inhibition and fatigue. The authors argue that hippocampal replay and offline beta activity "provide strong support" for micro-consolidation and are incompatible with alternatives (abstract). | **Opposing view; must be cited.** Our results are behavioural and do not test the neural evidence. The manuscript should say that behavioural non-identifiability does not refute neural findings. |

## 2. Other 2024–2026 work found by the searches

| Paper | Identifiers | What it says (abstract unless noted) | Relevance |
|---|---|---|---|
| Ahmed NA et al. 2025. *Sci Rep* 15:37396 | doi:10.1038/s41598-025-21351-5; PMID 41145718 | Filling the inter-trial rests with an associative or semantic task did not reduce micro-offline gains (Bayesian evidence for no difference). | Against a rest-dependent consolidation account. Raw data on GitHub. |
| Van Roy A et al. 2025. *J Neurosci* 45:e2193242025 | doi:10.1523/JNEUROSCI.2193-24.2025; PMID 40744732 | Parkinson's disease: smaller online gains, larger micro-offline gains. The authors also recompute gains relative to the fastest sequence to reduce the influence of RI (publisher page). | Uses descriptive gains. Fixed 25 s rests. |
| Psurek F et al. 2026. Interleaved premotor rTMS does not affect motor sequence learning. *Sci Rep* 16 | doi:10.1038/s41598-026-60507-9 (PMC13377065) | Premotor rTMS during rests changed neither micro-offline gains nor later consolidation. The authors discuss RI as an alternative account. | Null result. |
| Pan et al. 2026 (bioRxiv preprint, **not peer reviewed**). Non-invasive temporal interference stimulation targeting the hippocampus enhances fast motor memory consolidation | doi:10.64898/2026.11.11.766003 | Hippocampus-targeted stimulation during rests increased micro-offline gains, with smaller micro-online gains. The authors argue this is hard to reconcile with an RI account (bioRxiv page). | Evidence for the offline account. Cite as a preprint. |
| Dash D et al. 2025. Sequence action representations contextualize during early skill learning. *eLife* 13 | doi:10.7554/eLife.102475 | MEG decoding. Representations differentiate mostly during rests. Data are public on OpenNeuro ds006502 (publisher page). | Neural evidence. Source of an open data set. |
| Cardellicchio P, Borgomaneri S 2025. *npj Sci Learn* 10:10 | doi:10.1038/s41539-025-00299-1 | M1 GABA-B (LICI) predicts micro-offline gains (N = 16). | Small sample, descriptive gains. |
| Brooks E et al. 2024. *npj Sci Learn* 9 | doi:10.1038/s41539-024-00238-6 | Micro-consolidation appears in an implicit serial reaction time task (10 s practice / 10 s rest), with no effect of prior high-intensity exercise. | Different task. |
| Bönstrup M et al. 2020. *npj Sci Learn* 5:7 | doi:10.1038/s41539-020-0066-9; PMID 32550003 | Crowdsourced data (N = 951). Gains are the same with 5 s practice, are reduced by interference immediately after practice, and are unaffected by random practice lengths. The authors conclude "not a result of recovery from performance fatigue". Data on request (publisher page). | The argument "shorter practice gives the same gains, so it is not fatigue" is exactly what a model with saturating RI can contest. Discuss in the paper. |
| Jacobacci F et al. 2020. *PNAS* 117:23898–23903 | doi:10.1073/pnas.2009576117; PMID 32900965 | Hippocampal and precuneus activity during rests predicts micro-offline gains, and microstructure changes within minutes. | Neural evidence. |

## 3. Classic literature: reminiscence, reactive inhibition, warm-up decrement

All DOIs resolved and title, first author and year matched (Crossref, 9 Dec 2026). Content is from titles and standard secondary accounts. Read the originals before citing them for specific claims.

| Paper | DOI | Why cite |
|---|---|---|
| Ammons RB 1947. Acquisition of motor skill: I. Quantitative analysis and theoretical formulation. *Psychol Rev* 54:263–281 | 10.1037/h0062455 | Early quantitative model of practice, rest, reminiscence and warm-up in motor skill (rotary pursuit). |
| Irion AL 1948. The relation of "set" to retention. *Psychol Rev* 55:336–341 | 10.1037/h0062503 | Loss of "set" during a rest as a source of warm-up decrement. |
| Kimble GA 1949. An experimental test of a two-factor theory of inhibition. *J Exp Psychol* 39:15–23 | 10.1037/h0058281 | Test of Hull's reactive and conditioned inhibition with distributed versus massed practice. |
| Archer EJ 1954. Postrest performance in motor learning as a function of prerest degree of distribution of practice. *J Exp Psychol* 47:47–51 | 10.1037/h0062066 | Post-rest gains depend on how massed practice was before the rest: the classic reminiscence design. Also cited by G&R 2026. |
| Bourne LE, Archer EJ 1956. Time continuously on target as a function of distribution of practice. *J Exp Psychol* 51:25–33 | 10.1037/h0039887 | Systematic variation of inter-trial rest length: the closest classic analogue of a varied-rest design. |
| Adams JA 1961. The second facet of forgetting: a review of warm-up decrement. *Psychol Bull* 58:257–273 | 10.1037/h0044798 | Review of warm-up decrement: a performance loss after rest that is recovered within a few trials. This motivates our restart term (b). |
| Eysenck HJ 1965. A three-factor theory of reminiscence. *Br J Psychol* 56:163–182 | 10.1111/j.2044-8295.1965.tb00956.x | Reminiscence explained by inhibition dissipation plus consolidation: the same two-process question asked 60 years ago. |
| Hull CL 1943. *Principles of Behavior* (book, no DOI) | — | Origin of "reactive inhibition". Not verified here; cite through Kimble 1949 or G&R 2022 if the book cannot be checked. |

Modern bridge papers:

| Paper | DOI | Why cite |
|---|---|---|
| Rickard TC et al. 2008. Sleep does not enhance motor sequence learning. *J Exp Psychol LMC* 34:834–842 | 10.1037/0278-7393.34.4.834 | Confounds (time of day, fatigue, averaging) that create apparent offline gains. |
| Pan SC, Rickard TC 2015. Sleep and motor learning: is there room for consolidation? *Psychol Bull* 141:812–834 | 10.1037/bul0000009 | Meta-analysis showing that massed-practice fatigue confounds offline gains. |
| Ariani G, Diedrichsen J 2019. Sequence learning is driven by improvements in motor planning. *J Neurophysiol* 121:2088–2100 | 10.1152/jn.00041.2019 | Planning of upcoming movements: the mechanism behind the preplanning restart term. |

## 4. Methods references (for Tasks 2–4)

| Paper | DOI | Used for |
|---|---|---|
| Raue A et al. 2009. Structural and practical identifiability analysis of partially observed dynamical models by exploiting the profile likelihood. *Bioinformatics* 25:1923–1929 | 10.1093/bioinformatics/btp358 | Definitions of structural and practical identifiability; profile likelihood. |
| Wilson RC, Collins AGE 2019. Ten simple rules for the computational modeling of behavioral data. *eLife* 8:e49547 | 10.7554/eLife.49547 | Parameter and model recovery as standard practice. |
| Myung JI, Pitt MA 2009. Optimal experimental design for model discrimination. *Psychol Rev* 116:499–518 | 10.1037/a0016104 | Design for model discrimination in psychology. |
| Atkinson AC, Fedorov VV 1975. The design of experiments for discriminating between two rival models. *Biometrika* 62:57–70 | 10.1093/biomet/62.1.57 | T-optimality (our D5). |
| Self SG, Liang KY 1987. Asymptotic properties of maximum likelihood estimators and likelihood ratio tests under nonstandard conditions. *JASA* 82:605–610 | 10.1080/01621459.1987.10478472 | Likelihood-ratio tests when the null lies on a boundary (κ = 0; W5). |

## 5. What this means for our claims

1. **Novelty.** Formal identifiability, optimal rest schedules and calibrated sample sizes for this question remain open as far as these searches show. Present the contribution as extending Gupta & Rickard (2024), who already found weak recovery and asked for discriminating designs.
2. **Restart effects (Task 1).** Das et al. 2025 and Ahmed et al. 2026 make preplanning and preparation time central, so the first sequence of a block cannot simply be dropped or scored without a model of it. This supports Task 1.
3. **Opposing evidence.** The neural evidence (Buch 2021, Jacobacci 2020, Dash 2025, Brooks 2026 review, the 2026 stimulation preprint) argues for an offline process. A behavioural non-identifiability result does not refute it. The discussion must say that and suggest how designs could be combined with neural measures.
4. **Unflattering for the offline account, but independent of us.** Das 2025 (no lasting benefit of breaks), G&R 2026 (no spacing benefit at test) and Ahmed 2025 (no effect of filling rests) all point the same way. Our human-data results should be compared with theirs without overstating agreement.
