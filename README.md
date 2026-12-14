# Learning or recovery? What short-rest experiments can and cannot show

People practising a finger sequence are often faster just after a short rest than just before it. This repository holds the code, analysis plans, results and manuscript of a study that asks whether such "micro-offline gains" can be told apart from recovery from a fatigue-like slowing (reactive inhibition) and from restart effects, which experiments could do it, and what five public data sets show.

- **Paper:** [paper/main.pdf](paper/main.pdf)
- **One page without jargon:** [docs/PLAIN_SUMMARY.md](docs/PLAIN_SUMMARY.md)
- **All results in tables:** [RESULTS_SUMMARY.md](RESULTS_SUMMARY.md)
- **What the code does, file by file:** [docs/CODEBASE.md](docs/CODEBASE.md)
- **Reviews of the draft and what was done about each point:** [docs/review.md](docs/review.md), [docs/review_response.md](docs/review_response.md), [docs/review2_response.md](docs/review2_response.md)

## Reproduce

Python 3.12.

```bash
python3.12 -m venv .venv
```
```bash
.venv/bin/python -m pip install -r requirements.txt
```
```bash
.venv/bin/python -m src.run_all
```

The full run takes about a day on 10 cores. Nearly all of it is simulations, bootstrap tests and model fits; these steps save checkpoints, so a stopped run continues where it was. Step timings are in `results/logs/`.

- `--smoke` runs every step with small counts and writes to `smoke/`, never to the real results. Use it to check that the pipeline works.
- `--skip-download` reuses the files in `data/raw/`.

The raw data are not in this repository. `src/data_fetch.py` downloads them from the Open Science Framework and OpenNeuro and checks their SHA-256 checksums. They belong to the original authors; see their pages for the terms of use.

**Without the full run.** The committed results files are enough to regenerate `results/paper_numbers.json`, the tables, the number check and `RESULTS_SUMMARY.md`. The raw simulation draws and the fit checkpoints (`results/task*_raw/`, `results/*_ckpt/`, `results/review_raw/`) are too large for git. Without them some figures cannot be redrawn, and `src.audit` reports the missing parts as failures.

## The paper

`paper/main.pdf` is built by the last steps of `run_all`, or alone with:

```bash
.venv/bin/python -m src.manuscript
```

It needs [tectonic](https://tectonic-typesetting.github.io), a single-binary LaTeX engine. The text is in `paper/main.src.tex`. Every number in it is read from `results/paper_numbers.json`, and `python -m src.check_numbers` fails if any other number appears. `paper/main.tex` is generated; do not edit it.

## Layout

| Path | Content |
|---|---|
| `analysis_plan/` | Analysis plans, each committed before its analysis was run, with dated addenda |
| `src/models.py` | The models, their likelihood and the fitting code |
| `src/data_fetch.py`, `src/data_preprocess.py`, `src/human.py` | Download with checksums, parsing and scoring, model-ready series |
| `src/rival_worlds.py`, `src/identifiability.py` | The idealised benchmark: models that mimic each other, Fisher information |
| `src/simulate2.py`, `src/design3.py` | Simulated studies with realistic people; the design search and the audit of published designs |
| `src/refit.py`, `src/fit_and_eval.py` | Fits to the human data |
| `src/bootstrap4.py`, `src/boot_variants.py` | The calibrated tests, and their repetition under other modelling choices |
| `src/design_review.py`, `src/power_errors.py`, `src/neural_predictors.py` | Further checks of the recommended design |
| `src/spread_own.py`, `src/pooled_power.py`, `src/review2_checks.py`, `src/exclusions.py` | Checks added after the second external review |
| `src/hier_sign.py`, `src/hier.py` | Hierarchical models for the size of the gain. Run, partly unfinished, and not part of the paper: the size is not identified |
| `src/figs/`, `src/tables.py`, `src/paper_numbers.py`, `src/manuscript.py` | Figures, tables, numbers and the PDF |
| `src/audit.py`, `tests/` | Automated checks of the results, and the test suite |
| `kit/`, `src/kit_*.py`, `docs/preregistration.md` | A browser version of the recommended experiment, its analysis and a draft preregistration (see `kit/README.md`) |
| `results/`, `figures/` | All computed results |

File names such as `task2_report.md` use the working names of the stages: Task 1 is the model comparison on human data, Task 2 the realistic simulations, Task 3 the design search and audit, Task 4 the calibrated tests (and hierarchical models that are no longer in the paper), and Task 8 the experiment kit.

## Use of AI

Claude (Anthropic) was used extensively in this work. It helped write and debug the analysis and simulation code, ran and summarised analyses, and drafted and edited the text of this paper. The author chose the research question and the public data sets, wrote part of the code, directed the analyses, decided which analyses and changes to adopt, and checked the final results and text. The author takes full responsibility for the content of this paper. All code, analysis plans and their commit history are public in this repository, so every step can be checked.

## Licence

Text, figures and results: CC BY 4.0. Code: MIT. See [LICENSE](LICENSE). To cite this work, see [CITATION.cff](CITATION.cff).
