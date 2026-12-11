# Is the break learning or recovery?

Code and results for testing whether performance gains across short breaks in motor sequence learning reflect offline learning or recovery from reactive inhibition, and which break schedules can tell them apart.

Read [RESULTS_SUMMARY.md](RESULTS_SUMMARY.md) first.

## Reproduce

Python 3.12. The full run takes many hours on 8 or more cores, mostly the Task 2–4 simulations and the hierarchical fits (step timings are in `results/logs/`); `--smoke` checks the whole pipeline in under 10 minutes.

```bash
python3.12 -m venv .venv
```
```bash
.venv/bin/python -m pip install -r requirements.txt
```
```bash
.venv/bin/python -m src.run_all
```

`--skip-download` reuses the files in `data/raw/`. `--smoke` runs every step with small counts in about 2–5 minutes and writes to `smoke/`, never to the real results. Output of every step goes to `results/logs/`. All simulation and bootstrap counts are set in `COUNTS` in `src/config.py`. See `docs/CODEBASE.md` for what the code does.

**What a clean clone can check without the full run** (tested on 10 Dec 2026 in Task 7):
- `--smoke --skip-download` passes every step and the test suite.
- Preprocessing gives byte-identical processed data from the raw files.
- In full mode, the calibration and Benchmark 1 rerun byte-identical.
- Regenerating `results/paper_numbers.json`, the tables, the number check and `RESULTS_SUMMARY.md` from the committed results gives identical files.

The raw simulation draws and fit checkpoints (`results/task*_raw/` and `results/task*_ckpt/`, about 570 MB) are too large for git. Without them, Figures 2 and 3 cannot be redrawn, and `src.audit` reports the missing parts as failures. Run the full pipeline first, or take these folders from the Zenodo archive of this repository.

## Building the paper

`paper/main.pdf` is built by the last steps of `run_all`, or alone with:

```bash
.venv/bin/python -m src.manuscript
```

It needs [tectonic](https://tectonic-typesetting.github.io), a single-binary LaTeX engine (for example `brew install tectonic` or `conda install -c conda-forge tectonic`, or put the binary at `.tools/bin/tectonic`). The first build downloads the LaTeX packages it needs. The text is written in `paper/main.src.tex`; every number in it is read from `results/paper_numbers.json`, and `python -m src.check_numbers` fails if any other number appears. Never edit `paper/main.tex`, which is generated.

## Layout

| Path | Content |
|---|---|
| `src/models.py` | The five models, variants, exact gradients, multi-start fitting |
| `src/identifiability.py` | Fisher information, profiles, optimal designs, recovery simulations |
| `src/rival_worlds.py` | Benchmark 1 |
| `src/data_fetch.py`, `src/data_preprocess.py`, `src/human.py` | OSF download with checksums, parsing and QC, model-ready series |
| `src/calibrate.py` | Noise levels for the simulations, estimated from human data |
| `src/fit_and_eval.py` | Human fits, held-out prediction, bootstraps, control models |
| `src/plots.py`, `src/audit.py`, `src/summarise.py` | Figures, automated audit, summary |
| `kit/`, `src/kit_*.py`, `docs/preregistration.md` | Task 8: browser task for the recommended experiment, its analysis, synthetic-data checks and a draft preregistration (see `kit/README.md`) |
| `results/`, `figures/` | All computed artifacts |

## Model choices

- Time per sequence is `y = y_inf + (y_0 - y_inf)(1 - S) + beta * I`. Practice raises skill `S` (rate `eta`) and inhibition `I` (rate `a`). A rest of `D` seconds adds `kappa (1 - S)(1 - exp(-D/tau_c))` to `S` and multiplies `I` by `exp(-D/tau_r)`.
- Inhibition saturates at 1, which fixes the scale shared by `a` and `beta`. With linear accrual that symmetry is exact, so `a` is set to 1.
- With one break length, `kappa` and `tau_c` count as one parameter in AIC and BIC.
- The random seed is fixed in `src/config.py`.

The data belong to the original authors; see their OSF pages for terms of use.
