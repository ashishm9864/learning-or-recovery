# Is the break learning or recovery?

Code and results for testing whether performance gains across short breaks in motor sequence learning reflect offline learning or recovery from reactive inhibition, and which break schedules can tell them apart.

Read [RESULTS_SUMMARY.md](RESULTS_SUMMARY.md) first.

## Reproduce

Python 3.12. The full run takes about 20 minutes on 8 or more cores.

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
| `results/`, `figures/` | All computed artifacts |

## Model choices

- Time per sequence is `y = y_inf + (y_0 - y_inf)(1 - S) + beta * I`. Practice raises skill `S` (rate `eta`) and inhibition `I` (rate `a`). A rest of `D` seconds adds `kappa (1 - S)(1 - exp(-D/tau_c))` to `S` and multiplies `I` by `exp(-D/tau_r)`.
- Inhibition saturates at 1, which fixes the scale shared by `a` and `beta`. With linear accrual that symmetry is exact, so `a` is set to 1.
- With one break length, `kappa` and `tau_c` count as one parameter in AIC and BIC.
- The random seed is fixed in `src/config.py`.

The data belong to the original authors; see their OSF pages for terms of use.
