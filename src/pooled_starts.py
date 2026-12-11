"""Exploratory (plan 09): is the likelihood ratio of the calibrated tests the same when both models get 40 starts?

    python -m src.pooled_starts    -> results/pooled_starts_check.json (about 1.5 min)
"""
from __future__ import annotations

import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

from . import bootstrap4 as B4
from . import models as M
from .config import RESULTS, SMOKE

N_STARTS, N_SCREEN = (2, 20) if SMOKE else (40, 300)


def _job(ds: str) -> dict:
    warnings.simplefilter("ignore")
    ob, S, t0 = B4.observed(ds)["RI2"], B4.real_series(ds), time.time()
    on, hyb = (B4._gm(m) for m in B4.PAIRS["RI2"])
    a = M.gfit(on, S, "time", n_starts=N_STARTS, seed=77, seeds=[ob["theta"]], n_screen=N_SCREEN)
    b = M.gfit(hyb, S, "time", n_starts=N_STARTS, seed=78, seeds=[ob["hyb_theta"], {**a.theta, "G60": 0.01, "s": 0.5}], n_screen=N_SCREEN)
    return dict(dataset=ds, lr_paper=ob["lr"], lr_many=2 * (a.nll - b.nll), on_gain=ob["nll_on"] - a.nll,
                hyb_gain=ob["nll_hyb"] - b.nll, G60_paper=ob["G60"], G60_many=b.theta["G60"], secs=round(time.time() - t0))


def main() -> None:
    sets = [d for d in B4.DATASETS if (B4.CK / f"obs_{d}.pkl").exists()]
    with ProcessPoolExecutor(5) as ex:
        out = list(ex.map(_job, sets))
    (RESULTS / "pooled_starts_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
