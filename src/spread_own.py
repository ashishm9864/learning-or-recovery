"""Plan 11, D: how much people differ in eta and tau_r, estimated in each data set by itself.

The same recipe as src.simulate2.calibrate (which uses G&R 2024 only): fit On_RI1_R1 to every person, take the robust SD of
the log estimates that are not at a bound, and subtract the variance that estimation error alone produces (people simulated
from the pooled fit of the data set, all with the same eta and tau_r, refitted in the same way).

    python -m src.spread_own [--jobs 9]        # results/review2_spread.json, results/review2_spread_people.csv
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import bootstrap4 as B4
from . import models as M
from . import simulate2 as S2
from .config import N_JOBS, RESULTS, SEED, SMOKE, save_json

MODEL = "On_RI1_R1"
INSIDE = {"eta": (1e-6, 0.45), "tau_r": (0.6, 900.0)}     # as in simulate2.calibrate
N_SIM = 6 if SMOKE else 300
MIN_OBS = 15                                              # scored sequences needed to fit one person (9 parameters)


def _fit(d: M.Data, seed: int) -> dict:
    f = M.gfit(M.gmodel(MODEL), M.Data(d.brk, np.where(d.w > 0, d.y, np.nan), None, d.block, pos=d.pos), "time", n_starts=6, seed=seed)
    return {q: f.theta[q] for q in INSIDE}


def _real(a):
    ds, i = a
    return dict(dataset=ds, kind="real", i=i, **_fit(B4.real_series(ds)[i], i))


def _sim(a):
    ds, i, ob = a
    S = B4.real_series(ds)
    rng = np.random.default_rng([SEED, 11, zlib.crc32(ds.encode()), i])
    ok = [j for j, s in enumerate(S) if (s.w > 0).sum() >= MIN_OBS]
    j = int(rng.choice(ok))
    s, m = S[j], M.gmodel(MODEL)
    y = M.gpredict(m, ob["theta"], ob["linear"][j], s.brk, s.pos) + S2.ar1_series(s.block, ob["sigma"][j], ob["rho_ar"], rng)
    return dict(dataset=ds, kind="simulated", i=i, **_fit(M.Data(s.brk, np.where(s.w > 0, y, np.nan), None, s.block, pos=s.pos), i))


def sd_log(v: np.ndarray, lo: float, hi: float) -> float:
    v = np.asarray(v, float)
    return S2._robust_sd(np.log(v[(v > lo) & (v < hi)]))


def summarise(P: pd.DataFrame) -> dict:
    out = {}
    for ds, g in P.groupby("dataset", sort=False):
        r, s = g[g.kind == "real"], g[g.kind == "simulated"]
        o = {q: sd_log(r[q], *INSIDE[q]) for q in INSIDE}
        e = {q: sd_log(s[q], *INSIDE[q]) for q in INSIDE}
        b = {q: float(np.sqrt(max(0.0, o[q] ** 2 - e[q] ** 2))) if np.isfinite(o[q]) and np.isfinite(e[q]) else 0.0 for q in INSIDE}
        out[ds] = dict(n=len(r), inside={q: float(r[q].between(*INSIDE[q], inclusive="neither").mean()) for q in INSIDE},
                       observed_sd_log={q: v if np.isfinite(v) else None for q, v in o.items()},
                       estimation_sd_log={q: v if np.isfinite(v) else None for q, v in e.items()}, between_sd_log=b)
    return out


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("BOOT_JOBS", N_JOBS)))
    a = ap.parse_args(argv)
    t0, dss = time.time(), B4.DATASETS[-1:] if SMOKE else B4.DATASETS
    real = [(ds, i) for ds in dss for i, s in enumerate(B4.real_series(ds)) if (s.w > 0).sum() >= MIN_OBS]
    sim = [(ds, i, B4.observed(ds)["RI1"]) for ds in dss for i in range(N_SIM)] if not SMOKE else []
    if SMOKE:
        S = B4.real_series(dss[0])
        f = M.gfit(M.gmodel(MODEL), S, n_starts=2, n_screen=10)
        sim = [(dss[0], i, dict(theta=f.theta, linear=f.linear, sigma=[0.1] * len(S), rho_ar=0.4)) for i in range(N_SIM)]
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(_real, real, chunksize=4)) + list(ex.map(_sim, sim, chunksize=4))
    P = pd.DataFrame(rows)
    P.to_csv(RESULTS / "review2_spread_people.csv", index=False)
    save_json("review2_spread.json", summarise(P))
    print(f"[spread] done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
