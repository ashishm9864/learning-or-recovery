"""Plan 11, C: power of the recommended design when simulated studies are analysed exactly as the real data were.

Every simulated study goes through the whole pipeline of src.bootstrap4: pooled On_RI2_R1 and Hyb_RI2_R1 fits with
person-specific linear coefficients, a null world built from the study's OWN On fit (estimated dynamics, linear terms, noise SDs
and autocorrelation), B null data sets with resampled people, p = (1 + exceedances) / (B + 1). With B = 99 the test rejects at
5% if at most 4 null statistics reach the observed one, so the bootstrap of a study stops at the 5th exceedance.

    python -m src.pooled_power --pilot
    python -m src.pooled_power [--jobs 9]      # results/review2_pooled_power.csv, results/review2_pooled_power_draws.csv
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.stats import beta

from . import boot_variants as V
from . import bootstrap4 as B4
from . import design3 as D
from . import models as M
from . import simulate2 as S2
from .config import N_JOBS, RESULTS, SEED, SMOKE
from .design_review import REC, design

CK = RESULTS / "review_ckpt" / "pooled"
B = 2 if SMOKE else 99
#: (N, true gain in ms, factor on the person spread of the simulated people; the bootstrap always assumes 1) -> studies
CELLS = {(80, 0.0, 1.0): 120, (80, 50.0, 1.0): 120, (160, 0.0, 1.0): 120, (160, 50.0, 1.0): 120,
         (80, 0.0, 1.5): 120, (80, 50.0, 1.5): 120}
if SMOKE:
    CELLS = {(8, 50.0, 1.0): 2}


def simulate(d: dict, t: S2.Truth, n: int, spread: float, rng: np.random.Generator) -> tuple[list[M.Data], list[M.Data], float]:
    """One study: per-person series with the precision weights of the real analysis, the group means, and the true mean gain (ms)."""
    S, G, ms, K = [], [], [], len(d["arms"])
    for k, arm in enumerate(d["arms"]):
        s = D.simulate_arm(t, n // K + (1 if k < n % K else 0), arm, rng, spread)
        S += [M.Data(s["brk"], y, None, s["block"], f"{k}|{i}", s["pos"]) for i, y in enumerate(s["Y"])]
        G.append(S2.group_data(s))
        ms.append(s["ms"])
    return B4.reweight(S), G, float(np.concatenate(ms).mean())


def study(n: int, effect: float, spread: float, rep: int) -> dict:
    o = {**V.DEFAULT, "scale": "time"}
    on, hyb = V.pair(o)
    rng = np.random.default_rng([SEED, 111, n, int(effect), int(10 * spread), rep])
    S, G, true = simulate(design(REC), D.truth("T2", effect), n, spread, rng)
    r = V.fit_pair(S, o, rep, n_starts=4, n_screen=40)
    e = V.residuals(r["on"], S)
    ob = dict(theta=r["on"].theta, linear=r["on"].linear, sigma=[float(np.sqrt(np.nanmean(x**2))) for x in e], rho_ar=M.lag1(e, S))
    seeds = {on.name: [r["on"].theta], hyb.name: [r["hyb"].theta]}
    exceed, b, stop = 0, 0, int(0.05 * (B + 1)) if not SMOKE else B
    while b < B and exceed < stop:
        exceed += V.fit_pair(V.simulate_null(S, ob, o, rng), o, b, seeds)["lr"] >= r["lr"]
        b += 1
    g = S2.test_pairs(G, rep, pairs=("RI2",))[0]
    return dict(N=n, effect_ms=effect, spread=spread, rep=rep, lr=r["lr"], exceed=int(exceed), b_done=b, reject=bool(exceed < stop),
                ms_hat=S2.gain_ms_hat(r["hyb"], S), true_ms=true, lr_group=g["lr_RI2"], ms_hat_group=g["ms_RI2"], rho_ar=ob["rho_ar"],
                beta_mean=float(np.mean([c[2] for c in r["on"].linear])))


def _job(a: tuple) -> tuple[tuple, dict, float]:
    f = CK / "N{}_e{:.0f}_s{}_r{}.pkl".format(*a)
    t0 = time.time()
    if f.exists():
        return a, pickle.loads(f.read_bytes()), 0.0
    r = study(*a)
    f.write_bytes(pickle.dumps(r))
    return a, r, time.time() - t0


def summarise() -> pd.DataFrame:
    d = pd.DataFrame([pickle.loads(f.read_bytes()) for f in sorted(CK.glob("*.pkl"))])
    d = d.sort_values(["N", "effect_ms", "spread", "rep"])
    d.to_csv(RESULTS / "review2_pooled_power_draws.csv", index=False)
    rows = []
    for (n, e, s), g in d.groupby(["N", "effect_ms", "spread"]):
        x, k = int(g.reject.sum()), len(g)
        rows.append(dict(N=n, effect_ms=e, spread=s, studies=k, B=B, rejected=x, share=x / k,
                         lo=float(beta.ppf(0.025, x, k - x + 1)) if x else 0.0, hi=float(beta.ppf(0.975, x + 1, k - x)) if x < k else 1.0,
                         ms_hat_median=float(g.ms_hat.median()), ms_hat_group_median=float(g.ms_hat_group.median()), true_ms=float(g.true_ms.mean())))
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "review2_pooled_power.csv", index=False)
    return out


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("BOOT_JOBS", N_JOBS)))
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args(argv)
    CK.mkdir(parents=True, exist_ok=True)
    # one replicate of every cell in turn, so that a stopped run leaves balanced cells
    todo = [(*c, r) for r in range(max(CELLS.values())) for c, k in CELLS.items() if r < k]
    if a.pilot:
        todo = todo[: len(CELLS)]
    if not a.summarise:
        t0 = time.time()
        with ProcessPoolExecutor(a.jobs) as ex:
            futs = [ex.submit(_job, q) for q in todo]
            for k, fut in enumerate(as_completed(futs)):
                q, _, dt = fut.result()
                if a.pilot or (k + 1) % max(1, len(todo) // 60) == 0 or k + 1 == len(todo):
                    el = time.time() - t0
                    print(f"[{time.strftime('%H:%M:%S')}] pooled {k + 1}/{len(todo)} {q} {dt:.0f}s; elapsed {el / 60:.1f} min; "
                          f"ETA ~{el / (k + 1) * (len(todo) - k - 1) / 60:.1f} min", flush=True)
    if not a.pilot:
        print(summarise().to_string())


if __name__ == "__main__":
    main(sys.argv[1:])
