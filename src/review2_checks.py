"""Plan 11, E-H: smaller checks asked for by the second external review.

    E single   power of the three designs with one 10 s rest length, many studies (why two powers were below 5%)
    F scales   which response scale the residuals support (time, log time, speed)
    G size     the published micro-offline gain of Bonstrup et al. (2019) in ms, next to the 50 ms per 60 s used for planning
    H ranks    rank agreement of the Fisher ranking with simulated power at one fixed sample size

    python -m src.review2_checks [--jobs 9] [--only E F G H]      # results/review2_checks.json and review2_single.csv
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import beta, skew, spearmanr

from . import boot_variants as V
from . import bootstrap4 as B4
from . import design3 as D
from . import simulate2 as S2
from .config import N_JOBS, RESULTS, SEED, SMOKE, save_json

SINGLE = ("Bönstrup 2019", "Buch 2021", "ds006502 (Dash 2025)")
EFFECTS = (0.0, 50.0, 100.0)
N_STUDIES, CH = (4, 2) if SMOKE else (4000, 50)


# ---------------------------------------------------------------------------------- E
def _single_job(a: tuple) -> list[dict]:
    from .design_review import pair_lr, simulate
    study, e, c = a
    d = D.audit_designs()[study]
    rng = np.random.default_rng([SEED, 112, zlib.crc32(study.encode()), int(e), c])
    rows = []
    for i in range(CH):
        data, info = simulate(d, D.truth("T2", e), d["N"], rng)
        rows.append(dict(study=study, N=d["N"], effect_ms=e, chunk=c, i=i, lr=pair_lr(data, 1000 * c + i)[0], true_ms=info["true_ms"]))
    return rows


def single(jobs: int) -> dict:
    """Null studies are split in two halves: the 95th percentile of the first is the threshold, the second gives the false-alarm rate."""
    todo = [(s, e, c) for s in SINGLE for e in EFFECTS for c in range(N_STUDIES // CH)]
    t0 = time.time()
    with ProcessPoolExecutor(jobs) as ex:
        rows = []
        for k, r in enumerate(ex.map(_single_job, todo)):
            rows += r
            if (k + 1) % max(1, len(todo) // 20) == 0:
                el = time.time() - t0
                print(f"[{time.strftime('%H:%M:%S')}] single {k + 1}/{len(todo)}; ETA ~{el / (k + 1) * (len(todo) - k - 1) / 60:.1f} min", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "review2_single_draws.csv", index=False)
    out, rng = [], np.random.default_rng([SEED, 113])
    for s, g in d.groupby("study", sort=False):
        null = g[g.effect_ms == 0].lr.to_numpy()
        cal, chk = null[: len(null) // 2], null[len(null) // 2:]
        thr = float(np.quantile(cal, 0.95))
        # how much a power estimate moves when the threshold comes from only 400 null studies, as in the first audit
        t400 = np.quantile(rng.choice(null, (2000, min(400, len(null)))), 0.95, axis=1)
        for e in EFFECTS:
            v = chk if e == 0 else g[g.effect_ms == e].lr.to_numpy()
            x = int((v > thr).sum())
            p4 = (v[None, :] > t400[:, None]).mean(1)
            boot = [np.mean(rng.choice(v, len(v)) > np.quantile(rng.choice(cal, len(cal)), 0.95)) for _ in range(500)]
            out.append(dict(study=s, N=int(g.N.iloc[0]), effect_ms=e, studies=len(v), threshold=thr, share=x / len(v), se=float(np.std(boot)),
                            lo=float(beta.ppf(0.025, x, len(v) - x + 1)) if x else 0.0, hi=float(beta.ppf(0.975, x + 1, len(v) - x)),
                            share_thr400_q025=float(np.quantile(p4, 0.025)), share_thr400_q975=float(np.quantile(p4, 0.975)),
                            lr_median=float(np.median(v))))
    t = pd.DataFrame(out)
    t.to_csv(RESULTS / "review2_single.csv", index=False)
    return t.to_dict("records")


# ---------------------------------------------------------------------------------- F
def _scale_job(a: tuple) -> dict:
    """Fit the hybrid model on one scale; person-specific residual SDs; likelihood of the observed TIMES (Jacobian included)."""
    ds, scale = a
    o = {**V.DEFAULT, "scale": scale}
    S, T = V.for_opts(ds, o), V.for_opts(ds, V.DEFAULT)
    p = B4.observed(ds)["RI2"] if not SMOKE else None
    on, hyb = V.pair(o)
    seeds = {on.name: [p["theta"]], hyb.name: [p["hyb_theta"]]} if p else None
    r = V.fit_pair(S, o, 11, seeds, n_starts=3 if SMOKE else 12, n_screen=20 if SMOKE else 100)
    f, ll, slopes, sk, aft, kurt = r["hyb"], 0.0, [], [], [], []
    zs, fits = [], []
    for j, (s, t) in enumerate(zip(S, T)):
        k = s.w > 0
        mu, y, sec = f.predict(s, j)[k], s.y[k], t.y[k]
        e = y - mu
        sd = np.sqrt(np.mean(e**2))
        if not sd > 0 or k.sum() < 10:
            continue
        jac = {"time": 0.0, "logtime": -np.log(sec).sum(), "rate": (np.log(5.0) - 2 * np.log(sec)).sum()}[scale]
        ll += -0.5 * k.sum() * (np.log(2 * np.pi * sd**2) + 1) + jac
        zs.append(e / sd)
        fits.append(pd.Series(mu).rank(pct=True).to_numpy())
    z, u = np.concatenate(zs), np.concatenate(fits)
    sd_low, sd_high = float(np.std(z[u <= 1 / 3])), float(np.std(z[u > 2 / 3]))
    return dict(dataset=ds, scale=scale, n=len(z), people=len(zs), loglik_times=float(ll), skewness=float(skew(z)),
                sd_ratio_high_low=sd_high / sd_low, lr=r["lr"])


def scales(jobs: int) -> list[dict]:
    from .boot_variants import FIVE
    dss = FIVE[-1:] if SMOKE else FIVE
    with ProcessPoolExecutor(min(jobs, 15)) as ex:
        d = pd.DataFrame(ex.map(_scale_job, [(ds, s) for ds in dss for s in ("time", "logtime", "rate")]))
    d["loglik_minus_time"] = d.loglik_times - d.groupby("dataset").loglik_times.transform("first")
    d.to_csv(RESULTS / "review2_scales.csv", index=False)
    return d.to_dict("records")


# ---------------------------------------------------------------------------------- G
#: Bönstrup et al. (2019), Results: micro-offline gains summed over the 10 rests of early learning (trials 1-11), keypresses/s
BONSTRUP = dict(total_keys_per_s=2.69, sem=0.63, rests=10, trials=11, rest_s=10.0, keys=5)


def size() -> dict:
    """d(time per sequence) = 5 d(speed) / speed^2 at the mean early speed of ds006502, whose task is the same."""
    from .human import load
    d = load("openneuro_ds006502", False)
    d = d[d.use & (d.block <= BONSTRUP["trials"])]
    y = float(d.groupby("participant").y.median().mean())                       # s per sequence, early learning
    v = BONSTRUP["keys"] / y
    per_rest = BONSTRUP["total_keys_per_s"] / BONSTRUP["rests"]
    ms = 1000 * BONSTRUP["keys"] * (1 / v - 1 / (v + per_rest))
    t = D.truth("T2", 50.0).th
    from . import models as M
    frac10 = M.gain(t, 10.0) / M.gain(t, 60.0)
    return dict(early_s_per_sequence=y, early_keys_per_s=v, gain_keys_per_s_per_rest=per_rest, gain_ms_per_rest=ms,
                planned_60s_ms=50.0, planned_10s_ms=50.0 * frac10, planned_share_of_published=50.0 * frac10 / ms)


# ---------------------------------------------------------------------------------- H
def ranks() -> dict:
    v = json.loads((RESULTS / "task3_summary.json").read_text())
    n80 = v.get("validation", v)["fim_n80"]
    p = pd.read_csv(RESULTS / "task3_validation_power.csv")
    p = p[p.effect_ms == 50]
    out = {}
    for N, g in p.groupby("N"):
        for fam, h in g.groupby("family"):
            h = h[h.design.isin(n80)]
            r = spearmanr([-n80[q] for q in h.design], h.power_RI2)
            out[f"N{N}_{fam}"] = dict(rho=float(r.statistic), designs=len(h))
        m = g[g.design.isin(n80)].groupby("design").power_RI2.mean()
        out[f"N{N}_mean"] = dict(rho=float(spearmanr([-n80[q] for q in m.index], m).statistic), designs=len(m))
    return out


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("BOOT_JOBS", N_JOBS)))
    ap.add_argument("--only", nargs="+", default=list("EFGH"))
    a = ap.parse_args(argv)
    f = RESULTS / "review2_checks.json"
    out = json.loads(f.read_text()) if f.exists() else {}
    for q, k, fn in (("H", "ranks", ranks), ("G", "size", size), ("F", "scales", lambda: scales(a.jobs)), ("E", "single", lambda: single(a.jobs))):
        if q in a.only:
            out[k] = fn()
            save_json("review2_checks.json", out)
            print(f"[checks] {q} {k} done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
