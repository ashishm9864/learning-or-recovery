"""Plan 10, A and D: the calibrated likelihood-ratio test of G60 = 0 under other analysis choices.

The test is that of src.bootstrap4 (On_RI2_R1 against Hyb_RI2_R1, null data simulated from the fitted On model with
resampled people, person spread in eta and tau_r and AR(1) noise). Each variant changes one thing:

    train         training blocks only (the test after the long rest is removed)
    first_scored  first sequences scored, with the 4-MAD outlier rule
    free_start    the start-of-block term may be a benefit as well as a cost
    first_free    both
    spread05/15   person spread of eta and tau_r x 0.5 / x 1.5
    logtime/rate  other response scales
    gls           AR(1)-whitened likelihood, rho estimated in every data set

    python -m src.boot_variants --pilot        # time one chunk per variant and data set
    python -m src.boot_variants [--jobs 9]     # all; checkpoints in results/review_ckpt/boot/
    python -m src.boot_variants --summarise    # results/review_bootstrap.csv

A1 (the primary test at B = 1,000 in all five data sets) is ``python -m src.bootstrap4 --extend``.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import beta

from . import bootstrap4 as B4
from . import models as M
from . import simulate2 as S2
from .config import N_JOBS, RESULTS, SEED, SMOKE

CK = RESULTS / "review_ckpt" / "boot"
FIVE = B4.DATASETS
GR = ("gupta_rickard_2024", "gupta_rickard_2022")
DAS34 = tuple(f"das_2025_exp{e}-{c}" for e in (3, 4) for c in ("Repeating", "Nonrepeating"))
#: variant -> (data sets, B, settings)
V = {
    "train": (GR, 1000, dict(train=True)),
    "free_start": (FIVE, 400, dict(free=True)),
    "first_scored": (FIVE, 400, dict(first="rule")),
    "logtime": (FIVE, 400, dict(scale="logtime")),
    "gls": (FIVE, 400, dict(gls=True)),
    "spread15": (FIVE, 400, dict(spread=1.5)),
    "das34_first": (DAS34, 1000, dict(first="rule")),
    "das34_notfirst": (DAS34, 1000, dict()),
    "spread05": (FIVE, 400, dict(spread=0.5)),
    "first_free": (FIVE, 400, dict(first="rule", free=True)),
    "rate": (FIVE, 400, dict(scale="rate")),
}
CHUNK = 10
if SMOKE:
    V = {k: (d[-1:], 2, o) for k, (d, _, o) in V.items()}
    CHUNK = 2
DEFAULT = dict(train=False, free=False, first=False, scale="time", gls=False, spread=1.0)
FLOOR = {"time": 0.15, "rate": 0.15, "logtime": -np.inf}      # simulated responses cannot fall below this


def opts(v: str) -> dict:
    return {**DEFAULT, **V[v][2]}


def pair(o: dict) -> tuple[M.GModel, M.GModel]:
    out = []
    for learn in ("online", "hybrid"):
        m = M.GModel(learn, "RI2", 1, o["free"])
        M._REGISTRY.setdefault(m.name, m)
        out.append(m)
    return tuple(out)


@lru_cache(maxsize=None)
def series_for(ds: str, train: bool, first, scale: str) -> list[M.Data]:
    from .human import load
    from .refit import weighted
    base, _, cond = ds.partition("-")
    d = load(base, first)
    if cond:
        d = d[d.condition == cond]
    S, _, tr, _ = weighted(d, scale, bool(first))
    if train:
        out = []
        for s, t in zip(S, tr):
            n = int(np.flatnonzero(np.isin(s.block, list(t)))[-1]) + 1        # everything after the last training block goes
            s = s.masked(np.isin(s.block, list(t)))
            out.append(M.Data(s.brk[:n], np.where(s.w > 0, s.y, np.nan)[:n], s.w[:n], s.block[:n], s.label, s.pos[:n]))
        S = B4.reweight(out)
    return S[:10] if SMOKE else S


def residuals(f: M.GFit, S: list[M.Data]) -> list[np.ndarray]:
    return [np.where(s.w > 0, s.y - f.predict(s, j), np.nan) for j, s in enumerate(S)]


def fit_pair(S: list[M.Data], o: dict, seed: int, seeds: dict | None = None, n_starts: int = 2, n_screen: int = 20) -> dict:
    on, hyb = pair(o)
    kw = dict(n_starts=n_starts, retry=False, n_screen=n_screen)
    ar = 0.0
    if o["gls"]:
        f0 = M.gfit(on, S, o["scale"], n_starts, seed, seeds=(seeds or {}).get(on.name, []), n_screen=n_screen)
        ar = M.lag1(residuals(f0, S), S)
    f = M.gfit_all([on, hyb], S, o["scale"], seed=seed, extra_seeds=seeds or {}, ar=ar, **kw)
    a, b = f[on.name], f[hyb.name]
    return dict(lr=max(0.0, 2 * (a.nll - b.nll)), G60=b.theta["G60"], G10=M.gain(b.theta, 10.0), on=a, hyb=b, ar=ar)


def observed(ds: str, v: str) -> dict:
    """Fits to the real data; they define the null world. Started from the primary fit as well as from random points."""
    f = CK / f"obs_{ds}_{v}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    o = opts(v)
    S = series_for(ds, o["train"], o["first"], o["scale"])
    on, hyb = pair(o)
    seeds = {}
    if ds in FIVE and (B4.CK / f"obs_{ds}.pkl").exists():
        p = B4.observed(ds)["RI2"]
        seeds = {on.name: [p["theta"]], hyb.name: [p["hyb_theta"]]}
    r = fit_pair(S, o, 11, seeds, n_starts=3 if SMOKE else 12, n_screen=20 if SMOKE else 100)
    res = residuals(r["on"], S)
    out = dict(lr=r["lr"], G60=r["G60"], G10=r["G10"], theta=r["on"].theta, hyb_theta=r["hyb"].theta, linear=r["on"].linear,
               hyb_linear=r["hyb"].linear, sigma=[float(np.sqrt(np.nanmean(e**2))) for e in res], rho_ar=M.lag1(res, S),
               n=len(S), n_obs=r["on"].n, ar=r["ar"], agree=(r["on"].n_agree, r["hyb"].n_agree))
    CK.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(out))
    return out


def simulate_null(S: list[M.Data], ob: dict, o: dict, rng: np.random.Generator) -> list[M.Data]:
    """As src.bootstrap4.simulate_null, for any scale, model pair and spread factor."""
    on, _ = pair(o)
    sp = S2.calibration()["spread"]["between_sd_log"]
    out = []
    for i in rng.integers(0, len(S), len(S)):
        s, th = S[i], dict(ob["theta"])
        for q, lo, hi in (("eta", 1e-9, 0.5), ("tau_r", 0.5, 1000.0)):
            th[q] = float(np.clip(th[q] * np.exp(o["spread"] * sp[q] * rng.standard_normal()), lo, hi))
        mu = M.gpredict(on, th, ob["linear"][i], s.brk, s.pos, o["scale"])
        y = np.maximum(mu + S2.ar1_series(s.block, ob["sigma"][i], ob["rho_ar"], rng), FLOOR[o["scale"]])
        out.append(M.Data(s.brk, np.where(s.w > 0, y, np.nan), None, s.block, s.label, s.pos))
    return B4.reweight(out)


def _job(a: tuple) -> tuple[str, list[dict], float]:
    v, ds, b0 = a
    key = f"{v}_{ds}_{b0}"
    f = CK / f"{key}.pkl"
    if f.exists():
        return key, pickle.loads(f.read_bytes()), 0.0
    t0, o = time.time(), opts(v)
    S, ob = series_for(ds, o["train"], o["first"], o["scale"]), observed(ds, v)
    on, hyb = pair(o)
    rows = []
    for b in range(b0, b0 + CHUNK):
        rng = np.random.default_rng([SEED, 10, zlib.crc32(ds.encode()), zlib.crc32(v.encode()), b])
        r = fit_pair(simulate_null(S, ob, o, rng), o, b, {on.name: [ob["theta"]], hyb.name: [ob["hyb_theta"]]})
        rows.append(dict(variant=v, dataset=ds, b=b, lr=r["lr"], G60=r["G60"], ar=r["ar"]))
    f.write_bytes(pickle.dumps(rows))
    return key, rows, time.time() - t0


def _obs_job(a: tuple) -> None:
    observed(*a)


def run(jobs: int, only: list[str] | None = None, pilot: bool = False) -> None:
    CK.mkdir(parents=True, exist_ok=True)
    vs = [v for v in V if not only or v in only]
    t0 = time.time()
    with ProcessPoolExecutor(jobs) as ex:
        list(ex.map(_obs_job, [(ds, v) for v in vs for ds in V[v][0]]))
    print(f"[variants] observed fits done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    todo = [(v, ds, b0) for v in vs for ds in V[v][0] for b0 in range(0, V[v][1], CHUNK)]
    if pilot:
        todo = [(v, ds, 0) for v in vs for ds in V[v][0]]
    todo = [a for a in todo if not (CK / f"{a[0]}_{a[1]}_{a[2]}.pkl").exists()]
    t0 = time.time()
    print(f"[variants] {len(todo)} chunks of {CHUNK} null data sets on {jobs} workers", flush=True)
    secs = {}
    with ProcessPoolExecutor(jobs) as ex:
        futs = {ex.submit(_job, a): a for a in todo}
        for k, fut in enumerate(as_completed(futs)):
            key, _, dt = fut.result()
            secs[futs[fut][:2]] = dt
            if pilot or (k + 1) % max(1, len(todo) // 60) == 0 or k + 1 == len(todo):
                el = time.time() - t0
                print(f"[{time.strftime('%H:%M:%S')}] variants {k + 1}/{len(todo)} {key} {dt:.0f}s; elapsed {el / 60:.1f} min; "
                      f"ETA ~{el / (k + 1) * (len(todo) - k - 1) / 60:.1f} min", flush=True)
    if pilot:
        tot = {v: sum(secs.get((v, ds), 0) * V[v][1] / CHUNK for ds in V[v][0]) / 3600 for v in vs}
        for v, h in tot.items():
            print(f"  {v:15s} {h:5.1f} CPU-h")
        print(f"[variants] projected {sum(tot.values()):.1f} CPU-h, ~{sum(tot.values()) / jobs:.1f} h on {jobs} workers", flush=True)


def holm(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Holm-adjusted p values and the multiplier each raw p received."""
    p = np.asarray(p, float)
    order, k = np.argsort(p, kind="stable"), len(p)
    adj, mult = np.empty(k), np.empty(k)
    cur = 0.0
    for i, j in enumerate(order):
        cur = max(cur, min(1.0, (k - i) * p[j]))
        adj[j], mult[j] = cur, k - i
    return adj, mult


def gains(ob: dict) -> dict:
    """The fitted gains over 10 and 60 s in units of the response (s, log s or keys/s), after the first block of 10 sequences: G x mean(A) x U (as simulate2.gain_ms_hat).
    Needed because the fraction G means little when the fitted gap A is very large (learning without a visible floor)."""
    if "hyb_linear" not in ob:
        return {}
    size = float(np.atleast_2d(np.asarray(ob["hyb_linear"], float))[:, 1].mean()) * (1 - ob["hyb_theta"]["eta"]) ** 9
    return dict(gain10=ob["G10"] * size, gain60=ob["G60"] * size)


def table(draws: pd.DataFrame, obs: dict) -> pd.DataFrame:
    """One row per (variant, data set): observed LR, null quantiles, p, exact Monte Carlo interval, Holm within variant."""
    rows = []
    for (v, ds), g in draws.groupby(["variant", "dataset"], sort=False):
        ob, B = obs[(v, ds)], len(g)
        x = int((g.lr >= ob["lr"]).sum())
        rows.append(dict(variant=v, dataset=ds, n=ob["n"], B=B, lr_obs=ob["lr"], lr_null_median=float(g.lr.median()),
                         lr_null_q95=float(g.lr.quantile(0.95)), lr_null_max=float(g.lr.max()), n_exceed=x, p=(1 + x) / (B + 1),
                         p_mc_lo=float(beta.ppf(0.025, x, B - x + 1)) if x else 0.0,
                         p_mc_hi=float(beta.ppf(0.975, x + 1, B - x)) if x < B else 1.0,
                         G60_obs=ob["G60"], G10_obs=ob["G10"], null_rho_ar=ob["rho_ar"], **gains(ob)))
    out = pd.DataFrame(rows)
    for v, i in out.groupby("variant", sort=False).groups.items():
        adj, mult = holm(out.loc[i, "p"].to_numpy())
        out.loc[i, "p_holm"] = adj
        out.loc[i, "p_holm_mc_hi"] = np.maximum(adj, np.minimum(1.0, mult * out.loc[i, "p_mc_hi"].to_numpy()))
    return out


def summarise() -> pd.DataFrame:
    rows, obs = [], {}
    for v in V:
        for ds in V[v][0]:
            r = [q for b0 in range(0, V[v][1], CHUNK) if (f := CK / f"{v}_{ds}_{b0}.pkl").exists() for q in pickle.loads(f.read_bytes())]
            if r:
                rows += r
                obs[(v, ds)] = observed(ds, v)
    d = pd.DataFrame(rows).sort_values(["variant", "dataset", "b"])
    d.to_csv(RESULTS / "review_bootstrap_draws.csv", index=False)
    out = table(d, obs)
    out.to_csv(RESULTS / "review_bootstrap.csv", index=False)
    return out


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("BOOT_JOBS", N_JOBS)))
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args(argv)
    if not a.summarise:
        run(a.jobs, a.only, a.pilot)
    if not a.pilot:
        print(summarise().to_string())


if __name__ == "__main__":
    main(sys.argv[1:])
