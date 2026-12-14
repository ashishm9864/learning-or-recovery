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

Plan 11 adds (results/review2_bootstrap.csv):

    lof           the hybrid model is the null model, tested against (i) the hybrid in which RI and the start-of-block
                  term may have either sign for each person, (ii) free offsets per condition and block, (iii) free
                  offsets per condition and position in the block
    both_free     On against Hyb, both with either sign allowed for RI and the start-of-block term
    countdown0    Das Exps 1 and 2, the 3 s countdown before a test counted as no rest
    das1_all      Das Exp. 1 with all 85 participants (no minimum number of usable training sequences)
    gr22_single   G&R 2022 without the second session stored under one ID
    spread_own    person spread of eta and tau_r estimated in the data set itself (src.spread_own)

A1 (the primary test at B = 1,000 in all five data sets) is ``python -m src.bootstrap4 --extend``.
"""
from __future__ import annotations

import argparse
import json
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
DAS12 = ("das_2025_exp1", "das_2025_exp2")
#: plan 11; same machinery, separate output files
PLAN11 = {
    "lof": (FIVE, 400, dict(lof=True)),
    "both_free": (FIVE, 400, dict(free=True, free_ri=True)),
    "countdown0": (DAS12, 1000, dict(cd0=True)),
    "das1_all": (DAS12[:1], 1000, dict(who="all")),
    "gr22_single": (GR[1:], 1000, dict(who="single")),
    "spread_own": (FIVE, 400, dict(spread="own")),
}
PLAN10 = tuple(V)
V.update(PLAN11)
CHUNK = 10
if SMOKE:
    V = {k: (d[-1:], 2, o) for k, (d, _, o) in V.items()}
    CHUNK = 2
DEFAULT = dict(train=False, free=False, first=False, scale="time", gls=False, spread=1.0, free_ri=False, lof=False, cd0=False, who=None)
FLOOR = {"time": 0.15, "rate": 0.15, "logtime": -np.inf}      # simulated responses cannot fall below this


def opts(v: str) -> dict:
    return {**DEFAULT, **V[v][2]}


def pair(o: dict) -> tuple[M.GModel, M.GModel]:
    """(null model, larger model)"""
    out = []
    spec = [("hybrid", False, False), ("hybrid", True, True)] if o["lof"] else [(q, o["free"], o["free_ri"]) for q in ("online", "hybrid")]
    for learn, fs, fr in spec:
        m = M.GModel(learn, "RI2", 1, fs, fr)
        M._REGISTRY.setdefault(m.name, m)
        out.append(m)
    return tuple(out)


def _all_das1() -> pd.DataFrame:
    """Das Exp. 1 without the minimum of usable training sequences (only people with at least one usable sequence)."""
    from .data_preprocess import apply_qc, load_das
    d, _ = apply_qc(load_das({}), {"das_2025_exp1": 0})
    d = d[d.participant.isin(d.participant[d.use].unique())]
    return d.sort_values(["condition", "participant", "block", "pos"]).reset_index(drop=True)


@lru_cache(maxsize=None)
def series_for(ds: str, train: bool, first, scale: str, cd0: bool = False, who: str | None = None) -> list[M.Data]:
    from .human import load
    from .refit import weighted
    base, _, cond = ds.partition("-")
    d = _all_das1() if who == "all" else load(base, first)
    if who == "single":
        d = d[~d.participant.str.endswith("_s2")]
    if cond:
        d = d[d.condition == cond]
    S, strata, tr, _ = weighted(d, scale, bool(first))
    S = [M.Data(np.where(cd0 & (s.brk == 3.0), 0.0, np.where(cd0 & (s.brk == 303.0), 300.0, s.brk)), np.where(s.w > 0, s.y, np.nan),
                s.w, s.block, f"{c}|{s.label}", s.pos) for s, c in zip(S, strata)]
    if train:
        out = []
        for s, t in zip(S, tr):
            n = int(np.flatnonzero(np.isin(s.block, list(t)))[-1]) + 1        # everything after the last training block goes
            s = s.masked(np.isin(s.block, list(t)))
            out.append(M.Data(s.brk[:n], np.where(s.w > 0, s.y, np.nan)[:n], s.w[:n], s.block[:n], s.label, s.pos[:n]))
        S = B4.reweight(out)
    return S[:10] if SMOKE else S


def for_opts(ds: str, o: dict) -> list[M.Data]:
    return series_for(ds, o["train"], o["first"], o["scale"], o["cd0"], o["who"])


def offsets(e: list[np.ndarray], S: list[M.Data]) -> dict:
    """Systematic misfit left in the residuals ``e``: weighted mean residual per condition and block, and per condition and
    position in the block (positions after the 10th together). ``t_block`` / ``t_pos`` = sum of (weighted mean)^2 x weight
    / residual variance: the fall in the chi-square when each cell gets its own offset and nothing else is refitted."""
    d = pd.concat([pd.DataFrame(dict(c=s.label.split("|")[0], block=s.block, pos=np.minimum(s.pos, 11), w=s.w, we=s.w * np.nan_to_num(r),
                                     wee=s.w * np.nan_to_num(r) ** 2))[s.w > 0] for r, s in zip(e, S)])
    s2 = d.wee.sum() / len(d)
    out = {}
    for q in ("block", "pos"):
        g = d.groupby(["c", q])[["w", "we"]].sum()
        out[f"t_{q}"] = float((g.we**2 / g.w).sum() / s2)
        m = (g.we / g.w).rename("ms") * 1000
        out[f"prof_{q}"] = m.reset_index().rename(columns={q: "cell"}).to_dict("list")
    return out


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
    out = dict(lr=max(0.0, 2 * (a.nll - b.nll)), G60=b.theta["G60"], G10=M.gain(b.theta, 10.0), on=a, hyb=b, ar=ar)
    if o["lof"]:
        out.update(offsets(residuals(a, S), S))
    return out


def observed(ds: str, v: str) -> dict:
    """Fits to the real data; they define the null world. Started from the primary fit as well as from random points."""
    f = CK / f"obs_{ds}_{v}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    o = opts(v)
    S = for_opts(ds, o)
    on, hyb = pair(o)
    seeds = {}
    if ds in FIVE and (B4.CK / f"obs_{ds}.pkl").exists():
        p = B4.observed(ds)["RI2"]
        seeds = {on.name: [p["hyb_theta" if o["lof"] else "theta"]], hyb.name: [p["hyb_theta"]]}
    r = fit_pair(S, o, 11, seeds, n_starts=3 if SMOKE else 12, n_screen=20 if SMOKE else 100)
    res = residuals(r["on"], S)
    out = dict(lr=r["lr"], G60=r["G60"], G10=r["G10"], theta=r["on"].theta, hyb_theta=r["hyb"].theta, linear=r["on"].linear,
               hyb_linear=r["hyb"].linear, sigma=[float(np.sqrt(np.nanmean(e**2))) for e in res], rho_ar=M.lag1(res, S),
               n=len(S), n_obs=r["on"].n, ar=r["ar"], agree=(r["on"].n_agree, r["hyb"].n_agree),
               **{q: r[q] for q in ("t_block", "t_pos", "prof_block", "prof_pos") if q in r})
    CK.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(out))
    return out


def _spread(o: dict, ds: str | None) -> dict:
    """SD of log eta and log tau_r between people: that of G&R 2024, or the data set's own (plan 11)."""
    if o["spread"] != "own":
        return S2.calibration()["spread"]["between_sd_log"]
    d = json.loads((RESULTS / "review2_spread.json").read_text())
    return d[ds if ds in d else next(iter(d))]["between_sd_log"]


def simulate_null(S: list[M.Data], ob: dict, o: dict, rng: np.random.Generator, ds: str | None = None) -> list[M.Data]:
    """As src.bootstrap4.simulate_null, for any scale, model pair and spread factor. When the null model has an offline gain
    (``lof``), people differ in it as in the simulated studies: factor exp(sd_eta z - sd_eta^2 / 2)."""
    on, _ = pair(o)
    sp = {q: (1.0 if isinstance(o["spread"], str) else o["spread"]) * v for q, v in _spread(o, ds).items()}
    out = []
    for i in rng.integers(0, len(S), len(S)):
        s, th = S[i], dict(ob["theta"])
        for q, lo, hi in (("eta", 1e-9, 0.5), ("tau_r", 0.5, 1000.0)):
            th[q] = float(np.clip(th[q] * np.exp(sp[q] * rng.standard_normal()), lo, hi))
        if o["lof"]:
            th["G60"] = float(min(th["G60"] * np.exp(sp["eta"] * rng.standard_normal() - sp["eta"] ** 2 / 2), 0.9))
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
    S, ob = for_opts(ds, o), observed(ds, v)
    on, hyb = pair(o)
    rows = []
    for b in range(b0, b0 + CHUNK):
        rng = np.random.default_rng([SEED, 10, zlib.crc32(ds.encode()), zlib.crc32(v.encode()), b])
        r = fit_pair(simulate_null(S, ob, o, rng, ds), o, b, {on.name: [ob["theta"]], hyb.name: [ob["hyb_theta"]]})
        rows.append(dict(variant=v, dataset=ds, b=b, lr=r["lr"], G60=r["G60"], ar=r["ar"], **{q: r[q] for q in ("t_block", "t_pos") if q in r}))
    f.write_bytes(pickle.dumps(rows))
    return key, rows, time.time() - t0


def _obs_job(a: tuple) -> None:
    observed(*a)


def run(jobs: int, only: list[str] | None = None, pilot: bool = False, plan: int = 10) -> None:
    CK.mkdir(parents=True, exist_ok=True)
    vs = [v for v in V if (v in only if only else (v in PLAN10) == (plan == 10))]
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


def lof_table(draws: pd.DataFrame, obs: dict) -> pd.DataFrame:
    """The three lack-of-fit tests of the hybrid model, Holm over data sets within each test, and the size of the misfit."""
    rows = []
    for stat, label in (("lr", "either sign"), ("t_block", "block offsets"), ("t_pos", "position offsets")):
        sub = []
        for ds, g in draws[draws.variant == "lof"].groupby("dataset", sort=False):
            ob, B = obs[("lof", ds)], len(g)
            x = int((g[stat] >= ob[stat]).sum())
            prof = np.abs(ob["prof_block" if stat == "t_block" else "prof_pos"]["ms"]) if stat != "lr" else np.array([np.nan])
            sub.append(dict(test=label, dataset=ds, n=ob["n"], B=B, stat_obs=ob[stat], null_median=float(g[stat].median()),
                            null_q95=float(g[stat].quantile(0.95)), null_max=float(g[stat].max()), n_exceed=x, p=(1 + x) / (B + 1),
                            rms_offset_ms=float(np.sqrt(np.mean(prof**2))), max_offset_ms=float(prof.max())))
        adj, _ = holm(np.array([r["p"] for r in sub]))
        rows += [dict(r, p_holm=float(a)) for r, a in zip(sub, adj)]
    return pd.DataFrame(rows)


def family_holm(t: pd.DataFrame) -> pd.DataFrame:
    """Plan 11: a variant run on only some of the five data sets keeps the family of five (the others enter with their primary p)."""
    f = RESULTS / "task4_bootstrap_ext.csv"
    if SMOKE or not f.exists():
        return t
    e = pd.read_csv(f)
    prim = e[(e.pair == "RI2") & e.spread].set_index("dataset").p_boot
    for v, i in t.groupby("variant", sort=False).groups.items():
        if len(i) < len(FIVE):
            p = {**prim.to_dict(), **t.loc[i].set_index("dataset").p.to_dict()}
            adj, mult = (dict(zip(p, x)) for x in holm(np.array(list(p.values()))))
            t.loc[i, "p_holm"] = [adj[ds] for ds in t.loc[i, "dataset"]]
            t.loc[i, "p_holm_mc_hi"] = [max(adj[ds], min(1.0, mult[ds] * hi)) for ds, hi in zip(t.loc[i, "dataset"], t.loc[i, "p_mc_hi"])]
    return t


def summarise(plan: int = 10) -> pd.DataFrame:
    rows, obs = [], {}
    for v in [q for q in V if (q in PLAN10) == (plan == 10)]:
        for ds in V[v][0]:
            r = [q for b0 in range(0, V[v][1], CHUNK) if (f := CK / f"{v}_{ds}_{b0}.pkl").exists() for q in pickle.loads(f.read_bytes())]
            if r:
                rows += r
                obs[(v, ds)] = observed(ds, v)
    d = pd.DataFrame(rows).sort_values(["variant", "dataset", "b"])
    if plan == 11:
        d.to_csv(RESULTS / "review2_bootstrap_draws.csv", index=False)
        if "lof" in set(d.variant):
            lof_table(d, obs).to_csv(RESULTS / "review2_lof.csv", index=False)
            b = {ds: np.array([c[2] for c in obs[("lof", ds)]["hyb_linear"]]) for ds in V["lof"][0] if ("lof", ds) in obs}     # RI weights, signs free
            pd.DataFrame([dict(dataset=ds, n=len(x), share_negative=float((x < 0).mean()), median_beta=float(np.median(x))) for ds, x in b.items()]
                         ).to_csv(RESULTS / "review2_signs.csv", index=False)
            pd.concat([pd.DataFrame(obs[("lof", ds)][f"prof_{q}"]).assign(dataset=ds, kind=q) for ds in V["lof"][0] for q in ("block", "pos")
                       if ("lof", ds) in obs]).to_csv(RESULTS / "review2_lof_offsets.csv", index=False)
        out = family_holm(table(d[d.variant != "lof"], obs))
        out.to_csv(RESULTS / "review2_bootstrap.csv", index=False)
        return out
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
    ap.add_argument("--plan", type=int, default=10, choices=(10, 11))
    a = ap.parse_args(argv)
    if not a.summarise:
        run(a.jobs, a.only, a.pilot, a.plan)
    if not a.pilot:
        print(summarise(a.plan).to_string())


if __name__ == "__main__":
    main(sys.argv[1:])
