"""Task 4 §3: calibrated likelihood-ratio tests for G60 = 0 by parametric bootstrap (analysis_plan/04_inference.md).

For each data set and test pair (On vs Hyb, two- or one-timescale RI):
1. Fit both models pooled to the real data (shared dynamics, per-person linear terms, Task 1 precision weights).
2. Null world = the On fit: its dynamics, each person's linear terms and residual SD, and the AR(1) correlation of
   its within-block residuals.
3. Each bootstrap data set resamples N real people (with their own block layout and scored/missing pattern),
   gives them person-specific eta and tau_r (log-normal spreads of Task 2), simulates AR(1) noise and refits both
   models exactly as for the real data. p = (1 + #{LR* >= LR_obs}) / (B + 1).

Usage: python -m src.bootstrap4 [--jobs 4]   (checkpoints in results/task4_ckpt/boot/; log results/logs/task4_boot.log)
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

import numpy as np
import pandas as pd

from . import models as M
from . import simulate2 as S2
from .config import RESULTS, SEED, SMOKE, save_json

DATASETS = ("gupta_rickard_2024", "gupta_rickard_2022", "das_2025_exp1", "das_2025_exp2", "openneuro_ds006502")
PAIRS = {"RI2": ("On_RI2_R1", "Hyb_RI2_R1"), "RI1": ("On_RI1_R1", "Hyb_RI1_R1")}
#: (pair, person spread) -> B. Plan 04 §3 says 200 for every pair; the cut is recorded in the plan addendum.
BS = {("RI2", True): 200, ("RI1", True): 100, ("RI2", False): 50} if not SMOKE else {("RI2", True): 2, ("RI2", False): 1}
CHUNK = 5 if not SMOKE else 1
FIT = dict(n_starts=2, retry=False, n_screen=20)
CK = RESULTS / "task4_ckpt" / "boot"


def _gm(name: str) -> M.GModel:
    learn = {"On": "online", "Hyb": "hybrid"}[name.split("_")[0]]
    m = M.GModel(learn, name.split("_")[1], 1)
    M._REGISTRY.setdefault(m.name, m)
    return m


def real_series(ds: str) -> list[M.Data]:
    from .human import load
    from .refit import weighted
    S, _, _, _ = weighted(load(ds, False), "time", False)
    if SMOKE:
        S = S[:10]
    return S


def reweight(S: list[M.Data]) -> list[M.Data]:
    """Precision weights exactly as src.refit.weighted (successive within-block differences, positions >= 2)."""
    v = []
    for s in S:
        ok = (s.w[1:] > 0) & (s.w[:-1] > 0) & (s.block[1:] == s.block[:-1]) & (s.pos[:-1] >= 2)
        dy = np.diff(s.y)[ok]
        v.append(np.mean(dy**2) / 2 if len(dy) >= 5 else np.nan)
    v = np.array(v)
    v = np.where(np.isfinite(v), v, np.nanmedian(v))
    med = np.median(v)
    v = np.maximum(v, 0.25 * med)
    return [M.Data(s.brk, s.y, (s.w > 0) * med / v[j], s.block, s.label, s.pos) for j, s in enumerate(S)]


def _task1_seeds(ds: str) -> dict[str, list[dict]]:
    P = pd.read_csv(RESULTS / "task1_pooled_fits.csv", low_memory=False)
    P = P[(P.dataset == ds) & (P.condition == "all") & (P.scale == "time") & ~P.first_scored.astype(bool) & (P.coords == "G60")]
    out = {}
    for m in {x for p in PAIRS.values() for x in p}:
        r = P[P.model == m]
        if len(r):
            out[m] = [{q: float(r.iloc[0][q]) for q in _gm(m).free}]
    return out


def fit_pair(S: list[M.Data], pair: str, seed: int, seeds: dict | None = None) -> dict:
    on, hyb = (_gm(m) for m in PAIRS[pair])
    f = M.gfit_all([on, hyb], S, "time", seed=seed, extra_seeds=seeds or {}, **FIT)
    a, b = f[on.name], f[hyb.name]
    return dict(lr=max(0.0, 2 * (a.nll - b.nll)), G60=b.theta["G60"], on=a, hyb=b)


def observed(ds: str) -> dict:
    f = CK / f"obs_{ds}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    S = real_series(ds)
    out = {}
    for pair in PAIRS:
        r = fit_pair(S, pair, seed=11, seeds=_task1_seeds(ds))
        on = r["on"]
        sig, res = [], []
        for j, s in enumerate(S):
            e = np.where(s.w > 0, s.y - on.predict(s, j), np.nan)
            sig.append(float(np.sqrt(np.nanmean(e**2))))
            res.append(e)
        xs, ys = [], []
        for s, e, sd in zip(S, res, sig):
            z = e / sd
            ok = np.isfinite(z[1:]) & np.isfinite(z[:-1]) & (s.block[1:] == s.block[:-1])
            xs.append(z[:-1][ok])
            ys.append(z[1:][ok])
        rho = float(np.corrcoef(np.concatenate(xs), np.concatenate(ys))[0, 1])
        out[pair] = dict(lr=r["lr"], G60=r["G60"], theta=on.theta, linear=on.linear, sigma=sig, rho_ar=rho,
                         hyb_theta=r["hyb"].theta, nll_on=on.nll, nll_hyb=r["hyb"].nll)
    CK.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(out))
    return out


def simulate_null(S: list[M.Data], ob: dict, pair: str, spread: bool, rng: np.random.Generator) -> list[M.Data]:
    on = _gm(PAIRS[pair][0])
    sp = S2.calibration()["spread"]["between_sd_log"] if spread else {"eta": 0.0, "tau_r": 0.0}
    idx = rng.integers(0, len(S), len(S))
    out = []
    for i in idx:
        s = S[i]
        th = dict(ob["theta"])
        th["eta"] = float(np.clip(th["eta"] * np.exp(sp["eta"] * rng.standard_normal()), 1e-9, 0.5))
        th["tau_r"] = float(np.clip(th["tau_r"] * np.exp(sp["tau_r"] * rng.standard_normal()), 0.5, 1000.0))
        mu = S2._states(on, th, s.brk, s.pos) @ np.asarray(ob["linear"][i], float)
        y = np.maximum(mu + S2.ar1_series(s.block, ob["sigma"][i], ob["rho_ar"], rng), 0.15)
        out.append(M.Data(s.brk, np.where(s.w > 0, y, np.nan), None, s.block, s.label, s.pos))
    return reweight(out)


def _job(a: tuple) -> tuple[str, list[dict]]:
    ds, pair, spread, b0 = a
    key = f"{ds}_{pair}_{'spread' if spread else 'nospread'}_{b0}"
    f = CK / f"{key}.pkl"
    if f.exists():
        return key, pickle.loads(f.read_bytes())
    S = real_series(ds)
    ob = observed(ds)[pair]
    rows = []
    for b in range(b0, b0 + CHUNK):
        rng = np.random.default_rng([SEED, 4, zlib.crc32(ds.encode()), b, int(pair == "RI2"), int(spread)])
        Sb = simulate_null(S, ob, pair, spread, rng)
        seeds = {PAIRS[pair][0]: [ob["theta"]], PAIRS[pair][1]: [ob["hyb_theta"]]}
        r = fit_pair(Sb, pair, seed=b, seeds=seeds)
        rows.append(dict(dataset=ds, pair=pair, spread=spread, b=b, lr=r["lr"], G60=r["G60"]))
    f.write_bytes(pickle.dumps(rows))
    return key, rows


def run(jobs: int) -> pd.DataFrame:
    CK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(min(jobs, len(DATASETS))) as ex:       # observed fits first (they define the null worlds)
        list(ex.map(observed, DATASETS))
    print(f"[boot] observed fits done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    todo = [(ds, pair, spread, b0) for (pair, spread), B in BS.items() for ds in DATASETS for b0 in range(0, B, CHUNK)]
    rows = []
    with ProcessPoolExecutor(jobs) as ex:
        futs = [ex.submit(_job, a) for a in todo]
        for k, fut in enumerate(as_completed(futs)):
            key, r = fut.result()
            rows += r
            if (k + 1) % max(1, len(todo) // 30) == 0 or k + 1 == len(todo):
                el = time.time() - t0
                print(f"[{time.strftime('%H:%M:%S')}] boot {k + 1}/{len(todo)} {key}; elapsed {el / 60:.1f} min; "
                      f"ETA ~{el / (k + 1) * (len(todo) - k - 1) / 60:.1f} min", flush=True)
    df = pd.DataFrame(rows).sort_values(["dataset", "pair", "spread", "b"])
    df.to_csv(RESULTS / "task4_bootstrap_draws.csv", index=False)
    summarise(df)
    return df


def summarise(df: pd.DataFrame | None = None, write: bool = True) -> pd.DataFrame:
    df = pd.read_csv(RESULTS / "task4_bootstrap_draws.csv") if df is None else df
    t1 = pd.read_csv(RESULTS / "task1_pooled_fits.csv", low_memory=False)
    t1 = t1[(t1.condition == "all") & (t1.scale == "time") & ~t1.first_scored.astype(bool) & (t1.coords == "G60")]
    rows = []
    for (ds, pair, spread), g in df.groupby(["dataset", "pair", "spread"]):
        ob = observed(ds)[pair]
        on, hyb = PAIRS[pair]
        try:
            lr1 = 2 * (float(t1[(t1.dataset == ds) & (t1.model == on)].nll.iloc[0]) - float(t1[(t1.dataset == ds) & (t1.model == hyb)].nll.iloc[0]))
        except IndexError:
            lr1 = np.nan
        B = len(g)
        rows.append(dict(dataset=ds, pair=pair, spread=bool(spread), B=B, lr_obs=ob["lr"], lr_task1=lr1, G60_obs=ob["G60"],
                         null_rho_ar=ob["rho_ar"], lr_null_median=float(g.lr.median()), lr_null_q95=float(g.lr.quantile(0.95)),
                         lr_null_max=float(g.lr.max()), p_boot=(1 + int((g.lr >= ob["lr"]).sum())) / (B + 1),
                         p_chi2mix=float(0.5 * __import__("scipy.stats", fromlist=["chi2"]).chi2.sf(ob["lr"], 1)) if ob["lr"] > 0 else 1.0,
                         false_pos_271=float((g.lr > 2.71).mean())))
    out = pd.DataFrame(rows)
    # Monte Carlo uncertainty of p: Clopper-Pearson 95% interval for the exceedance probability (#{LR* >= LR_obs} / B)
    from scipy.stats import beta
    ne = np.round(out.p_boot * (out.B + 1) - 1).astype(int)
    out["n_exceed"] = ne
    out["p_mc_lo"] = [float(beta.ppf(0.025, x, b - x + 1)) if x > 0 else 0.0 for x, b in zip(ne, out.B)]
    out["p_mc_hi"] = [float(beta.ppf(0.975, x + 1, b - x)) if x < b else 1.0 for x, b in zip(ne, out.B)]
    prim = out[(out.pair == "RI2") & out.spread].sort_values("p_boot")
    k = len(prim)
    holm = np.maximum.accumulate([min(1.0, (k - i) * p) for i, p in enumerate(prim.p_boot)])
    out["p_holm"] = np.nan
    out.loc[prim.index, "p_holm"] = holm
    out["p_holm_mc_hi"] = np.nan                    # the same Holm multiplier applied to the upper MC limit
    out.loc[prim.index, "p_holm_mc_hi"] = np.minimum(1.0, [(k - i) * h for i, h in enumerate(prim.p_mc_hi)])
    if write:
        out.to_csv(RESULTS / "task4_bootstrap.csv", index=False)
    return out


#: Addendum 8 extended the three data sets with Holm p near 0.05 at B = 200; plan 10 (A1) extended the other two as well,
#: so that every data set has the same B.
EXT_DS = ("das_2025_exp2", "gupta_rickard_2024", "gupta_rickard_2022", "das_2025_exp1", "openneuro_ds006502")
EXT_B = 1000 if not SMOKE else 4


def run_ext(jobs: int) -> pd.DataFrame:
    """Monte Carlo precision extension (plan 04 addendum 8; plan 10 A1): primary pair, b = 200..EXT_B-1, same seeds scheme, so the
    first 200 draws are the confirmatory ones. Writes task4_bootstrap_ext_draws.csv and task4_bootstrap_ext.csv."""
    b_start = BS[("RI2", True)]
    todo = [(ds, "RI2", True, b0) for ds in EXT_DS for b0 in range(b_start, EXT_B, CHUNK)]
    t0, rows = time.time(), []
    with ProcessPoolExecutor(jobs) as ex:
        futs = [ex.submit(_job, a) for a in todo]
        for k, fut in enumerate(as_completed(futs)):
            key, r = fut.result()
            rows += r
            if (k + 1) % max(1, len(todo) // 30) == 0 or k + 1 == len(todo):
                el = time.time() - t0
                print(f"[{time.strftime('%H:%M:%S')}] boot-ext {k + 1}/{len(todo)} {key}; elapsed {el / 60:.1f} min; "
                      f"ETA ~{el / (k + 1) * (len(todo) - k - 1) / 60:.1f} min", flush=True)
    pd.DataFrame(rows).sort_values(["dataset", "b"]).to_csv(RESULTS / "task4_bootstrap_ext_draws.csv", index=False)
    return summarise_ext()


def summarise_ext() -> pd.DataFrame:
    """Primary pair with the extended draws pooled with the first 200; same p, MC interval
    and Holm rule as summarise()."""
    base = pd.read_csv(RESULTS / "task4_bootstrap_draws.csv")
    base = base[(base.pair == "RI2") & base.spread]
    ext = pd.read_csv(RESULTS / "task4_bootstrap_ext_draws.csv")
    out = summarise(pd.concat([base, ext]), write=False)
    out = out[(out.pair == "RI2") & out.spread]
    out.to_csv(RESULTS / "task4_bootstrap_ext.csv", index=False)
    return out


CHECK_DS = ("gupta_rickard_2024", "gupta_rickard_2022", "das_2025_exp2")
CHECK_B = 8 if not SMOKE else 1


def _check_job(a: tuple) -> dict:
    """One bootstrap data set (regenerated exactly) refitted with Task 1 effort: 12 starts, restarts if < 3 agree."""
    ds, b = a
    f = CK / f"check_{ds}_{b}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    S = real_series(ds)
    ob = observed(ds)["RI2"]
    rng = np.random.default_rng([SEED, 4, zlib.crc32(ds.encode()), b, 1, 1])        # as _job for (RI2, spread)
    Sb = simulate_null(S, ob, "RI2", True, rng)
    seeds = {PAIRS["RI2"][0]: [ob["theta"]], PAIRS["RI2"][1]: [ob["hyb_theta"]]}
    on, hyb = (_gm(m) for m in PAIRS["RI2"])
    g = M.gfit_all([on, hyb], Sb, "time", seed=b, extra_seeds=seeds)              # Task 1 settings (defaults)
    r = dict(dataset=ds, b=b, lr_heavy=max(0.0, 2 * (g[on.name].nll - g[hyb.name].nll)),
             nll_on_heavy=g[on.name].nll, nll_hyb_heavy=g[hyb.name].nll)
    f.write_bytes(pickle.dumps(r))
    return r


def _check_obs(ds: str) -> dict:
    """The real data refitted with the bootstrap effort but without the Task 1 seeds."""
    f = CK / f"check_obs_{ds}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    r = fit_pair(real_series(ds), "RI2", seed=11)
    out = dict(dataset=ds, lr_light_noseeds=r["lr"])
    f.write_bytes(pickle.dumps(out))
    return out


def optimizer_check(jobs: int) -> pd.DataFrame:
    """Does the light fitting effort of the bootstrap (2 starts + seeds) understate the null LRs? (check of the
    plan 04 addendum 2 procedure; results/task4_bootstrap_optcheck.csv)."""
    todo = [(ds, b) for ds in CHECK_DS for b in range(CHECK_B)]
    with ProcessPoolExecutor(jobs) as ex:
        rows = list(ex.map(_check_job, todo))
        obs = list(ex.map(_check_obs, CHECK_DS))
    d = pd.DataFrame(rows)
    draws = pd.read_csv(RESULTS / "task4_bootstrap_draws.csv")
    light = draws[(draws.pair == "RI2") & draws.spread][["dataset", "b", "lr"]].rename(columns={"lr": "lr_light"})
    d = d.merge(light, on=["dataset", "b"], how="left").merge(pd.DataFrame(obs), on="dataset", how="left")
    d["lr_obs_seeded"] = [observed(ds)["RI2"]["lr"] for ds in d.dataset]
    d.to_csv(RESULTS / "task4_bootstrap_optcheck.csv", index=False)
    return d


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("BOOT_JOBS", 4)))
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--check", action="store_true", help="optimizer-effort check (after the bootstrap)")
    ap.add_argument("--extend", action="store_true", help="Monte Carlo precision extension (plan 04 addendum 8; plan 10 A1)")
    a = ap.parse_args(argv)
    if a.extend:
        print(run_ext(a.jobs).to_string())
        return
    if a.check:
        print(optimizer_check(a.jobs).to_string())
        return
    if a.summarise:
        print(summarise().to_string())
        return
    run(a.jobs)


if __name__ == "__main__":
    main(sys.argv[1:])
