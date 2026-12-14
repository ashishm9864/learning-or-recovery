"""Task 2: simulation engine v2 (analysis_plan/02_simulations.md).

A simulated *study* is a cohort of N people who each practise one design: blocks of 10
sequences separated by rests.
- People differ. Linear terms and noise SD are resampled jointly from the Gupta & Rickard
  (2024) pooled fits, and the dynamics get a log-normal spread whose size is an
  empirical-Bayes estimate.
- Residuals are AR(1) within blocks.
- The real QC is applied: random drops, slow outliers plus the 4-MAD rule, and first
  sequences not scored.
Each study is then analysed like a real one: group means in every part, and pooled fits
in part "pooled".

Usage:
    python -m src.simulate2 --calibrate              # writes results/task2_calibration.json
    python -m src.simulate2 --part conf [--pilot 8]  # one part: grid | ss | conf | prof | pooled
    python -m src.simulate2 --collect                # raw rows -> results/task2_raw/<part>.csv.gz
    python -m src.simulate2                          # all of the above, in order

Per-study rows are written to results/task2_raw/ (git-ignored: about 100 MB, and rebuilt by
this module). src/task2_report.py turns them into the committed summaries.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from . import models as M
from .config import LOGS, N_JOBS, PROCESSED, RESULTS, SEED, SMOKE, save_json

N_SEQ = 10
CAL = RESULTS / "task2_calibration.json"
CKPT = RESULTS / "task2_ckpt"
RAW = RESULTS / "task2_raw"
MAD_CUTOFF = 4.0

GM = {m.name: m for m in (M.GModel("online", "none", 1), M.GModel("offline", "none", 1), M.GModel("online", "RI1", 1),
                          M.GModel("offline", "RI1", 1), M.GModel("hybrid", "RI1", 1), M.GModel("online", "RI2", 1),
                          M.GModel("hybrid", "RI2", 1), M.GModel("power", "none", 1))}
for _m in GM.values():
    M._REGISTRY.setdefault(_m.name, _m)
#: Rival worlds (pooled fits to the 2024 data) and the model set used for BIC selection.
WORLDS = ("Exp_R1", "Off_none_R1", "On_RI1_R1", "Off_RI1_R1", "Hyb_RI1_R1", "On_RI2_R1", "Hyb_RI2_R1")
SELECT = (*WORLDS, "Pow_R1")
OFFLINE = {"Off_none_R1", "Off_RI1_R1", "Hyb_RI1_R1", "Hyb_RI2_R1"}
SLOW_TAU = 180.0                    # s: slow RI component (2024 Hyb_RI2_R1 fit: 175 s)
PROFILE_GRID = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.60, 0.80, 0.95)

# ---------------------------------------------------------------------------------- counts
#: (full, smoke)
_C = dict(reps=(200, 2), reps_head=(500, 2), reps_ss=(500, 3), reps_conf=(500, 3), reps_conf_d1=(1000, 3),
          reps_prof=(200, 2), reps_pooled=(200, 2), n_calib_people=(10**9, 25), n_spread_sims=(100, 6))
C = {k: v[1] if SMOKE else v[0] for k, v in _C.items()}
N_GRID = (10,) if SMOKE else (10, 40, 160)
N_SS = (10, 40) if SMOKE else (10, 20, 40, 80, 160, 320)
N_POOLED = (10,) if SMOKE else (10, 20, 40)
KAPPAS = (0.0, 0.15) if SMOKE else (0.0, 0.05, 0.10, 0.15, 0.25, 0.40)
TAU_CS = (30.0,) if SMOKE else (5.0, 30.0, 120.0)
TAU_RS = (50.0,) if SMOKE else (20.0, 50.0, 150.0)
EFFECTS_MS = (0.0, 50.0) if SMOKE else (0.0, 25.0, 50.0, 100.0)


# ---------------------------------------------------------------------------------- designs
@lru_cache(None)
def designs(full: bool = not SMOKE) -> dict[str, tuple[float, ...]]:
    """Rest lengths between blocks of N_SEQ sequences (benchmark-2 designs, plus D1L). Smoke runs use D1 and D4 only, unless ``full``."""
    d = json.loads((RESULTS / "benchmark2_designs.json").read_text())["designs"]
    out = {k: tuple(float(x) for x in (d[k]["rests"] if isinstance(d[k], dict) else d[k]))
           for k in ("D1", "D1b", "D2", "D3", "D4", "D4t", "D5")}
    ybar = calibration()["median_y_s"]
    target = 12 * N_SEQ * ybar + sum(out["D4"])            # session length of D4 (s)
    nb = int(round((target + 10.0) / (N_SEQ * ybar + 10.0)))
    out["D1L"] = (10.0,) * (nb - 1)
    if not full:
        out = {k: out[k] for k in ("D1", "D4")}
    return out


DESIGN_SETS = {"equal total rest (300 s)": ("D1b", "D4", "D5"), "equal total rest (500 s)": ("D2", "D4t"),
               "equal session length": ("D1L", "D4", "D5")}


@lru_cache(None)
def layout(design: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rests = designs()[design]
    nb = len(rests) + 1
    brk = M.make_breaks([N_SEQ] * nb, rests)
    return brk, np.repeat(np.arange(1, nb + 1), N_SEQ).astype(float), np.tile(np.arange(1, N_SEQ + 1), nb).astype(float)


def session_length(design: str) -> float:
    rests = designs()[design]
    return (len(rests) + 1) * N_SEQ * calibration()["median_y_s"] + sum(rests)


# ---------------------------------------------------------------------------------- calibration
@lru_cache(None)
def calibration() -> dict:
    return json.loads(CAL.read_text())


def _robust_sd(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) >= 5 else float("nan")


def ar1(n: int, nb: int, sigma: np.ndarray, rho: float, rng: np.random.Generator) -> np.ndarray:
    """AR(1) residuals restarting at each block: shape (n, nb * N_SEQ), marginal SD sigma (per person)."""
    xi = rng.standard_normal((n, nb, N_SEQ))
    e = np.empty_like(xi)
    e[..., 0] = xi[..., 0]
    c = np.sqrt(1 - rho**2)
    for k in range(1, N_SEQ):
        e[..., k] = rho * e[..., k - 1] + c * xi[..., k]
    return e.reshape(n, nb * N_SEQ) * np.asarray(sigma, float)[:, None]


def ar1_series(block: np.ndarray, sigma: float, rho: float, rng: np.random.Generator) -> np.ndarray:
    """AR(1) residuals for one series with an arbitrary block layout."""
    e = np.empty(len(block))
    c = np.sqrt(1 - rho**2)
    for k in range(len(block)):
        x = rng.standard_normal()
        e[k] = x if k == 0 or block[k] != block[k - 1] else rho * e[k - 1] + c * x
    return sigma * e


def calibrate() -> None:
    """Fit the worlds to the 2024 data (primary scoring, time scale) and estimate noise, QC rates and spreads."""
    from .human import load
    from .refit import weighted
    t0 = time.time()
    d = load("gupta_rickard_2024", False)
    if SMOKE:
        keep = sorted(d.participant.unique())[: C["n_calib_people"]]
        d = d[d.participant.isin(keep)]
    S, strata, _, _ = weighted(d, "time", False)
    P = pd.read_csv(RESULTS / "task1_pooled_fits.csv", low_memory=False)
    P = P[(P.dataset == "gupta_rickard_2024") & (P.condition == "all") & (P.scale == "time")
          & ~P.first_scored.astype(bool) & (P.coords == "G60")]
    worlds, resid = {}, {}
    for name in WORLDS:
        m = GM[name]
        r = P[P.model == name]
        seeds = [{q: float(r.iloc[0][q]) for q in m.free}] if len(r) and not SMOKE else []
        f = M.gfit(m, S, "time", n_starts=4 if SMOKE else 8, seed=5, seeds=seeds)
        res = [np.where(s.w > 0, s.y - f.predict(s, j), np.nan) for j, s in enumerate(S)]
        resid[name] = res
        worlds[name] = dict(theta=f.theta, linear=[list(map(float, c)) for c in f.linear],
                            sigma=[float(np.sqrt(np.nanmean(r_**2))) for r_ in res], bic=f.bic, nll=f.nll, n=f.n, k=f.k)
        print(f"  calibration fit {name}: BIC {f.bic:.1f} ({time.time() - t0:.0f} s)", flush=True)
    # lag-1 autocorrelation of standardised within-block residuals (Hyb_RI2_R1)
    num = den = 0.0
    xs, ys = [], []
    for s, r_ in zip(S, resid["Hyb_RI2_R1"]):
        z = r_ / np.nanstd(r_)
        ok = np.isfinite(z[1:]) & np.isfinite(z[:-1]) & (s.block[1:] == s.block[:-1])
        xs.append(z[:-1][ok])
        ys.append(z[1:][ok])
    rho_ar = float(np.corrcoef(np.concatenate(xs), np.concatenate(ys))[0, 1])
    # QC rates, averaged over the 2024 groups
    q = json.loads((PROCESSED / "qc_summary.json").read_text())["groups"]["gupta_rickard_2024"]
    q = pd.DataFrame(q).T[["pct_first", "pct_post_error", "pct_bad_keys", "pct_outlier", "median_y_s"]].astype(float)
    base = 100 - q.pct_first
    p_drop = float(((q.pct_post_error + q.pct_bad_keys) / base).mean())
    p_out = float((q.pct_outlier / base).mean())
    median_y = float(q.median_y_s.mean())
    # empirical-Bayes spread of eta and tau_r (method of moments)
    I = pd.read_csv(RESULTS / "task1_individual_fits.csv", low_memory=False)
    I = I[(I.dataset == "gupta_rickard_2024") & (I.model == "On_RI1_R1") & (I.scale == "time")
          & ~I.first_scored.astype(bool) & ~(I.first_rule.astype(bool) if "first_rule" in I else False)]
    inside = {"eta": lambda v: (v > 1e-6) & (v < 0.45), "tau_r": lambda v: (v > 0.6) & (v < 900)}
    obs = {q_: _robust_sd(np.log(I[q_][inside[q_](I[q_])])) for q_ in inside}
    w = worlds["On_RI1_R1"]
    m, th = GM["On_RI1_R1"], w["theta"]
    rng = np.random.default_rng([SEED, 2])
    est = {q_: [] for q_ in inside}
    for i in range(C["n_spread_sims"]):
        j = int(rng.integers(len(S)))
        s = S[j]
        y = M.gpredict(m, th, w["linear"][j], s.brk, s.pos) + ar1_series(s.block, w["sigma"][j], rho_ar, rng)
        f = M.gfit(m, M.Data(s.brk, y, (s.w > 0).astype(float), s.block, pos=s.pos), "time", n_starts=6, seed=i)
        for q_ in inside:
            est[q_].append(f.theta[q_] if inside[q_](np.array([f.theta[q_]]))[0] else np.nan)
    within = {q_: _robust_sd(np.log(np.array(v, float))) for q_, v in est.items()}
    between = {q_: float(np.sqrt(max(0.0, obs[q_] ** 2 - within[q_] ** 2))) if np.isfinite(obs[q_]) and np.isfinite(within[q_]) else 0.0
               for q_ in inside}
    save_json("task2_calibration.json", dict(
        source="gupta_rickard_2024, first sequences not scored, time scale, pooled fits", people=len(S),
        worlds=worlds, rho_ar=rho_ar, p_drop=p_drop, p_out=p_out, median_y_s=median_y,
        spread=dict(observed_sd_log={k: v if np.isfinite(v) else None for k, v in obs.items()},       # None: too few fits (smoke)
                    estimation_sd_log={k: v if np.isfinite(v) else None for k, v in within.items()}, between_sd_log=between,
                    note="robust (MAD) SD of log per-person estimates, On_RI1_R1 individual fits not at a bound; "
                         "between = sqrt(max(0, observed^2 - estimation^2)); G60 uses the eta spread"),
        slow_tau_r2=SLOW_TAU, seconds=time.time() - t0))
    calibration.cache_clear()
    print(f"calibration written ({time.time() - t0:.0f} s): rho_ar {rho_ar:.3f}, p_drop {p_drop:.3f}, p_out {p_out:.3f}, "
          f"between-person SD(log) {between}", flush=True)


# ---------------------------------------------------------------------------------- truths
@dataclass(frozen=True)
class Truth:
    model: str                  # generating GModel
    theta: tuple                # sorted (name, value) pairs of shared dynamics
    world: str                  # calibration world that supplies linear terms and noise SDs
    restart: bool = True

    @property
    def th(self) -> dict:
        return dict(self.theta)


def cell_truth(kappa: float, tau_c: float, tau_r: float, ri: str, restart: bool) -> Truth:
    world = f"Hyb_{ri}_R1"
    base = calibration()["worlds"][world]["theta"]
    th = dict(eta=base["eta"], a=base["a"], tau_r=tau_r, lam=base["lam"])
    if ri == "RI2":
        th.update(rho=max(SLOW_TAU, 1.5 * tau_r) / tau_r, phi=base["phi"])
    if kappa > 0:
        G60, s = M.g_from_kappa(kappa, tau_c)
        th.update(G60=G60, s=s)
    return Truth(f"{'Hyb' if kappa > 0 else 'On'}_{ri}_R1", tuple(sorted(th.items())), world, restart)


def world_truth(name: str) -> Truth:
    return Truth(name, tuple(sorted(calibration()["worlds"][name]["theta"].items())), name, True)


def _states(m: M.GModel, th: dict, brk: np.ndarray, pos: np.ndarray) -> np.ndarray:
    p, _ = M.natural(m, {**M.GDEFAULT, **th})
    X, _ = M._gstates(brk, pos, p, m.learn == "power", M.RI_CODE[m.ri], m.kp)
    return X


#: The gain in ms is that of a 60 s rest taken after the first block (N_SEQ sequences): G60 x A x U_1 x 1000,
#: where U_1 is the remaining gap after the first block. Every design starts with the same block, so the
#: definition does not depend on the design, and it is linear in G60. (At the end of training it is not:
#: more offline learning leaves less gap to close.)
def _u1(m: M.GModel, th: dict) -> float:
    brk, pos = np.zeros(N_SEQ), np.arange(1, N_SEQ + 1, dtype=float)
    return float(_states(m, th, brk, pos)[-1, 1])


def mean_gain_ms(t: Truth, design: str | None = None) -> float:
    """Population gain (ms) of a 60 s rest after the first block: G60 x mean(A) x U_1 x 1000."""
    th = t.th
    if th.get("G60", 0) <= 0:
        return 0.0
    A = np.mean([c[1] for c in calibration()["worlds"][t.world]["linear"]])
    return float(th["G60"] * A * _u1(M.gmodel(t.model), th) * 1000)


def effect_truth(ms: float, ri: str, design: str | None = None, tau_c: float = 30.0, tau_r: float = 50.0) -> Truth:
    """Truth whose population gain over a 60 s rest after the first block is ``ms`` milliseconds."""
    if ms <= 0:
        return cell_truth(0.0, tau_c, tau_r, ri, True)
    q = 1 - np.exp(-60.0 / tau_c)
    G60 = ms / (mean_gain_ms(cell_truth(0.1 / q, tau_c, tau_r, ri, True)) / 0.1)
    if not 0 < G60 < 0.85 * q:
        raise ValueError(f"{ms} ms needs G60 = {G60:.3f}")
    return cell_truth(G60 / q, tau_c, tau_r, ri, True)


# ---------------------------------------------------------------------------------- one study
def simulate(t: Truth, n: int, design: str, rng: np.random.Generator, ar: bool = True, spread: bool = True) -> dict:
    """Simulate one study. Returns Y (n x T, NaN = not scored), the layout, and the true cohort values.

    Person factors: eta and tau_r are log-normal around the shared value (median-preserving);
    G60 is log-normal with mean equal to the shared value (mean-preserving), capped at 0.9."""
    cal = calibration()
    W = cal["worlds"][t.world]
    brk, block, pos = layout(design)
    nb, T = int(block[-1]), len(brk)
    m, th = M.gmodel(t.model), t.th
    sp = cal["spread"]["between_sd_log"] if spread else {"eta": 0.0, "tau_r": 0.0}
    idx = rng.integers(0, len(W["linear"]), n)
    lin = np.array(W["linear"], float)[idx]
    if not t.restart:
        lin[:, 3:5] = 0.0
    sig = np.array(W["sigma"], float)[idx]
    mu, g60, ms = np.empty((n, T)), np.zeros(n), np.zeros(n)
    z = rng.standard_normal((n, 3))
    for i in range(n):
        thi = dict(th)
        if "eta" in thi:
            thi["eta"] = float(np.clip(thi["eta"] * np.exp(sp["eta"] * z[i, 0]), 1e-9, 0.5))
        if "tau_r" in thi:
            thi["tau_r"] = float(np.clip(thi["tau_r"] * np.exp(sp["tau_r"] * z[i, 1]), 0.5, 1000.0))
        if thi.get("G60", 0) > 0:
            thi["G60"] = float(min(thi["G60"] * np.exp(sp["eta"] * z[i, 2] - sp["eta"] ** 2 / 2), 0.9))
            g60[i] = thi["G60"]
        X = _states(m, thi, brk, pos)
        mu[i] = X @ lin[i]
        ms[i] = g60[i] * lin[i, 1] * X[N_SEQ - 1, 1] * 1000
    y = np.maximum(mu + ar1(n, nb, sig, cal["rho_ar"] if ar else 0.0, rng), 0.15)
    later = pos[None, :] > 1
    out = later & (rng.random((n, T)) < cal["p_out"])
    y = np.where(out, y * np.exp(0.5 + np.abs(rng.normal(0.0, 0.5, (n, T)))), y)
    scored = later & (rng.random((n, T)) >= cal["p_drop"])
    # 4-MAD rule on log time around each person's block median (as src.data_preprocess.flag_outliers)
    ly = np.log(y)
    L = np.where(scored, ly, np.nan).reshape(n, nb, N_SEQ)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)        # all-NaN blocks (every sequence dropped)
        med = np.nanmedian(L, axis=2)
        dev = ly - np.repeat(med, N_SEQ, axis=1)
        mad = 1.4826 * np.nanmedian(np.where(scored, np.abs(dev), np.nan), axis=1)
    keep = scored & (np.abs(dev) <= MAD_CUTOFF * mad[:, None])
    return dict(Y=np.where(keep, y, np.nan), brk=brk, block=block, pos=pos, true_G60_mean=float(g60.mean()),
                true_ms=float(ms.mean()), frac_scored=float(keep.sum() / (n * later.sum())))


def group_data(s: dict) -> M.Data:
    Y = s["Y"]
    cnt = np.isfinite(Y).sum(0)
    with np.errstate(all="ignore"):
        ybar = np.where(cnt > 0, np.nansum(Y, 0) / np.maximum(cnt, 1), np.nan)
    return M.Data(s["brk"], ybar, cnt / Y.shape[0], s["block"], pos=s["pos"])


def pooled_data(s: dict) -> list[M.Data]:
    """Per-person series with precision weights as src.refit.weighted (successive within-block differences)."""
    S, v = [], []
    for y in s["Y"]:
        d = M.Data(s["brk"], y, None, s["block"], pos=s["pos"])
        ok = (d.w[1:] > 0) & (d.w[:-1] > 0) & (d.block[1:] == d.block[:-1]) & (d.pos[:-1] >= 2)
        dy = np.diff(d.y)[ok]
        v.append(np.mean(dy**2) / 2 if len(dy) >= 5 else np.nan)
        S.append(d)
    v = np.array(v)
    v = np.where(np.isfinite(v), v, np.nanmedian(v))
    med = np.median(v)
    v = np.maximum(v, 0.25 * med)
    return [M.Data(d.brk, d.y, (d.w > 0) * med / v[j], d.block, pos=d.pos) for j, d in enumerate(S)]


# ---------------------------------------------------------------------------------- analyses
FIT = dict(n_starts=4, retry=False, n_screen=20 if SMOKE else 40)


def gain_ms_hat(f: M.GFit, data) -> float:
    if f.theta.get("G60", 0) <= 0:
        return 0.0
    return float(f.theta["G60"] * np.mean([c[1] for c in f.linear]) * _u1(M.gmodel(f.model), f.theta) * 1000)


def test_pairs(data, seed: int, pairs=("RI1", "RI2")) -> tuple[dict, dict]:
    """LR and dBIC of Hyb vs On (same RI form, restart terms), the G60 and gain estimates."""
    out, fits = {}, {}
    for ri in pairs:
        on, hyb = GM[f"On_{ri}_R1"], GM[f"Hyb_{ri}_R1"]
        f = M.gfit_all([on, hyb], data, "time", seed=seed, **FIT)
        fits.update(f)
        a, b = f[on.name], f[hyb.name]
        out.update({f"lr_{ri}": max(0.0, 2 * (a.nll - b.nll)), f"dbic_{ri}": a.bic - b.bic, f"G60_{ri}": b.theta["G60"],
                    f"s_{ri}": b.theta["s"], f"ms_{ri}": gain_ms_hat(b, data), f"agree_{ri}": int(min(a.n_agree, b.n_agree))})
    return out, fits


def selection(data, seed: int) -> dict:
    f = M.gfit_all([GM[m] for m in SELECT], data, "time", seed=seed, **FIT)
    b = {m: f[m].bic for m in SELECT}
    best = min(b, key=b.get)
    return {"best": best, **{f"bic_{m}": v for m, v in b.items()}}


def profile(data, ri: str, fit: M.GFit, others: list[M.GFit], seed: int) -> dict:
    hyb = GM[f"Hyb_{ri}_R1"]
    nll = []
    for g in PROFILE_GRID:
        seeds = [{**fit.theta, "G60": g}] + [o.theta for o in others]
        nll.append(M.gfit(hyb, data, "time", n_starts=2, seed=seed, fixed={"G60": g}, seeds=seeds, n_screen=10).nll)
    nll = np.array(nll)
    lo_nll = min(fit.nll, nll.min())
    lr = 2 * (nll - lo_nll)
    G = np.array(PROFILE_GRID)
    inside = lr < 3.84
    # interval end points by linear interpolation between grid points
    lo = G[0] if inside[0] else np.nan
    hi = G[-1] if inside[-1] else np.nan
    for k in range(len(G) - 1):
        if inside[k] != inside[k + 1]:
            x = G[k] + (3.84 - lr[k]) * (G[k + 1] - G[k]) / (lr[k + 1] - lr[k])
            if inside[k + 1] and np.isnan(lo):
                lo = x
            if inside[k] and not inside[k + 1]:
                hi = x
    if not inside.any():          # the optimum lies between grid points
        lo = hi = fit.theta["G60"]
    return {"ci_lo": float(lo), "ci_hi": float(hi), **{f"plr_{g:g}": float(v) for g, v in zip(G, lr)}}


# ---------------------------------------------------------------------------------- units
def _cells() -> list[tuple]:
    out = []
    for ri in ("RI1", "RI2"):
        for restart in (True, False):
            for tr in TAU_RS:
                out.append((0.0, 30.0, tr, ri, restart))
                out += [(k, tc, tr, ri, restart) for k in KAPPAS if k > 0 for tc in TAU_CS]
    return out


def headline(cell: tuple) -> bool:
    k, tc, tr, _, restart = cell
    return k in (0.0, 0.15) and tc == 30.0 and tr == 50.0 and restart


def ri2_priority(cell: tuple) -> int | None:
    """Plan 02, addendum 2: run order of the two-timescale grid cells (None = cut). One-timescale cells: 0 (all kept)."""
    k, tc, tr, ri, restart = cell
    if ri != "RI2":
        return 0
    if headline(cell):
        return 1
    if k == 0.0:
        return 2
    if tr == 50.0 and restart:
        return 3
    if k == 0.15 and tc == 30.0:
        return 4
    return None


def stop_time(name: str) -> float | None:
    """Clock-based stop rule (plan addenda): a file results/logs/<name>_stop_at.txt holding 'YYYY-mm-dd HH:MM' (local time).
    Only the original run writes it, so a rerun from a clean clone runs every unit."""
    f = LOGS / f"{name}_stop_at.txt"
    if not f.exists():
        return None
    return time.mktime(time.strptime(f.read_text().strip(), "%Y-%m-%d %H:%M"))


def units(part: str) -> list[dict]:
    D = list(designs())
    if part == "grid":
        cells = sorted((c for c in _cells() if ri2_priority(c) is not None), key=ri2_priority)   # stable: keeps grid order within a group
        return [dict(part=part, cell=c, design=d, Ns=N_GRID, reps=C["reps_head"] if headline(c) else C["reps"])
                for c in cells for d in D]
    if part in ("ss", "pooled"):
        Ds = D if part == "ss" else [d for d in D if d in ("D1", "D2", "D4", "D5")]
        Ns, reps = (N_SS, C["reps_ss"]) if part == "ss" else (N_POOLED, C["reps_pooled"])
        return [dict(part=part, effect=e, ri=ri, design=d, Ns=(n,), reps=reps) for e in EFFECTS_MS for ri in ("RI1", "RI2")
                for d in Ds for n in Ns]
    if part == "conf":
        out = []
        for w in WORLDS:
            for d in D:
                if d == "D1":
                    out += [dict(part=part, world=w, design=d, Ns=(n,), reps=C["reps_conf_d1"], ar=True) for n in N_SS]
                elif d in ("D2", "D4", "D5"):
                    out += [dict(part=part, world=w, design=d, Ns=(n,), reps=C["reps_conf"], ar=True) for n in N_GRID]
        out += [dict(part=part, world="On_RI1_R1", design="D1", Ns=(n,), reps=C["reps_conf"], ar=False) for n in N_GRID]
        return out
    if part == "prof":
        return [dict(part=part, cell=(k, 30.0, 50.0, ri, True), design=d, Ns=(10 if SMOKE else 40,), reps=C["reps_prof"])
                for k in ((0.0, 0.15) if SMOKE else (0.0, 0.15, 0.40)) for ri in ("RI1", "RI2") for d in D
                if d in ("D1", "D2", "D4", "D5")]
    raise ValueError(part)


def ukey(u: dict) -> str:
    v = {k: u[k] for k in ("cell", "effect", "ri", "world", "design", "Ns", "ar") if k in u}
    return u["part"] + "_" + "_".join(str(x).replace(" ", "").replace("'", "") for x in v.values())


def run_unit(u: dict) -> list[dict]:
    key = ukey(u)
    part = u["part"]
    if "cell" in u:
        t = cell_truth(*u["cell"])
        meta = dict(zip(("kappa", "tau_c", "tau_r", "ri_true", "restart"), u["cell"]))
    elif "effect" in u:
        t = effect_truth(u["effect"], u["ri"], u["design"])
        meta = dict(effect_ms=u["effect"], ri_true=u["ri"], kappa=dict(t.theta).get("G60", 0.0) / (1 - np.exp(-2.0)),
                    tau_c=30.0, tau_r=50.0, restart=True)
    else:
        t = world_truth(u["world"])
        meta = dict(world=u["world"], ar=u["ar"])
    th = t.th
    meta.update(design=u["design"], true_model=t.model, true_G60=th.get("G60", 0.0), pop_gain_ms=mean_gain_ms(t, u["design"]))
    rows = []
    rng = np.random.default_rng([SEED, zlib.crc32(key.encode())])
    for n in u["Ns"]:
        for r in range(u["reps"]):
            seed = int(rng.integers(2**31))
            s = simulate(t, n, u["design"], rng, ar=u.get("ar", True))
            row = dict(part=part, **meta, N=n, rep=r, true_G60_mean=s["true_G60_mean"], true_ms=s["true_ms"],
                       frac_scored=s["frac_scored"])
            g = group_data(s)
            if part in ("grid", "ss"):
                row.update(test_pairs(g, seed)[0])
            elif part == "conf":
                row.update(selection(g, seed))
            elif part == "prof":
                ri = u["cell"][3]
                res, fits = test_pairs(g, seed, (ri,))
                row.update(res)
                row.update(profile(g, ri, fits[f"Hyb_{ri}_R1"], [fits[f"On_{ri}_R1"]], seed))
            elif part == "pooled":
                row.update({f"{k}": v for k, v in test_pairs(pooled_data(s), seed)[0].items()})
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------------- driver
def _work(u: dict) -> tuple[str, list[dict], float]:
    t = time.time()
    return ukey(u), run_unit(u), time.time() - t


def run(part: str, pilot: int = 0, only: str | None = None) -> None:
    """``only``: run just the units whose key contains this text (e.g. ',RI1,' splits the grid into two jobs)."""
    (CKPT / part).mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    U = [u for u in units(part) if only is None or only in ukey(u)]
    todo = [u for u in U if not (CKPT / part / f"{ukey(u)}.pkl").exists()]
    if pilot:
        rng = np.random.default_rng(1)
        todo = [todo[i] for i in sorted(rng.choice(len(todo), min(pilot, len(todo)), replace=False))]
    print(f"[{part}] {len(U)} units, {len(todo)} to run on {N_JOBS} workers", flush=True)
    t0, done, secs, work = time.time(), 0, [], []
    for u in todo:
        work.append(sum(u["Ns"]) * u["reps"])
    total_work = sum(work)
    finished_work = 0.0
    stop = stop_time(f"task2_{part}")
    with ProcessPoolExecutor(N_JOBS) as ex:
        futs = {ex.submit(_work, u): w for u, w in zip(todo, work)}
        for fut in as_completed(futs):
            if fut.cancelled():
                continue
            k, rows, dt = fut.result()
            (CKPT / part / f"{k}.pkl").write_bytes(pickle.dumps(rows))
            done += 1
            finished_work += futs[fut]
            el = time.time() - t0
            eta = el * (total_work - finished_work) / finished_work
            if done % max(1, len(todo) // 40) == 0 or done == len(todo):
                print(f"[{time.strftime('%H:%M:%S')}] {part} {done}/{len(todo)} {k} {dt:.0f}s; elapsed {el / 60:.1f} min; "
                      f"ETA ~{eta / 60:.1f} min", flush=True)
            secs.append(dt)
            if stop is not None and time.time() > stop and not getattr(ex, "_stopped", False):
                ex._stopped = True
                n_cut = sum(f.cancel() for f in futs)
                print(f"[{time.strftime('%H:%M:%S')}] {part}: stop time reached (plan addendum); {n_cut} units not started "
                      "are cut; waiting for the running ones", flush=True)
    if pilot and secs:
        full_work = sum(sum(u["Ns"]) * u["reps"] for u in U)
        rate = (time.time() - t0) / max(total_work, 1)
        print(f"[{part}] pilot: {len(secs)} units, {sum(secs):.0f} CPU-s; projected wall time for the whole part "
              f"~{rate * full_work / 60:.0f} min on {N_JOBS} workers", flush=True)


def collect() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for part in ("grid", "ss", "conf", "prof", "pooled"):
        files = sorted((CKPT / part).glob("*.pkl"))
        if not files:
            continue
        rows = [r for f in files for r in pickle.loads(f.read_bytes())]
        pd.DataFrame(rows).to_csv(RAW / f"{part}.csv.gz", index=False)
        print(f"{part}: {len(rows)} simulated studies from {len(files)} of {len(units(part))} units")


PARTS = ("conf", "ss", "prof", "pooled", "grid")


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--part", choices=PARTS)
    ap.add_argument("--pilot", type=int, default=0)
    ap.add_argument("--only")
    ap.add_argument("--collect", action="store_true")
    a = ap.parse_args(argv)
    if a.calibrate:
        calibrate()
    if a.part:
        run(a.part, a.pilot, a.only)
    if a.collect:
        collect()
    if not (a.calibrate or a.part or a.collect):
        if not CAL.exists() or SMOKE:
            calibrate()
        for p in PARTS:
            run(p)
        collect()


if __name__ == "__main__":
    main(sys.argv[1:])
