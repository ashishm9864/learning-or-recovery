"""Task 3: robust design search, validation with the Task 2 engine, audit of published designs.

Plan: analysis_plan/03_design.md. Report: src/task3_report.py -> results/task3_report.md.

A *design* is a dict ``{name, family, arms: [{lens: [...], rests: [...]}, ...], ...}``. Each arm is a
sequence of blocks (``lens`` = sequences per block) with the rests between them. People are split equally
over the arms; the analysis fits the group mean of each arm with shared dynamics and per-arm linear terms.

Steps (each checkpointed under results/task3_ckpt/):
    python -m src.design3 --library     # robust criteria for the candidate library -> results/task3_library.csv
    python -m src.design3 --refine      # coordinate exchange on the 3 best           -> results/task3_refined.json
    python -m src.design3 --select      # designs to validate                         -> results/task3_selected.json
    python -m src.design3 --validate    # Task 2 engine, calibrated power             -> results/task3_raw/validate.csv.gz
    python -m src.design3 --audit       # published designs                           -> results/task3_raw/audit*.csv.gz
    python -m src.design3               # all of the above, in order

Criteria (plan §4), computed from noise-free predicted means with AR(1)-whitened residuals:
- T-criterion lambda_1: the smallest whitened squared distance between H1 (Hyb_RI2_R1) means and any H0
  (On_RI2_R1) means, per person (N = 1). N80_FIM = 6.18 / lambda_1.
- SD(G60) at N = 1 from the Fisher information of H1 (finite differences), linear terms as nuisance.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import norm, qmc

from . import models as M
from . import simulate2 as S2
from .config import LOGS, N_JOBS, RESULTS, SEED, SMOKE, save_json

SEQ_S = 1.5                     # s per sequence for the session-length constraint (2024 median: 1.23 s)
MAX_SESSION = 1800.0            # s
MIN_REST = 2.0                  # s
LENS = (10,) if SMOKE else (5, 10, 15, 20)
PRACTICE = (200,) if SMOKE else (200, 300)
REST_MENU = (2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0, 300.0)
PROBES = (30.0, 120.0, 300.0)
Z80 = (norm.ppf(0.95) + norm.ppf(0.80)) ** 2          # 6.18: noncentrality for 80% power, one-sided 5%
H0, H1 = S2.GM["On_RI2_R1"], S2.GM["Hyb_RI2_R1"]
LINCOLS = [0, 1, 2, 4]          # (1, U, I, W): P is zero on scored observations (first sequences not scored)
H0_PARS = ("eta", "a", "tau_r", "rho", "phi", "lam")
H1_PARS = ("eta", "G60", "s", "a", "tau_r", "rho", "phi", "lam")
CKPT = RESULTS / "task3_ckpt"
RAW = RESULTS / "task3_raw"
TARGET_MS = 50.0
JOBS = int(os.environ.get("DESIGN3_JOBS", N_JOBS))      # workers (default: all cores but one)

_C = dict(n_draws=(32, 4), n_worst=(8, 2), passes=(3, 1), reps_null=(400, 6), reps_alt=(300, 4), reps_rec=(200, 3),
          lib_max=(10**9, 12), refine_designs=(3, 1), refine_positions=(10**9, 2))   # smoke: 1 design, 2 rest positions
C = {k: v[1] if SMOKE else v[0] for k, v in _C.items()}
N_VAL = (10,) if SMOKE else (20, 40, 80, 160)
EFFECTS = (0.0, 50.0) if SMOKE else (0.0, 25.0, 50.0, 100.0)
FAMILIES_T = ("T2",) if SMOKE else ("T2", "W")


# ---------------------------------------------------------------------------------- layouts
def arm_key(arm: dict) -> tuple:
    return tuple(int(x) for x in arm["lens"]), tuple(float(x) for x in arm["rests"])


@lru_cache(maxsize=4096)
def _layout(key: tuple) -> dict:
    lens, rests = key
    brk = M.make_breaks(list(lens), list(rests))
    block = np.repeat(np.arange(1, len(lens) + 1), lens).astype(float)
    pos = np.concatenate([np.arange(1, n + 1) for n in lens]).astype(float)
    obs = np.flatnonzero(pos > 1)                 # scored: first sequence of each block is not scored
    hasprev = pos[obs] > 2                         # previous sequence in the same block is also scored
    return dict(brk=brk, block=block, pos=pos, obs=obs, hasprev=hasprev)


def layout(arm: dict) -> dict:
    return _layout(arm_key(arm))


def whiten(v: np.ndarray, L: dict, rho: float) -> np.ndarray:
    """AR(1) whitening of the scored observations (rows of v); the chain restarts in each block."""
    c = np.sqrt(1 - rho**2)
    o, hp = L["obs"], L["hasprev"]
    v = np.asarray(v, float)
    cur, prev = v[o], v[o - 1]
    if v.ndim == 1:
        return np.where(hp, (cur - rho * prev) / c, cur)
    return np.where(hp[:, None], (cur - rho * prev) / c, cur)


def session_s(d: dict, seq_s: float = SEQ_S) -> float:
    return max(sum(a["lens"]) * seq_s + sum(a["rests"]) for a in d["arms"])


def practice(d: dict) -> int:
    return max(sum(a["lens"]) for a in d["arms"])


def feasible(d: dict) -> bool:
    return session_s(d) <= MAX_SESSION + 1e-9 and all(min(a["rests"], default=MIN_REST) >= MIN_REST for a in d["arms"])


# ---------------------------------------------------------------------------------- prior
def _world() -> dict:
    return S2.calibration()["worlds"]["Hyb_RI2_R1"]


def _g60_for(ms: float, th: dict, A: float) -> float:
    return ms / 1000.0 / (A * S2._u1(H1, {**th, "G60": 0.1, "s": 0.5}))


def _offline(th: dict, A: float, tau_c: float, ms: float = TARGET_MS) -> dict:
    G60 = _g60_for(ms, th, A)
    kappa = G60 / (1 - np.exp(-60.0 / tau_c))
    G60, s = M.g_from_kappa(min(kappa, 0.95), tau_c)
    return {**th, "G60": G60, "s": s}


@lru_cache(None)
def prior_draws(n: int | None = None) -> tuple[dict, ...]:
    """Nuisance prior (plan §4), Sobol points with a fixed seed; G60 set so the 60 s gain is 50 ms."""
    n = n or C["n_draws"]
    w = _world()
    th0, lin0 = w["theta"], np.mean(np.array(w["linear"], float), 0)
    U = qmc.Sobol(11, scramble=True, seed=SEED + 3).random(n)
    z = norm.ppf(np.clip(U, 1e-6, 1 - 1e-6))
    out = []
    for i in range(n):
        u = U[i]
        tr1 = float(np.exp(np.log(0.5) + u[3] * (np.log(150.0) - np.log(0.5))))
        lo = max(120.0, 1.5 * tr1)
        tr2 = float(np.exp(np.log(lo) + u[4] * (np.log(600.0) - np.log(lo))))
        th = dict(eta=float(np.clip(th0["eta"] * np.exp(0.5 * z[i, 0]), 1e-4, 0.3)),
                  a=float(np.clip(th0["a"] * np.exp(0.5 * z[i, 1]), 1e-3, 0.9)),
                  lam=float(np.clip(th0["lam"] * np.exp(0.5 * z[i, 2]), 0.3, 29.0)),
                  tau_r=tr1, rho=tr2 / tr1, phi=0.1 + 0.4 * float(u[5]))
        tau_c = float(np.exp(np.log(5.0) + u[6] * (np.log(120.0) - np.log(5.0))))
        lin = lin0 * np.exp(0.2 * z[i, 7:11][[0, 1, 2, 3, 3]])
        lin[3] = 0.0
        lin[4] = lin0[4] * np.exp(0.2 * z[i, 10])
        out.append(dict(th=_offline(th, float(lin[1]), tau_c), lin=lin, tau_c=tau_c, tau_r2=tr2))
    return tuple(out)


@lru_cache(None)
def prior_centre() -> dict:
    w = _world()
    th = {q: w["theta"][q] for q in H0_PARS}
    lin = np.mean(np.array(w["linear"], float), 0)
    k, tau_c, _ = M.offline_coords(w["theta"]["G60"], w["theta"]["s"])
    return dict(th=_offline(th, float(lin[1]), tau_c), lin=lin, tau_c=tau_c, tau_r2=th["tau_r"] * th["rho"])


# ---------------------------------------------------------------------------------- criteria
def _X(model, th: dict, L: dict) -> np.ndarray:
    return S2._states(model, th, L["brk"], L["pos"])


def _enc(th: dict, names) -> np.ndarray:
    return np.array([np.log(th[q]) if q in M.GLOG else th[q] for q in names], float)


def _dec(x, names) -> dict:
    return {q: float(np.exp(v)) if q in M.GLOG else float(v) for q, v in zip(names, x)}


def _bounds(names) -> tuple[np.ndarray, np.ndarray]:
    b = np.array([[np.log(v) if q in M.GLOG else v for v in M.GBOUNDS[q]] for q in names])
    return b[:, 0], b[:, 1]


class Problem:
    """Noise-free H1 means of one design under one prior draw, whitened and weighted for N = 1 in total."""

    def __init__(self, d: dict, draw: dict, rho: float, sigma: float) -> None:
        self.L = [layout(a) for a in d["arms"]]
        self.rho = rho
        self.wt = np.sqrt(1.0 / len(self.L)) / sigma
        self.draw = draw
        self.y = [self.wt * whiten(_X(H1, draw["th"], L) @ draw["lin"], L, rho) for L in self.L]

    def resid(self, x: np.ndarray) -> np.ndarray:
        th = _dec(x, H0_PARS)
        out = []
        for L, y in zip(self.L, self.y):
            Xw = self.wt * whiten(_X(H0, th, L)[:, LINCOLS], L, self.rho)
            c, *_ = np.linalg.lstsq(Xw, y, rcond=None)
            out.append(y - Xw @ c)
        return np.concatenate(out)

    def tcrit(self, warm: list | None = None, n_random: int = 2, seed: int = 0) -> tuple[float, np.ndarray]:
        th = self.draw["th"]
        lo, hi = _bounds(H0_PARS)
        base = {q: th[q] for q in H0_PARS}
        starts = [_enc(base, H0_PARS), _enc({**base, "eta": th["eta"] * 2}, H0_PARS),
                  _enc({**base, "eta": th["eta"] * 3, "a": th["a"] * 0.5}, H0_PARS),
                  _enc({**base, "tau_r": th["tau_r"] * 3, "rho": max(1.6, th["rho"] / 3)}, H0_PARS)]
        rng = np.random.default_rng(seed)
        slo = np.array([np.log(M.GSTART[q][0]) if q in M.GLOG else M.GSTART[q][0] for q in H0_PARS])
        shi = np.array([np.log(M.GSTART[q][1]) if q in M.GLOG else M.GSTART[q][1] for q in H0_PARS])
        starts += [slo + (shi - slo) * rng.random(len(slo)) for _ in range(n_random)]
        starts += list(warm or [])
        best, bx = np.inf, None
        for x0 in starts:
            x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)
            try:
                r = least_squares(self.resid, x0, bounds=(lo, hi), method="trf", x_scale="jac", max_nfev=300)
            except (ValueError, np.linalg.LinAlgError):
                continue
            v = float(np.sum(r.fun**2))
            if v < best:
                best, bx = v, r.x
        return best, bx

    def jacobian(self, h: float = 1e-5) -> np.ndarray:
        """Whitened derivatives of the mean by the 8 dynamic parameters (H1_PARS) and the 4 linear terms of every arm."""
        th = self.draw["th"]
        x0 = _enc(th, H1_PARS)
        lin = self.draw["lin"]
        cols = []
        for j in range(len(x0)):
            xp, xm = x0.copy(), x0.copy()
            xp[j] += h
            xm[j] -= h
            if H1_PARS[j] in ("G60", "s", "phi") and xm[j] < 0:
                xm[j] = x0[j]
            tp, tm = _dec(xp, H1_PARS), _dec(xm, H1_PARS)
            cols.append(np.concatenate([self.wt * whiten((_X(H1, tp, L) - _X(H1, tm, L)) @ lin, L, self.rho)
                                        for L in self.L]) / (xp[j] - xm[j]))
        Jn = np.column_stack(cols)
        blocks = [self.wt * whiten(_X(H1, th, L)[:, LINCOLS], L, self.rho) for L in self.L]
        Jl = np.zeros((Jn.shape[0], 4 * len(blocks)))
        r0 = 0
        for k, B in enumerate(blocks):
            Jl[r0:r0 + len(B), 4 * k:4 * k + 4] = B
            r0 += len(B)
        return np.hstack([Jn, Jl])

    def fisher(self, h: float = 1e-5) -> tuple[float, int, int]:
        """SD(G60) at N = 1, the Fisher rank and the number of parameters."""
        J = self.jacobian(h)
        nrm = np.linalg.norm(J, axis=0)
        nrm = np.where(nrm > 0, nrm, 1.0)
        _, sv, Vt = np.linalg.svd(J / nrm, full_matrices=False)
        keep = sv**2 > M_RANK_TOL * sv[0] ** 2
        rank = int(keep.sum())
        # G60 is estimable if it has no component in the null space (a nuisance at a bound, e.g. tau_r1 = 0.5 s
        # when every rest is >= 10 s, can be unidentified without affecting G60). Variance from the kept directions.
        g = H1_PARS.index("G60")
        if np.linalg.norm(Vt[~keep, g]) > 1e-3:
            return np.inf, rank, J.shape[1]
        var = float(np.sum((Vt[keep, g] / sv[keep]) ** 2)) / nrm[g] ** 2
        return float(np.sqrt(var)), rank, J.shape[1]


M_RANK_TOL = 1e-9


def _noise() -> tuple[float, float]:
    cal = S2.calibration()
    return float(cal["rho_ar"]), float(np.median(_world()["sigma"]))


def evaluate(d: dict, draws=None, warm: dict | None = None, fisher: bool = True) -> dict:
    """Robust criteria of one design over the prior draws (plan §4)."""
    rho, sigma = _noise()
    draws = prior_draws() if draws is None else draws
    lam, sd, xs = [], [], []
    for i, dr in enumerate(draws):
        P = Problem(d, dr, rho, sigma)
        v, x = P.tcrit(warm=(warm or {}).get(i), seed=i, n_random=0 if warm else 2)
        lam.append(v)
        xs.append(x)
        if fisher:
            sd.append(P.fisher()[0])
    lam = np.array(lam)
    n80 = Z80 / np.maximum(lam, 1e-300)
    out = dict(name=d["name"], family=d["family"], L=d.get("L", 0), P=practice(d), arms=len(d["arms"]),
               session_min=session_s(d) / 60, n80_worst=float(n80.max()), n80_mean=float(n80.mean()),
               n80_median=float(np.median(n80)), lam_min=float(lam.min()), worst_draw=int(np.argmax(n80)))
    if fisher:
        sd = np.array(sd)
        c = Problem(d, prior_centre(), rho, sigma).fisher()
        out.update(sd_mean=float(np.mean(sd)), sd_worst=float(np.max(sd)), sd_centre=c[0], rank=c[1], n_par=c[2])
    out["_x"] = xs
    out["_lam"] = lam.tolist()
    return out


# ---------------------------------------------------------------------------------- library
def _design(name, family, arms, L, **kw) -> dict:
    return dict(name=name, family=family, arms=[dict(lens=[int(x) for x in a[0]], rests=[float(x) for x in a[1]]) for a in arms],
                L=int(L), **kw)


def _fill(L: int, P: int, rest_fn, probes: bool, derive: str = "single") -> dict | None:
    """Most training blocks (<= P/L) whose session fits in 30 min."""
    B = int(round(P / L))
    while B >= 4:
        base = [float(r) for r in rest_fn(B)]
        arms = derive_arms(L, base, probes, derive)
        d = dict(arms=[dict(lens=a[0], rests=a[1]) for a in arms])
        if feasible(d):
            return dict(arms=arms, base=base, B=B)
        B -= 1
    return None


def derive_arms(L: int, base: list[float], probes: bool, derive: str) -> list[tuple]:
    B = len(base) + 1
    tails = ([L] * len(PROBES), list(PROBES)) if probes else ([], [])
    variants = [base]
    if derive == "reverse":
        variants = [base, base[::-1]]
    elif derive == "rotate4":
        k = max(1, len(base) // 4)
        variants = [base[j * k:] + base[:j * k] for j in range(4)]
    return [([L] * B + tails[0], list(v) + tails[1]) for v in variants]


def _menu(B: int, seed: int) -> list[float]:
    v = np.resize(np.array([2.0, 10.0, 30.0, 120.0]), B - 1)
    np.random.default_rng(seed).shuffle(v)
    return list(v)


def _long3(B: int, where: str) -> list[float]:
    r = [10.0] * (B - 1)
    m = (B - 1) // 2
    idx = {"start": [0, 1, 2], "middle": [m - 1, m, m + 1], "end": [B - 4, B - 3, B - 2]}[where]
    for i in idx:
        r[i] = 120.0
    return r


def library() -> list[dict]:
    out = []
    for L in LENS:
        for P in PRACTICE:
            fams = [("fixed", f"r{r:g}", lambda B, r=r: [r] * (B - 1), "single") for r in (2.0, 10.0, 30.0, 60.0)]
            fams += [("alternating", f"s{s:g}l{l:g}", lambda B, s=s, l=l: [s if i % 2 == 0 else l for i in range(B - 1)], "single")
                     for s in (2.0, 10.0) for l in (30.0, 60.0, 120.0)]
            fams += [("long3", w, lambda B, w=w: _long3(B, w), "single") for w in ("start", "middle", "end")]
            fams += [("menu", "m4", lambda B, L=L, P=P: _menu(B, 100 * L + P), "single")]
            fams += [("crossover", f"alt_s{s:g}l{l:g}", lambda B, s=s, l=l: [s if i % 2 == 0 else l for i in range(B - 1)],
                      "reverse") for s in (2.0, 10.0) for l in (30.0, 60.0, 120.0)]
            fams += [("crossover", "long3_start_end", lambda B: _long3(B, "start"), "reverse"),
                     ("crossover", "menu", lambda B, L=L, P=P: _menu(B, 100 * L + P), "reverse"),
                     ("latin4", "menu", lambda B, L=L, P=P: _menu(B, 100 * L + P), "rotate4")]
            for fam, par, fn, derive in fams:
                for probes in (False, True):
                    f = _fill(L, P, fn, probes, derive)
                    if f is None:
                        continue
                    name = f"{fam}|{par}|L{L}|P{P}" + ("|probes" if probes else "")
                    out.append(_design(name, fam, f["arms"], L, base=f["base"], derive=derive, probes=probes, B=f["B"]))
    bench = S2.designs()
    for k in ("D1", "D1b", "D2", "D3", "D4", "D4t", "D5", "D1L"):
        if k in bench:
            r = list(bench[k])
            out.append(_design(k, "benchmark2", [([S2.N_SEQ] * (len(r) + 1), r)], S2.N_SEQ, base=r, derive="single",
                               probes=False, B=len(r) + 1))
    seen, uniq = set(), []
    for d in out:
        key = tuple(arm_key(a) for a in d["arms"])
        if key not in seen and feasible(d):
            seen.add(key)
            uniq.append(d)
    return uniq[: C["lib_max"]]


# ---------------------------------------------------------------------------------- parallel helpers
def _pmap(fn, items, label: str, n_jobs: int | None = None) -> list:
    LOGS.mkdir(parents=True, exist_ok=True)
    out = [None] * len(items)
    t0 = time.time()
    with ProcessPoolExecutor(n_jobs or JOBS) as ex:
        futs = {ex.submit(fn, it): i for i, it in enumerate(items)}
        for k, fut in enumerate(as_completed(futs)):
            out[futs[fut]] = fut.result()
            if (k + 1) % max(1, len(items) // 20) == 0 or k + 1 == len(items):
                el = time.time() - t0
                print(f"[{time.strftime('%H:%M:%S')}] {label} {k + 1}/{len(items)}; elapsed {el / 60:.1f} min; "
                      f"ETA ~{el / (k + 1) * (len(items) - k - 1) / 60:.1f} min", flush=True)
    return out


def _eval_job(d: dict) -> dict:
    f = CKPT / "library" / (str(zlib.crc32(d["name"].encode())) + ".pkl")
    if f.exists():
        return pickle.loads(f.read_bytes())
    r = evaluate(d)
    r["design"] = d
    f.write_bytes(pickle.dumps(r))
    return r


def run_library() -> pd.DataFrame:
    (CKPT / "library").mkdir(parents=True, exist_ok=True)
    lib = library()
    print(f"[library] {len(lib)} candidate designs x {len(prior_draws())} prior draws", flush=True)
    res = _pmap(_eval_job, lib, "library")
    df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_") and k != "design"} for r in res])
    df.sort_values("n80_worst").to_csv(RESULTS / "task3_library.csv", index=False)
    save_json("task3_library_designs.json", {r["name"]: r["design"] for r in res})
    save_json("task3_prior.json", dict(draws=[dict(th=d["th"], lin=list(map(float, d["lin"])), tau_c=d["tau_c"], tau_r2=d["tau_r2"])
                                              for d in prior_draws()],
                                       centre=dict(th=prior_centre()["th"], lin=list(map(float, prior_centre()["lin"])),
                                                   tau_c=prior_centre()["tau_c"]),
                                       rho_ar=_noise()[0], sigma=_noise()[1], target_ms=TARGET_MS, seq_s=SEQ_S))
    return df


# ---------------------------------------------------------------------------------- refinement
def _with_base(d: dict, base: list[float], name: str) -> dict:
    arms = derive_arms(d["L"], base, d["probes"], d["derive"])
    return _design(name, "refined", arms, d["L"], base=list(base), derive=d["derive"], probes=d["probes"], B=len(base) + 1,
                   parent=d["name"])


def _sub_eval(a: tuple) -> float:
    d, idx, warm = a
    draws = [prior_draws()[i] for i in idx]
    r = evaluate(d, draws, warm={k: [w] for k, w in enumerate(warm) if w is not None}, fisher=False)
    return r["n80_worst"]


def refine(d: dict, r: dict, log=print) -> dict:
    """Coordinate exchange over the training rests (plan §3): the worst n_worst draws of the starting design."""
    idx = list(np.argsort(r["_lam"])[: C["n_worst"]])
    warm = [r["_x"][i] for i in idx]
    base, cur = list(d["base"]), r["n80_worst"]
    cur_sub = _sub_eval((d, idx, warm))
    for p in range(C["passes"]):
        improved = False
        for j in range(min(len(base), C["refine_positions"])):
            cands = []
            for v in REST_MENU:
                if v == base[j]:
                    continue
                b2 = base.copy()
                b2[j] = v
                d2 = _with_base(d, b2, d["name"] + "|x")
                if feasible(d2):
                    cands.append((v, d2))
            with ProcessPoolExecutor(min(JOBS, max(1, len(cands)))) as ex:
                vals = list(ex.map(_sub_eval, [(d2, idx, warm) for _, d2 in cands]))
            if vals and min(vals) < cur_sub * (1 - 1e-3):
                k = int(np.argmin(vals))
                base[j], cur_sub, improved = cands[k][0], vals[k], True
        log(f"  refine {d['name']}: pass {p + 1}, worst-case N80 on the {len(idx)} hardest draws {cur_sub:.1f}")
        if not improved:
            break
    return _with_base(d, base, f"refined<{d['name']}>")


def run_refine() -> None:
    lib = pd.read_csv(RESULTS / "task3_library.csv")
    designs = json.loads((RESULTS / "task3_library_designs.json").read_text())
    out = {}
    for name in lib.sort_values("n80_worst").name.head(C["refine_designs"]):
        f = CKPT / "refine" / (str(zlib.crc32(name.encode())) + ".pkl")
        f.parent.mkdir(parents=True, exist_ok=True)
        if f.exists():
            out[name] = pickle.loads(f.read_bytes())
            continue
        d = designs[name]
        r = evaluate(d, fisher=False)
        t0 = time.time()
        d2 = refine(d, r, log=lambda s: print(s, flush=True))
        r2 = evaluate(d2)
        r2["design"] = d2
        out[name] = r2
        f.write_bytes(pickle.dumps(r2))
        print(f"[refine] {name}: N80 worst {r['n80_worst']:.1f} -> {r2['n80_worst']:.1f} ({time.time() - t0:.0f} s)", flush=True)
    save_json("task3_refined.json", {k: {**{q: v for q, v in r.items() if not q.startswith("_")}} for k, r in out.items()})


# ---------------------------------------------------------------------------------- selection
def run_select() -> dict:
    lib = pd.read_csv(RESULTS / "task3_library.csv")
    designs = json.loads((RESULTS / "task3_library_designs.json").read_text())
    ref = json.loads((RESULTS / "task3_refined.json").read_text()) if (RESULTS / "task3_refined.json").exists() else {}
    rows = lib.to_dict("records")
    for r in ref.values():
        designs[r["name"]] = r["design"]
        rows.append({k: v for k, v in r.items() if k != "design"})
    df = pd.DataFrame(rows).sort_values("n80_worst")
    chosen, fams = [], set()
    for r in df.itertuples():                       # top 3, distinct by (family, block length, practice)
        d = designs[r.name]
        key = (d.get("parent", r.name).split("|")[0].replace("refined<", ""), r.L, r.P)
        if key in fams:
            continue
        fams.add(key)
        chosen.append((r.name, "top3 (worst-case N80_FIM)"))
        if len(chosen) == 3:
            break
    best_sd = df.sort_values("sd_worst").name.iloc[0]
    if best_sd not in [c[0] for c in chosen]:
        chosen.append((best_sd, "best worst-case SD(G60)"))
    for k in ("D1", "D1L", "D4"):
        if k in designs and k not in [c[0] for c in chosen]:
            chosen.append((k, "reference"))
    sel = {n: dict(role=role, design=designs[n]) for n, role in chosen}
    save_json("task3_selected.json", sel)
    return sel


# ---------------------------------------------------------------------------------- simulation on general layouts
def ar1_layout(n: int, block: np.ndarray, sigma: np.ndarray, rho: float, rng: np.random.Generator) -> np.ndarray:
    T = len(block)
    xi = rng.standard_normal((n, T))
    e = np.empty_like(xi)
    c = np.sqrt(1 - rho**2)
    e[:, 0] = xi[:, 0]
    for k in range(1, T):
        e[:, k] = xi[:, k] if block[k] != block[k - 1] else rho * e[:, k - 1] + c * xi[:, k]
    return e * np.asarray(sigma, float)[:, None]


def simulate_arm(t: S2.Truth, n: int, arm: dict, rng: np.random.Generator, spread: float = 1.0, mean=None) -> dict:
    """As src.simulate2.simulate, for any block layout. ``spread``: factor on the SD of the person factors (0 = identical
    dynamics). ``mean(m, th, lin, brk, pos, z)``: another mean curve, returning (mu, true gain in ms); see src.design_review."""
    cal = S2.calibration()
    W = cal["worlds"][t.world]
    L = layout(arm)
    brk, block, pos = L["brk"], L["block"], L["pos"]
    T = len(brk)
    m, th = M.gmodel(t.model), t.th
    sp = {k: float(spread) * v for k, v in cal["spread"]["between_sd_log"].items()}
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
        if mean is not None:
            mu[i], ms[i] = mean(m, thi, lin[i], brk, pos, np.exp(sp["eta"] * z[i, 2] - sp["eta"] ** 2 / 2))
            continue
        if thi.get("G60", 0) > 0:
            thi["G60"] = float(min(thi["G60"] * np.exp(sp["eta"] * z[i, 2] - sp["eta"] ** 2 / 2), 0.9))
            g60[i] = thi["G60"]
            ms[i] = g60[i] * lin[i, 1] * S2._u1(m, thi) * 1000
        mu[i] = S2._states(m, thi, brk, pos) @ lin[i]
    y = np.maximum(mu + ar1_layout(n, block, sig, cal["rho_ar"], rng), 0.15)
    later = pos[None, :] > 1
    out = later & (rng.random((n, T)) < cal["p_out"])
    y = np.where(out, y * np.exp(0.5 + np.abs(rng.normal(0.0, 0.5, (n, T)))), y)
    scored = later & (rng.random((n, T)) >= cal["p_drop"])
    ly = np.log(y)
    keep = np.zeros_like(scored)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        dev = np.full((n, T), np.nan)
        for b in np.unique(block):
            j = block == b
            Lb = np.where(scored[:, j], ly[:, j], np.nan)
            dev[:, j] = ly[:, j] - np.nanmedian(Lb, axis=1)[:, None]
        mad = 1.4826 * np.nanmedian(np.where(scored, np.abs(dev), np.nan), axis=1)
    keep = scored & (np.abs(dev) <= S2.MAD_CUTOFF * mad[:, None])
    return dict(Y=np.where(keep, y, np.nan), brk=brk, block=block, pos=pos, g60=g60, ms=ms, n_scored=int(keep.sum()),
                n_later=int(n * later.sum()))


def simulate_design(t: S2.Truth, n: int, d: dict, rng: np.random.Generator) -> tuple[list[M.Data], dict]:
    K = len(d["arms"])
    counts = [n // K + (1 if k < n % K else 0) for k in range(K)]
    data, g, ms, ns, nl = [], [], [], 0, 0
    for arm, nk in zip(d["arms"], counts):
        s = simulate_arm(t, nk, arm, rng)
        data.append(S2.group_data(s))
        g.append(s["g60"])
        ms.append(s["ms"])
        ns += s["n_scored"]
        nl += s["n_later"]
    return data, dict(true_G60_mean=float(np.concatenate(g).mean()), true_ms=float(np.concatenate(ms).mean()),
                      frac_scored=ns / max(nl, 1))


# ---------------------------------------------------------------------------------- truths
def truth(family: str, ms: float) -> S2.Truth:
    """T2: Task 2 effect_truth (fast RI 50 s, slow 180 s, tau_c 30 s). W: the 2024 Hyb_RI2_R1 world dynamics."""
    if family == "T2":
        return S2.effect_truth(ms, "RI2")
    w = S2.calibration()["worlds"]["Hyb_RI2_R1"]["theta"]
    base = {q: w[q] for q in H0_PARS}
    if ms <= 0:
        return S2.Truth("On_RI2_R1", tuple(sorted(base.items())), "Hyb_RI2_R1", True)
    t1 = S2.Truth("Hyb_RI2_R1", tuple(sorted({**base, "G60": 0.1, "s": w["s"]}.items())), "Hyb_RI2_R1", True)
    G60 = ms / (S2.mean_gain_ms(t1) / 0.1)
    return S2.Truth("Hyb_RI2_R1", tuple(sorted({**base, "G60": G60, "s": w["s"]}.items())), "Hyb_RI2_R1", True)


# ---------------------------------------------------------------------------------- validation and audit units
def _unit_key(u: dict) -> str:
    return "_".join(str(u[k]) for k in ("part", "dname", "family", "effect", "N", "what")).replace(" ", "")


def run_unit(u: dict) -> list[dict]:
    d = u["design"]
    t = truth(u["family"], u["effect"])
    rng = np.random.default_rng([SEED, 3, zlib.crc32(_unit_key(u).encode())])
    rows = []
    for r in range(u["reps"]):
        seed = int(rng.integers(2**31))
        data, meta = simulate_design(t, u["N"], d, rng)
        row = dict(part=u["part"], design=u["dname"], family=u["family"], effect_ms=u["effect"], N=u["N"], rep=r,
                   what=u["what"], true_model=t.model, pop_gain_ms=S2.mean_gain_ms(t), **meta)
        if u["what"] == "test":
            res, _ = S2.test_pairs(data, seed)
            row.update(res)
        else:
            row.update(S2.selection(data, seed))
        rows.append(row)
    return rows


def _work(u: dict) -> tuple[str, list[dict], float]:
    t0 = time.time()
    return _unit_key(u), run_unit(u), time.time() - t0


def run_units(part: str, U: list[dict]) -> None:
    (CKPT / part).mkdir(parents=True, exist_ok=True)
    n_all = len(U)
    todo = [u for u in U if not (CKPT / part / f"{_unit_key(u)}.pkl").exists()]
    todo.sort(key=lambda u: u["N"])              # small cohorts first (seeds are per unit, so order does not matter)
    print(f"[{part}] {len(U)} units, {len(todo)} to run on {JOBS} workers", flush=True)
    work = [u["reps"] * (u["N"] + 40) for u in todo]
    total, done_w, t0 = sum(work), 0.0, time.time()
    with ProcessPoolExecutor(JOBS) as ex:
        futs = {ex.submit(_work, u): w for u, w in zip(todo, work)}
        stop = S2.stop_time(f"task3_{part}")
        for k, fut in enumerate(as_completed(futs)):
            if fut.cancelled():
                continue
            key, rows, dt = fut.result()
            (CKPT / part / f"{key}.pkl").write_bytes(pickle.dumps(rows))
            done_w += futs[fut]
            el = time.time() - t0
            if (k + 1) % max(1, len(todo) // 30) == 0 or k + 1 == len(todo):
                print(f"[{time.strftime('%H:%M:%S')}] {part} {k + 1}/{len(todo)} {key} {dt:.0f}s; elapsed {el / 60:.1f} min; "
                      f"ETA ~{el * (total - done_w) / max(done_w, 1) / 60:.1f} min", flush=True)
            if stop is not None and time.time() > stop and not getattr(ex, "_stopped", False):
                ex._stopped = True
                n_cut = sum(f.cancel() for f in futs)
                print(f"[{time.strftime('%H:%M:%S')}] {part}: stop time reached (plan 03 addendum 2); {n_cut} units cut", flush=True)
    U = [u for u in U if (CKPT / part / f"{_unit_key(u)}.pkl").exists()]
    if len(U) < n_all:
        print(f"{part}: {n_all - len(U)} units missing (cut); the raw file holds {len(U)} units", flush=True)
    rows = [r for u in U for r in pickle.loads((CKPT / part / f"{_unit_key(u)}.pkl").read_bytes())]
    RAW.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RAW / f"{part}.csv.gz", index=False)


# Plan 03, addendum 2: N = 160 is cut for these secondary candidates (the primary metric uses N = 40 only)
SECONDARY_CUT = ("refined<crossover|menu|L5|P300>", "refined<latin4|menu|L5|P200|probes>", "latin4|menu|L5|P300|probes")


def validation_units() -> list[dict]:
    sel = json.loads((RESULTS / "task3_selected.json").read_text())
    U = []
    for name, s in sel.items():
        for fam in FAMILIES_T:
            for N in N_VAL:
                if name in SECONDARY_CUT and N == 160 and not SMOKE:
                    continue
                for e in EFFECTS:
                    U.append(dict(part="validate", dname=name, design=s["design"], family=fam, effect=e, N=N, what="test",
                                  reps=C["reps_null"] if e == 0 else C["reps_alt"]))
    return U


# --- audit designs (plan §6)
AUDIT_N = {"Bönstrup 2019": 27, "Buch 2021": 33, "ds006502 (Dash 2025)": 30, "Gupta & Rickard 2022": 157,
           "Gupta & Rickard 2024": 166, "Das 2025 Exp. 1": 70, "Das 2025 Exp. 2": 346}
AUDIT_SOURCE = {"Bönstrup 2019": "openneuro_ds006502", "Buch 2021": "openneuro_ds006502",
                "ds006502 (Dash 2025)": "openneuro_ds006502", "Gupta & Rickard 2022": "gupta_rickard_2022",
                "Gupta & Rickard 2024": "gupta_rickard_2024", "Das 2025 Exp. 1": "das_2025_exp1", "Das 2025 Exp. 2": "das_2025_exp2"}


def audit_designs() -> dict:
    """Rebuild published designs: scheduled rests and the median sequences per block in the real data."""
    f = RESULTS / "task3_audit_designs.json"
    if f.exists():
        return json.loads(f.read_text())
    from .human import SCHEDULES, load
    per_ds = {}
    for ds in sorted(set(AUDIT_SOURCE.values())):
        d = load(ds, False)
        arms = []
        for c, g in d.groupby("condition"):
            lens = g.groupby(["participant", "block"]).pos.max().groupby("block").median()
            lens = [max(1, int(round(v))) for v in lens.sort_index().values]
            rests = [float(x) for x in SCHEDULES[(ds, c)].sort_index().values[1:len(lens)]]
            arms.append(dict(condition=c, lens=lens, rests=rests, n=int(g.participant.nunique())))
        per_ds[ds] = arms
    out = {}
    for study, ds in AUDIT_SOURCE.items():
        arms = per_ds[ds]
        out[study] = dict(name=study, family="published", N=AUDIT_N[study], source=ds, L=0,
                          arms=[dict(lens=a["lens"], rests=a["rests"]) for a in arms],
                          conditions=[a["condition"] for a in arms], n_by_arm_in_data=[a["n"] for a in arms])
    save_json("task3_audit_designs.json", out)
    return out


def audit_units() -> list[dict]:
    U = []
    for study, d in audit_designs().items():
        for e in (0.0, TARGET_MS):
            U.append(dict(part="audit", dname=study, design=d, family="T2", effect=e, N=d["N"], what="test",
                          reps=C["reps_null"] if e == 0 else C["reps_alt"]))
        for e in (0.0, TARGET_MS):
            U.append(dict(part="audit_rec", dname=study, design=d, family="W", effect=e, N=d["N"], what="select",
                          reps=C["reps_rec"]))
    return U


def audit_fim() -> pd.DataFrame:
    rows = []
    for study, d in audit_designs().items():
        r = evaluate(d)
        rows.append({k: v for k, v in r.items() if not k.startswith("_")} | dict(N=d["N"], session_min=session_s(d, 1.23) / 60))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "task3_audit_fim.csv", index=False)
    return df


# ---------------------------------------------------------------------------------- 2 s check (plan §7)
def two_second_check(d: dict) -> dict:
    """Predicted means with 2 s rests vs the same blocks merged (no rest), at the prior centre, by component."""
    c = prior_centre()
    th, lin = c["th"], c["lin"]
    out = []
    for arm in d["arms"]:
        lens, rests = list(arm["lens"]), list(arm["rests"])
        if 2.0 not in rests:
            continue
        L = layout(arm)
        X = _X(H1, th, L)
        mlens, mrests = [lens[0]], []
        for n_, r_ in zip(lens[1:], rests):
            if r_ == 2.0:
                mlens[-1] += n_
            else:
                mlens.append(n_)
                mrests.append(r_)
        Lm = layout(dict(lens=mlens, rests=mrests))
        Xm = _X(H1, th, Lm)
        after = np.flatnonzero((L["brk"] == 2.0))           # first sequence after each 2 s rest
        win = np.unique(np.concatenate([after + k for k in range(5)]))
        win = win[win < len(L["brk"])]
        comp = {"learning (U)": 1, "RI (I)": 2, "restart (P, W)": [3, 4]}
        res = {}
        for k, j in comp.items():
            jj = np.atleast_1d(j)
            res[k] = float(1000 * np.mean((X[win][:, jj] @ lin[jj]) - (Xm[win][:, jj] @ lin[jj])))
        res["total"] = float(1000 * np.mean(X[win] @ lin - Xm[win] @ lin))
        g2 = M.gain(th, 2.0)
        res["offline gain G(2 s) (fraction of remaining gap)"] = g2
        out.append(res)
    return dict(per_arm=out, note="mean difference (ms) of the predicted sequence time over the 5 sequences after each 2 s rest; "
                                  "negative = faster with the 2 s rest than with no rest")


# ---------------------------------------------------------------------------------- main
def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser()
    for k in ("library", "refine", "select", "validate", "audit"):
        ap.add_argument(f"--{k}", action="store_true")
    a = ap.parse_args(argv)
    every = not any(vars(a).values())
    t0 = time.time()
    if a.library or every:
        run_library()
    if a.refine or every:
        run_refine()
    if a.select or every:
        run_select()
    if a.validate or every:
        run_units("validate", validation_units())
    if a.audit or every:
        audit_fim()
        U = audit_units()
        run_units("audit", [u for u in U if u["part"] == "audit"])
        run_units("audit_rec", [u for u in U if u["part"] == "audit_rec"])
    print(f"design3 done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
