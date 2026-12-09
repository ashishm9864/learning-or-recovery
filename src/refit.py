"""Task 1: refit the human data with the new model family (analysis_plan/01_models.md).

Jobs (each checkpointed in results/task1_ckpt/, so a crash or restart resumes):
  group       Gupta & Rickard 2024 group means, per condition and joint, for every scoring rule
              (first sequence of a block scored or not) and response scale (time, log time,
              keys/s). On the time scale also training-only fits that forecast the test after
              the 300 s rest.
  individual  every Gupta & Rickard 2024 / 2022 participant, time scale, both scoring rules.
  pooled      every data set: shared dynamics, per-person (y_inf, A, beta, pi, omega) and per-person
              precision weights estimated without a model. All scoring x scale variants on all
              data, plus training-only fits (time scale) that forecast the test.

Outputs: results/task1_{group,individual,pooled}_fits.csv, results/task1_{group,pooled}_retention.csv.
Summaries and the report are made by src/task1_report.py.
"""
from __future__ import annotations

import argparse
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from . import models as M
from .config import COUNTS, N_JOBS, RESULTS, SMOKE
from .fit_and_eval import CONDS, GR, phases
from .human import group_mean, load, series

ALLG = list(M.GFAMILY.values())
OLD5 = list(M.MODELS.values())
SCALES = ("time", "logtime", "rate")
DATASETS = (*GR, "das_2025_exp1")
CKPT = RESULTS / "task1_ckpt"
LOGB = {q for q in M.GLOG}


# ----------------------------------------------------------------------------- rows
def _at(q: str, v: float, lo: float, hi: float) -> bool:
    if q in LOGB:
        return v <= lo * 1.01 + 1e-12 or v >= hi * 0.99
    return v <= lo + 0.01 * (hi - lo) or v >= hi - 0.01 * (hi - lo)


def gbounds(f: M.GFit) -> dict:
    """Parameters at a bound, by kind (new coordinates)."""
    th, m = f.theta, M.gmodel(f.model)
    hits = [q for q, v in th.items() if _at(q, v, *M.GBOUNDS[q])]
    if "eta" in th and th["eta"] < 1e-5 and "eta" not in hits:
        hits.append("eta")
    no_off = m.offline and th["G60"] <= 1e-6
    shape = m.offline and not no_off and not f.redundant and ("s" in hits or th["G60"] >= 0.99 * M.GBOUNDS["G60"][1])
    nuis = [q for q in hits if q in ("a", "tau_r", "rho", "phi", "lam", "alpha")]
    return dict(at_bounds=";".join(hits) or "none", b_no_offline=no_off, b_shape=shape, b_no_online="eta" in hits,
                b_nuisance=";".join(nuis) or "none", b_any=bool(no_off or shape or "eta" in hits or nuis))


def obounds(f: M.Fit) -> dict:
    """Same classification in the old (kappa, tau_c) coordinates."""
    th, hits = f.theta, []
    for q in ("eta", "kappa", "a", "tau_r", "tau_c", "alpha"):
        if q in th and q in M.ALL_MODELS[f.model].free:
            lo, hi = M.BOUNDS[q]
            if th[q] <= lo * 1.01 + 1e-9 or th[q] >= hi * 0.99 or (q == "eta" and th[q] < 1e-5):
                hits.append(q)
    off = "kappa" in M.ALL_MODELS[f.model].free
    no_off = off and th["kappa"] <= 1e-6
    shape = off and not no_off and ("tau_c" in hits or "kappa" in hits)
    nuis = [q for q in hits if q in ("a", "tau_r", "alpha")]
    return dict(at_bounds=";".join(hits) or "none", b_no_offline=no_off, b_shape=shape, b_no_online="eta" in hits,
                b_nuisance=";".join(nuis) or "none", b_any=bool(no_off or shape or "eta" in hits or nuis))


def grow(f: M.GFit, **key) -> dict:
    m = M.gmodel(f.model)
    row = dict(**key, model=f.model, coords="G60", learn=m.learn, ri=m.ri, kp=m.kp, n=f.n, k=f.k, nll=f.nll, aic=f.aic,
               bic=f.bic, sigma=f.sigma, n_agree=f.n_agree, n_starts=len(f.start_nlls), shape_redundant=f.redundant)
    row.update({q: f.theta.get(q, np.nan) for q in M.GPARS})
    row.update(f.derived())
    row.update(gbounds(f))
    if f.n_series == 1:
        row.update(dict(zip(M.LIN, f.linear[0])))
    return row


def orow(f: M.Fit, **key) -> dict:
    th = f.theta
    row = dict(**key, model=f.model, coords="kappa", n=f.n, k=f.k, nll=f.nll, aic=f.aic, bic=f.bic, sigma=f.sigma,
               n_agree=f.n_agree, n_starts=len(f.start_nlls),
               **{q: th.get(q, np.nan) for q in ("eta", "kappa", "a", "tau_r", "tau_c", "alpha")})
    if "kappa" in M.ALL_MODELS[f.model].free:
        row["G60"], row["s"] = M.g_from_kappa(th["kappa"], th["tau_c"])
    row.update(obounds(f))
    return row


# ------------------------------------------------------------------------ forecasts
def ridge_ends(f: M.GFit, d: float) -> dict[str, M.GFit]:
    """With one trained break length d only G(d) is identified. Two equally good fits: a step
    (s = 0: G(300) = G(d)) and the slowest admissible consolidation (s = 1: largest G(300))."""
    if not (M.gmodel(f.model).offline and f.redundant):
        return {"": f}
    K = M.gain(f.theta, d)
    out = {"|step": M.GFit(**{**f.__dict__, "theta": {**f.theta, "G60": K, "s": 0.0}})}
    hi = M.gain({"G60": M.GBOUNDS["G60"][1], "s": 1.0}, d)
    G = M.GBOUNDS["G60"][1] if K >= hi else (0.0 if K <= 0 else brentq(lambda g: M.gain({"G60": g, "s": 1.0}, d) - K, 0.0, M.GBOUNDS["G60"][1]))
    out["|slow"] = M.GFit(**{**f.__dict__, "theta": {**f.theta, "G60": G, "s": 1.0}})
    return out


def forecast(d: M.Data, pred: np.ndarray, test: set, **key) -> dict:
    """Retention error, predicted - observed (positive = improvement over the rest underpredicted)."""
    m = np.isin(d.block, list(test)) & (d.w > 0)
    if not m.any():
        return {}
    first = d.block[m].min()
    mf = m & (d.block == first)
    e = pred - d.y
    return dict(**key, n_test=int(m.sum()), n_first=int(mf.sum()), bias_all=float(e[m].mean()), bias_first=float(e[mf].mean()),
                rmse_all=float(np.sqrt(np.mean(e[m] ** 2))))


def persistence(d: M.Data, train: set) -> np.ndarray:
    """No change after the rest: mean of the last training blocks (last 2 if fewer than 20
    training blocks, else last 6); if they hold fewer than 3 scored sequences, the last 3
    scored training sequences."""
    tb = sorted(train)
    last = np.isin(d.block, tb[-2 if len(tb) < 20 else -6:]) & (d.w > 0)
    if last.sum() < 3:
        idx = np.flatnonzero(np.isin(d.block, tb) & (d.w > 0))[-3:]
        last = np.isin(np.arange(len(d.y)), idx)
    return np.full(len(d.y), d.y[last].mean())


def gap_end(f: M.GFit, S: list[M.Data], train: list[set]) -> float:
    """Median over people of A_j U_j at the end of training (s): the remaining skill gap in
    seconds per sequence, which converts a gain G into ms."""
    m = M.gmodel(f.model)
    p, _ = M.natural(m, {**M.GDEFAULT, **f.theta})
    out = []
    for j, (d, tr) in enumerate(zip(S, train)):
        X, _ = M._gstates(d.brk, d.pos, p, m.learn == "power", M.RI_CODE[m.ri], m.kp)
        idx = np.flatnonzero(np.isin(d.block, list(tr)))
        if len(idx):
            out.append(f.linear[j][1] * X[idx[-1], 1])
    return float(np.median(out)) if out else np.nan


# ------------------------------------------------------------------------------ jobs
SCORINGS = (False, True, "rule")     # first not scored (primary) / scored / scored + 4-MAD rule (plan 01b)


def skey(first: bool | str) -> dict:
    return dict(first_scored=bool(first), first_rule=first == "rule")


def group_job(first: bool, scale: str) -> dict:
    d = load("gupta_rickard_2024", first)
    D = {c: group_mean(d[d.condition == c], scale) for c in CONDS}
    key = dict(level="group", dataset="gupta_rickard_2024", **skey(first), scale=scale)
    P = {c: phases(d[d.condition == c]) for c in CONDS}
    rows, ret = [], []
    for c, data in [*D.items(), ("joint", list(D.values()))]:
        fits = M.gfit_all(ALLG, data, scale, n_starts=16, seed=1)
        old = M.fit_all(OLD5, data, scale, 16, 1, retry=True)
        new = [grow(f, **key, condition=c) for f in fits.values()]
        if c == "joint" and scale == "time":
            for r, f in zip(new, fits.values()):
                r["gap_end_s"] = gap_end(f, data, [P[q][0] for q in CONDS])
        rows += new + [orow(f, **key, condition=c) for f in old.values()]
    if scale == "time":
        T = {c: D[c].masked(np.isin(D[c].block, list(P[c][0]))) for c in CONDS}
        rk = dict(dataset="gupta_rickard_2024", **skey(first))
        for c in CONDS:
            tf = M.gfit_all(ALLG, T[c], scale, n_starts=16, seed=2)
            rows += [grow(f, **key, condition=f"{c}_train_only") for f in tf.values()]
            for f in tf.values():
                for tag, v in ridge_ends(f, float(c[1:])).items():
                    ret.append(forecast(D[c], v.predict(D[c]), P[c][1], **rk, fit="per_group", condition=c, model=f.model + tag,
                                        train_bic=f.bic))
            ret.append(forecast(D[c], persistence(D[c], P[c][0]), P[c][1], **rk, fit="per_group", condition=c, model="Persistence",
                                train_bic="no_fit"))
        jf = M.gfit_all(ALLG, [T[c] for c in CONDS], scale, n_starts=16, seed=2)
        for j, c in enumerate(CONDS):
            for f in jf.values():
                ret.append(forecast(D[c], f.predict(D[c], j), P[c][1], **rk, fit="joint", condition=c, model=f.model, train_bic=f.bic))
            ret.append(forecast(D[c], persistence(D[c], P[c][0]), P[c][1], **rk, fit="joint", condition=c, model="Persistence",
                                train_bic="no_fit"))
        for f in jf.values():
            rows.append({**grow(f, **key, condition="joint_train_only"), "gap_end_s": gap_end(f, [T[c] for c in CONDS], [P[c][0] for c in CONDS])})
    return dict(fits=rows, retention=[r for r in ret if r])


def individual_job(ds: str, cond: str, pid: str, g: pd.DataFrame, first: bool, seed: int) -> dict:
    d, (train, test) = series(g), phases(g)
    d = d.masked(np.isin(d.block, list(train | test)))
    key = dict(level="individual", dataset=ds, condition=cond, participant=pid, **skey(first), scale="time")
    fits = M.gfit_all(ALLG, d, "time", n_starts=12, seed=seed)
    rows = [grow(f, **key) for f in fits.values()]
    if not first:      # old coordinates, for the bounds comparison (as in benchmark 3)
        rows += [orow(f, **key) for f in M.fit_all(OLD5, d, "time", 12, seed, retry=True).values()]
    return dict(fits=rows)


def weighted(d: pd.DataFrame, scale: str, first: bool) -> tuple[list[M.Data], np.ndarray, list[set], list[set]]:
    """Series with per-person precision weights from successive within-block differences of
    scored sequences at positions >= 2 (no model involved): Var(y_k - y_{k-1}) ~ 2 sigma_j^2."""
    S, strata, train, test = [], [], [], []
    for (c, p), g in d.groupby(["condition", "participant"], sort=True):
        s = series(g, scale)
        tr, te = phases(g)
        S.append(s.masked(np.isin(s.block, list(tr | te))))
        strata.append(c)
        train.append(tr)
        test.append(te)
    v = []
    for s in S:
        ok = (s.w[1:] > 0) & (s.w[:-1] > 0) & (s.block[1:] == s.block[:-1]) & (s.pos[:-1] >= 2)
        dy = np.diff(s.y)[ok]
        v.append(np.mean(dy**2) / 2 if len(dy) >= 5 else np.nan)
    v = np.array(v)
    v = np.where(np.isfinite(v), v, np.nanmedian(v))
    med = np.median(v)
    v = np.maximum(v, 0.25 * med)
    S = [M.Data(s.brk, s.y, (s.w > 0) * med / v[j], s.block, s.label, s.pos) for j, s in enumerate(S)]
    return S, np.array(strata), train, test


def pooled_job(ds: str, first: bool, scale: str, phase: str) -> dict:
    ds, _, cond = ds.partition("-")          # "das_2025_exp3-Repeating": one group of a data set (plan 01c, part B)
    d = load(ds, first)
    if cond:
        d = d[d.condition == cond]
        ds = f"{ds}_{cond.lower()}"
    if SMOKE:
        keep = d.groupby("condition").participant.unique().map(lambda p: set(p[:COUNTS["individuals_per_cell"]]))
        d = d[[p in keep[c] for c, p in zip(d.condition, d.participant)]]
    S, strata, train, test = weighted(d, scale, first)
    key = dict(level="pooled", dataset=ds, **skey(first), scale=scale, condition=phase, participants=len(S))
    if phase == "all":
        fits = M.gfit_all(ALLG, S, scale, n_starts=8, seed=3)
        rows = [grow(f, **key) for f in fits.values()]
        if scale == "time":
            for f in fits.values():
                rows[[r["model"] for r in rows].index(f.model)]["gap_end_s"] = gap_end(f, S, train)
        if scale == "time" and not first:
            rows += [orow(f, **key) for f in M.fit_all(OLD5, S, scale, 8, 3, retry=True).values()]
        out = dict(fits=rows)
        if cond:        # plan 01c part B: per-person linear terms (B2 compares the preplanning offset pi)
            out["linear"] = [dict(dataset=ds, **skey(first), scale=scale, model=m, participant=s.label,
                                  **{c: float(v) for c, v in zip(M.LIN, fits[m].linear[j])})
                             for m in ("On_RI2_R1", "Hyb_RI2_R1", "On_RI1_R1", "Hyb_RI1_R1") for j, s in enumerate(S)]
        return out
    T = [s.masked(np.isin(s.block, list(tr))) for s, tr in zip(S, train)]
    fits = M.gfit_all(ALLG, T, scale, n_starts=8, seed=4)
    rows, ret = [grow(f, **key) for f in fits.values()], []
    for f in fits.values():
        rows[[r["model"] for r in rows].index(f.model)]["gap_end_s"] = gap_end(f, T, train)
    rk = dict(dataset=ds, **skey(first), fit="pooled")
    for j, s in enumerate(S):
        for f in fits.values():
            ret.append(forecast(s, f.predict(s, j), test[j], **rk, condition=strata[j], participant=s.label, model=f.model))
        ret.append(forecast(s, persistence(s, train[j]), test[j], **rk, condition=strata[j], participant=s.label, model="Persistence"))
    return dict(fits=rows, retention=[r for r in ret if r])


# --------------------------------------------------------------------------- driver
def _run(job: tuple) -> tuple[str, dict, float]:
    t = time.time()
    kind, args = job[0], job[1:]
    out = {"group": group_job, "pooled": pooled_job}[kind](*args) if kind != "individual" else individual_job(*args)
    return job_id(job), out, time.time() - t


def job_id(job: tuple) -> str:
    if job[0] == "individual":
        return f"individual_{job[1]}_{job[3]}_{ {False: 'N', True: 'F', 'rule': 'R'}[job[5]] }"
    return "_".join(str(x) for x in job)


PART_B = tuple(f"das_2025_exp{e}-{c}" for e in (3, 4) for c in ("Repeating", "Nonrepeating"))   # plan 01c, part B


def jobs() -> list[tuple]:
    # plan 01c: Das Exp. 2 replicates the Das Exp. 1 analysis; Exps 3-4 are fitted per group, time scale, no test
    out = [("pooled", "das_2025_exp2", first, sc, "all") for first in SCORINGS for sc in SCALES]
    out += [("pooled", "das_2025_exp2", first, "time", "train") for first in SCORINGS]
    out += [("pooled", ds, first, "time", "all") for ds in PART_B for first in SCORINGS]
    out += [("pooled", "openneuro_ds006502", first, sc, "all") for first in SCORINGS for sc in SCALES]       # plan 01c, part C
    out += [("pooled", ds, first, sc, "all") for ds in DATASETS for first in SCORINGS for sc in SCALES]
    out += [("pooled", ds, first, "time", "train") for ds in DATASETS for first in SCORINGS]
    out += [("group", first, sc) for first in SCORINGS for sc in SCALES]
    for ds in GR:
        for first in SCORINGS:
            d = load(ds, first)
            keep = d.groupby("condition").participant.unique().map(lambda p: set(p[:COUNTS["individuals_per_cell"]]))
            out += [("individual", ds, c, p, g, first, i) for i, ((c, p), g) in enumerate(d.groupby(["condition", "participant"]))
                    if p in keep[c]]
    return out


def collect() -> None:
    parts = {"fits": {}, "retention": {}, "linear": {}}
    for f in sorted(CKPT.glob("*.pkl")):
        out = pickle.loads(f.read_bytes())
        lvl = f.stem.split("_")[0]
        for k, v in out.items():
            parts[k].setdefault(lvl, []).extend(v)
    def frame(rows: list) -> pd.DataFrame:
        df = pd.DataFrame(rows)
        if "first_scored" in df:
            df["first_rule"] = df.get("first_rule", False)
            df["first_rule"] = df.first_rule.fillna(False).astype(bool)
        return df

    for lvl, rows in parts["fits"].items():
        frame(rows).to_csv(RESULTS / f"task1_{lvl}_fits.csv", index=False)
    for lvl, rows in parts["retention"].items():
        frame(rows).to_csv(RESULTS / f"task1_{lvl}_retention.csv", index=False)
    for lvl, rows in parts["linear"].items():
        frame(rows).to_csv(RESULTS / f"task1_{lvl}_linear.csv", index=False)


def run(only: str | None = None, pilot: int = 0) -> None:
    CKPT.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs() if (only is None or j[0] == only) and not (CKPT / f"{job_id(j)}.pkl").exists()]
    if pilot:
        todo = todo[:pilot]
    print(f"{len(todo)} jobs to run on {N_JOBS} workers", flush=True)
    t0, done, cost = time.time(), 0, {}
    with ProcessPoolExecutor(N_JOBS) as ex:
        futs = [ex.submit(_run, j) for j in todo]
        for fu in as_completed(futs):
            jid, out, dt = fu.result()
            (CKPT / f"{jid}.pkl").write_bytes(pickle.dumps(out))
            done += 1
            kind = jid.split("_")[0]
            cost.setdefault(kind, []).append(dt)
            el = time.time() - t0
            print(f"[{time.strftime('%H:%M:%S')}] {done}/{len(todo)} {jid} {dt:.0f}s; elapsed {el / 60:.1f} min; "
                  f"ETA ~{el / done * (len(todo) - done) / 60:.1f} min", flush=True)
    for k, v in cost.items():
        print(f"{k}: {len(v)} jobs, mean {np.mean(v):.1f}s, max {np.max(v):.1f}s", flush=True)
    collect()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["group", "individual", "pooled"])
    ap.add_argument("--pilot", type=int, default=0)
    ap.add_argument("--collect", action="store_true")
    a = ap.parse_args()
    collect() if a.collect else run(a.only, a.pilot)
