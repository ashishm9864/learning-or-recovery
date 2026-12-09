"""Task 0 spot check: recompute summary numbers with code that does not share the pipeline's fitting code.

Each check states the summary value, how it is recomputed here and the recomputed value.
Writes results/task0_spot_check.json. Run: python -m src.spot_check

1. G&R 2024 sessions and analysed participants, counted straight from the raw CSV files.
2. Group-mean residual SD of Online + RI (0.067 s): an independent model implementation
   (plain Python recursion, scipy least squares) fitted to group means rebuilt from the
   sequence table.
3. LR = 82 against kappa = 0 for the joint 2024 group-mean fit: the same independent
   implementation, fitted jointly to the four groups (shared dynamics, own y_inf, A, beta).
4. "BIC picks Offline only in 78%" (truth Online + RI, design D1, group noise): recounted from
   the trial file, and re-simulated with fresh seeds and an independent simulator.
5. Power 68% for D4 at group noise: recounted from the trial file.
6. Das held-out test, Full hybrid vs Offline + RI, +212 [+115, +325]: recomputed from the
   per-participant held-out log-likelihoods with a fresh bootstrap.
7. 97% of individual Full-hybrid fits have a parameter at a bound: recounted.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear, minimize

from .config import N_JOBS, PROCESSED, RESULTS, SEED, TRUTH_ONLINE, save_json
from .data_preprocess import RAW

CONDS = ("S10", "S30", "M10", "M30")


# ----------------------------------------------------------------------- independent model code
def basis(brk, eta, kappa, a, tau_r, tau_c):
    """U = 1 - S and I by direct recursion (no shared code with src.models)."""
    U, I, u, i = [], [], 1.0, 0.0
    for k, d in enumerate(brk):
        if k > 0:
            u *= 1 - eta
            i += a * (1 - i)
        if d > 0:
            u *= 1 - kappa * (1 - np.exp(-d / tau_c))
            i *= np.exp(-d / tau_r)
        U.append(u)
        I.append(i)
    return np.array(U), np.array(I)


LOGS = ("eta", "a", "tau_r", "tau_c")          # searched on the log scale


def rss(x, series, names):
    theta = [np.exp(v) if p in LOGS else v for p, v in zip(names, x)]
    th = {**dict(eta=0.0, kappa=0.0, a=0.0, tau_r=1.0, tau_c=1.0), **dict(zip(names, theta))}
    total = 0.0
    for brk, y, m in series:
        U, I = basis(brk, **th)
        X = np.column_stack([np.ones(m.sum()), U[m], I[m]])
        r = lsq_linear(X, y[m], bounds=([0, 0, 0], [np.inf] * 3))
        total += float(np.sum((y[m] - X @ r.x) ** 2))
    return total


def nll(theta, series, names):
    n = sum(m.sum() for _, _, m in series)
    return 0.5 * n * (np.log(2 * np.pi * rss(theta, series, names) / n) + 1)


LO = dict(eta=1e-6, kappa=0.0, a=1e-3, tau_r=0.5, tau_c=0.5)
HI = dict(eta=0.5, kappa=0.999, a=0.95, tau_r=1000.0, tau_c=2000.0)


def _start(a):
    names, series, x0 = a
    b = [(np.log(LO[p]), np.log(HI[p])) if p in LOGS else (LO[p], HI[p]) for p in names]
    r = minimize(nll, x0, args=(series, names), method="L-BFGS-B", bounds=b, options=dict(maxiter=400))
    return float(r.fun), r.x.tolist()


def best_fit(ex, names, series, n_starts=24, seed=0):
    rng = np.random.default_rng(seed)
    starts = []
    for _ in range(n_starts):
        th = dict(eta=10 ** rng.uniform(-3, -0.7), kappa=rng.uniform(0, 0.9), a=10 ** rng.uniform(-2.3, -0.3),
                  tau_r=10 ** rng.uniform(0.3, 2.5), tau_c=10 ** rng.uniform(0, 2.8))
        starts.append([np.log(th[p]) if p in LOGS else th[p] for p in names])
    return min(ex.map(_start, [(names, series, x) for x in starts]))


def group_series(d):
    """Group means per (block, position), rebuilt here; rests from the schedule column."""
    out = []
    for c in CONDS:
        g = d[d.condition == c]
        grid = g[["block", "pos"]].drop_duplicates().sort_values(["block", "pos"])
        m = g[g.use].groupby(["block", "pos"]).y.mean().reindex(pd.MultiIndex.from_frame(grid))
        rest = g.groupby("block").rest_before.first()
        b = grid.block.to_numpy()
        first = np.r_[True, b[1:] != b[:-1]]
        # rest before a block = sum of scheduled rests since the previous observed block
        sched = rest.reindex(range(int(b.min()), int(b.max()) + 1)).fillna(0.0)
        cum = sched.cumsum()
        brk = np.where(first, cum.reindex(b).to_numpy() - np.r_[cum.reindex(b).to_numpy()[0], cum.reindex(b).to_numpy()[:-1]], 0.0)
        y = m.to_numpy()
        out.append((brk, np.nan_to_num(y), np.isfinite(y)))
    return out


# ------------------------------------------------------------------------- independent simulator
def _mc(a):
    rep, sigma = a
    from . import models as M          # fitting uses the project's fitter; simulation does not
    rng = np.random.default_rng([SEED, 999, rep])
    spread = dict(eta=0.4, a=0.4, beta=0.3, tau_r=0.4)       # same population as the benchmark
    th = {k: v * float(np.exp(spread[k] * rng.normal())) if k in spread else v for k, v in TRUTH_ONLINE.items()}
    th["a"] = min(th["a"], 0.9)
    brk = np.array([0.0] * 10 + ([10.0] + [0.0] * 9) * 11)   # design D1: 12 blocks of 10, 10 s rests
    U, I = basis(brk, th["eta"], 0.0, th["a"], th["tau_r"], 1.0)
    y = th["y_inf"] + (th["y_0"] - th["y_inf"]) * U + th["beta"] * I + rng.normal(0, sigma, len(brk))
    fits = M.fit_all([M.M_ONLINE_RI, M.M_OFFLINE_ONLY, M.M_FULL], M.Data(brk, y), n_starts=12, seed=rep, retry=True)
    return min(fits, key=lambda k: fits[k].bic)


def run() -> dict:
    out = {}
    # 1. sessions in the raw 2024 files
    sessions = 0
    for c in CONDS:
        r = pd.read_csv(RAW / "gupta_rickard_2024" / f"br{c}RT.csv", usecols=["ID", "trial"], low_memory=False)
        restart = (r.trial < r.trial.shift()) & (r.ID == r.ID.shift())
        sessions += int(r.ID.nunique() + restart.sum())
    seq = pd.read_csv(PROCESSED / "sequences.csv", dtype={"participant": str})
    analysed = int(seq[seq.dataset == "gupta_rickard_2024"].participant.nunique())
    out["1_gr2024_sessions"] = dict(summary="168 sessions, 166 analysed", recomputed=f"{sessions} sessions, {analysed} analysed",
                                    match=sessions == 168 and analysed == 166)

    d = seq[(seq.dataset == "gupta_rickard_2024") & (seq.phase != "warmup")]
    series = group_series(d)
    with ProcessPoolExecutor(N_JOBS) as ex:
        # 2. group-mean noise
        names = ["eta", "a", "tau_r"]
        sig = []
        for s in series:
            f, x = best_fit(ex, names, [s], 16, 1)
            sig.append(np.sqrt(rss(x, [s], names) / s[2].sum()))
        out["2_sigma_group"] = dict(summary=0.067, recomputed=round(float(np.median(sig)), 4), by_group=dict(zip(CONDS, np.round(sig, 4).tolist())),
                                    match=abs(float(np.median(sig)) - 0.0667) < 0.002)
        # 3. joint LR against kappa = 0
        f0, x0 = best_fit(ex, ["eta", "a", "tau_r"], series, 24, 2)
        f1, x1 = best_fit(ex, ["eta", "kappa", "a", "tau_r", "tau_c"], series, 32, 3)
        lr = 2 * (f0 - f1)
        out["3_joint_lr_kappa0"] = dict(summary=81.7, recomputed=round(lr, 2), nll_online=f0, nll_full=f1,
                                        full_theta={p: float(np.exp(v)) if p in LOGS else float(v) for p, v in zip(["eta", "kappa", "a", "tau_r", "tau_c"], x1)}, match=abs(lr - 81.7) < 1.0)
        # 4. 78%: recount and re-simulate
        mc = pd.read_csv(RESULTS / "benchmark2_mc_trials.csv")
        g = mc[(mc.design == "D1") & (mc.noise == "group") & (mc.generator == "M_OnlineRI")]
        frac = float((g.selected_bic == "M_OfflineOnly").mean())
        sigma = json.loads((RESULTS / "noise_calibration.json").read_text())["sigma_group"]
        n_new = 300
        sel = list(ex.map(_mc, [(r, sigma) for r in range(n_new)], chunksize=5))
        new = float(np.mean([s == "M_OfflineOnly" for s in sel]))
        se = float(np.sqrt(new * (1 - new) / n_new + frac * (1 - frac) / len(g)))
        out["4_bic_picks_offline_only"] = dict(summary=0.78, recount=round(frac, 3), n_recount=len(g), fresh_seeds=round(new, 3), n_fresh=n_new,
                                               difference_in_se=round((new - frac) / se, 2), match=abs(frac - 0.78) < 0.005 and abs(new - frac) < 2.5 * se)
    # 5. D4 power
    g = mc[(mc.design == "D4") & (mc.noise == "group")]
    thr = np.percentile(g.lr_kappa0[g.generator == "M_OnlineRI"], 95)
    pw = float((g.lr_kappa0[g.generator == "M_Full"] > thr).mean())
    out["5_power_D4_group"] = dict(summary=0.68, recomputed=round(pw, 3), threshold=round(float(thr), 3), match=abs(pw - 0.68) < 0.005)
    # 6. Das held-out
    cv = pd.read_csv(RESULTS / "benchmark3_participant_cv.csv")
    w = cv[(cv.dataset == "das_2025_exp1") & (cv.data == "all")].pivot(index="participant", columns="model", values="loglik")
    x = (w["M_Full"] - w["M_OfflineWithRI"]).to_numpy()
    bs = x[np.random.default_rng(12345).integers(0, len(x), (20000, len(x)))].sum(1)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    out["6_das_full_vs_offlineRI"] = dict(summary="+212 [+115, +325]", recomputed=f"{x.sum():+.0f} [{lo:+.0f}, {hi:+.0f}]",
                                          match=abs(x.sum() - 212.3) < 0.5 and abs(lo - 115) < 10 and abs(hi - 325) < 10)
    # 7. bounds
    ind = pd.read_csv(RESULTS / "benchmark3_individual_fits.csv")
    share = float((ind[ind.model == "M_Full"].at_bounds != "none").mean())
    out["7_individual_full_at_bound"] = dict(summary=0.97, recomputed=round(share, 3), match=abs(share - 0.97) < 0.005)
    save_json("task0_spot_check.json", out)
    return out


if __name__ == "__main__":
    for k, v in run().items():
        print(k, v)
