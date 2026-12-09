"""Benchmark 3: human data.

Three levels of analysis
  group       participant-averaged curves, Gupta & Rickard 2024 (fixed sequences per block),
              per condition and jointly (shared dynamics, own y_inf, y_0, beta per condition)
  individual  every Gupta & Rickard 2024 / 2022 participant separately
  pooled      all participants of a data set share the dynamics and keep their own y_inf, y_0,
              beta. Used where blocks have unequal sequence counts (2022, Das) and to obtain
              cluster-bootstrap intervals.

Held-out evaluation
  blocks      5 interleaved folds of training blocks; the states still run through held-out
              blocks (the schedule is known) but their y values are never seen. Block 1 is in
              every training fold: without it the starting level y_0 is a backward
              extrapolation and a handful of participants get errors of 1e2 to 1e5 s
  retention   fitted to training blocks only, predicts every block after the 300 s rest
  participants  (pooled) shared dynamics are fitted to 9/10 of the participants and scored on
              the rest. A likelihood ratio can only favour the larger nested model; this score
              can favour either

A participant's training data contain one break length, so kappa and tau_c lie on a ridge and
the 300 s forecast of offline models is an interval, not a number. The two ends are reported:
'ridge_min' (offline gain saturated at the trained break length, K(300) = K(D)) and
'ridge_max' (largest admissible kappa).
"""
from __future__ import annotations

import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls
from scipy.stats import kurtosis, skew, wilcoxon

from . import models as M
from .config import COUNTS, N_JOBS, RESULTS, SEED, save_json
from .human import group_mean, load, series
from .identifiability import profile

FIVE = list(M.MODELS.values())
GR = ("gupta_rickard_2024", "gupta_rickard_2022")
CONDS = ("S10", "S30", "M10", "M30")
N_FOLDS = 5
OFFLINE = {"M_Full", "M_OfflineOnly", "M_OfflineWithRI"}


# -------------------------------------------------------------------------------- helpers
def robust_fits(models, data, scale="time", seed=0, n_starts=12) -> dict[str, M.Fit]:
    """fit_all with automatic retries when fewer than 3 restarts agree."""
    return M.fit_all(models, data, scale, n_starts, seed, retry=True)


def offline_gain(th: dict, d: float) -> float:
    return th.get("kappa", 0.0) * (1 - np.exp(-d / th.get("tau_c", 1.0)))


def ridge_ends(f: M.Fit, d: float) -> dict[str, M.Fit]:
    """Equivalent solutions at the two ends of the single-break (kappa, tau_c) ridge."""
    K = min(offline_gain(f.theta, d), 0.998)
    kmax, (tlo, thi) = M.BOUNDS["kappa"][1], M.BOUNDS["tau_c"]
    tau_hi = thi if K <= kmax * (1 - np.exp(-d / thi)) else -d / np.log(1 - K / kmax)
    out = {}
    for tag, tau in (("ridge_min", tlo), ("ridge_max", max(tau_hi, tlo))):
        th = {**f.theta, "tau_c": tau, "kappa": min(K / (1 - np.exp(-d / tau)), kmax)}
        out[tag] = M.Fit(f.model, th, f.linear, f.sigma, f.nll, f.n, f.k, f.start_nlls, f.scale)
    return out


def score(y, p, sigma, w) -> dict[str, float]:
    r = (y - p)[w > 0]
    return dict(rmse=float(np.sqrt(np.mean(r**2))), bias=float(r.mean()),
                lpd=float(np.mean(-0.5 * np.log(2 * np.pi * sigma**2) - 0.5 * (r / sigma) ** 2)))


def phases(g: pd.DataFrame) -> tuple[set, set]:
    """Training blocks and scored test blocks."""
    return set(g.block[g.phase == "train"]), set(g.block[g.phase == "test"])


def holdout(data: M.Data, train: set, test: set, brk_len: float, scale="time", seed=0) -> list[dict]:
    """Blocked CV inside training and the training-only retention forecast."""
    isin = lambda s: np.isin(data.block, list(s))  # noqa: E731
    rows, blocks = [], np.array(sorted(train))
    sq = {m.name: [0.0, 0.0, 0.0, 0] for m in FIVE}
    for k in range(N_FOLDS):
        held = set(blocks[1:][k::N_FOLDS].tolist())
        tr, te = data.masked(isin(train - held)), data.masked(isin(held))
        if te.n == 0:
            continue
        for name, f in M.fit_all(FIVE, tr, scale, 8, seed + k).items():
            s = score(data.y, f.predict(data.brk), f.sigma, te.w)
            for i, v in enumerate((s["rmse"] ** 2 * te.n, s["bias"] * te.n, s["lpd"] * te.n, te.n)):
                sq[name][i] += v
    rows += [dict(split="blocks", model=n, rmse=np.sqrt(a / c), bias=e / c, lpd=b / c, n_test=c)
             for n, (a, e, b, c) in sq.items()]
    tr, te = data.masked(isin(train)), data.masked(isin(test))
    if te.n == 0:
        return rows
    for name, f in robust_fits(FIVE, tr, scale, seed).items():
        variants = ridge_ends(f, brk_len) if name in OFFLINE else {"": f}
        for tag, v in variants.items():
            rows.append(dict(split="retention", model=name + (f"|{tag}" if tag else ""), n_test=te.n,
                             **score(data.y, v.predict(data.brk), f.sigma, te.w)))
    last = np.isin(data.block, blocks[-2 if len(blocks) < 20 else -6:]) & (data.w > 0)
    if last.sum() > 2:        # reference forecast: no change after the rest: mean of the last ~30 training sequences
        rows.append(dict(split="retention", model="Persistence", n_test=te.n,
                         **score(data.y, np.full(len(data.y), data.y[last].mean()), data.y[last].std(ddof=1), te.w)))
    return rows


# ------------------------------------------------------------------ two-timescale RI rival
class TwoRI:
    """Control analysis: reactive inhibition with a fast and a slow recovery time.

    I = (1 - phi) I_fast + phi I_slow, both accruing linearly (one unit per sequence).
    Without offline learning (kappa = 0) the searched parameters are eta, tau_fast, tau_slow,
    phi: as many as M_FullLinRI (eta, kappa, tau_r, tau_c), with the same linear parameters.
    The two models therefore have equal size at every level of analysis and differ only in
    whether the slow process is recovery or consolidation. ``offline=True`` adds kappa and
    tau_c on top, testing whether offline learning is still needed.
    """
    LO = dict(eta=1e-3, tau_fast=1.0, tau_slow=30.0, phi=0.05, kappa=0.0, tau_c=1.0)
    HI = dict(eta=0.1, tau_fast=60.0, tau_slow=900.0, phi=0.95, kappa=0.5, tau_c=400.0)
    LOGS = ("eta", "tau_fast", "tau_slow", "tau_c")

    def __init__(self, offline: bool = False) -> None:
        self.names = ["eta", "tau_fast", "tau_slow", "phi"] + (["kappa", "tau_c"] if offline else [])
        self.name = "M_FullTwoRI" if offline else "M_OnlineTwoRI"
        B = {"eta": M.BOUNDS["eta"], "tau_fast": M.BOUNDS["tau_r"], "tau_slow": M.BOUNDS["tau_r"], "phi": (0.0, 1.0),
             "kappa": M.BOUNDS["kappa"], "tau_c": M.BOUNDS["tau_c"]}
        self.bounds = [tuple(np.log(B[q])) if q in self.LOGS else B[q] for q in self.names]

    def theta(self, x) -> dict[str, float]:
        return {q: float(np.exp(v)) if q in self.LOGS else float(v) for q, v in zip(self.names, x)}

    @staticmethod
    def basis(th: dict, brk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s1 = M._states(brk, th["eta"], th.get("kappa", 0.0), 1.0, th["tau_fast"], th.get("tau_c", 1.0), False, True)
        s2 = M._states(brk, th["eta"], 0.0, 1.0, th["tau_slow"], 1.0, False, True)
        return s1[:, 0].copy(), (1 - th["phi"]) * s1[:, 1] + th["phi"] * s2[:, 1]

    def solve(self, x, data) -> tuple[float, list]:
        th, rss, coef = self.theta(x), 0.0, []
        for d in data:
            U, I = self.basis(th, d.brk)
            c = M._linear_fit(U, I, d.y, d.w, 1.0, True, False)
            rss += float(np.sum(d.w * (d.y - c[0] - c[1] * U - c[2] * I) ** 2))
            coef.append(c)
        return rss, coef

    def fit(self, data, n_starts: int = 16, seed: int = 0, seeds=()) -> dict:
        data = [data] if isinstance(data, M.Data) else list(data)
        n, logw = sum(d.n for d in data), sum(float(np.log(d.w[d.w > 0]).sum()) for d in data)
        nll = lambda r: 0.5 * n * (np.log(2 * np.pi * r / n) + 1) - 0.5 * logw  # noqa: E731
        tr = lambda th: np.array([np.log(th[q]) if q in self.LOGS else th[q] for q in self.names])  # noqa: E731
        rng = np.random.default_rng(seed)
        lo, hi = tr(self.LO), tr(self.HI)
        x0 = [lo + (hi - lo) * rng.random(len(lo)) for _ in range(min(n_starts, COUNTS["max_starts"]))]
        x0 += [tr({"kappa": 0.01, "tau_c": 20.0, **t}) for t in seeds]
        rs = [minimize(lambda x: nll(self.solve(x, data)[0]), x, method="L-BFGS-B", bounds=self.bounds) for x in x0]
        best = min(rs, key=lambda r: r.fun)
        rss, coef = self.solve(best.x, data)
        red = int("kappa" in self.names and len(M.break_lengths(data)) == 1)
        k = len(self.names) + 1 + 3 * len(data) - red
        return dict(theta=self.theta(best.x), coef=coef, sigma=float(np.sqrt(rss / n)), nll=float(best.fun), n=n, k=k,
                    bic=2 * best.fun + k * np.log(n), aic=2 * best.fun + 2 * k, n_starts=len(x0),
                    n_agree=int(sum(r.fun <= best.fun + 1e-3 for r in rs)))

    def predict(self, f: dict, brk: np.ndarray, j: int = 0) -> np.ndarray:
        U, I = self.basis(f["theta"], np.ascontiguousarray(brk, float))
        c = f["coef"][j]
        return c[0] + c[1] * U + c[2] * I


ONLINE2, FULL2 = TwoRI(False), TwoRI(True)


def two_ri_fits(data, n_starts: int, seed: int = 0, seeds=()) -> dict[str, dict]:
    """Both two-timescale models; the larger is seeded with the nested optimum."""
    f1 = ONLINE2.fit(data, n_starts, seed, seeds)
    f2 = FULL2.fit(data, n_starts, seed, [f1["theta"], *seeds])
    return {ONLINE2.name: f1, FULL2.name: f2}


def two_ri_row(f: dict) -> dict:
    th = f["theta"]
    return dict(n=f["n"], k=f["k"], nll=f["nll"], aic=f["aic"], bic=f["bic"], sigma=f["sigma"], n_agree=f["n_agree"], n_starts=f["n_starts"],
                at_bounds=";".join(q for q, v in th.items() if (q == "phi" and not 0.001 < v < 0.999) or (q == "kappa" and not 1e-6 < v < 0.99)
                                   or (q.startswith("tau") and not 0.505 < v < 990)) or "none",
                eta=th["eta"], kappa=th.get("kappa", "not_in_model"), a="not_in_model", tau_c=th.get("tau_c", "not_in_model"),
                tau_r=f"{min(th['tau_fast'], th['tau_slow']):.1f}/{max(th['tau_fast'], th['tau_slow']):.1f}", phi_slow=th["phi"])


# -------------------------------------------------------------------------- jobs (parallel)
def at_bounds(theta: dict) -> list[str]:
    out = []
    for p, v in theta.items():
        if p in M.BOUNDS:
            lo, hi = M.BOUNDS[p]
            if v <= lo * 1.01 + 1e-9 or v >= hi * 0.99 or (p == "eta" and v < 1e-5):
                out.append(p)
    return out


def _individual_job(a: tuple) -> tuple[list, list, list]:
    ds, cond, pid, g, seed = a
    d, (train, test) = series(g), phases(g)
    d = d.masked(np.isin(d.block, list(train | test)))
    key = dict(dataset=ds, condition=cond, participant=pid)
    fits = robust_fits(FIVE, d, seed=seed)
    rows = [dict(**key, model=n, n=f.n, k=f.k, nll=f.nll, aic=f.aic, bic=f.bic, sigma=f.sigma, n_agree=f.n_agree,
                 n_starts=len(f.start_nlls), at_bounds=";".join(at_bounds(f.theta)) or "none",
                 **{p: f.theta.get(p, "not_in_model") for p in (*M.DYN, "alpha", "y_inf", "y_0", "beta")})
            for n, f in fits.items()]
    hold = [dict(**key, **r) for r in holdout(d, train, test, float(cond[1:]), seed=seed)]
    res = []
    for sc in ("time", "logtime", "rate"):      # residual checks for the three y scales
        ds_ = series(g, sc)
        f = M.fit(M.M_FULL, ds_, sc, 8, seed)
        m = ds_.w > 0
        r, p = (ds_.y - f.predict(ds_.brk))[m], f.predict(ds_.brk)[m]
        res.append(dict(**key, scale=sc, skew=skew(r), excess_kurtosis=kurtosis(r),
                        abs_resid_vs_fit_r=np.corrcoef(np.abs(r), p)[0, 1] if p.std() > 0 else 0.0,
                        lag1_autocorr=np.corrcoef(r[:-1], r[1:])[0, 1]))
    return rows, hold, res


def weighted_series(d: pd.DataFrame, iters: int = 2) -> list[M.Data]:
    """Series with per-participant precision weights, estimated once from M_Full residuals.

    The same weights are used for all models, so likelihoods are comparable.
    """
    S = [series(g) for _, g in d.groupby(["condition", "participant"], sort=True)]
    for _ in range(iters):
        f = M.fit(M.M_FULL, S, n_starts=6, seed=0, n_screen=40)
        v = np.array([np.sum((s.y - f.predict(s.brk, j))[s.w > 0] ** 2) / max(s.n - 3, 1) for j, s in enumerate(S)])
        v = np.maximum(v, 0.25 * np.median(v))
        S = [M.Data(s.brk, s.y, (s.w > 0) * np.median(v) / v[j], s.block, s.label) for j, s in enumerate(S)]
    return S


def _summ(f: M.Fit) -> dict:
    return {**{p: f.theta.get(p, 0.0) for p in ("eta", "kappa", "tau_r", "tau_c", "a")},
            **{f"K{d}": offline_gain(f.theta, d) for d in (10, 30, 300)}}


def _boot_group(a: tuple) -> dict:
    """Cluster bootstrap: resample participants within condition, refit the joint group model."""
    d, rep = a
    rng, S = np.random.default_rng([SEED, rep]), []
    for c in CONDS:
        g = d[d.condition == c]
        ids = g.participant.unique()
        S.append(group_mean(g, weights=pd.Series(np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)), index=ids)))
    f = M.fit_all([M.M_ONLINE_RI, M.M_OFFLINE_RI, M.M_FULL, M.M_ONLINE_LIN, M.M_FULL_LIN], S, n_starts=8, seed=rep)
    t = two_ri_fits(S, 5, rep)
    return dict(rep=rep, lr_kappa0=2 * (f["M_OnlineRI"].nll - f["M_Full"].nll),
                dbic_online_minus_full=f["M_OnlineRI"].bic - f["M_Full"].bic,
                dbic_offlineRI_minus_full=f["M_OfflineWithRI"].bic - f["M_Full"].bic,
                dbic_twoRI_minus_full=t["M_OnlineTwoRI"]["bic"] - f["M_Full"].bic,
                dbic_twoRI_minus_fulllin=t["M_OnlineTwoRI"]["bic"] - f["M_FullLinRI"].bic,
                lr_kappa0_given_twoRI=2 * (t["M_OnlineTwoRI"]["nll"] - t["M_FullTwoRI"]["nll"]),
                dbic_twoRI_minus_fulltwoRI=t["M_OnlineTwoRI"]["bic"] - t["M_FullTwoRI"]["bic"],
                **{f"K{q}_given_twoRI": offline_gain(t["M_FullTwoRI"]["theta"], q) for q in (10, 30, 300)},
                **_summ(f["M_Full"]))


def _boot_pooled(a: tuple) -> dict:
    name, S, strata, rep, th0, t0 = a
    rng = np.random.default_rng([SEED, rep])
    idx = np.concatenate([rng.choice(np.flatnonzero(strata == c), (strata == c).sum()) for c in np.unique(strata)])
    B = [S[i] for i in idx]
    f1 = M.fit(M.M_ONLINE_RI, B, n_starts=4, seed=rep, seeds=[th0], n_screen=20)
    f2 = M.fit(M.M_FULL, B, n_starts=5, seed=rep, seeds=[th0, f1.theta], n_screen=20)
    fl = M.fit(M.M_FULL_LIN, B, n_starts=4, seed=rep, seeds=[f2.theta], n_screen=20)
    t = two_ri_fits(B, 1, rep, [t0])
    return dict(dataset=name, rep=rep, lr_kappa0=2 * (f1.nll - f2.nll), dbic_online_minus_full=f1.bic - f2.bic, **_summ(f2),
                dbic_twoRI_minus_fulllin=t["M_OnlineTwoRI"]["bic"] - fl.bic,
                lr_kappa0_given_twoRI=2 * (t["M_OnlineTwoRI"]["nll"] - t["M_FullTwoRI"]["nll"]),
                **{f"K{q}_given_twoRI": offline_gain(t["M_FullTwoRI"]["theta"], q) for q in (10, 30, 300)})


CV_MODELS = [M.M_ONLINE_RI, M.M_OFFLINE_RI, M.M_FULL, M.M_ONLINE_LIN, M.M_FULL_LIN]     # equal linear terms (y_inf, y_0, beta)
CV_PAIRS = (("M_Full", "M_OnlineRI"), ("M_FullLinRI", "M_OnlineLinRI"), ("M_FullTwoRI", "M_OnlineTwoRI"), ("M_OnlineTwoRI", "M_FullLinRI"),
            ("M_Full", "M_OfflineWithRI"))


def _participant_cv_job(a: tuple) -> list[dict]:
    """Fit shared dynamics without fold k; score fold k with its own y_inf, y_0, beta, sigma."""
    ds, phase, k, S, fold, strata = a
    tr, te = [s for s, f in zip(S, fold) if f != k], np.flatnonzero(fold == k)
    out = []
    ll = lambda rss, n: float(-0.5 * n * np.log(rss / n))  # noqa: E731
    fits = M.fit_all(CV_MODELS, tr, n_starts=6, seed=k)
    two = two_ri_fits(tr, 4, k)
    for j in te:
        s = M.Data(S[j].brk, S[j].y, (S[j].w > 0).astype(float), S[j].block, S[j].label)
        key = dict(dataset=ds, data=phase, fold=k, condition=strata[j], participant=s.label, n=s.n)
        for m in CV_MODELS:
            obj = M.Objective(m, [s])
            x = np.array([M._to_x(q, fits[m.name].theta[q]) for q in obj.names])
            out.append(dict(**key, model=m.name, loglik=ll(obj.rss(x)[0], s.n)))
        for t in (ONLINE2, FULL2):
            x = np.array([np.log(two[t.name]["theta"][q]) if q in t.LOGS else two[t.name]["theta"][q] for q in t.names])
            out.append(dict(**key, model=t.name, loglik=ll(t.solve(x, [s])[0], s.n)))
    return out


def participant_cv(ex: ProcessPoolExecutor, sets: dict, n_folds: int = COUNTS["cv_folds"]) -> None:
    jobs = []
    for (ds, phase), (S, strata) in sets.items():
        fold, rng = np.empty(len(S), int), np.random.default_rng(SEED)
        for c in np.unique(strata):
            i = rng.permutation(np.flatnonzero(strata == c))
            fold[i] = np.arange(len(i)) % n_folds
        jobs += [(ds, phase, k, S, fold, strata) for k in range(n_folds)]
    cv = pd.DataFrame(list(itertools.chain(*ex.map(_participant_cv_job, jobs))))
    cv.to_csv(RESULTS / "benchmark3_participant_cv.csv", index=False)
    rows, rng = [], np.random.default_rng(SEED)
    for (ds, phase), g in cv.groupby(["dataset", "data"], sort=False):
        w = g.pivot(index="participant", columns="model", values="loglik")
        for a, b in CV_PAIRS:
            x = (w[a] - w[b]).to_numpy()
            bs = x[rng.integers(0, len(x), (5000, len(x)))].sum(1)
            rows.append(dict(dataset=ds, data=phase, model_a=a, model_b=b, n=len(x), sum_dll=x.sum(), dll_lo=np.quantile(bs, .025), dll_hi=np.quantile(bs, .975),
                             median_dll=np.median(x), frac_a_better=(x > 0).mean(), p=wilcoxon(x).pvalue if (x != 0).any() else 1.0))
    for r, q in zip(rows, holm(np.array([r["p"] for r in rows]))):
        r["p_holm"] = q
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "benchmark3_participant_cv_summary.csv", index=False)
    print(out.round(3).to_string(), flush=True)


def _profile_job(a: tuple) -> tuple[str, dict]:
    label, data, grid, starts = a
    return label, profile(data, "kappa", grid, n_starts=starts)


# ----------------------------------------------------------------------------- group level
def group_level(ex: ProcessPoolExecutor, n_boot: int) -> None:
    d = load("gupta_rickard_2024")
    models, rows, hold, curves = FIVE + list(M.VARIANTS.values()), [], [], {}
    sets = {("time", False): d, ("logtime", False): d, ("rate", False): d, ("time", True): load("gupta_rickard_2024", True)}
    for (scale, first), dd in sets.items():
        D = {c: group_mean(dd[dd.condition == c], scale) for c in CONDS}
        for c, data in [*D.items(), ("joint", list(D.values()))]:
            fits = robust_fits(models, data, scale, seed=1, n_starts=16)
            for n, f in fits.items():
                rows.append(dict(scale=scale, first_seq_scored=first, condition=c, model=n, n=f.n, k=f.k, nll=f.nll,
                                 aic=f.aic, bic=f.bic, sigma=f.sigma, n_agree=f.n_agree, n_starts=len(f.start_nlls),
                                 at_bounds=";".join(at_bounds(f.theta)) or "none",
                                 **{p: f.theta.get(p, "not_in_model") for p in M.DYN}))
            if scale == "time":
                two = two_ri_fits(data, 24, 1)
                rows += [dict(scale=scale, first_seq_scored=first, condition=c, model=n, **two_ri_row(t)) for n, t in two.items()]
                if not first and c != "joint":
                    curves[c] = dict(block=data.block, y=data.y, w=data.w, brk=data.brk,
                                     **{n: fits[n].predict(data.brk) for n in M.MODELS},
                                     M_OnlineTwoRI=ONLINE2.predict(two["M_OnlineTwoRI"], data.brk))
            if scale == "time" and c != "joint":
                tr, te = phases(dd[dd.condition == c])
                hh = holdout(data, tr, te, float(c[1:]))
                f = ONLINE2.fit(data.masked(np.isin(data.block, list(tr))), 24, 1)
                m = data.masked(np.isin(data.block, list(te)))
                hh.append(dict(split="retention", model=ONLINE2.name, n_test=m.n,
                               **score(data.y, ONLINE2.predict(f, data.brk), f["sigma"], m.w)))
                hold += [dict(condition=c, first_seq_scored=first, **r) for r in hh]
            elif scale == "time":    # joint training-only forecast: 10 s and 30 s groups break the ridge
                P = [phases(dd[dd.condition == q]) for q in CONDS]
                T = [s.masked(np.isin(s.block, list(p[0]))) for s, p in zip(data, P)]
                jf = robust_fits(FIVE, T, seed=2, n_starts=16)
                tw = ONLINE2.fit(T, 24, 1)
                for j, q in enumerate(CONDS):
                    m = data[j].masked(np.isin(data[j].block, list(P[j][1])))
                    for n, f in jf.items():
                        hold.append(dict(condition=q, first_seq_scored=first, split="retention_joint", model=n, n_test=m.n,
                                         **score(data[j].y, f.predict(data[j].brk, j), f.sigma, m.w)))
                    hold.append(dict(condition=q, first_seq_scored=first, split="retention_joint", model=ONLINE2.name, n_test=m.n,
                                     **score(data[j].y, ONLINE2.predict(tw, data[j].brk, j), tw["sigma"], m.w)))
    df = pd.DataFrame(rows)
    key = ["scale", "first_seq_scored", "condition"]
    best = df[df.model.isin(M.MODELS)].groupby(key).bic.min().rename("best5").reset_index()
    df["delta_bic_vs_best_of_5"] = df.bic - df[key].merge(best, on=key, how="left").best5.to_numpy()
    df["phi_slow"] = df.phi_slow.astype(object).where(df.phi_slow.notna(), "not_in_model")
    df.to_csv(RESULTS / "benchmark3_group_fits.csv", index=False)
    pd.DataFrame(hold).to_csv(RESULTS / "benchmark3_group_holdout.csv", index=False)
    save_json("benchmark3_group_curves.json", curves)
    print(df[(df.scale == "time") & ~df.first_seq_scored].pivot(index="model", columns="condition", values="delta_bic_vs_best_of_5").round(1), flush=True)

    grid = np.unique(np.r_[0, 0.01, 0.02, 0.04, 0.06, 0.08, np.linspace(0.1, 0.5, 17), np.linspace(0.55, 0.999, 10)])
    D = {c: group_mean(d[d.condition == c]) for c in CONDS}
    tr = {c: D[c].masked(np.isin(D[c].block, list(phases(d[d.condition == c])[0]))) for c in CONDS}
    jobs = [(c, D[c], grid, 10) for c in CONDS] + [("joint", list(D.values()), grid, 10)]
    jobs += [(f"{c}_train_only", tr[c], grid, 10) for c in CONDS] + [("joint_train_only", list(tr.values()), grid, 10)]
    prof = dict(ex.map(_profile_job, jobs))
    boot = pd.DataFrame(list(ex.map(_boot_group, [(d[["dataset", "condition", "participant", "block", "pos", "y", "use"]], r) for r in range(n_boot)], chunksize=2)))
    boot.to_csv(RESULTS / "benchmark3_group_bootstrap.csv", index=False)
    save_json("benchmark3_group_profiles.json", prof)
    for k, v in prof.items():
        print(f"profile {k:18s} MLE {v['mle']:.3f} CI [{v['ci_lo']:.3f}, {v['ci_hi']:.3f}] LR(0)={v['lr'][0]:.1f}")
    print(boot.describe(percentiles=[.025, .5, .975]).round(3).to_string(), flush=True)


# ------------------------------------------------------------------------ individual level
def holm(p: np.ndarray) -> np.ndarray:
    o, m, out, run = np.argsort(p), len(p), np.empty(len(p)), 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        out[i] = min(run, 1.0)
    return out


def paired_tests(tab: pd.DataFrame, metric: str, models: list[str], dataset: str) -> list[dict]:
    """All pairwise Wilcoxon signed-rank tests, Holm-corrected within the family."""
    w = tab.pivot(index="participant", columns="model", values=metric)
    rows = []
    for a, b in itertools.combinations(models, 2):
        x = (w[a] - w[b]).dropna()
        p = wilcoxon(x).pvalue if (x != 0).any() else 1.0
        rows.append(dict(dataset=dataset, metric=metric, model_a=a, model_b=b, n=len(x), median_a_minus_b=x.median(),
                         mean_a_minus_b=x.mean(), frac_a_lower=(x < 0).mean(), p=p))
    for r, q in zip(rows, holm(np.array([r["p"] for r in rows]))):
        r["p_holm"] = q
    return rows


def individual_level(ex: ProcessPoolExecutor) -> None:
    jobs = []
    for ds in GR:
        d = load(ds)
        keep = d.groupby("condition").participant.unique().map(lambda p: set(p[:COUNTS["individuals_per_cell"]]))
        jobs += [(ds, c, p, g, i) for i, ((c, p), g) in enumerate(d.groupby(["condition", "participant"])) if p in keep[c]]
    out = list(ex.map(_individual_job, jobs, chunksize=2))
    fits, hold, res = (pd.DataFrame(list(itertools.chain(*x))) for x in zip(*out))
    fits["delta_bic"] = fits.bic - fits.groupby(["dataset", "participant"]).bic.transform("min")
    fits.to_csv(RESULTS / "benchmark3_individual_fits.csv", index=False)
    hold.to_csv(RESULTS / "benchmark3_individual_holdout.csv", index=False)
    res.groupby(["dataset", "scale"])[["skew", "excess_kurtosis", "abs_resid_vs_fit_r", "lag1_autocorr"]].median().reset_index().to_csv(
        RESULTS / "benchmark3_residual_checks.csv", index=False)
    tests, names = [], list(M.MODELS)
    for ds in GR:
        f, h = fits[fits.dataset == ds], hold[hold.dataset == ds]
        tests += paired_tests(f, "bic", names, ds) + paired_tests(f, "aic", names, ds)
        ret = ["M_Full|ridge_min", "M_OnlineRI", "M_OfflineOnly|ridge_min", "M_OfflineWithRI|ridge_min", "M_Descriptive", "Persistence"]
        for split, ms in (("blocks", names), ("retention", ret)):
            for metric in ("rmse", "lpd"):
                t = paired_tests(h[h.split == split], metric, ms, ds)
                tests += [{**r, "metric": f"{split}_{metric}"} for r in t]
    pd.DataFrame(tests).to_csv(RESULTS / "benchmark3_paired_tests.csv", index=False)
    s = fits.groupby(["dataset", "model"]).agg(mean_bic=("bic", "mean"), mean_delta_bic=("delta_bic", "mean"), median_delta_bic=("delta_bic", "median"), mean_aic=("aic", "mean"),
                                               frac_best=("delta_bic", lambda x: (x == 0).mean()), min_agree=("n_agree", "min"), frac_agree3=("n_agree", lambda x: (x >= 3).mean()),
                                               frac_at_bounds=("at_bounds", lambda x: (x != "none").mean())).reset_index()
    s.to_csv(RESULTS / "benchmark3_individual_summary.csv", index=False)
    h = hold.groupby(["dataset", "split", "model"]).agg(median_rmse=("rmse", "median"), mean_rmse=("rmse", "mean"), median_bias=("bias", "median"),
                                                       median_lpd=("lpd", "median"), n=("rmse", "size"),
                                                       n_unstable_rmse_over_2s=("rmse", lambda x: int((x > 2).sum()))).reset_index()
    h.to_csv(RESULTS / "benchmark3_individual_holdout_summary.csv", index=False)
    print(s.round(3).to_string(), "\n", h.round(3).to_string(), flush=True)


# ---------------------------------------------------------------------------- pooled level
def pooled_level(ex: ProcessPoolExecutor, n_boot: int) -> None:
    rows, boots, sets = [], [], {}
    grid = np.unique(np.r_[0, 0.02, 0.05, np.linspace(0.1, 0.5, 9), np.linspace(0.6, 0.999, 5)])
    pj = []
    for ds in (*GR, "das_2025_exp1"):
        d = load(ds)
        S = weighted_series(d)
        strata = np.array([c for (c, _), _ in d.groupby(["condition", "participant"], sort=True)])
        fits = robust_fits(FIVE + [M.M_FULL_LIN, M.M_ONLINE_LIN], S, seed=3, n_starts=8)
        two = two_ri_fits(S, 6, 3)
        for n, f in fits.items():
            rows.append(dict(dataset=ds, model=n, participants=len(S), n=f.n, k=f.k, nll=f.nll, aic=f.aic, bic=f.bic, sigma=f.sigma, n_agree=f.n_agree, n_starts=len(f.start_nlls),
                             at_bounds=";".join(at_bounds(f.theta)) or "none", **{p: f.theta.get(p, "not_in_model") for p in M.DYN},
                             **{f"K{x}": offline_gain(f.theta, x) for x in (10, 30, 300)}))
        rows += [dict(dataset=ds, model=n, participants=len(S), **two_ri_row(t), **{f"K{x}": offline_gain(t["theta"], x) for x in (10, 30, 300)})
                 for n, t in two.items()]
        pj.append((ds, S, grid, 3))
        train = [phases(g)[0] for _, g in d.groupby(["condition", "participant"], sort=True)]
        sets[(ds, "all")] = (S, strata)
        sets[(ds, "training_only")] = ([s.masked(np.isin(s.block, list(t))) for s, t in zip(S, train)], strata)
        boots += [(ds, S, strata, r, fits["M_Full"].theta, two["M_OnlineTwoRI"]["theta"]) for r in range(n_boot)]
        bics = {**{n: f.bic for n, f in fits.items()}, **{n: t["bic"] for n, t in two.items()}}
        print("pooled", ds, {n: round(float(v - min(bics.values())), 1) for n, v in bics.items()}, flush=True)
        print("   ", {k: round(v, 4) for k, v in fits["M_Full"].theta.items()}, {n: {k: round(v, 3) for k, v in t["theta"].items()} for n, t in two.items()}, flush=True)
    df = pd.DataFrame(rows)
    df["phi_slow"] = df.phi_slow.astype(object).where(df.phi_slow.notna(), "not_in_model")
    df.to_csv(RESULTS / "benchmark3_pooled_fits.csv", index=False)
    save_json("benchmark3_pooled_profiles.json", dict(ex.map(_profile_job, pj)))
    b = pd.DataFrame(list(ex.map(_boot_pooled, boots, chunksize=1)))
    b.to_csv(RESULTS / "benchmark3_pooled_bootstrap.csv", index=False)
    print(b.groupby("dataset")[["kappa", "K10", "K30", "K300", "eta", "tau_r", "lr_kappa0", "dbic_online_minus_full", "dbic_twoRI_minus_fulllin",
                                  "lr_kappa0_given_twoRI", "K10_given_twoRI", "K300_given_twoRI"]].quantile([.025, .5, .975]).round(3).to_string(), flush=True)
    participant_cv(ex, sets)


def run(n_boot_group: int = COUNTS["boot_group"], n_boot_pooled: int = COUNTS["boot_pooled"]) -> None:
    with ProcessPoolExecutor(N_JOBS) as ex:
        group_level(ex, n_boot_group)
        individual_level(ex)
        pooled_level(ex, n_boot_pooled)


if __name__ == "__main__":
    run()
