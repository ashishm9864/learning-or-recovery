"""Benchmark 2: Fisher information, profile likelihoods, optimal break schedules, recovery.

Analytical results (checked numerically below and in tests/)
------------------------------------------------------------
Write U = 1 - S. The dynamics solve to

    U_k = (1 - eta)^{k} * prod_{breaks b before k} [1 - kappa (1 - e^{-D_b / tau_c})].

P1 (structural). If every break lasts D, (kappa, tau_c) enter only through
   K(D) = kappa (1 - e^{-D/tau_c}). The Jacobian columns of kappa and tau_c are parallel, the
   8-parameter Fisher matrix has rank <= 7 for any number of blocks, sequences or
   participants, and kappa has no finite-variance unbiased estimator. Only the interval
   kappa in [K(D), 1] is identified.
P2 (necessary condition). Two distinct break durations are necessary for rank 8.
P3 (practical). Even K(D) is weakly identified: across blocks of n sequences skill decays by
   (1-eta)^n (1-K), so block-to-block improvement fixes only n log(1-eta) + log(1-K). Splitting
   it into eta and K relies on the change of the within-block slope over blocks, the same place
   where reactive inhibition acts.

P4 (slow-consolidation ridge). For D << tau_c, K(D) ~ (kappa/tau_c) D. Raising kappa and tau_c
   together therefore changes predictions little even when break lengths vary. The local
   (Fisher) analysis does not see this ridge, so the designs are also compared globally, by the
   expected likelihood ratio between the truth and the best-fitting alternative with kappa = 0
   or with large kappa, and by Monte Carlo recovery.

D-optimal rankings do not depend on the parameterisation; condition numbers do, and are given
for log-scaled dynamic parameters.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize

from . import models as M
from .config import (COUNTS, N_JOBS, RESULTS, SEED, TRUTH_FULL, TRUTH_OFFLINE, TRUTH_ONLINE, draw_truth,
                     noise, save_json)

PARAMS = ("y_inf", "y_0", "eta", "kappa", "a", "beta", "tau_r", "tau_c")
LOGP = ("eta", "a", "tau_r", "tau_c")
IK = PARAMS.index("kappa")
#: Prior SDs on the scaled parameters, for the regularised (Bayesian) Cramer-Rao bound.
PRIOR_SD = np.array([0.5, 0.5, 1.0, 0.289, 1.0, 0.5, 1.0, 1.0])
RANK_TOL = 1e-9
D_MIN, D_MAX, BUDGET, N_BLOCKS, N_SEQ = 2.0, 180.0, 300.0, 12, 10

DESIGNS: dict[str, list[float]] = {
    "D1": [10.0] * 11,
    "D1b": [BUDGET / 11] * 11,
    "D2": [10.0, 30.0] * 5 + [300.0],
    "D3": ([5.0, 15.0, 45.0, 90.0] * 3)[:10] + [300.0],
}
LABELS = {
    "D1": "fixed 10 s", "D1b": "fixed 27.3 s (same rest as D4)", "D2": "10/30 s + 300 s test",
    "D3": "5/15/45/90 s + 300 s test", "D4": "optimised (compound), rest <= 300 s",
    "D4d": "optimised (D-optimal), rest <= 300 s", "D4k": "optimised (kappa-optimal), rest <= 300 s",
    "D4r": "optimised robustly over a prior, rest <= 300 s",
    "D4t": "optimised, rest <= 200 s + 300 s test (same rest as D2)",
    "D5": "optimised against kappa = 0 (T-optimal), rest <= 300 s",
}
MC_DESIGNS = ("D1", "D2", "D3", "D4", "D5")


def breaks(rests: list[float] | np.ndarray) -> np.ndarray:
    return M.make_breaks([N_SEQ] * N_BLOCKS, rests)


def jacobian(th: dict[str, float], brk: np.ndarray, scaled: bool = False) -> np.ndarray:
    """Exact d y_hat / d theta for M_Full from the forward sensitivities.

    ``scaled`` differentiates with respect to the logarithm of eta, a, tau_r and tau_c.
    """
    st = M._states(np.ascontiguousarray(brk, float), *[th[p] for p in M.DYN], False, False)
    A, b = th["y_0"] - th["y_inf"], th["beta"]
    J = np.column_stack([1 - st[:, 0], st[:, 0], A * st[:, 2], A * st[:, 3], b * st[:, 5],
                         st[:, 1], b * st[:, 6], A * st[:, 4]])
    if scaled:
        J = J * np.array([th[p] if p in LOGP else 1.0 for p in PARAMS])
    return J


def fim_metrics(th: dict[str, float], brk: np.ndarray, sigma: float) -> dict:
    """Rank, conditioning, log det and Cramer-Rao bounds from the SVD of J / sigma."""
    J = jacobian(th, brk, scaled=True) / sigma
    s, Vt = np.linalg.svd(J, full_matrices=False)[1:]
    rank = int((s > RANK_TOL * s[0]).sum())
    full = rank == len(PARAMS)
    prior = np.linalg.inv(J.T @ J + np.diag(PRIOR_SD**-2.0))
    K = th["kappa"] * (1 - np.exp(-10 / th["tau_c"]))
    gK = np.zeros(8)                        # gradient of K(10 s) in scaled parameters
    e10 = np.exp(-10 / th["tau_c"])
    gK[IK], gK[7] = 1 - e10, -th["kappa"] * e10 * 10 / th["tau_c"]
    keep = s > RANK_TOL * s[0]
    varK = float((((Vt @ gK)[keep]) / s[keep]) ** 2 @ np.ones(keep.sum()))
    null = float(np.linalg.norm(gK - Vt[keep].T @ (Vt[keep] @ gK)) / np.linalg.norm(gK))
    crb = (Vt.T / s**2) @ Vt if full else None
    out = dict(rank=rank, n_params=len(PARAMS),
               condition_number=float((s[0] / s[-1]) ** 2) if full else "singular",
               log10_min_over_max_singular=float(np.log10(max(s[-1], 1e-300) / s[0])),
               log_det=float(2 * np.log(s).sum()) if full else "singular",
               se_kappa=float(np.sqrt(crb[IK, IK])) if full else "unbounded",
               se_log_tau_r=float(np.sqrt(crb[6, 6])) if full else "see regularised",
               corr_kappa_tau_r=float(crb[IK, 6] / np.sqrt(crb[IK, IK] * crb[6, 6])) if full else "undefined",
               se_kappa_regularised=float(np.sqrt(prior[IK, IK])),
               se_log_tau_r_regularised=float(np.sqrt(prior[6, 6])),
               K10=float(K), K10_estimable=bool(null < 1e-6), se_K10=float(np.sqrt(varK)),
               total_rest_s=float(brk.sum()), n_sequences=int(len(brk)))
    return out


# --------------------------------------------------------------------------------------
# Optimal design
# --------------------------------------------------------------------------------------
def repair(d: np.ndarray, budget: float) -> np.ndarray:
    """Map any vector to a feasible schedule: bounds and total rest <= budget."""
    e = np.clip(d, D_MIN, D_MAX) - D_MIN
    cap = budget - D_MIN * len(d)
    return D_MIN + e * min(1.0, cap / max(e.sum(), 1e-12))


def _log_crit(th: dict, rests: np.ndarray, sigma: float) -> tuple[float, float]:
    """(log det F / p, -log Var kappa). Heavily penalised if numerically singular."""
    J = jacobian(th, breaks(rests), scaled=True) / sigma
    s, Vt = np.linalg.svd(J, full_matrices=False)[1:]
    s = np.maximum(s, 1e-12 * s[0])
    return float(2 * np.log(s).sum() / 8), float(-np.log(((Vt[:, IK] / s) ** 2).sum()))


def design_loss(rests: np.ndarray, kind: str, thetas: list[dict], sigma: float) -> float:
    """Negative criterion averaged over ``thetas`` (one = locally optimal design).

    'compound' gives equal weight to the per-parameter log det and -log Var(kappa).
    """
    c = np.mean([_log_crit(t, rests, sigma) for t in thetas], axis=0)
    return -float({"d": c[0], "kappa": c[1], "compound": 0.5 * (c[0] + c[1])}[kind])


def optimise_design(kind: str, thetas: list[dict], sigma: float, budget: float = BUDGET,
                    test: float | None = None, seed: int = SEED, maxiter: int = COUNTS["design_maxiter"],
                    n_polish: int = 6) -> dict:
    """Differential evolution on repaired schedules, then multi-start SLSQP polishing."""
    n = N_BLOCKS - 1 - (test is not None)
    tail = [] if test is None else [test]
    full = lambda d: np.r_[repair(np.asarray(d), budget), tail]  # noqa: E731
    f = lambda d: design_loss(full(d), kind, thetas, sigma)      # noqa: E731
    de = differential_evolution(f, [(D_MIN, D_MAX)] * n, seed=seed, maxiter=maxiter, popsize=10,
                                tol=1e-9, polish=False, init="sobol")
    rng, cand = np.random.default_rng(seed), [repair(de.x, budget)]
    cand += [repair(D_MIN + rng.exponential(budget / n, n) * rng.integers(0, 2, n) * 2, budget)
             for _ in range(n_polish - 1)]
    best, vals = None, []
    for x0 in cand:
        r = minimize(lambda d: design_loss(np.r_[np.clip(d, D_MIN, D_MAX), tail], kind, thetas, sigma),
                     x0, method="SLSQP", bounds=[(D_MIN, D_MAX)] * n,
                     constraints=dict(type="ineq", fun=lambda d: budget - d.sum()),
                     options=dict(maxiter=300, ftol=1e-10))
        x = repair(r.x, budget)
        v = f(x)
        vals.append(v)
        if best is None or v < best[0]:
            best = (v, x)
    return dict(rests=np.r_[best[1], tail].tolist(), criterion=-best[0],
                de_criterion=-float(de.fun), polish_criteria=[-v for v in vals])


def expected_lr(rests, sigma: float, kappa: float | None = None, n_starts: int = 12,
                truth: dict = TRUTH_FULL) -> float:
    """RSS/sigma^2 between the truth and its closest rival: E[LR] with noise known.

    ``kappa`` None: the rival is M_OnlineRI (kappa = 0). Otherwise M_Full at that kappa.
    """
    brk = breaks(rests)
    d = M.Data(brk, M.predict(M.M_FULL, truth, brk))
    if kappa is None:
        f = M.fit(M.M_ONLINE_RI, d, n_starts=n_starts, seed=1, seeds=[truth], n_screen=60)
    else:
        f = M.fit(M.M_FULL, d, n_starts=n_starts, seed=1, fixed=dict(kappa=kappa), seeds=[truth], n_screen=100)
    return f.n * f.sigma**2 / sigma**2


def _t_search(a: tuple) -> tuple[float, float, list]:
    """One differential-evolution run plus simplex polish; returns checked criterion values."""
    starts, sigma, budget, seed = a
    f = lambda d: -expected_lr(repair(np.asarray(d), budget), sigma, n_starts=6)  # noqa: E731
    rng, n = np.random.default_rng(seed), N_BLOCKS - 1
    pop = np.vstack([np.array(starts)] + [repair(D_MIN + rng.exponential(27, n) * rng.integers(0, 2, n) * 2, budget)
                                         for _ in range(60 - len(starts))])
    r = differential_evolution(f, [(D_MIN, D_MAX)] * n, init=pop, maxiter=COUNTS["design_maxiter"], seed=seed, polish=False, tol=1e-8)
    x, v = r.x, r.fun
    for _ in range(3):
        q = minimize(f, x, method="Nelder-Mead", options=dict(maxfev=1500, xatol=1e-2, fatol=1e-5, adaptive=True))
        if q.fun >= v - 1e-4:
            break
        x, v = q.x, q.fun
    x = repair(np.asarray(x), budget)
    return expected_lr(x, sigma, n_starts=40), -float(r.fun), x.tolist()


def optimise_t(ex, starts: list, sigma: float, budget: float = BUDGET, n_runs: int = COUNTS["t_runs"]) -> dict:
    """T-optimal schedule: maximise the expected LR against the best-fitting M_OnlineRI.

    The surface has many local optima and an inner fit that fails looks like a good design, so
    independent searches are run and each winner is re-evaluated with 40 restarts. The result
    is the best schedule found, not a proven global optimum.
    """
    runs = sorted(ex.map(_t_search, [(starts, sigma, budget, SEED + i) for i in range(n_runs)]), reverse=True)
    return dict(rests=runs[0][2], criterion=runs[0][0], de_criterion=runs[0][1], polish_criteria=[r[0] for r in runs])


# --------------------------------------------------------------------------------------
# Profile likelihood
# --------------------------------------------------------------------------------------
CHI2 = 3.841           # 95% point of chi-square with 1 degree of freedom


def profile(data, name: str, grid: np.ndarray, model: M.Model = M.M_FULL, n_starts: int = 6,
            seed: int = 0, scale: str = "time", best: M.Fit | None = None) -> dict:
    """Profile log-likelihood ratio 2(l_max - l(value)); every point is a multi-start fit.

    Neighbouring solutions seed each other in both directions so that a poor local optimum
    cannot create a spurious step.
    """
    best = best or M.fit(model, data, scale, 16, seed)
    val, sols = np.full(len(grid), np.inf), [None] * len(grid)
    for order in (range(len(grid)), range(len(grid) - 1, -1, -1)):
        prev = None
        for i in order:
            sd = [best.theta] + ([prev] if prev else [])
            f = M.fit(model, data, scale, n_starts if sols[i] is None else 2, seed + i,
                      fixed={name: float(grid[i])}, seeds=sd, n_screen=60)
            if f.nll < val[i]:
                val[i], sols[i] = f.nll, f.theta
            prev = sols[i]
    j = int(np.argmin(val))
    lmin, top = (best.nll, best.theta) if best.nll <= val[j] else (val[j], sols[j])
    lr, mle = 2 * (val - lmin), float(top[name])

    def edge(step: int) -> float:
        """Outermost 95% crossing: bisection between the last accepted and next rejected value."""
        pts = sorted([(float(g), float(v), t) for g, v, t in zip(grid, lr, sols)] + [(mle, 0.0, top)], key=lambda q: step * q[0], reverse=True)
        i = next(k for k, q in enumerate(pts) if q[1] <= CHI2)
        if i == 0:
            return pts[0][0]
        (out, _, t_out), (ok, _, t_ok) = pts[i - 1], pts[i]
        for k in range(12):
            mid = 0.5 * (out + ok)
            f = M.fit(model, data, scale, 2, seed + k, fixed={name: mid}, seeds=[t_ok, t_out], n_screen=20)
            if 2 * (f.nll - lmin) <= CHI2:
                ok, t_ok = mid, f.theta
            else:
                out, t_out = mid, f.theta
        return ok

    return dict(grid=grid, lr=lr, mle=mle, ci_lo=edge(-1), ci_hi=edge(1),
                hits_lower=bool(lr[0] <= CHI2), hits_upper=bool(lr[-1] <= CHI2),
                max_lr=float(lr.max()))


def _profile_job(a: tuple) -> dict:
    design, rests, sigma, rep, grid = a
    rng = np.random.default_rng([SEED, rep])            # same noise stream for every design
    brk = breaks(rests)
    y = M.predict(M.M_FULL, TRUTH_FULL, brk) + sigma * rng.normal(size=len(brk))
    return dict(design=design, rep=rep, **profile(M.Data(brk, y), "kappa", grid))


def _contour_row(a: tuple) -> np.ndarray:
    """Expected 2D LR surface for (kappa, tau_r): noise-free data with known sigma."""
    rests, sigma, k, taus = a
    brk = breaks(rests)
    d = M.Data(brk, M.predict(M.M_FULL, TRUTH_FULL, brk))
    out = []
    for t in taus:
        f = M.fit(M.M_FULL, d, n_starts=6, seed=1, fixed=dict(kappa=k, tau_r=t), n_screen=80,
                  seeds=[TRUTH_FULL])
        out.append(f.sigma**2 * f.n / sigma**2)         # = RSS / sigma^2
    return np.array(out)


# --------------------------------------------------------------------------------------
# Monte Carlo recovery
# --------------------------------------------------------------------------------------
GENERATORS = {"M_OnlineRI": (M.M_ONLINE_RI, TRUTH_ONLINE),
              "M_OfflineOnly": (M.M_OFFLINE_ONLY, TRUTH_OFFLINE),
              "M_Full": (M.M_FULL, TRUTH_FULL)}
#: Second recovery population with kappa ~ U(0.02, 0.6): with the narrow population even a
#: perfect design could not give a high correlation, because SE(kappa) ~ SD(kappa).
WIDE = "M_Full_wide"


def _mc_job(a: tuple) -> dict:
    design, rests, level, sigma, gen, rep = a
    rng = np.random.default_rng([SEED, rep, [*GENERATORS, WIDE].index(gen)])
    model, base = GENERATORS["M_Full" if gen == WIDE else gen]
    th, brk = draw_truth(base, rng), breaks(rests)
    if gen == WIDE:
        th["kappa"] = float(rng.uniform(0.02, 0.6))
    y = M.predict(model, th, brk) + sigma * rng.normal(size=len(brk))
    fits = M.fit_all([g[0] for g in GENERATORS.values()], M.Data(brk, y), n_starts=12, seed=rep, retry=True)
    K = lambda t, d: t["kappa"] * (1 - np.exp(-d / t["tau_c"]))  # noqa: E731
    row = dict(design=design, noise=level, generator=gen, rep=rep,
               selected_bic=min(fits, key=lambda k: fits[k].bic),
               selected_aic=min(fits, key=lambda k: fits[k].aic),
               n_agree_full=fits["M_Full"].n_agree,
               lr_kappa0=2 * (fits["M_OnlineRI"].nll - fits["M_Full"].nll))
    if gen.startswith("M_Full"):
        f = fits["M_Full"].theta
        row.update({f"true_{p}": th[p] for p in M.DYN}, **{f"est_{p}": f[p] for p in M.DYN},
                   true_K10=K(th, 10), est_K10=K(f, 10), true_K60=K(th, 60), est_K60=K(f, 60))
    return row


def recovery_table(mc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    full = mc[mc.generator.str.startswith("M_Full")]
    for (pop, nz, d), g in full.groupby(["generator", "noise", "design"], sort=False):
        for p in ("kappa", "K10", "K60", "eta", "tau_r"):
            t, e = g[f"true_{p}"].to_numpy(), g[f"est_{p}"].to_numpy()
            lt, le = (np.log(t), np.log(np.maximum(e, 1e-6))) if p in ("eta", "tau_r") else (t, e)
            rows.append(dict(population=pop, design=d, noise=nz, parameter=p, n=len(g),
                             pearson_r=np.corrcoef(t, e)[0, 1], pearson_r_log=np.corrcoef(lt, le)[0, 1],
                             rmse=np.sqrt(np.mean((t - e) ** 2)), sd_true=t.std(),
                             bias=np.mean(e - t), median_abs_error=np.median(np.abs(e - t))))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
def run(n_mc: int = COUNTS["mc_reps"], n_prof: int = COUNTS["profile_reps"]) -> None:
    sg, si = noise("group"), noise("individual")
    rng = np.random.default_rng(SEED)
    prior = [draw_truth(TRUTH_FULL, rng) for _ in range(40)]
    designs, opt = dict(DESIGNS), {}
    jobs = {"D4": dict(kind="compound", thetas=[TRUTH_FULL]), "D4d": dict(kind="d", thetas=[TRUTH_FULL]),
            "D4k": dict(kind="kappa", thetas=[TRUTH_FULL]),
            "D4r": dict(kind="compound", thetas=prior, maxiter=min(60, COUNTS["design_maxiter"]), n_polish=4),
            "D4t": dict(kind="compound", thetas=[TRUTH_FULL], budget=200.0, test=300.0)}
    with ProcessPoolExecutor(N_JOBS) as ex:
        fut = {k: ex.submit(optimise_design, sigma=sg, **v) for k, v in jobs.items()}
        for k, v in fut.items():
            opt[k] = v.result()
            designs[k] = opt[k]["rests"]
            print(k, np.round(designs[k], 1), "crit", round(opt[k]["criterion"], 4),
                  "polish", np.round(opt[k]["polish_criteria"], 3), flush=True)
        opt["D5"] = optimise_t(ex, [designs[k] for k in ("D4", "D4d", "D4k", "D4r")], sg)
        designs["D5"] = opt["D5"]["rests"]
        print("D5", np.round(designs["D5"], 1), "E[LR] vs kappa=0", round(opt["D5"]["criterion"], 3), "all runs", np.round(opt["D5"]["polish_criteria"], 3), flush=True)

        rows = []
        for k, r in designs.items():
            m = fim_metrics(TRUTH_FULL, breaks(r), sg)
            pr = [fim_metrics(t, breaks(r), sg) for t in prior]
            m["prior_median_se_kappa_regularised"] = float(np.median([p["se_kappa_regularised"] for p in pr]))
            m["prior_median_se_kappa"] = (float(np.median([p["se_kappa"] for p in pr]))
                                          if all(p["rank"] == 8 for p in pr) else "unbounded")
            m["se_kappa_individual_noise"] = (m["se_kappa"] * si / sg if m["rank"] == 8 else "unbounded")
            m["expected_lr_vs_kappa0"] = expected_lr(r, sg)
            m["expected_lr_vs_kappa0.99"] = expected_lr(r, sg, 0.99)
            # groups of ~42 needed for 80% power: noncentrality 9.63 (chi2, 2 df, alpha = .05)
            m["groups_for_80pct_power_kappa0"] = 9.63 / m["expected_lr_vs_kappa0"]
            rows.append(dict(design=k, description=LABELS[k], n_distinct_breaks=len(set(np.round(r, 3))), **m))
        fim = pd.DataFrame(rows)
        fim.to_csv(RESULTS / "benchmark2_fim.csv", index=False)
        print(fim[["design", "rank", "condition_number", "log_det", "se_kappa", "se_kappa_regularised",
                   "se_K10", "prior_median_se_kappa", "expected_lr_vs_kappa0", "expected_lr_vs_kappa0.99",
                   "groups_for_80pct_power_kappa0", "total_rest_s"]].to_string(), flush=True)
        save_json("benchmark2_designs.json", dict(sigma_group=sg, sigma_individual=si, truth=TRUTH_FULL,
                                                  budget=BUDGET, designs=designs, optimiser=opt))

        grid = np.unique(np.r_[0.0, 0.01, 0.02, 0.03, TRUTH_FULL["kappa"], np.linspace(0.04, 0.4, 13), np.linspace(0.45, 0.995, 10)])
        pj = [(d, designs[d], sg, r, grid) for d in ("D1", "D2", "D4") for r in range(n_prof)]
        prof = list(ex.map(_profile_job, pj, chunksize=2))
        ks, ts = np.linspace(0.0, 0.99, COUNTS["contour_kappa"]), np.geomspace(5, 600, 30)
        cont = {d: np.array(list(ex.map(_contour_row, [(designs[d], sg, k, ts) for k in ks])))
                for d in ("D1", "D2", "D4")}
        summ = {d: dict(median_ci_width=float(np.median([p["ci_hi"] - p["ci_lo"] for p in prof if p["design"] == d])),
                        frac_excluding_zero=float(np.mean([not p["hits_lower"] for p in prof if p["design"] == d])),
                        frac_bounded_above=float(np.mean([not p["hits_upper"] for p in prof if p["design"] == d])),
                        coverage=float(np.mean([np.asarray(p["lr"])[grid == TRUTH_FULL["kappa"]][0] <= 3.841
                                                for p in prof if p["design"] == d])))
                for d in ("D1", "D2", "D4")}
        print(summ, flush=True)
        save_json("benchmark2_profiles.json", dict(truth_kappa=TRUTH_FULL["kappa"], grid=grid, profiles=prof, summary=summ,
                                                   contour=dict(kappa=ks, tau_r=ts, lr=cont)))

        mj = [(d, designs[d], lv, s, g, r) for d in MC_DESIGNS for lv, s in (("group", sg), ("individual", si))
              for g in (*GENERATORS, WIDE) for r in range(n_mc)]
        mc = pd.DataFrame(list(ex.map(_mc_job, mj, chunksize=10)))
    mc.to_csv(RESULTS / "benchmark2_mc_trials.csv", index=False, na_rep="not_applicable")
    sel = mc[mc.generator != WIDE]
    conf = (sel.groupby(["design", "noise", "generator"]).selected_bic.value_counts(normalize=True)
            .unstack(fill_value=0.0).reindex(columns=list(GENERATORS), fill_value=0.0).reset_index())
    conf_aic = (sel.groupby(["design", "noise", "generator"]).selected_aic.value_counts(normalize=True)
                .unstack(fill_value=0.0).reindex(columns=list(GENERATORS), fill_value=0.0).reset_index())
    pd.concat([conf.assign(criterion="BIC"), conf_aic.assign(criterion="AIC")]).to_csv(
        RESULTS / "benchmark2_confusion.csv", index=False)
    # Likelihood-ratio detection of kappa > 0, with the threshold calibrated by simulation:
    # the 95th percentile of the LR when M_OnlineRI is true (tau_c is undefined under H0).
    det = []
    for (d, nz), g in mc.groupby(["design", "noise"], sort=False):
        crit = float(np.percentile(g.lr_kappa0[g.generator == "M_OnlineRI"], 95))
        det.append(dict(design=d, noise=nz, lr_threshold=crit,
                        power_kappa_0p15=float((g.lr_kappa0[g.generator == "M_Full"] > crit).mean()),
                        power_kappa_uniform=float((g.lr_kappa0[g.generator == WIDE] > crit).mean())))
    det = pd.DataFrame(det)
    det.to_csv(RESULTS / "benchmark2_detection.csv", index=False)
    print(det.round(3).to_string())
    rec = recovery_table(mc)
    rec.to_csv(RESULTS / "benchmark2_recovery.csv", index=False)
    print(conf.round(3).to_string(), "\n", conf_aic.round(3).to_string(), "\n", rec.round(3).to_string())


if __name__ == "__main__":
    run()
