"""Plan 10, C: exact leave-one-out refits and the summary of the sign-constrained hierarchical fits (src/hier_sign.py)."""
from __future__ import annotations

from . import hier as H

import json

import numpy as np
import pandas as pd

from . import hier_sign as P
from .config import RESULTS, SEED, SMOKE, save_json

LOO_RUN = (500, 500) if not SMOKE else (20, 20)
LOO_CHAINS = 2


def pointwise_best(ds: str, model: str) -> np.ndarray:
    import pickle
    f = P.CK / f"ll_{ds}_{model}.pkl"
    o, how = P.best(ds, model)
    if f.exists():
        h, ll = pickle.loads(f.read_bytes())
        if h == how:
            return ll
    ll = P.pointwise(ds, model, o["post"])
    f.write_bytes(pickle.dumps((how, ll)))
    return ll


def psis(ll: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pointwise ELPD and Pareto k."""
    import arviz_base as az
    import arviz_stats as azs
    dt = az.from_dict({"posterior": {"G": ll[..., 0]}, "log_likelihood": {"y": ll}}, dims={"y": ["person"]})
    r = azs.loo(dt, pointwise=True)
    return np.asarray(r.elpd_i), np.asarray(r.pareto_k)


def high_k(ds: str, model: str) -> np.ndarray:
    k = psis(pointwise_best(ds, model))[1]
    bad = np.argsort(-k)
    return bad[k[bad] > 0.7][:5]


def loo_refits(jobs: int) -> None:
    todo = [(ds, m, c, *LOO_RUN, "", int(i)) for ds in P.DATASETS for m in (P.HYB, P.ON)
            if P.best(ds, m)[1].startswith("NUTS") for i in (high_k(ds, m) if not SMOKE else []) for c in range(LOO_CHAINS)]
    if todo:
        P._pool(P.chain_job, todo, jobs, "LOO refits")


def elpd(ds: str, model: str) -> tuple[np.ndarray, int, int]:
    """Pointwise ELPD; participants with k > 0.7 replaced by exact refits where these exist. Also: number of high k, number replaced."""
    import pickle
    e, k = psis(pointwise_best(ds, model))
    e, done = e.copy(), 0
    for i in np.flatnonzero(k > 0.7):
        o = P.merged(ds, model, "", int(i), LOO_CHAINS)
        if o is None:
            continue
        f = P.CK / f"elpd_{ds}_{model}_{i}.pkl"
        if not f.exists():
            s = P.setup(ds, model)
            one = {a: np.asarray(s["data"][a])[i:i + 1] for a in P.ARRAYS}
            ll = P.pointwise(ds, model, o["post"], one).ravel()
            f.write_bytes(pickle.dumps(float(np.logaddexp.reduce(ll) - np.log(ll.size))))
        e[i] = pickle.loads(f.read_bytes())
        done += 1
    return e, int((k > 0.7).sum()), done


def effects(ds: str, post: dict, g: dict, n: int = 200) -> dict:
    """Mean RI slowing over the scored sequences and the warm-up cost at the second sequence (ms), population means."""
    s = P.setup(ds, P.HYB)
    Q = {k: v.reshape((-1,) + v.shape[2:]) for k, v in post.items()}
    idx = np.random.default_rng([SEED, 19]).choice(len(Q["mu"]), min(n, len(Q["mu"])), replace=False)
    m = s["data"]["m"]
    model = P.HYB if "G60" in Q else P.ON
    ri, wu = [], []
    for i in idx:
        th = {k: v[i] for k, v in Q.items()}
        X = np.asarray(H.states_fast(s["arr"], H.natural_params(th, model)))
        ri.append(g["EB"][i, 2] * X[..., 2][m].mean() * 1000)
        wu.append(g["EB"][i, 3] * np.exp(-1 / np.exp(th["log_lam"])) * 1000)
    q = lambda x: np.quantile(x, [0.05, 0.5, 0.95])
    return dict(zip(("ri_lo", "ri_ms", "ri_hi"), q(ri))) | dict(zip(("warm_lo", "warm_ms", "warm_hi"), q(wu)))


def check_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    R = pd.DataFrame([json.loads(f.read_text()) for f in sorted(P.CK.glob("check_*.json"))])
    if not len(R):                                  # not run (plan 10, addendum 3): files with a header and no rows
        return pd.DataFrame(columns=["dataset", "world", "rep"]), pd.DataFrame(columns=["dataset", "world", "n", "upper_covers"])
    R = R.sort_values(["dataset", "world", "rep"])
    rows = []
    for (ds, w), g in R.groupby(["dataset", "world"]):
        e = g.est_ms - g.true_ms
        rows.append(dict(dataset=ds, world=w, n=len(g), true_ms=g.true_ms.mean(), est_ms_mean=g.est_ms.mean(), est_ms_median=g.est_ms.median(),
                         bias_ms=e.mean(), bias_se=e.std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else np.nan,
                         rmse_ms=float(np.sqrt((e**2).mean())), cover90=int(((g.ms_lo <= g.true_ms) & (g.true_ms <= g.ms_hi)).sum()),
                         upper_covers=int((g.true_ms <= g.ms_hi).sum()), median_upper=g.ms_hi.median(),
                         min_agree=int(g.starts_agree.min())))
    return R, pd.DataFrame(rows)


def finished() -> list[str]:
    """Data sets in which both models have all their chains (plan 10, addendum 3: the sampling was stopped early)."""
    return [ds for ds in P.DATASETS if all(P.merged(ds, m) is not None for m in (P.ON, P.HYB))]


def summarise() -> dict:
    from .task4_report import das_diff, das_window, slowing_masks, stat_long_rest, stat_slowing
    R, C = check_table()
    R.to_csv(RESULTS / "review_hier_check_draws.csv", index=False, float_format="%.6g")
    C.to_csv(RESULTS / "review_hier_check.csv", index=False, float_format="%.6g")
    pd.DataFrame([P.node_check(ds, m) for ds in P.DATASETS for m in (P.ON, P.HYB)]).to_csv(
        RESULTS / "review_hier_nodes.csv", index=False, float_format="%.6g")       # plan 10, addendum 2: accuracy of the orthant integral
    rows, pp, das, out = [], [], [], {}
    q = lambda x, p: float(np.quantile(np.asarray(x)[np.isfinite(x)], p))
    for ds in finished():
        data = P.setup(ds, P.HYB)["data"]
        late, early, _ = slowing_masks(data)
        Yo = np.where(data["m"], data["y"], np.nan)
        E = {}
        for m in (P.ON, P.HYB):
            o, how = P.best(ds, m)
            d, md = o["diag"], P.mode_job((ds, m))[2]
            g = P.gains(o["post"])
            E[m] = elpd(ds, m)
            Q = {k: v.reshape((-1,) + v.shape[2:]) for k, v in o["post"].items()}
            row = dict(dataset=ds, model=m, fit=how, max_rhat=d["max_rhat"] if d else np.nan, min_ess_bulk=d["min_ess_bulk"] if d else np.nan,
                       divergences=d["divergences"] if d else np.nan, modes_within_2=int(sum(x < 2 for x in md["gaps"])),
                       n_starts=len(md["gaps"]), elpd=float(E[m][0].sum()), high_k=E[m][1], high_k_refitted=E[m][2],
                       mean_A=q(g["EB"][:, 1], .5), mean_beta=q(g["EB"][:, 2], .5), mean_omega=q(g["EB"][:, 3], .5),
                       eta=q(np.exp(Q["log_eta"]), .5), tau_fast=q(np.exp(Q["log_tau_r"]), .5),
                       tau_slow=q(np.exp(Q["log_tau_r"] + Q["log_rho"]), .5), phi=q(Q["phi"], .5), **effects(ds, o["post"], g))
            if m == P.HYB:
                row.update(G60=q(g["G60"], .5), G60_lo=q(g["G60"], .05), G60_hi=q(g["G60"], .95), ms=q(g["ms"], .5), ms_lo=q(g["ms"], .05),
                           ms_hi=q(g["ms"], .95))
            rows.append(row)
            rep = P.ppc(ds, m, o["post"], 200 if not SMOKE else 4)
            for nm, fn in (("mean after rests >= 300 s", lambda Y: stat_long_rest(Y, data)),
                           ("within-block slowing", lambda Y: stat_slowing(Y, late, early))):
                obs = fn(Yo)
                if np.isfinite(obs):
                    r = np.array([fn(Y) for Y in rep])
                    pp.append(dict(dataset=ds, model=m, statistic=nm, observed=obs, median=q(r, .5), lo=q(r, .025), hi=q(r, .975),
                                   outside_95=bool(obs < q(r, .025) or obs > q(r, .975))))
            if ds.startswith("das"):
                W = das_window(data)
                W, cond = W[0] | W[1], np.asarray(data["cond"])
                r = np.array([das_diff(Y, W, cond) for Y in rep])
                obs = das_diff(Yo, W, cond)
                das.append(dict(dataset=ds, model=m, observed=obs, median=q(r, .5), lo=q(r, .025), hi=q(r, .975),
                                fails=bool(obs < q(r, .025) or obs > q(r, .975))))
            print(ds, m, how, flush=True)
        dif = E[P.HYB][0] - E[P.ON][0]
        se = float(np.sqrt(len(dif)) * dif.std(ddof=1))
        tot = float(dif.sum())
        both = all(P.best(ds, m)[1].startswith("NUTS") for m in E)        # no comparison from a Laplace approximation
        if not both:
            tot = se = float("nan")
        out[ds] = dict(d_elpd=tot if both else "not compared", d_elpd_se=se if both else "not compared", favours=("hybrid" if tot > 0 else "online") if abs(tot) > max(4, 2 * se) else "neither" if both else "not compared",
                       high_k_left=int(sum(E[m][1] - E[m][2] for m in E)))
    T = pd.DataFrame(rows)
    T.to_csv(RESULTS / "review_hier.csv", index=False)
    pd.DataFrame(pp).to_csv(RESULTS / "review_hier_ppc.csv", index=False)
    if das:
        pd.DataFrame(das).to_csv(RESULTS / "review_hier_das.csv", index=False)
    for ds in finished():                                        # plan 10, C: is the size (or its upper bound) usable?
        h = T[(T.dataset == ds) & (T.model == P.HYB)].iloc[0]
        c = C[(C.dataset == ds) & (C.world == "gain, spread")] if len(C) else C
        ok = int(c.upper_covers.iloc[0]) if len(c) else 0
        out[ds].update(passed=bool(h.fit.startswith("NUTS")), upper_covers=ok, n_check=int(c.n.iloc[0]) if len(c) else 0,
                       usable=bool(h.fit.startswith("NUTS") and len(c) and ok >= 0.9 * c.n.iloc[0]))
    save_json("review_hier.json", out)
    print(T.to_string(), C.to_string(), json.dumps(out, indent=1), sep="\n")
    return out
