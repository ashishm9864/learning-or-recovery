"""Task 4 check: does the hierarchical fit recover a known offline gain? (analysis_plan/09_hier_bias.md)

For each data set: simulate people on the real schedules (same block layouts, same unscored sequences) with a known gain,
refit the hierarchical model Hyb_RI2_R1 and compare the estimated with the true gain over a 60 s rest.
The truths are draws from the posterior of the real fit, so they cover the values that the data allow.

Worlds: "shared" - everyone has the same dynamics (what the model assumes);
        "spread" - learning rate, RI time constant and G60 differ between people (Task 2 spreads);
        "null"   - as "spread", but no offline learning (truths from the On_RI2_R1 posterior).

The refit is a Laplace approximation (posterior mode and inverse Hessian in the unconstrained space, as
src.hier.laplace, but found with L-BFGS from several starts), because NUTS is too slow for hundreds of refits.

    python -m src.hier_check --real              # the same estimator on the real data, against the published fits
    python -m src.hier_check [--reps 40] [--jobs 9]
Writes results/hier_check.csv and results/hier_check_summary.json; checkpoints in results/hier_check_ckpt/.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache

import numpy as np
import pandas as pd

from . import hier as H
from . import simulate2 as S2
from .config import N_JOBS, RESULTS, SEED, SMOKE

CK = RESULTS / "hier_check_ckpt"
WORLDS = ("spread", "shared", "null")
HYB, ON = "Hyb_RI2_R1", "On_RI2_R1"
ARRAYS = ("brk", "pos", "y", "m", "prev", "gap", "bidx", "jin", "bd", "bl")


# ---------------------------------------------------------------------------------- estimator
@lru_cache(maxsize=2)
def _setup(ds: str):
    """Data arrays and the compiled negative log posterior (and gradient) as a function of (z, y)."""
    jax = H._jax()
    import jax.numpy as jnp
    from jax.flatten_util import ravel_pytree
    from numpyro.infer.util import initialize_model
    data = H.prepare(ds, 12 if SMOKE else None)
    arr = {k: jnp.asarray(data[k]) for k in ARRAYS}
    info = initialize_model(jax.random.PRNGKey(0), H.nmodel, model_args=(arr, HYB), dynamic_args=True)
    z0, unravel = ravel_pytree(info.param_info.z)

    def nlp(v, y):
        return info.potential_fn({**arr, "y": y}, HYB)(unravel(v))

    vg = jax.jit(jax.value_and_grad(nlp))
    post = jax.jit(jax.vmap(lambda v: info.postprocess_fn(arr, HYB)(unravel(v))))
    return data, np.asarray(z0), unravel, vg, post


def _to_z(ds: str, th: dict) -> np.ndarray:
    """Constrained parameters -> the flat unconstrained vector."""
    import jax
    from jax.flatten_util import ravel_pytree
    from numpyro.infer.util import unconstrain_fn
    data = _setup(ds)[0]
    arr = {k: data[k] for k in ARRAYS}
    z = unconstrain_fn(H.nmodel, (arr, HYB), {}, {k: jax.numpy.asarray(v) for k, v in th.items()})
    return np.asarray(ravel_pytree(z)[0])


def estimate(ds: str, y: np.ndarray, starts: list[np.ndarray], seed: int, draws: int = 2000) -> dict:
    """Laplace posterior of Hyb_RI2_R1 for the sequence times y; gains over a 60 s rest."""
    from scipy.optimize import minimize
    _, z0, _, vg, post = _setup(ds)

    def f(v):
        a, g = vg(v, y)
        a, g = float(a), np.asarray(g, float)
        return (a, g) if np.isfinite(a) and np.isfinite(g).all() else (1e10, np.zeros_like(v))

    fits = [minimize(f, s, jac=True, method="L-BFGS-B", options=dict(maxiter=600, maxfun=1200, maxcor=20)) for s in starts]
    fits.sort(key=lambda r: r.fun)
    v, k = fits[0].x, len(z0)
    h, Hm = 1e-4, np.empty((k, k))
    for j in range(k):
        e = np.zeros(k)
        e[j] = h
        Hm[j] = (f(v + e)[1] - f(v - e)[1]) / (2 * h)
    w, Q = np.linalg.eigh((Hm + Hm.T) / 2)
    floor = 1e-2                                          # unconstrained SD capped at 10 in a flat direction
    rng = np.random.default_rng([SEED, 9, seed])
    Z = v + (rng.standard_normal((draws, k)) / np.sqrt(np.maximum(w, floor))) @ Q.T
    p = {a: np.asarray(b)[None] for a, b in post(Z).items()}
    d = H.derived(dict(post=p))
    ok = np.isfinite(d["G60_ms"]) & np.isfinite(d["G60"])
    q = lambda x: [float(a) for a in np.quantile(x[ok], [0.05, 0.5, 0.95])]
    return dict(G60=q(d["G60"]), ms=q(d["G60_ms"]), nlp=float(fits[0].fun), min_eig=float(w[0]),
                starts_agree=int(sum(r.fun < fits[0].fun + 1.0 for r in fits)), n_starts=len(fits), v=v)


def _draw(ds: str, model: str, rng) -> dict:
    """One posterior draw of the population parameters of the real fit."""
    o, _ = H.best_fit(ds, model)
    flat = {k: v.reshape((-1,) + v.shape[2:]) for k, v in o["post"].items() if k in H._site_names(model)}
    i = int(rng.integers(len(flat["mu"])))
    return {k: np.asarray(v[i]) for k, v in flat.items()}


def _generic(th: dict, k: int = 0) -> dict:
    """A start that does not know the true dynamics: fast (k = 0) or slow (k = 1) recovery, the linear terms of ``th``."""
    s = dict(th)
    s.update(G60=(0.2, 0.4)[k], s=(0.5, 0.7)[k], log_eta=np.log((0.05, 0.02)[k]), log_a=np.log((0.02, 0.1)[k]),
             log_tau_r=np.log((20.0, 100.0)[k]), log_rho=np.log(10.0), log_lam=np.log(4.0), phi=0.5)
    return s


def _starts(ds: str, th: dict, seed: int) -> list[np.ndarray]:
    """18 starts: ``th``, two generic ones, 10 random perturbations of ``th`` and 5 posterior draws of the real fit.
    (Three starts were not enough in the two Gupta & Rickard data sets; plan 09, addendum.)"""
    rng = np.random.default_rng([SEED, 92, seed])
    z = _to_z(ds, th)
    return ([z, _to_z(ds, _generic(th)), _to_z(ds, _generic(th, 1))] + [z + rng.normal(0, 1.5, len(z)) for _ in range(10)]
            + [_to_z(ds, _draw(ds, HYB, rng)) for _ in range(5)])


# ---------------------------------------------------------------------------------- simulation
def simulate(data: dict, th: dict, world: str, rng) -> tuple[np.ndarray, dict]:
    """Sequence times for the people of ``data`` (n x T) and the true gains over a 60 s rest."""
    n = data["n"]
    sp = S2.calibration()["spread"]["between_sd_log"] if world != "shared" else {"eta": 0.0, "tau_r": 0.0}
    z = rng.standard_normal((n, 3))
    G60 = float(th.get("G60", 0.0)) if world != "null" else 0.0
    eta = np.clip(np.exp(th["log_eta"]) * np.exp(sp["eta"] * z[:, 0]), 1e-9, 0.5)                # as src.bootstrap4
    tau = np.clip(np.exp(th["log_tau_r"]) * np.exp(sp["tau_r"] * z[:, 1]), 0.5, 1000.0)
    g = np.minimum(G60 * np.exp(sp["eta"] * z[:, 2] - sp["eta"] ** 2 / 2), 0.9) if sp["eta"] else np.full(n, G60)
    if world == "null":
        kappa, tau_c = np.zeros(n), np.ones(n)
    else:
        kappa, tau_c = (np.asarray(a) for a in H.offline_jax(g, float(th["s"])))
    col = lambda x: np.asarray(x, float)[:, None]
    X = np.asarray(H.states_fast(data, dict(eta=col(eta), kappa=col(kappa), tau_c=col(tau_c), a=float(np.exp(th["log_a"])),
                                            t1=col(tau), t2=col(tau * np.exp(th["log_rho"])), phi=float(th["phi"]),
                                            lam=float(np.exp(th["log_lam"])))))
    b = th["mu"] + rng.standard_normal((n, H.D)) @ (th["tau"][:, None] * th["L_corr"]).T
    sig = np.exp(th["m_sig"] + th["s_sig"] * rng.standard_normal(n))
    xi, rho = rng.standard_normal(data["y"].shape), float(th["rho_ar"])
    e, blk = xi.copy(), data["block"]
    for k in range(1, data["T"]):
        e[:, k] = np.where(blk[:, k] == blk[:, k - 1], rho * e[:, k - 1] + np.sqrt(1 - rho**2) * xi[:, k], xi[:, k])
    y = np.einsum("ntd,nd->nt", X, b) + sig[:, None] * e
    gain = g * b[:, 1] * (1 - eta) ** 9 * 1000                                                    # each person's gain
    return np.where(data["m"], y, 0.0), dict(
        G60=float(g.mean()), ms=float(gain.mean()),
        ms_pop=float(G60 * th["mu"][1] * (1 - np.exp(th["log_eta"])) ** 9 * 1000), G60_pop=G60)


def _job(a: tuple) -> dict:
    ds, world, r = a
    f = CK / f"{ds}_{world}_{r:03d}.json"
    if f.exists():
        return json.loads(f.read_text())
    warnings.simplefilter("ignore")
    t0 = time.time()
    rng = np.random.default_rng([SEED, 90, zlib.crc32(ds.encode()), WORLDS.index(world), r])
    th = _draw(ds, ON if world == "null" else HYB, rng)
    data = _setup(ds)[0]
    y, true = simulate(data, th, world, rng)
    st = {**th, "G60": th.get("G60", 0.05), "s": th.get("s", 0.5)}
    e = estimate(ds, y, _starts(ds, st, r), r)
    row = dict(dataset=ds, world=world, rep=r, true_ms=true["ms"], true_ms_pop=true["ms_pop"], true_G60=true["G60"],
               true_G60_pop=true["G60_pop"], est_ms=e["ms"][1], ms_lo=e["ms"][0], ms_hi=e["ms"][2], est_G60=e["G60"][1],
               G60_lo=e["G60"][0], G60_hi=e["G60"][2], starts_agree=e["starts_agree"], min_eig=e["min_eig"],
               seconds=round(time.time() - t0, 1))
    f.write_text(json.dumps(row))
    return row


def real() -> None:
    """The estimator of this check on the real data, next to the fits that the paper reports."""
    rows = []
    for ds in [d for d in H.DATASETS if H.load_fit(d, HYB) is not None and H.load_fit(d, ON) is not None]:    # smoke: fewer
        t0 = time.time()
        o, how = H.best_fit(ds, HYB)
        data = _setup(ds)[0]
        rng = np.random.default_rng([SEED, 91])
        e = estimate(ds, data["y"], _starts(ds, _draw(ds, HYB, rng), 0), 0)
        d = H.derived(o)
        better = float("nan")
        if how.startswith("Laplace"):             # log units by which the best solution beats the published Laplace mode
            zs = [_to_z(ds, _draw(ds, HYB, rng)) for _ in range(40)]        # Gaussian draws, so their mean is the mode
            better = estimate(ds, data["y"], [np.mean(zs, 0)], 0, draws=50)["nlp"] - e["nlp"]
        rows.append(dict(dataset=ds, paper_fit=how, log_units_better=better, **{f"paper_ms_{k}": float(np.quantile(d["G60_ms"], q)) for k, q in
                                                       (("lo", 0.05), ("median", 0.5), ("hi", 0.95))},
                         check_ms_lo=e["ms"][0], check_ms_median=e["ms"][1], check_ms_hi=e["ms"][2],
                         paper_G60=float(np.median(d["G60"])), check_G60=e["G60"][1],
                         starts_agree=e["starts_agree"], min_eig=e["min_eig"], seconds=round(time.time() - t0, 1)))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "hier_check_real.csv", index=False, float_format="%.5g")


# ---------------------------------------------------------------------------------- summary
def _cp(k: int, n: int) -> tuple[float, float]:
    from scipy.stats import beta
    return (float(beta.ppf(0.025, k, n - k + 1)) if k > 0 else 0.0, float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0)


def summarise(df: pd.DataFrame) -> dict:
    """Plan 09: bias, coverage and the null world, per data set and world."""
    from scipy.stats import t as tdist
    out: dict = {}
    for ds, D in df.groupby("dataset"):
        o, how = H.best_fit(ds, HYB)
        pub = float(np.median(H.derived(o)["G60_ms"]))
        s = dict(published_ms=pub, published_fit=how)
        for w, g in D.groupby("world"):
            n, e = len(g), (g.est_ms - g.true_ms).to_numpy()
            se = float(e.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
            q = float(tdist.ppf(0.975, n - 1)) if n > 1 else float("nan")
            k = int(((g.ms_lo <= g.true_ms) & (g.true_ms <= g.ms_hi)).sum())
            r = dict(n=n, true_ms=float(g.true_ms.mean()), est_ms_mean=float(g.est_ms.mean()), est_ms_median=float(g.est_ms.median()),
                     true_G60=float(g.true_G60.mean()), est_G60_mean=float(g.est_G60.mean()),
                     bias_ms=float(e.mean()), bias_lo=float(e.mean() - q * se), bias_hi=float(e.mean() + q * se))
            if w == "no gain":
                m = int((g.est_ms >= pub).sum())
                lo, hi = _cp(m, n)
                r.update(share_ge_published=m / n, share_lo=lo, share_hi=hi, size_not_distinguishable=bool(m / n > 0.05))
            else:
                lo, hi = _cp(k, n)
                big = abs(r["bias_ms"]) >= 0.10 * abs(r["true_ms"])
                r.update(ratio=r["est_ms_mean"] / r["true_ms"], coverage=k / n, coverage_lo=lo, coverage_hi=hi, too_narrow=bool(hi < 0.90),
                         verdict="low" if r["bias_hi"] < 0 and big else "high" if r["bias_lo"] > 0 and big else "no clear bias")
            s[w] = r
        out[ds] = s
    return out


def _save(rows: list[dict]) -> None:                       # "null" would be read back as a missing value
    d = pd.DataFrame(rows).sort_values(["dataset", "world", "rep"])
    d["world"] = d["world"].replace("null", "no gain")
    d.to_csv(RESULTS / "hier_check.csv", index=False, float_format="%.6g")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--reps", type=int, default=2 if SMOKE else 40)
    ap.add_argument("--jobs", type=int, default=min(8, N_JOBS))
    ap.add_argument("--summary", action="store_true", help="only recompute the summary from results/hier_check.csv")
    ap.add_argument("--collect", action="store_true", help="summarise the checkpoints of an unfinished run")
    a = ap.parse_args(argv)
    if a.real:
        return real()
    if a.collect:
        done = [json.loads(f.read_text()) for f in sorted(CK.glob("*.json"))]
        _save(done)
        a.summary = True
    sets = [d for d in H.DATASETS if H.load_fit(d, HYB) is not None and H.load_fit(d, ON) is not None]    # smoke: one data set
    if not a.summary:
        CK.mkdir(parents=True, exist_ok=True)
        jobs = [(ds, w, r) for ds in sets for r in range(a.reps) for w in WORLDS]
        t0, rows = time.time(), []
        with ProcessPoolExecutor(max_workers=a.jobs) as ex:
            for i, fu in enumerate(as_completed([ex.submit(_job, j) for j in jobs]), 1):
                rows.append(fu.result())
                if i % 20 == 0 or i == len(jobs):
                    el = time.time() - t0
                    print(f"{i}/{len(jobs)} fits, {el:.0f} s, about {el / i * (len(jobs) - i) / 60:.1f} min left", flush=True)
        _save(rows)
    s = summarise(pd.read_csv(RESULTS / "hier_check.csv"))
    (RESULTS / "hier_check_summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
