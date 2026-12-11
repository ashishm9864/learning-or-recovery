"""Exploratory (plan 09, addendum 2): the hierarchical model Hyb_RI2_R1 refitted to the real data with the population means
of A, beta and omega constrained to be >= 0, so that reactive inhibition cannot speed people up on average.

Laplace approximation at the best of 52 L-BFGS starts per data set. Writes results/hier_check_pos.json (about 5 min).

    python -m src.hier_pos
"""
from __future__ import annotations

import json
import warnings

import numpy as np

from . import hier as H
from . import hier_check as C
from .config import RESULTS, SMOKE


def main() -> None:
    warnings.simplefilter("ignore")
    jax = H._jax()
    import jax.numpy as jnp
    from jax.flatten_util import ravel_pytree
    from numpyro.infer.util import initialize_model, unconstrain_fn
    from scipy.optimize import minimize
    out = []
    for ds in [d for d in H.DATASETS[::-1] if H.load_fit(d, C.HYB) is not None and H.load_fit(d, C.ON) is not None]:
        data = C._setup(ds)[0]
        arr = {k: jnp.asarray(data[k]) for k in C.ARRAYS}
        args = (arr, C.HYB, True)
        info = initialize_model(jax.random.PRNGKey(0), H.nmodel, model_args=args, dynamic_args=True)
        z0, unr = ravel_pytree(info.param_info.z)
        z0 = np.asarray(z0)
        k = len(z0)
        vg = jax.jit(jax.value_and_grad(lambda v: info.potential_fn(*args)(unr(v))))
        post = jax.jit(jax.vmap(lambda v: info.postprocess_fn(*args)(unr(v))))

        def f(v):
            a, g = vg(v)
            a, g = float(a), np.asarray(g, float)
            return (a, g) if np.isfinite(a) and np.isfinite(g).all() else (1e10, np.zeros_like(v))

        rng = np.random.default_rng(5)

        def start(th):
            th = dict(th)
            mu = np.asarray(th.pop("mu"))
            th["mu_y"] = mu[0]
            th["mu_pos"] = np.maximum(mu[1:], [.1, .1, .05])
            return np.asarray(ravel_pytree(unconstrain_fn(H.nmodel, args, {}, {a: jnp.asarray(b) for a, b in th.items()}))[0])

        base = ([C._draw(ds, C.HYB, rng) for _ in range(6)]
                + [{**C._draw(ds, C.ON, rng), "G60": .1, "s": .5} for _ in range(6)])
        starts = [start(b) for b in base] + [start(C._generic(b, i % 2)) for i, b in enumerate(base)]
        starts += [starts[i] + rng.normal(0, 1.5, k) for i in range(16)] + [z0 + rng.normal(0, 2, k) for _ in range(12)]
        starts = starts[:2] if SMOKE else starts
        fits = sorted([minimize(f, s, jac=True, method="L-BFGS-B", options=dict(maxiter=1200, maxfun=2500, maxcor=20))
                       for s in starts], key=lambda r: r.fun)
        v, h = fits[0].x, 1e-4
        M = np.array([(f(v + h * np.eye(k)[j])[1] - f(v - h * np.eye(k)[j])[1]) / (2 * h) for j in range(k)])
        w, Q = np.linalg.eigh((M + M.T) / 2)
        Z = v + (rng.standard_normal((2000, k)) / np.sqrt(np.maximum(w, 1e-2))) @ Q.T
        P = {a: np.asarray(b) for a, b in post(Z).items()}
        P["mu"] = np.c_[P["mu_y"], P["mu_pos"]]
        d = H.derived(dict(post={a: b[None] for a, b in P.items()}))
        q = lambda x: np.quantile(x[np.isfinite(x)], [.05, .5, .95])
        t = {a: np.asarray(b)[0] for a, b in post(v[None]).items()}
        row = dict(dataset=ds, nlp=fits[0].fun, next_nlps=[round(r.fun - fits[0].fun, 1) for r in fits[1:6]],
                   agree=int(sum(r.fun < fits[0].fun + 1 for r in fits)), G60=q(d["G60"]).round(3).tolist(),
                   ms=q(d["G60_ms"]).round(0).tolist(),
                   mode={a: round(float(np.exp(t[a]) if a.startswith("log") else t[a]), 4) for a in
                         ("G60", "s", "log_eta", "log_a", "log_tau_r", "log_rho", "phi", "log_lam")},
                   mu=[round(float(t["mu_y"]), 2)] + t["mu_pos"].round(3).tolist(), tau=t["tau"].round(2).tolist(),
                   mineig=round(float(w[0]), 3))
        out.append(row)
        print(json.dumps(row), flush=True)
    (RESULTS / "hier_check_pos.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
