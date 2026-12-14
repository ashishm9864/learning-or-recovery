"""Plan 10, C: the hierarchical model of src.hier in which A, beta and omega are >= 0 for every person.

b_i = (y_inf, A, beta, omega) ~ N(mu, Sigma) truncated to A, beta, omega >= 0. Everything else (states, AR(1) residuals,
sigma_i, priors, adaptive quadrature) is src.hier. With truncation the person integral is still available:

    p(y_i | theta) = integral over sigma_i of [Gaussian marginal] x P(b in R | y_i, sigma_i, theta) / P(b in R | theta),

where R is the region A, beta, omega >= 0 and both probabilities are three-dimensional normal orthant probabilities. They are
computed with Genz's sequential transformation and Gauss-Legendre quadrature (tests: against simulation and scipy).

    python -m src.hier_sign --modes [--jobs 9]     # multi-start search for the posterior mode
    python -m src.hier_sign --nuts                 # 4 chains per fit, one process per chain; one longer retry
    python -m src.hier_sign --loo                  # exact leave-one-out refits for participants with Pareto k > 0.7
    python -m src.hier_sign --check                # recovery check: simulate, refit (Laplace)
    python -m src.hier_sign --summarise            # results/review_hier.csv, review_hier.json, review_hier_check.csv
Checkpoints: results/review_ckpt/hier/.
"""
from __future__ import annotations

from . import hier as H                 # first: sets the JAX flags

import argparse
import json
import pickle
import sys
import time
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache

import numpy as np
import pandas as pd

from . import simulate2 as S2
from .config import N_JOBS, RESULTS, SEED, SMOKE, save_json

CK = RESULTS / "review_ckpt" / "hier"
ON, HYB = "On_RI2_R1", "Hyb_RI2_R1"
DATASETS = H.DATASETS if not SMOKE else ("openneuro_ds006502",)
ARRAYS = ("brk", "pos", "y", "m", "prev", "gap", "bidx", "jin", "bd", "bl")
D = H.D
NG = 8                                          # Gauss-Legendre nodes per dimension of the orthant integral (checked by node_check)
ORD = (3, 2, 1)                                 # omega, beta, A: the order of the sequential transformation
N_STARTS = 24 if not SMOKE else 3
CHAINS = 4 if not SMOKE else 2
RUN = (1000, 1000) if not SMOKE else (40, 40)
WORLDS = ("no gain", "gain", "gain, spread")
REPS = 20 if not SMOKE else 1


# ---------------------------------------------------------------------------------- normal orthant probability
@lru_cache(maxsize=None)
def _ndtri_exp():
    """x with log Phi(x) = y, for any y < 0 (Newton on log Phi; the derivative is exact)."""
    import jax
    import jax.numpy as jnp
    from jax.scipy.special import log_ndtr, ndtri

    @jax.custom_jvp
    def f(y):
        far = y < -10.0
        t = -2 * jnp.where(far, y, -10.0) - np.log(2 * np.pi)
        x = jnp.where(far, -jnp.sqrt(t - jnp.log(t)), ndtri(jnp.exp(jnp.where(far, -10.0, y))))
        for _ in range(3):
            lp = log_ndtr(x)
            step = (lp - y) * jnp.exp(lp + 0.5 * x**2 + 0.5 * np.log(2 * np.pi))
            x = jnp.where(far, x - step, x)
        return x

    @f.defjvp
    def jvp(p, t):
        x = f(*p)
        return x, t[0] * jnp.exp(p[0] + 0.5 * x**2 + 0.5 * np.log(2 * np.pi))
    return f


@lru_cache(maxsize=None)
def _grid(n: int):
    x, w = np.polynomial.legendre.leggauss(n)
    u, w = (x + 1) / 2, w / 2
    return np.log(u), np.log(w)


def log_orthant(m, L, mean: bool = False):
    """log P(x > 0) for x = m + L z, z ~ N(0, I_3), L lower triangular. m: (..., 3); L: 3 x 3 nested list of (...).
    ``mean``: also E[x | x > 0], from the same nodes (every term of the sum is positive)."""
    import jax.numpy as jnp
    from jax.scipy.special import log_ndtr, logsumexp
    inv = _ndtri_exp()
    lu, lw = (jnp.asarray(a) for a in _grid(NG))
    e1 = log_ndtr(m[0] / L[0][0])
    z1 = -inv(lu + e1[..., None])                                                       # (..., g)
    e2 = log_ndtr((m[1][..., None] + L[1][0][..., None] * z1) / L[1][1][..., None])
    z2 = -inv(lu + e2[..., None])                                                       # (..., g, g)
    up = lambda a: a[..., None, None]
    c3 = (up(m[2]) + up(L[2][0]) * z1[..., None] + up(L[2][1]) * z2) / up(L[2][2])
    e3 = log_ndtr(c3)
    total = e1 + logsumexp(lw + e2 + logsumexp(lw + e3, axis=-1), axis=-1)
    if not mean:
        return total
    W = jnp.exp((e1[..., None] + lw + e2)[..., None] + lw + e3 - up(total))
    x1 = m[0][..., None] + L[0][0][..., None] * z1
    x2 = up(m[1]) + up(L[1][0]) * z1[..., None] + up(L[1][1]) * z2
    mills = jnp.exp(-0.5 * c3**2 - 0.5 * np.log(2 * np.pi) - e3)                          # E[z3 | z3 > -c3]
    x3 = up(L[2][2]) * jnp.maximum(c3 + mills, 0.0)
    return total, jnp.stack([(W * jnp.maximum(a, 0.0)).sum((-1, -2)) for a in (x1[..., None], x2, x3)], -1)


def log_prior_mass(mu, L_Sigma):
    """log P(A, beta, omega > 0) in the untruncated population."""
    import jax.numpy as jnp
    o = jnp.asarray(ORD)
    S = (L_Sigma @ L_Sigma.T)[o][:, o]
    L = jnp.linalg.cholesky(S)
    return log_orthant([mu[k] for k in ORD], [[L[i, j] for j in range(3)] for i in range(3)])


def person_nodes(stats, mu, L_Sigma, x):
    """As src.hier.person_ll_nodes, plus the conditional posterior b = mean + V z (z ~ N(0, I)), V upper triangular."""
    import jax.numpy as jnp
    from jax.scipy.linalg import solve_triangular
    G, Sxy, Syy, nobs, logc = stats
    sig2 = jnp.exp(2 * x)
    Linv = solve_triangular(L_Sigma, jnp.eye(D), lower=True)
    Sinv = Linv.T @ Linv
    logdetS = 2 * jnp.sum(jnp.log(jnp.diag(L_Sigma)))
    h = Sxy - jnp.einsum("nde,e->nd", G, mu)
    rr = Syy - 2 * Sxy @ mu + jnp.einsum("d,nde,e->n", mu, G, mu)
    A = sig2[..., None, None] * Sinv[None, None] + G[:, None]
    L = [[None] * D for _ in range(D)]
    for i in range(D):
        for j in range(i + 1):
            v = A[..., i, j]
            for k in range(j):
                v = v - L[i][k] * L[j][k]
            L[i][j] = jnp.sqrt(v) if i == j else v / L[j][j]
    zs = []
    for i in range(D):
        v = jnp.broadcast_to(h[:, None, i], A.shape[:2])
        for k in range(i):
            v = v - L[i][k] * zs[k]
        zs.append(v / L[i][i])
    logdetA = 2 * sum(jnp.log(L[i][i]) for i in range(D))
    quad = (rr[:, None] - sum(z**2 for z in zs)) / sig2
    ll = -0.5 * (nobs[:, None] * np.log(2 * np.pi) + (nobs[:, None] - D) * jnp.log(sig2) + logdetS + logdetA + quad) - logc[:, None]
    W = [[None] * D for _ in range(D)]                                                  # W = L^-1, lower triangular
    for j in range(D):
        W[j][j] = 1 / L[j][j]
        for i in range(j + 1, D):
            W[i][j] = -sum(L[i][k] * W[k][j] for k in range(j, i)) / L[i][i]
    mean = [mu[i] + sum(W[j][i] * zs[j] for j in range(i, D)) for i in range(D)]
    sd = jnp.exp(x)
    V = [[sd * W[j][i] if j >= i else None for j in range(D)] for i in range(D)]        # covariance sigma^2 A^-1 = V V'
    return ll, mean, V


def log_post_mass(mean, V):
    """log P(A, beta, omega > 0 | y_i, sigma_i). In the order omega, beta, A the factor V is lower triangular."""
    return log_orthant([mean[k] for k in ORD], [[V[ORD[i]][ORD[j]] for j in range(i + 1)] for i in range(3)])


def _terms(data, th, model):
    X = H.states_fast(data, H.natural_params(th, model))
    st = H.suff_stats(data, X, th["rho_ar"])
    L_Sigma = th["tau"][:, None] * th["L_corr"]
    x, lwq = H.adaptive_nodes(st, th["mu"], L_Sigma, th["m_sig"], th["s_sig"])
    ll, mean, V = person_nodes(st, th["mu"], L_Sigma, x)
    return X, x, ll + lwq + log_post_mass(mean, V), mean, V, log_prior_mass(th["mu"], L_Sigma)


def person_ll(data, th: dict, model: str):
    """Per-person marginal log-likelihood of the sign-constrained model (n,)."""
    from jax.scipy.special import logsumexp
    _, _, lq, _, _, lz = _terms(data, th, model)
    return logsumexp(lq, axis=1) - lz


def population_mean(mu, L_Sigma):
    """E[b] over people (truncated normal): omega, beta and A by quadrature, y_inf by regression on them."""
    import jax.numpy as jnp
    o = jnp.asarray(ORD)
    S = L_Sigma @ L_Sigma.T
    Soo = S[o][:, o]
    L = jnp.linalg.cholesky(Soo)
    _, e = log_orthant([mu[k] for k in ORD], [[L[i, j] for j in range(3)] for i in range(3)], mean=True)
    y = mu[0] + S[0, o] @ jnp.linalg.solve(Soo, e - mu[o])
    return jnp.stack([y, e[2], e[1], e[0]])


# ---------------------------------------------------------------------------------- compiled posterior
@lru_cache(maxsize=4)
def setup(ds: str, model: str, drop: int | None = None):
    """Data, the compiled negative log posterior of (z, y) with its gradient, and the map from z to parameters."""
    jax = H._jax()
    import jax.numpy as jnp
    from jax.flatten_util import ravel_pytree
    from numpyro.infer.util import initialize_model
    data = H.prepare(ds, 12 if SMOKE else None)
    if drop is not None:
        data = H.drop_person(data, drop)
    arr = {k: jnp.asarray(data[k]) for k in ARRAYS}
    args = (arr, model, True, person_ll)           # locations of A, beta, omega >= 0 (plan 10, addendum 2)
    info = initialize_model(jax.random.PRNGKey(0), H.nmodel, model_args=args, dynamic_args=True)
    z0, unravel = ravel_pytree(info.param_info.z)

    def nlp(v, y):
        return info.potential_fn({**arr, "y": y}, *args[1:])(unravel(v))

    vg = jax.jit(jax.value_and_grad(nlp))

    def natural(v):
        P = info.postprocess_fn(*args)(unravel(v))
        return {**P, "mu": jnp.concatenate([P["mu_y"][None], P["mu_pos"]])}
    post = jax.jit(jax.vmap(natural))
    return dict(data=data, arr=arr, args=args, k=len(z0), nlp=nlp, vg=vg, post=post)


def to_z(ds: str, model: str, th: dict) -> np.ndarray:
    import jax.numpy as jnp
    from jax.flatten_util import ravel_pytree
    from numpyro.infer.util import unconstrain_fn
    th = {**th, "mu_y": th["mu"][0], "mu_pos": np.maximum(np.asarray(th["mu"], float)[1:], 1e-6)}
    names = [k for k in H._site_names(model) if k != "mu"] + ["mu_y", "mu_pos"]
    z = unconstrain_fn(H.nmodel, setup(ds, model)["args"], {}, {k: jnp.asarray(th[k]) for k in names})
    return np.asarray(ravel_pytree(z)[0])


def objective(s: dict, y: np.ndarray):
    def f(v):
        a, g = s["vg"](v, y)
        a, g = float(a), np.asarray(g, float)
        return (a, g) if np.isfinite(a) and np.isfinite(g).all() else (1e10, np.zeros_like(v))
    return f


def hessian(f, v: np.ndarray, h: float = 1e-4) -> np.ndarray:
    k = len(v)
    M = np.array([(f(v + h * e)[1] - f(v - h * e)[1]) / (2 * h) for e in np.eye(k)])
    return (M + M.T) / 2


def minimise(f, starts, maxiter: int = 1000):
    from scipy.optimize import minimize
    r = [minimize(f, s, jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, maxfun=2 * maxiter, maxcor=20)) for s in starts]
    return sorted(r, key=lambda q: q.fun)


def start_points(ds: str, model: str, rng, n: int) -> list[dict]:
    """Posterior draws of the unconstrained fits (signs made legal), generic dynamics, and the fits with means >= 0."""
    from .hier_check import _draw, _generic
    out = []
    for i in range(n):
        th = _draw(ds, model if i % 2 else (ON if model == HYB and i % 4 == 0 else model), rng)
        th.setdefault("G60", 0.1)
        th.setdefault("s", 0.5)
        if i % 3 == 1:
            th = _generic(th, i % 2)
        mu = np.array(th["mu"], float)
        mu[1:] = np.maximum(mu[1:], [0.1, 0.1, 0.05])
        th["mu"], th["tau"] = mu, np.clip(np.asarray(th["tau"], float), 0.02, 10)
        out.append(th)
    return out


def mode_job(a: tuple) -> tuple:
    ds, model = a
    f = CK / f"mode_{ds}_{model}.pkl"
    if f.exists():
        return ds, model, pickle.loads(f.read_bytes())
    warnings.simplefilter("ignore")
    t0, s = time.time(), setup(ds, model)
    rng = np.random.default_rng([SEED, 14, zlib.crc32(f"{ds}{model}".encode())])
    obj = objective(s, s["data"]["y"])
    Z = [to_z(ds, model, th) for th in start_points(ds, model, rng, N_STARTS)]
    Z = [z + (rng.normal(0, 1.0, len(z)) if i % 4 == 3 else 0) for i, z in enumerate(Z)]
    R = minimise(obj, Z)
    M = hessian(obj, R[0].x)
    w = np.linalg.eigvalsh(M)
    out = dict(z=R[0].x, H=M, nlp=float(R[0].fun), gaps=[float(r.fun - R[0].fun) for r in R], modes=[r.x for r in R[:6]],
               min_eig=float(w[0]), secs=time.time() - t0)
    f.write_bytes(pickle.dumps(out))
    return ds, model, out


def node_check(ds: str, model: str, fine: int = 48) -> dict:
    """The total log-likelihood at the mode with NG nodes and with many more (plan 10, addendum 2: must agree within 1 unit)."""
    global NG
    th, data, keep = mode_params(ds, model), setup(ds, model)["data"], NG
    out = {}
    try:
        for n in (keep, fine):
            NG = n
            out[n] = np.asarray(person_ll(data, th, model))
    finally:
        NG = keep
    d = out[keep] - out[fine]
    return dict(dataset=ds, model=model, nodes=keep, total=float(d.sum()), worst=float(np.abs(d).max()), n_over_01=int((np.abs(d) > 0.1).sum()))


def inv_hessian(M: np.ndarray, floor: float = 1e-2) -> np.ndarray:
    w, Q = np.linalg.eigh(M)
    return (Q / np.maximum(w, floor)) @ Q.T


def chain_job(a: tuple) -> tuple:
    """One NUTS chain, started at the best mode plus half a posterior SD of jitter, with the inverse Hessian as metric."""
    ds, model, chain, warm, samp, tag, drop = a
    f = CK / f"chain{tag}_{ds}_{model}_{chain}{'' if drop is None else f'_drop{drop}'}.pkl"
    if f.exists():
        return a, 0.0
    warnings.simplefilter("ignore")
    jax = H._jax()
    import jax.numpy as jnp
    from numpyro.infer import MCMC, NUTS
    t0 = time.time()
    s, md = setup(ds, model, drop), mode_job((ds, model))[2]
    C = inv_hessian(md["H"])
    rng = np.random.default_rng([SEED, 15, zlib.crc32(f"{ds}{model}{tag}{drop}".encode()), chain])
    z0 = md["z"] + 0.5 * np.linalg.cholesky(C) @ rng.standard_normal(s["k"])
    y = s["arr"]["y"]
    kern = NUTS(potential_fn=lambda v: s["nlp"](v, y), dense_mass=True, inverse_mass_matrix=jnp.asarray(C),
                target_accept_prob=0.95 if tag else 0.9, max_tree_depth=8)
    mc = MCMC(kern, num_warmup=warm, num_samples=samp, num_chains=1, progress_bar=False)
    mc.run(jax.random.PRNGKey(int(rng.integers(2**31))), init_params=jnp.asarray(z0), extra_fields=("diverging", "num_steps"))
    Z = np.asarray(mc.get_samples())
    ex = mc.get_extra_fields()
    post = {k: np.asarray(v) for k, v in s["post"](jnp.asarray(Z)).items() if k in H._site_names(model)}
    f.write_bytes(pickle.dumps(dict(post=post, diverging=np.asarray(ex["diverging"]), num_steps=np.asarray(ex["num_steps"]),
                                    secs=time.time() - t0)))
    return a, time.time() - t0


def merged(ds: str, model: str, tag: str = "", drop: int | None = None, chains: int = CHAINS) -> dict | None:
    fs = [CK / f"chain{tag}_{ds}_{model}_{c}{'' if drop is None else f'_drop{drop}'}.pkl" for c in range(chains)]
    if not all(f.exists() for f in fs):
        return None
    C = [pickle.loads(f.read_bytes()) for f in fs]
    o = dict(ds=ds, model=model, post={k: np.stack([c["post"][k] for c in C]) for k in C[0]["post"]},
             diverging=np.stack([c["diverging"] for c in C]), num_steps=np.stack([c["num_steps"] for c in C]),
             secs=max(c["secs"] for c in C))
    return o


def laplace_draws(ds: str, model: str, v: np.ndarray, M: np.ndarray, rng, n: int = 2000) -> dict:
    s = setup(ds, model)
    w, Q = np.linalg.eigh(M)
    Z = v + (rng.standard_normal((n, len(v))) / np.sqrt(np.maximum(w, 1e-2))) @ Q.T
    P = {k: np.asarray(a) for k, a in s["post"](Z).items() if k in H._site_names(model)}
    ok = np.all([np.isfinite(a).reshape(n, -1).all(1) for a in P.values()], 0)
    return {k: a[ok][None] for k, a in P.items()}


@lru_cache(maxsize=None)
def best(ds: str, model: str) -> tuple[dict, str]:
    """NUTS if it passed, else the longer retry if it passed, else the Laplace approximation at the best mode (reported as failed)."""
    last = None                                 # the failed run, kept for its diagnostics
    for tag, how in (("", "NUTS"), ("retry", "NUTS retry")):
        o = merged(ds, model, tag)
        if o is not None:
            last = o
            o["diag"] = H.diagnostics(o)
            if o["diag"]["passed"] or SMOKE:
                return o, how
    md = mode_job((ds, model))[2]
    post = laplace_draws(ds, model, md["z"], md["H"], np.random.default_rng([SEED, 16]))
    n = next(iter(post.values())).shape[1]
    return dict(ds=ds, model=model, post=post, diverging=np.zeros((1, n), bool), num_steps=np.zeros((1, n)),
                diag=last["diag"] if last is not None else None), "Laplace (NUTS failed)"


# ---------------------------------------------------------------------------------- derived quantities
def gains(post: dict) -> dict:
    """Per draw: population means of b, G60 and the gain of a 60 s rest after the first block of 10 sequences (ms)."""
    jax = H._jax()
    P = {k: v.reshape((-1,) + v.shape[2:]) for k, v in post.items()}
    EB = np.asarray(jax.jit(jax.vmap(lambda m, t, L: population_mean(m, t[:, None] * L)))(P["mu"], P["tau"], P["L_corr"]))
    u1 = (1 - np.exp(P["log_eta"])) ** 9
    G = P.get("G60", np.zeros(len(u1)))
    return dict(EB=EB, G60=G, ms=G * EB[:, 1] * u1 * 1000)


def pointwise(ds: str, model: str, post: dict, data: dict | None = None, chunk: int = 50) -> np.ndarray:
    jax = H._jax()
    data = data or setup(ds, model)["arr"]
    data = {k: data[k] for k in ARRAYS}
    P = {k: v.reshape((-1,) + v.shape[2:]) for k, v in post.items()}
    f = jax.jit(jax.vmap(lambda th: person_ll(data, th, model)))
    S = len(P["mu"])
    out = np.concatenate([np.asarray(f({k: v[i:i + chunk] for k, v in P.items()})) for i in range(0, S, chunk)])
    return out.reshape(post["mu"].shape[:2] + (-1,))


def truncated_b(mean: np.ndarray, V: np.ndarray, rng, K: int = 64) -> np.ndarray:
    """One draw per person of b = mean + V z given A, beta, omega > 0 (V upper triangular, (n, 4, 4)).
    Sequential sampling in the order omega, beta, A with importance weights, then one of K candidates is resampled."""
    from scipy.special import log_ndtr, ndtri_exp
    n = len(mean)
    z, lw = np.zeros((n, K, D)), np.zeros((n, K))
    for i in ORD:
        c = mean[:, None, i] + np.einsum("nj,nkj->nk", V[:, i, i + 1:], z[:, :, i + 1:])
        e = log_ndtr(c / V[:, i, i, None])
        z[:, :, i] = -ndtri_exp(np.log(rng.uniform(size=(n, K))) + e)
        if i != ORD[0]:
            lw += e
    z[:, :, 0] = rng.standard_normal((n, K))
    g = lw + rng.gumbel(size=(n, K))
    zz = z[np.arange(n), g.argmax(1)]
    b = mean + np.einsum("nij,nj->ni", V, zz)
    b[:, 1:] = np.maximum(b[:, 1:], 0.0)
    return b


def population_b(mu: np.ndarray, L_Sigma: np.ndarray, n: int, rng) -> np.ndarray:
    """n people from the truncated population."""
    P = np.eye(D)[::-1]                                        # V upper triangular with V V' = Sigma
    V = P @ np.linalg.cholesky(P @ (L_Sigma @ L_Sigma.T) @ P) @ P
    return truncated_b(np.tile(mu, (n, 1)), np.tile(V, (n, 1, 1)), rng, K=200)


def ar1_noise(data: dict, rho: float, rng) -> np.ndarray:
    xi = rng.standard_normal(data["y"].shape)
    e, blk = xi.copy(), data["block"]
    for k in range(1, data["T"]):
        e[:, k] = np.where(blk[:, k] == blk[:, k - 1], rho * e[:, k - 1] + np.sqrt(1 - rho**2) * xi[:, k], xi[:, k])
    return e


def ppc(ds: str, model: str, post: dict, n_draws: int = 200) -> np.ndarray:
    """Replicated data for the same people: b_i and sigma_i from their conditional posteriors (as src.hier.ppc)."""
    jax = H._jax()
    s = setup(ds, model)
    data, arr = s["data"], s["arr"]
    rng = np.random.default_rng([SEED, 17])
    P = {k: v.reshape((-1,) + v.shape[2:]) for k, v in post.items()}
    f = jax.jit(lambda th: _terms(arr, th, model)[:5])
    reps, n = [], data["n"]
    for i in rng.choice(len(P["mu"]), min(n_draws, len(P["mu"])), replace=False):
        th = {k: v[i] for k, v in P.items()}
        X, x, lq, mean, V = f(th)
        X, x, lq = np.asarray(X), np.asarray(x), np.asarray(lq)
        w = np.exp(lq - lq.max(1, keepdims=True))
        q = (w.cumsum(1) / w.sum(1, keepdims=True) > rng.uniform(size=(n, 1))).argmax(1)
        j = np.arange(n)
        m = np.stack([np.asarray(a)[j, q] for a in mean], 1)
        VV = np.zeros((n, D, D))
        for a in range(D):
            for b in range(a, D):
                VV[:, a, b] = np.asarray(V[a][b])[j, q]
        B = truncated_b(m, VV, rng)
        Y = np.einsum("ntd,nd->nt", X, B) + np.exp(x[j, q])[:, None] * ar1_noise(data, float(th["rho_ar"]), rng)
        reps.append(np.where(data["m"], Y, np.nan))
    return np.array(reps)


# ---------------------------------------------------------------------------------- recovery check
def simulate(data: dict, th: dict, world: str, rng) -> tuple[np.ndarray, float, float]:
    """Sequence times for the people of ``data`` from the truncated population; the true mean gain (ms) and mean G60."""
    n, sp = data["n"], S2.calibration()["spread"]["between_sd_log"]
    z = rng.standard_normal((n, 3)) * (1.0 if world == "gain, spread" else 0.0)
    G60 = float(th.get("G60", 0.0))
    eta = np.clip(np.exp(th["log_eta"] + sp["eta"] * z[:, 0]), 1e-9, 0.5)
    tau = np.clip(np.exp(th["log_tau_r"] + sp["tau_r"] * z[:, 1]), 0.5, 1000.0)
    g = np.full(n, G60)
    if world == "gain, spread":
        g = np.minimum(G60 * np.exp(sp["eta"] * z[:, 2] - sp["eta"] ** 2 / 2), 0.9)
    kappa, tau_c = (np.asarray(a) for a in H.offline_jax(g, float(th["s"]))) if G60 > 0 else (np.zeros(n), np.ones(n))
    col = lambda x: np.asarray(x, float)[:, None]
    X = np.asarray(H.states_fast(data, dict(eta=col(eta), kappa=col(kappa), tau_c=col(tau_c), a=float(np.exp(th["log_a"])),
                                            t1=col(tau), t2=col(tau * np.exp(th["log_rho"])), phi=float(th["phi"]),
                                            lam=float(np.exp(th["log_lam"])))))
    b = population_b(np.asarray(th["mu"]), np.asarray(th["tau"])[:, None] * np.asarray(th["L_corr"]), n, rng)
    sig = np.exp(th["m_sig"] + th["s_sig"] * rng.standard_normal(n))
    y = np.einsum("ntd,nd->nt", X, b) + sig[:, None] * ar1_noise(data, float(th["rho_ar"]), rng)
    return np.where(data["m"], y, 0.0), float((g * b[:, 1] * (1 - eta) ** 9 * 1000).mean()), float(g.mean())


def mode_params(ds: str, model: str) -> dict:
    md = mode_job((ds, model))[2]
    P = setup(ds, model)["post"](md["z"][None])
    return {k: np.asarray(P[k])[0] for k in H._site_names(model)}


def check_job(a: tuple) -> dict:
    ds, world, r = a
    f = CK / f"check_{ds}_{WORLDS.index(world)}_{r:02d}.json"
    if f.exists():
        return json.loads(f.read_text())
    warnings.simplefilter("ignore")
    t0 = time.time()
    rng = np.random.default_rng([SEED, 18, zlib.crc32(ds.encode()), WORLDS.index(world), r])
    th = mode_params(ds, ON if world == "no gain" else HYB)
    s = setup(ds, HYB)
    y, true_ms, true_G = simulate(s["data"], th, world, rng)
    from .hier_check import _generic
    st = {**th, "G60": max(float(th.get("G60", 0.05)), 0.01), "s": float(np.clip(th.get("s", 0.5), 0.02, 0.98))}
    z = to_z(ds, HYB, st)
    starts = [z, to_z(ds, HYB, _generic(st)), to_z(ds, HYB, _generic(st, 1)), mode_job((ds, HYB))[2]["z"]]
    starts += [z + rng.normal(0, 1.0, len(z)) for _ in range(4 if not SMOKE else 0)]
    obj = objective(s, y)
    R = minimise(obj, starts, 600)
    post = laplace_draws(ds, HYB, R[0].x, hessian(obj, R[0].x), rng)
    g = gains(post)
    q = lambda x: [float(v) for v in np.quantile(x[np.isfinite(x)], [0.05, 0.5, 0.95])]
    ms, G = q(g["ms"]), q(g["G60"])
    out = dict(dataset=ds, world=world, rep=r, true_ms=true_ms, est_ms=ms[1], ms_lo=ms[0], ms_hi=ms[2], true_G60=true_G,
               est_G60=G[1], G60_lo=G[0], G60_hi=G[2], starts_agree=int(sum(q_.fun < R[0].fun + 1 for q_ in R)),
               n_starts=len(R), seconds=round(time.time() - t0, 1))
    f.write_text(json.dumps(out))
    return out


# ---------------------------------------------------------------------------------- drivers
def _pool(fn, jobs: list, n: int, label: str) -> list:
    t0, out = time.time(), []
    print(f"[{label}] {len(jobs)} jobs on {n} workers", flush=True)
    with ProcessPoolExecutor(n) as ex:
        for i, fu in enumerate(as_completed([ex.submit(fn, j) for j in jobs]), 1):
            r = fu.result()
            out.append(r)
            el = time.time() - t0
            if i % max(1, len(jobs) // 40) == 0 or i == len(jobs):
                print(f"[{time.strftime('%H:%M:%S')}] {label} {i}/{len(jobs)}; elapsed {el / 60:.1f} min; "
                      f"ETA ~{el / i * (len(jobs) - i) / 60:.1f} min", flush=True)
    return out


BY_COST = ("gupta_rickard_2022", "gupta_rickard_2024", "das_2025_exp2", "openneuro_ds006502", "das_2025_exp1")


def run_modes(jobs: int) -> None:
    for ds, m, o in _pool(mode_job, [(ds, m) for ds in BY_COST if ds in DATASETS for m in (HYB, ON)], jobs, "modes"):
        print(f"  {ds} {m}: nlp {o['nlp']:.1f}; gaps {[round(g, 1) for g in o['gaps'][:8]]}; min eig {o['min_eig']:.3g}; "
              f"{o['secs'] / 60:.1f} min", flush=True)


def run_nuts(jobs: int) -> None:
    sets = [ds for ds in BY_COST if ds in DATASETS]
    _pool(chain_job, [(ds, m, c, *RUN, "", None) for ds in sets for m in (HYB, ON) for c in range(CHAINS)], jobs, "NUTS")
    bad = []
    for ds in sets:
        for m in (HYB, ON):
            d = H.diagnostics(merged(ds, m))
            print(f"  {ds} {m}: R-hat {d['max_rhat']:.3f}, ESS {d['min_ess_bulk']:.0f}, divergences {d['divergences']}, "
                  f"steps {d['mean_steps']:.0f}, {d['secs'] / 60:.1f} min", flush=True)
            if not d["passed"] and not SMOKE:
                bad.append((ds, m))
    if bad:
        _pool(chain_job, [(ds, m, c, 2000, 2000, "retry", None) for ds, m in bad for c in range(CHAINS)], jobs, "NUTS retry")


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser()
    for k in ("modes", "nuts", "loo", "check", "summarise"):
        ap.add_argument(f"--{k}", action="store_true")
    ap.add_argument("--jobs", type=int, default=N_JOBS)
    a = ap.parse_args(argv)
    CK.mkdir(parents=True, exist_ok=True)
    if a.modes:
        run_modes(a.jobs)
    if a.nuts:
        run_nuts(a.jobs)
    if a.check:
        _pool(check_job, [(ds, w, r) for ds in BY_COST if ds in DATASETS for r in range(REPS) for w in WORLDS], a.jobs, "check")
    if a.loo or a.summarise:
        from .hier_sign_report import loo_refits, summarise
        if a.loo:
            loo_refits(a.jobs)
        if a.summarise:
            summarise()


if __name__ == "__main__":
    main(sys.argv[1:])
