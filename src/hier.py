"""Task 4: hierarchical model of sequence times (analysis_plan/04_inference.md §4-7).

Person i, scored sequence k:  y_ik = x_k(theta, schedule_i)' b_i + e_ik
- x_k = (1, U, I, W): the Task 1 states (P is zero on scored sequences: first sequences are not scored);
- theta: dynamics shared by everyone (population level);
- b_i = (y_inf, A, beta, omega) ~ N(mu, Sigma): start, asymptote, RI weight, warm-up, per person;
- e_ik: AR(1) within blocks (correlation rho^g across a gap of g sequences), SD sigma_i,
  log sigma_i ~ N(m_sig, s_sig).
b_i is integrated out analytically (Woodbury on the whitened data); sigma_i by Gauss-Hermite quadrature.
The sampler (NUTS, NumPyro) therefore sees only population-level parameters, and the per-person
marginal log-likelihood is exact, which is what leave-one-participant-out needs.

Usage:
    python -m src.hier --prior-check                    # prior predictive check -> results/task4_prior_check.json
    python -m src.hier --fit gupta_rickard_2024 Hyb_RI2_R1 [--chains 4 --warmup 1000 --samples 1000]
    python -m src.hier --all [--jobs 8]                 # every data set x model, one process each
Posterior draws, pointwise log-likelihoods and diagnostics go to results/task4_ckpt/hier/ (git-ignored).
"""
from __future__ import annotations

import os

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
os.environ.setdefault("JAX_ENABLE_X64", "1")
try:                                    # float64 throughout (the Woodbury terms need it)
    import jax as _jax_mod
    _jax_mod.config.update("jax_enable_x64", True)
except ImportError:                     # the rest of the pipeline runs without JAX
    pass

import argparse
import json
import pickle
import subprocess
import sys
import time

import numpy as np

from .config import LOGS, RESULTS, SEED, SMOKE, save_json

DATASETS = ("gupta_rickard_2024", "gupta_rickard_2022", "das_2025_exp1", "das_2025_exp2", "openneuro_ds006502")
MODELS = ("On_RI2_R1", "Hyb_RI2_R1", "On_RI1_R1", "Hyb_RI1_R1")
OUT = RESULTS / "task4_ckpt" / "hier"
NQ = 8                      # adaptive Gauss-Hermite nodes (8 are accurate to < 1e-3 per person; see tests)
D = 4                               # random effects: y_inf, A, beta, omega
RE_NAMES = ("y_inf", "A", "beta", "omega")
#: Plan 04 §4 wrote mu ~ N((1, 1, 0, 0), (2, 2, 5, 2)). Its prior predictive rule (> 20% of draws with a group
#: mean outside [0.2, 10] s -> halve the mu widths once) fired on 10 Dec (38%), so the model uses half widths.
#: prior_check() reports both (results/task4_prior_check.json).
MU_PRIOR_PLANNED = (np.array([1.0, 1.0, 0.0, 0.0]), np.array([2.0, 2.0, 5.0, 2.0]))
MU_PRIOR = (MU_PRIOR_PLANNED[0], MU_PRIOR_PLANNED[1] / 2)
TAU_PRIOR = np.array([1.0, 1.0, 5.0, 1.0])
LOG_PRIORS = {  # name: (mean, sd, low, high) on the log scale
    "log_eta": (np.log(0.02), 1.5, np.log(1e-4), np.log(0.5)),
    "log_a": (np.log(0.02), 1.5, np.log(1e-3), np.log(0.95)),
    "log_tau_r": (np.log(20.0), 2.0, np.log(0.5), np.log(1000.0)),
    "log_rho": (np.log(10.0), 2.0, np.log(1.5), np.log(1000.0)),
    "log_lam": (np.log(2.0), 1.5, np.log(0.2), np.log(30.0)),
}
#: Plan 04 §4 asks for 4 chains x 1000/1000. Its compute rule (projected > 3 h for all fits -> 2 chains) fired on
#: 10 Dec (pilot: 1-6 s per iteration on the shared machine, 20 fits), so 2 chains are used; see the plan addendum.
CAP = dict(chains=2, warmup=1000, samples=1000) if not SMOKE else dict(chains=2, warmup=60, samples=60)


def spec(model: str) -> tuple[bool, bool]:
    """(two-timescale RI, offline learning)."""
    return model.split("_")[1] == "RI2", model.startswith("Hyb")


# ---------------------------------------------------------------------------------- data
def prepare(ds: str, n_max: int | None = None) -> dict:
    """Padded per-person arrays (n x T), with the same masking and QC as the pooled fits (src.refit.weighted)."""
    from .human import load
    from .refit import weighted
    d = load(ds, False)
    S, strata, train, test = weighted(d, "time", False)
    if n_max:
        S, strata = S[:n_max], strata[:n_max]
    n, T = len(S), max(len(s.y) for s in S)
    brk, pos, y, m, blk = np.zeros((n, T)), np.ones((n, T)), np.zeros((n, T)), np.zeros((n, T), bool), np.zeros((n, T), int)
    prev, gap = np.tile(np.arange(T), (n, 1)), np.zeros((n, T), int)
    for j, s in enumerate(S):
        L = len(s.y)
        brk[j, :L], pos[j, :L], y[j, :L], m[j, :L], blk[j, :L] = s.brk, s.pos, s.y, s.w > 0, s.block
        blk[j, L:] = -1 - np.arange(T - L)
        last, lb = -1, None
        for k in range(L):
            if not m[j, k]:
                continue
            if lb == s.block[k] and last >= 0:
                prev[j, k], gap[j, k] = last, k - last
            last, lb = k, s.block[k]
    out = dict(ds=ds, n=n, T=T, brk=brk, pos=pos, y=y, m=m, block=blk, prev=prev, gap=gap,
               labels=[s.label for s in S], cond=np.array(strata), first=np.r_[True, np.zeros(T - 1, bool)])
    out.update(block_arrays([len(s.y) for s in S], brk, blk))
    return out


def block_arrays(lengths, brk: np.ndarray, blk: np.ndarray) -> dict:
    """Per-person block structure for the closed-form states: block index and row-in-block of every
    sequence (n, T), and the rest before / number of rows in every block (n, B)."""
    n, T = brk.shape
    bidx, jin = np.zeros((n, T), int), np.zeros((n, T), float)
    starts = []
    for j, L in enumerate(lengths):
        new = np.r_[True, blk[j, 1:L] != blk[j, :L - 1]]
        st = np.flatnonzero(new)
        starts.append(st)
        b = np.cumsum(new) - 1
        bidx[j, :L] = b
        jin[j, :L] = np.arange(L) - st[b]
    B = max(len(st) for st in starts)
    bd, bl = np.zeros((n, B)), np.zeros((n, B))
    for j, (L, st) in enumerate(zip(lengths, starts)):
        bd[j, :len(st)] = brk[j, st]
        bl[j, :len(st)] = np.diff(np.r_[st, L])
    return dict(bidx=bidx, jin=jin, bd=bd, bl=bl)


# ---------------------------------------------------------------------------------- JAX core
def _jax():
    import jax
    jax.config.update("jax_enable_x64", True)
    return jax


def offline_jax(G60, s):
    import jax.numpy as jnp
    L0, Lcap = np.log(0.5), np.log(2000.0)
    f = -jnp.log1p(-G60 / 0.999)
    Lmax = jnp.where(f > 60.0 / 2000.0, jnp.log(60.0 / jnp.maximum(f, 1e-300)), Lcap)
    tau = jnp.exp(L0 + s * (Lmax - L0))
    kappa = jnp.minimum(G60 / (1 - jnp.exp(-60.0 / tau)), 0.999)
    return kappa, tau


def states(data: dict, p: dict):
    """X: (n, T, 4) = (1, U, I, W) for every person (scan over sequences, vectorised over people)."""
    import jax.numpy as jnp
    from jax import lax
    brk, pos = jnp.asarray(data["brk"].T), jnp.asarray(data["pos"].T)
    first = jnp.asarray(data["first"])
    n = brk.shape[1]
    eta, kappa, tau_c, a, t1, t2, phi, lam = (p[k] for k in ("eta", "kappa", "tau_c", "a", "t1", "t2", "phi", "lam"))

    def step(c, inp):
        u, i1, i2 = c
        d, ps, f = inp
        u = jnp.where(f, u, (1 - eta) * u)
        i1 = jnp.where(f, i1, i1 + a * (1 - i1))
        i2 = jnp.where(f, i2, i2 + a * (1 - i2))
        rest = d > 0
        u = jnp.where(rest, (1 - kappa * (1 - jnp.exp(-d / tau_c))) * u, u)
        i1 = jnp.where(rest, jnp.exp(-d / t1) * i1, i1)
        i2 = jnp.where(rest, jnp.exp(-d / t2) * i2, i2)
        I = (1 - phi) * i1 + phi * i2
        W = jnp.exp(-(ps - 1) / lam)
        return (u, i1, i2), jnp.stack([jnp.ones_like(u), u, I, W], -1)

    init = (jnp.ones(n), jnp.zeros(n), jnp.zeros(n))
    _, X = lax.scan(step, init, (brk, pos, first))
    return jnp.transpose(X, (1, 0, 2))


def states_fast(data: dict, p: dict):
    """As ``states``, in closed form within blocks plus a parallel affine scan over blocks.
    U at row j of block b: u_b (1 - eta)^j, with log u_b = sum_{c<=b} [log g(d_c) + L_{c-1} log(1 - eta)].
    v = 1 - I: v_b = (1 - r_b) + r_b (1 - a)^{L_{b-1}} v_{b-1}, r_b = exp(-d_b / tau), and v = v_b (1 - a)^j in the block."""
    import jax.numpy as jnp
    from jax import lax
    d, Lb = jnp.asarray(data["bd"]), jnp.asarray(data["bl"])
    bidx, jin, pos = jnp.asarray(data["bidx"]), jnp.asarray(data["jin"]), jnp.asarray(data["pos"])
    eta, kappa, tau_c, a, t1, t2, phi, lam = (p[k] for k in ("eta", "kappa", "tau_c", "a", "t1", "t2", "phi", "lam"))
    Lprev = jnp.concatenate([jnp.zeros((d.shape[0], 1)), Lb[:, :-1]], 1)
    logg = jnp.log1p(-kappa * (1 - jnp.exp(-d / tau_c)))
    logu = jnp.cumsum(logg + Lprev * jnp.log1p(-eta), axis=1)
    U = jnp.exp(jnp.take_along_axis(logu, bidx, 1) + jin * jnp.log1p(-eta))
    la = jnp.log1p(-a)
    q = jnp.exp(Lprev * la)

    def vstart(tau):
        r = jnp.exp(-d / tau)
        comb = lambda e, l: (e[0] * l[0], l[0] * e[1] + l[1])           # v -> beta v + alpha, earlier then later
        bc, ac = lax.associative_scan(comb, (r * q, 1 - r), axis=1)
        return bc + ac                                                  # v_0 = 1 (no inhibition at the start)

    v1 = jnp.take_along_axis(vstart(t1), bidx, 1) * jnp.exp(jin * la)
    v2 = jnp.take_along_axis(vstart(t2), bidx, 1) * jnp.exp(jin * la)
    I = (1 - phi) * (1 - v1) + phi * (1 - v2)
    W = jnp.exp(-(pos - 1) / lam)
    return jnp.stack([jnp.ones_like(U), U, I, W], -1)


def natural_params(th: dict, model: str) -> dict:
    import jax.numpy as jnp
    two, off = spec(model)
    if off:
        kappa, tau_c = offline_jax(th["G60"], th["s"])
    else:
        kappa, tau_c = 0.0, 1.0
    t1 = jnp.exp(th["log_tau_r"])
    return dict(eta=jnp.exp(th["log_eta"]), kappa=kappa, tau_c=tau_c, a=jnp.exp(th["log_a"]), t1=t1,
                t2=t1 * jnp.exp(th["log_rho"]) if two else t1, phi=th["phi"] if two else 0.0, lam=jnp.exp(th["log_lam"]))


def suff_stats(data: dict, X, rho_ar):
    """Whitened sufficient statistics per person: G (n,D,D), Sxy (n,D), Syy (n,), n_obs, log-Jacobian."""
    import jax.numpy as jnp
    y, m = jnp.asarray(data["y"]), jnp.asarray(data["m"], float)
    prev, gap = jnp.asarray(data["prev"]), jnp.asarray(data["gap"])
    has = gap > 0
    odd = (gap % 2) == 1
    r = jnp.where(has, jnp.where(odd & (rho_ar < 0), -1.0, 1.0) * jnp.abs(rho_ar) ** jnp.maximum(gap, 1), 0.0)
    c = jnp.sqrt(1 - r**2)
    Xp = jnp.take_along_axis(X, prev[..., None], axis=1)
    yp = jnp.take_along_axis(y, prev, axis=1)
    Xw = (X - r[..., None] * Xp) / c[..., None] * m[..., None]
    yw = (y - r * yp) / c * m
    G = jnp.einsum("ntd,nte->nde", Xw, Xw)
    Sxy = jnp.einsum("ntd,nt->nd", Xw, yw)
    Syy = jnp.sum(yw**2, 1)
    nobs = jnp.sum(m, 1)
    logc = jnp.sum(m * jnp.log(c), 1)
    return G, Sxy, Syy, nobs, logc


QUAD_INFLATE = 1.2      # node spread relative to the Gaussian approximation of the integrand (see adaptive_nodes)


def gh_nodes():
    """Raw Gauss-Hermite nodes t_k and log weights for integrals of f(t) exp(-t^2)."""
    t, w = np.polynomial.hermite.hermgauss(NQ)
    return t, np.log(w)


def adaptive_nodes(stats, mu, L_Sigma, m_sig, s_sig):
    """Person-specific quadrature over x = log sigma_i (adaptive Gauss-Hermite).

    The integrand L_i(e^x) N(x; m_sig, s_sig) is close to Gaussian in x. L_i alone peaks at
    x_hat = log(R_i / (n_i - D)) / 2 with SD about 1 / sqrt(2 (n_i - D)), where R_i is the residual sum of squares
    after integrating b_i (computed at sigma = exp(m_sig)). Combined with the prior factor, this gives a centre c_i and a
    scale v_i; the nodes are x_ik = c_i + sqrt(2) * QUAD_INFLATE * v_i * t_k. Returns (x, log weights), both (n, Q), with
    log integral = logsumexp_k(log L_i(e^x_ik) + lw_ik).
    (Version 1 used fixed nodes m_sig + s_sig * sqrt(2) t_k; that was inaccurate by up to 4 log units per person.)"""
    import jax.numpy as jnp
    _, _, _, nobs, _ = stats
    R = _resid_ss(stats, mu, L_Sigma, jnp.exp(2 * m_sig))
    dof = jnp.maximum(nobs - D, 1.0)
    xh = 0.5 * jnp.log(jnp.maximum(R, 1e-12) / dof)
    ph = 2.0 * dof                                              # precision of the L_i peak in x
    pp = 1.0 / s_sig**2
    v = 1.0 / jnp.sqrt(ph + pp)
    c = (xh * ph + m_sig * pp) / (ph + pp)
    t, lw = gh_nodes()
    sc = np.sqrt(2.0) * QUAD_INFLATE * v                        # (n,)
    x = c[:, None] + sc[:, None] * jnp.asarray(t)[None]
    lprior = -0.5 * ((x - m_sig) / s_sig) ** 2 - jnp.log(s_sig) - 0.5 * np.log(2 * np.pi)
    lwq = jnp.asarray(lw)[None] + jnp.asarray(t)[None] ** 2 + jnp.log(sc)[:, None] + lprior
    return x, lwq


def _resid_ss(stats, mu, L_Sigma, sig2):
    """R_i = residual sum of squares after integrating b_i, at one sigma^2 (n,)."""
    import jax.numpy as jnp
    from jax.scipy.linalg import solve_triangular
    G, Sxy, Syy, nobs, logc = stats
    Linv = solve_triangular(L_Sigma, jnp.eye(D), lower=True)
    Sinv = Linv.T @ Linv
    h = Sxy - jnp.einsum("nde,e->nd", G, mu)
    rr = Syy - 2 * Sxy @ mu + jnp.einsum("d,nde,e->n", mu, G, mu)
    A = sig2 * Sinv[None] + G
    return rr - jnp.einsum("nd,nd->n", h, jnp.linalg.solve(A, h[..., None])[..., 0])


def person_ll_nodes(stats, mu, L_Sigma, x):
    """log p(y_i | sigma_i = exp(x_iq), population) for every person and node: (n, Q)."""
    import jax.numpy as jnp
    from jax.scipy.linalg import solve_triangular
    G, Sxy, Syy, nobs, logc = stats
    sig2 = jnp.exp(2 * x)                                                     # (n, Q)
    Linv = solve_triangular(L_Sigma, jnp.eye(D), lower=True)
    Sinv = Linv.T @ Linv
    logdetS = 2 * jnp.sum(jnp.log(jnp.diag(L_Sigma)))
    h = Sxy - jnp.einsum("nde,e->nd", G, mu)
    rr = Syy - 2 * Sxy @ mu + jnp.einsum("d,nde,e->n", mu, G, mu)
    A = sig2[..., None, None] * Sinv[None, None] + G[:, None]                 # (n, Q, D, D)
    # unrolled D x D Cholesky and forward substitution (much faster than batched LAPACK calls on CPU)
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
    logdet = (nobs[:, None] - D) * jnp.log(sig2) + logdetS + logdetA
    return -0.5 * (nobs[:, None] * np.log(2 * np.pi) + logdet + quad) - logc[:, None]


def person_ll(data, th: dict, model: str):
    """Per-person marginal log-likelihood (n,)."""
    from jax.scipy.special import logsumexp
    X = states_fast(data, natural_params(th, model))
    st = suff_stats(data, X, th["rho_ar"])
    L_Sigma = th["tau"][:, None] * th["L_corr"]
    x, lwq = adaptive_nodes(st, th["mu"], L_Sigma, th["m_sig"], th["s_sig"])
    llq = person_ll_nodes(st, th["mu"], L_Sigma, x)
    return logsumexp(llq + lwq, axis=1)


# ---------------------------------------------------------------------------------- NumPyro model
def nmodel(data, model: str, pos: bool = False, ll_fn=None):
    """``pos``: population means of A, beta and omega >= 0 (used only by src.hier_pos).
    ``ll_fn``: another per-person likelihood with the same parameters (src.hier_sign: person effects >= 0)."""
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist
    two, off = spec(model)
    th = {}
    if off:
        th["G60"] = numpyro.sample("G60", dist.Uniform(0.0, 0.998))
        th["s"] = numpyro.sample("s", dist.Uniform(0.0, 1.0))
    names = ["log_eta", "log_a", "log_tau_r"] + (["log_rho"] if two else []) + ["log_lam"]
    for k in names:
        mu_, sd_, lo, hi = LOG_PRIORS[k]
        th[k] = numpyro.sample(k, dist.TruncatedNormal(mu_, sd_, low=lo, high=hi))
    if two:
        th["phi"] = numpyro.sample("phi", dist.Uniform(0.0, 1.0))
    if pos:
        m0, sd0 = (jnp.asarray(q) for q in MU_PRIOR)
        mu_y = numpyro.sample("mu_y", dist.Normal(m0[0], sd0[0]))
        mu_pos = numpyro.sample("mu_pos", dist.TruncatedNormal(m0[1:], sd0[1:], low=0.0).to_event(1))
        th["mu"] = jnp.concatenate([mu_y[None], mu_pos])
    else:
        th["mu"] = numpyro.sample("mu", dist.Normal(jnp.asarray(MU_PRIOR[0]), jnp.asarray(MU_PRIOR[1])).to_event(1))
    th["tau"] = numpyro.sample("tau", dist.HalfNormal(jnp.asarray(TAU_PRIOR)).to_event(1))
    th["L_corr"] = numpyro.sample("L_corr", dist.LKJCholesky(D, 2.0))
    th["m_sig"] = numpyro.sample("m_sig", dist.Normal(np.log(0.3), 1.0))
    th["s_sig"] = numpyro.sample("s_sig", dist.HalfNormal(1.0))
    th["rho_ar"] = numpyro.sample("rho_ar", dist.Uniform(-0.5, 0.95))
    numpyro.factor("ll", (ll_fn or person_ll)(data, th, model).sum())


def drop_person(data: dict, i: int) -> dict:
    """The data without participant i (exact leave-one-out refits)."""
    keep = np.arange(data["n"]) != i
    out = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == data["n"] and k != "first" else v)
           for k, v in data.items()}
    out["labels"] = [l for j, l in enumerate(data["labels"]) if j != i]
    out["n"] = data["n"] - 1
    return out


def _site_names(model: str) -> list[str]:
    two, off = spec(model)
    return ((["G60", "s"] if off else []) + ["log_eta", "log_a", "log_tau_r"] + (["log_rho"] if two else []) + ["log_lam"]
            + (["phi"] if two else []) + ["mu", "tau", "L_corr", "m_sig", "s_sig", "rho_ar"])


def fit(ds: str, model: str, chains: int, warmup: int, samples: int, seed: int = 0, drop: int | None = None,
        tag: str = "", n_max: int | None = None) -> dict:
    """NUTS fit; ``drop``: leave participant index out (exact LOO refit)."""
    jax = _jax()
    import numpyro
    from numpyro.infer import MCMC, NUTS, init_to_median
    OUT.mkdir(parents=True, exist_ok=True)
    data = prepare(ds, n_max)
    if drop is not None:
        data = drop_person(data, drop)
    t0 = time.time()
    init = init_to_median(num_samples=15)
    first = load_fit(ds, model) if tag.startswith("retry") else None
    if first is not None:           # plan 04 addendum item 5: retries start every chain at the first run's best draw
        from numpyro.infer import init_to_value
        tot = first["ll"].sum(-1).ravel()
        i = int(np.argmax(tot))
        init = init_to_value(values={k: v.reshape((-1,) + v.shape[2:])[i] for k, v in first["post"].items()})
    target = float(os.environ.get("HIER_TARGET", CAP_TARGET.get(tag, 0.9)))      # addendum 9: reduced G&R 2022 retries
    kern = NUTS(nmodel, target_accept_prob=target, dense_mass=True, max_tree_depth=8, init_strategy=init)
    mc = MCMC(kern, num_warmup=warmup, num_samples=samples, num_chains=chains, chain_method="sequential", progress_bar=PROGRESS)
    mc.run(jax.random.PRNGKey(SEED % 2**31 + seed), data, model, extra_fields=("diverging", "num_steps"))
    post = {k: np.asarray(v) for k, v in mc.get_samples(group_by_chain=True).items()}
    ex = mc.get_extra_fields(group_by_chain=True)
    secs = time.time() - t0
    out = dict(post=post, diverging=np.asarray(ex["diverging"]), num_steps=np.asarray(ex["num_steps"]), secs=secs,
               ds=ds, model=model, n=data["n"], labels=data["labels"], cond=data["cond"], chains=chains, warmup=warmup,
               samples=samples, drop=drop)
    if drop is None:
        out["ll"] = pointwise_ll(data, model, post)
    return out


CAP_TARGET = {"retry": 0.95}
PROGRESS = os.environ.get("HIER_PROGRESS", "1") == "1"         # tqdm bars in the per-fit logs (results/logs/task4_hier_*.log)


def pointwise_ll(data: dict, model: str, post: dict, chunk: int = 50) -> np.ndarray:
    """(chains, draws, n) per-person marginal log-likelihood."""
    jax = _jax()
    flat = {k: v.reshape((-1,) + v.shape[2:]) for k, v in post.items()}
    S = len(next(iter(flat.values())))
    f = jax.jit(jax.vmap(lambda th: person_ll(data, th, model)))
    out = np.concatenate([np.asarray(f({k: v[i:i + chunk] for k, v in flat.items()})) for i in range(0, S, chunk)])
    c = next(iter(post.values())).shape[:2]
    return out.reshape(c + (data["n"],))


def path(ds: str, model: str, tag: str = "") -> "Path":
    return OUT / f"{ds}__{model}{('__' + tag) if tag else ''}.npz"


def merge_chains(ds: str, model: str, parts: list[str], tag: str) -> dict:
    """Join single-chain fits run as separate processes (addendum 9) into one fit with recomputed diagnostics."""
    fs = [load_fit(ds, model, t) for t in parts]
    o = dict(fs[0])
    o["post"] = {k: np.concatenate([f["post"][k] for f in fs], axis=0) for k in fs[0]["post"]}
    for k in ("diverging", "num_steps", "ll"):
        o[k] = np.concatenate([f[k] for f in fs], axis=0)
    o["chains"], o["secs"] = sum(f["chains"] for f in fs), max(f["secs"] for f in fs)
    o["diag"] = diagnostics(o)
    save_fit(o, tag)
    return o


def save_fit(o: dict, tag: str = "") -> None:
    import pickle
    path(o["ds"], o["model"], tag).with_suffix(".pkl").write_bytes(pickle.dumps(o))


def load_fit(ds: str, model: str, tag: str = "") -> dict | None:
    import pickle
    f = path(ds, model, tag).with_suffix(".pkl")
    return pickle.loads(f.read_bytes()) if f.exists() else None


# ---------------------------------------------------------------------------------- diagnostics
def diagnostics(o: dict) -> dict:
    import arviz_stats as azs
    import xarray as xr
    rows = {}
    for k, v in o["post"].items():
        if k == "L_corr":                        # correlations from the Cholesky factor (its upper triangle is all 0)
            C = np.einsum("...ik,...jk->...ij", v, v)
            il = np.tril_indices(D, -1)
            v = C[..., il[0], il[1]]
        v = v.reshape(v.shape[:2] + (-1,))
        for j in range(v.shape[2]):
            a = xr.DataArray(v[..., j], dims=("chain", "draw"))
            nm = k if v.shape[2] == 1 else f"{k}[{j}]"
            rows[nm] = dict(rhat=float(azs.rhat(a)), ess_bulk=float(azs.ess(a, method="bulk")),
                            ess_tail=float(azs.ess(a, method="tail")))
    div = int(o["diverging"].sum())
    n_draws = int(o["diverging"].size)
    vals = lambda key: np.array([r[key] for r in rows.values()], float)
    rh = float(np.max(np.where(np.isfinite(vals("rhat")), vals("rhat"), np.inf)))     # NaN counts as a failure
    eb = float(np.min(np.where(np.isfinite(vals("ess_bulk")), vals("ess_bulk"), 0.0)))
    et = float(np.min(np.where(np.isfinite(vals("ess_tail")), vals("ess_tail"), 0.0)))
    return dict(max_rhat=rh, min_ess_bulk=eb, min_ess_tail=et, divergences=div, draws=n_draws,
                passed=bool(rh < 1.01 and eb > 400 and div < 0.01 * n_draws), per_param=rows,
                mean_steps=float(o["num_steps"].mean()), secs=o["secs"], version=DIAG_VERSION)


DIAG_VERSION = 2          # 2: R-hat of L_corr on the correlations (version 1 used the zero upper triangle, giving NaN)


def refresh_diagnostics() -> int:
    """Recompute stored diagnostics written by an older version of ``diagnostics``. Returns the number updated."""
    k = 0
    for f in sorted(OUT.glob("*.pkl")):
        if "__drop" in f.name or "__laplace" in f.name:
            continue
        o = pickle.loads(f.read_bytes())
        if o.get("method") != "SVI" and o.get("diag", {}).get("version") != DIAG_VERSION:
            o["diag"] = diagnostics(o)
            f.write_bytes(pickle.dumps(o))
            k += 1
    return k


# ---------------------------------------------------------------------------------- derived quantities
def derived(o: dict) -> dict:
    """Per-draw G10, G60 (fraction) and gains in ms (Task 2 definition: rest after the first block of 10)."""
    p = {k: v.reshape((-1,) + v.shape[2:]) for k, v in o["post"].items()}
    eta = np.exp(p["log_eta"])
    A = p["mu"][:, 1]
    u1 = (1 - eta) ** 9
    out = dict(muA_u1_ms=A * u1 * 1000)
    if "G60" in p:
        from .models import offline_coords
        kt = np.array([offline_coords(g, s)[:2] for g, s in zip(p["G60"], p["s"])])
        for Dr in (10, 60):
            G = kt[:, 0] * (1 - np.exp(-Dr / kt[:, 1]))
            out[f"G{Dr}"] = G
            out[f"G{Dr}_ms"] = G * A * u1 * 1000
        out["tau_c"], out["kappa"] = kt[:, 1], kt[:, 0]
    return out


def prior_gains(n: int = 20000) -> dict:
    """Prior draws of G10 and G60 (fraction): G60 ~ U(0, 0.998), s ~ U(0, 1)."""
    from .models import offline_coords
    rng = np.random.default_rng(SEED + 4)
    G60, s = rng.uniform(0, 0.998, n), rng.uniform(0, 1, n)
    kt = np.array([offline_coords(g, s_)[:2] for g, s_ in zip(G60, s)])
    return {f"G{Dr}": kt[:, 0] * (1 - np.exp(-Dr / kt[:, 1])) for Dr in (10, 60)}


# ---------------------------------------------------------------------------------- posterior predictive
def ppc(o: dict, data: dict, n_draws: int = 200, seed: int = 0) -> dict:
    """Replicated data for the same people (b_i and sigma_i from their conditional posteriors).
    Returns replicated per-person arrays for the statistics computed in src/task4_report.py."""
    jax = _jax()
    import jax.numpy as jnp
    rng = np.random.default_rng(SEED + seed)
    flat = {k: v.reshape((-1,) + v.shape[2:]) for k, v in o["post"].items()}
    S = len(flat["mu"])
    idx = rng.choice(S, min(n_draws, S), replace=False)
    model = o["model"]

    @jax.jit
    def one(th):
        X = states_fast(data, natural_params(th, model))
        st = suff_stats(data, X, th["rho_ar"])
        L_Sigma = th["tau"][:, None] * th["L_corr"]
        x, lwq = adaptive_nodes(st, th["mu"], L_Sigma, th["m_sig"], th["s_sig"])
        llq = person_ll_nodes(st, th["mu"], L_Sigma, x)
        return X, st, llq + lwq, x

    reps = []
    for i in idx:
        th = {k: jnp.asarray(v[i]) for k, v in flat.items()}
        X, (G, Sxy, Syy, nobs, logc), w, xq = (np.asarray(a) if not isinstance(a, tuple) else tuple(np.asarray(b) for b in a)
                                               for a in one(th))
        mu, L_S = np.asarray(th["mu"]), np.asarray(th["tau"])[:, None] * np.asarray(th["L_corr"])
        Sinv = np.linalg.inv(L_S @ L_S.T)
        w = np.exp(w - w.max(1, keepdims=True))
        w /= w.sum(1, keepdims=True)
        q = np.array([rng.choice(NQ, p=wi) for wi in w])
        sig2 = np.exp(2 * xq[np.arange(data["n"]), q])
        rho = float(th["rho_ar"])
        B = np.empty((data["n"], D))
        for j in range(data["n"]):
            Aj = sig2[j] * Sinv + G[j]
            h = Sxy[j] - G[j] @ mu
            cov = sig2[j] * np.linalg.inv(Aj)
            B[j] = rng.multivariate_normal(mu + np.linalg.solve(Aj, h), (cov + cov.T) / 2)
        xi = rng.standard_normal(data["y"].shape)
        e = np.empty_like(xi)
        e[:, 0] = xi[:, 0]
        blk = data["block"]
        for k in range(1, data["T"]):
            same = blk[:, k] == blk[:, k - 1]
            e[:, k] = np.where(same, rho * e[:, k - 1] + np.sqrt(1 - rho**2) * xi[:, k], xi[:, k])
        mean_y = np.einsum("ntd,nd->nt", X, B)
        reps.append(np.where(data["m"], mean_y + np.sqrt(sig2)[:, None] * e, np.nan))
    return dict(Y=np.array(reps), draws=idx)


# ---------------------------------------------------------------------------------- Laplace fallback (plan §4)
def laplace(ds: str, model: str, steps: int = 6000, draws: int = 2000, seed: int = 0) -> dict:
    """Mode plus inverse Hessian in the unconstrained space (numpyro AutoLaplaceApproximation), sampled and mapped back.
    Used only for fits that fail NUTS diagnostics twice; reported as 'Laplace'."""
    jax = _jax()
    import numpyro
    from numpyro.infer import SVI, Trace_ELBO
    from numpyro.infer.autoguide import AutoLaplaceApproximation
    data = prepare(ds, 12 if SMOKE else None)
    t0 = time.time()
    guide = AutoLaplaceApproximation(nmodel)
    svi = SVI(nmodel, guide, numpyro.optim.Adam(0.01), Trace_ELBO())
    res = svi.run(jax.random.PRNGKey(SEED + seed), steps, data, model, progress_bar=False)
    smp = guide.sample_posterior(jax.random.PRNGKey(SEED + seed + 1), res.params, sample_shape=(draws,))
    post = {k: np.asarray(v)[None] for k, v in smp.items() if k in _site_names(model)}
    o = dict(post=post, diverging=np.zeros((1, draws), bool), num_steps=np.zeros((1, draws)), secs=time.time() - t0, ds=ds,
             model=model, n=data["n"], labels=data["labels"], cond=data["cond"], chains=1, warmup=0, samples=draws, drop=None,
             method="Laplace", final_loss=float(res.losses[-1]))
    o["ll"] = pointwise_ll(data, model, post)
    return o


# ---------------------------------------------------------------------------------- SVI fallback (plan §4, addendum 6)
#: The secondary pair (one-timescale RI) is fitted by SVI with a full-rank Gaussian guide, as plan 04 §4 allows when NUTS is
#: too slow; the primary pair (two-timescale RI) keeps NUTS.
SVI_MODELS = ("On_RI1_R1", "Hyb_RI1_R1")
SVI_STEPS = 10000 if not SMOKE else 500


def svi_fit(ds: str, model: str, draws: int = 2000, seed: int = 0, n_restarts: int = 3, drop: int | None = None) -> dict:
    """Full-rank Gaussian variational posterior in the unconstrained space (AutoMultivariateNormal), best of a few restarts."""
    jax = _jax()
    import numpyro
    from numpyro.infer import SVI, Trace_ELBO, init_to_median
    from numpyro.infer.autoguide import AutoMultivariateNormal
    data = prepare(ds, 12 if SMOKE else None)
    if drop is not None:
        data = drop_person(data, drop)
    t0 = time.time()
    best = None
    for r in range(n_restarts):
        guide = AutoMultivariateNormal(nmodel, init_loc_fn=init_to_median(num_samples=15))
        svi = SVI(nmodel, guide, numpyro.optim.ClippedAdam(step_size=0.005, clip_norm=10.0), Trace_ELBO(num_particles=2))
        res = svi.run(jax.random.PRNGKey(SEED + seed + 100 * r), SVI_STEPS, data, model, progress_bar=False)
        loss = float(np.mean(np.asarray(res.losses)[-500:]))
        print(f"  SVI restart {r}: final loss {loss:.1f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if best is None or loss < best[0]:
            best = (loss, guide, res.params, np.asarray(res.losses))
    loss, guide, params, losses = best
    smp = guide.sample_posterior(jax.random.PRNGKey(SEED + seed + 1), params, sample_shape=(draws,))
    post = {k: np.asarray(v)[None] for k, v in smp.items() if k in _site_names(model)}
    o = dict(post=post, diverging=np.zeros((1, draws), bool), num_steps=np.zeros((1, draws)), secs=time.time() - t0, ds=ds,
             model=model, n=data["n"], labels=data["labels"], cond=data["cond"], chains=1, warmup=0, samples=draws, drop=None,
             method="SVI", final_loss=loss, losses=losses[::50])
    if drop is not None:
        o["drop"] = drop
        return o
    o["ll"] = pointwise_ll(data, model, post)
    tail = losses[-2000:]
    o["diag"] = dict(method="SVI", passed=True, max_rhat=np.nan, min_ess_bulk=np.nan, min_ess_tail=np.nan, divergences=0,
                     draws=draws, mean_steps=np.nan, secs=o["secs"], final_loss=loss,
                     loss_drift_last2000=float(np.mean(tail[-500:]) - np.mean(tail[:500])), version=DIAG_VERSION, per_param={})
    return o


# ---------------------------------------------------------------------------------- exact LOO refits (plan §5)
LOO_CAP = dict(chains=2, warmup=500, samples=500) if not SMOKE else dict(chains=1, warmup=50, samples=50)


def high_k(ds: str, model: str, o: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """PSIS Pareto-k per participant and the (up to 5) indices with k > 0.7, worst first."""
    import arviz_base as az
    import arviz_stats as azs
    o = o or best_fit(ds, model)[0]
    dt = az.from_dict({"posterior": {"G": o["ll"][..., 0]}, "log_likelihood": {"y": o["ll"]}}, dims={"y": ["person"]})
    k = np.asarray(azs.loo(dt, pointwise=True).pareto_k)
    bad = np.argsort(-k)
    bad = bad[k[bad] > 0.7][:5]
    return k, bad


def best_fit(ds: str, model: str) -> tuple[dict | None, str]:
    """The fit used for inference: NUTS, else the NUTS retry, else the Laplace fallback (plan §4)."""
    o = load_fit(ds, model)
    if o is None:
        return None, "missing"
    if o.get("method") == "SVI":
        return o, "SVI (plan fallback, secondary pair)"
    if o["diag"]["passed"]:
        return o, "NUTS"
    r = load_fit(ds, model, "retry")
    if r is not None and r["diag"]["passed"]:
        return r, "NUTS retry"
    la = load_fit(ds, model, "laplace")
    if la is not None:
        return la, "Laplace (NUTS failed twice)"
    return (r or o), "NUTS, failed diagnostics"


def run_fallbacks_and_loo(jobs: int, ready_only: bool = False, reverse: bool = False) -> None:
    """After run_all: Laplace for fits that failed twice, then exact LOO refits for high Pareto-k participants.
    ``ready_only``: only refits for fits that already passed (used to start them while NUTS retries still run)."""
    for ds in DATASETS if not ready_only else ():
        for m in MODELS:
            o, how = best_fit(ds, m)
            if how == "NUTS, failed diagnostics" and load_fit(ds, m, "retry") is not None and load_fit(ds, m, "laplace") is None:
                print(f"[hier] Laplace fallback for {ds} {m}", flush=True)
                save_fit(laplace(ds, m), "laplace")
    todo = []
    for ds in DATASETS:
        for m in MODELS:
            o, how = best_fit(ds, m)
            if o is None or how.startswith("Laplace") or (ready_only and "failed" in how):
                continue
            k, bad = high_k(ds, m, o)
            todo += [(ds, m, int(i)) for i in bad if load_fit(ds, m, f"drop{int(i)}") is None]
    print(f"[hier] {len(todo)} exact LOO refits", flush=True)
    from .simulate2 import stop_time
    stop = stop_time("task4_loo")                # clock-based stop rule (plan 04 addendum 11); None on a clean clone
    procs, q = [], list(todo)[::-1] if reverse else list(todo)
    while q or procs:
        if q and stop is not None and time.time() > stop:
            print(f"[hier] stop time reached; {len(q)} refits not started (their participants keep PSIS values, flagged)", flush=True)
            q = []
        while q and len(procs) < jobs:
            ds, m, i = q.pop(0)
            lf = LOGS / f"task4_hier_{ds}_{m}_drop{i}.log"
            if reverse and lf.exists():          # a second worker takes the queue from the end and skips started refits
                continue
            log = open(lf, "w")
            cmd = [sys.executable, "-m", "src.hier", "--fit", ds, m, "--drop", str(i), "--chains", str(LOO_CAP["chains"]),
                   "--warmup", str(LOO_CAP["warmup"]), "--samples", str(LOO_CAP["samples"])]
            procs.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log))
        time.sleep(5)
        for pr in list(procs):
            if pr[0].poll() is not None:
                procs.remove(pr)
                pr[1].close()


def exact_elpd_i(ds: str, model: str, i: int) -> float | None:
    """log p(y_i | y_-i) from the refit without participant i."""
    o = load_fit(ds, model, f"drop{i}")
    if o is None:
        return None
    jax = _jax()
    data = prepare(ds, 12 if SMOKE else None)
    one = {k: (v[i:i + 1] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == data["n"] and k != "first" else v)
           for k, v in data.items()}
    one["labels"] = data["labels"][i:i + 1]
    one["n"] = 1
    ll = pointwise_ll(one, model, o["post"])[..., 0].ravel()
    return float(np.logaddexp.reduce(ll) - np.log(ll.size))


# ---------------------------------------------------------------------------------- prior predictive check
def prior_check(n_draws: int = 500, n_people: int = 40) -> dict:
    """Plan §4: the check at the planned mu widths and, because its rule fired, at the halved widths used."""
    out = dict(planned=_prior_check(MU_PRIOR_PLANNED, n_draws, n_people), used=_prior_check(MU_PRIOR, n_draws, n_people))
    out["rule"] = "plan 04 §4: if > 20% of draws give a group mean outside [0.2, 10] s, halve the mu prior widths once"
    out["rule_triggered_at_planned"] = out["planned"]["share_draws_mean_outside"] > 0.20
    out["mu_prior_used"] = dict(mean=MU_PRIOR[0].tolist(), sd=MU_PRIOR[1].tolist())
    save_json("task4_prior_check.json", out)
    return out


def _prior_check(mu_prior, n_draws: int, n_people: int) -> dict:
    """Prior draws simulate the G&R 2024 schedules for 40 people (10 per group)."""
    jax = _jax()
    import jax.numpy as jnp
    from scipy.stats import truncnorm
    data = prepare("gupta_rickard_2024")
    rng = np.random.default_rng(SEED + 5)
    conds = np.unique(data["cond"])
    pick = np.concatenate([rng.choice(np.flatnonzero(data["cond"] == c), n_people // len(conds), replace=False) for c in conds])
    sub = {k: (v[pick] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == data["n"] and k != "first" else v)
           for k, v in data.items()}
    sub["n"] = len(pick)
    model = "Hyb_RI2_R1"
    f = jax.jit(lambda th: states_fast(sub, natural_params(th, model)))
    stats = []
    for i in range(n_draws):
        th = {k: float(truncnorm.rvs((lo - m_) / s_, (hi - m_) / s_, loc=m_, scale=s_, random_state=rng))
              for k, (m_, s_, lo, hi) in LOG_PRIORS.items()}
        th.update(G60=rng.uniform(0, 0.998), s=rng.uniform(), phi=rng.uniform(), rho_ar=rng.uniform(-0.5, 0.95))
        mu = rng.normal(mu_prior[0], mu_prior[1])
        tau = np.abs(rng.normal(0, TAU_PRIOR))
        b = mu + tau * rng.standard_normal((sub["n"], D))          # (LKJ correlation set to identity here)
        sig = np.exp(rng.normal(np.log(0.3), 1.0) + abs(rng.normal(0, 1.0)) * rng.standard_normal(sub["n"]))
        X = np.asarray(f({k: jnp.asarray(v) for k, v in th.items()}))
        Y = np.einsum("ntd,nd->nt", X, b) + sig[:, None] * rng.standard_normal(X.shape[:2])
        Y = np.where(sub["m"], Y, np.nan)
        blk = sub["block"]
        firstb = float(np.nanmean([np.nanmean(np.where(blk[j] == blk[j][sub["m"][j]].min(), Y[j], np.nan)) for j in range(sub["n"])]))
        last = [np.nanmean(np.where(blk[j] == blk[j][sub["m"][j]].max(), Y[j], np.nan)) for j in range(sub["n"])]
        gm = np.nanmean(Y, 0)
        stats.append(dict(first_block=firstb, last_block=float(np.nanmean(last)),
                          frac_out=float(np.mean((gm[np.isfinite(gm)] < 0.2) | (gm[np.isfinite(gm)] > 10)))))
    df = __import__("pandas").DataFrame(stats)
    out = dict(n_draws=n_draws, n_people=int(sub["n"]),
               first_block_q=df.first_block.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(3).tolist(),
               last_block_q=df.last_block.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(3).tolist(),
               share_draws_mean_outside=float((df.frac_out > 0.5).mean()),
               mean_share_points_outside=float(df.frac_out.mean()),
               note="LKJ correlations set to 0 in these prior draws; the quantiles are of the group mean sequence time (s); "
                    "a draw is 'outside' if most of its group-mean points are outside [0.2, 10] s")
    return out


# ---------------------------------------------------------------------------------- driver
def _fit_cli(ds: str, model: str, chains: int, warmup: int, samples: int, tag: str, drop: int | None, seed: int = 0) -> None:
    if model in SVI_MODELS and drop is not None:   # exact LOO refit of an SVI fit: also SVI
        o = svi_fit(ds, model, drop=drop)
        print(f"{ds} {model} drop {drop}: SVI {o['secs'] / 60:.1f} min", flush=True)
        save_fit(o, f"drop{drop}")
        return
    if model in SVI_MODELS:
        if tag:                                     # SVI fits are not retried with NUTS settings
            return
        o = svi_fit(ds, model)
        print(f"{ds} {model}: SVI {o['secs'] / 60:.1f} min; final loss {o['final_loss']:.1f}; "
              f"drift over the last 2000 steps {o['diag']['loss_drift_last2000']:.2f}", flush=True)
        save_fit(o)
        return
    o = fit(ds, model, chains, warmup, samples, seed=seed, drop=drop, tag=tag, n_max=12 if SMOKE else None)
    if drop is None:
        o["diag"] = diagnostics(o)
        print(f"{ds} {model}{' ' + tag if tag else ''}: {o['secs'] / 60:.1f} min; max R-hat {o['diag']['max_rhat']:.3f}, "
              f"min ESS bulk {o['diag']['min_ess_bulk']:.0f}, divergences {o['diag']['divergences']}", flush=True)
    else:
        print(f"{ds} {model} drop {drop}: {o['secs'] / 60:.1f} min", flush=True)
    save_fit(o, tag if drop is None else f"drop{drop}")


def run_all(jobs: int, retry: bool = True) -> None:
    """One process per (data set, model) fit; refits once with longer chains if diagnostics fail (plan §4)."""
    LOGS.mkdir(parents=True, exist_ok=True)
    by_cost = ("gupta_rickard_2022", "gupta_rickard_2024", "das_2025_exp2", "openneuro_ds006502", "das_2025_exp1")
    todo = [(ds, m) for pair in (MODELS[:2], MODELS[2:]) for ds in by_cost for m in pair if load_fit(ds, m) is None]   # primary pair, slowest first
    if SMOKE:                                       # smoke: one data set, the primary pair (12 people, short chains)
        todo = [t for t in todo if t[0] == "openneuro_ds006502" and t[1] in MODELS[:2]]
    print(f"[hier] {len(todo)} fits to run, {jobs} at a time", flush=True)
    _launch(todo, jobs, CAP, "")
    if retry and not SMOKE:
        bad = [(ds, m) for ds in DATASETS for m in MODELS
               if (o := load_fit(ds, m)) is not None and not o["diag"]["passed"] and load_fit(ds, m, "retry") is None]
        if bad:
            print(f"[hier] {len(bad)} fits failed the diagnostics; rerunning with 2000/2000 and target 0.95", flush=True)
            _launch(bad, jobs, dict(chains=CAP["chains"], warmup=2000, samples=2000), "retry")


def _launch(todo, jobs: int, cap: dict, tag: str) -> None:
    procs, t0 = [], time.time()
    q = list(todo)
    while q or procs:
        while q and len(procs) < jobs:
            ds, m = q.pop(0)
            log = open(LOGS / f"task4_hier_{ds}_{m}{('_' + tag) if tag else ''}.log", "w")
            cmd = [sys.executable, "-m", "src.hier", "--fit", ds, m, "--chains", str(cap["chains"]), "--warmup",
                   str(cap["warmup"]), "--samples", str(cap["samples"])] + (["--tag", tag] if tag else [])
            procs.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), ds, m, log))
        time.sleep(5)
        for pr in list(procs):
            if pr[0].poll() is not None:
                procs.remove(pr)
                pr[3].close()
                print(f"[{time.strftime('%H:%M:%S')}] done {pr[1]} {pr[2]} (exit {pr[0].returncode}); "
                      f"{len(q)} queued, {len(procs)} running; elapsed {(time.time() - t0) / 60:.1f} min", flush=True)


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prior-check", action="store_true")
    ap.add_argument("--fit", nargs=2)
    ap.add_argument("--drop", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--merge", nargs="+", help="DS MODEL TAG PART1 PART2 ...: join single-chain fits")
    ap.add_argument("--chains", type=int, default=CAP["chains"])
    ap.add_argument("--warmup", type=int, default=CAP["warmup"])
    ap.add_argument("--samples", type=int, default=CAP["samples"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--refresh-diag", action="store_true")
    ap.add_argument("--loo", action="store_true", help="Laplace fallbacks and exact LOO refits (after --all)")
    ap.add_argument("--loo-ready", action="store_true", help="exact LOO refits for fits that already passed")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--reverse", action="store_true", help="LOO refits from the end of the queue (a second worker)")
    a = ap.parse_args(argv)
    if a.prior_check:
        print(json.dumps(prior_check(n_draws=40 if SMOKE else 500), indent=1))
    if a.fit:
        _fit_cli(a.fit[0], a.fit[1], a.chains, a.warmup, a.samples, a.tag, a.drop, a.seed)
    if a.merge:
        o = merge_chains(a.merge[0], a.merge[1], a.merge[3:], a.merge[2])
        print(f"merged {a.merge[0]} {a.merge[1]} -> {a.merge[2]}: max R-hat {o['diag']['max_rhat']:.3f}, "
              f"min ESS bulk {o['diag']['min_ess_bulk']:.0f}, divergences {o['diag']['divergences']}", flush=True)
    if a.all:
        run_all(a.jobs)
    if a.refresh_diag:
        print(f"[hier] refreshed diagnostics of {refresh_diagnostics()} fits", flush=True)
    if a.loo_ready:
        run_fallbacks_and_loo(a.jobs, ready_only=True, reverse=a.reverse)
    if a.loo:
        run_fallbacks_and_loo(a.jobs, reverse=a.reverse)


if __name__ == "__main__":
    main(sys.argv[1:])
