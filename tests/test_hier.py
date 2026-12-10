"""Tests for the Task 4 hierarchical likelihood (src/hier.py) against brute force."""
import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("numpyro")

from src import hier as H
from src import models as M
from src import simulate2 as S2

TH = dict(G60=0.12, s=0.6, log_eta=np.log(0.015), log_a=np.log(0.01), log_tau_r=np.log(3.0), log_rho=np.log(40.0),
          log_lam=np.log(5.0), phi=0.3, rho_ar=0.4, mu=np.array([0.7, 0.9, 3.0, 0.2]), tau=np.array([0.3, 0.4, 2.0, 0.2]),
          m_sig=np.log(0.2), s_sig=0.5)


def _toy(n=3, seed=0):
    """Small layout with a gap (dropped sequence) inside a block and unscored first sequences."""
    rng = np.random.default_rng(seed)
    lens, rests = [6, 6, 6, 6], [10.0, 60.0, 2.0]
    brk = M.make_breaks(lens, rests)
    pos = np.concatenate([np.arange(1, k + 1) for k in lens]).astype(float)
    block = np.repeat(np.arange(1, 5), lens)
    T = len(brk)
    m = np.tile(pos > 1, (n, 1))
    m[0, 3] = False                                   # a gap of 2 in person 0, block 1
    y = rng.normal(1.0, 0.3, (n, T))
    prev, gap = np.tile(np.arange(T), (n, 1)), np.zeros((n, T), int)
    for j in range(n):
        last = -1
        for k in range(T):
            if not m[j, k]:
                continue
            if last >= 0 and block[last] == block[k]:
                prev[j, k], gap[j, k] = last, k - last
            last = k
    out = dict(n=n, T=T, brk=np.tile(brk, (n, 1)), pos=np.tile(pos, (n, 1)), y=y, m=m, block=np.tile(block, (n, 1)),
               prev=prev, gap=gap, first=np.r_[True, np.zeros(T - 1, bool)], cond=np.zeros(n))
    out.update(H.block_arrays([T] * n, out["brk"], out["block"]))
    return out


def _L_corr():
    C = np.array([[1, 0.3, 0.1, 0], [0.3, 1, -0.2, 0.1], [0.1, -0.2, 1, 0], [0, 0.1, 0, 1.0]])
    return np.linalg.cholesky(C)


def test_jax_states_match_numpy_kernel():
    data = _toy()
    p = H.natural_params(TH, "Hyb_RI2_R1")
    X = np.asarray(H.states(data, p))[0]
    th = dict(eta=np.exp(TH["log_eta"]), G60=TH["G60"], s=TH["s"], a=np.exp(TH["log_a"]), tau_r=np.exp(TH["log_tau_r"]),
              rho=np.exp(TH["log_rho"]), phi=TH["phi"], lam=np.exp(TH["log_lam"]))
    Xn = S2._states(M.gmodel("Hyb_RI2_R1"), th, data["brk"][0], data["pos"][0])
    assert np.allclose(X, Xn[:, [0, 1, 2, 4]], atol=1e-10)
    Xf = np.asarray(H.states_fast(data, p))[0]
    assert np.allclose(Xf, Xn[:, [0, 1, 2, 4]], atol=1e-10)


def test_fast_states_on_real_layouts():
    """Closed-form states equal the sequential scan on real, uneven layouts (ds006502: variable block lengths)."""
    data = H.prepare("openneuro_ds006502", n_max=6)
    p = H.natural_params({**TH}, "Hyb_RI2_R1")
    a, b = np.asarray(H.states(data, p)), np.asarray(H.states_fast(data, p))
    m = data["m"]
    assert np.allclose(a[m], b[m], atol=1e-10)


def test_marginal_likelihood_matches_brute_force():
    data = _toy()
    th = {**TH, "L_corr": _L_corr()}
    X = np.asarray(H.states(data, H.natural_params(th, "Hyb_RI2_R1")))
    st = H.suff_stats(data, X, th["rho_ar"])
    L_S = th["tau"][:, None] * th["L_corr"]
    Sigma = L_S @ L_S.T
    xs = np.array([-2.5, -1.2, 0.1])                       # log sigma values
    llq = np.asarray(H.person_ll_nodes(st, th["mu"], L_S, np.tile(xs, (data["n"], 1))))
    from scipy.stats import multivariate_normal
    for j in range(data["n"]):
        o = np.flatnonzero(data["m"][j])
        Xo, yo = X[j][o], data["y"][j][o]
        blk = data["block"][j][o]
        R = np.array([[th["rho_ar"] ** abs(a - b) if blk[i] == blk[k] else 0.0 for k, b in enumerate(o)]
                      for i, a in enumerate(o)])
        for q in range(len(xs)):
            s2 = np.exp(2 * xs[q])
            V = Xo @ Sigma @ Xo.T + s2 * R
            ref = multivariate_normal(Xo @ th["mu"], V).logpdf(yo)
            assert abs(llq[j, q] - ref) < 1e-8


def test_quadrature_reduces_to_fixed_sigma():
    data = _toy()
    th = {**TH, "L_corr": _L_corr(), "s_sig": 1e-6}
    ll = np.asarray(H.person_ll(data, th, "Hyb_RI2_R1"))
    X = np.asarray(H.states(data, H.natural_params(th, "Hyb_RI2_R1")))
    st = H.suff_stats(data, X, th["rho_ar"])
    x0 = np.full((data["n"], 1), th["m_sig"])
    llq = np.asarray(H.person_ll_nodes(st, th["mu"], th["tau"][:, None] * th["L_corr"], x0))
    assert np.allclose(ll, llq[:, 0], atol=1e-4)


def test_adaptive_quadrature_matches_fine_grid():
    """The adaptive nodes integrate over log sigma_i as accurately as a 4001-point grid, for narrow and wide spreads."""
    from jax.scipy.special import logsumexp
    data = _toy()
    X = np.asarray(H.states(data, H.natural_params({**TH, "L_corr": _L_corr()}, "Hyb_RI2_R1")))
    g = np.linspace(-7, 7, 4001)
    lw = np.log(np.exp(-g**2 / 2) / np.sqrt(2 * np.pi) * (g[1] - g[0]))
    for s_sig in (0.05, 0.4, 1.2):
        th = {**TH, "L_corr": _L_corr(), "s_sig": s_sig}
        st = H.suff_stats(data, X, th["rho_ar"])
        L_S = th["tau"][:, None] * th["L_corr"]
        fine = np.asarray(logsumexp(H.person_ll_nodes(st, th["mu"], L_S, th["m_sig"] + s_sig * np.tile(g, (data["n"], 1))) + lw[None], 1))
        ad = np.asarray(H.person_ll(data, th, "Hyb_RI2_R1"))
        assert np.max(np.abs(ad - fine)) < 2e-3, (s_sig, np.max(np.abs(ad - fine)))


def test_gradient_finite_for_every_model():
    jax = H._jax()
    import jax.numpy as jnp
    data = _toy()
    for model in H.MODELS:
        th = {k: jnp.asarray(v) for k, v in {**TH, "L_corr": _L_corr()}.items()}
        g = jax.grad(lambda t: H.person_ll(data, t, model).sum())(th)
        assert all(np.all(np.isfinite(np.asarray(v))) for v in jax.tree_util.tree_leaves(g))
