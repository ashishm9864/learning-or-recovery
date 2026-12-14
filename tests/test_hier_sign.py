"""Tests for the sign-constrained hierarchical model (src/hier_sign.py) against simulation and brute force."""
import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("numpyro")

from src import hier as H
from src import hier_sign as P
from tests.test_hier import TH, _L_corr, _toy


def _list(L):
    return [[np.asarray(L[i, j]) for j in range(3)] for i in range(3)]


@pytest.mark.parametrize("m", [(1.0, 0.5, 2.0), (-1.0, 0.3, 1.0), (-2.5, -1.5, 0.2), (4.0, 5.0, 6.0)])
def test_orthant_probability_matches_scipy(m):
    from scipy.stats import multivariate_normal
    H._jax()
    S = np.array([[1.0, 0.5, -0.3], [0.5, 2.0, 0.4], [-0.3, 0.4, 1.5]])
    L = np.linalg.cholesky(S)
    got = float(P.log_orthant([np.asarray(v) for v in m], _list(L)))
    ref = multivariate_normal(np.zeros(3), S, abseps=1e-9, releps=1e-9, maxpts=2_000_000).cdf(np.array(m))
    assert np.isclose(np.exp(got), ref, rtol=3e-3)


def test_inverse_log_normal_cdf():
    from scipy.special import log_ndtr
    H._jax()
    y = np.array([-1e4, -300.0, -30.0, -10.5, -9.5, -2.0, -0.5, -0.01])
    x = np.asarray(P._ndtri_exp()(y))
    assert np.allclose(log_ndtr(x), y, rtol=1e-8)


def _th():
    return {**TH, "L_corr": _L_corr(), "mu": np.array([0.7, 0.4, 0.5, 0.05])}


def test_person_likelihood_matches_simulation():
    """Marginal likelihood = average of the conditional likelihood over b_i from the truncated population."""
    from scipy.special import logsumexp
    H._jax()
    th, data = _th(), _toy(2, seed=3)
    rng = np.random.default_rng(0)
    L_S = th["tau"][:, None] * th["L_corr"]
    # make the data plausible under the model, so that simulation works
    X = np.asarray(H.states_fast(data, H.natural_params(th, "Hyb_RI2_R1")))
    b0 = P.population_b(th["mu"], L_S, 2, rng)
    data["y"] = np.einsum("ntd,nd->nt", X, b0) + 0.3 * rng.standard_normal(data["y"].shape)
    got = np.asarray(P.person_ll(data, th, "Hyb_RI2_R1"))
    N = 400_000
    b = th["mu"] + rng.standard_normal((N, 4)) @ L_S.T
    b = b[(b[:, 1:] > 0).all(1)]
    x = th["m_sig"] + th["s_sig"] * rng.standard_normal(len(b))
    G, Sxy, Syy, nobs, logc = (np.asarray(a) for a in H.suff_stats(data, X, th["rho_ar"]))
    for i in range(2):
        rss = Syy[i] - 2 * b @ Sxy[i] + np.einsum("kd,de,ke->k", b, G[i], b)
        ll = -0.5 * (nobs[i] * np.log(2 * np.pi) + 2 * nobs[i] * x + rss * np.exp(-2 * x)) - logc[i]
        assert abs(got[i] - (logsumexp(ll) - np.log(len(ll)))) < 0.05


def test_far_from_the_boundary_it_is_the_planned_model():
    H._jax()
    th, data = {**_th(), "mu": np.array([0.7, 9.0, 9.0, 9.0]), "tau": np.array([0.3, 0.4, 0.5, 0.2])}, _toy()
    data["y"] = np.einsum("ntd,d->nt", np.asarray(H.states_fast(data, H.natural_params(th, "Hyb_RI2_R1"))), th["mu"])
    assert np.allclose(P.person_ll(data, th, "Hyb_RI2_R1"), H.person_ll(data, th, "Hyb_RI2_R1"), atol=1e-6)


def test_population_mean_and_sampler():
    """E[b] by quadrature equals the mean of simulated people, who all have A, beta, omega >= 0."""
    H._jax()
    th = _th()
    L_S = th["tau"][:, None] * th["L_corr"]
    rng = np.random.default_rng(1)
    b = th["mu"] + rng.standard_normal((400_000, 4)) @ L_S.T
    ref = b[(b[:, 1:] > 0).all(1)].mean(0)
    assert np.allclose(P.population_mean(np.asarray(th["mu"]), L_S), ref, atol=0.01)
    s = P.population_b(th["mu"], L_S, 40_000, rng)
    assert (s[:, 1:] >= 0).all() and np.allclose(s.mean(0), ref, atol=0.03)


def test_gradient_is_finite_and_correct():
    jax = H._jax()
    data, th = _toy(), _th()
    f = lambda mu: P.person_ll(data, {**th, "mu": mu}, "Hyb_RI2_R1").sum()
    g = np.asarray(jax.grad(f)(jax.numpy.asarray(th["mu"])))
    num = [(float(f(th["mu"] + e)) - float(f(th["mu"] - e))) / 2e-5 for e in 1e-5 * np.eye(4)]
    assert np.allclose(g, num, rtol=1e-4, atol=1e-4)


def test_population_mean_stays_positive_far_below_zero():
    """A location parameter many SDs below zero: the mean over people is small and positive (exponential-like tail)."""
    H._jax()
    e = np.asarray(P.population_mean(np.array([1.0, 0.5, 0.2, -40.0]), np.diag([0.3, 0.3, 0.2, 1.0])))
    assert np.isclose(e[3], 1 / 40, rtol=0.05) and (e[1:] > 0).all()


def test_likelihood_stays_bounded_when_almost_nobody_is_slowed():
    """Locations at zero and a spread that shrinks to nothing: the likelihood approaches the model without RI and warm-up.
    (With locations far below zero the orthant integral fails; plan 10, addendum 2 therefore forbids them.)"""
    H._jax()
    data, th = _toy(), _th()
    data["y"] = np.einsum("ntd,d->nt", np.asarray(H.states_fast(data, H.natural_params(th, "Hyb_RI2_R1"))), [0.7, 0.4, 0.0, 0.0])
    data["y"] = data["y"] + 0.1 * np.random.default_rng(1).standard_normal(data["y"].shape)
    v = [float(P.person_ll(data, {**th, "mu": np.array([0.7, 0.4, 0.0, 0.0]), "tau": np.array([0.3, 0.2, t, t])}, "Hyb_RI2_R1").sum())
         for t in (1e-2, 1e-3, 1e-5, 1e-7)]
    assert np.isfinite(v).all() and abs(v[3] - v[2]) < 1e-3 and abs(v[2] - v[1]) < 1


def test_simulated_people_and_refit_recover_a_large_gain():
    """Simulate, then fit: true G60 = 0.3 in 30 people with little noise is recovered within its 90% interval +- 0.1."""
    jax = H._jax()
    data = _toy(30)
    data["cond"] = np.zeros(30)
    th = {**_th(), "G60": 0.3, "mu": np.array([0.7, 1.5, 1.0, 0.1]), "tau": np.array([0.1, 0.1, 0.1, 0.05]), "m_sig": np.log(0.02), "s_sig": 0.1}
    y, ms, g = P.simulate(data, th, "gain", np.random.default_rng(2))
    f = lambda G: float(P.person_ll({**data, "y": y}, {**th, "G60": G}, "Hyb_RI2_R1").sum())
    grid = np.arange(0.2, 0.41, 0.02)
    assert abs(grid[np.argmax([f(v) for v in grid])] - g) <= 0.021 and ms > 0
