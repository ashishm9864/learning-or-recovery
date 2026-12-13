"""Tests for the Task 1 model family (src/models.py, GModel section)."""
import numpy as np
import pytest
from scipy.optimize import lsq_linear

import src.models as M

FAM = list(M.GFAMILY.values())
TRUE = {"eta": 0.02, "G60": 0.3, "s": 0.5, "a": 0.15, "tau_r": 15.0, "rho": 8.0, "phi": 0.4, "lam": 1.5, "alpha": 0.4}
LIN = (1.0, 1.0, 0.4, -0.15, 0.2)


def design(n_blocks=30, per=10, rests=(5.0, 20.0, 60.0, 180.0)):
    """Blocks of ``per`` sequences; rests cycle through several lengths (identifies the shape)."""
    r = [rests[b % len(rests)] for b in range(n_blocks - 1)]
    brk = M.make_breaks([per] * n_blocks, r)
    return brk, np.repeat(np.arange(n_blocks), per)


def data_for(m, seed, sigma=0.01, n_series=1, lin=LIN, first_scored=True):
    rng = np.random.default_rng(seed)
    brk, block = design()
    out = []
    for j in range(n_series):
        th = {q: TRUE[q] for q in m.free}
        lj = tuple(v * (1 + 0.2 * j) for v in lin)
        y = M.gsimulate(m, th, lj, brk, sigma, rng)
        d = M.Data(brk, y, block=block)
        out.append(d if first_scored else d.masked(d.pos > 1))
    return out


@pytest.mark.parametrize("m", FAM, ids=lambda m: m.name)
@pytest.mark.parametrize("scale", ["time", "rate"])
def test_gradient_matches_finite_differences(m, scale):
    rng = np.random.default_rng(1)
    data = data_for(m, 0, sigma=0.05, n_series=2)
    if scale == "rate":
        data = [M.Data(d.brk, 5.0 / np.maximum(d.y, 0.2), d.w, d.block) for d in data]
    obj = M.GObjective(m, data, scale)
    # realistic region (the start box): near eta -> 0 the amplitude explodes (A(1-eta)^k -> A - A eta k)
    # and the least-squares problem is ill-conditioned, so finite differences are meaningless there
    lo = np.array([np.log(M.GSTART[q][0]) if q in M.GLOG else M.GSTART[q][0] for q in obj.names])
    hi = np.array([np.log(M.GSTART[q][1]) if q in M.GLOG else M.GSTART[q][1] for q in obj.names])
    for _ in range(3):
        x = lo + (hi - lo) * (0.15 + 0.7 * rng.random(len(lo)))
        f, g = obj(x)
        num = np.empty_like(x)
        for i in range(len(x)):
            e = np.zeros_like(x)
            e[i] = 1e-6 * max(1.0, abs(x[i]))
            num[i] = (obj(x + e)[0] - obj(x - e)[0]) / (2 * e[i])
        assert np.allclose(g, num, rtol=2e-3, atol=1e-4 * max(1.0, np.abs(num).max())), (m.name, g, num)


@pytest.mark.parametrize("old,new", [("M_Full", "Hyb_RI1_R0"), ("M_OnlineRI", "On_RI1_R0"),
                                     ("M_OfflineWithRI", "Off_RI1_R0"), ("M_Descriptive", "Pow_R0"),
                                     ("M_DescriptiveExp", "Exp_R0")])
@pytest.mark.parametrize("scale", ["time", "logtime", "rate"])
def test_new_kernel_reproduces_old(old, new, scale):
    rng = np.random.default_rng(2)
    brk, block = design()
    y = 1.0 + np.exp(-np.arange(len(brk)) / 80) + rng.normal(0, 0.05, len(brk))
    y = {"time": y, "logtime": np.log(y), "rate": 5 / y}[scale]
    data = [M.Data(brk, y, block=block), M.Data(brk, y[::-1].copy(), block=block)]
    th_old = {"eta": 0.03, "kappa": 0.3, "a": 0.2, "tau_r": 12.0, "tau_c": 40.0, "alpha": 0.6}
    G60, s = M.g_from_kappa(0.3, 40.0)
    th_new = {"eta": 0.03, "G60": G60, "s": s, "a": 0.2, "tau_r": 12.0, "alpha": 0.6}
    mo, mn = M.ALL_MODELS[old], M.GFAMILY[new]
    oo, on = M.Objective(mo, data, scale), M.GObjective(mn, data, scale)
    r_old = oo.rss(np.array([M._to_x(q, th_old[q]) for q in oo.names]))[0]
    r_new = on.rss(on.to_x(th_new))[0]
    assert r_new == pytest.approx(r_old, rel=1e-9)


def test_linear_ri_reproduces_old():
    rng = np.random.default_rng(3)
    brk, block = design()
    y = 1.0 + np.exp(-np.arange(len(brk)) / 80) + rng.normal(0, 0.05, len(brk))
    d = [M.Data(brk, y, block=block)]
    oo, on = M.Objective(M.M_ONLINE_LIN, d), M.GObjective(M.GModel("online", "RI1lin", 0), d)
    th = {"eta": 0.03, "tau_r": 12.0}
    assert on.rss(on.to_x(th))[0] == pytest.approx(oo.rss(np.log([0.03, 12.0]))[0], rel=1e-9)


def test_g_reparameterisation_round_trip_and_jacobian():
    rng = np.random.default_rng(4)
    for _ in range(200):
        G60, s = rng.uniform(0, 0.998), rng.uniform(0, 1)
        k, t, J = M.offline_coords(G60, s)
        assert 0 <= k <= M.KAPPA_MAX + 1e-12 and M.TAU_C_MIN - 1e-9 <= t <= M.TAU_C_CAP + 1e-6
        assert k * (1 - np.exp(-60 / t)) == pytest.approx(G60, rel=1e-9, abs=1e-12)
        G2, s2 = M.g_from_kappa(k, t)
        assert (G2, s2) == pytest.approx((G60, s), rel=1e-7, abs=1e-9)
        if 0.01 < G60 < 0.99 and 0.01 < s < 0.99:
            h = 1e-7
            num = np.array([(np.array(M.offline_coords(G60 + h * e[0], s + h * e[1])[:2])
                             - np.array(M.offline_coords(G60 - h * e[0], s - h * e[1])[:2])) / (2 * h)
                            for e in ((1, 0), (0, 1))]).T
            assert np.allclose(J, num, rtol=1e-4, atol=1e-6)


def test_gain_monotone_in_rest_and_shape_ends():
    th = {"G60": 0.2, "s": 0.0}
    assert M.gain(th, 10) == pytest.approx(0.2, abs=1e-6) == M.gain(th, 300)     # s = 0: a step
    th = {"G60": 0.2, "s": 1.0}
    assert M.gain(th, 10) < M.gain(th, 60) < M.gain(th, 300) <= M.KAPPA_MAX
    assert M.offline_coords(0.2, 1.0)[0] == pytest.approx(M.KAPPA_MAX)


def test_two_timescales_are_ordered():
    rng = np.random.default_rng(5)
    m = M.GFAMILY["Hyb_RI2_R1"]
    for _ in range(100):
        th = {q: rng.uniform(*M.GBOUNDS[q]) for q in m.free}
        p, _ = M.natural(m, th)
        assert p[5] >= 1.5 * p[4] - 1e-12


def test_linear_solver_matches_bounded_least_squares():
    rng = np.random.default_rng(6)
    for trial in range(200):
        n = 40
        X = np.c_[np.ones(n), rng.normal(size=(n, 4))]
        X[:, 3] = (np.arange(n) % 7 == 0)
        y, w = rng.normal(size=n) + X @ rng.normal(size=5), rng.uniform(0.2, 2.0, n)
        w[rng.random(n) < 0.1] = 0
        inc = np.array([True, True, rng.random() < 0.7, rng.random() < 0.5, rng.random() < 0.5])
        nonneg = np.array([rng.random() < 0.5, True, True, False, True])
        c = M._glinear(X, y, w, inc, nonneg)
        cols = np.flatnonzero(inc)
        sw = np.sqrt(w)
        lb = np.where(nonneg[cols], 0.0, -np.inf)
        ref = lsq_linear(X[:, cols] * sw[:, None], y * sw, bounds=(lb, np.inf), tol=1e-12, method="bvls")
        rss = lambda b: float(np.sum(w * (y - X[:, cols] @ b) ** 2))  # noqa: E731
        assert rss(c[cols]) <= rss(ref.x) + 1e-8
        assert np.all(c[~inc] == 0) and np.all(c[cols][nonneg[cols]] >= 0)


def test_parameter_counts():
    m1, m2 = M.GFAMILY["On_RI2_R1"], M.GFAMILY["On_RI2_R2"]
    d = data_for(m1, 0, first_scored=False)
    # first sequences not scored: the k_p = 1 preplanning column is all zero and is not counted
    assert M.GObjective(m1, d).k == len(m1.free) + 1 + 4
    assert M.GObjective(m2, d).k == len(m2.free) + 1 + 5
    assert M.GObjective(m1, data_for(m1, 0)).k == len(m1.free) + 1 + 5
    brk = M.make_breaks([10] * 12, [10.0] * 11)        # one break length: (G60, s) count once
    one = [M.Data(brk, 1 + np.exp(-np.arange(120) / 30) + np.random.default_rng(0).normal(0, .02, 120))]
    hy = M.GFAMILY["Hyb_RI1_R0"]
    assert M.GObjective(hy, one).k == len(hy.free) + 1 + 3 - 1


def test_nested_models_never_fit_worse():
    m = M.GFAMILY["Hyb_RI2_R1"]
    data = data_for(m, 7, sigma=0.03, n_series=2)
    names = ["Exp_R0", "On_RI1_R0", "On_RI2_R1", "Off_RI2_R1", "Hyb_RI1_R1", "Hyb_RI2_R0", "Hyb_RI2_R1"]
    f = M.gfit_all([M.GFAMILY[n] for n in names], data, n_starts=4, seed=0, retry=False)
    for a in names:
        for b in names:
            if M.nested_in(M.GFAMILY[a], M.GFAMILY[b]):
                assert f[b].nll <= f[a].nll + 1e-4, (a, b, f[a].nll, f[b].nll)


@pytest.mark.parametrize("m", FAM, ids=lambda m: m.name)
def test_simulate_then_fit_recovers_truth(m):
    """Easy setting: low noise, varied rests, two series. The fit must reach the truth's
    likelihood, reproduce the noise-free curve, and recover the identified quantities."""
    sigma = 0.01
    data = data_for(m, 11, sigma=sigma, n_series=2)
    th = {q: TRUE[q] for q in m.free}
    f = M.gfit_all([m], data, n_starts=8, seed=0, extra_seeds={})[m.name]
    obj = M.GObjective(m, data)
    nll_true = obj(obj.to_x(th))[0]
    assert f.nll <= nll_true + 1e-6
    for j, d in enumerate(data):
        truth = M.gpredict(m, th, tuple(v * (1 + 0.2 * j) for v in LIN), d.brk, d.pos)
        assert np.sqrt(np.mean((f.predict(d, j) - truth) ** 2)) < 0.5 * sigma
    if "eta" in m.free:
        assert f.theta["eta"] == pytest.approx(TRUE["eta"], rel=0.2)
    if m.offline:
        for d_ in (10, 60, 300):
            assert M.gain(f.theta, d_) == pytest.approx(M.gain(th, d_), abs=0.03)
    if m.ri == "RI1":
        assert f.theta["tau_r"] == pytest.approx(TRUE["tau_r"], rel=0.25)
    if m.learn == "power":
        assert f.theta["alpha"] == pytest.approx(TRUE["alpha"], rel=0.1)
    if m.kp:
        assert f.theta["lam"] == pytest.approx(TRUE["lam"], rel=0.25)


# ---- plan 10: free-sign start term and AR(1)-whitened likelihood
def _ar_data(m, rho, seed=3, sigma=0.05, n_series=2):
    """Data with AR(1) residuals within blocks and some sequences not scored."""
    rng = np.random.default_rng(seed)
    out = []
    for d in data_for(m, seed, sigma=1e-9, n_series=n_series, first_scored=False):
        e = np.empty(len(d.y))
        for k in range(len(e)):
            x = rng.standard_normal()
            e[k] = x if k == 0 or d.block[k] != d.block[k - 1] else rho * e[k - 1] + np.sqrt(1 - rho**2) * x
        out.append(M.Data(d.brk, np.where(d.w > 0, d.y + sigma * e, np.nan), None, d.block, pos=d.pos).masked(
            (d.w > 0) & (rng.random(len(e)) > 0.1)))
    return out


@pytest.mark.parametrize("name", ["On_RI2_R1", "Hyb_RI2_R1"])
def test_ar_likelihood_is_the_exact_gaussian_likelihood(name):
    """The whitened NLL equals -log N(y; X b, Sigma) with the full AR(1) covariance, at the fitted sigma and b."""
    from scipy.stats import multivariate_normal
    m, rho = M.gmodel(name), 0.45
    data = _ar_data(m, rho)
    obj = M.GObjective(m, data, ar=rho)
    th = {q: TRUE[q] for q in m.free}
    x = obj.to_x(th)
    nll, _ = obj(x)
    r, _, coef = obj.rss(x)
    s2, tot = r / obj.n, 0.0
    for d, c in zip(data, coef):
        i = np.flatnonzero(d.w > 0)
        mu = M.gpredict(m, th, c, d.brk, d.pos)[i]
        S = s2 * np.where(d.block[i][:, None] == d.block[i][None], rho ** np.abs(i[:, None] - i[None]), 0.0)
        tot -= multivariate_normal(mu, S).logpdf(d.y[i])
    assert np.isclose(nll, tot, rtol=1e-9)


def test_ar_gradient_matches_finite_differences():
    m = M.gmodel("Hyb_RI2_R1")
    obj = M.GObjective(m, _ar_data(m, 0.4), ar=0.4)
    x = obj.to_x({q: v for q, v in {**TRUE, "eta": 0.03, "phi": 0.3}.items() if q in m.free})
    f, g = obj(x)
    num = np.array([(obj(x + h)[0] - obj(x - h)[0]) / 2e-6 for h in 1e-6 * np.eye(len(x))])
    assert np.allclose(g, num, rtol=1e-3, atol=1e-3)


def test_ar_estimate_and_zero_correlation():
    m = M.gmodel("On_RI2_R1")
    data = _ar_data(m, 0.5, n_series=6)
    f = M.gfit(m, data, n_starts=2, seeds=[{q: TRUE[q] for q in m.free}], n_screen=10)
    rho = M.lag1([np.where(d.w > 0, d.y - f.predict(d, j), np.nan) for j, d in enumerate(data)], data)
    assert 0.35 < rho < 0.6
    x = M.GObjective(m, data).to_x(f.theta)
    assert np.isclose(M.GObjective(m, data)(x)[0], M.GObjective(m, data, ar=1e-12)(x)[0], rtol=1e-9)


def test_free_start_term_takes_either_sign():
    """A start-of-block benefit (omega < 0) is fitted exactly with the free-sign term and set to zero without it."""
    th = {q: TRUE[q] for q in M.gmodel("On_RI1_R1").free}
    brk, block = design()
    y = M.gpredict(M.gmodel("On_RI1_R1"), th, (1.0, 1.0, 0.4, 0.0, -0.1), brk)
    d = M.Data(brk, y, block=block)
    d = d.masked(d.pos > 1)
    f = M.gfit(M.GModel("online", "RI1", 1, True), d, n_starts=2, seeds=[th], n_screen=10)
    g = M.gfit(M.gmodel("On_RI1_R1"), d, n_starts=2, seeds=[th], n_screen=10)
    assert f.model == "On_RI1_R1f" and np.isclose(f.linear[0][4], -0.1, atol=1e-3) and g.linear[0][4] >= 0
    assert f.nll < g.nll - 10
