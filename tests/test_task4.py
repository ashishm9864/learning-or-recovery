"""Tests for the Task 4 bootstrap simulator (src/bootstrap4.py) and the bound combinations (src/task4_report.py)."""
import numpy as np
import pytest
from scipy.stats import norm

from src import bootstrap4 as B
from src import models as M
from src import task4_report as R


@pytest.fixture(scope="module")
def real():
    S = B.real_series("openneuro_ds006502")
    return S


def _null_world(S):
    th = dict(eta=0.03, a=0.05, tau_r=20.0, rho=10.0, phi=0.5, lam=2.0)
    m = B._gm("On_RI2_R1")
    th = {k: v for k, v in th.items() if k in m.free}
    lin = [[0.9, 1.2, 0.8, 0.0, 0.1] for _ in S]
    return dict(theta=th, linear=lin, sigma=[0.15] * len(S), rho_ar=0.3, hyb_theta=None)


def test_null_keeps_layouts_and_missingness(real):
    ob = _null_world(real)
    rng = np.random.default_rng(1)
    Sb = B.simulate_null(real, ob, "RI2", True, rng)
    assert len(Sb) == len(real)
    patterns = {(tuple(s.brk), tuple(s.block), tuple(s.pos), tuple(s.w > 0)) for s in real}
    for s in Sb:     # each simulated person is a real person's layout with that person's scored/missing pattern
        assert (tuple(s.brk), tuple(s.block), tuple(s.pos), tuple(s.w > 0)) in patterns
        assert np.all(s.y[s.w > 0] >= 0.15)


def test_null_noise_has_the_requested_ar1(real):
    ob = _null_world(real)
    ob["linear"] = [[1.0, 0.0, 0.0, 0.0, 0.0] for _ in real]     # constant mean: residual = noise
    rng = np.random.default_rng(2)
    xs, ys, sd = [], [], []
    for _ in range(20):
        for s in B.simulate_null(real, ob, "RI2", False, rng):
            e = np.where(s.w > 0, s.y - 1.0, np.nan)
            ok = np.isfinite(e[1:]) & np.isfinite(e[:-1]) & (s.block[1:] == s.block[:-1])
            xs.append(e[:-1][ok]); ys.append(e[1:][ok]); sd.append(np.nanstd(e))
    r = np.corrcoef(np.concatenate(xs), np.concatenate(ys))[0, 1]
    assert abs(r - 0.3) < 0.05
    assert abs(np.mean(sd) - 0.15) < 0.01


def test_null_refit_gives_small_lr_and_recovers_eta(real):
    """Easy case: no spread, no offline learning -> the On vs Hyb LR is small and eta is recovered."""
    ob = _null_world(real)
    rng = np.random.default_rng(3)
    Sb = B.simulate_null(real, ob, "RI2", False, rng)
    r = B.fit_pair(Sb, "RI2", seed=0, seeds={"On_RI2_R1": [ob["theta"]]})
    assert r["lr"] < 10
    assert abs(np.log(r["on"].theta["eta"] / ob["theta"]["eta"])) < 0.5


def test_common_effect_of_two_normals():
    g = R.GRID
    p = norm.pdf(g, 0.3, 0.05)
    p /= np.trapezoid(p, g)
    ce = R.combine_common([p, p], np.ones_like(g))
    assert abs(R.grid_quantile(ce, 0.95) - (0.3 + 1.645 * 0.05 / np.sqrt(2))) < 0.003


def test_common_effect_divides_out_a_shared_prior():
    """With a non-flat prior, two posteriors prior x L1 and prior x L2 combine to prior x L1 x L2."""
    g = R.GRID
    prior = np.exp(-3 * g); prior /= np.trapezoid(prior, g)
    L1, L2 = norm.pdf(g, 0.2, 0.08), norm.pdf(g, 0.3, 0.08)
    p1, p2 = prior * L1, prior * L2
    p1 /= np.trapezoid(p1, g); p2 /= np.trapezoid(p2, g)
    target = prior * L1 * L2; target /= np.trapezoid(target, g)
    ce = R.combine_common([p1, p2], prior)
    assert np.max(np.abs(ce - target)) < 1e-6 * target.max() + 1e-9


def test_random_effects_bounds_are_wider_than_common_effect():
    g = R.GRID
    posts = []
    for mu in (0.05, 0.15, 0.30):
        p = norm.pdf(g, mu, 0.04); p /= np.trapezoid(p, g); posts.append(p)
    flat = np.ones_like(g)
    ce95 = R.grid_quantile(R.combine_common(posts, flat), 0.95)
    re = R.combine_random(posts, flat)
    assert re["gnew95"] > re["m95"] > ce95 - 0.02
    assert 0.1 < re["m_median"] < 0.3


def test_reflected_kde_is_not_depressed_at_zero():
    x = np.abs(np.random.default_rng(0).normal(0, 0.05, 20000))
    d = R.kde_reflect(x)
    assert abs(np.trapezoid(d, R.GRID) - 1) < 1e-6
    assert d[0] > 0.8 * 2 * norm.pdf(0, 0, 0.05)
