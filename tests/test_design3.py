"""Tests for src/design3.py: whitening, T-criterion, Fisher derivatives, general-layout simulator."""
import numpy as np
import pytest

from src import design3 as D
from src import models as M
from src import simulate2 as S2

pytestmark = pytest.mark.skipif(not S2.CAL.exists(), reason="needs results/task2_calibration.json")

ARM = dict(lens=[10] * 8, rests=[10.0, 60.0, 10.0, 120.0, 2.0, 30.0, 10.0])
ARM2 = dict(lens=[5, 15, 10, 10], rests=[30.0, 10.0, 120.0])


def test_whitening_makes_ar1_white():
    rng = np.random.default_rng(0)
    L = D.layout(dict(lens=[10] * 400, rests=[10.0] * 399))
    e = D.ar1_layout(1, L["block"], np.array([1.0]), 0.4, rng)[0]
    z = D.whiten(e, L, 0.4)
    assert abs(z.std() - 1) < 0.03
    assert abs(np.corrcoef(z[:-1], z[1:])[0, 1]) < 0.05
    # raw residuals are autocorrelated within blocks
    o = L["obs"][L["hasprev"]]
    assert np.corrcoef(e[o - 1], e[o])[0, 1] > 0.3


def test_tcriterion_zero_when_nested_truth():
    c = D.prior_centre()
    th = {k: v for k, v in c["th"].items() if k not in ("G60", "s")}
    draw = dict(th={**th, "G60": 0.0, "s": 0.5}, lin=c["lin"])
    P = D.Problem(dict(arms=[ARM]), draw, 0.4, 0.2)
    lam, _ = P.tcrit(n_random=0)
    assert lam < 1e-8


def test_fixed_rests_cannot_separate():
    c = D.prior_centre()
    rho, sig = D._noise()
    d1 = dict(arms=[dict(lens=[10] * 12, rests=[10.0] * 11)])
    d4 = dict(arms=[ARM])
    l1 = D.Problem(d1, c, rho, sig).tcrit()[0]
    l4 = D.Problem(d4, c, rho, sig).tcrit()[0]
    assert l4 > 0 and l1 < 0.02 * l4


def test_fisher_derivative_matches_analytic():
    """d mean / d G60 by finite differences (as in Problem.fisher) equals the analytic kernel derivative."""
    c = D.prior_centre()
    th, lin = c["th"], c["lin"]
    L = D.layout(ARM)
    h = 1e-5
    fd = ((D._X(D.H1, {**th, "G60": th["G60"] + h}, L) - D._X(D.H1, {**th, "G60": th["G60"] - h}, L)) @ lin) / (2 * h)
    p, J = M.natural(D.H1, {**M.GDEFAULT, **th})
    _, Dk = M._gstates(L["brk"], L["pos"], p, False, 1, D.H1.kp)
    g = D.H1.free.index("G60")
    an = lin[1] * (Dk[:, 1] * J[1, g] + Dk[:, 2] * J[2, g])
    assert np.allclose(fd, an, rtol=1e-4, atol=1e-9)


def test_fisher_sd_stable_and_finite_for_varied_rests():
    rho, sig = D._noise()
    P = D.Problem(dict(arms=[ARM, ARM2]), D.prior_centre(), rho, sig)
    a, rank, npar = P.fisher(1e-5)
    b = P.fisher(1e-4)[0]
    assert np.isfinite(a) and abs(a - b) / a < 1e-3 and npar == 8 + 8


def test_general_simulator_matches_task2_simulator():
    t = S2.effect_truth(50.0, "RI2")
    arm = dict(lens=[S2.N_SEQ] * 12, rests=list(S2.designs()["D4"]))
    a = D.simulate_arm(t, 2000, arm, np.random.default_rng(1))
    b = S2.simulate(t, 2000, "D4", np.random.default_rng(2))
    assert a["Y"].shape == b["Y"].shape
    fa, fb = a["n_scored"] / a["n_later"], b["frac_scored"]
    assert abs(fa - fb) < 0.02
    assert abs(np.nanmean(a["Y"]) - np.nanmean(b["Y"])) < 0.03
    assert abs(a["ms"].mean() - b["true_ms"]) < 5.0


def test_easy_case_recovery_two_arms():
    """Easy case: a long two-arm crossover with probes (expected LR > 100 at this N and effect), 100 ms.
    The hybrid wins clearly and the gain is recovered within 35%."""
    t = D.truth("T2", 100.0)
    base = D._long3(20, "start")
    d = dict(arms=[dict(lens=l, rests=r) for l, r in D.derive_arms(10, base, True, "reverse")])
    rho, sig = D._noise()
    assert 800 * 4 * D.Problem(d, D.prior_centre(), rho, sig).tcrit()[0] > 100
    data, meta = D.simulate_design(t, 800, d, np.random.default_rng(3))
    res, _ = S2.test_pairs(data, 3, ("RI2",))
    assert res["lr_RI2"] > 10
    assert abs(res["ms_RI2"] - meta["true_ms"]) < 0.35 * meta["true_ms"]


def test_library_respects_constraints():
    lib = D.library()
    assert len(lib) > 5
    for d in lib:
        assert D.session_s(d) <= D.MAX_SESSION + 1e-9
        for a in d["arms"]:
            assert len(a["rests"]) == len(a["lens"]) - 1 and min(a["rests"]) >= D.MIN_REST


def test_two_second_check_has_restart_component():
    r = D.two_second_check(dict(arms=[ARM]))
    assert r["per_arm"] and abs(r["per_arm"][0]["restart (P, W)"]) > 0
