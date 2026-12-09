"""Sanity tests: dynamics, invariants, gradients, recovery and leakage."""
import numpy as np
import pytest

from src import models as M

TRUE = dict(y_inf=1.0, y_0=2.5, eta=0.012, kappa=0.12, a=0.15, beta=0.45, tau_r=18.0, tau_c=25.0)
VARIED = [5, 60, 15, 120, 8, 40, 3, 90, 20, 10, 300]
BRK = M.make_breaks([10] * 12, VARIED)
BRK1 = M.make_breaks([10] * 12, [10.0] * 11)


def brute_force(th, n_seq, rests):
    """Literal transcription of the difference equations, independent of the kernel."""
    s, i, out = 0.0, 0.0, []
    for b, n in enumerate(n_seq):
        if b:
            s = s + th["kappa"] * (1 - s) * (1 - np.exp(-rests[b - 1] / th["tau_c"]))
            i = i * np.exp(-rests[b - 1] / th["tau_r"])
        for _ in range(n):
            out.append(th["y_inf"] + (th["y_0"] - th["y_inf"]) * (1 - s) + th["beta"] * i)
            s, i = s + th["eta"] * (1 - s), i + th["a"] * (1 - i)
    return np.array(out)


def test_kernel_matches_difference_equations():
    n = [3, 7, 10, 1, 6]
    r = [4.0, 33.0, 10.0, 300.0]
    np.testing.assert_allclose(M.predict(M.M_FULL, TRUE, M.make_breaks(n, r)),
                               brute_force(TRUE, n, r), atol=1e-13)


def test_closed_form_skill_and_break_recovery():
    s, i = M.latent_states(M.M_FULL, TRUE, BRK1)
    n_prac, n_brk = np.arange(120), np.repeat(np.arange(12), 10)
    g = 1 - TRUE["kappa"] * (1 - np.exp(-10 / TRUE["tau_c"]))
    np.testing.assert_allclose(1 - s, (1 - TRUE["eta"]) ** n_prac * g**n_brk, rtol=1e-12)
    before = i[9] + TRUE["a"] * (1 - i[9])
    assert i[10] == pytest.approx(before * np.exp(-10 / TRUE["tau_r"]), rel=1e-12)


@pytest.mark.parametrize("seed", range(20))
def test_state_invariants(seed):
    rng = np.random.default_rng(seed)
    th = {p: M._from_x(p, rng.uniform(*[M._to_x(p, b) for b in M.BOUNDS[p]])) for p in M.DYN}
    brk = M.make_breaks(rng.integers(1, 20, 15), rng.uniform(0.5, 400, 14))
    s, i = M.latent_states(M.M_FULL, th, brk)
    assert (s >= 0).all() and (s <= 1).all() and (np.diff(s) >= -1e-12).all()
    assert (i >= 0).all() and (i <= 1).all()
    inside = np.flatnonzero(brk[1:] == 0)
    assert (np.diff(i)[inside] >= -1e-12).all()
    _, il = M.latent_states(M.M_FULL_LIN, th, brk)
    assert (il >= 0).all()


def test_break_effects_monotonic_in_duration():
    s, i = zip(*[[v[10] for v in M.latent_states(M.M_FULL, TRUE, M.make_breaks([10, 1], [d]))]
                 for d in (1, 2, 5, 10, 30, 60, 120, 300)])
    assert (np.diff(s) > 0).all() and (np.diff(i) < 0).all()


@pytest.mark.parametrize("name", list(M.ALL_MODELS))
@pytest.mark.parametrize("scale", ["time", "logtime", "rate"])
def test_gradient_matches_finite_differences(name, scale):
    m = M.ALL_MODELS[name]
    y = M.predict(M.M_FULL, TRUE, BRK) + np.random.default_rng(1).normal(0, 0.1, len(BRK))
    y = {"time": y, "logtime": np.log(y), "rate": 5 / y}[scale]
    obj = M.Objective(m, [M.Data(BRK, y)], scale)
    x = np.array([M._to_x(p, {**TRUE, "alpha": 0.4}[p]) for p in obj.names])
    num = [(obj(x + e)[0] - obj(x - e)[0]) / 2e-6 for e in 1e-6 * np.eye(len(x))]
    np.testing.assert_allclose(obj(x)[1], num, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("name", list(M.ALL_MODELS))
def test_noiseless_parameter_recovery(name):
    m = M.ALL_MODELS[name]
    th = {k: v for k, v in {**TRUE, "alpha": 0.4}.items()
          if k in m.free or k in ("y_inf", "y_0") or (k == "beta" and m.has_ri)}
    if m.linear_ri:
        th["beta"] = 0.03
    f = M.fit(m, M.Data(BRK, M.predict(m, th, BRK)), n_starts=16, seed=3)
    for p, v in th.items():
        tol = 1e-3 * max(1.0, abs(v))      # absolute below 1, relative for time constants
        assert abs(f.theta[p] - v) < tol, (name, p, f.theta[p], v)


def test_linear_ri_scale_symmetry_is_exact():
    """Unbounded accrual: (a, beta) -> (c a, beta / c) leaves predictions unchanged."""
    st1 = M._states(BRK, 0.01, 0.1, 1.0, 18.0, 25.0, False, True)
    st2 = M._states(BRK, 0.01, 0.1, 0.2, 18.0, 25.0, False, True)
    np.testing.assert_allclose(0.03 * st1[:, 1], 0.15 * st2[:, 1], rtol=1e-12)


def test_single_break_length_ridge_is_exact():
    """Fixed break D: every (kappa, tau_c) with equal kappa(1-e^{-D/tau_c}) is equivalent."""
    K = TRUE["kappa"] * (1 - np.exp(-10 / TRUE["tau_c"]))
    alt = {**TRUE, "tau_c": 100.0, "kappa": K / (1 - np.exp(-10 / 100.0))}
    np.testing.assert_allclose(M.predict(M.M_FULL, TRUE, BRK1), M.predict(M.M_FULL, alt, BRK1),
                               atol=1e-12)
    assert np.abs(M.predict(M.M_FULL, TRUE, BRK) - M.predict(M.M_FULL, alt, BRK)).max() > 1e-2


def test_nested_models_never_fit_better():
    y = M.simulate(M.M_FULL, TRUE, BRK, 0.2, np.random.default_rng(5))
    f = M.fit_all(M.MODELS.values(), M.Data(BRK, y), seed=1)
    for q in ("M_OnlineRI", "M_OfflineWithRI", "M_OfflineOnly"):
        assert f["M_Full"].nll <= f[q].nll + 1e-5


def test_no_leakage_from_masked_observations():
    """Fits and predictions must not depend on the values of held-out observations."""
    y = M.simulate(M.M_FULL, TRUE, BRK, 0.1, np.random.default_rng(2))
    d = M.Data(BRK, y)
    train = d.block < 11
    y2 = y.copy()
    y2[~train] = 1e3 * np.random.default_rng(9).normal(size=(~train).sum())
    for m in M.MODELS.values():
        f1 = M.fit(m, d.masked(train), seed=0, n_starts=6)
        f2 = M.fit(m, M.Data(BRK, y2).masked(train), seed=0, n_starts=6)
        assert f1.nll == f2.nll and f1.theta == f2.theta
        np.testing.assert_array_equal(f1.predict(BRK), f2.predict(BRK))


def test_joint_fit_shares_dynamics():
    other = M.make_breaks([5] * 24, [30.0] * 23)
    t2 = {**TRUE, "y_inf": 0.8, "y_0": 2.9, "beta": 0.3}
    f = M.fit(M.M_FULL, [M.Data(BRK, M.predict(M.M_FULL, TRUE, BRK)),
                         M.Data(other, M.predict(M.M_FULL, t2, other))], n_starts=12)
    assert f.theta["kappa"] == pytest.approx(TRUE["kappa"], abs=1e-3)
    assert f.linear[1][2] == pytest.approx(0.3, abs=1e-3)


def test_information_criteria_count_model_dimension():
    """kappa and tau_c are one dimension with a single break length, two otherwise."""
    rng = np.random.default_rng(0)
    for brk, k in ((BRK1, 8), (BRK, 9)):
        y = M.simulate(M.M_FULL, TRUE, brk, 0.1, rng)
        assert M.fit(M.M_FULL, M.Data(brk, y), n_starts=4).k == k
