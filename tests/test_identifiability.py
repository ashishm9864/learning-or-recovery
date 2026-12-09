"""Fisher information, structural rank and the control model."""
import numpy as np
import pytest

from src import models as M
from src.config import TRUTH_FULL
from src.fit_and_eval import FULL2, ONLINE2, holm, ridge_ends
from src.identifiability import PARAMS, breaks, fim_metrics, jacobian

VARIED = [5, 60, 15, 120, 8, 40, 3, 90, 20, 10, 300]


def test_jacobian_matches_finite_differences():
    brk, J = breaks(VARIED), None
    J = jacobian(TRUTH_FULL, brk)
    for i, p in enumerate(PARAMS):
        h = 1e-6 * max(abs(TRUTH_FULL[p]), 1e-2)
        up, dn = ({**TRUTH_FULL, p: TRUTH_FULL[p] + s * h} for s in (1, -1))
        num = (M.predict(M.M_FULL, up, brk) - M.predict(M.M_FULL, dn, brk)) / (2 * h)
        np.testing.assert_allclose(J[:, i], num, atol=1e-6, err_msg=p)


@pytest.mark.parametrize("rest", [5.0, 10.0, 60.0])
def test_one_break_length_is_rank_deficient(rest):
    assert fim_metrics(TRUTH_FULL, breaks([rest] * 11), 0.07)["rank"] == 7


def test_varied_breaks_restore_full_rank():
    assert fim_metrics(TRUTH_FULL, breaks(VARIED), 0.07)["rank"] == 8


def test_gain_at_trained_break_is_estimable_when_kappa_is_not():
    m = fim_metrics(TRUTH_FULL, breaks([10.0] * 11), 0.07)
    assert m["K10_estimable"] and m["se_kappa"] == "unbounded" and np.isfinite(m["se_K10"])


def test_two_timescale_ri_contains_the_one_timescale_model():
    """With phi = 0, the control equals the hybrid with linear RI accrual."""
    brk = breaks(VARIED)
    th = dict(eta=0.01, kappa=0.1, tau_c=20.0, tau_fast=30.0, tau_slow=400.0, phi=0.0)
    U, I = FULL2.basis(th, brk)
    s, i = M.latent_states(M.M_FULL_LIN, dict(eta=0.01, kappa=0.1, tau_c=20.0, tau_r=30.0, a=1.0), brk)
    np.testing.assert_allclose(1 - U, s, atol=1e-12)
    np.testing.assert_allclose(I, i, atol=1e-12)
    y = M.simulate(M.M_FULL, TRUTH_FULL, brk, 0.07, np.random.default_rng(0))
    f1 = ONLINE2.fit(M.Data(brk, y), 6, 0)
    f2 = FULL2.fit(M.Data(brk, y), 6, 0, [f1["theta"]])
    assert f2["nll"] <= f1["nll"] + 1e-6 and f2["k"] == f1["k"] + 2


def test_ridge_ends_fit_training_equally_and_forecast_differently():
    brk = breaks([10.0] * 10 + [300.0])
    d = M.Data(brk, M.simulate(M.M_FULL, {**TRUTH_FULL, "kappa": 0.4}, brk, 0.02, np.random.default_rng(1)))
    train = d.block < d.block.max()
    f = M.fit(M.M_FULL, d.masked(train), n_starts=12)
    lo, hi = (ridge_ends(f, 10.0)[k].predict(brk) for k in ("ridge_min", "ridge_max"))
    np.testing.assert_allclose(lo[train], hi[train], atol=1e-8)
    assert (lo[~train] >= hi[~train] - 1e-9).all()


def test_holm():
    np.testing.assert_allclose(holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])


def test_summary_file_matches_results():
    """RESULTS_SUMMARY.md is exactly what the current artifacts produce."""
    from src.summarise import ROOT, render
    f = ROOT / "RESULTS_SUMMARY.md"
    if not f.exists():
        pytest.skip("run src.summarise first")
    assert f.read_text() == render()


def test_profile_interval_contains_estimate_on_a_coarse_grid():
    """Ends are located by bisection, so they do not depend on grid spacing."""
    from src.identifiability import profile
    brk = breaks(VARIED)
    d = M.Data(brk, M.simulate(M.M_ONLINE_RI, {k: TRUTH_FULL[k] for k in ("y_inf", "y_0", "eta", "a", "beta", "tau_r")}, brk, 0.005, np.random.default_rng(3)))
    a, b = (profile(d, "eta", g, M.M_ONLINE_RI) for g in (np.array([1e-4, 0.05, 0.3]), np.linspace(0.002, 0.03, 15)))
    assert a["ci_lo"] < a["mle"] < a["ci_hi"]
    np.testing.assert_allclose([a["ci_lo"], a["ci_hi"]], [b["ci_lo"], b["ci_hi"]], rtol=0.02)
