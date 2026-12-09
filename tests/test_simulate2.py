"""Simulation engine v2 (src/simulate2.py): noise process, QC, effect sizes, simulate-then-fit recovery."""
import numpy as np
import pytest

from src import simulate2 as S2

pytestmark = pytest.mark.skipif(not S2.CAL.exists(), reason="needs results/task2_calibration.json (python -m src.simulate2 --calibrate)")


def test_ar1_has_the_requested_lag1_correlation_and_sd():
    rng = np.random.default_rng(0)
    sig = np.full(4000, 0.2)
    e = S2.ar1(4000, 12, sig, 0.4, rng).reshape(4000, 12, S2.N_SEQ)
    x, y = e[..., :-1].ravel(), e[..., 1:].ravel()
    assert abs(np.corrcoef(x, y)[0, 1] - 0.4) < 0.01
    assert abs(e.std() - 0.2) < 0.003
    # the process restarts at each block: last sequence of a block vs first of the next is uncorrelated
    assert abs(np.corrcoef(e[:, :-1, -1].ravel(), e[:, 1:, 0].ravel())[0, 1]) < 0.02


def test_ar1_series_matches_block_layout():
    rng = np.random.default_rng(1)
    block = np.repeat(np.arange(3000), 10)
    e = S2.ar1_series(block, 1.0, 0.4, rng)
    same = block[1:] == block[:-1]
    assert abs(np.corrcoef(e[:-1][same], e[1:][same])[0, 1] - 0.4) < 0.05
    assert abs(np.corrcoef(e[:-1][~same], e[1:][~same])[0, 1]) < 0.06


def test_simulated_study_applies_the_scoring_rules():
    cal = S2.calibration()
    s = S2.simulate(S2.world_truth("On_RI1_R1"), 300, "D1", np.random.default_rng(2))
    Y, pos = s["Y"], s["pos"]
    assert np.isnan(Y[:, pos == 1]).all()                      # first sequences never scored
    drop = 1 - s["frac_scored"]
    assert cal["p_drop"] < drop < cal["p_drop"] + 2 * cal["p_out"] + 0.03
    assert np.nanmin(Y) >= 0.15


def test_effect_truth_hits_the_target_gain():
    for ms in (25.0, 50.0, 100.0):
        for ri in ("RI1", "RI2"):
            assert abs(S2.mean_gain_ms(S2.effect_truth(ms, ri)) - ms) < 1e-6
    assert S2.mean_gain_ms(S2.effect_truth(0.0, "RI1")) == 0.0
    # the simulated cohort's gain matches the population value on average (mean-preserving spread of G60)
    t = S2.effect_truth(50.0, "RI1")
    rng = np.random.default_rng(5)
    ms = [S2.simulate(t, 400, "D1", rng)["true_ms"] for _ in range(5)]
    assert abs(np.mean(ms) - 50.0) < 6.0


def test_cell_truth_uses_the_slow_component_for_two_timescale_ri():
    t = S2.cell_truth(0.15, 30.0, 50.0, "RI2", True)
    th = t.th
    assert t.model == "Hyb_RI2_R1" and abs(th["rho"] * th["tau_r"] - S2.SLOW_TAU) < 1e-9
    assert abs(th["G60"] - 0.15 * (1 - np.exp(-2.0))) < 1e-9
    assert S2.cell_truth(0.0, 30.0, 150.0, "RI2", False).th["rho"] == 1.5


def test_simulate_then_fit_recovers_offline_learning_in_an_easy_case():
    """No between-person spread, no autocorrelation, large N, varied rests: G60 recovered, LR large."""
    rng = np.random.default_rng(3)
    t = S2.cell_truth(0.4, 30.0, 50.0, "RI1", True)
    s = S2.simulate(t, 320, "D3", rng, ar=False, spread=False)
    res, fits = S2.test_pairs(S2.group_data(s), seed=0, pairs=("RI1",))
    assert res["lr_RI1"] > 20
    assert abs(res["G60_RI1"] - t.th["G60"]) < 0.08
    # and no offline learning is found when there is none
    t0 = S2.cell_truth(0.0, 30.0, 50.0, "RI1", True)
    s0 = S2.simulate(t0, 320, "D3", rng, ar=False, spread=False)
    assert S2.test_pairs(S2.group_data(s0), seed=0, pairs=("RI1",))[0]["lr_RI1"] < 10


def test_profile_interval_contains_the_estimate():
    rng = np.random.default_rng(4)
    t = S2.cell_truth(0.25, 30.0, 50.0, "RI1", True)
    g = S2.group_data(S2.simulate(t, 80, "D2", rng))
    res, fits = S2.test_pairs(g, 0, ("RI1",))
    p = S2.profile(g, "RI1", fits["Hyb_RI1_R1"], [fits["On_RI1_R1"]], 0)
    lo = 0.0 if np.isnan(p["ci_lo"]) else p["ci_lo"]
    hi = 1.0 if np.isnan(p["ci_hi"]) else p["ci_hi"]
    assert lo - 1e-6 <= res["G60_RI1"] <= hi + 1e-6
    assert min(v for k, v in p.items() if k.startswith("plr_")) >= -1e-6
