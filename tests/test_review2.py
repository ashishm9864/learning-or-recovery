"""Tests for the analyses of plan 11."""
import numpy as np
import pandas as pd
import pytest

from src import boot_variants as V
from src import models as M
from src import pooled_power as P
from src import review2_checks as R
from src import simulate2 as S2
from src import spread_own as O

TH = dict(eta=0.02, a=0.05, tau_r=10.0, rho=10.0, phi=0.3, lam=2.0, G60=0.2, s=0.5)
LIN = (1.0, 1.0, 0.3, -0.1, 0.1)


def people(n=4, bump=None, lin=LIN, sd=0.02, seed=3, nb=20):
    rng = np.random.default_rng(seed)
    brk = M.make_breaks([8] * nb, [(5.0, 30.0, 120.0)[k % 3] for k in range(nb - 1)])
    block, pos = np.repeat(np.arange(nb), 8), np.tile(np.arange(1, 9), nb)
    out = []
    for i in range(n):
        y = M.gpredict(M.gmodel("Hyb_RI2_R1"), TH, lin, brk, pos) + S2.ar1_series(block, sd, 0.4, rng)
        if bump is not None:
            y = y + bump[block]
        out.append(M.Data(brk, np.where(pos > 1, y, np.nan), None, block, f"c|{i}", pos))
    return out


def test_free_ri_term_takes_either_sign():
    """A negative RI coefficient is recovered by the free-sign model and set to zero without it."""
    S = people(1, lin=(1.0, 1.0, -0.3, 0.0, 0.1), sd=1e-4)
    free, con = M.GModel("hybrid", "RI2", 1, True, True), M.gmodel("Hyb_RI2_R1")
    f, g = (M.gfit(m, S, n_starts=2, n_screen=10, seeds=[TH]) for m in (free, con))
    assert f.model == "Hyb_RI2_R1fs" and np.isclose(f.linear[0][2], -0.3, atol=0.02) and g.linear[0][2] >= 0
    assert f.nll < g.nll - 10 and M.nested_in(con, free) and not M.nested_in(free, con)


def test_free_ri_gradient():
    S = people(2, lin=(1.0, 1.0, -0.3, 0.0, -0.1))
    obj = M.GObjective(M.GModel("hybrid", "RI2", 1, True, True), S)
    x = obj.to_x(TH) + 0.01
    g = obj(x)[1]
    num = [(obj(x + h)[0] - obj(x - h)[0]) / 2e-6 for h in 1e-6 * np.eye(len(x))]
    assert np.allclose(g, num, rtol=1e-3, atol=1e-2)


def test_offsets_statistic_by_hand():
    s = M.Data(np.zeros(4), np.ones(4), np.array([1.0, 1.0, 2.0, 0.0]), np.array([1, 1, 2, 2]), "a|1", np.array([1.0, 2, 1, 2]))
    e = [np.array([1.0, 3.0, -1.0, np.nan])]
    s2 = (1 + 9 + 2) / 3
    o = V.offsets(e, [s])
    assert np.isclose(o["t_block"], (16 / 2 + 4 / 2) / s2)
    assert o["prof_block"]["ms"] == [2000.0, -1000.0]


def test_lack_of_fit_pipeline():
    """Small statistics when the hybrid model is true; large ones when blocks have offsets the model cannot make."""
    o = V.opts("lof")
    bump = 0.08 * np.where(np.arange(20) % 4 < 2, 1, -1)
    a, b = (V.fit_pair(people(6, q), o, 1, {"Hyb_RI2_R1": [TH], "Hyb_RI2_R1fs": [TH]}) for q in (None, bump))
    assert b["t_block"] > 10 * a["t_block"]
    ob = dict(theta=a["on"].theta, linear=a["on"].linear, sigma=[0.02] * 6, rho_ar=0.4)
    S = V.simulate_null(people(6), ob, o, np.random.default_rng(1))
    assert len(S) == 6 and V.fit_pair(S, o, 1)["on"].model == "Hyb_RI2_R1"


def test_countdown_and_all_participants():
    S0, S1 = (V.for_opts("das_2025_exp1", V.opts(v)) for v in ("free_start", "countdown0"))
    assert len(S0) == len(S1) == 70 and {3.0, 303.0} <= M.break_lengths(S0) and not {3.0, 303.0} & M.break_lengths(S1)
    assert len(V.for_opts("das_2025_exp1", V.opts("das1_all"))) == 85
    assert len(V.for_opts("gupta_rickard_2022", V.opts("gr22_single"))) == 156


def test_variant_series_equal_the_primary_ones():
    from src import bootstrap4 as B4
    for a, b in zip(B4.real_series("das_2025_exp1"), V.for_opts("das_2025_exp1", V.DEFAULT)):
        assert np.allclose(a.w, b.w) and np.allclose(a.y[a.w > 0], b.y[b.w > 0]) and np.array_equal(a.brk, b.brk)


def test_spread_recipe():
    rng = np.random.default_rng(0)
    mk = lambda kind, sd: pd.DataFrame(dict(dataset="x", kind=kind, i=0, eta=np.exp(-4 + sd * rng.standard_normal(4000)),  # noqa: E731
                                            tau_r=np.exp(3 + sd * rng.standard_normal(4000))))
    s = O.summarise(pd.concat([mk("real", 0.5), mk("simulated", 0.3)]))["x"]["between_sd_log"]
    assert abs(s["eta"] - 0.4) < 0.04 and abs(s["tau_r"] - 0.4) < 0.04


def test_pooled_simulation_and_group_means_agree():
    from src import design3 as D
    from src.design_review import REC, design
    S, G, ms = P.simulate(design(REC), D.truth("T2", 50.0), 12, 1.0, np.random.default_rng(1))
    assert len(S) == 12 and len(G) == len(design(REC)["arms"]) and 10 < ms < 150
    y = np.nanmean([np.where(s.w > 0, s.y, np.nan) for s in S if s.label.startswith("0|")], axis=0)
    ok = G[0].w > 0
    assert np.allclose(y[ok], G[0].y[ok])


def test_published_gain_conversion():
    g = R.size()
    v = g["early_keys_per_s"]
    assert np.isclose(g["gain_ms_per_rest"], 1000 * (5 / v - 5 / (v + 0.269)))
    assert 0 < g["planned_10s_ms"] < 50


@pytest.mark.parametrize("k", ["N80_T2", "N80_W"])
def test_rank_agreement_uses_all_designs(k):
    r = R.ranks()[k]
    assert r["designs"] == 7 and -1 <= r["rho"] <= 1


def test_family_holm_keeps_the_family_of_five_for_p_and_its_upper_limit():
    """A variant run on one data set is corrected with the other four primary p values; the upper limit uses the same multiplier."""
    from src import boot_variants as V
    f = V.RESULTS / "task4_bootstrap_ext.csv"
    if V.SMOKE or not f.exists():
        pytest.skip("needs the extended primary test")
    t = pd.DataFrame([dict(variant="countdown0", dataset="das_2025_exp1", p=0.024, p_mc_hi=0.034, p_holm=0.024, p_holm_mc_hi=0.034)])
    r = V.family_holm(t.copy()).iloc[0]
    assert r.p_holm == pytest.approx(3 * 0.024) and r.p_holm_mc_hi == pytest.approx(3 * 0.034)      # third smallest of five
