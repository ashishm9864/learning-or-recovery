"""Tests for the analyses of plan 10 (src/boot_variants.py, src/design_review.py)."""
import numpy as np
import pytest

from src import boot_variants as V
from src import design3 as D
from src import design_review as R
from src import models as M
from src import simulate2 as S2


def test_additive_consolidation_of_recent_practice_equals_recovery_plus_practice():
    """The identity behind the limit of every schedule: converted + unconverted trace = sequences done."""
    assert R.equivalence_check(50) < 1e-12


def test_practice_states_reduce_to_the_online_kernel():
    d = R.design(R.REC)
    L = D.layout(d["arms"][0])
    th = D.truth("T2", 0.0).th
    U = R.practice_states(L["brk"], th["eta"], 0.0, R.A_T, R.TAU_T, False)[:, 0]
    assert np.allclose(U, S2._states(D.H0, th, L["brk"], L["pos"])[:, 1], atol=1e-12)


def test_practice_gap_effect_is_calibrated():
    """kappa is set so that a 60 s rest after 10 sequences saves 50 ms at the mean A."""
    t = D.truth("T2", 0.0)
    k = R.pgap_kappa(50.0, t)
    A = np.mean([c[1] for c in S2.calibration()["worlds"][t.world]["linear"]])
    brk = np.r_[np.zeros(10), 60.0, np.zeros(2)]
    with_, without = (R.practice_states(brk, t.th["eta"], q, R.A_T, R.TAU_T, False)[10, 0] for q in (k, 0.0))
    # U just before the rest has shrunk once more than U_1, hence the factor (1 - eta)
    assert np.isclose(1000 * A * (without - with_) / (1 - t.th["eta"]), 50.0, rtol=1e-6)


def test_simulator_spread_factor():
    t, arm = D.truth("T2", 50.0), R.design(R.REC)["arms"][0]
    a = D.simulate_arm(t, 30, arm, np.random.default_rng(1))
    b = D.simulate_arm(t, 30, arm, np.random.default_rng(1), 1.0)
    z = D.simulate_arm(t, 30, arm, np.random.default_rng(1), 0.0)
    assert np.allclose(a["Y"], b["Y"], equal_nan=True)
    assert np.allclose(z["g60"], t.th["G60"]) and a["g60"].std() > 0


def test_power_se_includes_the_threshold():
    rng = np.random.default_rng(0)
    null, alt = rng.chisquare(1, 300), rng.chisquare(1, 2000) + 2
    r = R.power(null, alt, rng)
    assert r["se"] > 1.5 * np.sqrt(r["power"] * (1 - r["power"]) / len(alt))


def test_n80_interpolation():
    N = np.array([40.0, 80.0, 160.0])
    assert np.isclose(R.n80(N, np.array([0.4, 0.7, 0.9])), 80 * np.sqrt(2))
    assert R.n80(N, np.array([0.1, 0.2, 0.3])) == np.inf


def test_holm():
    adj, mult = V.holm(np.array([0.01, 0.04, 0.03]))
    assert np.allclose(adj, [0.03, 0.06, 0.06]) and np.allclose(mult, [3, 1, 2])


@pytest.mark.parametrize("v", ["free_start", "logtime", "gls", "first_scored"])
def test_variant_pipeline_detects_a_large_gain_and_not_its_absence(v):
    """Simulate, then fit: with little noise the LR is large when there is an offline gain and small when there is none."""
    o = V.opts(v)
    on, hyb = V.pair(o)
    rng = np.random.default_rng(4)
    nb = 24
    brk = M.make_breaks([8] * nb, [(5.0, 30.0, 120.0)[k % 3] for k in range(nb - 1)])
    block, pos = np.repeat(np.arange(nb), 8), np.tile(np.arange(1, 9), nb)
    th = dict(eta=0.02, a=0.05, tau_r=10.0, rho=10.0, phi=0.3, lam=2.0)
    lrs = []
    for g in (0.0, 0.3):
        S = []
        for _ in range(4):
            lin = (0.0 if o["scale"] == "logtime" else 1.0, 1.0, 0.3, -0.1, 0.1)
            m, t = (hyb, {**th, "G60": g, "s": 0.5}) if g else (on, th)
            y = M.gpredict(m, t, lin, brk, pos, o["scale"]) + S2.ar1_series(block, 0.02, 0.4, rng)
            S.append(M.Data(brk, np.where((pos > 1) | bool(o["first"]), y, np.nan), None, block, pos=pos))
        seeds = {on.name: [th], hyb.name: [{**th, "G60": max(g, 0.05), "s": 0.5}]}
        lrs.append(V.fit_pair(S, o, 1, seeds)["lr"])
    assert lrs[0] < 12 < 100 < lrs[1]


def test_neural_predictors_follow_the_model_states():
    """The per-rest amounts must add up to the jumps of the model's own states U and I over each rest."""
    from src import neural_predictors as N
    t = D.truth("T2", 50.0)
    arm = dict(lens=[5, 3, 7, 4], rests=[10.0, 120.0, 2.0])
    brk = M.make_breaks(arm["lens"], arm["rests"])
    pos = np.concatenate([np.arange(1, n + 1) for n in arm["lens"]]).astype(float)
    X = S2._states(D.H1, t.th, brk, pos)
    first = np.flatnonzero(brk > 0)
    x = N.rest_amounts(arm, t.th, np.array([0.6, 0.8, 4.0, 0.0, 0.3]))
    assert np.allclose(x[:, 3], X[first, 1], atol=1e-12)
    assert np.allclose(x[:, 4], X[first, 2], atol=1e-12)
    before = X[first - 1, 1] * (1 - t.th["eta"])
    assert np.allclose(x[:, 1], 800.0 * (before - X[first, 1]), atol=1e-9)


def test_power_error_includes_the_error_of_the_threshold():
    """With a null sample as small as the alternative, resampling both must give a larger SE than resampling the alternative."""
    from src.design_review import power
    rng = np.random.default_rng(5)
    null, alt = rng.gamma(1.0, 2.0, 200), rng.gamma(1.0, 2.0, 200) + 3.0
    r = power(null, alt, np.random.default_rng(1))
    thr = np.quantile(null, 0.95)
    naive = np.sqrt(r["power"] * (1 - r["power"]) / len(alt))
    assert np.isclose(r["power"], (alt > thr).mean())
    assert r["se"] > 1.3 * naive
    assert r["lo"] <= r["power"] <= r["hi"]


def test_labels_replace_every_code_name():
    from src.labels import clean, mlabel
    assert mlabel("Hyb_RI2_R1") == "Hyb·RI2+R" and mlabel("On_RI1_R0") == "On·RI1"
    assert "_" not in clean("Hyb_RI2_R1 against On_RI2_R1")


def test_manuscript_has_no_internal_names():
    """The text of the paper must not use the working names of the stages, plans or models."""
    import re
    from src.config import ROOT
    text = re.sub(r"<<[^>]*>>", "", (ROOT / "paper" / "main.src.tex").read_text())
    text = re.sub(r"(?m)^%.*$|\\(?:ref|label|input|includegraphics)(?:\[[^\]]*\])?\{[^}]*\}|\\newcommand\{\\Task\}.*", "", text)
    bad = re.findall(r"Task~?\s?\d|Benchmark \d|addendum|docs/review\.md|\b(?:Hyb|On|Off)\\?_RI\d\\?_R\d", text)
    assert not bad, bad


def test_captions_and_tables_have_no_internal_names():
    import json
    import re
    from src.config import ROOT
    text = {k: v["text"] for k, v in json.loads((ROOT / "figures" / "captions.json").read_text()).items()}
    text |= {f.name: re.sub(r"\\label\{[^}]*\}", "", f.read_text()) for f in (ROOT / "paper" / "tables").glob("*.tex")}
    bad = {k: re.findall(r"Task~?\s?\d|Benchmark \d|addendum|[Pp]lan \d\d|\b(?:Hyb|On|Off)\\?_RI\d\\?_R\d", t) for k, t in text.items()}
    assert not any(bad.values()), {k: v for k, v in bad.items() if v}
