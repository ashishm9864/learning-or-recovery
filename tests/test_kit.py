"""Tests for the decisive-experiment kit (Task 8): schedule, browser output, loaders, analysis."""
import json
import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import data_preprocess as DP
from src import kit_analysis as KA
from src import kit_build as KB
from src import kit_simulate as KS

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures" / "kit_demo_session.csv"
KIT_JS = ROOT / "kit" / "task" / "kit.js"


def test_schedule_is_the_recommended_design():
    d = KB.recommended()
    s = KB.schedule()
    assert s["name"] == d["name"] and len(s["arms"]) == len(d["arms"])
    for k, a in enumerate(d["arms"], 1):
        assert s["arms"][str(k)] == [0.0] + a["rests"]
        assert len(s["arms"][str(k)]) == len(a["lens"]) == s["n_blocks"]
        assert set(a["lens"]) == {s["seq_per_block"]}
    js = KB.SCHEDULE_JS.read_text()
    assert json.loads(js[js.index("{"):js.rindex("}") + 1]) == json.loads(json.dumps(s))


def test_browser_demo_output_is_scored_correctly():
    s = DP.events_to_sequences(DP.read_kit_csv(FIX), "kit")
    assert list(s.block) == [1, 1, 2, 2, 3, 3] and list(s.pos) == [1, 2, 1, 2, 1, 2]
    assert s["first"].tolist() == [True, False] * 3
    assert s.post_error.tolist() == [False, False, True, False, False, False]    # a wrong key in block 2
    np.testing.assert_allclose(s.rest_before.unique(), [0.0, 2.0029, 3.0034], atol=1e-4)
    np.testing.assert_allclose(s.rest_scheduled.unique(), [0.0, 2.0, 3.0])
    np.testing.assert_allclose(s.y.iloc[1], (501.20 - 491.70) / 1000, atol=1e-6)
    assert "1834ed245f6e456a" in set(s.participant)          # the hash, never a raw ID


def test_keys_outside_blocks_are_ignored():
    ev = pd.DataFrame(dict(participant="p", condition="c", block=[1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2],
                           event=["block_start"] + ["key"] * 5 + ["block_end", "key", "block_start"] + ["key"] * 5,
                           key=["", "4", "1", "3", "2", "4", "", "4", ""] + list("41324"),
                           t=[0, .1, .2, .3, .4, .5, .5, 5.0, 10.5, 10.6, 10.7, 10.8, 10.9, 11.0],
                           rest_scheduled=[0] * 7 + [10] * 7))
    s = DP.events_to_sequences(ev, "x")
    assert len(s) == 2 and not s.post_error.any()             # the rest key at t = 5 s is not part of block 2
    np.testing.assert_allclose(s.rest_before, [0.0, 10.0])


def test_onsets_loader_for_a_guitar_pilot(tmp_path):
    riff = ["E2", "A2", "D3", "A2", "E2"]
    rows = [dict(participant="g1", block=1, event="block_start", t=0.0, id="")]
    t = 0.0
    for k in riff * 3:
        t += 0.25
        rows.append(dict(participant="g1", block=1, event="onset", t=t, id=k))
    rows.append(dict(participant="g1", block=1, event="block_end", t=t, id=""))
    rows.append(dict(participant="g1", block=2, event="block_start", t=t + 30.0, id=""))
    for k in ["E2", "A2", "G2"] + riff:
        t += 0.25
        rows.append(dict(participant="g1", block=2, event="onset", t=t + 30.0, id=k))
    rows.append(dict(participant="g1", block=2, event="block_end", t=t + 30.0, id=""))
    f = tmp_path / "pilot.csv"
    pd.DataFrame(rows).to_csv(f, index=False)
    s = DP.events_to_sequences(DP.read_onsets_csv(f), "pilot", pattern=tuple(riff))
    assert s.groupby("block").size().tolist() == [3, 1]
    assert s[s.block == 2].post_error.all()
    np.testing.assert_allclose(s[s.block == 2].rest_before, 30.0)
    np.testing.assert_allclose(s.y.iloc[1], 1.25)


def test_qc_is_the_project_rule():
    ev = DP.read_kit_csv(FIX)
    d, drop = DP.apply_qc(DP.events_to_sequences(ev, "kit"), {"kit": 40})
    assert drop == ["1834ed245f6e456a"] and not d.use[d["first"] | d.post_error].any()


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_browser_scanner_matches_python_scan_block():
    rng = np.random.default_rng(0)
    cases = [list(map(str, rng.choice([1, 2, 3, 4], size=int(n), p=[.3, .15, .25, .3]))) for n in rng.integers(5, 400, 60)]
    cases += [list("41324413244132"), list("4132441324"), list("44132413241324")]
    script = (f"const K = require({json.dumps(str(KIT_JS))});"
              "const cases = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
              "const out = cases.map(ks => { const s = new K.SequenceScanner([4,1,3,2,4]); const ends = [];"
              "ks.forEach((k, j) => { if (s.push(k)) ends.push(j); }); return ends; });"
              "const rows = [{block: 1, phase: 'task', event: 'key', key: ',', t_ms: '1.00', rest_scheduled_s: 0}];"
              "console.log(JSON.stringify({ends: out, csv: K.toCSV(rows)}));")
    r = subprocess.run(["node", "-e", script], input=json.dumps(cases), capture_output=True, text=True, check=True)
    res = json.loads(r.stdout)
    for ks, ends in zip(cases, res["ends"]):
        n_py = len(DP.scan_block(np.array(ks), np.arange(len(ks), dtype=float), pattern=tuple("41324")))
        ref, i = [], 0                       # end index of each match of the same greedy scan
        while i + 5 <= len(ks):
            if ks[i:i + 5] == list("41324"):
                ref.append(i + 4)
                i += 5
            else:
                i += 1
        assert n_py == len(ref) and ends == ref
    assert res["csv"].splitlines()[1].count('","') == 1      # a comma key is quoted


def _sim(tmp, n, eff, seed):
    warnings.simplefilter("ignore")
    KS.simulate_sessions(tmp, n, eff, "T2", seed=seed)
    return tmp


def test_sessions_are_anonymised_and_deduplicated(tmp_path):
    d = _sim(tmp_path / "d", 1, 0.0, 4)
    f = sorted(d.glob("*.csv"))
    k = pd.read_csv(f[0], dtype=str)
    k.assign(session="again", started="2099-01-01T00:00:00.000Z").to_csv(d / "kit_repeat.csv", index=False)
    k2 = pd.read_csv(f[1], dtype=str)
    k2[k2.block.astype(int) <= 10].assign(participant="short").to_csv(d / "kit_short.csv", index=False)
    ev, log = KA.load_sessions(d)
    assert log["repeat_sessions_dropped"] == 1 and log["incomplete_sessions_dropped"] == 1
    assert set(ev.participant) == {f"K{i:03d}" for i in range(1, 5)}


def test_simulate_then_analyse_recovers_a_large_gain(tmp_path):
    d = _sim(tmp_path / "d", 8, 150.0, 11)
    res = KA.analyse(d, tmp_path / "o", B=10, B_max=10, B_ri1=5, n_ci=10, n_jobs=1, seed=5)
    pr = res["primary"]
    assert sum(v["analysed"] for v in res["qc"]["arms"].values()) == 32
    assert pr["lr"] > 10 and 50 < pr["gain_ms"] < 400 and pr["p"] <= 1 / 11 + 1e-9
    out = (tmp_path / "o" / "kit_sequences.csv").read_text()
    assert "simulated-" not in out and (tmp_path / "o" / "kit_report.md").exists()


def test_simulate_then_analyse_without_offline_learning(tmp_path):
    d = _sim(tmp_path / "d", 8, 0.0, 12)
    res = KA.analyse(d, tmp_path / "o", B=10, B_max=10, n_ci=0, n_jobs=1, seed=6, secondary=False)
    assert res["primary"]["gain_ms"] < 60


def test_preregistration_renders():
    if not KB.PREREG_SRC.exists():
        pytest.skip("no preregistration source")
    missing = KB.write_prereg(KB.schedule())
    assert not [m for m in missing if not m.startswith("kit.validation")], missing
