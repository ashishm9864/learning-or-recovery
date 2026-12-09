"""Automated audit of saved artifacts. Writes results/audit.json; exit code 1 on any FAIL.

PASS  verified      FLAG  a limitation that must be reported, not hidden      FAIL  an error
"""
from __future__ import annotations

import hashlib
import json
import math
import sys

import numpy as np
import pandas as pd
from PIL import Image

from . import models as M
from .config import FIGURES, RESULTS, SMOKE, save_json
from .data_preprocess import RAW
from .fit_and_eval import holdout, phases
from .human import load, series

FIGS = ("fig1_rival_worlds", "fig2_identifiability", "fig3_optimal_design", "fig4_human_fits")
FIT_TABLES = ("benchmark3_group_fits.csv", "benchmark3_individual_fits.csv", "benchmark3_pooled_fits.csv")
T1_FITS = ("task1_group_fits.csv", "task1_individual_fits.csv", "task1_pooled_fits.csv")
checks: list[dict] = []


def add(name: str, status: str, detail: str) -> None:
    checks.append(dict(check=name, status=status, detail=detail))
    print(f"[{status}] {name}: {detail}", flush=True)


def ok(name: str, good: bool, detail: str, bad: str = "FAIL") -> None:
    add(name, "PASS" if good else bad, detail)


def js(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def nonfinite(o) -> int:
    if isinstance(o, dict):
        return sum(map(nonfinite, o.values()))
    if isinstance(o, list):
        return sum(map(nonfinite, o))
    return int(o is None or isinstance(o, float) and not math.isfinite(o))


def audit_finite() -> None:
    bad, n = {}, 0
    for f in sorted(RESULTS.glob("*.csv")):
        if f.name in T1_FITS:      # empty cells = parameter not in the model; checked structurally in audit_task1
            continue
        d = pd.read_csv(f)
        num = d.select_dtypes("number").to_numpy(float)
        k = int(d.isna().sum().sum() + np.isinf(num).sum())
        n += d.size
        if k:
            bad[f.name] = k
    for f in sorted(RESULTS.glob("*.json")):
        k = nonfinite(json.loads(f.read_text()))
        if k:
            bad[f.name] = k
    # With smoke-test counts (2-4 replicates) a correlation can be undefined; that is a FLAG there, a FAIL in a real run.
    ok("no NaN or Inf in results/", not bad, f"{n} CSV cells and all JSON files checked; offending files: {bad or 'none'}", "FLAG" if SMOKE else "FAIL")


def audit_checksums() -> None:
    man = json.loads((RAW / "manifest.json").read_text())
    files = [r for s in man["sources"].values() for r in s]
    root = RAW.parents[1]
    good = sum(hashlib.sha256((root / r["file"]).read_bytes()).hexdigest() == r["sha256"] for r in files)
    ok("raw files match manifest SHA-256", good == len(files) and not man["failed"], f"{good}/{len(files)} files")
    src_ok = [bool(r.get("matches_osf", r.get("matches_source"))) for r in files]
    ok("checksums agree with the repository (OSF SHA-256; OpenNeuro MD5 of the pinned S3 version)", all(src_ok), f"{sum(src_ok)}/{len(files)} files")


def audit_fits() -> None:
    for t in (*FIT_TABLES, *T1_FITS):
        d = pd.read_csv(RESULTS / t)
        low = d[d.n_agree < 3]
        ok(f"at least 3 restarts within 1e-3 NLL: {t}", low.empty, f"{len(d) - len(low)}/{len(d)} fits; below 3: {low.groupby('model').size().to_dict() or 'none'}", "FLAG")
        ic = np.abs(d.bic - (2 * d.nll + d.k * np.log(d.n))).max() + np.abs(d.aic - (2 * d.nll + 2 * d.k)).max()
        ok(f"AIC/BIC recomputed from NLL, k, n: {t}", ic < 1e-6, f"max discrepancy {ic:.1e}")
        if t in T1_FITS:           # nesting and bounds of the Task 1 family: audit_task1
            continue
        key = [c for c in ("dataset", "scale", "first_seq_scored", "condition", "participant") if c in d]
        w, worst = d.pivot(index=key, columns="model", values="nll"), -np.inf
        for big, small in (("M_Full", "M_OnlineRI"), ("M_Full", "M_OfflineOnly"), ("M_Full", "M_OfflineWithRI"), ("M_FullTwoRI", "M_OnlineTwoRI")):
            if big in w:
                worst = max(worst, float((w[big] - w[small]).max()))
        ok(f"larger nested model never fits worse: {t}", worst < 1e-3, f"largest NLL excess {worst:.1e}")
        b = d[d.model == "M_Full"]
        share = float((b.at_bounds != "none").mean())
        ok(f"M_Full parameters inside bounds: {t}", share == 0, f"{100 * share:.0f}% of M_Full fits have a parameter at a bound (a symptom of weak identifiability)", "FLAG")
    mc = pd.read_csv(RESULTS / "benchmark2_mc_trials.csv")
    ok("at least 3 restarts agree: Monte Carlo M_Full fits", bool((mc.n_agree_full >= 3).all()), f"{int((mc.n_agree_full >= 3).sum())}/{len(mc)} fits", "FLAG")


def audit_intervals() -> None:
    sets = [*js("benchmark2_profiles.json")["profiles"], *js("benchmark3_group_profiles.json").values(), *js("benchmark3_pooled_profiles.json").values()]
    bad = sum(not p["ci_lo"] - 1e-9 <= p["mle"] <= p["ci_hi"] + 1e-9 for p in sets)
    neg = sum(min(p["lr"]) < -1e-6 for p in sets)
    ok("every profile interval contains its estimate", bad + neg == 0, f"{len(sets) - bad}/{len(sets)} intervals; {neg} profiles with a negative LR")


def audit_holdout() -> None:
    """Retention scores are reproduced from training rows alone and ignore the test values."""
    ref = pd.read_csv(RESULTS / "benchmark3_individual_holdout.csv").set_index(["participant", "split", "model"])
    same = moved = total = 0
    worst = 0.0
    rng = np.random.default_rng(0)
    for ds in ("gupta_rickard_2024", "gupta_rickard_2022"):
        d = load(ds)
        for cond, dc in d.groupby("condition"):
            fitted = set(ref.index.get_level_values("participant"))      # all participants, or the smoke subset
            ids = [(i, p) for i, ((_, p), _) in enumerate(d.groupby(["condition", "participant"])) if p in set(dc.participant) & fitted]
            seed, pid = ids[len(ids) // 2]
            g = d[d.participant == pid]
            s, (train, test) = series(g), phases(g)
            assert not train & test and max(train) < min(test)
            keep = np.isin(s.block, list(train | test))
            s = s.masked(keep)
            for r in holdout(s, train, test, float(cond[1:]), seed=seed):
                if r["split"] == "retention":
                    worst = max(worst, abs(r["rmse"] - ref.loc[(pid, "retention", r["model"]), "rmse"]))
            tr = np.isin(s.block, list(train))
            y2 = np.where(tr, s.y, rng.uniform(0.2, 50, len(s.y)))
            for m in M.MODELS.values():
                f1 = M.fit(m, s.masked(tr), n_starts=6, seed=0)
                f2 = M.fit(m, M.Data(s.brk, y2, s.w, s.block, s.label).masked(tr), n_starts=6, seed=0)
                total += 1
                same += f1.theta == f2.theta and np.array_equal(f1.predict(s.brk), f2.predict(s.brk))
            moved += 1
    ok("retention data held out: forecasts unchanged when test values are replaced by noise", same == total, f"{same}/{total} model fits identical in {moved} participants")
    ok("stored retention scores are reproducible", worst < 1e-6, f"max RMSE difference {worst:.1e} s")


def audit_figures() -> None:
    bad = []
    for f in FIGS:
        png, pdf = FIGURES / f"{f}.png", FIGURES / f"{f}.pdf"
        if not (png.exists() and pdf.exists()) or pdf.read_bytes()[:4] != b"%PDF" or round(Image.open(png).info["dpi"][0]) != 300:
            bad.append(f)
    ok("figures exist as 300 DPI PNG and PDF", not bad, f"{len(FIGS) - len(bad)}/{len(FIGS)}")
    newest = max(p.stat().st_mtime for p in RESULTS.glob("benchmark*"))
    ok("figures are newer than the results they show", not bad and min((FIGURES / f"{f}.png").stat().st_mtime for f in FIGS) > newest, "modification times compared")


def audit_paper_numbers() -> None:
    """results/paper_numbers.json: every entry names an existing results file and has a value."""
    f = RESULTS / "paper_numbers.json"
    if not f.exists():
        ok("paper numbers file exists", False, "results/paper_numbers.json missing")
        return
    d = json.loads(f.read_text())
    root = RESULTS.parent
    bad_src = sorted({v["source"] for v in d.values() if not (root / v["source"]).exists()})
    empty = [k for k, v in d.items() if v["value"] is None]
    ok("paper numbers come from existing results files", not bad_src, f"{len(d)} numbers; missing sources: {bad_src or 'none'}")
    ok("paper numbers have values", not empty, f"empty: {empty[:10] or 'none'}")


def audit_task1() -> None:
    """Task 1 refit: files, structure, nesting, equivalence with the old code, recomputation."""
    need = [*T1_FITS, "task1_group_retention.csv", "task1_pooled_retention.csv", "task1_ranking_stability.csv",
            "task1_retention_bias.csv", "task1_bounds.csv", "task1_report.md"]
    miss = [f for f in need if not (RESULTS / f).exists()]
    ok("Task 1 result files exist", not miss, f"missing: {miss or 'none'}")
    if miss:
        return
    rep = (RESULTS / "task1_report.md").read_text()
    ok("Task 1 report has ranking-stability and retention-bias tables", "## 3. Ranking stability" in rep and "## 7. Retention" in rep, "sections 3 and 7")
    keys = ["level", "dataset", "participant", "first_scored", "first_rule", "scale", "condition"]
    tabs = {t: pd.read_csv(RESULTS / t, dtype={"participant": str}) for t in T1_FITS}
    for t, d in tabs.items():
        new = d[d.coords == "G60"]
        bad = 0
        for name, x in new.groupby("model"):
            m = M.gmodel(name)
            cols = [*m.free, "nll", "bic", "aic", "sigma"]
            bad += int((~np.isfinite(x[cols].to_numpy(float))).any(axis=1).sum())
        ok(f"Task 1 fits have finite free parameters and likelihoods: {t}", bad == 0, f"{len(new)} new-model fits; rows with a missing value: {bad}")
        two = new[new.ri.isin(["RI2", "RI2lin"])]
        ok(f"two-timescale fits have tau_r1 < tau_r2: {t}", bool((two.tau_r2 > two.tau_r1).all()), f"{len(two)} fits")
        k = [c for c in keys if c in d]
        viol, pairs = 0, 0
        for _, x in new.groupby(k, dropna=False):
            nll = x.set_index("model").nll
            for a in nll.index:
                for b in nll.index:
                    if M.nested_in(M.gmodel(a), M.gmodel(b)):
                        pairs += 1
                        viol += int(nll[b] > nll[a] + 1e-3)
        ok(f"nested models never fit worse (NLL): {t}", viol == 0, f"{pairs} nested pairs; violations > 1e-3: {viol}", "FLAG")
        dd = []
        for old, nw in M.OLD_EQUIV.items():
            a, b = d[d.model == old].set_index(k).nll, d[d.model == nw].set_index(k).nll
            j = a.index.intersection(b.index)
            dd += list((b[j] - a[j]).to_numpy())
        dd = np.array(dd)
        ok(f"old and new code agree on equivalent models (|dNLL| <= 0.01): {t}", bool(len(dd)) and (np.abs(dd) <= 0.01).all(),
           f"{len(dd)} pairs; new better by > 0.01: {(dd < -0.01).sum()}, old better by > 0.01: {(dd > 0.01).sum()}", "FLAG")
    # recompute one saved fit from its parameters
    g = tabs["task1_group_fits.csv"]
    r = g[(g.model == "Hyb_RI2_R1") & (g.condition == "S10") & ~g.first_scored & (g.scale == "time")].iloc[0]
    from .human import group_mean
    d24 = load("gupta_rickard_2024")
    data = group_mean(d24[d24.condition == "S10"])
    m = M.GFAMILY["Hyb_RI2_R1"]
    obj = M.GObjective(m, data)
    nll = obj(obj.to_x({q: r[q] for q in m.free}))[0]
    ok("saved Task 1 group fit reproduces its NLL from its parameters", abs(nll - r.nll) < 1e-6, f"S10 Hyb_RI2_R1: file {r.nll:.6f}, recomputed {nll:.6f}")
    # recompute the persistence forecast from the raw group means
    ret = pd.read_csv(RESULTS / "task1_group_retention.csv")
    errs = []
    for c in ("S10", "S30", "M10", "M30"):
        gc = d24[d24.condition == c]
        tr, te = phases(gc)
        D = group_mean(gc)
        tb = sorted(tr)
        last = np.isin(D.block, tb[-2 if len(tb) < 20 else -6:]) & (D.w > 0)
        first = (D.block == min(b for b in te if ((D.block == b) & (D.w > 0)).any())) & (D.w > 0)
        mine = D.y[last].mean() - D.y[first].mean()
        f = ret[(ret.fit == "joint") & (ret.condition == c) & (ret.model == "Persistence") & ~ret.first_scored].bias_first.iloc[0]
        errs.append(abs(mine - f))
    ok("retention error of the no-change forecast recomputed from raw group means", max(errs) < 1e-9, f"max difference {max(errs):.1e} s")


def audit_task2() -> None:
    """Task 2 simulations: completeness, LR sign, calibration continuity, nominal level of the calibrated test."""
    from . import simulate2 as S2
    if not (RESULTS / "task2_report.md").exists():
        ok("Task 2 report exists", False, "results/task2_report.md missing (simulations not run yet)", "FLAG")
        return
    cal = json.loads(S2.CAL.read_text())
    P = pd.read_csv(RESULTS / "task1_pooled_fits.csv", low_memory=False)
    P = P[(P.dataset == "gupta_rickard_2024") & (P.condition == "all") & (P.scale == "time") & ~P.first_scored.astype(bool) & (P.coords == "G60")]
    d = [abs(w["bic"] - float(P[P.model == m].bic.iloc[0])) for m, w in cal["worlds"].items() if (P.model == m).any()]
    ok("Task 2 calibration worlds reproduce the Task 1 pooled BICs", bool(d) and max(d) < 1.0, f"{len(d)} worlds; max |ΔBIC| {max(d) if d else float('nan'):.3f}", "FLAG")
    for part in ("conf", "ss", "prof", "pooled", "grid"):
        f = S2.RAW / f"{part}.csv.gz"
        if not f.exists():
            ok(f"Task 2 part {part} collected", False, "missing", "FLAG")
            continue
        x = pd.read_csv(f, low_memory=False)
        want = sum(len(u["Ns"]) * u["reps"] for u in S2.units(part))
        ok(f"Task 2 part {part}: every planned study simulated", len(x) == want, f"{len(x)} of {want}")
        lr = x.filter(like="lr_")
        ok(f"Task 2 part {part}: LR >= 0", bool((lr.fillna(0) >= -1e-9).all().all()), f"{lr.size} values")
    f = RESULTS / "task2_power_grid.csv"
    if f.exists():
        g = pd.read_csv(f)
        null = g[g.kappa == 0]
        fp = float((null.power_RI2 * null.n).sum() / null.n.sum())
        ok("Task 2: calibrated test has about 5% false positives in null cells (by construction)", 0.02 <= fp <= 0.08, f"{100 * fp:.1f}%", "FLAG")


def run() -> int:
    for f in (audit_finite, audit_checksums, audit_fits, audit_intervals, audit_holdout, audit_figures, audit_task1, audit_task2,
              audit_paper_numbers):
        f()
    n = {s: sum(c["status"] == s for c in checks) for s in ("PASS", "FLAG", "FAIL")}
    save_json("audit.json", dict(counts=n, checks=checks))
    print(n)
    return int(n["FAIL"] > 0)


if __name__ == "__main__":
    sys.exit(run())
