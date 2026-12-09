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
    ok("checksums agree with OSF", all(r["matches_osf"] for r in files), f"{sum(bool(r['matches_osf']) for r in files)}/{len(files)} files")


def audit_fits() -> None:
    for t in FIT_TABLES:
        d = pd.read_csv(RESULTS / t)
        low = d[d.n_agree < 3]
        ok(f"at least 3 restarts within 1e-3 NLL: {t}", low.empty, f"{len(d) - len(low)}/{len(d)} fits; below 3: {low.groupby('model').size().to_dict() or 'none'}", "FLAG")
        ic = np.abs(d.bic - (2 * d.nll + d.k * np.log(d.n))).max() + np.abs(d.aic - (2 * d.nll + 2 * d.k)).max()
        ok(f"AIC/BIC recomputed from NLL, k, n: {t}", ic < 1e-6, f"max discrepancy {ic:.1e}")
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


def run() -> int:
    for f in (audit_finite, audit_checksums, audit_fits, audit_intervals, audit_holdout, audit_figures):
        f()
    n = {s: sum(c["status"] == s for c in checks) for s in ("PASS", "FLAG", "FAIL")}
    save_json("audit.json", dict(counts=n, checks=checks))
    print(n)
    return int(n["FAIL"] > 0)


if __name__ == "__main__":
    sys.exit(run())
