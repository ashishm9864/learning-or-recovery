"""Task 8: validation of the kit's analysis on synthetic studies (analysis_plan/08_kit_validation.md).

    python -m src.kit_validate [--reps 100] [--n-per-arm 32] [--B 200] [--jobs N]

Exploratory software validation; no human data. Writes results/kit_validation.csv (one row per
synthetic study) and results/kit_validation_summary.json. Studies are checkpointed in
results/kit_validation_ckpt/, so a restart resumes.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from .config import N_JOBS, RESULTS, SMOKE

CK = RESULTS / "kit_validation_ckpt"
EFFECTS = (0.0, 50.0)


def _study(a: tuple) -> dict:
    effect, r, n_per_arm, B = a
    f = CK / f"e{effect:g}_r{r:03d}.json"
    if f.exists():
        return json.loads(f.read_text())
    from . import kit_analysis as KA
    from . import kit_simulate as KS
    warnings.simplefilter("ignore")
    t0 = time.time()
    tmp = Path(tempfile.mkdtemp(prefix="kitval_"))
    try:
        KS.simulate_sessions(tmp / "data", n_per_arm, effect, "T2", seed=1000 + r)
        res = KA.analyse(tmp / "data", tmp / "out", B=B, B_max=B, n_ci=0, n_jobs=1, seed=2027 + r, secondary=False)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    pr = res["primary"]
    row = dict(effect_ms=effect, rep=r, n_per_arm=n_per_arm, B=pr["B"], lr=pr["lr"], p=pr["p"], reject=pr["p"] < 0.05,
               G60=pr["G60"], gain_ms=pr["gain_ms"], analysed=sum(v["analysed"] for v in res["qc"]["arms"].values()),
               frac_use=res["qc"]["frac_use"], seconds=round(time.time() - t0, 1))
    f.write_text(json.dumps(row, default=float))
    return row


def summarise(df: pd.DataFrame) -> dict:
    out = {}
    for e, g in df.groupby("effect_ms"):
        k, n = int(g.reject.sum()), len(g)
        lo = float(beta.ppf(0.025, k, n - k + 1)) if k > 0 else 0.0
        hi = float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0
        out[f"{e:g}ms"] = dict(studies=n, rejections=k, rate=k / n, rate_lo=lo, rate_hi=hi,
                               median_gain_ms=float(g.gain_ms.median()), median_analysed=float(g.analysed.median()))
    null, alt = out.get("0ms"), out.get("50ms")
    out["false_positive_check_pass"] = bool(null and null["rate_lo"] <= 0.05 <= null["rate_hi"] or (null and null["rate_hi"] < 0.05))
    out["power_below_80"] = bool(alt and alt["rate_hi"] < 0.80)
    return out


def main(argv: list[str] | None = None) -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--reps", type=int, default=4 if SMOKE else 100)
    a.add_argument("--n-per-arm", type=int, default=4 if SMOKE else 32)
    a.add_argument("--B", type=int, default=10 if SMOKE else 200)
    a.add_argument("--jobs", type=int, default=N_JOBS)
    o = a.parse_args(argv)
    CK.mkdir(parents=True, exist_ok=True)
    jobs = [(e, r, o.n_per_arm, o.B) for r in range(o.reps) for e in EFFECTS]
    t0, rows = time.time(), []
    with ProcessPoolExecutor(max_workers=o.jobs) as ex:
        futs = [ex.submit(_study, j) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            rows.append(fu.result())
            if i in (o.jobs, len(jobs)) or i % 20 == 0:
                el = time.time() - t0
                print(f"{i}/{len(jobs)} studies, {el:.0f} s, about {el / i * (len(jobs) - i) / 60:.1f} min left", flush=True)
    df = pd.DataFrame(rows).sort_values(["effect_ms", "rep"])
    df.to_csv(RESULTS / "kit_validation.csv", index=False, float_format="%.5g")
    s = summarise(df)
    (RESULTS / "kit_validation_summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
