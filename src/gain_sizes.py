"""How large is the offline gain? Every estimate of the gain over a 60 s rest, side by side (plan 09; exploratory).

Estimates per data set, all with two-timescale RI and restart terms:
  pooled        the fits behind the calibrated tests: A, beta, omega >= 0 for every person; point estimate, 90% interval
                from resampling participants;
  hier_pos      hierarchical model with the population means of A, beta, omega >= 0 (src.hier_pos);
  hier_planned  the hierarchical fit planned and run in Task 4 (signs free);
  hier_best     the same model at the best solution found from 18 starts (src.hier_check --real).

    python -m src.gain_sizes [--B 100] [--jobs 5] [--reuse]    -> results/gain_sizes.csv, results/gain_sizes_summary.json
"""
from __future__ import annotations

import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import bootstrap4 as B4
from . import models as M
from . import simulate2 as S2
from .config import RESULTS, SEED, SMOKE

HYB = "Hyb_RI2_R1"
Q = (0.05, 0.5, 0.95)


def _pooled(a: tuple) -> dict:
    ds, B = a
    warnings.simplefilter("ignore")
    ob, S, hyb = B4.observed(ds)["RI2"], B4.real_series(ds), B4._gm(HYB)

    def fit(x, seed):
        f = M.gfit_all([hyb], x, "time", seed=seed, extra_seeds={HYB: [ob["hyb_theta"]]}, **B4.FIT)[HYB]
        return f.theta["G60"], S2.gain_ms_hat(f, x), f
    g, ms, f = fit(S, 11)
    rng = np.random.default_rng([SEED, 95, sum(map(ord, ds))])
    b = np.array([fit([S[i] for i in rng.integers(0, len(S), len(S))], 1000 + k)[:2] for k in range(B)])
    lo, hi = np.quantile(b, [0.05, 0.95], axis=0)
    return dict(dataset=ds, estimator="pooled", G60=g, G60_lo=lo[0], G60_hi=hi[0], ms=ms, ms_lo=lo[1], ms_hi=hi[1], B=B)


def _planned(ds: str) -> list[dict]:
    from . import hier as H
    o, how = H.best_fit(ds, HYB)
    if o is None:
        return []
    d = H.derived(o)
    b, w = o["post"]["mu"].reshape(-1, H.D)[:, 2], o["post"]["mu"].reshape(-1, H.D)[:, 3]
    g, ms, be = (np.quantile(x, Q) for x in (d["G60"], d["G60_ms"], b))
    return [dict(dataset=ds, estimator="hier_planned", G60=g[1], G60_lo=g[0], G60_hi=g[2], ms=ms[1], ms_lo=ms[0], ms_hi=ms[2],
                 beta=be[1], beta_lo=be[0], beta_hi=be[2], p_beta_neg=float((b < 0).mean()), p_omega_neg=float((w < 0).mean()), fit=how)]


def _long_rest() -> dict:
    """First test block after the 300 s rest, G&R 2024: observed minus predicted (ms) in the pooled fits, which include the
    tests. Mean over the four groups weighted by people, and the number of groups that were slower than predicted."""
    from .figs import curves
    f = RESULTS / "figdata_group_curves.csv"
    if not f.exists():
        curves.main()
    t = pd.read_csv(f)
    t = t[(t.dataset == "gupta_rickard_2024") & (t.rest_before >= 290)]
    out = dict(n_groups=int(t.condition.nunique()))
    for m in ("On_RI2_R1", HYB):
        r = 1000 * (t.observed - t[m])
        out[m] = dict(mean_ms=float(np.average(r, weights=t.n_total)) if len(t) else None, n_slower=int((r > 0).sum()))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=3 if SMOKE else 100)
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--reuse", action="store_true", help="keep the pooled rows of an earlier run (the slow part)")
    a = ap.parse_args(argv)
    sets = [d for d in B4.DATASETS if (B4.CK / f"obs_{d}.pkl").exists()]
    old = RESULTS / "gain_sizes.csv"
    if a.reuse and old.exists():
        o = pd.read_csv(old)
        rows = o[o.estimator == "pooled"][["dataset", "estimator", "G60", "G60_lo", "G60_hi", "ms", "ms_lo", "ms_hi", "B"]].to_dict("records")
    else:
        with ProcessPoolExecutor(a.jobs) as ex:
            rows = list(ex.map(_pooled, [(d, a.B) for d in sets]))
    for ds in sets:
        rows += _planned(ds)
    f = RESULTS / "hier_check_pos.json"
    for r in json.loads(f.read_text()) if f.exists() else []:
        rows.append(dict(dataset=r["dataset"], estimator="hier_pos", G60=r["G60"][1], G60_lo=r["G60"][0], G60_hi=r["G60"][2],
                         ms=r["ms"][1], ms_lo=r["ms"][0], ms_hi=r["ms"][2], beta=r["mu"][2]))
    f = RESULTS / "hier_check_real.csv"
    for r in pd.read_csv(f).itertuples() if f.exists() else []:
        rows.append(dict(dataset=r.dataset, estimator="hier_best", G60=r.check_G60, ms=r.check_ms_median, ms_lo=r.check_ms_lo,
                         ms_hi=r.check_ms_hi, log_units_better=r.log_units_better if hasattr(r, "log_units_better") else np.nan))
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "gain_sizes.csv", index=False, float_format="%.5g")
    main3 = d[d.estimator.isin(["pooled", "hier_pos", "hier_planned"])]
    g = main3.groupby("dataset").ms
    fold = (g.max() / g.min()).to_dict()
    pl = d[d.estimator == "hier_planned"]
    by = {ds: dict(ms_min=float(x.min()), ms_max=float(x.max())) for ds, x in g}
    s = dict(by_dataset=by, fold=fold, fold_min=min(fold.values()), fold_max=max(fold.values()), fold_max_dataset=max(fold, key=fold.get),
             ms_min=float(main3.ms.min()), ms_max=float(main3.ms.max()),
             n_beta_negative=int((pl.p_beta_neg > 0.95).sum()) if len(pl) else 0,
             n_omega_negative=int((pl.p_omega_neg > 0.95).sum()) if len(pl) else 0,
             long_rest=_long_rest(),
             rank_by_estimator={e: list(x.sort_values("ms").dataset) for e, x in main3.groupby("estimator")})
    (RESULTS / "gain_sizes_summary.json").write_text(json.dumps(s, indent=1))
    print(d.round(3).to_string())
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
