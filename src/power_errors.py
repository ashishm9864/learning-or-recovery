"""Calibrated power with its full Monte Carlo error, for every simulated study design (plan 10, B1).

The threshold is the 95th percentile of simulated null studies, so it has an error of its own. The earlier standard errors
were binomial and left it out. Here both the null and the alternative studies are resampled.

    python -m src.power_errors        # results/power_full_error.csv

Sources: task2_raw/ss.csv.gz ("first"), task3_raw/validate.csv.gz ("validation"), task3_raw/audit.csv.gz ("audit").
The simulations of plan 10 (src/design_review.py) already carry the full error: results/review_power.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import RESULTS, SEED
from .design_review import power

SRC = {"first": "task2_raw/ss.csv.gz", "validation": "task3_raw/validate.csv.gz", "audit": "task3_raw/audit.csv.gz"}


def main() -> pd.DataFrame:
    rng, rows = np.random.default_rng([SEED, 14]), []
    for src, f in SRC.items():
        if not (RESULTS / f).exists():
            continue
        d = pd.read_csv(RESULTS / f)
        if src == "first":
            d = d[d.ri_true == "RI2"].assign(family="T2")
        for (dn, fam, N), g in d.groupby(["design", "family", "N"]):
            null = g.lr_RI2[g.effect_ms == 0].to_numpy()
            if not len(null):
                continue
            for e, a in g[g.effect_ms > 0].groupby("effect_ms"):
                r = power(null, a.lr_RI2.to_numpy(), rng)
                r.pop("_b")
                rows.append(dict(source=src, design=dn, family=fam, N=N, effect_ms=e, **r, true_ms=a.true_ms.mean(),
                                 est_ms_median=a.ms_RI2.median()))
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "power_full_error.csv", index=False)
    print(f"wrote results/power_full_error.csv ({len(out)} rows)", flush=True)
    return out


if __name__ == "__main__":
    main()
