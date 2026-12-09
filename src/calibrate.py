"""Residual noise of the human data, used by the synthetic benchmarks.

sigma_individual: median residual SD of M_OnlineRI fitted to each Gupta & Rickard (2024)
participant. sigma_group: median residual SD of M_OnlineRI fitted to the four group means.
"""
from __future__ import annotations

import numpy as np

from . import models as M
from .config import save_json
from .human import group_mean, load, series

if __name__ == "__main__":
    d = load("gupta_rickard_2024")
    ind = [M.fit(M.M_ONLINE_RI, series(g), n_starts=8, seed=0).sigma for _, g in d.groupby("participant")]
    grp = {c: M.fit(M.M_ONLINE_RI, group_mean(g), n_starts=12, seed=0).sigma for c, g in d.groupby("condition")}
    out = dict(sigma_individual=np.median(ind), sigma_individual_iqr=np.percentile(ind, [25, 75]),
               n_individuals=len(ind), sigma_group=np.median(list(grp.values())), sigma_by_group=grp)
    save_json("noise_calibration.json", out)
    print(out)
