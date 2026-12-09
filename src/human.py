"""Turn the tidy human table into model-ready series."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import models as M
from .config import PROCESSED

TRANSFORM = {"time": lambda y: y, "logtime": np.log, "rate": lambda y: 5.0 / y}


def load(dataset: str, keep_first: bool | str = False) -> pd.DataFrame:
    """Sequences of one data set in temporal order.

    The 10 s warm-up before training is dropped (as in the source papers); it is at most a
    few sequences. The warm-up before the 2022 test stays as practice but is never scored.
    ``keep_first`` scores the first sequence of every block (sensitivity analysis). With
    ``keep_first="rule"`` the 4-MAD outlier rule is applied to them too (analysis_plan/01b).
    """
    d = pd.read_csv(PROCESSED / "sequences.csv", dtype={"participant": str})
    d = d[(d.dataset == dataset) & (d.phase != "warmup")].copy()
    if keep_first:
        ok = d["first"] & ~d.post_error & ~d.bad_keys & (d.y > 0) & ~d.phase.str.contains("warmup")
        if keep_first == "rule":
            ok &= ~d.first_outlier.astype(bool)
        d["use"] = d.use | ok
    return d.sort_values(["condition", "participant", "block", "pos"]).reset_index(drop=True)


def rest_vector(g: pd.DataFrame, schedule: pd.Series) -> np.ndarray:
    """Rest before each sequence. Rests around blocks without sequences are summed."""
    cum = schedule.cumsum()
    b = g.block.to_numpy()
    new = np.r_[True, b[1:] != b[:-1]]
    c = cum.reindex(b).to_numpy()
    brk = np.where(new, c - np.r_[c[0], c[:-1]], 0.0)
    return brk


def series(g: pd.DataFrame, scale: str = "time") -> M.Data:
    """One participant."""
    g = g.sort_values(["block", "pos"])
    sched = SCHEDULES[(g.dataset.iloc[0], g.condition.iloc[0])]
    y = np.where(g.use, TRANSFORM[scale](g.y.where(g.y > 0)), np.nan)
    return M.Data(rest_vector(g, sched), y, block=g.block.to_numpy(), label=str(g.participant.iloc[0]), pos=g.pos.to_numpy())


def group_mean(g: pd.DataFrame, scale: str = "time", weights: pd.Series | None = None) -> M.Data:
    """Mean over participants at each (block, position); needs equal block lengths (2024).

    ``weights`` are participant multiplicities for the cluster bootstrap.
    """
    sched = SCHEDULES[(g.dataset.iloc[0], g.condition.iloc[0])]
    grid = g[["block", "pos"]].drop_duplicates().sort_values(["block", "pos"])
    u = g[g.use]
    w = np.ones(len(u)) if weights is None else u.participant.map(weights).to_numpy(float)
    v = pd.DataFrame(dict(block=u.block, pos=u.pos, wy=w * TRANSFORM[scale](u.y), w=w)).groupby(["block", "pos"]).sum()
    m = (v.wy / v.w.where(v.w > 0)).reindex(pd.MultiIndex.from_frame(grid))
    return M.Data(rest_vector(grid, sched), m.to_numpy(), block=grid.block.to_numpy(), label=g.condition.iloc[0],
                  pos=grid.pos.to_numpy())


def _schedules() -> dict[tuple[str, str], pd.Series]:
    """Scheduled rest before every block, indexed by block number."""
    from .data_preprocess import _gr_blocks
    out = {}
    for ds in ("gupta_rickard_2024", "gupta_rickard_2022"):
        for c in ("S10", "S30", "M10", "M30"):
            out[(ds, c)] = pd.Series({b: r for b, (_, r) in _gr_blocks(ds, c).items()})
    out[("das_2025_exp1", "Breaks")] = pd.Series(dict(enumerate([0, 10, 10, 10, 3, 303, 10, 10, 10, 3, 303], 1)), dtype=float)
    out[("das_2025_exp1", "NoBreaks")] = pd.Series(dict(enumerate([0, 3, 303, 3, 303], 1)), dtype=float)
    out[("das_2025_exp2", "Breaks")] = out[("das_2025_exp1", "Breaks")].copy()
    out[("das_2025_exp2", "NoBreaks")] = out[("das_2025_exp1", "NoBreaks")].copy()
    for e in ("das_2025_exp3", "das_2025_exp4"):
        for c in ("Repeating", "Nonrepeating"):
            out[(e, c)] = pd.Series(dict(enumerate([0] + [10] * 9, 1)), dtype=float)
    out[("openneuro_ds006502", "Training")] = pd.Series(dict(enumerate([0] + [10] * 35, 1)), dtype=float)
    return out


SCHEDULES = _schedules()
