"""Supplementary Figure S1: group fits of the primary pair for the data sets not shown in Figure 5
(G&R 2022, Das Exp. 1, ds006502). Reads results/figdata_group_curves.csv."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

from ..config import RESULTS
from .f5_human import PAIR, curve_panel
from .style import DSL, INK, MCOL, MNAME, MSTY, W2, caption, panel, save


def main() -> None:
    T = pd.read_csv(RESULTS / "figdata_group_curves.csv")
    fig = plt.figure(figsize=(W2, 4.6))
    gs = GridSpec(2, 4, figure=fig, hspace=0.75, wspace=0.42)
    rms = {}
    g22 = T[T.dataset == "gupta_rickard_2022"]
    ax0 = None
    for k, c in enumerate(sorted(g22.condition.unique())):
        g = g22[g22.condition == c]
        ax = fig.add_subplot(gs[0, k], sharey=ax0)
        rest = int(np.median(g.rest_before[g.rest_before > 0]))
        curve_panel(ax, g, f"G&R 2022, {c}: {g.block.nunique()} blocks,\n{rest} s rests (N = {int(g.n_total.iloc[0])})", k == 0)
        ax.set_xlabel("Time in session (min)")
        if k:
            plt.setp(ax.get_yticklabels(), visible=False)
        ax0 = ax0 or ax
    panel(ax0, "a")
    ax1 = None
    for k, (ds, c) in enumerate((("das_2025_exp1", "Breaks"), ("das_2025_exp1", "NoBreaks"), ("openneuro_ds006502", "Training"))):
        g = T[(T.dataset == ds) & (T.condition == c)]
        ax = fig.add_subplot(gs[1, k], sharey=ax1 if ds == "das_2025_exp1" and ax1 is not None else None)
        name = {"Breaks": "Das Exp. 1, Breaks", "NoBreaks": "Das Exp. 1, No-Breaks", "Training": "ds006502 (Dash 2025)"}[c]
        curve_panel(ax, g, f"{name}\n(N = {int(g.n_total.iloc[0])})", k in (0, 2))
        ax.set_xlabel("Time in session (min)")
        if k == 1:
            plt.setp(ax.get_yticklabels(), visible=False)
        if k == 0:
            ax1 = ax
            panel(ax, "b")
        if k == 2:
            panel(ax, "c")
    for ds, g in T.groupby("dataset"):
        rms[ds] = {m: float(1000 * np.sqrt(np.nanmean((g[m] - g.observed) ** 2))) for m in PAIR}
    fig.legend(handles=[Line2D([], [], color=MCOL[m], ls=MSTY[m], label=MNAME[m]) for m in PAIR]
               + [Line2D([], [], ls="none", marker="o", color=INK, ms=3, label="observed block mean ± SE")],
               loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=6.3)
    save(fig, "figS1_group_curves", supp=True)
    caption("figS1_group_curves",
            "Group fits for the other data sets: block means of the time per sequence (± SE across people; first sequences "
            "not scored) and the pooled fits of On·RI2 (no offline learning) and Hyb·RI2 (offline learning). (a) Gupta & "
            "Rickard 2022: the last blocks are the test, after a 300 s break (an addition task) and an unscored 10 s warm-up "
            "block (grey band). (b) Das et al. 2025, Exp. 1, with the 303 s rests before the tests (grey bands). "
            "(c) OpenNeuro ds006502. RMS difference between block means and predictions: "
            + "; ".join(f"{DSL.get(ds, ds)}: On·RI2 {v[PAIR[0]]:.0f} ms, Hyb·RI2 {v[PAIR[1]]:.0f} ms" for ds, v in rms.items()) + ".",
            dict(rms_ms=rms))


if __name__ == "__main__":
    main()
