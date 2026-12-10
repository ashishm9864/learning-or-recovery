"""Supplementary Figure S6: the calibrated likelihood-ratio tests in detail (Task 4). Null distributions for the primary
analysis and the two sensitivity analyses, the observed LR, and the optimizer check.
Reads results/task4_bootstrap*.csv."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from ..config import RESULTS
from .style import BLUE, DS_ORDER, DSL, INK, MUTED, ORANGE, SKY, VERM, W2, caption, panel, save

VAR = {("RI2", True): ("primary: two-timescale RI, person spread", BLUE),
       ("RI2", False): ("no person spread", SKY),
       ("RI1", True): ("one-timescale RI pair", ORANGE)}


def main() -> None:
    B = pd.read_csv(RESULTS / "task4_bootstrap.csv")
    D = pd.concat([pd.read_csv(RESULTS / "task4_bootstrap_draws.csv"), pd.read_csv(RESULTS / "task4_bootstrap_ext_draws.csv")])
    C = pd.read_csv(RESULTS / "task4_bootstrap_optcheck.csv")
    fig, axes = plt.subplots(2, 3, figsize=(W2, 4.4), gridspec_kw=dict(hspace=0.6, wspace=0.35))
    f = lambda x: np.log10(1 + np.maximum(np.asarray(x, float), 0))
    bins = np.linspace(0, f(2000), 40)
    for k, ds in enumerate(DS_ORDER):
        ax = axes.flat[k]
        for (pair, spread), (lab, col) in VAR.items():
            x = D[(D.dataset == ds) & (D.pair == pair) & (D.spread == spread)].lr
            ax.hist(f(x), bins=bins, density=True, histtype="step", color=col, lw=1.1)
            obs = B[(B.dataset == ds) & (B.pair == pair) & (B.spread == spread)].lr_obs
            if len(obs):
                ax.axvline(f(obs.iloc[0]), color=col, lw=1.0, ls=(0, (3, 1.5)))
        ax.axvline(f(2.71), color=MUTED, lw=0.6, ls=":")
        ticks = [0, 1, 10, 100, 1000]
        ax.set_xticks([f(t) for t in ticks], [str(t) for t in ticks])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("LR (log(1 + LR) axis)")
        n = len(D[(D.dataset == ds) & (D.pair == "RI2") & D.spread])
        panel(ax, "abcde"[k], f"{DSL[ds]} (B = {n})")
    ax = axes.flat[5]
    ax.plot(C.lr_light, C.lr_heavy, "o", color=INK, ms=3, mfc="white")
    lim = [0, max(C.lr_light.max(), C.lr_heavy.max()) * 1.05]
    ax.plot(lim, lim, color=MUTED, lw=0.6)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("LR, light search (as used)")
    ax.set_ylabel("LR, heavy search")
    same = int((np.abs(C.lr_heavy - C.lr_light) < 0.5).sum())
    panel(ax, "f", f"Optimizer check: {same}/{len(C)} agree")
    fig.legend(handles=[Line2D([], [], color=c, lw=1.1, label=l) for l, c in VAR.values()]
               + [Line2D([], [], color=INK, lw=1.0, ls=(0, (3, 1.5)), label="observed LR (dashed, same colour)"),
                  Line2D([], [], color=MUTED, lw=0.6, ls=":", label="χ² mixture 5% point (2.71)")],
               loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=3, fontsize=6)
    save(fig, "figS6_bootstrap", supp=True)
    p = B[(B.pair == "RI2") & B.spread].set_index("dataset")
    caption("figS6_bootstrap",
            "Calibrated likelihood-ratio tests of G60 = 0 (Task 4). (a–e) Null distributions of the LR (Hyb vs On) from "
            "parametric bootstrap data sets simulated from the fitted no-offline model, with people resampled, AR(1) noise and "
            "(except the sky-blue variant) between-person spread in η and τr. Dashed lines: observed LR. The dotted line at 2.71 "
            "is the textbook threshold, which the null LR exceeds in "
            + ", ".join(f"{DSL[d]} {100 * p.loc[d, 'false_pos_271']:.0f}%" for d in DS_ORDER if d in p.index)
            + " of the primary null data sets. Without person spread the null is much narrower, so the test would be "
            "anti-conservative. (f) Optimizer check: LR of null data sets refitted with a heavier multistart search against "
            "the light search used for the null distributions.",
            dict(false_pos_271={DSL[d]: float(p.loc[d, "false_pos_271"]) for d in p.index}, optcheck_agree=same,
                 optcheck_n=int(len(C))))


if __name__ == "__main__":
    main()
