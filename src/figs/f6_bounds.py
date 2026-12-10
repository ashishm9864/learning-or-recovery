"""Figure 6: how big can offline gains be? Forest plot of the offline gain over a 10 s rest (G10) and a 60 s rest (G60), in
ms, from the hierarchical fits of each data set (Task 4), with one-sided 95% upper bounds and the combined bounds.

Reads results/task4_posteriors.csv and results/task4_upper_bounds.csv (written by src/task4_report.py).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from ..config import RESULTS
from .style import DS_ORDER, DSL, INK, LIGHT, MUTED, ORANGE, VERM, W2, caption, panel, save

PRIMARY, SECONDARY = "Hyb_RI2_R1", "Hyb_RI1_R1"
COMB = (("combined: common effect", "all data sets, common effect"),
        ("combined: random effects, mean m", "all data sets, random-effects mean"),
        ("combined: random effects, new study", "a new study (prediction)"))
XMAX = 160.0


def main() -> None:
    P = pd.read_csv(RESULTS / "task4_posteriors.csv")
    U = pd.read_csv(RESULTS / "task4_upper_bounds.csv")
    rows = [DSL[d] for d in DS_ORDER] + [lab for _, lab in COMB]
    fig, axes = plt.subplots(1, 2, figsize=(W2, 3.5), sharey=True, gridspec_kw=dict(wspace=0.08))
    out = {}
    for ax, gain, letter in ((axes[0], "G10", "a"), (axes[1], "G60", "b")):
        for e in (25, 50, 100):
            ax.axvline(e, color=LIGHT, lw=0.7, ls=(0, (2, 2)), zorder=0)
        ax.axvline(0, color=MUTED, lw=0.7, zorder=0)
        for i, ds in enumerate(DS_ORDER):
            for m, col, off, mk in ((PRIMARY, VERM, -0.13, "o"), (SECONDARY, ORANGE, 0.13, "s")):
                r = P[(P.dataset == DSL[ds]) & (P.model == m)]
                if not len(r) or not np.isfinite(r[f"{gain}_ms_q95"].iloc[0]):
                    continue
                r = r.iloc[0]
                lo, med, hi = r[f"{gain}_ms_q05"], r[f"{gain}_ms_median"], r[f"{gain}_ms_q95"]
                pdom = bool(r[f"{gain}_prior_dominated"])
                ax.plot([lo, min(hi, XMAX)], [i + off, i + off], color=col, lw=1.3 if m == PRIMARY else 0.9,
                        ls="-" if not pdom else (0, (1.5, 1)), solid_capstyle="butt")
                ax.plot(med, i + off, mk, color=col, ms=4 if m == PRIMARY else 3.2, mec="white", mew=0.4,
                        mfc=col if m == PRIMARY else "white")
                if hi > XMAX:
                    ax.annotate("", (XMAX * 1.04, i + off), (XMAX * 0.97, i + off),
                                arrowprops=dict(arrowstyle="->", color=col, lw=0.9))
                else:
                    ax.plot(hi, i + off, "|", color=col, ms=6, mew=1.3)
                if m == PRIMARY:
                    out[f"{ds}_{gain}"] = dict(median_ms=float(med), upper95_ms=float(hi), prior_dominated=pdom)
        for k, (scope, lab) in enumerate(COMB):
            i = len(DS_ORDER) + k + 0.3
            for ri, col, off, mk in (("RI2", VERM, -0.13, "<"), ("RI1", ORANGE, 0.13, "<")):
                r = U[(U.scope == scope) & (U.ri == ri) & (U.gain == gain)]
                if not len(r):
                    continue
                ub = float(r.upper95_ms.iloc[0])
                x = min(ub, XMAX)
                ax.plot([0, x], [i + off, i + off], color=col, lw=1.3 if ri == "RI2" else 0.9, alpha=0.6)
                ax.plot(x, i + off, mk, color=col, ms=4.5, mfc=col if ri == "RI2" else "white", mec=col)
                if ri == "RI2":
                    out[f"{scope}_{gain}"] = ub
        ax.axhline(len(DS_ORDER) - 0.3, color=LIGHT, lw=0.6)
        ax.set_xlim(-12, XMAX * 1.08)
        ax.set_xticks([0, 25, 50, 100, 150])
        ax.set_xlabel(f"Offline gain over a {gain[1:]} s rest (ms)")
        panel(ax, letter, f"{gain}: a {gain[1:]} s rest")
    y = list(range(len(DS_ORDER))) + [len(DS_ORDER) + k + 0.3 for k in range(len(COMB))]
    axes[0].set_yticks(y, rows)
    axes[0].set_ylim(y[-1] + 0.6, -0.6)
    axes[0].tick_params(axis="y", length=0, pad=4)
    fig.legend(handles=[Line2D([], [], color=VERM, marker="o", ms=4, lw=1.3, label="two-timescale RI (primary)"),
                        Line2D([], [], color=ORANGE, marker="s", mfc="white", ms=3.2, lw=0.9, label="one-timescale RI"),
                        Line2D([], [], color=INK, lw=0, marker="|", ms=6, mew=1.3, label="95% upper bound"),
                        Line2D([], [], color=INK, lw=0, marker="<", ms=4.5, label="combined 95% upper bound"),
                        Line2D([], [], color=MUTED, lw=1.0, ls=(0, (1.5, 1)), label="prior-dominated")],
               loc="upper center", bbox_to_anchor=(0.55, 1.06), ncol=5, fontsize=6, handletextpad=0.3, columnspacing=1.0)
    save(fig, "fig6_bounds")

    g60 = out.get("combined: common effect_G60", np.nan)
    ruled = [e for e in (25, 50, 100) if e > g60]
    caption("fig6_bounds",
            "How big can offline gains be? Posterior median (dot) and 90% interval (line) of the offline gain in ms over a 10 s "
            "rest (a) and a 60 s rest (b), from the hierarchical fit of the hybrid model to each data set (two-timescale RI: "
            "primary; one-timescale RI: secondary). Gains are for the rest after the first block of 10 sequences, so they scale "
            "with how much skill is left to learn. The right end of each line (tick) is the one-sided 95% upper bound; arrows: "
            f"bound beyond {XMAX:.0f} ms. Dotted lines: the posterior is prior-dominated (posterior SD > 0.8 × prior SD). "
            "Bottom rows: combined 95% upper bounds over the data sets (common effect; random-effects mean; a new study), on "
            "the scale of the G&R 2024 data. Dashed vertical lines: 25, 50 and 100 ms. "
            + (f"Combined common-effect bound on the 60 s gain: {g60:.0f} ms, so gains above "
               f"{min(ruled)} ms are ruled out under the model." if ruled else
               f"Combined common-effect bound on the 60 s gain: {g60:.0f} ms; none of 25, 50 or 100 ms is ruled out."),
            dict(bounds=out))


if __name__ == "__main__":
    main()
