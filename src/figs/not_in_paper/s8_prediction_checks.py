"""Supplementary Figure S8: the two prediction checks that use the hierarchical fits (Task 4): leave-one-participant-out
comparison and the Das control check. Shown with the warning that those fits let RI speed people up (plan 09).

Reads results/task4_loo.csv and task4_das_control.csv.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from ...config import RESULTS
from ..f5_human import PAIR
from ..style import DS_ORDER, DSL, INK, MCOL, MUTED, VERM, W2, caption, panel, save


def loo_panel(ax) -> pd.DataFrame | None:
    f = RESULTS / "task4_loo.csv"
    if not f.exists():
        ax.text(0.5, 0.5, "LOO pending", transform=ax.transAxes, ha="center")
        return None
    C = pd.read_csv(f)
    lab = {v: k for k, v in DSL.items()}
    for k, (ri, col, mk, off) in enumerate((("RI2", VERM, "o", -0.14), ("RI1", "#E69F00", "s", 0.14))):
        c = C[C.ri == ri]
        for _, r in c.iterrows():
            i = DS_ORDER.index(lab[r.dataset])
            ax.errorbar(r.delta_Hyb_minus_On, i + off, xerr=2 * r.se, fmt=mk, color=col, ms=3.6,
                        mec=col if r.flagged_unreliable else "white", mew=0.9 if r.flagged_unreliable else 0.4,
                        elinewidth=0.9, capsize=1.5, mfc=col if not r.flagged_unreliable else "white", zorder=3)
    ax.axvline(0, color=MUTED, lw=0.7)
    ax.set_yticks(range(len(DS_ORDER)), [DSL[d] for d in DS_ORDER])
    ax.set_ylim(len(DS_ORDER) - 0.5, -0.6)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.set_xlabel("Δ elpd, Hyb − On (± 2 SE); > 0 favours offline learning")
    ax.legend(handles=[Line2D([], [], ls="none", marker="o", color=VERM, label="two-timescale RI"),
                       Line2D([], [], ls="none", marker="s", color="#E69F00", label="one-timescale RI (SVI)"),
                       Line2D([], [], ls="none", marker="o", mfc="white", mec=MUTED, mew=0.9, label="open: less reliable (high Pareto-k)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.33), ncol=3, fontsize=5.6, handletextpad=0.2, columnspacing=0.9)
    return C


def das_panel(ax) -> pd.DataFrame | None:
    f = RESULTS / "task4_das_control.csv"
    if not f.exists():
        ax.text(0.5, 0.5, "Das control pending", transform=ax.transAxes, ha="center")
        return None
    C = pd.read_csv(f)
    rows = [(d, t) for d in ("Das Exp. 1", "Das Exp. 2") for t in ("test 1", "test 2")]
    for i, (d, t) in enumerate(rows):
        c = C[(C.dataset == d) & (C.test == t)]
        if not len(c):
            continue
        o = c.iloc[0]
        ax.errorbar(o.observed, i, xerr=[[o.observed - o.obs_ci_lo], [o.obs_ci_hi - o.observed]], fmt="o", color=INK, ms=3.5,
                    elinewidth=0.9, capsize=1.5, zorder=4)
        for m, off, mk in ((PAIR[0], -0.25, "s"), (PAIR[1], 0.25, "D")):
            r = c[c.model == m]
            if len(r):
                r = r.iloc[0]
                ax.errorbar(r.pred_median, i + off, xerr=[[r.pred_median - r.pred_lo], [r.pred_hi - r.pred_median]], fmt=mk,
                            color=MCOL[m], ms=3.2, mec="white", mew=0.4, elinewidth=0.9, capsize=1.5)
                if r.fails:
                    ax.text(r.pred_hi, i + off, "  fails", fontsize=5.6, va="center", color=MCOL[m])
    ax.axvline(0, color=MUTED, lw=0.7)
    ax.set_yticks(range(len(rows)), [f"{d.replace('Das ', '')}, {t}" for d, t in rows])
    ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.set_xlabel("Breaks − No-Breaks, positions 2–10 after the 303 s rest (s)")
    ax.legend(handles=[Line2D([], [], ls="none", marker="o", color=INK, label="observed (95% CI)"),
                       Line2D([], [], ls="none", marker="s", color=MCOL[PAIR[0]], label="On·RI2 predicted"),
                       Line2D([], [], ls="none", marker="D", color=MCOL[PAIR[1]], label="Hyb·RI2 predicted")],
              loc="upper center", bbox_to_anchor=(0.5, -0.33), ncol=3, fontsize=5.6, handletextpad=0.2, columnspacing=0.9)
    return C


def main() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.2), gridspec_kw=dict(wspace=0.42))
    loo_panel(axes[0])
    panel(axes[0], "a", "Predicting a new person (LOO)")
    das_panel(axes[1])
    panel(axes[1], "b", "Das control: Breaks − No-Breaks after 5 min")
    save(fig, "figS8_prediction_checks", supp=True)
    caption("figS8_prediction_checks",
            "Prediction checks of the planned hierarchical fits. Read with caution: in these fits RI and warm-up could speed "
            "people up (see text). (a) Difference in expected log predictive density for a new participant (PSIS-LOO by "
            "participant, exact refits for up to 5 participants with Pareto-k > 0.7), hybrid minus online; > 0 favours offline "
            "learning. Open symbols: less reliable, because more than 5 participants have Pareto-k > 0.7 or their refits are "
            "missing; this includes every fit that uses the Laplace fallback, whose approximate draws make the PSIS weights "
            "unstable. (b) Das control check: the difference between the Breaks and No-Breaks groups in mean time over "
            "positions 2–10 of the blocks after the 303 s rests, observed (95% participant-bootstrap CI) and predicted by each "
            "model (posterior predictive median and 95% interval). A model fails when the observed value lies outside its "
            "interval.")


if __name__ == "__main__":
    main()
