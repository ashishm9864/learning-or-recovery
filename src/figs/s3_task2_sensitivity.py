"""Supplementary Figure S3: Task 2 sensitivity analyses. (a, b) Calibrated power against the true G60 for every offline-
learning cell (N = 40, tau_r = 50 s, restart on), one- and two-timescale truths; (c) power at the headline size over the
nuisance values; (d) uncalibrated false positives under slow fatigue; (e) recovery of G60.
Reads results/task2_power_grid.csv and results/task2_recovery.csv."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

from ..config import RESULTS
from .f3_design import DCOL, DMK
from .style import INK, LIGHT, MUTED, W2, caption, panel, save

DES = ("D1", "D1b", "D2", "D3", "D4", "D5")
TCMK = {5.0: "o", 30.0: "s", 120.0: "^"}
RIL = {"RI1": "one-timescale RI truth", "RI2": "two-timescale RI truth"}


def main() -> None:
    PG = pd.read_csv(RESULTS / "task2_power_grid.csv")
    REC = pd.read_csv(RESULTS / "task2_recovery.csv")
    fig = plt.figure(figsize=(W2, 6.4))
    gs = GridSpec(3, 2, figure=fig, hspace=0.95, wspace=0.3, height_ratios=[1, 1, 1])
    out = {}
    # a, b: power vs true G60
    for k, ri in enumerate(("RI1", "RI2")):
        ax = fig.add_subplot(gs[0, k])
        g = PG[(PG.N == 40) & (PG.ri_true == ri) & (PG.tau_r == 50) & PG.restart & (PG.kappa > 0)]
        for d in DES:
            x = g[g.design == d].sort_values(["tau_c", "kappa"])
            for tc, xx in x.groupby("tau_c"):
                ax.plot(xx.G60_true, 100 * xx.power_RI2, color=DCOL[d], lw=0.7, alpha=0.6)
                ax.plot(xx.G60_true, 100 * xx.power_RI2, TCMK[tc], color=DCOL[d], ms=3, mec="white", mew=0.3)
        ax.axhline(80, color=MUTED, lw=0.6, ls=(0, (2, 2)))
        ax.axhline(5, color=LIGHT, lw=0.6)
        ax.set_ylim(0, 100)
        ax.set_xlabel("True G60")
        ax.set_ylabel("Calibrated power (%)" if k == 0 else "")
        if not len(g):
            ax.text(0.5, 0.5, "not run", transform=ax.transAxes, ha="center")
        panel(ax, "ab"[k], f"N = 40, {RIL[ri]}")
    # c: nuisance sensitivity at kappa = 0.15, tau_c = 30
    ax = fig.add_subplot(gs[1, 0])
    g = PG[(PG.N == 40) & (PG.kappa == 0.15) & (PG.tau_c == 30)]
    labs = []
    for i, d in enumerate(DES):
        for j, ri in enumerate(("RI1", "RI2")):
            x = g[(g.design == d) & (g.ri_true == ri)]
            y = i + (-0.15 if ri == "RI1" else 0.15)
            for _, r in x.iterrows():
                ax.plot(100 * r.power_RI2, y, "o" if r.restart else "s", color=DCOL[d], ms=3.2,
                        mfc=DCOL[d] if ri == "RI2" else "white", mec=DCOL[d], mew=0.8, alpha=0.9)
            if len(x):
                ax.plot([100 * x.power_RI2.min(), 100 * x.power_RI2.max()], [y, y], color=DCOL[d], lw=0.6)
                out[f"range_{d}_{ri}"] = [float(x.power_RI2.min()), float(x.power_RI2.max())]
    ax.set_yticks(range(len(DES)), DES)
    ax.set_ylim(len(DES) - 0.5, -0.6)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Calibrated power (%) at κ = 0.15, τc = 30 s")
    ax.legend(handles=[Line2D([], [], ls="none", marker="o", mfc="white", mec=INK, label="one-timescale truth"),
                       Line2D([], [], ls="none", marker="o", color=INK, label="two-timescale truth"),
                       Line2D([], [], ls="none", marker="s", mfc="white", mec=INK, label="restart terms off")],
              loc="lower right", fontsize=5.6, handletextpad=0.2)
    panel(ax, "c", "Over τr = 20, 50, 150 s and restart on/off")
    # d: false positives of the uncalibrated test under slow fatigue
    ax = fig.add_subplot(gs[1, 1])
    nul = PG[(PG.N == 40) & (PG.kappa == 0)]
    for i, d in enumerate(DES):
        for ri, off in (("RI1", -0.15), ("RI2", 0.15)):
            x = nul[(nul.design == d) & (nul.ri_true == ri)]
            if not len(x):
                continue
            for col, mk in (("rej_lr_RI1", "o"), ("rej_lr_RI2", "D")):
                v = 100 * x[col].mean()
                ax.plot(v, i + off, mk, color=DCOL[d], ms=3.4, mfc=DCOL[d] if col == "rej_lr_RI1" else "white", mec=DCOL[d])
                out[f"fp_{col}_{d}_{ri}truth"] = float(v / 100)
    ax.axvline(5, color=MUTED, lw=0.6, ls=(0, (2, 2)))
    ax.axvline(10, color=LIGHT, lw=0.6)
    ax.set_yticks(range(len(DES)), DES)
    ax.set_ylim(len(DES) - 0.5, -0.6)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("False positives (%) of LR > 2.71, no offline learning")
    ax.legend(handles=[Line2D([], [], ls="none", marker="o", color=INK, label="one-timescale analysis"),
                       Line2D([], [], ls="none", marker="D", mfc="white", mec=INK, label="two-timescale analysis")],
              loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, fontsize=5.6, handletextpad=0.2, title="in each row: upper = one-timescale truth, lower = two-timescale truth",
              title_fontsize=5.4)
    panel(ax, "d", "Uncalibrated test under slow fatigue (N = 40)")
    # e, f: recovery of G60 by design and N
    for k, ri in enumerate(("RI1", "RI2")):
        ax = fig.add_subplot(gs[2, k])
        r = REC[REC.ri_true == ri]
        for d in DES:
            x = r[r.design == d].sort_values("N")
            if len(x):
                ax.plot(x.N, x.r_G60, color=DCOL[d], marker=DMK[d], ms=3.2, lw=1.0, mec="white", mew=0.3, label=d)
        ax.set_xscale("log", base=2)
        ax.set_xticks([10, 40, 160], ["10", "40", "160"])
        ax.set_ylim(0, 1)
        ax.set_xlabel("Participants (N)")
        ax.set_ylabel("r (estimated vs true G60)" if k == 0 else "")
        if not len(r):
            ax.text(0.5, 0.5, "not run", transform=ax.transAxes, ha="center")
        panel(ax, "ef"[k], f"Recovery of G60, {RIL[ri]}")
    fig.legend(handles=[Line2D([], [], color=DCOL[d], marker=DMK[d], ms=3.2, lw=1.0, label=d) for d in DES]
               + [Line2D([], [], ls="none", marker=TCMK[t], color=INK, ms=3, label=f"τc = {t:g} s") for t in TCMK],
               loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=9, fontsize=6, columnspacing=1.0, handletextpad=0.3)
    save(fig, "figS3_task2_sensitivity", supp=True)
    caption("figS3_task2_sensitivity",
            "Sensitivity of the realistic simulations to the assumed truth (group-mean analysis, realistic cohorts with between-person spread and AR(1) noise). "
            "(a, b) Calibrated power of the primary test against the true G60 for every offline-learning cell (κ ∈ {0.05, 0.10, "
            "0.15, 0.25, 0.40}, τc ∈ {5, 30, 120} s; τr = 50 s, restart terms on, N = 40). At the same G60, a short τc gives "
            "more power because more of the gain happens within short rests. (c) Calibrated power at κ = 0.15, τc = 30 s over "
            "the nuisance values. (d) False-positive rate of the uncalibrated test (LR > 2.71) when there is no offline "
            "learning, averaged over τr and restart; the nominal rate is 5%. A one-timescale analysis of data with slow "
            "fatigue (lower rows) is the case in which slow fatigue is mistaken for offline learning. (e, f) Correlation between the estimated and true G60 across simulated "
            "studies with κ > 0. For two-timescale truths only a planned subset of the cells was run, to limit computing time.",
            out)


if __name__ == "__main__":
    main()
