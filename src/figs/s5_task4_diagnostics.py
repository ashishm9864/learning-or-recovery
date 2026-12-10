"""Supplementary Figure S5: Task 4 diagnostics. (a) Convergence of every hierarchical fit (max R-hat and min bulk ESS, first
run and retry) and which fit was used; (b) participants with high Pareto-k in the leave-one-out comparison; (c) posterior
predictive checks of the two pre-specified statistics.
Reads results/task4_diagnostics.csv, task4_loo.csv and task4_ppc.csv (written by src/task4_report.py)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from ..config import RESULTS
from .style import DS_ORDER, DSL, INK, LIGHT, MCOL, MSHORT, MUTED, VERM, W2, caption, panel, save

MODELS = ("On_RI2_R1", "Hyb_RI2_R1", "On_RI1_R1", "Hyb_RI1_R1")
USED = {"NUTS": "NUTS", "NUTS retry": "NUTS retry", "Laplace (NUTS failed twice)": "Laplace",
        "SVI (plan fallback, secondary pair)": "SVI", "NUTS, failed diagnostics": "failed"}


def main() -> None:
    from matplotlib.ticker import NullFormatter
    from matplotlib.transforms import blended_transform_factory
    Dg = pd.read_csv(RESULTS / "task4_diagnostics.csv")
    Lo = pd.read_csv(RESULTS / "task4_loo.csv")
    Pp = pd.read_csv(RESULTS / "task4_ppc.csv")
    order = [DSL[d] for d in DS_ORDER]
    rows = [(d, m) for d in order for m in MODELS if ((Dg.dataset == d) & (Dg.model == m)).any()]
    n = len(rows)
    fig, axes = plt.subplots(1, 4, figsize=(W2, 1.2 + 0.17 * n), sharey=True,
                             gridspec_kw=dict(width_ratios=[1.1, 0.8, 1.1, 0.6], wspace=0.42))
    ylim = (n - 0.5, -0.9)

    def rh(v):                                   # R-hat - 1 on a log axis; R-hat >= 2 (or infinite) is drawn at 1
        return float(np.clip(v - 1.0, 3e-4, 1.0)) if np.isfinite(v) else 1.0

    # a: R-hat (first run, retry) with the fit used
    ax = axes[0]
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    for i, (d, m) in enumerate(rows):
        r = Dg[(Dg.dataset == d) & (Dg.model == m)].iloc[0]
        svi = str(r.used).startswith("SVI")
        if not svi:                              # SVI has no R-hat or ESS
            ax.plot(rh(r.max_rhat), i, "o", mfc="white", mec=MCOL[m], ms=3.6, mew=0.8)
        rr = r.get("retry_rhat", np.nan)
        if pd.notna(rr):
            ax.plot([rh(r.max_rhat), rh(rr)], [i, i], color=MCOL[m], lw=0.6)
            ax.plot(rh(rr), i, "o", color=MCOL[m], ms=3.6)
        ax.text(1.03, i, USED.get(r.used, r.used), transform=tr, fontsize=5.6, va="center", ha="left",
                color=VERM if r.used.startswith(("Laplace", "NUTS, failed")) else INK)
    ax.text(1.03, -0.75, "fit used", transform=tr, fontsize=5.6, va="center", ha="left", color=MUTED)
    ax.axvline(0.01, color=VERM, lw=0.7, ls=(0, (2, 2)))
    ax.set_xscale("log")
    ax.set_xlim(2e-4, 1.6)
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1.0], ["1.001", "1.01", "1.1", "≥ 2"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(range(n), [f"{d}, {MSHORT[m]}" for d, m in rows], fontsize=5.8)
    ax.set_ylim(*ylim)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xlabel("max R-hat (log scale of R-hat − 1)")
    panel(ax, "a", "Convergence")
    # b: ESS (first run and retry) and the pass line
    bx = axes[1]
    for i, (d, m) in enumerate(rows):
        r = Dg[(Dg.dataset == d) & (Dg.model == m)].iloc[0]
        if str(r.used).startswith("SVI") or not np.isfinite(r.min_ess_bulk):
            continue
        bx.plot(r.min_ess_bulk, i, "o", mfc="white", mec=MCOL[m], ms=3.6, mew=0.8)
        re = r.get("retry_ess", np.nan)
        if pd.notna(re):
            bx.plot([r.min_ess_bulk, re], [i, i], color=MCOL[m], lw=0.6)
            bx.plot(re, i, "o", color=MCOL[m], ms=3.6)
    bx.axvline(400, color=VERM, lw=0.7, ls=(0, (2, 2)))
    bx.set_xscale("log")
    bx.set_xlim(2, 8000)
    bx.set_xticks([10, 100, 1000], ["10", "100", "1000"])
    bx.xaxis.set_minor_formatter(NullFormatter())
    bx.tick_params(axis="y", length=0)
    bx.set_xlabel("min bulk ESS")
    panel(bx, "b", "Sample size")
    # c: PPCs, standardised position of the observed statistic in the replicated distribution
    cx = axes[2]
    stats = list(dict.fromkeys(Pp.statistic))
    smk = {s: ("o" if s.startswith("mean") else "s") for s in stats}
    for i, (d, m) in enumerate(rows):
        for st in stats:
            r = Pp[(Pp.dataset == d) & (Pp.model == m) & (Pp.statistic == st)]
            if not len(r):
                continue
            r = r.iloc[0]
            half = (r.rep_q975 - r.rep_q025) / 2
            z = (r.observed - r.replicated_median) / half if half > 0 else np.nan
            cx.plot(np.clip(z, -4, 4), i + (-0.17 if smk[st] == "o" else 0.17), smk[st], ms=3.4,
                    mfc=MCOL[m] if r.outside_95 else "white", mec=MCOL[m], mew=0.8, clip_on=False)
    cx.axvspan(-1, 1, color=LIGHT, alpha=0.3, lw=0)
    cx.axvline(0, color=MUTED, lw=0.6)
    cx.set_xlim(-4.3, 4.3)
    cx.set_xticks([-4, -2, 0, 2, 4], ["≤ −4", "−2", "0", "2", "≥ 4"])
    cx.tick_params(axis="y", length=0)
    cx.set_xlabel("observed − replicated median\n(in half-widths of the 95% interval)")
    panel(cx, "c", "Posterior predictive checks")
    # d: participants with Pareto-k > 0.7 in PSIS-LOO (up to 5 per fit are replaced by exact refits)
    dx = axes[3]
    for i, (d, m) in enumerate(rows):
        ri = "RI2" if "RI2" in m else "RI1"
        side = "On" if m.startswith("On") else "Hyb"
        r = Lo[(Lo.dataset == d) & (Lo.ri == ri)]
        if not len(r) or f"k_gt_07_{side}" not in r:
            continue
        k = int(r.iloc[0][f"k_gt_07_{side}"])
        dx.barh(i, k, height=0.55, color=MCOL[m], lw=0)
        dx.text(k + 0.3, i, str(k), fontsize=5.4, va="center", color=INK)
    dx.axvline(5, color=MUTED, lw=0.6, ls=(0, (2, 2)))
    dx.set_xlim(0, max(8, float(np.nanmax(Lo.filter(like="k_gt_07").values)) + 2) if len(Lo) else 8)
    dx.tick_params(axis="y", length=0)
    dx.set_xlabel("participants with\nPareto-k > 0.7")
    panel(dx, "d", "PSIS-LOO")
    fig.legend(handles=[Line2D([], [], ls="none", marker="o", mfc="white", mec=INK, ms=3.6, label="first NUTS run"),
                        Line2D([], [], ls="none", marker="o", color=INK, ms=3.6, label="NUTS retry"),
                        Line2D([], [], color=VERM, lw=0.7, ls=(0, (2, 2)), label="pass threshold"),
                        Line2D([], [], ls="none", marker="o", mfc="white", mec=INK, ms=3.6, label="PPC: mean after ≥ 300 s rests"),
                        Line2D([], [], ls="none", marker="s", mfc="white", mec=INK, ms=3.6, label="PPC: within-block slowing"),
                        Line2D([], [], ls="none", marker="s", color=INK, ms=3.6, label="PPC filled: outside the 95% interval")],
               loc="upper center", bbox_to_anchor=(0.5, 1.0 + 0.12 / (1.2 + 0.17 * n)), ncol=3, fontsize=5.8, columnspacing=1.2)
    save(fig, "figS5_task4_diagnostics", supp=True)
    n_pass = int((Dg.used.isin(["NUTS", "NUTS retry"])).sum())
    n_lap = int(Dg.used.str.startswith("Laplace").sum())
    n_svi = int(Dg.used.str.startswith("SVI").sum())
    n_out = int(Pp.outside_95.sum())
    caption("figS5_task4_diagnostics",
            "Diagnostics of the hierarchical fits (Task 4). (a) Largest R-hat over all parameters in the first NUTS run (open) "
            "and the retry (filled); a fit passes if R-hat < 1.01 (dashed), bulk ESS > 400 and divergences < 1% (plan 04 §4). "
            "Right-hand column: the fit used for inference (red: Laplace fallback or failed); SVI fits have no R-hat or ESS. "
            f"{n_pass} fits passed NUTS (first run or retry), {n_lap} use the Laplace fallback and {n_svi} the planned SVI "
            "fallback for the secondary pair. (b) Smallest bulk ESS (dashed: 400). (c) Posterior predictive checks of the two pre-specified "
            "statistics: the mean sequence time after the 300 s rests and the slowing within long blocks. Position of the "
            "observed value relative to the replicated distribution, in half-widths of its central 95% interval (grey band: "
            f"inside); filled: outside the 95% interval ({n_out} of {len(Pp)} checks). (d) Participants whose Pareto-k in the "
            "leave-one-participant-out comparison exceeds 0.7; up to 5 per fit (dashed) were refitted without that participant, "
            "and the rest make the comparison less reliable (flagged in the report). Laplace fits have no exact refits.",
            dict(n_nuts_passed=n_pass, n_laplace=n_lap, n_svi=n_svi, n_ppc_outside=n_out, n_ppc=int(len(Pp))))


if __name__ == "__main__":
    main()
