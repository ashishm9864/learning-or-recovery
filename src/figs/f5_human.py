"""Figure 5: human data. Group fits of the primary pair (with the 300 s retention tests) and the calibrated likelihood-ratio
tests (Task 4 bootstrap). The checks that use the hierarchical fits are in not part of the paper (src/figs/not_in_paper).

Reads results/figdata_group_curves.csv (src/figs/curves.py) and task4_bootstrap*.csv.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

from ..config import RESULTS
from .style import BLUE, DS_ORDER, DSL, INK, LIGHT, MCOL, MNAME, MSTY, MUTED, VERM, W2, caption, panel, save

PAIR = ("On_RI2_R1", "Hyb_RI2_R1")


def curve_panel(ax, g: pd.DataFrame, title: str, ylab: bool) -> None:
    g = g.sort_values("block")
    t, y, se = g.t_mid_min.values, g.observed.values, g.observed_se.values
    gap = np.r_[0.0, np.diff(t)]
    # a 300 s rest, either scheduled before a scored block or before an unscored warm-up block (G&R 2022): > 3 min of clock
    long = (g.rest_before.values >= 290) | (gap > 3.0)
    seg = np.cumsum(long)                                   # break lines at the long rests
    for m in PAIR:
        for k in np.unique(seg):
            i = seg == k
            if i.sum() == 1:                                # a single test block: short horizontal mark
                ax.plot(t[i], g[m].values[i], marker="_", ms=9, mew=1.6, color=MCOL[m], ls="none", zorder=3)
            else:
                ax.plot(t[i], g[m].values[i], color=MCOL[m], ls=MSTY[m], lw=1.2, zorder=3)
    ax.errorbar(t, y, yerr=se, fmt="o", ms=2.2, color=INK, mec="none", elinewidth=0.5, capsize=0, zorder=4)
    for j in np.where(long)[0]:
        ax.axvspan(t[j - 1] + 0.1, t[j] - 0.1, color=LIGHT, alpha=0.4, lw=0, zorder=0)
        ax.text((t[j - 1] + t[j]) / 2, 0.97, "300 s", transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=5.6, color=MUTED)
    ax.set_title(title, fontsize=6.8)
    ax.set_xlim(-0.04 * t.max(), t.max() * 1.06)
    if ylab:
        ax.set_ylabel("Time per sequence (s)")


def lr_panel(ax) -> dict:
    B = pd.read_csv(RESULTS / "task4_bootstrap.csv")
    B = B[(B.pair == "RI2") & B.spread].set_index("dataset")
    D = pd.read_csv(RESULTS / "task4_bootstrap_draws.csv")
    D = D[(D.pair == "RI2") & D.spread]
    ext = RESULTS / "task4_bootstrap_ext.csv"
    E = pd.read_csv(ext).set_index("dataset") if ext.exists() else None
    # The null distributions drawn are those of the pre-planned run (B = 200), which gives the primary p;
    # the exploratory extension to B = 1,000 is shown as a second p column only.
    f = lambda x: np.log10(1 + np.maximum(x, 0))
    out = {}
    for i, ds in enumerate(DS_ORDER):
        x = D[D.dataset == ds].lr.values
        q50, q95, mx = np.quantile(x, 0.5), np.quantile(x, 0.95), x.max()
        ax.plot([f(0), f(mx)], [i, i], color=LIGHT, lw=0.8, zorder=1)
        ax.plot([f(np.quantile(x, 0.25)), f(q95)], [i, i], color=BLUE, lw=4, solid_capstyle="butt", alpha=0.45, zorder=2)
        ax.plot(f(q50), i, "|", color=BLUE, ms=7, mew=1.2, zorder=3)
        obs = float(B.loc[ds, "lr_obs"])
        ax.plot(f(obs), i, "D", color=VERM, ms=4.5, mec="white", mew=0.5, zorder=4)
        r = B.loc[ds]
        ph, phu = float(r.p_holm), float(r.p_holm_mc_hi)
        e = E.loc[ds] if E is not None and ds in E.index and int(E.loc[ds, "B"]) > int(r.B) else None
        out[ds] = dict(lr_obs=obs, null_q95=float(q95), null_max=float(mx), B=int(r.B), p_holm=ph, p_holm_mc_hi=phu,
                       p_holm_ext=None if e is None else float(e.p_holm),
                       p_holm_ext_mc_hi=None if e is None else float(e.p_holm_mc_hi))
        tr = ax.get_yaxis_transform()
        ax.text(1.03, i, f"{ph:.3f} ({phu:.2f})", transform=tr, va="center", ha="left", fontsize=6, color=INK)
        ax.text(1.40, i, "–" if e is None else f"{float(e.p_holm):.3f} ({float(e.p_holm_mc_hi):.2f})", transform=tr,
                va="center", ha="left", fontsize=6, color=MUTED)
    ax.set_yticks(range(len(DS_ORDER)), [DSL[d] for d in DS_ORDER])
    ax.set_ylim(len(DS_ORDER) - 0.5, -0.6)
    ax.tick_params(axis="y", length=0, pad=7)
    ticks = [0, 1, 10, 100, 1000]
    ax.set_xticks([f(t) for t in ticks], [str(t) for t in ticks])
    ax.set_xlim(-0.12, f(2000))
    ax.set_xlabel("Likelihood ratio, Hyb·RI2 vs On·RI2 (log(1 + LR) axis)")
    ax.tick_params(axis="y", length=0, pad=5)
    ax.text(1.03, 1.02, "Holm p, B = 200\n(MC upper)", transform=ax.transAxes, fontsize=5.5, ha="left", va="bottom", color=INK)
    ax.text(1.40, 1.02, "B = 1,000\n(exploratory)", transform=ax.transAxes, fontsize=5.5, ha="left", va="bottom", color=MUTED)
    return out


def main() -> None:
    T = pd.read_csv(RESULTS / "figdata_group_curves.csv")
    fig = plt.figure(figsize=(W2, 4.1))
    gs = GridSpec(2, 4, figure=fig, hspace=0.66, wspace=0.42)
    g24 = T[T.dataset == "gupta_rickard_2024"]
    axes = []
    for k, c in enumerate(sorted(g24.condition.unique())):
        g = g24[g24.condition == c]
        nb, rest = g.block.nunique(), int(np.median(g.rest_before[(g.rest_before > 0) & (g.rest_before < 290)]))
        ax = fig.add_subplot(gs[0, k], sharey=axes[0] if axes else None)
        curve_panel(ax, g, f"G&R 2024, {c}: {nb} blocks,\n{rest} s rests (N = {int(g.n_total.iloc[0])})", k == 0)
        if k:
            plt.setp(ax.get_yticklabels(), visible=False)
        axes.append(ax)
    panel(axes[0], "a")
    d2 = T[T.dataset == "das_2025_exp2"]
    bx = []
    for k, c in enumerate(("Breaks", "NoBreaks")):
        g = d2[d2.condition == c]
        ax = fig.add_subplot(gs[1, k], sharey=bx[0] if bx else None)
        curve_panel(ax, g, f"Das Exp. 2, {'Breaks' if c == 'Breaks' else 'No-Breaks'}\n(N = {int(g.n_total.iloc[0])})", k == 0)
        ax.set_xlabel("Time in session (min)")
        if k:
            plt.setp(ax.get_yticklabels(), visible=False)
        bx.append(ax)
    for ax in axes:
        ax.set_xlabel("Time in session (min)")
    panel(bx[0], "b")
    fig.legend(handles=[Line2D([], [], color=MCOL[m], ls=MSTY[m], label=MNAME[m] + (" (no offline)" if m.startswith("On") else " (offline)"))
                        for m in PAIR] + [Line2D([], [], ls="none", marker="o", color=INK, ms=3, label="observed block mean ± SE")],
               loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=6.3)
    ax = fig.add_subplot(gs[1, 2:])
    pos = ax.get_position()                      # leave room for the data-set labels next to panel b
    ax.set_position([pos.x0 + 0.045, pos.y0, pos.width - 0.045, pos.height])
    lr = lr_panel(ax)
    panel(ax, "c", "Calibrated likelihood-ratio tests")
    save(fig, "fig5_human")

    sig = [DSL[d] for d, v in lr.items() if v["p_holm"] < 0.05]
    rob = [DSL[d] for d, v in lr.items() if v["p_holm_ext_mc_hi"] is not None and v["p_holm_ext_mc_hi"] < 0.05]
    caption("fig5_human",
            "Human data. (a, b) Block means of the time per sequence (± SE across people; first sequences not scored) and the "
            "pooled fits of the primary pair: online learning with two-timescale RI and restart terms (On·RI2, no offline "
            "learning) and the same with offline learning (Hyb·RI2). The two predictions are nearly indistinguishable at the "
            "group level. The block counts of G&R 2024 include the test: 12 training and 2 test blocks (M groups) or 36 and 6 "
            "(S groups). Grey bands mark the rests of about 300 s before the tests. (c) Calibrated likelihood-ratio tests "
            "of G60 = 0: the null distribution from parametric bootstrap data sets (resampled people, person spread in η and "
            "τr, AR(1) noise; bar: interquartile range to 95th percentile; tick: median; thin line: maximum) and the observed "
            "LR (diamond), from the planned run of B = 200 null data sets per data set. Holm-adjusted p over the five "
            f"data sets: p < 0.05 in {len(sig)} of 5 ({', '.join(sig)}); in brackets, the Holm p at the upper end of the "
            "Clopper–Pearson 95% interval for the Monte Carlo error, which is above 0.05 for every data set at B = 200. "
            "Grey column: the exploratory extension to B = 1,000 in all five data sets, in which "
            f"{len(rob)} stay below 0.05 even at the Monte Carlo upper limit ({', '.join(rob)}). Table S4 shows how the result "
            "changes with the modelling choices.",
            dict(lr={DSL[k]: v for k, v in lr.items()}, n_sig=len(sig)))


if __name__ == "__main__":
    main()
