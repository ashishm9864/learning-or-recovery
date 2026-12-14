"""Figure 6: neither model describes the data (plan 11, A and C). (a-c) The model with offline learning tested as the null
model against three more flexible ones. (d) Mean residual of that model by position in the block. (e) Power of the recommended
design when simulated studies are analysed like the real data.

Reads results/review2_lof.csv, review2_bootstrap_draws.csv, review2_lof_offsets.csv, review2_pooled_power.csv."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

from ..config import RESULTS
from .style import BLUE, DS_ORDER, DSL, GREEN, INK, LIGHT, MUTED, ORANGE, PINK, VERM, W2, caption, panel, save

TESTS = (("either sign", "lr", "RI and start-of-block term\nof either sign"), ("block offsets", "t_block", "Free offset per\ngroup and block"),
         ("position offsets", "t_pos", "Free offset per group\nand position"))
DCOL = dict(zip(DS_ORDER, (BLUE, GREEN, ORANGE, VERM, PINK)))
DMARK = dict(zip(DS_ORDER, "osD^v"))


def main() -> None:
    L = pd.read_csv(RESULTS / "review2_lof.csv").set_index(["test", "dataset"])
    D = pd.read_csv(RESULTS / "review2_bootstrap_draws.csv")
    D = D[D.variant == "lof"]
    O = pd.read_csv(RESULTS / "review2_lof_offsets.csv")
    P = pd.read_csv(RESULTS / "review2_pooled_power.csv")
    fig = plt.figure(figsize=(W2, 4.5))
    top = GridSpec(1, 3, figure=fig, left=0.10, right=0.96, top=0.91, bottom=0.60, wspace=0.42)
    bot = GridSpec(1, 2, figure=fig, left=0.10, right=0.96, top=0.43, bottom=0.10, wspace=0.28, width_ratios=(1.25, 1))
    f = lambda x: np.log10(1 + np.maximum(np.asarray(x, float), 0))
    for k, (test, col, title) in enumerate(TESTS):
        ax = fig.add_subplot(top[k])
        for i, ds in enumerate(DS_ORDER):
            x, r = D[D.dataset == ds][col].values, L.loc[(test, ds)]
            ax.plot(f([x.min(), x.max()]), [i, i], color=LIGHT, lw=0.8, zorder=1)
            ax.plot(f([np.quantile(x, 0.25), np.quantile(x, 0.95)]), [i, i], color=BLUE, lw=4, alpha=0.45, solid_capstyle="butt", zorder=2)
            ax.plot(f(np.median(x)), i, "|", color=BLUE, ms=7, mew=1.2, zorder=3)
            ax.plot(f(r.stat_obs), i, "D", color=VERM, ms=4.5, mec="white", mew=0.5, zorder=4)
            ax.text(1.02, i, f"{r.p_holm:.3f}" if r.p_holm < 0.1 else f"{r.p_holm:.2f}", transform=ax.get_yaxis_transform(), fontsize=6, va="center", color=INK)
        ax.text(1.02, 1.0, "Holm p", transform=ax.transAxes, fontsize=5.8, va="bottom", color=MUTED)
        ax.set_yticks(range(len(DS_ORDER)), [DSL[d] for d in DS_ORDER] if k == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(len(DS_ORDER) - 0.5, -0.6)
        hi = max(float(L.loc[test].stat_obs.max()), float(D[col].max()))
        ticks = [t for t in (0, 1, 10, 100, 1000, 10000) if t <= hi * 1.5]
        lo = min(float(D[col].min()), float(L.loc[test].stat_obs.min()))
        ticks = [t for t in ticks if t >= lo / 3] if lo > 3 else ticks
        ax.set_xticks([f(t) for t in ticks], [f"{t:,}" for t in ticks])
        ax.set_xlim(f(lo) - 0.12, f(hi) + 0.15)
        ax.set_xlabel("Likelihood ratio" if col == "lr" else "Fall in chi-square")
        ax.set_title(title, fontsize=6.8)
        panel(ax, "abc"[k])
    ax = fig.add_subplot(bot[0])
    pos = O[(O.kind == "pos")]
    for ds in DS_ORDER:
        g = pos[(pos.dataset == ds) & (pos.cell <= 10)].groupby("cell").ms.mean()
        ax.plot(g.index, g.values, color=DCOL[ds], marker=DMARK[ds], ms=3, lw=1, label=DSL[ds])
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_xlabel("Position of the sequence in the block (first not scored)")
    ax.set_ylabel("Observed minus fitted (ms)")
    ax.set_ylim(-28, 38)
    ax.legend(ncol=3, fontsize=5.8, loc="upper center")
    panel(ax, "d", "What Hyb·RI2 misses within blocks")
    ax = fig.add_subplot(bot[1])
    cells = [(0, 1.0, "no gain"), (50, 1.0, "50 ms gain"), (0, 1.5, "no gain,\npeople differ\n1.5 × as much"), (50, 1.5, "50 ms gain,\npeople differ\n1.5 × as much")]
    xt = []
    for j, (e, sp, lab) in enumerate(cells):
        for N, dx, col, mk in ((80, -0.14, BLUE, "o"), (160, 0.14, VERM, "s")):
            r = P[(P.effect_ms == e) & (P.spread == sp) & (P.N == N)]
            if len(r):
                r = r.iloc[0]
                ax.errorbar(j + dx, 100 * r.share, yerr=[[100 * (r.share - r.lo)], [100 * (r.hi - r.share)]], fmt=mk, color=col, ms=4, lw=1,
                            label=f"N = {N}" if j == 0 else None)
        xt.append(lab)
    ax.axhline(5, color=MUTED, lw=0.7, ls=":")
    ax.axhline(80, color=MUTED, lw=0.7, ls="--")
    ax.set_xticks(range(len(cells)), xt, fontsize=5.6)
    ax.set_ylim(-3, 100)
    ax.set_xlim(-0.5, len(cells) - 0.5)
    ax.set_ylabel("Studies that reject (%)")
    ax.legend(loc="upper left", fontsize=6)
    panel(ax, "e", "Recommended design, full analysis")
    save(fig, "fig6_misfit")
    q = L.reset_index()
    n = q[q.p_holm < 0.05].dataset.nunique()
    caption("fig6_misfit",
            "Neither model describes the data, and what the full analysis can detect (exploratory). (a–c) The model with offline learning "
            f"(Hyb·RI2) as the null model in the calibrated test, against three more flexible models. Symbols as in Fig. 5c; {int(q.B.max())} null data "
            f"sets per data set; Holm-adjusted p over the five data sets in each panel. At least one of the three tests rejects the model in {n} of "
            "5 data sets. (d) Mean residual of the pooled fit of Hyb·RI2 by position in the block, averaged over groups. (e) Simulated studies of "
            f"the recommended design, analysed like the real data ({int(P.studies.min())} studies per point, exact 95% intervals). Dotted line: 5%. "
            "Dashed line: 80%.",
            dict(n_rejected=int(n)))


if __name__ == "__main__":
    main()
