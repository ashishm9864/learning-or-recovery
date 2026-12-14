"""Supplementary Figure S6: what the power of the recommended design depends on (plan 10, B2-B6).
Reads results/review_power.csv and review_n80.csv (src/design_review.py)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from ..config import RESULTS
from .style import BLUE, GREEN, INK, MUTED, ORANGE, PINK, SKY, VERM, W2, caption, panel, save

SPREAD = {0.0: (SKY, "o", "none"), 0.5: (GREEN, "s", "half"), 1.0: (VERM, "*", "as estimated"), 1.5: (BLUE, "^", "1.5 times")}


def main() -> None:
    P = pd.read_csv(RESULTS / "review_power.csv")
    T = pd.read_csv(RESULTS / "review_n80.csv")
    R = P[(P.family == "T2") & P.design.isin(["REC", "REC5"])]
    std = R[(R.part == "prec") & (R.design == "REC") & (R.effect_ms == 50)]
    base = std[std.analysis == "standard"].sort_values("N")
    fig, axes = plt.subplots(2, 2, figsize=(W2, 5.4), gridspec_kw=dict(wspace=0.3, hspace=0.85))

    def line(ax, g, col, mk, ls="-", lw=1.2):
        ax.fill_between(g.N, 100 * (g.power - 2 * g.se), 100 * (g.power + 2 * g.se), color=col, alpha=0.12, lw=0)
        ax.plot(g.N, 100 * g.power, color=col, marker=mk, ms=6 if mk == "*" else 4, mec="white", mew=0.4, ls=ls, lw=lw)

    def axis(ax):
        ax.axhline(80, color=MUTED, lw=0.6, ls=(0, (2, 2)))
        ax.set_xscale("log", base=2)
        ax.set_xticks([40, 80, 160, 240], ["40", "80", "160", "240"])
        ax.set_ylim(0, 100)
        ax.set_xlabel("Participants (N)")
        ax.set_ylabel("Calibrated power (%), 50 ms")

    # a: person spread
    ax = axes[0, 0]
    sp = {1.0: base, **{s: R[(R.part == "spread") & (R.spread == s) & (R.effect_ms == 50)].sort_values("N") for s in (0.0, 0.5, 1.5)}}
    for s, (col, mk, lab) in SPREAD.items():
        if len(sp[s]):
            line(ax, sp[s], col, mk, lw=1.8 if s == 1.0 else 1.1)
    axis(ax)
    ax.legend(handles=[Line2D([], [], color=c, marker=m, ms=4, lw=1.1, label=lab) for c, m, lab in SPREAD.values()], loc="upper center",
              bbox_to_anchor=(0.5, -0.24), ncol=4, columnspacing=1.0, title="spread between people", title_fontsize=6, fontsize=5.8)
    panel(ax, "a", "How much people differ")

    # b: kind of consolidation, shortest rest, analysis
    ax = axes[0, 1]
    alt = [("Reference", base, VERM, "*", "-"),
           ("Rests consolidate recent practice", R[(R.part == "practice") & (R.analysis == "standard")].sort_values("N"), PINK, "D", (0, (4, 2))),
           ("Shortest rest 5 s", R[(R.part == "rest5") & (R.effect_ms == 50)].sort_values("N"), BLUE, "s", (0, (5, 1.5, 1, 1.5))),
           ("Whitened likelihood", std[std.analysis == "whitened"].sort_values("N"), GREEN, "^", (0, (1.5, 1.2))),
           ("Start term of either sign", std[std.analysis == "free start"].sort_values("N"), ORANGE, "o", (0, (7, 2)))]
    for lab, g, col, mk, ls in alt:
        if len(g):
            line(ax, g, col, mk, ls, 1.8 if mk == "*" else 1.1)
    axis(ax)
    ax.legend(handles=[Line2D([], [], color=c, marker=m, ms=4, ls=ls, lw=1.1, label=lab) for lab, g, c, m, ls in alt if len(g)],
              loc="upper center", bbox_to_anchor=(0.45, -0.24), ncol=2, fontsize=5.8, handlelength=2.6, columnspacing=1.0)
    panel(ax, "b", "One change at a time")

    # c: estimated against true gain at N = 160
    ax = axes[1, 0]
    bias = {}
    for i, (s, (col, mk, lab)) in enumerate(SPREAD.items()):
        g = sp[s][sp[s].N == 160]
        if not len(g):
            continue
        r = g.iloc[0]
        ax.plot([r.est_ms_q05, r.est_ms_q95], [i, i], color=col, lw=1.4)
        ax.plot(r.est_ms_median, i, mk, color=col, ms=7 if mk == "*" else 5, mec="white", mew=0.5, zorder=3)
        ax.plot([r.true_ms] * 2, [i - 0.3, i + 0.3], color=INK, lw=1.4)
        bias[s] = float(r.cover_bias)
    ax.set_yticks(range(len(SPREAD)), [lab for _, _, lab in SPREAD.values()])
    ax.set_ylim(len(SPREAD) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, None)
    ax.set_ylabel("spread between people")
    ax.set_xlabel("Gain over a 60 s rest (ms), N = 160")
    ax.legend(handles=[Line2D([], [], ls="none", marker="o", color=MUTED, ms=4, label="estimate: median, 5–95% of studies"),
                       Line2D([], [], ls="none", marker="|", color=INK, ms=8, mew=1.4, label="mean true gain")], loc="upper center",
              bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=5.8, handletextpad=0.3)
    panel(ax, "c", "Estimated against true gain")

    # d: false alarms when the start of a block is faster after every rest
    ax = axes[1, 1]
    F = R[R.part == "benefit"]
    fa = {}
    for k, (ana, col, lab) in enumerate((("standard", VERM, "start term can only slow"), ("free start", ORANGE, "start term of either sign"))):
        g = F[F.analysis == ana].sort_values("N")
        x = np.arange(len(g)) + 0.19 * (2 * k - 1)
        ax.bar(x, 100 * g.power, width=0.34, color=col, label=lab)
        ax.errorbar(x, 100 * g.power, yerr=200 * g.se, fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.8)
        for xi, v, e in zip(x, g.power, g.se):
            ax.text(xi, 100 * v + 200 * e + 0.7, f"{100 * v:.0f}%", ha="center", fontsize=6.2)
        fa[ana] = {int(n): float(v) for n, v in zip(g.N, g.power)}
        ax.set_xticks(range(len(g)), [f"N = {int(n)}" for n in g.N])
    ax.axhline(5, color=MUTED, lw=0.8, ls=(0, (2, 2)))
    ax.set_ylim(0, 25)
    ax.set_ylabel("Studies that reject (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=5.8)
    panel(ax, "d", "False alarms from a restart benefit")
    save(fig, "figS6_design_checks", supp=True)

    def n(part, design="REC", spread=1.0, ana="standard") -> str:
        t = T[(T.part == part) & (T.design == design) & (T.family == "T2") & (T.spread == spread) & (T.effect_ms == 50) & (T.analysis == ana)]
        if not len(t):
            return "not run"
        r = t.iloc[0]
        if not np.isfinite(r.n80):
            return f"more than {r.n_max}"
        return f"at most {r.n_min}" if r.n80 <= r.n_min else f"{r.n80:.0f}"
    caption("figS6_design_checks",
            "What the power of the recommended design depends on (exploratory; true gain 50 ms over a 60 s rest; bands and whiskers: ± 2 "
            "standard errors, including the error of the threshold). (a) Spread of learning rates and recovery times between people: none, "
            f"half, as estimated from G&R 2024, and 1.5 times. N for 80% power: {n('spread', spread=0.0)}, {n('spread', spread=0.5)}, {n('prec')} and "
            f"{n('spread', spread=1.5)}. (b) One change at a time: rests consolidate what was practised recently instead of closing part of "
            f"the whole gap (N for 80% power {n('practice')}); no rest shorter than 5 s ({n('rest5', design='REC5')}); likelihood whitened for AR(1) noise "
            f"({n('prec', ana='whitened')}); a start-of-block term that may be a cost or a benefit ({n('prec', ana='free start')}). (c) The estimated gain "
            "against the true one at N = 160, by spread. (d) Simulated studies without offline learning in which the first sequences of every "
            "block are up to 100 ms faster, equally after every rest: share in which the test declares offline learning (dashed: the nominal 5%).",
            dict(bias_ms={str(k): v for k, v in bias.items()}, false_alarms=fa))


if __name__ == "__main__":
    main()
