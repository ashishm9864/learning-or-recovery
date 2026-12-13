"""Figure 6: the size of the offline gain depends on the version of the model. Three estimates per data set (exploratory):
the pooled fits behind the calibrated tests, the hierarchical model in which RI and warm-up can only slow each person
(plan 10, C), and the hierarchical model as planned (signs free).

Reads results/gain_sizes.csv (src/gain_sizes.py) and results/review_hier.csv (src/hier_sign_report.py).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from ..config import RESULTS
from .style import DS_ORDER, DSL, GREEN, LIGHT, MUTED, VERM, W2, caption, panel, save

EST = (("pooled", VERM, "o", "-", "pooled fits (as in the tests)"),
       ("hier_sign", GREEN, "s", "-", "hierarchical, RI and warm-up can only slow people"),
       ("hier_planned", MUTED, "D", "-", "hierarchical as planned, RI may speed people up"))


def main() -> None:
    d = pd.read_csv(RESULTS / "gain_sizes.csv")
    f = RESULTS / "review_hier.csv"
    if f.exists():
        h = pd.read_csv(f).query("model == 'Hyb_RI2_R1'").assign(estimator="hier_sign")
        d = pd.concat([d, h[["dataset", "estimator", "G60", "G60_lo", "G60_hi", "ms", "ms_lo", "ms_hi"]]], ignore_index=True)
    d = d.set_index(["dataset", "estimator"])
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.9), sharey=True, gridspec_kw=dict(wspace=0.08, width_ratios=[1.35, 1]))
    nums = {}
    for ax, c, xmin in ((axes[0], "ms", 1.0), (axes[1], "G60", 0.0)):
        for i, ds in enumerate(DS_ORDER):
            if i:
                ax.axhline(i - 0.5, color=LIGHT, lw=0.5, zorder=0)
            for k, (e, col, mk, ls, lab) in enumerate(EST):
                if (ds, e) not in d.index:
                    continue
                r = d.loc[(ds, e)]
                y = i + 0.24 * (k - 1)
                ax.plot([max(r[f"{c}_lo"], xmin), r[f"{c}_hi"]], [y, y], color=col, lw=1.4, ls=ls)
                ax.plot(r[c], y, mk, color=col, ms=4.4 if mk != "D" else 3.8, mec="white", mew=0.5, zorder=3,
                        label=lab if (i == 0 and ax is axes[0]) else None)
                nums[f"{DSL[ds]} {e} {c}"] = [float(r[c]), float(r[f"{c}_lo"]), float(r[f"{c}_hi"])]
    axes[0].set_xscale("log")
    axes[0].set_xlim(1, 2500)
    axes[0].set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    axes[0].set_xlabel("Gain over a 60 s rest (ms, log axis)")
    axes[1].set_xlim(0, 0.8)
    axes[1].set_xlabel("G60: fraction of the remaining gap")
    axes[0].set_yticks(range(len(DS_ORDER)), [DSL[x] for x in DS_ORDER])
    axes[0].set_ylim(len(DS_ORDER) - 0.5, -0.5)
    for a in axes:
        a.tick_params(axis="y", length=0, pad=5)
    panel(axes[0], "a", "In milliseconds")
    panel(axes[1], "b", "As a fraction")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=3, fontsize=6.2, handletextpad=0.2, columnspacing=1.2)
    save(fig, "fig6_sizes")
    B = int(d.B.max())
    neg = d.xs("hier_planned", level="estimator").p_beta_neg > 0.95
    caption("fig6_sizes",
            "The data do not pin down the size of the offline gain (exploratory). Three estimates of the gain over a 60 s rest "
            "in each data set, from models that differ in whether reactive inhibition (RI) and warm-up may speed people up. "
            "Circles: the pooled fits behind the calibrated tests, in which they can only slow each person (interval: 5th to "
            f"95th percentile over {B} resamples of the participants). Squares: the hierarchical model in which RI and "
            "warm-up can only slow each person (median and 90% credible interval; Table S8). Diamonds: the hierarchical model as "
            "planned, in which the average RI term came out with the wrong sign in "
            f"{int(neg.sum())} of {len(neg)} data sets. (a) In milliseconds, on a "
            "log axis. (b) As a fraction of the skill gap still to be learned.", dict(estimates=nums))


if __name__ == "__main__":
    main()
