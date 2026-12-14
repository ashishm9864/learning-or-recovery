"""Supplementary Figure S7 (Figure 6 until plan 09): per-data-set estimates of the offline gain from the planned
hierarchical fits (Task 4), with the heterogeneity between data sets (plan 04 addendum 12, exploratory).

a: G60 as a fraction of the remaining skill gap (the scale on which data sets are compared), with tau and I^2.
b: G60 in ms at each data set's own speed scale. c: G10 in ms.

Reads results/task4_posteriors.csv, results/task4_heterogeneity.csv and results/task4_summary.json
(written by src/task4_report.py). The combined common-effect bound is not shown (author's decision, 10 Dec 2026):
the data sets disagree, so one common bound would mislead.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from ...config import RESULTS
from ..style import DS_ORDER, DSL, INK, LIGHT, MUTED, ORANGE, VERM, W2, caption, panel, save

PRIMARY, SECONDARY = "Hyb_RI2_R1", "Hyb_RI1_R1"
# Design features, from the source papers and the authors' scripts (text, not results). Block type was also checked in the
# data: G&R 2024 blocks hold a constant number of sequences; the others vary (time-limited).
FEATURES = {
    "gupta_rickard_2024": "blocks of 5 or 15 sequences\n10 or 30 s rests",
    "gupta_rickard_2022": "10 or 30 s blocks\n10 or 30 s rests",
    "das_2025_exp1": "10 s blocks, 3 s countdown\n10 s rests; lab",
    "das_2025_exp2": "10 s blocks, 3 s countdown\n10 s rests; online",
    "openneuro_ds006502": "10 s blocks\n10 s rests; lab (MEG)",
}


def _row(ax, i, lo, med, hi, col, primary, xmax, clipped, tag):
    off = -0.13 if primary else 0.13
    ax.plot([lo, min(hi, xmax)], [i + off, i + off], color=col, lw=1.3 if primary else 0.9, solid_capstyle="butt")
    ax.plot(med, i + off, "o" if primary else "s", color=col, ms=4 if primary else 3.4, mec="white" if primary else col,
            mew=0.4 if primary else 0.9, mfc=col if primary else "white", zorder=3)
    if hi > xmax:
        clipped.append(tag)
        ax.annotate("", (xmax * 1.04, i + off), (xmax * 0.97, i + off), arrowprops=dict(arrowstyle="->", color=col, lw=0.9))


def main() -> None:
    P = pd.read_csv(RESULTS / "task4_posteriors.csv")
    Hf = RESULTS / "task4_heterogeneity.csv"
    Hd = pd.read_csv(Hf) if Hf.exists() else pd.DataFrame(columns=["dataset"])
    S = json.loads((RESULTS / "task4_summary.json").read_text())
    het = S.get("heterogeneity", {})
    fig, axes = plt.subplots(1, 3, figsize=(W2, 3.3), sharey=True, gridspec_kw=dict(wspace=0.10, width_ratios=[1, 1.15, 1.15]))
    out, clipped = {}, []
    # a: fraction of the remaining gap, primary model only (the scale of the heterogeneity statistics)
    ax = axes[0]
    for i, ds in enumerate(DS_ORDER):
        r = Hd[Hd.dataset == DSL[ds]]
        if not len(r):
            continue
        r = r.iloc[0]
        _row(ax, i, r.G60_q05, r.G60_median, r.G60_q95, VERM, True, 1.0, clipped, f"{DSL[ds]} G60")
        out[f"{ds}_G60_fraction"] = dict(median=float(r.G60_median), q05=float(r.G60_q05), q95=float(r.G60_q95))
    if "tau_median" in het:
        ax.text(0.98, 0.02, f"τ = {het['tau_median']:.2f} [{het['tau_q05']:.2f}, {het['tau_q95']:.2f}]\n"
                f"I² = {100 * het['I2']:.0f}%" + "".join(
                    f"\nwithout {r['dropped']}: {100 * r['I2']:.0f}%" for r in het.get("leave_one_out", [])
                    if r["dropped"] == "Das Exp. 2"),
                transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color=INK, linespacing=1.3)
    ax.axvline(0, color=MUTED, lw=0.7, zorder=0)
    ax.set_xlim(-0.03, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("G60: fraction of the remaining gap")
    panel(ax, "a", "60 s rest, fraction")
    # b, c: ms at each data set's own scale, primary and secondary models
    for ax, gain, letter in ((axes[1], "G60", "b"), (axes[2], "G10", "c")):
        hi_all = P[P.model.isin([PRIMARY, SECONDARY])][f"{gain}_ms_q95"].dropna()
        xmax = float(min(400.0, max(160.0, np.ceil(hi_all.max() / 50) * 50))) if len(hi_all) else 400.0
        for e in (25, 50, 100):
            ax.axvline(e, color=LIGHT, lw=0.7, ls=(0, (2, 2)), zorder=0)
        ax.axvline(0, color=MUTED, lw=0.7, zorder=0)
        for i, ds in enumerate(DS_ORDER):
            for m, col in ((PRIMARY, VERM), (SECONDARY, ORANGE)):
                r = P[(P.dataset == DSL[ds]) & (P.model == m)]
                if not len(r) or not np.isfinite(r[f"{gain}_ms_q95"].iloc[0]):
                    continue
                r = r.iloc[0]
                _row(ax, i, r[f"{gain}_ms_q05"], r[f"{gain}_ms_median"], r[f"{gain}_ms_q95"], col, m == PRIMARY, xmax,
                     clipped, f"{DSL[ds]} {gain}")
                if m == PRIMARY:
                    out[f"{ds}_{gain}_ms"] = dict(median=float(r[f"{gain}_ms_median"]), q05=float(r[f"{gain}_ms_q05"]),
                                                  q95=float(r[f"{gain}_ms_q95"]))
        ax.set_xlim(-0.04 * xmax, xmax * 1.06)
        ax.set_xticks([t for t in (0, 100, 200, 300, 400) if t <= xmax])
        ax.set_xlabel(f"{gain}: gain over a {gain[1:]} s rest (ms)")
        panel(ax, letter, f"{gain[1:]} s rest, ms")
    axes[0].set_yticks(range(len(DS_ORDER)), [f"{DSL[d]}\n{FEATURES[d]}" for d in DS_ORDER], fontsize=6)
    axes[0].set_ylim(len(DS_ORDER) - 0.4, -0.6)
    for a in axes:
        a.tick_params(axis="y", length=0, pad=4)
    for t in axes[0].get_yticklabels():
        t.set_linespacing(1.25)
    fig.legend(handles=[Line2D([], [], color=VERM, marker="o", ms=4, lw=1.3, label="two-timescale RI (primary)"),
                        Line2D([], [], color=ORANGE, marker="s", mfc="white", mec=ORANGE, mew=0.9, ms=3.4, lw=0.9,
                               label="one-timescale RI")],
               loc="upper center", bbox_to_anchor=(0.6, 1.04), ncol=2, fontsize=6, handletextpad=0.3, columnspacing=1.2)
    save(fig, "figS7_hier_sizes", supp=True)

    lap = sorted({r.dataset for r in P.itertuples() if r.model == PRIMARY and str(r.used).startswith("Laplace")})
    w2 = next((r for r in het.get("leave_one_out", []) if r["dropped"] == "Das Exp. 2"), None)
    caption("figS7_hier_sizes",
            "The offline gain in the planned hierarchical fits. Read with caution: in these fits RI and warm-up could speed "
            "people up, so the gain is not what is left after recovery (see text and Fig. 6 of the main text). Posterior median "
            "(dot) and 90% credible interval (line) of the gain after the first block, for each data set. (a) G60, the gain over a 60 s rest, as a fraction of the skill gap still to be learned (two-timescale "
            "RI). (b) G60 in ms, and (c) G10, the gain over a 10 s rest, in ms, at each data set's own speed scale "
            "(two-timescale RI: primary; one-timescale RI: secondary). Row labels give each experiment's block type, "
            "rests, countdown and setting (G&R did not state the setting)."
            + (f" Arrows: interval beyond the axis ({', '.join(clipped)})." if clipped else "")
            + (f" Between-data-set SD of G60 on the fraction scale: τ = {het['tau_median']:.2f} [{het['tau_q05']:.2f}, "
               f"{het['tau_q95']:.2f}]; I² = {100 * het['I2']:.0f}% (normal approximation, descriptive)" if "I2" in het else "")
            + (f"; without Das Exp. 2, I² = {100 * w2['I2']:.0f}%." if w2 else ".")
            + (f" In ms the medians range from {het['ms_min']:.0f} to {het['ms_max']:.0f} ms, partly because a slower data set "
               "turns the same fraction into more ms." if "ms_min" in het else "")
            + (f" Two-timescale fits for {' and '.join(lap)} use the planned Laplace fallback (Table S3)." if lap else "")
            + " Heterogeneity statistics are exploratory. Dashed lines: 25, 50 and 100 ms.",
            dict(estimates=out, laplace=lap, heterogeneity={k: v for k, v in het.items() if k != "leave_one_out"},
                 without_das_exp2=w2))


if __name__ == "__main__":
    main()
