"""Figure 3: design. (a) Calibrated power against N for a 50 ms offline gain (two-timescale truth); (b) N needed for 80%
power for 25, 50 and 100 ms; (c) the recommended schedule; (d) profile likelihood of G60 by design.

Reads results/task2_sample_size.csv (Task 2, part ss), task3_validation_power.csv and task3_summary.json (Task 3),
task3_selected.json, task2_raw/prof.csv.gz and task2_profiles.csv.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

from .. import design3 as D
from ..config import RESULTS
from ..task2_report import n_for_power
from .style import BLUE, GREEN, INK, LIGHT, MUTED, ORANGE, PINK, SKY, VERM, W2, caption, panel, save

REC = "REC"
DCOL = {"D1": "#7a7a7a", "D1b": BLUE, "D2": GREEN, "D3": SKY, "D4": ORANGE, "D5": PINK, REC: VERM}
DSTY = {"D1": (0, (4, 2)), "D1b": (0, (5, 1.5, 1, 1.5)), "D2": (0, (1.5, 1.2)), "D3": (0, (3, 1, 1, 1, 1, 1)),
        "D4": "-", "D5": (0, (7, 2)), REC: "-"}
DMK = {"D1": "o", "D1b": "s", "D2": "^", "D3": "v", "D4": "D", "D5": "P", REC: "*"}
DLAB = {"D1": "D1: 10 s rests", "D1b": "D1b: 27 s rests (same total as D4)", "D2": "D2: 10/30 s + 300 s test",
        "D3": "D3: 5–90 s + 300 s test", "D4": "D4: optimised (1-timescale RI)", "D5": "D5: optimised (alternative)",
        REC: "Recommended (Task 3)"}
SHOW = ("D1", "D1b", "D2", "D3", "D4", "D5")


def power_curves() -> tuple[pd.DataFrame, str]:
    ss = pd.read_csv(RESULTS / "task2_sample_size.csv")
    ss = ss[(ss.ri_true == "RI2") & ss.design.isin(SHOW)][["design", "N", "effect_ms", "power_RI2", "power_RI2_se"]]
    rec = json.loads((RESULTS / "task3_summary.json").read_text())["validation"]["recommended"]
    v = pd.read_csv(RESULTS / "task3_validation_power.csv")
    v = v[(v.design == rec) & (v.family == "T2")][["N", "effect_ms", "power_RI2", "power_RI2_se"]].assign(design=REC)
    return pd.concat([ss, v], ignore_index=True), rec


def main() -> None:
    from .. import simulate2 as S2
    P, rec_name = power_curves()
    sel = json.loads((RESULTS / "task3_selected.json").read_text())
    rec_design = sel[rec_name]["design"]
    ybar = S2.calibration()["median_y_s"]
    sess = {d: S2.session_length(d) / 60 for d in SHOW}
    sess[REC] = D.session_s(rec_design, ybar) / 60
    lab = {d: f"{DLAB[d]}; {sess[d]:.0f} min" for d in DLAB}
    fig = plt.figure(figsize=(W2, 5.3))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.15, 1], hspace=0.62, wspace=0.42)

    # a: power vs N at 50 ms
    ax = fig.add_subplot(gs[0, 0])
    order = list(SHOW) + [REC]
    for d in order:
        g = P[(P.design == d) & (P.effect_ms == 50)].sort_values("N")
        if not len(g):
            continue
        ax.fill_between(g.N, 100 * (g.power_RI2 - 2 * g.power_RI2_se), 100 * (g.power_RI2 + 2 * g.power_RI2_se),
                        color=DCOL[d], alpha=0.12, lw=0)
        ax.plot(g.N, 100 * g.power_RI2, color=DCOL[d], ls=DSTY[d], lw=2.0 if d == REC else 1.1, marker=DMK[d],
                ms=6 if d == REC else 3.2, mec="white", mew=0.4, label=lab[d], zorder=4 if d == REC else 3)
    ax.axhline(80, color=MUTED, lw=0.6, ls=(0, (2, 2)))
    ax.text(10.5, 81.5, "80%", fontsize=6, color=MUTED)
    ax.set_xscale("log", base=2)
    ax.set_xticks([10, 20, 40, 80, 160, 320], ["10", "20", "40", "80", "160", "320"])
    ax.set_xlim(9, 350)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Participants (N)")
    ax.set_ylabel("Calibrated power (%)")
    panel(ax, "a", "Detecting a 50 ms offline gain")

    # b: N80 by design and effect size
    ax = fig.add_subplot(gs[0, 1])
    effs = (25.0, 50.0, 100.0)
    emk = {25.0: ("o", "white"), 50.0: ("o", None), 100.0: ("D", None)}
    off = {25.0: -0.22, 50.0: 0.0, 100.0: 0.22}
    n80 = {}
    for i, d in enumerate(order):
        for e in effs:
            g = P[(P.design == d) & (P.effect_ms == e)]
            n = n_for_power(g, "power_RI2") if len(g) else np.nan
            n80[(d, e)] = n
            mk, fc = emk[e]
            x = n if np.isfinite(n) else 400
            ax.plot(x, i + off[e], mk, color=DCOL[d], mfc=fc or DCOL[d], mec=DCOL[d], ms=4.0, mew=0.9, zorder=3,
                    alpha=1 if np.isfinite(n) else 0.55)
            if not np.isfinite(n):
                ax.annotate("", (530, i + off[e]), (430, i + off[e]), arrowprops=dict(arrowstyle="->", color=DCOL[d], lw=0.7))
    ax.set_xscale("log", base=2)
    ax.set_xticks([10, 20, 40, 80, 160, 320], ["10", "20", "40", "80", "160", "320"])
    ax.set_xlim(9, 560)
    ax.axvspan(330, 560, color=LIGHT, alpha=0.25, lw=0)
    ax.text(440, -0.75, "not\nreached", fontsize=5.6, color=MUTED, ha="center", va="bottom")
    ax.set_yticks(range(len(order)), [DLAB[d].split(":")[0] if d != REC else "Recommended" for d in order])
    ax.set_ylim(len(order) - 0.4, -1.0)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_xlabel("N for 80% calibrated power")
    ax.legend(handles=[Line2D([], [], ls="none", marker=emk[e][0], mfc=emk[e][1] or INK, mec=INK, color=INK, ms=4,
                              label=f"{e:.0f} ms gain") for e in effs], loc="upper left", fontsize=5.8, ncol=1,
              handletextpad=0.1, bbox_to_anchor=(0.0, 1.0), title="effect", title_fontsize=5.8)
    panel(ax, "b", "Sample size needed")

    # c: recommended schedule
    ax = fig.add_subplot(gs[1, 0])
    seq_s = ybar
    for k, arm in enumerate(rec_design["arms"]):
        t = 0.0
        y = len(rec_design["arms"]) - 1 - k
        for j, L in enumerate(arm["lens"]):
            w = L * seq_s / 60
            ax.add_patch(plt.Rectangle((t, y - 0.32), w, 0.64, color=VERM, lw=0))
            t += w
            if j < len(arm["rests"]):
                r = arm["rests"][j]
                if r >= 60:
                    ax.add_patch(plt.Rectangle((t, y - 0.32), r / 60, 0.64, color=LIGHT, alpha=0.35, lw=0))
                t += r / 60
    ax.set_yticks(range(len(rec_design["arms"])), [f"arm {len(rec_design['arms']) - y}" for y in range(len(rec_design["arms"]))])
    ax.set_ylim(-0.7, len(rec_design["arms"]) - 0.3)
    ax.set_xlim(0, None)
    ax.autoscale(axis="x")
    ax.set_xlabel("Time in session (min)")
    ax.tick_params(axis="y", length=0)
    rests = sorted(set(rec_design["arms"][0]["rests"]))
    nb = len(rec_design["arms"][0]["lens"])
    L0 = rec_design["arms"][0]["lens"][0]
    panel(ax, "c", f"Recommended: {nb} blocks of {L0} sequences, {len(rec_design['arms'])} arms")

    # d: profile likelihood of G60 (kappa = 0.15 truth, matching analysis)
    ax = fig.add_subplot(gs[1, 1])
    PR = pd.read_csv(RESULTS / "task2_raw" / "prof.csv.gz")
    PT = pd.read_csv(RESULTS / "task2_profiles.csv")
    cols = [c for c in PR.columns if c.startswith("plr_")]
    G = np.array([float(c[4:]) for c in cols])
    true_g60 = 0.15 * (1 - np.exp(-60 / 30))
    bnd = {}
    for d in ("D1", "D2", "D4", "D5"):
        x = PR[(PR.design == d) & (PR.kappa == 0.15) & (PR.ri_true == "RI2")][cols].values
        if not len(x):
            continue
        med, lo, hi = np.median(x, 0), np.quantile(x, 0.25, 0), np.quantile(x, 0.75, 0)
        ax.fill_between(G, lo, hi, color=DCOL[d], alpha=0.12, lw=0)
        ax.plot(G, med, color=DCOL[d], ls=DSTY[d], marker=DMK[d], ms=2.8, mec="white", mew=0.3, lw=1.1, label=d)
        r = PT[(PT.design == d) & (PT.kappa == 0.15) & (PT.ri_true == "RI2")]
        bnd[d] = float(r.bounded_above.iloc[0]) if len(r) else np.nan
    ax.axhline(3.84, color=MUTED, lw=0.6, ls=(0, (2, 2)))
    ax.text(0.30, 4.3, "95% cut-off (3.84)", fontsize=5.8, color=MUTED, ha="left")
    ax.axvline(true_g60, color=INK, lw=0.6)
    ax.text(true_g60 + 0.01, 0.97, "true G60", transform=ax.get_xaxis_transform(), fontsize=5.8, va="top")
    ax.set_xlim(0, 0.97)
    ax.set_ylim(0, None)
    ax.set_xlabel("G60 (share of the skill gap closed by a 60 s rest)")
    ax.set_ylabel("Profile likelihood ratio")
    ax.legend(handles=[Line2D([], [], color=DCOL[d], ls=DSTY[d], marker=DMK[d], ms=2.8, lw=1.1,
                              label=f"{d}: {100 * bnd[d]:.0f}% of intervals bounded") for d in bnd],
              loc="upper left", bbox_to_anchor=(0.2, 0.93), fontsize=5.8, handlelength=2.6)
    panel(ax, "d", "Which G60 values can be ruled out? (N = 40)")

    fig.legend(handles=[Line2D([], [], color=DCOL[d], ls=DSTY[d], marker=DMK[d], ms=5 if d == REC else 3.2,
                               lw=2.0 if d == REC else 1.1, label=lab[d]) for d in order],
               loc="upper center", bbox_to_anchor=(0.5, 1.035), ncol=4, fontsize=6, columnspacing=1.2)
    save(fig, "fig3_design")

    s = json.loads((RESULTS / "task3_summary.json").read_text())["validation"]
    f = lambda v: "not reached by 320" if not np.isfinite(v) else f"{v:.0f}"
    caption("fig3_design",
            "Design. (a) Calibrated power to detect a 50 ms offline gain over a 60 s rest (likelihood-ratio test of "
            "Hyb·RI2 against On·RI2, threshold from matched simulated null studies) against the number of participants, for "
            "the fixed and optimised designs of Task 2 and the design recommended in Task 3. Truth: online learning, "
            "two-timescale RI (τr = 50 s and 180 s), restart terms, offline learning with τc = 30 s, realistic between-person "
            "spread and AR(1) noise. Bands: ± 2 Monte Carlo SE. Session lengths (legend; 1.23 s per sequence, the 2024 "
            "median) differ: the Task 2 designs have 120 sequences, the recommended design 200 sequences in about "
            f"{sess[REC]:.0f} min, so panel a does not compare designs at equal length. (b) N needed for 80% power, interpolated in log N, for gains "
            "of 25, 50 and 100 ms; arrows: not reached by the largest N run (320 for Task 2 designs, 160 for the recommended "
            "design). "
            f"Recommended design: N80 = {f(n80[(REC, 50.0)])} for 50 ms and {f(n80[(REC, 100.0)])} for 100 ms; "
            + (f"D1: 80% not reached by N = 320 for either gain. " if not (np.isfinite(n80[('D1', 50.0)]) or np.isfinite(n80[('D1', 100.0)]))
               else f"D1: N80 = {f(n80[('D1', 50.0)])} for 50 ms and {f(n80[('D1', 100.0)])} for 100 ms. ")
            + "(c) The recommended schedule: blocks of practice (red) and rests (grey band for rests of 60 s or more; rests "
            f"{{{', '.join(f'{r:g}' for r in rests)}}} s) in each of the four counterbalanced arms (a Latin square). (d) Profile likelihood ratio of G60 in simulated "
            "studies (N = 40, true G60 = 0.13, two-timescale truth and analysis; line: median over 200 studies; band: "
            "interquartile range). A G60 value is ruled out where the curve exceeds 3.84. Legend: share of studies whose "
            "95% interval for G60 has an upper end below 0.95.",
            dict(n80={f"{d}_{e:.0f}ms": (None if not np.isfinite(v) else v) for (d, e), v in n80.items()},
                 recommended=rec_name, bounded_above=bnd, session_min=sess))


if __name__ == "__main__":
    main()
