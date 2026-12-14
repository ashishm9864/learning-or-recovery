"""Figure 4 of the paper: design. (a) Calibrated power against N for a 50 ms offline gain (two-timescale truth); (b) N needed
for 80% power for 25, 50 and 100 ms; (c) the recommended schedule; (d) profile likelihood of G60 by design, with the textbook
and the calibrated cut-off.

Reads results/power_full_error.csv (first simulations and validation), review_power.csv, review_n80.csv, review_design.json and
review_profiles.csv (plan 10, B), task3_selected.json and task3_summary.json.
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
DCOL = {"D1": "#7a7a7a", "D1b": BLUE, "D1L": "#3d3d3d", "D2": GREEN, "D3": SKY, "D4": ORANGE, "D5": PINK, REC: VERM}
DSTY = {"D1": (0, (4, 2)), "D1b": (0, (5, 1.5, 1, 1.5)), "D1L": (0, (1, 1.2)), "D2": (0, (1.5, 1.2)), "D3": (0, (3, 1, 1, 1, 1, 1)),
        "D4": "-", "D5": (0, (7, 2)), REC: "-"}
DMK = {"D1": "o", "D1b": "s", "D1L": "X", "D2": "^", "D3": "v", "D4": "D", "D5": "P", REC: "*"}
DLAB = {"D1": "D1: 10 s rests", "D1b": "D1b: 10 s rests, total rest as D4", "D1L": "D1L: 10 s rests, long session",
        "D2": "D2: 10/30 s + 300 s test", "D3": "D3: 5–90 s + 300 s test", "D4": "D4: optimised, 1-timescale RI",
        "D5": "D5: optimised, alternative", REC: "Recommended"}
SHOW = ("D1", "D1b", "D1L", "D2", "D3", "D4", "D5")


def power_table() -> tuple[pd.DataFrame, str]:
    """One power per design, effect and N: the plan 10 simulations where they exist, then the validation, then the first ones."""
    rec = json.loads((RESULTS / "task3_summary.json").read_text())["validation"]["recommended"]
    o = pd.read_csv(RESULTS / "power_full_error.csv").query("family == 'T2' and source != 'audit'")
    o = o.assign(rank=o.source.map({"validation": 1, "first": 2}), design=o.design.replace({rec: REC}))
    o = o[~((o.source == "validation") & (o.design != REC))]            # reference designs: one source of old values
    parts = [o]
    f = RESULTS / "review_power.csv"
    if f.exists():
        r = pd.read_csv(f)
        parts.append(r[(r.part == "prec") & (r.family == "T2") & (r.analysis == "standard")].assign(rank=0))
    d = pd.concat(parts, ignore_index=True)
    d = d[d.design.isin([*SHOW, REC])].sort_values("rank").drop_duplicates(["design", "effect_ms", "N"])
    return d.sort_values(["design", "effect_ms", "N"]).rename(columns={"power": "power_RI2", "se": "power_RI2_se"}), rec


def n80(P: pd.DataFrame, d: str, e: float) -> tuple[float, float, float]:
    f = RESULTS / "review_n80.csv"
    if f.exists():
        t = pd.read_csv(f)
        t = t[(t.part == "prec") & (t.design == d) & (t.family == "T2") & (t.effect_ms == e) & (t.analysis == "standard")]
        if len(t):
            return tuple(float(x) for x in t.iloc[0][["n80", "lo", "hi"]])
    g = P[(P.design == d) & (P.effect_ms == e)]
    return (n_for_power(g, "power_RI2") if len(g) else np.nan, np.nan, np.nan)


def main() -> None:
    from .. import simulate2 as S2
    P, rec_name = power_table()
    sel = json.loads((RESULTS / "task3_selected.json").read_text())
    rec_design = sel[rec_name]["design"]
    ybar = S2.calibration()["median_y_s"]
    sess = {d: (D.session_s(sel[d]["design"], ybar) if d in sel else S2.session_length(d)) / 60 for d in SHOW}
    sess[REC] = D.session_s(rec_design, ybar) / 60
    lab = {d: f"{DLAB[d]}; {sess[d]:.0f} min" for d in DLAB}
    fig = plt.figure(figsize=(W2, 5.3))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.15, 1], hspace=0.5, wspace=0.42)
    order = list(SHOW) + [REC]

    # a: power vs N at 50 ms
    ax = fig.add_subplot(gs[0, 0])
    for d in order:
        g = P[(P.design == d) & (P.effect_ms == 50)].sort_values("N")
        if not len(g):
            continue
        ax.fill_between(g.N, 100 * (g.power_RI2 - 2 * g.power_RI2_se), 100 * (g.power_RI2 + 2 * g.power_RI2_se),
                        color=DCOL[d], alpha=0.12, lw=0)
        ax.plot(g.N, 100 * g.power_RI2, color=DCOL[d], ls=DSTY[d], lw=2.0 if d == REC else 1.1, marker=DMK[d],
                ms=6 if d == REC else 3.2, mec="white", mew=0.4, zorder=4 if d == REC else 3)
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
    off = {25.0: -0.24, 50.0: 0.0, 100.0: 0.24}
    N80 = {}
    for i, d in enumerate(order):
        for e in effs:
            n, lo, hi = n80(P, d, e)
            N80[(d, e)] = n
            mk, fc = emk[e]
            x = n if np.isfinite(n) else 400
            if np.isfinite(lo) and np.isfinite(n):
                ax.plot([lo, min(hi, 330)], [i + off[e]] * 2, color=DCOL[d], lw=1.0, zorder=2)
            ax.plot(x, i + off[e], mk, color=DCOL[d], mfc=fc or DCOL[d], mec=DCOL[d], ms=4.0, mew=0.9, zorder=3,
                    alpha=1 if np.isfinite(n) else 0.55)
            if not np.isfinite(n):
                ax.annotate("", (530, i + off[e]), (430, i + off[e]), arrowprops=dict(arrowstyle="->", color=DCOL[d], lw=0.7))
    ax.set_xscale("log", base=2)
    ax.set_xticks([10, 20, 40, 80, 160, 320], ["10", "20", "40", "80", "160", "320"])
    ax.set_xlim(9, 560)
    ax.axvspan(330, 560, color=LIGHT, alpha=0.25, lw=0)
    ax.text(430, -0.95, "not reached", fontsize=5.4, color=MUTED, ha="center", va="top")
    ax.set_yticks(range(len(order)), [d if d != REC else "Recommended" for d in order])
    ax.set_ylim(len(order) - 0.4, -1.0)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_xlabel("N for 80% calibrated power")
    ax.legend(handles=[Line2D([], [], ls="none", marker=emk[e][0], mfc=emk[e][1] or INK, mec=INK, color=INK, ms=4,
                              label=f"{e:.0f} ms gain") for e in effs], loc="upper left", fontsize=5.8, ncol=1,
              handletextpad=0.1, bbox_to_anchor=(0.0, 1.0))
    panel(ax, "b", "Sample size needed")

    # c: recommended schedule
    ax = fig.add_subplot(gs[1, 0])
    for k, arm in enumerate(rec_design["arms"]):
        t, y = 0.0, len(rec_design["arms"]) - 1 - k
        for j, L in enumerate(arm["lens"]):
            w = L * ybar / 60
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
    nb, L0 = len(rec_design["arms"][0]["lens"]), rec_design["arms"][0]["lens"][0]
    panel(ax, "c", f"Recommended: {nb} blocks of {L0} sequences, {len(rec_design['arms'])} arms")

    # d: profile likelihood of G60, with the textbook and the calibrated cut-off
    ax = fig.add_subplot(gs[1, 1])
    Q = pd.read_csv(RESULTS / "review_profiles.csv")
    Q = Q[Q.true_G60 > 0]
    J = {r["design"]: r for r in json.loads((RESULTS / "review_design.json").read_text())["profiles"] if r["true_G60"] > 0}
    true_g60 = float(Q.true_G60.iloc[0])
    g = lambda v: np.log10(1 + np.asarray(v, float))                 # the curves span 0 to 200: log(1 + LR) axis
    for d in ("D1", "D2", "D4", "D5", REC):
        x = Q[Q.design == d].sort_values("G60")
        if not len(x):
            continue
        if d in ("D1", REC):                                       # bands for two designs only, to keep the panel readable
            ax.fill_between(x.G60, g(x.q25), g(x.q75), color=DCOL[d], alpha=0.14, lw=0)
        ax.plot(x.G60, g(x["median"]), color=DCOL[d], ls=DSTY[d], marker=DMK[d], ms=5 if d == REC else 2.8, mec="white", mew=0.3,
                lw=1.8 if d == REC else 1.1, markevery=2)
    cut = J[REC]["cutoff_95"] if REC in J else np.nan
    ax.axhline(g(3.84), color=MUTED, lw=0.7, ls=(0, (2, 2)))
    ax.text(0.985, g(3.84) - 0.01, "3.84", fontsize=5.8, color=MUTED, ha="left", va="top", clip_on=False)
    if np.isfinite(cut):
        ax.axhline(g(cut), color=VERM, lw=0.8, ls=(0, (5, 2)))
        ax.text(0.985, g(cut) + 0.01, f"{cut:.1f}", fontsize=5.8, color=INK, ha="left", va="bottom", clip_on=False)
    ax.axvline(true_g60, color=INK, lw=0.6)
    ax.text(true_g60 + 0.01, 0.98, "true G60", transform=ax.get_xaxis_transform(), fontsize=5.8, va="top")
    ax.set_xlim(0, 0.97)
    tk = [0, 1, 3, 10, 30, 100, 300]
    ax.set_yticks([float(g(t)) for t in tk], [str(t) for t in tk])
    ax.set_ylim(0, float(g(320)))
    ax.set_xlabel("G60 (share of the skill gap closed by a 60 s rest)")
    ax.set_ylabel("Profile likelihood ratio (log axis)")
    panel(ax, "d", "Which G60 values can be ruled out? (N = 40)")

    fig.legend(handles=[Line2D([], [], color=DCOL[d], ls=DSTY[d], marker=DMK[d], ms=5 if d == REC else 3.2,
                               lw=2.0 if d == REC else 1.1, label=lab[d]) for d in order],
               loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=6, columnspacing=1.2)
    save(fig, "fig3_design")

    f = lambda v: "not reached" if not np.isfinite(v) else f"{v:.0f}"
    n50, n100 = n80(P, REC, 50.0), n80(P, REC, 100.0)
    iv = lambda t: f"{f(t[0])}" + (f" [{f(t[1])}, {f(t[2])}]" if np.isfinite(t[1]) else "")
    share = lambda k: ", ".join(f"{'recommended' if d == REC else d} {100 * J[d][k]:.0f}%" for d in ("D1", "D2", "D4", "D5", REC) if d in J)
    caption("fig3_design",
            "Design. (a) Calibrated power to detect a 50 ms offline gain over a 60 s rest (likelihood-ratio test of Hyb·RI2 against "
            "On·RI2, threshold from simulated studies without offline learning) against the number of participants. D1 to D5 have 120 "
            "sequences per session, D1L and the recommended design about 200, so the fair comparison at equal length is with D1L. Truth: "
            "online learning, two-timescale RI (τr = 50 s and 180 s), restart terms, offline learning with τc = 30 s, realistic spread "
            "between people and AR(1) noise. Bands: ± 2 standard errors, including the error of the threshold. Session lengths in the "
            f"legend assume {ybar:.2f} s per sequence, the 2024 median. (b) N needed for 80% power, interpolated in log N, for gains of "
            "25, 50 and 100 ms (lines: bootstrap 95% interval); arrows: not reached at the largest N run (320, or 160 for the recommended "
            f"design). Recommended design: {iv(n50)} for 50 ms and {iv(n100)} for 100 ms. (c) The recommended schedule: blocks of "
            "practice (orange-red) and rests (grey band for rests of 60 s or more; rests "
            f"{{{', '.join(f'{r:g}' for r in rests)}}} s) in each of the four counterbalanced arms (a Latin square). (d) Profile likelihood "
            f"ratio of G60 in simulated studies (N = 40, true G60 = {true_g60:.2f}, two-timescale truth and analysis; lines: median over "
            "200 studies; bands, for D1 and the recommended design: interquartile range). A value of G60 is ruled out where the curve is "
            f"above the cut-off (dotted line: the textbook value; dashed line: calibrated for the recommended design). The textbook cut-off of 3.84 does not give 95% intervals here: they contained the truth in {share('coverage_at_3_84')} "
            f"of studies. For the recommended design the cut-off that gives 95% is {cut:.1f}.",
            dict(n80={f"{d}_{e:.0f}ms": (None if not np.isfinite(v) else v) for (d, e), v in N80.items()}, recommended=rec_name,
                 coverage={d: r["coverage_at_3_84"] for d, r in J.items()}, cutoff={d: r["cutoff_95"] for d, r in J.items()}, session_min=sess))


if __name__ == "__main__":
    main()
