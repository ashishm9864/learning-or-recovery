"""Supplementary Figure S4: Task 3 validation of the selected designs. (a, b) Calibrated power against N for a 50 ms gain
under the two truth families; (c) the Fisher-information prediction of N80 against the validated N80.
Reads results/task3_validation_power.csv, task3_selected.json, task3_library.csv, task3_refined.json."""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from ..config import RESULTS
from ..task2_report import n_for_power
from .style import BLUE, GREEN, INK, MUTED, ORANGE, PINK, SKY, VERM, W2, caption, panel, save

COL = {"D1": "#7a7a7a", "D1L": BLUE, "D4": ORANGE}
MK = {"D1": "o", "D1L": "s", "D4": "D"}
CAND = [VERM, GREEN, SKY, PINK]
CMK = ["*", "^", "v", "P"]
FAM = {"T2": "truth T2 (Task 2 two-timescale world)", "W": "truth W (fitted 2024 world)"}


def short(name: str) -> str:
    n = name.replace("refined<", "refined ").replace(">", "").replace("|", ", ")
    return n.replace("latin4", "Latin square").replace("crossover", "crossover").replace("menu", "menu of rests")


def main() -> None:
    V = pd.read_csv(RESULTS / "task3_validation_power.csv")
    sel = json.loads((RESULTS / "task3_selected.json").read_text())
    rec = json.loads((RESULTS / "task3_summary.json").read_text())["validation"]["recommended"]
    lib = pd.read_csv(RESULTS / "task3_library.csv").set_index("name")
    ref = json.loads((RESULTS / "task3_refined.json").read_text())
    names = [rec] + [n for n in sel if n != rec and n not in COL] + [n for n in sel if n in COL]
    col, mk = {}, {}
    k = 0
    for n in names:
        if n in COL:
            col[n], mk[n] = COL[n], MK[n]
        else:
            col[n], mk[n] = CAND[k], CMK[k]
            k += 1
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.9), gridspec_kw=dict(wspace=0.38, width_ratios=[1, 1, 1.05]))
    n80 = {}
    for ax, fam, letter in ((axes[0], "T2", "a"), (axes[1], "W", "b")):
        for n in names:
            g = V[(V.design == n) & (V.family == fam) & (V.effect_ms == 50)].sort_values("N")
            if not len(g):
                continue
            ax.fill_between(g.N, 100 * (g.power_RI2 - 2 * g.power_RI2_se), 100 * (g.power_RI2 + 2 * g.power_RI2_se),
                            color=col[n], alpha=0.12, lw=0)
            ax.plot(g.N, 100 * g.power_RI2, color=col[n], marker=mk[n], ms=5 if n == rec else 3.2, mec="white", mew=0.3,
                    lw=1.8 if n == rec else 1.0)
            n80[(n, fam)] = n_for_power(g, "power_RI2")
        ax.axhline(80, color=MUTED, lw=0.6, ls=(0, (2, 2)))
        ax.set_xscale("log", base=2)
        ax.set_xticks([20, 40, 80, 160], ["20", "40", "80", "160"])
        ax.set_ylim(0, 100)
        ax.set_xlabel("Participants (N)")
        ax.set_ylabel("Calibrated power (%), 50 ms" if fam == "T2" else "")
        panel(ax, letter, FAM[fam].split(" (")[0])
    ax = axes[2]
    fim = {}
    for n in names:
        key = n.replace("refined<", "").replace(">", "")
        if n.startswith("refined<") and key in ref:
            fim[n] = float(ref[key]["n80_worst"])
        elif n in lib.index:
            fim[n] = float(lib.loc[n, "n80_worst"])
    xs = []
    for n in names:
        if (n, "T2") not in n80:          # not validated (yet): nothing to compare
            continue
        v = n80[(n, "T2")]
        f = fim.get(n, np.nan)
        if not np.isfinite(f):
            continue
        x = min(f, 1e4)
        y = v if np.isfinite(v) else 400
        ax.plot(x, y, mk[n], color=col[n], ms=6 if n == rec else 4.5, mec="white", mew=0.4, alpha=1 if np.isfinite(v) else 0.5)
        if not np.isfinite(v):
            ax.annotate("", (x, 560), (x, 420), arrowprops=dict(arrowstyle="->", color=col[n], lw=0.8))
        xs.append(x)
    lim = (8, 2e4)
    ax.plot(lim, lim, color=MUTED, lw=0.6)
    ax.text(0.04, 0.96, "line: prediction = validation", transform=ax.transAxes, fontsize=5.6, color=MUTED, va="top")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*lim)
    ax.set_ylim(8, 700)
    ax.set_xlabel("Fisher prediction of N80 (worst prior draw;\ncapped at $10^4$)")
    ax.set_ylabel("Validated N80 (truth T2)")
    panel(ax, "c", "Prediction vs simulation")
    fig.legend(handles=[Line2D([], [], color=col[n], marker=mk[n], ms=4, lw=1.0, label=short(n) + (" (recommended)" if n == rec else ""))
                        for n in names], loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, fontsize=5.8, columnspacing=1.0)
    save(fig, "figS4_task3_validation", supp=True)
    f_rec, v_rec = fim.get(rec, np.nan), n80.get((rec, "T2"), np.nan)
    caption("figS4_task3_validation",
            "Validation of the designs selected in Task 3 with the Task 2 simulation engine (realistic cohorts, calibrated "
            "thresholds; plan 03). (a, b) Calibrated power to detect a 50 ms gain against N under the two truth families. "
            "Bands: ± 2 Monte Carlo SE. Three secondary candidates were run up to N = 80 only (plan 03, addendum 2). "
            "(c) The Fisher-information prediction of N80 used to choose designs (worst of 32 prior draws) against the N80 "
            f"found by simulation (arrows: not reached). For the recommended design the prediction was {f_rec:.0f} and the "
            f"validated value {v_rec:.0f}: the Fisher approximation is optimistic, so the design ranking, not the predicted N, "
            "is what it can be trusted for, and every N in the protocol comes from simulation.",
            dict(fim_n80={n: v for n, v in fim.items()}, validated_n80_T2={n: (None if not np.isfinite(v) else v) for (n, f), v in n80.items() if f == "T2"},
                 validated_n80_W={n: (None if not np.isfinite(v) else v) for (n, f), v in n80.items() if f == "W"}))


if __name__ == "__main__":
    main()
