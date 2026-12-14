"""Supplementary Figure S4: validation of the selected designs. (a, b) Calibrated power against N for a 50 ms gain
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
FAM = {"T2": "Reference dynamics", "W": "Dynamics fitted to G&R 2024"}


NAMES = {"refined<latin4|menu|L5|P200>": "1: four arms, 40 blocks of 5 (recommended)",
         "refined<crossover|menu|L5|P300>": "2: two arms in reversed order, 40 blocks of 5",
         "refined<latin4|menu|L5|P200|probes>": "3: four arms, 31 blocks of 5, long rests at the end",
         "latin4|menu|L5|P300|probes": "4: as 3, not refined", "D4": "5: D4, optimised for 1-timescale RI",
         "D1L": "6: D1L, 21 blocks of 10, 10 s rests", "D1": "7: D1, 12 blocks of 10, 10 s rests"}


def short(name: str) -> str:
    return NAMES.get(name, name)


def main() -> None:
    V = pd.read_csv(RESULTS / "power_full_error.csv").query("source == 'validation'")
    V = V.rename(columns={"power": "power_RI2", "se": "power_RI2_se"})           # SE with the error of the threshold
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
        panel(ax, letter, FAM[fam])
    ax = axes[2]
    fim = {}
    for n in names:
        key = n.replace("refined<", "").replace(">", "")
        if n.startswith("refined<") and key in ref:
            fim[n] = float(ref[key]["n80_worst"])
        elif n in lib.index:
            fim[n] = float(lib.loc[n, "n80_worst"])
    CAP = 1e4
    order = sorted([n for n in names if n in fim and (n, "T2") in n80], key=lambda n: fim[n])
    for i, n in enumerate(order):
        f, v = min(fim[n], CAP), n80[(n, "T2")]
        nmax = int(V[(V.design == n) & (V.family == "T2")].N.max())
        vx = v if np.isfinite(v) else nmax
        if np.isfinite(v):
            ax.plot([f, vx], [i, i], color=col[n], lw=0.6, alpha=0.6)
        ax.plot(f, i, mk[n], mfc="white", mec=col[n], ms=4.5, mew=0.9)
        if fim[n] > CAP:
            ax.annotate("", (CAP * 1.9, i), (CAP * 1.15, i), arrowprops=dict(arrowstyle="->", color=col[n], lw=0.8))
        if np.isfinite(v):
            ax.plot(v, i, mk[n], color=col[n], ms=5 if n == rec else 4.5, mec="white", mew=0.3)
            ax.text(v, i - 0.32, f"{v:.0f}", fontsize=5.4, ha="center", va="bottom", color=INK)
        else:
            ax.annotate("", (nmax * 1.9, i), (nmax, i), arrowprops=dict(arrowstyle="->", color=col[n], lw=1.0))
            ax.text(nmax * 1.05, i - 0.32, f"> {nmax}", fontsize=5.4, ha="left", va="bottom", color=INK)
    ax.set_xscale("log")
    ax.set_xlim(10, 2.2e4)
    ax.set_xticks([10, 100, 1000, 10000], ["10", "100", "1000", "≥ 10⁴".replace("⁴", "$^4$")])
    ax.set_ylim(len(order) - 0.5, -0.8)
    ax.set_yticks(range(len(order)), [str(k + 1) for k in range(len(order))])
    ax.tick_params(axis="y", length=0)
    ax.set_ylabel("design (numbers as in the legend)")
    ax.set_xlabel("N for 80% power (50 ms, reference dynamics)")
    ax.legend(handles=[Line2D([], [], ls="none", marker="o", mfc="white", mec=INK, ms=4, label="Fisher prediction (worst draw)"),
                       Line2D([], [], ls="none", marker="o", color=INK, ms=4, label="simulation (validation)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=5.6, handletextpad=0.3, columnspacing=0.8)
    panel(ax, "c", "Prediction vs simulation")
    fig.legend(handles=[Line2D([], [], color=col[n], marker=mk[n], ms=4, lw=1.0, label=short(n))
                        for n in sorted(names, key=short)], loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=3, fontsize=5.8, columnspacing=1.0)
    save(fig, "figS4_task3_validation", supp=True)
    f_rec, v_rec = fim.get(rec, np.nan), n80.get((rec, "T2"), np.nan)
    caption("figS4_task3_validation",
            "First validation of the selected designs with realistic simulated people and calibrated thresholds (400 studies without "
            "and 300 with a gain per point; the larger simulations in the main text supersede it for the recommended design, D4 and D1L). "
            "Designs 1 to 4 came out of the search: all have blocks of 5 sequences and a varied set of rests; 1 and 2 have 200 "
            "sequences, 3 and 4 have 155 and end with rests of 30, 120 and 300 s. (a) Calibrated power to detect a 50 ms gain when the "
            "true recovery times are 50 s and 180 s and the offline time constant is 30 s. (b) The same when the true learning and "
            "recovery parameters are those fitted to G&R 2024. Bands: ± 2 standard errors, including the error of the threshold. Designs "
            "2 to 4 were run up to N = 80 only. (c) Number of participants for 80% power (N80) predicted from the Fisher information "
            "(open; worst of 32 draws of the parameters; values above 10⁴ are drawn at the edge) and found by these simulations "
            "(filled; arrows: 80% not reached at the largest N run). The two orders agree, but the prediction is optimistic: "
            f"{f_rec:.0f} against {v_rec:.0f} for the recommended design. It is therefore used only to rank designs.",
            dict(fim_n80={n: v for n, v in fim.items()}, validated_n80_T2={n: (None if not np.isfinite(v) else v) for (n, f), v in n80.items() if f == "T2"},
                 validated_n80_W={n: (None if not np.isfinite(v) else v) for (n, f), v in n80.items() if f == "W"}))


if __name__ == "__main__":
    main()
