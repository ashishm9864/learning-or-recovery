"""Figure 4: audit of published designs (Task 3, plan §6). Reads results/task3_audit.csv and task3_summary.json."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from ..config import RESULTS
from .style import BLUE, GREEN, INK, MUTED, VERM, W2, caption, jload, panel, save


def main() -> None:
    A = pd.read_csv(RESULTS / "task3_audit.csv").sort_values("N").reset_index(drop=True)
    summ = jload("task3_summary.json")
    val = summ.get("validation", {})
    y = np.arange(len(A))
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.7), gridspec_kw=dict(width_ratios=[1, 1], wspace=0.08))
    fim = pd.read_csv(RESULTS / "task3_audit_fim.csv").set_index("name")
    A["g60_identified"] = [bool(np.isfinite(fim.loc[s_, "sd_centre"])) for s_ in A.study]
    labels = [f"{r.study}, N = {r.N}\nrests {r.rest_values} s · rank {r.fisher_rank} · G60 "
              + ("identified" if r.g60_identified else "NOT identified") for _, r in A.iterrows()]

    # a: calibrated power at the study's own N, 50 ms gain over 60 s
    ax = axes[0]
    p, se = 100 * A.power_50ms, 100 * A.power_50ms_se
    ax.barh(y, p, height=0.55, color=BLUE, edgecolor="white", lw=0.8)
    ax.errorbar(p, y, xerr=2 * se, fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.8)
    for yi, v in zip(y, p):
        ax.text(v + 2 * se.max() + 2, yi, f"{v:.0f}%", va="center", fontsize=6.2, color=INK)
    ax.axvline(80, color=MUTED, ls=(0, (1.5, 1.5)), lw=0.8)
    ax.text(81, len(A) - 0.6, "80%", fontsize=6, color=MUTED, ha="left", va="bottom")
    if "power_N40_50ms_T2" in val:
        v40 = 100 * val["power_N40_50ms_T2"]
        ax.axvline(v40, color=GREEN, ls=(0, (4, 2)), lw=1.1)
        ax.text(v40 + 1, len(A) - 0.6, "recommended\ndesign, N = 40", fontsize=5.8, color=INK, ha="left", va="bottom")
    ax.set_ylim(len(A) - 0.5, -0.5)
    ax.set_yticks(y, labels, fontsize=6.2, linespacing=1.25)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Calibrated power, 50 ms gain (%)")
    panel(ax, "a", "Power at the study's own N")

    # b: model recovery by BIC among the 8 Task 2 models
    ax = axes[1]
    series = [("recovery_On_RI2", "No offline truth: On·RI2 chosen", BLUE, "o"),
              ("offline_picked_when_absent", "No offline truth: an offline model chosen", VERM, "s"),
              ("recovery_Hyb_RI2", "50 ms offline truth: Hyb·RI2 chosen", GREEN, "D")]
    for k, (col, lab, c, mk) in enumerate(series):
        ax.plot(100 * A[col], y + (k - 1) * 0.18, ls="none", marker=mk, ms=4, mfc=c, mec="white", mew=0.5, label=lab)
    for yi in y:
        ax.axhline(yi + 0.5, color="#eeeeee", lw=0.6, zorder=0)
    ax.set_ylim(len(A) - 0.5, -0.5)
    ax.set_yticks([])
    ax.set_xlim(-3, 103)
    ax.set_xlabel("Share of simulated studies (%)")
    panel(ax, "b", "Which model does BIC pick?")
    handles = [Line2D([], [], ls="none", marker=mk, ms=4, mfc=c, mec="white", label=lab) for _, lab, c, mk in series]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.62, -0.12), ncol=3, fontsize=6, handletextpad=0.3,
               columnspacing=1.0)
    save(fig, "fig4_audit")

    n_rec = int(A.recovery_n.iloc[0])
    worst = A.loc[A.power_50ms.idxmax()]
    caption("fig4_audit",
            "Audit of published designs. Each design was rebuilt from its Methods (median sequences per block in the data) "
            "and simulated at the study's actual N with the Task 2 person model, AR(1) noise and quality control. "
            "Row labels give the rest lengths, the rank of the Fisher information matrix at the prior centre (dynamic plus "
            "per-arm linear parameters), and whether G60 is identified (no weight in the null space). With a single rest "
            "length (10 s) G60 is not identified. The G&R designs lose one rank to another parameter but identify G60. (a) Calibrated power to detect a 50 ms offline gain "
            "over a 60 s rest (two-timescale RI truth T2; threshold from matched null studies; whiskers ±2 Monte Carlo SE). "
            f"No published design reaches 80%; the highest is {worst.study} at {100 * worst.power_50ms:.0f}%."
            + (f" Dashed line: the recommended design at N = 40 ({100 * val['power_N40_50ms_T2']:.0f}%)." if "power_N40_50ms_T2" in val else "")
            + f" (b) Model selection by BIC among the 8 Task 2 models ({n_rec} studies per cell), in the 2024 world without "
            "offline learning (circles: the true model chosen; squares: a model with offline learning chosen) and with a "
            "50 ms offline gain (diamonds: the true model chosen).",
            dict(max_power=float(A.power_50ms.max()), study_max=str(worst.study),
                 n_not_identified=int((~A.g60_identified).sum())))


if __name__ == "__main__":
    main()
