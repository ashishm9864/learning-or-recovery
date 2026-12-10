"""Supplementary Figure S2: scoring and scale checks (Task 1). Delta-BIC of the primary pair and the best model under each
scoring rule (first sequence of a block scored or not) and response scale (time, log time, rate).
Reads results/task1_ranking_stability.csv."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from ..config import RESULTS
from .style import BLUE, GREEN, INK, LIGHT, MUTED, VERM, W2, caption, panel, save

NAME = {"gupta_rickard_2024": "G&R 2024", "gupta_rickard_2022": "G&R 2022", "das_2025_exp1": "Das Exp. 1",
        "das_2025_exp2": "Das Exp. 2", "das_2025_exp3_repeating": "Das Exp. 3, repeating",
        "das_2025_exp3_nonrepeating": "Das Exp. 3, non-repeating", "das_2025_exp4_repeating": "Das Exp. 4, repeating",
        "das_2025_exp4_nonrepeating": "Das Exp. 4, non-repeating", "openneuro_ds006502": "ds006502"}
SCOL = {"time": BLUE, "logtime": VERM, "rate": GREEN}
SMK = {"time": "o", "logtime": "s", "rate": "^"}
SLAB = {"time": "time (s)", "logtime": "log time", "rate": "rate (keys/s)"}


def short(m: str) -> str:
    return (m.replace("_R0", "").replace("_R1", "+R").replace("_RI2lin", "·RI2lin").replace("_RI2", "·RI2")
            .replace("_RI1", "·RI1").replace("M_OfflineOnly", "Off (old)").replace("_none", ""))


def main() -> None:
    T = pd.read_csv(RESULTS / "task1_ranking_stability.csv")
    T["row"] = [("group: " if lv.startswith("group") else "pooled: ") + NAME[d] for lv, d in zip(T.level, T.dataset)]
    rows = list(dict.fromkeys(T.row))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(W2, 3.6), gridspec_kw=dict(width_ratios=[1.1, 1], wspace=0.08))
    f = lambda x: np.sign(x) * np.log10(1 + np.abs(x))
    for _, r in T.iterrows():
        i = rows.index(r.row) + {"time": -0.2, "logtime": 0.0, "rate": 0.2}[r.scale]
        ax.plot(f(r.primary_dbic), i, SMK[r.scale], color=SCOL[r.scale], mfc=SCOL[r.scale] if r.first_scored else "white",
                mec=SCOL[r.scale], ms=4, mew=0.9)
    for v in (-10, 10):
        ax.axvline(f(v), color=LIGHT, lw=0.7, ls=(0, (2, 2)))
    ax.axvline(0, color=MUTED, lw=0.7)
    ticks = [-100, -10, 0, 10, 100, 1000]
    ax.set_xticks([f(t) for t in ticks], [str(t) for t in ticks])
    ax.set_yticks(range(len(rows)), rows)
    ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_xlabel("ΔBIC = BIC(On·RI2) − BIC(Hyb·RI2); > 0 favours offline learning")
    ax.legend(handles=[Line2D([], [], ls="none", marker=SMK[s], color=SCOL[s], label=SLAB[s]) for s in SCOL]
              + [Line2D([], [], ls="none", marker="o", mfc="white", mec=INK, label="first sequence not scored"),
                 Line2D([], [], ls="none", marker="o", color=INK, label="first sequence scored")],
              loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=3, fontsize=5.6, handletextpad=0.2)
    panel(ax, "a", "Primary comparison")
    # b: best model by BIC in each version (grid)
    cols = [(fs, s) for fs in (False, True) for s in ("time", "logtime", "rate")]
    for i, rw in enumerate(rows):
        for j, (fs, s) in enumerate(cols):
            r = T[(T.row == rw) & (T.first_scored == fs) & (T.scale == s)]
            if not len(r):
                continue
            r = r.iloc[0]
            off = r.best.startswith(("Hyb", "Off", "M_Off"))
            bx.add_patch(plt.Rectangle((j - 0.48, i - 0.42), 0.96, 0.84, color=VERM if off else BLUE, alpha=0.18, lw=0))
            nm = short(r.best)
            nm = nm.replace("+R", "\n+R") if len(nm) > 8 else nm
            bx.text(j, i, nm, ha="center", va="center", fontsize=5.2, color=INK, linespacing=0.9)
    bx.set_xlim(-0.5, len(cols) - 0.5)
    bx.set_ylim(len(rows) - 0.5, -0.6)
    bx.set_yticks([])
    bx.set_xticks(range(len(cols)), [f"{SLAB[s].split(' (')[0]}\n{'scored' if fs else 'not scored'}" for fs, s in cols], fontsize=5.8)
    bx.xaxis.tick_top()
    bx.spines[:].set_visible(False)
    bx.tick_params(length=0)
    panel(bx, "b", "")
    bx.set_title("Lowest-BIC model (orange: contains offline learning)", pad=22)
    save(fig, "figS2_scoring_scale", supp=True)
    n_off = int((T.primary_dbic > 10).sum())
    n_on = int((T.primary_dbic < -10).sum())
    caption("figS2_scoring_scale",
            "Scoring and scale checks (Task 1). (a) ΔBIC between the online and hybrid models with two-timescale RI and restart "
            "terms, for each data set (group: joint fit to the 2024 group means; pooled: one curve for all people), each "
            "response scale and each scoring rule for the first sequence of a block. Axis: sign(x)·log10(1 + |x|); dashed "
            f"lines: ±10. ΔBIC > 10 in {n_off} of {len(T)} versions and < −10 in {n_on}. (b) The model with the lowest BIC "
            "among all models fitted in Task 1 in each version (+R: with restart terms; RI2lin: two-timescale RI with a linear "
            "slow component; Off (old): the earlier offline-only model). These BIC values come from fits that treat residuals "
            "as independent, so they overstate the evidence (Task 4 calibrates it).",
            dict(n_versions=len(T), n_offline_favoured=n_off, n_online_favoured=n_on))


if __name__ == "__main__":
    main()
