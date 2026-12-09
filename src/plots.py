"""Figures 1-4, drawn only from files in results/ (300 DPI PNG and vector PDF).

Okabe-Ito colours; every series also differs in line style or marker, so no figure relies on
colour alone.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .config import FIGURES, RESULTS, SEED

INK, MUTED, GRID = "#222222", "#6b6b6b", "#e4e4e4"
COL = {"M_OnlineRI": "#0072B2", "M_OfflineOnly": "#D55E00", "M_Full": "#009E73", "M_OfflineWithRI": "#CC79A7",
       "M_Descriptive": "#7a7a7a", "M_OnlineTwoRI": "#56B4E9", "Persistence": "#222222"}
STYLE = {"M_OnlineRI": "-", "M_OfflineOnly": (0, (5, 1.5)), "M_Full": (0, (3, 1, 1, 1)), "M_OfflineWithRI": (0, (1, 1)),
         "M_Descriptive": (0, (7, 3)), "M_OnlineTwoRI": "-"}
NAME = {"M_OnlineRI": "Online + RI", "M_OfflineOnly": "Offline only", "M_Full": "Full hybrid", "M_OfflineWithRI": "Offline + RI",
        "M_Descriptive": "Power law", "M_OnlineTwoRI": "Online + two-timescale RI", "Persistence": "No change"}
DCOL = {"D1": "#8a8a8a", "D2": "#E69F00", "D4": "#4a3aa7"}
DSTY = {"D1": (0, (4, 2)), "D2": (0, (6, 1.5, 1, 1.5)), "D4": "-"}
DATASET = {"gupta_rickard_2024": "G&R 2024", "gupta_rickard_2022": "G&R 2022", "das_2025_exp1": "Das 2025"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.linewidth": 0.7, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK, "legend.frameon": False,
    "axes.titlelocation": "left", "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.default": "regular", "savefig.dpi": 300, "lines.linewidth": 1.6})


def jload(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def panel(ax, letter: str, title: str) -> None:
    ax.set_title(title, pad=7)
    ax.annotate(letter, (0, 1), xycoords="axes fraction", xytext=(-30, 8), textcoords="offset points", fontsize=11, fontweight="bold", va="bottom")


def save(fig, name: str) -> None:
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=300)
    fig.savefig(FIGURES / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print("wrote", name)


def by_block(ax, x, y, block, **kw) -> None:
    """Line broken at every rest."""
    label = kw.pop("label", None)
    for i, b in enumerate(np.unique(block)):
        m = block == b
        ax.plot(x[m], y[m], label=label if i == 0 else None, **kw)


# --------------------------------------------------------------------------------- Figure 1
def fig1() -> None:
    R = jload("benchmark1_rival_worlds.json")
    e = R["worlds"]["OnlineRI"]
    r = e["rivals"]["M_OfflineOnly"]
    blue, red = COL["M_OnlineRI"], COL["M_OfflineOnly"]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.9), width_ratios=[1.45, 1, 1.15], layout="constrained")
    x, block = np.arange(1, 121), np.repeat(np.arange(12), 10)
    a = ax[0]
    a.scatter(x, e["y"], s=6, color="#bdbdbd", lw=0, label="Simulated group data")
    by_block(a, x, np.array(e["mu"]), block, color=blue, lw=2.2, label="Truth: Online + RI (no offline gain)")
    by_block(a, x, np.array(r["mu"]), block, color=red, lw=1.3, ls=(0, (3, 1)), label="Rival: Offline only (no online gain)")
    a.set(xlabel="Sequence (12 blocks of 10, 10 s rests)", ylabel="Sequence time (s)", xlim=(0, 121), ylim=(0.9, 2.12))
    a.legend(loc="upper right", handlelength=2)
    a.text(0.03, 0.04, f"RMS gap {1e3 * r['rms_gap_s']:.0f} ms = {r['rms_gap_over_sigma_group']:.2f} noise SD", transform=a.transAxes, fontsize=7, color=MUTED)
    panel(a, "A", "Opposite mechanisms, same curve")

    a = ax[1]
    t, q = 1e3 * np.array(r["jumps_true"]), 1e3 * np.array(r["jumps_rival"])
    bins = np.linspace(min(t.min(), q.min()), max(t.max(), q.max()), 36)
    a.hist(t, bins, density=True, color=blue, alpha=0.3, lw=0, label=f"Online + RI, mean {t.mean():.0f} ms")
    a.hist(q, bins, density=True, histtype="step", color=red, lw=1.5, label=f"Offline only, mean {q.mean():.0f} ms")
    top = a.get_ylim()[1]
    a.plot([t.mean()] * 2, [0, top], color=blue, lw=1.4)
    a.plot([q.mean()] * 2, [0, top], color=red, lw=1.4, ls=(0, (3, 1)))
    a.set(xlabel="Micro-offline gain per rest (ms)", ylabel="Density", yticks=[], ylim=(0, a.get_ylim()[1] * 1.45))
    a.legend(loc="upper center", ncols=1, title=f"KS distance {r['jump_ks_distance']:.2f}", title_fontsize=7)
    panel(a, "B", "Same jumps over rests")

    a = ax[2]
    d = np.array(R["probes"], float)
    a.plot([10, 10], [0, 235], color=MUTED, lw=0.8, ls=":")
    a.text(10, 240, "trained rest", fontsize=6.5, color=MUTED, ha="center")
    a.fill_between(d, 1e3 * np.array(r["probe_lo"]), 1e3 * np.array(r["probe_hi"]), color=red, alpha=0.16, lw=0, label="Rival: all equivalent $(κ, τ_c)$")
    a.plot(d, 1e3 * np.array(e["probe"]), "-o", color=blue, ms=4.5, label="Online + RI")
    a.plot(d, 1e3 * np.array(r["probe"]), ls=(0, (3, 1)), marker="s", color=red, ms=4, label="Offline only")
    a.set_xscale("log")
    a.set_xticks(d, [f"{int(v)}" for v in d])
    a.minorticks_off()
    a.set(xlabel="Probe rest after training (s)", ylabel="Predicted gain over the rest (ms)", ylim=(0, 400))
    a.legend(loc="upper left")
    panel(a, "C", "Untrained rests separate them")
    save(fig, "fig1_rival_worlds")


# --------------------------------------------------------------------------------- Figure 2
def fig2() -> None:
    P, conf = jload("benchmark2_profiles.json"), pd.read_csv(RESULTS / "benchmark2_confusion.csv")
    mc = pd.read_csv(RESULTS / "benchmark2_mc_trials.csv")
    fig = plt.figure(figsize=(7.4, 7.9), layout="constrained")
    top, mid, bot = fig.subfigures(3, 1, height_ratios=[1.05, 1, 1.05])
    ax = top.subplots(1, 4, width_ratios=[1.75, 1, 1, 1])
    a, g = ax[0], np.array(P["grid"])
    for d in ("D1", "D2", "D4"):
        L = np.array([p["lr"] for p in P["profiles"] if p["design"] == d])
        lo, md, hi = np.quantile(L, [.25, .5, .75], axis=0)
        a.fill_between(g, lo, hi, color=DCOL[d], alpha=0.18, lw=0)
        a.plot(g, md, color=DCOL[d], ls=DSTY[d], label={"D1": "D1: fixed 10 s", "D2": "D2: 10/30 s + 300 s", "D4": "D4: optimised"}[d])
    a.axhline(3.84, color=MUTED, lw=0.8, ls=":")
    a.text(0.99, 4.05, "95% threshold", ha="right", fontsize=6.5, color=MUTED)
    a.axvline(P["truth_kappa"], color=INK, lw=0.8)
    a.text(P["truth_kappa"] + 0.015, 11.6, "true κ", fontsize=6.5, va="top")
    a.set(xlabel="Offline learning κ", ylabel="Likelihood-ratio statistic", xlim=(0, 1), ylim=(0, 12))
    a.legend(loc="upper right", bbox_to_anchor=(1, 0.95))
    panel(a, "A", "Profile likelihood of κ (median, IQR)")
    C = P["contour"]
    for i, d in enumerate(("D1", "D2", "D4")):
        a, Z = ax[i + 1], np.array(C["lr"][d]).T
        a.contourf(C["kappa"], C["tau_r"], Z, levels=[0, 2.30, 5.99, 1e9], colors=["#3f6fb0", "#b5cbe6", "#f6f6f6"])
        a.plot(P["truth_kappa"], 50, marker="*", ms=8, color="#E69F00", mec=INK, mew=0.5)
        a.set_yscale("log")
        a.set_yticks([5, 20, 50, 200], ["5", "20", "50", "200"])
        a.minorticks_off()
        a.set(xlabel="κ", ylim=(min(C["tau_r"]), max(C["tau_r"])), xticks=[0, 0.5, 1])
        a.set_title({"D1": "D1: fixed 10 s", "D2": "D2: 10/30 s + test", "D4": "D4: optimised"}[d], pad=7)
        if i == 0:
            a.set_ylabel("RI recovery $τ_r$ (s)")
            a.annotate("B", (0, 1), xycoords="axes fraction", xytext=(-30, 8), textcoords="offset points", fontsize=11, fontweight="bold", va="bottom")
        else:
            a.set_yticklabels([])
    ax[1].legend(handles=[Patch(color="#3f6fb0", label="68% region"), Patch(color="#b5cbe6", label="95% region")], loc="lower right",
                 fontsize=6, frameon=True, framealpha=0.9, edgecolor="none", handlelength=1)

    ax, order = mid.subplots(1, 4), ["M_OnlineRI", "M_OfflineOnly", "M_Full"]
    lab = ["Online\n+ RI", "Offline\nonly", "Full"]
    for i, (lv, d) in enumerate([("group", "D1"), ("group", "D4"), ("individual", "D1"), ("individual", "D4")]):
        a = ax[i]
        m = conf[(conf.criterion == "BIC") & (conf.design == d) & (conf.noise == lv)].set_index("generator").loc[order, order].to_numpy()
        sns.heatmap(m, ax=a, vmin=0, vmax=1, cmap="Blues", cbar=False, annot=np.char.add(np.round(100 * m).astype(int).astype(str), "%"), fmt="",
                    annot_kws=dict(fontsize=8), linewidths=1.5, linecolor="white", square=True, xticklabels=lab, yticklabels=lab if i == 0 else False)
        a.tick_params(length=0)
        a.set_xlabel("Chosen by BIC")
        if i == 0:
            a.set_ylabel("True model")
            a.tick_params(axis="y", rotation=0)
            a.annotate("C", (0, 1), xycoords="axes fraction", xytext=(-38, 8), textcoords="offset points", fontsize=11, fontweight="bold", va="bottom")
        a.set_title(f"{d}, {'group-mean' if lv == 'group' else 'one-person'} noise", pad=7)

    ax = bot.subplots(1, 4)
    w = mc[(mc.generator == "M_Full_wide") & (mc.noise == "group")]
    for i, (q, d) in enumerate([("kappa", "D1"), ("kappa", "D4"), ("K60", "D1"), ("K60", "D4")]):
        a, v = ax[i], w[w.design == d]
        t, est = v[f"true_{q}"].astype(float), v[f"est_{q}"].astype(float)
        a.plot([0, 1], [0, 1], color=MUTED, lw=0.8)
        a.scatter(t, est, s=9, color=DCOL[d], alpha=0.55, lw=0)
        a.set(xlim=(0, 0.7 if q == "kappa" else 0.62), ylim=(-0.03, 1.03), xlabel="True κ" if q == "kappa" else "True K(60 s)", ylabel=("Estimated κ" if q == "kappa" else "Estimated K(60 s)"))
        a.set_title(f"{d}: {'κ' if q == 'kappa' else 'K(60 s)'}, r = {np.corrcoef(t, est)[0, 1]:.2f}", pad=7)
    ax[0].annotate("D", (0, 1), xycoords="axes fraction", xytext=(-30, 8), textcoords="offset points", fontsize=11, fontweight="bold", va="bottom")
    save(fig, "fig2_identifiability")


# --------------------------------------------------------------------------------- Figure 3
def fig3() -> None:
    F = pd.read_csv(RESULTS / "benchmark2_fim.csv").set_index("design")
    D, det = jload("benchmark2_designs.json")["designs"], pd.read_csv(RESULTS / "benchmark2_detection.csv")
    show = ["D1", "D1b", "D2", "D3", "D4", "D5"]
    lab = {"D1": "D1  fixed 10 s", "D1b": "D1b  fixed 27 s", "D2": "D2  10/30 s + 300 s", "D3": "D3  5–90 s + 300 s", "D4": "D4  optimised", "D5": "D5  optimised vs κ = 0"}
    c = {d: "#8a8a8a" if d not in ("D4", "D5") else ("#4a3aa7" if d == "D4" else "#8d82cf") for d in show}
    fig = plt.figure(figsize=(7.4, 5.9), layout="constrained")
    top, bot = fig.subfigures(2, 1, height_ratios=[1, 1.25])
    ax, y = top.subplots(1, 4, sharey=True), np.arange(len(show))[::-1]

    def bars(a, vals, txt, xlabel, log=False):
        for yi, d, v, t in zip(y, show, vals, txt):
            if v is None:
                a.text(0.03, yi, t, transform=a.get_yaxis_transform(), va="center", fontsize=7, style="italic", color=MUTED)
            else:
                a.barh(yi, v, color=c[d], height=0.62)
                a.annotate(t, (v, yi), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7)
        if log:
            a.set_xscale("log")
        a.set(xlabel=xlabel, yticks=y, yticklabels=[lab[d] for d in show])
        a.tick_params(axis="y", length=0)

    cn = [None if F.condition_number[d] == "singular" else float(F.condition_number[d]) for d in show]
    bars(ax[0], cn, ["singular" if v is None else f"{v / 1e5:.1f}×$10^5$" for v in cn], "FIM condition number")
    ax[0].set_xlim(0, 1.15e6)
    ax[0].set_xticks([0, 5e5, 1e6], ["0", "5×$10^5$", "$10^6$"])
    se = [None if F.se_kappa[d] == "unbounded" else float(F.se_kappa[d]) for d in show]
    bars(ax[1], se, ["unbounded" if v is None else f"{v:.3f}" for v in se], "Cramér–Rao SE of κ")
    ax[1].set_xlim(0, 0.58)
    lr = [float(F.expected_lr_vs_kappa0[d]) for d in show]
    bars(ax[2], lr, [f"{v:.1f}" for v in lr], "Expected LR against κ = 0")
    ax[2].set_xlim(0, 12.5)
    pw = det[det.noise == "group"].set_index("design").power_kappa_0p15
    pv = [float(pw[d]) if d in pw.index else None for d in show]
    bars(ax[3], pv, ["not simulated" if v is None else f"{100 * v:.0f}%" for v in pv], "Power, κ = 0.15")
    ax[3].set_xlim(0, 1)
    ax[3].set_xticks([0, .5, 1], ["0", "50%", "100%"])
    for a, l, t in zip(ax, "ABCD", ["Conditioning", "Local precision", "Global evidence", "Simulated power"]):
        a.set_title(t, pad=7)
        a.annotate(l, (0, 1), xycoords="axes fraction", xytext=(-11, 8), textcoords="offset points", fontsize=11, fontweight="bold", va="bottom")

    a, first = bot.subplots(), {}
    for yi, d in zip(y, show):
        t = 0.0
        for b, r in enumerate([0.0, *D[d]]):
            t += r
            if b:
                a.barh(yi, r, left=t - r, height=0.2, color=c[d], alpha=0.55, lw=0)
                if r >= 15:
                    a.text(t - r / 2, yi + 0.27, f"{r:.0f}", ha="center", va="bottom", fontsize=6.5)
            a.barh(yi, 14, left=t, height=0.5, color="#1f1f1f", lw=0)
            t += 14
        a.text(t + 8, yi, f"{sum(D[d]):.0f} s rest", va="center", fontsize=7, color=MUTED)
    a.set(yticks=y, yticklabels=[lab[d] for d in show], xlabel="Session time (s; a block of 10 sequences drawn as 14 s)", xlim=(0, 900), ylim=(-0.6, 5.75))
    a.tick_params(axis="y", length=0)
    a.legend(handles=[Patch(color="#1f1f1f", label="Practice block"), Patch(color="#8a8a8a", alpha=0.55, label="Rest (s, if ≥ 15)")], loc="upper right", ncols=2)
    panel(a, "E", "Break schedules (12 blocks, 11 rests)")
    save(fig, "fig3_optimal_design")


# --------------------------------------------------------------------------------- Figure 4
def boot_median(x: np.ndarray, rng) -> tuple[float, float, float]:
    b = np.median(x[rng.integers(0, len(x), (2000, len(x)))], axis=1)
    return float(np.median(x)), *np.quantile(b, [.025, .975])


def fig4() -> None:
    curves, prof = jload("benchmark3_group_curves.json"), jload("benchmark3_group_profiles.json")
    ind, cv = pd.read_csv(RESULTS / "benchmark3_individual_holdout.csv"), pd.read_csv(RESULTS / "benchmark3_participant_cv_summary.csv")
    title = {"S10": "5 sequences per block, 10 s rests", "S30": "5 sequences per block, 30 s rests", "M10": "15 sequences per block, 10 s rests", "M30": "15 sequences per block, 30 s rests"}
    fig = plt.figure(figsize=(7.4, 7.9), layout="constrained")
    top, bot = fig.subfigures(2, 1, height_ratios=[1.5, 1])
    axs = top.subplots(2, 2, sharex=True, sharey=True)
    show = ["M_OnlineRI", "M_OfflineOnly", "M_Full", "M_Descriptive"]
    for a, (c, l) in zip(axs.flat, zip(("S10", "S30", "M10", "M30"), "ABCD")):
        q = curves[c]
        block, yv, w = np.array(q["block"]), np.array(q["y"], float), np.array(q["w"], float)
        x, ok = np.arange(1, len(block) + 1), w > 0
        rest = np.flatnonzero(np.array(q["brk"]) >= 300)[0]
        a.axvspan(rest + 0.5, len(x) + 1, color="#f1f1f1", lw=0)
        a.text(rest + 2, 2.4, "after\n300 s", fontsize=6.5, color=MUTED, va="top")
        a.scatter(x[ok], yv[ok], s=5, color="#9b9b9b", lw=0)
        for m in show:
            by_block(a, x, np.array(q[m]), block, color=COL[m], ls=STYLE[m] if c[0] == "M" else "-", lw=1.1)
        a.set_title(title[c], pad=6)
        a.annotate(l, (0, 1), xycoords="axes fraction", xytext=(-26, 6), textcoords="offset points", fontsize=11, fontweight="bold", va="bottom")
        a.set(xlim=(0, 212), ylim=(0.85, 2.45))
    for a in axs[1]:
        a.set_xlabel("Sequence")
    for a in axs[:, 0]:
        a.set_ylabel("Sequence time (s)")
    top.legend(handles=[Line2D([], [], marker="o", ls="", ms=3.5, color="#9b9b9b", label="Group mean")] +
               [Line2D([], [], color=COL[m], ls=STYLE[m], label=NAME[m]) for m in show], loc="outside upper center", ncols=5)

    ax, rng = bot.subplots(1, 3, width_ratios=[1.15, 1, 1.05]), np.random.default_rng(SEED)
    a = ax[0]
    ms = ["Persistence", "M_Descriptive", "M_OfflineOnly|ridge_min", "M_OfflineWithRI|ridge_min", "M_OnlineRI", "M_Full|ridge_min"]
    for k, (ds, mk, off) in enumerate((("gupta_rickard_2024", "o", 0.14), ("gupta_rickard_2022", "D", -0.14))):
        for i, m in enumerate(ms[::-1]):
            v = ind[(ind.dataset == ds) & (ind.split == "retention") & (ind.model == m)].rmse.to_numpy()
            md, lo, hi = boot_median(v, rng)
            a.plot([lo, hi], [i + off] * 2, color=COL[m.split("|")[0]], lw=1.3)
            a.plot(md, i + off, mk, color=COL[m.split("|")[0]], ms=4.5, mfc=COL[m.split("|")[0]] if k == 0 else "white")
    a.set_yticks(range(len(ms)), [NAME[m.split("|")[0]] for m in ms[::-1]])
    a.set(xlabel="Forecast RMSE after 300 s (s)", ylim=(-0.6, len(ms) + 0.35))
    a.grid(axis="x", color=GRID, lw=0.6)
    a.set_axisbelow(True)
    a.legend(handles=[Line2D([], [], marker="o", ls="", color=MUTED, ms=4.5, label="G&R 2024"), Line2D([], [], marker="D", ls="", color=MUTED, mfc="white", ms=4.5, label="G&R 2022")],
             loc="upper center", ncols=2, columnspacing=1, handletextpad=0.2)
    panel(a, "E", "Retention, fitted to training only")

    a = ax[1]
    for k, c, ls, lb in (("joint_train_only", "#8a8a8a", (0, (4, 2)), "Training only"), ("joint", "#4a3aa7", "-", "Training + test")):
        a.plot(prof[k]["grid"], prof[k]["lr"], color=c, ls=ls, label=lb)
    a.axhline(3.84, color=MUTED, lw=0.8, ls=":")
    a.text(0.02, 5.2, "95% threshold", fontsize=6.5, color=MUTED)
    a.set(xlabel="Offline learning κ", ylabel="Likelihood-ratio statistic", xlim=(0, 1), ylim=(-1.5, 1.22 * max(prof["joint"]["lr"])))
    a.legend(loc="upper right")
    panel(a, "F", "Profile of κ, G&R 2024 groups")

    a = ax[2]
    v = cv[(cv.model_a == "M_FullTwoRI") | (cv.model_a == "M_Full") & (cv.model_b == "M_OnlineRI")]
    v = v[v.data == "all"]
    for i, ds in enumerate(list(DATASET)[::-1]):
        for m, off, col, mk in (("M_Full", 0.13, "#4a3aa7", "o"), ("M_FullTwoRI", -0.13, "#E69F00", "s")):
            r = v[(v.dataset == ds) & (v.model_a == m)].iloc[0]
            a.plot([r.dll_lo, r.dll_hi], [i + off] * 2, color=col, lw=1.3)
            a.plot(r.sum_dll, i + off, mk, color=col, ms=4.5)
    a.plot([0, 0], [-0.5, 2.4], color=INK, lw=0.8)
    a.set_yticks(range(3), [DATASET[d] for d in list(DATASET)[::-1]])
    a.set(xlabel="Held-out log-likelihood gain\nfrom adding κ (nats)", ylim=(-0.5, 3.15))
    a.legend(handles=[Line2D([], [], marker="o", color="#4a3aa7", ms=4.5, label="one RI timescale"), Line2D([], [], marker="s", color="#E69F00", ms=4.5, label="two RI timescales")],
             loc="upper center", ncols=1)
    panel(a, "G", "New participants")
    save(fig, "fig4_human_fits")


def run() -> None:
    fig1()
    fig2()
    fig3()
    fig4()


if __name__ == "__main__":
    run()
