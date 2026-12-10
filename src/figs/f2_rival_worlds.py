"""Figure 2: rival worlds. (a) Noise-free group curves of the no-offline world (On_RI1_R1, fitted to the 2024 data)
under D1 and the best fits of two rivals with offline learning; (b) Delta-BIC distributions (Task 2 conf part, D1,
N = 40, AR(1) noise); (c, d) model-recovery matrices for D1 and the optimised D4 (N = 40).

The mimicry fits are computed here (fast) and stored in results/figdata_mimicry.csv.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

from .. import models as M
from .. import simulate2 as S2
from ..config import RESULTS
from .style import BLUE, GREEN, INK, LIGHT, MCOL, MNAME, MSHORT, MSTY, MUTED, VERM, W2, caption, panel, save

TRUTH = "On_RI1_R1"
RIVALS = ("Off_none_R1", "Off_RI1_R1")
WORLDS = ("Exp_R1", "Off_none_R1", "On_RI1_R1", "Off_RI1_R1", "Hyb_RI1_R1", "On_RI2_R1", "Hyb_RI2_R1")
CHOICES = ("Exp_R1", "Pow_R1", "Off_none_R1", "On_RI1_R1", "Off_RI1_R1", "Hyb_RI1_R1", "On_RI2_R1", "Hyb_RI2_R1")


def _gm(name: str) -> M.GModel:
    learn = {"On": "online", "Off": "offline", "Hyb": "hybrid", "Exp": "online", "Pow": "power"}[name.split("_")[0]]
    ri = "none" if name.split("_")[0] in ("Exp", "Pow") or name.startswith("Off_none") else name.split("_")[1]
    m = M.GModel(learn, ri, 1)
    M._REGISTRY.setdefault(m.name, m)
    assert m.name == name, (m.name, name)
    return m


def mimicry(design: str = "D1") -> pd.DataFrame:
    f = RESULTS / "figdata_mimicry.csv"
    if f.exists():
        d = pd.read_csv(f)
        if (d.design == design).any():
            return d[d.design == design]
    brk, block, pos = S2.layout(design)
    w = S2.calibration()["worlds"][TRUTH]
    lin = np.mean(np.asarray(w["linear"], float), axis=0)
    y = M.gpredict(_gm(TRUTH), w["theta"], lin, brk, pos, "time")
    data = M.Data(brk, y, (pos > 1).astype(float), block, "mean", pos)
    rows = dict(design=design, seq=np.arange(1, len(y) + 1), block=block, pos=pos, truth=y)
    for r in RIVALS:
        g = M.gfit(_gm(r), data, "time", n_starts=12, seed=0)
        rows[r] = g.predict(data)
    d = pd.DataFrame(rows)
    old = pd.read_csv(f) if f.exists() else None
    pd.concat([old, d]).to_csv(f, index=False) if old is not None else d.to_csv(f, index=False)
    return d


def main() -> None:
    d = mimicry("D1")
    fig = plt.figure(figsize=(W2, 4.9))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1, 1.15], hspace=0.55, wspace=0.42)
    gsa = gs[0, 0].subgridspec(2, 1, height_ratios=[2.2, 1], hspace=0.12)

    # a: curves
    ax = fig.add_subplot(gsa[0])
    sc = d.pos > 1
    x = d.seq.values
    for b in np.unique(d.block):
        i = (d.block == b).values
        ax.plot(x[i], d.truth.values[i], color=MCOL[TRUTH], lw=2.4, alpha=0.35, solid_capstyle="round",
                label="truth: " + MNAME[TRUTH] if b == 1 else None)
        for r in RIVALS:
            ax.plot(x[i], d[r].values[i], color=MCOL[r], ls=MSTY[r], lw=1.0, label=MNAME[r] + " fit" if b == 1 else None)
    ax.set_ylabel("Group mean time (s)")
    ax.legend(fontsize=5.8, loc="upper right", handlelength=2.4)
    plt.setp(ax.get_xticklabels(), visible=False)
    panel(ax, "a", "Rivals copy a no-offline world (D1)")
    rms = {}
    ax2 = fig.add_subplot(gsa[1], sharex=ax)
    for r in RIVALS:
        res = 1000 * (d[r] - d.truth).values
        rms[r] = float(np.sqrt(np.mean(res[sc.values] ** 2)))
        for b in np.unique(d.block):
            i = (d.block == b).values
            ax2.plot(x[i], res[i], color=MCOL[r], ls=MSTY[r], lw=1.0)
    ax2.axhline(0, color=MUTED, lw=0.6)
    ax2.set_ylabel("Fit − truth\n(ms)", fontsize=6.5)
    ax2.set_xlabel("Sequence (12 blocks of 10, 10 s rests)")

    # b: Delta-BIC distributions (truth minus best other), D1, N = 40, AR(1)
    ax = fig.add_subplot(gs[0, 1])
    C = pd.read_csv(RESULTS / "task2_raw" / "conf.csv.gz")
    C = C[(C.design == "D1") & (C.N == 40) & C.ar.astype(bool)]
    bic = C[[f"bic_{m}" for m in CHOICES]].values
    dist = {}
    for k, w_ in enumerate(WORLDS):
        g = C.world.values == w_
        if not g.any():
            continue
        j = CHOICES.index(w_)
        other = np.delete(bic[g], j, axis=1).min(axis=1)
        dd = bic[g, j] - other
        dist[w_] = dd
        q = np.quantile(dd, [0.05, 0.25, 0.5, 0.75, 0.95])
        ax.plot([q[0], q[4]], [k, k], color=MCOL[w_], lw=0.9)
        ax.plot([q[1], q[3]], [k, k], color=MCOL[w_], lw=4.5, solid_capstyle="butt", alpha=0.6)
        ax.plot(q[2], k, "|", color=INK, ms=7, mew=1.2)
        ax.text(max(q[4], 0) + 1.0, k, f"{100 * np.mean(dd < 0):.0f}%", va="center", fontsize=5.8, color=INK)
    ax.axvline(0, color=MUTED, lw=0.7)
    ax.axvspan(-10, 10, color=LIGHT, alpha=0.25, lw=0)
    ax.set_yticks(range(len(WORLDS)), [MSHORT[w_] for w_ in WORLDS])
    ax.set_ylim(len(WORLDS) - 0.5, -0.6)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_xlabel("ΔBIC = BIC(truth) − BIC(best other)")
    ax.text(1.0, 1.01, "% truth\nlowest", transform=ax.transAxes, ha="right", va="bottom", fontsize=5.6, color=MUTED)
    panel(ax, "b", "Evidence for the true world (D1, N = 40)")

    # c, d: recovery matrices
    CF = pd.read_csv(RESULTS / "task2_confusion.csv")
    mats = {}
    for col, des, letter in ((0, "D1", "c"), (1, "D4", "d")):
        ax = fig.add_subplot(gs[1, col])
        c = CF[(CF.design == des) & (CF.N == 40) & CF.ar.astype(bool)].set_index("world")
        if not len(c):
            ax.text(0.5, 0.5, f"{des}: not run", transform=ax.transAxes, ha="center")
            continue
        rows_ = [w_ for w_ in WORLDS if w_ in c.index]
        Mx = np.array([[100 * c.loc[w_, f"sel_{m}"] for m in CHOICES] for w_ in rows_])
        mats[des] = Mx
        ax.imshow(Mx, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for i in range(Mx.shape[0]):
            for j in range(Mx.shape[1]):
                v = Mx[i, j]
                if v >= 0.5:
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=5.4,
                            color="white" if v > 55 else INK, fontweight="bold" if rows_[i] == CHOICES[j] else "normal")
        for i, w_ in enumerate(rows_):
            j = CHOICES.index(w_)
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=VERM, lw=1.0))
        ax.set_xticks(range(len(CHOICES)), [MSHORT[m] for m in CHOICES], rotation=50, ha="right", fontsize=5.8)
        ax.set_yticks(range(len(rows_)), [MSHORT[w_] for w_ in rows_], fontsize=5.8)
        ax.set_xlabel("Model chosen by BIC")
        if col == 0:
            ax.set_ylabel("True world")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ttl = "standard" if des == "D1" else "optimised for one-timescale RI"
        panel(ax, letter, f"{des}, {ttl} (N = 40)")
    save(fig, "fig2_rival_worlds")

    sig40 = 1000 * float(__import__("json").loads((RESULTS / "noise_calibration.json").read_text())["sigma_individual"]) / np.sqrt(40)
    diag = {des: float(np.mean([Mx[i, CHOICES.index(w_)] for i, w_ in enumerate(WORLDS)])) for des, Mx in mats.items()}
    within10 = {w_: float(np.mean(np.abs(v) < 10)) for w_, v in dist.items()}
    caption("fig2_rival_worlds",
            "Rival worlds. (a) Noise-free group-mean curve of the no-offline world (online learning, one-timescale RI and "
            "restart terms, fitted to the 2024 data) under design D1 (12 blocks of 10 sequences, 10 s rests), and the best "
            "fits of two rivals that contain offline learning: offline learning only (no RI; RMS difference "
            f"{rms['Off_none_R1']:.1f} ms) and offline learning with one-timescale RI but no online learning ({rms['Off_RI1_R1']:.1f} ms). Lower: fit "
            f"minus truth. First sequences are not scored. For scale, the noise SD of one sequence time averaged over 40 "
            f"people is about {sig40:.0f} ms (one-person noise SD / √40). (b) ΔBIC between the true world and the best other model in 1,000 simulated studies per world (D1, "
            "N = 40, realistic people with AR(1) noise; box: interquartile range; line: 5th–95th percentile; tick: median; "
            "grey band: |ΔBIC| < 10). Numbers: share of studies in which the true world has the lowest BIC; worlds with "
            "two-timescale RI or with both learning types never do at this N, because simpler models fit almost as well with "
            "fewer parameters. "
            "(c, d) Share of studies (%) in which BIC chose each model (columns) for each true world (rows), for D1 and "
            "for D4, which was optimised against one-timescale RI. Outlined cells: correct choice. Mean correct "
            + ", ".join(f"{k} {v:.0f}%" for k, v in diag.items()) + ".",
            dict(rms_ms=rms, noise_sd_mean40_ms=sig40, mean_correct=diag, share_within_10=within10))


if __name__ == "__main__":
    main()
