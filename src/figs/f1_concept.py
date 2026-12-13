"""Figure 1 (concept): three processes that all make people faster after a rest, and why one rest length merges
kappa and tau_c. Parameters are illustrative (stated in the caption), not fitted."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

from .. import models as M
from .style import BLUE, GREEN, INK, LIGHT, MUTED, ORANGE, PINK, VERM, W2, caption, panel, save

RESTS = [10.0, 60.0, 10.0, 60.0, 10.0]
L, SEQ_S = 10, 2.5                                   # sequences per block, seconds per sequence (illustrative)
TH = dict(eta=0.04, a=0.10, tau_r=20.0, lam=2.0)     # online rate, RI accrual, RI recovery time constant, warm-up decay
KAPPA, TAU_C = 0.30, 30.0
LIN = dict(A=1.5, beta=0.35, pi=-0.25, omega=0.15)   # seconds


def schedule() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    brk = np.concatenate([[0.0] * L] + [[r] + [0.0] * (L - 1) for r in RESTS])
    pos = np.tile(np.arange(1, L + 1), len(RESTS) + 1).astype(float)
    t = np.cumsum(np.where(np.arange(len(brk)) == 0, 0.0, SEQ_S) + brk)       # session clock at each sequence
    return brk, pos, t


def components() -> dict[str, np.ndarray]:
    brk, pos, t = schedule()
    m = M.GModel("hybrid", "RI1", 1)
    G60, s = M.g_from_kappa(KAPPA, TAU_C)
    p, _ = M.natural(m, {**M.GDEFAULT, **TH, "G60": G60, "s": s})
    X, _ = M._gstates(brk, pos, p, False, 1, m.kp)
    # online learning alone (no offline term), to split the skill curve into its two parts
    m0 = M.GModel("online", "RI1", 1)
    p0, _ = M.natural(m0, {**M.GDEFAULT, **TH})
    X0, _ = M._gstates(brk, pos, p0, False, 1, m0.kp)
    return dict(t=t, brk=brk, skill=LIN["A"] * X[:, 1], skill_online=LIN["A"] * X0[:, 1], ri=LIN["beta"] * X[:, 2],
                restart=LIN["pi"] * X[:, 3] + LIN["omega"] * X[:, 4])


def main() -> None:
    c = components()
    t, brk = c["t"], c["brk"]
    starts = np.where(brk > 0)[0]
    blocks = np.split(np.arange(len(t)), starts)

    fig = plt.figure(figsize=(W2, 3.9))
    gs = GridSpec(3, 2, figure=fig, width_ratios=[1.55, 1], hspace=0.55, wspace=0.42)
    gr = gs[:, 1].subgridspec(2, 1, height_ratios=[1.15, 1], hspace=0.75)
    rows = [("skill", "Skill gap × A", "Learning: online (within blocks)\n+ offline (during rests)", VERM),
            ("ri", "Inhibition × β", "Reactive inhibition: builds during\npractice, recovers during rests", BLUE),
            ("restart", "Restart terms", "Restart: preplanning (faster first\nsequence), then warm-up", GREEN)]
    axes = []
    for r, (key, ylab, title, col) in enumerate(rows):
        ax = fig.add_subplot(gs[r, 0], sharex=axes[0] if axes else None)
        for i, idx in enumerate(blocks):
            ax.plot(t[idx], c[key][idx], color=col, lw=1.4, marker="o", ms=2.2, mec="none")
            if key == "skill":
                ax.plot(t[idx], c["skill_online"][idx], color=MUTED, lw=0.9, ls=(0, (2, 1.5)),
                        label="online learning only" if i == 0 else None)
        for j in starts:
            ax.axvspan(t[j] - brk[j], t[j] - SEQ_S * 0.3, color=LIGHT, alpha=0.35, lw=0)
        ax.set_ylabel(f"{ylab} (s)", fontsize=6.5)
        ax.text(1.0, 1.02, title, transform=ax.transAxes, ha="right", va="bottom", fontsize=6.2, color=INK)
        if key == "skill":
            ax.legend(loc="lower left", fontsize=6, handlelength=2.2)
            for j, r_ in zip(starts, RESTS):
                ax.text(t[j] - brk[j] / 2 - SEQ_S * 0.15, c["skill"].max() * 1.02,
                        f"{r_:g} s", ha="center", va="bottom", fontsize=5.8, color=MUTED)
        if r < 2:
            plt.setp(ax.get_xticklabels(), visible=False)
        axes.append(ax)
    axes[-1].set_xlabel("Time in session (s); grey bands are rests")
    panel(axes[0], "a")
    axes[0].set_ylim(top=c["skill"].max() * 1.18)

    # b: the micro-offline gain each process produces on its own (last sequence before minus first after a rest)
    ax = fig.add_subplot(gr[0])
    procs = [("skill", "Offline\nlearning", VERM, None), ("ri", "RI\nrecovery", BLUE, "////"),
             ("restart", "Restart\nterms", GREEN, "...")]
    gains = {}
    for key, *_ in procs:
        if key == "skill":                  # offline part only: A x U(before the rest) x (1 - eta) x G(D)
            G60, s_ = M.g_from_kappa(KAPPA, TAU_C)
            g = [c["skill"][j - 1] * (1 - TH["eta"]) * M.gain({"G60": G60, "s": s_}, brk[j]) for j in starts]
        else:
            y = c[key]
            g = [y[j - 1] - y[j] for j in starts]
        gains[key] = {}
        for r_, g_ in zip(RESTS, g):                 # the first rest of each length
            gains[key].setdefault(r_, g_)
    xs = np.arange(len(procs))
    for k, rest in enumerate((10.0, 60.0)):
        vals = [gains[key][rest] * 1000 for key, *_ in procs]
        bars = ax.bar(xs + (k - 0.5) * 0.38, vals, width=0.34, color=[p[2] for p in procs],
                      alpha=0.55 if rest == 10.0 else 1.0, edgecolor="white", lw=0.8)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 4, f"{rest:g} s", ha="center", va="bottom", fontsize=5.8, color=MUTED)
    ax.set_xticks(xs, [p[1] for p in procs], fontsize=6.5)
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_ylabel("Faster after the rest (ms)")
    ax.set_ylim(0, max(max(v.values()) for v in gains.values()) * 1000 * 1.25)
    panel(ax, "b", "Each process alone gives a gain")

    # c: G(D) for three (kappa, tau_c) pairs with the same gain over a 10 s rest
    ax = fig.add_subplot(gr[1])
    D = np.linspace(0, 300, 601)
    g10 = 0.05
    for tau, col, ls in ((3.0, ORANGE, (0, (1.5, 1.2))), (30.0, VERM, "-"), (150.0, PINK, (0, (5, 1.5)))):
        kap = g10 / (1 - np.exp(-10 / tau))
        ax.plot(D, kap * (1 - np.exp(-D / tau)), color=col, ls=ls, lw=1.3)
        ax.text(302, kap * (1 - np.exp(-300 / tau)), f"κ={kap:.2f}, τc={tau:g} s", fontsize=5.6, va="center", color=INK)
    ax.axvline(10, color=MUTED, lw=0.7, ls=(0, (2, 2)))
    ax.text(60, 0.112, "dotted line: 10 s rests measure one number, G10", fontsize=5.6, color=MUTED, va="center")
    ax.set_xlabel("Rest length D (s)")
    ax.set_ylabel("Gap closed, G(D)")
    ax.set_xlim(0, 300)
    ax.set_ylim(0, None)
    panel(ax, "c", "One rest length merges κ and τc")
    save(fig, "fig1_concept")

    caption("fig1_concept",
            "Three processes predict faster performance after a rest. (a) Contributions to the time per sequence in an "
            f"illustrative session of {len(RESTS) + 1} blocks of {L} sequences with rests of "
            f"{', '.join(f'{r:g}' for r in RESTS)} s. Top: the skill gap shrinks during practice (online learning; dashed: "
            "online learning alone) and again during each rest (offline learning, a fraction G(D) = κ(1 − e^(−D/τc)) of the "
            "remaining gap). Middle: reactive inhibition builds during practice and decays during rests. Bottom: restart "
            "terms make the first sequence of a block faster (preplanning), then slower (warm-up). (b) The gain from the "
            "last sequence before a rest to the first after it, produced by each process on its own, for 10 s and 60 s "
            "rests (the first rest of each length). Offline learning and RI recovery both grow with rest length; restart terms do not. (c) Offline gain "
            f"G(D) for three (κ, τc) pairs chosen to give the same gain over a 10 s rest (G10 = {g10}). A design with "
            "only 10 s rests measures G10 alone, so κ and τc cannot be separated (the rank deficiency "
            "described in the text). Parameter values are illustrative: "
            f"η = {TH['eta']}, κ = {KAPPA}, τc = {TAU_C:g} s, a = {TH['a']}, τr = {TH['tau_r']:g} s, λ = {TH['lam']:g}; "
            f"A = {LIN['A']} s, β = {LIN['beta']} s, π = {LIN['pi']} s, ω = {LIN['omega']} s.",
            dict(g10=g10, kappa=KAPPA, tau_c=TAU_C))


if __name__ == "__main__":
    main()
