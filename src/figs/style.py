"""Shared style for the Task 5 figures (one script per figure in src/figs/; run all with `python -m src.figs`).

Colour: Okabe-Ito, in the order blue, vermillion, green, orange, pink, sky. This order passed the colour-vision-
deficiency checks of the dataviz palette validator (worst adjacent deutan Delta E 9.6). Every series also differs in
line style or marker, and is labelled directly or in a legend, so no figure relies on colour alone. Colour follows the
entity (a model or a design), never its rank.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..config import FIGURES, RESULTS
from ..labels import mlabel  # noqa: F401  (used by the figure modules)

INK, MUTED, GRID, LIGHT = "#222222", "#6b6b6b", "#e4e4e4", "#bdbdbd"
BLUE, VERM, GREEN, ORANGE, PINK, SKY = "#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9"

#: models (fixed colour and line style per entity)
MCOL = {"On_RI2_R1": BLUE, "Hyb_RI2_R1": VERM, "On_RI1_R1": SKY, "Hyb_RI1_R1": ORANGE, "Off_RI1_R1": GREEN,
        "Off_none_R1": PINK, "Exp_R1": "#7a7a7a", "Pow_R1": "#444444"}
MSTY = {"On_RI2_R1": "-", "Hyb_RI2_R1": (0, (5, 1.5)), "On_RI1_R1": (0, (1.5, 1.2)), "Hyb_RI1_R1": (0, (3, 1, 1, 1)),
        "Off_RI1_R1": (0, (6, 2)), "Off_none_R1": (0, (2, 2)), "Exp_R1": (0, (7, 3)), "Pow_R1": (0, (1, 2))}
MNAME = {"On_RI2_R1": "Online + RI (2 timescales)", "Hyb_RI2_R1": "Hybrid + RI (2 timescales)",
         "On_RI1_R1": "Online + RI", "Hyb_RI1_R1": "Hybrid + RI", "Off_RI1_R1": "Offline + RI", "Off_none_R1": "Offline only",
         "Exp_R1": "Exponential", "Pow_R1": "Power law"}
MSHORT = {"On_RI2_R1": "On·RI2", "Hyb_RI2_R1": "Hyb·RI2", "On_RI1_R1": "On·RI1", "Hyb_RI1_R1": "Hyb·RI1",
          "Off_RI1_R1": "Off·RI1", "Off_none_R1": "Off", "Exp_R1": "Exp", "Pow_R1": "Pow"}
#: data sets
DSL = {"gupta_rickard_2024": "G&R 2024", "gupta_rickard_2022": "G&R 2022", "das_2025_exp1": "Das Exp. 1",
       "das_2025_exp2": "Das Exp. 2", "openneuro_ds006502": "ds006502"}
DS_ORDER = ("gupta_rickard_2024", "gupta_rickard_2022", "das_2025_exp1", "das_2025_exp2", "openneuro_ds006502")

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7.5,
    "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 6.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.linewidth": 0.7,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK,
    "ytick.labelcolor": INK, "legend.frameon": False, "axes.titlelocation": "left", "pdf.fonttype": 42, "ps.fonttype": 42,
    "mathtext.default": "regular", "savefig.dpi": 300, "lines.linewidth": 1.4, "axes.titlepad": 6})

W1, W2 = 3.5, 7.2          # one- and two-column widths (inches)


def jload(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def panel(ax, letter: str, title: str = "") -> None:
    if title:
        ax.set_title(title)
    ax.annotate(letter, (0, 1), xycoords="axes fraction", xytext=(-24, 7), textcoords="offset points", fontsize=10,
                fontweight="bold", va="bottom", ha="left")


def save(fig, name: str, supp: bool = False) -> None:
    out = FIGURES / ("supp" if supp else "main")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print("wrote", out / name)


def caption(name: str, text: str, numbers: dict | None = None) -> None:
    """Store the caption (numbers already filled in from results files) in figures/captions.json."""
    f = FIGURES / "captions.json"
    d = json.loads(f.read_text()) if f.exists() else {}
    d[name] = dict(text=text, numbers=numbers or {})
    f.write_text(json.dumps(d, indent=1, ensure_ascii=False))
