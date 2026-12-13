"""Readable names for the paper: code names of models and parameters never appear in a figure, table or sentence."""
from __future__ import annotations

import re

OLD = {"M_OfflineOnly": "Off", "M_OnlineRI": "On·RI1", "M_Full": "Hyb·RI1", "M_OfflineWithRI": "Off·RI1", "M_Descriptive": "Pow",
       "M_DescriptiveExp": "Exp"}
PAR = {"log_tau_r": "τr", "log_taur": "τr", "log_rho": "ρ", "log_eta": "η", "log_a": "a", "log_lam": "λ", "phi": "φ", "s": "s",
       "G60": "G60", "m_sig": "mean of ln σ", "s_sig": "SD of ln σ", "rho_ar": "AR(1) correlation"}
_MODEL = re.compile(r"\b((?:On|Off|Hyb|Exp|Pow)(?:_(?:none|RI[12](?:lin)?))?_R\d)\b")


def mlabel(m: str) -> str:
    """Hyb_RI2_R1 -> Hyb·RI2+R (+R: with restart terms)."""
    if m in OLD:
        return OLD[m]
    p = m.split("_")
    return "·".join(x for x in p[:-1] if x != "none") + ("" if p[-1] == "R0" else "+R")


def clean(text: str) -> str:
    """Replace every code name of a model inside a sentence."""
    return _MODEL.sub(lambda g: mlabel(g.group(1)), str(text))


def plabel(names: str) -> str:
    """'log_tau_r, phi' -> 'τr, φ'."""
    return ", ".join(PAR.get(x.strip(), x.strip()) for x in str(names).split(","))
