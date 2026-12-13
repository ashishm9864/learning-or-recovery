"""What the recommended schedule offers for recordings during the rests (plan 10, addendum 1; descriptive, exploratory).

For every rest of a design the model predicts two amounts: the time saved by offline learning over that rest, and the slowing
by reactive inhibition (RI) that is released over it. A neural signal measured in each rest (for example a count of replay
events) can be attributed to one of them only if the two predictions are not the same curve. This module computes both at
the reference truth of the design study (two-timescale RI, 50 ms gain over 60 s) and reports

- their correlation over the rests of an arm;
- the share of the variance of the offline prediction that the released RI and the order of the rests do not explain.

    python -m src.neural_predictors      # results/review_neural.json
"""
from __future__ import annotations

import numpy as np

from . import design3 as D
from . import simulate2 as S2
from .config import save_json
from .design_review import REC, design
from .models import offline_coords

DESIGNS = ("D1", "D1L", REC)


def rest_amounts(arm: dict, th: dict, lin: np.ndarray) -> np.ndarray:
    """One row per rest: length (s), offline gain (ms), released RI (ms), U and I at the first sequence after the rest."""
    kappa, tau_c = offline_coords(th["G60"], th["s"])[:2]
    u, i1, i2, rows = 1.0, 0.0, 0.0, []
    t1, t2, phi = th["tau_r"], th["tau_r"] * th["rho"], th["phi"]
    for j, L in enumerate(arm["lens"]):
        for _ in range(L):
            u *= 1 - th["eta"]
            i1 += th["a"] * (1 - i1)
            i2 += th["a"] * (1 - i2)
        if j == len(arm["rests"]):
            break
        d = arm["rests"][j]
        g, r1, r2 = kappa * (1 - np.exp(-d / tau_c)), np.exp(-d / t1), np.exp(-d / t2)
        gain = 1000 * lin[1] * g * u
        released = 1000 * lin[2] * ((1 - phi) * i1 * (1 - r1) + phi * i2 * (1 - r2))
        u, i1, i2 = u * (1 - g), i1 * r1, i2 * r2
        rows.append((d, gain, released, u, (1 - phi) * i1 + phi * i2))
    return np.array(rows)


def separation(x: np.ndarray) -> tuple[float, float]:
    """Correlation of the two amounts over rests, and the share of the variance of the gain left after regressing it on the
    released RI and the order of the rest."""
    y = x[:, 1]
    Z = np.c_[np.ones(len(x)), x[:, 2], np.arange(len(x))]
    r = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return float(np.corrcoef(y, x[:, 2])[0, 1]), float(r.var() / y.var())


def main() -> dict:
    t = D.truth("T2", 50.0)
    lin = np.mean(np.array(S2.calibration()["worlds"][t.world]["linear"], float), 0)
    out = {}
    for dn in DESIGNS:
        s = np.array([separation(rest_amounts(a, t.th, lin)) for a in design(dn)["arms"]])
        out[dn] = dict(correlation=s[:, 0].tolist(), unique_share=s[:, 1].tolist(), correlation_min=float(s[:, 0].min()),
                       correlation_max=float(s[:, 0].max()), unique_min=float(s[:, 1].min()), unique_max=float(s[:, 1].max()))
    save_json("review_neural.json", out)
    print({k: {q: round(v[q], 3) for q in ("correlation_min", "correlation_max", "unique_min", "unique_max")} for k, v in out.items()})
    return out


if __name__ == "__main__":
    main()
