"""Shared settings: seeds, synthetic ground truths and noise levels.

The synthetic parameters are rounded values of the size found when M_OnlineRI is fitted
jointly to the four Gupta & Rickard (2024) group means. Noise levels are read from
results/noise_calibration.json, which src.fit_and_eval writes from the human data; the
fallbacks are used only if that file does not exist (e.g. OSF unreachable).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES, PROCESSED = ROOT / "results", ROOT / "figures", ROOT / "data" / "processed"
SEED = 20260101
N_JOBS = max(1, (os.cpu_count() or 2) - 1)

TRUTH_ONLINE = dict(y_inf=0.95, y_0=1.75, eta=0.02, a=0.05, beta=0.30, tau_r=50.0)
TRUTH_FULL = dict(y_inf=0.95, y_0=1.75, eta=0.01, kappa=0.15, a=0.05, beta=0.30, tau_r=50.0,
                  tau_c=30.0)
TRUTH_OFFLINE_RI = dict(y_inf=0.95, y_0=1.75, kappa=0.60, a=0.05, beta=0.30, tau_r=50.0, tau_c=30.0)
TRUTH_OFFLINE = dict(y_inf=0.95, y_0=1.75, kappa=0.60, tau_c=30.0)
#: Log-sd of the spread of "participants" around the truth in recovery simulations.
SPREAD = dict(eta=0.4, kappa=0.4, a=0.4, beta=0.3, tau_r=0.4, tau_c=0.4)


def noise(level: str) -> float:
    """Residual SD (s) of single participants ('individual') or of group means ('group')."""
    f = RESULTS / "noise_calibration.json"
    if f.exists():
        return float(json.loads(f.read_text())[f"sigma_{level}"])
    return {"individual": 0.25, "group": 0.065}[level]


def draw_truth(base: dict[str, float], rng: np.random.Generator) -> dict[str, float]:
    """One synthetic participant: log-normal jitter, kappa clipped to [0, 0.95]."""
    t = {k: v * float(np.exp(SPREAD[k] * rng.normal())) if k in SPREAD else v
         for k, v in base.items()}
    if "kappa" in t:
        t["kappa"] = min(t["kappa"], 0.95)
    if "a" in t:
        t["a"] = min(t["a"], 0.9)
    return t


def save_json(name: str, obj) -> None:
    """Write results/<name>; NaN and Inf are refused so that gaps must be explicit."""
    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple, np.ndarray)):
            return [clean(v) for v in o]
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.integer):
            return int(o)
        return float(o) if isinstance(o, np.floating) else o
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(clean(obj), indent=1, allow_nan=False))
