"""Task 8: synthetic output files of the browser task, simulated from the model.

    python -m src.kit_simulate OUT_DIR [--n-per-arm 8] [--effect-ms 50] [--family T2] [--seed 1] [--demo]

Each simulated person gets the dynamics of a Task 3 truth (``design3.truth``), person spread in
learning rate, RI time constant and offline gain, linear terms and noise level drawn from a real
data set (the Task 2 calibration), within-block AR(1) noise, occasional outliers and occasional
typing errors. Every correct sequence is split into five key intervals, and the files have exactly
the columns the browser task writes. These files are for testing the software only: they are not
data and are never analysed in the paper.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import design3 as D3
from . import models as M
from . import simulate2 as S2
from .kit_build import schedule as kit_schedule

COLUMNS = ["kit_version", "schedule", "session", "started", "participant", "arm", "arm_source",
           "block", "phase", "event", "key", "t_ms", "rest_scheduled_s"]


def person_means(t: S2.Truth, rests: list[float], L: int, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """Expected sequence times of one simulated person on the arm layout, as in design3.simulate_arm."""
    cal = S2.calibration()
    W = cal["worlds"][t.world]
    arm = dict(lens=[L] * len(rests), rests=list(rests[1:]))
    lay = D3.layout(arm)
    m, th = M.gmodel(t.model), dict(t.th)
    sp = cal["spread"]["between_sd_log"]
    i = int(rng.integers(0, len(W["linear"])))
    lin = np.array(W["linear"][i], float)
    if not t.restart:
        lin[3:5] = 0.0
    z = rng.standard_normal(3)
    if "eta" in th:
        th["eta"] = float(np.clip(th["eta"] * np.exp(sp["eta"] * z[0]), 1e-9, 0.5))
    if "tau_r" in th:
        th["tau_r"] = float(np.clip(th["tau_r"] * np.exp(sp["tau_r"] * z[1]), 0.5, 1000.0))
    if th.get("G60", 0) > 0:
        th["G60"] = float(min(th["G60"] * np.exp(sp["eta"] * z[2] - sp["eta"] ** 2 / 2), 0.9))
    mu = S2._states(m, th, lay["brk"], lay["pos"]) @ lin
    e = D3.ar1_layout(1, lay["block"], np.array([W["sigma"][i]]), cal["rho_ar"], rng)[0]
    y = np.maximum(mu + e, 0.15)
    out = (lay["pos"] > 1) & (rng.random(len(y)) < cal["p_out"])
    y = np.where(out, y * np.exp(0.5 + np.abs(rng.normal(0.0, 0.5, len(y)))), y)
    return y.reshape(len(rests), L), dict(G60=th.get("G60", 0.0))


def session_rows(y: np.ndarray, rests: list[float], pattern: list[int], rng: np.random.Generator,
                 p_err: float = 0.04) -> list[dict]:
    """Key events of one session: y[b, j] is the time of the j-th correct sequence of block b."""
    rows, t = [], 1000.0 * float(rng.uniform(5, 15))                  # ms; the key check comes first
    pat = [str(k) for k in pattern]
    wrong = {k: [str(x) for x in range(1, 5) if str(x) != k] for k in pat}
    for b, r in enumerate(rests, 1):
        if b > 1:
            t += 1000.0 * r + float(rng.uniform(0.5, 20.0))           # rest plus screen-change delay
        rows.append(dict(block=b, event="block_start", key="", t_ms=t, rest=r))
        for yb in y[b - 1]:
            if rng.random() < p_err:                                   # a failed attempt before the sequence
                n_ok = int(rng.integers(0, len(pat) - 1))
                for k in pat[:n_ok] + [str(rng.choice(wrong[pat[n_ok]]))]:
                    t += 1000.0 * float(yb) / len(pat)
                    rows.append(dict(block=b, event="key", key=k, t_ms=t, rest=r))
            for k, f in zip(pat, rng.dirichlet(np.full(len(pat), 8.0))):
                t += 1000.0 * float(yb) * f
                rows.append(dict(block=b, event="key", key=k, t_ms=t, rest=r))
        rows.append(dict(block=b, event="block_end", key="", t_ms=t, rest=r))
    return rows


def simulate_sessions(out_dir: Path, n_per_arm: int, effect_ms: float = 50.0, family: str = "T2", seed: int = 1,
                      demo: bool = False) -> list[Path]:
    s = kit_schedule()
    t = D3.truth(family, effect_ms)
    rng = np.random.default_rng([seed, 8])
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for arm, rests in s["arms"].items():
        if demo:
            rests = s["demo"]["rests"]
        L = s["demo"]["seq_per_block"] if demo else s["seq_per_block"]
        for i in range(n_per_arm):
            y, _ = person_means(t, rests, L, rng)
            sess = f"sim{arm}x{i:03d}"
            meta = dict(kit_version="sim", schedule="demo" if demo else s["name"], session=sess,
                        started=f"2027-01-01T00:{i // 60:02d}:{i % 60:02d}.000Z", participant=f"simulated-{arm}-{i}",
                        arm=arm, arm_source="url", phase="task")
            rows = [dict(meta, block=r["block"], event=r["event"], key=r["key"], t_ms=f"{r['t_ms']:.2f}",
                         rest_scheduled_s=r["rest"]) for r in session_rows(y, rests, s["pattern"], rng)]
            f = out_dir / f"kit_{sess}.csv"
            pd.DataFrame(rows, columns=COLUMNS).to_csv(f, index=False)
            files.append(f)
    return files


def main(argv: list[str] | None = None) -> None:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("out", type=Path)
    a.add_argument("--n-per-arm", type=int, default=8)
    a.add_argument("--effect-ms", type=float, default=50.0)
    a.add_argument("--family", default="T2", choices=("T2", "W"))
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--demo", action="store_true")
    o = a.parse_args(argv)
    f = simulate_sessions(o.out, o.n_per_arm, o.effect_ms, o.family, o.seed, o.demo)
    print(f"wrote {len(f)} simulated session files to {o.out}")


if __name__ == "__main__":
    main()
