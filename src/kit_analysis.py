"""Task 8: the pre-registered analysis of the browser task (docs/preregistration.md).

    python -m src.kit_analysis DATA_DIR [--out DIR] [--B 1000] [--B-max 4000] [--B-ri1 200] [--ci 500]
                               [--jobs N] [--seed 2027] [--allow-demo]

DATA_DIR holds the CSV files written by kit/task (one per session). Steps:
  1. Load every file; replace the participant label (a hash of a recruitment ID) by an anonymous
     code in memory; keep only the first session of a participant; drop demo and incomplete sessions.
  2. Score sequences with the project's rules (src/data_preprocess: scan_block, apply_qc) and
     exclude participants with fewer than MIN_USABLE usable sequences.
  3. Primary test: group mean per arm, dynamics shared across arms, linear terms per arm; the
     likelihood ratio of Hyb_RI2_R1 against On_RI2_R1 (src.simulate2.test_pairs, the test whose
     power Task 3 computed). Its null distribution comes from simulating the fitted no-offline model
     with realistic people (each person's own linear terms and noise, person spread in learning rate
     and RI time constant, AR(1) noise, the person's own missing sequences), as in src.bootstrap4.
     B null data sets; if the Monte Carlo 95% interval of p contains 0.05, B is raised to B_max.
  4. Estimate: G60 and the gain in ms from the hybrid fit, with a 95% interval from resampling
     participants within arms.
  5. Secondary: the same test with one-timescale RI (B_ri1 null data sets, no extension).
Writes kit_report.md, kit_results.json, kit_sequences.csv (anonymous) and checkpoints to --out.
Nothing is written to data/ or results/: new data stay out of the published analyses.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from . import bootstrap4 as B4
from . import data_preprocess as DP
from . import models as M
from . import simulate2 as S2
from .config import N_JOBS
from .kit_build import KIT

DATASET = "kit"
MIN_USABLE = 40                 # usable sequences per participant (the project's rule for training data)
ALPHA = 0.05
PAIRS = {"RI2": ("On_RI2_R1", "Hyb_RI2_R1"), "RI1": ("On_RI1_R1", "Hyb_RI1_R1")}
FIT_ON = dict(n_starts=2, retry=False, n_screen=20)
DEFAULTS = dict(B=1000, B_max=4000, B_ri1=200, ci=500)   # the pre-registered numbers (docs/preregistration.md)


# ---------------------------------------------------------------------------------- loading
def load_sessions(folder: Path, allow_demo: bool = False) -> tuple[pd.DataFrame, dict]:
    """All session files -> one event table with anonymous participant codes, plus a log."""
    files = sorted(Path(folder).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no CSV files in {folder}")
    raw = []
    for f in files:
        ev = DP.read_kit_csv(f)
        k = pd.read_csv(f, usecols=["schedule"], nrows=1)
        ev["schedule"] = str(k.schedule.iloc[0])
        raw.append(ev)
    ev = pd.concat(raw, ignore_index=True)
    log = dict(files=len(files))
    if not allow_demo:
        log["demo_sessions_dropped"] = int(ev[ev.schedule == "demo"].session.nunique())
        ev = ev[ev.schedule != "demo"]
    first = ev.groupby(["participant", "session"]).started.first().reset_index().sort_values("started")
    keep = set(first.drop_duplicates("participant").session)
    log["repeat_sessions_dropped"] = int(ev.session.nunique() - len(keep))
    ev = ev[ev.session.isin(keep)].copy()
    n_blocks = ev[ev.event == "block_start"].groupby("participant").block.max()
    full = int(n_blocks.max()) if len(n_blocks) else 0
    short = set(n_blocks[n_blocks < full].index)
    log["incomplete_sessions_dropped"] = len(short)
    ev = ev[~ev.participant.isin(short)].copy()
    log["n_blocks"] = full
    code = {p: f"K{i:03d}" for i, p in enumerate(sorted(ev.participant.unique()), 1)}
    ev["participant"] = ev.participant.map(code)                       # the label never leaves memory
    return ev.drop(columns=["session", "started", "schedule"]), log


def score(ev: pd.DataFrame, pattern: tuple) -> tuple[pd.DataFrame, list]:
    d = DP.events_to_sequences(ev, DATASET, pattern)
    d, drop = DP.apply_qc(d, {DATASET: MIN_USABLE})
    return d, [p for p in drop]


# ---------------------------------------------------------------------------------- series
def arm_layouts(ev: pd.DataFrame, L: int) -> dict[str, dict]:
    """Scheduled rest before each block, per arm (the same for everyone in an arm)."""
    out = {}
    st = ev[ev.event == "block_start"]
    for arm, g in st.groupby("condition"):
        rests = g.groupby("block").rest_scheduled.median().sort_index()
        lens = [L] * len(rests)
        brk = M.make_breaks(lens, list(rests.iloc[1:]))
        out[arm] = dict(brk=brk, block=np.repeat(rests.index.to_numpy(float), L),
                        pos=np.tile(np.arange(1, L + 1, dtype=float), len(rests)), n_blocks=len(rests))
    return out


def person_series(d: pd.DataFrame, lay: dict, L: int) -> dict[str, M.Data]:
    """One series per person on the arm grid (blocks x L positions); unused cells have weight 0."""
    out = {}
    for p, g in d.groupby("participant"):
        g = g[(g.pos <= L) & g.use]
        y = np.full(len(lay["brk"]), np.nan)
        idx = ((g.block.astype(int) - 1) * L + g.pos.astype(int) - 1).to_numpy()
        y[idx] = g.y.to_numpy(float)
        out[p] = M.Data(lay["brk"], y, None, lay["block"], str(p), lay["pos"])
    return out


def group_mean(S: list[M.Data]) -> M.Data:
    """As src.simulate2.group_data: mean over people; weight = share of people with a usable value."""
    Y = np.array([np.where(s.w > 0, s.y, np.nan) for s in S])
    cnt = np.isfinite(Y).sum(0)
    with np.errstate(all="ignore"):
        ybar = np.where(cnt > 0, np.nansum(Y, 0) / np.maximum(cnt, 1), np.nan)
    s0 = S[0]
    return M.Data(s0.brk, ybar, cnt / len(S), s0.block, pos=s0.pos)


# ---------------------------------------------------------------------------------- null model and simulation
def null_fit(arms: dict[str, list[M.Data]], pair: str, seed: int, start: dict) -> dict:
    """Pooled no-offline fit to every person (precision-weighted, as src.bootstrap4.observed)."""
    names = sorted(arms)
    S = [s for a in names for s in arms[a]]
    on = B4._gm(PAIRS[pair][0])
    f = M.gfit_all([on], B4.reweight(S), "time", seed=seed, extra_seeds={on.name: [start]}, **FIT_ON)[on.name]
    sig, xs, ys = [], [], []
    for j, s in enumerate(S):
        e = np.where(s.w > 0, s.y - f.predict(s, j), np.nan)
        sd = float(np.sqrt(np.nanmean(e**2)))
        sig.append(sd)
        z = e / sd
        ok = np.isfinite(z[1:]) & np.isfinite(z[:-1]) & (s.block[1:] == s.block[:-1])
        xs.append(z[:-1][ok])
        ys.append(z[1:][ok])
    rho = float(np.corrcoef(np.concatenate(xs), np.concatenate(ys))[0, 1])
    k, out = 0, {}
    for a in names:
        n = len(arms[a])
        out[a] = dict(theta=f.theta, linear=f.linear[k:k + n], sigma=sig[k:k + n], rho_ar=rho)
        k += n
    return dict(arms=out, theta=f.theta, rho_ar=rho)


def _null_job(a: tuple) -> list[float]:
    arms, nf, pair, b0, b1, seed = a
    out = []
    for b in range(b0, b1):
        rng = np.random.default_rng([seed, 81, b, int(pair == "RI2")])
        data = [group_mean(B4.simulate_null(arms[k], nf["arms"][k], pair, True, rng)) for k in sorted(arms)]
        r, _ = S2.test_pairs(data, seed + b, pairs=(pair,))
        out.append(float(r[f"lr_{pair}"]))
    return out


def _ci_job(a: tuple) -> list[tuple[float, float]]:
    arms, b0, b1, seed = a
    hyb = B4._gm("Hyb_RI2_R1")
    out = []
    for b in range(b0, b1):
        rng = np.random.default_rng([seed, 82, b])
        data = [group_mean([arms[k][i] for i in rng.integers(0, len(arms[k]), len(arms[k]))]) for k in sorted(arms)]
        f = M.gfit_all([hyb], data, "time", seed=seed + b, **S2.FIT)[hyb.name]
        out.append((float(f.theta["G60"]), S2.gain_ms_hat(f, data)))
    return out


def _run(fn, jobs: list[tuple], n_jobs: int, ckpt: Path, tag: str) -> list:
    """Run chunks in parallel; each chunk is checkpointed so a restart resumes where it stopped."""
    ckpt.mkdir(parents=True, exist_ok=True)
    out, todo = {}, []
    for j in jobs:
        f = ckpt / f"{tag}_{j[-3]}_{j[-2]}.json"
        if f.exists():
            out[j[-3]] = json.loads(f.read_text())
        else:
            todo.append(j)
    if todo:
        def keep(j, r):
            (ckpt / f"{tag}_{j[-3]}_{j[-2]}.json").write_text(json.dumps(r))
            out[j[-3]] = r
        if n_jobs <= 1 or len(todo) == 1:
            for j in todo:
                keep(j, fn(j))
        else:
            with ProcessPoolExecutor(max_workers=n_jobs) as ex:
                for j, r in zip(todo, ex.map(fn, todo)):
                    keep(j, r)
    return [x for k in sorted(out) for x in out[k]]


def chunks(b0: int, b1: int, size: int = 25) -> list[tuple[int, int]]:
    return [(a, min(a + size, b1)) for a in range(b0, b1, size)]


def mc_interval(n_exceed: int, B: int) -> tuple[float, float]:
    lo = float(beta.ppf(0.025, n_exceed, B - n_exceed + 1)) if n_exceed > 0 else 0.0
    hi = float(beta.ppf(0.975, n_exceed + 1, B - n_exceed)) if n_exceed < B else 1.0
    return lo, hi


def calibrated_test(arms, data, pair, B, B_max, seed, n_jobs, ckpt) -> dict:
    obs, fits = S2.test_pairs(data, seed, pairs=(pair,))
    nf = null_fit(arms, pair, seed, fits[PAIRS[pair][0]].theta)
    lrs, Bnow = [], 0
    for target in (B, B_max):
        if target <= Bnow:
            continue
        lrs += _run(_null_job, [(arms, nf, pair, a, b, seed) for a, b in chunks(Bnow, target)], n_jobs, ckpt, f"null_{pair}")
        Bnow = target
        ne = int(sum(x >= obs[f"lr_{pair}"] for x in lrs))
        lo, hi = mc_interval(ne, Bnow)
        if not (lo <= ALPHA <= hi):
            break
    p = (1 + ne) / (Bnow + 1)
    return dict(pair=pair, lr=obs[f"lr_{pair}"], G60=obs[f"G60_{pair}"], gain_ms=obs[f"ms_{pair}"],
                restarts_agree=obs[f"agree_{pair}"], B=Bnow, n_exceed=ne, p=p, p_mc_lo=lo, p_mc_hi=hi,
                null_lr_q95=float(np.quantile(lrs, 0.95)), null_theta=nf["theta"], null_rho_ar=nf["rho_ar"])


# ---------------------------------------------------------------------------------- report
def verdict(t: dict) -> str:
    if t["p_mc_hi"] < ALPHA:
        return "rejected"
    if t["p_mc_lo"] > ALPHA:
        return "not rejected"
    return "undecided within Monte Carlo error"


def report(res: dict) -> str:
    q, pr = res["qc"], res["primary"]
    lines = [
        "# Decisive experiment: pre-registered analysis",
        "",
        "Generated by `src/kit_analysis.py`. Plan: `docs/preregistration.md`.",
        "",
        "## Data",
        "",
        f"- Files: {q['files']}; demo sessions dropped: {q.get('demo_sessions_dropped', 0)}; repeat sessions dropped: "
        f"{q['repeat_sessions_dropped']}; incomplete sessions dropped: {q['incomplete_sessions_dropped']}.",
        f"- Participants per arm (analysed / excluded for fewer than {MIN_USABLE} usable sequences): "
        + "; ".join(f"{a}: {v['analysed']} / {v['excluded']}" for a, v in q["arms"].items()) + ".",
        f"- Usable sequences: {100 * q['frac_use']:.1f}% of all correct sequences; median sequence time {q['median_y_s']:.3f} s; "
        f"blocks ended by the {q['max_block_s']:g} s limit: {q['timed_out_blocks']}.",
        f"- Measured minus scheduled rest: median {1000 * q['rest_dev_median_s']:.0f} ms, largest {1000 * q['rest_dev_max_s']:.0f} ms.",
        "",
        "## Primary test (two-timescale RI)",
        "",
        f"- Likelihood ratio, Hyb_RI2_R1 against On_RI2_R1: {pr['lr']:.2f}.",
        f"- Calibrated p = {pr['p']:.4f} from B = {pr['B']} simulated no-offline data sets "
        f"({pr['n_exceed']} at or above the observed value); Monte Carlo 95% interval [{pr['p_mc_lo']:.4f}, {pr['p_mc_hi']:.4f}].",
        f"- Verdict at alpha = {ALPHA}: **the model without offline learning is {verdict(pr)}**.",
        f"- G60 = {pr['G60']:.3f} (95% interval {res['ci']['G60'][0]:.3f} to {res['ci']['G60'][1]:.3f}); gain over a 60 s rest "
        f"{pr['gain_ms']:.0f} ms (95% interval {res['ci']['ms'][0]:.0f} to {res['ci']['ms'][1]:.0f}; one-sided 95% upper limit "
        f"{res['ci']['ms_upper95']:.0f} ms), from {res['ci']['n']} resamples of participants within arms.",
        "",
        "## Secondary test (one-timescale RI)",
        "",
    ]
    se = res.get("secondary")
    if se:
        lines.append(f"- Likelihood ratio {se['lr']:.2f}; calibrated p = {se['p']:.4f} (B = {se['B']}; Monte Carlo interval "
                     f"[{se['p_mc_lo']:.4f}, {se['p_mc_hi']:.4f}]).")
    else:
        lines.append("- Not run.")
    lines += ["", "## Reading the result", "",
              "A rejection means that performance after rests improves by more than online learning, two-timescale "
              "recovery from reactive inhibition and the restart terms can explain. It does not by itself show "
              "consolidation in the brain. The estimated gain and its interval are descriptive: in simulations this estimate "
              "is too low (docs/preregistration.md, Sample size rationale), so the upper limit must not be read as a bound "
              "on the gain. A non-rejection is therefore absence of evidence, not evidence that the gain is small.", ""]
    return "\n".join(lines)


def analyse(folder: Path, out: Path, B: int = DEFAULTS["B"], B_max: int = DEFAULTS["B_max"], B_ri1: int = DEFAULTS["B_ri1"],
            n_ci: int = DEFAULTS["ci"],
            n_jobs: int = N_JOBS, seed: int = 2027, allow_demo: bool = False, secondary: bool = True) -> dict:
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    ev, log = load_sessions(folder, allow_demo)
    pattern = tuple(DP.PATTERN)
    d, drop = score(ev, pattern)
    L = int(d.groupby(["participant", "block"]).pos.max().median())
    lays = arm_layouts(ev, L)
    st = ev[ev.event.isin(["block_start", "block_end"])].pivot_table(index=["participant", "block"], columns="event", values="t")
    dev = []
    for (p, b), r in st.iterrows():
        if b > 1 and (p, b - 1) in st.index:
            sched = ev[(ev.participant == p) & (ev.block == b) & (ev.event == "block_start")].rest_scheduled.iloc[0]
            dev.append(r.block_start - st.loc[(p, b - 1), "block_end"] - sched)
    n_seq = d.groupby(["participant", "block"]).size()
    keep = d[~d.participant.isin(drop)]
    arms = {}
    for a, g in keep.groupby("condition"):
        arms[a] = list(person_series(g, lays[a], L).values())
    q = dict(log, arms={a: dict(analysed=int(keep[keep.condition == a].participant.nunique()),
                                excluded=int(d[(d.condition == a) & d.participant.isin(drop)].participant.nunique()))
                        for a in sorted(lays)},
             frac_use=float(d.use.mean()), median_y_s=float(d.y[d.use].median()),
             timed_out_blocks=int((n_seq < L).sum()), max_block_s=float(KIT["max_block_s"]),
             rest_dev_median_s=float(np.median(np.abs(dev))) if dev else 0.0,
             rest_dev_max_s=float(np.max(np.abs(dev))) if dev else 0.0)
    data = [group_mean(arms[a]) for a in sorted(arms)]
    fp = zlib.crc32(np.concatenate([np.r_[s.y, s.w] for a in sorted(arms) for s in arms[a]]).tobytes() + str(seed).encode())
    ck = out / "ckpt" / f"{fp:08x}"                   # checkpoints belong to these data and this seed only
    prim = calibrated_test(arms, data, "RI2", B, B_max, seed, n_jobs, ck)
    ci = _run(_ci_job, [(arms, a, b, seed) for a, b in chunks(0, n_ci)], n_jobs, ck, "ci") if n_ci > 0 else []
    g, ms = np.array([c[0] for c in ci] or [np.nan]), np.array([c[1] for c in ci] or [np.nan])
    res = dict(qc=q, primary=prim, verdict=verdict(prim),
               ci=dict(n=len(ci), G60=[float(np.quantile(g, 0.025)), float(np.quantile(g, 0.975))],
                       ms=[float(np.quantile(ms, 0.025)), float(np.quantile(ms, 0.975))], ms_upper95=float(np.quantile(ms, 0.95))))
    if secondary:
        res["secondary"] = calibrated_test(arms, data, "RI1", B_ri1, B_ri1, seed, n_jobs, ck)
    res["seconds"] = round(time.time() - t0, 1)
    keep_cols = DP.COLS + ["rest_scheduled", "outlier", "use"]
    d.assign(excluded=d.participant.isin(drop))[keep_cols + ["excluded"]].to_csv(out / "kit_sequences.csv", index=False,
                                                                                  float_format="%.4f")
    (out / "kit_results.json").write_text(json.dumps(res, indent=1, default=float))
    (out / "kit_report.md").write_text(report(res))
    return res


def main(argv: list[str] | None = None) -> int:
    a = argparse.ArgumentParser(description="Pre-registered analysis of the browser-task files (Task 8).")
    a.add_argument("data", type=Path)
    a.add_argument("--out", type=Path, default=None)
    a.add_argument("--B", type=int, default=DEFAULTS["B"])
    a.add_argument("--B-max", type=int, default=DEFAULTS["B_max"])
    a.add_argument("--B-ri1", type=int, default=DEFAULTS["B_ri1"])
    a.add_argument("--ci", type=int, default=DEFAULTS["ci"])
    a.add_argument("--jobs", type=int, default=N_JOBS)
    a.add_argument("--seed", type=int, default=2027)
    a.add_argument("--allow-demo", action="store_true")
    a.add_argument("--no-secondary", action="store_true")
    o = a.parse_args(argv)
    out = o.out or o.data / "analysis"
    res = analyse(o.data, out, o.B, o.B_max, o.B_ri1, o.ci, o.jobs, o.seed, o.allow_demo, not o.no_secondary)
    print((out / "kit_report.md").read_text())
    print(f"done in {res['seconds']} s; files in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
