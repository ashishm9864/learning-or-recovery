"""Parse raw keypress files into one tidy sequence-level table, with explicit QC flags.

Output: data/processed/sequences.csv, one row per correctly completed 4-1-3-2-4 sequence:

    dataset, condition, participant   identifiers (participant is unique across files)
    block, phase                      1-based block; warmup / train / test
    rest_before                       scheduled rest (s) before the block
    pos                               1-based position among correct sequences in the block
    y                                 completion time (s): sum of the five key intervals
    first, post_error, bad_keys, outlier    QC flags

Rules (a flagged sequence still advances practice, it only leaves the likelihood):
  first       first correct sequence of a block: contains start latency / warm-up
  post_error  an error key immediately precedes it, so its first interval includes recovery
  bad_keys    the source labels do not give exactly five correct keys
  outlier     |log y - block median| > 4 scaled MADs. The MAD is computed per participant
              and phase, so test data never influence the treatment of training data.
  first_outlier  the same rule evaluated for first sequences (sensitivity analysis only,
              analysis_plan/01b); first sequences are never scored in the primary analysis.
Participants with fewer than 40 usable training sequences are excluded (fewer than 5 for Das,
where only 70 s of practice precede the first 5 min break; Das data are therefore analysed with
dynamics pooled across participants and never with individual fits).

Adding a new dataset (e.g. a phone / keyboard guitar-timing pilot)
------------------------------------------------------------------
Write a loader that yields, for every block, the key identities and key times, call
``scan_block`` with the target pattern and append the rows with ``rest_before`` set to the
real rest durations. Everything downstream only uses the columns listed above.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
PATTERN = (4, 1, 3, 2, 4)
MAD_CUTOFF = 4.0
MIN_TRAIN = {"gupta_rickard_2024": 40, "gupta_rickard_2022": 40, "das_2025_exp1": 5}
COLS = ["dataset", "condition", "participant", "block", "phase", "rest_before", "pos", "y",
        "first", "post_error", "bad_keys"]


def scan_block(keys: np.ndarray, times: np.ndarray, pattern: tuple = PATTERN,
               start: float = 0.0) -> list[dict]:
    """Greedy left-to-right, non-overlapping scan for correct sequences.

    ``times`` are key times in s; ``start`` is the block onset on the same clock. y runs
    from the preceding key (or block onset) to the last key of the sequence.
    """
    L, i, rows, last_end = len(pattern), 0, [], -1
    while i + L <= len(keys):
        if tuple(keys[i:i + L]) == tuple(pattern):
            t0 = start if i == 0 else times[i - 1]
            rows.append(dict(pos=len(rows) + 1, y=times[i + L - 1] - t0, first=not rows,
                             post_error=i != last_end + 1, bad_keys=False))
            last_end = i + L - 1
            i += L
        else:
            i += 1
    return rows


def _gr_blocks(dataset: str, cond: str) -> dict[int, tuple[str, float]]:
    """Block -> (phase, scheduled rest before it), read from the authors' task source.

    M: 12 long training blocks; S: 36 short ones. Block 1 is a 10 s warm-up, a 300 s
    addition task precedes the test, and 2022 adds a 10 s warm-up before the test.
    """
    brk = float(cond[1:])
    n_train, n_test = (12, 2) if cond[0] == "M" else (36, 6)
    out = {1: ("warmup", 0.0)}
    out.update({b: ("train", brk) for b in range(2, n_train + 2)})
    b = n_train + 2
    if dataset == "gupta_rickard_2022":
        out[b] = ("test_warmup", 300.0)
        out.update({b + j: ("test", brk) for j in range(1, n_test + 1)})
    else:
        out.update({b + j: ("test", 300.0 if j == 0 else brk) for j in range(n_test)})
    return out


def load_gupta_rickard(dataset: str, log: dict) -> pd.DataFrame:
    rows, counts = [], {}
    for cond in ("S10", "S30", "M10", "M30"):
        d = pd.read_csv(RAW / dataset / f"br{cond}RT.csv", low_memory=False)
        tcol = next(c for c in d.columns if c.startswith("total"))  # 2024 header: totalMixe
        # IDs are random 4-digit numbers. If the trial counter restarts within an ID, a second
        # session was stored under the same ID (2022 S10 has one case; the authors' script also
        # divides by 44 although only 43 IDs are present). Each session is one participant.
        d["session"] = ((d.trial < d.trial.shift()) & (d.ID == d.ID.shift())).groupby(d.ID).cumsum()
        multi = d.groupby("ID").session.max() > 0
        sched = _gr_blocks(dataset, cond)
        units = d.groupby(["ID", "session"], sort=True)
        counts[cond] = dict(unique_ids=int(d.ID.nunique()), sessions=int(units.ngroups),
                            keypresses=int(len(d)))
        for (pid, ses), g in units:
            part = f"{dataset[-4:]}_{cond}_{pid}" + (f"_s{int(ses) + 1}" if multi[pid] else "")
            for b, t in g.groupby("trial", sort=True):
                phase, rest = sched[int(b)]
                time = t[tcol].to_numpy(float) / 1000.0
                if dataset == "gupta_rickard_2022":
                    keys = pd.to_numeric(t.keyPress, errors="coerce").fillna(-1).astype(int)
                    got = scan_block(keys.to_numpy(), time)
                else:   # one 2024 file has no keyPress column: use the authors' labels
                    got, ok = [], t.keyCorrect.to_numpy() == 1
                    lab, prev = t.seqComp.to_numpy(), np.r_[0.0, time[:-1]]
                    for s in np.unique(lab[ok]):
                        j = np.flatnonzero(ok & (lab == s))
                        contiguous = len(j) == 5 and j[-1] - j[0] == 4
                        got.append(dict(pos=len(got) + 1, y=time[j[-1]] - prev[j[0]], first=not got,
                                        post_error=j[0] > 0 and not ok[j[0] - 1],
                                        bad_keys=not contiguous))
                rows += [dict(dataset=dataset, condition=cond, participant=part, block=int(b),
                              phase=phase, rest_before=rest, **r) for r in got]
    log[dataset] = counts
    return pd.DataFrame(rows, columns=COLS)


def load_das(log: dict) -> pd.DataFrame:
    """Das et al. 2025, Experiment 1. Group 1 trained with 10 s breaks, group 2 without.

    With breaks: 20 s, 3 x (10 s rest + 10 s), 3 s countdown, 20 s test, 300 s; then again,
    ending with a 20 s test. Without: 50 s, 3 s, 20 s test, 300 s; 50 s, 3 s, 20 s; 300 s; 20 s.
    """
    codes = {74: 4, 70: 1, 90: 3, 84: 2}
    rows, counts, name = [], {"Breaks": 0, "NoBreaks": 0}, "das_2025_exp1"
    files = sorted((RAW / name).glob("*.mat"), key=lambda p: int("".join(filter(str.isdigit, p.stem))))
    for f in files:
        d = loadmat(f, squeeze_me=True, struct_as_record=False)["data"]
        cond = "Breaks" if int(d.Group) == 1 else "NoBreaks"
        counts[cond] += 1
        part, plan = f"das1_{f.stem}", []       # (field, trial, onset on field clock, rest, phase)
        train = lambda fld: [(fld, t, 20.0 * (t - 1), 10.0, "train") for t in (1, 2, 3)]  # noqa: E731
        if cond == "Breaks":
            plan = [("training0", 1, 0.0, 0.0, "train"), *train("training"),
                    ("test0", 1, 0.0, 3.0, "train"), ("test1", 1, 0.0, 303.0, "test"),
                    *[(a, t, o, r, "test") for a, t, o, r, _ in train("training2")],
                    ("test2", 1, 0.0, 3.0, "test"), ("test3", 1, 0.0, 303.0, "test")]
        else:
            plan = [("training", 1, 0.0, 0.0, "train"), ("test0", 1, 0.0, 3.0, "train"),
                    ("test1", 1, 0.0, 303.0, "test"), ("test2", 1, 0.0, 3.0, "test"),
                    ("test3", 1, 0.0, 303.0, "test")]
        for b, (fld, t, onset, rest, phase) in enumerate(plan, 1):
            s = getattr(d, fld)
            tr, co, key, rt = (np.atleast_1d(getattr(s, a)) for a in ("trial", "condition", "key", "RT"))
            key = key[: len(rt)]                 # Finaldata83/test3 has one trailing untimed key
            m = (tr == t) & (co == 1)            # condition 2 = keys pressed during rest
            keys = np.array([codes.get(int(k), -1) for k in key[m]], int)
            rows += [dict(dataset=name, condition=cond, participant=part, block=b, phase=phase,
                          rest_before=rest, **r)
                     for r in scan_block(keys, rt[m].astype(float), start=onset)]
    log[name] = {c: dict(unique_ids=n, sessions=n) for c, n in counts.items()}
    return pd.DataFrame(rows, columns=COLS)


def flag_outliers(d: pd.DataFrame, cutoff: float = MAD_CUTOFF) -> pd.Series:
    """Log-scale MAD rule within participant and phase, around the block median."""
    base = ~(d["first"] | d.post_error | d.bad_keys) & (d.y > 0)
    ly = np.log(d.y.where(d.y > 0))
    g = [d.participant, d.block]
    dev = ly - ly.where(base).groupby(g).transform("median")
    ph = [d.participant, d.phase.str.startswith("test")]
    mad = 1.4826 * dev.where(base).abs().groupby(ph).transform("median")
    return (dev.abs() > cutoff * mad) | dev.isna() | ~(d.y > 0)


def preprocess() -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    log: dict = {}
    d = pd.concat([load_gupta_rickard("gupta_rickard_2024", log),
                   load_gupta_rickard("gupta_rickard_2022", log), load_das(log)], ignore_index=True)
    raw = flag_outliers(d)
    d["outlier"] = raw & ~(d["first"] | d.post_error | d.bad_keys)
    # The same rule evaluated for first sequences (analysis_plan/01b): used only when first
    # sequences are scored as a sensitivity analysis; never part of the primary analysis.
    d["first_outlier"] = raw & d["first"]
    d["use"] = ~(d["first"] | d.post_error | d.bad_keys | d.outlier) & ~d.phase.str.contains("warmup")
    n = d[d.use & (d.phase == "train")].groupby(["dataset", "participant"]).size()
    n = n.reindex(pd.MultiIndex.from_frame(d[["dataset", "participant"]].drop_duplicates()), fill_value=0)
    drop = [p for (ds, p), v in n.items() if v < MIN_TRAIN[ds]]
    summary = {}
    for (ds, c), g in d.groupby(["dataset", "condition"], sort=False):
        s = log[ds][c]
        main = ~g.phase.str.contains("warmup")
        s.update(n_parsed=int(g.participant.nunique()),
                 n_excluded=int(len(set(g.participant) & set(drop))),
                 n_analysed=int(len(set(g.participant) - set(drop))),
                 sequences=int(main.sum()),
                 **{f"pct_{k}": round(100 * float(g[k][main].mean()), 2)
                    for k in ("first", "post_error", "bad_keys", "outlier", "use")},
                 pct_first_outlier_of_first=round(100 * float(g.first_outlier[main & g["first"]].mean()), 2),
                 median_y_s=round(float(g.y[g.use].median()), 4))
        summary.setdefault(ds, {})[c] = s
    d = d[~d.participant.isin(drop)]
    d.to_csv(OUT / "sequences.csv", index=False, float_format="%.4f")
    (OUT / "qc_summary.json").write_text(json.dumps(
        dict(rules=dict(mad_cutoff=MAD_CUTOFF, min_train=MIN_TRAIN), groups=summary), indent=1))
    return d


if __name__ == "__main__":
    preprocess()
    print((OUT / "qc_summary.json").read_text())
