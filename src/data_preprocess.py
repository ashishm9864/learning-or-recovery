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
Convert the log to the common event table (``EVENT_COLS``; ``read_kit_csv`` for the browser
task in kit/task, ``read_onsets_csv`` for an onset log), then call ``events_to_sequences`` with
the target pattern and ``apply_qc`` with a minimum count. ``rest_before`` is then the measured
rest. ``src.kit_analysis`` does all of this and never writes to data/processed: new data stay out
of the published analyses.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
PATTERN = (4, 1, 3, 2, 4)
MAD_CUTOFF = 4.0
MIN_TRAIN = {"gupta_rickard_2024": 40, "gupta_rickard_2022": 40, "das_2025_exp1": 5, "das_2025_exp2": 5,
             "das_2025_exp3": 5, "das_2025_exp4": 5, "openneuro_ds006502": 40}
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


# Das Exp. 2 (online, PsychoPy .xlsx): only these columns are ever read. Everything else in the
# files (Prolific IDs, study/session IDs, free-text demographics, dates) is never loaded, so it
# cannot reach data/processed/ or results/. The sheet is read by position because sheet names
# contain Prolific IDs. Participants are labelled by the anonymous file name (see data_fetch).
DAS2_COLUMNS = ("Experiment_block", "key_press_timings", "Sequence_CommaSep", "expName")


def _das2_keys(row) -> tuple[np.ndarray, np.ndarray]:
    t = np.array(ast.literal_eval(row.key_press_timings), float) if isinstance(row.key_press_timings, str) else np.array([])
    k = ast.literal_eval(row.Sequence_CommaSep) if isinstance(row.Sequence_CommaSep, str) else []
    n = min(len(t), len(k))
    keys = np.array([int(x) if str(x) in ("1", "2", "3", "4") else -1 for x in k[:n]], int)
    return keys, t[:n]


def load_das2(log: dict) -> pd.DataFrame:
    """Das et al. 2025, Experiment 2 (online). Same design as Experiment 1.

    Every block's clock includes a 3 s countdown (tests) or the last 3 s of the rest (10 s
    training periods); practice runs from 3 s, as in the authors' analysis script, and keys
    pressed before that are not practice. No Breaks: the 30 s training period follows the
    20 s test without a pause (practice from 0 s), so the two are one 50 s block, as in
    Experiment 1. Rests: 10 s between training periods, 3 s countdown, 300 s + 3 s.
    """
    name = "das_2025_exp2"
    rows, counts = [], {"Breaks": 0, "NoBreaks": 0}
    tr = lambda b, r, ph: ([(b, 3.0)], r, ph)  # noqa: E731
    plans = {"Breaks": [tr("training_block_1", 0.0, "train"), *[tr(f"training_block_{i}", 10.0, "train") for i in (2, 3, 4)],
                        tr("training_block_5", 3.0, "train"), tr("test_1", 303.0, "test"),
                        *[tr(f"training_block_{i}", 10.0, "test") for i in (6, 7, 8)], tr("training_block_9", 3.0, "test"),
                        tr("test_2", 303.0, "test")],
             "NoBreaks": [([("training_block_1", 3.0), ("training_block_4", 0.0)], 0.0, "train"), tr("training_block_5", 3.0, "train"),
                          ([("test_1", 3.0), ("training_block_8", 0.0)], 303.0, "test"), tr("training_block_9", 3.0, "test"),
                          tr("test_2", 303.0, "test")]}
    for f in sorted((RAW / name).glob("*.xlsx")):
        d = pd.read_excel(f, sheet_name=0, usecols=lambda c: c in DAS2_COLUMNS)
        cond = "Breaks" if str(d.expName.dropna().iloc[0]).endswith("_Breaks") else "NoBreaks"
        counts[cond] += 1
        part = f"das2_{f.stem}"
        blk = {r.Experiment_block: r for r in d[d.Experiment_block.notna()].itertuples()}
        for b, (parts, rest, phase) in enumerate(plans[cond], 1):
            K, T, offset = [], [], 0.0
            for bname, start in parts:
                k, t = _das2_keys(blk[bname])
                ok = np.isfinite(t) & (t >= start)
                K.append(k[ok])
                T.append(t[ok] - start + offset)
                offset += (20.0 if bname.startswith(("training_block_1", "test_")) else 0.0)
            rows += [dict(dataset=name, condition=cond, participant=part, block=b, phase=phase, rest_before=rest, **r)
                     for r in scan_block(np.concatenate(K), np.concatenate(T), start=0.0)]
    log[name] = {c: dict(unique_ids=n, sessions=n) for c, n in counts.items()}
    return pd.DataFrame(rows, columns=COLS)


def scan_cued(cue: np.ndarray, key: np.ndarray, times: np.ndarray, start: float) -> list[dict]:
    """Cued sequences (Das Exps 3-4): five-key chunks aligned to the cue stream, as in the
    authors' script. A chunk is a correct sequence if every key matches its cue."""
    rows, last_ok = [], -1
    for c in range(len(key) // 5):
        sl = slice(5 * c, 5 * c + 5)
        if np.array_equal(key[sl], cue[sl]):
            t0 = start if c == 0 else times[5 * c - 1]
            rows.append(dict(pos=len(rows) + 1, y=times[5 * c + 4] - t0, first=not rows,
                             post_error=c != last_ok + 1, bad_keys=False))
            last_ok = c
    return rows


def load_das34(log: dict, exp: int) -> pd.DataFrame:
    """Das et al. 2025, Experiments 3 (advance information) and 4 (no advance information).

    Cued sequences (discrete sequence production), 10 trials of 10 s practice and 10 s rest.
    Group 1 repeats 4-1-3-2-4; group 2 never repeats a sequence. Only the keypress fields of
    the training trials are read; age, gender, handedness, consent and session date are not.
    """
    name = f"das_2025_exp{exp}"
    rows, counts = [], {"Repeating": 0, "Nonrepeating": 0}
    files = sorted((RAW / name).glob("*.mat"), key=lambda p: int("".join(filter(str.isdigit, p.stem))))
    for f in files:
        d = loadmat(f, squeeze_me=True, struct_as_record=False)["data"]
        cond = "Repeating" if int(d.Group) == 1 else "Nonrepeating"
        counts[cond] += 1
        part, r = f"das{exp}_{f.stem}", d.srt
        main = (np.atleast_1d(r.experiment) == 1) & (np.atleast_1d(r.condition_Training_Rest) == 1)
        for t in range(1, 11):
            m = main & (np.atleast_1d(r.trial) == t)
            if not m.any():
                continue
            cue, key = np.atleast_1d(r.printedkey)[m].astype(int), np.atleast_1d(r.key)[m].astype(int)
            rt, pt = np.atleast_1d(r.RT)[m].astype(float), np.atleast_1d(r.presentationtime)[m].astype(float)
            rows += [dict(dataset=name, condition=cond, participant=part, block=t, phase="train",
                          rest_before=0.0 if t == 1 else 10.0, **x) for x in scan_cued(cue, key, rt, pt[0])]
    log[name] = {c: dict(unique_ids=n, sessions=n) for c, n in counts.items()}
    return pd.DataFrame(rows, columns=COLS)


def load_ds006502(log: dict) -> pd.DataFrame:
    """OpenNeuro ds006502 (Bönstrup, Buch & Cohen; CC0): day-1 training run, 36 trials of 10 s
    practice of 4-1-3-2-4 with 10 s rests. Keys between StartPractice and StopPractice only."""
    name, rows, n = "openneuro_ds006502", [], 0
    for f in sorted((RAW / name).glob("*_events.tsv")):
        e = pd.read_csv(f, sep="\t", usecols=["onset", "event_type", "keypress_id", "trial_number"])
        e["trial_number"] = pd.to_numeric(e.trial_number, errors="coerce")
        n += 1
        part = f"on_{f.name.split('_')[0]}"
        for t, g in e.dropna(subset=["trial_number"]).groupby("trial_number"):
            st, sp = g[g.event_type == "StartPractice"].onset, g[g.event_type == "StopPractice"].onset
            if st.empty:
                continue
            t0 = float(st.iloc[0])
            t1 = float(sp.iloc[0]) if len(sp) else t0 + 10.0
            k = g[(g.event_type == "KeyDown") & (g.onset >= t0) & (g.onset <= t1)]
            keys = pd.to_numeric(k.keypress_id, errors="coerce").fillna(-1).astype(int).to_numpy()
            rows += [dict(dataset=name, condition="Training", participant=part, block=int(t), phase="train",
                          rest_before=0.0 if t == 1 else 10.0, **r)
                     for r in scan_block(keys, k.onset.to_numpy(float), start=t0)]
    log[name] = {"Training": dict(unique_ids=n, sessions=n)}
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


def apply_qc(d: pd.DataFrame, min_train: dict[str, int]) -> tuple[pd.DataFrame, list]:
    """Add the ``outlier``, ``first_outlier`` and ``use`` columns (in place) and list the
    participants with fewer usable training sequences than ``min_train[dataset]``."""
    raw = flag_outliers(d)
    d["outlier"] = raw & ~(d["first"] | d.post_error | d.bad_keys)
    # The same rule evaluated for first sequences (analysis_plan/01b): used only when first
    # sequences are scored as a sensitivity analysis; never part of the primary analysis.
    d["first_outlier"] = raw & d["first"]
    d["use"] = ~(d["first"] | d.post_error | d.bad_keys | d.outlier) & ~d.phase.str.contains("warmup")
    n = d[d.use & (d.phase == "train")].groupby(["dataset", "participant"]).size()
    n = n.reindex(pd.MultiIndex.from_frame(d[["dataset", "participant"]].drop_duplicates()), fill_value=0)
    drop = [p for (ds, p), v in n.items() if v < min_train[ds]]
    return d, drop


# ---------------------------------------------------------------------------------- new data: keypress and onset logs
# One common event table for every new source (the browser kit in kit/task/, a phone or
# guitar-timing pilot, a MIDI keyboard): one row per event with the columns
#   participant, condition, block (1-based), event ("block_start", "key" or "block_end"),
#   key (key, note or string label; key events only), t (s, one clock per participant),
#   rest_scheduled (s, the planned rest before the block; optional).
EVENT_COLS = ["participant", "condition", "block", "event", "key", "t", "rest_scheduled"]


def events_to_sequences(ev: pd.DataFrame, dataset: str, pattern: tuple = PATTERN) -> pd.DataFrame:
    """Event table -> sequence rows (``COLS`` plus ``rest_scheduled``), scored by ``scan_block``.

    Only keys between a block's start and end count; keys during rests are ignored. ``rest_before``
    is the measured pause: this block's start minus the previous block's end (0 for the first block).
    The block start is the "go" signal, so the first sequence includes the start latency, as in the
    other data sets.
    """
    pat = tuple(str(x) for x in pattern)
    rows = []
    for (p, c), g in ev.groupby(["participant", "condition"], sort=False):
        g = g.sort_values("t", kind="stable")
        starts = g[g.event == "block_start"].groupby("block").t.min()
        ends = g[g.event == "block_end"].groupby("block").t.max()
        sched = (g.dropna(subset=["rest_scheduled"]).groupby("block").rest_scheduled.first()
                 if "rest_scheduled" in g else pd.Series(dtype=float))
        prev_end = None
        for b in sorted(starts.index):
            t0 = float(starts[b])
            t1 = float(ends[b]) if b in ends.index else np.inf
            k = g[(g.event == "key") & (g.block == b) & (g.t >= t0) & (g.t <= t1)]
            rest = 0.0 if prev_end is None else max(0.0, t0 - prev_end)
            rs = float(sched[b]) if b in sched.index else np.nan
            rows += [dict(dataset=dataset, condition=c, participant=p, block=int(b), phase="train",
                          rest_before=round(rest, 4), rest_scheduled=rs, **r)
                     for r in scan_block(k.key.astype(str).to_numpy(), k.t.to_numpy(float), pattern=pat, start=t0)]
            prev_end = t1 if np.isfinite(t1) else (float(k.t.max()) if len(k) else t0)
    return pd.DataFrame(rows, columns=COLS + ["rest_scheduled"])


def read_kit_csv(path) -> pd.DataFrame:
    """One output file of the browser task (kit/task) -> event table.

    The raw participant label (which may be a recruitment ID) is kept only in memory, in
    ``participant``; ``src.kit_analysis`` replaces it with an anonymous code before writing anything.
    """
    k = pd.read_csv(path, dtype={"participant": str, "key": str, "session": str})
    k = k[(k.phase == "task") & k.event.isin(["block_start", "key", "block_end"])]    # not the key check or rests
    return pd.DataFrame(dict(participant=k.participant, condition="arm" + k.arm.astype(int).astype(str),
                             block=k.block.astype(int), event=k.event, key=k.key.fillna(""), t=k.t_ms / 1000.0,
                             rest_scheduled=k.rest_scheduled_s, session=k.session, started=k.started))


def read_onsets_csv(path, condition: str = "pilot") -> pd.DataFrame:
    """A phone, guitar or MIDI-keyboard onset log -> event table.

    Columns: participant, block, event ("block_start", "onset" or "block_end"), t (s), id (the
    note, string or key of each onset); optional: condition, rest_scheduled. Write ``block_start``
    at the real start of playing (the go signal) and ``block_end`` when the player stops, so that
    the measured rests are correct.
    """
    o = pd.read_csv(path, dtype={"participant": str, "id": str})
    return pd.DataFrame(dict(participant=o.participant, condition=o.get("condition", condition),
                             block=o.block.astype(int), event=o.event.replace({"onset": "key"}),
                             key=o["id"].fillna(""), t=o.t.astype(float),
                             rest_scheduled=o.get("rest_scheduled", np.nan)))


def preprocess() -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    log: dict = {}
    d = pd.concat([load_gupta_rickard("gupta_rickard_2024", log),
                   load_gupta_rickard("gupta_rickard_2022", log), load_das(log),
                   load_das2(log), load_das34(log, 3), load_das34(log, 4), load_ds006502(log)], ignore_index=True)
    d, drop = apply_qc(d, MIN_TRAIN)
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
