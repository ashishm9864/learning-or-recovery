"""Who was excluded from Das Exp. 1, and why (descriptive; second external review, item 6).

Counts per person over the training blocks: correct sequences, usable (scored) sequences, sequences that
followed an error, and the time per sequence.
Writes results/review2_exclusions.json. No identifier is written."""
from __future__ import annotations

import pandas as pd

from .config import save_json
from .data_preprocess import apply_qc, load_das

MIN = 5                                        # the rule of data_preprocess for Das Exp. 1


def main() -> None:
    d, _ = apply_qc(load_das({}), {"das_2025_exp1": 0})
    tr = d[d.phase.str.startswith("train")]
    g = tr.groupby("participant").agg(correct=("pos", "size"), usable=("use", "sum"), after_error=("post_error", "sum"), seconds=("y", "median"))
    g = g.reindex(d.participant.unique())
    g[["correct", "usable", "after_error"]] = g[["correct", "usable", "after_error"]].fillna(0).astype(int)
    out, ok = g[g.usable < MIN], g[g.usable >= MIN]
    s = lambda x: dict(n=len(x), usable_median=float(x.usable.median()), usable_max=int(x.usable.max()), correct_median=float(x.correct.median()),
                       seconds_median=float(x.seconds.median()), share_after_error=float(x.after_error.sum() / x.correct.sum()))
    r = dict(minimum=MIN, excluded=s(out), kept=s(ok), n_all=len(g), n_with_any_scored=int((d.groupby("participant").use.sum() > 0).sum()))
    save_json("review2_exclusions.json", r)
    print(r)


if __name__ == "__main__":
    main()
