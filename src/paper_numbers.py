"""Collect every number the manuscript quotes into results/paper_numbers.json.

Rule (CLAUDE.md §4): the paper never contains a typed-in result. Each entry here is read from a
results file by code and records that file as its source. The manuscript reads this JSON.

Entry format: key -> {"value": number or text, "source": results file, "note": what it is}.
Keys are dotted: <task>.<topic>.<detail>. Later tasks append their own sections.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import RESULTS

OUT = RESULTS / "paper_numbers.json"
SHORT = {"gupta_rickard_2024": "gr2024", "gupta_rickard_2022": "gr2022", "das_2025_exp1": "das1",
         "das_2025_exp2": "das2", "das_2025_exp3": "das3", "das_2025_exp4": "das4", "openneuro_ds006502": "ds006502",
         "das_2025_exp3_repeating": "das3rep", "das_2025_exp3_nonrepeating": "das3nonrep",
         "das_2025_exp4_repeating": "das4rep", "das_2025_exp4_nonrepeating": "das4nonrep"}
LABEL_SHORT = {"Das 1": "das1", "Das 2": "das2", "ds006502": "ds006502", "Das 3 rep": "das3rep", "Das 3 nonrep": "das3nonrep",
               "Das 4 rep": "das4rep", "Das 4 nonrep": "das4nonrep"}
VSHORT = {"first not scored": "not_scored", "first scored": "scored", "first scored + rule": "scored_rule"}


class Numbers:
    def __init__(self) -> None:
        self.d: dict[str, dict] = {}

    def add(self, key: str, value, source: str, note: str) -> None:
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        if isinstance(value, float) and not np.isfinite(value):
            value = None
        if key in self.d:
            raise KeyError(f"duplicate paper number {key}")
        self.d[key] = dict(value=value, source=source, note=note)


def task1(N: Numbers) -> None:
    src = "results/task1_summary.json"
    s = json.loads((RESULTS / "task1_summary.json").read_text())
    N.add("t1.continuity.joint_nll_old", s["continuity_joint_M_Full_nll_old_pipeline"], src, "old code, joint 2024 group fit, M_Full NLL")
    N.add("t1.continuity.joint_nll_new", s["continuity_joint_Hyb_RI1_R0_nll"], src, "new code, same model (Hyb_RI1_R0) NLL")
    for k, v in s["primary"].items():
        lvl, ds = k.split("|")
        key = f"t1.primary.{'group' if lvl.startswith('group') else 'pooled'}.{SHORT[ds]}"
        N.add(f"{key}.dbic", v["dbic_On_minus_Hyb_RI2_R1"], src, "ΔBIC(On_RI2_R1 − Hyb_RI2_R1), first not scored, time scale (uncalibrated)")
        N.add(f"{key}.best", v["best"], src, "lowest-BIC model, primary variant")
    for ds, v in s["first_sequence_max_s"].items():
        N.add(f"t1.first_seq.max_s.{SHORT[ds]}", v, src, "slowest scored first sequence (s)")
    for r in s["individual"]:
        key = f"t1.individual.{SHORT[r['dataset']]}.{'scored' if r['first_scored'] else 'not_scored'}"
        for f in ("people", "frac_offline_favoured", "frac_not_favoured", "frac_restart_helps", "frac_two_timescale_helps"):
            N.add(f"{key}.{f}", r[f], src, f"individual fits, time scale: {f}")
    for m, v in s["retention_joint_mean_bias_first"].items():
        N.add(f"t1.retention.joint.mean_bias_first.{m}", v, src, "joint 2024 group forecast, mean first-test-block error (s), first not scored")
    N.add("t1.retention.joint.models_within_tol", ", ".join(s["retention_models_within_tol"]) or "none", src,
          "models with |mean first-block error| <= 0.03 s")
    for k in ("joint_train_only_max_phi", "joint_train_only_max_tau_r1", "joint_train_only_max_G60_hybrid", "joint_train_only_max_G60_offline_only"):
        N.add(f"t1.retention.{k}", s[k], src, "training-only joint fits (why terms do not change the forecast)")
    for ds in ("gupta_rickard_2024", "gupta_rickard_2022"):
        b = s.get(f"bounds_{ds}")
        if b:
            for f, v in b.items():
                N.add(f"t1.bounds.{SHORT[ds]}.{f}", v, src, "share of individual fits with any parameter at a bound")
    for r in s["fit_quality"]:
        N.add(f"t1.fit_quality.{r['level']}.frac_agree3", r["frac_agree3"], src, "share of fits with >= 3 agreeing restarts")

    # Size of offline learning: G60 is the primary estimand; kappa and tau_c are derived values.
    src2 = "results/task1_offline_size.csv"
    z = pd.read_csv(RESULTS / "task1_offline_size.csv")
    for r in z.itertuples():
        key = f"t1.offline_size.{'group' if r.level.startswith('group') else 'pooled'}.{SHORT[r.dataset]}.{r.model}"
        N.add(f"{key}.G60_pct", r.G60, src2, "G60 (primary estimand): % of the remaining skill gap closed by a 60 s rest")
        N.add(f"{key}.G10_pct", r.G10, src2, "G10: % closed by a 10 s rest")
        N.add(f"{key}.shape_s", r.s, src2, "shape s (0 = instantaneous step, 1 = slowest admissible)")
        N.add(f"{key}.derived_kappa", r.kappa, src2, "derived from G60 and s, not estimated directly")
        N.add(f"{key}.derived_tau_c_s", r.tau_c, src2, "derived from G60 and s, not estimated directly")
        if hasattr(r, "ms_60") and np.isfinite(getattr(r, "ms_60", np.nan)):
            N.add(f"{key}.G60_ms", r.ms_60, src2, "G60 × median remaining gap at end of training (ms per sequence)")

    # Analysis plan 01b: three scoring versions (sensitivity, decided after seeing the data).
    f = s["first_rule"]
    for r in f["removed"]:
        N.add(f"t1b.removed_share.{SHORT[r['dataset']]}", r["removed_share"], src, "share of scored first sequences removed by the 4-MAD rule")
    for r in f["versions"]:
        key = f"t1b.{'group' if r['level'].startswith('group') else 'pooled'}.{SHORT[r['dataset']]}.{r['scale']}.{VSHORT[r['version']]}"
        N.add(f"{key}.dbic", r["primary_dbic"], src, "ΔBIC(On_RI2_R1 − Hyb_RI2_R1)")
        N.add(f"{key}.best", r["best"], src, "lowest-BIC model")
        N.add(f"{key}.restart_dbic", r["restart_dbic"], src, "ΔBIC(Hyb_RI2_R0 − Hyb_RI2_R1)")
    for r in f["individuals"]:
        key = f"t1b.individual.{SHORT[r['dataset']]}.{VSHORT[r['version']]}"
        for k in ("frac_offline_favoured", "frac_not_favoured", "frac_restart_helps"):
            N.add(f"{key}.{k}", r[k], src, f"individual fits: {k}")
    for r in f["retention"]:
        fit = "joint" if r["fit"].startswith("joint") else SHORT[r["fit"].split()[-1]]
        key = f"t1b.retention.{fit}.{VSHORT[r['version']]}"
        N.add(f"{key}.best_model_error", r["its_error"], src, "mean first-test-block error of the training-best model (s)")
        N.add(f"{key}.persistence_error", r["persistence"], src, "no-change reference error (s)")


def plan01c(N: Numbers) -> None:
    src = "results/task1_summary.json"
    s = json.loads((RESULTS / "task1_summary.json").read_text())["plan01c"]
    for r in s["offline_size"]:
        key = f"t1c.offline_size.{LABEL_SHORT[r['dataset']]}"
        N.add(f"{key}.G10_pct", r["G10_pct"], src, "Hyb_RI2_R1: % of remaining gap closed by a 10 s rest")
        if "G60_pct" in r:     # fields that do not apply (G60 not identified, or no ridge) are omitted
            N.add(f"{key}.G60_pct", r["G60_pct"], src, "Hyb_RI2_R1: G60 (primary estimand), %")
        else:
            N.add(f"{key}.G60_ridge_step_pct", r["G60_ridge_step_pct"], src, "G60 if the gain is an instantaneous step (one rest length: not identified)")
            N.add(f"{key}.G60_ridge_slow_pct", r["G60_ridge_slow_pct"], src, "G60 if the gain builds up as slowly as allowed (not identified)")
    for r in s["B1"]:
        key = f"t1c.B1.{LABEL_SHORT[r['fit']]}.{VSHORT[r['version']]}"
        N.add(f"{key}.restart_Hyb_RI2", r["restart_Hyb_RI2"], src, "ΔBIC(Hyb_RI2_R0 − Hyb_RI2_R1)")
        N.add(f"{key}.offline_On_minus_Hyb", r["offline_On_minus_Hyb_RI2_R1"], src, "ΔBIC(On_RI2_R1 − Hyb_RI2_R1)")
        N.add(f"{key}.best", r["best"], src, "lowest-BIC model")
    for r in s["B2"]:
        key = f"t1c.B2.{r['group']}.{'rule' if 'rule' in r['role'] else 'planned'}"
        for f in ("diff_exp4_minus_exp3", "ci_lo", "ci_hi", "p"):
            N.add(f"{key}.{f}", r[f], src, "planned test: per-person preplanning offset pi, Exp 4 − Exp 3 (uninformative: pi and omega collinear)")
    for r in s["B2_exploratory"]:
        key = f"t1c.B2x.{r['group']}.{'model_total' if r['measure'].startswith('π') else 'model_free'}"
        for f in ("mean_exp3", "mean_exp4", "diff_exp4_minus_exp3", "ci_lo", "ci_hi", "p"):
            N.add(f"{key}.{f}", r[f], src, f"exploratory: {r['measure']}, Exp 4 − Exp 3")
    for r in s["pi_omega"]:
        N.add(f"t1c.pi_omega_corr.{LABEL_SHORT[r['fit']]}", r["corr_pi_omega"], src, "per-person correlation of pi and omega")


def main() -> None:
    N = Numbers()
    task1(N)
    plan01c(N)
    OUT.write_text(json.dumps(N.d, indent=1, ensure_ascii=False))
    print(f"wrote {len(N.d)} numbers to {OUT.relative_to(RESULTS.parent)}")


if __name__ == "__main__":
    main()
