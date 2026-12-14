"""Collect every number the manuscript quotes into results/paper_numbers.json.

Rule (CLAUDE.md §4): the paper never contains a typed-in result. Each entry here is read from a
results file by code and records that file as its source. The manuscript reads this JSON.

Entry format: key -> {"value": number or text, "source": results file, "note": what it is}.
Keys are dotted: <task>.<topic>.<detail>. Later tasks append their own sections.
"""
from __future__ import annotations

import json
import re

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


def data_counts(N: Numbers) -> None:
    """Sessions and analysed participants per data set and group (counts only), from the preprocessing QC summary.

    Writes results/data_summary.csv so that the counts in the paper and in Table 1 trace to a results file.
    """
    from .config import ROOT
    f = ROOT / "data" / "processed" / "qc_summary.json"
    if not f.exists():
        return
    q = json.loads(f.read_text())["groups"]
    rows = [dict(dataset=ds, group=c, sessions=v["sessions"], analysed=v["n_analysed"], excluded=v["n_excluded"],
                 sequences=v["sequences"], pct_use=v["pct_use"]) for ds, g in q.items() for c, v in g.items()]
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "data_summary.csv", index=False)
    src = "results/data_summary.csv"
    for r in d.itertuples():
        N.add(f"data.{r.dataset}.{r.group}.sessions", int(r.sessions), src, "sessions in the files")
        N.add(f"data.{r.dataset}.{r.group}.analysed", int(r.analysed), src, "participants analysed after the exclusion rule")
    for ds, x in d.groupby("dataset", sort=False):
        N.add(f"data.{ds}.sessions", int(x.sessions.sum()), src, "sessions in the files, all groups")
        N.add(f"data.{ds}.analysed", int(x.analysed.sum()), src, "participants analysed, all groups")


def data_total(N: Numbers) -> None:
    keys = ["data.gupta_rickard_2024.analysed", "data.gupta_rickard_2022.analysed", "data.das_2025_exp1.analysed",
            "data.das_2025_exp2.analysed", "data.openneuro_ds006502.analysed"]
    if all(k in N.d for k in keys):
        N.add("data.total_analysed_primary", sum(int(N.d[k]["value"]) for k in keys), "results/paper_numbers.json",
              "participants analysed in the five primary data sets")


def task2(N: Numbers) -> None:
    """Task 2 simulations (analysis_plan/02_simulations.md). Skipped until results/task2_summary.json exists."""
    f = RESULTS / "task2_summary.json"
    if not f.exists():
        return
    src = "results/task2_summary.json"
    s = json.loads(f.read_text())
    for k, v in s["calibration"].items():
        N.add(f"t2.calibration.{k}", v, "results/task2_calibration.json", "simulation calibration from G&R 2024 (see task2_report §1)")
    if "Q1" in s:
        q = s["Q1"]
        N.add("t2.Q1.any_offline_D1_N40", q["any_offline_D1_N40"], src, "share of studies: BIC picks an offline model, truth On_RI1_R1, D1, N = 40")
        N.add("t2.Q1.offline_only_D1_N40", q["offline_only_D1_N40"], src, "share of studies: BIC picks Off_none_R1 (truth On_RI1_R1, D1, N = 40)")
        N.add("t2.Q1.n_D1_N40", q["n"], src, "simulated studies in that cell")
        N.add("t2.Q1.verdict", q["verdict"], src, "held / weakened / failed (plan 02 §5)")
        for n, v in q["by_N"].items():
            if str(n) != "40":                    # N = 40 is the headline value above
                N.add(f"t2.Q1.any_offline_D1_N{n}", v["any_offline"], src, f"as above, N = {n}")
    if "Q2" in s:
        N.add("t2.Q2.r_G60_D4_N40", s["Q2"]["r_G60_D4_N40"], src, "r(G60 estimate, truth), D4, N = 40, RI2 truth and analysis")
        N.add("t2.Q2.verdict", s["Q2"]["verdict"], src, "plan 02 §5")
    if "Q3" in s:
        for d, v in s["Q3"]["power_N40"].items():
            N.add(f"t2.Q3.power_N40.{d}", v, src, "calibrated power, headline cell (G60 = 0.13), two-timescale truth, RI2 test, N = 40")
        N.add("t2.Q3.ranking_held", s["Q3"]["held"], src, "D4/D5 > D3 > D2 > D1 with steps > 2 MC SE")
    if "Q4" in s:
        N.add("t2.Q4.max_fp_RI1_D2D3_N40", s["Q4"]["max_fp_RI1_D2D3_N40"], src,
              "false-positive rate of the one-timescale analysis (LR > 2.71) when slow fatigue is true, D2/D3, N = 40")
        N.add("t2.Q4.separating_designs", ", ".join(s["Q4"]["separating_designs"]) or "none", src, "designs with ≥ 80% calibrated power at κ = 0.15")
    if "fixed_rest_max_power_N40" in s:
        N.add("t2.fixed_rest_max_power_N40", s["fixed_rest_max_power_N40"], src, "max calibrated power of D1/D1b, headline cell, N = 40")
    f = RESULTS / "task2_n80.csv"
    if f.exists():
        for r in pd.read_csv(f).itertuples():
            N.add(f"t2.N80.{r.design}.{r.ri_true}.{int(r.effect_ms)}ms", str(r.N80_RI2), "results/task2_n80.csv",
                  "N for 80% calibrated power, RI2 test (text '> N' = not reached)")


def task3(N: Numbers) -> None:
    """Task 3 design (analysis_plan/03_design.md). Skipped until results/task3_summary.json exists."""
    f = RESULTS / "task3_summary.json"
    if not f.exists():
        return
    src = "results/task3_summary.json"
    s = json.loads(f.read_text())
    lib = s["library"]
    N.add("t3.library.n", lib["n"], src, "feasible candidate designs evaluated")
    N.add("t3.library.best", lib["best"], src, "best library design by worst-case N80_FIM")
    for k in ("best_n80_worst", "best_single_n80_worst", "best_multi_n80_worst", "D4_n80_worst", "D1_n80_worst"):
        N.add(f"t3.library.{k}", lib[k], src, "worst-case N80 from the Fisher information over 32 prior draws (identical people)")
    N.add("t3.library.counterbalancing_helps", lib["counterbalancing_helps"], src, "plan 03 §8")
    if "validation" in s:
        v = s["validation"]
        for k, txt in (("recommended", "recommended design (plan 03 §5 rule)"), ("recommended_session_min", "session length (min) at 1.5 s per sequence"),
                       ("power_N40_50ms_T2", "calibrated power, N = 40, 50 ms, truth T2"), ("power_N40_50ms_T2_se", "its Monte Carlo SE"),
                       ("N80_50ms_T2", "N for 80% power, 50 ms, truth T2 (null = not reached by 160)"),
                       ("N80_50ms_W", "N for 80% power, 50 ms, truth W"), ("N80_100ms_T2", "N for 80% power, 100 ms, truth T2"),
                       ("reaches_80_at_N160", "plan 03 §8 rule"), ("fim_validation_agree", "plan 03 §8 rule")):
            N.add(f"t3.validation.{k}", v[k], src, txt)
        if "fim_validation_spearman" in v:
            N.add("t3.validation.fim_spearman", v["fim_validation_spearman"], src, "rank correlation, Fisher vs simulated design order")
            if v.get("fim_rank"):
                N.add("t3.validation.fim_n_designs", len(v["fim_rank"]), src, "validated designs in the rank correlation")
        fp = RESULTS / "task3_validation_power.csv"
        if fp.exists():                                      # true and estimated gain, recommended design, N = 160
            t = pd.read_csv(fp)
            t = t[(t.design == v["recommended"]) & (t.family == "T2") & (t.N == 160)].set_index("effect_ms")
            for e in (50, 100):
                if e in t.index:
                    N.add(f"t3.validation.N160_{e}ms_T2_true_ms", float(t.true_ms[e]), "results/task3_validation_power.csv",
                          f"mean true gain (ms) of the simulated people, nominal {e} ms, N = 160, recommended design")
                    N.add(f"t3.validation.N160_{e}ms_T2_est_ms", float(t.ms_hat_RI2_median[e]), "results/task3_validation_power.csv",
                          f"median estimated gain (ms), nominal {e} ms, N = 160, recommended design (biased low)")
        if v.get("fim_n80") and v.get("recommended") in v["fim_n80"]:
            N.add("t3.validation.fim_n80_recommended", v["fim_n80"][v["recommended"]], src,
                  "N80 predicted by the Fisher information for the recommended design (too optimistic; not used)")
    for r in s.get("audit", []):
        key = "".join(ch for ch in r["study"] if ch.isalnum())
        N.add(f"t3.audit.{key}.power_50ms", r["power_50ms"], "results/task3_audit.csv", f"{r['study']}: calibrated power, 50 ms, own N = {r['N']}")
        N.add(f"t3.audit.{key}.fp_uncalibrated", r["fp_uncalibrated"], "results/task3_audit.csv", f"{r['study']}: LR > 2.71 rate without offline learning")
        if "recovery_Hyb_RI2" in r:
            N.add(f"t3.audit.{key}.recovery_Hyb", r["recovery_Hyb_RI2"], "results/task3_audit.csv", f"{r['study']}: BIC picks Hyb_RI2_R1 when it is true (50 ms)")
        if "offline_picked_when_absent" in r:
            N.add(f"t3.audit.{key}.offline_picked_when_absent", r["offline_picked_when_absent"], "results/task3_audit.csv",
                  f"{r['study']}: BIC picks a model with offline learning when there is none (2024 world)")
        N.add(f"t3.audit.{key}.power_50ms_se", r.get("power_50ms_se"), "results/task3_audit.csv", f"{r['study']}: Monte Carlo SE of power")
    aud = s.get("audit", [])
    if aud:
        best = max(aud, key=lambda r: r["power_50ms"])
        N.add("t3.audit.n_studies", len(aud), "results/task3_audit.csv", "published designs audited")
        N.add("t3.audit.max_power", best["power_50ms"], "results/task3_audit.csv", "highest calibrated power of a published design (50 ms)")
        N.add("t3.audit.max_power_study", best["study"], "results/task3_audit.csv", "the study with that power")
        one = [r for r in aud if "," not in str(r["rest_values"])]
        N.add("t3.audit.n_one_rest", len(one), "results/task3_audit.csv", "published designs with a single rest length")
        N.add("t3.audit.max_offline_picked_one_rest", max(r["offline_picked_when_absent"] for r in one), "results/task3_audit.csv",
              "single-rest designs: highest rate of BIC picking offline learning when there is none")


def benchmarks(N: Numbers) -> None:
    """Benchmarks 1 and 2 (the pre-Task-1 pipeline: idealised, one assumed truth, identical people, i.i.d. noise)."""
    f = RESULTS / "benchmark1_rival_worlds.json"
    if f.exists():
        R = json.loads(f.read_text())
        src = "results/benchmark1_rival_worlds.json"
        N.add("b1.sigma_group", R["sigma_group"], src, "group-mean noise SD (s)")
        N.add("b1.sigma_individual", R["sigma_individual"], src, "one-person noise SD (s)")
        gaps = [(w, m, q["rms_gap_s"]) for w, v in R["worlds"].items() for m, q in v.get("rivals", {}).items()
                if not (w == "OnlineRI" and m == "M_Full") and not (w == "OfflineWithRI" and m == "M_Full")]
        N.add("b1.rms_gap_max_ms", 1e3 * max(g for *_, g in gaps), src, "largest RMS gap between a world and its best rival (ms)")
        N.add("b1.rms_gap_max_over_sigma", max(g for *_, g in gaps) / R["sigma_group"], src, "same, in units of group noise SD")
        N.add("b1.rms_gap_OnlineRI_OfflineOnly_ms", 1e3 * R["worlds"]["OnlineRI"]["rivals"]["M_OfflineOnly"]["rms_gap_s"], src,
              "offline-only model fitted to a world without offline learning: RMS gap (ms)")
    f = RESULTS / "benchmark2_fim.csv"
    if f.exists():
        fim = pd.read_csv(f).set_index("design")
        for d, r in fim.iterrows():
            N.add(f"b2.fim.{d}.rank", int(r["rank"]), "results/benchmark2_fim.csv", "rank of the Fisher information matrix")
            N.add(f"b2.fim.{d}.n_params", int(r["n_params"]), "results/benchmark2_fim.csv", "number of parameters")
            N.add(f"b2.fim.{d}.total_rest_s", r["total_rest_s"], "results/benchmark2_fim.csv", "total rest in the schedule (s)")
    f = RESULTS / "benchmark2_detection.csv"
    if f.exists():
        for r in pd.read_csv(f).itertuples():
            N.add(f"b2.power.{r.design}.{r.noise}", r.power_kappa_0p15, "results/benchmark2_detection.csv",
                  "power to reject kappa = 0 at kappa = 0.15 (idealised)")
    f = RESULTS / "benchmark2_confusion.csv"
    if f.exists():
        c = pd.read_csv(f)
        c = c[(c.criterion == "BIC") & (c.noise == "group")].set_index(["design", "generator"])
        if ("D1", "M_OnlineRI") in c.index:
            N.add("b2.bic.D1.OnlineRI_to_OfflineOnly", c.loc[("D1", "M_OnlineRI"), "M_OfflineOnly"], "results/benchmark2_confusion.csv",
                  "BIC picks Offline only when the truth is Online + RI (D1, group noise, idealised)")
    f = RESULTS / "benchmark2_recovery.csv"
    if f.exists():
        r = pd.read_csv(f)
        r = r[(r.population == "M_Full_wide") & (r.noise == "group")].set_index(["design", "parameter"]).pearson_r
        for (d, par), v in r.items():
            if d in ("D1", "D4") and par in ("kappa", "K10", "K60"):
                N.add(f"b2.recovery.{d}.{par}", v, "results/benchmark2_recovery.csv", "true vs estimated r (idealised)")


def benchmark3_cv(N: Numbers) -> None:
    """Benchmark 3 held-out-participant test (exploratory; pre-Task-1 model set, no restart terms)."""
    f = RESULTS / "benchmark3_participant_cv_summary.csv"
    if not f.exists():
        return
    src = "results/benchmark3_participant_cv_summary.csv"
    cv = pd.read_csv(f)
    ds = {"gupta_rickard_2024": "GR2024", "gupta_rickard_2022": "GR2022", "das_2025_exp1": "DasExp1"}
    for r in cv.itertuples():
        k = f"b3.cv.{ds.get(r.dataset, r.dataset)}.{r.data}.{r.model_a}_vs_{r.model_b}"
        N.add(k + ".sum_dll", r.sum_dll, src, "held-out log-likelihood gain of model a over b (exploratory)")
        N.add(k + ".lo", r.dll_lo, src, "95% interval, lower (participant bootstrap)")
        N.add(k + ".hi", r.dll_hi, src, "95% interval, upper")
        N.add(k + ".p_holm", r.p_holm, src, "Holm-corrected p over all held-out tests")
    kap = cv[~cv.model_b.isin(["M_OfflineWithRI", "M_FullLinRI"])]          # tests of adding offline learning
    N.add("b3.cv.kappa.n_tests", len(kap), src, "held-out tests of adding offline learning")
    N.add("b3.cv.kappa.n_excl0", int(((kap.dll_lo > 0) | (kap.dll_hi < 0)).sum()), src, "of those, 95% interval excludes 0")
    N.add("b3.cv.kappa.n_holm", int((kap.p_holm < 0.05).sum()), src, "of those, Holm p < 0.05")


def task4(N: Numbers) -> None:
    """Task 4 inference (analysis_plan/04_inference.md). Skipped until results/task4_summary.json exists."""
    f = RESULTS / "task4_summary.json"
    if not f.exists():
        return
    src = "results/task4_summary.json"
    s = json.loads(f.read_text())
    if "bootstrap" in s:
        for r in s["bootstrap"]["rows"]:
            k = f"t4.boot.{r['dataset']}.{r['pair']}.{'spread' if r['spread'] else 'nospread'}"
            for c in ("lr_obs", "p_boot", "p_holm", "p_chi2mix", "lr_null_q95", "false_pos_271", "B", "n_exceed", "p_mc_lo",
                      "p_mc_hi", "p_holm_mc_hi"):
                if r.get(c) is not None:
                    N.add(f"{k}.{c}", r[c], "results/task4_bootstrap.csv", "calibrated parametric bootstrap (plan 04 §3)")
        ns = [r for r in s["bootstrap"]["rows"] if r["pair"] == "RI2" and not r["spread"]]
        if ns:                                    # secondary variant without person spread (plan 04 §3); Task 7 review
            N.add("t4.boot.nospread.n_datasets", len(ns), src, "data sets with the no-spread null variant, primary pair")
            N.add("t4.boot.nospread.n_obs_above_all", sum(int(r.get("n_exceed") == 0) for r in ns), src,
                  "no-spread variant: data sets whose observed LR exceeded every null LR")
        N.add("t4.boot.n_significant", s["bootstrap"]["n_significant"], src, "data sets with Holm p < 0.05, primary pair")
        if "robust_to_mc_error" in s["bootstrap"]:
            N.add("t4.boot.n_robust", len(s["bootstrap"]["robust_to_mc_error"]), src,
                  "planned B: data sets with Holm p < 0.05 even at the Monte Carlo upper limit")
        ext = s["bootstrap"].get("extension")
        if ext:                                   # B = 1,000 where p was near 0.05 (plan 04 addendum 8; exploratory)
            for r in ext["rows"]:
                k = f"t4.boot_ext.{r['dataset']}.{r['pair']}"
                for c in ("B", "lr_obs", "n_exceed", "p_boot", "p_holm", "p_mc_lo", "p_mc_hi", "p_holm_mc_hi", "lr_null_q95",
                          "false_pos_271", "G60_obs"):
                    if r.get(c) is not None:
                        N.add(f"{k}.{c}", r[c], "results/task4_bootstrap_ext.csv", "bootstrap extension (exploratory, plan 04 addendum 8)")
            N.add("t4.boot_ext.n_significant", len(ext["significant"]), src, "data sets with Holm p < 0.05 after the extension")
            N.add("t4.boot_ext.n_robust", len(ext["robust_to_mc_error"]), src, "of these, Holm p still < 0.05 at the Monte Carlo upper limit")
        oc = s["bootstrap"].get("optcheck")
        if oc:
            N.add("t4.optcheck.n", oc["n"], "results/task4_bootstrap_optcheck.csv", "null data sets refitted with the heavy search")
            N.add("t4.optcheck.n_same", oc["n_same"], "results/task4_bootstrap_optcheck.csv", "light and heavy search agree")
    if "loo" in s:
        for r in s["loo"]["rows"]:
            k = f"t4.loo.{r['dataset']}.{r['ri']}"
            N.add(f"{k}.delta", r["delta_Hyb_minus_On"], "results/task4_loo.csv", "elpd_loo(Hyb) - elpd_loo(On), participants")
            N.add(f"{k}.se", r["se"], "results/task4_loo.csv", "SE of the difference")
        for ri, d in s["loo"]["decision"].items():
            N.add(f"t4.loo.decisive.{ri}", d["decisive"], src, "plan 04 §5 rule")
    for r in s.get("upper_bounds", []):
        k = f"t4.ub.{r['scope']}.{r['ri']}.{r['gain']}".replace(" ", "_").replace(":", "").replace(",", "")
        N.add(f"{k}.ms", r["upper95_ms"], "results/task4_upper_bounds.csv", "one-sided 95% upper bound (ms)")
        if r.get("median_ms") not in (None, "–"):
            N.add(f"{k}.median_ms", r["median_ms"], "results/task4_upper_bounds.csv", "posterior median (ms)")
        N.add(f"{k}.fraction", r["upper95_fraction"], "results/task4_upper_bounds.csv", "one-sided 95% upper bound (fraction of the gap)")
        N.add(f"{k}.prior_dominated", r["prior_dominated"], "results/task4_upper_bounds.csv", "posterior SD > 0.8 prior SD")
    if "primary_bound_ms" in s:
        N.add("t4.primary_bound_ms", s["primary_bound_ms"], src, "combined common-effect 95% bound, 60 s gain, two-timescale RI")
    for r in s.get("das_control", []):
        k = f"t4.das.{r['dataset']}.{r['model']}.{r['test']}".replace(" ", "_")
        N.add(f"{k}.observed", r["observed"], "results/task4_das_control.csv", "Breaks - No-Breaks (s), positions 2-10 after 303 s rests")
        N.add(f"{k}.fails", r["fails"], "results/task4_das_control.csv", "observed outside the 95% posterior predictive interval")
    if "diagnostics" in s:
        N.add("t4.fits.n", s["diagnostics"]["n_fits"], src, "hierarchical fits")
        N.add("t4.fits.passed_first", s["diagnostics"]["n_passed_first"], src, "fits passing R-hat/ESS/divergence rules at the first run")
        for c in ("n_nuts", "n_nuts_passed_first", "n_nuts_retry", "n_laplace", "n_svi"):
            if c in s["diagnostics"]:
                N.add(f"t4.fits.{c}", s["diagnostics"][c], src, "fit outcomes (plan 04 addenda 6 and 10)")
        if "n_svi" in s["diagnostics"]:
            N.add("t4.fits.n_sampler_tried", s["diagnostics"]["n_fits"] - s["diagnostics"]["n_svi"], src, "planned hierarchical fits tried with NUTS")
    for ds, v in s.get("scale_ms", {}).items():
        N.add(f"t4.scale_ms.{ds}", v, src, "ms per unit G: posterior median of mu_A x U1 x 1000 (Hyb_RI2_R1)")
    h = s.get("heterogeneity")
    if h:
        N.add("t4.heterogeneity.ub_fraction", h["ub_fraction"], src, "combined common-effect bound, fraction scale")
        N.add("t4.heterogeneity.above_fraction", "; ".join(h["above_fraction"]), src, "data sets whose median alone exceeds it")
        N.add("t4.heterogeneity.above_ms", "; ".join(h["above_ms"]), src, "same, in ms at each data set's own scale")
        for c, what in (("tau_median", "random-effects SD of G60 between data sets (fraction scale), posterior median"),
                        ("tau_q05", "tau, 5% quantile"), ("tau_q95", "tau, 95% quantile"),
                        ("Q", "Cochran's Q (normal approximation of each posterior)"), ("Q_df", "degrees of freedom of Q"),
                        ("Q_p", "p-value of Q"), ("I2", "I-squared (fraction)"), ("tau_DL", "DerSimonian-Laird tau"),
                        ("ms_fold", "largest / smallest per-data-set G60 median in ms"), ("ms_min", "smallest G60 median, ms"),
                        ("ms_max", "largest G60 median, ms"), ("ms_min_dataset", "data set with the smallest"),
                        ("ms_max_dataset", "data set with the largest")):
            if c in h:
                N.add(f"t4.heterogeneity.{c}", h[c], src, what + " (exploratory, plan 04 addendum 12)")
        for r in h.get("leave_one_out", []):
            k = "t4.heterogeneity.without_" + "".join(ch for ch in r["dropped"] if ch.isalnum())
            N.add(f"{k}.I2", r["I2"], src, f"I-squared without {r['dropped']} (exploratory)")
            N.add(f"{k}.Q_p", r["Q_p"], src, f"p-value of Q without {r['dropped']} (exploratory)")
    hf = RESULTS / "task4_heterogeneity.csv"
    if hf.exists():
        for r in pd.read_csv(hf).itertuples():
            k = "t4.g60." + "".join(ch for ch in r.dataset if ch.isalnum())
            for c in ("G60_median", "G60_q05", "G60_q95", "ms_median", "ms_q05", "ms_q95"):
                N.add(f"{k}.{c}", getattr(r, c), "results/task4_heterogeneity.csv", "G60 of Hyb_RI2_R1 (median, 90% interval)")
    for r in s.get("laplace_vs_nuts", []):
        k = f"t4.laplace_vs_nuts.{r['dataset']}.{r['gain']}".replace(" ", "_").replace("&", "")
        for c in ("laplace_median_ms", "laplace_upper95_ms", "nuts_median_ms", "nuts_upper95_ms"):
            N.add(f"{k}.{c}", r[c], "results/task4_bounds_laplace_vs_nuts.csv", "exploratory: Laplace vs non-converged NUTS")
    for r in s.get("ppc", []):
        stat = "long_rest_mean" if r["statistic"].startswith("mean after") else ("slowing" if "slowing" in r["statistic"] else r["statistic"][:20])
        k = f"t4.ppc.{r['dataset']}.{r['model']}.{stat}".replace(" ", "_").replace("&", "")
        N.add(f"{k}.ppp", r["ppp"], "results/task4_ppc.csv", r["statistic"])
        N.add(f"{k}.outside_95", r["outside_95"], "results/task4_ppc.csv", r["statistic"])
        for c in ("observed", "replicated_median", "rep_q025", "rep_q975"):
            if c in r:
                N.add(f"{k}.{c}", r[c], "results/task4_ppc.csv", r["statistic"] + f" ({c})")


def gain_sizes(N: Numbers) -> None:
    """Plan 09 (exploratory): how the estimated gain depends on the version of the model (src/gain_sizes.py)."""
    f = RESULTS / "gain_sizes.csv"
    if not f.exists():
        return
    src = "results/gain_sizes.csv"
    d = pd.read_csv(f)
    short = {"gupta_rickard_2024": "GR2024", "gupta_rickard_2022": "GR2022", "das_2025_exp1": "DasExp1", "das_2025_exp2": "DasExp2",
             "openneuro_ds006502": "ds006502"}
    for r in d.itertuples():
        k = f"t9.size.{short[r.dataset]}.{r.estimator}"
        for c in ("G60", "G60_lo", "G60_hi", "ms", "ms_lo", "ms_hi", "p_beta_neg", "p_omega_neg", "log_units_better"):
            v = getattr(r, c)
            if v == v:
                N.add(f"{k}.{c}", v, src, "gain over a 60 s rest (5-95% interval) and checks, by version of the model (exploratory, plan 09)")
    s, src = json.loads((RESULTS / "gain_sizes_summary.json").read_text()), "results/gain_sizes_summary.json"
    N.add("t9.n_resamples", int(d.B.max()), "results/gain_sizes.csv", "participant resamples behind the interval of the pooled estimate")
    for c in ("fold_min", "fold_max", "ms_min", "ms_max", "n_beta_negative", "n_omega_negative"):
        N.add(f"t9.{c}", s[c], src, "three versions of the model compared (exploratory, plan 09)")
    for ds, v in s["by_dataset"].items():
        for c in ("ms_min", "ms_max"):
            N.add(f"t9.range.{short[ds]}.{c}", v[c], src, "smallest and largest of the three estimates (ms)")
    for m in ("On_RI2_R1", "Hyb_RI2_R1"):
        for c in ("mean_ms", "n_slower"):
            N.add(f"t9.long_rest.{m}.{c}", s["long_rest"][m][c], src, "pooled fit, G&R 2024 first test block: observed minus predicted")
    N.add("t9.long_rest.n_groups", s["long_rest"]["n_groups"], src, "G&R 2024 groups")
    f = RESULTS / "pooled_starts_check.json"
    if f.exists():
        c = json.loads(f.read_text())
        N.add("t9.pooled_starts.n", len(c), "results/pooled_starts_check.json", "data sets refitted from many starts")
        N.add("t9.pooled_starts.n_same", sum(abs(r["lr_paper"] - r["lr_many"]) < 0.01 for r in c), "results/pooled_starts_check.json",
              "of these, same likelihood ratio")
    f = RESULTS / "hier_check.csv"
    if f.exists():
        c = pd.read_csv(f)
        N.add("t9.sim.n_done", len(c), "results/hier_check.csv", "plan 09 simulated data sets completed")
        N.add("t9.sim.n_datasets", c.dataset.nunique(), "results/hier_check.csv", "data sets covered")
        for ds, v in json.loads((RESULTS / "hier_check_summary.json").read_text()).items():
            for w in ("spread", "shared", "no gain"):
                for q in ("true_ms", "est_ms_mean", "coverage"):
                    if q in v.get(w, {}):
                        N.add(f"t9.sim.{short[ds]}.{w.replace(' ', '_')}.{q}", v[w][q], "results/hier_check_summary.json",
                              "plan 09: simulate from the planned hierarchical model and refit it")


def review2(N: Numbers) -> None:
    """Plan 11 (exploratory): analyses added after the second external review."""
    ppc = [bool(N.d[k]["value"]) for k in N.d if k.startswith("t4.ppc.") and k.endswith(".outside_95")]
    if ppc:
        N.add("t11.ppc.n", len(ppc), "results/task4_ppc.csv", "posterior predictive checks of the hierarchical models")
        N.add("t11.ppc.n_fail", sum(ppc), "results/task4_ppc.csv", "of these, observed value outside the 95% predictive interval")
    f = RESULTS / "review2_bootstrap.csv"
    if f.exists():
        for r in pd.read_csv(f).itertuples():
            for c in ("n", "B", "lr_obs", "lr_null_q95", "p", "p_holm", "p_holm_mc_hi", "G60_obs", "G10_obs", "gain10", "gain60"):
                N.add(f"t11.boot.{r.variant}.{SHORT[r.dataset]}.{c}", getattr(r, c), "results/review2_bootstrap.csv", f"calibrated test, variant {r.variant} (plan 11)")
    from .tables import variants
    v = variants()
    if v is not None:
        for k, g in v.groupby("variant"):
            N.add(f"t11.n_rejected.{k}", int((g.p_holm < 0.05).sum()), "results/review2_bootstrap.csv", f"data sets with Holm p < 0.05, of the {len(g)} in variant {k}")
            N.add(f"t11.max_p_holm.{k}", float(g.p_holm.max()), "results/review2_bootstrap.csv", f"largest Holm p of variant {k}")
    f = RESULTS / "review2_lof.csv"
    if f.exists():
        d, src = pd.read_csv(f), "results/review2_lof.csv"
        for r in d.itertuples():
            k = f"t11.lof.{r.test.replace(' ', '_')}.{SHORT[r.dataset]}"
            for c in ("B", "stat_obs", "null_median", "null_q95", "p", "p_holm", "rms_offset_ms", "max_offset_ms"):
                if pd.notna(getattr(r, c)):
                    N.add(f"{k}.{c}", getattr(r, c), src, "lack of fit of the model with offline learning (plan 11, A)")
        for t, g in d.groupby("test"):
            N.add(f"t11.lof.{t.replace(' ', '_')}.n_rejected", int((g.p_holm < 0.05).sum()), src, "data sets in which the hybrid model is rejected")
        N.add("t11.lof.n_any", int((d[d.p_holm < 0.05].dataset).nunique()), src, "data sets in which the hybrid model is rejected by at least one statistic")
        from .boot_variants import holm
        N.add("t11.lof.n_any_all15", int(d[holm(d.p.to_numpy())[0] < 0.05].dataset.nunique()), src, "same, with Holm over all 15 tests together")
        x = d[d.test == "block offsets"].rms_offset_ms
        N.add("t11.lof.block_rms_min", float(x.min()), src, "root mean square of the mean residuals of the blocks (ms), smallest over the data sets")
        N.add("t11.lof.block_rms_max", float(x.max()), src, "largest over the data sets")
        for ds, g in d.groupby("dataset"):
            N.add(f"t11.lof.{SHORT[ds]}.n_rejected", int((g.p_holm < 0.05).sum()), src, "statistics (of 3) that reject the hybrid model")
    f = RESULTS / "review2_signs.csv"
    if f.exists():
        for r in pd.read_csv(f).itertuples():
            N.add(f"t11.sign.{SHORT[r.dataset]}.share_negative", r.share_negative, "results/review2_signs.csv", "share of people whose RI weight is negative when either sign is allowed")
            N.add(f"t11.sign.{SHORT[r.dataset]}.median_beta", r.median_beta, "results/review2_signs.csv", "median RI weight (s) when either sign is allowed")
    f = RESULTS / "review2_spread.json"
    if f.exists():
        s = json.loads(f.read_text())
        for ds, r in s.items():
            for q in ("eta", "tau_r"):
                N.add(f"t11.spread.{SHORT[ds]}.{q}", r["between_sd_log"][q], "results/review2_spread.json", "SD between people of the log parameter, from this data set alone")
                N.add(f"t11.spread.{SHORT[ds]}.inside_{q}", r["inside"][q], "results/review2_spread.json", "share of individual estimates not at a bound")
        for q in ("eta", "tau_r"):
            v = [r["between_sd_log"][q] for r in s.values()]
            N.add(f"t11.spread.min_{q}", min(v), "results/review2_spread.json", "smallest over data sets")
            N.add(f"t11.spread.max_{q}", max(v), "results/review2_spread.json", "largest over data sets")
            N.add(f"t11.spread.min_inside_{q}", min(r["inside"][q] for r in s.values()), "results/review2_spread.json", "smallest over data sets")
    f = RESULTS / "review2_pooled_power.csv"
    if f.exists():
        for r in pd.read_csv(f).itertuples():
            for c in ("studies", "share", "lo", "hi", "ms_hat_median", "ms_hat_group_median", "true_ms"):
                N.add(f"t11.pooled.N{r.N}.{r.effect_ms:g}ms.x{r.spread:g}.{c}", getattr(r, c), "results/review2_pooled_power.csv", "simulated studies analysed like the real data (plan 11, C)")
    f = RESULTS / "review2_exclusions.json"
    if f.exists():
        x, src = json.loads(f.read_text()), "results/review2_exclusions.json"
        N.add("t11.das1.all", x["n_all"], src, "sessions in the files of Das Exp. 1")
        N.add("t11.das1.excluded", x["excluded"]["n"], src, "people with fewer than 5 usable training sequences")
        for g in ("excluded", "kept"):
            for c in ("usable_median", "correct_median", "seconds_median", "share_after_error"):
                N.add(f"t11.das1.{g}_{c}", x[g][c], src, "training blocks of Das Exp. 1, median over people (share: pooled)")
    f = RESULTS / "review2_checks.json"
    if f.exists():
        s, src = json.loads(f.read_text()), "results/review2_checks.json"
        for k, v in s.get("size", {}).items():
            N.add(f"t11.size.{k}", v, src, "published gain of Bonstrup et al. (2019) in ms; what the planned effect means (plan 11, G)")
        for k, v in s.get("ranks", {}).items():
            N.add(f"t11.rank.{k}", v["rho"], src, "Spearman correlation of the Fisher ranking with simulated power at one N (plan 11, H)")
            N.add(f"t11.rank.{k}_n", v["designs"], src, "designs compared")
        for r in s.get("scales", []):
            for c in ("loglik_minus_time", "skewness", "sd_ratio_high_low"):
                N.add(f"t11.scale.{SHORT[r['dataset']]}.{r['scale']}.{c}", r[c], src, "response scales compared on the observed times (plan 11, F)")
        for sc in {r["scale"] for r in s.get("scales", [])}:
            x = [r for r in s["scales"] if r["scale"] == sc]
            for c in ("loglik_minus_time", "skewness", "sd_ratio_high_low"):
                N.add(f"t11.scale.{sc}.min_{c}", min(r[c] for r in x), src, "smallest over the five data sets")
                N.add(f"t11.scale.{sc}.max_{c}", max(r[c] for r in x), src, "largest over the five data sets")
        for r in s.get("single", []):
            for c in ("share", "se", "lo", "hi", "share_thr400_q025", "share_thr400_q975", "studies"):
                N.add(f"t11.single.{r['study'].split()[0]}.{r['effect_ms']:g}ms.{c}", r[c], src, "designs with one rest length, 4,000 studies (plan 11, E)")
        if "single" in s:
            for e in (0.0, 50.0, 100.0):
                v = [r["share"] for r in s["single"] if r["effect_ms"] == e]
                N.add(f"t11.single.{e:g}ms.min", min(v), src, "smallest over the three designs")
                N.add(f"t11.single.{e:g}ms.max", max(v), src, "largest over the three designs")


def review(N: Numbers) -> None:
    """Plan 10 (exploratory): analyses added after the review of the draft."""
    from .tables import DATASETS4, stability, variants
    f = RESULTS / "review_bootstrap.csv"
    if f.exists():
        src, d = "results/review_bootstrap.csv", pd.read_csv(f)
        for r in d.itertuples():
            k = f"t10.boot.{r.variant}.{SHORT.get(r.dataset, r.dataset.replace('das_2025_exp', 'das').replace('-Repeating', 'rep').replace('-Nonrepeating', 'nonrep'))}"
            for c in ("n", "B", "lr_obs", "lr_null_median", "lr_null_q95", "n_exceed", "p", "p_holm", "p_holm_mc_hi", "G60_obs", "G10_obs", "gain10", "gain60"):
                N.add(f"{k}.{c}", getattr(r, c), src, f"calibrated test, variant {r.variant} (plan 10, A or D)")
        st = stability()
        for ds in DATASETS4:
            if ds in st:
                for c in ("n", "rejected", "beyond_mc"):
                    N.add(f"t10.stable.{SHORT[ds]}.{c}", st[ds][c], src, "analyses run on this data set / rejecting / beyond Monte Carlo error")
        if st:
            N.add("t10.stable.n", sum(v["stable"] for v in st.values()), src, "data sets rejected in the extended test and in every variant")
            v = variants()
            N.add("t10.n_variants", int(v.variant.nunique()) - 1, src, "variants of the calibrated test")
            N.add("t10.B_min", int(v.B.min()), src, "smallest number of null data sets in a variant")
    f = RESULTS / "review_power.csv"
    if f.exists():
        src = "results/review_power.csv"
        for r in pd.read_csv(f).itertuples():
            k = f"t10.power.{r.part}.{r.design}.{r.family}.{r.kind}.x{r.spread:g}.{r.effect_ms:g}ms.{r.analysis.replace(' ', '_')}.N{r.N}"
            for c in ("power", "se", "true_ms", "est_ms_median", "cover_bias"):
                N.add(f"{k}.{c}", getattr(r, c), src, "recommended design, further simulations (plan 10, B)")
        for r in pd.read_csv(RESULTS / "review_n80.csv").itertuples():
            k = f"t10.n80.{r.part}.{r.design}.{r.family}.{r.kind}.x{r.spread:g}.{r.effect_ms:g}ms.{r.analysis.replace(' ', '_')}"
            for c in ("n80", "lo", "hi", "n_max"):
                if np.isfinite(getattr(r, c)):                        # not finite: 80% not reached at the largest N run
                    N.add(f"{k}.{c}", getattr(r, c), "results/review_n80.csv", "participants for 80% power, 95% interval, largest N run")
    f = RESULTS / "review_design.json"
    if f.exists():
        s, src = json.loads(f.read_text()), "results/review_design.json"
        N.add("t10.equivalence_s", s["equivalence_max_difference_s"], src, "additive consolidation of recent practice against RI recovery plus practice-only learning")
        for r in s["fisher"]:
            k = "t10.fisher." + re.sub(r"[^\w]", "", r["design"])
            N.add(f"{k}.rank", r["rank"], src, "rank of the Fisher information at the prior centre")
            N.add(f"{k}.n_par", r["n_par"], src, "parameters (8 dynamic, 4 linear per arm)")
        for r in s.get("profiles", []):
            k = f"t10.profile.{r['design']}.{'gain' if r['true_G60'] > 0 else 'none'}"
            for c in ("coverage_at_3_84", "cutoff_95", "bounded_above", "true_G60"):
                N.add(f"{k}.{c}", r[c], src, "profile likelihood of G60, N = 40, 200 studies")
        for r in s["practice_tcriterion"]:
            k = f"t10.tcrit.{r['truth']}.{r['blocks'].split(' (')[0].replace(' ', '_').replace(',', '')}"
            N.add(f"{k}.n80_fisher", r["n80_fisher"], src, "asymptotic N for 80% power from the T-criterion")
    f = RESULTS / "review_design_5s.json"
    if f.exists():
        s, src = json.loads(f.read_text()), "results/review_design_5s.json"
        for c in ("blocks", "session_min", "n80_fim_worst"):
            N.add(f"t10.design5s.{c}", s[c], src, "recommended design with no rest shorter than 5 s")
    f = RESULTS / "review_hier.csv"
    if f.exists():
        src = "results/review_hier.csv"
        for r in pd.read_csv(f).itertuples():
            k = f"t10.hier.{SHORT[r.dataset]}.{'Hyb' if r.model.startswith('Hyb') else 'On'}"
            for c in ("max_rhat", "min_ess_bulk", "ms", "ms_lo", "ms_hi", "G60", "G60_lo", "G60_hi", "ri_ms", "ri_lo", "ri_hi", "warm_ms", "high_k"):
                if pd.notna(getattr(r, c)):              # no gain in the model without offline learning
                    N.add(f"{k}.{c}", getattr(r, c), src, "hierarchical model, RI and warm-up can only slow each person (plan 10, C)")
            N.add(f"{k}.passed", bool(str(r.fit).startswith("NUTS")), src, "NUTS passed its diagnostics")
        s, src = json.loads((RESULTS / "review_hier.json").read_text()), "results/review_hier.json"
        for ds, r in s.items():
            for c in ("d_elpd", "d_elpd_se", "upper_covers", "n_check", "usable", "favours"):
                if r[c] == "not compared":                     # no comparison: one of the two fits did not pass
                    continue
                N.add(f"t10.hier.{SHORT[ds]}.{c}", r[c], src, "leave-one-participant-out comparison; recovery check")
        nodes = pd.read_csv(RESULTS / "review_hier_nodes.csv")
        N.add("t10.hier.nodes_worst", float(nodes.total.abs().max()), "results/review_hier_nodes.csv",
              "largest change of the total log-likelihood at a mode when the orthant integral uses 48 instead of 8 nodes")
        N.add("t10.hier.nodes_fine", 48, "results/review_hier_nodes.csv", "nodes per dimension of the accuracy check (src/hier_sign.node_check)")
        T = pd.read_csv(f)
        N.add("t10.hier.n_fits", len(T), "results/review_hier.csv", "constrained fits whose chains all finished")
        N.add("t10.hier.n_fits_passed", int(T.fit.str.startswith("NUTS").sum()), "results/review_hier.csv", "of these, passed the NUTS diagnostics")
        N.add("t10.hier.n_usable", sum(r["usable"] for r in s.values()), src, "data sets whose size estimate is usable (plan 10, C)")
        N.add("t10.hier.n_passed", sum(r["passed"] for r in s.values()), src, "hybrid fits that passed the NUTS diagnostics")
        chk = RESULTS / "review_hier_check.csv"                 # empty: the recovery check was not run (plan 10, addendum 3)
        for r in (pd.read_csv(chk) if chk.stat().st_size > 5 else pd.DataFrame()).itertuples():
            k = f"t10.check.{SHORT[r.dataset]}.{r.world.replace(', ', '_').replace(' ', '_')}"
            for c in ("n", "true_ms", "est_ms_mean", "est_ms_median", "bias_ms", "cover90", "upper_covers", "median_upper"):
                N.add(f"{k}.{c}", getattr(r, c), "results/review_hier_check.csv", "recovery check of the constrained hierarchical model")
    f = RESULTS / "review_neural.json"
    if f.exists():
        for d, r in json.loads(f.read_text()).items():
            for c in ("correlation_min", "correlation_max", "unique_min", "unique_max"):
                N.add(f"t10.neural.{d}.{c}", r[c], "results/review_neural.json", "per-rest offline gain against released RI, over the arms of the design")


def main() -> None:
    N = Numbers()
    task1(N)
    plan01c(N)
    data_counts(N)
    data_total(N)
    task2(N)
    task3(N)
    benchmarks(N)
    benchmark3_cv(N)
    task4(N)
    gain_sizes(N)
    review(N)
    review2(N)
    OUT.write_text(json.dumps(N.d, indent=1, ensure_ascii=False))
    print(f"wrote {len(N.d)} numbers to {OUT.relative_to(RESULTS.parent)}")


if __name__ == "__main__":
    main()
