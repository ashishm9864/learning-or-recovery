"""Write RESULTS_SUMMARY.md. Every number is read from results/ or the data manifests."""
from __future__ import annotations

import json

import pandas as pd

from .config import RESULTS
from .data_preprocess import OUT, RAW


def _pn(key: str):
    """A value from results/paper_numbers.json, or None (the summary must not fail if a task has not run)."""
    f = RESULTS / "paper_numbers.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    d = d.get("numbers", d)
    return d.get(key, {}).get("value")


def _realistic() -> str:
    """Task 2 and 3 correction of the Benchmark 2 recovery claim (idealised: one truth, identical people, i.i.d. noise)."""
    r, n80, fim = _pn("t2.Q2.r_G60_D4_N40"), _pn("t10.n80.prec.REC.T2.std.x1.50ms.standard.n80") or _pn("t3.validation.N80_50ms_T2"), _pn("t3.validation.fim_n80_recommended")
    if r is None:
        return "."
    out = (f". With realistic simulated people and slow fatigue in the truth (Task 2) it is not: r = {r:.2f} under D4 with "
           "40 people. The 60 s gain is the better-defined quantity, but it needs many people")
    if n80 is not None:
        out += (f": about {n80:.0f} for 80% power to detect a 50 ms gain under the recommended design (Task 3, by simulation"
                + (f"; the Fisher information predicted {fim:.0f}, far too optimistic" if fim is not None else "") + ")")
    return out + "."


def _realistic_q1() -> str:
    q = _pn("t2.Q1.any_offline_D1_N40")
    return (f" (with realistic simulated people, 40 per study, BIC picks some offline model in {100 * q:.0f}% of studies "
            "without offline learning; Task 2)" if q is not None else "")

ROOT = RESULTS.parent
DS = {"gupta_rickard_2024": "Gupta & Rickard 2024", "gupta_rickard_2022": "Gupta & Rickard 2022", "das_2025_exp1": "Das et al. 2025, Exp. 1"}
DS_ALL = {**DS, "das_2025_exp2": "Das et al. 2025, Exp. 2", "das_2025_exp3": "Das et al. 2025, Exp. 3", "das_2025_exp4": "Das et al. 2025, Exp. 4", "openneuro_ds006502": "OpenNeuro ds006502 (day 1)"}
NM = {"M_Full": "Full hybrid", "M_OnlineRI": "Online + RI", "M_OfflineOnly": "Offline only", "M_OfflineWithRI": "Offline + RI", "M_Descriptive": "Power law",
      "M_OnlineTwoRI": "Online + two-timescale RI", "M_FullTwoRI": "Hybrid + two-timescale RI", "M_FullLinRI": "Full hybrid, linear RI", "M_OnlineLinRI": "Online + linear RI",
      "M_FullInst": "Full hybrid, instantaneous offline step", "M_OfflineOnlyInst": "Offline only, instantaneous", "M_OfflineWithRIInst": "Offline + RI, instantaneous",
      "M_OfflineWithLinRI": "Offline + linear RI", "M_DescriptiveExp": "Exponential curve", "Persistence": "No change (last training blocks)"}
FIVE = ["M_Full", "M_OnlineRI", "M_OfflineOnly", "M_OfflineWithRI", "M_Descriptive"]
CONDS = ["S10", "S30", "M10", "M30"]


def csv(n: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / n)


def js(n: str) -> dict:
    return json.loads((RESULTS / n).read_text())


def nm(m: str) -> str:
    a, _, b = m.partition("|")
    return NM.get(a, a) + {"ridge_min": " (lowest forecast gain)", "ridge_max": " (highest forecast gain)", "": ""}[b]


def num(v, f: str = ".2f") -> str:
    try:
        return format(float(v), f)
    except ValueError:
        return str(v)


def pval(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def table(head: list[str], rows: list[list]) -> str:
    return "\n".join(["| " + " | ".join(map(str, r)) + " |" for r in (head, ["---"] * len(head), *rows)])


def ci(x: pd.Series, f: str = ".3f") -> str:
    lo, md, hi = x.quantile([.025, .5, .975])
    return f"{md:{f}} [{lo:{f}}, {hi:{f}}]"


def render() -> str:
    R1, fim, det, conf, rec = js("benchmark1_rival_worlds.json"), csv("benchmark2_fim.csv").set_index("design"), csv("benchmark2_detection.csv"), csv("benchmark2_confusion.csv"), csv("benchmark2_recovery.csv")
    prof2, des, noise = js("benchmark2_profiles.json")["summary"], js("benchmark2_designs.json")["designs"], js("noise_calibration.json")
    g, gh, gp, gb = csv("benchmark3_group_fits.csv"), csv("benchmark3_group_holdout.csv"), js("benchmark3_group_profiles.json"), csv("benchmark3_group_bootstrap.csv")
    ind, ih, pt, res = csv("benchmark3_individual_summary.csv"), csv("benchmark3_individual_holdout_summary.csv"), csv("benchmark3_paired_tests.csv"), csv("benchmark3_residual_checks.csv")
    pf, pp, pb, cv = csv("benchmark3_pooled_fits.csv"), js("benchmark3_pooled_profiles.json"), csv("benchmark3_pooled_bootstrap.csv"), csv("benchmark3_participant_cv_summary.csv")
    man, qc, aud = json.loads((RAW / "manifest.json").read_text()), json.loads((OUT / "qc_summary.json").read_text()), js("audit.json")
    o: list[str] = []
    P = o.append

    # ------------------------------------------------------------------ numbers for the headline
    e, r = R1["worlds"]["OnlineRI"], R1["worlds"]["OnlineRI"]["rivals"]["M_OfflineOnly"]
    pw = det[det.noise == "group"].set_index("design").power_kappa_0p15
    cm = conf[(conf.criterion == "BIC") & (conf.noise == "group")].set_index(["design", "generator"])
    rw = rec[(rec.population == "M_Full_wide") & (rec.noise == "group")].set_index(["design", "parameter"]).pearson_r
    J, JT = gp["joint"], gp["joint_train_only"]
    joint = g[(g.scale == "time") & ~g.first_seq_scored & (g.condition == "joint")].set_index("model").delta_bic_vs_best_of_5
    jf = g[(g.scale == "time") & g.first_seq_scored & (g.condition == "joint")].set_index("model").delta_bic_vs_best_of_5
    pairs = {("M_Full", "M_OnlineRI"), ("M_FullLinRI", "M_OnlineLinRI"), ("M_FullTwoRI", "M_OnlineTwoRI")}
    add_k = cv[[(x, y) in pairs for x, y in zip(cv.model_a, cv.model_b)]]        # every test of adding kappa
    sig = add_k.p_holm < 0.05
    n_up, n_dn = int((sig & (add_k.dll_lo > 0)).sum()), int((sig & (add_k.dll_hi < 0)).sum())
    n_ci = int(((add_k.dll_lo > 0) | (add_k.dll_hi < 0)).sum())
    top = add_k.loc[add_k.dll_lo.idxmax()]
    if n_up == len(add_k):
        verdict = "The human data support an offline contribution on top of reactive inhibition, in every data set."
    elif n_dn == len(add_k):
        verdict = "The human data favour online learning plus reactive inhibition; adding offline learning makes predictions worse in every data set."
    elif n_up == 0 and n_dn == 0:
        verdict = "**Weak identifiability.** These data sets cannot decide whether the gain across a break is learning or recovery."
    else:
        verdict = "The data sets disagree on whether offline learning improves prediction."

    P("# Is the break learning or recovery?\n")
    P("*Generated by `python -m src.summarise` from the files in `results/`. Do not edit by hand.*\n")
    P("## Headline\n")
    P(verdict + "\n")
    P(f"- **One break length cannot answer the question.** With 10 s rests only, κ and τc enter the model as a single number. The Fisher matrix has rank {fim['rank']['D1']} of {fim.n_params['D1']}, "
      f"so κ has no finite standard error however many people are tested. A purely offline model reproduces data from a world with no offline learning to within {1e3 * r['rms_gap_s']:.0f} ms, "
      f"and BIC picks that wrong model in {100 * cm.loc[('D1', 'M_OnlineRI'), 'M_OfflineOnly']:.0f}% of simulated group data sets"
      + _realistic_q1() + ".")
    P(f"- **Varying the breaks helps a lot, but not completely.** An optimised schedule raises power to detect κ = 0.15 from {100 * pw['D1']:.0f}% (fixed 10 s rests, {fim.total_rest_s['D1']:.0f} s in total) to {100 * pw['D4']:.0f}% (D4) "
      f"or {100 * pw['D5']:.0f}% (D5) at group-mean noise, using {fim.total_rest_s['D4']:.0f} s of rest. With fixed rests, adding up to the same total does not make κ identifiable. Even the optimised schedules do not pin down κ itself (true vs estimated r under D4 = {rw[('D4', 'kappa')]:.2f}). In this idealised benchmark the gain over a 60 s rest looked well recovered (r = {rw[('D4', 'K60')]:.2f})"
      + _realistic())
    P(f"- **In the 2024 group means, training alone says nothing about κ.** The joint 95% interval from training blocks is [{JT['ci_lo']:.2f}, {JT['ci_hi']:.2f}], the whole range. "
      f"Adding the test after the 300 s rest makes κ = 0 fit much worse (likelihood ratio {J['lr'][0]:.0f}), but that evidence depends on the assumed form of reactive inhibition.")
    five = joint[FIVE].sort_values()
    P(f"- **The best in-sample model depends on choices the data cannot settle.** Of the five specified models, {nm(five.index[0])} has the lowest joint BIC on group means (next: {nm(five.index[1])}, +{five.iloc[1]:.0f}). "
      f"If the first sequence of each block is scored, {nm(jf[FIVE].idxmin())} wins and the hybrid falls {jf['M_Full']:.0f} behind. "
      f"A control model with no offline learning, but with a fast and a slow form of inhibition, beats the hybrid by {joint['M_Full'] - joint['M_OnlineTwoRI']:.0f}. Adding offline learning to that control gains a further {joint['M_OnlineTwoRI'] - joint['M_FullTwoRI']:.0f}.")
    rr = ih[ih.split == "retention"].set_index(["dataset", "model"]).median_rmse
    P("- **Retention forecasts barely beat a trivial baseline.** Median error per person after the 300 s rest, best model vs assuming no change: " +
      "; ".join(f"{rr[d].min():.3f} vs {rr[d]['Persistence']:.3f} s ({DS[d]})" for d in ("gupta_rickard_2024", "gupta_rickard_2022")) + ".")
    P(f"- **{'Adding κ does not reliably improve' if n_up == 0 else 'Adding κ sometimes improves'} prediction for new people.** Of {len(add_k)} held-out tests (3 data sets, 3 forms of inhibition, with and without the final test), "
      f"{n_ci} {'has' if n_ci == 1 else 'have'} a 95% interval that excludes zero and {n_up + n_dn} {'is' if n_up + n_dn == 1 else 'are'} significant after Holm correction. "
      f"The strongest hint is {nm(top.model_a)} over {nm(top.model_b)} in {DS[top.dataset]} ({'training + test' if top.data == 'all' else 'training only'}): {top.sum_dll:+.0f} [{top.dll_lo:+.0f}, {top.dll_hi:+.0f}] log-likelihood units, uncorrected p = {top.p:.3f}. "
      "This is absence of evidence, not evidence that κ = 0.\n")

    # ---------------------------------------------------------------------------------- data
    P("## 1. Data\n")
    rows = []
    for ds, groups in qc["groups"].items():
        for c, q in groups.items():
            rows.append([DS_ALL[ds], c, q["sessions"], q["n_excluded"], q["n_analysed"], q["sequences"], f"{q['pct_use']:.0f}%", f"{q['median_y_s']:.2f}"])
    P(table(["Data set", "Group", "Sessions in files", "Excluded", "Analysed", "Correct sequences", "Scored", "Median time (s)"], rows) + "\n")
    tot = {ds: (sum(q["sessions"] for q in v.values()), sum(q["n_analysed"] for q in v.values())) for ds, v in qc["groups"].items()}
    P("Totals: " + "; ".join(f"{DS_ALL[k]}: {a} sessions, {b} analysed" for k, (a, b) in tot.items()) + ".\n")
    P("S = 5 sequences per block, M = 15 (2024); 10 or 30 is the rest in seconds. The 2022 blocks are time-limited. All Gupta & Rickard groups are tested after a 300 s rest.\n")
    mt = qc["rules"]["min_train"]
    P(f"**Exclusions.** Participants with fewer than {mt['gupta_rickard_2024']} scored training sequences are dropped ({mt['das_2025_exp1']} for Das, where the first practice period is short; Das is only analysed with dynamics shared across participants). "
      f"Not scored, but still counted as practice: the first sequence of a block, sequences right after an error, sequences with inconsistent key labels, and outliers beyond {qc['rules']['mad_cutoff']:.0f} scaled MADs on log time. Outlier limits are computed separately for training and test.\n")
    P("**Discrepancies with the papers.** The 2024 text reports N = 148 but its group sizes, and the files, sum to 168. The 2022 abstract reports 159; the files hold 160 IDs and 161 sessions. One ID occurs in two groups in each study, so participants are keyed by study, group and ID. "
      "Das Experiments 2-4 were added on 9 Dec 2026 (analysis_plan/01c). Experiment 2 files contain recruitment IDs and free-text demographics: they are stored under anonymous names and read through a four-column whitelist, so neither ever enters the processed data or results. "
      "The benchmark analyses in sections 2-4 below use only the first three data sets; Das Experiments 2-4 are analysed in results/task1_report.md.\n")
    files = [(k, f) for k, v in man["sources"].items() for f in v]
    P(f"**Files.** {len(files)} files, all verified against the repository's checksum (OSF: SHA-256; OpenNeuro: MD5 of the pinned S3 object version, with our SHA-256 recorded). Full list: `data/raw/manifest.json`.\n")
    P("<details><summary>File names and checksums</summary>\n")
    P(table(["File", "Source", "Bytes", "SHA-256"], [[f"`{f['file'].replace('data/raw/', '')}`", f.get("osf_node") and f"OSF {f['osf_node']}" or f.get("repository"), f["bytes"], f"`{f['sha256']}`"] for _, f in files]))
    P("\n</details>\n")

    # ----------------------------------------------------------------------------- benchmark 1
    P("## 2. Benchmark 1: rival worlds\n\n![Figure 1](figures/fig1_rival_worlds.png)\n")
    P(f"12 blocks of 10 sequences, 10 s rests. Noise is calibrated on the 2024 data: SD {R1['sigma_group']:.3f} s for group means, {R1['sigma_individual']:.3f} s for one person (N = {noise['n_individuals']}).\n")
    rows = []
    for w, v in R1["worlds"].items():
        for m, q in v["rivals"].items():
            rows.append([NM[f"M_{w}"], nm(m), f"{1e3 * q['rms_gap_s']:.1f}", f"{q['rms_gap_over_sigma_group']:.2f}", f"{1e3 * q['mean_micro_offline_true']:.0f} / {1e3 * q['mean_micro_offline_rival']:.0f}",
                         f"{q['jump_ks_distance']:.3f}", f"{q['delta_bic_noisy_rival_minus_truth']:+.1f}", f"{1e3 * v['probe'][-1]:.0f} / {1e3 * q['probe'][-1]:.0f}"])
    P(table(["True world", "Fitted rival", "RMS gap (ms)", "Gap / group noise", "Offline gain, true / rival (ms)", "Jump KS distance", "ΔBIC, rival − truth", "Gain over 300 s probe, true / rival (ms)"], rows) + "\n")
    P("ΔBIC comes from one noisy data set; negative means the wrong model wins. The full hybrid contains the other mechanistic models, so a zero gap there is expected.\n")

    # ----------------------------------------------------------------------------- benchmark 2
    P("## 3. Benchmark 2: identifiability and design\n\n![Figure 2](figures/fig2_identifiability.png)\n\n![Figure 3](figures/fig3_optimal_design.png)\n")
    rows = [[d, q.description, f"{q['rank']}/{q.n_params}", num(q.condition_number, ".2e"), num(q.log_det, ".1f"), num(q.se_kappa, ".3f"), f"{q.se_K10:.3f}", f"{q.expected_lr_vs_kappa0:.2f}", f"{q.total_rest_s:.0f}"] for d, q in fim.iterrows()]
    P(table(["Design", "Breaks", "FIM rank", "Condition number", "log det FIM", "SE(κ)", "SE of 10 s gain", "Expected LR vs κ = 0", "Total rest (s)"], rows) + "\n")
    P("Evaluated at one assumed truth (κ = 0.15, τc = 30 s, τr = 50 s) with group-mean noise. For a singular matrix the determinant is zero.\n")
    P("D4 schedule (s): " + ", ".join(f"{v:.0f}" for v in des["D4"]) + ".  \nD5 schedule (s): " + ", ".join(f"{v:.0f}" for v in des["D5"]) + ".\n")
    runs = js("benchmark2_designs.json")["optimiser"]["D5"]["polish_criteria"]
    P(f"D5 is the best of {len(runs)} independent searches; {sum(v > max(runs) - 0.01 for v in runs)} reached the same expected LR within 0.01.\n")
    P("**Profile likelihood of κ** (40 simulated group data sets per design):\n")
    P(table(["Design", "Median 95% CI width", "CI excludes 0", "CI has an upper limit", "CI contains the truth"],
            [[d, f"{v['median_ci_width']:.2f}", f"{100 * v['frac_excluding_zero']:.0f}%", f"{100 * v['frac_bounded_above']:.0f}%", f"{100 * v['coverage']:.0f}%"] for d, v in prof2.items()]) + "\n")
    P("**Negative result.** Even under D4 the profile rises towards κ = 0 but stays flat towards κ = 1. A large κ with very slow consolidation gives nearly the same gain over every tested rest. The Cramér–Rao standard error is a local quantity and misses this.\n")
    P("**Model recovery by BIC** (200 simulations per row):\n")
    rows = [[d, "group mean" if lv == "group" else "one person", nm(q.generator), *[f"{100 * q[m]:.0f}%" for m in ("M_OnlineRI", "M_OfflineOnly", "M_Full")]]
            for d in ("D1", "D4", "D5") for lv in ("group", "individual") for _, q in conf[(conf.criterion == "BIC") & (conf.design == d) & (conf.noise == lv)].iterrows()]
    P(table(["Design", "Noise", "True model", "chose Online + RI", "chose Offline only", "chose Full"], rows) + "\n")
    P("AIC versions and designs D2 and D3: `results/benchmark2_confusion.csv`.\n")
    P("**Power to reject κ = 0** (true κ = 0.15, threshold calibrated by simulation to 5% false positives):\n")
    q = det.pivot(index="design", columns="noise", values="power_kappa_0p15")
    P(table(["Design", "Group mean", "One person"], [[d, f"{100 * v.group:.0f}%", f"{100 * v.individual:.0f}%"] for d, v in q.iterrows()]) + "\n")
    P("**Parameter recovery**, correlation of true and estimated values (wide spread of true κ, group noise):\n")
    P(table(["Design", "κ", "10 s gain", "60 s gain", "η", "τr"], [[d, *[f"{rw[(d, p)]:.2f}" for p in ("kappa", "K10", "K60", "eta", "tau_r")]] for d in ("D1", "D2", "D3", "D4", "D5")]) + "\n")

    # ----------------------------------------------------------------------------- benchmark 3
    P("## 4. Benchmark 3: human data\n\n![Figure 4](figures/fig4_human_fits.png)\n\n### 4.1 Group means (Gupta & Rickard 2024)\n")
    P("ΔBIC against the best of the five main models; lower is better. *Joint* shares the dynamics across the four groups.\n")
    t = g[(g.scale == "time") & ~g.first_seq_scored].pivot(index="model", columns="condition", values="delta_bic_vs_best_of_5")
    order = FIVE + ["M_OnlineTwoRI", "M_FullTwoRI"] + [m for m in t.index if m not in FIVE + ["M_OnlineTwoRI", "M_FullTwoRI"]]
    P(table(["Model", *CONDS, "Joint"], [[("**" + nm(m) + "**") if m in FIVE else nm(m), *[f"{t.loc[m, c]:.1f}" for c in (*CONDS, "joint")]] for m in order]) + "\n")
    P("Models in bold are the five specified ones; the rest are sensitivity and control models.\n")
    P(f"**Sensitivity to scoring the first sequence of each block.** If those sequences are scored, the joint ranking changes: " + ", ".join(f"{nm(m)} {jf[m]:.1f}" for m in jf[FIVE].sort_values().index) +
      f". The hybrid's advantage over Online + RI ({joint['M_OnlineRI'] - joint['M_Full']:+.1f}) becomes {jf['M_OnlineRI'] - jf['M_Full']:+.1f}. Start-up slowing is in none of the models, so the main analysis leaves these sequences out, but **the ranking is not robust to this choice**.\n")
    sc = g[~g.first_seq_scored & (g.condition == "joint")].pivot(index="model", columns="scale", values="delta_bic_vs_best_of_5").loc[FIVE]
    P("**Sensitivity to the response scale** (joint ΔBIC within each scale):\n")
    P(table(["Model", "Time (s)", "Log time", "Keys per second"], [[nm(m), *[f"{sc.loc[m, s]:.1f}" for s in ("time", "logtime", "rate")]] for m in FIVE]) + "\n")
    P("**κ profile intervals** (95%; the search range ends at 0.999):\n")
    P(table(["Data", "Best κ, training + test", "95% CI", "LR of κ = 0", "Best κ, training only", "95% CI", "LR of κ = 0"],
            [[c if c != "joint" else "Joint", *sum([[f"{q['mle']:.2f}", f"[{q['ci_lo']:.2f}, {q['ci_hi']:.2f}]", f"{q['lr'][0]:.1f}"] for q in (gp[c], gp[f"{c}_train_only"])], [])] for c in (*CONDS, "joint")]) + "\n")
    P("These intervals assume independent errors and a correct model. Both are doubtful, so they are too narrow.\n")
    P(f"**Bootstrap over participants** ({len(gb)} resamples, joint fit; median and 95% interval):\n")
    P(table(["Quantity", "Median [95%]"], [
        ["BIC, Online + RI minus Full hybrid", ci(gb.dbic_online_minus_full, ".1f")], ["BIC, Online + two-timescale RI minus Full hybrid", ci(gb.dbic_twoRI_minus_full, ".1f")],
        ["BIC, Online + two-timescale RI minus the same with κ", ci(gb.dbic_twoRI_minus_fulltwoRI, ".1f")], ["κ, Full hybrid", ci(gb.kappa)], ["10 s offline gain, Full hybrid", ci(gb.K10)], ["10 s offline gain, with two-timescale RI", ci(gb.K10_given_twoRI)]]) + "\n")

    P("### 4.2 Held-out prediction, group means\n")
    h = gh[~gh.first_seq_scored]
    b = h[h.split == "blocks"].pivot(index="model", columns="condition", values="rmse")
    P("RMSE (s) on held-out training blocks (5 folds; block 1 is always in the training folds):\n")
    P(table(["Model", *CONDS], [[nm(m), *[f"{b.loc[m, c]:.3f}" for c in CONDS]] for m in FIVE]) + "\n")
    rt = h[h.split == "retention_joint"]
    b, s = rt.pivot(index="model", columns="condition", values="rmse"), rt.pivot(index="model", columns="condition", values="bias")
    P("Forecast of the test after 300 s, fitted jointly to training blocks only. Cells are RMSE (bias) in s; negative bias means people were faster than forecast:\n")
    P(table(["Model", *CONDS], [[nm(m), *[f"{b.loc[m, c]:.3f} ({s.loc[m, c]:+.3f})" for c in CONDS]] for m in FIVE + ["M_OnlineTwoRI"]]) + "\n")
    best = b.loc[FIVE].idxmin()
    P(f"No model wins everywhere (best per group: {', '.join(f'{c} {nm(best[c])}' for c in CONDS)}). " + ("**Every model underestimates the improvement after the long rest in every group.**\n" if (s < 0).all().all() else "\n"))

    P("### 4.3 Individual fits\n")
    P(table(["Data set", "Model", "Mean BIC", "Mean ΔBIC", "Median ΔBIC", "Best for", "≥3 restarts agree", "Parameter at a bound"],
            [[DS[q.dataset], nm(q.model), f"{q.mean_bic:.1f}", f"{q.mean_delta_bic:.1f}", f"{q.median_delta_bic:.1f}", f"{100 * q.frac_best:.0f}%", f"{100 * q.frac_agree3:.1f}%", f"{100 * q.frac_at_bounds:.0f}%"]
             for _, q in ind.iterrows()]) + "\n")
    P("BIC penalises the hybrid heavily here, and the simulations above show that single-person fits usually cannot recover the true model. These percentages are not a census of mechanisms.\n")
    P("**Paired Wilcoxon tests against Online + RI**, Holm-corrected over all pairs within each family:\n")
    rows = []
    for _, q in pt[pt.metric.isin(["bic", "aic", "blocks_rmse", "retention_rmse"]) & ((pt.model_a == "M_OnlineRI") | (pt.model_b == "M_OnlineRI"))].iterrows():
        f = 1 if q.model_b == "M_OnlineRI" else -1
        rows.append([DS[q.dataset], {"bic": "BIC", "aic": "AIC", "blocks_rmse": "Held-out block RMSE", "retention_rmse": "Retention RMSE"}[q.metric], nm(q.model_a if f == 1 else q.model_b), q.n, f"{f * q.median_a_minus_b:+.3f}", pval(q.p_holm)])
    P(table(["Data set", "Metric", "Model", "n", "Median difference from Online + RI", "p (Holm)"], rows) + "\n")
    P("Positive differences favour Online + RI. All pairs: `results/benchmark3_paired_tests.csv`.\n")
    P("**Held-out prediction, medians over participants:**\n")
    P(table(["Data set", "Split", "Model", "RMSE (s)", "Bias (s)", "Log predictive density", "n"], [[DS[q.dataset], q.split, nm(q.model), f"{q.median_rmse:.3f}", f"{q.median_bias:+.3f}", f"{q.median_lpd:.2f}", q.n] for _, q in ih.iterrows()]) + "\n")
    P("One person's training has a single break length, so an offline model's forecast for 300 s is a range. Its two ends are listed separately.\n")
    for ds in ("gupta_rickard_2024", "gupta_rickard_2022"):
        q = ih[(ih.dataset == ds) & (ih.split == "retention")].set_index("model").median_rmse
        P(f"- {DS[ds]}: lowest median retention RMSE is {nm(q.idxmin())} ({q.min():.3f} s); simply assuming no change gives {q['Persistence']:.3f} s; Online + RI gives {q['M_OnlineRI']:.3f} s.")
    P("\n**Residual checks** (median over participants, full hybrid):\n")
    P(table(["Data set", "Scale", "Skew", "Excess kurtosis", "Spread vs fitted value (r)", "Lag-1 autocorrelation"], [[DS[q.dataset], {"time": "time", "logtime": "log time", "rate": "keys per second"}[q.scale], *[f"{q[c]:.2f}" for c in ("skew", "excess_kurtosis", "abs_resid_vs_fit_r", "lag1_autocorr")]] for _, q in res.iterrows()]) + "\n")
    P("Residuals are closest to Gaussian in keys per second. They are autocorrelated on every scale, so BIC differences overstate the evidence.\n")

    P("### 4.4 Shared dynamics across participants, all three data sets\n")
    t = pf.pivot(index="model", columns="dataset", values="bic")
    t = t - t.min()
    P("ΔBIC within each data set. Each person keeps their own start level, asymptote and inhibition weight:\n")
    P(table(["Model", *DS.values()], [[nm(m), *[f"{t.loc[m, d]:.0f}" for d in DS]] for m in FIVE + ["M_OnlineLinRI", "M_FullLinRI", "M_OnlineTwoRI", "M_FullTwoRI"]]) + "\n")
    P("The power law and Offline only have one parameter fewer per person, which matters for Das, where each person contributes few sequences.\n")
    gr = pb.groupby("dataset")
    P(f"**Offline estimates** (95% profile CI; participant bootstrap with {int(gr.size().iloc[0])} resamples):\n")
    P(table(["Data set", "κ, profile CI", "κ, bootstrap", "10 s gain, bootstrap", "10 s gain with two-timescale RI, bootstrap"],
            [[DS[d], f"{pp[d]['mle']:.3f} [{pp[d]['ci_lo']:.3f}, {pp[d]['ci_hi']:.3f}]", ci(gr.get_group(d).kappa), ci(gr.get_group(d).K10), ci(gr.get_group(d).K10_given_twoRI)] for d in DS]) + "\n")
    P("κ cannot be negative, so bootstrap intervals above zero are not by themselves a test of κ = 0. The next table is.\n")
    P("**Does it predict new people?** Dynamics are fitted to 9/10 of the participants and scored on the rest. Positive values favour the first model:\n")
    P(table(["Data set", "Data used", "Comparison", "n", "Held-out log-likelihood gain [95%]", "Better for", "p (Holm)"],
            [[DS[q.dataset], "training + test" if q.data == "all" else "training only", f"{nm(q.model_a)} vs {nm(q.model_b)}", q.n, f"{q.sum_dll:+.0f} [{q.dll_lo:+.0f}, {q.dll_hi:+.0f}]", f"{100 * q.frac_a_better:.0f}%", pval(q.p_holm)] for _, q in cv.iterrows()]) + "\n")

    # --------------------------------------------------------------------------------- audit
    P("## 5. Audit\n")
    P(f"{aud['counts']['PASS']} passed, {aud['counts']['FLAG']} flagged, {aud['counts']['FAIL']} failed. A flag is a limitation to report, not a software error.\n")
    P(table(["Status", "Check", "Detail"], [[c["status"], c["check"], c["detail"]] for c in aud["checks"]]) + "\n")

    P("## 6. Limitations\n")
    P("""- Design results are computed at assumed parameter values. Other true values would give somewhat different optimal schedules and power; `D4r` in the design table is optimised over a range of values.
- The optimised schedules have not been tested on people. They also confound break length with time in session, so a real experiment should counterbalance the order across participants.
- The models omit start-up slowing after a rest, fatigue, forgetting and changes of strategy. The sensitivity to first sequences shows that this matters.
- Participants in one analysis share dynamics or are fitted separately. A hierarchical model would sit between the two.
- Errors are treated as independent, but residuals are autocorrelated.
- The two-timescale inhibition model and the held-out-participant test were added during this analysis, after the first fits had been seen. Both are exploratory.
- Gupta & Rickard (2024) already reported poor recovery of their offline parameter and called for models of this kind. This project extends that point; it does not discover it.
""")
    P("## 7. Next steps\n")
    P("""1. **Run a study with varied breaks.** Use the Task 3 design (`docs/recommended_protocol.md`), with break order counterbalanced, and pre-register the gain over a 60 s rest (G60) as the outcome instead of κ. The kit in `kit/` implements it: a browser task, the analysis script `src/kit_analysis.py` and a draft preregistration in OSF format (`docs/preregistration.md`). See `kit/README.md`.
2. **Analyse groups, not single people.** Power for one person is low under every design tested.
3. **Guitar-timing pilot (phone or keyboard).** Record a timestamp and an identity (note, string or key) for every onset, plus the real start and end of each block. Write them as a CSV with the columns `participant, block, event, t, id`, then read it with `read_onsets_csv`, score it with `events_to_sequences(…, pattern=<your riff>)` and apply `apply_qc` (all in `src/data_preprocess.py`). `rest_before` is then the measured rest. The analysis never writes new data into the published results.

   Use at least three clearly different rest lengths. For timing accuracy instead of speed, put the timing error in `y`; it must be positive and fall with practice. Measure the phone's audio latency jitter first, because it adds directly to the noise.
""")
    P("## References\n")
    P("""Bibliographic details from PubMed.

- Das et al. 2025, *PNAS*. [doi:10.1073/pnas.2509233122](https://doi.org/10.1073/pnas.2509233122)
- Gupta & Rickard 2024, *Scientific Reports*. [doi:10.1038/s41598-024-52726-9](https://doi.org/10.1038/s41598-024-52726-9)
- Gupta & Rickard 2022, *npj Science of Learning*. [doi:10.1038/s41539-022-00140-z](https://doi.org/10.1038/s41539-022-00140-z)
""")
    return "\n".join(o)


if __name__ == "__main__":
    (ROOT / "RESULTS_SUMMARY.md").write_text(render())
    print("wrote RESULTS_SUMMARY.md")
