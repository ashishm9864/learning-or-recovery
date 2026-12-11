"""Paper tables, generated from results files (Task 5). Do not edit the output by hand.

python -m src.tables   ->  paper/tables/<name>.md (pandoc pipe table) and <name>.tex (booktabs), plus captions.json

Main:          table1_datasets, table2_human_evidence, table3_designs
Supplementary: tableS1_task2_verdicts, tableS2_published_designs, tableS3_fallback_fits, tableS4_hierarchical
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import OUT_ROOT, RESULTS

OUT = OUT_ROOT / "paper" / "tables"

DS = {  # id: (short name used in the results tables, source)
    "gupta_rickard_2024": ("G&R 2024", "Gupta & Rickard (2024)"),
    "gupta_rickard_2022": ("G&R 2022", "Gupta & Rickard (2022)"),
    "das_2025_exp1": ("Das Exp. 1", "Das et al. (2025), Exp. 1"),
    "das_2025_exp2": ("Das Exp. 2", "Das et al. (2025), Exp. 2"),
    "das_2025_exp3": ("Das Exp. 3", "Das et al. (2025), Exp. 3"),
    "das_2025_exp4": ("Das Exp. 4", "Das et al. (2025), Exp. 4"),
    "openneuro_ds006502": ("ds006502", "Dash et al. (2025), OpenNeuro ds006502"),
}
# Schedules as coded in human.SCHEDULES and data_preprocess._gr_blocks (text, not numbers from results).
DESIGN = {
    "gupta_rickard_2024": "M groups 12, S groups 36 training blocks; 10 or 30 s rests; then a 300 s rest and a test",
    "gupta_rickard_2022": "as G&R 2024, with one extra warm-up block before the test",
    "das_2025_exp1": "Breaks: practice in short blocks with 10 s rests; No-Breaks: the same practice without them; "
                     "both have two 303 s rests",
    "das_2025_exp2": "as Exp. 1 (online)",
    "das_2025_exp3": "10 blocks with 10 s rests; repeating or non-repeating sequence",
    "das_2025_exp4": "as Exp. 3",
    "openneuro_ds006502": "36 blocks of 10 s practice and 10 s rest",
}
USE = {"das_2025_exp3": "Task 1 only", "das_2025_exp4": "Task 1 only"}
DATASETS4 = ("gupta_rickard_2024", "gupta_rickard_2022", "das_2025_exp1", "das_2025_exp2", "openneuro_ds006502")
GROUP_LABEL = {"NoBreaks": "No-Breaks", "Nonrepeating": "non-repeating", "Repeating": "repeating"}


def _num(x, nd=0) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{x:,.{nd}f}" if abs(x) >= 1000 else f"{x:.{nd}f}"


def _p(x) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return "< 0.001" if x < 0.001 else f"{x:.3f}"


def _tex_escape(s: str) -> str:
    rep = {"&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_", "–": "--", "−": "$-$", "±": r"$\pm$", "≥": r"$\geq$",
           "≤": r"$\leq$", "<": r"$<$", ">": r"$>$", "κ": r"$\kappa$", "τ": r"$\tau$", "·": r"$\cdot$", "×": r"$\times$",
           "Δ": r"$\Delta$", "†": r"$^{\dagger}$", "ρ": r"$\rho$"}
    return "".join(rep.get(ch, ch) for ch in str(s))


def write(name: str, d: pd.DataFrame, caption: str, numbers: dict, notes: str = "", align: str | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cols = list(d.columns)
    md = [f"Table: {caption}", "", "| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in d.itertuples(index=False)]
    if notes:
        md += ["", notes]
    (OUT / f"{name}.md").write_text("\n".join(md) + "\n")
    align = align or "l" + "r" * (len(cols) - 1)
    tex = [r"\begin{table}[htbp]", r"\centering", r"\small", rf"\caption{{{_tex_escape(caption)}}}", rf"\label{{tab:{name}}}",
           r"\begin{adjustbox}{max width=\linewidth}",          # shrink wide tables to the text width (needs adjustbox)
           rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(_tex_escape(c) for c in cols) + r" \\", r"\midrule"]
    tex += [" & ".join(_tex_escape(v) for v in r) + r" \\" for r in d.itertuples(index=False)]
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}"]
    if notes:
        tex += [rf"\par\smallskip\parbox{{0.95\linewidth}}{{\footnotesize {_tex_escape(notes)}}}"]
    tex += [r"\end{table}"]
    (OUT / f"{name}.tex").write_text("\n".join(tex) + "\n")
    f = OUT / "captions.json"
    cap = json.loads(f.read_text()) if f.exists() else {}
    cap[name] = dict(text=caption, notes=notes, numbers=numbers)
    f.write_text(json.dumps(cap, indent=1, ensure_ascii=False, default=float))
    print(f"wrote {OUT / name}.md/.tex", flush=True)


def table1_datasets() -> None:
    d = pd.read_csv(RESULTS / "data_summary.csv")
    rows = []
    for ds, x in d.groupby("dataset", sort=False):
        groups = ", ".join(f"{GROUP_LABEL.get(r.group, r.group)} {r.analysed}" for r in x.itertuples())
        rows.append({"Data set": DS[ds][1], "Design": DESIGN[ds], "Sessions in files": int(x.sessions.sum()),
                     "Analysed": int(x.analysed.sum()), "Analysed per group": groups, "Used in": USE.get(ds, "Tasks 1 and 4")})
    t = pd.DataFrame(rows)
    write("table1_datasets", t,
          f"Public data sets re-analysed. {int(t['Analysed'].sum())} of {int(t['Sessions in files'].sum())} sessions were "
          "analysed after the pre-specified exclusion rule (fewer than 40 usable training sequences for Gupta & Rickard and "
          "ds006502, fewer than 5 for Das et al.).",
          dict(sessions=int(t["Sessions in files"].sum()), analysed=int(t["Analysed"].sum())),
          "Counts from results/data_summary.csv. Each Gupta & Rickard session is treated as one participant; the published "
          "counts differ from the files (see Methods).", align="p{3.2cm}p{4.6cm}rrp{3.2cm}l")


def table2_human_evidence() -> None:
    s = json.loads((RESULTS / "task4_summary.json").read_text())
    boot = {r["dataset"]: r for r in s["bootstrap"]["rows"] if r["pair"] == "RI2" and r["spread"]}
    ext = {r["dataset"]: r for r in s["bootstrap"].get("extension", {}).get("rows", [])}
    gf = RESULTS / "gain_sizes.csv"
    size = {(r.dataset, r.estimator): r for r in pd.read_csv(gf).itertuples()} if gf.exists() else {}
    n = pd.read_csv(RESULTS / "data_summary.csv").groupby("dataset").analysed.sum()
    rows, nums, B, Be = [], {}, None, None
    EST = {"pooled": "Gain, ms: pooled fits", "hier_pos": "Gain, ms: hierarchical, slowing only",
           "hier_planned": "Gain, ms: hierarchical, as planned"}
    for ds in DATASETS4:
        short = DS[ds][0]
        b, e = boot.get(ds), ext.get(ds)
        if b is None:                              # smoke runs may skip a data set
            continue
        B = b["B"]
        extended = e is not None and e["B"] > b["B"]
        if extended:
            Be = e["B"]
        e_txt = f"{_p(e['p_holm'])} ({_p(e['p_holm_mc_hi'])})" if extended else "not extended"
        g = {k: size.get((ds, k)) for k in EST}
        rows.append({"Data set": short, "N": int(n.get(ds, 0)), "LR": _num(b["lr_obs"], 1), "Null 95%": _num(b["lr_null_q95"], 1),
                     "Holm p, planned (MC upper)": f"{_p(b['p_holm'])} ({_p(b['p_holm_mc_hi'])})",
                     "Holm p, extended (MC upper)": e_txt,
                     **{lab: f"{_num(g[k].ms)} [{_num(g[k].ms_lo)}, {_num(g[k].ms_hi)}]" if g[k] is not None else "–"
                        for k, lab in EST.items()}})
        nums[short] = dict(lr=b["lr_obs"], p_holm=b["p_holm"], p_holm_mc_hi=b["p_holm_mc_hi"],
                           p_holm_ext=e["p_holm"] if extended else None, p_holm_ext_mc_hi=e["p_holm_mc_hi"] if extended else None,
                           **{f"ms_{k}": g[k].ms if g[k] is not None else None for k in EST})
    if B is not None:
        rows = [{(f"Holm p, B = {B} (MC upper)" if k == "Holm p, planned (MC upper)" else
                  f"Holm p, B = {Be:,} (MC upper)" if (k == "Holm p, extended (MC upper)" and Be) else k): v
                 for k, v in r.items()} for r in rows]
    t = pd.DataFrame(rows)
    nsig = s["bootstrap"]["n_significant"]
    ext_all = s["bootstrap"].get("extension", {})
    write("table2_human_evidence", t,
          "A model without offline learning against the same model with it, in five data sets (two-timescale RI and restart "
          f"terms in both). Pre-planned calibrated likelihood-ratio test: Holm p < 0.05 in {nsig} of 5 data sets at B = {B}"
          + (f"; in the exploratory extension to B = {Be:,}, {len(ext_all.get('robust_to_mc_error', []))} stay below 0.05 even at "
             "the Monte Carlo upper limit" if Be else "")
          + ". Last three columns (exploratory): the gain over a 60 s rest in three versions of the model with offline "
          "learning, with 90% intervals. They disagree, so the size of the gain is not established.",
          nums,
          "LR: observed likelihood ratio; Null 95%: 95th percentile of the LR in data simulated without offline learning. "
          "MC upper: Holm multiplier applied to the upper end of the Clopper–Pearson 95% interval of p, i.e. the Holm p "
          "allowing for Monte Carlo error from the finite number of simulated data sets. The extension (more simulations where "
          "p was near 0.05) was decided after the planned run and is exploratory. Pooled fits: the fits behind the tests, in "
          "which RI and warm-up can only slow each person (interval from resampling participants). Hierarchical, slowing only: "
          "the average RI and warm-up terms are constrained to slow people. Hierarchical, as planned: they may also speed "
          "people up, and did (Table S4 gives these fits in full). A rejected model shows that something is missing from it, "
          "not what is missing.",
          align="lrrrrrrrr")


def tableS4_hierarchical() -> None:
    """The planned hierarchical fits: size of the gain, upper bound and leave-one-participant-out comparison (Task 4)."""
    s = json.loads((RESULTS / "task4_summary.json").read_text())
    if not (RESULTS / "task4_posteriors.csv").exists() or not (RESULTS / "gain_sizes.csv").exists():
        return
    loo = {r["dataset"]: r for r in s.get("loo", {}).get("rows", []) if r["ri"] == "RI2"}
    post = {r.dataset: r for r in pd.read_csv(RESULTS / "task4_posteriors.csv").itertuples() if r.model == "Hyb_RI2_R1"}
    hf = RESULTS / "task4_heterogeneity.csv"
    het = {r.dataset: r for r in pd.read_csv(hf).itertuples()} if hf.exists() else {}
    size = {r.dataset: r for r in pd.read_csv(RESULTS / "gain_sizes.csv").itertuples() if r.estimator == "hier_planned"}
    hs = s.get("heterogeneity", {})
    rows, nums = [], {}
    for ds in DATASETS4:
        short = DS[ds][0]
        lo, pr, h, z = loo.get(short), post.get(short), het.get(short), size.get(ds)
        if pr is None:
            continue
        rows.append({"Data set": short, "Fit": pr.used.split(" (")[0],
                     "G60, fraction [90% CrI]": f"{h.G60_median:.2f} [{h.G60_q05:.2f}, {h.G60_q95:.2f}]" if h is not None else "–",
                     "Gain, ms [90% CrI]": f"{_num(pr.G60_ms_median)} [{_num(pr.G60_ms_q05)}, {_num(pr.G60_ms_q95)}]",
                     "95% upper bound, ms": _num(pr.G60_ms_q95),
                     "P(mean RI term < 0)": f"{z.p_beta_neg:.2f}" if z is not None else "–",
                     "P(mean warm-up < 0)": f"{z.p_omega_neg:.2f}" if z is not None else "–",
                     "ΔLOO ± SE": (f"{_num(lo['delta_Hyb_minus_On'], 1)} ± {_num(lo['se'], 1)}{' †' if lo['flagged_unreliable'] else ''}"
                                   if lo is not None else "–")})
        nums[short] = dict(g60=h.G60_median if h is not None else None, g60_ms=pr.G60_ms_median,
                           p_beta_neg=z.p_beta_neg if z is not None else None,
                           loo=lo["delta_Hyb_minus_On"] if lo else None, loo_se=lo["se"] if lo else None)
    nums["heterogeneity"] = {k: hs.get(k) for k in ("tau_median", "tau_q05", "tau_q95", "I2", "Q", "ms_fold")}
    het_txt = (f" Between-data-set SD of G60 (random effects, exploratory): τ = {hs['tau_median']:.2f} [{hs['tau_q05']:.2f}, "
               f"{hs['tau_q95']:.2f}]; I² = {100 * hs['I2']:.0f}% (normal approximation)." if "I2" in hs else "")
    write("tableS4_hierarchical", pd.DataFrame(rows),
          "The planned hierarchical fits of the model with offline learning. Read with caution: RI and warm-up could speed "
          "people up in these fits, and on average they did, so the gain is not what is left after recovery." + het_txt,
          nums,
          "G60 as a fraction of the remaining skill gap, and as a gain over a 60 s rest in ms at each data set's own speed "
          "scale. CrI: credible interval; its upper end is the one-sided 95% upper bound. P(mean < 0): posterior probability "
          "that the average term speeds people up. ΔLOO: leave-one-participant-out difference in expected log predictive "
          "density, positive favours the model with offline learning. † LOO unreliable (more than 5 participants with "
          "Pareto-k > 0.7, or not all refitted). Laplace: NUTS failed its diagnostics twice and the planned Laplace "
          "approximation is used (Table S3).", align="llrrrrrr")


def table3_designs() -> None:
    s = json.loads((RESULTS / "task3_summary.json").read_text())
    v = s["validation"]
    rec = v["recommended"]
    pw = pd.read_csv(RESULTS / "task3_validation_power.csv")
    n80 = pd.read_csv(RESULTS / "task2_n80.csv") if (RESULTS / "task2_n80.csv").exists() else None
    names = {rec: "Recommended (Task 3)", "D1": "D1: 10 s rests", "D1L": "D1L: 10 s rests, long session", "D4": "D4: optimised (Task 2)"}
    rows, nums = [], {}
    for dname in (rec, "D4", "D1L", "D1"):
        x = pw[(pw.design == dname) & (pw.family == "T2")]
        if x.empty:                                 # smoke runs validate fewer designs
            continue
        p40 = x[(x.N == 40) & (x.effect_ms == 50.0)]
        nmax = int(x.N.max())

        def n80_of(eff):
            y = x[x.effect_ms == eff].sort_values("N")
            hit = y[y.power_RI2 >= 0.8]
            if hit.empty:
                return f"> {nmax}"
            i = y.index.get_loc(hit.index[0])
            if i == 0:
                return f"≤ {int(y.N.iloc[0])}"
            a, b = y.iloc[i - 1], y.iloc[i]
            t = (0.8 - a.power_RI2) / (b.power_RI2 - a.power_RI2)
            return f"{np.exp(np.log(a.N) + t * (np.log(b.N) - np.log(a.N))):.0f}"
        fim = v["fim_n80"].get(dname)
        rows.append({"Design": names[dname],
                     "Power, N = 40, 50 ms": f"{100 * p40.power_RI2.iloc[0]:.0f}% ± {100 * p40.power_RI2_se.iloc[0]:.0f}" if len(p40) else "–",
                     "N80, 50 ms": n80_of(50.0), "N80, 100 ms": n80_of(100.0),
                     "N80, Fisher shortcut": _num(fim) if fim is not None and fim < 1e4 else "> 10,000"})
        nums[names[dname]] = dict(power40=float(p40.power_RI2.iloc[0]) if len(p40) else None, fim_n80=fim)
    t = pd.DataFrame(rows)
    note2 = ""
    if n80 is not None:
        ss = pd.read_csv(RESULTS / "task2_sample_size.csv")
        y = ss[(ss.design == "D4") & (ss.effect_ms == 50.0) & (ss.ri_true == "RI2")].set_index("N")
        if {40, 160} <= set(y.index):
            note2 = (f" Task 2's independent simulation of D4 under the same truth gives {100 * y.power_RI2[40]:.0f}% ± "
                     f"{100 * y.power_RI2_se[40]:.0f} at N = 40 and {100 * y.power_RI2[160]:.0f}% ± {100 * y.power_RI2_se[160]:.0f} "
                     "at N = 160; differences of this size come from Monte Carlo error, including that of the calibrated threshold.")
            nums["D4_task2"] = dict(p40=float(y.power_RI2[40]), p160=float(y.power_RI2[160]))
    write("table3_designs", t,
          "Calibrated power of the recommended design and of reference designs (simulated cohorts with between-person "
          "spread and AR(1) noise; truth: two-timescale RI, restart terms, offline gain over 60 s of the stated size). "
          + (f"The recommended design needs about {v['N80_50ms_T2']:.0f} participants for 80% power at 50 ms."
           if v.get("N80_50ms_T2") is not None else "80% power was not reached by the recommended design at the sample sizes simulated."),
          nums,
          "N80: participants for 80% power, interpolated in log N between simulated sample sizes; '>' = not reached at the "
          "largest N simulated. The Fisher shortcut ranks the designs in the same order as the simulation (Spearman "
          f"ρ = {v['fim_validation_spearman']:.2f}) but is far too optimistic about N, so sample sizes come from simulation only."
          + note2,
          align="lrrrr")


def tableS1_task2_verdicts() -> None:
    d = pd.read_csv(RESULTS / "task2_verdicts.csv")
    d.columns = ["Earlier finding", "Criterion (set before the runs)", "Result", "Verdict"]
    write("tableS1_task2_verdicts", d,
          "Earlier findings re-tested with realistic simulated cohorts (Task 2, analysis plan 02).", {},
          "Criteria were written in the analysis plan before any simulation ran.", align="p{4cm}p{5.5cm}p{3.5cm}l")


def tableS2_published_designs() -> None:
    d = pd.read_csv(RESULTS / "task3_audit.csv")
    t = pd.DataFrame({"Study": d.study, "N": d.N, "Rests (s)": d.rest_values,
                      "Power, 50 ms": [f"{100 * p:.0f}% ± {100 * e:.0f}" for p, e in zip(d.power_50ms, d.power_50ms_se)],
                      "LR > 2.71, no offline": [f"{100 * x:.0f}%" for x in d.fp_uncalibrated],
                      "BIC picks offline, none true": [f"{100 * x:.0f}%" for x in d.offline_picked_when_absent],
                      "Conclusion": d.conclusion})
    write("tableS2_published_designs", t,
          "What published designs could detect, simulated at each study's own sample size (calibrated test, offline gain "
          f"of 50 ms over 60 s). Highest power: {100 * d.power_50ms.max():.0f}%.",
          dict(max_power=float(d.power_50ms.max())),
          "Designs rebuilt from the Methods of each study. 'LR > 2.71': false-positive rate of the uncalibrated test when "
          "there is no offline learning (nominal 5%).", align="lrlrrrp{5cm}")


def tableS3_fallback_fits() -> None:
    """The hierarchical fits that used the planned Laplace fallback (plan 04 addenda 9-10)."""
    f = RESULTS / "task4_diagnostics.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    lap = d[d.used.str.startswith("Laplace")]
    if not len(lap):
        return
    cmp_f = RESULTS / "task4_bounds_laplace_vs_nuts.csv"
    cmp_ = pd.read_csv(cmp_f) if cmp_f.exists() else pd.DataFrame(columns=["dataset", "model", "gain"])
    loo = pd.read_csv(RESULTS / "task4_loo.csv") if (RESULTS / "task4_loo.csv").exists() else pd.DataFrame()
    rows, nums = [], {}
    for r in lap.itertuples():
        c = cmp_[(cmp_.dataset == r.dataset) & (cmp_.model == r.model) & (cmp_.gain == "G60")]
        c = c.iloc[0] if len(c) else None
        lr = loo[(loo.dataset == r.dataset) & (loo.ri == "RI2")] if len(loo) else loo
        rows.append({"Data set": r.dataset, "Model": r.model, "N": int(r.n),
                     "First run: max R-hat, min ESS": f"{r.max_rhat:.3f}, {r.min_ess_bulk:.0f}",
                     "Retry: max R-hat, min ESS": f"{r.retry_rhat:.3f}, {r.retry_ess:.0f}",
                     "Worst-mixing parameters": (c.worst_mixing if c is not None else
                                                 r.worst_mixing if isinstance(getattr(r, "worst_mixing", None), str) else "–"),
                     "G60 ms, Laplace: median [95% bound]": (f"{c.laplace_median_ms:.0f} [{c.laplace_upper95_ms:.0f}]"
                                                             if c is not None else "online model (G60 = 0)"),
                     "G60 ms, unconverged NUTS": (f"{c.nuts_median_ms:.0f} [{c.nuts_upper95_ms:.0f}]" if c is not None else "–"),
                     "LOO comparison": ("unreliable †" if len(lr) and bool(lr.flagged_unreliable.iloc[0]) else "used")})
        nums[f"{r.dataset} {r.model}"] = dict(rhat=r.max_rhat, ess=r.min_ess_bulk, retry_rhat=r.retry_rhat, retry_ess=r.retry_ess,
                                             laplace_median_ms=c.laplace_median_ms if c is not None else None,
                                             nuts_median_ms=c.nuts_median_ms if c is not None else None)
    t = pd.DataFrame(rows)
    g = cmp_[cmp_.gain == "G60"]

    def _d(col: str) -> float:
        return float(np.nanmax(np.abs(g[f"laplace_{col}"] - g[f"nuts_{col}"])))
    gf = RESULTS / "hier_check_real.csv"
    bt = [r for r in pd.read_csv(gf).itertuples() if r.log_units_better == r.log_units_better] if gf.exists() else []
    better = (" A later search from more starting points (exploratory) found better solutions for both hybrid fits: log "
              "posterior higher by " + " and ".join(f"{r.log_units_better:.0f} ({DS[r.dataset][0]})" for r in bt)
              + ", with gains of " + " and ".join(f"{r.check_ms_median:.0f}" for r in bt) + " ms. Neither the Laplace fits nor the "
              "NUTS runs in this table had reached them.") if bt else ""
    nums["better_solutions"] = {DS[r.dataset][0]: r.log_units_better for r in bt}
    write("tableS3_fallback_fits", t,
          f"The {len(t)} hierarchical fits that used the pre-planned Laplace fallback. NUTS failed the convergence rule "
          "(max R-hat < 1.01 and min bulk ESS > 400) at the first run and again at the retry, so inference uses a Laplace "
          "approximation at the posterior mode. The last two columns compare the G60 estimate from the Laplace approximation "
          "with the one from the NUTS draws that failed the rule (exploratory; not used for inference).",
          nums,
          "ESS: effective sample size (bulk). In all fallback fits the worst-mixing parameters are the slow-fatigue terms of "
          "two-timescale RI, not G60. † In these data sets the LOO comparison is unreliable for other reasons as well "
          "(many participants with Pareto-k > 0.7). "
          + (f"The Laplace and unconverged NUTS estimates differ by up to {_d('median_ms'):.0f} ms in the median and "
             f"{_d('upper95_ms'):.0f} ms in the 95% bound, so the G60 estimates of these data sets carry extra approximation error."
             if len(cmp_) else "") + better,
          align="llrrrp{2.6cm}rrl")


def main() -> None:
    for f in (table1_datasets, table2_human_evidence, table3_designs, tableS1_task2_verdicts, tableS2_published_designs,
              tableS3_fallback_fits, tableS4_hierarchical):
        f()


if __name__ == "__main__":
    main()
