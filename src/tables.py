"""Paper tables, generated from results files. Do not edit the output by hand.

python -m src.tables   ->  paper/tables/<name>.md (pandoc pipe table) and <name>.tex (booktabs), plus captions.json

Main:          table1_datasets, table2_human_evidence, table3_designs
Supplementary: tableS1_task2_verdicts, tableS2_published_designs, tableS3_fallback_fits, tableS4_hierarchical (the planned
               hierarchical fits), tableS5_parameters, tableS6_variants, tableS7_das34, tableS8_hier_constrained
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from .config import OUT_ROOT, RESULTS
from .labels import clean, mlabel, plabel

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
    "gupta_rickard_2024": "M groups: 12 training and 2 test blocks; S groups: 36 and 6; 10 or 30 s rests, 300 s before the test",
    "gupta_rickard_2022": "as G&R 2024, with one unscored warm-up block between the long rest and the test",
    "das_2025_exp1": "Breaks: practice in short blocks with 10 s rests; No-Breaks: the same practice without them; "
                     "3 s countdown before each test, two rests of 303 s",
    "das_2025_exp2": "as Exp. 1 (online)",
    "das_2025_exp3": "10 blocks with 10 s rests; repeating or non-repeating sequence",
    "das_2025_exp4": "as Exp. 3",
    "openneuro_ds006502": "36 blocks of 10 s practice and 10 s rest",
}
USE = {"das_2025_exp3": "separate tests", "das_2025_exp4": "separate tests"}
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
           "≤": r"$\leq$", "φ": r"$\phi$", "η": r"$\eta$", "λ": r"$\lambda$", "σ": r"$\sigma$", "β": r"$\beta$", "ω": r"$\omega$", "π": r"$\pi$",
           "∞": r"$_\infty$", "→": r"$\rightarrow$", "²": r"$^2$", "<": r"$<$", ">": r"$>$", "κ": r"$\kappa$", "τ": r"$\tau$", "·": r"$\cdot$", "×": r"$\times$",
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
    align = re.sub(r"p(?=\{)", r">{\\raggedright\\arraybackslash}p", align)        # text columns: ragged right, not stretched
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
                     "Analysed": int(x.analysed.sum()), "Analysed per group": groups, "Used in": USE.get(ds, "main tests")})
    t = pd.DataFrame(rows)
    write("table1_datasets", t,
          f"Public data sets re-analysed. {int(t['Analysed'].sum())} of {int(t['Sessions in files'].sum())} sessions were "
          "analysed after the pre-specified exclusion rule (fewer than 40 usable training sequences for Gupta & Rickard and "
          "ds006502, fewer than 5 for Das et al.).",
          dict(sessions=int(t["Sessions in files"].sum()), analysed=int(t["Analysed"].sum())),
          "Each Gupta & Rickard session is treated as one participant; the published counts differ from the files (see Methods). "
          "Main tests: the five data sets of the planned calibrated test. Separate tests: one rest length and few participants, so these two "
          "experiments are tested group by group (Table S7).", align="p{3.2cm}p{4.6cm}rrp{3.2cm}l")


def stability() -> dict[str, dict]:
    """For each data set: in how many of the analyses run on it (extended test + variants) the model without offline learning is
    rejected (Holm p < 0.05), and beyond Monte Carlo error. Plan 10: 'stable' = rejected in all of them."""
    v = variants()
    if v is None:
        return {}
    return {ds: dict(n=len(x), rejected=int((x.p_holm < 0.05).sum()), beyond_mc=int((x.p_holm_mc_hi < 0.05).sum()),
                     stable=bool((x.p_holm < 0.05).all()), fails=list(x.variant[x.p_holm >= 0.05])) for ds, x in v.groupby("dataset")}


def table2_human_evidence() -> None:
    s = json.loads((RESULTS / "task4_summary.json").read_text())
    boot = {r["dataset"]: r for r in s["bootstrap"]["rows"] if r["pair"] == "RI2" and r["spread"]}
    f = RESULTS / "task4_bootstrap_ext.csv"
    ext = {r["dataset"]: r for r in pd.read_csv(f).query("pair == 'RI2'").to_dict("records")} if f.exists() else {}
    gf = RESULTS / "gain_sizes.csv"
    size = {r.dataset: r for r in pd.read_csv(gf).itertuples() if r.estimator == "pooled"} if gf.exists() else {}
    hier = {r.dataset: r for r in pd.read_csv(gf).itertuples() if r.estimator == "hier_pos"} if gf.exists() else {}
    stab = stability()
    n = pd.read_csv(RESULTS / "data_summary.csv").groupby("dataset").analysed.sum()
    rows, nums, B, Be = [], {}, None, None
    ms = lambda r: f"{_num(r.ms)} [{_num(r.ms_lo)}, {_num(r.ms_hi)}]" if r is not None else "–"
    for ds in DATASETS4:
        b, e = boot.get(ds), ext.get(ds)
        if b is None:                              # smoke runs may skip a data set
            continue
        B, Be = b["B"], e["B"] if e else Be
        rows.append({"Data set": DS[ds][0], "N": int(n.get(ds, 0)), "LR": _num(b["lr_obs"], 1),
                     "Null 95%": _num((e or b)["lr_null_q95"], 1),
                     "planned": f"{_p(b['p_holm'])} ({_p(b['p_holm_mc_hi'])})",
                     "extended": f"{_p(e['p_holm'])} ({_p(e['p_holm_mc_hi'])})" if e else "–",
                     "Analyses that reject": f"{stab[ds]['rejected']} of {stab[ds]['n']}" if ds in stab else "–",
                     "Gain, ms: pooled fits": ms(size.get(ds)), "Gain, ms: hierarchical model": ms(hier.get(ds))})
        nums[DS[ds][0]] = dict(lr=b["lr_obs"], p_holm=b["p_holm"], p_holm_mc_hi=b["p_holm_mc_hi"], p_holm_ext=e["p_holm"] if e else None,
                               p_holm_ext_mc_hi=e["p_holm_mc_hi"] if e else None, rejected=stab.get(ds, {}).get("rejected"),
                               ms_pooled=size[ds].ms if ds in size else None, ms_hier=hier[ds].ms if ds in hier else None)
    t = pd.DataFrame(rows).rename(columns={"planned": f"Holm p, B = {B} (MC upper)", "extended": f"Holm p, B = {Be or 0:,} (MC upper)"})
    nsig = s["bootstrap"]["n_significant"]
    rob = [DS[d][0] for d in DATASETS4 if d in ext and ext[d]["p_holm_mc_hi"] < 0.05]
    write("table2_human_evidence", t,
          "A model without offline learning against the same model with it, in five data sets (two-timescale RI and restart terms in "
          f"both). Planned calibrated test: Holm p < 0.05 in {nsig} of 5 data sets at B = {B} simulated data sets; with B = {Be or 0:,} "
          f"(exploratory), {len(rob)} stay below 0.05 at the Monte Carlo upper limit. A rejection shows that something is missing from "
          "the model, not what is missing.", nums,
          "LR: observed likelihood ratio. Null 95%: 95th percentile of the LR in data simulated without offline learning (larger B). MC "
          "upper: the Holm p at the upper end of the Clopper–Pearson 95% interval for the Monte Carlo error. Analyses that reject: of the "
          "extended test and the variants that change one modelling choice at a time (Table S6), the number with Holm p < 0.05. Gains: "
          "time saved over a 60 s rest after the first block, with 90% intervals, from two versions of the model with offline learning. "
          "Pooled fits: RI and warm-up can only slow each person, and the interval comes from resampling participants. Hierarchical "
          "model: RI and warm-up slow people on average (Laplace approximation). The planned version is in Table S4.",
          align="lrrrrrrrr")


def tableS4_hierarchical() -> None:
    """The planned hierarchical fits: size of the gain, upper bound and leave-one-participant-out comparison."""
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


def _pw(x) -> str:
    return f"{100 * x.power:.0f}% ± {100 * x.se:.0f}"


def _n80(r) -> str:
    """N80 with its bootstrap interval; '> N' when 80% was not reached at the largest N run."""
    if r is None:
        return "–"
    f = lambda v: f"{v:.0f}" if np.isfinite(v) else f"> {r.n_max}"
    return f(r.n80) if not np.isfinite(r.n80) and not np.isfinite(r.lo) else f"{f(r.n80)} [{f(r.lo)}, {f(r.hi)}]"


def table3_designs() -> None:
    """Power and N80 of the recommended and reference designs (src/design_review.py)."""
    if not (RESULTS / "review_power.csv").exists():
        return
    v = json.loads((RESULTS / "task3_summary.json").read_text())["validation"]
    P, T = pd.read_csv(RESULTS / "review_power.csv"), pd.read_csv(RESULTS / "review_n80.csv")
    five = json.loads((RESULTS / "review_design_5s.json").read_text()) if (RESULTS / "review_design_5s.json").exists() else {}
    fim = {"REC": v["fim_n80"].get(v["recommended"]), "D4": v["fim_n80"].get("D4"), "D1L": v["fim_n80"].get("D1L"),
           "REC5": five.get("n80_fim_worst")}
    ROWS = [("Recommended", "prec", "REC", "T2", 1.0), ("Recommended, other dynamics", "prec", "REC", "W", 1.0),
            ("Recommended, shortest rest 5 s", "rest5", "REC5", "T2", 1.0), ("D4: optimised for one-timescale RI", "prec", "D4", "T2", 1.0),
            ("D1L: only 10 s rests, long session", "prec", "D1L", "T2", 1.0)]
    Ns = (80, 120, 160) if (P.N >= 80).any() else tuple(sorted(P.N.unique()))[:3]
    rows, nums = [], {}
    for lab, part, dn, fam, sp in ROWS:
        g = P[(P.part == part) & (P.design == dn) & (P.family == fam) & (P.kind == "std") & (P.spread == sp) & (P.analysis == "standard")]
        t = T[(T.part == part) & (T.design == dn) & (T.family == fam) & (T.kind == "std") & (T.spread == sp) & (T.analysis == "standard")]
        if not len(g):
            continue
        e = g[g.effect_ms == 50].set_index("N")
        pick = lambda ms: next(iter(t[t.effect_ms == ms].itertuples()), None)
        rows.append({"Design": lab, **{f"N = {n}": _pw(e.loc[n]) if n in e.index else "–" for n in Ns},
                     "N80, 50 ms": _n80(pick(50.0)), "N80, 100 ms": _n80(pick(100.0)),
                     "N80, Fisher": "–" if fim.get(dn) is None or fam == "W" else _num(fim[dn]) if fim[dn] < 1e4 else "> 10,000"})
        nums[lab] = dict(n80=pick(50.0).n80 if pick(50.0) else None, power={int(n): float(x) for n, x in e.power.items()})
    r = next(iter(T[(T.part == "prec") & (T.design == "REC") & (T.family == "T2") & (T.effect_ms == 50) & (T.analysis == "standard")].itertuples()), None)
    head = (f" The recommended design needs about {r.n80:.0f} participants for 80% power at 50 ms." if r is not None and np.isfinite(r.n80) else "")
    write("table3_designs", pd.DataFrame(rows),
          "Calibrated power to detect an offline gain of 50 ms over a 60 s rest, and the number of participants needed for 80% power "
          "(simulated cohorts with between-person spread and AR(1) noise; truth: two-timescale RI and restart terms)." + head,
          nums,
          "First columns: power ± standard error with N people; the error includes that of the simulated threshold (2,000 null and 1,000 alternative studies per "
          "cell; 1,000 and 500 for the 5 s version). N80: interpolated in log N, with a bootstrap 95% interval; '>' = not reached at "
          "the largest N simulated. Other dynamics: the learning and recovery parameters fitted to G&R 2024. The Fisher shortcut ranks "
          "the designs correctly but is far too optimistic about N, so sample sizes come from simulation only.",
          align="l" + "r" * (len(rows[0]) - 1) if rows else None)


def _pn(key: str) -> float:
    d = json.loads((RESULTS / "paper_numbers.json").read_text()) if (RESULTS / "paper_numbers.json").exists() else {}
    return d.get("numbers", d).get(key, {}).get("value", float("nan"))


S1 = {  # readable versions of the questions and criteria written in the plan of the realistic simulations
    "Q1": ("BIC favours offline learning when there is none (idealised benchmark: {bic:.0f}% chose the offline-only model)",
           "Truth On·RI1 with restart terms, D1, N = 40: share of studies choosing any model with offline learning. Held: ≥ 50%; "
           "weakened: 20–50%; failed: < 20%"),
    "Q2": ("The 60 s gain is recovered well (idealised benchmark: r = {k60:.2f} under D4)",
           "Correlation between estimated and true G60 under D4, N = 40, with two-timescale RI in truth and analysis. Held: within 0.15"),
    "Q3": ("Design ranking D4, D5 > D3 > D2 > D1 (idealised benchmark)",
           "Calibrated power in the reference case, N = 40, two-timescale truth; each step larger than 2 Monte Carlo SE"),
    "Q4": ("Slow fatigue is mistaken for offline learning by an analysis with one-timescale RI",
           "No offline learning, two-timescale RI, N = 40, D2 or D3: the uncalibrated test (LR > 2.71) of the one-timescale models "
           "rejects in more than 10% of studies"),
    "Conclusion check": ("A design with one rest length cannot detect offline learning",
                         "Calibrated power ≥ 80% for D1 or D1b at N = 40 in the reference case would overturn the claim")}


def tableS1_task2_verdicts() -> None:
    d = pd.read_csv(RESULTS / "task2_verdicts.csv")
    rows = []
    for r in d.itertuples():
        k = r.question.split(":")[0]
        q, c = S1.get(k, (clean(r.question), clean(r.criterion)))
        q = q.format(bic=100 * _pn("b2.bic.D1.OnlineRI_to_OfflineOnly"), k60=_pn("b2.recovery.D4.K60"))
        rows.append({"Finding of the idealised benchmark": q, "Criterion, set before the runs": c, "Result": clean(r.result), "Verdict": r.verdict})
    write("tableS1_task2_verdicts", pd.DataFrame(rows),
          "Findings of the idealised benchmark re-tested with realistic simulated people.", {},
          "Designs (12 blocks of 10 sequences): D1, rests of 10 s; D1b, 10 s rests with the same total rest as D4; D2, 10 and 30 s rests "
          "and a 300 s rest before a test; D3, rests of 5 to 90 s and a 300 s rest; D4 and D5, schedules optimised for one-timescale RI. "
          "Reference case: G60 = 0.13, time constant of offline learning 30 s.", align="p{4.4cm}p{6cm}p{3.6cm}p{2.2cm}")


def tableS2_published_designs() -> None:
    d = pd.read_csv(RESULTS / "task3_audit.csv")
    f = RESULTS / "power_full_error.csv"
    if f.exists():                                  # standard errors that include the error of the simulated threshold
        full = pd.read_csv(f).query("source == 'audit' and effect_ms == 50").set_index("design")
        d["power_50ms_se"] = full.se.reindex(d.study).to_numpy()
    t = pd.DataFrame({"Study": d.study, "N": d.N, "Rests (s)": d.rest_values,
                      "Power, 50 ms": [f"{100 * p:.0f}% ± {100 * e:.0f}" for p, e in zip(d.power_50ms, d.power_50ms_se)],
                      "LR > 2.71, no offline": [f"{100 * x:.0f}%" for x in d.fp_uncalibrated],
                      "BIC picks offline, none true": [f"{100 * x:.0f}%" for x in d.offline_picked_when_absent],
                      "Conclusion": d.conclusion})
    write("tableS2_published_designs", t,
          "What published designs could detect, simulated at each study's own sample size (calibrated test, offline gain "
          f"of 50 ms over 60 s). Highest power: {100 * d.power_50ms.max():.0f}%.",
          dict(max_power=float(d.power_50ms.max())),
          "Designs rebuilt from the Methods of each study. Power ± standard error, including the error of the threshold. 'LR > 2.71': false-positive rate of the uncalibrated test when "
          "there is no offline learning (nominal 5%).", align="lrlrrrp{5cm}")


def tableS3_fallback_fits() -> None:
    """The planned hierarchical fits that used the Laplace fallback (plan 04 addenda 9-10)."""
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
        rows.append({"Data set": r.dataset, "Model": mlabel(r.model).replace("+R", ""), "N": int(r.n),
                     "First run: max R-hat, min ESS": f"{r.max_rhat:.3f}, {r.min_ess_bulk:.0f}",
                     "Retry: max R-hat, min ESS": f"{r.retry_rhat:.3f}, {r.retry_ess:.0f}",
                     "Worst-mixing parameters": plabel(c.worst_mixing if c is not None else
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
          f"The {len(t)} planned hierarchical fits that used the Laplace fallback. NUTS failed the convergence rule "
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


def tableS5_parameters() -> None:
    """Every parameter with its bounds in the fits and its prior in the hierarchical model, read from the code."""
    from . import hier as H
    from . import models as M
    g = lambda v: f"{v:g}" if v >= 1e-3 else f"{v:.0e}".replace("e-0", "e-")
    LAB = {"eta": ("η", "share of the gap closed per sequence (online learning)"),
           "G60": ("G60", "share of the gap closed by a 60 s rest (offline learning)"),
           "s": ("s", "shape of the offline gain over time (0: immediate, 1: slowest)"),
           "a": ("a", "build-up of RI per sequence"), "tau_r": ("τr", "recovery time constant of RI, fast part (s)"),
           "rho": ("ρ", "ratio of the slow to the fast recovery time constant"), "phi": ("φ", "weight of the slow part of RI"),
           "lam": ("λ", "decay of the warm-up decrement (sequences)")}
    rows = []
    for q, (sym, what) in LAB.items():
        lo, hi = M.GBOUNDS[q]
        if f"log_{q}" in H.LOG_PRIORS:
            m, sd, l, h = H.LOG_PRIORS[f"log_{q}"]
            pr = f"log-normal: median {g(np.exp(m))}, log SD {sd:g}; {g(np.exp(l))} to {g(np.exp(h))}"
        else:
            pr = f"uniform, {g(lo)} to {g(hi)}" if lo > 0 else f"uniform, 0 to {g(hi)}"
        rows.append({"Parameter": sym, "Meaning": what, "Bounds in the fits": f"{g(lo) if lo else '0'} to {g(hi)}", "Prior in the hierarchical model": pr})
    mu, sd = H.MU_PRIOR
    for k, (sym, what) in enumerate((("y∞", "floor (s)"), ("A", "skill gap at the start (s)"), ("β", "slowing at full RI (s)"),
                                     ("ω", "warm-up decrement at the first sequence (s)"))):
        rows.append({"Parameter": sym, "Meaning": what, "Bounds in the fits": "free" if k == 0 else "≥ 0, per person",
                     "Prior in the hierarchical model": f"population mean: normal({mu[k]:g}, {sd[k]:g})" + ("" if k == 0 else ", ≥ 0")
                     + f"; SD: half-normal({H.TAU_PRIOR[k]:g})" + ("" if k == 0 else "; each person ≥ 0")})
    rows += [{"Parameter": "π", "Meaning": "preplanning: change of the first sequence (s)", "Bounds in the fits": "free",
              "Prior in the hierarchical model": "not used (first sequences not scored)"},
             {"Parameter": "σ", "Meaning": "noise SD of one person (s)", "Bounds in the fits": "from the weights",
              "Prior in the hierarchical model": "ln σ: normal(m, s) over people, m: normal(ln 0.3, 1), s: half-normal(1)"},
             {"Parameter": "AR(1)", "Meaning": "correlation of successive residuals in a block", "Bounds in the fits": "working independence",
              "Prior in the hierarchical model": "uniform, -0.5 to 0.95"}]
    write("tableS5_parameters", pd.DataFrame(rows),
          "Parameters of the models, their bounds in the pooled fits and their priors in the hierarchical model.", {},
          "Dynamic parameters (top eight) are shared within a data set; the linear ones belong to a person. The correlations between "
          "the linear parameters have an LKJ(2) prior. The population means of y∞, A, β and ω are those before truncation to "
          "non-negative values.", align="lp{5.6cm}p{3cm}p{6.4cm}")


VARIANTS = (("primary", "None: the planned analysis, with B = 1,000"), ("train", "Training blocks only (no test after the long rest)"),
            ("first_scored", "First sequence of each block scored, preplanning term active"),
            ("free_start", "Start-of-block term may be a cost or a benefit"),
            ("first_free", "Both of the above"), ("spread05", "Person spread in η and τr halved"),
            ("spread15", "Person spread in η and τr multiplied by 1.5"), ("logtime", "Response: log time"),
            ("rate", "Response: speed (keys per second)"), ("gls", "Likelihood whitened for AR(1) noise"))


def variants() -> pd.DataFrame | None:
    """All calibrated tests of the five main data sets: the extended primary test and its variants (plan 10, A)."""
    a, b = RESULTS / "task4_bootstrap_ext.csv", RESULTS / "review_bootstrap.csv"
    if not (a.exists() and b.exists()):
        return None
    p = pd.read_csv(a).query("pair == 'RI2'").assign(variant="primary")
    p = p.rename(columns={"p_boot": "p"})
    keep = ["variant", "dataset", "B", "lr_obs", "lr_null_q95", "p", "p_holm", "p_holm_mc_hi"]
    r = pd.read_csv(b)
    return pd.concat([p[keep], r[~r.variant.str.startswith("das34")][keep]], ignore_index=True)


def tableS6_variants() -> None:
    v = variants()
    if v is None:
        return
    rows, nums = [], {}
    for k, lab in VARIANTS:
        x = v[v.variant == k].set_index("dataset")
        if not len(x):
            continue
        cell = lambda d: (f"{_p(x.p_holm[d])}{' **' if x.p_holm_mc_hi[d] < 0.05 else ' *' if x.p_holm[d] < 0.05 else ''}" if d in x.index else "–")
        rows.append({"What changes": lab, "B": f"{int(x.B.max()):,}", **{DS[d][0]: cell(d) for d in DATASETS4}})
        nums[k] = {d: float(x.p_holm[d]) for d in x.index}
    write("tableS6_variants", pd.DataFrame(rows),
          "Do the rejections depend on choices in the analysis? Holm-adjusted p of the calibrated test of a model without offline "
          "learning, with one thing changed at a time (exploratory).", nums,
          "Each row is calibrated with its own simulated data sets (B per data set), which are analysed in the same way as the real data; "
          "Holm correction over the data sets of the row. * p < 0.05; ** also below 0.05 at the upper end of the 95% interval for the "
          "Monte Carlo error. A dash: not applicable.", align="p{6.4cm}rrrrrr")


def tableS7_das34() -> None:
    f = RESULTS / "review_bootstrap.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    a, b = (d[d.variant == k].set_index("dataset") for k in ("das34_notfirst", "das34_first"))
    if not len(a) and not len(b):
        return
    rows, nums = [], {}
    for ds in dict.fromkeys([*a.index, *b.index]):
        e, c = ds.replace("das_2025_exp", "").split("-")
        for lab, x in (("not scored", a), ("scored", b)):
            if ds in x.index:
                y = x.loc[ds]
                rows.append({"Group": f"Exp. {e}, {GROUP_LABEL.get(c, c)}", "N": int(y.n), "First sequences": lab, "G10": f"{y.G10_obs:.2f}",
                             "LR": f"{y.lr_obs:.1f}", "LR, null 95%": f"{y.lr_null_q95:.1f}", "Holm p": _p(y.p_holm),
                             "Holm p, MC upper": _p(y.p_holm_mc_hi)})
                nums[f"{ds} first sequences {lab}"] = dict(p_holm=float(y.p_holm), G10=float(y.G10_obs))
    B = int(max(a.B.max() if len(a) else 0, b.B.max() if len(b) else 0))
    write("tableS7_das34", pd.DataFrame(rows),
          f"Das et al. (2025), Experiments 3 and 4: calibrated tests in each group (B = {B:,}; exploratory).", nums,
          "Ten blocks separated by 10 s rests. With one rest length only G10, the share of the skill gap closed by a 10 s rest, is "
          "identified. Non-repeating: every sequence is new, so there is no sequence to consolidate. Holm correction over the four groups.",
          align="lrlrrrrr")


def tableS8_hier_constrained() -> None:
    f = RESULTS / "review_hier.csv"
    if not f.exists():
        return
    d, s = pd.read_csv(f), json.loads((RESULTS / "review_hier.json").read_text())
    rows, nums = [], {}
    for ds in DATASETS4:
        h = d[(d.dataset == ds) & (d.model == "Hyb_RI2_R1")]
        if not len(h):
            continue
        h, j = h.iloc[0], s[ds]
        rows.append({"Data set": DS[ds][0], "Fit": h.fit, "Max R-hat, min ESS": f"{h.max_rhat:.3f}, {h.min_ess_bulk:.0f}" if np.isfinite(h.max_rhat) else "–",
                     "G60 [90% CrI]": f"{h.G60:.2f} [{h.G60_lo:.2f}, {h.G60_hi:.2f}]", "Gain, ms [90% CrI]": f"{_num(h.ms)} [{_num(h.ms_lo)}, {_num(h.ms_hi)}]",
                     "Slowing by RI, ms": f"{_num(h.ri_ms)} [{_num(h.ri_lo)}, {_num(h.ri_hi)}]",
                     "Warm-up cost, ms": f"{_num(h.warm_ms)} [{_num(h.warm_lo)}, {_num(h.warm_hi)}]",
                     "ΔLOO ± SE": f"{_num(j['d_elpd'], 1)} ± {_num(j['d_elpd_se'], 1)}{' †' if j['high_k_left'] else ''}" if j["d_elpd"] != "not compared" else "–",
                     "Recovery check": f"{j['upper_covers']} of {j['n_check']}" if j["n_check"] else "not run", "Usable": "yes" if j["usable"] else "no"})
        nums[DS[ds][0]] = dict(ms=float(h.ms), G60=float(h.G60), usable=bool(j["usable"]))
    write("tableS8_hier_constrained", pd.DataFrame(rows),
          "The unfinished hierarchical fits in which RI and warm-up can only slow each person, with offline learning (exploratory).", nums,
          "CrI: credible interval. Slowing by RI: average over the scored sequences. Warm-up cost: at the second sequence of a block. "
          "ΔLOO: leave-one-participant-out difference in expected log predictive density, positive favours the model with offline "
          "learning; † some participants have Pareto-k > 0.7 and were not refitted. A fit that failed its diagnostics uses a Laplace "
          "approximation and is not compared. The run was stopped early to save time, so there are no fits for the other three data "
          "sets and no recovery check. By the rule of the plan, no size in this table is usable.", align="llrrrrrrrl")


def main() -> None:
    for f in (table1_datasets, table2_human_evidence, table3_designs, tableS1_task2_verdicts, tableS2_published_designs,
              tableS3_fallback_fits, tableS4_hierarchical, tableS5_parameters, tableS6_variants, tableS7_das34,
              tableS8_hier_constrained):
        f()


if __name__ == "__main__":
    main()
