"""Paper tables, generated from results files. Do not edit the output by hand.

python -m src.tables   ->  paper/tables/<name>.md (pandoc pipe table) and <name>.tex (booktabs), plus captions.json

Main:          table1_datasets, table2_human_evidence, table3_designs
Supplementary: tableS1_task2_verdicts, tableS2_published_designs, tableS3_parameters, tableS4_variants, tableS5_das34,
               tableS6_lack_of_fit, tableS7_spread, tableS8_plans
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from .config import OUT_ROOT, RESULTS, ROOT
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
          "experiments are tested group by group (Table S5).", align="p{3.2cm}p{4.6cm}rrp{3.2cm}l")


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
                     "Fitted gain, ms": ms(size.get(ds))})
        nums[DS[ds][0]] = dict(lr=b["lr_obs"], p_holm=b["p_holm"], p_holm_mc_hi=b["p_holm_mc_hi"], p_holm_ext=e["p_holm"] if e else None,
                               p_holm_ext_mc_hi=e["p_holm_mc_hi"] if e else None, rejected=stab.get(ds, {}).get("rejected"),
                               ms_pooled=size[ds].ms if ds in size else None)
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
          "extended test and the variants that change one modelling choice at a time (Table S4), the number with Holm p < 0.05. Fitted gain: "
          "time saved over a 60 s rest after the first block in the pooled fit of the model with offline learning, with the 5th to 95th "
          "percentile over resampled participants. It describes the fit and is not an estimate of offline learning: the size depends on "
          "the version of the model (see text).",
          align="lrrrrrrr")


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
    head = (f" The recommended design needs about {r.n80:.0f} participants for 80% power at 50 ms in this simplified analysis (see text for the full one)." if r is not None and np.isfinite(r.n80) else "")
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


def tableS3_parameters() -> None:
    """Every parameter with its bounds in the fits, read from the code."""
    from . import models as M
    g = lambda v: f"{v:g}" if v >= 1e-3 else f"{v:.0e}".replace("e-0", "e-")
    LAB = {"eta": ("η", "share of the gap closed per sequence (online learning)"),
           "G60": ("G60", "share of the gap closed by a 60 s rest (offline learning)"),
           "s": ("s", "shape of the offline gain over time (0: immediate, 1: slowest)"),
           "a": ("a", "build-up of RI per sequence"), "tau_r": ("τr", "recovery time constant of RI, fast part (s)"),
           "rho": ("ρ", "ratio of the slow to the fast recovery time constant"), "phi": ("φ", "weight of the slow part of RI"),
           "lam": ("λ", "decay of the warm-up decrement (sequences)")}
    rows = [{"Parameter": sym, "Meaning": what, "Shared or per person": "shared",
             "Bounds in the fits": f"{g(M.GBOUNDS[q][0]) if M.GBOUNDS[q][0] else '0'} to {g(M.GBOUNDS[q][1])}"} for q, (sym, what) in LAB.items()]
    for sym, what, b in (("y∞", "floor (s)", "free"), ("A", "skill gap at the start (s)", "≥ 0"), ("β", "slowing at full RI (s)", "≥ 0"),
                         ("ω", "warm-up decrement at the first sequence (s)", "≥ 0"),
                         ("π", "preplanning: change of the first sequence (s)", "free")):
        rows.append({"Parameter": sym, "Meaning": what, "Shared or per person": "per person", "Bounds in the fits": b})
    write("tableS3_parameters", pd.DataFrame(rows), "Parameters of the models and their bounds in the pooled fits.", {},
          "Dynamic parameters (top eight) are shared by the people of a data set; the linear ones belong to a person. Bounds marked ≥ 0 "
          "were removed for β and ω in the checks that allow either sign.", align="lp{8cm}ll")


VARIANTS = (("primary", "None: the planned analysis, with B = 1,000"), ("train", "Training blocks only (no test after the long rest)"),
            ("first_scored", "First sequence of each block scored, preplanning term active"),
            ("free_start", "Start-of-block term may be a cost or a benefit"),
            ("first_free", "Both of the above"), ("spread05", "Person spread in η and τr halved"),
            ("spread15", "Person spread in η and τr multiplied by 1.5"), ("logtime", "Response: log time"),
            ("rate", "Response: speed (keys per second)"), ("gls", "Likelihood whitened for AR(1) noise"),
            ("both_free", "RI and start-of-block term may each slow or speed people up"),
            ("spread_own", "Person spread in η and τr estimated in the data set itself"),
            ("countdown0", "3 s countdown before a test counted as no rest"),
            ("das1_all", "All 85 participants of Das Exp. 1"),
            ("gr22_single", "Second session under one ID left out (G&R 2022)"))


def variants() -> pd.DataFrame | None:
    """All calibrated tests of the five main data sets: the extended primary test and its variants (plans 10, A and 11, A-D)."""
    a, b = RESULTS / "task4_bootstrap_ext.csv", RESULTS / "review_bootstrap.csv"
    if not (a.exists() and b.exists()):
        return None
    p = pd.read_csv(a).query("pair == 'RI2'").assign(variant="primary")
    p = p.rename(columns={"p_boot": "p"})
    keep = ["variant", "dataset", "B", "lr_obs", "lr_null_q95", "p", "p_holm", "p_holm_mc_hi"]
    r = pd.read_csv(b)
    c = RESULTS / "review2_bootstrap.csv"
    more = [pd.read_csv(c)[keep]] if c.exists() else []
    return pd.concat([p[keep], r[~r.variant.str.startswith("das34")][keep], *more], ignore_index=True)


def tableS4_variants() -> None:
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
    write("tableS4_variants", pd.DataFrame(rows),
          "Do the rejections depend on choices in the analysis? Holm-adjusted p of the calibrated test of a model without offline "
          "learning, with one thing changed at a time (exploratory).", nums,
          "Each row is calibrated with its own simulated data sets (B per data set), which are analysed in the same way as the real data; "
          "Holm correction over the five data sets (in the first row and in rows that change only one or two data sets, the others enter "
          "with the p of the first row; training blocks only: over the two data sets). * p < 0.05; ** also below 0.05 at the upper end of the 95% interval for the "
          "Monte Carlo error. A dash: not applicable.", align="p{6.4cm}rrrrrr")


def tableS5_das34() -> None:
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
    write("tableS5_das34", pd.DataFrame(rows),
          f"Das et al. (2025), Experiments 3 and 4: calibrated tests in each group (B = {B:,}; exploratory).", nums,
          "Ten blocks separated by 10 s rests. With one rest length only G10, the share of the skill gap closed by a 10 s rest, is "
          "identified. Non-repeating: every sequence is new, so there is no sequence to consolidate. Holm correction over the four groups.",
          align="lrlrrrrr")


def tableS6_lack_of_fit() -> None:
    """Plan 11, A: is the model WITH offline learning rejected too?"""
    f = RESULTS / "review2_lof.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    lab = {"either sign": "RI and start-of-block term of either sign", "block offsets": "Free offset per group and block",
           "position offsets": "Free offset per group and position in the block"}
    rows, nums = [], {}
    for r in d.itertuples():
        rows.append({"More flexible model": lab[r.test], "Data set": DS[r.dataset][0], "Statistic": _num(r.stat_obs, 1), "Null median": _num(r.null_median, 1),
                     "Null 95%": _num(r.null_q95, 1), "Holm p": _p(r.p_holm), "RMS offset, ms": _num(r.rms_offset_ms) if np.isfinite(r.rms_offset_ms) else "–"})
        nums[f"{r.test} {r.dataset}"] = float(r.p_holm)
    write("tableS6_lack_of_fit", pd.DataFrame(rows),
          f"The model with offline learning tested as the null model (B = {int(d.B.max()):,}; exploratory).", nums,
          "Null data sets were simulated from the fitted Hyb·RI2. First statistic: likelihood ratio. Other two: fall in chi-square when "
          "each cell gets its own offset and the other parameters are held. Holm correction over the five data sets within each statistic. "
          "RMS offset: root mean square of the mean residuals of the cells.", align="p{5.6cm}lrrrrr")


def tableS7_spread() -> None:
    """Plan 11, D: how much people differ, per data set."""
    f = RESULTS / "review2_spread.json"
    if not f.exists():
        return
    s = json.loads(f.read_text())
    n = lambda x: f"{x:.2f}" if x is not None else "–"
    rows = [{"Data set": DS[ds][0], "People": r["n"], "η inside bounds": f"{100 * r['inside']['eta']:.0f}%", "τr inside bounds": f"{100 * r['inside']['tau_r']:.0f}%",
             "log η: observed, error": f"{n(r['observed_sd_log']['eta'])}, {n(r['estimation_sd_log']['eta'])}",
             "log τr: observed, error": f"{n(r['observed_sd_log']['tau_r'])}, {n(r['estimation_sd_log']['tau_r'])}",
             "SD of log η": n(r["between_sd_log"]["eta"]), "SD of log τr": n(r["between_sd_log"]["tau_r"])} for ds, r in s.items()]
    write("tableS7_spread", pd.DataFrame(rows), "Differences between people in learning rate and recovery time, estimated in each data set (exploratory).",
          {DS[ds][0]: r["between_sd_log"] for ds, r in s.items()},
          "From fits of the model with online learning, one-timescale RI and restart terms to each person. Observed: robust SD of the log "
          "estimates that are not at a bound. Error: the same SD for simulated people who do not differ. Last two columns: square root of "
          "the difference of the squares (zero if negative). The main analyses use the values first estimated from G&R 2024 (1.12 and 0.82).",
          align="lrrrrrrr")


PLANS = {"01_": "Model family, main pair and scoring rules", "01b_": "Outliers among first sequences", "01c_": "Das Exps. 2 to 4 and ds006502",
         "02_": "Simulations of realistic studies", "03_": "Design search and published designs", "04_": "Calibrated tests; hierarchical model",
         "08_": "Check of the experiment files", "09_": "Size of the gain in the hierarchical model", "10_": "First critical review",
         "11_": "Second critical review"}


def tableS8_plans() -> None:
    """When each analysis plan was committed, from the git history. Without git the table already in paper/tables is kept."""
    import subprocess
    rows = []
    for k, what in PLANS.items():
        for f in sorted((ROOT / "analysis_plan").glob(f"{k}*.md")):
            r = subprocess.run(["git", "log", "--format=%H %ad", "--date=format:%d %b %Y, %H:%M", "--", f"analysis_plan/{f.name}"], cwd=ROOT, capture_output=True, text=True)
            log = [x.split(" ", 1) for x in r.stdout.splitlines()]
            if not log:
                print("tableS8_plans: no git history, table kept")
                return
            rows.append({"Plan": f.name, "What it covers": what, "First commit": log[-1][0][:10], "Date (IST)": log[-1][1], "Later changes": len(log) - 1})
    write("tableS8_plans", pd.DataFrame(rows), "The analysis plans and the commits that first recorded them.", {r["Plan"]: r["First commit"] for r in rows},
          "Later changes: commits that added dated addenda. A git history can be rewritten, so these dates are not proof; no third party recorded "
          "them before the analyses were run.", align="lp{6cm}llr")


def main() -> None:
    for f in (table1_datasets, table2_human_evidence, table3_designs, tableS1_task2_verdicts, tableS2_published_designs,
              tableS3_parameters, tableS4_variants, tableS5_das34, tableS6_lack_of_fit, tableS7_spread, tableS8_plans):
        f()


if __name__ == "__main__":
    main()
