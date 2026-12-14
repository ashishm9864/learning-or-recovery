"""Automated audit of saved artifacts. Writes results/audit.json; exit code 1 on any FAIL.

PASS  verified      FLAG  a limitation that must be reported, not hidden      FAIL  an error
"""
from __future__ import annotations

import hashlib
import json
import math
import sys

import numpy as np
import pandas as pd
from PIL import Image

from . import models as M
from .config import OUT_ROOT, FIGURES, RESULTS, ROOT, SMOKE, save_json
from .data_preprocess import RAW
from .fit_and_eval import holdout, phases
from .human import load, series

FIGS = ("fig1_rival_worlds", "fig2_identifiability", "fig3_optimal_design", "fig4_human_fits")
FIT_TABLES = ("benchmark3_group_fits.csv", "benchmark3_individual_fits.csv", "benchmark3_pooled_fits.csv")
T1_FITS = ("task1_group_fits.csv", "task1_individual_fits.csv", "task1_pooled_fits.csv")
checks: list[dict] = []


def add(name: str, status: str, detail: str) -> None:
    checks.append(dict(check=name, status=status, detail=detail))
    print(f"[{status}] {name}: {detail}", flush=True)


def ok(name: str, good: bool, detail: str, bad: str = "FAIL") -> None:
    add(name, "PASS" if good else bad, detail)


# Why each FLAG is acceptable (CLAUDE.md §5: "the audit passes, with every flag explained"). Matched by check-name prefix.
# A FLAG without an entry here turns into a FAIL.
FLAG_EXPLAINED = [
    ("plan 10: every constrained hierarchical fit exists",
     "The sampling was stopped early to finish the paper (plan 10, addendum 3, written before any size was seen). The two Gupta "
     "and Rickard data sets are complete; the other three data sets and the recovery check were not run. The hierarchical size "
     "estimates are no longer part of the paper (plan 11), which says only that the size is not identified."),
    ("plan 10: every constrained hierarchical fit passes",
     "The hybrid fit of Gupta and Rickard 2024 narrowly missed the limits and was not rerun with longer chains (plan 10, addendum "
     "3). The fit is kept in the repository, marked as failed, and is not part of the paper."),
    ("kit: power of the pre-registered analysis",
     "This is a property of the future experiment, not of the preprint's results. The preregistration draft states the "
     "estimated power next to the target N and asks the author to choose a larger N before registering (CLAUDE.md §4: "
     "the sample size is the author's decision). Plan: analysis_plan/08_kit_validation.md."),
    ("at least 3 restarts within 1e-3 NLL",
     "Each fit starts from several points and the check asks that at least 3 reach the same best value. The fits that fall "
     "short (counts in the detail; at most 2% of any table) are almost all hybrid or offline models fitted to one person, "
     "where the likelihood is flat in the offline parameters. The best restart is used. Individual fits are reported as "
     "unreliable and no conclusion rests on them. The observed likelihood ratios of the calibrated tests were rechecked with "
     "a heavier search (results/task4_bootstrap_optcheck.csv)."),
    ("at least 3 restarts agree: Monte Carlo M_Full fits",
     "Benchmark 2 (preliminary) refits of the old full-hybrid model; the few fits without 3 agreeing restarts have the same "
     "flat likelihood in kappa and tau_c. Superseded by Task 2, which uses the G10/G60 parameterisation."),
    ("M_Full parameters inside bounds",
     "A finding, not an error: in the preliminary model family kappa and tau_c are not separately identified (weakness W2), "
     "so a fit pushes one of them to a bound. Task 1 reparameterised offline learning by G10 and G60 for this reason."),
    ("old and new code agree on equivalent models",
     "Task 1 re-implemented the earlier models. The pairs that differ by more than 0.01 go both ways (new better or old "
     "better; counts in the detail), so they are different local optima of the optimiser, mostly in flat one-person "
     "likelihoods, not a difference between the models. Group-level differences are below 1 NLL unit."),
    ("nested models never fit worse",
     "A larger model can only fit worse than a model nested in it if the optimiser missed the better optimum; the cases are "
     "counted in the detail and are local optima, as above."),
    ("Task 4: every fit passes the NUTS diagnostics",
     "The one-timescale (secondary) pair is fitted with SVI, as planned (plan 04 addendum 6), so it has no NUTS diagnostics. "
     "The primary-pair fits listed as Laplace failed the NUTS rules at the first run and at the retry and use the planned "
     "Laplace fallback (addendum 10). Their intervals are approximations: the report compares them with the non-converged "
     "NUTS draws (exploratory), and Figures 5-6 mark them as less reliable."),
    ("Task 4: LOO comparisons reliable",
     "PSIS-LOO is unreliable for a participant with Pareto-k > 0.7. The plan refits up to 5 such participants per fit "
     "exactly; Laplace fits give no posterior draws to refit from, some fits have many influential participants, and "
     "refits not started by the clock rule (addendum 11) keep their PSIS values. These comparisons are labelled unreliable "
     "in the report and drawn with open symbols in Figure 5."),
]


def explain_flags() -> None:
    for c in checks:
        if c["status"] == "FLAG":
            why = next((t for pre, t in FLAG_EXPLAINED if c["check"].startswith(pre)), None)
            if why is None and SMOKE:
                why = ("smoke run: counts are tiny and some steps are skipped, so this check cannot pass here; "
                       "in the full run it is a FAIL")
            if why is None:
                c["status"], why = "FAIL", "unexplained FLAG: add an entry to audit.FLAG_EXPLAINED"
            c["explanation"] = why


def write_report(n: dict) -> None:
    L = ["# Audit report", "", "Generated by `src/audit.py` (do not edit by hand). PASS = verified; FLAG = a limitation "
         "that is reported, with the reason it is acceptable; FAIL = an error.", "",
         f"Counts: {n['PASS']} PASS, {n['FLAG']} FLAG, {n['FAIL']} FAIL.", ""]
    for st in ("FAIL", "FLAG"):
        rows = [c for c in checks if c["status"] == st]
        if rows:
            L += [f"## {st} ({len(rows)})", ""]
            for c in rows:
                L += [f"**{c['check']}**", "", f"- Detail: {c['detail']}"] + ([f"- Why: {c['explanation']}"] if c.get("explanation") else []) + [""]
    L += ["## Planned empty cells", "", "Cells that are empty or infinite because the quantity does not exist:", "",
          "| file | column | reason |", "|---|---|---|"]
    L += [f"| {f} | {c} | {r} |" for (f, c), r in NOT_APPLICABLE.items()]
    L += ["", f"## PASS ({n['PASS']})", ""] + [f"- {c['check']}: {c['detail']}" for c in checks if c["status"] == "PASS"]
    (RESULTS / "audit_report.md").write_text("\n".join(L) + "\n")


def js(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


# Columns where an empty or infinite cell is a planned "not applicable" value, with the reason. Anything else fails.
_T4_NA_G = ("G10_median", "G10_ms_median", "G10_ms_q05", "G10_ms_q95", "G60_median", "G60_ms_median", "G60_ms_q05",
            "G60_ms_q95", "tau_c_median", "G10_prior_dominated", "G60_prior_dominated")
NOT_APPLICABLE = {
    **{("review_hier.csv", c): "the model without offline learning has no gain" for c in ("G60", "G60_lo", "G60_hi", "ms", "ms_lo", "ms_hi")},
    **{("task3_audit_fim.csv", c): "Inf = G60 not identified by the design (singular Fisher information)" for c in ("sd_mean", "sd_worst", "sd_centre")},
    **{("task3_library.csv", c): "Inf = G60 not identified by the design (singular Fisher information)" for c in ("sd_mean", "sd_worst", "sd_centre")},
    **{("task4_bootstrap.csv", c): "Holm correction is over the primary pair only" for c in ("p_holm", "p_holm_mc_hi")},
    **{("task4_diagnostics.csv", c): "SVI fits (secondary pair) have no MCMC diagnostics" for c in ("max_rhat", "min_ess_bulk", "min_ess_tail", "mean_steps")},
    **{("task4_diagnostics.csv", c): "no retry was run (passed first, or SVI)" for c in ("retry_rhat", "retry_ess", "retry_div", "retry_passed")},
    **{("task4_posteriors.csv", c): "one-timescale models have no slow RI component" for c in ("tau_r2", "phi")},
    **{("task4_posteriors.csv", c): "online-only models have no offline gain" for c in _T4_NA_G},
    ("task4_upper_bounds.csv", "median_ms"): "combined rows report the bound only",
    ("task4_upper_bounds.csv", "tau_median"): "between-data-set SD exists only for the random-effects rows",
    ("task4_upper_bounds.csv", "tau_q05"): "between-data-set SD exists only for the random-effects rows",
    ("task4_upper_bounds.csv", "tau_q95"): "between-data-set SD exists only for the random-effects rows",
    ("task4_diagnostics.csv", "worst_mixing"): "listed only for fits whose last NUTS run failed the diagnostics",
    **{("task4_upper_bounds.csv", f"ub_ms_at_{d}_scale"): "per-scale conversion is given for the combined rows only"
       for d in ("G&R 2024", "G&R 2022", "Das Exp. 1", "Das Exp. 2", "ds006502")},
    **{("gain_sizes.csv", c): "reported only for the estimates that have it (plan 09)" for c in
       ("G60_lo", "G60_hi", "B", "beta", "beta_lo", "beta_hi", "p_beta_neg", "p_omega_neg", "fit", "log_units_better")},
    ("hier_check_real.csv", "log_units_better"): "only for the fits that used the Laplace approximation",
    **{("review2_bootstrap_draws.csv", c): "computed only for the lack-of-fit tests" for c in ("t_block", "t_pos")},
    ("review2_lof.csv", "rms_offset_ms"): "offsets exist only for the two offset tests",
    ("review2_lof.csv", "max_offset_ms"): "offsets exist only for the two offset tests",
    **{("review2_bootstrap.csv", c): "no gain fitted" for c in ("gain10", "gain60")},
    **{("review_n80.csv", c): "Inf = 80% power not reached at the largest N run" for c in ("n80", "lo", "hi")},
}
NA_KEYS = {c for _, c in NOT_APPLICABLE}      # the same names inside the JSON summaries


def nonfinite(o, key=None) -> int:
    if isinstance(o, dict):
        return sum(nonfinite(v, k) for k, v in o.items())
    if isinstance(o, list):
        return sum(nonfinite(v, key) for v in o)
    return int(key not in NA_KEYS and (o is None or isinstance(o, float) and not math.isfinite(o)))


def audit_finite() -> None:
    bad, n, na = {}, 0, 0
    for f in sorted(RESULTS.glob("*.csv")):
        if f.name in T1_FITS:      # empty cells = parameter not in the model; checked structurally in audit_task1
            continue
        d = pd.read_csv(f)
        n += d.size
        k = 0
        for c in d.columns:
            col = d[c]
            m = col.isna() | (np.isinf(col) if pd.api.types.is_numeric_dtype(col) else False)
            if (f.name, c) in NOT_APPLICABLE:
                na += int(m.sum())
            else:
                k += int(m.sum())
        if k:
            bad[f.name] = k
    for f in sorted(RESULTS.glob("*.json")):
        k = nonfinite(json.loads(f.read_text()))
        if k:
            bad[f.name] = k
    # With smoke-test counts (2-4 replicates) a correlation can be undefined; that is a FLAG there, a FAIL in a real run.
    ok("no NaN or Inf in results/ (outside the listed not-applicable columns)", not bad,
       f"{n} CSV cells and all JSON files checked; {na} planned not-applicable cells in {len(NOT_APPLICABLE)} listed columns "
       f"(audit.NOT_APPLICABLE); offending files: {bad or 'none'}", "FLAG" if SMOKE else "FAIL")


def audit_checksums() -> None:
    man = json.loads((RAW / "manifest.json").read_text())
    files = [r for s in man["sources"].values() for r in s]
    root = RAW.parents[1]
    good = sum(hashlib.sha256((root / r["file"]).read_bytes()).hexdigest() == r["sha256"] for r in files)
    ok("raw files match manifest SHA-256", good == len(files) and not man["failed"], f"{good}/{len(files)} files")
    src_ok = [bool(r.get("matches_osf", r.get("matches_source"))) for r in files]
    ok("checksums agree with the repository (OSF SHA-256; OpenNeuro MD5 of the pinned S3 version)", all(src_ok), f"{sum(src_ok)}/{len(files)} files")


def audit_fits() -> None:
    for t in (*FIT_TABLES, *T1_FITS):
        d = pd.read_csv(RESULTS / t)
        low = d[d.n_agree < 3]
        ok(f"at least 3 restarts within 1e-3 NLL: {t}", low.empty, f"{len(d) - len(low)}/{len(d)} fits; below 3: {low.groupby('model').size().to_dict() or 'none'}", "FLAG")
        ic = np.abs(d.bic - (2 * d.nll + d.k * np.log(d.n))).max() + np.abs(d.aic - (2 * d.nll + 2 * d.k)).max()
        ok(f"AIC/BIC recomputed from NLL, k, n: {t}", ic < 1e-6, f"max discrepancy {ic:.1e}")
        if t in T1_FITS:           # nesting and bounds of the Task 1 family: audit_task1
            continue
        key = [c for c in ("dataset", "scale", "first_seq_scored", "condition", "participant") if c in d]
        w, worst = d.pivot(index=key, columns="model", values="nll"), -np.inf
        for big, small in (("M_Full", "M_OnlineRI"), ("M_Full", "M_OfflineOnly"), ("M_Full", "M_OfflineWithRI"), ("M_FullTwoRI", "M_OnlineTwoRI")):
            if big in w:
                worst = max(worst, float((w[big] - w[small]).max()))
        ok(f"larger nested model never fits worse: {t}", worst < 1e-3, f"largest NLL excess {worst:.1e}")
        b = d[d.model == "M_Full"]
        share = float((b.at_bounds != "none").mean())
        ok(f"M_Full parameters inside bounds: {t}", share == 0, f"{100 * share:.0f}% of M_Full fits have a parameter at a bound (a symptom of weak identifiability)", "FLAG")
    mc = pd.read_csv(RESULTS / "benchmark2_mc_trials.csv")
    ok("at least 3 restarts agree: Monte Carlo M_Full fits", bool((mc.n_agree_full >= 3).all()), f"{int((mc.n_agree_full >= 3).sum())}/{len(mc)} fits", "FLAG")


def audit_intervals() -> None:
    sets = [*js("benchmark2_profiles.json")["profiles"], *js("benchmark3_group_profiles.json").values(), *js("benchmark3_pooled_profiles.json").values()]
    bad = sum(not p["ci_lo"] - 1e-9 <= p["mle"] <= p["ci_hi"] + 1e-9 for p in sets)
    neg = sum(min(p["lr"]) < -1e-6 for p in sets)
    ok("every profile interval contains its estimate", bad + neg == 0, f"{len(sets) - bad}/{len(sets)} intervals; {neg} profiles with a negative LR")


def audit_holdout() -> None:
    """Retention scores are reproduced from training rows alone and ignore the test values."""
    ref = pd.read_csv(RESULTS / "benchmark3_individual_holdout.csv").set_index(["participant", "split", "model"])
    same = moved = total = 0
    worst = 0.0
    rng = np.random.default_rng(0)
    for ds in ("gupta_rickard_2024", "gupta_rickard_2022"):
        d = load(ds)
        for cond, dc in d.groupby("condition"):
            fitted = set(ref.index.get_level_values("participant"))      # all participants, or the smoke subset
            ids = [(i, p) for i, ((_, p), _) in enumerate(d.groupby(["condition", "participant"])) if p in set(dc.participant) & fitted]
            seed, pid = ids[len(ids) // 2]
            g = d[d.participant == pid]
            s, (train, test) = series(g), phases(g)
            assert not train & test and max(train) < min(test)
            keep = np.isin(s.block, list(train | test))
            s = s.masked(keep)
            for r in holdout(s, train, test, float(cond[1:]), seed=seed):
                if r["split"] == "retention":
                    worst = max(worst, abs(r["rmse"] - ref.loc[(pid, "retention", r["model"]), "rmse"]))
            tr = np.isin(s.block, list(train))
            y2 = np.where(tr, s.y, rng.uniform(0.2, 50, len(s.y)))
            for m in M.MODELS.values():
                f1 = M.fit(m, s.masked(tr), n_starts=6, seed=0)
                f2 = M.fit(m, M.Data(s.brk, y2, s.w, s.block, s.label).masked(tr), n_starts=6, seed=0)
                total += 1
                same += f1.theta == f2.theta and np.array_equal(f1.predict(s.brk), f2.predict(s.brk))
            moved += 1
    ok("retention data held out: forecasts unchanged when test values are replaced by noise", same == total, f"{same}/{total} model fits identical in {moved} participants")
    ok("stored retention scores are reproducible", worst < 1e-6, f"max RMSE difference {worst:.1e} s")


def audit_figures() -> None:
    bad = []
    for f in FIGS:
        png, pdf = FIGURES / f"{f}.png", FIGURES / f"{f}.pdf"
        if not (png.exists() and pdf.exists()) or pdf.read_bytes()[:4] != b"%PDF" or round(Image.open(png).info["dpi"][0]) != 300:
            bad.append(f)
    ok("figures exist as 300 DPI PNG and PDF", not bad, f"{len(FIGS) - len(bad)}/{len(FIGS)}")
    newest = max(p.stat().st_mtime for p in RESULTS.glob("benchmark*"))
    ok("figures are newer than the results they show", not bad and min((FIGURES / f"{f}.png").stat().st_mtime for f in FIGS) > newest, "modification times compared")


def audit_paper_figures() -> None:
    """Task 5 figures: one script per figure in src/figs (f* = main, s* = supplementary)."""
    names = [("main", "fig" + f.stem[1:]) for f in sorted((ROOT / "src" / "figs").glob("f[0-9]_*.py"))]
    names += [("supp", "figS" + f.stem[1:]) for f in sorted((ROOT / "src" / "figs").glob("s[0-9]_*.py"))]
    bad = []
    for sub, f in names:
        png, pdf = FIGURES / sub / f"{f}.png", FIGURES / sub / f"{f}.pdf"
        if not (png.exists() and pdf.exists()) or pdf.read_bytes()[:4] != b"%PDF" or round(Image.open(png).info["dpi"][0]) != 300:
            bad.append(f)
    ok("paper figures exist as 300 DPI PNG and vector PDF", not bad, f"{len(names) - len(bad)}/{len(names)} ({sum(s == 'main' for s, _ in names)} main); missing or wrong: {bad or 'none'}", "FLAG" if SMOKE else "FAIL")
    cap = json.loads((FIGURES / "captions.json").read_text()) if (FIGURES / "captions.json").exists() else {}
    nocap = [f for _, f in names if not cap.get(f, {}).get("text")]
    ok("every paper figure has a caption generated from results (figures/captions.json)", not nocap, f"missing: {nocap or 'none'}", "FLAG" if SMOKE else "FAIL")
    res = [q for q in (*RESULTS.glob("*.csv"), *RESULTS.glob("*.json")) if q.name not in ("audit.json", "paper_numbers.json")]
    if bad or not res:
        return
    newest = max(q.stat().st_mtime for q in res)
    old = [f for sub, f in names if (FIGURES / sub / f"{f}.png").stat().st_mtime < newest]
    ok("paper figures are newer than every results table", not old, f"older than the newest results file ({max(res, key=lambda q: q.stat().st_mtime).name}): {old or 'none'}")


def audit_tables() -> None:
    """Paper tables (src/tables.py): each in Markdown and LaTeX, with a caption, newer than the results."""
    from .tables import OUT as TAB
    names = ("table1_datasets", "table2_human_evidence", "table3_designs", "tableS1_task2_verdicts", "tableS2_published_designs",
             "tableS3_parameters", "tableS4_variants", "tableS5_das34", "tableS6_lack_of_fit", "tableS7_spread", "tableS8_plans")
    miss = [t for t in names if not ((TAB / f"{t}.md").exists() and (TAB / f"{t}.tex").exists())]
    cap = json.loads((TAB / "captions.json").read_text()) if (TAB / "captions.json").exists() else {}
    miss += [f"{t} (caption)" for t in names if not cap.get(t, {}).get("text")]
    ok("paper tables generated by code (Markdown and LaTeX, with captions)", not miss, f"{len(names)} tables; missing: {miss or 'none'}",
       "FLAG" if SMOKE else "FAIL")                             # smoke runs lack some inputs
    res = [q for q in (*RESULTS.glob("*.csv"), *RESULTS.glob("*.json")) if q.name not in ("audit.json", "paper_numbers.json")]
    if miss or not res:
        return
    newest = max(q.stat().st_mtime for q in res)
    old = [t for t in names if (TAB / f"{t}.md").stat().st_mtime < newest]
    ok("paper tables are newer than every results table", not old, f"older: {old or 'none'}")


def audit_paper_numbers() -> None:
    """results/paper_numbers.json: every entry names an existing results file and has a value."""
    f = RESULTS / "paper_numbers.json"
    if not f.exists():
        ok("paper numbers file exists", False, "results/paper_numbers.json missing")
        return
    d = json.loads(f.read_text())
    root = RESULTS.parent
    bad_src = sorted({v["source"] for v in d.values() if not (root / v["source"]).exists()})
    empty = [k for k, v in d.items() if v["value"] is None]
    ok("paper numbers come from existing results files", not bad_src, f"{len(d)} numbers; missing sources: {bad_src or 'none'}")
    ok("paper numbers have values", not empty, f"empty: {empty[:10] or 'none'}", "FLAG" if SMOKE else "FAIL")


def audit_manuscript() -> None:
    """Task 6: the manuscript is built from paper_numbers.json, every number is traceable, every reference is annotated."""
    import re
    from .check_numbers import check
    from .manuscript import SRC
    if not SRC.exists():
        ok("manuscript source exists", False, "paper/main.src.tex missing", "FLAG" if SMOKE else "FAIL")
        return
    problems, bare, dcs = check()
    ok("manuscript: every placeholder names a number in paper_numbers.json", not problems,
       f"problems: {problems[:5] or 'none'}", "FLAG" if SMOKE else "FAIL")
    ok("manuscript: no bare numbers outside placeholders, design constants and equations", not bare,
       f"{len(bare)} bare; design constants typed by hand: {len(dcs)} distinct (listed in paper/number_check.md)")
    out = ROOT / "paper" if not SMOKE else OUT_ROOT / "paper"
    pdf, wc = out / "main.pdf", out / "wordcount.json"
    if SMOKE and not pdf.exists():
        add("manuscript PDF built", "FLAG", "smoke run: the PDF is built only in the full run")
        return
    deps = [SRC, ROOT / "paper" / "references.bib", RESULTS / "paper_numbers.json"]
    stale = [d.name for d in deps if pdf.exists() and d.exists() and d.stat().st_mtime > pdf.stat().st_mtime]
    ok("manuscript PDF built and newer than its source, references and numbers", pdf.exists() and not stale,
       f"{'missing' if not pdf.exists() else 'stale vs ' + str(stale) if stale else 'paper/main.pdf'}")
    if wc.exists():
        w = json.loads(wc.read_text())
        ok("manuscript length: abstract <= 250 words, main text 5,000-7,000 words",
           w["abstract"] <= 250 and 5000 <= w["main_text"] <= 7000, f"abstract {w['abstract']}, main text {w['main_text']}, "
           f"methods {w['methods']} (rough count, floats and math excluded)")
    bib = (ROOT / "paper" / "references.bib").read_text()
    entries = re.findall(r"^@\w+\{([^,]+),", bib, flags=re.M)
    unannotated = [k for c, k in re.findall(r"(% Cited for:[^\n]*\n)?@\w+\{([^,]+),", bib) if not c]
    ok("references: every entry has a 'Cited for ... checked' comment", not unannotated, f"{len(entries)} entries; "
       f"without comment: {unannotated or 'none'}")
    src = SRC.read_text()
    cited = set(k.strip() for grp in re.findall(r"\\cite[tp]?\*?(?:\[[^\]]*\])?\{([^}]*)\}|\\citealp\{([^}]*)\}", src)
                for g in grp if g for k in g.split(","))
    missing = sorted(cited - set(entries))
    unused = sorted(set(entries) - cited)
    ok("references: every citation is in references.bib", not missing, f"{len(cited)} cited; missing: {missing or 'none'}")
    ok("references: every bib entry is cited", not unused, f"uncited: {unused or 'none'}", "FLAG")


def audit_kit() -> None:
    """Task 8: the kit's generated files match the results they come from; the kit analysis is calibrated."""
    from . import kit_build as KB
    js = KB.SCHEDULE_JS
    try:
        want = KB.schedule()
        t = js.read_text() if js.exists() else ""
        have = json.loads(t[t.index("{"):t.rindex("}") + 1]) if t else None
        ok("kit: browser schedule equals the recommended Task 3 design", have == json.loads(json.dumps(want)),
           f"{want['name']}, {len(want['arms'])} arms x {want['n_blocks']} blocks")
    except (FileNotFoundError, KeyError, ValueError) as e:
        ok("kit: browser schedule equals the recommended Task 3 design", False, f"cannot check: {e}", "FLAG" if SMOKE else "FAIL")
    pr, src = KB.PREREG, KB.PREREG_SRC
    deps = [src, RESULTS / "paper_numbers.json", RESULTS / "kit_validation_summary.json", RESULTS / "task3_selected.json"]
    stale = [d.name for d in deps if pr.exists() and d.exists() and d.stat().st_mtime > pr.stat().st_mtime]
    text = pr.read_text() if pr.exists() else ""
    ok("kit: preregistration rendered, complete and newer than its source and numbers", bool(text) and "**??**" not in text
       and not stale, f"missing numbers: {text.count('**??**')}; older than: {stale or 'none'}", "FLAG" if SMOKE else "FAIL")
    f = RESULTS / "kit_validation_summary.json"
    if not f.exists():
        ok("kit: validation run (analysis_plan/08)", False, "results/kit_validation_summary.json missing", "FLAG" if SMOKE else "FAIL")
        return
    v = json.loads(f.read_text())
    n0, n5 = v["0ms"], v["50ms"]
    ok("kit: calibrated test keeps its false-positive rate (95% interval includes or is below 5%)",
       v["false_positive_check_pass"], f"{n0['rejections']}/{n0['studies']} null studies rejected "
       f"({100 * n0['rate']:.1f}%, 95% interval {100 * n0['rate_lo']:.1f}-{100 * n0['rate_hi']:.1f}%)")
    ok("kit: power of the pre-registered analysis at the target N reaches 80% (interval not wholly below)",
       not v["power_below_80"], f"{n5['rejections']}/{n5['studies']} studies with a 50 ms gain rejected "
       f"({100 * n5['rate']:.1f}%, 95% interval {100 * n5['rate_lo']:.1f}-{100 * n5['rate_hi']:.1f}%)", "FLAG")


def audit_task1() -> None:
    """Task 1 refit: files, structure, nesting, equivalence with the old code, recomputation."""
    need = [*T1_FITS, "task1_group_retention.csv", "task1_pooled_retention.csv", "task1_ranking_stability.csv",
            "task1_retention_bias.csv", "task1_bounds.csv", "task1_report.md"]
    miss = [f for f in need if not (RESULTS / f).exists()]
    ok("Task 1 result files exist", not miss, f"missing: {miss or 'none'}")
    if miss:
        return
    rep = (RESULTS / "task1_report.md").read_text()
    ok("Task 1 report has ranking-stability and retention-bias tables", "## 3. Ranking stability" in rep and "## 7. Retention" in rep, "sections 3 and 7")
    keys = ["level", "dataset", "participant", "first_scored", "first_rule", "scale", "condition"]
    tabs = {t: pd.read_csv(RESULTS / t, dtype={"participant": str}) for t in T1_FITS}
    for t, d in tabs.items():
        new = d[d.coords == "G60"]
        bad = 0
        for name, x in new.groupby("model"):
            m = M.gmodel(name)
            cols = [*m.free, "nll", "bic", "aic", "sigma"]
            bad += int((~np.isfinite(x[cols].to_numpy(float))).any(axis=1).sum())
        ok(f"Task 1 fits have finite free parameters and likelihoods: {t}", bad == 0, f"{len(new)} new-model fits; rows with a missing value: {bad}")
        two = new[new.ri.isin(["RI2", "RI2lin"])]
        ok(f"two-timescale fits have tau_r1 < tau_r2: {t}", bool((two.tau_r2 > two.tau_r1).all()), f"{len(two)} fits")
        k = [c for c in keys if c in d]
        viol, pairs = 0, 0
        for _, x in new.groupby(k, dropna=False):
            nll = x.set_index("model").nll
            for a in nll.index:
                for b in nll.index:
                    if M.nested_in(M.gmodel(a), M.gmodel(b)):
                        pairs += 1
                        viol += int(nll[b] > nll[a] + 1e-3)
        ok(f"nested models never fit worse (NLL): {t}", viol == 0, f"{pairs} nested pairs; violations > 1e-3: {viol}", "FLAG")
        dd = []
        for old, nw in M.OLD_EQUIV.items():
            a, b = d[d.model == old].set_index(k).nll, d[d.model == nw].set_index(k).nll
            j = a.index.intersection(b.index)
            dd += list((b[j] - a[j]).to_numpy())
        dd = np.array(dd)
        ok(f"old and new code agree on equivalent models (|dNLL| <= 0.01): {t}", bool(len(dd)) and (np.abs(dd) <= 0.01).all(),
           f"{len(dd)} pairs; new better by > 0.01: {(dd < -0.01).sum()}, old better by > 0.01: {(dd > 0.01).sum()}; "
           f"by > 1: {(np.abs(dd) > 1).sum()}; largest |dNLL| {np.abs(dd).max() if len(dd) else float('nan'):.2f}", "FLAG")
    # recompute one saved fit from its parameters
    g = tabs["task1_group_fits.csv"]
    r = g[(g.model == "Hyb_RI2_R1") & (g.condition == "S10") & ~g.first_scored & (g.scale == "time")].iloc[0]
    from .human import group_mean
    d24 = load("gupta_rickard_2024")
    data = group_mean(d24[d24.condition == "S10"])
    m = M.GFAMILY["Hyb_RI2_R1"]
    obj = M.GObjective(m, data)
    nll = obj(obj.to_x({q: r[q] for q in m.free}))[0]
    ok("saved Task 1 group fit reproduces its NLL from its parameters", abs(nll - r.nll) < 1e-6, f"S10 Hyb_RI2_R1: file {r.nll:.6f}, recomputed {nll:.6f}")
    # recompute the persistence forecast from the raw group means
    ret = pd.read_csv(RESULTS / "task1_group_retention.csv")
    errs = []
    for c in ("S10", "S30", "M10", "M30"):
        gc = d24[d24.condition == c]
        tr, te = phases(gc)
        D = group_mean(gc)
        tb = sorted(tr)
        last = np.isin(D.block, tb[-2 if len(tb) < 20 else -6:]) & (D.w > 0)
        first = (D.block == min(b for b in te if ((D.block == b) & (D.w > 0)).any())) & (D.w > 0)
        mine = D.y[last].mean() - D.y[first].mean()
        f = ret[(ret.fit == "joint") & (ret.condition == c) & (ret.model == "Persistence") & ~ret.first_scored].bias_first.iloc[0]
        errs.append(abs(mine - f))
    ok("retention error of the no-change forecast recomputed from raw group means", max(errs) < 1e-9, f"max difference {max(errs):.1e} s")


def audit_task2() -> None:
    """Task 2 simulations: completeness, LR sign, calibration continuity, nominal level of the calibrated test."""
    from . import simulate2 as S2
    if not (RESULTS / "task2_report.md").exists():
        ok("Task 2 report exists", False, "results/task2_report.md missing (simulations not run yet)", "FLAG")
        return
    cal = json.loads(S2.CAL.read_text())
    P = pd.read_csv(RESULTS / "task1_pooled_fits.csv", low_memory=False)
    P = P[(P.dataset == "gupta_rickard_2024") & (P.condition == "all") & (P.scale == "time") & ~P.first_scored.astype(bool) & (P.coords == "G60")]
    d = [abs(w["bic"] - float(P[P.model == m].bic.iloc[0])) for m, w in cal["worlds"].items() if (P.model == m).any()]
    ok("Task 2 calibration worlds reproduce the Task 1 pooled BICs", bool(d) and max(d) < 1.0, f"{len(d)} worlds; max |ΔBIC| {max(d) if d else float('nan'):.3f}", "FLAG")
    for part in ("conf", "ss", "prof", "pooled", "grid"):
        f = S2.RAW / f"{part}.csv.gz"
        if not f.exists():
            ok(f"Task 2 part {part} collected", False, "missing", "FLAG")
            continue
        x = pd.read_csv(f, low_memory=False)
        want = sum(len(u["Ns"]) * u["reps"] for u in S2.units(part))
        ok(f"Task 2 part {part}: every planned study simulated", len(x) == want, f"{len(x)} of {want}")
        lr = x.filter(like="lr_")
        ok(f"Task 2 part {part}: LR >= 0", bool((lr.fillna(0) >= -1e-9).all().all()), f"{lr.size} values")
    f = RESULTS / "task2_power_grid.csv"
    if f.exists():
        g = pd.read_csv(f)
        null = g[g.kappa == 0]
        fp = float((null.power_RI2 * null.n).sum() / null.n.sum())
        ok("Task 2: calibrated test has about 5% false positives in null cells (by construction)", 0.02 <= fp <= 0.08, f"{100 * fp:.1f}%", "FLAG")


def audit_task3() -> None:
    """Task 3 design: constraints of every candidate, completeness of validation and audit, generated protocol."""
    from . import design3 as D
    if not (RESULTS / "task3_report.md").exists():
        ok("Task 3 report exists", False, "results/task3_report.md missing", "FLAG")
        return
    des = json.loads((RESULTS / "task3_library_designs.json").read_text())
    bad = [n for n, d in des.items() if d.get("family") != "benchmark2" and not D.feasible(d)]
    ok("Task 3: every library candidate meets the constraints (<= 30 min at 1.5 s/sequence, rests >= 2 s)", not bad, f"{len(des)} designs; {len(bad)} infeasible")
    for part, U in (("validate", D.validation_units() if (RESULTS / "task3_selected.json").exists() else []),
                    ("audit", [u for u in D.audit_units() if u["part"] == "audit"]),
                    ("audit_rec", [u for u in D.audit_units() if u["part"] == "audit_rec"])):
        f = D.RAW / f"{part}.csv.gz"
        if not f.exists():
            ok(f"Task 3 part {part} collected", False, "missing", "FLAG")
            continue
        x = pd.read_csv(f, low_memory=False)
        want = sum(u["reps"] for u in U)
        ok(f"Task 3 part {part}: every planned study simulated", len(x) == want, f"{len(x)} of {want}")
        if "lr_RI2" in x:
            ok(f"Task 3 part {part}: LR >= 0", bool((x.filter(like="lr_").fillna(0) >= -1e-9).all().all()), f"{len(x)} studies")
    f = RESULTS / "task3_validation_power.csv"
    if f.exists():
        g = pd.read_csv(f)
        null = g[g.effect_ms == 0]
        fp = float((null.power_RI2 * null.n).sum() / null.n.sum())
        ok("Task 3: calibrated test has about 5% false positives in null cells (by construction)", 0.02 <= fp <= 0.08, f"{100 * fp:.1f}%", "FLAG")
    proto = OUT_ROOT / "docs" / "recommended_protocol.md"
    ok("Task 3: docs/recommended_protocol.md generated after the summary", proto.exists() and
       proto.stat().st_mtime >= (RESULTS / "task3_summary.json").stat().st_mtime - 5, str(proto.exists()), "FLAG")


def audit_task4() -> None:
    """Task 4: bootstrap completeness, observed LR vs Task 1, hierarchical fit diagnostics, LOO reliability."""
    from . import bootstrap4 as B4
    from . import hier as H
    if not (RESULTS / "task4_report.md").exists():
        ok("Task 4 report exists", False, "results/task4_report.md missing", "FLAG")
        return
    f = RESULTS / "task4_bootstrap.csv"
    if f.exists():
        b = pd.read_csv(f)
        for (pair, spread), B in B4.BS.items():
            x = b[(b.pair == pair) & (b.spread == spread)]
            ok(f"Task 4 bootstrap {pair}/{'spread' if spread else 'no spread'}: B = {B} for all 5 data sets",
               len(x) == len(B4.DATASETS) and bool((x.B == B).all()), f"{len(x)} data sets; B {sorted(set(x.B))}")
        x = b[(b.pair == "RI2") & b.spread]
        rel = (x.lr_obs - x.lr_task1).abs() / x.lr_task1.abs().clip(lower=10)
        ok("Task 4: observed LR (2 starts + seeds) within 5% of the Task 1 pooled LR", bool((rel < 0.05).all()),
           "; ".join(f"{r.dataset}: {r.lr_obs:.1f} vs {r.lr_task1:.1f}" for r in x.itertuples()), "FLAG")
    else:
        ok("Task 4 bootstrap collected", False, "missing", "FLAG")
    used = {}
    for ds in H.DATASETS:
        for m in H.MODELS:
            o, how = H.best_fit(ds, m)
            used[(ds, m)] = how
    ok("Task 4: all 20 hierarchical fits exist", all(h != "missing" for h in used.values()),
       f"{sum(h != 'missing' for h in used.values())} of 20", "FLAG" if SMOKE else "FAIL")
    bad = [f"{ds}/{m}: {h}" for (ds, m), h in used.items() if h not in ("NUTS", "NUTS retry", "missing")]
    ok("Task 4: every fit passes the NUTS diagnostics (first run or retry)", not bad, "; ".join(bad) or "all pass", "FLAG")
    f = RESULTS / "task4_loo.csv"
    if f.exists():
        l = pd.read_csv(f)
        ok("Task 4: LOO comparisons reliable (<= 5 participants with Pareto-k > 0.7 per fit, all refitted)", not l.flagged_unreliable.any(),
           f"{int(l.flagged_unreliable.sum())} of {len(l)} comparisons flagged", "FLAG")
    pc = json.loads((RESULTS / "task4_prior_check.json").read_text())
    ok("Task 4: prior predictive rule applied as planned (mu widths halved once if > 20% outside)",
       (not pc["rule_triggered_at_planned"]) or np.allclose(pc["mu_prior_used"]["sd"], np.array([2.0, 2.0, 5.0, 2.0]) / 2),
       f"triggered {pc['rule_triggered_at_planned']}; sd used {pc['mu_prior_used']['sd']}")


def audit_review() -> None:
    """Plan 10 (analyses added after the review of the draft): every planned run exists, and the fixed checks hold."""
    from . import boot_variants as V
    from . import design_review as R
    from . import hier_sign as P
    need = ("review_bootstrap.csv", "review_power.csv", "review_n80.csv", "review_design.json", "review_design_5s.json", "review_hier.csv",
            "review_hier_check.csv", "review_neural.json", "power_full_error.csv")
    miss = [f for f in need if not (RESULTS / f).exists()]
    ok("plan 10: every results file exists", not miss, f"missing: {miss or 'none'}", "FLAG" if SMOKE else "FAIL")
    if miss:
        return
    b = pd.read_csv(RESULTS / "review_bootstrap.csv").set_index(["variant", "dataset"])
    short = [f"{v}/{ds}" for v, (sets, B, _) in V.V.items() if v in V.PLAN10 for ds in sets if (v, ds) not in b.index or int(b.loc[(v, ds), "B"]) != B]
    ok("plan 10: every variant of the calibrated test has its planned number of null data sets", not short,
       f"{len(b)} tests; incomplete: {short or 'none'}")
    d = pd.read_csv(RESULTS / "review_bootstrap_draws.csv")
    ok("plan 10: no repeated bootstrap draw", not d.duplicated(["variant", "dataset", "b"]).any(), f"{len(d)} draws")
    todo = [R.key(u) for u in R.units(list(R.PARTS)) if not (R.CK / f"{R.key(u)}.pkl").exists()]
    ok("plan 10: every simulated design study exists", not todo or not R.CK.exists(), f"missing units: {len(todo)}")
    p = pd.read_csv(RESULTS / "review_power.csv")
    ok("plan 10: power has an interval that contains it", bool(((p.lo <= p.power + 1e-12) & (p.hi >= p.power - 1e-12)).all()), f"{len(p)} powers")
    s = json.loads((RESULTS / "review_design.json").read_text())
    ok("plan 10: additive consolidation of recent practice equals RI recovery plus practice-only learning",
       s["equivalence_max_difference_s"] < 1e-9, f"largest difference {s['equivalence_max_difference_s']:.1e} s")
    h = pd.read_csv(RESULTS / "review_hier.csv")
    ok("plan 10: every constrained hierarchical fit exists", len(h) == 2 * len(P.DATASETS), f"{len(h)} of {2 * len(P.DATASETS)}", "FLAG")
    bad = [f"{r.dataset}/{r.model}: {r.fit}" for r in h.itertuples() if not str(r.fit).startswith("NUTS")]
    ok("plan 10: every constrained hierarchical fit passes the NUTS diagnostics", not bad, "; ".join(bad) or "all pass", "FLAG")


def audit_review2() -> None:
    """Plan 11 (second external review)."""
    from . import boot_variants as V
    from . import pooled_power as P
    from . import review2_checks as R
    need = ("review2_bootstrap.csv", "review2_lof.csv", "review2_spread.json", "review2_pooled_power.csv", "review2_checks.json", "review2_single.csv")
    miss = [f for f in need if not (RESULTS / f).exists()]
    ok("plan 11: every results file exists", not miss, f"missing: {miss or 'none'}", "FLAG" if SMOKE else "FAIL")
    if miss:
        return
    d = pd.read_csv(RESULTS / "review2_bootstrap_draws.csv")
    n = d.groupby(["variant", "dataset"]).b.nunique()
    short = [f"{v}/{ds}" for v, (sets, B, _) in V.PLAN11.items() for ds in sets if v in V.V and n.get((v, ds), 0) != (V.V[v][1])] if not SMOKE else []
    ok("plan 11: every test has its planned number of null data sets", not short, f"{len(n)} tests; incomplete: {short or 'none'}")
    q = pd.read_csv(RESULTS / "review2_pooled_power.csv").set_index(["N", "effect_ms", "spread"])
    short = [c for c, k in P.CELLS.items() if c not in q.index or q.loc[c, "studies"] != k]
    ok("plan 11: every simulated study of the pooled analysis exists", not short, f"incomplete cells: {short or 'none'}")
    s = pd.read_csv(RESULTS / "review2_single.csv")
    fp = s[s.effect_ms == 0].share
    ok("plan 11: single-rest designs have about 5% false alarms on fresh null studies", bool(fp.between(0.035, 0.065).all()) or SMOKE,
       ", ".join(f"{100 * x:.1f}%" for x in fp))
    ok("plan 11: planned number of single-rest studies", bool((s[s.effect_ms > 0].studies == R.N_STUDIES).all()), f"{int(s.studies.sum())} studies used")


def run() -> int:
    for f in (audit_finite, audit_checksums, audit_fits, audit_intervals, audit_holdout, audit_figures, audit_kit, audit_task1, audit_task2,
              audit_task3, audit_task4, audit_review, audit_review2, audit_paper_figures, audit_tables, audit_paper_numbers, audit_manuscript):
        f()
    explain_flags()
    n = {s: sum(c["status"] == s for c in checks) for s in ("PASS", "FLAG", "FAIL")}
    save_json("audit.json", dict(counts=n, checks=checks))
    write_report(n)
    print(n)
    return int(n["FAIL"] > 0)


if __name__ == "__main__":
    sys.exit(run())
