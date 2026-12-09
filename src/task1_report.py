"""Task 1 report: results/task1_report.md and its tables, generated from results/task1_*.csv.

Nothing here fits a model; every number comes from the files written by src/refit.py.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import models as M
from .config import RESULTS

FORMS = ("RI1_R0", "RI1_R1", "RI2_R0", "RI2_R1", "RI1lin_R1", "RI2lin_R1", "RI2_R2")
RANKED = [*M.GFAMILY, "M_OfflineOnly"]      # old equivalents of the other old models are duplicates
VARIANTS = [(f, s) for f in (False, True) for s in ("time", "logtime", "rate")]
RET_ORDER = ["Persistence", "Exp_R0", "Exp_R1", "Pow_R0", "Pow_R1", "On_RI1_R0", "On_RI1_R1", "On_RI2_R0", "On_RI2_R1", "On_RI2_R2",
             "On_RI1lin_R1", "On_RI2lin_R1", "Off_RI1_R0", "Off_RI1_R1", "Off_RI2_R0", "Off_RI2_R1", "Hyb_RI1_R0", "Hyb_RI1_R1",
             "Hyb_RI2_R0", "Hyb_RI2_R1", "Hyb_RI2_R2", "Hyb_RI1lin_R1", "Hyb_RI2lin_R1"]
THRESH, RET_TOL = 10.0, 0.03
VERSION = {(False, False): "first not scored", (True, False): "first scored", (True, True): "first scored + rule"}
VORDER = list(VERSION.values())


LABEL = {"gupta_rickard_2024": "G&R 2024", "gupta_rickard_2022": "G&R 2022", "das_2025_exp1": "Das 1", "das_2025_exp2": "Das 2",
         "das_2025_exp3_repeating": "Das 3 rep", "das_2025_exp3_nonrepeating": "Das 3 nonrep", "das_2025_exp4_repeating": "Das 4 rep",
         "das_2025_exp4_nonrepeating": "Das 4 nonrep", "openneuro_ds006502": "ds006502"}
PART_B = ["das_2025_exp3_repeating", "das_2025_exp3_nonrepeating", "das_2025_exp4_repeating", "das_2025_exp4_nonrepeating"]


def dlabel(ds: str) -> str:
    return LABEL.get(ds, ds)


def g60_ridge(G10: float, d: float = 10.0) -> tuple[float, float]:
    """With one rest length d only G(d) is identified: G60 at the step end (s = 0) and slow end (s = 1)."""
    from scipy.optimize import brentq
    if not np.isfinite(G10) or G10 <= 0:
        return 0.0, 0.0
    hi = M.gain({"G60": M.GBOUNDS["G60"][1], "s": 1.0}, d)
    slow = M.GBOUNDS["G60"][1] if G10 >= hi else brentq(lambda g: M.gain({"G60": g, "s": 1.0}, d) - G10, 0.0, M.GBOUNDS["G60"][1])
    return G10, slow


def verdict(d: float) -> str:
    return "offline favoured" if d >= THRESH else ("offline not favoured" if d <= -THRESH else "inconclusive")


def fmt(x, nd=1, signed=True) -> str:
    if isinstance(x, (bool, np.bool_)):
        return "yes" if x else "no"
    if isinstance(x, str):
        return x
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return (f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}") if nd >= 0 else str(x)


def md(df: pd.DataFrame, nd: int = 1, signed: bool = True) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt(r[c], nd, signed) if isinstance(r[c], (float, np.floating)) else fmt(r[c], -1) for c in cols) + " |")
    return "\n".join(out)


def fit_sets(F: pd.DataFrame, P: pd.DataFrame) -> dict[tuple, pd.DataFrame]:
    """One entry per fitted data set: (level, dataset, first_scored, scale) -> rows."""
    out = {}
    g = F[F.condition == "joint"]
    for (fs, sc), x in g.groupby(["first_scored", "scale"]):
        out[("group (joint)", "gupta_rickard_2024", fs, sc)] = x
    p = P[P.condition == "all"]
    for (ds, fs, sc), x in p.groupby(["dataset", "first_scored", "scale"]):
        out[("pooled", ds, fs, sc)] = x
    return out


def rank_row(x: pd.DataFrame) -> dict:
    b = x.drop_duplicates("model").set_index("model").bic
    c = b.reindex([m for m in RANKED if m in b.index]).sort_values()
    out = dict(best=c.index[0], dbic_runner_up=c.iloc[1] - c.iloc[0], runner_up=c.index[1],
               rank_Hyb_RI2_R1=int(list(c.index).index("Hyb_RI2_R1") + 1) if "Hyb_RI2_R1" in c else np.nan,
               primary_dbic=b.get("On_RI2_R1", np.nan) - b.get("Hyb_RI2_R1", np.nan))
    out["verdict"] = verdict(out["primary_dbic"])
    for f in FORMS:
        out[f"On-Hyb {f}"] = b.get(f"On_{f}", np.nan) - b.get(f"Hyb_{f}", np.nan)
    signs = {np.sign(out[f"On-Hyb {f}"]) for f in FORMS if np.isfinite(out[f"On-Hyb {f}"]) and abs(out[f"On-Hyb {f}"]) >= THRESH}
    out["RI forms agree"] = len(signs) <= 1
    return out


def main() -> None:
    F = pd.read_csv(RESULTS / "task1_group_fits.csv")
    I = pd.read_csv(RESULTS / "task1_individual_fits.csv", dtype={"participant": str})
    P = pd.read_csv(RESULTS / "task1_pooled_fits.csv")
    GR = pd.read_csv(RESULTS / "task1_group_retention.csv")
    GR["train_bic"] = pd.to_numeric(GR.train_bic, errors="coerce")       # 'no_fit' for the no-change reference
    PR = pd.read_csv(RESULTS / "task1_pooled_retention.csv", dtype={"participant": str})
    for D in (F, I, P, GR, PR):
        D["first_rule"] = D["first_rule"].fillna(False).astype(bool) if "first_rule" in D else False
        D["version"] = [VERSION[(bool(a), bool(b))] for a, b in zip(D.first_scored, D.first_rule)]
    F3, I3, P3, GR3, PR3 = F, I, P, GR, PR                 # all three scoring versions (section 3c)
    F, I, P, GR, PR = (D[~D.first_rule].copy() for D in (F3, I3, P3, GR3, PR3))   # sections 1-10: plan 01 variants only
    summary, txt = {}, []

    # ------------------------------------------------------------------ continuity
    cont = []
    for lvl, D, keys in (("group", F, ["first_scored", "scale", "condition"]), ("pooled", P, ["dataset", "first_scored", "scale", "condition"]),
                         ("individual", I, ["dataset", "participant", "first_scored"])):
        for old, new in M.OLD_EQUIV.items():
            a = D[D.model == old].set_index(keys).nll
            b = D[D.model == new].set_index(keys).nll
            j = a.index.intersection(b.index)
            if len(j):
                d = (b[j] - a[j]).to_numpy()
                cont.append(dict(level=lvl, old=old, new=new, fits=len(j), max_abs_dnll=np.abs(d).max(), new_better_by_gt_0_01=(d < -0.01).mean(),
                                 old_better_by_gt_0_01=(d > 0.01).mean()))
    cont = pd.DataFrame(cont)
    ref = pd.read_csv(RESULTS / "benchmark3_group_fits.csv")
    ref = ref[(ref.scale == "time") & ~ref.first_seq_scored & (ref.condition == "joint") & (ref.model == "M_Full")].nll
    new = F[(F.scale == "time") & ~F.first_scored & (F.condition == "joint") & (F.model == "Hyb_RI1_R0")].nll
    summary["continuity_joint_M_Full_nll_old_pipeline"] = float(ref.iloc[0]) if len(ref) else None
    summary["continuity_joint_Hyb_RI1_R0_nll"] = float(new.iloc[0]) if len(new) else None

    # ------------------------------------------------------------------ ranking stability
    sets = fit_sets(F, P)
    rows = []
    for (lvl, ds, fs, sc), x in sets.items():
        rows.append(dict(level=lvl, dataset=ds, first_scored=fs, scale=sc, **rank_row(x)))
    RS = pd.DataFrame(rows).sort_values(["level", "dataset", "first_scored", "scale"], key=lambda s: s.map({"time": 0, "logtime": 1, "rate": 2}).fillna(s) if s.name == "scale" else s)
    RS.to_csv(RESULTS / "task1_ranking_stability.csv", index=False)
    stab = []
    for (lvl, ds), x in RS.groupby(["level", "dataset"], sort=False):
        stab.append(dict(level=lvl, dataset=ds, variants=len(x), same_best=x.best.nunique() == 1, bests=", ".join(sorted(set(x.best))),
                         same_sign_primary=len({np.sign(v) for v in x.primary_dbic}) == 1, verdicts=", ".join(sorted(set(x.verdict)))))
    stab = pd.DataFrame(stab)
    prim = RS[(~RS.first_scored) & (RS.scale == "time")]
    summary["primary"] = {f"{r.level}|{r.dataset}": dict(dbic_On_minus_Hyb_RI2_R1=r.primary_dbic, verdict=r.verdict, best=r.best) for r in prim.itertuples()}

    # ------------------------------------------------------------------ first-sequence times (explains the first-scored variants)
    from .human import load
    fd = []
    for ds in ("gupta_rickard_2024", "gupta_rickard_2022", "das_2025_exp1", "das_2025_exp2", "openneuro_ds006502"):
        d = load(ds, True)
        d = d[d.use & d.phase.isin(["train", "test"])]
        for lab, x in (("first of block", d[d["first"]]), ("position >= 2", d[~d["first"]])):
            r = x.y / x.groupby("participant").y.transform("median")
            fd.append(dict(dataset=ds, sequences=lab, n=len(x), median_s=x.y.median(), p99_s=x.y.quantile(.99), max_s=x.y.max(),
                           share_over_3x_person_median=(r > 3).mean()))
    FD = pd.DataFrame(fd)
    FD.to_csv(RESULTS / "task1_first_sequence_times.csv", index=False)
    summary["first_sequence_max_s"] = {r.dataset: float(r.max_s) for r in FD[FD.sequences == "first of block"].itertuples()}

    # ------------------------------------------------------------------ three scoring versions (analysis_plan/01b)
    sets3 = {}
    for (ver, sc), x in F3[F3.condition == "joint"].groupby(["version", "scale"]):
        sets3[("group (joint)", "gupta_rickard_2024", ver, sc)] = x
    for (ds, ver, sc), x in P3[P3.condition == "all"].groupby(["dataset", "version", "scale"]):
        sets3[("pooled", ds, ver, sc)] = x
    v3 = []
    for (lvl, ds, ver, sc), x in sets3.items():
        r3 = rank_row(x)
        b = x.drop_duplicates("model").set_index("model").bic
        v3.append(dict(level=lvl, dataset=ds, scale=sc, version=ver, best=r3["best"], primary_dbic=r3["primary_dbic"], verdict=r3["verdict"],
                       restart_dbic=b.get("Hyb_RI2_R0", np.nan) - b.get("Hyb_RI2_R1", np.nan)))
    V3 = pd.DataFrame(v3)
    V3.to_csv(RESULTS / "task1_three_versions.csv", index=False)
    so = {"time": 0, "logtime": 1, "rate": 2}
    W3 = V3.pivot_table(index=["level", "dataset", "scale"], columns="version", values=["primary_dbic", "best", "restart_dbic"], aggfunc="first")
    W3 = W3.reset_index().sort_values(["level", "dataset", "scale"], key=lambda c: c.map(so) if c.name == "scale" else c)
    tab3a = pd.DataFrame({"level": W3.level, "dataset": W3.dataset, "scale": W3.scale,
                          **{f"ΔBIC(On−Hyb): {v}": W3[("primary_dbic", v)] for v in VORDER},
                          **{f"best: {v}": W3[("best", v)] for v in VORDER}})
    tab3b = pd.DataFrame({"level": W3.level, "dataset": W3.dataset, "scale": W3.scale,
                          **{f"ΔBIC(R0−R1), Hyb_RI2: {v}": W3[("restart_dbic", v)] for v in VORDER}})
    stab9 = []
    for (lvl, ds), x in V3.groupby(["level", "dataset"], sort=False):
        p0 = x[(x.version == VORDER[0]) & (x.scale == "time")].primary_dbic.iloc[0]
        pr = x[(x.version == VORDER[2]) & (x.scale == "time")].primary_dbic.iloc[0]
        stab9.append(dict(level=lvl, dataset=ds, variants=len(x), same_best_all=x.best.nunique() == 1,
                          same_sign_primary_all=len({np.sign(v) for v in x.primary_dbic}) == 1,
                          rule_time_same_sign_as_primary=np.sign(pr) == np.sign(p0), primary_time=p0, rule_time=pr,
                          verdicts=", ".join(sorted(set(x.verdict)))))
    STAB9 = pd.DataFrame(stab9)
    rem = []
    for ds in ("gupta_rickard_2024", "gupta_rickard_2022", "das_2025_exp1", "das_2025_exp2", "openneuro_ds006502"):
        a, b = load(ds, True), load(ds, "rule")
        na, nb = int((a.use & a["first"]).sum()), int((b.use & b["first"]).sum())
        rem.append(dict(dataset=ds, first_scored_without_rule=na, first_kept_by_rule=nb, removed_share=1 - nb / na))
    REM = pd.DataFrame(rem)
    ind3 = []
    for (ds, ver), x in I3[I3.coords == "G60"].groupby(["dataset", "version"]):
        w = x.pivot(index="participant", columns="model", values="bic")
        d = w["On_RI2_R1"] - w["Hyb_RI2_R1"]
        ind3.append(dict(dataset=ds, version=ver, people=len(w), frac_offline_favoured=(d >= THRESH).mean(),
                         frac_not_favoured=(d <= -THRESH).mean(), frac_restart_helps=((w["Hyb_RI2_R0"] - w["Hyb_RI2_R1"]) >= THRESH).mean()))
    IND3 = pd.DataFrame(ind3).sort_values(["dataset", "version"], key=lambda c: c.map(VORDER.index) if c.name == "version" else c)
    ret3 = []
    J3 = GR3[GR3.fit == "joint"]
    for ver, x in J3.groupby("version"):
        m = x.groupby("model").bias_first.mean()
        tb3 = x[x.model != "Persistence"].groupby("model").train_bic.first().astype(float)
        best = tb3.idxmin()
        ok10 = tb3[tb3 - tb3.min() <= THRESH].index
        ret3.append(dict(fit="joint group (2024)", version=ver, persistence=m.get("Persistence"), best_training_model=best, its_error=m[best],
                         min_error_within_10=m[ok10].min(), max_error_within_10=m[ok10].max()))
    for (ds, ver), x in PR3.groupby(["dataset", "version"]):
        m = x.groupby("model").bias_first.mean()
        tb3 = P3[(P3.condition == "train") & (P3.dataset == ds) & (P3.version == ver) & (P3.coords == "G60")].set_index("model").bic
        best = tb3.idxmin()
        ok10 = [k for k in tb3[tb3 - tb3.min() <= THRESH].index if k in m]
        ret3.append(dict(fit=f"pooled {ds}", version=ver, persistence=m.get("Persistence"), best_training_model=best, its_error=m.get(best),
                         min_error_within_10=m[ok10].min(), max_error_within_10=m[ok10].max()))
    RET3 = pd.DataFrame(ret3).sort_values(["fit", "version"], key=lambda c: c.map(VORDER.index) if c.name == "version" else c)
    summary["first_rule"] = dict(removed=REM.to_dict("records"), versions=V3.to_dict("records"), stability9=STAB9.to_dict("records"),
                                 individuals=IND3.to_dict("records"), retention=RET3.to_dict("records"))

    # ------------------------------------------------------------------ restart terms
    rr = []
    for (lvl, ds, fs, sc), x in sets.items():
        if sc != "time":
            continue
        b = x.drop_duplicates("model").set_index("model").bic
        row = dict(level=lvl, dataset=ds, first_scored=fs)
        for lrn in ("On", "Off", "Hyb"):
            for ri in ("RI1", "RI2"):
                row[f"{lrn}_{ri}"] = b.get(f"{lrn}_{ri}_R0", np.nan) - b.get(f"{lrn}_{ri}_R1", np.nan)
        row["Pow"], row["Exp"] = b.get("Pow_R0") - b.get("Pow_R1"), b.get("Exp_R0") - b.get("Exp_R1")
        row["Hyb_RI2: R1 − R2 (+ = R2 better)"] = b.get("Hyb_RI2_R1", np.nan) - b.get("Hyb_RI2_R2", np.nan)
        rr.append(row)
    RR = pd.DataFrame(rr)

    # ------------------------------------------------------------------ full ranking, primary variant
    full = {}
    for (lvl, ds, fs, sc), x in sets.items():
        if fs or sc != "time":
            continue
        b = x.drop_duplicates("model").set_index("model").bic
        full[f"{'group' if lvl.startswith('group') else 'pooled'} {dlabel(ds)}"] = b - b.reindex(RANKED).min()
    FR = pd.DataFrame(full)
    FR = FR.reindex([m for m in RET_ORDER if m in FR.index] + [m for m in FR.index if m not in RET_ORDER])
    FR.index.name = "model"
    FR.to_csv(RESULTS / "task1_bic_primary.csv")

    # ------------------------------------------------------------------ individuals
    ind = []
    for (ds, fs), x in I[I.coords == "G60"].groupby(["dataset", "first_scored"]):
        w = x.pivot(index="participant", columns="model", values="bic")
        best = w[[m for m in M.GFAMILY if m in w]].idxmin(axis=1)
        d = w["On_RI2_R1"] - w["Hyb_RI2_R1"]
        row = dict(dataset=ds, first_scored=fs, people=len(w), frac_offline_favoured=(d >= THRESH).mean(), frac_not_favoured=(d <= -THRESH).mean(),
                   median_dbic=d.median(), frac_restart_helps=((w["Hyb_RI2_R0"] - w["Hyb_RI2_R1"]) >= THRESH).mean(),
                   frac_two_timescale_helps=((w["Hyb_RI1_R1"] - w["Hyb_RI2_R1"]) >= THRESH).mean(),
                   top_models=", ".join(f"{k} {v:.0%}" for k, v in best.value_counts(normalize=True).head(4).items()))
        ind.append(row)
    IND = pd.DataFrame(ind)
    summary["individual"] = IND.to_dict("records")

    # ------------------------------------------------------------------ retention
    order = {m: i for i, m in enumerate(RET_ORDER)}
    J = GR[GR.fit == "joint"]
    jt = J.pivot_table(index="model", columns=["first_scored", "condition"], values="bias_first")
    ret = pd.DataFrame({"model": jt.index})
    for fs in (False, True):
        if fs in jt.columns.get_level_values(0):
            sub = jt[fs]
            for c in sub.columns:
                ret[f"{c}{' (1st scored)' if fs else ''}"] = sub[c].to_numpy()
            ret[f"mean{' (1st scored)' if fs else ''}"] = sub.mean(axis=1).to_numpy()
    ja = J[~J.first_scored].groupby("model").bias_all.mean()
    ret["mean, all test blocks"] = ret.model.map(ja)
    tb = J[~J.first_scored].groupby("model").train_bic.first()
    ret["ΔBIC training fit"] = ret.model.map(tb - tb.min()).astype(object).where(ret.model != "Persistence", "no fit")
    ret = ret.sort_values("model", key=lambda s: s.map(order).fillna(99))
    RB = ret.copy()
    pg = GR[(GR.fit == "per_group") & ~GR.first_scored].groupby("model").agg(bias_first=("bias_first", "mean"), bias_all=("bias_all", "mean")).reset_index()
    spread = []
    for (fit, fs, c), x in GR[GR.model != "Persistence"].groupby(["fit", "first_scored", "condition"]):
        dB = x.train_bic - x.train_bic.min()
        ok10 = x[dB <= THRESH]
        best = x.loc[x.train_bic.idxmin()]
        spread.append(dict(fit=fit, first_scored=fs, condition=c, best_training_model=best.model, its_error=best.bias_first,
                           models_within_10=ok10.model.str.split("|").str[0].nunique(), min_error=ok10.bias_first.min(), max_error=ok10.bias_first.max()))
    SP = pd.DataFrame(spread)
    SP.to_csv(RESULTS / "task1_retention_spread.csv", index=False)
    summary["retention_spread"] = SP.to_dict("records")
    pp = PR[~PR.first_scored].groupby(["dataset", "model"]).agg(bias_first=("bias_first", "mean"), se=("bias_first", lambda v: v.std(ddof=1) / np.sqrt(len(v))),
                                                                 bias_all=("bias_all", "mean"), people=("bias_first", "size")).reset_index()
    ppw = pp.pivot(index="model", columns="dataset", values="bias_first").reset_index().sort_values("model", key=lambda s: s.map(order).fillna(99))
    ptb = P[(P.condition == "train") & ~P.first_scored & (P.coords == "G60")]
    for ds in ppw.columns[1:]:
        b = ptb[ptb.dataset == ds].set_index("model").bic
        ppw[f"{ds} ΔBIC train"] = ppw.model.map(b - b.min())
    ppw = ppw[["model", *sorted(ppw.columns[1:])]]
    ppw.columns = ["model", *[dlabel(c.replace(" ΔBIC train", "")) + (" ΔBIC train" if c.endswith("ΔBIC train") else "") for c in ppw.columns[1:]]]
    RB.to_csv(RESULTS / "task1_retention_bias.csv", index=False)
    pp.to_csv(RESULTS / "task1_retention_bias_pooled.csv", index=False)
    mean_col = "mean"
    m0 = RB.set_index("model")[mean_col]
    removers = [m for m, v in m0.items() if m != "Persistence" and abs(v) <= RET_TOL]
    term = []
    for name, pairs in (("two-timescale RI", [("On_RI1_R0", "On_RI2_R0"), ("On_RI1_R1", "On_RI2_R1"), ("Hyb_RI1_R0", "Hyb_RI2_R0"), ("Hyb_RI1_R1", "Hyb_RI2_R1")]),
                        ("restart terms", [("On_RI1_R0", "On_RI1_R1"), ("On_RI2_R0", "On_RI2_R1"), ("Hyb_RI1_R0", "Hyb_RI1_R1"), ("Hyb_RI2_R0", "Hyb_RI2_R1")]),
                        ("offline learning", [("On_RI1_R0", "Hyb_RI1_R0"), ("On_RI1_R1", "Hyb_RI1_R1"), ("On_RI2_R0", "Hyb_RI2_R0"), ("On_RI2_R1", "Hyb_RI2_R1")])):
        for a, b in pairs:
            if a in m0 and b in m0:
                term.append(dict(term=name, without=a, bias_without=m0[a], with_=b, bias_with=m0[b], change=m0[b] - m0[a]))
    TERM = pd.DataFrame(term).rename(columns={"with_": "with"})
    summary["retention_joint_mean_bias_first"] = {k: float(v) for k, v in m0.items()}
    summary["retention_models_within_tol"] = removers

    # ------------------------------------------------------------------ bounds
    bd = []
    for lvl, D in (("individual", I[~I.first_scored]), ("group", F[~F.first_scored & (F.scale == "time") & F.condition.isin(["S10", "S30", "M10", "M30", "joint"])]),
                   ("pooled", P[~P.first_scored & (P.scale == "time") & (P.condition == "all")])):
        for (ds, model, coords), x in D.groupby(["dataset", "model", "coords"]):
            if model not in ("M_Full", "Hyb_RI1_R0", "Hyb_RI1_R1", "Hyb_RI2_R0", "Hyb_RI2_R1", "Off_RI1_R0", "M_OfflineWithRI"):
                continue
            bd.append(dict(level=lvl, dataset=ds, model=model, coords=coords, fits=len(x), any_bound=x.b_any.mean(), no_offline=x.b_no_offline.mean(),
                           shape=x.b_shape.mean(), no_online=x.b_no_online.mean(), nuisance=(x.b_nuisance != "none").mean(),
                           G60_interior_when_shape_bound=((x.G60 > 1e-6) & (x.G60 < 0.988) & x.b_shape).sum() / max(x.b_shape.sum(), 1)))
    BD = pd.DataFrame(bd)
    BD.to_csv(RESULTS / "task1_bounds.csv", index=False)
    ib = BD[(BD.level == "individual")].set_index(["dataset", "model"])
    for ds in ("gupta_rickard_2024", "gupta_rickard_2022"):
        if (ds, "M_Full") in ib.index and (ds, "Hyb_RI1_R0") in ib.index:
            summary[f"bounds_{ds}"] = dict(old_M_Full_any=float(ib.loc[(ds, "M_Full"), "any_bound"]), new_Hyb_RI1_R0_any=float(ib.loc[(ds, "Hyb_RI1_R0"), "any_bound"]),
                                           new_Hyb_RI2_R1_any=float(ib.loc[(ds, "Hyb_RI2_R1"), "any_bound"]) if (ds, "Hyb_RI2_R1") in ib.index else None)

    # ------------------------------------------------------------------ size of offline learning
    sz = []
    src = [("group (joint)", F[(F.condition == "joint") & ~F.first_scored & (F.scale == "time")]),
           ("pooled", P[(P.condition == "all") & ~P.first_scored & (P.scale == "time")])]
    for lvl, D in src:
        for (ds, model), x in D[D.coords == "G60"].groupby(["dataset", "model"]):
            if not model.startswith("Hyb_RI") or model.endswith("lin_R1"):
                continue
            r = x.iloc[0]
            on = D[(D.dataset == ds) & (D.model == model.replace("Hyb", "On"))].bic
            row = dict(level=lvl, dataset=ds, model=model, G10=100 * r.G10, G60=100 * r.G60, G300=100 * r.G300, kappa=r.kappa, tau_c=r.tau_c, s=r.s,
                       dbic_vs_online=float(on.iloc[0] - r.bic) if len(on) else np.nan)
            if "gap_end_s" in x and np.isfinite(r.get("gap_end_s", np.nan)):
                for dd in (10, 60, 300):
                    row[f"ms_{dd}"] = 1000 * r[f"G{dd}"] * r.gap_end_s
            sz.append(row)
    SZ = pd.DataFrame(sz)
    SZ.to_csv(RESULTS / "task1_offline_size.csv", index=False)

    # ------------------------------------------------------------------ fit quality
    fq = []
    for lvl, D in (("group", F), ("individual", I), ("pooled", P)):
        x = D[D.coords == "G60"]
        fq.append(dict(level=lvl, fits=len(x), frac_agree3=(x.n_agree >= 3).mean(), min_agree=int(x.n_agree.min()),
                       frac_tau_order_ok=float(((x.tau_r2 > x.tau_r1) | x.tau_r2.isna()).mean())))
    FQ = pd.DataFrame(fq)
    summary["fit_quality"] = FQ.to_dict("records")

    # ------------------------------------------------------------------ plan 01c: new data
    from scipy import stats
    A = V3[V3.dataset.isin(["das_2025_exp1", "das_2025_exp2", "openneuro_ds006502"])].copy()
    A["dataset"] = A.dataset.map(dlabel)
    WA = A.pivot_table(index=["dataset", "scale"], columns="version", values=["primary_dbic", "best"], aggfunc="first").reset_index()
    WA = WA.sort_values(["dataset", "scale"], key=lambda c: c.map(so) if c.name == "scale" else c)
    tab11 = pd.DataFrame({"dataset": WA.dataset, "scale": WA.scale, **{f"ΔBIC(On−Hyb): {v}": WA[("primary_dbic", v)] for v in VORDER},
                          **{f"best: {v}": WA[("best", v)] for v in VORDER}})
    ret11 = RET3[RET3.fit.str.contains("das_2025_exp1|das_2025_exp2")].copy()
    ret11["fit"] = ret11.fit.str.replace("pooled ", "").map(dlabel)
    sz11 = []
    for ds in ("das_2025_exp1", "das_2025_exp2", "openneuro_ds006502", *PART_B):
        x = P3[(P3.dataset == ds) & (P3.condition == "all") & (P3.scale == "time") & (P3.version == ("first scored" if ds in PART_B else "first not scored"))
               & (P3.model == "Hyb_RI2_R1")]
        if len(x):
            r = x.iloc[0]
            one = ds in PART_B or ds == "openneuro_ds006502"
            lo, hi = g60_ridge(r.G10) if one else (r.G60, r.G60)
            sz11.append(dict(dataset=dlabel(ds), scoring="first scored" if ds in PART_B else "first not scored", G10_pct=100 * r.G10,
                             G60_pct=100 * r.G60 if not one else np.nan, G60_ridge_step_pct=100 * lo if one else np.nan,
                             G60_ridge_slow_pct=100 * hi if one else np.nan, identified="G60" if not one else "only G10 (one rest length)"))
    SZ11 = pd.DataFrame(sz11)
    # part B
    b1 = []
    for (ds, ver), x in P3[P3.dataset.isin(PART_B) & (P3.condition == "all") & (P3.coords == "G60")].groupby(["dataset", "version"]):
        b = x.drop_duplicates("model").set_index("model").bic
        rr_ = rank_row(x)
        b1.append(dict(fit=dlabel(ds), version=ver, people=int(x.participants.iloc[0]), best=rr_["best"],
                       restart_Hyb_RI2=b.get("Hyb_RI2_R0") - b.get("Hyb_RI2_R1"), restart_On_RI2=b.get("On_RI2_R0") - b.get("On_RI2_R1"),
                       offline_On_minus_Hyb_RI2_R1=b.get("On_RI2_R1") - b.get("Hyb_RI2_R1")))
    B1 = pd.DataFrame(b1).sort_values(["fit", "version"], key=lambda c: c.map(VORDER.index) if c.name == "version" else c)
    L = pd.read_csv(RESULTS / "task1_pooled_linear.csv", dtype={"participant": str})
    L["first_rule"] = L.first_rule.astype(bool)
    rng = np.random.default_rng(11)
    b2 = []
    for grp, role in (("nonrepeating", "primary"), ("repeating", "secondary")):
        for rule in (False, True):
            x = L[(L.model == "On_RI2_R1") & L.first_scored.astype(bool) & (L.first_rule == rule)]
            a3 = x[x.dataset == f"das_2025_exp3_{grp}"].pi.to_numpy()
            a4 = x[x.dataset == f"das_2025_exp4_{grp}"].pi.to_numpy()
            t = stats.ttest_ind(a4, a3, equal_var=False)
            boots = [rng.choice(a4, a4.size).mean() - rng.choice(a3, a3.size).mean() for _ in range(5000)]
            b2.append(dict(group=grp, role=role + (" (rule version, exploratory)" if rule else ""), n_exp3=a3.size, n_exp4=a4.size,
                           mean_pi_exp3=a3.mean(), mean_pi_exp4=a4.mean(), diff_exp4_minus_exp3=a4.mean() - a3.mean(),
                           ci_lo=np.percentile(boots, 2.5), ci_hi=np.percentile(boots, 97.5), welch_t=t.statistic, p=t.pvalue))
    B2 = pd.DataFrame(b2)
    xo = L[(L.model == "On_RI2_R1") & L.first_scored.astype(bool) & ~L.first_rule]
    PIW = pd.DataFrame([dict(fit=dlabel(ds), corr_pi_omega=np.corrcoef(g.pi, g.omega)[0, 1], share_abs_pi_over_1s=(g.pi.abs() > 1).mean(),
                             median_pi=g.pi.median(), median_pi_plus_omega=(g.pi + g.omega).median()) for ds, g in xo.groupby("dataset")])

    def welch(a3, a4, label):
        t = stats.ttest_ind(a4, a3, equal_var=False)
        boots = [rng.choice(a4, a4.size).mean() - rng.choice(a3, a3.size).mean() for _ in range(5000)]
        return dict(measure=label, n_exp3=a3.size, n_exp4=a4.size, mean_exp3=a3.mean(), mean_exp4=a4.mean(), diff_exp4_minus_exp3=a4.mean() - a3.mean(),
                    ci_lo=np.percentile(boots, 2.5), ci_hi=np.percentile(boots, 97.5), welch_t=t.statistic, p=t.pvalue)

    b2x = []
    for grp in ("nonrepeating", "repeating"):
        tot = {e: (xo[xo.dataset == f"das_2025_exp{e}_{grp}"].pi + xo[xo.dataset == f"das_2025_exp{e}_{grp}"].omega).to_numpy() for e in (3, 4)}
        b2x.append({"group": grp, **welch(tot[3], tot[4], "π + ω (model, s)")})
        mf = {}
        for e in (3, 4):
            d = load(f"das_2025_exp{e}", True)
            d = d[(d.condition == grp.capitalize()) & d.use]
            later = d[~d["first"]].groupby(["participant", "block"]).y.median()
            fst = d[d["first"]].set_index(["participant", "block"]).y
            r = np.log(fst / later.reindex(fst.index)).dropna()
            mf[e] = r.groupby(level=0).median().to_numpy()
        b2x.append({"group": grp, **welch(mf[3], mf[4], "log(first / median of later sequences), model-free")})
    B2X = pd.DataFrame(b2x)
    summary["plan01c"] = dict(partA_C=A.to_dict("records"), retention=ret11.to_dict("records"),
                              offline_size=[{k: v for k, v in r.items() if not (isinstance(v, float) and np.isnan(v))} for r in SZ11.to_dict("records")],
                              B1=B1.to_dict("records"), B2=B2.to_dict("records"), B2_exploratory=B2X.to_dict("records"),
                              pi_omega=PIW.to_dict("records"))

    # ------------------------------------------------------------------ write the report
    def sec(title, body):
        txt.extend([f"## {title}", "", body.strip(), ""])

    txt += ["# Task 1 report: model upgrade and refit", "",
            "Generated by `src/task1_report.py` from `results/task1_*.csv` (written by `src/refit.py`). Do not edit by hand.",
            "The analysis plan is `analysis_plan/01_models.md` (committed before these fits).", "",
            "**Read this first.**",
            "- All BIC differences are **uncalibrated**: no offline learning (G60 = 0) lies on a boundary and residuals are autocorrelated. The calibrated test is Task 4.",
            "- **Primary estimand: G60**, the share of the remaining skill gap closed by a 60 s rest (author decision, 9 Dec 2026). κ and τc are derived values only.",
            f"- ΔBIC(On − Hyb) > 0 means the model **with** offline learning has the lower BIC. ≥ {THRESH:.0f} counts as 'offline favoured', ≤ −{THRESH:.0f} as 'not favoured'.",
            "- Two-timescale RI and anything chosen after seeing results are **exploratory** (CLAUDE.md §4).",
            "- Model names: `On`/`Off`/`Hyb` = online / offline / hybrid learning; `RI1`/`RI2` = one or two recovery timescales (saturating accrual); "
            "`lin` = linear accrual; `R0` = no restart terms, `R1`/`R2` = restart terms with preplanning on the first 1 or 2 sequences of a block. "
            "`Pow`/`Exp` = descriptive power law / exponential curve. Old models: `M_Full` = `Hyb_RI1_R0`, `M_OnlineRI` = `On_RI1_R0`, "
            "`M_OfflineWithRI` = `Off_RI1_R0`, `M_Descriptive` = `Pow_R0` (old (κ, τc) coordinates).", ""]
    sec("1. Continuity: the new code reproduces the old models",
        "Each old model was also fitted with the old code. Differences in NLL between equivalent models (new − old):\n\n" + md(cont, 3, False) +
        f"\n\nOld pipeline, joint 2024 group fit of M_Full: NLL {summary['continuity_joint_M_Full_nll_old_pipeline']:.3f}; "
        f"new code, Hyb_RI1_R0: {summary['continuity_joint_Hyb_RI1_R0_nll']:.3f}.")
    sec("2. Primary comparison (pooled fits, first sequence not scored, time scale)",
        "ΔBIC(On_RI2_R1 − Hyb_RI2_R1), the plan's primary comparison:\n\n" +
        md(prim[["level", "dataset", "best", "primary_dbic", "verdict"]].rename(columns={"primary_dbic": "ΔBIC(On−Hyb), RI2_R1"}), 1))
    sec("3. Ranking stability",
        "One row per fitted data set and variant. `best` is the lowest-BIC model among the 22 new models plus the old Offline-only model. "
        "`On-Hyb <form>` is ΔBIC(online − hybrid) within one RI form and restart setting. `RI forms agree`: every |ΔBIC| ≥ 10 has the same sign.\n\n" +
        md(RS.drop(columns=["runner_up"]), 1) + "\n\n**Summary across the 6 scoring × scale variants:**\n\n" + md(stab, 1, False))
    sec("3b. Why scoring first sequences changes the ranking on the time scale",
        "Scored first sequences (planned rule: first sequences scored unless they follow an error or contain wrong keys; the outlier rule used for "
        "other sequences is not applied to them) have a long right tail. A few extreme times dominate a Gaussian likelihood on the time scale; "
        "on the keys/s scale a 300 s sequence becomes 0.02 keys/s, close to the other values. Whether to apply the outlier rule to first sequences "
        "is an exclusion-rule decision left to the author (CLAUDE.md §4); no such variant was run.\n\n" + md(FD, 3, False))
    sec("3c. Three scoring versions: first sequences not scored, scored, and scored with the outlier rule",
        "**Sensitivity analysis decided after seeing the data** (`analysis_plan/01b_first_sequence_outliers.md`). The primary analysis is "
        "`first not scored`. `first scored + rule` applies the same 4-MAD outlier rule used for all other sequences to first sequences. "
        "Because first sequences are systematically slower than the rest of their block, the rule removes far more than the extreme tail:\n\n" +
        md(REM, 3, False) +
        "\n\n**Planned comparison and best model, by version** (ΔBIC(On_RI2_R1 − Hyb_RI2_R1); positive favours offline learning):\n\n" + md(tab3a, 1) +
        "\n\n**Restart terms, by version** (ΔBIC(Hyb_RI2_R0 − Hyb_RI2_R1); positive = restart terms improve BIC):\n\n" + md(tab3b, 1) +
        "\n\n**Stability over all nine variants (exploratory; the plan-01 verdict in section 3 uses its six pre-specified variants):**\n\n" +
        md(STAB9, 1) + "\n\n**Individuals, by version** (time scale):\n\n" + md(IND3, 2, False) +
        "\n\n**Forecast of the first test block after the 300 s rest, by version** (mean error, s; positive = improvement underpredicted; "
        "training-best model and the range over models within ΔBIC ≤ 10 of it):\n\n" + md(RET3, 3))
    sec("4. Restart terms", "ΔBIC(R0 − R1): positive = restart terms (preplanning + warm-up) improve BIC. Time scale.\n\n" + md(RR, 1))
    sec("5. Full BIC table (primary variant)", "BIC minus the best ranked model in each column (0 = best). Old models are listed for continuity.\n\n" +
        md(FR.reset_index(), 1))
    sec("6. Individual fits (time scale)",
        "`frac_offline_favoured`: share of people with ΔBIC(On_RI2_R1 − Hyb_RI2_R1) ≥ 10; `frac_not_favoured`: ≤ −10. "
        "`frac_restart_helps`: ΔBIC(Hyb_RI2_R0 − Hyb_RI2_R1) ≥ 10. `frac_two_timescale_helps`: ΔBIC(Hyb_RI1_R1 − Hyb_RI2_R1) ≥ 10.\n\n" + md(IND, 2, False))
    jt = F[(F.condition == "joint_train_only") & ~F.first_scored.astype(bool) & (F.scale == "time")
           & F.model.str.contains("RI") & ~F.model.str.startswith("M_")]
    JT = jt[["model", "a", "tau_r1", "tau_r2", "phi", "G60", "s"]].sort_values("model").reset_index(drop=True)
    two = jt[jt.model.str.contains("RI2")]
    summary["joint_train_only_max_phi"] = float(two.phi.max())
    summary["joint_train_only_max_tau_r1"] = float(jt.tau_r1.max())
    hyb, off = jt[jt.model.str.startswith("Hyb")], jt[jt.model.str.startswith("Off")]
    summary["joint_train_only_max_G60_hybrid"] = float(hyb.G60.max())
    summary["joint_train_only_max_G60_offline_only"] = float(off.G60.max())
    why = (f"\n\n**Why the terms change nothing here.** Parameters of the training-only joint fits (first sequence not scored). "
           f"The fast RI component recovers almost at once (largest τr1 = {jt.tau_r1.max():.2f} s; lower bound 0.5 s), the slow component is "
           f"switched off in every two-timescale fit (largest φ = {two.phi.max():.3f}), and offline gains in the hybrid models are small "
           f"(largest G60 = {hyb.G60.max():.3f}). The offline-only models have G60 up to {off.G60.max():.3f}, but they fit training worse "
           f"(7a) and still underpredict. So no model carries anything across the 300 s rest that differs from a 10–30 s rest: training "
           f"alone does not contain the information needed to forecast it.\n\n" + md(JT, 3, False))
    sec("7. Retention: the test after the 300 s rest",
        "Error = predicted − observed time per sequence (s), from fits to the training blocks only. **Positive = the model underpredicts the improvement over the rest.**\n\n"
        "**7a. Joint group forecast (2024; the four groups share dynamics), first test block.** Columns are groups; `mean` = mean over the four groups.\n\n" +
        md(RB, 3) + f"\n\nCriterion from the plan: a model removes the underprediction if |mean first-block error| ≤ {RET_TOL} s. Models meeting it: "
        f"{', '.join(removers) if removers else '**none**'}.\n\n**7b. Effect of each term on the mean first-block error (joint forecast)**\n\n" + md(TERM, 3) + why +
        "\n\n**7c. How much the forecast depends on which well-fitting model is used.** For each forecast, the model with the lowest BIC on the "
        "training data, its first-block error, and the range of first-block errors over all models within ΔBIC ≤ 10 of it (both ridge ends included). "
        "`per_group` fits use one group's training data (one break length); `joint` fits share dynamics across the four groups.\n\n" + md(SP, 3) +
        "\n\n**7d. Per-group training-only fits** (one break length, so offline models are shown at both ends of the (G60, s) ridge: `|step`, `|slow`). "
        "Mean over the four groups:\n\n" + md(pg.sort_values("model", key=lambda s: s.str.split("|").str[0].map(order).fillna(99)), 3) +
        "\n\n**7e. Pooled per-person forecasts** (mean over people of each person's first-test-block error; first sequence not scored; "
        "`ΔBIC train` = BIC of the pooled training fit minus the best):\n\n" + md(ppw, 3))
    sec("8. Parameters at bounds: old (κ, τc) vs new (G60, s) coordinates",
        "Share of fits (first sequence not scored, time scale). `no_offline`: G60 (κ) at 0. `shape`: s at 0 or 1, or κ at its upper bound or τc at a bound "
        "(only counted when ≥ 2 break lengths are scored). `no_online`: η < 1e-5. `nuisance`: any of a, τr, ρ, φ, λ at a bound. "
        "`G60_interior_when_shape_bound`: among fits with a shape bound, the share whose G60 is strictly inside its range.\n\n" + md(BD, 2, False))
    sec("9. Size of offline learning", "G = % of the remaining skill gap closed by a rest of 10, 60 or 300 s; ms = G × the median remaining gap at the end of training "
        "(pooled fits only). Point estimates only; intervals come in Task 4. **G60 is the primary estimand** (author decision, 9 Dec 2026); "
        "κ and τc are computed from (G60, s) and shown for reference only. With one trained rest length they are not identified.\n\n"
        + md(SZ.rename(columns={"kappa": "κ (derived)", "tau_c": "τc (derived)"}), 2))
    sec("10. Fit quality", "`frac_agree3`: share of fits where at least 3 restarts reached the best optimum. `frac_tau_order_ok`: τr2 > τr1 in two-timescale fits.\n\n" + md(FQ, 3, False))
    sec("11. New data (plan 01c, parts A and C): Das Exp. 2 replication and OpenNeuro ds006502",
        "Das Exp. 2 (online, 346 people) repeats the Das Exp. 1 analysis exactly; ds006502 (30 people, 36 × 10 s practice / 10 s rest) is an "
        "independent fixed-rest data set. Planned comparison and best model by scoring version:\n\n" + md(tab11, 1) +
        "\n\n**Forecast of the first test block after the 300 s rest (Das)**, by version:\n\n" + md(ret11, 3) +
        "\n\n**Size of offline learning (Hyb_RI2_R1, time scale, %).** G60 is the primary estimand. Where only one rest length was trained, "
        "only G10 is identified and G60 is shown at both ends of the ridge (step, s = 0; slowest, s = 1):\n\n" + md(SZ11, 1, False))
    sec("12. Das Exps 3 and 4 (plan 01c, part B): restart and preplanning",
        "Cued sequences, 10 trials of 10 s practice / 10 s rest; separate pooled fits for each experiment × group (time scale). "
        "Exp. 3 shows the next sequence during the rest (advance information); Exp. 4 shows XXXXX. Primary version for part B: **first scored**.\n\n"
        "**B1 and B3. Restart terms and offline learning, by fit and version.** `restart_*` = ΔBIC(R0 − R1) (positive = restart terms help); "
        "`offline_On_minus_Hyb_RI2_R1` positive = offline learning favoured (in Nonrepeating groups no sequence can be consolidated):\n\n" + md(B1, 1) +
        "\n\n**B2. Preplanning offset π per person (On_RI2_R1, first scored; s; negative = faster first sequence).** Exp. 4 − Exp. 3, "
        "Welch t-test, 95% bootstrap CI (5,000 resamples, seed 11):\n\n" + md(B2, 3) +
        "\n\n**The planned B2 statistic is not informative.** At the first position of a block the preplanning offset π and the warm-up "
        "size ω enter together (P = W = 1), and per person they are nearly collinear:\n\n" + md(PIW, 2) +
        "\n\n**B2, exploratory (added after seeing the collinearity above):** the identified total first-position effect π + ω, and a "
        "model-free measure (per person, median over blocks of log(first sequence / median of the block's later sequences); positive = "
        "first sequence slower). Exp. 4 − Exp. 3, Welch t-test and bootstrap CI as above:\n\n" + md(B2X, 3))
    (RESULTS / "task1_report.md").write_text("\n".join(txt))
    (RESULTS / "task1_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print("\n".join(txt[:5]), "...", flush=True)


if __name__ == "__main__":
    main()
