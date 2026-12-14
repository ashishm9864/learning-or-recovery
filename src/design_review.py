"""Plan 10, B: further simulations of the recommended design (precision, person spread, another kind of consolidation,
no 2 s rests, restart benefits, AR(1)-whitened likelihood, intervals).

    python -m src.design_review --pilot                 # timing
    python -m src.design_review [--parts prec spread]   # run; checkpoints in results/review_ckpt/design/
    python -m src.design_review --summarise             # results/review_power.csv, review_n80.csv, review_design.json

Every study is analysed by group means, with the primary pair (On_RI2_R1 against Hyb_RI2_R1). The threshold is the 95th
percentile of matched null studies, and the standard error of a power includes the error of that threshold.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache

import numpy as np
import pandas as pd
from numba import njit

from . import design3 as D
from . import models as M
from . import simulate2 as S2
from .config import N_JOBS, RESULTS, SEED, SMOKE, save_json

CK = RESULTS / "review_ckpt" / "design"
RAW = RESULTS / "review_raw"
REC, REC5 = "REC", "REC5"
CHUNK = 100 if not SMOKE else 2
BOOT = 2000 if not SMOKE else 50
A_T, TAU_T = 0.1, 30.0                 # practice trace: accrual per sequence, conversion time constant (s)
BENEFIT = (-0.100, 2.0)                # B5: start-of-block benefit (s) and its decay (sequences)
ON, HYB = D.H0, D.H1
ONF, HYBF = M.GModel("online", "RI2", 1, True), M.GModel("hybrid", "RI2", 1, True)
for _m in (ONF, HYBF):
    M._REGISTRY.setdefault(_m.name, _m)


# ---------------------------------------------------------------------------------- designs
@lru_cache(None)
def selected() -> dict:
    return json.loads((RESULTS / "task3_selected.json").read_text())


@lru_cache(None)
def rec_name() -> str:
    return json.loads((RESULTS / "task3_summary.json").read_text())["validation"]["recommended"]


def design(name: str) -> dict:
    if name == REC:
        return selected()[rec_name()]["design"]
    if name == REC5:
        return json.loads((RESULTS / "review_design_5s.json").read_text())["design"]
    if name in selected():
        return selected()[name]["design"]
    r = list(S2.designs(full=True)[name])
    return dict(name=name, family="benchmark2", L=S2.N_SEQ, arms=[dict(lens=[S2.N_SEQ] * (len(r) + 1), rests=r)])


def five_second_design() -> dict:
    """B4: every 2 s rest becomes 5 s, the last blocks go until the session fits, then coordinate exchange without 2 s."""
    f = RESULTS / "review_design_5s.json"
    if f.exists():
        return json.loads(f.read_text())
    d = design(REC)
    base = [5.0 if r == 2.0 else float(r) for r in d["base"]]
    d5 = D._with_base(d, base, "rec5")
    while not D.feasible(d5):
        base = base[:-1]
        d5 = D._with_base(d, base, "rec5")
    start = D.evaluate(d5, fisher=False)
    menu, D.REST_MENU = D.REST_MENU, tuple(r for r in D.REST_MENU if r >= 5.0)
    try:
        ref = D.refine(d5, start, log=lambda s: print(s, flush=True))
    finally:
        D.REST_MENU = menu
    end = D.evaluate(ref, fisher=False)
    best = ref if end["n80_worst"] < start["n80_worst"] else d5
    ref0 = D.evaluate(d, fisher=False)
    out = dict(design=best, n80_fim_worst=min(end["n80_worst"], start["n80_worst"]), n80_fim_before_refinement=start["n80_worst"],
               n80_fim_recommended=ref0["n80_worst"], blocks=len(best["arms"][0]["lens"]), session_min=D.session_s(best) / 60,
               rests=sorted(set(best["arms"][0]["rests"])))
    save_json("review_design_5s.json", out)
    return out


# ---------------------------------------------------------------------------------- consolidation of recent practice (B3)
@njit(cache=True)
def practice_states(brk, eta, kappa, a_t, tau, linear):
    """U (with the gap-closing variant), converted trace C and unconverted trace T, for one series.
    A trace T grows with each sequence; a rest of d s converts the share 1 - exp(-d/tau) of it.
    kappa > 0: the converted trace closes the share kappa x (converted trace) of the gap."""
    n = brk.shape[0]
    out = np.empty((n, 3))
    u, c, t = 1.0, 0.0, 0.0
    for k in range(n):
        if k > 0:
            u *= 1 - eta
            t = t + 1.0 if linear else t + a_t * (1 - t)
        if brk[k] > 0:
            conv = t * (1 - np.exp(-brk[k] / tau))
            u *= 1 - kappa * conv
            c += conv
            t -= conv
        out[k, 0], out[k, 1], out[k, 2] = u, c, t
    return out


T10 = 1 - (1 - A_T) ** S2.N_SEQ                     # trace after the first block of 10 sequences
Q60 = 1 - np.exp(-60.0 / TAU_T)


def pgap_kappa(ms: float, t: S2.Truth) -> float:
    """kappa for which a 60 s rest after a first block of 10 sequences saves ``ms`` on average."""
    A = np.mean([c[1] for c in S2.calibration()["worlds"][t.world]["linear"]])
    return ms / 1000 / (A * S2._u1(M.gmodel(t.model), t.th)) / (T10 * Q60)


def pgap_mean(kappa: float):
    def mean(m, th, lin, brk, pos, factor):
        k = min(kappa * factor, 0.9 / (T10 * Q60))
        X = S2._states(m, th, brk, pos)
        X[:, 1] = practice_states(brk, th["eta"], k, A_T, TAU_T, False)[:, 0]
        return X @ lin, k * T10 * Q60 * lin[1] * S2._u1(m, th) * 1000
    return mean


def benefit_mean(m, th, lin, brk, pos, factor):
    """B5: the null world plus a start-of-block benefit that is the same after every rest."""
    return S2._states(m, th, brk, pos) @ lin + BENEFIT[0] * np.exp(-(pos - 1) / BENEFIT[1]), 0.0


# ---------------------------------------------------------------------------------- one study
def simulate(d: dict, t: S2.Truth, n: int, rng: np.random.Generator, spread: float = 1.0, mean=None) -> tuple[list, dict]:
    K = len(d["arms"])
    data, g, ms = [], [], []
    for k, arm in enumerate(d["arms"]):
        s = D.simulate_arm(t, n // K + (1 if k < n % K else 0), arm, rng, spread, mean)
        data.append(S2.group_data(s))
        g.append(s["g60"])
        ms.append(s["ms"])
    return data, dict(true_G60=float(np.concatenate(g).mean()), true_ms=float(np.concatenate(ms).mean()))


def pair_lr(data, seed: int, on=ON, hyb=HYB, ar: float = 0.0, seeds: dict | None = None) -> tuple[float, dict]:
    f = M.gfit_all([on, hyb], data, "time", seed=seed, ar=ar, extra_seeds=seeds or {}, **S2.FIT)
    return max(0.0, 2 * (f[on.name].nll - f[hyb.name].nll)), f


def analyse(data, seed: int, what: tuple[str, ...]) -> dict:
    lr, f = pair_lr(data, seed)
    out = dict(lr=lr, G60=f[HYB.name].theta["G60"], ms=S2.gain_ms_hat(f[HYB.name], data))
    if "gls" in what:
        on = f[ON.name]
        ar = M.lag1([np.where(s.w > 0, s.y - on.predict(s, j), np.nan) for j, s in enumerate(data)], data)
        lg, g = pair_lr(data, seed, ar=ar, seeds={ON.name: [on.theta], HYB.name: [f[HYB.name].theta]})
        out.update(lr_gls=lg, ms_gls=S2.gain_ms_hat(g[HYB.name], data), ar=ar)
    if "free" in what:
        lf, g = pair_lr(data, seed, ONF, HYBF, seeds={ONF.name: [f[ON.name].theta], HYBF.name: [f[HYB.name].theta]})
        out.update(lr_free=lf, ms_free=S2.gain_ms_hat(g[HYBF.name], data))
    return out


# ---------------------------------------------------------------------------------- units
def units(parts: list[str]) -> list[dict]:
    U = []

    def add(part, dname, fam, ms, N, reps, what=(), kind="std", spread=1.0):
        reps = 2 * CHUNK if SMOKE else reps
        for c in range(0, reps, CHUNK):
            U.append(dict(part=part, dname=dname, family=fam, ms=ms, N=N, what=tuple(what), kind=kind, spread=spread, chunk=c,
                          reps=min(CHUNK, reps - c)))

    Ns = (40, 80, 120, 160) if not SMOKE else (12,)
    if "prec" in parts:
        for N in Ns:
            add("prec", REC, "T2", 0.0, N, 2000, ("gls", "free"))
            add("prec", REC, "T2", 50.0, N, 1000, ("gls", "free"))
            for dn, fam in ((REC, "W"), ("D4", "T2"), ("D1L", "T2")):
                add("prec", dn, fam, 0.0, N, 2000)
                add("prec", dn, fam, 50.0, N, 1000)
        for N in (40, 60, 80) if not SMOKE else (12,):
            add("prec", REC, "T2", 100.0, N, 1000)
        add("prec", REC, "T2", 0.0, 60 if not SMOKE else 16, 2000)
    if "spread" in parts:
        for sp in (0.0, 0.5, 1.5):
            for N in (80, 120, 160, 240) if not SMOKE else Ns:
                add("spread", REC, "T2", 0.0, N, 1000, spread=sp)
                add("spread", REC, "T2", 50.0, N, 500, spread=sp)
    if "practice" in parts:
        for N in (80, 120, 160) if not SMOKE else Ns:
            add("practice", REC, "T2", 50.0, N, 500, kind="pgap")
    if "benefit" in parts:
        for N in (80, 160) if not SMOKE else Ns:
            add("benefit", REC, "T2", 0.0, N, 500, ("free",), kind="benefit")
    if "rest5" in parts:
        for N in (80, 120, 160, 240) if not SMOKE else Ns:
            add("rest5", REC5, "T2", 0.0, N, 1000)
            add("rest5", REC5, "T2", 50.0, N, 500)
    if "profile" in parts:
        for dn in (REC, "D1", "D2", "D4", "D5") if not SMOKE else (REC, "D1"):
            for k in (0.0, 0.15):
                add("profile", dn, "cell", k, 40 if not SMOKE else 12, 200)
    return U


def key(u: dict) -> str:
    return f"{u['part']}_{u['dname']}_{u['family']}_{u['ms']:g}_{u['N']}_{u['kind']}_{u['spread']:g}_{u['chunk']}"


def run_unit(u: dict) -> list[dict]:
    d = design(u["dname"])
    rng = np.random.default_rng([SEED, 11, zlib.crc32(key(u).encode())])
    if u["part"] == "profile":
        t = S2.cell_truth(u["ms"], 30.0, 50.0, "RI2", True)
        mean = None
    elif u["kind"] == "pgap":                  # dynamics of the no-offline world plus consolidation of recent practice
        t = D.truth(u["family"], 0.0)
        mean = pgap_mean(pgap_kappa(u["ms"], t))
    else:
        t, mean = D.truth(u["family"], u["ms"]), benefit_mean if u["kind"] == "benefit" else None
    rows = []
    for r in range(u["reps"]):
        seed = int(rng.integers(2**31))
        data, meta = simulate(d, t, u["N"], rng, u["spread"], mean)
        row = dict(part=u["part"], design=u["dname"], family=u["family"], effect_ms=u["ms"], N=u["N"], kind=u["kind"],
                   spread=u["spread"], rep=u["chunk"] + r, **meta)
        if u["part"] == "profile":
            _, f = pair_lr(data, seed)
            g0 = t.th.get("G60", 0.0)
            pr = S2.profile(data, "RI2", f[HYB.name], [f[ON.name]], seed)
            at = M.gfit(HYB, data, "time", n_starts=2, seed=seed, fixed={"G60": g0}, seeds=[{**f[HYB.name].theta, "G60": g0},
                                                                                            f[ON.name].theta], n_screen=10).nll
            row.update(pr, G60=f[HYB.name].theta["G60"], G60_true=g0, plr_true=max(0.0, 2 * (at - f[HYB.name].nll)))
        else:
            row.update(analyse(data, seed, u["what"]))
        rows.append(row)
    return rows


def _work(u: dict) -> tuple[str, float]:
    t0 = time.time()
    f = CK / f"{key(u)}.pkl"
    if not f.exists():
        f.write_bytes(pickle.dumps(run_unit(u)))
    return key(u), time.time() - t0


PARTS = ("prec", "practice", "benefit", "spread", "rest5", "profile")


def run(parts: list[str], jobs: int, pilot: bool = False) -> None:
    CK.mkdir(parents=True, exist_ok=True)
    if "rest5" in parts:
        r = five_second_design()
        print(f"[design] 5 s design: {r['blocks']} blocks, {r['session_min']:.1f} min, worst-case Fisher N80 {r['n80_fim_worst']:.1f} "
              f"(recommended {r['n80_fim_recommended']:.1f})", flush=True)
    allU = units(parts)
    U = [u for u in allU if not (CK / f"{key(u)}.pkl").exists()]
    cost = lambda u: u["reps"] * (u["N"] + 40) * (1 + 0.8 * len(u["what"])) * (4 if u["part"] == "profile" else 1)
    if pilot:
        rng = np.random.default_rng(0)
        U = [dict(U[i]) for i in rng.choice(len(U), min(2 * jobs, len(U)), replace=False)]
    total, done, t0, cpu = sum(map(cost, U)), 0.0, time.time(), 0.0
    print(f"[design] {len(U)} units on {jobs} workers", flush=True)
    with ProcessPoolExecutor(jobs) as ex:
        futs = {ex.submit(_work, u): u for u in U}
        for k, fut in enumerate(as_completed(futs)):
            name, dt = fut.result()
            cpu += dt
            done += cost(futs[fut])
            el = time.time() - t0
            if pilot or (k + 1) % max(1, len(U) // 60) == 0 or k + 1 == len(U):
                print(f"[{time.strftime('%H:%M:%S')}] design {k + 1}/{len(U)} {name} {dt:.0f}s; elapsed {el / 60:.1f} min; "
                      f"ETA ~{el * (total - done) / done / 60:.1f} min", flush=True)
    if pilot:
        print(f"[design] projected {cpu * sum(map(cost, allU)) / total / 3600:.1f} CPU-h for parts {parts}", flush=True)


# ---------------------------------------------------------------------------------- B3: what any schedule can do
class CurveProblem(D.Problem):
    """The T-criterion for an arbitrary true mean curve: whitened distance to the nearest On_RI2_R1 curve."""

    def __init__(self, d: dict, draw: dict, rho: float, sigma: float, curve) -> None:
        super().__init__(d, draw, rho, sigma)
        self.y = [self.wt * D.whiten(curve(L), L, rho) for L in self.L]


def mixed_designs() -> list[dict]:
    """The recommended schedule of rests with blocks of mixed length (same sequences per session, same four arms)."""
    base = design(REC)
    nb = len(base["arms"][0]["lens"])
    out = [dict(base, label="5 everywhere (recommended)")]
    for lab, pat in (("3 and 7", (3, 7)), ("2 and 8", (2, 8)), ("2, 5 and 8", (2, 5, 8)), ("5 and 15, half the blocks", (5, 15))):
        n = nb if max(pat) < 10 else nb // 2
        arms = []
        for a, arm in enumerate(base["arms"]):
            rng = np.random.default_rng([SEED, 12, a])
            lens = np.resize(pat, n)
            rng.shuffle(lens)
            arms.append(dict(lens=[int(x) for x in lens], rests=list(arm["rests"])[:n - 1]))
        out.append(dict(name=lab, family="mixed", L=0, arms=arms, label=lab))
    return out


def practice_tcriterion() -> list[dict]:
    """Noise-free distance (per person) between a world with consolidation of recent practice and the nearest model without
    offline learning, at the prior centre, relative to the same for gap-closing consolidation in the recommended design."""
    rho, sigma = D._noise()
    c = D.prior_centre()
    t0 = D.truth("T2", 0.0)
    th = {q: t0.th[q] for q in D.H0_PARS}
    lin = np.mean(np.array(S2.calibration()["worlds"][t0.world]["linear"], float), 0)
    lin[3] = 0.0
    gap = D.truth("T2", D.TARGET_MS).th
    kap = pgap_kappa(D.TARGET_MS, t0)
    c_add = D.TARGET_MS / 1000 / (T10 * Q60)
    c_lin = D.TARGET_MS / 1000 / (S2.N_SEQ * Q60)

    def curve(kind):
        def f(L):
            X = S2._states(ON, th, L["brk"], L["pos"])
            if kind == "gap":
                return S2._states(HYB, gap, L["brk"], L["pos"]) @ lin
            P = practice_states(L["brk"], th["eta"], kap if kind == "pgap" else 0.0, A_T, TAU_T, kind == "padd_linear")
            if kind == "pgap":
                X[:, 1] = P[:, 0]
                return X @ lin
            return X @ lin - (c_lin if kind == "padd_linear" else c_add) * P[:, 1]
        return f

    rows = []
    for d in mixed_designs():
        for kind in ("gap", "pgap", "padd", "padd_linear"):
            p = CurveProblem(d, dict(th={**gap}, lin=lin), rho, sigma, curve(kind))
            p.draw = dict(th={**th}, lin=lin)
            lam, _ = p.tcrit(n_random=2 if SMOKE else 12, seed=1)
            rows.append(dict(blocks=d["label"], truth=kind, lam=lam, n80_fisher=D.Z80 / lam, session_min=D.session_s(d) / 60,
                             practice=D.practice(d)))
    _ = c
    return rows


def equivalence_check(n: int = 50) -> float:
    """Largest difference (s) between additive consolidation of recent practice (linear trace) and RI recovery plus learning
    that depends on the amount of practice only, over random schedules. Zero up to rounding: no schedule can separate them."""
    rng = np.random.default_rng(SEED + 12)
    worst = 0.0
    for _ in range(n):
        lens = rng.integers(1, 20, 30)
        brk = M.make_breaks(list(lens), list(np.exp(rng.uniform(0, 6, 29))))
        tau, c = float(np.exp(rng.uniform(0, 6))), 0.05
        P = practice_states(brk, 0.02, 0.0, A_T, tau, True)
        consolidation = -c * P[:, 1]                                     # performance gained by the converted trace
        seqs = np.arange(len(brk), dtype=float)                          # sequences done so far
        recovery = c * P[:, 2] - c * seqs                                # RI with the same build-up and decay + practice-only learning
        worst = max(worst, float(np.abs(consolidation - recovery).max()))
    return worst


def fisher_nulls() -> list[dict]:
    """Which parameters make each design's Fisher information singular (prior centre). ``share``: squared length of the
    parameter's axis inside the null space, 0 = identified, 1 = the data say nothing about it."""
    rho, sigma = D._noise()
    draw = D.prior_centre()
    audit = json.loads((RESULTS / "task3_audit_designs.json").read_text())
    rows = []
    for name, d in [*audit.items(), ("Recommended", design(REC))]:
        J = D.Problem(d.get("design", d), draw, rho, sigma).jacobian()
        nrm = np.linalg.norm(J, axis=0)
        _, sv, Vt = np.linalg.svd(J / np.where(nrm > 0, nrm, 1.0), full_matrices=True)
        sv = np.r_[sv, np.zeros(Vt.shape[0] - len(sv))]
        null = Vt[sv**2 <= D.M_RANK_TOL * sv[0] ** 2]
        lab = list(D.H1_PARS) + [f"{q}_{k + 1}" for k in range(len(d.get("design", d)["arms"])) for q in ("y_inf", "A", "beta", "omega")]
        share = {q: float(v) for q, v in zip(lab, (null**2).sum(0)) if v > 1e-6}
        rows.append(dict(design=name, rank=int(len(lab) - len(null)), n_par=len(lab), n_null=len(null), share=share,
                         zero_columns=[q for q, v in zip(lab, nrm) if v < 1e-9 * nrm.max()]))
    return rows


# ---------------------------------------------------------------------------------- summaries
def n80(N: np.ndarray, p: np.ndarray, target: float = 0.8) -> float:
    """Interpolation in log N at the first crossing of ``target``. inf: not reached; the smallest N run if already above it."""
    if p.max() < target:
        return np.inf
    i = int(np.argmax(p >= target))
    if i == 0:
        return float(N[0])
    x0, x1 = np.log(N[i - 1]), np.log(N[i])
    return float(np.exp(x0 + (target - p[i - 1]) * (x1 - x0) / (p[i] - p[i - 1])))


def power(null: np.ndarray, alt: np.ndarray, rng: np.random.Generator) -> dict:
    """Calibrated power; the SE and interval come from resampling the null (threshold) and the alternative studies."""
    thr = np.quantile(null, 0.95)
    b = np.array([(rng.choice(alt, alt.size) > np.quantile(rng.choice(null, null.size), 0.95)).mean() for _ in range(BOOT)])
    return dict(thr=float(thr), power=float((alt > thr).mean()), se=float(b.std()), lo=float(np.quantile(b, 0.025)),
                hi=float(np.quantile(b, 0.975)), n_null=len(null), n_alt=len(alt), _b=b)


def load(parts=PARTS) -> pd.DataFrame:
    rows = [r for u in units(list(parts)) if (f := CK / f"{key(u)}.pkl").exists() for r in pickle.loads(f.read_bytes())]
    return pd.DataFrame(rows)


def summarise() -> dict:
    R = load()
    RAW.mkdir(parents=True, exist_ok=True)
    R.to_csv(RAW / "design_review.csv.gz", index=False)
    rng = np.random.default_rng([SEED, 13])
    S = R[R.part != "profile"]
    P, boots = [], {}
    null_of = {"prec": "prec", "spread": "spread", "rest5": "rest5", "practice": "prec", "benefit": "prec"}
    for (part, dn, fam, kind, sp, e, N), g in S.groupby(["part", "design", "family", "kind", "spread", "effect_ms", "N"]):
        if e == 0 and kind == "std":
            continue
        z = S[(S.part == null_of[part]) & (S.design == dn) & (S.family == fam) & (S.kind == "std")
              & (S.spread == sp) & (S.effect_ms == 0) & (S.N == N)]
        for ana, col in (("standard", "lr"), ("whitened", "lr_gls"), ("free start", "lr_free")):
            if col not in g or g[col].isna().all() or not len(z) or z[col].isna().all():
                continue
            r = power(z[col].dropna().to_numpy(), g[col].dropna().to_numpy(), rng)
            boots[(part, dn, fam, kind, sp, e, ana, N)] = r.pop("_b")
            m = {"standard": "ms", "whitened": "ms_gls", "free start": "ms_free"}[ana]
            P.append(dict(part=part, design=dn, family=fam, kind=kind, spread=sp, effect_ms=e, analysis=ana, N=N, **r,
                          true_ms=float(g.true_ms.mean()), est_ms_median=float(g[m].median()), est_ms_mean=float(g[m].mean()),
                          est_ms_q05=float(g[m].quantile(0.05)), est_ms_q95=float(g[m].quantile(0.95)),
                          cover_bias=float((g[m] - g.true_ms).median())))
    P = pd.DataFrame(P)
    P.to_csv(RESULTS / "review_power.csv", index=False)
    rows = []
    for k, g in P[P.kind != "benefit"].groupby(["part", "design", "family", "kind", "spread", "effect_ms", "analysis"]):
        g = g.sort_values("N")
        N = g.N.to_numpy(float)
        B = np.array([boots[(*k, n)] for n in g.N])
        b = np.array([n80(N, B[:, j]) for j in range(B.shape[1])])
        rows.append(dict(zip(("part", "design", "family", "kind", "spread", "effect_ms", "analysis"), k), n80=n80(N, g.power.to_numpy()),
                         lo=float(np.quantile(b, 0.025, method="nearest")), hi=float(np.quantile(b, 0.975, method="nearest")),
                         n_min=int(N.min()), n_max=int(N.max())))
    T = pd.DataFrame(rows)
    T.to_csv(RESULTS / "review_n80.csv", index=False)
    out = dict(equivalence_max_difference_s=equivalence_check(), practice_tcriterion=practice_tcriterion(), fisher=fisher_nulls())
    F = R[R.part == "profile"]
    if len(F):
        prof = []
        for (dn, k), g in F.groupby(["design", "effect_ms"]):
            g0 = float(g.G60_true.iloc[0])
            x = g.plr_true.to_numpy()
            prof.append(dict(design=dn, true_G60=g0, n=len(g), coverage_at_3_84=float((x < 3.84).mean()),
                             cutoff_95=float(np.quantile(x, 0.95)), bounded_above=float((g.ci_hi < 0.95).mean()),
                             median_upper=float(g.ci_hi.median())))
        out["profiles"] = prof
        cols = [c for c in F.columns if c.startswith("plr_") and c != "plr_true"]
        pd.DataFrame([dict(design=dn, true_G60=float(g.G60_true.iloc[0]), G60=float(c[4:]), median=float(g[c].median()),
                           q25=float(g[c].quantile(0.25)), q75=float(g[c].quantile(0.75)))
                      for (dn, k), g in F.groupby(["design", "effect_ms"]) for c in cols]).to_csv(RESULTS / "review_profiles.csv", index=False)
    save_json("review_design.json", out)
    return out


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=list(PARTS))
    ap.add_argument("--jobs", type=int, default=N_JOBS)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args(argv)
    if not a.summarise:
        run(a.parts, a.jobs, a.pilot)
    if not a.pilot:
        print(json.dumps(summarise(), indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
