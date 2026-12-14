"""Latent-state models of motor sequence learning, their likelihoods and simulators.

Model
-----
Sequences are indexed by k. Latent skill S_k in [0, 1] and reactive inhibition I_k >= 0
start at S_0 = I_0 = 0 and evolve as

    practice:  S <- S + eta (1 - S)                  I <- I + a (1 - I)
    break D:   S <- S + kappa (1 - S)(1 - e^{-D/tau_c})   I <- I e^{-D/tau_r}

    y_k = y_inf + (y_0 - y_inf)(1 - S_k) + beta I_k + eps_k,  eps_k ~ N(0, sigma^2)

y_k is emitted from the state *before* the practice update of sequence k.

Parameterisation and scale symmetry
-----------------------------------
With linear accrual (I <- I + a) the predictions depend on a*beta only, so a and beta are
exactly collinear; that variant fixes a = 1 and beta is the slowing in s per sequence.
With saturating accrual the normalisation I in [0, 1] breaks the symmetry: beta is the
asymptotic cost of inhibition (y units) and a is the per-sequence approach rate. The
symmetry returns as an approximation when a * (block length) << 1, so a lower bound on a is
imposed and the product a*beta (initial slowing per sequence) is reported beside them.

Estimation
----------
Given the dynamic parameters, y is linear in (y_inf, A = y_0 - y_inf, beta). These are
solved exactly under A >= 0, beta >= 0 (and y_inf >= 0 for times), i.e. variable
projection, and only the dynamic parameters are searched, with exact gradients from the
forward sensitivities. sigma is profiled out.
"""
from __future__ import annotations

from functools import cached_property
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
from scipy.optimize import minimize

from .config import COUNTS

try:
    from numba import njit
except ImportError:  # pragma: no cover - numba is optional, results are identical
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

# Order of the nonlinear ("dynamic") parameters used by every kernel.
DYN = ("eta", "kappa", "a", "tau_r", "tau_c")
# The lower limit of eta is small enough that "no online learning" is nested in M_Full.
BOUNDS: dict[str, tuple[float, float]] = {
    "eta": (1e-9, 0.5), "kappa": (0.0, 0.999), "a": (1e-3, 0.95),
    "tau_r": (0.5, 1000.0), "tau_c": (0.5, 2000.0), "alpha": (1e-3, 5.0),
}
LOG_SCALED = {"eta", "a", "tau_r", "tau_c", "alpha"}
#: Ranges from which random restarts are drawn (narrower than the bounds).
START = {
    "eta": (1e-3, 0.2), "kappa": (0.0, 0.6), "a": (5e-3, 0.6),
    "tau_r": (2.0, 200.0), "tau_c": (1.0, 400.0), "alpha": (0.02, 2.0),
}


# --------------------------------------------------------------------------------------
# Schedules and observations
# --------------------------------------------------------------------------------------
def make_breaks(n_seq: Sequence[int], rests: Sequence[float]) -> np.ndarray:
    """Rest (s) immediately before each sequence; 0 inside a block.

    ``rests`` has one entry per gap between blocks (len(n_seq) - 1). The rests around a
    block with no completed sequence are summed.
    """
    n_seq, rests = np.asarray(n_seq, int), np.asarray(rests, float)
    if len(rests) != len(n_seq) - 1:
        raise ValueError("need exactly one rest per gap between blocks")
    brk, pending, started = [], 0.0, False
    for b, n in enumerate(n_seq):
        if b > 0 and started:
            pending += rests[b - 1]
        if n > 0:
            brk += [pending] + [0.0] * (n - 1)
            pending, started = 0.0, True
    return np.asarray(brk, float)


@dataclass
class Data:
    """One sequence-level series. ``w`` = 0 drops an observation but not its practice."""
    brk: np.ndarray
    y: np.ndarray
    w: np.ndarray | None = None
    block: np.ndarray | None = None
    label: str = ""
    pos: np.ndarray | None = None   # position within the block (1 = first sequence)

    def __post_init__(self) -> None:
        self.brk = np.ascontiguousarray(self.brk, float)
        y = np.array(self.y, float)
        w = np.ones(len(y)) if self.w is None else np.array(self.w, float)
        w[~np.isfinite(y)] = 0.0
        self.y, self.w = np.where(np.isfinite(y), y, 0.0), w
        if self.block is None:
            self.block = np.cumsum(self.brk > 0)
        if self.pos is None:
            new = np.r_[True, self.block[1:] != self.block[:-1]] if len(self.block) else np.zeros(0, bool)
            start = np.maximum.accumulate(np.where(new, np.arange(len(new)), 0))
            self.pos = np.arange(len(new)) - start + 1
        self.pos = np.ascontiguousarray(self.pos, float)
        if not len(self.brk) == len(self.y) == len(self.w) == len(self.block) == len(self.pos):
            raise ValueError("brk, y, w, block and pos must have equal length")

    @property
    def n(self) -> int:
        return int((self.w > 0).sum())

    def masked(self, keep: np.ndarray) -> "Data":
        """Copy in which only observations with keep=True enter the likelihood."""
        return Data(self.brk, self.y, np.where(keep, self.w, 0.0), self.block, self.label, self.pos)


def break_lengths(data: Iterable[Data]) -> set[float]:
    """Distinct break durations that precede at least one observation in the likelihood."""
    out: set[float] = set()
    for d in data:
        seen = np.flatnonzero(d.w > 0)
        if len(seen):
            b = d.brk[: seen[-1] + 1]
            out |= set(np.round(b[b > 0], 6).tolist())
    return out


# --------------------------------------------------------------------------------------
# Model definitions
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Model:
    """``free``: searched parameters. Absent dynamic parameters are switched off."""
    name: str
    free: tuple[str, ...]
    has_ri: bool = False
    instant: bool = False     # offline step independent of break duration
    linear_ri: bool = False   # unbounded accrual I <- I + 1
    descriptive: bool = False  # power law in k, no latent states

    @property
    def n_params(self) -> int:
        """Free parameters including y_inf, y_0, beta (if RI) and sigma."""
        return len(self.free) + 3 + int(self.has_ri)


M_FULL = Model("M_Full", ("eta", "kappa", "a", "tau_r", "tau_c"), has_ri=True)
M_ONLINE_RI = Model("M_OnlineRI", ("eta", "a", "tau_r"), has_ri=True)
M_OFFLINE_ONLY = Model("M_OfflineOnly", ("kappa", "tau_c"))
M_OFFLINE_RI = Model("M_OfflineWithRI", ("kappa", "a", "tau_r", "tau_c"), has_ri=True)
M_DESCRIPTIVE = Model("M_Descriptive", ("alpha",), descriptive=True)
MODELS = {m.name: m for m in
          (M_FULL, M_ONLINE_RI, M_OFFLINE_ONLY, M_OFFLINE_RI, M_DESCRIPTIVE)}

# Reduced / sensitivity variants
M_FULL_INST = Model("M_FullInst", ("eta", "kappa", "a", "tau_r"), True, instant=True)
M_OFFLINE_INST = Model("M_OfflineOnlyInst", ("kappa",), instant=True)
M_OFFLINE_RI_INST = Model("M_OfflineWithRIInst", ("kappa", "a", "tau_r"), True, instant=True)
M_FULL_LIN = Model("M_FullLinRI", ("eta", "kappa", "tau_r", "tau_c"), True, linear_ri=True)
M_ONLINE_LIN = Model("M_OnlineLinRI", ("eta", "tau_r"), True, linear_ri=True)
M_OFFLINE_RI_LIN = Model("M_OfflineWithLinRI", ("kappa", "tau_r", "tau_c"), True, linear_ri=True)
M_EXPONENTIAL = Model("M_DescriptiveExp", ("eta",))
VARIANTS = {m.name: m for m in
            (M_FULL_INST, M_OFFLINE_INST, M_OFFLINE_RI_INST, M_FULL_LIN, M_ONLINE_LIN,
             M_OFFLINE_RI_LIN, M_EXPONENTIAL)}
ALL_MODELS = {**MODELS, **VARIANTS}
#: Models nested in each model; their optima seed the larger model's search.
NESTED = {
    "M_Full": ("M_OnlineRI", "M_OfflineWithRI", "M_OfflineOnly"),
    "M_FullInst": ("M_OnlineRI", "M_OfflineWithRIInst"),
    "M_FullLinRI": ("M_OnlineLinRI", "M_OfflineWithLinRI"),
    "M_OfflineWithRI": ("M_OfflineOnly",),
}


# --------------------------------------------------------------------------------------
# Kernels
# --------------------------------------------------------------------------------------
@njit(cache=True)
def _states(brk, eta, kappa, a, tau_r, tau_c, instant, linear):
    """U = 1 - S, I and their derivatives.

    Columns: U, I, dU/deta, dU/dkappa, dU/dtau_c, dI/da, dI/dtau_r
    """
    n = brk.shape[0]
    out = np.empty((n, 7))
    u, i, ue, uk, uc, ia, ir = 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    for k in range(n):
        if k > 0:
            ue, uk, uc = (1 - eta) * ue - u, (1 - eta) * uk, (1 - eta) * uc
            u = (1 - eta) * u
            if linear:
                ia, i = ia + 1.0, i + a
            else:
                ia, ir = (1 - a) * ia + (1 - i), (1 - a) * ir
                i = i + a * (1 - i)
        d = brk[k]
        if d > 0:
            if instant:
                g, dgk, dgc = 1 - kappa, -1.0, 0.0
            else:
                e = np.exp(-d / tau_c)
                g, dgk, dgc = 1 - kappa * (1 - e), -(1 - e), kappa * e * d / tau_c**2
            ue, uk, uc = g * ue, g * uk + dgk * u, g * uc + dgc * u
            u = g * u
            r = np.exp(-d / tau_r)
            ia, ir = r * ia, r * ir + i * r * d / tau_r**2
            i = r * i
        out[k, 0], out[k, 1], out[k, 2], out[k, 3] = u, i, ue, uk
        out[k, 4], out[k, 5], out[k, 6] = uc, ia, ir
    return out


@njit(cache=True)
def _solve_sub(G, h, idx, m):
    """Solve the m x m normal equations for columns idx; returns (ok, coefficients)."""
    c = np.zeros(3)
    if m == 1:
        i = idx[0]
        if G[i, i] <= 1e-14:
            return False, c
        c[i] = h[i] / G[i, i]
        return True, c
    M, v = np.empty((m, m)), np.empty(m)
    for p in range(m):
        if G[idx[p], idx[p]] <= 1e-14:
            return False, c
    for p in range(m):          # symmetric diagonal scaling, then Cholesky
        sp = np.sqrt(G[idx[p], idx[p]])
        v[p] = h[idx[p]] / sp
        for q in range(m):
            M[p, q] = G[idx[p], idx[q]] / (sp * np.sqrt(G[idx[q], idx[q]]))
    L = np.zeros((m, m))
    for p in range(m):
        for q in range(p + 1):
            s = M[p, q]
            for r in range(q):
                s -= L[p, r] * L[q, r]
            if p == q:
                if s <= 1e-11:
                    return False, c
                L[p, p] = np.sqrt(s)
            else:
                L[p, q] = s / L[q, q]
    for p in range(m):
        for r in range(p):
            v[p] -= L[p, r] * v[r]
        v[p] /= L[p, p]
    for p in range(m - 1, -1, -1):
        for r in range(p + 1, m):
            v[p] -= L[r, p] * v[r]
        v[p] /= L[p, p]
    for p in range(m):
        c[idx[p]] = v[p] / np.sqrt(G[idx[p], idx[p]])
    return True, c


@njit(cache=True)
def _linear_fit(U, I, y, w, sign, has_ri, free_intercept):
    """Exact constrained weighted least squares for (y_inf, A, beta).

    The sign-constrained problem is solved by enumerating the active sets (<= 8).
    """
    G, h, yy = np.zeros((3, 3)), np.zeros(3), 0.0
    for k in range(y.shape[0]):
        if w[k] > 0:
            x = (1.0, sign * U[k], sign * I[k] if has_ri else 0.0)
            for p in range(3):
                h[p] += w[k] * x[p] * y[k]
                for q in range(3):
                    G[p, q] += w[k] * x[p] * x[q]
            yy += w[k] * y[k] ** 2
    best, cbest = yy, np.zeros(3)
    idx = np.empty(3, np.int64)
    for s in range(1, 8):
        m = 0
        for p in range(3):
            if (s >> p) & 1:
                idx[m] = p
                m += 1
        ok, c = _solve_sub(G, h, idx, m)
        if not ok or c[1] < 0 or c[2] < 0 or (c[0] < 0 and not free_intercept):
            continue
        rss = yy
        for p in range(3):
            rss -= c[p] * h[p]
        if rss < best:
            best, cbest = rss, c
    return cbest


@njit(cache=True)
def _rss_grad(brk, y, w, p, kind, sign, has_ri, free_intercept, instant, linear):
    """Concentrated weighted RSS, its gradient wrt DYN (or alpha) and (y_inf, A, beta).

    By the envelope theorem the gradient needs only the partial derivatives of the
    prediction at the optimal linear coefficients.
    """
    n, g = y.shape[0], np.zeros(5)
    if kind == 1:
        U, dU, I = np.empty(n), np.empty(n), np.zeros(n)
        for k in range(n):
            U[k] = (k + 1.0) ** (-p[0])
            dU[k] = -np.log(k + 1.0) * U[k]
        c = _linear_fit(U, I, y, w, sign, False, free_intercept)
        rss = 0.0
        for k in range(n):
            if w[k] > 0:
                r = y[k] - c[0] - sign * c[1] * U[k]
                rss += w[k] * r * r
                g[0] -= 2 * w[k] * r * sign * c[1] * dU[k]
        return rss, g, c
    st = _states(brk, p[0], p[1], p[2], p[3], p[4], instant, linear)
    c = _linear_fit(st[:, 0], st[:, 1], y, w, sign, has_ri, free_intercept)
    rss = 0.0
    for k in range(n):
        if w[k] > 0:
            r = y[k] - c[0] - sign * (c[1] * st[k, 0] + c[2] * st[k, 1])
            rss += w[k] * r * r
            f = -2 * w[k] * r * sign
            g[0] += f * c[1] * st[k, 2]
            g[1] += f * c[1] * st[k, 3]
            g[4] += f * c[1] * st[k, 4]
            g[2] += f * c[2] * st[k, 5]
            g[3] += f * c[2] * st[k, 6]
    return rss, g, c


# --------------------------------------------------------------------------------------
# Forward simulation
# --------------------------------------------------------------------------------------
def _dyn_vector(model: Model, theta: dict[str, float]) -> np.ndarray:
    if model.descriptive:
        return np.array([theta["alpha"], 0, 0, 1, 1], float)
    off = {"eta": 0.0, "kappa": 0.0, "a": 1.0 if model.linear_ri else 0.0,
           "tau_r": 1.0, "tau_c": 1.0}
    return np.array([theta[k] if k in model.free else off[k] for k in DYN], float)


def latent_states(model: Model, theta: dict[str, float], brk: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Skill S_k and reactive inhibition I_k for a schedule."""
    p = _dyn_vector(model, theta)
    st = _states(np.ascontiguousarray(brk, float), *p, model.instant, model.linear_ri)
    return 1.0 - st[:, 0], st[:, 1]


def predict(model: Model, theta: dict[str, float], brk: np.ndarray, scale: str = "time"
            ) -> np.ndarray:
    """Noise-free prediction. ``scale``: 'time' (s), 'logtime' (ln s) or 'rate' (kps).

    For 'rate' the learning and inhibition terms change sign (y_0 < y_inf).
    """
    beta = theta.get("beta", 0.0) if model.has_ri else 0.0
    sign = -1.0 if scale == "rate" else 1.0
    if model.descriptive:
        u, i = (np.arange(len(brk)) + 1.0) ** (-theta["alpha"]), 0.0
    else:
        s, i = latent_states(model, theta, brk)
        u = 1.0 - s
    return theta["y_inf"] + (theta["y_0"] - theta["y_inf"]) * u + sign * beta * i


def simulate(model: Model, theta: dict[str, float], brk: np.ndarray, sigma: float,
             rng: np.random.Generator, scale: str = "time") -> np.ndarray:
    """Prediction plus iid Gaussian noise."""
    return predict(model, theta, brk, scale) + rng.normal(0.0, sigma, len(brk))


# --------------------------------------------------------------------------------------
# Fitting
# --------------------------------------------------------------------------------------
@dataclass
class Fit:
    model: str
    theta: dict[str, float]        # dynamic parameters, plus linear ones if one series
    linear: list[tuple[float, float, float]]  # (y_inf, A, beta) per series
    sigma: float
    nll: float
    n: int
    k: int
    start_nlls: np.ndarray = field(repr=False)
    scale: str = "time"

    @property
    def aic(self) -> float:
        return 2 * self.nll + 2 * self.k

    @property
    def bic(self) -> float:
        return 2 * self.nll + self.k * np.log(self.n)

    @property
    def n_agree(self) -> int:
        """Restarts whose NLL is within 1e-3 of the best."""
        return int((self.start_nlls <= self.nll + 1e-3).sum())

    def series_theta(self, j: int = 0) -> dict[str, float]:
        c, s = self.linear[j], (-1.0 if self.scale == "rate" else 1.0)
        return {**self.theta, "y_inf": c[0], "y_0": c[0] + s * c[1], "beta": c[2]}

    def predict(self, brk: np.ndarray, j: int = 0) -> np.ndarray:
        return predict(ALL_MODELS[self.model], self.series_theta(j), brk, self.scale)


def _to_x(name: str, v: float) -> float:
    return float(np.log(v)) if name in LOG_SCALED else float(v)


def _from_x(name: str, x: float) -> float:
    return float(np.exp(x)) if name in LOG_SCALED else float(x)


class Objective:
    """Concentrated Gaussian NLL over the free dynamic parameters.

    Several series may be supplied: they share dynamics and sigma and have their own
    (y_inf, y_0, beta). ``fixed`` pins dynamic parameters (used for profiles).
    """

    def __init__(self, model: Model, data: Iterable[Data], scale: str = "time",
                 fixed: dict[str, float] | None = None) -> None:
        self.model, self.data, self.scale = model, list(data), scale
        self.fixed = {k: v for k, v in (fixed or {}).items() if k in model.free}
        self.names = [p for p in model.free if p not in self.fixed]
        self.sign = -1.0 if scale == "rate" else 1.0
        self.free_int = scale == "logtime"
        self.n = sum(d.n for d in self.data)
        # With unequal weights, weights are precision multipliers: Var = sigma^2 / w.
        self.logw = sum(float(np.log(d.w[d.w > 0]).sum()) for d in self.data)
        self.bounds = [tuple(_to_x(p, b) for b in BOUNDS[p]) for p in self.names]
        self.order = ("alpha",) if model.descriptive else DYN
        # With one distinct break length, (kappa, tau_c) enter only through
        # kappa(1 - e^{-D/tau_c}): the pair is one dimension, and AIC/BIC count it once.
        self.redundant = int({"kappa", "tau_c"} <= set(self.names)
                             and len(break_lengths(self.data)) == 1)
        tss = sum(float((d.w * d.y**2).sum()) for d in self.data)
        self.floor = max(1e-26 * tss, 1e-300)

    def theta(self, x: np.ndarray) -> dict[str, float]:
        return {**self.fixed, **{p: _from_x(p, v) for p, v in zip(self.names, x)}}

    def rss(self, x: np.ndarray) -> tuple[float, np.ndarray, list]:
        th = self.theta(x)
        p = _dyn_vector(self.model, th)
        rss, g, lin = 0.0, np.zeros(5), []
        for d in self.data:
            r, gi, c = _rss_grad(d.brk, d.y, d.w, p, int(self.model.descriptive), self.sign,
                                 self.model.has_ri, self.free_int, self.model.instant,
                                 self.model.linear_ri)
            rss, g = rss + r, g + gi
            lin.append(tuple(float(v) for v in c))
        gx = np.array([g[self.order.index(p_)] * (th[p_] if p_ in LOG_SCALED else 1.0)
                       for p_ in self.names])
        return max(rss, self.floor), gx, lin

    def __call__(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        rss, g, _ = self.rss(np.asarray(x))
        nll = 0.5 * self.n * (np.log(2 * np.pi * rss / self.n) + 1) - 0.5 * self.logw
        return nll, 0.5 * self.n * g / rss


def fit(model: Model, data: Data | Iterable[Data], scale: str = "time", n_starts: int = 12,
        seed: int = 0, fixed: dict[str, float] | None = None,
        seeds: Iterable[dict[str, float]] = (), n_screen: int = 200) -> Fit:
    """Multi-start maximum likelihood.

    ``n_screen`` random points are evaluated; half of the local searches start from the best
    of them and half from unscreened random points, plus any supplied ``seeds`` (e.g. optima
    of nested models). Every local search is L-BFGS-B with exact gradients.
    """
    obj = Objective(model, [data] if isinstance(data, Data) else data, scale, fixed)
    n_starts, n_screen = min(n_starts, COUNTS["max_starts"]), min(n_screen, COUNTS["max_screen"])
    if obj.n <= model.n_params:
        raise ValueError(f"{model.name}: {obj.n} observations for {model.n_params} parameters")
    rng = np.random.default_rng(seed)
    if not obj.names:
        f, _ = obj(np.empty(0))
        xs, fs = [np.empty(0)], [f]
    else:
        lo = np.array([_to_x(p, START[p][0]) for p in obj.names])
        hi = np.array([_to_x(p, START[p][1]) for p in obj.names])
        pool = lo + (hi - lo) * rng.random((max(n_screen, n_starts), len(lo)))
        half = n_starts // 2
        vals = np.array([obj(x)[0] for x in pool[half:]])
        starts = list(pool[:half]) + list(pool[half:][np.argsort(vals)[: n_starts - half]])
        blo, bhi = np.array(obj.bounds).T
        for s in seeds:
            th = {"eta": BOUNDS["eta"][0], "kappa": 0.0, "a": 0.1, "tau_r": 20.0, "tau_c": 20.0, **s}
            starts.append(np.clip([_to_x(p, th[p]) for p in obj.names], blo, bhi))
        xs, fs = [], []
        for x0 in starts:
            r = minimize(obj, x0, jac=True, method="L-BFGS-B", bounds=obj.bounds,
                         options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-7})
            xs.append(r.x)
            fs.append(float(r.fun))
    b = int(np.argmin(fs))
    rss, _, lin = obj.rss(xs[b])
    th = {k: float(v) for k, v in obj.theta(xs[b]).items()}
    s = -1.0 if scale == "rate" else 1.0
    if len(lin) == 1:
        th.update(y_inf=lin[0][0], y_0=lin[0][0] + s * lin[0][1])
        if model.has_ri:
            th["beta"] = lin[0][2]
    k = len(obj.names) + 1 + len(lin) * (2 + int(model.has_ri)) - obj.redundant
    return Fit(model.name, th, lin, float(np.sqrt(rss / obj.n)), fs[b], obj.n, k,
               np.array(fs), scale)


def fit_all(models: Iterable[Model], data, scale: str = "time", n_starts: int = 12,
            seed: int = 0, retry: bool = False, **kw) -> dict[str, Fit]:
    """Fit several models, smallest first, seeding each from its nested sub-models.

    ``retry`` repeats a fit with 5x the restarts if fewer than 3 reached the best optimum.
    """
    out: dict[str, Fit] = {}
    for m in sorted(models, key=lambda m: m.n_params):
        sd = [out[q].theta for q in NESTED.get(m.name, ()) if q in out]
        f = fit(m, data, scale, n_starts, seed, seeds=sd, **kw)
        if retry and f.n_agree < 3:
            f = fit(m, data, scale, 5 * n_starts, seed + 1, seeds=[*sd, f.theta], **{**kw, "n_screen": 1000})
        out[m.name] = f
    return out


# --------------------------------------------------------------------------------------
# Descriptive measure
# --------------------------------------------------------------------------------------
def micro_gains(y: np.ndarray, brk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Micro-offline and micro-online gains in y units (positive = faster).

    offline_b = y[last of block b] - y[first of block b+1]; online_b = first - last.
    """
    first = np.flatnonzero(np.r_[True, brk[1:] > 0])
    last = np.r_[first[1:] - 1, len(y) - 1]
    return y[last[:-1]] - y[first[1:]], y[first] - y[last]


# ======================================================================================
# Task 1: general model family (restart terms, G60 parameterisation, two-timescale RI)
# ======================================================================================
"""
y_k = y_inf + A U_k + beta I_k + pi P_k + omega W_k + eps_k   (time scale; on the rate scale
the U, I and W columns change sign). P_k = 1 for the first kp sequences of every block,
W_k = exp(-(j_k - 1)/lam) at position j_k. I = (1 - phi) I1 + phi I2, two copies of the RI
recursion with recovery times tau_r1 and tau_r2 = rho tau_r1 (rho >= 1.5). Offline learning
is searched as G60 = kappa (1 - e^{-60/tau_c}) and a shape s in [0, 1] that places log tau_c
between 0.5 s and the largest tau_c allowed by kappa <= 0.999 (at most 2000 s).
"""
#: Natural (kernel) parameters, in kernel order.
NAT = ("eta", "kappa", "tau_c", "a", "tau_r1", "tau_r2", "phi", "lam", "alpha")
#: Searched parameters, in search order.
GPARS = ("eta", "G60", "s", "a", "tau_r", "rho", "phi", "lam", "alpha")
GBOUNDS = {"eta": (1e-9, 0.5), "G60": (0.0, 0.998), "s": (0.0, 1.0), "a": (1e-3, 0.95),
           "tau_r": (0.5, 1000.0), "rho": (1.5, 1000.0), "phi": (0.0, 1.0), "lam": (0.2, 30.0),
           "alpha": (1e-3, 5.0)}
GLOG = {"eta", "a", "tau_r", "rho", "lam", "alpha"}
GSTART = {"eta": (1e-3, 0.2), "G60": (0.0, 0.6), "s": (0.0, 1.0), "a": (5e-3, 0.6),
          "tau_r": (2.0, 200.0), "rho": (2.0, 100.0), "phi": (0.05, 0.95), "lam": (0.5, 5.0),
          "alpha": (0.02, 2.0)}
#: Values that switch a term off (or a neutral start for parameters with no "off" value).
GDEFAULT = {"eta": 1e-9, "G60": 0.0, "s": 0.5, "a": 0.1, "tau_r": 20.0, "rho": 10.0,
            "phi": 0.0, "lam": 1.0, "alpha": 0.5}
TAU_C_MIN, TAU_C_CAP, KAPPA_MAX, G_REF = 0.5, 2000.0, 0.999, 60.0
LIN = ("y_inf", "A", "beta", "pi", "omega")
RI_CODE = {"none": 0, "RI1": 1, "RI2": 1, "RI1lin": 2, "RI2lin": 2}


@dataclass(frozen=True)
class GModel:
    """learn: online | offline | hybrid | power; ri: none | RI1 | RI2 | RI1lin | RI2lin;
    kp: 0 = no restart terms, otherwise preplanning on the first kp sequences + warm-up.
    free_start: the start-of-block term omega may have either sign (a cost or a benefit; plan 10, A3).
    free_ri: the RI term beta may have either sign (a slowing or a speeding-up within blocks; plan 11, A)."""
    learn: str
    ri: str
    kp: int = 0
    free_start: bool = False
    free_ri: bool = False

    @property
    def name(self) -> str:
        r = f"R{self.kp}" + ("f" if self.free_start else "") + ("s" if self.free_ri else "")
        if self.learn == "power":
            return f"Pow_{r}"
        if self.learn == "online" and self.ri == "none":
            return f"Exp_{r}"
        return f"{dict(online='On', offline='Off', hybrid='Hyb')[self.learn]}_{self.ri}_{r}"

    @property
    def has_ri(self) -> bool:
        return self.ri != "none"

    @property
    def two(self) -> bool:
        return self.ri.startswith("RI2")

    @property
    def offline(self) -> bool:
        return self.learn in ("offline", "hybrid")

    @cached_property
    def free(self) -> tuple[str, ...]:
        f = []
        if self.learn in ("online", "hybrid"):
            f.append("eta")
        if self.offline:
            f += ["G60", "s"]
        if self.ri in ("RI1", "RI2"):
            f.append("a")
        if self.has_ri:
            f.append("tau_r")
        if self.two:
            f += ["rho", "phi"]
        if self.kp:
            f.append("lam")
        if self.learn == "power":
            f.append("alpha")
        return tuple(f)


def _family() -> dict[str, GModel]:
    out = [GModel(l, r, k) for l in ("online", "offline", "hybrid") for r in ("RI1", "RI2") for k in (0, 1)]
    out += [GModel("power", "none", k) for k in (0, 1)] + [GModel("online", "none", k) for k in (0, 1)]
    out += [GModel(l, r, 1) for r in ("RI1lin", "RI2lin") for l in ("online", "hybrid")]
    out += [GModel(l, "RI2", 2) for l in ("online", "hybrid")]
    return {m.name: m for m in out}


GFAMILY = _family()
#: The 12 models of the main family.
MAIN12 = tuple(GModel(l, r, k).name for l in ("online", "offline", "hybrid") for r in ("RI1", "RI2") for k in (0, 1))
#: Old models and their equivalents in the new family (same likelihood, other coordinates).
OLD_EQUIV = {"M_Full": "Hyb_RI1_R0", "M_OnlineRI": "On_RI1_R0", "M_OfflineWithRI": "Off_RI1_R0",
             "M_Descriptive": "Pow_R0", "M_DescriptiveExp": "Exp_R0"}


def offline_coords(G60: float, s: float) -> tuple[float, float, np.ndarray]:
    """kappa, tau_c and the Jacobian d(kappa, tau_c)/d(G60, s)."""
    L0, Lcap = np.log(TAU_C_MIN), np.log(TAU_C_CAP)
    Lmax, dL, G60 = Lcap, 0.0, max(float(G60), 0.0)
    z = 1.0 - G60 / KAPPA_MAX
    f = -np.log1p(-G60 / KAPPA_MAX)
    if f > G_REF / TAU_C_CAP:          # the cap kappa <= KAPPA_MAX binds before tau_c = TAU_C_CAP
        Lmax, dL = np.log(G_REF / f), -1.0 / (KAPPA_MAX * z * f)
    tau = float(np.exp(L0 + s * (Lmax - L0)))
    e = np.exp(-G_REF / tau)
    q = 1.0 - e
    kappa = min(G60 / q, KAPPA_MAX)
    dtau_dG, dtau_ds = tau * s * dL, tau * (Lmax - L0)
    dk_dtau = G60 * e * G_REF / (tau**2 * q**2)
    J = np.array([[1.0 / q + dk_dtau * dtau_dG, dk_dtau * dtau_ds], [dtau_dG, dtau_ds]])
    return kappa, tau, J


def g_from_kappa(kappa: float, tau_c: float) -> tuple[float, float]:
    """Inverse map: (kappa, tau_c) -> (G60, s)."""
    G60 = kappa * (1 - np.exp(-G_REF / tau_c))
    L0, Lmax = np.log(TAU_C_MIN), np.log(TAU_C_CAP)
    f = -np.log1p(-G60 / KAPPA_MAX)
    if f > G_REF / TAU_C_CAP:
        Lmax = np.log(G_REF / f)
    return float(G60), float(np.clip((np.log(tau_c) - L0) / (Lmax - L0), 0.0, 1.0))


def gain(theta: dict, d: float) -> float:
    """Offline gain G(D): fraction of the remaining skill gap closed by a rest of d s."""
    if theta.get("G60", 0.0) <= 0:
        return 0.0
    k, t, _ = offline_coords(theta["G60"], theta["s"])
    return float(k * (1 - np.exp(-d / t)))


def natural(model: GModel, th: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """Kernel parameter vector (NAT order) and its Jacobian wrt the searched parameters
    (model.free order, natural units, not log)."""
    free = model.free
    p, J = np.zeros(9), np.zeros((9, len(free)))
    col = {q: i for i, q in enumerate(free)}
    p[2], p[4], p[5], p[7] = 1.0, 1.0, 1.0, 1.0
    if "eta" in col:
        p[0], J[0, col["eta"]] = th["eta"], 1.0
    if model.offline:
        k, t, Jo = offline_coords(th["G60"], th["s"])
        p[1], p[2] = k, t
        J[1, col["G60"]], J[1, col["s"]] = Jo[0]
        J[2, col["G60"]], J[2, col["s"]] = Jo[1]
    if "a" in col:
        p[3], J[3, col["a"]] = th["a"], 1.0
    if model.has_ri:
        p[4] = p[5] = th["tau_r"]
        J[4, col["tau_r"]] = J[5, col["tau_r"]] = 1.0
        if model.two:
            p[5], p[6] = th["rho"] * th["tau_r"], th["phi"]
            J[5, col["tau_r"]], J[5, col["rho"]], J[6, col["phi"]] = th["rho"], th["tau_r"], 1.0
    if model.kp:
        p[7], J[7, col["lam"]] = th["lam"], 1.0
    if model.learn == "power":
        p[8], J[8, col["alpha"]] = th["alpha"], 1.0
    return p, J


@njit(cache=True)
def _gstates(brk, pos, p, power, ri, kp):
    """Design columns X = (1, U, I, P, W) of one series and the derivatives
    D = (dU/deta, dU/dkappa, dU/dtau_c, dI/da, dI/dtau_r1, dI/dtau_r2, dI/dphi, dW/dlam, dU/dalpha).
    ri: 0 none, 1 saturating accrual I <- I + a(1 - I), 2 linear accrual I <- I + 1."""
    eta, kappa, tau_c, a, t1, t2, phi, lam, alpha = p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8]
    n = brk.shape[0]
    X, D = np.zeros((n, 5)), np.zeros((n, 9))
    u, ue, uk, uc = 1.0, 0.0, 0.0, 0.0
    i1, i2, i1a, i2a, i1r, i2r = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    for k in range(n):
        if k > 0:
            ue, uk, uc = (1 - eta) * ue - u, (1 - eta) * uk, (1 - eta) * uc
            u = (1 - eta) * u
            if ri == 1:
                i1a, i1r = (1 - a) * i1a + (1 - i1), (1 - a) * i1r
                i2a, i2r = (1 - a) * i2a + (1 - i2), (1 - a) * i2r
                i1, i2 = i1 + a * (1 - i1), i2 + a * (1 - i2)
            elif ri == 2:
                i1, i2 = i1 + 1.0, i2 + 1.0
        d = brk[k]
        if d > 0:
            e = np.exp(-d / tau_c)
            g = 1 - kappa * (1 - e)
            ue, uk, uc = g * ue, g * uk - (1 - e) * u, g * uc + kappa * e * d / tau_c**2 * u
            u = g * u
            r1, r2 = np.exp(-d / t1), np.exp(-d / t2)
            i1a, i1r = r1 * i1a, r1 * i1r + i1 * r1 * d / t1**2
            i2a, i2r = r2 * i2a, r2 * i2r + i2 * r2 * d / t2**2
            i1, i2 = r1 * i1, r2 * i2
        X[k, 0] = 1.0
        if power:
            X[k, 1] = (k + 1.0) ** (-alpha)
            D[k, 8] = -np.log(k + 1.0) * X[k, 1]
        else:
            X[k, 1], D[k, 0], D[k, 1], D[k, 2] = u, ue, uk, uc
        if ri > 0:
            X[k, 2] = (1 - phi) * i1 + phi * i2
            D[k, 3] = (1 - phi) * i1a + phi * i2a
            D[k, 4], D[k, 5], D[k, 6] = (1 - phi) * i1r, phi * i2r, i2 - i1
        if kp > 0:
            j = pos[k] - 1.0
            X[k, 3] = 1.0 if pos[k] <= kp else 0.0
            X[k, 4] = np.exp(-j / lam)
            D[k, 7] = X[k, 4] * j / lam**2
    return X, D


@njit(cache=True)
def _solve_subn(G, h, idx, m, nc):
    """Normal equations restricted to columns idx[:m] (diagonal scaling + Cholesky)."""
    c = np.zeros(nc)
    M, v, sd = np.empty((m, m)), np.empty(m), np.empty(m)
    for p in range(m):
        if G[idx[p], idx[p]] <= 1e-14:
            return False, c
        sd[p] = np.sqrt(G[idx[p], idx[p]])
    for p in range(m):
        v[p] = h[idx[p]] / sd[p]
        for q in range(m):
            M[p, q] = G[idx[p], idx[q]] / (sd[p] * sd[q])
    L = np.zeros((m, m))
    for p in range(m):
        for q in range(p + 1):
            s = M[p, q]
            for r in range(q):
                s -= L[p, r] * L[q, r]
            if p == q:
                if s <= 1e-11:
                    return False, c
                L[p, p] = np.sqrt(s)
            else:
                L[p, q] = s / L[q, q]
    for p in range(m):
        for r in range(p):
            v[p] -= L[p, r] * v[r]
        v[p] /= L[p, p]
    for p in range(m - 1, -1, -1):
        for r in range(p + 1, m):
            v[p] -= L[r, p] * v[r]
        v[p] /= L[p, p]
    for p in range(m):
        c[idx[p]] = v[p] / sd[p]
    return True, c


@njit(cache=True)
def _glinear(X, y, w, inc, nonneg):
    """Weighted least squares over the included columns with c_j >= 0 where nonneg[j]:
    exact, by enumerating active sets. Returns the coefficients (0 for excluded columns)."""
    n, nc = X.shape
    G, h, yy = np.zeros((nc, nc)), np.zeros(nc), 0.0
    for k in range(n):
        if w[k] > 0:
            for p in range(nc):
                if inc[p]:
                    h[p] += w[k] * X[k, p] * y[k]
                    for q in range(nc):
                        if inc[q]:
                            G[p, q] += w[k] * X[k, p] * X[k, q]
            yy += w[k] * y[k] ** 2
    cols = np.empty(nc, np.int64)
    mc = 0
    for p in range(nc):
        if inc[p]:
            cols[mc] = p
            mc += 1
    best, cbest = yy, np.zeros(nc)
    idx = np.empty(nc, np.int64)
    for s in range(1, 1 << mc):
        m = 0
        for b in range(mc):
            if (s >> b) & 1:
                idx[m] = cols[b]
                m += 1
        ok, c = _solve_subn(G, h, idx, m, nc)
        if not ok:
            continue
        feas = True
        for b in range(m):
            if nonneg[idx[b]] and c[idx[b]] < 0:
                feas = False
        if not feas:
            continue
        rss = yy
        for b in range(m):
            rss -= c[idx[b]] * h[idx[b]]
        if rss < best:
            best, cbest = rss, c
    return cbest


@njit(cache=True)
def _grss(brk, y, w, pos, off, p, power, ri, kp, inc, nonneg, sign):
    """Concentrated weighted RSS summed over series (shared p, own linear coefficients),
    its gradient wrt the NAT parameters and the coefficients (one row per series)."""
    ns = off.shape[0] - 1
    g, coef, total = np.zeros(9), np.zeros((ns, 5)), 0.0
    for s in range(ns):
        a, b = off[s], off[s + 1]
        X, D = _gstates(brk[a:b], pos[a:b], p, power, ri, kp)
        for k in range(b - a):
            X[k, 1] *= sign
            X[k, 2] *= sign
            X[k, 4] *= sign
        c = _glinear(X, y[a:b], w[a:b], inc, nonneg)
        coef[s] = c
        for k in range(b - a):
            wk = w[a + k]
            if wk > 0:
                r = y[a + k]
                for q in range(5):
                    r -= X[k, q] * c[q]
                total += wk * r * r
                f = -2.0 * wk * r * sign
                g[0] += f * c[1] * D[k, 0]
                g[1] += f * c[1] * D[k, 1]
                g[2] += f * c[1] * D[k, 2]
                g[8] += f * c[1] * D[k, 8]
                for q in range(3, 7):
                    g[q] += f * c[2] * D[k, q]
                g[7] += f * c[4] * D[k, 7]
    return total, g, coef


@njit(cache=True)
def _whiten(M, prev, r, c):
    """Row k <- (row k - r_k * row prev_k) / c_k, in place, last row first (prev_k < k, so it is still unwhitened)."""
    for k in range(M.shape[0] - 1, -1, -1):
        if prev[k] >= 0:
            for q in range(M.shape[1]):
                M[k, q] = (M[k, q] - r[k] * M[prev[k], q]) / c[k]


@njit(cache=True)
def _grss_ar(brk, y, w, pos, off, p, power, ri, kp, inc, nonneg, sign, prev, r, c):
    """As _grss for AR(1) residuals within blocks with known correlation: the rows of the design and of its derivatives
    are whitened (``y`` must be whitened already). ``prev`` is the index within the series of the previous scored
    sequence of the same block, or -1."""
    ns = off.shape[0] - 1
    g, coef, total = np.zeros(9), np.zeros((ns, 5)), 0.0
    for s in range(ns):
        a, b = off[s], off[s + 1]
        X, D = _gstates(brk[a:b], pos[a:b], p, power, ri, kp)
        for k in range(b - a):
            X[k, 1] *= sign
            X[k, 2] *= sign
            X[k, 4] *= sign
        _whiten(X, prev[a:b], r[a:b], c[a:b])
        _whiten(D, prev[a:b], r[a:b], c[a:b])
        cf = _glinear(X, y[a:b], w[a:b], inc, nonneg)
        coef[s] = cf
        for k in range(b - a):
            wk = w[a + k]
            if wk > 0:
                e = y[a + k]
                for q in range(5):
                    e -= X[k, q] * cf[q]
                total += wk * e * e
                f = -2.0 * wk * e * sign
                g[0] += f * cf[1] * D[k, 0]
                g[1] += f * cf[1] * D[k, 1]
                g[2] += f * cf[1] * D[k, 2]
                g[8] += f * cf[1] * D[k, 8]
                for q in range(3, 7):
                    g[q] += f * cf[2] * D[k, q]
                g[7] += f * cf[4] * D[k, 7]
    return total, g, coef


def prev_scored(d: "Data") -> tuple[np.ndarray, np.ndarray]:
    """Index of the previous scored sequence in the same block (-1 if none) and the distance to it, for every scored one."""
    prev, gap = np.full(len(d.y), -1), np.zeros(len(d.y))
    last = -1
    for k in np.flatnonzero(d.w > 0):
        if last >= 0 and d.block[last] == d.block[k]:
            prev[k], gap[k] = last, k - last
        last = k
    return prev, gap


def lag1(res: Sequence[np.ndarray], data: Sequence["Data"]) -> float:
    """Lag-1 correlation of standardised residuals (NaN = not scored) of neighbouring sequences within blocks."""
    xs, ys = [], []
    for e, d in zip(res, data):
        z = e / np.sqrt(np.nanmean(e**2))
        ok = np.isfinite(z[1:]) & np.isfinite(z[:-1]) & (d.block[1:] == d.block[:-1])
        xs.append(z[:-1][ok])
        ys.append(z[1:][ok])
    return float(np.corrcoef(np.concatenate(xs), np.concatenate(ys))[0, 1])


def gpredict(model: GModel, th: dict[str, float], lin: Sequence[float], brk, pos=None,
             scale: str = "time") -> np.ndarray:
    """Noise-free prediction for one series; ``lin`` = (y_inf, A, beta, pi, omega)."""
    d = Data(brk, np.zeros(len(brk)), pos=pos)
    p, _ = natural(model, th)
    X, _ = _gstates(d.brk, d.pos, p, model.learn == "power", RI_CODE[model.ri], model.kp)
    sign = -1.0 if scale == "rate" else 1.0
    X[:, [1, 2, 4]] *= sign
    return X @ np.asarray(lin, float)


def gsimulate(model: GModel, th: dict, lin, brk, sigma: float, rng: np.random.Generator,
              pos=None, scale: str = "time") -> np.ndarray:
    return gpredict(model, th, lin, brk, pos, scale) + rng.normal(0.0, sigma, len(brk))


@dataclass
class GFit:
    model: str
    theta: dict[str, float]         # searched parameters
    linear: list[tuple]             # (y_inf, A, beta, pi, omega) per series
    sigma: float
    nll: float
    n: int
    k: int
    start_nlls: np.ndarray = field(repr=False)
    scale: str = "time"
    n_series: int = 1
    redundant: int = 0

    aic = Fit.aic
    bic = Fit.bic
    n_agree = Fit.n_agree

    def derived(self) -> dict[str, float]:
        """kappa, tau_c, G10, G60, G300, tau_r1, tau_r2 where defined."""
        th, out = self.theta, {}
        if "G60" in th:
            out["kappa"], out["tau_c"], _ = offline_coords(th["G60"], th["s"])
            out.update({f"G{d}": gain(th, d) for d in (10, 30, 60, 300)})
        if "tau_r" in th:
            out["tau_r1"] = th["tau_r"]
            out["tau_r2"] = th["tau_r"] * th["rho"] if "rho" in th else np.nan
        return out

    def predict(self, d: Data, j: int = 0) -> np.ndarray:
        return gpredict(gmodel(self.model), self.theta, self.linear[j], d.brk, d.pos, self.scale)


class GObjective:
    """Concentrated Gaussian NLL of a GModel over its free (searched) parameters.

    Several series share the dynamics and sigma and have their own linear coefficients.
    Weights are precision multipliers (Var = sigma^2 / w).
    ``ar``: known AR(1) correlation of the residuals within blocks (0 = working independence, the default)."""

    def __init__(self, model: GModel, data, scale: str = "time", fixed: dict | None = None, ar: float = 0.0) -> None:
        data = [data] if isinstance(data, Data) else list(data)
        self.model, self.scale, self.data = model, scale, data
        self.brk = np.concatenate([d.brk for d in data])
        self.y = np.concatenate([d.y for d in data])
        self.w = np.concatenate([d.w for d in data])
        self.pos = np.concatenate([d.pos for d in data])
        self.off = np.r_[0, np.cumsum([len(d.y) for d in data])].astype(np.int64)
        self.sign = -1.0 if scale == "rate" else 1.0
        free_int = scale == "logtime"
        self.inc = np.array([True, True, model.has_ri, model.kp > 0, model.kp > 0])
        self.nonneg = np.array([not free_int, True, not model.free_ri, False, not model.free_start])
        self.fixed = {k: v for k, v in (fixed or {}).items() if k in model.free}
        self.names = [q for q in model.free if q not in self.fixed]
        self.n = int((self.w > 0).sum())
        self.logw = float(np.log(self.w[self.w > 0]).sum())
        self.bounds = [tuple(np.log(b) if q in GLOG else b for b in GBOUNDS[q]) for q in self.names]
        self.redundant = int({"G60", "s"} <= set(self.names) and len(break_lengths(data)) == 1)
        self.floor = max(1e-26 * float((self.w * self.y**2).sum()), 1e-300)
        # linear columns with a nonzero entry on scored observations, per series
        n_lin = 0
        for d in data:
            m = d.w > 0
            n_lin += 2 + int(model.has_ri) + (2 if model.kp else 0) - int(model.kp > 0 and not (d.pos[m] <= model.kp).any())
        self.n_lin = n_lin
        self.k = len(self.names) + 1 + n_lin - self.redundant
        self.args = (model.learn == "power", RI_CODE[model.ri], model.kp)
        self.ar = float(ar)
        if self.ar:
            pg = [prev_scored(d) for d in data]
            self.prev, gap = np.concatenate([p for p, _ in pg]).astype(np.int64), np.concatenate([g for _, g in pg])
            self.r = np.where(self.prev >= 0, np.sign(self.ar) ** gap * abs(self.ar) ** gap, 0.0)
            self.c = np.sqrt(1 - self.r**2)
            # unequal weights within a series: the standardised residuals sqrt(w) e are the AR(1) process
            pw = np.concatenate([np.where(p >= 0, d.w[p], 1.0) for (p, _), d in zip(pg, data)])
            self.r = self.r * np.sqrt(pw / np.where(self.w > 0, self.w, 1.0))
            self.yw = self.y.copy()[:, None]
            for a, b in zip(self.off[:-1], self.off[1:]):
                _whiten(self.yw[a:b], self.prev[a:b], self.r[a:b], self.c[a:b])
            self.yw = np.ascontiguousarray(self.yw[:, 0])
            self.logw -= 2 * float(np.log(self.c[self.w > 0]).sum())       # log-determinant of the whitening
        self._idx = [model.free.index(q) for q in self.names]
        self._logmask = np.array([q in GLOG for q in self.names])

    def theta(self, x) -> dict[str, float]:
        return {**self.fixed, **{q: float(np.exp(v)) if q in GLOG else float(v) for q, v in zip(self.names, x)}}

    def rss(self, x):
        th = self.theta(x)
        p, J = natural(self.model, {**GDEFAULT, **th})
        if self.ar:
            r, g, coef = _grss_ar(self.brk, self.yw, self.w, self.pos, self.off, p, *self.args, self.inc, self.nonneg, self.sign,
                                  self.prev, self.r, self.c)
        else:
            r, g, coef = _grss(self.brk, self.y, self.w, self.pos, self.off, p, *self.args, self.inc, self.nonneg, self.sign)
        gfree = J.T @ g
        gx = np.array([gfree[i] * (th[q] if q in GLOG else 1.0) for i, q in zip(self._idx, self.names)])
        return max(r, self.floor), gx, coef

    def __call__(self, x):
        r, g, _ = self.rss(np.asarray(x, float))
        nll = 0.5 * self.n * (np.log(2 * np.pi * r / self.n) + 1) - 0.5 * self.logw
        return nll, 0.5 * self.n * g / r

    def to_x(self, th: dict) -> np.ndarray:
        lo, hi = np.array(self.bounds).T if self.names else (np.zeros(0), np.zeros(0))
        v = [np.log(max(th[q], 1e-300)) if q in GLOG else th[q] for q in self.names]
        return np.clip(np.array(v, float), lo, hi)


def gfit(model: GModel, data, scale: str = "time", n_starts: int = 12, seed: int = 0,
         fixed: dict | None = None, seeds=(), n_screen: int = 200, ar: float = 0.0) -> GFit:
    """Multi-start maximum likelihood (as ``fit``): half the starts random, half the best
    of ``n_screen`` screened points, plus ``seeds``; L-BFGS-B with exact gradients."""
    _REGISTRY.setdefault(model.name, model)
    obj = GObjective(model, data, scale, fixed, ar)
    n_starts, n_screen = min(n_starts, COUNTS["max_starts"]), min(n_screen, COUNTS["max_screen"])
    if obj.n <= obj.k:
        raise ValueError(f"{model.name}: {obj.n} observations for {obj.k} parameters")
    rng = np.random.default_rng(seed)
    if not obj.names:
        xs, fs = [np.zeros(0)], [obj(np.zeros(0))[0]]
    else:
        lo = np.array([np.log(GSTART[q][0]) if q in GLOG else GSTART[q][0] for q in obj.names])
        hi = np.array([np.log(GSTART[q][1]) if q in GLOG else GSTART[q][1] for q in obj.names])
        pool = lo + (hi - lo) * rng.random((max(n_screen, n_starts), len(lo)))
        half = n_starts // 2
        vals = np.array([obj(x)[0] for x in pool[half:]])
        starts = list(pool[:half]) + list(pool[half:][np.argsort(vals)[: n_starts - half]])
        starts += [obj.to_x({**GDEFAULT, **s}) for s in seeds]
        xs, fs = [], []
        for x0 in starts:
            r = minimize(obj, x0, jac=True, method="L-BFGS-B", bounds=obj.bounds,
                         options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-7})
            xs.append(r.x)
            fs.append(float(r.fun))
    b = int(np.argmin(fs))
    rss, _, coef = obj.rss(xs[b])
    return GFit(model.name, obj.theta(xs[b]), [tuple(map(float, c)) for c in coef], float(np.sqrt(rss / obj.n)),
                fs[b], obj.n, obj.k, np.array(fs), scale, len(obj.data), obj.redundant)


def nested_in(small: GModel, big: GModel) -> bool:
    """True if ``small`` is a special case of ``big`` (switching terms off in ``big``)."""
    if small == big:
        return False
    learn = small.learn == big.learn or (big.learn == "hybrid" and small.learn in ("online", "offline"))
    ri = small.ri in (big.ri, "none") or (small.ri, big.ri) in (("RI1", "RI2"), ("RI1lin", "RI2lin"))
    return (learn and ri and small.kp in (0, big.kp) and (small.learn == "power") == (big.learn == "power")
            and (big.free_start or not small.free_start) and (big.free_ri or not small.free_ri))


def gfit_all(models, data, scale: str = "time", n_starts: int = 12, seed: int = 0, retry: bool = True,
             extra_seeds: dict | None = None, **kw) -> dict[str, GFit]:
    """Fit several GModels, smallest first. Each is also started from the optima of the
    (up to) three best fitted models nested in it, so a larger model never ends worse than a
    model nested in it. ``retry``: 5x restarts if fewer than 3 restarts reached the optimum."""
    out: dict[str, GFit] = {}
    for m in sorted(models, key=lambda m: (len(m.free), m.name)):
        sub = sorted((f for f in out.values() if nested_in(gmodel(f.model), m)), key=lambda f: f.nll)[:3]
        sd = [f.theta for f in sub] + list((extra_seeds or {}).get(m.name, []))
        f = gfit(m, data, scale, n_starts, seed, seeds=sd, **kw)
        if retry and f.n_agree < 3:
            f2 = gfit(m, data, scale, 5 * n_starts, seed + 1, seeds=[*sd, f.theta], **{**kw, "n_screen": 1000})
            f = f2 if f2.nll <= f.nll else f
        out[m.name] = f
    return out


_REGISTRY: dict[str, GModel] = dict(GFAMILY)


def gmodel(name: str) -> GModel:
    """Look up a GModel by name (family members and any model fitted in this process)."""
    return _REGISTRY[name]
