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

    def __post_init__(self) -> None:
        self.brk = np.ascontiguousarray(self.brk, float)
        y = np.array(self.y, float)
        w = np.ones(len(y)) if self.w is None else np.array(self.w, float)
        w[~np.isfinite(y)] = 0.0
        self.y, self.w = np.where(np.isfinite(y), y, 0.0), w
        if self.block is None:
            self.block = np.cumsum(self.brk > 0)
        if not len(self.brk) == len(self.y) == len(self.w) == len(self.block):
            raise ValueError("brk, y, w and block must have equal length")

    @property
    def n(self) -> int:
        return int((self.w > 0).sum())

    def masked(self, keep: np.ndarray) -> "Data":
        """Copy in which only observations with keep=True enter the likelihood."""
        return Data(self.brk, self.y, np.where(keep, self.w, 0.0), self.block, self.label)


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
