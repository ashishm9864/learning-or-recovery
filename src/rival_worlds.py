"""Benchmark 1: can opposite mechanisms produce the same data under one break length?

For each generating world the rival models are fitted (i) to noise-free data, giving the
closest curve the rival can produce, and (ii) to noisy group-level data.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp

from . import models as M
from .config import COUNTS, SEED, TRUTH_FULL, TRUTH_OFFLINE_RI, TRUTH_ONLINE, noise, save_json

BRK = M.make_breaks([10] * 12, [10.0] * 11)
PROBES = [2, 5, 10, 30, 60, 120, 300]
N_DRAWS = COUNTS["rival_draws"]  # simulated group-level data sets per world for the jump distributions
WORLDS = {"OnlineRI": (M.M_ONLINE_RI, TRUTH_ONLINE), "Full": (M.M_FULL, TRUTH_FULL),
          "OfflineWithRI": (M.M_OFFLINE_RI, TRUTH_OFFLINE_RI)}
RIVALS = (M.M_ONLINE_RI, M.M_OFFLINE_ONLY, M.M_OFFLINE_RI, M.M_FULL)


def probe_jump(model: M.Model, th: dict, delta: float) -> float:
    """Gain (s) from the last training sequence to the first one after a probe break."""
    y = M.predict(model, th, M.make_breaks([10] * 13, [10.0] * 11 + [float(delta)]))
    return float(y[119] - y[120])


def ridge(th: dict, taus: np.ndarray, d: float = 10.0) -> list[dict]:
    """All (kappa, tau_c) equivalent to ``th`` when every break lasts d seconds."""
    K = th["kappa"] * (1 - np.exp(-d / th["tau_c"]))
    out = [{**th, "tau_c": float(t), "kappa": float(K / (1 - np.exp(-d / t)))} for t in taus]
    return [t for t in out if t["kappa"] <= 1.0]


def run() -> dict:
    sg, si = noise("group"), noise("individual")
    res: dict = dict(sigma_group=sg, sigma_individual=si, probes=PROBES, worlds={})
    for w, (gen, th) in WORLDS.items():
        rng = np.random.default_rng(SEED)
        mu = M.predict(gen, th, BRK)
        y = mu + rng.normal(0, sg, len(mu))
        off0 = M.micro_gains(mu, BRK)[0]
        entry = dict(theta=th, mu=mu, y=y, micro_offline=off0, micro_offline_noisy=M.micro_gains(y, BRK)[0],
                     probe=[probe_jump(gen, th, d) for d in PROBES], rivals={})
        for m in RIVALS:
            if m.name == gen.name:
                continue
            f = M.fit(m, M.Data(BRK, mu), n_starts=24, seed=1)
            g = M.fit(m, M.Data(BRK, y), n_starts=24, seed=1)
            self_fit = M.fit(gen, M.Data(BRK, y), n_starts=24, seed=1)
            p, off = f.predict(BRK), M.micro_gains(f.predict(BRK), BRK)[0]
            rms = float(np.sqrt(np.mean((p - mu) ** 2)))
            r = dict(theta=f.theta, mu=p, rms_gap_s=rms, rms_gap_over_sigma_group=rms / sg,
                     rms_gap_over_sigma_individual=rms / si,
                     max_gap_s=float(np.abs(p - mu).max()),
                     # expected log-likelihood ratio (nats) per data set favouring the truth
                     expected_llr_group=0.5 * len(mu) * (rms / sg) ** 2,
                     expected_llr_individual=0.5 * len(mu) * (rms / si) ** 2,
                     micro_offline=off, mean_micro_offline_true=float(off0.mean()),
                     mean_micro_offline_rival=float(off.mean()),
                     theta_noisy=g.theta, mu_noisy=g.predict(BRK),
                     delta_bic_noisy_rival_minus_truth=g.bic - self_fit.bic,
                     probe=[probe_jump(m, f.theta, d) for d in PROBES])
            if {"kappa", "tau_c"} <= set(m.free):
                J = np.array([[probe_jump(m, t, d) for d in PROBES]
                              for t in ridge(f.theta, np.geomspace(0.5, 2000, 200))])
                r.update(probe_lo=J.min(0), probe_hi=J.max(0))
            draws = [np.concatenate([M.micro_gains(c + rng2.normal(0, sg, len(c)), BRK)[0] for _ in range(N_DRAWS)])
                     for rng2 in [np.random.default_rng([SEED, 7])] for c in (mu, p)]
            ks = ks_2samp(*draws)
            r.update(jumps_true=np.round(draws[0], 5), jumps_rival=np.round(draws[1], 5), jump_ks_distance=float(ks.statistic), jump_ks_p=float(ks.pvalue),
                     jump_sd_true=float(draws[0].std(ddof=1)), jump_sd_rival=float(draws[1].std(ddof=1)))
            entry["rivals"][m.name] = r
        res["worlds"][w] = entry
    save_json("benchmark1_rival_worlds.json", res)
    return res


if __name__ == "__main__":
    out = run()
    print(f"sigma: group {out['sigma_group']:.4f}  individual {out['sigma_individual']:.4f}")
    for w, e in out["worlds"].items():
        print(f"truth {w}: probe jumps {np.round(e['probe'], 3)}")
        for k, r in e["rivals"].items():
            print(f"  rival {k:16s} rms gap {1e3 * r['rms_gap_s']:.1f} ms = {r['rms_gap_over_sigma_group']:.2f}"
                  f" sigma_g; E[LLR] grp {r['expected_llr_group']:.2f} ind {r['expected_llr_individual']:.2f}; "
                  f"offline gain {1e3 * r['mean_micro_offline_true']:.0f} vs {1e3 * r['mean_micro_offline_rival']:.0f} ms;"
                  f" dBIC(noisy) {r['delta_bic_noisy_rival_minus_truth']:.1f}; probe {np.round(r['probe'], 3)}")
            print(f"      jump distributions: KS distance {r['jump_ks_distance']:.3f}, sd {r['jump_sd_true']:.3f} vs {r['jump_sd_rival']:.3f}")
            print("     ", {a: round(b, 4) for a, b in r["theta"].items()})
