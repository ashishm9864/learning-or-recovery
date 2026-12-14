"""Reproduce everything with one command.

    python -m src.run_all                  full run (about a day on 10 cores; the long steps save checkpoints and resume)
    python -m src.run_all --smoke          every step with small counts, written to smoke/ (< 10 min)
    python -m src.run_all --skip-download  reuse data/raw/ (checksums are still verified by the audit)

Each step's output goes to <results>/logs/<step>.log. The test suite runs last, on the real results.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = ["src.data_fetch", "src.data_preprocess", "src.calibrate", "src.rival_worlds", "src.identifiability",
         "src.fit_and_eval", "src.refit", "src.task1_report", "src.simulate2", "src.task2_report",
         "src.design3", "src.task3_report",                                     # Task 3 (several hours in the full run)
         "src.kit_validate",                                                    # Task 8 kit check (about 30 min)
         "src.bootstrap4", ("src.bootstrap4", "--check"), ("src.bootstrap4", "--extend"), ("src.hier", "--prior-check", "--all", "--loo"), "src.task4_report",
         ("src.hier_check", "--real"), "src.hier_pos", "src.pooled_starts", "src.gain_sizes",    # size of the gain (plan 09)
         "src.boot_variants", "src.design_review", "src.power_errors", "src.neural_predictors",     # after the review (plan 10, A, B, D)
         ("src.hier_sign", "--modes", "--nuts", "--loo", "--check", "--summarise"),                # plan 10, C: smoke only, see main()
         "src.exclusions", "src.spread_own", ("src.boot_variants", "--plan", "11"), "src.pooled_power", "src.review2_checks", "src.task3_report",   # second review (plan 11)
         "src.paper_numbers", "src.kit_build", "src.plots", "src.figs", "src.tables", "src.check_numbers", "src.manuscript", "src.audit",
         "src.summarise"]


def step_env(cmd: list[str], env: dict) -> dict:
    """Environment for one step. The test suite always checks the real results, even in a smoke run."""
    return {**env, "BREAK_SMOKE": "0"} if cmd[1] == "pytest" else env


def main(argv: list[str]) -> int:
    smoke = "--smoke" in argv
    env = {**os.environ, "BREAK_SMOKE": "1" if smoke else "0"}
    logs = (ROOT / "smoke" / "results" / "logs") if smoke else (ROOT / "results" / "logs")
    logs.mkdir(parents=True, exist_ok=True)
    steps = [s if isinstance(s, tuple) else (s,) for s in STEPS]
    steps = [s for s in steps if not ("--skip-download" in argv and s[0] == "src.data_fetch")]
    steps = [s for s in steps if (ROOT / (s[0].replace(".", "/") + ".py")).exists()
             or (ROOT / s[0].replace(".", "/") / "__main__.py").exists()]
    if not smoke:                  # stopped early (plan 10, addendum 3): its results/review_hier* are saved but not part of the paper; run src.hier_sign by hand to finish it
        steps = [s for s in steps if s[0] != "src.hier_sign"]
    t0 = time.time()
    for cmd in [["-m", *s] for s in steps] + [["-m", "pytest", "-q"]]:
        t, name = time.time(), cmd[1].split(".")[-1] + ("_" + cmd[2].strip("-").replace("-", "_") if len(cmd) > 2 else "")
        with open(logs / f"{name}.log", "w") as log:
            code = subprocess.run([sys.executable, *cmd], cwd=ROOT, env=step_env(cmd, env), stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"{name:16s} {'ok' if code == 0 else 'FAILED'} {time.time() - t:6.0f} s", flush=True)
        if code:
            print((logs / f"{name}.log").read_text()[-3000:])
            return code
    print(f"total {time.time() - t0:.0f} s{' (smoke)' if smoke else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
