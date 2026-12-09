"""Reproduce everything: python run_all.py [--skip-download]"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = ["src.data_fetch", "src.data_preprocess", "src.calibrate", "src.rival_worlds", "src.identifiability", "src.fit_and_eval", "src.plots", "src.audit",
         "src.summarise"]


def main() -> int:
    steps = STEPS[1:] if "--skip-download" in sys.argv else STEPS
    (ROOT / "logs").mkdir(exist_ok=True)
    for cmd in [["-m", s] for s in steps] + [["-m", "pytest", "-q"]]:
        t, name = time.time(), cmd[1].split(".")[-1]
        with open(ROOT / "logs" / f"{name}.log", "w") as log:
            code = subprocess.run([sys.executable, *cmd], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"{name:16s} {'ok' if code == 0 else 'FAILED'} {time.time() - t:6.0f} s", flush=True)
        if code:
            print((ROOT / "logs" / f"{name}.log").read_text()[-3000:])
            return code
    return 0


if __name__ == "__main__":
    sys.exit(main())
