"""Draw every Task 5 figure with one command: `python -m src.figs`.

Order: the figure-data step (src/figs/curves.py), then the main figures (f1–f6), then the supplementary figures (s*).
Each figure script is independent; a failure is reported and the others still run. The exit code is 1 if any failed.
"""
from __future__ import annotations

import importlib
import sys
import time
import traceback
from pathlib import Path


def scripts() -> list[str]:
    here = Path(__file__).parent
    names = sorted(p.stem for p in here.glob("[fs][0-9]*_*.py"))
    return ["curves"] + [n for n in names if n.startswith("f")] + [n for n in names if n.startswith("s")]


def main(argv: list[str]) -> int:
    only = [a for a in argv if not a.startswith("-")]
    failed = []
    for name in scripts():
        if only and not any(o in name for o in only):
            continue
        t = time.time()
        try:
            importlib.import_module(f"src.figs.{name}").main()
            print(f"{name:22s} ok {time.time() - t:5.0f} s", flush=True)
        except Exception:
            failed.append(name)
            print(f"{name:22s} FAILED", flush=True)
            traceback.print_exc()
    if failed:
        print("failed:", ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
