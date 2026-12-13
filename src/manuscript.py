"""Render the manuscript: fill every number from results/paper_numbers.json and build paper/main.pdf (Task 6).

    python -m src.manuscript            # render paper/main.tex, build paper/main.pdf, write paper/wordcount.json
    python -m src.manuscript --no-pdf   # render only

Source: paper/main.src.tex. A number in the text is never typed by hand. It is written as a placeholder

    <<key|format>>

where key is a paper_numbers.json key and format is one of
    .Nf / +.Nf  Python format (the + form shows the sign; minus signs are typeset as a real minus)
    pct, pct1   value x 100, 0 or 1 decimals (for fractions reported in percent); +pct shows the sign
    ms, ms1     value x 1000 (seconds reported in ms); +ms shows the sign
    p           p-value: 3 decimals, or "< 0.001"
    int         rounded integer with thousands separator
    str         the value as text (LaTeX special characters escaped)
    model       a model name from the code, written as in the paper (Hyb_RI2_R1 -> Hyb·RI2+R)
Design constants (rest lengths, planned simulation counts, thresholds) are written as \\dc{...}; src/check_numbers.py
checks that no other bare number appears in the text.

The PDF is built with tectonic (.tools/bin/tectonic or on PATH); see README for installing it.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys

from .config import OUT_ROOT, RESULTS, ROOT, SMOKE
from .labels import mlabel

SRC = ROOT / "paper" / "main.src.tex"
OUT = OUT_ROOT / "paper"
TOKEN = re.compile(r"<<([^|>]+?)(?:\|([^>]+))?>>")
MINUS = r"\ensuremath{-}"


CAPTION = re.compile(r"<<caption:([A-Za-z0-9_]+)>>")
# Figure captions are written by the figure code (figures/captions.json, numbers from results/ via code). Greek letters
# and symbols are typeset in math mode, because the text font has no Greek.
UNI = {"τ": r"$\tau$", "κ": r"$\kappa$", "η": r"$\eta$", "ρ": r"$\rho$", "φ": r"$\phi$", "λ": r"$\lambda$",
       "π": r"$\pi$", "ω": r"$\omega$", "β": r"$\beta$", "σ": r"$\sigma$", "Δ": r"$\Delta$", "μ": r"$\mu$",
       "α": r"$\alpha$", "θ": r"$\theta$", "χ": r"$\chi$", "ξ": r"$\xi$", "²": r"$^2$", "³": r"$^3$", "¹": r"$^1$",
       "⁴": r"$^4$", "⁻": r"$^{-}$", "₀": r"$_0$", "₁": r"$_1$", "₂": r"$_2$", "√": r"$\surd$", "±": r"$\pm$",
       "−": r"$-$", "·": r"$\cdot$", "≥": r"$\geq$", "≤": r"$\leq$", "×": r"$\times$", "≈": r"$\approx$",
       "→": r"$\rightarrow$", "∈": r"$\in$", "∞": r"$\infty$", "°": r"$^\circ$", "‰": r"\textperthousand{}"}


class MissingNumber(KeyError):
    pass


def caption_tex(text: str) -> str:
    text = re.sub(r"\be\^\(", "exp(", text)                    # e^(x) -> exp(x): readable without math mode
    s = _tex_escape(text).replace("{", r"\{").replace("}", r"\}").replace("^", r"\textasciicircum{}")
    s = s.replace("\\textbackslash\\{\\}", r"\textbackslash{}").replace("~", r"\textasciitilde{}")
    s = s.replace("<", r"$<$").replace(">", r"$>$")
    s = "".join(UNI.get(ch, ch) for ch in s)
    return s.replace("$$", "")                                   # merge adjacent math pieces


def render_captions(text: str) -> tuple[str, list[str]]:
    f = ROOT / "figures" / "captions.json" if OUT_ROOT == ROOT else OUT_ROOT / "figures" / "captions.json"
    caps = json.loads(f.read_text()) if f.exists() else {}
    missing = []

    def sub(m: re.Match) -> str:
        k = m.group(1)
        if k not in caps:
            missing.append(f"caption:{k}")
            return r"\textbf{??}"
        return caption_tex(caps[k]["text"])
    return CAPTION.sub(sub, text), missing


def load_numbers() -> dict:
    d = json.loads((RESULTS / "paper_numbers.json").read_text())
    return d.get("numbers", d)


def _tex_escape(s: str) -> str:
    return (s.replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
            .replace("#", r"\#").replace("$", r"\$"))


def fmt(v, spec: str | None, tex: bool = True) -> str:
    """Format one number; ``tex=False`` gives plain text for Markdown documents."""
    if not tex:
        s = fmt(v, spec, True)
        return (s.replace(r"$<$\,", "< ").replace(MINUS, "-").replace("{,}", ",").replace("\\_", "_")
                .replace("\\%", "%").replace("\\&", "&"))
    spec = (spec or ".2f").strip()
    if spec == "model":
        return mlabel(str(v)).replace("·", r"$\cdot$")
    if spec == "str" or isinstance(v, str):
        return _tex_escape(str(v))
    if isinstance(v, bool):
        return "yes" if v else "no"
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        raise ValueError("empty or non-finite value")
    x = float(v)
    if spec == "p":
        return r"$<$\,0.001" if x < 0.001 else f"{x:.3f}"
    sign = "+" if spec.startswith("+") and spec[1:] in ("pct", "pct1", "ms", "ms1") else ""
    spec = spec[1:] if sign else spec
    if spec in ("pct", "pct1"):
        x, spec = 100 * x, sign + (".0f" if spec == "pct" else ".1f")
    elif spec in ("ms", "ms1"):
        x, spec = 1000 * x, sign + (".0f" if spec == "ms" else ".1f")
    elif spec == "int":
        s = f"{round(x):,}"
        return s.replace("-", MINUS)
    s = format(x, spec)
    if s.lstrip("+-").replace(".", "").replace("0", "") == "" and s.startswith("-"):
        s = s[1:]                                   # no "-0"
    return s.replace("-", MINUS).replace(",", "{,}") if "," in s else s.replace("-", MINUS)


def render(text: str, N: dict, tex: bool = True) -> tuple[str, list[str]]:
    used, missing = [], []
    bad = r"\textbf{??}" if tex else "**??**"

    def sub(m: re.Match) -> str:
        key, spec = m.group(1).strip(), m.group(2)
        if key not in N:
            missing.append(key)
            return bad
        used.append(key)
        try:
            return fmt(N[key]["value"], spec, tex)
        except ValueError as e:
            missing.append(f"{key} ({e})")
            return bad
    return TOKEN.sub(sub, text), (used, missing)


def word_count(tex: str) -> dict:
    """Rough count of running words (commands, math, floats and comments removed) per part of the paper."""
    def strip(s: str) -> str:
        s = re.sub(r"(?<!\\)%.*", "", s)
        s = re.sub(r"\\begin\{(figure|table|equation|align)\*?\}.*?\\end\{\1\*?\}", " ", s, flags=re.S)
        s = re.sub(r"\$[^$]*\$", " x ", s)
        s = re.sub(r"\\(cite[pt]?|ref|label|eqref)\{[^}]*\}", " x ", s)
        s = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", s)
        s = re.sub(r"[{}~]", " ", s)
        return s

    def count(a: str, b: str | None) -> int:
        i = tex.find(a)
        if i < 0:
            return 0
        j = tex.find(b, i) if b else len(tex)
        return len(re.findall(r"[A-Za-z0-9][\w'’.\-]*", strip(tex[i:j if j > 0 else len(tex)])))
    abstract = count(r"\begin{abstract}", r"\end{abstract}")
    main = count(r"\section{Introduction}", r"\section{Methods}")
    methods = count(r"\section{Methods}", r"\section*{Data and code availability}")
    return dict(abstract=abstract, main_text=main, methods=methods)


def tectonic() -> str | None:
    local = ROOT / ".tools" / "bin" / "tectonic"
    return str(local) if local.exists() else shutil.which("tectonic")


def build_pdf(tex_path) -> bool:
    exe = tectonic()
    if exe is None:
        print("tectonic not found: install it (see README) to build the PDF", flush=True)
        return False
    env = dict(os.environ, SOURCE_DATE_EPOCH="1765411200")       # fixed date: reproducible PDF metadata
    r = subprocess.run([exe, "-X", "compile", "--keep-logs", "-Z", "deterministic-mode", tex_path.name],
                       cwd=tex_path.parent, env=env, capture_output=True, text=True)
    log = (r.stdout or "") + (r.stderr or "")
    (OUT / "build.log").write_text(log)
    if r.returncode != 0:
        print(log[-3000:], flush=True)
        return False
    warn = [ln for ln in log.splitlines() if "undefined" in ln.lower() or "warning: citation" in ln.lower()]
    for ln in warn[:20]:
        print("  " + ln, flush=True)
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true")
    a = ap.parse_args(argv)
    if not SRC.exists():
        print(f"{SRC} missing: nothing to render", flush=True)
        return 0
    N = load_numbers()
    text, cap_missing = render_captions(SRC.read_text())
    text, (used, missing) = render(text, N)
    missing += cap_missing
    if missing:
        print("missing or empty numbers:\n  " + "\n  ".join(sorted(set(missing))[:40]), flush=True)
        if not SMOKE:
            return 1
        print("smoke run: numbers from skipped steps are missing; rendering with ?? and not building the PDF", flush=True)
        a.no_pdf = True
    OUT.mkdir(parents=True, exist_ok=True)
    if OUT != SRC.parent:                       # smoke: ../figures and tables/ resolve to smoke/figures and smoke/paper/tables
        shutil.copy(SRC.parent / "references.bib", OUT / "references.bib")
    tex = OUT / "main.tex"
    tex.write_text("% GENERATED by src/manuscript.py from paper/main.src.tex and results/paper_numbers.json. Do not edit.\n" + text)
    wc = word_count(text)
    wc["numbers_used"] = len(used)
    wc["distinct_numbers_used"] = len(set(used))
    (OUT / "wordcount.json").write_text(json.dumps(wc, indent=1) + "\n")
    (OUT / "numbers_used.json").write_text(json.dumps(sorted(set(used)), indent=0) + "\n")
    print(f"wrote {tex}: {wc}", flush=True)
    if a.no_pdf:
        return 0
    if tectonic() is None:
        print("tectonic not found, PDF not built: install it (README, 'Building the paper') and rerun", flush=True)
        return 0
    ok = build_pdf(tex)
    print("built " + str(OUT / "main.pdf") if ok else "PDF build failed (see paper/build.log)", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
