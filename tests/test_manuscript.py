"""Tests for the manuscript renderer and the number check (Task 6)."""
import re

import pytest

from src import check_numbers as C
from src import manuscript as M


def test_fmt_formats():
    assert M.fmt(0.2777, "pct") == "28"
    assert M.fmt(0.2777, "pct1") == "27.8"
    assert M.fmt(0.0253, "+ms") == "+25"
    assert M.fmt(-0.157, "ms") == r"\ensuremath{-}157"
    assert M.fmt(1207.8, ",.0f") == "1{,}208"
    assert M.fmt(0.0004, "p") == r"$<$\,0.001"
    assert M.fmt(0.04477, "p") == "0.045"
    assert M.fmt(769, "int") == "769"
    assert M.fmt("Hyb_RI2_R0", "str") == r"Hyb\_RI2\_R0"
    assert M.fmt(-0.0001, ".2f") == "0.00"                      # no negative zero


def test_fmt_rejects_empty():
    with pytest.raises(ValueError):
        M.fmt(float("nan"), ".2f")
    with pytest.raises(ValueError):
        M.fmt(None, ".2f")


def test_render_fills_and_reports_missing():
    N = {"a.b": {"value": 0.5}, "c d.e": {"value": 12.34}}
    text, (used, missing) = M.render("x <<a.b|pct>>% y <<c d.e|.1f>> z <<nope|.2f>>", N)
    assert "x 50% y 12.3 z" in text and r"\textbf{??}" in text
    assert used == ["a.b", "c d.e"] and missing == ["nope"]


def test_caption_tex_escapes_symbols():
    s = M.caption_tex("G(D) = κ(1 − e^(−D/τc)); I² = 88% {x} a_b < 5")
    assert "exp(" in s and r"$\kappa$" in s and r"$\tau$" in s and r"I$^2$" in s
    assert r"88\%" in s and r"\{x\}" in s and r"a\_b" in s and r"$<$" in s
    assert "^" not in s.replace("$^2$", "")                     # no caret outside math


def test_strip_allowed_finds_only_bare_numbers():
    body = (r"\begin{document} We used \dc{10}~s rests, <<k|.2f>> people, model RI2 and \Task{2}, "
            r"see Fig.~\ref{fig:a} \citep{x2019}; $k_p = 1$; list \li{3}. Bare 42 here."
            "\n\\begin{equation} y = 3.5 x \\end{equation}\n% comment 99\n")
    s, dcs = C.strip_allowed(body)
    bare = [m.group() for m in C.NUM.finditer(s)]
    assert bare == ["42"] and dcs == ["10"]


def test_manuscript_source_passes_check():
    if not M.SRC.exists():
        pytest.skip("no manuscript source")
    problems, bare, _ = C.check()
    assert not bare, bare[:5]
    keys = re.findall(r"<<([^|>]+?)(?:\|[^>]+)?>>", M.CAPTION.sub(" ", M.SRC.read_text()))
    assert keys, "the manuscript should read its numbers from paper_numbers.json"
