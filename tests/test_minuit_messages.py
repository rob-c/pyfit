"""Minuit2's diagnostics are relayed to standard error as ROOT prints them."""

from __future__ import annotations

import io
from contextlib import redirect_stderr, redirect_stdout

from pyfit.fit.minuit import minuit_messages


def test_warnings_and_errors_are_relayed_at_their_root_levels() -> None:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        with minuit_messages():
            print("W DavidonErrorUpdator delgam < 0 : first derivatives increasing")
            print("E VariableMetricBuilder Initial matrix not pos.def.")
    assert out.getvalue() == ""
    assert err.getvalue().splitlines() == [
        "Warning in <Minuit2>: DavidonErrorUpdator delgam < 0 : first derivatives increasing",
        "Error in <Minuit2>: VariableMetricBuilder Initial matrix not pos.def.",
    ]
