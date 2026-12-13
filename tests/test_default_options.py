"""``MinimizerOptions``' defaults are what a fit that says nothing of its own is made with.

The points are the confidence levels of a scan of ROOT's StandardHypoTestInvDemo, whose fit - a
bounded parameter at its bound - stops at another place for each strategy and tolerance. The
chi-squares are those ROOT 6.40.04's ``TGraphErrors::Fit`` stops at.
"""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pytest
from pymaths.contraction import CONTRACTS

from pyfit.fit import defaults, minuit

X = np.array([0.6, 1.2, 1.8, 2.4, 3.0])
Y = np.array([0.82603938730853388, 0.49565217391304345, 0.20905172413793102,
              0.05032822757111597, 0.005341880341880342])  # fmt: skip
ERRORS = np.array([0.018703675489924645, 0.018325029064851846, 0.01372406909959944,
                   0.0072806203257246242, 0.0023838002743066093])  # fmt: skip


#: Whether this is the kind of machine ROOT printed the numbers on: macOS on arm64.
ROOTS_MACHINE = sys.platform == "darwin" and CONTRACTS


def chi_square(p: Any) -> float:
    model = np.exp(p[0] * (X - p[2]) + p[1] * (X - p[2]) ** 2)
    return float(np.sum(((Y - model) / ERRORS) ** 2))


def fitted(**given: Any) -> float:
    found = minuit.minimize(
        chi_square, [-2 / 3, -0.1 / 3, 0.0], limits=[(-100 / 3, 0), (-100 / 3, 0), None], **given
    )
    return chi_square(found.parameters)


@pytest.mark.parametrize(
    ("strategy", "tolerance", "expected"),
    [
        (0, 0.01, 5.75114147016644),
        (0, 1.0, 5.75251233328999),
        (1, 0.01, 5.7511095516034),
        (1, 1.0, 5.7525121442205),
        (2, 0.01, 5.75110554377954),
    ],
)
def test_a_fit_is_made_with_the_strategy_and_tolerance_set_last(
    strategy: int, tolerance: float, expected: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    given = fitted(strategy=strategy, tolerance=tolerance)
    monkeypatch.setitem(defaults.DEFAULTS, "Strategy", strategy)
    monkeypatch.setitem(defaults.DEFAULTS, "Tolerance", tolerance)
    # MIGRAD stops short of the minimum, where the last bits of the chi-square's sum put it. At
    # a tolerance of 1 they move the stop by 3e-6 at most; at 0.01, where it takes further steps,
    # by as much as 4.3e-5 when only the last bit of ``exp`` is another, as another machine's is.
    near = 5e-6 if ROOTS_MACHINE or tolerance == 1.0 else 5e-5
    assert fitted() == given == pytest.approx(expected, abs=near)


def test_each_strategy_stops_a_tight_fit_at_a_place_of_its_own() -> None:
    assert len({fitted(strategy=strategy, tolerance=0.01) for strategy in (0, 1, 2)}) == 3


def test_a_verbose_fit_says_the_strategy_and_tolerance_it_was_made_with(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from pyfit import Graph, fit_object

    monkeypatch.setitem(defaults.DEFAULTS, "Strategy", 0)
    monkeypatch.setitem(defaults.DEFAULTS, "Tolerance", 0.5)
    fit_object(Graph.new("g", X, Y), "expo", "V")
    assert "edm < 0.5 strategy 0" in capsys.readouterr().out
